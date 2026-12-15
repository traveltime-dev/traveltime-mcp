"""One typed record per kind of stored result, each able to read itself back:
its table (`as_sheet`, for CSV, Excel and `export`'s `data`), its GeoJSON
features (`geojson`), its text view (`view`) and what it draws on a map
(`map_items`)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from itertools import islice
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal, NamedTuple

import h3
from pydantic import BaseModel, ConfigDict, Field

from traveltime_mcp.clients.data_api import Census, Measure
from traveltime_mcp.clients.traveltime import Combine, Direction, Mode, RouteLeg
from traveltime_mcp.core.area_sets import resolution_of
from traveltime_mcp.core.matrix_summary import MatrixSummary, PointSummary, nearest_id, summarise
from traveltime_mcp.core.meet import MODE_LABEL, Objective, whole_minutes
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.shapes import area_km2, holes, parts, vertices
from traveltime_mcp.core.solver_types import DemandAllocation, Solution
from traveltime_mcp.core.text import md_cell
from traveltime_mcp.core.timing import Timing, clock_matters, core_basis
from traveltime_mcp.errors import InputError
from traveltime_mcp.render import colors
from traveltime_mcp.render.colors import EDGE_STYLES, ring_color
from traveltime_mcp.render.map_html import SECONDS, Canvas, MapLayer, MapLine, MapShape, Marker
from traveltime_mcp.render.spreadsheet import Sheet

if TYPE_CHECKING:
    from traveltime_mcp.results.store import ResultStore

Scalar = str | int | float | bool | None
MetricValue = int | float | str | list[str] | None
# A GeoJSON Feature, as written to a file.
Feature = dict[str, Any]

# Pins (and the lines that go with them) one result draws at most, so a large
# network stays a usable HTML file.
MAX_PINS = 400
# Numbered pins on a ranked answer: a shortlist, not every cell.
MAX_NUMBERED = 20
ENVIRONMENT_LAYERS = ("noise", "air_quality", "flood", "deprivation", "broadband", "crime")


@dataclass(frozen=True, slots=True)
class View:
    """A result as `export` shows it: headline figures and caveats, then table lines."""

    facts: list[str]
    table: list[str] = field(default_factory=list)


class Caption(NamedTuple):
    """What a map's title card says of one result."""

    modes: tuple[Mode, ...] = ()
    time: str | None = None
    basis: str | None = None


def timing_words(
    modes: Sequence[str], timing: Timing | None, departure: datetime | None = None
) -> str | None:
    """When the travel times were measured, in words; None where the clock changes nothing."""
    if not clock_matters(modes or None):
        return None
    if timing is not None and timing.tier == "core":
        return core_basis(timing.search)
    at = timing.at if timing is not None else departure
    if at is None:
        return None
    verb = "arriving" if timing is not None and timing.anchor == "arrival" else "departing"
    return f"{verb} {at:%a} {at.day} {at:%b}, {at:%H:%M}"


def _point_feature(lat: float, lng: float, props: dict[str, Any]) -> Feature:
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [lng, lat]}, "properties": props}


def _hexagon(h: str, props: dict[str, Any]) -> Feature:
    ring = [[lng, lat] for lat, lng in h3.cell_to_boundary(h)]
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [[*ring, ring[0]]]},
        "properties": props,
    }


def _md_table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def _dash(value: object) -> str:
    return "—" if value is None else str(value)


def minutes_text(seconds: float | None) -> str:
    return "—" if seconds is None else f"{whole_minutes(seconds)} min"


def reached_text(reached: int, people: int, at_centre: int | None = None) -> str:
    """How many of `people` reach a place; for an area, its centre first."""
    if at_centre is None:
        return f"{reached}/{people}"
    return f"{at_centre}/{people} at its centre (up to {reached})"


def _metric(value: MetricValue) -> str:
    if value is None:
        return "—"
    if isinstance(value, list):
        return "; ".join(value) or "—"
    if isinstance(value, bool | str):
        return str(value)
    return f"{value:,}" if isinstance(value, int) else f"{value:,.2f}"


def _joined(value: MetricValue) -> Scalar:
    """A list as one cell, `;`-joined, so a row stays one line."""
    return ";".join(value) if isinstance(value, list) else value


class Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    # The places themselves: their pins win over the copies other results draw.
    places: ClassVar[bool] = False
    # How a result too big to return inline is written.
    export_format: ClassVar[Literal["csv", "geojson"]] = "csv"

    def cells_to_name(self, limit: int) -> list[str]:
        """The cells `view` prints, so only those are looked up."""
        return []

    def extra_sheets(self, store: ResultStore) -> list[Sheet]:
        """A workbook's sheets after the main one."""
        return []

    def settings(self) -> dict[str, Scalar]:
        """What the result was searched with, for a workbook's `about` sheet."""
        return {}

    def caption(self) -> Caption:
        return Caption()

    def scale(self) -> tuple[Hashable, int] | None:
        """The scale this result is a step of on a map (a ring of one catchment,
        a band of one isochrone), and its step."""
        return None


class Band(Record):
    lower_minutes: int
    upper_minutes: int
    # The largest band of the search the ring was cut from.
    search_minutes: int | None = None


class Division(Record):
    id: str
    name: str
    type: str


class Transit(Record):
    stations: int
    lines: int


# How an open-space area is estimated, for every output that states it.
OPEN_SPACE_ESTIMATE = "each space's whole area spread evenly over its cells"


class LandCover(Record):
    open_space_m2: int
    green_share: float | None


class Environment(Record):
    """The environment layers over an area: population-weighted means, the
    people in its loud and flooded cells, and the layers that assessed any of
    its cells (an unassessed layer is unsurveyed, not clean)."""

    assessed: list[str]
    road_noise_db: float | None = None
    people_road_55db: int | None = Field(default=None, description="people in cells at ≥55 dB Lden")
    no2_ugm3: float | None = None
    pm25_ugm3: float | None = None
    flood_zone: int | str | None = Field(default=None, description="the worst zone")
    people_flood_zone3: int | None = None
    deprivation_decile: float | None = Field(default=None, description="mean, 1 = most deprived")
    deprivation_index: str | None = None
    deprivation_mixed: list[str] | None = Field(
        default=None, description="the national indices the cells span, which never mix"
    )
    gigabit_share: float | None = None
    crime_per_1000: float | None = Field(default=None, description="recorded offences a year")

    def line(self) -> str:
        if not self.assessed:
            return "Environment: no data for these cells — unsurveyed rather than clean."
        parts: list[str] = []
        if self.road_noise_db is not None:
            parts.append(f"road noise {self.road_noise_db} dB")
        if self.people_road_55db is not None:
            parts.append(f"{self.people_road_55db:,} people at ≥55 dB road noise")
        if self.no2_ugm3 is not None:
            parts.append(f"NO₂ {self.no2_ugm3} µg/m³")
        if self.flood_zone is not None:
            parts.append(f"worst flood zone {self.flood_zone}")
        if self.people_flood_zone3 is not None:
            parts.append(f"{self.people_flood_zone3:,} people in zone 3")
        if self.deprivation_decile is not None:
            parts.append(f"deprivation decile {self.deprivation_decile}")
        if self.deprivation_mixed:
            parts.append("deprivation on mixed national indices, not comparable")
        if self.gigabit_share is not None:
            parts.append(f"{self.gigabit_share:.0%} gigabit")
        if self.crime_per_1000 is not None:
            parts.append(f"{self.crime_per_1000:,.0f} crimes per 1,000")
        unassessed = [layer for layer in ENVIRONMENT_LAYERS if layer not in self.assessed]
        if unassessed:
            parts.append("not assessed: " + ", ".join(unassessed))
        return "Environment: " + "; ".join(parts or ["assessed, no headline figure published"]) + "."


class AreaStats(Record):
    """What `area_data` read for an area, kept so a map or export needs no new call."""

    poi_mix: dict[str, int] = {}
    poi_total: int | None = None
    diversity: float | None = None
    transit: Transit | None = None
    environment: Environment | None = None
    land_cover: LandCover | None = None
    unavailable: dict[str, str] = {}
    counts: dict[str, int] | None = None
    counts_floor: list[str] = []

    @property
    def environment_read(self) -> bool:
        """Whether any environment layer reached the cells."""
        return self.environment is not None and bool(self.environment.assessed)

    def counts_text(self) -> str:
        """Each `count` item and its POIs, "at least" where the count is a floor."""
        return ", ".join(
            f"{item} {'at least ' if item in self.counts_floor else ''}{n:,}"
            for item, n in (self.counts or {}).items()
        )

    def lines(self) -> list[str]:
        """The figures beside population, a line per layer read; what could
        not be read is in `unavailable`."""
        lines: list[str] = []
        if self.poi_total is not None:
            top = ", ".join(f"{k} {v:,}" for k, v in list(self.poi_mix.items())[:3])
            even = f" (evenness {self.diversity:.2f})" if self.diversity is not None else ""
            lines.append(f"POIs: {self.poi_total:,} distinct{even}" + (f"; top {top}" if top else "") + ".")
        if t := self.transit:
            lines.append(f"Transit: {t.stations:,} stations, {t.lines:,} distinct lines.")
        if self.counts is not None:
            lines.append(f"Counted: {self.counts_text()}.")
        if self.environment is not None:
            lines.append(self.environment.line())
        if c := self.land_cover:
            share = f", {c.green_share:.0%} green cover where read" if c.green_share is not None else ""
            lines.append(
                f"Green space: about {c.open_space_m2 / 1_000_000:,.2f} km² public open space "
                f"({OPEN_SPACE_ESTIMATE}){share}."
            )
        return lines


class Area(Record):
    """H3 cells with the seconds to reach each; None where a cell has no travel
    time (a division, a gap, an isodistance)."""

    kind: Literal["area"] = "area"
    cells: dict[str, int | None]
    country: str | None = None
    mode: Mode | None = None
    band: Band | None = None
    metres: int | None = None
    origins: tuple[Point, ...] = ()
    name: str | None = None
    intersection: bool = False
    division: Division | None = None
    gap: bool = False
    timing: Timing | None = None
    census: Census | None = None
    cell_population: dict[str, int] | None = None
    cell_population_measure: Measure | None = None
    cell_population_basis: str | None = None
    stats: AreaStats | None = None

    @property
    def timed(self) -> bool:
        return any(s is not None for s in self.cells.values())

    @property
    def resolution(self) -> int | None:
        """None for an area with no cells."""
        return resolution_of(self.cells)

    def as_sheet(self, store: ResultStore) -> Sheet:
        people = self.cell_population
        if people is None:
            return Sheet("cells", ["h3", "seconds"], [[h, s] for h, s in self.cells.items()])
        return Sheet(
            "cells", ["h3", "seconds", "population"], [[h, s, people.get(h)] for h, s in self.cells.items()]
        )

    def geojson(self, store: ResultStore, summary: str) -> list[Feature]:
        people = self.cell_population
        return [
            _hexagon(h, {"h3": h, "seconds": s} | ({} if people is None else {"population": people.get(h)}))
            for h, s in self.cells.items()
        ] + [_point_feature(o.lat, o.lng, {"role": "origin"}) for o in self.origins]

    def cells_to_name(self, limit: int) -> list[str]:
        return list(islice(self.cells, limit))

    def lines(self) -> list[str]:
        """What `area_data` read for these cells, a line each: people, then
        every other layer."""
        lines: list[str] = []
        if (c := self.census) is not None and c.people is not None:
            homes = f", {c.households:,} households" if c.households is not None else ""
            lines.append(f"People: {c.people:,} ({c.basis}){homes}.")
            if c.net_household_income is not None:
                lines.append(
                    f"Income: mean net household {c.net_household_income:,.0f}"
                    + (f" {c.income_currency}" if c.income_currency else "")
                    + (f", {c.income_source}" if c.income_source else "")
                    + "."
                )
            shares = [
                f"{share:.1%} {label}"
                for share, label in (
                    (c.age_0_15_share, "aged 0–15"),
                    (c.age_65_plus_share, "aged 65+"),
                    (c.no_car_share, "no car"),
                    (c.private_renter_share, "private renters"),
                )
                if share is not None
            ]
            if shares:
                lines.append("Shares: " + ", ".join(shares) + ".")
        if self.cell_population is not None:
            lines.append(
                f"Per-cell {self.cell_population_basis or 'population'}: "
                f"{sum(self.cell_population.values()):,} over {len(self.cell_population):,} of "
                f"{len(self.cells):,} cells (the rest have no figure)."
            )
        return lines + (self.stats.lines() if self.stats else [])

    def view(self, names: Mapping[str, str], limit: int) -> View:
        untimed = sum(s is None for s in self.cells.values())
        facts = [f"{len(self.cells):,} cells"]
        if untimed:
            facts.append(
                "no travel time for any cell (a study region, not a catchment) — shown as —"
                if untimed == len(self.cells)
                else f"no travel time for {untimed:,} of the cells (they came from a study "
                "region, not the catchment) — shown as —"
            )
        facts += self.lines()
        if self.stats is not None:
            facts += [f"{layer} unavailable — {why}" for layer, why in self.stats.unavailable.items()]
        if self.stats is not None and self.stats.environment_read:
            facts.append("each cell's environment readings: `export` with a `format` writes them")
        header = ["h3", "place", "seconds"]
        people = self.cell_population
        if people is not None:
            measure = self.cell_population_basis or "population"
            header.append(measure)
        rows = [
            [f"`{h}`", names.get(h, "—"), _dash(s)]
            + ([] if people is None else [f"{people[h]:,}" if h in people else "—"])
            for h, s in islice(self.cells.items(), limit)
        ]
        return View(facts, _md_table(header, rows))

    def caption(self) -> Caption:
        band = self.band
        modes = (self.mode,) if self.mode else ()
        return Caption(
            modes,
            f"within {band.search_minutes or band.upper_minutes} min" if band else None,
            timing_words(modes, self.timing),
        )

    def scale(self) -> tuple[Hashable, int] | None:
        if self.band is None:
            return None
        origins = tuple((o.lat, o.lng) for o in self.origins)
        key = ("area", self.mode, self.band.search_minutes, origins, self.intersection)
        return key, self.band.lower_minutes

    def map_items(self, canvas: Canvas, store: ResultStore) -> None:
        """One layer, a catchment's rings in one hue lighter outward, and its
        origins pinned once per catchment in its colour."""
        scale = self.scale()
        key = scale[0] if scale else None
        first = key is None or key not in canvas.hues
        if first and self.gap:
            hue, edge = colors.GAP, 0
        elif first:
            hue, edge = canvas.fill()
            if key is not None:
                canvas.hues[key] = (hue, edge)
        else:
            hue, edge = canvas.hues[key]
        color, rank, count = hue, 0, 0
        if scale is not None:
            # Past six stores the colours wrap; the edge still tells the seventh from the first.
            rank, count = canvas.step(*scale)
            color, edge = ring_color(hue, rank, count), (edge + rank) % len(EDGE_STYLES)
        index = len(canvas.layers)
        layer = MapLayer(
            label=canvas.summary,
            color=color,
            cells=self.cells,
            edge=edge,
            unit=SECONDS if self.timed else None,
            # Rings already step lighter outward; shading inside each would muddy them.
            shade=self.timed and not self.gap and count < 2,
            population=self.cell_population,
            people=self.census.people if self.census else None,
            people_basis=self.census.basis if self.census else None,
            opacity=colors.QUIET_OPACITY if self.gap else None,
            boundary=self.division is not None,
        )
        canvas.layers.append(layer)
        if scale is not None:
            canvas.ring_steps.append((layer, rank, count))
        if first:
            canvas.markers += [
                Marker.at(o, hue, label=o.name or "Origin", role="Origin", icon="origin", layer=index)
                for o in self.origins
            ]
        # A union of origins has no one of them to name it.
        if len(self.origins) == 1:
            canvas.layer_origins[index] = self.origins[0]


class Person(Record):
    point: Point
    modes: tuple[Mode, ...]


class RankingRow(Record):
    id: str
    name: str | None = None
    reached: int
    worst_s: int | None = None
    combined_s: int | None = None
    mean_s: int | None = None
    fair_rank: int | None = None
    central_rank: int | None = None
    rank: int | None = None
    reached_at_centre: int | None = None
    # person id → mode → seconds
    times: dict[str, dict[Mode, int]] = {}


OBJECTIVES: dict[Objective, str] = {
    "fairest": "fairest — the shortest worst journey",
    "least_total": "least total travel time — the shortest combined journey",
    "most_within_budget": "most people within the budget, then the shortest average journey",
}
# Places set side by side in a ranking's per-person table.
_LEADING = 5


class Ranking(Record):
    objective: Objective
    travel_time_s: int
    people: tuple[Person, ...]
    rows: tuple[RankingRow, ...]

    def unnamed(self, limit: int) -> list[str]:
        """The places `view` prints that are cells, not named sites."""
        return [r.id for r in self.rows[:limit] if not r.name]

    def view(self, names: Mapping[str, str], limit: int) -> View:
        """Every place's scores, then each person's fastest time to the leading places."""
        people = len(self.people)

        table = _md_table(
            ["#", "place", "name", "reached", "worst", "average", "combined"],
            [
                [
                    str(i),
                    f"`{r.id}`",
                    md_cell(r.name or names.get(r.id) or "—"),
                    reached_text(r.reached, people, r.reached_at_centre),
                    minutes_text(r.worst_s),
                    minutes_text(r.mean_s),
                    minutes_text(r.combined_s),
                ]
                for i, r in enumerate(self.rows[:limit], start=1)
            ],
        )
        top = self.rows[:_LEADING]

        def fastest(person: Person, r: RankingRow) -> str:
            times = r.times.get(person.point.id or "") or {}
            if not times:
                return "—"
            mode = min(times, key=times.__getitem__)
            return f"{minutes_text(times[mode])} ({MODE_LABEL[mode]})"

        table += [
            "",
            "Each person's fastest time (and mode) to the leading places:",
            *_md_table(
                ["person", *(md_cell(r.name or "") or f"#{i}" for i, r in enumerate(top, start=1))],
                [[md_cell(p.point.id or ""), *(fastest(p, r) for r in top)] for p in self.people[:limit]],
            ),
        ]
        return View(
            [
                f"objective: {OBJECTIVES[self.objective]} · {self.travel_time_s // 60} min budget",
                f"{len(self.rows)} place(s) stored, {people} people",
            ],
            table,
        )


class AreaScore(Record):
    h3: str
    lat: float
    lng: float
    reaching: int
    reaching_centre: int
    mean_s: int | None


class Areas(Record):
    kind: Literal["areas"] = "areas"
    modes: tuple[Mode, ...]
    areas: tuple[AreaScore, ...]
    ranking: Ranking

    def as_sheet(self, store: ResultStore) -> Sheet:
        return Sheet(
            "areas",
            ["rank", "h3", "lat", "lng", "reaching", "reaching_centre", "avg_sec"],
            [
                [i, a.h3, a.lat, a.lng, a.reaching, a.reaching_centre, a.mean_s]
                for i, a in enumerate(self.areas, start=1)
            ],
        )

    def geojson(self, store: ResultStore, summary: str) -> list[Feature]:
        return [
            _point_feature(a.lat, a.lng, {"h3": a.h3, "reaching": a.reaching, "avg_sec": a.mean_s})
            for a in self.areas
        ]

    def cells_to_name(self, limit: int) -> list[str]:
        return self.ranking.unnamed(limit)

    def view(self, names: Mapping[str, str], limit: int) -> View:
        return self.ranking.view(names, limit)

    def settings(self) -> dict[str, Scalar]:
        return {"mode": ", ".join(self.modes), "travel_time_s": self.ranking.travel_time_s}

    def caption(self) -> Caption:
        return Caption(self.modes)

    def map_items(self, canvas: Canvas, store: ResultStore) -> None:
        if not self.areas:
            return
        color, edge = canvas.fill()
        canvas.layers.append(
            MapLayer(
                label=canvas.summary,
                color=color,
                edge=edge,
                unit="reaching",
                cells={a.h3: a.reaching for a in self.areas},
                notes={
                    a.h3: f"average journey {round(a.mean_s / 60)} min"
                    for a in self.areas
                    if a.mean_s is not None
                },
            )
        )


class Group(Record):
    id: str
    name: str
    cells: dict[str, float | None]
    site: Point | None = None
    metrics: dict[str, MetricValue] = {}
    gap: bool = False
    band: int | None = None


# What a `cells` result's `value_label` means to a map's hover card.
_CELL_UNITS = {"seconds": SECONDS, "score": "score", "population": "people"}
# Words in a coverage network's name that say whose stores it holds.
_COMPETITOR_WORDS = ("their", "compet", "rival")
_PROPOSED_WORDS = ("propos", "planned", "candidate")


class Cells(Record):
    """Named groups of cells, each cell carrying a value (`value_label`):
    territories, combinations, a gap, a ranking."""

    kind: Literal["cells"] = "cells"
    value_label: str
    groups: tuple[Group, ...]
    mode: Mode | None = None
    minutes: int | None = None
    timing: Timing | None = None
    networks: dict[str, tuple[Point, ...]] = {}
    ranked: bool = False
    country: str | None = None

    def find(self, name: str) -> list[Group]:
        """The groups `name` names: by exact id, else by id or name ignoring
        case. More than one means the name is shared."""
        wanted = name.casefold()
        return [g for g in self.groups if g.id == name] or [
            g for g in self.groups if wanted in (g.id.casefold(), g.name.casefold())
        ]

    def as_area(self, groups: tuple[Group, ...] | None = None) -> Area:
        """`groups` (all by default) as one area. Only seconds stay travel
        times, the shortest where groups overlap; any other value is none."""
        timed = self.value_label == "seconds"
        cells: dict[str, int | None] = {}
        for group in self.groups if groups is None else groups:
            for h3_id, value in group.cells.items():
                seconds = round(value) if timed and value is not None else None
                known = [t for t in (cells.get(h3_id), seconds) if t is not None]
                cells[h3_id] = min(known) if known else None
        return Area(cells=cells, country=self.country)

    @property
    def _metric_keys(self) -> list[str]:
        # Every group carries the same keys, None where it has no figure.
        return list(self.groups[0].metrics) if self.groups else []

    def _assigned(self) -> Iterable[tuple[Group, str, float | None]]:
        return ((g, h, v) for g in self.groups for h, v in g.cells.items())

    def as_sheet(self, store: ResultStore) -> Sheet:
        keys = self._metric_keys
        rows: list[list[Scalar]] = []
        for g in self.groups:
            tail = [_joined(g.metrics.get(k)) for k in keys]
            # A group that won no cell still exports its figures.
            rows += [[g.id, g.name, h, v, *tail] for h, v in g.cells.items()] or [
                [g.id, g.name, None, None, *tail]
            ]
        return Sheet("cells", ["group_id", "group", "h3", self.value_label, *keys], rows)

    def geojson(self, store: ResultStore, summary: str) -> list[Feature]:
        hexes = [
            _hexagon(h, {"h3": h, self.value_label: v, "group": g.name, "group_id": g.id})
            for g, h, v in self._assigned()
        ]
        # Anchors last, so a group's polygons stay together.
        return hexes + [
            _point_feature(g.site.lat, g.site.lng, {"group": g.name, "group_id": g.id})
            for g in self.groups
            if g.site is not None
        ]

    def cells_to_name(self, limit: int) -> list[str]:
        return [h for _, h, _ in islice(self._assigned(), limit)]

    def view(self, names: Mapping[str, str], limit: int) -> View:
        keys = self._metric_keys
        entries = sum(len(g.cells) for g in self.groups)
        distinct = len({h for g in self.groups for h in g.cells})
        # Both counts: equal means the groups partition the cells, unequal that they share them.
        facts = [f"{len(self.groups)} group(s), {entries:,} cell entries across {distinct:,} distinct cells"]
        table = _md_table(
            ["group", "cells", *keys],
            [
                [md_cell(g.name), f"{len(g.cells):,}", *(_metric(g.metrics.get(k)) for k in keys)]
                for g in self.groups
            ],
        )
        table += [
            "",
            *_md_table(
                ["group", "cell", "place", self.value_label],
                [
                    [md_cell(g.name), f"`{h}`", names.get(h, "—"), _metric(v)]
                    for g, h, v in islice(self._assigned(), limit)
                ],
            ),
        ]
        return View(facts, table)

    def settings(self) -> dict[str, Scalar]:
        return {"mode": self.mode}

    def caption(self) -> Caption:
        modes = (self.mode,) if self.mode else ()
        return Caption(
            modes, f"within {self.minutes} min" if self.minutes else None, timing_words(modes, self.timing)
        )

    def map_items(self, canvas: Canvas, store: ResultStore) -> None:
        """A layer per group with cells: the gap grey, the cells every network
        reaches in the shared colour, site-count bands down one scale, the rest
        a palette colour each; a pin per group's site and per network store."""
        unit = _CELL_UNITS.get(self.value_label, self.value_label)
        first = len(canvas.layers)
        drawn: list[MapLayer] = []
        for group in self.groups:
            reach = group.metrics.get("networks")
            shared = len(self.networks) > 1 and isinstance(reach, list) and len(reach) == len(self.networks)
            if group.cells:
                fixed = (
                    colors.GAP
                    if group.gap
                    else colors.BAND_COLORS[group.band if group.band is not None else len(drawn)]
                    if self.value_label == "sites"
                    else colors.SHARED_COLOR
                    if shared
                    else None
                )
                color, edge = (fixed, 0) if fixed else canvas.fill()
                people = group.metrics.get("population")
                drawn.append(
                    MapLayer(
                        label=group.name,
                        color=color,
                        cells=group.cells,
                        edge=edge,
                        unit=unit,
                        # A territory reads near to far from its store; a coverage
                        # combination has no one store to be near.
                        shade=unit == SECONDS and group.site is not None,
                        opacity=colors.QUIET_OPACITY if group.gap else None,
                        people=people if isinstance(people, int) else None,
                        # One result's groups share one demand table, so their people add up.
                        people_basis=canvas.ref.partition("/")[0],
                    )
                )
            if group.site is not None:
                role = group.metrics.get("role")
                customers = group.metrics.get("expected_customers")
                canvas.markers.append(
                    Marker.at(
                        group.site,
                        drawn[-1].color if group.cells else colors.POINT,
                        label=group.name,
                        role=f"{role} store (market share)" if role else "store (market share)",
                        layer=first + len(drawn) - 1 if group.cells else None,
                        icon="proposed" if role == "proposed" else "store",
                        detail=f"{customers:,} expected customers"
                        if isinstance(customers, int | float)
                        else None,
                    )
                )
        canvas.layers += drawn
        if canvas.role == "answer" and self.ranked and len(drawn) == 1:
            canvas.markers += _numbered_pins(drawn[0], first)
        self._network_pins(canvas)

    def _network_pins(self, canvas: Canvas) -> None:
        """A pin per store of each network: a competitor's a dark flag, the
        rest the next pin colour each, a proposed one with its own glyph."""
        drawn = total = 0
        for net, stores in self.networks.items():
            name = net.lower()
            if any(w in name for w in _COMPETITOR_WORDS):
                color, icon = colors.COMPETITOR, "competitor"
            else:
                color = canvas.pin()
                icon = "proposed" if any(w in name for w in _PROPOSED_WORDS) else "store"
            for st in stores:
                total += 1
                if drawn < MAX_PINS:
                    drawn += 1
                    canvas.markers.append(
                        Marker.at(
                            st, color, label=st.name or net, role=f"{net} stores", icon=icon, network=net
                        )
                    )
        if total > drawn:
            canvas.cut(f"store pins: drew {drawn} of {total}")


def _numbered_pins(layer: MapLayer, index: int) -> list[Marker]:
    """A ranked layer's top cells by figure, highest first, numbered from 1.
    A stable sort keeps ties in the order they were ranked in."""
    top = sorted(((h, v) for h, v in layer.cells.items() if v is not None), key=lambda hv: -hv[1])[
        :MAX_NUMBERED
    ]
    pins = []
    for n, (h, v) in enumerate(top, start=1):
        lat, lng = h3.cell_to_latlng(h)
        figure = f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3g}"
        pins.append(Marker(lat, lng, layer.color, f"#{n} — {figure} {layer.unit}", layer=index, number=n))
    return pins


class Geo(Record):
    kind: Literal["geo"] = "geo"
    point: Point
    country: str | None = None
    places: ClassVar[bool] = True

    def as_sheet(self, store: ResultStore) -> Sheet:
        p = self.point
        return Sheet("geo", ["name", "lat", "lng"], [[p.name, p.lat, p.lng]])

    def geojson(self, store: ResultStore, summary: str) -> list[Feature]:
        return [_point_feature(self.point.lat, self.point.lng, {"name": self.point.name})]

    def view(self, names: Mapping[str, str], limit: int) -> View:
        p = self.point
        return View([f"{p.name} @ ({p.lat:.5f}, {p.lng:.5f})"])

    def map_items(self, canvas: Canvas, store: ResultStore) -> None:
        p = self.point
        canvas.markers.append(
            Marker(
                p.lat,
                p.lng,
                colors.POINT,
                p.name or canvas.ref,
                role="Location",
                icon="pin",
                source=f"geo:{canvas.ref}",
            )
        )


class PairDetail(Record):
    distance_m: int | None = None
    fares: dict[str, float] | None = None
    currency: str | None = None
    route: str | None = None
    changes: int | None = None


def _summary_sheet(
    me: str, other: str, rows: Sequence[PointSummary], names: Mapping[str, str | None], rungs: tuple[int, ...]
) -> Sheet:
    def minutes(s: float | None) -> float | None:
        return None if s is None else round(s / 60, 1)

    common = any(r.common_mean_s is not None for r in rows)
    roles = any(r.role for r in rows)
    return Sheet(
        f"by {me}",
        [
            f"{me}_id",
            f"{me}_name",
            *(["role"] if roles else []),
            f"nearest_{other}_id",
            f"nearest_{other}_name",
            "nearest_seconds",
            "nearest_minutes",
            "nearest_for",
            "reached",
            "mean_min",
            "median_min",
            "worst_min",
            *(f"within_{m}_min" for m in rungs),
            *(["common_mean_min"] if common else []),
        ],
        [
            [
                r.id,
                r.name,
                *([r.role] if roles else []),
                r.nearest,
                names.get(r.nearest) if r.nearest else None,
                r.nearest_s,
                None if r.nearest_s is None else round(r.nearest_s / 60),
                r.nearest_for,
                r.reached,
                minutes(r.mean_s),
                minutes(r.median_s),
                minutes(r.worst_s),
                *(r.within[m] for m in rungs),
                *([minutes(r.common_mean_s)] if common else []),
            ]
            for r in rows
        ],
    )


def _demand_pins(
    points: list[tuple[Point, Point | None]], served: str, unserved: str, link: str
) -> tuple[list[Marker], list[MapLine]]:
    """Demand points, each with the site it is linked to or None: the unserved
    first, so the cap drops served ones first, and a line for each served pin."""
    kept = sorted(points, key=lambda pair: pair[1] is not None)[:MAX_PINS]
    markers = [
        Marker.at(
            p, colors.SERVED if site else colors.UNSERVED, role=served if site else unserved, icon="person"
        )
        for p, site in kept
    ]
    lines = [
        MapLine([(p.lat, p.lng), (site.lat, site.lng)], colors.LINK, link, width=1.2)
        for p, site in kept
        if site
    ]
    return markers, lines


def _in_order(points: tuple[Point, ...], by_id: Mapping[str, object]) -> list[str]:
    """`by_id`'s keys in the order of `points`, as the caller gave them, not
    the order the answers landed in; any key no point holds comes last."""
    order = [i for i in dict.fromkeys(p.id or "" for p in points) if i in by_id]
    seen = set(order)
    return order + [i for i in by_id if i not in seen]


class Matrix(Record):
    """Seconds from each origin to each destination it reaches in `travel_time_s`."""

    kind: Literal["matrix"] = "matrix"
    origins: tuple[Point, ...]
    destinations: tuple[Point, ...]
    times: dict[str, dict[str, int]]
    modes: tuple[Mode, ...]
    travel_time_s: int
    direction: Direction | None = None
    # How far the search reached, when past the standard it is judged by.
    searched_s: int | None = None
    timing: Timing | None = None
    details: dict[str, dict[str, PairDetail]] = {}
    # Set on a network-adequacy matrix: what each destination is.
    roles: dict[str, Literal["facility", "candidate"]] | None = None
    ranking: Ranking | None = None

    def summary(self) -> MatrixSummary:
        """Each origin and each destination against the other side, counted to
        the search's limit."""
        return summarise(
            self.origins, self.destinations, self.times, self.searched_s or self.travel_time_s, self.roles
        )

    def _points(self) -> dict[str, Point]:
        return {p.id or "": p for p in (*self.origins, *self.destinations)}

    def as_sheet(self, store: ResultStore) -> Sheet:
        points = self._points()
        found = [d for row in self.details.values() for d in row.values()]
        tickets = list(dict.fromkeys(t for d in found for t in d.fares or {}))
        extra = [
            *(["distance_m"] if any(d.distance_m is not None for d in found) else []),
            *(f"fare_{t}" for t in tickets),
            *(["currency"] if tickets else []),
            *(["route", "changes"] if any(d.route is not None for d in found) else []),
        ]

        def detail(oid: str, did: str) -> list[Scalar]:
            d = self.details.get(oid, {}).get(did) or PairDetail()
            fares = d.fares or {}
            return [
                fares.get(c.removeprefix("fare_")) if c.startswith("fare_") else getattr(d, c) for c in extra
            ]

        def at(pid: str) -> list[Scalar]:
            p = points.get(pid)
            return [pid, None, None, None] if p is None else [pid, p.name, p.lat, p.lng]

        # The points inline: ids alone can't be joined back to the caller's input.
        return Sheet(
            "pairs",
            [
                "origin_id",
                "origin_name",
                "origin_lat",
                "origin_lng",
                "destination_id",
                "destination_name",
                "destination_lat",
                "destination_lng",
                "seconds",
                *extra,
            ],
            [
                [*at(oid), *at(did), self.times[oid][did], *detail(oid, did)]
                for oid in _in_order(self.origins, self.times)
                for did in _in_order(self.destinations, self.times[oid])
            ],
        )

    def extra_sheets(self, store: ResultStore) -> list[Sheet]:
        s = self.summary()
        names = {pid: p.name for pid, p in self._points().items()}
        return [
            _summary_sheet("origin", "destination", s.by_origin, names, s.ladder),
            _summary_sheet("destination", "origin", s.by_destination, names, s.ladder),
        ]

    def geojson(self, store: ResultStore, summary: str) -> list[Feature]:
        # Each point carries its row of the "by origin" / "by destination"
        # sheet; an adequacy destination's role there names it facility or candidate.
        features = []
        for role, side, sheet in zip(
            ("origin", "destination"),
            (self.origins, self.destinations),
            self.extra_sheets(store),
            strict=True,
        ):
            at = {p.id or "": p for p in side}
            for r in sheet.rows:
                p = at[r[0]]
                props: dict[str, Any] = {"id": p.id, "name": p.name, "role": role}
                props.update(zip(sheet.header[2:], r[2:], strict=True))
                features.append(_point_feature(p.lat, p.lng, props))
        return features

    def view(self, names: Mapping[str, str], limit: int) -> View:
        pairs = sum(len(r) for r in self.times.values())
        found = (
            f"{pairs:,} pairs found within the {self.searched_s // 60}-min search"
            if self.searched_s
            else f"{pairs:,} reachable pairs"
        )
        facts = [f"{len(self.origins)} origins × {len(self.destinations)} destinations, {found}"]
        table: list[str] = []
        if self.ranking is not None:
            ranked = self.ranking.view(names, limit)
            facts += ranked.facts
            table += [*ranked.table, ""]
        points = self._points()

        def where(pid: str) -> list[str]:
            p = points[pid]
            return [md_cell(p.name or "") or pid, f"{p.lat:.5f}", f"{p.lng:.5f}"]

        pair_rows = (
            (o, d, self.times[o][d])
            for o in _in_order(self.origins, self.times)
            for d in _in_order(self.destinations, self.times[o])
        )
        table += _md_table(
            [
                "origin",
                "origin_lat",
                "origin_lng",
                "destination",
                "destination_lat",
                "destination_lng",
                "min",
            ],
            [[*where(o), *where(d), f"{s / 60:.1f}"] for o, d, s in islice(pair_rows, limit)],
        )
        return View(facts, table)

    def settings(self) -> dict[str, Scalar]:
        settings: dict[str, Scalar] = {
            "mode": ", ".join(self.modes),
            "direction": self.direction,
            "travel_time_s": self.travel_time_s,
            "searched_s": self.searched_s,
        }
        if self.searched_s:
            settings["note"] = (
                "searched past the standard (travel_time_s) to searched_s: the by-origin and "
                "by-destination sheets count to searched_s, each role (facility, candidate) on "
                "its own, so a facility's nearest_for there includes members it does not cover "
                "within the standard"
            )
        return settings

    def caption(self) -> Caption:
        return Caption(
            self.modes, f"{round(self.travel_time_s / 60)} min budget", timing_words(self.modes, self.timing)
        )

    def map_items(self, canvas: Canvas, store: ResultStore) -> None:
        """An adequacy matrix: facilities, candidates and each member covered or
        not. Any other: destinations, and origins linked to their nearest
        destination within the limit."""
        if self.roles is not None or self.searched_s is not None:
            self._adequacy(canvas)
        else:
            dests = {d.id or "": d for d in self.destinations}
            canvas.markers += [
                Marker.at(d, colors.DEST, role="Destination", icon="destination") for d in self.destinations
            ]
            for o in self.origins[:MAX_PINS]:
                canvas.markers.append(Marker.at(o, colors.ORIGIN, role="Origin", icon="origin"))
                row = {
                    d: s
                    for d, s in self.times.get(o.id or "", {}).items()
                    if s <= self.travel_time_s and d in dests
                }
                if (best := nearest_id(row)) is not None:
                    d = dests[best]
                    canvas.lines.append(
                        MapLine([(o.lat, o.lng), (d.lat, d.lng)], colors.LINK, "coverage link", width=1.2)
                    )
        if len(self.origins) > MAX_PINS:
            canvas.cut(f"matrix: drew {MAX_PINS} of {len(self.origins):,} origins")

    def _adequacy(self, canvas: Canvas) -> None:
        roles = self.roles or {}
        facilities = {
            d.id or "": d for d in self.destinations if roles.get(d.id or "", "facility") == "facility"
        }
        for d in self.destinations:
            facility = (d.id or "") in facilities
            canvas.markers.append(
                Marker.at(
                    d,
                    colors.DEST if facility else colors.CANDIDATE,
                    role="Facility" if facility else "Candidate site",
                    icon="destination" if facility else "proposed",
                )
            )
        members: list[tuple[Point, Point | None]] = []
        for o in self.origins:
            row = {
                d: s
                for d, s in self.times.get(o.id or "", {}).items()
                if d in facilities and s <= self.travel_time_s
            }
            nearest = nearest_id(row)
            members.append((o, facilities[nearest] if nearest else None))
        pins, lines = _demand_pins(members, "Member, covered", "Member, uncovered", "covered by")
        canvas.markers += pins
        canvas.lines += lines


class Meet(Record):
    kind: Literal["meet"] = "meet"
    modes: tuple[Mode, ...]
    centroids: dict[str, tuple[float, float]]
    fair_h3: str
    central_h3: str
    ranking: Ranking

    def as_sheet(self, store: ResultStore) -> Sheet:
        scores = {r.id: r for r in self.ranking.rows}

        def scored(h: str) -> list[Scalar]:
            r = scores.get(h)
            if r is None:
                return [None] * 6
            return [r.fair_rank, r.central_rank, r.reached, r.worst_s, r.combined_s, r.mean_s]

        return Sheet(
            "places",
            [
                "h3",
                "lat",
                "lng",
                "fair",
                "least_total",
                "fair_rank",
                "least_total_rank",
                "reached",
                "worst_s",
                "combined_s",
                "mean_s",
            ],
            [
                [h, lat, lng, h == self.fair_h3, h == self.central_h3, *scored(h)]
                for h, (lat, lng) in self.centroids.items()
            ],
        )

    def geojson(self, store: ResultStore, summary: str) -> list[Feature]:
        return [
            _point_feature(
                lat, lng, {"h3": h, "fair": h == self.fair_h3, "least_total": h == self.central_h3}
            )
            for h, (lat, lng) in self.centroids.items()
        ]

    def cells_to_name(self, limit: int) -> list[str]:
        return self.ranking.unnamed(limit)

    def view(self, names: Mapping[str, str], limit: int) -> View:
        ranked = self.ranking.view(names, limit)
        return View(
            [
                f"fairest: `{self.fair_h3}` · least total travel time: `{self.central_h3}`",
                f"{len(self.centroids)} candidate cells",
                *ranked.facts,
            ],
            ranked.table,
        )

    def settings(self) -> dict[str, Scalar]:
        return {"mode": ", ".join(self.modes), "travel_time_s": self.ranking.travel_time_s}

    def caption(self) -> Caption:
        return Caption(self.modes, f"{round(self.ranking.travel_time_s / 60)} min budget")

    def map_items(self, canvas: Canvas, store: ResultStore) -> None:
        """Each place by its worst journey, the fairest and least-total places,
        and where everyone starts from."""
        ranked = {r.id: r for r in self.ranking.rows if r.id in self.centroids}
        people = len(self.ranking.people)

        def note(r: RankingRow) -> str:
            notes = ["worst journey"]
            if r.mean_s is not None:
                notes.append(f"average {round(r.mean_s / 60)} min")
            if people:
                notes.append(f"{r.reached} of {people} reach it")
            notes += [
                f"{name} #{rank}"
                for name, rank in (("fairest", r.fair_rank), ("least total travel time", r.central_rank))
                if rank is not None
            ]
            return " · ".join(notes)

        color, edge = canvas.fill()
        canvas.layers.append(
            MapLayer(
                label=canvas.summary,
                color=color,
                edge=edge,
                unit=SECONDS,
                shade=True,
                cells={h: ranked[h].worst_s if h in ranked else None for h in self.centroids},
                notes={h: note(r) for h, r in ranked.items()},
            )
        )
        for h, pin, label, icon in (
            (self.fair_h3, colors.FAIR, "Fairest place", "fair"),
            (self.central_h3, colors.CENTRAL, "Least total travel time", "central"),
        ):
            if h in self.centroids:
                canvas.markers.append(Marker(*self.centroids[h], pin, label, icon=icon))
        canvas.markers += [
            Marker.at(
                p.point,
                colors.PERSON,
                label=p.point.name or p.point.id or "Person",
                role="Person",
                icon="person",
            )
            for p in self.ranking.people
        ]


class Unplaced(Record):
    row: int | None = None
    input: str | None = None
    reason: str


# The point fields a file can carry beside its coordinates, in export order.
_POINT_FIELDS = ("weight", "size", "capacity", "attractiveness", "rank")


def _pin_number(rank: float | None) -> int | None:
    """A point's `rank` as its pin's number, when it places the point on a
    shortlist; any other figure keeps the glyph."""
    if rank is not None and float(rank).is_integer() and 1 <= rank <= MAX_NUMBERED:
        return int(rank)
    return None


class Points(Record):
    kind: Literal["points"] = "points"
    label: str
    via: Literal["file", "geocode", "transit line", "transit area"]
    points: tuple[Point, ...]
    unplaced: tuple[Unplaced, ...] = ()
    path: str | None = None
    sheet: str | None = None
    country: str | None = None
    places: ClassVar[bool] = True

    def _fields(self, p: Point) -> dict[str, Scalar]:
        values: dict[str, Scalar] = {k: getattr(p, k) for k in _POINT_FIELDS}
        return {
            "id": p.id,
            "row": p.extra.get("row"),
            "name": p.name,
            "lat": p.lat,
            "lng": p.lng,
            **values,
            **p.extra,
        }

    def as_sheet(self, store: ResultStore) -> Sheet:
        # The file's own fields first, so the export lines up with its sheet;
        # then whatever geocoding added. A field no point has is left out.
        rows = [self._fields(p) for p in self.points]
        lead = ("id", "row", "name", "lat", "lng")
        header = [
            *lead,
            *(
                k
                for k in dict.fromkeys(k for r in rows for k in r)
                if k not in lead and any(r.get(k) is not None for r in rows)
            ),
        ]
        return Sheet("points", header, [[r.get(k) for k in header] for r in rows])

    def extra_sheets(self, store: ResultStore) -> list[Sheet]:
        if not self.unplaced:
            return []
        return [
            Sheet(
                "not placed", ["row", "input", "reason"], [[u.row, u.input, u.reason] for u in self.unplaced]
            )
        ]

    def geojson(self, store: ResultStore, summary: str) -> list[Feature]:
        return [
            _point_feature(
                p.lat,
                p.lng,
                {k: v for k, v in self._fields(p).items() if k not in ("lat", "lng") and v is not None},
            )
            for p in self.points
        ]

    def view(self, names: Mapping[str, str], limit: int) -> View:
        facts = [
            f"{len(self.points):,} points from {self.label}"
            + (f" (sheet {self.sheet!r})" if self.sheet else "")
        ]
        if self.unplaced:
            facts.append(
                f"{len(self.unplaced):,} rows not placed: "
                + "; ".join(
                    f"{f'row {u.row}' if u.row is not None else u.input} ({u.reason})"
                    for u in self.unplaced[:10]
                )
            )
        return View(
            facts,
            _md_table(
                ["row", "id", "name", "lat", "lng"],
                [
                    [
                        str(p.extra.get("row", "")),
                        md_cell(str(p.id)),
                        md_cell(p.name or ""),
                        f"{p.lat:.5f}",
                        f"{p.lng:.5f}",
                    ]
                    for p in self.points[:limit]
                ],
            ),
        )

    def settings(self) -> dict[str, Scalar]:
        return {"file": self.label, "sheet": self.sheet, "source": self.via}

    def map_items(self, canvas: Canvas, store: ResultStore) -> None:
        color = canvas.pin()
        station = self.via == "transit area"
        canvas.markers += [
            Marker.at(
                p,
                color,
                role="Station" if station else f"Points from {self.label}",
                icon=_poi_icon(str(p.extra.get("modes", ""))) if station else "pin",
                number=_pin_number(p.rank),
            )
            for p in self.points[:MAX_PINS]
        ]
        if len(self.points) > MAX_PINS:
            canvas.cut(f"points: drew {MAX_PINS} of {len(self.points)} markers")


class Poi(Record):
    lat: float
    lng: float
    id: str | None = None
    name: str | None = None
    brand: str | None = None
    category: str | None = None
    categories: tuple[str, ...] = ()
    verified: bool | None = None
    h3: str | None = None
    address: str | None = None
    distance_m: float | None = None
    minutes: float | None = None


# A POI category that names a public-transport stop, by the whole words of its
# id, and its glyph; the first match wins, and bus comes last, so a station
# serving rail and bus ("rail, bus") reads as rail.
_STATION_ICONS = (
    (("subway", "metro", "underground"), "metro"),
    (("tram", "light_rail"), "tram"),
    (("ferry",), "ferry"),
    (("train", "rail", "railway", "overground"), "rail"),
    (("bus", "coach"), "bus"),
)


def _poi_icon(category: str | None) -> str:
    # "detail:bus_stop" → "_detail_bus_stop_": whole words, so "bus" misses "business".
    words = "".join(c if c.isalnum() else " " for c in (category or "").lower()).split()
    wrapped = "_" + "_".join(words) + "_"
    return next((icon for names, icon in _STATION_ICONS if any(f"_{w}_" in wrapped for w in names)), "poi")


class Pois(Record):
    kind: Literal["pois"] = "pois"
    features: tuple[Poi, ...]
    count: int
    count_exact: bool = True
    truncated: bool = False
    brand: str | None = None
    places: ClassVar[bool] = True

    def as_sheet(self, store: ResultStore) -> Sheet:
        header = [
            "id",
            "name",
            "lat",
            "lng",
            "h3",
            "category",
            "categories",
            "verified",
            "distance_m",
            "brand",
            "address",
            "minutes",
        ]
        return Sheet(
            "pois",
            header,
            [
                [";".join(f.categories) if c == "categories" else getattr(f, c) for c in header]
                for f in self.features
            ],
        )

    def geojson(self, store: ResultStore, summary: str) -> list[Feature]:
        return [_point_feature(f.lat, f.lng, f.model_dump(exclude={"lat", "lng"})) for f in self.features]

    def view(self, names: Mapping[str, str], limit: int) -> View:
        facts = [f"{self.count:,} POIs matched"]
        if self.truncated:
            facts.append(f"storing the first {len(self.features):,}")
        return View(
            facts,
            _md_table(
                ["name", "category", "lat", "lng", "cell"],
                [
                    [
                        md_cell(f.name or "") or "(unnamed)",
                        f.category or "?",
                        f"{f.lat:.5f}",
                        f"{f.lng:.5f}",
                        f"`{f.h3}`",
                    ]
                    for f in self.features[:limit]
                ],
            ),
        )

    def _brand(self, drawn: Sequence[Poi]) -> str | None:
        """The brand a brand search asked for, spelled as its POIs spell it,
        when every POI's own brand is it or starts with it at a word break."""
        asked = self.brand
        if not asked or not drawn:
            return None
        spellings: Counter[str] = Counter()
        for f in drawn:
            own = (f.brand or "").strip()
            head, rest = own[: len(asked)], own[len(asked) :]
            if head.casefold() != asked.casefold() or rest[:1].isalnum():
                return None
            spellings[head] += 1
        return spellings.most_common(1)[0][0]

    def map_items(self, canvas: Canvas, store: ResultStore) -> None:
        """A pin per POI. A confirmed brand names its pins in one colour per
        brand across the map; its stations stay "Station"."""
        drawn = self.features[:MAX_PINS]
        name = color = None
        if found := self._brand(drawn):
            if found.casefold() not in canvas.brands:
                canvas.brands[found.casefold()] = (found, canvas.pin())
            name, color = canvas.brands[found.casefold()]
        for f in drawn:
            label = f.name or "(unnamed)"
            icon = _poi_icon(f.category)
            branded = name is not None and icon == "poi"
            canvas.markers.append(
                Marker(
                    f.lat,
                    f.lng,
                    color if branded and color else colors.POI,
                    f"{label} — {f.category.replace('_', ' ')}" if f.category and not branded else label,
                    role="Station" if icon != "poi" else name or "Point of interest",
                    icon=icon,
                    source=f"poi:{f.id}" if f.id is not None else None,
                    brand=name if branded else None,
                )
            )
        if len(self.features) > MAX_PINS:
            canvas.cut(f"pois: drew {MAX_PINS} of {len(self.features)} markers")


def _leg_distance(leg: RouteLeg) -> int | None:
    """A leg's metres; None for a public-transport leg, whose distance is not measured."""
    return None if leg.type == "public_transport" and not leg.distance_m else leg.distance_m


class Route(Record):
    kind: Literal["route"] = "route"
    mode: Mode
    origin: Point
    destination: Point
    travel_time_s: int
    departure_time: datetime
    legs: tuple[RouteLeg, ...]

    def as_sheet(self, store: ResultStore) -> Sheet:
        return Sheet(
            "legs",
            ["leg", "mode", "directions", "travel_time_s", "distance_m"],
            [
                [i, leg.mode, leg.directions, leg.travel_time_s, _leg_distance(leg)]
                for i, leg in enumerate(self.legs, start=1)
            ],
        )

    def geojson(self, store: ResultStore, summary: str) -> list[Feature]:
        return [
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": [[c[1], c[0]] for c in leg.coords]},
                "properties": {"leg": i, "mode": leg.mode, "directions": leg.directions},
            }
            for i, leg in enumerate(self.legs, start=1)
            if leg.coords
        ]

    def view(self, names: Mapping[str, str], limit: int) -> View:
        return View(
            [f"{len(self.legs)} legs"],
            _md_table(
                ["#", "mode", "directions", "time (s)", "dist (m)"],
                [
                    [str(i), leg.mode, leg.directions, str(leg.travel_time_s), _dash(_leg_distance(leg))]
                    for i, leg in enumerate(self.legs, start=1)
                ],
            ),
        )

    def settings(self) -> dict[str, Scalar]:
        return {"mode": self.mode, "travel_time_s": self.travel_time_s}

    def caption(self) -> Caption:
        return Caption(
            (self.mode,),
            f"{round(self.travel_time_s / 60)} min journey",
            timing_words((self.mode,), None, self.departure_time),
        )

    def map_items(self, canvas: Canvas, store: ResultStore) -> None:
        path = [(c[0], c[1]) for leg in self.legs for c in leg.coords]
        if path:
            canvas.lines.append(MapLine(path, colors.ROUTE, canvas.summary))
        # Both ends in one colour share one legend row; the popup says which end.
        for p, label, icon in (
            (self.origin, "Route start", "route-start"),
            (self.destination, "Route end", "route-end"),
        ):
            canvas.markers.append(Marker.at(p, colors.ORIGIN, label=label, role="Route ends", icon=icon))


_ASSIGNED = [
    "demand_id",
    "demand_name",
    "demand_lat",
    "demand_lng",
    "served",
    "site_id",
    "site_name",
    "site_lat",
    "site_lng",
    "minutes",
    "weight",
]
_SITES = [
    "site_id",
    "site_name",
    "site_lat",
    "site_lng",
    "chosen",
    "kind",
    "demand_count",
    "demand_weight",
    "capacity_used_pct",
]


class Run(Record):
    kind: Literal["run"] = "run"
    matrix_id: str
    solution: Solution

    def assignments(self) -> dict[str, DemandAllocation]:
        """Each demand point a chosen site serves: its one row, or for a run
        that shares demand across sites, the chosen site taking most of it."""
        chosen = set(self.solution.chosen_facility_ids)
        best: dict[str, DemandAllocation] = {}
        for a in self.solution.allocations:
            held = best.get(a.demand_id)
            if a.facility_id in chosen and (held is None or a.weight_allocated > held.weight_allocated):
                best[a.demand_id] = a
        return best

    def _places(self, store: ResultStore) -> tuple[dict[str, Point], dict[str, Point]]:
        """The demand points and sites by id, from the matrix the run was solved on."""
        matrix = store.require(self.matrix_id, Matrix)
        return ({o.id or "": o for o in matrix.origins}, {d.id or "": d for d in matrix.destinations})

    @staticmethod
    def _at(pid: str | None, places: Mapping[str, Point]) -> list[Scalar]:
        p = places.get(pid or "")
        return [pid, None, None, None] if p is None else [pid, p.name, p.lat, p.lng]

    def as_sheet(self, store: ResultStore) -> Sheet:
        """A row per demand point and the site serving it (a shared one, a row
        per share), then the unserved. `served` is by a chosen site."""
        demand, sites = self._places(store)
        sol = self.solution
        chosen = set(sol.chosen_facility_ids)
        return Sheet(
            "assignments",
            list(_ASSIGNED),
            [
                [
                    *self._at(a.demand_id, demand),
                    a.facility_id in chosen,
                    *self._at(a.facility_id, sites),
                    round(a.time_sec / 60, 1),
                    a.weight_allocated,
                ]
                for a in sol.allocations
            ]
            + [[*self._at(d, demand), False, *[None] * 6] for d in sol.unallocated_demand_ids],
        )

    def extra_sheets(self, store: ResultStore) -> list[Sheet]:
        _, sites = self._places(store)
        chosen = set(self.solution.chosen_facility_ids)
        stats = {f.facility_id: f for f in self.solution.facility_stats}
        rows: list[list[Scalar]] = []
        for sid in sites:
            # Only chosen sites and competitors carry stats; the rest were candidates.
            st = stats.get(sid)
            rows.append(
                [
                    *self._at(sid, sites),
                    sid in chosen,
                    st.kind if st else "candidate",
                    st.demand_count if st else None,
                    st.demand_weight if st else None,
                    st.capacity_used_pct if st else None,
                ]
            )
        return [Sheet("sites", list(_SITES), rows)]

    def geojson(self, store: ResultStore, summary: str) -> list[Feature]:
        (sites,) = self.extra_sheets(store)
        return [
            _point_feature(r[2], r[3], {"role": role, **dict(zip(sheet.header, r, strict=True))})
            for role, sheet in (("demand", self.as_sheet(store)), ("site", sites))
            for r in sheet.rows
            if r[2] is not None
        ]

    def view(self, names: Mapping[str, str], limit: int) -> View:
        sol = self.solution
        facts = [
            f"{sol.problem_type}: {len(sol.chosen_facility_ids)} site(s) chosen, from `{self.matrix_id}`",
            f"{len(self.assignments()):,} demand points served, {len(sol.unallocated_demand_ids):,} unserved",
        ]
        if len(sol.facility_stats) > limit:
            facts.append(f"showing {limit} of {len(sol.facility_stats)} sites")
        return View(
            facts,
            _md_table(
                ["site", "chosen", "kind", "demand", "weight"],
                [
                    [
                        md_cell(f.facility_id),
                        "yes" if f.chosen else "no",
                        f.kind,
                        str(f.demand_count),
                        str(f.demand_weight),
                    ]
                    for f in sol.facility_stats[:limit]
                ],
            ),
        )

    def map_items(self, canvas: Canvas, store: ResultStore) -> None:
        """The chosen sites, those left out and any competitors; each demand
        point linked to the site serving it, and the unserved."""
        demand, sites = self._places(store)
        chosen = set(self.solution.chosen_facility_ids)
        competitors = {f.facility_id for f in self.solution.facility_stats if f.kind == "competitor"}
        for sid, d in sites.items():
            role, color, icon = (
                ("Chosen site", colors.DEST, "store")
                if sid in chosen
                else ("Competitor", colors.COMPETITOR, "competitor")
                if sid in competitors
                else ("Site not chosen", colors.CANDIDATE, "proposed")
            )
            canvas.markers.append(Marker.at(d, color, role=role, icon=icon))
        assigned = self.assignments()
        pins, lines = _demand_pins(
            [
                (o, sites.get(assigned[oid].facility_id) if oid in assigned else None)
                for oid, o in demand.items()
            ],
            "Demand, served",
            "Demand, unserved",
            "served by",
        )
        canvas.markers += pins
        canvas.lines += lines
        if len(demand) > MAX_PINS:
            canvas.cut(f"run: drew {MAX_PINS} of {len(demand):,} demand points, the unserved first")


class Shape(Record):
    """A polygon isochrone or isodistance; `geometry` is GeoJSON MultiPolygon
    coordinates, `[lng, lat]`."""

    kind: Literal["shape"] = "shape"
    geometry: list[list[list[tuple[float, float]]]]
    mode: Mode
    minutes: int | None = None
    metres: int | None = None
    combine: Combine = "each"
    origins: tuple[Point, ...] = ()
    timing: Timing | None = None
    export_format: ClassVar[Literal["csv", "geojson"]] = "geojson"

    @property
    def multipolygon(self) -> dict[str, Any]:
        return {"type": "MultiPolygon", "coordinates": self.geometry}

    def as_sheet(self, store: ResultStore) -> None:
        return None

    def geojson(self, store: ResultStore, summary: str) -> list[Feature]:
        # One polygon and nothing else, so the file opens as one polygon layer.
        if not self.geometry:
            return []
        origin = self.origins[0] if len(self.origins) == 1 else None
        props = {
            "label": summary,
            "mode": self.mode,
            "minutes": self.minutes,
            "metres": self.metres,
            "combine": self.combine,
            "area_km2": round(area_km2(self.multipolygon), 3),
            "origin_name": origin and origin.name,
            "origin_lat": origin and origin.lat,
            "origin_lng": origin and origin.lng,
            "origins": len(self.origins),
        }
        return [
            {
                "type": "Feature",
                "geometry": self.multipolygon,
                "properties": {k: v for k, v in props.items() if v is not None},
            }
        ]

    def view(self, names: Mapping[str, str], limit: int) -> View:
        g = self.multipolygon
        within = f"{self.minutes} min" if self.minutes is not None else f"{self.metres or 0:,} m"
        return View(
            [
                f"a {self.mode} polygon within {within}, combine {self.combine}",
                f"{area_km2(g):,.2f} km², {parts(g)} part(s), {holes(g)} hole(s), {vertices(g):,} vertices",
                "joins no data; format='geojson' writes the polygon, `make_map` draws it",
            ]
        )

    def settings(self) -> dict[str, Scalar]:
        return {"mode": self.mode}

    def caption(self) -> Caption:
        time = (
            f"within {self.minutes} min"
            if self.minutes
            else f"within {self.metres / 1000:g} km"
            if self.metres
            else None
        )
        return Caption((self.mode,), time, timing_words((self.mode,), self.timing))

    def scale(self) -> tuple[Hashable, int] | None:
        # An empty shape (an intersection nowhere reaches) draws nothing, so takes no step.
        if not self.geometry:
            return None
        origins = tuple((o.lat, o.lng) for o in self.origins)
        return (
            ("shape", self.mode, self.minutes is None, self.combine, origins, self.timing),
            self.minutes or self.metres or 0,
        )

    def map_items(self, canvas: Canvas, store: ResultStore) -> None:
        """One isochrone's bands share a hue, lighter outward; its origins are
        pinned once, in that hue."""
        if (scale := self.scale()) is None:
            return
        key = scale[0]
        first = key not in canvas.hues
        if first:
            canvas.hues[key] = (canvas.fill()[0], 0)
        hue = canvas.hues[key][0]
        rank, count = canvas.step(*scale)
        canvas.shapes.append(
            MapShape(
                canvas.summary, ring_color(hue, rank, count), self.multipolygon, edge=rank % len(EDGE_STYLES)
            )
        )
        canvas.shape_bases.append(self.caption().basis)
        if first:
            shape = len(canvas.shapes) - 1
            canvas.markers += [
                Marker.at(o, hue, label=o.name or "Origin", role="Origin", icon="origin", shape=shape)
                for o in self.origins
            ]


class Table(Record):
    kind: Literal["table"] = "table"
    header: tuple[str, ...]
    rows: tuple[tuple[Scalar, ...], ...]

    def area_ids(self) -> list[str] | None:
        """The areas the table lists in an `area_id` column, which it stands
        for; None with no such column."""
        if "area_id" not in self.header:
            return None
        column = self.header.index("area_id")
        return [str(r[column]) for r in self.rows]

    def as_sheet(self, store: ResultStore) -> Sheet:
        return Sheet("table", list(self.header), [list(r) for r in self.rows])

    def geojson(self, store: ResultStore, summary: str) -> None:
        return None

    def view(self, names: Mapping[str, str], limit: int) -> View:
        return View(
            [f"{len(self.rows):,} rows"],
            _md_table(
                [md_cell(h) for h in self.header],
                [[md_cell("" if v is None else str(v)) for v in r] for r in self.rows[:limit]],
            ),
        )

    def map_items(self, canvas: Canvas, store: ResultStore) -> None:
        raise InputError("not mappable")


RecordType = Area | Areas | Cells | Geo | Matrix | Meet | Points | Pois | Route | Run | Shape | Table
AnyRecord = Annotated[RecordType, Field(discriminator="kind")]
