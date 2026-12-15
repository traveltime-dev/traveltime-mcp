"""Public transport from the Data API: an area's stations, lines, frequencies
and walk-to-a-stop coverage, the nearest station of each type to a point,
stations and lines by name, and a country's divisions ranked by coverage.

In a country never surveyed for public transport every route answers an
ordinary empty result, so each answer that could read as "nothing here"
first checks the country carries transit data.

Station names pass through as the data holds them, except a name made only of
mode words ("Bus Station"), which names no stop: it borrows a co-located
record's name, or reads as an unnamed stop, with the name the data holds
quoted beside it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import groupby
from typing import Any, Literal

import h3

from traveltime_mcp.clients.data_api import (
    NEAREST_STATION_RADIUS_M,
    POPULATION_RESOLUTION,
    WALK_S,
    BoundaryReach,
    DataApiClient,
    DataApiError,
    Measure,
    Unmeasurable,
    cell_people,
)
from traveltime_mcp.clients.traveltime import line_name
from traveltime_mcp.core.text import words
from traveltime_mcp.engine.pois import name_rank, name_words
from traveltime_mcp.errors import InputError

Part = Literal["stations", "frequencies", "coverage"]
PARTS: tuple[Part, ...] = ("stations", "frequencies", "coverage")
# Most rows any form lists: the Data API ranks at most this many divisions.
MAX_ROWS = 50
# Stations whose lines and frequencies an area reads, busiest first: each is
# two requests, so a city centre's hundreds of stops are not all asked for.
MAX_FREQUENCY_STATIONS = 20
# Busiest bus stops read instead when an area's stations are all bus stops,
# or `station_type` narrows them to bus.
MAX_FREQUENCY_BUS_STOPS = 10
# The Data API's timetable bands, in the order the week runs.
BANDS = ("am_peak", "interpeak", "pm_peak", "evening", "weekend")
WALK = f"{WALK_S // 60}-minute walk"
# The kind of stop the walking reach measures for a station type.
COVERAGE_TARGETS = {
    "bus": "bus_stop",
    "rail": "train_station",
    "overground": "train_station",
    "underground": "metro_station",
    "metro": "metro_station",
}
STOPS = {
    "transit_stop": "public-transport stop",
    "bus_stop": "bus stop",
    "train_station": "train station",
    "metro_station": "metro station",
}


def no_transit_data(country: str, *, what: str) -> InputError:
    return InputError(
        f"Public-transport data isn't available for {country} yet, so there are no "
        f"figures for {what}; that isn't a zero. `coverage://countries` lists the "
        "countries that have it."
    )


async def require_transit_data(data_api: DataApiClient, country: str, *, what: str) -> None:
    if not await data_api.has_transit_data(country):
        raise no_transit_data(country, what=what)


async def require_station_type(data_api: DataApiClient, station_type: str, country: str) -> None:
    known = await data_api.transit_modes(country=country)
    if station_type not in known:
        raise InputError(
            f"Unknown station type {station_type!r} for {country}. "
            + (
                f"Types carrying data: {', '.join(known)}. Pass one as `station_type`, e.g. "
                '`station_type="bus"`.'
                if known
                else str(no_transit_data(country, what="coverage"))
            )
        )


def coverage_target(station_type: str | None) -> str | None:
    """The walking-reach target for a station type, any stop without one, or
    None for a type the reach can't measure."""
    return "transit_stop" if station_type is None else COVERAGE_TARGETS.get(station_type)


def unmeasurable(station_type: str) -> str:
    return (
        f"coverage can't be measured for {station_type} stations: the Data API's walking "
        "reach knows bus stops, train and metro stations, and any stop"
    )


def no_denominator(*, what: str, evidence: str) -> str:
    return (
        f"The population layer totals zero people over {what}, so there is no "
        f"denominator to take a covered share of ({evidence}; a 0.0% would read as poor "
        "coverage). Try an area with residents, e.g. one from `divisions`."
    )


def how_often(trips_per_hour: float | None) -> str:
    """ "every 4 min", or "0.4 an hour" for a service rarer than hourly."""
    if not trips_per_hour:
        return "no service"
    if trips_per_hour >= 1:
        return f"every {max(1, round(60 / trips_per_hour))} min"
    return f"{trips_per_hour:.2g} an hour"


def line_sort_key(name: str) -> list[tuple[int, int | str]]:
    """Sort key putting line 2 before line 10."""
    return [
        (0, int(run)) if digits else (1, run.casefold())
        for digits, chars in groupby(name, str.isdecimal)
        for run in ["".join(chars)]
    ]


# Words a station name can be made of and still name nothing. Kept short on
# purpose: a false hit hides a real name, a miss only prints a vague one.
_GENERIC_WORDS = frozenset(
    {
        "bus",
        "coach",
        "station",
        "stop",
        "rail",
        "railway",
        "train",
        "tram",
        "metro",
        "underground",
        "ferry",
        "terminal",
    }
)
UNNAMED_STOP = "unnamed stop"
# How far a co-located record may be and still lend its name: one interchange
# stored once per mode sits metres apart.
CO_LOCATED_M = 100


def is_generic_name(name: str) -> bool:
    """Whether a station name is only mode words: "Bus", "Bus Station"."""
    found = words(name)
    return bool(found) and all(w in _GENERIC_WORDS for w in found)


def station_labels(stations: Sequence[dict[str, Any]], others: Sequence[dict[str, Any]]) -> dict[str, str]:
    """Each station's display name by id: its own, or for a generic one the
    nearest specific name among `others` within `CO_LOCATED_M` (else an
    unnamed stop), with the name the data holds quoted beside it."""
    # Bucketed by cell: a res-9 cell and its ring reach well past `CO_LOCATED_M`.
    named: dict[str, list[tuple[float, float, str]]] = {}
    for o in others:
        if o.get("name") and not is_generic_name(o["name"]) and o.get("lat") is not None:
            cell = h3.latlng_to_cell(o["lat"], o["lng"], POPULATION_RESOLUTION)
            named.setdefault(cell, []).append((o["lat"], o["lng"], " ".join(o["name"].split())))
    labels = {}
    for s in stations:
        name = " ".join((s.get("name") or "").split())
        if not is_generic_name(name):
            labels[s["id"]] = name
            continue
        near: list[tuple[float, str]] = []
        if s.get("lat") is not None:
            cell = h3.latlng_to_cell(s["lat"], s["lng"], POPULATION_RESOLUTION)
            near = sorted(
                (h3.great_circle_distance((s["lat"], s["lng"]), (lat, lng), unit="m"), other)
                for c in h3.grid_disk(cell, 1)
                for lat, lng, other in named.get(c, ())
            )
        lead = near[0][1] if near and near[0][0] <= CO_LOCATED_M else UNNAMED_STOP
        labels[s["id"]] = f'{lead} (listed as "{name}")'
    return labels


@dataclass(frozen=True, slots=True)
class NameSearch:
    """Stations (with a place) and lines named like the query, best first;
    `loose_word` is the word searched instead when the query found nothing."""

    stations: list[dict[str, Any]]
    lines: list[dict[str, Any]]
    loose_word: str | None = None


def loose_word(query: str) -> str | None:
    """The word to retry an empty name search on: the query's longest, when
    that is a different search from the query itself."""
    word = max((w for w in name_words(query) if len(w) >= 3), key=len, default=None)
    return word if word and word != query.strip().casefold() else None


async def search(data_api: DataApiClient, query: str, *, country: str, limit: int) -> NameSearch:
    """Up to `limit` stations and lines named like `query`: a wider fetch,
    ranked here by the query's words before it is cut."""
    await require_transit_data(data_api, country, what="the search")
    fetch = min(100, max(limit, 25))
    found = await data_api.pt_search(query, country=country, limit=fetch)
    word = None
    if not found["stations"] and not found["lines"] and (word := loose_word(query)):
        found = await data_api.pt_search(word, country=country, limit=fetch)

    def best(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(rows, key=lambda r: name_rank(r.get("name"), query))[:limit]

    return NameSearch(
        stations=best([s for s in found["stations"] if s.get("lat") is not None]),
        lines=best(found["lines"]),
        loose_word=word,
    )


@dataclass(frozen=True, slots=True)
class Nearest:
    mode: str
    label: str
    distance_m: float


async def nearest_by_mode(data_api: DataApiClient, *, lat: float, lng: float, country: str) -> list[Nearest]:
    """The nearest station of each type, nearest first, by straight line. One
    request per type: the nearest of any type are bus stops, which crowd out
    the rail station a site is usually judged by."""
    modes = await data_api.transit_modes(country=country)
    if not modes:
        raise no_transit_data(country, what=f"({lat:.5f}, {lng:.5f})")
    found = []
    for mode in modes:
        for s in await data_api.stations_near(
            lat=lat, lng=lng, radius_m=NEAREST_STATION_RADIUS_M, limit=1, mode=mode
        ):
            label = station_labels([s], await _stations_around(data_api, s))[s["id"]]
            distance = h3.great_circle_distance((lat, lng), (s["lat"], s["lng"]), unit="m")
            found.append(Nearest(mode, label, distance))
    return sorted(found, key=lambda n: n.distance_m)


async def _stations_around(data_api: DataApiClient, station: dict[str, Any]) -> list[dict[str, Any]]:
    """The stations in and next to a generically named station's cell, where
    a co-located record would be; none for a real name, or when the lookup
    fails, since the name is decoration."""
    if not is_generic_name(station.get("name") or ""):
        return []
    cell = h3.latlng_to_cell(station["lat"], station["lng"], POPULATION_RESOLUTION)
    try:
        return await data_api.transit_in_cells("stations", list(h3.grid_disk(cell, 1)))
    except DataApiError:
        return []


@dataclass(frozen=True, slots=True)
class Line:
    """A line calling in an area; `am_peak` trips an hour rank a capped list."""

    id: str
    name: str
    operator: str
    mode: str
    am_peak: float


@dataclass(frozen=True, slots=True)
class Station:
    """A station standing in an area, under the area's own cell holding it."""

    id: str
    label: str
    modes: tuple[str, ...]
    line_count: int
    cell: str
    lat: float | None
    lng: float | None


@dataclass(frozen=True, slots=True)
class ModeService:
    """What one mode runs in an area: stations per cell, and its lines (None
    when they could not be read)."""

    mode: str
    stations: int
    lines: int | None
    cells: dict[str, int]


@dataclass(frozen=True, slots=True)
class AreaTransport:
    """The stations in an area, bus stops last (they would crowd out the rest
    of any capped list), each kind busiest first; and the lines calling at them:
    None when not asked for, or when the read failed (`lines_error`)."""

    stations: list[Station]
    by_mode: list[ModeService]
    cells_served: int
    lines: dict[str, Line] | None
    lines_error: str | None = None

    def lines_of_mode(self, mode: str) -> list[Line]:
        return [x for x in (self.lines or {}).values() if x.mode == mode]


def _line(raw: dict[str, Any]) -> Line:
    operator = " ".join(((raw.get("operator") or {}).get("name") or "").split())
    return Line(
        id=raw["id"],
        name=line_name(raw.get("name") or "", operator=operator),
        operator=operator,
        mode=raw.get("mode") or "",
        am_peak=(raw.get("trips_per_hour") or {}).get("am_peak") or 0.0,
    )


async def area_transport(
    data_api: DataApiClient, cells: list[str], *, with_lines: bool, mode: str | None
) -> AreaTransport:
    """The stations in `cells` and, `with_lines`, the lines calling at them;
    only `mode`'s when given. A station counts under every mode serving it.
    A failed lines read leaves the stations standing."""
    own = set(cells)
    coarser = sorted({r for c in cells if (r := h3.get_resolution(c)) < POPULATION_RESOLUTION})

    def area_cell(cell: str) -> str:
        return next((p for r in coarser if (p := h3.cell_to_parent(cell, r)) in own), cell)

    rows = await data_api.transit_in_cells("stations", cells)
    lines: dict[str, Line] | None = None
    lines_error = None
    if with_lines:
        try:
            lines = {x.id: x for x in map(_line, await data_api.transit_in_cells("lines", cells))}
        except DataApiError as exc:
            lines_error = str(exc)
    if lines is not None and mode is not None:
        lines = {k: x for k, x in lines.items() if x.mode == mode}
    # Labelled before narrowing, so a generic name still borrows a co-located
    # station's name of another type.
    labels = station_labels(rows, rows)
    stations = sorted(
        (
            Station(
                id=r["id"],
                label=labels[r["id"]],
                modes=tuple(r.get("modes") or ()),
                line_count=r.get("line_count") or 0,
                cell=area_cell(r["cell"]),
                lat=r.get("lat"),
                lng=r.get("lng"),
            )
            for r in rows
            if mode is None or mode in (r.get("modes") or ())
        ),
        key=lambda s: (s.modes == ("bus",), -s.line_count),
    )
    per_mode: dict[str, dict[str, int]] = {}
    for s in stations:
        for m in s.modes or ("unknown",):
            if mode is None or m == mode:
                counts = per_mode.setdefault(m, {})
                counts[s.cell] = counts.get(s.cell, 0) + 1
    line_modes = [x.mode for x in (lines or {}).values()]
    by_mode = sorted(
        (
            ModeService(m, sum(counts.values()), None if lines is None else line_modes.count(m), counts)
            for m, counts in per_mode.items()
        ),
        key=lambda m: -m.stations,
    )
    return AreaTransport(stations, by_mode, len({s.cell for s in stations}), lines, lines_error)


@dataclass(frozen=True, slots=True)
class Frequencies:
    """The stations whose records were read (`chosen`, busiest first, from
    `pool`), the records by id and the reads that failed. `others` is false
    when the busiest bus stops were read instead of other stations."""

    pool: list[Station]
    chosen: list[Station]
    records: dict[str, dict[str, Any]]
    failed: dict[str, str]
    others: bool


# Failures in a row, with nothing read yet, after which the route is taken
# to be down rather than missing single stations.
_GIVE_UP_AFTER = 3


async def frequencies(
    data_api: DataApiClient, transport: AreaTransport, *, station_type: str | None
) -> Frequencies:
    """The lines and frequencies at the busiest non-bus stations, rail and the
    like before coach stops, else at the busiest bus stops."""
    # Stable, so each kind keeps its busiest-first order.
    others = (
        []
        if station_type == "bus"
        else sorted((s for s in transport.stations if s.modes != ("bus",)), key=lambda s: "coach" in s.modes)
    )
    # Bus stops by lines alone: a quiet stop that also serves a tram isn't busier.
    bus = sorted(transport.stations, key=lambda s: -s.line_count)
    pool, cap = (others, MAX_FREQUENCY_STATIONS) if others else (bus, MAX_FREQUENCY_BUS_STOPS)
    records: dict[str, dict[str, Any]] = {}
    failed: dict[str, str] = {}
    for s in pool[:cap]:
        try:
            records[s.id] = await data_api.pt_station(s.id)
        except DataApiError as exc:
            failed[s.id] = str(exc)
            if not records and len(failed) >= _GIVE_UP_AFTER:
                break
    return Frequencies(pool, pool[:cap], records, failed, bool(others))


@dataclass(frozen=True, slots=True)
class Coverage:
    """An area's cells split by whether a `stop` is within a walk, both sides
    on one `measure`: census residents where the country has a census (as the
    national figure counts them), else the modelled estimate."""

    stop: str
    measure: Measure
    covered: dict[str, int]
    uncovered: dict[str, int]
    # Cells the population layer holds a row for: zero people over no rows is
    # an area nobody lives in, over rows a join that came back empty.
    matched_cells: int
    # Cells with no population figure; they add nobody to either side.
    unmeasured_cells: int
    national: float | None = None

    @property
    def covered_population(self) -> int:
        return sum(self.covered.values())

    @property
    def total_population(self) -> int:
        return self.covered_population + sum(self.uncovered.values())

    @property
    def covered_pct(self) -> float | None:
        total = self.total_population
        return 100 * self.covered_population / total if total else None

    @property
    def evidence(self) -> str:
        """Why the share has no denominator, from what the population layer holds."""
        cells = len(self.covered) + len(self.uncovered)
        if not self.matched_cells:
            return f"it holds no rows at all for these {cells:,} cells"
        return (
            f"it holds rows for {self.matched_cells:,} of these {cells:,} cells and every one "
            "is zero: the population data is empty here, which needn't mean nobody lives there"
        )


async def area_coverage(data_api: DataApiClient, cells: list[str], *, country: str, target: str) -> Coverage:
    """Who in `cells` lives within a walk of a `target` stop, and the country's
    share on the same measure when there is a share to set beside it."""
    walkable = await data_api.walkable_cells(cells, target=target)
    census = await data_api.population_cells(cells, country=country)
    measure: Measure = "residents" if any(c.residents is not None for c in census.values()) else "population"
    people = cell_people(census, measure)
    coverage = Coverage(
        stop=STOPS[target],
        measure=measure,
        covered={c: people.get(c, 0) for c in cells if c in walkable},
        uncovered={c: people.get(c, 0) for c in cells if c not in walkable},
        matched_cells=len(census),
        unmeasured_cells=sum(c not in people for c in cells),
    )
    if coverage.covered_pct is None:
        return coverage
    try:
        national = await data_api.national_coverage(country, target=target)
    except DataApiError:
        national = None
    return replace(coverage, national=national)


@dataclass(frozen=True, slots=True)
class AreaTransit:
    """What `include` asked of an area. `coverage` is set with no share when
    nobody is counted there; `coverage_unread` says why there is no coverage
    at all, and `coverage_retry` whether asking again may help."""

    transport: AreaTransport | None = None
    frequencies: Frequencies | None = None
    coverage: Coverage | None = None
    coverage_unread: str | None = None
    coverage_retry: bool = False


async def area_transit(
    data_api: DataApiClient,
    cells: list[str],
    *,
    country: str,
    parts: Sequence[Part],
    station_type: str | None,
    what: str,
) -> AreaTransit:
    """The parts of an area's public transport `parts` names, narrowed to one
    `station_type` when given; `what` names the area in a refusal. A coverage
    read that fails is the answer when coverage is all that was asked."""
    if station_type is not None:
        await require_station_type(data_api, station_type, country)
    transport = freq = None
    if "stations" in parts or "frequencies" in parts:
        transport = await area_transport(data_api, cells, with_lines="stations" in parts, mode=station_type)
        if not transport.stations:
            await require_transit_data(data_api, country, what=what)
        elif "frequencies" in parts:
            freq = await frequencies(data_api, transport, station_type=station_type)
    if "coverage" not in parts:
        return AreaTransit(transport, freq)
    target = coverage_target(station_type)
    if target is None:
        assert station_type is not None
        return AreaTransit(transport, freq, coverage_unread=unmeasurable(station_type))
    # A known `station_type` already proves the country carries stations.
    if station_type is None:
        await require_transit_data(data_api, country, what=what)
    try:
        coverage = await area_coverage(data_api, cells, country=country, target=target)
    except Unmeasurable as exc:
        return AreaTransit(transport, freq, coverage_unread=str(exc))
    except DataApiError as exc:
        if transport is None:
            raise
        return AreaTransit(transport, freq, coverage_unread=str(exc), coverage_retry=True)
    return AreaTransit(transport, freq, coverage)


@dataclass(frozen=True, slots=True)
class Ranking:
    """The most populous divisions of one type, sorted by the share of their
    people within a walk of a `stop`."""

    stop: str
    divisions: list[BoundaryReach]


async def rank_divisions(
    data_api: DataApiClient,
    *,
    country: str,
    division_type: str,
    station_type: str | None,
    limit: int,
) -> Ranking:
    """The `limit` most populous divisions of `country` of `division_type`,
    then sorted by coverage."""
    if station_type is not None:
        await require_station_type(data_api, station_type, country)
    cannot = f"Can't rank {country}'s divisions by transit coverage"
    target = coverage_target(station_type)
    if target is None:
        assert station_type is not None
        raise InputError(f"{cannot}: {unmeasurable(station_type)}.")
    # `all` and `cell` group too, into rows that are no division.
    known = await data_api.boundary_types(country=country.lower())
    if division_type not in known:
        if not known:
            raise InputError(
                f"{country} has no divisions in the Data API; `coverage://countries` lists "
                "the countries that do."
            )
        raise InputError(
            f"Unknown division type {division_type!r}. {country} has: "
            + ", ".join(f"`{t}`" for t in known)
            + "."
        )
    reach = await data_api.coverage_by_boundary(country, type=division_type, target=target)
    # Nobody covered anywhere is how a country without transit data looks.
    if station_type is None and not any(r.within for r in reach):
        await require_transit_data(data_api, country, what=f"every division of {country}")
    if not reach:
        raise InputError(f"{cannot}: walking-reach data isn't available for {country}.")
    populous = sorted((r for r in reach if r.population), key=lambda r: -r.population)[:limit]
    if not populous:
        raise InputError(
            no_denominator(
                what=f"every division of {country}",
                evidence="the population data is empty there, which needn't mean nobody lives there",
            )
        )
    populous.sort(key=lambda r: -r.within / r.population)
    return Ranking(STOPS[target], populous)
