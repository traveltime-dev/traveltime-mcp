"""`isochrone`: everywhere within a travel time of the origins, as rings of
H3 cells joined to population or as TravelTime's polygons."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from traveltime_mcp.clients.data_api import POPULATION_RESOLUTION, DataApiError, population_max_cells
from traveltime_mcp.clients.traveltime import (
    MAX_FAST_TRAVEL_TIME_S,
    SCHEDULED_MODES,
    SHAPE_COMBINE_MAX_ORIGINS,
    SHAPE_MAX_TRAVEL_TIME_S,
    WIDER_SNAP,
    Combine,
    DetailLevel,
    Mode,
    RejectedOrigin,
    h3_max_travel_time_s,
)
from traveltime_mcp.context import AppContext
from traveltime_mcp.core.area_sets import MAX_CELLS
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.resolution import REFERENCE_CELL, ceiling_hint, cell_size, pick_resolution
from traveltime_mcp.core.shapes import TooManyCells, area_km2, holes, parts, polygon_cells, vertices
from traveltime_mcp.core.text import plural
from traveltime_mcp.core.timing import JourneyOptions, Timing
from traveltime_mcp.engine.area_stats import RES_NINE_LAYERS
from traveltime_mcp.engine.countries import place_each
from traveltime_mcp.engine.isochrone import Reach, Ring, Rings, polygons, reach, rings
from traveltime_mcp.engine.matrix import CHECK_THE_POINT, not_served
from traveltime_mcp.errors import InputError
from traveltime_mcp.results import records
from traveltime_mcp.results.records import Area, Shape, Table
from traveltime_mcp.tools.export import export_if_large
from traveltime_mcp.tools.output import (
    WRITES_FILES,
    Missing,
    Reply,
    StrictModel,
    ToolOutput,
    fits_inline,
    journey_basis,
    structured,
)
from traveltime_mcp.tools.params import (
    SEARCH_MINUTES,
    ArrivalTime,
    AvoidRoads,
    Country,
    DepartureTime,
    IncludeRoads,
    MaxChanges,
    Points,
    RangeMinutes,
    SnapPenalty,
    SnapThreshold,
    Traffic,
    TravelMode,
    WalkingMinutes,
    journey_options,
)
from traveltime_mcp.tools.points import PointList, read_points

EXPORT_EACH = "`export` shows any one, by its id on the last line"


class CatchmentSummary(StrictModel):
    output: Literal["cells"] = "cells"
    combine: Combine
    mode: Mode
    origins: int
    origins_dropped: int
    bands_minutes: list[int]
    country: str | None = None
    resolution: int
    cell_size: str
    cells: int = Field(description="cells across every ring")
    population: int | None = Field(
        default=None, description="across every ring, when every ring has it on one basis"
    )


class RingRow(StrictModel):
    area_id: str
    origin_id: str | None = Field(default=None, description="the ring's one origin's own id")
    origin: str | None = Field(default=None, description="the ring's one origin's name")
    band: str
    lower_minutes: int
    upper_minutes: int
    cells: int
    population: int | None = None
    population_basis: str | None = None


class ShapeSummary(StrictModel):
    output: Literal["polygon", "cells"] = Field(description="cells: an isodistance also stored as cells")
    measure: Literal["time", "distance"]
    combine: Combine
    mode: Mode
    origins: int
    origins_dropped: int
    bands_minutes: list[int] | None = None
    bands_metres: list[int] | None = None
    shapes: int
    geometry_inline: bool = Field(description="whether `data` carries each shape's GeoJSON")


class ShapeRow(StrictModel):
    shape_id: str
    area_id: str | None = Field(
        default=None, description='the shape as an `area_` of res-9 cells (`output="cells"` only)'
    )
    cells: int | None = None
    band: str
    minutes: int | None = None
    metres: int | None = None
    origin: str | None = Field(default=None, description="each: the origin this shape is from")
    area_km2: float
    parts: int = Field(description="separate polygons in the shape")
    holes: int
    vertices: int
    geometry: dict[str, Any] | None = Field(
        default=None, description="GeoJSON MultiPolygon ([lng, lat]), when small enough inline"
    )


class IsochroneIds(StrictModel):
    table_id: str | None = Field(default=None, description="each: the rows, when not inline")
    shape_ids: list[str] | None = Field(default=None, description="polygon: one per shape")
    area_ids: list[str] | None = Field(
        default=None, description="cells: one per ring, or one per isodistance shape"
    )
    files: list[str] | None = Field(
        default=None,
        description="each ring's cells as CSV, or each shape as GeoJSON, where too large to return inline",
    )
    file: str | None = Field(default=None, description="each: the rows as CSV, when not inline")


class IsochroneOutput(ToolOutput):
    summary: CatchmentSummary | ShapeSummary | None = None
    data: list[RingRow] | list[ShapeRow] | None = Field(
        default=None, description="cells: one row per ring; polygon: one row per shape"
    )
    ids: IsochroneIds | None = None


@dataclass(frozen=True)
class _Origins:
    """The origins as read, the caller's name for a set of them, and the
    country a stored id or the caller fixed."""

    points: list[Point]
    group: str | None
    country: str | None
    missing: list[Missing]


@dataclass(frozen=True)
class _Searched:
    """A cells search done: what each origin reached, where each origin is
    placed, and the notes so far."""

    origins: _Origins
    mode: Mode
    timing: Timing
    found: Reach
    placed: list[str | DataApiError | None]
    bands: list[int]
    grid: int
    include_population: bool
    notes: list[str]


def _label(p: Point) -> str:
    return p.name or p.id or f"{p.lat:.5f}, {p.lng:.5f}"


def _listed(labels: list[str], limit: int = 10) -> str:
    return ", ".join(labels[:limit]) + (f" and {len(labels) - limit:,} more" if len(labels) > limit else "")


def _from(p: Point) -> str:
    return f"from {p.name + ' ' if p.name else ''}({p.lat:.5f}, {p.lng:.5f})"


def _named(points: list[Point], rejected: list[RejectedOrigin]) -> str:
    """The rejected origins as the caller gave them: the error names a
    position in the batch, which the caller cannot act on."""

    def one(o: RejectedOrigin) -> str:
        here = f"{o.lat:.5f},{o.lng:.5f}"
        name = next((p.name for p in points if (p.lat, p.lng) == (o.lat, o.lng)), None)
        return f"{name} ({here})" if name else here

    return ", ".join(one(o) for o in rejected)


def _refused(points: list[Point], rejected: list[RejectedOrigin], mode: Mode) -> tuple[str, str]:
    """Why the origins were refused, and what to try."""
    road = [o for o in rejected if not o.unserved]
    unserved = [o for o in rejected if o.unserved]
    parts = []
    if road:
        parts.append(f"no {mode} road within reach of {_named(points, road)}")
    if unserved:
        parts.append(not_served(mode, _named(points, unserved)))
    if not road:
        return "; ".join(parts), CHECK_THE_POINT
    how = f"try another mode or move the origin to a road; or {WIDER_SNAP}"
    return "; ".join(parts), f"check the point is where it should be, {how}" if unserved else how


def _all_rejected(points: list[Point], rejected: list[RejectedOrigin], mode: Mode) -> InputError:
    which = "the origin" if len(points) == 1 else f"any of the {len(points)} origins"
    if not any(o.unserved for o in rejected):
        return InputError(
            f"No {mode} road within reach of {which}: {_named(points, rejected)}. Walking and cycling "
            f"reach places {mode} cannot — try another mode or move the origin onto a road; or {WIDER_SNAP}."
        )
    why, how = _refused(points, rejected, mode)
    return InputError(f"TravelTime refused to search from {which}: {why}. {how[0].upper()}{how[1:]}.")


def _rejected_missing(points: list[Point], rejected: list[RejectedOrigin], mode: Mode) -> list[Missing]:
    """What the result no longer covers, so it never reads as every origin's."""
    if not rejected:
        return []
    why, how = _refused(points, rejected, mode)
    return [
        Missing(
            what=f"{len(rejected)} of {len(points)} origins",
            why=f"{why}; the result covers the rest",
            how_to_get_it=how,
        )
    ]


def _nothing_reached(points: list[Point], found: Reach, mode: Mode, minutes: int) -> InputError:
    """The searches ran and came back empty: not every origin refused."""
    dropped = (
        f" ({len(found.rejected)} dropped: {_refused(points, found.rejected, mode)[0]})"
        if found.rejected
        else ""
    )
    which = "the origin" if len(points) == 1 else f"the {len(points)} origins"
    longer = (
        f"Try a longer budget, e.g. `bands_minutes=[{min(minutes * 2, 60)}]`, or another `mode`."
        if minutes < 60
        else "Try another `mode`."
    )
    return InputError(f"No cells within {minutes} min {mode} of {which}{dropped}. {longer}")


def _unplaced(what: str, error: DataApiError | None) -> Missing:
    if error is not None:
        return Missing(what=what, why=str(error))
    return Missing(
        what=what,
        why="the point is outside the countries the Data API covers",
        how_to_get_it="pass `country` if the point is in a served one (`coverage://countries`)",
    )


def _bands(values: list[int], unit: str) -> list[int]:
    if not values or values != sorted(values) or values[0] <= 0 or len(set(values)) != len(values):
        example = "`bands_minutes=[20, 40]`" if unit == "bands_minutes" else "`bands_metres=[1000, 5000]`"
        raise InputError(
            f"`{unit}` must be an ascending list of positive numbers; got {values}. Pass e.g. {example}."
        )
    return values


def _grouped(group: str | None, label: str) -> str:
    """A stored label led by the caller's `name`, which labels a set of origins."""
    return f"{group} — {label}" if group else label


def _tag(country: str | None) -> str:
    return f" ({country})" if country else ""


def _nine_note(minutes: int, timing: Timing) -> str:
    """What a coarser catchment can't feed, and how to get resolution 9."""
    ceiling = h3_max_travel_time_s(POPULATION_RESOLUTION, timing.tier)
    how = (
        f"pass `resolution={POPULATION_RESOLUTION}`"
        if minutes * 60 <= ceiling
        else f"which the {timing.tier.capitalize()} endpoint serves up to {ceiling // 60} min"
    )
    return f"{RES_NINE_LAYERS} need resolution {POPULATION_RESOLUTION} ({how})."


def _per_cell_missing(resolution: int) -> Missing:
    """Rings with a population total but not each cell's: the map and the
    export show travel time alone until `area_data` reads them."""
    return Missing(
        what="per-cell population",
        why=f"population is counted on the resolution {POPULATION_RESOLUTION} grid, so a "
        f"resolution {resolution} catchment carries ring totals"
        if resolution != POPULATION_RESOLUTION
        else "not available for this request; the totals stand",
        how_to_get_it='`area_data` with `layers=["population"]` on a ring\'s area_id, then '
        "`make_map` or `export` on the id it returns",
    )


def _too_big_why(cells: int, resolution: int) -> str:
    return (
        f"{cells:,} cells in one band, past the {population_max_cells(resolution):,} a population "
        f"join takes at resolution {resolution}"
    )


def _ring_line(r: RingRow, shared: str | None, lead: str = "") -> str:
    """A ring's text row; its population's basis when the rings don't share one."""
    people = "" if r.population is None else f", {r.population:,} people"
    if people and not shared:
        people += f" ({r.population_basis})"
    return f"{lead}{r.band}: {r.cells:,} cells{people} — `{r.area_id}`"


def _shared_basis(joined: list[Ring]) -> str | None:
    """One caption for rings fetched apart, given only when they agree."""
    bases = {r.census.basis for r in joined if r.census and (r.census.people or 0) > 0}
    return bases.pop() if len(bases) == 1 else None


def _ring(
    app: AppContext,
    ring: Ring,
    *,
    label: str,
    origins: tuple[Point, ...],
    country: str | None,
    mode: Mode,
    timing: Timing,
    search_minutes: int,
    name: str | None = None,
    intersection: bool = False,
) -> RingRow:
    """Store one ring as an `area_` and give its row."""
    band, census = ring.band, ring.census
    area = Area(
        cells=dict(band.cells),
        country=country,
        mode=mode,
        band=records.Band(
            lower_minutes=band.lower_minutes, upper_minutes=band.upper_minutes, search_minutes=search_minutes
        ),
        origins=origins,
        name=name,
        intersection=intersection,
        timing=timing,
        census=census,
        cell_population=ring.cell_population,
        cell_population_measure=census.measure if census and ring.cell_population is not None else None,
        cell_population_basis=census.basis if census and ring.cell_population is not None else None,
    )
    people = census.people if census else None
    return RingRow(
        area_id=app.store.put(area, label),
        origin_id=origins[0].id if len(origins) == 1 else None,
        origin=origins[0].name if len(origins) == 1 else None,
        band=band.label,
        lower_minutes=band.lower_minutes,
        upper_minutes=band.upper_minutes,
        cells=len(band.cells),
        population=people,
        population_basis=census.basis if census and people is not None else None,
    )


async def _origins(
    app: AppContext, items: list[dict[str, Any]], *, name: str | None, country: str | None, maximum: int
) -> _Origins:
    read: PointList = await read_points(app, items, param="origins", maximum=maximum)
    points = read.points
    if name and len(points) == 1:
        # The caller's name for its one origin beats a geocoded label.
        points = [replace(points[0], name=name)]
    fixed = (read.country or country or "").upper() or None
    return _Origins(points, name if len(points) > 1 else None, fixed, read.missing)


async def _cells(
    app: AppContext,
    items: list[dict[str, Any]],
    *,
    name: str | None,
    mode: Mode,
    options: JourneyOptions,
    bands: list[int],
    combine: Combine,
    country: str | None,
    include_population: bool,
    resolution: int | None,
    notes: list[str],
) -> Reply:
    budget = max(bands)
    timing = options.resolve(budget_minutes=budget)
    grid, chosen = pick_resolution(mode, budget * 60, tier=timing.tier, requested=resolution)
    ceiling = h3_max_travel_time_s(grid, timing.tier)
    if budget * 60 > ceiling:
        raise InputError(
            f"bands_minutes must be 1..{ceiling // 60} at resolution {grid} on the "
            f"{timing.tier.capitalize()} endpoint; got {budget}. Pass e.g. "
            f"`bands_minutes=[{min(15, ceiling // 60)}]`." + ceiling_hint(timing.tier)
        )
    origins = await _origins(
        app, items, name=name, country=country, maximum=app.config.traveltime_hpm * SEARCH_MINUTES
    )
    points = origins.points
    if timing.chosen_time:
        # The morning it chose is the origins' own, now they are known.
        timing = options.resolve(budget_minutes=budget, places=[(p.lat, p.lng) for p in points])
    found = await reach(
        app.traveltime(), points, mode=mode, minutes=budget, resolution=grid, search=timing.search
    )
    if len(found.rejected) == len(points):
        raise _all_rejected(points, found.rejected, mode)
    # One origin's country labels them all, unless each is joined in its own.
    placed: list[str | DataApiError | None] = [origins.country] * len(points)
    if origins.country is None:
        located = [(p.lat, p.lng) for p in (points if include_population else points[:1])]
        placed = await place_each(app.data_api(), app.countries, located)
        placed *= len(points) // len(placed)
    notes.insert(
        0,
        (
            f"From {'one search' if len(points) == 1 else 'one search per origin'} at {budget} min, H3 "
            f"resolution {grid}"
            + (f" (chosen for a {budget} min {mode} budget)" if chosen else "")
            + f", cells {cell_size(grid)}."
        ),
    )
    if grid != POPULATION_RESOLUTION:
        notes.append(_nine_note(budget, timing))
    if len(bands) > 1:
        notes.append("Band extents follow the largest band, not each band alone.")
    searched = _Searched(origins, mode, timing, found, placed, bands, grid, include_population, notes)
    if combine == "each":
        return await _each(app, searched)
    return await _together(app, searched, intersect=combine == "intersection")


async def _together(app: AppContext, s: _Searched, *, intersect: bool) -> Reply:
    """One catchment for every origin: where any of them reaches, or all."""
    points, group, budget = s.origins.points, s.origins.group, max(s.bands)
    cells = s.found.intersection() if intersect else s.found.union()
    if not cells:
        left = len(points) - len(s.found.rejected)
        if intersect and left > 1:
            raise InputError(
                f"Nowhere is within {budget} min {s.mode} of all {left} origins: their catchments "
                "do not all overlap, so the area every one of them reaches is empty (0 people). A "
                "longer budget (bands_minutes=[20, 25, 30] shows where it starts), or "
                "combine='union' for where any of them reaches."
            )
        raise _nothing_reached(points, s.found, s.mode, budget)
    missing = [*s.origins.missing]
    countries = sorted({c for c in s.placed if isinstance(c, str)})
    first = s.placed[0]
    country = first if isinstance(first, str) and len(countries) == 1 else None
    if s.include_population and not isinstance(first, str):
        missing.append(_unplaced("population", first))
    elif s.include_population and len(countries) > 1:
        missing.append(
            Missing(
                what="population",
                why=f"the origins span {' and '.join(countries)}, and population is read one country "
                "at a time, so a joined figure would count only one side",
                how_to_get_it="run one catchment per country",
            )
        )
    joined: Rings = await rings(
        app.data_api(), cells, s.bands, resolution=s.grid, country=country if s.include_population else None
    )
    if joined.too_big is not None:
        missing.append(
            Missing(
                what="population",
                why=f"this catchment has {_too_big_why(joined.too_big, s.grid)}, so the cells come "
                "back alone",
                how_to_get_it="ask for a shorter budget, or cut a band to a smaller area (intersect it "
                "with a `divisions` area via `combine`) and run `area_data` on it",
            )
        )
    if joined.error is not None:
        missing.append(Missing(what="population", why=str(joined.error)))
    if any(r.census is not None and r.cell_population is None for r in joined.rings):
        missing.append(_per_cell_missing(s.grid))
    missing += _rejected_missing(points, s.found.rejected, s.mode)
    if len(points) > 1:
        s.notes.append(
            "Intersection: only cells every origin reaches, each valued by its slowest origin, so a "
            "ring is where all of them are within its band."
            if intersect
            else "Each cell is valued by its fastest origin."
        )
    of = "" if len(points) == 1 else f" of {len(points)} origins" + (" (all reach)" if intersect else "")
    rows = [
        _ring(
            app,
            ring,
            label=_grouped(group, f"{ring.band.label} {s.mode} catchment{of}{_tag(country)}"),
            origins=tuple(points),
            country=country,
            mode=s.mode,
            timing=s.timing,
            search_minutes=budget,
            name=group,
            intersection=intersect and len(points) > 1,
        )
        for ring in joined.rings
    ]
    files = [f for r in rows if (f := await export_if_large(app, r.area_id))]
    shared = _shared_basis(joined.rings)
    pops = [r.population for r in rows]
    total = sum(p for p in pops if p is not None) if shared and None not in pops else None
    cell_count = sum(r.cells for r in rows)
    return Reply(
        IsochroneOutput(
            summary=CatchmentSummary(
                combine="intersection" if intersect else "union",
                mode=s.mode,
                origins=len(points),
                origins_dropped=len(s.found.rejected),
                bands_minutes=s.bands,
                country=country,
                resolution=s.grid,
                cell_size=cell_size(s.grid),
                cells=cell_count,
                population=total,
            ),
            data=rows,
            ids=IsochroneIds(area_ids=[r.area_id for r in rows], files=[f.path for f in files] or None),
            basis=journey_basis(
                s.mode,
                s.timing,
                endpoint=s.timing.endpoint("H3"),
                resolution=s.grid,
                population_basis=shared,
                notes=s.notes,
            ),
            missing=missing,
        ),
        head=[
            f"Catchment{f' {group!r}' if group else ''}: {s.mode} "
            + (
                _from(points[0])
                if len(points) == 1
                else f"from {'all of ' if intersect else ''}{len(points)} origins"
            )
            + f"{', ' + country if country else ''} — {plural(len(rows), 'ring')}, {cell_count:,} cells"
            + (f", {total:,} people, {shared}" if total is not None else "")
            + "."
        ],
        rows=[_ring_line(r, shared) for r in rows],
        more=lambda n: f"… {n} more rings; {EXPORT_EACH}",
        files=files,
    )


async def _each(app: AppContext, s: _Searched) -> Reply:
    """Each origin's rings cut, joined and stored on their own, in its own
    country, so a portfolio's figures come back per store."""
    points, group, budget = s.origins.points, s.origins.group, max(s.bands)
    served = [i for i, cells in enumerate(s.found.each) if cells is not None]
    reached = [(i, cells) for i, cells in enumerate(s.found.each) if cells]
    if not reached:
        raise _nothing_reached(points, s.found, s.mode, budget)
    countries = [c if isinstance(c, str) else None for c in s.placed]
    joined = await asyncio.gather(
        *(
            rings(
                app.data_api(),
                cells,
                s.bands,
                resolution=s.grid,
                country=countries[i] if s.include_population else None,
            )
            for i, cells in reached
        )
    )
    labels = [_label(p) for p in points]
    s.notes.append(
        "Each origin's rings stand alone: catchments overlap, so the rings are not summed into one "
        "population. For where any of them reaches, combine='union'."
    )
    missing = [*s.origins.missing]

    def short(what: str, which: list[int], why: str, how: str | None = None) -> None:
        if which:
            missing.append(
                Missing(
                    what=f"{what} for {len(which)} of {len(served)} origins",
                    why=f"{why}: {_listed([labels[i] for i in which])}",
                    how_to_get_it=how,
                )
            )

    if s.include_population:
        short(
            "population",
            [i for i, _ in reached if s.placed[i] is None],
            "outside the countries the Data API covers",
            "pass `country` if they are in a served one (`coverage://countries`)",
        )
        errors: dict[str, list[int]] = {}
        for i, _ in reached:
            if isinstance(s.placed[i], DataApiError):
                errors.setdefault(str(s.placed[i]), []).append(i)
        for (i, _), outcome in zip(reached, joined, strict=True):
            if outcome.error is not None:
                errors.setdefault(str(outcome.error), []).append(i)
        for why, which in errors.items():
            short("population", which, why)
        short(
            "population",
            [i for (i, _), r in zip(reached, joined, strict=True) if r.too_big],
            f"past the {population_max_cells(s.grid):,} cells a population join takes at resolution "
            f"{s.grid}; their rings come back without it, the rest are joined",
            "a shorter budget for those origins",
        )
    if any(r.census is not None and r.cell_population is None for o in joined for r in o.rings):
        missing.append(_per_cell_missing(s.grid))
    short(
        "rings",
        [i for i in served if not s.found.each[i]],
        f"nothing within {budget} min {s.mode}",
        "a longer budget or another mode",
    )
    missing += _rejected_missing(points, s.found.rejected, s.mode)

    rows = [
        _ring(
            app,
            ring,
            label=_grouped(
                group, f"{ring.band.label} {s.mode} catchment from {labels[i]}{_tag(countries[i])}"
            ),
            origins=(points[i],),
            country=countries[i],
            mode=s.mode,
            timing=s.timing,
            search_minutes=budget,
        )
        for (i, _), outcome in zip(reached, joined, strict=True)
        for ring in outcome.rings
    ]
    shared = _shared_basis([r for o in joined for r in o.rings])
    if shared:
        # Said once in `basis.population_basis` rather than on every row.
        rows = [r.model_copy(update={"population_basis": None}) for r in rows]
    inline = fits_inline(rows)
    files = [f for r in rows if (f := await export_if_large(app, r.area_id))]
    table_id = None
    table = None
    if not inline:
        header = (
            "origin_id",
            "origin",
            "band",
            "lower_minutes",
            "upper_minutes",
            "cells",
            "population",
            "population_basis",
            "area_id",
        )
        table_id = app.store.put(
            Table(
                header=header,
                rows=tuple(
                    tuple(
                        getattr(r, k)
                        if k != "population_basis" or r.population is None
                        else r.population_basis or shared
                        for k in header
                    )
                    for r in rows
                ),
            ),
            f"{len(rows)} rings from each of {len(points)} origins",
        )
        table = await export_if_large(app, table_id, inline=False)
    named = sorted({c for c in countries if c})
    return Reply(
        IsochroneOutput(
            summary=CatchmentSummary(
                combine="each",
                mode=s.mode,
                origins=len(points),
                origins_dropped=len(s.found.rejected),
                bands_minutes=s.bands,
                country=named[0] if len(named) == 1 else None,
                resolution=s.grid,
                cell_size=cell_size(s.grid),
                cells=sum(r.cells for r in rows),
            ),
            data=rows if inline else None,
            ids=IsochroneIds(
                table_id=table_id,
                area_ids=[r.area_id for r in rows],
                files=[f.path for f in files] or None,
                file=table.path if table else None,
            ),
            basis=journey_basis(
                s.mode,
                s.timing,
                endpoint=s.timing.endpoint("H3"),
                resolution=s.grid,
                population_basis=shared,
                notes=s.notes,
            ),
            missing=missing,
        ),
        head=[
            f"Catchments{f' {group!r}' if group else ''}: {s.mode} from each of {len(points)} origins"
            f"{', ' + ', '.join(named) if named else ''} — {plural(len(rows), 'ring')}, one set per "
            "origin" + (f", population as {shared}" if shared else "") + "."
        ],
        rows=[
            _ring_line(r, shared, lead=f"{' '.join(x for x in (r.origin_id, r.origin) if x) or 'origin'} ")
            for r in rows
        ],
        more=lambda n: (
            f"… {n} more rings" + (" in the file on the last line" if table else f"; {EXPORT_EACH}")
        ),
        files=[*files, table] if table else files,
    )


def _limit_label(limit: int, by_time: bool) -> str:
    if by_time:
        return f"0–{limit} min"
    return f"0–{limit / 1000:g} km" if limit >= 1000 else f"0–{limit} m"


async def _polygon(
    app: AppContext,
    items: list[dict[str, Any]],
    *,
    name: str | None,
    mode: Mode,
    options: JourneyOptions,
    limits: list[int],
    by_time: bool,
    combine: Combine,
    country: str | None,
    include_population: bool,
    resolution: int | None,
    level_of_detail: DetailLevel | None,
    no_holes: bool,
    as_cells: bool,
) -> Reply:
    """TravelTime's time-map or distance-map shape, stored as `shape_`
    results; joins nothing, unless `as_cells`, when each shape is also filled
    with res-9 cells and stored as an `area_` (an isodistance's only route to
    cells)."""
    if not by_time and mode in SCHEDULED_MODES:
        raise InputError(
            f"An isodistance (bands_metres) is driving, walking or cycling; {mode} has no "
            "distance map. Use bands_minutes for its isochrone."
        )
    custom_only = None if by_time else "an isodistance (bands_metres)"
    timing = options.resolve(budget_minutes=max(limits) if by_time else None, custom_only=custom_only)
    top = SHAPE_MAX_TRAVEL_TIME_S[timing.tier] // 60
    if by_time and max(limits) > top:
        raise InputError(
            f"bands_minutes must be 1..{top} for a polygon on the {timing.tier.capitalize()} "
            f"endpoint; got {max(limits)}. Pass e.g. `bands_minutes=[15, 30]`."
            + (
                " A departure_time or arrival_time goes to Custom, which allows "
                f"{SHAPE_MAX_TRAVEL_TIME_S['custom'] // 60}."
                if timing.tier == "core"
                else ""
            )
        )
    origins = await _origins(
        app,
        items,
        name=name,
        country=country,
        maximum=max(1, app.config.traveltime_hpm * SEARCH_MINUTES // len(limits)),
    )
    points, group = origins.points, origins.group
    if timing.chosen_time:
        timing = options.resolve(
            budget_minutes=max(limits) if by_time else None,
            custom_only=custom_only,
            places=[(p.lat, p.lng) for p in points],
        )
    missing = [*origins.missing]
    if combine != "each" and len(points) > SHAPE_COMBINE_MAX_ORIGINS:
        if combine == "intersection":
            cells = (
                "output='cells' with combine='intersection' (no such limit, and it joins population), or "
                if by_time
                else ""
            )
            raise InputError(
                "A polygon intersection is worked out by TravelTime inside one request, which takes "
                f"at most {SHAPE_COMBINE_MAX_ORIGINS} origins; this has {len(points)}. Use {cells}"
                f"split the origins into groups of {SHAPE_COMBINE_MAX_ORIGINS}."
            )
        # The separate shapes still show where any origin reaches.
        combine = "each"
        missing.append(
            Missing(
                what="one combined shape",
                why=f"one shape combines up to {SHAPE_COMBINE_MAX_ORIGINS} origins; these {len(points)} "
                "come back as one shape per origin, covering the same ground with overlaps",
                how_to_get_it=(
                    "output='cells' for one union of any number of origins, or " if by_time else ""
                )
                + f"at most {SHAPE_COMBINE_MAX_ORIGINS} origins per call",
            )
        )
    drawn = await polygons(
        app.traveltime(),
        points,
        mode=mode,
        limits=limits,
        by_time=by_time,
        combine=combine,
        search=timing.search,
        level_of_detail=level_of_detail,
        no_holes=no_holes,
    )
    if len(drawn.rejected) == len(points):
        raise _all_rejected(points, drawn.rejected, mode)
    what, endpoint = ("isochrone", "time map") if by_time else ("isodistance", "distance map")
    notes = [
        f"An {what} polygon from TravelTime's {endpoint} endpoint: one search per origin per band. "
        "Its edge follows the road network rather than H3 cells, so it differs slightly from a "
        "cells catchment."
    ]
    if len(limits) > 1:
        notes.append(
            "Each band is its own full shape from the origin ("
            + ", ".join(_limit_label(x, by_time) for x in limits)
            + "), not a ring."
        )
    if combine != "each" and len(points) > 1:
        notes.append(
            "The API's union of the origins' shapes: everywhere any of them reaches."
            if combine == "union"
            else "The API's intersection of the origins' shapes: everywhere all of them reach."
        )
    if not by_time:
        notes.append("Distance is along the network for the mode (roads for driving), not straight-line.")
    if resolution is not None:
        notes.append(
            f"resolution ignored: the cells are res {POPULATION_RESOLUTION}."
            if as_cells
            else "resolution ignored: a polygon has no grid."
        )
    if as_cells:
        notes.append(
            "Each shape is also an `area_` of the res-9 cells whose centres fall inside it (edge "
            "approximate, no travel time). `area_data` gives its population."
        )
    elif include_population:
        # A time catchment is one cells search per origin; an isodistance one per origin per band.
        searches = len(points) * (1 if by_time else len(limits))
        rerun = (
            "run `isochrone` with output='cells'"
            if by_time
            else "run `isochrone` again with the same `bands_metres` and output='cells'"
        )
        missing.append(
            Missing(
                what="population and every other data layer",
                why="data is joined on H3 cells, and a polygon is a shape rather than cells",
                how_to_get_it=f"{rerun} (another {plural(searches, 'search', 'searches')}) for "
                "population, then `area_data` on its rings",
            )
        )
    missing += _rejected_missing(points, drawn.rejected, mode)

    rows: list[ShapeRow] = []
    for shape in drawn.shapes:
        own = points[shape.origin] if shape.origin is not None else None
        only = own or (points[0] if len(points) == 1 else None)
        of = (only.name or f"{only.lat:.5f}, {only.lng:.5f}") if only else None
        whose = (
            f" from {of}"
            if of
            else ""
            if combine == "each" or len(points) == 1
            else f" of {len(points)} origins ({'any' if combine == 'union' else 'all'})"
        )
        band = _limit_label(shape.limit, by_time)
        label = f"{band} {mode} {what}"
        stored_origins = (own,) if own else tuple(points)
        shape_id = app.store.put(
            Shape(
                geometry=shape.geometry["coordinates"],
                mode=mode,
                minutes=shape.limit if by_time else None,
                metres=None if by_time else shape.limit,
                combine=combine,
                origins=stored_origins,
                timing=timing,
            ),
            _grouped(group, label + whose),
        )
        area_id = filled = None
        if as_cells and parts(shape.geometry):
            try:
                filled = polygon_cells(shape.geometry, POPULATION_RESOLUTION, max_cells=MAX_CELLS)
            except TooManyCells as exc:
                # The search is spent and the shape stored: keep it, say why there are no cells.
                missing.append(
                    Missing(
                        what=f"cells for the {label}",
                        why=f"it would be {exc}",
                        how_to_get_it="a shorter distance",
                    )
                )
            else:
                if not filled:
                    missing.append(
                        Missing(
                            what=f"cells for the {label}",
                            why=f"it is too small to hold a res-{POPULATION_RESOLUTION} cell centre",
                            how_to_get_it="a longer distance",
                        )
                    )
            if filled:
                area_id = app.store.put(
                    Area(
                        cells=dict.fromkeys(filled),
                        mode=mode,
                        metres=shape.limit,
                        origins=stored_origins,
                        name=group,
                        country=origins.country,
                    ),
                    _grouped(group, f"{label} as cells{whose}"),
                )
        rows.append(
            ShapeRow(
                shape_id=shape_id,
                area_id=area_id,
                cells=len(filled) if area_id and filled else None,
                band=band,
                minutes=shape.limit if by_time else None,
                metres=None if by_time else shape.limit,
                origin=of if combine == "each" else None,
                area_km2=round(area_km2(shape.geometry), 2),
                parts=parts(shape.geometry),
                holes=holes(shape.geometry),
                vertices=vertices(shape.geometry),
                geometry=shape.geometry,
            )
        )
    inline = fits_inline(rows)
    files = [f for r in rows if (f := await export_if_large(app, r.shape_id, inline=inline))]
    if not inline:
        rows = [r.model_copy(update={"geometry": None}) for r in rows]
        notes.append(
            "The geometry is stored, not inline (too large): each shape is written as GeoJSON "
            "(`ids.files`), and `make_map` draws it."
        )
    empty = [r.band.removeprefix("0–") for r in rows if not r.parts]
    if empty and combine == "intersection":
        notes.append(
            f"An empty shape means nowhere is within {' / '.join(empty)} of every origin: their "
            "shapes do not all overlap."
        )
    how = {"each": "each of", "union": "any of", "intersection": "all of"}[combine]
    where = _from(points[0]) if len(points) == 1 else f"from {how} {len(points)} origins"
    return Reply(
        IsochroneOutput(
            summary=ShapeSummary(
                output="cells" if as_cells else "polygon",
                measure="time" if by_time else "distance",
                combine=combine,
                mode=mode,
                origins=len(points),
                origins_dropped=len(drawn.rejected),
                bands_minutes=limits if by_time else None,
                bands_metres=None if by_time else limits,
                shapes=len(rows),
                geometry_inline=inline,
            ),
            data=rows,
            ids=IsochroneIds(
                shape_ids=[r.shape_id for r in rows],
                area_ids=[r.area_id for r in rows if r.area_id] or None,
                files=[f.path for f in files] or None,
            ),
            basis=journey_basis(mode, timing, endpoint=timing.endpoint(endpoint), notes=notes),
            missing=missing,
        ),
        head=[
            f"{what.capitalize()} polygon{f' {group!r}' if group else ''}: {mode} {where} — "
            f"{plural(len(rows), 'shape')}."
        ],
        rows=[
            f"{r.band}{f' from {r.origin}' if r.origin else ''}: "
            + (
                f"empty — nowhere reached by every origin — `{r.shape_id}`"
                if not r.parts
                else f"{r.area_km2:,.1f} km², {plural(r.parts, 'part')} — `{r.shape_id}`"
                + (f"; {r.cells:,} cells `{r.area_id}`" if r.area_id and r.cells else "")
            )
            for r in rows
        ],
        more=lambda n: f"… {n} more shapes; {EXPORT_EACH}",
        files=files,
    )


def register(mcp: MCPServer, app: AppContext) -> None:
    @mcp.tool(annotations=WRITES_FILES)
    @structured(IsochroneOutput)
    async def isochrone(
        origins: Points,
        name: Annotated[
            str | None,
            Field(
                description='A label for the result, shown on maps ("Lyon store"); with several '
                "origins, it names the set."
            ),
        ] = None,
        mode: TravelMode = "driving",
        bands_minutes: Annotated[
            list[int] | None,
            Field(
                description="Ascending upper bounds in minutes, default [30]. Cells: [20, 40] gives a "
                "0–20 ring and a 20–40 ring, each its own `area_id`. A polygon: each band is a full "
                f"shape (0–20, 0–40), up to {SHAPE_MAX_TRAVEL_TIME_S['custom'] // 60}. Past "
                f"{MAX_FAST_TRAVEL_TIME_S // 60} the call runs on Custom. Pass just the budget the "
                "user named ([15] for a 15-minute walk); use bands only for a longer budget from one "
                "or a few origins, or to show how reach grows with time."
            ),
        ] = None,
        output: Annotated[
            Literal["cells", "polygon"] | None,
            Field(
                description="`cells` (default) joins population and the other data. `polygon` is "
                "TravelTime's smooth shape for a catchment only drawn or exported "
                '("draw an isochrone around my home"); it joins nothing.'
            ),
        ] = None,
        combine: Annotated[
            Combine | None,
            Field(
                description="How several origins merge: `union` (default; each cell timed by its "
                "fastest origin), `intersection` (only cells every origin reaches, timed by the "
                'slowest: "within 20 minutes of all three depots"), or `each` (every origin its own '
                "rings and population, stored per origin with its `name` and `id`)."
            ),
        ] = None,
        bands_metres: Annotated[
            list[int] | None,
            Field(
                description="Metres along the network instead of minutes, e.g. [5000]: an "
                'isodistance polygon (Custom). Add `output="cells"` to also store each shape as an '
                "`area_id` of res-9 cells for the data tools."
            ),
        ] = None,
        country: Country = None,
        include_population: Annotated[
            bool, Field(description="Cells only: join each ring to population and demographics.")
        ] = True,
        resolution: Annotated[
            int | None,
            Field(
                description=f"H3 grid, 6..9 ({REFERENCE_CELL}). Left unset, it follows the mode and "
                "budget, so a long catchment coarsens; population is read on any grid. Pass 9 when "
                "the catchment feeds a layer or tool that needs it, as the reply on a coarser grid says."
            ),
        ] = None,
        traffic: Traffic = None,
        departure_time: DepartureTime = None,
        arrival_time: ArrivalTime = None,
        range_minutes: RangeMinutes = None,
        walking_minutes: WalkingMinutes = None,
        max_changes: MaxChanges = None,
        avoid_roads: AvoidRoads = None,
        include_roads: IncludeRoads = None,
        snap_threshold_m: SnapThreshold = None,
        snap_penalty: SnapPenalty = True,
        level_of_detail: Annotated[
            DetailLevel | None,
            Field(description="Polygon only: how finely the edge is drawn (the API's default when unset)."),
        ] = None,
        no_holes: Annotated[
            bool, Field(description="Polygon only: fill the unreachable holes inside the shape.")
        ] = False,
    ) -> Reply:
        """Travel-time catchment: everywhere within N minutes of an origin, or
        of any or all of many, split into rings with the population each one
        reaches. For "who lives within 20 minutes' drive", "the catchment of
        each of our stores" or "where all three depots reach in half an hour".
        For times between given places use `travel_time_matrix`; for one
        journey, `route`.

        Each ring is stored as its own `area_id`, without the rings inside it:
        for everything within 20 minutes, use each ring up to 20.
        `output="polygon"` gives TravelTime's smooth shape instead, stored as a
        `shape_` id. Each origin is one search (a polygon: one per band).
        """
        if bands_minutes is not None and bands_metres is not None:
            raise InputError("Give bands_minutes (by time) or bands_metres (by distance), not both.")
        options = journey_options(mode, locals())
        if output == "polygon" or bands_metres is not None:
            by_time = bands_metres is None
            return await _polygon(
                app,
                origins,
                name=name,
                mode=mode,
                options=options,
                limits=_bands(
                    bands_minutes or [30] if by_time else bands_metres or [],
                    "bands_minutes" if by_time else "bands_metres",
                ),
                by_time=by_time,
                combine=combine or "union",
                country=country,
                include_population=include_population,
                resolution=resolution,
                level_of_detail=level_of_detail,
                no_holes=no_holes,
                as_cells=not by_time and output == "cells",
            )
        notes = []
        if level_of_detail is not None or no_holes:
            notes.append("level_of_detail and no_holes ignored: they shape a polygon, and these are cells")
        return await _cells(
            app,
            origins,
            name=name,
            mode=mode,
            options=options,
            bands=_bands(bands_minutes or [30], "bands_minutes"),
            combine=combine or "union",
            country=country,
            include_population=include_population,
            resolution=resolution,
            notes=notes,
        )
