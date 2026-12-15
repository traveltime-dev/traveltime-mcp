"""The best place for a group of people: the fairest, the one with the least
total travel time, or the one the most of them reach within a budget.

Without candidate sites it searches the H3 grid around the group, one search
per person per mode, and ranks single cells or the neighbourhoods holding
them; with candidates it scores those sites, one matrix per mode. Every mode
the group travels by runs on one clock.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, TypeVar, get_args

import h3

from traveltime_mcp.clients.data_api import MAX_FETCH_CELLS, DataApiClient, DataApiError
from traveltime_mcp.clients.traveltime import (
    SEARCHES_PER_REQUEST,
    CoreNotServed,
    MatrixPoint,
    Mode,
    RejectedOrigin,
    Tier,
    TravelTimeClient,
    TravelTimeRequestError,
    h3_max_travel_time_s,
)
from traveltime_mcp.core.matrix_summary import MatrixSummary, summarise
from traveltime_mcp.core.meet import (
    MODE_LABEL,
    CellRanking,
    Objective,
    PlaceScore,
    places_reached,
    rank_cells,
    rank_places,
    reached_at_centre,
    score_place,
)
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.resolution import auto_resolution
from traveltime_mcp.core.timing import JourneyOptions, Timing
from traveltime_mcp.engine.matrix import MAX_POINTS, Measured, measure, point_id
from traveltime_mcp.engine.pois import MAX_RADIUS_M, junction
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import Person, Poi

Purpose = Literal["meet", "commute"]
# Everyone at a meet-up who names no mode is searched on each of these.
MEET_MODES: tuple[Mode, ...] = ("walking", "cycling", "public_transport", "driving")
MEET_MINUTES, COMMUTE_MINUTES = 45, 60
# The grid search holds every person's grid at once, so past this many people
# it searches an even sample; a matrix against candidate sites does not.
MAX_GRID_PEOPLE = 100
MIN_GRID_MINUTES = 5
# One matrix search carries 2,000 points on Custom, and either side may be the
# one riding along.
MAX_SITES = MAX_POINTS["custom"]
# Places scored and stored per ranking, whatever `top_n` prints, so `export`
# shows the runners-up without searching again.
STORED_PER_RANKING = 25
# Motorway entries timed from a pick, the nearest within `MAX_RADIUS_M`, and
# the longest drive to one that counts.
TIMED_ENTRIES = 10
ENTRY_DRIVE_S = 3600

# person → mode → H3 cell → seconds
Grids = dict[str, dict[Mode, dict[str, int]]]


def searched_modes(people: Sequence[Person]) -> list[Mode]:
    """The modes anyone travels by, active modes first."""
    return sorted({m for p in people for m in p.modes}, key=list(MODE_LABEL).index)


def group_timings(
    options: Sequence[JourneyOptions], *, budget_minutes: int, places: Sequence[tuple[float, float]]
) -> dict[Mode, Timing]:
    """Each mode's time basis, on one clock: when a setting only some modes
    need chose a morning for them (heavy traffic is driving's), the rest
    search it too, so the group is compared at one time."""
    timings = {o.mode: o.resolve(budget_minutes=budget_minutes, places=places) for o in options}
    chosen = next((t.at for t in timings.values() if t.chosen_time), None)
    if chosen is None:
        return timings
    return {
        o.mode: timings[o.mode]
        if timings[o.mode].tier == "custom"
        else replace(
            replace(o, departure_time=chosen.isoformat()).resolve(
                budget_minutes=budget_minutes, places=places
            ),
            chosen_time=True,
        )
        for o in options
    }


# The mode a group's basis is worded on, its own settings saying the most.
_WORDED_FIRST: tuple[Mode, ...] = ("driving", "public_transport")


def group_timing(timings: Mapping[Mode, Timing]) -> Timing:
    """The time basis a group's reply is worded on — driving's (its traffic),
    else public transport's (its window), else the first mode's — carrying
    every mode's notes once."""
    lead = timings[next((m for m in _WORDED_FIRST if m in timings), next(iter(timings)))]
    notes = dict.fromkeys(n for t in (lead, *timings.values()) for n in t.notes)
    return replace(lead, notes=tuple(notes))


def grid_resolution(
    timings: Mapping[Mode, Timing],
    *,
    max_minutes: int,
    resolution: int | None,
    area_resolution: int | None,
) -> tuple[int, bool]:
    """The grid every mode searches on, and whether it was chosen for the
    budget (the widest-ranging mode's default). Refuses an arrival time, a
    budget the grid can't be searched at, and areas finer than the grid."""
    if any(t.anchor == "arrival" for t in timings.values()):
        raise InputError(
            "arrival_time: the grid search takes a departure_time only (it fans out from each "
            "person). To rank places by arriving at a time, pass them as `candidates`."
        )
    chosen = resolution is None
    grid = min(auto_resolution(m, max_minutes * 60) for m in timings) if resolution is None else resolution
    tier: Tier = "core" if any(t.tier == "core" for t in timings.values()) else "custom"
    ceiling = h3_max_travel_time_s(grid, tier) // 60
    if not MIN_GRID_MINUTES <= max_minutes <= ceiling:
        raise InputError(
            f"max_minutes must be {MIN_GRID_MINUTES}..{ceiling} for a grid search at resolution "
            f"{grid}; got {max_minutes}."
        )
    if area_resolution is not None and area_resolution > grid:
        raise InputError(
            f"area_resolution {area_resolution} is finer than the resolution {grid} the search "
            f"runs on{f' for a {max_minutes} min budget' if chosen else ''}; pass "
            f"resolution={area_resolution} to search that fine, or a coarser area_resolution."
        )
    return grid, chosen


@dataclass(frozen=True, slots=True)
class GridSearch:
    """Each person's cells by mode (none for a person who reaches nothing),
    the modes whose searches all failed and why, per mode the people the API
    would not search from (flagged as `RejectedOrigin.unserved` is), and per
    mode the people whose request failed, with why."""

    grids: Grids
    failed: dict[Mode, str]
    refused: dict[Mode, dict[str, bool]]
    lost: dict[Mode, tuple[list[str], str]]


T = TypeVar("T")


async def _each_mode(
    modes: Iterable[Mode], run: Callable[[Mode], Awaitable[T]]
) -> tuple[dict[Mode, T], dict[Mode, str]]:
    """`run` for each mode, and why each failed one failed. A failed mode
    costs only its own results, unless every mode fails, when the shared
    cause (credentials, say) is raised."""
    found: dict[Mode, T] = {}
    failed: dict[Mode, str] = {}
    last: TravelTimeRequestError | None = None
    for mode in modes:
        try:
            found[mode] = await run(mode)
        except CoreNotServed:
            raise
        except TravelTimeRequestError as exc:
            failed[mode], last = str(exc), exc
    if not found and last is not None:
        raise last
    return found, failed


async def search_grids(
    tt: TravelTimeClient,
    people: Sequence[Person],
    *,
    timings: Mapping[Mode, Timing],
    max_minutes: int,
    resolution: int,
) -> GridSearch:
    """One H3 search per person per mode, each mode on its own basis. A failed
    request costs only its own people; a mode fails when all of its do."""
    riders = {m: [p for p in people if m in p.modes] for m in timings}
    await tt.plan_searches(sum(map(len, riders.values())))
    lost: dict[Mode, tuple[list[str], str]] = {}
    dropped: dict[Mode, list[RejectedOrigin]] = {m: [] for m in timings}

    async def mode_grids(mode: Mode) -> list[dict[str, int] | None]:
        batches = [
            riders[mode][i : i + SEARCHES_PER_REQUEST]
            for i in range(0, len(riders[mode]), SEARCHES_PER_REQUEST)
        ]
        answers = await asyncio.gather(
            *(
                tt.h3_cells_each(
                    origins=[(p.point.lat, p.point.lng) for p in batch],
                    mode=mode,
                    travel_time_s=max_minutes * 60,
                    resolution=resolution,
                    search=timings[mode].search,
                    rejected=dropped[mode],
                )
                for batch in batches
            ),
            return_exceptions=True,
        )
        errors = [a for a in answers if isinstance(a, BaseException)]
        if errors and len(errors) == len(answers):
            raise errors[0]
        for error in errors:
            if isinstance(error, CoreNotServed) or not isinstance(error, TravelTimeRequestError):
                raise error
        each: list[dict[str, int] | None] = []
        for batch, answer in zip(batches, answers, strict=True):
            if isinstance(answer, BaseException):
                ids = [point_id(p.point) for p in batch]
                lost[mode] = ([*lost.get(mode, ([], ""))[0], *ids], str(answer))
                each += [None] * len(batch)
            else:
                each += answer
        return each

    found, failed = await _each_mode(riders, mode_grids)
    grids: Grids = {point_id(p.point): {} for p in people}
    refused: dict[Mode, dict[str, bool]] = {}
    for mode, each in found.items():
        gone = set(lost.get(mode, ([], ""))[0])
        unserved = {(o.lat, o.lng) for o in dropped[mode] if o.unserved}
        for person, cells in zip(riders[mode], each, strict=True):
            pid = point_id(person.point)
            if cells is not None:
                grids[pid][mode] = cells
            elif pid not in gone:
                refused.setdefault(mode, {})[pid] = (person.point.lat, person.point.lng) in unserved
    return GridSearch(grids, failed, refused, lost)


@dataclass(frozen=True, slots=True)
class BestCells:
    """`stored` holds the cells in either ranking's top `STORED_PER_RANKING`
    (or `top_n`), in the objective's order, and `shown` those in either's
    top `top_n`; each cell's place in both is in `fair_rank` and
    `central_rank`. `best` leads the objective's ranking, `runner` the
    other's."""

    ranking: CellRanking
    stored: list[PlaceScore]
    shown: list[PlaceScore]
    fair_rank: dict[str, int]
    central_rank: dict[str, int]
    best: PlaceScore
    runner: PlaceScore


def best_cells(grids: Grids, *, objective: Objective, top_n: int) -> BestCells | None:
    """The fairest cells, or those with the least total travel time; None
    when nobody reaches any."""
    ranking = rank_cells(grids)
    if not ranking.fairest:
        return None
    fair = {s.id: i for i, s in enumerate(ranking.fairest, start=1)}
    central = {s.id: i for i, s in enumerate(ranking.least_total, start=1)}
    ordered, other = (
        (ranking.fairest, ranking.least_total)
        if objective == "fairest"
        else (ranking.least_total, ranking.fairest)
    )
    keep = max(top_n, STORED_PER_RANKING)
    stored = [s for s in ordered if min(fair[s.id], central[s.id]) <= keep]
    shown = [s for s in stored if min(fair[s.id], central[s.id]) <= top_n]
    return BestCells(ranking, stored, shown, fair, central, ordered[0], other[0])


def _spread(
    cells: set[str], steps: int, *, within: set[str] | None = None, limit: int | None = None
) -> set[str] | None:
    """`cells` and every cell up to `steps` grid steps from one (only cells
    `within`, if given); None as soon as that passes `limit` cells."""
    seen, edge = set(cells), set(cells)
    for _ in range(steps):
        edge = {n for c in edge for n in h3.grid_disk(c, 1)} - seen
        if within is not None:
            edge &= within
        seen |= edge
        if limit is not None and len(seen) > limit:
            return None
    return seen


@dataclass(frozen=True, slots=True)
class VenueSpots:
    """Spots that may have a venue; `unchecked` of them were kept without a
    distance check."""

    kept: set[str]
    unchecked: int = 0


def _within(cells: Iterable[str], targets: set[str], reach_m: float, *, res: int) -> VenueSpots:
    """The `cells` whose centre is within `reach_m` of a `targets` cell's
    centre. Targets are bucketed by a coarse parent at least `reach_m` across,
    so each cell checks only those under the parents around its own.

    ponytail: past `_MAX_CHECKS` distances the rest of `cells` are kept
    unchecked, so the answer may be loose but never drops one in reach; a
    spatial index if dense venues beside many far spots make that common."""
    coarse = next(
        (r for r in range(res, -1, -1) if h3.average_hexagon_edge_length(r, unit="m") >= reach_m), 0
    )
    buckets: dict[str, list[tuple[float, float]]] = {}
    for t in targets:
        buckets.setdefault(h3.cell_to_parent(t, coarse), []).append(h3.cell_to_latlng(t))
    around: dict[str, list[tuple[float, float]]] = {}
    kept: set[str] = set()
    checks = unchecked = 0
    for c in cells:
        parent = h3.cell_to_parent(c, coarse)
        if parent not in around:
            # Centres within one coarse edge of a cell lie within 3 coarse steps.
            around[parent] = [v for p in h3.grid_disk(parent, 3) for v in buckets.get(p, ())]
        checks += len(around[parent])
        here = h3.cell_to_latlng(c)
        if checks > _MAX_CHECKS:
            unchecked += 1
            kept.add(c)
        elif any(h3.great_circle_distance(here, v, unit="m") <= reach_m for v in around[parent]):
            kept.add(c)
    return VenueSpots(kept, unchecked)


# Distance checks one venue filter makes, a second or two.
_MAX_CHECKS = 2_000_000


def _stocked_spots(
    cells: Sequence[str], stocked: set[str], near: set[str], steps: int, reach_m: float
) -> VenueSpots:
    """The `cells` within `reach_m` of a `stocked` cell: first those within
    `steps` grid steps of one, which never misses and costs one pass over
    `near` (a path that long from a cell stays inside it), then the exact
    distance on those alone."""
    close = _spread(stocked, steps, within=near) or set()
    rough = [c for c in cells if c in close]
    return _within(rough, stocked, reach_m, res=h3.get_resolution(cells[0])) if rough else VenueSpots(set())


async def cells_with_venues(
    data_api: DataApiClient, cells: Sequence[str], *, category: str, radius_m: float
) -> VenueSpots | None:
    """The `cells` that may have a `category` place within `radius_m` of their
    centre: those with a place in a cell whose centre is within `radius_m`
    plus that cell's reach, so a cell left out has none. Checked in the order
    given; read in one request. None when a cell's edge is longer than
    `radius_m`, too coarse to tell."""
    edge = h3.average_hexagon_edge_length(h3.get_resolution(cells[0]), unit="m")
    if edge > radius_m:
        return None
    # Over the globe a place lies within 1.11 average edges of its cell's
    # centre, and a centre k grid steps away is at least 1.05k away (on odd
    # resolutions; 1.09k on even); 1.15 and 1 round both the safe way.
    reach = radius_m + 1.15 * edge
    # Off the event loop: a fine grid over a wide area takes seconds.
    steps = math.ceil(reach / edge)
    near = await asyncio.to_thread(_spread, set(cells), steps, limit=MAX_FETCH_CELLS)
    if near is None:
        raise DataApiError(
            f"the spots and their surroundings span more than the {MAX_FETCH_CELLS:,} cells one "
            "venue count reads; a smaller `max_minutes` or `venue_radius_m`, or a coarser "
            "`resolution`, narrows them"
        )
    rows = await data_api.place_counts(sorted(near), category=category)
    stocked = {r["cell"] for r in rows if r.get("count")}
    return await asyncio.to_thread(_stocked_spots, cells, stocked, near, steps, reach)


@dataclass(frozen=True, slots=True)
class BestAreas:
    """The areas the most people reach any part of (the top
    `STORED_PER_RANKING`, or `top_n`), those whose centre more reach first,
    and how many areas anyone reaches."""

    areas: list[PlaceScore]
    at_centre: dict[str, int]
    total: int


def best_areas(grids: Grids, *, resolution: int, area_resolution: int, top_n: int) -> BestAreas | None:
    """The `area_resolution` areas of the `resolution` grid the most people
    reach; None when nobody reaches any."""
    scored = [score_place(a, t) for a, t in places_reached(grids, area_resolution).items()]
    top = rank_places(scored, "most_within_budget")[: max(top_n, STORED_PER_RANKING)]
    if not top or not top[0].reach_count:
        return None
    at_centre = reached_at_centre(grids, [a.id for a in top], resolution)
    top.sort(key=lambda a: -at_centre[a.id])
    return BestAreas(top, at_centre, len(scored))


@dataclass(frozen=True, slots=True)
class SiteScores:
    """Every site scored for everyone (`scored`, in input order) and ranked
    under the objective; `ranks` is each site's place under every objective.
    `fastest` is each person's fastest time to each site they reach, and
    `summary` that matrix summarised; `like_for_like` is the best over only
    `summary.common_origins` (none for `most_within_budget`, or when that is
    empty). `measured` holds each
    mode's matrix, `failed` the modes whose matrix failed and why."""

    scored: list[PlaceScore]
    ranked: list[PlaceScore]
    ranks: dict[Objective, dict[str, int]]
    fastest: dict[str, dict[str, int]]
    summary: MatrixSummary
    like_for_like: PlaceScore | None
    measured: dict[Mode, Measured]
    failed: dict[Mode, str]


async def score_sites(
    tt: TravelTimeClient,
    people: Sequence[Person],
    sites: Sequence[Point],
    *,
    objective: Objective,
    timings: Mapping[Mode, Timing],
    max_minutes: int,
) -> SiteScores:
    """One people-to-sites matrix per mode, over the people on that mode.
    The sites' ids must differ from the people's. A failed mode costs its
    times."""
    measured, failed = await _each_mode(
        timings,
        lambda mode: measure(
            tt,
            [p.point for p in people if mode in p.modes],
            sites,
            mode=mode,
            timing=timings[mode],
            travel_time_s=max_minutes * 60,
        ),
    )
    times: dict[str, dict[str, dict[Mode, int]]] = {
        point_id(s): {point_id(p.point): {} for p in people} for s in sites
    }
    for mode, found in measured.items():
        for person, row in found.times.items():
            for site, seconds in row.items():
                times[site][person][mode] = seconds
    scored = [score_place(site, by_person) for site, by_person in times.items()]
    ranks: dict[Objective, dict[str, int]] = {
        o: {s.id: i for i, s in enumerate(rank_places(scored, o), start=1)} for o in get_args(Objective)
    }
    fastest: dict[str, dict[str, int]] = {point_id(p.point): {} for p in people}
    for s in scored:
        for person, t in s.times.items():
            fastest[person][s.id] = min(t.values())
    summary = summarise([p.point for p in people], sites, fastest, max_minutes * 60)
    shared = summary.common_origins
    like_for_like = None
    if shared and objective != "most_within_budget":
        like_for_like = rank_places(
            [score_place(s.id, {p: s.times[p] for p in shared}) for s in scored if s.reach_count],
            objective,
        )[0]
    return SiteScores(
        scored, rank_places(scored, objective), ranks, fastest, summary, like_for_like, measured, failed
    )


@dataclass(frozen=True, slots=True)
class NearestEntry:
    """A point's motorway entry nearest by drive time on Core's typical
    weekday morning, of the `in_range` nearest within `MAX_RADIUS_M`; none
    within `ENTRY_DRIVE_S`, or `refused` when no drive could start there."""

    entry: Poi | None
    drive_s: int | None
    in_range: int
    refused: bool


async def nearest_entries(
    tt: TravelTimeClient, data_api: DataApiClient, points: Sequence[tuple[float, float]]
) -> list[NearestEntry]:
    """Each point's nearest motorway entry in drive time; one matrix times
    every point's `TIMED_ENTRIES` nearest."""
    near = [
        (await data_api.road_access(near=p, radius_m=MAX_RADIUS_M, type="entry", limit=TIMED_ENTRIES))[
            "results"
        ]
        for p in points
    ]
    entries = {r["id"]: MatrixPoint(id=r["id"], lat=r["lat"], lng=r["lng"]) for rows in near for r in rows}
    origins = [MatrixPoint(id=str(i), lat=lat, lng=lng) for i, (lat, lng) in enumerate(points)]
    rejected: dict[str, bool] = {}
    times = (
        await tt.time_filter(
            origins=origins,
            destinations=list(entries.values()),
            mode="driving",
            travel_time_s=ENTRY_DRIVE_S,
            rejected=rejected,
        )
        if entries
        else {}
    )
    found = []
    for origin, rows in zip(origins, near, strict=True):
        timed = times.get(origin.id, {})
        best = min((r for r in rows if r["id"] in timed), key=lambda r: timed[r["id"]], default=None)
        found.append(
            NearestEntry(
                entry=None if best is None else junction(best),
                drive_s=None if best is None else timed[best["id"]],
                in_range=len(rows),
                refused=origin.id in rejected,
            )
        )
    return found
