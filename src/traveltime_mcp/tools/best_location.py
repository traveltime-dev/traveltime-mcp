"""`best_location`: the best place for a group of people, stored as a
`meet_id` (cells), an `areas_id` (neighbourhoods) or a `matrix_id`
(candidate sites)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Annotated, Any, get_args

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from traveltime_mcp.clients.data_api import DataApiError
from traveltime_mcp.clients.traveltime import (
    MATRIX_MAX_TRAVEL_TIME_S,
    SCHEDULED_MODES,
    Mode,
    TravelTimeRequestError,
)
from traveltime_mcp.context import AppContext
from traveltime_mcp.core.geo import cell_centre
from traveltime_mcp.core.meet import (
    ACTIVE_BONUS_S,
    MODE_LABEL,
    PARKING_PENALTY_S,
    SHORT_ACTIVE_S,
    Objective,
    PlaceScore,
    fastest_mode,
    recommend_mode,
    sample_evenly,
)
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.resolution import COARSEST, FINEST, cell_size
from traveltime_mcp.core.text import md_cell, plural
from traveltime_mcp.core.timing import JourneyOptions, Timing
from traveltime_mcp.engine.best_location import (
    COMMUTE_MINUTES,
    ENTRY_DRIVE_S,
    MAX_GRID_PEOPLE,
    MAX_SITES,
    MEET_MINUTES,
    MEET_MODES,
    TIMED_ENTRIES,
    BestCells,
    Grids,
    Purpose,
    best_areas,
    best_cells,
    cells_with_venues,
    grid_resolution,
    group_timing,
    group_timings,
    nearest_entries,
    score_sites,
    search_grids,
    searched_modes,
)
from traveltime_mcp.engine.categories import catalogue
from traveltime_mcp.engine.countries import resolve_country
from traveltime_mcp.engine.matrix import (
    MAX_POINTS,
    check_matrices,
    labels,
    merged_note,
    point_id,
    refusal_text,
    refused_how,
    side_points,
)
from traveltime_mcp.engine.pois import MAX_RADIUS_M, Found, find_pois
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import (
    OBJECTIVES,
    Areas,
    AreaScore,
    Matrix,
    Meet,
    Person,
    Ranking,
    RankingRow,
    minutes_text,
    reached_text,
)
from traveltime_mcp.tools.output import (
    QUERY,
    UNREACHED_IDS,
    Missing,
    Reply,
    StrictModel,
    ToolOutput,
    fits_inline,
    journey_basis,
    missing_lines,
    structured,
)
from traveltime_mcp.tools.params import (
    BUDGET,
    POINTS,
    RUN_MINUTES,
    ArrivalTime,
    AvoidRoads,
    DepartureTime,
    IncludeRoads,
    LongRun,
    MaxChanges,
    OptionalPoints,
    Points,
    RangeMinutes,
    SnapPenalty,
    SnapThreshold,
    Traffic,
    WalkingMinutes,
    journey_options,
    run_too_long,
)
from traveltime_mcp.tools.points import read_points, unique_ids

# The venues one lookup lists near a spot.
VENUE_LIMIT = 200
# Per-person rows a pick carries when they don't all fit inline; the rest are stored.
MAX_PERSON_ROWS = 25
_MEASURE = {
    "fairest": "Fairest — shortest worst journey",
    "least_total": "Least total travel time — shortest combined journey",
}
_PURPOSE_TEXT = {
    "meet": "purpose: a meet-up — everyone on their best mode, the fairest place by default",
    "commute": "purpose: a commute — a regular trip, the most people within the budget by default",
}
_SITE_REMEDIES = {
    "people": "split the people across calls (a file takes `rows`)",
    "sites": "score the sites in groups across calls (a file takes `rows`)",
}
_MOTORWAY = "nearest motorway entry in drive time"
_THEN = "`export` shows the runners-up; `make_map` draws it."


class PersonTime(StrictModel):
    person: str
    reached: bool = Field(description="false when no mode reaches the place within the budget")
    suggested_mode: str | None = None
    suggestion: str | None = Field(
        default=None, description="the suggested journey and why, e.g. '26-min drive'"
    )
    scored_mode: str | None = Field(default=None, description="the fastest mode, the one the ranking scored")
    times_s: dict[Mode, int] | None = Field(
        default=None, description="seconds by every mode that reaches it within the budget"
    )


class RankedPlace(StrictModel):
    rank: int
    id: str = Field(description="the H3 cell or area, or the candidate site's id")
    name: str | None = Field(default=None, description="the site's name, or the place's")
    lat: float
    lng: float
    reached: int = Field(description="people who reach it within the budget")
    reached_at_centre: int | None = Field(
        default=None, description="areas: people who reach its centre; `reached` counts any part"
    )
    worst_s: int | None = None
    combined_s: int | None = None
    mean_s: int | None = None
    median_s: float | None = None
    fairest_rank: int | None = None
    least_total_rank: int | None = None
    within_budget_rank: int | None = None
    nearest_for: int | None = Field(default=None, description="sites: people for whom it is the nearest site")
    within: dict[int, int] | None = Field(
        default=None, description="sites: people reaching it within each number of minutes"
    )
    common_mean_s: int | None = Field(
        default=None,
        description="sites: average journey over the people who reach every reached site, when "
        "the sites reached are not all reached by the same people",
    )


class Junction(StrictModel):
    name: str = Field(description="the motorway, and the local road it joins when one is named")
    lat: float
    lng: float
    drive_s: int = Field(description="the drive from the pick, in seconds")
    distance_m: float | None = Field(default=None, description="straight-line from the pick")


class Pick(StrictModel):
    role: str = Field(description="best, or alternative (the other measure's best)")
    measure: str
    id: str
    name: str | None = None
    lat: float
    lng: float
    reached: int
    worst_s: int | None = None
    combined_s: int | None = None
    mean_s: int | None = None
    venues: int | None = Field(default=None, description="meet-ups: venues found nearby")
    venues_at_limit: bool | None = Field(
        default=None, description="more lay past the lookup's limit, so venues is a floor"
    )
    venue_names: list[str] | None = Field(default=None, description="the first five venues")
    nearest_motorway: Junction | None = Field(
        default=None,
        description="commutes by car: the motorway entry nearest in drive time, of the "
        f"{TIMED_ENTRIES} nearest within {MAX_RADIUS_M // 1000} km",
    )
    steered: list[str] | None = Field(
        default=None, description="people whose suggested mode differs from the scored one"
    )
    people: list[PersonTime] | None = Field(
        default=None,
        description=f"each person's times to it: everyone when people_inline, else the first "
        f"{MAX_PERSON_ROWS}",
    )


class BestLocationSummary(StrictModel):
    purpose: str
    objective: str
    search: str = Field(description="cells, areas or sites")
    people: int
    people_searched: int = Field(description="an even sample on a grid search of a big group")
    max_minutes: int
    modes: list[str] = Field(description="the modes with times; a failed one is in `missing`")
    country: str | None = None
    reachable: bool = Field(description="whether anyone reaches any place within the budget")
    reachable_by_all: bool | None = Field(default=None, description="cells: some cell reaches everyone")
    best: str | None = Field(default=None, description="the leading place's id")
    resolution: int | None = Field(default=None, description="grid searches: the H3 grid searched")
    cell_size: str | None = None
    area_resolution: int | None = None
    area_size: str | None = None
    areas_reached: int | None = Field(default=None, description="areas: how many anyone reaches")
    sites: int | None = None
    stored_places: int = Field(description="places scored and stored with every person's times")
    ranking_inline: bool
    people_inline: bool


class BestLocationData(StrictModel):
    ranking: list[RankedPlace] | None = Field(
        default=None, description="the top places in objective order, when small enough"
    )
    picks: list[Pick] = Field(description="the best place, and the other measure's best when it differs")
    unreached: list[str] | None = Field(
        default=None,
        description=f"sites: the people who reach no site within the budget, the first {UNREACHED_IDS}",
    )
    unreached_total: int | None = Field(default=None, description="sites: how many people reach no site")


class BestLocationIds(StrictModel):
    meet_id: str | None = Field(default=None, description="cells: the stored ranking")
    areas_id: str | None = Field(default=None, description="areas: the stored ranking")
    matrix_id: str | None = Field(
        default=None, description="sites: every person-to-site time, for export and make_map"
    )


class BestLocationOutput(ToolOutput):
    summary: BestLocationSummary
    data: BestLocationData
    ids: BestLocationIds


def _scored(s: PlaceScore) -> dict[str, Any]:
    """The figures every ranking row and pick takes from a place's score."""
    return {
        "id": s.id,
        "reached": s.reach_count,
        "worst_s": s.worst_s,
        "combined_s": s.combined_s,
        "mean_s": s.mean_s,
    }


def _own_modes(point: Point, who: str) -> tuple[Mode, ...] | None:
    """A person's own `modes`, which a point list keeps as comma-joined text."""
    raw = point.extra.get("modes")
    if raw is None:
        return None
    given = {m.strip() for m in str(raw).split(",")} - {""}
    modes = tuple(m for m in get_args(Mode) if m in given)
    if not given or len(modes) < len(given):
        raise InputError(
            f"people: {md_cell(who)}'s `modes` takes any of {', '.join(get_args(Mode))}; got "
            f'{raw!r}. Pass e.g. `"modes": ["cycling"]`, or leave it out for the default.'
        )
    return modes


def _group(
    points: Sequence[Point], modes: Sequence[Mode] | None, purpose: Purpose
) -> tuple[list[Person], bool]:
    """The people as searched, and whether public transport was assumed for
    anyone. Each keeps their name as their id, made unique (two with one name
    would share one row of times), and travels by their own modes, else
    `modes`, else every meet-up mode or, for a commute, public transport."""
    default = tuple(modes) if modes else MEET_MODES if purpose == "meet" else ("public_transport",)
    people: list[Person] = []
    assumed = False
    for p, pid in zip(points, unique_ids([p.name or p.id for p in points], "person "), strict=True):
        own = _own_modes(p, pid)
        assumed = assumed or (own is None and not modes and purpose == "commute")
        people.append(Person(point=replace(p, id=pid), modes=own or default))
    return people, assumed


def _person_times(place: PlaceScore, people: Sequence[Person]) -> list[PersonTime]:
    """Every person's time to `place` by each mode that reaches it."""
    rows = []
    for person in people:
        pid = point_id(person.point)
        times = place.times.get(pid)
        if not times:
            rows.append(PersonTime(person=pid, reached=False))
            continue
        mode, why = recommend_mode(times)
        rows.append(
            PersonTime(
                person=pid,
                reached=True,
                suggested_mode=mode,
                suggestion=why,
                scored_mode=fastest_mode(times),
                times_s=dict(times),
            )
        )
    return rows


def _person_line(row: PersonTime, modes: Sequence[Mode], choice: bool, max_minutes: int) -> str:
    """One person's journey; with a choice of modes, every mode's time too."""
    name = md_cell(row.person)
    if not row.reached:
        return f"{name}: not reachable within {max_minutes} min"
    if not choice:
        return f"{name}: {row.suggestion}"
    times = row.times_s or {}
    each = " · ".join(f"{MODE_LABEL[m]} {minutes_text(times.get(m))}" for m in modes)
    return f"{name}: {row.suggestion} ({each})"


def _ranking_lines(rows: Sequence[RankedPlace], people: int, *, sites: bool) -> list[str]:
    out = []
    for r in rows:
        label = md_cell(r.name or r.id) if sites else f"`{r.id}` {md_cell(r.name or '')}".rstrip()
        line = (
            f"{r.rank}. {label} — reached {reached_text(r.reached, people, r.reached_at_centre)} · "
            f"worst {minutes_text(r.worst_s)} · average {minutes_text(r.mean_s)} · combined "
            f"{minutes_text(r.combined_s)}"
        )
        if not sites and r.fairest_rank is not None and r.least_total_rank is not None:
            line += f" (fairest #{r.fairest_rank}, least total travel time #{r.least_total_rank})"
        if r.nearest_for is not None:
            line += f" · nearest for {r.nearest_for}"
        out.append(line)
    return out


@dataclass
class _Run:
    """What every branch of one call shares."""

    app: AppContext
    purpose: Purpose
    objective: Objective
    max_minutes: int
    top_n: int
    people: list[Person]
    group: int
    timings: dict[Mode, Timing]
    notes: list[str]
    missing: list[Missing]

    @property
    def modes(self) -> list[Mode]:
        return list(self.timings)

    @property
    def choice(self) -> bool:
        return any(len(p.modes) > 1 for p in self.people)

    def mode_gaps(
        self,
        failed: dict[Mode, str],
        refused: dict[Mode, dict[str, bool]],
        lost: dict[Mode, tuple[list[str], str]],
    ) -> list[Mode]:
        """Say which modes' times are missing, and for whom; the modes with times."""
        names = {point_id(p.point): p.point.name for p in self.people}
        for mode, why in failed.items():
            self.missing.append(Missing(what=f"{mode} times", why=f"{why}; ranked on the other modes"))
        for mode, (ids, why) in lost.items():
            riders = sum(mode in p.modes for p in self.people)
            self.missing.append(
                Missing(
                    what=f"{mode} times for {len(ids):,} of {riders:,} people",
                    why=md_cell(f"{why}; ranked without {labels(ids, names)} on that mode"),
                )
            )
        for mode, who in refused.items():
            riders = sum(mode in p.modes for p in self.people)
            self.missing.append(
                Missing(
                    what=f"{mode} times for {len(who):,} of {riders:,} people",
                    why=md_cell(
                        refusal_text(who, names, mode, near="near", effect="ranked without them on that mode")
                    ),
                    how_to_get_it=refused_how(who),
                )
            )
        return [m for m in self.modes if m not in failed]

    def person_lines(self, pick: Pick, modes: Sequence[Mode]) -> list[str]:
        return [_person_line(r, modes, self.choice, self.max_minutes) for r in pick.people or []]

    def ranking(self, rows: list[RankingRow]) -> Ranking:
        return Ranking(
            objective=self.objective,
            travel_time_s=self.max_minutes * 60,
            people=tuple(self.people),
            rows=tuple(rows),
        )

    def output(
        self,
        *,
        search: str,
        modes: Sequence[Mode],
        ranked: list[RankedPlace],
        picks: list[Pick],
        stored: int,
        ids: BestLocationIds,
        endpoint: str,
        resolution: int | None = None,
        **summary: Any,
    ) -> BestLocationOutput:
        people_inline = True
        for pick in picks:
            rows = pick.people or []
            if not fits_inline(rows):
                pick.people, people_inline = rows[:MAX_PERSON_ROWS], False
        if not people_inline:
            self.notes.append(f"each pick lists the first {MAX_PERSON_ROWS} people; the rest are stored")
        inline = fits_inline(ranked)
        timing = group_timing(self.timings)
        return BestLocationOutput(
            summary=BestLocationSummary(
                purpose=self.purpose,
                objective=self.objective,
                search=search,
                people=self.group,
                people_searched=len(self.people),
                max_minutes=self.max_minutes,
                modes=list(modes),
                reachable=bool(picks),
                best=picks[0].id if picks else None,
                resolution=resolution,
                cell_size=None if resolution is None else cell_size(resolution),
                stored_places=stored,
                ranking_inline=inline,
                people_inline=people_inline,
                **summary,
            ),
            data=BestLocationData(ranking=ranked if inline else None, picks=picks),
            ids=ids,
            basis=journey_basis(
                self.modes,
                timing,
                endpoint=timing.endpoint(endpoint),
                resolution=resolution,
                notes=self.notes,
            ),
            missing=self.missing,
        )

    async def motorways(self, picks: list[Pick], modes: Sequence[Mode]) -> list[str]:
        """A commute by car: each pick's nearest motorway entry in drive time,
        set on the pick and said in a line; what no backend could say goes
        to `missing`."""
        if self.purpose != "commute" or "driving" not in modes or not picks:
            return []
        try:
            nearest = await nearest_entries(
                self.app.traveltime(), self.app.data_api(), [(p.lat, p.lng) for p in picks]
            )
        except (DataApiError, TravelTimeRequestError) as exc:
            self.missing.append(Missing(what=_MOTORWAY, why=str(exc)))
            return []
        lines = []
        for pick, found in zip(picks, nearest, strict=True):
            if found.refused:
                self.missing.append(
                    Missing(
                        what=f"{_MOTORWAY} to the {pick.role} pick",
                        why="the drive-time search could not start there (no road near it)",
                    )
                )
            elif not found.in_range:
                lines.append(f"No motorway entry within {MAX_RADIUS_M // 1000} km of the {pick.role} pick.")
            elif found.entry is None or found.drive_s is None:
                lines.append(
                    f"None of the {found.in_range} motorway entries nearest the {pick.role} pick is "
                    f"within a {ENTRY_DRIVE_S // 60} min drive."
                )
            else:
                entry = found.entry
                pick.nearest_motorway = Junction(
                    name=entry.name or "motorway",
                    lat=entry.lat,
                    lng=entry.lng,
                    drive_s=found.drive_s,
                    distance_m=entry.distance_m,
                )
                far = "" if entry.distance_m is None else f" ({entry.distance_m / 1000:.1f} km straight-line)"
                lines.append(
                    f"Nearest motorway entry in drive time to the {pick.role} pick: "
                    f"{md_cell(entry.name or 'motorway')}, {minutes_text(found.drive_s)} drive on a "
                    f"typical weekday morning{far}."
                )
        return lines


def _nothing_reached(what: str, run: _Run) -> str:
    return " ".join(
        [
            f"No {what} is reachable by anyone within max_minutes ({run.max_minutes}): raise it, or give "
            'people a faster mode in `modes` (e.g. `"modes": ["driving"]`).',
            *missing_lines(run.missing),
        ]
    )


async def _venue_country(
    app: AppContext, given: str | None, at: tuple[float, float], category: str | None
) -> tuple[str | None, str | None]:
    """The country a meet-up's venues are read in, or why none can be read.
    An unknown category is refused before anything is searched."""
    data_api = app.data_api()
    try:
        country = await resolve_country(data_api, app.countries, given=given, at=at)
        assert country is not None
        if not await data_api.has_poi_data(country):
            return country, f"{country}'s data holds public-transport stops, not places"
    except DataApiError as exc:
        return None, str(exc)
    if category and (unknown := (await catalogue(data_api).check(category, country)).unknown):
        raise InputError(f"venue_category: {unknown}")
    return country, None


async def _venues(
    run: _Run,
    spots: Sequence[tuple[float, float]],
    *,
    country: str | None,
    gap: str | None,
    radius_m: float,
    category: str | None,
) -> list[Found] | None:
    """A meet-up's venues near each spot; none, said once as missing, where
    they can't be read: "0 venues" would read as an empty neighbourhood."""
    if run.purpose != "meet":
        return None
    if gap is None:
        assert country is not None
        try:
            return [
                await find_pois(
                    run.app.data_api(),
                    country=country,
                    near=spot,
                    radius_m=radius_m,
                    category=category,
                    limit=VENUE_LIMIT,
                )
                for spot in spots
            ]
        except DataApiError as exc:
            gap = str(exc)
    run.missing.append(Missing(what="venues", why=gap))
    return None


async def _venue_filter(
    run: _Run,
    grids: Grids,
    cells: BestCells,
    gap: str | None,
    category: str,
    radius_m: float,
    resolution: int,
) -> BestCells:
    """`cells` ranked again on the spots that may have a `category` venue
    within `radius_m`, saying why when they can't be."""
    unfiltered = "so spots are ranked without one"
    if gap is not None:
        run.missing.append(Missing(what="venue filter", why=f"{gap}, {unfiltered}"))
        return cells
    # In the objective's order, so any spots left unchecked rank lowest.
    order = cells.ranking.fairest if run.objective == "fairest" else cells.ranking.least_total
    try:
        spots = await cells_with_venues(
            run.app.data_api(), [s.id for s in order], category=category, radius_m=radius_m
        )
    except DataApiError as exc:
        run.missing.append(Missing(what="venue filter", why=str(exc)))
        return cells
    wanted = f"`{md_cell(category)}` within {radius_m:g} m"
    if spots is None:
        run.notes.append(
            f"cells ({cell_size(resolution)}) are too coarse to tell which spots have a {wanted}, "
            f"{unfiltered}; a finer `resolution` or a larger `venue_radius_m` filters them"
        )
        return cells
    if spots.unchecked:
        run.notes.append(
            f"the venue filter ran out of distance checks, so it is partial: {spots.unchecked:,} "
            f"spots, the lowest ranked, may have no {wanted} but are still ranked; a smaller "
            "`max_minutes` or `venue_radius_m` checks them all"
        )
    kept = best_cells(
        {
            p: {m: {c: t for c, t in got.items() if c in spots.kept} for m, got in by.items()}
            for p, by in grids.items()
        },
        objective=run.objective,
        top_n=run.top_n,
    )
    if kept is None:
        run.notes.append(
            f"none of the {len(cells.ranking.fairest):,} spots the most people reach has a "
            f"{wanted}, {unfiltered}"
        )
        return cells
    if kept.best.id != cells.best.id:
        run.notes.append(
            f"spots with no {wanted} are left out, `{cells.best.id}` among them, which ranked first otherwise"
        )
    return kept


async def _cells(
    run: _Run,
    grids: Grids,
    modes: Sequence[Mode],
    *,
    resolution: int,
    country: str | None,
    venues_gap: str | None,
    venue_radius_m: float,
    venue_category: str | None,
) -> Reply:
    app, people = run.app, run.people
    cells = best_cells(grids, objective=run.objective, top_n=run.top_n)
    if cells is None:
        raise InputError(_nothing_reached("cell", run))
    if venue_category and run.purpose == "meet":
        cells = await _venue_filter(run, grids, cells, venues_gap, venue_category, venue_radius_m, resolution)
    centroids = {s.id: cell_centre(s.id) for s in cells.stored}
    meet_id = app.store.put(
        Meet(
            modes=tuple(run.modes),
            centroids=centroids,
            fair_h3=cells.ranking.fairest[0].id,
            central_h3=cells.ranking.least_total[0].id,
            ranking=run.ranking(
                [
                    RankingRow(
                        **_scored(s),
                        fair_rank=cells.fair_rank[s.id],
                        central_rank=cells.central_rank[s.id],
                        times=s.times,
                    )
                    for s in cells.stored
                ]
            ),
        ),
        f"best location ({run.objective}) for {len(people)} people, {run.max_minutes} min"
        + (f" ({country})" if country else ""),
    )
    names = await app.cell_names([s.id for s in cells.shown])
    # The rows are both rankings' top `top_n`, so each keeps its place in the objective's.
    rank = cells.fair_rank if run.objective == "fairest" else cells.central_rank
    ranked = [
        RankedPlace(
            **_scored(s),
            rank=rank[s.id],
            name=names.get(s.id),
            lat=centroids[s.id][0],
            lng=centroids[s.id][1],
            median_s=s.median_s,
            fairest_rank=cells.fair_rank[s.id],
            least_total_rank=cells.central_rank[s.id],
        )
        for s in cells.shown
    ]
    other: Objective = "least_total" if run.objective == "fairest" else "fairest"
    sections = [("best", _MEASURE[run.objective], cells.best)] + (
        [("alternative", _MEASURE[other], cells.runner)] if cells.runner.id != cells.best.id else []
    )
    venues = await _venues(
        run,
        [centroids[s.id] for _, _, s in sections],
        country=country,
        gap=venues_gap,
        radius_m=venue_radius_m,
        category=venue_category,
    )
    run.notes.append(
        f"times are measured to each whole cell ({cell_size(resolution)}), not to the coordinate given for it"
    )
    picks: list[Pick] = []
    pick_lines: list[str] = []
    for i, (role, measure, s) in enumerate(sections):
        lat, lng = centroids[s.id]
        rows = _person_times(s, people)
        steered = [r.person for r in rows if r.reached and r.scored_mode != r.suggested_mode]
        if steered:
            run.notes.append(
                f"{measure.split(' — ')[0].lower()} pick: scored on the fastest mode for each "
                f"person; the suggested mode differs for {md_cell(', '.join(steered))}"
            )
        pick = Pick(
            **_scored(s),
            role=role,
            measure=measure,
            name=names.get(s.id),
            lat=lat,
            lng=lng,
            steered=steered or None,
            people=rows,
        )
        venue_line = ""
        if venues is not None:
            near = venues[i]
            pick.venues, pick.venues_at_limit = len(near.pois), not near.exact
            pick.venue_names = [v.name or "unnamed" for v in near.pois[:5]]
            listed = ", ".join(md_cell(n) for n in pick.venue_names)
            venue_line = (
                f"; {len(near.pois):,}{'' if near.exact else '+'} venues within {venue_radius_m:g} m"
                + (f": {listed}" if listed else "")
            )
        partial = " — these minutes cover only the people reached" if s.reach_count < len(people) else ""
        instead = " instead" if role == "alternative" else ""
        pick_lines.append(
            f"{measure}{instead}: `{s.id}` {md_cell(names.get(s.id, ''))} ({lat:.5f}, {lng:.5f}) — "
            f"worst journey {minutes_text(s.worst_s)} · combined {minutes_text(s.combined_s)} · reached by "
            f"{s.reach_count}/{len(people)}{partial}{venue_line}"
        )
        picks.append(pick)
    pick_lines += await run.motorways(picks, modes)
    output = run.output(
        search="cells",
        modes=modes,
        ranked=ranked,
        picks=picks,
        stored=len(cells.stored),
        ids=BestLocationIds(meet_id=meet_id),
        endpoint="H3",
        resolution=resolution,
        country=country,
        reachable_by_all=cells.ranking.reachable_by_all,
    )
    everyone = "yes" if cells.ranking.reachable_by_all else "no (best-effort)"
    return Reply(
        output,
        head=[
            f"Best location — {len(people)} people, {run.max_minutes} min budget"
            + (f" ({country})" if country else "")
            + f": {OBJECTIVES[run.objective]}; reachable by everyone: {everyone}.",
            *pick_lines,
        ],
        rows=[*_ranking_lines(ranked[:5], len(people), sites=False), *run.person_lines(picks[0], modes)],
        then=_THEN,
    )


async def _areas(
    run: _Run, grids: Grids, modes: Sequence[Mode], *, resolution: int, area_resolution: int
) -> Reply:
    app, people = run.app, run.people
    best = best_areas(grids, resolution=resolution, area_resolution=area_resolution, top_n=run.top_n)
    if best is None:
        raise InputError(_nothing_reached("area", run))
    centroids = {a.id: cell_centre(a.id) for a in best.areas}
    areas_id = app.store.put(
        Areas(
            modes=tuple(run.modes),
            areas=tuple(
                AreaScore(
                    h3=a.id,
                    lat=centroids[a.id][0],
                    lng=centroids[a.id][1],
                    reaching=a.reach_count,
                    reaching_centre=best.at_centre[a.id],
                    mean_s=a.mean_s,
                )
                for a in best.areas
            ),
            ranking=run.ranking(
                [
                    RankingRow(
                        **_scored(a),
                        rank=i,
                        reached_at_centre=best.at_centre[a.id],
                        times=a.times,
                    )
                    for i, a in enumerate(best.areas, start=1)
                ]
            ),
        ),
        f"best areas (most within {run.max_minutes} min) for {len(people)} people",
    )
    shown = best.areas[: run.top_n]
    names = await app.cell_names([a.id for a in shown])
    ranked = [
        RankedPlace(
            **_scored(a),
            rank=i,
            name=names.get(a.id),
            lat=centroids[a.id][0],
            lng=centroids[a.id][1],
            reached_at_centre=best.at_centre[a.id],
            median_s=a.median_s,
        )
        for i, a in enumerate(shown, start=1)
    ]
    top = best.areas[0]
    run.notes.append(
        f"areas at H3 resolution {area_resolution}, each {cell_size(area_resolution)} — its centroid "
        "stands for all of it; its times are each person's fastest into any part of it"
    )
    lat, lng = centroids[top.id]
    pick = Pick(
        **_scored(top),
        role="best",
        measure=OBJECTIVES["most_within_budget"],
        name=names.get(top.id),
        lat=lat,
        lng=lng,
        people=_person_times(top, people),
    )
    motorway_lines = await run.motorways([pick], modes)
    output = run.output(
        search="areas",
        modes=modes,
        ranked=ranked,
        picks=[pick],
        stored=len(best.areas),
        ids=BestLocationIds(areas_id=areas_id),
        endpoint="H3",
        resolution=resolution,
        area_resolution=area_resolution,
        area_size=cell_size(area_resolution),
        areas_reached=best.total,
    )
    return Reply(
        output,
        head=[
            f"Best location — {len(people)} people, most within {run.max_minutes} min: "
            f"{best.total:,} areas anyone reaches; the top {len(best.areas)} stored with every "
            "person's times.",
            f"Best area: `{top.id}` {md_cell(names.get(top.id, ''))} ({lat:.4f}, {lng:.4f}) — reached "
            f"{reached_text(top.reach_count, len(people), best.at_centre[top.id])} · average "
            f"{minutes_text(top.mean_s)} · worst {minutes_text(top.worst_s)}",
            *motorway_lines,
        ],
        rows=[*_ranking_lines(ranked[:5], len(people), sites=False), *run.person_lines(pick, modes)],
        then=_THEN,
    )


async def _sites(run: _Run, points: Sequence[Point], *, long_run: bool) -> Reply:
    app, people = run.app, run.people
    sites, merged = side_points(points, "site:", taken={point_id(p.point) for p in people})
    searches = check_matrices(
        [(sum(m in p.modes for p in people), len(sites), t) for m, t in run.timings.items()],
        names=("people", "sites"),
        remedies=_SITE_REMEDIES,
    )
    hpm = app.config.traveltime_hpm
    total = sum(searches.values())
    if not long_run and total > hpm * RUN_MINUTES:
        most = max(searches, key=searches.__getitem__)
        raise InputError(
            f"candidates: scoring takes {total:,} searches, most from the {most}."
            + run_too_long(total, hpm, _SITE_REMEDIES[most])
        )
    await app.traveltime().plan_searches(total)
    scores = await score_sites(
        app.traveltime(),
        people,
        sites,
        objective=run.objective,
        timings=run.timings,
        max_minutes=run.max_minutes,
    )
    modes = run.mode_gaps(scores.failed, {}, {})
    names = {point_id(p): p.name for p in [*sites, *(p.point for p in people)]}
    for mode, measured in scores.measured.items():
        if measured.refused:
            on_people = measured.side == "origin"
            riders = sum(mode in p.modes for p in people)
            run.missing.append(
                Missing(
                    what=f"{mode} times for {len(measured.refused):,} of "
                    + (f"{riders:,} people" if on_people else f"{len(sites):,} sites"),
                    why=md_cell(
                        measured.refused_why(
                            names,
                            mode,
                            "ranked without them on that mode"
                            if on_people
                            else "no one reaches them on that mode",
                        )
                    ),
                    how_to_get_it=refused_how(measured.refused),
                )
            )
    rescued = [m.rescued_note(names, mode) for mode, m in scores.measured.items()]
    run.notes += [md_cell(n) for n in (merged_note("candidates", merged), *rescued) if n]
    site = {point_id(s): s for s in sites}
    label = {sid: s.name or sid for sid, s in site.items()}
    matrix_id = app.store.put(
        Matrix(
            origins=tuple(p.point for p in people),
            destinations=tuple(sites),
            times=scores.fastest,
            modes=tuple(modes),
            travel_time_s=run.max_minutes * 60,
            direction="demand-to-facility",
            timing=group_timing(run.timings),
            ranking=run.ranking(
                [
                    RankingRow(
                        **_scored(s),
                        name=label[s.id],
                        fair_rank=scores.ranks["fairest"][s.id],
                        central_rank=scores.ranks["least_total"][s.id],
                        times=s.times,
                    )
                    for s in scores.ranked
                ]
            ),
        ),
        f"best location ({run.objective}) — {len(people)} people × {len(sites)} sites, {run.max_minutes} min",
    )
    per_site = {r.id: r for r in scores.summary.by_destination}
    ranked = [
        RankedPlace(
            **_scored(s),
            rank=i,
            name=label[s.id],
            lat=site[s.id].lat,
            lng=site[s.id].lng,
            median_s=s.median_s,
            fairest_rank=scores.ranks["fairest"][s.id],
            least_total_rank=scores.ranks["least_total"][s.id],
            within_budget_rank=scores.ranks["most_within_budget"][s.id],
            nearest_for=per_site[s.id].nearest_for,
            within=per_site[s.id].within,
            common_mean_s=per_site[s.id].common_mean_s,
        )
        for i, s in enumerate(scores.ranked, start=1)
    ]
    top = scores.ranked[0]
    picks: list[Pick] = []
    if top.reach_count:
        if top.reach_count < len(people):
            run.notes.append("average and worst cover only the people reached")
        alike = scores.like_for_like
        if alike is not None and alike.id != top.id:
            measure = (
                f"worst {minutes_text(alike.worst_s)}"
                if run.objective == "fairest"
                else f"average {minutes_text(alike.mean_s)}"
            )
            run.notes.append(
                "most people reached ranks first; over the people every reached site reaches "
                f"({alike.reach_count}), {md_cell(label[alike.id])} is best ({measure})"
            )
        picks.append(
            Pick(
                **_scored(top),
                role="best",
                measure=OBJECTIVES[run.objective],
                name=label[top.id],
                lat=site[top.id].lat,
                lng=site[top.id].lng,
                people=_person_times(top, people),
            )
        )
        pick_lines = [f"Best: {md_cell(label[top.id])}."]
    else:
        pick_lines = [f"Nobody reaches any site within {run.max_minutes} min."]
    gone = scores.summary.unreached_origins
    if picks and gone:
        pick_lines.append(
            f"{plural(len(gone), 'person reaches', 'people reach')} no site within "
            f"the budget ({md_cell(labels(gone, {}))})."
        )
    pick_lines += await run.motorways(picks, modes)
    output = run.output(
        search="sites",
        modes=modes,
        ranked=ranked,
        picks=picks,
        stored=len(sites),
        ids=BestLocationIds(matrix_id=matrix_id),
        endpoint="matrix",
        sites=len(sites),
    )
    output.data.unreached = gone[:UNREACHED_IDS] or None
    output.data.unreached_total = len(gone) or None
    return Reply(
        output,
        head=[
            f"Best location — {len(people)} people, {len(sites)} candidate sites, {run.max_minutes} min "
            f"budget: {OBJECTIVES[run.objective]}.",
            *pick_lines,
        ],
        rows=[
            *_ranking_lines(ranked[:10], len(people), sites=True),
            *(run.person_lines(picks[0], modes) if picks else []),
        ],
        then=_THEN,
    )


def register(mcp: MCPServer, app: AppContext) -> None:
    @mcp.tool(annotations=QUERY)
    @structured(BestLocationOutput)
    async def best_location(
        purpose: Annotated[
            Purpose,
            Field(
                description=(
                    "`meet`: a get-together; defaults to walking, cycling, public transport and driving, "
                    f"`fairest`, `max_minutes` {MEET_MINUTES}. `commute`: a regular trip to a fixed place; "
                    f"defaults to public transport, `most_within_budget`, `max_minutes` {COMMUTE_MINUTES}."
                )
            ),
        ],
        people: Annotated[Points, Field(description="Each person may carry their own `modes`. " + POINTS)],
        candidates: Annotated[
            OptionalPoints,
            Field(
                description=(
                    f"Up to {MAX_SITES:,} sites to score, one matrix per mode. Omit to search the grid. "
                    + POINTS
                )
            ),
        ] = None,
        objective: Annotated[
            Objective | None,
            Field(
                description=(
                    "Overrides the purpose's: `fairest` (shortest worst journey), `least_total` (shortest "
                    "combined) or `most_within_budget` (most within `max_minutes`, then shortest average). "
                    "Places more people reach rank first."
                )
            ),
        ] = None,
        modes: Annotated[
            list[Mode] | None,
            Field(
                description=(
                    "Modes for everyone who names none. `driving+public_transport` drives to a station and "
                    "goes on by public transport; `bus`, `train`, `driving+train` and "
                    "`cycling+public_transport` are Custom."
                )
            ),
        ] = None,
        max_minutes: Annotated[
            int | None,
            Field(ge=1, le=MATRIX_MAX_TRAVEL_TIME_S["custom"] // 60, description=BUDGET),
        ] = None,
        top_n: Annotated[int, Field(ge=1)] = 5,
        resolution: Annotated[
            int | None,
            Field(
                ge=COARSEST,
                le=FINEST,
                description=f"Grid search: H3 resolution {COARSEST}..{FINEST}; unset, it follows the modes "
                "and budget.",
            ),
        ] = None,
        area_resolution: Annotated[
            int,
            Field(
                ge=0,
                le=FINEST,
                description="Grid search for `most_within_budget`: the neighbourhoods' H3 resolution.",
            ),
        ] = 7,
        country: Annotated[
            str | None,
            Field(
                description=(
                    "Meet: ISO-2 code the answer is labelled with; unset, the first person's. Venues are "
                    "searched where the spots are."
                )
            ),
        ] = None,
        venue_radius_m: Annotated[float, Field(gt=0, le=MAX_RADIUS_M)] = 800,
        venue_category: Annotated[
            str | None,
            Field(
                description="Meet grid search ranked `fairest` or `least_total`: venues to meet at, "
                "e.g. `pub`, `cafe`; only spots that may have one within `venue_radius_m` are "
                "ranked, and those nearby are listed."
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
        long_run: LongRun = False,
    ) -> Reply:
        """The best place for a group of people to get to: where friends should
        meet, or where an office, school, clinic or depot should go so staff,
        pupils or patients can reach it. `purpose` says which and sets the
        defaults; for a commute, ask the user how people travel and pass it as
        `modes`.

        With `candidates` it scores those sites, stored as a `matrix_id`.
        Without, it searches the grid around the group (an even sample of a
        large group): single spots for
        `fairest` and `least_total`, with venues near them for `meet`, stored as
        a `meet_id`; or neighbourhoods to look in for `most_within_budget`,
        stored as an `areas_id`. To choose several sites together for many
        people, use `location_allocation`.

        Returns the top `top_n` places with every measure (grid spots: each
        ranking's top `top_n`, `rank` their place in the objective's), and
        each person's time by each mode to the best one; every place scored
        is stored with every person's times. Grid times are measured to a
        whole H3 cell, not the coordinate printed for it. An `arrival_time` needs `candidates`.
        """
        meet = purpose == "meet"
        read = await read_points(
            app, people, param="people", maximum=MAX_POINTS["core"], minimum=2 if meet else 1
        )
        group, assumed = _group(read.points, list(dict.fromkeys(modes or ())), purpose)
        notes = [_PURPOSE_TEXT[purpose]]
        if assumed:
            notes.append(
                "modes: nobody said how they travel, so everyone without their own `modes` is "
                "assumed to go by public transport — ask, and pass `modes` if not"
            )
        sites = None
        missing = list(read.missing)
        if candidates:
            shortlist = await read_points(app, candidates, param="candidates", maximum=MAX_SITES)
            sites = shortlist.points
            missing += shortlist.missing
        searched = group if sites is not None else sample_evenly(group, MAX_GRID_PEOPLE)
        travel = searched_modes(searched)
        drives = "driving" in travel
        timetabled = any(m in SCHEDULED_MODES for m in travel)

        given = locals()

        def journey(mode: Mode) -> JourneyOptions:
            # A setting one mode uses is not news on the others.
            unused: list[str] = []
            if mode not in SCHEDULED_MODES and timetabled:
                unused += ["range_minutes", "walking_minutes", "max_changes"]
            if mode != "driving" and drives:
                unused += ["traffic", "include_roads", "avoid_roads"]
            return journey_options(mode, given | dict.fromkeys(unused))

        max_minutes = max_minutes or (MEET_MINUTES if meet else COMMUTE_MINUTES)
        timings = group_timings(
            [journey(m) for m in travel],
            budget_minutes=max_minutes,
            places=[(p.point.lat, p.point.lng) for p in searched],
        )
        run = _Run(
            app=app,
            purpose=purpose,
            objective=objective or ("fairest" if meet else "most_within_budget"),
            max_minutes=max_minutes,
            top_n=top_n,
            people=searched,
            group=len(group),
            timings=timings,
            notes=notes,
            missing=missing,
        )
        if run.choice:
            notes.append(
                "the ranking scores each person's fastest mode; the suggested mode can differ: a "
                f"drive carries a {PARKING_PENALTY_S // 60} min parking allowance, and a walk or "
                f"cycle of {SHORT_ACTIVE_S // 60} min or less a {ACTIVE_BONUS_S / 60:g} min credit. "
                "Every mode's time is in each person's times (a mode missing there was not within "
                "the budget, or not searched for that person)"
            )
        if sites is not None:
            ignored = [
                name
                for name, given in (
                    ("venue_category", venue_category is not None),
                    ("venue_radius_m", venue_radius_m != 800),
                    ("resolution", resolution is not None),
                    ("area_resolution", area_resolution != 7),
                )
                if given
            ]
            if ignored:
                notes.append(
                    f"{', '.join(ignored)} ignored: {'they apply' if len(ignored) > 1 else 'it applies'} "
                    "only to a search without `candidates`"
                )
            return await _sites(run, sites, long_run=long_run)
        within_budget = run.objective == "most_within_budget"
        if venue_category is not None and (within_budget or not meet):
            notes.append(
                "venue_category ignored: it applies only to a meet-up ranked `fairest` or `least_total`"
            )
        grid, chosen = grid_resolution(
            timings,
            max_minutes=max_minutes,
            resolution=resolution,
            area_resolution=area_resolution if within_budget else None,
        )
        country_found, venues_gap = None, None
        if meet and not within_budget:
            first = searched[0].point
            country_found, venues_gap = await _venue_country(
                app, country, (first.lat, first.lng), venue_category
            )
        if len(searched) < len(group):
            notes.append(
                f"grid search over an even sample of {len(searched)} of {len(group)} people (pass "
                "`candidates` to score named sites for everyone)"
            )
        notes.append(
            f"H3 resolution {grid} ({cell_size(grid)})"
            + (f", chosen for a {max_minutes} min budget" if chosen else "")
        )
        found = await search_grids(
            app.traveltime(), searched, timings=timings, max_minutes=max_minutes, resolution=grid
        )
        with_times = run.mode_gaps(found.failed, found.refused, found.lost)
        if within_budget:
            return await _areas(
                run, found.grids, with_times, resolution=grid, area_resolution=area_resolution
            )
        return await _cells(
            run,
            found.grids,
            with_times,
            resolution=grid,
            country=country_found,
            venues_gap=venues_gap,
            venue_radius_m=venue_radius_m,
            venue_category=venue_category,
        )
