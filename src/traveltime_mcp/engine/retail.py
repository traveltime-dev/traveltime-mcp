"""Store catchments, and the two analyses on them: who wins each cell
(market share) and which store networks reach it (coverage overlap).

Each store is one H3 search unless it reuses a stored catchment, shares a
point with another store, was searched earlier in the session, or (with a
study area) is too far to reach it. Demand is read per cell: census residents
where the country has a census per cell, else the modelled estimate.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal
from weakref import WeakKeyDictionary

import h3

from traveltime_mcp.clients.data_api import (
    POPULATION_RESOLUTION,
    Census,
    DataApiClient,
    DataApiError,
    Measure,
    population_basis,
)
from traveltime_mcp.clients.traveltime import (
    Mode,
    RejectedOrigin,
    Search,
    Tier,
    TravelTimeClient,
    finest_servable_resolution,
    h3_max_travel_time_s,
)
from traveltime_mcp.core.huff import assign_nearest, huff_market_shares, union_cells
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.resolution import COARSEST, auto_resolution
from traveltime_mcp.core.timing import Timing, clock_matters, core_basis, when_text
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import Area

Method = Literal["huff", "nearest"]
# 35–64 is what the census's other three bands leave.
AgeBand = Literal["0-15", "16-34", "35-64", "65+"]
PullSource = Literal["supplied", "density", "floored", "density-unavailable"]

_STAND_IN = (
    "Pass the store as lat/lng, or the area_id of a single-origin, single-band catchment "
    "built with this run's mode and minutes."
)


@dataclass(frozen=True)
class Store:
    """A store as a run takes it: its point, its label in the reply, and the
    stored catchment (`area_id`) it reuses instead of a search, if any."""

    point: Point
    label: str
    area_id: str | None = None
    area: Area | None = None


def catchment_origin(ref: str, area: Area) -> Point:
    """The store a stored catchment stands for: its one origin."""
    if len(area.origins) != 1:
        raise InputError(
            f"`{ref}` has no single origin point, so it cannot stand in for a store. {_STAND_IN}"
        )
    return area.origins[0]


def _settings(search: Search) -> dict[str, Any]:
    flat = asdict(search)
    return {**flat.pop("journey"), **{f"snap_{k}": v for k, v in flat.pop("snap").items()}, **flat}


def searched_on(search: Search, mode: Mode) -> str:
    """A search's time basis in words."""
    at = search.departure_time or search.arrival_time
    if at is None:
        return f"on Core's {core_basis(search)}"
    return f"{'departing' if search.departure_time else 'arriving by'} {when_text(at, mode)}"


def check_catchment(store: Store, *, mode: Mode, travel_time_s: int, timing: Timing) -> None:
    """Refuse a stored catchment that is not what this run would search for the store."""
    area, minutes = store.area, travel_time_s // 60
    if area is None:
        return
    band, problem = area.band, None
    if area.metres is not None:
        problem = "is an isodistance, not a travel-time catchment"
    elif not area.timed:
        problem = "holds no travel times"
    elif band and band.lower_minutes:
        problem = (
            f"is the {band.lower_minutes}–{band.upper_minutes} min ring of its isochrone, leaving "
            f"out everyone within {band.lower_minutes} min of the store"
        )
    elif area.mode not in (None, mode):
        problem = f"is a {area.mode} catchment, but this run is {mode}"
    elif band and band.upper_minutes != minutes:
        problem = f"reaches {band.upper_minutes} min, but this run is {minutes} min"
    elif band and (band.search_minutes or 0) > minutes:
        problem = (
            f"was cut from a {band.search_minutes} min search, so it may hold fewer cells than a "
            f"{minutes} min search alone; rerun `isochrone` with `bands_minutes=[{minutes}]`"
        )
    if problem:
        raise InputError(f"`{store.area_id}` {problem}. {_STAND_IN}")
    searched = area.timing.search if area.timing else Search()
    if clock_matters(mode) and searched != timing.search:
        was, now = _settings(searched), _settings(timing.search)
        differ = sorted(k for k in now if was[k] != now[k])
        which = f" (they differ in {', '.join(differ)})" if searched.tier == timing.tier else ""
        raise InputError(
            f"`{store.area_id}` was searched {searched_on(searched, mode)}; this run searches "
            f"{searched_on(timing.search, mode)}{which}. Pass the store as lat/lng, or rerun "
            "`isochrone` with this run's journey settings."
        )


def one_grid(areas: Iterable[tuple[str, str, Area]]) -> int | None:
    """The H3 resolution the (subject, id, area) stored areas share, if any.
    Cells on two grids never meet, so two grids are refused."""
    first: tuple[str, str, int] | None = None
    for subject, ref, area in areas:
        grid = area.resolution
        if grid is None:
            continue
        if first is None:
            first = (subject, ref, grid)
            continue
        if grid == first[2]:
            continue
        tier: Tier = area.timing.tier if area.timing else "core"
        ceiling = h3_max_travel_time_s(first[2], tier)
        upper = area.band.upper_minutes if area.band else 0
        rebuild = (
            f"Re-run `isochrone` for it with `resolution={first[2]}`, or pass a lat/lng point instead."
            if upper * 60 <= ceiling
            else f"The {tier.capitalize()} endpoint serves resolution {first[2]} up to {ceiling // 60} min."
        )
        raise InputError(
            f"{subject} is `{ref}`, at H3 resolution {grid}, but {first[0]} is `{first[1]}`, at "
            f"{first[2]}: one run joins on one grid. {rebuild}"
        )
    return first[2] if first else None


def budget_grid(mode: Mode, travel_time_s: int, tier: Tier) -> int:
    """The grid a run with no stored area searches on, as `isochrone` picks it."""
    wanted = auto_resolution(mode, travel_time_s)
    return finest_servable_resolution(travel_time_s, tier=tier, finest=wanted, coarsest=COARSEST) or wanted


def check_study_area(ref: str, area: Area, *, travel_time_s: int, tier: Tier) -> None:
    """Refuse a study area with no cells, or on a grid this run's budget cannot
    be searched on: the stores are searched on its grid."""
    grid = area.resolution
    if grid is None:
        raise InputError(f"area_id: `{ref}` holds no cells, so there is nothing to split or cover.")
    ceiling = h3_max_travel_time_s(grid, tier)
    if travel_time_s > ceiling:
        raise InputError(
            f"area_id: `{ref}` is on H3 resolution {grid}, where the {tier.capitalize()} endpoint "
            f"searches at most {ceiling // 60} min; `max_minutes` is {travel_time_s // 60}. Lower "
            "`max_minutes`, or use an area on a coarser grid."
        )


# A point, mode, budget, time basis and grid.
_Key = tuple[float, float, Mode, int, Search, int]
# What the session keeps, in cells: one long drive can be tens of thousands.
_CACHE_MAX_CELLS = 1_000_000


class _Catchments:
    """A session's searched catchments, so the same stores run again are not
    searched twice; the least recently used go first."""

    def __init__(self) -> None:
        self._entries: OrderedDict[_Key, dict[str, int]] = OrderedDict()
        self._cells = 0

    def get(self, key: _Key) -> dict[str, int] | None:
        found = self._entries.get(key)
        if found is not None:
            self._entries.move_to_end(key)
        return found

    def put(self, key: _Key, cells: dict[str, int]) -> None:
        if len(cells) > _CACHE_MAX_CELLS or key in self._entries:
            return
        self._entries[key] = cells
        self._cells += len(cells)
        while self._cells > _CACHE_MAX_CELLS:
            self._cells -= len(self._entries.popitem(last=False)[1])


# One per TravelTime client, which lives as long as the session's keys do.
_SESSIONS: WeakKeyDictionary[TravelTimeClient, _Catchments] = WeakKeyDictionary()

# What one run's catchments may hold, in cells (about 120 bytes each placed).
# The searches go out in parts, the first small, so a run that would pass it
# stops early rather than at the end.
MAX_RUN_CELLS = 5_000_000
_FIRST_PART = 100
_PART = 1_000

# The fastest door-to-door average each mode could reach, km/h: a bound, not
# an estimate, so a store farther than this covers in the time cannot arrive.
_TOP_SPEED_KMH = {"walking": 10, "cycling": 40, "driving": 200}
_HIGH_SPEED_RAIL_KMH = 350
# Study cells are tested by their parents here: far fewer distances, at most a
# parent's width lost, allowed for below.
_REACH_TEST_RES = 6


def _far(stores: Sequence[Store], study: Iterable[str], mode: Mode, travel_time_s: int) -> set[int]:
    """The stores (by index) too far from every study cell to reach any in
    `travel_time_s`. A reused catchment costs nothing and is never dropped."""
    centres = [h3.cell_to_latlng(p) for p in {h3.cell_to_parent(c, _REACH_TEST_RES) for c in study}]
    if not centres:
        return set()
    # A hexagon's circumradius is its edge; doubled for distortion and for
    # children that stick out of their parent.
    slack_km = 2 * h3.average_hexagon_edge_length(_REACH_TEST_RES, unit="km")
    limit_km = _TOP_SPEED_KMH.get(mode, _HIGH_SPEED_RAIL_KMH) * travel_time_s / 3600 + slack_km
    return {
        i
        for i, s in enumerate(stores)
        if s.area is None
        and min(h3.great_circle_distance((s.point.lat, s.point.lng), c, unit="km") for c in centres)
        > limit_km
    }


@dataclass(frozen=True)
class ReachPlan:
    """The catchments a run already holds, by store index, and the searches it
    still has to send: one per point, after the far, reused and cached stores."""

    stores: tuple[Store, ...]
    mode: Mode
    travel_time_s: int
    search: Search
    resolution: int
    study: frozenset[str] | None
    far: frozenset[int]
    in_hand: dict[int, dict[str, int]]
    pending: dict[_Key, list[int]]

    @property
    def searches(self) -> int:
        return len(self.pending)


def plan_reach(
    tt: TravelTimeClient,
    stores: Sequence[Store],
    *,
    mode: Mode,
    travel_time_s: int,
    search: Search,
    resolution: int,
    study_cells: Iterable[str] | None = None,
) -> ReachPlan:
    session = _SESSIONS.setdefault(tt, _Catchments())
    study = frozenset(study_cells) if study_cells is not None else None
    far = _far(stores, study, mode, travel_time_s) if study is not None else set()
    in_hand: dict[int, dict[str, int]] = {}
    pending: dict[_Key, list[int]] = {}
    for i, s in enumerate(stores):
        if i in far:
            continue
        if s.area is not None:
            in_hand[i] = {h: t for h, t in s.area.cells.items() if t is not None}
            continue
        key = (round(s.point.lat, 6), round(s.point.lng, 6), mode, travel_time_s, search, resolution)
        if (found := session.get(key)) is not None:
            in_hand[i] = found
        else:
            pending.setdefault(key, []).append(i)
    return ReachPlan(
        tuple(stores), mode, travel_time_s, search, resolution, study, frozenset(far), in_hand, pending
    )


@dataclass(frozen=True)
class Reach:
    """Every store's catchment, in store order, clipped to the study cells; a
    store the API would not search from (`rejected`, flagged as
    `RejectedOrigin.unserved` is), or too far to reach the study, reaches
    nothing."""

    stores: tuple[Store, ...]
    cells: list[dict[str, int]]
    resolution: int
    searched: int
    rejected: list[tuple[Store, bool]]
    far: list[Store]


async def build_reach(tt: TravelTimeClient, plan: ReachPlan) -> Reach:
    """Send the plan's searches, ten to a request and paced, in parts that go
    into the session as they land, so a rerun after a failure searches only
    what is missing. Refused when the parts so far project past `MAX_RUN_CELLS`."""
    session = _SESSIONS.setdefault(tt, _Catchments())
    keep = plan.study

    def clip(cells: dict[str, int]) -> dict[str, int]:
        return cells if keep is None else {h: t for h, t in cells.items() if h in keep}

    cells: list[dict[str, int]] = [{} for _ in plan.stores]
    for i, held in plan.in_hand.items():
        cells[i] = clip(held)
    in_hand = sum(len(cells[i]) for i in plan.in_hand)
    items = list(plan.pending.items())
    if len(items) > _FIRST_PART:
        await tt.plan_searches(len(items))
    rejected: list[tuple[int, bool]] = []
    refused = kept = landed = done = 0
    while done < len(items):
        part = items[done : done + (_PART if done else _FIRST_PART)]
        origins = [(plan.stores[group[0]].point.lat, plan.stores[group[0]].point.lng) for _, group in part]
        dropped: list[RejectedOrigin] = []
        searched = await tt.h3_cells_each(
            origins=origins,
            mode=plan.mode,
            travel_time_s=plan.travel_time_s,
            resolution=plan.resolution,
            search=plan.search,
            rejected=dropped,
        )
        unserved = {(o.lat, o.lng) for o in dropped if o.unserved}
        for (key, group), at, found in zip(part, origins, searched, strict=True):
            if found is None:
                # Dropped from its request, so it cost no hit.
                refused += 1
                rejected += [(i, at in unserved) for i in group]
                continue
            session.put(key, found)
            landed += len(found)
            clipped = clip(found)
            kept += len(clipped)
            for i in group:
                cells[i] = clipped
        done += len(part)
        if done < len(items):
            # What the run would hold at the end, or the next part as it lands unclipped.
            projected = max(
                in_hand + kept * len(items) // done, landed * min(_PART, len(items) - done) // done
            )
            if projected > MAX_RUN_CELLS:
                raise InputError(
                    f"{len(items):,} store searches project to about {projected:,} cells from the "
                    f"first {done:,}, past the {MAX_RUN_CELLS:,} one call holds. Shorten "
                    "`max_minutes` or pass fewer stores; a rerun this session reuses the "
                    "catchments already searched."
                )
    return Reach(
        stores=plan.stores,
        cells=cells,
        resolution=plan.resolution,
        searched=len(items) - refused,
        rejected=[(plan.stores[i], unserved) for i, unserved in rejected],
        far=[plan.stores[i] for i in sorted(plan.far)],
    )


@dataclass(frozen=True)
class Demand:
    """Per-cell demand, the measure it is on, and what that measure missed."""

    by_cell: dict[str, float]
    measure: Measure
    basis: str
    # Cells with no figure on any measure: they weigh zero.
    unmeasured_cells: int
    notes: tuple[str, ...]
    ages: AgeBand | None

    @property
    def total(self) -> int:
        return round(sum(self.by_cell.values()))

    def of(self, cells: Iterable[str]) -> int:
        return round(sum(self.by_cell.get(h, 0.0) for h in cells))

    def caveats(self) -> list[str]:
        unmeasured = (
            [f"no population data for {self.unmeasured_cells:,} of the cells; they count as zero demand"]
            if self.unmeasured_cells
            else []
        )
        return [*self.notes, *unmeasured]


def _age_share(census: Census, band: AgeBand) -> float | None:
    young, adult, old = census.age_0_15_share, census.age_16_34_share, census.age_65_plus_share
    if young is None or adult is None or old is None:
        return None
    if band == "35-64":
        # Rounded shares can sum past 1.
        return max(0.0, 1 - young - adult - old)
    return {"0-15": young, "16-34": adult, "65+": old}[band]


async def read_demand(
    data_api: DataApiClient, cells: list[str], *, country: str, ages: AgeBand | None
) -> Demand:
    """Each cell's demand on one measure, never a mix: census residents (of
    `ages`, where the census has bands) wherever the country has a census per
    cell, else the modelled estimate. A lived-in cell the census misses
    counts zero, and is noted."""
    rows: dict[str, Census] = await data_api.population_cells(cells, country=country)
    band = ages.replace("-", "–") if ages else ""
    everyone = (
        (f"demand counts everyone, not only those aged {band}: the census age bands could not be read",)
        if ages
        else ()
    )
    modelled = {h: float(c.population) for h, c in rows.items() if c.population is not None}
    census = {h: float(c.residents) for h, c in rows.items() if c.residents is not None}
    if not census:
        unmeasured = sum(h not in modelled for h in cells)
        return Demand(modelled, "population", population_basis("population"), unmeasured, everyone, None)
    banded: dict[str, float] = {}
    if ages:
        for h, people in census.items():
            share = _age_share(rows[h], ages) if people else 0.0
            if share is not None:
                banded[h] = people * share
    # Fields, parks and water have no census area and a modelled zero: nobody
    # lives there on either measure, so they are no gap in the census.
    for h, people in modelled.items():
        if people == 0 and h not in census:
            census[h] = banded[h] = 0.0
    notes: tuple[str, ...] = ()
    if ages and not any(census[h] for h in banded):
        ages, notes = None, everyone
    by_cell = banded if ages else census
    missed = [h for h in census.keys() | modelled.keys() if h not in by_cell]
    if missed:
        people = sum(modelled.get(h, 0.0) for h in missed)
        notes += (
            f"no census {'age bands' if ages else 'residents'} in {len(missed):,} lived-in "
            f"cell{'s' * (len(missed) > 1)}, counted as zero demand ({people:,.0f} people of all "
            "ages on the modelled estimate)",
        )
    sources = (c.census_source for c in rows.values() if c.census_source)
    basis = population_basis("residents", sources) + (f", aged {band}" if ages else "")
    unmeasured = sum(h not in census and h not in modelled for h in cells)
    return Demand(by_cell, "residents", basis, unmeasured, notes, ages)


async def _demand(
    data_api: DataApiClient, cells: list[str], country: str | None, ages: AgeBand | None
) -> tuple[Demand | None, str | None]:
    """The demand, or why there is none; the cells stand without it."""
    if country is None or not cells:
        return None, None
    try:
        return await read_demand(data_api, cells, country=country, ages=ages), None
    except DataApiError as exc:
        return None, str(exc)


@dataclass(frozen=True)
class Pull:
    """A store's attractiveness, and where it came from."""

    value: float
    source: PullSource


async def store_pulls(data_api: DataApiClient, stores: Sequence[Store], *, country: str | None) -> list[Pull]:
    """A supplied `attractiveness`, else the POI count in the store's cell and
    its neighbours, floored at its `size` (1 when none is given, so no store
    weighs nothing). Every neighbourhood is read in one request."""
    rings = {
        i: h3.grid_disk(h3.latlng_to_cell(s.point.lat, s.point.lng, POPULATION_RESOLUTION), 1)
        for i, s in enumerate(stores)
        if s.point.attractiveness is None
    }
    counts: dict[str, int] | None = None
    if rings and country:
        try:
            rows = await data_api.place_counts(sorted({h for ring in rings.values() for h in ring}))
            counts = {r["cell"]: int(r.get("count") or 0) for r in rows}
        except DataApiError:
            counts = None
    pulls = []
    for i, s in enumerate(stores):
        floor = s.point.size if s.point.size is not None else 1.0
        if s.point.attractiveness is not None:
            pulls.append(Pull(s.point.attractiveness, "supplied"))
        elif counts is None:
            pulls.append(Pull(floor, "density-unavailable"))
        elif (total := float(sum(counts.get(h, 0) for h in rings[i]))) > floor:
            pulls.append(Pull(total, "density"))
        else:
            pulls.append(Pull(floor, "floored"))
    return pulls


# Density this many times a supplied `size` is worth saying it was overridden.
_SWAMP_RATIO = 3.0


def swamped_sizes(stores: Sequence[Store], pulls: Sequence[Pull]) -> list[str]:
    """A note for each store whose supplied `size` POI density left far behind."""
    return [
        f"supplied `size` overridden by POI density: {s.label} is modelled on POI density "
        f"{p.value:,.0f}, not the supplied size {s.point.size:,.0f} — pass `attractiveness` to "
        "set the value outright"
        for s, p in zip(stores, pulls, strict=True)
        if p.source == "density" and s.point.size is not None and p.value > _SWAMP_RATIO * s.point.size
    ]


@dataclass(frozen=True)
class Split:
    """One scenario's split, per store: demand won (expected customers under
    huff), and the cells won, {h3: seconds}; no cell is won twice."""

    demand: list[float]
    won: list[dict[str, int]]


def _split(
    reach: list[dict[str, int]],
    method: Method,
    pulls: Sequence[Pull],
    by_cell: dict[str, float],
    alpha: float,
    beta: float,
) -> Split:
    results = {str(i): cells for i, cells in enumerate(reach)}
    won: list[dict[str, int]] = [{} for _ in reach]
    if method == "nearest":
        for cell in assign_nearest(results).values():
            won[int(cell.location_id)][cell.h3] = cell.seconds
        return Split([sum(by_cell.get(h, 0.0) for h in w) for w in won], won)
    attraction = {str(i): p.value for i, p in enumerate(pulls)}
    huff = huff_market_shares(list(results), results, attraction, by_cell, alpha=alpha, beta=beta)
    for h, winner in huff.winner_by_cell.items():
        won[int(winner)][h] = results[winner][h]
    return Split(list(huff.expected.values()), won)


@dataclass(frozen=True)
class MarketShare:
    after: Split
    # With proposed stores, the split among the existing ones alone.
    before: Split | None
    # huff only: each store's pull.
    pulls: list[Pull]
    demand: Demand | None
    # Why there is no demand, when the Data API could not give it.
    unmeasured: str | None
    # huff: demand in cells 2+ stores reach, the only demand the model splits.
    contested: float


async def market_share(
    data_api: DataApiClient,
    reach: Reach,
    *,
    existing: int,
    method: Method,
    alpha: float,
    beta: float,
    country: str | None,
    ages: AgeBand | None,
) -> MarketShare:
    """Split the cells `reach` holds between its stores, and with any stores
    past the first `existing` (the proposed), split them again without those."""
    pulls = await store_pulls(data_api, reach.stores, country=country) if method == "huff" else []
    reached = list(dict.fromkeys(h for cells in reach.cells for h in cells))
    demand, unmeasured = await _demand(data_api, reached, country, ages)
    by_cell = demand.by_cell if demand else {}
    after = _split(reach.cells, method, pulls, by_cell, alpha, beta)
    before = (
        _split(reach.cells[:existing], method, pulls[:existing], by_cell, alpha, beta)
        if existing < len(reach.stores)
        else None
    )
    contested = 0.0
    if method == "huff" and demand:
        contested = sum(by_cell.get(h, 0.0) for h, n in site_counts(reach).items() if n > 1)
    return MarketShare(after, before, pulls, demand, unmeasured, contested)


@dataclass(frozen=True)
class Coverage:
    # Each combination of networks that reaches some cell → those cells,
    # {h3: seconds to the nearest store in any of them}.
    combos: dict[frozenset[str], dict[str, int]]
    # The study cells no network reaches; None without a study area.
    gap: list[str] | None
    # The study cells, or everywhere some network reaches.
    universe: list[str]
    demand: Demand | None
    unmeasured: str | None

    def demand_of(self, cells: Iterable[str]) -> int | None:
        return self.demand.of(cells) if self.demand else None


async def coverage(
    data_api: DataApiClient,
    reach: Reach,
    *,
    networks: Sequence[str],
    study_cells: list[str] | None,
    country: str | None,
    ages: AgeBand | None,
) -> Coverage:
    """Sort cells by which networks reach them (`networks` names each store's,
    in store order). With `study_cells` only those count, and the ones no
    network reaches are the gap; without, the area is everywhere some network
    reaches."""
    fastest: dict[str, dict[str, int]] = {name: {} for name in networks}
    for name, cells in zip(networks, reach.cells, strict=True):
        best = fastest[name]
        for h, seconds in cells.items():
            if seconds < best.get(h, seconds + 1):
                best[h] = seconds
    universe = study_cells if study_cells is not None else union_cells(fastest)
    combos: dict[frozenset[str], dict[str, int]] = {}
    gap: list[str] | None = [] if study_cells is not None else None
    for h in universe:
        who = frozenset(n for n in fastest if h in fastest[n])
        if who:
            combos.setdefault(who, {})[h] = min(fastest[n][h] for n in who)
        elif gap is not None:
            gap.append(h)
    demand, unmeasured = await _demand(data_api, universe, country, ages)
    return Coverage(combos, gap, universe, demand, unmeasured)


def site_counts(reach: Reach) -> Counter[str]:
    """How many stores reach each cell."""
    return Counter(h for cells in reach.cells for h in cells)
