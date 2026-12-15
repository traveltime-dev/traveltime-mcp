"""Many-to-many travel times.

One side is searched, one hit per point; the other rides along in every
search. A side riding along may hold what one search of the tier carries:
100,000 points on Core, 2,000 on Custom. Past the 240 minutes a Custom
matrix search reaches, the pairs it leaves unreachable are measured by
/routes, which reaches 12 hours.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from traveltime_mcp.clients.traveltime import (
    DEFAULT_SNAP_THRESHOLD_M,
    MATRIX_MAX_TRAVEL_TIME_S,
    RESCUE_SNAP,
    ROUTE_MODES,
    ROUTES_MAX_TRAVEL_TIME_S,
    SCHEDULED_MODES,
    Direction,
    MatrixPoint,
    MatrixProperty,
    Mode,
    Snap,
    Tier,
    TravelTimeClient,
    TravelTimeRequestError,
    matrix_searches,
)
from traveltime_mcp.core.meet import whole_minutes
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.timing import Anchor, JourneyOptions, Timing
from traveltime_mcp.engine.route import top_roads
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import PairDetail

Side = Literal["origin", "destination"]

MAX_POINTS: dict[Tier, int] = {"core": 100_000, "custom": 2_000}
# A cap of this server's own: the pairs one stored matrix holds. Its size in
# memory and on disk bounds it; a million pairs is a CSV of about 100 MB.
MAX_PAIRS = 1_000_000
# A route per pair carries the journey's every part, so it is asked for on a
# smaller matrix only; past this the times still come back, without it.
MAX_ROUTE_PAIRS = 2_000
# Pairs past 240 minutes measured by /routes, up to this many a call.
MAX_LONG_PAIRS = 200
# The longest journey /routes measures.
MAX_MINUTES = ROUTES_MAX_TRAVEL_TIME_S // 60
# What to try for a point no road is near enough to search from.
MOVE_ONTO_ROAD = "check the point is where it should be, try another mode, or move it onto a road"
# What to try for one TravelTime doesn't serve (`RejectedOrigin.unserved`).
CHECK_THE_POINT = "check the point is where it should be, or try another mode"
# Where a point is that TravelTime doesn't serve searches at.
UNSERVED = "off its maps, or across maps it doesn't join"


def not_served(mode: Mode, at: str) -> str:
    """That TravelTime doesn't serve `mode` searches at the points `at` names."""
    return f"TravelTime doesn't serve {mode} searches at {at}: {UNSERVED}"


def point_id(point: Point) -> str:
    """A matrix point's id, which `side_points` always sets."""
    assert point.id is not None
    return point.id


def side_points(points: Sequence[Point], prefix: str, taken: Collection[str] = ()) -> tuple[list[Point], int]:
    """`points` with ids unique on their side, and how many repeats were
    merged: a point listed twice (one id, place, name and weight, as
    overlapping POI results give) is searched once. Each keeps its own id,
    else `prefix` and its position; any other id shared, or `taken` by
    another list on the side, gets a count."""
    kept: dict[tuple[object, ...], tuple[int, Point]] = {}
    for i, p in enumerate(points, start=1):
        key = (p.id, p.lat, p.lng, p.name, p.weight) if p.id else (i,)
        kept.setdefault(key, (i, p))
    given = {p.id for _, p in kept.values() if p.id}
    used = set(taken)
    counts: dict[str, int] = {}
    out: list[Point] = []
    for i, p in kept.values():
        pid = base = p.id or f"{prefix}{i}"
        n = counts.get(base, 1)
        while pid in used or (pid != p.id and pid in given):
            n += 1
            pid = f"{base} ({n})"
        used.add(pid)
        counts[base] = n
        out.append(p if pid == p.id else replace(p, id=pid))
    return out, len(points) - len(kept)


def merged_note(param: str, repeats: int) -> str | None:
    if not repeats:
        return None
    return (
        f"{param}: {repeats:,} {'repeat' if repeats == 1 else 'repeats'} of a point (same id, "
        "same place) measured once"
    )


def cheaper_anchor(origins: int, destinations: int, direction: Direction = "demand-to-facility") -> Anchor:
    """The end a time we choose anchors: whichever searches fewer points
    (departure on a tie)."""
    leaving = matrix_searches(origins, destinations, direction=direction, anchor="departure")[1]
    arriving = matrix_searches(origins, destinations, direction=direction, anchor="arrival")[1]
    return "arrival" if arriving < leaving else "departure"


def custom_need(properties: Sequence[MatrixProperty], mode: Mode) -> str | None:
    """The properties asked for that only Custom serves, as a reason to leave Core."""
    needs = [p for p in properties if p == "route" or (p == "fares" and mode in SCHEDULED_MODES)]
    return f"properties={','.join(needs)}" if needs else None


def resolve_timing(
    options: JourneyOptions,
    *,
    budget_minutes: int,
    origins: Sequence[Point],
    destinations: Sequence[Point],
    direction: Direction = "demand-to-facility",
    custom_only: str | None = None,
) -> Timing:
    """`options` resolved for a matrix. A time we choose anchors the end that
    searches fewer points, in the morning of the side searched."""
    timing = options.resolve(budget_minutes=budget_minutes, custom_only=custom_only)
    if not timing.chosen_time:
        return timing
    anchor = cheaper_anchor(len(origins), len(destinations), direction)
    side, _ = matrix_searches(len(origins), len(destinations), direction=direction, anchor=anchor)
    searched = origins if side == "origin" else destinations
    return options.resolve(
        budget_minutes=budget_minutes,
        custom_only=custom_only,
        anchor=anchor,
        places=[(p.lat, p.lng) for p in searched],
    )


def check_matrices(
    matrices: Sequence[tuple[int, int, Timing]],
    *,
    names: tuple[str, str],
    remedies: Mapping[str, str],
    direction: Direction = "demand-to-facility",
) -> dict[str, int]:
    """The searches each side takes across one call's matrices (origins,
    destinations, timing), by its name in `names`. Refuses a side riding
    along past what one search of its tier carries, or more pairs than one
    stored matrix holds, ending with the remedy for the side to cut."""
    searches = dict.fromkeys(names, 0)
    sizes = dict.fromkeys(names, 0)
    pairs = 0
    for origins, destinations, timing in matrices:
        side, n = matrix_searches(origins, destinations, direction=direction, anchor=timing.anchor)
        searched, riding, riding_name = (
            (names[0], destinations, names[1]) if side == "origin" else (names[1], origins, names[0])
        )
        cap = MAX_POINTS[timing.tier]
        if riding > cap:
            raise InputError(
                f"{riding:,} {riding_name} ride along each {timing.tier.capitalize()} search, "
                f"which carries at most {cap:,}: {remedies[riding_name]}."
            )
        searches[searched] += n
        sizes[names[0]] += origins
        sizes[names[1]] += destinations
        pairs += origins * destinations
    if pairs > MAX_PAIRS:
        larger = max(names, key=sizes.__getitem__)
        raise InputError(
            f"{pairs:,} pairs is past the {MAX_PAIRS:,} one stored matrix holds, a limit of this "
            f"server rather than the TravelTime API: {remedies[larger]}."
        )
    return searches


def route_summary(parts: Sequence[Mapping[str, Any]]) -> tuple[str, int | None]:
    """A pair's route in a line, and how often it changes between services.

    The API sends a journey as many short parts (every road segment, every
    walk to a platform). Consecutive parts on one mode and line merge; a walk
    under a minute is left out of the line but not the time; a drive names the
    roads that carried most of it."""

    def merged(parts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        legs: list[dict[str, Any]] = []
        for part in parts:
            roads = dict(part.get("roads") or {})
            if part.get("road"):
                roads[part["road"]] = roads.get(part["road"], 0) + part["distance_m"]
            if legs and (legs[-1]["mode"], legs[-1].get("line")) == (part["mode"], part.get("line")):
                last = legs[-1]
                last["travel_time_s"] += part["travel_time_s"]
                last["distance_m"] += part["distance_m"]
                for road, metres in roads.items():
                    last["roads"][road] = last["roads"].get(road, 0) + metres
            else:
                # The part's own `road` is in `roads` now; kept, a second pass
                # would count it again at the whole leg's length.
                legs.append({**{k: v for k, v in part.items() if k != "road"}, "roads": roads})
        return legs

    def word(leg: Mapping[str, Any]) -> str:
        what = leg["mode"].replace("_", " ") + (f" {leg['line']}" if leg.get("line") else "")
        roads = top_roads(leg["mode"], leg["roads"])
        return f"{what} {whole_minutes(leg['travel_time_s'])} min" + (
            f" via {', '.join(roads)}" if roads else ""
        )

    legs = merged(parts)
    # A drive broken by a moment's walk (a car park, a ferry ramp) reads as
    # one drive once the moment is left out.
    shown = merged([leg for leg in legs if leg.get("line") or leg["travel_time_s"] >= 60])
    services = sum(leg["type"] == "public_transport" for leg in legs)
    return " → ".join(word(leg) for leg in shown or legs), (services - 1 if services else None)


def _pair_detail(raw: Mapping[str, Any]) -> PairDetail:
    route, changes = route_summary(raw["route"]) if "route" in raw else (None, None)
    return PairDetail(
        distance_m=raw.get("distance_m"),
        fares=raw.get("fares"),
        currency=raw.get("currency"),
        route=route,
        changes=changes,
    )


@dataclass(frozen=True)
class Measured:
    """A searched matrix: seconds for each reachable origin → destination
    pair, the extras asked for, the farthest from a searched point the API
    looked for a road (`snap_m`), and the searched side's points it refused
    to start from (`refused`, flagged as `RejectedOrigin.unserved` is) or
    served only from a road further off (`rescued`), whose times are
    optimistic."""

    times: dict[str, dict[str, int]]
    details: dict[str, dict[str, PairDetail]]
    side: Side
    snap_m: int
    refused: Mapping[str, bool] = field(default_factory=dict)
    rescued: tuple[str, ...] = ()

    @property
    def reachable_pairs(self) -> int:
        return sum(len(row) for row in self.times.values())

    def reached(self) -> set[str]:
        """The searched points that reach anyone."""
        if self.side == "origin":
            return {o for o, row in self.times.items() if row}
        return {d for row in self.times.values() for d in row}

    def rescued_note(self, names: Mapping[str, str | None], mode: Mode) -> str | None:
        if not self.rescued:
            return None
        note = (
            f"{labels(self.rescued, names)}: no {mode} road within {DEFAULT_SNAP_THRESHOLD_M:,} m, "
            f"so measured from the nearest one up to {RESCUE_SNAP.threshold_m:,} m away with the "
            "walk to it not counted — their times start at that road, so are optimistic"
        )
        reached = self.reached()
        if empty := [i for i in self.rescued if i not in reached]:
            note += f"; {labels(empty, names)} reached nothing even so, and may have no road near"
        return note

    def refused_why(self, names: Mapping[str, str | None], mode: Mode, effect: str) -> str:
        near = f"within {self.snap_m:,} m of"
        return refusal_text(self.refused, names, mode, near=near, effect=effect)


def refusal_text(
    refused: Mapping[str, bool], names: Mapping[str, str | None], mode: Mode, *, near: str, effect: str
) -> str:
    """Why the API refused to search from points (id → flagged as
    `RejectedOrigin.unserved` is; a road is looked for `near` them), then
    `effect`."""
    road = [i for i, unserved in refused.items() if not unserved]
    unserved = [i for i, unserved in refused.items() if unserved]
    parts = []
    if road:
        parts.append(f"no {mode} road {near} {labels(road, names)}")
    if unserved:
        parts.append(not_served(mode, labels(unserved, names)))
    return "; ".join([*parts, effect])


def refused_how(refused: Mapping[str, bool]) -> str:
    """What to try for points the API refused."""
    return CHECK_THE_POINT if all(refused.values()) else MOVE_ONTO_ROAD


def labels(ids: Sequence[str], names: Mapping[str, str | None]) -> str:
    """Up to ten ids as the caller named them, and how many more."""
    shown = [f"{names[i]} ({i})" if names.get(i) and names[i] != i else i for i in ids[:10]]
    if len(ids) > len(shown):
        shown.append(f"{len(ids) - len(shown):,} more")
    return ", ".join(shown)


def _matrix_point(point: Point) -> MatrixPoint:
    return MatrixPoint(id=point_id(point), lat=point.lat, lng=point.lng)


async def measure(
    tt: TravelTimeClient,
    origins: Sequence[Point],
    destinations: Sequence[Point],
    *,
    mode: Mode,
    timing: Timing,
    travel_time_s: int,
    direction: Direction = "demand-to-facility",
    properties: tuple[MatrixProperty, ...] = (),
) -> Measured:
    """Every pair within `travel_time_s`. A searched point the API refuses is
    dropped; one with no road near is first tried again, under the API's own
    snap, from a road up to `RESCUE_SNAP` away (a snap the caller set is
    theirs to keep). One TravelTime doesn't serve is not tried again."""
    refused: dict[str, bool] = {}
    rescued: list[str] = []
    raw: dict[str, dict[str, dict[str, Any]]] = {}
    rescue = RESCUE_SNAP if timing.search.snap == Snap() else None
    times = await tt.time_filter(
        origins=[_matrix_point(p) for p in origins],
        destinations=[_matrix_point(p) for p in destinations],
        mode=mode,
        travel_time_s=travel_time_s,
        direction=direction,
        search=timing.search,
        rejected=refused,
        rescue=rescue,
        rescued=rescued,
        properties=properties,
        details=raw,
    )
    side, _ = matrix_searches(len(origins), len(destinations), direction=direction, anchor=timing.anchor)
    return Measured(
        times=times,
        details={o: {d: _pair_detail(x) for d, x in row.items()} for o, row in raw.items()},
        side="origin" if side == "origin" else "destination",
        snap_m=(rescue or timing.search.snap).threshold_m or DEFAULT_SNAP_THRESHOLD_M,
        refused=refused,
        rescued=tuple(rescued),
    )


@dataclass(frozen=True)
class LongPairs:
    """The pairs a 240-minute search left unreachable, for a budget past it:
    measured by route within the budget (`within`) or over it (`over`, the
    longest `longest_s`), past `MAX_LONG_PAIRS` (`beyond`), with no route
    (`unrouted`), refused by the API (`refused`, why in `refused_why`), or not
    at all (`error`)."""

    unreached: int
    searched_minutes: int
    within: int = 0
    over: int = 0
    longest_s: int = 0
    beyond: int = 0
    unrouted: int = 0
    refused: int = 0
    refused_why: str = ""
    error: str | None = None


@dataclass(frozen=True)
class CrossMap:
    """Unreached pairs whose ends are on different TravelTime maps, and the
    maps they join."""

    pairs: int
    maps: tuple[str, ...]


@dataclass(frozen=True)
class MatrixRun:
    """A travel-time matrix as `travel_time_matrix` measures it.
    `unreached_at_ceiling` counts the pairs left at 240 minutes that a longer
    budget would measure by route, a refused point's left out; None when
    there are none."""

    measured: Measured
    long: LongPairs | None = None
    unreached_at_ceiling: int | None = None
    cross_map: CrossMap | None = None


def _unreached(
    measured: Measured, origins: Sequence[Point], destinations: Sequence[Point]
) -> list[tuple[Point, Point]]:
    """The pairs with no time, leaving out those of a refused search."""
    refused = set(measured.refused)
    return [
        (o, d)
        for o in origins
        for d in destinations
        if point_id(d) not in measured.times.get(point_id(o), {})
        and point_id(o if measured.side == "origin" else d) not in refused
    ]


async def _route_long_pairs(
    tt: TravelTimeClient,
    measured: Measured,
    unreached: list[tuple[Point, Point]],
    *,
    mode: Mode,
    timing: Timing,
    travel_time_s: int,
    searched_s: int,
    direction: Direction,
    keep_distance: bool,
) -> tuple[Measured, LongPairs]:
    """Measure by /routes the pairs a 240-minute search left unreachable, and
    fold those within the budget into the matrix."""
    long = LongPairs(unreached=len(unreached), searched_minutes=searched_s // 60)
    if mode not in ROUTE_MODES:
        return measured, replace(long, error=f"routes do not serve {mode}")
    picked = unreached[:MAX_LONG_PAIRS]
    long = replace(long, beyond=max(0, len(unreached) - MAX_LONG_PAIRS))
    # Who travels decides which end a route leaves from.
    outbound = direction == "demand-to-facility"
    ends = [(o, d) if outbound else (d, o) for o, d in picked]
    refused: dict[tuple[str, str], str] = {}
    try:
        found = await tt.route_times(
            pairs=[(_matrix_point(a), _matrix_point(b)) for a, b in ends],
            mode=mode,
            search=timing.search,
            refused=refused,
        )
    except TravelTimeRequestError as exc:
        return measured, replace(long, error=str(exc))
    times = {o: dict(row) for o, row in measured.times.items()}
    details = {o: dict(row) for o, row in measured.details.items()}
    within = over = longest = unrouted = 0
    for (o, d), (a, b) in zip(picked, ends, strict=True):
        got = found.get((point_id(a), point_id(b)))
        if got is None:
            unrouted += (point_id(a), point_id(b)) not in refused
            continue
        seconds, metres = got
        if seconds > travel_time_s:
            over, longest = over + 1, max(longest, seconds)
            continue
        within += 1
        times.setdefault(point_id(o), {})[point_id(d)] = seconds
        if keep_distance:
            details.setdefault(point_id(o), {})[point_id(d)] = PairDetail(distance_m=metres)
    return (
        replace(measured, times=times, details=details),
        replace(
            long,
            within=within,
            over=over,
            longest_s=longest,
            unrouted=unrouted,
            refused=len(refused),
            refused_why=next(iter(refused.values()), ""),
        ),
    )


async def _cross_map(tt: TravelTimeClient, unreached: list[tuple[Point, Point]]) -> CrossMap | None:
    """The unreached pairs that cross between TravelTime maps, from one
    lookup of their ends; None when none do or the lookup can't be made."""
    by_end = {("o", point_id(o)): o for o, _ in unreached} | {("d", point_id(d)): d for _, d in unreached}
    # Past a Custom list's worth of ends the lookup is skipped, not split.
    if not by_end or len(by_end) > MAX_POINTS["custom"]:
        return None
    ends = list(by_end)
    try:
        # Numbered, since an origin and a destination may share an id.
        found = await tt.map_names(
            [MatrixPoint(id=str(i), lat=by_end[k].lat, lng=by_end[k].lng) for i, k in enumerate(ends)]
        )
    except TravelTimeRequestError:
        return None
    map_of = {key: found.get(str(i)) for i, key in enumerate(ends)}
    crossing = [
        (a, b)
        for o, d in unreached
        if (a := map_of[("o", point_id(o))]) and (b := map_of[("d", point_id(d))]) and a != b
    ]
    if not crossing:
        return None
    return CrossMap(pairs=len(crossing), maps=tuple(sorted({m for pair in crossing for m in pair})))


async def travel_time_matrix(
    tt: TravelTimeClient,
    origins: Sequence[Point],
    destinations: Sequence[Point],
    *,
    mode: Mode,
    timing: Timing,
    max_minutes: int,
    direction: Direction = "demand-to-facility",
    properties: tuple[MatrixProperty, ...] = (),
) -> MatrixRun:
    """Every pair within `max_minutes`. Past what a matrix search reaches the
    search runs at its ceiling and the pairs beyond go to /routes; unreached
    pairs of a search that crosses no maps are checked for a map border."""
    travel_time_s = max_minutes * 60
    ceiling_s = MATRIX_MAX_TRAVEL_TIME_S[timing.tier]
    searched_s = min(travel_time_s, ceiling_s)
    measured = await measure(
        tt,
        origins,
        destinations,
        mode=mode,
        timing=timing,
        travel_time_s=searched_s,
        direction=direction,
        properties=properties,
    )
    pairs = len(origins) * len(destinations)
    if measured.reachable_pairs == pairs:
        return MatrixRun(measured)
    unreached = _unreached(measured, origins, destinations)
    if travel_time_s > searched_s and unreached:
        measured, long = await _route_long_pairs(
            tt,
            measured,
            unreached,
            mode=mode,
            timing=timing,
            travel_time_s=travel_time_s,
            searched_s=searched_s,
            direction=direction,
            keep_distance="distance" in properties,
        )
        return MatrixRun(measured, long=long)
    if mode in ROUTE_MODES and travel_time_s == max(MATRIX_MAX_TRAVEL_TIME_S.values()):
        return MatrixRun(measured, unreached_at_ceiling=len(unreached) or None)
    # A Custom drive crosses between maps, so its gaps are over the budget.
    if timing.tier == "custom" and mode == "driving":
        return MatrixRun(measured)
    return MatrixRun(measured, cross_map=await _cross_map(tt, unreached))
