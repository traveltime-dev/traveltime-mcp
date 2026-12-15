"""TravelTime API access via the official `traveltimepy` SDK.

The SDK owns auth and retrying 5xx and connection failures. Pacing to the
key's hits per minute is ours, and so is waiting out a 429, which the SDK is
told not to retry. This module is the only place that knows the SDK exists,
so its failures leave as `TravelTimeRequestError`.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable, Coroutine, Iterable
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, tzinfo
from typing import Any, Literal, ParamSpec, Protocol, TypeVar, get_args

import aiohttp
from pydantic import BaseModel
from tenacity import RetryError
from traveltimepy import AsyncClient
from traveltimepy.errors import TravelTimeApiError, TravelTimeError
from traveltimepy.requests.common import (
    ArrivalTimePeriod,
    CellProperty,
    Coordinates,
    FullRange,
    Location,
    Property,
    PublicTransportPart,
    Range,
    Snapping,
    SnappingPenalty,
)
from traveltimepy.requests.distance_map import (
    DistanceMapArrivalSearch,
    DistanceMapDepartureSearch,
    DistanceMapIntersection,
    DistanceMapUnion,
)
from traveltimepy.requests.h3 import H3ArrivalSearch, H3DepartureSearch
from traveltimepy.requests.h3_fast import H3FastArrivalSearches, H3FastSearch
from traveltimepy.requests.level_of_detail import Level, LevelOfDetail, SimpleLevelOfDetail
from traveltimepy.requests.routes import RoutesArrivalSearch, RoutesDepartureSearch
from traveltimepy.requests.time_filter import TimeFilterArrivalSearch, TimeFilterDepartureSearch
from traveltimepy.requests.time_filter_fast import (
    TimeFilterFastArrivalSearches,
    TimeFilterFastManyToOne,
    TimeFilterFastOneToMany,
)
from traveltimepy.requests.time_map import (
    TimeMapArrivalSearch,
    TimeMapDepartureSearch,
    TimeMapIntersection,
    TimeMapUnion,
)
from traveltimepy.requests.time_map_fast import (
    TimeMapFastArrivalSearches,
    TimeMapFastIntersection,
    TimeMapFastSearch,
    TimeMapFastUnion,
)
from traveltimepy.requests.transportation import (
    CyclingFerryFast,
    CyclingPublicTransport,
    Driving,
    DrivingFerryFast,
    DrivingPublicTransport,
    DrivingPublicTransportFast,
    DrivingTrain,
    ExcludeRoads,
    Ferry,
    IncludeRoads,
    MaxChanges,
    PublicTransport,
    PublicTransportFast,
    Walking,
    WalkingFerryFast,
)
from traveltimepy.responses.h3 import H3Result
from traveltimepy.responses.routes import RoutesResult
from traveltimepy.responses.time_filter import TimeFilterResponse
from traveltimepy.responses.time_filter_fast import TimeFilterFastResponse
from traveltimepy.responses.time_map import TimeMapResult

from traveltime_mcp.clients import PROBE_BUSY, AvoidRoad
from traveltime_mcp.clients.pacing import Pacer, call_usage, search_progress
from traveltime_mcp.config import REENTER_KEYS

_R = TypeVar("_R")
_P = ParamSpec("_P")

# The Core transport for each mode Core serves. The +ferry variants
# behave like the plain mode and also cross water by ferry. Custom drives
# go as plain driving instead (`Driving`).
FastTransport = (
    DrivingFerryFast | WalkingFerryFast | CyclingFerryFast | PublicTransportFast | DrivingPublicTransportFast
)
_TRANSPORT: dict[str, type[FastTransport]] = {
    "driving": DrivingFerryFast,
    "walking": WalkingFerryFast,
    "cycling": CyclingFerryFast,
    "public_transport": PublicTransportFast,
    "driving+public_transport": DrivingPublicTransportFast,
}
CustomTransport = (
    Driving
    | Ferry
    | Walking
    | PublicTransport
    | DrivingTrain
    | CyclingPublicTransport
    | DrivingPublicTransport
)
_H3Search = H3FastSearch | H3DepartureSearch | H3ArrivalSearch
_RouteSearch = RoutesDepartureSearch | RoutesArrivalSearch
_ShapeSearch = (
    TimeMapFastSearch
    | TimeMapDepartureSearch
    | TimeMapArrivalSearch
    | DistanceMapDepartureSearch
    | DistanceMapArrivalSearch
)
_MatrixSearch = (
    TimeFilterFastOneToMany | TimeFilterFastManyToOne | TimeFilterDepartureSearch | TimeFilterArrivalSearch
)
# Modes only the Custom endpoints (and /routes) serve: public transport on one
# kind of vehicle, and a drive or ride to a station then on by train or any
# public transport. The search primitives take them; with no clock time they
# bring one, as the other Custom-only settings do. `coach` is left out:
# it finds nothing `bus` does not.
CustomMode = Literal["bus", "train", "driving+train", "cycling+public_transport"]
CUSTOM_ONLY_MODES = get_args(CustomMode)
Mode = Literal[
    "driving",
    "walking",
    "cycling",
    "public_transport",
    "driving+public_transport",
    "bus",
    "train",
    "driving+train",
    "cycling+public_transport",
]
MODES = get_args(Mode)
Traffic = Literal["peak", "off_peak"]
# Custom's driving traffic, under the API's names: typical conditions for the
# hour asked about (`balanced`, its default), or lighter or heavier ones.
TrafficModel = Literal["optimistic", "balanced", "pessimistic"]
# Roads a Custom drive leaves out unless asked: unpaved tracks, and private or
# permit-only roads. Core's driving model takes neither.
RoadType = Literal["track", "restricted"]
# What a matrix pair can carry beside its travel time. Distance is reported on
# both tiers for journeys on roads; public transport carries 0. Fares (UK
# public transport) and route are Custom properties.
MatrixProperty = Literal["distance", "fares", "route"]


# The two endpoint tiers, under the playground's names; the API docs call them
# the Fast and the Regular endpoints. Core is the /fast family: its one time
# basis is a typical weekday morning (peak or off-peak traffic for driving),
# and a search can carry 100,000 points. Custom is the regular family: it
# honours a real departure or arrival time, widens a scheduled-transport
# departure into a window, and carries 2,000 points a search.
Tier = Literal["core", "custom"]
CORE: Tier = "core"
CUSTOM: Tier = "custom"

# Modes Custom serves only in REGIONAL_CUSTOM_AREA.
REGIONAL_CUSTOM_MODES = ("driving+public_transport",)
REGIONAL_CUSTOM_AREA = "GB and the US"
# /routes returns turn-by-turn legs, which the combined mode does not carry.
RouteMode = Literal["driving", "walking", "cycling", "public_transport", CustomMode]
ROUTE_MODES = get_args(RouteMode)

# A search window (departures after, or arrivals before, the time) only
# changes scheduled transport, the combined mode included; on the other
# modes it has no effect.
# Core has a typical window baked in, so on Custom these get one by default.
SCHEDULED_MODES = ("public_transport", "driving+public_transport", *CUSTOM_ONLY_MODES)
DEFAULT_RANGE_S = 30 * 60
# The most journeys /routes returns from one window.
ROUTE_JOURNEYS = 5
MAX_RANGE_S = 4 * 3600

# /routes answers at most two destinations a departure search (two origins an
# arrival search); a third is a 422.
ROUTE_TARGETS_PER_SEARCH = 2

# Travel directions the location-allocation matrix supports.
Direction = Literal["demand-to-facility", "facility-to-demand"]
MATRIX_DIRECTIONS = get_args(Direction)
# Every endpoint, Core and Custom, allows up to 10 searches per request. The
# docs give a Custom /time-filter search 2,000 ids on its many side (Core
# 100,000); the matrix tool's per-list cap matches that. The API does not
# refuse a longer list, so the cap is the tool's and there is no guard here.
SEARCHES_PER_REQUEST = 10

# Travel-time ceilings — the API's own restriction matrices. Core stops at 3h:
# /time-filter/fast flat, /h3/fast flat through resolution 9 and tighter past
# it. Custom /time-filter stops at 4h; Custom /h3 starts at 10h and tightens
# from resolution 8. Asking beyond these is a 422, so they are checked first.
MAX_FAST_TRAVEL_TIME_S = 10800
ROUTES_MAX_TRAVEL_TIME_S = 12 * 3600
MATRIX_MAX_TRAVEL_TIME_S: dict[Tier, int] = {CORE: 10800, CUSTOM: 14400}
_H3_MAX_TRAVEL_TIME_S: dict[Tier, tuple[int, dict[int, int]]] = {
    CORE: (10800, {10: 5400, 11: 2700, 12: 1800}),
    CUSTOM: (36000, {8: 28800, 9: 14400, 10: 5400, 11: 2700, 12: 1800}),
}


# Polygon isochrones stop where the matrix does: /time-map/fast at 3h,
# /time-map at 4h.
SHAPE_MAX_TRAVEL_TIME_S = MATRIX_MAX_TRAVEL_TIME_S
# /time-map and /distance-map take their unions and intersections inside the
# request that holds the searches, so a combined shape covers at most one
# request's searches.
SHAPE_COMBINE_MAX_ORIGINS = SEARCHES_PER_REQUEST
# How a polygon search's origins come back: a shape each, or the API's union
# or intersection of them.
Combine = Literal["each", "union", "intersection"]
# The API's polygon detail levels, coarsest first.
DetailLevel = Literal["lowest", "low", "medium", "high", "highest"]


def h3_max_travel_time_s(resolution: int, tier: Tier = CORE) -> int:
    """The H3 travel-time ceiling at `resolution` on `tier`."""
    base, tightened = _H3_MAX_TRAVEL_TIME_S[tier]
    return tightened.get(resolution, base)


def finest_servable_resolution(travel_time_s: int, *, tier: Tier, finest: int, coarsest: int) -> int | None:
    """The finest grid in `coarsest..finest` whose ceiling on `tier` covers the
    budget, or None when none does (Core past 3h, say — then the budget is
    what to refuse, not the grid)."""
    for resolution in range(finest, coarsest - 1, -1):
        if travel_time_s <= h3_max_travel_time_s(resolution, tier):
            return resolution
    return None


def matrix_searches(
    n_origins: int,
    n_destinations: int,
    *,
    direction: str = "demand-to-facility",
    anchor: str | None = None,
) -> tuple[str, int]:
    """Which side `time_filter` searches from, and the hits that uses.

    A matrix search is one point against every point on the other side, and
    each search is one hit. On Core (no `anchor`) the smaller side is searched
    and the larger rides along: 3 origins over 200 destinations is 3 hits, not
    200; ties go to destinations. A Custom search is anchored at a clock time
    instead: a `"departure"` time searches one-to-many from where the
    traveller starts, an `"arrival"` time many-to-one at where they end, and
    `direction` says which side that is. Returns
    ``("origin" | "destination", hits)``.
    """
    if anchor is None:
        if n_destinations <= n_origins:
            return "destination", n_destinations
        return "origin", n_origins
    starts_at_origin = direction == "demand-to-facility"
    searches_start = anchor == "departure"
    if starts_at_origin == searches_start:
        return "origin", n_origins
    return "destination", n_destinations


# Waits before each retry of a 429. A throttled key recovers at the next minute,
# so together they pass one.
_RATE_LIMIT_WAITS_S = (5, 20, 40)

# Geocoding uses no hits, so it has a client of its own at this rate rather
# than queue behind analysis on the key's hits per minute.
GEOCODER_RPM = 500

# Below this, a run's wait on the key's allowance is not worth announcing.
_ESTIMATE_FLOOR_S = 20


class TravelTimeRequestError(RuntimeError):
    """A TravelTime request failed; the message is shown to the end user."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        search_ids: tuple[str, ...] = (),
        unserved: bool = False,
    ):
        super().__init__(message)
        self.status_code = status_code
        # The API doesn't serve searches where a point is (off its maps, or a
        # Core search not offered there), rather than finding no road near it.
        self.unserved = unserved
        # Which searches the API blamed, when it blamed particular ones. A
        # batch can then drop them and keep the rest.
        self.search_ids = search_ids


class CoreNotServed(TravelTimeRequestError):
    """A Core search of `mode` TravelTime doesn't offer where its points are; a
    Custom one may be."""

    def __init__(self, message: str, *, mode: str, **kwargs: Any):
        super().__init__(message, **kwargs)
        self.mode = mode


@dataclass(frozen=True)
class Snap:
    """How far the API may look for a road from an origin, and whether the walk
    to it counts against the travel budget.

    The two interact, and the interaction is easy to get backwards. Only
    `threshold_m` widens the search — `penalty=False` alone leaves an origin
    off the network failing exactly as before, because the penalty decides how
    the walk to the road is charged, not whether a road is found. But widening
    the threshold alone spends most of the budget on that walk, so a wide
    threshold with the penalty on reaches far less than the same threshold with
    it off. Turning the penalty off makes the journey start at the road
    instead, so the times are optimistic by however far the origin really is
    from it.

    The defaults are the API's own, so an untouched call is unchanged.
    """

    threshold_m: int | None = None
    penalty: bool = True

    def model(self) -> Snapping | None:
        """The SDK's `Snapping`, or None when nothing was asked for — the API
        applies its own defaults and the request stays as it was."""
        if self.threshold_m is None and self.penalty:
            return None
        return Snapping(
            threshold=self.threshold_m,
            penalty=SnappingPenalty.ENABLED if self.penalty else SnappingPenalty.DISABLED,
        )


# The API's default `Snap.threshold_m`, which a reader is told is in force
# when nothing overrides it.
DEFAULT_SNAP_THRESHOLD_M = 1000

# How far a matrix looks for a road from a point the API refused at its own
# snap, with the walk to it not counted, before dropping the point. 3 km takes
# in a farm, a field or a pin dropped off the road without passing off a point
# at sea as living on the coast.
RESCUE_SNAP = Snap(threshold_m=3000, penalty=False)
WIDER_SNAP = "pass `snap_threshold_m` to look farther for a road"


@dataclass(frozen=True)
class Journey:
    """The journey settings only the Custom endpoints (and /routes) take.

    Core's transportation models carry none of them: its public transport has
    fixed walking and change limits, and its driving traffic is the
    peak/off-peak pair. Each is None to leave the API's own default in force —
    15 min of walking to the first stop and from the last, any number of
    changes, and typical traffic for the hour asked about.
    """

    # Walking to the first stop and from the last, each; walks between
    # services are the API's 10 min regardless.
    walking_time_s: int | None = None
    max_changes: int | None = None
    traffic_model: TrafficModel | None = None
    # Driving only; empty keeps the API's default of neither.
    include_roads: tuple[RoadType, ...] = ()
    # Driving only; empty keeps toll roads in, the API's default.
    avoid_roads: tuple[AvoidRoad, ...] = ()

    def transport(self, mode: Mode) -> CustomTransport:
        """The Custom transportation model for `mode`, carrying whichever of
        these settings the mode uses. The SDK's Ferry model has no
        walking+ferry type, so walking is sent without ferries."""
        if mode == "driving":
            # Plain driving, not driving+ferry: it is the mode that crosses
            # between countries' road networks, so Custom drives take no ferries.
            return Driving(
                traffic_model=self.traffic_model,
                include_roads=[IncludeRoads(r) for r in self.include_roads] or None,
                exclude_roads=[ExcludeRoads(r) for r in self.avoid_roads] or None,
            )
        if mode == "cycling":
            return Ferry(type="cycling+ferry")
        if mode == "walking":
            return Walking()
        settings = {
            "walking_time": self.walking_time_s,
            "max_changes": (
                MaxChanges(enabled=True, limit=self.max_changes) if self.max_changes is not None else None
            ),
        }
        if mode in ("public_transport", "bus", "train"):
            return PublicTransport(type=mode, **_present(settings, PublicTransport))
        if mode == "driving+train":
            return DrivingTrain(traffic_model=self.traffic_model, **_present(settings, DrivingTrain))
        if mode == "cycling+public_transport":
            return CyclingPublicTransport(**_present(settings, CyclingPublicTransport))
        return DrivingPublicTransport(**_present(settings, DrivingPublicTransport))


@dataclass(frozen=True)
class Search:
    """When a search runs and how it is shaped. No clock time is Core, whose
    one time basis is a typical weekday morning (`traffic` for driving); a
    departure or arrival time is Custom, which takes the `range_width_s`
    window for scheduled modes and the `journey` settings."""

    departure_time: datetime | None = None
    arrival_time: datetime | None = None
    range_width_s: int | None = None
    traffic: Traffic | None = None
    journey: Journey = Journey()
    snap: Snap = Snap()

    @property
    def tier(self) -> Tier:
        return CORE if self.departure_time is None and self.arrival_time is None else CUSTOM


def _present(settings: dict[str, Any], model: type[BaseModel]) -> dict[str, Any]:
    """The settings that were asked for and that `model` carries."""
    return {k: v for k, v in settings.items() if v is not None and k in model.model_fields}


@dataclass(frozen=True)
class Shape:
    """One polygon of a time or distance map, as (lat, lng) rings: the outer
    edge and the unreachable holes inside it."""

    shell: list[tuple[float, float]]
    holes: list[list[tuple[float, float]]] = field(default_factory=list)


@dataclass(frozen=True)
class RejectedOrigin:
    """An origin the API refused to search from, named by where it is rather
    than by its position in the batch."""

    lat: float
    lng: float
    # True where TravelTime doesn't serve searches (API error code 16: off its
    # maps, or across maps it doesn't join), which no wider snap reaches; False
    # where no road of the mode is near. Every refusal flag means this.
    unserved: bool


def _rejected_search_ids(exc: Exception) -> tuple[str, ...]:
    """The search ids a failure names. Empty when it blames no particular
    search, in which case the whole request is unsalvageable."""
    if not isinstance(exc, TravelTimeApiError):
        return ()
    for key, messages in exc.additional_info.items():
        if key.rsplit(".", 1)[-1] == "search_id":
            return tuple(messages)
    return ()


RATE_LIMITED = (
    "Still over your key's per-minute rate after retrying. The allowance "
    "resets each minute: wait a minute and try again, and check that "
    "TRAVELTIME_HPM matches your key's limit."
)


def _not_served(exc: BaseException | None) -> bool:
    # The API's code for a search it doesn't serve where a point is.
    return str(getattr(exc, "error_code", "")) == "16"


def _explain(exc: Exception, status: int | None) -> str:
    if status in (401, 403):
        return (
            f"TravelTime did not accept these credentials (HTTP {status}). Check "
            "TRAVELTIME_APP_ID and TRAVELTIME_API_KEY (README → Configuration). " + REENTER_KEYS
        )
    if status == 429:
        return RATE_LIMITED
    if isinstance(exc, TravelTimeApiError):
        blames_a_search = bool(_rejected_search_ids(exc))
        fields = [
            f"{key.rsplit('.', 1)[-1]}: {'; '.join(messages)}"
            for key, messages in exc.additional_info.items()
            # The SDK folds in the description and docs link, each keyed by itself;
            # a search id is only a position in the batch, so it tells a reader nothing.
            if key and messages != [key] and key.rsplit(".", 1)[-1] != "search_id"
        ]
        description = getattr(exc, "description", None)
        # The description ends in its own full stop, which is dropped before
        # the parts are joined.
        parts = [part.rstrip(".") for part in [description, *fields] if part]
        reason = "; ".join(parts) or exc.error_code
        message = f"TravelTime could not serve this request (HTTP {status}): {reason}."
        if _not_served(exc):
            message += (
                " A point is outside TravelTime's maps, or the ends are on maps it doesn't "
                "route between; snapping won't change that."
            )
        elif status == 422 and blames_a_search:
            message += (
                f" A point may be off the road network for this mode: try another mode, or {WIDER_SNAP}."
            )
        return message
    return f"TravelTime request failed: {str(exc) or type(exc).__name__}"


def _fast_transport(mode: str, traffic: Traffic | None) -> FastTransport:
    """The /fast transportation for `mode`; only driving takes a traffic model."""
    if mode == "driving":
        return _TRANSPORT[mode](traffic_model=traffic)
    return _TRANSPORT[mode]()


def _tier(search: Search, mode: Mode) -> Tier:
    """`search.tier`, refusing what no tier serves; timing resolution words
    these for a user first, so they guard direct callers."""
    if search.tier == CORE:
        if mode in CUSTOM_ONLY_MODES:
            raise ValueError(f"{mode} is served on Custom only; give a clock time.")
        return CORE
    if search.departure_time is not None and search.arrival_time is not None:
        raise ValueError("Pass departure_time or arrival_time, not both.")
    if search.traffic is not None:
        raise ValueError("traffic is a Core setting; a clock time models its own traffic.")
    return CUSTOM


def _window(
    mode: str, range_width_s: int | None, *, full: bool = False, journeys: int = 1
) -> Range | FullRange | None:
    """A search window, for scheduled modes only. /time-filter and /routes
    take the fuller model, which also caps how many of the shortest journeys
    come back: one is all a matrix cell can hold."""
    if not (range_width_s and mode in SCHEDULED_MODES):
        return None
    if full:
        return FullRange(enabled=True, width=range_width_s, max_results=journeys)
    return Range(enabled=True, width=range_width_s)


# A bracketed part of a name, which may hold one more, as in
# "(of London Underground (TfL))".
_BRACKETED = r"\((?:[^()]|\([^()]*\))*\)"
# The "(of <operator>)" a line's name ends with.
_OPERATOR = re.compile(rf" (?=\(of ){_BRACKETED}$")


def _collapse_repeats(text: str) -> str:
    """Collapse a parenthetical repeated back to back in a name, as in
    "… (of X) (of X)", to one copy."""
    return re.sub(rf"(\s*{_BRACKETED})\1+", r"\1", text)


def _next_clock(after: datetime, clock: time) -> datetime:
    """The first moment the clock of `after`'s zone reads `clock` (to the
    minute) not before `after`'s minute: a journey's legs give clock times
    without a date. Compared as instants, so a repeated hour as the clocks go
    back is not read as the next day."""
    floor = after.replace(second=0, microsecond=0).timestamp()
    day = after.date()
    while True:
        for fold in (0, 1):
            at = datetime.combine(day, clock, after.tzinfo).replace(fold=fold)
            if at.timestamp() >= floor:
                return at
        day += timedelta(days=1)


def line_name(raw: str, *, operator: str = "") -> str:
    """A "<short> / <long> (of <operator>)" line name as a reader would say it:
    "1 / 1 (of RATP)" is "1 (of RATP)", "/ Orange Line" is "Orange Line", and
    the "(of <operator>)" goes where `operator` already says it."""
    name = " ".join(_collapse_repeats(raw).split()).removeprefix("/ ")
    owner = match.group() if (match := _OPERATOR.search(name)) else ""
    short, sep, long = name.removesuffix(owner).partition(" / ")
    if sep and short.casefold() == long.casefold():
        name = short + owner
    return name.removesuffix(f" (of {operator})")


async def _together(requests: Iterable[Coroutine[Any, Any, _R]]) -> list[_R]:
    """Run `requests` at once, in order; when one fails the rest are
    cancelled, so a call that has already failed spends no more hits."""
    tasks = [asyncio.ensure_future(r) for r in requests]
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


def _travel_time_s(location: Any) -> int:
    """Seconds off a matrix result location, either tier.

    Core gives one `properties` object per location; Custom gives a list, one
    per departure a range considered — already reduced to the best journey, so
    the first is the answer either way.
    """
    props = location.properties
    return int(props[0].travel_time if isinstance(props, list) else props.travel_time)


# One matrix pair's extras, as `time_filter` fills `details`: `distance_m`,
# `fares` ({ticket type: price}), `currency`, and `route`, the journey's parts
# as `{mode, type, travel_time_s, distance_m, line?, road?}` without geometry.
PairDetail = dict[str, Any]


def matrix_properties(
    asked: tuple[str, ...] | list[str], *, tier: str, mode: str
) -> tuple[MatrixProperty, ...]:
    """The asked-for properties a matrix search on `tier` and `mode` can be
    served, in a fixed order; the rest are not sent."""
    scheduled = mode in SCHEDULED_MODES
    served = {
        "distance": not scheduled,
        "fares": scheduled and tier == CUSTOM,
        "route": tier == CUSTOM,
    }
    return tuple(p for p in get_args(MatrixProperty) if p in asked and served[p])


def _pair_detail(location: Any, wanted: tuple[str, ...]) -> PairDetail:
    props = location.properties
    prop = props[0] if isinstance(props, list) else props
    detail: PairDetail = {}
    if "distance" in wanted and getattr(prop, "distance", None) is not None:
        detail["distance_m"] = int(prop.distance)
    fares = getattr(prop, "fares", None) if "fares" in wanted else None
    if fares is not None:
        # A ticket type is totalled over the legs that sell it, so one some leg
        # doesn't sell is no whole-journey fare. Totals are float sums: rounded.
        sold = [{t.type for t in leg.tickets} for leg in fares.breakdown]
        if whole := [t for t in fares.tickets_total if all(t.type in s for s in sold)]:
            detail["fares"] = {t.type: round(t.price, 2) for t in whole}
            detail["currency"] = whole[0].currency
    route = getattr(prop, "route", None) if "route" in wanted else None
    if route is not None:
        detail["route"] = [
            {
                "mode": part.mode,
                "type": part.type,
                "travel_time_s": int(part.travel_time),
                "distance_m": int(part.distance),
                **({"line": line_name(part.line)} if getattr(part, "line", None) else {}),
                **({"road": part.road} if getattr(part, "road", None) else {}),
            }
            for part in route.parts
        ]
    return detail


@dataclass
class GeocodeMatch:
    name: str
    lat: float
    lng: float
    # The geocoder's own 0–1 score, when the match has one. It ranks the
    # matches of one query rather than measuring correctness, so it orders
    # results and is never shown.
    confidence: float | None = None
    # The country the match resolved to, as the geocoder names it ("Netherlands").
    # Its code property is alpha-3, and every other layer here keys off ISO-2.
    country: str | None = None
    # The postcode the match sits in, as the geocoder writes it ("M15 4GG").
    postcode: str | None = None
    # What the match is, as the geocoder classes it: category "boundary" /
    # kind "administrative" for Oxford, "place" / "town" for Stretford, "shop" /
    # "mall" for the Trafford Centre.
    category: str | None = None
    kind: str | None = None


@dataclass
class MatrixPoint:
    id: str
    lat: float
    lng: float


@dataclass
class RouteLeg:
    """One part of a door-to-door route (a walk, a drive, a train hop…)."""

    mode: str
    type: str  # basic | road | start_end | public_transport
    directions: str
    travel_time_s: int
    distance_m: int
    line: str | None = None  # public-transport parts only
    departure_station: str | None = None
    arrival_station: str | None = None
    coords: list[list[float]] = field(default_factory=list)  # [[lat, lng], …]
    road: str | None = None  # road parts only
    departs_at: datetime | None = None  # public-transport parts only
    arrives_at: datetime | None = None


@dataclass
class RouteResult:
    travel_time_s: int
    distance_m: int
    departure_time: str
    arrival_time: str
    legs: list[RouteLeg] = field(default_factory=list)


class _Searched(Protocol):
    @property
    def id(self) -> str: ...


_S = TypeVar("_S", bound=_Searched)


async def _dropping_refused(
    send: Callable[[list[_S]], Awaitable[_R]],
    part: list[_S],
    refused: Callable[[_S, TravelTimeRequestError], None] | None,
) -> _R | None:
    """`send(part)`, surviving searches the API refuses to start.

    A point with no road of the right kind near it is a 422 for the whole
    request, taking every good search in it along. With somewhere to report
    them (`refused`, given each search and the reason), the blamed searches
    are dropped and the rest sent again; each error names one, so this
    repeats until the remainder is servable. None once every search is gone.
    """
    while True:
        try:
            return await send(part)
        except TravelTimeRequestError as exc:
            blamed = set(exc.search_ids) & {s.id for s in part}
            # The API answers a point off its maps as it does one where Core isn't
            # offered and Custom is: the whole call is the one to answer on Custom.
            if refused is None or exc.status_code != 422 or not blamed or isinstance(exc, CoreNotServed):
                raise
            for s in part:
                if s.id in blamed:
                    refused(s, exc)
            part = [s for s in part if s.id not in blamed]
            if not part:
                return None


def _rejecting(
    rejected: list[RejectedOrigin] | None, origins: list[tuple[float, float]]
) -> Callable[[_Searched, TravelTimeRequestError], None] | None:
    """Where `_dropping_refused` reports a search refused from an origin: in
    `rejected`, by where the origin is (a search's id is its place in `origins`)."""
    if rejected is None:
        return None
    return lambda s, exc: rejected.append(RejectedOrigin(*origins[int(s.id)], exc.unserved))


class TravelTimeClient:
    def __init__(self, app_id: str, api_key: str, *, hpm: int):
        # The key's limit is in hits, one per search, so requests are paced here
        # by the searches each carries. Every request carries at least one, so
        # the SDK's own per-request limiter at the same figure never binds first.
        self._hpm = hpm
        self._pacer = Pacer(hpm / 60, hpm)
        self._client = AsyncClient(app_id=app_id, api_key=api_key, max_rpm=hpm, rate_limit_retry_attempts=0)
        self._geocoder = AsyncClient(
            app_id=app_id, api_key=api_key, max_rpm=GEOCODER_RPM, rate_limit_retry_attempts=0
        )
        # The SDK's retries on a failed connection outlast the probe's timeout.
        self._prober = AsyncClient(
            app_id=app_id, api_key=api_key, retry_attempts=0, rate_limit_retry_attempts=0
        )
        self.hits = 0

    async def close(self) -> None:
        await self._client.close()  # type: ignore[no-untyped-call]
        await self._geocoder.close()  # type: ignore[no-untyped-call]
        await self._prober.close()  # type: ignore[no-untyped-call]

    async def _pace(self, hits: int) -> None:
        if (progress := search_progress.get()) is not None:
            progress.paced += hits
        waits = call_usage.get()
        await self._pacer.wait(hits, *((waits.traveltime,) if waits else ()))

    def pace_wait_s(self, searches: int) -> float:
        """Seconds a burst of `searches` would queue on the key's allowance,
        counting what earlier requests already reserved and the call's own
        batches announced ahead of it (not API time, nor other calls queued
        at the same moment)."""
        progress = search_progress.get()
        return self._pacer.wait_s((progress.ahead if progress is not None else 0) + searches)

    def estimate_text(self, searches: int) -> str:
        """The search count and, if the allowance will make them wait, how long."""
        text = f"Sending {searches:,} TravelTime search{'es' if searches != 1 else ''}"
        wait_s = self.pace_wait_s(searches)
        if wait_s < _ESTIMATE_FLOOR_S:
            return text
        span = f"{wait_s / 60:.0f} minutes" if wait_s >= 90 else f"{wait_s:.0f} seconds"
        return f"{text}; this key allows {self._hpm:,} a minute, so expect about {span} of waiting"

    async def plan_searches(self, searches: int) -> None:
        """Say up front how many searches the call under way will send, for a
        run spread over several requests or calls (each batch otherwise adds
        its own as it starts), and how long they will take."""
        progress = search_progress.get()
        if progress is None or searches <= 0:
            return
        text = self.estimate_text(searches)
        progress.plan(searches)
        await progress.tell(text)

    async def _add_to_total(self, searches: int) -> None:
        progress = search_progress.get()
        if progress is None or not searches:
            return
        text = self.estimate_text(searches)
        if progress.add(searches):
            await progress.tell(text)

    async def _count_done(self, searches: int) -> None:
        self.hits += searches
        if (usage := call_usage.get()) is not None:
            usage.hits += searches
        if (progress := search_progress.get()) is not None:
            await progress.finish(searches)

    async def _call(self, request: Callable[_P, Awaitable[_R]], /, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        for wait in (*_RATE_LIMIT_WAITS_S, None):
            try:
                return await request(*args, **kwargs)
            except (TravelTimeError, aiohttp.ClientError, TimeoutError, json.JSONDecodeError) as exc:
                status = getattr(exc, "status_code", None)
                if status != 429 or wait is None:
                    raise TravelTimeRequestError(
                        _explain(exc, status),
                        status_code=status,
                        search_ids=_rejected_search_ids(exc),
                        unserved=_not_served(exc),
                    ) from exc
            except RetryError as exc:
                # What the SDK raises once its own 5xx retries run out.
                raise TravelTimeRequestError(
                    f"TravelTime's servers kept failing after retrying ({exc.last_attempt.exception()}). "
                    "Try again in a few minutes."
                ) from exc
            await asyncio.sleep(wait)
        raise AssertionError("unreachable: the last attempt returns or raises")

    async def _core(
        self, mode: Mode, request: Callable[_P, Awaitable[_R]], /, *args: _P.args, **kwargs: _P.kwargs
    ) -> _R:
        """`_call` for a Core request: one TravelTime doesn't serve is `CoreNotServed`."""
        try:
            return await self._call(request, *args, **kwargs)
        except TravelTimeRequestError as exc:
            if not _not_served(exc.__cause__):
                raise
            raise CoreNotServed(
                f"{exc} TravelTime may also have no typical-day {mode} search there.",
                mode=mode,
                status_code=exc.status_code,
                search_ids=exc.search_ids,
                unserved=True,
            ) from exc.__cause__

    async def probe(self) -> str:
        """`reachable`, `busy` (answering, but at the key's allowance), `auth
        rejected` or `unreachable`. Map info is the cheapest read behind the
        same auth as the searches. Not retried: any answer already says
        whether the API is up."""
        try:
            async with asyncio.timeout(5):
                await self._prober.map_info()
        # A reply the SDK can't parse (ValueError) is a failure too, never a crash.
        except (TravelTimeError, aiohttp.ClientError, TimeoutError, ValueError, RetryError) as exc:
            status = getattr(exc, "status_code", None)
            if status in (401, 403):
                return "auth rejected"
            if status == 429:
                return PROBE_BUSY
            return f"unreachable (HTTP {status})" if status else "unreachable"
        return "reachable"

    async def geocode(self, query: str, *, country: str | None = None, limit: int = 6) -> list[GeocodeMatch]:
        """Geocoding search → matches best-first by the API's own score, which
        ranks one query's results; matches without a score keep their place
        after the scored ones."""
        fc = await self._call(
            self._geocoder.geocoding,
            query,
            limit=limit,
            within_countries=[country] if country else None,
        )
        matches: list[GeocodeMatch] = []
        for feature in fc.features:
            lng, lat = feature.geometry.coordinates[0], feature.geometry.coordinates[1]
            props = feature.properties or {}
            name = props.get("label") or props.get("name") or query
            score = props.get("score")
            matches.append(
                GeocodeMatch(
                    name=name,
                    lat=float(lat),
                    lng=float(lng),
                    confidence=float(score) if score is not None else None,
                    country=props.get("country"),
                    postcode=props.get("postcode"),
                    category=props.get("category"),
                    kind=props.get("type"),
                )
            )
        matches.sort(key=lambda m: (m.confidence is None, -(m.confidence or 0.0)))
        return matches

    async def map_names(self, points: list[MatrixPoint]) -> dict[str, str]:
        """Each point's TravelTime map (`gb`, `de`, `ch_li`…), by id; a point
        no map serves is left out."""
        found = await self._call(
            self._client.supported_locations,
            [Location(id=p.id, coords=Coordinates(lat=p.lat, lng=p.lng)) for p in points],
        )
        return {loc.id: loc.map_name for loc in found.locations}

    async def reverse_geocode(self, lat: float, lng: float) -> dict[str, str]:
        """Reverse geocoding → the best match's address components (`street`,
        `neighbourhood`, `city`, `country`…), empty when the point has no
        address.

        A point off the road network (open water, deep desert) is answered with
        a 400: a real "nothing here" rather than a failure worth retrying. Only
        that status — 401 and 429 are also 4xx, and a caller that caches an
        empty answer must never be handed one because of a rate-limit burst.
        """
        try:
            fc = await self._call(self._geocoder.reverse_geocoding, lat=lat, lng=lng)
        except TravelTimeRequestError as exc:
            if exc.status_code == 400:
                return {}
            raise
        for feature in fc.features or []:
            props = feature.properties or {}
            return {k: v for k, v in props.items() if isinstance(v, str)}
        return {}

    async def h3_cells_union(
        self,
        *,
        origins: list[tuple[float, float]],
        mode: Mode,
        travel_time_s: int,
        resolution: int,
        search: Search = Search(),
        rejected: list[RejectedOrigin] | None = None,
    ) -> dict[str, int]:
        """H3 cells from every ``(lat, lng)`` origin → ``{h3_id: seconds from
        the fastest origin}``.

        Pass a list as `rejected` to survive an origin the API refuses to search
        from — one with no road of the requested kind near it, or where
        TravelTime doesn't serve searches (`RejectedOrigin`). Those origins
        are appended to it and the rest of the batch is answered; with no
        list, any such origin fails the whole call as before. It is opt-in
        because dropping an origin silently changes what the answer covers, so
        each caller decides whether it can say so.

        Without a `departure_time` or `arrival_time` this is Core (`/h3/fast`),
        whose time basis is a typical weekday morning with `traffic` for
        driving. With one it is Custom (`/h3`), which honours the timestamp
        and, for scheduled modes, a `range_width_s` window around it, and
        takes the `journey` settings; Core ignores them.

        The union is folded here from `h3_cells_each`: an API union drops the
        per-cell seconds.
        """
        cells: dict[str, int] = {}
        for found in await self.h3_cells_each(
            origins=origins,
            mode=mode,
            travel_time_s=travel_time_s,
            resolution=resolution,
            search=search,
            rejected=rejected,
        ):
            for h, seconds in (found or {}).items():
                if seconds < cells.get(h, seconds + 1):
                    cells[h] = seconds
        return cells

    async def h3_cells_each(
        self,
        *,
        origins: list[tuple[float, float]],
        mode: Mode,
        travel_time_s: int,
        resolution: int,
        search: Search = Search(),
        rejected: list[RejectedOrigin] | None = None,
    ) -> list[dict[str, int] | None]:
        """Each ``(lat, lng)`` origin's own H3 catchment, in order → one
        ``{h3_id: seconds}`` per origin, or None for an origin `rejected` took.

        Takes the same arguments as `h3_cells_union`, which folds this.
        Searches are split ten to a request here rather than by the SDK, so a
        throttled request is retried alone.
        """
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}")
        tier = _tier(search, mode)
        ceiling = h3_max_travel_time_s(resolution, tier)
        if travel_time_s > ceiling:
            raise ValueError(
                f"{tier.capitalize()} H3 allows at most {ceiling // 60} min at resolution "
                f"{resolution}; got {travel_time_s // 60} min."
            )

        snapping = search.snap.model()
        searches: list[_H3Search]
        if tier == CORE:
            searches = [
                H3FastSearch(
                    id=str(i),
                    coords=Coordinates(lat=lat, lng=lng),
                    transportation=_fast_transport(mode, search.traffic),
                    travel_time=travel_time_s,
                    arrival_time_period=ArrivalTimePeriod.WEEKDAY_MORNING,
                    snapping=snapping,
                )
                for i, (lat, lng) in enumerate(origins)
            ]
        else:
            window = _window(mode, search.range_width_s)
            searches = [
                H3DepartureSearch(
                    id=str(i),
                    coords=Coordinates(lat=lat, lng=lng),
                    departure_time=search.departure_time,
                    travel_time=travel_time_s,
                    transportation=search.journey.transport(mode),
                    range=window,
                    snapping=snapping,
                )
                if search.departure_time is not None
                else H3ArrivalSearch(
                    id=str(i),
                    coords=Coordinates(lat=lat, lng=lng),
                    arrival_time=search.arrival_time,
                    travel_time=travel_time_s,
                    transportation=search.journey.transport(mode),
                    range=window,
                    snapping=snapping,
                )
                for i, (lat, lng) in enumerate(origins)
            ]

        async def send(part: list[_H3Search]) -> list[H3Result]:
            await self._pace(len(part))
            if tier == CORE:
                response = await self._core(
                    mode,
                    self._client.h3_fast,
                    arrival_searches=H3FastArrivalSearches(one_to_many=part, many_to_one=[]),
                    properties=[CellProperty.MEAN],
                    resolution=resolution,
                    unions=[],
                    intersections=[],
                )
            else:
                response = await self._call(
                    self._client.h3,
                    departure_searches=[s for s in part if isinstance(s, H3DepartureSearch)],
                    arrival_searches=[s for s in part if isinstance(s, H3ArrivalSearch)],
                    properties=[CellProperty.MEAN],
                    resolution=resolution,
                    unions=[],
                    intersections=[],
                )
            await self._count_done(len(part))
            return response.results

        refused = _rejecting(rejected, origins)
        await self._add_to_total(len(searches))
        responses = await _together(
            _dropping_refused(send, searches[start : start + SEARCHES_PER_REQUEST], refused)
            for start in range(0, len(searches), SEARCHES_PER_REQUEST)
        )
        each: list[dict[str, int] | None] = [None] * len(origins)
        for results in responses:
            for result in results or []:
                cells = each[int(result.search_id)] = {}
                for cell in result.cells:
                    if cell.properties is not None and cell.properties.mean is not None:
                        cells[cell.id] = int(cell.properties.mean)
        return each

    async def shapes(
        self,
        *,
        origins: list[tuple[float, float]],
        mode: Mode,
        travel_time_s: int | None = None,
        distance_m: int | None = None,
        combine: Combine = "each",
        search: Search = Search(),
        level_of_detail: DetailLevel | None = None,
        rejected: list[RejectedOrigin] | None = None,
    ) -> list[list[Shape] | None]:
        """Polygon isochrones (`travel_time_s`) or isodistances (`distance_m`)
        from each ``(lat, lng)`` origin.

        With `combine="each"` → one list of shapes per origin, in order, None
        for an origin `rejected` took. With `"union"` or `"intersection"` → a
        single list: the API's own combination of every origin's shape, worked
        out server side in the same request and not counted as a hit. A
        combination fits one request, so it takes at most
        `SHAPE_COMBINE_MAX_ORIGINS` origins.

        A travel time with no clock time is Core (`/time-map/fast`, a typical
        weekday morning, `traffic` for driving); with one it is Custom
        (`/time-map`), which takes the `journey` settings and a scheduled-mode
        window. A distance is `/distance-map`, which is Custom only and needs
        a clock time. `rejected` works as on `h3_cells_union`.
        """
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}")
        if (travel_time_s is None) == (distance_m is None):
            raise ValueError("Pass travel_time_s or distance_m, one of them.")
        tier = _tier(search, mode)
        if distance_m is not None and tier == CORE:
            raise ValueError("A distance map is Custom only: pass a departure_time or arrival_time.")
        if travel_time_s is not None and travel_time_s > SHAPE_MAX_TRAVEL_TIME_S[tier]:
            raise ValueError(
                f"{tier.capitalize()} time maps allow at most "
                f"{SHAPE_MAX_TRAVEL_TIME_S[tier] // 60} min; got {travel_time_s // 60} min."
            )
        if combine != "each" and len(origins) > SHAPE_COMBINE_MAX_ORIGINS:
            raise ValueError(
                f"A combined shape takes at most {SHAPE_COMBINE_MAX_ORIGINS} origins "
                f"(one request); got {len(origins)}."
            )
        detail = (
            LevelOfDetail(scale_type=SimpleLevelOfDetail(level=Level(level_of_detail)))
            if level_of_detail
            else None
        )
        snapping = search.snap.model()
        common: dict[str, Any] = {"level_of_detail": detail, "snapping": snapping}
        kind: type[_ShapeSearch]
        at = search.departure_time or search.arrival_time
        if distance_m is not None:
            departing = search.departure_time is not None
            kind = DistanceMapDepartureSearch if departing else DistanceMapArrivalSearch
            common |= {
                "travel_distance": distance_m,
                "transportation": search.journey.transport(mode),
                ("departure_time" if departing else "arrival_time"): at,
            }
        elif tier == CORE:
            kind = TimeMapFastSearch
            common |= {
                "travel_time": travel_time_s,
                "transportation": _fast_transport(mode, search.traffic),
                "arrival_time_period": ArrivalTimePeriod.WEEKDAY_MORNING,
            }
        else:
            departing = search.departure_time is not None
            kind = TimeMapDepartureSearch if departing else TimeMapArrivalSearch
            common |= {
                "travel_time": travel_time_s,
                "transportation": search.journey.transport(mode),
                "range": _window(mode, search.range_width_s),
                ("departure_time" if departing else "arrival_time"): at,
            }
        searches: list[_ShapeSearch] = [
            kind(id=str(i), coords=Coordinates(lat=lat, lng=lng), **common)
            for i, (lat, lng) in enumerate(origins)
        ]
        combined_id = "combined"

        async def send(part: list[_ShapeSearch]) -> list[TimeMapResult]:
            await self._pace(len(part))
            ids = [s.id for s in part]
            # One search has nothing to combine with; the API wants two.
            op = combine if combine != "each" and len(ids) > 1 else None
            if distance_m is not None:
                response = await self._call(
                    self._client.distance_map,
                    departure_searches=[s for s in part if isinstance(s, DistanceMapDepartureSearch)],
                    arrival_searches=[s for s in part if isinstance(s, DistanceMapArrivalSearch)],
                    unions=[DistanceMapUnion(id=combined_id, search_ids=ids)] if op == "union" else [],
                    intersections=[DistanceMapIntersection(id=combined_id, search_ids=ids)]
                    if op == "intersection"
                    else [],
                )
            elif tier == CORE:
                response = await self._core(
                    mode,
                    self._client.time_map_fast,
                    arrival_searches=TimeMapFastArrivalSearches(one_to_many=part, many_to_one=[]),
                    unions=[TimeMapFastUnion(id=combined_id, search_ids=ids)] if op == "union" else [],
                    intersections=[TimeMapFastIntersection(id=combined_id, search_ids=ids)]
                    if op == "intersection"
                    else [],
                )
            else:
                response = await self._call(
                    self._client.time_map,
                    departure_searches=[s for s in part if isinstance(s, TimeMapDepartureSearch)],
                    arrival_searches=[s for s in part if isinstance(s, TimeMapArrivalSearch)],
                    unions=[TimeMapUnion(id=combined_id, search_ids=ids)] if op == "union" else [],
                    intersections=[TimeMapIntersection(id=combined_id, search_ids=ids)]
                    if op == "intersection"
                    else [],
                )
            await self._count_done(len(part))
            results = response.results
            if combine != "each" and op is None:
                # The lone origin is its own union and intersection.
                results = [r.model_copy(update={"search_id": combined_id}) for r in results]
            return results

        # Dropping an off-network origin also takes it out of any combination.
        refused = _rejecting(rejected, origins)
        chunk = SEARCHES_PER_REQUEST if combine == "each" else len(searches)
        await self._add_to_total(len(searches))
        responses = await asyncio.gather(
            *(
                _dropping_refused(send, searches[start : start + chunk], refused)
                for start in range(0, len(searches), chunk)
            )
        )

        def shapes_of(result: TimeMapResult) -> list[Shape]:
            # An empty intersection comes back as one shape with no vertices.
            return [
                Shape(
                    shell=[(c.lat, c.lng) for c in shape.shell],
                    holes=[[(c.lat, c.lng) for c in hole] for hole in shape.holes if len(hole) >= 3],
                )
                for shape in result.shapes
                if len(shape.shell) >= 3
            ]

        if combine != "each":
            found = [r for results in responses for r in results or [] if r.search_id == combined_id]
            return [shapes_of(found[0]) if found else []]
        each: list[list[Shape] | None] = [None] * len(origins)
        for results in responses:
            for result in results or []:
                each[int(result.search_id)] = shapes_of(result)
        return each

    async def time_filter(
        self,
        *,
        origins: list[MatrixPoint],
        destinations: list[MatrixPoint],
        mode: Mode,
        travel_time_s: int,
        direction: str = "demand-to-facility",
        search: Search = Search(),
        rejected: dict[str, bool] | None = None,
        rescue: Snap | None = None,
        rescued: list[str] | None = None,
        properties: tuple[MatrixProperty, ...] = (),
        details: dict[str, dict[str, PairDetail]] | None = None,
    ) -> dict[str, dict[str, int]]:
        """Many-to-many travel times → nested ``{origin_id: {destination_id:
        seconds}}``.

        `properties` asks for more than the time on each reachable pair, and
        each is only requested when asked for: they go into `details`, keyed
        as the matrix is. Distance is asked of every mode but public
        transport, which the API answers with 0; fares only of scheduled modes
        on Custom, route only on Custom (`MatrixProperty`). A property the
        tier or mode cannot serve is not sent.

        Pass a dict as `rejected` to survive a point the API refuses to start
        a search from: its id is added there, flagged as
        `RejectedOrigin.unserved` is, and its pairs are left out, as
        unreachable ones are. With a `rescue` snap (and
        a `rescued` list), a point with no road near is first tried again with
        that snap; one it serves goes in `rescued`, one it still refuses in
        `rejected`. Only the searched side can be refused; a point riding
        along that no road reaches is simply unreachable.

        Origins are the demand points, destinations the facilities. Each
        search is one point against every point on the other side and is one
        hit; searches go 10 per request. ``direction`` is the travel
        direction: demand-to-facility (people travel to the
        facility, the default) vs facility-to-demand.

        Without a `departure_time` or `arrival_time` this is Core
        (`/time-filter/fast`): a typical weekday morning, `traffic` for
        driving, and the smaller side searched with the larger riding along.
        With one it is Custom (`/time-filter`), anchored where the time is: a
        departure time searches one-to-many from where the traveller starts,
        an arrival time many-to-one at where they end (`matrix_searches`), with
        a `range_width_s` window for scheduled modes and the `journey`
        settings, which Core ignores. Whichever side is
        searched, the result normalises to origin→destination seconds.
        """
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}")
        if direction not in MATRIX_DIRECTIONS:
            raise ValueError(f"Unknown direction {direction!r}; expected one of {MATRIX_DIRECTIONS}")
        tier = _tier(search, mode)
        if travel_time_s > MATRIX_MAX_TRAVEL_TIME_S[tier]:
            raise ValueError(
                f"{tier.capitalize()} matrix allows at most "
                f"{MATRIX_MAX_TRAVEL_TIME_S[tier] // 60} min; got {travel_time_s // 60} min."
            )
        anchor = None if tier == CORE else ("departure" if search.departure_time is not None else "arrival")
        side, _ = matrix_searches(len(origins), len(destinations), direction=direction, anchor=anchor)
        for name, points in (("origins", origins), ("destinations", destinations)):
            if len({p.id for p in points}) < len(points):
                raise ValueError(f"{name} repeat an id; each point needs its own row")
        # The API sees numbered stand-ins, never a point's own id (a name, or a
        # file's id column), and each result comes back under its own.
        own: dict[str, str] = {}

        def stand_in(points: list[MatrixPoint], prefix: str) -> list[MatrixPoint]:
            out = [MatrixPoint(id=f"{prefix}{i}", lat=p.lat, lng=p.lng) for i, p in enumerate(points)]
            own.update({q.id: p.id for q, p in zip(out, points, strict=True)})
            return out

        origins, destinations = stand_in(origins, "o"), stand_in(destinations, "d")
        searched, riding = (destinations, origins) if side == "destination" else (origins, destinations)
        riding_ids = [p.id for p in riding]
        # The traveller leaves the origin side. A search departs from its point
        # when that point is where travel starts, and arrives at it otherwise.
        departs = (side == "origin") == (direction == "demand-to-facility")
        snapping = search.snap.model()
        wanted = matrix_properties(properties, tier=tier, mode=mode)
        asked = [Property.TRAVEL_TIME, *(Property(w) for w in wanted)]

        transport = _fast_transport(mode, search.traffic) if tier == CORE else search.journey.transport(mode)

        def build(point: MatrixPoint, snapping: Snapping | None) -> _MatrixSearch:
            common: dict[str, Any] = {
                "id": point.id,
                "transportation": transport,
                "travel_time": travel_time_s,
                "properties": asked,
                "snapping": snapping,
            }
            if tier == CORE:
                common["arrival_time_period"] = ArrivalTimePeriod.WEEKDAY_MORNING
                if departs:
                    return TimeFilterFastOneToMany(
                        departure_location_id=point.id, arrival_location_ids=riding_ids, **common
                    )
                return TimeFilterFastManyToOne(
                    arrival_location_id=point.id, departure_location_ids=riding_ids, **common
                )
            common["range"] = _window(mode, search.range_width_s, full=True)
            if departs:
                return TimeFilterDepartureSearch(
                    departure_location_id=point.id,
                    arrival_location_ids=riding_ids,
                    departure_time=search.departure_time,
                    **common,
                )
            return TimeFilterArrivalSearch(
                arrival_location_id=point.id,
                departure_location_ids=riding_ids,
                arrival_time=search.arrival_time,
                **common,
            )

        riding_locations = [Location(id=p.id, coords=Coordinates(lat=p.lat, lng=p.lng)) for p in riding]

        async def send(
            batch: list[MatrixPoint], snapping: Snapping | None
        ) -> TimeFilterFastResponse | TimeFilterResponse:
            locations = [
                *(Location(id=p.id, coords=Coordinates(lat=p.lat, lng=p.lng)) for p in batch),
                *riding_locations,
            ]
            built = [build(p, snapping) for p in batch]
            await self._pace(len(batch))
            response: TimeFilterFastResponse | TimeFilterResponse
            if tier == CORE:
                searches = TimeFilterFastArrivalSearches(
                    many_to_one=[] if departs else built, one_to_many=built if departs else []
                )
                response = await self._core(
                    mode, self._client.time_filter_fast, locations=locations, arrival_searches=searches
                )
            else:
                response = await self._call(
                    self._client.time_filter,
                    locations=locations,
                    departure_searches=[s for s in built if isinstance(s, TimeFilterDepartureSearch)],
                    arrival_searches=[s for s in built if isinstance(s, TimeFilterArrivalSearch)],
                )
            await self._count_done(len(batch))
            return response

        def requests(
            points: list[MatrixPoint], snapping: Snapping | None, refused: dict[str, bool]
        ) -> list[Coroutine[Any, Any, TimeFilterFastResponse | TimeFilterResponse | None]]:
            def keep(point: MatrixPoint, exc: TravelTimeRequestError) -> None:
                refused[point.id] = exc.unserved

            return [
                _dropping_refused(
                    lambda batch: send(batch, snapping),
                    points[start : start + SEARCHES_PER_REQUEST],
                    None if rejected is None else keep,
                )
                for start in range(0, len(points), SEARCHES_PER_REQUEST)
            ]

        # The requests go out together and `_pace` holds each to the key's
        # allowance, so a matrix waits only on the rate and never on one
        # request finishing before the next is sent.
        refused: dict[str, bool] = {}
        await self._add_to_total(len(searched))
        responses = await _together(requests(searched, snapping, refused))
        retry = [p for p in searched if refused.get(p.id) is False]
        if retry and rescue is not None and rescued is not None:
            # The points with no road near once more, looking further for one.
            refused = {i: unserved for i, unserved in refused.items() if unserved}
            responses += await _together(requests(retry, rescue.model(), refused))
            rescued.extend(own[p.id] for p in retry if p.id not in refused)
        if rejected is not None:
            rejected.update((own[i], unserved) for i, unserved in refused.items())

        matrix: dict[str, dict[str, int]] = {}
        for response in responses:
            for result in response.results if response else []:
                for loc in result.locations:
                    origin_id, destination_id = (
                        (own[loc.id], own[result.search_id])
                        if side == "destination"
                        else (own[result.search_id], own[loc.id])
                    )
                    matrix.setdefault(origin_id, {})[destination_id] = _travel_time_s(loc)
                    if wanted and details is not None:
                        detail = _pair_detail(loc, wanted)
                        if detail:
                            details.setdefault(origin_id, {})[destination_id] = detail
        return matrix

    async def route_times(
        self,
        *,
        pairs: list[tuple[MatrixPoint, MatrixPoint]],
        mode: Mode,
        search: Search,
        refused: dict[tuple[str, str], str],
    ) -> dict[tuple[str, str], tuple[int, int]]:
        """Travel time and distance for each ``(origin, destination)`` pair
        via ``/v4/routes``, which reaches 12 hours: for the pairs
        a matrix cannot reach in its 240 minutes.

        A search leaves from an origin on a departure time (arrives at a
        destination on an arrival time) and carries up to
        `ROUTE_TARGETS_PER_SEARCH` of its pairs, ten searches a request, sent
        together and paced as every search is. Only time and distance are
        asked for, not the route, so a reply stays small. Returns
        ``{(origin_id, destination_id): (seconds, metres)}``, reachable pairs
        only. A pair the API refuses (an end it doesn't serve) goes in
        `refused` with the reason, and the rest are measured.
        """
        if (search.departure_time is None) == (search.arrival_time is None):
            raise ValueError("Pass departure_time or arrival_time, one of them.")
        leaving = search.departure_time is not None
        grouped: dict[str, list[MatrixPoint]] = {}
        points: dict[str, MatrixPoint] = {}
        # As in `time_filter`, the API sees numbered stand-ins, not own ids; a
        # point is told apart by id and place, so an id on both sides is two.
        keys = dict.fromkeys((p.id, p.lat, p.lng) for pair in pairs for p in pair)
        number = {k: str(n) for n, k in enumerate(keys)}
        own = {n: k[0] for k, n in number.items()}

        def numbered(p: MatrixPoint) -> MatrixPoint:
            return MatrixPoint(id=number[p.id, p.lat, p.lng], lat=p.lat, lng=p.lng)

        for origin, destination in ((numbered(o), numbered(d)) for o, d in pairs):
            at, other = (origin, destination) if leaving else (destination, origin)
            grouped.setdefault(at.id, []).append(other)
            points[origin.id] = origin
            points[destination.id] = destination
        transport = search.journey.transport(mode)
        window = _window(mode, search.range_width_s, full=True)
        snapping = search.snap.model()
        properties = [Property.TRAVEL_TIME, Property.DISTANCE]
        # A search id names its anchor end, so a result maps back to its pairs.
        anchor_of: dict[str, str] = {}
        searches: list[_RouteSearch] = []
        for at_id, others in grouped.items():
            for k in range(0, len(others), ROUTE_TARGETS_PER_SEARCH):
                chunk = [p.id for p in others[k : k + ROUTE_TARGETS_PER_SEARCH]]
                search_id = str(len(anchor_of))
                anchor_of[search_id] = at_id
                searches.append(
                    RoutesDepartureSearch(
                        id=search_id,
                        departure_location_id=at_id,
                        arrival_location_ids=chunk,
                        departure_time=search.departure_time,
                        transportation=transport,
                        properties=properties,
                        range=window,
                        snapping=snapping,
                    )
                    if leaving
                    else RoutesArrivalSearch(
                        id=search_id,
                        arrival_location_id=at_id,
                        departure_location_ids=chunk,
                        arrival_time=search.arrival_time,
                        transportation=transport,
                        properties=properties,
                        range=window,
                        snapping=snapping,
                    )
                )

        async def send(part: list[_RouteSearch]) -> list[RoutesResult]:
            await self._pace(len(part))
            departing = [s for s in part if isinstance(s, RoutesDepartureSearch)]
            arriving = [s for s in part if isinstance(s, RoutesArrivalSearch)]
            ids = {
                *(i for s in departing for i in (s.departure_location_id, *s.arrival_location_ids)),
                *(i for s in arriving for i in (s.arrival_location_id, *s.departure_location_ids)),
            }
            response = await self._call(
                self._client.routes,
                locations=[
                    Location(id=i, coords=Coordinates(lat=points[i].lat, lng=points[i].lng))
                    for i in sorted(ids)
                ],
                departure_searches=departing,
                arrival_searches=arriving,
            )
            await self._count_done(len(part))
            return response.results

        def pair_of(search_id: str, other: str) -> tuple[str, str]:
            at = own[anchor_of[search_id]]
            return (at, own[other]) if leaving else (own[other], at)

        alone: list[_RouteSearch] = []

        def keep(s: _RouteSearch, exc: TravelTimeRequestError) -> None:
            ends = (
                "arrival_location_ids" if isinstance(s, RoutesDepartureSearch) else "departure_location_ids"
            )
            others: list[str] = getattr(s, ends)
            if len(others) == 1:
                refused[pair_of(s.id, others[0])] = str(exc)
                return
            # The API blames a search, not the end it can't serve: each again on its own.
            for other in others:
                search_id = str(len(anchor_of))
                anchor_of[search_id] = anchor_of[s.id]
                alone.append(s.model_copy(update={"id": search_id, ends: [other]}))

        def sending(part: list[_RouteSearch]) -> Awaitable[list[list[RoutesResult] | None]]:
            return _together(
                _dropping_refused(send, part[start : start + SEARCHES_PER_REQUEST], keep)
                for start in range(0, len(part), SEARCHES_PER_REQUEST)
            )

        await self._add_to_total(len(searches))
        responses = await sending(searches)
        if alone:
            await self._add_to_total(len(alone))
            responses += await sending(alone)
        times: dict[tuple[str, str], tuple[int, int]] = {}
        for results in responses:
            for result in results or []:
                for loc in result.locations:
                    prop = loc.properties[0]
                    if prop.travel_time is None:
                        continue
                    times[pair_of(result.search_id, loc.id)] = (
                        int(prop.travel_time),
                        int(prop.distance or 0),
                    )
        return times

    async def route(
        self,
        *,
        origin: MatrixPoint,
        destination: MatrixPoint,
        mode: Mode,
        search: Search,
        zone: tzinfo | None = None,
    ) -> list[RouteResult]:
        """A→B door-to-door routes via ``/v4/routes`` with turn-by-turn legs,
        leaving at `departure_time` or arriving by `arrival_time`. Public-
        transport legs are timed on the clock of `zone`, the origin's.

        `range_width_s` widens a scheduled-transport clock time into a window
        (after a departure, before an arrival) and returns its shortest
        `ROUTE_JOURNEYS` journeys; `journey` and `snap` shape the journey as
        on the Custom endpoints. Empty when the destination is unreachable.
        """
        shape: dict[str, Any] = dict(
            id="route",
            transportation=search.journey.transport(mode),
            properties=[Property.TRAVEL_TIME, Property.DISTANCE, Property.ROUTE],
            range=_window(mode, search.range_width_s, full=True, journeys=ROUTE_JOURNEYS),
            snapping=search.snap.model(),
        )
        request: _RouteSearch = (
            RoutesArrivalSearch(
                arrival_location_id=destination.id,
                departure_location_ids=[origin.id],
                arrival_time=search.arrival_time,
                **shape,
            )
            if search.arrival_time
            else RoutesDepartureSearch(
                departure_location_id=origin.id,
                arrival_location_ids=[destination.id],
                departure_time=search.departure_time,
                **shape,
            )
        )
        await self._pace(1)
        response = await self._call(
            self._client.routes,
            locations=[
                Location(id=origin.id, coords=Coordinates(lat=origin.lat, lng=origin.lng)),
                Location(
                    id=destination.id,
                    coords=Coordinates(lat=destination.lat, lng=destination.lng),
                ),
            ],
            departure_searches=[request] if isinstance(request, RoutesDepartureSearch) else [],
            arrival_searches=[request] if isinstance(request, RoutesArrivalSearch) else [],
        )
        await self._count_done(1)
        found: list[RouteResult] = []
        for result in response.results:
            for loc in result.locations:
                for prop in loc.properties:
                    if prop.route is None:
                        continue
                    legs = []
                    clock = prop.route.departure_time
                    clock = clock.astimezone(zone) if zone else clock
                    for part in prop.route.parts:
                        departs = arrives = None
                        if isinstance(part, PublicTransportPart):
                            departs = clock = _next_clock(clock, part.departs_at)
                            arrives = clock = _next_clock(clock, part.arrives_at)
                        legs.append(
                            RouteLeg(
                                mode=part.mode,
                                type=part.type,
                                directions=_collapse_repeats(part.directions),
                                travel_time_s=int(part.travel_time),
                                distance_m=int(part.distance),
                                line=line_name(line) if (line := getattr(part, "line", None)) else line,
                                departure_station=getattr(part, "departure_station", None),
                                arrival_station=getattr(part, "arrival_station", None),
                                coords=[[c.lat, c.lng] for c in part.coords],
                                road=getattr(part, "road", None),
                                departs_at=departs,
                                arrives_at=arrives,
                            )
                        )
                    found.append(
                        RouteResult(
                            travel_time_s=int(prop.travel_time) if prop.travel_time is not None else 0,
                            distance_m=int(prop.distance) if prop.distance is not None else 0,
                            departure_time=prop.route.departure_time.isoformat(),
                            arrival_time=prop.route.arrival_time.isoformat(),
                            legs=legs,
                        )
                    )
        return found
