"""One door-to-door route between two places."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from itertools import groupby

from traveltime_mcp.clients.traveltime import (
    ROUTE_JOURNEYS,
    MatrixPoint,
    Mode,
    RouteLeg,
    RouteResult,
    TravelTimeClient,
)
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.timing import Timing, local_zone

# A driving route names the roads that carried most of it, up to this many.
_ROUTE_ROADS = 3


def top_roads(mode: str, metres: Mapping[str, int]) -> list[str]:
    """The roads that carried most of a leg, longest first."""
    # A walk's streets are too many and too small to say much.
    return [] if mode == "walk" else sorted(metres, key=lambda r: -metres[r])[:_ROUTE_ROADS]


def unmeasured(leg: RouteLeg) -> bool:
    """A public-transport leg: its distance is not measured, so a 0 is not its length."""
    return leg.type == "public_transport" and not leg.distance_m


def changes(journey: RouteResult) -> int:
    """How many times a journey changes between public-transport rides."""
    return max(0, sum(leg.type == "public_transport" for leg in journey.legs) - 1)


@dataclass(frozen=True)
class Run:
    """Consecutive steps on one mode, merged; a public-transport leg is its own."""

    mode: str
    legs: tuple[RouteLeg, ...]

    @property
    def measured(self) -> bool:
        return not any(unmeasured(leg) for leg in self.legs)

    @property
    def detail(self) -> str:
        first = self.legs[0]
        if first.line:
            return f"{first.line}: {first.departure_station} → {first.arrival_station}"
        if len(self.legs) == 1:
            return first.directions
        road_m: dict[str, int] = {}
        for leg in self.legs:
            if leg.road:
                road_m[leg.road] = road_m.get(leg.road, 0) + leg.distance_m
        roads = top_roads(first.mode, road_m)
        return f"{len(self.legs)} steps" + (f", via {', '.join(roads)}" if roads else "")


@dataclass(frozen=True)
class Route:
    """The shortest route, and the shortest distinct journeys by departure
    (the shortest among them), when a window keeps several."""

    shortest: RouteResult
    journeys: tuple[RouteResult, ...]

    @property
    def runs(self) -> list[Run]:
        runs = []
        # A public-transport leg never merges, even with the next ride on the same mode.
        for _, group in groupby(self.shortest.legs, key=lambda leg: id(leg) if leg.line else leg.mode):
            legs = tuple(group)
            runs.append(Run(legs[0].mode, legs))
        return runs

    @property
    def unmeasured_modes(self) -> list[str]:
        """Modes of the legs TravelTime gives no distance for."""
        return sorted({leg.mode for leg in self.shortest.legs if unmeasured(leg)})


async def route(
    tt: TravelTimeClient,
    origin: Point,
    destination: Point,
    *,
    mode: Mode,
    timing: Timing,
    most: int = ROUTE_JOURNEYS,
) -> Route | None:
    """The route from `origin` to `destination` at `timing`'s clock time,
    keeping up to `most` journeys of a public-transport window; None when
    there is none."""
    found = await tt.route(
        origin=MatrixPoint(id="A", lat=origin.lat, lng=origin.lng),
        destination=MatrixPoint(id="B", lat=destination.lat, lng=destination.lng),
        mode=mode,
        search=timing.search,
        zone=local_zone(origin.lat, origin.lng),
    )
    distinct: dict[tuple[str, str], RouteResult] = {}
    for option in sorted(found, key=lambda r: (r.travel_time_s, changes(r))):
        distinct.setdefault((option.departure_time, option.arrival_time), option)
    kept = list(distinct.values())[:most]
    if not kept:
        return None
    return Route(
        shortest=kept[0],
        journeys=tuple(sorted(kept, key=lambda r: datetime.fromisoformat(r.departure_time))),
    )
