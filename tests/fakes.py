"""Stand-ins for the two API clients, shared by every test.

`FakeTravelTime` and `FakeDataApi` answer with small, fixed data around Leeds.
Every method is bound to the real client's signature before it answers
(`like`), so a call the real client would refuse fails here too. A test that
needs another answer sets an attribute (`data_api.stations = []`) or replaces
one method on its own instance.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, tzinfo
from typing import Any

import h3
import httpx2

from traveltime_mcp.clients.data_api import BoundaryReach, Census, DataApiClient
from traveltime_mcp.clients.pacing import call_usage
from traveltime_mcp.clients.traveltime import (
    GeocodeMatch,
    MatrixPoint,
    RejectedOrigin,
    RouteLeg,
    RouteResult,
    Search,
    Shape,
    TravelTimeClient,
    matrix_searches,
)
from traveltime_mcp.context import AppContext
from traveltime_mcp.core.points import Point
from traveltime_mcp.results.records import Cells, Group, Matrix

LEEDS = (53.7965, -1.5478)
YORK = (53.9580, -1.0931)
CENTRE = h3.latlng_to_cell(*LEEDS, 9)
RING = sorted(h3.grid_ring(CENTRE, 1))


class FridayNoon(datetime):
    """The clock timing reads, stopped at Friday 11 September 2026, 12:00 UTC:
    the next weekday morning is Monday's."""

    @classmethod
    def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
        noon = datetime(2026, 9, 11, 12, tzinfo=UTC)
        return noon.astimezone(tz) if tz else noon


def like(real: Callable[..., Awaitable[Any]]) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Bind each call to `real`'s signature before the fake answers it."""
    signature = inspect.signature(real)

    def wrap(fake: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fake)
        async def checked(self: Any, *args: Any, **kwargs: Any) -> Any:
            signature.bind(self, *args, **kwargs)
            return await fake(self, *args, **kwargs)

        return checked

    return wrap


def reach(lat: float, lng: float, resolution: int) -> dict[str, int]:
    """One origin's catchment: its own cell at 1 min, the ring round it at 15,
    the next ring at 25."""
    cell = h3.latlng_to_cell(lat, lng, resolution)
    cells = {h: 1500 for h in h3.grid_ring(cell, 2)}
    cells.update({h: 900 for h in h3.grid_ring(cell, 1)})
    cells[cell] = 60
    return cells


class FakeTravelTime:
    """Every origin reaches its own neighbourhood (`reach`); every matrix pair
    is `pair_s` apart; a route is one 20-minute drive. Each search adds a hit."""

    def __init__(self) -> None:
        self.hits = 0
        self.pair_s = 600
        self.searches: list[dict[str, Any]] = []
        self.geocoded: list[tuple[str, str | None]] = []
        self.geocodes: dict[str, Any] = {
            "Leeds": [
                GeocodeMatch(
                    name="Leeds, West Yorkshire",
                    lat=LEEDS[0],
                    lng=LEEDS[1],
                    confidence=0.9,
                    country="United Kingdom",
                )
            ],
            "York": [
                GeocodeMatch(
                    name="York, North Yorkshire",
                    lat=YORK[0],
                    lng=YORK[1],
                    confidence=0.9,
                    country="United Kingdom",
                )
            ],
        }

    async def close(self) -> None:
        pass

    def count(self, searches: int) -> None:
        """Bill searches as the real client does: to the session and to the call under way."""
        self.hits += searches
        if (usage := call_usage.get()) is not None:
            usage.hits += searches

    async def plan_searches(self, searches: int) -> None:
        pass

    def estimate_text(self, searches: int) -> str:
        return f"Sending {searches:,} TravelTime searches"

    @like(TravelTimeClient.probe)
    async def probe(self) -> str:
        return "reachable"

    @like(TravelTimeClient.h3_cells_each)
    async def h3_cells_each(
        self,
        *,
        origins: list[tuple[float, float]],
        travel_time_s: int,
        resolution: int,
        rejected: list[RejectedOrigin] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, int] | None]:
        self.count(len(origins))
        self.searches.append(
            {"origins": list(origins), "travel_time_s": travel_time_s, "resolution": resolution, **kwargs}
        )
        return [
            {h: s for h, s in reach(lat, lng, resolution).items() if s <= travel_time_s}
            for lat, lng in origins
        ]

    @like(TravelTimeClient.h3_cells_union)
    async def h3_cells_union(self, **kwargs: Any) -> dict[str, int]:
        cells: dict[str, int] = {}
        for found in await self.h3_cells_each(**kwargs):
            for h, s in (found or {}).items():
                cells[h] = min(s, cells.get(h, s))
        return cells

    @like(TravelTimeClient.shapes)
    async def shapes(
        self, *, origins: list[tuple[float, float]], combine: str = "each", **kwargs: Any
    ) -> list[list[Shape] | None]:
        self.count(len(origins))
        self.searches.append({"origins": list(origins), "combine": combine, **kwargs})

        def square(lat: float, lng: float) -> Shape:
            return Shape(
                shell=[(lat, lng), (lat + 0.01, lng), (lat + 0.01, lng + 0.01), (lat, lng + 0.01), (lat, lng)]
            )

        if combine == "each":
            return [[square(lat, lng)] for lat, lng in origins]
        return [[square(*origins[0])]]

    @like(TravelTimeClient.time_filter)
    async def time_filter(
        self,
        *,
        origins: list[MatrixPoint],
        destinations: list[MatrixPoint],
        travel_time_s: int,
        direction: str = "demand-to-facility",
        search: Search = Search(),
        **kwargs: Any,
    ) -> dict[str, dict[str, int]]:
        anchor = None if search.tier == "core" else "departure" if search.departure_time else "arrival"
        self.count(matrix_searches(len(origins), len(destinations), direction=direction, anchor=anchor)[1])
        self.searches.append(
            {
                "origins": origins,
                "destinations": destinations,
                "travel_time_s": travel_time_s,
                "direction": direction,
                "search": search,
                **kwargs,
            }
        )
        if self.pair_s > travel_time_s:
            return {}
        return {o.id: {d.id: self.pair_s for d in destinations} for o in origins}

    @like(TravelTimeClient.route_times)
    async def route_times(
        self, *, pairs: list[tuple[MatrixPoint, MatrixPoint]], **kwargs: Any
    ) -> dict[tuple[str, str], tuple[int, int]]:
        self.count(len(pairs))
        return {(o.id, d.id): (self.pair_s, 10_000) for o, d in pairs}

    @like(TravelTimeClient.route)
    async def route(
        self,
        *,
        origin: MatrixPoint,
        destination: MatrixPoint,
        mode: str,
        search: Search,
        zone: tzinfo | None = None,
    ) -> list[RouteResult]:
        self.count(1)
        at = (search.departure_time or search.arrival_time or FridayNoon.now()).isoformat()
        leg = RouteLeg(
            mode="car",
            type="road",
            directions="Drive",
            travel_time_s=1200,
            distance_m=20_000,
            coords=[[origin.lat, origin.lng], [destination.lat, destination.lng]],
        )
        return [
            RouteResult(travel_time_s=1200, distance_m=20_000, departure_time=at, arrival_time=at, legs=[leg])
        ]

    @like(TravelTimeClient.geocode)
    async def geocode(self, query: str, *, country: str | None = None, limit: int = 6) -> list[GeocodeMatch]:
        """The matches `geocodes` holds for `query` (an exception there is raised);
        each query and its country is kept in `geocoded`."""
        self.geocoded.append((query, country))
        found = self.geocodes.get(query, [])
        if isinstance(found, Exception):
            raise found
        return list(found)[:limit]

    @like(TravelTimeClient.reverse_geocode)
    async def reverse_geocode(self, lat: float, lng: float) -> dict[str, str]:
        return {"street": "Briggate", "city": "Leeds", "country": "United Kingdom"}

    @like(TravelTimeClient.map_names)
    async def map_names(self, points: list[MatrixPoint]) -> dict[str, str]:
        return {p.id: "gb" for p in points}


def matrix_record(**fields: Any) -> Matrix:
    """A stored matrix: two origins by two destinations, one pair unreached."""
    return Matrix(
        origins=(Point(*LEEDS, id="o1", name="Home"), Point(*YORK, id="o2")),
        destinations=(Point(*LEEDS, id="d1", name="Shop"), Point(*YORK, id="d2", name="Depot")),
        times={"o1": {"d1": 300, "d2": 1500}, "o2": {"d2": 600}},
        modes=("driving",),
        travel_time_s=1800,
        **fields,
    )


def groups(app: AppContext, called: Any) -> dict[str, Group]:
    """The groups of the `cells_id` a tool call stored, by name."""
    return {g.name: g for g in app.store.require(called.out["ids"]["cells_id"], Cells).groups}


def feature(name: str, lat: float, lng: float, category: str = "cafe", **props: Any) -> dict[str, Any]:
    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [lng, lat]},
        "properties": {
            "id": name.lower().replace(" ", "-"),
            "name": name,
            "category": category,
            "categories": [category],
            **props,
        },
    }


class FakeDataApi:
    """One served country, GB, with a little of everything in the Leeds cells."""

    def __init__(self) -> None:
        self.cafes = [feature("Cafe Nero", *LEEDS), feature("Pret", LEEDS[0] + 0.0005, LEEDS[1])]
        self.leeds = {"id": "gb-leeds", "name": "Leeds", "type": "borough", "parent": None}
        self.stations = [
            {
                "id": "st1",
                "name": "Leeds",
                "modes": ["rail"],
                "lat": LEEDS[0],
                "lng": LEEDS[1],
                "cell": CENTRE,
                "line_count": 3,
                "trips_per_hour": {"am_peak": 12},
                "trips_per_week": 900,
            }
        ]
        self.lines = [
            {
                "id": "ln1",
                "name": "Leeds - York",
                "operator": {"name": "Northern"},
                "mode": "rail",
                "trips_per_hour": {"am_peak": 3.0, "weekend": 2.0},
            }
        ]
        self.country = "GB"

    async def close(self) -> None:
        pass

    @like(DataApiClient.probe)
    async def probe(self) -> str:
        return "reachable"

    @like(DataApiClient.country_at)
    async def country_at(self, cell: str) -> str | None:
        return self.country

    @like(DataApiClient.catalog)
    async def catalog(self) -> dict[str, Any]:
        return {
            "countries": [
                {
                    "code": "GB",
                    "name": "United Kingdom",
                    "tier": "A",
                    "last_refreshed": "2026-09-01T00:00:00Z",
                    "bbox": [-8.7, 49.8, 1.8, 60.9],
                    "layers": {
                        name: {"available": True, "sources": []}
                        for name in (
                            "places",
                            "divisions",
                            "population",
                            "census",
                            "transport",
                            "environment",
                            "land_cover",
                        )
                    },
                }
            ]
        }

    @like(DataApiClient.catalog_country)
    async def catalog_country(self, country: str) -> dict[str, Any] | None:
        found: dict[str, Any] = (await self.catalog())["countries"][0]
        return found if country.upper() == "GB" else None

    @like(DataApiClient.has_poi_data)
    async def has_poi_data(self, country: str) -> bool:
        return True

    @like(DataApiClient.has_transit_data)
    async def has_transit_data(self, country: str) -> bool:
        return bool(self.stations)

    @like(DataApiClient.categories)
    async def categories(self, *, country: str | None) -> dict[str, Any]:
        def leaf(id: str, name: str, count: int) -> dict[str, Any]:
            return {"id": id, "display_name": name, "count": count, "detail": [{"id": id, "count": count}]}

        return {
            "groups": [
                {
                    "id": "food_and_drink",
                    "display_name": "Food & Drink",
                    "count": 9,
                    "categories": [leaf("cafe", "Cafe", 9)],
                },
                {
                    "id": "health",
                    "display_name": "Health",
                    "count": 4,
                    "categories": [leaf("pharmacy", "Pharmacy", 4)],
                },
                {
                    "id": "shopping",
                    "display_name": "Shopping",
                    "count": 5,
                    "categories": [leaf("supermarket", "Supermarket", 5)],
                },
            ]
        }

    @like(DataApiClient.places)
    async def places(self, **kwargs: Any) -> dict[str, Any]:
        return {"type": "FeatureCollection", "features": list(self.cafes), "truncated": False}

    @like(DataApiClient.places_in_cells)
    async def places_in_cells(self, cells: list[str], **kwargs: Any) -> dict[str, Any]:
        inside = [
            f
            for f in self.cafes
            if h3.latlng_to_cell(f["geometry"]["coordinates"][1], f["geometry"]["coordinates"][0], 9)
            in set(cells)
        ]
        return {"type": "FeatureCollection", "features": inside, "truncated": False}

    @like(DataApiClient.place)
    async def place(self, poi_id: str, *, country: str) -> dict[str, Any]:
        return {
            "id": poi_id if poi_id.startswith("pl_") else f"pl_{country.lower()}_{poi_id}",
            "name": "Cafe Nero",
            "brand": "Caffè Nero",
            "category": "cafe",
            "categories": ["cafe", "coffee_shop"],
            "lat": LEEDS[0],
            "lng": LEEDS[1],
            "cell": CENTRE,
            "verified": True,
            "verified_by": ["fsa"],
            "listed_by": ["osm"],
            "address": {"street": "Briggate", "city": "Leeds", "postcode": "LS1 6HD"},
            "updated_at": "2026-08-09T00:00:00Z",
        }

    @like(DataApiClient.place_counts)
    async def place_counts(
        self, cells: list[str], *, group_by: str = "cell", **kwargs: Any
    ) -> list[dict[str, Any]]:
        if group_by == "all":
            return [{"count": 2 * len(cells), "category_counts": {"cafe": 2 * len(cells)}}]
        return [{"cell": h, "count": 2, "category_counts": {"cafe": 2}} for h in cells]

    @like(DataApiClient.population_aggregate)
    async def population_aggregate(self, cells: list[str], *, country: str | None) -> Census:
        return Census(
            population=100 * len(cells), residents=100 * len(cells), census_source="ONS Census 2021"
        )

    @like(DataApiClient.population_cells)
    async def population_cells(self, cells: list[str], *, country: str | None) -> dict[str, Census]:
        return {h: Census(population=100, residents=100) for h in cells}

    @like(DataApiClient.boundaries)
    async def boundaries(self, **kwargs: Any) -> list[dict[str, Any]]:
        return [] if kwargs.get("parent") else [self.leeds]

    @like(DataApiClient.boundary_types)
    async def boundary_types(self, *, country: str) -> list[str]:
        return ["borough"]

    @like(DataApiClient.boundary)
    async def boundary(self, boundary_id: str) -> dict[str, Any]:
        return self.leeds | {"cells": [CENTRE, *RING]}

    @like(DataApiClient.boundary_populations)
    async def boundary_populations(self, cells: list[str], *, type: str) -> list[dict[str, Any]]:
        return [{"boundary": self.leeds, "population": 100 * len(cells), "cell_count": len(cells)}]

    @like(DataApiClient.custom_score_cells)
    async def custom_score_cells(
        self, cells: list[str], checks: dict[str, dict[str, Any]]
    ) -> list[dict[str, Any]]:
        # Everything is a 100 s walk from the first cell and 500 s from the rest.
        return [
            {"cell": h, "checks": {k: {"met": walk <= c["max"], "value": walk} for k, c in checks.items()}}
            for i, h in enumerate(cells)
            for walk in [100 if i == 0 else 500]
        ]

    @like(DataApiClient.custom_score_fields)
    async def custom_score_fields(self, *, country: str) -> list[str]:
        return ["proximity.walk_s.bus_stop", "proximity.walk_s.cafe"]

    @like(DataApiClient.environment_aggregate)
    async def environment_aggregate(self, cells: list[str]) -> dict[str, Any]:
        return {}

    @like(DataApiClient.environment_cells)
    async def environment_cells(self, cells: list[str]) -> list[dict[str, Any]]:
        return []

    @like(DataApiClient.land_cover)
    async def land_cover(self, cells: list[str]) -> dict[str, Any]:
        return {"cells": [], "spaces": []}

    @like(DataApiClient.transit_totals)
    async def transit_totals(self, cells: list[str]) -> dict[str, int]:
        inside = [s for s in self.stations if s["cell"] in set(cells)]
        return {"stations": len(inside), "lines": sum(s["line_count"] for s in inside)}

    @like(DataApiClient.transit_modes)
    async def transit_modes(self, *, country: str) -> list[str]:
        return sorted({m for s in self.stations for m in s["modes"]})

    @like(DataApiClient.transit_in_cells)
    async def transit_in_cells(self, kind: str, cells: list[str]) -> list[dict[str, Any]]:
        inside = [s for s in self.stations if s["cell"] in set(cells)]
        if kind == "lines":
            return list(self.lines) if inside else []
        return inside

    @like(DataApiClient.pt_search)
    async def pt_search(self, query: str, *, country: str, limit: int) -> dict[str, Any]:
        return {"stations": self.stations[:limit], "lines": self.lines[:limit]}

    @like(DataApiClient.pt_station)
    async def pt_station(self, station_id: str) -> dict[str, Any]:
        first, *nearby = self.stations
        return {**first, "id": station_id, "nearby": nearby, "lines": list(self.lines)}

    @like(DataApiClient.pt_line)
    async def pt_line(self, line_id: str) -> dict[str, Any]:
        return {
            **self.lines[0],
            "id": line_id,
            "stops": [
                {
                    "station": {"id": "st1", "name": "Leeds"},
                    "sequence": 0,
                    "lat": LEEDS[0],
                    "lng": LEEDS[1],
                    "mode": "rail",
                    "variant_share": 1.0,
                    "interchange_count": 2,
                },
                {
                    "station": {"id": "st2", "name": "York"},
                    "sequence": 1,
                    "lat": YORK[0],
                    "lng": YORK[1],
                    "mode": "rail",
                    "variant_share": 1.0,
                    "interchange_count": 1,
                },
                {"station": {"id": "st9", "name": "Nowhere"}, "sequence": None},
            ],
        }

    @like(DataApiClient.stations_near)
    async def stations_near(
        self, *, lat: float, lng: float, radius_m: int, limit: int, mode: str | None = None
    ) -> list[dict[str, Any]]:
        return self.stations[:limit]

    @like(DataApiClient.road_access)
    async def road_access(self, **kwargs: Any) -> dict[str, Any]:
        return {"results": [], "truncated": False}

    @like(DataApiClient.walkable_cells)
    async def walkable_cells(self, cells: list[str], *, target: str) -> set[str]:
        return {CENTRE} & set(cells)

    @like(DataApiClient.national_coverage)
    async def national_coverage(self, country: str, *, target: str) -> float | None:
        return 61.0

    @like(DataApiClient.coverage_by_boundary)
    async def coverage_by_boundary(self, country: str, *, type: str, target: str) -> list[BoundaryReach]:
        return [BoundaryReach("gb-leeds", "Leeds", 500, 200), BoundaryReach("gb-moor", "Empty moor", 0, 0)]


class Route:
    """One canned Data API route of `Routes`: what it answers, and the
    requests it took."""

    def __init__(self, method: str, url: str, params: dict | None) -> None:
        self.method, self.url, self.params = method, httpx2.URL(url), params
        self.return_value: httpx2.Response | None = None
        self.side_effect = None
        self.calls = Calls()

    def mock(self, return_value=None, side_effect=None) -> Route:
        """Answer with `return_value`, or `side_effect`: an exception to raise,
        a function of the request (async or not), or a list taken in turn."""
        self.return_value = return_value
        self.side_effect = iter(side_effect) if isinstance(side_effect, list) else side_effect
        return self

    def respond(self, status_code: int = 200, **kwargs) -> Route:
        return self.mock(return_value=httpx2.Response(status_code, **kwargs))

    @property
    def call_count(self) -> int:
        return len(self.calls)

    @property
    def called(self) -> bool:
        return bool(self.calls)

    def matches(self, request: httpx2.Request) -> bool:
        url = request.url
        return (
            request.method == self.method
            and (url.scheme, url.host, url.port, url.path)
            == (self.url.scheme, self.url.host, self.url.port, self.url.path)
            and all(url.params.get(k) == str(v) for k, v in (self.params or {}).items())
        )

    async def answer(self, request: httpx2.Request) -> httpx2.Response:
        self.calls.append(Call(request))
        effect = self.side_effect
        if isinstance(effect, BaseException):
            raise effect
        if callable(effect):
            response = effect(request)
            if inspect.isawaitable(response):
                response = await response
        elif effect is not None:
            response = next(effect)
            if isinstance(response, BaseException):
                raise response
        else:
            response = self.return_value or httpx2.Response(200)
        # A fresh copy each time: a reply object is read once.
        return httpx2.Response(response.status_code, headers=response.headers, content=response.content)


class Call:
    def __init__(self, request: httpx2.Request) -> None:
        self.request = request


class Calls(list):
    @property
    def last(self) -> Call:
        return self[-1]


class Routes(httpx2.MockTransport):
    """A Data API stand-in, passed to a client as its `transport`: requests
    answered by method, scheme, host and path (and, for a route given
    `params__contains`, those query parameters), first match first. A
    request no route matches fails the test, as does a route left uncalled
    (`assert_all_called`)."""

    def __init__(self) -> None:
        super().__init__(self._answer)
        self._routes: list[Route] = []

    def get(self, url: str, *, params__contains: dict | None = None) -> Route:
        return self._route("GET", url, params__contains)

    def post(self, url: str) -> Route:
        return self._route("POST", url, None)

    def _route(self, method: str, url: str, params: dict | None) -> Route:
        """A route already held for the same request is given anew, its calls kept."""
        route = Route(method, url, params)
        for held in self._routes:
            if (held.method, held.url, held.params) == (method, route.url, params):
                return held.mock()
        self._routes.append(route)
        return route

    async def _answer(self, request: httpx2.Request) -> httpx2.Response:
        for route in self._routes:
            if route.matches(request):
                return await route.answer(request)
        raise AssertionError(f"no route for {request.method} {request.url}")

    def assert_all_called(self) -> None:
        uncalled = [f"{r.method} {r.url}" for r in self._routes if not r.called]
        assert not uncalled, f"routes never called: {uncalled}"
