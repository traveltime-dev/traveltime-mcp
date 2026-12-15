"""`route`: the legs it merges, the journeys a window keeps, the time it
searched at, and what the route client sends."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from fakes import LEEDS, YORK

from traveltime_mcp.clients.traveltime import (
    Journey,
    MatrixPoint,
    RouteLeg,
    RouteResult,
    Search,
    TravelTimeClient,
)
from traveltime_mcp.results.records import Route

pytestmark = pytest.mark.usefixtures("friday_noon")

A_TO_B = {"origin": {"lat": LEEDS[0], "lng": LEEDS[1]}, "destination": {"lat": YORK[0], "lng": YORK[1]}}
BY_TRAIN = {**A_TO_B, "mode": "public_transport"}
WALK = RouteLeg("walk", "basic", "Walk", 300, 700)
RAIL = RouteLeg("rail_national", "public_transport", "Train", 960, 0)
LEGS = [
    RouteLeg("walk", "start_end", "Start at A", 60, 80),
    RouteLeg("walk", "basic", "Walk 200 m along Boar Lane", 180, 200),
    RouteLeg(
        "train",
        "public_transport",
        "Take the train",
        1200,
        0,
        "Northern",
        "Leeds",
        "York",
        departs_at=datetime(2026, 9, 14, 8, 4, tzinfo=UTC),
        arrives_at=datetime(2026, 9, 14, 8, 24, tzinfo=UTC),
    ),
    RouteLeg("walk", "basic", "Walk to B", 240, 300),
    RouteLeg("walk", "start_end", "Arrive at B", 0, 0),
]


def answering(tt, legs=None, found=None):
    """`tt.route` answers with one journey over `legs`, or with `found`."""

    async def route(*, origin, destination, mode, search, zone=None):
        tt.asked, tt.zone = search, zone
        if found is not None:
            return found
        at = (search.departure_time or search.arrival_time).isoformat()
        seconds, metres = sum(g.travel_time_s for g in legs), sum(g.distance_m for g in legs)
        return [RouteResult(seconds, metres, at, at, legs)]

    tt.route = route


async def test_a_drive_is_one_custom_hit_at_08_00_where_it_starts_and_is_stored(tool, app):
    called = await tool("route", **A_TO_B)
    summary, basis = called.out["summary"], called.out["basis"]
    assert (summary["minutes"], summary["distance_km"]) == (20, 20.0)
    assert summary["departure_time"] == "2026-09-14T08:00:00+01:00"
    assert (basis["hits"], basis["hits_endpoint"], basis["tier"]) == (1, "Custom routes", "custom")
    assert (basis["time"], basis["time_chosen"]) == ("2026-09-14T08:00:00+01:00", True)
    route = app.store.require(called.out["ids"]["route_id"], Route)
    assert (route.origin.lat, route.destination.lat, len(route.legs)) == (LEEDS[0], YORK[0], 1)
    assert called.text.startswith("Route — driving, 20 min (20.0 km): depart 2026-09-14T08:00:00+01:00 →")


async def test_a_walk_claims_no_time_it_did_not_need(tool):
    called = await tool("route", **A_TO_B, mode="walking")
    basis = called.out["basis"]
    assert not {"time", "time_kind", "time_chosen"} & set(basis) and basis["tier"] == "custom"


async def test_no_route_found_is_refused_with_the_time_it_searched(tool, tt):
    answering(tt, found=[])
    walk = await tool("route", refused=True, **A_TO_B, mode="walking")
    assert f"No walking route found from ({LEEDS[0]:.5f}, {LEEDS[1]:.5f})" in walk.error
    assert "departing" not in walk.error
    train = await tool("route", refused=True, **BY_TRAIN, arrival_time="2026-09-14T17:36:00+01:00")
    assert "arriving by Monday 2026-09-14T17:36:00+01:00" in train.error
    assert "or another `arrival_time`" in train.error and "snap_threshold_m" in train.error


async def test_steps_merge_by_mode_and_each_train_is_its_own_row(tool, tt):
    answering(tt, LEGS)
    called = await tool("route", **BY_TRAIN)
    rows = [
        (r["row"], r["mode"], r["detail"], r["minutes"], r.get("distance_km")) for r in called.out["data"]
    ]
    assert rows == [
        (1, "walk", "2 steps", 4, 0.3),
        (2, "train", "Northern: Leeds → York", 20, None),
        (3, "walk", "2 steps", 4, 0.3),
    ]
    train = called.out["data"][1]
    assert (train["depart"], train["arrive"]) == ("2026-09-14T08:04:00+00:00", "2026-09-14T08:24:00+00:00")
    assert "2. train — Northern: Leeds → York, 20 min, 08:04 → 08:24" in called.text
    assert tt.zone.key == "Europe/London"
    assert called.out["summary"]["steps"] == 5 and "distance_km" not in called.out["summary"]
    assert called.out["missing"] == [
        {"what": "distance", "why": "distance is measured on road and path legs, not train"}
    ]


async def test_back_to_back_trains_stay_apart_and_their_distance_counts(tool, tt):
    answering(
        tt,
        [
            RouteLeg("train", "public_transport", "Take", 1200, 18000, "Northern", "Leeds", "York"),
            RouteLeg("train", "public_transport", "Take", 900, 14000, "LNER", "York", "Darlington"),
        ],
    )
    called = await tool("route", **BY_TRAIN)
    assert [r["detail"] for r in called.out["data"]] == ["Northern: Leeds → York", "LNER: York → Darlington"]
    assert called.out["summary"]["distance_km"] == 32.0


@pytest.mark.parametrize(
    ("args", "width", "said"),
    [
        ({}, 1800, "journeys departing within the 30 min after"),
        ({"range_minutes": 0}, None, None),
        ({"mode": "driving"}, None, None),
    ],
)
async def test_public_transport_searches_a_window(tool, tt, args, width, said):
    answering(tt, [WALK])
    called = await tool("route", **{**BY_TRAIN, **args})
    assert tt.asked.range_width_s == width
    notes = " ".join(called.out["basis"]["notes"])
    assert (said in notes) if said else "journeys departing within" not in notes


async def test_an_arrive_by_route_anchors_at_the_arrival(tool, tt):
    answering(tt, [WALK, RAIL])
    called = await tool("route", **BY_TRAIN, arrival_time="2026-10-19T17:36:00+01:00")
    assert tt.asked.departure_time is None
    assert tt.asked.arrival_time.isoformat() == "2026-10-19T17:36:00+01:00"
    notes = " ".join(called.out["basis"]["notes"])
    assert "journeys arriving within the 30 min before" in notes and "no departure_time" not in notes


async def test_an_off_peak_drive_with_no_time_leaves_at_05_00(tool, tt):
    answering(tt, [WALK])
    await tool("route", **A_TO_B, traffic="off_peak")
    assert tt.asked.departure_time.isoformat() == "2026-09-14T05:00:00+01:00"


async def test_library_settings_reach_the_search(tool, tt):
    answering(tt, [WALK])
    await tool(
        "route",
        **A_TO_B,
        mode="train",
        max_changes=1,
        walking_minutes=10,
        snap_threshold_m=2500,
        snap_penalty=False,
    )
    assert tt.asked.journey == Journey(walking_time_s=600, max_changes=1)
    assert (tt.asked.snap.threshold_m, tt.asked.snap.penalty) == (2500, False)


@pytest.mark.parametrize(
    ("args", "words"),
    [
        ({"departure_time": "2026-09-14T08:00"}, "has no UTC offset"),
        ({"origin": [{"lat": 53.8, "lng": -1.5}, {"lat": 53.9, "lng": -1.5}]}, "past the 1 cap"),
        ({"mode": "driving+public_transport"}, "driving+public_transport"),
        ({"range_minutes": 241}, "range_minutes\n  Input should be less than or equal to 240"),
    ],
)
async def test_what_cannot_run_is_refused(tool, args, words):
    assert words in (await tool("route", refused=True, **{**A_TO_B, **args})).error


def _journey(depart: str, arrive: str, minutes: int, *lines: str) -> RouteResult:
    legs = [RouteLeg("train", "public_transport", f"Take {x}", 60, 0, x, "A", "B") for x in lines]
    day = "2026-10-19T{}:00+01:00"
    return RouteResult(minutes * 60, 0, day.format(depart), day.format(arrive), legs)


# The API's five shortest in a window, two at the same times.
WINDOW = [
    _journey("17:05", "17:31", 26, "Northern", "Central", "Elizabeth"),
    _journey("17:00", "17:27", 27, "Northern", "Victoria", "Central", "Elizabeth"),
    _journey("17:00", "17:27", 27, "Northern", "Central", "Elizabeth"),
    _journey("16:53", "17:20", 27, "Northern", "Elizabeth"),
    _journey("16:45", "17:15", 30, "Northern", "Central"),
]


async def test_a_window_lists_its_shortest_distinct_journeys_by_departure(tool, tt):
    answering(tt, found=WINDOW)
    called = await tool("route", **BY_TRAIN)
    listed = [
        (j["departure_time"][11:16], j["minutes"], j["changes"]) for j in called.out["summary"]["journeys"]
    ]
    # Same times twice: the one with fewer changes stays.
    assert listed == [("16:45", 30, 1), ("16:53", 27, 1), ("17:00", 27, 2), ("17:05", 26, 2)]
    capped = await tool("route", **BY_TRAIN, max_journeys=3)
    assert [j["minutes"] for j in capped.out["summary"]["journeys"]] == [27, 27, 26]
    alone = await tool("route", **BY_TRAIN, max_journeys=1)
    assert "journeys" not in alone.out["summary"]


async def test_the_client_sends_an_arrival_window_as_an_arrival_search():
    sent = {}

    async def routes(*, locations, arrival_searches, departure_searches):
        sent.update(arrival=arrival_searches, departure=departure_searches)
        return SimpleNamespace(results=[])

    tt = TravelTimeClient("app", "key", hpm=120)
    tt._client = SimpleNamespace(routes=routes)
    at = datetime(2026, 10, 19, 16, 36, tzinfo=UTC)
    await tt.route(
        origin=MatrixPoint(id="A", lat=51.5, lng=-0.1),
        destination=MatrixPoint(id="B", lat=51.6, lng=-0.2),
        mode="public_transport",
        search=Search(arrival_time=at, range_width_s=1800),
    )
    assert sent["departure"] == []
    (search,) = sent["arrival"]
    assert (search.arrival_location_id, search.departure_location_ids) == ("B", ["A"])
    assert (search.arrival_time, search.range.width, search.range.max_results) == (at, 1800, 5)
