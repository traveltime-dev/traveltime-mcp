"""`travel_time_matrix` and the matrix engine under it: the caps it refuses
on, the side it searches, the gaps it explains, the pairs it measures past
240 minutes, and what the time-filter client sends."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from traveltimepy.errors import TravelTimeJsonError

from traveltime_mcp.clients import pacing
from traveltime_mcp.clients.pacing import reporting_progress
from traveltime_mcp.clients.traveltime import (
    RESCUE_SNAP,
    CoreNotServed,
    MatrixPoint,
    Search,
    TravelTimeClient,
    TravelTimeRequestError,
)
from traveltime_mcp.core.matrix_summary import ladder, summarise
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.timing import JourneyOptions, Timing
from traveltime_mcp.engine.matrix import (
    MAX_PAIRS,
    check_matrices,
    route_summary,
    side_points,
)
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import Matrix, Table

pytestmark = pytest.mark.usefixtures("friday_noon")


def points(n: int, prefix: str = "", lat: float = 53.8) -> list[dict[str, object]]:
    return [
        {"lat": lat + i / 1000, "lng": -1.5, **({"id": f"{prefix}{i}"} if prefix else {})} for i in range(n)
    ]


async def test_every_pair_comes_back_and_is_stored_with_each_origins_nearest(tool, app):
    called = await tool("travel_time_matrix", origins=points(3), destinations=points(2, "s"))
    out = called.out
    assert (out["summary"]["pairs"], out["summary"]["reachable_pairs"]) == (6, 6)
    assert out["summary"]["searched"] == "destination"
    assert (out["basis"]["hits"], out["basis"]["hits_endpoint"]) == (2, "Core matrix")
    assert [(p["origin"], p["destination"], p["minutes"]) for p in out["data"]][:2] == [
        ("o1", "s0", 10.0),
        ("o1", "s1", 10.0),
    ]
    matrix = app.store.require(out["ids"]["matrix_id"], Matrix)
    assert matrix.times["o3"] == {"s0": 600, "s1": 600} and matrix.travel_time_s == 1800
    nearest = app.store.require(out["ids"]["nearest_id"], Table)
    assert nearest.rows[0] == ("o1", None, "s0", None, 600, 10)
    assert called.text.startswith(
        "Travel-time matrix: 3 origins × 2 destinations, driving within 30 min (demand-to-facility) — "
        "6 of 6 pairs reachable (100%)."
    )


async def test_pairs_too_many_to_return_inline_are_written_to_a_csv(tool, monkeypatch):
    monkeypatch.setattr("traveltime_mcp.tools.output.INLINE_CHARS", 100)
    called = await tool("travel_time_matrix", origins=points(2), destinations=points(2, "s"))
    assert called.out["summary"]["pairs_inline"] is False and "data" not in called.out
    ids = called.out["ids"]
    assert Path(ids["file"]).read_text(encoding="utf-8").splitlines()[0] == (
        "origin_id,origin_name,origin_lat,origin_lng,destination_id,destination_name,destination_lat,"
        "destination_lng,seconds"
    )
    assert any(
        f"`export` on `{ids['matrix_id']}` shows the same rows" in n for n in called.out["basis"]["notes"]
    )


async def test_unreachable_pairs_say_why_and_a_border_is_named(tool, tt):
    async def time_filter(*, origins, destinations, **_):
        return {o.id: {destinations[0].id: 600} for o in origins}

    tt.time_filter = time_filter
    near_bham = {
        "origins": points(1, "mcr"),
        "destinations": [
            {"lat": 53.47, "lng": -2.25, "id": "near"},
            {"lat": 52.48, "lng": -1.89, "id": "bham"},
        ],
    }
    called = await tool("travel_time_matrix", **near_bham)
    near, bham = called.out["data"]
    assert (near["seconds"], bham["seconds"], bham["minutes"]) == (600, None, None)
    assert "no time for 1 of 2 pairs: over max_minutes=30" in called.notes

    async def across(points_):
        return {p.id: "gb" if p.lat > 53 else "fr" for p in points_}

    tt.map_names = across
    called = await tool("travel_time_matrix", **near_bham)
    (gap,) = called.out["missing"]
    assert gap["what"] == "1 pair" and "(fr, gb)" in gap["why"] and "departure_time" in gap["how_to_get_it"]

    async def down(points_):
        raise TravelTimeRequestError("supported-locations is down")

    tt.map_names = down
    called = await tool("travel_time_matrix", **near_bham)
    assert called.out["missing"] == [] and "no time for 1 of 2 pairs" in called.notes


@pytest.mark.parametrize(
    ("args", "hits", "searched", "endpoint"),
    [
        ({}, 3, "origin", "Core matrix"),
        ({"departure_time": "2026-09-15T17:30:00+01:00"}, 3, "origin", "Custom matrix"),
        # An arrival time searches where the journeys end, the larger side here.
        ({"arrival_time": "2026-09-15T09:00:00+01:00"}, 11, "destination", "Custom matrix"),
    ],
)
async def test_the_side_searched_follows_the_tier_and_the_clock(tool, args, hits, searched, endpoint):
    called = await tool("travel_time_matrix", origins=points(3), destinations=points(11), **args)
    basis = called.out["basis"]
    assert (basis["hits"], basis["hits_endpoint"]) == (hits, endpoint)
    assert called.out["summary"]["searched"] == searched


async def test_a_time_we_choose_anchors_the_smaller_side_in_its_morning(tool, tt):
    # Past Core's 180 minutes the call takes Custom's next weekday morning.
    called = await tool("travel_time_matrix", origins=points(3), destinations=points(1), max_minutes=200)
    basis = called.out["basis"]
    assert (basis["tier"], basis["time_kind"], basis["time_chosen"]) == ("custom", "arrival", True)
    assert basis["hits"] == 1
    assert "200 min (Core stops at 180) needs the Custom endpoint" in called.notes
    assert tt.searches[-1]["search"].arrival_time.isoformat() == "2026-09-14T08:00:00+01:00"


async def test_library_settings_reach_the_search(tool, tt):
    called = await tool(
        "travel_time_matrix",
        origins=points(1),
        destinations=points(1),
        include_roads=["track"],
        snap_threshold_m=2500,
        snap_penalty=False,
    )
    search = tt.searches[-1]["search"]
    assert search.journey.include_roads == ("track",) and called.out["basis"]["tier"] == "custom"
    assert (search.snap.threshold_m, search.snap.penalty) == (2500, False)
    # A snap the caller set is theirs: no wider rescue second-guesses it.
    assert tt.searches[-1]["rescue"] is None
    await tool("travel_time_matrix", origins=points(1), destinations=points(1), mode="bus")
    assert tt.searches[-1]["mode"] == "bus" and tt.searches[-1]["rescue"] == RESCUE_SNAP


async def test_the_searched_side_is_capped_by_the_keys_rate(tool):
    core = await tool("travel_time_matrix", refused=True, origins=points(300), destinations=points(241))
    assert core.error.endswith(
        "The smaller list is searched, one Core matrix hit per point, and 241 destinations is past "
        "the 240 this key searches in about 2 minutes (120 hits a minute, TRAVELTIME_HPM). Pass at "
        "most 240 on the smaller side, splitting it across calls, or raise TRAVELTIME_HPM if the key "
        "allows more."
    )
    custom = await tool(
        "travel_time_matrix",
        refused=True,
        origins=points(241),
        destinations=points(3),
        departure_time="2026-09-15T17:30:00+01:00",
    )
    assert "A departure_time searches the origin side, one Custom matrix hit per point" in custom.error
    assert "Anchor the time at the smaller side" in custom.error


@pytest.mark.parametrize(
    ("extra", "fix"),
    [
        ({}, "Core carries 100,000 — a max_minutes of 180 or less to use it."),
        (
            {"traffic": "heavy"},
            "Core carries 100,000 — a max_minutes of 180 or less and no clock time, "
            "journey settings, fares or route to use it.",
        ),
    ],
)
async def test_past_customs_riding_cap_the_refusal_names_what_put_it_there(tool, extra, fix):
    called = await tool(
        "travel_time_matrix",
        refused=True,
        origins=points(1),
        destinations=points(2_500),
        max_minutes=200,
        **extra,
    )
    assert "2,500 destinations ride along each Custom search, which carries at most 2,000" in called.error
    assert called.error.endswith(fix)


@pytest.mark.parametrize(
    ("args", "words"),
    [
        ({"max_minutes": 721}, "max_minutes must be 1..720"),
        ({"origins": []}, "origins needs at least 1 point"),
        (
            {"departure_time": "2026-09-15T17:30:00+01:00", "arrival_time": "2026-09-15T18:30:00+01:00"},
            "not both",
        ),
        ({"range_minutes": 241}, "range_minutes\n  Input should be less than or equal to 240"),
        ({"range_minutes": -1}, "range_minutes\n  Input should be greater than or equal to 0"),
        ({"walking_minutes": 0}, "walking_minutes\n  Input should be greater than or equal to 1"),
        ({"max_changes": -1}, "max_changes\n  Input should be greater than or equal to 0"),
        ({"snap_threshold_m": 0}, "snap_threshold_m\n  Input should be greater than or equal to 1"),
    ],
)
async def test_what_cannot_run_is_refused(tool, args, words):
    called = await tool(
        "travel_time_matrix", refused=True, **{"origins": points(1), "destinations": points(1), **args}
    )
    assert words in called.error


def test_check_matrices_counts_searches_and_refuses_past_each_cap():
    custom = JourneyOptions("driving", departure_time="2026-09-15T08:00:00+01:00").resolve()
    names, remedies = ("people", "sites"), {"people": "fewer people", "sites": "fewer sites"}
    assert check_matrices([(2, 2_000, custom)], names=names, remedies=remedies) == {"people": 2, "sites": 0}
    with pytest.raises(
        InputError,
        match="2,001 sites ride along each Custom search, which carries at most 2,000: fewer sites",
    ):
        check_matrices([(2, 2_001, custom)], names=names, remedies=remedies)
    # Pairs count across every matrix of the call, cut on the larger list.
    half = (10, MAX_PAIRS // 20, Timing(Search()))
    assert check_matrices([half, half], names=names, remedies=remedies)["people"] == 20
    with pytest.raises(InputError, match=r"1,000,010 pairs is past the 1,000,000 .*: fewer sites"):
        check_matrices([half, half, (1, 10, Timing(Search()))], names=names, remedies=remedies)


class ShortReach:
    """A matrix search that reaches only `near` destinations, and /routes for the rest."""

    def __init__(self, tt, near=(), route_s=18_000, fail=False, refuse=(), unrouted=()):
        self.routed: list = []

        async def time_filter(*, origins, destinations, travel_time_s, **kw):
            self.searched_s = travel_time_s
            return {o.id: {d.id: 9_000 for d in destinations if d.id in near} for o in origins}

        async def route_times(*, pairs, mode, search, refused):
            if fail:
                raise TravelTimeRequestError("TravelTime could not serve this request (HTTP 500).")
            self.routed.append((pairs, search))
            refused.update({(o.id, d.id): "not served there" for o, d in pairs if o.id in refuse})
            return {
                (o.id, d.id): (route_s, 400_000)
                for o, d in pairs
                if o.id not in refuse and d.id not in unrouted
            }

        tt.time_filter, tt.route_times = time_filter, route_times


WAREHOUSES = [{"lat": 53.46, "lng": -1.14, "name": "Doncaster"}, {"lat": 52.29, "lng": -1.15}]
PORTS = [
    {"lat": 51.95, "lng": 1.31, "name": "Felixstowe"},
    {"lat": 53.63, "lng": -0.19},
    {"lat": 50.9, "lng": -1.42},
]


async def test_past_240_minutes_the_far_pairs_are_measured_by_route_in_the_same_call(tool, tt):
    far = ShortReach(tt, near={"f2"})
    called = await tool(
        "travel_time_matrix", origins=WAREHOUSES, destinations=PORTS, max_minutes=360, properties=["distance"]
    )
    assert far.searched_s == 240 * 60
    ((pairs, search),) = far.routed
    assert sorted((o.id, d.id) for o, d in pairs) == [("o1", "f1"), ("o1", "f3"), ("o2", "f1"), ("o2", "f3")]
    assert search.departure_time is not None
    assert called.out["summary"]["reachable_pairs"] == 6
    pair = next(p for p in called.out["data"] if (p["origin"], p["destination"]) == ("o1", "f1"))
    assert (pair["seconds"], pair["distance_m"]) == (18_000, 400_000)
    assert (
        "4 pairs past 240 min, the longest a matrix search reaches, measured by route instead: "
        "4 within 360 min"
    ) in called.notes


async def test_a_routed_pair_past_the_budget_stays_unreachable_and_says_what_keeps_it(tool, tt):
    ShortReach(tt, route_s=400 * 60)
    called = await tool("travel_time_matrix", origins=WAREHOUSES[:1], destinations=PORTS[:1], max_minutes=300)
    assert called.out["summary"]["reachable_pairs"] == 0
    assert "1 longer, up to 400 min, left unreachable (max_minutes=400 keeps them)" in called.notes
    assert "no time for" not in called.notes


async def test_a_failed_route_fill_keeps_the_matrix_and_says_so(tool, tt):
    ShortReach(tt, near={"f2"}, fail=True)
    called = await tool("travel_time_matrix", origins=WAREHOUSES, destinations=PORTS, max_minutes=360)
    assert called.out["summary"]["reachable_pairs"] == 2
    (gap,) = called.out["missing"]
    assert gap["what"] == "4 pairs past 240 min" and "HTTP 500" in gap["why"]


async def test_route_keeps_the_pairs_it_can_serve_and_says_why_the_rest_have_no_time(tool, tt):
    ShortReach(tt, near={"f2"}, refuse={"o1"}, unrouted={"f3"})
    called = await tool("travel_time_matrix", origins=WAREHOUSES, destinations=PORTS, max_minutes=360)
    assert called.out["summary"]["reachable_pairs"] == 3
    assert "1 with no route within 720 min, the longest a route measures" in called.notes
    (gap,) = called.out["missing"]
    assert gap["what"] == "2 of the 4 pairs past 240 min" and "not served there" in gap["why"]


async def test_at_exactly_240_minutes_the_gaps_say_how_to_measure_them(tool, tt):
    far = ShortReach(tt, near={"f2"})
    called = await tool("travel_time_matrix", origins=WAREHOUSES, destinations=PORTS, max_minutes=240)
    assert not far.routed
    (hint,) = called.out["missing"]
    assert hint["what"] == "4 pairs" and "a larger max_minutes" in hint["how_to_get_it"]


@pytest.mark.parametrize(
    ("reached", "gaps"), [({"f2"}, ["1 of 2 origins", "2 pairs"]), ({"f1", "f2", "f3"}, ["1 of 2 origins"])]
)
async def test_at_240_minutes_a_refused_origins_pairs_are_not_counted_as_out_of_reach(
    tool, tt, reached, gaps
):
    async def time_filter(*, origins, destinations, rejected, **_):
        rejected["o1"] = False
        return {"o2": {d.id: 9_000 for d in destinations if d.id in reached}}

    tt.time_filter = time_filter
    called = await tool("travel_time_matrix", origins=WAREHOUSES, destinations=PORTS, max_minutes=240)
    assert called.out["summary"]["searched"] == "origin"
    assert [m["what"] for m in called.out["missing"]] == gaps


async def test_past_the_route_cap_the_rest_are_said_unreachable(tool, tt):
    far = ShortReach(tt)
    called = await tool("travel_time_matrix", origins=points(15), destinations=points(14), max_minutes=300)
    ((pairs, _),) = far.routed
    assert len(pairs) == 200 and called.out["summary"]["reachable_pairs"] == 200
    (gap,) = [m for m in called.out["missing"] if "past 240 min" in m["what"]]
    assert gap["what"] == "10 of the 210 pairs past 240 min" and "up to 200 a call" in gap["why"]


async def test_facility_to_demand_routes_leave_the_facility_and_land_origin_first(tool, tt):
    far = ShortReach(tt)
    called = await tool(
        "travel_time_matrix",
        origins=points(3),
        destinations=points(1),
        max_minutes=360,
        direction="facility-to-demand",
        departure_time="2026-09-14T08:00:00+01:00",
    )
    ((pairs, _),) = far.routed
    assert [(o.id, d.id) for o, d in pairs] == [("f1", "o1"), ("f1", "o2"), ("f1", "o3")]
    assert {(p["origin"], p["seconds"]) for p in called.out["data"]} == {
        ("o1", 18_000),
        ("o2", 18_000),
        ("o3", 18_000),
    }


async def test_a_point_with_no_road_is_named_and_one_from_a_further_road_is_flagged(tool, tt):
    async def time_filter(*, origins, destinations, rejected, rescued, **_):
        rejected["sea"] = False
        rescued.append("moor")
        return {o.id: {"moor": 600} for o in origins}

    tt.time_filter = time_filter
    called = await tool(
        "travel_time_matrix",
        origins=points(3, "o"),
        destinations=[
            {"lat": 53.47, "lng": -2.25, "id": "moor", "name": "Moor"},
            {"lat": 53.0, "lng": -4.8, "id": "sea", "name": "Offshore"},
        ],
    )
    out = called.out
    assert (out["summary"]["refused"], out["summary"]["rescued"]) == (["sea"], ["moor"])
    (missing,) = out["missing"]
    assert missing["what"] == "1 of 2 destinations" and "Offshore (sea)" in missing["why"]
    assert "Moor (moor): no driving road within 1,000 m" in called.notes and "optimistic" in called.notes
    # The refused search's pairs are said once, by the missing entry.
    assert "no time for" not in called.notes


@pytest.mark.parametrize(
    ("refused", "why", "how"),
    [
        (
            {"sea": True},
            "TravelTime doesn't serve driving searches at Offshore (sea): off its maps",
            "check the point is where it should be, or try another mode",
        ),
        (
            {"sea": True, "moor": False},
            "no driving road within 3,000 m of Moor (moor); TravelTime doesn't serve driving searches "
            "at Offshore (sea)",
            "check the point is where it should be, try another mode, or move it onto a road",
        ),
    ],
)
async def test_a_point_travel_time_does_not_serve_gets_no_road_advice(tool, tt, refused, why, how):
    async def time_filter(*, origins, destinations, rejected, **_):
        rejected.update(refused)
        return {o.id: {"moor": 600} for o in origins}

    tt.time_filter = time_filter
    called = await tool(
        "travel_time_matrix",
        origins=points(3, "o"),
        destinations=[
            {"lat": 53.47, "lng": -2.25, "id": "moor", "name": "Moor"},
            {"lat": 0.0, "lng": 0.0, "id": "sea", "name": "Offshore"},
        ],
    )
    (missing,) = called.out["missing"]
    assert missing["why"].startswith(why) and missing["how_to_get_it"] == how


@pytest.mark.parametrize(
    ("snap", "metres"),
    [({}, "3,000"), ({"snap_threshold_m": 200}, "200"), ({"snap_penalty": False}, "1,000")],
)
async def test_a_refused_point_names_the_snap_the_search_used(tool, tt, snap, metres):
    async def time_filter(*, origins, destinations, rejected, **_):
        rejected["sea"] = False
        return {}

    tt.time_filter = time_filter
    sea = {"lat": 53.0, "lng": -4.8, "id": "sea"}
    called = await tool("travel_time_matrix", origins=points(3), destinations=[sea], **snap)
    (missing,) = called.out["missing"]
    assert missing["why"].startswith(f"no driving road within {metres} m of sea")


async def test_a_repeat_is_measured_once_and_a_shared_id_elsewhere_gets_a_count(tool, app):
    boots = {"id": "boots", "lat": 51.5, "lng": -0.1}
    called = await tool(
        "travel_time_matrix",
        origins=points(1),
        destinations=[boots, boots, {**boots, "lat": 51.7}, {**boots, "weight": 5}],
    )
    assert called.out["summary"]["destinations"] == 3
    assert sorted(p["destination"] for p in called.out["data"]) == ["boots", "boots (2)", "boots (3)"]
    assert "destinations: 1 repeat of a point (same id, same place) measured once" in called.notes


@pytest.mark.parametrize(
    ("given", "ids"),
    [
        # A given id stays on its own point; the repeat takes a free one.
        (
            [("boots", 51.5), ("boots", 51.7), ("boots (2)", 51.9)],
            [(51.5, "boots"), (51.7, "boots (3)"), (51.9, "boots (2)")],
        ),
        # An unnamed point never merges with, or takes, a given positional-looking id.
        (
            [(None, 51.5), ("f1", 51.5), (None, 51.7), ("f3", 51.9)],
            [(51.5, "f1"), (51.5, "f1 (2)"), (51.7, "f3 (2)"), (51.9, "f3")],
        ),
    ],
)
def test_an_id_given_comes_back_on_its_own_point(given, ids):
    found, _ = side_points([Point(lat, -0.1, id=pid) for pid, lat in given], "f")
    assert sorted((p.lat, p.id) for p in found) == ids


class Detailed:
    """600 s every pair, with whatever properties were asked for."""

    def __init__(self, tt):
        async def time_filter(*, origins, destinations, properties, details, **kw):
            tt.searches.append({"properties": properties, **kw})
            for o in origins:
                for d in destinations:
                    detail = {}
                    if "distance" in properties:
                        detail["distance_m"] = 14_400
                    if "fares" in properties:
                        detail |= {"fares": {"single": 11.7}, "currency": "GBP"}
                    if "route" in properties:
                        detail["route"] = [
                            {"mode": "walk", "type": "road", "travel_time_s": 240, "distance_m": 300},
                            {
                                "mode": "rail_underground",
                                "type": "public_transport",
                                "travel_time_s": 360,
                                "distance_m": 0,
                                "line": "Northern",
                            },
                        ]
                    if detail:
                        details.setdefault(o.id, {})[d.id] = detail
            return {o.id: {d.id: 600 for d in destinations} for o in origins}

        tt.time_filter = time_filter


async def test_distance_on_core_rides_on_each_pair_and_the_nearest_table(tool, tt, app):
    Detailed(tt)
    called = await tool(
        "travel_time_matrix", origins=points(1), destinations=points(1), properties=["distance"]
    )
    assert called.out["data"][0]["distance_m"] == 14_400 and called.out["basis"]["tier"] == "core"
    nearest = app.store.require(called.out["ids"]["nearest_id"], Table)
    assert nearest.header[-1] == "distance_m" and nearest.rows[0][-1] == 14_400


async def test_fares_and_route_bring_a_clock_time_and_read_as_a_line(tool, tt):
    Detailed(tt)
    called = await tool(
        "travel_time_matrix",
        origins=points(1),
        destinations=points(1),
        mode="public_transport",
        properties=["fares", "route", "distance"],
    )
    pair = called.out["data"][0]
    assert (pair["fares"], pair["currency"]) == ({"single": 11.7}, "GBP")
    assert (pair["route"], pair["changes"]) == ("walk 4 min → rail underground Northern 6 min", 0)
    assert called.out["basis"]["time_chosen"] is True
    assert "properties=fares,route needs the Custom endpoint" in called.notes
    (unserved,) = called.out["missing"]
    assert unserved["what"] == "distance"


async def test_fares_not_priced_say_the_api_prices_the_uk_only(tool):
    called = await tool(
        "travel_time_matrix",
        origins=points(1),
        destinations=points(1),
        mode="public_transport",
        properties=["fares"],
    )
    assert [m["what"] for m in called.out["missing"]] == ["fares"]
    assert "UK public transport only" in called.out["missing"][0]["why"]


async def test_a_route_on_too_many_pairs_is_dropped_and_the_times_still_come(tool, tt):
    Detailed(tt)
    called = await tool(
        "travel_time_matrix", origins=points(2), destinations=points(1001), properties=["route"]
    )
    assert tt.searches[-1]["properties"] == () and called.out["basis"]["tier"] == "core"
    assert called.out["missing"][0]["what"] == "route"
    assert called.out["summary"]["pairs_inline"] is False and "data" not in called.out


def test_a_drive_broken_by_a_moments_walk_reads_as_one_drive_with_its_main_roads():
    parts = [
        {"mode": "car", "type": "road", "travel_time_s": 600, "distance_m": 9000, "road": "M1"},
        {"mode": "walk", "type": "road", "travel_time_s": 30, "distance_m": 20},
        {"mode": "car", "type": "road", "travel_time_s": 600, "distance_m": 1000, "road": "A64"},
        {"mode": "car", "type": "road", "travel_time_s": 60, "distance_m": 3000, "road": "M1"},
    ]
    assert route_summary(parts) == ("car 21 min via M1, A64", None)


def test_summaries_credit_each_point_its_nearest_and_compare_like_for_like():
    origins = [Point(0, 0, id="a", name="Ann"), Point(0, 0, id="b"), Point(0, 0, id="c"), Point(0, 0, id="d")]
    dests = [Point(0, 0, id="x", name="Leeds"), Point(0, 0, id="y")]
    times = {"a": {"x": 600, "y": 1200}, "b": {"x": 1500, "y": 300}, "c": {"x": 2400}}
    s = summarise(origins, dests, times, 2700)
    x, y = s.by_destination
    assert (x.nearest_for, x.reached, x.nearest, x.mean_s, x.worst_s) == (2, 3, "a", 1500, 2400)
    assert x.within == {15: 1, 30: 2, 45: 3} and s.ladder == (15, 30, 45)
    # a and b reach both; x's own mean also counts c.
    assert (s.common_origins, x.common_mean_s, y.common_mean_s) == (("a", "b"), 1050, 750)
    assert s.unreached_origins == ["d"] and s.unreached_destinations == []
    assert ladder(600) == (10,) and ladder(10_800)[-1] == 120


def test_a_point_nobody_reaches_leaves_the_like_for_like_comparison_to_the_rest():
    origins = [Point(0, 0, id="a"), Point(0, 0, id="b"), Point(0, 0, id="c")]
    dests = [Point(0, 0, id="x"), Point(0, 0, id="y"), Point(0, 0, id="z")]
    s = summarise(origins, dests, {"a": {"x": 600, "y": 300}, "b": {"x": 900}}, 3600)
    assert s.unreached_destinations == ["z"] and s.unreached_origins == ["c"]
    assert s.common_origins == ("a",)
    assert [d.common_mean_s for d in s.by_destination] == [600, 300, None]
    assert s.common_destinations == ("x",)
    assert [o.common_mean_s for o in s.by_origin] == [600, 900, None]
    # As many reach x as y, but not the same ones, so their means differ in who they cover.
    s = summarise(origins, dests[:2], {"a": {"x": 600}, "b": {"x": 600, "y": 300}, "c": {"y": 1200}}, 3600)
    assert [d.common_mean_s for d in s.by_destination] == [600, 300]


def test_a_tie_is_credited_where_the_point_itself_says_it_is_nearest():
    s = summarise(
        [Point(0, 0, id="o1"), Point(0, 0, id="o2")],
        [Point(0, 0, id="A"), Point(0, 0, id="B")],
        {"o1": {"B": 100}, "o2": {"B": 300, "A": 300}},
        600,
    )
    assert [o.nearest for o in s.by_origin] == ["B", "A"]
    assert [d.nearest_for for d in s.by_destination] == [1, 1]


def test_destinations_with_roles_are_summarised_among_their_own_role():
    s = summarise(
        [Point(0, 0, id="a"), Point(0, 0, id="b")],
        [Point(0, 0, id="f1"), Point(0, 0, id="c1")],
        {"a": {"f1": 900, "c1": 300}, "b": {"f1": 600}},
        1800,
        roles={"f1": "facility", "c1": "candidate"},
    )
    f1, c1 = s.by_destination
    # c1 is nearer for a, but a facility counts against facilities only.
    assert (f1.role, f1.nearest_for, c1.role, c1.nearest_for) == ("facility", 2, "candidate", 1)
    assert [o.nearest for o in s.by_origin] == ["f1", "f1"]


# --- the time-filter client ------------------------------------------------


def _answer(searches):
    """A /time-filter/fast response: 600 s from every search to every point."""
    return SimpleNamespace(
        results=[
            SimpleNamespace(
                search_id=s.id,
                locations=[
                    SimpleNamespace(id=loc, properties=SimpleNamespace(travel_time=600))
                    for loc in getattr(s, "arrival_location_ids", None) or s.departure_location_ids
                ],
            )
            for s in searches
        ]
    )


def _client(serve) -> TravelTimeClient:
    async def time_filter_fast(*, locations, arrival_searches):
        return serve(locations, arrival_searches.one_to_many or arrival_searches.many_to_one)

    tt = TravelTimeClient("app", "key", hpm=120)
    tt._client = SimpleNamespace(time_filter_fast=time_filter_fast)
    return tt


@pytest.mark.parametrize(
    ("origins", "destinations", "direction", "searched"),
    [
        (3, 5, "demand-to-facility", "o"),
        (5, 3, "demand-to-facility", "d"),
        (3, 5, "facility-to-demand", "o"),
        (5, 3, "facility-to-demand", "d"),
    ],
)
async def test_the_client_reads_origin_to_destination_whichever_side_it_searches(
    origins, destinations, direction, searched
):
    sent = []

    def serve(locations, searches):
        sent.extend(searches)
        return _answer(searches)

    tt = _client(serve)
    matrix = await tt.time_filter(
        origins=[MatrixPoint(id=f"o{i}", lat=51.5, lng=-0.1) for i in range(origins)],
        destinations=[MatrixPoint(id=f"d{i}", lat=51.6, lng=-0.2) for i in range(destinations)],
        mode="driving",
        travel_time_s=600,
        direction=direction,
    )
    assert {s.id[0] for s in sent} == {searched} and tt.hits == min(origins, destinations)
    assert matrix == {f"o{i}": {f"d{j}": 600 for j in range(destinations)} for i in range(origins)}


async def test_the_client_hides_own_ids_and_rescues_a_point_refused_at_the_default_snap():
    sent: list = []

    def serve(locations, searches):
        sent.append(([loc.id for loc in locations], [(s.id, s.snapping) for s in searches]))
        for s in searches:
            wide = s.snapping is not None and s.snapping.threshold == RESCUE_SNAP.threshold_m
            if s.id == "o2" or (s.id == "o1" and not wide):
                raise TravelTimeJsonError(
                    422,
                    "4",
                    "We couldn't start the search at the given point.",
                    "",
                    {"obj.arrival_searches.one_to_many.search_id": [s.id]},
                )
        return _answer(searches)

    tt = _client(serve)
    rejected: dict[str, bool] = {}
    rescued: list[str] = []
    matrix = await tt.time_filter(
        origins=[MatrixPoint(id=f"EMP-{i}", lat=51.5, lng=-0.1) for i in range(3)],
        destinations=[MatrixPoint(id=i, lat=51.6, lng=-0.2) for i in ("EMP-0", "HQ", "x", "y")],
        mode="driving",
        travel_time_s=600,
        rejected=rejected,
        rescue=RESCUE_SNAP,
        rescued=rescued,
    )
    # The API sees numbered stand-ins, unique across both sides.
    assert all(not i.startswith(("EMP", "HQ")) for ids, _ in sent for i in ids)
    assert (rescued, rejected) == (["EMP-1"], {"EMP-2": False})
    assert set(matrix) == {"EMP-0", "EMP-1"} and matrix["EMP-0"]["EMP-0"] == 600
    assert tt.hits == 2


async def test_the_client_sends_a_clock_time_to_custom_anchored_where_it_is():
    sent = []
    when = datetime(2026, 9, 15, 17, 30, tzinfo=UTC)

    async def time_filter(*, locations, departure_searches, arrival_searches):
        sent.append((departure_searches, arrival_searches))
        return SimpleNamespace(results=[])

    tt = TravelTimeClient("app", "key", hpm=120)
    tt._client = SimpleNamespace(time_filter=time_filter)
    await tt.time_filter(
        origins=[MatrixPoint(id=f"o{i}", lat=51.5, lng=-0.1) for i in range(30)],
        destinations=[MatrixPoint(id=f"d{i}", lat=51.6, lng=-0.2) for i in range(3)],
        mode="public_transport",
        travel_time_s=600,
        search=Search(arrival_time=when, range_width_s=1800),
    )
    assert all(not departing for departing, _ in sent)
    (search, *_) = sent[0][1]
    assert (search.arrival_time, search.range.width) == (when, 1800) and tt.hits == 3


async def test_matrix_and_route_searches_report_progress(monkeypatch):
    monkeypatch.setattr(pacing, "_sleep", lambda seconds: asyncio.sleep(0))

    def answered(searches):
        return SimpleNamespace(results=[SimpleNamespace(search_id=s.id, locations=[]) for s in searches])

    async def time_filter_fast(*, locations, arrival_searches):
        return answered(arrival_searches.one_to_many or arrival_searches.many_to_one)

    async def routes(*, locations, departure_searches, arrival_searches):
        return answered([*departure_searches, *arrival_searches])

    tt = TravelTimeClient("app", "key", hpm=600)
    tt._client = SimpleNamespace(time_filter_fast=time_filter_fast, routes=routes)
    a, b = MatrixPoint(id="a", lat=53.8, lng=-1.55), MatrixPoint(id="b", lat=53.9, lng=-1.1)
    at = Search(departure_time=datetime(2026, 10, 5, 8, tzinfo=UTC))
    for call, announced in (
        (tt.time_filter(origins=[a], destinations=[b], mode="driving", travel_time_s=600), True),
        (tt.route_times(pairs=[(a, b)], mode="driving", search=at, refused={}), True),
        # One search, with nothing to announce first.
        (tt.route(origin=a, destination=b, mode="driving", search=at), False),
    ):
        heard: list = []

        async def report(done, total, message, heard=heard):
            heard.append((done, total, message))

        with reporting_progress(report):
            await call
        assert heard[-1][:2] == (1, 1)
        assert (heard[0] == (0, 1, "Sending 1 TravelTime search")) is announced


async def test_a_call_run_again_ends_its_progress_at_its_total():
    heard: list = []

    async def report(done, total, message):
        heard.append((done, total))

    progress = pacing.Progress(report)
    progress.add(1)  # a search that failed the call
    progress.restart()
    progress.add(1)
    await progress.finish(1)
    assert heard[-1] == (1, 1)


async def test_a_rerun_past_customs_cap_names_no_setting_the_caller_left_out(tool, tt):
    async def core_refused(*, search: Search = Search(), **kwargs):
        raise CoreNotServed("not served", mode="driving", status_code=422)

    tt.time_filter = core_refused
    called = await tool("travel_time_matrix", refused=True, origins=points(1), destinations=points(2_500))
    assert called.error.endswith(
        "split the destinations across calls (on Custom as TravelTime has no typical-day driving "
        "search where a point is)."
    )


async def test_a_mode_with_no_core_search_where_it_searched_runs_again_on_custom(tool, tt, tmp_path):
    core = tt.time_filter

    async def custom_only(*, search: Search = Search(), **kwargs):
        if search.tier == "core":
            raise CoreNotServed("not served", mode="public_transport", status_code=422)
        return await core(search=search, **kwargs)

    tt.time_filter = custom_only
    homes = tmp_path / "homes.csv"
    homes.write_text("lat,lng\n53.8,-1.5\n", encoding="utf-8")
    called = await tool(
        "travel_time_matrix", origins=[{"file": str(homes)}], destinations=points(1), mode="public_transport"
    )
    assert called.out["data"][0]["seconds"] == 600
    assert called.notes.count("rows from homes.csv") == 1
    assert "a point where TravelTime has no typical-day public_transport search" in called.notes
    assert called.out["basis"]["tier"] == "custom"
