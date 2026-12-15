"""`network_adequacy`: one matrix for coverage, drop-out and each candidate's
lift, the side it searches, the uncovered worst first, and how its lists
trim to fit."""

from __future__ import annotations

import pytest

from traveltime_mcp.clients.traveltime import Search
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.timing import Timing
from traveltime_mcp.engine.adequacy import network_adequacy
from traveltime_mcp.results.records import Matrix

pytestmark = pytest.mark.usefixtures("friday_noon")

POINT = {"lat": 53.8, "lng": -1.5}


def times(tt, matrix):
    """`tt.time_filter` answers with `matrix` up to the search's travel time, counting its calls."""
    tt.calls = 0

    async def time_filter(*, origins, destinations, travel_time_s, **kw):
        tt.calls += 1
        tt.searches.append(kw)
        return {o.id: {d: s for d, s in matrix.get(o.id, {}).items() if s <= travel_time_s} for o in origins}

    tt.time_filter = time_filter


async def test_one_matrix_answers_coverage_dropout_and_each_candidates_lift(tool, tt, app):
    # m1, m2 covered by f1; m3 only by the candidate c1.
    times(tt, {"m1": {"f1": 300, "f2": 2000}, "m2": {"f1": 900, "f2": 2000}, "m3": {"c1": 600}})
    called = await tool(
        "network_adequacy",
        members=[POINT] * 3,
        facilities=[{**POINT, "name": "North"}, {**POINT, "name": "East"}],
        candidates=[{**POINT, "name": "New"}],
    )
    summary, data = called.out["summary"], called.out["data"]
    assert tt.calls == 1
    assert (summary["covered"], summary["uncovered"], summary["covered_pct"]) == (2, 1, 66.7)
    assert data["members_per_facility"] == [
        {"id": "f1", "name": "North", "members": 2},
        {"id": "f2", "name": "East", "members": 0},
    ]
    assert data["dropout"][0] == {"id": "f1", "name": "North", "members_lost": 2, "pct_drop": 66.7}
    assert data["candidates"] == [
        {"id": "c1", "name": "New", "newly_covered": 1, "within_reach": 1, "pct_gain": 33.3}
    ]
    # m3's nearest facility is past the 60-minute search, so it has no time.
    assert data["uncovered"] == [{"id": "m3"}]
    matrix = app.store.require(called.out["ids"]["matrix_id"], Matrix)
    assert matrix.roles == {"f1": "facility", "f2": "facility", "c1": "candidate"}
    assert (matrix.travel_time_s, matrix.searched_s) == (1800, 3600)
    assert called.text.startswith(
        "Network adequacy — 30 min driving standard: 66.7% covered (2 / 3 members), 2 facilities, "
        "1 candidates."
    )


async def test_analysis_picks_what_comes_back(tool):
    called = await tool(
        "network_adequacy", members=[POINT], facilities=[POINT], candidates=[POINT], analysis="coverage"
    )
    assert not {"dropout", "candidates"} & set(called.out["data"])


@pytest.mark.parametrize(("members", "side", "hits"), [(12, "provider", 11), (1, "member", 1)])
async def test_the_smaller_side_is_searched_and_billed(tool, members, side, hits):
    called = await tool(
        "network_adequacy", members=[POINT] * members, facilities=[POINT] * 10, candidates=[POINT]
    )
    assert (called.out["summary"]["searched_side"], called.out["basis"]["hits"]) == (side, hits)
    said = " ".join(called.out["basis"].get("notes", []))
    assert ("times are journeys arriving there" in said) is (side == "provider")


async def test_an_asked_arrival_time_carries_no_note_about_the_searched_side(tool):
    called = await tool(
        "network_adequacy",
        members=[POINT] * 12,
        facilities=[POINT] * 10,
        arrival_time="2026-09-15T09:00:00+01:00",
    )
    assert "journeys arriving there" not in " ".join(called.out["basis"]["notes"])


async def test_members_keep_their_own_ids_and_the_uncovered_come_worst_first(tool, tt):
    # m1 is covered; the rest are out, m50 to m52 past the 58-minute search.
    matrix = {"m1": {"f1": 60}, **{f"m{i}": {"f1": 1740 + 35 * i} for i in range(2, 53)}}
    times(tt, matrix)
    called = await tool(
        "network_adequacy",
        members=[{**POINT, "id": m} for m in matrix],
        facilities=[POINT],
        standard_minutes=29,
    )
    summary, rows = called.out["summary"], called.out["data"]["uncovered"]
    # 51 uncovered is past the 50 listed whole, so the worst 20 come.
    assert (summary["uncovered"], summary["uncovered_listed"], len(rows)) == (51, 20, 20)
    # Those with no time inside the search lead, then the furthest first.
    assert [r["id"] for r in rows[:5]] == ["m50", "m51", "m52", "m49", "m48"]
    assert rows[3] == {"id": "m49", "nearest": "f1", "nearest_name": "f1", "minutes": 57.6, "seconds": 3455}


async def test_a_member_just_past_the_standard_keeps_its_exact_seconds(tool, tt):
    times(tt, {"m1": {"f1": 1802}})
    called = await tool("network_adequacy", members=[{**POINT, "id": "m1"}], facilities=[POINT])
    assert (called.out["data"]["uncovered"][0]["minutes"], called.out["data"]["uncovered"][0]["seconds"]) == (
        30.0,
        1802,
    )


@pytest.mark.parametrize(
    ("unserved", "where"),
    [(False, "no road near it to search from"), (True, "TravelTime doesn't serve searches there")],
)
async def test_a_refused_point_is_named_with_why_and_one_from_a_further_road_flagged(
    tool, tt, unserved, where
):
    async def time_filter(*, origins, destinations, rejected, rescued, **_):
        rejected["m2"] = unserved
        rescued.append("m1")
        return {"m1": {"f1": 300}}

    tt.time_filter = time_filter
    members = [{**POINT, "id": "m1", "name": "Farm"}, {**POINT, "id": "m2"}]
    called = await tool("network_adequacy", members=members, facilities=[POINT] * 3)
    out = called.out
    assert (out["summary"]["refused"], out["summary"]["rescued"]) == (["m2"], ["m1"])
    (missing,) = out["missing"]
    assert missing["what"] == "1 of 2 members" and "they count as not covered" in missing["why"]
    assert out["data"]["uncovered"] == [{"id": "m2", "searched": False}]
    assert f"m2 ({where})" in called.text
    assert any(n.startswith("Farm (m1): no driving road within 1,000 m") for n in out["basis"]["notes"])


async def test_a_long_network_trims_its_facility_rows_to_fit_inline(tool, tt):
    n = 900
    times(tt, {f"m{i}": {f"f{i}": 300} for i in range(1, n + 1)})
    spread = [{"lat": 51.5 + i / 10_000, "lng": -0.1} for i in range(n)]
    called = await tool("network_adequacy", members=spread, facilities=spread, analysis="dropout")
    out = called.out
    assert out["summary"]["covered"] == n and out["summary"]["rows_inline"] is False
    assert 0 < len(out["data"]["members_per_facility"]) < n and len(out["data"]["dropout"]) < n


async def test_a_run_past_fifteen_minutes_of_searching_waits_for_long_run(tool):
    # A departure time searches from every member: 1,801 searches at 120 a minute.
    args = {"members": [POINT] * 1_801, "facilities": [POINT], "departure_time": "2026-09-15T08:00:00+01:00"}
    called = await tool("network_adequacy", refused=True, **args)
    assert "searching from the members takes 1,801 searches" in called.error
    assert "split the members across calls" in called.error and "`long_run: true`" in called.error
    assert "swap `departure_time` for `arrival_time`" in called.error
    passed = await tool("network_adequacy", **args, long_run=True)
    assert passed.out["basis"]["hits"] == 1_801


@pytest.mark.parametrize(
    ("args", "words"),
    [
        ({"standard_minutes": 241}, "standard_minutes must be 1..240"),
        ({"facilities": []}, "facilities needs at least 1 point"),
    ],
)
async def test_what_cannot_run_is_refused(tool, args, words):
    args = {"members": [POINT], "facilities": [POINT], **args}
    called = await tool("network_adequacy", refused=True, **args)
    assert words in called.error


async def test_library_settings_reach_the_search(tool, tt):
    await tool(
        "network_adequacy",
        members=[POINT],
        facilities=[POINT],
        mode="train",
        max_changes=0,
        snap_threshold_m=2000,
    )
    search = tt.searches[-1]["search"]
    assert (tt.searches[-1]["mode"], search.journey.max_changes) == ("train", 0)
    assert search.snap.threshold_m == 2000
    assert search.departure_time is not None and tt.searches[-1]["rescue"] is None
    await tool("network_adequacy", members=[POINT], facilities=[POINT], avoid_roads=["toll"])
    assert tt.searches[-1]["search"].journey.avoid_roads == ("toll",)


async def test_members_break_down_by_county(tt):
    async def time_filter(*, origins, destinations, **_):
        return {"a1": {"f": 60}, "a2": {"f": 60}}

    tt.time_filter = time_filter
    members = [Point(0, 0, id=i, extra={"county": c}) for i, c in (("a1", "A"), ("a2", "A"), ("b1", "B"))]
    found = await network_adequacy(
        tt, members, [Point(0, 0, id="f")], [], mode="driving", timing=Timing(Search()), standard_s=600
    )
    assert found.by_county(members) == {"A": (2, 2), "B": (0, 1)}
