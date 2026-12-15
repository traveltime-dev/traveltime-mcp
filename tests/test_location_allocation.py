"""`location_allocation` over a stored matrix: what it chooses, the margins it
reads off the same matrix, the capacity and pull each destination brings,
and the settings it refuses."""

from __future__ import annotations

import pytest

from traveltime_mcp.core.points import Point
from traveltime_mcp.results.records import Matrix, Run

# 3 demand x 3 facilities; the p-median p=2 optimum is {f1, f2} (cost 30000).
TIMES = {
    "o1": {"f1": 100, "f2": 500, "f3": 900},
    "o2": {"f1": 500, "f2": 100, "f3": 900},
    "o3": {"f1": 200, "f2": 900, "f3": 150},
}
WEIGHTS = {"o1": 100.0, "o2": 80.0, "o3": 60.0}


def stored(app, times=TIMES, *, travel_time_s=3600, weights=WEIGHTS, **destination) -> str:
    """A matrix over `times`; `destination` maps an id to its Point fields."""
    ids = list(dict.fromkeys(f for row in times.values() for f in row))
    return app.store.put(
        Matrix(
            origins=tuple(Point(0, 0, id=o, weight=weights.get(o)) for o in times),
            destinations=tuple(Point(0, 0, id=f, **destination.get(f, {})) for f in ids),
            times=times,
            modes=("driving",),
            travel_time_s=travel_time_s,
        ),
        "matrix",
    )


async def test_a_p_median_chooses_the_optimum_and_prices_its_margins_in_travel(tool, app):
    matrix_id = stored(app, f1={"name": "Nero"})
    called = await tool("location_allocation", matrix_id=matrix_id, facility_count=2)
    summary, data = called.out["summary"], called.out["data"]
    assert summary["facilities_chosen"] == ["f1", "f2"]
    assert (summary["allocated_weight"], summary["objective"]) == (240, 500)  # 30000 weight × s
    assert summary["objective_label"].endswith("in weight × minutes")
    assert {a["demand"]: a["facility"] for a in data["assignments"]} == {"o1": "f1", "o2": "f2", "o3": "f1"}
    # o1 (100) to f2 adds 400 s, o3 (60) to f2 adds 700 s; o2 (80) to f1 adds 400 s.
    rows = {f["id"]: f for f in data["facilities"]}
    assert rows["f1"]["weighted_cost"] == round((100 * 100 + 60 * 200) / 60, 4)
    assert rows["f1"]["extra_travel_if_dropped"] == round((100 * 400 + 60 * 700) / 60, 4)
    assert rows["f2"]["extra_travel_if_dropped"] == round(80 * 400 / 60, 4)
    # f3 is 50 s nearer o3 than f1.
    assert summary["next_best"] == {"id": "f3", "reaches": 0.0, "saves": 50.0}
    assert called.out["basis"] == {"hits": 0, "notes": []}
    run = app.store.require(called.out["ids"]["run_id"], Run)
    assert (run.matrix_id, run.solution.chosen_facility_ids) == (matrix_id, ["f1", "f2"])
    assert called.text.splitlines()[:2] == [
        "Location allocation (p-median) — chosen facilities (2): `f1` (Nero), `f2`.",
        "Allocated weight: 240.0 / 240.0.",
    ]


async def test_a_transformed_objective_does_not_read_as_seconds(tool, app):
    called = await tool("location_allocation", matrix_id=stored(app), facility_count=2, decay_kind="power")
    assert "not seconds" in called.out["summary"]["objective_label"]


async def test_on_an_adequacy_matrix_the_standard_is_the_cutoff_and_coverage_leads(tool, app):
    matrix_id = stored(app, travel_time_s=300, weights={})
    called = await tool("location_allocation", matrix_id=matrix_id, problem_type="max-coverage")
    summary = called.out["summary"]
    # Within 300 s f1 covers o1 and o3; o2 is unserved, and only f2 reaches it.
    assert (summary["allocated_weight"], summary["total_demand_weight"]) == (2, 3)
    assert summary["cutoff_minutes"] == 5
    assert summary["next_best"] == {"id": "f2", "reaches": 1.0, "saves": 0.0}
    (f1,) = called.out["data"]["facilities"]
    assert f1["lost_if_dropped"] == 2.0 and "extra_travel_if_dropped" not in f1
    assert called.out["data"]["unallocated_demand_ids"] == ["o2"]


async def test_a_competitor_is_never_the_next_best_and_travel_alone_is_no_coverage_gain(tool, app):
    matrix_id = stored(app)
    rivals = await tool("location_allocation", matrix_id=matrix_id, facility_count=2, competitor_ids=["f3"])
    assert "next_best" not in rivals.out["summary"]
    coverage = await tool(
        "location_allocation", matrix_id=matrix_id, problem_type="max-coverage", facility_count=2
    )
    assert "next_best" not in coverage.out["summary"]


async def test_a_destinations_own_capacity_reaches_the_solver(tool, app):
    times = {"o1": {"f1": 100, "f2": 900}, "o2": {"f1": 100, "f2": 900}}
    # f1 holds one point, so the other overflows to f2; without it, f1 takes both.
    capped = stored(app, times, weights={}, f1={"capacity": 1})
    called = await tool("location_allocation", matrix_id=capped, problem_type="capacitated", facility_count=2)
    assert {a["demand"]: a["facility"] for a in called.out["data"]["assignments"]} == {"o1": "f1", "o2": "f2"}
    rows = {f["id"]: f["capacity_used_pct"] for f in called.out["data"]["facilities"]}
    assert rows == {"f1": 100.0, "f2": 0.1}
    open_ = await tool(
        "location_allocation",
        matrix_id=stored(app, times, weights={}),
        problem_type="capacitated",
        facility_count=2,
    )
    assert {a["facility"] for a in open_.out["data"]["assignments"]} == {"f1"}


async def test_market_share_splits_by_pull_with_a_one_minute_floor(tool, app):
    times = {"o1": {"mine": 10, "rival": 30}}
    matrix_id = stored(app, times, weights={}, mine={"attractiveness": 3}, rival={"weight": 1})
    called = await tool(
        "location_allocation",
        matrix_id=matrix_id,
        problem_type="market-share",
        competitor_ids=["rival"],
        decay_kind="power",
    )
    # Both are under a minute away, so only their pull tells them apart: 3 to 1.
    assert called.out["summary"]["captured_share_pct"] == 75.0


async def test_past_twenty_assignments_they_stay_in_the_stored_run(tool, app):
    matrix_id = stored(app, {f"o{i}": {"f1": 60} for i in range(21)}, travel_time_s=600, weights={})
    called = await tool("location_allocation", matrix_id=matrix_id)
    assert called.out["summary"]["allocation_inline"] is False and "assignments" not in called.out["data"]


async def test_a_count_past_what_can_be_chosen_opens_everything_and_says_so(tool, app):
    called = await tool("location_allocation", matrix_id=stored(app), facility_count=5)
    assert called.out["summary"]["facilities_chosen"] == ["f1", "f2", "f3"]
    assert "`facility_count` 5 is more than the 3 destinations" in called.out["basis"]["notes"][0]


async def test_a_chosen_candidate_that_serves_nobody_is_named(tool, app):
    times = {"o1": {"f1": 100, "f2": 900}, "o2": {"f1": 100, "f2": 900}}
    matrix_id = stored(app, times, travel_time_s=300, weights={})
    called = await tool(
        "location_allocation",
        matrix_id=matrix_id,
        problem_type="max-coverage",
        facility_count=2,
        required_ids=["f1"],
    )
    assert called.out["summary"]["facilities_chosen"] == ["f1", "f2"]
    assert called.out["basis"]["notes"] == [
        "`f2` serves no demand within 5 min: 0 of the 1 chosen candidates serve anyone, "
        "so `facility_count` 1 gives the same result"
    ]


async def test_chosen_candidates_that_all_serve_nobody_suggest_no_count(tool, app):
    times = {"o1": {"f1": 900, "f2": 900}}
    matrix_id = stored(app, times, travel_time_s=300, weights={})
    called = await tool(
        "location_allocation", matrix_id=matrix_id, problem_type="max-coverage", facility_count=1
    )
    (chosen,) = called.out["summary"]["facilities_chosen"]
    assert called.out["basis"]["notes"] == [
        f"`{chosen}` serves no demand within 5 min: 0 of the 1 chosen candidates serve anyone"
    ]


async def test_min_facilities_says_when_some_demand_no_site_reaches(tool, app):
    # o5 has no weight, so the fewest facilities need not reach it.
    times = {**TIMES, "o4": {"f1": 900, "f2": 900, "f3": 900}, "o5": {"f1": 900, "f2": 900, "f3": 100}}
    matrix_id = stored(app, times, travel_time_s=300, weights={"o5": 0.0})
    called = await tool("location_allocation", matrix_id=matrix_id, problem_type="min-facilities")
    assert called.out["summary"]["unallocated_demand_points"] == 2
    assert called.out["basis"]["notes"] == [
        "1 demand point is beyond 5 min from every site, so covering everyone is impossible; "
        "these are the fewest facilities covering all reachable demand"
    ]


@pytest.mark.parametrize(
    ("args", "words"),
    [
        (
            {"required_ids": ["f9"]},
            "No destination in `{id}` matches 'f9'. Its destination ids are: `f1`, `f2`, `f3`.",
        ),
        ({"facility_count": 0}, "facility_count must be at least 1."),
        ({"required_ids": ["f1", "f2"]}, "2 required_ids is more than facility_count 1"),
        ({"competitor_ids": ["f1", "f2", "f3"]}, "Every destination of `{id}` is a competitor"),
        ({"decay_kind": "power", "decay_beta": 0}, "decay_beta must be above 0 for power decay"),
        ({"problem_type": "target-share"}, "target-share needs target_share_pct"),
        ({"problem_type": "target-share", "target_share_pct": 120}, "above 0 and at most 100"),
    ],
)
async def test_settings_that_cannot_run_are_refused(tool, app, args, words):
    matrix_id = stored(app)
    called = await tool("location_allocation", refused=True, matrix_id=matrix_id, **args)
    assert words.format(id=matrix_id) in called.error


async def test_a_negative_weight_is_refused(tool, app):
    called = await tool("location_allocation", refused=True, matrix_id=stored(app, weights={"o2": -5.0}))
    assert "`o2` (-5)" in called.error


async def test_a_matrix_measured_by_the_tool_feeds_it(tool):
    measured = await tool(
        "travel_time_matrix",
        origins=[{"lat": 53.8, "lng": -1.5, "weight": 4}],
        destinations=[{"lat": 53.81, "lng": -1.5}, {"lat": 53.82, "lng": -1.5}],
    )
    called = await tool("location_allocation", matrix_id=measured.out["ids"]["matrix_id"])
    assert called.out["summary"]["allocated_weight"] == 4


async def test_an_adequacy_matrix_keeps_its_existing_facilities_open_unless_told(tool, app):
    # Within 300 s: f1 reaches o1, f2 reaches o2, candidate f3 reaches o1 and o3.
    times = {
        "o1": {"f1": 100, "f2": 900, "f3": 100},
        "o2": {"f1": 900, "f2": 100, "f3": 900},
        "o3": {"f1": 900, "f2": 900, "f3": 100},
    }
    matrix = app.store.require(stored(app, times, travel_time_s=300, weights={}), Matrix)
    adequacy = app.store.put(
        matrix.model_copy(update={"roles": {"f1": "facility", "f2": "facility", "f3": "candidate"}}),
        "adequacy",
    )
    called = await tool(
        "location_allocation", matrix_id=adequacy, problem_type="max-coverage", facility_count=3
    )
    assert sorted(called.out["summary"]["facilities_chosen"]) == ["f1", "f2", "f3"]
    kinds = {f["id"]: f["kind"] for f in called.out["data"]["facilities"]}
    assert kinds == {"f1": "existing", "f2": "existing", "f3": "candidate"}
    assert called.out["basis"]["notes"] == [
        "kept the 2 existing facilities open as `required_ids`; `facility_count` counts "
        "them, leaving room for 1 new site; pass `required_ids=[]` to let them close"
    ]
    # Free to close one, the best two swap f1 for the candidate.
    free = await tool(
        "location_allocation",
        matrix_id=adequacy,
        problem_type="max-coverage",
        facility_count=2,
        required_ids=[],
    )
    assert sorted(free.out["summary"]["facilities_chosen"]) == ["f2", "f3"]
    # A site named a rival stays one, in the reply and in the run's sites sheet.
    rivals = await tool(
        "location_allocation",
        matrix_id=adequacy,
        problem_type="market-share",
        facility_count=2,
        competitor_ids=["f2"],
    )
    assert {f["id"]: f["kind"] for f in rivals.out["data"]["facilities"]}["f2"] == "competitor"
    run = app.store.require(rivals.out["ids"]["run_id"], Run)
    (sites,) = run.extra_sheets(app.store)
    kind = sites.header.index("kind")
    assert {r[0]: r[kind] for r in sites.rows} == {"f1": "existing", "f2": "competitor", "f3": "candidate"}
    too_few = await tool(
        "location_allocation", refused=True, matrix_id=adequacy, problem_type="max-coverage", facility_count=1
    )
    assert f"`{adequacy}` has 2 existing facilities, kept open, and facility_count is 1" in too_few.error
