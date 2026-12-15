"""Tests for ``core/solve.py``."""

from __future__ import annotations

from dataclasses import replace

from solver_fixture import (
    canonical_demand,
    canonical_facilities,
    canonical_matrix,
)

from traveltime_mcp.core.allocate import (
    allocate_attendance,
    allocate_capacitated,
    allocate_huff,
    allocate_nearest,
    build_gravity_matrix,
)
from traveltime_mcp.core.matrix import build_cost_matrix
from traveltime_mcp.core.solve import solve
from traveltime_mcp.core.solver_types import (
    Diagnostics,
    FacilityInput,
    ImpedanceTransform,
    Solution,
    SolverProblem,
)

LINEAR = ImpedanceTransform("linear")


def combinations(pool: list[int], k: int) -> list[list[int]]:
    if k == 0:
        return [[]]
    if len(pool) < k:
        return []
    head, rest = pool[0], pool[1:]
    return [[head, *c] for c in combinations(rest, k - 1)] + combinations(rest, k)


# --- p-median ----------------------------------------------------
def test_minimize_impedance_matches_brute_force():
    solution = solve(
        SolverProblem(type="p-median", p=2, transform=LINEAR),
        canonical_facilities(),
        canonical_demand(),
        canonical_matrix(),
    )
    cm = build_cost_matrix(canonical_matrix(), canonical_demand(), canonical_facilities(), None)
    best_uncovered = float("inf")
    best_cost = float("inf")
    for subset in combinations([0, 1, 2, 3, 4], 2):
        a = allocate_nearest(cm, subset, LINEAR)
        uncov = sum(cm.weights[i] for i in a.unallocated)
        if uncov < best_uncovered or (uncov == best_uncovered and a.weighted_cost < best_cost):
            best_uncovered = uncov
            best_cost = a.weighted_cost
    assert best_uncovered == 0
    assert best_cost == 153000  # {a, c}, hand-computed
    assert solution.chosen_facility_ids == ["a", "c"]
    assert solution.objective == 153000
    assert solution.unallocated_demand_ids == []
    assert solution.totals.total_demand_weight == 310
    assert solution.totals.allocated_weight == 310
    assert solution.totals.captured_share_pct is None
    assert solution.totals.target_met is None
    assert len(solution.allocations) == 6
    assert solution.diagnostics.restarts == 4


def test_minimize_impedance_applies_transform_to_objective():
    solution = solve(
        SolverProblem(type="p-median", p=2, transform=ImpedanceTransform("power", 2)),
        canonical_facilities(),
        canonical_demand(),
        canonical_matrix(),
    )
    cm = build_cost_matrix(canonical_matrix(), canonical_demand(), canonical_facilities(), None)
    chosen = [cm.facility_ids.index(id_) for id_ in solution.chosen_facility_ids]
    assert (
        abs(solution.objective - allocate_nearest(cm, chosen, ImpedanceTransform("power", 2)).weighted_cost)
        < 0.5e-6
    )


# --- max-coverage -----------------------------------------------------
def test_maximize_coverage_matches_brute_force():
    solution = solve(
        SolverProblem(type="max-coverage", p=2, cutoff_sec=900),
        canonical_facilities(),
        canonical_demand(),
        canonical_matrix(),
    )
    cm = build_cost_matrix(canonical_matrix(), canonical_demand(), canonical_facilities(), 900)
    best = max(allocate_nearest(cm, s, LINEAR).covered_weight for s in combinations([0, 1, 2, 3, 4], 2))
    assert best == 310
    assert solution.objective == 310
    # Full coverage ties between {b,e} and {c,e}; the eps edit breaks toward the
    # lower weighted travel time = {b,e} (186000 < 216000).
    assert solution.chosen_facility_ids == ["b", "e"]
    assert solution.unallocated_demand_ids == []


def test_maximize_coverage_reports_uncovered():
    solution = solve(
        SolverProblem(type="max-coverage", p=2, cutoff_sec=600),
        canonical_facilities(),
        canonical_demand(),
        canonical_matrix(),
    )
    cm = build_cost_matrix(canonical_matrix(), canonical_demand(), canonical_facilities(), 600)
    best = max(allocate_nearest(cm, s, LINEAR).covered_weight for s in combinations([0, 1, 2, 3, 4], 2))
    assert solution.objective == best
    assert best == 280  # {a|b} (180) + {c|d} (100); d5/d6 need e
    assert solution.unallocated_demand_ids == ["d5", "d6"]


# --- capacitated -----------------------------------------
def test_capacitated_matches_brute_force():
    solution = solve(
        SolverProblem(
            type="capacitated",
            p=2,
            cutoff_sec=900,
            default_capacity=150,
        ),
        canonical_facilities(),
        canonical_demand(),
        canonical_matrix(),
    )
    cm = build_cost_matrix(canonical_matrix(), canonical_demand(), canonical_facilities(), 900)
    capacities = [150.0, 150.0, 150.0, 150.0, 150.0]
    best = max(
        allocate_capacitated(cm, s, capacities).covered_weight for s in combinations([0, 1, 2, 3, 4], 2)
    )
    assert solution.objective == best
    for stat in solution.facility_stats:
        assert stat.capacity_used_pct is not None
        assert stat.capacity_used_pct <= 100


def test_capacitated_honours_per_facility_capacity():
    facilities = [
        FacilityInput(id=f.id, kind=f.kind, capacity=100) if f.id == "a" else f
        for f in canonical_facilities()
    ]
    solution = solve(
        SolverProblem(
            type="capacitated",
            p=5,
            cutoff_sec=900,
            default_capacity=1000,
        ),
        facilities,
        canonical_demand(),
        canonical_matrix(),
    )
    a_stat = next(s for s in solution.facility_stats if s.facility_id == "a")
    assert a_stat.demand_weight <= 100


# --- attendance ---------------------------------------------------
def test_attendance_matches_brute_force():
    solution = solve(
        SolverProblem(type="attendance", p=2, cutoff_sec=1200, transform=LINEAR),
        canonical_facilities(),
        canonical_demand(),
        canonical_matrix(),
    )
    cm = build_cost_matrix(canonical_matrix(), canonical_demand(), canonical_facilities(), 1200)
    best = max(
        allocate_attendance(cm, s, LINEAR, 1200).covered_weight for s in combinations([0, 1, 2, 3, 4], 2)
    )
    assert abs(solution.objective - best) < 0.5e-6
    weight_by_id = {d.id: d.weight for d in canonical_demand()}
    for row in solution.allocations:
        assert row.weight_allocated < weight_by_id[row.demand_id]
    assert abs(solution.totals.allocated_weight - best) < 0.5e-6


# --- min-facilities ---------------------------------
def test_min_facilities_returns_minimal_p():
    solution = solve(
        SolverProblem(type="min-facilities", cutoff_sec=600),
        canonical_facilities(),
        canonical_demand(),
        canonical_matrix(),
    )
    cm = build_cost_matrix(canonical_matrix(), canonical_demand(), canonical_facilities(), 600)
    ceiling = allocate_nearest(cm, [0, 1, 2, 3, 4], LINEAR).covered_weight
    assert ceiling == 310
    assert solution.objective == 310
    solver_p = len(solution.chosen_facility_ids)
    for p in range(1, solver_p):
        best = max(allocate_nearest(cm, s, LINEAR).covered_weight for s in combinations([0, 1, 2, 3, 4], p))
        assert best < ceiling
    assert solver_p == 3  # {a|b, c|d, e}
    assert "e" in solution.chosen_facility_ids


def test_min_facilities_unlimited_cutoff():
    solution = solve(
        SolverProblem(type="min-facilities", cutoff_sec=100000),
        canonical_facilities(),
        canonical_demand(),
        canonical_matrix(),
    )
    assert len(solution.chosen_facility_ids) >= 1
    cm = build_cost_matrix(canonical_matrix(), canonical_demand(), canonical_facilities(), 100000)
    p1_best = max(allocate_nearest(cm, s, LINEAR).covered_weight for s in combinations([0, 1, 2, 3, 4], 1))
    expect_minimal = 1 if p1_best == 310 else 2
    assert len(solution.chosen_facility_ids) == expect_minimal


# Canonical facilities with `a` playing the competitor.
MARKET_FACILITIES = [
    FacilityInput(id="a", kind="competitor"),
    FacilityInput(id="b", kind="candidate"),
    FacilityInput(id="c", kind="candidate"),
    FacilityInput(id="d", kind="candidate"),
    FacilityInput(id="e", kind="candidate"),
]


# --- market-share -------------------------------------------------
def test_market_share_matches_brute_force():
    transform = ImpedanceTransform("power", 2)
    solution = solve(
        SolverProblem(type="market-share", p=2, cutoff_sec=1500, transform=transform),
        MARKET_FACILITIES,
        canonical_demand(),
        canonical_matrix(),
    )
    cm = build_cost_matrix(canonical_matrix(), canonical_demand(), MARKET_FACILITIES, 1500)
    grav = build_gravity_matrix(cm, [1, 1, 1, 1, 1], transform)
    best = max(allocate_huff(cm, s, [0], grav).captured for s in combinations([1, 2, 3, 4], 2))
    assert abs(solution.objective - best) < 0.5e-6
    assert "a" not in solution.chosen_facility_ids
    assert solution.totals.captured_share_pct > 0
    assert solution.totals.captured_share_pct < 100
    comp_stat = next(s for s in solution.facility_stats if s.facility_id == "a")
    assert comp_stat.chosen is False
    assert comp_stat.kind == "competitor"
    assert comp_stat.demand_weight > 0
    assert any(r.facility_id == "a" for r in solution.allocations)


# --- target-share ---------------------------------------------------
def _market_cm():
    cm = build_cost_matrix(canonical_matrix(), canonical_demand(), MARKET_FACILITIES, 1500)
    grav = build_gravity_matrix(cm, [1, 1, 1, 1, 1], LINEAR)
    return cm, grav


def _best_share_for(cm, grav, p: int) -> float:
    return max(allocate_huff(cm, s, [0], grav).captured_share_pct for s in combinations([1, 2, 3, 4], p))


def test_target_share_opens_minimal_facilities():
    cm, grav = _market_cm()
    share1 = _best_share_for(cm, grav, 1)
    share2 = _best_share_for(cm, grav, 2)
    assert share2 > share1
    target = (share1 + share2) / 2  # reachable at p=2, not at p=1
    solution = solve(
        SolverProblem(
            type="target-share",
            target_share_pct=target,
            cutoff_sec=1500,
            transform=LINEAR,
        ),
        MARKET_FACILITIES,
        canonical_demand(),
        canonical_matrix(),
    )
    assert len(solution.chosen_facility_ids) == 2
    assert solution.totals.target_met is True
    assert solution.totals.captured_share_pct >= target


def test_target_share_reports_target_met_false_when_impossible():
    cm, grav = _market_cm()
    all_share = allocate_huff(cm, [1, 2, 3, 4], [0], grav).captured_share_pct
    assert all_share < 99.9
    solution = solve(
        SolverProblem(
            type="target-share",
            target_share_pct=99.9,
            cutoff_sec=1500,
            transform=LINEAR,
        ),
        MARKET_FACILITIES,
        canonical_demand(),
        canonical_matrix(),
    )
    assert solution.totals.target_met is False
    assert solution.chosen_facility_ids == ["b", "c", "d", "e"]
    assert abs(solution.totals.captured_share_pct - all_share) < 0.5e-6


# --- validation and edge cases ---------------------------------------------
OK_PROBLEM = SolverProblem(type="p-median", p=2, transform=LINEAR)


def test_strips_competitors_for_non_market():
    solution = solve(OK_PROBLEM, MARKET_FACILITIES, canonical_demand(), canonical_matrix())
    assert "a" not in solution.chosen_facility_ids
    assert all(s.facility_id != "a" for s in solution.facility_stats)
    assert all(r.facility_id != "a" for r in solution.allocations)


def test_clamps_p_to_selectable():
    solution = solve(
        SolverProblem(type="p-median", p=10, transform=LINEAR),
        canonical_facilities(),
        canonical_demand(),
        canonical_matrix(),
    )
    assert solution.chosen_facility_ids == ["a", "b", "c", "d", "e"]


def test_short_circuits_when_required_equals_p():
    facilities = canonical_facilities()
    facilities[0] = replace(facilities[0], kind="required")
    facilities[2] = replace(facilities[2], kind="required")
    solution = solve(
        SolverProblem(type="p-median", p=2, transform=LINEAR),
        facilities,
        canonical_demand(),
        canonical_matrix(),
    )
    assert solution.chosen_facility_ids == ["a", "c"]
    assert solution.diagnostics == Diagnostics(restarts=0, passes=0, swaps_applied=0)


def test_always_includes_required():
    facilities = canonical_facilities()
    facilities[4] = replace(facilities[4], kind="required")  # e is a poor p-median pick, must stay
    solution = solve(OK_PROBLEM, facilities, canonical_demand(), canonical_matrix())
    assert "e" in solution.chosen_facility_ids
    assert len(solution.chosen_facility_ids) == 2


def test_deterministic():
    def run() -> Solution:
        return solve(
            SolverProblem(type="market-share", p=2, cutoff_sec=1500, transform=LINEAR),
            MARKET_FACILITIES,
            canonical_demand(),
            canonical_matrix(),
        )

    a = run()
    b = run()
    assert a == b
    assert a.diagnostics.restarts == 4


def test_sorts_allocation_rows_by_demand():
    solution = solve(OK_PROBLEM, canonical_facilities(), canonical_demand(), canonical_matrix())
    order = [int(r.demand_id[1:]) for r in solution.allocations]
    assert order == sorted(order)
