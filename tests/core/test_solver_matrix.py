"""Tests for ``core/matrix.py``."""

from __future__ import annotations

from solver_fixture import (
    canonical_demand,
    canonical_facilities,
    canonical_matrix,
    matrix_from_table,
)

from traveltime_mcp.core.matrix import UNREACHABLE, CostMatrix, build_cost_matrix
from traveltime_mcp.core.solver_types import DemandInput, FacilityInput


def cost_at(cm: CostMatrix, i: int, j: int) -> int:
    return cm.cost[i * cm.m + j]


def test_converts_travel_matrix_to_dense_with_unreachable():
    cm = build_cost_matrix(canonical_matrix(), canonical_demand(), canonical_facilities(), None)
    assert cm.n == 6
    assert cm.m == 5
    assert cost_at(cm, 0, 0) == 300  # d1 -> a
    assert cost_at(cm, 0, 3) == UNREACHABLE  # d1 -> d absent
    assert cost_at(cm, 1, 4) == UNREACHABLE  # d2 -> e absent
    assert cost_at(cm, 5, 2) == UNREACHABLE  # d6 -> c absent
    assert cost_at(cm, 5, 4) == 600  # d6 -> e
    assert cm.weights == [100, 80, 60, 40, 20, 10]


def test_bakes_global_cutoff():
    cm = build_cost_matrix(canonical_matrix(), canonical_demand(), canonical_facilities(), 900)
    assert cost_at(cm, 0, 2) == UNREACHABLE  # d1 -> c = 1200 > 900
    assert cost_at(cm, 0, 4) == 900  # exactly at the cutoff stays reachable
    assert cost_at(cm, 5, 0) == UNREACHABLE  # d6 -> a = 1500


def test_no_cutoff_everything_present_is_reachable():
    cm = build_cost_matrix(canonical_matrix(), canonical_demand(), canonical_facilities(), None)
    assert cost_at(cm, 2, 4) == 1500


def test_builds_ascending_reach_lists():
    cm = build_cost_matrix(canonical_matrix(), canonical_demand(), canonical_facilities(), None)
    assert cm.reach[0] == [0, 1, 2, 4, 5]  # a: all but d4
    assert cm.reach[3] == [1, 2, 3, 4, 5]  # d: all but d1
    for lst in cm.reach:
        for k in range(1, len(lst)):
            assert lst[k] > lst[k - 1]


def test_reach_lists_respect_cutoff():
    cm = build_cost_matrix(canonical_matrix(), canonical_demand(), canonical_facilities(), 600)
    assert cm.reach[0] == [0, 1]  # a: d1 (300), d2 (600)
    assert cm.reach[4] == [4, 5]  # e: d5 (300), d6 (600)


def test_rounds_fractional_seconds():
    matrix = matrix_from_table(["d1"], ["f1"], [[100.6]])
    cm = build_cost_matrix(
        matrix, [DemandInput(id="d1", weight=1)], [FacilityInput(id="f1", kind="candidate")], None
    )
    assert cost_at(cm, 0, 0) == 101


def test_handles_demand_absent_from_matrix():
    matrix = matrix_from_table(["d1"], ["f1"], [[60]])
    cm = build_cost_matrix(
        matrix,
        [DemandInput(id="d1", weight=1), DemandInput(id="ghost", weight=2)],
        [FacilityInput(id="f1", kind="candidate")],
        None,
    )
    assert cost_at(cm, 1, 0) == UNREACHABLE
    assert cm.reach[0] == [0]
