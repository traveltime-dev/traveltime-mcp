"""Tests for ``core/hillsman.py``."""

from __future__ import annotations

import math

import pytest
from solver_fixture import matrix_from_table

from traveltime_mcp.core.hillsman import build_edited_costs
from traveltime_mcp.core.matrix import CostMatrix, build_cost_matrix
from traveltime_mcp.core.solver_types import (
    DemandInput,
    FacilityInput,
    ImpedanceTransform,
    SolverProblem,
)


def small_cm() -> CostMatrix:
    return build_cost_matrix(
        matrix_from_table(
            ["d1", "d2"],
            ["f1", "f2"],
            [
                [60, 120],
                [None, 240],
            ],
        ),
        [DemandInput(id="d1", weight=10), DemandInput(id="d2", weight=5)],
        [
            FacilityInput(id="f1", kind="candidate"),
            FacilityInput(id="f2", kind="candidate"),
        ],
        None,
    )


def edited_objective(cm, edited, uncovered, chosen):
    total = 0.0
    for i in range(cm.n):
        best = uncovered[i]
        for j in chosen:
            best = min(best, edited[i * cm.m + j])
        total += best
    return total


def test_minimize_impedance_edited_and_uncovered():
    cm = small_cm()
    problem = SolverProblem(type="p-median", p=1, transform=ImpedanceTransform("linear"))
    costs = build_edited_costs(problem, cm)
    P = 1 + 15 * 240
    assert costs.edited[0] == 10 * 60  # d1,f1
    assert costs.edited[1] == 10 * 120  # d1,f2
    assert costs.edited[2] == math.inf  # d2,f1 unreachable
    assert costs.edited[3] == 5 * 240  # d2,f2
    assert costs.uncovered[0] == 10 * P
    assert costs.uncovered[1] == 5 * P


def test_minimize_impedance_respects_transform():
    cm = small_cm()
    problem = SolverProblem(type="p-median", p=1, transform=ImpedanceTransform("power", 2))
    costs = build_edited_costs(problem, cm)
    P = 1 + 15 * 240**2
    assert costs.edited[0] == 10 * 60**2
    assert costs.uncovered[1] == 5 * P


def test_maximize_coverage_edited():
    cm = small_cm()
    problem = SolverProblem(type="max-coverage", p=1, cutoff_sec=240)
    costs = build_edited_costs(problem, cm)
    epsilon = 1 / (1 + 15 * 240)
    assert costs.edited[0] == pytest.approx(epsilon * 10 * 60, abs=1e-12)
    assert costs.edited[3] == pytest.approx(epsilon * 5 * 240, abs=1e-12)
    assert costs.edited[2] == math.inf
    assert costs.uncovered[0] == 10
    assert costs.uncovered[1] == 5
    assert costs.edited[0] < costs.uncovered[0]
    assert costs.edited[3] < costs.uncovered[1]


def test_min_facilities_uses_same_coverage_editing():
    cm = small_cm()
    cov = build_edited_costs(SolverProblem(type="max-coverage", p=1, cutoff_sec=240), cm)
    min_fac = build_edited_costs(SolverProblem(type="min-facilities", cutoff_sec=240), cm)
    assert min_fac.edited == cov.edited
    assert min_fac.uncovered == cov.uncovered


def test_maximize_attendance_edited():
    cm = small_cm()
    problem = SolverProblem(
        type="attendance",
        p=1,
        cutoff_sec=240,
        transform=ImpedanceTransform("linear"),
    )
    costs = build_edited_costs(problem, cm)
    assert costs.edited[0] == pytest.approx(10 * (60 / 240), abs=1e-12)  # f(60)=0.75
    assert costs.edited[1] == pytest.approx(10 * (120 / 240), abs=1e-12)  # f(120)=0.5
    assert costs.edited[3] == pytest.approx(5 * 1, abs=1e-12)  # f(240)=0
    assert costs.uncovered[0] == 10
    assert costs.uncovered[1] == 5


def test_epsilon_never_flips_coverage_comparison():
    cm = build_cost_matrix(
        matrix_from_table(
            ["d1", "d2"],
            ["f1", "f2"],
            [
                [10000, None],
                [10000, 1],
            ],
        ),
        [DemandInput(id="d1", weight=1), DemandInput(id="d2", weight=100)],
        [
            FacilityInput(id="f1", kind="candidate"),
            FacilityInput(id="f2", kind="candidate"),
        ],
        None,
    )
    costs = build_edited_costs(SolverProblem(type="max-coverage", p=1, cutoff_sec=10000), cm)
    obj_f1 = edited_objective(cm, costs.edited, costs.uncovered, [0])
    obj_f2 = edited_objective(cm, costs.edited, costs.uncovered, [1])
    assert obj_f1 < obj_f2
    obj_both = edited_objective(cm, costs.edited, costs.uncovered, [0, 1])
    assert obj_both < obj_f1
