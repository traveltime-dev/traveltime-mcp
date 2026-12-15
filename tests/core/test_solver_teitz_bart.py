"""Tests for ``core/teitz_bart.py``."""

from __future__ import annotations

import random

from solver_fixture import matrix_from_table

from traveltime_mcp.core.evaluators import EditedCostEvaluator, SwapEvaluator
from traveltime_mcp.core.greedy import greedy_construct
from traveltime_mcp.core.hillsman import build_edited_costs
from traveltime_mcp.core.matrix import CostMatrix, build_cost_matrix
from traveltime_mcp.core.solver_types import (
    DemandInput,
    FacilityInput,
    ImpedanceTransform,
    SolverProblem,
)
from traveltime_mcp.core.teitz_bart import TeitzBartResult, teitz_bart


def trap_cm() -> CostMatrix:
    """Classic greedy trap on a line: A(0), B(1), C(2) at positions 0/10/5;
    demand d1(w10)@0, d2(w10)@10, d3(w1)@5. Greedy p=2 picks central C first,
    landing on {C,A} at cost 3000 — one swap (C->B) reaches {A,B} at 300."""
    return build_cost_matrix(
        matrix_from_table(
            ["d1", "d2", "d3"],
            ["A", "B", "C"],
            [
                [0, 600, 300],
                [600, 0, 300],
                [300, 300, 0],
            ],
        ),
        [
            DemandInput(id="d1", weight=10),
            DemandInput(id="d2", weight=10),
            DemandInput(id="d3", weight=1),
        ],
        [
            FacilityInput(id="A", kind="candidate"),
            FacilityInput(id="B", kind="candidate"),
            FacilityInput(id="C", kind="candidate"),
        ],
        None,
    )


def trap_evaluator(cm: CostMatrix) -> EditedCostEvaluator:
    return EditedCostEvaluator(
        cm,
        build_edited_costs(
            SolverProblem(type="p-median", p=2, transform=ImpedanceTransform("linear")),
            cm,
        ),
    )


class RecordingEvaluator:
    """Delegating evaluator that records current() after every applied move."""

    def __init__(self, inner: SwapEvaluator):
        self.applied_objectives: list[float] = []
        self._inner = inner

    def init(self, chosen):
        return self._inner.init(chosen)

    def gain_of_add(self, add):
        return self._inner.gain_of_add(add)

    def gain_of_swap(self, remove, add):
        return self._inner.gain_of_swap(remove, add)

    def apply_add(self, add):
        v = self._inner.apply_add(add)
        self.applied_objectives.append(v)
        return v

    def apply_swap(self, remove, add):
        v = self._inner.apply_swap(remove, add)
        self.applied_objectives.append(v)
        return v

    def current(self):
        return self._inner.current()


def test_escapes_greedy_trap():
    cm = trap_cm()
    ev = trap_evaluator(cm)
    greedy = greedy_construct(ev, [], [0, 1, 2], 2, random.Random(1), False)
    assert sorted(greedy) == [0, 2]  # {C, A} — the trap
    result = teitz_bart(ev, greedy, set(), [0, 1, 2], 100)
    assert sorted(result.chosen) == [0, 1]  # {A, B} — the optimum
    assert abs(result.objective - (-300)) < 0.5e-6  # sum w*t = 300, negated
    assert result.swaps_applied == 1
    assert result.passes == 2  # improving pass + confirming pass


def test_objective_monotone_across_swaps():
    cm = trap_cm()
    recorder = RecordingEvaluator(trap_evaluator(cm))
    initial = recorder.init([0, 2])
    teitz_bart(recorder, [0, 2], set(), [0, 1, 2], 100)
    prev = initial
    for obj in recorder.applied_objectives:
        assert obj > prev
        prev = obj
    assert len(recorder.applied_objectives) > 0


def test_never_removes_required():
    cm = trap_cm()
    ev = trap_evaluator(cm)
    result = teitz_bart(ev, [2, 0], {2}, [0, 1], 100)
    assert 2 in result.chosen  # C stays despite {A,B} being better
    assert result.swaps_applied == 0
    assert abs(result.objective - (-3000)) < 0.5e-6


def test_deterministic():
    def run() -> TeitzBartResult:
        cm = trap_cm()
        ev = trap_evaluator(cm)
        greedy = greedy_construct(ev, [], [0, 1, 2], 2, random.Random(7), True)
        return teitz_bart(ev, greedy, set(), [0, 1, 2], 100)

    r0, r1 = run(), run()
    assert r0 == r1


def test_respects_max_passes():
    cm = trap_cm()
    ev = trap_evaluator(cm)
    result = teitz_bart(ev, [0, 2], set(), [0, 1, 2], 1)
    assert result.passes == 1
    assert result.swaps_applied == 1  # found the swap but never confirmed
