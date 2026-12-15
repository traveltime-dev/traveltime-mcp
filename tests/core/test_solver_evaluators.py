"""Tests for ``core/evaluators.py``.

The incremental-invariant checks assert that an evaluator's incremental gain
equals the difference between two fresh ``init`` objectives — over random
instances, so a seeded `random.Random` keeps the explored cases fixed.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable

from solver_fixture import matrix_from_table

from traveltime_mcp.core.allocate import (
    allocate_attendance,
    allocate_capacitated,
    allocate_huff,
    allocate_nearest,
    build_gravity_matrix,
)
from traveltime_mcp.core.evaluators import (
    CapacitatedEvaluator,
    EditedCostEvaluator,
    HuffEvaluator,
    SwapEvaluator,
)
from traveltime_mcp.core.hillsman import build_edited_costs
from traveltime_mcp.core.matrix import UNREACHABLE, CostMatrix, build_cost_matrix
from traveltime_mcp.core.solver_types import (
    DemandInput,
    FacilityInput,
    ImpedanceTransform,
    SolverProblem,
)

LINEAR = ImpedanceTransform("linear")
N = 12
M = 6


def random_instance(seed: int) -> CostMatrix:
    rand = random.Random(seed).random
    table: list[list[float | None]] = []
    for _ in range(N):
        row: list[float | None] = []
        for _ in range(M):
            if rand() < 0.2:
                row.append(None)
            else:
                row.append(60 + math.floor(rand() * 1740))
        table.append(row)
    demand = [DemandInput(id=f"d{i + 1}", weight=1 + math.floor(rand() * 100)) for i in range(N)]
    facilities = [FacilityInput(id=f"f{j + 1}", kind="candidate") for j in range(M)]
    return build_cost_matrix(
        matrix_from_table([d.id for d in demand], [f.id for f in facilities], table),
        demand,
        facilities,
        None,
    )


def shuffled(pool: list[int], rand: Callable[[], float]) -> list[int]:
    out = list(pool)
    for i in range(len(out) - 1, 0, -1):
        k = math.floor(rand() * (i + 1))
        out[i], out[k] = out[k], out[i]
    return out


def check_incremental_invariant(
    make_ev: Callable[[], SwapEvaluator],
    facility_pool: list[int],
    seed: int,
    cases: int = 30,
) -> None:
    rand = random.Random(seed).random
    for _ in range(cases):
        order = shuffled(facility_pool, rand)
        chosen = order[:3]
        remove = chosen[math.floor(rand() * len(chosen))]
        add = order[3 + math.floor(rand() * (len(order) - 3))]
        swapped = [add if j == remove else j for j in chosen]

        ev = make_ev()
        before = ev.init(chosen)
        gain_swap = ev.gain_of_swap(remove, add)
        after_swap = make_ev().init(swapped)
        assert abs(gain_swap - (after_swap - before)) < 1e-6
        ev.apply_swap(remove, add)
        assert abs(ev.current() - after_swap) < 1e-6

        ev2 = make_ev()
        before2 = ev2.init(chosen)
        gain_add = ev2.gain_of_add(add)
        after_add = make_ev().init([*chosen, add])
        assert abs(gain_add - (after_add - before2)) < 1e-6
        ev2.apply_add(add)
        assert abs(ev2.current() - after_add) < 1e-6


ALL_FACILITIES = list(range(M))


# --- EditedCostEvaluator ---------------------------------------------------
def test_edited_incremental_minimize_impedance():
    for seed in (1, 2, 3):
        cm = random_instance(seed)
        costs = build_edited_costs(SolverProblem(type="p-median", p=3, transform=LINEAR), cm)
        check_incremental_invariant(
            lambda cm=cm, costs=costs: EditedCostEvaluator(cm, costs),
            ALL_FACILITIES,
            seed + 10,
        )


def test_edited_incremental_coverage():
    for seed in (4, 5):
        cm = random_instance(seed)
        costs = build_edited_costs(SolverProblem(type="max-coverage", p=3, cutoff_sec=1800), cm)
        check_incremental_invariant(
            lambda cm=cm, costs=costs: EditedCostEvaluator(cm, costs),
            ALL_FACILITIES,
            seed + 10,
        )


def test_edited_remove_is_nearest1_case():
    cm = build_cost_matrix(
        matrix_from_table(["d1"], ["f1", "f2", "f3"], [[60, 120, 600]]),
        [DemandInput(id="d1", weight=10)],
        [
            FacilityInput(id="f1", kind="candidate"),
            FacilityInput(id="f2", kind="candidate"),
            FacilityInput(id="f3", kind="candidate"),
        ],
        None,
    )
    costs = build_edited_costs(SolverProblem(type="p-median", p=2, transform=LINEAR), cm)
    ev = EditedCostEvaluator(cm, costs)
    before = ev.init([0, 1])
    # Swap out the nearest (f1) for the distant f3 -> new best is f2.
    expected = EditedCostEvaluator(cm, costs).init([1, 2])
    assert abs(ev.gain_of_swap(0, 2) - (expected - before)) < 0.5e-9
    assert abs(ev.gain_of_swap(0, 2) - (-(10 * 120 - 10 * 60))) < 0.5e-9


def test_edited_objective_matches_nearest_minimize():
    cm = random_instance(7)
    costs = build_edited_costs(SolverProblem(type="p-median", p=2, transform=LINEAR), cm)
    total_weight = sum(cm.weights)
    max_t = max((c for c in cm.cost if c != UNREACHABLE), default=0)
    P = 1 + total_weight * max_t
    for chosen in ([0, 1], [2, 5], [1, 3, 4]):
        obj = EditedCostEvaluator(cm, costs).init(chosen)
        alloc = allocate_nearest(cm, chosen, LINEAR)
        uncovered_penalty = sum(cm.weights[i] * P for i in alloc.unallocated)
        assert abs(-obj - (alloc.weighted_cost + uncovered_penalty)) < 1e-6 * max(
            1, abs(alloc.weighted_cost + uncovered_penalty)
        )


def test_edited_objective_matches_nearest_coverage():
    cm = random_instance(8)
    costs = build_edited_costs(SolverProblem(type="max-coverage", p=2, cutoff_sec=1800), cm)
    total_weight = sum(cm.weights)
    max_t = max((c for c in cm.cost if c != UNREACHABLE), default=0)
    epsilon = 1 / (1 + total_weight * max_t)
    for chosen in ([0, 4], [1, 2, 3]):
        obj = EditedCostEvaluator(cm, costs).init(chosen)
        alloc = allocate_nearest(cm, chosen, LINEAR)
        expected = total_weight - alloc.covered_weight + epsilon * alloc.weighted_cost
        assert abs(-obj - expected) < 1e-8


def test_edited_objective_matches_attendance():
    cm = random_instance(9)
    cutoff_sec = 1800
    costs = build_edited_costs(
        SolverProblem(type="attendance", p=2, cutoff_sec=cutoff_sec, transform=LINEAR),
        cm,
    )
    total_weight = sum(cm.weights)
    for chosen in ([0, 3], [1, 2, 5]):
        obj = EditedCostEvaluator(cm, costs).init(chosen)
        alloc = allocate_attendance(cm, chosen, LINEAR, cutoff_sec)
        assert abs(alloc.covered_weight - (total_weight + obj)) < 1e-8


# --- HuffEvaluator ---------------------------------------------------------
def test_huff_incremental():
    for seed in (11, 12, 13):
        cm = random_instance(seed)
        grav = build_gravity_matrix(cm, [1] * M, LINEAR)
        competitors = [4, 5]
        pool = [0, 1, 2, 3]
        rand = random.Random(seed + 20).random
        for _ in range(30):
            order = shuffled(pool, rand)
            chosen = order[:2]
            remove = chosen[math.floor(rand() * 2)]
            add = order[2 + math.floor(rand() * 2)]

            def make(cm=cm, grav=grav, competitors=competitors) -> SwapEvaluator:
                return HuffEvaluator(cm, grav, competitors)

            ev = make()
            before = ev.init(chosen)
            gain = ev.gain_of_swap(remove, add)
            after = make().init([add if j == remove else j for j in chosen])
            assert abs(gain - (after - before)) < 1e-6
            ev.apply_swap(remove, add)
            assert abs(ev.current() - after) < 1e-6
            ev2 = make()
            b2 = ev2.init(chosen)
            g2 = ev2.gain_of_add(add)
            a2 = make().init([*chosen, add])
            assert abs(g2 - (a2 - b2)) < 1e-6
            ev2.apply_add(add)
            assert abs(ev2.current() - a2) < 1e-6


def test_huff_objective_equals_captured():
    cm = random_instance(14)
    grav = build_gravity_matrix(cm, [1] * M, LINEAR)
    competitors = [5]
    for chosen in ([0], [1, 3], [0, 2, 4]):
        obj = HuffEvaluator(cm, grav, competitors).init(chosen)
        h = allocate_huff(cm, chosen, competitors, grav)
        assert abs(obj - h.captured) < 1e-9


# --- CapacitatedEvaluator --------------------------------------------------
def test_capacitated_incremental():
    for seed in (21, 22, 23):
        cm = random_instance(seed)
        rand = random.Random(seed).random
        capacities = [50 + math.floor(rand() * 150) for _ in range(M)]
        check_incremental_invariant(
            lambda cm=cm, capacities=capacities: CapacitatedEvaluator(cm, capacities),
            ALL_FACILITIES,
            seed + 30,
        )


def test_capacitated_objective_equals_score():
    cm = random_instance(24)
    capacities = [120.0] * M
    total_weight = sum(cm.weights)
    max_t = max((c for c in cm.cost if c != UNREACHABLE), default=0)
    epsilon_cost = 1 / (1 + total_weight * max_t)
    for chosen in ([0, 1], [2, 3, 4]):
        obj = CapacitatedEvaluator(cm, capacities).init(chosen)
        alloc = allocate_capacitated(cm, chosen, capacities)
        assert abs(obj - (alloc.covered_weight - epsilon_cost * alloc.weighted_cost)) < 1e-9
        assert abs(obj - alloc.covered_weight) < 1
