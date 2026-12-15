"""Location-allocation solver entrypoint.

Greedy multistart + Teitz-Bart search over the seven standard
location-allocation problem types, then a final allocation in natural
(reported) units. Inputs are trusted: the caller refuses what makes no sense.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from traveltime_mcp.core.allocate import (
    AllocationRow,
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
from traveltime_mcp.core.greedy import greedy_construct
from traveltime_mcp.core.hillsman import build_edited_costs
from traveltime_mcp.core.matrix import CostMatrix, build_cost_matrix
from traveltime_mcp.core.solver_types import (
    MARKET,
    DemandAllocation,
    DemandInput,
    Diagnostics,
    FacilityInput,
    FacilityStats,
    ImpedanceTransform,
    Solution,
    SolverProblem,
    Totals,
    TravelMatrix,
)
from traveltime_mcp.core.teitz_bart import teitz_bart

_LINEAR = ImpedanceTransform("linear")
_TOLERANCE = 1e-9

# Greedy multistart: the first restart is pure greedy, the rest jittered.
_RESTARTS = 4
_MAX_PASSES = 100
_SEED = 1


@dataclass
class _FinalAllocation:
    rows: list[AllocationRow]
    unallocated: list[int]
    objective: float
    allocated_weight: float
    captured_share_pct: float | None = None


def solve(
    problem: SolverProblem,
    facilities: Sequence[FacilityInput],
    demand: Sequence[DemandInput],
    matrix: TravelMatrix,
) -> Solution:
    # Competitors only participate in the market-share types; elsewhere they are
    # silently stripped (not an error) so the caller can reuse one dataset.
    is_market = problem.type in MARKET
    active = list(facilities) if is_market else [f for f in facilities if f.kind != "competitor"]

    required: list[int] = []
    candidates: list[int] = []
    competitors: list[int] = []
    for j, f in enumerate(active):
        if f.kind in ("required", "existing"):
            required.append(j)
        elif f.kind == "candidate":
            candidates.append(j)
        else:
            competitors.append(j)
    selectable = len(required) + len(candidates)

    # --- Cost matrix + evaluator ---------------------------------------------
    cm = build_cost_matrix(matrix, demand, active, problem.cutoff_sec)
    gravities: list[float] = []
    capacities: list[float] = []
    ev: SwapEvaluator
    if problem.type in MARKET:
        assert problem.transform is not None
        gravities = build_gravity_matrix(
            cm,
            [f.attractiveness for f in active],
            problem.transform,
        )
        ev = HuffEvaluator(cm, gravities, competitors)
    elif problem.type == "capacitated":
        assert problem.default_capacity is not None
        capacities = [(f.capacity if f.capacity is not None else problem.default_capacity) for f in active]
        ev = CapacitatedEvaluator(cm, capacities)
    else:
        ev = EditedCostEvaluator(cm, build_edited_costs(problem, cm))

    # --- Search (greedy multistart + Teitz-Bart) -----------------------------
    required_set = set(required)
    restarts = passes = swaps = 0

    def run_search(p: int) -> list[int]:
        nonlocal restarts, passes, swaps
        # required = p -> nothing to search, just take the required set.
        if len(required) >= p:
            ev.init(required)
            return list(required)
        best_chosen: list[int] = []
        best_objective = float("-inf")
        for r in range(_RESTARTS):
            rng = random.Random(_SEED + r)
            initial = greedy_construct(ev, required, candidates, p, rng, r > 0)
            result = teitz_bart(ev, initial, required_set, candidates, _MAX_PASSES)
            restarts += 1
            passes += result.passes
            swaps += result.swaps_applied
            # Strict > keeps the earlier restart on ties.
            if result.objective > best_objective:
                best_objective = result.objective
                best_chosen = result.chosen
        return best_chosen

    target_met: bool | None = None
    if problem.type == "min-facilities":
        # Smallest p whose best coverage matches what ALL selectable sites cover.
        all_sel = [*required, *candidates]
        ceiling = allocate_nearest(cm, all_sel, _LINEAR).covered_weight
        found: list[int] | None = None
        p = max(1, len(required))
        while p <= selectable and found is None:
            c = run_search(p)
            if allocate_nearest(cm, c, _LINEAR).covered_weight >= ceiling - _TOLERANCE:
                found = c
            p += 1
        chosen = found if found is not None else all_sel
    elif problem.type == "target-share":
        # Smallest p reaching the target share; if even all selectable sites fall
        # short, report the all-selectable solution with target_met=False.
        assert problem.target_share_pct is not None
        found = None
        last: list[int] = [*required, *candidates]
        p = max(1, len(required))
        while p <= selectable and found is None:
            last = run_search(p)
            share = allocate_huff(cm, last, competitors, gravities).captured_share_pct
            if share >= problem.target_share_pct - _TOLERANCE:
                found = last
            p += 1
        target_met = found is not None
        chosen = found if found is not None else last
    else:
        assert problem.p is not None
        chosen = run_search(min(problem.p, selectable))
    chosen_asc = sorted(chosen)

    # --- Final allocation in natural units -----------------------------------
    final = _build_final_allocation(problem, cm, chosen_asc, competitors, gravities, capacities)

    stat_acc: dict[int, list[float]] = {}  # facility -> [count, weight, cost]
    for row in final.rows:
        s = stat_acc.setdefault(row.facility_index, [0.0, 0.0, 0.0])
        s[0] += 1
        s[1] += row.weight_allocated
        s[2] += row.weight_allocated * row.time_sec
    stat_facilities = sorted([*chosen_asc, *competitors]) if is_market else chosen_asc
    chosen_set = set(chosen_asc)
    capacitated = problem.type == "capacitated"
    facility_stats: list[FacilityStats] = []
    for j in stat_facilities:
        s = stat_acc.get(j, [0.0, 0.0, 0.0])
        facility_stats.append(
            FacilityStats(
                facility_id=cm.facility_ids[j],
                kind=active[j].kind,
                chosen=j in chosen_set,
                demand_count=int(s[0]),
                demand_weight=s[1],
                total_weighted_cost=s[2],
                capacity_used_pct=((100 * s[1]) / capacities[j] if capacities[j] > 0 else 0.0)
                if capacitated
                else None,
            )
        )

    return Solution(
        problem_type=problem.type,
        chosen_facility_ids=[cm.facility_ids[j] for j in chosen_asc],
        allocations=[
            DemandAllocation(
                demand_id=cm.demand_ids[row.demand_index],
                facility_id=cm.facility_ids[row.facility_index],
                time_sec=row.time_sec,
                weight_allocated=row.weight_allocated,
            )
            for row in final.rows
        ],
        unallocated_demand_ids=[cm.demand_ids[i] for i in final.unallocated],
        facility_stats=facility_stats,
        objective=final.objective,
        totals=Totals(
            total_demand_weight=sum(d.weight for d in demand),
            allocated_weight=final.allocated_weight,
            captured_share_pct=final.captured_share_pct if is_market else None,
            target_met=target_met,
        ),
        diagnostics=Diagnostics(restarts=restarts, passes=passes, swaps_applied=swaps),
    )


def _build_final_allocation(
    problem: SolverProblem,
    cm: CostMatrix,
    chosen_asc: list[int],
    competitors: list[int],
    gravities: list[float],
    capacities: list[float],
) -> _FinalAllocation:
    if problem.type == "p-median":
        # Objective: sum w*g(t) — reported as-is, LOWER is better.
        assert problem.transform is not None
        a = allocate_nearest(cm, chosen_asc, problem.transform)
        return _FinalAllocation(a.rows, a.unallocated, a.weighted_cost, a.covered_weight)
    if problem.type in ("max-coverage", "min-facilities"):
        a = allocate_nearest(cm, chosen_asc, _LINEAR)
        return _FinalAllocation(a.rows, a.unallocated, a.covered_weight, a.covered_weight)
    if problem.type == "capacitated":
        a = allocate_capacitated(cm, chosen_asc, capacities)
        return _FinalAllocation(a.rows, a.unallocated, a.covered_weight, a.covered_weight)
    if problem.type == "attendance":
        assert problem.transform is not None and problem.cutoff_sec is not None
        a = allocate_attendance(cm, chosen_asc, problem.transform, problem.cutoff_sec)
        return _FinalAllocation(a.rows, a.unallocated, a.covered_weight, a.covered_weight)
    # market-share / target-share
    h = allocate_huff(cm, chosen_asc, competitors, gravities)
    return _FinalAllocation(h.rows, h.unallocated, h.captured, h.captured, h.captured_share_pct)
