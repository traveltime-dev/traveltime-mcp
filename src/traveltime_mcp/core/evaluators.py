"""Swap evaluators.

Incremental objective computation for the greedy + Teitz-Bart search. All
expose a MAXIMIZE convention — internally-minimizing evaluators negate.
``gain_of_*`` are pure previews; ``apply_*`` commit the move.
"""

from __future__ import annotations

import math
from typing import Protocol

from traveltime_mcp.core.allocate import allocate_capacitated
from traveltime_mcp.core.hillsman import EditedCosts
from traveltime_mcp.core.matrix import UNREACHABLE, CostMatrix


class SwapEvaluator(Protocol):
    def init(self, chosen: list[int]) -> float:
        """Reset to ``chosen`` and return its objective (maximize convention)."""
        ...

    def gain_of_add(self, add: int) -> float: ...

    def gain_of_swap(self, remove: int, add: int) -> float: ...

    def apply_add(self, add: int) -> float: ...

    def apply_swap(self, remove: int, add: int) -> float: ...

    def current(self) -> float: ...


def _merge_reach(a: list[int], b: list[int]) -> list[int]:
    """Merge two ascending lists into ascending unique list."""
    out: list[int] = []
    ia = ib = 0
    la, lb = len(a), len(b)
    while ia < la or ib < lb:
        va = a[ia] if ia < la else math.inf
        vb = b[ib] if ib < lb else math.inf
        if va == vb:
            out.append(int(va))
            ia += 1
            ib += 1
        elif va < vb:
            out.append(int(va))
            ia += 1
        else:
            out.append(int(vb))
            ib += 1
    return out


class EditedCostEvaluator:
    """The four Hillsman-edited (separable) problem types. Minimizes
    sum_i min(uncovered_i, min_{j in chosen} edited(i,j)); exposes the negated
    total. Maintains each demand's nearest + second-nearest chosen facility in
    edited cost so gain_of_swap is O(n) with no rebuild."""

    def __init__(self, cm: CostMatrix, costs: EditedCosts):
        self._cm = cm
        self._edited = costs.edited
        self._uncovered = costs.uncovered
        self._chosen: list[int] = []
        # Facility index of the cheapest chosen edited cost, -1 if none finite.
        self._near1 = [-1] * cm.n
        self._near1_cost = [math.inf] * cm.n
        # Second-cheapest chosen edited cost (value only; inf if < 2).
        self._near2_cost = [math.inf] * cm.n
        self._total = 0.0

    def init(self, chosen: list[int]) -> float:
        self._chosen = list(chosen)
        self._rebuild()
        return -self._total

    def _rebuild(self) -> None:
        n, m = self._cm.n, self._cm.m
        self._total = 0.0
        for i in range(n):
            n1 = -1
            c1 = math.inf
            c2 = math.inf
            for j in self._chosen:
                e = self._edited[i * m + j]
                if e < c1:
                    c2 = c1
                    c1 = e
                    n1 = j
                elif e < c2:
                    c2 = e
            self._near1[i] = n1
            self._near1_cost[i] = c1
            self._near2_cost[i] = c2
            self._total += min(self._uncovered[i], c1)

    def gain_of_add(self, add: int) -> float:
        m = self._cm.m
        gain = 0.0
        for i in self._cm.reach[add]:
            old = min(self._uncovered[i], self._near1_cost[i])
            nxt = min(old, self._edited[i * m + add])
            gain += old - nxt
        return gain

    def gain_of_swap(self, remove: int, add: int) -> float:
        m = self._cm.m
        gain = 0.0
        # Only demand reachable from `remove` or `add` can change. Demand where
        # `remove` was merely the SECOND nearest keeps its old effective cost
        # (near1 survives the removal), so near2_cost handles exactly the
        # remove-is-nearest1 case.
        for i in _merge_reach(self._cm.reach[remove], self._cm.reach[add]):
            old = min(self._uncovered[i], self._near1_cost[i])
            survivor = self._near2_cost[i] if self._near1[i] == remove else self._near1_cost[i]
            nxt = min(self._uncovered[i], survivor, self._edited[i * m + add])
            gain += old - nxt
        return gain

    def apply_add(self, add: int) -> float:
        self._chosen.append(add)
        self._rebuild()
        return -self._total

    def apply_swap(self, remove: int, add: int) -> float:
        self._chosen = [j for j in self._chosen if j != remove]
        self._chosen.append(add)
        self._rebuild()
        return -self._total

    def current(self) -> float:
        return -self._total


class HuffEvaluator:
    """Market-share types. Competitor gravity K_i is fixed; chosen gravity C_i
    is maintained incrementally. Objective (maximized):
    sum_i w_i * C_i/(C_i + K_i) over demand with any gravity at all."""

    def __init__(self, cm: CostMatrix, gravities: list[float], competitors: list[int]):
        self._cm = cm
        self._grav = gravities
        self._competitor_gravity = [0.0] * cm.n
        self._chosen_gravity = [0.0] * cm.n
        self._total = 0.0
        for j in competitors:
            for i in cm.reach[j]:
                self._competitor_gravity[i] += gravities[i * cm.m + j]

    def _share(self, i: int, chosen_gravity: float) -> float:
        total = chosen_gravity + self._competitor_gravity[i]
        return chosen_gravity / total if total > 0 else 0.0

    def _recompute_total(self) -> None:
        self._total = 0.0
        for i in range(self._cm.n):
            self._total += self._cm.weights[i] * self._share(i, self._chosen_gravity[i])

    def init(self, chosen: list[int]) -> float:
        self._chosen_gravity = [0.0] * self._cm.n
        for j in chosen:
            for i in self._cm.reach[j]:
                self._chosen_gravity[i] += self._grav[i * self._cm.m + j]
        self._recompute_total()
        return self._total

    def gain_of_add(self, add: int) -> float:
        m, weights = self._cm.m, self._cm.weights
        gain = 0.0
        for i in self._cm.reach[add]:
            c = self._chosen_gravity[i]
            gain += weights[i] * (self._share(i, c + self._grav[i * m + add]) - self._share(i, c))
        return gain

    def gain_of_swap(self, remove: int, add: int) -> float:
        m, weights = self._cm.m, self._cm.weights
        gain = 0.0
        # Gravity is 0 for unreachable pairs, so touching reach[remove] union
        # reach[add] covers every demand whose C_i changes.
        for i in _merge_reach(self._cm.reach[remove], self._cm.reach[add]):
            c = self._chosen_gravity[i]
            nxt = c - self._grav[i * m + remove] + self._grav[i * m + add]
            gain += weights[i] * (self._share(i, nxt) - self._share(i, c))
        return gain

    def apply_add(self, add: int) -> float:
        for i in self._cm.reach[add]:
            self._chosen_gravity[i] += self._grav[i * self._cm.m + add]
        self._recompute_total()
        return self._total

    def apply_swap(self, remove: int, add: int) -> float:
        for i in self._cm.reach[remove]:
            self._chosen_gravity[i] -= self._grav[i * self._cm.m + remove]
        for i in self._cm.reach[add]:
            self._chosen_gravity[i] += self._grav[i * self._cm.m + add]
        self._recompute_total()
        return self._total

    def current(self) -> float:
        return self._total


class CapacitatedEvaluator:
    """The `capacitated` type. Capacity interactions are global (one demand
    displacing another), so every gain runs the real allocator on the
    tentative set. Score = allocated_weight - eps_c * sum(w*t) with
    eps_c = 1/(1 + W*maxT), so the travel-cost tie-break can never outweigh a
    unit of coverage."""

    def __init__(self, cm: CostMatrix, capacities: list[float]):
        self._cm = cm
        self._capacities = capacities
        self._chosen: list[int] = []
        self._score = 0.0
        total_weight = 0.0
        for i in range(cm.n):
            total_weight += cm.weights[i]
        max_t = 0
        for k in range(len(cm.cost)):
            if cm.cost[k] != UNREACHABLE:
                max_t = max(max_t, cm.cost[k])
        self._epsilon_cost = 1 / (1 + total_weight * max_t)

    def _score_of(self, chosen: list[int]) -> float:
        alloc = allocate_capacitated(self._cm, chosen, self._capacities)
        return alloc.covered_weight - self._epsilon_cost * alloc.weighted_cost

    def init(self, chosen: list[int]) -> float:
        self._chosen = list(chosen)
        self._score = self._score_of(self._chosen)
        return self._score

    def gain_of_add(self, add: int) -> float:
        return self._score_of([*self._chosen, add]) - self._score

    def gain_of_swap(self, remove: int, add: int) -> float:
        return self._score_of([j for j in self._chosen if j != remove] + [add]) - self._score

    def apply_add(self, add: int) -> float:
        self._chosen.append(add)
        self._score = self._score_of(self._chosen)
        return self._score

    def apply_swap(self, remove: int, add: int) -> float:
        self._chosen = [j for j in self._chosen if j != remove]
        self._chosen.append(add)
        self._score = self._score_of(self._chosen)
        return self._score

    def current(self) -> float:
        return self._score
