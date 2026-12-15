"""Hillsman editing (Hillsman 1984).

The four "separable" problem types are all expressible as a p-median over
EDITED costs, i.e. minimizing

    sum_i min( uncovered_i, min_{j in chosen} edited(i, j) )

which lets one evaluator (EditedCostEvaluator) drive them all.

With W = sum w_i and maxG = max transformed cost over reachable pairs, the
coverage-dominating penalty is P = 1 + W*maxG and eps = 1/P:
  p-median:  edited = w*g(t),      uncovered = w*P
  max-coverage(+min-facilities): edited = eps*w*t (LINEAR g), uncovered = w
  attendance: edited = w*(1 - f(t)), uncovered = w
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from traveltime_mcp.core.decay import attendance_fraction, transform_cost
from traveltime_mcp.core.matrix import UNREACHABLE, CostMatrix
from traveltime_mcp.core.solver_types import ImpedanceTransform, SolverProblem

_SEPARABLE = {
    "p-median",
    "max-coverage",
    "min-facilities",
    "attendance",
}

_LINEAR = ImpedanceTransform("linear")


@dataclass
class EditedCosts:
    # n*m row-major; inf where the pair is unreachable.
    edited: list[float]
    # n; the cost a demand incurs when no chosen facility reaches it.
    uncovered: list[float]


def build_edited_costs(problem: SolverProblem, cm: CostMatrix) -> EditedCosts:
    if problem.type not in _SEPARABLE:
        raise ValueError(f"{problem.type} is not a separable problem")
    n, m, cost, weights = cm.n, cm.m, cm.cost, cm.weights
    transform = problem.transform if problem.type in ("p-median", "attendance") else _LINEAR
    assert transform is not None

    total_weight = 0.0
    for i in range(n):
        total_weight += weights[i]
    max_g = 0.0
    for k in range(n * m):
        if cost[k] == UNREACHABLE:
            continue
        max_g = max(max_g, transform_cost(cost[k], transform))
    penalty = 1 + total_weight * max_g
    epsilon = 1 / penalty

    edited = [math.inf] * (n * m)
    uncovered = [0.0] * n

    for i in range(n):
        w = weights[i]
        uncovered[i] = w * penalty if problem.type == "p-median" else w
        for j in range(m):
            t = cost[i * m + j]
            if t == UNREACHABLE:
                continue
            if problem.type == "p-median":
                edited[i * m + j] = w * transform_cost(t, transform)
            elif problem.type == "attendance":
                assert problem.cutoff_sec is not None
                edited[i * m + j] = w * (1 - attendance_fraction(t, problem.cutoff_sec, transform))
            else:
                edited[i * m + j] = epsilon * w * t

    return EditedCosts(edited=edited, uncovered=uncovered)
