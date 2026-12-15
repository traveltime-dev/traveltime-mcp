"""Dense cost matrix.

n demand rows x m facility columns, row-major. The cutoff is baked in at
build time (a pair beyond it is stored as UNREACHABLE), so every downstream
consumer has exactly ONE unreachable code path:
``cost[i * m + j] == UNREACHABLE``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from traveltime_mcp.core.solver_types import DemandInput, FacilityInput, TravelMatrix

# Sentinel for "no route within the cutoff".
UNREACHABLE = -1


@dataclass(frozen=True)
class CostMatrix:
    n: int
    m: int
    demand_ids: list[str]
    facility_ids: list[str]
    # n*m seconds, row-major; UNREACHABLE when the pair is absent or cut off.
    cost: list[int]
    # n demand weights.
    weights: list[float]
    # Per facility j: ascending demand indices i with cost != UNREACHABLE.
    reach: list[list[int]]


def build_cost_matrix(
    matrix: TravelMatrix,
    demand: Sequence[DemandInput],
    facilities: Sequence[FacilityInput],
    cutoff_sec: float | None,
) -> CostMatrix:
    n, m = len(demand), len(facilities)
    facility_ids = [f.id for f in facilities]
    cutoff = math.inf if cutoff_sec is None else cutoff_sec
    cost = [UNREACHABLE] * (n * m)
    reach: list[list[int]] = [[] for _ in facility_ids]
    for i, d in enumerate(demand):
        row = matrix.get(d.id) or {}
        for j, facility_id in enumerate(facility_ids):
            t = row.get(facility_id)
            if t is None or t > cutoff:
                continue
            cost[i * m + j] = math.floor(t + 0.5)
            # Demand is visited in ascending i, so each list stays sorted.
            reach[j].append(i)
    return CostMatrix(
        n=n,
        m=m,
        demand_ids=[d.id for d in demand],
        facility_ids=facility_ids,
        cost=cost,
        weights=[d.weight for d in demand],
        reach=reach,
    )
