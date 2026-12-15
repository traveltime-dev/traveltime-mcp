"""Natural-unit allocation of demand to a FINAL chosen facility set.

The search runs on evaluator objectives (edited costs / Huff shares); these
functions produce the numbers reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from traveltime_mcp.core.decay import attendance_fraction, transform_cost
from traveltime_mcp.core.gravity import gravity
from traveltime_mcp.core.matrix import UNREACHABLE, CostMatrix
from traveltime_mcp.core.solver_types import ImpedanceTransform


@dataclass
class AllocationRow:
    demand_index: int
    facility_index: int
    time_sec: int
    weight_allocated: float


@dataclass
class Allocation:
    # Sorted by demand index (Huff: then by facility index within a demand).
    rows: list[AllocationRow] = field(default_factory=list)
    # Demand indices with no allocation at all.
    unallocated: list[int] = field(default_factory=list)
    # sum w*g(t) over allocated demand (transformed cost, lower is better).
    weighted_cost: float = 0.0
    # sum weight_allocated (covered weight / attendance, higher is better).
    covered_weight: float = 0.0


@dataclass
class HuffAllocation:
    rows: list[AllocationRow] = field(default_factory=list)
    unallocated: list[int] = field(default_factory=list)
    # sum w * C/(C+K): demand weight captured by chosen facilities.
    captured: float = 0.0
    # sum w over demand reached by any chosen or competitor facility.
    market_weight: float = 0.0
    # 100 * captured / market_weight (0 when there is no market).
    captured_share_pct: float = 0.0


def _nearest_chosen(cm: CostMatrix, chosen_asc: list[int], demand_idx: int) -> tuple[int, int] | None:
    """Nearest chosen facility by RAW time; ties break to the lower facility
    index. ``chosen_asc`` is scanned ascending to make that explicit. Returns
    ``(facility, time_sec)`` or None."""
    best: tuple[int, int] | None = None
    for j in chosen_asc:
        t = cm.cost[demand_idx * cm.m + j]
        if t == UNREACHABLE:
            continue
        if best is None or t < best[1]:
            best = (j, t)
    return best


def allocate_nearest(cm: CostMatrix, chosen: list[int], transform: ImpedanceTransform) -> Allocation:
    """Each demand goes wholly to its nearest chosen facility (full weight)."""
    chosen_asc = sorted(chosen)
    out = Allocation()
    for i in range(cm.n):
        near = _nearest_chosen(cm, chosen_asc, i)
        if near is None:
            out.unallocated.append(i)
            continue
        facility, time_sec = near
        w = cm.weights[i]
        out.rows.append(AllocationRow(i, facility, time_sec, w))
        out.weighted_cost += w * transform_cost(time_sec, transform)
        out.covered_weight += w
    return out


def allocate_attendance(
    cm: CostMatrix,
    chosen: list[int],
    transform: ImpedanceTransform,
    cutoff_sec: float,
) -> Allocation:
    """Nearest by raw time; the ATTENDING fraction of the weight is allocated."""
    chosen_asc = sorted(chosen)
    out = Allocation()
    for i in range(cm.n):
        near = _nearest_chosen(cm, chosen_asc, i)
        if near is None:
            out.unallocated.append(i)
            continue
        facility, time_sec = near
        attending = cm.weights[i] * attendance_fraction(time_sec, cutoff_sec, transform)
        out.rows.append(AllocationRow(i, facility, time_sec, attending))
        out.weighted_cost += attending * time_sec
        out.covered_weight += attending
    return out


def allocate_capacitated(cm: CostMatrix, chosen: list[int], capacities: list[float]) -> Allocation:
    """Capacitated, global nearest-first: demand is processed by distance to its
    nearest chosen facility (then index), and each demand point is assigned
    ALL-OR-NOTHING to its closest chosen facility with enough remaining capacity
    (overflowing to the 2nd nearest, 3rd, ...); demand that fits nowhere is
    unallocated. Zero-weight demand always fits."""
    chosen_asc = sorted(chosen)
    remaining = list(capacities)
    order: list[tuple[int, int]] = []  # (i, nearest_time)
    unallocated: list[int] = []
    for i in range(cm.n):
        near = _nearest_chosen(cm, chosen_asc, i)
        if near is None:
            unallocated.append(i)
        else:
            order.append((i, near[1]))
    order.sort(key=lambda o: (o[1], o[0]))

    rows: list[AllocationRow] = []
    weighted_cost = 0.0
    covered_weight = 0.0
    for i, _ in order:
        w = cm.weights[i]
        options = [(j, cm.cost[i * cm.m + j]) for j in chosen_asc if cm.cost[i * cm.m + j] != UNREACHABLE]
        options.sort(key=lambda o: (o[1], o[0]))
        placed = False
        for j, t in options:
            # Tiny slack absorbs float drift from repeated capacity subtraction.
            if remaining[j] >= w - 1e-9:
                remaining[j] -= w
                rows.append(AllocationRow(i, j, t, w))
                weighted_cost += w * t
                covered_weight += w
                placed = True
                break
        if not placed:
            unallocated.append(i)

    rows.sort(key=lambda r: r.demand_index)
    unallocated.sort()
    return Allocation(
        rows=rows,
        unallocated=unallocated,
        weighted_cost=weighted_cost,
        covered_weight=covered_weight,
    )


def build_gravity_matrix(
    cm: CostMatrix, attractiveness: list[float], transform: ImpedanceTransform
) -> list[float]:
    """Gravity matrix over ALL facilities (n*m, row-major): gravity(t, w_j) for
    reachable pairs, 0 where unreachable — so sums over reach lists are safe."""
    grav = [0.0] * (cm.n * cm.m)
    for i in range(cm.n):
        for j in range(cm.m):
            t = cm.cost[i * cm.m + j]
            if t == UNREACHABLE:
                continue
            grav[i * cm.m + j] = gravity(t, attractiveness[j], beta=transform.beta, decay=transform.kind)
    return grav


def allocate_huff(
    cm: CostMatrix,
    chosen: list[int],
    competitors: list[int],
    gravities: list[float],
) -> HuffAllocation:
    """Huff model: each demand point splits its weight across ALL reachable
    chosen + competitor facilities in proportion to gravity. Competitor rows are
    emitted too, so the rival share can be reported."""
    chosen_asc = sorted(chosen)
    competitors_asc = sorted(competitors)
    all_asc = sorted([*chosen_asc, *competitors_asc])
    rows: list[AllocationRow] = []
    unallocated: list[int] = []
    captured = 0.0
    market_weight = 0.0

    for i in range(cm.n):
        chosen_gravity = 0.0
        competitor_gravity = 0.0
        for j in chosen_asc:
            chosen_gravity += gravities[i * cm.m + j]
        for j in competitors_asc:
            competitor_gravity += gravities[i * cm.m + j]
        total = chosen_gravity + competitor_gravity
        if total <= 0:
            unallocated.append(i)
            continue
        w = cm.weights[i]
        market_weight += w
        captured += (w * chosen_gravity) / total
        for j in all_asc:
            t = cm.cost[i * cm.m + j]
            if t == UNREACHABLE:
                continue
            rows.append(AllocationRow(i, j, t, (w * gravities[i * cm.m + j]) / total))

    captured_share_pct = (100 * captured) / market_weight if market_weight > 0 else 0.0
    return HuffAllocation(
        rows=rows,
        unallocated=unallocated,
        captured=captured,
        market_weight=market_weight,
        captured_share_pct=captured_share_pct,
    )
