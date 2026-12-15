"""What the location-allocation solver takes and gives: ids, weights and
seconds only, so it stays free of map and point types."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from traveltime_mcp.core.gravity import Decay

# demand id -> facility id -> seconds; an absent pair is unreachable.
TravelMatrix = Mapping[str, Mapping[str, float]]

ProblemType = Literal[
    "p-median",
    "max-coverage",
    "capacitated",
    "min-facilities",
    "attendance",
    "market-share",
    "target-share",
]
# The types that share demand by gravity among the chosen and competitors.
MARKET: frozenset[ProblemType] = frozenset({"market-share", "target-share"})
# "existing" is a required site already open: a network-adequacy facility.
FacilityKind = Literal["candidate", "required", "existing", "competitor"]


@dataclass(frozen=True)
class ImpedanceTransform:
    """f(t, beta): linear (t), power (t**beta) or exponential (e**(beta × minutes))."""

    kind: Decay
    beta: float = 0.0


@dataclass(frozen=True)
class FacilityInput:
    id: str
    kind: FacilityKind
    # Its pull in the market-share types.
    attractiveness: float = 1.0
    # For `capacitated`; None takes the problem's default.
    capacity: float | None = None


@dataclass(frozen=True)
class DemandInput:
    id: str
    weight: float


@dataclass(frozen=True)
class SolverProblem:
    """The seven problem types in one record; which fields are live depends on `type`."""

    type: ProblemType
    p: int | None = None
    cutoff_sec: int | None = None
    transform: ImpedanceTransform | None = None
    default_capacity: float | None = None
    target_share_pct: float | None = None


@dataclass(frozen=True)
class DemandAllocation:
    demand_id: str
    facility_id: str
    time_sec: int
    weight_allocated: float


@dataclass(frozen=True)
class FacilityStats:
    facility_id: str
    kind: FacilityKind
    chosen: bool
    demand_count: int
    demand_weight: float
    total_weighted_cost: float
    capacity_used_pct: float | None = None


@dataclass(frozen=True)
class Totals:
    total_demand_weight: float
    allocated_weight: float
    captured_share_pct: float | None = None
    target_met: bool | None = None


@dataclass(frozen=True)
class Diagnostics:
    restarts: int
    passes: int
    swaps_applied: int


@dataclass(frozen=True)
class Solution:
    problem_type: ProblemType
    # Required facilities included; competitors never.
    chosen_facility_ids: list[str]
    # Market-share types: a row per demand and reachable facility, competitors included.
    allocations: list[DemandAllocation]
    unallocated_demand_ids: list[str]
    # The chosen, and competitors on the market-share types.
    facility_stats: list[FacilityStats]
    # In each type's natural units (`solve._final_allocation`).
    objective: float
    totals: Totals
    diagnostics: Diagnostics
