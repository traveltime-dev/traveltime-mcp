"""Shared hand-computed test instance.

Not imported by production code.
"""

from __future__ import annotations

from traveltime_mcp.core.solver_types import DemandInput, FacilityInput, TravelMatrix


def matrix_from_table(
    demand_ids: list[str],
    facility_ids: list[str],
    table: list[list[float | None]],
) -> TravelMatrix:
    """table[i][j] = seconds from demand_ids[i] to facility_ids[j], None = no route."""
    out: TravelMatrix = {}
    for i, d in enumerate(demand_ids):
        row: dict[str, float] = {}
        for j, f in enumerate(facility_ids):
            t = table[i][j]
            if t is not None:
                row[f] = t
        out[d] = row
    return out


def make_demand(weights: list[float], prefix: str = "d") -> list[DemandInput]:
    return [DemandInput(id=f"{prefix}{i + 1}", weight=w) for i, w in enumerate(weights)]


def make_facilities(kinds: list[str], prefix: str = "f") -> list[FacilityInput]:
    return [FacilityInput(id=f"{prefix}{i + 1}", kind=k) for i, k in enumerate(kinds)]


# ---------------------------------------------------------------------------
# Canonical instance: 6 demand x 5 facilities, seconds chosen by hand.
# ---------------------------------------------------------------------------
CANONICAL_DEMAND_IDS = ["d1", "d2", "d3", "d4", "d5", "d6"]
CANONICAL_FACILITY_IDS = ["a", "b", "c", "d", "e"]
CANONICAL_WEIGHTS = [100, 80, 60, 40, 20, 10]

CANONICAL_TABLE: list[list[float | None]] = [
    #     a     b     c     d     e
    [300, 600, 1200, None, 900],  # d1  w=100
    [600, 300, 900, 1500, None],  # d2  w=80
    [1200, 900, 300, 600, 1500],  # d3  w=60
    [None, 1500, 600, 300, 900],  # d4  w=40
    [900, None, 1500, 900, 300],  # d5  w=20
    [1500, 1200, None, 1200, 600],  # d6  w=10
]


def canonical_matrix() -> TravelMatrix:
    return matrix_from_table(CANONICAL_DEMAND_IDS, CANONICAL_FACILITY_IDS, CANONICAL_TABLE)


def canonical_demand() -> list[DemandInput]:
    return make_demand(list(CANONICAL_WEIGHTS))


def canonical_facilities() -> list[FacilityInput]:
    """All five facilities (a..e) as candidates; override kinds per test."""
    return [FacilityInput(id=id_, kind="candidate") for id_ in CANONICAL_FACILITY_IDS]
