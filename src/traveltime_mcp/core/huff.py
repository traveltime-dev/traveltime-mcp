"""Pure retail-analytics algorithms over store catchments
(``{location_id: {h3: seconds}}``, reachable cells only)."""

from __future__ import annotations

from dataclasses import dataclass

from traveltime_mcp.core.gravity import gravity

Reachability = dict[str, dict[str, int]]


def union_cells(results: Reachability) -> list[str]:
    """Insertion-ordered union of every reachable h3 cell across locations."""
    seen: dict[str, None] = {}
    for cells in results.values():
        for h3 in cells:
            seen.setdefault(h3, None)
    return list(seen)


@dataclass(frozen=True)
class NearestCell:
    h3: str
    location_id: str
    seconds: int


def assign_nearest(results: Reachability) -> dict[str, NearestCell]:
    """Each reachable cell → the location that reaches it in the least time;
    on a tie the first location (in ``results`` order) keeps the cell."""
    out: dict[str, NearestCell] = {}
    for location_id, cells in results.items():
        for h3, secs in cells.items():
            current = out.get(h3)
            if current is None or secs < current.seconds:
                out[h3] = NearestCell(h3=h3, location_id=location_id, seconds=secs)
    return out


@dataclass(frozen=True)
class HuffResult:
    # location_id → expected customers (Σ population × capture probability).
    expected: dict[str, float]
    # h3 cell → the location most likely to capture it.
    winner_by_cell: dict[str, str]


def huff_market_shares(
    location_ids: list[str],
    results: Reachability,
    attractiveness: dict[str, float],
    population_by_cell: dict[str, float],
    *,
    alpha: float,
    beta: float,
) -> HuffResult:
    """Huff market share: each cell's population splits between the locations
    reaching it in proportion to their power-decay `gravity`. `location_ids`
    fixes the order, so on a tie the earliest location wins the cell."""
    expected: dict[str, float] = dict.fromkeys(location_ids, 0.0)
    winner_by_cell: dict[str, str] = {}
    for h3 in union_cells(results):
        pulls = [
            (lid, gravity(secs, attractiveness[lid], alpha=alpha, beta=beta))
            for lid in location_ids
            if (secs := results.get(lid, {}).get(h3)) is not None
        ]
        total = sum(p for _, p in pulls)
        if not total:
            continue
        pop = population_by_cell.get(h3, 0.0)
        winner, best = pulls[0]
        for lid, pull in pulls:
            expected[lid] += pop * pull / total
            if pull > best:
                winner, best = lid, pull
        winner_by_cell[h3] = winner
    return HuffResult(expected=expected, winner_by_cell=winner_by_cell)
