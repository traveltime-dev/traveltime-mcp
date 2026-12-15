"""Characterization tests for ``core/huff.py``.

Expectations were captured from a reference implementation on small
fixtures. If these drift, find what changed in ``core/huff.py`` before
touching them.
"""

from __future__ import annotations

import math

from traveltime_mcp.core.huff import (
    assign_nearest,
    huff_market_shares,
    union_cells,
)

# Shared reachability fixture — keyed by location index string, one isochrone
# per location.
RESULTS = {
    "0": {"a": 300, "b": 600, "c": 120},
    "1": {"b": 200, "c": 900, "d": 300},
    "2": {"c": 120, "e": 50},
}


def test_union_cells_insertion_order():
    assert union_cells(RESULTS) == ["a", "b", "c", "d", "e"]


def test_assign_nearest_matches_reference():
    nearest = assign_nearest(RESULTS)
    # {a:{0,300}, b:{1,200}, c:{0,120}, d:{1,300}, e:{2,50}}.
    # Cell `c` is a 120s tie between loc 0 and loc 2 — the first (loc 0) keeps it.
    assert {h: (n.location_id, n.seconds) for h, n in nearest.items()} == {
        "a": ("0", 300),
        "b": ("1", 200),
        "c": ("0", 120),
        "d": ("1", 300),
        "e": ("2", 50),
    }


def test_huff_market_shares_matches_reference():
    attractiveness = {"0": 50.0, "1": 120.0, "2": 8.0}
    population = {"a": 1000, "b": 500, "c": 2000, "d": 800, "e": 300}
    result = huff_market_shares(["0", "1", "2"], RESULTS, attractiveness, population, alpha=1.0, beta=2.0)
    # Expected customers captured from the reference implementation.
    assert math.isclose(result.expected["0"], 2685.0950689716065, rel_tol=1e-12)
    assert math.isclose(result.expected["1"], 1348.8295430017856, rel_tol=1e-12)
    assert math.isclose(result.expected["2"], 566.0753880266076, rel_tol=1e-12)
    assert result.winner_by_cell == {
        "a": "0",
        "b": "1",
        "c": "0",
        "d": "1",
        "e": "2",
    }
