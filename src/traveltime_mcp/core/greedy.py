"""Greedy construction.

Start from the required set, repeatedly add the candidate with the best
gain_of_add until |chosen| = p or candidates run out. With ``jitter`` the pick
is uniform among the top-3 POSITIVE gains (for diversified restarts); without
it, the strict best (ties -> lower facility index, since candidates are
evaluated in the given order and only a strictly better gain displaces the
incumbent). Deterministic given ``rng``.
"""

from __future__ import annotations

import random

from traveltime_mcp.core.evaluators import SwapEvaluator


def _best_idx(gains: list[tuple[int, int, float]]) -> int:
    """gains: (j, idx, gain). Returns the position of the strict max gain."""
    best = 0
    for k in range(1, len(gains)):
        if gains[k][2] > gains[best][2]:
            best = k
    return best


def greedy_construct(
    ev: SwapEvaluator,
    required: list[int],
    candidates: list[int],
    p: int,
    rng: random.Random,
    jitter: bool,
) -> list[int]:
    chosen = list(required)
    ev.init(chosen)
    remaining = [j for j in candidates if j not in chosen]

    while len(chosen) < p and remaining:
        gains = [(j, idx, ev.gain_of_add(j)) for idx, j in enumerate(remaining)]
        if jitter:
            positive = sorted((g for g in gains if g[2] > 0), key=lambda g: g[2], reverse=True)
            if positive:
                top = positive[:3]
                pick_idx = rng.choice(top)[1]
            else:
                pick_idx = _best_idx(gains)
        else:
            pick_idx = _best_idx(gains)
        pick = remaining[pick_idx]
        remaining.pop(pick_idx)
        chosen.append(pick)
        ev.apply_add(pick)
    return chosen
