"""Teitz-Bart vertex substitution.

Steepest-ascent variant: each pass scans every (remove in chosen minus
required, add in candidates minus chosen) pair and applies the single best
strictly-improving swap; stops when no swap improves or max_passes is hit. The
final (non-improving) scan counts as a pass.
"""

from __future__ import annotations

from dataclasses import dataclass

from traveltime_mcp.core.evaluators import SwapEvaluator

# Minimum improvement for a swap to be applied — guards against float noise
# cycling the search forever.
_MIN_GAIN = 1e-9


@dataclass
class TeitzBartResult:
    chosen: list[int]
    # Evaluator objective of the final set (maximize convention).
    objective: float
    passes: int
    swaps_applied: int


def teitz_bart(
    ev: SwapEvaluator,
    initial: list[int],
    required_set: frozenset[int] | set[int],
    candidates: list[int],
    max_passes: int,
) -> TeitzBartResult:
    chosen = list(initial)
    chosen_set = set(chosen)
    ev.init(chosen)
    passes = 0
    swaps_applied = 0

    while passes < max_passes:
        passes += 1
        best_gain = _MIN_GAIN
        best_remove = -1
        best_add = -1
        for remove in chosen:
            if remove in required_set:
                continue
            for add in candidates:
                if add in chosen_set:
                    continue
                gain = ev.gain_of_swap(remove, add)
                if gain > best_gain:
                    best_gain = gain
                    best_remove = remove
                    best_add = add
        if best_remove == -1:
            break
        ev.apply_swap(best_remove, best_add)
        chosen[chosen.index(best_remove)] = best_add
        chosen_set.discard(best_remove)
        chosen_set.add(best_add)
        swaps_applied += 1

    return TeitzBartResult(
        chosen=chosen,
        objective=ev.current(),
        passes=passes,
        swaps_applied=swaps_applied,
    )
