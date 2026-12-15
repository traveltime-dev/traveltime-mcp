from __future__ import annotations

import math
from typing import Literal

Decay = Literal["power", "exponential", "linear"]

# A site on top of its customers must neither divide by zero nor take them all.
MIN_SECONDS = 60


def gravity(
    seconds: float,
    attractiveness: float,
    *,
    alpha: float = 1.0,
    beta: float = 2.0,
    decay: Decay = "power",
) -> float:
    """A site's pull on a customer `seconds` away: `attractiveness**alpha`
    discounted by `seconds**beta` (power), `e**(beta × minutes)`
    (exponential) or `seconds` (linear)."""
    t = max(seconds, MIN_SECONDS)
    pull = math.pow(attractiveness, alpha)
    if decay == "exponential":
        # Per minute: per-second rates would underflow for any usable beta.
        return pull * math.exp(-beta * t / 60)
    if decay == "linear":
        return pull / t
    return pull / math.pow(t, beta)
