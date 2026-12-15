"""Impedance transforms and decay functions.

Unit note: inputs are SECONDS. Power uses seconds as-is (t**beta is scale-free
up to a constant factor, which cancels in every ratio the solver takes).
Exponential is scaled to MINUTES first — e**(beta*t) with per-second t would
overflow for any usable beta, whereas per-minute beta ~ 0.1-2 is the usual range.
"""

from __future__ import annotations

import math

from traveltime_mcp.core.solver_types import ImpedanceTransform


def transform_cost(t: float, tr: ImpedanceTransform) -> float:
    if tr.kind == "linear":
        return t
    if tr.kind == "power":
        return math.pow(t, tr.beta)
    return math.exp(tr.beta * (t / 60))


def attendance_fraction(t: float, cutoff_sec: float, tr: ImpedanceTransform) -> float:
    """Fraction of a demand point's weight that attends a facility ``t`` seconds
    away: 1 at t=0, falling to 0 at the cutoff.

    A higher ``beta`` decays faster — fewer distant visitors — the same
    direction ``gravity`` moves in. This cannot be built out of
    ``transform_cost``: that is a *cost*, rising with t, so normalising it
    would make a bigger beta flatten the curve and raise attendance instead.
    Power gives the linear ramp at beta 1; exponential approaches it as beta
    approaches 0.
    """
    if cutoff_sec <= 0:
        # Degenerate: everything at or inside the cutoff attends fully.
        return 1 if t <= cutoff_sec else 0
    if t >= cutoff_sec:
        return 0
    if t <= 0:
        return 1
    if tr.kind == "exponential":
        at_t = math.exp(-tr.beta * (t / 60))
        at_cutoff = math.exp(-tr.beta * (cutoff_sec / 60))
        if at_cutoff == 1:  # beta 0 — the linear limit
            return 1 - t / cutoff_sec
        return (at_t - at_cutoff) / (1 - at_cutoff)
    if tr.kind == "power":
        return math.pow(1 - t / cutoff_sec, tr.beta)
    return 1 - t / cutoff_sec
