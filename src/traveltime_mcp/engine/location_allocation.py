"""Choosing facilities over a stored travel-time matrix: one of seven problem
types, weighing demand by each origin's weight. No search is sent."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from traveltime_mcp.core.adequacy import CandidateGain, FacilityMargin, margins
from traveltime_mcp.core.gravity import Decay
from traveltime_mcp.core.solve import solve
from traveltime_mcp.core.solver_types import (
    DemandInput,
    FacilityInput,
    FacilityKind,
    ImpedanceTransform,
    ProblemType,
    Solution,
    SolverProblem,
)
from traveltime_mcp.engine.matrix import point_id
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import Matrix

# The types that find the count rather than take one.
COUNTING: set[ProblemType] = {"min-facilities", "target-share"}
_USES_DECAY: set[ProblemType] = {"p-median", "attendance", "market-share", "target-share"}


@dataclass(frozen=True)
class Allocation:
    """The solver's answer at `cutoff_s`, and its margins within the cutoff:
    each chosen facility were it alone dropped (in chosen order), the demand
    weight no chosen facility reaches, and the unchosen candidate that gains
    most (uncovered demand reached first, then travel saved), if any does."""

    solution: Solution
    cutoff_s: int
    dropped: tuple[FacilityMargin, ...]
    uncovered: float
    next_best: CandidateGain | None
    # Destinations that may be chosen: all but competitors not also required.
    choosable: int
    # A network-adequacy matrix's existing facilities, kept open because no
    # `required_ids` were given.
    kept: tuple[str, ...]


def allocate(
    matrix: Matrix,
    problem_type: ProblemType,
    *,
    ref: str,
    facility_count: int = 1,
    cutoff_minutes: int | None = None,
    decay_kind: Decay = "linear",
    decay_beta: float = 2.0,
    default_capacity: float = 1000.0,
    target_share_pct: float | None = None,
    required_ids: Sequence[str] | None = None,
    competitor_ids: Sequence[str] = (),
) -> Allocation:
    """Choose `facility_count` of `matrix`'s destinations (`ref`, its id, for
    refusals) for its origins. A destination's `attractiveness` (else its
    `weight`) is its pull on the market-share types, its `capacity` its own
    for `capacitated`. Without `required_ids`, a network-adequacy matrix's
    existing facilities not in `competitor_ids` are required."""
    competitors = set(competitor_ids)
    roles = matrix.roles or {}
    kept = (
        ()
        if required_ids is not None
        else tuple(i for i, r in roles.items() if r == "facility" and i not in competitors)
    )
    required = set(kept if required_ids is None else required_ids)
    known = [point_id(d) for d in matrix.destinations]
    if unknown := sorted((required | competitors) - set(known)):
        listed = ", ".join(f"`{i}`" for i in sorted(known)[:20])
        if len(known) > 20:
            listed += f", … ({len(known):,} total)"
        raise InputError(
            f"No destination in `{ref}` matches {', '.join(repr(u) for u in unknown)}. "
            f"Its destination ids are: {listed}."
        )
    counting = problem_type in COUNTING
    if not counting and facility_count < 1:
        raise InputError("facility_count must be at least 1.")
    if not counting and len(required) > facility_count:
        raise InputError(
            f"`{ref}` has {len(kept)} existing facilities, kept open, and facility_count is "
            f"{facility_count}: count them in facility_count, or pass `required_ids` (`[]` lets any close)."
            if kept
            else f"{len(required)} required_ids is more than facility_count {facility_count}: raise "
            "facility_count or require fewer."
        )
    choosable = len(known) - len(competitors - required)
    if not choosable:
        raise InputError(f"Every destination of `{ref}` is a competitor, so none is left to choose.")
    if problem_type in _USES_DECAY and decay_kind != "linear" and decay_beta <= 0:
        raise InputError(f"decay_beta must be above 0 for {decay_kind} decay; got {decay_beta:g}.")
    if problem_type == "target-share" and not (target_share_pct and 0 < target_share_pct <= 100):
        raise InputError("target-share needs target_share_pct, above 0 and at most 100.")

    demand = [DemandInput(point_id(o), 1.0 if o.weight is None else o.weight) for o in matrix.origins]
    facilities = []
    for d in matrix.destinations:
        fid = point_id(d)
        kind: FacilityKind = (
            ("existing" if roles.get(fid) == "facility" else "required")
            if fid in required
            else "competitor"
            if fid in competitors
            else "candidate"
        )
        pull = d.attractiveness if d.attractiveness is not None else d.weight
        facilities.append(FacilityInput(fid, kind, 1.0 if pull is None else pull, d.capacity))
    negative = [f"`{d.id}` ({d.weight:g})" for d in demand if d.weight < 0] + [
        f"`{f.id}` ({f.attractiveness:g})" for f in facilities if f.attractiveness < 0
    ]
    if negative:
        raise InputError(
            f"Weights must be 0 or more, and {', '.join(negative[:5])} are not: fix them in the "
            "points and measure the matrix again."
        )

    cutoff_s = cutoff_minutes * 60 if cutoff_minutes is not None else matrix.travel_time_s
    solution = solve(
        SolverProblem(
            type=problem_type,
            p=None if counting else facility_count,
            cutoff_sec=cutoff_s,
            transform=ImpedanceTransform(decay_kind, decay_beta) if problem_type in _USES_DECAY else None,
            default_capacity=default_capacity,
            target_share_pct=target_share_pct,
        ),
        facilities,
        demand,
        matrix.times,
    )
    chosen = solution.chosen_facility_ids
    found = margins(
        [(d.id, d.weight) for d in demand],
        chosen,
        [f for f in known if f not in chosen and f not in competitors],
        matrix.times,
        cutoff_s,
    )
    best = max(found.candidates, key=lambda c: (c.newly_covered, c.saves_s), default=None)
    return Allocation(
        solution=solution,
        cutoff_s=cutoff_s,
        dropped=found.facilities,
        uncovered=found.total - found.covered,
        next_best=best if best is not None and (best.newly_covered or best.saves_s) else None,
        choosable=choosable,
        kept=kept,
    )
