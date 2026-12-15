"""Demand against a set of open facilities within a cutoff: who is covered,
what each facility alone holds, and what each candidate would add.

One calculation serves a network-adequacy audit (each member weighs 1) and
an allocation's margins (demand weights). Times may run past the cutoff, so a
point's nearest facility is known even when it is not covered.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

# demand id -> facility id -> seconds (reachable pairs only).
Times = Mapping[str, Mapping[str, float]]


@dataclass(frozen=True)
class Access:
    """One demand point: its nearest open facility within the times, and how
    many open facilities are within the cutoff."""

    id: str
    weight: float
    nearest: str | None
    nearest_s: float | None
    within: int

    @property
    def covered(self) -> bool:
        return self.within > 0


@dataclass(frozen=True)
class FacilityMargin:
    id: str
    # Weight it is the nearest within-cutoff facility for.
    served: float
    # Weight no other open facility reaches within the cutoff: lost were it alone to close.
    sole: float
    # Weight × seconds the rest of its demand would travel further, moving to the next nearest.
    extra_travel_s: float


@dataclass(frozen=True)
class CandidateGain:
    id: str
    # Uncovered weight it reaches within the cutoff.
    newly_covered: float
    # All the weight within the cutoff of it, covered or not.
    within_reach: float
    # Weight × seconds saved for covered demand it is nearer to than any open facility.
    saves_s: float


@dataclass(frozen=True)
class Margins:
    access: tuple[Access, ...]
    # In the order the open facilities and candidates were given.
    facilities: tuple[FacilityMargin, ...]
    candidates: tuple[CandidateGain, ...]
    total: float
    covered: float

    def pct(self, weight: float) -> float:
        """`weight` as a percentage of all the demand."""
        return 100 * weight / self.total if self.total else 0.0


def margins(
    demand: Sequence[tuple[str, float]],
    open_ids: Sequence[str],
    candidate_ids: Sequence[str],
    times: Times,
    cutoff_s: float,
) -> Margins:
    """`demand` (id, weight) against `open_ids` within `cutoff_s`, and what
    each of `candidate_ids` would add alone. Ties go to the facility listed first."""
    served = dict.fromkeys(open_ids, 0.0)
    sole = dict.fromkeys(open_ids, 0.0)
    extra = dict.fromkeys(open_ids, 0.0)
    newly = dict.fromkeys(candidate_ids, 0.0)
    within_reach = dict.fromkeys(candidate_ids, 0.0)
    saves = dict.fromkeys(candidate_ids, 0.0)
    access: list[Access] = []
    covered = 0.0
    for demand_id, weight in demand:
        row = times.get(demand_id) or {}
        nearest: tuple[float, str] | None = None
        near: list[tuple[float, str]] = []
        for f in open_ids:
            if (t := row.get(f)) is None:
                continue
            if nearest is None or t < nearest[0]:
                nearest = (t, f)
            if t <= cutoff_s:
                near.append((t, f))
        # Stable, so a tie keeps the order given.
        near.sort(key=lambda pair: pair[0])
        access.append(
            Access(
                demand_id,
                weight,
                nearest[1] if nearest else None,
                nearest[0] if nearest else None,
                len(near),
            )
        )
        if near:
            covered += weight
            first_s, first = near[0]
            served[first] += weight
            if len(near) == 1:
                sole[first] += weight
            else:
                extra[first] += weight * (near[1][0] - first_s)
        for c in candidate_ids:
            if (t := row.get(c)) is None or t > cutoff_s:
                continue
            within_reach[c] += weight
            if not near:
                newly[c] += weight
            elif t < near[0][0]:
                saves[c] += weight * (near[0][0] - t)
    return Margins(
        access=tuple(access),
        facilities=tuple(FacilityMargin(f, served[f], sole[f], extra[f]) for f in open_ids),
        candidates=tuple(CandidateGain(c, newly[c], within_reach[c], saves[c]) for c in candidate_ids),
        total=sum(weight for _, weight in demand),
        covered=covered,
    )
