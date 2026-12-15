"""A provider network against a travel-time standard: who is covered, who is
lost if one facility closes, and which candidate lifts coverage most. One
matrix serves all three, searched past the standard so an uncovered
member's nearest time is known."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from traveltime_mcp.clients.traveltime import MATRIX_MAX_TRAVEL_TIME_S, Mode, Tier, TravelTimeClient
from traveltime_mcp.core.adequacy import Access, CandidateGain, FacilityMargin, Margins, margins
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.timing import Timing
from traveltime_mcp.engine.matrix import Measured, measure, point_id

Analysis = Literal["all", "coverage", "dropout", "optimize"]
# Members without a county are grouped under this.
NO_COUNTY = "—"


def searched_seconds(standard_s: int, tier: Tier) -> int:
    """How far the matrix searches: twice the standard, as far as the tier reaches."""
    return min(2 * standard_s, MATRIX_MAX_TRAVEL_TIME_S[tier])


def county(member: Point) -> str:
    return str(member.extra.get("county") or NO_COUNTY)


@dataclass(frozen=True)
class Adequacy:
    measured: Measured
    margins: Margins
    searched_s: int

    @property
    def uncovered(self) -> list[Access]:
        """The members no facility covers, worst first: those with none within
        the search, then the rest by their nearest time."""
        return sorted(
            (a for a in self.margins.access if not a.covered),
            key=lambda a: (a.nearest_s is not None, -(a.nearest_s or 0)),
        )

    @property
    def dropout(self) -> list[FacilityMargin]:
        """Each facility by the members only it covers, most first."""
        return sorted(self.margins.facilities, key=lambda f: -f.sole)

    @property
    def lifts(self) -> list[CandidateGain]:
        """Each candidate by the members it alone would newly cover, most first."""
        return sorted(self.margins.candidates, key=lambda c: -c.newly_covered)

    def by_county(self, members: Sequence[Point]) -> dict[str, tuple[int, int]]:
        """County → (covered, total), most covered first."""
        tallies: dict[str, tuple[int, int]] = {}
        for member, access in zip(members, self.margins.access, strict=True):
            covered, total = tallies.get(county(member), (0, 0))
            tallies[county(member)] = (covered + access.covered, total + 1)
        return dict(sorted(tallies.items(), key=lambda kv: -kv[1][0] / kv[1][1]))


async def network_adequacy(
    tt: TravelTimeClient,
    members: Sequence[Point],
    facilities: Sequence[Point],
    candidates: Sequence[Point],
    *,
    mode: Mode,
    timing: Timing,
    standard_s: int,
) -> Adequacy:
    """`members` against `facilities` at `standard_s`, and each of `candidates` added alone."""
    searched_s = searched_seconds(standard_s, timing.tier)
    measured = await measure(
        tt, members, [*facilities, *candidates], mode=mode, timing=timing, travel_time_s=searched_s
    )
    return Adequacy(
        measured=measured,
        margins=margins(
            [(point_id(m), 1.0) for m in members],
            [point_id(f) for f in facilities],
            [point_id(c) for c in candidates],
            measured.times,
            standard_s,
        ),
        searched_s=searched_s,
    )
