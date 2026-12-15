"""Each point of a travel-time matrix against the other side: how many it
reaches and is nearest for, and its times over those it reaches."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from statistics import median

from traveltime_mcp.core.points import Point

# The minute thresholds a summary counts at, cut at the search's limit.
LADDER_MINUTES = (15, 30, 45, 60, 90, 120)


def ladder(travel_time_s: int) -> tuple[int, ...]:
    """The rungs at or under the limit; a limit under the first rung is one
    rung, at the limit."""
    return tuple(m for m in LADDER_MINUTES if m * 60 <= travel_time_s) or (travel_time_s // 60,)


def spread(seconds: Sequence[int]) -> tuple[int | None, float | None, int | None]:
    """The mean, median and worst of a place's travel times; all None when
    nobody reaches it."""
    if not seconds:
        return None, None, None
    return round(sum(seconds) / len(seconds)), median(seconds), max(seconds)


@dataclass(frozen=True)
class PointSummary:
    """One point against the other side. `reached` is how many of the other
    side it pairs with, `nearest_for` how many of them have it as their
    nearest. The times are over the points reached; `within` counts them at
    each rung of the ladder. `common_mean_s` is the mean over only the other
    side's common points (see `MatrixSummary`), so points compare like for
    like; set only when the points reached are not all reached by the same
    points."""

    id: str
    name: str | None
    reached: int
    nearest_for: int
    nearest: str | None
    nearest_s: int | None
    mean_s: int | None
    median_s: float | None
    worst_s: int | None
    within: dict[int, int]
    common_mean_s: int | None = None
    role: str | None = None


@dataclass(frozen=True)
class MatrixSummary:
    """Per-point summaries of both sides, in listed order. `common_origins`
    are the origins that reach every reached destination (who a
    destination's `common_mean_s` averages over), `common_destinations` the
    reverse."""

    by_origin: tuple[PointSummary, ...]
    by_destination: tuple[PointSummary, ...]
    ladder: tuple[int, ...]
    common_origins: tuple[str, ...]
    common_destinations: tuple[str, ...]

    @property
    def unreached_origins(self) -> list[str]:
        return [r.id for r in self.by_origin if not r.reached]

    @property
    def unreached_destinations(self) -> list[str]:
        return [r.id for r in self.by_destination if not r.reached]


def nearest_id(row: Mapping[str, int]) -> str | None:
    # A tie goes to the point listed first: each row is in listed order.
    return min(row, key=row.__getitem__) if row else None


def _side(
    points: Sequence[Point],
    times: Mapping[str, Mapping[str, int]],
    other_times: Mapping[str, Mapping[str, int]],
    rungs: tuple[int, ...],
) -> tuple[list[PointSummary], tuple[str, ...]]:
    """Each point's summary from `times` (its reachable pairs), and the other
    side's common points (see `MatrixSummary`). A point is nearest for the
    others whose own nearest names it, so the two sides agree on a tie."""
    nearest_for: dict[str, int] = {}
    for row in other_times.values():
        if (best := nearest_id(row)) is not None:
            nearest_for[best] = nearest_for.get(best, 0) + 1
    ids = [p.id or "" for p in points]
    # Points nobody reaches are reported as unreached; leaving them out keeps
    # one of them from emptying everyone else's like-for-like comparison.
    reached = [times[pid] for pid in ids if times.get(pid)]
    common = tuple(o for o in other_times if all(o in row for row in reached)) if reached else ()
    uneven = any(len(row) != len(common) for row in reached)
    rows = []
    for p, pid in zip(points, ids, strict=True):
        row = times.get(pid) or {}
        secs = list(row.values())
        nearest = nearest_id(row)
        shared = [row[o] for o in common] if row else []
        mean_s, median_s, worst_s = spread(secs)
        rows.append(
            PointSummary(
                id=pid,
                name=p.name,
                reached=len(secs),
                nearest_for=nearest_for.get(pid, 0),
                nearest=nearest,
                nearest_s=row[nearest] if nearest else None,
                mean_s=mean_s,
                median_s=median_s,
                worst_s=worst_s,
                within={m: sum(s <= m * 60 for s in secs) for m in rungs},
                common_mean_s=round(sum(shared) / len(shared)) if uneven and shared else None,
            )
        )
    return rows, common


def summarise(
    origins: Sequence[Point],
    destinations: Sequence[Point],
    times: Mapping[str, Mapping[str, int]],
    limit_s: int,
    roles: Mapping[str, str] | None = None,
) -> MatrixSummary:
    """Each point of both sides against the other. Destinations with a role
    (adequacy's facilities and candidates) are summarised among their own
    role, so a facility's `nearest_for` counts members it is the nearest
    facility for; the origins, and `common_origins`, are measured against the
    first role."""
    if roles:
        order = list(dict.fromkeys(roles[d.id or ""] for d in destinations))
        parts = [
            summarise(origins, [d for d in destinations if roles[d.id or ""] == r], times, limit_s)
            for r in order
        ]
        return replace(
            parts[0],
            by_destination=tuple(
                replace(row, role=r)
                for r, part in zip(order, parts, strict=True)
                for row in part.by_destination
            ),
        )
    dest_ids = [d.id or "" for d in destinations]
    # Every row in listed order, so a tie goes the same way on both sides.
    forward: dict[str, dict[str, int]] = {}
    for o in origins:
        row = times.get(o.id or "") or {}
        forward[o.id or ""] = {d: s for d in dest_ids if (s := row.get(d)) is not None}
    backward: dict[str, dict[str, int]] = {d: {} for d in dest_ids}
    for o_id, row in forward.items():
        for d, s in row.items():
            backward[d][o_id] = s
    rungs = ladder(limit_s)
    by_origin, common_dests = _side(origins, forward, backward, rungs)
    by_dest, common_origins = _side(destinations, backward, forward, rungs)
    return MatrixSummary(
        by_origin=tuple(by_origin),
        by_destination=tuple(by_dest),
        ladder=rungs,
        common_origins=common_origins,
        common_destinations=common_dests,
    )
