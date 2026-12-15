"""Demand against open facilities: coverage, what each facility alone holds,
and what each candidate adds, cross-checked against recomputing coverage
without it or with it."""

from __future__ import annotations

import random

import pytest

from traveltime_mcp.core.adequacy import Times, margins

STANDARD = 1000
MEMBERS = [("m1", 1.0), ("m2", 1.0), ("m3", 1.0)]
OPEN = ["p1", "p2"]
TIMES: Times = {
    "m1": {"p1": 300, "p2": 1500, "c3": 100},
    "m2": {"p1": 900},
    "m3": {"p1": 1800, "p2": 3000, "c1": 500, "c2": 1500},
}


def test_coverage_and_each_members_nearest_past_the_standard_too() -> None:
    found = margins(MEMBERS, OPEN, [], TIMES, STANDARD)
    assert (found.covered, found.total) == (2, 3)
    assert found.pct(found.covered) == pytest.approx(66.6667, abs=1e-3)
    m1, _, m3 = found.access
    assert (m1.nearest, m1.within, m1.covered) == ("p1", 1, True)
    # m3's nearest (p1, 30 min) is past the standard, so it serves none.
    assert (m3.nearest, m3.nearest_s, m3.covered) == ("p1", 1800, False)
    assert [f.served for f in found.facilities] == [2, 0]


@pytest.mark.parametrize(("seconds", "covered"), [(STANDARD, True), (STANDARD + 1, False)])
def test_the_standard_is_inclusive(seconds: int, covered: bool) -> None:
    (access,) = margins([("m", 1.0)], OPEN, [], {"m": {"p1": seconds}}, STANDARD).access
    assert access.covered is covered and access.nearest == "p1"


def test_no_open_facility_leaves_everyone_uncovered_and_no_demand_is_no_nan() -> None:
    found = margins(MEMBERS, [], [], TIMES, STANDARD)
    assert found.covered == 0 and all(a.nearest is None for a in found.access)
    assert margins([], OPEN, [], {}, STANDARD).pct(0) == 0


def test_a_member_two_facilities_reach_is_lost_by_neither() -> None:
    found = margins([("m", 1.0)], ["a", "b"], [], {"m": {"a": 300, "b": 400}}, STANDARD)
    assert [f.sole for f in found.facilities] == [0, 0]
    # Were `a` dropped, its demand moves 100 s further, to `b`.
    assert [f.extra_travel_s for f in found.facilities] == [100, 0]


def test_candidates_count_who_they_newly_cover_and_who_they_reach() -> None:
    found = margins(MEMBERS, OPEN, ["c1", "c2", "c3"], TIMES, STANDARD)
    c1, c2, c3 = found.candidates
    assert (c1.newly_covered, c1.within_reach) == (1, 1)
    assert found.pct(c1.newly_covered) == pytest.approx(33.333, abs=1e-3)
    assert (c2.newly_covered, c2.within_reach) == (0, 0)  # too slow
    # c3 reaches only m1, already covered, and saves it 200 s.
    assert (c3.newly_covered, c3.within_reach, c3.saves_s) == (0, 1, 200)


def _nearest(times: Times, demand_id: str, open_ids: list[str], cutoff: float) -> float | None:
    row = times.get(demand_id, {})
    found = [row[f] for f in open_ids if f in row and row[f] <= cutoff]
    return min(found) if found else None


def _random_case(seed: int) -> tuple[list[tuple[str, float]], list[str], list[str], Times]:
    rand = random.Random(seed)
    demand = [(f"d{i}", float(rand.randint(1, 50))) for i in range(25)]
    open_ids, candidates = ["a", "b", "c", "d"], ["x", "y", "z"]
    times = {
        d: {f: rand.randint(60, 2400) for f in [*open_ids, *candidates] if rand.random() < 0.6}
        for d, _ in demand
    }
    return demand, open_ids, candidates, times


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_each_margin_matches_coverage_recomputed_without_or_with_it(seed: int) -> None:
    demand, open_ids, candidates, times = _random_case(seed)
    cutoff = 1200
    found = margins(demand, open_ids, candidates, times, cutoff)

    def covered(ids: list[str]) -> float:
        return sum(w for d, w in demand if _nearest(times, d, ids, cutoff) is not None)

    def travel(ids: list[str], among: list[tuple[str, float]]) -> float:
        return sum(w * (_nearest(times, d, ids, cutoff) or 0) for d, w in among)

    base = covered(open_ids)
    assert found.covered == pytest.approx(base)
    for f in found.facilities:
        rest = [x for x in open_ids if x != f.id]
        assert f.sole == pytest.approx(base - covered(rest))
        # Those still covered without it travel further by exactly its margin.
        kept = [(d, w) for d, w in demand if _nearest(times, d, rest, cutoff) is not None]
        assert f.extra_travel_s == pytest.approx(travel(rest, kept) - travel(open_ids, kept))
    for c in found.candidates:
        assert c.newly_covered == pytest.approx(covered([*open_ids, c.id]) - base)
        assert c.within_reach == pytest.approx(covered([c.id]))
        already = [(d, w) for d, w in demand if _nearest(times, d, open_ids, cutoff) is not None]
        assert c.saves_s == pytest.approx(travel(open_ids, already) - travel([*open_ids, c.id], already))
