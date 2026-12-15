"""The pure group scorer: the mode suggested to each person, places scored
and ranked under each objective, and grids read place first."""

from __future__ import annotations

import itertools
from typing import get_args

import h3

from traveltime_mcp.clients.traveltime import Mode
from traveltime_mcp.core.meet import (
    ACTIVE_BONUS_S,
    MODE_LABEL,
    MODE_NAME,
    PARKING_PENALTY_S,
    places_reached,
    rank_cells,
    rank_places,
    reached_at_centre,
    recommend_mode,
    sample_evenly,
    score_place,
)


def test_every_mode_has_a_label_and_a_name() -> None:
    assert set(MODE_LABEL) == set(MODE_NAME) == set(get_args(Mode))


# --- recommend_mode --------------------------------------------------------------------------


def test_a_short_walk_beats_a_slightly_faster_drive() -> None:
    mode, reason = recommend_mode({"walking": 480, "driving": 360})
    assert mode == "walking"
    assert reason == "8-min walk — 2 min slower than drive, but no parking"


def test_a_much_faster_drive_still_wins() -> None:
    assert recommend_mode({"walking": 3000, "driving": 1080})[0] == "driving"


def test_transit_over_a_drive_says_no_parking() -> None:
    # drive 18 min + parking = 23 > transit 22.
    mode, reason = recommend_mode({"public_transport": 1320, "driving": 1080})
    assert mode == "public_transport" and "no parking" in reason


def test_one_option_justifies_nothing() -> None:
    assert recommend_mode({"driving": 600}) == ("driving", "10-min drive")
    assert recommend_mode({"train": 600}) == ("train", "10-min train")


def test_the_penalty_and_the_bonus_flip_a_four_minute_gap() -> None:
    assert 600 - ACTIVE_BONUS_S < 360 + PARKING_PENALTY_S
    assert recommend_mode({"walking": 600, "driving": 360})[0] == "walking"


# --- rank_cells: fairest vs least total ------------------------------------------------------


def test_fairest_and_least_total_can_disagree() -> None:
    """X: 10, 10, 40 (worst 40, total 60); Y: 25 each (worst 25, total 75)."""
    grids = {
        "a": {"walking": {"X": 10, "Y": 25}},
        "b": {"walking": {"X": 10, "Y": 25}},
        "c": {"walking": {"X": 40, "Y": 25}},
    }
    ranking = rank_cells(grids)
    assert ranking.reachable_by_all
    assert [s.id for s in ranking.fairest] == ["Y", "X"]
    assert [s.id for s in ranking.least_total] == ["X", "Y"]


def test_each_person_is_scored_on_their_fastest_mode() -> None:
    grids = {
        "a": {"walking": {"X": 480}, "driving": {"X": 360}},
        "b": {"public_transport": {"X": 1320}, "driving": {"X": 1080}},
    }
    (x,) = rank_cells(grids).fairest
    assert (x.worst_s, x.combined_s, x.reach_count) == (1080, 1440, 2)
    assert x.times["a"] == {"walking": 480, "driving": 360}


def test_with_no_common_cell_the_cells_most_people_reach_are_ranked() -> None:
    grids = {
        "a": {"walking": {"X": 300, "Z": 100}},
        "b": {"walking": {"Y": 300, "Z": 900}},
        "c": {"walking": {"X": 300}},
    }
    ranking = rank_cells(grids)
    assert not ranking.reachable_by_all
    assert {s.id for s in ranking.fairest} == {"X", "Z"} and all(s.reach_count == 2 for s in ranking.fairest)
    assert rank_cells({"a": {}, "b": {"walking": {"X": 60}}}).reachable_by_all is False
    assert rank_cells({}).fairest == []


def test_rank_cells_agrees_with_a_brute_force_over_every_cell() -> None:
    cells = ["c0", "c1", "c2", "c3", "c4"]
    grids = {
        # Walking reaches the even cells only; nobody reaches the cells where (i + k) % 3 == 0.
        p: {
            m: {
                c: (i * 7 + j * 11 + k * 13) % 50 * 60 + 60
                for k, c in enumerate(cells)
                if (i + k) % 3 and (j or k % 2 == 0)
            }
            for j, m in enumerate(("walking", "driving"))
        }
        for i, p in enumerate(("a", "b", "c", "d"))
    }

    def times(cell: str) -> list[int]:
        return [
            min(t[cell] for t in modes.values() if cell in t)
            for modes in grids.values()
            if any(cell in t for t in modes.values())
        ]

    most = max(len(times(c)) for c in cells)
    pool = [c for c in cells if len(times(c)) == most]
    ranking = rank_cells(grids)
    assert len(pool) == 3 and not ranking.reachable_by_all
    worst = {c: max(times(c)) for c in pool}
    total = {c: sum(times(c)) for c in pool}
    assert [s.id for s in ranking.fairest] == sorted(pool, key=lambda c: (worst[c], total[c], c))
    assert [s.id for s in ranking.least_total] == sorted(pool, key=lambda c: (total[c], worst[c], c))


# --- score_place / rank_places ---------------------------------------------------------------


def test_a_place_is_scored_over_only_the_people_it_reaches() -> None:
    s = score_place("hq", {"a": {"driving": 600, "walking": 300}, "b": {"driving": 1200}, "c": {}})
    assert (s.reach_count, s.worst_s, s.combined_s, s.mean_s, s.median_s) == (2, 1200, 1500, 750, 750)
    assert set(s.times) == {"a", "b"}
    assert score_place("nowhere", {"a": {}}).worst_s is None


def test_each_objective_orders_places_its_own_way() -> None:
    fair = score_place("fair", {"a": {"driving": 900}, "b": {"driving": 900}})
    central = score_place("central", {"a": {"driving": 100}, "b": {"driving": 1000}})
    wide = score_place("wide", {"a": {"driving": 1200}, "b": {"driving": 1500}, "c": {"driving": 1500}})
    nobody = score_place("nobody", {"a": {}})
    for places in itertools.permutations([nobody, central, fair, wide]):
        # More people reached always leads; nobody reached always trails.
        assert [p.id for p in rank_places(places, "fairest")] == ["wide", "fair", "central", "nobody"]
        assert [p.id for p in rank_places(places, "least_total")] == ["wide", "central", "fair", "nobody"]
        assert [p.id for p in rank_places(places, "most_within_budget")] == [
            "wide",
            "central",
            "fair",
            "nobody",
        ]


# --- grids place first -----------------------------------------------------------------------


def test_areas_keep_each_persons_fastest_time_per_mode_into_any_cell() -> None:
    a = h3.latlng_to_cell(51.5, -0.12, 8)
    parent = h3.cell_to_parent(a, 6)
    b = next(c for c in h3.cell_to_children(parent, 8) if c != a)
    far = h3.latlng_to_cell(51.9, -0.05, 8)
    grids = {"e1": {"driving": {a: 600, b: 300, far: 900}, "walking": {a: 1200}}}
    areas = places_reached(grids, 6)
    assert areas[parent] == {"e1": {"driving": 300, "walking": 1200}}
    assert areas[h3.cell_to_parent(far, 6)] == {"e1": {"driving": 900}}
    assert places_reached(grids)[a] == {"e1": {"driving": 600, "walking": 1200}}


def test_reached_at_centre_counts_each_person_once_by_any_mode() -> None:
    area = h3.latlng_to_cell(51.5, -0.12, 6)
    centre = h3.cell_to_center_child(area, 8)
    edge = next(c for c in h3.cell_to_children(area, 8) if c != centre)
    grids = {
        "both": {"driving": {centre: 300}, "walking": {centre: 900}},
        "on foot": {"driving": {edge: 300}, "walking": {centre: 600}},
        "edge only": {"driving": {edge: 300}},
    }
    assert reached_at_centre(grids, [area], 8) == {area: 2}


def test_sample_evenly() -> None:
    assert sample_evenly([1, 2, 3], 3) == [1, 2, 3]
    assert sample_evenly([1, 2], 5) == [1, 2]
    assert sample_evenly(list(range(10)), 5) == [0, 2, 4, 6, 8]
