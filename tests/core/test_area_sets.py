"""Set algebra over stored areas' cells."""

from __future__ import annotations

import h3
import pytest

from traveltime_mcp.core import area_sets
from traveltime_mcp.core.area_sets import Operand, combine
from traveltime_mcp.errors import InputError

PARENT = h3.latlng_to_cell(50.26, -5.05, 8)
KIDS = sorted(h3.cell_to_children(PARENT, 9))
NEIGHBOUR = next(c for c in h3.grid_disk(PARENT, 1) if c != PARENT)


def _op(label, cells):
    return Operand(label, dict(cells))


def test_difference_is_first_minus_the_rest_and_keeps_first_values():
    county = _op("county", dict.fromkeys(KIDS[:5]))
    covered = _op("covered", {KIDS[0]: 300, KIDS[1]: 600})
    out = combine("difference", [county, covered])
    assert out.cells == dict.fromkeys(KIDS[2:5])
    assert not out.timed


def test_intersection_takes_the_fastest_time_among_timed_operands():
    a = _op("a", {KIDS[0]: 900, KIDS[1]: 100})
    b = _op("b", {KIDS[0]: 300, KIDS[2]: 50})
    assert combine("intersection", [a, b]).cells == {KIDS[0]: 300}


def test_union_mixing_catchment_and_study_region_counts_untimed_cells():
    catchment = _op("c", {KIDS[0]: 120})
    region = _op("r", dict.fromkeys(KIDS[:3]))
    out = combine("union", [catchment, region])
    assert out.cells == {KIDS[0]: 120, KIDS[1]: None, KIDS[2]: None}
    assert out.timed and out.untimed_cells == 2


def test_coarser_operand_is_refined_to_the_finest_resolution():
    coarse = _op("coarse", {PARENT: 400})
    fine = _op("fine", dict.fromkeys(KIDS[:2]))
    out = combine("difference", [coarse, fine])
    assert out.resolution == 9
    assert out.refined == ["coarse"]
    assert out.cells == dict.fromkeys(KIDS[2:], 400)


def test_different_resolutions_never_meet_as_the_empty_set():
    """Without refining, a res-8 and a res-9 area share no ids at all."""
    out = combine("intersection", [_op("a", {PARENT: 60}), _op("b", {KIDS[3]: 90})])
    assert set(out.cells) == {KIDS[3]}


def test_a_native_fine_time_beats_an_inherited_coarse_one():
    coarse = _op("coarse", {PARENT: 60})
    fine = _op("fine", {KIDS[3]: 400})
    assert combine("union", [coarse, fine]).cells[KIDS[3]] == 400


def test_same_area_twice_is_fine():
    a = _op("a", {KIDS[0]: 60})
    assert combine("union", [a, a]).cells == {KIDS[0]: 60}


def test_one_operand_comes_back_as_is():
    out = combine("union", [_op("cells", dict.fromkeys(KIDS[:2]))])
    assert out.cells == dict.fromkeys(KIDS[:2])


def test_refinement_past_the_cap_is_refused(monkeypatch):
    monkeypatch.setattr(area_sets, "MAX_CELLS", 10)
    with pytest.raises(InputError, match="over the 10 limit"):
        combine("union", [_op("a", {PARENT: 1, NEIGHBOUR: 1}), _op("b", {KIDS[0]: 1})])


def test_an_empty_operand_is_the_empty_set_not_an_error():
    a = _op("a", {KIDS[0]: 60, KIDS[1]: 90})
    empty = _op("b", {})
    union = combine("union", [a, empty])
    assert union.cells == a.cells and union.empty == ["b"]
    assert combine("difference", [a, empty]).cells == a.cells
    assert combine("intersection", [a, empty]).cells == {}
    assert combine("difference", [empty, a]).cells == {}


def test_only_empty_operands_are_refused_by_name():
    with pytest.raises(InputError, match="a, b hold"):
        combine("union", [_op("a", {}), _op("b", {})])


def test_a_cell_without_a_time_never_wins_the_fastest_time():
    partial = _op("partial", {KIDS[0]: 120, KIDS[1]: None})
    other = _op("other", {KIDS[0]: 600, KIDS[1]: 300})
    out = combine("intersection", [partial, other])
    assert out.cells == {KIDS[0]: 120, KIDS[1]: 300}
    assert out.untimed_cells == 0


def test_cells_without_a_time_survive_refinement():
    partial = _op("partial", {PARENT: None, NEIGHBOUR: 200})
    fine = _op("fine", {KIDS[0]: 500})
    out = combine("union", [partial, fine])
    assert out.cells[KIDS[0]] == 500
    assert {h for h, s in out.cells.items() if s is None} == set(KIDS[1:])


def test_a_result_of_only_untimed_cells_is_untimed():
    partial = _op("partial", {KIDS[0]: 120, KIDS[1]: None})
    region = _op("region", {KIDS[1]: None})
    out = combine("intersection", [partial, region])
    assert out.cells == {KIDS[1]: None}
    assert not out.timed
