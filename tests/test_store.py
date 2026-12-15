"""The result store: records survive a restart, ids are checked by kind, and a
`cells_` result or one of its groups reads as an area."""

from __future__ import annotations

import pytest

from traveltime_mcp.core.points import Point
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import Area, Band, Cells, Geo, Group, Shape
from traveltime_mcp.results.store import ResultStore


def test_a_record_reads_back_whole_after_a_restart(tmp_path):
    area = Area(
        cells={"8928308280fffff": 300, "8928308280bffff": None},
        mode="driving",
        band=Band(lower_minutes=0, upper_minutes=10),
        origins=(Point(51.5, -0.1, id="a", source="geo:geo_1"),),
    )
    area_id = ResultStore(tmp_path).put(area, "an area")
    assert area_id.startswith("area_")
    again = ResultStore(tmp_path)
    assert again.require(area_id, Area) == area
    assert again.list_session() == []


def test_an_id_of_another_kind_or_none_at_all_is_refused(tmp_path):
    store = ResultStore(tmp_path)
    geo_id = store.put(Geo(point=Point(51.5, -0.1)), "a place")
    with pytest.raises(InputError, match="is a geo, expected area"):
        store.require(geo_id, Area)
    with pytest.raises(InputError, match="results://session"):
        store.require("area_0000000000000000", Area)
    assert store.get("../../etc/passwd") is None


def test_a_shape_is_refused_as_an_area_with_the_way_to_get_cells(tmp_path):
    store = ResultStore(tmp_path)
    shape_id = store.put(Shape(geometry=[], mode="driving", metres=5000), "a polygon")
    with pytest.raises(InputError, match="keeping `bands_metres`"):
        store.require_area(shape_id)


def test_a_cells_group_reads_as_an_area_and_only_seconds_stay_times(tmp_path):
    store = ResultStore(tmp_path)
    territories = Cells(
        value_label="seconds",
        groups=(
            Group(id="s0", name="North", cells={"a": 120.0, "b": 300.0}),
            Group(id="s1", name="South", cells={"b": 200.0, "c": None}),
        ),
    )
    cells_id = store.put(territories, "territories")
    assert store.require_area(f"{cells_id}/north").cells == {"a": 120, "b": 300}
    assert store.require_area(cells_id).cells == {"a": 120, "b": 200, "c": None}
    scores = store.put(Cells(value_label="score", groups=(Group(id="r", name="r", cells={"a": 0.7}),)), "s")
    assert store.require_area(scores).cells == {"a": None}
    with pytest.raises(InputError, match="has no group 'east'"):
        store.require_area(f"{cells_id}/east")
