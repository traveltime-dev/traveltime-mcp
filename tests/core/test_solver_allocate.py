"""Tests for ``core/allocate.py``."""

from __future__ import annotations

import pytest
from solver_fixture import (
    canonical_demand,
    canonical_facilities,
    canonical_matrix,
    matrix_from_table,
)

from traveltime_mcp.core.allocate import (
    allocate_attendance,
    allocate_capacitated,
    allocate_huff,
    allocate_nearest,
    build_gravity_matrix,
)
from traveltime_mcp.core.matrix import CostMatrix, build_cost_matrix
from traveltime_mcp.core.solver_types import (
    DemandInput,
    FacilityInput,
    ImpedanceTransform,
)

LINEAR = ImpedanceTransform("linear")


def cm_of(
    table: list[list[float | None]], weights: list[float], cutoff_sec: float | None = None
) -> CostMatrix:
    demand = [DemandInput(id=f"d{i + 1}", weight=w) for i, w in enumerate(weights)]
    facilities = [FacilityInput(id=f"f{j + 1}", kind="candidate") for j in range(len(table[0]))]
    return build_cost_matrix(
        matrix_from_table([d.id for d in demand], [f.id for f in facilities], table),
        demand,
        facilities,
        cutoff_sec,
    )


def _rows(alloc):
    return [[r.demand_index, r.facility_index, r.time_sec, r.weight_allocated] for r in alloc.rows]


# --- allocate_nearest ------------------------------------------------------
def test_nearest_assigns_each_demand_wholly():
    cm = build_cost_matrix(canonical_matrix(), canonical_demand(), canonical_facilities(), None)
    a = allocate_nearest(cm, [0, 2], LINEAR)
    assert _rows(a) == [
        [0, 0, 300, 100],
        [1, 0, 600, 80],
        [2, 2, 300, 60],
        [3, 2, 600, 40],
        [4, 0, 900, 20],
        [5, 0, 1500, 10],
    ]
    assert a.unallocated == []
    assert a.weighted_cost == 153000
    assert a.covered_weight == 310


def test_nearest_ties_break_to_lower_index():
    cm = cm_of([[300, 300]], [50])
    a = allocate_nearest(cm, [1, 0], LINEAR)
    assert a.rows[0].facility_index == 0


def test_nearest_reports_beyond_cutoff_unallocated():
    cm = build_cost_matrix(canonical_matrix(), canonical_demand(), canonical_facilities(), 900)
    a = allocate_nearest(cm, [0, 2], LINEAR)
    assert a.unallocated == [5]  # d6: a=1500 cut, c absent
    assert a.covered_weight == 300


def test_nearest_transform_applies_to_weighted_cost_only():
    cm = cm_of([[60]], [10])
    a = allocate_nearest(cm, [0], ImpedanceTransform("power", 2))
    assert a.rows[0].time_sec == 60
    assert a.weighted_cost == 10 * 3600


# --- allocate_attendance ---------------------------------------------------
def test_attendance_allocates_attending_fraction():
    cm = build_cost_matrix(canonical_matrix(), canonical_demand(), canonical_facilities(), 1200)
    a = allocate_attendance(cm, [0], LINEAR, 1200)
    assert [[r.demand_index, r.weight_allocated] for r in a.rows] == [
        [0, 100 * 0.75],
        [1, 80 * 0.5],
        [2, 0],  # f(1200) = 0 at the cutoff
        [4, 20 * 0.25],
    ]
    assert a.unallocated == [3, 5]
    assert a.covered_weight == pytest.approx(75 + 40 + 0 + 5, abs=1e-10)


def test_attendance_goes_to_nearest_by_raw_time():
    cm = cm_of([[200, 400]], [10])
    a = allocate_attendance(cm, [0, 1], LINEAR, 600)
    assert a.rows[0].facility_index == 0
    assert a.rows[0].weight_allocated == pytest.approx(10 * (1 - 200 / 600), abs=1e-10)


# --- allocate_capacitated --------------------------------------------------
_CAP_TABLE: list[list[float | None]] = [
    [100, 200],
    [90, 300],
    [140, None],
    [50, 60],
    [500, None],
]
_CAP_WEIGHTS = [60, 60, 60, 200, 0]
_CAPACITIES = [100.0, 70.0]


def test_capacitated_global_nearest_first_all_or_nothing():
    cm = cm_of(_CAP_TABLE, _CAP_WEIGHTS)
    a = allocate_capacitated(cm, [0, 1], _CAPACITIES)
    assert _rows(a) == [
        [0, 1, 200, 60],
        [1, 0, 90, 60],
        [4, 0, 500, 0],
    ]
    assert a.unallocated == [2, 3]
    assert a.covered_weight == 120
    assert a.weighted_cost == 60 * 200 + 60 * 90 + 0


def test_capacitated_closer_demand_wins_contested_facility():
    cm = cm_of(_CAP_TABLE, _CAP_WEIGHTS)
    a = allocate_capacitated(cm, [0, 1], _CAPACITIES)
    d2_row = next(r for r in a.rows if r.demand_index == 1)
    assert d2_row.facility_index == 0
    d1_row = next(r for r in a.rows if r.demand_index == 0)
    assert d1_row.facility_index == 1


def test_capacitated_heavy_demand_permanently_unallocated():
    cm = cm_of(_CAP_TABLE, _CAP_WEIGHTS)
    a = allocate_capacitated(cm, [0, 1], _CAPACITIES)
    assert 3 in a.unallocated


def test_capacitated_zero_weight_fits_full_facility():
    cm = cm_of([[10], [20]], [100, 0])
    a = allocate_capacitated(cm, [0], [100.0])
    assert [[r.demand_index, r.weight_allocated] for r in a.rows] == [
        [0, 100],
        [1, 0],
    ]
    assert a.unallocated == []


def test_capacitated_ample_capacity_degenerates_to_nearest():
    cm = build_cost_matrix(canonical_matrix(), canonical_demand(), canonical_facilities(), None)
    cap = [1000.0, 1000.0, 1000.0, 1000.0, 1000.0]
    capd = allocate_capacitated(cm, [0, 2], cap)
    near = allocate_nearest(cm, [0, 2], LINEAR)
    assert _rows(capd) == _rows(near)
    assert capd.covered_weight == near.covered_weight


# --- allocate_huff ---------------------------------------------------------
def test_huff_splits_50_50_equal_gravity():
    cm = cm_of([[600, 600]], [100])
    grav = build_gravity_matrix(cm, [1, 1], LINEAR)
    h = allocate_huff(cm, [0, 1], [], grav)
    assert [[r.facility_index, r.weight_allocated] for r in h.rows] == [
        [0, 50],
        [1, 50],
    ]
    assert h.captured == 100
    assert h.captured_share_pct == 100


def test_huff_competitor_only_demand_in_denominator():
    cm = cm_of(
        [
            [600, None],
            [None, 300],
            [None, None],
        ],
        [100, 50, 10],
    )
    grav = build_gravity_matrix(cm, [1, 1], LINEAR)
    h = allocate_huff(cm, [0], [1], grav)
    assert h.market_weight == 150
    assert h.captured == 100
    assert h.captured_share_pct == pytest.approx((100 / 150) * 100, abs=1e-10)
    d2_rows = [r for r in h.rows if r.demand_index == 1]
    assert [[r.demand_index, r.facility_index, r.time_sec, r.weight_allocated] for r in d2_rows] == [
        [1, 1, 300, 50]
    ]
    assert h.unallocated == [2]


def test_huff_splits_proportional_to_gravity():
    cm = cm_of([[300, 300]], [90])
    grav = build_gravity_matrix(cm, [2, 1], LINEAR)
    h = allocate_huff(cm, [0, 1], [], grav)
    assert h.rows[0].weight_allocated == pytest.approx(60, abs=1e-10)
    assert h.rows[1].weight_allocated == pytest.approx(30, abs=1e-10)


def test_huff_chosen_vs_competitor_respond_to_distance():
    cm = cm_of([[300, 600]], [90])
    grav = build_gravity_matrix(cm, [1, 1], LINEAR)
    h = allocate_huff(cm, [0], [1], grav)
    assert h.captured == pytest.approx(60, abs=1e-10)
    assert h.captured_share_pct == pytest.approx((2 / 3) * 100, abs=1e-10)


def test_huff_empty_market():
    cm = cm_of([[None, None]], [10])
    grav = build_gravity_matrix(cm, [1, 1], LINEAR)
    h = allocate_huff(cm, [0], [1], grav)
    assert h.market_weight == 0
    assert h.captured_share_pct == 0
    assert h.unallocated == [0]
