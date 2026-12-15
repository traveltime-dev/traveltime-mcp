"""auto_resolution: the default grid per mode and budget, never past 6..9."""

from itertools import pairwise

import pytest

from traveltime_mcp.clients.traveltime import MODES
from traveltime_mcp.core.resolution import (
    MODES_WITH_DEFAULTS,
    auto_resolution,
    cell_size,
)


@pytest.mark.parametrize(
    ("mode", "minutes", "resolution"),
    [
        ("driving", 15, 9),
        ("driving", 30, 9),
        ("driving", 31, 8),
        ("driving", 60, 8),
        ("driving", 90, 8),
        ("driving", 120, 7),
        ("driving", 180, 7),
        ("driving", 300, 6),
        ("driving+public_transport", 90, 8),
        # Slower or patchier modes keep the fine grid longer.
        ("walking", 180, 9),
        ("walking", 300, 8),
        ("cycling", 60, 9),
        ("cycling", 120, 8),
        ("cycling", 300, 7),
        ("public_transport", 60, 9),
        ("public_transport", 90, 8),
        ("public_transport", 240, 7),
        ("public_transport", 400, 6),
    ],
)
def test_the_grid_follows_the_budget(mode, minutes, resolution):
    assert auto_resolution(mode, minutes * 60) == resolution


@pytest.mark.parametrize("mode", MODES_WITH_DEFAULTS)
def test_a_longer_budget_never_gets_a_finer_grid(mode):
    grids = [auto_resolution(mode, minutes * 60) for minutes in range(1, 601)]
    assert grids[0] == 9
    # Coarser one step at a time: skipping a grid would jump the cell size ~49×.
    assert all(a - b in (0, 1) for a, b in pairwise(grids))
    assert set(grids) <= {6, 7, 8, 9}


def test_a_bracket_edge_belongs_to_the_finer_grid():
    """ "Up to 30 minutes" includes 30: the common budget must not tip a step."""
    assert auto_resolution("driving", 30 * 60) == 9
    assert auto_resolution("driving", 30 * 60 + 1) == 8


def test_an_unknown_mode_is_treated_as_driving():
    assert auto_resolution("hovercraft", 3600) == auto_resolution("driving", 3600)


def test_bounds_are_honoured():
    assert auto_resolution("driving", 10800, coarsest=8) == 8
    assert auto_resolution("driving", 60, finest=8) == 8


@pytest.mark.parametrize(
    ("resolution", "size"),
    [
        (6, "7.4 km across, 36.1 km²"),
        (7, "2.8 km across, 5.2 km²"),
        (8, "1.1 km across, 0.7 km²"),
        (9, "400 m across, 0.1 km²"),
    ],
)
def test_cell_size_states_both_measures(resolution, size):
    """Both measures from one helper, so a caller comparing two of this
    server's messages can see they describe the same grid. Each unit switches
    where it would otherwise read as a bug: sub-kilometre widths go to metres
    so res 9 isn't '0.4 km', and sub-0.1 km² areas go to square metres."""
    assert cell_size(resolution) == size


def _across_metres(text: str) -> float:
    value, unit, _ = text.split(",")[0].split()
    return float(value) * (1000 if unit == "km" else 1)


def _area_m2(text: str) -> float:
    value, unit = text.split(", ")[1].split()
    return float(value.replace(",", "")) * (1_000_000 if unit == "km²" else 1)


def test_both_measures_shrink_as_the_grid_gets_finer():
    """Ordering, not just distinctness — a formula inverted against resolution
    still yields a different string per grid."""
    rendered = [cell_size(r) for r in range(6, 16)]
    widths = [_across_metres(t) for t in rendered]
    areas = [_area_m2(t) for t in rendered]
    assert widths == sorted(widths, reverse=True)
    assert areas == sorted(areas, reverse=True)


def test_neither_measure_rounds_a_real_cell_away_to_zero():
    """H3 reaches sub-metre cells. Rounding to 10 m throughout reported the
    finest grids as "0 m across", which reads as a bug in the caller."""
    rendered = [cell_size(r) for r in range(0, 16)]
    assert all(_across_metres(t) > 0 for t in rendered)
    assert all(_area_m2(t) > 0 for t in rendered)


def test_every_mode_has_its_own_row():
    """A new mode must get a considered row, not fall through to driving's."""
    assert set(MODES_WITH_DEFAULTS) == set(MODES)
