"""Tests for ``core/decay.py`` and the gravity the solver uses."""

from __future__ import annotations

import math

import pytest

from traveltime_mcp.core.decay import attendance_fraction, transform_cost
from traveltime_mcp.core.gravity import gravity
from traveltime_mcp.core.solver_types import ImpedanceTransform

LINEAR = ImpedanceTransform("linear")
POWER2 = ImpedanceTransform("power", 2)
EXP1 = ImpedanceTransform("exponential", 1)


def test_transform_hits_linear():
    assert transform_cost(120, LINEAR) == 120
    assert transform_cost(0, LINEAR) == 0


def test_transform_cost_power():
    assert transform_cost(120, POWER2) == 14400
    assert transform_cost(10, ImpedanceTransform("power", 1.5)) == pytest.approx(math.pow(10, 1.5), abs=1e-10)


def test_transform_cost_exponential_scales_to_minutes():
    assert transform_cost(120, EXP1) == pytest.approx(math.exp(2), abs=1e-10)
    assert transform_cost(0, EXP1) == 1


def test_attendance_one_at_zero_zero_at_cutoff():
    for tr in (LINEAR, POWER2, EXP1):
        assert attendance_fraction(0, 600, tr) == pytest.approx(1, abs=1e-10)
        assert attendance_fraction(600, 600, tr) == pytest.approx(0, abs=1e-10)


def test_attendance_linear_is_one_minus_t_over_cutoff():
    assert attendance_fraction(300, 600, LINEAR) == pytest.approx(0.5, abs=1e-10)
    assert attendance_fraction(150, 600, LINEAR) == pytest.approx(0.75, abs=1e-10)


def test_attendance_power_follows_quadratic():
    # Half way to the cutoff, half the ramp remains, squared.
    assert attendance_fraction(300, 600, POWER2) == pytest.approx(0.5**2, abs=1e-10)


def test_attendance_exponential_is_the_normalised_gravity_kernel():
    at_t, at_cutoff = math.exp(-5), math.exp(-10)
    assert attendance_fraction(300, 600, EXP1) == pytest.approx(
        (at_t - at_cutoff) / (1 - at_cutoff), abs=1e-10
    )


def test_attendance_falls_as_beta_rises():
    """Higher beta = steeper decay = less attendance, the same direction
    `gravity` moves in. Reading beta off `transform_cost` inverted this: at
    beta 2 a point 25 minutes from a 45-minute cutoff attended at 100%."""
    for kind in ("power", "exponential"):
        shallow = attendance_fraction(1500, 2700, ImpedanceTransform(kind, 0.5))
        steep = attendance_fraction(1500, 2700, ImpedanceTransform(kind, 2.0))
        assert steep < shallow
        assert steep < 0.9


def test_attendance_reduces_to_the_linear_ramp():
    """Power hits it at beta 1; exponential approaches it as beta vanishes."""
    assert attendance_fraction(300, 600, ImpedanceTransform("power", 1)) == pytest.approx(0.5, abs=1e-10)
    assert attendance_fraction(300, 600, ImpedanceTransform("exponential", 1e-9)) == pytest.approx(
        0.5, abs=1e-6
    )


def test_attendance_clamps_beyond_cutoff():
    assert attendance_fraction(900, 600, LINEAR) == 0
    assert attendance_fraction(900, 600, EXP1) == 0


def test_attendance_degenerate_cutoff():
    assert attendance_fraction(0, 0, LINEAR) == 1
    assert attendance_fraction(60, 0, LINEAR) == 0


def test_gravity_linear():
    assert gravity(120, 3, decay="linear") == pytest.approx(0.025, abs=1e-10)


def test_gravity_power():
    assert gravity(100, 4, beta=2) == pytest.approx(0.0004, abs=1e-10)
    assert gravity(120, 9, alpha=0.5, beta=1) == pytest.approx(3 / 120, abs=1e-10)


def test_gravity_exponential():
    assert gravity(60, 1, beta=1, decay="exponential") == pytest.approx(math.exp(-1), abs=1e-10)
    assert gravity(120, 2, beta=1, decay="exponential") == pytest.approx(2 * math.exp(-2), abs=1e-10)


def test_gravity_monotone_decreasing_past_the_floor():
    for decay in ("linear", "power", "exponential"):
        prev = math.inf
        for t in (61, 300, 900, 3600):
            g = gravity(t, 1, beta=1, decay=decay)
            assert g < prev
            prev = g


def test_gravity_floors_t_at_a_minute():
    for decay in ("linear", "power", "exponential"):
        assert gravity(0, 5, beta=1, decay=decay) == gravity(60, 5, beta=1, decay=decay)
    assert gravity(0, 5, decay="linear") == pytest.approx(5 / 60, abs=1e-10)
