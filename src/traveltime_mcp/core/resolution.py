"""Pick an H3 resolution from the travel-time budget. No I/O.

Detail stops being useful as range grows and starts to hurt: a three-hour
drive at resolution 9 is over half a million cells — slow to fetch, heavy to
store, unreadable as a map. So each mode has a default grid per budget, set
by hand in the table below rather than derived from assumed speeds. The
brackets sit on the budgets people ask for, and keep one origin's catchment to
roughly 20,000 cells or fewer.

These are defaults only. A caller's `resolution` always wins, and the API's
own ceilings are checked separately (`finest_servable_resolution`).
"""

from __future__ import annotations

import h3

from traveltime_mcp.clients.data_api import POPULATION_RESOLUTION
from traveltime_mcp.clients.traveltime import CORE, Tier, finest_servable_resolution
from traveltime_mcp.errors import InputError

# Per mode: (budget up to, in minutes → resolution), finest first; the last
# bracket has no limit and takes every longer budget.
#
# Driving is the calibrated row (live Core catchments: 30 min ≈ 7,400 res-9
# cells, 60 min ≈ 53,000). Public transport keeps the fine grid longer than its
# range suggests because its catchments are patches along lines, not discs;
# walking rarely leaves res 9 at all.
_DEFAULTS: dict[str, tuple[tuple[int | None, int], ...]] = {
    "walking": ((240, 9), (None, 8)),
    "cycling": ((90, 9), (240, 8), (None, 7)),
    "public_transport": ((60, 9), (150, 8), (360, 7), (None, 6)),
    "driving+public_transport": ((30, 9), (90, 8), (240, 7), (None, 6)),
    "driving": ((30, 9), (90, 8), (240, 7), (None, 6)),
}
# The Custom-only modes reach like their nearest relative: one kind of vehicle,
# or a ride to the stop, is still patches along lines; a drive to the train
# reaches as a drive to any public transport does.
for _mode in ("bus", "train", "cycling+public_transport"):
    _DEFAULTS[_mode] = _DEFAULTS["public_transport"]
_DEFAULTS["driving+train"] = _DEFAULTS["driving+public_transport"]

MODES_WITH_DEFAULTS = tuple(_DEFAULTS)

FINEST = POPULATION_RESOLUTION  # the environment layers and the walking reach
COARSEST = 6

# The grid every worked example quotes. Fixed so that two messages naming a
# cell size can be read against each other rather than against nothing.
REFERENCE_RESOLUTION = 8


def auto_resolution(
    mode: str,
    travel_time_s: int,
    *,
    finest: int = FINEST,
    coarsest: int = COARSEST,
) -> int:
    """The default grid for one origin's `mode` catchment at this budget,
    clamped to `coarsest..finest`. An unknown mode reads as driving, the
    widest-ranging row."""
    minutes = travel_time_s / 60
    brackets = _DEFAULTS.get(mode, _DEFAULTS["driving"])
    chosen = next(res for limit, res in brackets if limit is None or minutes <= limit)
    return max(coarsest, min(finest, chosen))


def cell_size(resolution: int) -> str:
    """How big a hexagon at `resolution` is, stated both ways at once — the
    width, for outputs that print a cell's centroid as if it were a place, and
    the area, which is what a cell count scales with. Every message describing
    a grid states both, so two describing the same grid read alike.

    The width is corner to corner (2 × edge), the widest span, so half of it is
    the furthest the real place can sit from the centroid printed for its cell.
    """
    return f"{_across(resolution)} across, {_area(resolution)}"


def _across(resolution: int) -> str:
    metres = 2 * h3.average_hexagon_edge_length(resolution, unit="m")
    if metres >= 1000:
        return f"{metres / 1000:.1f} km"
    # Round to 10 m only while that leaves a figure; H3 goes down to sub-metre
    # cells, which must not print as "0 m across".
    return f"{int(round(metres, -1))} m" if metres >= 95 else f"{metres:.0f} m"


def _area(resolution: int) -> str:
    km2 = h3.average_hexagon_area(resolution, unit="km^2")
    if km2 >= 100:
        return f"{km2:,.0f} km²"
    if km2 >= 0.1:
        return f"{km2:.1f} km²"
    # As with the width: the fine grids are stated in square metres, never as
    # "0.0 km²".
    m2 = km2 * 1_000_000
    return f"{m2:,.0f} m²" if m2 >= 1 else f"{m2:.1f} m²"


# The example every refusal and tool description quotes, rendered once.
REFERENCE_CELL = f"{REFERENCE_RESOLUTION} ≈ {cell_size(REFERENCE_RESOLUTION)}"


def resolution_error(resolution: int, *, name: str = "resolution") -> str | None:
    """The refusal for a grid outside the range this server builds at, or None."""
    if COARSEST <= resolution <= FINEST:
        return None
    return f"{name} must be {COARSEST}..{FINEST} ({REFERENCE_CELL})."


def pick_resolution(
    mode: str,
    travel_time_s: int,
    *,
    tier: Tier = CORE,
    requested: int | None = None,
) -> tuple[int, bool]:
    """The grid an H3 tool searches on, and whether the tool chose it.

    A `requested` grid is taken as given. Otherwise the budget picks: the
    finest grid whose one-origin catchment stays workable, clamped to the
    finest the tier will serve that long a search at.
    """
    if requested is not None:
        if (refusal := resolution_error(requested)) is not None:
            raise InputError(refusal)
        return requested, False
    wanted = auto_resolution(mode, travel_time_s)
    servable = finest_servable_resolution(travel_time_s, tier=tier, finest=wanted, coarsest=COARSEST)
    # Nothing serves the budget on this tier: hand back the budget's own pick
    # and let the caller's ceiling check refuse the budget, not the grid.
    return (servable if servable is not None else wanted), True


def ceiling_hint(tier: Tier) -> str:
    """What would actually raise the ceiling a budget just exceeded."""
    if tier == CORE:
        return (
            " Core stops at 180 min at every resolution; give a departure_time or "
            "arrival_time to use Custom, which serves up to 240 min at resolution 9 "
            "and longer on coarser grids."
        )
    return " Ask for less time or a coarser resolution."
