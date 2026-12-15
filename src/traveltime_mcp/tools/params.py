"""Parameters several tools take, typed and worded once."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import fields
from typing import Annotated, Any

from pydantic import BeforeValidator, Field

from traveltime_mcp.clients import AvoidRoad
from traveltime_mcp.clients.traveltime import (
    CUSTOM,
    DEFAULT_RANGE_S,
    DEFAULT_SNAP_THRESHOLD_M,
    MATRIX_MAX_TRAVEL_TIME_S,
    MAX_FAST_TRAVEL_TIME_S,
    MAX_RANGE_S,
    Mode,
    RoadType,
)
from traveltime_mcp.core.timing import JourneyOptions, TrafficSetting

# A call that would search for longer is refused with its wait unless `long_run`.
RUN_MINUTES = 15
# The searched side of a matrix or a list of catchments may take about this
# much of the key's allowance; past it one call sits on the rate limit.
SEARCH_MINUTES = 2
# The most points a list reads when `long_run` lifts the time cap: one Core
# matrix search's worth.
LONG_RUN_POINTS = 100_000


def run_too_long(needed: int, hpm: int, remedy: str) -> str:
    """The end of a refusal past `RUN_MINUTES`: the wait, and the ways round it."""
    return (
        f" That is about {math.ceil(needed / hpm)} minutes of searching at this key's "
        f"{hpm:,} searches a minute (TRAVELTIME_HPM); a call runs at most {RUN_MINUTES} "
        f"minutes unless told otherwise. Options: {remedy}; or tell the user the wait and, "
        "only if they agree, pass `long_run: true`."
    )


# A budget in minutes: where Core stops and how far Custom goes.
BUDGET = f"Past {MAX_FAST_TRAVEL_TIME_S // 60} (to {MATRIX_MAX_TRAVEL_TIME_S[CUSTOM] // 60}): Custom."

# A lone point or reference is a list of one; the schema still says array.
_PointList = Annotated[list[dict[str, Any]], BeforeValidator(lambda v: [v] if isinstance(v, dict) else v)]
POINTS = "Points, in any form the server instructions list."
Points = Annotated[_PointList, Field(description=POINTS)]
OptionalPoints = Annotated[_PointList | None, Field(description=POINTS)]

TravelMode = Annotated[
    Mode,
    Field(
        description="`driving+public_transport` drives to a station and goes on by public "
        "transport; `bus`, `train`, `driving+train` and `cycling+public_transport` are Custom."
    ),
]
DepartureTime = Annotated[
    str | None,
    Field(
        description="Unset: a typical weekday (Core). Only when the time of day changes the "
        "answer: ISO-8601 with offset (`2026-09-15T17:30:00+01:00`), on Custom. Not with "
        "`arrival_time`."
    ),
]
ArrivalTime = Annotated[str | None, Field(description="As `departure_time`, for the time the journey ends.")]
Traffic = Annotated[TrafficSetting | None, Field(description="Driving, only when asked.")]
RangeMinutes = Annotated[
    int | None,
    Field(
        ge=0,
        le=MAX_RANGE_S // 60,
        description="Public transport with a clock time, only when asked: minutes of "
        f"departures searched for the best journey (default {DEFAULT_RANGE_S // 60}, 0 for one).",
    ),
]
WalkingMinutes = Annotated[
    int | None,
    Field(
        ge=1,
        description="Public transport, only when asked: most minutes walked to the first "
        "stop and from the last (default 15). Custom.",
    ),
]
MaxChanges = Annotated[
    int | None,
    Field(ge=0, description="Public transport, only when asked: most changes (0: direct). Custom."),
]
AvoidRoads = Annotated[
    list[AvoidRoad] | None,
    Field(description='Driving, only when asked: `["toll"]` keeps off toll roads. Custom.'),
]
IncludeRoads = Annotated[
    list[RoadType] | None,
    Field(
        description="Driving, only when asked: let the drive use unpaved `track` or "
        "permit-only `restricted` roads. Custom."
    ),
]
SnapThreshold = Annotated[
    int | None,
    Field(
        ge=1,
        description="Only for points off the road network: metres to look for a road "
        f"(default {DEFAULT_SNAP_THRESHOLD_M:,}).",
    ),
]
SnapPenalty = Annotated[
    bool,
    Field(
        description="Whether the walk from a point to its road counts against the time "
        "(default true; false makes times start at the road)."
    ),
]
LongRun = Annotated[
    bool,
    Field(
        description=f"A call needing over {RUN_MINUTES} minutes of searching is refused with "
        "its wait; pass true only once the user agrees to it."
    ),
]
Country = Annotated[
    str | None,
    Field(description="ISO-2 code (`GB`); unset, taken from a stored id passed, else the coordinates."),
]

# The journey settings, each a parameter of the same name on every tool that searches.
JOURNEY_SETTINGS = tuple(f.name for f in fields(JourneyOptions) if f.name != "mode")


def journey_options(mode: Mode, args: Mapping[str, Any]) -> JourneyOptions:
    """`mode` with the journey settings a tool was called with: pass the
    tool's `locals()`, whose parameters carry the settings' names."""
    given = {name: args[name] for name in JOURNEY_SETTINGS}
    for roads in ("include_roads", "avoid_roads"):
        given[roads] = tuple(given[roads] or ())
    return JourneyOptions(mode, **given)
