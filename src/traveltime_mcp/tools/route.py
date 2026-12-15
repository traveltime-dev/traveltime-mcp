"""`route`: one door-to-door journey with its legs, stored as a `route_id`."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from traveltime_mcp.clients.traveltime import (
    DEFAULT_RANGE_S,
    MAX_RANGE_S,
    ROUTE_JOURNEYS,
    ROUTES_MAX_TRAVEL_TIME_S,
    WIDER_SNAP,
    RouteMode,
)
from traveltime_mcp.context import AppContext
from traveltime_mcp.core.text import plural
from traveltime_mcp.core.timing import (
    MORNING_HOUR,
    OFF_PEAK_HOUR,
    TrafficSetting,
    clock_matters,
    when_text,
)
from traveltime_mcp.engine.route import changes
from traveltime_mcp.engine.route import route as find_route
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import Route
from traveltime_mcp.tools.output import (
    QUERY,
    Missing,
    Reply,
    StrictModel,
    ToolOutput,
    journey_basis,
    structured,
)
from traveltime_mcp.tools.params import (
    AvoidRoads,
    IncludeRoads,
    MaxChanges,
    Points,
    SnapPenalty,
    SnapThreshold,
    WalkingMinutes,
    journey_options,
)
from traveltime_mcp.tools.points import read_points


class RouteJourney(StrictModel):
    """One journey in a public-transport window."""

    departure_time: str
    arrival_time: str
    minutes: int
    changes: int
    lines: list[str]


class RouteSummary(StrictModel):
    mode: str
    minutes: int
    travel_time_s: int
    distance_km: float | None = Field(
        default=None, description="driving, walking and cycling legs; null with a public-transport leg"
    )
    departure_time: str
    arrival_time: str
    steps: int = Field(description="turn-by-turn steps; the stored route lists each")
    journeys: list[RouteJourney] | None = Field(
        default=None,
        description="the shortest distinct journeys in the window, by departure; the rest "
        "of `summary` and `data` detail the shortest",
    )


class RouteRow(StrictModel):
    """Consecutive steps on one mode merged; each public-transport leg its own row."""

    row: int
    mode: str
    detail: str
    steps: int
    minutes: int
    distance_km: float | None = Field(default=None, description="null for a public-transport leg")
    line: str | None = None
    from_station: str | None = None
    to_station: str | None = None
    depart: str | None = Field(default=None, description="public-transport legs: when it leaves")
    arrive: str | None = None


class RouteIds(StrictModel):
    route_id: str = Field(description="every step and its geometry, for export")


class RouteOutput(ToolOutput):
    summary: RouteSummary
    data: list[RouteRow]
    ids: RouteIds


def register(mcp: MCPServer, app: AppContext) -> None:
    @mcp.tool(annotations=QUERY)
    @structured(RouteOutput)
    async def route(
        origin: Annotated[Points, Field(description="The start: one point.")],
        destination: Annotated[Points, Field(description="The end: one point.")],
        mode: RouteMode = "driving",
        departure_time: Annotated[
            str | None,
            Field(
                description=f"ISO-8601 with an offset; unset, the next weekday {MORNING_HOUR:02d}:00 "
                f"local time where the route starts ({OFF_PEAK_HOUR:02d}:00 for a drive with "
                "`traffic=off_peak`). This or `arrival_time`, not both."
            ),
        ] = None,
        arrival_time: Annotated[
            str | None,
            Field(
                description="ISO-8601 with an offset: arrive by this time rather than set off at "
                "`departure_time`."
            ),
        ] = None,
        range_minutes: Annotated[
            int | None,
            Field(
                ge=0,
                le=MAX_RANGE_S // 60,
                description="Public transport: a window after `departure_time` (journeys leaving in "
                "it) or before `arrival_time` (journeys arriving in it), keeping the shortest; "
                f"default {DEFAULT_RANGE_S // 60}. 0: the first departure, or the latest that "
                "arrives in time.",
            ),
        ] = None,
        max_journeys: Annotated[
            int,
            Field(
                ge=1,
                le=ROUTE_JOURNEYS,
                description="Public transport: how many of the window's shortest journeys to list, "
                "by departure; 1 for the shortest alone.",
            ),
        ] = ROUTE_JOURNEYS,
        traffic: Annotated[
            TrafficSetting | None,
            Field(
                description="Driving, only when asked: `light`, `typical` (default) or `heavy` traffic "
                "at the clock time. With none, `peak` and `off_peak` pick the hour instead; with one, "
                "they are ignored."
            ),
        ] = None,
        avoid_roads: AvoidRoads = None,
        include_roads: IncludeRoads = None,
        walking_minutes: WalkingMinutes = None,
        max_changes: MaxChanges = None,
        snap_threshold_m: SnapThreshold = None,
        snap_penalty: SnapPenalty = True,
    ) -> Reply:
        """Door-to-door journey from A to B with its legs: the total time and
        distance, and each leg, with the line and stations for public
        transport. For "how long from Paddington to Oxford at 8am" or
        "which trains do I take"; `arrival_time` for "when must I leave to make
        my 17:36 train". For many pairs at once use `travel_time_matrix`.

        A route is always a Custom search at a clock time. Public transport
        lists the window's shortest journeys; the shortest has the legs. The
        legs merge consecutive steps on one mode; the route is stored as a
        `route_id`. Distance is measured on driving, walking and cycling legs,
        so a route with a public-transport leg has no total distance.
        """
        (start,) = (await read_points(app, origin, param="origin", maximum=1)).points
        (end,) = (await read_points(app, destination, param="destination", maximum=1)).points
        timing = journey_options(mode, locals()).resolve(
            custom_only="a route", places=[(start.lat, start.lng)]
        )
        found = await find_route(app.traveltime(), start, end, mode=mode, timing=timing, most=max_journeys)
        leaving = timing.anchor == "departure"
        at = timing.at
        assert at is not None
        if found is None:
            other = "walking" if mode == "driving" else "driving"
            timed = clock_matters(mode)
            when = f" {'departing' if leaving else 'arriving by'} {when_text(at, mode)}" if timed else ""
            clock = f" or another `{'departure_time' if leaving else 'arrival_time'}`" if timed else ""
            raise InputError(
                f"No {mode} route found from ({start.lat:.5f}, {start.lng:.5f}) to "
                f"({end.lat:.5f}, {end.lng:.5f}){when}: a route is measured up to "
                f"{ROUTES_MAX_TRAVEL_TIME_S // 3600} hours, so a longer journey has none. Try another "
                f'`mode` (e.g. `mode="{other}"`){clock}; if an end is off the road network, {WIDER_SNAP}.'
            )

        shortest = found.shortest
        departed = datetime.fromisoformat(shortest.departure_time)
        route_id = app.store.put(
            Route(
                mode=mode,
                origin=start,
                destination=end,
                travel_time_s=shortest.travel_time_s,
                departure_time=departed,
                legs=tuple(shortest.legs),
            ),
            f"{mode} route, {shortest.travel_time_s // 60} min",
        )
        rows = [
            RouteRow(
                row=i,
                mode=run.mode,
                detail=run.detail,
                steps=len(run.legs),
                minutes=sum(g.travel_time_s for g in run.legs) // 60,
                distance_km=round(sum(g.distance_m for g in run.legs) / 1000, 1) if run.measured else None,
                line=run.legs[0].line,
                from_station=run.legs[0].departure_station,
                to_station=run.legs[0].arrival_station,
                depart=departs.isoformat() if (departs := run.legs[0].departs_at) else None,
                arrive=arrives.isoformat() if (arrives := run.legs[0].arrives_at) else None,
            )
            for i, run in enumerate(found.runs, start=1)
        ]
        listed = list(found.journeys) if len(found.journeys) > 1 else []
        journeys = [
            RouteJourney(
                departure_time=j.departure_time,
                arrival_time=j.arrival_time,
                minutes=j.travel_time_s // 60,
                changes=changes(j),
                lines=[leg.line for leg in j.legs if leg.line],
            )
            for j in listed
        ]
        unmeasured = found.unmeasured_modes
        missing = (
            [
                # The measured total would cover only the walk around such a leg.
                Missing(
                    what="distance",
                    why=f"distance is measured on road and path legs, not {', '.join(unmeasured)}",
                )
            ]
            if unmeasured
            else []
        )
        width_s = timing.search.range_width_s
        output = RouteOutput(
            summary=RouteSummary(
                mode=mode,
                minutes=shortest.travel_time_s // 60,
                travel_time_s=shortest.travel_time_s,
                distance_km=None if unmeasured else round(shortest.distance_m / 1000, 1),
                departure_time=shortest.departure_time,
                arrival_time=shortest.arrival_time,
                steps=len(shortest.legs),
                journeys=journeys or None,
            ),
            data=rows,
            ids=RouteIds(route_id=route_id),
            basis=journey_basis(
                mode,
                timing,
                endpoint=timing.endpoint("routes"),
                notes=[
                    f"journeys {'departing' if leaving else 'arriving'} within the "
                    f"{width_s // 60} min {'after' if leaving else 'before'} {when_text(at, mode)}"
                ]
                if width_s
                else [],
            ),
            missing=missing,
        )
        headline = f"{shortest.travel_time_s // 60} min" + (
            "" if unmeasured else f" ({shortest.distance_m / 1000:.1f} km)"
        )
        return Reply(
            output,
            head=[
                f"Route — {mode}, {headline}: depart "
                f"{when_text(departed, mode)} → arrive "
                f"{shortest.arrival_time}, {len(shortest.legs)} turn-by-turn steps.",
                *(["Journeys in the window, by departure:"] if journeys else []),
                *(
                    f"{j.departure_time[11:16]} → {j.arrival_time[11:16]}, {j.minutes} min, "
                    f"{plural(j.changes, 'change')}"
                    + (f": {', '.join(j.lines)}" if j.lines else ", walking only")
                    + (" (shortest, legs below)" if result is shortest else "")
                    for j, result in zip(journeys, listed, strict=True)
                ),
            ],
            rows=[
                f"{r.row}. {r.mode} — {r.detail}, {r.minutes} min"
                + (f", {r.depart[11:16]} → {r.arrive[11:16]}" if r.depart and r.arrive else "")
                + ("" if r.distance_km is None else f", {r.distance_km:.1f} km")
                for r in rows
            ],
            more=lambda n: f"… {n} more rows",
            then="`export` writes every step.",
        )
