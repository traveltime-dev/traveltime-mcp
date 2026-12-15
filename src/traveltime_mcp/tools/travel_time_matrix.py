"""`travel_time_matrix`: many-to-many travel times, stored as a `matrix_id`."""

from __future__ import annotations

from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from pydantic import Field, SerializerFunctionWrapHandler, WithJsonSchema, model_serializer

from traveltime_mcp.clients.traveltime import (
    MATRIX_MAX_TRAVEL_TIME_S,
    MAX_FAST_TRAVEL_TIME_S,
    SCHEDULED_MODES,
    Direction,
    MatrixProperty,
    Mode,
    matrix_properties,
    matrix_searches,
)
from traveltime_mcp.context import AppContext
from traveltime_mcp.core.matrix_summary import MatrixSummary, PointSummary, summarise
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.text import md_cell, plural
from traveltime_mcp.core.timing import core_served
from traveltime_mcp.engine.matrix import (
    MAX_LONG_PAIRS,
    MAX_MINUTES,
    MAX_POINTS,
    MAX_ROUTE_PAIRS,
    MatrixRun,
    check_matrices,
    custom_need,
    merged_note,
    point_id,
    refused_how,
    resolve_timing,
    side_points,
)
from traveltime_mcp.engine.matrix import (
    travel_time_matrix as measure_matrix,
)
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import Matrix, PairDetail, Table
from traveltime_mcp.tools.export import export_if_large
from traveltime_mcp.tools.output import (
    UNREACHED_IDS,
    WRITES_FILES,
    Missing,
    Reply,
    StrictModel,
    ToolOutput,
    fits_inline,
    journey_basis,
    structured,
)
from traveltime_mcp.tools.params import (
    SEARCH_MINUTES,
    ArrivalTime,
    AvoidRoads,
    DepartureTime,
    IncludeRoads,
    MaxChanges,
    Points,
    RangeMinutes,
    SnapPenalty,
    SnapThreshold,
    Traffic,
    TravelMode,
    WalkingMinutes,
    journey_options,
)
from traveltime_mcp.tools.points import read_points

# Every pair goes in the text while the larger side is this short.
_PAIR_LINE_POINTS = 8
# The per-point table: every row up to `_TABLE_ROWS`, past that the top
# `_TABLE_TOP` by `nearest_for`; the text shows `_TEXT_ROWS`.
_TABLE_ROWS = 50
_TABLE_TOP = 20
_TEXT_ROWS = 8


class MatrixTable(StrictModel):
    side: str = Field(
        description="which side the rows are: the side with fewer points (destinations on a tie)"
    )
    columns: list[str] = Field(
        description="nearest_for: how many points on the other side this row is the nearest "
        "to; reached: how many it reaches within the limit; within_N_min: how many in N "
        "minutes or less"
    )
    rows: list[list[Any]]
    rows_total: int = Field(
        description=f"points on this side; `rows` holds all of them up to {_TABLE_ROWS}, "
        f"else the {_TABLE_TOP} nearest for the most"
    )
    common: int | None = Field(
        default=None,
        description="how many points on the other side reach every reached row; common_mean_min is "
        "each row's mean over just those, so rows compare like for like. Set only when the rows "
        "reached are not all reached by the same points",
    )
    origins_reaching: int = Field(description="origins that reach at least one destination")
    destinations_reached: int = Field(description="destinations that at least one origin reaches")
    unreached_origins: int = Field(default=0, description="origins that reach no destination")
    unreached_destinations: int = Field(default=0, description="destinations no origin reaches")
    unreached_origin_ids: list[str] | None = Field(default=None, description=f"the first {UNREACHED_IDS}")
    unreached_destination_ids: list[str] | None = Field(
        default=None, description=f"the first {UNREACHED_IDS}"
    )


class MatrixSummaryOut(StrictModel):
    origins: int
    destinations: int
    mode: str
    max_minutes: int
    direction: str
    pairs: int
    reachable_pairs: int
    reachable_pct: float
    pairs_inline: bool = Field(description="false when the pairs are only in the stored matrix")
    searched: str = Field(description="the side searched, one hit per point: origin or destination")
    refused: list[str] | None = Field(
        default=None,
        description="ids on the searched side the API would not start from (no road near "
        "enough, or a place TravelTime doesn't serve); their pairs are unreachable",
    )
    rescued: list[str] | None = Field(
        default=None,
        description="ids on the searched side measured from a road further off than the "
        "default snap reaches, the walk to it not counted: their times are optimistic",
    )
    properties: list[str] | None = Field(
        default=None, description="what each pair carries beside its time, as served"
    )
    per_point: MatrixTable | None = None


class MatrixPair(StrictModel):
    origin: str
    origin_name: str | None = None
    destination: str
    destination_name: str | None = None
    seconds: Annotated[int | None, WithJsonSchema({"type": ["integer", "null"]})] = Field(
        default=None, description="null when unreachable within max_minutes"
    )
    minutes: Annotated[float | None, WithJsonSchema({"type": ["number", "null"]})] = Field(
        default=None, description="null when unreachable within max_minutes"
    )
    distance_m: int | None = None
    fares: dict[str, float] | None = Field(
        default=None, description="price by ticket type (single, week, …), in `currency`"
    )
    currency: str | None = None
    route: str | None = Field(default=None, description="each mode or service and its minutes")
    changes: int | None = None

    @model_serializer(mode="wrap")
    def _keep_unreachable(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # Outputs are dumped without nulls, but an unreachable pair is an
        # answer, not a gap: it says null rather than dropping its time.
        out: dict[str, Any] = handler(self)
        return {**out, "seconds": self.seconds, "minutes": self.minutes}


class MatrixIds(StrictModel):
    matrix_id: str
    nearest_id: str = Field(description="each origin's nearest destination and its time, for `export`")
    file: str | None = Field(
        default=None, description="the pairs as CSV, written when too many to return inline"
    )


class MatrixOutput(ToolOutput):
    summary: MatrixSummaryOut
    data: list[MatrixPair] | None = Field(
        default=None, description="every pair, when small enough to return inline"
    )
    ids: MatrixIds


def _minutes(seconds: float | None) -> float | None:
    return None if seconds is None else round(seconds / 60, 1)


def _point_row(p: PointSummary, rungs: tuple[int, ...], common: bool) -> list[Any]:
    return [
        p.id,
        p.name,
        p.nearest_for,
        p.reached,
        _minutes(p.mean_s),
        _minutes(p.median_s),
        _minutes(p.worst_s),
        *(p.within[m] for m in rungs),
        *([_minutes(p.common_mean_s)] if common else []),
    ]


def _table(s: MatrixSummary) -> MatrixTable:
    """The smaller side's rows by `nearest_for`, and the unreachable ids of
    both sides: "which is nearest for most, and who gets nowhere"."""
    side = "origins" if len(s.by_origin) < len(s.by_destination) else "destinations"
    points = s.by_origin if side == "origins" else s.by_destination
    common = any(p.common_mean_s is not None for p in points)
    ranked = sorted(points, key=lambda p: -p.nearest_for)
    shown = ranked if len(ranked) <= _TABLE_ROWS else ranked[:_TABLE_TOP]
    unreached_o, unreached_d = s.unreached_origins, s.unreached_destinations
    return MatrixTable(
        side=side,
        columns=[
            "id",
            "name",
            "nearest_for",
            "reached",
            "mean_min",
            "median_min",
            "worst_min",
            *(f"within_{m}_min" for m in s.ladder),
            *(["common_mean_min"] if common else []),
        ],
        rows=[_point_row(p, s.ladder, common) for p in shown],
        rows_total=len(points),
        common=len(s.common_origins if side == "destinations" else s.common_destinations) if common else None,
        origins_reaching=len(s.by_origin) - len(unreached_o),
        destinations_reached=len(s.by_destination) - len(unreached_d),
        unreached_origins=len(unreached_o),
        unreached_destinations=len(unreached_d),
        unreached_origin_ids=unreached_o[:UNREACHED_IDS] or None,
        unreached_destination_ids=unreached_d[:UNREACHED_IDS] or None,
    )


def _ids_text(ids: list[str], total: int, what: str) -> str:
    shown = ", ".join(md_cell(i) for i in ids[:10])
    more = f" and {total - 10:,} more" if total > 10 else ""
    return f"{total:,} {what} ({shown}{more})"


def _table_lines(t: MatrixTable) -> list[str]:
    """The first rows, a count of the rest, and the points that reach nothing.
    The within-N-minutes counts stay in the structured result."""
    col = {c: i for i, c in enumerate(t.columns)}
    reach = "reached by" if t.side == "destinations" else "reaches"
    other = "origins" if t.side == "destinations" else "destinations"
    lines = []
    for r in t.rows[:_TEXT_ROWS]:
        line = (
            f"{md_cell(r[col['name']] or r[col['id']])}: nearest for "
            f"{r[col['nearest_for']]:,} {other} · {reach} {r[col['reached']]:,}"
        )
        if r[col["mean_min"]] is not None:
            line += (
                f" · mean {r[col['mean_min']]:g} min, median {r[col['median_min']]:g}, "
                f"worst {r[col['worst_min']]:g}"
            )
            if "common_mean_min" in col and r[col["common_mean_min"]] is not None:
                line += (
                    f" (like for like: mean {r[col['common_mean_min']]:g} over the "
                    f"{t.common:,} {other} that reach every reached {t.side[:-1]})"
                )
        lines.append(line)
    if t.rows_total > len(lines):
        lines.append(
            f"… {t.rows_total - len(lines):,} more {t.side} (export the result as xlsx for the "
            f'full table: "by {t.side[:-1]}" sheet)'
        )
    gone = []
    if t.unreached_origins:
        gone.append(
            _ids_text(
                t.unreached_origin_ids or [],
                t.unreached_origins,
                "origin reaches no destination within the limit"
                if t.unreached_origins == 1
                else "origins reach no destination within the limit",
            )
            + f" — {t.origins_reaching:,} of {t.origins_reaching + t.unreached_origins:,} reach at least one"
        )
    if t.unreached_destinations:
        gone.append(
            _ids_text(
                t.unreached_destination_ids or [],
                t.unreached_destinations,
                "destination is reached by no origin within the limit"
                if t.unreached_destinations == 1
                else "destinations are reached by no origin within the limit",
            )
            + f" — {t.destinations_reached:,} of "
            f"{t.destinations_reached + t.unreached_destinations:,} are reached"
        )
    if gone:
        lines.append("; ".join(gone) + ".")
    return lines


def _pair_lines(
    origins: list[Point],
    destinations: list[Point],
    times: dict[str, dict[str, int]],
    details: dict[str, dict[str, PairDetail]],
) -> list[str]:
    """One line per point on the shorter side (origins on a tie)."""

    def label(p: Point) -> str:
        return md_cell(p.name or point_id(p))

    def time_of(o: Point, d: Point) -> str:
        s = times.get(point_id(o), {}).get(point_id(d))
        if s is None:
            return "unreachable"
        extra = details.get(point_id(o), {}).get(point_id(d)) or PairDetail()
        also = []
        if extra.distance_m is not None:
            also.append(f"{extra.distance_m / 1000:,.1f} km")
        if (single := (extra.fares or {}).get("single")) is not None:
            also.append(f"{single:,.2f} {extra.currency or ''} single".replace("  ", " "))
        return f"{round(s / 60):,} min" + (f" ({', '.join(also)})" if also else "")

    if len(origins) <= len(destinations):
        return [
            f"{label(o)} → " + " · ".join(f"{label(d)} {time_of(o, d)}" for d in destinations)
            for o in origins
        ]
    return [
        f"to {label(d)}: " + " · ".join(f"{label(o)} {time_of(o, d)}" for o in origins) for d in destinations
    ]


def _unserved(asked: tuple[MatrixProperty, ...], mode: Mode) -> list[Missing]:
    """The properties no tier serves on this mode, said rather than dropped."""
    missing = []
    if "distance" in asked and mode in SCHEDULED_MODES:
        missing.append(
            Missing(
                what="distance",
                why="distance is measured on driving, walking and cycling journeys",
                how_to_get_it="a driving, walking or cycling matrix carries it",
            )
        )
    if "fares" in asked and mode not in SCHEDULED_MODES:
        missing.append(
            Missing(
                what="fares",
                why=f"fares are for public transport, and this is a {mode} matrix",
            )
        )
    return missing


def _gaps(
    run: MatrixRun, *, pairs: int, mode: Mode, max_minutes: int, other_side: int
) -> tuple[list[Missing], list[str]]:
    """What the unreached pairs need saying: past 240 minutes, across a map
    border, or simply no time within the budget."""
    missing: list[Missing] = []
    notes: list[str] = []
    measured, long = run.measured, run.long
    if long is not None:
        past = f"{long.unreached:,} pairs past {long.searched_minutes} min"
        if long.error is not None:
            missing.append(
                Missing(
                    what=past,
                    why=f"route could not measure them: {long.error}",
                    how_to_get_it="`route` for the ones that matter",
                )
            )
            return missing, notes
        if long.beyond:
            missing.append(
                Missing(
                    what=f"{long.beyond:,} of the {past}",
                    why=f"route measures up to {MAX_LONG_PAIRS} a call; these read as unreachable",
                    how_to_get_it="split the matrix across calls",
                )
            )
        note = (
            f"{past}, the longest a matrix search reaches, measured by route instead: "
            f"{long.within:,} within {max_minutes} min"
        )
        if long.over:
            # Measured already, so say how to keep them rather than route them again.
            longest = -(-long.longest_s // 60)
            note += (
                f"; {long.over:,} longer, up to {longest} min, left unreachable "
                f"(max_minutes={longest} keeps them)"
            )
        if long.unrouted:
            note += (
                f"; {long.unrouted:,} with no route within {MAX_MINUTES} min, the longest a "
                "route measures (or with an end off the road network)"
            )
        notes.append(note)
        if long.refused:
            missing.append(
                Missing(
                    what=f"{long.refused:,} of the {past}",
                    why=f"route could not measure them: {long.refused_why}",
                )
            )
        return missing, notes
    if run.unreached_at_ceiling is not None:
        missing.append(
            Missing(
                what=f"{run.unreached_at_ceiling:,} pairs",
                why=f"unreachable within {max(MATRIX_MAX_TRAVEL_TIME_S.values()) // 60} min, the longest a "
                "matrix search reaches",
                how_to_get_it="a larger max_minutes (e.g. 360) has this matrix measure them by route, "
                "in the same call",
            )
        )
        return missing, notes
    cross = run.cross_map
    if cross is not None:
        missing.append(
            Missing(
                what=plural(cross.pairs, "pair"),
                why=f"the ends are on different TravelTime maps ({', '.join(cross.maps)}); a search "
                "with no clock time stays on one, and only a Custom drive joins some of them",
                how_to_get_it="a `departure_time` (a Custom drive), or `route`"
                if mode == "driving"
                else None,
            )
        )
    unexplained = (
        pairs - measured.reachable_pairs - len(measured.refused) * other_side - (cross.pairs if cross else 0)
    )
    if unexplained > 0:
        note = (
            f"no time for {unexplained:,} of {pairs:,} pairs: over max_minutes={max_minutes}, or no "
            f"{mode} route between the ends (one off the network, say)"
        )
        if 2 * measured.reachable_pairs < pairs:
            note += "; a larger max_minutes measures the slower ones"
        notes.append(note)
    return missing, notes


def register(mcp: MCPServer, app: AppContext) -> None:
    @mcp.tool(annotations=WRITES_FILES)
    @structured(MatrixOutput)
    async def travel_time_matrix(
        origins: Points,
        destinations: Points,
        mode: TravelMode = "driving",
        max_minutes: Annotated[
            int,
            Field(
                description="Longest journey counted, in minutes; slower pairs read as unreachable. "
                f"Past {MAX_FAST_TRAVEL_TIME_S // 60} with no clock time the call goes to Custom; past "
                f"{MATRIX_MAX_TRAVEL_TIME_S['custom'] // 60}, the pairs the search leaves unreachable are "
                f"measured by route, up to {MAX_MINUTES}."
            ),
        ] = 30,
        direction: Annotated[
            Direction,
            Field(
                description="Which side travels. `demand-to-facility` (default): `origins` are demand "
                "(a `weight` is population) travelling to `destinations`, the facilities (a `weight` "
                "is attractiveness, a `capacity` its capacity). `facility-to-demand` reverses it."
            ),
        ] = "demand-to-facility",
        traffic: Traffic = None,
        departure_time: DepartureTime = None,
        arrival_time: ArrivalTime = None,
        range_minutes: RangeMinutes = None,
        properties: Annotated[
            list[MatrixProperty] | None,
            Field(
                description="Only when asked; each adds to every reachable pair: `distance` (metres; "
                "not for public transport), `fares` (public transport ticket prices; UK only, "
                "Custom), `route` (the journey in a line with its changes; Custom)."
            ),
        ] = None,
        avoid_roads: AvoidRoads = None,
        include_roads: IncludeRoads = None,
        walking_minutes: WalkingMinutes = None,
        max_changes: MaxChanges = None,
        snap_threshold_m: SnapThreshold = None,
        snap_penalty: SnapPenalty = True,
    ) -> Reply:
        """Travel times between many places at once, every origin against
        every destination, stored as a `matrix_id`. For "nearest store to each
        customer", "who is within 30 minutes of which site" or commute times
        from a list of homes. The reply gives every pair's time (unreachable
        ones included) when they fit, and, for the smaller side, a table of
        how many points on the other side each is nearest to and how many it
        reaches. Each origin's nearest destination, with its time, is stored
        as `nearest_id`, which `export` pages through or writes; the matrix
        feeds `location_allocation`. For one journey with its legs use
        `route`; for everywhere within a time, `isochrone`; for the site that
        suits a group (an office for its staff), `best_location`.

        Each point on the searched side is one hit: on Core the smaller list,
        on Custom the side the clock time is at.
        """
        if not 1 <= max_minutes <= MAX_MINUTES:
            raise InputError(f"max_minutes must be 1..{MAX_MINUTES}; got {max_minutes} (e.g. 30).")
        asked = tuple(dict.fromkeys(properties or ()))
        options = journey_options(mode, locals())
        read_o = await read_points(app, origins, param="origins", maximum=MAX_POINTS["core"])
        read_d = await read_points(app, destinations, param="destinations", maximum=MAX_POINTS["core"])
        origin_pts, merged_o = side_points(read_o.points, "o")
        dest_pts, merged_d = side_points(read_d.points, "f")
        pairs = len(origin_pts) * len(dest_pts)
        missing = [*read_o.missing, *read_d.missing, *_unserved(asked, mode)]
        if "route" in asked and pairs > MAX_ROUTE_PAIRS:
            # The times still come back; `route` gives the journey pair by pair.
            asked = tuple(p for p in asked if p != "route")
            missing.append(
                Missing(
                    what="route",
                    why=f"{pairs:,} pairs is past the {MAX_ROUTE_PAIRS:,} a matrix carries routes for "
                    "(each is the journey's every part)",
                    how_to_get_it="ask for fewer pairs, or `route` for the ones that matter",
                )
            )
        need = custom_need(asked, mode)
        timing = resolve_timing(
            options,
            budget_minutes=max_minutes,
            origins=origin_pts,
            destinations=dest_pts,
            direction=direction,
            custom_only=need,
        )
        core_hint = ""
        if not core_served(mode):
            core_hint = f" (on Custom as TravelTime has no typical-day {mode} search where a point is)"
        elif timing.tier == "custom":
            # Name what put the search on Custom: the budget, the rest, or both.
            fixes = [
                *(
                    [f"a max_minutes of {MAX_FAST_TRAVEL_TIME_S // 60} or less"]
                    if max_minutes * 60 > MAX_FAST_TRAVEL_TIME_S
                    else []
                ),
                *(
                    []
                    if options.resolve(custom_only=need).tier == "core"
                    else ["no clock time, journey settings, fares or route"]
                ),
            ]
            core_hint = f"; Core carries {MAX_POINTS['core']:,} — {' and '.join(fixes)} to use it"
        check_matrices(
            [(len(origin_pts), len(dest_pts), timing)],
            names=("origins", "destinations"),
            remedies={n: f"split the {n} across calls{core_hint}" for n in ("origins", "destinations")},
            direction=direction,
        )
        side, searches = matrix_searches(
            len(origin_pts), len(dest_pts), direction=direction, anchor=timing.anchor
        )
        hpm = app.config.traveltime_hpm
        cap = hpm * SEARCH_MINUTES
        if searches > cap:
            if timing.anchor is None:
                how = "The smaller list is searched"
                fix = f"Pass at most {cap:,} on the smaller side, splitting it across calls"
            else:
                how = f"A {timing.anchor}_time searches the {side} side"
                fix = f"Anchor the time at the smaller side, or pass at most {cap:,} {side}s a call"
            raise InputError(
                f"{how}, one {timing.endpoint('matrix')} hit per point, and {searches:,} {side}s is past "
                f"the {cap:,} this key searches in about {SEARCH_MINUTES} minutes ({hpm:,} hits a "
                f"minute, TRAVELTIME_HPM). {fix}, or raise TRAVELTIME_HPM if the key allows more."
            )
        served = matrix_properties(asked, tier=timing.tier, mode=mode)
        run = await measure_matrix(
            app.traveltime(),
            origin_pts,
            dest_pts,
            mode=mode,
            timing=timing,
            max_minutes=max_minutes,
            direction=direction,
            properties=served,
        )
        measured = run.measured
        travel_time_s = max_minutes * 60
        matrix_id = app.store.put(
            Matrix(
                origins=tuple(origin_pts),
                destinations=tuple(dest_pts),
                times=measured.times,
                modes=(mode,),
                travel_time_s=travel_time_s,
                direction=direction,
                timing=timing,
                details=measured.details,
            ),
            f"{len(origin_pts)}x{len(dest_pts)} {mode} matrix ({max_minutes} min)",
        )
        summary = summarise(origin_pts, dest_pts, measured.times, travel_time_s)
        dest_names = {point_id(d): d.name for d in dest_pts}
        distance = "distance" in served

        def detail(o: str, d: str | None) -> PairDetail:
            return measured.details.get(o, {}).get(d or "") or PairDetail()

        nearest_id = app.store.put(
            Table(
                header=(
                    "origin_id",
                    "origin_name",
                    "nearest_destination_id",
                    "nearest_destination_name",
                    "nearest_seconds",
                    "nearest_minutes",
                    *(["distance_m"] if distance else []),
                ),
                rows=tuple(
                    (
                        r.id,
                        r.name,
                        r.nearest,
                        dest_names.get(r.nearest or ""),
                        r.nearest_s,
                        None if r.nearest_s is None else round(r.nearest_s / 60),
                        *([detail(r.id, r.nearest).distance_m] if distance else []),
                    )
                    for r in summary.by_origin
                ),
            ),
            f"each origin's nearest destination in `{matrix_id}`; blank where none is reached "
            "within the limit",
        )

        def pair(o: Point, d: Point) -> MatrixPair:
            seconds = measured.times.get(point_id(o), {}).get(point_id(d))
            return MatrixPair(
                origin=point_id(o),
                origin_name=o.name,
                destination=point_id(d),
                destination_name=d.name,
                seconds=seconds,
                minutes=_minutes(seconds),
                **detail(point_id(o), point_id(d)).model_dump(exclude_none=True),
            )

        pair_rows = [pair(o, d) for o in origin_pts for d in dest_pts]
        inline = fits_inline(pair_rows)
        file = await export_if_large(app, matrix_id, inline=inline)
        if (
            "fares" in served
            and measured.reachable_pairs
            and not any(d.fares for row in measured.details.values() for d in row.values())
        ):
            missing.append(
                Missing(
                    what="fares",
                    why="none came back; fares are priced for UK public transport only, and a "
                    "journey only for ticket types every leg of it sells",
                )
            )
        searched_pts = origin_pts if side == "origin" else dest_pts
        names = {point_id(p): p.name for p in searched_pts}
        if measured.refused:
            missing.append(
                Missing(
                    what=f"{len(measured.refused):,} of {len(searched_pts):,} {side}s",
                    why=measured.refused_why(
                        names, mode, "their pairs are unreachable, the rest are measured"
                    ),
                    how_to_get_it=refused_how(measured.refused),
                )
            )
        gaps, gap_notes = _gaps(
            run,
            pairs=pairs,
            mode=mode,
            max_minutes=max_minutes,
            other_side=len(dest_pts if side == "origin" else origin_pts),
        )
        missing += gaps
        notes = [
            n
            for n in (
                merged_note("origins", merged_o),
                merged_note("destinations", merged_d),
                measured.rescued_note(names, mode),
                *gap_notes,
            )
            if n
        ]
        table = _table(summary)
        pct = 100 * measured.reachable_pairs / pairs
        output = MatrixOutput(
            summary=MatrixSummaryOut(
                origins=len(origin_pts),
                destinations=len(dest_pts),
                mode=mode,
                max_minutes=max_minutes,
                direction=direction,
                pairs=pairs,
                reachable_pairs=measured.reachable_pairs,
                reachable_pct=round(pct, 1),
                pairs_inline=inline,
                searched=side,
                refused=list(measured.refused) or None,
                rescued=list(measured.rescued) or None,
                properties=list(served) or None,
                per_point=table,
            ),
            data=pair_rows if inline else None,
            ids=MatrixIds(matrix_id=matrix_id, nearest_id=nearest_id, file=file.path if file else None),
            basis=journey_basis(mode, timing, endpoint=timing.endpoint("matrix"), notes=notes),
            missing=missing,
        )
        if inline and max(len(origin_pts), len(dest_pts)) <= _PAIR_LINE_POINTS:
            rows = _pair_lines(origin_pts, dest_pts, measured.times, measured.details)
        else:
            rows = [
                *_table_lines(table),
                f"Too many pairs to return inline; written to `{file.path}` (CSV) and stored in the matrix."
                if file
                else "Every pair is stored; `export` writes them all.",
            ]
        return Reply(
            output,
            head=[
                f"Travel-time matrix: {len(origin_pts)} origins × {len(dest_pts)} destinations, "
                f"{mode} within {max_minutes} min ({direction}) — "
                f"{measured.reachable_pairs:,} of {pairs:,} pairs reachable ({pct:.0f}%)."
            ],
            rows=rows,
            then="`export` the nearest_id for each origin's nearest, or feed the matrix_id to "
            "`location_allocation`.",
            files=[file] if file else [],
        )
