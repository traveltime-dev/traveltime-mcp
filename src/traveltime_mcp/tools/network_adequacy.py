"""`network_adequacy`: a facility network against a travel-time standard,
its drop-out stress test and each candidate's lift, from one stored matrix."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, TypeVar

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from traveltime_mcp.context import AppContext
from traveltime_mcp.core.adequacy import Access
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.text import md_cell
from traveltime_mcp.core.timing import budget_seconds
from traveltime_mcp.engine.adequacy import Analysis
from traveltime_mcp.engine.adequacy import network_adequacy as measure_adequacy
from traveltime_mcp.engine.matrix import (
    MAX_POINTS,
    check_matrices,
    merged_note,
    point_id,
    refused_how,
    resolve_timing,
    side_points,
)
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import Matrix
from traveltime_mcp.tools.output import (
    QUERY,
    Missing,
    Reply,
    StrictModel,
    ToolOutput,
    fits_inline,
    journey_basis,
    structured,
)
from traveltime_mcp.tools.params import (
    BUDGET,
    RUN_MINUTES,
    AvoidRoads,
    DepartureTime,
    IncludeRoads,
    LongRun,
    MaxChanges,
    OptionalPoints,
    Points,
    RangeMinutes,
    SnapPenalty,
    SnapThreshold,
    Traffic,
    TravelMode,
    WalkingMinutes,
    journey_options,
    run_too_long,
)
from traveltime_mcp.tools.points import read_points

# Uncovered members inline: all up to `_UNCOVERED_ALL`, else the worst
# `_UNCOVERED_TOP`; the stored matrix holds every member's nearest time.
_UNCOVERED_ALL = 50
_UNCOVERED_TOP = 20
_UNCOVERED_IN_TEXT = 6

R = TypeVar("R")


class AdequacySummary(StrictModel):
    standard_minutes: int
    searched_minutes: int = Field(
        description="minutes the matrix searched: twice the standard, as far as the search "
        "reaches. An uncovered member with no facility inside it has no nearest time"
    )
    mode: str
    analysis: str
    members: int
    covered: int = Field(description="members whose nearest facility is within the standard")
    uncovered: int = Field(description="members no facility reaches within the standard")
    covered_pct: float
    facilities: int
    candidates: int
    searched_side: str = Field(description="provider or member: the side the matrix searched")
    rows_inline: bool = Field(
        description="false when by_county (keeping the least-covered) or the facility lists "
        "(keeping the top) were trimmed to fit"
    )
    uncovered_listed: int = Field(
        description="how many of the uncovered `data.uncovered` lists, worst first: fewer than "
        "`uncovered` when cut to fit"
    )
    counties: int = Field(description="distinct counties among the members")
    refused: list[str] | None = Field(
        default=None,
        description="ids on the searched side the API would not start from (no road near "
        "enough, or a place TravelTime doesn't serve): a member counts as uncovered, a "
        "provider as reaching no one",
    )
    rescued: list[str] | None = Field(
        default=None,
        description="ids on the searched side measured from a road further off than the "
        "default snap reaches, the walk to it not counted: their times are optimistic",
    )


class FacilityMembers(StrictModel):
    id: str
    name: str
    members: int = Field(description="members this facility is the nearest within-standard one for")


class CountyCoverage(StrictModel):
    county: str
    covered: int
    total: int
    pct: float


class Dropout(StrictModel):
    id: str
    name: str
    members_lost: int = Field(description="members whose only within-standard facility this is")
    pct_drop: float = Field(description="percentage-point fall in coverage if it closes")


class CandidateLift(StrictModel):
    id: str
    name: str
    newly_covered: int
    within_reach: int = Field(description="members within the standard of it, covered or not")
    pct_gain: float = Field(description="percentage-point rise in coverage if it is added alone")


class UncoveredMember(StrictModel):
    id: str
    name: str | None = None
    nearest: str | None = Field(
        default=None,
        description="id of its nearest facility; absent when none is within "
        "`summary.searched_minutes`, or the member was not searched (see `searched`)",
    )
    nearest_name: str | None = Field(default=None, description="that facility's name")
    minutes: float | None = Field(
        default=None, description="minutes to that facility, past the standard; absent when `nearest` is"
    )
    seconds: int | None = Field(default=None, description="the same, exact")
    searched: bool | None = Field(
        default=None,
        description="false for a member the API would not search from: no road near enough, "
        "or a place TravelTime doesn't serve",
    )


class AdequacyData(StrictModel):
    members_per_facility: list[FacilityMembers] | None = None
    uncovered: list[UncoveredMember] | None = Field(
        default=None,
        description="members no facility reaches within the standard, worst first: all of "
        f"them when there are {_UNCOVERED_ALL} or fewer, else the worst {_UNCOVERED_TOP}, fewer "
        "still when cut to fit (`summary.uncovered_listed`); the stored matrix has every member",
    )
    by_county: list[CountyCoverage] | None = Field(
        default=None, description="when members carry more than one county"
    )
    dropout: list[Dropout] | None = None
    candidates: list[CandidateLift] | None = None


class AdequacyIds(StrictModel):
    matrix_id: str


class AdequacyOutput(ToolOutput):
    summary: AdequacySummary
    data: AdequacyData
    ids: AdequacyIds


def _halved(rows: list[R] | None) -> list[R] | None:
    return rows[: len(rows) // 2] or None if rows else None


def _fit(data: AdequacyData) -> bool:
    """Trim `data` to fit inline; False when by_county or the facility lists
    lost rows. The uncovered go to the worst `_UNCOVERED_TOP` first, then
    by_county halves (keeping the least-covered), then the uncovered halve if
    that can make it fit, last the facility lists halve together (keeping the
    top). Every pass shortens a list, so each loop ends."""

    def fits() -> bool:
        return fits_inline(data)

    if data.uncovered and not fits():
        data.uncovered = data.uncovered[:_UNCOVERED_TOP]
    counties = len(data.by_county or [])
    while data.by_county and not fits():
        half = len(data.by_county) // 2
        data.by_county = data.by_county[half:] if half else None
    # Emptying the list buys nothing unless the rest fits without it.
    listed, data.uncovered = data.uncovered, None
    room_for_some = fits()
    data.uncovered = listed
    while room_for_some and data.uncovered and not fits():
        data.uncovered = data.uncovered[: len(data.uncovered) // 2] or None
    trimmed = False
    while not fits() and (data.members_per_facility or data.dropout or data.candidates):
        trimmed = True
        data.members_per_facility = _halved(data.members_per_facility)
        data.dropout = _halved(data.dropout)
        data.candidates = _halved(data.candidates)
    return len(data.by_county or []) == counties and not trimmed


def _uncovered_line(
    uncovered: list[UncoveredMember],
    total: int,
    *,
    searched: int,
    standard: int,
    several: bool,
    refused: Mapping[str, bool],
) -> str:
    def where(u: UncoveredMember) -> str:
        if u.searched is False:
            return (
                "TravelTime doesn't serve searches there"
                if refused[u.id]
                else "no road near it to search from"
            )
        if u.minutes is None:
            return f"none within {searched} min"
        # Rounded to the standard, a member just past it would read as covered.
        time = f"{u.minutes:g} min" if u.minutes > standard else f"just over {standard} min"
        # With one facility, its name would repeat on every member.
        return f"{md_cell(u.nearest_name or '')} {time}" if several else time

    named = uncovered[:_UNCOVERED_IN_TEXT]
    more = total - len(named)
    return (
        "Uncovered, worst first: "
        + " · ".join(f"{md_cell(u.name or u.id)} ({where(u)})" for u in named)
        + (f" · and {more:,} more" if more > 0 else "")
    )


def register(mcp: MCPServer, app: AppContext) -> None:
    @mcp.tool(annotations=QUERY)
    @structured(AdequacyOutput)
    async def network_adequacy(
        members: Annotated[
            Points,
            Field(
                description="The people or demand points; a `county` key on each gives a regional breakdown."
            ),
        ],
        facilities: Annotated[Points, Field(description="The network as it stands.")],
        candidates: Annotated[
            OptionalPoints, Field(description="Sites that could join it, for `optimize`.")
        ] = None,
        standard_minutes: Annotated[int, Field(description=BUDGET)] = 30,
        mode: TravelMode = "driving",
        analysis: Annotated[
            Analysis,
            Field(
                description="`coverage`, `dropout` (who is lost if each facility closes), `optimize` "
                "(each candidate's lift, added alone) or `all`."
            ),
        ] = "all",
        traffic: Traffic = None,
        departure_time: DepartureTime = None,
        arrival_time: Annotated[
            str | None,
            Field(
                description="Members arriving at the facility. As `departure_time`, for the time the "
                "journey ends."
            ),
        ] = None,
        range_minutes: RangeMinutes = None,
        avoid_roads: AvoidRoads = None,
        include_roads: IncludeRoads = None,
        walking_minutes: WalkingMinutes = None,
        max_changes: MaxChanges = None,
        snap_threshold_m: SnapThreshold = None,
        snap_penalty: SnapPenalty = True,
        long_run: LongRun = False,
    ) -> Reply:
        """Does a set of facilities meet a travel-time standard for a set of
        people? E.g. every patient within 30 min of a GP (an insurer's network
        adequacy), every home within 15 min of a fire station, every customer
        within 20 min of a service depot, every pupil within 45 min of a
        school. A member is covered when its nearest facility is within
        `standard_minutes`.

        Returns the share covered and each facility's load, the uncovered
        members worst first with their nearest facility and time, and, as
        `analysis` asks, who each facility's closure strands and each
        candidate's lift. The matrix (searched to twice the standard where
        limits allow) is stored as a `matrix_id`.

        Which tool: this one audits a network against a fixed standard and
        stress-tests it. To choose several sites together — the best k to
        open, or the fewest that cover everyone some site reaches — run
        `location_allocation` (`max-coverage` / `min-facilities`) on the stored matrix;
        `methods://adequacy` gives the settings.
        """
        standard_s = budget_seconds(standard_minutes, "standard_minutes")
        cap = MAX_POINTS["core"]
        read_m = await read_points(app, members, param="members", maximum=cap)
        read_f = await read_points(app, facilities, param="facilities", maximum=cap)
        read_c = await read_points(app, candidates or [], param="candidates", maximum=cap, minimum=0)
        if len(read_f.points) + len(read_c.points) > cap:
            raise InputError(
                f"facilities + candidates: {len(read_f.points) + len(read_c.points):,} points is past "
                f"the {cap:,} cap. Pass at most {cap:,}."
            )
        member_pts, merged_m = side_points(read_m.points, "m")
        facility_pts, merged_f = side_points(read_f.points, "f")
        candidate_pts, merged_c = side_points(read_c.points, "c", taken={point_id(p) for p in facility_pts})
        providers = [*facility_pts, *candidate_pts]
        timing = resolve_timing(
            journey_options(mode, locals()),
            budget_minutes=standard_minutes,
            origins=member_pts,
            destinations=providers,
        )
        remedies = {
            "members": "split the members across calls (a file takes `rows`)",
            "facilities and candidates": "name fewer facilities and candidates",
        }
        searches = check_matrices(
            [(len(member_pts), len(providers), timing)],
            names=("members", "facilities and candidates"),
            remedies=remedies,
        )
        hpm = app.config.traveltime_hpm
        total = sum(searches.values())
        if not long_run and total > hpm * RUN_MINUTES:
            most = max(searches, key=searches.__getitem__)
            remedy = remedies[most]
            # Arriving searches the providers with every member riding along.
            if len(providers) <= hpm * RUN_MINUTES and len(member_pts) <= MAX_POINTS["custom"]:
                remedy += (
                    "; or swap `departure_time` for `arrival_time`: fewer searches, but it times "
                    "journeys arriving at the facilities, not leaving the members"
                )
            raise InputError(
                f"network_adequacy: searching from the {most} takes {total:,} searches."
                + run_too_long(total, hpm, remedy)
            )

        found = await measure_adequacy(
            app.traveltime(),
            member_pts,
            facility_pts,
            candidate_pts,
            mode=mode,
            timing=timing,
            standard_s=standard_s,
        )
        measured, margins = found.measured, found.margins
        matrix_id = app.store.put(
            Matrix(
                origins=tuple(member_pts),
                destinations=tuple(providers),
                times=measured.times,
                modes=(mode,),
                travel_time_s=standard_s,
                searched_s=found.searched_s,
                timing=timing,
                roles={point_id(f): "facility" for f in facility_pts}
                | {point_id(c): "candidate" for c in candidate_pts},
            ),
            f"adequacy matrix: {len(member_pts)} members × {len(providers)} providers",
        )

        def name(p: Point) -> str:
            return p.name or point_id(p)

        provider_names = {point_id(p): name(p) for p in providers}
        names_m = {point_id(m): m.name for m in member_pts}
        member_side = measured.side == "origin"
        refused = set(measured.refused)

        def uncovered_row(a: Access) -> UncoveredMember:
            seconds = None if a.nearest_s is None else round(a.nearest_s)
            return UncoveredMember(
                id=a.id,
                name=names_m.get(a.id),
                nearest=a.nearest,
                nearest_name=provider_names.get(a.nearest or ""),
                # Rounded as the export rounds; `seconds` keeps a member just
                # past the standard from reading as at it.
                minutes=None if seconds is None else round(seconds / 60, 1),
                seconds=seconds,
                searched=False if member_side and a.id in refused else None,
            )

        gaps = found.uncovered
        counties = found.by_county(member_pts)
        data = AdequacyData(
            uncovered=[
                uncovered_row(a) for a in (gaps if len(gaps) <= _UNCOVERED_ALL else gaps[:_UNCOVERED_TOP])
            ]
            or None,
            members_per_facility=[
                FacilityMembers(id=f.id, name=provider_names[f.id], members=round(f.served))
                for f in sorted(margins.facilities, key=lambda f: -f.served)
            ],
            by_county=[
                CountyCoverage(county=c, covered=n, total=t, pct=round(100 * n / t, 1))
                for c, (n, t) in counties.items()
            ]
            if len(counties) > 1
            else None,
            dropout=[
                Dropout(
                    id=f.id,
                    name=provider_names[f.id],
                    members_lost=round(f.sole),
                    pct_drop=round(margins.pct(f.sole), 1),
                )
                for f in found.dropout
            ]
            if analysis in ("all", "dropout")
            else None,
            candidates=[
                CandidateLift(
                    id=c.id,
                    name=provider_names[c.id],
                    newly_covered=round(c.newly_covered),
                    within_reach=round(c.within_reach),
                    pct_gain=round(margins.pct(c.newly_covered), 1),
                )
                for c in found.lifts
            ]
            if analysis in ("all", "optimize") and candidate_pts
            else None,
        )
        all_counties = len(data.by_county or [])
        inline = _fit(data)

        names = names_m if member_side else provider_names
        missing = [*read_m.missing, *read_f.missing, *read_c.missing]
        if measured.refused:
            missing.append(
                Missing(
                    what=f"{len(measured.refused):,} of "
                    + (f"{len(member_pts):,} members" if member_side else f"{len(providers):,} providers"),
                    why=measured.refused_why(
                        names,
                        mode,
                        "they count as not covered" if member_side else "they are treated as reaching no one",
                    ),
                    how_to_get_it=refused_how(measured.refused),
                )
            )
        covered = round(margins.covered)
        notes = [
            n
            for n in (
                merged_note("members", merged_m),
                merged_note("facilities", merged_f),
                merged_note("candidates", merged_c),
                measured.rescued_note(names, mode),
                None
                if member_side or arrival_time
                else "searched from the providers, so times are journeys arriving there; searched from "
                "the members, journeys leaving can put some members on the other side of the standard",
            )
            if n
        ]
        output = AdequacyOutput(
            summary=AdequacySummary(
                standard_minutes=standard_minutes,
                searched_minutes=found.searched_s // 60,
                mode=mode,
                analysis=analysis,
                members=len(member_pts),
                covered=covered,
                uncovered=len(member_pts) - covered,
                covered_pct=round(margins.pct(margins.covered), 1),
                facilities=len(facility_pts),
                candidates=len(candidate_pts),
                searched_side="member" if member_side else "provider",
                rows_inline=inline,
                uncovered_listed=len(data.uncovered or []),
                counties=len(counties),
                refused=list(measured.refused) or None,
                rescued=list(measured.rescued) or None,
            ),
            data=data,
            ids=AdequacyIds(matrix_id=matrix_id),
            basis=journey_basis(mode, timing, endpoint=timing.endpoint("matrix"), notes=notes),
            missing=missing,
        )
        head = [
            f"Network adequacy — {standard_minutes} min {mode} standard: "
            f"{margins.pct(margins.covered):.1f}% covered ({covered:,} / {len(member_pts):,} members), "
            f"{len(facility_pts)} facilities, {len(candidate_pts)} candidates."
        ]
        if data.uncovered:
            head.append(
                _uncovered_line(
                    data.uncovered,
                    len(gaps),
                    searched=found.searched_s // 60,
                    standard=standard_minutes,
                    several=len(facility_pts) > 1,
                    refused=measured.refused,
                )
            )
        if data.dropout:
            head.append(
                "Drop-out, members lost if it closes: "
                + " · ".join(
                    f"{md_cell(d.name)} {d.members_lost:,} ({d.pct_drop:.1f} pp)" for d in data.dropout[:3]
                )
            )
        if data.candidates:
            head.append(
                "Best additions, newly covered: "
                + " · ".join(
                    f"{md_cell(c.name)} +{c.newly_covered:,} ({c.pct_gain:.1f} pp)"
                    for c in data.candidates[:3]
                )
            )
        if not inline:
            head.append(
                f"Too many rows to return inline; `by_county` keeps the {len(data.by_county or [])} "
                f"least-covered of {all_counties}, and the facility lists their top rows."
            )
        return Reply(
            output,
            head=head,
            rows=[
                f"{md_cell(f.name)}: the nearest facility within the standard for {f.members:,} members"
                for f in data.members_per_facility or []
            ]
            + [
                f"county {md_cell(c.county)}: {c.covered:,} / {c.total:,} covered ({c.pct:.1f}%)"
                for c in data.by_county or []
            ],
        )
