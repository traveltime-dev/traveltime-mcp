"""`location_allocation`: one of seven allocation problems solved over a stored
`matrix_id`, stored as a `run_id`."""

from __future__ import annotations

from typing import Annotated

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from traveltime_mcp.context import AppContext
from traveltime_mcp.core.adequacy import FacilityMargin
from traveltime_mcp.core.gravity import Decay
from traveltime_mcp.core.solver_types import MARKET, FacilityStats, ProblemType
from traveltime_mcp.core.text import md_cell, plural
from traveltime_mcp.engine.location_allocation import COUNTING, allocate
from traveltime_mcp.engine.matrix import point_id
from traveltime_mcp.results.records import Matrix, Run
from traveltime_mcp.tools.output import (
    QUERY,
    UNREACHED_IDS,
    Basis,
    Reply,
    StrictModel,
    ToolOutput,
    structured,
)

# Assignments come inline up to this many rows; past it they are in the run.
ASSIGNMENTS_INLINE = 20

# Every objective is higher-is-better but the p-median's weighted travel cost.
_OBJECTIVE_LABEL: dict[ProblemType, str] = {
    "p-median": "weighted travel cost over allocated demand (lower is better at equal coverage)",
    "max-coverage": "covered demand weight",
    "capacitated": "allocated demand weight",
    "min-facilities": "covered demand weight",
    "attendance": "attendance weight",
    "market-share": "captured demand weight",
    "target-share": "captured demand weight",
}


class Search(StrictModel):
    restarts: int
    passes: int
    swaps: int


class NextBest(StrictModel):
    id: str
    name: str | None = None
    reaches: float = Field(description="demand weight it reaches that no chosen facility does")
    saves: float = Field(
        description="weighted minutes saved for demand it is nearer to than any chosen facility"
    )


class AllocationSummary(StrictModel):
    matrix_id: str
    problem_type: str
    facilities_chosen: list[str]
    allocated_weight: float
    total_demand_weight: float
    unallocated_demand_points: int
    objective: float = Field(description="in the units objective_label names")
    objective_label: str
    captured_share_pct: float | None = None
    target_met: bool | None = None
    cutoff_minutes: float
    search: Search
    allocation_inline: bool = Field(
        description=f"false past {ASSIGNMENTS_INLINE} assignments, which are then only in the stored run"
    )
    next_best: NextBest | None = Field(
        default=None,
        description="the unchosen candidate gaining most within the cutoff: uncovered demand "
        "reached first, then travel saved",
    )


class FacilityRow(StrictModel):
    id: str
    name: str | None = None
    kind: str = Field(
        description="existing (a network-adequacy facility kept open), candidate, required or competitor"
    )
    chosen: bool
    demand_points: int
    demand_weight: float
    weighted_cost: float = Field(description="its allocated demand's travel, in weight × minutes")
    capacity_used_pct: float | None = None
    lost_if_dropped: float | None = Field(
        default=None,
        description="chosen only, were it alone dropped: demand weight no other chosen facility "
        "reaches within the cutoff",
    )
    extra_travel_if_dropped: float | None = Field(
        default=None,
        description="chosen only, were it alone dropped: weighted minutes of extra travel as its "
        "other demand moves to the next nearest chosen facility; none when it is the only one",
    )


class Assignment(StrictModel):
    demand: str
    facility: str
    seconds: int
    weight: float


class AllocationData(StrictModel):
    facilities: list[FacilityRow] = Field(description="the chosen, and any competitors")
    assignments: list[Assignment] | None = Field(
        default=None,
        description="demand-to-facility rows (one per demand point, or one per point and facility "
        f"on the market types), up to {ASSIGNMENTS_INLINE}",
    )
    unallocated_demand_ids: list[str] | None = Field(
        default=None,
        description="demand points no chosen facility serves; on the market types, those no "
        f"facility reaches, rivals included (the first {UNREACHED_IDS})",
    )


class AllocationIds(StrictModel):
    run_id: str


class AllocationOutput(ToolOutput):
    summary: AllocationSummary
    data: AllocationData
    ids: AllocationIds


def _facility_row(
    f: FacilityStats, name: str | None, margin: FacilityMargin | None, *, several: bool
) -> FacilityRow:
    return FacilityRow(
        id=f.facility_id,
        name=name,
        kind=f.kind,
        chosen=f.chosen,
        demand_points=f.demand_count,
        demand_weight=round(f.demand_weight, 4),
        weighted_cost=round(f.total_weighted_cost / 60, 4),
        capacity_used_pct=None if f.capacity_used_pct is None else round(f.capacity_used_pct, 2),
        lost_if_dropped=round(margin.sole, 4) if margin else None,
        # With one chosen facility there is none for its demand to move to.
        extra_travel_if_dropped=round(margin.extra_travel_s / 60, 4) if margin and several else None,
    )


def register(mcp: MCPServer, app: AppContext) -> None:
    @mcp.tool(annotations=QUERY)
    @structured(AllocationOutput)
    async def location_allocation(
        matrix_id: str,
        problem_type: Annotated[
            ProblemType, Field(description="`methods://location-allocation` describes each.")
        ] = "p-median",
        facility_count: Annotated[
            int,
            Field(
                description="How many to open, counting `required_ids`; `min-facilities` and "
                "`target-share` find the count."
            ),
        ] = 1,
        cutoff_minutes: Annotated[
            int | None, Field(description="Travel-time cutoff; default the matrix's own travel-time limit.")
        ] = None,
        decay_kind: Decay = "linear",
        decay_beta: Annotated[
            float,
            Field(
                description="Higher decays faster, so distant demand counts for less; `linear` ignores "
                "it, `exponential` reads it per minute."
            ),
        ] = 2.0,
        default_capacity: Annotated[
            float,
            Field(
                description="Each facility's capacity, for `capacitated`, where a destination has no "
                "`capacity` of its own."
            ),
        ] = 1000.0,
        target_share_pct: Annotated[
            float | None, Field(description="Percent of demand to win, for `target-share`.")
        ] = None,
        required_ids: Annotated[
            list[str] | None,
            Field(
                description="Destination ids that must be chosen; default a `network_adequacy` "
                "matrix's existing facilities, `[]` to let them close."
            ),
        ] = None,
        competitor_ids: Annotated[
            list[str] | None,
            Field(description="Destination ids that are rivals, for `market-share` and `target-share`."),
        ] = None,
    ) -> Reply:
        """Choose facilities together from a stored `matrix_id` (from
        `travel_time_matrix` or `network_adequacy`): the best k sites to open,
        the fewest that cover all demand some site reaches within a cutoff, or
        the most share against rivals, weighing demand by each origin's
        `weight`. Returns the chosen sites, the demand each serves and what is
        lost if it alone is dropped, and the next best addition; the run is
        stored as a `run_id`.

        Which tool: this one chooses a set of sites together. To check whether
        an existing network meets a travel-time standard — who is uncovered,
        which facility the network cannot lose, which one candidate lifts
        coverage most — use `network_adequacy`; its stored matrix feeds
        `max-coverage` here when the question becomes which several sites to
        add.
        """
        matrix = app.store.require(matrix_id, Matrix)
        found = allocate(
            matrix,
            problem_type,
            ref=matrix_id,
            facility_count=facility_count,
            cutoff_minutes=cutoff_minutes,
            decay_kind=decay_kind,
            decay_beta=decay_beta,
            default_capacity=default_capacity,
            target_share_pct=target_share_pct,
            required_ids=required_ids,
            competitor_ids=competitor_ids or (),
        )
        sol, cutoff_s = found.solution, found.cutoff_s
        run_id = app.store.put(
            Run(matrix_id=matrix_id, solution=sol),
            f"{problem_type}: {', '.join(sol.chosen_facility_ids)}",
        )
        names = {point_id(d): d.name for d in matrix.destinations}
        label = _OBJECTIVE_LABEL[problem_type]
        objective = sol.objective
        if problem_type == "p-median":
            if decay_kind == "linear":
                label += ", in weight × minutes"
                objective /= 60
            else:
                label += f" — {decay_kind}-transformed units, not seconds"
        unserved = list(sol.unallocated_demand_ids)
        notes = []
        if found.kept:
            notes.append(
                f"kept the {plural(len(found.kept), 'existing facility', 'existing facilities')} open "
                "as `required_ids`"
                + (
                    f"; `facility_count` counts them, leaving room for "
                    f"{plural(facility_count - len(found.kept), 'new site')}"
                    if problem_type not in COUNTING
                    else ""
                )
                + "; pass `required_ids=[]` to let them close"
            )
        if problem_type not in COUNTING and facility_count > found.choosable:
            # Without this, every site opens with no word that the count was out of reach.
            notes.append(
                f"`facility_count` {facility_count} is more than the {found.choosable} destinations "
                "that can be chosen, so all of them are"
                + (
                    f"; pass a smaller `facility_count` (e.g. {found.choosable - 1}) to compare sites"
                    if found.choosable > 1
                    else ""
                )
            )
        mins = f"{cutoff_s / 60:g} min"
        # Search fills every slot, so a pick that serves nobody can ride along.
        added = [f for f in sol.facility_stats if f.chosen and f.kind == "candidate"]
        idle = [f.facility_id for f in added if not f.demand_count]
        if idle:
            fewer = len(sol.chosen_facility_ids) - len(idle)
            notes.append(
                ", ".join(f"`{md_cell(i)}`" for i in idle)
                + f" serve{'s' if len(idle) == 1 else ''} no demand within {mins}: "
                f"{len(added) - len(idle)} of the {len(added)} chosen candidates serve anyone"
                # A count of 0 is refused, so it isn't offered.
                + (
                    f", so `facility_count` {fewer} gives the same result"
                    if fewer and problem_type not in COUNTING
                    else ""
                )
            )
        if problem_type == "min-facilities":
            # A zero-weight point a site reaches can be left out: covering it adds nothing.
            weight = {point_id(o): o.weight for o in matrix.origins}
            beyond = [d for d in unserved if weight[d] != 0]
            if beyond:
                notes.append(
                    f"{plural(len(beyond), 'demand point')} {'is' if len(beyond) == 1 else 'are'} beyond "
                    f"{mins} from every site, so covering everyone is impossible; these are the fewest "
                    "facilities covering all reachable demand"
                )
        # Only the p-median's objective is travel: elsewhere a candidate that
        # only saves travel gains nothing.
        travel = problem_type == "p-median"
        best = found.next_best
        next_best = (
            NextBest(
                id=best.id,
                name=names.get(best.id),
                reaches=round(best.newly_covered, 4),
                saves=round(best.saves_s / 60, 4),
            )
            if best and (travel or best.newly_covered)
            else None
        )
        margin_of = {m.id: m for m in found.dropped}
        assignments = [
            Assignment(
                demand=a.demand_id,
                facility=a.facility_id,
                seconds=a.time_sec,
                weight=round(a.weight_allocated, 4),
            )
            for a in sol.allocations
        ]
        inline = len(assignments) <= ASSIGNMENTS_INLINE
        t, d = sol.totals, sol.diagnostics
        output = AllocationOutput(
            summary=AllocationSummary(
                matrix_id=matrix_id,
                problem_type=problem_type,
                facilities_chosen=list(sol.chosen_facility_ids),
                allocated_weight=round(t.allocated_weight, 4),
                total_demand_weight=round(t.total_demand_weight, 4),
                unallocated_demand_points=len(unserved),
                objective=round(objective, 4),
                objective_label=label,
                captured_share_pct=None if t.captured_share_pct is None else round(t.captured_share_pct, 2),
                target_met=t.target_met,
                cutoff_minutes=round(cutoff_s / 60, 2),
                search=Search(restarts=d.restarts, passes=d.passes, swaps=d.swaps_applied),
                allocation_inline=inline,
                next_best=next_best,
            ),
            data=AllocationData(
                facilities=[
                    _facility_row(
                        f, names.get(f.facility_id), margin_of.get(f.facility_id), several=len(margin_of) > 1
                    )
                    for f in sol.facility_stats
                ],
                assignments=assignments if inline else None,
                unallocated_demand_ids=unserved[:UNREACHED_IDS] or None,
            ),
            ids=AllocationIds(run_id=run_id),
            basis=Basis(hits=0, notes=notes),
        )
        chosen = [
            f"`{md_cell(fid)}`" + (f" ({md_cell(n)})" if (n := names.get(fid)) else "")
            for fid in sol.chosen_facility_ids
        ]
        # A market run serves every point some facility reaches, rivals included.
        unserved_label = "reached by no facility, rivals included" if problem_type in MARKET else "unserved"
        shown = ", ".join(md_cell(i) for i in unserved[:10])
        lines = [
            f"Location allocation ({problem_type}) — chosen facilities ({len(chosen)}): "
            f"{', '.join(chosen) or '—'}.",
            f"Allocated weight: {t.allocated_weight:,.1f} / {t.total_demand_weight:,.1f}"
            + (
                f"; {unserved_label}: {plural(len(unserved), 'demand point')} "
                f"({shown}{f' and {len(unserved) - 10:,} more' if len(unserved) > 10 else ''})"
                if unserved
                else ""
            )
            + ".",
            f"Objective — {label}: {objective:,.1f}.",
            *_margin_lines(found.dropped, found.uncovered, next_best, travel, cutoff_s),
        ]
        if t.captured_share_pct is not None:
            lines.append(f"Captured market share: {t.captured_share_pct:.1f}%.")
        if t.target_met is not None:
            lines.append(f"Target met: {t.target_met}.")
        lines.append(f"Search: {d.restarts} restarts, {d.passes} passes, {d.swaps_applied} swaps.")
        if not inline:
            lines.append(
                f"Assignment rows: {len(assignments):,}, past the {ASSIGNMENTS_INLINE} shown inline; "
                "they are in the stored run (`export` writes them)."
            )
        return Reply(output, head=lines, then="`make_map` draws the run; `export` writes it.")


def _margin_lines(
    dropped: tuple[FacilityMargin, ...],
    uncovered: float,
    next_best: NextBest | None,
    travel: bool,
    cutoff_s: int,
) -> list[str]:
    """Each chosen facility's loss if dropped and the next best addition, on
    coverage within the cutoff; for the p-median, whose objective is travel,
    on travel too."""
    within = f"within {cutoff_s / 60:g} min"
    # With one site there is none for its demand to move to.
    if travel and len(dropped) > 1:
        lines = [
            f"If each is dropped alone ({within}), demand weight lost / weighted minutes of extra "
            "travel: "
            + "; ".join(f"`{md_cell(m.id)}` {m.sole:,.1f} / {m.extra_travel_s / 60:,.1f}" for m in dropped)
            + "."
        ]
    else:
        lines = [
            f"If each is dropped alone, demand weight no other chosen facility reaches {within}: "
            + ", ".join(f"`{md_cell(m.id)}` {m.sole:,.1f}" for m in dropped)
            + "."
        ]
    reaches = next_best.reaches if next_best else 0.0
    gains = [f"reaches {reaches:,.1f} more demand weight"] if reaches else []
    if travel and next_best and next_best.saves:
        gains.append(f"saves {next_best.saves:,.1f} weighted minutes of travel")
    if next_best and gains:
        named = f" ({md_cell(next_best.name)})" if next_best.name else ""
        lines.append(f"Next best addition: `{md_cell(next_best.id)}`{named} {' and '.join(gains)} {within}.")
    if uncovered and not reaches:
        lines.append(
            f"No unchosen candidate reaches the {uncovered:,.1f} demand weight no chosen facility "
            f"reaches {within}."
        )
    elif not gains:
        lines.append(
            "No unchosen candidate adds coverage" + (" or saves travel" if travel else "") + f" {within}."
        )
    return lines
