"""`market_share`: who wins each place among competing stores, by nearest
store or Huff gravity, and before and after proposed stores open."""

from __future__ import annotations

from typing import Annotated

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from traveltime_mcp.clients.traveltime import Mode
from traveltime_mcp.context import AppContext
from traveltime_mcp.core.text import plural
from traveltime_mcp.core.timing import budget_seconds
from traveltime_mcp.engine import retail
from traveltime_mcp.engine.retail import Method
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import Cells, Group, MetricValue
from traveltime_mcp.tools.export import export_if_large
from traveltime_mcp.tools.output import WRITES_FILES, Reply, StrictModel, ToolOutput, fits_inline, structured
from traveltime_mcp.tools.params import (
    AvoidRoads,
    Country,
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
from traveltime_mcp.tools.stores import (
    STORES,
    Ages,
    ArrivalAtStore,
    Budget,
    check_named,
    check_weights,
    groups_note,
    pct,
    people_key,
    read_stores,
    run_country,
    search_cap,
    store_basis,
    store_missing,
    stored_areas,
    unique_labels,
)

_NARROW = "narrow the stores to the ones that compete"


class Cannibalisation(StrictModel):
    existing_before: int = Field(description="the existing stores' demand before")
    existing_after: int = Field(description="the existing stores' demand after the proposed open")
    lost: int = Field(description="what the existing stores lose: cannibalised demand")
    lost_pct: float | None = Field(default=None, description="lost, as a share of existing_before")
    proposed_won: int = Field(description="what the proposed stores win")
    taken_from_existing: int
    new_demand: int = Field(description="what the proposed stores win that was nobody's")


class MarketShareSummary(StrictModel):
    method: Method
    alpha: float | None = Field(default=None, description="huff only")
    beta: float | None = Field(default=None, description="huff only")
    mode: Mode
    max_minutes: int
    country: str | None = None
    area_id: str | None = None
    stores: int
    proposed: int
    catchments_built: int = Field(
        description="stores searched; reused catchments and shared points cost none"
    )
    measure: str = Field(
        description="expected customers (huff), or population or people aged a band (nearest)"
    )
    demand_in_reach: int | None = Field(default=None, description="null when the Data API had no population")
    demand_basis: str | None = None
    contested_demand: int | None = Field(default=None, description="huff: demand reachable by 2+ stores")
    contested_pct: float | None = None
    cannibalisation: Cannibalisation | None = Field(
        default=None, description="with proposed stores, when demand was measured"
    )
    stores_inline: bool = Field(description="false when the rows are only in the stored result")


class StoreShare(StrictModel):
    store: str
    role: str | None = Field(default=None, description="existing or proposed, with proposed stores")
    attractiveness: float | None = Field(default=None, description="huff only")
    attractiveness_source: str | None = Field(
        default=None, description="supplied, floored, density or density-unavailable"
    )
    cells_won: int
    demand: int | None = Field(
        default=None, description="expected customers (huff) or population (nearest), after"
    )
    demand_before: int | None = Field(default=None, description="with proposed stores")
    change: int | None = None
    share_pct: float | None = None


class MarketShareIds(StrictModel):
    cells_id: str
    file: str | None = Field(
        default=None, description="the cells as CSV, written when too many to return inline"
    )


class MarketShareOutput(ToolOutput):
    summary: MarketShareSummary
    data: list[StoreShare] | None = Field(default=None, description="one row per store")
    ids: MarketShareIds


def register(mcp: MCPServer, app: AppContext) -> None:
    @mcp.tool(annotations=WRITES_FILES)
    @structured(MarketShareOutput)
    async def market_share(
        stores: Annotated[Points, Field(description=f"2+, or 1+ with `proposed`. {STORES}")],
        proposed: Annotated[
            OptionalPoints,
            Field(description=f"New stores: each store's demand comes back before and after. {STORES}"),
        ] = None,
        method: Annotated[
            Method,
            Field(
                description="`huff`: each cell's population splits between the stores reaching it "
                "by `attractiveness**alpha / travel_time**beta`. Attractiveness is nearby POI "
                "density unless a store sets an `attractiveness` key; a `size` key only sets a "
                "minimum for it; the `source` column says which was used. `nearest`: each cell "
                "goes to the fastest store; weights are ignored. `methods://huff` helps choose."
            ),
        ] = "huff",
        mode: TravelMode = "driving",
        max_minutes: Budget = 20,
        alpha: float = 1.0,
        beta: float = 2.0,
        area_id: Annotated[
            str | None,
            Field(
                description="Study area: a stored area such as a `divisions` result; territories "
                "and demand are clipped to it."
            ),
        ] = None,
        country: Country = None,
        ages: Ages = None,
        traffic: Traffic = None,
        departure_time: DepartureTime = None,
        arrival_time: ArrivalAtStore = None,
        range_minutes: RangeMinutes = None,
        walking_minutes: WalkingMinutes = None,
        max_changes: MaxChanges = None,
        avoid_roads: AvoidRoads = None,
        include_roads: IncludeRoads = None,
        snap_threshold_m: SnapThreshold = None,
        snap_penalty: SnapPenalty = True,
        long_run: LongRun = False,
    ) -> Reply:
        """Who wins each place among competing stores, and how much demand each
        takes: Huff / gravity market share (`method="huff"`), store territories
        or a travel-time Voronoi, "which store is closest to each place"
        (`method="nearest"`), and cannibalisation / cannibalization as trade
        lost, with the new stores as `proposed`. For cannibalisation as
        overlap (how much of a new store's catchment the existing stores
        already reach) or the gaps no store reaches, use `coverage_overlap`.

        Returns each store's demand and share; with `proposed`, before and
        after, what the existing stores lose and how much of the proposed
        stores' take is new. Demand is census residents per cell where the
        country has a census, else modelled population, labelled either way.
        Stores the cells each store wins as a `cells_…` result, a group per
        store.
        """
        travel_time_s = budget_seconds(max_minutes)
        given, missing = await read_stores(app, stores, param="stores", prefix="S")
        new, new_missing = await read_stores(app, proposed or [], param="proposed", prefix="P")
        least = 1 if new else 2
        if len(given) < least:
            raise InputError(
                f"stores needs at least {plural(least, 'store')}"
                f"{'' if new else ' (1 with `proposed`)'}; got {len(given)}."
            )
        check_named(app, "stores + proposed", len(given) + len(new), long_run=long_run, remedy=_NARROW)
        everyone = unique_labels([*given, *new])
        existing, added = everyone[: len(given)], everyone[len(given) :]
        # Only huff has an attractiveness term; nearest says it ignored them.
        if method == "huff":
            check_weights("stores", existing)
            check_weights("proposed", added)

        timing = journey_options(mode, locals()).resolve(
            budget_minutes=max_minutes, places=[(s.point.lat, s.point.lng) for s in everyone]
        )
        for s in everyone:
            retail.check_catchment(s, mode=mode, travel_time_s=travel_time_s, timing=timing)
        study = app.store.require_area(area_id) if area_id else None
        areas = [
            *([("area_id: the study area", area_id, study)] if area_id and study else []),
            *stored_areas("stores", existing),
            *stored_areas("proposed", added),
        ]
        grid = retail.one_grid(areas)
        if area_id and study:
            retail.check_study_area(area_id, study, travel_time_s=travel_time_s, tier=timing.tier)

        tt = app.traveltime()
        plan = retail.plan_reach(
            tt,
            everyone,
            mode=mode,
            travel_time_s=travel_time_s,
            search=timing.search,
            resolution=grid or retail.budget_grid(mode, travel_time_s, timing.tier),
            study_cells=study.cells if study else None,
        )
        if (cap := search_cap(app, long_run)) is not None and plan.searches > cap:
            raise InputError(
                f"stores + proposed: {len(everyone):,} stores need {plan.searches:,} searches, after "
                f"dropping those reusing a catchment or sharing a point; at most {cap:,}."
                + run_too_long(plan.searches, app.config.traveltime_hpm, _NARROW)
            )
        country, unplaced = await run_country(app, given=country, stored=areas, at=everyone[0].point)
        reach = await retail.build_reach(tt, plan)
        share = await retail.market_share(
            app.data_api(),
            reach,
            existing=len(existing),
            method=method,
            alpha=alpha,
            beta=beta,
            country=country,
            ages=ages,
        )

        huff, demand = method == "huff", share.demand
        key = "expected_customers" if huff else people_key(demand)
        total = sum(share.after.demand)
        rows: list[StoreShare] = []
        groups: list[Group] = []
        for i, s in enumerate(everyone):
            now = share.after.demand[i]
            was = share.before.demand[i] if share.before and i < len(existing) else 0.0
            role = ("existing" if i < len(existing) else "proposed") if added else None
            pull = share.pulls[i] if huff else None
            row = StoreShare(
                store=s.label,
                role=role,
                attractiveness=pull.value if pull else None,
                attractiveness_source=pull.source if pull else None,
                cells_won=len(share.after.won[i]),
            )
            metrics: dict[str, MetricValue] = {
                key: round(now) if demand else None,
                "share_pct": pct(now, total) if demand else None,
            }
            if demand:
                row.demand, row.share_pct = round(now), pct(now, total)
            if pull:
                metrics |= {"attractiveness": pull.value, "attractiveness_source": pull.source}
            if role:
                metrics |= {"role": role, f"{key}_before": round(was) if demand else None}
                if demand:
                    row.demand_before, row.change = round(was), round(now - was)
            rows.append(row)
            won: dict[str, float | None] = dict(share.after.won[i])
            groups.append(Group(id=s.label, name=s.label, cells=won, site=s.point, metrics=metrics))

        label = "huff" if huff else "nearest store"
        count = plural(len(existing), "store") + (f" + {len(added)} proposed" if added else "")
        result_id = app.store.put(
            Cells(
                value_label="seconds",
                groups=tuple(groups),
                mode=mode,
                minutes=max_minutes,
                timing=timing,
                country=country,
            ),
            f"Market share ({label}) — {count}, {mode}, {max_minutes} min",
        )

        notes: list[str] = []
        contested = contested_pct = None
        if huff and demand:
            contested, contested_pct = round(share.contested), pct(share.contested, demand.total)
            if demand.total and share.contested < 0.1 * demand.total:
                notes.append(
                    "the catchments barely overlap, so attractiveness, alpha and beta can barely "
                    "move the shares"
                )
        weighted = [
            s.label for s in everyone if s.point.size is not None or s.point.attractiveness is not None
        ]
        if not huff and weighted:
            notes.append(
                f"`size`/`attractiveness` on {', '.join(weighted)} ignored: only "
                '`method="huff"` weights stores'
            )
        if huff:
            notes += retail.swamped_sizes(everyone, share.pulls)
        if reach.far:
            far = ", ".join(s.label for s in reach.far)
            notes.append(f"{far} not searched: too far to reach `{area_id}` in {max_minutes} min {mode}")
        notes += _idle_stores(
            reach, share.after.won, area_id=area_id, reach_text=f"{max_minutes} min {mode}", huff=huff
        )
        notes.append(groups_note(result_id, "store's territory", everyone[0].label))

        cannibal = None
        if share.before and demand:
            before = sum(share.before.demand)
            after = sum(share.after.demand[: len(existing)])
            won_new = sum(share.after.demand[len(existing) :])
            lost = before - after
            cannibal = Cannibalisation(
                existing_before=round(before),
                existing_after=round(after),
                lost=round(lost),
                lost_pct=pct(lost, before),
                proposed_won=round(won_new),
                taken_from_existing=round(lost),
                new_demand=round(won_new - lost),
            )
        inline = fits_inline(rows)
        measure = "expected customers" if huff else key.replace("_", " ")
        file = await export_if_large(app, result_id)
        output = MarketShareOutput(
            summary=MarketShareSummary(
                method=method,
                alpha=alpha if huff else None,
                beta=beta if huff else None,
                mode=mode,
                max_minutes=max_minutes,
                country=country,
                area_id=area_id,
                stores=len(existing),
                proposed=len(added),
                catchments_built=reach.searched,
                measure=measure,
                demand_in_reach=demand.total if demand else None,
                demand_basis=demand.basis if demand else None,
                contested_demand=contested,
                contested_pct=contested_pct,
                cannibalisation=cannibal,
                stores_inline=inline,
            ),
            data=rows if inline else None,
            ids=MarketShareIds(cells_id=result_id, file=file.path if file else None),
            basis=store_basis(reach, timing, [mode], demand, notes),
            missing=[*store_missing(reach, mode, unplaced or share.unmeasured), *missing, *new_missing],
        )

        header = f"Market share — huff (α={alpha:g}, β={beta:g})" if huff else "Market share — nearest store"
        in_reach = f", {demand.total:,} in reach ({demand.basis})" if demand else ""
        head = [
            f"{header}, {mode}, {max_minutes} min{f' ({country})' if country else ''}"
            f"{f', within `{area_id}`' if area_id else ''}: {count}{in_reach}."
        ]
        if cannibal:
            head += [
                f"Existing stores: {cannibal.existing_before:,} before, {cannibal.existing_after:,} "
                f"after adding {len(added)} proposed — cannibalised {cannibal.lost:,} "
                f"({cannibal.lost_pct or 0:.1f}% of the existing stores' demand).",
                f"Proposed stores win {cannibal.proposed_won:,}: {cannibal.taken_from_existing:,} "
                f"taken from existing stores, {cannibal.new_demand:,} new.",
            ]
        if contested_pct is not None:
            head.append(f"Contested demand: {contested_pct:.1f}% of reach is reachable by 2+ stores.")

        def line(r: StoreShare) -> str:
            role = f" ({r.role})" if r.role else ""
            figures = ""
            if r.demand is not None:
                share_text = f"{r.share_pct:.1f}%" if r.share_pct is not None else "—"
                moved = f"{r.demand_before:,} → " if r.demand_before is not None else ""
                change = f" ({r.change:+,})" if r.change is not None else ""
                figures = f", {moved}{r.demand:,} {measure}{change}, {share_text}"
            pull = (
                f", attractiveness {r.attractiveness:,.0f} ({r.attractiveness_source})"
                if r.attractiveness is not None
                else ""
            )
            return f"{r.store}{role}: {r.cells_won:,} cells won{figures}{pull}"

        return Reply(
            output,
            head,
            rows=[line(r) for r in rows]
            if inline
            else ["Too many stores to return inline; they are in the stored result (`export` writes them)."],
            more=lambda n: f"… {n} more stores; `export` writes them all",
            then="`make_map` draws the territories.",
            files=[file] if file else [],
        )


def _idle_stores(
    reach: retail.Reach,
    won: list[dict[str, int]],
    *,
    area_id: str | None,
    reach_text: str,
    huff: bool,
) -> list[str]:
    """Notes for the stores searched that win no cell, so a zero isn't read as
    a site that would take no trade: those whose catchment misses the study
    area, and, by nearest store, those reaching only cells a nearer store
    wins (under huff such a store still takes a share of each)."""
    skipped = {id(s) for s in reach.far} | {id(s) for s, _ in reach.rejected}
    missing, beaten = [], []
    for store, cells, taken in zip(reach.stores, reach.cells, won, strict=True):
        if id(store) in skipped or taken:
            continue
        if not cells:
            missing.append(store.label)
        else:
            beaten.append(f"{store.label} ({plural(len(cells), 'cell')})")
    notes = []
    if missing and area_id:
        notes.append(
            f"{', '.join(missing)}: the {reach_text} catchment reaches none of `{area_id}`, so "
            "wins nothing there; widen the study area or the time to measure its trade"
        )
    if beaten and not huff:
        notes.append(
            f"{', '.join(beaten)}: reaches them but wins none, as another store reaches each as "
            "fast or faster (a tie goes to the store listed first, existing before proposed)"
        )
    return notes
