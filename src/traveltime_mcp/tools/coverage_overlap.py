"""`coverage_overlap`: the cells and demand each combination of store
networks (or each count of one network's sites) reaches, and the gap
nobody does."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import replace
from typing import Annotated, Any

import h3
from mcp.server.mcpserver import MCPServer
from pydantic import Field

from traveltime_mcp.clients.traveltime import Mode
from traveltime_mcp.context import AppContext
from traveltime_mcp.core.text import md_cell, plural
from traveltime_mcp.core.timing import budget_seconds
from traveltime_mcp.engine import retail
from traveltime_mcp.engine.place_names import busiest_places
from traveltime_mcp.errors import InputError
from traveltime_mcp.render.colors import value_bands
from traveltime_mcp.results.records import Area, Band, Cells, Group
from traveltime_mcp.tools.export import export_if_large
from traveltime_mcp.tools.output import (
    PLACES_TEXT,
    WRITES_FILES,
    PlaceRow,
    Reply,
    StrictModel,
    ToolOutput,
    place_rows,
    structured,
)
from traveltime_mcp.tools.params import (
    BUDGET,
    AvoidRoads,
    Country,
    DepartureTime,
    IncludeRoads,
    LongRun,
    MaxChanges,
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
from traveltime_mcp.tools.stores import (
    STORES,
    Ages,
    ArrivalAtStore,
    Budget,
    check_named,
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

# Past four networks the combinations (up to fifteen) stop reading as a table.
MAX_NETWORKS = 4
_SPLIT = "split the study area and run each part"


class CoverageSummary(StrictModel):
    networks: list[str]
    mode: Mode
    max_minutes: int
    country: str | None = None
    study: str | None = Field(
        default=None, description="the study area; null when the area is everywhere some network reaches"
    )
    cells: int = Field(description="cells in the study area, or everywhere some network reaches")
    demand: int | None = Field(default=None, description="null when the Data API had no population")
    demand_basis: str | None = None
    gap_cells: int | None = Field(default=None, description="study cells no network reaches")
    gap_demand: int | None = None
    gap_pct: float | None = Field(default=None, description="gap demand as a share of the study area's")
    gap_edge_cells: int | None = Field(
        default=None,
        description="gap cells on the study area's edge; a store just outside the area might "
        "reach them, but only counts if it is in `networks`",
    )
    stores: int
    catchments_built: int = Field(
        description="stores searched; far, reused and shared-point stores cost none"
    )
    stores_out_of_reach: int = Field(description="stores left unsearched: too far to reach the study area")
    study_area_searched: bool = Field(description="the study area was built by a search of its own")


class NetworkReach(StrictModel):
    network: str
    stores: int
    cells: int
    demand: int | None = None
    demand_pct: float | None = Field(default=None, description="share of the area's demand")
    shared_pct: float | None = Field(
        default=None, description="share of this network's demand another network also reaches"
    )
    shared_with: str | None = Field(
        default=None, description="the other network, or 'another network' past two"
    )


class Combination(StrictModel):
    reached_by: str
    networks: list[str] = Field(description="empty for the gap")
    gap: bool = False
    cells: int
    demand: int | None = None
    share_pct: float | None = None


class CoverageData(StrictModel):
    networks: list[NetworkReach]
    combinations: list[Combination] = Field(
        description="fewest networks first (with `count_sites`: site-count bands, most first), then the gap"
    )
    gap_places: list[PlaceRow] | None = Field(
        default=None, description="the places in the gap with the most demand, biggest first"
    )


class CoverageIds(StrictModel):
    cells_id: str
    area_id: str | None = Field(default=None, description="the study area")
    gap_area_id: str | None = Field(
        default=None, description="the whole gap, with each cell's population unless `ages` was set"
    )
    file: str | None = Field(
        default=None, description="the cells as CSV, written when too many to return inline"
    )


class CoverageOutput(ToolOutput):
    summary: CoverageSummary
    data: CoverageData
    ids: CoverageIds


def _combo_label(combo: frozenset[str], order: list[str]) -> str:
    names = [n for n in order if n in combo]
    if len(order) == 1:
        return names[0]
    if len(names) == 1:
        return f"{names[0]} only"
    if len(names) == len(order) > 2:
        return "all of " + ", ".join(names)
    return " + ".join(names)


def register(mcp: MCPServer, app: AppContext) -> None:
    @mcp.tool(annotations=WRITES_FILES)
    @structured(CoverageOutput)
    async def coverage_overlap(
        networks: Annotated[
            dict[str, Points],
            Field(
                description=f"Up to {MAX_NETWORKS} named store networks, e.g. "
                f'`{{"ours": [...], "theirs": [...]}}`. Each network: {STORES}'
            ),
        ],
        area_id: Annotated[
            str | None, Field(description="Study area: a stored area; every cell in it is counted.")
        ] = None,
        study_origin: Annotated[
            dict[str, Any] | None,
            Field(
                description="Instead of `area_id`: build the study area as the catchment of this "
                "one point, in any form the server instructions list; its `name` labels it."
            ),
        ] = None,
        mode: TravelMode = "driving",
        max_minutes: Budget = 20,
        study_mode: Annotated[
            Mode | None, Field(description="The built study area's mode; default `mode`.")
        ] = None,
        study_minutes: Annotated[
            int | None,
            Field(description=f"The built study area's minutes; default `max_minutes`. {BUDGET}"),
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
        count_sites: Annotated[
            bool, Field(description="One network only: group cells by how many of its sites reach each.")
        ] = False,
    ) -> Reply:
        """Which store networks reach each place within `max_minutes` by
        `mode`, and the gap nobody reaches. The tool for gap / whitespace
        analysis (the demand no network reaches: one network plus a study
        area), and for cannibalisation / cannibalization as overlap:
        `{"existing": [...], "proposed": [...]}` with no study area gives the
        population only the proposed stores reach (new market) against the
        population both reach (contested). For cannibalisation as trade lost,
        with each store's demand before and after, use `market_share` with
        `proposed`. For an accessibility heatmap (how many of my sites reach
        each area), give one network and `count_sites`.

        Returns the cells and demand (census residents per cell where the
        country has a census, else modelled population, labelled) for each
        combination of networks (with `count_sites`, each band of site
        counts), and the share of each network's reach that another also
        reaches. Stores these and the gap as groups of one `cells_…` result;
        with a study area, the gap also as an `area_…` with its most populous
        places named.
        """
        if not networks:
            raise InputError('networks: name at least one, e.g. {"ours": [{"lat": …, "lng": …}]}.')
        if len(networks) > MAX_NETWORKS:
            raise InputError(
                f"networks: {len(networks)} given; at most {MAX_NETWORKS}, since each combination of "
                "them is a row. Merge the lists that play the same role."
            )
        if count_sites and len(networks) > 1:
            raise InputError("count_sites: give one network, the sites to count.")
        if any(not name.strip() for name in networks):
            raise InputError("networks: every network needs a name, e.g. `ours` or `competitors`.")
        if area_id and study_origin:
            raise InputError("Pass `area_id` or `study_origin` for the study area, not both.")
        travel_time_s = budget_seconds(max_minutes)

        lists: dict[str, list[retail.Store]] = {}
        missing = []
        for i, (net, items) in enumerate(networks.items()):
            lists[net], lost = await read_stores(app, items, param=f"networks.{net}", prefix=chr(65 + i))
            missing += lost
            if not lists[net]:
                raise InputError(f"networks.{net} needs at least 1 store; got 0.")
        check_named(app, "networks", sum(map(len, lists.values())), long_run=long_run, remedy=_SPLIT)
        everyone = unique_labels([s for stores in lists.values() for s in stores])
        labelled = iter(everyone)
        lists = {net: [next(labelled) for _ in stores] for net, stores in lists.items()}
        network_of = [net for net, stores in lists.items() for _ in stores]
        names = list(lists)

        options = journey_options(mode, locals())
        timing = options.resolve(
            budget_minutes=max_minutes, places=[(s.point.lat, s.point.lng) for s in everyone]
        )
        for s in everyone:
            retail.check_catchment(s, mode=mode, travel_time_s=travel_time_s, timing=timing)
        study = app.store.require_area(area_id) if area_id else None
        areas = [
            *([("area_id: the study area", area_id, study)] if area_id and study else []),
            *(a for net, stores in lists.items() for a in stored_areas(f"networks.{net}", stores)),
        ]
        grid = retail.one_grid(areas)
        if area_id and study:
            retail.check_study_area(area_id, study, travel_time_s=travel_time_s, tier=timing.tier)
        country, unplaced = await run_country(app, given=country, stored=areas, at=everyone[0].point)

        tt = app.traveltime()
        study_timing = None
        study_label = f"stored `{area_id}`" if area_id else ""
        if study_origin:
            (origin,) = (await read_points(app, [study_origin], param="study_origin", maximum=1)).points
            s_mode, s_minutes = study_mode or mode, study_minutes or max_minutes
            s_seconds = budget_seconds(s_minutes, "study_minutes")
            study_timing = replace(options, mode=s_mode).resolve(
                budget_minutes=s_minutes, places=[(origin.lat, origin.lng)]
            )
            # The networks join on the study area's grid: a stored catchment's,
            # else the coarser of the two budgets' picks.
            grid = grid or min(
                retail.budget_grid(mode, travel_time_s, timing.tier),
                retail.budget_grid(s_mode, s_seconds, study_timing.tier),
            )
            found = await tt.h3_cells_union(
                origins=[(origin.lat, origin.lng)],
                mode=s_mode,
                travel_time_s=s_seconds,
                resolution=grid,
                search=study_timing.search,
            )
            study = Area(
                cells=dict(found),
                country=country,
                mode=s_mode,
                band=Band(lower_minutes=0, upper_minutes=s_minutes),
                origins=(origin,),
                timing=study_timing,
            )
            area_id = app.store.put(
                study, f"{s_minutes} min {s_mode} study area{f' ({country})' if country else ''}"
            )
            study_label = f"study area `{area_id}` ({s_minutes} min {s_mode})"
        study_cells = list(study.cells) if study else None

        plan = retail.plan_reach(
            tt,
            everyone,
            mode=mode,
            travel_time_s=travel_time_s,
            search=timing.search,
            resolution=grid or retail.budget_grid(mode, travel_time_s, timing.tier),
            study_cells=study_cells,
        )
        study_hits = int(study_timing is not None)
        if (cap := search_cap(app, long_run)) is not None and plan.searches + study_hits > cap:
            raise InputError(
                f"networks: {len(everyone):,} stores need {plan.searches:,} searches"
                f"{' and 1 for the study area' if study_hits else ''}, after dropping those too far "
                "to reach the study area, reusing a catchment or sharing a point; at most "
                f"{cap:,}."
                + run_too_long(plan.searches + study_hits, app.config.traveltime_hpm, _SPLIT)
                + (
                    f" The study area is stored as `{area_id}` (1 search used building it); pass "
                    "`area_id` to reuse it."
                    if study_hits
                    else ""
                )
            )
        reach = await retail.build_reach(tt, plan)
        cover = await retail.coverage(
            app.data_api(), reach, networks=network_of, study_cells=study_cells, country=country, ages=ages
        )
        demand, key = cover.demand, people_key(cover.demand)

        # (id, label, networks, cells), most-reached first.
        reached: list[tuple[str, str, list[str], dict[str, int]]] = []
        if count_sites:
            counts: dict[str, float] = dict(retail.site_counts(reach))
            for band in reversed(value_bands(counts)):
                lo, hi = round(min(band.values())), round(max(band.values()))
                gid, label = (str(lo), plural(lo, "site")) if lo == hi else (f"{lo}-{hi}", f"{lo}–{hi} sites")
                reached.append((gid, label, names, {h: round(v) for h, v in band.items()}))
        else:
            for combo in sorted(cover.combos, key=lambda c: (len(c), sorted(names.index(n) for n in c))):
                nets = [n for n in names if n in combo]
                reached.append(("+".join(nets), _combo_label(combo, names), nets, cover.combos[combo]))
        groups = [
            Group(
                id=gid,
                name=label,
                cells=dict[str, float | None](cells),
                metrics={"networks": nets, key: cover.demand_of(cells)},
                band=i if count_sites else None,
            )
            for i, (gid, label, nets, cells) in enumerate(reached)
        ]
        gap = cover.gap or []
        if gap and study:
            # A count's gap is 0 sites; otherwise it keeps the study area's own times.
            gap_cells = dict.fromkeys(gap, 0.0) if count_sites else {h: study.cells[h] for h in gap}
            groups.append(
                Group(
                    id="gap",
                    name="Nobody (gap)",
                    cells=dict[str, float | None](gap_cells),
                    metrics={"networks": [], key: cover.demand_of(gap)},
                    gap=True,
                )
            )
        result_id = app.store.put(
            Cells(
                value_label="sites" if count_sites else "seconds",
                groups=tuple(groups),
                mode=mode,
                minutes=max_minutes,
                timing=timing,
                networks={net: tuple(s.point for s in stores) for net, stores in lists.items()},
                country=country,
            ),
            f"Coverage overlap — {', '.join(names)}, {mode}, {max_minutes} min"
            + (f", {study_label}" if study_label else ""),
        )

        gap_id = gap_places = places = None
        if gap and study:
            everyone_counted = demand is not None and demand.ages is None
            gap_id = app.store.put(
                Area(
                    cells={h: study.cells[h] for h in gap},
                    country=country,
                    gap=True,
                    cell_population={h: round(demand.by_cell[h]) for h in gap if h in demand.by_cell}
                    if demand and everyone_counted
                    else None,
                    cell_population_measure=demand.measure if demand and everyone_counted else None,
                    cell_population_basis=demand.basis if demand and everyone_counted else None,
                ),
                f"Gap — {plural(len(gap), 'cell')} of {study_label} no network reaches"
                + (f" ({country})" if country else ""),
            )
            if demand:
                places = await busiest_places(app.cell_names, {h: demand.by_cell.get(h, 0.0) for h in gap})
                gap_places = place_rows(places)
        study_set = set(study_cells or ())
        edge = sum(any(n not in study_set for n in h3.grid_disk(c, 1)) for c in gap)

        whole = demand.of(cover.universe) if demand else None
        network_rows = []
        for name in names:
            mine = [c for c in cover.combos if name in c]
            row = NetworkReach(
                network=name, stores=len(lists[name]), cells=sum(len(cover.combos[c]) for c in mine)
            )
            if demand:
                row.demand = demand.of(h for c in mine for h in cover.combos[c])
                row.demand_pct = pct(row.demand, whole)
                if len(names) > 1 and row.demand:
                    shared = demand.of(h for c in mine if len(c) > 1 for h in cover.combos[c])
                    row.shared_with = (
                        "another network" if len(names) > 2 else next(n for n in names if n != name)
                    )
                    row.shared_pct = pct(shared, row.demand)
            network_rows.append(row)

        def combination(label: str, nets: list[str], cells: Collection[str]) -> Combination:
            found = cover.demand_of(cells)
            return Combination(
                reached_by=label,
                networks=nets,
                gap=not nets,
                cells=len(cells),
                demand=found,
                share_pct=pct(found, whole),
            )

        combos = [combination(label, nets, cells) for _, label, nets, cells in reached]
        if cover.gap is not None:
            combos.append(combination("nobody (gap)", [], cover.gap))
        gap_demand = cover.demand_of(cover.gap) if cover.gap is not None else None
        gap_pct = pct(gap_demand, whole)

        notes = []
        if reach.far:
            far = len(reach.far)
            notes.append(
                f"{plural(far, 'store')} left unsearched: too far from the study area "
                f"to reach it in {max_minutes} min by {mode}"
            )
        if groups:
            notes.append(groups_note(result_id, "combination", groups[0].id))
        if study_timing is not None and study_timing.search != timing.search:
            notes.append(
                f"the study area was searched {retail.searched_on(study_timing.search, study_mode or mode)} "
                f"({study_timing.endpoint('H3')}), not as the stores were"
            )
        file = await export_if_large(app, result_id)
        output = CoverageOutput(
            summary=CoverageSummary(
                networks=names,
                mode=mode,
                max_minutes=max_minutes,
                country=country,
                study=study_label.replace("`", "") or None,
                cells=len(cover.universe),
                demand=whole,
                demand_basis=demand.basis if demand else None,
                gap_cells=len(cover.gap) if cover.gap is not None else None,
                gap_demand=gap_demand,
                gap_pct=gap_pct,
                gap_edge_cells=edge or None,
                stores=len(everyone),
                catchments_built=reach.searched,
                stores_out_of_reach=len(reach.far),
                study_area_searched=bool(study_hits),
            ),
            data=CoverageData(networks=network_rows, combinations=combos, gap_places=gap_places),
            ids=CoverageIds(
                cells_id=result_id, area_id=area_id, gap_area_id=gap_id, file=file.path if file else None
            ),
            basis=store_basis(
                reach, timing, [mode, *([study_mode or mode] if study_hits else [])], demand, notes
            ),
            missing=[*store_missing(reach, mode, unplaced or cover.unmeasured), *missing],
        )

        area_text = (
            f"study area {plural(len(cover.universe), 'cell')}"
            if study_cells is not None
            else f"area: everywhere some network reaches, {plural(len(cover.universe), 'cell')}"
        )
        head = [
            f"Coverage overlap — {plural(len(names), 'network')}, {max_minutes} min "
            f"{mode}{f', {study_label}' if study_label else ''}{f' ({country})' if country else ''}: "
            f"{area_text}{f', {whole:,} demand ({demand.basis})' if demand else ''}."
        ]
        for r in network_rows:
            line = f"{r.network}: {plural(r.stores, 'store')}, reach {plural(r.cells, 'cell')}"
            if r.demand is not None:
                line += (
                    f", {r.demand:,} demand ({r.demand_pct:.1f}%)"
                    if r.demand_pct is not None
                    else ", 0 demand"
                )
            if r.shared_pct is not None:
                line += f"; {r.shared_pct:.1f}% of that is also reached by {r.shared_with}"
            head.append(line)
        if cover.gap is not None:
            head.append(
                f"Gap: {plural(len(cover.gap), 'cell')}"
                + (
                    f", {gap_demand:,} demand ({gap_pct:.1f}% of the study area)"
                    if gap_pct is not None
                    else ""
                )
                + " — reached by no network"
                + (f"; stored whole as `{gap_id}`." if gap_id else ".")
            )
            if gap_places and places:
                head.append(
                    f"Most demand in the gap{places.scope()}: "
                    + " · ".join(f"{md_cell(p.place)} {p.people:,}" for p in gap_places[:PLACES_TEXT])
                    + "."
                )
            if edge:
                head.append(
                    f"{plural(edge, 'gap cell sits', 'gap cells sit')} on the study area's edge: a "
                    "store just outside it could reach them, but it only counts if you listed it."
                )

        def combo_line(c: Combination) -> str:
            figures = ""
            if c.demand is not None:
                figures = f", {c.demand:,} demand" + (
                    f" ({c.share_pct:.1f}%)" if c.share_pct is not None else ""
                )
            return f"{c.reached_by}: {plural(c.cells, 'cell')}{figures}"

        return Reply(
            output,
            head,
            rows=[combo_line(c) for c in combos],
            more=lambda n: f"… {n} more combinations",
            then="`make_map` draws it; `export` writes it.",
            files=[file] if file else [],
        )
