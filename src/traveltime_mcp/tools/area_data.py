"""`area_data`: what is in one stored area, or several side by side."""

from __future__ import annotations

import asyncio
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from pydantic import BeforeValidator, Field

from traveltime_mcp.clients.data_api import (
    CENSUS_SHARES,
    DEFAULT_HPM,
    DataApiClient,
    DataApiError,
    Measure,
    countries_with,
)
from traveltime_mcp.context import AppContext
from traveltime_mcp.core.text import plural
from traveltime_mcp.engine.area_stats import (
    AT,
    BRAND,
    LAYERS,
    SMALLER_AREA,
    Layer,
    Reading,
    brand_item,
    check_count,
    common_basis,
    read_area,
)
from traveltime_mcp.engine.countries import area_country
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import (
    OPEN_SPACE_ESTIMATE,
    Area,
    Cells,
    Environment,
    Group,
    Scalar,
    Table,
    Transit,
)
from traveltime_mcp.tools.combine import area_refs
from traveltime_mcp.tools.export import export_if_large
from traveltime_mcp.tools.output import (
    WRITES_FILES,
    Basis,
    Missing,
    Reply,
    StrictModel,
    ToolOutput,
    fits_inline,
    structured,
)

# The fewest areas one call takes, however many layers; up to it a table of
# rows always comes inline.
INLINE_AREAS = 20
# Areas are read about one Data API request per layer each, paced to its
# allowance, so a call reads about this many minutes' worth of it.
BACKEND_MINUTES = 2
# Items one call counts: each is at least one Data API request per area.
MAX_COUNT = 10
# How many of an area's largest parks the answer lists.
_LISTED_SPACES = 10

AreaIds = Annotated[
    list[str],
    BeforeValidator(lambda v: [v] if isinstance(v, str) else v),
    Field(
        description="Stored areas: `area_…`, a `cells_…` result or one group of it, or an "
        "`isochrone` `table_id`, which stands for all its areas."
    ),
]


class Income(StrictModel):
    net_household_income: float | None = None
    currency: str | None = None
    source: str | None = None


class PoiMix(StrictModel):
    total: int
    evenness: float | None = Field(default=None, description="category evenness, 0–1")
    top_categories: dict[str, int] = Field(
        default_factory=dict, description="POIs under each category they list, as `count` counts them"
    )


class GreenFeature(StrictModel):
    name: str | None = None
    kind: str | None = None
    whole_polygon_km2: float = Field(description="the whole space, most of it may lie outside")
    cells_reached: int


class GreenSpace(StrictModel):
    km2: float = Field(description=f"public open space in the area, an estimate: {OPEN_SPACE_ESTIMATE}")
    green_cover_share: float | None = Field(
        default=None,
        description="0–1 under trees, shrub, grass, crops or wetland, over the cells "
        "with a green-cover reading",
    )
    largest: list[GreenFeature]
    features: int
    features_floor: bool | None = Field(
        default=None, description="true: `features` is a minimum, one full page of spaces"
    )


class AreaSummary(StrictModel):
    area_id: str
    stats_id: str = Field(description="the same cells with these figures stored")
    origin_id: str | None = Field(default=None, description="an isochrone ring's origin id")
    origin: str | None = Field(
        default=None, description="its origin's name, or the `name` given a catchment of several"
    )
    country: str
    cells: int
    population: int | None = None
    population_basis: str | None = None
    modelled_population: int | None = None
    households: int | None = None
    income: Income | None = None
    shares: dict[str, float] = Field(
        default_factory=dict, description="demographic shares as fractions (0–1), by the census field"
    )
    division: str | None = Field(default=None, description="the division the area is")
    cells_with_population_rows: int | None = Field(
        default=None, description="cells with a per-cell figure, for export"
    )
    pois: PoiMix | None = None
    transit: Transit | None = None
    environment: Environment | None = None
    green_space: GreenSpace | None = None
    counts: dict[str, int] | None = Field(
        default=None,
        description="POIs per `count` item, keyed as given (a category on any category a POI lists)",
    )
    counts_floor: list[str] | None = Field(
        default=None, description="the `counts` keys whose number is a minimum, not exact"
    )


class AreaDataSummary(StrictModel):
    areas: int
    population_basis: str | None = None


class AreaDataIds(StrictModel):
    table_id: str | None = Field(default=None, description=f"past {INLINE_AREAS} areas: the rows, if long")
    stats_ids: list[str]
    land_cover_id: str | None = None
    files: list[str] | None = Field(
        default=None, description="each area's cells as CSV, where too large to return inline"
    )
    file: str | None = Field(default=None, description=f"past {INLINE_AREAS} areas: the rows as CSV, if long")


class AreaDataOutput(ToolOutput):
    summary: AreaSummary | AreaDataSummary | None = Field(
        default=None, description="one area's figures, or the number of areas when several are compared"
    )
    data: list[AreaSummary] | None = Field(
        default=None, description="each area's figures, when several are compared"
    )
    ids: AreaDataIds | None = None


def max_areas(layers: int, hpm: float | None) -> int:
    """The most areas one call reads `layers` layers (and count items) for."""
    return max(INLINE_AREAS, int((hpm or DEFAULT_HPM) * BACKEND_MINUTES) // max(1, layers))


def _summary(area_id: str, stats_id: str, area: Area, reading: Reading) -> AreaSummary:
    stats, census, cover = reading.stats, area.census, reading.cover
    origin = area.origins[0] if len(area.origins) == 1 else None
    return AreaSummary(
        area_id=area_id,
        stats_id=stats_id,
        origin_id=origin.id if origin else None,
        # A catchment of several origins carries the caller's `name` instead.
        origin=origin.name if origin else area.name,
        country=area.country or "",
        cells=len(area.cells),
        population=census.people if census else None,
        population_basis=census.basis if census and census.people is not None else None,
        modelled_population=census.population if census and census.residents is not None else None,
        households=census.households if census else None,
        income=Income(
            net_household_income=census.net_household_income,
            currency=census.income_currency,
            source=census.income_source,
        )
        if census and census.net_household_income is not None
        else None,
        shares={k: round(v, 4) for k in CENSUS_SHARES if (v := getattr(census, k)) is not None}
        if census
        else {},
        division=area.division.name if area.division else None,
        cells_with_population_rows=len(area.cell_population) if area.cell_population is not None else None,
        pois=PoiMix(
            total=stats.poi_total,
            evenness=round(stats.diversity, 2) if stats.diversity else None,
            top_categories=dict(list(stats.poi_mix.items())[:10]),
        )
        if stats.poi_total is not None
        else None,
        transit=stats.transit,
        environment=stats.environment,
        green_space=GreenSpace(
            km2=round(cover.land_cover.open_space_m2 / 1_000_000, 2),
            green_cover_share=cover.land_cover.green_share,
            features=len(cover.spaces),
            features_floor=cover.floor or None,
            largest=[
                GreenFeature(
                    name=s.name,
                    kind=s.kind or None,
                    whole_polygon_km2=round(s.area_m2 / 1_000_000, 2),
                    cells_reached=s.cells,
                )
                for s in cover.spaces[:_LISTED_SPACES]
            ],
        )
        if cover
        else None,
        counts=stats.counts,
        counts_floor=stats.counts_floor or None,
    )


async def _catalog_notes(
    data_api: DataApiClient, country: str, area: Area, environment: Environment | None
) -> tuple[list[str], bool]:
    """What the catalog adds: a country with no census or no environment
    layers at all, and where the environment figures come from; and whether
    the country has environment layers. The catalog is context, not data, so
    an unreachable one adds nothing."""
    try:
        catalog = await data_api.catalog()
        entry = await data_api.catalog_country(country)
    except DataApiError:
        return [], True
    if entry is None:
        return [], True
    layers = entry.get("layers") or {}
    notes = []
    if (
        area.census
        and area.census.census_source is None
        and not (layers.get("census") or {}).get("available", True)
    ):
        notes.append(
            f"demographics: not available for {entry['name']} — the Data API has no census there, so "
            "the population figure is a modelled estimate only"
        )
    if environment is None:
        return notes, True
    layer = layers.get("environment") or {}
    if not layer.get("available"):
        if environment.assessed:
            return notes, True
        served = countries_with(catalog, "environment")
        notes.append(
            f"environment layers aren't available for {entry['name']} yet"
            + (f"; they are for {', '.join(served)}" if served else "")
        )
        return notes, False
    sources = catalog.get("sources", {})
    named = [
        f"{sources[sid]['name']} ({sources[sid]['vintage']})"
        for sid in layer.get("sources") or []
        if sid in sources
    ]
    if named and environment.assessed:
        notes.append(f"sources: {'; '.join(named)} — licences in `coverage://countries/{entry['code']}`")
    return notes, True


def _exposed_on(
    environment: Environment | None, exposed: dict[Measure, tuple[int, int]], measure: Measure | None
) -> Environment | None:
    """`environment` with its people counts on the compared measure; none where the area lacks it."""
    if environment is None or measure is None:
        return environment
    loud, zone3 = exposed.get(measure, (None, None))
    return environment.model_copy(update={"people_road_55db": loud, "people_flood_zone3": zone3})


def _brand_notes(readings: list[Reading], countries: list[str]) -> list[str]:
    """The brand names each brand count took in, per country, as counted."""
    names: dict[str, dict[str, set[str]]] = {}
    for reading, country in zip(readings, countries, strict=True):
        for item, brands in reading.brands.items():
            names.setdefault(item, {}).setdefault(country, set()).update(brands)
    notes = []
    for item, by_country in names.items():
        for country, counted in by_country.items():
            if len(counted) > 1:
                where = f" in {country}" if len(by_country) > 1 else ""
                # Narrowed with `@`, a name outside the categories counts nothing.
                within = " within its categories" if AT in item else ""
                notes.append(
                    f"{item} counts all of these brand names{within}{where}: {', '.join(sorted(counted))}"
                )
    return notes


def _missing(area: Area, reading: Reading) -> list[Missing]:
    missing = [
        # A layer past its cell limit ends on the way round it; any other reason is all why.
        Missing(
            what=layer,
            why=reason.removesuffix(f" — {SMALLER_AREA}"),
            how_to_get_it=SMALLER_AREA if reason.endswith(SMALLER_AREA) else None,
        )
        for layer, reason in reading.stats.unavailable.items()
    ]
    census = reading.census
    if census and census.census_source and census.net_household_income is None:
        missing.append(
            Missing(
                what="household income", why="this area's census publisher has no small-area income series"
            )
        )
    return missing


def _row(s: AreaSummary) -> dict[str, Scalar]:
    """One area's figures as a table row, for a comparison too long to return inline."""
    row: dict[str, Scalar] = {
        "area_id": s.area_id,
        "stats_id": s.stats_id,
        "origin_id": s.origin_id,
        "origin": s.origin,
        "country": s.country,
        "cells": s.cells,
        "population": s.population,
        "population_basis": s.population_basis,
        "modelled_population": s.modelled_population,
        "households": s.households,
        "net_household_income": s.income.net_household_income if s.income else None,
        **s.shares,
        "pois": s.pois.total if s.pois else None,
        "transit_stations": s.transit.stations if s.transit else None,
        "transit_lines": s.transit.lines if s.transit else None,
        "green_space_km2": s.green_space.km2 if s.green_space else None,
        "green_cover_share": s.green_space.green_cover_share if s.green_space else None,
        **{f"count {k}": v for k, v in (s.counts or {}).items()},
    }
    if s.counts:
        # Which counts are minimums, as the text says "at least".
        row["counts_floor"] = ";".join(s.counts_floor or ())
    if s.environment:
        row |= {
            f"environment {k}": v
            for k, v in s.environment.model_dump(exclude={"assessed", "deprivation_mixed"}).items()
        }
    return row


def _who(summary: AreaSummary) -> str:
    who = " ".join(x for x in (summary.origin_id, summary.origin) if x)
    return f"{who} " if who else ""


def register(mcp: MCPServer, app: AppContext) -> None:
    @mcp.tool(annotations=WRITES_FILES)
    @structured(AreaDataOutput)
    async def area_data(
        area_ids: AreaIds,
        layers: Annotated[
            list[Layer] | None,
            Field(
                description="What to read; default all. `population`: residents (census where the "
                "country has one, else modelled, labelled), households, income, demographic rates. "
                "`pois`: distinct POIs and the top categories. `transit`: stations and lines. "
                "`environment` (docs: Neighbourhood): noise, air, flood, deprivation, broadband, crime "
                "(`coverage://countries` says where). `land_cover` (docs: Open spaces): public open space "
                "and green cover (for one area, also stored as a map layer)."
            ),
        ] = None,
        count: Annotated[
            list[str] | None,
            Field(
                description=f"Up to {MAX_COUNT} category ids or brands to count in each area. A category "
                "id goes bare (`supermarket`; `cafe` includes coffee shops, `detail:cafe` not), counting "
                "a POI under any category it lists. Pair a brand with its kind of place after `@`: "
                "`brand:Tesco@supermarket,convenience_store` (not Tesco Bank), `brand:Costa@cafe`; ask "
                "the user when the kind is unclear."
            ),
        ] = None,
        country: Annotated[
            str | None,
            Field(description="ISO-2 code. Only for an area stored without one; other areas keep their own."),
        ] = None,
    ) -> Reply:
        """What is in a stored area, or several side by side: population and
        demographics, POIs, transit, the environment layers and land cover.
        Uses no TravelTime hits. To count shops or categories across several
        catchments, use `count` here rather than a `pois` call per area.

        Several areas give one table with a row per area, each naming the
        `isochrone` origin it came from; fewer `layers` take more areas a call.
        Each area's figures are stored on a new `area_…` of the same cells, for
        `make_map` and `export`. A layer past its cell limit, or one the Data API
        can't give, is named with its reason and the rest come back; to read it,
        cut the area with `combine`.
        """
        refs = area_refs(app.store, area_ids)
        if not refs:
            raise InputError("Pass at least one area in `area_ids`.")
        if twice := sorted({r for r in refs if refs.count(r) > 1}):
            tables = [f"`{i}`" for i in area_ids if i.startswith("table_")]
            raise InputError(
                f"area_ids lists {', '.join(f'`{i}`' for i in twice)} more than once"
                + (f", counting the areas in {', '.join(tables)}" if tables else "")
                + ": name each area once."
            )
        chosen = [layer for layer in LAYERS if layers is None or layer in layers]
        if not chosen:
            raise InputError(f"layers must name at least one of {', '.join(LAYERS)}.")
        items = list(dict.fromkeys(count or ()))
        if count is not None and (
            not 1 <= len(count) <= MAX_COUNT
            or any(
                not (brand_item(i)[0] and brand_item(i)[1] != "") if i.startswith(BRAND) else not i.strip()
                for i in count
            )
        ):
            raise InputError(
                f"count takes 1..{MAX_COUNT} items, none blank: category ids, or `{BRAND}<name>` for a "
                f"brand, narrowed to categories with `{AT}`, e.g. "
                f"`{BRAND}Tesco{AT}supermarket,convenience_store`."
            )
        most = max_areas(len(chosen) + len(items), app.config.data_api_hpm)
        if len(refs) > most:
            raise InputError(
                f"area_ids: {len(refs)} areas reading {plural(len(chosen), 'layer')}"
                + (f" and counting {plural(len(items), 'item')}" if items else "")
                + f" is past the {most:,} one call takes (about {BACKEND_MINUTES} minutes' worth of the "
                "Data API's allowance). Fewer `layers`"
                + (" or `count` items" if items else "")
                + ", or split the areas across calls."
            )
        data_api = app.data_api()
        areas = [app.store.require_area(r) for r in refs]
        countries = [
            await area_country(data_api, app.countries, a, ref=r, given=country)
            for a, r in zip(areas, refs, strict=True)
        ]
        await check_count(data_api, items, countries)
        readings = list(
            await asyncio.gather(
                *(
                    read_area(data_api, list(a.cells), country=c, layers=chosen, count=items)
                    for a, c in zip(areas, countries, strict=True)
                )
            )
        )
        notes = _brand_notes(readings, countries)
        missing: list[Missing] = []
        summaries: list[AreaSummary] = []
        stored: list[Area] = []
        for ref, area, code, reading in zip(refs, areas, countries, readings, strict=True):
            update: dict[str, object] = {"country": code, "stats": reading.stats}
            if reading.census is not None:
                per_cell = reading.cell_population is not None
                update |= {
                    "census": reading.census,
                    "cell_population": reading.cell_population,
                    "cell_population_measure": reading.census.measure if per_cell else None,
                    "cell_population_basis": reading.census.basis if per_cell else None,
                }
            figures = area.model_copy(update=update)
            stats_id = app.store.put(figures, f"Area stats — {len(area.cells):,} cells of `{ref}` ({code})")
            summary = _summary(ref, stats_id, figures, reading)
            added, has_environment = await _catalog_notes(data_api, code, figures, reading.stats.environment)
            notes += added
            if not has_environment:
                # A country with no layers at all is the whole answer; "unsurveyed"
                # would suggest the next area over might have been surveyed.
                summary = summary.model_copy(update={"environment": None})
            summaries.append(summary)
            stored.append(figures)
            gaps = _missing(figures, reading)
            missing += (
                gaps if len(refs) == 1 else [m.model_copy(update={"what": f"{ref}: {m.what}"}) for m in gaps]
            )
        if any(r.stats.environment and r.stats.environment.assessed for r in readings):
            notes.append("environment means: population-weighted; an unassessed cell is not a clean one")
            exposed = [r.stats.environment.people_road_55db for r in readings if r.stats.environment]
            if any(n is not None for n in exposed):
                notes.append(
                    "people counts: on the population figure's measure (census residents else "
                    "modelled), a cell counting whole and one without a figure adding none"
                )
        if any(r.cover and r.cover.spaces for r in readings):
            notes.append(
                f"green space: the km² is an estimate, {OPEN_SPACE_ESTIMATE}; a listed space's area is "
                "its whole area, not to be added up"
            )
        files = [f for s in summaries if (f := await export_if_large(app, s.stats_id))]

        if len(refs) == 1:
            [summary], [figures], [reading] = summaries, stored, readings
            cover = reading.cover
            land_cover_id = None
            if cover and cover.spaces:
                land_cover_id = app.store.put(
                    Cells(
                        value_label="share",
                        country=countries[0],
                        groups=(Group(id="open-space", name="public open space", cells=dict(cover.shares)),),
                    ),
                    f"Land cover — `{refs[0]}` ({countries[0]})",
                )
                if len(cover.spaces) > _LISTED_SPACES:
                    notes.append(
                        f"spaces: the {_LISTED_SPACES} largest of {len(cover.spaces):,}"
                        f"{' or more' if cover.floor else ''} are listed"
                    )
            if figures.cell_population is not None:
                notes.append(
                    f"per-cell population kept on `{summary.stats_id}` — `export` with a `format` writes "
                    "it as `h3, seconds, population` plus each cell's census shares and environment "
                    "readings where read; a cell without a figure exports blank, not 0"
                )
            return Reply(
                AreaDataOutput(
                    summary=summary,
                    ids=AreaDataIds(
                        stats_ids=[summary.stats_id],
                        land_cover_id=land_cover_id,
                        files=[f.path for f in files] or None,
                    ),
                    basis=Basis(population_basis=summary.population_basis, notes=list(dict.fromkeys(notes))),
                    missing=missing,
                ),
                head=[
                    f"Area stats — {_who(summary)}`{summary.area_id}` ({summary.country}): "
                    f"{summary.cells:,} cells."
                ],
                rows=[
                    *figures.lines(),
                    *(
                        f"- {s.name or '(unnamed)'}"
                        + (f": {s.kind}" if s.kind else "")
                        + f", {s.area_m2 / 1_000_000:,.2f} km² whole, {s.cells:,} cells reached"
                        for s in (cover.spaces[:5] if cover else [])
                    ),
                ],
                files=files,
            )

        totals, shared, measure = common_basis([r.census for r in readings])
        if measure == "population" and any(r.census and r.census.residents for r in readings):
            notes.append(
                "population is the modelled estimate for every area (not all have a census count); "
                "`area_data` on one area gives its census figure"
            )
        summaries = [
            s.model_copy(
                update={
                    "population": t,
                    "population_basis": shared if t is not None else None,
                    "environment": _exposed_on(s.environment, r.exposed, measure),
                }
            )
            for s, t, r in zip(summaries, totals, readings, strict=True)
        ]
        if any(a.cell_population is not None for a in stored):
            notes.append(
                "each area's per-cell population is kept on its `stats_id` for the cells "
                "`cells_with_population_rows` counts — `export` with a `format` writes it, blank (not "
                "0) where a cell has none"
            )
        indices = {e.deprivation_index for s in summaries if (e := s.environment) and e.deprivation_index}
        if len(indices) > 1:
            notes.append(
                f"deprivation deciles are on different indices ({', '.join(sorted(indices))}) — not "
                "comparable across areas"
            )
        inline = len(refs) <= INLINE_AREAS or fits_inline(summaries)
        table_id = None
        table = None
        if not inline:
            rows = [_row(s) for s in summaries]
            header = tuple(dict.fromkeys(k for r in rows for k in r))
            table_id = app.store.put(
                Table(header=header, rows=tuple(tuple(r.get(k) for k in header) for r in rows)),
                f"{len(refs)} areas side by side",
            )
            table = await export_if_large(app, table_id, inline=False)
        return Reply(
            AreaDataOutput(
                summary=AreaDataSummary(areas=len(refs), population_basis=shared),
                data=summaries if inline else None,
                ids=AreaDataIds(
                    table_id=table_id,
                    stats_ids=[s.stats_id for s in summaries],
                    files=[f.path for f in files] or None,
                    file=table.path if table else None,
                ),
                basis=Basis(population_basis=shared, notes=list(dict.fromkeys(notes))),
                missing=missing,
            ),
            head=[
                f"Area stats — {len(refs)} areas side by side"
                + (f", population as {shared}." if shared else ".")
            ],
            rows=[
                f"{_who(s)}`{s.area_id}` ({s.country}): {s.cells:,} cells"
                + (f", {s.population:,} people" if s.population is not None else "")
                + (f". Counted: {r.stats.counts_text()}" if r.stats.counts is not None else "")
                + "."
                for s, r in zip(summaries, readings, strict=True)
            ],
            more=lambda n: (
                f"… {n} more"
                + (
                    " in the file on the last line"
                    if table
                    else "; `export` shows any one, by its stats id on the last line"
                )
            ),
            files=[*files, table] if table else files,
        )
