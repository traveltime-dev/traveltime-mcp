"""What is in an area: population and demographics, POIs, transit, the
environment layers, land cover, and counts of named categories and brands.

A layer the Data API can't give, or the area is too big for, is named in
`unavailable` with its reason and the rest still come back; a layer a country
does not carry comes back with None figures, which is not an error.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from math import log
from typing import Any, Literal, TypeVar, get_args

import h3

from traveltime_mcp.clients.data_api import (
    ENVIRONMENT_MAX_CELLS,
    MAX_FETCH_CELLS,
    PAGE_ROWS,
    PLACES_MAX_CELLS,
    Census,
    DataApiClient,
    DataApiError,
    Measure,
    TooManyCells,
    cell_people,
    population_basis,
)
from traveltime_mcp.engine.categories import catalogue
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import (
    ENVIRONMENT_LAYERS,
    AreaStats,
    Environment,
    LandCover,
    Transit,
)

Layer = Literal["population", "pois", "transit", "environment", "land_cover"]
LAYERS: tuple[Layer, ...] = get_args(Layer)
# The layers indexed at resolution 9 alone, worded once for the tools that say
# so of a coarser area.
RES_NINE_LAYERS = "`area_data`'s environment, land cover and transit coverage"
# The way round a layer left out for the area's size.
SMALLER_AREA = "use a smaller area from `divisions`, or cut it down with `combine`"
BRAND = "brand:"
# Narrows a brand item to categories: `brand:Tesco@supermarket,convenience_store`.
AT = "@"

T = TypeVar("T")


def brand_item(item: str) -> tuple[str, str | None]:
    """A `brand:` count item's brand and its category filter: the ids after
    `@`, or None without `@` ("" for an `@` with no id)."""
    brand, at, category = item.removeprefix(BRAND).partition(AT)
    ids = ",".join(t.strip() for t in category.split(",") if t.strip())
    return brand.strip(), ids if at else None


def shannon_diversity(counts: dict[str, int]) -> float:
    """Evenness of a category mix, 0–1: balance rather than richness, so two
    POIs in two categories score 1. Under two categories there is no spread."""
    positive = [c for c in counts.values() if c > 0]
    if len(positive) < 2:
        return 0.0
    total = sum(positive)
    h = -sum((c / total) * log(c / total) for c in positive)
    return round(h / log(len(positive)), 4)


@dataclass(frozen=True)
class Space:
    """One public open space, however many of the area's cells it reaches."""

    name: str | None
    kind: str
    # The whole space, not the part inside the area.
    area_m2: int
    cells: int


@dataclass(frozen=True)
class Cover:
    land_cover: LandCover
    # Largest first; `floor` when a full page came back, so there may be more.
    spaces: list[Space]
    floor: bool
    # Each cell's open-space share, 0–1, for a map layer.
    shares: dict[str, float]


@dataclass(frozen=True)
class Counted:
    counts: dict[str, int]
    # The items whose count is a minimum: a brand past one page of its list.
    floor: list[str]
    # Each brand item's brand names as counted.
    brands: dict[str, list[str]]
    # Brand items the area is too big to list.
    too_big: dict[str, str]


@dataclass(frozen=True)
class Reading:
    """One area's figures: its people, the per-cell people on the same
    measure, the rest as stored, and what only the reply shows."""

    census: Census | None
    cell_population: dict[str, int] | None
    stats: AreaStats
    cover: Cover | None
    brands: dict[str, list[str]]
    # The environment's people counts (at 55 dB, in flood zone 3) on each
    # measure the cells carry; `stats` holds the area's own.
    exposed: dict[Measure, tuple[int, int]]


async def check_count(data_api: DataApiClient, count: Sequence[str], countries: Sequence[str]) -> None:
    """Refuse a `count` item a country's taxonomy lacks, before any area is read."""
    categories = ",".join(
        c for item in count if (c := brand_item(item)[1] if item.startswith(BRAND) else item)
    )
    if not categories:
        return
    for country in dict.fromkeys(countries):
        if (unknown := (await catalogue(data_api).check(categories, country)).unknown) is not None:
            raise InputError(unknown)


async def _population(
    data_api: DataApiClient, cells: list[str], country: str
) -> tuple[Census, dict[str, Census]]:
    return (
        await data_api.population_aggregate(cells, country=country),
        await data_api.population_cells(cells, country=country),
    )


async def _pois(data_api: DataApiClient, cells: list[str], country: str) -> dict[str, Any]:
    if not await data_api.has_poi_data(country):
        raise DataApiError(f"{country} has no POI layer in the Data API, only public-transport stops")
    [row] = await data_api.place_counts(cells, group_by="all", include="categories")
    return row


async def _transit(data_api: DataApiClient, cells: list[str], country: str) -> Transit:
    if not await data_api.has_transit_data(country):
        raise DataApiError(
            f"public-transport data isn't available for {country} yet, so there are no figures "
            "for transit here; that isn't a zero"
        )
    return Transit(**await data_api.transit_totals(cells))


async def _land_cover(data_api: DataApiClient, cells: list[str]) -> Cover:
    payload = await data_api.land_cover(cells)
    rows = payload.get("cells") or []
    green = [r for r in rows if r.get("green_m2") is not None]
    green_area = sum(h3.cell_area(r["cell"], "m^2") for r in green)
    spaces = payload.get("spaces") or []
    return Cover(
        LandCover(
            open_space_m2=sum(r["open_space_m2"] for r in rows),
            green_share=round(sum(r["green_m2"] for r in green) / green_area, 3) if green_area else None,
        ),
        [Space(s.get("name"), s.get("class") or "", s["area_m2"], s["cells_in_search"]) for s in spaces],
        len(spaces) == PAGE_ROWS,
        {
            r["cell"]: round(r["open_space_m2"] / h3.cell_area(r["cell"], "m^2"), 3)
            for r in rows
            if r["open_space_m2"]
        },
    )


async def _counts(data_api: DataApiClient, cells: list[str], country: str, items: Sequence[str]) -> Counted:
    if not await data_api.has_poi_data(country):
        raise DataApiError(f"{country} has no POI layer in the Data API, only public-transport stops")
    counts: dict[str, int] = {}
    floor: list[str] = []
    brands: dict[str, list[str]] = {}
    too_big: dict[str, str] = {}
    for item in items:
        if not item.startswith(BRAND):
            [row] = await data_api.place_counts(cells, group_by="all", category=item)
            counts[item] = int(row.get("count") or 0)
            continue
        brand, category = brand_item(item)
        # The per-cell counts take no brand, so the brand's places are listed.
        try:
            found = await data_api.places_in_cells(cells, category=category, brand=brand)
        except TooManyCells as exc:
            too_big[f"count {item}"] = (
                f"{exc.span:,} of the finest cells is past the {PLACES_MAX_CELLS:,} a brand count "
                f"is read over — {SMALLER_AREA}"
            )
            continue
        features = found.get("features") or []
        brands[item] = sorted({b for f in features if (b := (f.get("properties") or {}).get("brand"))})
        counts[item] = len(features)
        if found.get("truncated"):
            floor.append(item)
    return Counted(counts, floor, brands, too_big)


def _environment(total: dict[str, Any], exposed: tuple[int, int] | None) -> Environment:
    def block(name: str) -> dict[str, Any]:
        found: dict[str, Any] = total.get(name) or {}
        return found

    def rounded(value: Any) -> Any:
        return round(value, 2) if isinstance(value, float) else value

    nations = block("deprivation").get("by_nation") or {}
    index = block("sources").get("deprivation")
    indices = index if isinstance(index, list) else [index] if index else []
    decile = None
    if len(nations) == 1:
        # The population-weighted mean decile; the national indices never mix.
        shares = next(iter(nations.values())).get("population_share_by_decile") or {}
        weight = sum(shares.values())
        decile = sum(int(d) * s for d, s in shares.items()) / weight if weight else None
    return Environment(
        assessed=[layer for layer in ENVIRONMENT_LAYERS if total.get(layer)],
        road_noise_db=rounded(block("noise").get("road_lden_db")),
        people_road_55db=exposed[0] if exposed else None,
        no2_ugm3=rounded(block("air_quality").get("no2_ugm3")),
        pm25_ugm3=rounded(block("air_quality").get("pm25_ugm3")),
        flood_zone=block("flood").get("zone"),
        people_flood_zone3=exposed[1] if exposed else None,
        deprivation_decile=rounded(decile),
        deprivation_index=", ".join(indices) or None if len(nations) == 1 else None,
        deprivation_mixed=indices if len(nations) > 1 else None,
        gigabit_share=rounded(block("broadband").get("gigabit_share")),
        crime_per_1000=rounded(block("crime").get("per_1000")),
    )


async def _exposed(
    data_api: DataApiClient,
    cells: list[str],
    country: str,
    census: Census | None,
    per_cell: dict[str, Census] | None,
) -> dict[Measure, tuple[int, int]]:
    """People in the cells whose road noise reaches 55 dB Lden, and in flood
    zone 3 cells, on each measure the area carries, its own first: census
    residents where it has them, then the modelled estimate. Empty when no
    cell has a figure on the area's own measure."""
    if per_cell is None:
        per_cell = await data_api.population_cells(cells, country=country)
    readings = await data_api.environment_cells(cells)
    loud = [r["cell"] for r in readings if ((r.get("noise") or {}).get("road_lden_db") or 0) >= 55]
    zone3 = [r["cell"] for r in readings if (r.get("flood") or {}).get("zone") == 3]
    census_measure = (
        census.residents is not None if census else any(c.residents is not None for c in per_cell.values())
    )
    measures: tuple[Measure, ...] = ("residents", "population") if census_measure else ("population",)
    exposed: dict[Measure, tuple[int, int]] = {}
    for measure in measures:
        people = cell_people(per_cell, measure)
        if not people:
            break
        # A cell counts whole, so the counts are held to the population beside them.
        whole = getattr(census, measure, None)
        most = sum(people.values()) if whole is None else whole
        exposed[measure] = (
            min(most, sum(people.get(c, 0) for c in loud)),
            min(most, sum(people.get(c, 0) for c in zone3)),
        )
    return exposed


async def read_area(
    data_api: DataApiClient,
    cells: list[str],
    *,
    country: str,
    layers: Sequence[Layer],
    count: Sequence[str] = (),
) -> Reading:
    """Each of `layers` over `cells` in `country`, read side by side, and each
    `count` item: a category id on any category a POI lists, or
    `brand:<name>` (with `@<category>,…`, only in those categories)."""
    unavailable: dict[str, str] = {}

    async def read(name: str, wanted: bool, limit: int, reader: Callable[[], Awaitable[T]]) -> T | None:
        if not wanted:
            return None
        if len(cells) > limit:
            unavailable[name] = (
                f"{len(cells):,} cells is past the {limit:,} this layer is read over — {SMALLER_AREA}"
            )
            return None
        try:
            return await reader()
        except DataApiError as exc:
            unavailable[name] = str(exc)
            return None

    population, pois, transit, total, cover, counted = await asyncio.gather(
        read(
            "population",
            "population" in layers,
            MAX_FETCH_CELLS,
            lambda: _population(data_api, cells, country),
        ),
        read("pois", "pois" in layers, MAX_FETCH_CELLS, lambda: _pois(data_api, cells, country)),
        read("transit", "transit" in layers, MAX_FETCH_CELLS, lambda: _transit(data_api, cells, country)),
        read(
            "environment",
            "environment" in layers,
            ENVIRONMENT_MAX_CELLS,
            lambda: data_api.environment_aggregate(cells),
        ),
        read("land_cover", "land_cover" in layers, MAX_FETCH_CELLS, lambda: _land_cover(data_api, cells)),
        read("count", bool(count), MAX_FETCH_CELLS, lambda: _counts(data_api, cells, country, count)),
    )
    census, per_cell = population or (None, None)
    environment = None
    exposed: dict[Measure, tuple[int, int]] = {}
    if total is not None:
        if total.get("noise") or total.get("flood"):
            try:
                exposed = await _exposed(data_api, cells, country, census, per_cell)
            except DataApiError as exc:
                unavailable["environment people counts"] = str(exc)
        environment = _environment(total, next(iter(exposed.values()), None))
    mix = {
        k: int(v)
        for k, v in sorted(((pois or {}).get("category_counts") or {}).items(), key=lambda kv: -int(kv[1]))
    }
    if counted is not None:
        unavailable |= counted.too_big
    # In layer order, however the reads finished.
    order = [*LAYERS, "count"]
    ranked = sorted(unavailable.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else len(order))
    stats = AreaStats(
        poi_mix=mix,
        poi_total=None if pois is None else int(pois.get("count") or 0),
        diversity=shannon_diversity(mix) if mix else None,
        transit=transit,
        environment=environment,
        land_cover=cover.land_cover if cover else None,
        unavailable=dict(ranked),
        counts=counted.counts if counted else None,
        counts_floor=counted.floor if counted else [],
    )
    cell_population = None
    if census is not None and per_cell is not None:
        cell_population = cell_people(per_cell, census.measure)
    return Reading(census, cell_population, stats, cover, counted.brands if counted else {}, exposed)


def common_basis(
    censuses: Sequence[Census | None],
) -> tuple[list[int | None], str | None, Measure | None]:
    """Each area's people on a measure every one of them carries, that
    measure's caption, and the measure: summed or compared figures have to be
    like for like, so the census count leads only where every area that
    counts anyone has it."""
    measured = [c for c in censuses if c is not None and (c.people or 0) > 0]
    if not measured:
        return [None if c is None else c.people for c in censuses], None, None
    if all(c.residents is not None for c in measured):
        return (
            [None if c is None else c.residents or 0 for c in censuses],
            population_basis("residents", [c.census_source for c in measured if c.census_source]),
            "residents",
        )
    return (
        [None if c is None else c.population or 0 for c in censuses],
        population_basis("population"),
        "population",
    )
