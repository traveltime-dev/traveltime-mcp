"""Everywhere within a travel time of one or many origins: H3 cells cut into
doughnut bands joined to population, or TravelTime's polygons, by time or by
distance."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from traveltime_mcp.clients.data_api import (
    POPULATION_RESOLUTION,
    Census,
    DataApiClient,
    DataApiError,
    cell_people,
    population_max_cells,
)
from traveltime_mcp.clients.traveltime import (
    Combine,
    DetailLevel,
    Mode,
    RejectedOrigin,
    Search,
    TravelTimeClient,
)
from traveltime_mcp.core.geo import Band, partition_bands
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.shapes import to_multipolygon


@dataclass(frozen=True)
class Reach:
    """Each origin's cells and seconds (None for one the API refused to
    search from), and the origins it refused."""

    each: list[dict[str, int] | None]
    rejected: list[RejectedOrigin]

    def union(self) -> dict[str, int]:
        """Every cell any origin reaches, at its fastest origin's time."""
        cells: dict[str, int] = {}
        for found in self.each:
            for h, seconds in (found or {}).items():
                cells[h] = min(seconds, cells.get(h, seconds))
        return cells

    def intersection(self) -> dict[str, int]:
        """The cells every served origin reaches, at the slowest one's time:
        a 0–20 ring is where all of them are within 20 minutes."""
        found = [f for f in self.each if f is not None]
        shared = set(found[0]).intersection(*found[1:]) if found else set()
        return {h: max(f[h] for f in found) for h in sorted(shared)}


async def reach(
    tt: TravelTimeClient,
    origins: list[Point],
    *,
    mode: Mode,
    minutes: int,
    resolution: int,
    search: Search,
) -> Reach:
    """One H3 search per origin at `minutes`."""
    rejected: list[RejectedOrigin] = []
    each = await tt.h3_cells_each(
        origins=[(p.lat, p.lng) for p in origins],
        mode=mode,
        travel_time_s=minutes * 60,
        resolution=resolution,
        search=search,
        rejected=rejected,
    )
    return Reach(each, rejected)


@dataclass(frozen=True)
class Ring:
    band: Band
    census: Census | None = None
    # Each cell's people on `census.people`'s measure, on the res-9 grid only.
    cell_population: dict[str, int] | None = None


@dataclass(frozen=True)
class Rings:
    """A catchment's bands. Joined to population all together or not at all:
    `too_big` is the largest band's cells when past what a join takes, `error`
    why a join failed."""

    rings: list[Ring]
    too_big: int | None = None
    error: DataApiError | None = None


async def rings(
    data_api: DataApiClient,
    cells: dict[str, int],
    bands_minutes: list[int],
    *,
    resolution: int,
    country: str | None,
) -> Rings:
    """`cells` cut into `bands_minutes`, each joined to population in
    `country` (none without one)."""
    bands = partition_bands(cells, bands_minutes)
    bare = [Ring(b) for b in bands]
    if country is None:
        return Rings(bare)
    largest = max(len(b.cells) for b in bands)
    if largest > population_max_cells(resolution):
        return Rings(bare, too_big=largest)
    try:
        totals = [
            await data_api.population_aggregate(list(b.cells), country=country) if b.cells else None
            for b in bands
        ]
    except DataApiError as exc:
        # Some rings with a population and some without would read as empty rings.
        return Rings(bare, error=exc)
    joined: list[Ring] = []
    for band, total in zip(bands, totals, strict=True):
        people = None
        # A coarser cell is read as its res-9 children, up to 49x the
        # requests, so per-cell figures come only on the res-9 grid.
        if total is not None and resolution == POPULATION_RESOLUTION:
            try:
                per_cell = await data_api.population_cells(list(band.cells), country=country)
            except DataApiError:
                pass  # the total stands; the reply names `area_data` for the cells
            else:
                people = cell_people(per_cell, "residents" if total.residents is not None else "population")
        joined.append(Ring(band, total, people))
    return Rings(joined)


@dataclass(frozen=True)
class Drawn:
    """One shape: everything within `limit` (minutes or metres) of origin
    `origin`, or of the origins combined (None)."""

    limit: int
    geometry: dict[str, Any]
    origin: int | None = None


@dataclass(frozen=True)
class Polygons:
    shapes: list[Drawn]
    rejected: list[RejectedOrigin] = field(default_factory=list)


async def polygons(
    tt: TravelTimeClient,
    origins: list[Point],
    *,
    mode: Mode,
    limits: list[int],
    by_time: bool,
    combine: Combine,
    search: Search,
    level_of_detail: DetailLevel | None,
    no_holes: bool,
) -> Polygons:
    """One search per origin per band: each band is its own full shape from
    the origin (0–20, 0–40), which is how nested isochrones are drawn."""
    coords = [(p.lat, p.lng) for p in origins]
    dropped: list[list[RejectedOrigin]] = [[] for _ in limits]
    answers = await asyncio.gather(
        *(
            tt.shapes(
                origins=coords,
                mode=mode,
                travel_time_s=limit * 60 if by_time else None,
                distance_m=None if by_time else limit,
                combine=combine,
                search=search,
                level_of_detail=level_of_detail,
                rejected=refused,
            )
            for limit, refused in zip(limits, dropped, strict=True)
        )
    )
    # An origin off the network is off it for every band, so it is named once.
    rejected = list({(o.lat, o.lng): o for refused in dropped for o in refused}.values())
    return Polygons(
        [
            Drawn(limit, to_multipolygon(shapes, no_holes=no_holes), i if combine == "each" else None)
            for limit, answer in zip(limits, answers, strict=True)
            for i, shapes in enumerate(answer)
            if shapes is not None
        ],
        rejected,
    )
