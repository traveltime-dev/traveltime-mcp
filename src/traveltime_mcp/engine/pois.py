"""POIs near a point, inside an area, in a box or by name, and the name
ranking POI and station searches share."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import h3

from traveltime_mcp.clients.data_api import PAGE_ROWS, POPULATION_RESOLUTION, DataApiClient
from traveltime_mcp.core.text import words
from traveltime_mcp.engine.categories import catalogue
from traveltime_mcp.engine.countries import require_poi_layer
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import Area, Poi

MAX_LIMIT = 2000
# /v1/places and the road-access route refuse a larger radius.
MAX_RADIUS_M = 50_000
# A name search with nothing to narrow it answers a short list: past the first
# few dozen, relevance-ranked matches are rarely the place meant.
QUERY_LIMIT = 10
# Matches fetched when a name search is narrowed to a location here.
FETCH_LIMIT = PAGE_ROWS
# The `category` that reads motorway entries and exits rather than places.
JUNCTIONS = "motorway_junction"
# Two POIs of one name this close are more often one site held by two sources
# than two branches.
DUPLICATE_M = 100
BRAND_RULE = (
    "a brand matches its name and any longer brand name starting with it, ignoring case "
    '("Tesco" also matches Tesco Express and Tesco Extra). Use the brand, not the full '
    'title: "Costa Coffee" finds nothing, "Costa" finds it'
)

# south, west, north, east
Box = tuple[float, float, float, float]


def parse_bbox(bbox: str) -> Box:
    try:
        south, west, north, east = (float(v) for v in bbox.split(","))
    except ValueError:
        raise InputError(
            "`bbox` must be four numbers, `south,west,north,east` (latitude first); got "
            f'{bbox!r}. Pass e.g. `bbox="53.78,-1.57,53.81,-1.52"`.'
        ) from None
    return south, west, north, east


def name_words(name: str | None) -> list[str]:
    """A name's words as searches compare them: accents and apostrophes
    dropped, case folded, other punctuation a separator and a leading "the"
    dropped, so "The King's Cross" and "kings cross" agree."""
    found = words((name or "").replace("'", "").replace("’", ""))
    return found[1:] if len(found) > 1 and found[0] == "the" else found


def name_rank(name: str | None, query: str) -> int:
    """0 when the name is the query, 1 when it holds every word of it (as a
    word or the start of one: "pret" in "Pret a Manger"), 2 for a looser
    match the Data API's fuzzy search also returns."""
    have, wanted = name_words(name), name_words(query)
    if have == wanted:
        return 0
    return 1 if all(any(h.startswith(w) for h in have) for w in wanted) else 2


def bare_id(poi_id: str) -> str:
    """The bare UUID every list gives, for a `pl_<cc>_<uuid>` id too."""
    return poi_id.split("_", 2)[2] if poi_id.startswith("pl_") else poi_id


def _cell(lat: float, lng: float) -> str:
    cell: str = h3.latlng_to_cell(lat, lng, POPULATION_RESOLUTION)
    return cell


def _pois(page: dict[str, Any]) -> list[Poi]:
    """A /v1/places GeoJSON page as POIs; a feature without coordinates is skipped."""
    found = []
    for f in page.get("features") or []:
        coords = (f.get("geometry") or {}).get("coordinates") or []
        if len(coords) < 2:
            continue
        p = f.get("properties") or {}
        lng, lat = float(coords[0]), float(coords[1])
        found.append(
            Poi(
                lat=lat,
                lng=lng,
                id=p.get("id") and bare_id(p["id"]),
                name=p.get("name"),
                brand=p.get("brand"),
                category=p.get("category"),
                categories=tuple(p.get("categories") or ()),
                verified=p.get("verified"),
                h3=_cell(lat, lng),
                distance_m=p.get("distance_m"),
            )
        )
    return found


def place_poi(record: dict[str, Any]) -> Poi:
    """A /v1/places/{id} record as the POI a search would list, with its address."""
    address = record.get("address") or {}
    lat, lng = record["lat"], record["lng"]
    return Poi(
        lat=lat,
        lng=lng,
        id=bare_id(record["id"]),
        name=record.get("name"),
        brand=record.get("brand"),
        category=record.get("category"),
        categories=tuple(record.get("categories") or ()),
        verified=record.get("verified"),
        h3=_cell(lat, lng),
        address=", ".join(v for v in (address.get("street"), address.get("city")) if v) or None,
    )


def junction(r: dict[str, Any]) -> Poi:
    """A road-access row, named by its motorway (or "motorway" when unnumbered
    and unnamed) and the local road it joins when one is named."""
    road = r.get("road") or {}
    motorway = road.get("ref") or road.get("name") or "motorway"
    return Poi(
        lat=r["lat"],
        lng=r["lng"],
        id=r["id"],
        name=f"{motorway} — {r['name']}" if r.get("name") else motorway,
        category=f"motorway_{r['type']}",
        h3=r["cell"],
        distance_m=r.get("distance_m"),
    )


def _in_area(pois: list[Poi], area: Area) -> list[Poi]:
    """The POIs inside the area's cells, placed at its own resolution."""
    res = area.resolution
    if res is None:
        return []
    return [p for p in pois if h3.latlng_to_cell(p.lat, p.lng, res) in area.cells]


def _box_text(box: Box) -> str:
    return ",".join(str(v) for v in box)


def _cells_box(cells: Sequence[str]) -> Box:
    """The box holding every cell whole."""
    corners = [p for c in cells for p in h3.cell_to_boundary(c)]
    lats, lngs = [p[0] for p in corners], [p[1] for p in corners]
    return min(lats), min(lngs), max(lats), max(lngs)


def _timed(pois: list[Poi], area: Area, query: str | None) -> list[Poi]:
    """Each POI with the travel minutes of the catchment cell it falls in,
    nearest first (best name first for a name search)."""
    res = area.resolution
    timed = []
    for p in pois:
        seconds = area.cells.get(h3.latlng_to_cell(p.lat, p.lng, res))
        timed.append(p if seconds is None else p.model_copy(update={"minutes": round(seconds / 60, 1)}))
    return sorted(
        timed,
        key=lambda p: (
            name_rank(p.name, query) if query is not None else 0,
            math.inf if p.minutes is None else p.minutes,
        ),
    )


@dataclass(frozen=True, slots=True)
class Found:
    """What a search found, best first. `exact` is false when more may have
    matched than came back; `absent` are the category filter's ids the
    country holds no POIs under; `loose`, the fuzzy name matches left out
    because other names hold every word of the query."""

    pois: list[Poi]
    exact: bool
    absent: tuple[str, ...] = ()
    radius_m: float | None = None
    radius_capped: bool = False
    loose: int = 0


async def find_pois(
    data_api: DataApiClient,
    *,
    country: str,
    near: tuple[float, float] | None = None,
    radius_m: float | None = None,
    area: Area | None = None,
    bbox: Box | None = None,
    query: str | None = None,
    category: str | None = None,
    brand: str | None = None,
    verified: bool = False,
    limit: int,
) -> Found:
    """POIs around one location (`near`, `area` or `bbox`), or named like
    `query` across `country`, narrowed to the location when one is given.
    Without a radius, near a point is the nearest `limit` within
    `MAX_RADIUS_M`. Inside a catchment each POI carries its travel minutes."""
    if category == JUNCTIONS:
        found = await _junctions(data_api, near=near, radius_m=radius_m, area=area, bbox=bbox, limit=limit)
    else:
        await require_poi_layer(data_api, country)
        absent: tuple[str, ...] = ()
        if category is not None:
            checked = await catalogue(data_api).check(category, country)
            if checked.unknown:
                raise InputError(checked.unknown)
            absent = checked.absent
        filters: dict[str, Any] = {"category": category, "brand": brand, "verified": verified}
        if query is not None:
            found = await _named(
                data_api,
                query,
                country=country,
                near=near,
                radius_m=radius_m,
                area=area,
                bbox=bbox,
                limit=limit,
                filters=filters,
            )
        elif near is not None:
            radius, capped = _radius(radius_m)
            page = await data_api.places(near=near, radius_m=radius, limit=limit, **filters)
            found = Found(_pois(page), exact=not page["truncated"], radius_m=radius, radius_capped=capped)
        elif area is not None:
            page = await data_api.places_in_cells(list(area.cells), **filters)
            found = Found(_pois(page), exact=not page["truncated"])
        else:
            assert bbox is not None
            page = await data_api.places(bbox=_box_text(bbox), limit=limit, **filters)
            found = Found(_pois(page), exact=not page["truncated"])
        found = replace(found, absent=absent)
    if area is not None and area.timed:
        found = replace(found, pois=_timed(found.pois, area, query))
    return found


def _radius(radius_m: float | None) -> tuple[float, bool]:
    """The radius a search near a point reads, and whether it was cut to
    `MAX_RADIUS_M`."""
    if radius_m is None:
        return MAX_RADIUS_M, False
    return min(radius_m, MAX_RADIUS_M), radius_m > MAX_RADIUS_M


async def _junctions(
    data_api: DataApiClient,
    *,
    near: tuple[float, float] | None,
    radius_m: float | None,
    area: Area | None,
    bbox: Box | None,
    limit: int,
) -> Found:
    if near is not None:
        radius, capped = _radius(radius_m)
        page = await data_api.road_access(near=near, radius_m=radius, limit=limit)
        return Found(
            [junction(r) for r in page["results"]],
            exact=not page["truncated"],
            radius_m=radius,
            radius_capped=capped,
        )
    # An area is read as its box, then cut to its cells.
    box = _cells_box(list(area.cells)) if area is not None else bbox
    assert box is not None
    page = await data_api.road_access(bbox=_box_text(box), limit=PAGE_ROWS)
    pois = [junction(r) for r in page["results"]]
    return Found(_in_area(pois, area) if area is not None else pois, exact=not page["truncated"])


async def _named(
    data_api: DataApiClient,
    query: str,
    *,
    country: str,
    near: tuple[float, float] | None,
    radius_m: float | None,
    area: Area | None,
    bbox: Box | None,
    limit: int,
    filters: dict[str, Any],
) -> Found:
    """A name search across the country, narrowed here to the location. When
    some names hold every word of the query, only those are kept."""
    located = near is not None or area is not None or bbox is not None
    page = await data_api.places(
        query=query, country=country, limit=FETCH_LIMIT if located else limit, **filters
    )
    pois = _pois(page)
    if near is not None:
        measured = [
            p.model_copy(
                update={"distance_m": round(h3.great_circle_distance(near, (p.lat, p.lng), unit="m"), 1)}
            )
            for p in pois
        ]
        pois = sorted(
            (p for p in measured if radius_m is None or (p.distance_m or 0) <= radius_m),
            key=lambda p: p.distance_m or 0,
        )
    elif area is not None:
        pois = _in_area(pois, area)
    elif bbox is not None:
        south, west, north, east = bbox
        pois = [p for p in pois if south <= p.lat <= north and west <= p.lng <= east]
    # Exact names, then names holding every word, ahead of the Data API's fuzzy
    # order, which can put "Trafford Van Centre" before "The Trafford Centre".
    pois = sorted(pois, key=lambda p: name_rank(p.name, query))
    close = [p for p in pois if name_rank(p.name, query) < 2]
    # A national search's cut only means weaker matches lie past `limit`.
    return Found(
        close or pois,
        exact=not page["truncated"],
        radius_m=radius_m,
        loose=len(pois) - len(close) if close else 0,
    )


def likely_duplicates(pois: Sequence[Poi]) -> int:
    """How many POIs sit within `DUPLICATE_M` of an earlier one of the same
    name. Each is compared only with same-name POIs in its res-9 cell and the
    ring round it (which holds everything within 100 m), so a 10,000-row
    search stays linear."""
    seen: dict[tuple[tuple[str, ...], str], list[tuple[float, float]]] = {}
    count = 0
    for p in pois:
        key, here = tuple(name_words(p.name)), (p.lat, p.lng)
        cell = _cell(p.lat, p.lng)
        if any(
            h3.great_circle_distance(here, other, unit="m") <= DUPLICATE_M
            for near in h3.grid_disk(cell, 1)
            for other in seen.get((key, near), ())
        ):
            count += 1
        seen.setdefault((key, cell), []).append(here)
    return count
