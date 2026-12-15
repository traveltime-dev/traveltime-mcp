"""`pois`: points of interest near a point, inside a stored area or a box, by
name, or one POI's full record."""

from __future__ import annotations

import uuid
from collections import Counter
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from traveltime_mcp.context import AppContext
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.text import md_cell, plural
from traveltime_mcp.engine.categories import absent_how, absent_why
from traveltime_mcp.engine.countries import area_country, resolve_country
from traveltime_mcp.engine.place_names import UNNAMED
from traveltime_mcp.engine.pois import (
    BRAND_RULE,
    DUPLICATE_M,
    FETCH_LIMIT,
    JUNCTIONS,
    MAX_LIMIT,
    MAX_RADIUS_M,
    QUERY_LIMIT,
    Box,
    Found,
    bare_id,
    find_pois,
    likely_duplicates,
    name_rank,
    name_words,
    parse_bbox,
    place_poi,
)
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import Area, Poi, Pois
from traveltime_mcp.tools.export import export_if_large
from traveltime_mcp.tools.output import (
    WRITES_FILES,
    Missing,
    Reply,
    StrictModel,
    ToolOutput,
    fits_inline,
    structured,
)
from traveltime_mcp.tools.params import Country, OptionalPoints
from traveltime_mcp.tools.points import put_geo, read_points

# Most POIs kept in a stored layer: a county-scale layer, as a workable file.
FEATURE_CAP = 5000
# A name search with more matches than rows lists its distinct names: this
# many in the structured result, the first `_NAMES_SHOWN` in the text.
_NAMES_KEPT = 30
_NAMES_SHOWN = 12
_ROWS_SHOWN = 10


class CategoryCount(StrictModel):
    category: str
    count: int


class BrandCount(StrictModel):
    brand: str
    count: int


class NameCount(StrictModel):
    name: str
    count: int
    categories: dict[str, int] = Field(description="primary categories under the name, commonest first")


class BusyCell(StrictModel):
    cell: str
    place: str
    pois: int


class PoiSummary(StrictModel):
    where: str
    country: str
    query: str | None = Field(default=None, description="the name searched for, when one was")
    brand: str | None = Field(default=None, description="the brand filtered to, when one was")
    possible_duplicates: int | None = Field(
        default=None,
        description=f"brand or name search: POIs within {DUPLICATE_M} m of another of the same "
        "name, usually one site under two entries",
    )
    loose_dropped: int | None = Field(
        default=None,
        description="name search: looser matches left out because other names hold every word searched for",
    )
    names: list[NameCount] | None = Field(
        default=None,
        description=f"name search with more matches than shown: up to {_NAMES_KEPT} of the "
        "commonest distinct names",
    )
    distinct_names: int | None = Field(
        default=None, description="with `names`: how many distinct names there are in all"
    )
    matched: int
    count_complete: bool = Field(
        description="false when more may lie past the page read, so `matched` is a floor; "
        "says nothing about how closely names match"
    )
    name_found: bool | None = Field(
        default=None,
        description="name search: a result's name is the one searched for, ignoring case, "
        'punctuation and a leading "the"; left out when none is and `count_complete` is false, '
        "as the name may lie past the page read (raise `limit`)",
    )
    stored: int = Field(description="POIs in the stored layer")
    stored_truncated: bool = Field(description="the stored layer holds fewer than matched")
    shown: int = Field(description="POIs within `limit`, the rows `data` carries")
    pois_inline: bool = Field(description="false when the rows are only in the stored layer")
    category_mix: list[CategoryCount] = Field(
        description="the eight commonest primary categories over every POI matched"
    )
    brand_mix: list[BrandCount] | None = Field(
        default=None,
        description="without `brand` or `query`: the eight commonest brands, ignoring case",
    )
    busiest_cells: list[BusyCell] | None = Field(
        default=None, description="inside an area: the res-9 cells holding the most POIs"
    )


class PoiRow(StrictModel):
    # Only name-search rows carry the id, whose one use is picking a match for
    # `poi_id`: at 36 characters a row it would push fifty rows past inline.
    id: str | None = None
    name: str | None = None
    brand: str | None = None
    category: str | None = None
    address: str | None = Field(default=None, description="street and city, when the Data API has them")
    lat: float
    lng: float
    distance_m: float | None = None
    minutes: float | None = Field(
        default=None, description="inside a catchment: travel minutes from its origin"
    )


class Address(StrictModel):
    street: str | None = None
    city: str | None = None
    postcode: str | None = None


class PoiDetail(StrictModel):
    id: str
    name: str | None = None
    brand: str | None = None
    category: str | None = None
    categories: list[str] = Field(default_factory=list)
    lat: float
    lng: float
    address: Address | None = None
    verified: bool | None = None
    verified_by: list[str] = Field(default_factory=list, description="the registers that confirm this POI")
    listed_by: list[str] = Field(
        default_factory=list, description="the open datasets listing it: fsq, osm, overture"
    )
    updated_at: str | None = None


class PoiIds(StrictModel):
    pois_id: str
    geo_id: str | None = Field(
        default=None,
        description="name search or `poi_id`: the top match stored as a `{geo_id}` point; "
        "none when no name holds every word of the query",
    )
    file: str | None = Field(
        default=None, description="the stored POIs as CSV, written when too many to return inline"
    )


class PoiOutput(ToolOutput):
    summary: PoiSummary | None = None
    data: list[PoiRow] | PoiDetail | None = Field(
        default=None,
        description="the POIs within `limit`, nearest / best match first, when small enough; "
        "with `poi_id`, that POI's full record",
    )
    ids: PoiIds | None = None


def _row(p: Poi, *, with_id: bool) -> PoiRow:
    return PoiRow(
        id=p.id if with_id else None,
        name=p.name,
        brand=p.brand,
        category=p.category,
        address=p.address,
        lat=p.lat,
        lng=p.lng,
        distance_m=p.distance_m,
        minutes=p.minutes,
    )


def _names(pois: list[Poi]) -> list[NameCount]:
    """The distinct names (compared by their words), commonest first, each
    with its count and primary categories."""
    groups: dict[tuple[str, ...], list[Poi]] = {}
    for p in pois:
        groups.setdefault(tuple(name_words(p.name)), []).append(p)
    counts = [
        NameCount(
            name=same[0].name or UNNAMED,
            count=len(same),
            categories=dict(Counter(p.category or "uncategorised" for p in same).most_common()),
        )
        for same in groups.values()
    ]
    return sorted(counts, key=lambda n: -n.count)


def _split(n: NameCount) -> str:
    """`bus_stop`, or `bus_stop 2, park 1` when one name spans categories."""
    if len(n.categories) == 1:
        return next(iter(n.categories))
    return ", ".join(f"{c} {k:,}" for c, k in n.categories.items())


def _brand_mix(pois: list[Poi]) -> tuple[list[BrandCount], Counter[str]]:
    """The eight commonest brands, spellings that differ only in case counted
    as one (as the brand filter reads them) under the commonest spelling,
    and every brand's count."""
    brands: Counter[str] = Counter()
    label: dict[str, str] = {}
    for name, n in Counter(p.brand for p in pois if p.brand).most_common():
        label.setdefault(name.casefold(), name)
        brands[name.casefold()] += n
    return [BrandCount(brand=label[k], count=n) for k, n in brands.most_common(8)], brands


async def _listing(
    app: AppContext,
    found: Found,
    *,
    where: str,
    country: str,
    limit: int,
    query: str | None,
    brand: str | None,
    area: Area | None,
    located: bool,
) -> Reply:
    pois = found.pois
    notes: list[str] = []
    if area is not None and area.timed:
        notes.append(
            f"`minutes` is the {area.mode or 'travel'} time to each POI's cell from the "
            "catchment's origin (the fastest one, for several)"
        )
    if brand is not None:
        spelled = Counter(p.brand for p in pois if p.brand)
        if any(name.casefold() != brand.casefold() for name in spelled):
            notes.append(
                f"brand {brand!r} also matched longer brand names: "
                + ", ".join(f"{md_cell(name)} ({n:,})" for name, n in spelled.most_common())
            )
    dupes = likely_duplicates(pois) if brand is not None or query is not None else None
    if dupes:
        notes.append(
            f"{dupes:,} POI(s) sit within {DUPLICATE_M} m of another of the same name — "
            "usually one site under two entries; count them once"
        )
    stored = pois[:FEATURE_CAP]
    pois_id = app.store.put(
        Pois(
            features=tuple(stored),
            count=len(pois),
            count_exact=found.exact,
            truncated=len(stored) < len(pois),
            brand=brand,
        ),
        f"{len(pois):,} POIs {where} ({country})",
    )
    shown = pois[:limit]
    missing = []
    if query is not None and located and not found.exact:
        missing.append(
            Missing(
                what=f"matches past the {FETCH_LIMIT:,} most relevant in {country}",
                why="the name search returns at most that many, nationally, before the location narrows them",
                how_to_get_it="use a more specific name, or `brand` / `category` without `query`",
            )
        )
    if found.absent and not pois:
        missing.append(
            Missing(
                what="POIs of the category asked for",
                why=absent_why(found.absent, country),
                how_to_get_it=absent_how(country),
            )
        )
    if brand is not None and not pois:
        missing.append(
            Missing(
                what=f"POIs of the brand {brand!r}",
                why=f"no POI here carries that brand name: {BRAND_RULE}",
                how_to_get_it="try the chain's short name, or search by name with `query` instead of `brand`",
            )
        )
    # A fuzzy best match is no place to start from, so it is not stored.
    fuzzy = query is not None and bool(shown) and name_rank(shown[0].name, query) == 2
    geo_id = None
    if query is not None and shown and not fuzzy:
        geo_id = put_geo(
            app.store, Point(lat=shown[0].lat, lng=shown[0].lng, name=shown[0].name), country=country
        )
    top = Counter(p.category or "uncategorised" for p in pois).most_common(8)
    # A brand filter makes every POI that brand, and a name search's brands
    # follow the words searched for: either mix says nothing.
    top_brands, brands = _brand_mix(pois) if brand is None and query is None else ([], Counter())
    cells = None
    if area is not None:
        densest = Counter(p.h3 for p in pois if p.h3).most_common(10)
        names = await app.cell_names([cell for cell, _ in densest])
        cells = [BusyCell(cell=cell, place=names[cell], pois=n) for cell, n in densest]
    rows = [_row(p, with_id=query is not None) for p in shown]
    inline = fits_inline(rows)
    # Inline rows that are the whole stored layer need no file; else the layer's CSV is measured.
    file = await export_if_large(app, pois_id, inline=True if inline and len(shown) == len(stored) else None)
    every_name = _names(pois) if query is not None and len(shown) < len(pois) else []
    # Sorted by name_rank, so the first POI is exact if any is. A miss on a cut
    # page proves nothing: the exact name may lie past it.
    named = query is not None and bool(pois) and name_rank(pois[0].name, query) == 0
    output = PoiOutput(
        summary=PoiSummary(
            where=where,
            country=country,
            query=query,
            brand=brand,
            possible_duplicates=dupes,
            loose_dropped=found.loose or None,
            names=every_name[:_NAMES_KEPT] or None,
            distinct_names=len(every_name) or None,
            matched=len(pois),
            count_complete=found.exact,
            name_found=named if query is not None and (named or found.exact) else None,
            stored=len(stored),
            stored_truncated=len(stored) < len(pois),
            shown=len(shown),
            pois_inline=inline,
            category_mix=[CategoryCount(category=c, count=n) for c, n in top],
            brand_mix=top_brands or None,
            busiest_cells=cells or None,
        ),
        data=rows if inline else None,
        ids=PoiIds(pois_id=pois_id, geo_id=geo_id, file=file.path if file else None),
        missing=missing,
    )
    matched = (
        f"{len(pois):,} POIs matched"
        if found.exact
        else (f"at least {len(pois):,} POIs matched (more may lie past the page read)")
    )
    if query is not None:
        matched = matched.replace("POIs matched", f"POIs matched {query!r}")
    head = [f"# POIs — {where} ({country}): {matched}"]
    if geo_id:
        best = shown[0]
        head.append(
            f"- best match: {md_cell(best.name or '') or UNNAMED} ({best.lat:.5f}, "
            f"{best.lng:.5f}), stored as `{geo_id}` for `isochrone` or `route`"
            + (" — the name searched for" if named else "")
        )
    if found.loose:
        head.append(
            f"- all {len(pois):,} hold every word of {query!r}; "
            f"{plural(found.loose, 'looser match', 'looser matches')} left out"
        )
    elif fuzzy:
        head.append(
            f"- no name holds every word of {query!r} (only names are searched; check the "
            "spelling): the closest fuzzy matches, none stored as a geo_id"
        )
    if every_name:
        listed = every_name[:_NAMES_SHOWN]
        kept = min(len(every_name), _NAMES_KEPT)
        head.append(
            f"- {len(every_name):,} distinct names"
            + (f" (the commonest {kept} in `summary.names`)" if kept < len(every_name) else "")
            + ": "
            + " · ".join(f"{md_cell(n.name)} {n.count:,} ({_split(n)})" for n in listed)
            + (f" · {kept - len(listed):,} more in `summary.names`" if kept > len(listed) else "")
        )
    if len(shown) < len(pois):
        head.append(f"- showing {len(shown):,} of them")
    if top:
        head.append(
            "Category mix (by primary category): " + " · ".join(f"{md_cell(c)} {n:,}" for c, n in top)
        )
    if top_brands:
        unbranded = len(pois) - brands.total()
        rest = brands.total() - sum(b.count for b in top_brands)
        others = len(brands) - len(top_brands)
        head.append(
            "Brand mix: "
            + " · ".join(f"{md_cell(b.brand)} {b.count:,}" for b in top_brands)
            + (f" · {plural(rest, 'POI')} across {plural(others, 'other brand')}" if others else "")
            + (f" · {unbranded:,} with no brand" if unbranded else "")
        )
    if cells:
        head.append(
            "Busiest cells: " + " · ".join(f"`{c.cell}` {md_cell(c.place)} ({c.pois:,})" for c in cells[:3])
        )
    if file:
        head.append(
            f"The {len(stored):,} stored POIs are written to `{file.path}` (CSV)"
            + ("." if inline else "; too many to return inline.")
        )
    elif not inline:
        head.append("Too many POIs to return inline; they are in the stored layer (`export` writes them).")
    listed_pois = shown[:_ROWS_SHOWN]
    # Rows with no distance say where they are, or a chain's branches read as
    # one line repeated: the POI's own address, else its cell's place name.
    places: dict[str, str] = {}
    if any(not p.address and p.distance_m is None for p in listed_pois):
        places = await app.cell_names(sorted({p.h3 for p in listed_pois if p.h3}))
    lines = []
    for p in listed_pois:
        detail = f" · {p.distance_m:.0f} m" if p.distance_m is not None else ""
        if p.minutes is not None:
            detail += f" · {p.minutes:g} min"
        place = p.address or places.get(p.h3 or "")
        if place and place != UNNAMED:
            detail += f" · {md_cell(place)}"
        if query is not None and p.id:
            detail += f" · `{md_cell(p.id)}`"
        lines.append(f"- {md_cell(p.name or '') or UNNAMED} — {md_cell(p.category or '?')}{detail}")
    if lines:
        head.append("Best matches:" if query is not None else "Nearest / first few:")
    reply = Reply(
        output,
        head,
        rows=lines,
        then="Pass it to `export` or `make_map`, or use `{pois_id}` in any tool's point list.",
        files=[file] if file else [],
    )
    reply.basis.notes.extend(notes)
    return reply


async def _detail(app: AppContext, poi_id: str, *, country: str) -> Reply:
    record = await app.data_api().place(poi_id, country=country)
    if record.get("lat") is None or record.get("lng") is None:
        raise InputError("The Data API returned this POI without coordinates, so there is nothing to place.")
    poi = place_poi(record)
    raw_address = record.get("address") or {}
    address = Address(**{k: raw_address.get(k) for k in ("street", "city", "postcode")})
    detail = PoiDetail(
        id=bare_id(record["id"]),
        name=poi.name,
        brand=poi.brand,
        category=poi.category,
        categories=list(poi.categories),
        lat=poi.lat,
        lng=poi.lng,
        address=address if address.model_dump(exclude_none=True) else None,
        verified=poi.verified,
        verified_by=record.get("verified_by") or [],
        listed_by=record.get("listed_by") or [],
        updated_at=record.get("updated_at"),
    )
    label = md_cell(detail.name or "") or UNNAMED
    pois_id = app.store.put(Pois(features=(poi,), count=1), f"POI {label} ({country})")
    geo_id = put_geo(app.store, Point(lat=detail.lat, lng=detail.lng, name=detail.name), country=country)
    output = PoiOutput(
        summary=PoiSummary(
            where=f"POI {detail.id}",
            country=country,
            matched=1,
            count_complete=True,
            stored=1,
            stored_truncated=False,
            shown=1,
            pois_inline=True,
            category_mix=[CategoryCount(category=detail.category, count=1)] if detail.category else [],
        ),
        data=detail,
        ids=PoiIds(pois_id=pois_id, geo_id=geo_id),
    )
    where = ", ".join(v for v in (address.street, address.city, address.postcode) if v)
    lines = [
        f"# {label} — {md_cell(detail.category or 'uncategorised')} ({country})",
        f"- at ({detail.lat:.5f}, {detail.lng:.5f})" + (f" · {md_cell(where)}" if where else ""),
    ]
    if detail.brand:
        lines.append(f"- brand: {md_cell(detail.brand)}")
    if detail.categories:
        lines.append(f"- categories: {md_cell(', '.join(detail.categories))}")
    if detail.verified_by:
        lines.append(f"- verified by {md_cell(', '.join(detail.verified_by))}")
    elif detail.verified is False:
        lines.append("- not verified by a register")
    if detail.listed_by:
        lines.append(f"- listed by {md_cell(', '.join(detail.listed_by))}")
    if detail.updated_at:
        lines.append(f"- refreshed {detail.updated_at[:10]}")
    return Reply(output, lines, then="Start an `isochrone` or a `route` from the `{geo_id}`.")


def _poi_id(poi_id: str, country: str | None) -> tuple[str, str]:
    """The UUID and country of a bare UUID or a `pl_<cc>_<uuid>` id; the id's
    own country wins, since the place is where its id says."""
    text = poi_id.strip().lower()
    named = None
    if text.startswith("pl_"):
        _, named, text = [*text.split("_", 2), "", ""][:3]
    try:
        parsed = str(uuid.UUID(text))
    except ValueError:
        parsed = ""
    if not parsed or (named is not None and not (len(named) == 2 and named.isalpha())):
        raise InputError(
            f"{poi_id!r} is not a POI id; ids are UUIDs, as in the `id` of a name search's "
            "rows, or `pl_gb_<uuid>`."
        )
    country = named or country
    if not country:
        raise InputError(
            "A POI id does not say which country it is in; pass `country` (the ISO-2 code "
            "the search that returned it ran in)."
        )
    return parsed, country.upper()


def register(mcp: MCPServer, app: AppContext) -> None:
    @mcp.tool(annotations=WRITES_FILES)
    @structured(PoiOutput)
    async def pois(
        near: Annotated[
            OptionalPoints, Field(description="Near one point, in any form the server instructions list.")
        ] = None,
        radius_m: Annotated[
            float | None,
            Field(
                description=f"Around `near`, in metres, at most {MAX_RADIUS_M:,} outside a name "
                "search. Unset, the `limit` nearest within that."
            ),
        ] = None,
        area_id: Annotated[
            str | None,
            Field(
                description="Inside a stored area. Inside a catchment each POI carries `minutes`, its "
                "cell's travel time from the origin, nearest first (a name search: best name first)."
            ),
        ] = None,
        bbox: Annotated[
            str | None, Field(description="Inside a box: `south,west,north,east` (lat first).")
        ] = None,
        query: Annotated[
            str | None,
            Field(
                description='By name ("Westfield London", "Pret"); partial words and accents match. '
                "If some names hold every word, only those come back, best first; else the closest "
                "fuzzy matches. Alone it searches one country (pass `country`); with a location, "
                "only the matches there."
            ),
        ] = None,
        poi_id: Annotated[
            str | None,
            Field(
                description="An id from a name search's rows: that POI's full record (address, all "
                "categories, brand, the datasets listing it, who verified it). A bare UUID needs "
                "`country`."
            ),
        ] = None,
        category: Annotated[
            str | None,
            Field(
                description="A category id from `taxonomy://categories` (group, category or detail "
                "level), matching a POI under any category it lists; `category_mix` counts each by its "
                "main one. Write `detail:cafe` when the id also exists at a broader level and you want "
                f"the narrowest. `{JUNCTIONS}`: motorway entries and exits instead of places, each "
                "named by its motorway and, when the data names one, the local road it joins."
            ),
        ] = None,
        brand: Annotated[
            str | None,
            Field(
                description=f'A chain as people say it: {BRAND_RULE}. "Tesco" also finds Tesco '
                "Bank: pair a brand with a `category` to keep the shops."
            ),
        ] = None,
        verified: Annotated[
            bool,
            Field(
                description="true: only POIs a government register (food hygiene, CQC, NHS…) or "
                "TravelTime's transport data confirms."
            ),
        ] = False,
        limit: Annotated[
            int | None,
            Field(
                description=f"POIs returned: default 200, {QUERY_LIMIT} for a name search alone, at "
                f"most {MAX_LIMIT:,}."
            ),
        ] = None,
        country: Annotated[
            Country,
            Field(description="Needed for `poi_id` or a name search alone; else taken from the location."),
        ] = None,
    ) -> Reply:
        """Points of interest by category, brand or name, from TravelTime's
        data layer: "every Costa in this catchment", "supermarkets near
        Westfield London", "where is Westfield London", "the nearest
        motorway junction to this site". Give one location (`near` a point,
        inside a stored `area_id`, or in a `bbox`), a name `query` alone or
        narrowed by a location, or a `poi_id` for one POI's full record.
        Prefer this to `geocode` for a named venue, shopping centre or chain
        branch: when a name holds every word of the query, the best match is
        stored as a `{geo_id}` point.

        Every search is stored as a `pois_…` result, the POIs with their
        coordinates and res-9 cells, which any point list takes as
        `{pois_id}`. A brand or name search flags same-name POIs within 100 m
        as `possible_duplicates`.
        """
        brand = (brand or "").strip() or None
        if query is not None:
            query = query.strip()
            if not 1 <= len(query) <= 200:
                raise InputError("`query` is a name to search for, 1 to 200 characters.")
        given = [near is not None, area_id is not None, bbox is not None]
        if sum(given) > 1:
            raise InputError("Pick one location source: `near`, `area_id` or `bbox`.")
        located = any(given)
        if poi_id is not None:
            if located or query is not None:
                raise InputError(
                    "`poi_id` looks up one POI on its own; drop the location and `query`, or "
                    "drop `poi_id` to search."
                )
            uid, id_country = _poi_id(poi_id, country)
            return await _detail(app, uid, country=id_country)
        if category == JUNCTIONS and (query is not None or brand or verified):
            raise InputError(f"`{JUNCTIONS}` takes a location alone: drop `query`, `brand` and `verified`.")
        box: Box | None = parse_bbox(bbox) if bbox is not None else None
        if not located and query is None:
            raise InputError("Provide a location: `near`, `area_id` or `bbox` — or a `query` name.")
        if not located and not country:
            raise InputError(
                "A name search on its own covers one country; pass `country` (ISO-2, e.g. GB), "
                "or give a location (`near`, `area_id` or `bbox`) to search around."
            )
        if limit is None:
            limit = QUERY_LIMIT if query is not None and not located else 200
        limit = max(1, min(limit, MAX_LIMIT))

        data_api = app.data_api()
        area: Area | None = None
        at: tuple[float, float] | None = None
        where = ""
        if area_id is not None:
            area = app.store.require_area(area_id)
            country = await area_country(data_api, app.countries, area, ref=area_id, given=country)
            where = f"inside `{area_id}`"
        else:
            if near is not None:
                point = (await read_points(app, near, param="near", maximum=1)).points[0]
                at = point.lat, point.lng
                where = f"near ({point.lat:.5f}, {point.lng:.5f})"
            elif box is not None:
                # A box has no single point; its centre places it as well as any.
                at = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                where = f"in bbox {bbox}"
            country = await resolve_country(data_api, app.countries, given=country, at=at)
        assert country is not None
        found = await find_pois(
            data_api,
            country=country,
            near=at if near is not None else None,
            radius_m=radius_m,
            area=area,
            bbox=box,
            query=query,
            category=category,
            brand=brand,
            verified=verified,
            limit=limit,
        )
        if found.radius_m and near is not None:
            where += f", within {found.radius_m:.0f} m"
            if found.radius_capped:
                where += " (the Data API's maximum)"
        if query is not None:
            where = f"by name {where}".rstrip()
        return await _listing(
            app,
            found,
            where=where,
            country=country,
            limit=limit,
            query=query,
            brand=brand,
            area=area,
            located=located,
        )
