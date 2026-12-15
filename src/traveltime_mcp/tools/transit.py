"""`transit`: public transport. An area's stations, frequencies and coverage,
the stations nearest a point, stations and lines by name or id, and a
country's divisions ranked by coverage."""

from __future__ import annotations

from collections import Counter
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from traveltime_mcp.clients.data_api import NEAREST_STATION_RADIUS_M, WALK_S, population_basis
from traveltime_mcp.clients.traveltime import line_name
from traveltime_mcp.context import AppContext
from traveltime_mcp.core.geo import validate_lat_lng
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.text import md_cell, plural
from traveltime_mcp.engine import transit
from traveltime_mcp.engine.countries import area_country, resolve_country
from traveltime_mcp.engine.place_names import UNNAMED, busiest_places
from traveltime_mcp.engine.pois import name_rank
from traveltime_mcp.engine.transit import (
    BANDS,
    MAX_FREQUENCY_STATIONS,
    MAX_ROWS,
    PARTS,
    WALK,
    AreaTransport,
    Coverage,
    Frequencies,
    Line,
    Part,
    how_often,
    line_sort_key,
)
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import Area, Cells, Group, Points, Unplaced
from traveltime_mcp.tools.output import (
    PLACES_INLINE,
    PLACES_TEXT,
    QUERY,
    Missing,
    PlaceRow,
    Reply,
    StrictModel,
    ToolOutput,
    fits_inline,
    place_rows,
    structured,
)
from traveltime_mcp.tools.points import put_geo

# Line names listed per station type before the rest are only counted. Bus
# gets fewer: a city centre runs dozens, and the other types are what a site
# is usually judged by.
_MAX_LINE_NAMES = 20
_MAX_BUS_LINE_NAMES = 12
# Characters of line names per type: long names stop a list sooner.
_MAX_LINE_CHARS = 400
# Lines per station in an area's frequency rows; a station lookup lists every
# line calling.
_FREQUENCY_LINES = 3
_FREQUENCY_TEXT_ROWS = 6

_FREQUENCY_NOTE = (
    "frequencies: trips per hour in the timetable bands (am_peak, interpeak, pm_peak, "
    "evening, weekend), averaged over each band; a null band has no service. "
    "`departures_per_hour` sums the AM-peak rate of every line calling, each in its busiest "
    "direction. On a line with branches the rate is that of one branch, so treat it as a "
    "minimum."
)
_UNRUN = "the timetable gives {} no service in any band: occasional or seasonal runs, or no timetable data"
_ONE_FORM = (
    "Pass one of `query`, `station_id`, `line_id`, `lat` with `lng`, or `area_id`, or "
    "`country` with `division_type` to rank its divisions. For example "
    '`transit(area_id="area_1")` or `transit(query="Gare du Nord", country="FR")`.'
)


class AreaSummary(StrictModel):
    area_id: str
    country: str
    cells: int
    stations: int | None = None
    cells_served: int | None = Field(default=None, description="cells with a station in them")
    lines: int | None = Field(default=None, description="distinct lines; null when they could not be read")
    busiest_shown: int | None = None
    station_type: str | None = Field(default=None, description="the one station type counted; null for all")
    coverage_pct: float | None = Field(
        default=None, description="share of the people (census residents where published) within the walk"
    )
    covered_population: int | None = None
    total_population: int | None = None
    covered_cells: int | None = None
    unmeasured_cells: int | None = Field(
        default=None, description="cells with no population figure, counted as nobody"
    )
    national_coverage_pct: float | None = Field(
        default=None, description="the country on the same measure, when the Data API has it"
    )


class RankingSummary(StrictModel):
    country: str
    division_type: str
    station_type: str | None = None
    divisions: int = Field(description="the most populous, then sorted by coverage")


class DivisionRow(StrictModel):
    id: str
    name: str
    coverage_pct: float
    covered_population: int
    population: int


class NearestSummary(StrictModel):
    lat: float
    lng: float
    country: str
    station_types: int = Field(description="station types with a nearest station")
    radius_km: int = Field(description="how far the search looked")


class Operator(StrictModel):
    operator: str | None = None
    names: list[str]


class TypeRow(StrictModel):
    station_type: str
    stations: int
    lines: int | None = None
    named: list[Operator] | None = Field(
        default=None, description="line names by operator; the busiest lines where cut"
    )
    more_lines: int = Field(default=0, description="lines left unnamed after the cut")


class StationRow(StrictModel):
    name: str
    modes: list[str]
    station_id: str
    line_count: int
    h3: str
    lat: float | None = None
    lng: float | None = None


class Rates(StrictModel):
    am_peak: float | None = None
    interpeak: float | None = None
    pm_peak: float | None = None
    evening: float | None = None
    weekend: float | None = None


class LineService(StrictModel):
    line_id: str
    name: str
    mode: str | None = None
    operator: str | None = None
    trips_per_hour: Rates = Field(description="by timetable band; null: no service in it")


class StationService(StrictModel):
    station_id: str
    name: str
    modes: list[str] = Field(default_factory=list, description="every mode serving it")
    lat: float | None = None
    lng: float | None = None
    minutes: float | None = Field(default=None, description="inside a catchment: its cell's travel time")
    departures_per_hour: float | None = Field(
        default=None, description="AM peak, every line calling, each its busiest direction"
    )
    trips_per_week: int | None = None
    lines: list[LineService] = Field(description="most frequent first")
    more_lines: int = 0


class AreaData(StrictModel):
    by_type: list[TypeRow] | None = None
    busiest: list[StationRow] | None = Field(
        default=None, description="non-bus stations first, then by lines calling, up to `limit`"
    )
    frequencies: list[StationService] | None = Field(
        default=None, description="how often the lines run at the busiest stations read"
    )
    uncovered_places: list[PlaceRow] | None = Field(
        default=None,
        description=f"the up-to-{PLACES_INLINE} places with the most people beyond a walk of a "
        "station (of `station_type`, when set), biggest first",
    )


class NearestStation(StrictModel):
    station_type: str
    station: str
    distance_m: int = Field(description="straight-line, not walked")


class StationHit(StrictModel):
    station_id: str
    name: str
    modes: list[str] = Field(default_factory=list, description="every mode serving it")
    lat: float
    lng: float
    line_count: int | None = None
    trips_per_week: int | None = None
    distance_m: int | None = None


class SearchSummary(StrictModel):
    query: str
    country: str
    stations: int
    lines: int
    loose: bool = Field(
        default=False, description="nothing held the whole query; matched on its longest word"
    )


class SearchData(StrictModel):
    stations: list[StationHit]
    lines: list[LineService]


class LineSummary(LineService):
    country: str
    stops: int


class LineStop(StrictModel):
    station_id: str
    name: str
    mode: str | None = None
    sequence: int | None = None
    variant_share: float | None = Field(
        default=None,
        description="share of the line's variants calling here; low: a branch or short-working stop",
    )
    interchange_count: int | None = Field(default=None, description="other lines calling here")


class TransitIds(StrictModel):
    cells_id: str | None = Field(default=None, description="the area's stations, by type")
    coverage_id: str | None = Field(default=None, description="covered and uncovered cells, for make_map")
    geo_id: str | None = Field(default=None, description="the station, as a `{geo_id}` point")
    points_id: str | None = Field(
        default=None, description="a line's stops, or an area's stations as pins for make_map"
    )


class TransitOutput(ToolOutput):
    summary: (
        AreaSummary | NearestSummary | SearchSummary | StationService | LineSummary | RankingSummary | None
    ) = Field(
        default=None,
        description="an area's counts and coverage, a point's nearest stations, a name search's "
        "counts, one station with its lines, one line, or a division ranking",
    )
    data: (
        AreaData
        | list[NearestStation]
        | SearchData
        | list[StationHit]
        | list[LineStop]
        | list[DivisionRow]
        | None
    ) = Field(
        default=None,
        description="with `station_id`: its nearby stations; `line_id`: stops; a ranking: the divisions",
    )
    ids: TransitIds | None = None


def _modes(row: dict[str, Any]) -> list[str]:
    return list(row.get("modes") or [])


def _service(raw: dict[str, Any]) -> LineService:
    operator = " ".join(((raw.get("operator") or {}).get("name") or "").split())
    rates = raw.get("trips_per_hour") or {}
    return LineService(
        line_id=raw["id"],
        name=line_name(raw.get("name") or "", operator=operator) or raw["id"],
        mode=raw.get("mode"),
        operator=operator or None,
        trips_per_hour=Rates(**{b: rates.get(b) for b in BANDS}),
    )


def _rates(x: LineService) -> list[float | None]:
    return list(x.trips_per_hour.model_dump().values())


def _unrun(lines: list[LineService]) -> int:
    return sum(not any(_rates(x)) for x in lines)


def _station_service(
    record: dict[str, Any],
    *,
    cap: int | None,
    minutes: float | None = None,
    label: str | None = None,
) -> StationService:
    # Most frequent first: AM peak, then the best band.
    lines = sorted(
        (_service(x) for x in record.get("lines") or []),
        key=lambda x: (-(x.trips_per_hour.am_peak or 0.0), -max((r for r in _rates(x) if r), default=0.0)),
    )
    kept = lines if cap is None else lines[:cap]
    departures = (record.get("trips_per_hour") or {}).get("am_peak")
    return StationService(
        station_id=record["id"],
        name=label or record.get("name") or UNNAMED,
        modes=_modes(record),
        lat=record.get("lat"),
        lng=record.get("lng"),
        minutes=minutes,
        departures_per_hour=None if departures is None else round(float(departures), 1),
        trips_per_week=record.get("trips_per_week"),
        lines=kept,
        more_lines=len(lines) - len(kept),
    )


def _hit(raw: dict[str, Any]) -> StationHit:
    distance = raw.get("distance_m")
    return StationHit(
        station_id=raw["id"],
        name=raw.get("name") or UNNAMED,
        modes=_modes(raw),
        lat=raw["lat"],
        lng=raw["lng"],
        line_count=raw.get("line_count"),
        trips_per_week=raw.get("trips_per_week"),
        distance_m=None if distance is None else round(distance),
    )


def _band_text(rates: Rates) -> str:
    return ", ".join(
        f"{band.replace('_', ' ')} {how_often(rate)}" for band, rate in rates.model_dump().items() if rate
    )


def _types(row: StationService | StationHit) -> str:
    return ", ".join(row.modes) or "?"


async def _nearest(app: AppContext, *, lat: float, lng: float, country: str) -> Reply:
    where = f"({lat:.5f}, {lng:.5f})"
    found = await transit.nearest_by_mode(app.data_api(), lat=lat, lng=lng, country=country)
    radius_km = NEAREST_STATION_RADIUS_M // 1000
    output = TransitOutput(
        summary=NearestSummary(
            lat=lat, lng=lng, country=country, station_types=len(found), radius_km=radius_km
        ),
        data=[
            NearestStation(station_type=n.mode, station=n.label or UNNAMED, distance_m=round(n.distance_m))
            for n in found
        ],
    )
    if not found:
        return Reply(output, [f"No station of any type within {radius_km} km of {where} ({country})."])
    return Reply(
        output,
        [f"Nearest station by type — {where} ({country}). Distances are straight-line, not walked."],
        rows=[f"- {n.mode}: {md_cell(n.label) or UNNAMED}, {n.distance_m:,.0f} m" for n in found],
        more=lambda n: f"… {n} more types in the structured result",
    )


def _more_lines(n: int, limit: int) -> str:
    return f"- … {n} more lines, the less frequent" + (
        f" (raise `limit`, up to {MAX_ROWS})" if limit < MAX_ROWS else ""
    )


async def _search(app: AppContext, *, query: str, country: str, limit: int) -> Reply:
    found = await transit.search(app.data_api(), query, country=country, limit=limit)
    hits = [_hit(s) for s in found.stations]
    services = [_service(x) for x in found.lines]
    loose = found.loose_word is not None
    rank = name_rank(hits[0].name, query) if hits else None
    # A loose match missing a word of the query is no place to start from.
    fuzzy = loose and rank == 2
    geo_id = None
    if hits and not fuzzy:
        geo_id = put_geo(
            app.store, Point(lat=hits[0].lat, lng=hits[0].lng, name=hits[0].name), country=country
        )
    # A station named as asked, and no line, is the place asked about: its own
    # lines are its service, where lines named after it are often rare short workings.
    at_station = rank == 0 and all(name_rank(x.name, query) for x in services)
    more_lines = 0
    if at_station:
        record = await app.data_api().pt_station(hits[0].station_id)
        st = _station_service(record, cap=limit)
        services, more_lines = st.lines, st.more_lines
    line_count = len(services) + more_lines
    notes = [
        "names match loosely (case, punctuation and small typos are forgiven); ranked here by "
        "whether each name holds the query's words, then the Data API's best match first"
        + ("; the lines are the top station's own, most frequent first" if at_station else ""),
    ]
    if loose:
        notes.append(
            f"nothing held {query!r} as written, so this searched its longest word, "
            f"{found.loose_word!r}: check the names before relying on the top match"
        )
    if services:
        notes.append(_FREQUENCY_NOTE)
    missing = []
    if not hits and not services:
        missing.append(
            Missing(
                what=f"stations or lines named like {query!r}",
                why=f"no name in {country}'s public-transport data contains it",
                how_to_get_it="try a shorter part of the name, or the spelling the operator uses; "
                "`pois(query=…)` also finds stations among POIs",
            )
        )
    output = TransitOutput(
        summary=SearchSummary(
            query=query, country=country, stations=len(hits), lines=line_count, loose=loose
        ),
        data=SearchData(stations=hits, lines=services),
        ids=TransitIds(geo_id=geo_id) if geo_id else None,
        missing=missing,
    )
    head = [
        f"{'Stations' if at_station else 'Stations and lines'} named like {query!r} ({country}): "
        f"{plural(len(hits), 'station')}, {plural(line_count, 'line')}"
        + (f" calling at {md_cell(hits[0].name)}" if at_station else "")
        + (" — loose match on one word" if loose else "")
        + (", none stored as a geo_id" if fuzzy else "")
        + ".",
    ]
    if geo_id:
        head.append(
            f"- best station: {md_cell(hits[0].name)} ({_types(hits[0])}), stored as `{geo_id}` "
            "for `isochrone` or `route`"
        )
    rows = [
        f"- station {md_cell(h.name)} ({_types(h)}, {h.line_count or 0} lines) — `station_id={h.station_id}`"
        for h in hits[:6]
    ] + [
        f"- line {md_cell(x.name)} ({x.mode}; AM peak {how_often(x.trips_per_hour.am_peak)}) — "
        f"`line_id={x.line_id}`"
        for x in (services if at_station else services[:6])
    ]
    if more_lines:
        rows.append(_more_lines(more_lines, limit))
    reply = Reply(
        output,
        head,
        rows=rows,
        then="Pass a `station_id` or `line_id` back for its lines, stops and frequencies.",
    )
    reply.basis.notes.extend(notes)
    return reply


async def _station(app: AppContext, *, station_id: str, country: str, limit: int) -> Reply:
    record = await app.data_api().pt_station(station_id)
    st = _station_service(record, cap=limit)
    nearby = [_hit(s) for s in record.get("nearby") or []]
    geo_id = None
    if st.lat is not None and st.lng is not None:
        geo_id = put_geo(app.store, Point(lat=st.lat, lng=st.lng, name=st.name), country=country)
    missing = []
    if unrun := _unrun(st.lines):
        missing.append(Missing(what=f"frequencies for {unrun} of the lines shown", why=_UNRUN.format("them")))
    output = TransitOutput(
        summary=st, data=nearby, ids=TransitIds(geo_id=geo_id) if geo_id else None, missing=missing
    )
    head = [
        f"{md_cell(st.name)} ({_types(st)}, {country}): {len(st.lines) + st.more_lines} lines"
        + (
            f", {st.departures_per_hour:g} departures an hour at AM peak"
            if st.departures_per_hour is not None
            else ""
        )
        + (f", {st.trips_per_week:,} trips a week" if st.trips_per_week is not None else "")
        + "."
    ]
    rows = [
        f"- {md_cell(x.name)}"
        + (f" ({md_cell(x.operator)})" if x.operator else "")
        + ": "
        + (_band_text(x.trips_per_hour) or "no timetabled service")
        for x in st.lines
    ]
    if st.more_lines:
        rows.append(_more_lines(st.more_lines, limit))
    if nearby:
        rows.append(
            "- nearby: " + "; ".join(f"{md_cell(n.name)} ({_types(n)}, {n.distance_m} m)" for n in nearby)
        )
    reply = Reply(output, head, rows=rows)
    reply.basis.notes.extend([_FREQUENCY_NOTE, "nearby: the other stations closest to it, nearest first"])
    return reply


async def _line(app: AppContext, *, line_id: str, country: str) -> Reply:
    record = await app.data_api().pt_line(line_id)
    svc = _service(record)
    raw_stops = record["stops"]
    stops = [
        LineStop(
            station_id=s["station"]["id"],
            name=s["station"].get("name") or UNNAMED,
            mode=s.get("mode"),
            sequence=s.get("sequence"),
            variant_share=None if s.get("variant_share") is None else round(s["variant_share"], 2),
            interchange_count=s.get("interchange_count"),
        )
        for s in raw_stops
    ]
    placed = [
        Point(
            lat=s["lat"],
            lng=s["lng"],
            id=s["station"]["id"],
            name=s["station"].get("name"),
            extra={} if s.get("sequence") is None else {"sequence": s["sequence"]},
        )
        for s in raw_stops
        if s.get("lat") is not None and s.get("lng") is not None
    ]
    points_id = None
    if placed:
        points_id = app.store.put(
            Points(
                label=f"the stops of {svc.name}",
                via="transit line",
                points=tuple(placed),
                unplaced=tuple(
                    Unplaced(input=s["station"].get("name") or s["station"]["id"], reason="no coordinates")
                    for s in raw_stops
                    if s.get("lat") is None or s.get("lng") is None
                ),
                country=country,
            ),
            f"{len(placed):,} stops of {md_cell(svc.name)} ({country})",
        )
    inline = fits_inline(stops)
    missing = []
    if not any(_rates(svc)):
        missing.append(Missing(what="this line's frequencies", why=_UNRUN.format("it")))
    if not stops:
        missing.append(Missing(what="this line's stops", why="the Data API holds no stop list for it yet"))
    elif len(placed) < len(stops):
        missing.append(
            Missing(
                what=f"{len(stops) - len(placed):,} of the {len(stops):,} stops in the stored points_id",
                why="the Data API gives them no coordinates, so a catchment from the points_id "
                "leaves them out",
            )
        )
    output = TransitOutput(
        summary=LineSummary(**svc.model_dump(), country=country, stops=len(stops)),
        data=stops if inline else None,
        ids=TransitIds(points_id=points_id) if points_id else None,
        missing=missing,
    )
    head = [
        f"{md_cell(svc.name)} — {svc.mode}"
        + (f", {md_cell(svc.operator)}" if svc.operator else "")
        + f" ({country}): {len(stops)} stops.",
        f"How often: {_band_text(svc.trips_per_hour) or 'no timetabled service'}.",
    ]
    ordered = [x for x in stops if x.sequence is not None]
    rows = [f"- runs {md_cell(ordered[0].name)} → {md_cell(ordered[-1].name)}"] if ordered else []
    hubs = [x for x in sorted(stops, key=lambda x: -(x.interchange_count or 0))[:5] if x.interchange_count]
    if hubs:
        rows.append(
            "- main interchanges: "
            + "; ".join(f"{md_cell(x.name)} ({plural(x.interchange_count or 0, 'other line')})" for x in hubs)
        )
    reply = Reply(
        output, head, rows=rows, then="`isochrone` takes the points_id for a catchment of every stop."
    )
    reply.basis.notes.extend(
        [
            _FREQUENCY_NOTE,
            "stops: in order along the line's main run; those with no `sequence` are off it (a "
            "branch or short working) and come last",
        ]
    )
    if not inline:
        reply.basis.notes.append(f"the stop list is stored under `{points_id}`, too long to show inline")
    return reply


def _operators(lines: list[Line], *, cap: int) -> tuple[list[Operator], int]:
    """Up to `cap` line names grouped by operator, and how many were left out.
    The busiest at AM peak are kept, so a capped list keeps RER A over a
    one-off service, and each operator's names read in line order; long
    names stop the list sooner, though never before the first."""
    kept: list[Line] = []
    used = 0
    for x in sorted(lines, key=lambda x: (-x.am_peak, line_sort_key(x.name))):
        used += len(x.name) + 2
        if len(kept) == cap or (kept and used > _MAX_LINE_CHARS):
            break
        kept.append(x)
    by_operator: dict[str, set[str]] = {}
    for x in kept:
        by_operator.setdefault(x.operator, set()).add(x.name or x.id)
    groups = sorted(by_operator.items(), key=lambda kv: (-len(kv[1]), kv[0].casefold()))
    return [
        Operator(operator=op or None, names=sorted(names, key=line_sort_key)) for op, names in groups
    ], len(lines) - len(kept)


def _type_rows(transport: AreaTransport) -> list[TypeRow]:
    """Every station type in the area: those with lines first (non-bus by how
    many lines they run, then bus), then any with stations only."""
    order = sorted(
        {x.mode for x in (transport.lines or {}).values()},
        key=lambda m: (m == "bus", -len(transport.lines_of_mode(m)), m),
    )
    served = {m.mode: m for m in transport.by_mode}
    rows = []
    for mode in [*order, *(m for m in served if m not in order)]:
        m = served.get(mode)
        lines = transport.lines_of_mode(mode)
        row = TypeRow(station_type=mode, stations=m.stations if m else 0, lines=m.lines if m else len(lines))
        if lines:
            row.named, row.more_lines = _operators(
                lines, cap=_MAX_BUS_LINE_NAMES if mode == "bus" else _MAX_LINE_NAMES
            )
        rows.append(row)
    return rows


def _line_list(row: TypeRow) -> str:
    """ "1, 5, 8 (RATP); A, B (RER) and 3 more"."""
    return "; ".join(
        ", ".join(md_cell(n) for n in o.names) + (f" ({md_cell(o.operator)})" if o.operator else "")
        for o in row.named or []
    ) + (f" and {row.more_lines:,} more" if row.more_lines else "")


def _frequency_rows(
    freq: Frequencies, area: Area, station_type: str | None
) -> tuple[list[StationService], list[Missing]]:
    rows = []
    for s in freq.chosen:
        record = freq.records.get(s.id)
        if record is None:
            continue
        seconds = area.cells.get(s.cell)
        row = _station_service(
            record,
            cap=_FREQUENCY_LINES,
            label=s.label,
            minutes=None if seconds is None else round(seconds / 60, 1),
        )
        # The busiest rows carry the cell, and a line mostly shares its
        # station's type: repeating either would only crowd lines out.
        row.lat = row.lng = None
        for x in row.lines:
            if x.mode in s.modes:
                x.mode = None
        rows.append(row)
    # The whole block stays inline: fewer lines per station first, then fewer stations.
    while rows and not fits_inline(rows):
        keep = max(len(r.lines) for r in rows) - 1
        if keep >= 1:
            for r in rows:
                r.more_lines += max(0, len(r.lines) - keep)
                r.lines = r.lines[:keep]
        else:
            rows.pop()
    missing = []
    if lineless := [r.name for r in rows if not r.lines and not r.more_lines]:
        missing.append(
            Missing(
                what=f"lines at {len(lineless):,} station(s): {', '.join(lineless[:5])}",
                why="the Data API's record for them lists no lines calling",
            )
        )
    unrun = [
        r.name for r in rows if r.lines and not r.departures_per_hour and _unrun(r.lines) == len(r.lines)
    ]
    if unrun:
        missing.append(
            Missing(
                what=f"frequencies at {len(unrun):,} station(s): {', '.join(unrun[:5])}",
                why=_UNRUN.format("their lines"),
            )
        )
    read = {r.station_id for r in rows} | set(freq.failed)
    left = Counter(" + ".join(s.modes) or "unknown" for s in freq.pool if s.id not in read)
    if left and freq.records:
        missing.append(
            Missing(
                what=f"frequencies at {left.total():,} more stations ("
                + ", ".join(f"{n:,} {mode}" for mode, n in left.most_common())
                + ")",
                why=f"a call reads the {len(rows)} busiest, two requests each",
                how_to_get_it='`include=["stations"]`'
                + (f', `station_type="{station_type}"`' if station_type else "")
                + f" and `limit` up to {MAX_ROWS} list the busiest stations, each with the "
                "`station_id` that lists its lines and frequencies; a smaller area reaches the rest",
            )
        )
    if freq.failed:
        # Given up on after the first failures: none of the pool has frequencies.
        missing.append(
            Missing(
                what=f"frequencies at {len(freq.failed) if freq.records else len(freq.pool):,} station(s)",
                why=next(iter(freq.failed.values())),
                how_to_get_it="call again; each station_id also looks up on its own",
            )
        )
    return rows, missing


def _service_text(st: StationService) -> str:
    """ "Leeds (rail, 5.3 min): 11.2 departures an hour at AM peak — Leeds ↔
    York every 20 min; …"."""
    where = ", ".join(
        p for p in (", ".join(st.modes) or None, None if st.minutes is None else f"{st.minutes:g} min") if p
    )
    text = f"- {md_cell(st.name)}" + (f" ({where})" if where else "")
    if st.departures_per_hour is not None:
        text += f": {st.departures_per_hour:g} departures an hour at AM peak"
    shown = [
        f"{md_cell(x.name)} {how_often(x.trips_per_hour.am_peak)}"
        for x in st.lines
        if x.trips_per_hour.am_peak
    ]
    if shown:
        text += " — " + "; ".join(shown) + (f"; +{st.more_lines} more" if st.more_lines else "")
    elif not st.departures_per_hour:
        text += " — no AM-peak service in the timetable"
    return text


def _store_stations(app: AppContext, transport: AreaTransport, *, title: str, country: str) -> str:
    groups = tuple(
        Group(
            id=m.mode,
            name=m.mode,
            cells=dict(m.cells),
            metrics={
                "stations": m.stations,
                "lines": m.lines,
                # Every group carries the key, so an export can't read a failed
                # lines read as a type with no lines.
                "line_names": None
                if transport.lines is None
                else sorted({x.name for x in transport.lines_of_mode(m.mode) if x.name}, key=line_sort_key),
            },
        )
        for m in transport.by_mode
    )
    return app.store.put(
        Cells(value_label="stations", groups=groups, country=country), f"Transit stations — {title}"
    )


def _store_station_points(app: AppContext, transport: AreaTransport, *, title: str, country: str) -> str:
    return app.store.put(
        Points(
            label=f"the stations of {title}",
            via="transit area",
            points=tuple(
                Point(
                    lat=s.lat,
                    lng=s.lng,
                    id=s.id,
                    name=s.label or UNNAMED,
                    extra={"modes": ", ".join(s.modes), "lines": s.line_count},
                )
                for s in transport.stations
                if s.lat is not None and s.lng is not None
            ),
            unplaced=tuple(
                Unplaced(input=s.label or s.id, reason="no coordinates")
                for s in transport.stations
                if s.lat is None or s.lng is None
            ),
            country=country,
        ),
        f"Transit stations as points — {title}",
    )


def _store_coverage(app: AppContext, coverage: Coverage, *, title: str, country: str) -> str:
    groups = (
        Group(
            id="covered",
            name=f"Within a {WALK} of a station",
            cells=dict(coverage.covered),
            metrics={"population": coverage.covered_population},
        ),
        Group(
            id="uncovered",
            name=f"No station within a {WALK}",
            cells=dict(coverage.uncovered),
            gap=True,
            metrics={"population": coverage.total_population - coverage.covered_population},
        ),
    )
    return app.store.put(
        Cells(value_label="population", groups=groups, country=country), f"Transit coverage — {title}"
    )


async def _area(
    app: AppContext,
    *,
    area_id: str,
    country: str | None,
    parts: tuple[Part, ...],
    station_type: str | None,
    limit: int,
) -> Reply:
    data_api = app.data_api()
    area = app.store.require_area(area_id)
    country = await area_country(data_api, app.countries, area, ref=area_id, given=country)
    cells = list(area.cells)
    found = await transit.area_transit(
        data_api,
        cells,
        country=country,
        parts=parts,
        station_type=station_type,
        what=f"`{area_id}`",
    )
    coverage = found.coverage
    if coverage is not None and coverage.covered_pct is None and parts == ("coverage",):
        raise InputError(transit.no_denominator(what=f"`{area_id}`", evidence=coverage.evidence))
    for_type = f", {station_type} only" if station_type else ""
    title = f"`{area_id}` ({country}){for_type}"
    summary = AreaSummary(area_id=area_id, country=country, cells=len(cells), station_type=station_type)
    data = AreaData()
    ids = TransitIds()
    notes: list[str] = []
    missing: list[Missing] = []
    head: list[str] = []
    rows: list[str] = []
    transport = found.transport
    if transport is not None and not transport.stations:
        surveyed = f"{country} is surveyed, so this is the area, not the data" + (
            ""
            if "coverage" in parts
            else ' — `include=["coverage"]` shows whether one is within walking distance'
        )
        summary.stations, summary.cells_served, summary.busiest_shown = 0, 0, 0
        summary.lines = None if transport.lines is None else len(transport.lines)
        data.by_type, data.busiest = [], []
        notes.append(surveyed)
        head += [
            f"Public transport — `{area_id}` ({country}): no "
            f"{f'{station_type} ' if station_type else ''}stations in any of the area's "
            f"{len(cells):,} cells.",
            surveyed + ".",
        ]
    elif transport is not None and "stations" in parts:
        ids.cells_id = _store_stations(app, transport, title=title, country=country)
        ids.points_id = _store_station_points(app, transport, title=title, country=country)
        if transport.lines_error:
            missing.append(Missing(what="line counts and names", why=transport.lines_error))
        types = _type_rows(transport)
        busiest = [
            StationRow(
                name=s.label or UNNAMED,
                modes=list(s.modes),
                station_id=s.id,
                line_count=s.line_count,
                h3=s.cell,
                lat=s.lat,
                lng=s.lng,
            )
            for s in transport.stations[:limit]
        ]
        lines = None if transport.lines is None else len(transport.lines)
        summary.stations, summary.cells_served, summary.lines = (
            len(transport.stations),
            transport.cells_served,
            lines,
        )
        summary.busiest_shown = len(busiest)
        data.by_type, data.busiest = types, busiest
        notes.append(
            "stations stand in the area's cells, each under every mode serving it; "
            "lines are counted by their ids"
        )
        if transport.lines:
            notes.append(
                "line names: operator in brackets; where a list is cut, the lines "
                "busiest at AM peak are the ones named"
            )
        notes.append("busiest stations: non-bus first, then by lines calling")
        on_lines = (
            "; the lines calling there could not be read"
            if lines is None
            else f", on {lines:,} distinct lines"
        )
        head += [
            f"Public transport — `{area_id}` ({country}{for_type}): {len(transport.stations):,} stations in "
            f"{transport.cells_served:,} of {len(cells):,} cells{on_lines}.",
            "By type: "
            + " · ".join(
                f"{t.station_type} {plural(t.stations, 'station')}"
                + ("" if t.lines is None else f", {plural(t.lines, 'line')}")
                for t in types
            )
            + ".",
        ]
        rows += [f"- {t.station_type} ({t.lines or 0:,}): {_line_list(t)}" for t in types if t.named]
        rows += [
            f"- {md_cell(r.name)} ({', '.join(r.modes) or '?'}), {r.line_count} lines — `{r.h3}`"
            for r in busiest
        ]
    else:
        what = "Transit coverage" if parts == ("coverage",) else "Public transport"
        name = area.division.name if area.division else None
        head.append(
            f"{what} — {md_cell(name)} (`{area_id}`, {country}{for_type})." if name else f"{what} — {title}."
        )

    if found.frequencies is not None:
        served, freq_missing = _frequency_rows(found.frequencies, area, station_type)
        missing += freq_missing
        data.frequencies = served or None
        if served:
            notes.append(_FREQUENCY_NOTE)
            lead = (
                "Busiest non-bus stations, AM peak:"
                if found.frequencies.others
                else "Busiest bus stops, AM peak:"
            )
            rows[:0] = [lead, *map(_service_text, served[:_FREQUENCY_TEXT_ROWS])]

    if coverage is not None and coverage.covered_pct is not None:
        where = md_cell(area.division.name) if area.division else f"`{area_id}`"
        ids.coverage_id = _store_coverage(app, coverage, title=title, country=country)
        summary.coverage_pct = round(coverage.covered_pct, 1)
        summary.covered_population = coverage.covered_population
        summary.total_population = coverage.total_population
        summary.covered_cells = len(coverage.covered)
        summary.unmeasured_cells = coverage.unmeasured_cells
        summary.national_coverage_pct = coverage.national
        if coverage.unmeasured_cells:
            missing.append(
                Missing(
                    what=f"population for {coverage.unmeasured_cells:,} of the cells",
                    why="the population layer has no figure for them — they count as nobody on "
                    "either side of the share",
                )
            )
        head.append(
            f"{summary.coverage_pct:.1f}% of the {population_basis(coverage.measure)} of {where} "
            f"({coverage.covered_population:,} of {coverage.total_population:,} people, across "
            f"{len(coverage.covered):,} of {len(cells):,} cells) is within a {WALK} of a "
            f"{coverage.stop}."
        )
        if coverage.national is not None:
            head.append(f"Nationally ({country}): {coverage.national:.1f}%, same measure.")
        places = await busiest_places(app.cell_names, coverage.uncovered)
        data.uncovered_places = place_rows(places)
        if data.uncovered_places:
            head.append(
                f"Most people beyond a {WALK} of a {coverage.stop}{places.scope()}: "
                + " · ".join(f"{md_cell(p.place)} {p.people:,}" for p in data.uncovered_places[:PLACES_TEXT])
                + "."
            )
    elif coverage is not None:
        missing.append(
            Missing(
                what="the covered share",
                why=f"the population layer totals zero people over the area ({coverage.evidence}), so "
                "there is no denominator to take it of",
            )
        )
    elif found.coverage_unread is not None:
        missing.append(
            Missing(
                what="the covered share",
                why=found.coverage_unread,
                how_to_get_it='call again with `include=["coverage"]`' if found.coverage_retry else None,
            )
        )

    output = TransitOutput(
        summary=summary,
        data=data if data.model_dump(exclude_none=True) else None,
        ids=ids if ids.model_dump(exclude_none=True) else None,
        missing=missing,
    )
    then = []
    if ids.points_id:
        then.append("Pass `points_id` to `make_map` for a pin per station; `cells_id` counts them per cell.")
    if ids.coverage_id:
        then.append(
            "Pass `coverage_id` to `make_map` to see the gap."
            if ids.cells_id
            else "Pass this result's id to `make_map` to see the gap."
        )
    reply = Reply(output, head, rows=rows, then=" ".join(then) or None)
    reply.basis.population_basis = (
        population_basis(coverage.measure) if coverage and coverage.covered_pct is not None else None
    )
    reply.basis.notes.extend(notes)
    return reply


async def _ranking(
    app: AppContext, *, country: str, division_type: str, station_type: str | None, limit: int
) -> Reply:
    found = await transit.rank_divisions(
        app.data_api(),
        country=country,
        division_type=division_type,
        station_type=station_type,
        limit=limit,
    )
    divisions = [
        DivisionRow(
            id=r.id,
            name=r.name,
            coverage_pct=round(100 * r.within / r.population, 1),
            covered_population=r.within,
            population=r.population,
        )
        for r in found.divisions
    ]
    ranking = (
        f"The {len(divisions)} most populous {division_type} divisions, ranked by the share of "
        f"their people within a {WALK} of a {found.stop}. Most populous first, *then* sorted — "
        "so a well-covered small town is not in this list at all. Each `id` goes straight into "
        "`divisions`."
    )
    output = TransitOutput(
        summary=RankingSummary(
            country=country, division_type=division_type, station_type=station_type, divisions=len(divisions)
        ),
        data=divisions,
    )
    reply = Reply(
        output,
        [f"Transit coverage by division — {country}, {division_type}.", ranking],
        rows=[
            f"{i}. {md_cell(d.name)} (`{d.id}`): {d.coverage_pct:.1f}% — "
            f"{d.covered_population:,} of {d.population:,}"
            for i, d in enumerate(divisions, 1)
        ],
        more=lambda n: f"… {n} more in the structured result",
    )
    reply.basis.population_basis = population_basis("residents")
    return reply


def _transit_id_country(raw: str) -> str:
    """The country a station or line id names: `st_gb_3f5ede482d18`."""
    kind, country, rest = ([*raw.split("_", 2), "", ""])[:3]
    if (
        kind not in ("st", "ln")
        or not (len(country) == 2 and country.isascii() and country.isalpha())
        or not rest.replace("_", "").isalnum()
    ):
        raise InputError(
            f"{raw!r} is not a transit id. Pass the `station_id` or `line_id` from a `transit` "
            "row, e.g. `st_gb_3f5ede482d18`."
        )
    return country.upper()


def register(mcp: MCPServer, app: AppContext) -> None:
    @mcp.tool(annotations=QUERY)
    @structured(TransitOutput)
    async def transit(
        query: Annotated[
            str | None,
            Field(
                description='Stations and lines by name ("Paddington", "Gare du Nord"), best first, '
                "each with its `station_id` or `line_id`; the best station is stored as a `{geo_id}` point, "
                "unless the search had to loosen to one word and its name misses a word of the query. "
                "A station named exactly as the query, where no line is, gives its own lines instead, "
                "most frequent first."
            ),
        ] = None,
        station_id: Annotated[
            str | None,
            Field(
                description="A station's id from a name `query`: every line calling there, up to "
                "`limit`, with frequencies, and the stations beside it."
            ),
        ] = None,
        line_id: Annotated[
            str | None,
            Field(
                description="A line's id from a name `query`: its frequencies and its stops in order, "
                "stored as a `points_id`."
            ),
        ] = None,
        lat: Annotated[
            float | None,
            Field(description="With `lng`: the nearest station of each type, in a straight line."),
        ] = None,
        lng: float | None = None,
        area_id: Annotated[
            str | None,
            Field(
                description="A stored res-9 area (from `isochrone` or `divisions`). Returns its "
                "stations by type with their lines and operators; how often lines run at the busiest "
                f"non-bus stations (up to {MAX_FREQUENCY_STATIONS}, else the busiest bus stops), with "
                "each one's travel time inside a catchment; and coverage: the share of its people "
                f"(census residents where published) within a {WALK_S // 60}-minute walk of a stop, "
                "beside the national figure."
            ),
        ] = None,
        country: Annotated[
            str | None,
            Field(
                description="ISO-2 code (`GB`). Needed for `query`; an id and an area carry their "
                "own. With `division_type` alone, it ranks the country's divisions by coverage: the "
                "`limit` most populous, sorted by coverage."
            ),
        ] = None,
        division_type: Annotated[
            str | None,
            Field(
                description="A ranking needs it: the type of divisions ranked, one the country has "
                "(`borough`, `ward`…; `divisions(country=…)` lists them)."
            ),
        ] = None,
        station_type: Annotated[
            str | None,
            Field(
                description="With `area_id` or a ranking: one of the country's transit modes "
                "(`rail`, `underground`, `ferry`…). Narrows stations and frequencies to that type; "
                "coverage only for bus, rail, overground and underground (the walking reach's bus "
                "stop, train and metro station), any other type saying it can't be measured."
            ),
        ] = None,
        include: Annotated[
            list[Part] | None,
            Field(description='With `area_id`: which parts, all by default; e.g. `["coverage"]`.'),
        ] = None,
        limit: Annotated[
            int,
            Field(
                description=f"Most rows to list, up to {MAX_ROWS} (stations, lines or ranked "
                "divisions). Counts always cover the whole area."
            ),
        ] = 20,
    ) -> Reply:
        """Public transport: the stations and lines, how often they run, and
        who can walk to one. For "how often do trains run from Paddington",
        "which lines call at Gare du Nord" or "how well served is this catchment".
        One form per call: an `area_id`, a name `query`, a `station_id`, a
        `line_id`, a point (`lat`/`lng`), or a `country` with `division_type`
        to rank its divisions by coverage. For a catchment by public transport
        use `isochrone`.

        Frequencies are trips per hour by timetable band (AM peak, interpeak,
        PM peak, evening, weekend). A station is counted once however many
        cells it stands in, and a line once however many it calls at. An
        area's stations are stored as a `cells_…` result, a group per type,
        and its coverage as covered and uncovered cells; a line's stops as a
        `points_…` result; a station found by name or id as a `{geo_id}`.
        """
        given = [
            f"`{k}`"
            for k, v in (
                ("query", query),
                ("station_id", station_id),
                ("line_id", line_id),
                ("area_id", area_id),
            )
            if v is not None
        ]
        if lat is not None or lng is not None:
            given.append("`lat`/`lng`")
        if len(given) > 1:
            raise InputError(f"This call has {' and '.join(given)}; drop one. {_ONE_FORM}")
        if not given and not country:
            raise InputError(_ONE_FORM)
        ranking = not given
        if include is not None and area_id is None:
            raise InputError(
                "`include` picks parts of an area's answer, so it needs `area_id`: "
                '`transit(area_id="area_1", include=["coverage"])`.'
            )
        if station_type is not None and area_id is None and not ranking:
            raise InputError(
                "`station_type` narrows an area's answer or a ranking, so use it with `area_id` "
                'or a ranking: `transit(country="GB", division_type="borough", station_type="bus")`.'
            )
        if (division_type is not None) != ranking:
            raise InputError(
                "`division_type` picks the divisions a ranking lists, and a ranking needs one: "
                '`transit(country="GB", division_type="borough")`.'
            )
        # Checked only where it is read: a ranking, a name search, a station or
        # line, an area's station table.
        bad_limit = not 1 <= limit <= MAX_ROWS
        too_many = InputError(f"`limit` must be 1..{MAX_ROWS}; got {limit}. Pass e.g. `limit=20`.")
        if ranking:
            assert country is not None and division_type is not None
            if bad_limit:
                raise too_many
            return await _ranking(
                app,
                country=country.upper(),
                division_type=division_type,
                station_type=station_type,
                limit=limit,
            )
        if area_id is not None:
            if include is not None and not include:
                raise InputError(
                    "`include` takes one or more of "
                    + ", ".join(f"`{p}`" for p in PARTS)
                    + "; leave it out for all of them."
                )
            parts = tuple(p for p in PARTS if include is None or p in include)
            if bad_limit and "stations" in parts:
                raise too_many
            return await _area(
                app, area_id=area_id, country=country, parts=parts, station_type=station_type, limit=limit
            )
        if lat is not None or lng is not None:
            if lat is None or lng is None:
                raise InputError("Pass both: `transit(lat=53.8, lng=-1.55)`.")
            if (bad := validate_lat_lng(lat, lng)) is not None:
                raise InputError(bad)
            found_country = await resolve_country(app.data_api(), app.countries, given=country, at=(lat, lng))
            assert found_country is not None
            return await _nearest(app, lat=lat, lng=lng, country=found_country)
        if bad_limit:
            raise too_many
        if query is not None:
            if not country:
                raise InputError(
                    "Public-transport names are searched per country, so add `country` (ISO-2), "
                    'e.g. `transit(query="Gare du Nord", country="FR")`.'
                )
            query = query.strip()
            if not 1 <= len(query) <= 100:
                raise InputError("`query` is a station or line name, 1 to 100 characters.")
            return await _search(app, query=query, country=country.upper(), limit=limit)
        raw = (station_id if station_id is not None else line_id or "").strip()
        id_country = _transit_id_country(raw)
        if station_id is not None:
            return await _station(app, station_id=raw, country=id_country, limit=limit)
        return await _line(app, line_id=raw, country=id_country)
