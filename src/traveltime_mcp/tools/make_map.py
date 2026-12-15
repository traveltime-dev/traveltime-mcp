"""`make_map`: stored results drawn on one interactive HTML map, and the page a
chat app shows that map in (MCP Apps)."""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, NamedTuple

import h3
from mcp.server.apps import APP_MIME_TYPE
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.resources import TextResource
from mcp_types import CallToolResult
from pydantic import Field

from traveltime_mcp.clients.data_api import (
    CENSUS_SHARES,
    DEMOGRAPHIC_FIELDS,
    POPULATION_RESOLUTION,
    Census,
    DataApiError,
    Demographic,
)
from traveltime_mcp.clients.traveltime import Mode
from traveltime_mcp.context import AppContext
from traveltime_mcp.core.area_sets import MAX_CELLS
from traveltime_mcp.core.meet import MODE_NAME
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.shapes import polygon_cells
from traveltime_mcp.core.timing import Timing
from traveltime_mcp.engine.place_names import UNNAMED
from traveltime_mcp.errors import InputError
from traveltime_mcp.render import colors
from traveltime_mcp.render.map_html import (
    SHARE,
    Canvas,
    MapLayer,
    MapLine,
    MapShape,
    Marker,
    Role,
    extent,
    map_data,
    map_page,
)
from traveltime_mcp.results.records import Area, Band, Caption, Record, Shape, Table
from traveltime_mcp.results.store import Stored
from traveltime_mcp.tools.output import (
    QUERY,
    WRITES_FILES,
    Basis,
    Missing,
    Reply,
    StrictModel,
    ToolOutput,
    structured,
)

# The map page a chat app draws inline. Hosts draw it for every call, so each
# result carries its data under `_meta`, out of the model's context.
MAP_APP = "ui://traveltime-mcp/map.html"
_TILES = "https://tiles.traveltimeapp.com"
# A title's file name, well inside every filesystem's 255-byte limit.
_MAX_STEM = 80

_FILE_NOTE = (
    "Give the user the file to open in their own browser, rather than an artifact or "
    "preview, which may not load the basemap tiles or run the map. A chat app with MCP "
    "Apps, such as Claude's desktop app, also shows the map inline under this call, "
    "perhaps collapsed: there, point the user to it too."
)


class MapResult(StrictModel):
    id: str
    label: str | None = Field(
        default=None,
        description=("Its legend row, in the user's words; heads each row when it draws several."),
    )
    role: Role = Field(
        default="context",
        description=(
            "For its cell areas, `answer`: firmer, outlined, in the total; `background`: "
            "quieter, left out. An answer of any kind sets the opening view."
        ),
    )


class MapSummary(StrictModel):
    map_title: str
    demographic: Demographic | None = None
    cell_layers: int
    shapes: int | None = Field(default=None, description="polygon shapes drawn, when any")
    markers: int
    lines: int
    layers: list[str] = Field(description="the cell layers' legend labels, in drawing order")


class MapItem(StrictModel):
    id: str
    kind: str
    layers: int
    shapes: int | None = None
    markers: int
    lines: int


class MapIds(StrictModel):
    file: str = Field(description="the HTML map written")
    drawn: list[str] = Field(description="the result ids drawn on it")


class MapOutput(ToolOutput):
    summary: MapSummary | None = None
    data: list[MapItem] | None = Field(default=None, description="what each result id drew")
    ids: MapIds | None = None


@dataclass
class _Drawn:
    """What one result drew."""

    part: MapResult
    item: MapItem
    places: bool
    layers: list[MapLayer]
    markers: list[Marker]
    lines: list[MapLine]
    shapes: list[MapShape]


def _map_path(maps_dir: Path, title: str) -> Path:
    """The title as a lowercase, hyphenated ASCII file name ("map" if nothing of
    it survives), numbered from -2 when taken, so no map is overwritten."""
    plain = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode().lower()
    stem = "-".join("".join(c if c.isalnum() else " " for c in plain).split())[:_MAX_STEM].strip("-")
    stem = stem or "map"
    path, n = maps_dir / f"{stem}.html", 1
    while path.exists():
        n += 1
        path = maps_dir / f"{stem}-{n}.html"
    return path


def _census_layer(area: Area, rows: Mapping[str, Census], field: Demographic, own: MapLayer) -> MapLayer:
    """`field` over the area's cells on a light-to-dark scale, in the area's own
    swatch; cells without a value draw grey."""
    values = {h: getattr(rows[h], field) if h in rows else None for h in area.cells}
    currency = next((c.income_currency for c in rows.values() if c.income_currency), None)
    unit = SHARE if field in CENSUS_SHARES else currency or "(currency not stated)"
    label = DEMOGRAPHIC_FIELDS[field]
    distinct = {v for v in values.values() if v is not None}
    if not distinct:
        return MapLayer(
            label=f"{label}: no value (no census coverage, or not published for this country)",
            color=colors.NO_DATA,
            cells=dict.fromkeys(area.cells, 0),
        )
    if len(distinct) == 1:
        # One value has no scale to draw, so the label says it.
        (value,) = distinct
        label += ": " + (f"{value:.0%}" if unit == SHARE else f"{value:,} {unit}")
    return MapLayer(
        label=label, color=own.color, edge=own.edge, cells=values, unit=unit, ramp=colors.BAND_COLORS[::-1]
    )


async def _qualify_repeated_labels(
    app: AppContext, layers: list[MapLayer], origins: dict[int, Point]
) -> None:
    """A catchment's label names the analysis, not the place, so one catchment
    per store repeats one label in several colours. Where a label repeats, it
    is led by its origin: its name, else the place it sits in, else its
    coordinates."""
    counts = Counter(layer.label for layer in layers)
    repeated = {i: o for i, o in origins.items() if counts[layers[i].label] > 1}
    cell_of = {i: h3.latlng_to_cell(o.lat, o.lng, 9) for i, o in repeated.items() if not o.name}
    places = await app.cell_names(sorted(set(cell_of.values()))) if cell_of else {}
    for i, o in repeated.items():
        name = o.name or places.get(cell_of[i])
        if not name or name == UNNAMED:
            name = f"{o.lat:.4f}, {o.lng:.4f}"
        layers[i].label = f"{name} — {layers[i].label}"


def _qualify_repeated_shapes(shapes: list[MapShape], bases: list[str | None]) -> None:
    """Shapes of one origin and budget share a label however they were timed;
    where it repeats, it gains the timing."""
    counts = Counter(shape.label for shape in shapes)
    for shape, basis in zip(shapes, bases, strict=True):
        if counts[shape.label] >= 2 and basis:
            shape.label = f"{shape.label} ({basis})"


def _relabel(label: str, shared: bool, drawn: _Drawn) -> None:
    """Name one result's legend rows by the caller's `label`: the row itself
    when it draws one, else a heading over its area rows and `label: row` for
    the rest. A label `shared` with other results heads its row, which keeps
    what tells it from theirs. A pin wearing a layer's or shape's colour has no
    row of its own."""
    pins = [m for m in drawn.markers if m.layer is None and m.shape is None]
    drew: list[MapLayer | MapLine | MapShape] = [*drawn.layers, *drawn.lines, *drawn.shapes]
    rows = {x.label for x in drew} | {m.legend_role for m in pins}
    alone = len(rows) == 1 and not shared

    def own(row: str) -> str:
        return row.removeprefix(f"{label} — ")

    def name(row: str) -> str:
        return label if alone else f"{label}: {own(row)}"

    for layer in drawn.layers:
        if alone:
            layer.label = label
        else:
            layer.heading, layer.label = label, own(layer.label)
    for x in drew[len(drawn.layers) :]:
        x.label = name(x.label)
    for m in pins:
        m.role = name(m.legend_role)


_GENERIC_POI_ROLES = ("Point of interest", "Station")


def _one_pin_per_place(markers: list[Marker], drawn: list[_Drawn]) -> tuple[list[Marker], list[str]]:
    """One pin per `source` (what a pin is, never where it sits): the places'
    own pin wins, else the first passed, and its popup adds the other pins'
    roles. Returns the pins and a note per pair of results that shared pins;
    each result's marker count loses the pins dropped."""
    owners = [d for d in drawn for _ in range(d.item.markers)]
    order = sorted(range(len(markers)), key=lambda i: (not owners[i].places, i))
    kept: dict[str, int] = {}
    dropped: set[int] = set()
    also: dict[int, list[str]] = {}
    merged: Counter[tuple[str, str]] = Counter()
    for i in order:
        source = markers[i].source
        if source is None:
            continue
        if source not in kept:
            kept[source] = i
            continue
        k = kept[source]
        dropped.add(i)
        merged[(owners[i].item.id, owners[k].item.id)] += 1
        role = markers[i].legend_role
        # A role that is only what the place already is says nothing new.
        net, brand = markers[i].network, markers[k].brand
        if (
            role == markers[k].legend_role
            or role in _GENERIC_POI_ROLES
            or (net and brand and net.casefold() == brand.casefold())
        ):
            continue
        if markers[i].detail:
            role += f", {markers[i].detail}"
        if role not in also.setdefault(k, []):
            also[k].append(role)
    for k, roles in also.items():
        if roles:
            markers[k].label += " · also: " + "; ".join(roles)
    for i in dropped:
        owners[i].item.markers -= 1
    notes = [
        f"{n:,} of `{a}`'s pins are the same places as `{b}`'s, drawn once" for (a, b), n in merged.items()
    ]
    return [m for i, m in enumerate(markers) if i not in dropped], notes


def _plain(summary: str) -> str:
    """A summary without the stored ids it names in backticks, which mean nothing on a map."""
    pieces = summary.split("`")
    text = ""
    for i, piece in enumerate(pieces[::2]):
        if 2 * i + 1 < len(pieces):
            piece = piece.rstrip().removesuffix("stored").rstrip().removesuffix(",")
        text += piece
    return text.strip()


def _describe(captions: list[Caption], summaries: list[str]) -> str:
    """The title card's line: modes, time budgets and timing; with none of
    them, the one result's own summary."""
    modes: list[str] = []
    times: list[str] = []
    bases: list[str] = []
    for c in captions:
        for bucket, items in (
            (modes, [MODE_NAME[m] for m in c.modes]),
            (times, [c.time]),
            (bases, [c.basis]),
        ):
            bucket += [x for x in items if x and x not in bucket]
    if modes or times or bases:
        return " · ".join(modes + times + bases)
    return _plain(summaries[0]) if len(summaries) == 1 else f"{len(summaries)} results"


def _census_labels(census: list[tuple[MapLayer, str, str]], field: str) -> None:
    """A caller's label can replace a census row whole; the field follows it.
    Beside other census areas, a row nothing else named, or one that reads
    like another, names its area. A lone value, or its absence, ends the row."""
    for layer, _, _ in census:
        if not layer.label.endswith(field):
            layer.label = f"{layer.label}: {field}"
    alike = Counter(layer.label for layer, _, _ in census)
    for layer, area, own in census:
        if alike[layer.label] > 1 or (layer.label == field and len(census) > 1):
            layer.label = f"{area}: {layer.label}"
        layer.label += own.removeprefix(field)


class _Kind(NamedTuple):
    """What sites' catchment bands share to be merged: mode, timing, cell
    grid, country, and the caller's label and role for them."""

    mode: Mode
    timing: Timing | None
    resolution: int | None
    country: str | None
    label: str | None
    role: Role


@dataclass
class _Catchment:
    """One site's catchment band among the parts: where it sits in them, what
    it merges with, its site, and its band (a polygon's runs from 0)."""

    index: int
    id: str
    kind: _Kind
    record: Area | Shape
    site: tuple[float, float]
    upper: int
    lower: int = 0


def _catchment(index: int, part: MapResult, record: Record) -> _Catchment | None:
    """A one-site catchment band; None for anything else, a coverage study
    area (no search budget) among them."""
    if not isinstance(record, Area | Shape) or len(record.origins) != 1:
        return None
    site = (record.origins[0].lat, record.origins[0].lng)
    if isinstance(record, Shape):
        if not (record.minutes and record.geometry):
            return None
        kind = _Kind(record.mode, record.timing, POPULATION_RESOLUTION, None, part.label, part.role)
        return _Catchment(index, part.id, kind, record, site, record.minutes)
    band = record.band
    if record.intersection or record.gap or record.division or record.mode is None:
        return None
    if band is None or band.search_minutes is None:
        return None
    kind = _Kind(record.mode, record.timing, record.resolution, record.country, part.label, part.role)
    return _Catchment(index, part.id, kind, record, site, band.upper_minutes, band.lower_minutes)


def _merged(kind: _Kind, members: list[_Catchment]) -> list[tuple[MapResult, Stored | None]] | None:
    """Several sites' catchments as one area per band under the first
    member's id: each cell in the band of its nearest site, at its fastest
    time. None when no more sites overlap another than the palette has
    colours, so each can keep its own. Raises `ValueError` saying why they
    can't merge: sites' bands differ, past the cells an area holds, or a
    polygon h3 can't fill."""
    bands_of: dict[tuple[float, float], set[tuple[int, int]]] = {}
    for c in members:
        bands_of.setdefault(c.site, set()).add((c.lower, c.upper))
    if len(bands_of) <= len(colors.CATEGORY_COLORS):
        return None
    band_of: dict[str, int] = {}
    site_of: dict[str, tuple[float, float]] = {}
    overlapping: set[tuple[float, float]] = set()
    seconds: dict[str, int | None] = {}
    people: dict[str, int] = {}
    for c in members:
        if isinstance(c.record, Area):
            cells = c.record.cells
            people |= c.record.cell_population or {}
        else:
            filled = polygon_cells(c.record.multipolygon, POPULATION_RESOLUTION, max_cells=MAX_CELLS)
            cells = dict.fromkeys(filled)
        for h, s in cells.items():
            if site_of.setdefault(h, c.site) != c.site:
                overlapping |= {site_of[h], c.site}
            band_of[h] = min(band_of.get(h, c.upper), c.upper)
            seconds[h] = min((x for x in (seconds.get(h), s) if x is not None), default=None)
        if len(band_of) > MAX_CELLS:
            raise ValueError(f"over the {MAX_CELLS:,} cells an area holds together")
    if len(overlapping) <= len(colors.CATEGORY_COLORS):
        return None
    if len({frozenset(b) for b in bands_of.values()}) > 1:
        raise ValueError("bands differ")
    origins = tuple({c.site: c.record.origins[0] for c in members}.values())
    # A ring starts at its own lower bound; a nested polygon where the one inside it ends.
    uppers = sorted({c.upper for c in members})
    own = {c.upper: c.lower for c in members}
    lowers = [max(own[upper], inner) for upper, inner in zip(uppers, [0, *uppers], strict=False)]
    part = MapResult(id=members[0].id, label=kind.label, role=kind.role)
    merged: list[tuple[MapResult, Stored | None]] = []
    for lower, upper in zip(lowers, uppers, strict=True):
        cells = {h: seconds[h] for h, b in band_of.items() if b == upper}
        area = Area(
            cells=cells,
            country=kind.country,
            mode=kind.mode,
            band=Band(lower_minutes=lower, upper_minutes=upper, search_minutes=uppers[-1]),
            origins=origins,
            timing=kind.timing,
            cell_population={h: people[h] for h in cells if h in people} or None,
        )
        within = f"within {upper} min" if lower == 0 else f"{lower}–{upper} min"
        label = f"{within} {MODE_NAME[kind.mode].lower()} of the nearest of {len(origins)} sites"
        merged.append((part, Stored(id=part.id, summary=label, record=area)))
    return merged


def _merge_crowded(
    parts: list[tuple[MapResult, Stored | None]],
) -> tuple[list[tuple[MapResult, Stored | None]], dict[str, list[str]], list[str]]:
    """Sites' catchments past the palette's colours draw as their union, one
    ring per band: a colour each would repeat, and their overlaps would hide
    every site's edge. Only catchments of one mode, timing, grid, country, label and role
    merge, and only when every site has the same bands. Returns the parts;
    each union's id → the ids it merged; and a note per union."""
    groups: dict[_Kind, list[_Catchment]] = {}
    for i, (part, stored) in enumerate(parts):
        if stored is not None and (c := _catchment(i, part, stored.record)) is not None:
            groups.setdefault(c.kind, []).append(c)
    merged_at: dict[int, list[tuple[MapResult, Stored | None]]] = {}
    dropped: set[int] = set()
    merged_ids: dict[str, list[str]] = {}
    notes: list[str] = []
    for kind, members in groups.items():
        sites = len({c.site for c in members})
        try:
            merged = _merged(kind, members)
        except ValueError as exc:
            notes.append(f"{sites} sites' catchments are drawn each in its own colour: {exc}")
            continue
        if merged is None:
            continue
        merged_at[members[0].index] = merged
        dropped.update(c.index for c in members[1:])
        merged_ids[members[0].id] = [c.id for c in members]
        notes.append(
            f"{len(members)} catchments of {sites} sites are drawn as one, each place in its nearest "
            "site's band (more overlapping sites than colours), without each site's own people count; "
            "map a few at a time to see each site's own."
        )
    out = [x for i, part in enumerate(parts) if i not in dropped for x in merged_at.get(i, [part])]
    return out, merged_ids, notes


def register(mcp: MCPServer, app: AppContext) -> None:
    mcp.add_resource(
        TextResource(
            uri=MAP_APP,
            name="map",
            mime_type=APP_MIME_TYPE,
            text=map_page(None),
            # MapLibre starts its workers from blob: URLs and the page inlines its
            # font as a data: URL; hosts build both directives from resourceDomains.
            meta={
                "ui": {
                    "csp": {
                        "connectDomains": [_TILES],
                        "resourceDomains": [_TILES, "blob:", "data:"],
                    }
                }
            },
        )
    )

    @mcp.tool(annotations=QUERY, meta={"ui": {"resourceUri": MAP_APP, "visibility": ["app"]}})
    async def reload_map(file: str) -> CallToolResult:
        """The data of a map `make_map` wrote, for the map page to draw again
        when the chat app replays a result without it, as on reopening a chat."""
        # Any run's maps: a chat reopened after a restart replays an earlier run's file.
        runs = (app.workspace.root / "runs").resolve()
        path = Path(file).resolve()
        if path.parent.name != "maps" or path.parent.parent.parent != runs:
            raise InputError(f"Not a map in {runs}/*/maps: {file}")
        if not path.exists():
            return CallToolResult(content=[], meta={"traveltime-mcp/expired": True})
        prefix = "  const DATA = "
        lines = path.read_text(encoding="utf-8").splitlines()
        line = next((ln for ln in lines if ln.startswith(prefix)), None)
        if line is None:
            raise InputError(f"Not a map make_map wrote: {file}")
        data = json.loads(line.removeprefix(prefix).removesuffix(";"))
        return CallToolResult(content=[], meta={"traveltime-mcp/map": data})

    @mcp.tool(annotations=WRITES_FILES, meta={"ui": {"resourceUri": MAP_APP}})
    @structured(MapOutput)
    async def make_map(
        result_ids: Annotated[
            list[str | MapResult],
            Field(
                description="Stored result ids to draw; any kind. An `isochrone` `table_id` "
                "stands for all its areas."
            ),
        ],
        title: str = "Location map",
        demographic: Annotated[
            Demographic | None,
            Field(
                description=(
                    "Colour each area's cells on a scale of one census field, in place of the flat "
                    "fill. Income is published in fewer countries than the shares; cells without the "
                    "field draw grey."
                )
            ),
        ] = None,
        subtitle: Annotated[
            str | None,
            Field(description=("The line under the title, e.g. the question; else mode, time and timing.")),
        ] = None,
    ) -> Reply:
        """Draw stored result ids on one interactive HTML map, written to the
        run's maps/ directory; returns the file path. Prefer this for any map
        of these results.

        Pass only the ids that answer the question the map is for. Every id
        passed is drawn (the reply names one that can't be), so a leftover
        geocode or catchment looks as deliberate as the results that matter;
        a session's stored ids are a history, not a map.

        Label every result in the user's words and mark the one that answers
        the question: `{"id": "area_…", "label": "Top 20 hexagons for a new
        gym", "role": "answer"}`, `{"id": "pois_…", "label": "PureGym (28)"}`.
        A `rank_cells` result, or scores stored by `combine`, marked the answer
        numbers its top 20 cells, highest figure first (for a figure where
        lower is better, store it negated or leave it unmarked); a points
        file's `rank` column (1–20) numbers its pins.

        Areas draw as cells (a catchment's rings deep to pale outward),
        points as pins with a glyph for their role, routes and coverage links
        as lines; hovering a cell shows what the results store for it.
        `demographic` colours an area's cells by a census field; an area too
        big to read the census for draws in its flat fill, with a note.
        """
        if not result_ids:
            raise InputError("Provide at least one result id.")
        parts: list[tuple[MapResult, Stored | None]] = []
        for given in result_ids:
            part = given if isinstance(given, MapResult) else MapResult(id=given)
            stored = app.store.get(part.id)
            # A table's areas each keep its label and role.
            listed = stored.record.area_ids() if stored and isinstance(stored.record, Table) else None
            parts += (
                [(part.model_copy(update={"id": a}), app.store.get(a)) for a in listed]
                if listed is not None
                else [(part, stored)]
            )
        parts, merged_ids, merges = _merge_crowded(parts)

        canvas = Canvas()
        for _, stored in parts:
            if stored is not None and (scale := stored.record.scale()) is not None:
                canvas.scales.setdefault(scale[0], []).append(scale[1])
        skipped: list[tuple[str, str]] = []
        uncoloured: list[Missing] = []
        # Census-coloured layers, with their areas' labels and their own.
        census: list[tuple[MapLayer, str, str]] = []
        drawn: list[_Drawn] = []
        captions: list[Caption] = []
        summaries: list[str] = []
        for part, stored in parts:
            if stored is None:
                skipped.append((part.id, "not found"))
                continue
            record = stored.record
            before = (len(canvas.layers), len(canvas.markers), len(canvas.lines), len(canvas.shapes))
            canvas.ref, canvas.summary, canvas.role = part.id, stored.summary, part.role
            try:
                record.map_items(canvas, app.store)
            except InputError as exc:
                skipped.append((part.id, f"{record.kind}: {exc}"))
                continue
            if demographic is not None and isinstance(record, Area):
                index = before[0]
                try:
                    rows = await app.data_api().population_cells(list(record.cells), country=record.country)
                except DataApiError as exc:
                    # The area still draws in its flat fill.
                    what = f"`{demographic}` colouring for `{part.id}`"
                    uncoloured.append(Missing(what=what, why=str(exc)))
                else:
                    own = canvas.layers[index]
                    coloured = _census_layer(record, rows, demographic, own)
                    census.append((coloured, own.label, coloured.label))
                    # Named by the field alone until every label is settled.
                    coloured.label = DEMOGRAPHIC_FIELDS[demographic]
                    canvas.layers[index] = coloured
                    # No colour is the area's own any more, so its origins keep the origin red.
                    for m in canvas.markers[before[1] :]:
                        if m.layer == index:
                            m.color, m.layer = colors.ORIGIN, None
            after = (len(canvas.layers), len(canvas.markers), len(canvas.lines), len(canvas.shapes))
            if after == before:
                skipped.append((part.id, f"{record.kind}: nothing to draw"))
                continue
            drawn.append(
                _Drawn(
                    part,
                    MapItem(
                        id=part.id,
                        kind=record.kind,
                        layers=after[0] - before[0],
                        shapes=after[3] - before[3] or None,
                        markers=after[1] - before[1],
                        lines=after[2] - before[2],
                    ),
                    record.places,
                    canvas.layers[before[0] :],
                    canvas.markers[before[1] :],
                    canvas.lines[before[2] :],
                    canvas.shapes[before[3] :],
                )
            )
            captions.append(record.caption())
            summaries.append(stored.summary)
        if not drawn:
            raise InputError("Nothing to map: " + "; ".join(f"{rid} ({why})" for rid, why in skipped))

        layers = canvas.layers
        # One store's rings and nothing else: each ring takes its own step of the time ramp.
        if (
            demographic is None
            and not canvas.shapes
            and len(canvas.hues) == 1
            and len(canvas.ring_steps) == len(layers) > 1
        ):
            for layer, rank, count in canvas.ring_steps:
                layer.color = colors.lone_ring_color(rank, count)
        await _qualify_repeated_labels(app, layers, canvas.layer_origins)
        _qualify_repeated_shapes(canvas.shapes, canvas.shape_bases)
        labelled = Counter(d.part.label for d in drawn if d.part.label)
        answer = [d for d in drawn if d.part.role == "answer"]
        for d in drawn:
            for layer in d.layers:
                layer.role = d.part.role if d.part.role != "context" else None
                layer.outline = d.part.role == "answer"
            if d.part.label:
                _relabel(d.part.label, labelled[d.part.label] > 1, d)
        if census and demographic is not None:
            _census_labels(census, DEMOGRAPHIC_FIELDS[demographic])
        view = extent(
            [x for d in answer for x in d.layers],
            [x for d in answer for x in d.markers],
            [x for d in answer for x in d.lines],
            [x for d in answer for x in d.shapes],
        )
        markers, once = _one_pin_per_place(canvas.markers, drawn)

        app.workspace.maps_dir.mkdir(parents=True, exist_ok=True)
        path = _map_path(app.workspace.maps_dir, title)
        data = map_data(
            layers,
            title=title,
            description=subtitle or _describe(captions, summaries),
            tiles_key=app.config.traveltime_app_id,
            markers=markers,
            lines=canvas.lines,
            shapes=canvas.shapes,
            view=view,
        )
        path.write_text(map_page(data), encoding="utf-8", newline="\n")
        shapes = f"{len(canvas.shapes)} shape(s), " if canvas.shapes else ""
        counts = f"{len(layers)} cell layer(s), {shapes}{len(markers)} marker(s), {len(canvas.lines)} line(s)"
        drawn_ids = list(dict.fromkeys(x for d in drawn for x in merged_ids.get(d.item.id, [d.item.id])))
        output = MapOutput(
            summary=MapSummary(
                map_title=title,
                demographic=demographic,
                cell_layers=len(layers),
                shapes=len(canvas.shapes) or None,
                markers=len(markers),
                lines=len(canvas.lines),
                layers=[layer.name for layer in layers],
            ),
            data=[d.item for d in drawn],
            ids=MapIds(file=str(path), drawn=drawn_ids),
            basis=Basis(notes=[*merges, *once, _FILE_NOTE]),
            missing=[
                *(Missing(what=f"`{rid}`", why=f"skipped — {why}") for rid, why in skipped),
                *(
                    Missing(what=f"part of `{rid}`", why=f"truncated — {why}")
                    for rid, why in canvas.truncated
                ),
                *uncoloured,
            ],
        )
        return Reply(output, [f"Map written to `{path}` ({counts})."], meta={"traveltime-mcp/map": data})
