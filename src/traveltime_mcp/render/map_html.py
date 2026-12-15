"""Render stored results into one interactive HTML map.

Four primitive layer types compose any result: filled H3 cells (catchments,
territories, meet candidates, area-search heat), polygon shapes (TravelTime
isochrones and isodistances), point markers (origins, stores, meet points,
network members/facilities) and polylines (route legs, coverage links).
`make_map` maps each stored kind onto these.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field
from datetime import date
from html import escape
from pathlib import Path
from typing import Any, Literal

import h3

from traveltime_mcp.core.geo import cells_bounds
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.shapes import bounds as shape_bounds
from traveltime_mcp.render.colors import (
    EDGE_STYLES,
    NO_DATA,
    PIN_SET,
    TIME_RAMP,
    category_color,
    category_edge,
    flatten,
)

# What a layer's cell values mean, which is how the hover card words them:
# travel time in seconds (shown as minutes), a share (0–1, shown as a
# percentage) or a plain number with this unit after it.
SECONDS = "seconds"
SHARE = "share"

# The pin glyphs template.html draws, one per thing a pin can stand for.
ICONS = (
    "pin",
    "origin",
    "store",
    "proposed",
    "competitor",
    "destination",
    "person",
    "poi",
    "fair",
    "central",
    "route-start",
    "route-end",
    "rail",
    "bus",
    "metro",
    "tram",
    "ferry",
)

# Line coordinates to 5 decimal places, about a metre.
_PLACES = 5


@dataclass
class MapLayer:
    """A filled H3-cell layer in one colour.

    `edge` picks the line style its outline takes where layers overlap: an
    index into EDGE_STYLES. `unit` says what the cell values are, for the
    hover card (None shows no value: a study region's placeholder zeros).
    `shade` asks for near-to-far shading by travel time, which the map only
    draws where no areas overlap. `population` and `notes` are per-cell
    extras the stored result carries, shown on hover. `opacity` quietens a
    layer that is background to the rest (the gap nobody covers). A
    `boundary` (a district, a county) draws as its outline over a faint
    fill, never as solid cells. `people` is the area's own population, for
    its legend row, and `people_basis` what it was counted on: totals add
    only like for like. A caller's `role` sets a layer's weight over its own:
    an `answer` fills firmer than the rest (a shaded one already draws at full
    strength) and counts in the total unless it is a boundary, a `background`
    quieter and never; a background draws flat, since shading carries its
    strength in each cell's colour. `outline` edges a layer whether or
    not areas overlap. A `heading` (the caller's name for a result that
    draws several rows) is said once above its rows in the legend."""

    label: str
    color: str
    cells: Mapping[str, float | None]  # h3 id -> value (seconds, reach count, score, …)
    edge: int = 0
    unit: str | None = None
    shade: bool = False
    population: dict[str, int] | None = None
    notes: dict[str, str] | None = None
    opacity: float | None = None  # a quieter fill than the map's default
    boundary: bool = False
    people: int | None = None
    people_basis: str | None = None
    role: Literal["answer", "background"] | None = None
    outline: bool = False
    # Colours each cell along these stops, low to high, on one scale shared by
    # every layer with a ramp, whether or not areas overlap; a cell with no
    # value draws NO_DATA grey.
    ramp: list[str] | None = None
    heading: str | None = None

    @property
    def name(self) -> str:
        """Its label with its heading, where a row stands alone."""
        return f"{self.heading}: {self.label}" if self.heading else self.label


# A ramp's fill alpha (template.html's default for `alpha`).
_RAMP_ALPHA = 0.72

# A role's fill, over areas that overlap and areas that don't: the page's own
# defaults are 0.3 and 0.65 (template.html's `baseOpacity`).
_ROLE_OPACITY = {"answer": (0.6, 0.8), "background": (0.15, 0.35)}


@dataclass
class Marker:
    """A pin. `label` names this one pin in its popup; `role` is what it stands
    for on the map, and is what the legend lists — one row per role, however
    many pins share it. Defaults to the label, for the one-pin-per-role cases.
    `icon` is the glyph it wears (one of ICONS), the same in its legend row.

    A pin that stands for one fill layer (a catchment's origin, a territory's
    store) names that layer's index in `layer`: it wears the layer's colour,
    the layer's legend row explains it, and hiding the layer hides the pin."""

    lat: float
    lng: float
    color: str
    label: str
    role: str | None = None
    layer: int | None = None
    icon: str = "pin"
    # The index of the polygon shape this pin stands for, as `layer` is for
    # a fill layer.
    shape: int | None = None
    source: str | None = None  # what the pin is (`point_files.SOURCE`); not drawn
    number: int | None = None  # a ranked pin's place, drawn in place of its glyph
    detail: str | None = None  # said after the role in a merged pin's "also:" note
    network: str | None = None  # the coverage network it is a store of
    brand: str | None = None  # the brand a brand search found it as

    @property
    def legend_role(self) -> str:
        return self.role or self.label

    @classmethod
    def at(
        cls, point: Point, color: str, *, role: str, icon: str, label: str | None = None, **kw: Any
    ) -> Marker:
        """A pin on `point`, labelled by its name or id unless `label` is given."""
        label = (point.name or point.id or "") if label is None else label
        return cls(point.lat, point.lng, color, label, role=role, icon=icon, source=point.source, **kw)


@dataclass
class MapShape:
    """A polygon (a GeoJSON Polygon or MultiPolygon, [lng, lat]) in one
    colour, filled see-through and edged in `edge`'s line style."""

    label: str
    color: str
    geometry: dict[str, Any]
    edge: int = 0


@dataclass
class MapLine:
    """A polyline (route leg, coverage link) as [lat, lng] vertices."""

    coords: list[tuple[float, float]]
    color: str
    label: str
    width: float = 3.0


Role = Literal["answer", "context", "background"]


@dataclass
class Canvas:
    """A map being composed from stored results, one at a time: what is drawn
    so far, the palettes handed out in turn, and the scales results share.
    `ref`, `summary` and `role` are the result being drawn."""

    layers: list[MapLayer] = field(default_factory=list)
    markers: list[Marker] = field(default_factory=list)
    lines: list[MapLine] = field(default_factory=list)
    shapes: list[MapShape] = field(default_factory=list)
    # A scale's steps among every result passed: one catchment's rings, one
    # isochrone's bands. Filled before anything is drawn.
    scales: dict[Hashable, list[int]] = field(default_factory=dict)
    # The hue (and edge) each scale took when its first step was drawn.
    hues: dict[Hashable, tuple[str, int]] = field(default_factory=dict)
    # Each ring's layer and its (rank, count) on its scale.
    ring_steps: list[tuple[MapLayer, int, int]] = field(default_factory=list)
    # Each shape's timing in words, which tells apart shapes of one label.
    shape_bases: list[str | None] = field(default_factory=list)
    # A layer index → the one origin that can name that layer's catchment.
    layer_origins: dict[int, Point] = field(default_factory=dict)
    # A brand, casefolded → its spelling and pin colour.
    brands: dict[str, tuple[str, str]] = field(default_factory=dict)
    # (result id, what was left off) for each result drawn in part.
    truncated: list[tuple[str, str]] = field(default_factory=list)
    ref: str = ""
    summary: str = ""
    role: Role = "context"
    _fills: int = 0
    _pins: int = 0

    def fill(self) -> tuple[str, int]:
        """The next palette colour and its edge style."""
        color, edge = category_color(self._fills), category_edge(self._fills)
        self._fills += 1
        return color, edge

    def pin(self) -> str:
        """The next pin colour."""
        color = PIN_SET[self._pins % len(PIN_SET)]
        self._pins += 1
        return color

    def step(self, key: Hashable, value: int) -> tuple[int, int]:
        """`value`'s rank on its scale, and how many steps the scale has."""
        steps = sorted(set(self.scales[key]))
        return steps.index(value), len(steps)

    def cut(self, why: str) -> None:
        self.truncated.append((self.ref, why))


def _cell_row(h: str, layer: MapLayer, index: int) -> list[Any]:
    """[h3, layer, value, pop?, note?]: the page rebuilds the hexagon from the
    id with h3-js, a tenth of the bytes of its polygon. Colour, label and unit
    live once on the layer (DATA.layers), not on each of 50k cells."""
    row = [
        h,
        index,
        layer.cells[h],
        (layer.population or {}).get(h),
        (layer.notes or {}).get(h),
    ]
    while len(row) > 3 and row[-1] is None:
        row.pop()
    return row


def _outline_feature(layer: MapLayer, index: int) -> dict[str, Any] | None:
    """One layer's cells dissolved into the edge of the area they cover.

    Where layers overlap, a fill can only say which colour is on top; the
    edge says where each area stops, through whatever is drawn over it. Cells
    of mixed resolutions can't be dissolved, and such a layer goes without."""
    try:
        shape = h3.cells_to_h3shape(list(layer.cells))
    except (h3.H3BaseException, ValueError):
        return None
    return {
        "type": "Feature",
        "geometry": shape.__geo_interface__,
        "properties": {
            "color": layer.color,
            "label": layer.name,
            "layer": index,
            "dash": layer.edge % len(EDGE_STYLES),
        },
    }


def _overlapping(layers: list[MapLayer]) -> bool:
    seen: set[str] = set()
    for layer in layers:
        if not seen.isdisjoint(layer.cells):
            return True
        seen.update(layer.cells)
    return False


def _line_feature(line: MapLine, row: int) -> dict[str, Any]:
    return {
        "type": "Feature",
        "geometry": {
            "type": "LineString",
            "coordinates": [[round(lng, _PLACES), round(lat, _PLACES)] for lat, lng in line.coords],
        },
        "properties": {
            "color": line.color,
            "label": line.label,
            "width": line.width,
            "row": row,
        },
    }


def _shape_feature(shape: MapShape, row: int) -> dict[str, Any]:
    return {
        "type": "Feature",
        "geometry": shape.geometry,
        "properties": {
            "color": shape.color,
            "label": shape.label,
            "row": row,
            "dash": shape.edge % len(EDGE_STYLES),
        },
    }


def _corners(geometry: dict[str, Any]) -> list[tuple[float, float]]:
    """A shape's bounding box as two (lat, lng) points, for fitting the view."""
    box = shape_bounds(geometry)
    return [(box[1], box[0]), (box[3], box[2])] if box else []


def _bounds(cells: list[str], points: list[tuple[float, float]]) -> list[float] | None:
    """[west, south, east, north] over cell centroids and (lat, lng) points."""
    bounds = cells_bounds(cells)
    if points:
        lats = [p[0] for p in points]
        lngs = [p[1] for p in points]
        mb = [min(lngs), min(lats), max(lngs), max(lats)]
        bounds = (
            [min(bounds[0], mb[0]), min(bounds[1], mb[1]), max(bounds[2], mb[2]), max(bounds[3], mb[3])]
            if bounds
            else mb
        )
    return bounds


def extent(
    layers: list[MapLayer], markers: list[Marker], lines: list[MapLine], shapes: list[MapShape]
) -> list[float] | None:
    """[west, south, east, north] over everything given, or None for nothing."""
    return _bounds(
        [h for layer in layers for h in layer.cells],
        [(m.lat, m.lng) for m in markers]
        + [pt for ln in lines for pt in ln.coords]
        + [corner for shape in shapes for corner in _corners(shape.geometry)],
    )


def _shade_range(layer: MapLayer) -> list[float] | None:
    """The near and far travel times a shaded layer spans, or None when it
    has nothing to shade across."""
    if layer.unit != SECONDS:
        return None
    times = [v for v in layer.cells.values() if v is not None]
    if not times or min(times) == max(times):
        return None
    return [min(times), max(times)]


def map_data(
    layers: list[MapLayer],
    *,
    title: str,
    tiles_key: str | None,
    markers: list[Marker] | None = None,
    lines: list[MapLine] | None = None,
    shapes: list[MapShape] | None = None,
    description: str | None = None,
    view: list[float] | None = None,
) -> dict[str, Any]:
    """What the map page draws. `view` is the [west, south, east, north] the
    map opens on and returns to; everything drawn when not given."""
    markers = markers or []
    lines = lines or []
    shapes = shapes or []
    for m in markers:
        if m.icon not in ICONS:
            raise ValueError(f"unknown marker icon {m.icon!r}")

    # Territories and site-count bands tile the map without overlapping, and
    # keep their solid fills. Catchments of neighbouring sites overlap, and
    # a solid fill there hides every area under the top one: those draw
    # see-through, each edged in its own colour. Shading by travel time
    # would muddy the stacked fills further, so only a map with no overlap
    # shades.
    overlap = _overlapping(layers)
    cell_rows = [_cell_row(h, layer, i) for i, layer in enumerate(layers) for h in layer.cells]
    outline_features = [
        f
        for i, layer in enumerate(layers)
        if (overlap or layer.boundary or layer.outline) and (f := _outline_feature(layer, i))
    ]
    ramped = [v for layer in layers if layer.ramp for v in layer.cells.values() if v is not None]
    ramp_span = [min(ramped), max(ramped)] if len(set(ramped)) > 1 else None
    layer_data = []
    for layer in layers:
        entry: dict[str, Any] = {"color": layer.color, "label": layer.name, "unit": layer.unit}
        if layer.role and not layer.boundary:
            entry["opacity"] = _ROLE_OPACITY[layer.role][0 if overlap else 1]
        elif layer.opacity is not None:
            entry["opacity"] = layer.opacity
        if layer.boundary:
            entry["boundary"] = True
        if layer.ramp:
            # Where areas overlap, a shared cell is drawn once per area: opaque
            # stops keep it the colour its value has on the bar, at the cost
            # of covering the basemap and any area drawn beneath it.
            if overlap:
                entry["alpha"] = 1
            stops = [flatten(c, _RAMP_ALPHA) for c in layer.ramp] if overlap else layer.ramp
            if ramp_span:
                entry["shade"], entry["ramp"] = ramp_span, stops
            if None in layer.cells.values():
                entry["missing"] = flatten(NO_DATA, _RAMP_ALPHA) if overlap else NO_DATA
        elif not overlap and layer.shade and layer.role != "background" and (span := _shade_range(layer)):
            entry["shade"] = span
        layer_data.append(entry)
    # With one area on the map, hue has nothing to tell apart, so the whole
    # colour scale can go to travel time; several areas keep their own hues
    # and shade by strength instead.
    if len(layer_data) == 1 and "shade" in layer_data[0] and "ramp" not in layer_data[0]:
        layer_data[0]["ramp"] = TIME_RAMP

    # One legend row per thing on the map: a fill row per colour and label
    # (a catchment's rings share neither, a repeated label does), a line row
    # per route or link style, a pin row per role. Each row knows what it
    # covers — the layers, lines or pins its toggle hides and its focus zooms to.
    legend: list[dict[str, Any]] = []
    rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    for i, layer in enumerate(layers):
        key = ("area", layer.color, layer.name)
        if key in rows:
            rows[key]["layers"].append(i)
            if "missing" in layer_data[i]:
                rows[key]["missing"] = layer_data[i]["missing"]
            continue
        row: dict[str, Any] = {
            "kind": "area",
            "color": layer.color,
            "label": layer.label,
            "layers": [i],
        }
        rows[key] = row
        if layer.heading:
            row["heading"], row["name"] = layer.heading, layer.name
        if overlap or layer.boundary:
            row["edge"] = EDGE_STYLES[layer.edge % len(EDGE_STYLES)]
        if "shade" in layer_data[i]:
            row["shade"] = layer_data[i]["shade"]
            row["unit"] = layer.unit
        if "missing" in layer_data[i]:
            row["missing"] = layer_data[i]["missing"]
        if "ramp" in layer_data[i]:
            row["ramp"] = layer_data[i]["ramp"]
        legend.append(row)
    # Each area row's figures: its cells, and its people where it is one
    # layer that counted them (a repeated label's layers may share cells).
    for row in legend:
        row["cells"] = len({h for i in row["layers"] for h in layers[i].cells})
        if len(row["layers"]) == 1 and layers[row["layers"][0]].people is not None:
            row["people"] = layers[row["layers"][0]].people
    shape_rows: list[int] = []
    for shape in shapes:
        key = ("shape", shape.color, shape.label)
        if key not in rows:
            rows[key] = {
                "kind": "shape",
                "color": shape.color,
                "label": shape.label,
                "edge": EDGE_STYLES[shape.edge % len(EDGE_STYLES)],
                "shapes": [],
            }
            legend.append(rows[key])
        rows[key]["shapes"].append(len(shape_rows))
        shape_rows.append(legend.index(rows[key]))
    line_rows: list[int] = []
    for ln in lines:
        key = ("line", ln.color, ln.label)
        if key not in rows:
            rows[key] = {"kind": "line", "color": ln.color, "label": ln.label, "count": 0}
            legend.append(rows[key])
        rows[key]["count"] += 1
        line_rows.append(legend.index(rows[key]))
    area_row = {i: legend.index(r) for r in legend if r["kind"] == "area" for i in r["layers"]}
    marker_rows: list[int] = []
    for m in markers:
        if m.layer is not None:
            marker_rows.append(area_row[m.layer])
            continue
        if m.shape is not None:
            marker_rows.append(shape_rows[m.shape])
            continue
        key = ("pin", m.color, m.legend_role)
        if key not in rows:
            rows[key] = {
                "kind": "pin",
                "color": m.color,
                "label": m.legend_role,
                "icon": m.icon,
                "count": 0,
            }
            legend.append(rows[key])
        rows[key]["count"] += 1
        marker_rows.append(legend.index(rows[key]))

    # Each row's extent, for focus to zoom to: its cells and its own pins.
    for r, row in enumerate(legend):
        cells = [h for i in row.get("layers", []) for h in layers[i].cells]
        points = [(m.lat, m.lng) for m, mr in zip(markers, marker_rows, strict=True) if mr == r]
        points += [pt for ln, lr in zip(lines, line_rows, strict=True) if lr == r for pt in ln.coords]
        points += [corner for i in row.get("shapes", []) for corner in _corners(shapes[i].geometry)]
        row["bounds"] = _bounds(cells, points)

    bounds = view or extent(layers, markers, lines, shapes) or [-0.5, 51.3, 0.3, 51.7]

    # Several areas that counted their people get a total that counts a
    # shared cell once, leaving out the ground under them (a gap, a boundary).
    # Their people add up only where no cell is shared and all were counted
    # alike. Cells of two sizes can share ground under different ids, so
    # those get no total.
    total = None
    found = [
        layer
        for layer in layers
        if not layer.boundary and (layer.role == "answer" or (not layer.role and layer.opacity is None))
    ]
    if (
        len(found) > 1
        and all(layer.people is not None for layer in found)
        and len({h3.get_resolution(h) for layer in found for h in layer.cells}) == 1
    ):
        total = {"cells": len({h for layer in found for h in layer.cells})}
        if not _overlapping(found) and len({layer.people_basis for layer in found}) == 1:
            total["people"] = sum(layer.people or 0 for layer in found)

    today = date.today()
    return {
        "title": title,
        "description": description or "",
        "made": f"{today.day} {today:%b %Y}",
        # Read by template.html's transformRequest for the basemap tiles.
        "ttKey": tiles_key or "",
        "style": "https://tiles.traveltimeapp.com/styles/traveltime-light/style.json",
        "bounds": bounds,
        "layers": layer_data,
        "cells": cell_rows,
        "overlap": overlap,
        "outlines": {"type": "FeatureCollection", "features": outline_features},
        "lines": {
            "type": "FeatureCollection",
            "features": [_line_feature(ln, r) for ln, r in zip(lines, line_rows, strict=True)],
        },
        "shapes": {
            "type": "FeatureCollection",
            "features": [_shape_feature(sh, r) for sh, r in zip(shapes, shape_rows, strict=True)],
        },
        "markers": [
            {
                "lat": m.lat,
                "lng": m.lng,
                "color": m.color,
                "label": m.label,
                "layer": m.layer,
                "icon": m.icon,
                "row": r,
                "number": m.number,
            }
            for m, r in zip(markers, marker_rows, strict=True)
        ],
        "legend": legend,
        "total": total,
    }


def map_page(data: dict[str, Any] | None) -> str:
    """The self-contained map page. With no `data` it is the MCP App page,
    which waits for the host to hand it a `make_map` result."""
    here = Path(__file__).parent
    html = (
        (here / "template.html")
        .read_text(encoding="utf-8")
        .replace("__MAPLIBRE_CSS__", (here / "maplibre-gl.css").read_text(encoding="utf-8"))
        .replace("__MAPLIBRE_JS__", (here / "maplibre-gl.js").read_text(encoding="utf-8"))
        .replace("__H3_JS__", (here / "h3-js.js").read_text(encoding="utf-8"))
        .replace("__FONT__", base64.b64encode((here / "space-grotesk.woff2").read_bytes()).decode())
    )
    # Escape the <title> text. In the inline JSON every "<" becomes \u003c:
    # "</" would close the <script> block, and "<!--<script" would stop the
    # template's own </script> from closing it, swallowing the rest of the page.
    return html.replace("__TITLE__", escape(data["title"] if data else "Location map")).replace(
        "__DATA__", json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    )
