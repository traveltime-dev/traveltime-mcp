"""Polygon isochrones as GeoJSON, and the figures a shape carries. No I/O.

A shape is presentation, not analysis: every data layer is indexed on H3, so
nothing here joins population or anything else to a polygon. These helpers
only turn the API's rings into GeoJSON and describe the result (its area, its
parts, how heavy it is to draw).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Protocol

import h3

from traveltime_mcp.errors import InputError

# Mean Earth radius (IUGG), for the spherical area below.
_EARTH_RADIUS_M = 6_371_008.8
# Coordinates to 6 decimal places (about 10 cm): finer than any polygon the
# API draws, and a 5,000-vertex shape stays a manageable file.
_PLACES = 6


class Rings(Protocol):
    """A polygon as (lat, lng) rings — the API's shell and holes."""

    @property
    def shell(self) -> Sequence[tuple[float, float]]: ...

    @property
    def holes(self) -> Sequence[Sequence[tuple[float, float]]]: ...


def _closed(ring: Sequence[tuple[float, float]]) -> list[list[float]]:
    """A GeoJSON linear ring: [lng, lat] pairs, first repeated last."""
    coords = [[round(lng, _PLACES), round(lat, _PLACES)] for lat, lng in ring]
    if coords and coords[0] != coords[-1]:
        coords.append(coords[0])
    return coords


def to_multipolygon(shapes: Iterable[Rings], *, no_holes: bool = False) -> dict[str, Any]:
    """The shapes as one GeoJSON MultiPolygon. `no_holes` fills every hole —
    what the API's own no-holes output does, done here so it works on every
    endpoint and combination."""
    polygons = [[_closed(s.shell), *([] if no_holes else [_closed(h) for h in s.holes])] for s in shapes]
    return {"type": "MultiPolygon", "coordinates": polygons}


def _ring_area_m2(ring: Sequence[Sequence[float]]) -> float:
    """A closed [lng, lat] ring's area on the sphere (the Chamberlain–Duquette
    approximation, well within a percent at city-to-region scale)."""
    total = 0.0
    for (lng1, lat1), (lng2, lat2) in pairwise(ring):
        total += math.radians(lng2 - lng1) * (2 + math.sin(math.radians(lat1)) + math.sin(math.radians(lat2)))
    return abs(total) * _EARTH_RADIUS_M**2 / 2


def area_km2(geometry: dict[str, Any]) -> float:
    """A MultiPolygon's area in km², holes taken out."""
    m2 = 0.0
    for polygon in geometry.get("coordinates") or []:
        if polygon:
            m2 += _ring_area_m2(polygon[0]) - sum(_ring_area_m2(h) for h in polygon[1:])
    return m2 / 1_000_000


def parts(geometry: dict[str, Any]) -> int:
    """How many separate polygons the shape is made of."""
    return len(geometry.get("coordinates") or [])


def holes(geometry: dict[str, Any]) -> int:
    return sum(max(len(p) - 1, 0) for p in geometry.get("coordinates") or [])


def vertices(geometry: dict[str, Any]) -> int:
    return sum(len(ring) for p in geometry.get("coordinates") or [] for ring in p)


def bounds(geometry: dict[str, Any]) -> list[float] | None:
    """[west, south, east, north] over the shells, or None for an empty shape."""
    points = [pt for p in geometry.get("coordinates") or [] if p for pt in p[0]]
    if not points:
        return None
    lngs = [pt[0] for pt in points]
    lats = [pt[1] for pt in points]
    return [min(lngs), min(lats), max(lngs), max(lats)]


@dataclass(frozen=True)
class Boundary:
    """The polygons of a GeoJSON document as one MultiPolygon, and how many
    features were not polygons."""

    geometry: dict[str, Any]
    polygons: int
    skipped: int


def read_boundary(doc: Any, *, name: str) -> Boundary:
    """A GeoJSON document's Polygon and MultiPolygon geometries as one
    MultiPolygon of [lng, lat] points (an altitude, which GeoJSON allows,
    dropped). Refuses a document `name` that holds no polygon, or one whose
    rings don't parse."""

    def members(value: Any) -> list[Any]:
        return value if isinstance(value, list) else []

    kind = doc.get("type") if isinstance(doc, dict) else None
    if kind == "FeatureCollection":
        features = members(doc.get("features"))
        geometries = [f.get("geometry") if isinstance(f, dict) else None for f in features]
    elif kind == "Feature":
        geometries = [doc.get("geometry")]
    else:
        geometries = [doc]
    # A GeometryCollection's members are read as features of their own.
    geometries = [
        m
        for g in geometries
        for m in (
            members(g.get("geometries"))
            if isinstance(g, dict) and g.get("type") == "GeometryCollection"
            else [g]
        )
    ]
    polygons: list[Any] = []
    skipped = 0
    for g in geometries:
        kind = g.get("type") if isinstance(g, dict) else None
        coords = g.get("coordinates") if isinstance(g, dict) else None
        found = [coords] if kind == "Polygon" else coords if kind == "MultiPolygon" else None
        if not isinstance(found, list):
            skipped += 1
            continue
        kept = [p for p in found if isinstance(p, list) and p and isinstance(p[0], list) and p[0]]
        skipped += len(found) - len(kept)
        polygons += kept
    if not polygons:
        raise InputError(
            f"{name} has no Polygon or MultiPolygon (points and lines don't count): pass a file of areas."
        )
    malformed = InputError(
        f"{name} has a polygon with malformed coordinates: each ring is at least three "
        "[longitude, latitude] points."
    )
    try:
        flat = [[[(float(pt[0]), float(pt[1])) for pt in ring] for ring in p] for p in polygons]
    except (TypeError, IndexError, KeyError, ValueError):
        raise malformed from None
    if any(len(set(ring)) < 3 for p in flat for ring in p):
        raise malformed
    if off := next(
        (pt for p in flat for ring in p for pt in ring if not (-180 <= pt[0] <= 180 and -90 <= pt[1] <= 90)),
        None,
    ):
        raise InputError(
            f"{name} has a coordinate off the globe ({off[0]}, {off[1]}): GeoJSON is "
            "longitude, latitude in degrees (WGS84); a projected grid such as British "
            "National Grid needs converting first."
        )
    return Boundary({"type": "MultiPolygon", "coordinates": flat}, len(flat), skipped)


class TooManyCells(ValueError):
    """A polygon too large to fill; the message gives the count."""


# The grid a fill is sized on first: each res-6 cell holds 7**3 res-9 cells,
# and a country-sized polygon is only thousands of them, so a fill too large
# to hold is refused before it is built, whatever the rings (a hole outside
# its shell, a figure-eight) do to an area sum.
_SIZING_RES = 6


def polygon_cells(geometry: dict[str, Any], resolution: int, *, max_cells: int) -> list[str]:
    """The distinct H3 cells at `resolution` whose centres fall inside a
    GeoJSON MultiPolygon — the nearest a cell grid comes to the boundary, so
    it is approximate at the edge. Raises `TooManyCells` past `max_cells`
    (sized on a coarse grid first, then counted), and `ValueError` for a
    polygon h3 can't fill."""
    try:
        if resolution > _SIZING_RES:
            coarse = len(set(h3.geo_to_cells(geometry, _SIZING_RES)))
            estimate = coarse * 7 ** (resolution - _SIZING_RES)
            if estimate > 2 * max_cells:
                raise TooManyCells(
                    f"about {estimate:,} cells at resolution {resolution}, past the "
                    f"{max_cells:,} an area holds"
                )
        cells = list(dict.fromkeys(h3.geo_to_cells(geometry, resolution)))
    except TooManyCells:
        raise
    except (h3.H3BaseException, ValueError, TypeError) as exc:
        raise ValueError(str(exc) or type(exc).__name__) from None
    if len(cells) > max_cells:
        raise TooManyCells(
            f"{len(cells):,} cells at resolution {resolution}, past the {max_cells:,} an area holds"
        )
    return cells
