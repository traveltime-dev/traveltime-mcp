"""Pure geometry / H3 helpers. No I/O.

H3 v4 API only (`latlng_to_cell`, `cell_to_boundary`, `cell_to_latlng`).
"""

from __future__ import annotations

from dataclasses import dataclass

import h3


def validate_lat_lng(lat: float, lng: float, *, what: str = "point") -> str | None:
    """The reason this coordinate is out of range, or None if it is fine.

    Checked before the Data API sees it, so the caller gets this reason
    rather than a validation error list.
    """
    for label, value, limit in (("latitude", lat, 90), ("longitude", lng, 180)):
        if not -limit <= value <= limit:
            return (
                f"{what} {label} {value} is out of range (-{limit}..{limit}) — "
                "coordinates are lat first, then lng."
            )
    return None


@dataclass(frozen=True)
class Band:
    """One doughnut ring of a catchment: cells with lower < mean <= upper."""

    lower_minutes: int
    upper_minutes: int
    cells: dict[str, int]  # h3 id -> mean travel seconds

    @property
    def label(self) -> str:
        return f"{self.lower_minutes}–{self.upper_minutes} min"


def partition_bands(cells: dict[str, int], bands_minutes: list[int]) -> list[Band]:
    """Split reachable cells into disjoint concentric rings (doughnuts).

    `bands_minutes` is an ascending list of upper bounds in minutes, e.g.
    ``[20, 40]`` yields an inner 0–20 disc and a 20–40 ring. Each cell lands in
    the first band whose upper bound its mean travel time fits under.
    """
    if not bands_minutes or sorted(bands_minutes) != bands_minutes:
        raise ValueError("bands_minutes must be a non-empty ascending list")
    thresholds_s = [m * 60 for m in bands_minutes]
    bucketed: list[dict[str, int]] = [{} for _ in bands_minutes]
    for h, secs in cells.items():
        for b, upper_s in enumerate(thresholds_s):
            if secs <= upper_s:
                bucketed[b][h] = secs
                break
        else:
            bucketed[-1][h] = secs
    bands: list[Band] = []
    for b, upper in enumerate(bands_minutes):
        lower = bands_minutes[b - 1] if b > 0 else 0
        bands.append(Band(lower_minutes=lower, upper_minutes=upper, cells=bucketed[b]))
    return bands


def cell_centre(h3_id: str) -> tuple[float, float]:
    """A cell's centre as plain floats (lat, lng)."""
    lat, lng = h3.cell_to_latlng(h3_id)
    return float(lat), float(lng)


def cells_bounds(cells: list[str]) -> list[float] | None:
    """[west, south, east, north] covering the cell centroids, or None."""
    if not cells:
        return None
    w, s, e, n = 180.0, 90.0, -180.0, -90.0
    for h in cells:
        lat, lng = h3.cell_to_latlng(h)
        w, e = min(w, lng), max(e, lng)
        s, n = min(s, lat), max(n, lat)
    return [w, s, e, n]
