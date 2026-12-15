"""Place names for the H3 cells a tool prints. A name describes the cell's
centroid, so it locates a cell rather than bounding it."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import h3

from traveltime_mcp.clients.traveltime import TravelTimeClient, TravelTimeRequestError
from traveltime_mcp.core.text import md_cell

# Not blank: a blank cell in a table reads as a value that went missing.
UNNAMED = "(unnamed)"
# Most cells one call names; the rest go out unnamed rather than one lookup each.
MAX_NAMED = 50
_CONCURRENCY = 10
# At this resolution and finer a street names a cell.
_STREET_RESOLUTION = 9
# Components that may lead the name, finest first; a matched building's own
# name and number are left out on purpose.
_LEAD_FINE = ("street", "neighbourhood", "district", "town", "city", "county", "macroregion", "country")
_LEAD_COARSE = _LEAD_FINE[1:]
_CONTEXT = ("town", "city", "county", "macroregion", "country")


def _label(components: Mapping[str, str], streets: bool) -> str:
    """ "<lead>, <context>" from address components, or ""."""
    lead_keys = _LEAD_FINE if streets else _LEAD_COARSE
    parts = {k: md_cell(v) for k, v in components.items()}
    lead = next((parts[k] for k in lead_keys if parts.get(k)), "")
    if not lead:
        return ""
    context = next((parts[k] for k in _CONTEXT if parts.get(k) and parts[k] != lead), "")
    return f"{lead}, {context}" if context else lead


class PlaceNameCache:
    """Key → name, never stale: the key is a cell, or "<cell>:neighbourhood"
    for a fine cell named by its neighbourhood. A cell the geocoder can't name
    is kept as "" so the miss costs one lookup, not one per table."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._names: dict[str, str] | None = None

    def _load(self) -> dict[str, str]:
        if self._names is None:
            try:
                self._names = json.loads(self._path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self._names = {}
        return self._names

    def known(self, keys: Iterable[str]) -> dict[str, str]:
        names = self._load()
        return {k: names[k] for k in keys if k in names}

    def add(self, names: Mapping[str, str]) -> None:
        merged = self._load()
        merged.update(names)
        # Beside the target, so the replace is atomic. A cache that can't be
        # written still works in memory.
        tmp = self._path.with_suffix(".json.tmp")
        try:
            tmp.write_text(json.dumps(merged), encoding="utf-8")
            tmp.replace(self._path)
        except OSError:
            pass


async def name_cells(
    client: TravelTimeClient, cache: PlaceNameCache, cells: Sequence[str], *, streets: bool = True
) -> dict[str, str]:
    """A name for every cell given, `UNNAMED` where there is none or past
    `MAX_NAMED`; without `streets`, a fine cell is named by its neighbourhood.
    A failed lookup costs the row its name, and is not cached."""
    wanted = list(dict.fromkeys(cells))
    street = {c: streets and h3.get_resolution(c) >= _STREET_RESOLUTION for c in wanted}
    # A fine cell named by its neighbourhood is cached apart from its street.
    keys = {
        c: c if street[c] or h3.get_resolution(c) < _STREET_RESOLUTION else f"{c}:neighbourhood"
        for c in wanted
    }
    lookup = wanted[:MAX_NAMED]
    known = cache.known(keys[c] for c in lookup)
    missing = [c for c in lookup if keys[c] not in known]
    if missing:
        semaphore = asyncio.Semaphore(_CONCURRENCY)

        async def one(cell: str) -> str | None:
            async with semaphore:
                try:
                    components = await client.reverse_geocode(*h3.cell_to_latlng(cell))
                except TravelTimeRequestError:
                    return None
            return _label(components, street[cell])

        found = await asyncio.gather(*(one(c) for c in missing))
        fetched = {keys[c]: n for c, n in zip(missing, found, strict=True) if n is not None}
        cache.add(fetched)
        known.update(fetched)
    return {c: known.get(keys[c]) or UNNAMED for c in wanted}


class NameCells(Protocol):
    async def __call__(self, cells: Sequence[str], *, streets: bool = ...) -> dict[str, str]: ...


# Neighbourhood-sized hexagons, about 0.7 km².
PLACE_RESOLUTION = 8
PlaceOrder = Literal["total", "best"]


@dataclass(frozen=True)
class Place:
    """Neighbourhoods under one name (those named alike merge): how many of
    the cells summed, their total, and the cell with the most."""

    name: str
    cells: int
    total: float
    best: str


@dataclass(frozen=True)
class Places:
    """The named places, largest total or best cell first (`by`), and how
    many of all the neighbourhoods were named: a place counts only its named
    ones."""

    places: list[Place]
    named: int
    neighbourhoods: int
    by: PlaceOrder

    def scope(self) -> str:
        """Said beside the list when naming left neighbourhoods out."""
        if self.neighbourhoods <= self.named:
            return ""
        which = "largest" if self.by == "total" else "best-scoring"
        return f" (the {self.named} {which} of {self.neighbourhoods:,} neighbourhoods named)"


async def busiest_places(
    name_cells: NameCells,
    values: Mapping[str, float],
    *,
    by: PlaceOrder = "total",
) -> Places:
    """`values` (cell → people, say) rolled up by neighbourhood; the
    `MAX_NAMED` with the largest total, or best cell, are named with
    `name_cells`. A neighbourhood is named from its best cell, not its centre,
    which may lie across a boundary. Cells at 0 or below are left out."""
    hoods: dict[str, list[str]] = {}
    for cell, value in values.items():
        if value > 0:
            fine = h3.get_resolution(cell) > PLACE_RESOLUTION
            hoods.setdefault(h3.cell_to_parent(cell, PLACE_RESOLUTION) if fine else cell, []).append(cell)
    rollup = sum if by == "total" else max
    first = sorted(hoods.items(), key=lambda hood: -rollup(values[c] for c in hood[1]))[:MAX_NAMED]
    bests = {hood: max(cells, key=values.__getitem__) for hood, cells in first}
    names = await name_cells(list(bests.values()), streets=False)
    merged: dict[str, Place] = {}
    for hood, cells in first:
        name = names.get(bests[hood]) or UNNAMED
        # Unnamed neighbourhoods share no place, only a missing name.
        key = hood if name == UNNAMED else name
        place = Place(name, len(cells), sum(values[c] for c in cells), bests[hood])
        if (seen := merged.get(key)) is not None:
            best = max(seen.best, place.best, key=values.__getitem__)
            place = Place(name, place.cells + seen.cells, place.total + seen.total, best)
        merged[key] = place
    order = (lambda p: -p.total) if by == "total" else (lambda p: -values[p.best])
    return Places(sorted(merged.values(), key=order), len(first), len(hoods), by)
