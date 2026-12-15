"""Naming H3 cells from reverse geocoding: the name suits the cell's
resolution, an unnameable cell still renders, a name is fetched once, and
populated cells roll up into named places."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import h3
import pytest

from traveltime_mcp.clients.traveltime import TravelTimeRequestError
from traveltime_mcp.core.text import md_cell
from traveltime_mcp.engine.place_names import (
    MAX_NAMED,
    UNNAMED,
    PlaceNameCache,
    busiest_places,
    name_cells,
)

PARENT = h3.latlng_to_cell(51.5127, -0.0779, 7)
CELL = h3.latlng_to_cell(51.5127, -0.0779, 9)
# What /v4/geocoding/reverse answers there: the nearest address, finest first.
ALDGATE = {
    "house_number": "80",
    "street": "Fenchurch Street",
    "neighbourhood": "Leadenhall Market",
    "city": "City of London",
    "macroregion": "England",
    "country": "United Kingdom",
}


class Geocoder:
    """Answers fixed components, failing at `fail_at` (everywhere when empty
    and `fail` is set), and counts what it was asked."""

    def __init__(
        self,
        components: dict[str, str] = ALDGATE,
        *,
        fail: bool = False,
        fail_at: tuple[tuple[float, float], ...] = (),
    ) -> None:
        self.components, self.fail, self.fail_at = components, fail, set(fail_at)
        self.asked: list[tuple[float, float]] = []

    async def reverse_geocode(self, lat: float, lng: float) -> dict[str, str]:
        self.asked.append((lat, lng))
        if self.fail and (not self.fail_at or (lat, lng) in self.fail_at):
            raise TravelTimeRequestError("429")
        return dict(self.components)


async def named(geocoder: Any, cells: list[str], path: Path) -> dict[str, str]:
    return await name_cells(geocoder, PlaceNameCache(path), cells)


@pytest.mark.parametrize(
    ("cell", "components", "name"),
    [
        # A res-7 cell spans a neighbourhood: one street inside it would misname it.
        (PARENT, ALDGATE, "Leadenhall Market, City of London"),
        (CELL, ALDGATE, "Fenchurch Street, City of London"),
        (
            h3.latlng_to_cell(23.4162, 12.8666, 7),
            {"macroregion": "Murzuq", "country": "Libya"},
            "Murzuq, Libya",
        ),
        # Open water has no address, and a blank would read as a value gone missing.
        (h3.latlng_to_cell(54.5, 2.5, 9), {}, UNNAMED),
    ],
)
async def test_a_cell_is_named_to_suit_its_resolution(tmp_path, cell, components, name):
    assert (await named(Geocoder(components), [cell], tmp_path / "p.json"))[cell] == name


async def test_a_fine_cell_named_as_a_place_takes_its_neighbourhood_cached_apart(tmp_path):
    path, geocoder = tmp_path / "p.json", Geocoder()
    cache = PlaceNameCache(path)
    for _ in range(2):
        assert (await name_cells(geocoder, cache, [CELL], streets=False))[CELL] == (
            "Leadenhall Market, City of London"
        )
        assert (await name_cells(geocoder, cache, [CELL]))[CELL] == "Fenchurch Street, City of London"
    assert len(geocoder.asked) == 2


async def test_a_failed_lookup_costs_the_row_its_name_and_is_not_cached(tmp_path):
    path = tmp_path / "p.json"
    neighbour = h3.grid_ring(CELL, 1)[0]
    found = await named(Geocoder(fail=True, fail_at=(h3.cell_to_latlng(neighbour),)), [CELL, neighbour], path)
    assert found == {CELL: "Fenchurch Street, City of London", neighbour: UNNAMED}
    assert PlaceNameCache(path).known([CELL, neighbour]) == {CELL: "Fenchurch Street, City of London"}


@pytest.mark.parametrize("components", [ALDGATE, {}])
async def test_a_cell_is_geocoded_once_and_the_cache_outlives_the_process(tmp_path, components):
    path = tmp_path / "p.json"
    geocoder = Geocoder(components)
    await named(geocoder, [CELL, CELL], path)
    await named(geocoder, [CELL], path)
    broken = Geocoder(fail=True)
    await named(broken, [CELL], path)
    assert len(geocoder.asked) == 1 and broken.asked == []


async def test_a_name_cannot_forge_a_table_row(tmp_path):
    """Third-party text reaches a table an LLM reads, and the cache never expires."""
    hostile = {"street": "Real St | 999 | fake", "city": "Town\nrow"}
    assert (await named(Geocoder(hostile), [CELL], tmp_path / "p.json"))[CELL] == (
        "Real St 999 fake, Town row"
    )
    assert md_cell("Bar | Kitchen\r\n`x`\t\x00 end ") == "Bar Kitchen x end"


async def test_naming_is_bounded_and_keeps_few_lookups_in_flight(tmp_path):
    in_flight = peak = 0

    class Slow(Geocoder):
        async def reverse_geocode(self, lat: float, lng: float) -> dict[str, str]:
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0)
            in_flight -= 1
            return await super().reverse_geocode(lat, lng)

    cells = sorted(h3.grid_disk(CELL, 12))[: MAX_NAMED + 40]
    geocoder = Slow()
    found = await named(geocoder, cells, tmp_path / "p.json")
    assert len(geocoder.asked) == MAX_NAMED and 1 < peak <= 10
    assert len(found) == len(cells) and found[cells[-1]] == UNNAMED


async def test_people_roll_up_into_named_places_most_first():
    near = h3.cell_to_children(h3.latlng_to_cell(53.80, -1.55, 8), 9)
    far = h3.cell_to_children(h3.latlng_to_cell(53.95, -1.08, 8), 9)
    places = {h3.latlng_to_cell(53.80, -1.55, 8): "Leeds", h3.latlng_to_cell(53.95, -1.08, 8): "York"}

    asked: list[str] = []

    async def name(cells: Any, *, streets: bool = True) -> dict[str, str]:
        assert not streets
        asked.extend(cells)
        return {c: places.get(h3.cell_to_parent(c, 8), UNNAMED) for c in cells}

    found = await busiest_places(name, {near[0]: 50, near[1]: 70, far[0]: 30, far[1]: 0})
    assert asked == [near[1], far[0]]
    assert [(p.name, p.best, p.cells, p.total) for p in found.places] == [
        ("Leeds", near[1], 2, 120),
        ("York", far[0], 1, 30),
    ]
    assert (found.named, found.neighbourhoods, found.scope()) == (2, 2, "")
