"""`divisions`: a division found, stored with its population and parts, or browsed."""

from __future__ import annotations

from fakes import CENTRE, RING

from traveltime_mcp.clients.data_api import DataApiClient, DataApiError
from traveltime_mcp.results.records import Area

KIRKSTALL = {"id": "gb-kirkstall", "name": "Kirkstall", "type": "ward", "parent": {"id": "gb-leeds"}}
HEADINGLEY = {"id": "gb-headingley", "name": "Headingley", "type": "ward", "parent": {"id": "gb-leeds"}}

BASE = "http://data.test"


def with_parts(data_api, people=(400, 300)):
    async def boundaries(**kwargs):
        return [KIRKSTALL, HEADINGLEY] if kwargs.get("parent") else [data_api.leeds]

    async def boundary_populations(cells, *, type):
        return [
            {"boundary": b, "census": {"residents": n}, "population": n + 1, "cell_count": 3}
            for b, n in zip((KIRKSTALL, HEADINGLEY), people, strict=True)
        ]

    data_api.boundaries = boundaries
    data_api.boundary_populations = boundary_populations


async def test_a_division_is_stored_as_cells_without_times_with_its_population_and_parts(tool, app, data_api):
    with_parts(data_api)
    called = await tool("divisions", country="gb", division="Leeds")
    summary = called.out["summary"]
    assert (summary["result"], summary["division_id"], summary["cells"]) == ("area", "gb-leeds", 7)
    assert (summary["population"], summary["population_basis"]) == (700, "census residents (ONS Census 2021)")
    # Parts on the headline's measure, most populous first.
    parts = [(r["name"], r["population"]) for r in called.out["data"]]
    assert parts == [("Kirkstall", 400), ("Headingley", 300)]
    area = app.store.require(called.out["ids"]["area_id"], Area)
    assert area.cells == dict.fromkeys([CENTRE, *RING]) and not area.timed
    assert (area.country, area.division.name, area.census.residents) == ("GB", "Leeds", 700)
    assert "7 res-9 cells, borough, 700 people" in called.text


async def test_with_no_division_it_lists_the_types_then_the_divisions_of_one(tool, app):
    types = await tool("divisions", country="GB")
    assert types.out["summary"]["types"] == ["borough"]
    browse = await tool("divisions", country="GB", type="borough")
    assert browse.out["summary"]["result"] == "browse" and browse.out["data"][0]["id"] == "gb-leeds"
    assert app.store.list_session() == []


async def test_an_ambiguous_name_returns_the_candidates_and_stores_nothing(tool, app, data_api):
    async def boundaries(**kwargs):
        return [data_api.leeds, data_api.leeds | {"id": "gb-leeds-2", "name": "Leeds"}]

    data_api.boundaries = boundaries
    called = await tool("divisions", country="GB", division="leeds")
    assert called.out["summary"] == {"result": "candidates", "country": "GB", "found": 2}
    assert app.store.list_session() == []


async def test_a_miss_says_to_browse_with_just_the_country(tool):
    called = await tool("divisions", refused=True, country="GB", division="Atlantis")
    assert "No division matching 'Atlantis' in GB" in called.error
    assert "with just `country` to browse" in called.error


async def test_a_division_too_large_to_store_lists_its_children_and_stores_nothing(tool, app, data_api):
    with_parts(data_api)

    async def boundary(boundary_id):
        return data_api.leeds | {"cells": None}

    data_api.boundary = boundary
    called = await tool("divisions", country="GB", division="gb-leeds")
    assert called.out["summary"]["result"] == "partition_plan"
    assert [r["name"] for r in called.out["data"]] == ["Headingley", "Kirkstall"]
    assert app.store.list_session() == []

    wards = [KIRKSTALL | {"id": f"gb-ward-{i}", "name": f"Ward {i:02}"} for i in range(60)]

    async def sixty(**kwargs):
        return wards if kwargs.get("parent") else [data_api.leeds]

    data_api.boundaries = sixty
    called = await tool("divisions", country="GB", division="gb-leeds")
    assert called.out["summary"]["found"] == len(called.out["data"]) == 60

    async def childless(**kwargs):
        return []

    data_api.boundaries = childless
    called = await tool("divisions", refused=True, country="GB", division="gb-leeds")
    assert "no smaller divisions inside it" in called.error


async def test_a_transport_only_country_is_refused(tool, data_api):
    async def no_pois(country):
        return False

    data_api.has_poi_data = no_pois
    called = await tool("divisions", refused=True, country="BR", division="Rio")
    assert "public transport only" in called.error


async def test_parts_holding_under_half_its_people_are_not_offered_as_smaller_divisions(tool, data_api):
    with_parts(data_api, people=(100, 50))
    called = await tool("divisions", country="GB", division="Leeds")
    assert called.out["missing"][0]["what"] == "smaller divisions covering all of Leeds"
    assert "hold only 150 of its 700 people" in called.out["missing"][0]["why"]


async def test_a_failed_read_of_the_parts_still_stores_the_division(tool, data_api):
    async def failing(cells, *, type):
        raise DataApiError("down")

    with_parts(data_api)
    data_api.boundary_populations = failing
    called = await tool("divisions", country="GB", division="Leeds")
    assert called.out["ids"]["area_id"] and "data" not in called.out
    assert called.out["missing"] == [
        {"what": "its parts", "why": "down", "how_to_get_it": "call `divisions` again"}
    ]


async def test_a_name_only_contained_in_another_says_so(tool, data_api):
    called = await tool("divisions", country="GB", division="Lee")
    assert any("none of the divisions searched is named 'Lee'" in n for n in called.out["basis"]["notes"])


async def test_boundary_populations_drops_the_row_of_cells_in_no_boundary(routes):
    rows = [{"boundary": KIRKSTALL, "population": 5}, {"boundary": None, "population": 2}]
    routes.post(f"{BASE}/v1/demographics/cells").respond(json={"results": rows})
    client = DataApiClient(BASE, transport=routes)
    assert await client.boundary_populations(["c"], type="ward") == rows[:1]
    await client.close()
