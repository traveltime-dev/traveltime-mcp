"""`area_data`: one area's figures, several side by side, and counted POIs."""

from __future__ import annotations

from pathlib import Path

import pytest
from fakes import CENTRE, RING, feature

from traveltime_mcp.clients.data_api import Census, DataApiError
from traveltime_mcp.engine import area_stats
from traveltime_mcp.results.records import Area, Cells, Point, Table

CELLS = [CENTRE, *RING]
LOUD = RING[0]


AREA = dict.fromkeys(CELLS, 600)


def surveyed(data_api):
    """Noise, flood and one nation's deprivation over the area; one cell loud."""

    async def environment_aggregate(cells):
        return {
            "noise": {"road_lden_db": 52.346},
            "flood": {"zone": 3},
            "deprivation": {"by_nation": {"england": {"population_share_by_decile": {"2": 0.5, "4": 0.5}}}},
            "air_quality": None,
            "broadband": None,
            "crime": None,
            "sources": {"deprivation": "IMD 2019"},
        }

    async def environment_cells(cells):
        return [{"cell": LOUD, "noise": {"road_lden_db": 60}, "flood": {"zone": 3}}]

    data_api.environment_aggregate = environment_aggregate
    data_api.environment_cells = environment_cells


async def test_one_area_gives_its_people_and_layers_and_stores_them_on_the_same_cells(
    tool, app, put_area, data_api
):
    async def population_aggregate(cells, *, country):
        return Census(
            population=760,
            residents=700,
            households=300,
            net_household_income=31000.0,
            income_currency="GBP",
            no_car_share=0.31,
            census_source="ONS Census 2021",
            income_source="ONS income 2020",
        )

    data_api.population_aggregate = population_aggregate
    surveyed(data_api)
    area_id = put_area(AREA, origins=(Point(lat=1, lng=2, id="s1", name="Kirkstall"),))
    called = await tool("area_data", area_ids=area_id)
    summary = called.out["summary"]
    assert (summary["population"], summary["modelled_population"], summary["households"]) == (700, 760, 300)
    assert (summary["origin_id"], summary["origin"]) == ("s1", "Kirkstall")
    assert summary["shares"] == {"no_car_share": 0.31}
    assert summary["income"] == {
        "net_household_income": 31000.0,
        "currency": "GBP",
        "source": "ONS income 2020",
    }
    assert summary["pois"]["total"] == 14 and summary["transit"] == {"stations": 1, "lines": 3}
    environment = summary["environment"]
    assert environment["assessed"] == ["noise", "flood", "deprivation"]
    assert (environment["road_noise_db"], environment["flood_zone"], environment["deprivation_decile"]) == (
        52.35,
        3,
        3.0,
    )
    # One loud cell of a hundred people, flooded too.
    assert (environment["people_road_55db"], environment["people_flood_zone3"]) == (100, 100)
    stored = app.store.require(summary["stats_id"], Area)
    assert stored.cells == dict.fromkeys(CELLS, 600) and stored.origins[0].id == "s1"
    assert stored.census.residents == 700 and stored.cell_population == dict.fromkeys(CELLS, 100)
    assert stored.stats.poi_total == 14 and stored.stats.environment.flood_zone == 3
    assert "People: 700 (census residents (ONS Census 2021)), 300 households." in called.text


async def test_only_the_layers_asked_for_are_read(tool, put_area, data_api):
    asked = []

    async def transit_totals(cells):
        asked.append("transit")
        return {"stations": 0, "lines": 0}

    data_api.transit_totals = transit_totals
    called = await tool("area_data", area_ids=[put_area(AREA)], layers=["population"])
    assert asked == [] and "pois" not in called.out["summary"]
    assert (
        "layers must name"
        in (await tool("area_data", refused=True, area_ids=[put_area(AREA)], layers=[])).error
    )


async def test_a_layer_past_its_cell_limit_is_named_and_the_rest_come_back(tool, put_area, monkeypatch):
    monkeypatch.setattr(area_stats, "ENVIRONMENT_MAX_CELLS", 3)
    called = await tool("area_data", area_ids=[put_area(AREA)], layers=["population", "environment"])
    missing = called.out["missing"][0]
    assert missing["what"] == "environment" and "7 cells is past the 3" in missing["why"]
    assert missing["how_to_get_it"] == area_stats.SMALLER_AREA
    assert called.out["summary"]["population"] == 700


async def test_a_transport_only_country_keeps_its_population_and_names_what_it_lacks(
    tool, put_area, data_api
):
    async def no_pois(country):
        return False

    data_api.has_poi_data = no_pois
    data_api.stations = []
    called = await tool("area_data", area_ids=[put_area(AREA)], count=["cafe"])
    assert called.out["summary"]["population"] == 700
    assert [m["what"] for m in called.out["missing"]] == ["pois", "transit", "count", "household income"]
    assert "that isn't a zero" in called.out["missing"][1]["why"]


async def test_a_country_without_environment_layers_says_so_rather_than_unsurveyed(tool, put_area, data_api):
    catalog = await data_api.catalog()
    catalog["countries"][0]["layers"]["environment"]["available"] = False

    async def catalog_country(country):
        return catalog["countries"][0]

    data_api.catalog_country = catalog_country
    called = await tool("area_data", area_ids=[put_area(AREA)], layers=["environment"])
    assert "environment" not in called.out["summary"]
    assert any("aren't available for United Kingdom yet" in n for n in called.out["basis"]["notes"])


async def test_deprivation_across_a_border_is_not_averaged(tool, put_area, data_api):
    async def environment_aggregate(cells):
        return {
            "deprivation": {"by_nation": {"england": {}, "wales": {}}},
            "sources": {"deprivation": ["IMD 2019", "WIMD 2019"]},
        }

    data_api.environment_aggregate = environment_aggregate
    called = await tool("area_data", area_ids=[put_area(AREA)], layers=["environment"])
    environment = called.out["summary"]["environment"]
    assert environment["deprivation_mixed"] == ["IMD 2019", "WIMD 2019"]
    assert "deprivation_decile" not in environment


async def test_land_cover_is_open_space_beside_green_cover_with_a_map_layer(tool, app, put_area, data_api):
    async def land_cover(cells):
        return {
            "cells": [
                {"cell": CENTRE, "open_space_m2": 50_000, "green_m2": 60_000},
                {"cell": RING[0], "open_space_m2": 0, "green_m2": None},
            ],
            "spaces": [
                {"name": "Kirkstall Abbey", "class": "park", "area_m2": 300_000, "cells_in_search": 2}
            ],
        }

    data_api.land_cover = land_cover
    called = await tool("area_data", area_ids=[put_area(AREA)], layers=["land_cover"])
    green = called.out["summary"]["green_space"]
    assert (green["km2"], green["features"], green["largest"][0]["name"]) == (0.05, 1, "Kirkstall Abbey")
    assert 0 < green["green_cover_share"] < 1
    layer = app.store.require(called.out["ids"]["land_cover_id"], Cells)
    assert layer.value_label == "share" and set(layer.groups[0].cells) == {CENTRE}


async def test_several_areas_come_back_side_by_side_on_the_basis_every_one_carries(tool, put_area, data_api):
    async def population_aggregate(cells, *, country):
        census = len(cells) > 1
        return Census(
            population=500,
            residents=400 if census else None,
            census_source="ONS Census 2021" if census else None,
        )

    data_api.population_aggregate = population_aggregate
    a, b = put_area(AREA), put_area({CENTRE: 600})
    called = await tool("area_data", area_ids=[a, b], layers=["population"])
    assert called.out["summary"] == {"areas": 2, "population_basis": "modelled population estimate"}
    assert [r["population"] for r in called.out["data"]] == [500, 500]
    assert any("modelled estimate for every area" in n for n in called.out["basis"]["notes"])


async def test_areas_counted_by_different_censuses_name_every_census(tool, put_area, data_api):
    async def population_aggregate(cells, *, country):
        source = "ONS Census 2021" if len(cells) > 1 else "Zensus 2022"
        return Census(population=500, residents=400, census_source=source)

    data_api.population_aggregate = population_aggregate
    called = await tool(
        "area_data", area_ids=[put_area(AREA), put_area({CENTRE: 600})], layers=["population"]
    )
    assert called.out["summary"]["population_basis"] == "census residents (ONS Census 2021, Zensus 2022)"


# Without a modelled figure per cell, the census area has no count on the compared measure.
@pytest.mark.parametrize(("modelled", "counted"), [(110, (110, 110)), (None, (None, None))])
async def test_compared_areas_count_people_exposed_on_the_measure_beside_them(
    tool, put_area, data_api, modelled, counted
):
    # The first area has a census, the second only the modelled estimate.
    async def population_aggregate(cells, *, country):
        census = len(cells) > 1
        return Census(population=760 if census else 110, residents=700 if census else None)

    async def population_cells(cells, *, country):
        census = len(cells) > 1
        return {
            h: Census(population=modelled if census else 110, residents=100 if census else None)
            for h in cells
        }

    data_api.population_aggregate = population_aggregate
    data_api.population_cells = population_cells
    surveyed(data_api)
    called = await tool(
        "area_data", area_ids=[put_area(AREA), put_area({LOUD: 600})], layers=["population", "environment"]
    )
    assert called.out["summary"]["population_basis"] == "modelled population estimate"
    assert [
        (
            r["population"],
            r["environment"].get("people_road_55db"),
            r["environment"].get("people_flood_zone3"),
        )
        for r in called.out["data"]
    ] == [(760, *counted), (110, 110, 110)]


async def test_an_isochrone_table_stands_for_its_areas_and_an_area_twice_is_refused(tool, app, put_area):
    a, b = put_area(AREA), put_area({CENTRE: 600})
    table = app.store.put(Table(header=("area_id",), rows=((a,), (b,))), "rings")
    called = await tool("area_data", area_ids=[table], layers=["population"])
    assert [r["area_id"] for r in called.out["data"]] == [a, b]
    twice = await tool("area_data", refused=True, area_ids=[table, a])
    assert f"lists `{a}` more than once, counting the areas in `{table}`" in twice.error


async def test_past_twenty_areas_a_long_comparison_is_one_table_written_as_a_file(
    tool, app, put_area, monkeypatch
):
    monkeypatch.setattr("traveltime_mcp.tools.output.INLINE_CHARS", 10)
    ids = [put_area({c: 600}) for c in [CENTRE, *RING, *RING[:4], *RING, *RING[:4]][:21]]
    called = await tool("area_data", area_ids=ids, layers=["population"])
    written = called.out["ids"]
    table = app.store.require(written["table_id"], Table)
    assert "data" not in called.out and table.area_ids() == ids
    assert "population_basis" in table.header
    assert Path(written["file"]).read_text(encoding="utf-8").startswith(",".join(table.header))
    assert [Path(f).name for f in written["files"]] == [f"{s}.csv" for s in written["stats_ids"]]
    assert Path(written["files"][0]).read_text(encoding="utf-8").startswith("h3,seconds,population")
    assert any(
        f"`export` on `{written['table_id']}` shows the same rows" in n for n in called.out["basis"]["notes"]
    )


async def test_too_many_areas_for_one_call_are_refused_with_the_way_round(tool, put_area):
    many = [put_area(AREA) for _ in range(49)]
    called = await tool("area_data", refused=True, area_ids=many)
    assert "past the 48 one call takes" in called.error and "Fewer `layers`" in called.error


async def test_count_gives_each_item_per_area_and_a_cut_brand_list_is_a_minimum(tool, put_area, data_api):
    async def places_in_cells(cells, **kwargs):
        return {
            "features": [
                feature("Costa", 1, 2, brand="Costa"),
                feature("Costa Coffee", 1, 2, brand="Costa Coffee"),
            ],
            "truncated": True,
        }

    data_api.places_in_cells = places_in_cells
    called = await tool(
        "area_data", area_ids=[put_area(AREA)], layers=["population"], count=["cafe", "brand:Costa@cafe"]
    )
    summary = called.out["summary"]
    assert summary["counts"] == {"cafe": 14, "brand:Costa@cafe": 2}
    assert summary["counts_floor"] == ["brand:Costa@cafe"]
    assert any("Costa, Costa Coffee" in n for n in called.out["basis"]["notes"])


@pytest.mark.parametrize("count", [[], [" "], ["brand:"], ["brand:Tesco@"], [f"c{i}" for i in range(11)]])
async def test_a_count_out_of_range_or_blank_is_refused_with_an_example(tool, put_area, count):
    called = await tool("area_data", refused=True, area_ids=[put_area(AREA)], count=count)
    assert "count takes 1..10 items" in called.error and "brand:Tesco@supermarket" in called.error


async def test_an_unknown_category_is_refused_before_any_area_is_read(tool, put_area, data_api):
    async def failing(cells, *, country):
        raise AssertionError("read")

    data_api.population_aggregate = failing
    called = await tool("area_data", refused=True, area_ids=[put_area(AREA)], count=["brand:Tesco@spaceport"])
    assert "Unknown POI category" in called.error


async def test_a_failed_layer_and_a_census_without_income_are_named(tool, put_area, data_api):
    async def failing(cells):
        raise DataApiError("Transit isn't available.")

    data_api.transit_totals = failing
    called = await tool("area_data", area_ids=[put_area(AREA)], layers=["population", "transit"])
    assert [m["what"] for m in called.out["missing"]] == ["transit", "household income"]


async def test_an_area_stored_without_a_country_takes_the_callers(tool, app, data_api):
    area_id = app.store.put(Area(cells={CENTRE: None}), "a bare cell")
    data_api.country = None
    assert "outside every country" in (await tool("area_data", refused=True, area_ids=[area_id])).error
    called = await tool("area_data", area_ids=[area_id], country="gb", layers=["population"])
    assert called.out["summary"]["country"] == "GB"
