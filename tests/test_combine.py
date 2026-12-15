"""`combine`: set algebra over stored areas, cell lists and GeoJSON trade areas."""

from __future__ import annotations

import json

import h3
from fakes import CENTRE, LEEDS, RING

from traveltime_mcp.results.records import Area, Cells, Division, Table

FAR = h3.latlng_to_cell(48.85, 2.35, 9)


def county(put_area, **fields):
    return put_area(
        dict.fromkeys([CENTRE, *RING]),
        division=Division(id="gb-leeds", name="Leeds", type="borough"),
        **fields,
    )


async def test_a_county_minus_a_catchment_is_the_ground_it_misses_with_no_times(tool, app, put_area):
    catchment = put_area({CENTRE: 60, RING[0]: 900})
    called = await tool("combine", area_ids=[county(put_area), catchment], operation="difference")
    area = app.store.require(called.out["ids"]["area_id"], Area)
    assert area.cells == dict.fromkeys(RING[1:]) and area.country == "GB"
    summary = called.out["summary"]
    assert (summary["cells"], summary["timed"], summary["untimed_cells"]) == (5, False, 5)
    assert "5 cells at resolution 9" in called.text


async def test_an_intersection_keeps_the_catchments_times(tool, app, put_area):
    catchment = put_area({CENTRE: 60, RING[0]: 900})
    called = await tool("combine", area_ids=[county(put_area), catchment], operation="intersection")
    assert app.store.require(called.out["ids"]["area_id"], Area).cells == {CENTRE: 60, RING[0]: 900}


async def test_an_isochrone_table_stands_for_the_areas_it_lists(tool, app, put_area):
    rings = [put_area({CENTRE: 60}), put_area({RING[0]: 900})]
    rows = (("0–10", rings[0]), ("10–20", rings[1]))
    table = app.store.put(Table(header=("band", "area_id"), rows=rows), "t")
    called = await tool("combine", area_ids=[table])
    assert app.store.require(called.out["ids"]["area_id"], Area).cells == {CENTRE: 60, RING[0]: 900}
    assert called.out["summary"]["description"] == f"`{table}` (2 areas)"
    bare = app.store.put(Table(header=("x",), rows=(("y",),)), "t")
    assert "lists no areas" in (await tool("combine", refused=True, area_ids=[bare, rings[0]])).error


async def test_a_cell_list_alone_becomes_an_area_in_the_country_its_cells_are_in(tool, app):
    called = await tool("combine", cells=[CENTRE, RING[0]])
    area = app.store.require(called.out["ids"]["area_id"], Area)
    assert area.cells == dict.fromkeys([CENTRE, RING[0]]) and area.country == "GB"
    assert called.out["summary"]["description"] == "2 cells passed in"
    assert "`area_data`" in called.out["summary"]["feed"]


async def test_one_area_alone_or_nothing_at_all_is_refused(tool, put_area):
    alone = await tool("combine", refused=True, area_ids=[county(put_area)])
    assert "needs at least two operands" in alone.error
    assert "Pass `area_ids`, `cells` or `file`" in (await tool("combine", refused=True)).error


async def test_bad_or_mixed_cells_are_refused(tool):
    assert "1 invalid H3 id(s), e.g. 'nope'" in (await tool("combine", refused=True, cells=["nope"])).error
    mixed = await tool("combine", refused=True, cells=[CENTRE, h3.cell_to_parent(CENTRE, 8)])
    assert "mixes resolutions 8, 9" in mixed.error


async def test_areas_stored_in_different_countries_are_refused(tool, put_area):
    called = await tool(
        "combine",
        refused=True,
        area_ids=[put_area({CENTRE: 1}), put_area({FAR: 1}, country="FR")],
    )
    assert "stored in FR and GB" in called.error


async def test_an_empty_result_stores_nothing(tool, app, put_area):
    a, b = put_area({CENTRE: 60}), put_area({RING[0]: 60})
    called = await tool("combine", refused=True, area_ids=[a, b], operation="intersection")
    assert "left the result empty" in called.error and "don't overlap" in called.error
    assert len(app.store.list_session()) == 2


async def test_per_cell_population_carries_onto_a_subset_at_the_same_grid(tool, app, put_area):
    people = put_area(
        {CENTRE: 60, RING[0]: 900},
        cell_population={CENTRE: 40, RING[0]: 60},
        cell_population_basis="census residents",
    )
    called = await tool("combine", area_ids=[people, county(put_area)], operation="intersection")
    area = app.store.require(called.out["ids"]["area_id"], Area)
    assert area.cell_population == {CENTRE: 40, RING[0]: 60}
    assert area.cell_population_basis == "census residents"
    assert called.out["summary"]["cells_with_population_rows"] == 2


async def test_population_carries_only_on_one_measure_whatever_its_captions(tool, app, put_area):
    def counted(cells, measure, caption):
        return put_area(
            cells,
            cell_population=dict.fromkeys(cells, 10),
            cell_population_measure=measure,
            cell_population_basis=caption,
        )

    england = counted({CENTRE: 60}, "residents", "ONS residents")
    scotland = counted({RING[0]: 60}, "residents", "NRS residents")
    modelled = counted({RING[1]: 60}, "population", "modelled population estimate")
    called = await tool("combine", area_ids=[england, scotland])
    area = app.store.require(called.out["ids"]["area_id"], Area)
    assert (area.cell_population_measure, area.cell_population_basis) == ("residents", "census residents")
    called = await tool("combine", area_ids=[england, modelled])
    assert app.store.require(called.out["ids"]["area_id"], Area).cell_population is None


async def test_a_cell_list_in_another_country_leaves_the_result_without_one(tool, app, put_area, data_api):
    async def country_at(cell):
        return "FR" if cell == FAR else "GB"

    data_api.country_at = country_at
    called = await tool("combine", area_ids=[county(put_area)], cells=[FAR])
    assert app.store.require(called.out["ids"]["area_id"], Area).country is None
    assert "holds cells outside GB (in FR)" in called.out["missing"][0]["why"]


async def test_scored_cells_are_stored_with_their_figures_and_name(tool, app, put_area):
    called = await tool(
        "combine", cells={CENTRE: 0.8, RING[0]: 0.2}, value_label="uncovered residents", name="Gaps"
    )
    cells = app.store.require(called.out["ids"]["area_id"], Cells)
    assert (cells.value_label, cells.groups[0].name, cells.groups[0].cells[CENTRE]) == (
        "uncovered residents",
        "Gaps",
        0.8,
    )
    beside = await tool("combine", refused=True, area_ids=[county(put_area)], cells={CENTRE: 1.0})
    assert "stored alone" in beside.error
    reserved = await tool("combine", refused=True, cells={CENTRE: 1.0}, value_label="seconds")
    assert "read as their own" in reserved.error


def _square(lat, lng, size):
    return {
        "type": "Polygon",
        "coordinates": [
            [[lng, lat], [lng + size, lat], [lng + size, lat + size], [lng, lat + size], [lng, lat]]
        ],
    }


async def test_a_geojson_file_of_polygons_becomes_an_area(tool, app, tmp_path):
    path = tmp_path / "trade.geojson"
    path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {"type": "Feature", "geometry": _square(LEEDS[0], LEEDS[1], 0.02)},
                    {"type": "Feature", "geometry": {"type": "Point", "coordinates": [0, 0]}},
                ],
            }
        ),
        encoding="utf-8",
    )
    called = await tool("combine", file=str(path))
    area = app.store.require(called.out["ids"]["area_id"], Area)
    assert len(area.cells) == called.out["summary"]["cells"] > 10
    notes = called.out["basis"]["notes"]
    assert any("1 polygon(s)" in n and "1 other feature(s) skipped" in n for n in notes)


async def test_a_boundary_file_without_polygons_or_too_small_is_refused(tool, tmp_path):
    points = tmp_path / "points.geojson"
    points.write_text(json.dumps({"type": "Point", "coordinates": [0, 0]}), encoding="utf-8")
    assert "has no Polygon" in (await tool("combine", refused=True, file=str(points))).error
    points.write_text(
        json.dumps({"type": "Polygon", "coordinates": [[[400000, 300000], [1, 1], [2, 2]]]}), encoding="utf-8"
    )
    assert "off the globe" in (await tool("combine", refused=True, file=str(points))).error
    tiny = tmp_path / "tiny.geojson"
    tiny.write_text(json.dumps(_square(LEEDS[0], LEEDS[1], 0.0001)), encoding="utf-8")
    assert "too small" in (await tool("combine", refused=True, file=str(tiny))).error
    csv = tmp_path / "places.csv"
    assert "not a .geojson" in (await tool("combine", refused=True, file=str(csv))).error


async def test_a_boundary_past_the_area_limit_is_refused_before_filling(tool, tmp_path, monkeypatch):
    filled: list[int] = []
    fill = h3.geo_to_cells

    def recorded(shape, res):
        filled.append(res)
        return fill(shape, res)

    monkeypatch.setattr(h3, "geo_to_cells", recorded)
    county = tmp_path / "county.geojson"
    county.write_text(json.dumps(_square(LEEDS[0], LEEDS[1], 4)), encoding="utf-8")
    called = await tool("combine", refused=True, file=str(county))
    assert "past the 250,000 an area holds" in called.error
    assert filled and 9 not in filled


async def test_a_name_replaces_how_the_area_was_built(tool, app, put_area):
    called = await tool("combine", area_ids=[county(put_area)], cells=[RING[0]], name="Study area")
    assert called.out["summary"]["description"] == "Study area"
    assert app.store.require(called.out["ids"]["area_id"], Area).name == "Study area"
