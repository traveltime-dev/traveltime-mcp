"""`isochrone`: rings of cells joined to population, each origin alone, and polygons."""

from __future__ import annotations

import json
from pathlib import Path

import h3
import pytest
from fakes import CENTRE, LEEDS, RING, YORK

from traveltime_mcp.clients.data_api import DataApiError
from traveltime_mcp.clients.traveltime import RejectedOrigin
from traveltime_mcp.clients.traveltime import Shape as Drawn
from traveltime_mcp.engine import isochrone as engine
from traveltime_mcp.results.records import Area, Shape, Table
from traveltime_mcp.tools import isochrone as tool_module

pytestmark = pytest.mark.usefixtures("friday_noon")

HOME = {"lat": LEEDS[0], "lng": LEEDS[1], "name": "Leeds"}
NEXT_DOOR = dict(zip(("lat", "lng"), h3.cell_to_latlng(RING[0]), strict=True)) | {"name": "Next door"}


def refusing(tt, *, first: int = 1, unserved: bool = False):
    """Make the first `first` origins of every search refused: for having no
    road, or where TravelTime doesn't serve searches (`unserved`)."""
    search = tt.h3_cells_each

    async def each(*, origins, rejected, **kwargs):
        found = await search(origins=origins, rejected=rejected, **kwargs)
        for i in range(first):
            rejected.append(RejectedOrigin(*origins[i], unserved=unserved))
            found[i] = None
        return found

    tt.h3_cells_each = each


async def test_a_catchment_is_stored_ring_by_ring_with_its_population(tool, app, tt):
    called = await tool("isochrone", origins=HOME, bands_minutes=[10, 20])
    summary, rows = called.out["summary"], called.out["data"]
    assert (summary["combine"], summary["resolution"], summary["country"]) == ("union", 9, "GB")
    assert [(r["band"], r["cells"], r["population"]) for r in rows] == [
        ("0–10 min", 1, 100),
        ("10–20 min", 6, 600),
    ]
    assert summary["population"] == 700
    inner = app.store.require(rows[0]["area_id"], Area)
    assert inner.cells == {CENTRE: 60}
    assert inner.band.model_dump() == {"lower_minutes": 0, "upper_minutes": 10, "search_minutes": 20}
    assert (inner.origins[0].name, inner.country, inner.mode) == ("Leeds", "GB", "driving")
    assert inner.census.residents == 100 and inner.cell_population == {CENTRE: 100}
    assert inner.cell_population_basis == "census residents (ONS Census 2021)"
    # One search at the largest band, not one per band.
    assert [s["travel_time_s"] for s in tt.searches] == [1200]
    assert called.out["basis"]["hits"] == 1
    assert "2 rings, 7 cells, 700 people, census residents (ONS Census 2021)" in called.text


async def test_the_grid_follows_the_budget_and_a_coarse_one_says_what_needs_nine(tool, app):
    called = await tool("isochrone", origins=HOME, bands_minutes=[60])
    assert called.out["summary"]["resolution"] == 8
    ring = app.store.require(called.out["data"][0]["area_id"], Area)
    assert ring.census is not None and ring.cell_population is None
    assert any("need resolution 9 (pass `resolution=9`)" in n for n in called.out["basis"]["notes"])
    assert [m["what"] for m in called.out["missing"]] == ["per-cell population"]


@pytest.mark.parametrize("resolution", [5, 10])
async def test_a_grid_outside_six_to_nine_is_refused(tool, resolution):
    called = await tool("isochrone", refused=True, origins=HOME, resolution=resolution)
    assert "resolution must be 6..9" in called.error


async def test_a_budget_past_the_ceiling_at_its_grid_is_refused_before_it_searches(tool, tt):
    called = await tool("isochrone", refused=True, origins=HOME, bands_minutes=[100], resolution=10)
    assert "resolution must be 6..9" in called.error
    called = await tool("isochrone", refused=True, origins=HOME, bands_minutes=[250], resolution=9)
    assert "bands_minutes must be 1..240 at resolution 9 on the Custom endpoint" in called.error
    assert tt.searches == []


@pytest.mark.parametrize("bands", [[40, 20], [0, 10], [10, 10]])
async def test_bands_must_ascend_and_be_positive(tool, bands):
    called = await tool("isochrone", refused=True, origins=HOME, bands_minutes=bands)
    assert "must be an ascending list of positive numbers" in called.error


async def test_a_clock_time_sends_the_search_to_custom(tool, tt):
    called = await tool(
        "isochrone",
        origins=HOME,
        mode="public_transport",
        departure_time="2026-09-14T08:00:00+01:00",
        walking_minutes=10,
        max_changes=1,
    )
    search = tt.searches[0]["search"]
    assert search.departure_time.hour == 8 and search.range_width_s == 1800
    assert (search.journey.walking_time_s, search.journey.max_changes) == (600, 1)
    basis = called.out["basis"]
    assert (basis["tier"], basis["hits_endpoint"], basis["walking_minutes"]) == ("custom", "Custom H3", 10)


async def test_a_library_mode_brings_its_own_clock_time_at_the_origin(tool, tt):
    called = await tool("isochrone", origins=HOME, mode="bus", bands_minutes=[20])
    search = tt.searches[0]
    assert search["mode"] == "bus" and search["search"].departure_time is not None
    # Monday 08:00 at the origin: the clock is stopped on a Friday afternoon.
    assert search["search"].departure_time.isoformat() == "2026-09-14T08:00:00+01:00"
    assert called.out["basis"]["time_chosen"] is True


async def test_road_rules_and_snapping_reach_the_search(tool, tt):
    await tool(
        "isochrone",
        origins=HOME,
        include_roads=["track"],
        avoid_roads=["toll"],
        snap_threshold_m=3000,
        snap_penalty=False,
    )
    search = tt.searches[0]["search"]
    assert (search.journey.include_roads, search.journey.avoid_roads) == (("track",), ("toll",))
    assert (search.snap.threshold_m, search.snap.penalty) == (3000, False)


async def test_several_origins_are_timed_by_the_fastest_or_with_intersection_the_slowest(tool, app):
    union = await tool("isochrone", origins=[HOME, NEXT_DOOR], bands_minutes=[20], name="Depots")
    area = app.store.require(union.out["data"][0]["area_id"], Area)
    assert area.cells[RING[0]] == 60 and area.name == "Depots" and len(area.origins) == 2
    both = await tool("isochrone", origins=[HOME, NEXT_DOOR], bands_minutes=[20], combine="intersection")
    shared = app.store.require(both.out["data"][0]["area_id"], Area)
    assert shared.cells[RING[0]] == 900 and shared.intersection
    assert set(shared.cells) < set(area.cells)


async def test_origins_that_never_meet_are_an_empty_intersection_not_a_result(tool):
    called = await tool(
        "isochrone", refused=True, origins=[HOME, {"lat": YORK[0], "lng": YORK[1]}], combine="intersection"
    )
    assert "Nowhere is within 30 min driving of all 2 origins" in called.error


async def test_one_origin_with_no_road_and_one_unserved_are_each_advised(tool, tt):
    search = tt.h3_cells_each

    async def each(*, origins, rejected, **kwargs):
        found = await search(origins=origins, rejected=rejected, **kwargs)
        rejected += [RejectedOrigin(*origins[0], unserved=False), RejectedOrigin(*origins[1], unserved=True)]
        return [None, None, *found[2:]]

    tt.h3_cells_each = each
    called = await tool("isochrone", origins=[HOME, NEXT_DOOR, {"lat": YORK[0], "lng": YORK[1]}])
    (dropped,) = called.out["missing"]
    assert "no driving road within reach of Leeds" in dropped["why"]
    assert "TravelTime doesn't serve driving searches at Next door" in dropped["why"]
    assert dropped["how_to_get_it"].startswith("check the point is where it should be, try another mode")


async def test_a_dropped_origin_is_named_by_where_it_is(tool, tt):
    refusing(tt)
    called = await tool("isochrone", origins=[HOME, NEXT_DOOR])
    (dropped,) = called.out["missing"]
    assert dropped["what"] == "1 of 2 origins" and "Leeds (53.79650,-1.54780)" in dropped["why"]
    assert called.out["summary"]["origins_dropped"] == 1


async def test_an_origin_travel_time_does_not_serve_gets_no_road_or_snap_advice(tool, tt):
    refusing(tt, unserved=True)
    called = await tool("isochrone", refused=True, origins=HOME)
    assert (
        "TravelTime refused to search from the origin: TravelTime doesn't serve driving searches at "
        "Leeds (53.79650,-1.54780): off its maps, or across maps it doesn't join. Check the point "
        "is where it should be"
    ) in called.error
    assert "road" not in called.error and "snap" not in called.error


async def test_every_origin_dropped_is_refused_and_nothing_reached_is_not_blamed_on_drops(tool, tt):
    refusing(tt)
    called = await tool("isochrone", refused=True, origins=HOME)
    assert "No driving road within reach of the origin: Leeds" in called.error

    async def nowhere(*, origins, **kwargs):
        return [{} for _ in origins]

    tt.h3_cells_each = nowhere
    called = await tool("isochrone", refused=True, origins=HOME, bands_minutes=[10])
    assert called.error.endswith(
        "No cells within 10 min driving of the origin. Try a longer budget, "
        "e.g. `bands_minutes=[20]`, or another `mode`."
    )


async def test_an_unserved_origin_keeps_its_cells_without_population(tool, app, data_api):
    data_api.country = None
    called = await tool("isochrone", origins=HOME)
    (missing,) = called.out["missing"]
    assert missing["what"] == "population" and "outside the countries" in missing["why"]
    ring = app.store.require(called.out["data"][0]["area_id"], Area)
    assert ring.cells and ring.census is None and ring.country is None


async def test_origins_across_a_border_keep_their_cells_but_not_one_countrys_population(tool, data_api):
    async def country_at(cell):
        return "GB" if h3.cell_to_latlng(cell)[1] < -1.3 else "FR"

    data_api.country_at = country_at
    york = {"lat": YORK[0], "lng": YORK[1]}
    called = await tool("isochrone", origins=[HOME, york])
    assert "span FR and GB" in called.out["missing"][0]["why"]
    assert "population" not in called.out["data"][0]
    believed = await tool("isochrone", origins=[HOME, york], country="gb")
    assert believed.out["summary"]["country"] == "GB" and believed.out["data"][0]["population"] == 3800


async def test_a_failed_join_leaves_every_ring_without_population(tool, data_api):
    async def failing(cells, *, country):
        raise DataApiError("The Data API isn't available for this request just now.")

    data_api.population_aggregate = failing
    called = await tool("isochrone", origins=HOME, bands_minutes=[10, 20])
    assert [r.get("population") for r in called.out["data"]] == [None, None]
    assert called.out["missing"] == [
        {"what": "population", "why": "The Data API isn't available for this request just now."}
    ]


async def test_a_ring_too_big_to_join_comes_back_alone(tool, monkeypatch):
    for module in (engine, tool_module):
        monkeypatch.setattr(module, "population_max_cells", lambda resolution: 3)
    called = await tool("isochrone", origins=HOME, bands_minutes=[10, 20])
    assert "population" not in called.out["data"][1]
    assert "6 cells in one band, past the 3" in called.out["missing"][0]["why"]


async def test_a_failed_per_cell_read_keeps_the_total_and_names_area_data(tool, data_api):
    async def failing(cells, *, country):
        raise DataApiError("down")

    data_api.population_cells = failing
    called = await tool("isochrone", origins=HOME)
    assert called.out["summary"]["population"] == 1900
    assert "`area_data`" in called.out["missing"][0]["how_to_get_it"]


async def test_each_origin_gets_its_own_rings_population_and_country(tool, app, data_api):
    async def country_at(cell):
        return "GB" if h3.cell_to_latlng(cell)[1] < -1.3 else None

    data_api.country_at = country_at
    origins = [HOME | {"id": "s1"}, {"lat": YORK[0], "lng": YORK[1], "name": "York", "id": "s2"}]
    called = await tool("isochrone", origins=origins, combine="each", bands_minutes=[20], name="Stores")
    leeds, york = called.out["data"]
    assert (leeds["origin_id"], leeds["origin"], leeds["population"]) == ("s1", "Leeds", 700)
    assert (york["origin_id"], york.get("population")) == ("s2", None)
    assert "population for 1 of 2 origins" in called.out["missing"][0]["what"]
    ring = app.store.require(leeds["area_id"], Area)
    assert ring.origins[0].id == "s1" and ring.country == "GB"
    stored = next(s for s in app.store.list_session() if s.id == leeds["area_id"])
    assert stored.summary.startswith("Stores — ")


async def test_a_long_each_result_is_one_table_written_as_a_file_that_stands_for_its_rings(
    tool, app, monkeypatch
):
    monkeypatch.setattr("traveltime_mcp.tools.output.INLINE_CHARS", 10)
    origins = [HOME | {"id": "s1"}, NEXT_DOOR | {"id": "s2"}]
    called = await tool("isochrone", origins=origins, combine="each")
    assert "data" not in called.out
    ids = called.out["ids"]
    table = app.store.require(ids["table_id"], Table)
    assert table.area_ids() == ids["area_ids"]
    assert [row[0] for row in table.rows] == ["s1", "s2"]
    assert Path(ids["file"]).read_text(encoding="utf-8").startswith(",".join(table.header))
    assert [Path(f).read_text(encoding="utf-8").splitlines()[0] for f in ids["files"]] == [
        "h3,seconds,population"
    ] * 2
    assert any(
        f"`export` on `{ids['table_id']}` shows the same rows" in n for n in called.out["basis"]["notes"]
    )


async def test_rings_and_shapes_too_big_to_return_are_written_as_files(tool, monkeypatch):
    monkeypatch.setattr("traveltime_mcp.tools.output.INLINE_CHARS", 10)
    rings = await tool("isochrone", origins=HOME, bands_minutes=[10, 20])
    ids = rings.out["ids"]
    assert [Path(f).name for f in ids["files"]] == [f"{a}.csv" for a in ids["area_ids"]]
    shapes = await tool("isochrone", origins=HOME, output="polygon")
    (written,) = shapes.out["ids"]["files"]
    (feature,) = json.loads(Path(written).read_text(encoding="utf-8"))["features"]
    assert feature["geometry"]["type"] == "MultiPolygon"
    assert any("each shape is written as GeoJSON" in n for n in shapes.out["basis"]["notes"])


async def test_a_polygon_is_stored_as_a_shape_and_joins_nothing(tool, app, tt):
    called = await tool(
        "isochrone", origins=HOME, output="polygon", bands_minutes=[15, 30], level_of_detail="high"
    )
    rows = called.out["data"]
    assert [r["band"] for r in rows] == ["0–15 min", "0–30 min"]
    shape = app.store.require(rows[1]["shape_id"], Shape)
    assert (shape.minutes, shape.combine, shape.origins[0].name) == (30, "union", "Leeds")
    assert rows[1]["geometry"]["type"] == "MultiPolygon" and rows[1]["parts"] == 1
    assert [s["travel_time_s"] for s in tt.searches] == [900, 1800]
    assert tt.searches[0]["level_of_detail"] == "high"
    assert called.out["missing"][0]["what"] == "population and every other data layer"
    assert called.out["basis"]["hits_endpoint"] == "Core time map"


async def test_no_holes_fills_the_shape(tool, app, tt):
    async def holed(*, origins, **kwargs):
        lat, lng = origins[0]
        box = [(lat, lng), (lat + 0.1, lng), (lat + 0.1, lng + 0.1), (lat, lng + 0.1)]
        hole = [(lat + 0.04, lng + 0.04), (lat + 0.06, lng + 0.04), (lat + 0.06, lng + 0.06)]
        return [[Drawn(shell=box, holes=[hole])]]

    tt.shapes = holed
    kept = await tool("isochrone", origins=HOME, output="polygon")
    filled = await tool("isochrone", origins=HOME, output="polygon", no_holes=True)
    assert (kept.out["data"][0]["holes"], filled.out["data"][0]["holes"]) == (1, 0)


async def test_past_one_request_a_union_of_shapes_degrades_and_an_intersection_is_refused(tool):
    many = [{"lat": LEEDS[0] + i / 100, "lng": LEEDS[1]} for i in range(11)]
    called = await tool("isochrone", origins=many, output="polygon")
    assert called.out["summary"]["combine"] == "each" and len(called.out["data"]) == 11
    assert called.out["missing"][0]["what"] == "one combined shape"
    called = await tool("isochrone", refused=True, origins=many, output="polygon", combine="intersection")
    assert "at most 10 origins" in called.error


async def test_an_isodistance_brings_a_clock_time_and_as_cells_fills_the_shape(tool, app, tt):
    called = await tool("isochrone", origins=HOME, bands_metres=[5000], output="cells")
    assert tt.searches[0]["distance_m"] == 5000 and tt.searches[0]["search"].tier == "custom"
    assert called.out["basis"]["time_chosen"] is True
    row = called.out["data"][0]
    area = app.store.require(row["area_id"], Area)
    assert area.metres == 5000 and not area.timed and len(area.cells) == row["cells"] > 0


async def test_an_isodistance_too_big_for_cells_keeps_its_shape(tool, monkeypatch):
    monkeypatch.setattr(tool_module, "MAX_CELLS", 1)
    called = await tool("isochrone", origins=HOME, bands_metres=[5000], output="cells")
    assert "area_id" not in called.out["data"][0]
    assert called.out["missing"][0]["what"] == "cells for the 0–5 km driving isodistance"


async def test_an_isodistance_by_public_transport_is_refused_before_it_searches(tool, tt):
    called = await tool(
        "isochrone", refused=True, origins=HOME, mode="driving+public_transport", bands_metres=[5000]
    )
    assert "driving, walking or cycling" in called.error
    assert tt.searches == []


async def test_both_kinds_of_band_together_are_refused(tool):
    called = await tool("isochrone", refused=True, origins=HOME, bands_minutes=[10], bands_metres=[500])
    assert "not both" in called.error


async def test_traffic_on_a_walk_is_answered_with_a_note_and_stays_core(tool):
    called = await tool("isochrone", origins=HOME, mode="walking", traffic="heavy", bands_minutes=[15])
    basis = called.out["basis"]
    assert basis["tier"] == "core" and "time" not in basis
    assert any(n.startswith("traffic=heavy not used") for n in basis["notes"])
