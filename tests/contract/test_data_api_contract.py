"""Contract tests against the live Data API: every route `DataApiClient`
calls still answers, with the keys the client and the tools read, and is
still in the public spec.

Deselected by default; run them with `pytest -m contract`. They need the
TravelTime keys (TRAVELTIME_APP_ID, TRAVELTIME_API_KEY) and skip without
them. They assert status codes and keys, never values, which move with every
data refresh.
"""

from __future__ import annotations

import re

import h3
import httpx2
import pytest

from traveltime_mcp.clients.data_api import (
    NEAREST_STATION_RADIUS_M,
    WALK_S,
    DataApiClient,
    DataApiError,
)
from traveltime_mcp.config import load_config
from traveltime_mcp.engine.categories import bundled
from traveltime_mcp.engine.pois import bare_id
from traveltime_mcp.engine.transit import BANDS, nearest_by_mode
from traveltime_mcp.tools.resources import BACKEND_ROUTES, DATA_SPEC, LAYER_LABELS

pytestmark = pytest.mark.contract

COUNTRY = "GB"
LAT, LNG = 51.5074, -0.1278
CELLS = sorted(h3.grid_disk(h3.latlng_to_cell(LAT, LNG, 9), 2))


@pytest.fixture
async def poi():
    cfg = load_config()
    if not cfg.has_traveltime:
        pytest.skip("TRAVELTIME_APP_ID and TRAVELTIME_API_KEY are not set")
    client = DataApiClient(app_id=cfg.traveltime_app_id, api_key=cfg.traveltime_api_key, timeout=120)
    yield client
    await client.close()


async def test_catalog(poi):
    got = await poi.catalog()
    assert {"countries", "sources"} <= got.keys()
    country = next(c for c in got["countries"] if c["code"] == COUNTRY)
    assert {"code", "name", "tier", "last_refreshed", "layers"} <= country.keys()
    layer = country["layers"]["environment"]
    assert {"available", "sources"} <= layer.keys()
    source = got["sources"][layer["sources"][0]]
    assert {"name", "publisher", "licence", "vintage", "homepage"} <= source.keys()


async def test_the_catalog_lists_no_unknown_layers(poi):
    """A new layer reaches users only as its raw key and no tool reads it, so a
    key `LAYER_LABELS` lacks means the server has a capability to wire up."""
    live = {k for c in (await poi.catalog())["countries"] for k in c["layers"]}
    unknown = sorted(live - LAYER_LABELS.keys())
    assert not unknown, f"catalog layers the server doesn't know: {unknown}"


async def test_country_at(poi):
    """A change in how `/v1/boundaries/cells` reports a cell's country would put
    every lat/lng in no country."""
    assert await poi.country_at(h3.latlng_to_cell(40.4168, -3.7038, 9)) == "ES"
    # Brighton seafront: the cell's centre is on no country's land polygon.
    assert await poi.country_at("89194a721a7ffff") == "GB"
    # São Paulo: Brazil is served without boundaries, so its catalog box places it.
    assert await poi.country_at(h3.latlng_to_cell(-23.55, -46.63, 9)) == "BR"


async def test_categories(poi):
    got = await poi.categories(country=COUNTRY)
    assert {"groups"} <= got.keys()
    group = got["groups"][0]
    assert {"id", "categories"} <= group.keys()
    assert {"id", "count"} <= group["categories"][0].keys()


async def test_the_bundled_categories_are_all_still_live(poi):
    """The backend drops a retired id to zero rather than removing it, so an
    id in the bundled fallback that the live taxonomy lacks means the
    snapshot needs refreshing: strip the counts from
    `GET /v1/categories?country=GB`, keeping the file's layout."""

    def ids(groups):
        return {
            (level, node["id"])
            for g in groups
            for level, node in [("group", g)]
            + [("category", c) for c in g["categories"]]
            + [("detail", d) for c in g["categories"] for d in c["detail"]]
        }

    live = ids((await poi.categories(country=COUNTRY))["groups"])
    assert ids(bundled()["groups"]) <= live


async def test_population_aggregate(poi):
    got = await poi.population_aggregate(CELLS, country=COUNTRY)
    # `Census.people` reads residents first, then population; the shares and
    # sources come from the reply's `census` and `sources`.
    assert got.population > 0 and got.residents > 0
    assert 0 < got.no_car_share < 1
    assert got.census_source.startswith("ons_census")
    assert got.income_source.startswith("ons_income")


async def test_population_names_a_single_census_source(poi):
    """Germany's one census source comes as a string, not a list."""
    cells = list(h3.grid_disk(h3.latlng_to_cell(52.52, 13.405, 9), 1))
    got = await poi.population_aggregate(cells, country="DE")
    assert got.census_source.startswith("destatis_")


async def test_population_cells(poi):
    got = await poi.population_cells(CELLS, country=COUNTRY)
    # make_map's `demographic` reads the census block's fields per cell.
    assert got.keys() <= set(CELLS)
    assert any(c.no_car_share is not None and c.income_currency for c in got.values())


async def test_place_counts(poi):
    per_cell = await poi.place_counts(CELLS)
    # Market share reads each cell's count by its id.
    assert [r["cell"] for r in per_cell] == CELLS
    [total] = await poi.place_counts(CELLS, group_by="all", include="categories")
    # `count` totals the area; `category_counts` drives the mix and diversity.
    assert total["count"] == sum(r["count"] for r in per_cell)
    assert total["category_counts"]
    [cafes] = await poi.place_counts(CELLS, group_by="all", category="cafe")
    assert cafes["count"] <= total["count"]


async def test_places_in_cells(poi):
    got = await poi.places_in_cells(CELLS)
    first = got["features"][0]
    assert None not in (first["properties"][k] for k in ("id", "name", "category", "verified"))
    assert len(first["geometry"]["coordinates"]) == 2
    # A coarser cell is read as its res-9 children, which the route requires.
    coarse = await poi.places_in_cells([h3.cell_to_parent(CELLS[0], 8)])
    assert coarse["features"]


async def test_places_near_a_point_and_one_place(poi):
    got = await poi.places(near=(LAT, LNG), radius_m=500, limit=5)
    first = got["features"][0]
    # The fields the normaliser reads, with values: a rename shows up as None.
    assert None not in (first["properties"][k] for k in ("id", "name", "category", "verified", "distance_m"))
    assert len(first["geometry"]["coordinates"]) == 2
    assert got["truncated"] is True  # more than 5 lie within 500 m of the centre
    # As a row's bare id reaches it: the UUID and the country.
    one = await poi.place(bare_id(first["properties"]["id"]), country=COUNTRY)
    assert one["id"] == first["properties"]["id"]
    assert {
        "name",
        "brand",
        "category",
        "categories",
        "lat",
        "lng",
        "verified",
        "verified_by",
        "listed_by",
        "updated_at",
    } <= one.keys()
    assert {"street", "city", "postcode"} <= one["address"].keys()


async def test_verified_keeps_only_confirmed_pois(poi):
    every = await poi.places(near=(LAT, LNG), radius_m=500, limit=200)
    got = await poi.places(near=(LAT, LNG), radius_m=500, verified=True, limit=200)
    assert not all(f["properties"]["verified"] for f in every["features"])
    assert got["features"] and all(f["properties"]["verified"] for f in got["features"])


async def test_places_by_name_in_a_box_and_by_brand(poi):
    named = await poi.places(query="Tesco", country=COUNTRY, limit=3)
    assert named["features"] and named["truncated"] is True
    boxed = await poi.places(bbox="51.50,-0.13,51.51,-0.12", limit=5)
    assert boxed["features"]
    # A brand takes its longer names, so one request finds every format.
    family = await poi.places(near=(LAT, LNG), radius_m=5000, brand="Tesco", limit=500)
    assert len({f["properties"]["brand"] for f in family["features"]}) > 1


async def test_boundaries(poi):
    assert await poi.boundary_types(country=COUNTRY)
    [found, *_] = await poi.boundaries(country=COUNTRY, q="Camden")
    assert {"id", "name", "type", "parent"} <= found.keys()

    camden = await poi.boundary("gb-camden")
    assert {"id", "name", "type"} <= camden.keys()
    assert camden["cells"] and {h3.get_resolution(c) for c in camden["cells"]} == {9}
    # A whole country is past the 100,000 cells a boundary is read with.
    assert (await poi.boundary(COUNTRY.lower()))["cells"] is None

    inside = await poi.boundaries(parent="gb-camden")
    assert inside and all(b["parent"]["id"] for b in inside)
    rows = await poi.boundary_populations(camden["cells"], type=inside[0]["type"])
    assert rows and {"boundary", "population", "census", "cell_count"} <= rows[0].keys()
    assert "residents" in rows[0]["census"]
    assert {r["boundary"]["id"] for r in rows} <= {b["id"] for b in inside}


async def test_custom_score_cells(poi):
    """rank_cells checks the walk to a category and reads its rankable ones."""
    assert "proximity.walk_s.food_and_drink" in await poi.custom_score_fields(country=COUNTRY)
    got = await poi.custom_score_cells(
        CELLS, {"near": {"field": "proximity.walk_s.food_and_drink", "max": 600}}
    )
    assert [r["cell"] for r in got] == CELLS
    assert {"met", "value"} <= got[0]["checks"]["near"].keys()


@pytest.mark.parametrize("lat_lng", [(51.5, -0.12), (52.52, 13.405), (-23.55, -46.63)])
async def test_transit_totals(poi, lat_lng):
    """Central London, Berlin and São Paulo (a transport-only country) each
    have stations and lines in a few cells."""
    cells = list(h3.grid_disk(h3.latlng_to_cell(*lat_lng, 9), 2))
    got = await poi.transit_totals(cells)
    assert got["stations"] > 0 and got["lines"] > 0, got


async def test_transit_lines_in_cells(poi):
    """The transit tool names an area's lines by mode and operator."""
    line = (await poi.transit_in_cells("lines", CELLS))[0]
    assert {"id", "name", "mode", "operator", "trips_per_hour"} <= line.keys()


async def test_transit_presence_and_modes(poi):
    """The presence probe, and the catalog's mode names."""
    assert await poi.has_transit_data(COUNTRY) is True
    assert {"bus", "rail", "underground"} <= set(await poi.transit_modes(country=COUNTRY))


async def test_transit_presence_where_the_catalog_cant_vouch(poi, monkeypatch):
    """With the catalog unable to vouch, the country page's `modes` decides."""

    async def unlisted(country):
        return None

    monkeypatch.setattr(poi, "catalog_country", unlisted)
    assert await poi.has_transit_data(COUNTRY) is True


async def test_nearest_station(poi):
    # Every station mode the country lists is one the transit routes know.
    modes = await poi.transit_modes(country=COUNTRY)
    got = await nearest_by_mode(poi, lat=LAT, lng=LNG, country=COUNTRY)
    assert {n.mode for n in got} == set(modes)
    # The backend's own rows: each served by the mode asked, with its place.
    for mode in modes:
        (row,) = await poi.stations_near(
            lat=LAT, lng=LNG, radius_m=NEAREST_STATION_RADIUS_M, limit=1, mode=mode
        )
        assert mode in row["modes"] and {"id", "name", "lat", "lng"} <= row.keys(), mode


async def test_road_access_near_a_point_and_in_a_box(poi):
    near = await poi.road_access(near=(LAT, LNG), radius_m=50_000, limit=3)
    assert near["results"] and near["truncated"]
    in_box = await poi.road_access(bbox="51.40,-1.05,51.50,-0.90", limit=10)
    for r in (*near["results"], *in_box["results"]):
        assert r["type"] in ("entry", "exit") and r["road"] and r["cell"], r
    assert all(r["distance_m"] is not None for r in near["results"])
    entries = await poi.road_access(near=(LAT, LNG), radius_m=50_000, type="entry", limit=10)
    assert {r["type"] for r in entries["results"]} == {"entry"}


async def test_road_access_outside_its_countries_is_refused(poi):
    with pytest.raises(DataApiError, match="not KE"):
        await poi.road_access(near=(-1.29, 36.82), radius_m=20_000, limit=1)


@pytest.mark.parametrize("target", ["transit_stop", "train_station", "metro_station", "bus_stop"])
async def test_walkable_cells(poi, target):
    """Each kind of stop a station type maps to is one the walking reach knows."""
    got = await poi.walkable_cells(CELLS, target=target)
    assert got and got <= set(CELLS)


async def test_walkable_cells_tells_no_reach_data_from_nobody_covered(poi):
    """Brazil carries transit but no walking reach: every cell would read
    uncovered. A Highland moor has the reach, and nobody near a stop."""
    brazil = list(h3.grid_disk(h3.latlng_to_cell(-23.55, -46.63, 9), 1))
    with pytest.raises(DataApiError, match="walking-reach data isn't available"):
        await poi.walkable_cells(brazil, target="transit_stop")
    moor = list(h3.grid_disk(h3.latlng_to_cell(57.5, -4.9, 9), 1))
    assert await poi.walkable_cells(moor, target="transit_stop") == set()


@pytest.mark.parametrize(("country", "lat_lng"), [("GB", (51.54, -0.14)), ("DE", (52.52, 13.405))])
async def test_the_walking_reach_counts_the_census_residents(poi, country, lat_lng):
    """The national share is on the reach's population and an area's on census
    residents; "same measure" beside it holds only while the two agree."""
    cells = list(h3.grid_disk(h3.latlng_to_cell(*lat_lng, 9), 6))
    page = await poi._request(
        "POST",
        "/v1/proximity/cells",
        json={
            "cells": cells,
            "covered_by": f"walk.transit_stop:{WALK_S}",
            "group_by": "all",
        },
    )
    agg = await poi.population_aggregate(cells, country=country)
    assert page["results"][0]["population"] == agg.residents


@pytest.mark.parametrize("country", ["GB", "DE"])
async def test_national_coverage(poi, country):
    assert 50 < await poi.national_coverage(country, target="transit_stop") <= 100


async def test_a_ranked_division_resolves_as_a_boundary(poi):
    got = await poi.coverage_by_boundary("GB", type="borough", target="transit_stop")
    assert len(got) > 100
    smallest = min((r for r in got if r.population), key=lambda r: r.population)
    boundary = await poi.boundary(smallest.id)
    assert (boundary["id"], boundary["type"]) == (smallest.id, "borough")


async def test_transit_stations_in_cells(poi):
    station = (await poi.transit_in_cells("stations", CELLS))[0]
    assert {"id", "name", "modes", "cell", "line_count"} <= station.keys()


async def test_pt_search_station_and_line(poi):
    """Name search, then the station and line records its ids open: the
    frequencies and stop lists `transit` reads."""
    got = await poi.pt_search("Leeds", country=COUNTRY, limit=5)
    station = got["stations"][0]
    assert {"id", "name", "modes", "lat", "lng", "line_count", "trips_per_week"} <= station.keys()
    assert {"id", "name", "operator", "mode"} <= got["lines"][0].keys()

    detail = await poi.pt_station(station["id"])
    assert {"id", "name", "modes", "lat", "lng", "trips_per_hour", "trips_per_week"} <= detail.keys()
    assert "am_peak" in detail["trips_per_hour"]
    assert {"id", "lat", "lng", "distance_m"} <= detail["nearby"][0].keys()
    line = detail["lines"][0]
    assert {"id", "name", "operator", "mode"} <= line.keys() and "name" in line["operator"]
    assert set(BANDS) <= line["trips_per_hour"].keys()
    assert any(x["trips_per_hour"]["am_peak"] for x in detail["lines"])

    record = await poi.pt_line(line["id"])
    first = record["stops"][0]
    assert {"station", "lat", "lng", "sequence", "mode", "variant_share", "interchange_count"} <= first.keys()
    assert {"id", "name"} <= first["station"].keys()


async def test_an_area_station_id_opens_on_the_transit_routes(poi):
    """An area's station, as the tools carry it, opens with `pt_station`: a
    catchment's frequencies are read that way."""
    sid = (await poi.transit_in_cells("stations", CELLS))[0]["id"]
    assert (await poi.pt_station(sid))["id"] == sid


async def test_environment_aggregate(poi):
    got = await poi.environment_aggregate(CELLS)
    assert "road_lden_db" in got["noise"] and "zone" in got["flood"]
    assert {"no2_ugm3", "pm25_ugm3"} <= got["air_quality"].keys()
    assert "per_1000" in got["crime"] and "gigabit_share" in got["broadband"]
    [nation] = got["deprivation"]["by_nation"].values()
    assert nation["population_share_by_decile"]
    assert isinstance(got["sources"]["deprivation"], str)


async def test_environment_cells(poi):
    rows = await poi.environment_cells(CELLS[:3])
    assert [r["cell"] for r in rows] == CELLS[:3]
    assert {"road_lden_db", "max_lden_db"} <= rows[0]["noise"].keys()


async def test_land_cover(poi):
    """Each cell's open space, which the map shows as a share, never exceeds
    the cell; the spaces come largest first."""
    got = await poi.land_cover(CELLS)
    assert [r["cell"] for r in got["cells"]] == CELLS
    assert all("green_m2" in r for r in got["cells"])
    for row in got["cells"]:
        assert row["open_space_m2"] <= h3.cell_area(row["cell"], "m^2")
    areas = [s["area_m2"] for s in got["spaces"]]
    assert areas and areas == sorted(areas, reverse=True)
    assert {"name", "class", "cells_in_search"} <= got["spaces"][0].keys()


def test_every_route_called_is_public_and_current():
    """The routes the reference lists (and the client calls) are still in the
    public spec and not deprecated, so an API change fails here first."""
    paths = httpx2.get(DATA_SPEC, timeout=30).raise_for_status().json()["paths"]
    public = {
        re.sub(r"\{[^}]*\}", "{}", path)
        for path, ops in paths.items()
        if not any(op.get("deprecated") for op in ops.values() if isinstance(op, dict))
    }
    called = {
        re.sub(r"\{[^}]*\}", "{}", path)
        for _, routes, _ in BACKEND_ROUTES
        for path in re.findall(r"`([^`]+)`", routes)
    }
    assert called <= public, sorted(called - public)
