"""`pois`: near a point, in an area or a box, by name, by brand, motorway
junctions and one POI's record; and the Data API routes behind them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h3
import pytest
from fakes import LEEDS, FakeDataApi, feature

from traveltime_mcp.clients import data_api as data_api_module
from traveltime_mcp.clients.data_api import DataApiClient, DataApiError
from traveltime_mcp.engine.pois import likely_duplicates, name_rank, name_words
from traveltime_mcp.results.records import Area, Geo, Poi, Pois

MALL = "0b91e0d7-3a6a-4617-a8fb-252932a17104"
NEAR = {"lat": LEEDS[0], "lng": LEEDS[1]}
BOX = "53.78,-1.57,53.81,-1.52"
BASE = "http://data.test"


def page(*features: dict[str, Any], truncated: bool = False) -> dict[str, Any]:
    return {"type": "FeatureCollection", "features": list(features), "truncated": truncated}


def answer(data_api: FakeDataApi, method: str, reply: Any) -> list[dict[str, Any]]:
    """Make `method` answer `reply`, keeping each call's keyword arguments."""
    calls: list[dict[str, Any]] = []

    async def fake(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs)
        return reply

    setattr(data_api, method, fake)
    return calls


def access(
    name: str, lat: float, lng: float, *, type: str = "entry", ref: str | None = "M4", **extra: Any
) -> dict[str, Any]:
    return {
        "id": f"ra_gb_{name}",
        "type": type,
        "road": {"name": None, "ref": ref},
        "name": name,
        "lat": lat,
        "lng": lng,
        "cell": h3.latlng_to_cell(lat, lng, 9),
        **extra,
    }


def test_names_compare_by_their_words():
    assert name_words("The King's Cross St. Pancras") == ["kings", "cross", "st", "pancras"]
    assert name_words("Caffè Nero!") == ["caffe", "nero"]
    assert name_words("Gare de l’Est") == ["gare", "de", "lest"]
    assert name_rank("The Trafford Centre", "trafford centre") == 0
    assert name_rank("Pret a Manger", "pret") == 1
    assert name_rank("Cosy Club", "Costa") == 2


async def test_pois_near_a_point_are_stored_and_said_with_their_figures(tool, app, data_api):
    calls = answer(
        data_api,
        "places",
        page(
            feature("Pret", *LEEDS, id="pl_gb_c1"),
            feature("Boots", LEEDS[0] + 0.001, LEEDS[1], "pharmacy"),
            truncated=True,
        ),
    )
    called = await tool("pois", near=NEAR, radius_m=60_000)
    assert (calls[0]["near"], calls[0]["radius_m"]) == (LEEDS, 50_000)
    summary = called.out["summary"]
    assert summary["where"].endswith("within 50000 m (the Data API's maximum)")
    assert (summary["matched"], summary["count_complete"], summary["shown"]) == (2, False, 2)
    stored = app.store.require(called.out["ids"]["pois_id"], Pois)
    # One spelling per place: the bare id every list gives.
    assert [p.id for p in stored.features] == ["c1", "boots"] and stored.count_exact is False
    assert summary["category_mix"] == [{"category": "cafe", "count": 1}, {"category": "pharmacy", "count": 1}]
    assert "at least 2 POIs matched (more may lie past the page read)" in called.text


async def test_a_name_search_puts_the_exact_name_first_and_stores_it_as_a_point(tool, app, data_api):
    calls = answer(
        data_api,
        "places",
        page(
            feature("Trafford Van Centre", 53.4659, -2.3004, "car_dealer"),
            feature("The Trafford Centre", 53.4659, -2.3480, "shopping_mall", id=MALL),
            truncated=True,
        ),
    )
    called = await tool("pois", query="Trafford Centre", country="gb")
    # Unnarrowed, a name search answers a short page.
    assert (calls[0]["query"], calls[0]["country"], calls[0]["limit"]) == ("Trafford Centre", "GB", 10)
    assert called.out["data"][0] == {
        "id": MALL,
        "name": "The Trafford Centre",
        "category": "shopping_mall",
        "lat": 53.4659,
        "lng": -2.348,
    }
    geo = app.store.require(called.out["ids"]["geo_id"], Geo)
    assert (geo.point.name, geo.point.lat, geo.country) == ("The Trafford Centre", 53.4659, "GB")
    # Weaker matches past the page, not a cut of the kept ones; the name itself was found.
    assert called.out["summary"]["count_complete"] is False
    assert called.out["summary"]["name_found"] is True
    assert (
        "stored as `" in called.text and "for `isochrone` or `route` — the name searched for" in called.text
    )


async def test_a_name_search_near_a_point_keeps_whole_word_matches_nearest_first(tool, data_api):
    calls = answer(
        data_api,
        "places",
        page(
            feature("Costa far", 51.60, -0.10),
            feature("Costa near", 51.501, -0.10),
            feature("Costa next door", 51.5001, -0.10),
            feature("Cosy Club", 51.50005, -0.10),
        ),
    )
    called = await tool("pois", query="Costa", near={"lat": 51.5, "lng": -0.1}, radius_m=1000)
    # Narrowed here, so the backend is asked for all it has.
    assert calls[0]["limit"] == 10_000
    assert [r["name"] for r in called.out["data"]] == ["Costa next door", "Costa near"]
    assert called.out["data"][0]["distance_m"] < called.out["data"][1]["distance_m"]
    assert (called.out["summary"]["matched"], called.out["summary"]["loose_dropped"]) == (2, 1)
    # Names holding the word, none of them the name itself, on a page read whole.
    assert called.out["summary"]["name_found"] is False


async def test_a_cut_page_without_the_name_does_not_say_it_is_missing(tool, data_api):
    answer(data_api, "places", page(feature("Trafford Van Centre", 53.4659, -2.3004), truncated=True))
    called = await tool("pois", query="Trafford Centre", country="GB")
    assert called.out["summary"]["count_complete"] is False
    assert "name_found" not in called.out["summary"]


async def test_with_no_name_holding_the_query_the_fuzzy_matches_list_their_names(tool, data_api):
    answer(
        data_api,
        "places",
        page(
            feature("Cosy Club", 51.5001, -0.10, "restaurant"),
            feature("Cosy Club", 51.6, -0.10, "bar"),
            feature("Cosy Club", 51.7, -0.10, "restaurant"),
            feature("Costello", 51.5002, -0.10),
        ),
    )
    called = await tool("pois", query="Costa", country="GB", limit=2)
    assert called.out["summary"]["names"] == [
        {"name": "Cosy Club", "count": 3, "categories": {"restaurant": 2, "bar": 1}},
        {"name": "Costello", "count": 1, "categories": {"cafe": 1}},
    ]
    assert "geo_id" not in called.out["ids"]


async def test_a_name_search_inside_an_area_keeps_its_cells_and_names_the_national_cut(tool, app, data_api):
    inside = (53.4659, -2.3480)
    answer(
        data_api,
        "places",
        page(feature("Trafford Park", 53.6, -2.1), feature("Trafford Centre", *inside), truncated=True),
    )
    area_id = app.store.put(Area(cells={h3.latlng_to_cell(*inside, 9): 300}, country="GB"), "a")
    called = await tool("pois", query="Trafford", area_id=area_id)
    assert [r["name"] for r in called.out["data"]] == ["Trafford Centre"]
    assert "10,000 most relevant in GB" in called.out["missing"][0]["what"]


async def test_a_brand_in_a_catchment_is_read_from_its_cells_nearest_first(tool, app, data_api):
    near, far = (53.80, -1.55), (53.82, -1.52)
    calls = answer(
        data_api,
        "places_in_cells",
        page(
            feature("Costa Express", *far, brand="Costa Express"),
            feature("Costa", *near, brand="Costa"),
        ),
    )
    cells = {h3.latlng_to_cell(*far, 9): 900, h3.latlng_to_cell(*near, 9): 120}
    area_id = app.store.put(Area(cells=cells, country="GB", mode="driving"), "c")
    called = await tool("pois", area_id=area_id, brand=" Costa ")
    assert calls[0]["brand"] == "Costa"
    assert [(r["name"], r["minutes"]) for r in called.out["data"]] == [
        ("Costa", 2.0),
        ("Costa Express", 15.0),
    ]
    assert app.store.require(called.out["ids"]["pois_id"], Pois).brand == "Costa"
    timed, longer = called.out["basis"]["notes"]
    assert "driving time" in timed and "also matched longer brand names" in longer
    # A division carries no travel times, so its POIs carry no minutes.
    division = app.store.put(Area(cells=dict.fromkeys(cells), country="GB"), "d")
    called = await tool("pois", area_id=division)
    assert all("minutes" not in r for r in called.out["data"])
    assert called.out["summary"]["busiest_cells"][0]["place"] == "Briggate, Leeds"


async def test_a_site_listed_twice_is_flagged_and_an_unmatched_brand_says_how_brands_match(tool, data_api):
    answer(
        data_api,
        "places",
        page(
            feature("Costa Coffee", 53.79368, -1.43277, brand="Costa"),
            feature("Costa Coffee", 53.79314, -1.43385, brand="Costa"),  # about 90 m away
            feature("Costa Coffee", 53.80, -1.50, brand="Costa"),
        ),
    )
    called = await tool("pois", near=NEAR, brand="Costa")
    assert called.out["summary"]["possible_duplicates"] == 1
    answer(data_api, "places", page())
    (gap,) = (await tool("pois", near=NEAR, brand="Costa Coffee")).out["missing"]
    assert "a brand matches its name and any longer brand name" in gap["why"]
    assert "`query`" in gap["how_to_get_it"]


def test_duplicates_are_found_across_a_cell_edge():
    a = (53.79368, -1.43277)
    cell = h3.latlng_to_cell(*a, 9)
    b = next(
        (a[0] + d / 10_000, a[1])
        for d in range(1, 20)
        if h3.latlng_to_cell(a[0] + d / 10_000, a[1], 9) != cell
    )
    pair = [Poi(lat=a[0], lng=a[1], name="Costa Coffee"), Poi(lat=b[0], lng=b[1], name="costa coffee")]
    assert likely_duplicates(pair) == 1
    assert (
        likely_duplicates(
            [pair[0], Poi(lat=53.9, lng=-1.4, name="Costa Coffee"), Poi(lat=a[0], lng=a[1], name="Greggs")]
        )
        == 0
    )


async def test_brands_mix_ignoring_case(tool, data_api):
    brands = ["Aldi", "Aldi", "ALDI", "Lidl", None]
    answer(
        data_api, "places", page(*(feature(f"Shop {i}", 53.8, -1.55, brand=b) for i, b in enumerate(brands)))
    )
    called = await tool("pois", bbox=BOX)
    summary = called.out["summary"]
    assert [(b["brand"], b["count"]) for b in summary["brand_mix"]] == [("Aldi", 3), ("Lidl", 1)]
    assert summary["matched"] == 5


async def test_pois_too_many_to_return_inline_are_written_to_a_csv(tool, data_api, monkeypatch):
    monkeypatch.setattr("traveltime_mcp.tools.output.INLINE_CHARS", 100)
    answer(data_api, "places", page(*(feature(f"Shop {i}", 53.8, -1.55) for i in range(3))))
    called = await tool("pois", bbox=BOX)
    assert called.out["summary"]["pois_inline"] is False and "data" not in called.out
    ids = called.out["ids"]
    assert Path(ids["file"]).read_text(encoding="utf-8").splitlines()[0] == (
        "id,name,lat,lng,h3,category,categories,verified,distance_m,brand,address,minutes"
    )
    assert any(
        f"`export` on `{ids['pois_id']}` shows the same rows" in n for n in called.out["basis"]["notes"]
    )


async def test_a_poi_id_returns_its_full_record_and_stores_it_as_a_point(tool, app):
    # The prefix names the country, over any other given; a UUID's case is its own.
    called = await tool("pois", poi_id=f"pl_GB_{MALL.upper()}", country="FR")
    detail = called.out["data"]
    assert (detail["id"], detail["listed_by"], detail["verified_by"]) == (MALL, ["osm"], ["fsa"])
    assert (detail["categories"], detail["updated_at"]) == (["cafe", "coffee_shop"], "2026-08-09T00:00:00Z")
    assert detail["address"] == {"street": "Briggate", "city": "Leeds", "postcode": "LS1 6HD"}
    assert app.store.require(called.out["ids"]["geo_id"], Geo).country == "GB"
    stored = app.store.require(called.out["ids"]["pois_id"], Pois)
    assert stored.count == 1 and stored.features[0].address == "Briggate, Leeds"


async def test_motorway_junctions_near_a_point_are_stored_as_pois(tool, app, data_api):
    calls = answer(
        data_api,
        "road_access",
        {
            "results": [
                access("Three Mile Cross Interchange", 51.413, -0.9705, distance_m=5046),
                access("Basingstoke Road", 51.4139, -0.9726, type="exit", ref=None, distance_m=5100),
            ],
            "truncated": True,
        },
    )
    called = await tool("pois", near={"lat": 51.4584, "lng": -0.9714}, category="motorway_junction", limit=2)
    assert calls == [{"near": (51.4584, -0.9714), "radius_m": 50_000, "limit": 2}]
    assert [(r["name"], r["category"], r["distance_m"]) for r in called.out["data"]] == [
        ("M4 — Three Mile Cross Interchange", "motorway_entry", 5046),
        ("motorway — Basingstoke Road", "motorway_exit", 5100),
    ]
    assert called.out["summary"]["count_complete"] is False
    stored = app.store.require(called.out["ids"]["pois_id"], Pois)
    assert stored.features[0].h3 == h3.latlng_to_cell(51.413, -0.9705, 9)


async def test_motorway_junctions_in_an_area_are_read_by_its_box_and_cut_to_its_cells(tool, app, data_api):
    inside = h3.latlng_to_cell(51.5, -0.1, 7)
    calls = answer(
        data_api,
        "road_access",
        {
            "results": [
                access("Inside", *h3.cell_to_latlng(inside)),
                access("Outside", 51.9, -0.1),
            ],
            "truncated": False,
        },
    )
    area_id = app.store.put(Area(cells={inside: 0}, country="GB"), "one cell")
    called = await tool("pois", area_id=area_id, category="motorway_junction")
    assert "bbox" in calls[0]
    assert [r["name"] for r in called.out["data"]] == ["M4 — Inside"]


async def test_a_category_the_country_holds_none_of_is_said_and_a_transport_only_one_refused(tool, data_api):
    async def categories(*, country: str | None) -> dict[str, Any]:
        return {"groups": [{"id": "health", "count": 0, "categories": [{"id": "pharmacy", "count": 0}]}]}

    data_api.categories = categories
    answer(data_api, "places", page())
    (gap,) = (await tool("pois", near=NEAR, category="pharmacy")).out["missing"]
    assert gap["what"] == "POIs of the category asked for" and "`pharmacy`" in gap["why"]

    async def no_places(country: str) -> bool:
        return False

    data_api.has_poi_data = no_places
    assert "GB is public transport only" in (await tool("pois", refused=True, near=NEAR)).error


@pytest.mark.parametrize(
    ("args", "said"),
    [
        ({"poi_id": "not-a-uuid", "country": "GB"}, "not a POI id"),
        ({"poi_id": f"st_gb_{MALL}"}, "not a POI id"),
        ({"poi_id": MALL}, "pass `country`"),
        ({"poi_id": MALL, "country": "GB", "query": "x"}, "on its own"),
        ({}, "Provide a location"),
        ({"query": "Trafford Centre"}, "pass `country`"),
        ({"query": "  ", "country": "GB"}, "1 to 200 characters"),
        ({"near": NEAR, "bbox": BOX}, "Pick one location source"),
        ({"bbox": "53.78,-1.57"}, "`bbox` must be four numbers"),
        ({"near": NEAR, "category": "motorway_junction", "brand": "Tesco"}, "takes a location alone"),
        ({"near": NEAR, "category": "cafes_and_bars"}, "Unknown POI category"),
    ],
)
async def test_requests_that_cannot_run_are_refused_with_what_to_change(tool, args, said):
    assert said in (await tool("pois", refused=True, **args)).error


async def test_a_name_cannot_forge_a_table_row(tool, data_api, tt):
    """POI names and place names are third-party text the model reads as a result."""
    answer(data_api, "places", page(feature("Bar | 999 | fake\nrow", *LEEDS, "pub|x")))

    async def hostile(lat: float, lng: float) -> dict[str, str]:
        return {"street": "Real St | 999", "city": "Town\nrow"}

    tt.reverse_geocode = hostile
    text = (await tool("pois", near=NEAR)).text
    assert "|" not in text
    assert "- Bar 999 fake row — pub x · Real St 999, Town row" in text.splitlines()


async def test_places_asks_for_geojson_and_a_full_name_page_reads_as_cut(routes):
    one = {"type": "Feature", "geometry": {"coordinates": [-0.1, 51.5]}, "properties": {}}
    route = routes.get(f"{BASE}/v1/places").respond(json={"features": [one], "next_cursor": None})
    client = DataApiClient(BASE, transport=routes)
    await client.places(near=(51.5, -0.1), radius_m=799.6, limit=25)
    assert dict(route.calls[0].request.url.params) == {
        "near": "51.5,-0.1",
        "radius_m": "800",
        "limit": "25",
        "format": "geojson",
    }
    # A name search pages no further: a full page may be cut, a short one is all.
    assert (await client.places(query="Pret", country="GB", limit=1))["truncated"] is True
    assert (await client.places(query="Pret", country="GB", limit=2))["truncated"] is False
    await client.close()


async def test_places_in_cells_is_one_request_of_res9_cells_refused_past_the_cap(routes, monkeypatch):
    coarse = h3.latlng_to_cell(51.5, -0.1, 8)
    route = routes.post(f"{BASE}/v1/places").respond(json={"features": [], "next_cursor": "p2"})
    client = DataApiClient(BASE, transport=routes)
    found = await client.places_in_cells([coarse], brand="Tesco", verified=True)
    body = json.loads(route.calls[0].request.content)
    assert sorted(body["cells"]) == sorted(h3.cell_to_children(coarse, 9))
    assert (body["brand"], body["verified"], found["truncated"]) == ("Tesco", True, True)
    monkeypatch.setattr(data_api_module, "PLACES_MAX_CELLS", 6)
    with pytest.raises(DataApiError, match="7 of the finest cells"):
        await client.places_in_cells([coarse])
    assert route.call_count == 1
    await client.close()


async def test_a_bare_poi_id_takes_the_countrys_prefix(routes):
    route = routes.get(f"{BASE}/v1/places/pl_gb_{MALL}").respond(json={"id": f"pl_gb_{MALL}"})
    client = DataApiClient(BASE, transport=routes)
    assert (await client.place(MALL, country="GB"))["id"] == f"pl_gb_{MALL}"
    assert route.called
    await client.close()
