"""`transit`: an area's stations, lines, frequencies and coverage, the nearest
stations to a point, stations and lines by name or id, the division ranking,
and the Data API routes behind them."""

from __future__ import annotations

import json
from typing import Any

import h3
import httpx2
import pytest
from fakes import CENTRE, RING, FakeDataApi

from traveltime_mcp.clients import data_api as data_api_module
from traveltime_mcp.clients.data_api import BoundaryReach, Census, DataApiClient, DataApiError
from traveltime_mcp.render.map_html import Canvas
from traveltime_mcp.results.records import Area, Cells, Geo, Points

A, B = CENTRE, RING[0]
BASE = "http://data.test"


def station(id: str, name: str, *modes: str, cell: str = A, lines: int = 1, **extra: Any) -> dict[str, Any]:
    lat, lng = h3.cell_to_latlng(cell)
    return {
        "id": id,
        "name": name,
        "modes": list(modes),
        "cell": cell,
        "line_count": lines,
        "lat": lat,
        "lng": lng,
        **extra,
    }


def line(
    id: str,
    name: str,
    mode: str,
    am: float | None,
    operator: str = "London Buses",
    weekend: float | None = None,
) -> dict[str, Any]:
    return {
        "id": id,
        "name": name,
        "operator": {"name": operator},
        "mode": mode,
        "trips_per_hour": {"am_peak": am, "interpeak": am, "weekend": weekend},
    }


PICCADILLY = [
    line("l2", "Bakerloo", "underground", 20.0, "London Underground", 8.0),
    line("l9", "Piccadilly", "underground", 24.0, "London Underground", 10.0),
    line("l8", "Night Tube", "underground", None, "London Underground"),
    line("l7", "Victoria", "underground", 6.0, "London Underground", 2.0),
]


@pytest.fixture
def network(data_api: FakeDataApi) -> FakeDataApi:
    """Two modes and three stations over cells A and B; each station's record
    lists the four Piccadilly lines."""
    data_api.stations = [
        station("s1", "Piccadilly Circus", "underground", lines=13),
        station("s2", "Regent Street", "bus", lines=5),
        station("s3", "Beak Street", "bus", cell=B, lines=9),
    ]
    data_api.lines = [
        line("l1", "23 / 23", "bus", 4),
        line("l2", "Bakerloo", "underground", 9, "London Underground"),
    ]
    data_api.read: list[str] = []  # type: ignore[attr-defined]

    async def pt_station(station_id: str) -> dict[str, Any]:
        data_api.read.append(station_id)  # type: ignore[attr-defined]
        found = next(s for s in data_api.stations if s["id"] == station_id)
        return {**found, "trips_per_hour": {"am_peak": 50.0}, "lines": PICCADILLY, "nearby": []}

    data_api.pt_station = pt_station
    return data_api


@pytest.fixture
def area_id(app) -> str:
    return app.store.put(Area(cells={A: 0, B: 0}, country="GB"), "Test area")


def by_type(out: dict[str, Any]) -> dict[str, tuple[int, int | None]]:
    return {t["station_type"]: (t["stations"], t.get("lines")) for t in out["data"]["by_type"]}


def people(data_api: FakeDataApi, census: dict[str, Census]) -> None:
    async def population_cells(cells: list[str], *, country: str | None) -> dict[str, Census]:
        return {c: census[c] for c in cells if c in census}

    data_api.population_cells = population_cells


async def test_an_area_returns_its_stations_frequencies_and_coverage(tool, app, network, area_id):
    called = await tool("transit", area_id=area_id)
    s = called.out["summary"]
    assert (s["stations"], s["cells_served"], s["cells"], s["lines"]) == (3, 2, 2, 2)
    assert (s["coverage_pct"], s["covered_cells"], s["national_coverage_pct"]) == (50.0, 1, 61.0)
    assert by_type(called.out) == {"underground": (1, 1), "bus": (2, 1)}
    # Bus stops are left to the counts: the one non-bus station is read.
    (st,) = called.out["data"]["frequencies"]
    assert network.read == ["s1"]
    assert (st["name"], st["departures_per_hour"], st["minutes"], st["more_lines"]) == (
        "Piccadilly Circus",
        50.0,
        0.0,
        1,
    )
    assert [x["name"] for x in st["lines"]] == ["Piccadilly", "Bakerloo", "Victoria"]
    # A line of the station's own type goes untyped.
    assert not any("mode" in x for x in st["lines"])
    stations = app.store.require(called.out["ids"]["cells_id"], Cells)
    assert {g.id: g.cells for g in stations.groups} == {"bus": {A: 1, B: 1}, "underground": {A: 1}}
    assert {g.id: g.metrics["line_names"] for g in stations.groups} == {
        "bus": ["23"],
        "underground": ["Bakerloo"],
    }
    covered, uncovered = app.store.require(called.out["ids"]["coverage_id"], Cells).groups
    assert (covered.cells, uncovered.cells, uncovered.gap) == ({A: 100}, {B: 100}, True)
    assert called.out["basis"]["population_basis"] == "census residents"
    text = called.text
    assert "3 stations in 2 of 2 cells, on 2 distinct lines" in text
    assert "50.0% of the census residents of `" in text and "Nationally (GB): 61.0%" in text


async def test_include_reads_only_the_parts_it_names(tool, network, area_id):
    called = await tool("transit", area_id=area_id, include=["stations"])
    assert network.read == [] and set(called.out["ids"]) == {"cells_id", "points_id"}
    assert "frequencies" not in called.out["data"] and "coverage_pct" not in called.out["summary"]
    called = await tool("transit", area_id=area_id, include=["coverage"])
    assert set(called.out["ids"]) == {"coverage_id"} and "stations" not in called.out["summary"]
    assert set(called.out["data"]) == {"uncovered_places"}
    # Frequencies alone ask for no lines.
    called = await tool("transit", area_id=area_id, include=["frequencies"])
    assert called.out["data"]["frequencies"] and "lines" not in called.out["summary"]


async def test_an_areas_stations_are_stored_as_pins_rail_before_bus(tool, app, network, area_id):
    network.stations.append(station("s4", "Dalston Junction", "bus", "overground", cell=B))
    called = await tool("transit", area_id=area_id, include=["stations"])
    points = app.store.require(called.out["ids"]["points_id"], Points)
    canvas = Canvas()
    points.map_items(canvas, app.store)
    # Stations before bus stops, each busiest first, so the pin cap cuts bus stops first.
    assert [(m.label, m.icon, m.role) for m in canvas.markers] == [
        ("Piccadilly Circus", "metro", "Station"),
        ("Dalston Junction", "rail", "Station"),
        ("Beak Street", "bus", "Station"),
        ("Regent Street", "bus", "Station"),
    ]
    assert "a pin per station" in called.text


async def test_lines_are_named_by_type_bus_last_and_a_long_list_is_cut(tool, network, area_id):
    network.lines += [line(f"b{n}", str(n), "bus", n) for n in range(100, 130)]
    called = await tool("transit", area_id=area_id, include=["stations"])
    rows = called.out["data"]["by_type"]
    assert [r["station_type"] for r in rows] == ["underground", "bus"]
    # The busiest at AM peak are kept, then read in line order.
    assert rows[1]["named"][0]["names"][:2] == ["118", "119"] and rows[1]["more_lines"] == 19


async def test_a_failed_lines_read_keeps_the_station_counts(tool, app, network, area_id):
    stations = network.transit_in_cells

    async def transit_in_cells(kind: str, cells: list[str]) -> list[dict[str, Any]]:
        if kind == "lines":
            raise DataApiError("Data backend answered 503")
        return await stations(kind, cells)

    network.transit_in_cells = transit_in_cells
    called = await tool("transit", area_id=area_id, include=["stations"])
    (gap,) = called.out["missing"]
    assert gap["what"] == "line counts and names" and "503" in gap["why"]
    assert by_type(called.out) == {"bus": (2, None), "underground": (1, None)}
    groups = app.store.require(called.out["ids"]["cells_id"], Cells).groups
    assert all(g.metrics["lines"] is None and g.metrics["line_names"] is None for g in groups)


async def test_a_generic_station_name_borrows_a_co_located_one_or_reads_as_unnamed(tool, network, area_id):
    def bath(far: bool) -> list[dict[str, Any]]:
        return [
            station("c1", "Bus", "coach", lat=51.37786, lng=-2.35946),
            station("c2", "Bus Station", "bus", lat=51.37785, lng=-2.35930),
            station("c3", "Dorchester Street", "bus", lat=51.3820 if far else 51.37800, lng=-2.35900),
        ]

    network.stations = bath(far=False)
    names = [
        r["name"]
        for r in (await tool("transit", area_id=area_id, include=["stations"])).out["data"]["busiest"]
    ]
    assert 'Dorchester Street (listed as "Bus")' in names
    assert 'Dorchester Street (listed as "Bus Station")' in names
    network.stations = bath(far=True)
    names = [
        r["name"]
        for r in (await tool("transit", area_id=area_id, include=["stations"])).out["data"]["busiest"]
    ]
    assert 'unnamed stop (listed as "Bus")' in names


async def test_a_surveyed_country_reports_an_area_with_no_stations(tool, app, network):
    far = app.store.put(Area(cells={h3.latlng_to_cell(51.5, -0.1, 9): 0}, country="GB"), "far")
    called = await tool("transit", area_id=far, include=["stations"])
    assert (called.out["summary"]["stations"], called.out["data"]) == (0, {"by_type": [], "busiest": []})
    assert "ids" not in called.out


@pytest.mark.parametrize(
    "args",
    [
        {"include": ["stations"]},
        {"lat": 53.8, "lng": -1.55},
        {"query": "Leeds", "country": "GB"},
    ],
)
async def test_an_unsurveyed_country_is_refused_not_reported_as_unserved(tool, data_api, area_id, args):
    data_api.stations = []
    if "include" in args:
        args = {**args, "area_id": area_id}
    assert "Public-transport data isn't available" in (await tool("transit", refused=True, **args)).error


async def test_a_point_gets_the_nearest_station_of_each_type(tool, network):
    looked: list[str] = []

    async def transit_modes(*, country: str) -> list[str]:
        return ["bus", "underground", "ferry"]

    async def stations_near(
        *, lat: float, lng: float, radius_m: int, limit: int, mode: str | None = None
    ) -> list[dict[str, Any]]:
        rows = {
            "bus": station("n2", "Bus Stop", "bus", lat=lat + 0.001, lng=lng),
            "underground": station("n1", "Piccadilly Circus", "underground", lat=lat + 0.003, lng=lng),
        }
        return [rows[mode]] if mode in rows else []

    async def transit_in_cells(kind: str, cells: list[str]) -> list[dict[str, Any]]:
        looked.append(kind)
        return [station("x", "Regent Street", "bus", lat=53.7974, lng=-1.5478)]

    network.transit_modes, network.stations_near = transit_modes, stations_near
    network.transit_in_cells = transit_in_cells
    called = await tool("transit", lat=53.7965, lng=-1.5478)
    assert called.out["data"] == [
        {"station_type": "bus", "station": 'Regent Street (listed as "Bus Stop")', "distance_m": 111},
        {"station_type": "underground", "station": "Piccadilly Circus", "distance_m": 334},
    ]
    # One look around, for the one generic name.
    assert looked == ["stations"]
    assert called.out["summary"]["station_types"] == 2


async def test_frequencies_read_rail_before_coach_and_a_bus_only_area_its_busiest_stops(
    tool, network, area_id
):
    network.stations = [
        station("coach", "Coach Stop", "coach", lines=30),
        station("both", "Interchange", "bus", "coach", lines=40),
        station("rail", "Halt", "rail", lines=2),
        station("bus", "Stop", "bus", lines=50),
    ]
    await tool("transit", area_id=area_id, include=["frequencies"])
    assert network.read == ["rail", "both", "coach"]
    network.read.clear()
    network.stations = [station(f"b{n}", f"Stop {n}", "bus", lines=n) for n in range(2, 15)]
    network.stations.append(station("b1", "Tram stop", "bus", "tram", lines=1))
    called = await tool("transit", area_id=area_id, include=["frequencies"], station_type="bus")
    assert network.read == [f"b{n}" for n in range(14, 4, -1)]
    gap = next(m for m in called.out["missing"] if "more stations" in m["what"])
    assert gap["what"] == "frequencies at 4 more stations (3 bus, 1 bus + tram)"
    assert 'station_type="bus"' in gap["how_to_get_it"]


async def test_a_station_route_that_is_down_is_given_up_on_after_three(tool, network, area_id):
    network.stations = [station(f"r{n}", f"Rail {n}", "rail", lines=10 - n) for n in range(8)]

    async def down(station_id: str) -> dict[str, Any]:
        network.read.append(station_id)
        raise DataApiError("The Data API isn't available for this request just now; try again shortly.")

    network.pt_station = down
    called = await tool("transit", area_id=area_id, include=["stations", "frequencies"])
    assert len(network.read) == 3 and called.out["summary"]["stations"] == 8
    (gap,) = called.out["missing"]
    assert gap["what"] == "frequencies at 8 station(s)" and "try again shortly" in gap["why"]


async def test_frequency_rows_shed_lines_before_they_overflow_inline(tool, network, area_id):
    network.stations = [station(f"r{n}", f"Rail {n}", "rail", lines=40 - n) for n in range(20)]
    many = [line(f"x{n}", "A very long line name " * 12 + str(n), "rail", n) for n in range(1, 40)]

    async def pt_station(station_id: str) -> dict[str, Any]:
        return {**station(station_id, "Rail", "rail"), "lines": many}

    network.pt_station = pt_station
    rows = (await tool("transit", area_id=area_id, include=["frequencies"])).out["data"]["frequencies"]
    assert rows and all(len(r["lines"]) <= 1 for r in rows) and rows[0]["more_lines"] == 38


async def test_a_name_search_ranks_the_exact_name_first_and_stores_it(tool, app, network):
    searched: list[str] = []
    found = {
        "leeds": {
            "stations": [station("bus1", "Leeds Road", "bus"), station("rail1", "Leeds", "rail")],
            "lines": [line("ly", "Leeds ↔ York", "rail", 3.0)],
        },
        "pancras": {"stations": [station("kx", "King's Cross St. Pancras", "underground")], "lines": []},
        "hackney": {"stations": [station("hd", "Hackney Downs", "rail")], "lines": []},
        "victoria": {"stations": [station("vs", "Victoria", "bus")], "lines": [PICCADILLY[3]]},
        "york": {
            "stations": [station("bus2", "York Road", "bus")],
            "lines": [line("ly", "Leeds ↔ York", "rail", 3.0)],
        },
    }
    network.stations += [s for f in found.values() for s in f["stations"]]

    async def pt_search(query: str, *, country: str, limit: int) -> dict[str, Any]:
        searched.append(query)
        return found.get(query, {"stations": [], "lines": []})

    network.pt_search = pt_search
    called = await tool("transit", query=" leeds ", country="gb")
    assert [s["station_id"] for s in called.out["data"]["stations"]] == ["rail1", "bus1"]
    # A station named as asked lists its own lines, not those named after it.
    assert [x["line_id"] for x in called.out["data"]["lines"]] == ["l9", "l2", "l7", "l8"]
    assert called.out["summary"] == {
        "query": "leeds",
        "country": "GB",
        "stations": 2,
        "lines": 4,
        "loose": False,
    }
    geo = app.store.require(called.out["ids"]["geo_id"], Geo)
    assert (geo.point.name, geo.country) == ("Leeds", "GB")
    # The station's lines past `limit` are counted, as its station_id view counts them.
    called = await tool("transit", query="leeds", country="GB", limit=3)
    assert len(called.out["data"]["lines"]) == 3 and called.out["summary"]["lines"] == 4
    assert "4 lines calling at Leeds" in called.text and "… 1 more lines" in called.text
    assert any("the top station's own" in n for n in called.out["basis"]["notes"])
    called = await tool("transit", query="york", country="GB")
    assert [x["line_id"] for x in called.out["data"]["lines"]] == ["ly"]
    # A line named as asked keeps the search on names.
    called = await tool("transit", query="victoria", country="GB")
    assert [x["line_id"] for x in called.out["data"]["lines"]] == ["l7"]
    # An empty search retries on its longest word, and keeps a top match holding every word.
    called = await tool("transit", query="kings cross st pancras", country="GB")
    assert searched[-2:] == ["kings cross st pancras", "pancras"]
    assert called.out["summary"]["loose"] is True and called.out["ids"]["geo_id"]
    assert any("'pancras'" in n for n in called.out["basis"]["notes"])
    # One missing a word of the query is not stored.
    called = await tool("transit", query="Hackney Wick Stn", country="GB")
    assert "ids" not in called.out
    (gap,) = (await tool("transit", query="Atlantis", country="GB")).out["missing"]
    assert "Atlantis" in gap["what"] and "pois" in gap["how_to_get_it"]


async def test_a_station_lists_its_lines_by_frequency_and_the_stations_beside_it(tool, app, data_api):
    data_api.stations.append(station("st2", "Leeds Bus", "bus", distance_m=40.4))
    data_api.lines = PICCADILLY
    called = await tool("transit", station_id="st_gb_s1", limit=3)
    s = called.out["summary"]
    assert (s["name"], s["departures_per_hour"], s["more_lines"]) == ("Leeds", 12.0, 1)
    assert [x["name"] for x in s["lines"]] == ["Piccadilly", "Bakerloo", "Victoria"]
    assert [(n["station_id"], n["distance_m"]) for n in called.out["data"]] == [("st2", 40)]
    assert app.store.require(called.out["ids"]["geo_id"], Geo).point.name == "Leeds"
    data_api.lines = [PICCADILLY[2]]
    called = await tool("transit", station_id="st_gb_s1")
    assert called.out["missing"][0]["what"] == "frequencies for 1 of the lines shown"


async def test_a_line_gives_its_frequencies_and_stores_its_placed_stops(tool, app, data_api):
    called = await tool("transit", line_id="ln_gb_ly")
    s = called.out["summary"]
    assert (s["name"], s["stops"], s["country"], s["trips_per_hour"]["am_peak"]) == (
        "Leeds - York",
        3,
        "GB",
        3.0,
    )
    assert called.out["data"][0] == {
        "station_id": "st1",
        "name": "Leeds",
        "mode": "rail",
        "sequence": 0,
        "variant_share": 1.0,
        "interchange_count": 2,
    }
    points = app.store.require(called.out["ids"]["points_id"], Points)
    assert [p.name for p in points.points] == ["Leeds", "York"]
    assert [(u.input, u.reason, u.row) for u in points.unplaced] == [("Nowhere", "no coordinates", None)]
    assert called.out["missing"][0]["what"].startswith("1 of the 3 stops")

    async def unplaced(line_id: str) -> dict[str, Any]:
        return {**data_api.lines[0], "stops": [{"station": {"id": "a", "name": "Start"}, "sequence": 0}]}

    data_api.pt_line = unplaced
    assert "ids" not in (await tool("transit", line_id="ln_gb_x")).out


@pytest.mark.parametrize(
    ("args", "said"),
    [
        ({}, "Pass one of `query`"),
        ({"query": "Leeds", "station_id": "st_gb_s1"}, "This call has `query` and `station_id`; drop one."),
        ({"line_id": "ln_gb_v", "area_id": "area_x"}, "This call has `line_id` and `area_id`"),
        ({"query": "Leeds", "country": "GB", "include": ["stations"]}, "`include` picks parts"),
        ({"lat": 51.5, "lng": -0.1, "station_type": "bus"}, "`station_type` narrows an area's"),
        ({"query": "Leeds", "country": "GB", "division_type": "borough"}, "`division_type` picks"),
        ({"country": "GB"}, "`division_type` picks the divisions"),
        ({"lat": 51.5}, "Pass both: `transit(lat="),
        ({"query": "Victoria"}, "so add `country`"),
        ({"station_id": "s1"}, "is not a transit id"),
        ({"station_id": "st__x"}, "is not a transit id"),
        ({"country": "GB", "division_type": "borough", "limit": 100}, "`limit` must be 1..50"),
        ({"query": "Leeds", "country": "GB", "limit": 0}, "`limit` must be 1..50"),
        ({"line_id": "ln_gb_v", "limit": 100}, "`limit` must be 1..50"),
    ],
)
async def test_settings_outside_their_form_are_refused(tool, args, said):
    assert said in (await tool("transit", refused=True, **args)).error


async def test_limit_is_checked_only_where_it_is_read(tool, network, area_id):
    assert (
        "coverage_pct"
        in (await tool("transit", area_id=area_id, include=["coverage"], limit=100)).out["summary"]
    )
    assert "`limit`" in (await tool("transit", refused=True, area_id=area_id, limit=100)).error
    assert (
        "`include` takes one or more of"
        in (await tool("transit", refused=True, area_id=area_id, include=[])).error
    )


async def test_a_station_type_narrows_the_stations_and_is_measured_by_its_own_stop(
    tool, app, network, area_id
):
    targets: list[str] = []
    walkable = network.walkable_cells

    async def walkable_cells(cells: list[str], *, target: str) -> set[str]:
        targets.append(target)
        return await walkable(cells, target=target)

    async def transit_modes(*, country: str) -> list[str]:
        return ["bus", "underground", "ferry"]

    network.walkable_cells, network.transit_modes = walkable_cells, transit_modes
    called = await tool("transit", area_id=area_id, station_type="bus")
    assert [r["name"] for r in called.out["data"]["busiest"]] == ["Beak Street", "Regent Street"]
    assert by_type(called.out) == {"bus": (2, 1)} and called.out["summary"]["station_type"] == "bus"
    assert targets == ["bus_stop"]
    stored = app.store.get(called.out["ids"]["cells_id"])
    assert stored is not None and stored.summary.endswith(", bus only")
    # A type the walking reach can't measure keeps its stations and says why.
    called = await tool("transit", area_id=area_id, station_type="ferry")
    (gap,) = [m for m in called.out["missing"] if m["what"] == "the covered share"]
    assert "can't be measured for ferry stations" in gap["why"] and "how_to_get_it" not in gap
    error = (await tool("transit", refused=True, area_id=area_id, station_type="subway")).error
    assert "Unknown station type 'subway' for GB. Types carrying data: bus, underground" in error


async def test_coverage_is_on_census_residents_where_published_else_the_estimate(tool, data_api, area_id):
    third = h3.latlng_to_cell(51.55, -0.15, 9)
    people(
        data_api,
        {A: Census(population=1801, residents=1440), B: Census(population=0), third: Census(population=None)},
    )
    area = await tool("transit", area_id=area_id, include=["coverage"])
    s = area.out["summary"]
    assert (s["covered_population"], s["total_population"], s["unmeasured_cells"]) == (1440, 1440, 0)
    people(data_api, {A: Census(population=1801), B: Census(population=1710)})
    called = await tool("transit", area_id=area_id, include=["coverage"])
    assert called.out["summary"]["coverage_pct"] == 51.3
    assert called.out["basis"]["population_basis"] == "modelled population estimate"
    (place,) = called.out["data"]["uncovered_places"]
    assert (place["place"], place["h3"], place["people"]) == ("Leeds, United Kingdom", B, 1710)


async def test_cells_without_a_population_figure_are_counted_not_hidden(tool, app, data_api):
    third = h3.latlng_to_cell(51.55, -0.15, 9)
    people(data_api, {A: Census(population=1801), B: Census(population=1710), third: Census(population=None)})
    area_id = app.store.put(Area(cells={A: 0, B: 0, third: 0}, country="GB"), "a")
    called = await tool("transit", area_id=area_id, include=["coverage"])
    assert called.out["summary"]["unmeasured_cells"] == 1
    (gap,) = called.out["missing"]
    assert gap["what"] == "population for 1 of the cells"


@pytest.mark.parametrize(
    ("census", "evidence"),
    [
        ({A: Census(population=0), B: Census(population=0)}, "holds rows for 2 of these 2 cells"),
        ({}, "holds no rows at all for these 2 cells"),
    ],
)
async def test_a_zero_denominator_reports_its_evidence_not_a_share(
    tool, app, network, area_id, census, evidence
):
    people(network, census)
    error = (await tool("transit", refused=True, area_id=area_id, include=["coverage"])).error
    assert "no denominator" in error and evidence in error
    assert not [s for s in app.store.list_session() if s.record.kind == "cells"]
    # With the stations asked for too, they stand and the share says why it is missing.
    called = await tool("transit", area_id=area_id)
    gap = next(m for m in called.out["missing"] if m["what"] == "the covered share")
    assert evidence in gap["why"] and called.out["summary"]["stations"] == 3


async def test_a_genuine_zero_is_reported_and_a_failed_comparator_leaves_it(tool, network, area_id):
    async def nobody(cells: list[str], *, target: str) -> set[str]:
        return set()

    async def no_national(country: str, *, target: str) -> float | None:
        raise DataApiError("Data backend rejected the request: unavailable")

    network.walkable_cells, network.national_coverage = nobody, no_national
    called = await tool("transit", area_id=area_id, include=["coverage"])
    assert called.out["summary"]["coverage_pct"] == 0.0
    s = called.out["summary"]
    assert "national_coverage_pct" not in s
    assert (s["covered_population"], s["total_population"], s["covered_cells"]) == (0, 200, 0)


async def test_a_failed_coverage_read_keeps_the_stations_or_alone_is_the_answer(tool, network, area_id):
    async def down(cells: list[str], *, target: str) -> set[str]:
        raise DataApiError("The Data API isn't available for this request just now; try again shortly.")

    network.walkable_cells = down
    called = await tool("transit", area_id=area_id)
    gap = next(m for m in called.out["missing"] if m["what"] == "the covered share")
    assert "try again shortly" in gap["why"] and 'include=["coverage"]' in gap["how_to_get_it"]
    assert called.out["summary"]["stations"] == 3
    error = (await tool("transit", refused=True, area_id=area_id, include=["coverage"])).error
    assert "try again shortly" in error


async def test_a_divisions_stations_carry_no_minutes(tool, app, network):
    area_id = app.store.put(
        Area(
            cells={A: None, B: None},
            country="GB",
            division={"id": "gb-kent", "name": "Kent", "type": "county"},
        ),
        "Kent",
    )
    called = await tool("transit", area_id=area_id)
    assert "minutes" not in called.out["data"]["frequencies"][0]


async def test_a_coarse_areas_stations_are_keyed_by_its_own_cells(tool, app, network):
    coarse = h3.cell_to_parent(A, 8)
    area_id = app.store.put(Area(cells={coarse: 0}, country="GB"), "coarse")

    async def transit_in_cells(kind: str, cells: list[str]) -> list[dict[str, Any]]:
        return [s for s in network.stations if h3.cell_to_parent(s["cell"], 8) in cells]

    network.transit_in_cells = transit_in_cells
    called = await tool("transit", area_id=area_id, include=["stations"])
    assert {r["station_id"]: r["h3"] for r in called.out["data"]["busiest"]} == {"s1": coarse, "s2": coarse}


async def test_the_ranking_takes_the_most_populous_then_sorts_by_coverage(tool, data_api):
    async def coverage_by_boundary(country: str, *, type: str, target: str) -> list[BoundaryReach]:
        return [
            BoundaryReach("gb-small", "Small", 900, 100),
            BoundaryReach("gb-croydon", "Croydon", 350_000, 50_000),
            BoundaryReach("gb-barnet", "Barnet", 380_000, 20_000),
            BoundaryReach("gb-empty", "Unmeasured", 0, 0),
        ]

    data_api.coverage_by_boundary = coverage_by_boundary
    called = await tool("transit", country="GB", division_type="borough", limit=2)
    assert called.out["data"] == [
        {
            "id": "gb-barnet",
            "name": "Barnet",
            "coverage_pct": 95.0,
            "covered_population": 380_000,
            "population": 400_000,
        },
        {
            "id": "gb-croydon",
            "name": "Croydon",
            "coverage_pct": 87.5,
            "covered_population": 350_000,
            "population": 400_000,
        },
    ]


@pytest.mark.parametrize(
    ("args", "said"),
    [
        ({"division_type": "all"}, "Unknown division type 'all'. GB has: `borough`."),
        (
            {"division_type": "borough", "station_type": "ferry"},
            "Can't rank GB's divisions by transit coverage: coverage can't be measured for ferry",
        ),
    ],
)
async def test_a_ranking_it_cannot_take_is_refused(tool, data_api, args, said):
    async def transit_modes(*, country: str) -> list[str]:
        return ["rail", "ferry"]

    data_api.transit_modes = transit_modes
    assert said in (await tool("transit", refused=True, country="GB", **args)).error


async def test_a_ranking_without_reach_data_or_transit_data_says_which(tool, data_api):
    async def nothing(country: str, *, type: str, target: str) -> list[BoundaryReach]:
        return []

    data_api.coverage_by_boundary = nothing
    error = (await tool("transit", refused=True, country="GB", division_type="borough")).error
    assert "walking-reach data isn't available for GB" in error
    data_api.stations = []
    error = (await tool("transit", refused=True, country="GB", division_type="borough")).error
    assert "Public-transport data isn't available for GB" in error


async def test_a_station_record_reads_its_lines_by_its_id(routes):
    routes.get(f"{BASE}/v1/transport/transit/stations/st_gb_abc").respond(json={"id": "st_gb_abc"})
    lines = routes.get(f"{BASE}/v1/transport/transit/lines").respond(json={"results": [{"id": "ln1"}]})
    client = DataApiClient(BASE, transport=routes)
    assert await client.pt_station("st_gb_abc") == {"id": "st_gb_abc", "lines": [{"id": "ln1"}]}
    assert lines.calls.last.request.url.params["serves"] == "st_gb_abc"
    await client.close()


async def test_a_lines_stops_run_in_sequence_with_the_unsequenced_last(routes):
    routes.get(f"{BASE}/v1/transport/transit/lines/ln_gb_l1").respond(
        json={
            "id": "ln_gb_l1",
            "stops": [
                {"station": {"id": "branch"}, "sequence": None},
                {"station": {"id": "b"}, "sequence": 1},
                {"station": {"id": "a"}, "sequence": 0},
            ],
        }
    )
    client = DataApiClient(BASE, transport=routes)
    stops = (await client.pt_line("ln_gb_l1"))["stops"]
    assert [s["station"]["id"] for s in stops] == ["a", "b", "branch"]
    await client.close()


async def test_transit_lists_take_res9_cells_follow_the_cursor_and_list_each_once(routes):
    coarse = h3.latlng_to_cell(51.5, -0.1, 8)
    pages = iter(
        [
            {"results": [{"id": "ln1"}, {"id": "ln2"}], "next_cursor": "more"},
            {"results": [{"id": "ln2"}, {"id": "ln3"}], "next_cursor": None},
        ]
    )
    route = routes.post(f"{BASE}/v1/transport/transit/lines").mock(
        side_effect=lambda _: httpx2.Response(200, json=next(pages))
    )
    client = DataApiClient(BASE, transport=routes)
    assert [r["id"] for r in await client.transit_in_cells("lines", [coarse])] == ["ln1", "ln2", "ln3"]
    children = list(h3.cell_to_children(coarse, 9))
    assert [json.loads(c.request.content) for c in route.calls] == [
        {"cells": children, "limit": 10_000},
        {"cells": children, "limit": 10_000, "cursor": "more"},
    ]
    await client.close()


async def test_the_walking_reach_unions_chunks_and_tells_nobody_covered_from_no_data(routes, monkeypatch):
    monkeypatch.setattr(data_api_module, "MAX_CELLS_PER_REQUEST", 2)
    cells = list(h3.grid_disk(A, 1))[:4]
    totals = iter([[{"cell_count": 4, "population": 0}], []])

    def backend(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        if "covered_by" in body:
            return httpx2.Response(200, json={"results": next(totals)})
        return httpx2.Response(200, json={"results": [{"cell": body["cells"][0]}]})

    route = routes.post(f"{BASE}/v1/proximity/cells").mock(side_effect=backend)
    client = DataApiClient(BASE, transport=routes)
    assert await client.walkable_cells(cells, target="bus_stop") == {cells[0], cells[2]}
    route.mock(
        side_effect=lambda r: (
            backend(r)
            if "covered_by" in json.loads(r.content)
            else httpx2.Response(200, json={"results": []})
        )
    )
    assert await client.walkable_cells(cells, target="transit_stop") == set()
    with pytest.raises(DataApiError, match="walking-reach data isn't available"):
        await client.walkable_cells(cells, target="transit_stop")
    await client.close()


async def test_coverage_by_boundary_joins_both_sides_of_the_walk(routes):
    def side(request: httpx2.Request) -> httpx2.Response:
        params = dict(request.url.params)
        if "within" in params:
            rows = [
                {"boundary": {"id": "gb-a", "name": "A"}, "population": 30},
                {"boundary": None, "population": 7},
            ]
            more = None
        elif "cursor" not in params:
            rows, more = [{"boundary": {"id": "gb-a", "name": "A"}, "population": 10}], "p2"
        else:
            rows, more = [{"boundary": {"id": "gb-b", "name": "B"}, "population": 5}], None
        return httpx2.Response(200, json={"results": rows, "next_cursor": more})

    routes.get(f"{BASE}/v1/proximity/cells").mock(side_effect=side)
    client = DataApiClient(BASE, transport=routes)
    got = await client.coverage_by_boundary("GB", type="borough", target="bus_stop")
    assert sorted((r.id, r.within, r.beyond) for r in got) == [("gb-a", 30, 10), ("gb-b", 0, 5)]
    await client.close()


async def test_transit_presence_reads_the_catalog_and_asks_where_it_cant_vouch(routes):
    def entry(code: str, transport: bool, **extra: Any) -> dict[str, Any]:
        return {
            "code": code,
            "last_refreshed": "2026-09-01",
            **extra,
            "layers": {"transport": {"available": transport}},
        }

    routes.get(f"{BASE}/v1/catalog").respond(
        json={"countries": [entry("GB", False), entry("NL", True, verified=False)]}
    )
    nl = routes.get(f"{BASE}/v1/catalog/NL").respond(json={"country": {"modes": []}})
    ie = routes.get(f"{BASE}/v1/catalog/IE").respond(json={"country": {"modes": ["bus"]}})
    client = DataApiClient(BASE, transport=routes)
    assert await client.has_transit_data("GB") is False
    # Unverified, its own page wins; unlisted, it is asked, not assumed.
    assert await client.has_transit_data("NL") is False
    assert await client.has_transit_data("IE") is True
    assert (nl.call_count, ie.call_count) == (1, 1)
    await client.close()
