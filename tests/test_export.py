"""`export`: the session list, a stored result's table view and its pages, and
the CSV, Excel and GeoJSON files, with an area's per-cell census and
environment joined; `export_if_large` for the tools that write eagerly."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import h3
import openpyxl
from fakes import CENTRE, LEEDS, RING, YORK, matrix_record

from traveltime_mcp.clients.data_api import Census, DataApiError
from traveltime_mcp.clients.traveltime import RouteLeg
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.solver_types import DemandAllocation, Diagnostics, FacilityStats, Solution, Totals
from traveltime_mcp.results.records import (
    Area,
    AreaStats,
    Cells,
    Environment,
    Geo,
    Group,
    PairDetail,
    Poi,
    Points,
    Pois,
    Route,
    Run,
    Shape,
    Table,
    Unplaced,
)
from traveltime_mcp.tools.export import export_if_large

SQUARE = [[(-1.55, 53.79), (-1.54, 53.79), (-1.54, 53.80), (-1.55, 53.79)]]


def _csv(path: str) -> list[list[str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


async def test_the_list_names_this_runs_results_and_the_hits_used(app, tool, tt):
    tt.hits = 5
    geo = app.store.put(Geo(point=Point(*LEEDS, name="Leeds")), "Leeds (53.79650, -1.54780)")
    area = app.store.put(Area(cells={CENTRE: 60}), "A catchment")
    called = await tool("export")
    assert called.out["summary"] == {"mode": "list", "results": 2, "rows_inline": 2, "session_hits": 5}
    assert [r["id"] for r in called.out["data"]] == [area, geo]
    assert called.text.splitlines()[0] == "Session results: 2, newest first. TravelTime hits this session: 5."


async def test_an_area_views_as_its_cells_and_its_figures(app, tool):
    area = Area(
        cells={CENTRE: 60, RING[0]: None},
        cell_population={CENTRE: 41},
        cell_population_basis="census residents",
    )
    rid = app.store.put(area, "0–15 min driving catchment (GB)")
    called = await tool("export", result_id=rid)
    summary = called.out["summary"]
    assert (summary["kind"], summary["rows"]) == ("area", 2)
    assert summary["columns"] == ["h3", "seconds", "population"]
    assert called.out["data"] == [
        {"h3": CENTRE, "seconds": 60, "population": 41},
        {"h3": RING[0], "seconds": None, "population": None},
    ]
    assert summary["facts"] == [
        "2 cells",
        "no travel time for 1 of the cells (they came from a study region, not the catchment) — shown as —",
        "Per-cell census residents: 41 over 1 of 2 cells (the rest have no figure).",
    ]


async def test_a_big_result_pages_through_its_rows(app, tool, tt):
    cells = sorted(h3.grid_disk(CENTRE, 2))
    rid = app.store.put(Area(cells=dict.fromkeys(cells, 600)), "an area")
    first = await tool("export", result_id=rid, limit=8)
    assert [r["h3"] for r in first.out["data"]] == cells[:8]
    assert first.out["summary"]["next_offset"] == 8
    last = await tool("export", result_id=rid, limit=8, offset=16)
    assert [r["h3"] for r in last.out["data"]] == cells[16:]
    assert "next_offset" not in last.out["summary"]


async def test_an_area_without_travel_times_writes_blanks_not_zeros(app, tool):
    rid = app.store.put(Area(cells={CENTRE: None, RING[0]: 300}, cell_population={CENTRE: 7}), "a gap")
    csv_out = await tool("export", result_id=rid, format="csv")
    assert _csv(csv_out.out["ids"]["file"]) == [
        ["h3", "seconds", "population"],
        [CENTRE, "", "7"],
        [RING[0], "300", ""],
    ]
    geo = await tool("export", result_id=rid, format="geojson")
    features = json.loads(Path(geo.out["ids"]["file"]).read_text(encoding="utf-8"))["features"]
    props = {f["properties"]["h3"]: f["properties"] for f in features}
    assert props[CENTRE] == {"h3": CENTRE, "seconds": None, "population": 7}


async def test_a_geojson_area_counts_its_cells_not_its_origin_pins_and_carries_its_basis(app, tool):
    rid = app.store.put(Area(cells={CENTRE: 60, RING[0]: 900}, origins=(Point(*LEEDS),)), "a catchment")
    called = await tool("export", result_id=rid, format="geojson")
    assert called.out["summary"]["rows"] == 2
    fc = json.loads(Path(called.out["ids"]["file"]).read_text(encoding="utf-8"))
    assert [f["geometry"]["type"] for f in fc["features"]] == ["Polygon", "Polygon", "Point"]
    assert fc["features"][2]["properties"] == {"role": "origin"}
    assert fc["traveltime_mcp"]["result_id"] == rid and fc["traveltime_mcp"]["kind"] == "area"


async def test_an_area_export_adds_each_cells_census_residents_beside_its_model(app, tool, data_api):
    asked = []

    async def population_cells(cells, *, country):
        asked.append(country)
        return {CENTRE: Census(residents=37, census_source="ONS 2021")}

    data_api.population_cells = population_cells
    area = Area(
        cells={CENTRE: 60, RING[0]: 900},
        country="GB",
        cell_population={CENTRE: 41},
        cell_population_basis="modelled population estimate",
    )
    rid = app.store.put(area, "an area")
    called = await tool("export", result_id=rid, format="csv")
    assert asked == ["GB"]
    assert called.out["summary"]["columns"] == ["h3", "seconds", "population", "residents"]
    assert called.out["basis"]["population_basis"] == "census residents (ONS 2021)"
    assert _csv(called.out["ids"]["file"])[1:] == [[CENTRE, "60", "41", "37"], [RING[0], "900", "", ""]]
    note = called.out["basis"]["notes"][0]
    assert note.startswith("`population` is each cell's modelled population estimate")


async def test_a_rollup_exports_census_shares_and_environment_per_cell(app, tool, data_api):
    async def population_cells(cells, *, country):
        return {
            CENTRE: Census(
                residents=37, age_65_plus_share=0.21, net_household_income=31000, income_currency="GBP"
            )
        }

    async def environment_cells(cells):
        return [
            {
                "cell": CENTRE,
                "noise": {"road_lden_db": 61.04321},
                "flood": {"zone": 3},
                "deprivation": {
                    "by_nation": {"england": {"population_share_by_decile": {"3": 0.33, "4": 0.67}}}
                },
            },
            {"cell": RING[0], "noise": {"road_lden_db": 48.0}, "flood": None},
        ]

    data_api.population_cells = population_cells
    data_api.environment_cells = environment_cells
    area = Area(
        cells={CENTRE: 60, RING[0]: 900},
        country="GB",
        census=Census(residents=37),
        cell_population={CENTRE: 37},
        cell_population_measure="residents",
        cell_population_basis="ONS residents",
        stats=AreaStats(environment=Environment(assessed=["noise"], road_noise_db=55.0)),
    )
    called = await tool("export", result_id=app.store.put(area, "stats"), format="csv")
    assert called.out["summary"]["columns"] == [
        "h3",
        "seconds",
        "population",
        "age_65_plus_share",
        "net_household_income",
        "road_noise_lden_db",
        "flood_zone",
        "deprivation_decile",
    ]
    assert _csv(called.out["ids"]["file"])[1:] == [
        [CENTRE, "60", "37", "0.21", "31000", "61.04", "3", "3.67"],
        [RING[0], "900", "", "", "", "48.0", "", ""],
    ]
    assert any("incomes in GBP" in n for n in called.out["basis"]["notes"])


async def test_what_the_join_cannot_read_is_named_missing_and_the_file_still_written(app, tool, data_api):
    async def down(*args, **kwargs):
        raise DataApiError("The Data API isn't available for this request just now.")

    data_api.population_cells = down
    data_api.environment_cells = down
    stats = Area(
        cells={CENTRE: 60},
        country="GB",
        census=Census(residents=3),
        stats=AreaStats(environment=Environment(assessed=["noise"], road_noise_db=55.0)),
    )
    called = await tool("export", result_id=app.store.put(stats, "stats"), format="csv")
    assert called.out["summary"]["columns"] == ["h3", "seconds"]
    assert [m["what"] for m in called.out["missing"]] == ["census residents per cell", "environment per cell"]
    countryless = await tool("export", result_id=app.store.put(Area(cells={CENTRE: 60}), "a"), format="csv")
    assert countryless.out["missing"] == [
        {"what": "census residents per cell", "why": "the area was stored without a country"}
    ]


async def test_joined_rows_the_view_cannot_page_are_stored_as_a_table(app, tool):
    cells = sorted(h3.grid_disk(CENTRE, 1))
    rid = app.store.put(Area(cells=dict.fromkeys(cells, 600), country="GB"), "an area")
    called = await tool("export", result_id=rid, format="csv", limit=3)
    table_id = called.out["ids"]["table_id"]
    assert called.out["summary"]["next_offset"] == 3
    page = await tool("export", result_id=table_id, offset=3, limit=3)
    assert page.out["data"][0] == {"h3": cells[3], "seconds": 600, "residents": 100}
    plain = await tool(
        "export", result_id=app.store.put(Area(cells=dict.fromkeys(cells, 600)), "b"), format="csv", limit=3
    )
    assert "table_id" not in plain.out["ids"]


async def test_a_matrix_carries_its_points_and_details_and_its_workbook_both_summaries(app, tool):
    details = {
        "o1": {
            "d1": PairDetail(
                distance_m=4000, fares={"adult": 2.5}, currency="GBP", route="bus 12 (8 min)", changes=0
            )
        }
    }
    rid = app.store.put(matrix_record(details=details, direction="demand-to-facility"), "a matrix")
    rows = _csv((await tool("export", result_id=rid, format="csv")).out["ids"]["file"])
    assert rows[0] == [
        "origin_id",
        "origin_name",
        "origin_lat",
        "origin_lng",
        "destination_id",
        "destination_name",
        "destination_lat",
        "destination_lng",
        "seconds",
        "distance_m",
        "fare_adult",
        "currency",
        "route",
        "changes",
    ]
    assert rows[1] == [
        "o1",
        "Home",
        str(LEEDS[0]),
        str(LEEDS[1]),
        "d1",
        "Shop",
        str(LEEDS[0]),
        str(LEEDS[1]),
        "300",
        "4000",
        "2.5",
        "GBP",
        "bus 12 (8 min)",
        "0",
    ]
    called = await tool("export", result_id=rid, format="xlsx")
    book = openpyxl.load_workbook(called.out["ids"]["file"])
    assert book.sheetnames == ["pairs", "by origin", "by destination", "about"]
    by_origin = list(book["by origin"].values)
    assert by_origin[0][:7] == (
        "origin_id",
        "origin_name",
        "nearest_destination_id",
        "nearest_destination_name",
        "nearest_seconds",
        "nearest_minutes",
        "nearest_for",
    )
    assert by_origin[1][:7] == ("o1", "Home", "d1", "Shop", 300, 5, 1)
    about = {r[1]: r[2] for r in book["about"].values if r[0] == "column"}
    assert about["seconds"].startswith("travel time, seconds")
    assert about["fare_adult"].endswith("in `currency`")
    assert called.out["summary"]["sheets"][1].startswith("by origin: for each origin")
    geo = await tool("export", result_id=rid, format="geojson")
    features = json.loads(Path(geo.out["ids"]["file"]).read_text(encoding="utf-8"))["features"]
    home = features[0]["properties"]
    assert features[0]["geometry"]["coordinates"] == [LEEDS[1], LEEDS[0]]
    assert (home["id"], home["nearest_destination_name"], home["nearest_minutes"]) == ("o1", "Shop", 5)
    assert [f["properties"]["role"] for f in features] == ["origin", "origin", "destination", "destination"]


async def test_matrix_pairs_follow_the_input_order_not_the_answers(app, tool):
    """The answers land in any order; the pairs sheet keeps the caller's."""
    landed = {"o2": {"d2": 600}, "o1": {"d2": 1500, "d1": 300}}
    rid = app.store.put(matrix_record().model_copy(update={"times": landed}), "a matrix")
    rows = _csv((await tool("export", result_id=rid, format="csv")).out["ids"]["file"])
    assert [(r[0], r[4]) for r in rows[1:]] == [("o1", "d1"), ("o1", "d2"), ("o2", "d2")]
    preview = (await tool("export", result_id=rid)).text
    pairs = [
        (cells[0], cells[3])
        for line in preview.splitlines()
        if line.startswith(("| Home |", "| o2 |"))
        for cells in [[c.strip() for c in line.strip("|").split("|")]]
    ]
    assert pairs == [("Home", "Shop"), ("Home", "Depot"), ("o2", "Depot")]


async def test_an_adequacy_workbook_summarises_each_role_on_its_own(app, tool):
    rid = app.store.put(
        matrix_record(roles={"d1": "facility", "d2": "candidate"}, searched_s=2400), "adequacy"
    )
    book = openpyxl.load_workbook((await tool("export", result_id=rid, format="xlsx")).out["ids"]["file"])
    by_dest = list(book["by destination"].values)
    assert by_dest[0][2] == "role"
    # Each role nearest among its own: the candidate is o2's nearest candidate.
    assert [(r[0], r[2], r[8]) for r in by_dest[1:]] == [("d1", "facility", 1), ("d2", "candidate", 2)]
    assert any(r[0] == "note" and "searched past the standard" in r[1] for r in book["about"].values)
    geo = await tool("export", result_id=rid, format="geojson")
    features = json.loads(Path(geo.out["ids"]["file"]).read_text(encoding="utf-8"))["features"]
    roles = [(f["properties"]["id"], f["properties"]["role"]) for f in features]
    assert roles[-2:] == [("d1", "facility"), ("d2", "candidate")]


async def test_cells_export_a_row_per_assigned_cell_and_tag_each_polygon(app, tool):
    cells = Cells(
        value_label="seconds",
        groups=(
            Group(
                id="s0",
                name="North",
                cells={CENTRE: 60.0},
                site=Point(*LEEDS),
                metrics={"population": 100, "networks": ["ours", "theirs"]},
            ),
            Group(id="s1", name="South", cells={}, metrics={"population": None, "networks": []}),
        ),
    )
    rid = app.store.put(cells, "territories")
    rows = _csv((await tool("export", result_id=rid, format="csv")).out["ids"]["file"])
    assert rows == [
        ["group_id", "group", "h3", "seconds", "population", "networks"],
        ["s0", "North", CENTRE, "60.0", "100", "ours;theirs"],
        ["s1", "South", "", "", "", ""],
    ]
    called = await tool("export", result_id=rid, format="geojson")
    features = json.loads(Path(called.out["ids"]["file"]).read_text(encoding="utf-8"))["features"]
    assert features[0]["properties"] == {"h3": CENTRE, "seconds": 60.0, "group": "North", "group_id": "s0"}
    assert features[1]["properties"] == {"group": "North", "group_id": "s0"}
    assert called.out["summary"]["rows"] == 1


async def test_a_cells_view_counts_entries_against_distinct_cells(app, tool):
    shared = Cells(
        value_label="seconds",
        groups=(
            Group(id="a", name="A", cells={CENTRE: 60.0, RING[0]: 300.0}),
            Group(id="b", name="B", cells={CENTRE: 90.0}),
        ),
    )
    called = await tool("export", result_id=app.store.put(shared, "overlap"))
    assert called.out["summary"]["facts"] == ["2 group(s), 3 cell entries across 2 distinct cells"]


async def test_one_territory_exports_to_a_file_of_its_own(app, tool):
    rid = app.store.put(
        Cells(
            value_label="seconds",
            groups=(
                Group(id="s0", name="North/../x", cells={CENTRE: 60.0}),
                Group(id="s1", name="South", cells={RING[0]: 60.0}),
            ),
        ),
        "territories",
    )
    called = await tool("export", result_id=f"{rid}/s0", format="csv")
    assert called.out["ids"]["file"].endswith(f"{rid}_s0.csv")
    assert _csv(called.out["ids"]["file"])[1][:3] == ["s0", "North/../x", CENTRE]


async def test_route_pois_points_and_runs_write_their_own_columns(app, tool):
    leg = RouteLeg(
        mode="train",
        type="public_transport",
        directions="Train to York",
        travel_time_s=1500,
        distance_m=0,
        coords=[[*LEEDS], [*YORK]],
    )
    route = Route(
        mode="public_transport",
        origin=Point(*LEEDS),
        destination=Point(*YORK),
        travel_time_s=1500,
        departure_time=datetime(2026, 9, 14, 8, tzinfo=UTC),
        legs=(leg,),
    )
    rows = _csv((await tool("export", result_id=app.store.put(route, "r"), format="csv")).out["ids"]["file"])
    # A public-transport leg's distance is not measured: blank, not 0.
    assert rows == [
        ["leg", "mode", "directions", "travel_time_s", "distance_m"],
        ["1", "train", "Train to York", "1500", ""],
    ]

    pois = Pois(
        features=(
            Poi(
                lat=LEEDS[0],
                lng=LEEDS[1],
                id="p1",
                name="Pret",
                categories=("cafe", "bakery"),
                brand="Pret A Manger",
                minutes=4.0,
            ),
        ),
        count=1,
    )
    rows = _csv((await tool("export", result_id=app.store.put(pois, "p"), format="csv")).out["ids"]["file"])
    assert dict(zip(rows[0], rows[1], strict=True)) == {
        "id": "p1",
        "name": "Pret",
        "lat": str(LEEDS[0]),
        "lng": str(LEEDS[1]),
        "h3": "",
        "category": "",
        "categories": "cafe;bakery",
        "verified": "",
        "distance_m": "",
        "brand": "Pret A Manger",
        "address": "",
        "minutes": "4.0",
    }

    points = Points(
        label="stores.csv",
        via="file",
        points=(
            Point(
                *LEEDS, id="row_2", name='=HYPERLINK("x")', weight=3.0, extra={"row": 2, "region": "north"}
            ),
        ),
        unplaced=(Unplaced(row=3, reason="no coordinates"),),
    )
    called = await tool("export", result_id=app.store.put(points, "pts"), format="csv")
    assert _csv(called.out["ids"]["file"]) == [
        ["id", "row", "name", "lat", "lng", "weight", "region"],
        # A text that starts like a formula is quoted so a spreadsheet won't run it.
        ["row_2", "2", '\'=HYPERLINK("x")', str(LEEDS[0]), str(LEEDS[1]), "3.0", "north"],
    ]
    book = openpyxl.load_workbook(
        (await tool("export", result_id=app.store.put(points, "pts"), format="xlsx")).out["ids"]["file"]
    )
    name = book["points"]["C2"]
    assert (name.value, name.data_type) == ('\'=HYPERLINK("x")', "s")
    assert list(book["not placed"].values) == [("row", "input", "reason"), (3, None, "no coordinates")]


def _run(matrix_id: str) -> Run:
    return Run(
        matrix_id=matrix_id,
        solution=Solution(
            problem_type="p-median",
            chosen_facility_ids=["d1"],
            allocations=[DemandAllocation("o1", "d1", 300, 1.0), DemandAllocation("o2", "d2", 600, 2.0)],
            unallocated_demand_ids=["o3"],
            facility_stats=[FacilityStats("d1", "candidate", True, 1, 1.0, 300.0)],
            objective=300.0,
            totals=Totals(3.0, 1.0),
            diagnostics=Diagnostics(0, 0, 0),
        ),
    )


async def test_a_run_writes_assignments_and_sites_from_its_matrix(app, tool):
    rid = app.store.put(_run(app.store.put(matrix_record(), "m")), "a run")
    called = await tool("export", result_id=rid, format="xlsx")
    book = openpyxl.load_workbook(called.out["ids"]["file"])
    assert list(book["assignments"].values)[1:] == [
        ("o1", "Home", LEEDS[0], LEEDS[1], True, "d1", "Shop", LEEDS[0], LEEDS[1], 5, 1),
        # Served only by a chosen site; an unknown demand point keeps its id.
        ("o2", None, YORK[0], YORK[1], False, "d2", "Depot", YORK[0], YORK[1], 10, 2),
        ("o3", None, None, None, False, None, None, None, None, None, None),
    ]
    assert [r[:6] for r in list(book["sites"].values)[1:]] == [
        ("d1", "Shop", LEEDS[0], LEEDS[1], True, "candidate"),
        ("d2", "Depot", YORK[0], YORK[1], False, "candidate"),
    ]
    gone = await tool(
        "export", refused=True, result_id=app.store.put(_run("matrix_0000000000000000"), "r"), format="csv"
    )
    assert "No stored result with id 'matrix_0000000000000000'" in gone.error


async def test_a_polygon_writes_only_as_geojson_and_a_table_never_does(app, tool):
    shape = app.store.put(
        Shape(geometry=[SQUARE], mode="driving", minutes=15, origins=(Point(*LEEDS, name="Shop"),)),
        "15 min polygon",
    )
    as_csv = await tool("export", refused=True, result_id=shape, format="csv")
    assert "format='geojson' writes it" in as_csv.error
    called = await tool("export", result_id=shape, format="geojson")
    (feature,) = json.loads(Path(called.out["ids"]["file"]).read_text(encoding="utf-8"))["features"]
    assert feature["properties"]["label"] == "15 min polygon"
    assert (feature["properties"]["origin_name"], feature["properties"]["origins"]) == ("Shop", 1)
    table = app.store.put(Table(header=("a",), rows=((1,),)), "t")
    assert (
        "GeoJSON export not supported for a table"
        in (await tool("export", refused=True, result_id=table, format="geojson")).error
    )
    unknown = await tool("export", refused=True, result_id="area_0000000000000000")
    assert "results://session" in unknown.error


async def test_a_result_too_big_to_return_is_written_straight_away(app):
    big = app.store.put(Area(cells=dict.fromkeys(h3.grid_disk(CENTRE, 12), 600)), "big")
    written = await export_if_large(app, big)
    assert written is not None and written.path.endswith(f"{big}.csv")
    assert written.columns == ("h3", "seconds")
    assert await export_if_large(app, app.store.put(Area(cells={CENTRE: 60}), "small")) is None
    shape = app.store.put(Shape(geometry=[SQUARE], mode="driving", minutes=15), "polygon")
    polygon = await export_if_large(app, shape, inline=False)
    assert polygon is not None and polygon.path.endswith(f"{shape}.geojson")
