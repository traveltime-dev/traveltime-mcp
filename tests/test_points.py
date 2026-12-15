"""Point lists: plain points, stored references and point files read into
`Point`s, what they report, and the refusals that name the way out."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fakes import CENTRE, LEEDS, feature
from openpyxl import Workbook

from traveltime_mcp import server
from traveltime_mcp.core.points import Point
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import Cells, Group, Poi, Points, Pois
from traveltime_mcp.tools import points as points_module
from traveltime_mcp.tools.points import (
    FileRead,
    detect_columns,
    point_of,
    put_geo,
    read_points,
    reading_files,
    resolve_path,
    stored_country,
    unique_ids,
)

FIXTURES = Path(__file__).parent / "fixtures"


async def no_roots() -> list[Path]:
    return []


async def read_file(app, item: dict[str, Any], param: str = "points") -> tuple[list[Point], FileRead]:
    with reading_files(no_roots) as reads:
        found = await read_points(app, [item], param=param, maximum=1000, minimum=0)
    return found.points, reads[0]


def csv_file(tmp_path: Path, text: str, name: str = "c.csv") -> str:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def xlsx(path: Path, sheets: dict[str, list[list[Any]]]) -> str:
    book = Workbook()
    book.remove(book.active)
    for name, rows in sheets.items():
        ws = book.create_sheet(name)
        for row in rows:
            ws.append(row)
    book.save(path)
    return str(path)


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        (["lat", "lng"], {"lat": 0, "lng": 1}),
        (["Latitude", "Longitude", "Customer ID"], {"lat": 0, "lng": 1, "id": 2}),
        (["Store name", "Y", "X", "Weight"], {"name": 0, "lat": 1, "lng": 2, "weight": 3}),
        (["id", "Post Code"], {"postcode": 1, "id": 0}),
        (["Latitude (WGS84)", "Longitude (WGS84)"], {"lat": 0, "lng": 1}),
        (["lat", "lon", "size"], {"lat": 0, "lng": 1, "size": 2}),
        (["Post Code", "Name"], {"postcode": 0, "name": 1}),
    ],
)
def test_columns_are_found_by_their_usual_names(headers, expected):
    assert detect_columns(headers) == expected


def test_a_mapping_overrides_the_guess_and_may_name_any_field():
    found = detect_columns(
        ["northing", "easting", "Ref", "footfall"],
        {"lat": "northing", "lng": "easting", "weight": "Footfall"},
    )
    assert found == {"lat": 0, "lng": 1, "weight": 3, "id": 2}
    with pytest.raises(InputError, match=r"columns.lat names 'Lat Y'.*'a', 'b'"):
        detect_columns(["a", "b"], {"lat": "Lat Y"})


async def test_a_place_column_names_only_a_list_of_places(app, tmp_path):
    names = {}
    for headers in ("Store,lat,lng", "Store Code,Store,lat,lng", "Store,Store Name,lat,lng"):
        path = csv_file(tmp_path, f"{headers}\n")
        names[headers] = (await read_file(app, {"file": path}, "stores"))[1].columns.get("name")
    assert names == {
        "Store,lat,lng": "Store",
        "Store Code,Store,lat,lng": "Store",
        "Store,Store Name,lat,lng": "Store Name",
    }
    path = csv_file(tmp_path, "practice,lat,lng\n")
    assert "name" not in (await read_file(app, {"file": path}, "members"))[1].columns


@pytest.mark.parametrize("value", ["nan", "inf", float("inf"), "heavy"])
def test_a_point_number_that_is_no_finite_number_is_refused(value):
    with pytest.raises(InputError, match="`weight` is a number"):
        point_of({"lat": 51.5, "lng": -0.1, "weight": value}, param="stores", index=1)


async def test_a_csv_row_keeps_its_id_and_bad_rows_are_named_by_row(app, tmp_path):
    path = csv_file(
        tmp_path,
        "Customer ID,Latitude,Longitude\nc1,53.4,-2.2\n,,\nc3,,\nc4,abc,-2.2\nc5,-2.2,253.4\nc6,153.4,-2.2\n",
    )
    points, read = await read_file(app, {"file": path})
    assert [(p.id, p.extra["row"], p.source) for p in points] == [("c1", 2, f"file:{path}##2")]
    assert [(s.row, s.reason) for s in read.skipped] == [
        (4, "no coordinates"),
        (5, "lat/lng 'abc', '-2.2' are not numbers"),
        (6, "(-2.2, 253.4) is off the globe"),
        (7, "(153.4, -2.2) is off the globe — are lat and lng swapped?"),
    ]
    assert read.skipped_missing().what == "4 row(s) of c.csv"


async def test_rows_without_coordinates_in_a_file_with_postcodes_point_to_geocode(app, tmp_path):
    path = csv_file(tmp_path, "Post Code,lat,lng\nLS1 6HD,53.8,-1.5\nM1 1AE,,\n")
    columns = {"postcode": "Post Code", "lat": "lat", "lng": "lng"}
    _, read = await read_file(app, {"file": path, "columns": columns, "rows": "2-3"})
    assert read.skipped_missing().how_to_get_it == (
        f"run `geocode` with file={path!r}, columns={read.columns!r}, then pass the `points_id` it "
        "returns in its place (it geocodes every row; `rows` is not one of its settings)"
    )


async def test_rows_without_coordinates_in_a_file_with_towns_point_to_geocode(app, tmp_path):
    path = csv_file(tmp_path, "town,lat,lng\nLeeds,53.8,-1.5\nYork,,\n")
    _, read = await read_file(app, {"file": path})
    assert read.skipped_missing().how_to_get_it.startswith(f"run `geocode` with file={path!r}")


async def test_without_an_id_column_each_point_is_its_row(app, tmp_path):
    points, read = await read_file(app, {"file": csv_file(tmp_path, "lat,lng\n53.4,-2.2\n53.5,-2.3\n")})
    assert [(p.id, p.name) for p in points] == [("row_2", None), ("row_3", None)]
    assert "no id column" in read.note


async def test_a_semicolon_csv_with_decimal_commas_reads(app, tmp_path):
    path = tmp_path / "eu.csv"
    path.write_text("name;lat;lng\nParis;48,8566;2,3522\n", encoding="cp1252")
    (point,), _ = await read_file(app, {"file": str(path)})
    assert (point.name, point.lat, point.lng) == ("Paris", 48.8566, 2.3522)


async def test_an_excel_sheet_is_read_by_name_and_numbers_stay_ids(app, tmp_path):
    path = xlsx(
        tmp_path / "estate.xlsx",
        {
            "Notes": [["read me"]],
            "Stores": [
                [None],
                ["Store code", "Store name", "lat", "lng", "rank"],
                [1042, "Kirkstall", 53.812, -1.601, 1],
            ],
        },
    )
    (point,), read = await read_file(app, {"file": path, "sheet": "stores"})
    # Excel holds 1042 as a float; the header's own row number counts.
    assert (point.id, point.name, point.extra["row"], point.rank) == ("1042", "Kirkstall", 3, 1)
    assert read.sheet == "Stores"
    with pytest.raises(InputError, match="no sheet 'C'; its sheets are 'Notes', 'Stores'"):
        await read_file(app, {"file": path, "sheet": "C"})


async def test_an_old_style_xls_workbook_reads(app):
    points, read = await read_file(app, {"file": str(FIXTURES / "depots.xls")})
    assert read.sheet == "Depots"
    assert [(p.id, p.name, p.lat) for p in points] == [("D1", "Warrington", 53.423), ("D2", "Preston", 53.79)]
    assert [(s.row, s.reason) for s in read.skipped] == [(4, "no coordinates")]


async def test_geojson_points_read_and_other_geometries_are_reported(app, tmp_path):
    path = tmp_path / "sites.geojson"
    path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": [-1.6, 53.8]},
                        "properties": {"id": "s1", "name": "One"},
                    },
                    {
                        "type": "Feature",
                        "geometry": {"type": "Polygon", "coordinates": []},
                        "properties": {"id": "s2"},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    points, read = await read_file(app, {"file": str(path)})
    assert [(p.id, p.lat, p.lng) for p in points] == [("s1", 53.8, -1.6)]
    assert [(s.row, s.reason) for s in read.skipped] == [(2, "a Polygon feature, not a Point")]


@pytest.mark.parametrize("rows", ["3-4", [3, 4], "3:4"])
async def test_rows_takes_a_slice_of_the_sheet_by_row_number(app, tmp_path, rows):
    path = csv_file(tmp_path, "id,lat,lng\na,1,1\nb,2,2\nc,3,3\nd,4,4\n")
    points, read = await read_file(app, {"file": path, "rows": rows})
    assert [p.id for p in points] == ["b", "c"]
    assert (read.rows, read.row_range) == (2, (3, 4))


async def test_a_bad_rows_range_says_how_to_write_one(app, tmp_path):
    with pytest.raises(InputError, match='rows must be "first-last"'):
        await read_file(app, {"file": csv_file(tmp_path, "id,lat,lng\na,1,1\n"), "rows": "all"})


async def test_rows_past_the_row_limit_are_reported_not_read_unless_sliced(app, tmp_path, monkeypatch):
    monkeypatch.setattr(points_module, "MAX_ROWS", 2)
    path = csv_file(tmp_path, "lat,lng\n1,1\n2,2\n3,3\n4,4\n")
    points, read = await read_file(app, {"file": path})
    assert len(points) == 2
    assert [(s.row, s.reason) for s in read.skipped] == [(4, "and the 2 rows after it: past the 2-row limit")]
    points, read = await read_file(app, {"file": path, "rows": "4-5"})
    assert ([p.lat for p in points], read.skipped) == ([3.0, 4.0], [])


async def test_a_path_that_cant_be_read_says_why(tmp_path, monkeypatch):
    with pytest.raises(InputError, match=r"No file at 'nope.csv'.*Pass the file's absolute path"):
        await resolve_path("nope.csv")
    with pytest.raises(InputError, match="not a regular file but a directory"):
        await resolve_path(str(tmp_path))
    odd = tmp_path / "x.parquet"
    odd.write_bytes(b"x")
    with pytest.raises(InputError, match="not a format this reads"):
        await resolve_path(str(odd))
    # A mistyped path can name something enormous: refused before it is read.
    monkeypatch.setattr(points_module, "MAX_FILE_BYTES", 10)
    big = tmp_path / "big.csv"
    big.write_bytes(b"x" * 11)
    with pytest.raises(InputError, match="past the"):
        await resolve_path(str(big))


async def test_a_relative_path_resolves_in_the_clients_working_directory(tmp_path):
    (tmp_path / "stores.csv").write_text("lat,lng\n1,1\n", encoding="utf-8")

    async def roots() -> list[Path]:
        return [tmp_path]

    with reading_files(roots):
        assert await resolve_path("stores.csv") == tmp_path / "stores.csv"


async def test_the_clients_roots_are_asked_for_only_when_it_has_them(tmp_path, monkeypatch):
    uris = [(tmp_path / "my project").as_uri(), "https://example.com/"]

    class Session:
        async def list_roots(self):
            return SimpleNamespace(roots=[SimpleNamespace(uri=u) for u in uris])

    def context(roots: object) -> Any:
        return SimpleNamespace(client_capabilities=SimpleNamespace(roots=roots), session=Session())

    assert await server._client_dirs(context(object()))() == [tmp_path / "my project"]
    assert await server._client_dirs(context(None))() == []
    assert await server._client_dirs(None)() == []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import nturl2path
    monkeypatch.setattr(server, "url2pathname", nturl2path.url2pathname)
    uris[:] = ["file:///C:/Users/Ann%20Lee/Work"]
    assert await server._client_dirs(context(object()))() == [Path("C:\\Users\\Ann Lee\\Work")]


async def test_a_file_item_carries_its_keys_and_is_stored_for_the_next_tool(app, tmp_path):
    path = csv_file(tmp_path, "id,lat,lng,weight\na,53.4,-2.2,\nb,,,\nc,53.5,-2.3,7\n")
    with reading_files(no_roots) as reads:
        found = await read_points(
            app, [{"file": path, "weight": 5, "tier": "gold"}], param="origins", maximum=10
        )
    assert [(p.id, p.weight, p.extra["tier"]) for p in found.points] == [("a", 5, "gold"), ("c", 7, "gold")]
    (read,) = reads
    assert (read.param, [s.row for s in read.skipped]) == ("origins", [3])
    assert read.note.startswith("origins: read 2 of 3 rows from c.csv")
    stored = app.store.require(read.points_id, Points)
    assert [u.row for u in stored.unplaced] == [3]
    again = await read_points(app, [{"points_id": read.points_id}], param="origins", maximum=10)
    assert again.points == found.points


async def test_a_file_exported_from_a_poi_search_keeps_its_pois(app, tmp_path):
    pois_id = app.store.put(Pois(features=(Poi(id="p1", lat=53.8, lng=-1.5),), count=1), "1 POI")
    path = csv_file(tmp_path, "id,lat,lng\np1,53.8,-1.5\n", name=f"{pois_id}.csv")
    (point,), _ = await read_file(app, {"file": path})
    assert point.source == "poi:p1"


async def test_a_file_with_no_coordinates_says_what_to_do(app, tmp_path):
    with pytest.raises(InputError, match=r"has postcodes.*run `geocode` with file="):
        await read_file(app, {"file": csv_file(tmp_path, "id,postcode\nm1,LS1 4AP\n")})
    with pytest.raises(InputError, match=r'no latitude and longitude columns.*"lat": "Y"'):
        await read_file(app, {"file": csv_file(tmp_path, "id,north\nm1,4\n")})


async def test_plain_points_carry_their_keys(app):
    found = await read_points(
        app,
        [
            {
                "lat": 51.5,
                "lng": -0.1,
                "name": "A",
                "id": 7,
                "size": "12",
                "modes": ["walking", "driving"],
                "note": "x",
            }
        ],
        param="stores",
        maximum=20,
    )
    (point,) = found.points
    assert (point.name, point.id, point.size) == ("A", "7", 12.0)
    assert point.extra == {"modes": "walking,driving", "note": "x"}


@pytest.mark.parametrize(
    "item",
    [
        {"lat": 51.5},
        {"latitude": 51.5, "longitude": -0.1},
        {"lat": "north", "lng": -0.1},
        {"area_id": "area_1"},
        {"category": "cafe"},
    ],
)
async def test_a_point_without_numeric_lat_and_lng_is_refused_by_position(app, item):
    with pytest.raises(InputError, match="origins item 2 needs numeric lat and lng, or a geo_id"):
        await read_points(app, [{"lat": 51.5, "lng": -0.1}, item], param="origins", maximum=20)


async def test_a_number_key_that_is_no_number_is_refused_by_position(app):
    with pytest.raises(InputError, match="stores item 1: `weight` is a number; got 'lots'"):
        await read_points(app, [{"lat": 51.5, "lng": -0.1, "weight": "lots"}], param="stores", maximum=2)


async def test_a_geo_id_expands_to_its_point(app):
    geo_id = put_geo(app.store, Point(lat=51.53, lng=-0.12, name="Kings Cross"), country="GB")
    (point,) = (await read_points(app, [{"geo_id": geo_id, "weight": 2}], param="stores", maximum=20)).points
    assert point == Point(
        lat=51.53, lng=-0.12, id=geo_id, name="Kings Cross", source=f"geo:{geo_id}", weight=2
    )


async def test_a_name_on_a_geo_id_replaces_the_stored_name(app):
    address = "London King's Cross, Euston Road, King's Cross, London Borough of Camden, N1C 4AP"
    geo_id = put_geo(app.store, Point(lat=51.53, lng=-0.12, name=address), country="GB")
    (point,) = (
        await read_points(app, [{"geo_id": geo_id, "name": "King's Cross"}], param="destinations", maximum=20)
    ).points
    assert (point.name, point.id, point.source) == ("King's Cross", geo_id, f"geo:{geo_id}")


async def test_a_name_on_a_one_poi_reference_only_fills_blanks(app):
    """Only a geo_id's keys win: a pois_id that came to one POI keeps its own."""
    pois_id = app.store.put(
        Pois(features=(Poi(lat=51.5, lng=-0.1, id="a", name="Tesco Express"),), count=1), "one POI"
    )
    (point,) = (
        await read_points(app, [{"pois_id": pois_id, "name": "Shop", "id": "x"}], param="stores", maximum=20)
    ).points
    assert (point.id, point.name) == ("a", "Tesco Express")


async def test_a_category_reference_reads_the_areas_pois_with_its_keys(app, put_area, data_api):
    sent: list[dict[str, Any]] = []
    served = data_api.places_in_cells

    async def places_in_cells(cells, **kwargs):
        sent.append(kwargs)
        return await served(cells, **kwargs)

    data_api.places_in_cells = places_in_cells
    area_id = put_area({CENTRE: 60})
    found = await read_points(
        app,
        [{"category": "cafe", "area_id": area_id, "size": 5, "verified": True}],
        param="stores",
        maximum=20,
    )
    assert [(p.name, p.size, p.source) for p in found.points] == [
        ("Cafe Nero", 5, "poi:cafe-nero"),
        ("Pret", 5, "poi:pret"),
    ]
    assert sent == [{"category": "cafe", "brand": None, "verified": True}]
    assert found.empty == found.capped == []


async def test_a_cells_group_without_a_country_is_placed_by_its_cell(app):
    rid = app.store.put(
        Cells(value_label="seconds", groups=(Group(id="s0", name="Kirkstall", cells={CENTRE: 60}),)),
        "Market share",
    )
    item = {"brand": "Pret", "area_id": f"{rid}/Kirkstall"}
    found = await read_points(app, [item], param="targets", maximum=20)
    assert len(found.points) == 2


async def test_a_reference_that_finds_nothing_or_a_full_page_is_reported(app, put_area, data_api):
    area_id = put_area({CENTRE: 60})
    data_api.cafes = []
    found = await read_points(
        app, [{"category": "cafe", "area_id": area_id}], param="targets", maximum=20, minimum=0
    )
    assert found.empty == [f'targets {{category: "cafe", area_id: "{area_id}"}}']
    assert found.missing[0].what.startswith("points for targets")

    data_api.cafes = [feature("Cafe Nero", *LEEDS)]

    async def full_page(cells, **kwargs):
        return {"features": data_api.cafes, "truncated": True}

    data_api.places_in_cells = full_page
    found = await read_points(app, [{"category": "cafe", "area_id": area_id}], param="targets", maximum=20)
    assert found.capped == [
        f'targets {{category: "cafe", area_id: "{area_id}"}}: only 1 read; more lie past the Data API\'s page'
    ]


async def test_a_reference_is_checked_before_any_poi_is_read(app, put_area):
    area_id = put_area({CENTRE: 60})
    with pytest.raises(InputError, match="stores item 1: `verified` is true or false"):
        await read_points(
            app, [{"category": "cafe", "area_id": area_id, "verified": "true"}], param="stores", maximum=20
        )
    with pytest.raises(InputError, match="gymnasium"):
        await read_points(app, [{"category": "gymnasium", "area_id": area_id}], param="stores", maximum=20)


async def test_a_pois_id_expands_to_its_stored_pois_and_says_when_it_was_cut(app):
    features = (Poi(id="A", name="A", lat=51.5, lng=-0.1), Poi(name="Depot", lat=51.51, lng=-0.11))
    pois_id = app.store.put(Pois(features=features, count=7, truncated=True), "2 of 7 POIs")
    found = await read_points(app, [{"pois_id": pois_id, "weight": 2}], param="origins", maximum=20)
    assert [(p.name, p.weight, p.source) for p in found.points] == [("A", 2, "poi:A"), ("Depot", 2, None)]
    assert found.capped == [f'origins {{pois_id: "{pois_id}"}}: only 2 of its 7 POIs were stored']
    floor = app.store.put(Pois(features=features, count=7, count_exact=False, truncated=True), "floor")
    found = await read_points(app, [{"pois_id": floor}], param="origins", maximum=20)
    assert "only 2 of its at least 7 POIs" in found.capped[0]
    empty = app.store.put(Pois(features=(), count=0), "none")
    found = await read_points(app, [{"pois_id": empty}], param="targets", maximum=20, minimum=0)
    assert found.empty == [f'targets {{pois_id: "{empty}"}}']


async def test_plain_points_past_the_cap_are_counted_whole(app):
    with pytest.raises(InputError) as refused:
        await read_points(
            app,
            [{"lat": 51.5, "lng": -0.1}] * 4,
            param="origins",
            maximum=3,
            past_cap=" Raise TRAVELTIME_HPM.",
        )
    assert str(refused.value) == "origins: 4 points is past the 3 cap. Pass at most 3. Raise TRAVELTIME_HPM."


async def test_a_reference_past_the_cap_stops_fetching_and_names_the_levers(app, put_area, data_api):
    calls = 0
    served = data_api.places_in_cells

    async def counted(cells, **kwargs):
        nonlocal calls
        calls += 1
        return await served(cells, **kwargs)

    data_api.places_in_cells = counted
    ref = {"category": "cafe", "area_id": put_area({CENTRE: 60})}
    with pytest.raises(InputError) as refused:
        await read_points(app, [ref, ref], param="networks.gyms", maximum=1)
    assert calls == 1
    message = str(refused.value)
    assert message.startswith(f'networks.gyms: {{category: "cafe", area_id: "{ref["area_id"]}"}} and ')
    assert "expanded to 2 points, past the 1 cap." in message
    assert "`verified: true`" in message and "`pois`" in message


async def test_a_short_list_says_which_reference_to_fix(app, put_area, data_api):
    data_api.cafes = []
    ref = {"category": "cafe", "area_id": put_area({CENTRE: 60})}
    with pytest.raises(InputError, match=r"matched no POIs. Widen the category"):
        await read_points(app, [ref], param="stores", maximum=12)
    with pytest.raises(InputError, match=r"left 1 point\(s\), short of the 2 needed"):
        await read_points(app, [{"lat": 51.5, "lng": -0.1}, ref], param="stores", maximum=12, minimum=2)
    with pytest.raises(InputError, match="stores needs at least 2 points; got 1"):
        await read_points(app, [{"lat": 51.5, "lng": -0.1}], param="stores", maximum=12, minimum=2)


async def test_a_file_past_the_cap_is_taken_in_slices(app, tmp_path):
    path = csv_file(tmp_path, "lat,lng\n" + "51.5,-0.1\n" * 800, name="m.csv")
    with reading_files(no_roots), pytest.raises(InputError) as refused:
        await read_points(app, [{"file": path}], param="members", maximum=500)
    message = str(refused.value)
    assert message.startswith(f"members: {path} gave 800 points, past the 500 cap.")
    assert '"rows": "2-501"' in message and '"rows": "502-801"' in message


def test_stored_ids_from_two_countries_are_refused(app, put_area):
    gb = put_geo(app.store, Point(lat=53.8, lng=-1.5), country="GB")
    nl = put_area({CENTRE: 60}, country="NL")
    assert stored_country(app.store, [{"geo_id": gb}, {"lat": 1, "lng": 1}]) == "GB"
    with pytest.raises(InputError, match=f"`{gb}` is GB but `{nl}` is NL"):
        stored_country(app.store, [{"geo_id": gb}, {"category": "cafe", "area_id": nl}])


def test_unique_ids_number_repeats_and_fill_blanks():
    assert unique_ids(["A", None, "A", " "], "Site ") == ["A", "Site 2", "A (2)", "Site 4"]
