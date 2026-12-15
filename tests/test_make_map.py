"""`make_map`: each kind drawn as cells, shapes, pins and lines; rings and
bands as one scale; the caller's labels and answer; census colouring; one pin
per place; and the map page, `reload_map` and the file."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fakes import CENTRE, LEEDS, RING, YORK, matrix_record

from traveltime_mcp.clients.data_api import DEMOGRAPHIC_FIELDS, Census, DataApiError
from traveltime_mcp.clients.traveltime import RouteLeg, Search
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.solver_types import DemandAllocation, Diagnostics, Solution, Totals
from traveltime_mcp.core.timing import Timing
from traveltime_mcp.render import colors
from traveltime_mcp.render.map_html import SECONDS, Canvas
from traveltime_mcp.results import records
from traveltime_mcp.results.records import (
    Area,
    Band,
    Cells,
    Division,
    Geo,
    Group,
    Meet,
    Person,
    Poi,
    Points,
    Pois,
    Ranking,
    RankingRow,
    Route,
    Run,
    Shape,
    Table,
)
from traveltime_mcp.tools.make_map import MAP_APP, MapResult, _merge_crowded

SHOP = Point(*LEEDS, name="Shop")
SQUARE = [[(-1.55, 53.79), (-1.54, 53.79), (-1.54, 53.80), (-1.55, 53.79)]]


def _data(path: str) -> dict[str, Any]:
    prefix = "  const DATA = "
    line = next(ln for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.startswith(prefix))
    data: dict[str, Any] = json.loads(line.removeprefix(prefix).removesuffix(";"))
    return data


async def _map(tool, ids: list[Any], **kw: Any) -> tuple[Any, dict[str, Any]]:
    called = await tool("make_map", result_ids=ids, **kw)
    return called, _data(called.out["ids"]["file"])


def _ring(lo: int, hi: int, cells: dict[str, int | None], origin: Point = SHOP) -> Area:
    return Area(
        cells=cells,
        mode="driving",
        band=Band(lower_minutes=lo, upper_minutes=hi, search_minutes=30),
        origins=(origin,),
        timing=Timing(Search()),
    )


async def test_a_map_is_written_drawn_and_sent_to_the_page_out_of_the_models_view(app, server, tool):
    rid = app.store.put(Geo(point=Point(*LEEDS, name="Leeds")), "Leeds (53.79650, -1.54780)")
    called, data = await _map(tool, [rid], title="Origin map")
    path = called.out["ids"]["file"]
    assert Path(path).parts[-2:] == ("maps", "origin-map.html")
    assert called.out["ids"] == {"file": path, "drawn": [rid]}
    assert called.out["summary"] == {
        "map_title": "Origin map",
        "cell_layers": 0,
        "markers": 1,
        "lines": 0,
        "layers": [],
    }
    assert called.out["data"] == [{"id": rid, "kind": "geo", "layers": 0, "markers": 1, "lines": 0}]
    counts = "0 cell layer(s), 1 marker(s), 0 line(s)"
    assert called.text.splitlines()[0] == f"Map written to `{path}` ({counts})."
    assert [(m["label"], m["icon"]) for m in data["markers"]] == [("Leeds", "pin")]
    result = await server.call_tool("make_map", {"result_ids": [rid], "title": "Origin map"})
    assert result.meta["traveltime-mcp/map"]["title"] == "Origin map"
    assert "ttKey" not in json.dumps(result.structured_content)
    # The page asks for a replayed result's data back by file.
    back = await server.call_tool("reload_map", {"file": result.structured_content["ids"]["file"]})
    assert back.meta["traveltime-mcp/map"] == result.meta["traveltime-mcp/map"]
    tools = {t.name: t for t in await server.list_tools()}
    assert tools["make_map"].meta == {"ui": {"resourceUri": MAP_APP}}
    assert tools["reload_map"].meta == {"ui": {"resourceUri": MAP_APP, "visibility": ["app"]}}
    (page,) = await server.read_resource(MAP_APP)
    assert "const DATA = null;" in page.content
    # A second map of the same title never overwrites the first.
    again = await tool("make_map", result_ids=[rid], title="Origin map")
    assert again.out["ids"]["file"].endswith("origin-map-3.html")


async def test_reload_map_reads_only_a_runs_maps(app, server, tool):
    root = app.workspace.root
    for where in ("runs/a/maps", "runs/a/exports", "elsewhere/maps"):
        (root / where).mkdir(parents=True)
        (root / where / "m.html").write_text('  const DATA = {"title": "t"};\n', encoding="utf-8")
    good = await server.call_tool("reload_map", {"file": str(root / "runs/a/maps/m.html")})
    assert good.meta == {"traveltime-mcp/map": {"title": "t"}}
    gone = await server.call_tool("reload_map", {"file": str(root / "runs/b/maps/m.html")})
    assert gone.meta == {"traveltime-mcp/expired": True}
    for where in ("runs/a/exports", "elsewhere/maps"):
        refused = await tool("reload_map", refused=True, file=str(root / where / "m.html"))
        assert "Not a map in" in refused.error


async def test_an_id_that_draws_nothing_is_named_and_a_map_of_nothing_refused(app, tool):
    rid = app.store.put(Geo(point=Point(*LEEDS)), "Leeds")
    called = await tool("make_map", result_ids=[rid, "area_0000000000000000"])
    assert called.out["missing"] == [{"what": "`area_0000000000000000`", "why": "skipped — not found"}]
    assert called.out["ids"]["drawn"] == [rid]
    table = app.store.put(Table(header=("origin_id",), rows=(("s1",),)), "nearest")
    refused = await tool("make_map", refused=True, result_ids=[table, "table_gone"])
    assert f"Nothing to map: {table} (table: not mappable); table_gone (not found)" in refused.error


async def test_one_catchments_rings_share_a_hue_lighter_outward_and_pin_their_origin_once(app, tool):
    inner = app.store.put(_ring(0, 15, {CENTRE: 60}), "0–15 min")
    outer = app.store.put(_ring(15, 30, {RING[0]: 1200}), "15–30 min")
    other = app.store.put(
        _ring(0, 30, {RING[3]: 600}, Point(*YORK, name="Depot")).model_copy(
            update={"band": Band(lower_minutes=0, upper_minutes=30, search_minutes=45)}
        ),
        "Depot",
    )
    _, data = await _map(tool, [inner, outer, other])
    hue = colors.CATEGORY_COLORS[0]
    assert [layer["color"] for layer in data["layers"]] == [
        colors.ring_color(hue, 0, 2),
        colors.ring_color(hue, 1, 2),
        colors.CATEGORY_COLORS[1],
    ]
    assert [(m["label"], m["color"], m["layer"]) for m in data["markers"]] == [
        ("Shop", hue, 0),
        ("Depot", colors.CATEGORY_COLORS[1], 2),
    ]
    assert data["description"] == "Driving · within 30 min · within 45 min · typical weekday morning"
    # Alone on the map, one store's rings each take a step of the time ramp.
    _, alone = await _map(tool, [inner, outer])
    assert [layer["color"] for layer in alone["layers"]] == [
        colors.lone_ring_color(0, 2),
        colors.lone_ring_color(1, 2),
    ]


async def test_a_repeated_catchment_label_is_led_by_its_origin(app, tool, tt):
    label = "0–30 min driving catchment (GB)"
    named = [
        app.store.put(Area(cells={h: 600}, origins=(Point(*LEEDS, name=n),)), label)
        for h, n in ((CENTRE, "Salisbury"), (RING[0], "Bath"))
    ]
    _, data = await _map(tool, named)
    assert [r["label"] for r in data["legend"]] == [
        "Salisbury — 0–30 min driving catchment (GB)",
        "Bath — 0–30 min driving catchment (GB)",
    ]
    unnamed = [
        app.store.put(Area(cells={CENTRE: 60}, origins=(Point(lat, -1.5),)), "60 min") for lat in (53.7, 53.8)
    ]
    _, data = await _map(tool, unnamed)
    assert [r["label"] for r in data["legend"]] == ["Briggate, Leeds — 60 min"] * 2

    async def nowhere(lat: float, lng: float) -> dict[str, str]:
        return {}

    tt.reverse_geocode = nowhere
    elsewhere = [
        app.store.put(Area(cells={CENTRE: 60}, origins=(Point(lat, -1.5),)), "60 min") for lat in (53.5, 53.6)
    ]
    _, data = await _map(tool, elsewhere)
    assert [r["label"] for r in data["legend"]] == ["53.5000, -1.5000 — 60 min", "53.6000, -1.5000 — 60 min"]
    union = Area(cells={CENTRE: 60}, origins=(SHOP, Point(*YORK, name="Depot")))
    _, data = await _map(tool, [app.store.put(union, "union"), app.store.put(union, "union")])
    assert [r["label"] for r in data["legend"]] == ["union", "union"]


async def test_the_caller_labels_a_result_marks_the_answer_and_a_table_stands_for_its_areas(app, tool):
    a1 = app.store.put(Area(cells={CENTRE: 60}, origins=(SHOP,)), "Shop catchment")
    a2 = app.store.put(Area(cells={RING[3]: 60}, origins=(Point(*YORK, name="Depot"),)), "Depot catchment")
    table = app.store.put(Table(header=("origin_id", "area_id"), rows=(("s1", a1), ("s2", a2))), "rings")
    far = app.store.put(Geo(point=Point(*YORK)), "York")
    _, data = await _map(tool, [{"id": table, "label": "Our stores", "role": "answer"}, far])
    assert [(r["heading"], r["label"]) for r in data["legend"][:2]] == [
        ("Our stores", "Shop catchment"),
        ("Our stores", "Depot catchment"),
    ]
    assert data["layers"][0]["label"] == "Our stores: Shop catchment"
    assert data["layers"][0]["opacity"] == 0.8
    assert [f["properties"]["layer"] for f in data["outlines"]["features"]] == [0, 1]
    _, one = await _map(tool, [{"id": a1, "label": "Our shop", "role": "answer"}, far])
    assert one["legend"][0]["label"] == "Our shop"
    # The answer sets the opening view; the context result is outside it.
    north = one["bounds"][3]
    assert north < YORK[0]


async def test_demographic_colours_an_area_by_a_census_field_and_its_origin_stays_red(app, tool, data_api):
    async def population_cells(cells: list[str], *, country: str | None) -> dict[str, Census]:
        return {CENTRE: Census(age_65_plus_share=0.2), RING[0]: Census(age_65_plus_share=0.3)}

    data_api.population_cells = population_cells
    rid = app.store.put(Area(cells={CENTRE: 60, RING[0]: 600, RING[1]: 900}, origins=(SHOP,)), "catchment")
    called, data = await _map(tool, [rid], demographic="age_65_plus_share")
    (layer,) = data["layers"]
    assert (layer["label"], layer["unit"]) == ("Residents aged 65+", "share")
    assert layer["ramp"] and layer["missing"] == colors.NO_DATA
    assert [(m["color"], m["layer"]) for m in data["markers"]] == [(colors.ORIGIN, None)]
    assert called.out["summary"]["demographic"] == "age_65_plus_share"

    async def outside(cells: list[str], *, country: str | None) -> dict[str, Census]:
        raise DataApiError("This location is outside every country the Data API serves.")

    data_api.population_cells = outside
    called, data = await _map(tool, [rid], demographic="age_65_plus_share")
    assert called.out["missing"] == [
        {
            "what": f"`age_65_plus_share` colouring for `{rid}`",
            "why": "This location is outside every country the Data API serves.",
        }
    ]
    assert data["layers"][0]["label"] == "catchment" and data["markers"][0]["layer"] == 0


async def test_every_census_field_is_an_option_with_its_label(server):
    (listed,) = [t for t in await server.list_tools() if t.name == "make_map"]
    assert listed.input_schema["properties"]["demographic"]["enum"] == list(DEMOGRAPHIC_FIELDS)


def test_cell_groups_take_grey_shared_banded_or_palette_colours(app):
    canvas = Canvas(ref="cells_1", summary="coverage")
    Cells(
        value_label="seconds",
        networks={"ours": (SHOP,), "theirs": (Point(*YORK, name="Rival"),)},
        groups=(
            Group(id="gap", name="Nobody (gap)", cells={CENTRE: None}, gap=True, metrics={"networks": []}),
            Group(
                id="ours+theirs",
                name="Both",
                cells={RING[0]: 300.0},
                metrics={"networks": ["ours", "theirs"]},
            ),
            Group(id="ours", name="Ours only", cells={RING[1]: 300.0}, metrics={"networks": ["ours"]}),
        ),
    ).map_items(canvas, app.store)
    assert [(layer.color, layer.opacity) for layer in canvas.layers] == [
        (colors.GAP, colors.QUIET_OPACITY),
        (colors.SHARED_COLOR, None),
        (colors.CATEGORY_COLORS[0], None),
    ]
    assert all(layer.people_basis == "cells_1" for layer in canvas.layers)
    # A competitor's stores wear a dark flag; ours the next pin colour.
    assert [(m.label, m.color, m.icon, m.role) for m in canvas.markers] == [
        ("Shop", colors.PIN_SET[0], "store", "ours stores"),
        ("Rival", colors.COMPETITOR, "competitor", "theirs stores"),
    ]
    bands = Canvas()
    sites = Cells(
        value_label="sites",
        groups=(
            Group(id="2", name="2 sites", cells={CENTRE: 2.0}, band=1),
            Group(id="1", name="1 site", cells={RING[0]: 1.0}),
        ),
    )
    sites.map_items(bands, app.store)
    assert [layer.color for layer in bands.layers] == [colors.BAND_COLORS[1], colors.BAND_COLORS[1]]


def test_a_territory_pins_its_store_and_a_ranked_answer_numbers_its_best_cells(app):
    canvas = Canvas()
    Cells(
        value_label="seconds",
        groups=(
            Group(
                id="p0",
                name="New site",
                cells={CENTRE: 60.0},
                site=SHOP,
                metrics={"role": "proposed", "expected_customers": 1200},
            ),
        ),
    ).map_items(canvas, app.store)
    (layer,) = canvas.layers
    assert (layer.unit, layer.shade) == (SECONDS, True)
    (pin,) = canvas.markers
    assert (pin.icon, pin.role, pin.layer, pin.detail) == (
        "proposed",
        "proposed store (market share)",
        0,
        "1,200 expected customers",
    )
    ranked = Cells(
        value_label="score",
        ranked=True,
        groups=(Group(id="r", name="Ranked", cells={CENTRE: 0.5, RING[0]: 0.9, RING[1]: 0.5}),),
    )
    answer = Canvas(role="answer")
    ranked.map_items(answer, app.store)
    # Highest first; a tie keeps the order it was ranked in.
    assert [(m.number, m.label) for m in answer.markers] == [
        (1, "#1 — 0.9 score"),
        (2, "#2 — 0.5 score"),
        (3, "#3 — 0.5 score"),
    ]
    context = Canvas()
    ranked.map_items(context, app.store)
    assert context.markers == []


def test_a_matrix_links_origins_to_their_nearest_and_an_adequacy_matrix_its_members(app):
    plain = Canvas()
    matrix_record().map_items(plain, app.store)
    assert [(m.role, m.label) for m in plain.markers] == [
        ("Destination", "Shop"),
        ("Destination", "Depot"),
        ("Origin", "Home"),
        ("Origin", "o2"),
    ]
    assert [line.coords for line in plain.lines] == [[LEEDS, LEEDS], [YORK, YORK]]
    adequacy = Canvas()
    matrix_record(roles={"d1": "facility", "d2": "candidate"}).map_items(adequacy, app.store)
    assert [(m.role, m.color) for m in adequacy.markers] == [
        ("Facility", colors.DEST),
        ("Candidate site", colors.CANDIDATE),
        # The uncovered first, so a cap drops covered members first.
        ("Member, uncovered", colors.UNSERVED),
        ("Member, covered", colors.SERVED),
    ]
    assert [line.label for line in adequacy.lines] == ["covered by"]


async def test_a_run_pins_its_sites_by_role_and_says_when_its_matrix_is_gone(app, tool):
    solution = Solution(
        problem_type="p-median",
        chosen_facility_ids=["d1"],
        allocations=[DemandAllocation("o1", "d1", 300, 1.0), DemandAllocation("o2", "d2", 600, 1.0)],
        unallocated_demand_ids=[],
        facility_stats=[],
        objective=0.0,
        totals=Totals(2.0, 1.0),
        diagnostics=Diagnostics(0, 0, 0),
    )
    run = app.store.put(Run(matrix_id=app.store.put(matrix_record(), "m"), solution=solution), "a run")
    _, data = await _map(tool, [run])
    assert [r["label"] for r in data["legend"]] == [
        "served by",
        "Chosen site",
        "Site not chosen",
        "Demand, unserved",
        "Demand, served",
    ]
    gone = app.store.put(Run(matrix_id="matrix_0000000000000000", solution=solution), "orphan")
    called = await tool("make_map", result_ids=[run, gone])
    assert called.out["missing"][0]["why"].startswith("skipped — run: No stored result with id")


async def test_a_place_two_results_pin_is_drawn_once_with_the_places_own_pin(app, tool):
    pret = Poi(lat=LEEDS[0], lng=LEEDS[1], id="p1", name="Pret", category="cafe")
    pois = app.store.put(Pois(features=(pret,), count=1), "cafes")
    origin = Point(*LEEDS, name="Pret", source="poi:p1")
    catchment = app.store.put(Area(cells={CENTRE: 60}, origins=(origin,)), "Pret catchment")
    called, data = await _map(tool, [catchment, pois])
    assert [m["label"] for m in data["markers"]] == ["Pret — cafe · also: Origin"]
    assert [item["markers"] for item in called.out["data"]] == [0, 1]
    once = f"1 of `{catchment}`'s pins are the same places as `{pois}`'s, drawn once"
    assert once in called.out["basis"]["notes"]


async def test_pins_take_their_glyph_brand_number_and_colour(app, tool, monkeypatch):
    brand = app.store.put(
        Pois(
            brand="tesco",
            count=3,
            features=(
                Poi(
                    lat=LEEDS[0],
                    lng=LEEDS[1],
                    name="Tesco Express",
                    brand="Tesco Express",
                    category="supermarket",
                ),
                Poi(lat=YORK[0], lng=YORK[1], name="Tesco", brand="Tesco", category="supermarket"),
                Poi(lat=LEEDS[0], lng=-1.5, name="Leeds bus station", brand="Tesco", category="bus_station"),
            ),
        ),
        "Tesco",
    )
    stores = app.store.put(
        Points(
            label="stores.csv",
            via="file",
            points=(Point(*LEEDS, id="a", rank=1.0), Point(*YORK, id="b", rank=50.0)),
        ),
        "stores",
    )
    more = app.store.put(Points(label="more.csv", via="file", points=(Point(*YORK, id="c"),)), "more")
    _, data = await _map(tool, [brand, stores, more])
    assert [(m["label"], m["icon"], m["color"], m["number"]) for m in data["markers"]] == [
        ("Tesco Express", "poi", colors.PIN_SET[0], None),
        ("Tesco", "poi", colors.PIN_SET[0], None),
        ("Leeds bus station — bus station", "bus", colors.POI, None),
        ("a", "pin", colors.PIN_SET[1], 1),
        ("b", "pin", colors.PIN_SET[1], None),
        ("c", "pin", colors.PIN_SET[2], None),
    ]
    assert [r["label"] for r in data["legend"]] == [
        "Tesco",
        "Station",
        "Points from stores.csv",
        "Points from more.csv",
    ]
    monkeypatch.setattr(records, "MAX_PINS", 1)
    called = await tool("make_map", result_ids=[brand])
    assert called.out["missing"] == [
        {"what": f"part of `{brand}`", "why": "truncated — pois: drew 1 of 3 markers"}
    ]


async def test_meet_route_shape_and_division_each_draw_their_own(app, tool):
    ranking = Ranking(
        objective="fairest",
        travel_time_s=1800,
        people=(Person(point=Point(*YORK, id="ana"), modes=("driving",)),),
        rows=(RankingRow(id=CENTRE, reached=1, worst_s=600, mean_s=600.0, fair_rank=1),),
    )
    meet = app.store.put(
        Meet(
            modes=("driving",),
            centroids={CENTRE: LEEDS, RING[0]: LEEDS},
            fair_h3=CENTRE,
            central_h3=RING[0],
            ranking=ranking,
        ),
        "where to meet",
    )
    _, data = await _map(tool, [meet])
    assert [c[2] for c in data["cells"]] == [600, None]
    assert data["cells"][0][4] == "worst journey · average 10 min · 1 of 1 reach it · fairest #1"
    assert [(m["label"], m["icon"]) for m in data["markers"]] == [
        ("Fairest place", "fair"),
        ("Least total travel time", "central"),
        ("ana", "person"),
    ]

    leg = RouteLeg(
        mode="car",
        type="road",
        directions="Drive",
        travel_time_s=1200,
        distance_m=20_000,
        coords=[[*LEEDS], [*YORK]],
    )
    route = app.store.put(
        Route(
            mode="driving",
            origin=Point(*LEEDS),
            destination=Point(*YORK),
            travel_time_s=1200,
            departure_time=datetime(2026, 9, 14, 8, tzinfo=UTC),
            legs=(leg,),
        ),
        "a drive",
    )
    _, data = await _map(tool, [route])
    # Both ends wear one colour, so they share one legend row.
    assert [(r["kind"], r["label"]) for r in data["legend"]] == [("line", "a drive"), ("pin", "Route ends")]
    assert data["description"] == "Driving · 20 min journey · departing Mon 14 Sep, 08:00"

    shapes = [
        app.store.put(Shape(geometry=[SQUARE], mode="driving", minutes=m, origins=(SHOP,)), f"{m} min")
        for m in (15, 30)
    ]
    _, data = await _map(tool, shapes)
    hue = colors.CATEGORY_COLORS[0]
    assert [f["properties"]["color"] for f in data["shapes"]["features"]] == [
        colors.ring_color(hue, 0, 2),
        colors.ring_color(hue, 1, 2),
    ]
    assert [m["label"] for m in data["markers"]] == ["Shop"]

    leeds = Division(id="gb-leeds", name="Leeds", type="borough")
    division = Area(cells={CENTRE: None}, country="GB", division=leeds)
    _, data = await _map(tool, [app.store.put(division, "Leeds")])
    assert data["layers"][0]["boundary"] is True and data["layers"][0]["unit"] is None


@pytest.mark.parametrize(
    ("summary", "described"),
    [
        ("Leeds (53.79650, -1.54780)", "Leeds (53.79650, -1.54780)"),
        ("Ranked cells — `area_1`, stored `cells_2`", "Ranked cells —"),
    ],
)
async def test_a_result_with_no_mode_or_time_is_described_by_its_summary(app, tool, summary, described):
    scores = Cells(value_label="score", groups=(Group(id="r", name="r", cells={CENTRE: 1.0}),))
    rid = app.store.put(scores, summary)
    _, data = await _map(tool, [rid])
    assert data["description"] == described


async def test_more_sites_than_colours_draw_as_one_catchment_in_the_band_of_the_nearest_site(app, tool):
    near = [[(-1.55, 53.79), (-1.54, 53.79), (-1.54, 53.80), (-1.55, 53.80), (-1.55, 53.79)]]
    far = [[(-1.57, 53.77), (-1.52, 53.77), (-1.52, 53.82), (-1.57, 53.82), (-1.57, 53.77)]]

    def catchments(sites: int) -> list[str]:
        return [
            app.store.put(
                Shape(
                    geometry=[ring],
                    mode="public_transport",
                    minutes=minutes,
                    origins=(Point(53.79 + i / 100, -1.55, name=f"Site {i}"),),
                ),
                f"{minutes} min",
            )
            for i in range(sites)
            for minutes, ring in ((15, near), (30, far))
        ]

    _, data = await _map(tool, catchments(len(colors.CATEGORY_COLORS)))
    assert len(data["shapes"]["features"]) == 2 * len(colors.CATEGORY_COLORS)

    ids = catchments(7)
    called, data = await _map(tool, ids)
    assert called.out["ids"]["drawn"] == ids
    assert data["shapes"]["features"] == []
    assert [layer["label"] for layer in data["layers"]] == [
        "within 15 min public transport of the nearest of 7 sites",
        "15–30 min public transport of the nearest of 7 sites",
    ]
    assert [layer["color"] for layer in data["layers"]] == [colors.lone_ring_color(r, 2) for r in (0, 1)]
    # Every cell sits in one band, the nearest site's.
    inner = {c[0] for c in data["cells"] if c[1] == 0}
    outer = {c[0] for c in data["cells"] if c[1] == 1}
    assert inner and outer and not inner & outer
    assert [m["label"] for m in data["markers"]] == [f"Site {i}" for i in range(7)]
    assert called.out["basis"]["notes"][0].startswith("14 catchments of 7 sites are drawn as one")
    # A site missing a band leaves every site its own colour, and says why.
    called, data = await _map(tool, catchments(7)[:-1])
    assert len(data["shapes"]["features"]) == 13
    assert called.out["basis"]["notes"][0].endswith("drawn each in its own colour: bands differ")

    # Rings keep their own bounds, a skipped ring's too, and country; roles never merge with each other.
    def rings(i: int) -> list[str]:
        site = Point(53.79 + i / 100, -1.55, name=f"Site {i}")
        bands = [_ring(lo, hi, {RING[lo // 15]: 60 * hi}, site) for lo, hi in ((0, 15), (30, 45))]
        return [app.store.put(r.model_copy(update={"country": "GB"}), "") for r in bands]

    parts, _, _ = _merge_crowded([(MapResult(id=r), app.store.get(r)) for i in range(7) for r in rings(i)])
    assert [(s.summary, s.record.country) for _, s in parts if s] == [
        ("within 15 min driving of the nearest of 7 sites", "GB"),
        ("30–45 min driving of the nearest of 7 sites", "GB"),
    ]
    # Sites whose catchments barely meet (two of seven here) keep their own colours.
    apart = [
        app.store.put(_ring(0, 15, {RING[i % len(RING)]: 60}, Point(53.79 + i / 100, -1.55)), "")
        for i in range(7)
    ]
    _, data = await _map(tool, apart)
    assert len(data["layers"]) == 7
    roles = [{"id": r, "role": "answer" if i < 4 else "background"} for i in range(7) for r in rings(i)]
    _, data = await _map(tool, roles)
    assert len(data["layers"]) == 14
    labelled = [{"id": r, "label": "Pharmacies" if i < 4 else "Clinics"} for i in range(7) for r in rings(i)]
    _, data = await _map(tool, labelled)
    assert len(data["layers"]) == 14
