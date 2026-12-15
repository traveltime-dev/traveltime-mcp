"""The map page: what it inlines and escapes, overlap and shading, the legend's
rows and their extents, and the people total."""

from __future__ import annotations

import json
from typing import Any

import h3
import pytest

from traveltime_mcp.render.colors import NO_DATA, TIME_RAMP, flatten
from traveltime_mcp.render.map_html import ICONS, MapLayer, MapLine, Marker, map_data, map_page

CELL = h3.latlng_to_cell(51.53, -0.11, 9)
A, B, C = h3.grid_ring(CELL, 1)[:3]


def _page(layers: list[MapLayer], **kw: Any) -> tuple[str, dict[str, Any]]:
    html = map_page(map_data(layers, title=kw.pop("title", "T"), tiles_key=kw.pop("tiles_key", None), **kw))
    line = next(ln for ln in html.splitlines() if ln.startswith("  const DATA = "))
    data: dict[str, Any] = json.loads(line.removeprefix("  const DATA = ").removesuffix(";"))
    return html, data


def test_the_page_inlines_its_library_and_draws_on_the_light_basemap():
    html, data = _page(
        [MapLayer(label="0–20 min", color="#08519c", cells={CELL: 600})],
        title="Test catchment",
        tiles_key="test-app-id",
    )
    assert "__DATA__" not in html and "__TITLE__" not in html and CELL in html
    # Nothing is fetched but the tiles: no external script or stylesheet.
    assert "<script src" not in html and "<link" not in html
    assert "MapLibre GL JS" in html and "data:font/woff2;base64,d09GMg" in html
    assert data["style"].endswith("styles/traveltime-light/style.json") and data["ttKey"] == "test-app-id"
    assert html.index("MapLibre GL JS") < html.index("MAP SET-UP") < html.index("const DATA")
    # A widget the host starts collapsed reaches full size and its fit only through this.
    resize = html[html.index("window.addEventListener('resize'") :]
    assert "if (r != null) {\n      moved = true;" in html  # a focused row's view is kept
    assert resize.index("map.resize()") < resize.index("if (!moved) fit(DATA.bounds")


@pytest.mark.parametrize("hostile", ["</script><script>alert(1)</script>", "<!--<script>"])
def test_text_from_a_geocoder_or_poi_cannot_break_out_of_the_page(hostile):
    html, data = _page(
        [MapLayer(label=hostile, color="#08519c", cells={CELL: 600})],
        title=hostile,
        description=hostile,
        markers=[Marker(51.4, -2.0, "#0072b2", hostile, role=hostile)],
    )
    line = next(ln for ln in html.splitlines() if "const DATA = " in ln)
    assert "<" not in line.split("const DATA = ", 1)[1]
    assert data["description"] == hostile and "&lt;script&gt;" in html
    assert "textContent = DATA.description" in html
    # Every label written into the page's HTML is escaped where it is written.
    for written in (
        '<span class="pl">\' + esc(m.label)',  # pin label
        "<b>' + esc(m.label || '')",  # pin card
        "<span>' + esc(what)",
        '<p class="sub">\' + esc(r.heading)',  # legend
        '<span class="lb">\' + esc(r.label)',
        "Hide or show ' + esc(r.name || r.label)",
        '<span class="tl">\' + esc(L.label)',  # hover card
        '<div class="note">\' + esc(p.note)',
    ):
        assert written in html, written
    assert html.count("+ esc(f.properties.label) + focusButton") == 2


def test_the_legend_lists_one_row_per_pin_role_and_none_for_a_layers_own_pin():
    _, data = _page(
        [MapLayer(label="Bristol", color="#08519c", cells={CELL: 0})],
        markers=[
            Marker(51.53, -0.11, "#08519c", "Bristol", layer=0, icon="origin"),
            Marker(51.5, -0.1, "#01665a", "Jigsaw", role="Point of interest", icon="poi"),
            Marker(51.6, -0.2, "#01665a", "Lark", role="Point of interest", icon="poi"),
        ],
        lines=[MapLine([(51.5, -0.1), (51.4, 0.0)], "#e6550d", "route")],
    )
    assert [(r["kind"], r["label"], r.get("count")) for r in data["legend"]] == [
        ("area", "Bristol", None),
        ("line", "route", 1),
        ("pin", "Point of interest", 2),
    ]
    assert [m["row"] for m in data["markers"]] == [0, 2, 2]
    # Focus zooms to what the row stands for.
    assert data["legend"][1]["bounds"] == [-0.1, 51.4, 0.0, 51.5]
    assert data["legend"][2]["bounds"] == [-0.2, 51.5, -0.1, 51.6]


def test_overlapping_areas_draw_see_through_with_their_own_edges_and_tiles_stay_solid():
    ring = list(h3.grid_disk(CELL, 2))
    shifted = list(h3.grid_disk(h3.grid_ring(CELL, 2)[0], 2))
    _, data = _page(
        [
            MapLayer(label=n, color="#08519c", cells=dict.fromkeys(cells, 0), edge=e)
            for n, cells, e in (("Bath", ring, 0), ("Bristol", shifted, 1), ("Frome", ring, 3))
        ]
    )
    assert data["overlap"] is True
    edges = data["outlines"]["features"]
    assert [f["properties"]["dash"] for f in edges] == [0, 1, 0]
    assert len(edges[0]["geometry"]["coordinates"]) == 1
    assert [r["edge"] for r in data["legend"]] == ["solid", "dashed", "solid"]
    _, tiled = _page(
        [
            MapLayer(label="N", color="#08519c", cells={A: 0}),
            MapLayer(label="S", color="#3182bd", cells={B: 0}),
        ]
    )
    assert tiled["overlap"] is False and tiled["outlines"]["features"] == []


def test_cells_carry_what_the_hover_card_shows_and_nothing_else():
    _, data = _page(
        [
            MapLayer(
                label="Bath",
                color="#0072b2",
                cells={A: 600, B: None},
                unit="seconds",
                population={A: 412},
                notes={B: "no road within 1 km"},
            )
        ]
    )
    assert data["layers"] == [{"color": "#0072b2", "label": "Bath", "unit": "seconds"}]
    assert data["cells"] == [[A, 0, 600, 412], [B, 0, None, None, "no road within 1 km"]]


def test_ramped_layers_share_one_scale_and_key_their_missing_cells():
    ramp = ["#c6dbef", "#08519c"]
    _, data = _page(
        [
            MapLayer(label="Bath", color="#08519c", cells={A: 0.1, B: 0.3}, unit="share", ramp=ramp),
            MapLayer(
                label="Frome", color="#08519c", cells={B: 0.3, C: 0.7, CELL: None}, unit="share", ramp=ramp
            ),
        ]
    )
    assert [x["shade"] for x in data["layers"]] == [[0.1, 0.7]] * 2
    assert [x["alpha"] for x in data["layers"]] == [1, 1]
    assert [x.get("missing") for x in data["legend"]] == [None, flatten(NO_DATA, 0.72)]


def test_travel_time_shades_only_where_no_areas_overlap():
    near_far = MapLayer(label="A", color="#0072b2", cells={A: 120, B: 900}, unit="seconds", shade=True)
    _, alone = _page([near_far])
    assert alone["layers"][0]["shade"] == [120, 900] and alone["layers"][0]["ramp"] == TIME_RAMP
    over = MapLayer(label="B", color="#e69f00", cells={A: 300}, unit="seconds", shade=True)
    _, stacked = _page([near_far, over])
    assert not any("shade" in x for x in stacked["layers"] + stacked["legend"])


def test_a_total_counts_shared_cells_once_and_adds_people_only_like_for_like():
    def total(*layers: MapLayer) -> Any:
        return _page(list(layers))[1]["total"]

    def area(cells: list[str], people: int | None = None, basis: str = "census", **kw: Any) -> MapLayer:
        return MapLayer(
            label="".join(cells),
            color="#0072b2",
            cells=dict.fromkeys(cells, 60),
            people=people,
            people_basis=basis,
            **kw,
        )

    assert total(area([A], 500), area([C], 300)) == {"cells": 2, "people": 800}
    assert total(area([A, B], 500), area([B, C], 300)) == {"cells": 3}
    assert total(area([A], 500), area([C], 300, basis="modelled")) == {"cells": 2}
    # The gap and a boundary are the ground under the areas.
    assert total(
        area([A], 500), area([C], 300), area([B], 900, opacity=0.35), area([B], 900, boundary=True)
    ) == {"cells": 2, "people": 800}
    assert total(area([A], 500), area([C])) is None
    assert total(area([A], 500), area([h3.cell_to_parent(C, 8)], 300)) is None


def test_an_unknown_pin_icon_is_refused():
    assert {"origin", "store", "proposed", "competitor", "poi", "person", "rail", "bus"} <= set(ICONS)
    with pytest.raises(ValueError, match="icon"):
        map_data([], title="X", tiles_key=None, markers=[Marker(0, 0, "#000000", "?", icon="unicorn")])
