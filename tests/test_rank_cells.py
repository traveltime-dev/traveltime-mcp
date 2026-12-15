"""`rank_cells`: an area's cells ranked by weighted walks, and the places they fall in."""

from __future__ import annotations

import h3
import pytest
from fakes import CENTRE, RING

from traveltime_mcp.clients.data_api import DataApiError
from traveltime_mcp.results.records import Cells


async def test_cells_are_ranked_stored_and_named(tool, app, put_area):
    area_id = put_area({CENTRE: 60, **dict.fromkeys(RING, 900)})
    called = await tool("rank_cells", area_id=area_id, weights={"cafe": 1, "pub": 0})
    summary = called.out["summary"]
    assert summary["weights"] == {"cafe": 1.0}
    assert (summary["scored_cells"], summary["total_cells"], summary["stored_cells"]) == (7, 7, 7)
    best, *rest = called.out["data"]["cells"]
    # The first cell is a 100 s walk (8/9 of the way from 15 minutes to the door), the rest 500 s.
    assert (best["h3"], best["score"], best["minutes"], best["walk_minutes"]) == (
        CENTRE,
        0.8889,
        1,
        {"cafe": 1.7},
    )
    assert {r["score"] for r in rest} == {0.4444}
    # One cell has the top score, so nothing is reported as tied.
    assert "tied_cells" not in summary and "share a score" not in called.text
    assert called.out["data"]["places"][0] == {
        "place": "Leeds, United Kingdom",
        "h3": CENTRE,
        "score": 0.8889,
        "cells": 7,
        "walk_minutes": {"cafe": 1.7},
    }
    stored = app.store.require(called.out["ids"]["cells_id"], Cells)
    assert stored.value_label == "score" and stored.groups[0].cells[CENTRE] == pytest.approx(8 / 9)
    assert "all 7 cells in the area ranked" in called.text and "1. `" in called.text


async def test_weights_with_none_above_zero_are_refused(tool, put_area):
    called = await tool("rank_cells", refused=True, area_id=put_area({CENTRE: 60}), weights={"pub": -1})
    assert "at least one weight greater than 0" in called.error


async def test_a_country_without_custom_scores_is_refused(tool, put_area, data_api):
    async def nothing(cells, checks):
        return []

    data_api.custom_score_cells = nothing
    called = await tool("rank_cells", refused=True, area_id=put_area({CENTRE: 60}), weights={"cafe": 1})
    assert "Ranking isn't available in GB yet" in called.error


async def test_a_country_the_catalog_lists_without_walks_is_refused_before_scoring(tool, put_area, data_api):
    def country(code, name, walks):
        return {"code": code, "name": name, "layers": {"proximity": {"available": walks}}}

    async def catalog():
        return {"countries": [country("GB", "United Kingdom", False), country("FR", "France", True)]}

    async def unmet(cells, checks):
        raise AssertionError("scored a country without walks")

    data_api.catalog, data_api.custom_score_cells = catalog, unmet
    called = await tool("rank_cells", refused=True, area_id=put_area({CENTRE: 60}), weights={"cafe": 1})
    assert "Ranking isn't available in United Kingdom yet; it is in France." in called.error


async def test_a_weight_it_cannot_rank_lists_those_it_can(tool, put_area, data_api):
    async def failing(cells, checks):
        raise DataApiError("The Data API could not serve this request: unknown field")

    data_api.custom_score_cells = failing
    called = await tool("rank_cells", refused=True, area_id=put_area({CENTRE: 60}), weights={"spa": 1})
    assert "Can't rank on spa; weights take one of bus_stop, cafe." in called.error

    async def no_walks(*, country):
        return []

    data_api.custom_score_fields = no_walks
    called = await tool("rank_cells", refused=True, area_id=put_area({CENTRE: 60}), weights={"spa": 1})
    assert "unknown field" in called.error


async def test_a_coarse_area_ranks_its_children_with_their_parents_minutes(tool, put_area, data_api):
    parent = h3.cell_to_parent(CENTRE, 8)
    children = sorted(h3.cell_to_children(parent, 9))

    async def scores(cells, checks):
        return [{"cell": c, "checks": {k: {"met": True, "value": 100} for k in checks}} for c in children]

    data_api.custom_score_cells = scores
    called = await tool("rank_cells", area_id=put_area({parent: 600}), weights={"cafe": 1})
    assert {r["minutes"] for r in called.out["data"]["cells"]} == {10}
    untimed = await tool("rank_cells", area_id=put_area({parent: None}), weights={"cafe": 1})
    assert all("minutes" not in r for r in untimed.out["data"]["cells"])


@pytest.mark.parametrize("limit", [0, -3])
async def test_a_limit_below_one_shows_one_row_not_the_tail(tool, put_area, limit):
    called = await tool(
        "rank_cells", area_id=put_area({CENTRE: 60, RING[0]: 60}), weights={"cafe": 1}, limit=limit
    )
    assert [r["rank"] for r in called.out["data"]["cells"]] == [1]


async def test_cells_scoring_nothing_are_not_stored_or_placed(tool, app, put_area, data_api):
    async def far(cells, checks):
        return [{"cell": c, "checks": {k: {"met": False, "value": None} for k in checks}} for c in cells]

    data_api.custom_score_cells = far
    called = await tool("rank_cells", area_id=put_area({CENTRE: 60}), weights={"cafe": 1})
    assert called.out["summary"]["stored_cells"] == 0 and "places" not in called.out["data"]
    assert app.store.require(called.out["ids"]["cells_id"], Cells).groups[0].cells == {}
    assert called.out["basis"]["notes"] == [
        "No cell scores above 0: no wanted category is within a 15-minute walk "
        "(or avoided ones cancel it), or there are no walk times for these cells."
    ]


async def test_an_avoided_category_as_near_as_the_wanted_one_everywhere_says_so(tool, put_area):
    # The fake puts the pub as near as the café in every cell.
    called = await tool("rank_cells", area_id=put_area({CENTRE: 60}), weights={"cafe": 1, "pub": -1})
    assert called.out["summary"]["scored_cells"] == 0 and called.out["data"]["cells"] == []
    assert called.out["basis"]["notes"] == [
        "No cell scores above 0: no wanted category is within a 15-minute walk "
        "(or avoided ones cancel it), or there are no walk times for these cells."
    ]


async def test_cells_sharing_the_top_score_are_counted_and_their_order_explained(tool, put_area, data_api):
    # Scores of 0.9125 from different walks, which differ as unrounded floats
    # (0.9125000000000001 vs 0.9124999999999999), still tie.
    async def alike(cells, checks):
        return [
            {"cell": c, "checks": {k: {"met": True, "value": walk[k]} for k in checks}}
            for i, c in enumerate(cells)
            for walk in [{"cafe": 0, "pub": 90} if i % 2 else {"cafe": 252, "pub": 54}]
        ]

    # Untimed, so nothing orders them.
    data_api.custom_score_cells = alike
    area_id, weights = put_area(dict.fromkeys(h3.grid_disk(CENTRE, 3))), {"cafe": 0.1, "pub": 0.7}
    called = await tool("rank_cells", area_id=area_id, weights=weights)
    assert called.out["summary"]["tied_cells"] == 37 and len(called.out["data"]["cells"]) == 20
    assert (
        "The top 37 cells share a score of 0.9125 and are listed by travel time, in no particular "
        "order where that is equal or missing; 17 of them aren't shown" in called.text
    )
    every = await tool("rank_cells", area_id=area_id, weights=weights, limit=40)
    assert "share a score" in every.text and "aren't shown" not in every.text

    async def same(cells, checks):
        return [{"cell": c, "checks": {k: {"met": True, "value": 180} for k in checks}} for c in cells]

    # Equal walks: the travel time orders these two, so the order is fixed.
    data_api.custom_score_cells = same
    ordered = await tool("rank_cells", area_id=put_area({CENTRE: 60, RING[0]: 600}), weights={"cafe": 1})
    assert ordered.out["summary"]["tied_cells"] == 2
    assert [r["h3"] for r in ordered.out["data"]["cells"]] == [CENTRE, RING[0]]
    assert "The top 2 cells share a score of 0.8000 and are listed by travel time (" in ordered.text


async def test_seconds_apart_rank_apart_on_score_alone(tool, put_area, data_api):
    sent = []

    async def walks(cells, checks):
        sent.append(checks)
        return [
            {"cell": c, "checks": {k: {"met": True, "value": walk} for k in checks}}
            for c, walk in zip(cells, [186, 180], strict=True)
        ]

    data_api.custom_score_cells = walks
    # The 186 s cell is the nearer drive, so only its score can put the other first.
    called = await tool("rank_cells", area_id=put_area({CENTRE: 60, RING[0]: 600}), weights={"cafe": 1})
    assert sent == [{"cafe": {"field": "proximity.walk_s.cafe", "max": 900}}]
    rows = [(r["h3"], r["score"], r["walk_minutes"]) for r in called.out["data"]["cells"]]
    assert rows == [(RING[0], 0.8, {"cafe": 3.0}), (CENTRE, 0.7933, {"cafe": 3.1})]
    assert "cafe 3 min" in called.text and "cafe 3.1 min" in called.text
