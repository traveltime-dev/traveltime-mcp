"""`coverage_overlap`: which networks reach each cell, the gap nobody does, and
site counts, over the shared fakes. Briggate and Headrow sit in neighbouring
cells, each reaching the ring round its own in 15 minutes."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import h3
from fakes import CENTRE, LEEDS, RING, groups

from traveltime_mcp.clients.data_api import Census, DataApiError
from traveltime_mcp.core.points import Point
from traveltime_mcp.results.records import Area, Cells

HEADROW = h3.cell_to_latlng(RING[0])
A = {"lat": LEEDS[0], "lng": LEEDS[1], "name": "Briggate"}
B = {"lat": HEADROW[0], "lng": HEADROW[1], "name": "Headrow"}
# A division-sized study area: Briggate's cell, its ring and the ring past it,
# with no travel times of its own.
STUDY = [*h3.grid_disk(CENTRE, 2)]


async def test_a_study_area_is_sorted_by_who_reaches_it(tool, app, put_area):
    area_id = put_area(STUDY)
    called = await tool("coverage_overlap", networks={"ours": [A], "theirs": [B]}, area_id=area_id)
    combos = {
        c["reached_by"]: (c["cells"], c["demand"], c["share_pct"]) for c in called.out["data"]["combinations"]
    }
    assert combos == {
        "ours only": (3, 300, 15.8),
        "theirs only": (3, 300, 15.8),
        "ours + theirs": (4, 400, 21.1),
        "nobody (gap)": (9, 900, 47.4),
    }
    assert called.out["data"]["networks"][0] == {
        "network": "ours",
        "stores": 1,
        "cells": 7,
        "demand": 700,
        "demand_pct": 36.8,
        "shared_pct": 57.1,
        "shared_with": "theirs",
    }
    summary = called.out["summary"]
    assert (summary["gap_cells"], summary["gap_demand"], summary["gap_pct"], summary["gap_edge_cells"]) == (
        9,
        900,
        47.4,
        9,
    )
    assert called.out["data"]["gap_places"] == [
        {
            "place": "Leeds, United Kingdom",
            "h3": called.out["data"]["gap_places"][0]["h3"],
            "cells": 9,
            "people": 900,
        },
    ]

    found = groups(app, called)
    gap = found["Nobody (gap)"]
    # Flagged so a map draws it apart, and carrying no time the study area never had.
    assert gap.gap and set(gap.cells.values()) == {None}
    assert not any(g.gap for name, g in found.items() if name != "Nobody (gap)")
    assert found["ours + theirs"].metrics == {"networks": ["ours", "theirs"], "population": 400}
    cells = app.store.require(called.out["ids"]["cells_id"], Cells)
    assert cells.networks == {
        "ours": (Point(*LEEDS, name="Briggate"),),
        "theirs": (Point(*HEADROW, name="Headrow"),),
    }

    stored_gap = app.store.require(called.out["ids"]["gap_area_id"], Area)
    assert stored_gap.gap and set(stored_gap.cells) == set(gap.cells)
    assert stored_gap.cell_population == dict.fromkeys(gap.cells, 100)
    assert (stored_gap.cell_population_measure, stored_gap.cell_population_basis) == (
        "residents",
        "census residents",
    )
    assert called.out["ids"]["area_id"] == area_id

    assert called.text.splitlines()[0] == (
        f"Coverage overlap — 2 networks, 20 min driving, stored `{area_id}` (GB): study area 19 cells, "
        "1,900 demand (census residents)."
    )


async def test_without_a_study_area_it_is_new_market_against_contested(tool):
    called = await tool("coverage_overlap", networks={"existing": [A], "proposed": [B]})
    combos = {c["reached_by"]: c["cells"] for c in called.out["data"]["combinations"]}
    assert combos == {"existing only": 3, "proposed only": 3, "existing + proposed": 4}
    assert (called.out["summary"]["cells"], called.out["summary"]["demand"]) == (10, 1000)
    assert "gap_cells" not in called.out["summary"]


async def test_a_drive_kept_off_toll_roads_reaches_the_search(tool, tt):
    await tool("coverage_overlap", networks={"existing": [A], "proposed": [B]}, avoid_roads=["toll"])
    assert tt.searches[-1]["search"].journey.avoid_roads == ("toll",)


async def test_cells_too_many_to_return_inline_are_written_to_a_csv(tool, monkeypatch):
    monkeypatch.setattr("traveltime_mcp.tools.output.INLINE_CHARS", 100)
    called = await tool("coverage_overlap", networks={"existing": [A], "proposed": [B]})
    ids = called.out["ids"]
    assert Path(ids["file"]).read_text(encoding="utf-8").splitlines()[0] == (
        "group_id,group,h3,seconds,networks,population"
    )
    assert any(
        f"`export` on `{ids['cells_id']}` shows the same rows" in n for n in called.out["basis"]["notes"]
    )


async def test_past_two_networks_the_overlap_is_with_another_network(tool):
    york = {"lat": 53.9580, "lng": -1.0931, "name": "York"}
    called = await tool("coverage_overlap", networks={"a": [A], "b": [B], "c": [york]})
    assert {n.get("shared_with") for n in called.out["data"]["networks"]} == {"another network"}
    assert {c["reached_by"]: c["cells"] for c in called.out["data"]["combinations"]}["c only"] == 7


async def test_networks_that_cannot_be_read_as_a_table_are_refused(tool, put_area):
    for args, refusal in [
        ({"networks": {n: [A] for n in "abcde"}}, "networks: 5 given; at most 4"),
        ({"networks": {"a": [A], "b": [B]}, "count_sites": True}, "count_sites: give one network"),
        ({"networks": {" ": [A]}}, "every network needs a name"),
        ({"networks": {"a": []}}, "networks.a needs at least 1 store"),
        ({"networks": {"a": [A]}, "area_id": put_area(STUDY), "study_origin": A}, "not both"),
    ]:
        assert refusal in (await tool("coverage_overlap", refused=True, **args)).error


async def test_count_sites_bands_cells_by_how_many_sites_reach_them(tool, app, put_area):
    called = await tool(
        "coverage_overlap", networks={"clinics": [A, B]}, area_id=put_area(STUDY), count_sites=True
    )
    rows = {c["reached_by"]: c["cells"] for c in called.out["data"]["combinations"]}
    assert rows == {"2 sites": 4, "1 site": 6, "nobody (gap)": 9}
    cells = app.store.require(called.out["ids"]["cells_id"], Cells)
    assert cells.value_label == "sites"
    assert [(g.id, g.band, set(g.cells.values())) for g in cells.groups] == [
        ("2", 0, {2.0}),
        ("1", 1, {1.0}),
        ("gap", None, {0.0}),
    ]


async def test_a_study_area_built_from_a_point_is_searched_and_stored(tool, app, tt):
    called = await tool(
        "coverage_overlap",
        networks={"theirs": [B]},
        study_origin={**A, "name": "Head office"},
        study_minutes=30,
    )
    assert called.out["basis"]["hits"] == 2 and called.out["summary"]["study_area_searched"]
    assert [s["travel_time_s"] for s in tt.searches] == [1800, 1200]
    built = app.store.require(called.out["ids"]["area_id"], Area)
    assert (built.origins[0].name, built.band.upper_minutes, built.mode, len(built.cells)) == (
        "Head office",
        30,
        "driving",
        19,
    )
    assert called.out["summary"]["study"] == f"study area {called.out['ids']['area_id']} (30 min driving)"


async def test_a_refusal_after_building_the_study_area_names_it(tool, app, tt):
    app.config = dataclasses.replace(app.config, traveltime_hpm=1)
    stores = [{"lat": LEEDS[0] + i * 1e-4, "lng": LEEDS[1]} for i in range(15)]
    called = await tool("coverage_overlap", refused=True, networks={"ours": stores}, study_origin=A)
    assert "15 stores need 15 searches and 1 for the study area" in called.error
    assert "That is about 16 minutes of searching" in called.error
    (built,) = [s for s in app.store.list_session() if s.record.kind == "area"]
    assert f"stored as `{built.id}` (1 search used building it); pass `area_id`" in called.error
    assert len(tt.searches) == 1
    await tool("coverage_overlap", networks={"ours": stores}, area_id=built.id)


async def test_stores_too_far_to_reach_the_study_area_are_not_searched(tool, put_area, tt):
    glasgow = {"lat": 55.86, "lng": -4.25, "name": "Glasgow"}
    called = await tool("coverage_overlap", networks={"theirs": [A, glasgow]}, area_id=put_area(STUDY))
    assert [s["origins"] for s in tt.searches] == [[LEEDS]]
    summary = called.out["summary"]
    assert (summary["stores_out_of_reach"], summary["catchments_built"], summary["stores"]) == (1, 1, 2)
    assert any(n.startswith("1 store left unsearched: too far") for n in called.out["basis"]["notes"])


async def test_an_age_band_names_its_groups_and_stores_no_gap_population(tool, app, put_area, data_api):
    async def banded(cells, *, country):
        shares = {"age_0_15_share": 0.2, "age_16_34_share": 0.25, "age_65_plus_share": 0.15}
        return {h: Census(population=120, residents=100, **shares) for h in cells}

    data_api.population_cells = banded
    called = await tool("coverage_overlap", networks={"ours": [A]}, area_id=put_area(STUDY), ages="16-34")
    found = groups(app, called)
    assert found["ours"].metrics["people_aged_16-34"] == 175
    gap = app.store.require(called.out["ids"]["gap_area_id"], Area)
    assert gap.cell_population is None and gap.cell_population_basis is None


async def test_who_reaches_where_stands_without_demand(tool, data_api):
    async def down(cells, *, country):
        raise DataApiError("The Data API isn't available for this request just now.")

    data_api.population_cells = down
    called = await tool("coverage_overlap", networks={"ours": [A], "theirs": [B]})
    assert [m["what"] for m in called.out["missing"]] == ["demand"]
    combo = called.out["data"]["combinations"][-1]
    assert combo == {"reached_by": "ours + theirs", "networks": ["ours", "theirs"], "gap": False, "cells": 4}


async def test_four_networks_keep_every_combination_past_the_text_budget(tool, put_area):
    """Four networks' combinations and the gap: more rows than the text holds."""
    stores = {
        name: [{"lat": lat, "lng": lng}]
        for name, (lat, lng) in zip("abcd", map(h3.cell_to_latlng, RING[:4]), strict=True)
    }
    called = await tool("coverage_overlap", networks=stores, area_id=put_area(STUDY))
    assert len(called.out["data"]["combinations"]) == 11


async def test_the_description_names_the_questions_it_answers(server):
    (listed,) = [t for t in await server.list_tools() if t.name == "coverage_overlap"]
    for term in ("gap", "whitespace", "cannibalisation", "contested", "new market", "market_share"):
        assert term in listed.description
