"""`market_share`: territories and demand by nearest store or Huff gravity,
before and after proposed stores, over the shared fakes. Briggate and Headrow
sit in neighbouring cells: each reaches its own cell in a minute and the ring
round it in 15, so four of their seven cells overlap."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime
from pathlib import Path

import h3
import pytest
from fakes import CENTRE, LEEDS, RING, groups, reach

from traveltime_mcp.clients.data_api import Census, DataApiError
from traveltime_mcp.clients.traveltime import RejectedOrigin, Search
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.timing import Timing
from traveltime_mcp.engine import retail
from traveltime_mcp.results.records import Area, Band

HEADROW = h3.cell_to_latlng(RING[0])
A = {"lat": LEEDS[0], "lng": LEEDS[1], "name": "Briggate"}
B = {"lat": HEADROW[0], "lng": HEADROW[1], "name": "Headrow"}
GLASGOW = {"lat": 55.86, "lng": -4.25, "name": "Glasgow"}


def spread(n: int) -> list[dict[str, object]]:
    """`n` stores on points of their own, each one search."""
    return [{"lat": LEEDS[0] + i * 1e-4, "lng": LEEDS[1], "name": f"W{i}"} for i in range(n)]


def catchment(app, *, point=LEEDS, resolution=9, **fields) -> str:
    """A stored 20 min driving catchment of one store, as `isochrone` keeps it."""
    area = Area(
        cells={h: s for h, s in reach(*point, resolution).items() if s <= 1200},
        mode="driving",
        band=Band(lower_minutes=0, upper_minutes=20, search_minutes=20),
        origins=(Point(*point, name="Briggate"),),
        country="GB",
    )
    return app.store.put(area.model_copy(update=fields), "20 min driving catchment")


async def test_nearest_before_after_names_what_each_store_loses(tool, app):
    """Briggate alone wins its seven cells; Headrow takes its own cell and three
    new ones, and Briggate keeps the two it reaches as fast."""
    called = await tool("market_share", stores=[A], proposed=[B], method="nearest")
    assert called.out["summary"]["cannibalisation"] == {
        "existing_before": 700,
        "existing_after": 600,
        "lost": 100,
        "lost_pct": 14.3,
        "proposed_won": 400,
        "taken_from_existing": 100,
        "new_demand": 300,
    }
    assert called.out["data"] == [
        {
            "store": "Briggate",
            "role": "existing",
            "cells_won": 6,
            "demand": 600,
            "demand_before": 700,
            "change": -100,
            "share_pct": 60.0,
        },
        {
            "store": "Headrow",
            "role": "proposed",
            "cells_won": 4,
            "demand": 400,
            "demand_before": 0,
            "change": 400,
            "share_pct": 40.0,
        },
    ]
    found = groups(app, called)
    assert found["Briggate"].cells[CENTRE] == 60 and found["Headrow"].cells == {
        h: s for h, s in reach(*HEADROW, 9).items() if s <= 900 and h not in found["Briggate"].cells
    }
    assert found["Headrow"].site == Point(*HEADROW, name="Headrow")
    assert found["Briggate"].metrics == {
        "population": 600,
        "share_pct": 60.0,
        "role": "existing",
        "population_before": 700,
    }
    assert called.text.splitlines()[0] == (
        "Market share — nearest store, driving, 20 min (GB): 1 store + 1 proposed, 1,000 in reach "
        "(census residents)."
    )
    assert called.out["basis"]["hits"] == 2


async def test_huff_splits_by_attractiveness_and_keeps_each_cell_once(tool, app):
    called = await tool("market_share", stores=[{**A, "attractiveness": 40}, {**B, "attractiveness": 10}])
    rows = {r["store"]: r for r in called.out["data"]}
    assert (rows["Briggate"]["demand"], rows["Headrow"]["demand"]) == (562, 438)
    assert rows["Briggate"]["attractiveness_source"] == "supplied"
    summary = called.out["summary"]
    assert (summary["contested_demand"], summary["contested_pct"]) == (400, 40.0)
    claimed = [h for g in groups(app, called).values() for h in g.cells]
    assert len(claimed) == len(set(claimed)) == 10


async def test_huff_reads_pull_from_poi_density_and_says_where_it_came_from(tool, data_api):
    called = await tool("market_share", stores=[{**A, "size": 2}, {**B, "size": 50}])
    # Two POIs a cell over a store's seven-cell neighbourhood.
    assert [(r["attractiveness"], r["attractiveness_source"]) for r in called.out["data"]] == [
        (14.0, "density"),
        (50.0, "floored"),
    ]
    assert any(
        "Briggate is modelled on POI density 14, not the supplied size 2" in n
        for n in called.out["basis"]["notes"]
    )

    async def down(cells, **kwargs):
        raise DataApiError("POIs unavailable")

    data_api.place_counts = down
    called = await tool("market_share", stores=[A, B])
    assert {r["attractiveness_source"] for r in called.out["data"]} == {"density-unavailable"}


async def test_barely_overlapping_catchments_say_the_weights_barely_matter(tool):
    called = await tool("market_share", stores=[A, {"lat": 53.9580, "lng": -1.0931, "name": "York"}])
    assert called.out["summary"]["contested_pct"] == 0.0
    assert any("barely overlap" in n for n in called.out["basis"]["notes"])


@pytest.mark.parametrize("weight", [-5, 0])
async def test_a_weight_the_model_cannot_use_is_refused_only_under_huff(tool, weight):
    stores = [{**A, "attractiveness": weight}, B]
    called = await tool("market_share", refused=True, stores=stores)
    assert "stores: Briggate has attractiveness" in called.error
    assert "finite number greater than 0" in called.error
    called = await tool("market_share", stores=stores, method="nearest")
    assert any('ignored: only `method="huff"` weights stores' in n for n in called.out["basis"]["notes"])


async def test_too_few_stores_is_refused(tool):
    assert "at least 2" in (await tool("market_share", refused=True, stores=[A])).error
    assert "at least 2" in (await tool("market_share", refused=True, stores=[A], proposed=[])).error


async def test_stores_are_labelled_once(tool, app):
    row = {"lat": LEEDS[0], "lng": LEEDS[1], "id": "row_2"}
    called = await tool(
        "market_share", stores=[row, row, {"lat": LEEDS[0], "lng": LEEDS[1]}], method="nearest"
    )
    assert [r["store"] for r in called.out["data"]] == ["row_2", "row_2 (2)", "S3"]


async def test_a_stored_catchment_stands_in_for_its_store(tool, app, tt):
    area_id = catchment(app)
    called = await tool("market_share", stores=[{"area_id": area_id, "size": 3}, B])
    assert [s["origins"] for s in tt.searches] == [[HEADROW]]
    assert called.out["summary"]["catchments_built"] == 1
    assert called.out["basis"]["hits"] == 1
    assert "any reused catchment keeps the settings it was built with" in called.out["basis"]["notes"]
    found = groups(app, called)
    assert (found["S2"].site.lat, found["S2"].site.size, found["S2"].cells[CENTRE]) == (LEEDS[0], 3, 60)


@pytest.mark.parametrize(
    ("fields", "refusal"),
    [
        ({"band": Band(lower_minutes=10, upper_minutes=20)}, "is the 10–20 min ring"),
        ({"mode": "walking"}, "is a walking catchment, but this run is driving"),
        ({"band": Band(lower_minutes=0, upper_minutes=30)}, "reaches 30 min, but this run is 20"),
        ({"metres": 5000}, "is an isodistance"),
        ({"origins": ()}, "has no single origin point"),
        (
            {"band": Band(lower_minutes=0, upper_minutes=20, search_minutes=40)},
            "cut from a 40 min search, so it may hold fewer cells than a 20 min search alone; rerun "
            "`isochrone` with `bands_minutes=[20]`",
        ),
        (
            {"timing": Timing(Search(departure_time=datetime(2026, 9, 14, 8, tzinfo=UTC)))},
            "was searched departing 2026-09-14T08:00:00+00:00; this run searches on Core's typical "
            "weekday morning",
        ),
    ],
)
async def test_a_stored_catchment_that_is_not_this_runs_store_is_refused(tool, app, fields, refusal):
    area_id = catchment(app, **fields)
    called = await tool("market_share", refused=True, stores=[{"area_id": area_id}, B])
    assert f"`{area_id}` " in called.error and refusal in called.error


async def test_stored_areas_on_two_grids_are_refused_with_the_rebuild(tool, app):
    fine, coarse = catchment(app), catchment(app, resolution=8)
    called = await tool(
        "market_share",
        refused=True,
        stores=[{"area_id": fine, "name": "a"}, {"area_id": coarse, "name": "b"}],
    )
    assert called.error.endswith(
        f"stores: b is `{coarse}`, at H3 resolution 8, but stores: a is `{fine}`, at 9: one run "
        "joins on one grid. Re-run `isochrone` for it with `resolution=9`, or pass a lat/lng point "
        "instead."
    )


async def test_a_coarse_stored_catchment_or_a_long_budget_sets_the_runs_grid(tool, app, tt):
    await tool("market_share", stores=[{"area_id": catchment(app, resolution=8)}, B])
    await tool("market_share", stores=[A, B], max_minutes=60)
    assert [s["resolution"] for s in tt.searches] == [8, 8]


async def test_a_study_area_clips_the_territories_and_skips_stores_too_far(tool, app, tt):
    study = app.store.put(Area(cells={CENTRE: None, RING[0]: None}, country="GB"), "Leeds centre")
    called = await tool("market_share", stores=[A, GLASGOW], proposed=[B], method="nearest", area_id=study)
    assert called.out["summary"]["demand_in_reach"] == 200
    assert [s["origins"] for s in tt.searches] == [[LEEDS, HEADROW]]
    assert {n: set(g.cells) for n, g in groups(app, called).items()} == {
        "Briggate": {CENTRE},
        "Glasgow": set(),
        "Headrow": {RING[0]},
    }
    assert any(n.startswith("Glasgow not searched: too far to reach") for n in called.out["basis"]["notes"])


async def test_a_proposed_store_reaching_none_of_the_study_area_says_so(tool, app, tt):
    """Four cells out, the proposed store is near enough to be searched, but
    its own cell and ring miss the study area."""
    study = app.store.put(Area(cells={CENTRE: None, RING[0]: None}, country="GB"), "Leeds centre")
    out = h3.cell_to_latlng(next(iter(h3.grid_ring(CENTRE, 4))))
    away = {"lat": out[0], "lng": out[1], "name": "Away"}
    called = await tool("market_share", stores=[A], proposed=[away], method="nearest", area_id=study)
    assert len(tt.searches[0]["origins"]) == 2
    assert called.out["summary"]["cannibalisation"]["proposed_won"] == 0
    assert any(
        n.startswith("Away: the 20 min driving catchment reaches none of `")
        for n in called.out["basis"]["notes"]
    )


async def test_a_store_outbid_on_every_cell_it_reaches_says_so(tool):
    twin = {**A, "name": "Twin"}
    called = await tool("market_share", stores=[A, B], proposed=[twin], method="nearest")
    notes = called.out["basis"]["notes"]
    assert (
        "Twin (7 cells): reaches them but wins none, as another store reaches each as fast or "
        "faster (a tie goes to the store listed first, existing before proposed)" in notes
    )
    assert not any(n.startswith(("Briggate", "Headrow")) for n in notes)


async def test_under_huff_a_store_winning_no_cell_gets_no_outbid_note(tool, app):
    """Huff gives each cell to the likeliest store, not the fastest, and a store
    winning none still takes a share of demand, so the note stays out."""
    twin = {**A, "name": "Twin"}
    called = await tool("market_share", stores=[A, B], proposed=[twin], method="huff")
    assert groups(app, called)["Twin"].cells == {}
    assert not any(n.startswith("Twin") for n in called.out["basis"]["notes"])


async def test_a_study_area_the_run_cannot_search_on_is_refused(tool, app):
    empty = app.store.put(Area(cells={}), "nothing")
    called = await tool("market_share", refused=True, stores=[A, B], area_id=empty)
    assert "holds no cells" in called.error
    fine = app.store.put(Area(cells={h3.cell_to_children(CENTRE, 11)[0]: None}), "a street")
    called = await tool("market_share", refused=True, stores=[A, B], area_id=fine, max_minutes=60)
    assert "on H3 resolution 11, where the Core endpoint searches at most 45 min" in called.error


def census_cells(**by_cell: Census):
    """`population_cells` answering 100 census residents beside a modelled 120,
    unless `by_cell` (keyed by ring index, or `centre`) says otherwise."""
    picked = {CENTRE if k == "centre" else RING[int(k[1:])]: c for k, c in by_cell.items()}

    async def cells(cells, *, country):
        default = Census(population=120, residents=100, census_source="ONS 2021")
        return {h: picked.get(h, default) for h in cells if picked.get(h, default) is not None}

    return cells


@pytest.mark.parametrize(
    ("by_cell", "demand", "basis", "note"),
    [
        ({}, 1000, "census residents (ONS 2021)", None),
        # A lived-in cell the census misses counts zero, never a modelled figure.
        (
            {"r1": Census(population=120)},
            900,
            "census residents (ONS 2021)",
            "no census residents in 1 lived-in cell, counted as zero demand (120 people of all ages "
            "on the modelled estimate)",
        ),
        # A park: no census area and a modelled zero is nobody, not a gap.
        ({"r1": Census(population=0)}, 900, "census residents (ONS 2021)", None),
        (
            {"r1": None},
            900,
            "census residents (ONS 2021)",
            "no population data for 1 of the cells; they count as zero demand",
        ),
    ],
)
async def test_demand_is_the_census_per_cell_on_one_measure(tool, data_api, by_cell, demand, basis, note):
    data_api.population_cells = census_cells(**by_cell)
    called = await tool("market_share", stores=[A, B], method="nearest")
    summary, notes = called.out["summary"], called.out["basis"]["notes"]
    assert (summary["demand_in_reach"], summary["demand_basis"]) == (demand, basis)
    assert (note in notes) if note else not any("zero demand" in n for n in notes)


async def test_without_a_census_demand_is_modelled(tool, data_api):
    async def modelled(cells, *, country):
        return {h: Census(population=120) for h in cells}

    data_api.population_cells = modelled
    called = await tool("market_share", stores=[A, B], method="nearest")
    assert called.out["summary"]["demand_basis"] == "modelled population estimate"
    assert called.out["summary"]["demand_in_reach"] == 1200


@pytest.mark.parametrize(
    ("ages", "shares", "demand", "everyone"),
    [
        ("16-34", {"age_0_15_share": 0.2, "age_16_34_share": 0.25, "age_65_plus_share": 0.15}, 250, False),
        # 35–64 is what the other three bands leave: 1 - 0.6.
        ("35-64", {"age_0_15_share": 0.2, "age_16_34_share": 0.25, "age_65_plus_share": 0.15}, 400, False),
        ("16-34", {}, 1000, True),
    ],
)
async def test_an_age_band_counts_only_its_residents(tool, app, data_api, ages, shares, demand, everyone):
    async def banded(cells, *, country):
        return {h: Census(population=120, residents=100, **shares) for h in cells}

    data_api.population_cells = banded
    called = await tool("market_share", stores=[A, B], method="nearest", ages=ages)
    assert called.out["summary"]["demand_in_reach"] == demand
    assert called.out["summary"]["measure"] == ("population" if everyone else f"people aged {ages}")
    said = any("demand counts everyone" in n for n in called.out["basis"]["notes"])
    assert said is everyone
    if not everyone:
        assert all(f"people_aged_{ages}" in g.metrics for g in groups(app, called).values())


async def test_the_territories_stand_when_demand_cannot_be_read(tool, app, data_api):
    data_api.country = None
    called = await tool("market_share", stores=[A, B], method="nearest")
    assert "outside every country the Data API serves" in called.out["missing"][0]["why"]

    async def down(cells, *, country):
        raise DataApiError("The Data API isn't available for this request just now.")

    data_api.country, data_api.population_cells = "GB", down
    called = await tool("market_share", stores=[A, B])
    (gap,) = called.out["missing"]
    assert gap["what"] == "demand" and "isn't available" in gap["why"]
    assert "demand" not in called.out["data"][0]
    found = groups(app, called)
    assert found["Briggate"].cells and found["Briggate"].metrics["expected_customers"] is None


async def test_a_stored_catchment_sets_the_country_demand_is_read_in(tool, app, data_api):
    asked = []

    async def cells(cells, *, country):
        asked.append(country)
        return {}

    data_api.population_cells = cells
    called = await tool("market_share", stores=[{"area_id": catchment(app, country="ES")}, B], country="GB")
    assert called.out["summary"]["country"] == "ES" and asked == ["ES"]


async def test_stored_catchments_from_two_countries_are_refused(tool, app):
    spain, britain = catchment(app, country="ES"), catchment(app, point=HEADROW)
    called = await tool("market_share", refused=True, stores=[{"area_id": spain}, {"area_id": britain}])
    assert f"`{spain}` is ES but `{britain}` is GB: one call reads one country's data" in called.error


@pytest.mark.parametrize(
    ("unserved", "why"),
    [(False, "it is off the driving network"), (True, "where TravelTime doesn't serve driving searches")],
)
async def test_a_refused_store_is_named_with_why_and_costs_no_search(tool, app, tt, unserved, why):
    lake = {"lat": LEEDS[0] + 0.0005, "lng": LEEDS[1] + 0.0005, "name": "Lake"}
    searched = tt.h3_cells_each

    async def each(*, origins, rejected, **kwargs):
        found = await searched(origins=origins, rejected=rejected, **kwargs)
        if (at := (lake["lat"], lake["lng"])) in origins:
            rejected.append(RejectedOrigin(*at, unserved=unserved))
        return [None if o == (lake["lat"], lake["lng"]) else f for o, f in zip(origins, found, strict=True)]

    tt.h3_cells_each = each
    called = await tool("market_share", stores=[A, B, lake], method="nearest")
    assert called.out["missing"][0]["what"] == "reach for Lake"
    assert why in called.out["missing"][0]["why"]
    assert called.out["summary"]["catchments_built"] == 2
    assert groups(app, called)["Lake"].cells == {}


async def test_the_time_cap_counts_searches_not_stores(tool, app, tt):
    """At one search a minute a call sends 15 and names 75 stores."""
    app.config = dataclasses.replace(app.config, traveltime_hpm=1)
    called = await tool("market_share", stores=[A] * 20, method="nearest")
    assert (called.out["summary"]["catchments_built"], called.out["summary"]["stores"]) == (1, 20)

    # W0 stands where the 20 stood, so it is no search now.
    called = await tool("market_share", refused=True, stores=spread(17), method="nearest")
    assert "stores + proposed: 17 stores need 16 searches" in called.error
    assert "at most 15." in called.error and "(TRAVELTIME_HPM)" in called.error
    called = await tool("market_share", refused=True, stores=[A] * 76, method="nearest")
    assert "76 stores is past the 75 cap" in called.error

    await tool("market_share", stores=spread(17), method="nearest", long_run=True)
    await tool("market_share", stores=[A] * 76, method="nearest", long_run=True)


async def test_catchments_past_what_one_call_holds_stop_after_the_first_part(tool, tt, monkeypatch):
    monkeypatch.setattr(retail, "MAX_RUN_CELLS", 10)
    monkeypatch.setattr(retail, "_FIRST_PART", 1)
    called = await tool("market_share", refused=True, stores=spread(3), method="nearest")
    assert "3 store searches project to about 21 cells from the first 1" in called.error
    # The rerun searches only what the refusal left.
    monkeypatch.setattr(retail, "MAX_RUN_CELLS", 1000)
    await tool("market_share", stores=spread(3), method="nearest")
    assert sum(len(s["origins"]) for s in tt.searches) == 3


async def test_a_custom_only_setting_searches_on_custom(tool, tt, friday_noon):
    called = await tool(
        "market_share", stores=[A, B], mode="bus", walking_minutes=10, max_changes=0, snap_threshold_m=300
    )
    search = tt.searches[0]["search"]
    assert search.departure_time == datetime.fromisoformat("2026-09-14T08:00:00+01:00")
    assert (search.journey.walking_time_s, search.journey.max_changes, search.snap.threshold_m) == (
        600,
        0,
        300,
    )
    assert called.out["basis"]["tier"] == "custom" and called.out["basis"]["hits_endpoint"] == "Custom H3"
    await tool("market_share", stores=[A, B], include_roads=["track"], avoid_roads=["toll"])
    journey = tt.searches[-1]["search"].journey
    assert (journey.include_roads, journey.avoid_roads) == (("track",), ("toll",))


async def test_cells_too_many_to_return_inline_are_written_to_a_csv(tool, monkeypatch):
    monkeypatch.setattr("traveltime_mcp.tools.output.INLINE_CHARS", 100)
    called = await tool("market_share", stores=[A, B], method="nearest")
    ids = called.out["ids"]
    assert Path(ids["file"]).read_text(encoding="utf-8").splitlines()[0] == (
        "group_id,group,h3,seconds,population,share_pct"
    )
    assert any(
        f"`export` on `{ids['cells_id']}` shows the same rows" in n for n in called.out["basis"]["notes"]
    )


async def test_every_store_comes_back_however_many_the_text_cuts(tool):
    called = await tool("market_share", stores=spread(25), method="nearest")
    assert len(called.out["data"]) == 25


async def test_the_description_names_the_questions_it_answers(server):
    (listed,) = [t for t in await server.list_tools() if t.name == "market_share"]
    for term in ("Huff", "Voronoi", "territories", "cannibalisation", "`proposed`", "coverage_overlap"):
        assert term in listed.description
