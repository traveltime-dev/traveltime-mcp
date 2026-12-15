"""Whole studies, each tool taking the ids the one before stored."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from fakes import LEEDS, YORK

from traveltime_mcp.results.records import Area, Matrix, Run

pytestmark = pytest.mark.usefixtures("friday_noon")


async def test_a_catchment_is_profiled_exported_and_mapped(tool, app):
    place = await tool("geocode", query="Leeds")
    geo_id = place.out["ids"]["geo_id"]

    rings = await tool("isochrone", origins={"geo_id": geo_id}, bands_minutes=[10, 20])
    area_ids = rings.out["ids"]["area_ids"]
    assert len(area_ids) == 2
    assert app.store.require(area_ids[0], Area).origins[0].source == f"geo:{geo_id}"

    profile = await tool("area_data", area_ids=area_ids)
    (stats_id, _) = profile.out["ids"]["stats_ids"]
    assert app.store.require(stats_id, Area).census is not None

    exported = await tool("export", result_id=stats_id, format="csv")
    with Path(exported.out["ids"]["file"]).open(encoding="utf-8", newline="") as f:
        header = next(csv.reader(f))
    assert header[:2] == ["h3", "seconds"]

    mapped = await tool("make_map", result_ids=[stats_id, area_ids[1]], title="Leeds catchment")
    assert Path(mapped.out["ids"]["file"]).read_text(encoding="utf-8").startswith("<!")


async def test_a_file_of_stores_feeds_market_share_and_its_export(tool, app, tmp_path):
    stores = tmp_path / "stores.csv"
    stores.write_text(
        f"name,lat,lng\nBriggate,{LEEDS[0]},{LEEDS[1]}\nKirkgate,{LEEDS[0] + 0.01},{LEEDS[1]}\n",
        encoding="utf-8",
    )
    split = await tool("market_share", stores=[{"file": str(stores)}], method="nearest")
    assert [row["store"] for row in split.out["data"]] == ["Briggate", "Kirkgate"]
    assert any("stores.csv" in note for note in split.out["basis"]["notes"])

    exported = await tool("export", result_id=split.out["ids"]["cells_id"], format="xlsx")
    assert exported.out["summary"]["format"] == "xlsx"


async def test_a_matrix_to_nearby_cafes_chooses_sites_and_maps_them(tool, app):
    homes = [{"lat": LEEDS[0], "lng": LEEDS[1], "id": "h1"}, {"lat": YORK[0], "lng": YORK[1], "id": "h2"}]
    cafes = await tool("pois", near={"lat": LEEDS[0], "lng": LEEDS[1]}, category="cafe")
    pois_id = cafes.out["ids"]["pois_id"]

    matrix = await tool("travel_time_matrix", origins=homes, destinations={"pois_id": pois_id})
    matrix_id = matrix.out["ids"]["matrix_id"]
    assert len(app.store.require(matrix_id, Matrix).destinations) == 2

    chosen = await tool("location_allocation", matrix_id=matrix_id, facility_count=1)
    run_id = chosen.out["ids"]["run_id"]
    assert len(app.store.require(run_id, Run).solution.chosen_facility_ids) == 1

    mapped = await tool("make_map", result_ids=[run_id], title="Cafes for two homes")
    summary = mapped.out["summary"]
    # The chosen site, the competitor left out, both homes; a line from each home it serves.
    assert (summary["markers"], summary["lines"]) == (4, 2)
