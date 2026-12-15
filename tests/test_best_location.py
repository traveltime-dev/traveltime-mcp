"""`best_location`: the grid ranked cell by cell or by neighbourhood, candidate
sites scored one matrix per mode, the venues and motorway entries beside the
picks, and the group's one clock."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import h3
import pytest

from traveltime_mcp.clients.data_api import DataApiError
from traveltime_mcp.clients.traveltime import (
    CoreNotServed,
    RejectedOrigin,
    Search,
    TravelTimeRequestError,
    matrix_searches,
)
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.resolution import cell_size
from traveltime_mcp.engine.best_location import VenueSpots, cells_with_venues
from traveltime_mcp.results.records import Areas, Geo, Matrix, Meet, Poi, Pois

pytestmark = pytest.mark.usefixtures("friday_noon")

# X favours the least total travel time, Y the fairest.
X = h3.latlng_to_cell(53.48, -2.24, 8)
Y = h3.latlng_to_cell(53.50, -2.20, 8)
TWO = [{"lat": 51.0, "lng": -0.1}, {"lat": 52.0, "lng": -0.1}]
THREE = [*TWO, {"lat": 53.0, "lng": -0.1}]
XY = {51.0: {X: 600, Y: 1500}, 52.0: {X: 600, Y: 1500}, 53.0: {X: 2400, Y: 1500}}
WALKING_FAILED = {"what": "walking times", "why": "rate limited; ranked on the other modes"}
COMMUTE_BY_CAR = {"purpose": "commute", "people": THREE, "objective": "fairest", "modes": ["driving"]}
SITES = [
    {"lat": 51.5, "lng": -0.12, "name": "Current", "id": "hq"},
    {"lat": 52.5, "lng": -1.0, "name": "Suburb", "id": "sub"},
]


def grid(tt, cells_of: Callable[[float, str], dict[str, int] | None]) -> None:
    """H3 searches answered by `cells_of(lat, mode)`; None is a person the API won't search from."""

    async def each(*, origins, mode, travel_time_s, resolution, search=Search(), rejected=None):
        found = [cells_of(lat, mode) for lat, _ in origins]
        tt.count(sum(f is not None for f in found))
        tt.searches.append({"origins": origins, "mode": mode, "resolution": resolution, "search": search})
        return found

    tt.h3_cells_each = each


def matrix(
    tt,
    table: dict[str, dict[str, dict[str, int]]],
    refuse: set[str] = frozenset(),
    rescue: tuple[str, ...] = (),
) -> None:
    """Matrices answered from mode → origin → destination → seconds; a point in
    `refuse` on the searched side is refused, those in `rescue` served from a
    further road."""

    async def time_filter(
        *,
        origins,
        destinations,
        mode,
        travel_time_s,
        direction="demand-to-facility",
        search=Search(),
        rejected=None,
        rescued=None,
        **_: Any,
    ):
        anchor = None if search.tier == "core" else "departure" if search.departure_time else "arrival"
        side, n = matrix_searches(len(origins), len(destinations), direction=direction, anchor=anchor)
        refused = [p.id for p in (origins if side == "origin" else destinations) if p.id in refuse]
        rejected.update(dict.fromkeys(refused, False))
        if rescued is not None:
            rescued.extend(rescue)
        tt.count(n - len(refused))
        tt.searches.append({"mode": mode, "origins": origins, "destinations": destinations, "search": search})
        rows = table.get(mode, {})
        return {
            o.id: {
                d.id: s
                for d in destinations
                if (s := rows.get(o.id, {}).get(d.id)) is not None and d.id not in refused
            }
            for o in origins
            if o.id not in refused
        }

    tt.time_filter = time_filter


def people_of(called, pick: int = 0) -> dict[str, dict]:
    return {r["person"]: r for r in called.out["data"]["picks"][pick]["people"]}


async def meet(tool, refused: bool = False, **args):
    return await tool("best_location", refused=refused, **{"purpose": "meet", **args})


# --- cells -------------------------------------------------------------------------------------


async def test_a_failed_request_costs_only_its_own_people(tool, tt):
    people = [{"lat": 51.0 + i / 100, "lng": -0.1, "id": f"p{i}"} for i in range(12)]
    grid(tt, lambda lat, mode: {X: 600, Y: 900})
    answered = tt.h3_cells_each

    async def second_request_fails(**kwargs: Any) -> Any:
        if any(lat > 51.095 for lat, _ in kwargs["origins"]):
            raise TravelTimeRequestError("rate limited")
        return await answered(**kwargs)

    tt.h3_cells_each = second_request_fails
    called = await tool("best_location", purpose="meet", people=people, modes=["driving"])
    assert called.out["missing"] == [
        {
            "what": "driving times for 2 of 12 people",
            "why": "rate limited; ranked without p10, p11 on that mode",
        }
    ]
    assert called.out["data"]


@pytest.mark.parametrize(
    ("people", "from_lat"),
    # Every driving search of two people, so walking alone would still rank;
    # or only twelve people's second request of ten.
    [(2, 0), (12, 51.095)],
)
async def test_a_request_with_no_core_search_there_reruns_the_call_on_custom(tool, tt, people, from_lat):
    grid(tt, lambda lat, mode: {X: 600, Y: 900})
    answered = tt.h3_cells_each

    async def driving_on_core_fails(*, search: Search, mode: str, **kwargs: Any) -> Any:
        if (
            search.tier == "core"
            and mode == "driving"
            and any(lat > from_lat for lat, _ in kwargs["origins"])
        ):
            raise CoreNotServed("not served", mode=mode, status_code=422)
        return await answered(search=search, mode=mode, **kwargs)

    tt.h3_cells_each = driving_on_core_fails
    crowd = [{"lat": 51.0 + i / 100, "lng": -0.1} for i in range(people)]
    called = await tool("best_location", purpose="meet", people=crowd, modes=["driving", "walking"])
    assert called.out["missing"] == []
    assert "a point where TravelTime has no typical-day driving search" in called.notes
    assert "typical-day walking" not in called.notes


async def test_a_person_travel_time_does_not_serve_is_named_without_road_advice(tool, tt):
    grid(tt, lambda lat, mode: None if lat > 51.005 else {X: 600, Y: 900})
    answered = tt.h3_cells_each

    async def unserved(*, origins, rejected, **kwargs):
        found = await answered(origins=origins, **kwargs)
        rejected += [
            RejectedOrigin(*o, unserved=True) for o, f in zip(origins, found, strict=True) if f is None
        ]
        return found

    tt.h3_cells_each = unserved
    crowd = [{"lat": 51.0 + i / 100, "lng": -0.1, "id": f"p{i}"} for i in range(3)]
    called = await tool("best_location", purpose="meet", people=crowd, modes=["driving"])
    (missing,) = called.out["missing"]
    assert missing["why"].startswith("TravelTime doesn't serve driving searches at p1, p2")
    assert missing["how_to_get_it"] == "check the point is where it should be, or try another mode"


async def test_cells_rank_both_ways_and_every_scored_cell_is_stored(tool, tt, app):
    grid(tt, lambda lat, mode: XY[lat])
    called = await meet(tool, people=THREE, modes=["driving"])
    fair, central = called.out["data"]["picks"]
    assert (fair["role"], fair["id"], fair["worst_s"], fair["combined_s"]) == ("best", Y, 1500, 4500)
    assert (central["role"], central["id"], central["worst_s"], central["combined_s"]) == (
        "alternative",
        X,
        2400,
        3600,
    )
    assert (called.out["basis"]["hits"], called.out["basis"]["hits_endpoint"]) == (3, "Core H3")
    fair_line = next(line for line in called.text.splitlines() if line.startswith("Fairest"))
    assert f"`{Y}`" in fair_line and "worst journey 25 min · combined 75 min" in fair_line
    stored = app.store.require(called.out["ids"]["meet_id"], Meet)
    assert (stored.fair_h3, stored.central_h3, set(stored.centroids)) == (Y, X, {X, Y})
    assert [(r.id, r.fair_rank, r.central_rank) for r in stored.ranking.rows] == [(Y, 1, 2), (X, 2, 1)]
    assert stored.ranking.rows[0].times["person 3"] == {"driving": 1500}
    assert [p.point.id for p in stored.ranking.people] == ["person 1", "person 2", "person 3"]


async def test_least_total_leads_when_asked(tool, tt):
    grid(tt, lambda lat, mode: XY[lat])
    called = await meet(tool, people=THREE, modes=["driving"], objective="least_total")
    assert [(p["role"], p["id"]) for p in called.out["data"]["picks"]] == [("best", X), ("alternative", Y)]
    assert called.out["summary"]["best"] == X


async def test_the_ranking_is_either_rankings_top_n_and_every_cell_is_stored(tool, tt, app):
    cells = [h3.latlng_to_cell(53.40 + i / 50, -2.2, 8) for i in range(8)]
    # The person at 51 is slower to later cells, the one at 52 faster.
    grid(
        tt,
        lambda lat, mode: {c: 600 + (i * 60 if lat == 51.0 else (7 - i) * 30) for i, c in enumerate(cells)},
    )
    called = await meet(tool, people=TWO, modes=["driving"], top_n=2)
    rows = called.out["data"]["ranking"]
    assert [r["id"] for r in rows] == [cells[2], cells[1], cells[0]]
    assert [(r["fairest_rank"], r["least_total_rank"]) for r in rows] == [(1, 3), (2, 2), (4, 1)]
    # The least-total pick is 4th fairest, and its rank says so.
    assert [r["rank"] for r in rows] == [1, 2, 4]
    assert called.out["summary"]["stored_places"] == 8
    stored = app.store.require(called.out["ids"]["meet_id"], Meet)
    assert stored.ranking.rows[0].times == {"person 1": {"driving": 720}, "person 2": {"driving": 750}}


@pytest.mark.parametrize(
    ("times", "worst", "row", "warns"),
    [
        ({"driving": 1550}, 1550, "26-min drive", False),
        ({"driving": 360, "walking": 480}, 360, "8-min walk — 2 min slower than drive, but no parking", True),
    ],
)
async def test_only_a_real_gap_between_scored_and_suggested_mode_is_flagged(
    tool, tt, times, worst, row, warns
):
    grid(tt, lambda lat, mode: {X: times[mode]})
    called = await meet(tool, people=TWO, modes=list(times))
    (pick,) = called.out["data"]["picks"]
    assert (pick["worst_s"], pick["combined_s"]) == (worst, 2 * worst)
    assert [p["suggestion"] for p in pick["people"]] == [row, row]
    assert (pick.get("steered") == ["person 1", "person 2"]) is warns
    assert ("the suggested mode differs for person 1, person 2" in called.notes) is warns
    assert ("parking allowance" in called.notes) is (len(times) > 1)


@pytest.mark.parametrize(("modes", "hits"), [(["walking"], 2), (["walking", "driving"], 4), (None, 8)])
async def test_every_person_mode_search_is_a_hit_and_every_modes_time_is_shown(tool, tt, modes, hits):
    seconds = {"walking": 1800, "cycling": 900, "public_transport": 1200, "driving": 600}
    grid(tt, lambda lat, mode: {X: seconds[mode]})
    called = await meet(tool, people=TWO, **({"modes": modes} if modes else {}))
    assert called.out["basis"]["hits"] == hits
    if modes is None:
        assert people_of(called)["person 1"]["times_s"] == seconds


async def test_two_people_of_one_name_keep_their_own_times(tool, tt, app):
    grid(tt, lambda lat, mode: XY[lat])
    named = [{**TWO[0], "name": "A|B\nC"}, {**TWO[1], "name": "A|B\nC"}]
    called = await meet(tool, modes=["driving"], people=named)
    assert set(people_of(called)) == {"A|B\nC", "A|B\nC (2)"}
    stored = app.store.require(called.out["ids"]["meet_id"], Meet)
    assert all(set(r.times) == {"A|B\nC", "A|B\nC (2)"} for r in stored.ranking.rows)


async def test_a_person_the_best_effort_cell_misses_is_named(tool, tt):
    grid(tt, lambda lat, mode: {Y: 900} if lat == 53.0 else {X: 600})
    called = await meet(tool, modes=["driving"], people=[*TWO, {"lat": 53.0, "lng": -0.1, "name": "Cara"}])
    assert people_of(called)["Cara"] == {"person": "Cara", "reached": False}
    assert called.out["summary"]["reachable_by_all"] is False
    assert called.out["data"]["picks"][0]["reached"] == 2


async def test_a_meet_up_lists_venues_near_its_picks_and_a_full_page_reads_as_a_floor(tool, tt, data_api):
    grid(tt, lambda lat, mode: XY[lat])
    called = await meet(tool, people=THREE, modes=["driving"])
    assert called.out["data"]["picks"][0]["venue_names"] == ["Cafe Nero", "Pret"]

    async def crowded(**kwargs):
        return {"features": list(data_api.cafes), "truncated": True}

    data_api.places = crowded
    pick = (await meet(tool, people=THREE, modes=["driving"])).out["data"]["picks"][0]
    assert (pick["venues"], pick["venues_at_limit"]) == (2, True)


async def test_a_meet_up_for_a_venue_ranks_only_spots_with_one(tool, tt, data_api):
    grid(tt, lambda lat, mode: XY[lat])
    asked = []

    async def cafes_at_x(cells, *, category=None, **kwargs):
        asked.append(category)
        return [{"cell": h, "count": 1} for h in cells if h == X]

    data_api.place_counts = cafes_at_x
    called = await meet(tool, people=THREE, modes=["driving"], venue_category="cafe")
    assert asked == ["cafe"] and called.out["summary"]["best"] == X
    left_out = (
        f"spots with no `cafe` within 800 m are left out, `{Y}` among them, which ranked first otherwise"
    )
    assert left_out in called.out["basis"]["notes"]


@pytest.mark.parametrize(("steps", "best"), [(1, Y), (2, X)])
async def test_a_venue_counts_when_its_cell_may_lie_within_the_radius(tool, tt, data_api, steps, best):
    # At resolution 8 a neighbouring cell's centre is ~850 m away, so its
    # venues can be within 800 m; two cells away (~1.7 km) they can't.
    grid(tt, lambda lat, mode: XY[lat])
    cafes = {X, sorted(h3.grid_ring(Y, steps))[0]}

    async def counts(cells, **kwargs):
        return [{"cell": h, "count": 1} for h in cells if h in cafes]

    data_api.place_counts = counts
    called = await meet(tool, people=THREE, modes=["driving"], venue_category="cafe")
    assert called.out["summary"]["best"] == best


@pytest.mark.parametrize("res", [8, 9])
async def test_a_spot_with_a_venue_inside_the_radius_is_kept_anywhere_on_the_globe(res):
    radius = 800

    class Venues:
        async def place_counts(self, cells, category):
            return [{"cell": h, "count": 1} for h in cells if h == venue]

    for lat in range(-80, 81, 8):
        for lng in range(-170, 171, 17):
            spot = h3.latlng_to_cell(lat, lng, res)
            here = h3.cell_to_latlng(spot)
            # A venue just inside the radius, toward a corner two cells away.
            far = h3.cell_to_boundary(h3.grid_ring(spot, 2)[0])[0]
            scale = 1.0
            while True:
                point = (here[0] + (far[0] - here[0]) * scale, here[1] + (far[1] - here[1]) * scale)
                if h3.great_circle_distance(here, point, unit="m") < radius:
                    break
                scale *= 0.999
            venue = h3.latlng_to_cell(*point, res)
            kept = await cells_with_venues(Venues(), [spot], category="pub", radius_m=radius)
            assert kept == VenueSpots({spot}), (lat, lng)


async def test_a_venue_many_grid_steps_away_but_inside_the_radius_is_found():
    class Venues:
        async def place_counts(self, cells, category):
            return [{"cell": h, "count": 1} for h in cells if h == venue]

    # Near here a res 9 grid step covers the least ground: the cell 33 steps
    # out has a corner 6,826 m away.
    spot = h3.latlng_to_cell(39.1, 122.3, 9)
    here = h3.cell_to_latlng(spot)
    far = {
        h3.great_circle_distance(here, corner, unit="m"): c
        for c in h3.grid_ring(spot, 33)
        for corner in h3.cell_to_boundary(c)
    }
    venue = far[min(far)]
    kept = await cells_with_venues(Venues(), [spot], category="pub", radius_m=min(far) + 1)
    assert kept == VenueSpots({spot})


async def test_past_its_check_budget_the_venue_filter_keeps_spots_unchecked(monkeypatch):
    class Venues:
        async def place_counts(self, cells, category):
            return [{"cell": X, "count": 1}]

    # Two steps from the venue's cell, out of reach but inside the ring prune.
    far = sorted(h3.grid_ring(X, 2))[0]
    assert await cells_with_venues(Venues(), [X, far], category="pub", radius_m=800) == VenueSpots({X})
    monkeypatch.setattr("traveltime_mcp.engine.best_location._MAX_CHECKS", 0)
    assert await cells_with_venues(Venues(), [X, far], category="pub", radius_m=800) == VenueSpots(
        {X, far}, 2
    )


async def test_cells_with_edges_longer_than_the_venue_radius_are_not_filtered(tool, tt, data_api):
    grid(tt, lambda lat, mode: XY[lat])
    called = await meet(tool, people=THREE, modes=["driving"], venue_category="cafe", venue_radius_m=500)
    assert called.out["summary"]["best"] == Y
    assert "too coarse to tell which spots have a `cafe` within 500 m" in called.notes


async def test_too_many_cells_around_the_spots_leave_the_venue_filter_missing(
    tool, tt, data_api, monkeypatch
):
    monkeypatch.setattr("traveltime_mcp.engine.best_location.MAX_FETCH_CELLS", 1)
    grid(tt, lambda lat, mode: XY[lat])
    called = await meet(tool, people=THREE, modes=["driving"], venue_category="cafe")
    (missing,) = [m for m in called.out["missing"] if m["what"] == "venue filter"]
    assert "a smaller `max_minutes` or `venue_radius_m`" in missing["why"]
    assert called.out["summary"]["best"] == Y


async def test_venues_that_cannot_be_read_are_missing_not_zero(tool, tt, data_api):
    grid(tt, lambda lat, mode: XY[lat])

    async def nowhere(cell):
        return None

    data_api.country_at = nowhere
    called = await meet(tool, people=THREE, modes=["driving"])
    assert [m["what"] for m in called.out["missing"]] == ["venues"]
    assert "outside every country" in called.out["missing"][0]["why"]
    assert "venues" not in called.out["data"]["picks"][0]
    assert "country" not in called.out["summary"] and called.out["summary"]["best"] == Y


async def test_a_venue_filter_that_cannot_run_says_the_spots_are_unfiltered(tool, tt, data_api):
    grid(tt, lambda lat, mode: XY[lat])

    async def nowhere(cell):
        return None

    data_api.country_at = nowhere
    called = await meet(tool, people=THREE, modes=["driving"], venue_category="cafe")
    (missing,) = [m for m in called.out["missing"] if m["what"] == "venue filter"]
    assert missing["why"].endswith(", so spots are ranked without one")


async def test_no_checked_spot_with_a_venue_says_which_spots_were_checked(tool, tt, data_api):
    grid(tt, lambda lat, mode: XY[lat])

    async def none(cells, **kwargs):
        return []

    data_api.place_counts = none
    called = await meet(tool, people=THREE, modes=["driving"], venue_category="cafe")
    assert "spots the most people reach has a `cafe` within 800 m, so spots are ranked" in called.notes
    assert called.out["summary"]["best"] == Y


async def test_a_venue_filter_out_of_checks_says_it_is_partial(tool, tt, data_api, monkeypatch):
    grid(tt, lambda lat, mode: XY[lat])

    async def everywhere(cells, **kwargs):
        return [{"cell": h, "count": 1} for h in cells]

    data_api.place_counts = everywhere
    monkeypatch.setattr("traveltime_mcp.engine.best_location._MAX_CHECKS", 0)
    called = await meet(tool, people=THREE, modes=["driving"], venue_category="cafe")
    assert "venue filter ran out of distance checks, so it is partial: 2 spots" in called.notes


@pytest.mark.parametrize(("objective", "venue"), [("fairest", X), ("least_total", Y)])
async def test_a_venue_filter_out_of_checks_checks_spots_in_the_objectives_order(
    tool, tt, data_api, monkeypatch, objective, venue
):
    # Y is fairest and X has the least total; the venue is at the other, 3.8 km
    # off: within the grid steps a 2 km radius spans, but not the distance.
    grid(tt, lambda lat, mode: XY[lat])

    async def counts(cells, **kwargs):
        return [{"cell": venue, "count": 1}]

    data_api.place_counts = counts
    # One venue, so one distance a spot: the first spot is checked, the second isn't.
    monkeypatch.setattr("traveltime_mcp.engine.best_location._MAX_CHECKS", 1)
    called = await meet(
        tool, people=THREE, modes=["driving"], venue_category="cafe", venue_radius_m=2000, objective=objective
    )
    assert "so it is partial: 1 spots" in called.notes
    assert called.out["summary"]["best"] == venue


@pytest.mark.parametrize("args", [{"objective": "most_within_budget"}, {"purpose": "commute"}])
async def test_a_search_that_does_not_filter_on_venues_says_so(tool, tt, args):
    grid(tt, lambda lat, mode: XY[lat])
    called = await meet(tool, people=THREE, modes=["driving"], venue_category="cafe", **args)
    assert "venue_category ignored: it applies only to a meet-up ranked" in called.notes


async def test_an_unknown_venue_category_is_refused_before_searching(tool, tt):
    called = await meet(tool, refused=True, people=TWO, venue_category="pubz")
    assert "venue_category" in called.error and not tt.searches


async def test_a_commute_looked_at_cell_by_cell_lists_no_venues(tool, tt, data_api):
    grid(tt, lambda lat, mode: XY[lat])

    async def no_lookup(**kwargs):
        raise AssertionError("venues looked up for a commute")

    data_api.places = no_lookup
    called = await tool("best_location", purpose="commute", people=THREE, objective="fairest")
    assert "venues" not in called.out["data"]["picks"][0]


async def test_the_grid_follows_the_widest_ranging_mode_unless_given(tool, tt):
    grid(tt, lambda lat, mode: {X: 600})
    called = await meet(tool, people=TWO)
    # 45 min: walking and transit stay at 9, driving coarsens to 8, which all share.
    assert {s["resolution"] for s in tt.searches} == {8}
    assert "H3 resolution 8 (1.1 km across, 0.7 km²), chosen for a 45 min budget" in called.notes
    assert (
        "times are measured to each whole cell (1.1 km across, 0.7 km²), not to the coordinate given for it"
    ) in called.notes
    await meet(tool, people=TWO, resolution=9)
    assert tt.searches[-1]["resolution"] == 9


async def test_a_failed_mode_costs_its_grids_and_an_unsearchable_person_is_named(tool, tt):
    async def each(*, origins, mode, rejected=None, **_: Any):
        if mode == "walking":
            raise TravelTimeRequestError("rate limited", status_code=429)
        return [None if lat == 52.0 else {X: 600} for lat, _ in origins]

    tt.h3_cells_each = each
    called = await meet(tool, people=TWO, modes=["driving", "walking"])
    assert called.out["missing"][0] == WALKING_FAILED
    assert called.out["missing"][1]["what"] == "driving times for 1 of 2 people"
    assert "person 2" in called.out["missing"][1]["why"]
    assert called.out["summary"]["modes"] == ["driving"]


async def test_a_failure_behind_every_search_is_raised_not_ranked_as_unreachable(tool, tt):
    async def refused(**_: Any):
        raise TravelTimeRequestError("check TRAVELTIME_API_KEY", status_code=401)

    tt.h3_cells_each = refused
    assert "TRAVELTIME_API_KEY" in (await meet(tool, refused=True, people=TWO)).error


async def test_nothing_reachable_is_refused_naming_a_reference_that_matched_nothing(tool, tt, app):
    grid(tt, lambda lat, mode: {})
    nothing = app.store.put(Pois(features=(), count=0), "0 POIs")
    called = await meet(tool, refused=True, people=[*TWO, {"pois_id": nothing}], modes=["driving"])
    assert "No cell is reachable by anyone within max_minutes (45)" in called.error
    assert f'points for people {{pois_id: "{nothing}"}}' in called.error


async def test_a_big_grid_search_samples_100_people(tool, tt):
    grid(tt, lambda lat, mode: {X: 600})
    called = await tool(
        "best_location", purpose="commute", people=[{"lat": 51.0 + i / 1000, "lng": -0.1} for i in range(240)]
    )
    assert (called.out["summary"]["people"], called.out["summary"]["people_searched"]) == (240, 100)
    assert called.out["basis"]["hits"] == 100
    assert "even sample of 100 of 240 people" in called.notes


@pytest.mark.parametrize(
    ("args", "words"),
    [
        ({"arrival_time": "2026-09-14T09:00:00+01:00"}, "the grid search takes a departure_time only"),
        (
            {"objective": "most_within_budget", "area_resolution": 8, "resolution": 7},
            "area_resolution 8 is finer than the resolution 7",
        ),
        ({"area_resolution": 10}, "area_resolution"),
        ({"top_n": 0}, "top_n"),
        ({"max_minutes": 3}, "max_minutes must be 5..180"),
        ({"people": TWO[:1]}, "at least 2"),
        ({"people": [{**TWO[0], "modes": ["hovercraft"]}, TWO[1]]}, "takes any of driving, walking"),
    ],
)
async def test_what_cannot_run_is_refused_before_searching(tool, tt, args, words):
    called = await meet(tool, refused=True, **{"people": TWO, "modes": ["driving"], **args})
    assert words in called.error and not tt.searches


async def test_each_person_travels_by_their_own_modes_else_the_given_ones(tool, tt):
    grid(tt, lambda lat, mode: {X: 600})
    await meet(tool, people=[{**TWO[0], "modes": ["cycling", "bus"]}, TWO[1]], modes=["walking"])
    searched = {s["mode"]: [lat for lat, _ in s["origins"]] for s in tt.searches}
    assert searched == {"walking": [52.0], "cycling": [51.0], "bus": [51.0]}
    # bus is Custom, so the group shares the morning it brings.
    assert {s["search"].tier for s in tt.searches} == {"custom"}
    assert len({s["search"].departure_time for s in tt.searches}) == 1


# --- areas -------------------------------------------------------------------------------------

_A = h3.latlng_to_cell(51.50, -0.12, 8)
_PARENT = h3.cell_to_parent(_A, 6)
_CENTRE = h3.cell_to_center_child(_PARENT, 8)
_B = next(c for c in h3.cell_to_children(_PARENT, 8) if c not in (_A, _CENTRE))


@pytest.mark.parametrize("people", [TWO, [{"lat": 51.0 + i % 2, "lng": -0.1 + i / 1000} for i in range(9)]])
async def test_a_commute_assumes_transit_and_ranks_areas_whatever_the_group_size(tool, tt, people):
    grid(tt, lambda lat, mode: {X: 600})
    called = await tool("best_location", purpose="commute", people=people)
    assert {s["mode"] for s in tt.searches} == {"public_transport"}
    summary = called.out["summary"]
    assert (summary["search"], summary["objective"], summary["people"]) == (
        "areas",
        "most_within_budget",
        len(people),
    )
    assert "assumed to go by public transport — ask" in called.notes


async def test_areas_rank_on_the_people_who_reach_their_centre_and_carry_each_persons_times(tool, tt, app):
    other = next(c for c in h3.grid_disk(_PARENT, 2) if c != _PARENT)
    away = h3.cell_to_center_child(other, 8)
    grid(tt, lambda lat, mode: {_A: 600, away: 900} if lat == 51.0 else {_B: 800})
    called = await tool("best_location", purpose="commute", people=TWO, resolution=8, area_resolution=6)
    rows = called.out["data"]["ranking"]
    # Both reach some part of the parent, but only one reaches the other area's centre.
    assert [(r["id"], r["reached"], r["reached_at_centre"]) for r in rows] == [(other, 1, 1), (_PARENT, 2, 0)]
    assert (called.out["summary"]["area_resolution"], called.out["summary"]["area_size"]) == (6, cell_size(6))
    stored = app.store.require(called.out["ids"]["areas_id"], Areas)
    assert [(a.h3, a.reaching, a.reaching_centre) for a in stored.areas] == [(other, 1, 1), (_PARENT, 2, 0)]
    assert stored.ranking.rows[1].times == {
        "person 1": {"public_transport": 600},
        "person 2": {"public_transport": 800},
    }


# --- candidate sites ---------------------------------------------------------------------------


async def test_commute_sites_are_ranked_on_every_measure(tool, tt, app):
    matrix(
        tt, {"public_transport": {"person 1": {"hq": 600, "sub": 3000}, "person 2": {"hq": 901, "sub": 3300}}}
    )
    called = await tool(
        "best_location", purpose="commute", people=TWO, candidates=SITES, modes=["public_transport"]
    )
    current, suburb = called.out["data"]["ranking"]
    keys = ("rank", "name", "reached", "worst_s", "mean_s", "combined_s")
    assert {k: current[k] for k in keys} == {
        "rank": 1,
        "name": "Current",
        "reached": 2,
        "worst_s": 901,
        "mean_s": 750,
        "combined_s": 1501,
    }
    # Averages are whole seconds: 750.5 reads as 750.
    assert (suburb["name"], suburb["mean_s"]) == ("Suburb", 3150)
    assert (called.out["basis"]["hits"], called.out["basis"]["hits_endpoint"]) == (2, "Core matrix")
    stored = app.store.require(called.out["ids"]["matrix_id"], Matrix)
    assert stored.times["person 1"] == {"hq": 600, "sub": 3000}
    assert stored.ranking is not None and [r.name for r in stored.ranking.rows] == ["Current", "Suburb"]


@pytest.mark.parametrize(
    ("objective", "said"),
    [
        ("fairest", "over the people every reached site reaches (1), Suburb is best (worst 5 min)"),
        ("least_total", "Suburb is best (average 5 min)"),
        ("most_within_budget", None),
    ],
)
async def test_a_site_fewer_people_reach_ranks_below_one_everyone_reaches(tool, tt, objective, said):
    matrix(tt, {"driving": {"person 1": {"hq": 600, "sub": 300}, "person 2": {"hq": 1200}}})
    called = await meet(tool, people=TWO, candidates=SITES, modes=["driving"], objective=objective)
    ranking = called.out["data"]["ranking"]
    assert [(r["name"], r["reached"]) for r in ranking] == [("Current", 2), ("Suburb", 1)]
    # The rows compare over the same person the note does.
    assert [r["common_mean_s"] for r in ranking] == [600, 300]
    assert (said in called.notes) if said else "reached site reaches" not in called.notes


async def test_a_failed_mode_costs_its_times_not_the_sites_ranking(tool, tt):
    matrix(tt, {"driving": {"person 1": {"hq": 600, "sub": 900}, "person 2": {"hq": 700, "sub": 800}}})
    driving = tt.time_filter

    async def walking_fails(**kwargs):
        if kwargs["mode"] == "walking":
            raise TravelTimeRequestError("rate limited", status_code=429)
        return await driving(**kwargs)

    tt.time_filter = walking_fails
    called = await meet(tool, people=TWO, candidates=SITES, modes=["driving", "walking"])
    assert called.out["missing"] == [WALKING_FAILED]
    assert called.out["data"]["picks"][0]["name"] == "Current"
    assert set(people_of(called)["person 1"]["times_s"]) == {"driving"}


async def test_sites_keep_their_own_ids_and_where_each_point_came_from(tool, tt, app):
    matrix(tt, {"driving": {"person 1": {"row_2": 600, "row_2 (2)": 900}}})
    home = app.store.put(Geo(point=Point(lat=51.0, lng=-0.1, name="Home"), country="GB"), "Home")
    sites = [{k: v for k, v in s.items() if k != "name"} | {"id": "row_2"} for s in SITES]
    called = await meet(tool, people=[{"geo_id": home}, TWO[1]], candidates=sites, modes=["driving"])
    assert {r["name"] for r in called.out["data"]["ranking"]} == {"row_2", "row_2 (2)"}
    stored = app.store.require(called.out["ids"]["matrix_id"], Matrix)
    assert [o.source for o in stored.origins] == [f"geo:{home}", None]


@pytest.mark.parametrize(
    ("sites", "refuse", "what", "who"),
    [
        (SITES, "sub", "driving times for 1 of 2 sites", "Suburb (sub)"),
        (
            [*SITES, {"lat": 53.0, "lng": -2.0, "id": "far"}],
            "person 2",
            "driving times for 1 of 2 people",
            "person 2",
        ),
    ],
)
async def test_a_point_with_no_road_near_it_is_named_not_a_failed_run(tool, tt, sites, refuse, what, who):
    matrix(
        tt,
        {
            "driving": {
                "person 1": {"hq": 600, "sub": 900, "far": 700},
                "person 2": {"hq": 700, "sub": 800, "far": 750},
            }
        },
        refuse={refuse},
    )
    called = await meet(tool, people=TWO, candidates=sites, modes=["driving"])
    (missing,) = called.out["missing"]
    assert missing["what"] == what and who in missing["why"]
    assert called.out["basis"]["hits"] == 1


async def test_a_site_measured_from_a_further_road_is_said_so(tool, tt):
    matrix(tt, {"driving": {"person 1": {"hq": 600}}}, rescue=("hq", "sub"))
    called = await meet(tool, people=TWO, candidates=SITES, modes=["driving"])
    (note,) = [n for n in called.out["basis"]["notes"] if "3,000 m" in n]
    assert note.endswith("Suburb (sub) reached nothing even so, and may have no road near")


async def test_sites_name_who_reaches_none_capped_at_fifty(tool, tt):
    matrix(tt, {"driving": {"person 1": {"hq": 600, "sub": 900}, "person 2": {"hq": 900, "sub": 600}}})
    called = await meet(
        tool,
        people=[{"lat": 51.0 + i / 100, "lng": -0.1} for i in range(55)],
        candidates=SITES,
        modes=["driving"],
    )
    data = called.out["data"]
    assert (data["unreached_total"], len(data["unreached"]), data["unreached"][0]) == (53, 50, "person 3")
    assert [r["nearest_for"] for r in data["ranking"]] == [1, 1]


async def test_nobody_reaching_any_site_is_an_answer_not_a_refusal(tool, tt):
    matrix(tt, {})
    called = await tool("best_location", purpose="commute", people=TWO, candidates=SITES)
    assert called.out["summary"]["reachable"] is False and called.out["data"]["picks"] == []


async def test_two_thousand_sites_leave_the_ranking_to_the_stored_result(tool, tt):
    sites = [{"lat": 51.0 + i / 10_000, "lng": -0.1, "name": f"Site {i}"} for i in range(2_000)]
    called = await meet(tool, people=TWO, candidates=sites, modes=["driving"])
    assert called.out["summary"]["ranking_inline"] is False and "ranking" not in called.out["data"]
    assert called.out["summary"]["sites"] == 2_000


async def test_candidates_that_match_nothing_are_refused_not_swapped_for_the_grid(tool, tt, app):
    nothing = app.store.put(Pois(features=(), count=0), "0 POIs")
    called = await meet(tool, refused=True, people=TWO, candidates=[{"pois_id": nothing}], modes=["driving"])
    assert "matched no POIs" in called.error and not tt.searches


async def test_a_candidates_reference_that_came_back_empty_or_capped_is_missing(tool, tt, app):
    matrix(tt, {"driving": {"person 1": {"hq": 600, "sub": 900}}})
    nothing = app.store.put(Pois(features=(), count=0), "0 POIs")
    cut = app.store.put(Pois(features=(Poi(id="p1", lat=52.0, lng=-1.0),), count=7, truncated=True), "1 of 7")
    candidates = [*SITES, {"pois_id": nothing}, {"pois_id": cut}]
    called = await meet(tool, people=TWO, candidates=candidates, modes=["driving"])
    assert [m["what"] for m in called.out["missing"]] == [
        f'points for candidates {{pois_id: "{nothing}"}}',
        f'all of candidates {{pois_id: "{cut}"}}: only 1 of its 7 POIs were stored',
    ]


async def test_scoring_past_fifteen_minutes_of_searching_waits_for_long_run(tool, tt, app):
    app.config = replace(app.config, traveltime_hpm=1)
    sites = [{"lat": 51.0 + i / 1000, "lng": -0.1} for i in range(20)]
    args = {"people": TWO * 9, "candidates": sites, "modes": ["driving", "walking"]}
    called = await meet(tool, refused=True, **args)
    assert "36 searches" in called.error and "long_run" in called.error and not tt.searches
    await meet(tool, long_run=True, **args)


# --- motorway entries --------------------------------------------------------------------------


def entries(data_api) -> list[tuple[float, float]]:
    asked: list[tuple[float, float]] = []

    async def road_access(*, near, type, **_: Any):
        asked.append(near)
        return {
            "results": [
                {
                    "id": f"ra-{n}",
                    "type": type,
                    "road": {"ref": "M4"},
                    "name": name,
                    "lat": lat,
                    "lng": -0.97,
                    "cell": h3.latlng_to_cell(lat, -0.97, 9),
                    "distance_m": d,
                }
                for n, (name, lat, d) in enumerate(
                    [("Junction 10", 51.40, 4000), ("Junction 11", 51.41, 5046), ("Junction 12", 51.43, 7400)]
                )
            ],
            "truncated": False,
        }

    data_api.road_access = road_access
    return asked


async def test_a_commute_by_car_names_the_picks_nearest_motorway_entry_by_drive(tool, tt, data_api):
    asked = entries(data_api)
    matrix(
        tt,
        {
            "driving": {
                "person 1": {"hq": 600, "sub": 900},
                "person 2": {"hq": 700, "sub": 800},
                "0": {"ra-0": 600, "ra-1": 240},
            }
        },
    )
    called = await tool("best_location", purpose="commute", people=TWO, candidates=SITES, modes=["driving"])
    assert called.out["data"]["picks"][0]["nearest_motorway"] == {
        "name": "M4 — Junction 11",
        "lat": 51.41,
        "lng": -0.97,
        "drive_s": 240,
        "distance_m": 5046,
    }
    assert asked == [(51.5, -0.12)]
    await meet(tool, people=TWO, candidates=SITES, modes=["driving"])
    assert asked == [(51.5, -0.12)]


async def test_a_motorway_entry_no_backend_can_give_is_missing_and_the_pick_stands(tool, tt, data_api):
    async def no_roads(**_: Any):
        raise DataApiError("road data covers GB; not KE")

    data_api.road_access = no_roads
    grid(tt, lambda lat, mode: XY[lat])
    called = await tool("best_location", **COMMUTE_BY_CAR)
    assert called.out["missing"] == [
        {"what": "nearest motorway entry in drive time", "why": "road data covers GB; not KE"}
    ]
    assert "nearest_motorway" not in called.out["data"]["picks"][0]


async def test_a_pick_no_drive_can_start_from_leaves_the_others_entry(tool, tt, data_api):
    entries(data_api)
    grid(tt, lambda lat, mode: XY[lat])
    # Two picks to three entries: Core searches from the picks, so a pick can be refused.
    matrix(tt, {"driving": {"1": {"ra-0": 240}}}, refuse={"0"})
    called = await tool("best_location", **COMMUTE_BY_CAR)
    best, alternative = called.out["data"]["picks"]
    assert "nearest_motorway" not in best and alternative["nearest_motorway"]["drive_s"] == 240
    assert called.out["missing"][-1]["what"] == "nearest motorway entry in drive time to the best pick"


# --- the group's one clock ---------------------------------------------------------------------


async def test_heavy_traffic_puts_the_whole_group_on_one_chosen_morning(tool, tt):
    grid(tt, lambda lat, mode: {X: 600})
    called = await meet(tool, people=TWO, modes=["driving", "public_transport"], traffic="heavy")
    assert {s["search"].tier for s in tt.searches} == {"custom"}
    assert len({s["search"].departure_time for s in tt.searches}) == 1
    driving = next(s["search"] for s in tt.searches if s["mode"] == "driving")
    assert driving.journey.traffic_model == "pessimistic"
    basis = called.out["basis"]
    assert (basis["tier"], basis["time_chosen"], basis["traffic"]) == ("custom", True, "heavy")
    assert "best journey departing within the 30 min" in called.notes


async def test_a_setting_one_mode_uses_is_not_called_ignored_on_the_others(tool, tt):
    grid(tt, lambda lat, mode: {X: 600})
    called = await meet(
        tool,
        people=TWO,
        modes=["walking", "public_transport"],
        departure_time="2026-09-14T08:00:00+01:00",
        range_minutes=60,
        walking_minutes=10,
    )
    transit = next(s["search"] for s in tt.searches if s["mode"] == "public_transport")
    walking = next(s["search"] for s in tt.searches if s["mode"] == "walking")
    assert (transit.range_width_s, transit.journey.walking_time_s) == (3600, 600)
    assert walking.journey.walking_time_s is None
    assert "ignored" not in called.notes


async def test_toll_roads_are_avoided_on_the_drive_alone(tool, tt):
    grid(tt, lambda lat, mode: {X: 600})
    called = await meet(tool, people=TWO, modes=["driving", "walking"], avoid_roads=["toll"])
    avoided = {s["mode"]: s["search"].journey.avoid_roads for s in tt.searches}
    assert avoided == {"driving": ("toll",), "walking": ()}
    assert "ignored" not in called.notes
