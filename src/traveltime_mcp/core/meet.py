"""Scoring places for a group of people, and the mode to suggest each of them.

Every place is scored over the people who reach it, each on their fastest
mode. Three objectives rank the places, each putting the places more people
reach first — a worst or combined journey over fewer people is not comparable
with one over more:

* **fairest** — the shortest worst journey, so nobody is unfairly far;
* **least_total** — the shortest combined journey;
* **most_within_budget** — the most people reached, then the shortest average.

The suggested mode is deliberately not always the fastest. A drive carries a
parking and last-mile cost its time does not measure, and a short walk or ride
has value the clock misses, so a 6-min drive can lose to an 8-min walk.
`recommend_mode` says so beside its pick, with how much slower it is.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, TypeVar

import h3

from traveltime_mcp.clients.traveltime import Mode
from traveltime_mcp.core.matrix_summary import spread

Objective = Literal["fairest", "least_total", "most_within_budget"]
# A person's times to a place: mode → seconds, for the modes that reach it.
ModeTimes = Mapping[Mode, int]
# Per person, per mode, the seconds to each H3 cell that mode reaches.
Grids = Mapping[str, Mapping[Mode, Mapping[str, int]]]

# Each mode as a journey reads; the order breaks ties, active modes first.
MODE_LABEL: dict[Mode, str] = {
    "walking": "walk",
    "cycling": "cycle",
    "public_transport": "transit",
    "driving": "drive",
    "bus": "bus",
    "train": "train",
    "driving+public_transport": "drive + transit",
    "cycling+public_transport": "cycle + transit",
    "driving+train": "drive + train",
}
_MODE_RANK = {m: i for i, m in enumerate(MODE_LABEL)}
# Each mode as a map's title card names it.
MODE_NAME: dict[Mode, str] = {
    "driving": "Driving",
    "walking": "Walking",
    "cycling": "Cycling",
    "public_transport": "Public transport",
    "driving+public_transport": "Driving + public transport",
    "bus": "Bus",
    "train": "Train",
    "driving+train": "Driving + train",
    "cycling+public_transport": "Cycling + public transport",
}

PARKING_PENALTY_S = 300  # driving: finding a space and walking from it
ACTIVE_BONUS_S = 150  # a short walk or ride: healthy and free
SHORT_ACTIVE_S = 900  # above this an active trip earns no bonus


def whole_minutes(seconds: float) -> int:
    """A journey in whole minutes, never 0: the figure every per-person row
    and headline prints, so they agree."""
    return max(1, round(seconds / 60))


def fastest_mode(options: ModeTimes) -> Mode:
    """The mode a place is scored on for one person."""
    return min(options, key=lambda m: (options[m], _MODE_RANK[m]))


def _effective_cost(mode: Mode, seconds: int) -> int:
    if mode == "driving":
        return seconds + PARKING_PENALTY_S
    if mode in ("walking", "cycling") and seconds <= SHORT_ACTIVE_S:
        return seconds - ACTIVE_BONUS_S
    return seconds


def recommend_mode(options: ModeTimes) -> tuple[Mode, str]:
    """The mode to suggest from `options` (at least one), and why: the
    fastest once a drive pays for parking and a short walk or ride earns its
    credit."""
    recommended = min(options, key=lambda m: (_effective_cost(m, options[m]), _MODE_RANK[m]))
    fastest = fastest_mode(options)
    trip = f"{whole_minutes(options[recommended])}-min {MODE_LABEL[recommended]}"
    # One option is not a choice: nothing to justify.
    if len(options) == 1:
        return recommended, trip
    if recommended == fastest:
        return recommended, f"{trip} (fastest)"
    delta = whole_minutes(options[recommended] - options[fastest])
    gain = "but no parking" if fastest == "driving" else "but active"
    return recommended, f"{trip} — {delta} min slower than {MODE_LABEL[fastest]}, {gain}"


@dataclass(frozen=True, slots=True)
class PlaceScore:
    """One place scored over the people who reach it; `times` holds those
    people's every mode (person → mode → seconds)."""

    id: str
    times: Mapping[str, ModeTimes]
    reach_count: int
    worst_s: int | None
    combined_s: int | None
    mean_s: int | None
    median_s: float | None


def score_place(place_id: str, times: Mapping[str, ModeTimes]) -> PlaceScore:
    """A place scored from person → mode → seconds; a person with no mode
    there does not reach it."""
    reached = {p: t for p, t in times.items() if t}
    scored = [min(t.values()) for t in reached.values()]
    mean_s, median_s, worst_s = spread(scored)
    combined_s = sum(scored) if scored else None
    return PlaceScore(place_id, reached, len(scored), worst_s, combined_s, mean_s, median_s)


def rank_places(places: Sequence[PlaceScore], objective: Objective) -> list[PlaceScore]:
    """`places` best first under `objective`: most people reached first, then
    the objective's own measure, then the other as tie-break. Places nobody
    reaches go last."""

    def key(p: PlaceScore) -> tuple[int, int, float, float, str]:
        if p.worst_s is None or p.combined_s is None or p.mean_s is None:
            return (1, 0, 0.0, 0.0, p.id)
        if objective == "fairest":
            return (0, -p.reach_count, p.worst_s, p.combined_s, p.id)
        if objective == "least_total":
            return (0, -p.reach_count, p.combined_s, p.worst_s, p.id)
        return (0, -p.reach_count, p.mean_s, p.worst_s, p.id)

    return sorted(places, key=key)


def places_reached(
    grids: Grids, parent_resolution: int | None = None
) -> dict[str, dict[str, dict[Mode, int]]]:
    """The grids place first: place → person → mode → seconds. A place is a
    cell, or with `parent_resolution` the H3 area holding it — somewhere to
    look, not a door: a person reaches it when they reach any of its cells,
    at their fastest time into it."""
    places: dict[str, dict[str, dict[Mode, int]]] = {}
    for person, modes in grids.items():
        for mode, cells in modes.items():
            for cell, seconds in cells.items():
                place = cell if parent_resolution is None else h3.cell_to_parent(cell, parent_resolution)
                held = places.setdefault(place, {}).setdefault(person, {})
                if seconds < held.get(mode, math.inf):
                    held[mode] = seconds
    return places


@dataclass(frozen=True, slots=True)
class CellRanking:
    """The cells the most people reach, ranked both ways; `reachable_by_all`
    when those are everyone. Empty when nobody reaches any cell."""

    fairest: list[PlaceScore]
    least_total: list[PlaceScore]
    reachable_by_all: bool


def rank_cells(grids: Grids) -> CellRanking:
    """Every cell scored once. A group spread too wide to share a cell still
    wants the best compromise, so the cells reached by the most people are
    ranked; `grids` holds every person, an empty grid for one who reaches
    nothing."""
    scores = [score_place(cell, times) for cell, times in places_reached(grids).items()]
    most = max((s.reach_count for s in scores), default=0)
    pool = [s for s in scores if s.reach_count == most]
    return CellRanking(
        rank_places(pool, "fairest"), rank_places(pool, "least_total"), bool(pool) and most == len(grids)
    )


def reached_at_centre(grids: Grids, areas: Sequence[str], resolution: int) -> dict[str, int]:
    """People who reach each area's centre cell at `resolution`, by any mode;
    an area's `reach_count` counts any part of it."""
    reached = [{c for cells in modes.values() for c in cells} for modes in grids.values()]
    centres = {a: h3.cell_to_center_child(a, resolution) for a in areas}
    return {a: sum(c in cells for cells in reached) for a, c in centres.items()}


_T = TypeVar("_T")


def sample_evenly(items: Sequence[_T], cap: int) -> list[_T]:
    """`items` cut to `cap`, evenly spread and in order."""
    if len(items) <= cap:
        return list(items)
    step = len(items) / cap
    return [items[math.floor(i * step)] for i in range(cap)]
