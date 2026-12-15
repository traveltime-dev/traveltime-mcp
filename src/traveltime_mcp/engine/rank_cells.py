"""Ranking an area's cells by the walk from each to the categories it weights,
and naming the places the best of them fall in."""

from __future__ import annotations

from dataclasses import dataclass

import h3

from traveltime_mcp.clients.data_api import DataApiClient, DataApiError, countries_with
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import Area

# The most scored cells a ranking keeps.
MAX_KEPT = 200
# The longest walk the Data API times: a place this far or further earns
# nothing, one on the doorstep its whole weight, linearly between.
FAR_S = 900
_WALK_FIELD = "proximity.walk_s."


@dataclass(frozen=True)
class RankedCell:
    h3: str
    score: float
    # None where the area has no travel time for the cell.
    travel_time_s: int | None
    # To the nearest place of each weight's category; None past `FAR_S` or
    # where the cell has no residents.
    walk_s: dict[str, int | None]


@dataclass(frozen=True)
class Ranking:
    """The scored cells best first (at most `MAX_KEPT`), how many score above
    0, how many were ranked, at resolution 9, how many share the top score,
    and whether travel time leaves any of those in no particular order."""

    cells: list[RankedCell]
    scored: int
    total: int
    tied: int
    tie_unbroken: bool


def rank_weights(weights: dict[str, float]) -> dict[str, float]:
    """The non-zero weights, refusing a set with none above 0."""
    nonzero = {k: float(v) for k, v in weights.items() if float(v) != 0}
    if not any(v > 0 for v in nonzero.values()):
        raise InputError("Provide at least one weight greater than 0.")
    return nonzero


async def _require_walks(data_api: DataApiClient, country: str) -> None:
    """Refuse a verified country the catalog lists without walk times: custom
    scores there answer every check unmet rather than fail. A catalog that
    can't be read refuses nothing."""
    try:
        entry = await data_api.catalog_country(country) or {}
        proximity = (entry.get("layers") or {}).get("proximity") or {}
        if entry.get("verified") is False or proximity.get("available") is not False:
            return
        served = ", ".join(countries_with(await data_api.catalog(), "proximity"))
    except DataApiError:
        return
    raise InputError(
        f"Ranking isn't available in {entry['name']} yet" + (f"; it is in {served}." if served else ".")
    )


def _score(walk_s: dict[str, int | None], weights: dict[str, float]) -> float:
    """Each weight times how near its category is (1 on the doorstep, 0 at
    `FAR_S` or past it), summed over the most the positive weights can give."""
    near = sum(w * max(0.0, 1 - s / FAR_S) for k, w in weights.items() if (s := walk_s[k]) is not None)
    # Rounded so different walks giving an equal score tie exactly.
    return round(near / sum(w for w in weights.values() if w > 0), 9)


async def rank(data_api: DataApiClient, area: Area, *, country: str, weights: dict[str, float]) -> Ranking:
    """Rank `area`'s cells on the walk from each to the nearest place of each
    weight's category, read from the Data API's custom scores and scored by
    `_score`. Equal scores go to the shorter travel time."""
    await _require_walks(data_api, country)
    checks = {k: {"field": _WALK_FIELD + k, "max": FAR_S} for k in weights}
    try:
        rows = await data_api.custom_score_cells(list(area.cells), checks)
    except DataApiError as failed:
        # Read only once the ranking fails, so a good ranking reads no
        # country page; an unknown key then gets the keys it may use.
        try:
            fields = await data_api.custom_score_fields(country=country)
        except DataApiError:
            raise failed from None
        walks = {f.removeprefix(_WALK_FIELD) for f in fields if f.startswith(_WALK_FIELD)}
        # No walks listed: the country has no custom scores, not a bad weight.
        if walks and (unknown := sorted(set(weights) - walks)):
            # Brands (`category:brand`) rank too, but would swamp the list.
            rankable = sorted(k for k in walks if ":" not in k)
            raise InputError(
                f"Can't rank on {', '.join(unknown)}; weights take one of {', '.join(rankable)}."
            ) from None
        raise
    if not rows:
        raise InputError(f"Ranking isn't available in {country} yet.")
    resolution = area.resolution
    ranked = []
    for row in rows:
        walk_s = {k: row["checks"][k]["value"] for k in weights}
        ranked.append(
            RankedCell(
                h3=row["cell"],
                score=_score(walk_s, weights),
                travel_time_s=area.cells.get(h3.cell_to_parent(row["cell"], resolution)),
                walk_s=walk_s,
            )
        )

    ranked.sort(key=lambda c: (-c.score, c.travel_time_s is None, c.travel_time_s or 0))
    scored = sum(c.score > 0 for c in ranked)
    # Untimed cells share the missing travel time, so it leaves them unordered too.
    times = [c.travel_time_s for c in ranked if c.score == ranked[0].score] if scored else []
    return Ranking(
        ranked[: min(MAX_KEPT, scored)], scored, len(ranked), len(times), len(set(times)) < len(times)
    )
