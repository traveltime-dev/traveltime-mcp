"""An admin division (county, borough, city: the Data API's boundaries) as
an area: one found by name or id, its res-9 footprint, and its parts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from traveltime_mcp.clients.data_api import MAX_FETCH_CELLS, DataApiClient
from traveltime_mcp.errors import InputError

Boundary = dict[str, Any]


@dataclass(frozen=True)
class Partition:
    """A division past the cells an area holds, and the divisions directly
    inside it, by name, to define instead."""

    children: list[Boundary]


@dataclass(frozen=True)
class Part:
    """A division directly inside another, counted over the other's footprint."""

    id: str
    name: str
    type: str
    population: int | None
    cells: int | None


def is_named(boundary: Boundary, name: str) -> bool:
    return str(boundary["name"]).lower() == name.strip().lower()


async def find(
    data_api: DataApiClient, country: str, division: str, type: str | None
) -> Boundary | list[Boundary]:
    """The boundary `division` names, an id (`gb-kent`) or the one name
    matching it (exact, ignoring case, else containing it), with its cells;
    the candidates when a name matches several."""
    wanted = division.lower()
    if wanted == country.lower() or wanted.startswith(f"{country.lower()}-"):
        return await data_api.boundary(wanted)
    found = await data_api.boundaries(country=country, q=division, type=type)
    matches = [b for b in found if is_named(b, division)] or [
        b for b in found if division.strip().lower() in str(b["name"]).lower()
    ]
    if not matches:
        raise InputError(
            f"No division matching {division!r} in {country}. Pass the division's name or its "
            f"`{country.lower()}-` id, call `divisions` with just `country` to browse, or try a "
            "different `type`."
        )
    if len(matches) > 1:
        return matches
    return await data_api.boundary(matches[0]["id"])


async def _children(data_api: DataApiClient, boundary_id: str) -> list[Boundary]:
    return [
        b
        for b in await data_api.boundaries(parent=boundary_id)
        if (b["parent"] or {}).get("id") == boundary_id
    ]


async def footprint(data_api: DataApiClient, boundary: Boundary) -> list[str] | Partition:
    """The boundary's res-9 cells, or past the cap the divisions inside it."""
    if boundary["cells"] is not None:
        return sorted(boundary["cells"])
    too_large = (
        f"{boundary['name']} is too large to store as one area: more than {MAX_FETCH_CELLS:,} res-9 cells."
    )
    children = await _children(data_api, boundary["id"])
    if not children:
        raise InputError(
            f"{too_large} It has no smaller divisions inside it: use a catchment from `isochrone` "
            "as the study region."
        )
    return Partition(sorted(children, key=lambda c: str(c["name"])))


async def parts(data_api: DataApiClient, boundary_id: str, cells: list[str], *, census: bool) -> list[Part]:
    """The boundary's direct children, most populous first, each counted over
    `cells`: census residents with `census`, else the modelled estimate, so
    they match the division's own figure. One request per type among them."""
    children = await _children(data_api, boundary_id)
    counted: dict[str, dict[str, Any]] = {}
    for kind in sorted({c["type"] for c in children}):
        for row in await data_api.boundary_populations(cells, type=kind):
            counted[row["boundary"]["id"]] = row
    found = []
    for c in children:
        row = counted.get(c["id"], {})
        people = (row.get("census") or {}).get("residents") if census else row.get("population")
        found.append(Part(c["id"], c["name"], c["type"], people, row.get("cell_count")))
    return sorted(found, key=lambda p: p.population or 0, reverse=True)
