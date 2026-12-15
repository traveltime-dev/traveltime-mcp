"""`divisions`: an admin division (county, borough, city) as a stored area."""

from __future__ import annotations

from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from traveltime_mcp.clients.data_api import DataApiError
from traveltime_mcp.context import AppContext
from traveltime_mcp.core.text import md_cell
from traveltime_mcp.engine.countries import require_poi_layer
from traveltime_mcp.engine.divisions import Boundary, Part, Partition, find, footprint, is_named, parts
from traveltime_mcp.results.records import Area, Division
from traveltime_mcp.tools.combine import feed_line
from traveltime_mcp.tools.output import QUERY, Basis, Missing, Reply, StrictModel, ToolOutput, structured

_LISTED = 40


class DivisionRow(StrictModel):
    id: str
    name: str
    type: str
    population: int | None = Field(default=None, description="parts: counted over its cells")
    cells: int | None = Field(default=None, description="parts: its res-9 cells")


class DivisionsSummary(StrictModel):
    result: Literal["area", "types", "browse", "candidates", "partition_plan"] = Field(
        description="area: stored; types: the country's division types; browse: its divisions of "
        "one type; candidates: an ambiguous name, nothing stored; partition_plan: too large, "
        "define the children instead"
    )
    country: str
    division_id: str | None = None
    name: str | None = None
    type: str | None = None
    types: list[str] | None = None
    cells: int | None = Field(default=None, description="res-9 cells stored (no travel time)")
    population: int | None = Field(default=None, description="the figure to cite")
    population_basis: str | None = None
    found: int | None = Field(default=None, description="browse, candidates or partition_plan: how many")


class DivisionsIds(StrictModel):
    area_id: str


class DivisionsOutput(ToolOutput):
    summary: DivisionsSummary | None = None
    data: list[DivisionRow] | None = Field(
        default=None,
        description="browse, candidates or partition_plan: the divisions to pick from; area: its parts",
    )
    ids: DivisionsIds | None = None


def _row(b: Boundary | Part) -> DivisionRow:
    if isinstance(b, Part):
        return DivisionRow(id=b.id, name=b.name, type=b.type, population=b.population, cells=b.cells)
    return DivisionRow(id=b["id"], name=b["name"], type=b["type"])


def _line(r: DivisionRow) -> str:
    counts = (
        ""
        if r.cells is None
        else (f" — {'—' if r.population is None else f'{r.population:,}'} people, {r.cells:,} cells")
    )
    return f"`{r.id}` {md_cell(r.name)} ({r.type}){counts}"


def _listing(
    country: str,
    result: Literal["browse", "candidates", "partition_plan"],
    rows: list[DivisionRow],
    head: list[str],
    **summary: str | None,
) -> Reply:
    # A partition plan is followed child by child, so it lists every one.
    listed = rows if result == "partition_plan" else rows[:_LISTED]
    return Reply(
        DivisionsOutput(
            summary=DivisionsSummary(result=result, country=country, found=len(rows), **summary),
            data=listed,
        ),
        head=head,
        rows=[_line(r) for r in listed],
    )


def register(mcp: MCPServer, app: AppContext) -> None:
    @mcp.tool(annotations=QUERY)
    @structured(DivisionsOutput)
    async def divisions(
        country: Annotated[
            str, Field(description="ISO-2 code; `coverage://countries` lists those with divisions.")
        ],
        division: Annotated[
            str | None, Field(description="A division name or id (`gb-kent`). Leave unset to browse.")
        ] = None,
        type: Annotated[
            str | None,
            Field(
                description="A division type the country has (county, borough, ward, state…; browsing "
                "with no type lists them). Picks what to browse and settles an ambiguous name."
            ),
        ] = None,
    ) -> Reply:
        """Turn an administrative division (a county, borough, city or region)
        into a stored `area_id`, or browse a country's divisions of one type. Its
        cells carry no travel time, so it is a study region, not a catchment
        (that is `isochrone`). An ambiguous name returns the candidates and
        stores nothing.

        The area is the division's res-9 footprint, for `area_data`, `pois`,
        `rank_cells`, `combine` and `make_map`; the reply names the tools it is
        too large for. Too large to store at all, the reply lists the divisions
        inside it to define one by one. The reply gives the population to cite
        and lists the division's parts, the divisions inside it.
        """
        country = country.upper()
        data_api = app.data_api()
        await require_poi_layer(data_api, country)
        if not division:
            if not type:
                types = await data_api.boundary_types(country=country)
                return Reply(
                    DivisionsOutput(summary=DivisionsSummary(result="types", country=country, types=types)),
                    head=[f"Division types — {country}: {', '.join(types)}."],
                    then="Call `divisions` again with a `type` to browse, or a `division` name.",
                )
            listing = [_row(b) for b in await data_api.boundaries(country=country, type=type)]
            shown = (
                f"the first {_LISTED} of {len(listing):,}, by id"
                if len(listing) > _LISTED
                else f"{len(listing):,} found"
            )
            reply = _listing(
                country, "browse", listing, [f"Divisions — {country}, {type} ({shown})."], type=type
            )
            reply.then = "Call `divisions` again with a `division` name or id."
            return reply
        found = await find(data_api, country, division, type)
        if isinstance(found, list):
            return _listing(
                country,
                "candidates",
                [_row(b) for b in found],
                [
                    f"{len(found)} divisions match {division!r}: re-run with one of these ids, or narrow "
                    "with `type`."
                ],
                type=type,
            )
        cells = await footprint(data_api, found)
        if isinstance(cells, Partition):
            # Not a refusal: the children are the answer, to define one by one.
            return _listing(
                country,
                "partition_plan",
                [_row(b) for b in cells.children],
                [
                    f"{found['name']} ({country}) is too large to store as one area. Divisions directly "
                    f"inside it, by name: call `divisions` with each id and `country={country!r}`."
                ],
                division_id=found["id"],
                name=found["name"],
                type=found["type"],
            )

        missing: list[Missing] = []
        try:
            census = await data_api.population_aggregate(cells, country=country)
        except DataApiError as exc:
            census = None
            missing.append(
                Missing(what="population", why=str(exc), how_to_get_it="call `area_data` on the area")
            )
        people = census.people if census else None
        try:
            census_measure = bool(census and census.residents is not None)
            inside = await parts(data_api, found["id"], cells, census=census_measure)
        except DataApiError as exc:
            inside = None
            missing.append(Missing(what="its parts", why=str(exc), how_to_get_it="call `divisions` again"))
        area_id = app.store.put(
            Area(
                cells=dict.fromkeys(cells),
                country=country,
                census=census,
                division=Division(id=found["id"], name=found["name"], type=found["type"]),
            ),
            f"{md_cell(found['name'])} ({found['type']}, {country})",
        )
        held = sum(p.population or 0 for p in inside or [])
        if census and people and inside and held < people / 2:
            missing.append(
                Missing(
                    what=f"smaller divisions covering all of {found['name']}",
                    why=f"the Data API's {len(inside)} parts of it hold only {held:,} of its {people:,} "
                    f"people ({census.basis})",
                    how_to_get_it="compare places inside the whole area with `rank_cells` or `area_data`, "
                    "or cut it with `combine`",
                )
            )
        notes = ["cells carry no travel time — a study region, not a catchment"]
        if census and people is not None:
            notes.insert(
                0,
                f"population: {people:,} {census.basis} — the figure to cite, counted over "
                "the stored cells (as `area_data` does)",
            )
        # The only name containing the one asked for can be another place.
        if division.lower() != found["id"] and not is_named(found, division):
            notes.insert(
                0,
                (
                    f"none of the divisions searched is named {division!r}; {found['name']} is the only "
                    "one whose name contains it. Names are in English where there is one (Munich, not "
                    "München): if this is not the place, call `divisions` with that name"
                ),
            )
        rows = [_row(p) for p in inside or []]
        return Reply(
            DivisionsOutput(
                summary=DivisionsSummary(
                    result="area",
                    country=country,
                    division_id=found["id"],
                    name=found["name"],
                    type=found["type"],
                    cells=len(cells),
                    population=people,
                    population_basis=census.basis if census and people is not None else None,
                ),
                data=rows[:_LISTED] or None,
                ids=DivisionsIds(area_id=area_id),
                basis=Basis(
                    population_basis=census.basis if census and people is not None else None, notes=notes
                ),
                missing=missing,
            ),
            head=[
                f"Area — {md_cell(found['name'])} ({country}): `{area_id}`, {len(cells):,} res-9 cells, "
                f"{found['type']}" + (f", {people:,} people" if people is not None else "") + ".",
                *([f"Its parts, {len(rows):,}, most populous first:"] if rows else []),
            ],
            rows=[_line(r) for r in rows[:_LISTED]],
            then=feed_line(area_id, len(cells), 9),
        )
