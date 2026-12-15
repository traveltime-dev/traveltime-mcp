"""`geocode`: place text to coordinates, one query or a whole file."""

from __future__ import annotations

from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from traveltime_mcp.clients.data_api import DataApiError
from traveltime_mcp.context import AppContext
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.text import md_cell
from traveltime_mcp.engine.geocode import geocode as run_geocode
from traveltime_mcp.errors import InputError
from traveltime_mcp.tools.bulk_geocode import geocode_file
from traveltime_mcp.tools.output import (
    QUERY,
    Missing,
    Reply,
    StrictModel,
    ToolOutput,
    halved_to_fit,
    structured,
)
from traveltime_mcp.tools.points import put_geo


class GeocodeSummary(StrictModel):
    query: str
    queried_as: str | None = Field(
        default=None,
        description="the query actually sent, when it differs: the matches answer this, not `query`",
    )
    by_postcode: bool = Field(
        default=False,
        description="the full address's best match was not in its postcode, so this is the "
        "postcode itself: the point is that postcode, not the street",
    )
    matches: int
    best: str | None = Field(default=None, description="the match stored as `geo_id`")
    country: str | None = Field(
        default=None, description="the served country the match was placed in, when known"
    )
    outside_served: bool = Field(
        default=False, description="the best match is outside every country the Data API serves"
    )
    requests: int = Field(description="geocoding requests made; geocoding is not counted in hits")


class Candidate(StrictModel):
    rank: int = Field(description="0 is the best match, stored as `geo_id`")
    name: str
    postcode: str | None = None
    lat: float
    lng: float


class BulkSummary(StrictModel):
    file: str
    sheet: str | None = None
    rows: int = Field(description="data rows in the file")
    placed: int = Field(description="rows stored as points")
    failed: int = Field(description="rows not placed, listed in `data` with why")
    to_check: int = Field(default=0, description="rows placed but worth checking; the notes say why")
    by_match: dict[str, int] = Field(
        description="points by how they were placed: coordinates (from the file), address, "
        "postcode, postcode_fallback (an address that matched outside its own postcode, "
        "placed at the postcode) or postcode_district (a whole district such as SW1A: rough)"
    )
    geocoder_requests: int = Field(description="geocoder queries; geocoding is not counted in hits")
    seconds: float


class FailedRow(StrictModel):
    row: int | None = Field(
        default=None, description="the row number as the spreadsheet shows it (header = 1)"
    )
    input: str | None = Field(default=None, description="what was looked up")
    reason: str


class GeocodeIds(StrictModel):
    geo_id: str | None = Field(default=None, description="a query's best match")
    points_id: str | None = Field(default=None, description="a file's points")


class GeocodeOutput(ToolOutput):
    summary: GeocodeSummary | BulkSummary | None = None
    data: list[Candidate] | list[FailedRow] | None = Field(
        default=None, description="a query: the matches, best first; a file: the rows not placed"
    )
    ids: GeocodeIds | None = None


def register(mcp: MCPServer, app: AppContext) -> None:
    @mcp.tool(annotations=QUERY)
    @structured(GeocodeOutput)
    async def geocode(
        query: str | None = None,
        country: Annotated[
            str | None, Field(description="ISO-2 code (`GB`): only matches in this country.")
        ] = None,
        limit: Annotated[int, Field(ge=1, description="Matches returned for a `query`, best first.")] = 6,
        file: Annotated[
            str | None,
            Field(
                description="Instead of `query`: a CSV or Excel file on this machine whose rows have "
                "a postcode or address. Rows with coordinates keep them; the rest are geocoded, one "
                "query per distinct postcode or address. A UK postcode or district is accepted only "
                "when the match lies in it, and an address matched outside its own postcode is "
                "placed at the postcode when that is found."
            ),
        ] = None,
        sheet: Annotated[str | None, Field(description="With `file`: which Excel sheet.")] = None,
        columns: Annotated[
            dict[str, str] | None,
            Field(description='With `file`: fields mapped to headers, e.g. `{"postcode": "Post Code"}`.'),
        ] = None,
    ) -> Reply:
        """Place name, address or postcode to coordinates, or a whole file of
        them. For a named venue, shopping centre, landmark or chain branch use
        `pois` with `query` instead.

        Stores the best match as a `geo_id`; a file's points as a `points_id`,
        each keeping its row number, the file's `id` column and how it was
        placed (`match`). Rows that failed come back with why.
        """
        country = country.upper() if country else None
        if file is not None:
            return await _geocode_file(app, {"file": file, "sheet": sheet, "columns": columns}, country)
        if not query or not query.strip():
            raise InputError("Pass `query` (a place or address), or `file` for a file of them.")
        found = await run_geocode(app.traveltime(), query, country=country, limit=limit)
        output = GeocodeOutput(
            summary=GeocodeSummary(query=query, matches=len(found.matches), requests=found.requests)
        )
        reply = Reply(output, [])
        reply.basis.notes.append(f"{found.requests} geocoding request(s); geocoding is not counted in hits")
        if not found.matches:
            reply.head.append(
                f"No geocoding matches for {query!r}. Try a shorter `query` (just the town or "
                'postcode, e.g. "SW1A 2AA")'
                + (
                    ', or pass `country` (e.g. `country="GB"`).'
                    if country is None
                    else ", or check the spelling."
                )
            )
            return reply
        best = found.matches[0]
        placed = country
        outside = False
        if placed is None:
            try:
                placed = await app.countries.at(app.data_api(), best.lat, best.lng)
                outside = placed is None
            except DataApiError:
                pass  # unknown, not outside: the tool that reads the point asks again
        geo_id = put_geo(app.store, Point(lat=best.lat, lng=best.lng, name=best.name), country=placed)
        output.summary = GeocodeSummary(
            query=query,
            queried_as=found.queried_as if found.rewritten else None,
            by_postcode=found.by_postcode,
            matches=len(found.matches),
            best=best.name,
            country=placed,
            outside_served=outside,
            requests=found.requests,
        )
        output.data = [
            Candidate(rank=i, name=m.name, postcode=m.postcode, lat=m.lat, lng=m.lng)
            for i, m in enumerate(found.matches)
        ]
        output.ids = GeocodeIds(geo_id=geo_id)
        if outside:
            output.missing.append(
                Missing(
                    what="population, POI and transit data",
                    why="this point is outside every country the Data API serves; travel times "
                    "from it still work",
                    how_to_get_it="pass `country` if the point is in a served one (`coverage://countries`)",
                )
            )
        reply.head.append(f"Geocode {query!r}: {md_cell(best.name)} ({best.lat:.5f}, {best.lng:.5f})")
        if found.rewritten:
            reply.head.append(f"Queried as {found.queried_as!r}: the matches are for that, not {query!r}.")
        if found.by_postcode:
            reply.head.append(
                "The full address's best match was not in its postcode, so this is the postcode "
                "itself: the point is that postcode, not the street."
            )
        reply.head += ["| # | Name | Postcode | Lat | Lng |", "|---|------|----------|-----|-----|"]
        reply.rows = [
            f"| {i} | {md_cell(m.name)} | {md_cell(m.postcode) if m.postcode else '—'} "
            f"| {m.lat:.5f} | {m.lng:.5f} |"
            for i, m in enumerate(found.matches)
        ]
        return reply


async def _geocode_file(app: AppContext, item: dict[str, Any], country: str | None) -> Reply:
    tt = app.traveltime() if app.config.has_traveltime else None
    result = await geocode_file(app.store, tt, item, country=country)
    read = result.read
    if not result.points and not result.unplaced:
        raise InputError(f"{read.name} has no data rows.")
    placed, failed = len(result.points), len(result.unplaced)
    shown = halved_to_fit(result.unplaced)
    cut = len(shown) < failed
    how = ", ".join(f"{n:,} by {k.replace('_', ' ')}" for k, n in result.by_match.items())
    output = GeocodeOutput(
        summary=BulkSummary(
            file=read.name,
            sheet=read.sheet,
            rows=read.rows,
            placed=placed,
            failed=failed,
            to_check=len(result.to_check),
            by_match=result.by_match,
            geocoder_requests=result.geocoder_requests,
            seconds=result.seconds,
        ),
        data=[FailedRow.model_validate(u, from_attributes=True) for u in shown] or None,
        ids=GeocodeIds(points_id=result.points_id) if result.points_id else None,
    )
    if failed:
        output.missing.append(
            Missing(
                what=f"{failed:,} of {read.rows:,} rows of {read.name}",
                why=f"not placed: the first {len(shown):,} are listed with their reason"
                if cut
                else "not placed: each is listed with its reason",
                how_to_get_it="correct them in the file (a full postcode, or a fuller address) and "
                "geocode it again",
            )
        )
    exported = f"; an xlsx `export` of `{result.points_id}` lists them all" if result.points_id else ""
    reply = Reply(
        output,
        [
            f"Geocoded {read.name}: {placed:,} of {read.rows:,} rows placed"
            + (f" ({how})" if how else "")
            + (f", {len(result.to_check):,} to check" if result.to_check else "")
            + f", in {result.seconds:g} s."
        ],
        rows=[
            f"row {u.row}: " + (f"{md_cell(u.input)} — " if u.input else "") + u.reason
            for u in result.unplaced
        ],
        more=lambda n: f"… {n:,} more rows not placed{exported}",
        then='Pass `{"points_id": …}` in any tool\'s point list.' if result.points_id else None,
    )
    reply.basis.notes += [
        f"columns {', '.join(f'{k}←{h!r}' for k, h in read.columns.items())}",
        "a postcode match is the geocoder's point for the postcode, not the address",
        f"{result.geocoder_requests} geocoding request(s); geocoding is not counted in hits",
        *result.notes,
    ]
    if "id" not in read.columns:
        reply.basis.notes.append(
            "no id column, so each point's id is its row number (row_2 is the first data row)"
        )
    return reply
