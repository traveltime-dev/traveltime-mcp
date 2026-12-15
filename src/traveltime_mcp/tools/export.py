"""`export`: list this run's stored results, view one as a table, or write it
as CSV, an Excel workbook or GeoJSON to the run's exports/ directory. Other
tools write a result too big to return inline straight away (`export_if_large`)."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from traveltime_mcp.clients.data_api import DEMOGRAPHIC_FIELDS, Census, DataApiError, population_basis
from traveltime_mcp.context import AppContext
from traveltime_mcp.engine.place_names import MAX_NAMED
from traveltime_mcp.errors import InputError
from traveltime_mcp.render.spreadsheet import Sheet, formula_safe, write_xlsx
from traveltime_mcp.results.records import Area, Feature, Record, Scalar, Table
from traveltime_mcp.results.store import Stored
from traveltime_mcp.tools.output import (
    WRITES_FILES,
    Basis,
    DataFile,
    Missing,
    Reply,
    StrictModel,
    ToolOutput,
    fits_inline,
    halved_to_fit,
    structured,
)

Format = Literal["csv", "xlsx", "geojson"]


class ExportSummary(StrictModel):
    mode: Literal["list", "view", "export"]
    result_id: str | None = None
    kind: str | None = None
    label: str | None = Field(default=None, description="the stored result's own summary")
    facts: list[str] | None = Field(
        default=None, description="view: the result's headline figures and caveats"
    )
    results: int | None = Field(default=None, description="list: stored results this session")
    rows: int | None = Field(default=None, description="rows the result holds")
    rows_inline: int | None = Field(default=None, description="rows returned in `data`")
    next_offset: int | None = Field(
        default=None,
        description="the `offset` that returns the next rows (of `table_id` when a write gives "
        "one); absent on the last",
    )
    format: Format | None = None
    columns: list[str] | None = None
    sheets: list[str] | None = Field(default=None, description="xlsx: each sheet written and what it holds")
    session_hits: int | None = Field(default=None, description="TravelTime hits this session")


class ExportIds(StrictModel):
    result_id: str | None = None
    table_id: str | None = Field(default=None, description="export: the rows written, stored to page through")
    file: str | None = Field(default=None, description="export: the file written")


class ExportOutput(ToolOutput):
    summary: ExportSummary | None = None
    data: list[dict[str, Any]] | None = Field(
        default=None,
        description="list: the stored results; view: the result's rows as its CSV export "
        "would hold them; export: the rows written (no geometry; a GeoJSON's cells without "
        "its pins); up to `limit` and the inline size",
    )
    ids: ExportIds | None = None


def session_lines(app: AppContext) -> list[str]:
    """The hits used, then this run's stored results, newest first: `export`
    without a `result_id`, and `results://session`."""
    stored = app.store.list_session()
    hits = f"TravelTime hits this session: {app.session_hits()}."
    head = f"Session results: {len(stored)}, newest first." if stored else "No stored results yet."
    return [f"{head} {hits}", *(f"- `{s.id}` ({s.record.kind}): {s.summary}" for s in stored)]


def _inline(header: list[str], rows: list[list[Any]], limit: int, offset: int = 0) -> list[dict[str, Any]]:
    """`limit` rows from `offset` as records, halved until they fit inline."""
    return halved_to_fit([dict(zip(header, r, strict=True)) for r in rows[offset : offset + limit]])


def _page(offset: int, shown: int, total: int, again: str = "call again") -> tuple[int | None, str | None]:
    """The next page's offset, and the line saying which rows `data` holds."""
    end = offset + shown
    if offset == 0 and end >= total:
        return None, None
    # A row too big to return inline is stepped over, not repeated.
    step = max(end, offset + 1)
    nxt = step if step < total else None
    held = (
        f"`data` holds rows {offset + 1:,}–{end:,} of {total:,}"
        if shown
        else f"No rows inline from offset {offset:,} of {total:,}"
    )
    return nxt, held + (f"; {again} with offset={nxt} for the next." if nxt else ".")


def _fits(sheet: Sheet) -> bool:
    """Whether every row fits inline, measured on a sample first, so 100,000
    cells are not serialised whole to find out."""
    sample = [dict(zip(sheet.header, r, strict=True)) for r in sheet.rows[:500]]
    if not fits_inline(sample):
        return False
    return len(sheet.rows) <= len(sample) or fits_inline(
        [dict(zip(sheet.header, r, strict=True)) for r in sheet.rows]
    )


# Each cell's environment reading as a column: (layer block, field).
_ENVIRONMENT_COLUMNS = {
    "road_noise_lden_db": ("noise", "road_lden_db"),
    "max_noise_lden_db": ("noise", "max_lden_db"),
    "no2_ugm3": ("air_quality", "no2_ugm3"),
    "pm25_ugm3": ("air_quality", "pm25_ugm3"),
    "flood_zone": ("flood", "zone"),
    "gigabit_share": ("broadband", "gigabit_share"),
    "crime_per_1000": ("crime", "per_1000"),
}


def _mean_decile(deprivation: Any) -> float | None:
    """The population-weighted mean decile (1 = most deprived) when one
    nation's index measured the cell: the national indices never mix."""
    nations = list(((deprivation or {}).get("by_nation") or {}).values())
    if len(nations) != 1:
        return None
    shares = nations[0].get("population_share_by_decile") or {}
    weight = sum(shares.values())
    return sum(int(d) * s for d, s in shares.items()) / weight if weight else None


def _rounded(value: Any) -> Any:
    return round(value, 2) if isinstance(value, float) else value


@dataclass
class _CellJoin:
    """Columns an area's export adds to each cell's row from the Data API:
    blank where it has no figure for the cell."""

    columns: list[str] = field(default_factory=list)
    by_cell: dict[str, dict[str, Scalar]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    missing: list[Missing] = field(default_factory=list)
    census_source: str | None = None

    def add(self, values: dict[str, dict[str, Scalar]], columns: list[str], note: str) -> bool:
        """Adds the `columns` any cell has a figure for; False when none has."""
        kept = [c for c in columns if any(v.get(c) is not None for v in values.values())]
        if not kept:
            return False
        self.columns += kept
        for h, v in values.items():
            self.by_cell.setdefault(h, {}).update({c: v.get(c) for c in kept})
        self.notes.append(note)
        return True

    def values(self, cell: Any) -> list[Scalar]:
        at = self.by_cell.get(cell, {})
        return [at.get(c) for c in self.columns]


async def _cell_join(app: AppContext, record: Record) -> _CellJoin:
    """For an area: census residents where its own per-cell figure isn't the
    census, census shares where its population was read, environment
    readings where `area_data` read them."""
    join = _CellJoin()
    if not isinstance(record, Area) or not record.cells:
        return join
    want_residents = record.cell_population_measure != "residents"
    want_shares = record.census is not None
    census = "census residents per cell" if want_residents else "census shares per cell"
    if not record.country:
        if want_residents or want_shares:
            join.missing.append(Missing(what=census, why="the area was stored without a country"))
        return join
    cells = list(record.cells)
    if want_residents or want_shares:
        try:
            got: dict[str, Census] = await app.data_api().population_cells(cells, country=record.country)
        except DataApiError as exc:
            join.missing.append(Missing(what=census, why=str(exc)))
        else:
            source = population_basis("residents", (c.census_source for c in got.values() if c.census_source))
            added = want_residents and join.add(
                {h: {"residents": c.residents} for h, c in got.items()},
                ["residents"],
                f"`residents` is each cell's {source}; blank where the census has no figure",
            )
            if added:
                join.census_source = source
            if want_shares:
                currency = next((c.income_currency for c in got.values() if c.income_currency), None)
                shares: dict[str, dict[str, Scalar]] = {
                    h: {k: getattr(c, k) for k in DEMOGRAPHIC_FIELDS} for h, c in got.items()
                }
                added = (
                    join.add(
                        shares,
                        list(DEMOGRAPHIC_FIELDS),
                        "`_share` columns are each cell's census shares as fractions (0–1), from the "
                        "census area it lies in"
                        + (f"; incomes in {currency}" if currency else "")
                        + "; blank where the census has no figure",
                    )
                    or added
                )
            if not added:
                join.missing.append(
                    Missing(what=census, why=f"the Data API has no census per cell for {record.country}")
                )
    if record.stats is not None and record.stats.environment_read:
        try:
            rows = await app.data_api().environment_cells(cells)
        except DataApiError as exc:
            join.missing.append(Missing(what="environment per cell", why=str(exc)))
        else:
            join.add(
                {
                    row["cell"]: {
                        c: _rounded((row.get(layer) or {}).get(key))
                        for c, (layer, key) in _ENVIRONMENT_COLUMNS.items()
                    }
                    | {"deprivation_decile": _rounded(_mean_decile(row.get("deprivation")))}
                    for row in rows
                },
                [*_ENVIRONMENT_COLUMNS, "deprivation_decile"],
                "environment columns are each cell's own readings (deprivation_decile on its "
                "nation's index, 1 = most deprived); blank where a layer did not assess the "
                "cell, which is not a clean reading",
            )
    return join


# What each exported column holds, for a workbook's `about` sheet.
_UNITS = {
    "seconds": "travel time, seconds; blank where not reachable within the matrix's limit "
    "(`searched_s` where set, else `travel_time_s`)",
    "avg_sec": "average travel time, seconds",
    "travel_time_s": "travel time, seconds",
    "worst_s": "longest journey, seconds",
    "combined_s": "sum of journeys, seconds",
    "mean_s": "average journey, seconds",
    "nearest_seconds": "travel time to the nearest point on the other side, seconds",
    "nearest_minutes": "travel time to the nearest point on the other side, minutes (rounded)",
    "nearest_for": "points on the other side for which this is the nearest",
    "role": "the point's role in its result (facility or candidate, existing or proposed)",
    "searched_s": "how far the matrix searched, seconds; pairs past `travel_time_s` are kept",
    "reached": "points on the other side reached within the matrix's limit (`searched_s` where "
    "set, else `travel_time_s`)",
    "mean_min": "average travel time over the points reached, minutes",
    "median_min": "median travel time over the points reached, minutes",
    "worst_min": "longest travel time over the points reached, minutes",
    "common_mean_min": (
        "average travel time over the other side's points that reach every reached row, minutes"
    ),
    "distance_m": "metres",
    "currency": "the currency the fare columns are in",
    "route": "the journey in a line: each mode or service and its minutes",
    "changes": "changes between public-transport services",
    "lat": "latitude, WGS84 degrees",
    "lng": "longitude, WGS84 degrees",
    "h3": "H3 cell index",
    "population": "people (the Data API's per-cell population)",
    "residents": "people (census residents)",
    "row": "the row number in the file the point was read from (header = row 1)",
    "match": "how the point was placed: coordinates, address, postcode (its centre), "
    "postcode_fallback or postcode_district",
    "id": "the input's own id, or row_<n> when the input had none",
}
_SHEET_MEANS = {
    "sites": "for each site the run considered: whether it was chosen, its kind, and the demand it serves",
    "by origin": "for each origin: its nearest destination and the time, how many destinations "
    "it is nearest for and reaches, its mean, median and worst times, and counts within "
    "15–120 minutes, up to the matrix's limit",
    "by destination": "for each destination: its nearest origin and the time, how many origins "
    "it is nearest for and is reached by, its mean, median and worst times, and counts within "
    "15–120 minutes, up to the matrix's limit",
    "not placed": "the input rows that did not become points, and why",
    "about": "the basis, what is missing, and each column's unit",
}


def _unit(column: str) -> str:
    if column in _UNITS:
        return _UNITS[column]
    if column.startswith("within_"):
        return f"points on the other side within {column.split('_')[1]} minutes"
    if column.startswith("fare_"):
        return f"public-transport fare, {column.removeprefix('fare_')} ticket, in `currency`"
    for suffix in ("_lat", "_lng", "_id"):
        if column.endswith(suffix):
            return _UNITS[suffix[1:]]
    return ""


def _about(stored: Stored, sheets: list[Sheet], basis: Basis, missing: list[Missing]) -> Sheet:
    """What the figures assumed, what is missing, and each column's unit."""
    record = stored.record
    rows: list[list[Scalar]] = [
        ["result_id", stored.id, ""],
        ["kind", record.kind, ""],
        ["summary", stored.summary, ""],
    ]
    rows += [[k, v, _unit(k)] for k, v in record.settings().items() if v is not None]
    rows += [["note", n, ""] for n in basis.notes]
    rows += [["missing", f"{m.what}: {m.why}", m.how_to_get_it or ""] for m in missing]
    for column in dict.fromkeys(c for sh in sheets for c in sh.header):
        own = isinstance(record, Table) and column == "population"
        rows.append(["column", column, "people, on the row's `population_basis`" if own else _unit(column)])
    return Sheet("about", ["field", "value", "meaning"], rows)


@dataclass
class Written:
    """A stored result written to a file, and what went with it."""

    path: Path
    rows: int
    columns: list[str]
    # The rows as written (a GeoJSON's properties, without geometry), for `data`.
    table: list[list[Any]]
    sheets: list[Sheet]
    basis: Basis
    missing: list[Missing]


async def write_export(app: AppContext, stored: Stored, fmt: Format, *, joined: bool = True) -> Written:
    """Write `stored` as `fmt` to the run's exports/ directory. An area gets
    its per-cell census and environment columns when `joined` (a Data API
    request or two)."""
    record = stored.record
    join = await _cell_join(app, record) if joined else _CellJoin()
    sheets: list[Sheet] = []
    features: list[Feature] = []
    if fmt == "geojson":
        found = record.geojson(app.store, stored.summary)
        if found is None:
            raise InputError(f"GeoJSON export not supported for a {record.kind} result.")
        features = found
        for f in features:
            if (h := f["properties"].get("h3")) is not None:
                f["properties"].update(zip(join.columns, join.values(h), strict=True))
        # An area's origin pins and a cell set's anchors are in the file, not among its rows.
        counted = [f for f in features if "h3" in f["properties"]] or features
        columns = sorted({k for f in counted for k in f["properties"]})
        count = len(counted)
        # Only `data` reads these, which never holds 500 rows within the inline size.
        table = [[f["properties"].get(c) for c in columns] for f in counted[:500]]
    else:
        sheet = record.as_sheet(app.store)
        if sheet is None:
            raise InputError(
                f"{fmt.upper()} export not supported for a {record.kind} result; format='geojson' writes it."
            )
        if join.columns:
            sheet = Sheet(
                sheet.name, [*sheet.header, *join.columns], [[*r, *join.values(r[0])] for r in sheet.rows]
            )
        columns, table, count = sheet.header, sheet.rows, len(sheet.rows)
        sheets = [sheet, *record.extra_sheets(app.store)] if fmt == "xlsx" else [sheet]
    notes = list(join.notes)
    if isinstance(record, Area) and record.cell_population is not None:
        notes.insert(
            0,
            f"`population` is each cell's {record.cell_population_basis or 'population'}; "
            "blank where the Data API held no figure",
        )
    basis = Basis(population_basis=join.census_source, notes=notes)
    # A group ref (`cells_…/<name>`) carries the caller's text: it names a file, not a folder.
    name = "".join(c if c.isalnum() or c in "_-" else "_" for c in stored.id)
    app.workspace.exports_dir.mkdir(parents=True, exist_ok=True)
    path = app.workspace.exports_dir / f"{name}.{fmt}"
    if fmt == "geojson":
        # The file carries its own basis, so it reads right apart from the reply.
        path.write_text(
            json.dumps(
                {
                    "type": "FeatureCollection",
                    "features": features,
                    "traveltime_mcp": {
                        "result_id": stored.id,
                        "kind": record.kind,
                        "basis": basis.model_dump(exclude_none=True),
                        "missing": [m.model_dump(exclude_none=True) for m in join.missing],
                    },
                }
            ),
            encoding="utf-8",
        )
    elif fmt == "xlsx":
        sheets.append(_about(stored, sheets, basis, join.missing))
        write_xlsx(path, sheets)
    else:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(columns)
        # A CSV opens in a spreadsheet too.
        writer.writerows([formula_safe(v) for v in row] for row in table)
        path.write_bytes(buf.getvalue().encode())
    return Written(path, count, columns, table, sheets, basis, join.missing)


async def export_if_large(app: AppContext, result_id: str, *, inline: bool | None = None) -> DataFile | None:
    """A result too big to return inline, written straight to a file: its CSV,
    or GeoJSON for a polygon. None when it fits (`inline`, when the tool has
    judged its own rows; else they are measured). No per-cell join, so no
    Data API request: `export` adds those columns."""
    stored = app.store.stored(result_id)
    record = stored.record
    if inline is None:
        sheet = record.as_sheet(app.store)
        inline = _fits(sheet) if sheet is not None else fits_inline(record.geojson(app.store, stored.summary))
    if inline:
        return None
    written = await write_export(app, stored, record.export_format, joined=False)
    return DataFile(str(written.path), tuple(written.columns))


async def _view(app: AppContext, stored: Stored, limit: int, offset: int) -> Reply:
    record = stored.record
    sheet = record.as_sheet(app.store)
    # Past the first page the text table is dropped, so its names are not looked up.
    cells = [] if offset else record.cells_to_name(limit)
    view = record.view(await app.cell_names(cells) if cells else {}, limit)
    facts = view.facts + ([f"place names cover the first {MAX_NAMED} rows"] if len(cells) > MAX_NAMED else [])
    shown = _inline(sheet.header, sheet.rows, limit, offset) if sheet is not None else None
    nxt, paging = _page(offset, len(shown), len(sheet.rows)) if sheet and shown is not None else (None, None)
    output = ExportOutput(
        summary=ExportSummary(
            mode="view",
            result_id=stored.id,
            kind=record.kind,
            label=stored.summary,
            facts=facts,
            rows=len(sheet.rows) if sheet else None,
            rows_inline=len(shown) if shown is not None else None,
            next_offset=nxt,
            columns=sheet.header if sheet else None,
        ),
        data=shown,
        ids=ExportIds(result_id=stored.id),
    )
    if offset:
        return Reply(output, [stored.summary], then=paging)
    return Reply(output, [stored.summary, *facts], view.table, then=paging)


def register(mcp: MCPServer, app: AppContext) -> None:
    @mcp.tool(annotations=WRITES_FILES)
    @structured(ExportOutput)
    async def export(
        result_id: str | None = None,
        format: Annotated[
            Format | None,
            Field(
                description=(
                    "A `shape_…` id (an `isochrone` polygon) exports only as GeoJSON; an `area_…` id "
                    "(a catchment's cells) exports as any format. `xlsx` adds a summary where the "
                    "kind has one (a matrix: nearest destination per origin) and an `about` sheet "
                    "with the basis and units. For a person opening it in Excel, use `xlsx`: Excel "
                    "can misread accented letters in a CSV it opens. CSV suits scripts and data tools."
                )
            ),
        ] = None,
        limit: Annotated[
            int,
            Field(
                ge=1,
                description=("Rows shown: in the list, the table view or after a write (the file is whole)."),
            ),
        ] = 50,
        offset: Annotated[
            int,
            Field(
                ge=0,
                description=(
                    "With a `result_id` and no `format`: the row to start from, to page through a "
                    "big result; the reply gives the next page's offset."
                ),
            ),
        ] = 0,
    ) -> Reply:
        """List, view or export stored results. With no `result_id`: this
        run's stored results, newest first, and the TravelTime hits used this
        session. With one: a compact table, or with `format` the whole result
        written to the run's exports/ directory, returning the file path; an
        area's file adds each cell's census and environment readings, and
        rows the table view can't page are stored as a `table_id`.
        Exports keep input ids (a file's id column, or `row_<n>`), so rows
        join back onto the user's own sheet.
        """
        if result_id is None:
            session = app.store.list_session()
            head, *rows = session_lines(app)
            listed = _inline(
                ["id", "kind", "summary"], [[s.id, s.record.kind, s.summary] for s in session], limit
            )
            return Reply(
                ExportOutput(
                    summary=ExportSummary(
                        mode="list",
                        results=len(session),
                        rows_inline=len(listed),
                        session_hits=app.session_hits(),
                    ),
                    data=listed,
                ),
                [head],
                rows[:limit],
            )

        stored = app.store.stored(result_id)
        if format is None:
            return await _view(app, stored, limit, offset)

        written = await write_export(app, stored, format)
        shown = _inline(written.columns, written.table, limit)
        nxt, paging, table_id = None, None, None
        # A GeoJSON's inline rows are only its first, so it offers no page.
        if format != "geojson" and len(shown) < written.rows:
            again = "call again without `format`"
            sheet = stored.record.as_sheet(app.store)
            if sheet is None or written.columns != sheet.header:
                # Rows the view can't rebuild (a per-cell join) are stored to
                # page through, so the file is not rewritten per page.
                table_id = app.store.put(
                    Table(header=tuple(written.columns), rows=tuple(map(tuple, written.table))),
                    "; ".join([f"`{stored.id}` as written to {format}", *written.basis.notes]),
                )
                again = f"call `export` on `{table_id}`"
            nxt, paging = _page(0, len(shown), written.rows, again)
        sheets = (
            [
                f"{sh.name}: " + _SHEET_MEANS.get(sh.name, f"the result's {len(sh.rows):,} rows")
                for sh in written.sheets
            ]
            if format == "xlsx"
            else None
        )
        output = ExportOutput(
            summary=ExportSummary(
                mode="export",
                result_id=stored.id,
                kind=stored.record.kind,
                label=stored.summary,
                rows=written.rows,
                rows_inline=len(shown),
                next_offset=nxt,
                format=format,
                columns=written.columns,
                sheets=sheets,
            ),
            data=shown,
            ids=ExportIds(result_id=stored.id, table_id=table_id, file=str(written.path)),
            basis=written.basis,
            missing=written.missing,
        )
        return Reply(
            output,
            [
                f"Wrote {format} to `{written.path}`: {written.rows:,} rows, columns "
                f"{', '.join(written.columns)}.",
                *(f"sheet {s}" for s in sheets or []),
            ],
            then=paging,
        )
