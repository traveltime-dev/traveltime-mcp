"""`combine`: union, intersection and difference over stored areas."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Annotated

import h3
from mcp.server.mcpserver import MCPServer
from pydantic import Field

from traveltime_mcp.clients.data_api import (
    ENVIRONMENT_MAX_CELLS,
    MAX_CELLS_PER_REQUEST,
    MAX_FETCH_CELLS,
    POPULATION_RESOLUTION,
    places_max_cells,
    population_max_cells,
    rank_max_cells,
)
from traveltime_mcp.context import AppContext
from traveltime_mcp.core.area_sets import MAX_CELLS, Operation
from traveltime_mcp.core.resolution import cell_size
from traveltime_mcp.core.shapes import TooManyCells, polygon_cells, read_boundary
from traveltime_mcp.engine.area_stats import RES_NINE_LAYERS
from traveltime_mcp.engine.combine import combine as combine_areas
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import Area, Cells, Group, Table
from traveltime_mcp.results.store import ResultStore
from traveltime_mcp.tools.output import QUERY, Basis, Missing, Reply, StrictModel, ToolOutput, structured
from traveltime_mcp.tools.points import resolve_path

# Labels the map and `export` read as their own: travel times, shares, scores,
# site counts, and the columns a cell's row already has.
_RESERVED_LABELS = {"seconds", "share", "score", "sites", "group", "group_id", "h3"}


def area_refs(store: ResultStore, ids: list[str]) -> list[str]:
    """`ids` with each `table_` id replaced by the areas in its `area_id`
    column, so an `isochrone` run's table stands for its rings."""
    refs: list[str] = []
    for ref in ids:
        if not ref.startswith("table_"):
            refs.append(ref)
        elif (listed := store.require(ref, Table).area_ids()) is None:
            raise InputError(f"`{ref}` lists no areas: pass the `area_…` ids themselves.")
        else:
            refs += listed
    return refs


def feed_line(area_id: str, count: int, resolution: int) -> str:
    """The tools that take an area this size and grid, and what to do for the rest."""
    if count > MAX_FETCH_CELLS:
        return (
            f"Feed `{area_id}` to `make_map` or `export`. At {count:,} cells it is past the "
            f"{MAX_FETCH_CELLS:,} a data read (`area_data`, `pois`) fetches for: intersect it with a "
            "smaller area — a `divisions` part of it — to read data over it."
        )
    rank_max = min(MAX_CELLS_PER_REQUEST, rank_max_cells(resolution))
    tools = ["area_data", "pois", *(["rank_cells"] if count <= rank_max else []), "make_map"]
    line = (
        f"Feed `{area_id}` to " + ", ".join(f"`{t}`" for t in tools[:-1]) + f" or `{tools[-1]}`. In "
        "a point list, `{category, area_id}` or `{brand, area_id}` takes its POIs."
    )
    over = []
    if count > rank_max:
        over.append(f"`rank_cells` ({rank_max:,})")
    if resolution == POPULATION_RESOLUTION and count > ENVIRONMENT_MAX_CELLS:
        over.append(f"`area_data`'s environment layers ({ENVIRONMENT_MAX_CELLS:,})")
    if count > population_max_cells(resolution):
        over.append(f"`area_data`'s population ({population_max_cells(resolution):,})")
    if count > places_max_cells(resolution):
        over.append(f"`pois` and brand counts ({places_max_cells(resolution):,})")
    if over:
        line += (
            f" It is past the cells {' and '.join(over)} take at once: intersect it with a smaller "
            "area — a `divisions` part of it — for those."
        )
    if resolution != POPULATION_RESOLUTION:
        line += (
            f" At resolution {resolution}, {RES_NINE_LAYERS} need resolution {POPULATION_RESOLUTION}: "
            f"intersect it with a `divisions` area, which is stored at {POPULATION_RESOLUTION}, for those."
        )
    return line


class CombineSummary(StrictModel):
    operation: Operation
    description: str = Field(description="the operands as combined, or the cell count passed in")
    country: str | None = None
    cells: int
    resolution: int
    cell_size: str
    timed: bool = Field(description="false for a study region: no cell has a travel time")
    untimed_cells: int = Field(description="cells with no travel time")
    empty_operands: list[str] | None = Field(
        default=None, description="operands that held no cells, counted as the empty set"
    )
    refined: list[str] | None = Field(
        default=None, description="operands refined to `resolution`; children inherit the value"
    )
    cells_with_population_rows: int | None = Field(
        default=None, description="cells whose per-cell population carried over"
    )
    feed: str = Field(description="the tools that take the result, and what to do past their limits")


class CombineIds(StrictModel):
    area_id: str


class CombineOutput(ToolOutput):
    summary: CombineSummary | None = None
    ids: CombineIds | None = None


def _check_cells(cells: list[str]) -> None:
    bad = [c for c in cells if not h3.is_valid_cell(c)]
    if bad:
        raise InputError(f"`cells` holds {len(bad):,} invalid H3 id(s), e.g. {bad[0]!r}.")
    if len(found := {h3.get_resolution(c) for c in cells}) > 1:
        raise InputError(
            f"`cells` mixes resolutions {', '.join(map(str, sorted(found)))}; pass one resolution."
        )


async def _file_cells(file: str) -> tuple[list[str], str, str]:
    """A GeoJSON file of polygons as res-9 cells, its label and what it held."""
    if Path(file).suffix.lower() not in (".geojson", ".json"):
        raise InputError(
            f"{Path(file).name} is not a .geojson (or .json) file: `file` takes a GeoJSON file of polygons."
        )
    path = await resolve_path(file)
    try:
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InputError(f"{path.name} could not be read as GeoJSON: {exc}.") from None
    boundary = read_boundary(doc, name=path.name)
    try:
        cells = polygon_cells(boundary.geometry, POPULATION_RESOLUTION, max_cells=MAX_CELLS)
    except TooManyCells as exc:
        raise InputError(
            f"{path.name} would be {exc}: pass a smaller file, or a few of its polygons."
        ) from None
    except ValueError as exc:
        raise InputError(f"{path.name}: a polygon could not be filled ({exc}); check its rings.") from None
    if not cells:
        raise InputError(
            f"{path.name} is too small to hold a res-{POPULATION_RESOLUTION} cell centre (cells are "
            "about 0.1 km²): use a bigger polygon."
        )
    held = (
        f"{path.name}: {boundary.polygons:,} polygon(s), on its own {len(cells):,} "
        f"res-{POPULATION_RESOLUTION} cells (centre inside, so the edge is approximate)"
        + (f"; {boundary.skipped:,} other feature(s) skipped" if boundary.skipped else "")
    )
    return cells, f"`{path.name}`", held


# The tool's description: a docstring cannot carry the cap's figure.
_DESCRIPTION = f"""Union, intersect or subtract stored areas into a new `area_id`: a
county from `divisions` minus an `isochrone` is the ground the catchment
doesn't reach; two catchments intersected are the ground both reach. An
`isochrone` `table_id` stands for all its areas. Also turns a cell list
or a GeoJSON trade area into an area. Cells keep their fastest travel
time (a `divisions` area carries none).

A result holds at most {MAX_CELLS:,} cells at the finest operand's resolution.
The tools that read an area take fewer, and the reply names any the
result is past, so this is also the way to cut a large area down to size."""


def register(mcp: MCPServer, app: AppContext) -> None:
    @mcp.tool(annotations=QUERY, description=_DESCRIPTION)
    @structured(CombineOutput)
    async def combine(
        area_ids: list[str] | None = None,
        operation: Annotated[
            Operation, Field(description="`difference` is the first area minus all the others.")
        ] = "union",
        cells: Annotated[
            list[str] | dict[str, float] | None,
            Field(
                description="H3 cell ids taken as one more operand; a `union` of it alone turns a "
                "filtered cell list into an area. Alone, it may map cells to figures (a score), kept "
                "for the map and `export`."
            ),
        ] = None,
        value_label: Annotated[str | None, Field(description="What mapped `cells`' figures are.")] = None,
        name: Annotated[str | None, Field(description="Its name on a map legend.")] = None,
        file: Annotated[
            str | None,
            Field(
                description="A GeoJSON file of polygons (a trade area), read as the res-9 cells whose "
                "centres fall inside. Taken as the last operand."
            ),
        ] = None,
        country: Annotated[
            str | None,
            Field(
                description="ISO-2 code, used only when no operand carries one: a `cells` list or "
                "`file` alone, or areas stored without one."
            ),
        ] = None,
    ) -> Reply:
        ids = area_ids or []
        if operation == "difference" and ids and ids[0].startswith("table_"):
            raise InputError(
                "`difference` subtracts from its first area alone: pass one area first (`union` the "
                "table into one), then what to take away."
            )
        shown = [
            f"`{i}` ({len(area_refs(app.store, [i]))} areas)" if i.startswith("table_") else f"`{i}`"
            for i in ids
        ]
        refs = area_refs(app.store, ids)
        scores = cells if isinstance(cells, dict) and cells else None
        listed = list(cells) if cells else None
        if scores is not None:
            if refs:
                raise InputError(
                    "Figures in `cells` are stored alone: pass them with no `area_ids`, then combine "
                    "that id with other areas."
                )
            if (bad := next((h for h, v in scores.items() if not math.isfinite(v)), None)) is not None:
                raise InputError(f"`cells` gives {bad} the figure {scores[bad]}: pass a finite number.")
            if (value_label or "").lower() in _RESERVED_LABELS:
                raise InputError(
                    f"`value_label` {value_label!r} is a word the map and `export` read as their own: "
                    "name the figure, e.g. 'uncovered residents'."
                )
        cells_label, held = "`cells`", None
        if file is not None:
            if listed:
                raise InputError(
                    "Pass `cells` or `file`, not both: store one as an area first, then combine that "
                    "`area_id`."
                )
            listed, cells_label, held = await _file_cells(file)
        if listed:
            _check_cells(listed)
        areas = [(f"`{ref}`", app.store.require_area(ref)) for ref in refs]
        result = await combine_areas(
            app.data_api(),
            app.countries,
            operation,
            areas,
            cells=listed,
            cells_label=cells_label,
            country=country,
        )
        combined, code = result.combined, result.country
        count = len(combined.cells)
        if len(areas) + bool(listed) == 1:
            description = f"{count:,} cells passed in" if file is None else f"{cells_label} ({count:,} cells)"
        else:
            verb = " minus " if operation == "difference" else f" {operation} "
            description = verb.join([*shown, *([cells_label] if listed else [])])
        description = name or description
        label = description.replace("`", "") + (f" ({code})" if code else "")
        if scores is not None:
            area_id = app.store.put(
                Cells(
                    value_label=value_label or "value",
                    ranked=True,
                    country=code,
                    groups=(Group(id="values", name=description, cells=dict(scores)),),
                ),
                label,
            )
        else:
            area_id = app.store.put(
                Area(
                    cells=combined.cells,
                    country=code,
                    name=name,
                    cell_population=result.cell_population,
                    cell_population_measure=result.cell_population_measure,
                    cell_population_basis=result.cell_population_basis,
                ),
                label,
            )
        notes = [
            f"each cell carries its {value_label or 'value'} as passed; as an area it has no travel time"
            if scores is not None
            else "cells carry no travel time — a study region, not a catchment"
            if not combined.timed
            else "each cell valued by its fastest timed operand"
            + (
                f"; {combined.untimed_cells:,} came only from study regions and have no travel time"
                if combined.untimed_cells
                else ""
            )
        ]
        if held:
            notes.append(held)
        if combined.empty:
            notes.append(f"{', '.join(combined.empty)} held no cells, so counted as the empty set")
        if combined.refined:
            notes.append(
                f"refined to resolution {combined.resolution}: {', '.join(combined.refined)} — each "
                "cell's children inherit its value"
            )
        missing: list[Missing] = []
        if result.stray:
            stray, tested, where = result.stray
            missing.append(
                Missing(
                    what="country",
                    why=f"{stray} holds cells outside {tested} (in {where}), so the result is stored "
                    "without one",
                    how_to_get_it="pass `country` to the tool that reads it, or split it by country",
                )
            )
        elif code is None:
            missing.append(
                Missing(
                    what="country",
                    why="the Data API could not place its cells in a served country (they lie outside "
                    "every one, or the Data API was unavailable), so it is stored without one",
                    how_to_get_it="pass `country` to the tool that reads it",
                )
            )
        elif result.unsure:
            notes.append(
                f"country kept as {code}, though {', '.join(result.unsure)} could not all be placed "
                "(outside every served country, or the Data API was unavailable) — if any of it lies "
                f"outside {code}, those cells read as zeros there"
            )
        if result.cell_population is not None:
            notes.append(
                f"per-cell population carried over for {len(result.cell_population):,} of {count:,} "
                "cells — `export` writes it"
            )
        elif any(area.cell_population is not None for _, area in areas):
            missing.append(
                Missing(
                    what="per-cell population",
                    why="it is read for each new area",
                    how_to_get_it=f"run `area_data` on `{area_id}` for it",
                )
            )
        feed = feed_line(area_id, count, combined.resolution)
        return Reply(
            CombineOutput(
                summary=CombineSummary(
                    operation=operation,
                    description=description,
                    country=code,
                    cells=count,
                    resolution=combined.resolution,
                    cell_size=cell_size(combined.resolution),
                    timed=combined.timed,
                    untimed_cells=combined.untimed_cells,
                    empty_operands=combined.empty or None,
                    refined=combined.refined or None,
                    cells_with_population_rows=len(result.cell_population or {}) or None,
                    feed=feed,
                ),
                ids=CombineIds(area_id=area_id),
                basis=Basis(notes=notes),
                missing=missing,
            ),
            head=[
                f"Combined area — {description}{f' ({code})' if code else ''}: `{area_id}`, {count:,} "
                f"cells at resolution {combined.resolution} ({cell_size(combined.resolution)})."
            ],
            then=feed,
        )
