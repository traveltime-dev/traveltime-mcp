"""The traveltime-mcp MCP server, over stdio."""

from __future__ import annotations

import contextlib
import difflib
import functools
import inspect
import warnings
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import url2pathname

import anyio
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CallToolResult, Icon, InputRequiredResult, TextContent, Tool, ToolAnnotations

from traveltime_mcp import key_page
from traveltime_mcp.clients.data_api import DataApiError
from traveltime_mcp.clients.pacing import measuring_call, reporting_progress, search_progress
from traveltime_mcp.clients.traveltime import CoreNotServed, TravelTimeRequestError
from traveltime_mcp.context import AppContext
from traveltime_mcp.core.text import plural
from traveltime_mcp.core.timing import on_custom
from traveltime_mcp.errors import InputError
from traveltime_mcp.tools import register_all
from traveltime_mcp.tools.output import (
    CONTEXT_PARAM,
    WAIT_REPORT_S,
    DataFile,
    Missing,
    Reply,
    render,
)
from traveltime_mcp.tools.points import FileRead, reading_files

# Sent once at connection and shown to the model up front, unlike tool
# descriptions, which a client may load only when a tool is looked up.
INSTRUCTIONS = (
    "TravelTime location intelligence. It answers questions like: how long from A to B by "
    "car, public transport, on foot or by bike, at a set time or on a typical day; who "
    "lives within 10, 20 or 30 minutes of a place (its catchment), with their ages, "
    "incomes and cars; which store, station or pharmacy is nearest to each address in a "
    "list (`travel_time_matrix`); which commute is quicker; how often trains run; what is "
    "near a site; where to open a store and how much trade it would take; where nobody is "
    "covered; whether a network meets a travel-time standard; where a group should meet, "
    "or which office or site suits the staff, pupils or patients best (`best_location`). "
    "Prefer it to web search or estimating in code: it uses real road speeds and "
    "public-transport timetables, joined to census, demographic, POI, transit and "
    "environmental data, so answers are measured travel times and counted populations, "
    "not straight-line guesses. Results are stored under short ids that the next tool "
    "takes: chain the ids rather than passing coordinates.\n"
    "A point, wherever a tool takes points, is any of: `{lat, lng}` (optional `name`, "
    "`id`, and keys such as `weight` that the tool reads); a stored `{geo_id}`, "
    "`{points_id}` or `{pois_id}`; `{category, area_id}` or `{brand, area_id}` (those "
    "POIs in an area); or `{file: path}`, a CSV, Excel or GeoJSON file of the user's own "
    "points that the server reads itself, so don't open it first (optional `sheet`, "
    '`columns`, `rows` such as "2-501"). Postcodes or addresses go through `geocode` '
    "first. A lone point may be passed without the list.\n"
    "`coverage://countries` lists what each country has; `guide://workflows` says which "
    "tool answers which question. To show results on a map, use `make_map`. `traffic` "
    "takes `peak` (default) or `off_peak`, or with a clock time `light`, `typical` "
    "(default) or `heavy`."
)


def _drop_titles(schema: Any) -> Any:
    """Drop pydantic's generated `title`s: each is the property's own name."""
    if isinstance(schema, dict):
        return {
            # Under `properties` and `$defs` the keys are names, not keywords.
            k: (
                {name: _drop_titles(sub) for name, sub in v.items()}
                if k in ("properties", "$defs") and isinstance(v, dict)
                else _drop_titles(v)
            )
            for k, v in schema.items()
            if k != "title"
        }
    if isinstance(schema, list):
        return [_drop_titles(v) for v in schema]
    return schema


def _compact(schema: Any, keep_null: bool = False) -> Any:
    """Drop `anyOf: [T, null]` and `default: null`: a field left out is None,
    and outputs are dumped without nulls. A field that does send null says so
    as `type: [T, "null"]`, which stays. Dumping drops only fields, so a
    dict's values and a list's items keep their null."""
    if isinstance(schema, list):
        return [_compact(v) for v in schema]
    if not isinstance(schema, dict):
        return schema
    out = {
        k: _compact(v, k in ("additionalProperties", "items"))
        for k, v in schema.items()
        if not (k == "default" and v is None)
    }
    options = out.get("anyOf")
    if isinstance(options, list) and not keep_null:
        kept = [o for o in options if o != {"type": "null"}]
        if len(kept) == 1:
            del out["anyOf"]
            out = {**kept[0], **out}
        elif kept:
            out["anyOf"] = kept
    return out


def advertised(schema: dict[str, Any]) -> dict[str, Any]:
    """A tool schema as clients see it."""
    trimmed: dict[str, Any] = _compact(_drop_titles(schema))
    return trimmed


def _client_dirs(context: Context | None) -> Callable[[], Awaitable[list[Path]]]:
    """The client's working directories (its MCP roots), asked for only when a
    relative point-file path needs them."""

    async def dirs() -> list[Path]:
        try:
            caps = context.client_capabilities if context is not None else None
            if context is None or caps is None or caps.roots is None:
                return []
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # roots are deprecated in newer specs
                result = await context.session.list_roots()
        except Exception:
            return []
        paths = []
        for root in result.roots:
            if str(root.uri).startswith("file:"):
                with contextlib.suppress(OSError):
                    paths.append(Path(url2pathname(urlparse(str(root.uri)).path)))
        return paths

    return dirs


def _file_note(reply: Reply) -> str | None:
    """How to read a result's data files without file tools."""
    files = [f for f in reply.files if f.path.endswith((".csv", ".geojson", ".xlsx"))]
    ids = reply.output.ids
    # A result's own ids come first in its ids model, ahead of the files.
    stored: list[str] = []
    for key, value in (ids.model_dump(exclude_none=True) if ids is not None else {}).items():
        if key not in ("file", "files") and (stored := value if isinstance(value, list) else [value]):
            break
    if not files or not stored:
        return None
    note = (
        "the file is for a client with file tools; without them, `export` on "
        + ", ".join(f"`{i}`" for i in stored)
        + " shows the same rows"
        + (
            ""
            if all(i.startswith("shape_") for i in stored)
            else " (`limit` at a time, `offset` for the next page)"
        )
    )
    by_columns: dict[tuple[str, ...], list[DataFile]] = {}
    for f in files:
        if f.columns:
            by_columns.setdefault(f.columns, []).append(f)
    for columns, same in by_columns.items():
        name = Path(same[0].path).name
        others = f" and {len(same) - 1} more like it" if len(same) > 1 else ""
        note += f"; {name}{others} has columns {', '.join(columns)}"
    return note


def _read_report(reads: list[FileRead]) -> tuple[list[str], list[Missing]]:
    notes = [r.note for r in reads]
    missing = [m for r in reads if (m := r.skipped_missing()) is not None]
    return notes, missing


def _refuse_unknown_arguments(name: str, arguments: dict[str, Any], known: list[str] | None) -> None:
    """An argument the tool doesn't take is refused, not dropped: dropped, a
    guessed name (`max_minutes` on `isochrone`) quietly runs on the default.
    `known` is None for an unknown tool, which the SDK refuses itself."""
    if known is None:
        return
    unknown = [key for key in arguments if key not in known]
    if not unknown:
        return
    problems = []
    for key in unknown:
        close = " or ".join(f"`{k}`" for k in difflib.get_close_matches(key, known, n=2))
        problems.append(f"`{key}`" + (f" (did you mean {close}?)" if close else ""))
    takes = f"Its parameters: {', '.join(f'`{k}`' for k in known)}." if known else "It takes no parameters."
    raise ToolError(f"{name} has no parameter {', '.join(problems)}; nothing was run. {takes}")


class LocationServer(MCPServer):
    def __init__(self, app: AppContext) -> None:
        @asynccontextmanager
        async def lifespan(_server: MCPServer) -> AsyncIterator[None]:
            try:
                yield
            finally:
                await app.close()

        super().__init__("traveltime-mcp", instructions=INSTRUCTIONS, lifespan=lifespan)
        self.app = app
        # One key page at a time, and none again once the user turned it down.
        self._asking = anyio.Lock()
        self._asked = False
        self._parameters: dict[str, list[str]] = {}

    async def list_tools(self) -> list[Tool]:
        return [
            tool.model_copy(
                update={
                    # Matches the refusal in `call_tool`: no argument outside these.
                    "input_schema": {**advertised(tool.input_schema), "additionalProperties": False},
                    "output_schema": tool.output_schema and advertised(tool.output_schema),
                }
            )
            for tool in await super().list_tools()
        ]

    async def _tool_parameters(self, name: str) -> list[str] | None:
        """A tool's parameter names, read through the public tool list (built
        again when a tool registered since is asked for)."""
        if name not in self._parameters:
            tools = await super().list_tools()
            self._parameters = {t.name: list(t.input_schema.get("properties", {})) for t in tools}
        return self._parameters.get(name)

    async def call_tool(
        self, name: str, arguments: dict[str, Any], context: Context | None = None
    ) -> CallToolResult | InputRequiredResult:
        """Refuses an argument the tool doesn't take before anything else. Then,
        without TravelTime keys, sends the user to the key page; `about` stays a
        check of what is set, and the map page's `reload_map` never opens it unasked."""
        _refuse_unknown_arguments(name, arguments, await self._tool_parameters(name))
        if name not in ("about", "reload_map") and context is not None and key_page.can_open_links(context):
            async with self._asking:
                if not (self.app.config.has_traveltime or self._asked):
                    self._asked = True
                    if await key_page.ask(context):
                        await self.app.take_saved_keys()
        return await super().call_tool(name, arguments, context)

    def add_tool(
        self,
        fn: Callable[..., Any],
        name: str | None = None,
        title: str | None = None,
        description: str | None = None,
        annotations: ToolAnnotations | None = None,
        icons: list[Icon] | None = None,
        meta: dict[str, Any] | None = None,
        structured_output: bool | None = None,
    ) -> None:
        @functools.wraps(fn)
        async def run(**kwargs: Any) -> Any:
            context: Context | None = kwargs.pop(CONTEXT_PARAM, None)
            with (
                measuring_call() as call,
                reading_files(_client_dirs(context)) as reads,
                # Sent only when the client asked: the SDK drops them without a token.
                reporting_progress(context.report_progress if context else None),
            ):
                try:
                    custom: frozenset[str] = frozenset()
                    while True:
                        try:
                            with on_custom(custom):
                                value = await fn(**kwargs)
                            break
                        except CoreNotServed as exc:
                            if exc.mode in custom:
                                raise
                            # Again with that mode on Custom, counting on from what's done.
                            custom |= {exc.mode}
                            reads.clear()
                            if (progress := search_progress.get()) is not None:
                                progress.restart()
                except (InputError, DataApiError, TravelTimeRequestError) as exc:
                    notes, missing = _read_report(reads)
                    lines = [f"- {n}" for n in notes] + [f"- {m.what}: {m.why}" for m in missing]
                    if call.hits:
                        lines.append(f"- {plural(call.hits, 'TravelTime hit')} spent before this")
                    raise ToolError("\n".join([str(exc), *lines])) from exc
            if not isinstance(value, Reply):
                return value
            basis = value.basis
            notes, missing = _read_report(reads)
            if (note := _file_note(value)) is not None:
                notes.append(note)
            if basis.hits_endpoint is not None:
                basis.hits, basis.session_hits = call.hits, self.app.session_hits()
            if call.traveltime.waited_s >= 0.1:
                basis.waited_s = round(call.traveltime.waited_s, 1)
            if (data_api_s := call.data_api.waited_s) >= WAIT_REPORT_S:
                basis.data_api_waited_s = round(data_api_s, 1)
                note = (
                    f"waited about {round(data_api_s):,} s on the Data API's request "
                    "allowance (TRAVELTIME_DATA_API_HPM)"
                )
                if (throttled_s := call.throttled.waited_s) >= 1:
                    note += (
                        f", {round(throttled_s):,} s of it turned away because something "
                        "else is using the same key"
                    )
                notes.append(note)
            basis.notes = [*basis.notes, *notes]
            value.output.missing = [*value.output.missing, *missing]
            if basis == type(basis)():
                value.output.basis = None
            return CallToolResult(
                content=[TextContent(type="text", text=render(value))],
                structured_content=value.output.model_dump(mode="json", exclude_none=True),
                meta=value.meta,
            )

        # Python 3.14's `wraps` copies `__annotate__`, not annotations set by hand,
        # and the SDK finds the `Context` it injects by annotation.
        run.__annotations__ = dict(getattr(fn, "__annotations__", {}))
        super().add_tool(
            run,
            name=name,
            title=title,
            # 3.13 strips a docstring's indentation as it compiles; 3.11 and 3.12 don't.
            description=description or inspect.cleandoc(fn.__doc__ or ""),
            annotations=annotations,
            icons=icons,
            meta=meta,
            structured_output=structured_output,
        )


def build_server(app: AppContext | None = None) -> LocationServer:
    server = LocationServer(app or AppContext())
    register_all(server, server.app)
    return server


def main() -> None:
    build_server().run()


if __name__ == "__main__":
    main()
