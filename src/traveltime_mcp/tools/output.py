"""The two channels every tool answers in.

`structuredContent`, validated against the tool's output schema, carries
every figure and caveat: `summary` (headline figures), `data` (small results
inline), `ids` (stored results and files the next tool takes), `basis` (what
the figures assumed) and `missing` (what could not be joined, so a gap never
reads as a zero). The text, at most `MAX_TEXT_LINES`, is for a client that
shows only text: the headline, the small results, the caveats that matter
most, and a last line naming the ids.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Any

from mcp.server.mcpserver import Context
from mcp_types import CallToolResult, ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field

from traveltime_mcp.clients.traveltime import DEFAULT_SNAP_THRESHOLD_M, SCHEDULED_MODES
from traveltime_mcp.core.text import plural
from traveltime_mcp.core.timing import CUSTOM_TRAFFIC, Timing, clock_matters, when_text
from traveltime_mcp.engine.place_names import Places

# Past about 2,000 tokens a result goes by id rather than inline.
INLINE_CHARS = 8000
MAX_TEXT_LINES = 20
# Busiest places named: in the structured result, and in the text.
PLACES_INLINE = 10
PLACES_TEXT = 5
# Ids of the points nothing reaches (or serves) listed inline.
UNREACHED_IDS = 50


def _jsonable(value: Any) -> Any:
    return value.model_dump(exclude_none=True) if isinstance(value, BaseModel) else str(value)


def fits_inline(rows: Any) -> bool:
    """Whether `rows` (JSON, or models as their output dumps them) fit inline."""
    return len(json.dumps(rows, separators=(",", ":"), default=_jsonable)) <= INLINE_CHARS


def halved_to_fit(rows: list[Any]) -> list[Any]:
    while rows and not fits_inline(rows):
        rows = rows[: len(rows) // 2]
    return rows


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PlaceRow(StrictModel):
    place: str = Field(
        description="the place's name, as the reverse geocoder gives it; places named alike merge"
    )
    h3: str = Field(description="its most populous cell, to locate it whatever its name")
    cells: int = Field(description="populated cells in this place's named neighbourhoods")
    people: int = Field(description="people living in those cells; only the largest neighbourhoods are named")


def place_rows(places: Places) -> list[PlaceRow] | None:
    """The `PLACES_INLINE` busiest places anyone lives in."""
    rows = [PlaceRow(place=p.name, h3=p.best, cells=p.cells, people=round(p.total)) for p in places.places]
    return [r for r in rows if r.people > 0][:PLACES_INLINE] or None


class Missing(StrictModel):
    """One figure or layer the answer went without."""

    what: str = Field(description="the figure or layer left out")
    why: str = Field(description="why it could not be joined")
    how_to_get_it: str | None = Field(
        default=None, description="what to change to get it, when anything would"
    )


class Snapping(StrictModel):
    threshold_m: int = Field(description="how far from a point the API looks for a road")
    penalty: bool = Field(description="whether the walk to that road counts against the budget")


class Basis(StrictModel):
    """What a result's figures assumed."""

    mode: str | None = None
    tier: str | None = Field(default=None, description="core or custom endpoint family")
    time: str | None = Field(
        default=None,
        description="core: weekday_morning or off_peak; custom: ISO-8601; none: walking/cycling",
    )
    time_kind: str | None = Field(default=None, description="custom: departure or arrival")
    time_chosen: bool | None = Field(
        default=None, description="custom: the server chose the time (next weekday 08:00 local)"
    )
    range_minutes: int | None = Field(default=None, description="custom public transport window")
    traffic: str | None = None
    walking_minutes: int | None = None
    max_changes: int | None = None
    snapping: Snapping | None = Field(default=None, description="only when not the API's default snap")
    resolution: int | None = Field(default=None, description="H3 resolution searched on")
    population_basis: str | None = None
    hits: int | None = Field(default=None, description="TravelTime hits this call used")
    hits_endpoint: str | None = None
    session_hits: int | None = Field(default=None, description="TravelTime hits this session")
    waited_s: float | None = Field(
        default=None, description="seconds spent waiting on the key's per-minute allowance"
    )
    data_api_waited_s: float | None = Field(
        default=None, description="seconds spent waiting on the Data API's request allowance"
    )
    notes: list[str] = Field(default_factory=list, description="caveats that belong with the figures")


class ToolOutput(StrictModel):
    """The envelope; a tool's own output narrows `summary`, `data` and `ids`."""

    summary: Any = None
    data: Any = None
    ids: Any = None
    basis: Basis | None = None
    missing: list[Missing] = Field(default_factory=list)


@dataclass(frozen=True)
class DataFile:
    """A CSV, XLSX or GeoJSON file a result wrote, and its columns."""

    path: str
    columns: tuple[str, ...] = ()


def _more(n: int) -> str:
    return f"… {n:,} more"


@dataclass
class Reply:
    """What a tool returns: the structured output and the text's parts.

    `head` is always shown; `rows` as room allows, the cut ones counted by
    `more`. Missing figures, the basis and its notes are rendered from
    `output` (`render`), after the rows."""

    output: ToolOutput
    head: list[str]
    rows: list[str] = field(default_factory=list)
    more: Callable[[int], str] = _more
    then: str | None = None
    files: list[DataFile] = field(default_factory=list)
    # The result's `_meta`: for a client's UI, never the model.
    meta: dict[str, Any] | None = None

    @property
    def basis(self) -> Basis:
        if self.output.basis is None:
            self.output.basis = Basis()
        return self.output.basis


def trimmed(lines: list[str], room: int, more: Callable[[int], str] = _more) -> list[str]:
    """`lines` cut to `room`, the last kept line counting the rest."""
    if len(lines) <= room:
        return lines
    if room <= 0:
        return []
    return [*lines[: room - 1], more(len(lines) - room + 1)]


def missing_lines(missing: list[Missing]) -> list[str]:
    return [
        f"Not joined — {m.what}: {m.why.rstrip('.')}."
        + (f" To get it: {m.how_to_get_it.rstrip('.')}." if m.how_to_get_it else "")
        for m in missing
    ]


def ids_line(ids: BaseModel | None, then: str | None = None) -> str:
    parts: list[str] = []
    for key, value in (ids.model_dump(exclude_none=True) if ids is not None else {}).items():
        if isinstance(value, list):
            if value:
                parts.append(f"{key}: " + ", ".join(f"`{v}`" for v in value))
        elif value:
            parts.append(f"{key}: `{value}`")
    line = "ids — " + ("; ".join(parts) if parts else "none stored")
    return f"{line}. {then}" if then else line


def basis_line(basis: Basis) -> str:
    """Tier and time, then hits and any wait worth mentioning."""
    parts: list[str] = []
    if basis.tier and basis.time is None:
        parts.append(basis.tier.capitalize())
    elif basis.tier == "core":
        parts.append(
            "Core, night-time off-peak" if basis.time == "off_peak" else "Core, typical weekday morning"
        )
    elif basis.tier and basis.time:
        when = when_text(datetime.fromisoformat(basis.time), (basis.mode or "").split(", "))
        when = f"{basis.time_kind} {when}" if basis.time_kind else when
        parts.append(f"Custom, {when}" + (" (chosen)" if basis.time_chosen else ""))
    if basis.hits is not None:
        parts.append(
            plural(basis.hits, "hit")
            + (f" ({basis.session_hits:,} this session)" if basis.session_hits is not None else "")
        )
    if basis.waited_s and basis.waited_s >= WAIT_REPORT_S:
        parts.append(
            f"waited about {round(basis.waited_s):,} s on this key's search allowance (TRAVELTIME_HPM)"
        )
    return "Basis: " + " · ".join(parts) if parts else ""


# Below this, a wait on an allowance is lost in ordinary API latency.
WAIT_REPORT_S = 5.0


def render(reply: Reply) -> str:
    """The text: head, rows, missing, basis, notes, ids — `MAX_TEXT_LINES` in all,
    rows and notes cut first."""
    out = reply.output
    room = MAX_TEXT_LINES - 1
    head = reply.head[:room]
    tail = missing_lines(out.missing)
    if out.basis is not None and (line := basis_line(out.basis)):
        tail.append(line)
    tail = tail[: room - len(head)]
    rows = trimmed(reply.rows, room - len(head) - len(tail), reply.more)
    left = room - len(head) - len(tail) - len(rows)
    notes = [f"- {n}" for n in (out.basis.notes if out.basis else [])][: max(0, left)]
    return "\n".join([*head, *rows, *tail, *notes, ids_line(out.ids, reply.then)])


_TRAFFIC_WORDS = {model: word for word, model in CUSTOM_TRAFFIC.items()}


def journey_basis(
    modes: str | Sequence[str],
    timing: Timing | None,
    *,
    endpoint: str | None = None,
    resolution: int | None = None,
    population_basis: str | None = None,
    notes: Sequence[str] = (),
) -> Basis:
    """The basis of a TravelTime-backed result. The server fills in the hits and
    waits of the call (`hits_endpoint` says the call searched)."""
    modes = [modes] if isinstance(modes, str) else list(modes)
    basis = Basis(
        mode=", ".join(modes),
        hits_endpoint=endpoint,
        resolution=resolution,
        population_basis=population_basis,
        notes=[*notes, *(timing.notes if timing else ())],
    )
    if timing is None:
        return basis
    search = timing.search
    basis.tier = timing.tier
    timed = clock_matters(modes)
    driving = any("driving" in m for m in modes)
    if timing.tier == "core":
        if timed:
            basis.time = "off_peak" if search.traffic == "off_peak" else "weekday_morning"
        if driving:
            basis.traffic = search.traffic or "peak"
    else:
        if timed and timing.at is not None:
            basis.time = timing.at.isoformat()
            basis.time_kind = timing.anchor
            basis.time_chosen = timing.chosen_time
        if search.range_width_s:
            basis.range_minutes = search.range_width_s // 60
        if search.journey.traffic_model is not None:
            basis.traffic = _TRAFFIC_WORDS[search.journey.traffic_model]
        elif driving:
            basis.traffic = "typical"
        if any(m in SCHEDULED_MODES for m in modes):
            basis.walking_minutes = (search.journey.walking_time_s or 900) // 60
            basis.max_changes = search.journey.max_changes
    snap = search.snap
    if snap.model() is not None:
        basis.snapping = Snapping(
            threshold_m=snap.threshold_m or DEFAULT_SNAP_THRESHOLD_M, penalty=snap.penalty
        )
    return basis


# Query tools write only the server's own result cache. A tool that can write
# a file into the workspace (a map, an export, a result too big to return
# inline) says so; none deletes.
QUERY = ToolAnnotations(readOnlyHint=True, openWorldHint=True)
WRITES_FILES = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=True)

# The client's MCP context, which the SDK injects by annotation and leaves out
# of the schema; the server's tool wrapper takes it.
CONTEXT_PARAM = "mcp_context"

ToolFn = Callable[..., Awaitable[Reply]]


def structured(model: type[ToolOutput]) -> Callable[[ToolFn], ToolFn]:
    """Declare `model` as a tool's output schema. Goes under `@mcp.tool()`;
    the server turns the tool's `Reply` into its result."""

    def wrap(fn: ToolFn) -> ToolFn:
        sig = inspect.signature(fn, eval_str=True)
        hidden = inspect.Parameter(
            CONTEXT_PARAM, inspect.Parameter.KEYWORD_ONLY, default=None, annotation=Context
        )
        fn.__signature__ = sig.replace(  # type: ignore[attr-defined]
            parameters=[*sig.parameters.values(), hidden], return_annotation=Annotated[CallToolResult, model]
        )
        fn.__annotations__ = {**fn.__annotations__, CONTEXT_PARAM: Context}
        fn.__output_model__ = model  # type: ignore[attr-defined]
        return fn

    return wrap
