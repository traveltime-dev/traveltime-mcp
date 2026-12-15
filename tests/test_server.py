"""What the server does around every tool: refusals as tool errors, the hits and
waits a call used, the file note, the trimmed schemas, and the text budget."""

from __future__ import annotations

import asyncio
import inspect
from typing import Annotated

import pytest
from pydantic import Field

from traveltime_mcp.clients.data_api import DataApiError
from traveltime_mcp.clients.pacing import call_usage
from traveltime_mcp.engine.place_names import Place, Places
from traveltime_mcp.errors import InputError
from traveltime_mcp.server import LocationServer, advertised
from traveltime_mcp.tools import MODULES
from traveltime_mcp.tools.output import (
    MAX_TEXT_LINES,
    PLACES_INLINE,
    DataFile,
    Missing,
    Reply,
    StrictModel,
    ToolOutput,
    place_rows,
    render,
    structured,
)
from traveltime_mcp.tools.params import JOURNEY_SETTINGS


class Ids(StrictModel):
    result_id: str | None = None
    area_ids: list[str] | None = None
    file: str | None = None


class Out(ToolOutput):
    ids: Ids | None = None


@pytest.fixture
def probe(server: LocationServer, tt):
    """A tool whose behaviour each test sets through `probe.do`."""

    class Probe:
        do = staticmethod(lambda: None)

    @server.tool()
    @structured(Out)
    async def probe_tool(
        size: Annotated[int | None, Field(description="How many.")] = None,
    ) -> Reply:
        """Answers as the test says.

        Second paragraph."""
        found = Probe.do()
        if inspect.isawaitable(found):
            found = await found
        return found if isinstance(found, Reply) else Reply(Out(), ["Done."])

    return Probe


async def test_a_refusal_reaches_the_model_as_a_tool_error_with_its_words(tool, probe):
    def refuse():
        raise InputError("`size` must be 1..5; got 9.")

    probe.do = refuse
    called = await tool("probe_tool", refused=True, size=9)
    assert called.error == "Error executing tool probe_tool: `size` must be 1..5; got 9."


async def test_an_unknown_argument_is_refused_with_the_closest_name_and_nothing_runs(tool, probe):
    ran = []
    probe.do = lambda: ran.append(True)
    called = await tool("probe_tool", refused=True, sizes=3)
    assert called.error == (
        "probe_tool has no parameter `sizes` (did you mean `size`?); nothing was run. Its parameters: `size`."
    )
    assert not ran


async def test_an_unknown_argument_with_no_close_name_lists_the_parameters(tool, probe):
    called = await tool("probe_tool", refused=True, size=1, colour="red")
    assert called.error == "probe_tool has no parameter `colour`; nothing was run. Its parameters: `size`."


async def test_an_argument_to_a_tool_with_no_parameters_says_it_takes_none(tool):
    called = await tool("about", refused=True, verbose=True)
    assert called.error == "about has no parameter `verbose`; nothing was run. It takes no parameters."


async def test_every_advertised_input_schema_forbids_other_arguments(server):
    for t in await server.list_tools():
        assert t.input_schema["additionalProperties"] is False, t.name


async def test_a_real_tool_refuses_a_guessed_name(tool):
    called = await tool("isochrone", refused=True, origins=[{"lat": 51.5, "lng": -0.12}], max_minutes=15)
    assert called.error is not None
    assert called.error.startswith(
        "isochrone has no parameter `max_minutes` (did you mean `range_minutes` or `bands_minutes`?)"
    )


async def test_an_upstream_failure_is_a_tool_error_too(tool, probe):
    def fail():
        raise DataApiError("The Data API isn't available for this request just now.")

    probe.do = fail
    assert "isn't available" in (await tool("probe_tool", refused=True)).error


async def test_a_search_reports_the_hits_it_used_and_the_session_total(tool, probe, tt):
    tt.hits = 10

    def search():
        tt.count(3)
        reply = Reply(Out(), ["Searched."])
        reply.basis.hits_endpoint = "Core H3"
        return reply

    probe.do = search
    basis = (await tool("probe_tool")).out["basis"]
    assert (basis["hits"], basis["session_hits"], basis["hits_endpoint"]) == (3, 13, "Core H3")


async def test_a_refusal_after_searching_says_the_hits_it_spent(tool, probe, tt):
    tt.hits = 10

    def search_then_refuse():
        tt.count(3)
        raise InputError("Nobody reaches any cell within 30 min.")

    probe.do = search_then_refuse
    called = await tool("probe_tool", refused=True)
    assert called.error.endswith("min.\n- 3 TravelTime hits spent before this")


async def test_overlapping_calls_count_only_their_own_hits(tool, probe, tt):
    b_running, a_counted = asyncio.Event(), asyncio.Event()
    order = iter("ab")

    async def search() -> Reply:
        reply = Reply(Out(), ["Searched."])
        reply.basis.hits_endpoint = "Core H3"
        if next(order) == "a":
            await b_running.wait()
            tt.count(7)
            a_counted.set()
        else:
            b_running.set()
            await a_counted.wait()
        return reply

    probe.do = search
    a, b = await asyncio.gather(tool("probe_tool"), tool("probe_tool"))
    assert (a.out["basis"]["hits"], b.out["basis"]["hits"]) == (7, 0)


async def test_a_call_with_no_basis_sends_none(tool, probe):
    assert "basis" not in (await tool("probe_tool")).out


async def test_a_long_data_api_wait_is_reported_and_one_on_another_process_named(tool, probe):
    def waited():
        waits = call_usage.get()
        waits.data_api.total_s, waits.throttled.total_s = 12.0, 6.0
        return Reply(Out(), ["Done."])

    probe.do = waited
    called = await tool("probe_tool")
    assert called.out["basis"]["data_api_waited_s"] == 12.0
    (note,) = called.out["basis"]["notes"]
    assert note.startswith("waited about 12 s on the Data API's request allowance")
    assert "6 s of it turned away because something else is using the same key" in note


async def test_a_short_wait_goes_unreported(tool, probe):
    def waited():
        call_usage.get().data_api.total_s = 3.0
        return Reply(Out(), ["Done."])

    probe.do = waited
    assert "basis" not in (await tool("probe_tool")).out


async def test_a_data_file_is_explained_for_a_client_without_file_tools(tool, probe):
    probe.do = lambda: Reply(
        Out(ids=Ids(result_id="table_ab", file="/x/rows.csv")),
        ["Wrote it."],
        files=[DataFile("/x/rows.csv", ("h3", "seconds"))],
    )
    (note,) = (await tool("probe_tool")).out["basis"]["notes"]
    assert "`export` on `table_ab` shows the same rows" in note
    assert "rows.csv has columns h3, seconds" in note


async def test_files_of_several_stored_results_name_each_for_export(tool, probe):
    probe.do = lambda: Reply(
        Out(ids=Ids(area_ids=["area_1", "area_2"])),
        ["Wrote them."],
        files=[DataFile("/x/area_1.csv", ("h3", "seconds")), DataFile("/x/area_2.csv", ("h3", "seconds"))],
    )
    (note,) = (await tool("probe_tool")).out["basis"]["notes"]
    assert "`export` on `area_1`, `area_2` shows the same rows" in note
    assert "area_1.csv and 1 more like it has columns h3, seconds" in note


async def test_schemas_go_out_without_titles_or_null_unions(server, probe):
    (listed,) = [t for t in await server.list_tools() if t.name == "probe_tool"]
    size = listed.input_schema["properties"]["size"]
    assert size == {"type": "integer", "description": "How many."}
    assert "title" not in listed.input_schema
    assert listed.description == "Answers as the test says.\n\nSecond paragraph."


def test_null_stays_on_dict_values_and_list_items():
    nullable = {"anyOf": [{"type": "integer"}, {"type": "null"}]}
    walks = {"type": "object", "additionalProperties": nullable}
    schema = {"type": "object", "properties": {"walks": walks, "cells": {"type": "array", "items": nullable}}}
    sent = advertised(schema)["properties"]
    assert (sent["walks"]["additionalProperties"], sent["cells"]["items"]) == (nullable, nullable)


async def test_every_tool_that_searches_takes_every_journey_setting(server):
    settings = set(JOURNEY_SETTINGS)
    searching = {t.name: set(t.input_schema["properties"]) for t in await server.list_tools()}
    searching = {name: params for name, params in searching.items() if params & settings}
    assert searching
    assert {name: settings - params for name, params in searching.items() if settings - params} == {}


async def test_no_tool_that_can_write_a_file_claims_to_be_read_only(app):
    writers = [m for m in MODULES if hasattr(m, "export_if_large")]
    assert writers
    for module in writers:
        alone = LocationServer(app)
        module.register(alone, app)
        hints = {t.name: t.annotations and t.annotations.read_only_hint for t in await alone.list_tools()}
        assert not any(hints.values()), hints


def test_the_text_keeps_the_head_and_caveats_and_cuts_rows_to_fit():
    out = Out(ids=Ids(result_id="area_1"), missing=[Missing(what="population", why="no census")])
    reply = Reply(out, ["Head."], rows=[f"row {i}" for i in range(40)], then="Next: export.")
    reply.basis.notes = ["a caveat"]
    lines = render(reply).splitlines()
    assert len(lines) == MAX_TEXT_LINES
    assert lines[0] == "Head."
    assert lines[-3].startswith("… ") and lines[-3].endswith("more")
    assert lines[-2] == "Not joined — population: no census."
    assert lines[-1] == "ids — result_id: `area_1`. Next: export."


def test_place_rows_are_the_busiest_places_anyone_lives_in():
    busiest, nobody, *rest = [Place("a", 1, 30.4, "c1"), Place("b", 1, 0.4, "c2")] + [
        Place(f"p{i}", 1, 10.0, f"c{i}") for i in range(12)
    ]
    rows = place_rows(Places([busiest, nobody, *rest], 14, 14, "total"))
    assert rows is not None
    # Rounded to whole people; the place nobody lives in dropped; at most PLACES_INLINE rows.
    assert [r.people for r in rows] == [30] + [10] * (PLACES_INLINE - 1)
