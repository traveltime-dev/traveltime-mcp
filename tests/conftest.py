"""Fixtures every test shares: the fake clients, an app context on them, the
server built over it, and `tool`, which calls one tool as a client would.

Collecting this file also puts `tests/` on the import path for `fakes`.
"""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from fakes import FakeDataApi, FakeTravelTime, FridayNoon, Routes
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp_types import CallToolResult, TextContent

from traveltime_mcp import config
from traveltime_mcp.clients import data_api as data_api_module
from traveltime_mcp.config import Config
from traveltime_mcp.context import AppContext
from traveltime_mcp.core import timing
from traveltime_mcp.results.records import Area
from traveltime_mcp.server import LocationServer, build_server
from traveltime_mcp.tools.output import MAX_TEXT_LINES


@pytest.fixture(autouse=True)
def _no_saved_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keys the key page saved on this machine stay out of every test."""
    monkeypatch.setattr(config, "CREDENTIALS_PATH", tmp_path / "credentials.json")


@pytest.fixture(autouse=True)
def _backend_unpaced(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand-in backends answer at once and have no allowance to keep to."""
    monkeypatch.setattr(data_api_module, "DEFAULT_HPM", math.inf)


@pytest.fixture
def friday_noon(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stops timing's clock at `FridayNoon`; a module that wants it for every
    test sets `pytestmark = pytest.mark.usefixtures("friday_noon")`."""
    monkeypatch.setattr(timing, "datetime", FridayNoon)


@pytest.fixture
def routes() -> Iterator[Routes]:
    """An HTTP stand-in for the Data API, passed to a real client as `transport`."""
    routes = Routes()
    yield routes
    routes.assert_all_called()


@pytest.fixture
def tt() -> FakeTravelTime:
    return FakeTravelTime()


@pytest.fixture
def data_api() -> FakeDataApi:
    return FakeDataApi()


@pytest.fixture
def app(tmp_path: Path, tt: FakeTravelTime, data_api: FakeDataApi) -> AppContext:
    cfg = Config(
        traveltime_app_id="app",
        traveltime_api_key="key",
        workspace=tmp_path / "workspace",
    )
    return AppContext(cfg, traveltime=tt, data_api=data_api)  # type: ignore[arg-type]


@pytest.fixture
def put_area(app: AppContext) -> Callable[..., str]:
    """`put_area(cells, **fields)` stores an `Area`, in GB unless `country`
    says otherwise, and gives its id; cells given as a list carry no times."""

    def put(cells: Mapping[str, int | None] | Iterable[str], **fields: Any) -> str:
        timed = dict(cells) if isinstance(cells, Mapping) else dict.fromkeys(cells)
        return app.store.put(Area(cells=timed, **{"country": "GB", **fields}), "an area")

    return put


@pytest.fixture
def server(app: AppContext) -> LocationServer:
    return build_server(app)


@dataclass
class Called:
    """One tool call's result: its structured content and text, or its error."""

    out: dict[str, Any]
    text: str
    error: str | None = None

    @property
    def notes(self) -> str:
        """The basis notes, joined to search in."""
        return " | ".join(self.out.get("basis", {}).get("notes", []))


ToolCall = Callable[..., Awaitable[Called]]


@pytest.fixture
def tool(server: LocationServer) -> ToolCall:
    """`await tool(name, **args)`. Every answer is held to the output schema the
    tool advertises and to the text limit; a refusal raises unless the test
    passes `refused=True`, which returns it as `Called.error`."""
    schemas: dict[str, dict[str, Any] | None] = {}

    async def call(name: str, /, refused: bool = False, **args: Any) -> Called:
        if not schemas:
            schemas.update({t.name: t.output_schema for t in await server.list_tools()})
        try:
            result = await server.call_tool(name, args)
        except UnexpectedToolError:
            raise
        except ToolError as exc:
            if not refused:
                raise AssertionError(f"{name} refused: {exc}") from exc
            return Called({}, str(exc), error=str(exc))
        assert isinstance(result, CallToolResult)
        text = "\n".join(c.text for c in result.content if isinstance(c, TextContent))
        assert not refused, f"{name} answered where a refusal was expected: {text}"
        out = result.structured_content or {}
        if (schema := schemas.get(name)) is not None:
            jsonschema.validate(out, schema)
        assert len(text.splitlines()) <= MAX_TEXT_LINES, text
        return Called(out, text)

    return call
