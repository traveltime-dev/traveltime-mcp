"""`about`: the build, which keys are set, and whether the TravelTime API and
the Data API answer, with no credential value in the reply."""

from __future__ import annotations

import subprocess
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from unittest.mock import AsyncMock

import httpx2
import pytest

from traveltime_mcp.clients.data_api import DataApiClient
from traveltime_mcp.config import Config
from traveltime_mcp.context import AppContext
from traveltime_mcp.server import build_server
from traveltime_mcp.tools import about
from traveltime_mcp.tools.about import Build, read_build

BASE = "https://data.example"
KEY = "tt-secret-key"


@pytest.fixture
def app(tmp_path, tt, routes):
    def make(app_id: str | None = "app") -> AppContext:
        config = Config(
            traveltime_app_id=app_id,
            traveltime_api_key=KEY,
            workspace=tmp_path / "workspace",
        )
        return AppContext(config, traveltime=tt, data_api=DataApiClient(BASE, app_id, KEY, transport=routes))

    return make


@pytest.mark.parametrize(("app_id", "keys"), [("app", True), (None, False)])
async def test_about_says_whether_the_keys_are_set_and_never_shows_them(app, routes, tt, app_id, keys):
    route = routes.get(f"{BASE}/v1/boundaries").respond(200, json={"results": []})
    tt.hits = 3
    result = await build_server(app(app_id)).call_tool("about", {})
    summary = result.structured_content["summary"]
    text = result.content[0].text
    assert summary["traveltime_configured"] is keys
    assert ("TravelTime keys: set" if keys else "TravelTime keys: not set") in text
    assert summary["session_hits"] == 3 and "`apis://reference`" in summary["references"]
    # The Data API gets the pair whole or not at all; neither reply part carries it.
    assert ("X-Api-Key" in route.calls.last.request.headers) is keys
    assert KEY not in str(result.structured_content) and KEY not in text
    assert "library" not in summary


@pytest.mark.parametrize(
    ("answer", "status"),
    [
        ({"return_value": httpx2.Response(200, json={"results": []})}, "reachable"),
        ({"return_value": httpx2.Response(401)}, "auth rejected"),
        # Up, but the key is at its allowance: busy, not down.
        (
            {"return_value": httpx2.Response(429, headers={"retry-after": "1"})},
            "busy (at this key's request allowance; try again shortly)",
        ),
        ({"side_effect": httpx2.ConnectError("refused")}, "unreachable"),
    ],
)
async def test_about_probes_the_data_api(app, routes, answer, status):
    routes.get(f"{BASE}/v1/boundaries").mock(**answer)
    result = await build_server(app()).call_tool("about", {})
    summary = result.structured_content["summary"]
    assert summary["data_api_status"] == status
    assert summary["data_api_reachable"] is (status not in ("auth rejected", "unreachable"))


# Without keys nothing is sent.
@pytest.mark.parametrize(
    ("app_id", "answer", "status"),
    [
        ("app", "reachable", "reachable"),
        ("app", "auth rejected", "auth rejected"),
        (None, "reachable", "no keys"),
    ],
)
async def test_about_probes_the_traveltime_api(app, routes, tt, monkeypatch, app_id, answer, status):
    routes.get(f"{BASE}/v1/boundaries").respond(200, json={"results": []})
    monkeypatch.setattr(tt, "probe", AsyncMock(return_value=answer))
    result = await build_server(app(app_id)).call_tool("about", {})
    assert result.structured_content["summary"]["traveltime_api_status"] == status
    assert f"TravelTime API: {status}" in result.content[0].text


async def test_about_names_the_build_read_at_startup(app, routes, monkeypatch):
    routes.get(f"{BASE}/v1/boundaries").respond(200, json={"results": []})
    monkeypatch.setattr(about, "read_build", lambda: Build("1.0", commit="aaa", branch="main"))
    server = build_server(app())
    # The checkout can move on while the server runs.
    monkeypatch.setattr(about, "read_build", lambda: Build("1.0", commit="bbb", branch="main"))
    result = await server.call_tool("about", {})
    summary = result.structured_content["summary"]
    assert (summary["commit"], summary["installed_build"], summary["local_changes"]) == ("aaa", False, False)


def _git_repo(path: Path) -> Path:
    for args in (
        ["init", "-q"],
        ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "x"],
    ):
        subprocess.run(["git", *args], cwd=path, check=True)
    return path.resolve()


def test_a_build_names_its_own_checkouts_commit_but_never_an_enclosing_repos(tmp_path):
    build = read_build(_git_repo(tmp_path))
    assert build.commit and "(commit " in build.label
    nested = tmp_path / ".venv" / "site-packages"
    nested.mkdir(parents=True)
    assert read_build(nested.resolve()).label.endswith("(installed build)")


def test_a_build_without_git_is_an_installed_build(tmp_path):
    assert read_build(tmp_path.resolve()).commit is None


def test_a_plugin_copy_reports_its_manifests_version(tmp_path, monkeypatch):
    def not_installed(name: str) -> str:
        raise PackageNotFoundError(name)

    monkeypatch.setattr(about, "version", not_installed)
    assert read_build(tmp_path.resolve()) == Build(None)
    assert Build(None).label == "unknown version (installed build)"
    (tmp_path / ".claude-plugin").mkdir()
    (tmp_path / ".claude-plugin/plugin.json").write_text('{"version": "9.9.9"}', encoding="utf-8")
    assert read_build(tmp_path.resolve()).label == "9.9.9 (installed build)"
