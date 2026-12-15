import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import anyio
import yaml
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters

from traveltime_mcp.config import load_config

ROOT = Path(__file__).parent.parent
PLUGIN = json.loads((ROOT / ".claude-plugin/plugin.json").read_text(encoding="utf-8"))
MARKETPLACE = json.loads((ROOT / ".claude-plugin/marketplace.json").read_text(encoding="utf-8"))
BUNDLE = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
CODEX_PLUGIN = json.loads((ROOT / ".codex-plugin/plugin.json").read_text(encoding="utf-8"))
(CODEX,) = json.loads((ROOT / ".codex-plugin/mcp.json").read_text(encoding="utf-8"))["mcpServers"].values()
SERVER = PLUGIN["mcpServers"]["traveltime-mcp"]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_both_plugins_run_their_own_folders_source_from_the_lockfile_building_nothing():
    # Every locked package has wheels for 3.13; uv would otherwise take the newest Python it can get.
    flags = [
        "--frozen",
        "--isolated",
        "--python",
        "3.13",
        "--only-group",
        "server",
        "--no-build",
        "--no-config",
    ]
    start = "src/traveltime_mcp_server.py"
    assert (SERVER["command"], SERVER["args"]) == (
        "uv",
        ["run", "--project", "${CLAUDE_PLUGIN_ROOT}", *flags, f"${{CLAUDE_PLUGIN_ROOT}}/{start}"],
    )
    assert (CODEX["command"], CODEX["args"], CODEX["cwd"]) == ("uv", ["run", *flags, start], ".")


async def test_the_plugin_command_starts_the_server_from_another_folder(tmp_path):
    server = StdioServerParameters(
        command=SERVER["command"],
        args=[arg.replace("${CLAUDE_PLUGIN_ROOT}", str(ROOT)) for arg in SERVER["args"]],
        # PYTHONSAFEPATH: the start file must put src/ on the path itself.
        env=os.environ | {"TRAVELTIME_MCP_WORKSPACE": str(tmp_path / "workspace"), "PYTHONSAFEPATH": "1"},
        cwd=tmp_path,
    )
    with anyio.fail_after(300):
        async with Client(server) as client:
            tools = await client.list_tools()
    assert "about" in [tool.name for tool in tools.tools]


def test_the_plugins_install_exactly_the_packages_dependencies():
    assert PROJECT["dependency-groups"]["server"] == PROJECT["project"]["dependencies"]


def test_moving_the_plugins_to_a_release_changes_only_their_versions(tmp_path):
    files = [".claude-plugin/plugin.json", ".codex-plugin/plugin.json"]
    for f in files:
        (tmp_path / f).parent.mkdir()
        shutil.copy(ROOT / f, tmp_path / f)
    move = [sys.executable, str(ROOT / "packaging/set_plugin_version.py")]
    subprocess.run([*move, "9.9.9"], cwd=tmp_path, check=True)
    for f, before in zip(files, (PLUGIN, CODEX_PLUGIN), strict=True):
        assert json.loads((tmp_path / f).read_text(encoding="utf-8")) == before | {"version": "9.9.9"}
    # Moving back reproduces the files exactly, so the release PR shows only the versions.
    subprocess.run([*move, PLUGIN["version"]], cwd=tmp_path, check=True)
    for f in files:
        assert (tmp_path / f).read_text(encoding="utf-8") == (ROOT / f).read_text(encoding="utf-8")


def test_the_plugin_asks_for_and_passes_the_settings_the_desktop_bundle_does():
    assert PLUGIN["userConfig"] == BUNDLE["user_config"]
    assert SERVER["env"] == BUNDLE["server"]["mcp_config"]["env"]


def test_the_codex_plugin_passes_through_every_variable_the_claude_plugin_sets():
    assert set(CODEX["env_vars"]) == set(SERVER["env"])


def test_every_setting_the_bundle_passes_is_one_the_server_reads(monkeypatch):
    names = BUNDLE["server"]["mcp_config"]["env"]
    for name in names:
        monkeypatch.delenv(name, raising=False)
    unset = load_config()
    for name in names:
        monkeypatch.setenv(name, "7")
        assert load_config() != unset, name
        monkeypatch.delenv(name)


def test_the_plugins_server_replaces_the_checkouts_dev_server():
    dev = json.loads((ROOT / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]
    assert dev.keys() <= PLUGIN["mcpServers"].keys()


def test_the_readme_installs_the_marketplaces_plugin():
    (entry,) = MARKETPLACE["plugins"]
    assert entry == {"name": PLUGIN["name"], "source": "./"}
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"/plugin install {entry['name']}@{MARKETPLACE['name']}" in readme


def test_the_plugins_skills_folder_holds_the_packaged_skill():
    assert list((ROOT / PLUGIN["skills"]).glob("*/SKILL.md"))


def test_every_release_action_runs_a_pinned_commit():
    # These jobs build and upload what PyPI and the GitHub release ship.
    workflow = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8"))
    refs = [
        step["uses"].partition("@")[2]
        for job in workflow["jobs"].values()
        for step in job["steps"]
        if "uses" in step
    ]
    assert refs
    assert all(len(ref) == 40 and set(ref) <= set("0123456789abcdef") for ref in refs), refs
