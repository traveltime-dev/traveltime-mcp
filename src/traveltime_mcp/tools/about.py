"""`about`: the setup check — what is running, and whether it reaches its data."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from traveltime_mcp.clients import PROBE_BUSY
from traveltime_mcp.context import AppContext
from traveltime_mcp.tools.output import QUERY, Reply, StrictModel, ToolOutput, structured
from traveltime_mcp.workspace import RETENTION_DAYS

# The checkout root when this module runs from source: src/traveltime_mcp/tools/.
_ROOT = Path(__file__).resolve().parents[3]

_DESCRIPTION = (
    "TravelTime location intelligence: travel times, catchments, market share, "
    "coverage gaps, network adequacy, where-to-meet and office relocation."
)
# How the tools fit together lives in their descriptions and `guide://workflows`.
_REFERENCES = (
    "Resources: `guide://workflows` (which tool for which question), "
    "`coverage://countries` (each country's coverage and data layers; "
    "`coverage://countries/{code}` adds the sources behind them), "
    "`taxonomy://categories` (the POI category ids; `taxonomy://categories/{country}` has "
    "one country's counts), "
    "`methods://…`, `results://session`, and `apis://reference`, which links the "
    "TravelTime reference per endpoint and the Data API spec for a parameter no tool takes."
)
_PLANS = 'README → "Configuration"'


@dataclass(frozen=True)
class Build:
    """The package version, and the commit when run from its own checkout."""

    version: str | None
    commit: str | None = None
    branch: str | None = None
    local_changes: bool = False

    @property
    def label(self) -> str:
        version = self.version or "unknown version"
        if self.commit is None:
            return f"{version} (installed build)"
        dirty = ", with local changes" if self.local_changes else ""
        return f"{version} (commit {self.commit} on {self.branch}{dirty})"


def _plugin_version(root: Path) -> str | None:
    """A plugin runs its folder's source without installing it, so its manifest has the version."""
    try:
        manifest = (root / ".claude-plugin/plugin.json").read_text(encoding="utf-8")
    except OSError:
        return None
    return str(json.loads(manifest)["version"])


def read_build(root: Path = _ROOT) -> Build:
    """Read once at startup, so it names the code loaded even if the checkout
    moves on. An installed copy, even one inside another project's repo,
    reports its version alone."""
    try:
        label: str | None = version("traveltime-mcp")
    except PackageNotFoundError:
        label = _plugin_version(root)

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, encoding="utf-8", timeout=5, check=True
        ).stdout.strip()

    try:
        if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
            return Build(label)
        return Build(
            label,
            commit=git("rev-parse", "--short", "HEAD"),
            branch=git("rev-parse", "--abbrev-ref", "HEAD"),
            local_changes=bool(git("status", "--porcelain", "--untracked-files=no")),
        )
    except (OSError, subprocess.SubprocessError):
        return Build(label)


class AboutSummary(StrictModel):
    name: str
    description: str
    build: str = Field(description="version, plus the commit when run from its own checkout")
    version: str | None
    commit: str | None = None
    branch: str | None = None
    local_changes: bool | None = None
    installed_build: bool
    traveltime_configured: bool = Field(description="TravelTime app id and key are set")
    traveltime_api_status: str = Field(
        description="the routing API: reachable, busy, auth rejected, unreachable or no keys"
    )
    data_api_status: str = Field(description="reachable, busy, auth rejected or unreachable")
    data_api_reachable: bool
    plans_and_limits: str
    workspace: str
    run_outputs: str
    session_hits: int = Field(description="TravelTime hits this session")
    references: str


class AboutOutput(ToolOutput):
    summary: AboutSummary | None = None


def register(mcp: MCPServer, app: AppContext) -> None:
    build = read_build()

    @mcp.tool(annotations=QUERY)
    @structured(AboutOutput)
    async def about() -> Reply:
        """Check this server's setup: its build, which credentials are
        configured, and whether the TravelTime API and the Data API answer."""
        tt_status = await app.traveltime().probe() if app.config.has_traveltime else "no keys"
        status = await app.data_api().probe()
        hits = app.session_hits()
        workspace = app.workspace
        output = AboutOutput(
            summary=AboutSummary(
                name="traveltime-mcp",
                description=_DESCRIPTION,
                build=build.label,
                version=build.version,
                commit=build.commit,
                branch=build.branch,
                local_changes=build.local_changes if build.commit else None,
                installed_build=build.commit is None,
                traveltime_configured=app.config.has_traveltime,
                traveltime_api_status=tt_status,
                data_api_status=status,
                data_api_reachable=status in ("reachable", PROBE_BUSY),
                plans_and_limits=_PLANS,
                workspace=str(workspace.root),
                run_outputs=str(workspace.run_dir),
                session_hits=hits,
                references=_REFERENCES,
            )
        )
        return Reply(
            output,
            [
                f"traveltime-mcp — {_DESCRIPTION}",
                f"build: {build.label}",
                f"TravelTime API: {tt_status}",
                f"Data API: {status}",
                f"TravelTime keys: {'set' if app.config.has_traveltime else 'not set'}",
                f"plans, hits and usage terms: {_PLANS}",
                f"workspace: {workspace.root} (cache entries older than {RETENTION_DAYS} days are "
                "deleted at startup; maps and exports are kept)",
                f"run outputs: {workspace.run_dir}",
                f"TravelTime hits this session: {hits}",
                _REFERENCES,
            ],
        )
