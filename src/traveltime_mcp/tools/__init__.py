"""The server's tools, prompts and resources, one module each."""

from __future__ import annotations

from types import ModuleType

from mcp.server.mcpserver import MCPServer

from traveltime_mcp.context import AppContext
from traveltime_mcp.tools import (
    about,
    area_data,
    best_location,
    combine,
    coverage_overlap,
    divisions,
    export,
    geocode,
    isochrone,
    location_allocation,
    make_map,
    market_share,
    network_adequacy,
    pois,
    prompts,
    rank_cells,
    resources,
    route,
    transit,
    travel_time_matrix,
)

MODULES: tuple[ModuleType, ...] = (
    about,
    geocode,
    isochrone,
    divisions,
    combine,
    area_data,
    rank_cells,
    pois,
    transit,
    travel_time_matrix,
    route,
    location_allocation,
    market_share,
    coverage_overlap,
    best_location,
    network_adequacy,
    make_map,
    export,
    prompts,
    resources,
)


def register_all(mcp: MCPServer, app: AppContext) -> None:
    for module in MODULES:
        module.register(mcp, app)
