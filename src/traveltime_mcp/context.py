"""What every tool shares: config, workspace, result store and the API clients,
each client made on first use so tools that need no TravelTime keys work
without them."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from traveltime_mcp.clients.data_api import DataApiClient
from traveltime_mcp.clients.traveltime import TravelTimeClient
from traveltime_mcp.config import REENTER_KEYS, Config, load_config, saved_keys
from traveltime_mcp.engine.countries import CountryResolver
from traveltime_mcp.engine.place_names import UNNAMED, PlaceNameCache, name_cells
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.store import ResultStore
from traveltime_mcp.workspace import Workspace


class AppContext:
    def __init__(
        self,
        config: Config | None = None,
        *,
        traveltime: TravelTimeClient | None = None,
        data_api: DataApiClient | None = None,
    ) -> None:
        self.config = config or load_config()
        self.workspace = Workspace(self.config.workspace)
        self.store = ResultStore(self.workspace.cache_dir)
        self.countries = CountryResolver()
        self._place_names = PlaceNameCache(self.workspace.place_names_path)
        self._tt = traveltime
        self._data_api = data_api

    def traveltime(self) -> TravelTimeClient:
        if self._tt is None:
            app_id, api_key = self.config.traveltime_app_id, self.config.traveltime_api_key
            if not (app_id and api_key):
                raise InputError(
                    "TravelTime credentials missing. Set TRAVELTIME_APP_ID and "
                    "TRAVELTIME_API_KEY in your MCP client's settings for this server. " + REENTER_KEYS
                )
            self._tt = TravelTimeClient(app_id, api_key, hpm=self.config.traveltime_hpm)
        return self._tt

    def data_api(self) -> DataApiClient:
        if self._data_api is None:
            c = self.config
            self._data_api = DataApiClient(
                app_id=c.traveltime_app_id, api_key=c.traveltime_api_key, hpm=c.data_api_hpm
            )
        return self._data_api

    def session_hits(self) -> int:
        return self._tt.hits if self._tt is not None else 0

    async def cell_names(self, cells: Sequence[str], *, streets: bool = True) -> dict[str, str]:
        """A place name for each cell; unnamed without TravelTime keys, since
        several tools that print cells need none."""
        if self._tt is None and not self.config.has_traveltime:
            return {c: UNNAMED for c in cells}
        return await name_cells(self.traveltime(), self._place_names, cells, streets=streets)

    async def take_saved_keys(self) -> None:
        """Take up the keys the key page saved, with fresh clients."""
        keys = saved_keys()
        if keys is None:
            return
        await self.close()
        self.config = replace(self.config, traveltime_app_id=keys[0], traveltime_api_key=keys[1])
        self._tt = self._data_api = None

    async def close(self) -> None:
        if self._tt is not None:
            await self._tt.close()
        if self._data_api is not None:
            await self._data_api.close()
