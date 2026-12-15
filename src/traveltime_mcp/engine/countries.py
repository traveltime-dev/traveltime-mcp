"""Which served country a call reads its data in.

In order of authority: a stored result the call builds on (resolved against a
real place), the caller's `country`, then the location placed by the Data API.
Data is read one country at a time, so a location read under the wrong country
counts zero; an unplaceable location is refused rather than defaulted.
"""

from __future__ import annotations

from collections.abc import Sequence

import h3

from traveltime_mcp.clients.data_api import DataApiClient, DataApiError
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import Area

# Points are remembered by their res-8 cell (under 1 km²): finer than any
# border the Data API resolves, coarse enough to hit.
_CACHE_RES = 8


class CountryResolver:
    """Places coordinates in a served country, remembering what it finds for
    the life of the server. A miss is not remembered: the Data API may only
    have failed briefly."""

    def __init__(self) -> None:
        self._cache: dict[str, str] = {}

    async def at(self, data_api: DataApiClient, lat: float, lng: float) -> str | None:
        key = h3.latlng_to_cell(lat, lng, _CACHE_RES)
        if key not in self._cache:
            code = await data_api.country_at(h3.latlng_to_cell(lat, lng, 9))
            if code is None:
                return None
            self._cache[key] = code
        return self._cache[key]


async def resolve_country(
    data_api: DataApiClient,
    resolver: CountryResolver,
    *,
    stored: str | None = None,
    given: str | None = None,
    at: tuple[float, float] | None = None,
) -> str | None:
    """The country the call reads, or None with nothing to place. A location
    outside every served country raises `DataApiError`, so callers that go on
    without Data API figures go on there too."""
    if stored or given:
        return (stored or given or "").upper()
    if at is None:
        return None
    code = await resolver.at(data_api, *at)
    if code is None:
        raise DataApiError(
            f"({at[0]:.5f}, {at[1]:.5f}) is outside every country the Data API serves, so "
            "there is no population, POI or transit data to read there. "
            "`coverage://countries` lists the served countries; if this point is in one of "
            "them, pass its ISO-2 code as `country`. Travel times alone still work."
        )
    return code


async def place_each(
    data_api: DataApiClient,
    resolver: CountryResolver,
    places: Sequence[tuple[float, float]],
) -> list[str | DataApiError | None]:
    """Each `(lat, lng)`'s served country, None outside every one, or the
    error that left it unplaced: one lookup per res-4 cell (smaller than any
    served country) they fall in, so a border between them still shows."""
    regions = [h3.latlng_to_cell(lat, lng, 4) for lat, lng in places]
    found: dict[str, str | DataApiError | None] = {}
    for region, (lat, lng) in zip(regions, places, strict=True):
        if region not in found:
            try:
                found[region] = await resolver.at(data_api, lat, lng)
            except DataApiError as exc:
                found[region] = exc
    return [found[r] for r in regions]


async def area_country(
    data_api: DataApiClient,
    resolver: CountryResolver,
    area: Area,
    *,
    ref: str,
    given: str | None = None,
) -> str:
    """The country an area's cells are read in."""
    first = next(iter(area.cells), None)
    code = await resolve_country(
        data_api,
        resolver,
        stored=area.country,
        given=given,
        at=h3.cell_to_latlng(first) if first else None,
    )
    if code is None:
        raise InputError(f"`{ref}` has no cells to place in a country.")
    return code


async def require_poi_layer(data_api: DataApiClient, country: str) -> None:
    if not await data_api.has_poi_data(country):
        raise InputError(
            f"{country} is public transport only in the Data API: its POIs are its "
            "public-transport stops, not places, and it has no admin divisions. "
            "`coverage://countries` lists which countries carry POI data."
        )
