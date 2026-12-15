"""Data API HTTP client.

Thin httpx2 wrapper over TravelTime's Data API. It takes the TravelTime app
id and key, sent only when both are set. The contract is the public spec at
https://docs.traveltime.com/data/openapi.json.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Literal, get_args
from urllib.parse import quote

import h3
import httpx2

from traveltime_mcp.clients import PROBE_BUSY, pacing
from traveltime_mcp.clients.pacing import Pacer, WaitMeter, call_usage
from traveltime_mcp.config import REENTER_KEYS

# The most rows one /v1/places or /v1/places/cells page carries.
PAGE_ROWS = 10_000
# Pages a boundary listing follows before it refuses.
MAX_PAGES = 10
# The most res-9 cells one /v1/places request takes.
PLACES_MAX_CELLS = 100_000
# The most res-9 cells one /v1/custom-scores/cells request takes.
CUSTOM_SCORE_MAX_CELLS = 200_000

# The environment layers and the walking reach are keyed at res 9 alone. A
# coarser cell matches no rows, so its answer is empty rather than an error.
# Population totals take res 0-9, a coarse cell counting its res-9 cells;
# per-cell rows are res 9 alone.
POPULATION_RESOLUTION = 9

# Ceiling on one logical fetch of cells; county-scale areas fit well under it.
MAX_FETCH_CELLS = 100_000
# The res-9 cells a total (demographics, transit) or a transit list takes.
TOTAL_MAX_FINE_CELLS = 200_000


def _fine_cells(cells: list[str]) -> list[str]:
    """`cells` as the res-9 cells the list routes take: a coarser cell as its
    children, a finer one as its parent, each once."""
    return list(
        dict.fromkeys(
            child
            for cell in cells
            for child in (
                h3.cell_to_children(cell, POPULATION_RESOLUTION)
                if h3.get_resolution(cell) <= POPULATION_RESOLUTION
                else [h3.cell_to_parent(cell, POPULATION_RESOLUTION)]
            )
        )
    )


def _res9_per_cell(resolution: int) -> int:
    """The res-9 cells one cell at `resolution` covers; a finer cell counts as one."""
    return int(7 ** max(0, POPULATION_RESOLUTION - resolution))


def _res9_span(cells: list[str]) -> int:
    """How many res-9 cells `cells` cover, a coarser cell counting as its children."""
    return sum(_res9_per_cell(h3.get_resolution(c)) for c in cells)


def places_max_cells(resolution: int) -> int:
    """The most cells at `resolution` one POI list or brand count takes: the
    route's res-9 cap, a coarser cell counting as its res-9 children."""
    return PLACES_MAX_CELLS // _res9_per_cell(resolution)


def rank_max_cells(resolution: int) -> int:
    """The most cells at `resolution` one custom-score ranking takes, a
    coarser cell counting as its res-9 children."""
    return CUSTOM_SCORE_MAX_CELLS // _res9_per_cell(resolution)


def population_max_cells(resolution: int) -> int:
    """The most cells at `resolution` one population aggregate takes."""
    return min(MAX_FETCH_CELLS, TOTAL_MAX_FINE_CELLS // _res9_per_cell(resolution))


# The catalog changes only when data is deployed, so a new country or layer
# can lag here by up to CATALOG_TTL_S, which is accepted. Monotonic so a
# wall-clock change can't pin or expire it.
CATALOG_TTL_S = 3600.0
# A catalog with an unverified country (`verified` false) is kept this long
# instead, so it is read again soon.
CATALOG_UNVERIFIED_TTL_S = 300.0
_clock = time.monotonic

# The Data API's allowance is the key's plan: a bucket of a minute's hits
# that drains evenly, then 429; a refused request still counts. Requests are
# paced to it (TRAVELTIME_DATA_API_HPM): a minute's hits at once, then an
# even spread.
DEFAULT_HPM = 120.0

# A 429 still comes when another process shares the key. It is retried once
# per backoff here, each wait the longer of the Data API's Retry-After and the
# backoff, capped so a bad header cannot stall a tool for minutes; past the
# last the request fails.
_RATE_LIMIT_BACKOFF_S = (0.5, 1.0, 2.0, 4.0, 8.0)
_RETRY_AFTER_CAP_S = 10.0
# A dropped connection (such as an idle keep-alive the server closed) or a
# 500, 502 or 503 is usually gone a moment later, so each is sent once more
# after this pause. A timeout, a gateway's 504 included, is not: it has
# already spent the request's whole timeout.
_TRANSIENT_RETRY_S = 0.5
_TRANSIENT = (httpx2.NetworkError, httpx2.RemoteProtocolError)
_TRANSIENT_STATUS = (500, 502, 503)

# Transit coverage: a stop within this walk, in seconds.
WALK_S = 900

# The widest radius /v1/transport/transit/stations?near= accepts.
NEAREST_STATION_RADIUS_M = 50_000

# The environment rollup's own body cap, below the client-wide ceiling. It
# cannot be chunked: it returns means without the denominators that would
# combine chunks.
ENVIRONMENT_MAX_CELLS = 50_000

# The `census` block's figures beside its counts, under the API's names. A
# `_share` is a 0–1 share; a null means the country does not carry that
# signal, never zero.
CensusShare = Literal[
    "no_car_share", "private_renter_share", "age_0_15_share", "age_16_34_share", "age_65_plus_share"
]
Demographic = Literal[CensusShare, "net_household_income"]
# Each with the Data API's description.
DEMOGRAPHIC_FIELDS: dict[Demographic, str] = {
    "no_car_share": "Households with no car/van",
    "private_renter_share": "Privately renting households",
    "age_0_15_share": "Residents aged 0–15",
    "age_16_34_share": "Residents aged 16–34",
    "age_65_plus_share": "Residents aged 65+",
    # Income is published country by country, and not for every cell within
    # one: a null in a cell marks where it is not published.
    "net_household_income": (
        "Modelled mean net annual household income, before housing costs, where published"
    ),
}
CENSUS_SHARES = get_args(CensusShare)


# The figures that are shares of (or means over) households; the rest are of residents.
_PER_HOUSEHOLD = {"no_car_share", "private_renter_share", "net_household_income"}
# Income's currency, per served country; a country not listed here leaves its
# income unlabelled rather than guessed.
_CURRENCY = {"GB": "GBP", "US": "USD", "AU": "AUD", "ES": "EUR", "FR": "EUR", "NL": "EUR"}


def _census(row: dict[str, Any], sources: list[str] | str, country: str | None) -> Census:
    """A demographics row as a `Census`: its `population`, its `census` block,
    the census and income sources (the reply's list names the census first,
    income last) and income's currency where the country is known."""
    census = row.get("census") or {}
    # A single source, publishing both, comes as a string.
    if isinstance(sources, str):
        sources = [sources]
    named = bool(census and sources)
    income = census.get("net_household_income")
    return Census(
        population=row.get("population"),
        **{k: census.get(k) for k in ("residents", "households", *DEMOGRAPHIC_FIELDS)},
        income_currency=_CURRENCY.get((country or "").upper()) if income is not None else None,
        census_source=sources[0] if named else None,
        income_source=sources[-1] if named else None,
    )


def _merge_rows(kids: list[Census]) -> Census:
    """A coarse cell's figures from its res-9 children's: counts summed, each
    share weighted by the residents or households it is a share of, income to
    whole money. A figure no child carries stays None."""

    def total(name: str) -> int | None:
        counts: list[int] = [v for k in kids if (v := getattr(k, name)) is not None]
        return sum(counts) if counts else None

    def mean(name: str) -> float | None:
        weight = "households" if name in _PER_HOUSEHOLD else "residents"
        pairs: list[tuple[float, float]] = [
            (v, w) for k in kids if (v := getattr(k, name)) is not None and (w := getattr(k, weight))
        ]
        return sum(v * w for v, w in pairs) / sum(w for _, w in pairs) if pairs else None

    def first(name: str) -> str | None:
        return next((v for k in kids if (v := getattr(k, name)) is not None), None)

    income = mean("net_household_income")
    return Census(
        population=total("population"),
        residents=total("residents"),
        households=total("households"),
        net_household_income=None if income is None else round(income),
        income_currency=first("income_currency"),
        **{share: mean(share) for share in CENSUS_SHARES},
        census_source=first("census_source"),
        income_source=first("income_source"),
    )


def _in_box(bbox: list[float] | None, lat: float, lng: float) -> bool:
    """Whether a catalog `bbox` ([west, south, east, north]) holds the point."""
    if not bbox or len(bbox) != 4:
        return False
    west, south, east, north = bbox
    return south <= lat <= north and west <= lng <= east


def _within(inner: list[float], outer: list[float]) -> bool:
    """Whether one catalog `bbox` lies inside another."""
    return outer[0] <= inner[0] and outer[1] <= inner[1] and inner[2] <= outer[2] and inner[3] <= outer[3]


# What a count of people is on: the census's residents, or the modelled estimate.
Measure = Literal["residents", "population"]


def countries_with(catalog: Mapping[str, Any], layer: str) -> list[str]:
    """The names of the countries `catalog` lists with `layer` available, sorted."""
    return sorted(
        c["name"]
        for c in catalog.get("countries", [])
        if ((c.get("layers") or {}).get(layer) or {}).get("available")
    )


def population_basis(measure: Measure, sources: Iterable[str] = ()) -> str:
    """What people counted on `measure` are, for a caption; census `sources` named."""
    if measure == "population":
        return "modelled population estimate"
    named = ", ".join(sorted(set(sources)))
    return f"census residents ({named})" if named else "census residents"


@dataclass(frozen=True)
class Census:
    """An area's people as the demographics routes give them, under the API's
    own names; None where the country does not carry a figure. `population`
    is modelled residents, `residents` the census count."""

    population: int | None = None
    residents: int | None = None
    households: int | None = None
    net_household_income: float | None = None
    income_currency: str | None = None
    no_car_share: float | None = None
    private_renter_share: float | None = None
    age_0_15_share: float | None = None
    age_16_34_share: float | None = None
    age_65_plus_share: float | None = None
    census_source: str | None = None
    income_source: str | None = None

    @property
    def people(self) -> int | None:
        """The figure to cite: the census count where there is one, else the
        modelled estimate. The two can differ by a third, so every tool
        reporting a total picks the same one."""
        return self.residents if self.residents is not None else self.population

    @property
    def measure(self) -> Measure:
        """The measure `people` is on."""
        return "residents" if self.residents is not None else "population"

    @property
    def basis(self) -> str:
        """What `people` counts, for its caption."""
        return population_basis(self.measure, [self.census_source] if self.census_source else [])


class DataApiError(RuntimeError):
    """A Data API request failed; the message is shown to the end user."""


# The cell routes take at most this many cells a body, so longer lists go in slices.
MAX_CELLS_PER_REQUEST = 10_000


def _slices(cells: list[str]) -> Iterator[list[str]]:
    for start in range(0, len(cells), MAX_CELLS_PER_REQUEST):
        yield cells[start : start + MAX_CELLS_PER_REQUEST]


def _check_area_size(
    count: int,
    limit: int,
    *,
    unit: str,
    use: str,
    fix: str = "Use a smaller area (e.g. a child division).",
) -> None:
    """Refuse an area of `count` `unit` past `limit`: "more than the `limit`
    `use`", then what to do instead."""
    if count > limit:
        raise DataApiError(f"Area spans {count:,} {unit} — more than the {limit:,} {use}. {fix}")


def cell_people(cells: Mapping[str, Census], key: Measure) -> dict[str, int]:
    """Each cell's people on `key`; a cell with no figure is left out."""
    out = {}
    for h, c in cells.items():
        people = c.residents if key == "residents" else c.population
        # Nobody lives in a cell with no census row and a modelled zero
        # (fields, parks, water).
        if people is None and c.population == 0:
            people = 0
        if people is not None:
            out[h] = int(people)
    return out


@dataclass(frozen=True)
class BoundaryReach:
    """A boundary's people within and beyond the walking reach of a stop."""

    id: str
    name: str
    within: int
    beyond: int

    @property
    def population(self) -> int:
        return self.within + self.beyond


class Unmeasurable(DataApiError):
    """Coverage the walking reach can't give: a stop it has no target for, or
    cells it holds no data for. Asking again won't change it."""


class TooManyCells(DataApiError):
    """An area past the cells one POI list or brand count takes; `span` is
    how many res-9 cells it covers."""

    def __init__(self, span: int) -> None:
        self.span = span
        super().__init__(
            f"Area spans {span:,} of the finest cells POIs are listed by — more than "
            f"the {PLACES_MAX_CELLS:,} one request takes. Use a smaller area, or count a "
            "category instead (`area_data` with `count`), which takes any area."
        )


def _rejection_reason(resp: httpx2.Response) -> str:
    """Errors carry `error.message`, or `detail`, a list per failed field for
    validation errors. Capped, since a raw body can
    echo the request back."""
    try:
        body = resp.json()
        reason = (body.get("error") or {}).get("message") or body.get("detail")
        if isinstance(reason, list):
            reason = "; ".join(f"{e['loc'][-1]}: {e['msg']}" for e in reason)
    except (ValueError, AttributeError, TypeError, KeyError, IndexError):
        reason = resp.text
    return str(reason or f"HTTP {resp.status_code}")[:200]


def _error_code(resp: httpx2.Response) -> str | None:
    try:
        code = (resp.json().get("error") or {}).get("code")
    except (ValueError, AttributeError):
        return None
    return code if isinstance(code, str) else None


def _meters(*, throttled: bool = False) -> tuple[WaitMeter, ...]:
    """The tool call's meters a Data API wait is held on."""
    waits = call_usage.get()
    if waits is None:
        return ()
    return (waits.data_api, waits.throttled) if throttled else (waits.data_api,)


def _retry_after(resp: httpx2.Response) -> float:
    # An HTTP-date, "nan" or "inf" is no ask at all: it can't be slept on.
    try:
        asked = float(resp.headers.get("retry-after", 0))
    except ValueError:
        return 0.0
    return asked if math.isfinite(asked) else 0.0


log = logging.getLogger(__name__)

UNAVAILABLE = "The Data API isn't available for this request just now; try again shortly."
UNREACHABLE = "Could not reach the Data API."
NOT_JSON = "The Data API answered with something other than a JSON object; try again shortly."
DATA_API_URL = "https://data.traveltimeapp.com"
RATE_LIMITED = (
    "The Data API is still rate-limiting this key after several retries. Wait a few seconds and try again."
)


def _transport_error(exc: httpx2.HTTPError) -> DataApiError:
    """A request that got no whole reply. A connection that never opened may
    be the user's network; a timeout or a dropped reply is the server's."""
    log.warning("Data API request failed: %r", exc)
    if not isinstance(
        exc, httpx2.ConnectError | httpx2.ConnectTimeout | httpx2.UnsupportedProtocol | httpx2.ProxyError
    ):
        return DataApiError(UNAVAILABLE)
    return DataApiError(f"{UNREACHABLE} Try again; if it keeps failing, check your connection.")


def _status_message(resp: httpx2.Response) -> str:
    reason = _rejection_reason(resp)
    log.warning("Data API answered %s: %s", resp.status_code, reason)
    if resp.status_code == 429:
        return RATE_LIMITED
    if resp.status_code in (401, 403):
        return (
            f"The Data API refused this key ({reason}). Check "
            "TRAVELTIME_APP_ID and TRAVELTIME_API_KEY in your MCP client's settings for "
            "this server. " + REENTER_KEYS
        )
    code = _error_code(resp)
    if resp.status_code >= 500 and code and code.endswith("_unindexed"):
        layer = code.removesuffix("_unindexed").replace("_", " ")
        return f"{layer.capitalize()} data isn't available for this country yet."
    if resp.status_code >= 500:
        return UNAVAILABLE
    if code == "country_unresolved":
        return (
            "This location is outside every country the Data API serves, so it "
            "has no data layers to read. `coverage://countries` lists the served ones."
        )
    if code == "country_required":
        return (
            "This request carries no location to tell the country from; pass "
            "`country` (an ISO-2 code from `coverage://countries`)."
        )
    # The route is ours, not the caller's: only the reason is actionable.
    return f"The Data API could not serve this request: {reason}"


def _require_resolution(cells: list[str], allowed: tuple[int, ...], *, layer: str, max_cells: int) -> None:
    """Refuse cells at a resolution the layer is not indexed at, with the fix.

    `max_cells` is what the layer takes at once: a coarse area is often one
    that was too big at the finer resolution, so refining it is offered only
    when the refined area would fit.
    """
    # One area's cells are all at one resolution, so the first tells us which.
    first = next((c for c in cells if h3.is_valid_cell(c)), None)
    found = h3.get_resolution(first) if first else allowed[0]
    if found not in allowed:
        target = allowed[0]
        refined = len(cells) * 7 ** max(target - found, 0)
        if found > target:  # coarsening is never offered
            fix = f"Rebuild the area at resolution {target}"
        elif refined <= max_cells:
            # combine refuses one area alone, but refines a coarser
            # operand to the finest one given: a single finer cell already
            # inside the area brings it down without adding ground.
            fix = (
                f"Refine it with `combine` (union of this area_id and "
                f"cells=['{h3.cell_to_center_child(first, target)}'], a resolution-"
                f"{target} cell already inside it, so the ground is unchanged)"
            )
        else:
            fix = (
                f"At resolution {target} it would span about {refined:,} cells, "
                f"more than the {max_cells:,} {layer.lower()} takes at once, so "
                "refining it would fail here too. Intersect it instead with a "
                "smaller division: get one from `divisions`, then "
                "`combine` them with operation='intersection', which "
                f"comes back at resolution {target}"
            )
        raise DataApiError(
            f"{layer} is indexed at H3 resolution "
            f"{' or '.join(str(r) for r in allowed)} only, but these cells are at "
            f"resolution {found}. {fix}."
        )


class DataApiClient:
    # One meter for every client, so a tool can report its wait without
    # holding the client: a process talks to the Data API on one key.

    def __init__(
        self,
        base_url: str = DATA_API_URL,
        app_id: str | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
        *,
        hpm: float | None = None,
        transport: httpx2.AsyncBaseTransport | None = None,
    ):
        headers = {"X-Application-Id": app_id, "X-Api-Key": api_key} if app_id and api_key else {}
        self._client = httpx2.AsyncClient(
            base_url=base_url, headers=headers, timeout=timeout, transport=transport
        )
        self._catalog: dict[str, Any] | None = None
        self._catalog_at = 0.0
        self._catalog_ttl = CATALOG_TTL_S
        # Lookups that start together wait for the one fetch already in flight.
        self._catalog_lock = asyncio.Lock()
        # Read here rather than defaulted in the signature, so patching
        # DEFAULT_HPM takes effect for every client built afterwards.
        hpm = DEFAULT_HPM if hpm is None else hpm
        self.pacer = Pacer(hpm / 60, hpm)

    async def close(self) -> None:
        await self._client.aclose()

    async def _paced(self, method: str, path: str, **kwargs: Any) -> httpx2.Response:
        await self.pacer.wait(1, *_meters())
        return await self._client.request(method, path, **kwargs)

    async def _attempt(self, method: str, path: str, **kwargs: Any) -> httpx2.Response:
        """One paced request, sent once more after a dropped connection or a
        transient 5xx other than a country not yet indexed."""
        try:
            resp = await self._paced(method, path, **kwargs)
        except _TRANSIENT:
            pass
        else:
            if resp.status_code not in _TRANSIENT_STATUS or (
                (_error_code(resp) or "").endswith("_unindexed")
            ):
                return resp
        await pacing.sleep(_TRANSIENT_RETRY_S, *_meters())
        return await self._paced(method, path, **kwargs)

    async def _send(self, method: str, path: str, **kwargs: Any) -> httpx2.Response:
        """One request, paced to the key's allowance, with a 429 waited out
        and retried; any other status, and the last 429, is the caller's to
        judge."""
        for backoff in _RATE_LIMIT_BACKOFF_S:
            resp = await self._attempt(method, path, **kwargs)
            if resp.status_code != 429:
                return resp
            wait = min(max(_retry_after(resp), backoff), _RETRY_AFTER_CAP_S)
            await pacing.sleep(wait, *_meters(throttled=True))
        return await self._attempt(method, path, **kwargs)

    async def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        # An unknown country is left off, not sent blank: the Data API then
        # resolves it from the request's own cells or coordinates.
        if isinstance(kwargs.get("params"), dict):
            kwargs["params"] = {k: v for k, v in kwargs["params"].items() if v is not None}
        try:
            resp = await self._send(method, path, **kwargs)
            resp.raise_for_status()
        except httpx2.HTTPStatusError as exc:
            raise DataApiError(_status_message(exc.response)) from exc
        except httpx2.HTTPError as exc:
            raise _transport_error(exc) from exc
        try:
            body = resp.json()
        except ValueError:
            body = None
        # Every route answers an envelope; anything else is not ours.
        if not isinstance(body, dict):
            raise DataApiError(NOT_JSON)
        return body

    async def _every_page(
        self,
        method: Literal["GET", "POST"],
        path: str,
        query: dict[str, Any],
        *,
        max_pages: int,
        too_many: str,
    ) -> list[dict[str, Any]]:
        """Every row of a listing that pages by cursor, `query` sent as the
        body of a POST or the parameters of a GET; refused with `too_many`
        when rows remain after `max_pages`. Adds the cursor to `query`."""
        rows: list[dict[str, Any]] = []
        for _ in range(max_pages):
            page = await self._request(method, path, **{"json" if method == "POST" else "params": query})
            rows += page.get("results") or []
            if not page.get("next_cursor"):
                return rows
            query["cursor"] = page["next_cursor"]
        raise DataApiError(too_many)

    async def probe(self) -> str:
        """`reachable`, `busy` (answering, but at the key's allowance), `auth
        rejected` or `unreachable`. One country boundary is the cheapest read
        behind the same auth as the data routes. Paced like any other request,
        but not retried: a 429 already says the Data API is up."""
        try:
            resp = await self._paced(
                "GET", "/v1/boundaries", params={"type": "country", "limit": 1}, timeout=5.0
            )
        except httpx2.HTTPError:
            return "unreachable"
        if resp.status_code in (401, 403):
            return "auth rejected"
        if resp.status_code == 429:
            return PROBE_BUSY
        return "reachable" if resp.is_success else f"unreachable (HTTP {resp.status_code})"

    async def country_at(self, cell: str) -> str | None:
        """The ISO-2 code of the country the Data API serves `cell` from, or None
        when it serves no country there. A coastal cell can lie outside every
        country's land polygon, so a cell on none takes the country found most
        often among its neighbours two rings out that carry one. Failing that,
        the catalog boxes of countries served without boundaries place it: the
        one box inside every other holding it, or a refusal naming them all
        (`DataApiError`) where none is."""
        ring = list(h3.grid_disk(cell, 2))
        try:
            resp = await self._send(
                "GET",
                "/v1/boundaries/cells",
                params={"cells": ",".join(ring), "limit": len(ring)},
                timeout=10.0,
            )
        except httpx2.HTTPError as exc:
            raise _transport_error(exc) from exc
        if resp.status_code == 400 and _error_code(resp) == "out_of_coverage":
            return None
        if not resp.is_success:
            raise DataApiError(_status_message(resp))
        try:
            results = resp.json().get("results") or []
        except (ValueError, AttributeError):
            results = []
        by_cell = {
            row.get("cell"): [b["id"] for b in row.get("boundaries") or [] if b.get("type") == "country"]
            for row in results
        }
        own = by_cell.pop(cell, [])
        found = own or [c for ids in by_cell.values() for c in ids]
        if found:
            return str(Counter(found).most_common(1)[0][0]).upper()
        # On no boundary but inside coverage: place by a boundaryless country's box.
        lat, lng = h3.cell_to_latlng(cell)
        held: dict[str, list[float]] = {
            c["code"]: c["bbox"]
            for c in (await self.catalog()).get("countries", [])
            # Only a country the catalog says has none: an entry without
            # `layers` would otherwise read as boundaryless.
            if ((c.get("layers") or {}).get("divisions") or {}).get("available") is False
            and _in_box(c.get("bbox"), lat, lng)
        }
        # A box inside every other holding the point is a country inside its
        # neighbour's extent (Uruguay in Argentina's): the point is in it.
        inner = [code for code, box in held.items() if all(_within(box, b) for b in held.values())]
        if len(inner) == 1:
            return inner[0]
        if held:
            raise DataApiError(
                f"({lat:.5f}, {lng:.5f}) lies within {' and '.join(held)}, which the Data "
                "API serves without boundaries to tell apart; pass the right one as "
                "`country`."
            )
        return None

    async def has_poi_data(self, country: str) -> bool:
        """False only for a country the catalog lists without a places layer."""
        entry = await self.catalog_country(country)
        if entry is None:
            return True
        places = (entry.get("layers") or {}).get("places")
        return True if places is None else bool(places.get("available"))

    async def has_transit_data(self, country: str) -> bool:
        """Whether the country carries public-transport data. A catalog that
        leaves the country out, or marks it unverified, is checked against the
        country's own page."""
        entry = await self.catalog_country(country) or {}
        transport = (entry.get("layers") or {}).get("transport")
        if transport is not None and entry.get("verified") is not False:
            return bool(transport.get("available"))
        return bool(await self.transit_modes(country=country))

    async def categories(self, *, country: str | None) -> dict[str, Any]:
        """GET /v1/categories → the POI taxonomy (groups → categories → detail)."""
        return await self._request("GET", "/v1/categories", params={"country": country})

    async def catalog(self) -> dict[str, Any]:
        """GET /v1/catalog → every served country's tier, layers and their source
        ids, `last_refreshed` (the country's POI build, null when unstamped),
        and the publisher, licence and vintage of each source. Tier and layers
        are what the country's data carries, unless `verified` is false.
        Cached for `CATALOG_TTL_S` once a whole document comes back,
        `CATALOG_UNVERIFIED_TTL_S` when a country is unverified."""
        async with self._catalog_lock:
            if self._catalog is not None and _clock() - self._catalog_at < self._catalog_ttl:
                return self._catalog
            try:
                data = await self._request("GET", "/v1/catalog", timeout=30.0)
            except DataApiError:
                # A stale catalog beats none while the Data API cannot answer.
                if self._catalog is not None:
                    return self._catalog
                raise
            # A catalog with no countries, or with every country unstamped, is
            # served this once but not kept, so the next call asks again.
            countries = data.get("countries") or []
            if any(c.get("last_refreshed") for c in countries):
                # A missing `verified` reads as verified.
                unverified = any(c.get("verified") is False for c in countries)
                self._catalog, self._catalog_at = data, _clock()
                self._catalog_ttl = CATALOG_UNVERIFIED_TTL_S if unverified else CATALOG_TTL_S
            return data

    async def catalog_country(self, country: str) -> dict[str, Any] | None:
        """One country's catalog entry, or None when the catalog does not list it."""
        country = country.upper()
        entries: list[dict[str, Any]] = (await self.catalog()).get("countries", [])
        return next((c for c in entries if c.get("code") == country), None)

    async def population_aggregate(self, cells: list[str], *, country: str | None) -> Census:
        """POST /v1/demographics/cells with `group_by=all` → the population and
        census over `cells`, in one request since its weighted means cannot be
        rebuilt from chunks."""
        first = next((c for c in cells if h3.is_valid_cell(c)), None)
        resolution = h3.get_resolution(first) if first else POPULATION_RESOLUTION
        _check_area_size(
            len(cells),
            population_max_cells(resolution),
            unit=f"cells at resolution {resolution}",
            use="this server will fetch population for there",
            fix="Use a smaller area (e.g. a child division, or intersect it with one via `combine`).",
        )
        payload = await self._request(
            "POST", "/v1/demographics/cells", json={"cells": cells, "group_by": "all"}
        )
        [total] = payload.get("results") or [{}]
        return _census(total, (payload.get("sources") or {}).get("census") or [], country)

    async def population_cells(self, cells: list[str], *, country: str | None) -> dict[str, Census]:
        """POST /v1/demographics/cells → each cell's population and census. Rows
        are res 9 alone, so a coarser cell is built from its res-9 children
        (`_merge_rows`). A cell the Data API holds no row for is absent."""
        _check_area_size(
            _res9_span(cells),
            TOTAL_MAX_FINE_CELLS,
            unit="res-9 cells",
            use="this server will fetch population for per cell",
        )
        coarse = {
            child: cell
            for cell in cells
            if h3.get_resolution(cell) < POPULATION_RESOLUTION
            for child in h3.cell_to_children(cell, POPULATION_RESOLUTION)
        }
        fine = [c for c in cells if h3.get_resolution(c) >= POPULATION_RESOLUTION] + list(coarse)
        rows: dict[str, Census] = {}
        children: dict[str, list[Census]] = defaultdict(list)
        # One full page per request, so no cursor.
        for chunk in _slices(fine):
            payload = await self._request(
                "POST", "/v1/demographics/cells", json={"cells": chunk, "limit": len(chunk)}
            )
            sources = (payload.get("sources") or {}).get("census") or []
            for r in payload.get("results") or []:
                census = _census(r, sources, country)
                if r["cell"] in coarse:
                    children[coarse[r["cell"]]].append(census)
                else:
                    rows[r["cell"]] = census
        rows.update((cell, _merge_rows(kids)) for cell, kids in children.items())
        return rows

    async def place_counts(
        self,
        cells: list[str],
        *,
        group_by: Literal["cell", "all"] = "cell",
        category: str | None = None,
        include: str | None = None,
    ) -> list[dict[str, Any]]:
        """POST /v1/places/cells → place counts: a row per cell, in the order
        sent, or one total row with `group_by="all"`. `category` matches any
        of a place's categories, and `include="categories"` counts a place once
        under each category it lists. The country comes from the cells.
        """
        if not cells:
            return [{"count": 0}] if group_by == "all" else []
        self._refuse_oversize(cells, what="place counts")
        body = {
            "cells": cells,
            "resolution": h3.get_resolution(cells[0]),
            "group_by": group_by,
            "category": category,
            "include": include,
            "limit": PAGE_ROWS,
        }
        # At most a row per cell sent, so the pages are bounded by the cells.
        return await self._every_page(
            "POST",
            "/v1/places/cells",
            body,
            max_pages=len(cells) // PAGE_ROWS + 1,
            too_many=UNAVAILABLE,
        )

    async def places(
        self,
        *,
        near: tuple[float, float] | None = None,
        radius_m: float | None = None,
        bbox: str | None = None,
        query: str | None = None,
        country: str | None = None,
        category: str | None = None,
        brand: str | None = None,
        verified: bool = False,
        limit: int,
    ) -> dict[str, Any]:
        """GET /v1/places as GeoJSON: nearest first within `radius_m` of
        `near`, best match first for `query` across `country`, or in `bbox`
        (south,west,north,east). `brand` matches as `BRAND_RULE` says.
        `truncated` says more may have matched than `limit`."""
        body = await self._request(
            "GET",
            "/v1/places",
            params={
                "near": None if near is None else f"{near[0]},{near[1]}",
                "radius_m": None if radius_m is None else round(radius_m),
                "bbox": bbox,
                "q": query,
                "country": country,
                "category": category,
                "brand": brand,
                "verified": True if verified else None,
                "limit": limit,
                "format": "geojson",
            },
        )
        # A name search returns one page without a cursor, so a full page may be cut.
        full = query is not None and len(body.get("features") or []) >= limit
        return {**body, "truncated": body.get("next_cursor") is not None or full}

    async def place(self, poi_id: str, *, country: str) -> dict[str, Any]:
        """GET /v1/places/{id} → one place's full record: `id` (`pl_<cc>_<uuid>`),
        `lat`, `lng`, `address` (street, city, postcode), `categories`,
        `verified_by`, `listed_by` and `updated_at` beside a list row's fields.
        A bare id takes the country's `pl_<cc>_` prefix."""
        if not poi_id.startswith("pl_"):
            poi_id = f"pl_{country.lower()}_{poi_id}"
        place_id = quote(poi_id, safe="")
        return await self._request("GET", f"/v1/places/{place_id}")

    def _refuse_oversize(self, cells: list[str], *, what: str) -> None:
        _check_area_size(
            len(cells),
            MAX_FETCH_CELLS,
            unit="cells",
            use=f"this server will fetch {what} for",
            fix="Use a smaller area (e.g. a child division) or a narrower category.",
        )

    def _chunks(self, cells: list[str], *, what: str) -> Iterator[list[str]]:
        self._refuse_oversize(cells, what=what)
        yield from _slices(cells)

    async def places_in_cells(
        self,
        cells: list[str],
        *,
        category: str | None = None,
        brand: str | None = None,
        verified: bool = False,
    ) -> dict[str, Any]:
        """POST /v1/places in an area's cells, as GeoJSON: one full page,
        `truncated` when more may lie past it. The route takes res-9 cells
        alone (`_fine_cells`): one request."""
        # Counted before it is built, so a vast coarse area costs nothing.
        span = _res9_span(cells)
        if span > PLACES_MAX_CELLS:
            raise TooManyCells(span)
        fine = _fine_cells(cells)
        body = await self._request(
            "POST",
            "/v1/places",
            json={
                "cells": fine,
                "category": category,
                "brand": brand,
                "verified": True if verified else None,
                "limit": PAGE_ROWS,
                "format": "geojson",
            },
        )
        # A full page is read as possibly cut, with or without a cursor.
        full = len(body.get("features") or []) >= PAGE_ROWS
        return {**body, "truncated": body.get("next_cursor") is not None or full}

    async def boundaries(
        self,
        *,
        country: str | None = None,
        q: str | None = None,
        parent: str | None = None,
        type: str | None = None,
    ) -> list[dict[str, Any]]:
        """GET /v1/boundaries → each boundary's `id`, `name`, `type` and
        `parent`, for those of `country`, named like `q` (the first page only,
        best match first) or inside `parent` at any depth. Follows every page,
        up to `MAX_PAGES` (the US holds about 30,000 rows)."""
        params = {
            "country": country and country.lower(),
            "q": q,
            "parent": parent,
            "type": type,
            "limit": PAGE_ROWS,
        }
        if q:
            rows: list[dict[str, Any]] = (await self._request("GET", "/v1/boundaries", params=params)).get(
                "results"
            ) or []
            return rows
        return await self._every_page(
            "GET",
            "/v1/boundaries",
            params,
            max_pages=MAX_PAGES,
            too_many=f"More than {MAX_PAGES * PAGE_ROWS:,} boundaries match; ask for a smaller division.",
        )

    async def boundary_types(self, *, country: str) -> list[str]:
        """GET /v1/catalog/{country} → the boundary types the country has."""
        page = await self._request("GET", f"/v1/catalog/{country}")
        return (page.get("country") or {}).get("boundary_types") or []

    async def boundary(self, boundary_id: str) -> dict[str, Any]:
        """GET /v1/boundaries/{id}?include=cells → one boundary with its whole
        res-9 footprint as `cells`; `cells` is None past the Data API's
        100,000, where the boundary is read again without them."""
        boundary_id = quote(boundary_id, safe="")
        path = f"/v1/boundaries/{boundary_id}"
        try:
            resp = await self._send("GET", path, params={"include": "cells"})
        except httpx2.HTTPError as exc:
            raise _transport_error(exc) from exc
        if _error_code(resp) == "too_many_cells":
            return await self._request("GET", path) | {"cells": None}
        if not resp.is_success:
            raise DataApiError(_status_message(resp))
        found: dict[str, Any] = resp.json()
        return found

    async def boundary_populations(self, cells: list[str], *, type: str) -> list[dict[str, Any]]:
        """POST /v1/demographics/cells grouped by boundary `type` → a row per
        boundary of that type `cells` fall in: its `boundary`, `population`,
        `census` and `cell_count`. The cells in no such boundary come as a
        last row with a null `boundary`, dropped here."""
        payload = await self._request(
            "POST", "/v1/demographics/cells", json={"cells": cells, "group_by": type, "limit": PAGE_ROWS}
        )
        return [r for r in payload.get("results") or [] if r["boundary"]]

    async def custom_score_cells(
        self, cells: list[str], checks: dict[str, dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """POST /v1/custom-scores/cells → every res-9 cell in `cells` with each
        check's `{met, value}`; none where the country has no custom scores."""
        res9 = _res9_span(cells)
        use = "a single ranking can score"
        _check_area_size(len(cells), MAX_CELLS_PER_REQUEST, unit="cells", use=use)
        _check_area_size(res9, CUSTOM_SCORE_MAX_CELLS, unit="resolution-9 cells", use=use)
        body = {"cells": cells, "profile": {"checks": checks}, "limit": MAX_CELLS_PER_REQUEST}
        return await self._every_page(
            "POST",
            "/v1/custom-scores/cells",
            body,
            max_pages=res9 // MAX_CELLS_PER_REQUEST + 1,
            too_many=UNAVAILABLE,
        )

    async def custom_score_fields(self, *, country: str) -> list[str]:
        """GET /v1/catalog/{country} → the fields a custom-score check reads."""
        page = await self._request("GET", f"/v1/catalog/{country}")
        fields: list[str] = (page.get("custom_scores") or {}).get("fields", [])
        return fields

    async def transit_totals(self, cells: list[str]) -> dict[str, int]:
        """POST /v1/transport/transit/stations/cells and /lines/cells with
        `group_by=all` → the stations standing in `cells` and the distinct
        lines calling at them: one request each, however many cells."""
        _check_area_size(
            _res9_span(cells), TOTAL_MAX_FINE_CELLS, unit="res-9 cells", use="a transit total takes"
        )
        totals = {}
        for kind in ("stations", "lines"):
            page = await self._request(
                "POST",
                f"/v1/transport/transit/{kind}/cells",
                json={"cells": cells, "group_by": "all"},
            )
            [total] = page.get("results") or [{}]
            totals[kind] = int(total.get("count") or 0)
        return totals

    async def transit_modes(self, *, country: str) -> list[str]:
        """GET /v1/catalog/{country} → the country's transit modes, as the
        transit routes' `mode` filter takes them; empty without transit data."""
        page = await self._request("GET", f"/v1/catalog/{country}")
        return (page.get("country") or {}).get("modes") or []

    async def pt_search(self, query: str, *, country: str, limit: int) -> dict[str, Any]:
        """GET /v1/transport/transit/stations and /lines with `q` → `stations`
        and `lines` named like `query`, up to `limit` of each, best match first."""
        params = {"q": query, "country": country, "limit": limit}
        stations = await self._request("GET", "/v1/transport/transit/stations", params=params)
        lines = await self._request("GET", "/v1/transport/transit/lines", params=params)
        return {"stations": stations.get("results") or [], "lines": lines.get("results") or []}

    async def pt_station(self, station_id: str) -> dict[str, Any]:
        """GET /v1/transport/transit/stations/{id} → one station with the
        stations next to it (`nearby`, nearest first), and as `lines` the lines
        calling there with their frequencies (`/lines?serves=`, a second
        request). The id is the route's own (`st_gb_218003af11f9`)."""
        sid = quote(station_id, safe="")
        record = await self._request("GET", f"/v1/transport/transit/stations/{sid}")
        lines = await self._request(
            "GET", "/v1/transport/transit/lines", params={"serves": station_id, "limit": 10_000}
        )
        return {**record, "lines": lines.get("results") or []}

    async def pt_line(self, line_id: str) -> dict[str, Any]:
        """GET /v1/transport/transit/lines/{id} → one line with its frequencies
        and `stops` in order along its main run, those off it (no `sequence`)
        last."""
        lid = quote(line_id, safe="")
        record = await self._request("GET", f"/v1/transport/transit/lines/{lid}")
        record["stops"] = sorted(
            record.get("stops") or [], key=lambda s: (s.get("sequence") is None, s.get("sequence") or 0)
        )
        return record

    async def stations_near(
        self, *, lat: float, lng: float, radius_m: int, limit: int, mode: str | None = None
    ) -> list[dict[str, Any]]:
        """GET /v1/transport/transit/stations?near= → the stations within
        `radius_m`, nearest first; only those served by `mode` (a
        `transit_modes` name) when given."""
        payload = await self._request(
            "GET",
            "/v1/transport/transit/stations",
            params={"near": f"{lat},{lng}", "radius_m": radius_m, "limit": limit, "mode": mode},
        )
        rows: list[dict[str, Any]] = payload.get("results") or []
        return rows

    async def road_access(
        self,
        *,
        near: tuple[float, float] | None = None,
        radius_m: float | None = None,
        bbox: str | None = None,
        type: str | None = None,
        limit: int,
    ) -> dict[str, Any]:
        """GET /v1/transport/roads/access → motorway entries and exits (one of
        them when `type` is `entry` or `exit`), nearest first within `radius_m`
        of `near` (each with its `distance_m`), or in `bbox`
        (south,west,north,east). One page: `truncated` when more lie past
        `limit`; a box holding more is refused (`too_many_results`), never cut."""
        page = await self._request(
            "GET",
            "/v1/transport/roads/access",
            params={
                "near": None if near is None else f"{near[0]},{near[1]}",
                "radius_m": None if radius_m is None else round(radius_m),
                "bbox": bbox,
                "type": type,
                "limit": limit,
            },
        )
        return {"results": page.get("results") or [], "truncated": bool(page.get("next_cursor"))}

    async def walkable_cells(self, cells: list[str], *, target: str) -> set[str]:
        """POST /v1/proximity/cells with `within` → which of `cells` lie within a
        `WALK_S` walk of a `target`, the route's own name for a kind of stop.
        Raises where the reach has no data for the cells, which would otherwise
        read as nobody covered."""
        # Res-9 index: coarser ids match nothing and would read as uncovered.
        _require_resolution(
            cells,
            (POPULATION_RESOLUTION,),
            layer="Transit coverage",
            max_cells=MAX_FETCH_CELLS,
        )
        found: set[str] = set()
        for chunk in self._chunks(cells, what="transit coverage"):
            page = await self._request(
                "POST",
                "/v1/proximity/cells",
                json={
                    "cells": chunk,
                    "within": f"walk.{target}:{WALK_S}",
                    "limit": len(chunk),
                },
            )
            if page.get("next_cursor"):
                raise DataApiError(UNAVAILABLE)
            found |= {r["cell"] for r in page.get("results") or []}
        if not found:
            # No cell covered: a total over them answers a row where the reach
            # has data, even for an empty moor, and nothing where it has none.
            page = await self._request(
                "POST",
                "/v1/proximity/cells",
                json={
                    "cells": cells,
                    "covered_by": f"walk.{target}:{WALK_S}",
                    "group_by": "all",
                },
            )
            if not page.get("results"):
                raise Unmeasurable("walking-reach data isn't available for these cells")
        return found

    async def national_coverage(self, country: str, *, target: str) -> float | None:
        """GET /v1/proximity/cells for the whole country → the percentage of its
        people within a `WALK_S` walk of a `target`; None where nobody is counted."""

        async def people(side: str) -> int:
            page = await self._request(
                "GET",
                "/v1/proximity/cells",
                params={
                    "country": country.lower(),
                    side: f"walk.{target}:{WALK_S}",
                    "group_by": "all",
                },
            )
            [total] = page.get("results") or [{}]
            return int(total.get("population") or 0)

        within, beyond = await asyncio.gather(people("within"), people("beyond"))
        return 100 * within / (within + beyond) if within + beyond else None

    async def coverage_by_boundary(self, country: str, *, type: str, target: str) -> list[BoundaryReach]:
        """GET /v1/proximity/cells grouped by boundary `type` → each boundary
        with its people within and beyond a `WALK_S` walk of a `target`. Empty
        where the reach has no data for the country."""

        async def side(name: str) -> dict[str, tuple[str, int]]:
            rows = await self._every_page(
                "GET",
                "/v1/proximity/cells",
                {
                    "country": country.lower(),
                    name: f"walk.{target}:{WALK_S}",
                    "group_by": type,
                    "limit": PAGE_ROWS,
                },
                max_pages=MAX_PAGES,
                too_many=f"More than {MAX_PAGES * PAGE_ROWS:,} {type} boundaries; pick a coarser type.",
            )
            return {
                r["boundary"]["id"]: (r["boundary"]["name"], int(r.get("population") or 0))
                for r in rows
                if r["boundary"]
            }

        within, beyond = await asyncio.gather(side("within"), side("beyond"))
        return [
            BoundaryReach(
                id=id, name=name, within=within.get(id, (name, 0))[1], beyond=beyond.get(id, (name, 0))[1]
            )
            for id, (name, _) in (beyond | within).items()
        ]

    async def land_cover(self, cells: list[str]) -> dict[str, Any]:
        """POST /v1/open-spaces/cells (per-cell open space, green cover) and
        /v1/open-spaces (the public spaces reaching `cells`, largest first)."""
        _require_resolution(
            cells,
            (POPULATION_RESOLUTION,),
            layer="Land cover",
            max_cells=MAX_FETCH_CELLS,
        )
        rows: list[dict[str, Any]] = []
        for chunk in self._chunks(cells, what="land cover"):
            payload = await self._request(
                "POST", "/v1/open-spaces/cells", json={"cells": chunk, "limit": len(chunk)}
            )
            rows += payload.get("results") or []
        # One page of spaces; a full page makes the count a floor.
        spaces = await self._request(
            "POST", "/v1/open-spaces", json={"cells": cells, "sort": "-area_m2", "limit": PAGE_ROWS}
        )
        return {"cells": rows, "spaces": spaces.get("results") or []}

    async def environment_aggregate(self, cells: list[str]) -> dict[str, Any]:
        """POST /v1/neighbourhood/cells with `group_by=all` → noise, air quality,
        flood, deprivation, broadband and crime over `cells` as one row, with
        the `sources` behind each. A layer that reached none of them is null.
        """
        _require_resolution(
            cells,
            (POPULATION_RESOLUTION,),
            layer="Environment",
            max_cells=ENVIRONMENT_MAX_CELLS,
        )
        _check_area_size(
            len(cells),
            ENVIRONMENT_MAX_CELLS,
            unit="cells",
            use="this server will fetch the environment layers for",
        )
        payload = await self._request(
            "POST", "/v1/neighbourhood/cells", json={"cells": cells, "group_by": "all"}
        )
        [total] = payload.get("results") or [{}]
        return {**total, "sources": payload.get("sources") or {}}

    async def environment_cells(self, cells: list[str]) -> list[dict[str, Any]]:
        """POST /v1/neighbourhood/cells → each cell's environment layer blocks,
        keyed `cell`; a null block was not assessed."""
        rows: list[dict[str, Any]] = []
        for chunk in self._chunks(cells, what="the environment"):
            payload = await self._request(
                "POST", "/v1/neighbourhood/cells", json={"cells": chunk, "limit": len(chunk)}
            )
            rows += payload.get("results") or []
        return rows

    async def transit_in_cells(
        self, kind: Literal["stations", "lines"], cells: list[str]
    ) -> list[dict[str, Any]]:
        """POST /v1/transport/transit/stations or /lines → the stations standing
        in `cells`, or the lines calling at them, each once, every page."""
        _check_area_size(
            _res9_span(cells),
            TOTAL_MAX_FINE_CELLS,
            unit="res-9 cells",
            use="this server will list transit for",
        )
        fine = _fine_cells(cells)
        found: dict[str, dict[str, Any]] = {}
        for chunk in _slices(fine):
            # 100 pages is a million rows, far past any area's stops.
            rows = await self._every_page(
                "POST",
                f"/v1/transport/transit/{kind}",
                {"cells": chunk, "limit": MAX_CELLS_PER_REQUEST},
                max_pages=100,
                too_many=UNAVAILABLE,
            )
            found.update((r["id"], r) for r in rows)
        return list(found.values())
