"""Store lists as `market_share` and `coverage_overlap` take them, and what
both report about the searches behind them."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Annotated, Any

from pydantic import Field

from traveltime_mcp.clients.data_api import POPULATION_RESOLUTION, DataApiError
from traveltime_mcp.clients.traveltime import SCHEDULED_MODES, Mode
from traveltime_mcp.context import AppContext
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.resolution import cell_size
from traveltime_mcp.core.text import md_cell
from traveltime_mcp.core.timing import Timing
from traveltime_mcp.engine.countries import resolve_country
from traveltime_mcp.engine.matrix import UNSERVED
from traveltime_mcp.engine.retail import AgeBand, Demand, Reach, Store, catchment_origin
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import Area
from traveltime_mcp.tools.output import Basis, Missing, journey_basis
from traveltime_mcp.tools.params import BUDGET, LONG_RUN_POINTS, POINTS, RUN_MINUTES, run_too_long
from traveltime_mcp.tools.points import read_points, unique_ids

STORES = (
    f"{POINTS} A store may also be an `{{area_id}}`: a stored single-origin, single-band "
    "`isochrone` with the same `mode` and `max_minutes`; no new search is made."
)
Budget = Annotated[int, Field(description=BUDGET)]
Ages = Annotated[
    AgeBand | None,
    Field(
        description="Count only census residents of this age band as demand; default everyone. "
        "For another range pick the nearest band (25–40: `16-34`)."
    ),
]
ArrivalAtStore = Annotated[
    str | None,
    Field(description="Customers arriving at the store. As `departure_time`, for the time the journey ends."),
]

# Stores named, against searches sent: far, reused and shared-point stores
# cost none, so a list may name this many times the searches a call sends.
STORES_PER_SEARCH = 5


def search_cap(app: AppContext, long_run: bool) -> int | None:
    """The most searches one call sends; `long_run` lifts the cap."""
    return None if long_run else app.config.traveltime_hpm * RUN_MINUTES


def check_named(app: AppContext, param: str, named: int, *, long_run: bool, remedy: str) -> None:
    """Refuse a list naming more stores than one call reads."""
    searches = search_cap(app, long_run)
    most = LONG_RUN_POINTS if searches is None else STORES_PER_SEARCH * searches
    if named > most:
        raise InputError(
            f"{param}: {named:,} stores is past the {most:,} cap."
            + ("" if searches is None else run_too_long(named, app.config.traveltime_hpm, remedy))
        )


def _number(item: dict[str, Any], key: str, param: str) -> float | None:
    raw = item.get(key)
    try:
        return None if raw is None else float(raw)
    except (TypeError, ValueError):
        raise InputError(
            f"{param}: `{item['area_id']}` has {key} {raw!r}; a store weight is a number above 0."
        ) from None


async def read_stores(
    app: AppContext, items: list[dict[str, Any]], *, param: str, prefix: str
) -> tuple[list[Store], list[Missing]]:
    """`items` as stores: the points, then the stored catchments (`{area_id}`
    alone, not a `{category, area_id}` reference), each labelled by its name,
    id, or `prefix` and position."""

    def catchment(item: dict[str, Any]) -> bool:
        return "area_id" in item and not {"category", "brand"} & item.keys()

    stored = [i for i in items if catchment(i)]
    plain = [i for i in items if not catchment(i)]
    read = await read_points(app, plain, param=param, maximum=LONG_RUN_POINTS, minimum=0)
    stores = [Store(p, md_cell(p.name or p.id or "")) for p in read.points]
    for item in stored:
        ref = str(item["area_id"])
        area = app.store.require_area(ref)
        origin = catchment_origin(ref, area)
        point = replace(
            origin,
            id=None if item.get("id") is None else str(item["id"]),
            name=item.get("name"),
            size=_number(item, "size", param),
            attractiveness=_number(item, "attractiveness", param),
        )
        stores.append(Store(point, md_cell(point.name or point.id or ""), ref, area))
    return [replace(s, label=s.label or f"{prefix}{i}") for i, s in enumerate(stores, start=1)], read.missing


def unique_labels(stores: Sequence[Store]) -> list[Store]:
    """`stores` with each label once: a repeat gets its count, `Leeds (2)`."""
    labels = unique_ids([s.label for s in stores], "")
    return [replace(s, label=label) for s, label in zip(stores, labels, strict=True)]


def check_weights(param: str, stores: Iterable[Store]) -> None:
    """Refuse an `attractiveness` or `size` the gravity model cannot raise to
    `alpha`: NaN poisons every share, infinity starves every other store."""
    for s in stores:
        for key, value in (("attractiveness", s.point.attractiveness), ("size", s.point.size)):
            if value is not None and not (math.isfinite(value) and value > 0):
                raise InputError(
                    f"{param}: {s.label} has {key} {value:g}. A store weight must be a finite number "
                    "greater than 0 — pass one, or omit the key."
                )


def stored_areas(param: str, stores: Iterable[Store]) -> list[tuple[str, str, Area]]:
    """The stores standing in for a stored catchment, as (subject, id, area)."""
    return [
        (f"{param}: {s.label}", s.area_id, s.area)
        for s in stores
        if s.area_id is not None and s.area is not None
    ]


async def run_country(
    app: AppContext, *, given: str | None, stored: Iterable[tuple[str, str, Area]], at: Point
) -> tuple[str | None, str | None]:
    """The country demand is read in, or None and why: who wins and who
    reaches where are travel time alone, so only the demand is lost."""
    countries = [(ref, area.country) for _, ref, area in stored if area.country]
    for ref, code in countries[1:]:
        if code != countries[0][1]:
            raise InputError(
                f"`{countries[0][0]}` is {countries[0][1]} but `{ref}` is {code}: one call reads one "
                "country's data. Run each country's stores separately."
            )
    try:
        found = await resolve_country(
            app.data_api(),
            app.countries,
            stored=countries[0][1] if countries else None,
            given=given,
            at=(at.lat, at.lng),
        )
    except DataApiError as exc:
        return None, str(exc)
    return found, None


def store_missing(reach: Reach, mode: Mode, unmeasured: str | None) -> list[Missing]:
    """The demand the Data API could not give, and the stores TravelTime would
    not search from: off the network, or where it doesn't serve searches."""
    out = [Missing(what="demand", why=unmeasured)] if unmeasured else []
    for stores, where, how in (
        (
            [s for s, unserved in reach.rejected if not unserved],
            f"off the {mode} network",
            "move the store onto a road, or try another mode",
        ),
        (
            [s for s, unserved in reach.rejected if unserved],
            f"where TravelTime doesn't serve {mode} searches ({UNSERVED})",
            "check the store is where it should be, or try another mode",
        ),
    ):
        if stores:
            one = len(stores) == 1
            out.append(
                Missing(
                    what=f"reach for {', '.join(s.label for s in stores)}",
                    why=f"{'it is' if one else 'they are'} {where}, so "
                    f"{'it reaches' if one else 'they reach'} nothing here",
                    how_to_get_it=how,
                )
            )
    return out


def store_basis(
    reach: Reach, timing: Timing, modes: Sequence[Mode], demand: Demand | None, notes: Iterable[str]
) -> Basis:
    """The basis of a store fan-out: one search per store bar those reusing a
    catchment or sharing a point."""
    said = [*(demand.caveats() if demand else []), *notes]
    if any(s.area is not None for s in reach.stores):
        said.append("any reused catchment keeps the settings it was built with")
    if reach.resolution != POPULATION_RESOLUTION:
        said.append(f"H3 resolution {reach.resolution}, cells {cell_size(reach.resolution)}")
    if timing.tier == "core" and any(m in SCHEDULED_MODES for m in modes):
        said.append("walking to stops and changes as the Core endpoint fixes them")
    return journey_basis(
        list(dict.fromkeys(modes)),
        timing,
        endpoint=timing.endpoint("H3"),
        resolution=reach.resolution,
        population_basis=demand.basis if demand else None,
        notes=said,
    )


def people_key(demand: Demand | None) -> str:
    """The metric demand counted in people goes under: everyone's, or one age band's."""
    return f"people_aged_{demand.ages}" if demand and demand.ages else "population"


def pct(part: float | None, whole: float | None) -> float | None:
    return round(100 * part / whole, 1) if part is not None and whole else None


def groups_note(result_id: str, what: str, example: str) -> str:
    return f"each {what} works as an area_id: `{result_id}/{example}`, or `{result_id}` for all"
