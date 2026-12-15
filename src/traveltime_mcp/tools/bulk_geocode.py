"""A file of postcodes or addresses placed into a stored `points` result.

A row that already has coordinates keeps them. Every other row (a postcode, a
postcode district or an address) goes to the TravelTime geocoder, one query
per distinct value. UK postcodes are checked, because the geocoder's best
guess for a bad one can lie in another country: a full postcode or a district
is searched in GB and accepted only when the match is in it, and an address
with a full postcode falls back to that postcode when its match lies outside
it and the postcode is found. Every row is placed or reported.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import h3

from traveltime_mcp.clients.traveltime import (
    GEOCODER_RPM,
    GeocodeMatch,
    TravelTimeClient,
    TravelTimeRequestError,
)
from traveltime_mcp.core.geo import validate_lat_lng
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.text import words
from traveltime_mcp.engine.geocode import (
    in_district,
    in_postcode,
    uk_district,
    uk_postcode,
    without_postcodes,
)
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import Unplaced
from traveltime_mcp.results.store import ResultStore
from traveltime_mcp.tools.points import (
    GEOCODED,
    MAX_ROWS_NAMED,
    FileRead,
    cell,
    cell_text,
    load_file,
    parse_number,
    row_point,
    store_points,
)

# Geocoder requests one call sends, fallbacks included: the limiter's
# first-minute burst plus a minute at GEOCODER_RPM. Past it the rest are
# reported, and a second call picks them up.
MAX_GEOCODER_QUERIES = 2 * GEOCODER_RPM
# Queries in flight at once, so one file doesn't open thousands of connections.
_CONCURRENCY = 20
# A point is flagged when it lies this far from the middle of the rest, and
# `FAR_SPREAD` times further out than the file's points typically lie: a local
# list keeps the 100 km check, a national one flags only what falls outside it.
FAR_KM = 100
FAR_SPREAD = 4

Match = Literal["coordinates", "address", "postcode", "postcode_fallback", "postcode_district"]
Answer = GeocodeMatch | TravelTimeRequestError | None
Key = tuple[str, str | None]


@dataclass(frozen=True)
class _Lookup:
    """One row to geocode: the query, how it places the row, the country it is
    searched in, and the postcode or district its match must lie in."""

    number: int
    row: list[Any]
    query: str
    how: Match
    within: str | None
    must_be_in: str | None

    @property
    def key(self) -> Key:
        return self.query, self.within

    @property
    def fallback(self) -> Key:
        return self.must_be_in or "", self.within


@dataclass(frozen=True)
class _Placed:
    point: Point
    how: Match
    query: str | None = None
    matched: str | None = None


@dataclass
class BulkGeocode:
    read: FileRead
    points: list[Point] = field(default_factory=list)
    unplaced: list[Unplaced] = field(default_factory=list)
    by_match: dict[str, int] = field(default_factory=dict)
    geocoder_requests: int = 0
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)
    to_check: set[int] = field(default_factory=set)
    points_id: str | None = None


def _postcode_ending(address: str) -> str | None:
    """The last full UK postcode that ends a comma-separated part of `address`;
    "Apt B4 5th Ave" holds none."""
    found = [
        code
        for part in address.split(",")
        if (words := part.split()) and (code := uk_postcode(" ".join(words[-2:])) or uk_postcode(words[-1]))
    ]
    return found[-1] if found else None


def _in(match: GeocodeMatch, code: str) -> bool:
    """Whether `match` lies in the full postcode or district `code`."""
    return in_postcode(match, code) if " " in code else in_district(match, code)


def _row_list(rows: list[int]) -> str:
    more = len(rows) - MAX_ROWS_NAMED
    return ", ".join(map(str, rows[:MAX_ROWS_NAMED])) + (f" and {more} more" if more > 0 else "")


def far_rows(points: dict[int, Point]) -> list[int]:
    """The rows whose points lie far outside the rest: more than `FAR_KM` from
    their middle, and `FAR_SPREAD` times further than the file's points
    typically lie. Needs a few points for there to be a middle."""
    if len(points) < 5:
        return []
    middle = (
        statistics.median(p.lat for p in points.values()),
        statistics.median(p.lng for p in points.values()),
    )
    km = {n: h3.great_circle_distance(middle, (p.lat, p.lng), unit="km") for n, p in points.items()}
    limit = max(FAR_KM, FAR_SPREAD * statistics.median(km.values()))
    return [n for n, d in km.items() if d > limit]


async def _ask(tt: TravelTimeClient, keys: list[Key], answers: dict[Key, Answer]) -> None:
    """Each (query, country) not yet in `answers`, `_CONCURRENCY` at a time;
    a failure is kept as the answer, so one bad query can't sink the file."""
    gate = asyncio.Semaphore(_CONCURRENCY)

    async def one(key: Key) -> None:
        async with gate:
            try:
                matches = await tt.geocode(key[0], country=key[1], limit=1)
                answers[key] = matches[0] if matches else None
            except TravelTimeRequestError as exc:
                answers[key] = exc

    await asyncio.gather(*(one(k) for k in sorted(set(keys)) if k not in answers))


async def geocode_file(
    store: ResultStore,
    tt: TravelTimeClient | None,
    item: dict[str, Any],
    *,
    country: str | None = None,
) -> BulkGeocode:
    """Place every row of the file `item` names; without a geocoder (`tt`) only
    the rows with coordinates."""
    started = time.monotonic()
    read, table, columns = await load_file(item, param="file")
    if not ({"lat", "lng"} <= columns.keys() or not columns.keys().isdisjoint(GEOCODED)):
        named = {columns.get("id"), columns.get("name")}
        free = next((h for i, h in enumerate(table.headers) if h and i not in named), "")
        raise InputError(
            f"{read.name}: no column to place the rows by. Name one with `columns`: "
            "`postcode`, `address` or `town`, or `lat` and `lng`, e.g. "
            f'{{"address": {json.dumps(free or "Address")}}}; '
            f"the columns are {', '.join(repr(h) for h in table.headers if h) or 'none'}."
        )
    result = BulkGeocode(read=read)
    uk = country is None or country.upper() in ("GB", "UK")

    def text(row: list[Any], key: str) -> str | None:
        return cell_text(cell(row, columns.get(key)))

    placed: dict[int, _Placed] = {}
    lookups: list[_Lookup] = []
    for number, row in table.rows:
        lat, lng = parse_number(cell(row, columns.get("lat"))), parse_number(cell(row, columns.get("lng")))
        if lat is not None and lng is not None and not validate_lat_lng(lat, lng):
            placed[number] = _Placed(row_point(row, number, columns, read, lat=lat, lng=lng), "coordinates")
            continue
        raw = text(row, "postcode")
        address, town = text(row, "address") or "", text(row, "town")
        # Present only as a whole comma-separated part, bar a postcode: "Bath" is
        # not in "4 Bath Road", "London" is in "London SW1A 2AA".
        if town and words(town) not in [words(without_postcodes(part)) for part in address.split(",")]:
            address = f"{address}, {town}" if address else town
        if address and raw and raw.lower() not in address.lower():
            address = f"{address}, {raw}"
        if not raw and not address:
            result.unplaced.append(Unplaced(row=number, reason="no coordinates, postcode or address"))
            continue
        code = uk_postcode(raw) if uk else None
        if uk and not code and address:
            # No full postcode given: the address's own postcode is checked instead.
            code = _postcode_ending(address)
        district = uk_district(raw) if uk and not code else None
        within = country or ("GB" if code or district else None)
        if address:
            lookups.append(_Lookup(number, row, address, "address", within, code))
        elif district:
            lookups.append(_Lookup(number, row, district, "postcode_district", within, district))
        else:
            lookups.append(_Lookup(number, row, code or raw or "", "postcode", within, code))

    if lookups and tt is None:
        result.unplaced += [
            Unplaced(row=q.number, input=q.query, reason="needs the TravelTime geocoder (no credentials set)")
            for q in lookups
        ]
        lookups = []
    # The budget is on distinct queries: a repeated postcode costs nothing more.
    budget = set(list(dict.fromkeys(q.key for q in lookups))[:MAX_GEOCODER_QUERIES])
    result.unplaced += [
        Unplaced(
            row=q.number,
            input=q.query,
            reason=f"past {MAX_GEOCODER_QUERIES:,} distinct geocoder queries in one call; "
            "pass the file again with `rows` for the rest",
        )
        for q in lookups
        if q.key not in budget
    ]
    lookups = [q for q in lookups if q.key in budget]
    answers: dict[Key, Answer] = {}
    if tt is not None:
        await _ask(tt, [q.key for q in lookups], answers)

    def found(key: Key) -> GeocodeMatch | None:
        answer = answers.get(key)
        return answer if isinstance(answer, GeocodeMatch) else None

    # An address whose match lies outside its own postcode moves to the
    # postcode when the postcode is found in itself: a second, smaller round
    # sharing the call's query budget.
    outside = [
        q
        for q in lookups
        if q.how == "address"
        and q.must_be_in
        and (m := found(q.key)) is not None
        and not _in(m, q.must_be_in)
    ]
    unasked = list(dict.fromkeys(q.fallback for q in outside if q.fallback not in answers))
    if tt is not None:
        await _ask(tt, unasked[: MAX_GEOCODER_QUERIES - len(answers)], answers)
    # A postcode that errored moves the row too, to be reported rather than kept.
    moved: set[int] = set()
    kept: list[int] = []
    for q in outside:
        m = found(q.fallback)
        if isinstance(answers.get(q.fallback), TravelTimeRequestError) or (m and _in(m, q.fallback[0])):
            moved.add(q.number)
        else:
            kept.append(q.number)
    result.geocoder_requests = len(answers)

    errors = {str(a) for a in answers.values() if isinstance(a, TravelTimeRequestError)}
    all_failed = (
        bool(answers)
        and len(errors) == 1
        and all(isinstance(a, TravelTimeRequestError) for a in answers.values())
    )
    if all_failed:
        result.notes.append(f"every geocoder request failed: {next(iter(errors))}")

    for q in lookups:
        query, how = q.query, q.how
        if q.number in moved:
            query, how = q.fallback[0], "postcode_fallback"
        answer = answers.get((query, q.within))
        if not isinstance(answer, GeocodeMatch):
            if all_failed:
                reason = "geocoder error (every request failed; see the notes)"
            elif answer is not None:
                reason = f"geocoder error: {answer}"
            else:
                reason = "no match"
            result.unplaced.append(Unplaced(row=q.number, input=query, reason=reason))
            continue
        if q.must_be_in and how != "address" and not _in(answer, q.must_be_in):
            what = "UK postcode district" if how == "postcode_district" else "UK postcode"
            result.unplaced.append(
                Unplaced(
                    row=q.number,
                    input=query,
                    reason=f"not found as a {what} (mistyped, or retired?) — the geocoder's best "
                    f"match, {answer.name}, is elsewhere",
                )
            )
            continue
        point = row_point(q.row, q.number, columns, read, lat=answer.lat, lng=answer.lng)
        if raw := text(q.row, "postcode"):
            code = uk_postcode(raw) or uk_district(raw) or raw
            point = replace(point, extra={**point.extra, "postcode": code})
        placed[q.number] = _Placed(point, how, query, answer.name)

    hows = [p.how for p in placed.values()]
    if fell_back := hows.count("postcode_fallback"):
        result.notes.append(
            f"{fell_back} address(es) matched outside their own postcode, so they are placed at "
            "the postcode instead (`match`: postcode_fallback)"
        )
    if kept:
        result.notes.append(
            f"{len(kept)} address(es) matched outside their own postcode, which wasn't found on "
            f"its own, so they keep the address match: check row(s) {_row_list(sorted(kept))}"
        )
    if "postcode_district" in hows:
        result.notes.append(
            "a postcode district (`match`: postcode_district) is a whole area, not an address: "
            "its point is only roughly where the row is"
        )
    shared: dict[str, list[tuple[int, _Placed]]] = {}
    for number, p in placed.items():
        if p.how == "address" and p.matched:
            shared.setdefault(p.matched, []).append((number, p))
    clashes = sorted(n for same in shared.values() if len({p.query for _, p in same}) > 1 for n, _ in same)
    if clashes:
        result.notes.append(
            f"{len(clashes)} address(es) share one match (a street or place, not each address): "
            f"check row(s) {_row_list(clashes)}"
        )
    far = sorted(far_rows({n: p.point for n, p in placed.items()}))
    if far:
        shown = "; ".join(
            f"row {n} ({placed[n].matched or placed[n].query or 'from the file'})" for n in far[:5]
        )
        result.notes.append(
            f"{len(far)} point(s) placed over {FAR_KM} km from the rest — {shown}"
            + (f"; and {len(far) - 5} more" if len(far) > 5 else "")
            + ": check them before relying on them"
        )
    result.to_check = {*kept, *clashes, *far}
    for number in sorted(placed):
        p = placed[number]
        extra: dict[str, str | float | int] = {**p.point.extra, "match": p.how}
        if p.query:
            extra |= {"query": p.query, "matched": p.matched or ""}
        result.points.append(replace(p.point, extra=extra))
        result.by_match[p.how] = result.by_match.get(p.how, 0) + 1
    result.unplaced.sort(key=lambda u: u.row or 0)
    read.points = len(result.points)
    result.seconds = round(time.monotonic() - started, 1)
    if result.points:
        result.points_id = store_points(
            store,
            read,
            result.points,
            via="geocode",
            unplaced=result.unplaced,
            country=country,
        )
    return result
