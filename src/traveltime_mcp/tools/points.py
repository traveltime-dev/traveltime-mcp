"""Point lists as the tools take them, read into `Point`s: plain `{lat, lng}`
points; stored `{geo_id}`, `{points_id}` and `{pois_id}` results; the POIs of a
`{category, area_id}` or `{brand, area_id}`; and `{file}` items, a CSV, Excel
or GeoJSON file read here, server side, so its rows never pass through the
model. Every point says where it came from (`Point.source`), so a map pins a
place two results share once.

A file's columns are found by name and a `columns` mapping overrides the
guess; a row that can't be read is skipped and reported by its row number. A
file's points are stored as a `points_` result the next tool can take instead.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import stat
from collections.abc import Awaitable, Callable, Collection, Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from python_calamine import CalamineError, CalamineWorkbook

from traveltime_mcp.context import AppContext
from traveltime_mcp.core.geo import validate_lat_lng
from traveltime_mcp.core.points import Point
from traveltime_mcp.core.text import md_cell, plural
from traveltime_mcp.engine.countries import area_country
from traveltime_mcp.engine.pois import MAX_LIMIT, find_pois
from traveltime_mcp.errors import InputError
from traveltime_mcp.results.records import Geo, Poi, Points, Pois, Unplaced
from traveltime_mcp.results.store import ResultStore
from traveltime_mcp.tools.output import Missing

# A list of places is a few MB at most; this catches a wrong path before it is
# read whole. Excel compresses, so the limit is on the file, not the rows.
MAX_FILE_BYTES = 50 * 10**6
# Rows read from one file; no tool takes more points in one call.
MAX_ROWS = 100_000
# Rows of a skipped-row report named one by one; the rest are counted.
MAX_ROWS_NAMED = 20

_CSV_SUFFIXES = (".csv", ".tsv", ".txt")
_EXCEL_SUFFIXES = (".xlsx", ".xlsm", ".xls")
GEOJSON_SUFFIXES = (".geojson", ".json")

# Header aliases, compared after `_norm`. Postcode and address come before id,
# so "Post Code" is never taken for an id.
_ALIASES: dict[str, tuple[str, ...]] = {
    "lat": ("lat", "latitude", "y", "latdd", "latwgs84", "latitudewgs84", "decimallatitude"),
    "lng": (
        "lng",
        "lon",
        "long",
        "longitude",
        "x",
        "lngdd",
        "londd",
        "lonwgs84",
        "longitudewgs84",
        "decimallongitude",
    ),
    "postcode": ("postcode", "postalcode", "zip", "zipcode", "pcode", "postcodes", "eircode"),
    "address": (
        "address",
        "fulladdress",
        "addr",
        "streetaddress",
        "address1",
        "addressline1",
        "singlelineaddress",
    ),
    "town": ("town", "city", "locality", "posttown"),
    "id": ("id", "ref", "reference", "code", "key", "uid", "uuid"),
    "name": ("name", "label", "title"),
    "weight": ("weight", "demand", "population", "volume"),
}
# A place's own column ("Store") names it only in a list of places with no name
# column: in a list of people it is the place a person belongs to.
_PLACE_PARAMS = ("stores", "proposed", "candidates", "facilities", "networks")
_PLACE_NAMES = (
    "store",
    "site",
    "branch",
    "shop",
    "outlet",
    "venue",
    "practice",
    "school",
    "depot",
    "facility",
)
# `Point`'s number fields; all but `weight` are read only from a header spelt so.
_EXACT_NUMBERS = ("size", "capacity", "attractiveness", "rank")
_NUMBERS = ("weight", *_EXACT_NUMBERS)
# Columns `geocode` places a row by, and all that place a row rather than describe it.
GEOCODED = ("postcode", "address", "town")
_PLACING = ("lat", "lng", *GEOCODED)
# The reason a row with blank coordinates is skipped, which `geocode` can place.
_NO_COORDINATES = "no coordinates"
# Keys a reference is made of; the item's other keys ride onto each point it gives.
_REF_KEYS = frozenset(
    {
        "file",
        "sheet",
        "columns",
        "rows",
        "points_id",
        "pois_id",
        "geo_id",
        "category",
        "brand",
        "area_id",
        "verified",
        "lat",
        "lng",
    }
)

# The levers that shrink a category reference, named wherever one is too big.
_TIGHTEN = (
    "a smaller area, a narrower category (`taxonomy://categories` lists the detail "
    "leaves), or `verified: true` on the reference itself"
)
_BRAND_CHECK = (
    'check the brand (it matches its name and longer ones starting with it: "Costa", not '
    '"Costa Coffee"; `pois` with `query` shows a chain\'s name)'
)


@dataclass
class FileRead:
    """What one point file gave a tool call, for its report."""

    name: str
    path: str
    rows: int
    points: int
    param: str
    columns: dict[str, str] = field(default_factory=dict)
    skipped: list[Unplaced] = field(default_factory=list)
    sheet: str | None = None
    points_id: str | None = None
    row_range: tuple[int, int] | None = None
    # The file's last data row, whatever `row_range` took: where slices end.
    last_row: int | None = None

    @property
    def note(self) -> str:
        """What the file gave, from which columns, under what id."""
        where = f" (sheet {self.sheet!r})" if self.sheet else ""
        if self.row_range:
            where += f", rows {self.row_range[0]}–{self.row_range[1]}"
        used = ", ".join(f"{k}←{h!r}" for k, h in self.columns.items() if k not in GEOCODED)
        ids = (
            "ids from the file's own id column"
            if "id" in self.columns
            else "no id column, so each point's id is its row number (row_2 is the first data row)"
        )
        stored = f"; stored as `{self.points_id}`" if self.points_id else ""
        return (
            f"{self.param}: read {self.points:,} of {self.rows:,} rows from {self.name}{where} "
            f"— columns {used}; {ids}{stored}"
        )

    def geocode_advice(self) -> str:
        """How to geocode this file with what read it: its sheet and columns."""
        args = f"file={self.path!r}" + (f", sheet={self.sheet!r}" if self.sheet else "")
        args += f", columns={self.columns!r}" if self.columns else ""
        rows = " (it geocodes every row; `rows` is not one of its settings)" if self.row_range else ""
        return f"run `geocode` with {args}, then pass the `points_id` it returns in its place{rows}"

    def skipped_missing(self) -> Missing | None:
        if not self.skipped:
            return None
        named = [f"row {s.row} ({s.reason})" for s in self.skipped[:MAX_ROWS_NAMED]]
        more = len(self.skipped) - len(named)
        geocodable = any(k in self.columns for k in GEOCODED) and any(
            s.reason == _NO_COORDINATES for s in self.skipped
        )
        return Missing(
            what=f"{len(self.skipped):,} row(s) of {self.name}",
            why="; ".join(named) + (f"; and {more:,} more" if more > 0 else ""),
            how_to_get_it=self.geocode_advice()
            if geocodable
            else "fix those rows, or name the right columns with `columns`, and pass the file again",
        )


_reads: ContextVar[list[FileRead] | None] = ContextVar("point_file_reads", default=None)
_client_dirs: ContextVar[Callable[[], Awaitable[list[Path]]] | None] = ContextVar(
    "point_file_client_dirs", default=None
)


@contextmanager
def reading_files(client_dirs: Callable[[], Awaitable[list[Path]]]) -> Iterator[list[FileRead]]:
    """Collect the point files one tool call reads, resolving relative paths
    against `client_dirs` (the client's working directories) first."""
    reads: list[FileRead] = []
    token, dirs = _reads.set(reads), _client_dirs.set(client_dirs)
    try:
        yield reads
    finally:
        _reads.reset(token)
        _client_dirs.reset(dirs)


@dataclass(frozen=True)
class PointList:
    """A point list read into points, and what its references left out."""

    points: list[Point]
    # The country the stored references among them were made for.
    country: str | None = None
    # References that matched nothing, and those that may have missed some.
    empty: list[str] = field(default_factory=list)
    capped: list[str] = field(default_factory=list)

    @property
    def missing(self) -> list[Missing]:
        return [
            Missing(
                what=f"points for {ref}",
                why="no POI matched the reference",
                how_to_get_it="widen the category or brand, or use a larger area",
            )
            for ref in self.empty
        ] + [
            Missing(
                what=f"all of {ref}",
                why="the lookup stopped at a limit, so any count built on it is a minimum",
                how_to_get_it="use a smaller area, or a narrower category or brand",
            )
            for ref in self.capped
        ]


def _fields(item: dict[str, Any], *, param: str, index: int) -> dict[str, Any]:
    """An item's keys as `Point` fields: id, name and the numbers by name, any
    other value into `extra` (a list joined with commas)."""
    fields: dict[str, Any] = {}
    extra: dict[str, str | float | int] = {}
    for key, value in item.items():
        if value is None or key in _REF_KEYS:
            continue
        if key in ("id", "name"):
            fields[key] = str(value)
        elif key in _NUMBERS:
            if (number := parse_number(value)) is None:
                raise InputError(f"{param} item {index}: `{key}` is a number; got {value!r}.")
            fields[key] = number
        elif isinstance(value, str | int | float):
            extra[key] = value
        elif isinstance(value, list | tuple):
            extra[key] = ",".join(map(str, value))
    fields["extra"] = extra
    return fields


def _carry(
    points: list[Point], item: dict[str, Any], *, param: str, index: int, win: bool = False
) -> list[Point]:
    """`points` with the reference item's own keys filling what each lacks, or,
    with `win` (a `{geo_id}`, one place), replacing what it holds, so a `name`
    relabels a geocoded address."""
    given = _fields(item, param=param, index=index)
    extra = given.pop("extra")
    if not given and not extra:
        return points
    if win:
        return [replace(p, **given, extra={**p.extra, **extra}) for p in points]
    return [
        replace(
            p,
            **{k: v for k, v in given.items() if getattr(p, k) is None},
            extra={**extra, **p.extra},
        )
        for p in points
    ]


def point_of(item: dict[str, Any], *, param: str, index: int) -> Point:
    """A plain `{lat, lng}` item as a `Point`, refused by position when its
    coordinates are missing, not numbers, or off the globe."""
    try:
        lat, lng = float(item["lat"]), float(item["lng"])
    except (KeyError, TypeError, ValueError):
        raise InputError(
            f"{param} item {index} needs numeric lat and lng, or a geo_id, a "
            "{category, area_id} or {brand, area_id} reference, a {file} path (CSV, Excel or "
            f"GeoJSON), or a {{pois_id}} or {{points_id}}; it has "
            f"{', '.join(sorted(item)) or 'no keys'}. A point is e.g. "
            '`{"lat": 51.5074, "lng": -0.1278, "name": "Charing Cross"}`.'
        ) from None
    if (bad := validate_lat_lng(lat, lng, what=str(item.get("name") or "Point"))) is not None:
        raise InputError(bad)
    return Point(lat=lat, lng=lng, **_fields(item, param=param, index=index))


def _is_reference(item: dict[str, Any]) -> bool:
    return (
        item.get("file") is not None
        or any(item.get(k) for k in ("points_id", "pois_id", "geo_id"))
        or bool((item.get("category") or item.get("brand")) and item.get("area_id"))
    )


async def read_points(
    app: AppContext,
    items: list[dict[str, Any]],
    *,
    param: str,
    maximum: int,
    minimum: int = 1,
    past_cap: str = "",
) -> PointList:
    """`items` read into points; refused (`check_count`) when they come to
    fewer than `minimum` or more than `maximum`, with `past_cap` (what else
    would get the list under the cap) added to a refusal for too many. Once
    the list is past `maximum`, no further reference is fetched."""
    found = PointList([])
    for index, item in enumerate(items, start=1):
        if not _is_reference(item):
            found.points.append(point_of(item, param=param, index=index))
        elif len(found.points) <= maximum:
            found.points.extend(await _expand(app, item, param=param, index=index, found=found))
    check_count(param, items, len(found.points), minimum=minimum, maximum=maximum, past_cap=past_cap)
    return replace(found, country=stored_country(app.store, items))


async def _expand(
    app: AppContext, item: dict[str, Any], *, param: str, index: int, found: PointList
) -> list[Point]:
    """The points a reference item gives, each carrying the item's own keys."""
    if item.get("file") is not None:
        return await _file_points(app, item, param=param, index=index)
    store = app.store
    described = f"{param} {_ref_text(item)}"
    if points_id := item.get("points_id"):
        ref = str(points_id)
        points = [
            p if p.source else replace(p, source=f"points:{ref}#{p.id}")
            for p in store.require(ref, Points).points
        ]
    elif geo_id := item.get("geo_id"):
        ref = str(geo_id)
        points = [replace(store.require(ref, Geo).point, id=ref, source=f"geo:{ref}")]
    elif pois_id := item.get("pois_id"):
        pois = store.require(str(pois_id), Pois)
        points = [_poi_point(f) for f in pois.features]
        if not points:
            found.empty.append(described)
        if pois.truncated:
            floor = "" if pois.count_exact else "at least "
            found.capped.append(
                f"{described}: only {len(points):,} of its {floor}{pois.count:,} POIs were stored"
            )
    else:
        points = await _area_pois(app, item, param=param, index=index, described=described, found=found)
    return _carry(points, item, param=param, index=index, win=bool(item.get("geo_id")))


async def _area_pois(
    app: AppContext,
    item: dict[str, Any],
    *,
    param: str,
    index: int,
    described: str,
    found: PointList,
) -> list[Point]:
    """The POIs of a `{category, area_id}` or `{brand, area_id}` reference."""
    verified = item.get("verified", False)
    if not isinstance(verified, bool):
        raise InputError(f"{param} item {index}: `verified` is true or false, not {verified!r}.")
    area_id = str(item["area_id"])
    area = app.store.require_area(area_id)
    data_api = app.data_api()
    country = await area_country(data_api, app.countries, area, ref=area_id)
    pois = await find_pois(
        data_api,
        country=country,
        area=area,
        category=str(item["category"]) if item.get("category") else None,
        brand=str(item["brand"]) if item.get("brand") else None,
        verified=verified,
        limit=MAX_LIMIT,
    )
    points = [_poi_point(p) for p in pois.pois]
    if not points:
        found.empty.append(
            described + (f" ({country}'s data holds no POIs under it at all)" if pois.absent else "")
        )
    if not pois.exact:
        found.capped.append(f"{described}: only {len(points):,} read; more lie past the Data API's page")
    return points


def _poi_point(poi: Poi) -> Point:
    return Point(
        lat=poi.lat,
        lng=poi.lng,
        id=poi.id,
        name=poi.name,
        source=None if poi.id is None else f"poi:{poi.id}",
    )


def _ref_text(item: dict[str, Any]) -> str:
    """A category, brand or `pois_id` reference as the caller wrote it."""
    keys = ("category", "brand", "area_id", "pois_id")
    return "{" + ", ".join(f'{k}: "{item[k]}"' for k in keys if item.get(k)) + "}"


def _slices(param: str, count: int, maximum: int) -> str:
    """The `rows` slices that take a file past a cap in calls under it."""
    reads = _reads.get() or []
    last = max([count + 1, *(r.last_row or 0 for r in reads if r.param == param)])
    spans = [(start, min(start + maximum - 1, last)) for start in range(2, last + 1, maximum)]
    shown = ", then ".join(f'{{"file": …, "rows": "{a}-{b}"}}' for a, b in spans[:4])
    return shown + (f", and {len(spans) - 4} more" if len(spans) > 4 else "")


def _widen(items: Sequence[dict[str, Any]]) -> str:
    """How to make the references among `items` match more, by their kinds."""
    ways = []
    if any(i.get("category") for i in items):
        ways.append("widen the category (`taxonomy://categories/{country}` shows which ids are populated)")
    if any(i.get("brand") for i in items):
        ways.append(_BRAND_CHECK)
    if any(i.get("pois_id") for i in items):
        ways.append("search again with `pois` for a result that holds POIs")
    text = "; ".join(ways) or "widen the references"
    return text[0].upper() + text[1:]


def check_count(
    param: str,
    items: Sequence[dict[str, Any]],
    count: int,
    *,
    minimum: int,
    maximum: int,
    past_cap: str = "",
) -> None:
    """Refuse a point list (`items`, which came to `count` points) outside
    `minimum..maximum`, quoting what breached it and the levers that shrink it.
    For a list built from several params, `param` names them together."""
    if minimum <= count <= maximum:
        return
    refs = " and ".join(
        _ref_text(i)
        for i in items
        if ((i.get("category") or i.get("brand")) and i.get("area_id")) or i.get("pois_id")
    )
    files = [
        str(i.get("file") or i.get("points_id"))
        for i in items
        if i.get("file") is not None or i.get("points_id")
    ]
    if count > maximum:
        if files:
            message = (
                f"{param}: {', '.join(files)} gave {count:,} points, past the {maximum:,} cap. "
                f"Take the file in slices, one call each: {_slices(param, count, maximum)}."
            )
        elif refs:
            message = (
                f"{param}: {refs} expanded to {count:,} points, past the {maximum:,} cap. "
                f"Narrow the reference — {_TIGHTEN} — or list the points yourself: search "
                "that area with `pois` and `export` prints their coordinates."
            )
        else:
            message = f"{param}: {count:,} points is past the {maximum:,} cap. Pass at most {maximum:,}."
        raise InputError(message + past_cap)
    if files and not count:
        raise InputError(
            f"{param}: no readable points in {', '.join(files)} — the rows skipped, and why, "
            "are listed with this reply."
        )
    if refs and not count:
        raise InputError(f"{param}: {refs} matched no POIs. {_widen(items)}, or use a larger area.")
    if refs:
        raise InputError(
            f"{param}: {refs} left {count:,} point(s), short of the {minimum} needed. "
            f"{_widen(items)}, use a larger area, or add points."
        )
    raise InputError(f"{param} needs at least {plural(minimum, 'point')}; got {count}.")


def stored_country(store: ResultStore, items: Iterable[dict[str, Any]]) -> str | None:
    """The country the stored `{area_id}`, `{geo_id}` and `{points_id}`
    references among `items` were made for, or None when none names one.
    Refused when two disagree: a study read under the wrong country counts zero."""
    first: tuple[str, str] | None = None
    for item in items:
        found = []
        if ref := item.get("area_id"):
            found.append((str(ref), store.require_area(str(ref)).country))
        if ref := item.get("geo_id"):
            found.append((str(ref), store.require(str(ref), Geo).country))
        if ref := item.get("points_id"):
            found.append((str(ref), store.require(str(ref), Points).country))
        for ref, country in found:
            if not country:
                continue
            if first is None:
                first = (country, ref)
            elif country != first[0]:
                raise InputError(
                    f"`{first[1]}` is {first[0]} but `{ref}` is {country}: every stored id in "
                    "one call must come from the same country."
                )
    return first[0] if first else None


def unique_ids(given: Sequence[str | None], prefix: str) -> list[str]:
    """Each point's own id, else `prefix` and its position; a repeat gets its
    count, so two rows with one id don't share one row of results."""
    seen: dict[str, int] = {}
    used: set[str] = set()
    out = []
    for i, raw in enumerate(given, start=1):
        base = label = (raw or "").strip() or f"{prefix}{i}"
        while label in used:
            seen[base] = seen.get(base, 1) + 1
            label = f"{base} ({seen[base]})"
        used.add(label)
        out.append(label)
    return out


def put_geo(store: ResultStore, point: Point, *, country: str | None) -> str:
    """Store a place as a `geo_` id, which a point list takes as `{geo_id}`."""
    name = md_cell(point.name) if point.name else "Unnamed place"
    return store.put(Geo(point=point, country=country), f"{name} ({point.lat:.5f}, {point.lng:.5f})")


async def resolve_path(raw: Any) -> Path:
    """The regular, readable point file `raw` names. A relative path is looked
    for in the client's working directories, then in this server's own."""
    if not isinstance(raw, str) or not raw.strip():
        raise InputError("`file` must be a path to a CSV, Excel or GeoJSON file.")
    given = Path(raw.strip()).expanduser()
    if given.is_absolute():
        candidates = [given]
    else:
        provider = _client_dirs.get()
        roots = [*(await provider() if provider else []), Path.cwd()]
        candidates = list(dict.fromkeys(root / given for root in roots))
    found = next((c for c in candidates if c.exists()), None)
    if found is None:
        looked = ", ".join(f"`{c.parent}`" for c in candidates)
        raise InputError(f"No file at {raw!r} (looked in {looked}). Pass the file's absolute path.")
    try:
        info = found.stat()
    except OSError as exc:
        raise InputError(f"Can't read {raw!r}: {exc.strerror or exc}.") from None
    if not stat.S_ISREG(info.st_mode):
        raise InputError(
            f"{raw!r} is not a regular file"
            + (" but a directory" if stat.S_ISDIR(info.st_mode) else "")
            + ": pass the path of one CSV, Excel or GeoJSON file."
        )
    if not os.access(found, os.R_OK):
        raise InputError(f"{raw!r} exists but this server may not read it (permissions).")
    if found.suffix.lower() not in (*_CSV_SUFFIXES, *_EXCEL_SUFFIXES, *GEOJSON_SUFFIXES):
        raise InputError(f"{found.name} is not a format this reads: pass a .csv, .xlsx, .xls or .geojson.")
    if info.st_size > MAX_FILE_BYTES:
        raise InputError(
            f"{found.name} is {info.st_size / 1e6:.0f} MB, past the {MAX_FILE_BYTES // 10**6} MB "
            "limit for a list of places. Check it is the right file, or cut it down."
        )
    return found


# A data row and its number as the user's spreadsheet shows it (the header is row 1).
Row = tuple[int, list[Any]]


@dataclass
class FileTable:
    """A sheet as read: its header and data rows."""

    headers: list[str]
    rows: list[Row]
    sheet: str | None = None
    # Rows no columns could make a point of (a GeoJSON polygon), with why.
    unusable: dict[int, str] = field(default_factory=dict)
    # The first row past `MAX_ROWS`, and how many rows were left unread.
    cut: tuple[int, int] | None = None
    # The file's last data row, whatever the `rows` slice took: where slices end.
    last_row: int | None = None


def _norm(header: Any) -> str:
    return "".join(c for c in str(header or "").lower() if c.isascii() and c.isalnum())


def _words(header: str) -> list[str]:
    return "".join(c if c.isascii() and c.isalnum() else " " for c in header.lower()).split()


def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def _json(path: Path) -> Any:
    try:
        return json.loads(_decode(path.read_bytes()))
    except json.JSONDecodeError as exc:
        raise InputError(f"{path.name} is not valid JSON: {exc}.") from None


def _capped(
    numbered: Iterable[Row], span: tuple[int, int] | None
) -> tuple[list[Row], tuple[int, int] | None, int | None]:
    """The rows in `span` (every row without one) up to `MAX_ROWS`, the cut
    (`FileTable.cut`), and the last row number seen."""
    rows: list[Row] = []
    first_cut, cut, last = 0, 0, None
    for number, row in numbered:
        last = number
        if span and not span[0] <= number <= span[1]:
            continue
        if len(rows) < MAX_ROWS:
            rows.append((number, row))
        else:
            first_cut, cut = first_cut or number, cut + 1
    return rows, (first_cut, cut) if cut else None, last


def _table(numbered: Iterable[Row], sheet: str | None, span: tuple[int, int] | None) -> FileTable:
    """A table from numbered rows: the first non-blank row is the header."""
    filled = ((n, list(r)) for n, r in numbered if any(v is not None and str(v).strip() for v in r))
    first = next(filled, None)
    if first is None:
        return FileTable([], [], sheet)
    rows, cut, last = _capped(filled, span)
    headers = [str(v).strip() if v is not None else "" for v in first[1]]
    return FileTable(headers, rows, sheet, cut=cut, last_row=last)


def _read_csv(path: Path, span: tuple[int, int] | None) -> FileTable:
    text = _decode(path.read_bytes())
    dialect: type[csv.Dialect] | csv.Dialect
    try:
        dialect = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel_tab if path.suffix.lower() == ".tsv" else csv.excel
    return _table(enumerate(csv.reader(io.StringIO(text), dialect), start=1), None, span)


def _read_excel(path: Path, sheet: str | int | None, span: tuple[int, int] | None) -> FileTable:
    try:
        with CalamineWorkbook.from_path(str(path)) as book:
            names = list(book.sheet_names)
            name = names[_pick_sheet(names, sheet, path.name)]
            data = book.get_sheet_by_name(name).to_python(skip_empty_area=False)
    except CalamineError as exc:
        raise InputError(f"Can't open {path.name} as an Excel workbook: {exc}.") from None
    return _table(enumerate(data, start=1), name, span)


def _pick_sheet(names: list[str], sheet: str | int | None, file: str) -> int:
    if sheet is None:
        return 0
    wanted = str(sheet).strip().lower()
    if wanted.isdigit():
        index = int(wanted) - 1  # the first sheet is 1, as a user counts them
        if 0 <= index < len(names):
            return index
    else:
        for i, name in enumerate(names):
            if name.strip().lower() == wanted:
                return i
    raise InputError(f"{file} has no sheet {sheet!r}; its sheets are {', '.join(map(repr, names))}.")


def _read_geojson(path: Path, span: tuple[int, int] | None) -> FileTable:
    """GeoJSON as a table: `lat` and `lng` from each Point, then its properties.
    A feature that isn't a Point keeps its row, to be reported, not dropped."""
    doc = _json(path)
    if isinstance(doc, dict) and doc.get("type") == "Feature":
        features = [doc]
    elif isinstance(doc, dict) and isinstance(doc.get("features"), list):
        features = doc["features"]
    else:
        raise InputError(f"{path.name} is not a GeoJSON FeatureCollection of points.")
    features = [f if isinstance(f, dict) else {} for f in features]
    props = [f.get("properties") or {} for f in features]
    keys = list(dict.fromkeys(k for p in props for k in p if _norm(k) not in ("lat", "lng")))
    numbered: list[Row] = []
    unusable: dict[int, str] = {}
    for number, (feature, p) in enumerate(zip(features, props, strict=True), start=1):
        geometry = feature.get("geometry") or {}
        coords = geometry.get("coordinates") or []
        if geometry.get("type") != "Point":
            unusable[number] = f"a {geometry.get('type') or 'no geometry'} feature, not a Point"
            coords = []
        lng, lat = (coords[0], coords[1]) if len(coords) >= 2 else (None, None)
        numbered.append((number, [lat, lng, *(p.get(k) for k in keys)]))
    rows, cut, last = _capped(numbered, span)
    return FileTable(["lat", "lng", *keys], rows, unusable=unusable, cut=cut, last_row=last)


def read_table(path: Path, sheet: str | int | None, span: tuple[int, int] | None) -> FileTable:
    """The file's sheet as a table of the rows in `span`, sliced before the
    `MAX_ROWS` cap so a slice past it still reads."""
    suffix = path.suffix.lower()
    if suffix in _EXCEL_SUFFIXES:
        return _read_excel(path, sheet, span)
    if suffix in GEOJSON_SUFFIXES:
        return _read_geojson(path, span)
    return _read_csv(path, span)


def detect_columns(
    headers: list[str], mapping: dict[str, str] | None = None, *, places: bool = False
) -> dict[str, int]:
    """Which column holds each field, by index. `mapping` ({field: header})
    wins; it may name any field, carried onto each point under that name."""
    found: dict[str, int] = {}
    normed = [_norm(h) for h in headers]
    for key, header in (mapping or {}).items():
        if not isinstance(header, str) or not header.strip():
            raise InputError(f"columns.{key} must name a column header.")
        exact = [i for i, h in enumerate(headers) if h.strip().lower() == header.strip().lower()]
        loose = [i for i, h in enumerate(normed) if h == _norm(header)]
        if not (exact or loose):
            raise InputError(
                f"columns.{key} names {header!r}, but the columns are "
                f"{', '.join(repr(h) for h in headers if h) or 'none'}."
            )
        found[key] = (exact or loose)[0]
    taken = set(found.values())

    def free(wanted: Collection[str], keys: list[str]) -> int | None:
        """The first column not taken yet whose key is one of `wanted`."""
        return next((i for i, k in enumerate(keys) if i not in taken and k in wanted), None)

    # "Customer ID", "Store name": the last word is the field.
    last_words = [(_words(h) or [""])[-1] for h in headers]
    for key, aliases in _ALIASES.items():
        if key in found:
            continue
        hit = free(aliases, normed)
        if hit is None and key in ("id", "name"):
            hit = free(("id", "ref", "code") if key == "id" else ("name",), last_words)
        if hit is None and key == "name" and places:
            hit = free(_PLACE_NAMES, normed)
        if hit is None and key in ("lat", "lng"):
            prefix = ("latitude", "lat") if key == "lat" else ("longitude", "lng", "lon")
            hits = [i for i, h in enumerate(normed) if i not in taken and h.startswith(prefix)]
            hit = hits[0] if len(hits) == 1 else None
        if hit is not None:
            found[key] = hit
            taken.add(hit)
    for key in _EXACT_NUMBERS:
        if key not in found and (hit := free((key,), normed)) is not None:
            found[key] = hit
    return found


def parse_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value) if math.isfinite(value) else None
    text = str(value).strip().replace("−", "-")
    if "," in text and "." not in text and text.count(",") == 1:
        text = text.replace(",", ".")  # a decimal comma, as in 51,5074
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def cell_text(value: Any) -> str | None:
    if isinstance(value, float) and value.is_integer():
        value = int(value)  # Excel stores 1042 as 1042.0
    text = str(value).strip() if value is not None else ""
    return text or None


def cell(row: list[Any], index: int | None) -> Any:
    return row[index] if index is not None and 0 <= index < len(row) else None


def row_point(
    row: list[Any], number: int, columns: dict[str, int], read: FileRead, *, lat: float, lng: float
) -> Point:
    """A point from a row: its id (the file's own, else its row number, so
    results join back onto the sheet), name, numbers and mapped columns."""
    ident = cell_text(cell(row, columns.get("id")))
    fields: dict[str, Any] = {}
    extra: dict[str, str | float | int] = {"row": number}
    for key, index in columns.items():
        if key in (*_PLACING, "id", "name"):
            continue
        value = cell(row, index)
        number_value = parse_number(value)
        if key in _NUMBERS:
            fields[key] = number_value
        elif (text := cell_text(value)) is not None:
            extra[key] = text if number_value is None else number_value
    return Point(
        lat=lat,
        lng=lng,
        id=ident or f"row_{number}",
        name=cell_text(cell(row, columns.get("name"))) or ident,
        source=f"file:{read.path}#{read.sheet or ''}#{number}",
        extra=extra,
        **fields,
    )


def _row_points(
    table: FileTable, columns: dict[str, int], read: FileRead
) -> tuple[list[Point], list[Unplaced]]:
    """Each readable row as a point, and each unreadable one with its reason."""
    points: list[Point] = []
    skipped: list[Unplaced] = []
    for number, row in table.rows:
        raw_lat, raw_lng = cell(row, columns["lat"]), cell(row, columns["lng"])
        lat, lng = parse_number(raw_lat), parse_number(raw_lng)
        if number in table.unusable:
            skipped.append(Unplaced(row=number, reason=table.unusable[number]))
        elif lat is None or lng is None:
            blank = raw_lat in (None, "") and raw_lng in (None, "")
            reason = _NO_COORDINATES if blank else f"lat/lng {raw_lat!r}, {raw_lng!r} are not numbers"
            skipped.append(Unplaced(row=number, reason=reason))
        elif validate_lat_lng(lat, lng):
            swapped = abs(lng) <= 90 < abs(lat) <= 180
            skipped.append(
                Unplaced(
                    row=number,
                    reason=f"({lat:g}, {lng:g}) is off the globe"
                    + (" — are lat and lng swapped?" if swapped else ""),
                )
            )
        else:
            points.append(row_point(row, number, columns, read, lat=lat, lng=lng))
    return points, skipped


def row_range(raw: Any) -> tuple[int, int] | None:
    """`rows` as (first, last) spreadsheet row numbers: "2-501", "2:501" or
    [2, 501]. A slice lets a caller split a file past a tool's cap across calls."""
    if raw is None:
        return None
    parts = (
        list(raw)
        if isinstance(raw, list | tuple)
        else (str(raw).replace(":", "-").replace("–", "-").split("-"))
    )
    try:
        first, last = (int(p) for p in parts)
    except (TypeError, ValueError):
        raise InputError(
            'rows must be "first-last" row numbers as the sheet shows them (the header is '
            f'row 1), e.g. "2-501"; got {raw!r}.'
        ) from None
    if not 1 <= first <= last:
        raise InputError(f"rows {raw!r}: the first row must be at least 1 and not past the last.")
    return first, last


async def load_file(item: dict[str, Any], *, param: str) -> tuple[FileRead, FileTable, dict[str, int]]:
    """The file a `{file, sheet?, columns?, rows?}` item names, read as a table
    with its columns found, and its report so far (no points counted yet)."""
    path = await resolve_path(item.get("file"))
    span = row_range(item.get("rows"))
    table = read_table(path, item.get("sheet"), span)
    if not table.headers:
        raise InputError(f"{path.name} is empty: no header row and no data.")
    mapping = item.get("columns")
    if mapping is not None and not isinstance(mapping, dict):
        raise InputError('columns must map fields to headers, e.g. {"lat": "Latitude", "id": "Store code"}.')
    columns = detect_columns(table.headers, mapping, places=param.split(".")[0] in _PLACE_PARAMS)
    read = FileRead(
        name=path.name,
        path=str(path),
        rows=len(table.rows),
        points=0,
        param=param,
        columns={k: table.headers[i] for k, i in columns.items() if i < len(table.headers)},
        sheet=table.sheet,
        row_range=span,
        last_row=table.last_row,
    )
    if table.cut:
        first, count = table.cut
        read.skipped.append(
            Unplaced(row=first, reason=f"and the {count:,} rows after it: past the {MAX_ROWS:,}-row limit")
        )
    return read, table, columns


def store_points(
    store: ResultStore,
    read: FileRead,
    points: list[Point],
    *,
    via: Literal["file", "geocode"],
    unplaced: list[Unplaced],
    country: str | None = None,
) -> str:
    """Store a file's points as a `points` result: what `{points_id}` gives,
    what `export` writes and `make_map` draws."""
    where = f" [{read.sheet}]" if read.sheet else ""
    if read.row_range:
        where += f" rows {read.row_range[0]}–{read.row_range[1]}"
    summary = f"{len(points):,} points from {read.name}{where}"
    if unplaced:
        summary += f" ({len(unplaced):,} rows not placed)"
    return store.put(
        Points(
            label=read.name,
            via=via,
            points=tuple(points),
            unplaced=tuple(unplaced),
            path=read.path,
            sheet=read.sheet,
            country=country,
        ),
        summary,
    )


def _exported_pois(store: ResultStore, path: str) -> dict[str, str]:
    """A file this server exported from a POI search (`pois_<id>.csv`) holds
    that search's POIs under their own ids: each id's `poi:` source."""
    stored = store.get(Path(path).stem)
    if stored is None or not isinstance(stored.record, Pois):
        return {}
    return {f.id: f"poi:{f.id}" for f in stored.record.features if f.id is not None}


async def _file_points(app: AppContext, item: dict[str, Any], *, param: str, index: int) -> list[Point]:
    read, table, columns = await load_file(item, param=param)
    if "lat" not in columns or "lng" not in columns:
        where = next((k for k in GEOCODED if k in columns), None)
        if where:
            raise InputError(
                f"{read.name} has {where}{'es' if where == 'address' else 's'} "
                f"({table.headers[columns[where]]!r}) but no coordinates: {read.geocode_advice()}."
            )
        raise InputError(
            f"{read.name}: no latitude and longitude columns among "
            f"{', '.join(repr(h) for h in table.headers if h)}. Name them with `columns`, e.g. "
            '{"file": …, "columns": {"lat": "Y", "lng": "X"}}.'
        )
    points, skipped = _row_points(table, columns, read)
    exported = _exported_pois(app.store, read.path)
    points = [replace(p, source=exported[p.id]) if p.id in exported else p for p in points]
    # The stored points carry the item's own keys, as the call reads them.
    points = _carry(points, item, param=param, index=index)
    read.skipped = sorted([*skipped, *read.skipped], key=lambda s: s.row or 0)
    read.points = len(points)
    if points:
        read.points_id = store_points(
            app.store,
            read,
            points,
            via="file",
            unplaced=read.skipped,
        )
    if (reads := _reads.get()) is not None:
        reads.append(read)
    return points
