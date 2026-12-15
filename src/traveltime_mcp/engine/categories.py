"""The POI category catalogue, read live from the Data API.

`/v1/categories` answers the group → category → detail taxonomy with one
country's counts. The ids are the same in every country; only a live read for a
country says whether a category is populated there. When the Data API can't be
read, the bundled snapshot (ids and names, no counts) stands in, flagged as
such, to list ids only: never to refuse an id or to call a category empty.
"""

from __future__ import annotations

import difflib
import functools
import json
import string
import time
import weakref
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from traveltime_mcp.clients.data_api import DataApiClient, DataApiError
from traveltime_mcp.errors import InputError

TAXONOMY_TTL_S = 3600.0
# After a failed read the bundled list is served this long before asking again,
# so a call checking several references while the Data API is down waits once.
FAILED_RETRY_S = 60.0
# Ids are added over time: one missing from a copy older than this is looked
# for in a fresh read before it is refused.
RECHECK_AFTER_S = 60.0
DETAIL_PREFIX = "detail:"
# Ids listed as containing an unknown token, at most.
_MATCHES_SHOWN = 8
_BUNDLED = Path(__file__).with_name("bundled_categories.json")
_clock = time.monotonic


@functools.cache
def bundled() -> dict[str, Any]:
    """The bundled snapshot: its date (`snapshot`) and `groups`, without counts."""
    data: dict[str, Any] = json.loads(_BUNDLED.read_text(encoding="utf-8"))
    return data


@dataclass(frozen=True, slots=True)
class Taxonomy:
    groups: list[dict[str, Any]]
    # Where the counts are from; None on the bundled list.
    country: str | None
    live: bool
    # Why the bundled list stands in for a live read.
    why: str | None = None
    # Every id with its count at the broadest level it names (how the Data API
    # resolves a bare id); the detail leaves on their own; and each leaf that
    # names no broader level, with its category.
    _ids: dict[str, int | None] = field(init=False, repr=False, compare=False)
    _leaves: dict[str, int | None] = field(init=False, repr=False, compare=False)
    _leaf_of: dict[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        ids: dict[str, int | None] = {}
        leaves: dict[str, int | None] = {}
        leaf_of: dict[str, str] = {}
        for group in self.groups:
            ids.setdefault(group["id"], group.get("count"))
            for cat in group.get("categories", []):
                ids.setdefault(cat["id"], cat.get("count"))
                for leaf in cat.get("detail", []):
                    leaves.setdefault(leaf["id"], leaf.get("count"))
                    leaf_of.setdefault(leaf["id"], cat["id"])
        leaf_of = {leaf: cat for leaf, cat in leaf_of.items() if leaf not in ids}
        for leaf, count in leaves.items():
            ids.setdefault(leaf, count)
        object.__setattr__(self, "_ids", ids)
        object.__setattr__(self, "_leaves", leaves)
        object.__setattr__(self, "_leaf_of", leaf_of)

    def lookup(self, token: str) -> tuple[bool, int | None]:
        """Whether a filter token names an id here, and its count (None on the
        bundled list). `detail:` pins the token to the leaves."""
        ids = self._ids
        if token.startswith(DETAIL_PREFIX):
            ids, token = self._leaves, token.removeprefix(DETAIL_PREFIX)
        return token in ids, ids.get(token)

    def suggestions(self, token: str) -> list[str]:
        # Near-identical only (a typo or a plural): a looser lookalike reads as an answer.
        return difflib.get_close_matches(token.removeprefix(DETAIL_PREFIX), list(self._ids), n=3, cutoff=0.85)

    def label(self, id_: str) -> str:
        """`id_` as a hint lists it: a detail leaf says which category it is in."""
        cat = self._leaf_of.get(id_)
        return f"`{id_}`" if cat is None else f"`{id_}` (in `{cat}`)"


@dataclass(frozen=True, slots=True)
class CategoryCheck:
    # The refusal, when the live list lacks some of the filter's ids.
    unknown: str | None = None
    # The filter's ids, when the country has POIs under none of them.
    absent: tuple[str, ...] = ()


def absent_why(ids: Sequence[str], country: str) -> str:
    """Why a filter on `ids` finds nothing in `country`, from its live counts."""
    listed = ", ".join(f"`{i}`" for i in ids)
    return (
        f"the Data API holds no {listed} POIs in {country} at all — the id exists, "
        "but this country's data has none under it"
    )


def absent_how(country: str) -> str:
    """What to try instead of a category `country` has no POIs under."""
    return (
        f"a broader id (its category or group; `taxonomy://categories/{country}` "
        "has this country's counts), or another country"
    )


class CategoryCatalogue:
    """One client's taxonomies by country, each kept for `TAXONOMY_TTL_S`."""

    def __init__(self, data_api: DataApiClient) -> None:
        self._data_api = data_api
        self._live: dict[str | None, tuple[float, Taxonomy]] = {}
        self._failed: dict[str | None, tuple[float, str]] = {}

    async def _fresh(self, country: str | None, why: str | None = None) -> Taxonomy | None:
        """A new read, or None when it fails or one failed within
        `FAILED_RETRY_S`. A failure is kept with `why`, else the error, for the
        bundled list to say."""
        now = _clock()
        failed = self._failed.get(country)
        if failed and now - failed[0] < FAILED_RETRY_S:
            return None
        try:
            data = await self._data_api.categories(country=country)
            if not data.get("groups"):
                raise DataApiError("the Data API answered with an empty taxonomy")
        except DataApiError as exc:
            self._failed[country] = (now, why or str(exc))
            return None
        taxonomy = Taxonomy(data["groups"], country=country or data.get("country"), live=True)
        self._live[country] = (now, taxonomy)
        self._failed.pop(country, None)
        return taxonomy

    async def taxonomy(self, country: str | None = None) -> Taxonomy:
        """The live taxonomy with `country`'s counts, or without one, a country
        the catalog names as carrying places. A stale copy beats none while the
        Data API is down; failing that, the bundled list, saying why."""
        why = None
        if not country:
            try:
                country = await counts_country(self._data_api)
            except DataApiError as exc:
                # Asked anyway: without a country the Data API answers for its default.
                why = f"the data catalog could not be read to pick a country ({exc})"
        key = country.upper() if country else None
        held = self._live.get(key)
        if held and _clock() - held[0] < TAXONOMY_TTL_S:
            return held[1]
        if (fresh := await self._fresh(key, why)) is not None:
            return fresh
        if held:
            return held[1]
        return Taxonomy(bundled()["groups"], country=None, live=False, why=self._failed[key][1])

    async def check(self, category: str, country: str) -> CategoryCheck:
        """Hold a category filter against `country`'s live taxonomy. On the
        bundled list nothing is refused or flagged: the Data API has the last
        word on ids a stale snapshot would not know."""
        country = country.upper()
        taxonomy = await self.taxonomy(country)
        if not taxonomy.live:
            return CategoryCheck()
        tokens = _tokens(category)
        unknown = [t for t in tokens if not taxonomy.lookup(t)[0]]
        held = self._live.get(country)
        if unknown and (held is None or _clock() - held[0] >= RECHECK_AFTER_S):
            # Held a while, or kept through an outage: read again before
            # refusing, and leave it to the Data API if that fails.
            fresh = await self._fresh(country)
            if fresh is None:
                return CategoryCheck()
            taxonomy, held = fresh, self._live[country]
            unknown = [t for t in tokens if not taxonomy.lookup(t)[0]]
        if unknown:
            return CategoryCheck(unknown=_unknown_message(taxonomy, unknown))
        # A POI matches a filter on any of its ids, so the filter finds nothing
        # only when every id is at 0. Only counts inside `TAXONOMY_TTL_S` say so:
        # a copy kept through an outage may predate a rebuild.
        current = held is not None and held[1] is taxonomy and _clock() - held[0] < TAXONOMY_TTL_S
        if current and tokens and all(taxonomy.lookup(t)[1] == 0 for t in tokens):
            return CategoryCheck(absent=tuple(tokens))
        return CategoryCheck()


_catalogues: weakref.WeakKeyDictionary[DataApiClient, CategoryCatalogue] = weakref.WeakKeyDictionary()


def catalogue(data_api: DataApiClient) -> CategoryCatalogue:
    """The one catalogue for `data_api`, so its cache lives as long as the client."""
    if data_api not in _catalogues:
        _catalogues[data_api] = CategoryCatalogue(data_api)
    return _catalogues[data_api]


async def counts_country(data_api: DataApiClient) -> str | None:
    """A country to read taxonomy counts from when the caller names none: the
    one carrying places with the catalog's highest tier. The ids are the same
    everywhere; only the counts differ."""
    countries = [
        c
        for c in (await data_api.catalog()).get("countries", [])
        if (c["layers"].get("places") or {}).get("available")
    ]
    if not countries:
        return None
    code: str = min(countries, key=lambda c: (c["tier"], c["name"]))["code"]
    return code


async def categories(data_api: DataApiClient, *, country: str | None = None) -> Taxonomy:
    """The taxonomy with `country`'s counts. A country the catalog doesn't list
    is refused; a catalog that can't be read, or lists none, refuses nothing."""
    if country:
        country = country.upper()
        try:
            served = {c.get("code") for c in (await data_api.catalog()).get("countries", [])}
        except DataApiError:
            # The taxonomy read says what it can.
            served = set()
        if served and country not in served:
            raise InputError(
                f"{country} is not a country the Data API serves; "
                "`coverage://countries` lists the ISO-2 codes (GB, not UK)."
            )
    return await catalogue(data_api).taxonomy(country)


def _tokens(category: str) -> list[str]:
    """A category filter's ids as the Data API reads them: comma-separated,
    trimmed, case-insensitive."""
    return [t.strip().lower() for t in category.split(",") if t.strip()]


# Words people use for a category that no id spells like, so a lookalike
# spelling would mislead ("general_practitioner" is not "general_contractor").
_MEANT = {
    **dict.fromkeys(
        (
            "gp",
            "general_practitioner",
            "general_practice",
            "family_practice",
            "family_doctor",
            "doctors_surgery",
            "gp_surgery",
            "surgery",
        ),
        "gp_practice",
    ),
    **dict.fromkeys(("emergency_room", "emergency", "a_and_e", "accident_and_emergency"), "hospital"),
    **dict.fromkeys(("petrol_station", "petrol"), "gas_station"),
    **dict.fromkeys(("car_park", "parking_lot"), "parking"),
    **dict.fromkeys(("chemist", "drugstore"), "pharmacy"),
    **dict.fromkeys(("off_licence", "off_license"), "liquor_store"),
    **dict.fromkeys(("retail_park", "shopping_center"), "shopping_mall"),
    **dict.fromkeys(("eat_and_drink", "eating_out"), "food_and_drink"),
    **dict.fromkeys(("rail_station", "railway_station"), "train_station"),
}
_AREA_WORDS = frozenset(
    (
        "neighbourhood",
        "neighborhood",
        "ward",
        "district",
        "borough",
        "suburb",
        "parish",
        "postcode",
        "lsoa",
        "local_authority",
    )
)
_WORD_CHARS = frozenset(string.ascii_lowercase + string.digits)


def _plain(token: str) -> str:
    """`token` as the ids spell words: "a&e" is `a_and_e`, "doctor's surgery"
    `doctors_surgery`, "fitness centre" `fitness_center`."""
    token = token.replace("&", " and ").replace("'", "")
    words = "".join(c if c in _WORD_CHARS else " " for c in token).split()
    return "_".join(words).replace("centre", "center")


def _meant(taxonomy: Taxonomy, token: str) -> str | None:
    """The id `token` means in other words or another spelling, if the
    taxonomy holds it."""
    plain = _plain(token)
    meant = _MEANT.get(plain, plain if plain != token else None)
    return meant if meant and taxonomy.lookup(meant)[0] else None


def _hit(node: dict[str, Any], query: str) -> bool:
    return query in node["id"].lower() or query in (node.get("display_name") or "").lower()


def _containing(taxonomy: Taxonomy, token: str) -> list[str]:
    """The ids whose id or name holds `token`: groups, then categories, then
    detail leaves."""
    groups: list[str] = []
    cats: list[str] = []
    leaves: list[str] = []
    for group in taxonomy.groups:
        if _hit(group, token):
            groups.append(group["id"])
        for cat in group.get("categories", []):
            if _hit(cat, token):
                cats.append(cat["id"])
            leaves += [leaf["id"] for leaf in cat.get("detail", []) if _hit(leaf, token)]
    return [taxonomy.label(i) for i in dict.fromkeys(groups + cats + leaves)]


def _unknown_message(taxonomy: Taxonomy, unknown: list[str]) -> str:
    parts: list[str] = []
    list_ids = False
    # An area word has no id to retry with.
    retry = False
    for token in unknown:
        bare = token.removeprefix(DETAIL_PREFIX)
        if _plain(bare).removesuffix("s") in _AREA_WORDS:
            parts.append(f"`{token}`: an area, not a POI category; `divisions` lists a place's areas.")
            continue
        retry = True
        if bare != token and taxonomy.lookup(bare)[0]:
            parts.append(f"`{token}`: `{bare}` is not a detail leaf; drop the prefix.")
            continue
        if meant := _meant(taxonomy, bare):
            parts.append(f"`{token}`: try {taxonomy.label(meant)}.")
            continue
        # Every id holds the empty string a bare `detail:` leaves.
        containing = _containing(taxonomy, bare) if bare else []
        spelled = [taxonomy.label(i) for i in taxonomy.suggestions(token)]
        list_ids |= not spelled
        if not containing and not spelled:
            parts.append(f"`{token}`: no id or name contains it.")
            continue
        lists: list[str] = []
        if containing:
            more = len(containing) - _MATCHES_SHOWN
            lists.append(
                "ids containing it: "
                + ", ".join(containing[:_MATCHES_SHOWN])
                + (f" and {more} more" if more > 0 else "")
            )
        if spelled:
            lists.append("spelled like it: " + ", ".join(spelled))
        parts.append(f"`{token}`: " + "; ".join(lists) + ".")
    lines = [f"Unknown POI category {' '.join(parts)}" + (" Retry with an id." if retry else "")]
    if list_ids:
        lines += [
            "Category ids by group (`taxonomy://categories` adds the detail leaves); choose by meaning:",
            *(
                f"- {g['id']}: " + ", ".join(c["id"] for c in g.get("categories", []))
                for g in taxonomy.groups
            ),
        ]
    return "\n".join(lines)
