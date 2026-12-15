"""Place text to coordinates through the TravelTime geocoder. A query is
rewritten toward what was meant: a town's centre rather than a street named
after it, an address's own postcode, a shorter form when the full one finds
nothing. Also the UK postcode reading both this and bulk geocoding share."""

from __future__ import annotations

import re
from dataclasses import dataclass

import h3

from traveltime_mcp.clients.traveltime import GeocodeMatch, TravelTimeClient
from traveltime_mcp.core.text import words

# A full UK postcode: an outward code ("M3", "SW1A"), then the inward code
# ("4LY"); the space between is optional. Bounded quantifiers keep it linear.
_UK_POSTCODE = re.compile(r"\b([A-Z]{1,2}\d[A-Z\d]?) ?(\d[A-Z]{2})\b", re.IGNORECASE)
# A UK postcode district: the outward code alone ("LS1", "SW1A").
_UK_DISTRICT = re.compile(r"^[A-Z]{1,2}\d[A-Z\d]?$", re.IGNORECASE)
# A trailing "centre", "city centre" or "town centre", after a space or comma
# (so not the end of "Metrocentre"); group 1 is "city" or "town". `\s*` stays
# bound to the word it follows so it cannot backtrack against `[\s,]+`.
_CENTRE_SUFFIX = re.compile(r"(?:^|[\s,]+)(?:(city|town)\s*)?centre$", re.IGNORECASE)

_MAX_FALLBACKS = 3
# Below this a query is too generic to resolve to anything the caller meant.
_MIN_WORDS = 2
# A match of these classes is a settlement, not a venue or a street.
_SETTLEMENT_KINDS = frozenset(
    {
        "city",
        "town",
        "village",
        "hamlet",
        "suburb",
        "quarter",
        "neighbourhood",
        "borough",
        "municipality",
        "locality",
    }
)
# How far a venue named "<town> Centre" may lie from that town and still be the
# one meant: wide enough for an out-of-town mall near the town it is named after.
_VENUE_RADIUS_KM = 10


def uk_postcode(text: str | None) -> str | None:
    """`text` as a normalised full UK postcode (`M3 4LY`), or None."""
    found = _UK_POSTCODE.fullmatch((text or "").strip())
    return f"{found[1]} {found[2]}".upper() if found else None


def uk_district(text: str | None) -> str | None:
    """`text` as a UK postcode district (`LS1`), or None."""
    text = (text or "").strip().upper()
    return text if _UK_DISTRICT.match(text) else None


def postcodes_in(text: str | None) -> list[str]:
    """Every full UK postcode in `text`, normalised."""
    return [f"{a} {b}".upper() for a, b in _UK_POSTCODE.findall(text or "")]


def without_postcodes(text: str) -> str:
    """`text` with every full UK postcode taken out."""
    return _UK_POSTCODE.sub("", text)


def in_postcode(match: GeocodeMatch, postcode: str) -> bool:
    """Whole postcodes compared, never substrings: M1 1AA is not in M11 1AA. The
    geocoder's own postcode field first, the label's postcodes when it has none."""
    return postcode in postcodes_in(match.postcode or match.name)


def in_district(match: GeocodeMatch, district: str) -> bool:
    """The geocoder names a district hit after it ("LS1, Woodhouse, Leeds…");
    its `postcode` is only a sample address in it, and may be a neighbour."""
    head = match.name.split(",")[0].strip().upper()
    return head == district or any(p.split()[0] == district for p in postcodes_in(match.name))


def _bare_centre_at(query: str) -> int | None:
    """Where a trailing bare "Centre" starts, or None if there is none.
    "city centre", "town centre" and ", centre" describe a part of a
    settlement; a bare "Centre" after a word may be a name ("Arndale Centre")."""
    m = _CENTRE_SUFFIX.search(query)
    if m is None or m.group(1) or m.start() == 0 or "," in m.group():
        return None
    return m.start()


def _normalise(query: str) -> str:
    """Strip a trailing "city centre" / "town centre" / ", centre", unless the
    query is nothing but one. A bare "Centre" stays for `_resolve`."""
    stripped = query.strip()
    if _bare_centre_at(stripped) is not None:
        return stripped
    return _CENTRE_SUFFIX.sub("", stripped).strip() or stripped


def _is_settlement(match: GeocodeMatch) -> bool:
    return match.category == "boundary" or (match.category == "place" and match.kind in _SETTLEMENT_KINDS)


def _named(match: GeocodeMatch, query: str, *, exact: bool) -> bool:
    """The match is a place called `query`, not a street or shop that merely
    shares a word with it, judged on the first part of its label. `exact`
    wants the query's words and nothing else, bar a "(Cinema)"-style
    qualifier; otherwise the query's words in order are enough, so "Barbican
    Arts Centre" names "Barbican Centre"."""
    head = match.name.split(",", 1)[0]
    if exact:
        return words(head.split(" (", 1)[0]) == words(query)
    remaining = iter(words(head))
    return all(word in remaining for word in words(query))


async def _proper_name(
    tt: TravelTimeClient, query: str, *, town: GeocodeMatch | None, country: str | None, limit: int
) -> tuple[list[GeocodeMatch], str, int]:
    """A bare "X Centre" is a venue ("Arndale Centre") or a settlement's middle
    ("Plymouth centre"). "The X Centre" goes first, since a venue is more
    often known by that form. When X is a settlement (`town`), only "The X
    Centre" is tried, and it must carry exactly that name and lie near the
    town; otherwise any match naming the query's part before a comma will
    do. A query with a comma is left for the caller to try as typed. No
    matches when no form qualifies."""
    the = query.casefold().startswith("the ")
    forms = [] if the else [f"The {query}"]
    if "," not in query and (the or town is None):
        forms.append(query)
    for calls, form in enumerate(forms, 1):
        matches = await tt.geocode(form, country=country, limit=limit)
        if not matches:
            continue
        best, name = matches[0], form.split(",", 1)[0]
        if town is None:
            ok = _named(best, name, exact=False)
        else:
            ok = (
                _named(best, name, exact=True)
                and h3.great_circle_distance((best.lat, best.lng), (town.lat, town.lng), unit="km")
                <= _VENUE_RADIUS_KM
            )
        if ok:
            return matches, form, calls
    return [], query, len(forms)


def _shorten(query: str) -> str | None:
    """Drop the least specific trailing part; None once too little remains."""
    head, comma, _ = query.rpartition(",")
    if comma and len(head.split()) > _MIN_WORDS:
        return head.strip()
    words = query.split()
    return " ".join(words[:-1]) if len(words) > _MIN_WORDS else None


async def _resolve(
    tt: TravelTimeClient, query: str, *, country: str | None, limit: int
) -> tuple[list[GeocodeMatch], str, int]:
    """Geocode `query`, degrading to shorter forms rather than returning
    nothing: the matches, the form that found them, and the requests made."""
    attempt = _normalise(query)
    calls = 0
    head, comma, rest = attempt.partition(",")
    # "The X Centre, …" tries no other form, so it is searched as typed.
    if (at := _bare_centre_at(head)) is not None and not (comma and head.casefold().startswith("the ")):
        # The name without "Centre" decides how a venue is judged; with no
        # comma it is also the answer when no venue qualifies.
        settlement = (head[:at] + comma + rest).strip()
        around = await tt.geocode(settlement, country=country, limit=limit)
        town = around[0] if around and _is_settlement(around[0]) else None
        matches, form, tried = await _proper_name(tt, attempt, town=town, country=country, limit=limit)
        calls = 1 + tried
        if matches:
            return matches, form, calls
        # After a comma may be an address, so no venue leaves the query as typed.
        if not comma:
            if around:
                return around, settlement, calls
            shorter = _shorten(settlement)
            if shorter is None:
                return [], settlement, calls
            attempt = shorter
    for _ in range(_MAX_FALLBACKS + 1):
        matches = await tt.geocode(attempt, country=country, limit=limit)
        calls += 1
        if matches:
            return matches, attempt, calls
        shorter = _shorten(attempt)
        if shorter is None:
            break
        attempt = shorter
    return [], attempt, calls


def _postcode(query: str, country: str | None) -> str | None:
    """The full UK postcode in `query`, or None (always, outside GB)."""
    if country and country.upper() not in ("GB", "UK"):
        return None
    found = postcodes_in(query)
    return found[0] if found else None


@dataclass(frozen=True)
class Geocoded:
    """The matches, best first, and what was done to get them: `queried_as`
    is the form sent, `by_postcode` when that is the query's own postcode
    because the full address's best match lay outside it."""

    matches: list[GeocodeMatch]
    queried_as: str
    requests: int
    rewritten: bool
    by_postcode: bool


async def geocode(
    tt: TravelTimeClient, query: str, *, country: str | None = None, limit: int = 6
) -> Geocoded:
    matches, resolved, calls = await _resolve(tt, query, country=country, limit=limit)
    # The geocoder ranks a street-name hit above the postcode given with it, and
    # a long road's best match can lie outside that postcode; a full UK postcode
    # names a handful of addresses, so then the postcode alone is the answer.
    postcode = _postcode(query, country)
    if postcode is not None and resolved != postcode and not (matches and in_postcode(matches[0], postcode)):
        by_postcode = await tt.geocode(postcode, country=country, limit=limit)
        calls += 1
        if by_postcode:
            matches, resolved = by_postcode, postcode
    rewritten = resolved != query.strip()
    return Geocoded(
        matches=matches,
        queried_as=resolved,
        requests=calls,
        rewritten=rewritten,
        by_postcode=rewritten and resolved == postcode,
    )
