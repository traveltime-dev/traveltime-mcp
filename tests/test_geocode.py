"""`geocode`: one query rewritten toward what was meant and stored as a
`geo_id`, or a file of postcodes and addresses placed into a `points_id`."""

from __future__ import annotations

from dataclasses import replace

import pytest

from traveltime_mcp.clients.data_api import DataApiError
from traveltime_mcp.clients.traveltime import GeocodeMatch, TravelTimeRequestError
from traveltime_mcp.core.points import Point
from traveltime_mcp.engine.geocode import _named, uk_postcode
from traveltime_mcp.results.records import Geo, Points
from traveltime_mcp.tools import bulk_geocode
from traveltime_mcp.tools.bulk_geocode import far_rows
from traveltime_mcp.tools.points import read_points


def match(
    name: str,
    lat: float = 53.8,
    lng: float = -1.55,
    *,
    postcode: str | None = None,
    category: str | None = None,
    kind: str | None = None,
) -> GeocodeMatch:
    return GeocodeMatch(name=name, lat=lat, lng=lng, postcode=postcode, category=category, kind=kind)


LEEDS = match("Leeds, West Yorkshire", 53.79742, -1.54379)
ASDA = match("Asda, Leypark Drive, Plymouth", 50.40956, -4.09689)
AMSTERDAM = match("Overhoeksplein 1, Amsterdam", 52.38465, 4.90159)


async def ask(tool, tt, answers, refused=False, **args):
    tt.geocodes = {q: (a if isinstance(a, list) else [a]) for q, a in answers.items()}
    return await tool("geocode", refused=refused, **args)


def queries(tt) -> list[str]:
    return [q for q, _ in tt.geocoded]


async def test_the_best_match_is_stored_with_the_country_it_is_in(tool, tt, app):
    called = await ask(tool, tt, {"Leeds": [LEEDS, ASDA]}, query="Leeds")
    geo_id = called.out["ids"]["geo_id"]
    stored = app.store.require(geo_id, Geo)
    assert (stored.point.name, stored.point.lat, stored.country) == (LEEDS.name, LEEDS.lat, "GB")
    assert called.out["summary"] == {
        "query": "Leeds",
        "by_postcode": False,
        "matches": 2,
        "best": LEEDS.name,
        "country": "GB",
        "outside_served": False,
        "requests": 1,
    }
    # The geocoder's score ranks matches; it is never shown.
    assert called.out["data"][1] == {"rank": 1, "name": ASDA.name, "lat": ASDA.lat, "lng": ASDA.lng}
    assert "Leeds, West Yorkshire (53.79742, -1.54379)" in called.text
    # The next tool takes the id.
    (point,) = (await read_points(app, [{"geo_id": geo_id}], param="origins", maximum=1)).points
    assert (point.lat, point.source) == (LEEDS.lat, f"geo:{geo_id}")


async def test_a_point_outside_every_served_country_says_so(tool, tt, data_api, app):
    data_api.country = None
    called = await ask(tool, tt, {"Amsterdam": AMSTERDAM}, query="Amsterdam")
    assert called.out["summary"]["outside_served"] is True
    assert "outside every country the Data API serves" in called.out["missing"][0]["why"]
    # A country given is taken as it is.
    called = await ask(tool, tt, {"Amsterdam": AMSTERDAM}, query="Amsterdam", country="nl")
    assert app.store.require(called.out["ids"]["geo_id"], Geo).country == "NL"


async def test_an_unreachable_data_api_still_geocodes(tool, tt, data_api):
    async def down(cell):
        raise DataApiError("unreachable")

    data_api.country_at = down
    called = await ask(tool, tt, {"Leeds": LEEDS}, query="Leeds")
    assert called.out["summary"]["outside_served"] is False and "country" not in called.out["summary"]
    assert called.out["missing"] == []


TRAFFORD_MALL = match("The Trafford Centre, Barton Dock Road, Manchester, M17 8AA", 53.46482, -2.34837)
TRAFFORD_SIGN = match("Trafford Centre, M62, Castleton, Rochdale", 53.58611, -2.167)
ARNDALE = match("Arndale Centre, Medieval Quarter, Manchester, M4 3AB", 53.484, -2.242)
ARNDALE_SHOP = match("The Works, Arndale Centre, Manchester, M4 3AB", 53.483, -2.241)
BARBICAN = match("Barbican Arts Centre, Silk Street, City of London", 51.52, -0.094)
BARBICAN_YORK = match("The Barbican, Kent Street, York", 53.953, -1.073)
PLYMOUTH = match("Plymouth, England", 50.371, -4.142, category="boundary", kind="administrative")


@pytest.mark.parametrize(
    ("query", "answers", "sent"),
    [
        # A trailing "city centre" is the town.
        ("Leeds city centre", {"Leeds": LEEDS}, "Leeds"),
        # Plain "Trafford Centre" finds motorway signs, so "The" goes first.
        (
            "Trafford Centre",
            {"The Trafford Centre": TRAFFORD_MALL, "Trafford Centre": TRAFFORD_SIGN},
            "The Trafford Centre",
        ),
        # A venue followed by where it is is still a venue.
        (
            "Trafford Centre, Manchester",
            {
                "The Trafford Centre, Manchester": TRAFFORD_MALL,
                "Trafford Centre, Manchester": match("Trafford Road, Levenshulme, M19 3PL"),
            },
            "The Trafford Centre, Manchester",
        ),
        # With no such venue, an address after the comma is searched as typed.
        (
            "Community Centre, 5 High Street, Leeds",
            {
                "Community, 5 High Street, Leeds": match("High Street, Leeds"),
                "Community Centre, 5 High Street, Leeds": match("5 High Street, Leeds", 53.81),
            },
            "Community Centre, 5 High Street, Leeds",
        ),
        # "The Arndale Centre" finds a shop inside it, so the name as typed wins.
        ("Arndale Centre", {"The Arndale Centre": ARNDALE_SHOP, "Arndale Centre": ARNDALE}, "Arndale Centre"),
        # The query's words in order name "Barbican Arts Centre".
        (
            "Barbican Centre",
            {"The Barbican Centre": BARBICAN_YORK, "Barbican Centre": BARBICAN},
            "Barbican Centre",
        ),
        # A town's centre is the town, not a street named after it elsewhere.
        (
            "Plymouth centre",
            {"Plymouth centre": match("Plymouth Street, Swindon"), "Plymouth": PLYMOUTH},
            "Plymouth",
        ),
    ],
)
async def test_a_centre_query_is_sent_as_the_place_it_names(tool, tt, query, answers, sent):
    called = await ask(tool, tt, answers, query=query)
    assert queries(tt).count(sent) == 1
    assert called.out["data"][0]["lat"] == answers[sent].lat
    assert called.out["summary"].get("queried_as") == (sent if sent != query else None)


async def test_the_venue_with_where_it_is_is_one_request(tool, tt):
    query = "The Arndale Centre, Manchester"
    await ask(tool, tt, {query: ARNDALE}, query=query)
    assert queries(tt) == [query]


async def test_a_long_whitespace_run_before_centre_is_cheap(tool, tt):
    query = "a" + " " * 50_000 + "centre"
    await ask(tool, tt, {}, query=query)
    assert f"The {query}" in queries(tt) and query in queries(tt)


async def test_a_query_that_matches_nothing_degrades_to_a_shorter_one(tool, tt):
    called = await ask(tool, tt, {"Asda Plymouth": ASDA}, query="Asda Plymouth Superstore, Transit Way")
    assert queries(tt) == [
        "Asda Plymouth Superstore, Transit Way",
        "Asda Plymouth Superstore",
        "Asda Plymouth",
    ]
    assert called.out["summary"]["queried_as"] == "Asda Plymouth"
    assert called.out["summary"]["requests"] == 3


async def test_degrading_stops_and_never_sends_a_query_too_generic(tool, tt):
    called = await ask(tool, tt, {}, query="a b c d e f g h")
    assert len(queries(tt)) == 4
    assert called.out["summary"]["matches"] == 0 and "ids" not in called.out
    tt.geocoded.clear()
    await ask(tool, tt, {}, query="Asda, Transit Way, Plymouth")
    assert all(len(q.split()) >= 2 for q in queries(tt))
    tt.geocoded.clear()
    await ask(tool, tt, {}, query="Zzz Qqq")
    assert queries(tt) == ["Zzz Qqq"]


DEANSGATE_M15 = match("Deansgate, Hewitt Street, Manchester, M15 4GG", 53.47418, -2.25109, postcode="M15 4GG")
M3_4LY = match("M3 4LY, City Centre, Manchester", 53.47502, -2.25173, postcode="M3 4LY")


async def test_a_street_match_outside_the_given_postcode_gives_way_to_the_postcode(tool, tt, app):
    called = await ask(
        tool,
        tt,
        {"Deansgate, Manchester M3 4LY": DEANSGATE_M15, "M3 4LY": M3_4LY},
        query="Deansgate, Manchester M3 4LY",
        country="GB",
    )
    assert queries(tt) == ["Deansgate, Manchester M3 4LY", "M3 4LY"]
    summary = called.out["summary"]
    assert (summary["queried_as"], summary["by_postcode"], summary["requests"]) == ("M3 4LY", True, 2)
    assert app.store.require(called.out["ids"]["geo_id"], Geo).point.lat == M3_4LY.lat


@pytest.mark.parametrize(
    ("query", "answers", "sent"),
    [
        # Already in the postcode, by its label when it has no postcode field.
        (
            "1 Deansgate, Manchester m34ly",
            {"1 Deansgate, Manchester m34ly": match("1 Deansgate, Manchester, M3 4LY")},
            ["1 Deansgate, Manchester m34ly"],
        ),
        # The postcode alone finds nothing: the street match stands.
        (
            "Deansgate, Manchester M3 4LY",
            {"Deansgate, Manchester M3 4LY": DEANSGATE_M15},
            ["Deansgate, Manchester M3 4LY", "M3 4LY"],
        ),
    ],
)
async def test_a_street_match_is_kept_when_the_postcode_cant_better_it(tool, tt, query, answers, sent):
    called = await ask(tool, tt, answers, query=query)
    assert queries(tt) == sent and "queried_as" not in called.out["summary"]


@pytest.mark.parametrize(
    ("query", "country"),
    [
        ("Deansgate, Manchester M3", "GB"),
        ("Rue de Rivoli, Paris 75001", "FR"),
        ("Deansgate, Manchester M3 4LY", "FR"),
    ],
)
async def test_only_a_full_uk_postcode_triggers_the_postcode_lookup(tool, tt, query, country):
    await ask(tool, tt, {query: DEANSGATE_M15}, query=query, country=country)
    assert queries(tt) == [query]


async def test_a_postcode_is_matched_whole_not_as_part_of_a_longer_one(tool, tt):
    m11 = match("Some Street, Manchester, M11 1AA", postcode="M11 1AA")
    answers = {"Some Street, Manchester M1 1AA": m11, "M1 1AA": match("M1 1AA, Manchester")}
    called = await ask(tool, tt, answers, query="Some Street, Manchester M1 1AA")
    assert called.out["summary"]["queried_as"] == "M1 1AA"


async def test_a_query_or_a_file_is_needed(tool):
    assert (await tool("geocode", refused=True)).error.endswith(
        "Pass `query` (a place or address), or `file` for a file of them."
    )


def test_a_name_matches_whatever_its_accents():
    assert _named(match("Zürich, Switzerland"), "Zurich", exact=True)
    assert _named(match("Malaga"), "Málaga", exact=False)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("ls14ap", "LS1 4AP"), (" M3 4LY ", "M3 4LY"), ("SW1A1AA", "SW1A 1AA"), ("10115", None), ("", None)],
)
def test_uk_postcodes_are_normalised(raw, expected):
    assert uk_postcode(raw) == expected


def write(tmp_path, text: str, name: str = "a.csv") -> str:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def stored(app, called) -> list[Point]:
    return list(app.store.require(called.out["ids"]["points_id"], Points).points)


async def test_a_file_of_postcodes_and_addresses_becomes_points(tool, tt, app, tmp_path):
    path = write(
        tmp_path,
        "Member ID,Post Code,Address\nm1,ls1 4ap,\nm2,,1 Park Row Leeds\nm3,LS1 4AP,\nm4,,\n",
        "members.csv",
    )
    called = await ask(
        tool,
        tt,
        {
            "LS1 4AP": match("LS1 4AP, Leeds", postcode="LS1 4AP"),
            "1 Park Row Leeds": match("1 Park Row", 53.797, -1.546),
        },
        file=path,
    )
    # A repeated postcode is one query; a UK postcode is searched in GB.
    assert sorted(tt.geocoded) == [("1 Park Row Leeds", None), ("LS1 4AP", "GB")]
    s = called.out["summary"]
    assert (s["rows"], s["placed"], s["failed"], s["geocoder_requests"]) == (4, 3, 1, 2)
    assert s["by_match"] == {"postcode": 2, "address": 1}
    assert called.out["data"] == [{"row": 5, "reason": "no coordinates, postcode or address"}]
    points = stored(app, called)
    assert [(p.id, p.extra["row"], p.extra["match"]) for p in points] == [
        ("m1", 2, "postcode"),
        ("m2", 3, "address"),
        ("m3", 4, "postcode"),
    ]
    assert points[0].extra["postcode"] == "LS1 4AP" and points[0].source == f"file:{path}##2"
    assert called.text.startswith("Geocoded members.csv: 3 of 4 rows placed (2 by postcode, 1 by address)")
    item = {"points_id": called.out["ids"]["points_id"]}
    again = await read_points(app, [item], param="members", maximum=9)
    assert [p.id for p in again.points] == ["m1", "m2", "m3"]


async def test_rows_with_coordinates_keep_them_even_without_credentials(tool, tt, app, tmp_path):
    path = write(tmp_path, "id,lat,lng,postcode\na,53.1,-1.1,\nb,,,LS1 4AP\n")
    called = await ask(tool, tt, {"LS1 4AP": match("LS1 4AP", postcode="LS1 4AP")}, file=path)
    assert called.out["summary"]["by_match"] == {"coordinates": 1, "postcode": 1}
    assert tt.geocoded == [("LS1 4AP", "GB")]
    app.config = replace(app.config, traveltime_api_key=None)
    called = await tool("geocode", file=path)
    assert called.out["summary"]["placed"] == 1
    assert "no credentials" in called.out["data"][0]["reason"]


async def test_a_match_outside_the_postcode_is_no_match(tool, tt, tmp_path):
    called = await ask(
        tool,
        tt,
        {"LS99 9ZZ": match("Calle 9 99, Mexico", 19.4, -99.0)},
        file=write(tmp_path, "postcode\nLS99 9ZZ\n"),
    )
    assert called.out["data"][0]["reason"].startswith("not found as a UK postcode (mistyped, or retired?)")
    # A match listing several postcodes is in each.
    called = await ask(
        tool,
        tt,
        {"M3 4LZ": match("Deansgate, M3 4LY", postcode="M3 4LY, M3 4LZ")},
        file=write(tmp_path, "postcode\nM3 4LZ\n"),
    )
    assert called.out["summary"]["by_match"] == {"postcode": 1}


async def test_a_postcode_district_is_searched_in_gb_and_checked(tool, tt, app, tmp_path):
    called = await ask(
        tool,
        tt,
        {
            "SW1A": match("SW1A, Victoria, City of Westminster", 51.502, -0.134, postcode="SW1H 9AS"),
            "LS1": match("Somewhere Else, LS2 9JT", postcode="LS2 9JT"),
        },
        file=write(tmp_path, "id,postcode\na,sw1a\nb,LS1\n"),
    )
    assert sorted(tt.geocoded) == [("LS1", "GB"), ("SW1A", "GB")]
    (point,) = stored(app, called)
    assert (point.id, point.extra["match"], point.extra["postcode"]) == ("a", "postcode_district", "SW1A")
    assert called.out["data"][0]["reason"].startswith("not found as a UK postcode district")
    assert any("only roughly where the row is" in n for n in called.out["basis"]["notes"])


async def test_rows_far_from_the_rest_or_sharing_a_match_are_to_check(tool, tt, tmp_path):
    weymouth = match("TBC, Weymouth", 50.6, -2.47)
    answers = {f"{i} Soho Road": match(f"{i} Soho Road", 52.49 + i / 100, -1.93) for i in range(5)}
    soho = "".join(f"{i} Soho Road\n" for i in range(5))
    path = write(tmp_path, f"address\n{soho}TBC\nunknown\nN/A\n")
    called = await ask(
        tool,
        tt,
        answers | {"TBC": weymouth, "unknown": weymouth, "N/A": match("N/A", 51.24, -0.17)},
        file=path,
    )
    (far,) = [n for n in called.out["basis"]["notes"] if "km from the rest" in n]
    assert far.startswith("3 point(s) placed over 100 km from the rest — row 7 (TBC, Weymouth)")
    (shared,) = [n for n in called.out["basis"]["notes"] if "share one match" in n]
    assert shared.endswith("check row(s) 7, 8")
    # Far and shared both, still one row to check.
    assert called.out["summary"]["to_check"] == 3


async def test_a_file_with_no_column_to_place_by_is_refused_once(tool, tt, tmp_path):
    path = write(tmp_path, "id,neighbourhood\nn1,Holbeck\nn2,Hunslet\n")
    called = await tool("geocode", refused=True, file=path, columns={"neighbourhood": "neighbourhood"})
    assert "no column to place the rows by" in called.error and '{"address": "neighbourhood"}' in called.error
    # A town alone is an address to look up.
    called = await ask(tool, tt, {"Holbeck": match("Holbeck")}, file=path, columns={"town": "neighbourhood"})
    assert called.out["summary"]["placed"] == 1


async def test_a_town_is_added_to_an_address_only_where_it_is_missing(tool, tt, tmp_path):
    path = write(
        tmp_path,
        'address,town\n"Horwich, Greater Manchester",Horwich\n12 Canterbury Road,Bury\n4 Bath Road,Bath\n'
        '"10 Downing Street, London SW1A 2AA",London\n',
    )
    await ask(tool, tt, {}, file=path)
    assert sorted(queries(tt)) == [
        "10 Downing Street, London SW1A 2AA",
        "12 Canterbury Road, Bury",
        "4 Bath Road, Bath",
        "Horwich, Greater Manchester",
    ]


async def test_rows_past_the_per_call_budget_are_reported_not_dropped(tool, tt, tmp_path, monkeypatch):
    monkeypatch.setattr(bulk_geocode, "MAX_GEOCODER_QUERIES", 1)
    called = await ask(
        tool,
        tt,
        {"One Street": match("One"), "Two Street": match("Two")},
        file=write(tmp_path, "address\nOne Street\nTwo Street\n"),
    )
    assert tt.geocoded == [("One Street", None)]
    (failed,) = called.out["data"]
    assert failed["row"] == 3 and "pass the file again with `rows`" in failed["reason"]


_ALBION = "12 Albion Street, Leeds LS1 6HX"
_WAKEFIELD = match(_ALBION, 53.73, -1.50, postcode="WF3 3TP")


@pytest.mark.parametrize(
    ("csv", "country", "how"),
    [
        (f'id,address\na,"{_ALBION}"\n', None, "postcode_fallback"),
        (f'id,address,postcode\na,"{_ALBION}",LS1\n', None, "postcode_fallback"),
        ("id,address,postcode\na,10 Downing Street,LS1 6HX\n", None, "postcode_fallback"),
        (f'id,address\na,"{_ALBION}"\n', "FR", "address"),
        ('id,address\na,"Apt B4 5th Ave, New York NY 10001"\n', None, "address"),
    ],
)
async def test_an_address_outside_its_own_postcode_is_placed_at_the_postcode(
    tool, tt, app, tmp_path, csv, country, how
):
    called = await ask(
        tool,
        tt,
        {
            _ALBION: _WAKEFIELD,
            "10 Downing Street, LS1 6HX": match("10 Downing Street", 51.503, -0.128, postcode="SW1A 2AA"),
            "LS1 6HX": match("LS1 6HX", 53.797, -1.545, postcode="LS1 6HX"),
            "Apt B4 5th Ave, New York NY 10001": match("5th Ave", 40.7, -74.0),
        },
        file=write(tmp_path, csv),
        **({"country": country} if country else {}),
    )
    (point,) = stored(app, called)
    assert point.extra["match"] == how
    if how == "postcode_fallback":
        assert point.lat == 53.797
        assert any("outside their own postcode" in n for n in called.out["basis"]["notes"])


async def test_the_postcode_fallback_shares_the_per_call_budget(tool, tt, app, tmp_path, monkeypatch):
    monkeypatch.setattr(bulk_geocode, "MAX_GEOCODER_QUERIES", 1)
    called = await ask(
        tool,
        tt,
        {_ALBION: _WAKEFIELD, "LS1 6HX": match("LS1 6HX", postcode="LS1 6HX")},
        file=write(tmp_path, f'id,address\na,"{_ALBION}"\n'),
    )
    assert len(tt.geocoded) == 1
    assert stored(app, called)[0].extra["match"] == "address"


@pytest.mark.parametrize("postcode_hit", [[], [match("DN1 1AA", 51.5, -0.1, postcode="DN1 1AA")]])
async def test_an_address_keeps_its_match_when_its_postcode_isnt_found(tool, tt, app, tmp_path, postcode_hit):
    address = "1 Park Row, Leeds LS99 9ZZ"
    answers = {address: match(address, 53.797, -1.547, postcode="LS1 5AB"), "LS99 9ZZ": postcode_hit}
    called = await ask(tool, tt, answers, file=write(tmp_path, f'id,address\na,"{address}"\n'))
    (point,) = stored(app, called)
    assert (point.extra["match"], point.lat) == ("address", 53.797)
    assert any(
        n.startswith("1 address(es) matched outside their own postcode, which wasn't")
        and n.endswith("check row(s) 2")
        for n in called.out["basis"]["notes"]
    )
    assert called.out["summary"]["to_check"] == 1


async def test_a_geocoder_failure_is_reported_on_the_row_or_once_for_all(tool, tt, tmp_path):
    called = await ask(
        tool,
        tt,
        {_ALBION: _WAKEFIELD, "LS1 6HX": TravelTimeRequestError("timed out")},
        file=write(tmp_path, f'id,address\na,"{_ALBION}"\n'),
    )
    assert called.out["summary"]["placed"] == 0
    assert called.out["data"][0]["reason"] == "geocoder error: timed out"

    async def dead(query, *, country=None, limit=6):
        raise TravelTimeRequestError("the app id or key is wrong")

    tt.geocode = dead
    called = await tool("geocode", file=write(tmp_path, "address\nOne Street\nTwo Street\n"))
    assert [f["reason"] for f in called.out["data"]] == [
        "geocoder error (every request failed; see the notes)"
    ] * 2
    assert "every geocoder request failed: the app id or key is wrong" in called.out["basis"]["notes"]


async def test_many_rows_not_placed_are_counted_listed_as_far_as_they_fit_and_all_stored(
    tool, tt, app, tmp_path
):
    path = write(tmp_path, "id,lat,lng\na,53.1,-1.1\n" + "".join(f"r{i},,\n" for i in range(400)))
    called = await tool("geocode", file=path)
    summary = called.out["summary"]
    assert summary["failed"] == 400 and 0 < len(called.out["data"]) < 400
    assert any(f"the first {len(called.out['data']):,} are listed" in m["why"] for m in called.out["missing"])
    assert len(app.store.require(called.out["ids"]["points_id"], Points).unplaced) == 400


_GB_WIDE = [
    (50.26, -5.05),
    (51.45, -2.59),
    (51.51, -0.13),
    (52.48, -1.90),
    (53.48, -2.24),
    (53.80, -1.55),
    (54.97, -1.61),
    (55.95, -3.19),
    (55.86, -4.25),
    (57.15, -2.09),
    (52.63, 1.30),
    (50.72, -3.53),
]


def by_row(coords: list[tuple[float, float]]) -> dict[int, Point]:
    return {i + 2: Point(lat=a, lng=b) for i, (a, b) in enumerate(coords)}


def test_a_national_list_is_not_flagged_but_a_point_abroad_in_it_is():
    assert far_rows(by_row(_GB_WIDE)) == []
    assert far_rows(by_row([*_GB_WIDE, (19.4, -99.0)])) == [len(_GB_WIDE) + 2]
    leeds = [(53.8 + i / 100, -1.55) for i in range(6)]
    assert far_rows(by_row([*leeds, (53.3, -1.5)])) == []  # Sheffield, 55 km
    assert far_rows(by_row([*leeds, (51.5, -0.12)])) == [8]  # London, 270 km
