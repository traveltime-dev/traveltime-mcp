"""Which tier a search runs on, the clock time it takes, and what the reader
is told: `JourneyOptions.resolve`, and the basis a result states."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fakes import FridayNoon

from traveltime_mcp.clients.traveltime import CUSTOM_ONLY_MODES, Journey, matrix_searches
from traveltime_mcp.core import timing as timing_module
from traveltime_mcp.core.timing import JourneyOptions, clock_matters, core_basis
from traveltime_mcp.errors import InputError
from traveltime_mcp.tools.output import basis_line, journey_basis

pytestmark = pytest.mark.usefixtures("friday_noon")

LONDON = [(51.5, -0.1)]
AT = "2026-09-14T08:00:00+01:00"  # a Monday


def resolve(mode="driving", *, budget_minutes=None, anchor="departure", places=(), custom_only=None, **kw):
    return JourneyOptions(mode, **kw).resolve(
        budget_minutes=budget_minutes, anchor=anchor, places=places, custom_only=custom_only
    )


def said(timing) -> str:
    return " | ".join(timing.notes)


def soon(days: int = 1) -> str:
    return (FridayNoon.now() + timedelta(days=days)).isoformat()


@pytest.mark.parametrize("traffic", [None, "peak", "off_peak"])
def test_no_clock_time_is_core_whatever_the_core_traffic(traffic):
    timing = resolve(traffic=traffic)
    assert (timing.tier, timing.anchor, timing.notes) == ("core", None, ())
    assert timing.search.traffic == traffic and timing.endpoint("H3") == "Core H3"


@pytest.mark.parametrize(
    ("traffic", "words"),
    [
        (None, "typical weekday morning"),
        ("peak", "typical weekday morning"),
        ("off_peak", "off-peak traffic"),
    ],
)
def test_the_core_basis_is_worded_by_its_traffic_model(traffic, words):
    assert core_basis(resolve(traffic=traffic).search) == words


def test_a_clock_time_is_custom_anchored_at_its_end():
    leaving = resolve(departure_time=AT)
    assert (leaving.tier, leaving.anchor, leaving.at) == ("custom", "departure", datetime.fromisoformat(AT))
    assert leaving.notes == (f"basis: departing {AT} (Custom endpoint)",)
    arriving = resolve(arrival_time=soon())
    assert arriving.anchor == "arrival" and "arriving by" in arriving.notes[0]


@pytest.mark.parametrize(
    ("kw", "words"),
    [
        ({"departure_time": AT, "arrival_time": AT}, "not both"),
        ({"departure_time": "2026-09-15T17:30:00"}, "no UTC offset"),
        ({"departure_time": "next tuesday"}, "ISO-8601"),
    ],
)
def test_nonsense_is_refused(kw, words):
    with pytest.raises(InputError, match=words):
        resolve(**kw)


def test_core_traffic_with_a_clock_time_is_ignored_with_a_note():
    timing = resolve(departure_time=soon(), traffic="off_peak")
    assert timing.tier == "custom" and timing.search.journey.traffic_model is None
    assert any("traffic=off_peak ignored" in n for n in timing.notes)


def test_the_combined_mode_is_regional_on_custom_and_takes_a_window():
    timing = resolve("driving+public_transport", departure_time=soon(), range_minutes=60)
    assert timing.search.range_width_s == 3600
    assert any("served in GB and the US only" in n for n in timing.notes)


def test_public_transport_on_custom_takes_a_30_minute_window_unless_told_otherwise():
    assert (
        "best journey departing within the 30 min after it"
        in resolve("public_transport", departure_time=soon()).notes[0]
    )
    assert resolve("public_transport", departure_time=soon(), range_minutes=60).search.range_width_s == 3600
    single = resolve("public_transport", departure_time=soon(), range_minutes=0)
    assert single.search.range_width_s is None and "one timetabled departure" in single.notes[0]
    assert "arriving in the 30 min before it" in resolve("public_transport", arrival_time=soon()).notes[0]


def test_a_window_on_a_mode_without_a_timetable_is_not_sent_and_the_reader_is_told():
    timing = resolve(departure_time=soon(), range_minutes=30)
    assert timing.search.range_width_s is None
    assert any("range_minutes ignored" in n for n in timing.notes)
    assert resolve(range_minutes=30).tier == "core"
    assert resolve("public_transport", range_minutes=0).tier == "core"


@pytest.mark.parametrize(
    ("mode", "days", "warned"),
    [
        ("public_transport", 15, True),
        ("public_transport", -15, True),
        ("public_transport", 13, False),
        ("driving", 400, False),
    ],
)
def test_only_timetables_far_from_today_are_warned_about(mode, days, warned):
    assert any("more than 14 days" in n for n in resolve(mode, departure_time=soon(days)).notes) is warned


@pytest.mark.parametrize(
    ("kw", "ask"),
    [
        ({"mode": "public_transport", "range_minutes": 60}, "range_minutes=60"),
        ({"mode": "public_transport", "walking_minutes": 5}, "walking_minutes=5"),
        ({"traffic": "heavy"}, "traffic=heavy"),
        ({"avoid_roads": ("toll",)}, "avoid_roads=toll"),
        ({"budget_minutes": 181}, "181 min (Core stops at 180)"),
        *(({"mode": m}, f"mode={m}") for m in CUSTOM_ONLY_MODES),
    ],
)
def test_a_custom_only_ask_brings_the_next_weekday_morning_where_the_search_runs(kw, ask):
    timing = resolve(places=LONDON, **kw)
    assert timing.tier == "custom" and timing.chosen_time
    assert timing.at is not None and timing.at.isoformat() == AT
    assert (
        f"no departure_time or arrival_time given: {ask} needs the Custom endpoint, so this searched "
        "departing the next weekday 08:00 local time (Europe/London)"
    ) in said(timing)


def test_a_custom_only_request_with_a_time_given_says_nothing_of_choosing_one():
    timing = resolve("train", departure_time=AT, budget_minutes=200, custom_only="a route")
    assert timing.tier == "custom" and not timing.chosen_time
    assert not any("no departure_time" in n for n in timing.notes)


@pytest.mark.parametrize(
    ("place", "zone", "utc"),
    [
        ((51.53, -0.12), "Europe/London", datetime(2026, 9, 14, 7, tzinfo=UTC)),
        ((40.75, -73.99), "America/New_York", datetime(2026, 9, 14, 12, tzinfo=UTC)),
        # Friday noon UTC is Friday 22:00 in Sydney, so its next 08:00 is Monday.
        ((-33.87, 151.21), "Australia/Sydney", datetime(2026, 9, 13, 22, tzinfo=UTC)),
        ((0.0, -30.0), "UTC-2 (the offset there)", datetime(2026, 9, 14, 10, tzinfo=UTC)),
    ],
)
def test_the_chosen_morning_is_08_00_local(place, zone, utc):
    timing = resolve("public_transport", max_changes=0, places=[place])
    assert timing.at is not None and timing.at.astimezone(UTC) == utc
    assert zone in said(timing) and "Etc/" not in said(timing)


def test_points_across_zones_or_none_are_told_whose_morning_it_is(monkeypatch):
    spread = resolve("public_transport", max_changes=0, places=[(51.53, -0.12), (48.86, 2.35)])
    assert "(Europe/London); the points span 2 time zones" in said(spread)
    assert "08:00 UTC (no location to take it from)" in said(resolve("public_transport", max_changes=0))
    monkeypatch.setattr(timing_module, "get_tz", lambda lng, lat: "")
    assert "08:00 UTC (no time zone found there)" in said(
        resolve("public_transport", max_changes=0, places=LONDON)
    )


def test_a_chosen_time_can_anchor_at_the_arrival_end():
    timing = resolve("public_transport", max_changes=1, anchor="arrival")
    assert timing.anchor == "arrival" and "searched arriving by" in said(timing)


def test_off_peak_past_cores_ceiling_searches_at_five_and_peak_at_eight():
    off = resolve(traffic="off_peak", budget_minutes=200, places=LONDON)
    assert off.at is not None and off.at.isoformat() == "2026-09-14T05:00:00+01:00"
    assert (
        "traffic=off_peak: on Custom the clock time sets the traffic, so the hour stands in for it "
        "— 05:00, before the roads fill"
    ) in off.notes
    for traffic in ("peak", None):
        timing = resolve(traffic=traffic, budget_minutes=200, places=LONDON)
        assert timing.at is not None and timing.at.isoformat() == AT


def test_traffic_resolves_to_core_or_the_apis_custom_name():
    assert resolve(traffic="heavy").search.journey.traffic_model == "pessimistic"
    typical = resolve(traffic="typical")
    assert typical.tier == "core" and typical.notes[0].startswith("traffic=typical: with no clock time")
    assert resolve(traffic="typical", departure_time=AT).search.journey.traffic_model == "balanced"


@pytest.mark.parametrize("traffic", ["peak", "heavy"])
def test_traffic_off_a_drive_is_not_used_and_brings_no_clock_time(traffic):
    timing = resolve("walking", traffic=traffic)
    assert timing.tier == "core" and timing.notes == (
        f"traffic={traffic} not used: traffic only affects driving, and this is a walking search",
    )


def test_settings_a_mode_has_no_use_for_are_dropped_with_a_note():
    drive = resolve(walking_minutes=5, max_changes=0)
    assert drive.tier == "core" and drive.search.journey == Journey()
    assert drive.notes == (
        "walking_minutes and max_changes ignored: they shape public-transport journeys, not driving",
    )
    walk = resolve("walking", avoid_roads=("toll",), include_roads=("track",))
    assert walk.tier == "core" and walk.notes == (
        "include_roads and avoid_roads ignored: road rules are for driving, and this is a walking search",
    )
    assert resolve("walking", walking_minutes=10, places=LONDON).tier == "core"


def test_a_walking_limit_past_the_budget_becomes_the_budget():
    timing = resolve("public_transport", departure_time=soon(), walking_minutes=45, budget_minutes=30)
    assert timing.search.journey.walking_time_s == 1800
    assert any("past the 30 min budget" in n for n in timing.notes)


@pytest.mark.parametrize(
    ("mode", "at", "said"),
    [
        ("driving", "2026-10-11T08:00:00+01:00", True),
        ("driving", "2026-10-12T08:00:00+01:00", False),
        ("public_transport", "2026-10-10T08:00:00+01:00", False),
    ],
)
def test_only_a_weekend_drive_says_it_is_timed_as_a_weekday(mode, at, said):
    assert ("a drive is timed as a typical weekday" in resolve(mode, departure_time=at).notes[0]) is said


@pytest.mark.parametrize(
    ("modes", "matters"),
    [
        ("walking", False),
        (["walking", "cycling"], False),
        ("driving", True),
        ("bus", True),
        (["cycling", "driving"], True),
        (None, True),
    ],
)
def test_only_walking_and_cycling_alone_are_clock_free(modes, matters):
    assert clock_matters(modes) is matters


@pytest.mark.parametrize(
    ("mode", "line"),
    [
        ("walking", "Basis: Core"),
        ("driving", "Basis: Core, typical weekday morning"),
        ("public_transport", "Basis: Core, typical weekday morning"),
    ],
)
def test_a_core_walk_or_ride_states_no_time(mode, line):
    assert basis_line(journey_basis(mode, resolve(mode))) == line
    assert journey_basis("driving", resolve(traffic="off_peak")).time == "off_peak"


@pytest.mark.parametrize(
    ("mode", "line"),
    [
        ("walking", "Basis: Custom"),
        ("driving", f"Basis: Custom, departure {AT}"),
        ("public_transport", f"Basis: Custom, departure Monday {AT}"),
    ],
)
def test_at_a_clock_time_only_what_the_clock_changes_names_it(mode, line):
    basis = journey_basis(mode, resolve(mode, departure_time=AT))
    assert basis_line(basis) == line
    assert (basis.time is None) is (mode == "walking")


def test_a_long_walk_switches_to_custom_without_claiming_its_time():
    timing = resolve("walking", budget_minutes=200, places=LONDON)
    assert timing.chosen_time and timing.notes[0] == (
        "200 min (Core stops at 180) needs the Custom endpoint (the clock time it takes does not "
        "change walking times)"
    )
    basis = journey_basis("walking", timing)
    assert basis.time is None and basis.time_chosen is None


@pytest.mark.parametrize(
    ("direction", "anchor", "side", "hits"),
    [
        ("demand-to-facility", "departure", "origin", 300),
        ("demand-to-facility", "arrival", "destination", 5),
        ("facility-to-demand", "departure", "destination", 5),
        ("facility-to-demand", "arrival", "origin", 300),
        ("demand-to-facility", None, "destination", 5),
    ],
)
def test_a_clock_time_fixes_the_searched_side_and_core_takes_the_smaller(direction, anchor, side, hits):
    assert matrix_searches(300, 5, direction=direction, anchor=anchor) == (side, hits)
