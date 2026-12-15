"""The API clients: requests go out at the key's allowance, a 429 is waited
out a few times before it fails, and Custom drives keep their road rules."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, time
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import aiohttp
import httpx2
import pytest
import truststore
from tenacity import Future, RetryError
from traveltimepy.errors import TravelTimeApiError, TravelTimeServerError
from traveltimepy.requests.common import PublicTransportPart

from traveltime_mcp.clients import PROBE_BUSY, data_api, pacing, traveltime
from traveltime_mcp.clients.data_api import DataApiClient, DataApiError
from traveltime_mcp.clients.pacing import Pacer, WaitMeter, measuring_call
from traveltime_mcp.clients.traveltime import (
    CoreNotServed,
    Journey,
    MatrixPoint,
    RejectedOrigin,
    Search,
    Snap,
    TravelTimeClient,
    TravelTimeRequestError,
    _pair_detail,
    line_name,
)
from traveltime_mcp.config import load_config
from traveltime_mcp.context import AppContext

BASE = "http://data.test"


def _paced(routes, rate: float, burst: float) -> DataApiClient:
    poi = DataApiClient(BASE, transport=routes)
    poi.pacer = Pacer(rate, burst)
    return poi


@pytest.fixture
def clock(monkeypatch):
    """A clock that only sleeping moves, so waits are exact."""
    now = [0.0]
    slept: list[float] = []

    async def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(pacing, "_sleep", sleep)
    monkeypatch.setattr(pacing, "_clock", lambda: now[0])
    return now, slept


def test_the_bucket_lets_a_burst_through_then_spaces_requests_at_the_rate(clock):
    now, _ = clock
    pacer = Pacer(10.0, 15)
    assert [pacer.reserve() for _ in range(15)] == [0.0] * 15
    # The next ones queue a tenth of a second apart, in order of arrival.
    assert [round(pacer.reserve(), 3) for _ in range(3)] == [0.1, 0.2, 0.3]
    # A quiet second refills ten slots, never more than the burst.
    now[0] += 60.0
    assert [pacer.reserve() for _ in range(15)] == [0.0] * 15
    assert pacer.reserve() > 0


def test_a_request_reserves_its_weight_and_the_estimate_takes_none(clock):
    """TravelTime paces by the searches a request carries."""
    pacer = Pacer(2.0, 120)
    assert pacer.reserve(100) == 0.0
    assert pacer.wait_s(30) == pytest.approx(5.0)  # 10 short at 2 a second
    assert pacer.wait_s(30) == pytest.approx(5.0)
    assert pacer.reserve(30) == pytest.approx(5.0)


@pytest.mark.asyncio
async def test_a_request_cancelled_while_waiting_gives_its_slot_back(monkeypatch):
    # The clock stands still, so no refill hides the slot; the real sleep lets the cancel land.
    monkeypatch.setattr(pacing, "_clock", lambda: 0.0)
    pacer = Pacer(10.0, 1)
    pacer.reserve()
    waiting = asyncio.ensure_future(pacer.wait(1, WaitMeter()))
    await asyncio.sleep(0)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert pacer.reserve() == pytest.approx(0.1)


def test_an_unpaced_client_never_waits(clock):
    pacer = Pacer(float("inf"), 1)
    assert [pacer.reserve() for _ in range(100)] == [0.0] * 100


def test_waits_that_overlap_are_counted_once(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(pacing, "_clock", lambda: now[0])
    meter = WaitMeter()
    a, b = meter.holding(), meter.holding()
    a.__enter__()
    now[0] = 1.0
    b.__enter__()
    now[0] = 2.0
    a.__exit__(None, None, None)
    assert meter.waited_s == pytest.approx(2.0)  # still held: counts to now
    now[0] = 3.0
    b.__exit__(None, None, None)
    assert meter.total_s == pytest.approx(3.0)


@pytest.mark.asyncio
async def test_the_client_paces_its_requests_and_meters_the_wait(routes, clock):
    _, slept = clock
    route = routes.get(f"{BASE}/v1/boundaries/gb-kent").mock(
        return_value=httpx2.Response(200, json={"cells": []})
    )
    poi = _paced(routes, 10.0, 5)
    with measuring_call() as waits:
        for _ in range(8):
            await poi.boundary("gb-kent")
    assert route.call_count == 8
    # Five go at once; each of the three after waits its tenth of a second.
    assert [round(s, 3) for s in slept] == [0.1, 0.1, 0.1]
    assert waits.data_api.waited_s == pytest.approx(0.3)
    assert waits.throttled.waited_s == 0
    await poi.close()


@pytest.mark.asyncio
async def test_a_call_counts_only_its_own_waits(routes, clock):
    """A quick call running beside one held on the allowance reports no wait."""
    routes.get(f"{BASE}/v1/boundaries/gb-kent").mock(return_value=httpx2.Response(200, json={"cells": []}))
    poi = _paced(routes, 1.0, 1)

    done = asyncio.Event()

    async def slow() -> float:
        with measuring_call() as waits:
            for _ in range(4):
                await poi.boundary("gb-kent")
        done.set()
        return waits.data_api.waited_s

    async def quick() -> float:
        with measuring_call() as waits:
            await done.wait()
        return waits.data_api.waited_s

    assert await asyncio.gather(slow(), quick()) == [pytest.approx(3.0), 0.0]
    await poi.close()


@pytest.mark.asyncio
async def test_a_429_is_waited_out_and_the_wait_metered(routes, clock):
    _, slept = clock
    throttled = httpx2.Response(429, headers={"retry-after": "1"}, json={})
    route = routes.get(f"{BASE}/v1/boundaries/gb-kent").mock(
        side_effect=[
            throttled,
            throttled,
            httpx2.Response(200, json={"cells": ["8a1"]}),
        ]
    )
    poi = _paced(routes, 1000.0, 1000)
    with measuring_call() as waits:
        assert (await poi.boundary("gb-kent"))["cells"] == ["8a1"]
    assert route.call_count == 3
    # Retry-After where it is longer than the backoff (0.5 s, then 1 s).
    assert slept == [1.0, 1.0]
    assert waits.data_api.waited_s == waits.throttled.waited_s == pytest.approx(2.0)
    await poi.close()


@pytest.mark.asyncio
async def test_a_429_every_time_gives_up_after_capped_waits(routes, clock):
    _, slept = clock
    route = routes.get(f"{BASE}/v1/boundaries/gb-kent").mock(
        return_value=httpx2.Response(429, headers={"retry-after": "30"}, json={})
    )
    poi = _paced(routes, 1000.0, 1000)
    with pytest.raises(DataApiError, match="still rate-limiting this key"):
        await poi.boundary("gb-kent")
    assert route.call_count == 6
    # A wait per backoff, each Retry-After capped at 10 s.
    assert slept == [10.0] * 5
    await poi.close()


@pytest.mark.asyncio
async def test_a_dropped_connection_or_a_5xx_is_sent_once_more(routes, clock):
    """A failure gone a moment later never reaches the tool."""
    ok = httpx2.Response(200, json={"country": {"boundary_types": ["county"]}})
    route = routes.get(f"{BASE}/v1/catalog/gb").mock(
        side_effect=[
            httpx2.ReadError(""),
            ok,
            httpx2.Response(503, json={}),
            ok,
        ]
    )
    poi = _paced(routes, 1000.0, 1000)
    assert await poi.boundary_types(country="gb") == ["county"]
    assert await poi.boundary_types(country="gb") == ["county"]
    assert route.call_count == 4
    await poi.close()


@pytest.mark.asyncio
async def test_only_a_failed_connection_reads_as_unreachable_and_a_build_gap_is_not_retried(routes, clock):
    routes.get(f"{BASE}/v1/catalog/gb").mock(side_effect=httpx2.ReadError(""))
    routes.get(f"{BASE}/v1/catalog/de").mock(side_effect=httpx2.ConnectError(""))
    routes.get(f"{BASE}/v1/catalog/nl").mock(side_effect=httpx2.UnsupportedProtocol(""))
    unindexed = routes.get(f"{BASE}/v1/catalog/fr").mock(
        return_value=httpx2.Response(
            503,
            json={"error": {"code": "transit_unindexed", "message": "not yet"}},
        )
    )
    poi = _paced(routes, 1000.0, 1000)
    with pytest.raises(DataApiError, match="isn't available for this request"):
        await poi.boundary_types(country="gb")
    with pytest.raises(DataApiError, match=r"Could not reach the Data API\. .*check your connection"):
        await poi.boundary_types(country="de")
    with pytest.raises(DataApiError, match="check your connection"):
        await poi.boundary_types(country="nl")
    with pytest.raises(DataApiError, match="Transit data isn't available for this country yet"):
        await poi.boundary_types(country="fr")
    assert unindexed.call_count == 1
    await poi.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [{"text": "<html>maintenance</html>"}, {"json": []}])
async def test_a_reply_that_is_not_a_json_object_reads_as_not_json(routes, clock, answer):
    routes.get(f"{BASE}/v1/catalog/gb").respond(200, **answer)
    poi = _paced(routes, 1000.0, 1000)
    with pytest.raises(DataApiError, match="something other than a JSON object"):
        await poi.boundary_types(country="gb")
    await poi.close()


@pytest.mark.parametrize(("hpm", "expect"), [(None, (2.0, 120.0)), ("300", (5.0, 300.0))])
def test_a_minutes_hits_go_at_once_then_evenly(monkeypatch, tmp_path, hpm, expect):
    """Unset, 120 a minute; the gateway's bucket holds a minute's hits."""
    monkeypatch.setenv("TRAVELTIME_MCP_WORKSPACE", str(tmp_path))
    if hpm is None:
        monkeypatch.delenv("TRAVELTIME_DATA_API_HPM", raising=False)
    else:
        monkeypatch.setenv("TRAVELTIME_DATA_API_HPM", hpm)
    monkeypatch.setattr(data_api, "DEFAULT_HPM", 120.0)
    pacer = AppContext(load_config()).data_api().pacer
    assert (pacer.rate, pacer.burst) == expect


@pytest.mark.parametrize("value", ["0", "-1", "fast", "inf"])
def test_a_bad_allowance_is_refused_with_the_variable_named(monkeypatch, value):
    monkeypatch.setenv("TRAVELTIME_DATA_API_HPM", value)
    with pytest.raises(ValueError, match="TRAVELTIME_DATA_API_HPM"):
        load_config()


def test_custom_transports_carry_their_settings():
    assert '"exclude_roads":["toll"]' in Journey(avoid_roads=("toll",)).transport("driving").model_dump_json()
    combined = Journey(walking_time_s=600, max_changes=1).transport("driving+public_transport")
    assert (combined.walking_time, combined.max_changes.limit) == (600, 1)


async def test_the_sdk_clients_trust_the_os_and_leave_429s_to_us():
    tt = TravelTimeClient("app", "key", hpm=120)
    try:
        for sdk in (tt._client, tt._geocoder, tt._prober):
            # A frozen binary has none of Python's own CA paths.
            assert isinstance((await sdk._get_session()).connector._ssl, truststore.SSLContext)
            # The SDK's 30-second retries would run under each of our waits.
            assert sdk.rate_limit_retry_attempts == 0
        # The probe reports a failure at once rather than retrying past its timeout.
        assert tt._prober.retry_attempts == 0
    finally:
        await tt.close()


A, B = MatrixPoint(id="a", lat=51.5, lng=-0.1), MatrixPoint(id="b", lat=51.6, lng=-0.2)
AT = Search(departure_time=datetime(2026, 9, 14, 8, tzinfo=UTC))


def _tt(**sdk) -> TravelTimeClient:
    tt = TravelTimeClient("app", "key", hpm=120)
    tt._client = tt._geocoder = tt._prober = SimpleNamespace(**sdk)
    return tt


@pytest.fixture
def unwaited(monkeypatch):
    """A 429 retried at once."""
    monkeypatch.setattr(traveltime, "_RATE_LIMIT_WAITS_S", (0, 0, 0))


async def throttled(**_):
    raise TravelTimeApiError(429, "429", {})


@pytest.mark.usefixtures("unwaited")
async def test_a_429_is_waited_out_and_billed_once():
    attempts = []

    async def time_filter_fast(*, locations, arrival_searches):
        attempts.append(arrival_searches)
        if len(attempts) == 1:
            raise TravelTimeApiError(429, "429", {})
        return SimpleNamespace(results=[])

    tt = _tt(time_filter_fast=time_filter_fast)
    with measuring_call() as usage:
        await tt.time_filter(origins=[A], destinations=[B], mode="driving", travel_time_s=600)
    assert (len(attempts), tt.hits, usage.hits) == (2, 1, 1)


async def test_a_5xx_the_sdk_stopped_retrying_leaves_as_ours():
    async def outage(*_, **__):
        raise RetryError(Future.construct(4, TravelTimeServerError("Internal server error"), True))

    with pytest.raises(TravelTimeRequestError, match="Internal server error"):
        await _tt(geocoding=outage).geocode("Leeds")


@pytest.mark.usefixtures("unwaited")
async def test_a_request_that_raises_bills_no_hits():
    tt = _tt(h3_fast=throttled, time_filter_fast=throttled, routes=throttled)
    for call in (
        tt.h3_cells_each(origins=[(51.5, -0.1)], mode="driving", travel_time_s=600, resolution=9),
        tt.time_filter(origins=[A], destinations=[B], mode="driving", travel_time_s=600),
        tt.route(origin=A, destination=B, mode="driving", search=AT),
    ):
        with pytest.raises(TravelTimeRequestError) as failed:
            await call
        assert failed.value.status_code == 429
    assert tt.hits == 0


@pytest.mark.usefixtures("unwaited")
async def test_reverse_geocoding_reads_only_a_400_as_no_address():
    async def off_the_map(**_):
        raise TravelTimeApiError(400, "400", {})

    assert await _tt(reverse_geocoding=off_the_map).reverse_geocode(54.0, -4.0) == {}
    with pytest.raises(TravelTimeRequestError) as failed:
        await _tt(reverse_geocoding=throttled).reverse_geocode(51.5, -0.1)
    assert failed.value.status_code == 429


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (None, "reachable"),
        (TravelTimeApiError(401, "401", {}), "auth rejected"),
        (TravelTimeApiError(429, "429", {}), PROBE_BUSY),
        (TravelTimeApiError(404, "404", {}), "unreachable (HTTP 404)"),
        (
            RetryError(Future.construct(4, TravelTimeServerError("Internal server error"), True)),
            "unreachable",
        ),
        (ValueError("bad body"), "unreachable"),
        (aiohttp.ClientConnectionError("certificate verify failed"), "unreachable"),
        (TimeoutError(), "unreachable"),
    ],
)
async def test_the_probe_reads_a_map_info_answer_as_the_api_status(error, status):
    async def map_info():
        if error:
            raise error
        return []

    assert await _tt(map_info=map_info).probe() == status


@pytest.mark.parametrize(
    ("mode", "core", "custom"),
    [
        ("driving", "driving+ferry", "driving"),
        ("walking", "walking+ferry", "walking"),
        ("cycling", "cycling+ferry", "cycling+ferry"),
        ("public_transport", "public_transport", "public_transport"),
        ("driving+public_transport", "driving+public_transport", "driving+public_transport"),
        ("bus", None, "bus"),
        ("train", None, "train"),
        ("driving+train", None, "driving+train"),
        ("cycling+public_transport", None, "cycling+public_transport"),
    ],
)
async def test_each_mode_is_sent_as_its_transport_on_each_tier(mode, core, custom):
    """Custom drives go as plain driving, the mode that crosses between
    countries' road networks; Core's takes ferries like its walks and rides."""
    sent = []

    async def time_filter_fast(*, locations, arrival_searches):
        sent.extend(arrival_searches.one_to_many or arrival_searches.many_to_one)
        return SimpleNamespace(results=[])

    async def time_filter(*, locations, departure_searches, arrival_searches):
        sent.extend(departure_searches)
        return SimpleNamespace(results=[])

    tt = _tt(time_filter_fast=time_filter_fast, time_filter=time_filter)
    for search in ([Search(traffic="off_peak")] if core else []) + [AT]:
        await tt.time_filter(origins=[A], destinations=[B], mode=mode, travel_time_s=600, search=search)
    assert [s.transportation.type for s in sent] == [t for t in (core, custom) if t]
    if core:
        # Core's traffic model rides on a drive only.
        traffic = getattr(sent[0].transportation, "traffic_model", None)
        assert traffic == ("off_peak" if mode == "driving" else None)


async def test_routes_and_matrix_routes_read_line_names_as_a_reader_would_say_them():
    part = SimpleNamespace(
        mode="rail_underground",
        type="public_transport",
        directions="",
        travel_time=60,
        distance=0,
        line="1 / 1 (of RATP) (of RATP)",
        departure_station="A",
        arrival_station="B",
        coords=[],
        road=None,
    )
    route = SimpleNamespace(parts=[part], departure_time=AT.departure_time, arrival_time=AT.departure_time)
    prop = SimpleNamespace(route=route, travel_time=180, distance=0)

    async def routes(**_):
        return SimpleNamespace(results=[SimpleNamespace(locations=[SimpleNamespace(properties=[prop])])])

    [found] = await _tt(routes=routes).route(origin=A, destination=B, mode="public_transport", search=AT)
    assert [leg.line for leg in found.legs] == ["1 (of RATP)"]
    detail = _pair_detail(SimpleNamespace(properties=[prop]), ("route",))
    assert [part["line"] for part in detail["route"]] == ["1 (of RATP)"]


def _ride(departs, arrives):
    return PublicTransportPart(
        id=1,
        mode="train",
        type="public_transport",
        directions="",
        travel_time=60,
        distance=0,
        coords=[],
        line="Northern",
        departure_station="A",
        arrival_station="B",
        departs_at=departs,
        arrives_at=arrives,
        num_stops=1,
    )


async def _legs(parts, leaving, zone=None):
    """The legs `route` gives for one journey of `parts` leaving at `leaving`."""
    route = SimpleNamespace(parts=parts, departure_time=leaving, arrival_time=leaving)
    prop = SimpleNamespace(route=route, travel_time=3600, distance=0)

    async def routes(**_):
        return SimpleNamespace(results=[SimpleNamespace(locations=[SimpleNamespace(properties=[prop])])])

    [found] = await _tt(routes=routes).route(
        origin=A, destination=B, mode="public_transport", search=AT, zone=zone
    )
    return found.legs


async def test_route_legs_take_their_clock_times_onto_the_journey_date_past_midnight():
    walk = SimpleNamespace(mode="walk", type="basic", directions="", travel_time=60, distance=80, coords=[])
    # Leaving at 23:23:43, a ride the API clocks at 23:23 is the same minute, not the next day.
    leaving = datetime(2026, 12, 14, 23, 23, 43, tzinfo=UTC)
    parts = [walk, _ride(time(23, 23), time(23, 57)), walk, _ride(time(4, 25), time(5, 6))]
    assert [(leg.departs_at, leg.arrives_at) for leg in await _legs(parts, leaving)] == [
        (None, None),
        (datetime(2026, 12, 14, 23, 23, tzinfo=UTC), datetime(2026, 12, 14, 23, 57, tzinfo=UTC)),
        (None, None),
        (datetime(2026, 12, 15, 4, 25, tzinfo=UTC), datetime(2026, 12, 15, 5, 6, tzinfo=UTC)),
    ]


@pytest.mark.parametrize(
    ("leaving", "rides", "timed"),
    [
        # The clocks go back at 02:00 BST: a ride arriving 01:20 GMT is the same night.
        (
            "2026-10-25T01:40:00+01:00",
            [(time(1, 50), time(1, 20)), (time(1, 30), time(2, 10))],
            [
                "2026-10-25T01:50:00+01:00",
                "2026-10-25T01:20:00+00:00",
                "2026-10-25T01:30:00+00:00",
                "2026-10-25T02:10:00+00:00",
            ],
        ),
        # They go forward at 01:00 GMT: each end takes its own offset.
        (
            "2026-03-29T00:40:00+00:00",
            [(time(0, 50), time(2, 10))],
            ["2026-03-29T00:50:00+00:00", "2026-03-29T02:10:00+01:00"],
        ),
    ],
)
async def test_route_legs_are_timed_on_the_origins_clock_across_a_dst_change(leaving, rides, timed):
    parts = [_ride(departs, arrives) for departs, arrives in rides]
    legs = await _legs(parts, datetime.fromisoformat(leaving), ZoneInfo("Europe/London"))
    assert [t.isoformat() for leg in legs for t in (leg.departs_at, leg.arrives_at)] == timed


@pytest.mark.parametrize(
    ("raw", "operator", "said"),
    [
        ("/ Orange Line", "MBTA", "Orange Line"),
        ("1 / 1 (of RATP)", "", "1 (of RATP)"),
        ("Leeds - York (of Northern)", "Northern", "Leeds - York"),
        ("Jubilee (of London Underground (TfL))", "London Underground (TfL)", "Jubilee"),
        (
            "Jubilee / Jubilee (of London Underground (TfL)) (of London Underground (TfL))",
            "",
            "Jubilee (of London Underground (TfL))",
        ),
    ],
)
def test_a_line_name_reads_as_a_reader_would_say_it(raw, operator, said):
    assert line_name(raw, operator=operator) == said


def test_a_fare_is_a_ticket_every_leg_sells_rounded_to_the_penny():
    def ticket(kind, price):
        return SimpleNamespace(type=kind, price=price, currency="GBP")

    tube = SimpleNamespace(tickets=[ticket("single", 8.1), ticket("week", 40.7)])
    rail = SimpleNamespace(tickets=[ticket("single", 27.3)])
    fares = SimpleNamespace(
        breakdown=[tube, rail], tickets_total=[ticket("single", 35.400000000000006), ticket("week", 40.7)]
    )
    detail = _pair_detail(SimpleNamespace(properties=[SimpleNamespace(fares=fares)]), ("fares",))
    assert (detail["fares"], detail["currency"]) == ({"single": 35.4}, "GBP")


async def test_a_core_search_not_served_fails_the_call_for_custom_to_answer():
    async def blame_the_second(*, arrival_searches, **_):
        # Whether the point is off the maps or Core isn't offered there, the API
        # blames one search with the same code.
        searches = arrival_searches.one_to_many or arrival_searches.many_to_one
        if any(s.id == "o1" for s in searches):
            raise TravelTimeApiError(422, "16", {"search_id": ["o1"]})
        return SimpleNamespace(results=[])

    asked = {
        "origins": [A, MatrixPoint(id="c", lat=0.0, lng=0.0)],
        # More destinations than origins, so Core searches from the origins.
        "destinations": [B, *(MatrixPoint(id=f"b{i}", lat=51.6, lng=-0.2 + i / 100) for i in range(2))],
        "mode": "public_transport",
        "travel_time_s": 600,
    }
    with pytest.raises(CoreNotServed, match="no typical-day public_transport search there") as raised:
        await _tt(time_filter_fast=blame_the_second).time_filter(**asked, rejected={})
    assert raised.value.mode == "public_transport"


@pytest.mark.parametrize(("code", "unserved"), [("16", True), ("17", False)])
async def test_a_refused_cell_search_says_whether_travel_time_serves_it(code, unserved):
    async def h3(*, departure_searches, **_):
        if blamed := [s.id for s in departure_searches if s.id == "1"]:
            raise TravelTimeApiError(422, code, {"search_id": blamed})
        return SimpleNamespace(
            results=[SimpleNamespace(search_id=s.id, cells=[]) for s in departure_searches]
        )

    rejected: list[RejectedOrigin] = []
    each = await _tt(h3=h3).h3_cells_each(
        origins=[(51.5, -0.1), (0.0, 0.0)],
        mode="driving",
        travel_time_s=600,
        resolution=8,
        search=AT,
        rejected=rejected,
    )
    assert (each, rejected) == ([{}, None], [RejectedOrigin(0.0, 0.0, unserved)])


@pytest.mark.parametrize(("code", "unserved", "sent"), [("16", True, 1), ("17", False, 2)])
async def test_a_refused_custom_search_is_snapped_again_only_when_no_road_is_near(code, unserved, sent):
    calls = []

    async def time_filter(*, departure_searches, **_):
        calls.append(departure_searches)
        raise TravelTimeApiError(422, code, {"search_id": [s.id for s in departure_searches]})

    asked = {"origins": [A], "destinations": [B], "mode": "public_transport", "travel_time_s": 600}
    rejected: dict[str, bool] = {}
    await _tt(time_filter=time_filter).time_filter(
        **asked, search=AT, rejected=rejected, rescue=Snap(threshold_m=3000), rescued=[]
    )
    assert (rejected, len(calls)) == ({"a": unserved}, sent)


async def test_routes_measure_the_ends_the_api_serves_and_say_why_the_rest_failed():
    async def routes(*, departure_searches, **_):
        # The API blames the search for its one end it can't serve.
        if blamed := [s.id for s in departure_searches if "2" in s.arrival_location_ids]:
            raise TravelTimeApiError(422, "16", {"search_id": blamed[:1]})
        return SimpleNamespace(
            results=[
                SimpleNamespace(
                    search_id=s.id,
                    locations=[
                        SimpleNamespace(id=end, properties=[SimpleNamespace(travel_time=600, distance=1000)])
                        for end in s.arrival_location_ids
                    ],
                )
                for s in departure_searches
            ]
        )

    far = MatrixPoint(id="c", lat=0.0, lng=0.0)
    refused: dict[tuple[str, str], str] = {}
    times = await _tt(routes=routes).route_times(
        pairs=[(A, B), (A, far)], mode="driving", search=AT, refused=refused
    )
    assert times == {("a", "b"): (600, 1000)}
    assert list(refused) == [("a", "c")] and "snapping won't" in refused["a", "c"]
