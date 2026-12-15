"""Which endpoint tier a search runs on, and the clock time it takes.

A clock time means Custom; anything else means Core, whose one time basis is a
typical weekday morning (peak or off-peak traffic for driving). A setting only
Custom honours, asked for without a clock time, brings one: the next weekday
morning where the search starts, and the reader is told.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from tzfpy import get_tz

from traveltime_mcp.clients import AvoidRoad
from traveltime_mcp.clients.traveltime import (
    CUSTOM_ONLY_MODES,
    DEFAULT_RANGE_S,
    MATRIX_MAX_TRAVEL_TIME_S,
    MAX_FAST_TRAVEL_TIME_S,
    REGIONAL_CUSTOM_AREA,
    REGIONAL_CUSTOM_MODES,
    SCHEDULED_MODES,
    Journey,
    Mode,
    RoadType,
    Search,
    Snap,
    Tier,
    Traffic,
    TrafficModel,
)
from traveltime_mcp.errors import InputError

# Peak and off-peak are Core's typical-weekday models; light, typical and heavy
# adjust the traffic Custom models for a clock time.
TrafficSetting = Literal["peak", "off_peak", "light", "typical", "heavy"]
CUSTOM_TRAFFIC: dict[str, TrafficModel] = {
    "light": "optimistic",
    "typical": "balanced",
    "heavy": "pessimistic",
}
Anchor = Literal["departure", "arrival"]

# A walk or a ride takes as long at 03:00 as at 08:00.
CLOCK_FREE_MODES = ("walking", "cycling")
# Timetables are most complete within a fortnight of today.
PT_TIMETABLE_DAYS = 14
MORNING_HOUR = 8
# A drive asked for off-peak, given no clock time, leaves before the roads fill.
OFF_PEAK_HOUR = 5
# Enough points to catch a list that crosses a time-zone line.
_ZONE_SAMPLE = 200


_on_custom: ContextVar[frozenset[str]] = ContextVar("on_custom", default=frozenset())


def core_served(mode: str) -> bool:
    """False while a call runs again on Custom because TravelTime has no Core
    search of `mode` where it searched."""
    return mode not in _on_custom.get()


@contextmanager
def on_custom(modes: frozenset[str]) -> Iterator[None]:
    """Time every search of `modes` resolved inside on Custom: TravelTime has
    no Core search of them where the call searched."""
    token = _on_custom.set(modes)
    try:
        yield
    finally:
        _on_custom.reset(token)


def clock_matters(modes: str | Iterable[str] | None) -> bool:
    """False only when every mode is clock-free; None (unknown) keeps the clock."""
    if modes is None:
        return True
    if isinstance(modes, str):
        modes = (modes,)
    return not all(m in CLOCK_FREE_MODES for m in modes)


def when_text(at: datetime, modes: str | Iterable[str] | None) -> str:
    """`at` as ISO, led by its weekday when a timetable is searched: timetables
    differ by day, so a date worked out wrong shows."""
    if isinstance(modes, str):
        modes = (modes,)
    timetabled = any(m in SCHEDULED_MODES for m in modes or ())
    return f"{at:%A} {at.isoformat()}" if timetabled else at.isoformat()


def core_basis(search: Search) -> str:
    """Core's time basis for `search`, in words."""
    return "off-peak traffic" if search.traffic == "off_peak" else "typical weekday morning"


def local_zone(lat: float, lng: float) -> ZoneInfo | None:
    name = get_tz(lng, lat)
    try:
        return ZoneInfo(name) if name else None
    except (ZoneInfoNotFoundError, ValueError):
        return None


def _zone_words(zone: ZoneInfo, at: datetime) -> str:
    # At sea there is only a fixed offset, and Etc/GMT+2 is UTC-2.
    if not zone.key.startswith("Etc/"):
        return f"local time ({zone.key})"
    offset = at.utcoffset()
    hours = offset.total_seconds() / 3600 if offset else 0
    return "UTC (the offset there)" if not hours else f"UTC{hours:+g} (the offset there)"


@dataclass(frozen=True)
class ChosenTime:
    at: datetime
    described: str


def default_departure(places: Sequence[tuple[float, float]] = (), *, hour: int = MORNING_HOUR) -> ChosenTime:
    """The next weekday `hour`:00 at the first of `places`; UTC with no place,
    or none with a time zone."""
    zone = local_zone(*places[0]) if places else None
    now = datetime.now(tz=zone or UTC)
    at = now.replace(hour=hour, minute=0, second=0, microsecond=0)
    if now >= at:
        at += timedelta(days=1)
    while at.weekday() >= 5:
        at += timedelta(days=1)
    if zone is None:
        why = "no location to take it from" if not places else "no time zone found there"
        return ChosenTime(at, f"UTC ({why})")
    described = _zone_words(zone, at)
    zones = {z.key for p in places[:_ZONE_SAMPLE] if (z := local_zone(*p)) is not None}
    if len(zones) > 1:
        described += (
            f"; the points span {len(zones)} time zones, so it is {hour:02d}:00 at the first "
            "and another hour elsewhere"
        )
    return ChosenTime(at, described)


@dataclass(frozen=True)
class Timing:
    """A resolved search time: what the client sends, and what to tell the reader."""

    search: Search
    chosen_time: bool = False
    notes: tuple[str, ...] = ()

    @property
    def tier(self) -> Tier:
        return self.search.tier

    @property
    def anchor(self) -> Anchor | None:
        if self.tier == "core":
            return None
        return "departure" if self.search.departure_time is not None else "arrival"

    @property
    def at(self) -> datetime | None:
        return self.search.departure_time or self.search.arrival_time

    def endpoint(self, kind: str) -> str:
        """The endpoint a reply names, e.g. `Core H3` or `Custom matrix`."""
        return f"{self.tier.capitalize()} {kind}"


def _parse(value: str, *, label: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise InputError(
            f"{label} {value!r} is not a valid ISO-8601 timestamp (e.g. 2026-09-15T17:30:00+01:00)."
        ) from None
    if parsed.tzinfo is None:
        raise InputError(f"{label} {value!r} has no UTC offset (add e.g. +01:00 or Z).")
    return parsed


def budget_seconds(minutes: int, param: str = "max_minutes") -> int:
    """`minutes` in seconds, refusing a budget no tier searches: past Core's 180
    a search goes to Custom, which stops at 240."""
    ceiling = MATRIX_MAX_TRAVEL_TIME_S["custom"] // 60
    if not 1 <= minutes <= ceiling:
        raise InputError(f"{param} must be 1..{ceiling}; got {minutes}.")
    return minutes * 60


@dataclass(frozen=True)
class JourneyOptions:
    """The journey settings a tool was called with, as given."""

    mode: Mode
    departure_time: str | None = None
    arrival_time: str | None = None
    range_minutes: int | None = None
    traffic: TrafficSetting | None = None
    walking_minutes: int | None = None
    max_changes: int | None = None
    snap_threshold_m: int | None = None
    snap_penalty: bool = True
    include_roads: tuple[RoadType, ...] = ()
    avoid_roads: tuple[AvoidRoad, ...] = ()

    def _custom_asks(self, budget_minutes: int | None, traffic: str | None) -> list[str]:
        """The settings asked for that only Custom honours on this mode."""
        mode, scheduled = self.mode, self.mode in SCHEDULED_MODES
        asks: list[str] = []
        if mode in CUSTOM_ONLY_MODES:
            asks.append(f"mode={mode}")
        if budget_minutes and budget_minutes * 60 > MAX_FAST_TRAVEL_TIME_S:
            asks.append(f"{budget_minutes} min (Core stops at {MAX_FAST_TRAVEL_TIME_S // 60})")
        if scheduled and self.range_minutes:
            asks.append(f"range_minutes={self.range_minutes}")
        if scheduled and self.walking_minutes is not None:
            asks.append(f"walking_minutes={self.walking_minutes}")
        if scheduled and self.max_changes is not None:
            asks.append(f"max_changes={self.max_changes}")
        if mode == "driving":
            if traffic in CUSTOM_TRAFFIC:
                asks.append(f"traffic={traffic}")
            if self.include_roads:
                asks.append(f"include_roads={','.join(self.include_roads)}")
            if self.avoid_roads:
                asks.append(f"avoid_roads={','.join(self.avoid_roads)}")
        return asks

    def resolve(
        self,
        *,
        budget_minutes: int | None = None,
        anchor: Anchor = "departure",
        places: Sequence[tuple[float, float]] = (),
        custom_only: str | None = None,
    ) -> Timing:
        """Choose the tier and validate what was asked of it.

        `places` are the points the search runs from (the first sets the
        morning a chosen time is taken in); `custom_only` names a request
        only Custom serves at all (an isodistance, say). A setting the mode
        has no use for is dropped with a note, never refused."""
        mode, scheduled = self.mode, self.mode in SCHEDULED_MODES
        if self.departure_time and self.arrival_time:
            raise InputError(
                "Pass departure_time or arrival_time, not both: a search is anchored at one end or the other."
            )

        notes: list[str] = []
        traffic = self.traffic
        if traffic and mode != "driving":
            notes.append(
                f"traffic={traffic} not used: traffic only affects driving, and this is a {mode} search"
            )
            traffic = None
        include_roads, avoid_roads = self.include_roads, self.avoid_roads
        ruled = [n for n, v in (("include_roads", include_roads), ("avoid_roads", avoid_roads)) if v]
        if ruled and mode != "driving":
            notes.append(
                f"{' and '.join(ruled)} ignored: road rules are for driving, and this is a {mode} search"
            )
            include_roads = avoid_roads = ()
        unused = [
            name
            for name, value in (
                ("walking_minutes", self.walking_minutes),
                ("max_changes", self.max_changes),
            )
            if value is not None and not scheduled
        ]
        if unused:
            notes.append(
                f"{' and '.join(unused)} ignored: "
                f"{'they shape' if len(unused) > 1 else 'it shapes'} public-transport "
                f"journeys, not {mode}"
            )
        over_core = bool(budget_minutes and budget_minutes * 60 > MAX_FAST_TRAVEL_TIME_S)
        # A request only Custom serves goes there anyway, where typical traffic is
        # the default rather than a reason to leave Core.
        moved = not core_served(mode)
        elsewhere = bool(
            custom_only or include_roads or avoid_roads or mode in CUSTOM_ONLY_MODES or over_core or moved
        )
        at = self.departure_time or self.arrival_time
        if traffic == "typical" and not at and not elsewhere:
            notes.append(
                "traffic=typical: with no clock time this is Core's typical weekday morning "
                "(traffic=light or heavy, or a departure_time, goes to Custom)"
            )
            traffic = None
        asks = self._custom_asks(budget_minutes, None if elsewhere and traffic == "typical" else traffic)
        if custom_only:
            asks.append(custom_only)
        if moved:
            asks.append(f"a point where TravelTime has no typical-day {mode} search")
        snap = Snap(threshold_m=self.snap_threshold_m, penalty=self.snap_penalty)

        chosen = False
        if not at and asks:
            chosen = True
            hour = OFF_PEAK_HOUR if traffic == "off_peak" else MORNING_HOUR
            picked = default_departure(places, hour=hour)
            at = picked.at.isoformat()
            leaving = anchor == "departure"
            notes.insert(
                0,
                f"no departure_time or arrival_time given: {', '.join(asks)} needs the Custom "
                f"endpoint, so this searched {'departing' if leaving else 'arriving by'} the "
                f"next weekday {hour:02d}:00 {picked.described}. Pass a time to choose another"
                if clock_matters(mode)
                else f"{', '.join(asks)} needs the Custom endpoint (the clock time it takes "
                f"does not change {mode} times)",
            )
        else:
            leaving = bool(self.departure_time)
        if not at:
            if self.range_minutes and not scheduled:
                notes.append(
                    f"range_minutes ignored: a window only changes public-transport journeys, not {mode}"
                )
            core_traffic: Traffic | None = (
                "off_peak" if traffic == "off_peak" else "peak" if traffic == "peak" else None
            )
            return Timing(Search(traffic=core_traffic, snap=snap), notes=tuple(notes))

        if traffic in ("peak", "off_peak"):
            notes.append(
                f"traffic={traffic}: on Custom the clock time sets the traffic, so the hour "
                "stands in for it — "
                + ("05:00, before the roads fill" if traffic == "off_peak" else "08:00, the morning peak")
                if chosen
                else f"traffic={traffic} ignored: it is Core's typical-weekday model, and a "
                "clock time models that hour's own traffic (traffic=light or heavy adjusts it)"
            )
        when = _parse(at, label="departure_time" if leaving else "arrival_time")
        width_s = None
        if scheduled:
            width_s = DEFAULT_RANGE_S if self.range_minutes is None else self.range_minutes * 60 or None
        walking_s = self.walking_minutes * 60 if scheduled and self.walking_minutes else None
        if walking_s and budget_minutes and walking_s > budget_minutes * 60:
            # The API refuses a walking limit past the journey's whole budget.
            walking_s = budget_minutes * 60
            notes.append(
                f"walking_minutes={self.walking_minutes} is past the {budget_minutes} min "
                "budget, so walking is limited by the budget alone"
            )
        journey = Journey(
            walking_time_s=walking_s,
            max_changes=self.max_changes if scheduled else None,
            traffic_model=CUSTOM_TRAFFIC.get(traffic or "") if mode == "driving" else None,
            include_roads=include_roads,
            avoid_roads=avoid_roads,
        )
        if clock_matters(mode):
            basis = f"basis: {'departing' if leaving else 'arriving by'} {when_text(when, mode)}"
            if width_s:
                basis += (
                    f", best journey {'departing within' if leaving else 'arriving in'} the "
                    f"{width_s // 60} min {'after' if leaving else 'before'} it"
                )
            elif scheduled:
                basis += ", one timetabled departure (range_minutes widens it)"
            if avoid_roads:
                basis += ", avoiding toll roads"
            basis += " (Custom endpoint)"
            if mode == "driving" and when.weekday() >= 5:
                basis += f"; a {when:%A}, but a drive is timed as a typical weekday at that hour"
            notes.insert(0, basis)
        if mode in REGIONAL_CUSTOM_MODES:
            notes.append(
                f"{mode} with a clock time is served in {REGIONAL_CUSTOM_AREA} only; elsewhere drop "
                "the time for a Core estimate"
            )
        if self.range_minutes and not scheduled:
            notes.append(
                f"range_minutes ignored: a window only changes public-transport journeys, not {mode}"
            )
        if scheduled and abs(when - datetime.now(tz=UTC)) > timedelta(days=PT_TIMETABLE_DAYS):
            notes.append(
                f"{when.date()} is more than {PT_TIMETABLE_DAYS} days from today; "
                "public-transport timetables are most complete within ±2 weeks"
            )
        return Timing(
            Search(
                departure_time=when if leaving else None,
                arrival_time=None if leaving else when,
                range_width_s=width_s,
                journey=journey,
                snap=snap,
            ),
            chosen_time=chosen,
            notes=tuple(notes),
        )
