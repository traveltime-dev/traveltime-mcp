"""Pacing requests to a key's allowance, the time spent waiting on it, and
progress reports for the searches under way."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

_clock = time.monotonic
_sleep = asyncio.sleep

log = logging.getLogger(__name__)


class WaitMeter:
    """Wall time with at least one request held: requests that wait together
    count once, not once each."""

    def __init__(self) -> None:
        self.total_s = 0.0
        self._held = 0
        self._since = 0.0

    @property
    def waited_s(self) -> float:
        return self.total_s + (_clock() - self._since if self._held else 0.0)

    @contextmanager
    def holding(self) -> Iterator[None]:
        if self._held == 0:
            self._since = _clock()
        self._held += 1
        try:
            yield
        finally:
            self._held -= 1
            if self._held == 0:
                self.total_s += _clock() - self._since


async def sleep(seconds: float, *meters: WaitMeter) -> None:
    """Sleep, held on each of `meters`."""
    with ExitStack() as held:
        for meter in meters:
            held.enter_context(meter.holding())
        await _sleep(seconds)


@dataclass
class CallUsage:
    """One tool call's TravelTime hits and its waits on each allowance, shared by
    the tasks it fans out to."""

    hits: int = 0
    traveltime: WaitMeter = field(default_factory=WaitMeter)
    data_api: WaitMeter = field(default_factory=WaitMeter)
    # The part of the Data API's that 429s sent back: something else shares the key.
    throttled: WaitMeter = field(default_factory=WaitMeter)


call_usage: ContextVar[CallUsage | None] = ContextVar("call_usage", default=None)


@contextmanager
def measuring_call() -> Iterator[CallUsage]:
    waits = CallUsage()
    token = call_usage.set(waits)
    try:
        yield waits
    finally:
        call_usage.reset(token)


class Pacer:
    """A token bucket: `burst` at once, then `rate` a second. A request
    reserves its weight and is told how long until it may go, so waits are
    planned and kept in order of arrival. An infinite rate never waits."""

    def __init__(self, rate: float, burst: float) -> None:
        self.rate = rate
        self.burst = max(1.0, burst)
        self._tokens = self.burst
        self._at = _clock()

    def wait_s(self, weight: float) -> float:
        """Seconds a request of `weight` reserved now would wait."""
        if math.isinf(self.rate):
            return 0.0
        now = _clock()
        self._tokens = min(self.burst, self._tokens + (now - self._at) * self.rate)
        self._at = now
        return max(0.0, weight - self._tokens) / self.rate

    def reserve(self, weight: float = 1) -> float:
        """Take `weight`; the seconds until it may be sent."""
        wait = self.wait_s(weight)
        self._tokens -= weight
        return wait

    async def wait(self, weight: float = 1, *meters: WaitMeter) -> None:
        wait = self.reserve(weight)
        if wait <= 0:
            return
        try:
            await sleep(wait, *meters)
        except asyncio.CancelledError:
            self._tokens += weight
            raise


# `report(done, total, message)`: searches done so far, the total announced
# so far (a run planned up front gives its whole total; otherwise it grows
# as each batch starts), and a line saying so, with a batch's size and wait.
ProgressReport = Callable[[int, int | None, str | None], Awaitable[None]]


@dataclass
class Progress:
    report: ProgressReport
    planned: int = 0
    total_is_planned: bool = False
    done: int = 0
    # Searches already reserved on the pacer, so a batch's wait counts the
    # call's own batches announced ahead of it but not yet reserved.
    paced: int = 0
    # MCP progress must rise with each notification, so a batch announced
    # while the count stands still waits for the next count to carry it.
    sent: int = -1
    held: str | None = None

    @property
    def ahead(self) -> int:
        # Resent searches (a refused origin dropped) pace twice: never below 0.
        return max(0, self.planned - self.paced)

    def plan(self, searches: int) -> None:
        """Fix the total up front, for a run spread over several requests."""
        self.planned, self.total_is_planned = self.done + searches, True

    def restart(self) -> None:
        """Count a call run again on from what its failed attempt did."""
        self.planned = self.paced = self.done
        self.total_is_planned = False

    def add(self, searches: int) -> bool:
        """Grow the total by a batch starting; False once it was planned."""
        if self.total_is_planned:
            return False
        self.planned += searches
        return True

    async def finish(self, searches: int) -> None:
        self.done += searches
        total = max(self.planned, self.done)
        await self.tell(f"{self.done:,} of {total:,} TravelTime searches done")

    async def tell(self, message: str) -> None:
        if self.done <= self.sent:
            self.held = f"{self.held}. {message}" if self.held else message
            return
        if self.held:
            message, self.held = f"{message}. {self.held}", None
        self.sent = self.done
        try:
            await self.report(self.done, max(self.planned, self.done), message)
        except Exception:
            log.debug("progress report failed", exc_info=True)


search_progress: ContextVar[Progress | None] = ContextVar("search_progress", default=None)


@contextmanager
def reporting_progress(report: ProgressReport | None) -> Iterator[None]:
    """Tell `report` about the searches sent inside: the total and how long
    the key's allowance makes them as each batch starts, and the count done
    as each request returns. A context variable, so the tasks a call fans out
    to report to it too. None reports nothing."""
    if report is None:
        yield
        return
    token = search_progress.set(Progress(report))
    try:
        yield
    finally:
        search_progress.reset(token)
