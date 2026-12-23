"""The recording clock: real time, observed (plan §8 B3, docs/TRACE.md §6 and §7).

B3 runs O's recorder on real time.  This module does not virtualise time; it
stands in for the ``time`` and ``datetime`` modules *in the recorder module's
namespace only*, so that each reading the trace needs is recorded as it is
returned:

* ``time.monotonic()`` reads ``time.monotonic_ns()``, records the integer and
  returns ``ns / 1e9`` (TRACE.md §6: Rust rebuilds the same float, so
  ``elapsed`` and ``round(elapsed, 2)`` are bit-identical).  Caller line
  O:1995 / O:1997 / O:2013 gives ``aligner_monotonic`` (sites ``wait_start``,
  ``wait_elapsed``, ``wait_reset``), O:1721 gives ``throttle_monotonic``.
* ``datetime.datetime.utcnow()`` at O:1380 and ``datetime.datetime.now()`` at
  O:1381 give one ``row_times`` event per aligned row.

Everything else (``time.sleep``, ``datetime.timedelta``, ``strptime``, ...)
passes through untouched, and the values handed to the recorder are ordinary
``float`` and ``datetime.datetime`` objects.

The only waits that are *shortened* are the two pure ones named by the plan,
during which no interleaving-relevant loop runs: ``await asyncio.sleep(10)``
after enabling PTP (O ``synchronize_cameras``) and ``await asyncio.sleep(15)``
in ``reset_cameras``.  :class:`ShortenedAsyncio` replaces ``asyncio`` in the
recorder's namespace and scales exactly those durations; the requested
durations are kept in :attr:`ShortenedAsyncio.requested` so the golden can
show them.
"""

from __future__ import annotations

import asyncio as _asyncio
import datetime as _datetime
import sys
import time as _time

#: ``asyncio.sleep`` durations (seconds) that are pure waits and may be shortened.
PURE_WAITS = (10, 15)


class RecordingTime:
    """Stands in for the ``time`` module in the recorder's namespace."""

    def __init__(self, hub) -> None:
        self._hub = hub

    def monotonic(self) -> float:
        t_ns = _time.monotonic_ns()
        trace = self._hub.current
        if trace is not None:
            trace.on_monotonic(t_ns, sys._getframe(1))
        return t_ns / 1e9

    def __getattr__(self, name: str):
        return getattr(_time, name)


class _RecordingDatetimeClass:
    """Stands in for the ``datetime.datetime`` class: ``utcnow``/``now`` are observed."""

    def __init__(self, hub) -> None:
        self._hub = hub

    def utcnow(self) -> _datetime.datetime:
        value = _datetime.datetime.utcnow()
        trace = self._hub.current
        if trace is not None:
            trace.on_wall_clock("utcnow", value, sys._getframe(1))
        return value

    def now(self, tz=None) -> _datetime.datetime:
        value = _datetime.datetime.now(tz)
        trace = self._hub.current
        if trace is not None and tz is None:
            trace.on_wall_clock("now", value, sys._getframe(1))
        return value

    def __call__(self, *args, **kwargs) -> _datetime.datetime:
        return _datetime.datetime(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(_datetime.datetime, name)


class RecordingDatetime:
    """Stands in for the ``datetime`` module in the recorder's namespace."""

    def __init__(self, hub) -> None:
        self.datetime = _RecordingDatetimeClass(hub)

    def __getattr__(self, name: str):
        return getattr(_datetime, name)


class ShortenedAsyncio:
    """Stands in for ``asyncio`` in the recorder's namespace; shortens the two pure waits."""

    def __init__(self, scale: float = 0.001) -> None:
        if not 0.0 <= scale <= 1.0:
            raise ValueError("pure-wait scale must be within [0, 1]")
        self.scale = scale
        #: Durations the recorder asked for, in call order.
        self.requested: list = []

    async def sleep(self, delay, result=None):
        self.requested.append(delay)
        actual = delay * self.scale if delay in PURE_WAITS else delay
        return await _asyncio.sleep(actual, result)

    def __getattr__(self, name: str):
        return getattr(_asyncio, name)


def install(recorder_module, hub, pure_wait_scale: float = 0.001) -> ShortenedAsyncio:
    """Replace ``time``, ``datetime`` and ``asyncio`` in the recorder module's namespace."""
    recorder_module.time = RecordingTime(hub)
    recorder_module.datetime = RecordingDatetime(hub)
    shortened = ShortenedAsyncio(pure_wait_scale)
    recorder_module.asyncio = shortened
    return shortened
