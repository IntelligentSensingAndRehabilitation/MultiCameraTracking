"""Tracing stand-ins for the recorder's two ``threading.Event`` latches (docs/TRACE.md §7).

``FlirRecorder.__init__`` creates ``stop_recording`` and ``stop_frame_set``.
:func:`install` replaces both attributes with :class:`TracingEvent` objects
that behave exactly like ``threading.Event`` and report each ``is_set``,
``set`` and ``clear`` to the trace recorder of the trial in progress,
together with the caller's frame; the recorder tells the observation kinds
apart by the caller's line:

==================  ========================  ====================================
object              call                      observation kind
==================  ========================  ====================================
``stop_recording``  ``is_set()`` at O:1974    ``aligner_stop_recording``
``stop_recording``  ``set()`` (O:2252)        ``stop_request``
``stop_frame_set``  ``is_set()`` at O:1975    ``aligner_stop_frame_set`` (+ ``aligner_stop_frame`` when true)
``stop_frame_set``  ``is_set()`` at O:1731    ``grab_stop_frame_set`` (+ ``grab_stop_frame`` when true)
``stop_frame_set``  ``set()`` (O:1475)        ``set_stop_frame``
either              ``clear()``               ``stop_clear`` (site ``start`` or ``teardown``)
==================  ========================  ====================================

The event is recorded after the underlying call has returned, under the
recorder's single lock.  Between trials (no current recorder) nothing is
recorded, which is how a stop pressed while idle (K31) stays out of the next
trial's trace except through the ``stop_clear`` markers.
"""

from __future__ import annotations

import sys
import threading

EVENT_NAMES = ("stop_recording", "stop_frame_set")


class TracingEvent(threading.Event):
    """A ``threading.Event`` that reports its use to a :class:`tracing_queue.TraceHub`."""

    def __init__(self, name: str, hub) -> None:
        super().__init__()
        if name not in EVENT_NAMES:
            raise ValueError(f"TracingEvent: unknown latch {name!r}")
        self.trace_name = name
        self._hub = hub

    def is_set(self) -> bool:
        value = super().is_set()
        trace = self._hub.current
        if trace is not None:
            trace.on_event_is_set(self.trace_name, value, sys._getframe(1))
        return value

    def set(self) -> None:
        super().set()
        trace = self._hub.current
        if trace is not None:
            trace.on_event_set(self.trace_name, sys._getframe(1))

    def clear(self) -> None:
        super().clear()
        trace = self._hub.current
        if trace is not None:
            trace.on_event_clear(self.trace_name, sys._getframe(1))


def install(recorder, hub) -> None:
    """Replace the two latches of a ``FlirRecorder`` instance, keeping their current state."""
    for name in EVENT_NAMES:
        old = getattr(recorder, name)
        new = TracingEvent(name, hub)
        if old.is_set():
            threading.Event.set(new)
        setattr(recorder, name, new)
