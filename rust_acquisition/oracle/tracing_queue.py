"""The interleaving-trace recorder and the tracing ``Queue`` (plan §8 B3, docs/TRACE.md §7).

O's ``FlirRecorder`` runs unmodified.  The trace is taken by replacing the
objects it uses and by observing it from outside:

===========================  ==========================================================
replaced / observed          module
===========================  ==========================================================
``Queue`` (module global)    :class:`TracingQueue` (this module)
the two ``threading.Event``  :mod:`tracing_event`
``time`` / ``datetime``      :mod:`recording_clock`
``json`` / ``print``         :class:`JsonProxy` / :meth:`TraceHub.traced_print` (this module)
``SystemMonitor`` results    :meth:`TraceHub.wrap_monitor` (this module)
diagnostics callback         :meth:`TraceRecorder.on_diagnostic`
fake camera ``get_image``    :meth:`TraceHub.on_get_image` (the thread map)
===========================  ==========================================================

:class:`TraceRecorder` is the single lock and counter of TRACE.md §7 ("one
lock, one counter"): every event takes its ``seq`` under the recorder lock,
after the observed call has returned.  Queue events are taken inside the
queue's own mutex (``Queue._put`` / ``Queue._get``), so the order of
``meta_put`` and ``aligner_get`` events in the trace is the queue's order.

One Python object serves several observation kinds; they are told apart by
the caller's line (``sys._getframe``).  The line numbers are **not** written
here: they are read from ``fixtures/trace_schema.json``
(``x-observation-kinds[kind].sites``), which WP01b checked against O, and
:func:`load_sites` refuses a recorder source whose SHA-256 is not the one the
schema pins.

A :class:`TraceHub` holds the recorder of the trial in progress (``None``
between trials, when observations are discarded), so the proxies can be
installed once per process while each ``start_acquisition`` gets its own
trace.
"""

from __future__ import annotations

import builtins
import datetime as _datetime
import hashlib
import json as _json
import os
import struct
import sys
import threading
from collections import deque
from queue import Queue
from typing import Any, Callable, Optional

SCHEMA_PATH = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "trace_schema.json")
)

#: Teardown keys whose presence in a file `live_config.present` reports, in schema order.
LIVE_PRESENT_KEYS = [
    "camera_stream_stats",
    "system_snapshots",
    "ptp_offset_end",
    "camera_temperature_end",
    "timespread_alerts",
    "sync_timeout_events",
]

ERROR_COUNTER_KEYS = [
    "incomplete_frames",
    "exceptions",
    "image_none",
    "bad_frames",
    "total_acquired",
    "frame_id_gaps",
]

RUST_ONLY_KINDS = {"stop_liveness", "aligner_exit", "grab_cam_abort", "grab_timeout", "admission"}


class TraceError(RuntimeError):
    """The trace cannot be recorded or is not valid."""


class Sites:
    """Caller lines of O's ``flir_recording_api.py`` per observation kind, from the schema."""

    def __init__(self, schema: dict):
        self.schema = schema
        self.version = schema["x-sched-version"]
        self.o_sha256 = schema["x-oracle"]["o_sha256"]
        self.lines: dict[str, list[int]] = {}
        for kind, info in schema["x-observation-kinds"].items():
            self.lines[kind] = [s["o"] for s in info["sites"] if s.get("file") == "fra"]
        expect = {
            "stop_clear": 4, "stop_request": 1, "aligner_stop_recording": 1,
            "aligner_stop_frame_set": 1, "set_stop_frame": 3, "empty_scan_first": 1,
            "empty_scan_second": 1, "aligner_monotonic": 3, "timeout_queue_depths": 1,
            "row_queue_depths": 1, "row_times": 3, "grab_stop_frame_set": 1,
            "throttle_monotonic": 1, "lane_put": 2,
        }
        for kind, count in expect.items():
            if len(self.lines.get(kind, [])) != count:
                raise TraceError(
                    f"trace_schema.json: expected {count} fra sites for {kind}, "
                    f"found {self.lines.get(kind)}; the recorder and the schema are out of step"
                )

    def line(self, kind: str, index: int = 0) -> int:
        return self.lines[kind][index]


def load_schema(path: str = SCHEMA_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return _json.load(f)


def load_sites(recorder_source: str, schema: Optional[dict] = None) -> Sites:
    """Load the site table and check that ``recorder_source`` is the O file it describes."""
    sites = Sites(schema or load_schema())
    with open(recorder_source, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != sites.o_sha256:
        raise TraceError(
            f"{recorder_source} has SHA-256 {digest}, but trace_schema.json describes "
            f"{sites.o_sha256}: the line table does not apply (is this the oracle tree O?)"
        )
    return sites


def f64(value: float) -> dict:
    """The exact encoding of a float in a value tree (TRACE.md §6)."""
    return {"$f64": struct.pack(">d", float(value)).hex(), "repr": repr(float(value))}


def encode_value(value: Any) -> Any:
    """A SystemMonitor value tree: key order kept, floats as ``$f64``, other numbers integers."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return f64(value)
    if isinstance(value, dict):
        return {str(k): encode_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_value(v) for v in value]
    if hasattr(value, "item"):  # numpy scalars
        return encode_value(value.item())
    raise TraceError(f"cannot encode {type(value).__name__} in a trace value tree")


def format_datetime(value: _datetime.datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%S.%f")


class TraceRecorder:
    """Records the observations of one trial (one ``start_acquisition`` call)."""

    def __init__(self, sites: Sites, recorder: Any, scenario: Optional[str] = None,
                 meta: Optional[dict] = None):
        self.sites = sites
        self.recorder = recorder  # the FlirRecorder instance (read, never written)
        self.scenario = scenario
        self.meta = dict(meta or {})
        self.lock = threading.RLock()
        self.events: list[dict] = []
        self._seq = 0
        self._local = threading.local()
        self._seg_names: dict[str, list] = {}
        self._grab_thread: dict[str, int] = {}
        self._mapped_threads: set = set()
        self._skip_seen = 0
        self._json_rows_put = 0
        self._diagnostic_slot = 0
        self._file_index_dump = 0
        self._file_index_record = 0
        self._pending_dumps: list[tuple[dict, str]] = []
        self.unknown_sites: list[dict] = []
        #: Optional ``callable(serial, item)`` called for every image-queue item a grab
        #: thread puts (B3 derives the image-queue frame-id sequences from the pixel code).
        self.image_observer: Optional[Callable[[str, dict], None]] = None

    # -- core ---------------------------------------------------------------------------

    def emit(self, kind: str, line: Optional[int] = None, thread: Optional[int] = None,
             **payload) -> dict:
        with self.lock:
            if kind != "skip_event":
                self._sweep_skip_events()
            event: dict = {"seq": self._seq, "thread": thread or threading.get_ident()}
            if line is not None:
                event["line"] = line
            event["kind"] = kind
            event.update(payload)
            self._seq += 1
            self.events.append(event)
            return event

    def _sweep_skip_events(self) -> None:
        """Record ``skip_event`` for entries appended to ``_frame_skip_events`` since the last look.

        Every grab thread appends to the one list (O:1774).  An entry is always
        appended between that thread's stop check and its next queue put, and
        this runs before any event is recorded, so the ``skip_event`` lands at
        the right place of its camera's stream whichever thread notices it.
        """
        entries = getattr(self.recorder, "_frame_skip_events", None)
        if not entries:
            return
        count = len(entries)
        while self._skip_seen < count:
            slot = self._skip_seen
            serial = entries[slot]["camera_serial"]
            self._skip_seen += 1
            self.emit("skip_event", line=self.sites.line("skip_event"),
                      thread=self._grab_thread.get(serial), serial=serial, slot=slot)

    def note_unknown_site(self, what: str, line: int) -> None:
        with self.lock:
            if len(self.unknown_sites) < 50:
                self.unknown_sites.append({"what": what, "line": line})

    # -- queues ---------------------------------------------------------------------------

    def queue_role(self, queue: "TracingQueue") -> tuple:
        rec = self.recorder
        for serial, q in getattr(rec, "acquisition_queue", {}).items():
            if q is queue:
                return ("acq", serial)
        for serial, q in getattr(rec, "image_queue_dict", {}).items():
            if q is queue:
                return ("image", serial)
        if getattr(rec, "json_queue", None) is queue:
            return ("json", None)
        if getattr(rec, "records_queue", None) is queue:
            return ("records", None)
        return (None, None)

    def _seg(self, serial: str, base_filename: Optional[str]) -> int:
        if base_filename is None:
            return 0
        names = self._seg_names.setdefault(serial, [])
        if not names or names[-1] != base_filename:
            names.append(base_filename)
        return len(names) - 1

    def encode_item(self, serial: str, item: Optional[dict]) -> Optional[dict]:
        """A metadata item as the trace writes it (TRACE.md §6 "Items")."""
        if item is None:
            return None
        base = item.get("base_filename")
        out: dict = {
            "timestamp": int(item["timestamp"]),
            "frame_id": int(item["frame_id"]),
            "skipped": bool(item.get("skipped", False)),
            "seg": self._seg(serial, base),
        }
        if "frame_id_abs" in item:
            out["frame_id_abs"] = int(item["frame_id_abs"])
        if "frame_count" in item:
            out["frame_count"] = int(item["frame_count"])
        if "serial_msg" in item:
            msg = item["serial_msg"]
            out["serial_msg"] = msg if isinstance(msg, str) else list(msg)
        if base is not None:
            out["base_filename"] = base
        return out

    def on_put(self, queue: "TracingQueue", item: Any, line: int) -> None:
        role, serial = queue.role(self)
        if role == "acq":
            encoded = self.encode_item(serial, item)
            queue.shadow.append(encoded)
            self._grab_thread.setdefault(serial, threading.get_ident())
            self.emit("meta_put", line=line, serial=serial, item=encoded)
        elif role == "image":
            if item is None:
                return  # teardown end marker (main thread); not an observation
            if self.image_observer is not None:
                self.image_observer(serial, item)
            sites = self.sites.lines["lane_put"]
            if line not in sites:
                self.note_unknown_site("image_queue.put", line)
            self.emit("lane_put", line=line, serial=serial, placeholder=(line == sites[0]),
                      seg=self._seg(serial, item.get("base_filename")))
        elif role == "json":
            if item is None:
                queue.shadow.append(None)
                self.emit("json_put", line=line, item=None)
            else:
                with self.lock:
                    ref = {"row": self._json_rows_put}
                    self._json_rows_put += 1
                    queue.shadow.append(ref)
                    self.emit("json_put", line=line, item=dict(ref))
        elif role == "records":
            with self.lock:
                ptp = getattr(self._local, "ptp_jump_print", 0)
                self._local.ptp_jump_print = 0
                self.emit("record_counts", file_index=self._file_index_record,
                          frame_skip_events=int(item["frame_skip_count"]), ptp_jump_events=int(ptp))
                self._file_index_record += 1

    def on_get(self, queue: "TracingQueue", item: Any, line: int) -> None:
        role, serial = queue.role(self)
        if role == "acq":
            encoded = queue.shadow.popleft() if queue.shadow else self.encode_item(serial, item)
            self.emit("aligner_get", line=line, serial=serial, item=encoded)
        elif role == "json":
            ref = queue.shadow.popleft() if queue.shadow else None
            self.emit("json_get", line=line, item=ref)

    def on_scan(self, queue: "TracingQueue", what: str, value: Any, line: int) -> None:
        """``empty()`` / ``qsize()`` of an acquisition queue: one event per scan of all cameras."""
        role, _serial = queue.role(self)
        if role != "acq":
            return
        if what == "empty":
            if line == self.sites.line("empty_scan_first"):
                kind, field = "empty_scan_first", "empty"
            elif line == self.sites.line("empty_scan_second"):
                kind, field = "empty_scan_second", "empty"
            else:
                return self.note_unknown_site("acquisition_queue.empty", line)
        else:
            if line == self.sites.line("timeout_queue_depths"):
                kind, field = "timeout_queue_depths", "depths"
            elif line == self.sites.line("row_queue_depths"):
                kind, field = "row_queue_depths", "depths"
            else:
                return self.note_unknown_site("acquisition_queue.qsize", line)
        scans = self._local.__dict__.setdefault("scans", {})
        values = scans.setdefault(kind, [])
        values.append(value)
        if len(values) == len(self.recorder.cam_serials):
            scans[kind] = []
            self.emit(kind, line=line, **{field: values})

    # -- events and clocks (called by tracing_event / recording_clock) -------------------------

    def on_event_is_set(self, name: str, value: bool, frame) -> None:
        line = frame.f_lineno
        if name == "stop_recording":
            if line == self.sites.line("aligner_stop_recording"):
                self.emit("aligner_stop_recording", line=line, value=value)
            else:
                self.note_unknown_site("stop_recording.is_set", line)
            return
        if line == self.sites.line("aligner_stop_frame_set"):
            self.emit("aligner_stop_frame_set", line=line, value=value)
            if value:
                # O:1979/O:1981: the stop_frame read that follows (TRACE.md §7).
                self.emit("aligner_stop_frame", line=self.sites.line("aligner_stop_frame", 1),
                          value=int(self.recorder.stop_frame))
        elif line == self.sites.line("grab_stop_frame_set"):
            local = frame.f_locals
            serial = local.get("camera_serial")
            payload: dict = {"serial": serial, "value": value}
            if isinstance(local.get("frame_idx"), int):
                payload["frame_idx"] = local["frame_idx"]
            self._grab_thread[serial] = threading.get_ident()
            self.emit("grab_stop_frame_set", line=line, **payload)
            if value:
                self.emit("grab_stop_frame", line=self.sites.line("grab_stop_frame"),
                          serial=serial, value=int(self.recorder.stop_frame))
        else:
            self.note_unknown_site("stop_frame_set.is_set", line)

    def on_event_set(self, name: str, frame) -> None:
        if name == "stop_recording":
            self.emit("stop_request", line=frame.f_lineno)
        else:
            self.emit("set_stop_frame", line=frame.f_lineno,
                      frame_counter=int(getattr(self.recorder, "frame_counter", 0)),
                      stop_frame=int(self.recorder.stop_frame))

    def on_event_clear(self, name: str, frame) -> None:
        line = frame.f_lineno
        sites = self.sites.lines["stop_clear"]
        if line in sites:
            self.emit("stop_clear", line=line, site="start" if sites.index(line) < 2 else "teardown")
        else:
            self.note_unknown_site(f"{name}.clear", line)

    def on_monotonic(self, t_ns: int, frame) -> None:
        line = frame.f_lineno
        sites = self.sites.lines["aligner_monotonic"]
        if line in sites:
            site = ("wait_start", "wait_elapsed", "wait_reset")[sites.index(line)]
            self.emit("aligner_monotonic", line=line, site=site, t_ns=t_ns)
        elif line == self.sites.line("throttle_monotonic"):
            # Called from throttled_print(); its caller is get_camera_image.
            outer = frame.f_back
            serial = outer.f_locals.get("camera_serial") if outer is not None else None
            self.emit("throttle_monotonic", line=line, serial=serial, t_ns=t_ns)
        else:
            self.note_unknown_site("time.monotonic", line)

    def on_wall_clock(self, which: str, value: _datetime.datetime, frame) -> None:
        line = frame.f_lineno
        sites = self.sites.lines["row_times"]
        if which == "utcnow" and line == sites[1]:
            self._local.row_utc = value
        elif which == "now" and line == sites[2]:
            utc = getattr(self._local, "row_utc", None)
            if utc is None:
                raise TraceError("row_times: now() without the preceding utcnow()")
            self._local.row_utc = None
            self.emit("row_times", line=sites[0], utc=format_datetime(utc), local=format_datetime(value))
        else:
            self.note_unknown_site(f"datetime.{which}", line)

    # -- observers ----------------------------------------------------------------------------

    def on_get_image(self, serial: str) -> None:
        ident = threading.get_ident()
        with self.lock:
            if (ident, serial) in self._mapped_threads:
                return
            self._mapped_threads.add((ident, serial))
            self._grab_thread[serial] = ident
            self.emit("thread_map", line=self.sites.line("thread_map"), serial=serial)

    def on_diagnostic(self, envelope: dict) -> None:
        with self.lock:
            serial = str(envelope.get("details", {}).get("serial", "?"))
            self.emit("diagnostic_fired", line=self.sites.line("diagnostic_fired"),
                      serial=serial, code=str(envelope.get("code")), slot=self._diagnostic_slot)
            self._diagnostic_slot += 1

    def on_json_dump(self, path: str) -> None:
        """``json.dump`` of a sidecar returned: place ``live_config`` here, fill it at finalize."""
        with self.lock:
            event = self.emit("live_config", file_index=self._file_index_dump, present=[],
                              frame_skip_events=0, ptp_jump_events=0, camera_error_counters={})
            self._file_index_dump += 1
            self._pending_dumps.append((event, path))

    def on_print(self, args: tuple) -> None:
        if args and isinstance(args[0], str) and args[0].startswith("  PTP timestamp jumps detected ("):
            text = args[0]
            self._local.ptp_jump_print = int(text[text.index("(") + 1:text.index(")")])

    def on_latest_snapshot(self, snapshot: Any) -> None:
        self.emit("latest_snapshot", line=self.sites.line("latest_snapshot"),
                  snapshot=encode_value(snapshot))

    def on_monitor_snapshots(self, snapshots: list) -> None:
        self.emit("monitor_snapshots", line=self.sites.line("monitor_snapshots"),
                  snapshots=[encode_value(s) for s in snapshots])

    # -- result -------------------------------------------------------------------------------

    def finalize(self) -> dict:
        """The trace object.  Call after ``start_acquisition`` returned (files are closed)."""
        with self.lock:
            self._sweep_skip_events()
            for event, path in self._pending_dumps:
                with open(path, "r", encoding="utf-8") as f:
                    data = _json.load(f)
                event["present"] = [k for k in LIVE_PRESENT_KEYS if k in data]
                event["frame_skip_events"] = len(data.get("frame_skip_events", []))
                event["ptp_jump_events"] = len(data.get("ptp_jump_events", []))
                event["camera_error_counters"] = {
                    serial: {k: int(counters[k]) for k in ERROR_COUNTER_KEYS}
                    for serial, counters in data.get("camera_error_summary", {}).items()
                }
            self._pending_dumps = []
            rec = self.recorder
            trace: dict = {
                "schema": "mct-acq-trace",
                "version": self.sites.version,
                "producer": "python-oracle",
            }
            if self.scenario:
                trace["scenario"] = self.scenario
            trace["cam_serials"] = list(getattr(rec, "cam_serials", []))
            trace["recording"] = getattr(rec, "video_base_file", None) is not None
            trace["chunk_data"] = bool(getattr(rec, "chunk_data", False))
            trace["serial_enabled"] = bool(getattr(rec, "serial_enabled", False))
            trace["buffer_mode"] = "parity"
            if self.meta:
                trace["meta"] = {str(k): str(v) for k, v in self.meta.items()}
            trace["events"] = [dict(e) for e in self.events]
            return trace


class TraceHub:
    """Holds the recorder of the trial in progress; the installed proxies forward to it."""

    def __init__(self) -> None:
        self.current: Optional[TraceRecorder] = None

    # Installed as ``fra.Queue``.
    def queue_factory(self, maxsize: int = 0) -> "TracingQueue":
        return TracingQueue(maxsize, hub=self)

    def on_get_image(self, serial: str) -> None:
        trace = self.current
        if trace is not None:
            trace.on_get_image(serial)

    def traced_print(self, *args, **kwargs) -> None:
        trace = self.current
        if trace is not None:
            trace.on_print(args)
        builtins.print(*args, **kwargs)

    def wrap_monitor(self, monitor_class) -> None:
        """Observe ``SystemMonitor.get_latest_snapshot`` / ``get_snapshots`` results (class patch)."""
        if getattr(monitor_class, "_mct_traced", False):
            return
        hub = self
        original_latest = monitor_class.get_latest_snapshot
        original_all = monitor_class.get_snapshots

        def get_latest_snapshot(self):
            result = original_latest(self)
            trace = hub.current
            if trace is not None:
                trace.on_latest_snapshot(result)
            return result

        def get_snapshots(self):
            result = original_all(self)
            trace = hub.current
            if trace is not None:
                trace.on_monitor_snapshots(result)
            return result

        monitor_class.get_latest_snapshot = get_latest_snapshot
        monitor_class.get_snapshots = get_snapshots
        monitor_class._mct_traced = True


class JsonProxy:
    """Stands in for the ``json`` module in the recorder's namespace; observes ``dump``."""

    def __init__(self, hub: TraceHub):
        self._hub = hub

    def dump(self, obj, fp, *args, **kwargs):
        result = _json.dump(obj, fp, *args, **kwargs)
        trace = self._hub.current
        name = getattr(fp, "name", None)
        if trace is not None and isinstance(name, str) and threading.current_thread().name == "write_metadata":
            trace.on_json_dump(name)
        return result

    def __getattr__(self, name: str):
        return getattr(_json, name)


class TracingQueue(Queue):
    """``queue.Queue`` with the same behaviour, reporting its operations to the trace.

    ``put``/``get`` are reported from inside the queue mutex (``_put``/``_get``),
    ``empty``/``qsize`` after they return.  ``task_done`` and ``join`` are not
    observations (TRACE.md §7 "Not recorded").
    """

    def __init__(self, maxsize: int = 0, hub: Optional[TraceHub] = None):
        super().__init__(maxsize)
        self._hub = hub
        self._role: tuple = (None, None)
        #: Trace encodings of the queued items, in queue order.
        self.shadow: deque = deque()

    def role(self, trace: TraceRecorder) -> tuple:
        if self._role[0] is None:
            self._role = trace.queue_role(self)
        return self._role

    def _trace(self) -> Optional[TraceRecorder]:
        return self._hub.current if self._hub is not None else None

    def _put(self, item) -> None:
        super()._put(item)
        trace = self._trace()
        if trace is not None:
            # _put <- Queue.put <- the recorder
            trace.on_put(self, item, sys._getframe(2).f_lineno)

    def _get(self):
        item = super()._get()
        trace = self._trace()
        if trace is not None:
            trace.on_get(self, item, sys._getframe(2).f_lineno)
        return item

    def empty(self) -> bool:
        value = super().empty()
        trace = self._trace()
        if trace is not None:
            trace.on_scan(self, "empty", value, sys._getframe(1).f_lineno)
        return value

    def qsize(self) -> int:
        value = super().qsize()
        trace = self._trace()
        if trace is not None:
            trace.on_scan(self, "qsize", value, sys._getframe(1).f_lineno)
        return value


def install(recorder_module, hub: TraceHub) -> None:
    """Replace ``Queue``, ``json`` and ``print`` in the recorder module's namespace."""
    recorder_module.Queue = hub.queue_factory
    recorder_module.json = JsonProxy(hub)
    recorder_module.print = hub.traced_print


# --------------------------------------------------------------------------------------
# Loader invariants (TRACE.md §9), mirrored from Trace::validate
# --------------------------------------------------------------------------------------


def check_invariants(trace: dict) -> list:
    """Problems with a trace beyond its JSON shape (TRACE.md §9).  Empty list = valid."""
    problems: list[str] = []
    serials = trace.get("cam_serials", [])
    if trace.get("schema") != "mct-acq-trace":
        problems.append("schema is not mct-acq-trace")
    if not serials or len(set(serials)) != len(serials):
        problems.append("cam_serials is empty or has duplicates")
    python = trace.get("producer") == "python-oracle"
    if python and trace.get("buffer_mode") != "parity":
        problems.append("a python-oracle trace must have buffer_mode parity")

    last_seq = -1
    put_rows = got_rows = 0
    slots = {"skip_event": 0, "diagnostic_fired": 0}
    fired: set = set()
    monitor_events = 0
    put_items: dict[str, list] = {}
    got_items: dict[str, list] = {}
    for event in trace.get("events", []):
        kind = event.get("kind")
        where = f"event seq {event.get('seq')} ({kind})"
        if not isinstance(event.get("seq"), int) or event["seq"] <= last_seq:
            problems.append(f"{where}: seq is not strictly increasing")
        else:
            last_seq = event["seq"]
        if python and kind in RUST_ONLY_KINDS:
            problems.append(f"{where}: Rust-only kind in a python-oracle trace")
        if "serial" in event and kind != "diagnostic_fired" and event["serial"] not in serials:
            problems.append(f"{where}: serial {event['serial']!r} is not in cam_serials")
        for field in ("empty", "depths", "last_grab_ns"):
            if field in event and len(event[field]) != len(serials):
                problems.append(f"{where}: {field} has {len(event[field])} entries for {len(serials)} cameras")
        if kind == "live_config" and set(event["camera_error_counters"]) != set(serials):
            problems.append(f"{where}: camera_error_counters does not cover exactly cam_serials")
        if kind == "row_times":
            for field in ("utc", "local"):
                try:
                    _datetime.datetime.strptime(event[field], "%Y-%m-%dT%H:%M:%S.%f")
                except (ValueError, KeyError, TypeError):
                    problems.append(f"{where}: {field} does not parse")
        if kind in ("meta_put", "aligner_get"):
            item = event.get("item")
            if item is not None and isinstance(item.get("serial_msg"), str) \
                    and len(item["serial_msg"].encode("utf-8")) > 23:
                problems.append(f"{where}: serial_msg does not fit 23 UTF-8 bytes")
            if kind == "meta_put" and not event.get("closed"):
                put_items.setdefault(event["serial"], []).append(item)
            elif kind == "aligner_get":
                got_items.setdefault(event["serial"], []).append(item)
        if kind in ("json_put", "json_get") and event.get("item") is not None:
            row = event["item"].get("row")
            if kind == "json_put":
                if row != put_rows:
                    problems.append(f"{where}: row {row}, expected {put_rows}")
                put_rows += 1
            else:
                if row != got_rows:
                    problems.append(f"{where}: row {row}, expected {got_rows}")
                got_rows += 1
                if got_rows > put_rows:
                    problems.append(f"{where}: more rows got than put")
        if kind in slots:
            if event.get("slot") != slots[kind]:
                problems.append(f"{where}: slot {event.get('slot')}, expected {slots[kind]}")
            slots[kind] += 1
        if kind == "diagnostic_fired":
            key = (event.get("serial"), event.get("code"))
            if key in fired:
                problems.append(f"{where}: {key} fired twice")
            fired.add(key)
        if kind == "monitor_snapshots":
            monitor_events += 1
        if kind == "admission" and event.get("outcome") == "admitted":
            problems.append(f"{where}: admission never records 'admitted'")
    if monitor_events > 1:
        problems.append("more than one monitor_snapshots event")

    for serial in serials:
        delivered = put_items.get(serial, [])
        # 10: seg starts at 0 and grows by at most one between delivered items; names agree.
        previous_seg, previous_name = None, None
        for item in delivered:
            if item is None:
                continue
            seg, name = item["seg"], item.get("base_filename")
            if previous_seg is None:
                if seg != 0:
                    problems.append(f"{serial}: first seg is {seg}, not 0")
            else:
                if seg not in (previous_seg, previous_seg + 1):
                    problems.append(f"{serial}: seg jumps from {previous_seg} to {seg}")
                if name is not None and previous_name is not None \
                        and (name != previous_name) != (seg != previous_seg):
                    problems.append(f"{serial}: seg and base_filename disagree at seg {seg}")
            previous_seg, previous_name = seg, name
        # 11: what the aligner popped is a prefix of what the grab thread put.
        popped = got_items.get(serial, [])
        if serial in put_items and popped != delivered[:len(popped)]:
            problems.append(f"{serial}: aligner_get items are not a prefix of meta_put items")
    return problems
