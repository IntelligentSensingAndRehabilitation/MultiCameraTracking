"""H1 configure parity: driver, settings read-back diff, jumbo and restore checks (plan §8 L-D H1, §9.3, §9.6; WP61).

v1 scope (plan §14.3): **write-log equality** between the Python reference and
the Rust engine over configure / start / teardown on 1 camera, then 2; the
**settings read-back diff** (values at the current selector state, no selector
iteration); **jumbo verification**; the **restore order** of §9.3 verified
from the read-backs.  The poisoned dump diff is cut for v1 (X14; see
:mod:`poison`).

Sub-commands
------------
``h1``
    The whole H1 procedure.  For each camera count (default ``1,2``) it
    generates a test YAML from the base config (``config_scan``: only allocated
    cameras; GPIO lines only as granted by the allocation), runs the two arms
    one after the other on the same cameras and the same YAML, then compares.
    ``--dry-run`` touches no camera: it validates the allocation, the
    environment, the oracle tree and the Rust binary, prints the generated
    config's effective GPIO and the exact commands of every arm, and exits 0
    only if a real run would be allowed to start.
``python-arm``
    One guarded run of the Python reference (``run_python_engine.EngineRun``)
    that also dumps the settings after configure and after the run.  Takes the
    arguments of ``run_python_engine``.
``dump-diff A B``, ``jumbo DUMP...``, ``restore-check REPORT``
    The single checks, on files.

The arms
--------
*Python arm* (``<root>/<run>-cN-<order>-py/``): ``python_write_log.jsonl``,
``REPORT.json`` (with ``settings_dump`` and ``restore``), ``python/rec*``.

*Rust arm* (``<root>/<run>-cN-<order>-rs/``): started from ``--rust-cmd``, a
command template with the placeholders ``{rs_engine}``, ``{config}``,
``{run_id}``, ``{root}``, ``{run_dir}``, ``{allocation}``, ``{frames}``,
``{write_log}``, ``{iface}``, ``{configs_dir}``.  The default is the command
line of ``rs_engine`` (WP60, ``crates/acquisition-hw/src/cli.rs``)::

    {rs_engine} record --config {config} --run-id {run_id} --root {root}
        --allocation {allocation} --frames {frames} --iface {iface}
        --configs-dir {configs_dir} --write-log {write_log} --settings-dump

``rs_engine record`` takes ``--config`` as a base config and regenerates a test
YAML from it under ``<root>/configs`` (``test_<name>``); given this driver's
generated YAML that is the same camera set.  ``record`` encodes MKV by default
and is refused unless ``rs_engine`` was built with
``--features link-spinnaker,ffmpeg-nvenc``; with a binary that has only
``link-spinnaker``, pass the default template plus ``--video none`` as
``--rust-cmd`` (the camera writes H1 compares are the same).  The default
template is checked against the binary's option table by
``tests/test_wp61_h1.py``.

The arm must exit 0 and leave, in ``{run_dir}``: the write log (format in
:mod:`write_log_diff`) and a ``REPORT.json`` with ``status: "ok"``,
``released: true``, ``restore`` (per serial, the step list of
``restore.RestoreReport.as_json``) and ``settings_dump`` (format below).
Outside the phases ``configure`` / ``start`` / ``run`` its write log may hold
only restore writes and PTP latch commands (:func:`write_log_diff.check_outside`).

Stopping an arm.  On an arm timeout or Ctrl-C the driver sends the arm SIGINT,
waits, then SIGTERM, and **never SIGKILL**: an arm that holds cameras must
stop, restore and release them itself (the Python arm latches a watchdog abort
on either signal; ``rs_engine`` handles both the same way and exits 3).  No
later step runs.

``--rust-arm synth`` (simulation: no Spinnaker fake sits under ``rs_engine``)
derives the Rust arm's files from the Python arm.  It proves the harness, not
the engine: the H1 report then says ``verdict: "SIMULATED"``.

Settings dump
-------------
``{"schema": "mct-settings-dump", "version": 1, "dumps": {"after_configure":
{serial: {"camera": {node: value}, "tl_stream": {...}, "tl_device": {...}}},
"after_run": {...}}}``; a node that is absent or unreadable is ``null``.
``after_configure`` is taken with the cameras configured and not streaming;
``after_run`` after the engine's own teardown and before the harness restore.
The compared set is every node the init script (plan Appendix D.2) or start /
teardown touches, the TL-stream buffer nodes and ``GevSCPSPacketSize`` /
``GevSCPD`` / ``GevIEEE1588*``.  Counters and latched values are volatile: they
are reported (and their deltas feed the jumbo check) but not diffed.

Jumbo (§9.6): host NIC MTU 9000 and speed 10000 (``rmem_max`` is recorded and
warned on, never changed); camera ``GevSCPSPacketSize`` reads 9000 and
``GevSCPD`` 25000; TL ``StreamPacketsPerFrameCount`` is consistent with
9000-byte packets; missed-packet / lost / dropped / resend deltas are reported
and the missed-packet delta must be zero.

Exit status: 0 pass, 1 a check failed, 2 refused or usage, 3 an arm aborted.

Tests: ``rust_acquisition/harness/tests/test_wp61_h1.py``.
"""
from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import rust_acquisition.oracle.guards  # noqa: E402,F401  (first: no DataJoint, no unguarded PySpin)

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shlex  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from typing import Any, Mapping, Optional, Sequence  # noqa: E402

from rust_acquisition.harness import (alloc, config_scan, restore, run_python_engine, safety,  # noqa: E402
                                      write_log_diff)

DEFAULT_BASE_CONFIG = "/configs/cotton_lab_config_12_cam.yaml"
DUMP_SCHEMA = "mct-settings-dump"
H1_SCHEMA = "mct-h1-report"
RUST_WRITE_LOG_NAME = "rust_write_log.jsonl"
H1_REPORT_NAME = "H1_REPORT.json"
#: The Rust arm: ``rs_engine record`` (``crates/acquisition-hw/src/cli.rs``).  Every option here
#: must be one that binary accepts (``tests/test_wp61_h1.py`` checks the template against it).
DEFAULT_RUST_CMD = ("{rs_engine} record --config {config} --run-id {run_id} --root {root} "
                    "--allocation {allocation} --frames {frames} --iface {iface} --configs-dir {configs_dir} "
                    "--write-log {write_log} --settings-dump")
EXIT_OK, EXIT_FAILED, EXIT_REFUSED, EXIT_ABORTED = 0, 1, 2, 3
#: Seconds an arm gets to stop, restore and release after each stop signal.
ARM_STOP_GRACE_S = 180.0

#: Camera-nodemap nodes that are dumped and diffed (init script D.2, start D.3, teardown D.7, PTP).
CAMERA_NODES = (
    "BinningHorizontal", "BinningVertical", "Width", "Height", "WidthMax", "HeightMax", "OffsetX", "OffsetY",
    "ReverseX", "ReverseY", "ExposureAuto", "ExposureTime", "GainAuto", "GevSCPSPacketSize", "GevSCPD",
    "LineSelector", "LineMode", "V3_3Enable", "ChunkModeActive", "ChunkSelector", "ChunkEnable",
    "ActionDeviceKey", "ActionGroupKey", "ActionGroupMask",
    "TriggerSelector", "TriggerMode", "TriggerSource", "TriggerActivation", "TriggerOverlap",
    "SerialPortSelector", "SerialPortSource", "SerialPortBaudRate", "SerialPortDataBits", "SerialPortStopBits",
    "SerialPortParity", "GevIEEE1588", "GevIEEE1588Mode", "GevIEEE1588Status", "PixelFormat", "AcquisitionMode",
    "AcquisitionFrameRate", "AcquisitionFrameRateEnable", "AcquisitionResultingFrameRate",
    "DeviceLinkThroughputLimit", "DeviceLinkSpeed", "GevLinkSpeed",
)
#: Read-only candidates for a configurable PTP domain (plan D7); recorded, diffed like the others.
PTP_DOMAIN_CANDIDATES = ("GevIEEE1588DomainNumber", "PtpDomainNumber", "GevIEEE1588ClockAccuracy")
#: Camera nodes that are reported but never diffed.
CAMERA_VOLATILE = ("Gain", "DeviceTemperature", "TransferQueueOverflowCount", "TimestampLatchValue",
                   "GevIEEE1588OffsetFromMasterLatched")
TL_STREAM_NODES = ("StreamBufferCountMode", "StreamBufferCountManual", "StreamBufferCountResult",
                   "StreamBufferHandlingMode", "StreamPacketsPerFrameCount")
TL_STREAM_VOLATILE = ("StreamMissedPacketCount", "StreamLostFrameCount", "StreamDroppedFrameCount",
                      "StreamPacketResendRequestCount", "StreamPacketResendRequestedPacketCount",
                      "StreamPacketResendReceivedPacketCount", "StreamIncompleteFrameCount")
TL_DEVICE_NODES = ("DeviceAccessStatus", "GevDeviceIPAddress", "GevDeviceSubnetMask", "GevDeviceLinkSpeed")
DUMP_PLAN = {"camera": CAMERA_NODES + PTP_DOMAIN_CANDIDATES + CAMERA_VOLATILE,
             "tl_stream": TL_STREAM_NODES + TL_STREAM_VOLATILE, "tl_device": TL_DEVICE_NODES}
VOLATILE = {"camera": frozenset(CAMERA_VOLATILE), "tl_stream": frozenset(TL_STREAM_VOLATILE),
            "tl_device": frozenset(("DeviceAccessStatus",))}
DUMP_LABELS = ("after_configure", "after_run")

PACKET_SIZE, PACKET_DELAY, HOST_MTU, HOST_SPEED = 9000, 25000, 9000, 10000
#: IP (20) + UDP (8) + GVSP (8) header bytes in each stream packet.
GVSP_OVERHEAD = 36
RMEM_MAX_WARN = 10 * 1024 * 1024
BYTES_PER_PIXEL = {"Mono8": 1, "BayerRG8": 1, "BayerBG8": 1, "BayerGR8": 1, "BayerGB8": 1}


class H1Error(Exception):
    """An input of a check is missing or malformed."""


# --------------------------------------------------------------------------------------
# Dump (read-only)
# --------------------------------------------------------------------------------------


def dump_camera(guard, handle) -> dict:
    """Read the dump plan from one initialised PySpin camera handle.  Reads only; no selector is moved."""
    maps = {"camera": handle.GetNodeMap, "tl_stream": handle.GetTLStreamNodeMap,
            "tl_device": handle.GetTLDeviceNodeMap}
    out: dict = {}
    for kind, nodes in DUMP_PLAN.items():
        values: dict = {}
        try:
            nodemap = maps[kind]()
        except Exception as exc:  # noqa: BLE001 - a dump never stops a run
            out[kind] = {"_error": f"{type(exc).__name__}: {exc}"}
            continue
        for node in nodes:
            try:
                values[node] = _jsonable(guard.read_node(nodemap, node))
            except Exception:  # noqa: BLE001 - unreadable in this state
                values[node] = None
        out[kind] = values
    return out


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    try:
        return value.item()  # numpy scalar
    except AttributeError:
        return str(value)


def settings_document(dumps: Mapping, stack: str) -> dict:
    return {"schema": DUMP_SCHEMA, "version": 1, "stack": stack, "dumps": dict(dumps)}


def load_dumps(path_or_document) -> dict:
    """``label -> serial -> kind -> node -> value`` from a dump file, a REPORT.json or a document."""
    document = path_or_document
    if isinstance(path_or_document, str):
        try:
            with open(path_or_document, "r", encoding="utf-8") as handle:
                document = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise H1Error(f"{path_or_document}: {exc}") from exc
    if isinstance(document, dict) and isinstance(document.get("settings_dump"), dict):
        document = document["settings_dump"]
    if not isinstance(document, dict) or document.get("schema") != DUMP_SCHEMA or "dumps" not in document:
        raise H1Error(f"not a {DUMP_SCHEMA} document")
    return document["dumps"]


def diff_dumps(a: Mapping, b: Mapping, names: Sequence[str] = ("python", "rust")) -> dict:
    """Differences between two stacks' dumps, volatile nodes excluded.  ``equal`` is the verdict."""
    differences, compared = [], 0
    for label in sorted(set(a) | set(b)):
        for serial in sorted(set(a.get(label, {})) | set(b.get(label, {}))):
            left, right = a.get(label, {}).get(serial), b.get(label, {}).get(serial)
            if left is None or right is None:
                differences.append({"label": label, "serial": serial, "kind": None, "node": None,
                                    names[0]: "present" if left is not None else "missing",
                                    names[1]: "present" if right is not None else "missing"})
                continue
            for kind in sorted(set(left) | set(right)):
                nodes_a, nodes_b = left.get(kind) or {}, right.get(kind) or {}
                for node in sorted(set(nodes_a) | set(nodes_b)):
                    if node in VOLATILE.get(kind, ()) or node.startswith("_"):
                        continue
                    compared += 1
                    value_a, value_b = nodes_a.get(node), nodes_b.get(node)
                    if not restore.same_value(value_a, value_b) and not _same_number(value_a, value_b):
                        differences.append({"label": label, "serial": serial, "kind": kind, "node": node,
                                            names[0]: value_a, names[1]: value_b})
    return {"equal": not differences, "compared": compared, "differences": differences}


def _same_number(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) \
            or not isinstance(b, (int, float)):
        return False
    return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)


# --------------------------------------------------------------------------------------
# Jumbo verification (§9.6)
# --------------------------------------------------------------------------------------


def host_jumbo(iface: str = safety.CAMERA_NIC, sys_root: str = "/sys", proc_root: str = "/proc") -> dict:
    """Host side of §9.6, from ``/sys`` and ``/proc`` (read-only)."""
    def read_int(path):
        try:
            with open(path, "r", encoding="ascii") as handle:
                return int(handle.read().strip())
        except (OSError, ValueError):
            return None

    base = os.path.join(sys_root, "class", "net", iface)
    host = {"iface": iface, "mtu": read_int(os.path.join(base, "mtu")),
            "speed": read_int(os.path.join(base, "speed")),
            "rmem_max": read_int(os.path.join(proc_root, "sys", "net", "core", "rmem_max"))}
    failures, warnings = [], []
    if host["mtu"] != HOST_MTU:
        failures.append(f"{iface} MTU is {host['mtu']}, expected {HOST_MTU}")
    if host["speed"] != HOST_SPEED:
        failures.append(f"{iface} speed is {host['speed']}, expected {HOST_SPEED}")
    if host["rmem_max"] is None or host["rmem_max"] < RMEM_MAX_WARN:
        warnings.append(f"net.core.rmem_max is {host['rmem_max']} (recorded; never changed by the harness)")
    return dict(host, ok=not failures, failures=failures, warnings=warnings)


def expected_packets_per_frame(width: int, height: int, pixel_format: str, packet_size: int = PACKET_SIZE) -> int:
    payload = int(width) * int(height) * BYTES_PER_PIXEL.get(pixel_format, 1)
    return math.ceil(payload / (packet_size - GVSP_OVERHEAD))


def camera_jumbo(serial: str, before: Optional[Mapping], after: Optional[Mapping]) -> dict:
    """Camera side of §9.6 for one camera, from its ``after_configure`` and ``after_run`` dumps."""
    failures, warnings = [], []
    camera = (before or {}).get("camera") or {}
    out: dict = {"serial": serial, "GevSCPSPacketSize": camera.get("GevSCPSPacketSize"),
                 "GevSCPD": camera.get("GevSCPD")}
    if camera.get("GevSCPSPacketSize") != PACKET_SIZE:
        failures.append(f"GevSCPSPacketSize reads {camera.get('GevSCPSPacketSize')!r}, expected {PACKET_SIZE}")
    if camera.get("GevSCPD") != PACKET_DELAY:
        failures.append(f"GevSCPD reads {camera.get('GevSCPD')!r}, expected {PACKET_DELAY}")
    # Packets per frame: read wherever it is readable (it may only be valid once frames have arrived).
    per_frame = None
    for dump in (after, before):
        value = ((dump or {}).get("tl_stream") or {}).get("StreamPacketsPerFrameCount")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            per_frame = int(value)
            break
    out["StreamPacketsPerFrameCount"] = per_frame
    width, height = camera.get("Width"), camera.get("Height")
    if per_frame is None:
        warnings.append("StreamPacketsPerFrameCount is not readable: packet size is proven by the read-back only")
    elif isinstance(width, int) and isinstance(height, int):
        expected = expected_packets_per_frame(width, height, str(camera.get("PixelFormat")))
        out["expected_packets_per_frame"] = expected
        # Leader and trailer may or may not be counted; anything near a 1500-byte MTU is ~6x larger.
        if not expected <= per_frame <= expected + 2:
            failures.append(f"StreamPacketsPerFrameCount is {per_frame}; {expected}..{expected + 2} expected "
                            f"for {width}x{height} {camera.get('PixelFormat')} in {PACKET_SIZE}-byte packets")
    deltas: dict = {}
    stream_before = (before or {}).get("tl_stream") or {}
    stream_after = (after or {}).get("tl_stream") or {}
    for node in TL_STREAM_VOLATILE:
        first, last = stream_before.get(node), stream_after.get(node)
        if isinstance(first, int) and isinstance(last, int):
            deltas[node] = last - first
        else:
            deltas[node] = None
    out["deltas"] = deltas
    if deltas.get("StreamMissedPacketCount") is None:
        warnings.append("StreamMissedPacketCount is not readable in both dumps: no missed-packet delta")
    elif deltas["StreamMissedPacketCount"] != 0:
        failures.append(f"StreamMissedPacketCount grew by {deltas['StreamMissedPacketCount']} during the run")
    return dict(out, ok=not failures, failures=failures, warnings=warnings)


def verify_jumbo(dumps: Mapping, host: Optional[Mapping] = None) -> dict:
    """§9.6 for every camera in a stack's dumps, plus the host result if given."""
    before, after = dumps.get("after_configure") or {}, dumps.get("after_run") or {}
    cameras = {serial: camera_jumbo(serial, before.get(serial), after.get(serial))
               for serial in sorted(set(before) | set(after))}
    failures = [f"{serial}: {text}" for serial, c in cameras.items() for text in c["failures"]]
    warnings = [f"{serial}: {text}" for serial, c in cameras.items() for text in c["warnings"]]
    if not cameras:
        failures.append("no settings dump to verify")
    if host is not None:
        failures.extend(host.get("failures", []))
        warnings.extend(host.get("warnings", []))
    return {"ok": not failures, "host": host, "cameras": cameras, "failures": failures, "warnings": warnings}


# --------------------------------------------------------------------------------------
# Restore order (§9.3 "Leave as found"), verified from the report's read-backs
# --------------------------------------------------------------------------------------


def _expected_restore_order(write_log: Sequence[Mapping], selector_found: Mapping) -> list:
    """Replay ``restore.CameraSnapshot.before_write`` over a camera's write log.

    Returns the ``(node, selector value)`` entries in first-write order.
    """
    selector_now = dict(selector_found)
    seen, entries = set(), []
    for entry in write_log:
        if entry.get("op") not in ("write", "write_int") or entry.get("map", "camera") != "camera":
            continue
        node, value = entry["node"], entry.get("value")
        if node in restore.EXCLUDED:
            continue
        if node in restore.SELECTORS:
            selector_now[node] = value if entry.get("op") == "write" else None
            continue
        selector = restore.SELECTOR_OF.get(node)
        key = (node, selector_now.get(selector) if selector else None)
        if key not in seen:
            seen.add(key)
            entries.append(key)
    return entries


def check_restore(restore_report: Mapping, write_log: Optional[Sequence[Mapping]] = None,
                  released: Optional[bool] = True, simulation: bool = False) -> dict:
    """Check one camera's restore (``RestoreReport.as_json``) against the §9.3 order.

    ``write_log`` is the camera's write log of the run (all phases before the
    restore); with it, the reverse-write order is checked entry by entry.
    """
    steps = list(restore_report.get("steps") or [])
    reported = list(restore_report.get("failures") or [])
    status = restore_report.get("access_status")
    # D33 (2026-12-09): on this network Spinnaker 4.2 reads OpenReadOnly for a camera nobody holds
    # (H0: CCP = 0 on all 25 cameras), so a released camera reads ReadWrite or OpenReadOnly.  An arm
    # that still reports "DeviceAccessStatus reads 'OpenReadOnly' after release" as a restore failure
    # reports that artefact, not a failed release: it becomes a note here, never a silent drop.
    d33 = [f for f in reported if isinstance(f, Mapping) and f.get("node") == "DeviceAccessStatus"
           and status in safety.ACCESS_OK and status != restore.ACCESS_READ_WRITE]
    notes = [f"the arm reported DeviceAccessStatus {status!r} after release as a failure; accepted under D33 "
             "(an unheld camera reads OpenReadOnly on this network)"] if d33 else []
    failures = [f"restore failure: {f}" for f in reported if f not in d33]
    if not restore_report.get("ok", False) and not (d33 and not failures):
        failures.append("the restore report is not ok")
    rank = {"end_acquisition": 0, "trigger_off": 1, "restore": 2, "restore_retry": 2, "select": 2,
            "restore_selector": 4, "release": 5}
    stage, selected, order = 0, {}, []
    trigger_restored = any(s["action"] == "restore" and s["node"] == "TriggerMode" for s in steps)
    saw_trigger_off = False
    # A first-pass write that failed and succeeded on the retry is the documented order-dependent case.
    retried = {("restore", s.get("node")) for s in steps if s.get("action") == "restore_retry" and s.get("ok")}
    for index, step in enumerate(steps):
        action, node = step.get("action"), step.get("node")
        if action not in rank:
            failures.append(f"step {index}: unknown action {action!r}")
            continue
        if node in restore.EXCLUDED:
            failures.append(f"step {index}: {node} is excluded from the restore set but was written")
        if not step.get("ok", False) and (action, node) not in retried:
            failures.append(f"step {index}: {action} {node} failed: {step.get('error')}")
        this = rank[action]
        if action in ("restore", "restore_retry") and node == "TriggerMode":
            this = 3  # the found TriggerMode comes after every other node
        elif action == "select":
            this = stage if stage in (2, 3) else 2  # a selector is moved for the nodes of either stage
        if this < stage:
            failures.append(f"step {index}: {action} {node} comes after a later stage of the §9.3 order")
        stage = max(stage, this)
        if action == "trigger_off":
            saw_trigger_off = True
            if step.get("value") != "Off":
                failures.append(f"step {index}: trigger_off wrote {step.get('value')!r}")
        elif action == "select":
            selected[node] = step.get("value")
        elif action in ("restore", "restore_retry", "restore_selector"):
            if not step.get("ok", False):
                pass  # reported above, or superseded by a successful retry
            elif "read_back" not in step:
                failures.append(f"step {index}: {action} {node} has no read-back")
            elif not restore.same_value(step.get("value"), step["read_back"]):
                failures.append(f"step {index}: {node} read back {step['read_back']!r}, "
                                f"restored {step.get('value')!r}")
            if (action == "restore" and (action, node) not in retried) or (
                    action == "restore_retry" and step.get("ok")):
                if not saw_trigger_off and trigger_restored:
                    failures.append(f"step {index}: {node} restored before TriggerMode = Off")
                selector = restore.SELECTOR_OF.get(node)
                order.append((node, selected.get(selector) if selector else None))
    if trigger_restored and not saw_trigger_off:
        failures.append("TriggerMode was restored without first being set Off")

    order_checked = False
    if write_log is not None:
        found = {s["node"]: s.get("value") for s in steps if s.get("action") == "restore_selector"}
        # A node known to be write-only on the real cameras (restore.WRITE_ONLY_KNOWN: its found value
        # cannot be read, so the arm records it in "write_only" and does not restore it) is expected in
        # the order only when the arm did restore it, as on the fakes, where it is readable.
        restored = {e[0] for e in order}
        not_restorable = {n for n in restore.WRITE_ONLY_KNOWN if n not in restored}
        entries = [e for e in _expected_restore_order(write_log, found) if e[0] not in not_restorable]
        expected = ([e for e in reversed(entries) if e[0] != "TriggerMode"]
                    + [e for e in reversed(entries) if e[0] == "TriggerMode"])
        # A selector whose value never had to change before a restore is not re-selected: compare node
        # by node, and the selector value wherever the report selected one.
        got = [e for e in order]
        order_checked = True
        if retried:
            # An order-dependent retry moves that node to the end by design: compare the set only.
            if sorted(e[0] for e in got) != sorted(e[0] for e in expected):
                failures.append(f"restored nodes {sorted(e[0] for e in got)} are not the written nodes "
                                f"{sorted(e[0] for e in expected)}")
        elif [e[0] for e in got] != [e[0] for e in expected]:
            failures.append(f"restore order is not the reverse write order: got {[e[0] for e in got]}, "
                            f"expected {[e[0] for e in expected]}")
        else:
            for (node, got_sel), (_node, want_sel) in zip(got, expected):
                if got_sel is not None and want_sel is not None and got_sel != want_sel:
                    failures.append(f"{node} was restored under selector value {got_sel!r}, written under "
                                    f"{want_sel!r}")
    if released is not True:
        failures.append("the cameras were not released after the restore")
    if status not in (None, *sorted(safety.ACCESS_OK)):
        failures.append(f"DeviceAccessStatus reads {status!r} after release, not one of "
                        f"{sorted(safety.ACCESS_OK)}")
    return {"ok": not failures, "steps": len(steps), "restored_nodes": [e[0] for e in order],
            "order_checked_against_write_log": order_checked, "access_status": status,
            "access_status_note": None if status is not None else
            ("not read in this report" if not simulation else "simulation"), "notes": notes,
            "failures": failures}


def check_restore_report(report: Mapping, audit_log: Optional[Sequence[Mapping]] = None) -> dict:
    """:func:`check_restore` for every camera of an arm's ``REPORT.json``."""
    per_camera = {}
    restores = report.get("restore") or {}
    if not restores:
        return {"ok": False, "cameras": {}, "failures": ["the report has no restore section"]}
    for serial, camera_report in restores.items():
        log = None
        if audit_log is not None:
            log = [e for e in audit_log
                   if (e.get("scope") == f"cam:{serial}" or str(e.get("serial")) == serial)
                   and e.get("decision", "allow") == "allow" and e.get("phase") not in ("restore", "close")]
            log = [_guard_style(e) for e in log]
        per_camera[serial] = check_restore(camera_report, log, report.get("released"),
                                           simulation=report.get("mode") == "simulation")
    failures = [f"{serial}: {text}" for serial, c in per_camera.items() for text in c["failures"]]
    return {"ok": not failures, "cameras": per_camera, "failures": failures}


def _guard_style(entry: Mapping) -> dict:
    """A log entry in the guard's field names (accepts the Rust ``LoggedEvent`` names)."""
    if "node" in entry and "map" in entry:
        return dict(entry)
    op = {"execute": "exec"}.get(entry.get("op"), entry.get("op"))
    value = entry.get("value")
    if op == "write" and isinstance(value, str):
        kind, parsed = write_log_diff.canon(value)
        value = parsed if kind == "b" else (int(parsed) if kind == "n" and float(parsed).is_integer() else
                                            parsed)
    return {"op": op, "map": entry.get("kind"), "node": entry.get("target"), "value": value}


# --------------------------------------------------------------------------------------
# The Python arm: run_python_engine plus the dumps
# --------------------------------------------------------------------------------------


class H1PythonArm(run_python_engine.EngineRun):
    """The guarded Python reference run, with a settings dump at both between-run sample points."""

    def __init__(self, request, environ=None):
        super().__init__(request, environ)
        self.dumps: dict = {}

    def _ptp_sample(self, cameras, label):
        key = "after_configure" if label.startswith("before") else "after_run"
        previous, self.guard.phase = self.guard.phase, "dump"
        try:
            self.dumps[key] = {serial: dump_camera(self.guard, camera.cam) for serial, camera in cameras.items()}
        finally:
            self.guard.phase = previous
        super()._ptp_sample(cameras, label)

    def _collect(self):
        super()._collect()
        self.report["settings_dump"] = settings_document(self.dumps, "python")
        self.report["frame_id"] = _frame_id_summary(os.path.join(self.run_dir, "python"))


def _frame_id_summary(recording_dir: str) -> dict:
    """The largest frame id per sidecar (H1 records the observed ``GetFrameID`` width, QA §4.4)."""
    out: dict = {}
    try:
        names = sorted(n for n in os.listdir(recording_dir) if n.endswith(".json"))
    except OSError:
        return out
    for name in names:
        try:
            with open(os.path.join(recording_dir, name), "r", encoding="utf-8") as handle:
                rows = json.load(handle).get("frame_id") or []
            flat = [v for row in rows for v in (row if isinstance(row, list) else [row]) if isinstance(v, int)]
            if flat:
                out[name] = {"max": max(flat), "exceeds_16_bit": max(flat) > 0xFFFF}
        except (OSError, ValueError, AttributeError):
            continue
    return out


def python_arm_main(argv: Sequence[str]) -> int:
    args = run_python_engine.build_parser().parse_args(list(argv))
    request = run_python_engine.RunRequest(
        oracle_dir=os.path.abspath(args.oracle), config_file=args.config, run_id=args.run_id, root=args.root,
        allocation_path=args.allocation, frames=args.frames, iface=args.iface,
        first_frame_latency=not args.no_first_frame_latency, sim_rig=args.sim_rig, sim_host=args.sim_host,
        configs_dir=args.configs_dir, poll_interval_s=args.poll_interval)
    try:
        arm = H1PythonArm(request)
        install_stop_signals(arm)
        return arm.run()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return run_python_engine.EXIT_ERROR


def install_stop_signals(run) -> None:
    """Make SIGINT and SIGTERM stop a guarded run the way the watchdog does.

    An arm that holds cameras must never die without restoring them.  The
    signal latches an abort on the run's watchdog (``stop_acquisition``, then
    the ``finally`` path restores every node and releases the cameras, and
    ``ABORTED.json`` is written).  Before the watchdog exists no camera is
    held and the run simply ends.
    """
    def handler(signum, _frame):
        reason = f"stopped by signal {signal.Signals(signum).name}"
        dog = getattr(run, "dog", None)
        if dog is None:
            raise SystemExit(run_python_engine.EXIT_REFUSED)
        # Off the main thread: the handler may have interrupted code that holds the watchdog's lock.
        threading.Thread(target=dog.abort, args=(reason,), name="stop-signal", daemon=True).start()

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, handler)


def stop_arm(process: subprocess.Popen, label: str, reason: str, grace_s: float = ARM_STOP_GRACE_S) -> int:
    """Stop a running arm without ever killing it: SIGINT, wait, SIGTERM, wait.

    Both arms handle these signals by stopping the acquisition, restoring the
    nodes and releasing the cameras.  SIGKILL would leave cameras configured
    and held, so it is never sent: an arm that survives both signals is left
    running and reported with its pid.  Returns a non-zero status.
    """
    print(f"[h1] {label}: {reason}; asking the arm to stop, restore and release (never killed)", file=sys.stderr,
          flush=True)
    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            process.send_signal(signum)
        except OSError:
            pass
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline:
            try:
                process.wait(timeout=min(1.0, max(0.01, deadline - time.monotonic())))
                break
            except subprocess.TimeoutExpired:
                continue
            except KeyboardInterrupt:
                continue  # a second Ctrl-C does not shorten the restore
        if process.poll() is not None:
            print(f"[h1] {label}: the arm exited with status {process.returncode} after {reason}", file=sys.stderr,
                  flush=True)
            return process.returncode or -1
    print(f"[h1] {label}: the arm (pid {process.pid}) is STILL RUNNING and may hold cameras; it was not killed. "
          "Check it by hand before any other hardware run.", file=sys.stderr, flush=True)
    return -1


# --------------------------------------------------------------------------------------
# The H1 driver
# --------------------------------------------------------------------------------------


def _load_json(path: str) -> Optional[dict]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def pick_serials(allocation: alloc.Allocation, base_config: Mapping, requested: Optional[Sequence[str]],
                 count: int) -> list:
    """The cameras of an H1 step: the requested ones, else allocated cameras of the base config.

    Cameras the allocation lists as ``line2_free`` with ``allow_gpio`` come
    first, so the production GPIO script runs wherever it is allowed.
    """
    in_base = config_scan.serials_in_config(dict(base_config))
    if requested:
        chosen = [str(s) for s in requested]
        allocation.require(chosen)
        missing = [s for s in chosen if s not in in_base]
        if missing:
            raise H1Error(f"cameras {missing} are not in the base config")
    else:
        candidates = sorted(allocation.serials & in_base)
        chosen = ([s for s in candidates if s in allocation.gpio_serials]
                  + [s for s in candidates if s not in allocation.gpio_serials])
    if len(chosen) < count:
        raise H1Error(f"{count} camera(s) needed, {len(chosen)} available: {chosen}")
    return chosen[:count]


def gpio_report(base_config: Mapping, test_config: Mapping) -> dict:
    """The base config's GPIO lines next to the generated test config's, and whether they differ."""
    base = dict(base_config.get("gpio-settings") or {})
    effective = dict(test_config.get("gpio-settings") or {})
    forced = {line: {"base": base.get(line, "Off"), "effective": effective.get(line, "Off")}
              for line in sorted(set(base) | set(effective)) if base.get(line, "Off") != effective.get(line, "Off")}
    return {"base": base, "effective": effective, "forced_off": forced,
            "production_gpio_script_runs": not forced}


def format_command(template: str, values: Mapping[str, str]) -> list:
    """The argv of a ``--rust-cmd`` template; an unknown placeholder is an :class:`H1Error`."""
    try:
        return [part.format(**values) for part in shlex.split(template)]
    except (KeyError, IndexError, ValueError) as exc:
        raise H1Error(f"--rust-cmd {template!r}: bad placeholder {exc} (known: "
                      f"{', '.join('{' + k + '}' for k in sorted(values))})") from exc


def arm_failure_reason(arm_report: Mapping) -> Any:
    """Why an arm did not end ``ok``: ``reason`` (Python arm) or ``error`` (``rs_engine``)."""
    return arm_report.get("reason") or arm_report.get("error") or arm_report.get("close_error")


class H1Driver:
    """Runs (or, with ``dry_run``, plans) the H1 procedure."""

    def __init__(self, args: argparse.Namespace, environ: Optional[Mapping[str, str]] = None):
        self.args = args
        self.environ = dict(os.environ if environ is None else environ)
        self.simulation = args.sim_rig is not None
        self.interrupted = False
        self.report: dict = {"schema": H1_SCHEMA, "version": 1, "run_id": args.run_id,
                             "mode": "simulation" if self.simulation else "hardware", "dry_run": bool(args.dry_run),
                             "rust_arm": args.rust_arm, "verdict": "ERROR", "steps": [], "problems": [],
                             "commands": []}

    # -- planning (no camera is touched) ------------------------------------------------

    def plan(self) -> list:
        """Validate everything that needs no camera and return the step list; problems go to the report."""
        args, problems = self.args, self.report["problems"]
        try:
            safety.refuse_environment(self.environ)
        except safety.SafetyError as exc:
            problems.append(str(exc))
        no_hw = self.environ.get("MCT_NO_HW", "1").strip()
        if self.simulation and no_hw != "1":
            problems.append("--sim-rig is a simulation and needs MCT_NO_HW=1")
        if not self.simulation and no_hw != "0" and not args.dry_run:
            problems.append("a hardware run needs MCT_NO_HW=0 in the environment (use --dry-run to plan only)")
        try:
            self.run_dir = safety.run_dir(args.root, args.run_id, args.configs_dir,
                                          require_under=None if self.simulation else safety.DATA_ROOT)
        except safety.SafetyError as exc:
            problems.append(str(exc))
            self.run_dir = os.path.join(args.root, args.run_id)
        allocation = None
        try:
            allocation = alloc.load_allocation(args.allocation, args.root)
            self.report["allocation"] = allocation.as_json()
        except alloc.AllocationError as exc:
            problems.append(f"allocation: {exc}")
        if allocation is not None:
            for check in (lambda: allocation.check_allowlist(self.environ), allocation.check_time,
                          lambda: config_scan.check_exclusivity(allocation, configs_dir=args.configs_dir)):
                try:
                    check()
                except (alloc.AllocationError, config_scan.ExclusivityError, config_scan.ConfigScanError) as exc:
                    problems.append(f"allocation: {exc}")
        if not args.oracle or not os.path.isfile(os.path.join(args.oracle, run_python_engine.RECORDER_REL)):
            problems.append(f"oracle tree {args.oracle!r} is missing: build it with "
                            "`bash rust_acquisition/oracle/make_oracle_tree.sh <dir>` and pass --oracle <dir>")
        if args.rust_arm == "cmd":
            if not args.rs_engine or not os.access(args.rs_engine, os.X_OK):
                problems.append(f"the Rust engine binary {args.rs_engine!r} is missing or not executable "
                                "(build rs_engine with the link-spinnaker feature, or use --rust-arm synth)")
            try:
                self.rust_command("x", "x")
            except H1Error as exc:
                problems.append(str(exc))
        elif args.rust_arm == "synth" and not self.simulation and not args.allow_synth_on_hardware:
            problems.append("--rust-arm synth on hardware runs only the Python arm; pass "
                            "--allow-synth-on-hardware to accept a Python-only H1 rehearsal")
        if not self.simulation:
            self.report["host_jumbo"] = host = host_jumbo(args.iface)
            problems.extend(f"host: {text}" for text in host["failures"])

        steps: list = []
        try:
            base = config_scan.load_config(args.base_config)
        except config_scan.ConfigScanError as exc:
            problems.append(f"base config: {exc}")
            return steps
        if allocation is None:
            return steps
        requested = [s for s in (args.serials or "").split(",") if s]
        try:
            counts = [int(c) for c in str(args.cameras).split(",") if c.strip()]
            if any(count < 1 for count in counts):
                raise ValueError(args.cameras)
        except ValueError:
            problems.append(f"--cameras {args.cameras!r} is not a comma-separated list of positive camera counts")
            return steps
        for count in counts:
            try:
                serials = pick_serials(allocation, base, requested, count)
                config = config_scan.make_test_config(base, allocation, serials)
                config_scan.check_test_config(config, allocation)
            except (H1Error, alloc.AllocationError, config_scan.ConfigScanError) as exc:
                problems.append(f"{count} camera(s): {exc}")
                continue
            orders = ["py-first", "rust-first"] if (args.orders == "both" and count == 1) else ["py-first"]
            if args.orders == "rust-first":
                orders = ["rust-first"]
            if args.rust_arm == "synth":
                orders = ["py-first"]  # there is one real arm: the order cannot matter
            for order in orders:
                steps.append({"cameras": count, "serials": serials, "order": order,
                              "config_name": f"h1_{args.run_id}_{count}cam.yaml",
                              "gpio": gpio_report(base, config)})
        for step in steps:
            if not step["gpio"]["production_gpio_script_runs"]:
                self.report.setdefault("warnings", []).append(
                    f"{step['cameras']} camera(s) {step['serials']}: GPIO differs from the base config "
                    f"({step['gpio']['forced_off']}): the allocation does not grant it (allow_gpio and, for "
                    "line2 3V3_Enable, line2_free), so H1 does not cover the production GPIO script")
        self.allocation = allocation
        return steps

    # -- commands -----------------------------------------------------------------------

    def _allocation_path(self) -> str:
        return self.args.allocation or os.path.join(self.args.root, alloc.ALLOCATION_NAME)

    def python_command(self, run_id: str, config: str) -> list:
        args = self.args
        command = [sys.executable, "-m", "rust_acquisition.harness.settings_diff", "python-arm",
                   "--oracle", args.oracle, "--config", config, "--run-id", run_id, "--root", args.root,
                   "--allocation", self._allocation_path(), "--frames", str(args.frames), "--iface", args.iface]
        if self.simulation:
            command += ["--sim-rig", args.sim_rig, "--configs-dir", args.configs_dir]
            if args.sim_host:
                command += ["--sim-host", args.sim_host]
        return command

    def rust_command(self, run_id: str, config: str) -> list:
        args = self.args
        values = {"rs_engine": args.rs_engine, "config": config, "run_id": run_id, "root": args.root,
                  "run_dir": os.path.join(args.root, run_id), "allocation": self._allocation_path(),
                  "frames": str(args.frames), "iface": args.iface, "configs_dir": args.configs_dir,
                  "write_log": os.path.join(args.root, run_id, RUST_WRITE_LOG_NAME)}
        return format_command(args.rust_cmd, values)

    def _run(self, command: list, label: str) -> int:
        self.report["commands"].append({"arm": label, "argv": command})
        if self.args.dry_run:
            return 0
        environ = dict(self.environ, PYTHONPATH=_REPO_ROOT + os.pathsep + self.environ.get("PYTHONPATH", ""))
        log_path = os.path.join(self.run_dir, "arm_logs", label.replace(" ", "-") + ".log")
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        print(f"[h1] {label}: {' '.join(shlex.quote(c) for c in command)}\n[h1]   output: {log_path}",
              file=sys.stderr, flush=True)
        try:
            with open(log_path, "wb") as log:
                process = subprocess.Popen(command, env=environ, stdout=log, stderr=subprocess.STDOUT)
                try:
                    return process.wait(timeout=self.args.arm_timeout)
                except subprocess.TimeoutExpired:
                    reason = f"timed out after {self.args.arm_timeout} s"
                except KeyboardInterrupt:
                    reason = "interrupted"
                    self.interrupted = True
                return stop_arm(process, label, reason)
        except OSError as exc:
            print(f"[h1] {label}: {exc}", file=sys.stderr, flush=True)
            return -1

    # -- one step -----------------------------------------------------------------------

    def _synth_rust_arm(self, py_dir: str, rs_dir: str) -> None:
        """Simulation stand-in for the Rust arm: the Python arm's operations in the Rust formats."""
        os.makedirs(rs_dir, exist_ok=True)
        entries = write_log_diff.load_entries(os.path.join(py_dir, run_python_engine.WRITE_LOG_NAME))
        write_log_diff.write_jsonl(os.path.join(rs_dir, RUST_WRITE_LOG_NAME),
                                   write_log_diff.synthesize_rust_log(entries))
        py_report = _load_json(os.path.join(py_dir, run_python_engine.REPORT_NAME)) or {}
        document = dict(py_report.get("settings_dump") or settings_document({}, "rust"), stack="rust-synthetic")
        write_log_diff.write_json(os.path.join(rs_dir, run_python_engine.REPORT_NAME), {
            "schema": "mct-rust-engine-report", "version": 1, "status": py_report.get("status"),
            "mode": py_report.get("mode"), "synthetic": True, "released": py_report.get("released"),
            "restore": py_report.get("restore"), "settings_dump": document})

    def run_step(self, step: dict) -> dict:
        args = self.args
        tag = f"{args.run_id}-c{step['cameras']}-{'pf' if step['order'] == 'py-first' else 'rf'}"
        py_id, rs_id = f"{tag}-py", f"{tag}-rs"
        py_dir, rs_dir = os.path.join(args.root, py_id), os.path.join(args.root, rs_id)
        config_dir = os.path.join(args.root, "configs")
        config_path = os.path.join(config_dir, step["config_name"])
        result = dict(step, python_run=py_id, rust_run=rs_id, config=config_path, ok=False, failures=[])
        if not args.dry_run:
            config_path = config_scan.write_test_config(args.base_config, self.allocation, config_dir,
                                                        serials=step["serials"], name=step["config_name"],
                                                        configs_dir=args.configs_dir)
        arms = [("python", lambda: self._run(self.python_command(py_id, config_path), f"{tag} python"))]
        if args.rust_arm == "cmd":
            rust = ("rust", lambda: self._run(self.rust_command(rs_id, config_path), f"{tag} rust"))
            arms = arms + [rust] if step["order"] == "py-first" else [rust] + arms
        for name, call in arms:
            status = call()
            result[f"{name}_exit"] = status
            if status != 0:
                result["failures"].append(f"the {name} arm exited with status {status}; the step stops here")
                result["aborted"] = True
                return result
        if args.dry_run:
            result["ok"] = True
            return result
        if args.rust_arm == "synth":
            self._synth_rust_arm(py_dir, rs_dir)

        failures = result["failures"]
        py_report = _load_json(os.path.join(py_dir, run_python_engine.REPORT_NAME))
        rs_report = _load_json(os.path.join(rs_dir, run_python_engine.REPORT_NAME))
        for name, arm_report in (("python", py_report), ("rust", rs_report)):
            if arm_report is None:
                failures.append(f"the {name} arm left no REPORT.json")
            elif arm_report.get("status") != "ok":
                failures.append(f"the {name} arm's status is {arm_report.get('status')!r}: "
                                f"{arm_failure_reason(arm_report)}")
        if py_report is None or rs_report is None:
            return result
        py_log_path = os.path.join(py_dir, run_python_engine.WRITE_LOG_NAME)
        rs_log_path = os.path.join(rs_dir, RUST_WRITE_LOG_NAME)
        try:
            py_entries, rs_entries = write_log_diff.load_entries(py_log_path), write_log_diff.load_entries(
                rs_log_path)
            log_diff = write_log_diff.compare(py_entries, rs_entries, serials=step["serials"])
            log_diff["python_log"], log_diff["rust_log"] = py_log_path, rs_log_path
            py_dumps, rs_dumps = load_dumps(py_report), load_dumps(rs_report)
        except (write_log_diff.WriteLogError, H1Error) as exc:
            failures.append(str(exc))
            return result
        result["write_log"] = log_diff
        failures.extend(f"write log: {text}" for text in log_diff["failures"])
        result["settings_diff"] = dump_diff = diff_dumps(py_dumps, rs_dumps)
        failures.extend(f"settings: {d['label']} {d['serial']} {d['kind']}:{d['node']}: python {d['python']!r}, "
                        f"rust {d['rust']!r}" for d in dump_diff["differences"])
        host = self.report.get("host_jumbo")
        result["jumbo"] = {"python": verify_jumbo(py_dumps, host), "rust": verify_jumbo(rs_dumps, host)}
        for name, jumbo in result["jumbo"].items():
            failures.extend(f"jumbo ({name}): {text}" for text in jumbo["failures"])
        result["restore"] = {"python": check_restore_report(py_report, py_entries),
                             "rust": check_restore_report(rs_report, rs_entries)}
        for name, checked in result["restore"].items():
            failures.extend(f"restore ({name}): {text}" for text in checked["failures"])
        result["found_state"] = (py_report.get("safety") or {}).get("found_state")
        result["frame_id"] = py_report.get("frame_id")
        result["stream_buffers"] = {
            serial: {node: ((dump.get("tl_stream") or {}).get(node)) for node in
                     ("StreamBufferCountMode", "StreamBufferCountManual", "StreamBufferCountResult",
                      "StreamBufferHandlingMode")}
            for serial, dump in (py_dumps.get("after_configure") or {}).items()}
        result["ok"] = not failures
        return result

    # -- entry --------------------------------------------------------------------------

    def run(self) -> int:
        args, report = self.args, self.report
        steps = self.plan()
        report["planned_steps"] = steps
        if report["problems"] or not steps:
            if not steps and not report["problems"]:
                report["problems"].append("nothing to do: no camera count given")
            report["verdict"] = "REFUSED"
            if args.dry_run and getattr(self, "allocation", None) is not None:
                for step in steps:  # still show what would run
                    self.run_step(step)
            self._finish(write=False)
            return EXIT_REFUSED
        aborted = False
        for step in steps:
            result = self.run_step(step)
            report["steps"].append(result)
            if result.get("aborted") or self.interrupted:
                aborted = True
                break  # never continue onto more cameras after an abort
        ok = all(step["ok"] for step in report["steps"]) and not aborted
        if args.dry_run:
            report["verdict"] = "DRY-RUN OK"
        elif aborted:
            report["verdict"] = "ABORTED"
        elif not ok:
            report["verdict"] = "FAIL"
        else:
            report["verdict"] = "PASS" if args.rust_arm == "cmd" else "SIMULATED"
        self._finish(write=not args.dry_run)
        return EXIT_ABORTED if aborted else (EXIT_OK if ok else EXIT_FAILED)

    def _finish(self, write: bool) -> None:
        report = self.report
        if write:
            os.makedirs(self.run_dir, exist_ok=True)
            write_log_diff.write_json(os.path.join(self.run_dir, H1_REPORT_NAME), report)
        print(format_h1(report))


def format_h1(report: Mapping) -> str:
    lines = [f"H1 {report['run_id']} ({report['mode']}, rust arm: {report['rust_arm']}): {report['verdict']}"]
    lines.extend(f"  REFUSED: {problem}" for problem in report["problems"])
    lines.extend(f"  warning: {warning}" for warning in report.get("warnings", []))
    if report.get("dry_run") or report["verdict"] == "REFUSED":
        for step in report.get("planned_steps", []):
            lines.append(f"  plan: {step['cameras']} camera(s) {step['serials']} {step['order']}; "
                         f"gpio {step['gpio']['effective']}")
        for command in report["commands"]:
            lines.append(f"  would run [{command['arm']}]: " + " ".join(shlex.quote(c) for c in command["argv"]))
    for step in report["steps"]:
        if report.get("dry_run"):
            continue
        lines.append(f"  {step['cameras']} camera(s) {step['serials']} {step['order']}: "
                     f"{'ok' if step['ok'] else 'FAIL'}")
        if "write_log" in step:
            lines.append(f"    write logs {'equal' if step['write_log']['equal'] else 'DIFFERENT'}; settings diff "
                         f"{'empty' if step['settings_diff']['equal'] else 'NOT EMPTY'} "
                         f"({step['settings_diff']['compared']} values); jumbo "
                         f"{'ok' if all(j['ok'] for j in step['jumbo'].values()) else 'FAIL'}; restore "
                         f"{'ok' if all(r['ok'] for r in step['restore'].values()) else 'FAIL'}")
        lines.extend(f"    FAIL: {failure}" for failure in step["failures"])
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="settings_diff", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    h1 = sub.add_parser("h1", help="the whole H1 procedure (1 camera, then 2)")
    h1.add_argument("--run-id", required=True, help="prefix of the run directories under --root")
    h1.add_argument("--root", default=alloc.DEFAULT_ROOT, help=f"run root (default {alloc.DEFAULT_ROOT})")
    h1.add_argument("--allocation", default=None, help="ALLOCATION.yaml (default <root>/ALLOCATION.yaml)")
    h1.add_argument("--base-config", default=DEFAULT_BASE_CONFIG,
                    help=f"production config the test YAML is generated from (default {DEFAULT_BASE_CONFIG})")
    h1.add_argument("--oracle", default=None, help="oracle tree O built by oracle/make_oracle_tree.sh")
    h1.add_argument("--serials", default=None, help="comma-separated cameras, in order (default: from the "
                                                    "allocation, line2_free cameras first)")
    h1.add_argument("--cameras", default="1,2", help="camera counts to run, in order (default 1,2)")
    h1.add_argument("--orders", choices=("both", "py-first", "rust-first"), default="both",
                    help="which stack runs first; 'both' alternates on the 1-camera step (default)")
    h1.add_argument("--frames", type=int, default=1000, help="frames per arm (default 1000: the jumbo check's span)")
    h1.add_argument("--iface", default=safety.CAMERA_NIC, help="camera NIC (default enp6s0)")
    h1.add_argument("--rust-arm", choices=("cmd", "synth"), default="cmd",
                    help="cmd: run --rust-cmd (default); synth: derive the Rust arm from the Python arm")
    h1.add_argument("--rs-engine", default=os.environ.get("MCT_RS_ENGINE", ""),
                    help="the rs_engine binary (default $MCT_RS_ENGINE)")
    h1.add_argument("--rust-cmd", default=DEFAULT_RUST_CMD, help="command template of the Rust arm")
    h1.add_argument("--allow-synth-on-hardware", action="store_true",
                    help="accept --rust-arm synth on hardware (a Python-only rehearsal; the verdict is SIMULATED)")
    h1.add_argument("--arm-timeout", type=float, default=900.0,
        help="seconds an arm may run before it is asked to stop: SIGINT, then SIGTERM; it is never "
             "killed, so it restores and releases its cameras itself (default 900)")
    h1.add_argument("--dry-run", action="store_true", help="plan and validate only; touch no camera")
    h1.add_argument("--sim-rig", default=None, help="simulation: fake_pyspin rig (JSON); needs MCT_NO_HW=1")
    h1.add_argument("--sim-host", default=None, help="simulation: host fixtures (JSON)")
    h1.add_argument("--configs-dir", default=config_scan.PRODUCTION_CONFIGS,
                    help="simulation: stand-in for the production config directory")

    sub.add_parser("python-arm", add_help=False, help="one guarded Python reference run with settings dumps "
                                                      "(arguments of run_python_engine)")
    dd = sub.add_parser("dump-diff", help="diff two settings dumps (dump files or REPORT.json)")
    dd.add_argument("python")
    dd.add_argument("rust")
    jumbo = sub.add_parser("jumbo", help="§9.6 on settings dumps, plus the host NIC")
    jumbo.add_argument("dumps", nargs="+")
    jumbo.add_argument("--iface", default=safety.CAMERA_NIC)
    jumbo.add_argument("--no-host", action="store_true", help="skip the host NIC check")
    rc = sub.add_parser("restore-check", help="check an arm's restore against the §9.3 order")
    rc.add_argument("report", help="the arm's REPORT.json")
    rc.add_argument("--write-log", default=None, help="the arm's write log (enables the reverse-order check)")
    return parser


def main(argv: Optional[list] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "python-arm":
        return python_arm_main(argv[1:])
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "h1":
            return H1Driver(args).run()
        if args.cmd == "dump-diff":
            result = diff_dumps(load_dumps(args.python), load_dumps(args.rust))
        elif args.cmd == "jumbo":
            host = None if args.no_host else host_jumbo(args.iface)
            results = [verify_jumbo(load_dumps(path), host) for path in args.dumps]
            result = {"equal": all(r["ok"] for r in results), "results": results}
        else:
            report = _load_json(args.report)
            if report is None:
                raise H1Error(f"{args.report}: unreadable")
            log = write_log_diff.load_entries(args.write_log) if args.write_log else None
            checked = check_restore_report(report, log)
            result = dict(checked, equal=checked["ok"])
    except (H1Error, write_log_diff.WriteLogError) as exc:
        print(f"settings_diff: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    print(json.dumps(result, indent=2, default=repr))
    return EXIT_OK if result["equal"] else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
