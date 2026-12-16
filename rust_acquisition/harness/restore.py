"""Leave cameras as found: the restore set and order (plan §9.3 "Leave as found"; WP53).

Restore set
-----------
Every camera-nodemap node a run writes, **except** ``GevSCPSPacketSize`` and
``GevIEEE1588``: the post-Init found-state check (§9.2) guarantees those are
9000 and True, or records and accepts what it found, so restoring them could
only collide with the denylist.  Their pre-test values go into REPORT /
``ABORTED.json`` instead.  Commands are not restorable and are not recorded.

The set is collected, not declared: :class:`Snapshotter` is a write listener of
:mod:`pyspin_guard` and reads each node's found value **before the first write
reaches it**.  If the found value cannot be read, the guard refuses the write.

Selector-qualified nodes are snapshotted per selector value: ``LineMode`` and
``V3_3Enable`` under ``LineSelector``, ``ChunkEnable`` under ``ChunkSelector``,
``SerialPort*`` under ``SerialPortSelector``, and (a superset of the plan's
list, because the init script writes ``TriggerMode`` under two selector values)
``TriggerMode`` / ``TriggerSource`` / ``TriggerActivation`` / ``TriggerOverlap``
under ``TriggerSelector``.

Order at teardown (:func:`restore_camera`)
------------------------------------------
1. ``EndAcquisition`` if the camera is streaming.
2. ``TriggerMode = Off`` first.
3. The remaining nodes in **reverse write order** (so ``Width`` / ``Height`` /
   ``Binning*`` and the trigger nodes are written while not streaming and with
   triggers off); a selector-qualified node is written under its selector value.
   Writes that fail are retried once after the pass (a found value can depend
   on a node restored later).
4. The found ``TriggerMode`` (per selector value) last.
5. Each touched selector's own found value.
6. Every restored value is read back and compared.
7. ``DeInit`` / release, then ``DeviceAccessStatus`` must read ``ReadWrite``.

A restore write that fails is recorded in the report and does not stop the
remaining restores.

Tests: ``pytest rust_acquisition/harness/restore.py``.
"""

from __future__ import annotations

import math
import os
import sys
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

#: Never restored: guaranteed (or recorded and accepted) by the post-Init found-state check.
EXCLUDED = frozenset({"GevSCPSPacketSize", "GevIEEE1588"})
#: write-only on BFS-PGE-31S4C (hardware 2026-12-09): written by configure, cannot be read, so not restored
WRITE_ONLY_KNOWN = frozenset({"ActionDeviceKey"})
SELECTOR_OF = {
    "LineMode": "LineSelector", "V3_3Enable": "LineSelector",
    "ChunkEnable": "ChunkSelector",
    "SerialPortSource": "SerialPortSelector", "SerialPortBaudRate": "SerialPortSelector",
    "SerialPortDataBits": "SerialPortSelector", "SerialPortStopBits": "SerialPortSelector",
    "SerialPortParity": "SerialPortSelector",
    "TriggerMode": "TriggerSelector", "TriggerSource": "TriggerSelector",
    "TriggerActivation": "TriggerSelector", "TriggerOverlap": "TriggerSelector",
}
SELECTORS = frozenset(SELECTOR_OF.values())
ACCESS_READ_WRITE = "ReadWrite"


class SnapshotError(Exception):
    """A node's found value could not be read before the first write."""


@dataclass
class Entry:
    """The found value of one node (under one selector value), in first-write order."""

    node: str
    found: Any
    selector: Optional[str] = None
    selector_value: Any = None

    def as_json(self) -> dict:
        return dict(vars(self))


@dataclass
class CameraSnapshot:
    """What one camera looked like before this run wrote to it."""

    serial: str
    entries: list = field(default_factory=list)
    #: selector -> found value, in order of first touch
    selector_found: dict = field(default_factory=dict)
    _selector_now: dict = field(default_factory=dict)
    _seen: set = field(default_factory=set)
    #: nodes written but not readable (write-only): not restorable, listed in the report
    write_only: list = field(default_factory=list)

    def before_write(self, node: str, value: Any, read_this: Callable[[], Any],
                     read_node: Callable[[str], Any], symbolic: bool = True) -> None:
        """Record the found value of ``node`` if this is its first write.

        ``read_this()`` reads the node about to be written; ``read_node(name)``
        reads another node of the same camera (a selector).  ``symbolic`` is
        False for ``SetIntValue``, whose integer does not name the selector entry.
        """
        if node in EXCLUDED:
            return
        if node in SELECTORS:
            if node not in self.selector_found:
                self.selector_found[node] = _need(read_this(), node)
            self._selector_now[node] = value if symbolic else None
            return
        selector = SELECTOR_OF.get(node)
        selector_value = None
        if selector is not None:
            selector_value = self._selector_now.get(selector)
            if selector_value is None:
                selector_value = _need(read_node(selector), selector)
                self._selector_now[selector] = selector_value
                self.selector_found.setdefault(selector, selector_value)
        key = (node, selector_value)
        if key in self._seen:
            return
        try:
            found = read_this()
        except Exception as exc:  # noqa: BLE001
            # Write-only nodes (on BFS-PGE-31S4C: ActionDeviceKey/ActionGroupKey/ActionGroupMask, found on
            # hardware 2026-12-09) cannot be read, so there is nothing to restore. Record them and allow the write.
            if "not readable" not in str(exc):
                raise
            self._seen.add(key)
            self.write_only.append(node)
            return
        found = _need(found, node)
        self._seen.add(key)
        self.entries.append(Entry(node, found, selector, selector_value))

    def as_json(self) -> dict:
        return {"serial": self.serial, "entries": [e.as_json() for e in self.entries],
                "selector_found": dict(self.selector_found), "write_only": list(self.write_only)}


def _need(value: Any, node: str) -> Any:
    if value is None:
        raise SnapshotError(f"the found value of {node} cannot be read, so it could not be restored")
    return value


def _read_pointer(pointer: Any) -> Any:
    return pointer.GetValue() if hasattr(pointer, "GetValue") else pointer.ToString()


class Snapshotter:
    """Collects a :class:`CameraSnapshot` per camera from the guard's write stream."""

    def __init__(self, guard):
        self.guard = guard
        self.snapshots: dict = {}
        self.paused = False
        self._lock = threading.Lock()
        guard.add_write_listener(self._on_write)

    def snapshot(self, serial: str) -> CameraSnapshot:
        with self._lock:
            return self.snapshots.setdefault(str(serial), CameraSnapshot(str(serial)))

    def _on_write(self, tag, op: str, value: Any, pointer: Any) -> None:
        if self.paused or tag.kind != "camera" or tag.serial is None or op == "exec":
            return
        guard = self.guard

        def read_node(name: str) -> Any:
            handle = guard.handle(tag.serial)
            if handle is None:
                raise SnapshotError(f"camera {tag.serial} is not initialised; cannot read {name}")
            return guard.read_node(handle.GetNodeMap(), name)

        self.snapshot(tag.serial).before_write(tag.node, value, lambda: _read_pointer(pointer), read_node,
                                               symbolic=op == "write")


@dataclass
class RestoreReport:
    """What the restore did for one camera."""

    serial: str
    steps: list = field(default_factory=list)
    failures: list = field(default_factory=list)
    access_status: Any = None

    @property
    def ok(self) -> bool:
        return not self.failures

    def as_json(self) -> dict:
        return {"serial": self.serial, "ok": self.ok, "steps": self.steps, "failures": self.failures,
                "access_status": self.access_status}


class CameraPort:
    """What :func:`restore_camera` needs from a camera (see :class:`SimplePyspinPort`)."""

    def is_streaming(self) -> bool:
        raise NotImplementedError

    def end_acquisition(self) -> None:
        raise NotImplementedError

    def read(self, node: str) -> Any:
        raise NotImplementedError

    def write(self, node: str, value: Any) -> None:
        raise NotImplementedError

    def release(self) -> None:
        """``DeInit`` and release the handle."""
        raise NotImplementedError

    def access_status(self) -> Any:
        """TL ``DeviceAccessStatus`` after the release (``None`` if it cannot be read)."""
        raise NotImplementedError


class SimplePyspinPort(CameraPort):
    """A ``simple_pyspin.Camera`` as a :class:`CameraPort` (writes go through the guard)."""

    def __init__(self, camera, access_status: Optional[Callable[[], Any]] = None):
        self.camera = camera
        self._access_status = access_status

    def is_streaming(self) -> bool:
        return bool(self.camera.running)

    def end_acquisition(self) -> None:
        self.camera.stop()

    def read(self, node: str) -> Any:
        return getattr(self.camera, node)

    def write(self, node: str, value: Any) -> None:
        setattr(self.camera, node, value)

    def release(self) -> None:
        self.camera.cam.DeInit()

    def access_status(self) -> Any:
        return self._access_status() if self._access_status else None


def same_value(found: Any, now: Any) -> bool:
    """Read-back comparison: exact, with a relative tolerance for floats."""
    if isinstance(found, bool) or isinstance(now, bool):
        return isinstance(found, bool) and isinstance(now, bool) and found == now
    if isinstance(found, float) or isinstance(now, float):
        try:
            return math.isclose(float(found), float(now), rel_tol=1e-6, abs_tol=1e-9)
        except (TypeError, ValueError):
            return False
    return found == now


def restore_camera(port: CameraPort, snapshot: CameraSnapshot, release: bool = True) -> RestoreReport:
    """Restore one camera in the plan's order; never raises for a failed restore write."""
    report = RestoreReport(snapshot.serial)
    selector_now: dict = {}

    def attempt(action: str, node: Optional[str], value: Any, call: Callable[[], Any], verify: bool = False) -> bool:
        step = {"action": action, "node": node, "value": value, "ok": True}
        try:
            call()
            if verify:
                back = port.read(node)
                step["read_back"] = back
                if not same_value(value, back):
                    step["ok"] = False
                    step["error"] = f"read back {back!r}, expected {value!r}"
        except Exception as exc:  # noqa: BLE001 - recorded; the remaining restores continue
            step["ok"] = False
            step["error"] = f"{type(exc).__name__}: {exc}"
        report.steps.append(step)
        return step["ok"]

    def select(entry: Entry) -> bool:
        if entry.selector is None or selector_now.get(entry.selector) == entry.selector_value:
            return True
        ok = attempt("select", entry.selector, entry.selector_value,
                     lambda: port.write(entry.selector, entry.selector_value))
        selector_now[entry.selector] = entry.selector_value if ok else None
        return ok

    def put_back(entry: Entry, action: str = "restore") -> bool:
        return select(entry) and attempt(action, entry.node, entry.found,
                                         lambda: port.write(entry.node, entry.found), verify=True)

    def fail(entry_or_node, step_index: int) -> None:
        report.failures.append({"node": getattr(entry_or_node, "node", entry_or_node),
                                "selector_value": getattr(entry_or_node, "selector_value", None),
                                "error": report.steps[step_index].get("error")})

    # 1. stop streaming
    streaming = True
    try:
        streaming = port.is_streaming()
    except Exception:  # noqa: BLE001 - if in doubt, try to stop
        pass
    if streaming and not attempt("end_acquisition", None, None, port.end_acquisition):
        fail("EndAcquisition", -1)

    trigger_modes = [e for e in snapshot.entries if e.node == "TriggerMode"]
    others = [e for e in snapshot.entries if e.node != "TriggerMode"]
    # 2. triggers off first
    if trigger_modes and not attempt("trigger_off", "TriggerMode", "Off", lambda: port.write("TriggerMode", "Off")):
        fail("TriggerMode", -1)
    # 3. everything else, in reverse write order; one retry for order-dependent failures
    pending = [entry for entry in reversed(others) if not put_back(entry)]
    for entry in pending:
        if not put_back(entry, "restore_retry"):
            fail(entry, -1)
    # 4. the found TriggerMode last
    for entry in reversed(trigger_modes):
        if not put_back(entry):
            fail(entry, -1)
    # 5. the selectors' own found values
    for selector in reversed(list(snapshot.selector_found)):
        found = snapshot.selector_found[selector]
        if not attempt("restore_selector", selector, found, lambda s=selector, f=found: port.write(s, f),
                       verify=True):
            fail(selector, -1)
    # 7. release and check the access status
    if release:
        if not attempt("release", None, None, port.release):
            fail("DeInit", -1)
        try:
            report.access_status = port.access_status()
        except Exception as exc:  # noqa: BLE001
            report.access_status = f"unreadable: {exc}"
        if report.access_status is not None and report.access_status != ACCESS_READ_WRITE:
            report.failures.append({"node": "DeviceAccessStatus", "selector_value": None,
                                    "error": f"reads {report.access_status!r} after release, expected "
                                             f"{ACCESS_READ_WRITE!r}"})
    return report


def restore_all(guard, snapshotter: Snapshotter, ports: dict, release: bool = True) -> dict:
    """Restore every camera in ``ports`` (``serial -> CameraPort``); returns ``serial -> RestoreReport``.

    Restore writes are logged under the phase ``restore`` and are not snapshotted.  Inside the
    guard's restore scope a camera's found action keys are written back as found (not remapped).
    """
    snapshotter.paused = True
    try:
        with guard.restore_scope():
            return {serial: restore_camera(port, snapshotter.snapshot(serial), release)
                    for serial, port in sorted(ports.items())}
    finally:
        snapshotter.paused = False


# --------------------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------------------


class _ScriptedCamera(CameraPort):
    """An in-memory camera with selector-qualified nodes and a write trace (test helper)."""

    def __init__(self, values: dict, selected: dict, streaming: bool = False, fail: Optional[dict] = None,
                 status: Any = ACCESS_READ_WRITE):
        self.plain = dict(values)                       # node -> value
        self.selected = {k: dict(v) for k, v in selected.items()}  # node -> {selector value -> value}
        self.streaming = streaming
        self.fail = dict(fail or {})                    # node -> predicate(camera, value) -> error text or None
        self.trace: list = []
        self.released = False
        self.status = status

    def _slot(self, node: str):
        if node in SELECTOR_OF:
            return self.selected[node], self.plain[SELECTOR_OF[node]]
        return self.plain, node

    def is_streaming(self) -> bool:
        return self.streaming

    def end_acquisition(self) -> None:
        self.trace.append(("EndAcquisition", None))
        self.streaming = False

    def read(self, node: str) -> Any:
        store, key = self._slot(node)
        return store.get(key)

    def write(self, node: str, value: Any) -> None:
        if self.released:
            raise RuntimeError("camera released")
        error = self.fail.get(node, lambda cam, v: None)(self, value)
        if error:
            raise RuntimeError(error)
        self.trace.append((node, value))
        store, key = self._slot(node)
        store[key] = value

    def release(self) -> None:
        self.trace.append(("DeInit", None))
        self.released = True

    def access_status(self) -> Any:
        return self.status if self.released else "ReadOnly"

    def state(self) -> tuple:
        return dict(self.plain), {k: dict(v) for k, v in self.selected.items()}


def _found_camera(**overrides) -> _ScriptedCamera:
    plain = {"BinningHorizontal": 2, "BinningVertical": 2, "Width": 720, "Height": 550, "ReverseX": True,
             "ExposureAuto": "Continuous", "ExposureTime": 9000.5, "GainAuto": "Off", "GevSCPSPacketSize": 9000,
             "GevSCPD": 1000, "GevIEEE1588": True, "ChunkModeActive": False, "ActionDeviceKey": 7,
             "LineSelector": "Line0", "ChunkSelector": "Image", "TriggerSelector": "FrameStart",
             "SerialPortSelector": "SerialPort0"}
    selected = {
        "LineMode": {"Line0": "Input", "Line2": "Input"},
        "V3_3Enable": {"Line0": False, "Line2": False},
        "ChunkEnable": {"Image": True, "FrameID": False, "SerialData": False},
        "TriggerMode": {"FrameStart": "On", "AcquisitionStart": "Off"},
        "TriggerSource": {"FrameStart": "Line0", "AcquisitionStart": "Software"},
    }
    return _ScriptedCamera(plain, selected, **overrides)


def _run_script(camera: _ScriptedCamera, snapshot: CameraSnapshot, script: list) -> None:
    """Apply writes the way the guard would: snapshot before each write."""
    for node, value in script:
        snapshot.before_write(node, value, lambda n=node: camera.read(n), camera.read)
        camera.write(node, value)


#: The init/start script of the production recorder (fra:393-475, 1672-1674), GPIO and chunks on.
_SCRIPT = [
    ("BinningHorizontal", 1), ("BinningVertical", 1), ("Width", 1440), ("Height", 1100), ("ReverseX", False),
    ("BinningHorizontal", 1), ("ExposureAuto", "Off"), ("ExposureTime", 15000.0), ("GainAuto", "Continuous"),
    ("GevSCPSPacketSize", 9000), ("GevSCPD", 25000),
    ("LineSelector", "Line2"), ("LineMode", "Output"),
    ("ChunkModeActive", True), ("ChunkSelector", "FrameID"), ("ChunkEnable", True),
    ("ChunkSelector", "SerialData"), ("ChunkEnable", True),
    ("ActionDeviceKey", 0x4D435452),
    ("TriggerMode", "Off"), ("TriggerSelector", "AcquisitionStart"), ("TriggerSource", "Action0"),
    ("TriggerMode", "On"),
    ("LineSelector", "Line2"), ("LineMode", "Input"), ("V3_3Enable", True),
]


def test_snapshot_records_first_writes_per_selector_value():
    camera, snapshot = _found_camera(), CameraSnapshot("1")
    _run_script(camera, snapshot, _SCRIPT)
    assert [(e.node, e.selector_value, e.found) for e in snapshot.entries] == [
        ("BinningHorizontal", None, 2), ("BinningVertical", None, 2), ("Width", None, 720), ("Height", None, 550),
        ("ReverseX", None, True), ("ExposureAuto", None, "Continuous"), ("ExposureTime", None, 9000.5),
        ("GainAuto", None, "Off"), ("GevSCPD", None, 1000),
        ("LineMode", "Line2", "Input"), ("ChunkModeActive", None, False),
        ("ChunkEnable", "FrameID", False), ("ChunkEnable", "SerialData", False), ("ActionDeviceKey", None, 7),
        ("TriggerMode", "FrameStart", "On"), ("TriggerSource", "AcquisitionStart", "Software"),
        ("TriggerMode", "AcquisitionStart", "Off"), ("V3_3Enable", "Line2", False),
    ]
    assert snapshot.selector_found == {"LineSelector": "Line0", "ChunkSelector": "Image",
                                       "TriggerSelector": "FrameStart"}
    nodes = {e.node for e in snapshot.entries} | set(snapshot.selector_found)
    assert not nodes & EXCLUDED, "GevSCPSPacketSize and GevIEEE1588 are never in the restore set"


def test_restore_returns_the_camera_to_its_found_state_in_order():
    camera, snapshot = _found_camera(streaming=True), CameraSnapshot("1")
    found = camera.state()
    _run_script(camera, snapshot, _SCRIPT)
    assert camera.state() != found
    camera.trace.clear()
    report = restore_camera(camera, snapshot)
    assert report.ok, report.failures
    assert camera.state() == found, "every written node is back at its found value"
    trace = camera.trace
    # EndAcquisition -> TriggerMode=Off first -> ... -> found TriggerMode last -> selectors -> DeInit.
    assert trace[0] == ("EndAcquisition", None) and trace[1] == ("TriggerMode", "Off")
    assert trace[-1] == ("DeInit", None) and report.access_status == ACCESS_READ_WRITE
    names = [node for node, _value in trace]
    last_other = max(i for i, n in enumerate(names) if n not in ("TriggerMode", "DeInit") and n not in SELECTORS)
    found_modes = [i for i, (n, v) in enumerate(trace) if n == "TriggerMode" and i > 1]
    assert len(found_modes) == 2 and min(found_modes) > last_other, "found TriggerMode comes after everything else"
    assert trace[-4:-1] == [("TriggerSelector", "FrameStart"), ("ChunkSelector", "Image"), ("LineSelector", "Line0")]
    # Reverse write order for the plain nodes.
    plain = [n for n in names if n in ("ActionDeviceKey", "ChunkModeActive", "GevSCPD", "GainAuto", "ExposureTime",
                                       "ExposureAuto", "ReverseX", "Height", "Width", "BinningVertical",
                                       "BinningHorizontal")]
    assert plain == ["ActionDeviceKey", "ChunkModeActive", "GevSCPD", "GainAuto", "ExposureTime", "ExposureAuto",
                     "ReverseX", "Height", "Width", "BinningVertical", "BinningHorizontal"]
    assert "GevSCPSPacketSize" not in names and "GevIEEE1588" not in names
    # Every restore was read back.
    assert all("read_back" in s for s in report.steps if s["action"] in ("restore", "restore_selector"))


def test_a_failed_restore_write_is_recorded_and_the_rest_continue():
    camera, snapshot = _found_camera(), CameraSnapshot("1")
    found = camera.state()
    _run_script(camera, snapshot, _SCRIPT)
    camera.fail = {"GevSCPD": lambda cam, value: "access denied", "TriggerSource": lambda cam, value: "nope"}
    report = restore_camera(camera, snapshot)
    assert not report.ok
    assert sorted(f["node"] for f in report.failures) == ["GevSCPD", "TriggerSource"]
    assert "access denied" in [f["error"] for f in report.failures if f["node"] == "GevSCPD"][0]
    plain_now, selected_now = camera.state()
    assert plain_now["GevSCPD"] == 25000 and selected_now["TriggerSource"]["AcquisitionStart"] == "Action0"
    for node, value in found[0].items():
        if node != "GevSCPD":
            assert plain_now[node] == value, node
    assert selected_now["TriggerMode"] == found[1]["TriggerMode"] and camera.released
    assert [s["action"] for s in report.steps if s["node"] == "GevSCPD"] == ["restore", "restore_retry"]


def test_order_dependent_restore_succeeds_on_the_retry():
    """Width's found value only fits once binning is back at its found value."""
    camera, snapshot = _found_camera(), CameraSnapshot("1")
    camera.plain.update(BinningHorizontal=1, Width=1440)
    found = camera.state()
    camera.fail = {"Width": lambda cam, value: "out of range" if value > 1440 // cam.plain["BinningHorizontal"]
                   else None}
    _run_script(camera, snapshot, [("BinningHorizontal", 1), ("Width", 1440), ("BinningHorizontal", 2)])
    camera.write("Width", 720)  # what the camera itself does when binning doubles (not a recorded write)
    report = restore_camera(camera, snapshot)
    assert report.ok and camera.state() == found
    assert [(s["action"], s["ok"]) for s in report.steps if s["node"] == "Width"] == [("restore", False),
                                                                                    ("restore_retry", True)]


def test_read_back_mismatch_and_access_status_are_failures():
    camera, snapshot = _found_camera(status="NoAccess"), CameraSnapshot("1")
    _run_script(camera, snapshot, [("GevSCPD", 25000), ("ExposureTime", 15000.0)])
    original_write = camera.write
    camera.write = lambda node, value: original_write(node, 1234 if node == "GevSCPD" else value)
    report = restore_camera(camera, snapshot)
    assert [f["node"] for f in report.failures] == ["GevSCPD", "DeviceAccessStatus"]
    assert "read back 1234, expected 1000" in report.failures[0]["error"]
    assert "NoAccess" in report.failures[1]["error"]
    assert same_value(9000.5, 9000.5000001) and not same_value(9000.5, 9001.0)
    assert not same_value(True, 1) and same_value("Off", "Off") and not same_value(1, "1")
    # Without release (the caller releases later) the access status is not judged.
    kept = restore_camera(_found_camera(), CameraSnapshot("2"), release=False)
    assert kept.ok and kept.steps == [] and kept.access_status is None


def test_unreadable_found_value_refuses_the_write():
    import pytest

    snapshot = CameraSnapshot("1")
    with pytest.raises(SnapshotError, match="GevSCPD cannot be read"):
        snapshot.before_write("GevSCPD", 1, lambda: None, lambda name: None)
    with pytest.raises(SnapshotError, match="LineSelector cannot be read"):
        snapshot.before_write("LineMode", "Output", lambda: "Input", lambda name: None)
    assert snapshot.entries == []
    # SetIntValue on a selector: its symbolic value is unknown, so the next dependent write reads it.
    snapshot.before_write("LineSelector", 2, lambda: "Line0", lambda name: None, symbolic=False)
    snapshot.before_write("LineMode", "Output", lambda: "Input", lambda name: "Line2")
    assert [(e.node, e.selector_value) for e in snapshot.entries] == [("LineMode", "Line2")]


def test_snapshotter_and_restore_through_the_guard_on_the_fake():
    """The real simple_pyspin on fake_pyspin: snapshot via the guard's write listener, restore
    through the guard, and the device ends where it started."""
    from rust_acquisition.harness import pyspin_guard

    serial = pyspin_guard._A
    fake = pyspin_guard._fake_world([serial])
    guard = pyspin_guard.install(fake, pyspin_guard.GuardConfig(allowlist={serial}))
    import simple_pyspin

    simple_pyspin._SYSTEM = None
    try:
        snapshotter = Snapshotter(guard)
        camera = simple_pyspin.Camera(serial)
        camera.init()
        watched = ["BinningHorizontal", "ExposureAuto", "ExposureTime", "GainAuto", "GevSCPD", "TriggerMode",
                   "TriggerSelector", "TriggerSource", "ChunkModeActive", "ChunkSelector", "ActionGroupKey",
                   "GevSCPSPacketSize"]
        found = {node: getattr(camera, node) for node in watched}
        guard.phase = "configure"
        camera.BinningHorizontal = 1
        camera.ExposureAuto = "Off"
        camera.ExposureTime = 15000
        camera.GainAuto = "Continuous"
        camera.GevSCPSPacketSize = 9000
        camera.GevSCPD = 25000
        camera.ChunkModeActive = True
        camera.ChunkSelector = "FrameID"
        camera.ChunkEnable = True
        camera.ActionGroupKey = 1
        camera.TriggerMode = "Off"
        camera.TriggerSelector = "AcquisitionStart"
        camera.TriggerSource = "Action0"
        camera.TriggerMode = "On"
        camera.TimestampLatch()
        snapshot = snapshotter.snapshot(serial)
        assert "GevSCPSPacketSize" not in {e.node for e in snapshot.entries}
        assert ("ChunkEnable", "FrameID") in {(e.node, e.selector_value) for e in snapshot.entries}
        assert getattr(camera, "GevSCPD") == 25000 and camera.ActionGroupKey == 0x5254
        configure_writes = len(guard.write_log(serial))
        reports = restore_all(guard, snapshotter, {serial: SimplePyspinPort(camera, lambda: ACCESS_READ_WRITE)},
                              release=False)
        assert reports[serial].ok, reports[serial].failures
        now = {node: getattr(camera, node) for node in watched}
        assert now.pop("GevSCPSPacketSize") == 9000 != found.pop("GevSCPSPacketSize"), "excluded from the restore"
        assert now == found
        restore_writes = guard.write_log(serial, phases=["restore"])
        assert restore_writes and restore_writes[0]["node"] == "TriggerMode" and restore_writes[0]["value"] == "Off"
        assert {"node": "ActionGroupKey", "value": found["ActionGroupKey"]}.items() <= [
            w for w in restore_writes if w["node"] == "ActionGroupKey"][0].items(), "found key restored, not remapped"
        assert len(guard.write_log(serial, phases=["configure"])) == configure_writes
        assert len(snapshot.entries) == len(snapshotter.snapshot(serial).entries), "restore writes are not snapshotted"
        assert guard.phase == "configure" and not snapshotter.paused
        camera.ActionGroupKey = 1
        assert camera.ActionGroupKey == 0x5254, "outside the restore scope the remap applies again"
        camera.cam.DeInit()
    finally:
        guard.uninstall()
        simple_pyspin._SYSTEM = None


if __name__ != "rust_acquisition.harness.restore":  # collected by path (pytest) or run as a script
    import importlib as _importlib

    globals().update(vars(_importlib.import_module("rust_acquisition.harness.restore")))


def test_write_only_node_is_recorded_not_refused():
    """Hardware 2026-12-09: ActionDeviceKey is write-only; its pre-write read must not block the write."""
    snap = CameraSnapshot("1")

    def unreadable():
        raise RuntimeError("GenICam::AccessException= Node is not readable. : AccessException thrown in node 'ActionDeviceKey'")

    snap.before_write("ActionDeviceKey", 0, unreadable, lambda name: None)
    assert snap.entries == [] and snap.write_only == ["ActionDeviceKey"]
    snap.before_write("ActionDeviceKey", 5, unreadable, lambda name: None)  # second write: already seen
    assert snap.write_only == ["ActionDeviceKey"]
    import pytest
    with pytest.raises(RuntimeError):
        snap.before_write("ExposureTime", 1.0, lambda: (_ for _ in ()).throw(RuntimeError("timeout")), lambda name: None)
