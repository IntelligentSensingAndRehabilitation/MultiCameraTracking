"""A scripted, hardware-free stand-in for the ``PySpin`` module (plan §8, WP02).

``fake_pyspin`` fakes **only PySpin**, at the node-pointer level.  The oracle
generators install it as ``sys.modules["PySpin"]`` through
``guards.install_fake_pyspin``; the real, installed ``simple_pyspin`` and O's
unmodified ``FlirRecorder`` then run on top of it.  Nothing here opens a
socket or loads a vendor library.

What is modelled
----------------
* The classes and methods listed in ``fixtures/pyspin_surface.json`` (extracted
  from the installed ``PySpin.py`` as text): GenApi pointer classes with
  exactly their real capability sets (``CEnumerationPtr`` has no ``GetValue``),
  system / interface / camera handles and lists, images and chunk data.
  :func:`verify_surface` checks the match.
* Node maps loaded from ``fixtures/nodemap/<model>.json``: node names, types,
  access modes per acquisition state, enumeration entries, limits, and the
  device behaviours named there (binning, latches, action command, ...).
* Discovery with PySpin's update flags: a camera scripted as removed stays in
  non-updating enumerations and disappears only from an updating one.
* Scripted frame streams per camera (drops, incomplete images, errors, stalls,
  disconnects, silence, frame-id and timestamp jumps, serial chunk data).
  Every frame carries the ``(serial, frame_id)`` pixel code
  (:mod:`pixel_code`).  Frame ids and timestamps are functions of the script
  only, never of wall time, so they are identical on every rerun.
* Dead cameras: after a scripted disconnect or removal **every** node access,
  command, ``GetNextImage``, ``BeginAcquisition`` and ``EndAcquisition`` on
  that camera fails (plan §7.7).  With ``dead_mode: unreadable`` (default)
  ``IsReadable``/``IsWritable``/``IsAvailable`` return ``False``, so
  simple_pyspin raises ``CameraError("Camera property '...' is not
  readable")``, and direct calls raise ``SpinnakerException`` ``[-1002]``; with
  ``dead_mode: raise`` the access checks raise as well.

The node-op log
---------------
Every call that would reach the SDK appends one entry to :data:`control`'s
log (``control.oplog.entries``), a list of dicts:

``seq``      position in the global log
``thread``   ``threading.get_ident()`` of the caller (diagnostic only)
``scope``    ``"system"``, ``"iface:<id>"`` or ``"cam:<serial>"``
``map``      ``"camera"``, ``"tl_device"``, ``"tl_stream"``, ``"tl_interface"``,
             ``"tl_system"``, or absent for handle-level calls
``op``       see below
``node``     node name, for node operations
``value``    value read or written / result of an access check
``args``     call arguments (discovery flags, serial, index)
``error``    ``str(exception)`` when the call raised
``phase``    label set by the driver (``control.oplog.phase``), e.g. ``"start#0"``
``part``     ``"setup"``, ``"grab"`` or ``"teardown"`` (see :class:`OpLog`)

Handle-level ops: ``GetInstance``, ``ReleaseInstance``, ``GetInterfaces``,
``discover`` (``args = {"kind": "system"|"iface", "update_ifaces": 0|1,
"update_cams": 0|1}``; one per ``GetCameras`` call, with the flags actually
used, PySpin's defaults included), ``UpdateCameras``, ``IsCameraInUse``,
``Clear``, ``GetByIndex``, ``GetBySerial``, ``IsValid``, ``Init``, ``DeInit``,
``GetNodeMap``, ``GetNodes``, ``GetNode``, ``BeginAcquisition``,
``EndAcquisition``, ``GetNextImage`` (``value`` = frame id), ``Release``,
``chunk_read``.  Node ops: ``is_available``, ``is_readable``, ``is_writable``,
``read``, ``write``, ``write_int``, ``entry``, ``exec``.

The per-camera sub-log is the entries with ``scope == "cam:<serial>"``
(:meth:`OpLog.per_camera`).  The Rust ``ScriptedSpin`` (WP20) writes the same
format.

Driving the fake
----------------
``control.load_rig(rig)`` installs a rig description (the ``rig`` section of a
scenario, documented in :mod:`scenario_schema`).  ``control.camera(serial)``
returns the camera's state object for scripted interventions
(``remove()``, ``restore()``, ``kill()``).  ``control.on_get_image`` is called
with the serial at the start of every ``GetNextImage`` (the trace recorder
uses it for the thread map).

Synthetic values
----------------
Numeric values of PySpin constants live in the binary ``_PySpin`` module and
are not read; the GenApi enumeration order is used instead.  Error texts and
codes come from the nodemap fixture's ``errors`` table, which is marked
synthetic until hardware milestone H2 confirms them.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from typing import Any, Callable, Optional

import numpy as np

try:  # as part of the package (normal use)
    from . import pixel_code
except ImportError:  # loaded by file path (guards self-test)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import pixel_code  # type: ignore[no-redef]

__mct_fake__ = True
__version__ = "fake-4.2.0.46"

_HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES_DIR = os.path.normpath(os.path.join(_HERE, "..", "fixtures"))
NODEMAP_DIR = os.path.join(FIXTURES_DIR, "nodemap")
SURFACE_PATH = os.path.join(FIXTURES_DIR, "pyspin_surface.json")

# --------------------------------------------------------------------------------------
# Constants (GenApi enumeration order; see "Synthetic values" above)
# --------------------------------------------------------------------------------------

NI, NA, WO, RO, RW = 0, 1, 2, 3, 4
_ACCESS = {"NI": NI, "NA": NA, "WO": WO, "RO": RO, "RW": RW}

(intfIValue, intfIBase, intfIInteger, intfIBoolean, intfICommand, intfIFloat, intfIString,
 intfIRegister, intfICategory, intfIEnumeration, intfIEnumEntry, intfIPort) = range(12)
_INTERFACE_TYPE = {
    "integer": intfIInteger,
    "boolean": intfIBoolean,
    "command": intfICommand,
    "float": intfIFloat,
    "string": intfIString,
    "category": intfICategory,
    "enumeration": intfIEnumeration,
}

EVENT_TIMEOUT_NONE = 0
EVENT_TIMEOUT_INFINITE = 0xFFFFFFFFFFFFFFFF

SPINNAKER_ERR_SUCCESS = 0
SPINNAKER_ERR_ERROR = -1001
SPINNAKER_ERR_NOT_INITIALIZED = -1002
SPINNAKER_ERR_INVALID_HANDLE = -1006
SPINNAKER_ERR_TIMEOUT = -1011
SPINNAKER_ERR_ABORT = -1012

SPINNAKER_IMAGE_STATUS_NO_ERROR = 0
SPINNAKER_IMAGE_STATUS_MISSING_PACKETS = 3
SPINNAKER_IMAGE_STATUS_DATA_INCOMPLETE = 9


class SpinnakerException(Exception):
    """``str(e)`` is ``Spinnaker: {message} [{code}]``, as PySpin formats it."""

    def __init__(self, message: str = "Unknown error.", errorcode: int = SPINNAKER_ERR_ERROR):
        self.message = message
        self.errorcode = errorcode
        self.fullmessage = f"Spinnaker: {message} [{errorcode}]"
        super().__init__(self.fullmessage)

    def what(self) -> str:
        return self.fullmessage

    def __str__(self) -> str:
        return self.fullmessage


class RigError(ValueError):
    """The rig description is inconsistent (a scenario authoring error, not a camera error)."""


# --------------------------------------------------------------------------------------
# Node-op log
# --------------------------------------------------------------------------------------


class OpLog:
    """The global node-op log; per-camera sub-logs are projections of it.

    ``part`` is derived, not declared:

    * ``"grab"``: the call was made inside the recorder's ``get_camera_image``
      on a thread that has already called ``GetNextImage`` in this phase, i.e.
      inside the grab loop (plan Appendix D.4, B-25 ... B-36);
    * ``"teardown"``: a call on the main thread after the first ``GetNextImage``
      of the phase (the grab pools have been joined by then);
    * ``"setup"``: everything else.
    """

    GRAB_FUNCTION = "get_camera_image"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.entries: list[dict] = []
        self._phase = "init"
        self._grab_seen = False
        self._grab_frames: set[int] = set()

    @property
    def phase(self) -> str:
        return self._phase

    @phase.setter
    def phase(self, label: str) -> None:
        with self._lock:
            self._phase = str(label)
            self._grab_seen = False
            self._grab_frames = set()

    def _grab_frame_id(self) -> Optional[int]:
        if threading.current_thread() is threading.main_thread():
            return None
        frame = sys._getframe(2)
        for _ in range(40):
            if frame is None:
                return None
            if frame.f_code.co_name == self.GRAB_FUNCTION:
                return id(frame)
            frame = frame.f_back
        return None

    def add(self, scope: str, op: str, *, map: Optional[str] = None, node: Optional[str] = None,
            value: Any = None, args: Optional[dict] = None, error: Optional[str] = None,
            has_value: bool = False) -> dict:
        grab_frame = self._grab_frame_id()
        with self._lock:
            if op == "GetNextImage":
                self._grab_seen = True
                if grab_frame is not None:
                    self._grab_frames.add(grab_frame)
            if grab_frame is not None and grab_frame in self._grab_frames:
                part = "grab"
            elif self._grab_seen and threading.current_thread() is threading.main_thread():
                part = "teardown"
            else:
                part = "setup"
            entry: dict = {"seq": len(self.entries), "thread": threading.get_ident(), "scope": scope}
            if map is not None:
                entry["map"] = map
            entry["op"] = op
            if node is not None:
                entry["node"] = node
            if has_value or value is not None:
                entry["value"] = value
            if args:
                entry["args"] = args
            if error is not None:
                entry["error"] = error
            entry["phase"] = self._phase
            entry["part"] = part
            self.entries.append(entry)
            return entry

    def snapshot(self) -> list[dict]:
        with self._lock:
            return [dict(e) for e in self.entries]

    def per_camera(self, serial: str) -> list[dict]:
        scope = f"cam:{serial}"
        return [e for e in self.snapshot() if e["scope"] == scope]


# --------------------------------------------------------------------------------------
# Node maps
# --------------------------------------------------------------------------------------

_fixture_cache: dict[str, dict] = {}


def load_nodemap_fixture(model: str) -> dict:
    """Load ``fixtures/nodemap/<model>.json`` (cached)."""
    if model not in _fixture_cache:
        path = model if os.path.isabs(model) else os.path.join(NODEMAP_DIR, f"{model}.json")
        with open(path, "r", encoding="utf-8") as f:
            fixture = json.load(f)
        if fixture.get("schema") != "mct-nodemap":
            raise RigError(f"{path} is not a nodemap fixture")
        if "provenance" not in fixture:
            raise RigError(f"{path} has no provenance")
        _fixture_cache[model] = fixture
    return _fixture_cache[model]


class _NodeMapState:
    """Values of one node map of one device (camera, interface or system)."""

    def __init__(self, owner: "_Device", kind: str, fixture: dict, overrides: Optional[dict] = None):
        self.owner = owner
        self.kind = kind
        self.fixture = fixture
        self.specs: dict[str, dict] = {}
        self.order: list[str] = []
        for spec in fixture["maps"][kind]["nodes"]:
            self.specs[spec["name"]] = spec
            self.order.append(spec["name"])
        self.overrides = dict(overrides or {})
        unknown = [name for name in self.overrides if name not in self.specs]
        if unknown:
            raise RigError(f"node overrides name unknown {kind} nodes: {unknown}")
        self.values: dict[str, Any] = {}
        self.reset(include_persistent=True)

    def default(self, name: str) -> Any:
        spec = self.specs[name]
        value = self.overrides.get(name, spec.get("value"))
        if "selected_by" in spec:
            selector = self.specs[spec["selected_by"]]
            return {entry["name"]: value for entry in selector["entries"]}
        return value

    def reset(self, include_persistent: bool = False) -> None:
        for name, spec in self.specs.items():
            if spec["type"] in ("command", "category"):
                continue
            if spec.get("persistent") and not include_persistent and name in self.values:
                continue
            self.values[name] = self.default(name)

    # -- typed access used by behaviours -------------------------------------------------

    def get(self, name: str) -> Any:
        spec = self.specs[name]
        if "dynamic" in spec:
            return self.owner.dynamic(self.kind, spec["dynamic"], name)
        value = self.values[name]
        if "selected_by" in spec:
            return value[self.values[spec["selected_by"]]]
        return value

    def put(self, name: str, value: Any) -> None:
        spec = self.specs[name]
        if "selected_by" in spec:
            self.values[name][self.values[spec["selected_by"]]] = value
        else:
            self.values[name] = value


class _Device:
    """Common part of camera, interface and system state: scope, liveness and behaviours."""

    scope = "system"

    def __init__(self, world: "_World"):
        self.world = world

    # Overridden by cameras.
    def check_alive(self, op: str, **log) -> None:
        return None

    def check_map(self, kind: str) -> None:
        return None

    def access_state(self) -> str:
        return "idle"

    def access_blocked(self, kind: str) -> Optional[int]:
        """An access mode forced by the device state, or ``None``."""
        return None

    def dynamic(self, kind: str, behaviour: str, node: str) -> Any:
        raise RigError(f"{self.scope}: no behaviour '{behaviour}' for node {node}")

    def effect(self, kind: str, behaviour: str, node: str) -> None:
        raise RigError(f"{self.scope}: no effect '{behaviour}' for node {node}")

    def error(self, name: str, **fmt) -> SpinnakerException:
        return self.world.error(name, **fmt)


class Node:
    """A node of a node map, as returned by ``GetNode``/``GetNodes`` (GenApi ``INode``)."""

    def __init__(self, nodemap: _NodeMapState, name: str):
        self._map = nodemap
        self._name = name
        self._spec = nodemap.specs[name]

    def GetName(self) -> str:
        return self._name

    def GetDisplayName(self) -> str:
        return self._name

    def GetDescription(self) -> str:
        return self._spec.get("description", "")

    def GetPrincipalInterfaceType(self) -> int:
        return _INTERFACE_TYPE[self._spec["type"]]

    def GetAccessMode(self) -> int:
        return _access_mode(self, log_op=None)

    def __repr__(self) -> str:
        return f"<fake_pyspin.Node {self._map.kind}:{self._name}>"


def _node_of(obj) -> Optional[Node]:
    if obj is None:
        return None
    if isinstance(obj, Node):
        return obj
    if isinstance(obj, _BasePtr):
        return obj._node
    raise TypeError(f"fake_pyspin: expected a node or node pointer, got {type(obj).__name__}")


def _access_mode(node: Node, log_op: Optional[str]) -> int:
    """Current access mode of ``node``; a dead camera in ``raise`` mode raises here."""
    device = node._map.owner
    blocked = device.access_blocked(node._map.kind)
    if blocked is not None:
        return blocked
    access = node._spec["access"]
    if isinstance(access, dict):
        access = access[device.access_state()]
    return _ACCESS[access]


def _access_check(obj, op: str, modes: tuple) -> bool:
    node = _node_of(obj)
    if node is None:
        return False
    device = node._map.owner
    try:
        result = _access_mode(node, op) in modes
    except SpinnakerException as exc:
        device.world.oplog.add(device.scope, op, map=node._map.kind, node=node._name, error=str(exc))
        raise
    device.world.oplog.add(device.scope, op, map=node._map.kind, node=node._name, value=result)
    return result


def IsAvailable(node) -> bool:
    """True unless the node is not implemented or not available (or the pointer is invalid)."""
    return _access_check(node, "is_available", (WO, RO, RW))


def IsReadable(node) -> bool:
    return _access_check(node, "is_readable", (RO, RW))


def IsWritable(node) -> bool:
    return _access_check(node, "is_writable", (WO, RW))


def IsImplemented(node) -> bool:
    return _access_check(node, "is_implemented", (NA, WO, RO, RW))


class _BasePtr:
    """Base of the GenApi pointer classes (``CPointer<T>``): a dynamic cast of a node.

    A pointer built from ``None`` or from a node of another type is invalid;
    using it raises ``SpinnakerException`` ``[-1006]``.
    """

    _types: tuple = ()

    def __init__(self, node=None):
        target = _node_of(node)
        if target is not None and self._types and target._spec["type"] not in self._types:
            target = None
        self._node: Optional[Node] = target

    # -- helpers ------------------------------------------------------------------------

    def _target(self) -> Node:
        if self._node is None:
            raise SpinnakerException("Invalid handle.", SPINNAKER_ERR_INVALID_HANDLE)
        return self._node

    def _log(self, op: str, **kw) -> None:
        node = self._target()
        device = node._map.owner
        device.world.oplog.add(device.scope, op, map=node._map.kind, node=node._name, **kw)

    def _fail(self, op: str, exc: Exception, **kw):
        self._log(op, error=str(exc), **kw)
        raise exc

    def _require(self, op: str, modes: tuple, error: str, **kw) -> Node:
        """Liveness and access check for a value operation; logs and raises on failure."""
        node = self._target()
        device = node._map.owner
        try:
            device.check_alive(op)
            mode = _access_mode(node, op)
        except SpinnakerException as exc:
            self._fail(op, exc, **kw)
        if mode not in modes:
            self._fail(op, device.error(error, node=node._name), **kw)
        return node

    def _read(self) -> Any:
        node = self._require("read", (RO, RW), "not_readable")
        with node._map.owner.world.lock:
            value = node._map.get(node._name)
        self._log("read", value=value, has_value=True)
        return value

    def _write(self, value: Any, op: str = "write") -> None:
        node = self._require(op, (WO, RW), "access_denied", value=value, has_value=True)
        device = node._map.owner
        spec = node._spec
        try:
            value = _coerce(device, spec, node, value)
        except (SpinnakerException, TypeError) as exc:
            self._fail(op, exc, value=_jsonable(value), has_value=True)
        with device.world.lock:
            node._map.put(node._name, value)
            if "effect" in spec:
                device.effect(node._map.kind, spec["effect"], node._name)
        self._log(op, value=value, has_value=True)

    # -- common surface -----------------------------------------------------------------

    def IsValid(self) -> bool:
        return self._node is not None

    def GetName(self) -> str:
        return self._target()._name

    def GetDisplayName(self) -> str:
        return self._target()._name

    def GetDescription(self) -> str:
        return self._target().GetDescription()

    def GetPrincipalInterfaceType(self) -> int:
        return self._target().GetPrincipalInterfaceType()

    def GetAccessMode(self) -> int:
        return _access_mode(self._target(), None)

    def __repr__(self) -> str:
        return f"<fake_pyspin.{type(self).__name__} {self._node!r}>"


def _jsonable(value: Any) -> Any:
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return repr(value)


def _coerce(device: _Device, spec: dict, node: Node, value: Any) -> Any:
    """Validate and convert a written value as the SWIG wrapper and GenApi would."""
    kind = spec["type"]
    name = node._name
    if kind == "integer":
        if isinstance(value, bool):
            value = int(value)
        if not isinstance(value, (int, np.integer)):
            raise TypeError("in method 'CIntegerPtr_SetValue', argument 2 of type 'int64_t'")
        value = int(value)
        lo = spec.get("min")
        hi = node._map.get(spec["max_node"]) if "max_node" in spec else spec.get("max")
        if (lo is not None and value < lo) or (hi is not None and value > hi):
            raise device.error("out_of_range", node=name, value=value, min=lo, max=hi)
        return value
    if kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise TypeError("in method '_SWIG_CFltPtr_SetValue', argument 2 of type 'double'")
        value = float(value)
        lo, hi = spec.get("min"), spec.get("max")
        if (lo is not None and value < lo) or (hi is not None and value > hi):
            raise device.error("out_of_range", node=name, value=value, min=lo, max=hi)
        return value
    if kind == "boolean":
        if not isinstance(value, (bool, int, np.bool_, np.integer)):
            raise TypeError("in method 'CBooleanPtr_SetValue', argument 2 of type 'bool'")
        return bool(value)
    if kind == "string":
        if not isinstance(value, str):
            raise TypeError("in method 'CStringPtr_SetValue', argument 2 of type 'Spinnaker::GenICam::gcstring'")
        return value
    if kind == "enumeration":
        if not isinstance(value, str):
            raise TypeError("in method 'CEnumerationPtr_FromString', argument 2 of type 'Spinnaker::GenICam::gcstring const &'")
        if value not in [entry["name"] for entry in spec["entries"]]:
            raise device.error("invalid_enum_entry", node=name, value=value)
        return value
    raise device.error("invalid_value", node=name, value=value)


def _from_string(spec: dict, text: str) -> Any:
    kind = spec["type"]
    if kind == "integer":
        return int(text)
    if kind == "float":
        return float(text)
    if kind == "boolean":
        return text.strip().lower() in ("1", "true")
    return text


def _to_string(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


class CNodePtr(_BasePtr):
    pass


class CValuePtr(_BasePtr):
    def GetNode(self) -> Node:
        return self._target()

    def ToString(self, verify: bool = False, ignoreCache: bool = False) -> str:
        return _to_string(self._read())

    def FromString(self, value: str, verify: bool = True) -> None:
        self._write(_from_string(self._target()._spec, value))


class _ScalarPtr(CValuePtr):
    def GetValue(self, verify: bool = False, ignoreCache: bool = False):
        return self._read()

    def SetValue(self, value, verify: bool = True) -> None:
        self._write(value)

    def __call__(self):
        return self._read()


class CIntegerPtr(_ScalarPtr):
    _types = ("integer",)

    def GetMin(self) -> int:
        return self._target()._spec.get("min", -(2 ** 63))

    def GetMax(self) -> int:
        node = self._target()
        if "max_node" in node._spec:
            return node._map.get(node._spec["max_node"])
        return node._spec.get("max", 2 ** 63 - 1)

    def GetInc(self) -> int:
        return 1

    def GetUnit(self) -> str:
        return self._target()._spec.get("unit", "")


class CFloatPtr(_ScalarPtr):
    _types = ("float",)

    def GetMin(self) -> float:
        return float(self._target()._spec.get("min", float("-inf")))

    def GetMax(self) -> float:
        return float(self._target()._spec.get("max", float("inf")))

    def GetUnit(self) -> str:
        return self._target()._spec.get("unit", "")


class CBooleanPtr(_ScalarPtr):
    _types = ("boolean",)


class CStringPtr(_ScalarPtr):
    _types = ("string",)

    def GetMaxLength(self) -> int:
        return 0xFFFF


class CEnumEntryPtr(_BasePtr):
    """An enumeration entry.  ``GetValue`` is the entry's integer value."""

    def __init__(self, enum_node: Optional[Node] = None, entry: Optional[dict] = None):
        super().__init__(enum_node if entry is not None else None)
        self._entry = entry

    def GetValue(self) -> int:
        self._target()
        return self._entry["value"]

    def GetNumericValue(self) -> float:
        return float(self.GetValue())

    def GetNode(self) -> Node:
        return self._target()

    def GetSymbolic(self) -> str:
        self._target()
        return self._entry["name"]

    def GetName(self) -> str:
        node = self._target()
        return f"EnumEntry_{node._name}_{self._entry['name']}"

    def GetDescription(self) -> str:
        return ""

    def GetAccessMode(self) -> int:
        return _access_mode(self._target(), None)

    def ToString(self, verify: bool = False, ignoreCache: bool = False) -> str:
        return self.GetSymbolic()

    def FromString(self, value: str, verify: bool = True) -> None:
        node = self._target()
        raise node._map.owner.error("access_denied", node=self.GetName())


class CEnumerationPtr(CValuePtr):
    """No ``GetValue``/``SetValue``: simple_pyspin falls back to ``ToString``/``FromString``."""

    _types = ("enumeration",)

    def FromString(self, value: str, verify: bool = True) -> None:
        self._write(value)

    def GetIntValue(self, verify: bool = False, ignoreCache: bool = False) -> int:
        symbol = self._read()
        for entry in self._target()._spec["entries"]:
            if entry["name"] == symbol:
                return entry["value"]
        raise self._target()._map.owner.error("invalid_enum_entry", node=self._target()._name, value=symbol)

    def SetIntValue(self, value: int, verify: bool = True) -> None:
        node = self._target()
        for entry in node._spec["entries"]:
            if entry["value"] == value:
                self._write(entry["name"], op="write_int")
                return
        self._fail("write_int", node._map.owner.error("invalid_enum_entry", node=node._name, value=value),
                   value=_jsonable(value), has_value=True)

    def GetEntries(self) -> list:
        node = self._target()
        return [CEnumEntryPtr(node, entry) for entry in node._spec["entries"]]

    def GetSymbolics(self) -> list:
        return [entry["name"] for entry in self._target()._spec["entries"]]

    def GetEntryByName(self, name: str):
        node = self._target()
        device = node._map.owner
        try:
            device.check_alive("entry")
        except SpinnakerException as exc:
            self._fail("entry", exc, value=name)
        for entry in node._spec["entries"]:
            if entry["name"] == name:
                self._log("entry", value=name)
                return CEnumEntryPtr(node, entry)
        self._log("entry", value=name, error="no such entry")
        return None

    def GetEntry(self, value: int):
        node = self._target()
        for entry in node._spec["entries"]:
            if entry["value"] == value:
                return CEnumEntryPtr(node, entry)
        return None

    def GetCurrentEntry(self, verify: bool = False, ignoreCache: bool = False):
        node = self._target()
        symbol = self._read()
        for entry in node._spec["entries"]:
            if entry["name"] == symbol:
                return CEnumEntryPtr(node, entry)
        return None


class CCommandPtr(CValuePtr):
    _types = ("command",)

    def Execute(self, verify: bool = True) -> None:
        node = self._require("exec", (WO, RW), "access_denied")
        device = node._map.owner
        with device.world.lock:
            if "effect" in node._spec:
                device.effect(node._map.kind, node._spec["effect"], node._name)
        self._log("exec")

    def IsDone(self, verify: bool = True) -> bool:
        self._target()
        return True

    def ToString(self, verify: bool = False, ignoreCache: bool = False) -> str:
        self._target()
        return "0"

    def FromString(self, value: str, verify: bool = True) -> None:
        self.Execute()

    def __call__(self):
        return self.Execute()


_PTR_FOR_TYPE = {
    "integer": CIntegerPtr,
    "float": CFloatPtr,
    "boolean": CBooleanPtr,
    "string": CStringPtr,
    "enumeration": CEnumerationPtr,
    "command": CCommandPtr,
    "category": CNodePtr,
}


class INodeMap:
    """A node map handle (``GetNodeMap()``, ``GetTLDeviceNodeMap()``, ...)."""

    def __init__(self, state: _NodeMapState):
        self._state = state

    def _device(self) -> _Device:
        return self._state.owner

    def GetNodes(self) -> list:
        device = self._device()
        try:
            device.check_alive("GetNodes")
            device.check_map(self._state.kind)
        except SpinnakerException as exc:
            device.world.oplog.add(device.scope, "GetNodes", map=self._state.kind, error=str(exc))
            raise
        device.world.oplog.add(device.scope, "GetNodes", map=self._state.kind,
                               value=len(self._state.order))
        return [Node(self._state, name) for name in self._state.order]

    def GetNode(self, name: str) -> Optional[Node]:
        device = self._device()
        try:
            device.check_alive("GetNode")
            device.check_map(self._state.kind)
        except SpinnakerException as exc:
            device.world.oplog.add(device.scope, "GetNode", map=self._state.kind, node=name, error=str(exc))
            raise
        found = name in self._state.specs
        device.world.oplog.add(device.scope, "GetNode", map=self._state.kind, node=name, value=found)
        return Node(self._state, name) if found else None

    def GetNumNodes(self) -> int:
        return len(self._state.order)

    def GetDeviceName(self) -> str:
        return self._state.kind


class _QuickSpin:
    """Attribute-style node access (``iface.TLInterface.GevActionTime``, ``cam.TLDevice...``)."""

    def __init__(self, state: _NodeMapState):
        object.__setattr__(self, "_state", state)

    def __getattr__(self, name: str):
        state = object.__getattribute__(self, "_state")
        if name not in state.specs:
            raise AttributeError(name)
        return _PTR_FOR_TYPE[state.specs[name]["type"]](Node(state, name))

    def __setattr__(self, name: str, value) -> None:
        raise AttributeError(f"can't set attribute '{name}'")


# --------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------


class ChunkData:
    def __init__(self, image: "ImagePtr"):
        self._image = image

    def GetFrameID(self) -> int:
        image = self._image
        image._camera.world.oplog.add(image._camera.scope, "chunk_read", node="FrameID",
                                      value=image._chunk_frame_id)
        return image._chunk_frame_id

    def GetTimestamp(self) -> int:
        return self._image._timestamp

    def GetSerialDataLength(self) -> int:
        return len(self._image._serial_data)

    def GetSerialData(self) -> str:
        return self._image._serial_data


class ImagePtr:
    """One grabbed image.  ``GetNDArray`` returns the frame with its pixel code."""

    def __init__(self, camera: "_CameraState", sensor_frame: int, frame_id: int, timestamp: int,
                 chunk_frame_id: int, serial_data: str, status: int, bad_array: bool):
        self._camera = camera
        self._sensor_frame = sensor_frame
        self._frame_id = frame_id
        self._timestamp = timestamp
        self._chunk_frame_id = chunk_frame_id
        self._serial_data = serial_data
        self._status = status
        self._bad_array = bad_array
        self._released = False
        self._shape = camera.frame_shape()
        self._pixel_format = camera.maps["camera"].values["PixelFormat"]

    def IsValid(self) -> bool:
        return True

    def IsIncomplete(self) -> bool:
        return self._status != SPINNAKER_IMAGE_STATUS_NO_ERROR

    def GetImageStatus(self) -> int:
        return self._status

    def GetTimeStamp(self) -> int:
        return self._timestamp

    def GetFrameID(self) -> int:
        return self._frame_id

    def GetID(self) -> int:
        return self._sensor_frame

    def GetWidth(self) -> int:
        return self._shape[1]

    def GetHeight(self) -> int:
        return self._shape[0]

    def GetPixelFormatName(self) -> str:
        return self._pixel_format

    def GetChunkData(self) -> ChunkData:
        return ChunkData(self)

    def HasChunkData(self) -> bool:
        return bool(self._camera.maps["camera"].values["ChunkModeActive"])

    def IsInUse(self) -> bool:
        return not self._released

    def GetNDArray(self) -> np.ndarray:
        if self._bad_array:
            raise self._camera.error("generic")
        return self._camera.render(self._frame_id, self._shape, self._pixel_format)

    def Release(self) -> None:
        camera = self._camera
        if self._released:
            exc = camera.error("invalid_handle")
            camera.world.oplog.add(camera.scope, "Release", value=self._frame_id, error=str(exc))
            raise exc
        self._released = True
        with camera.cond:
            camera.images_in_use -= 1
        camera.world.oplog.add(camera.scope, "Release", value=self._frame_id)


class Image:
    """Static helpers of ``PySpin.Image`` used by the recorder."""

    @staticmethod
    def GetImageStatusDescription(status: int) -> str:
        table = control.world.default_fixture().get("image_status", {})
        return table.get(str(int(status)), f"Unknown image status {int(status)}.")


# --------------------------------------------------------------------------------------
# Cameras
# --------------------------------------------------------------------------------------


class _Stream:
    """State of one acquisition (BeginAcquisition ... EndAcquisition) of one camera."""

    def __init__(self, camera: "_CameraState", ordinal: int):
        self.ordinal = ordinal  # 1-based count of BeginAcquisition calls
        self.started = False
        self.wall_start = 0.0
        self.start_ns = 0
        self.next_frame = 1  # next sensor frame number (1-based)
        self.delivered = 0
        events = [dict(e) for e in camera.spec.get("events", [])
                  if e.get("acquisition", 1) in (ordinal, "all")]
        self.events = sorted(events, key=lambda e: e["frame"])
        for event in self.events:
            if event["kind"] == "error":
                event["_left"] = event.get("times", 1)

    def of(self, kind: str, frame: int) -> list:
        return [e for e in self.events if e["kind"] == kind and e["frame"] == frame]

    def upto(self, kind: str, frame: int) -> list:
        return [e for e in self.events if e["kind"] == kind and e["frame"] <= frame]


class _CameraState(_Device):
    """Everything about one scripted camera that outlives its handles."""

    def __init__(self, world: "_World", spec: dict, interface: "_InterfaceState", index: int):
        super().__init__(world)
        self.spec = spec
        self.serial = str(spec["serial"])
        self.scope = f"cam:{self.serial}"
        self.interface = interface
        self.index = index
        self.fixture = load_nodemap_fixture(spec.get("model", world.default_model))
        self.cond = threading.Condition()
        self.present = spec.get("state", "present") != "absent"
        self.dead = spec.get("state", "present") == "dead"
        self.dead_mode = spec.get("dead_mode", "unreadable")
        if self.dead_mode not in ("unreadable", "raise"):
            raise RigError(f"{self.scope}: dead_mode must be 'unreadable' or 'raise'")
        self.initialized = False
        self.streaming = False
        self.stream: Optional[_Stream] = None
        self.acquisitions = 0
        self.images_in_use = 0
        self.grabbed = 0
        self.latched_timestamp = 0
        self.latched_ptp_offset = 0
        self._cursor: dict[str, int] = {}
        self.last_chunk = {"frame_id": 0, "serial": ""}
        self.ip = spec.get("ip", f"192.168.1.{10 + index}")
        self.mac = spec.get("mac", "00:11:1c:%02x:%02x:%02x" % ((index >> 16) & 255, (index >> 8) & 255, index & 255))
        self.maps: dict[str, _NodeMapState] = {}
        self._build_maps()

    def _build_maps(self) -> None:
        spec = self.spec
        overrides = dict(spec.get("nodes", {}))
        sensor = spec.get("sensor")
        if sensor:
            overrides.setdefault("SensorWidth", int(sensor["width"]))
            overrides.setdefault("SensorHeight", int(sensor["height"]))
            overrides.setdefault("Width", int(sensor["width"]))
            overrides.setdefault("Height", int(sensor["height"]))
        if "pixel_format" in spec:
            overrides.setdefault("PixelFormat", spec["pixel_format"])
        if "frame_rate" in spec:
            overrides.setdefault("AcquisitionFrameRate", float(spec["frame_rate"]))
            overrides.setdefault("AcquisitionResultingFrameRate", float(spec["frame_rate"]))
        self.maps = {
            "camera": _NodeMapState(self, "camera", self.fixture, overrides),
            "tl_device": _NodeMapState(self, "tl_device", self.fixture, spec.get("tl_device_nodes")),
            "tl_stream": _NodeMapState(self, "tl_stream", self.fixture, spec.get("tl_stream_nodes")),
        }

    # -- liveness and access --------------------------------------------------------------

    def check_alive(self, op: str, **log) -> None:
        if self.dead:
            raise self.error("camera_dead")

    def check_map(self, kind: str) -> None:
        if kind == "camera" and not self.initialized:
            raise self.error("not_initialized")

    def access_state(self) -> str:
        return "streaming" if self.streaming else "idle"

    def access_blocked(self, kind: str) -> Optional[int]:
        if self.dead:
            if self.dead_mode == "raise":
                raise self.error("camera_dead")
            return NA
        if kind == "camera" and not self.initialized:
            return NA
        return None

    # -- scripted values ------------------------------------------------------------------

    def _scripted(self, key: str, default: Any, advance: bool) -> Any:
        values = self.spec.get(key)
        if not values:
            return default
        if not isinstance(values, list):
            return values
        position = self._cursor.get(key, 0)
        if advance:
            self._cursor[key] = position + 1
        return values[min(position, len(values) - 1)]

    def dynamic(self, kind: str, behaviour: str, node: str) -> Any:
        cam = self.maps["camera"].values
        if behaviour == "serial":
            return self.serial
        if behaviour == "ip":
            return _ipv4_to_int(self.ip)
        if behaviour == "mac":
            return int(self.mac.replace(":", "").replace("-", ""), 16)
        if behaviour == "temperature":
            return float(self._scripted("temperatures_c", self.maps[kind].values[node], advance=True))
        if behaviour == "width_max":
            return cam["SensorWidth"] // cam["BinningHorizontal"]
        if behaviour == "height_max":
            return cam["SensorHeight"] // cam["BinningVertical"]
        if behaviour == "timestamp_latched":
            return self.latched_timestamp
        if behaviour == "ptp_offset_latched":
            return self.latched_ptp_offset
        if behaviour == "transfer_queue_overflow":
            return int(self._scripted("transfer_queue_overflow", 0, advance=True))
        if behaviour == "stream_dropped":
            return int(self._scripted("stream_dropped", 0, advance=True))
        if behaviour == "chunk_frame_id":
            return self.last_chunk["frame_id"]
        if behaviour == "chunk_serial_length":
            return len(self.last_chunk["serial"])
        if behaviour == "chunk_serial_data":
            return self.last_chunk["serial"]
        return super().dynamic(kind, behaviour, node)

    def effect(self, kind: str, behaviour: str, node: str) -> None:
        cam = self.maps["camera"]
        if behaviour == "binning":
            cam.values["Width"] = min(cam.values["Width"], cam.get("WidthMax"))
            cam.values["Height"] = min(cam.values["Height"], cam.get("HeightMax"))
        elif behaviour == "timestamp_latch":
            self.latched_timestamp = self.world.device_time_ns(advance=True)
        elif behaviour == "ptp_latch":
            self.latched_ptp_offset = int(self._scripted("ptp_offsets_ns", 0, advance=True))
        elif behaviour in ("user_set_load", "device_reset"):
            cam.reset()
        elif behaviour == "force_ip":
            self.ip = _int_to_ipv4(self.maps["tl_device"].values["GevDeviceForceIPAddress"])
        else:
            super().effect(kind, behaviour, node)

    # -- frames -----------------------------------------------------------------------------

    def frame_shape(self) -> tuple:
        values = self.maps["camera"].values
        formats = self.fixture.get("pixel_formats", {})
        channels = formats.get(values["PixelFormat"], {}).get("channels", 1)
        shape = (int(values["Height"]), int(values["Width"]))
        return shape if channels == 1 else shape + (channels,)

    def render(self, frame_id: int, shape: tuple, pixel_format: str) -> np.ndarray:
        """The frame: a flat grey background that varies with the frame id, plus the pixel code."""
        info = self.fixture.get("pixel_formats", {}).get(pixel_format, {})
        dtype = np.dtype(info.get("dtype", "uint8"))
        level = 64 + (frame_id * 7) % 64
        image = np.full(shape, level, dtype=dtype)
        if image.ndim == 2 and dtype == np.uint8:
            pixel_code.stamp(image, self.serial, frame_id)
        return image

    def waits_for_action(self) -> bool:
        cam = self.maps["camera"].values
        return (cam["TriggerMode"] == "On" and cam["TriggerSelector"] == "AcquisitionStart"
                and cam["TriggerSource"] == "Action0")

    def start_stream(self, start_ns: int) -> None:
        """Start the frame clock (BeginAcquisition for a free-running camera, or the action command)."""
        with self.cond:
            stream = self.stream
            if stream is None or stream.started:
                return
            stream.started = True
            stream.start_ns = int(start_ns)
            stream.wall_start = time.monotonic() + float(self.world.pacing.get("start_delay_s", 0.0))
            self.cond.notify_all()

    def frame_period_s(self) -> float:
        pacing = self.world.pacing
        if pacing.get("mode", "realtime") == "unpaced":
            return 0.0
        rate = pacing.get("rate_hz") or self.maps["camera"].values["AcquisitionFrameRate"]
        return 1.0 / float(rate)

    def _abort_error(self) -> Optional[SpinnakerException]:
        if self.dead:
            return self.error("camera_dead")
        if not self.streaming:
            return self.error("stream_aborted")
        return None

    def _wait(self, grab_deadline: Optional[float], until: Optional[float] = None,
              ready: Optional[Callable[[], bool]] = None) -> None:
        """Wait, holding ``cond``, until ``ready()`` is true or the wall time ``until`` is reached.

        With neither given this waits until the stream is aborted.  Raises the
        scripted error when the camera dies or the stream ends while waiting,
        and ``grab_timeout`` when a finite ``GetNextImage`` timeout expires.
        """
        while True:
            error = self._abort_error()
            if error is not None:
                raise error
            if ready is not None and ready():
                return
            now = time.monotonic()
            if until is not None and now >= until:
                return
            if grab_deadline is not None and now >= grab_deadline:
                raise self.error("grab_timeout")
            limits = [d - now for d in (until, grab_deadline) if d is not None]
            self.cond.wait(min(limits) if limits else None)

    def next_image(self, timeout_ms: int) -> ImagePtr:
        """The scripted ``GetNextImage``.  Raises ``SpinnakerException`` as scripted."""
        grab_deadline = None
        if timeout_ms != EVENT_TIMEOUT_INFINITE:
            grab_deadline = time.monotonic() + timeout_ms / 1000.0
        period_ns = int(round(1e9 / float(self.maps["camera"].values["AcquisitionFrameRate"])))
        with self.cond:
            if self.dead:
                raise self.error("camera_dead")
            if not self.streaming or self.stream is None:
                raise self.error("not_streaming")
            stream = self.stream
            if not stream.started:
                self._wait(grab_deadline, ready=lambda: stream.started)  # the action command
            while True:
                frame = stream.next_frame
                drops = [e for e in stream.events if e["kind"] == "drop"
                         and e["frame"] <= frame < e["frame"] + e.get("count", 1)]
                if drops:
                    stream.next_frame = max(e["frame"] + e.get("count", 1) for e in drops)
                    continue
                if stream.upto("disconnect", frame):
                    self._die()
                    raise self.error("camera_dead")
                if stream.upto("silent", frame):
                    self._wait(grab_deadline)  # until EndAcquisition, DeInit or death
                stall = sum(float(e["seconds"]) for e in stream.upto("stall", frame))
                due = stream.wall_start + (frame - 1) * self.frame_period_s() + stall
                self._wait(grab_deadline, until=due)
                for event in stream.of("error", frame):
                    if event["_left"] != 0:
                        if event["_left"] > 0:
                            event["_left"] -= 1
                        if event.get("dead"):
                            self._die()
                        raise self._scripted_error(event)
                break

            id_events = stream.upto("frame_id", frame)
            if id_events:
                last = id_events[-1]
                frame_id = int(last["value"]) + (frame - last["frame"])
            else:
                frame_id = int(self.spec.get("first_frame_id", 1)) + frame - 1
            exact = stream.of("timestamp", frame)
            if exact:
                timestamp = int(exact[-1]["value"])
            else:
                shift = sum(int(e["delta_ns"]) for e in stream.upto("timestamp_shift", frame))
                jitter = self.spec.get("timestamp_jitter_ns") or [0]
                timestamp = (stream.start_ns + (frame - 1) * period_ns
                             + int(self.spec.get("timestamp_offset_ns", 0)) + shift
                             + int(jitter[(frame - 1) % len(jitter)]))
            serial_data = self._serial_data(stream, frame)
            status = SPINNAKER_IMAGE_STATUS_NO_ERROR
            incomplete = stream.of("incomplete", frame)
            if incomplete:
                status = int(incomplete[-1].get("status", SPINNAKER_IMAGE_STATUS_DATA_INCOMPLETE))
            chunk_frame_id = frame_id + int(self.spec.get("chunk_frame_id_offset", 0))
            image = ImagePtr(self, frame, frame_id, timestamp, chunk_frame_id, serial_data, status,
                             bad_array=bool(stream.of("bad_array", frame)))
            stream.next_frame = frame + 1
            stream.delivered += 1
            self.grabbed += 1
            self.images_in_use += 1
            self.last_chunk = {"frame_id": chunk_frame_id, "serial": serial_data}
            return image

    def _serial_data(self, stream: _Stream, frame: int) -> str:
        events = stream.of("serial_data", frame)
        if events:
            event = events[-1]
            if "hex" in event:
                return bytes.fromhex(event["hex"]).decode("latin-1")
            return str(event.get("text", ""))
        mode = self.spec.get("serial_data", "none")
        if mode == "counter7":
            # The 5-byte, 7-bits-per-byte little-endian counter the trigger box sends.
            count = int(self.spec.get("serial_counter_start", 0)) + frame - 1
            return "".join(chr((count >> (7 * i)) & 0x7F) for i in range(5))
        if mode != "none":
            raise RigError(f"{self.scope}: unknown serial_data mode {mode!r}")
        return ""

    def _scripted_error(self, event: dict) -> SpinnakerException:
        base = self.error(event.get("error", "generic"))
        return SpinnakerException(event.get("message", base.message), int(event.get("code", base.errorcode)))

    def _die(self) -> None:
        self.dead = True
        self.cond.notify_all()

    # -- scripted interventions (driver API) --------------------------------------------------

    def kill(self) -> None:
        """The handle goes dead (cable pulled): every later access fails."""
        with self.cond:
            self._die()

    def remove(self) -> None:
        """Unplug: dead handle, and absent from the next *updating* enumeration."""
        with self.world.lock:
            self.present = False
        self.kill()
        self.interface.notify_handlers("removal", self)

    def restore(self) -> None:
        """Plug back in.  Visible again after an updating enumeration; ``Init`` revives it."""
        with self.world.lock:
            self.present = True
        self.interface.notify_handlers("arrival", self)


class CameraPtr:
    """A camera handle.  Several handles may refer to one camera."""

    def __init__(self, state: Optional[_CameraState] = None):
        object.__setattr__(self, "_state", state)

    # -- helpers ------------------------------------------------------------------------

    def _cam(self, op: str) -> _CameraState:
        state = object.__getattribute__(self, "_state")
        if state is None:
            raise SpinnakerException("Invalid handle.", SPINNAKER_ERR_INVALID_HANDLE)
        return state

    def _call(self, op: str, body: Callable[[_CameraState], Any], **log) -> Any:
        cam = self._cam(op)
        try:
            result = body(cam)
        except SpinnakerException as exc:
            cam.world.oplog.add(cam.scope, op, error=str(exc), **log)
            raise
        cam.world.oplog.add(cam.scope, op, **log)
        return result

    # -- surface ------------------------------------------------------------------------

    def IsValid(self) -> bool:
        state = object.__getattribute__(self, "_state")
        if state is not None:
            state.world.oplog.add(state.scope, "IsValid", value=True)
        return state is not None

    def Init(self) -> None:
        def body(cam: _CameraState) -> None:
            with cam.world.lock:
                if not cam.present:
                    raise cam.error("camera_dead")
                if cam.dead:
                    # A camera that was unplugged and came back powers up with defaults.
                    cam.dead = False
                    cam.streaming = False
                    cam.stream = None
                    cam.maps["camera"].reset()
                cam.initialized = True

        self._call("Init", body)

    def DeInit(self) -> None:
        def body(cam: _CameraState) -> None:
            cam.check_alive("DeInit")
            with cam.cond:
                cam.streaming = False
                cam.initialized = False
                cam.cond.notify_all()

        self._call("DeInit", body)

    def IsInitialized(self) -> bool:
        return self._cam("IsInitialized").initialized

    def IsStreaming(self) -> bool:
        return self._cam("IsStreaming").streaming

    def GetNodeMap(self) -> INodeMap:
        def body(cam: _CameraState) -> INodeMap:
            cam.check_alive("GetNodeMap")
            cam.check_map("camera")
            return INodeMap(cam.maps["camera"])

        return self._call("GetNodeMap", body, map="camera")

    def GetTLDeviceNodeMap(self) -> INodeMap:
        return INodeMap(self._cam("GetTLDeviceNodeMap").maps["tl_device"])

    def GetTLStreamNodeMap(self) -> INodeMap:
        return INodeMap(self._cam("GetTLStreamNodeMap").maps["tl_stream"])

    def GetUniqueID(self) -> str:
        return self._cam("GetUniqueID").serial

    def GetDeviceID(self) -> str:
        return self._cam("GetDeviceID").serial

    def GetNumImagesInUse(self) -> int:
        return self._cam("GetNumImagesInUse").images_in_use

    def BeginAcquisition(self) -> None:
        def body(cam: _CameraState) -> None:
            cam.check_alive("BeginAcquisition")
            if not cam.initialized:
                raise cam.error("not_initialized")
            with cam.cond:
                if cam.streaming:
                    raise SpinnakerException("Camera is already streaming.", -1003)
                cam.acquisitions += 1
                cam.stream = _Stream(cam, cam.acquisitions)
                cam.streaming = True
            if not cam.waits_for_action():
                cam.start_stream(cam.world.device_time_ns(advance=False))

        self._call("BeginAcquisition", body)

    def EndAcquisition(self) -> None:
        def body(cam: _CameraState) -> None:
            cam.check_alive("EndAcquisition")
            with cam.cond:
                if not cam.streaming:
                    raise cam.error("not_streaming")
                cam.streaming = False
                cam.cond.notify_all()

        self._call("EndAcquisition", body)

    def GetNextImage(self, grabTimeout: int = EVENT_TIMEOUT_INFINITE, streamIndex: int = 0) -> ImagePtr:
        cam = self._cam("GetNextImage")
        hook = control.on_get_image
        if hook is not None:
            hook(cam.serial)
        try:
            image = cam.next_image(int(grabTimeout))
        except SpinnakerException as exc:
            cam.world.oplog.add(cam.scope, "GetNextImage", error=str(exc))
            raise
        cam.world.oplog.add(cam.scope, "GetNextImage", value=image._frame_id)
        return image

    @property
    def TLDevice(self) -> _QuickSpin:
        return _QuickSpin(self._cam("TLDevice").maps["tl_device"])

    @property
    def TLStream(self) -> _QuickSpin:
        return _QuickSpin(self._cam("TLStream").maps["tl_stream"])

    def __getattr__(self, name: str):
        # QuickSpin access to camera nodes, e.g. ``cam.DeviceReset()``.
        state = object.__getattribute__(self, "_state")
        if state is None or name.startswith("_") or name not in state.maps["camera"].specs:
            raise AttributeError(name)
        return _PTR_FOR_TYPE[state.maps["camera"].specs[name]["type"]](Node(state.maps["camera"], name))

    def __repr__(self) -> str:
        state = object.__getattribute__(self, "_state")
        return f"<fake_pyspin.CameraPtr {state.serial if state else 'invalid'}>"


class CameraList:
    def __init__(self, world: Optional["_World"] = None, cameras: Optional[list] = None,
                 scope: str = "system"):
        self._world = world
        self._cameras: list[_CameraState] = list(cameras or [])
        self._scope = scope

    def GetSize(self) -> int:
        return len(self._cameras)

    def __len__(self) -> int:
        return len(self._cameras)

    def GetByIndex(self, index: int) -> CameraPtr:
        if not 0 <= index < len(self._cameras):
            exc = SpinnakerException(f"Index {index} is out of range.", -1009)
            self._world.oplog.add(self._scope, "GetByIndex", args={"index": index}, error=str(exc))
            raise exc
        cam = self._cameras[index]
        self._world.oplog.add(cam.scope, "GetByIndex", args={"index": index})
        return CameraPtr(cam)

    def __getitem__(self, index: int) -> CameraPtr:
        if not isinstance(index, int) or not 0 <= index < len(self._cameras):
            raise IndexError(index)
        return self.GetByIndex(index)

    def GetBySerial(self, serial: str) -> CameraPtr:
        for cam in self._cameras:
            if cam.serial == str(serial):
                self._world.oplog.add(cam.scope, "GetBySerial", args={"serial": str(serial)})
                return CameraPtr(cam)
        if self._world is not None:
            self._world.oplog.add(self._scope, "GetBySerial", args={"serial": str(serial)}, value=False)
        return CameraPtr(None)

    def Clear(self) -> None:
        if self._world is not None:
            self._world.oplog.add(self._scope, "Clear", args={"list": "cameras"})
        self._cameras = []


class InterfaceEventHandler:
    """Base class for device arrival/removal handlers (subclassed by the recorder)."""

    def __init__(self):
        pass

    def OnDeviceArrival(self, camera) -> None:
        pass

    def OnDeviceRemoval(self, camera) -> None:
        pass


class _InterfaceState(_Device):
    def __init__(self, world: "_World", spec: dict, index: int):
        super().__init__(world)
        self.spec = spec
        self.index = index
        self.id = str(spec.get("id", f"fake-iface-{index}"))
        self.scope = f"iface:{self.id}"
        self.cameras: list[_CameraState] = []
        self.visible: list[_CameraState] = []
        self.handlers: list = []
        fixture = load_nodemap_fixture(spec.get("model", world.default_model))
        self.maps = {"tl_interface": _NodeMapState(self, "tl_interface", fixture, spec.get("nodes"))}

    def check_map(self, kind: str) -> None:
        return None

    def dynamic(self, kind: str, behaviour: str, node: str) -> Any:
        if behaviour == "interface_id":
            return self.id
        return super().dynamic(kind, behaviour, node)

    def effect(self, kind: str, behaviour: str, node: str) -> None:
        if behaviour != "action_command":
            return super().effect(kind, behaviour, node)
        values = self.maps["tl_interface"].values
        for cam in self.cameras:
            keys = cam.maps["camera"].values
            if (cam.streaming and not cam.dead and cam.waits_for_action()
                    and keys["ActionDeviceKey"] == values["GevActionDeviceKey"]
                    and keys["ActionGroupKey"] == values["GevActionGroupKey"]
                    and keys["ActionGroupMask"] & values["GevActionGroupMask"]):
                cam.start_stream(values["GevActionTime"])

    def refresh(self) -> bool:
        """An updating enumeration of this interface.  Returns whether the camera set changed."""
        with self.world.lock:
            now = [cam for cam in self.cameras if cam.present]
            changed = [c.serial for c in now] != [c.serial for c in self.visible]
            self.visible = now
            return changed

    def notify_handlers(self, kind: str, cam: _CameraState) -> None:
        for handler in list(self.handlers):
            if kind == "arrival":
                handler.OnDeviceArrival(CameraPtr(cam))
            else:
                handler.OnDeviceRemoval(CameraPtr(cam))


class InterfacePtr:
    def __init__(self, state: Optional[_InterfaceState] = None):
        self._state = state

    def _iface(self) -> _InterfaceState:
        if self._state is None:
            raise SpinnakerException("Invalid handle.", SPINNAKER_ERR_INVALID_HANDLE)
        return self._state

    def IsValid(self) -> bool:
        return self._state is not None

    def GetCameras(self, updateCameras: bool = True) -> CameraList:
        iface = self._iface()
        iface.world.oplog.add(iface.scope, "discover",
                              args={"kind": "iface", "update_ifaces": 0, "update_cams": int(bool(updateCameras))})
        if updateCameras:
            iface.refresh()
        return CameraList(iface.world, iface.visible, iface.scope)

    def UpdateCameras(self) -> bool:
        iface = self._iface()
        changed = iface.refresh()
        iface.world.oplog.add(iface.scope, "UpdateCameras", value=changed)
        return changed

    def IsCameraInUse(self) -> bool:
        iface = self._iface()
        iface.world.oplog.add(iface.scope, "IsCameraInUse", value=False)
        return False

    def GetTLNodeMap(self) -> INodeMap:
        return INodeMap(self._iface().maps["tl_interface"])

    @property
    def TLInterface(self) -> _QuickSpin:
        return _QuickSpin(self._iface().maps["tl_interface"])

    def RegisterEventHandler(self, handler) -> None:
        self._iface().handlers.append(handler)

    def UnregisterEventHandler(self, handler) -> None:
        handlers = self._iface().handlers
        if handler in handlers:
            handlers.remove(handler)


class InterfaceList:
    def __init__(self, world: Optional["_World"] = None, interfaces: Optional[list] = None):
        self._world = world
        self._interfaces: list[_InterfaceState] = list(interfaces or [])

    def GetSize(self) -> int:
        return len(self._interfaces)

    def __len__(self) -> int:
        return len(self._interfaces)

    def GetByIndex(self, index: int) -> InterfacePtr:
        if not 0 <= index < len(self._interfaces):
            raise SpinnakerException(f"Index {index} is out of range.", -1009)
        return InterfacePtr(self._interfaces[index])

    def __getitem__(self, index: int) -> InterfacePtr:
        if not isinstance(index, int) or not 0 <= index < len(self._interfaces):
            raise IndexError(index)
        return InterfacePtr(self._interfaces[index])

    def Clear(self) -> None:
        if self._world is not None:
            self._world.oplog.add("system", "Clear", args={"list": "interfaces"})
        self._interfaces = []


class _SystemState(_Device):
    scope = "system"

    def __init__(self, world: "_World"):
        super().__init__(world)
        self.refs = 0
        self.maps = {"tl_system": _NodeMapState(self, "tl_system", world.default_fixture())}

    def check_map(self, kind: str) -> None:
        return None


class SystemPtr:
    """The system singleton handle returned by ``System.GetInstance()``."""

    def __init__(self, world: "_World"):
        self._world = world

    def _live(self, op: str) -> "_World":
        if self._world.system.refs <= 0:
            exc = SpinnakerException("System instance has been released.", SPINNAKER_ERR_NOT_INITIALIZED)
            self._world.oplog.add("system", op, error=str(exc))
            raise exc
        return self._world

    def ReleaseInstance(self) -> None:
        world = self._live("ReleaseInstance")
        with world.lock:
            world.system.refs -= 1
            remaining = world.system.refs
        world.oplog.add("system", "ReleaseInstance", value=remaining, has_value=True)

    def GetInterfaces(self, updateInterface: bool = True) -> InterfaceList:
        world = self._live("GetInterfaces")
        world.oplog.add("system", "GetInterfaces", args={"update_ifaces": int(bool(updateInterface))})
        return InterfaceList(world, world.interfaces)

    def UpdateInterfaceList(self) -> None:
        self._live("UpdateInterfaceList").oplog.add("system", "UpdateInterfaceList")

    def GetCameras(self, updateInterfaces: bool = True, updateCameras: bool = True) -> CameraList:
        world = self._live("discover")
        world.oplog.add("system", "discover",
                        args={"kind": "system", "update_ifaces": int(bool(updateInterfaces)),
                              "update_cams": int(bool(updateCameras))})
        cameras: list[_CameraState] = []
        for iface in world.interfaces:
            if updateCameras:
                iface.refresh()
            cameras.extend(iface.visible)
        return CameraList(world, cameras, "system")

    def UpdateCameras(self, updateInterfaces: bool = True) -> bool:
        world = self._live("UpdateCameras")
        changed = False
        for iface in world.interfaces:
            changed = iface.refresh() or changed
        world.oplog.add("system", "UpdateCameras", value=changed,
                        args={"update_ifaces": int(bool(updateInterfaces))})
        return changed

    def GetTLNodeMap(self) -> INodeMap:
        return INodeMap(self._live("GetTLNodeMap").system.maps["tl_system"])

    def IsInUse(self) -> bool:
        return any(cam.initialized for cam in self._world.cameras.values())

    def GetLibraryVersion(self):
        class _Version:
            major, minor, type, build = 4, 2, 0, 46

        return _Version()


class System:
    """``PySpin.System``: only ``GetInstance`` is used statically."""

    @staticmethod
    def GetInstance() -> SystemPtr:
        world = control.world
        with world.lock:
            world.system.refs += 1
            refs = world.system.refs
        world.oplog.add("system", "GetInstance", value=refs)
        return SystemPtr(world)


# --------------------------------------------------------------------------------------
# The scripted world and its driver API
# --------------------------------------------------------------------------------------


def _ipv4_to_int(ip: str) -> int:
    parts = [int(p) for p in str(ip).split(".")]
    if len(parts) != 4 or any(not 0 <= p <= 255 for p in parts):
        raise RigError(f"invalid IPv4 address {ip!r}")
    return (parts[0] << 24) | (parts[1] << 16) | (parts[2] << 8) | parts[3]


def _int_to_ipv4(value: int) -> str:
    return ".".join(str((int(value) >> shift) & 255) for shift in (24, 16, 8, 0))


class _World:
    """The rig: interfaces, cameras, the virtual device clock and the node-op log."""

    def __init__(self, rig: Optional[dict] = None):
        rig = rig or {}
        self.rig = rig
        self.lock = threading.RLock()
        self.oplog = OpLog()
        self.default_model = rig.get("nodemap", "synthetic_bfs")
        self.pacing = dict(rig.get("pacing", {}))
        clock = rig.get("clock", {})
        self._device_time_ns = int(clock.get("device_time_ns", 1_000_000_000_000))
        self._advance_per_latch_ns = int(clock.get("advance_per_latch_ns", 0))
        self.system = _SystemState(self)
        self.interfaces: list[_InterfaceState] = []
        self.cameras: dict[str, _CameraState] = {}
        iface_specs = rig.get("interfaces") or [{"id": "fake-iface-0"}]
        for index, spec in enumerate(iface_specs):
            self.interfaces.append(_InterfaceState(self, spec, index))
        for index, spec in enumerate(rig.get("cameras", [])):
            iface_index = int(spec.get("interface", 0))
            if not 0 <= iface_index < len(self.interfaces):
                raise RigError(f"camera {spec.get('serial')}: no interface {iface_index}")
            serial = str(spec["serial"])
            if serial in self.cameras:
                raise RigError(f"duplicate camera serial {serial}")
            iface = self.interfaces[iface_index]
            cam = _CameraState(self, spec, iface, index)
            self.cameras[serial] = cam
            iface.cameras.append(cam)
        for iface in self.interfaces:
            iface.refresh()  # what a previous enumeration would have seen

    def default_fixture(self) -> dict:
        return load_nodemap_fixture(self.default_model)

    def device_time_ns(self, advance: bool) -> int:
        with self.lock:
            value = self._device_time_ns
            if advance:
                self._device_time_ns += self._advance_per_latch_ns
            return value

    def error(self, name: str, **fmt) -> SpinnakerException:
        table = self.default_fixture()["errors"]
        entry = table.get(name)
        if not isinstance(entry, dict):
            raise RigError(f"unknown error name {name!r} (see the nodemap fixture's 'errors')")
        message = entry["message"]
        if fmt:
            try:
                message = message.format(**fmt)
            except (KeyError, IndexError):
                pass
        return SpinnakerException(message, int(entry["code"]))


class _Control:
    """Driver-side handle on the fake (``fake_pyspin.control``)."""

    def __init__(self) -> None:
        self.world = _World()
        #: Called with the camera serial at the start of every ``GetNextImage``.
        self.on_get_image: Optional[Callable[[str], None]] = None

    def load_rig(self, rig: dict) -> None:
        """Replace the world with the given rig description.  Resets the node-op log."""
        self.world = _World(rig)

    @property
    def oplog(self) -> OpLog:
        return self.world.oplog

    def camera(self, serial: str) -> _CameraState:
        try:
            return self.world.cameras[str(serial)]
        except KeyError:
            raise RigError(f"no camera {serial} in the rig") from None

    def serials(self) -> list:
        return list(self.world.cameras)

    def stats(self) -> dict:
        """Handle-balance and delivery counters per camera (for leak checks)."""
        return {
            serial: {
                "initialized": cam.initialized,
                "streaming": cam.streaming,
                "dead": cam.dead,
                "present": cam.present,
                "acquisitions": cam.acquisitions,
                "grabbed": cam.grabbed,
                "images_in_use": cam.images_in_use,
            }
            for serial, cam in self.world.cameras.items()
        }


control = _Control()


# --------------------------------------------------------------------------------------
# Surface check
# --------------------------------------------------------------------------------------

_POINTER_CLASSES = {
    "CIntegerPtr": CIntegerPtr,
    "CFloatPtr": CFloatPtr,
    "CBooleanPtr": CBooleanPtr,
    "CStringPtr": CStringPtr,
    "CEnumerationPtr": CEnumerationPtr,
    "CCommandPtr": CCommandPtr,
    "CValuePtr": CValuePtr,
    "CEnumEntryPtr": CEnumEntryPtr,
    "CNodePtr": CNodePtr,
}
_HANDLE_CLASSES = {
    "SystemPtr": SystemPtr,
    "InterfaceList": InterfaceList,
    "InterfacePtr": InterfacePtr,
    "CameraList": CameraList,
    "CameraPtr": CameraPtr,
    "ImagePtr": ImagePtr,
    "ChunkData": ChunkData,
    "INodeMap": INodeMap,
    "InterfaceEventHandler": InterfaceEventHandler,
}
#: QuickSpin members: properties in PySpin.py, so not in the surface's method lists.
_QUICKSPIN_MEMBERS = {"TLDevice", "TLStream", "TLInterface"}


def _public_methods(cls) -> set:
    names = set()
    for klass in cls.__mro__:
        if klass is object:
            continue
        for name, member in vars(klass).items():
            if name.startswith("_") and name not in ("__call__", "__getitem__", "__len__"):
                continue
            if callable(member) or isinstance(member, (staticmethod, property)):
                names.add(name)
    return names


def verify_surface(path: str = SURFACE_PATH) -> list:
    """Compare this module with ``pyspin_surface.json``.  Returns a list of problems (empty = match).

    * every pointer class offers exactly the fixture's capability set;
    * no fake class offers a public method the real class lacks;
    * the discovery default flags are the real ones;
    * the module functions and constants the fixture names exist here.
    """
    import inspect

    with open(path, "r", encoding="utf-8") as f:
        surface = json.load(f)
    problems: list[str] = []
    capabilities = set()
    for info in surface["pointer_classes"].values():
        capabilities.update(info["capabilities"])
    for name, info in surface["pointer_classes"].items():
        cls = _POINTER_CLASSES.get(name)
        if cls is None:
            problems.append(f"{name}: missing in fake_pyspin")
            continue
        methods = _public_methods(cls)
        have = {m for m in methods if m in capabilities}
        if have != set(info["capabilities"]):
            problems.append(f"{name}: capabilities {sorted(have)} != surface {info['capabilities']}")
        extra = methods - set(info["methods"])
        if extra:
            problems.append(f"{name}: methods not in PySpin: {sorted(extra)}")
    for name, cls in _HANDLE_CLASSES.items():
        info = surface["classes"].get(name)
        if info is None:
            problems.append(f"{name}: not in the surface fixture")
            continue
        extra = _public_methods(cls) - set(info["methods"]) - _QUICKSPIN_MEMBERS
        if extra:
            problems.append(f"{name}: methods not in PySpin: {sorted(extra)}")
    for cls_name, cls in (("SystemPtr", SystemPtr), ("InterfacePtr", InterfacePtr)):
        for method, sig in surface["discovery_defaults"].get(cls_name, {}).items():
            fake = getattr(cls, method, None)
            if fake is None:
                problems.append(f"{cls_name}.{method}: missing")
                continue
            params = [(p.name, p.default) for p in inspect.signature(fake).parameters.values()
                      if p.name != "self"]
            want = [(p["name"], p.get("default", inspect.Parameter.empty)) for p in sig["params"]]
            if params != want:
                problems.append(f"{cls_name}.{method}: signature {params} != surface {want}")
    module = sys.modules[__name__]
    for name, present in surface["module_functions"].items():
        if present and not callable(getattr(module, name, None)):
            problems.append(f"module function {name} missing")
    for name, present in surface["constants"].items():
        if present and not hasattr(module, name):
            problems.append(f"constant {name} missing")
    return problems
