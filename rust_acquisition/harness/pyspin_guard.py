"""Python-side hardware guard at the PySpin node-pointer layer (plan §9.0, §9.3; WP53).

The Python reference (``FlirRecorder`` on ``simple_pyspin``) writes cameras
through GenICam node pointers (``CIntegerPtr.SetValue``,
``CEnumerationPtr.FromString`` / ``SetIntValue``, ``CCommandPtr.Execute``), not
through anything this harness could intercept above PySpin.  :func:`install`
therefore patches the PySpin **classes** of one module object (the real
``PySpin``, the oracle's ``fake_pyspin`` or the counting double below) so that

* every node write and command, on any nodemap, is looked up in the same
  policy table as the Rust ``SafetyPolicy`` (``harness/policy_table.json``,
  generated from ``spin-api/policy/policy.toml``; test-mode column, default
  deny), is written to the audit log, and raises :class:`GuardDenied` when the
  policy denies it.  The audit log is also H1's Python write log;
* test-mode action keys are rewritten on the way in (camera
  ``Action{DeviceKey,GroupKey,GroupMask}`` and interface ``GevAction*``);
* ``CameraList.GetByIndex`` (and ``[]``, ``GetByDeviceID``) always raises;
  ``GetBySerial`` raises for a serial outside the allowlist;
* ``CameraPtr.Init`` raises for a camera outside the allowlist, runs the
  pre-Init gate, and after a successful ``Init`` runs the found-state check
  (``DeInit`` and raise if it fails);
* ``BeginAcquisition`` / ``EndAcquisition`` are logged (not policed), so a write
  log can be split at the stream boundaries;
* side-effecting calls that bypass nodes (``DiscoverMaxPacketSize``,
  ``ForceIP``, ``WritePort``, ``SendActionCommand``, event-handler
  registration) raise;
* ``SystemPtr.GetInterfaces`` returns :class:`iface_proxy.InterfaceListProxy`,
  so the recorder's interface handle is an ``IfaceProxy`` before configure.

How a write is attributed
-------------------------
A pointer knows neither its nodemap kind nor its camera.  The guard tags
objects where they are obtained and enforces where they are written:

``CameraList.GetBySerial``  -> the handle carries the serial;
``GetNodeMap`` / ``GetTLDeviceNodeMap`` / ``GetTLStreamNodeMap`` /
``GetTLNodeMap``            -> the nodemap carries (kind, scope, serial);
``INodeMap.GetNode(s)``     -> each node carries that plus its name;
``C*Ptr(node)``             -> the pointer inherits the node's tag;
QuickSpin attributes (``cam.DeviceReset``, ``cam.TLDevice.X``,
``iface.TLInterface.X``)    -> the returned object is tagged the same way.

A write through an object with **no tag** is denied: its provenance is
unknown.  Reads are not policy-checked.

First-pass scope (plan §14.2 R14, §14.3)
----------------------------------------
Built: the deny/allow decision from the shared table, the write log, the
remap, the selection and ``Init`` rules, the first-frame latency hook (H3) and
the generic execute-hook point.  Deferred (X14, X16): a proof that these
decisions equal the Rust ``SafetyPolicy`` decision for decision (full policy
mirroring), H1 poisoning, and the H3b hooks (``TimestampLatch`` barrier,
follower ``ActionCommand`` no-op), for which :meth:`Guard.add_execute_hook` and
:data:`SKIP` are the extension point.  Only the table's ``test`` column is
implemented: this guard never runs in production.

Tests: ``pytest rust_acquisition/harness/pyspin_guard.py`` (a counting double
generated from ``fixtures/pyspin_surface.json``, and the oracle's
``fake_pyspin`` under the real ``simple_pyspin``).
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
import time
import types
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

HERE = os.path.dirname(os.path.abspath(__file__))
POLICY_TABLE_PATH = os.path.join(HERE, "policy_table.json")
SURFACE_PATH = os.path.join(HERE, "..", "fixtures", "pyspin_surface.json")

TAG_ATTR = "_mct_guard_tag"
#: Return this from an execute hook to turn the command into a logged no-op.
SKIP = object()

#: GenApi interface classes QuickSpin members are instances of in the real PySpin
#: (not part of ``pyspin_surface.json``); patched when the module has them.
INTERFACE_CLASSES = ("IValue", "IInteger", "IFloat", "IBoolean", "IString", "IEnumeration", "IEnumEntry",
                     "ICommand", "IRegister", "CRegisterPtr")
COMMAND_CLASSES = ("CCommandPtr", "ICommand")
REGISTER_CLASSES = ("IRegister", "CRegisterPtr")
#: method -> log op.  ``FromString`` on a command class executes it.
WRITE_METHODS = {"SetValue": "write", "FromString": "write", "SetIntValue": "write_int", "Execute": "exec"}
#: QuickSpin struct properties -> nodemap kind.
STRUCT_PROPERTIES = {"TLDevice": "tl_device", "TLStream": "tl_stream", "TLInterface": "iface_tl",
                     "TLSystem": "system_tl"}
NODEMAP_GETTERS = {
    "CameraPtr": {"GetNodeMap": "camera", "GetTLDeviceNodeMap": "tl_device", "GetTLStreamNodeMap": "tl_stream"},
    "InterfacePtr": {"GetTLNodeMap": "iface_tl"},
    "SystemPtr": {"GetTLNodeMap": "system_tl"},
    "System": {"GetTLNodeMap": "system_tl"},
}
#: (class, method) -> the C function the policy table lists under ``calls``.
DENIED_CALLS = {
    ("CameraPtr", "DiscoverMaxPacketSize"): "spinCameraDiscoverMaxPacketSize",
    ("CameraPtr", "ForceIP"): "spinCameraForceIP",
    ("CameraPtr", "WritePort"): "spinCameraWritePort",
    ("CameraPtr", "RegisterEventHandler"): "spinCameraRegisterDeviceEventHandler",
    ("SystemPtr", "SendActionCommand"): "spinSystemSendActionCommand",
    ("System", "SendActionCommand"): "spinSystemSendActionCommand",
    ("SystemPtr", "RegisterEventHandler"): "spinSystemRegisterInterfaceEventHandler",
    ("System", "RegisterEventHandler"): "spinSystemRegisterInterfaceEventHandler",
    ("InterfacePtr", "SendActionCommand"): "spinInterfaceSendActionCommand",
    ("InterfacePtr", "RegisterEventHandler"): "spinInterfaceRegisterDeviceArrivalEventHandler",
}
INDEX_SELECTORS = ("GetByIndex", "__getitem__", "GetByDeviceID")
DISCOVERY = {"SystemPtr": ("GetCameras", "UpdateCameras"), "System": ("GetCameras", "UpdateCameras"),
             "InterfacePtr": ("GetCameras", "UpdateCameras")}


class GuardError(Exception):
    """The guard is misconfigured or cannot be installed."""


class GuardDenied(Exception):
    """The safety policy refused a PySpin operation.  Nothing reached the camera."""

    def __init__(self, message: str, entry: Optional[dict] = None):
        super().__init__(message)
        self.entry = entry or {}


# --------------------------------------------------------------------------------------
# The policy table (test-mode column of harness/policy_table.json)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    allow: bool
    rule: Optional[str]
    reason: str = ""
    #: The value to write instead (test-mode action-key remap), else ``None``.
    remapped: Optional[int] = None


def values_equal(allowed: Any, written: Any) -> bool:
    """Exact type and value, except that an integer matches a float of the same value."""
    if isinstance(allowed, bool) or isinstance(written, bool):
        return isinstance(allowed, bool) and isinstance(written, bool) and allowed == written
    numeric = (int, float)
    if isinstance(allowed, numeric) and isinstance(written, numeric):
        return allowed == written
    return type(allowed) is type(written) and allowed == written


class PolicyTable:
    """The shared safety-policy table, evaluated for test mode (default deny)."""

    CONDITIONS = ("in_scope", "holds_cameras", "allow_destructive", "expendable", "sacrificial_force_ip",
                  "ptp_window", "gpio", "activity:force_ip", "activity:reset_cameras", "activity:restore_defaults")

    def __init__(self, data: dict, source: str = "<memory>"):
        if data.get("schema") != "mct-safety-policy-table" or data.get("version") != 1:
            raise GuardError(f"{source}: not a version-1 mct-safety-policy-table")
        if data.get("default") != "deny":
            raise GuardError(f"{source}: the table default must be 'deny'")
        self.source = source
        #: table kind name -> the map name used in node-op logs (``iface_tl`` -> ``tl_interface``)
        self.map_names = dict(data["kinds"])
        self.remap = {key: int(value) for key, value in data["test_remap"].items()}
        self.init_rule = data["init"]
        self.discover_rule = data["discover"]
        self.calls = {call["name"]: call for call in data["calls"]}
        self.rules: dict = {}
        for rule in data["rules"]:
            if rule["kind"] not in self.map_names or rule["op"] not in ("write", "execute", "any"):
                raise GuardError(f"{source}: rule {rule.get('id')} has an unknown kind or op")
            for node in rule["nodes"]:
                if (rule["kind"], node) in self.rules:
                    raise GuardError(f"{source}: node {rule['kind']}.{node} is listed by two rules")
                self.rules[(rule["kind"], node)] = rule

    @classmethod
    def load(cls, path: str = POLICY_TABLE_PATH) -> "PolicyTable":
        with open(path, "r", encoding="utf-8") as handle:
            return cls(json.load(handle), source=path)

    def nodes(self, kind: str) -> list:
        return [node for (k, node) in self.rules if k == kind]

    @staticmethod
    def _column(column: Any, facts: dict, label: str, reason: str) -> Optional[str]:
        """Why the test column denies, or ``None`` if it allows."""
        if column == "allow":
            return None
        if column == "deny" or not isinstance(column, list):
            return f"{label} denies it in test mode: {reason}"
        for condition in column:
            if not facts.get(condition, False):  # an unknown condition never holds
                return f"{label} requires '{condition}' in test mode: {reason}"
        return None

    def decide(self, kind: str, node: str, op: str, value: Any, facts: dict) -> Verdict:
        """Decide a node ``write`` or ``execute`` (the Rust ``PolicyTable::decide``, test mode)."""
        rule = self.rules.get((kind, node))
        if rule is None:
            return Verdict(False, None, "not listed in policy.toml (default deny)")
        label = f"rule '{rule['id']}'"
        if rule["op"] not in ("any", op):
            return Verdict(False, rule["id"], f"{label} covers {rule['op']} only, not {op}")
        denied = self._column(rule["test"], facts, label, rule.get("reason", ""))
        if denied:
            return Verdict(False, rule["id"], denied)
        if op == "write":
            allowed = (rule.get("values") or {}).get("test")
            if allowed is not None and not any(values_equal(a, value) for a in allowed):
                return Verdict(False, rule["id"],
                               f"{label} allows only the value(s) {allowed} in test mode, not {value!r}")
            key = (rule.get("remap") or {}).get(node)
            if key is not None:
                return Verdict(True, rule["id"], remapped=self.remap[key])
        return Verdict(True, rule["id"])

    def decide_init(self, facts: dict) -> Verdict:
        denied = self._column(self.init_rule["test"], facts, "init", self.init_rule.get("reason", ""))
        return Verdict(not denied, "init", denied or "")

    def decide_call(self, function: str, facts: dict) -> Verdict:
        rule = self.calls.get(function)
        if rule is None:
            return Verdict(False, None, f"{function} is not listed in policy.toml (default deny)")
        denied = self._column(rule["test"], facts, f"call '{function}'", rule.get("reason", ""))
        return Verdict(not denied, function, denied or "")


# --------------------------------------------------------------------------------------
# Tags
# --------------------------------------------------------------------------------------


class Tag:
    """Where a PySpin object came from."""

    __slots__ = ("kind", "scope", "serial", "node")

    def __init__(self, kind: Optional[str], scope: str, serial: Optional[str], node: Optional[str] = None):
        self.kind, self.scope, self.serial, self.node = kind, scope, serial, node

    def with_node(self, node: Optional[str]) -> "Tag":
        return Tag(self.kind, self.scope, self.serial, node)

    def __repr__(self) -> str:
        return f"Tag({self.kind}, {self.scope}, {self.node})"


_SIDE_TABLE: dict = {}
_SIDE_LOCK = threading.Lock()


def set_tag(obj: Any, tag: Tag) -> None:
    """Attach ``tag`` to ``obj`` (an instance attribute, or a side table for objects that refuse one)."""
    try:
        object.__setattr__(obj, TAG_ATTR, tag)
    except (AttributeError, TypeError):
        with _SIDE_LOCK:
            _SIDE_TABLE[id(obj)] = (obj, tag)  # keeps obj alive so the id stays valid


def get_tag(obj: Any) -> Optional[Tag]:
    try:
        return object.__getattribute__(obj, TAG_ATTR)
    except (AttributeError, TypeError):
        entry = _SIDE_TABLE.get(id(obj))
        return entry[1] if entry is not None and entry[0] is obj else None


class TaggingStruct:
    """A QuickSpin struct (``TLDevice``, ``TLStream``, ``TLInterface``) whose members come out tagged."""

    __slots__ = ("_inner", "_tag")

    def __init__(self, inner: Any, tag: Tag):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_tag", tag)

    def __getattr__(self, name: str):
        member = getattr(object.__getattribute__(self, "_inner"), name)
        if not name.startswith("_") and not isinstance(member, (int, float, str, bytes, bool, type(None))):
            set_tag(member, object.__getattribute__(self, "_tag").with_node(name))
        return member

    def __setattr__(self, name: str, value: Any) -> None:
        raise GuardDenied(f"replacing the QuickSpin member '{name}' is not allowed")


# --------------------------------------------------------------------------------------
# The guard
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GuardConfig:
    """The test-mode grants (``ALLOCATION.yaml`` and the run's flags); everything defaults to nothing."""

    allowlist: frozenset = frozenset()
    expendable: frozenset = frozenset()
    sacrificial_force_ip: frozenset = frozenset()
    gpio: frozenset = frozenset()
    allow_destructive: bool = False
    #: JSON-lines audit log (H1's Python write log); ``None`` keeps it in memory only.
    log_path: Optional[str] = None

    def __post_init__(self):
        for name in ("allowlist", "expendable", "sacrificial_force_ip", "gpio"):
            object.__setattr__(self, name, frozenset(map(str, getattr(self, name))))
        for name in ("expendable", "sacrificial_force_ip", "gpio"):
            extra = sorted(getattr(self, name) - self.allowlist)
            if extra:
                raise GuardError(f"{name} grant for camera(s) {extra}, which are not in the allowlist")
        if any(not s or s.strip() != s for s in self.allowlist):
            raise GuardError("invalid serial in the allowlist")

    @classmethod
    def from_allocation(cls, allocation, allow_destructive: bool = False,
                        log_path: Optional[str] = None) -> "GuardConfig":
        """Grants from a parsed :class:`alloc.Allocation`."""
        return cls(allowlist=allocation.serials, expendable=allocation.expendable,
                   sacrificial_force_ip=allocation.sacrificial_force_ip, gpio=allocation.gpio_serials,
                   allow_destructive=allow_destructive, log_path=log_path)


_INSTALLED: dict = {}


def installed(module) -> Optional["Guard"]:
    """The guard installed on ``module``, if any."""
    return _INSTALLED.get(id(module))


def require_installed(module) -> "Guard":
    """Raise unless ``module`` is guarded (call from every harness module that uses PySpin)."""
    guard = installed(module)
    if guard is None:
        raise GuardError("pyspin_guard is not installed on this PySpin module; refusing to use it")
    return guard


def install(module, config: GuardConfig, table: Optional[PolicyTable] = None) -> "Guard":
    """Patch the PySpin classes of ``module`` in place and return the :class:`Guard`.

    Install before ``simple_pyspin`` or the recorder first calls into PySpin.
    Installing twice on one module is an error (uninstall first).
    """
    if id(module) in _INSTALLED:
        raise GuardError("pyspin_guard is already installed on this module")
    guard = Guard(module, config, table or PolicyTable.load())
    guard._install()
    _INSTALLED[id(module)] = guard
    return guard


class Guard:
    """The installed guard: policy state, audit log and hooks.  Create with :func:`install`."""

    def __init__(self, module, config: GuardConfig, table: PolicyTable):
        self.module = module
        self.config = config
        self.table = table
        #: Free-form label copied into every log entry ("configure", "start", "teardown", "restore", ...).
        self.phase = "setup"
        self.log: list = []
        self._lock = threading.RLock()
        self._tls = threading.local()
        self._held: set = set()
        self._handles: dict = {}
        self._ptp_window: Any = False
        self._pre_init: list = []
        self._post_init: list = []
        self._write_listeners: list = []
        self._execute_hooks: dict = {}
        self._originals: list = []
        self._failed: set = set()
        self._restoring = False
        #: If set, the phase label switches to this right after an allowed ``ActionCommand``.
        self.phase_after_action: Optional[str] = None
        self._log_file = None
        self._action_ns: Optional[int] = None
        self._first_frames: Optional[dict] = None
        self._get_by_index: Optional[Callable] = None
        #: scope -> the last value written to each interface action node (after the remap).
        self.action_state: dict = {}
        if config.log_path:
            os.makedirs(os.path.dirname(os.path.abspath(config.log_path)), exist_ok=True)
            self._log_file = open(config.log_path, "a", encoding="utf-8")  # noqa: SIM115 - closed in uninstall

    # -- configuration ------------------------------------------------------------------

    @property
    def held(self) -> frozenset:
        """Serials this process has ``Init``-ed and not yet ``DeInit``-ed."""
        return frozenset(self._held)

    def handle(self, serial: str):
        """The ``CameraPtr`` on which ``Init`` last succeeded for ``serial`` (``None`` once released)."""
        return self._handles.get(str(serial))

    def set_ptp_window(self, open_: Any) -> None:
        """The PTP gate: a bool, or a callable evaluated at every decision (plan §9.3)."""
        self._ptp_window = open_

    def add_pre_init(self, check: Callable[[str], None]) -> None:
        """``check(serial)`` runs before every ``Init``; raising refuses the ``Init``."""
        self._pre_init.append(check)

    def add_post_init(self, check: Callable[[str, Any], None]) -> None:
        """``check(serial, camera_handle)`` runs after ``Init``; raising triggers ``DeInit`` and re-raises."""
        self._post_init.append(check)

    def add_write_listener(self, listener: Callable[[Tag, str, Any, Any], None]) -> None:
        """``listener(tag, op, value, pointer)`` runs before every allowed write or command.

        A listener that raises makes the guard refuse the operation (the
        restore snapshot must exist before the write happens).
        """
        self._write_listeners.append(listener)

    def add_execute_hook(self, kind: str, node: str, hook: Callable[[Tag], Any]) -> None:
        """``hook(tag)`` runs before an allowed ``Execute`` of ``(kind, node)``.

        It may block (a barrier) and may return :data:`SKIP` to turn the
        command into a logged no-op.  Test-only; unused unless a harness adds one.
        """
        self._execute_hooks.setdefault((kind, node), []).append(hook)

    @contextlib.contextmanager
    def restore_scope(self):
        """Leave-as-found writes (plan §9.3): phase ``restore``, and camera action keys are written
        as given instead of being remapped, so a camera gets its found keys back.  Interface keys
        stay remapped; every other rule applies unchanged."""
        previous_phase, previous = self.phase, self._restoring
        self.phase, self._restoring = "restore", True
        try:
            yield self
        finally:
            self.phase, self._restoring = previous_phase, previous

    def facts(self, serial: Optional[str]) -> dict:
        """The condition facts for an operation on camera ``serial`` (``None``: interface or system)."""
        config = self.config
        window = self._ptp_window
        return {
            "in_scope": serial is not None and serial in config.allowlist,
            "holds_cameras": bool(self._held) and self._held <= config.allowlist,
            "allow_destructive": config.allow_destructive,
            "expendable": serial in config.expendable,
            "sacrificial_force_ip": serial in config.sacrificial_force_ip,
            "ptp_window": bool(window() if callable(window) else window),
            "gpio": serial in config.gpio,
        }

    # -- audit log ----------------------------------------------------------------------

    def _record(self, scope: str, op: str, decision: str, **fields) -> dict:
        entry = {"seq": 0, "t_ns": time.monotonic_ns(), "scope": scope, "op": op, "decision": decision,
                 "phase": self.phase, "thread": threading.get_ident()}
        entry.update({key: value for key, value in fields.items() if value is not None})
        with self._lock:
            entry["seq"] = len(self.log)
            self.log.append(entry)
            if self._log_file is not None:
                self._log_file.write(json.dumps(entry, default=repr) + "\n")
                self._log_file.flush()
        return entry

    def _deny(self, scope: str, op: str, what: str, reason: str, **fields) -> GuardDenied:
        entry = self._record(scope, op, "deny", reason=reason, **fields)
        return GuardDenied(f"pyspin_guard denied {what}: {reason}", entry)

    def write_log(self, serial: Optional[str] = None, phases: Optional[Iterable[str]] = None) -> list:
        """The node writes and commands that reached the SDK, in order (H1's write log).

        Each item is ``{"map", "node", "op", "value"}`` plus ``scope`` and
        ``phase``; ``value`` is the value written (after the remap), absent for
        commands.  ``serial`` selects one camera's sub-log.  An operation the
        SDK rejected (logged again with decision ``error``) is left out.
        """
        phases = set(phases) if phases is not None else None
        scope = f"cam:{serial}" if serial is not None else None
        out = []
        with self._lock:
            for entry in self.log:
                if entry["op"] not in ("write", "write_int", "exec") or entry["decision"] != "allow":
                    continue
                if entry["seq"] in self._failed or (scope and entry["scope"] != scope):
                    continue
                if phases is not None and entry["phase"] not in phases:
                    continue
                item = {key: entry[key] for key in ("scope", "map", "node", "op", "phase")}
                if "value" in entry:
                    item["value"] = entry["value"]
                out.append(item)
        return out

    # -- H3 hook ------------------------------------------------------------------------

    def enable_first_frame_latency(self) -> None:
        """Record, per camera, the first successful ``GetNextImage`` return after each ``ActionCommand``.

        Plan L-D H3(b): the host-side start metric, taken without touching
        the recorder source.  Off unless a harness calls this.
        """
        if self._first_frames is not None:
            return
        self._first_frames = {}
        guard = self
        cls = self._class("CameraPtr")

        def wrap(original):
            def GetNextImage(cam, *args, **kwargs):
                image = original(cam, *args, **kwargs)
                seen = guard._first_frames
                tag = get_tag(cam)
                serial = tag.serial if tag is not None else None
                if serial not in seen:
                    seen[serial] = time.monotonic_ns()
                return image
            return GetNextImage

        # The real PySpin.py defines GetNextImage on the _SWIG_CamPtr base of CameraPtr, not on
        # CameraPtr itself: patching vars(CameraPtr) alone silently did nothing on hardware and
        # the Python arm reported no first_frame_latency_ns (WP70 H3 stopped after pair 0).
        if not self._patch_in_mro(cls, "GetNextImage", wrap):
            self._first_frames = None
            raise GuardError("CameraPtr has no GetNextImage to hook for first_frame_latency_ns")

    def first_frame_latency_ns(self) -> dict:
        """``{serial: first GetNextImage return - ActionCommand execute}`` in ns, for the last start."""
        if self._first_frames is None or self._action_ns is None:
            return {}
        return {serial: t - self._action_ns for serial, t in dict(self._first_frames).items() if serial is not None}

    # -- read helpers (the between-runs watchdog and the found-state check use these) ---

    def read_node(self, nodemap, name: str) -> Any:
        """Read one node of a nodemap by name; ``None`` if it is absent or not readable."""
        module = self.module
        node = nodemap.GetNode(name)
        if node is None:
            return None
        pointers = {
            module.intfIInteger: module.CIntegerPtr, module.intfIFloat: module.CFloatPtr,
            module.intfIBoolean: module.CBooleanPtr, module.intfIString: module.CStringPtr,
            module.intfIEnumeration: module.CEnumerationPtr,
        }
        pointer_class = pointers.get(node.GetPrincipalInterfaceType())
        if pointer_class is None:
            return None
        pointer = pointer_class(node)
        if not module.IsReadable(pointer):
            return None
        return pointer.GetValue() if hasattr(pointer, "GetValue") else pointer.ToString()

    def enumerate_cameras(self, camera_list, nodes: Iterable[str] = ("DeviceAccessStatus", "GevDeviceIPAddress")
                          ) -> list:
        """Read-only enumeration of a ``CameraList``: one dict per camera from its TL-device nodemap.

        This is the only index-based access the guard performs; no handle
        leaves this function and nothing is ``Init``-ed or written.
        """
        rows = []
        for index in range(camera_list.GetSize()):
            camera = self._get_by_index(camera_list, index)
            try:
                nodemap = camera.GetTLDeviceNodeMap()
                row = {"index": index, "serial": self.read_node(nodemap, "DeviceSerialNumber")}
                for name in nodes:
                    row[name] = self.read_node(nodemap, name)
                rows.append(row)
            finally:
                del camera
        self._record("system", "enumerate", "allow", value=len(rows))
        return rows

    # -- installation -------------------------------------------------------------------

    def _class(self, name: str):
        cls = getattr(self.module, name, None)
        return cls if isinstance(cls, type) else None

    def _patch_method(self, cls, name: str, make_wrapper: Callable[[Callable], Callable]) -> bool:
        """Replace ``cls.__dict__[name]`` by ``make_wrapper(original)``; False if ``cls`` does not define it."""
        if cls is None or name not in vars(cls):
            return False
        original = vars(cls)[name]
        if getattr(original, "_mct_guard", None) is not None:
            return True
        wrapper = make_wrapper(original)
        wrapper._mct_guard = self
        wrapper.__name__ = getattr(original, "__name__", name)
        wrapper.__doc__ = getattr(original, "__doc__", None)
        self._originals.append((cls, name, original))
        setattr(cls, name, wrapper)
        return True

    def _patch_in_mro(self, cls, name: str, make_wrapper: Callable[[Callable], Callable]) -> bool:
        """Patch ``name`` on every class of ``cls``'s MRO that defines it (inherited methods included)."""
        if cls is None:
            return False
        done = False
        for klass in cls.__mro__:
            if klass is not object and name in vars(klass) and callable(vars(klass)[name]):
                done = self._patch_method(klass, name, make_wrapper) or done
        return done

    def _install(self) -> None:
        module = self.module
        try:
            with open(SURFACE_PATH, "r", encoding="utf-8") as handle:
                pointer_classes = list(json.load(handle)["pointer_classes"])
        except OSError as exc:
            raise GuardError(f"cannot read the PySpin surface {SURFACE_PATH}: {exc}") from exc
        missing = [name for name in pointer_classes + ["CameraPtr", "CameraList", "InterfacePtr", "INodeMap"]
                   if self._class(name) is None]
        if missing:
            raise GuardError(f"the module {getattr(module, '__name__', module)!r} lacks PySpin classes {missing}")
        try:
            self._install_node_layer(pointer_classes)
            self._install_nodemaps()
            self._install_quickspin()
            self._install_handles()
        except BaseException:
            self._restore_originals()
            raise
        self._record("system", "guard_installed", "allow",
                     value={"module": getattr(module, "__name__", "?"), "policy": self.table.source,
                            "allowlist": sorted(self.config.allowlist)})

    def _install_node_layer(self, pointer_classes: list) -> None:
        guard = self
        for class_name in list(pointer_classes) + [n for n in INTERFACE_CLASSES if self._class(n) is not None]:
            cls = self._class(class_name)
            methods = dict(WRITE_METHODS)
            if class_name in REGISTER_CLASSES:
                methods["Set"] = "write"
            for method, op in methods.items():
                self._patch_in_mro(cls, method, lambda original, m=method, o=op: guard._node_wrapper(original, m, o))
            if class_name in COMMAND_CLASSES:
                self._patch_method(cls, "__call__", lambda original: guard._node_wrapper(original, "Execute", "exec"))
            if class_name in pointer_classes:
                self._patch_in_mro(cls, "__init__", self._pointer_init_wrapper)

    @staticmethod
    def _pointer_init_wrapper(original):
        def __init__(pointer, *args, **kwargs):
            original(pointer, *args, **kwargs)
            source = args[0] if args else next(iter(kwargs.values()), None)
            tag = get_tag(source) if source is not None else None
            if tag is not None:
                set_tag(pointer, tag)
        return __init__

    def _node_wrapper(self, original, method: str, op: str):
        guard = self

        def guarded(pointer, *args, **kwargs):
            tls = guard._tls
            if getattr(tls, "depth", 0):
                # A nested call of an operation that was already checked (FromString -> Execute, ...).
                return original(pointer, *args, **kwargs)
            actual = "exec" if method == "FromString" and type(pointer).__name__ in COMMAND_CLASSES else op
            args = guard._check_node_op(pointer, method, actual, args, kwargs)
            if args is SKIP:
                return None
            entry = args[-1]
            tls.depth = 1
            try:
                return original(pointer, *args[:-1], **kwargs)
            except BaseException as exc:
                guard._failed.add(entry["seq"])
                guard._record(entry["scope"], entry["op"], "error", ref=entry["seq"], map=entry.get("map"),
                              node=entry.get("node"), error=str(exc))
                raise
            finally:
                tls.depth = 0

        return guarded

    def _node_name(self, pointer, tag: Tag) -> Optional[str]:
        if tag.node is None:
            for getter in ("GetName", "GetNode"):
                try:
                    found = getattr(pointer, getter)()
                    tag.node = found if isinstance(found, str) else found.GetName()
                    break
                except Exception:  # noqa: BLE001 - an unnamed node is denied below
                    continue
        return tag.node

    def _check_node_op(self, pointer, method: str, op: str, args: tuple, kwargs: dict):
        """Decide one write or command; returns the (possibly remapped) args plus the log entry."""
        tag = get_tag(pointer)
        policy_op = "execute" if op == "exec" else "write"
        if tag is None or tag.kind is None:
            raise self._deny("unknown", op, f"{type(pointer).__name__}.{method}",
                             "the node's provenance is unknown (it was not obtained through a guarded nodemap)")
        node = self._node_name(pointer, tag)
        map_name = self.table.map_names.get(tag.kind, tag.kind)
        what = f"{method} on {tag.scope} {map_name}.{node}"
        if node is None:
            raise self._deny(tag.scope, op, what, "the node's name could not be read", map=map_name)
        value = None
        if policy_op == "write":
            if not args and not kwargs:
                raise self._deny(tag.scope, op, what, "a write without a value", map=map_name, node=node)
            value = args[0] if args else next(iter(kwargs.values()))
        requested = _jsonable(value)
        if op == "write" and method == "FromString" and (kind_rule := self.table.rules.get((tag.kind, node))):
            # A generic pointer (CValuePtr) may hold a command node; FromString would execute it.
            if kind_rule["op"] == "execute":
                op, policy_op, value, requested = "exec", "execute", None, None
        verdict = self.table.decide(tag.kind, node, policy_op, value, self.facts(tag.serial))
        if not verdict.allow:
            raise self._deny(tag.scope, op, what, verdict.reason, map=map_name, node=node, value=requested,
                             rule=verdict.rule)
        if policy_op == "execute":
            for hook in self._execute_hooks.get((tag.kind, node), ()):
                if hook(tag) is SKIP:
                    self._record(tag.scope, op, "noop", map=map_name, node=node, rule=verdict.rule)
                    return SKIP
        for listener in self._write_listeners:
            try:
                listener(tag, op, value, pointer)
            except Exception as exc:  # noqa: BLE001
                raise self._deny(tag.scope, op, what, f"pre-write listener failed: {exc}", map=map_name, node=node,
                                 value=requested, rule=verdict.rule) from exc
        written = value
        remapped = verdict.remapped is not None and not (self._restoring and tag.kind == "camera")
        if remapped:
            written = verdict.remapped
            args = (written,) + tuple(args[1:]) if args else args
            if not args:
                kwargs[next(iter(kwargs))] = written
        fields = {"map": map_name, "node": node, "rule": verdict.rule}
        if policy_op == "write":
            fields["value"] = _jsonable(written)
            if remapped:
                fields["requested"] = requested
        entry = self._record(tag.scope, op, "allow", **fields)
        if tag.kind == "iface_tl":
            if policy_op == "write":
                self.action_state.setdefault(tag.scope, {})[node] = written
            elif node == "ActionCommand":
                self._action_ns = entry["t_ns"]
                if self._first_frames is not None:
                    self._first_frames = {}
                if self.phase_after_action:
                    self.phase = self.phase_after_action
        return tuple(args) + (entry,)

    def _install_nodemaps(self) -> None:
        def getter(original, kind):
            def get_nodemap(owner, *args, **kwargs):
                nodemap = original(owner, *args, **kwargs)
                tag = get_tag(owner)
                if nodemap is not None:
                    set_tag(nodemap, Tag(kind, tag.scope if tag else _default_scope(kind),
                                         tag.serial if tag else None))
                return nodemap
            return get_nodemap

        for class_name, getters in NODEMAP_GETTERS.items():
            for method, kind in getters.items():
                self._patch_in_mro(self._class(class_name), method, lambda o, k=kind: getter(o, k))

        def get_node(original):
            def GetNode(nodemap, name, *args, **kwargs):
                node = original(nodemap, name, *args, **kwargs)
                tag = get_tag(nodemap)
                if node is not None and tag is not None:
                    set_tag(node, tag.with_node(str(name)))
                return node
            return GetNode

        def get_nodes(original):
            def GetNodes(nodemap, *args, **kwargs):
                nodes = original(nodemap, *args, **kwargs)
                tag = get_tag(nodemap)
                if tag is not None:
                    for node in nodes:
                        set_tag(node, tag.with_node(None))
                return nodes
            return GetNodes

        base = self._class("INodeMap")
        for cls in {base} | {c for c in vars(self.module).values() if isinstance(c, type) and issubclass(c, base)}:
            self._patch_method(cls, "GetNode", get_node)
            self._patch_method(cls, "GetNodes", get_nodes)

    def _install_quickspin(self) -> None:
        """Tag QuickSpin members: struct properties everywhere, node properties on ``CameraPtr``."""

        def owner_tag(owner, kind: str) -> Tag:
            tag = get_tag(owner)
            return Tag(kind, tag.scope if tag else _default_scope(kind), tag.serial if tag else None)

        def struct_property(original: property, kind: str) -> property:
            def fget(owner):
                return TaggingStruct(original.fget(owner), owner_tag(owner, kind))
            return property(fget, _refuse_set, doc=original.__doc__)

        def node_property(original: property, name: str) -> property:
            def fget(owner):
                member = original.fget(owner)
                if not isinstance(member, (int, float, str, bytes, bool, type(None))):
                    set_tag(member, owner_tag(owner, "camera").with_node(name))
                return member
            return property(fget, _refuse_set, doc=original.__doc__)

        for class_name in ("CameraPtr", "InterfacePtr", "SystemPtr", "System"):
            cls = self._class(class_name)
            for klass in (cls.__mro__ if cls else ()):
                for name, member in list(vars(klass).items()):
                    if not isinstance(member, property) or name.startswith("_") or name == "thisown":
                        continue
                    if getattr(member.fget, "_mct_guard", None) is not None:
                        continue
                    if name in STRUCT_PROPERTIES:
                        replacement = struct_property(member, STRUCT_PROPERTIES[name])
                    elif class_name == "CameraPtr":
                        replacement = node_property(member, name)
                    else:
                        continue
                    replacement.fget._mct_guard = self
                    self._originals.append((klass, name, member))
                    setattr(klass, name, replacement)

        def dynamic_members(original):
            def __getattr__(owner, name):
                member = original(owner, name)
                if not name.startswith("_") and not isinstance(member, (int, float, str, bytes, bool, type(None))):
                    set_tag(member, owner_tag(owner, "camera").with_node(name))
                return member
            return __getattr__

        self._patch_in_mro(self._class("CameraPtr"), "__getattr__", dynamic_members)

    def _install_handles(self) -> None:
        guard = self
        camera_list = self._class("CameraList")
        self._get_by_index = vars(camera_list).get("GetByIndex") or camera_list.GetByIndex

        def index_refused(method):
            def wrap(original):
                def refused(camera_list_, *args, **_kwargs):
                    raise guard._deny("system", method, f"CameraList.{method}",
                                      "index-based camera selection is forbidden on hardware; use GetBySerial "
                                      "with an allowlisted serial", args=_jsonable(list(args)))
                return refused
            return wrap

        for method in INDEX_SELECTORS:
            self._patch_in_mro(camera_list, method, index_refused(method))

        def get_by_serial(original):
            def GetBySerial(camera_list_, serial, *args, **kwargs):
                serial = str(serial)
                if serial not in guard.config.allowlist:
                    raise guard._deny(f"cam:{serial}", "GetBySerial", f"CameraList.GetBySerial({serial!r})",
                                      "the serial is not in MCT_HW_ALLOWLIST")
                camera = original(camera_list_, serial, *args, **kwargs)
                set_tag(camera, Tag(None, f"cam:{serial}", serial))
                guard._record(f"cam:{serial}", "GetBySerial", "allow")
                return camera
            return GetBySerial

        self._patch_in_mro(camera_list, "GetBySerial", get_by_serial)

        def init(original):
            def Init(camera, *args, **kwargs):
                tag = get_tag(camera)
                serial = tag.serial if tag is not None else None
                scope = f"cam:{serial}" if serial else "cam:?"
                if serial is None:
                    raise guard._deny(scope, "Init", "CameraPtr.Init",
                                      "the handle was not obtained through GetBySerial")
                verdict = guard.table.decide_init(guard.facts(serial))
                if not verdict.allow:
                    raise guard._deny(scope, "Init", f"Init of camera {serial}", verdict.reason)
                for check in guard._pre_init:
                    try:
                        check(serial)
                    except Exception as exc:
                        guard._record(scope, "Init", "deny", reason=f"pre-Init gate: {exc}")
                        raise
                original(camera, *args, **kwargs)
                with guard._lock:
                    guard._held.add(serial)
                    guard._handles[serial] = camera
                guard._record(scope, "Init", "allow")
                for check in guard._post_init:
                    try:
                        check(serial, camera)
                    except Exception as exc:
                        guard._record(scope, "Init", "deny", reason=f"found-state check: {exc}")
                        try:
                            camera.DeInit()
                        except Exception as deinit_exc:  # noqa: BLE001
                            guard._record(scope, "DeInit", "allow", error=str(deinit_exc))
                        raise
            return Init

        def deinit(original):
            def DeInit(camera, *args, **kwargs):
                tag = get_tag(camera)
                serial = tag.serial if tag is not None else None
                try:
                    return original(camera, *args, **kwargs)
                finally:
                    with guard._lock:
                        guard._held.discard(serial)
                        guard._handles.pop(serial, None)
                    guard._record(f"cam:{serial}" if serial else "cam:?", "DeInit", "allow")
            return DeInit

        camera_ptr = self._class("CameraPtr")
        if not self._patch_in_mro(camera_ptr, "Init", init) or not self._patch_in_mro(camera_ptr, "DeInit", deinit):
            raise GuardError("CameraPtr has no Init/DeInit to guard")

        def stream_marker(method):
            # Not policy-checked (streaming is host-directed); logged so that a write log can be
            # split into configure / start / teardown at the stream boundaries.
            def wrap(original):
                def marked(camera, *args, **kwargs):
                    tag = get_tag(camera)
                    guard._record(tag.scope if tag else "cam:?", method, "allow")
                    return original(camera, *args, **kwargs)
                return marked
            return wrap

        for method in ("BeginAcquisition", "EndAcquisition"):
            self._patch_in_mro(camera_ptr, method, stream_marker(method))

        def denied_call(class_name, method, function):
            def wrap(original):
                def refused(owner, *_args, **_kwargs):
                    tag = get_tag(owner)
                    verdict = guard.table.decide_call(function, guard.facts(tag.serial if tag else None))
                    if verdict.allow:  # no call is allowed by today's table; stay default-deny if one ever is
                        verdict = Verdict(False, function, f"{function} is not supported by the Python guard")
                    raise guard._deny(tag.scope if tag else "system", "call", f"{class_name}.{method}",
                                      verdict.reason, node=function)
                return refused
            return wrap

        for (class_name, method), function in DENIED_CALLS.items():
            self._patch_in_mro(self._class(class_name), method, denied_call(class_name, method, function))

        def discovery(class_name, method):
            def wrap(original):
                def discover(owner, *args, **kwargs):
                    tag = get_tag(owner)
                    guard._record(tag.scope if tag else "system", "discover", "allow",
                                  args={"call": f"{class_name}.{method}", "args": _jsonable(list(args)),
                                        "kwargs": _jsonable(kwargs)})
                    return original(owner, *args, **kwargs)
                return discover
            return wrap

        for class_name, methods in DISCOVERY.items():
            for method in methods:
                self._patch_in_mro(self._class(class_name), method, discovery(class_name, method))

        def get_interfaces(original):
            def GetInterfaces(system, *args, **kwargs):
                from rust_acquisition.harness import iface_proxy

                return iface_proxy.InterfaceListProxy(original(system, *args, **kwargs), guard)
            return GetInterfaces

        patched = [self._patch_in_mro(self._class(name), "GetInterfaces", get_interfaces)
                   for name in ("SystemPtr", "System")]
        if not any(patched):
            raise GuardError("neither SystemPtr nor System has GetInterfaces to proxy")

    def _restore_originals(self) -> None:
        while self._originals:
            cls, name, original = self._originals.pop()
            setattr(cls, name, original)

    def uninstall(self) -> None:
        """Remove every patch (tests; a hardware process keeps the guard for its lifetime)."""
        self._restore_originals()
        _INSTALLED.pop(id(self.module), None)
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None


def _refuse_set(_owner, _value) -> None:
    raise GuardDenied("replacing a QuickSpin member is not allowed")


def _default_scope(kind: str) -> str:
    return {"iface_tl": "iface:?", "system_tl": "system"}.get(kind, "cam:?")


def _jsonable(value: Any) -> Any:
    if isinstance(value, (bool, int, float, str, type(None))):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return repr(value)


# --------------------------------------------------------------------------------------
# The counting double (generated from fixtures/pyspin_surface.json)
# --------------------------------------------------------------------------------------


#: Command nodes among the rules whose op is "any" (denied everywhere), so that the double's
#: QuickSpin members offer ``Execute`` for them as the real ones do.
_DOUBLE_COMMANDS = frozenset({"DeviceReset", "GevDeviceForceIP", "GevDeviceAutoForceIP", "DeviceUnlock",
                              "DeviceUpdateList", "GevDeviceDiscoverMaximumPacketSize", "FactoryReset",
                              "TimestampReset"})


def load_surface(path: str = SURFACE_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def build_counting_double(surface: dict, table: PolicyTable, serials: Iterable[str] = ("24000001", "24000002"),
                          quickspin: str = "pointer") -> types.ModuleType:
    """A PySpin stand-in whose classes and method sets come from ``pyspin_surface.json``.

    Every class of the surface exists with every method the real ``PySpin.py``
    defines for it (and the same base-class names).  Each method counts its
    calls in ``module.calls[(class, method)]``; the methods that would reach a
    device also append to ``module.device_ops`` - the list a test inspects to
    prove that a denied operation reached nothing and an allowed one arrived
    once, with the value it arrived with.

    Nodemaps contain every node the policy table lists for their kind; any
    pointer class accepts any node, so every write method can be aimed at every
    node.  ``quickspin="pointer"`` hands out ``C*Ptr`` objects for QuickSpin
    members (as ``fake_pyspin`` does); ``"interface"`` hands out ``I*``
    interface objects through real ``property`` objects on the ``_SWIG_CamPtr``
    base, as the real ``PySpin.py`` does.
    """
    if quickspin not in ("pointer", "interface"):
        raise ValueError(quickspin)
    module = types.ModuleType(f"counting_pyspin_{quickspin}")
    module.__mct_counting_double__ = True
    module.calls = {}
    module.device_ops = []
    for index, name in enumerate(n for n, present in surface["constants"].items() if present):
        setattr(module, name, Exception if name == "SpinnakerException" else index)
    for name in surface["module_functions"]:
        setattr(module, name, lambda node: True)

    def count(class_name: str, method: str) -> None:
        module.calls[(class_name, method)] = module.calls.get((class_name, method), 0) + 1

    def device(owner, op: str, *value) -> None:
        module.device_ops.append({"scope": owner.scope, "map": owner.kind, "node": owner.name, "op": op,
                                 **({"value": value[0]} if value else {})})

    class _Node:
        """A GenICam node of the double: (scope, nodemap kind, name)."""

        def __init__(self, scope: str, kind: str, name: str):
            self.scope, self.kind, self.name = scope, kind, name

        def GetName(self) -> str:
            return self.name

        def GetPrincipalInterfaceType(self) -> int:
            return module.intfIInteger

    def stub(class_name: str, method: str):
        def call(self, *args, **kwargs):
            count(class_name, method)
        call.__name__ = method
        return call

    def node_method(class_name: str, method: str):
        def call(self, *args, **kwargs):
            count(class_name, method)
            target = self._node
            if method in ("SetValue", "FromString"):
                device(target, "write", args[0] if args else next(iter(kwargs.values())))
            elif method == "SetIntValue":
                device(target, "write_int", args[0] if args else next(iter(kwargs.values())))
            elif method == "Execute" or (method == "__call__" and class_name in COMMAND_CLASSES):
                device(target, "exec")
            elif method == "GetName":
                return target.name
            elif method == "GetNode":
                return target
            elif method == "GetValue":
                return 0
            elif method == "ToString":
                return "0"
        call.__name__ = method
        return call

    def pointer_class(class_name: str, methods: Iterable[str], bases: tuple):
        def __init__(self, node=None):
            self._node = getattr(node, "_node", node)
        body = {method: node_method(class_name, method) for method in methods}
        body["__init__"] = __init__
        return type(class_name, bases, body)

    def base_classes(spec: dict) -> tuple:
        bases = []
        for base in spec.get("bases", []):
            if not hasattr(module, base):
                setattr(module, base, type(base, (object,), {}))
            bases.append(getattr(module, base))
        return tuple(bases) or (object,)

    for class_name, spec in surface["pointer_classes"].items():
        setattr(module, class_name, pointer_class(class_name, spec["methods"], base_classes(spec)))
    interface_methods = {
        "IInteger": ("SetValue", "GetValue", "FromString", "ToString", "GetName"),
        "IEnumeration": ("SetIntValue", "FromString", "ToString", "GetName"),
        "ICommand": ("Execute", "FromString", "__call__", "GetName"),
    }
    if quickspin == "interface":
        for class_name, methods in interface_methods.items():
            setattr(module, class_name, pointer_class(class_name, methods, (object,)))

    def member(node: _Node, rule: Optional[dict]):
        """The object a QuickSpin access hands out for ``node``."""
        is_command = (rule is not None and rule["op"] == "execute") or node.name in _DOUBLE_COMMANDS
        if quickspin == "interface":
            return (module.ICommand if is_command else module.IInteger)(node)
        return (module.CCommandPtr if is_command else module.CIntegerPtr)(node)

    class _Struct:
        def __init__(self, scope: str, kind: str):
            self._scope, self._kind = scope, kind

        def __getattr__(self, name: str):
            if name.startswith("_") or (self._kind, name) not in table.rules:
                raise AttributeError(name)
            return member(_Node(self._scope, self._kind, name), table.rules[(self._kind, name)])

    def nodemap_class(spec: dict):
        def __init__(self, scope: str, kind: str):
            self.scope, self.kind = scope, kind

        def GetNode(self, name):
            count("INodeMap", "GetNode")
            return _Node(self.scope, self.kind, name) if (self.kind, name) in table.rules else None

        def GetNodes(self):
            count("INodeMap", "GetNodes")
            return [_Node(self.scope, self.kind, name) for name in table.nodes(self.kind)]

        body = {method: stub("INodeMap", method) for method in spec["methods"]}
        body.update(__init__=__init__, GetNode=GetNode, GetNodes=GetNodes)
        return type("INodeMap", base_classes(spec), body)

    classes = surface["classes"]
    module.INodeMap = nodemap_class(classes["INodeMap"])

    def handle_class(class_name: str, overrides: dict, extra_bases: tuple = ()):
        spec = classes[class_name]
        body = {method: stub(class_name, method) for method in spec["methods"]}
        body.update(overrides)
        return type(class_name, extra_bases or base_classes(spec), body)

    # -- cameras ---------------------------------------------------------------------------
    def cam_init(self, serial=None):
        self.serial = serial
        self.initialized = False

    def cam_method(method: str, effect: Optional[Callable] = None):
        def call(self, *args, **kwargs):
            count("CameraPtr", method)
            module.device_ops.append({"scope": f"cam:{self.serial}", "op": method})
            return effect(self) if effect else None
        call.__name__ = method
        return call

    camera_overrides = {
        "__init__": cam_init,
        "IsValid": lambda self: self.serial is not None,
        "IsInitialized": lambda self: self.initialized,
        "Init": cam_method("Init", lambda self: setattr(self, "initialized", True)),
        "DeInit": cam_method("DeInit", lambda self: setattr(self, "initialized", False)),
        "GetNextImage": cam_method("GetNextImage", lambda self: object()),
        "GetNodeMap": lambda self: module.INodeMap(f"cam:{self.serial}", "camera"),
        "GetTLDeviceNodeMap": lambda self: module.INodeMap(f"cam:{self.serial}", "tl_device"),
        "GetTLStreamNodeMap": lambda self: module.INodeMap(f"cam:{self.serial}", "tl_stream"),
        "TLDevice": property(lambda self: _Struct(f"cam:{self.serial}", "tl_device")),
        "TLStream": property(lambda self: _Struct(f"cam:{self.serial}", "tl_stream")),
    }
    for method in ("DiscoverMaxPacketSize", "ForceIP", "WritePort", "RegisterEventHandler"):
        camera_overrides[method] = cam_method(method)
    camera_bases = base_classes(classes["CameraPtr"])
    if quickspin == "interface":
        # The real PySpin.py defines one property per QuickSpin member on the _SWIG_CamPtr base.
        swig_base = camera_bases[0]
        for name in table.nodes("camera"):
            def fget(self, _name=name):
                return member(_Node(f"cam:{self.serial}", "camera", _name), table.rules[("camera", _name)])
            setattr(swig_base, name, property(fget, lambda self, value: None))
    else:
        def cam_getattr(self, name):
            if name.startswith("_") or ("camera", name) not in table.rules:
                raise AttributeError(name)
            return member(_Node(f"cam:{self.serial}", "camera", name), table.rules[("camera", name)])
        camera_overrides["__getattr__"] = cam_getattr
    module.CameraPtr = handle_class("CameraPtr", camera_overrides, camera_bases)

    def list_class(class_name: str, make_item: Callable):
        def __init__(self, items=()):
            self._items = list(items)

        def get_by_index(self, index):
            count(class_name, "GetByIndex")
            return make_item(self._items[index])

        def getitem(self, index):
            count(class_name, "__getitem__")
            if not 0 <= index < len(self._items):
                raise IndexError(index)
            return make_item(self._items[index])

        overrides = {"__init__": __init__, "GetSize": lambda self: len(self._items),
                     "__len__": lambda self: len(self._items), "GetByIndex": get_by_index, "__getitem__": getitem,
                     "Clear": lambda self: self._items.clear()}
        if class_name == "CameraList":
            def get_by_serial(self, serial):
                count(class_name, "GetBySerial")
                return module.CameraPtr(serial if serial in self._items else None)
            overrides["GetBySerial"] = get_by_serial
            overrides["GetByDeviceID"] = lambda self, device_id: module.CameraPtr(None)
        return handle_class(class_name, overrides)

    module.CameraList = list_class("CameraList", lambda serial: module.CameraPtr(serial))
    serials = [str(s) for s in serials]

    # -- interfaces and the system ---------------------------------------------------------
    def iface_init(self, index=0):
        self.index = index

    def owner_method(class_name: str, method: str):
        def call(self, *args, **kwargs):
            count(class_name, method)
            module.device_ops.append({"scope": class_name, "op": method})
        return call

    module.InterfacePtr = handle_class("InterfacePtr", {
        "__init__": iface_init,
        "IsValid": lambda self: True,
        "GetCameras": lambda self, *a, **k: module.CameraList(serials),
        "UpdateCameras": lambda self, *a, **k: False,
        "IsCameraInUse": lambda self: False,
        "GetTLNodeMap": lambda self: module.INodeMap(f"iface:{self.index}", "iface_tl"),
        "TLInterface": property(lambda self: _Struct(f"iface:{self.index}", "iface_tl")),
        "SendActionCommand": owner_method("InterfacePtr", "SendActionCommand"),
        "RegisterEventHandler": owner_method("InterfacePtr", "RegisterEventHandler"),
    })
    module.InterfaceList = list_class("InterfaceList", lambda index: module.InterfacePtr(index))
    system_overrides = {
        "GetInterfaces": lambda self, *a, **k: module.InterfaceList([0]),
        "GetCameras": lambda self, *a, **k: module.CameraList(serials),
        "GetTLNodeMap": lambda self: module.INodeMap("system", "system_tl"),
        "SendActionCommand": owner_method("SystemPtr", "SendActionCommand"),
        "RegisterEventHandler": owner_method("SystemPtr", "RegisterEventHandler"),
    }
    module.SystemPtr = handle_class("SystemPtr", dict(system_overrides))
    module.System = handle_class("System", dict(system_overrides, GetInstance=staticmethod(lambda: module.SystemPtr())))
    for class_name in classes:
        if not hasattr(module, class_name):
            setattr(module, class_name, handle_class(class_name, {}))
    return module


# --------------------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------------------

_A, _B, _OUTSIDER = "24000001", "24000002", "24009999"
#: Which pointer classes offer which write method (from the surface's capability lists).
_WRITE_CAPS = ("SetValue", "FromString", "SetIntValue", "Execute")


class _Rig:
    """A counting double with the guard installed (test helper; use as a context manager)."""

    def __init__(self, quickspin: str = "pointer", **config):
        self.table = PolicyTable.load()
        self.surface = load_surface()
        self.module = build_counting_double(self.surface, self.table, serials=(_A, _B, _OUTSIDER),
                                            quickspin=quickspin)
        config.setdefault("allowlist", {_A, _B})
        self.guard = install(self.module, GuardConfig(**config), self.table)

    def __enter__(self) -> "_Rig":
        return self

    def __exit__(self, *_exc) -> None:
        self.guard.uninstall()

    def camera(self, serial: str = _A, init: bool = True):
        camera = self.module.System.GetInstance().GetCameras().GetBySerial(serial)
        if init:
            camera.Init()
        return camera

    def interface(self):
        return self.module.System.GetInstance().GetInterfaces().GetByIndex(0)

    def nodemap(self, kind: str, camera=None):
        if kind == "iface_tl":
            return self.interface().GetTLNodeMap()
        if kind == "system_tl":
            return self.module.System.GetInstance().GetTLNodeMap()
        camera = camera or self.camera()
        return {"camera": camera.GetNodeMap, "tl_device": camera.GetTLDeviceNodeMap,
                "tl_stream": camera.GetTLStreamNodeMap}[kind]()

    def pointer_classes_with(self, method: str) -> list:
        return [name for name, spec in self.surface["pointer_classes"].items() if method in spec["methods"]]

    def writes(self) -> list:
        return [op for op in self.module.device_ops if op["op"] in ("write", "write_int", "exec")]


def _call(pointer, method: str, value: Any = 1):
    return pointer.Execute() if method == "Execute" else getattr(pointer, method)(value)


def _expect(rule: dict, method: str, class_name: str) -> bool:
    """Whether the test-mode policy allows ``method`` on a node of ``rule`` for an in-scope camera
    with no grants (no GPIO, no PTP window, not destructive) - computed from the table's text."""
    op = "execute" if method == "Execute" else "write"
    if method == "FromString" and (rule["op"] == "execute" or class_name in COMMAND_CLASSES):
        op = "execute"  # FromString on a command node, or through a command pointer, executes
    if rule["op"] != op:
        return False
    column = rule["test"]
    if column == "allow":
        return True
    if column == "deny":
        return False
    return set(column) <= {"in_scope", "holds_cameras"}


def test_double_is_generated_from_the_surface_with_every_method():
    table, surface = PolicyTable.load(), load_surface()
    for style in ("pointer", "interface"):
        module = build_counting_double(surface, table, quickspin=style)
        for name, spec in {**surface["pointer_classes"], **surface["classes"]}.items():
            cls = getattr(module, name)
            missing = [m for m in spec["methods"] if not callable(getattr(cls, m, None))]
            assert not missing, f"{name} lacks {missing}"
            assert [b.__name__ for b in cls.__bases__ if b is not object] == spec["bases"], name
        # Without the guard the double lets everything through (so the trips below are the guard's doing).
        camera = module.System.GetInstance().GetCameras().GetByIndex(0)
        camera.Init()
        module.CCommandPtr(camera.GetNodeMap().GetNode("DeviceReset")).Execute()
        camera.DeviceReset.Execute()
        assert [op["op"] for op in module.device_ops] == ["Init", "exec", "exec"]


def test_policy_table_matches_the_rust_decision_rules():
    table = PolicyTable.load()
    assert table.map_names == {"camera": "camera", "tl_device": "tl_device", "tl_stream": "tl_stream",
                               "iface_tl": "tl_interface", "system_tl": "tl_system"}
    assert table.remap == {"device_key": 0x4D435452, "group_key": 0x5254, "group_mask": 0x80000000}
    scoped = {"in_scope": True}
    assert table.decide("camera", "NoSuchNode", "write", 1, scoped) == Verdict(
        False, None, "not listed in policy.toml (default deny)")
    assert table.decide("camera", "ExposureTime", "write", 15000.0, scoped).allow
    assert not table.decide("camera", "ExposureTime", "write", 15000.0, {}).allow
    assert "covers write only" in table.decide("camera", "ExposureTime", "execute", None, scoped).reason
    assert "covers execute only" in table.decide("camera", "TimestampLatch", "write", 1, scoped).reason
    # Value lists: exact type, except int == integral float.
    for value, ok in ((9000, True), (9000.0, True), (1500, False), ("9000", False), (True, False)):
        assert table.decide("camera", "GevSCPSPacketSize", "write", value, scoped).allow is ok, value
    assert values_equal(True, True) and not values_equal(True, 1) and not values_equal(1, True)
    # Conditions: every one must hold; an unknown condition never holds.
    ptp = {"in_scope": True, "ptp_window": True}
    assert "requires 'ptp_window'" in table.decide("camera", "GevIEEE1588", "write", True, scoped).reason
    assert table.decide("camera", "GevIEEE1588", "write", True, ptp).allow
    table.rules[("camera", "GevSCPD")] = dict(table.rules[("camera", "GevSCPD")], test=["in_scope", "brand_new"])
    assert "requires 'brand_new'" in table.decide("camera", "GevSCPD", "write", 1, scoped).reason
    # Remap: test-mode action keys, on the camera and on the interface.
    assert table.decide("camera", "ActionGroupMask", "write", 1, scoped).remapped == 0x80000000
    assert table.decide("iface_tl", "GevActionDeviceKey", "write", 0, {}).remapped == 0x4D435452
    assert table.decide("iface_tl", "GevActionTime", "write", 5, {}).remapped is None
    assert not table.decide("iface_tl", "ActionCommand", "execute", None, {}).allow
    assert table.decide("iface_tl", "ActionCommand", "execute", None, {"holds_cameras": True}).allow
    assert not table.decide_call("spinCameraDiscoverMaxPacketSize", scoped).allow
    assert not table.decide_call("spinSomethingNew", scoped).allow
    assert table.decide_init(scoped).allow and not table.decide_init({}).allow
    import pytest

    with pytest.raises(GuardError, match="default must be 'deny'"):
        PolicyTable({"schema": "mct-safety-policy-table", "version": 1, "default": "allow"})


def test_every_node_and_write_method_through_node_pointers():
    """Every (kind, node) of the table x every write method x every pointer class that has it,
    reached through GetNode: forbidden paths raise and reach nothing; allowed paths arrive once
    and are logged."""
    import pytest

    with _Rig() as rig:
        camera = rig.camera()
        maps = {kind: rig.nodemap(kind, camera) for kind in rig.table.map_names}
        allowed = denied = 0
        for (kind, node), rule in rig.table.rules.items():
            for method in _WRITE_CAPS:
                for class_name in rig.pointer_classes_with(method):
                    pointer = getattr(rig.module, class_name)(maps[kind].GetNode(node))
                    before, logged = len(rig.module.device_ops), len(rig.guard.log)
                    expect = _expect(rule, method, class_name)
                    value = 1
                    if expect and rule.get("values"):
                        value = rule["values"]["test"][0]
                        if method == "FromString":  # FromString carries text, which is not the listed integer
                            value, expect = str(value), False
                    if expect:
                        _call(pointer, method, value)
                        allowed += 1
                        assert len(rig.module.device_ops) == before + 1, (kind, node, method, class_name)
                        entry = rig.guard.log[-1]
                        assert entry["decision"] == "allow" and entry["node"] == node and entry["rule"] == rule["id"]
                        assert entry["map"] == rig.table.map_names[kind]
                    else:
                        with pytest.raises(GuardDenied):
                            _call(pointer, method, value)
                        denied += 1
                        assert len(rig.module.device_ops) == before, f"{kind}.{node} {method} reached the device"
                        assert rig.guard.log[-1]["decision"] == "deny" and len(rig.guard.log) == logged + 1
        assert allowed > 100 and denied > 10000, (allowed, denied)


def test_nodes_from_getnodes_are_guarded_like_simple_pyspin_uses_them():
    import pytest

    with _Rig() as rig:
        camera = rig.camera()
        nodes = {node.GetName(): node for node in camera.GetNodeMap().GetNodes()}
        assert len(nodes) == len(rig.table.nodes("camera"))
        rig.module.CIntegerPtr(nodes["GevSCPD"]).SetValue(25000)
        rig.module.CEnumerationPtr(nodes["TriggerMode"]).FromString("Off")
        rig.module.CCommandPtr(nodes["TimestampLatch"]).Execute()
        assert rig.guard.write_log(_A) == [
            {"scope": f"cam:{_A}", "map": "camera", "node": "GevSCPD", "op": "write", "phase": "setup",
             "value": 25000},
            {"scope": f"cam:{_A}", "map": "camera", "node": "TriggerMode", "op": "write", "phase": "setup",
             "value": "Off"},
            {"scope": f"cam:{_A}", "map": "camera", "node": "TimestampLatch", "op": "exec", "phase": "setup"},
        ]
        for name, cls, method in (("DeviceReset", "CCommandPtr", "Execute"), ("PixelFormat", "CEnumerationPtr",
                                  "FromString"), ("AcquisitionFrameRate", "CFloatPtr", "SetValue"),
                                  ("DeviceLinkThroughputLimit", "CIntegerPtr", "SetValue")):
            with pytest.raises(GuardDenied):
                _call(getattr(rig.module, cls)(nodes[name]), method)
        # A pointer made from a pointer keeps the tag; a command through FromString or () is an execute.
        copy_ = rig.module.CCommandPtr(rig.module.CCommandPtr(nodes["DeviceReset"]))
        for attempt in (lambda: copy_.FromString("1"), copy_, lambda: rig.module.CValuePtr(nodes["DeviceReset"])
                        .FromString("1")):
            with pytest.raises(GuardDenied):
                attempt()
        assert len(rig.writes()) == 3


def test_userset_paths_through_getnode_raise():
    """restore_camera_defaults goes through nodemap.GetNode("UserSetSelector"/"UserSetLoad")."""
    import pytest

    with _Rig() as rig:
        nodemap = rig.camera().GetNodeMap()
        selector = rig.module.CEnumerationPtr(nodemap.GetNode("UserSetSelector"))
        for attempt in (lambda: selector.FromString("Default"), lambda: selector.SetIntValue(0),
                        lambda: rig.module.CCommandPtr(nodemap.GetNode("UserSetLoad")).Execute(),
                        lambda: rig.module.CCommandPtr(nodemap.GetNode("UserSetSave")).Execute(),
                        lambda: rig.module.CEnumerationPtr(nodemap.GetNode("UserSetDefault")).FromString("Default")):
            with pytest.raises(GuardDenied, match="allow_destructive"):
                attempt()
        assert rig.writes() == []
    # Even with --allow-destructive and an expendable camera, UserSetLoad still needs the PTP window.
    with _Rig(allow_destructive=True, expendable={_A}) as rig:
        nodemap = rig.camera().GetNodeMap()
        rig.module.CEnumerationPtr(nodemap.GetNode("UserSetSelector")).FromString("Default")
        with pytest.raises(GuardDenied, match="ptp_window"):
            rig.module.CCommandPtr(nodemap.GetNode("UserSetLoad")).Execute()
        rig.guard.set_ptp_window(lambda: True)
        rig.module.CCommandPtr(nodemap.GetNode("UserSetLoad")).Execute()
        other = rig.camera(_B).GetNodeMap()
        with pytest.raises(GuardDenied, match="expendable"):
            rig.module.CCommandPtr(other.GetNode("UserSetLoad")).Execute()
        assert [op["node"] for op in rig.writes()] == ["UserSetSelector", "UserSetLoad"]


def test_quickspin_properties_raise_in_both_styles():
    import pytest

    for style in ("pointer", "interface"):
        with _Rig(quickspin=style) as rig:
            camera = rig.camera()
            for attempt in (lambda: camera.DeviceReset.Execute(), lambda: camera.DeviceReset(),
                            lambda: camera.UserSetLoad.Execute(), lambda: camera.PixelFormat.SetValue(1),
                            lambda: camera.AcquisitionFrameRate.FromString("30"),
                            lambda: camera.GevIEEE1588.SetValue(True),
                            lambda: camera.TLDevice.GevDeviceForceIP.Execute(),
                            lambda: camera.TLDevice.GevDeviceAutoForceIP.Execute(),
                            lambda: camera.TLDevice.GevDeviceForceIPAddress.SetValue(1),
                            lambda: camera.TLDevice.DeviceReset.Execute(),
                            lambda: camera.TLStream.StreamBufferCountManual.SetValue(10)):
                with pytest.raises(GuardDenied):
                    attempt()
            assert rig.writes() == [], style
            # Allowed QuickSpin paths pass and are logged with the camera they belong to.
            camera.GevSCPD.SetValue(25000)
            camera.TimestampLatch.Execute()
            assert [(e["scope"], e["node"], e["op"]) for e in rig.guard.write_log()] == [
                (f"cam:{_A}", "GevSCPD", "write"), (f"cam:{_A}", "TimestampLatch", "exec")], style
            assert len(rig.writes()) == 2
            with pytest.raises(GuardDenied, match="replacing"):
                camera.TLDevice.GevDeviceForceIP = None
            if style == "interface":
                with pytest.raises(GuardDenied, match="replacing"):
                    camera.DeviceReset = None


def test_interface_tl_forceip_and_friends_raise():
    import pytest

    for style in ("pointer", "interface"):
        with _Rig(quickspin=style) as rig:
            rig.camera()
            iface = rig.interface()
            struct, nodemap = iface.TLInterface, iface.GetTLNodeMap()
            for attempt in (
                    lambda: struct.GevDeviceAutoForceIP.Execute(), lambda: struct.GevDeviceAutoForceIP.FromString("1"),
                    lambda: struct.GevDeviceForceIP.Execute(),
                    lambda: struct.GevDeviceForceIPAddress.SetValue(0x0A000001),
                    lambda: struct.GevDeviceForceSubnetMask.SetValue(0xFFFFFF00),
                    lambda: struct.GevDeviceForceGateway.SetValue(1),
                    lambda: struct.DeviceUnlock.Execute(), lambda: struct.DeviceUpdateList.Execute(),
                    lambda: struct.GevActionAckRequired.SetValue(True),
                    lambda: struct.GevDeviceEnableDiscovery.SetValue(True),
                    lambda: rig.module.CCommandPtr(nodemap.GetNode("GevDeviceAutoForceIP")).Execute(),
                    lambda: rig.module.CCommandPtr(nodemap.GetNode("GevDeviceForceIP")).Execute(),
                    lambda: rig.module.CIntegerPtr(nodemap.GetNode("GevDeviceForceIPAddress")).SetValue(1),
                    lambda: iface.SendActionCommand(1, 1, 1, 0),
                    lambda: iface.RegisterEventHandler(object())):
                with pytest.raises(GuardDenied):
                    attempt()
            assert rig.writes() == [] and not any(op["scope"] == "InterfacePtr" for op in rig.module.device_ops)
            # The health enumerator's selector write is allowed in every mode.
            struct.IncompatibleDeviceSelector.SetValue(0)
            assert rig.writes()[-1]["node"] == "IncompatibleDeviceSelector"


def test_action_keys_arrive_remapped_through_the_ifaceproxy():
    from rust_acquisition.harness import iface_proxy

    for style in ("pointer", "interface"):
        with _Rig(quickspin=style) as rig:
            interfaces = rig.module.System.GetInstance().GetInterfaces()
            assert type(interfaces) is iface_proxy.InterfaceListProxy
            iface = next(iter(interfaces))
            assert type(iface) is iface_proxy.IfaceProxy and iface is interfaces.GetByIndex(0) is interfaces[0]
            # Configure-time writes 0 / 1 / 1 (fra:1196-1198), before any camera is held.
            iface.TLInterface.GevActionDeviceKey.SetValue(0)
            iface.TLInterface.GevActionGroupKey.SetValue(1)
            iface.TLInterface.GevActionGroupMask.SetValue(1)
            arrived = [(op["node"], op["value"]) for op in rig.writes()]
            assert arrived == [("GevActionDeviceKey", 0x4D435452), ("GevActionGroupKey", 0x5254),
                               ("GevActionGroupMask", 0x80000000)], style
            entry = rig.guard.log[-1]
            assert entry["value"] == 0x80000000 and entry["requested"] == 1 and entry["scope"] == "iface:0"
            # Start-time rewrites (fra:1706-1712): time is not remapped; the command needs held cameras.
            import pytest

            iface.TLInterface.GevActionTime.SetValue(123456789)
            with pytest.raises(GuardDenied, match="holds_cameras"):
                iface.TLInterface.ActionCommand.Execute()
            camera = rig.camera()
            camera.ActionDeviceKey.SetValue(0)
            camera.ActionGroupKey.SetValue(1)
            camera.ActionGroupMask.SetValue(1)
            assert [op["value"] for op in rig.writes()[-3:]] == [0x4D435452, 0x5254, 0x80000000]
            iface.TLInterface.ActionCommand.Execute()
            assert rig.writes()[-1] == {"scope": "iface:0", "map": "iface_tl", "node": "ActionCommand", "op": "exec"}
            assert iface.action_state == {"GevActionDeviceKey": 0x4D435452, "GevActionGroupKey": 0x5254,
                                          "GevActionGroupMask": 0x80000000, "GevActionTime": 123456789}
            interfaces.Clear()
            iface.TLInterface.GevActionTime.SetValue(5)  # the handle outlives the list, as in PySpin


def test_camera_selection_rules():
    import pytest

    with _Rig() as rig:
        cameras = rig.module.System.GetInstance().GetCameras()
        for attempt in (lambda: cameras.GetByIndex(0), lambda: cameras[0], lambda: list(cameras),
                        lambda: cameras.GetByDeviceID("x")):
            with pytest.raises(GuardDenied, match="index-based camera selection is forbidden"):
                attempt()
        with pytest.raises(GuardDenied, match="not in MCT_HW_ALLOWLIST"):
            cameras.GetBySerial(_OUTSIDER)
        assert rig.module.calls.get(("CameraList", "GetByIndex"), 0) == 0
        assert rig.module.calls.get(("CameraList", "GetBySerial"), 0) == 0
        camera = cameras.GetBySerial(_A)
        assert camera.IsValid() and get_tag(camera).serial == _A
        # Interface camera lists are guarded too (select_interface uses them).
        with pytest.raises(GuardDenied):
            rig.interface().GetCameras().GetByIndex(0)
        with pytest.raises(GuardDenied):
            rig.interface().GetCameras().GetBySerial(_OUTSIDER)
        assert rig.interface().GetCameras().GetBySerial(_B).IsValid()
        assert rig.module.device_ops == []


def test_init_rules_and_gates():
    import pytest

    with _Rig() as rig:
        # A handle that did not come from GetBySerial cannot be Init-ed.
        with pytest.raises(GuardDenied, match="not obtained through GetBySerial"):
            rig.module.CameraPtr(_A).Init()
        # A handle tagged with a serial outside the allowlist cannot either (defence in depth).
        rogue = rig.module.CameraPtr(_OUTSIDER)
        set_tag(rogue, Tag(None, f"cam:{_OUTSIDER}", _OUTSIDER))
        with pytest.raises(GuardDenied, match="in_scope"):
            rogue.Init()
        assert rig.module.device_ops == [] and rig.guard.held == frozenset()

        gate_calls, found_calls = [], []
        gate_ok = [False]

        def gate(serial):
            gate_calls.append(serial)
            if not gate_ok[0]:
                raise RuntimeError("enp6s0 is busy")

        rig.guard.add_pre_init(gate)
        camera = rig.camera(init=False)
        with pytest.raises(RuntimeError, match="enp6s0 is busy"):
            camera.Init()
        assert gate_calls == [_A] and rig.module.device_ops == [] and rig.guard.held == frozenset()
        gate_ok[0] = True
        camera.Init()
        assert rig.guard.held == {_A} and rig.guard.handle(_A) is camera
        assert [op["op"] for op in rig.module.device_ops] == ["Init"]
        camera.DeInit()
        assert rig.guard.held == frozenset() and rig.guard.handle(_A) is None

        # A failing found-state check DeInits the camera before any write and re-raises.
        def found_state(serial, handle):
            found_calls.append((serial, handle))
            raise RuntimeError("GevSCPSPacketSize is 1500")

        rig.guard.add_post_init(found_state)
        with pytest.raises(RuntimeError, match="1500"):
            camera.Init()
        assert found_calls == [(_A, camera)]
        assert [op["op"] for op in rig.module.device_ops] == ["Init", "DeInit", "Init", "DeInit"]
        assert rig.guard.held == frozenset() and gate_calls == [_A, _A, _A]


def test_writes_need_scope_provenance_and_grants():
    import pytest

    with _Rig(gpio={_A}) as rig:
        camera_a, camera_b = rig.camera(_A), rig.camera(_B)
        # GPIO: only the camera with allow_gpio and line2_free.
        camera_a.LineSelector.FromString("Line2")
        with pytest.raises(GuardDenied, match="requires 'gpio'"):
            camera_b.LineSelector.FromString("Line2")
        with pytest.raises(GuardDenied, match="requires 'gpio'"):
            camera_b.V3_3Enable.SetValue(True)
        # Packet size: 9000 only.  PTP enable: only inside the window.
        camera_a.GevSCPSPacketSize.SetValue(9000)
        with pytest.raises(GuardDenied, match="allows only the value"):
            camera_a.GevSCPSPacketSize.SetValue(1500)
        with pytest.raises(GuardDenied, match="ptp_window"):
            camera_a.GevIEEE1588.SetValue(True)
        rig.guard.set_ptp_window(True)
        camera_a.GevIEEE1588.SetValue(True)
        # Unknown provenance: a pointer built around an untagged node, and a raw handle's nodemap.
        raw_node = rig.module.CameraPtr(_A).GetNodeMap().GetNode("GevSCPD")
        with pytest.raises(GuardDenied, match="in_scope"):
            rig.module.CIntegerPtr(raw_node).SetValue(1)
        with pytest.raises(GuardDenied, match="provenance is unknown"):
            rig.module.CIntegerPtr(type("Bare", (), {"GetName": lambda self: "GevSCPD"})()).SetValue(1)
        with pytest.raises(GuardDenied, match="a write without a value"):
            camera_a.GevSCPD.SetValue()
        assert [op["node"] for op in rig.writes()] == ["LineSelector", "GevSCPSPacketSize", "GevIEEE1588"]
    with pytest.raises(GuardError, match="not in the allowlist"):
        GuardConfig(allowlist={_A}, gpio={_B})


def test_denied_calls_and_discovery_log():
    import pytest

    with _Rig() as rig:
        camera = rig.camera()
        system = rig.module.System.GetInstance()
        for attempt, function in ((lambda: camera.DiscoverMaxPacketSize(), "spinCameraDiscoverMaxPacketSize"),
                                  (lambda: camera.ForceIP(), "spinCameraForceIP"),
                                  (lambda: camera.WritePort(0, b"x"), "spinCameraWritePort"),
                                  (lambda: camera.RegisterEventHandler(object()),
                                   "spinCameraRegisterDeviceEventHandler"),
                                  (lambda: system.SendActionCommand(0, 1, 1, 0), "spinSystemSendActionCommand"),
                                  (lambda: system.RegisterEventHandler(object()),
                                   "spinSystemRegisterInterfaceEventHandler")):
            with pytest.raises(GuardDenied) as info:
                attempt()
            assert info.value.entry["node"] == function and info.value.entry["op"] == "call"
        assert [op["op"] for op in rig.module.device_ops] == ["Init"]
        system.GetCameras(True, False)
        discover = [e for e in rig.guard.log if e["op"] == "discover"]
        assert discover[-1]["args"]["call"] == "SystemPtr.GetCameras" and discover[-1]["args"]["args"] == [True, False]


def test_hooks_listeners_and_first_frame_latency():
    import pytest

    with _Rig() as rig:
        camera = rig.camera()
        iface = rig.interface()
        seen = []
        rig.guard.add_write_listener(lambda tag, op, value, pointer: seen.append((tag.node, op, value)))
        camera.GevSCPD.SetValue(1)
        with pytest.raises(GuardDenied):
            camera.DeviceReset.Execute()
        assert seen == [("GevSCPD", "write", 1)], "listeners see allowed operations only, before they happen"
        # A listener that fails makes the guard refuse the write (no snapshot, no write).
        rig.guard.add_write_listener(lambda tag, op, value, pointer: 1 / 0 if tag.node == "ExposureTime" else None)
        with pytest.raises(GuardDenied, match="pre-write listener failed"):
            camera.ExposureTime.SetValue(5.0)
        assert [op["node"] for op in rig.writes()] == ["GevSCPD"]

        # Execute hooks: a blocking barrier and a logged no-op (the H3b extension point).
        order = []
        release = threading.Event()
        rig.guard.add_execute_hook("camera", "TimestampLatch", lambda tag: (order.append("armed"), release.wait(5)))
        worker = threading.Thread(target=lambda: (camera.TimestampLatch.Execute(), order.append("latched")))
        worker.start()
        deadline = time.monotonic() + 5
        while order != ["armed"] and time.monotonic() < deadline:
            time.sleep(0.01)
        assert order == ["armed"] and rig.writes()[-1]["node"] == "GevSCPD", "the latch must wait at the barrier"
        release.set()
        worker.join(5)
        assert order == ["armed", "latched"] and rig.writes()[-1]["node"] == "TimestampLatch"
        rig.guard.add_execute_hook("iface_tl", "ActionCommand", lambda tag: SKIP)
        before = len(rig.writes())
        iface.TLInterface.ActionCommand.Execute()
        assert len(rig.writes()) == before and rig.guard.log[-1]["decision"] == "noop"
        assert rig.guard.write_log()[-1]["node"] == "TimestampLatch", "a no-op is not part of the write log"

    with _Rig() as rig:
        camera_a, camera_b = rig.camera(_A), rig.camera(_B)
        assert rig.guard.first_frame_latency_ns() == {}
        # As in the real PySpin.py: GetNextImage lives on the base class of CameraPtr, so the
        # hook has to patch it where the MRO defines it (regression: hardware reported {}).
        camera_cls = rig.module.CameraPtr
        base = camera_cls.__mro__[1]
        if base is not object and "GetNextImage" in vars(camera_cls):
            setattr(base, "GetNextImage", vars(camera_cls)["GetNextImage"])
            delattr(camera_cls, "GetNextImage")
            assert "GetNextImage" not in vars(camera_cls)
        rig.guard.enable_first_frame_latency()
        camera_a.GetNextImage(1000)  # before the action command: not a start latency
        rig.interface().TLInterface.ActionCommand.Execute()
        time.sleep(0.02)
        camera_a.GetNextImage(1000)
        time.sleep(0.02)
        camera_b.GetNextImage(1000)
        first = rig.guard.first_frame_latency_ns()
        camera_a.GetNextImage(1000)
        assert rig.guard.first_frame_latency_ns() == first, "only the first frame per camera counts"
        assert set(first) == {_A, _B} and 15e6 < first[_A] < first[_B] < 5e9


def test_install_uninstall_and_log_file(tmp_path):
    import pytest

    table, surface = PolicyTable.load(), load_surface()
    module = build_counting_double(surface, table)
    originals = {name: dict(vars(getattr(module, name))) for name in ("CIntegerPtr", "CameraPtr", "CameraList",
                                                                      "INodeMap", "SystemPtr", "InterfacePtr")}
    with pytest.raises(GuardError, match="not installed"):
        require_installed(module)
    log_path = str(tmp_path / "logs" / "write_log.jsonl")
    guard = install(module, GuardConfig(allowlist={_A}, log_path=log_path), table)
    assert require_installed(module) is guard and installed(module) is guard
    with pytest.raises(GuardError, match="already installed"):
        install(module, GuardConfig(allowlist={_A}), table)
    guard.phase = "configure"
    camera = module.System.GetInstance().GetCameras().GetBySerial(_A)
    camera.Init()
    camera.GevSCPD.SetValue(25000)
    with pytest.raises(GuardDenied):
        camera.DeviceReset.Execute()
    lines = [json.loads(line) for line in open(log_path)]
    assert [(e["op"], e["decision"]) for e in lines] == [
        ("guard_installed", "allow"), ("discover", "allow"), ("GetBySerial", "allow"), ("Init", "allow"),
        ("write", "allow"), ("exec", "deny")]
    assert [e["seq"] for e in lines] == list(range(6)) and lines[4]["phase"] == "configure"
    assert lines == json.loads(json.dumps(guard.log))
    guard.uninstall()
    assert installed(module) is None
    for name, before in originals.items():
        assert dict(vars(getattr(module, name))) == before, f"{name} was not restored"
    camera.DeviceReset.Execute()  # unguarded again
    # A module that is not PySpin-shaped is refused and left untouched.
    with pytest.raises(GuardError, match="lacks PySpin classes"):
        install(types.ModuleType("empty"), GuardConfig(), table)


def test_interface_class_names_exist_in_the_installed_pyspin_text():
    """The I* classes patched for the real QuickSpin style are real PySpin.py classes (text check only)."""
    import pytest
    import re

    path = load_surface()["source"]["path"]
    if not os.path.isfile(path):
        pytest.skip("PySpin.py is not installed here")
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        text = handle.read()
    for name in INTERFACE_CLASSES:
        assert re.search(rf"^class {name}\(", text, re.M), name
    for name, method in (("IInteger", "SetValue"), ("IEnumeration", "SetIntValue"), ("ICommand", "Execute"),
                         ("IValue", "FromString"), ("IRegister", "Set")):
        body = re.search(rf"^class {name}\(.*?(?=^class )", text, re.M | re.S).group(0)
        assert re.search(rf"^    def {method}\(", body, re.M), f"{name}.{method}"
    assert re.search(r"^    DeviceReset = property\(_PySpin\._SWIG_CamPtr_DeviceReset_get", text, re.M)
    for struct in ("TLDevice", "TLStream", "TLInterface"):
        assert re.search(rf"^    {struct} = property\(", text, re.M), struct


def _fake_world(serials):
    """Install the oracle's fake_pyspin (already allowed by the guards) with a small rig."""
    import rust_acquisition.oracle.guards as guards
    from rust_acquisition.oracle import fake_pyspin

    guards.install_fake_pyspin(fake_pyspin)
    fake_pyspin.control.load_rig({"pacing": {"mode": "unpaced"}, "cameras": [
        {"serial": s, "sensor": {"width": 128, "height": 96}} for s in serials]})
    return fake_pyspin


def test_real_simple_pyspin_on_the_fake_is_guarded_and_logged():
    """The real simple_pyspin on fake_pyspin: its __setattr__ writes pass through the guard, the
    guard's write log equals the fake's own record of what reached the device, and the forbidden
    paths of the production recorder raise."""
    import pytest

    fake = _fake_world([_A, _B, _OUTSIDER])
    guard = install(fake, GuardConfig(allowlist={_A, _B}))
    import simple_pyspin

    simple_pyspin._SYSTEM = None
    try:
        with pytest.raises(GuardDenied, match="index-based"):
            simple_pyspin.Camera(0)
        with pytest.raises(GuardDenied, match="MCT_HW_ALLOWLIST"):
            simple_pyspin.Camera(_OUTSIDER)
        camera = simple_pyspin.Camera(_A)
        camera.init()
        camera.BinningHorizontal = 1
        camera.ExposureAuto = "Off"
        camera.ExposureTime = 15000
        camera.GevSCPSPacketSize = 9000
        camera.ActionDeviceKey = 0
        camera.ActionGroupKey = 1
        camera.ActionGroupMask = 1
        camera.TimestampLatch()
        for attempt in (lambda: setattr(camera, "GevSCPSPacketSize", 1500),
                        lambda: setattr(camera, "GevIEEE1588", True),
                        lambda: setattr(camera, "PixelFormat", "BayerRG8"),
                        lambda: setattr(camera, "LineSelector", "Line2"),
                        lambda: camera.DeviceReset(),
                        lambda: camera.cam.DeviceReset.Execute(),
                        lambda: fake.CCommandPtr(camera.cam.GetNodeMap().GetNode("UserSetLoad")).Execute(),
                        lambda: camera.cam.TLDevice.GevDeviceForceIP.Execute()):
            with pytest.raises(GuardDenied):
                attempt()
        assert camera.ActionDeviceKey == 0x4D435452 and camera.ActionGroupMask == 0x80000000
        device_side = [{"map": e["map"], "node": e["node"], "op": e["op"], **({"value": e["value"]}
                                                                                 if "value" in e else {})}
                       for e in fake.control.oplog.per_camera(_A) if e["op"] in ("write", "write_int", "exec")]
        guard_side = [{k: v for k, v in e.items() if k in ("map", "node", "op", "value")}
                      for e in guard.write_log(_A)]
        assert guard_side == device_side and len(guard_side) == 8
        assert guard.enumerate_cameras(simple_pyspin._SYSTEM.GetCameras(), nodes=("GevDeviceIPAddress",)) and \
            sorted(r["serial"] for r in guard.enumerate_cameras(simple_pyspin._SYSTEM.GetCameras())) == sorted(
                [_A, _B, _OUTSIDER])
        assert guard.read_node(camera.cam.GetNodeMap(), "GevSCPSPacketSize") == 9000
        assert guard.read_node(camera.cam.GetNodeMap(), "NoSuchNode") is None
        camera.cam.DeInit()
        assert guard.held == frozenset()
    finally:
        guard.uninstall()
        simple_pyspin._SYSTEM = None


if __name__ != "rust_acquisition.harness.pyspin_guard":  # collected by path (pytest) or run as a script
    import importlib as _importlib

    globals().update(vars(_importlib.import_module("rust_acquisition.harness.pyspin_guard")))
