"""Dump the node maps of ONE allowlisted camera through guarded PySpin (plan §11 WP54, §9).

The synthetic fixture ``fixtures/nodemap/synthetic_bfs.json`` is hand-written.
This tool produces its real counterpart from a camera::

    MCT_NO_HW=0 MCT_DATAJOINT=off MCT_HW_ALLOWLIST=<the serials of ALLOCATION.yaml> \\
    python3 -m rust_acquisition.harness.nodemap_dump \\
        --serial <serial> --allocation /data/rust_acq_tests/ALLOCATION.yaml \\
        --out /data/rust_acq_tests/nodemap/<name>.json

What it does, in order
----------------------
1. Refuses under ``CI=true`` / ``MCT_PRODUCTION``, without a parseable
   ``ALLOCATION.yaml``, outside the allocation ``window`` / after ``expires``,
   when ``MCT_HW_ALLOWLIST`` differs from the allocation, when ``--serial`` is
   not allocated, when the allocation is not exclusive or a production endpoint
   is busy (:meth:`safety.Safety.start_checks`), and for an output path outside
   the run root or under ``/configs``.  ``--dry-run`` stops here, prints the
   plan and exits 0 (or 2 with the refusal); it imports no PySpin, takes no
   lock and writes no file.
2. Takes the hardware locks (:mod:`alloc`), installs :mod:`pyspin_guard` on the
   PySpin module and attaches the pre-Init gate and the found-state check.
3. ``System.GetInstance``, one updating ``GetCameras`` (the SDK itself writes
   registers during discovery: decision D32), checks that the serial is
   enumerated, ``GetBySerial``, ``Init`` (the gate runs one more enumeration).
4. **Idle state:** walks the camera, TL-device, TL-stream, interface-TL and
   system-TL node maps and records, per **public feature node**: name,
   principal interface type, access mode, current value, integer/float limits,
   enumeration entries.  Every other node of ``GetNodes()`` - a GenICam
   implementation node - is listed by name and type and **never touched**
   (see "Public feature nodes" below).
5. **Streaming state:** ``BeginAcquisition``, re-reads the access mode of every
   public feature node, ``EndAcquisition``.  No image is fetched.  ``--no-streaming`` skips this.
6. ``DeInit``, releases every handle and ``System.ReleaseInstance``; writes the
   dump, ``<out>.report.json`` and the guard's audit log ``<out>.guard.jsonl``.

What it never does
------------------
No node write, no command ``Execute``, **no selector iteration** (a node that
depends on a selector is read once, for the selector value found), no register
or port read, no ``GetNextImage``.  The only state-changing calls are ``Init`` /
``DeInit`` and ``BeginAcquisition`` / ``EndAcquisition``.  The run fails
(``status: error``) if the guard's write log is not empty afterwards.

Output (``schema: mct-nodemap``, version 1 - the format of the synthetic fixture)
---------------------------------------------------------------------------------
``provenance``  ``hw:<model>:<serial-hash>`` (model with ``-`` for blanks; first
                12 hex digits of SHA-256 of the serial)
``maps``        ``camera``, ``tl_device``, ``tl_stream``, ``tl_interface``,
                ``tl_system``; each ``{"nodes": [...], "other_nodes": [...]}``
``nodes``       nodes of the seven types the fixture format knows (integer,
                float, boolean, string, enumeration, command, category) with the
                fixture's keys ``name``, ``type``, ``access`` (a mode, or
                ``{"idle", "streaming"}`` when they differ), ``value``, ``min``,
                ``max``, ``entries``; plus ``inc``, ``unit``,
                ``entries_not_implemented``, ``selecting_features`` /
                ``selected_by`` (read from the SDK, nothing is iterated),
                ``redacted`` and ``read_errors`` where they apply
``other_nodes`` every node that is not a public feature node: ``name``,
                ``type`` and ``skipped`` (the reason).  Nothing is asked of
                these nodes beyond their name, type and ``IsFeature()``: no
                access mode, no value.  A second node with a name already
                dumped is listed here in full with ``duplicate: true``.

Public feature nodes
--------------------
``GetNodes()`` returns the whole XML of the device: the features a user sees
and the implementation nodes behind them (registers, ports, ``IntReg`` /
``MaskedIntReg``, ``IntSwissKnife`` / ``Converter`` helpers, enumeration
entries).  On a BFS-PGE-31S4C with Spinnaker 4.2.0.46 (2026-12-09)
``GetAccessMode()`` of ``EnumEntry_ExposureActiveMode_Line1`` raised "Error
reading from Device ... register 000C1410", and another read of an
implementation node ended the process with an uncatchable C++
``boost::bad_get``.  The walk therefore reads a node only if all hold:

* its principal interface type is one of the fixture types (so no register,
  port, enum-entry, value or base node);
* its name does not end in ``_Imp``, ``_Avl``, ``_Lck``, ``_Val``, ``_Inq``,
  ``_Bit`` or ``_Reg`` and does not start with ``EnumEntry_``;
* ``IsFeature()`` is true, where the binding offers it (GenApi: the node is
  reachable from the ``Root`` category).

Enumeration entries are read only through their enumeration's
``GetEntries()``; an entry whose access mode cannot be read is kept with
``access: "NA"`` and a ``read_error`` instead of losing the whole list.

Should a read still end the process, two environment variables find and avoid
it without a code change: ``MCT_DUMP_TRACE=<file>`` writes a line before every
node (``INDEX <n>`` before its name and type are asked, then ``NODE <name>
<type>``) and before every SDK call on it (the last line names the call that
died), and ``MCT_DUMP_SKIP=<Node>.<field>,...`` skips calls (``field``:
``value``, ``min``, ``max``, ``inc``, ``unit``, ``entries``, ``access``,
``pointer`` for the typed-pointer construction - the node then has no value,
limits or entries - ``selectors`` for ``GetSelectingFeatures()``, or ``*`` for
the whole node, which is then listed in ``other_nodes``).

Differences from the synthetic fixture, for whoever converts a dump into a
scripted fixture (WP02/WP05, rework protocol §11): ``value`` is the **current**
value in the found state, not a power-on default; a node that is not readable
has no ``value``; the tables ``behaviours`` / ``errors`` / ``image_status`` /
``pixel_formats`` and the keys ``dynamic`` / ``effect`` / ``persistent`` /
``max_node`` are modelling annotations and are not produced here.  Values that
identify the camera (anything containing the serial, MAC addresses) are
redacted unless ``--keep-identity`` is given.

Simulation
----------
``--sim-rig rig.json`` runs the same code on the oracle's ``fake_pyspin``
(needs ``MCT_NO_HW=1``, the default) with fixture host evidence
(``--sim-host``).  A hardware run (no ``--sim-rig``) needs ``MCT_NO_HW=0``.

Exit status: 0 completed (or dry-run accepted), 2 refused before any camera was
touched, 3 aborted, 1 internal error.

Tests: ``rust_acquisition/harness/tests/test_nodemap_dump.py``.
"""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import rust_acquisition.oracle.guards as guards  # noqa: E402  (first: no DataJoint, no unguarded PySpin)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any, Callable, Mapping, Optional  # noqa: E402

from rust_acquisition.harness import (alloc, config_scan, netns_evidence, prod_endpoints, pyspin_guard,  # noqa: E402
                                      safety, watchdog)

SCHEMA, SCHEMA_VERSION = "mct-nodemap", 1
TOOL = "rust_acquisition/harness/nodemap_dump.py"
DEFAULT_SUBDIR = "nodemap"
EXIT_OK, EXIT_ERROR, EXIT_REFUSED, EXIT_ABORTED = 0, 1, 2, 3
#: The maps of the fixture format, in output order.
MAP_KINDS = ("camera", "tl_device", "tl_stream", "tl_interface", "tl_system")
#: The node types the fixture format (and its two loaders) know.
FIXTURE_TYPES = ("integer", "float", "boolean", "string", "enumeration", "command", "category")
#: PySpin ``intfI*`` constant -> type name.  The last five are not fixture types.
_INTERFACE_NAMES = {
    "intfIInteger": "integer", "intfIFloat": "float", "intfIBoolean": "boolean", "intfIString": "string",
    "intfIEnumeration": "enumeration", "intfICommand": "command", "intfICategory": "category",
    "intfIRegister": "register", "intfIEnumEntry": "enum_entry", "intfIPort": "port", "intfIValue": "value",
    "intfIBase": "base",
}
_ACCESS_NAMES = ("NI", "NA", "WO", "RO", "RW")
_READABLE = ("RO", "RW")
_POINTERS = {"integer": "CIntegerPtr", "float": "CFloatPtr", "boolean": "CBooleanPtr", "string": "CStringPtr",
             "enumeration": "CEnumerationPtr"}
_MAC_NAME = re.compile(r"MACAddress", re.IGNORECASE)
REDACTED_SERIAL = "<serial>"
#: Watchdog/abort poll while walking a map: every this many nodes.
CHECK_EVERY = 100

FORMAT = {
    "maps": "camera = GetNodeMap(); tl_device = GetTLDeviceNodeMap(); tl_stream = GetTLStreamNodeMap(); "
            "tl_interface = GetTLNodeMap() of the interface the camera is on; tl_system = system GetTLNodeMap().",
    "nodes": "Public feature nodes whose principal interface type is one of: " + " | ".join(FIXTURE_TYPES)
             + ", in GetNodes() order.",
    "other_nodes": "Every other node of GetNodes(): name, type and 'skipped' (why it was not read: its type, an "
                   "implementation-node name, IsFeature() false, or MCT_DUMP_SKIP). Never asked for an access mode "
                   "or a value. Also later nodes with an already dumped name, in full, with 'duplicate': true.",
    "access": "NI | NA | WO | RO | RW from GetAccessMode(); an object {'idle', 'streaming'} when the mode differs "
              "between the initialised idle camera and the camera between BeginAcquisition and EndAcquisition.",
    "value": "CURRENT value in the found state at dump time (not a power-on default). Absent when the node was not "
             "readable. Enumerations hold the symbolic name of the current entry.",
    "entries": "Implemented enumeration entries in GetEntries() order: 'name' (symbolic), 'value' (integer value), "
               "and 'access' when the entry was not available (NA) in the idle state; 'read_error' when the SDK "
               "refused the entry's access mode or value (the entry is then listed with access NA).",
    "entries_not_implemented": "Symbolic names of entries GetEntries() lists with access NI.",
    "min/max/inc/unit": "Integer and float limits, increment and unit as read in the idle state.",
    "selecting_features / selected_by": "Names from GetSelectingFeatures(), when the SDK binding offers it; "
                                        "'selected_by' is set when there is exactly one. No selector was iterated: "
                                        "each selected node was read once, for the selector value found.",
    "redacted": "The value identifies the camera (it contained the serial, or is a MAC address) and was replaced.",
    "read_errors": "field -> error text for a read the SDK refused.",
}



#: Name suffixes of GenICam implementation nodes (the vendor XML's convention): never read.
IMPLEMENTATION_SUFFIXES = ("_Imp", "_Avl", "_Lck", "_Val", "_Inq", "_Bit", "_Reg")
#: Enumeration entries appear in GetNodes() under this prefix; they are read through GetEntries() only.
ENUM_ENTRY_PREFIX = "EnumEntry_"

# Reads that abort Spinnaker 4.2.0.46 with an uncatchable boost::bad_get (found on BFS-PGE-31S4C, 2026-12-09):
# "<Node>.<field>" skips one read, "<Node>.*" the whole node.
_SKIP_READS = frozenset(filter(None, (item.strip() for item in os.environ.get("MCT_DUMP_SKIP", "").split(","))))
_TRACE = open(os.environ["MCT_DUMP_TRACE"], "w") if os.environ.get("MCT_DUMP_TRACE") else None


def _trace(line: str) -> None:
    """Crash breadcrumb: an SDK abort (C++ terminate) cannot be caught, so the line is on disk before the call."""
    if _TRACE is not None:
        _TRACE.write(line + "\n")
        _TRACE.flush()


def implementation_name(name: str) -> Optional[str]:
    """Why ``name`` is the name of an implementation node, or None."""
    if name.startswith(ENUM_ENTRY_PREFIX):
        return f"enumeration entry node ({ENUM_ENTRY_PREFIX}*): read through its enumeration's GetEntries() only"
    for suffix in IMPLEMENTATION_SUFFIXES:
        if name.endswith(suffix):
            return f"implementation node (*{suffix})"
    return None

class Refused(Exception):
    """The run was refused before any camera was touched."""


class DumpAbort(Exception):
    """The run was stopped after the SDK was entered."""


def serial_hash(serial: str) -> str:
    """The first 12 hex digits of SHA-256 of the serial (the ``<serial-hash>`` of the provenance)."""
    return hashlib.sha256(str(serial).encode("utf-8")).hexdigest()[:12]


def provenance(model: str, serial: str) -> str:
    """``hw:<model>:<serial-hash>``; blanks and colons of the model become ``-``."""
    slug = re.sub(r"[\s:]+", "-", (model or "").strip()) or "unknown"
    return f"hw:{slug}:{serial_hash(serial)}"


def _jsonable(value: Any) -> Any:
    """A JSON value for a node value; non-finite floats raise ``ValueError``."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite value {value!r}")
        return value
    return str(value)


# --------------------------------------------------------------------------------------
# Reading node maps (pure: any PySpin-shaped module, no policy, no I/O)
# --------------------------------------------------------------------------------------


class NodeReader:
    """Describes nodes of a PySpin-shaped ``module`` using reads only."""

    def __init__(self, module, serial: Optional[str] = None, keep_identity: bool = False,
                 tick: Optional[Callable[[], None]] = None):
        self.module = module
        self.serial = str(serial) if serial else None
        self.keep_identity = keep_identity
        self.tick = tick or (lambda: None)
        self._types = {}
        for constant, name in _INTERFACE_NAMES.items():
            if hasattr(module, constant):
                self._types[getattr(module, constant)] = name
        self._access = {getattr(module, name): name for name in _ACCESS_NAMES}

    # -- single facts ---------------------------------------------------------------------

    def type_name(self, node) -> str:
        code = node.GetPrincipalInterfaceType()
        return self._types.get(code, f"unknown:{code}")

    def access_name(self, node) -> str:
        """The node's access mode; a mode outside NI..RW is reported as ``NA``."""
        return self._access.get(node.GetAccessMode(), "NA")

    def skip_reason(self, node, name: str, kind: str) -> Optional[str]:
        """Why ``node`` is not a public feature node (and must not be read), or None.

        Uses the node's name, its type and ``IsFeature()`` only: facts of the XML, no device access.
        """
        if kind not in FIXTURE_TYPES:
            return f"not a feature type ({kind})"
        reason = implementation_name(name)
        if reason:
            return reason
        if f"{name}.*" in _SKIP_READS:
            return "skipped: MCT_DUMP_SKIP"
        is_feature = getattr(node, "IsFeature", None)
        if is_feature is not None:
            _trace(f"{name} {kind} IsFeature")
            try:
                if not is_feature():
                    return "not a feature (IsFeature() is false)"
            except Exception as exc:  # noqa: BLE001 - a node that cannot say is not read
                return f"IsFeature() failed: {type(exc).__name__}: {exc}"
        return None

    def _redact(self, record: dict) -> None:
        if self.keep_identity or "value" not in record:
            return
        value = record["value"]
        if isinstance(value, str) and self.serial and self.serial in value:
            record["value"], record["redacted"] = value.replace(self.serial, REDACTED_SERIAL), True
        elif isinstance(value, int) and not isinstance(value, bool):
            is_serial = self.serial is not None and self.serial.isdigit() and value == int(self.serial)
            if is_serial or _MAC_NAME.search(record["name"]):
                record["value"], record["redacted"] = 0, True

    # -- one node -------------------------------------------------------------------------

    def describe(self, node) -> dict:
        """The record of one node.  Never raises for a refused read: see ``read_errors``."""
        record: dict = {"name": node.GetName(), "type": self.type_name(node)}
        errors: dict = {}
        _trace(f"NODE {record['name']} {record['type']}")
        reason = self.skip_reason(node, record["name"], record["type"])
        if reason:
            record["skipped"] = reason
            return record

        def read(field: str, getter: Callable[[], Any], convert: Callable[[Any], Any] = _jsonable) -> None:
            _trace(f"{record['name']} {record['type']} {field}")
            if f"{record['name']}.{field}" in _SKIP_READS:
                errors[field] = "skipped: known to abort the SDK"
                return
            try:
                record[field] = convert(getter())
            except Exception as exc:  # noqa: BLE001 - a refused read is a recorded fact, not a failure
                errors[field] = f"{type(exc).__name__}: {exc}"

        _trace(f"{record['name']} {record['type']} access")
        if f"{record['name']}.access" in _SKIP_READS:
            record["access"], errors["access"] = "NA", "skipped: known to abort the SDK"
        else:
            try:
                record["access"] = self.access_name(node)
            except Exception as exc:  # noqa: BLE001
                record["access"], errors["access"] = "NA", f"{type(exc).__name__}: {exc}"
        kind = record["type"]
        readable = record["access"] in _READABLE
        pointer = None
        if kind in _POINTERS:
            _trace(f"{record['name']} {kind} pointer")
            if f"{record['name']}.pointer" in _SKIP_READS:
                errors["pointer"] = "skipped: known to abort the SDK"
            else:
                try:
                    pointer = getattr(self.module, _POINTERS[kind])(node)
                except Exception as exc:  # noqa: BLE001
                    errors["pointer"] = f"{type(exc).__name__}: {exc}"
        if pointer is not None and kind == "enumeration":
            self._entries(pointer, record, errors)
            if readable:
                read("value", lambda: self._current_symbol(pointer))
        elif pointer is not None and readable:
            read("value", pointer.GetValue)
            if kind in ("integer", "float"):
                for field, method in (("min", "GetMin"), ("max", "GetMax"), ("inc", "GetInc"), ("unit", "GetUnit")):
                    if field == "inc" and kind == "float":
                        continue  # a float increment exists only in some increment modes; not part of the format
                    if hasattr(pointer, method):
                        read(field, getattr(pointer, method))
                for field in ("min", "max"):  # an unbounded float limit is "no limit", not a failed read
                    if "non-finite" in errors.get(field, ""):
                        del errors[field]
                if record.get("unit") == "":
                    del record["unit"]
        self._selectors(node, record, errors)
        self._redact(record)
        if errors:
            record["read_errors"] = errors
        return record

    @staticmethod
    def _current_symbol(pointer) -> str:
        entry = pointer.GetCurrentEntry()
        if entry is not None and hasattr(entry, "GetSymbolic"):
            return entry.GetSymbolic()
        return pointer.ToString()

    def _entries(self, pointer, record: dict, errors: dict) -> None:
        entries, missing = [], []
        name = record["name"]
        record["entries"] = entries
        _trace(f"{name} enumeration entries")
        if f"{name}.entries" in _SKIP_READS:
            errors["entries"] = "skipped: known to abort the SDK"
            return
        try:
            raw_entries = list(pointer.GetEntries())
        except Exception as exc:  # noqa: BLE001
            errors["entries"] = f"{type(exc).__name__}: {exc}"
            return
        for index, raw in enumerate(raw_entries):
            # One entry the SDK refuses (its access mode can need a register read) does not lose the others.
            symbol, failed = f"<entry {index}>", {}
            try:
                entry = raw if hasattr(raw, "GetSymbolic") else self.module.CEnumEntryPtr(raw)
                symbol = entry.GetSymbolic()
            except Exception as exc:  # noqa: BLE001
                errors[f"entries[{index}]"] = f"{type(exc).__name__}: {exc}"
                continue
            _trace(f"{name} enumeration entry {symbol} access")
            try:
                access = self.access_name(entry)
            except Exception as exc:  # noqa: BLE001
                access, failed["access"] = "NA", f"{type(exc).__name__}: {exc}"
            if access == "NI":
                missing.append(symbol)
                continue
            item = {"name": symbol}
            _trace(f"{name} enumeration entry {symbol} value")
            try:
                item["value"] = int(entry.GetValue())
            except Exception as exc:  # noqa: BLE001
                failed["value"] = f"{type(exc).__name__}: {exc}"
            if access == "NA":
                item["access"] = access
            if failed:
                item["read_error"] = "; ".join(f"{field}: {text}" for field, text in failed.items())
            entries.append(item)
        if missing:
            record["entries_not_implemented"] = missing

    @staticmethod
    def _selectors(node, record: dict, errors: dict) -> None:
        getter = getattr(node, "GetSelectingFeatures", None)
        if getter is None:
            return
        _trace(f"{record['name']} {record['type']} selectors")
        if f"{record['name']}.selectors" in _SKIP_READS:
            errors["selectors"] = "skipped: known to abort the SDK"
            return
        try:
            names = [feature.GetName() for feature in getter()]
        except Exception:  # noqa: BLE001 - optional information; bindings differ in this call's signature
            return
        names = [name for name in names if name != record["name"]]
        if names:
            record["selecting_features"] = names
            if len(names) == 1:
                record["selected_by"] = names[0]

    # -- whole maps -----------------------------------------------------------------------

    def dump_map(self, nodemap) -> dict:
        """``{"nodes": [...], "other_nodes": [...]}`` of one node map, in ``GetNodes()`` order."""
        nodes, others, seen = [], [], set()
        for index, node in enumerate(nodemap.GetNodes()):
            if index % CHECK_EVERY == 0:
                self.tick()
            _trace(f"INDEX {index}")
            record = self.describe(node)
            if "skipped" in record:  # not a public feature node: listed, never read
                others.append(record)
                continue
            if record["name"] in seen:  # the fixture loaders refuse duplicate names
                record["duplicate"] = True
                others.append(record)
                continue
            seen.add(record["name"])
            nodes.append(record)
        return {"nodes": nodes, "other_nodes": others}

    def access_modes(self, nodemap) -> dict:
        """name -> access mode of every public feature node of a map (first occurrence of a name wins)."""
        modes: dict = {}
        for index, node in enumerate(nodemap.GetNodes()):
            if index % CHECK_EVERY == 0:
                self.tick()
            _trace(f"STREAMING INDEX {index}")
            try:
                name = node.GetName()
                if name in modes or f"{name}.access" in _SKIP_READS:
                    continue
                if self.skip_reason(node, name, self.type_name(node)):
                    continue
                _trace(f"{name} streaming access")
                modes[name] = self.access_name(node)
            except Exception:  # noqa: BLE001 - leave the idle mode in place for this node
                continue
        return modes


def merge_streaming(map_doc: dict, streaming: Mapping[str, str]) -> int:
    """Fold the access modes sampled while streaming into a dumped map; returns how many differ."""
    changed = 0
    for record in map_doc["nodes"] + map_doc["other_nodes"]:
        if record.get("duplicate") or "access" not in record:
            continue
        idle, mode = record["access"], streaming.get(record["name"])
        if mode is not None and mode != idle:
            record["access"] = {"idle": idle, "streaming": mode}
            changed += 1
    return changed


def build_document(model: str, serial: str, maps: Mapping[str, dict], capture: Mapping[str, Any]) -> dict:
    """The ``mct-nodemap`` document of one dump."""
    return {
        "schema": SCHEMA, "version": SCHEMA_VERSION, "provenance": provenance(model, serial), "model": model,
        "notes": [
            f"Dumped from a camera by {TOOL} (plan WP54): reads only, no selector iteration.",
            "A raw dump, not yet a scripted fixture: 'value' is the current value in the found state; the "
            "synthetic fixture's behaviours / errors / image_status / pixel_formats tables and its dynamic / effect "
            "/ persistent / max_node keys are modelling annotations added by the conversion (plan §11 rework "
            "protocol).",
        ],
        "format": FORMAT,
        "capture": dict(capture),
        "maps": {kind: maps[kind] for kind in MAP_KINDS if kind in maps},
    }


# --------------------------------------------------------------------------------------
# The guarded run
# --------------------------------------------------------------------------------------


@dataclass
class DumpRequest:
    """One nodemap dump."""

    serial: str
    out: Optional[str] = None
    root: str = alloc.DEFAULT_ROOT
    allocation_path: Optional[str] = None
    dry_run: bool = False
    streaming: bool = True
    keep_identity: bool = False
    overwrite: bool = False
    iface: str = safety.CAMERA_NIC
    #: Simulation only: a fake_pyspin rig (JSON) and optional host fixtures (JSON).
    sim_rig: Optional[str] = None
    sim_host: Optional[str] = None
    configs_dir: str = config_scan.PRODUCTION_CONFIGS

    @property
    def simulation(self) -> bool:
        return self.sim_rig is not None

    @property
    def out_path(self) -> str:
        return self.out or os.path.join(self.root, DEFAULT_SUBDIR, f"hw_{serial_hash(self.serial)}.json")


def side_paths(out: str) -> dict:
    """The files written next to the dump."""
    stem = out[:-5] if out.endswith(".json") else out
    return {"report": stem + ".report.json", "guard_log": stem + ".guard.jsonl"}


def check_request(request: DumpRequest, environ: Mapping[str, str]) -> str:
    """Every refusal that needs no allocation; returns the validated output path."""
    try:
        safety.refuse_environment(environ)
    except safety.SafetyError as exc:
        raise Refused(str(exc)) from exc
    serial = str(request.serial or "")
    if not serial or serial.strip() != serial or not re.fullmatch(r"[A-Za-z0-9_-]+", serial):
        raise Refused(f"--serial {request.serial!r} is not a camera serial (one serial, no index, no list)")
    no_hw = environ.get("MCT_NO_HW", "1").strip()
    if request.simulation:
        if no_hw != "1":
            raise Refused("--sim-rig is a simulation and needs MCT_NO_HW=1")
        if not os.path.isfile(request.sim_rig):
            raise Refused(f"--sim-rig {request.sim_rig} does not exist")
        if request.configs_dir != config_scan.PRODUCTION_CONFIGS and not os.path.isdir(request.configs_dir):
            raise Refused(f"--configs-dir {request.configs_dir} does not exist")
    else:
        if no_hw != "0" and not request.dry_run:
            raise Refused("a hardware run needs MCT_NO_HW=0 (and the real allocation); use --sim-rig to simulate")
        if request.configs_dir != config_scan.PRODUCTION_CONFIGS or request.sim_host:
            raise Refused("--configs-dir and --sim-host are simulation options")
    out = request.out_path
    if not out.endswith(".json"):
        raise Refused(f"--out {out} must be a .json file")
    try:
        real = safety.check_output_path(out, request.root, request.configs_dir,
                                        require_under=None if request.simulation else safety.DATA_ROOT)
    except safety.SafetyError as exc:
        raise Refused(str(exc)) from exc
    if os.path.exists(real) and not request.overwrite:
        raise Refused(f"{out} exists; pass --overwrite to replace it")
    return real


def _load_json(path: Optional[str]) -> dict:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: str, body: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump(body, handle, indent=1, default=repr, allow_nan=False)
        handle.write("\n")
    os.replace(path + ".tmp", path)


class DumpRun:
    """One guarded dump of one camera."""

    def __init__(self, request: DumpRequest, environ: Optional[Mapping[str, str]] = None):
        self.request = request
        self.environ = dict(os.environ if environ is None else environ)
        self.serial = str(request.serial)
        self.report: dict = {"schema": "mct-nodemap-dump-report", "version": 1, "status": "error",
                             "mode": "simulation" if request.simulation else "hardware", "serial": self.serial,
                             "serial_hash": serial_hash(self.serial), "streaming_sampled": False}
        self.out: Optional[str] = None
        self.allocation: Optional[alloc.Allocation] = None
        self.safety: Optional[safety.Safety] = None
        self.guard = None
        self.dog: Optional[watchdog.Watchdog] = None
        self.touched = False  # True once the SDK was entered

    # -- set-up (no camera is touched) --------------------------------------------------

    def prepare(self) -> None:
        request = self.request
        self.out = check_request(request, self.environ)
        self.report["out"] = self.out
        try:
            self.allocation = alloc.load_allocation(request.allocation_path, request.root)
            self.allocation.require([self.serial])
            self.safety = safety.Safety(self.allocation, probe=None, environ=self.environ,
                                        configs_dir=request.configs_dir,
                                        require_access_status=not request.simulation)
            self.report["start_checks"] = self.safety.start_checks()
        except (alloc.AllocationError, config_scan.ConfigScanError, config_scan.ExclusivityError,
                safety.SafetyError) as exc:
            raise Refused(f"{type(exc).__name__}: {exc}") from exc

    def plan(self) -> dict:
        """What a run with this request does (printed by ``--dry-run``)."""
        request = self.request
        steps = [
            f"take the hardware locks under {request.root} (global + serial {self.serial})",
            "install pyspin_guard; attach the pre-Init gate and the found-state check",
            "System.GetInstance; GetCameras() [updating discovery: the SDK writes registers, D32]",
            f"GetBySerial({self.serial}); Init [pre-Init gate: one more updating discovery, 5 s NIC idle measure]",
            "idle: read camera / tl_device / tl_stream / tl_interface / tl_system node maps (reads only, no "
            "selector iteration)",
        ]
        if request.streaming:
            steps.append("BeginAcquisition; re-read every node's access mode; EndAcquisition (no image fetched)")
        steps += ["DeInit; release handles; System.ReleaseInstance",
                  f"write {self.out} and " + ", ".join(side_paths(self.out).values())]
        return {"schema": "mct-nodemap-dump-plan", "version": 1, "mode": self.report["mode"], "serial": self.serial,
                "serial_hash": serial_hash(self.serial), "allocation": self.allocation.source, "out": self.out,
                "window": self.allocation.window.as_json(), "expires": self.allocation.expires.isoformat(),
                "node_writes": 0, "commands": 0, "steps": steps}

    # -- the SDK part -------------------------------------------------------------------

    def _pyspin_module(self):
        if self.request.simulation:
            from rust_acquisition.oracle import fake_pyspin

            guards.install_fake_pyspin(fake_pyspin)
            fake_pyspin.control.load_rig(_load_json(self.request.sim_rig))
            return fake_pyspin
        import PySpin  # the vendor module: only reachable with MCT_NO_HW=0

        return PySpin

    def _probe(self, list_cameras: Callable[[], Any]) -> safety.HostProbe:
        request = self.request
        if not request.simulation:
            return safety.LiveProbe(self.guard, list_cameras, iface=request.iface, harness_pids=(os.getpid(),))
        host = _load_json(request.sim_host)
        base = side_paths(self.out)["report"][:-len(".report.json")] + ".sim_host"
        proc_root = host.get("proc_root") or netns_evidence.make_proc(os.path.join(base, "proc"))
        sys_root = host.get("sys_root") or netns_evidence.make_sys(os.path.join(base, "sys"), request.iface,
                                                                   rx_bytes=0, rx_dropped=0)
        address = tuple(host.get("iface", ("192.168.1.1", "255.255.255.0")))
        return safety.LiveProbe(self.guard, list_cameras, iface=request.iface, proc_root=proc_root,
                                sys_root=sys_root, iface_ipv4=lambda _iface: address, sleep=lambda _seconds: None)

    def _tick(self) -> None:
        if self.dog is not None:
            self.dog.require_ok()

    def _find_interface(self, interfaces) -> tuple:
        """The interface whose camera list holds the serial: ``(interface, index, updated)``.

        Tries the lists as the last discovery left them, then (once) updating lists.
        """
        for update in (False, True):
            for index in range(interfaces.GetSize()):
                interface = interfaces.GetByIndex(index)
                cameras = interface.GetCameras(update)
                try:
                    rows = self.guard.enumerate_cameras(cameras, nodes=())
                finally:
                    cameras.Clear()
                if any(str(row.get("serial")) == self.serial for row in rows):
                    return interface, index, update
        raise DumpAbort(f"camera {self.serial} is on none of the {interfaces.GetSize()} interface(s)")

    def execute(self) -> dict:
        """Run the SDK part and return the dump document."""
        request, serial = self.request, self.serial
        paths = side_paths(self.out)
        os.makedirs(os.path.dirname(self.out), exist_ok=True)
        if os.path.exists(paths["guard_log"]):
            os.remove(paths["guard_log"])  # the guard appends
        module = self._pyspin_module()
        self.guard = guard = pyspin_guard.install(
            module, pyspin_guard.GuardConfig.from_allocation(self.allocation, log_path=paths["guard_log"]))
        self.report["guard_log_file"] = paths["guard_log"]
        self.safety.attach(guard)
        reader = NodeReader(module, serial=serial, keep_identity=request.keep_identity, tick=self._tick)
        started = time.time()
        maps: dict = {}
        counts: dict = {}
        capture: dict = {"tool": TOOL, "at": alloc.utcnow().isoformat(), "states": ["idle"],
                         "selector_iteration": False, "identity_redacted": not request.keep_identity}

        self.touched = True
        guard.phase = "enumerate"
        system = module.System.GetInstance()
        camera = cameras = interfaces = interface = None
        try:
            try:
                version = system.GetLibraryVersion()
                capture["sdk"] = ".".join(str(getattr(version, part)) for part in ("major", "minor", "type", "build"))
            except Exception as exc:  # noqa: BLE001 - informational
                capture["sdk"] = f"unknown ({type(exc).__name__})"
            self.safety.probe = probe = self._probe(system.GetCameras)
            checks = [watchdog.allocation_check(self.allocation), watchdog.netns_check(probe.netns)]
            if not request.simulation:
                checks.append(watchdog.free_space_check(request.root))
                checks.append(watchdog.growth_check(lambda: netns_evidence.read_counter(request.iface, "rx_dropped")))
            self.dog = watchdog.Watchdog(checks)
            poller = prod_endpoints.EndpointPoller(self.allocation, self.safety.endpoint_baseline, self.dog.abort,
                                                   configs_dir=request.configs_dir)
            with self.dog, poller:
                cameras = system.GetCameras()
                rows = {str(row.get("serial")): row
                        for row in guard.enumerate_cameras(cameras, nodes=("DeviceModelName", "DeviceAccessStatus"))}
                self.report["enumerated_cameras"] = len(rows)
                if serial not in rows:
                    raise DumpAbort(f"camera {serial} is not enumerated ({len(rows)} camera(s) answered discovery)")
                camera = cameras.GetBySerial(serial)
                if hasattr(camera, "IsValid") and not camera.IsValid():
                    raise DumpAbort(f"GetBySerial({serial}) returned an invalid handle")
                self._tick()
                guard.phase = "init"
                camera.Init()  # the pre-Init gate, then the found-state check (DeInit and raise if it fails)
                try:
                    guard.phase = "dump-idle"
                    interfaces = system.GetInterfaces()
                    interface, index, updated = self._find_interface(interfaces)
                    capture["interface"] = {"index": index, "found_with_update": updated}
                    handles = {"camera": camera.GetNodeMap(), "tl_device": camera.GetTLDeviceNodeMap(),
                               "tl_stream": camera.GetTLStreamNodeMap(), "tl_interface": interface.GetTLNodeMap(),
                               "tl_system": system.GetTLNodeMap()}
                    for kind in MAP_KINDS:
                        maps[kind] = reader.dump_map(handles[kind])
                        self._tick()
                    model = self._model(maps, rows[serial])
                    if request.streaming:
                        guard.phase = "dump-streaming"
                        sampled: dict = {}
                        camera.BeginAcquisition()
                        try:
                            for kind in MAP_KINDS:
                                sampled[kind] = reader.access_modes(handles[kind])
                        finally:
                            camera.EndAcquisition()
                        for kind in MAP_KINDS:
                            counts.setdefault(kind, {})["access_differs_streaming"] = merge_streaming(
                                maps[kind], sampled[kind])
                        capture["states"].append("streaming")
                        self.report["streaming_sampled"] = True
                    del handles
                finally:
                    guard.phase = "close"
                    camera.DeInit()
                self._tick()
        finally:
            guard.phase = "close"
            # Handle balance: every camera and interface reference goes before ReleaseInstance.
            camera = interface = None  # noqa: F841
            for held in (cameras, interfaces):
                if held is not None:
                    try:
                        held.Clear()
                    except Exception as exc:  # noqa: BLE001
                        self.report.setdefault("release_errors", []).append(f"{type(exc).__name__}: {exc}")
            cameras = interfaces = None  # noqa: F841
            try:
                system.ReleaseInstance()
            except Exception as exc:  # noqa: BLE001
                self.report.setdefault("release_errors", []).append(f"{type(exc).__name__}: {exc}")
            self.report["released"] = not guard.held
            self._collect()

        for kind in MAP_KINDS:
            counts.setdefault(kind, {}).update(nodes=len(maps[kind]["nodes"]),
                                               other_nodes=len(maps[kind]["other_nodes"]),
                                               read_errors=sum("read_errors" in n for n in maps[kind]["nodes"]))
        capture["counts"] = counts
        capture["seconds"] = round(time.time() - started, 3)
        self.report["counts"] = counts
        if self.report["node_writes"]:
            raise safety.SafetyError(f"the guard logged node writes during a read-only dump: "
                                     f"{self.report['node_writes']}")
        if guard.held:
            raise safety.SafetyError(f"cameras {sorted(guard.held)} are still held after DeInit")
        return build_document(model, serial, maps, capture)

    @staticmethod
    def _model(maps: Mapping[str, dict], row: Mapping[str, Any]) -> str:
        for kind in ("camera", "tl_device"):
            for node in maps[kind]["nodes"]:
                if node["name"] == "DeviceModelName" and isinstance(node.get("value"), str) and node["value"]:
                    return node["value"]
        return str(row.get("DeviceModelName") or "unknown")

    def _collect(self) -> None:
        guard = self.guard
        log = list(guard.log)
        self.report["node_writes"] = guard.write_log()
        self.report["denied"] = [e for e in log if e["decision"] == "deny"]
        self.report["sdk_calls"] = [
            {k: e[k] for k in ("seq", "scope", "op", "phase", "args", "value") if k in e}
            for e in log if e["op"] in ("discover", "enumerate", "GetBySerial", "Init", "DeInit",
                                        "BeginAcquisition", "EndAcquisition")]
        self.report["safety"] = self.safety.report()
        if self.request.simulation:
            device = sys.modules["PySpin"].control.oplog.snapshot()
            self.report["sim_device_ops"] = [
                {k: e[k] for k in ("scope", "map", "node", "op", "value", "args", "error") if k in e}
                for e in device if e["op"] in ("write", "write_int", "exec", "Init", "DeInit", "GetByIndex",
                                               "GetBySerial", "BeginAcquisition", "EndAcquisition",
                                               "GetNextImage", "discover", "GetInstance", "ReleaseInstance")]

    # -- entry --------------------------------------------------------------------------

    def run(self) -> int:
        """Run the dump (or the dry run) and return the process exit status."""
        lock = None
        write_report = False
        try:
            self.prepare()
            if self.request.dry_run:
                print(json.dumps(self.plan(), indent=2))
                return EXIT_OK
            try:
                lock = alloc.HwLock([self.serial], root=self.request.root,
                                    owner=f"nodemap_dump {serial_hash(self.serial)}").acquire()
            except alloc.LockError as exc:
                raise Refused(str(exc)) from exc
            write_report = True
            document = self.execute()
            _write_json(self.out, document)
            self.report.update(status="ok", provenance=document["provenance"], model=document["model"])
            print(f"[nodemap_dump] wrote {self.out} ({document['provenance']})", flush=True)
            return EXIT_OK
        except Refused as exc:
            self.report.update(status="refused", reason=str(exc))
            print(f"[nodemap_dump] REFUSED: {exc}", file=sys.stderr, flush=True)
            return EXIT_REFUSED
        except Exception as exc:  # noqa: BLE001 - every failure after set-up is an abort with a record
            reason = (self.dog.reason if self.dog is not None and self.dog.reason else
                      f"{type(exc).__name__}: {exc}")
            self.report.update(status="aborted", reason=reason, traceback=traceback.format_exc())
            print(f"[nodemap_dump] ABORTED: {reason}", file=sys.stderr, flush=True)
            if self.safety is not None and self.guard is not None:
                self.report.setdefault("safety", self.safety.report())
            if write_report:
                watchdog.write_aborted_json(os.path.dirname(self.out), reason, {
                    "tool": "nodemap_dump", "serial": self.serial,
                    "found_state": self.safety.found_state if self.safety else {},
                    "released": self.report.get("released"), "node_writes": self.report.get("node_writes"),
                    "error": f"{type(exc).__name__}: {exc}"})
            return EXIT_ABORTED
        finally:
            if lock is not None:
                lock.release()
            if write_report:
                _write_json(side_paths(self.out)["report"], self.report)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="nodemap_dump", description=__doc__.split("\n\n")[0])
    parser.add_argument("--serial", required=True, help="the ONE allowlisted camera to Init and dump")
    parser.add_argument("--allocation", default=None, help="ALLOCATION.yaml (default <root>/ALLOCATION.yaml)")
    parser.add_argument("--out", default=None,
                        help=f"output .json, under --root (default <root>/{DEFAULT_SUBDIR}/hw_<serial-hash>.json)")
    parser.add_argument("--dry-run", action="store_true",
                        help="run every refusal check, print the plan and exit; no PySpin, no lock, no file")
    parser.add_argument("--root", default=alloc.DEFAULT_ROOT, help=f"run root (default {alloc.DEFAULT_ROOT})")
    parser.add_argument("--no-streaming", action="store_true",
                        help="skip BeginAcquisition/EndAcquisition: idle access modes only")
    parser.add_argument("--keep-identity", action="store_true",
                        help="do not redact values that identify the camera (serial, MAC address)")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing --out")
    parser.add_argument("--iface", default=safety.CAMERA_NIC, help=f"camera NIC (default {safety.CAMERA_NIC})")
    parser.add_argument("--sim-rig", default=None, help="simulation: fake_pyspin rig (JSON); needs MCT_NO_HW=1")
    parser.add_argument("--sim-host", default=None,
                        help="simulation: host fixtures (JSON: proc_root, sys_root, iface)")
    parser.add_argument("--configs-dir", default=config_scan.PRODUCTION_CONFIGS,
                        help="simulation: directory scanned for production configs")
    return parser


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    request = DumpRequest(serial=args.serial, out=os.path.abspath(args.out) if args.out else None, root=args.root,
                          allocation_path=args.allocation, dry_run=args.dry_run, streaming=not args.no_streaming,
                          keep_identity=args.keep_identity, overwrite=args.overwrite, iface=args.iface,
                          sim_rig=args.sim_rig, sim_host=args.sim_host, configs_dir=args.configs_dir)
    try:
        return DumpRun(request).run()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
