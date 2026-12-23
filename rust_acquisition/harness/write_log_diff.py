"""H1 primary criterion: write-log equality between the Python reference and the Rust engine (plan §8 L-D H1; WP61).

FLIR registers are volatile but survive ``DeInit``/``Init``, so a settings dump
taken after one stack configured a camera hides every write the other stack
omits.  H1 therefore compares what each stack **wrote**: every node write and
command, per camera, as ``(nodemap kind, node, value, order)``, over
configure / start / teardown, with action keys compared after the test-mode
remap.  This module is pure: it reads two log files and never touches a camera.

Inputs
------
Python side (written by :mod:`run_python_engine` / ``settings_diff python-arm``):

* ``python_write_log.jsonl`` - the :mod:`pyspin_guard` audit log, one JSON
  object per line: ``{"seq", "scope": "cam:<serial>" | "iface:<n>" | "system",
  "op": "write" | "write_int" | "exec" | "Init" | "BeginAcquisition" | ...,
  "decision": "allow" | "deny" | "error", "phase", "map", "node", "value"}``.
  A line with decision ``error`` and ``ref: <seq>`` marks a write the SDK
  rejected; it is dropped from the comparison, as in ``Guard.write_log``.
* or a ``REPORT.json`` with ``write_log`` (per serial) and ``interface_write_log``.

Rust side (written by ``rs_engine --write-log``,
``crates/acquisition-hw/src/write_log.rs``):

* JSON lines mirroring ``spinnaker::WrapperEvent`` in the form ``hwprobe``
  already uses (``crates/hwprobe/src/report.rs: LoggedEvent``):
  ``{"seq", "op": "write" | "execute" | "init" | "denied" | "discover" |
  "update_cameras", "kind": "camera" | "tl_device" | "tl_stream" | "iface_tl" |
  "system_tl", "serial": "<serial>" | null, "target": "<node>", "value": ...}``
  plus ``"phase"``: ``rs_engine`` always writes one (``construct``,
  ``configure``, ``idle``, ``start``, ``run``, ``watchdog`` for its between-run
  PTP samples and for the ``status`` command, ``close``, ``restore``;
  ``session.rs: phase``, ``runner.rs: ptp_sample``, ``spin_real.rs:
  pre_deinit``); a log without any phase is still accepted (see below).  ``value`` may be a JSON value or its text form (``"9000"``,
  ``"true"``); both compare equal to the Python value.  ``node`` is accepted
  for ``target``.
* a JSON document ``{"events": [...]}`` with the same objects, or the guard's
  own format (so a Python log can stand in for the Rust one in simulations).

What is compared
----------------
* Per camera (serial) and for the interface (all ``iface:*`` scopes merged,
  because the Rust log has no interface index): the ordered list of
  ``(map, node, kind, value)`` with ``kind`` in ``write`` / ``exec``.
  ``SetIntValue`` (``write_int``) counts as a write.  Global order across
  cameras is **not** compared: Python configures cameras in parallel threads
  (plan Appendix D.9).
* The H1 phases ``configure``, ``start`` and ``run`` (``run`` holds the
  recorder's own level-1 latches and its teardown script) are compared
  operation by operation.  If the Rust log carries no phases, the whole Rust
  log is compared with the Python H1 phases as one sequence per scope and a
  note is recorded; harness-side operations must then be absent from the Rust
  log.
* **No write passes unseen.**  In a phased log every operation outside the H1
  phases (``rs_engine``: ``construct`` / ``idle`` / ``watchdog`` / ``close`` / ``restore``;
  the guard: ``setup`` / ``watchdog`` / ``dump`` / ``close`` / ``restore``)
  must be one of the two things the harness side is allowed to do, on a
  compared camera:

  - phase ``restore``: a camera-nodemap *write* of a node this stack wrote
    earlier in the run on that camera, of that node's selector, or of
    ``TriggerMode`` (the §9.3 leave-as-found script); never
    ``GevSCPSPacketSize`` or ``GevIEEE1588``, which are excluded from the
    restore.  The restore's order and read-backs are checked by
    ``settings_diff.check_restore_report``;
  - any other phase: the *command* ``GevIEEE1588DataSetLatch`` or
    ``TimestampLatch`` (the between-run PTP samples).  Their counts per
    camera are reported; a different count is a note, not a failure.

  Anything else - a write in ``teardown``, ``record`` or ``idle``, an
  operation without a phase, an interface write outside the H1 phases - is a
  failure, on either side.  A write to a scope that is not a compared camera,
  the interface or the system is a failure in every phase.
* Values: booleans, numbers (``15000`` == ``15000.0``) and strings; text forms
  of booleans and numbers are parsed.
* Refused operations (``denied`` / decision ``deny``) never reached a camera:
  they are counted per side and noted, not compared.
* Safety assertion on both logs, in the compared phases: no camera ``Action*Key/Mask`` and no interface
  ``GevAction{DeviceKey,GroupKey,GroupMask}`` write carries anything but the
  test-mode remap value (``harness/policy_table.json: test_remap``).
* Expected-content assertions on the Python log (they catch a broken reference
  run, not a Rust defect): ``GevSCPSPacketSize = 9000`` and ``GevSCPD = 25000``
  are written on every camera during configure.

Exit status: 0 equal, 1 different, 2 usage or unreadable input.

Usage::

    python3 -m rust_acquisition.harness.write_log_diff diff \\
        --python <run>/python_write_log.jsonl --rust <run>/rust_write_log.jsonl \\
        [--serials 21182016,22343864] [--out <run>/WRITE_LOG_DIFF.json]
    python3 -m rust_acquisition.harness.write_log_diff synth \\
        --python <run>/python_write_log.jsonl --out <run>/rust_write_log.jsonl   # simulation fixture

Tests: ``rust_acquisition/harness/tests/test_wp61_write_log_diff.py``.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
POLICY_TABLE_PATH = os.path.join(HERE, "policy_table.json")

#: The phases whose writes H1 compares (``run_python_engine.H1_PHASES``).
H1_PHASES = ("configure", "start", "run")
IFACE = "iface"
#: Map names: the guard's node-op log says ``tl_interface`` / ``tl_system``; the Rust policy kinds
#: say ``iface_tl`` / ``system_tl``.  Both are normalised to the Rust names.
MAP_NAMES = {"tl_interface": "iface_tl", "tl_system": "system_tl"}
#: node -> key in ``policy_table.json: test_remap``.
ACTION_KEY_NODES = {
    "ActionDeviceKey": "device_key", "ActionGroupKey": "group_key", "ActionGroupMask": "group_mask",
    "GevActionDeviceKey": "device_key", "GevActionGroupKey": "group_key", "GevActionGroupMask": "group_mask",
}
#: Writes the Python reference must show on every camera in ``configure`` (plan H1, §9.6).
EXPECTED_CONFIGURE = (("GevSCPSPacketSize", 9000), ("GevSCPD", 25000))
#: The phase of the harness-side leave-as-found script (``pyspin_guard.Guard.restoring``,
#: ``acquisition-hw/src/spin_real.rs: pre_deinit``).
RESTORE_PHASE = "restore"
#: Never restored (``restore.EXCLUDED``, plan §9.3): a restore-phase write of these is a defect.
RESTORE_EXCLUDED = frozenset({"GevSCPSPacketSize", "GevIEEE1588"})
#: ``restore.SELECTOR_OF``: the selector a restore may move to put a node back.
SELECTOR_OF = {
    "LineMode": "LineSelector", "V3_3Enable": "LineSelector", "ChunkEnable": "ChunkSelector",
    "SerialPortSource": "SerialPortSelector", "SerialPortBaudRate": "SerialPortSelector",
    "SerialPortDataBits": "SerialPortSelector", "SerialPortStopBits": "SerialPortSelector",
    "SerialPortParity": "SerialPortSelector",
    "TriggerMode": "TriggerSelector", "TriggerSource": "TriggerSelector",
    "TriggerActivation": "TriggerSelector", "TriggerOverlap": "TriggerSelector",
}
#: Camera commands the harness side may execute outside the H1 phases (between-run PTP samples).
HARNESS_LATCHES = frozenset({"GevIEEE1588DataSetLatch", "TimestampLatch"})
EXIT_EQUAL, EXIT_DIFFERENT, EXIT_USAGE = 0, 1, 2
SCHEMA = "mct-write-log-diff"


class WriteLogError(Exception):
    """A log could not be read or is not in a known format."""


@dataclass(frozen=True)
class Op:
    """One node write or command, normalised."""

    scope: str  # serial, or "iface", or "system"
    map: str
    node: str
    kind: str  # "write" | "exec"
    value: Any  # canonical value (see canon); None for commands
    phase: Optional[str]
    raw_value: Any = None

    def key(self) -> tuple:
        return (self.map, self.node, self.kind, self.value)

    def text(self) -> str:
        where = f"{self.map}:{self.node}"
        return f"exec {where}" if self.kind == "exec" else f"write {where} = {self.raw_value!r}"


def canon(value: Any) -> Any:
    """A comparable form of a written value: ``("b", bool)``, ``("n", float)`` or ``("s", str)``."""
    if value is None:
        return None
    if isinstance(value, bool):
        return ("b", value)
    if isinstance(value, (int, float)):
        return ("n", float(value))
    text = str(value)
    if text in ("true", "True"):
        return ("b", True)
    if text in ("false", "False"):
        return ("b", False)
    try:
        return ("n", float(int(text, 0)))
    except ValueError:
        pass
    try:
        return ("n", float(text))
    except ValueError:
        return ("s", text)


def load_remap(path: str = POLICY_TABLE_PATH) -> dict:
    """The test-mode action-key values, ``{"device_key": ..., "group_key": ..., "group_mask": ...}``."""
    with open(path, "r", encoding="utf-8") as handle:
        return {key: int(value) for key, value in json.load(handle)["test_remap"].items()}


# --------------------------------------------------------------------------------------
# Loading and normalising
# --------------------------------------------------------------------------------------


def load_entries(path: str) -> list:
    """The raw log entries of ``path`` (JSON lines, a JSON list, or a JSON report), in order."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            text = handle.read()
    except OSError as exc:
        raise WriteLogError(f"{path}: {exc}") from exc
    stripped = text.lstrip()
    if not stripped:
        return []
    try:
        if stripped[0] == "[":
            return _entry_list(json.loads(text), path)
        if stripped[0] == "{" and "\n{" not in stripped.rstrip():
            document = json.loads(text)
            if isinstance(document, dict) and "op" not in document:
                return _from_document(document, path)
            return [document]
        return _entry_list([json.loads(line) for line in text.splitlines() if line.strip()], path)
    except json.JSONDecodeError as exc:
        raise WriteLogError(f"{path}: not JSON or JSON lines ({exc})") from exc


def _entry_list(entries: Any, path: str) -> list:
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise WriteLogError(f"{path}: expected a list of JSON objects")
    return entries


def _from_document(document: Mapping, path: str) -> list:
    if isinstance(document.get("events"), list):
        return _entry_list(document["events"], path)
    if isinstance(document.get("write_log"), dict):  # a run_python_engine REPORT.json
        entries: list = []
        for serial in sorted(document["write_log"]):
            entries.extend(document["write_log"][serial])
        entries.extend(document.get("interface_write_log") or [])
        return _entry_list(entries, path)
    raise WriteLogError(f"{path}: a JSON object without 'events' or 'write_log'")


def _scope(entry: Mapping) -> Optional[str]:
    scope = entry.get("scope")
    if isinstance(scope, str):
        if scope.startswith("cam:"):
            return scope[4:]
        if scope.startswith("iface"):
            return IFACE
        return scope
    serial = entry.get("serial")
    if serial is not None:
        return str(serial)
    kind = entry.get("kind") or entry.get("map")
    if kind in ("iface_tl", "tl_interface"):
        return IFACE
    if kind in ("system_tl", "tl_system"):
        return "system"
    return None


#: Nodes whose written value is a per-run quantity (GevActionTime = camera clock now + start delay,
#: found on hardware 2026-12-09): both stacks must write them, but the value cannot match.
PER_RUN_VALUE_NODES = frozenset({"GevActionTime"})


def normalise(entries: Iterable[Mapping]) -> list:
    """The node writes and commands of a raw log that reached the SDK, as :class:`Op`, in order."""
    entries = list(entries)
    failed = {e.get("ref") for e in entries if e.get("decision") == "error" and e.get("ref") is not None}
    out = []
    for entry in entries:
        op = str(entry.get("op", "")).lower()
        if op in ("write", "write_int"):
            kind = "write"
        elif op in ("exec", "execute"):
            kind = "exec"
        else:
            continue  # init, discover, markers, denials
        if entry.get("decision", "allow") != "allow":
            continue
        if entry.get("seq") is not None and entry.get("seq") in failed and "decision" in entry:
            continue
        node = entry.get("node", entry.get("target"))
        map_name = entry.get("map", entry.get("kind"))
        scope = _scope(entry)
        if node is None or map_name is None or scope is None:
            raise WriteLogError(f"log entry without node, map or scope: {dict(entry)!r}")
        raw = entry.get("value") if kind == "write" else None
        if kind == "write" and "value" not in entry:
            raise WriteLogError(f"write without a value: {dict(entry)!r}")
        value = canon(raw)
        if kind == "write" and str(node) in PER_RUN_VALUE_NODES:
            value = "<per-run>"  # compared as "written", not by value
        out.append(Op(scope=scope, map=MAP_NAMES.get(map_name, map_name), node=str(node), kind=kind,
                      value=value, phase=entry.get("phase"), raw_value=raw))
    return out


def markers(entries: Iterable[Mapping]) -> dict:
    """``serial -> ["BeginAcquisition", "EndAcquisition", ...]`` if the log carries stream markers."""
    out: dict = {}
    for entry in entries:
        op = str(entry.get("op", "")).replace("_", "").lower()
        if op in ("beginacquisition", "endacquisition") and entry.get("decision", "allow") == "allow":
            scope = _scope(entry)
            if scope is not None:
                out.setdefault(scope, []).append("BeginAcquisition" if op.startswith("begin") else "EndAcquisition")
    return out


# --------------------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------------------


def _by_scope(ops: Sequence[Op]) -> dict:
    out: dict = {}
    for op in ops:
        out.setdefault(op.scope, []).append(op)
    return out


def _sequence_diff(python: Sequence[Op], rust: Sequence[Op]) -> list:
    """Human-readable differences between two op sequences (empty if equal)."""
    a, b = [op.key() for op in python], [op.key() for op in rust]
    if a == b:
        return []
    out = []
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        out.append({"at_python_index": i1, "at_rust_index": j1,
                    "python_only": [op.text() for op in python[i1:i2]],
                    "rust_only": [op.text() for op in rust[j1:j2]]})
    return out


def _check_remap(ops: Sequence[Op], remap: Mapping[str, int], side: str) -> list:
    problems = []
    for op in ops:
        key = ACTION_KEY_NODES.get(op.node)
        if key is None or op.kind != "write" or op.map not in ("camera", "iface_tl"):
            continue
        if op.value != ("n", float(remap[key])):
            problems.append(f"{side}: {op.scope} {op.text()} is not the test-mode remap value "
                            f"{remap[key]:#x} ({op.phase or 'no phase'})")
    return problems


def denied_count(entries: Iterable[Mapping]) -> int:
    """Operations the policy refused (they never reached a camera)."""
    return sum(1 for e in entries if str(e.get("op", "")).lower() == "denied" or e.get("decision") == "deny")


def check_outside(ops: Sequence[Op], phases: Sequence[str], cameras: Sequence[str], side: str) -> dict:
    """Police a phased log's operations outside the compared ``phases`` (see the module docs).

    Returns ``{"failures": [...], "restore_ops": {serial: n}, "latches": {serial: n},
    "phases": {phase: n}}``.  ``ops`` is the whole normalised log, in order.
    """
    failures: list = []
    restore_ops: dict = {}
    latches: dict = {}
    seen_phases: dict = {}
    written: dict = {}  # camera -> camera-map nodes written outside the restore, so far
    for op in ops:
        if op.phase != RESTORE_PHASE and op.kind == "write" and op.map == "camera":
            written.setdefault(op.scope, set()).add(op.node)
        if op.phase in phases:
            continue
        where = f"{side}: {op.scope} {op.text()}"
        if op.phase is None:
            failures.append(f"{where} carries no phase in a phased log: it cannot be attributed and is not "
                            "compared")
            continue
        seen_phases[op.phase] = seen_phases.get(op.phase, 0) + 1
        if op.scope not in cameras:
            failures.append(f"{where} in phase {op.phase!r}: outside the compared phases only compared cameras "
                            "may be touched (restore, PTP latches)")
        elif op.phase == RESTORE_PHASE:
            mine = written.get(op.scope, set())
            allowed = mine | {SELECTOR_OF[n] for n in mine if n in SELECTOR_OF} | {"TriggerMode", "TriggerSelector"}
            if op.kind != "write" or op.map != "camera":
                failures.append(f"{where} in phase 'restore': the restore only writes camera nodes")
            elif op.node in RESTORE_EXCLUDED:
                failures.append(f"{where} in phase 'restore': {op.node} is excluded from the restore (plan §9.3)")
            elif op.node not in allowed:
                failures.append(f"{where} in phase 'restore': this run never wrote {op.node} on {op.scope}, so "
                                "there is nothing to restore")
            else:
                restore_ops[op.scope] = restore_ops.get(op.scope, 0) + 1
        elif op.kind == "exec" and op.map == "camera" and op.node in HARNESS_LATCHES:
            latches[op.scope] = latches.get(op.scope, 0) + 1
        else:
            failures.append(f"{where} in phase {op.phase!r}: not compared with the other stack (the compared "
                            f"phases are {list(phases)}) and not an allowed harness operation (a restore write "
                            "in phase 'restore', a PTP latch command)")
    return {"failures": failures, "restore_ops": restore_ops, "latches": latches, "phases": seen_phases}


def compare(python_entries: Sequence[Mapping], rust_entries: Sequence[Mapping],
            serials: Optional[Iterable[str]] = None, phases: Sequence[str] = H1_PHASES,
            remap: Optional[Mapping[str, int]] = None, expect_configure: bool = True) -> dict:
    """Compare two raw logs; returns the diff report (``report["equal"]`` is the verdict)."""
    remap = load_remap() if remap is None else remap
    python_all, rust_all = normalise(python_entries), normalise(rust_entries)
    python_phased = any(op.phase is not None for op in python_all)
    rust_phased = any(op.phase is not None for op in rust_all)
    # In a phased log an operation without a phase is a failure (check_outside), never silently compared.
    python_ops = [op for op in python_all if op.phase in phases] if python_phased else list(python_all)
    rust_ops = [op for op in rust_all if op.phase in phases] if rust_phased else list(rust_all)
    notes, failures = [], []
    if not rust_phased:
        notes.append("the Rust log carries no phases: each scope is compared as one sequence, and any "
                     "harness-side operation in the Rust log (watchdog latch, restore) shows up as a difference")
    if not python_phased:
        notes.append("the Python log carries no phases: every entry is compared")
        if rust_phased and python_all:
            failures.append("the Rust log carries phases and the Python log none: the two cannot be aligned "
                            "phase by phase (the Python log must be the pyspin_guard audit log)")

    py_scopes, rs_scopes = _by_scope(python_ops), _by_scope(rust_ops)
    if serials is not None:
        wanted = [str(s) for s in serials]
    else:
        wanted = sorted(s for s in {op.scope for op in python_all + rust_all} if s not in (IFACE, "system"))
    scopes = wanted + [IFACE] + (["system"] if "system" in py_scopes or "system" in rs_scopes else [])
    # Every operation of both logs, whatever its phase: nothing outside the compared cameras.
    for side, ops in (("python", python_all), ("rust", rust_all)):
        stray = sorted({op.scope for op in ops if op.scope not in wanted and op.scope not in (IFACE, "system")})
        if stray:
            failures.append(f"{side}: writes to scopes outside the compared cameras: {stray}")
    outside = {side: check_outside(ops, phases, wanted, side) if phased else
               {"failures": [], "restore_ops": {}, "latches": {}, "phases": {}}
               for side, ops, phased in (("python", python_all, python_phased), ("rust", rust_all, rust_phased))}
    for part in outside.values():
        failures.extend(part.pop("failures"))
    if python_phased and rust_phased:
        for name, text in (("latches", "harness PTP/timestamp latch commands outside the compared phases"),
                           ("restore_ops", "restore writes")):
            if outside["python"][name] != outside["rust"][name]:
                notes.append(f"{text} differ in number: python {outside['python'][name]}, rust "
                             f"{outside['rust'][name]} (allowed; the restore itself is checked from REPORT.json)")
    denied = {"python": denied_count(python_entries), "rust": denied_count(rust_entries)}
    if any(denied.values()):
        notes.append(f"operations refused by the policy (never sent to a camera, not compared): {denied}")

    per_scope: dict = {}
    for scope in scopes:
        py, rs = py_scopes.get(scope, []), rs_scopes.get(scope, [])
        entry: dict = {"python_ops": len(py), "rust_ops": len(rs), "phases": {}, "equal": True}
        if scope not in (IFACE, "system") and not py:
            failures.append(f"{scope}: the Python log has no writes for this camera in phases {list(phases)}")
        groups = [(phase, [o for o in py if o.phase == phase], [o for o in rs if o.phase == phase])
                  for phase in phases] if rust_phased else [("all", py, rs)]
        for phase, a, b in groups:
            diff = _sequence_diff(a, b)
            same_multiset = sorted(map(repr, (o.key() for o in a))) == sorted(map(repr, (o.key() for o in b)))
            entry["phases"][phase] = {"python_ops": len(a), "rust_ops": len(b), "equal": not diff,
                                      "order_only": bool(diff) and same_multiset, "differences": diff}
            if diff:
                entry["equal"] = False
                kind = "same writes in a different order" if same_multiset else "different writes"
                failures.append(f"{scope} [{phase}]: {kind} ({len(diff)} differing block(s))")
        per_scope[scope] = entry

    # The harness restore writes a camera's *found* keys back (phase "restore"): only the compared
    # phases must carry the remap.
    failures.extend(_check_remap(python_ops, remap, "python"))
    failures.extend(_check_remap(rust_ops, remap, "rust"))
    if expect_configure:
        for serial in wanted:
            written = {(o.node, o.value) for o in py_scopes.get(serial, [])
                       if (o.phase == "configure" or not python_phased) and o.map == "camera"}
            for node, value in EXPECTED_CONFIGURE:
                if (node, canon(value)) not in written:
                    failures.append(f"python: {serial} never writes {node} = {value} during configure "
                                    "(the reference run is not the production init script)")

    py_marks, rs_marks = markers(python_entries), markers(rust_entries)
    marker_report = None
    if py_marks and rs_marks:
        marker_report = {s: {"python": py_marks.get(s, []), "rust": rs_marks.get(s, [])} for s in wanted}
        for serial, pair in marker_report.items():
            if pair["python"] != pair["rust"]:
                failures.append(f"{serial}: stream markers differ: python {pair['python']}, rust {pair['rust']}")
    else:
        notes.append("stream markers (BeginAcquisition/EndAcquisition) are not in both logs and were not compared")

    return {"schema": SCHEMA, "version": 1, "equal": not failures, "serials": wanted, "phases": list(phases),
            "rust_log_has_phases": rust_phased, "python_log_has_phases": python_phased,
            "scopes": per_scope, "outside_compared_phases": outside, "denied": denied, "markers": marker_report,
            "failures": failures, "notes": notes,
            "limitations": ["GevSCPSPacketSize and GevIEEE1588 cannot be poisoned under plan §9.3; for them only "
                            "this write log proves the write (and GevIEEE1588 is written only when a camera is "
                            "found with PTP off inside a production-idle window)"]}


def compare_files(python_path: str, rust_path: str, **kwargs) -> dict:
    report = compare(load_entries(python_path), load_entries(rust_path), **kwargs)
    report["python_log"], report["rust_log"] = os.path.abspath(python_path), os.path.abspath(rust_path)
    return report


def format_report(report: Mapping) -> str:
    lines = [f"H1 write-log equality: {'EQUAL' if report['equal'] else 'DIFFERENT'} "
             f"(cameras {', '.join(report['serials']) or '-'}; phases {', '.join(report['phases'])})"]
    for scope, entry in report["scopes"].items():
        lines.append(f"  {scope}: python {entry['python_ops']} ops, rust {entry['rust_ops']} ops, "
                     f"{'equal' if entry['equal'] else 'DIFFERENT'}")
        for phase, part in entry["phases"].items():
            for block in part["differences"]:
                lines.append(f"    [{phase}] at python #{block['at_python_index']} / rust #{block['at_rust_index']}:")
                lines.extend(f"      - python only: {text}" for text in block["python_only"])
                lines.extend(f"      + rust only:   {text}" for text in block["rust_only"])
    for side, part in (report.get("outside_compared_phases") or {}).items():
        if part.get("phases"):
            lines.append(f"  {side} outside the compared phases: {part['phases']} "
                         f"(restore writes {sum(part['restore_ops'].values())}, "
                         f"latches {sum(part['latches'].values())})")
    lines.extend(f"  FAIL: {failure}" for failure in report["failures"])
    lines.extend(f"  note: {note}" for note in report["notes"])
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Simulation fixture: a Rust-format log synthesised from a Python log
# --------------------------------------------------------------------------------------


def _text_value(value: Any) -> str:
    """``hwprobe``'s ``value_text``: how the Rust wrapper prints a written value."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def synthesize_rust_log(python_entries: Iterable[Mapping], phases: bool = True, text_values: bool = True) -> list:
    """A Rust-format (``LoggedEvent``) write log holding the same operations as a Python audit log.

    This is the stand-in for ``rs_engine --write-log`` in simulations (no
    Spinnaker fake sits under ``rs_engine``): it exercises the format
    conversion, not the engine.  ``Init`` and the stream markers are carried
    over; denied and failed operations are not.
    """
    entries = list(python_entries)
    failed = {e.get("ref") for e in entries if e.get("decision") == "error"}
    out = []
    for entry in entries:
        if entry.get("decision", "allow") != "allow" or entry.get("seq") in failed:
            continue
        op = entry.get("op")
        scope = _scope(entry)
        serial = scope if scope not in (IFACE, "system", None) else None
        event: Optional[dict] = None
        if op in ("write", "write_int", "exec"):
            map_name = MAP_NAMES.get(entry["map"], entry["map"])
            event = {"op": "write" if op != "exec" else "execute", "kind": map_name, "serial": serial,
                     "target": entry["node"]}
            if op != "exec":
                event["value"] = _text_value(entry["value"]) if text_values else entry["value"]
        elif op == "Init":
            event = {"op": "init", "kind": "camera", "serial": serial, "target": "Init"}
        elif op in ("BeginAcquisition", "EndAcquisition"):
            event = {"op": "begin_acquisition" if op.startswith("Begin") else "end_acquisition", "kind": "camera",
                     "serial": serial, "target": op}
        if event is None:
            continue
        event["seq"] = len(out)
        if phases and entry.get("phase") is not None:
            event["phase"] = entry["phase"]
        out.append(event)
    return out


def write_jsonl(path: str, entries: Iterable[Mapping]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry) + "\n")
    os.replace(path + ".tmp", path)


def write_json(path: str, document: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, default=repr)
        handle.write("\n")
    os.replace(path + ".tmp", path)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="write_log_diff", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    diff = sub.add_parser("diff", help="compare a Python and a Rust write log (reads files only)")
    diff.add_argument("--python", required=True, help="python_write_log.jsonl or REPORT.json of the Python arm")
    diff.add_argument("--rust", required=True, help="the Rust write log (rs_engine --write-log)")
    diff.add_argument("--serials", default=None, help="comma-separated cameras to compare (default: all in the logs)")
    diff.add_argument("--phases", default=",".join(H1_PHASES), help="phases to compare (default configure,start,run)")
    diff.add_argument("--out", default=None, help="write the JSON diff report here")
    diff.add_argument("--no-expected-content", action="store_true",
                      help="skip the check that the Python log holds the production init script's writes")
    synth = sub.add_parser("synth", help="simulation: write a Rust-format log holding a Python log's operations")
    synth.add_argument("--python", required=True)
    synth.add_argument("--out", required=True)
    synth.add_argument("--no-phases", action="store_true", help="omit the phase field")
    return parser


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "synth":
            write_jsonl(args.out, synthesize_rust_log(load_entries(args.python), phases=not args.no_phases))
            print(f"wrote {args.out}")
            return EXIT_EQUAL
        serials = [s for s in args.serials.split(",") if s] if args.serials else None
        report = compare_files(args.python, args.rust, serials=serials,
                               phases=tuple(p for p in args.phases.split(",") if p),
                               expect_configure=not args.no_expected_content)
    except WriteLogError as exc:
        print(f"write_log_diff: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if args.out:
        write_json(args.out, report)
    print(format_report(report))
    return EXIT_EQUAL if report["equal"] else EXIT_DIFFERENT


if __name__ == "__main__":
    sys.exit(main())
