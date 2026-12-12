"""H1 secondary criterion: the poison plan for the poisoned dump diff (plan §8 L-D H1, §9.3; WP61).

**Status in v1: planned and tested on fakes, not run on hardware.**  Plan §14.3
cuts the poisoned dump diff from the first pass (X14): write-log equality
(:mod:`write_log_diff`) already proves that both stacks make the same writes,
and poisoning is a second set of camera writes with its own risk.  This module
therefore has **no command that touches a camera**.  It provides

* the **plan**: for every camera-nodemap node the init script writes, a value
  that differs from the script's, so that a later dump shows whether the stack
  under test really wrote the node (a dump taken after the *other* stack
  configured the camera would hide an omitted write);
* the **limitation record** H1 must carry: ``GevSCPSPacketSize`` and
  ``GevIEEE1588`` cannot be poisoned under §9.3 (their found values are the
  post-Init gate, and they are excluded from the restore set), and the action
  keys cannot be poisoned in test mode (the guard admits only the remap
  values), so for these nodes **only the write log proves the write**;
* :func:`apply`, which writes a plan through a :class:`restore.CameraPort`
  with a snapshot taken before every write (so the §9.3 restore returns each
  poisoned node to its found value) and a read-back after it.  It is exercised
  on in-memory cameras only.  Wiring it into both arms (between ``Init`` and
  configure, alternating which stack runs first, >= 2 repetitions per camera)
  is the deferred part and needs a pre-configure hook in ``rs_engine``.

The script values come from a Python write log (the ``configure`` phase of a
:mod:`run_python_engine` run on the same YAML, real or simulated), not from a
re-implementation of the init script::

    python3 -m rust_acquisition.harness.poison plan \\
        --write-log <run>/python_write_log.jsonl [--serial 21182016] [--out POISON_PLAN.json]

Exit status: 0 a plan was written, 2 usage or unreadable input.

Tests: ``rust_acquisition/harness/tests/test_wp61_poison.py``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rust_acquisition.harness import restore, write_log_diff  # noqa: E402

SCHEMA = "mct-poison-plan"
EXIT_OK, EXIT_USAGE = 0, 2

#: Never poisoned, with the reason that goes into the H1 report.
NON_POISONABLE = {
    "GevSCPSPacketSize": "found value is the §9.2 post-Init gate (9000) and is excluded from the §9.3 restore set",
    "GevIEEE1588": "PTP may not be disturbed on the production network (§9.3); excluded from the restore set",
    "ActionDeviceKey": "test mode admits only the remap value (§9.3 action-key remap)",
    "ActionGroupKey": "test mode admits only the remap value (§9.3 action-key remap)",
    "ActionGroupMask": "test mode admits only the remap value (§9.3 action-key remap)",
    "V3_3Enable": "a GPIO output is never driven to a value the production script does not drive (§9.3 GPIO)",
    "LineMode": "a GPIO line direction is never changed beyond the production script (§9.3 GPIO)",
    "UserSetSelector": "never iterated or written (plan H1)",
}
#: Selectors are moved only to reach the nodes under them; they are not poison targets themselves.
SELECTORS = restore.SELECTORS
#: Enumeration nodes: the alternatives a poison value is chosen from (first one that differs).
ENUM_ALTERNATIVES = {
    "GainAuto": ("Off", "Continuous"),
    "ExposureAuto": ("Off", "Continuous"),
    "TriggerMode": ("Off", "On"),
    "TriggerSource": ("Software", "Action0", "Line0"),
    "TriggerActivation": ("RisingEdge", "FallingEdge"),
    "TriggerOverlap": ("Off", "ReadOut"),
    "SerialPortSource": ("Off", "Line3"),
    "SerialPortParity": ("None", "Even"),
    "SerialPortStopBits": ("Bits1", "Bits2"),
    "SerialPortDataBits": ("8", "7"),
    "SerialPortBaudRate": ("Baud115200", "Baud9600"),
}
#: Numeric nodes: candidate poison values inside every model's valid range (first one that differs).
NUMBER_ALTERNATIVES = {
    "ExposureTime": (5000.0, 6000.0),
    "GevSCPD": (20000, 21000),
    "BinningHorizontal": (2, 1),
    "BinningVertical": (2, 1),
}


class PoisonError(Exception):
    """A plan could not be built or applied."""


def poison_value(node: str, script_value: Any) -> Optional[Any]:
    """A valid value for ``node`` that differs from ``script_value``; ``None`` if none is known."""
    if isinstance(script_value, bool):
        return not script_value
    if node in ENUM_ALTERNATIVES and isinstance(script_value, str):
        return next((v for v in ENUM_ALTERNATIVES[node] if v != script_value), None)
    if node in NUMBER_ALTERNATIVES and isinstance(script_value, (int, float)):
        return next((v for v in NUMBER_ALTERNATIVES[node] if not restore.same_value(v, script_value)
                     and float(v) != float(script_value)), None)
    return None


def plan_from_write_log(entries: Iterable[Mapping], serial: Optional[str] = None,
                        phases: Sequence[str] = ("configure",)) -> dict:
    """The poison plan of one camera from a write log (guard or Rust format).

    For every ``(node, selector value)`` the script writes in ``phases`` on the
    camera nodemap: the **last** value written there and a different one.  The
    plan lists the targets in first-write order; nodes without a known poison
    value and the non-poisonable nodes are listed separately, never dropped.
    """
    ops = [op for op in write_log_diff.normalise(entries)
           if op.kind == "write" and op.map == "camera" and (op.phase in phases or op.phase is None)]
    serials = sorted({op.scope for op in ops if op.scope not in (write_log_diff.IFACE, "system")})
    if serial is None:
        if len(serials) != 1:
            raise PoisonError(f"the log holds cameras {serials}: name one with --serial")
        serial = serials[0]
    serial = str(serial)
    if serial not in serials:
        raise PoisonError(f"the log has no camera-nodemap write for {serial} in phases {list(phases)}")

    selector_now: dict = {}
    last: dict = {}  # (node, selector value) -> script value, in first-write order
    for op in ops:
        if op.scope != serial:
            continue
        if op.node in SELECTORS:
            # A selector moved with SetIntValue (a number in either log format) is not known by name:
            # nodes written under it are skipped.
            selector_now[op.node] = op.raw_value if (op.value or ("", ""))[0] == "s" else None
            continue
        selector = restore.SELECTOR_OF.get(op.node)
        last[(op.node, selector_now.get(selector) if selector else None)] = op.raw_value

    targets, skipped, limitations = [], [], []
    for (node, selected), script in last.items():
        selector = restore.SELECTOR_OF.get(node)
        where = {"node": node, "selector": selector, "selector_value": selected, "script_value": script}
        if node in NON_POISONABLE:
            limitations.append(dict(where, reason=NON_POISONABLE[node]))
            continue
        if selector is not None and selected is None:
            skipped.append(dict(where, reason="written under a selector entry the log does not name (never "
                                              "set by the script, or set with SetIntValue)"))
            continue
        value = poison_value(node, script)
        if value is None:
            skipped.append(dict(where, reason="no poison value is known for this node"))
            continue
        targets.append(dict(where, poison_value=value))
    return {"schema": SCHEMA, "version": 1, "serial": serial, "phases": list(phases), "targets": targets,
            "skipped": skipped, "non_poisonable": limitations,
            "v1_status": "not applied on hardware: the poisoned dump diff is cut for v1 (plan §14.3, X14)",
            "limitation": limitation_text(limitations)}


def limitation_text(limitations: Sequence[Mapping] = ()) -> str:
    """The sentence the H1 report records (plan H1: "this limitation is recorded in the report")."""
    nodes = sorted({entry["node"] for entry in limitations} | {"GevSCPSPacketSize", "GevIEEE1588"})
    return (f"{', '.join(nodes)} cannot be poisoned under plan §9.3; for them only the write log proves the "
            "write, and a settings dump cannot show an omitted one")


def apply(port: restore.CameraPort, snapshot: restore.CameraSnapshot, plan: Mapping,
          log: Optional[Callable[[dict], None]] = None) -> dict:
    """Write a plan's poison values through ``port`` (snapshot first, read-back after).

    Every write, selector moves included, is recorded with its found value in
    ``snapshot`` before it is made, so :func:`restore.restore_camera` undoes
    it.  A failed write is recorded and does not stop the remaining ones.  A
    node in :data:`NON_POISONABLE` is refused even if a hand-edited plan
    names it.  Returns ``{"ok", "written", "failures"}``.
    """
    written, failures = [], []

    def write(node: str, value: Any) -> bool:
        if node in NON_POISONABLE:
            failures.append(f"{node}: refused ({NON_POISONABLE[node]})")
            return False
        try:
            snapshot.before_write(node, value, lambda: port.read(node), port.read)
            port.write(node, value)
            back = port.read(node)
        except Exception as exc:  # noqa: BLE001 - recorded; the remaining targets still run
            failures.append(f"{node} = {value!r}: {type(exc).__name__}: {exc}")
            return False
        entry = {"node": node, "value": value, "read_back": back}
        written.append(entry)
        if log is not None:
            log(entry)
        if not restore.same_value(value, back):
            failures.append(f"{node}: wrote {value!r}, read back {back!r}")
            return False
        return True

    if port.is_streaming():
        raise PoisonError("the camera is streaming: poison only between Init and configure")
    for target in plan.get("targets") or []:
        selector = target.get("selector")
        if selector is not None and port.read(selector) != target.get("selector_value"):
            if not write(selector, target["selector_value"]):
                continue
        write(target["node"], target["poison_value"])
    return {"ok": not failures, "written": written, "failures": failures}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="poison", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    plan = sub.add_parser("plan", help="build the poison plan of one camera from a write log (reads files only)")
    plan.add_argument("--write-log", required=True, help="python_write_log.jsonl or a Rust write log")
    plan.add_argument("--serial", default=None, help="camera (default: the only one in the log)")
    plan.add_argument("--out", default=None, help="write the plan here (default: stdout)")
    return parser


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        plan = plan_from_write_log(write_log_diff.load_entries(args.write_log), args.serial)
    except (PoisonError, write_log_diff.WriteLogError) as exc:
        print(f"poison: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if args.out:
        write_log_diff.write_json(args.out, plan)
        print(f"wrote {args.out}: {len(plan['targets'])} target(s), {len(plan['skipped'])} skipped, "
              f"{len(plan['non_poisonable'])} non-poisonable")
    else:
        print(json.dumps(plan, indent=2, default=repr))
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
