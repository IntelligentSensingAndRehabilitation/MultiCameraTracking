#!/usr/bin/env python3
"""Golden generator for ``spin_api::simple_cam::SimpleCam`` (plan §7.2, WP19).

It drives the **real, installed** ``simple_pyspin.Camera`` on top of the
oracle's ``fake_pyspin`` (never the vendor PySpin, never a camera) through a
table of steps, and records for every step

* the result: the returned value with its Python type, or the exception class
  and ``str(exception)``;
* the node-level operations ``simple_pyspin`` performed on the fake (the
  camera's node-op sub-log entries added by the step);
* simple_pyspin's ``running`` and ``initialized`` flags afterwards.

``tests/simple_cam_golden.rs`` replays the same steps on ``SimpleCam`` over a
node-level test double and requires the same results and operations, so
``cargo test`` needs neither Python nor the SDK.

Outputs (``tests/golden/``):

``simple_cam.json``      the sessions and their steps
``nodemap_static.json``  ``fixtures/nodemap/synthetic_bfs.json`` without device
                         behaviours (``dynamic``/``effect`` keys), which both
                         sides load: stored values only, so the comparison is
                         about simple_pyspin's semantics, not about the fake's
                         device model
``MANIFEST.json``        generator, source hashes, versions

Usage (from anywhere; hardware-free, guards on)::

    python3 rust_acquisition/crates/spin-api/tests/gen_simple_cam_golden.py           # write
    python3 rust_acquisition/crates/spin-api/tests/gen_simple_cam_golden.py --check   # byte-identical no-op

Every node of the camera nodemap fixture is exercised, so every node type of
``fixtures/pyspin_surface.json`` used by simple_pyspin is covered (integer,
float, boolean, string, enumeration, command, plus a category that must stay
hidden); the generator asserts that.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUST_ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
REPO_ROOT = os.path.normpath(os.path.join(RUST_ROOT, ".."))
GOLDEN_DIR = os.path.join(HERE, "golden")
NODEMAP_SOURCE = os.path.join(RUST_ROOT, "fixtures", "nodemap", "synthetic_bfs.json")
SURFACE = os.path.join(RUST_ROOT, "fixtures", "pyspin_surface.json")
STATIC_NODEMAP = os.path.join(GOLDEN_DIR, "nodemap_static.json")

# The guards refuse the vendor PySpin and DataJoint; they must be on.
os.environ.setdefault("MCT_NO_HW", "1")
os.environ.setdefault("MCT_DATAJOINT", "off")
if os.environ["MCT_NO_HW"] != "1":
    sys.exit("gen_simple_cam_golden.py is hardware-free: MCT_NO_HW must be 1")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import rust_acquisition.oracle.guards as guards  # noqa: E402  (installs the guards)
from rust_acquisition.oracle import fake_pyspin  # noqa: E402

guards.install_fake_pyspin(fake_pyspin)
import simple_pyspin  # noqa: E402  (the real simple_pyspin, on the fake)

#: The nodemap file the fake loads; a temporary copy in --check mode.
RIG_NODEMAP = STATIC_NODEMAP

SERIAL = "23336091"
MISMATCH_VALUES = [3, 2.5, True, "Text"]
DEVICE_KEYS = ("dynamic", "effect")


def sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def dump(obj) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=True) + "\n"


def tag(value):
    """A value with its Python type, so that 1, 1.0 and True stay distinct in JSON."""
    if isinstance(value, bool):
        return {"t": "bool", "v": value}
    if isinstance(value, int):
        return {"t": "int", "v": value}
    if isinstance(value, float):
        return {"t": "float", "v": value}
    if isinstance(value, str):
        return {"t": "str", "v": value}
    if value is None:
        return {"t": "none"}
    if callable(value):
        return {"t": "callable"}
    raise TypeError(f"cannot record a {type(value).__name__}")


def static_nodemap() -> dict:
    """The nodemap fixture with the device behaviours removed (see the module docstring)."""
    with open(NODEMAP_SOURCE, "r", encoding="utf-8") as f:
        fixture = json.load(f)
    out = copy.deepcopy(fixture)
    out["notes"] = list(fixture.get("notes", [])) + [
        "Derived by crates/spin-api/tests/gen_simple_cam_golden.py: 'dynamic' and 'effect' "
        "keys removed, nothing else changed. Do not edit; regenerate."
    ]
    for kind in out["maps"]:
        for spec in out["maps"][kind]["nodes"]:
            for key in DEVICE_KEYS:
                spec.pop(key, None)
    return out


PY_TYPE_FOR_NODE = {"integer": int, "float": float, "boolean": bool, "string": str, "enumeration": str}


def check_defaults(nodemap: dict) -> None:
    """Stored defaults must have the Python type the node type implies (no int in a float node)."""
    for spec in nodemap["maps"]["camera"]["nodes"]:
        want = PY_TYPE_FOR_NODE.get(spec["type"])
        if want is None:
            continue
        value = spec.get("value")
        if type(value) is not want:
            raise SystemExit(f"{spec['name']}: default {value!r} is not a {want.__name__}")


class Session:
    """One camera, one ``simple_pyspin.Camera``, a list of recorded steps."""

    def __init__(self, name: str, about: str, lock: bool = True, dead_mode: str = "unreadable"):
        self.name = name
        self.about = about
        self.lock = lock
        self.dead_mode = dead_mode
        rig = {
            "nodemap": RIG_NODEMAP,
            "cameras": [{"serial": SERIAL, "dead_mode": dead_mode}],
        }
        fake_pyspin.control.load_rig(rig)
        simple_pyspin._SYSTEM = None  # a fresh System singleton on the new rig
        self.cam = simple_pyspin.Camera(SERIAL, lock=lock)
        self.steps: list[dict] = []
        self._mark = len(fake_pyspin.control.oplog.entries)

    def _ops(self) -> list[dict]:
        entries = fake_pyspin.control.oplog.snapshot()[self._mark:]
        self._mark += len(entries)
        ops = []
        for entry in entries:
            if entry["scope"] != f"cam:{SERIAL}":
                raise SystemExit(f"unexpected scope in {entry}")
            op = {"op": entry["op"]}
            for key in ("map", "node", "error"):
                if key in entry:
                    op[key] = entry[key]
            if "value" in entry:
                op["value"] = tag(entry["value"])
            if "args" in entry:
                raise SystemExit(f"unexpected args in {entry}")
            ops.append(op)
        return ops

    def step(self, action: str, name: str | None = None, value=None) -> dict:
        cam = self.cam
        record: dict = {"action": action}
        if name is not None:
            record["name"] = name
        if action == "set":
            record["value"] = tag(value)
        try:
            if action == "init":
                result = cam.init()
            elif action == "start":
                result = cam.start()
            elif action == "stop":
                result = cam.stop()
            elif action == "close":
                result = cam.close()
            elif action == "get":
                result = getattr(cam, name)
            elif action == "set":
                result = setattr(cam, name, value)
            elif action == "call":
                result = getattr(cam, name)()
            elif action == "kill":
                # Scripted intervention: the cable is pulled.
                result = fake_pyspin.control.camera(SERIAL).kill()
            else:
                raise SystemExit(f"unknown action {action}")
            record["result"] = {"ok": tag(result)}
        except Exception as exc:  # noqa: BLE001 - every exception class is part of the golden
            record["result"] = {"err": {"type": type(exc).__name__, "text": str(exc)}}
        record["ops"] = self._ops()
        record["running"] = bool(cam.__dict__.get("running"))
        record["initialized"] = bool(cam.__dict__.get("initialized"))
        self.steps.append(record)
        return record

    def export(self) -> dict:
        return {
            "name": self.name,
            "about": self.about,
            "lock": self.lock,
            "dead_mode": self.dead_mode,
            "steps": self.steps,
        }


def camera_nodes(nodemap: dict) -> list[dict]:
    return nodemap["maps"]["camera"]["nodes"]


def valid_values(spec: dict) -> list:
    """Type-appropriate values to assign, including the limits and one step outside them."""
    kind = spec["type"]
    if kind == "integer":
        values = [spec["value"], True]
        if "min" in spec:
            values += [spec["min"], spec["min"] - 1]
        if "max" in spec:
            values += [spec["max"], spec["max"] + 1]
        return values
    if kind == "float":
        values = [spec["value"], 5, 15000]
        if "min" in spec:
            values += [spec["min"], spec["min"] - 1.0]
        if "max" in spec:
            values += [spec["max"], spec["max"] + 1.0]
        return values
    if kind == "boolean":
        return [True, False, 1, 0, 2]
    if kind == "string":
        return ["abc", ""]
    if kind == "enumeration":
        return [entry["name"] for entry in spec["entries"]] + ["NoSuchEntry", spec["value"]]
    return []


def exercise_node(session: Session, spec: dict, writes: bool = True) -> None:
    name = spec["name"]
    session.step("get", name)
    if writes:
        for value in valid_values(spec):
            session.step("set", name, value)
            session.step("get", name)
        for value in MISMATCH_VALUES:
            session.step("set", name, value)
    else:
        for value in valid_values(spec)[:1] + MISMATCH_VALUES[:1]:
            session.step("set", name, value)
    session.step("call", name)
    session.step("get", name)


def build_sessions(nodemap: dict) -> list[Session]:
    nodes = camera_nodes(nodemap)
    by_type: dict[str, list[dict]] = {}
    for spec in nodes:
        by_type.setdefault(spec["type"], []).append(spec)
    for kind in ("integer", "float", "boolean", "string", "enumeration", "command", "category"):
        if not by_type.get(kind):
            raise SystemExit(f"the nodemap fixture has no {kind} node")
    sessions = []

    # 1. Before init(): nothing is known; assignments create plain attributes that
    #    shadow reads (but not writes) once the node exists.
    s = Session("before-init", "attribute access before init(), and what survives it")
    for name in ("ExposureTime", "PixelFormat", "TimestampLatch", "Root", "NoSuchNode"):
        s.step("get", name)
        s.step("call", name)
    s.step("set", "ExposureTime", 5)
    s.step("set", "Scratch", "note")
    s.step("get", "ExposureTime")
    s.step("get", "Scratch")
    s.step("call", "Scratch")
    s.step("start")  # BeginAcquisition before Init: the fake refuses
    s.step("stop")
    s.step("init")
    s.step("get", "ExposureTime")  # the plain attribute (int 5) shadows the node
    s.step("set", "ExposureTime", 7)  # ... but the write goes to the node
    s.step("get", "ExposureTime")
    s.step("call", "ExposureTime")
    s.step("set", "Scratch", 2)  # already an attribute: allowed despite the lock
    s.step("get", "Scratch")
    s.step("set", "NewAfterInit", 1)  # Unknown property
    s.step("get", "NewAfterInit")
    s.step("get", "NoSuchNode")
    s.step("call", "NoSuchNode")
    s.step("set", "TimestampLatch", 1)  # a method
    s.step("get", "TimestampLatch")  # a bound method in Python
    s.step("get", "Root")  # categories are hidden
    s.step("set", "Root", 1)
    s.step("get", "StreamDroppedFrameCount")  # K14: a TL-stream node, unknown here
    sessions.append(s)

    # 2. Idle: every node, every value class.
    s = Session("idle-all-nodes", "every camera node while initialised and not streaming")
    s.step("init")
    for spec in nodes:
        exercise_node(s, spec)
    sessions.append(s)

    # 3. Streaming: access modes change; start/stop are idempotent.
    s = Session("streaming-all-nodes", "every camera node while streaming")
    s.step("init")
    s.step("start")
    s.step("start")
    for spec in nodes:
        exercise_node(s, spec, writes=False)
    s.step("stop")
    s.step("stop")
    for spec in (by_type["integer"][0], by_type["enumeration"][0], by_type["command"][0]):
        exercise_node(s, spec, writes=False)
    s.step("start")
    s.step("stop")
    sessions.append(s)

    # 4. lock=False: unknown names never fail on assignment.
    s = Session("lock-false", "Camera(serial, lock=False)", lock=False)
    s.step("init")
    s.step("set", "NewAfterInit", 1)
    s.step("get", "NewAfterInit")
    s.step("set", "TimestampLatch", 1)
    s.step("set", "ExposureTime", 100)
    s.step("get", "ExposureTime")
    s.step("get", "NoSuchNode")
    sessions.append(s)

    # 5/6. A camera that dies while streaming, in both dead modes.
    for dead_mode in ("unreadable", "raise"):
        s = Session(f"dead-{dead_mode}", f"camera disconnected mid-stream (dead_mode={dead_mode})",
                    dead_mode=dead_mode)
        s.step("init")
        s.step("start")
        s.step("kill")
        for kind in ("integer", "float", "boolean", "string", "enumeration", "command"):
            spec = by_type[kind][0]
            exercise_node(s, spec, writes=False)
        s.step("get", "NoSuchNode")
        s.step("stop")  # EndAcquisition fails: running stays set
        s.step("stop")
        s.step("close")  # stop() fails first: the handle is kept
        s.step("start")  # still "running": no call
        s.step("init")  # the fake revives a camera on Init
        s.step("get", "ExposureTime")
        s.step("stop")
        s.step("close")
        sessions.append(s)

    # 7. close(): stop + drop, no DeInit; afterwards nothing is known.
    s = Session("close", "close() while streaming, and use after close")
    s.step("init")
    s.step("start")
    s.step("set", "ExposureTime", 20000)
    s.step("close")
    s.step("get", "ExposureTime")
    s.step("call", "TimestampLatch")
    s.step("set", "ExposureTime", 1)  # a plain attribute again
    s.step("get", "ExposureTime")
    s.step("stop")
    s.step("start")
    s.step("init")
    s.step("close")
    sessions.append(s)

    # 8. init() twice, close() without start.
    s = Session("init-twice", "init() twice, then close() when not running")
    s.step("init")
    s.step("set", "Gain", 3)
    s.step("init")
    s.step("get", "Gain")
    s.step("call", "TimestampLatch")
    s.step("close")
    s.step("close")
    sessions.append(s)
    return sessions


def dump_golden(golden: dict) -> str:
    """Like :func:`dump`, but one step per line (the file has a few thousand steps)."""
    head = {k: v for k, v in golden.items() if k != "sessions"}
    lines = [json.dumps(head, indent=1, ensure_ascii=True)[:-2] + ",", ' "sessions": [']
    for i, session in enumerate(golden["sessions"]):
        meta = {k: v for k, v in session.items() if k != "steps"}
        lines.append("  " + json.dumps(meta, ensure_ascii=True)[:-1] + ', "steps": [')
        steps = session["steps"]
        for j, step in enumerate(steps):
            lines.append("   " + json.dumps(step, ensure_ascii=True) + ("," if j + 1 < len(steps) else ""))
        lines.append("  ]}" + ("," if i + 1 < len(golden["sessions"]) else ""))
    lines += [" ]", "}"]
    return "\n".join(lines) + "\n"


def build(scratch_dir: str | None = None) -> dict[str, str]:
    """Return {output path: text}.  With ``scratch_dir`` nothing under ``golden/`` is touched."""
    global RIG_NODEMAP
    nodemap = static_nodemap()
    check_defaults(nodemap)
    nodemap_text = dump(nodemap)
    # fake_pyspin loads the nodemap by path, so the file has to exist before the sessions run.
    if scratch_dir is None:
        os.makedirs(GOLDEN_DIR, exist_ok=True)
        RIG_NODEMAP = STATIC_NODEMAP
    else:
        RIG_NODEMAP = os.path.join(scratch_dir, "nodemap_static.json")
    with open(RIG_NODEMAP, "w", encoding="utf-8") as f:
        f.write(nodemap_text)
    problems = fake_pyspin.verify_surface()
    if problems:
        raise SystemExit(f"fake_pyspin does not match pyspin_surface.json: {problems}")
    sessions = build_sessions(nodemap)
    golden = {
        "schema": "mct-simple-cam-golden",
        "version": 1,
        "serial": SERIAL,
        "nodemap": "nodemap_static.json",
        "value_tags": "t = Python type (int, float, bool, str, none, callable); v = value",
        "op_fields": "fake_pyspin node-op log entries of the camera: op, map, node, value, error",
        "sessions": [s.export() for s in sessions],
    }
    covered = sorted({spec["type"] for spec in camera_nodes(nodemap)})
    steps = sum(len(s.steps) for s in sessions)
    simple_pyspin_path = os.path.abspath(simple_pyspin.__file__)
    try:
        from importlib import metadata

        simple_pyspin_version = metadata.version("simple-pyspin")
    except Exception:  # noqa: BLE001
        simple_pyspin_version = "unknown"
    manifest = {
        "fixture_set": "SimpleCam table test (simple_pyspin on fake_pyspin)",
        "work_package": "WP19",
        "equivalence_level": "E0",
        "generator": "rust_acquisition/crates/spin-api/tests/gen_simple_cam_golden.py",
        "regeneration": "python3 rust_acquisition/crates/spin-api/tests/gen_simple_cam_golden.py --check"
                        "  (byte-identical no-op expected)",
        "provisional": [
            "The nodemap is synthetic (fixtures/nodemap/synthetic_bfs.json, provenance 'synthetic'); "
            "WP54 (D7) replaces it with a real dump and this golden is regenerated.",
            "SpinnakerException texts and the SWIG TypeError rules are fake_pyspin's; they are "
            "confirmed against PySpin at hardware milestone H2.",
        ],
        "counts": {"sessions": len(sessions), "steps": steps, "node_types": covered},
        "versions": {"simple_pyspin": simple_pyspin_version, "fake_pyspin": fake_pyspin.__version__},
        "sources": {
            "rust_acquisition/oracle/fake_pyspin.py": sha256_file(os.path.join(RUST_ROOT, "oracle", "fake_pyspin.py")),
            "rust_acquisition/fixtures/nodemap/synthetic_bfs.json": sha256_file(NODEMAP_SOURCE),
            "rust_acquisition/fixtures/pyspin_surface.json": sha256_file(SURFACE),
            "rust_acquisition/crates/spin-api/tests/gen_simple_cam_golden.py": sha256_file(os.path.abspath(__file__)),
        },
        "external_sources": {
            simple_pyspin_path: sha256_file(simple_pyspin_path),
        },
        "outputs": {
            "simple_cam.json": hashlib.sha256(dump_golden(golden).encode()).hexdigest(),
            "nodemap_static.json": hashlib.sha256(nodemap_text.encode()).hexdigest(),
        },
    }
    return {
        STATIC_NODEMAP: nodemap_text,
        os.path.join(GOLDEN_DIR, "simple_cam.json"): dump_golden(golden),
        os.path.join(GOLDEN_DIR, "MANIFEST.json"): dump(manifest),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true",
                        help="regenerate in memory and fail if any output file differs")
    args = parser.parse_args()
    if args.check:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="mct-wp19-") as scratch:
            outputs = build(scratch_dir=scratch)
        stale = []
        for path, text in outputs.items():
            current = open(path, encoding="utf-8").read() if os.path.exists(path) else None
            if current != text:
                stale.append(os.path.relpath(path, RUST_ROOT))
        if stale:
            print("STALE: " + ", ".join(stale), file=sys.stderr)
            return 1
        print(f"up to date: {len(outputs)} files")
        return 0
    outputs = build()
    for path, text in outputs.items():
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {os.path.relpath(path, RUST_ROOT)} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
