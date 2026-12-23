"""Shared pieces of the L2.5 scripted end-to-end twin (plan section 8 "L2.5", WP48).

* :func:`load_scenario` reads ``parity/e2e/scenarios/<id>.yaml`` (format: README.md).
* :func:`stub_view` turns it into the dict the oracle's ``OracleHarness`` and
  ``Driver`` (WP06) expect, so the frozen route clock, disk figures, health sources,
  DataJoint stubs and the HTTP/WebSocket client are the ones L2 uses.
* :class:`E2EDriver` is the **one driver** of both servers: the oracle's
  ``gen_api_transcripts.Driver`` plus the step kinds an engine-backed run needs.
  ``py_side.py`` and ``rust_side.py`` subclass it and supply only what differs
  (how the server is started, and how a rig intervention reaches the fake cameras).

Nothing here touches a camera, the Spinnaker SDK, DataJoint or port 8000.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RUST_ROOT = HERE.parents[1]
REPO_ROOT = RUST_ROOT.parent
FIXTURES = RUST_ROOT / "fixtures"
ENGINE_SCENARIOS = FIXTURES / "scenarios"
ENGINE_FIXTURES = FIXTURES / "engine"
STUB_SCENARIOS = FIXTURES / "stub_scenarios"
SCENARIO_DIR = HERE / "scenarios"
#: Rigs of this twin only (pacing chosen so a REST stop lands in a known range).
LOCAL_RIGS = HERE / "rigs"
RESPONSIVE = HERE / "responsive_expect"
MAKE_ORACLE = RUST_ROOT / "oracle" / "make_oracle_tree.sh"
DEFAULT_ORACLE = Path("/data/rust_acq_tests/O")
PRODUCTION_PORT = 8000
SCHEMA_VERSION = 1

TOP_KEYS = {
    "schema", "id", "title", "refs", "engine_scenario", "class", "config_name", "pure_wait_scale",
    "clock", "utc_offset_minutes", "disk", "env", "health", "steps", "trials", "dv10", "expect",
    "ws", "deadline_s",
}
#: Step kinds of the oracle's driver (fixtures/stub_scenarios/README.md) ...
STUB_STEP_KEYS = {
    "http", "ws_open", "ws_send", "ws_collect", "ws_close", "wait_status", "control", "sleep", "join",
    "expect_pending", "snapshot", "ws_reject",
}
#: ... and the ones an engine-backed run adds.
E2E_STEP_KEYS = {"rig", "stall", "wait_progress", "sidecar_fault", "hang_check"}
TRIAL_KEYS = {"name", "base", "rows", "compare", "python", "rust", "video_sequences", "counts",
              "progress", "note", "skip_live"}


class ScenarioError(ValueError):
    """An L2.5 scenario file is malformed."""


def load_yaml(path: Path) -> Any:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def scenario_ids() -> list[str]:
    return sorted(p.stem for p in SCENARIO_DIR.glob("*.yaml"))


def scenario_path(sid: str) -> Path:
    return SCENARIO_DIR / f"{sid}.yaml"


def load_scenario(path: Path) -> dict:
    """Load and validate one L2.5 scenario; defaults filled in."""
    path = Path(path)
    sc = load_yaml(path)
    if not isinstance(sc, dict):
        raise ScenarioError(f"{path}: not a mapping")
    unknown = set(sc) - TOP_KEYS
    if unknown:
        raise ScenarioError(f"{path}: unknown keys {sorted(unknown)}")
    if sc.get("schema") != SCHEMA_VERSION:
        raise ScenarioError(f"{path}: schema must be {SCHEMA_VERSION}")
    if sc.get("id") != path.stem:
        raise ScenarioError(f"{path}: id {sc.get('id')!r} must equal the file stem")
    engine = sc.get("engine_scenario")
    if not isinstance(engine, str) or not engine_path(sc).is_file():
        raise ScenarioError(f"{path}: engine_scenario {engine!r} is not a file of parity/e2e/rigs or "
                            "fixtures/scenarios")
    sc.setdefault("title", "")
    sc.setdefault("refs", [])
    sc.setdefault("class", "normal")
    if sc["class"] not in ("normal", "hang"):
        raise ScenarioError(f"{path}: class must be normal or hang")
    sc.setdefault("config_name", "rig.yaml")
    sc.setdefault("pure_wait_scale", 0.02)
    sc.setdefault("clock", "2026-03-07T14:05:09.123456")
    sc.setdefault("utc_offset_minutes", 0)
    sc.setdefault("disk", {"total": 1_000_000_000_000, "free": 400_000_000_000})
    sc.setdefault("env", {})
    sc.setdefault("health", {})
    sc.setdefault("trials", [])
    sc.setdefault("dv10", False)
    sc.setdefault("expect", {})
    sc.setdefault("ws", {})
    sc.setdefault("deadline_s", 180)
    steps = sc.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ScenarioError(f"{path}: no steps")
    for i, step in enumerate(steps):
        if not isinstance(step, dict) or not (set(step) & (STUB_STEP_KEYS | E2E_STEP_KEYS)):
            raise ScenarioError(f"{path}: steps[{i}] has no known step kind: {step!r}")
    names = set()
    for i, trial in enumerate(sc["trials"]):
        if not isinstance(trial, dict) or set(trial) - TRIAL_KEYS or "name" not in trial or "base" not in trial:
            raise ScenarioError(f"{path}: trials[{i}]: needs name and base; keys {sorted(TRIAL_KEYS)}")
        if trial["name"] in names:
            raise ScenarioError(f"{path}: trials[{i}]: duplicate name {trial['name']!r}")
        names.add(trial["name"])
    if sc["dv10"] and not (RESPONSIVE / f"{sc['id']}.json").is_file():
        raise ScenarioError(f"{path}: dv10 scenario without responsive_expect/{sc['id']}.json")
    return sc


def engine_path(sc: dict) -> Path:
    """The rig file of a scenario: ``parity/e2e/rigs`` first, then the B3 engine scenarios."""
    local = LOCAL_RIGS / f"{sc['engine_scenario']}.yaml"
    return local if local.is_file() else ENGINE_SCENARIOS / f"{sc['engine_scenario']}.yaml"


def engine_scenario(sc: dict) -> dict:
    """The engine scenario document (rig, config, faults) an L2.5 scenario runs on."""
    return load_yaml(engine_path(sc))


def camera_config_text(engine: dict) -> str:
    """The camera config YAML both servers are given, written as the oracle's scenario
    runner writes it (``scenario_runner._Child.step_configure``): integer serial keys,
    document order."""
    import yaml

    if "config" not in engine:
        raise ScenarioError(f"engine scenario {engine.get('name')!r} has no inline config")
    config = dict(engine["config"])
    if "camera-info" in config:
        config["camera-info"] = {int(k): v for k, v in config["camera-info"].items()}
    return yaml.safe_dump(config, sort_keys=False)


def write_config(sc: dict, workdir: Path) -> Path:
    """``<workdir>/configs/<config_name>``: the directory that stands in for ``/configs/``."""
    configs = workdir / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    (configs / sc["config_name"]).write_text(camera_config_text(engine_scenario(sc)), encoding="utf-8")
    return configs


def stub_view(sc: dict) -> dict:
    """The scenario as the dict ``OracleHarness`` / ``Driver`` read (the defaults of
    ``stub_recorder.load_scenario``).  There is no ``recorder`` script: the recorder is
    the real one."""
    lib = load_yaml(STUB_SCENARIOS / "_lib.yaml") or {}
    health = {**copy.deepcopy((lib.get("health") or {}).get("default", {})), **(sc.get("health") or {})}
    return {
        "schema": 1, "id": sc["id"], "title": sc["title"], "refs": list(sc["refs"]),
        "env": dict(sc["env"]), "clock": sc["clock"], "utc_offset_minutes": sc["utc_offset_minutes"],
        "disk": dict(sc["disk"]), "configs_dir": [sc["config_name"]], "sync_dj": "noop",
        "health": health, "recorder": {"initial": {}, "methods": {}, "bump_salts": []},
        "dj": {"mode": "stubbed"}, "bridge": {}, "files": [], "steps": list(sc["steps"]),
        "dv10": bool(sc["dv10"]),
    }


def oracle_tree() -> Path:
    """The oracle tree O (plan 2.1): ``$MCT_ORACLE_TREE`` or the shared copy, verified
    with ``make_oracle_tree.sh --verify``.  Never the working tree."""
    tree = Path(os.environ.get("MCT_ORACLE_TREE") or DEFAULT_ORACLE)
    proc = subprocess.run(["bash", str(MAKE_ORACLE), "--verify", str(tree)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{tree} is not an intact oracle tree O ({proc.stderr.strip()}); build one with "
                           f"`bash {MAKE_ORACLE} <dir>` and set MCT_ORACLE_TREE")
    return tree.resolve()


def guard_env(guard_log: Path) -> dict:
    """The environment of every process started by the twin: WP09 guards on (plan 9.0)."""
    env = dict(os.environ)
    env.pop("MCT_PRODUCTION", None)
    env.update({"MCT_NO_HW": "1", "MCT_DATAJOINT": "off", "MCT_GUARD_LOG": str(guard_log),
                "PYTHONPATH": str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", ""),
                "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"})
    return env


def dv10_ws_messages(scenario_id: str) -> dict[str, list]:
    """Socket name -> the Rust message list ``responsive_expect`` states for it."""
    path = RESPONSIVE / f"{scenario_id}.json"
    if not path.exists():
        return {}
    out = {}
    for entry in json.loads(path.read_text(encoding="utf-8"))["expect"]:
        messages = (entry.get("rust") or {}).get("messages")
        if "ws" in entry and messages is not None:
            out[entry["ws"]] = messages
    return out


def make_driver_base():
    """``E2EDriver``, built on the oracle's ``Driver``.

    The class is made inside a function because importing ``gen_api_transcripts`` and
    ``stub_recorder`` imports the Python backend, which each side must prepare for
    first (guards, ``fake_pyspin`` on the Python side).
    """
    sys.path.insert(0, str(RUST_ROOT / "oracle"))
    import gen_api_transcripts as gen
    from rust_acquisition.oracle import stub_recorder as sr

    class E2EDriver(gen.Driver):
        """The oracle's driver with the L2.5 step kinds.

        ============================  =====================================================
        ``rig: {op, serial}``         a fake-level intervention (``kill_camera``,
                                      ``remove_camera``, ``restore_camera``) on the rig
        ``stall: {op, seconds}``      every later ``Init`` (...) of a fake camera waits
        ``wait_progress: {ws, count}``wait until the socket holds ``count`` unread
                                      progress messages (nothing is consumed)
        ``sidecar_fault: {..}``       the next sidecar of ``recording`` cannot be written
        ``hang_check: {deadline}``    wait for ``Idle``; a side that is still busy at the
                                      deadline is *hung*: its remaining steps are skipped
        ============================  =====================================================
        """

        side = "?"

        def __init__(self, scenario: dict, stub: dict, harness, workdir: Path):
            super().__init__(stub, harness, sr, False)
            self.e2e = scenario
            self.workdir = workdir
            self.hung: dict | None = None

        # -- supplied by the side ------------------------------------------------------------

        def rig_intervene(self, spec: dict) -> None:
            raise NotImplementedError

        def rig_stall(self, spec: dict) -> None:
            raise NotImplementedError

        def sidecar_fault(self, spec: dict) -> None:
            raise NotImplementedError

        def status_now(self) -> str:
            raise NotImplementedError

        def hang_evidence(self) -> dict:
            """What the side can say about a trial that never ended."""
            return {}

        def side_snapshot(self) -> dict:
            return {}

        # -- steps -----------------------------------------------------------------------------

        def step_wait_progress(self, i: int, step: dict) -> None:
            spec = step["wait_progress"]
            entry = self.ws[spec.get("ws", "status")]
            want = int(spec["count"])
            deadline = time.monotonic() + float(spec.get("timeout", 30))
            while True:
                with entry["lock"]:
                    fresh = entry["messages"][entry["taken"]:]
                seen = sum(1 for m in fresh if isinstance(m, str) and '"progress"' in m)
                if seen >= want:
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError(f"steps[{i}]: wait_progress saw {seen} of {want} progress messages")
                time.sleep(0.002)
            self.events.append({"step": i, "kind": "wait_progress", "count": want})

        def step_hang_check(self, i: int, step: dict) -> None:
            spec = step["hang_check"]
            deadline = time.monotonic() + float(spec["deadline"])
            status = self.status_now()
            while status != "Idle" and time.monotonic() < deadline:
                time.sleep(0.02)
                status = self.status_now()
            if status == "Idle":
                # A trial that ended may still be in its done-callback.
                time.sleep(float(spec.get("settle", 0.5)))
            event = {"step": i, "kind": "hang_check", "status": status, "idle": status == "Idle",
                     **self.hang_evidence()}
            self.events.append(event)
            if status != "Idle":
                self.hung = {"step": i, "status": status}

        def snapshot(self) -> dict:
            return {
                "db": sr.dump_sqlite(self.workdir / "data" / "recordings.db"),
                "tree": sr.dump_tree(self.workdir / "data"),
                **self.side_snapshot(),
            }

        def run_steps(self) -> None:
            for i, step in enumerate(self.sc["steps"]):
                if self.hung is not None:
                    self.events.append({"step": i, "kind": "skipped_after_hang"})
                    continue
                if "http" in step:
                    self.step_http(i, step)
                elif "ws_open" in step:
                    self.step_ws_open(i, step)
                elif "ws_reject" in step:
                    self.step_ws_reject(i, step)
                elif "ws_collect" in step:
                    self.step_ws_collect(i, step)
                elif "ws_send" in step:
                    self.step_ws_send(i, step)
                elif "ws_close" in step:
                    self._ws_close(step["ws_close"])
                    self.quiesce(2)
                    self.events.append({"step": i, "kind": "ws_close", "name": step["ws_close"]})
                elif "wait_status" in step:
                    self.step_wait_status(i, step)
                elif "sleep" in step:
                    time.sleep(float(step["sleep"]))
                elif "join" in step:
                    self.step_join(i, step)
                elif "expect_pending" in step:
                    self.step_expect_pending(i, step)
                elif "control" in step:
                    self.quiesce(2)
                    self.h.control(step["control"])
                    self.events.append({"step": i, "kind": "control", "control": step["control"]})
                elif "snapshot" in step:
                    self.quiesce()
                    self.events.append({"step": i, "kind": "snapshot", "id": step["snapshot"],
                                        **self.snapshot()})
                elif "rig" in step:
                    self.rig_intervene(step["rig"])
                    self.events.append({"step": i, "kind": "rig", "rig": step["rig"]})
                elif "stall" in step:
                    self.rig_stall(step["stall"])
                    self.events.append({"step": i, "kind": "stall", "stall": step["stall"]})
                elif "wait_progress" in step:
                    self.step_wait_progress(i, step)
                elif "sidecar_fault" in step:
                    self.sidecar_fault(step["sidecar_fault"])
                    self.events.append({"step": i, "kind": "sidecar_fault", "fault": step["sidecar_fault"]})
                elif "hang_check" in step:
                    self.step_hang_check(i, step)

        def finish(self) -> dict:
            """Everything still unread on the sockets, and the final state."""
            for rid, t in self.background.items():
                t.join(timeout=60 if self.hung is None else 1)
                if t.is_alive() and self.hung is None:
                    raise RuntimeError(f"background request {rid} never completed")
            if self.hung is None:
                self.quiesce()
                time.sleep(0.3)
                self.quiesce()
            trailing = {}
            for name, entry in sorted(self.ws.items()):
                with entry["lock"]:
                    fresh = entry["messages"][entry["taken"]:]
                    entry["taken"] = len(entry["messages"])
                trailing[name] = [self._encode_ws(m) for m in fresh]
            final = self.snapshot()
            final["ws_trailing"] = trailing
            final["hung"] = self.hung
            return final

    return gen, sr, E2EDriver


class Watchdog:
    """Ends the process when a side overruns the scenario's deadline (a harness
    failure, not a hang-class outcome: those are detected by ``hang_check``)."""

    def __init__(self, seconds: float, on_expire):
        self._timer = threading.Timer(seconds, on_expire)
        self._timer.daemon = True

    def __enter__(self):
        self._timer.start()
        return self

    def __exit__(self, *exc):
        self._timer.cancel()
