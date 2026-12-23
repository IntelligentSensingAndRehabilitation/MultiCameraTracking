#!/usr/bin/env python3
"""Rust half of the L2 twin runner (plan section 8, L-API L2; WP47).

Runs one ``fixtures/stub_scenarios/<id>.yaml`` against a live ``mct-acq`` built with
``--features test-control`` and writes a transcript in the format of
``fixtures/api/transcripts`` (see ``fixtures/api/README.md``).

The client is the oracle's own ``Driver`` (``oracle/gen_api_transcripts.py``): the
request bytes, the WebSocket client and the recording code are the ones that produced
the Python transcripts.  Only what the oracle does in-process is replaced here by the
Appendix F ``/__test/*`` hooks:

=====================  =========================================================
oracle (in-process)    here
=====================  =========================================================
start uvicorn          spawn ``mct-acq`` in a scratch working directory
``StubRecorder``       ``POST /__test/recorder {scenario, workdir}``
``harness.control``    ``POST /__test/{state,clock,health,recorder}``, files
bridge stubs           ``POST /__test/bridge`` before each proxied step
``quiesce``            a short sleep (there is no loop to tick)
``wait_status``        polling ``GET /api/v1/recording_status``
``snapshot``           ``GET /__test/calls``, SQLite file and ``data/`` tree
=====================  =========================================================

Snapshots hold ``recorder_calls``, ``db`` and ``tree`` only: the server state and the
recorder attributes are not readable through the test-control surface (see README).

DataJoint bridge.  ``mct-acq`` is started with ``MCT_DJ_BRIDGE_URL`` on a reserved
ephemeral loopback port.  A proxied step that the scenario declares in
``bridge.proxied`` is answered by the ``/__test/bridge`` stub; any other step on a
bridge-served route reaches the **real** ``multi_camera/backend/dj_bridge.py``, started
on that port under the WP09 guards when the first such step arrives (never for
``dj.mode: unreachable``).  ``MCT_TWIN_REAL_BRIDGE=1`` (L3) sends every bridge-served
step to the real bridge.

DV10.  A ``ws_collect`` on a socket for which ``responsive_expect`` states the Rust
message list waits for at most the messages that list still holds, instead of
Python's ``count``.

``mct-acq`` binds ``0.0.0.0:8001`` outside production, so runs are serialized by an
exclusive lock on ``/tmp/mct-acq-8001.lock`` and refuse to start while something
else listens on 8001.  Port 8000 is never used.

This file is executed as a subprocess of ``runner.py`` (it imports the oracle modules,
which import the Python backend under the WP09 guards)::

    python3 rust_side.py <scenario.yaml> <out.json> <mct-acq binary>
"""

from __future__ import annotations

import fcntl
import http.client
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
RESPONSIVE = REPO_ROOT / "rust_acquisition" / "fixtures" / "api" / "responsive_expect"
RUST_PORT = 8001  # app::TEST_PORT; the only port mct-acq binds outside production
PORT_LOCK = Path("/tmp/mct-acq-8001.lock")
V1 = "/api/v1"
# Path of a proxied route on the DJ bridge = the same path (routes/dj_proxy.rs).
SESSION_INSIGHTS_KEY = "POST /internal/session_insights"
BRIDGE_ROUTES = ("/calibrate", "/process_session", "/mesh", "/smpl_trials", "/smpl",
                 "/health/session_summary")
PRODUCTION_PORT = 8000
BRIDGE_LAUNCH = ("import rust_acquisition.oracle.guards, sys\n"
                 "from multi_camera.backend import dj_bridge\n"
                 "sys.exit(dj_bridge.main(['--host', '127.0.0.1', '--port', sys.argv[1]]))\n")


class HookError(RuntimeError):
    """A ``/__test/*`` hook refused a request, or the server cannot be driven."""


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def free_loopback_port() -> int:
    """An unused loopback port that is neither the production port nor mct-acq's."""
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        if port not in (PRODUCTION_PORT, RUST_PORT):
            return port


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


def main(scenario_path: str, out_path: str, binary: str) -> int:
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "rust_acquisition" / "oracle"))
    real_stdout = sys.stdout
    sys.stdout = open(os.devnull, "w")  # the oracle modules print while importing
    import gen_api_transcripts as gen
    from rust_acquisition.oracle import stub_recorder as sr

    sc = sr.load_scenario(Path(scenario_path))
    scenario_dir = Path(scenario_path).resolve().parent
    workdir = Path.cwd()
    real_bridge_only = os.environ.get("MCT_TWIN_REAL_BRIDGE") == "1"
    dv10_ws = dv10_ws_messages(sc["id"]) if sc.get("dv10") else {}
    health = dict(sc.get("health") or {})
    lease_path = workdir / "dhcpd.leases"

    class Shim:
        """What ``Driver`` needs from the oracle harness: the working directory."""

        def __init__(self) -> None:
            self.workdir = workdir

    class RustDriver(gen.Driver):
        def __init__(self) -> None:
            super().__init__(sc, Shim(), sr, False)
            self.backend = None  # nothing in-process on this side
            self.proc: subprocess.Popen | None = None
            self.lock = None
            self.server_info = {"server": "mct-acq", "features": ["test-control"]}
            self.bridge_proc: subprocess.Popen | None = None
            self.bridge_port = free_loopback_port()
            self.clock_utc = sc["clock"]

        # -- hooks --------------------------------------------------------------------------

        def hook(self, method: str, path: str, body: dict | None = None):
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
            try:
                raw = b"" if body is None else json.dumps(body).encode("utf-8")
                conn.request(method, path, body=raw or None,
                             headers={"Content-Type": "application/json"} if raw else {})
                resp = conn.getresponse()
                data = resp.read()
            finally:
                conn.close()
            if resp.status != 200:
                raise HookError(f"{method} {path} {body!r} -> {resp.status} {data[:300]!r}")
            return json.loads(data) if data else None

        # -- server -------------------------------------------------------------------------

        def start_server(self) -> None:
            self.lock = open(PORT_LOCK, "w")
            fcntl.flock(self.lock, fcntl.LOCK_EX)
            if port_in_use(RUST_PORT):
                raise HookError(f"port {RUST_PORT} is already in use; not starting mct-acq")
            self.port = RUST_PORT
            (workdir / "data").mkdir(exist_ok=True)
            env = dict(os.environ)
            env.pop("MCT_PRODUCTION", None)  # never the production bind
            # The environment OracleHarness.__enter__ gives the Python app.
            env.update({"DEPLOYMENT_MODE": "laptop", "NETWORK_INTERFACE": "enp5s0",
                        "DHCP_LEASE_FILE": str(lease_path)})
            for k in ("DHCP_EXPECTED_INTERFACE_IP", "HEALTH_IDLE_POLL_S", "HEALTH_CACHE_TTL_S"):
                env.pop(k, None)
            env.update({str(k): str(v) for k, v in (sc.get("env") or {}).items()})
            env.update({
                "MCT_TEST_CLOCK": sc["clock"],
                "MCT_TEST_UTC_OFFSET_MINUTES": str(sc.get("utc_offset_minutes", 0)),
                "MCT_STUB_SCENARIOS": str(scenario_dir),
                "MCT_PY_SOURCE_ROOT": str(REPO_ROOT),
                "MCT_DJ_BRIDGE_URL": f"http://127.0.0.1:{self.bridge_port}",
            })
            self.env = env
            self.write_lease_file()
            self.log = open(workdir / "mct-acq.stderr.log", "wb")
            self.proc = subprocess.Popen([binary], cwd=workdir, env=env,
                                         stdout=self.log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 20
            while not port_in_use(RUST_PORT):
                if self.proc.poll() is not None or time.monotonic() > deadline:
                    raise HookError("mct-acq did not start; see mct-acq.stderr.log")
                time.sleep(0.02)
            self.hook("POST", "/__test/db", {"path": str(workdir / "data" / "recordings.db")})
            self.hook("POST", "/__test/recorder", {"scenario": sc["id"], "workdir": str(workdir),
                                                   "scenario_dir": str(scenario_dir)})
            self.hook("POST", "/__test/state",
                      {"disk": sc["disk"], "configs_dir": sc.get("configs_dir", [])})
            self.hook("POST", "/__test/health", sc.get("health") or {})
            sync = sc.get("sync_dj", "noop")
            if isinstance(sync, dict):
                self.hook("POST", "/__test/sync_dj", {"mode": "raise", **sync["raise"]})
            else:
                self.hook("POST", "/__test/sync_dj", {"mode": sync})
            passes = (sc.get("bridge") or {}).get("session_insights")
            if passes is not None and not real_bridge_only:
                delay = (sc.get("bridge") or {}).get("session_insights_delay", 0)
                self.hook("POST", "/__test/bridge", {SESSION_INSIGHTS_KEY: [
                    {"status": 200, "content_type": "application/json", "json": p, "delay": delay}
                    for p in passes] + [{"status": 200, "content_type": "application/json",
                                         "json": {"found": False}}]})
            for f in sc["files"]:
                self.write_file(f)

        def stop_server(self) -> None:
            for name in list(self.ws):
                self._ws_close(name)
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
            if self.bridge_proc is not None and self.bridge_proc.poll() is None:
                self.bridge_proc.terminate()
                try:
                    self.bridge_proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.bridge_proc.kill()
                    self.bridge_proc.wait()
            if self.lock is not None:
                self.lock.close()

        def write_lease_file(self) -> None:
            """``OracleHarness._write_lease_file``: the scenario's DHCP lease file."""
            import datetime

            lease = health.get("lease_file")
            if lease is None:
                if lease_path.exists():
                    lease_path.unlink()
                return
            lease_path.write_text(lease.get("text", ""))
            now = datetime.datetime.fromisoformat(self.clock_utc).replace(tzinfo=datetime.timezone.utc)
            mtime = now.timestamp() - float(lease.get("age_s", 0))
            os.utime(lease_path, (mtime, mtime))

        def start_bridge(self) -> None:
            """The real DJ bridge, under the guards, on the port mct-acq was given.

            The bridge refuses to start without ``data/recordings.db`` in its working
            directory (it never creates one).  ``mct-acq`` creates that file at start-up,
            as Python does, so the bridge runs in the server's own working directory.
            """
            if self.bridge_proc is not None:
                return
            root = workdir
            if not (root / "data" / "recordings.db").is_file():
                raise HookError("mct-acq has not created data/recordings.db; the DJ bridge cannot start")
            env = dict(os.environ)  # the runner's guard environment (MCT_NO_HW, MCT_DATAJOINT=off)
            env.update({"MCT_BRIDGE_ROOT": str(root), "PYTHONUNBUFFERED": "1"})
            log = open(workdir.parent / "dj-bridge.log", "wb")
            self.bridge_proc = subprocess.Popen(
                [sys.executable, "-c", BRIDGE_LAUNCH, str(self.bridge_port)],
                cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 120
            while not port_in_use(self.bridge_port):
                if self.bridge_proc.poll() is not None or time.monotonic() > deadline:
                    raise HookError("the DJ bridge did not start; see dj-bridge.log")
                time.sleep(0.05)
            self.server_info["bridge"] = "multi_camera.backend.dj_bridge (real, guarded)"

        def write_file(self, spec: dict) -> None:
            import base64

            path = workdir / spec["path"]
            if spec.get("mkdir"):
                path.mkdir(parents=True, exist_ok=True)
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            if "text" in spec:
                path.write_text(spec["text"], encoding="utf-8")
            elif "bytes_b64" in spec:
                path.write_bytes(base64.b64decode(spec["bytes_b64"]))
            elif "sidecar" in spec:
                path.write_text(json.dumps(sr.synth_sidecar(spec["sidecar"])), encoding="utf-8")
            else:
                raise HookError(f"files: unsupported entry {sorted(spec)}")

        def quiesce(self, rounds: int = 6) -> None:
            time.sleep(0.02 * rounds)

        # -- steps --------------------------------------------------------------------------

        def step_http(self, i: int, step: dict) -> None:
            proxied = {} if real_bridge_only else (sc.get("bridge") or {}).get("proxied") or {}
            method, _, target = step["http"].partition(" ")
            path = target.split("?", 1)[0]
            if step.get("id") in proxied:
                answer = dict(proxied[step["id"]])
                route = path.rsplit("/", 1)[-1]
                delay = ((sc.get("dj") or {}).get(route) or {}).get("delay")
                if delay:
                    answer["delay"] = delay
                if path == V1 + "/health/session_summary":
                    path = "/internal/session_summary"  # served through the bridge (5.3)
                self.hook("POST", "/__test/bridge", {f"{method} {path}": answer})
            elif path.startswith(V1) and path[len(V1):] in BRIDGE_ROUTES \
                    and (sc.get("dj") or {}).get("mode", "stubbed") != "unreachable":
                # Not declared: the answer is the real bridge's (its 422 validation, or the
                # real json_parser on the sidecars).  An earlier scripted answer for this
                # route must not shadow it.
                bridge_path = "/internal/session_summary" if path == V1 + "/health/session_summary" else path
                self.hook("POST", "/__test/bridge", {f"{method} {bridge_path}": []})
                self.start_bridge()
            super().step_http(i, step)

        def step_expect_pending(self, i: int, step: dict) -> None:
            # In the oracle this asserts Python's frozen loop (K35).  Rust is responsive
            # (DV10), so only record what was pending; runner.compare() requires every
            # request that responsive_expect marks ``timing: immediate`` to be answered.
            actual = {rid: self.background[rid].is_alive() for rid in step["expect_pending"]}
            self.events.append({"step": i, "kind": "expect_pending",
                                "ids": list(step["expect_pending"]), "pending_actual": actual})

        def step_ws_collect(self, i: int, step: dict) -> None:
            name = step["ws_collect"]
            if name in dv10_ws and step.get("count") is not None:
                # DV10 states this socket's whole Rust sequence; Python's count would
                # wait for messages the responsive server never sends.
                remaining = max(len(dv10_ws[name]) - self.ws[name]["taken"], 0)
                step = {**step, "count": min(int(step["count"]), remaining)}
            super().step_ws_collect(i, step)

        def step_wait_status(self, i: int, step: dict) -> None:
            want = step["wait_status"]
            deadline = time.monotonic() + float(step.get("timeout", 20))
            while True:
                conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
                try:
                    conn.request("GET", V1 + "/recording_status")
                    got = json.loads(conn.getresponse().read())
                finally:
                    conn.close()
                if got == want:  # the body is the bare status string (fa:1858)
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError(f"steps[{i}]: status never became {want!r} (is {got!r})")
                time.sleep(0.005)
            if step.get("quiesce", True):
                self.quiesce()
            self.events.append({"step": i, "kind": "wait_status", "status": want})

        def snapshot(self) -> dict:
            return {
                "recorder_calls": self.hook("GET", "/__test/calls"),
                "db": sr.dump_sqlite(workdir / "data" / "recordings.db"),
                "tree": [e for e in sr.dump_tree(workdir / "data")],
            }

    class Control:
        """``harness.control`` expressed as Appendix F hooks."""

        def __init__(self, driver: "RustDriver") -> None:
            self.d = driver

        def __call__(self, spec: dict) -> None:
            d = self.d
            for key, value in spec.items():
                if key == "state":
                    d.hook("POST", "/__test/state", value)
                elif key == "clock":
                    d.hook("POST", "/__test/clock", {"utc": value})
                    d.clock_utc = value
                elif key == "clock_advance_s":
                    import datetime

                    d.hook("POST", "/__test/clock", {"advance_s": float(value)})
                    d.clock_utc = (datetime.datetime.fromisoformat(d.clock_utc)
                                   + datetime.timedelta(seconds=float(value))).isoformat()
                elif key == "health":
                    d.hook("POST", "/__test/health", value)
                    health.update(value)
                    if "lease_file" in value:
                        d.write_lease_file()
                elif key in ("disk", "configs_dir"):
                    d.hook("POST", "/__test/state", {key: value})
                elif key == "recorder":
                    d.hook("POST", "/__test/recorder", {"update": value})
                elif key == "db_exec":
                    import sqlite3

                    con = sqlite3.connect(workdir / "data" / "recordings.db")
                    try:
                        con.executescript(value)
                        con.commit()
                    finally:
                        con.close()
                elif key == "files":
                    for f in value:
                        d.write_file(f)
                else:
                    raise HookError(f"control: unknown key {key!r}")

    driver = RustDriver()
    driver.h.control = Control(driver)
    error = None
    final = None
    try:
        final = driver.run()
    except Exception as e:  # noqa: BLE001  (recorded: a run that cannot finish is a result)
        error = f"{type(e).__name__}: {e}"
    transcript = {
        "schema": gen.TRANSCRIPT_SCHEMA,
        "id": sc["id"],
        "side": "rust",
        "server": driver.server_info,
        "events": sr._jsonable(driver.events),
        "final": sr._jsonable(final) if final is not None else None,
        "driver_error": error,
    }
    sys.stdout = real_stdout
    Path(out_path).write_text(sr.dump_json(transcript), encoding="utf-8")
    return 0 if error is None else 4


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
