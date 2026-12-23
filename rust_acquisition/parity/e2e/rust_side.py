#!/usr/bin/env python3
"""Rust half of the L2.5 scripted end-to-end twin (plan section 8 "L2.5", WP48).

Runs one ``parity/e2e/scenarios/<id>.yaml`` against a live ``mct-acq-e2e``
(``parity/e2e/server``: the Rust server with ``--backend scripted``, i.e.
``ScriptedSpin`` + the real engine + the real encoder) with the client that drives
the Python app (``common.E2EDriver``).

=====================  ==============================================================
Python side            here
=====================  ==============================================================
uvicorn in-process     spawn ``mct-acq-e2e`` in a scratch working directory, on an
                       ephemeral loopback port (read from its ``--port-file``)
``fake_pyspin`` rig    ``--scenario <engine scenario>`` (the same YAML)
``OracleHarness``      ``MCT_TEST_CLOCK`` and ``POST /__test/{db,state,health,sync_dj}``
``CONFIG_PATH`` patch  ``MCT_CONFIG_PATH``
``ShortenedAsyncio``   ``--pure-wait-scale``
rig interventions      the server's rig-control port (``/intervene``, ``/stall``)
``open`` fault         the sidecar path is made a link to ``/dev/full`` (ENOSPC), as
                       ``sim_engine`` does
json_parser in-process the **real** ``multi_camera/backend/dj_bridge.py`` under the
                       WP09 guards (``/internal/session_insights`` on the Rust sidecars)
=====================  ==============================================================

After the last step the engine's last trial outcome and the rig's handle balance are
read from the control port, the server gets SIGTERM, and its exit code is recorded (0
= every step of the graceful shutdown completed).

Executed as a subprocess of ``runner.py``::

    python3 rust_side.py <scenario.yaml> <out.json> <mct-acq-e2e binary>
"""

from __future__ import annotations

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
V1 = "/api/v1"
BRIDGE_LAUNCH = ("import rust_acquisition.oracle.guards, sys\n"
                 "from multi_camera.backend import dj_bridge\n"
                 "sys.exit(dj_bridge.main(['--host', '127.0.0.1', '--port', sys.argv[1]]))\n")


class HookError(RuntimeError):
    """A test hook refused a request, or the server cannot be driven."""


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def free_loopback_port() -> int:
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        if port != 8000:
            return port


def main(scenario_path: str, out_path: str, binary: str) -> int:
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(HERE))
    import common

    real_stdout = sys.stdout
    sys.stdout = open(os.devnull, "w")  # the oracle modules print while importing
    workdir = Path.cwd()
    sc = common.load_scenario(Path(scenario_path))
    gen, sr, E2EDriver = common.make_driver_base()
    stub = common.stub_view(sc)
    health = dict(stub["health"])
    lease_path = workdir / "dhcpd.leases"
    dv10_ws = common.dv10_ws_messages(sc["id"]) if sc["dv10"] else {}
    encoder = os.environ.get("MCT_E2E_ENCODER", "x265")

    class Shim:
        """What ``Driver`` needs from the oracle harness: the working directory."""

        def __init__(self) -> None:
            self.workdir = workdir

    class RustDriver(E2EDriver):
        side = "rust"

        def __init__(self) -> None:
            super().__init__(sc, stub, Shim(), workdir)
            self.backend = None  # nothing in-process on this side
            self.proc: subprocess.Popen | None = None
            self.bridge_proc: subprocess.Popen | None = None
            self.bridge_port = free_loopback_port()
            self.control_port = 0
            self.clock_utc = sc["clock"]
            self.links: list[Path] = []
            self.server_info = {"server": "mct-acq-e2e", "backend": "scripted", "encoder": encoder,
                                "buffers.mode": "parity"}

        # -- hooks ---------------------------------------------------------------------------

        def _call(self, port: int, method: str, path: str, body=None):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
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

        def hook(self, method: str, path: str, body=None):
            return self._call(self.port, method, path, body)

        def control(self, method: str, path: str, body=None):
            return self._call(self.control_port, method, path, body)

        # -- server --------------------------------------------------------------------------

        def start_server(self) -> None:
            (workdir / "data").mkdir(exist_ok=True)
            configs = common.write_config(sc, workdir)
            env = dict(os.environ)
            env.pop("MCT_PRODUCTION", None)  # never the production bind
            # The environment OracleHarness.__enter__ gives the Python app.
            env.update({"DEPLOYMENT_MODE": "laptop", "NETWORK_INTERFACE": "enp5s0",
                        "DHCP_LEASE_FILE": str(lease_path)})
            for k in ("DHCP_EXPECTED_INTERFACE_IP", "HEALTH_IDLE_POLL_S", "HEALTH_CACHE_TTL_S"):
                env.pop(k, None)
            env.update({str(k): str(v) for k, v in sc["env"].items()})
            env.update({
                "MCT_TEST_CLOCK": sc["clock"],
                "MCT_TEST_UTC_OFFSET_MINUTES": str(sc["utc_offset_minutes"]),
                "MCT_CONFIG_PATH": str(configs) + "/",
                "MCT_PY_SOURCE_ROOT": str(REPO_ROOT),
                "MCT_DJ_BRIDGE_URL": f"http://127.0.0.1:{self.bridge_port}",
            })
            self.write_lease_file()
            port_file = workdir / "ports.json"
            self.log = open(workdir / "mct-acq-e2e.log", "wb")
            self.proc = subprocess.Popen(
                [binary, "--backend", "scripted",
                 "--scenario", str(common.engine_path(sc)),
                 "--port-file", str(port_file), "--encoder", encoder,
                 "--pure-wait-scale", str(sc["pure_wait_scale"])],
                cwd=workdir, env=env, stdout=self.log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 30
            while not port_file.is_file():
                if self.proc.poll() is not None or time.monotonic() > deadline:
                    raise HookError("mct-acq-e2e did not start; see mct-acq-e2e.log")
                time.sleep(0.02)
            ports = json.loads(port_file.read_text())
            self.port, self.control_port = int(ports["port"]), int(ports["control_port"])
            if common.PRODUCTION_PORT in (self.port, self.control_port):
                raise HookError("refusing to use the production port 8000")
            self.hook("POST", "/__test/db", {"path": str(workdir / "data" / "recordings.db")})
            self.hook("POST", "/__test/state", {"disk": sc["disk"], "configs_dir": [sc["config_name"]]})
            self.hook("POST", "/__test/health", health)
            self.hook("POST", "/__test/sync_dj", {"mode": "noop"})
            self.start_bridge()

        def start_bridge(self) -> None:
            """The real DJ bridge, under the guards, on the port the server was given."""
            if not (workdir / "data" / "recordings.db").is_file():
                raise HookError("mct-acq-e2e has not created data/recordings.db; the DJ bridge cannot start")
            env = dict(os.environ)  # the runner's guard environment (MCT_NO_HW, MCT_DATAJOINT=off)
            env.update({"MCT_BRIDGE_ROOT": str(workdir), "PYTHONUNBUFFERED": "1"})
            env.pop("MCT_ORACLE_TREE", None)
            log = open(workdir / "dj-bridge.log", "wb")
            self.bridge_proc = subprocess.Popen(
                [sys.executable, "-c", BRIDGE_LAUNCH, str(self.bridge_port)],
                cwd=workdir, env=env, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 120
            while not port_in_use(self.bridge_port):
                if self.bridge_proc.poll() is not None or time.monotonic() > deadline:
                    raise HookError("the DJ bridge did not start; see dj-bridge.log")
                time.sleep(0.05)
            self.server_info["bridge"] = "multi_camera.backend.dj_bridge (real, guarded)"

        def stop_server(self) -> dict:
            for name in list(self.ws):
                self._ws_close(name)
            report = {}
            if self.proc is not None and self.proc.poll() is None:
                started = time.monotonic()
                self.proc.terminate()
                try:
                    report["exit_code"] = self.proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
                    report["exit_code"] = "killed after 60 s"
                report["shutdown_s"] = round(time.monotonic() - started, 3)
            elif self.proc is not None:
                report["exit_code"] = self.proc.returncode
                report["died_before_sigterm"] = True
            if self.bridge_proc is not None and self.bridge_proc.poll() is None:
                self.bridge_proc.terminate()
                try:
                    self.bridge_proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    self.bridge_proc.kill()
                    self.bridge_proc.wait()
            for link in self.links:
                if link.is_symlink():
                    link.unlink()
            return report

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

        def quiesce(self, rounds: int = 6) -> None:
            time.sleep(0.02 * rounds)

        # -- what differs from the Python side ---------------------------------------------

        def rig_intervene(self, spec: dict) -> None:
            self.control("POST", "/intervene", {"op": spec["op"], "serial": str(spec["serial"])})

        def rig_stall(self, spec: dict) -> None:
            self.control("POST", "/stall", {"op": spec["op"], "seconds": spec.get("seconds")})

        def sidecar_fault(self, spec) -> None:
            if spec == "clear":
                for link in self.links:
                    if link.is_symlink():
                        link.unlink()
                self.links.clear()
                return
            if spec["errno"] != "ENOSPC":
                raise HookError(f"sidecar_fault: only ENOSPC can be produced on the Rust side, not {spec['errno']}")
            link = workdir / (spec["recording"] + ".json")
            link.parent.mkdir(parents=True, exist_ok=True)
            os.symlink("/dev/full", link)
            self.links.append(link)

        def status_now(self) -> str:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            try:
                conn.request("GET", V1 + "/recording_status")
                return json.loads(conn.getresponse().read())
            finally:
                conn.close()

        def hang_evidence(self) -> dict:
            return {"rust_outcome": self.control("GET", "/outcome"), "rig": self.control("GET", "/rig")}

        def side_snapshot(self) -> dict:
            return {"rust_outcome": self.control("GET", "/outcome")}

        def step_expect_pending(self, i: int, step: dict) -> None:
            # In the oracle this asserts Python's frozen loop (K35).  Rust is responsive
            # (DV10): record what was pending; the comparison requires every request
            # that responsive_expect marks ``timing: immediate`` to be answered.
            actual = {rid: self.background[rid].is_alive() for rid in step["expect_pending"]}
            self.events.append({"step": i, "kind": "expect_pending",
                                "ids": list(step["expect_pending"]), "pending_actual": actual})

        def step_ws_collect(self, i: int, step: dict) -> None:
            name = step["ws_collect"]
            if name in dv10_ws and step.get("count") is not None:
                remaining = max(len(dv10_ws[name]) - self.ws[name]["taken"], 0)
                step = {**step, "count": min(int(step["count"]), remaining)}
            super().step_ws_collect(i, step)

        def step_wait_status(self, i: int, step: dict) -> None:
            want = step["wait_status"]
            deadline = time.monotonic() + float(step.get("timeout", 20))
            while True:
                got = self.status_now()
                if got == want:
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError(f"steps[{i}]: status never became {want!r} (is {got!r})")
                time.sleep(0.005)
            if step.get("quiesce", True):
                self.quiesce()
            self.events.append({"step": i, "kind": "wait_status", "status": want})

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
                elif key == "disk":
                    d.hook("POST", "/__test/state", {key: value})
                else:
                    raise HookError(f"control: unsupported key {key!r} in an L2.5 scenario")

    driver = RustDriver()
    driver.h.control = Control(driver)
    error = None
    final = None
    shutdown = {}
    end_state = {}

    def write_transcript() -> None:
        transcript = {
            "schema": gen.TRANSCRIPT_SCHEMA, "id": sc["id"], "side": "rust",
            "server": driver.server_info,
            "events": sr._jsonable(driver.events),
            "final": sr._jsonable(final) if final is not None else None,
            "end_state": end_state, "shutdown": shutdown,
            "driver_error": error,
        }
        Path(out_path).write_text(sr.dump_json(transcript), encoding="utf-8")

    def overrun() -> None:
        nonlocal error
        error = f"the Rust side overran the scenario deadline of {sc['deadline_s']} s"
        try:
            if driver.proc is not None and driver.proc.poll() is None:
                driver.proc.kill()
            if driver.bridge_proc is not None and driver.bridge_proc.poll() is None:
                driver.bridge_proc.kill()
            write_transcript()
        finally:
            os._exit(5)

    with common.Watchdog(float(sc["deadline_s"]), overrun):
        try:
            driver.start_server()
            driver.run_steps()
            final = driver.finish()
            end_state = {"outcome": driver.control("GET", "/outcome"), "rig": driver.control("GET", "/rig"),
                         "status": driver.status_now()}
        except Exception as e:  # noqa: BLE001  (recorded: a run that cannot finish is a result)
            error = f"{type(e).__name__}: {e}"
        finally:
            try:
                shutdown = driver.stop_server()
            except Exception as e:  # noqa: BLE001
                error = error or f"stop_server: {type(e).__name__}: {e}"
    write_transcript()
    sys.stdout = real_stdout
    return 0 if error is None else 4


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
