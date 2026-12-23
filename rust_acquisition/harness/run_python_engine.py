"""Run the Python reference engine under the hardware safety harness (plan §2.1, §9; WP53).

The reference is the oracle tree O's ``FlirRecorder`` (``make_oracle_tree.sh``),
driven directly - never the FastAPI app - for one configure / record / close
cycle::

    python3 -m rust_acquisition.harness.run_python_engine \\
        --oracle <O> --config <generated test yaml> --run-id h1-py-01 --frames 300

What it does, in order
----------------------
1. Refuses to run under ``CI=true`` or ``MCT_PRODUCTION``, without a config
   file (``config_file=None`` / ``num_cams`` mode selects cameras by index),
   with a config under ``/configs`` or naming a camera outside the allocation,
   and with any output location under ``/configs``.
2. Loads ``ALLOCATION.yaml`` and runs the start checks (:mod:`safety`); takes
   the hardware locks (:mod:`alloc`).
3. Installs :mod:`pyspin_guard` on the PySpin module **before**
   ``simple_pyspin`` or the recorder are imported, attaches the pre-Init gate,
   the found-state check, the PTP gate and the restore snapshotter.
4. Imports ``FlirRecorder`` from O (verified with ``make_oracle_tree.sh
   --verify``) and applies the shims (:func:`apply_recorder_shims`):

   * **action keys** - the guard rewrites the interface and camera keys to the
     test values on the way in; after configure the camera keys are read back
     and must equal them;
   * **PTP** - ``synchronize_cameras`` aborts if any camera reads
     ``GevIEEE1588 == False`` outside a production-idle window, instead of
     enabling it;
   * **GPIO** - the config must have ``line0/2/3: Off`` unless the allocation
     grants ``allow_gpio`` (and ``line2_free`` for the 3V3 output); the guard
     denies the Line writes independently;
   * ``reset_cameras``, ``restore_camera_defaults`` and ``force_camera_ip`` are
     replaced by refusals, and ``configure_cameras`` refuses ``config_file=None``.
5. Starts the production-endpoint poller and the watchdog, configures, samples
   PTP between runs, records ``--frames`` frames, samples PTP again.
6. Always: restores every written node (:mod:`restore`), closes the recorder,
   releases the locks, and writes ``REPORT.json`` - or ``ABORTED.json`` if a
   gate, the poller or the watchdog stopped the run.

Outputs, under ``<root>/<run-id>/``: ``python_write_log.jsonl`` (the guard's
audit log: H1's Python write log), ``REPORT.json`` (per-camera write logs for
the phases ``configure`` / ``start`` / ``run``, found states, gate results, PTP samples,
first-frame latency, restore reports), the recording under ``python/``.

Simulation
----------
``--sim-rig rig.json`` runs the same code on the oracle's ``fake_pyspin``
(requires ``MCT_NO_HW=1``, the default) with host evidence from fixture trees
(``--sim-host``).  This is how the runner is tested; a hardware run (no
``--sim-rig``) needs ``MCT_NO_HW=0`` and the real allocation, and is first
exercised by WP60/WP61.

Exit status: 0 completed, 2 refused before any camera was touched, 3 aborted,
1 internal error.

Tests: ``pytest rust_acquisition/harness/run_python_engine.py``.
"""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import rust_acquisition.oracle.guards as guards  # noqa: E402  (first: no DataJoint, no unguarded PySpin)

import argparse  # noqa: E402
import asyncio  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import traceback  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any, Mapping, Optional  # noqa: E402

from rust_acquisition.harness import (alloc, config_scan, netns_evidence, prod_endpoints, pyspin_guard,  # noqa: E402
                                      restore, safety, watchdog)

HERE = os.path.dirname(os.path.abspath(__file__))
MAKE_ORACLE = os.path.join(HERE, "..", "oracle", "make_oracle_tree.sh")
RECORDER_REL = os.path.join("multi_camera", "acquisition", "flir_recording_api.py")
WRITE_LOG_NAME = "python_write_log.jsonl"
REPORT_NAME = "REPORT.json"
#: The phases whose camera writes H1 compares between the two stacks.  ``start`` ends with the
#: ``ActionCommand``; ``run`` is everything after it inside ``start_acquisition`` (the recorder's
#: own level-1 latches and its teardown script).  The teardown part starts at the first
#: ``EndAcquisition`` marker of the audit log.
H1_PHASES = ("configure", "start", "run")
ACTION_KEY_NODES = {"ActionDeviceKey": "device_key", "ActionGroupKey": "group_key", "ActionGroupMask": "group_mask"}
EXIT_OK, EXIT_ERROR, EXIT_REFUSED, EXIT_ABORTED = 0, 1, 2, 3


class Refused(Exception):
    """The run was refused before any camera was touched."""


@dataclass
class RunRequest:
    """One run of the Python reference."""

    oracle_dir: str
    config_file: Optional[str]
    run_id: str
    root: str = alloc.DEFAULT_ROOT
    allocation_path: Optional[str] = None
    frames: int = 100
    iface: str = safety.CAMERA_NIC
    first_frame_latency: bool = True
    #: Simulation only: a fake_pyspin rig (JSON) and optional host fixtures (JSON).
    sim_rig: Optional[str] = None
    sim_host: Optional[str] = None
    configs_dir: str = config_scan.PRODUCTION_CONFIGS
    poll_interval_s: float = prod_endpoints.POLL_INTERVAL_S
    #: Cameras that may read PTP ``Master`` (``--allow-ptp-master``; default none).  An explicit
    #: override by the rig's owner, recorded in REPORT.json as ``ptp_master_override``.
    allow_ptp_master: tuple = ()

    @property
    def simulation(self) -> bool:
        return self.sim_rig is not None


# --------------------------------------------------------------------------------------
# Refusals and shims
# --------------------------------------------------------------------------------------


def check_request(request: RunRequest, environ: Mapping[str, str]) -> str:
    """Every refusal that needs no allocation; returns the validated run directory."""
    try:
        safety.refuse_environment(environ)
    except safety.SafetyError as exc:
        raise Refused(str(exc)) from exc
    if not request.config_file:
        raise Refused("config_file=None is refused: without a config the recorder selects cameras by index "
                      "(num_cams), which is forbidden on hardware")
    no_hw = environ.get("MCT_NO_HW", "1").strip()
    if request.simulation:
        if no_hw != "1":
            raise Refused("--sim-rig is a simulation and needs MCT_NO_HW=1")
        if request.configs_dir != config_scan.PRODUCTION_CONFIGS and not os.path.isdir(request.configs_dir):
            raise Refused(f"--configs-dir {request.configs_dir} does not exist")
    else:
        if no_hw != "0":
            raise Refused("a hardware run needs MCT_NO_HW=0 (and the real allocation); use --sim-rig to simulate")
        if (request.configs_dir != config_scan.PRODUCTION_CONFIGS or request.sim_host
                or request.poll_interval_s != prod_endpoints.POLL_INTERVAL_S):
            raise Refused("--configs-dir, --sim-host and --poll-interval are simulation options")
    if request.poll_interval_s <= 0:
        raise Refused("--poll-interval must be positive")
    if request.frames <= 0:
        raise Refused("--frames must be positive")
    if not os.path.isfile(request.config_file):
        raise Refused(f"config file {request.config_file} does not exist")
    if config_scan.under(request.config_file, request.configs_dir):
        raise Refused(f"{request.config_file} is a production config under {request.configs_dir}; generate a test "
                      "config (config_scan.write_test_config) instead")
    try:
        return safety.run_dir(request.root, request.run_id, request.configs_dir,
                              require_under=None if request.simulation else safety.DATA_ROOT)
    except safety.SafetyError as exc:
        raise Refused(str(exc)) from exc


def apply_recorder_shims(recorder_class, safety_state: safety.Safety, ptp: watchdog.PtpWatchdog,
                         allocation: alloc.Allocation) -> None:
    """Patch the recorder class of O for a hardware-safe reference run (see the module text)."""
    original_configure = recorder_class.configure_cameras
    original_synchronize = recorder_class.synchronize_cameras

    async def configure_cameras(self, config_file=None, num_cams=None, trigger=True):
        if not config_file or num_cams is not None:
            raise safety.SafetyError("config_file=None / num_cams is refused: index-based camera selection is "
                                     "forbidden on hardware")
        config_scan.check_test_config(config_scan.load_config(config_file), allocation)
        return await original_configure(self, config_file=config_file, trigger=trigger)

    async def synchronize_cameras(self):
        disabled = []
        for camera in self.cams:
            if not camera.GevIEEE1588:
                disabled.append(str(camera.DeviceSerialNumber))
        if disabled:
            if not safety_state.ptp_window_open():
                raise watchdog.WatchdogAbort(
                    f"cameras {sorted(disabled)} read GevIEEE1588 == False outside a production-idle window; "
                    "enabling PTP could move the grandmaster of the shared domain")
            ptp.note_ptp_enabled(disabled)
        return await original_synchronize(self)

    def refused(name: str):
        def method(self, *args, **kwargs):
            raise safety.SafetyError(f"FlirRecorder.{name} is never called by the Python reference (plan §9.4)")
        method.__name__ = name
        return method

    async def reset_cameras(self, *args, **kwargs):
        raise safety.SafetyError("FlirRecorder.reset_cameras is never called by the Python reference (plan §9.4)")

    recorder_class.configure_cameras = configure_cameras
    recorder_class.synchronize_cameras = synchronize_cameras
    recorder_class.reset_cameras = reset_cameras
    recorder_class.restore_camera_defaults = refused("restore_camera_defaults")
    recorder_class.force_camera_ip = refused("force_camera_ip")


def verify_action_keys(cameras: Mapping[str, Any], remap: Mapping[str, int]) -> dict:
    """Read each camera's action keys; rewrite (through the guard's remap) any that are not the test values.

    Returns ``serial -> {node: value read after the check}``; raises if a key
    still differs.  This is the "camera key rewrite after configure" of plan §9.3.
    """
    result = {}
    for serial, camera in cameras.items():
        keys = {}
        for node, key in ACTION_KEY_NODES.items():
            try:
                current = getattr(camera, node)
            except Exception as exc:  # noqa: BLE001
                # Write-only on BFS-PGE-31S4C (hardware 2026-12-09): cannot be read back. Write the test value
                # again through the guard (which remaps and logs it) and record it as written, not read.
                if "not readable" not in str(exc):
                    raise
                keys[node] = None
                keys[node + "_verified_by"] = "unreadable (write-only); every write to it is remapped by the guard"
                continue
            if current != remap[key]:
                setattr(camera, node, remap[key])
            keys[node] = getattr(camera, node)
            if keys[node] != remap[key]:
                raise safety.SafetyError(f"camera {serial} {node} reads {keys[node]:#x}, not the test value "
                                         f"{remap[key]:#x}; refusing to send an action command")
        result[serial] = keys
    return result


# --------------------------------------------------------------------------------------
# The run
# --------------------------------------------------------------------------------------


def verify_oracle(oracle_dir: str) -> dict:
    """Refuse anything that is not an intact oracle tree O; return its ``ORACLE_TREE.json``."""
    proc = subprocess.run(["bash", MAKE_ORACLE, "--verify", oracle_dir], capture_output=True, text=True)
    if proc.returncode != 0:
        raise Refused(f"{oracle_dir} is not an intact oracle tree O: {proc.stderr.strip() or proc.stdout.strip()}")
    with open(os.path.join(oracle_dir, "ORACLE_TREE.json"), "r", encoding="utf-8") as handle:
        return json.load(handle)


def _import_recorder(oracle_dir: str):
    """Import ``multi_camera.acquisition.flir_recording_api`` from O (never from the working tree)."""
    sys.path.insert(0, oracle_dir)
    for name in [m for m in sys.modules if m == "multi_camera" or m.startswith("multi_camera.")]:
        del sys.modules[name]
    import multi_camera.acquisition.flir_recording_api as fra

    expected = os.path.realpath(os.path.join(oracle_dir, RECORDER_REL))
    if os.path.realpath(fra.__file__) != expected:
        raise Refused(f"the recorder was imported from {fra.__file__}, not from O ({expected})")
    return fra


def _load_json(path: Optional[str]) -> dict:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


class EngineRun:
    """One guarded configure / record / close cycle of the Python reference."""

    def __init__(self, request: RunRequest, environ: Optional[Mapping[str, str]] = None):
        self.request = request
        self.environ = dict(os.environ if environ is None else environ)
        self.report: dict = {"schema": "mct-python-engine-report", "version": 1, "run_id": request.run_id,
                             "mode": "simulation" if request.simulation else "hardware", "status": "error",
                             "frames": request.frames, "config_file": request.config_file}
        self.run_dir: Optional[str] = None
        self.guard = None
        self.safety: Optional[safety.Safety] = None
        self.dog: Optional[watchdog.Watchdog] = None
        self.recorder = None
        self._recording = threading.Event()

    # -- set-up (no camera is touched) --------------------------------------------------

    def prepare(self) -> None:
        request = self.request
        self.run_dir = check_request(request, self.environ)
        self.report["oracle"] = verify_oracle(request.oracle_dir)
        try:
            self.allocation = alloc.load_allocation(request.allocation_path, request.root)
            self.safety = safety.Safety(self.allocation, probe=None, environ=self.environ,
                                        configs_dir=request.configs_dir,
                                        require_access_status=not request.simulation)
            self.report["start_checks"] = self.safety.start_checks()
            self.config = config_scan.load_config(request.config_file)
            config_scan.check_test_config(self.config, self.allocation)
        except (alloc.AllocationError, config_scan.ConfigScanError, config_scan.ExclusivityError,
                safety.SafetyError) as exc:
            raise Refused(f"{type(exc).__name__}: {exc}") from exc
        self.serials = sorted(config_scan.serials_in_config(self.config))
        os.makedirs(os.path.join(self.run_dir, "python"), exist_ok=True)

    def _pyspin_module(self):
        if self.request.simulation:
            from rust_acquisition.oracle import fake_pyspin

            guards.install_fake_pyspin(fake_pyspin)
            fake_pyspin.control.load_rig(_load_json(self.request.sim_rig))
            return fake_pyspin
        import PySpin  # the vendor module: only reachable with MCT_NO_HW=0

        return PySpin

    def _probe(self, simple_pyspin) -> safety.HostProbe:
        def list_cameras():
            return simple_pyspin.list_cameras()

        if not self.request.simulation:
            return safety.LiveProbe(self.guard, list_cameras, iface=self.request.iface,
                                    harness_pids=(os.getpid(),))
        host = _load_json(self.request.sim_host)
        base = os.path.join(self.run_dir, "sim_host")
        proc_root = host.get("proc_root") or netns_evidence.make_proc(os.path.join(base, "proc"))
        sys_root = host.get("sys_root") or netns_evidence.make_sys(os.path.join(base, "sys"), self.request.iface,
                                                                   rx_bytes=0, rx_dropped=0)
        address = tuple(host.get("iface", ("192.168.1.1", "255.255.255.0")))
        probe = safety.LiveProbe(self.guard, list_cameras, iface=self.request.iface, proc_root=proc_root,
                                 sys_root=sys_root, iface_ipv4=lambda _iface: address, sleep=lambda _seconds: None)
        statuses = host.get("access_status") or {}
        if statuses:
            live_rows = probe.camera_rows

            def camera_rows():
                rows = live_rows()
                for serial, status in statuses.items():
                    if serial in rows:
                        rows[serial]["DeviceAccessStatus"] = status
                return rows

            probe.camera_rows = camera_rows
            self.safety.require_access_status = True
        return probe

    # -- abort plumbing -----------------------------------------------------------------

    def _on_abort(self, reason: str) -> None:
        print(f"[run_python_engine] ABORT: {reason}", file=sys.stderr, flush=True)
        recorder = self.recorder
        if recorder is not None and self._recording.is_set():
            try:
                recorder.stop_acquisition()
            except Exception as exc:  # noqa: BLE001
                print(f"[run_python_engine] stop_acquisition failed: {exc}", file=sys.stderr, flush=True)

    def _ptp_sample(self, cameras: Mapping[str, Any], label: str) -> None:
        previous, self.guard.phase = self.guard.phase, "watchdog"
        try:
            violations = self.ptp.sample_between_runs(watchdog.read_ptp(cameras))
        finally:
            self.guard.phase = previous
        if violations:
            self.dog.abort(f"PTP watchdog ({label}): " + "; ".join(violations))
        self.dog.require_ok()

    # -- the cycle ----------------------------------------------------------------------

    def execute(self) -> None:
        request, allocation = self.request, self.allocation
        module = self._pyspin_module()
        log_path = os.path.join(self.run_dir, WRITE_LOG_NAME)
        self.guard = guard = pyspin_guard.install(
            module, pyspin_guard.GuardConfig.from_allocation(allocation, log_path=log_path))
        self.report["write_log_file"] = log_path
        allow_master = sorted({str(s) for s in request.allow_ptp_master})
        outside = [s for s in allow_master if s not in set(map(str, allocation.serials))]
        if outside:
            raise Refused(f"--allow-ptp-master names cameras outside the allocation: {', '.join(outside)}")
        self.ptp = watchdog.PtpWatchdog(self.serials, allow_master=allow_master)
        if allow_master:
            print(f"[run_python_engine] OVERRIDE --allow-ptp-master: a PTP Master is accepted on "
                  f"{', '.join(allow_master)} (the PTP gate still closes when it is seen)", flush=True)
        self.report["ptp_master_override"] = {"allowed": allow_master, "seen_master": []}
        self.safety.ptp_watchdog = self.ptp
        self.safety.attach(guard)
        snapshotter = restore.Snapshotter(guard)
        if request.first_frame_latency:
            guard.enable_first_frame_latency()

        import simple_pyspin  # after the guard: its first PySpin call is already policed

        pyspin_guard.require_installed(sys.modules["PySpin"])
        self.safety.probe = self._probe(simple_pyspin)
        fra = _import_recorder(request.oracle_dir)
        apply_recorder_shims(fra.FlirRecorder, self.safety, self.ptp, allocation)

        checks = [watchdog.allocation_check(allocation), watchdog.netns_check(self.safety.probe.netns)]
        if not request.simulation:
            checks.append(watchdog.free_space_check(request.root))
            checks.append(watchdog.growth_check(
                lambda: netns_evidence.read_counter(request.iface, "rx_dropped")))
        self.dog = watchdog.Watchdog(checks, self._on_abort)
        poller = prod_endpoints.EndpointPoller(allocation, self.safety.endpoint_baseline, self.dog.abort,
                                               interval_s=request.poll_interval_s, configs_dir=request.configs_dir)
        cameras: dict = {}
        restore_reports: dict = {}
        with self.dog, poller:
            try:
                self.recorder = recorder = fra.FlirRecorder()
                guard.phase = "configure"
                asyncio.run(recorder.configure_cameras(config_file=request.config_file))
                cameras = {str(camera.DeviceSerialNumber): camera for camera in recorder.cams}
                self.dog.require_ok()
                guard.phase = "action-keys"
                if recorder.trigger:
                    self.report["action_keys"] = verify_action_keys(cameras, guard.table.remap)
                self._ptp_sample(cameras, "before the run")

                guard.phase, guard.phase_after_action = "start", "run"
                self._recording.set()
                try:
                    recorder.start_acquisition(recording_path=os.path.join(self.run_dir, "python", "rec"),
                                               max_frames=request.frames)
                finally:
                    self._recording.clear()
                    guard.phase_after_action = None
                self.dog.require_ok()
                self.report["first_frame_latency_ns"] = guard.first_frame_latency_ns()
                self._ptp_sample(cameras, "after the run")
            finally:
                # Leave as found: restore, then release.  Runs on success, abort and error alike.
                if self.recorder is not None:
                    held = {serial: camera for camera in self.recorder.cams for serial in guard.held
                            if getattr(camera, "cam", None) is guard.handle(serial)}
                    try:
                        restore_reports = restore.restore_all(
                            guard, snapshotter, {s: restore.SimplePyspinPort(c) for s, c in held.items()},
                            release=False)
                    finally:
                        guard.phase = "close"
                        self.recorder.close()
                self.report["restore"] = {s: r.as_json() for s, r in restore_reports.items()}
                self.report["released"] = not guard.held
                self._collect()
        failed = {s: r.failures for s, r in restore_reports.items() if not r.ok}
        if failed:
            raise safety.SafetyError(f"restore failed for {sorted(failed)}: {failed}")
        if guard.held:
            raise safety.SafetyError(f"cameras {sorted(guard.held)} are still held after close")

    def _collect(self) -> None:
        guard = self.guard
        self.report["write_log"] = {serial: guard.write_log(serial, phases=H1_PHASES) for serial in self.serials}
        self.report["interface_write_log"] = [e for e in guard.write_log(phases=H1_PHASES)
                                              if e["scope"].startswith("iface:")]
        self.report["denied"] = [e for e in guard.log if e["decision"] == "deny"]
        self.report["ptp_samples"] = self.ptp.samples
        self.report["ptp_master_override"] = {"allowed": sorted(self.ptp.allow_master),
                                              "seen_master": sorted(self.ptp.master_allowed_seen)}
        self.report["safety"] = self.safety.report()
        self.report["recording"] = sorted(os.listdir(os.path.join(self.run_dir, "python")))
        if self.request.simulation:
            log = sys.modules["PySpin"].control.oplog.snapshot()
            self.report["sim_device_ops"] = [
                {k: e[k] for k in ("scope", "map", "node", "op", "value", "args", "error") if k in e}
                for e in log if e["op"] in ("write", "write_int", "exec", "Init", "DeInit", "GetByIndex",
                                            "GetBySerial", "BeginAcquisition", "EndAcquisition")]

    # -- entry --------------------------------------------------------------------------

    def run(self) -> int:
        """Run the whole cycle and return the process exit status."""
        lock = None
        try:
            self.prepare()
            try:
                lock = alloc.HwLock(self.serials, root=self.request.root,
                                    owner=f"run_python_engine {self.request.run_id}").acquire()
            except alloc.LockError as exc:
                raise Refused(str(exc)) from exc
            self.execute()
            self.report["status"] = "ok"
            return EXIT_OK
        except Refused as exc:
            self.report.update(status="refused", reason=str(exc))
            print(f"[run_python_engine] REFUSED: {exc}", file=sys.stderr, flush=True)
            return EXIT_REFUSED
        except Exception as exc:  # noqa: BLE001 - every failure after set-up is an abort with a record
            reason = (self.dog.reason if self.dog is not None and self.dog.reason else
                      f"{type(exc).__name__}: {exc}")
            self.report.update(status="aborted", reason=reason, traceback=traceback.format_exc())
            print(f"[run_python_engine] ABORTED: {reason}", file=sys.stderr, flush=True)
            if self.safety is not None and self.guard is not None:
                self.report.setdefault("safety", self.safety.report())
                self.report.setdefault("denied", [e for e in self.guard.log if e["decision"] == "deny"])
            if self.run_dir is not None:
                watchdog.write_aborted_json(self.run_dir, reason, {
                    "run_id": self.request.run_id,
                    "found_state": self.safety.found_state if self.safety else {},
                    "restore": self.report.get("restore", {}), "released": self.report.get("released"),
                    "error": f"{type(exc).__name__}: {exc}"})
            return EXIT_ABORTED
        finally:
            if lock is not None:
                lock.release()
            if self.run_dir is not None and os.path.isdir(self.run_dir):
                path = os.path.join(self.run_dir, REPORT_NAME)
                with open(path + ".tmp", "w", encoding="utf-8") as handle:
                    json.dump(self.report, handle, indent=2, default=repr)
                    handle.write("\n")
                os.replace(path + ".tmp", path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_python_engine", description=__doc__.split("\n\n")[0])
    parser.add_argument("--oracle", required=True, help="oracle tree O built by oracle/make_oracle_tree.sh")
    parser.add_argument("--config", default=None, help="generated test camera YAML (required; never under /configs)")
    parser.add_argument("--run-id", required=True, help="name of the output directory under --root")
    parser.add_argument("--root", default=alloc.DEFAULT_ROOT, help=f"run root (default {alloc.DEFAULT_ROOT})")
    parser.add_argument("--allocation", default=None, help="ALLOCATION.yaml (default <root>/ALLOCATION.yaml)")
    parser.add_argument("--frames", type=int, default=100, help="frames to record (default 100)")
    parser.add_argument("--iface", default=safety.CAMERA_NIC, help="camera NIC (default enp6s0)")
    parser.add_argument("--no-first-frame-latency", action="store_true", help="do not hook GetNextImage (H3 metric)")
    parser.add_argument("--allow-ptp-master", default="", metavar="SERIAL[,SERIAL]",
                        help="accept GevIEEE1588Status == Master on these allocated cameras (default: none; a "
                             "Master aborts the run).  An explicit override, recorded in REPORT.json")
    parser.add_argument("--sim-rig", default=None, help="simulation: fake_pyspin rig (JSON); needs MCT_NO_HW=1")
    parser.add_argument("--sim-host", default=None, help="simulation: host fixtures (JSON: proc_root, sys_root, "
                                                         "iface, access_status)")
    parser.add_argument("--configs-dir", default=config_scan.PRODUCTION_CONFIGS,
                        help="simulation: stand-in for the production config directory")
    parser.add_argument("--poll-interval", type=float, default=prod_endpoints.POLL_INTERVAL_S,
                        help="simulation: production-endpoint poll interval in seconds (hardware: always 30)")
    return parser


def parse_serial_list(text: Optional[str]) -> tuple:
    """``"1,2"`` -> ``("1", "2")``; empty for ``None`` or ``""``."""
    return tuple(part.strip() for part in (text or "").split(",") if part.strip())


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    request = RunRequest(oracle_dir=os.path.abspath(args.oracle), config_file=args.config, run_id=args.run_id,
                         root=args.root, allocation_path=args.allocation, frames=args.frames, iface=args.iface,
                         first_frame_latency=not args.no_first_frame_latency, sim_rig=args.sim_rig,
                         sim_host=args.sim_host, configs_dir=args.configs_dir, poll_interval_s=args.poll_interval,
                         allow_ptp_master=parse_serial_list(args.allow_ptp_master))
    try:
        return EngineRun(request).run()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return EXIT_ERROR


# --------------------------------------------------------------------------------------
# Tests (simulation only: fake_pyspin, fixture host trees, a temporary root)
# --------------------------------------------------------------------------------------

_A, _B = "24000001", "24000002"
_FAR = {"start": "2000-01-01T00:00:00+00:00", "end": "2999-01-01T00:00:00+00:00"}


_ORACLE_TREE: list = []


def _oracle_tree() -> str:
    """Build the oracle tree O once per test process (39 MB), removed at exit (test helper)."""
    if not _ORACLE_TREE:
        import atexit
        import shutil
        import tempfile

        base = tempfile.mkdtemp(prefix="mct-wp53-oracle-")
        atexit.register(shutil.rmtree, base, ignore_errors=True)
        built = subprocess.run(["bash", MAKE_ORACLE, os.path.join(base, "O")], capture_output=True, text=True)
        assert built.returncode == 0, built.stderr
        _ORACLE_TREE.append(os.path.join(base, "O"))
    return _ORACLE_TREE[0]


class _Sim:
    """A temporary root with an allocation, a test config, a rig and an oracle tree (test helper)."""

    def __init__(self, tmp_path, serials=(_A, _B), gpio=None, chunk_data=(), camera_nodes=None, allocation=None,
                 rig_extra=None):
        import yaml

        self.tmp = str(tmp_path)
        self.root = os.path.join(self.tmp, "root")
        self.configs = os.path.join(self.tmp, "configs")
        os.makedirs(self.root)
        config_scan._write_config(os.path.join(self.configs, "other_lab.yaml"), ["5", "6"])
        data = alloc.example_allocation(serials=[_A, _B], window=_FAR, expires="2999-01-01T00:00:00+00:00")
        data.update(allocation or {})
        with open(os.path.join(self.root, alloc.ALLOCATION_NAME), "w", encoding="utf-8") as handle:
            yaml.safe_dump(data, handle)
        self.config = config_scan._write_config(
            os.path.join(self.root, "configs", "test.yaml"), serials, gpio=gpio,
            extra={"acquisition-settings": {"exposure_time": 15000, "frame_rate": 30, "chunk_data": list(chunk_data),
                                            "video_segment_len": 0}})
        nodes = {"GevSCPSPacketSize": 9000, "GevIEEE1588": True}
        cameras = []
        for index, serial in enumerate((_A, _B, "24009999")):
            cameras.append({"serial": serial, "sensor": {"width": 128, "height": 96},
                            "nodes": dict(nodes, **(camera_nodes or {}).get(serial, {})),
                            "ptp_offsets_ns": [100 + index], "timestamp_offset_ns": 1000 * index})
        rig = {"pacing": {"mode": "realtime", "rate_hz": 200.0}, "cameras": cameras}
        rig.update(rig_extra or {})
        self.rig = os.path.join(self.tmp, "rig.json")
        with open(self.rig, "w", encoding="utf-8") as handle:
            json.dump(rig, handle)
        self.oracle = _oracle_tree()

    def run(self, run_id="run1", env=None, extra=(), config="default", oracle=None, frames=12, timeout=180):
        environ = {k: v for k, v in os.environ.items() if k not in ("CI", "MCT_PRODUCTION")}
        environ.update({"MCT_HW_ALLOWLIST": f"{_A},{_B}", "MCT_NO_HW": "1", "MCT_DATAJOINT": "off",
                        "PYTHONPATH": _REPO_ROOT})
        environ.update(env or {})
        command = [sys.executable, "-m", "rust_acquisition.harness.run_python_engine", "--oracle",
                   oracle or self.oracle, "--run-id", run_id, "--root", self.root, "--frames", str(frames),
                   "--sim-rig", self.rig, "--configs-dir", self.configs]
        if config is not None:
            command += ["--config", self.config if config == "default" else config]
        proc = subprocess.run(command + list(extra), capture_output=True, text=True, env=environ, timeout=timeout,
                              cwd=self.tmp)
        report_path = os.path.join(self.root, run_id, REPORT_NAME)
        report = json.load(open(report_path)) if os.path.isfile(report_path) else None
        return proc, report

    def aborted(self, run_id="run1"):
        path = os.path.join(self.root, run_id, watchdog.ABORTED_NAME)
        return json.load(open(path)) if os.path.isfile(path) else None


def _device_writes(report, scope):
    return [{k: e[k] for k in ("map", "node", "op", "value") if k in e} for e in report["sim_device_ops"]
            if e["scope"] == scope and e["op"] in ("write", "write_int", "exec") and "error" not in e]


def test_reference_run_on_the_fake_writes_log_remaps_keys_and_restores(tmp_path):
    sim = _Sim(tmp_path)
    proc, report = sim.run()
    assert proc.returncode == EXIT_OK, proc.stderr[-3000:]
    assert report["status"] == "ok" and report["mode"] == "simulation" and report["released"] is True
    assert report["oracle"]["base_commit"].startswith("4e91529") and len(report["oracle"]["patches"]) == 2
    remap = {"ActionDeviceKey": 0x4D435452, "ActionGroupKey": 0x5254, "ActionGroupMask": 0x80000000}
    assert report["action_keys"] == {_A: remap, _B: remap}

    # The camera outside the config and allowlist was never selected, initialised or written.
    ops = report["sim_device_ops"]
    # (Its only appearance is the gate's read-only TL enumeration, which hands out no handle.)
    assert {e["op"] for e in ops if e["scope"] == "cam:24009999"} == {"GetByIndex"}
    assert sorted(e["scope"] for e in ops if e["op"] == "Init") == [f"cam:{_A}", f"cam:{_B}"]

    # H1's Python write log, per camera.  The whole audit log (which also holds the watchdog latches
    # and the restore writes) equals what reached the device.
    full_log = [json.loads(line) for line in open(report["write_log_file"])]
    assert {e["phase"] for e in report["write_log"][_A]} == {"configure", "start", "run"}
    for serial in (_A, _B):
        log = report["write_log"][serial]
        device = _device_writes(report, f"cam:{serial}")
        everything = [{k: e[k] for k in ("map", "node", "op", "value") if k in e} for e in full_log
                      if e["scope"] == f"cam:{serial}" and e["op"] in ("write", "write_int", "exec")
                      and e["decision"] == "allow"]
        assert everything == device, "the audit log is exactly what reached the camera"
        configure = [(e["node"], e.get("value")) for e in log if e["phase"] == "configure"]
        assert configure[:2] == [("BinningHorizontal", 1), ("BinningVertical", 1)]
        assert ("GevSCPSPacketSize", 9000) in configure and ("GevSCPD", 25000) in configure
        assert [v for n, v in configure if n.startswith("Action")] == [0x4D435452, 0x5254, 0x80000000]
        assert ("TriggerSource", "Action0") in configure and configure[-1] == ("TriggerMode", "On")
        assert not any(n in ("LineSelector", "LineMode", "V3_3Enable", "GevIEEE1588") for n, _v in configure)
    # Only the first camera latches for the scheduled start; both are latched for the level-1 offsets.
    assert [e["node"] for e in report["write_log"][_A] if e["phase"] == "start"] == ["TimestampLatch"]
    assert [e["node"] for e in report["write_log"][_B] if e["phase"] != "configure"] == [
        "GevIEEE1588DataSetLatch"] * 2
    markers = [(e["scope"], e["op"]) for e in full_log if e["op"] in ("BeginAcquisition", "EndAcquisition")]
    assert sorted(markers) == sorted((f"cam:{s}", op) for s in (_A, _B) for op in ("BeginAcquisition",
                                                                                   "EndAcquisition"))

    # Interface action keys: configure-time 0/1/1 and the start-time rewrites arrive remapped.
    iface = [(e["node"], e.get("value"), e["phase"]) for e in report["interface_write_log"]]
    assert iface[:3] == [("GevActionDeviceKey", 0x4D435452, "configure"), ("GevActionGroupKey", 0x5254, "configure"),
                         ("GevActionGroupMask", 0x80000000, "configure")]
    start = [(n, v) for n, v, phase in iface if phase == "start"]
    assert [n for n, _v in start] == ["GevActionTime", "GevActionGroupKey", "GevActionGroupMask",
                                      "GevActionDeviceKey", "ActionCommand"]
    assert dict(start[1:4]) == {"GevActionGroupKey": 0x5254, "GevActionGroupMask": 0x80000000,
                                "GevActionDeviceKey": 0x4D435452}
    device_iface = [(e["node"], e.get("value")) for e in ops if e.get("map") == "tl_interface"
                    and e["op"] in ("write", "exec")]
    assert device_iface == [(n, v) for n, v, _phase in iface]
    assert not any(v in (0, 1) for n, v in device_iface if n.startswith("GevAction") and n != "GevActionTime")

    # Gate, found state, PTP samples, first-frame latency, recording, restore.
    gate = report["safety"]["gate"]
    assert sorted(g["serial"] for g in gate) == [_A, _B] and all(g["ok"] for g in gate)
    assert report["safety"]["found_state"][_A]["GevSCPSPacketSize"] == 9000
    between = [s for s in report["ptp_samples"] if s["kind"] == "between_runs"]
    assert len(between) == 4 and {s["status"] for s in between} == {"Slave"}
    latency = report["first_frame_latency_ns"]
    assert set(latency) == {_A, _B} and all(0 < v < 30e9 for v in latency.values())
    assert any(name.endswith(".json") for name in report["recording"])
    assert sum(name.endswith(".mp4") for name in report["recording"]) == 2
    for serial in (_A, _B):
        restored = report["restore"][serial]
        assert restored["ok"] and restored["steps"][0] == {"action": "trigger_off", "node": "TriggerMode",
                                                          "value": "Off", "ok": True}
        nodes = [s["node"] for s in restored["steps"]]
        assert "GevSCPSPacketSize" not in nodes and "GevIEEE1588" not in nodes and "ActionDeviceKey" in nodes
        # Found action keys (0 on the fixture) are written back as found.
        assert [s["value"] for s in restored["steps"] if s["node"] == "ActionGroupMask"] == [0]
    assert report["denied"] == [] and sim.aborted() is None
    assert open(os.path.join(sim.root, "hw.lock")).read() == "", "the hardware lock was released"
    assert sorted(os.listdir(os.path.join(sim.root, "locks"))) == [f"{_A}.lock", f"{_B}.lock"]


def test_refusals_before_any_camera_is_touched(tmp_path):
    sim = _Sim(tmp_path)
    cases = [
        (dict(config=None), "config_file=None is refused"),
        (dict(env={"CI": "true"}), "CI=true"),
        (dict(env={"MCT_PRODUCTION": "1"}), "production mode"),
        (dict(env={"MCT_HW_ALLOWLIST": _A}), "does not equal the serials"),
        (dict(config=os.path.join(sim.configs, "other_lab.yaml")), "is a production config under"),
        (dict(run_id="../escape"), "not a valid run id"),
        (dict(extra=["--frames", "0"]), "--frames must be positive"),
        (dict(env={"MCT_NO_HW": "0"}), "needs MCT_NO_HW=1"),
    ]
    for index, (kwargs, text) in enumerate(cases):
        kwargs.setdefault("run_id", f"refused{index}")
        proc, report = sim.run(**kwargs)
        assert proc.returncode == EXIT_REFUSED, (text, proc.returncode, proc.stderr[-2000:])
        assert text in proc.stderr, (text, proc.stderr[-2000:])
        assert "ABORT" not in proc.stderr and (report is None or "sim_device_ops" not in report)
    # Output under the production config directory.
    proc, _report = sim.run(run_id="out", extra=["--root", sim.configs])
    assert proc.returncode == EXIT_REFUSED and "production config directory" in proc.stderr
    assert sorted(os.listdir(sim.configs)) == ["other_lab.yaml"]
    # A hardware run without MCT_NO_HW=0 is refused (and nothing here ever sets it to 0 with a real SDK).
    environ = dict(os.environ, MCT_HW_ALLOWLIST=f"{_A},{_B}", PYTHONPATH=_REPO_ROOT)
    environ.pop("CI", None)
    proc = subprocess.run([sys.executable, "-m", "rust_acquisition.harness.run_python_engine", "--oracle",
                           sim.oracle, "--run-id", "hw", "--root", sim.root, "--config", sim.config],
                          capture_output=True, text=True, env=environ, cwd=sim.tmp)
    assert proc.returncode == EXIT_REFUSED and "a hardware run needs MCT_NO_HW=0" in proc.stderr


def test_config_with_foreign_camera_or_ungranted_gpio_is_refused(tmp_path):
    sim = _Sim(tmp_path)
    foreign = config_scan._write_config(os.path.join(sim.root, "configs", "foreign.yaml"), [_A, "24009999"])
    proc, _report = sim.run(run_id="foreign", config=foreign)
    assert proc.returncode == EXIT_REFUSED and "['24009999'] are not in the allocation" in proc.stderr
    gpio = config_scan._write_config(os.path.join(sim.root, "configs", "gpio.yaml"), [_A],
                                     gpio={"line0": "Off", "line2": "3V3_Enable", "line3": "Off"})
    proc, _report = sim.run(run_id="gpio", config=gpio)
    assert proc.returncode == EXIT_REFUSED and "allow_gpio" in proc.stderr
    # An unpatched tree is not O.
    plain = os.path.join(sim.tmp, "not-O")
    os.makedirs(os.path.join(plain, "multi_camera"))
    proc, _report = sim.run(run_id="oracle", oracle=plain)
    assert proc.returncode == EXIT_REFUSED and "not an intact oracle tree" in proc.stderr
    # A production config that contains an allocated camera, with no rigs_offline_ack.
    config_scan._write_config(os.path.join(sim.configs, "prod.yaml"), [_B, "8"])
    proc, _report = sim.run(run_id="exclusive")
    assert proc.returncode == EXIT_REFUSED and "ExclusivityError" in proc.stderr and "prod.yaml" in proc.stderr


def test_gpio_script_runs_only_with_allow_gpio_and_line2_free(tmp_path):
    gpio = {"line0": "Off", "line2": "3V3_Enable", "line3": "Off"}
    sim = _Sim(tmp_path, serials=(_A,), gpio=gpio, chunk_data=("FrameID",),
               allocation={"allow_gpio": [_A], "line2_free": [_A]})
    proc, report = sim.run()
    assert proc.returncode == EXIT_OK, proc.stderr[-3000:]
    log = [(e["node"], e.get("value"), e["phase"]) for e in report["write_log"][_A]]
    assert ("LineSelector", "Line2", "configure") in log and ("LineMode", "Output", "configure") in log
    assert ("V3_3Enable", True, "start") in log and ("V3_3Enable", False, "run") in log
    assert ("ChunkSelector", "FrameID", "configure") in log and ("ChunkEnable", True, "configure") in log
    restored = report["restore"][_A]
    assert restored["ok"] and {"LineMode", "V3_3Enable", "LineSelector", "ChunkEnable", "ChunkSelector"} <= {
        s["node"] for s in restored["steps"]}


def test_pre_init_gate_failure_aborts_with_no_init(tmp_path):
    sim = _Sim(tmp_path)
    busy = netns_evidence.make_proc(os.path.join(sim.tmp, "proc-busy"), tcp=netns_evidence._tcp_row(8000))
    host = os.path.join(sim.tmp, "host.json")
    with open(host, "w", encoding="utf-8") as handle:
        json.dump({"proc_root": busy}, handle)
    proc, report = sim.run(extra=["--sim-host", host])
    assert proc.returncode == EXIT_ABORTED, proc.stderr[-3000:]
    assert report["status"] == "aborted" and "host-netns" in report["reason"] and ":8000" in report["reason"]
    # No camera was initialised or written.  (The remapped interface keys are host-side writes that
    # the recorder makes before it opens any camera.)
    assert not [e for e in report["sim_device_ops"] if e["scope"].startswith("cam:")
                and e["op"] in ("Init", "write", "write_int", "exec")]
    assert [e["value"] for e in report["sim_device_ops"] if e.get("map") == "tl_interface"] == [
        0x4D435452, 0x5254, 0x80000000]
    aborted = sim.aborted()
    assert aborted["reason"] == report["reason"] and aborted["released"] is True
    # DeviceAccessStatus other than ReadWrite: the camera may belong to another host.
    with open(host, "w", encoding="utf-8") as handle:
        json.dump({"access_status": {_A: "ReadWrite", _B: "ReadOnly"}}, handle)
    proc, report = sim.run(run_id="run2", extra=["--sim-host", host])
    assert proc.returncode == EXIT_ABORTED and "device-access-status" in report["reason"]
    assert f"cam:{_B}" not in [e["scope"] for e in report["sim_device_ops"] if e["op"] == "Init"]
    assert report["released"] is True
    assert not [e for e in report["sim_device_ops"] if e["scope"] == f"cam:{_B}" and e["op"] in ("write", "exec")]


def test_found_state_and_ptp_shim_abort_without_writes(tmp_path):
    # Found at packet size 1500: DeInit and abort; that camera gets no write at all.
    sim = _Sim(tmp_path / "a", serials=(_A,), camera_nodes={_A: {"GevSCPSPacketSize": 1500}})
    proc, report = sim.run()
    assert proc.returncode == EXIT_ABORTED, proc.stderr[-3000:]
    assert "GevSCPSPacketSize is 1500" in report["reason"]
    assert sim.aborted()["found_state"][_A]["GevSCPSPacketSize"] == 1500
    assert _device_writes(report, f"cam:{_A}") == []
    assert [e["op"] for e in report["sim_device_ops"] if e["scope"] == f"cam:{_A}" and e["op"] in ("Init", "DeInit")
            ][:2] == ["Init", "DeInit"]

    # ... unless allow_packet_size_change lists it: recorded, and the run proceeds.
    sim = _Sim(tmp_path / "b", serials=(_A,), camera_nodes={_A: {"GevSCPSPacketSize": 1500}},
               allocation={"allow_packet_size_change": [_A]})
    proc, report = sim.run()
    assert proc.returncode == EXIT_OK, proc.stderr[-3000:]
    assert report["safety"]["found_state"][_A]["packet_size_change_allowed"] is True

    # GevIEEE1588 found False outside an idle window: abort; IEEE1588 is never written.
    sim = _Sim(tmp_path / "c", serials=(_A,), camera_nodes={_A: {"GevIEEE1588": False}})
    proc, report = sim.run()
    assert proc.returncode == EXIT_ABORTED and "GevIEEE1588 is False" in report["reason"]
    assert _device_writes(report, f"cam:{_A}") == []


def test_ptp_master_between_runs_aborts_and_restores(tmp_path):
    sim = _Sim(tmp_path, serials=(_A,), camera_nodes={_A: {"GevIEEE1588Status": "Master"}})
    proc, report = sim.run()
    assert proc.returncode == EXIT_ABORTED, proc.stderr[-3000:]
    assert "PTP watchdog (before the run)" in report["reason"] and "is PTP Master" in report["reason"]
    ops = report["sim_device_ops"]
    assert not [e for e in ops if e["op"] == "BeginAcquisition"], "the run must not start"
    assert not [e for e in ops if e.get("node") == "ActionCommand"]
    assert report["restore"][_A]["ok"] and report["released"] is True
    assert sim.aborted()["restore"][_A]["ok"] is True


def test_busy_production_endpoint_refuses_and_poller_aborts_a_run(tmp_path):
    with prod_endpoints.FakeBackend(status="Recording") as backend:
        sim = _Sim(tmp_path / "a", allocation={"production_endpoints": [{"url": backend.url, "name": "lab-a"}]})
        proc, report = sim.run()
        assert proc.returncode == EXIT_REFUSED and "endpoint lab-a is busy" in proc.stderr
        assert set(backend.requests) <= {("GET", prod_endpoints.STATUS_PATH), ("GET", prod_endpoints.CONFIG_PATH)}
    # During a run: the endpoint loads a config while we record -> abort, stop, restore, release.
    with prod_endpoints.FakeBackend(status="Idle", config="") as backend:
        sim = _Sim(tmp_path / "b", serials=(_A,),
                   allocation={"production_endpoints": [{"url": backend.url, "name": "lab-a"}]},
                   rig_extra={"pacing": {"mode": "realtime", "rate_hz": 20.0}})
        flip = threading.Timer(4.0, lambda: setattr(backend, "config", "other_lab.yaml"))
        flip.start()
        try:
            proc, report = sim.run(frames=100000, extra=["--poll-interval", "0.2"], timeout=240)
        finally:
            flip.cancel()
        assert proc.returncode == EXIT_ABORTED, proc.stderr[-3000:]
        assert "changed current_config from '' to 'other_lab.yaml'" in report["reason"]
        assert report["restore"][_A]["ok"] and report["released"] is True
        assert [e["op"] for e in report["sim_device_ops"] if e["op"] in ("BeginAcquisition", "EndAcquisition")] == [
            "BeginAcquisition", "EndAcquisition"]
        assert sim.aborted()["reason"] == report["reason"]


def test_shims_on_a_stub_recorder(tmp_path):
    """The recorder shims in isolation: config_file=None, the PTP abort and the forbidden routines."""
    import pytest
    import types

    class Recorder:
        def __init__(self, ptp_states):
            self.cams = [types.SimpleNamespace(GevIEEE1588=on, DeviceSerialNumber=serial)
                         for serial, on in ptp_states.items()]
            self.calls = []

        async def configure_cameras(self, config_file=None, num_cams=None, trigger=True):
            self.calls.append(("configure", config_file, trigger))

        async def synchronize_cameras(self):
            self.calls.append(("synchronize",))

        async def reset_cameras(self):
            self.calls.append(("reset",))

        def restore_camera_defaults(self, serial):
            self.calls.append(("restore_defaults", serial))

        def force_camera_ip(self, *args):
            self.calls.append(("force_ip",))

    window = {"start": "2000-01-01T00:00:00+00:00", "end": "2999-01-01T00:00:00+00:00"}

    def shimmed(ptp_states, **allocation_extra):
        allocation = alloc.parse_allocation(alloc.example_allocation(window=_FAR, expires=_FAR["end"],
                                                                     **allocation_extra))
        state = safety.Safety(allocation, safety.StaticProbe({}), environ={})
        ptp = watchdog.PtpWatchdog(allocation.serials)
        state.ptp_watchdog = ptp
        cls = type("Shimmed", (Recorder,), {})
        apply_recorder_shims(cls, state, ptp, allocation)
        return cls(ptp_states), ptp, allocation

    recorder, ptp, allocation = shimmed({_A: True, _B: True})
    for kwargs in ({}, {"config_file": None}, {"config_file": ""}, {"num_cams": 2},
                   {"config_file": "x.yaml", "num_cams": 2}):
        with pytest.raises(safety.SafetyError, match="config_file=None / num_cams is refused"):
            asyncio.run(recorder.configure_cameras(**kwargs))
    good = config_scan._write_config(tmp_path / "ok.yaml", [_A])
    asyncio.run(recorder.configure_cameras(config_file=good))
    foreign = config_scan._write_config(tmp_path / "foreign.yaml", [_A, "999"])
    with pytest.raises(alloc.AllocationError):
        asyncio.run(recorder.configure_cameras(config_file=foreign))
    assert recorder.calls == [("configure", good, True)]
    with pytest.raises(safety.SafetyError, match="never called"):
        asyncio.run(recorder.reset_cameras())
    with pytest.raises(safety.SafetyError, match="never called"):
        recorder.restore_camera_defaults(_A)
    with pytest.raises(safety.SafetyError, match="never called"):
        recorder.force_camera_ip(_A, "10.0.0.1")
    # PTP: all enabled -> the original runs; one disabled outside an idle window -> abort, original not run.
    asyncio.run(recorder.synchronize_cameras())
    assert recorder.calls[-1] == ("synchronize",) and not ptp.converging(_A)
    recorder, ptp, _allocation = shimmed({_A: True, _B: False})
    with pytest.raises(watchdog.WatchdogAbort, match=rf"\['{_B}'\] read GevIEEE1588 == False"):
        asyncio.run(recorder.synchronize_cameras())
    assert recorder.calls == []
    # Inside an idle window with allow_ptp_enable: the original runs and the convergence gate is armed.
    recorder, ptp, _allocation = shimmed({_A: True, _B: False}, production_idle_window=window,
                                         allow_ptp_enable=True)
    asyncio.run(recorder.synchronize_cameras())
    assert recorder.calls == [("synchronize",)] and ptp.converging(_B) and not ptp.converging(_A)
    # A camera that read Master closes the window again.
    ptp.master_seen = True
    with pytest.raises(watchdog.WatchdogAbort):
        asyncio.run(recorder.synchronize_cameras())


def test_verify_action_keys():
    import pytest
    import types

    remap = {"device_key": 0x4D435452, "group_key": 0x5254, "group_mask": 0x80000000}
    good = types.SimpleNamespace(ActionDeviceKey=0x4D435452, ActionGroupKey=0x5254, ActionGroupMask=0x80000000)
    assert verify_action_keys({"1": good}, remap)["1"]["ActionGroupKey"] == 0x5254
    stale = types.SimpleNamespace(ActionDeviceKey=0, ActionGroupKey=1, ActionGroupMask=1)
    assert verify_action_keys({"1": stale}, remap)["1"] == {
        "ActionDeviceKey": 0x4D435452, "ActionGroupKey": 0x5254, "ActionGroupMask": 0x80000000}

    class Stuck:
        ActionDeviceKey = property(lambda self: 0, lambda self, value: None)
        ActionGroupKey = ActionGroupMask = 1

    with pytest.raises(safety.SafetyError, match="ActionDeviceKey reads 0x0, not the test value 0x4d435452"):
        verify_action_keys({"1": Stuck()}, remap)


if __name__ == "__main__":
    # Run as the canonical module so that its classes are the ones the other harness modules see.
    from rust_acquisition.harness import run_python_engine as _canonical

    sys.exit(_canonical.main())
elif __name__ != "rust_acquisition.harness.run_python_engine":  # collected by path (pytest)
    import importlib as _importlib

    globals().update(vars(_importlib.import_module("rust_acquisition.harness.run_python_engine")))
