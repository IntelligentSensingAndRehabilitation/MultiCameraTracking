"""WP70 multi-camera differential and bench: the driver (plan §8 L-D H3, H4, H4m, H5, H6; v1 scope §14.3).

The driver runs the Python reference and the Rust engine one after the other on
the **same allocated cameras and the same generated test YAML**, measures both
with :mod:`bench`, compares their outputs with the equivalence tools of
``rust_acquisition/tools/equiv`` (``live``, ``video``, ``parser-parity``) and
writes ``REPORT.{json,md,html}`` (:mod:`report`).  It never opens a camera
itself: every camera operation happens inside an arm, and each arm carries its
own gates (allocation, locks, pre-Init gate, found-state check, PTP watchdog,
restore).  The one exception is the optional ``--probe-cmd`` (``hwprobe probe``),
a read-only enumeration run before the campaign and again **after every arm**, to
show that ``DeviceAccessStatus`` of the non-allowlisted cameras is unchanged
(§9.5); a change stops the campaign at the arm that caused it.  The SDK's own
enumeration traffic is the one accepted in D32.  The probe is hardware-only:
``hwprobe`` does not read ``MCT_NO_HW``, so ``--probe-cmd`` is refused with
``--sim-rig`` and never runs in a dry run or in ``analyze``.

Sub-commands
------------
``plan``         print the schedule and the time estimate; nothing is written.
``run``          run the stages (``--stages h3,h4,h4m,h5,h6``).  ``--dry-run``
                 touches no camera and writes nothing: it validates the
                 allocation, window, environment, oracle tree and Rust binary,
                 asks the Rust engine about every step (``<arm command>
                 --dry-run``, which opens nothing), prints every arm's command
                 line and exits 0 only if a real run would start **and run
                 every step**; a step that would be refused is named and the
                 exit status is 1.  ``--resume`` reuses every arm whose
                 ``REPORT.json`` says ``ok`` and reruns the rest.
``analyze``      rebuild the report from the arms already on disk.  It starts no
                 process at all: H6's offline encode is not repeated; the
                 ``rust.mkv`` / ``python.mp4v.mp4`` the run saved under
                 ``raw_tap/offline_<serial>/`` are scored again in memory with
                 today's ``check_fidelity`` (nothing is written there), and the
                 demosaic verdict is read from the saved ``result.json``.
``py-arm``       one guarded run of the Python reference (internal).
``synth-rust``   the simulation stand-in for the Rust engine (internal).

Stages (v1: plan §14.3)
-----------------------
``h3``   sequential ABAB, 1000 frames per run, 2 then 4 cameras, ``n >= 15`` /
         ``n >= 8`` runs per arm (``>= 3x10^4`` camera-frames per arm and step).
         Non-inferiority criteria of :func:`bench.h3_criteria`, plus (d) no
         ``json_parser`` finding category that appears only in Rust runs, plus
         the E2 live rule table on every Python/Rust pair.  A step whose first
         pair lacks ``first_frame_latency_ns`` in an arm stops there and fails
         (criterion (b) could no longer pass).
``h4``   camera count ramped in steps of 2 to the maximum allocated; the absolute
         gates for Rust and the criteria relative to Python (:func:`bench.h4_gates`).
         Steps above 4 cameras need a production-idle window or a declared
         topology (§9.2, §9.6) and are otherwise refused, not skipped silently.
         The ramp stops at the first failed step.
``h4m``  mixed rig: 2-4 real cameras plus SynthSpin lanes, 12 lanes (Rust only).
``h5``   stop mid-trial, and continuous with segment length 150 over >= 3
         segments: naming, per-segment key sets, records and videos.
``h6``   raw tap (first and last 30 frames) through both video paths offline:
         demosaic bit-exact, fidelity thresholds and ``>= mp4v``, ffprobe contract.

Deferred in v1 and reported as such: H3b (split-set crossover), H4c (CPU
contention), H4g (CUDA load), the D30 ``StreamBufferCountManual`` step.

The arms
--------
*Python arm* (``<root>/<run>-<step>-py/``): :class:`Wp70PythonArm`, i.e.
``run_python_engine.EngineRun`` with a timestamped trial name (the recorder's
segment naming and the live rule table need ``_YYYYMMDD_HHMMSS``), the returned
records saved as ``records.json`` and an optional stop after N synchronised
rows.  No source of the reference is changed: the hooks are the recorder's own
``status_callback`` and an instance-level wrapper of ``start_acquisition``.

*Rust arm* (``<root>/<run>-<step>-rs/``): started from ``--rust-cmd``, a
command template with the placeholders ``{rs_engine}``, ``{config}``,
``{run_id}``, ``{root}``, ``{run_dir}``, ``{allocation}``, ``{frames}``,
``{write_log}``, ``{trial}``, ``{iface}``, ``{configs_dir}``, ``{codec}``.  The
default is :data:`DEFAULT_RUST_CMD` (the H1 contract of ``settings_diff`` plus
``--codec`` and ``--trial``); the driver appends, per stage,
``--stop-after-frames N`` (H5), ``--synth-lanes K`` (H4m), ``--raw-tap N`` (H6)
and ``--encoder-topology production`` (H4, H4m).  ``rs_engine record`` writes
MKV by default, which needs a binary built with
``--features link-spinnaker,ffmpeg-nvenc``; a binary without ``ffmpeg-nvenc``
passes the ``--dry-run`` preflight and then refuses the arm (exit 2, step
``REFUSED``).  An unknown placeholder in ``--rust-cmd`` or ``--rust-tap-cmd`` is
a refusal (exit 2) before anything runs.

What the driver relies on, besides the outputs below:

* **Exit status** (``crates/acquisition-hw/src/cli.rs``): 0 ok; 2 *refused before
  the SDK was opened* (usage, an option the binary does not implement, the gate,
  a held lock); 3 aborted after it was opened, with ``ABORTED.json``.  Exit 2
  without ``ABORTED.json`` marks the step ``REFUSED`` and the campaign goes on
  with the next stage (an H4 refusal ends the ramp); every other failure stops
  the campaign at once.
* **``--dry-run``** appended to the arm's command line: evaluate usage and gate,
  open nothing, exit 0 or 2.  The driver asks once per step, before the step's
  Python arm uses any camera time, and in its own ``--dry-run``
  (``--no-rust-preflight`` turns that off).  In a driver dry run the generated
  test config does not exist yet, so the base config is passed instead.
* **SIGINT and SIGTERM**: abort with restore, release and ``ABORTED.json``; no
  trial starts or continues.  This is how the driver stops an arm (below).
* **``MCT_NO_HW=1``**: the binary must refuse every command that would open the
  SDK (exit 2).  With ``--sim-rig --rust-arm cmd`` the driver starts the real
  binary with no simulation argument at all; that environment variable, which
  ``--sim-rig`` requires and the driver passes on, is the only thing that keeps
  it off the cameras.  A binary that does not honour it must not be used with
  ``--sim-rig``.

The arm must exit 0 and leave in ``{run_dir}``:

* ``REPORT.json`` with ``status: "ok"``, ``released: true`` and, where the stage
  needs them, ``first_frame_latency_ns`` (``{serial: ns}``, host monotonic from
  ``ActionCommand`` execute to the first ``GetNextImage`` return),
  ``tl_stream_delta`` (``{serial: {node: delta}}`` for ``StreamMissedPacketCount``,
  ``StreamLostFrameCount``, ``TransferQueueOverflowCount``,
  ``StreamDroppedFrameCount``), ``discovery_calls_during_recording``,
  ``recorder_overflow_drops``, ``packet_resend_delta``, ``nvenc_sessions``
  (``{opened, closed}``), ``lane_count``, ``metrics`` (the QA §6.3 quantities of
  :data:`bench.S12` and :data:`bench.S12_WARN`; the latter only warn),
  ``stream_buffer``, ``lanes``, ``task_affinity``;
* the recording under ``rust/``: ``<trial>_<YYYYMMDD_HHMMSS>.json`` sidecars and
  ``<stem>.<serial>.mkv``;
* ``records.json`` (the engine's records, Appendix A.5);
* optionally ``run_log.jsonl`` (loss counters, ``tools/equiv`` README);
* with ``--raw-tap N``: ``raw_tap/<serial>.raw.npy`` (``(2N, H, W) uint8``, the
  first and last N raw frames) and ``raw_tap/tap.json`` (``{"pixel_format",
  "fps"}``).

H6's offline Rust path is ``--rust-tap-cmd`` (default :data:`DEFAULT_TAP_CMD`):
raw frames in, the pre-encode BGR dump and an ``.mkv`` out.

A missing value is never a pass: a gate whose evidence the engine did not
report is ``missing`` and fails.  That holds for the engine report
(``nvenc_sessions``: report ``{"opened": 0, "closed": 0}`` if none was opened)
and for the sidecars: a final sidecar without ``camera_error_summary`` fails the
H3 counter criteria and sample size, H4 ``frame_id_gaps_zero`` and H4m
``real_camera_gaps_zero``; in H4 the E2 live rule table on the pair is a gate.
(``timespread_alerts`` and ``sync_timeout_events`` are absent from the
reference's sidecar when nothing happened, fra:2196-2200, and count as zero.)

Stopping an arm
---------------
An arm holds cameras, so the driver never kills one outright.  When an arm
exceeds ``--arm-timeout``, or the driver receives SIGINT (Ctrl-C) or SIGTERM,
the arm gets SIGINT and ``--arm-grace`` seconds (default 120) to stop the trial,
restore the found node values, release the cameras and write ``ABORTED.json``;
then SIGTERM and the same grace.  Only an arm that ignores both is killed, and
the report then says in so many words that no restore and no release ran.  The
campaign stops, ``REPORT.*`` is written, and the exit status is 3.  The report's
``aborted.aborted_json`` is the arm's ``ABORTED.json`` if it exists, else
``null`` with a note that restore and release are not confirmed.  Arms run in
their own session: a Ctrl-C on the terminal reaches them only this way.  A
SIGKILL of the driver cannot be handled; the running arm then finishes its
trial, restores and releases on its own.

Hardware-only rules
-------------------
Without ``--sim-rig`` the allocation is ``/data/rust_acq_tests/ALLOCATION.yaml``
and no other file (plan §9.2), and the simulation options ``--configs-dir`` and
``--sim-host`` are refused, so the exclusivity check always reads ``/configs``.

Simulation
----------
``--sim-rig rig.json`` runs everything on the oracle's ``fake_pyspin``
(``MCT_NO_HW=1``).  ``--rust-arm synth`` replaces the Rust engine by the stand-in
``synth-rust``: the Python reference run a second time on the fake, its videos
transcoded to ``.mkv``, and the contract fields filled with constants.  That
proves the harness, not the engine, and the report says ``SIMULATED`` on every
page.  ``--rust-arm synth`` is refused on hardware.

Exit status: 0 pass, 1 a criterion failed, a stage is incomplete, a step was
refused or the campaign was stopped between runs, 2 refused or usage, 3 an arm
aborted or was stopped mid-run (the campaign stops at once).

Tests: ``rust_acquisition/harness/tests/test_wp70_*.py``.
"""
from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import rust_acquisition.oracle.guards  # noqa: E402,F401  (first: no DataJoint, no unguarded PySpin)

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shlex  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Mapping, Optional, Sequence  # noqa: E402

from rust_acquisition.harness import (alloc, bench, config_scan, report as report_mod,  # noqa: E402
                                      run_python_engine, safety, split_set, watchdog)

SCHEMA = "mct-wp70-report"
STAGES = ("h3", "h4", "h4m", "h5", "h6")
#: Every option here must be one ``rs_engine`` accepts (``crates/acquisition-hw/src/cli.rs``;
#: ``tests/test_wp70_safety.py`` checks both templates and the per-stage options against it).
#: ``--iface``, ``--configs-dir`` and ``--codec`` are passed explicitly so that both arms use the
#: driver's values and not the binary's defaults (``$NETWORK_INTERFACE``, ``/configs``, ``h265``).
DEFAULT_RUST_CMD = ("{rs_engine} record --config {config} --run-id {run_id} --root {root} "
                    "--allocation {allocation} --frames {frames} --iface {iface} --configs-dir {configs_dir} "
                    "--write-log {write_log} --codec {codec} --trial {trial}")
DEFAULT_TAP_CMD = ("{rs_engine} encode-tap --raw {raw} --pixel-format {pixel_format} --fps {fps} "
                   "--codec {codec} --bgr-dump {bgr} --out {mkv}")
RUST_WRITE_LOG_NAME = "rust_write_log.jsonl"
RECORDS_NAME = "records.json"
STOP_NAME = "STOP"
EXIT_OK, EXIT_FAILED, EXIT_REFUSED, EXIT_ABORTED = 0, 1, 2, 3
PASS, FAIL, INCOMPLETE, NOT_RUN, ABORTED, PLANNED = "PASS", "FAIL", "INCOMPLETE", "NOT_RUN", "ABORTED", "PLANNED"
REFUSED = "REFUSED"
#: Plan §9.2: on hardware the allowlist is this file, provided by the owner, and no other.
HARDWARE_ALLOCATION = os.path.join(alloc.DEFAULT_ROOT, alloc.ALLOCATION_NAME)
OFFLINE_RESULT_NAME = "result.json"
DEFERRED = (
    {"id": "H3b", "what": "simultaneous split-set crossover with the arming barrier", "why": "plan §14.3 / X16"},
    {"id": "H4c", "what": "top ramp step under synthetic CPU contention", "why": "plan §14.3 / X16"},
    {"id": "H4g", "what": "top ramp step with a CUDA load on one GPU", "why": "plan §14.3 / X16"},
    {"id": "D30", "what": "StreamBufferCountManual opt-in at the top step", "why": "plan §14.3 / X10"},
)
SIDECAR_NAME = re.compile(r"^(?P<trial>.+)_(?P<stamp>\d{8}_\d{6})$")
TAP_FRAMES = 30
H5_SEGMENT_LEN, H5_CONTINUOUS_STOP, H5_STOP_AT = 150, 500, 300


class ArmFailed(Exception):
    """An arm did not complete: the campaign stops."""

    def __init__(self, label: str, returncode: int, reason: str, run_dir: Optional[str] = None):
        super().__init__(f"{label}: exit {returncode}: {reason}")
        self.label, self.returncode, self.reason, self.run_dir = label, returncode, reason, run_dir


class ArmRefused(Exception):
    """The Rust engine refused a step before it opened the SDK (exit 2): the step is ``REFUSED``, no
    camera was touched, and the campaign goes on with the next stage."""


class ArmInterrupted(Exception):
    """A stop request (SIGINT/SIGTERM) reached an arm: it aborts with restore, release and ABORTED.json."""


class Stopped(Exception):
    """The campaign was stopped between runs (STOP file, window, disk)."""


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class TemplateError(Exception):
    """A ``--rust-cmd`` / ``--rust-tap-cmd`` template names a placeholder the driver does not have."""


def format_template(option: str, template: str, values: Mapping[str, str]) -> list:
    """The argv of a command template; an unknown or malformed placeholder is a :class:`TemplateError`."""
    try:
        return [part.format(**values) for part in shlex.split(template)]
    except (KeyError, IndexError, ValueError) as exc:
        raise TemplateError(f"{option} {template!r}: bad placeholder {exc} (known: "
                            f"{', '.join('{' + k + '}' for k in sorted(values))})") from exc


def _load_json(path: str) -> Optional[Any]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _tail(path: str, limit: int = 400) -> str:
    """The end of a log file, on one line (for a refusal's reason)."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return " | ".join(handle.read().strip().splitlines()[-4:])[-limit:] or f"no output (log {path})"
    except OSError:
        return f"no log {path}"


def _jsonable(value: Any) -> Any:
    """JSON form of a record value that ``json`` does not know (numpy scalars and arrays)."""
    if hasattr(value, "tolist"):
        return value.tolist()
    return repr(value)


# --------------------------------------------------------------------------------------
# The Python arm
# --------------------------------------------------------------------------------------


class Wp70PythonArm(run_python_engine.EngineRun):
    """The guarded Python reference run with a timestamped trial name, saved records and a row-count stop."""

    def __init__(self, request, environ=None, trial: str = "trial", stop_after_frames: Optional[int] = None):
        super().__init__(request, environ)
        self.trial, self.stop_after_frames = trial, stop_after_frames
        self.records: Optional[list] = None
        self.rows_seen = 0
        self.stop_requested_at: Optional[int] = None
        self.interrupted: Optional[str] = None
        self._interrupt_stop_sent = False

    def interrupt(self, reason: str) -> None:
        """A stop request (SIGINT/SIGTERM from the driver or the operator).

        No trial starts or continues; the run then takes ``EngineRun``'s abort path: restore the found
        node values, release the cameras, write ``ABORTED.json`` and ``REPORT.json`` (plan §9.5).  Safe
        to call from a signal handler: the watchdog latch is set from a helper thread, so the handler
        never waits for a lock the interrupted code holds."""
        if self.interrupted is None:
            self.interrupted = reason
        dog = self.dog
        if dog is not None:
            threading.Thread(target=dog.abort, args=(self.interrupted,), daemon=True).start()

    def install_signal_handlers(self) -> None:
        def handler(signum, _frame):
            self.interrupt(f"stop requested by {signal.Signals(signum).name}")

        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, handler)

    def execute(self):
        if self.interrupted:  # before the guard, the SDK and any camera
            self.report["released"] = True
            raise ArmInterrupted(f"{self.interrupted} before any camera was opened")
        super().execute()

    def _ptp_sample(self, cameras, label):
        if label.startswith("before"):
            self._install_hooks()
        if self.interrupted:  # a request that arrived before the watchdog existed
            self.dog.abort(self.interrupted)
        super()._ptp_sample(cameras, label)

    def _install_hooks(self) -> None:
        recorder, arm = self.recorder, self
        original = recorder.start_acquisition
        base = os.path.join(self.run_dir, "python", f"{self.trial}_{time.strftime('%Y%m%d_%H%M%S')}")

        def start_acquisition(*args, **kwargs):
            if arm.interrupted:
                raise ArmInterrupted(f"{arm.interrupted}: the trial was not started")
            kwargs["recording_path"] = base
            arm.records = original(*args, **kwargs)
            return arm.records

        recorder.start_acquisition = start_acquisition
        previous = recorder.status_callback

        def status_callback(status, progress=None):
            if previous is not None:
                previous(status) if progress is None else previous(status, progress=progress)
            if progress is None:
                return
            arm.rows_seen += 1  # update_progress: once per synchronised row (fra:2061)
            if arm.interrupted and not arm._interrupt_stop_sent:
                # The watchdog's stop may have been issued before the acquisition loop was running.
                arm._interrupt_stop_sent = True
                recorder.stop_acquisition()
            elif (arm.stop_after_frames and arm.rows_seen >= arm.stop_after_frames
                    and arm.stop_requested_at is None):
                arm.stop_requested_at = arm.rows_seen
                recorder.stop_acquisition()

        recorder.status_callback = status_callback

    def _collect(self):
        super()._collect()
        self.report.update(trial=self.trial, stop_after_frames=self.stop_after_frames,
                           stop_requested_at=self.stop_requested_at)
        if self.records is not None:
            with open(os.path.join(self.run_dir, RECORDS_NAME), "w", encoding="utf-8") as handle:
                json.dump(self.records, handle, default=_jsonable)
            self.report["records_file"] = RECORDS_NAME


def _arm_parser() -> argparse.ArgumentParser:
    parser = run_python_engine.build_parser()
    parser.add_argument("--trial", default="trial", help="trial name (the file stem before the timestamp)")
    parser.add_argument("--stop-after-frames", type=int, default=None, help="stop after N synchronised rows")
    return parser


def _arm_from_args(args: argparse.Namespace) -> Wp70PythonArm:
    request = run_python_engine.RunRequest(
        oracle_dir=os.path.abspath(args.oracle), config_file=args.config, run_id=args.run_id, root=args.root,
        allocation_path=args.allocation, frames=args.frames, iface=args.iface,
        first_frame_latency=not args.no_first_frame_latency, sim_rig=args.sim_rig, sim_host=args.sim_host,
        configs_dir=args.configs_dir, poll_interval_s=args.poll_interval,
        allow_ptp_master=run_python_engine.parse_serial_list(args.allow_ptp_master))
    return Wp70PythonArm(request, trial=args.trial, stop_after_frames=args.stop_after_frames)


def py_arm_main(argv: Sequence[str]) -> int:
    try:
        arm = _arm_from_args(_arm_parser().parse_args(list(argv)))
        arm.install_signal_handlers()
        return arm.run()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return run_python_engine.EXIT_ERROR


# --------------------------------------------------------------------------------------
# The simulation stand-in for the Rust engine
# --------------------------------------------------------------------------------------

SYNTH_ENGINE = "synth-standin: Python oracle on fake_pyspin, videos transcoded by ffmpeg"
SYNTH_CONSTANT_FIELDS = ("tl_stream_delta", "discovery_calls_during_recording", "recorder_overflow_drops",
                         "packet_resend_delta", "nvenc_sessions", "lane_count", "metrics", "stream_buffer")


def _ffmpeg(argv: Sequence[str]) -> None:
    done = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *argv],
                          capture_output=True, text=True, timeout=600)
    if done.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({done.returncode}): {done.stderr.strip()[-400:]}")


def _encoder_args(codec: str) -> list:
    if codec == "h265":
        return ["-c:v", "libx265", "-preset", "ultrafast", "-x265-params", "bframes=0:log-level=error",
                "-pix_fmt", "yuv420p"]
    if codec == "h264":
        return ["-c:v", "libx264", "-preset", "ultrafast", "-bf", "0", "-pix_fmt", "yuv420p"]
    return ["-c:v", "mpeg4", "-bf", "0", "-q:v", "3", "-pix_fmt", "yuv420p"]


def _synth_tap(directory: str, serials: Sequence[str], frames: int) -> None:
    """Smooth synthetic Bayer frames standing in for the engine's raw tap (simulation only)."""
    import cv2
    import numpy as np

    os.makedirs(directory, exist_ok=True)
    height, width = 192, 256
    for index, serial in enumerate(serials):
        rng = np.random.default_rng(700 + index)
        base = cv2.GaussianBlur(rng.integers(0, 255, (height, width), dtype=np.uint8), (0, 0), 6)
        stack = [np.roll(base, shift, axis=1) for shift in range(2 * frames)]
        np.save(os.path.join(directory, f"{serial}.raw.npy"), np.stack(stack).astype(np.uint8))
    with open(os.path.join(directory, "tap.json"), "w", encoding="utf-8") as handle:
        json.dump({"pixel_format": "BayerRG8", "fps": 30.0, "frames_each_end": frames, "simulated": True}, handle)


def synth_rust_main(argv: Sequence[str]) -> int:
    """``synth-rust record ...`` / ``synth-rust encode-tap ...``: honours the Rust arm contract in simulation."""
    if os.environ.get("MCT_NO_HW", "1").strip() != "1":
        print("[synth-rust] refused: the stand-in is a simulation and needs MCT_NO_HW=1", file=sys.stderr)
        return EXIT_REFUSED
    if argv and argv[0] == "encode-tap":
        tap = argparse.ArgumentParser(prog="synth-rust encode-tap")
        for name in ("--raw", "--pixel-format", "--fps", "--codec", "--bgr-dump", "--out"):
            tap.add_argument(name, required=True)
        args = tap.parse_args(list(argv[1:]))
        import numpy as np

        from rust_acquisition.tools.equiv import video_equiv

        raw = np.load(args.raw)
        bgr = np.stack([video_equiv.reference_bgr(frame, args.pixel_format) for frame in raw])
        np.save(args.bgr_dump, bgr)
        height, width = bgr.shape[1:3]
        rawfile = args.out + ".bgr24"
        bgr.tofile(rawfile)
        try:
            _ffmpeg(["-f", "rawvideo", "-pix_fmt", "bgr24" if bgr.ndim == 4 else "gray", "-video_size",
                     f"{width}x{height}", "-framerate", args.fps, "-i", rawfile, "-an", *_encoder_args(args.codec),
                     *(["-crf", "14"] if args.codec != "mp4v" else []), args.out])
        finally:
            os.unlink(rawfile)
        return EXIT_OK
    if not argv or argv[0] != "record":
        print("[synth-rust] usage: synth-rust record|encode-tap ...", file=sys.stderr)
        return EXIT_REFUSED
    parser = _arm_parser()
    parser.add_argument("--write-log", default=None)
    parser.add_argument("--synth-lanes", type=int, default=0)
    parser.add_argument("--raw-tap", type=int, default=0)
    parser.add_argument("--encoder-topology", default=None)
    parser.add_argument("--codec", default="h265")
    parser.add_argument("--fault", default=None,
                        help="test only: tl-missed | abort | no-summary | no-nvenc | no-latency | refuse")
    args = parser.parse_args(list(argv[1:]))
    if not args.sim_rig:
        print("[synth-rust] refused: the stand-in runs only with --sim-rig", file=sys.stderr)
        return EXIT_REFUSED
    if args.fault == "refuse":
        print("[synth-rust] refused: injected refusal (test)", file=sys.stderr)
        return EXIT_REFUSED
    arm = _arm_from_args(args)
    arm.install_signal_handlers()
    if args.fault == "abort":
        arm.run_dir = run_python_engine.check_request(arm.request, arm.environ)
        os.makedirs(arm.run_dir, exist_ok=True)
        watchdog.write_aborted_json(arm.run_dir, "injected abort (test)", {"run_id": args.run_id, "released": True})
        with open(os.path.join(arm.run_dir, run_python_engine.REPORT_NAME), "w", encoding="utf-8") as handle:
            json.dump({"status": "aborted", "reason": "injected abort (test)", "released": True}, handle)
        return EXIT_ABORTED
    status = arm.run()
    if status != EXIT_OK:
        return status
    run_dir = arm.run_dir
    python_dir, rust_dir = os.path.join(run_dir, "python"), os.path.join(run_dir, "rust")
    os.rename(python_dir, rust_dir)
    for name in sorted(os.listdir(rust_dir)):
        if name.endswith(".mp4"):
            source = os.path.join(rust_dir, name)
            _ffmpeg(["-i", source, "-an", *_encoder_args(args.codec), "-metadata", "MCT_CODEC=" + args.codec,
                     "-metadata", "MCT_ENCODER=ffmpeg-standin", "-metadata", "MCT_FPS_RATIONAL=simulated",
                     source[:-4] + ".mkv"])
            os.unlink(source)
    log = os.path.join(run_dir, run_python_engine.WRITE_LOG_NAME)
    if args.write_log and os.path.isfile(log):
        shutil.copyfile(log, args.write_log)
    path = os.path.join(run_dir, run_python_engine.REPORT_NAME)
    document = _load_json(path) or {}
    serials = sorted(config_scan.serials_in_config(config_scan.load_config(args.config)))
    zero = {node: 0 for node in bench.TL_ZERO + (bench.TL_RELATIVE,)}
    document.update({
        "engine": SYNTH_ENGINE, "simulated": True, "simulated_constant_fields": list(SYNTH_CONSTANT_FIELDS),
        "recording": sorted(os.listdir(rust_dir)), "tl_stream_delta": {serial: dict(zero) for serial in serials},
        "discovery_calls_during_recording": 0, "recorder_overflow_drops": 0, "packet_resend_delta": 0,
        "nvenc_sessions": {"opened": 0, "closed": 0},
        "lane_count": len(serials) + args.synth_lanes, "synth_lanes": args.synth_lanes,
        "encoder_topology": args.encoder_topology, "stream_buffer": {"mode": "simulated"},
        "metrics": {"recorder_overflow_drops": 0, "synth_drops": 0, "grab_service_ms": {"p99": 0.1, "max": 0.5},
                    "grab_gap_periods": {"p999": 1.0}, "lane_lag_s": {"p99": 0.01, "max": 0.05},
                    "aligner_row_latency_ms": {"p99": 5.0}}})
    if args.fault == "tl-missed":
        document["tl_stream_delta"][serials[0]]["StreamMissedPacketCount"] = 3
    if args.fault == "no-nvenc":
        del document["nvenc_sessions"]
    if args.fault == "no-latency":
        document.pop("first_frame_latency_ns", None)
    if args.fault == "no-summary":  # an engine whose final sidecar has no camera_error_summary
        final = bench.sidecars_of(rust_dir)[-1]
        sidecar = _load_json(final)
        del sidecar["camera_error_summary"]
        with open(final, "w", encoding="utf-8") as handle:
            json.dump(sidecar, handle)
    if args.raw_tap:
        _synth_tap(os.path.join(run_dir, "raw_tap"), serials, args.raw_tap)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=2, default=repr)
    return EXIT_OK


# --------------------------------------------------------------------------------------
# Comparisons (tools/equiv; nothing is re-implemented here)
# --------------------------------------------------------------------------------------


def _equiv():
    from rust_acquisition.tools.equiv import common, live, parser_parity, video_equiv

    return common, live, parser_parity, video_equiv


def _report_json(report, limit: int = 12) -> dict:
    return {"title": report.title, "ok": report.ok, "rules_run": list(report.checked),
            "failed_rules": report.failed_rules(),
            "failures": [str(f) for f in report.failures[:limit]], "failure_count": len(report.failures),
            "notes": [str(f) for f in report.findings if f.level == "note"][:limit]}


def _guarded(title: str, fn) -> dict:
    """Run one equivalence check; an unreadable input is a failed check with the tool's message."""
    common = _equiv()[0]
    try:
        return _report_json(fn())
    except (common.EquivError, OSError, ValueError, KeyError, RuntimeError) as exc:
        return {"title": title, "ok": False, "rules_run": [], "failed_rules": ["unreadable"],
                "failures": [f"{type(exc).__name__}: {exc}"], "failure_count": 1, "notes": []}


def live_pair(python_dir: str, rust_dir: str, mode: str, fps: float, skip_rules: Sequence[str],
              records: Optional[tuple] = None, stopped: bool = False) -> dict:
    """The E2 live rule table on one Python/Rust pair (``tools/equiv live A B``).

    ``stopped``: the trial was ended by a stop request.  The stop row is interleaving-dependent (Appendix
    A.4), so the two stacks' final files hold different numbers of rows and the ``shapes`` rule, whose
    signature of a per-row list depends on which kinds of rows occurred, can differ there for that reason
    alone.  ``shapes`` findings **in the final file only** are then listed as ``tolerated``, not failures.
    """
    common, live = _equiv()[:2]
    opts = live.LiveOptions(mode=mode, fps=fps, skip_rules=set(skip_rules))
    records_a, records_b = (Path(r) if r and os.path.isfile(r) else None for r in (records or (None, None)))
    title = f"live {python_dir} vs {rust_dir}"
    try:
        result = live.run_live(Path(python_dir), Path(rust_dir), opts, records_a, records_b)
    except (common.EquivError, OSError, ValueError, KeyError, RuntimeError) as exc:
        return {"title": title, "ok": False, "rules_run": [], "failed_rules": ["unreadable"], "tolerated": [],
                "failures": [f"{type(exc).__name__}: {exc}"], "failure_count": 1, "notes": [],
                "skipped_rules": sorted(skip_rules)}
    out = _report_json(result)
    last = f"file {len(bench.sidecars_of(python_dir)) - 1} "
    tolerated = [f for f in result.failures if stopped and f.rule == "shapes" and f.path.startswith(last)]
    kept = [f for f in result.failures if f not in tolerated]
    out.update(ok=not kept, failures=[str(f) for f in kept[:12]], failure_count=len(kept),
               failed_rules=sorted({f.rule for f in kept}), tolerated=[str(f) for f in tolerated[:12]],
               skipped_rules=sorted(skip_rules))
    return out


def video_check(recording_dir: str, ext: str, codec: str, fps: Optional[float], run_log: Optional[str] = None,
                require_tags: bool = True) -> dict:
    """§6.5 ffprobe contract and frame-count model on one trial (``tools/equiv video check``)."""
    video_equiv = _equiv()[3]
    sidecars = [Path(p) for p in bench.sidecars_of(recording_dir)]
    opts = video_equiv.CheckOptions(ext=ext, codec=codec, fps={"*": fps} if fps else {}, require_tags=require_tags,
                                    run_log=Path(run_log) if run_log and os.path.isfile(run_log) else None)
    return _guarded(f"video check {recording_dir}", lambda: video_equiv.check_trial(sidecars, opts))


def parser_categories(session_python: str, session_rust: str) -> dict:
    """H3 (d): no ``json_parser`` finding category appears in Rust runs and in no Python run."""
    parser_parity = _equiv()[2]
    return _guarded("json_parser categories",
                    lambda: parser_parity.compare(Path(session_python), Path(session_rust), categories_only=True))


def link_session(target: str, recording_dirs: Sequence[str]) -> str:
    """A session directory holding (links to) the sidecars of several runs, for ``json_parser``."""
    shutil.rmtree(target, ignore_errors=True)
    os.makedirs(target)
    for index, directory in enumerate(recording_dirs):
        for path in bench.sidecars_of(directory):
            os.symlink(path, os.path.join(target, f"r{index:02d}_{os.path.basename(path)}"))
    return target


def naming_check(recording_dir: str, trial: str, ext: str) -> dict:
    """E0 file naming of one trial: ``<trial>_<YYYYMMDD_HHMMSS>.json`` and ``<stem>.<serial>.<ext>``."""
    failures, stamps = [], []
    for path in bench.sidecars_of(recording_dir):
        stem = os.path.basename(path)[:-len(".json")]
        match = SIDECAR_NAME.match(stem)
        if not match or match.group("trial") != trial:
            failures.append(f"sidecar {stem!r} is not {trial}_<YYYYMMDD_HHMMSS>")
            continue
        stamps.append(_dt.datetime.strptime(match.group("stamp"), "%Y%m%d_%H%M%S"))
        document = _load_json(path) or {}
        rows = len(document.get("timestamps") or [])
        for serial in map(str, document.get("serials") or []):
            video = os.path.join(recording_dir, f"{stem}.{serial}.{ext}")
            if rows and not os.path.isfile(video):
                failures.append(f"missing video {os.path.basename(video)}")
    expected = {f for f in os.listdir(recording_dir) if f.endswith((".json", "." + ext))}
    stray = sorted(set(os.listdir(recording_dir)) - expected)
    if stray:
        failures.append(f"unexpected files {stray[:5]}")
    return {"ok": not failures, "failures": failures, "segments": len(stamps),
            "segment_steps_s": [int((b - a).total_seconds()) for a, b in zip(stamps, stamps[1:])]}


def records_check(python_records: str, rust_records: str) -> dict:
    """Records (Appendix A.5): the same number, the same keys in the same order, the same value types."""
    a, b = _load_json(python_records), _load_json(rust_records)
    if not isinstance(a, list) or not isinstance(b, list):
        return {"ok": False, "failures": [f"records missing or not a list: python {type(a).__name__}, "
                                          f"rust {type(b).__name__}"]}
    failures = []
    if len(a) != len(b):
        failures.append(f"python wrote {len(a)} record(s), rust {len(b)}")
    for index, (ra, rb) in enumerate(zip(a, b)):
        if not isinstance(ra, Mapping) or not isinstance(rb, Mapping):
            failures.append(f"record {index} is not an object")
        elif list(ra) != list(rb):
            failures.append(f"record {index}: keys {list(ra)} vs {list(rb)}")
        else:
            wrong = [k for k in ra if type(ra[k]) is not type(rb[k])
                     and not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (ra[k], rb[k]))]
            if wrong:
                failures.append(f"record {index}: value types differ for {wrong}")
    return {"ok": not failures, "failures": failures, "count": {"python": len(a), "rust": len(b)}}


# --------------------------------------------------------------------------------------
# The campaign
# --------------------------------------------------------------------------------------


def worst(verdicts: Sequence[str]) -> str:
    for verdict in (ABORTED, FAIL, INCOMPLETE):
        if verdict in verdicts:
            return verdict
    for verdict in (REFUSED, NOT_RUN):
        if verdict in verdicts:
            return INCOMPLETE if PASS in verdicts or PLANNED in verdicts else verdict
    if PLANNED in verdicts:
        return PLANNED
    return PASS if verdicts else NOT_RUN


def gain_auto(document: Mapping, write_log: Optional[str] = None) -> dict:
    """The H3 confounder GainAuto of one arm, from what the arm itself recorded (no camera is read here).

    ``found``: the value the arm found and restored (``REPORT.json`` ``restore[serial].steps``).
    ``written``: the value the run wrote (``write_log[serial]`` of the Python arm; the Rust arm's write-log
    file).  An engine may also report ``confounders.gain_auto`` directly.  ``{}``: not reported."""
    out: dict = {}

    def note(serial: Any, key: str, value: Any) -> None:
        out.setdefault(str(serial), {})[key] = value

    for serial, value in ((document.get("confounders") or {}).get("gain_auto") or {}).items():
        note(serial, "reported", value)
    for serial, entry in (document.get("restore") or {}).items():
        for step in (entry or {}).get("steps") or []:
            if isinstance(step, Mapping) and step.get("node") == "GainAuto" and step.get("action") == "restore":
                note(serial, "found", step.get("value"))
    logs = document.get("write_log")
    logs = logs if isinstance(logs, Mapping) else {}  # rs_engine reports the write-log file path here
    entries = [dict(e, serial=serial) for serial, log in logs.items()
               if isinstance(log, list) for e in log if isinstance(e, Mapping)]
    if write_log and os.path.isfile(write_log):
        try:
            with open(write_log, "r", encoding="utf-8") as handle:
                entries += [e for e in (json.loads(line) for line in handle if line.strip()) if isinstance(e, Mapping)]
        except (OSError, ValueError):
            pass
    for entry in entries:
        # Python's log names the node ``node`` and the camera ``scope: cam:<serial>``; rs_engine's
        # (write_log.rs) ``target`` and ``serial``.  Only the run's own phases count: the restore
        # writes the found value back afterwards.
        if (entry.get("node", entry.get("target")) == "GainAuto" and "value" in entry
                and entry.get("phase", "configure") in run_python_engine.H1_PHASES
                and entry.get("decision", "allow") == "allow"):
            serial = entry.get("serial") or str(entry.get("scope", "")).rpartition(":")[2]
            if serial:
                note(serial, "written", entry["value"])
    return out


class Campaign:
    """Plans and runs the WP70 stages."""

    def __init__(self, args: argparse.Namespace, environ: Optional[Mapping[str, str]] = None):
        self.args = args
        self.environ = dict(os.environ if environ is None else environ)
        self.simulation = args.sim_rig is not None
        self.no_run = getattr(args, "command", "run") == "analyze"
        self.dry_run = bool(getattr(args, "dry_run", False)) or getattr(args, "command", "run") == "plan"
        self.stages = [s for s in args.stages.split(",") if s]
        self.report: dict = {
            "schema": SCHEMA, "version": 1, "run_id": args.run_id, "started": _now(),
            "mode": "simulation" if self.simulation else "hardware", "dry_run": self.dry_run,
            "rust_arm": args.rust_arm, "simulated": self.simulation or args.rust_arm == "synth",
            "verdict": "ERROR", "problems": [], "warnings": [], "overrides": [], "commands": [],
            "deltas": dict(bench.DELTAS), "deltas_status": bench.DELTAS_STATUS, "stages": {},
            "deferred": [dict(d) for d in DEFERRED], "base_config": args.base_config}
        self.allocation: Optional[alloc.Allocation] = None
        self.campaign_dir = os.path.join(args.root, args.run_id)
        self.plan_steps: dict = {}
        self._signal: Optional[str] = None
        self._preflighted: dict = {}
        self._probe_before: Optional[dict] = None
        self._probe_arms: list = []
        self._probe_gaps: list = []

    # -- planning (no camera is touched, nothing is written) ------------------------------

    def _note_overrides(self) -> None:
        args, overrides = self.args, self.report["overrides"]
        defaults = {"frames": 1000, "h3_sizes": "2,4", "h3_runs": None, "min_camera_frames": split_set.MIN_CAMERA_FRAMES,
                    "h4_step": 2, "h4_max": None, "h4m_lanes": 12, "h5_segment_len": H5_SEGMENT_LEN,
                    "h5_continuous_stop": H5_CONTINUOUS_STOP, "h5_stop_at": H5_STOP_AT, "tap_frames": TAP_FRAMES,
                    "h6_sizes": "2,4", "bootstrap_resamples": bench.BOOTSTRAP_RESAMPLES}
        for name, default in defaults.items():
            if getattr(args, name) != default:
                overrides.append({"option": name, "plan": default, "used": getattr(args, name)})
        if getattr(args, "allow_ptp_master", None):
            # The default refuses a camera that reads PTP Master; this is the owner's explicit override.
            overrides.append({"option": "allow_ptp_master", "plan": "none (a PTP Master aborts the run)",
                              "used": args.allow_ptp_master})
        for stage in ("h4", "h4m"):
            # The many-lane stages may name a lighter codec than --codec: on a host without NVENC
            # rs_engine refuses (correctly) what it cannot encode at the 1.3x margin.
            if self.stage_codec(stage) != args.codec:
                overrides.append({"option": f"{stage}_codec", "plan": args.codec, "used": self.stage_codec(stage)})
        for item in args.delta:
            name, _, value = item.partition("=")
            try:
                if name not in bench.DELTAS:
                    raise ValueError(name)
                self.report["deltas"][name] = float(value)
                overrides.append({"option": f"delta {name}", "plan": bench.DELTAS[name], "used": float(value)})
            except ValueError:
                self.report["problems"].append(f"--delta {item!r}: expected NAME=NUMBER with NAME in "
                                               f"{sorted(bench.DELTAS)}")
        if args.live_skip_rule:
            overrides.append({"option": "live_skip_rule", "plan": [], "used": list(args.live_skip_rule)})
        if set(self.stages) != set(STAGES):
            overrides.append({"option": "stages", "plan": list(STAGES), "used": self.stages})

    def plan(self) -> dict:
        args, problems = self.args, self.report["problems"]
        self._note_overrides()
        unknown = [s for s in self.stages if s not in STAGES]
        if unknown or not self.stages:
            problems.append(f"unknown or empty --stages {unknown}; choose from {','.join(STAGES)}")
            self.stages = [s for s in self.stages if s in STAGES]
        try:
            safety.refuse_environment(self.environ)
        except safety.SafetyError as exc:
            problems.append(str(exc))
        no_hw = self.environ.get("MCT_NO_HW", "1").strip()
        if self.simulation and no_hw != "1":
            problems.append("--sim-rig is a simulation and needs MCT_NO_HW=1")
        if not self.simulation and no_hw != "0" and not (self.dry_run or self.no_run):
            problems.append("a hardware run needs MCT_NO_HW=0 in the environment (use --dry-run to plan only)")
        try:
            self.campaign_dir = safety.run_dir(args.root, args.run_id, args.configs_dir,
                                               require_under=None if self.simulation else safety.DATA_ROOT)
        except safety.SafetyError as exc:
            problems.append(str(exc))
        pinned = True
        if self.simulation:
            if args.probe_cmd:
                problems.append("--probe-cmd is refused with --sim-rig: the probe enumerates the real camera "
                                "network (hwprobe does not read MCT_NO_HW), and a simulation has no window for it")
        else:
            if args.configs_dir != config_scan.PRODUCTION_CONFIGS or args.sim_host:
                problems.append("--configs-dir and --sim-host are simulation options and are refused on hardware "
                                f"(the exclusivity check reads {config_scan.PRODUCTION_CONFIGS})")
            if os.path.realpath(self._allocation_path()) != os.path.realpath(HARDWARE_ALLOCATION):
                pinned = False
                problems.append(f"allocation: on hardware the allocation is {HARDWARE_ALLOCATION} (plan §9.2) and "
                                f"no other file; {self._allocation_path()} is refused")
        allocation = None
        if pinned:
            try:
                self.allocation = allocation = alloc.load_allocation(self._allocation_path(), args.root)
                self.report["allocation"] = allocation.as_json()
            except alloc.AllocationError as exc:
                problems.append(f"allocation: {exc}")
        if allocation is not None and not self.no_run:
            for check in (lambda: allocation.check_allowlist(self.environ), allocation.check_time,
                          lambda: config_scan.check_exclusivity(allocation, configs_dir=args.configs_dir)):
                try:
                    check()
                except (alloc.AllocationError, config_scan.ExclusivityError, config_scan.ConfigScanError) as exc:
                    problems.append(f"allocation: {exc}")
        if not self.no_run:
            if not args.oracle or not os.path.isfile(os.path.join(args.oracle, run_python_engine.RECORDER_REL)):
                problems.append(f"oracle tree {args.oracle!r} is missing: build it with "
                                "`bash rust_acquisition/oracle/make_oracle_tree.sh <dir>` and pass --oracle <dir>")
            if args.rust_arm == "cmd" and (not args.rs_engine or not os.access(args.rs_engine, os.X_OK)):
                problems.append(f"the Rust engine binary {args.rs_engine!r} is missing or not executable (build "
                                "rs_engine with the link-spinnaker feature and pass --rs-engine or $MCT_RS_ENGINE)")
            if args.rust_arm == "cmd":
                for build in (lambda: self.rust_command("x", "x", 1, "x", ()),
                              lambda: self.tap_command("x", "x", 1.0, "x", "x")):
                    try:
                        build()
                    except TemplateError as exc:
                        problems.append(str(exc))
            if args.rust_arm == "synth" and not self.simulation:
                problems.append("--rust-arm synth is the simulation stand-in and is refused on hardware")
            if not self.simulation and not self.dry_run and os.path.isdir(self.campaign_dir) and not args.resume:
                problems.append(f"{self.campaign_dir} exists: choose a new --run-id, or pass --resume to reuse "
                                "the completed arms")
        if not self.simulation and not self.no_run:
            self._host_checks()
        if args.no_rust_preflight and args.rust_arm == "cmd" and not self.no_run:
            self.report["warnings"].append("--no-rust-preflight: the Rust engine is not asked (`--dry-run`) before "
                                           "each step, so a step it refuses costs the Python arm's camera time first")
        try:
            base = config_scan.load_config(args.base_config)
        except config_scan.ConfigScanError as exc:
            problems.append(f"base config: {exc}")
            return self.plan_steps
        if allocation is None:
            return self.plan_steps
        try:
            serials = split_set.ordered_serials(base, allocation.serials)
            if args.serials:
                wanted = [s for s in args.serials.split(",") if s]
                allocation.require(wanted)
                serials = [s for s in wanted if s in serials] if all(s in serials for s in wanted) else None
                if serials is None:
                    raise split_set.SplitError(f"--serials {wanted} are not all in the base config")
        except (split_set.SplitError, alloc.AllocationError) as exc:
            problems.append(f"cameras: {exc}")
            return self.plan_steps
        self.serials = serials
        self.report["serials"] = serials
        settings = base.get("acquisition-settings") or {}
        self.fps = float(args.fps or settings.get("frame_rate") or 30)
        self.report["fps"] = self.fps
        self.report["h3b_plan"] = split_set.crossover_plan(serials) if len(serials) >= 2 else None
        self._build_steps(base, serials)
        return self.plan_steps

    def _host_checks(self) -> None:
        """§9.6 host half (MTU 9000, speed 10000; rmem_max recorded) and free space (§9.5)."""
        try:
            from rust_acquisition.harness import settings_diff

            self.report["host_jumbo"] = host = settings_diff.host_jumbo(self.args.iface)
            self.report["problems"].extend(f"host: {text}" for text in host.get("failures", []))
        except Exception as exc:  # noqa: BLE001 - the H1 module is another package's; its absence is reported
            self.report["warnings"].append(f"host jumbo check not run ({type(exc).__name__}: {exc})")
        try:
            usage = shutil.disk_usage(self.args.root)
            self.report["free_gb"] = round(usage.free / 1e9, 1)
            if usage.free < watchdog.MIN_FREE_BYTES:
                self.report["problems"].append(f"{self.args.root} has {usage.free / 1e9:.0f} GB free (< 50 GB)")
        except OSError as exc:
            self.report["problems"].append(f"run root: {exc}")

    def _sizes(self, text: str, stage: str, available: int) -> list:
        sizes = [int(s) for s in text.split(",") if s]
        kept = [s for s in sizes if s <= available]
        for size in sizes:
            if size > available:
                self.report["problems"].append(f"{stage}: {size} cameras requested, {available} allocated in the "
                                               "base config")
        return kept

    def _build_steps(self, base: Mapping, serials: Sequence[str]) -> None:
        args, problems, steps = self.args, self.report["problems"], self.plan_steps
        available = len(serials)
        try:
            if "h3" in self.stages:
                steps["h3"] = split_set.h3_steps(serials, self._sizes(args.h3_sizes, "h3", available), args.frames,
                                                 args.h3_runs, args.min_camera_frames)
            if "h4" in self.stages:
                steps["h4"] = split_set.ramp(serials, args.h4_step, args.frames, args.h4_max)
            if "h4m" in self.stages:
                steps["h4m"] = [split_set.mixed_rig(serials, min(4, available), args.h4m_lanes, args.frames)]
            if "h5" in self.stages:
                cams = split_set.subset(serials, min(2, available))
                steps["h5"] = [
                    split_set.Step("h5", cams, 1, args.frames, label="stop",
                                   extra={"stop_after_frames": args.h5_stop_at, "mode": "max-frames"}),
                    split_set.Step("h5", cams, 1, args.frames, label="continuous",
                                   extra={"stop_after_frames": args.h5_continuous_stop, "mode": "continuous",
                                          "video_segment_len": args.h5_segment_len})]
                if not args.h5_stop_at < args.frames:
                    problems.append("h5: --h5-stop-at must be below --frames (the stop must come mid-trial)")
                if args.h5_continuous_stop <= 2 * args.h5_segment_len:
                    problems.append("h5: the continuous trial must cover at least 3 segments (the last may be "
                                    "partial): --h5-continuous-stop must exceed twice --h5-segment-len")
            if "h6" in self.stages:
                steps["h6"] = [split_set.Step("h6", split_set.subset(serials, size), 1, 2 * args.tap_frames + 40,
                                              extra={"raw_tap": args.tap_frames})
                               for size in self._sizes(args.h6_sizes, "h6", available)]
        except split_set.SplitError as exc:
            problems.append(f"schedule: {exc}")
        for stage, stage_steps in steps.items():
            for step in stage_steps:
                try:
                    config = split_set.step_config(base, self.allocation, step.serials)
                    gpio = split_set.gpio_summary(base, config)
                except (config_scan.ConfigScanError, alloc.AllocationError) as exc:
                    problems.append(f"{stage} {self._label(step)}: {exc}")
                    continue
                if not gpio["replicates_base"]:
                    text = (f"GPIO differs from the base config ({gpio['forced_off']}): the allocation does not "
                            "grant it (allow_gpio and, for line2 3V3_Enable, line2_free), so the runs do not "
                            "replicate the production GPIO behaviour")
                    if text not in self.report["warnings"]:
                        self.report["warnings"].append(text)
        self.report["plan"] = self._plan_json()

    @staticmethod
    def _label(step: split_set.Step) -> str:
        return step.label or f"c{step.size:02d}"

    def _arms_of(self, stage: str, step: split_set.Step) -> int:
        return step.runs_per_arm * (1 if stage in ("h4m", "h6") else 2)

    def _plan_json(self) -> dict:
        out, total = {}, 0.0
        for stage in self.stages:
            rows = []
            for step in self.plan_steps.get(stage, []):
                frames = step.extra.get("stop_after_frames") or step.frames
                arms = self._arms_of(stage, step)
                seconds = arms * (frames / self.fps + self.args.overhead_s)
                refusal = (split_set.needs_idle_window(step.size, self.allocation)
                           if stage in ("h4", "h4m") and not self.simulation else None)
                rows.append(dict(step.as_json(), label=self._label(step), arms=arms, estimate_s=round(seconds),
                                 refusal=refusal))
                total += 0 if refusal else seconds
            out[stage] = rows
        return {"stages": out, "estimate_s": round(total), "overhead_s_per_arm": self.args.overhead_s,
                "fps": self.fps}

    # -- commands -----------------------------------------------------------------------

    def _allocation_path(self) -> str:
        return self.args.allocation or os.path.join(self.args.root, alloc.ALLOCATION_NAME)

    def _sim_args(self) -> list:
        args, out = self.args, []
        if self.simulation:
            out += ["--sim-rig", args.sim_rig, "--configs-dir", args.configs_dir]
            if args.sim_host:
                out += ["--sim-host", args.sim_host]
        return out

    def python_command(self, run_id: str, config: str, frames: int, trial: str, stop: Optional[int]) -> list:
        args = self.args
        command = [sys.executable, "-m", "rust_acquisition.harness.run_diff", "py-arm", "--oracle", args.oracle or "",
                   "--config", config, "--run-id", run_id, "--root", args.root, "--allocation",
                   self._allocation_path(), "--frames", str(frames), "--iface", args.iface, "--trial", trial]
        if stop:
            command += ["--stop-after-frames", str(stop)]
        return command + self._ptp_master_args() + self._sim_args()

    def _ptp_master_args(self) -> list:
        """``--allow-ptp-master`` for both arms (an explicit override; default: none)."""
        allowed = getattr(self.args, "allow_ptp_master", None)
        return ["--allow-ptp-master", allowed] if allowed else []

    def stage_codec(self, stage: str) -> str:
        """The Rust arm's codec in ``stage``: ``--h4-codec`` / ``--h4m-codec`` if given, else ``--codec``.

        rs_engine refuses a rig its host cannot encode at the 1.3x margin (by design; it never
        switches the codec itself), so the many-lane stages can name a lighter codec explicitly."""
        return getattr(self.args, f"{stage}_codec", None) or self.args.codec

    def rust_command(self, run_id: str, config: str, frames: int, trial: str, extra: Sequence[str],
                     codec: Optional[str] = None) -> list:
        args = self.args
        codec = codec or args.codec
        if args.rust_arm == "synth":
            command = [sys.executable, "-m", "rust_acquisition.harness.run_diff", "synth-rust", "record",
                       "--oracle", args.oracle or "", "--config", config, "--run-id", run_id, "--root", args.root,
                       "--allocation", self._allocation_path(), "--frames", str(frames), "--iface", args.iface,
                       "--trial", trial, "--codec", codec,
                       "--write-log", os.path.join(args.root, run_id, RUST_WRITE_LOG_NAME)]
            return command + self._ptp_master_args() + self._sim_args() + list(extra) + shlex.split(
                args.synth_extra or "")
        values = {"rs_engine": args.rs_engine, "config": config, "run_id": run_id, "root": args.root,
                  "run_dir": os.path.join(args.root, run_id), "allocation": self._allocation_path(),
                  "frames": str(frames), "iface": args.iface, "trial": trial, "codec": codec,
                  "configs_dir": args.configs_dir,
                  "write_log": os.path.join(args.root, run_id, RUST_WRITE_LOG_NAME)}
        return format_template("--rust-cmd", args.rust_cmd, values) + self._ptp_master_args() + list(extra)

    def tap_command(self, raw: str, pixel_format: str, fps: float, bgr: str, mkv: str) -> list:
        args = self.args
        if args.rust_arm == "synth":
            return [sys.executable, "-m", "rust_acquisition.harness.run_diff", "synth-rust", "encode-tap", "--raw",
                    raw, "--pixel-format", pixel_format, "--fps", str(fps), "--codec", args.codec, "--bgr-dump",
                    bgr, "--out", mkv]
        values = {"rs_engine": args.rs_engine, "raw": raw, "pixel_format": pixel_format, "fps": str(fps),
                  "codec": args.codec, "bgr": bgr, "mkv": mkv}
        return format_template("--rust-tap-cmd", args.rust_tap_cmd, values)

    # -- running one arm ----------------------------------------------------------------

    def _between_runs(self) -> None:
        """Checks before every arm: a stop request, STOP file, window and expiry, disk (§9.5)."""
        if self._signal:
            raise Stopped(f"the driver received {self._signal}")
        if os.path.exists(os.path.join(self.campaign_dir, STOP_NAME)):
            raise Stopped(f"{STOP_NAME} file present in {self.campaign_dir}")
        try:
            self.allocation.check_time()
        except alloc.AllocationError as exc:
            raise Stopped(f"allocation: {exc}") from exc
        if not self.simulation and shutil.disk_usage(self.args.root).free < watchdog.MIN_FREE_BYTES:
            raise Stopped(f"{self.args.root} has less than 50 GB free")

    def _host(self) -> bench.HostCounters:
        if not self.simulation:
            return bench.HostCounters(self.args.iface)
        host = _load_json(self.args.sim_host) if self.args.sim_host else {}
        if (host or {}).get("proc_root") and host.get("sys_root"):
            return bench.HostCounters(self.args.iface, host["proc_root"], host["sys_root"])
        proc_root, sys_root = bench.write_host_fixture(os.path.join(self.campaign_dir, "sim_host"), self.args.iface)
        return bench.HostCounters(self.args.iface, proc_root, sys_root)

    def _run_child(self, label: str, command: Sequence[str], environ: Mapping[str, str], log) -> tuple:
        """Run one arm to its end.  Returns ``(exit status, None)``, or ``(exit status, {"why", "how"})``
        when the arm had to be asked to stop.

        An arm holds cameras, so it is never killed outright (plan §9.5: stop, restore the nodes,
        release, write ``ABORTED.json``).  On ``--arm-timeout`` or a SIGINT/SIGTERM to this driver the
        arm gets SIGINT, then ``--arm-grace`` seconds to abort with restore and release; then SIGTERM
        and the same grace; only an arm that ignores both is killed, and the report then says that
        restore and release did not happen.  The arm runs in its own session, so a Ctrl-C on the
        terminal reaches it only through this method."""
        args = self.args
        proc = subprocess.Popen(list(command), env=dict(environ), stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        deadline, why = time.monotonic() + args.arm_timeout, None
        while why is None:
            try:
                return proc.wait(timeout=0.2), None
            except subprocess.TimeoutExpired:
                pass
            if self._signal:
                why = f"the driver received {self._signal}"
            elif time.monotonic() >= deadline:
                why = f"the arm exceeded --arm-timeout {args.arm_timeout:g} s"
        asked = time.monotonic()
        for signum in (signal.SIGINT, signal.SIGTERM):
            name = signal.Signals(signum).name
            print(f"[wp70] {label}: {why}; sending {name} and waiting up to {args.arm_grace:g} s for the arm to "
                  "stop, restore and release", file=sys.stderr, flush=True)
            try:
                proc.send_signal(signum)
                code = proc.wait(timeout=args.arm_grace)
            except subprocess.TimeoutExpired:
                continue
            return code, {"why": why, "killed": False,
                          "how": f"the arm was asked to stop with {name} and exited {code} after "
                                 f"{time.monotonic() - asked:.0f} s"}
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        code = proc.wait()
        return code, {"why": why, "killed": True,
                      "how": f"the arm ignored SIGINT and SIGTERM for {2 * args.arm_grace:g} s and was KILLED: no "
                             "restore and no release ran, and the cameras may still be configured or streaming"}

    def _preflight(self, run_id: str, config: str, frames: int, trial: str, extra: Sequence[str],
                   codec: Optional[str] = None) -> None:
        """Ask the Rust engine whether it would run this step: the arm's command line plus ``--dry-run``.

        rs_engine then evaluates its usage and gate and opens nothing (exit 0), or refuses (exit 2).  A
        refusal raises :class:`ArmRefused` before the step's Python arm has used any camera time.  Done
        once per step (config and stage options), in ``run`` and in ``run --dry-run``."""
        args = self.args
        if args.rust_arm != "cmd" or self.no_run or args.no_rust_preflight:
            return
        key = (config, tuple(extra), codec)
        if key not in self._preflighted:
            # In a driver dry run the generated test config does not exist yet; the base config stands in.
            shown = config if os.path.isfile(config) else args.base_config
            command = self.rust_command(run_id, shown, frames, trial, extra, codec) + ["--dry-run"]
            try:
                done = subprocess.run(command, capture_output=True, text=True, timeout=args.preflight_timeout,
                                      env=self.environ)
                code, text = done.returncode, (done.stderr.strip() or done.stdout.strip())[-400:]
                try:  # rs_engine prints its plan as JSON; the gate's own reasons are the useful part
                    failures = json.loads(done.stdout).get("gate_failures")
                    if code != 0 and failures and not done.stderr.strip():
                        text = "gate: " + "; ".join(str(f) for f in failures)[:600]
                except (ValueError, AttributeError):
                    pass
            except (OSError, subprocess.TimeoutExpired) as exc:
                code, text = -1, f"{type(exc).__name__}: {exc}"
            refusal = None if code == 0 else f"`rs_engine ... --dry-run` for {run_id}: exit {code}: {text}"
            self._preflighted[key] = refusal
            self.report.setdefault("preflight", []).append({"run_id": run_id, "argv": command, "returncode": code,
                                                            "refusal": refusal})
        if self._preflighted[key]:
            raise ArmRefused(self._preflighted[key])

    def _arm(self, kind: str, run_id: str, command: list) -> Optional[dict]:
        """Run (or reuse) one arm and measure it.  ``None``: planned only, or missing in ``analyze``."""
        label = f"{run_id} ({kind})"
        self.report["commands"].append({"arm": kind, "run_id": run_id, "argv": command})
        if self.dry_run:
            return None
        run_dir = os.path.join(self.args.root, run_id)
        report_path = os.path.join(run_dir, run_python_engine.REPORT_NAME)
        document = _load_json(report_path)
        reused = bool(document and document.get("status") == "ok" and (self.args.resume or self.no_run))
        host_delta, wall = None, None
        if not reused:
            if self.no_run:
                return None
            if os.path.isdir(run_dir):
                if not self.args.resume and not self.simulation:
                    raise ArmFailed(label, EXIT_REFUSED, f"{run_dir} exists (use --resume)", run_dir)
                index = 1
                while os.path.exists(f"{run_dir}.stale{index}"):
                    index += 1
                os.rename(run_dir, f"{run_dir}.stale{index}")
            self._between_runs()
            counters = self._host()
            before, started = counters.snapshot(), time.monotonic()
            log_path = os.path.join(self.campaign_dir, "arm_logs", run_id + ".log")
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            print(f"[wp70] {label}: {' '.join(shlex.quote(c) for c in command)}", file=sys.stderr, flush=True)
            environ = dict(self.environ, PYTHONPATH=_REPO_ROOT + os.pathsep + self.environ.get("PYTHONPATH", ""))
            try:
                with open(log_path, "wb") as log:
                    code, ended = self._run_child(label, command, environ, log)
            except OSError as exc:
                raise ArmFailed(label, -1, str(exc), run_dir) from exc
            wall = round(time.monotonic() - started, 2)
            host_delta = bench.HostCounters.delta(before, counters.snapshot())
            document = _load_json(report_path)
            completed = bool(code == 0 and document and document.get("status") == "ok")
            recorded = os.path.isfile(os.path.join(run_dir, watchdog.ABORTED_NAME))
            if ended and not completed:
                raise ArmFailed(label, code, f"{ended['why']}; {ended['how']} (log {log_path})", run_dir)
            if (kind == "rust" and code == EXIT_REFUSED and not recorded
                    and (document or {}).get("status") in (None, "refused")):
                # Exit 2 is "refused before the SDK was opened" (rs_engine usage; cli.rs exit::REFUSED).
                raise ArmRefused(f"the Rust engine refused {run_id} before opening the SDK (exit 2): "
                                 + ((document or {}).get("reason") or _tail(log_path)))
            if not completed:
                reason = (document or {}).get("reason") or f"no REPORT.json with status ok (log {log_path})"
                raise ArmFailed(label, code, reason, run_dir)
            with open(os.path.join(run_dir, "wp70_host.json"), "w", encoding="utf-8") as handle:
                json.dump({"host_delta": host_delta, "wall_s": wall}, handle)
            self._probe_arm(run_id, label, run_dir)
        else:
            saved = _load_json(os.path.join(run_dir, "wp70_host.json")) or {}
            host_delta, wall = saved.get("host_delta"), saved.get("wall_s")
        if document.get("released") is not True:
            raise ArmFailed(label, EXIT_ABORTED, "the arm did not report released: true (cameras may still be held)",
                            run_dir)
        recording_dir = os.path.join(run_dir, "python" if kind == "python" else "rust")
        try:
            metrics = bench.trial_metrics(recording_dir)
        except (bench.BenchError, OSError, ValueError) as exc:
            raise ArmFailed(label, EXIT_FAILED, f"unreadable recording: {exc}", run_dir) from exc
        latency = document.get("first_frame_latency_ns") or {}
        final = _load_json(bench.sidecars_of(recording_dir)[-1]) or {}
        return {"arm": kind, "run_id": run_id, "run_dir": run_dir, "recording_dir": recording_dir, "reused": reused,
                "report": document, "metrics": metrics, "host_delta": host_delta or {}, "wall_s": wall,
                "latency_ms": [float(v) / 1e6 for v in latency.values() if isinstance(v, (int, float))],
                "records": os.path.join(run_dir, RECORDS_NAME),
                "confounders": {"ptp_samples": len(document.get("ptp_samples") or []),
                                "temperature_start": final.get("camera_temperature_start"),
                                "temperature_end": final.get("camera_temperature_end"),
                                "ptp_offset_start": final.get("ptp_offset_start"),
                                "ptp_offset_end": final.get("ptp_offset_end"),
                                "gain_auto": gain_auto(document, os.path.join(run_dir, RUST_WRITE_LOG_NAME)
                                                       if kind == "rust" else None),
                                "host_delta": host_delta or {}}}

    @staticmethod
    def _arm_json(arm: Mapping) -> dict:
        return {"arm": arm["arm"], "run_id": arm["run_id"], "reused": arm["reused"], "wall_s": arm["wall_s"],
                "metrics": bench.summarize(arm["metrics"]), "host_delta": arm["host_delta"],
                "first_frame_latency_ms": arm["latency_ms"], "confounders": arm["confounders"],
                "engine": arm["report"].get("engine"), "simulated": bool(arm["report"].get("simulated"))}

    def _config(self, step: split_set.Step, name: str, **overrides) -> str:
        directory = os.path.join(self.campaign_dir, "configs")
        if self.dry_run or self.no_run:
            return os.path.join(directory, name)
        path, _gpio = split_set.write_step_config(self.args.base_config, self.allocation, directory, step.serials,
                                                  name, configs_dir=self.args.configs_dir, **overrides)
        return path

    def _pair(self, prefix: str, config: str, frames: int, trial: str, stop: Optional[int] = None,
              rust_extra: Sequence[str] = (), arms: Sequence[str] = ("python", "rust"),
              codec: Optional[str] = None) -> dict:
        out = {}
        extra = list(rust_extra) + (["--stop-after-frames", str(stop)] if stop else [])
        if "rust" in arms:
            self._preflight(f"{prefix}-rs", config, frames, trial, extra, codec)
        for kind in arms:
            run_id = f"{prefix}-{'py' if kind == 'python' else 'rs'}"
            if kind == "python":
                command = self.python_command(run_id, config, frames, trial, stop)
            else:
                command = self.rust_command(run_id, config, frames, trial, extra, codec)
            out[kind] = self._arm(kind, run_id, command)
        return out

    def _try_pair(self, entry: dict, *args, **kwargs) -> Optional[dict]:
        """:meth:`_pair`; a refusal by the Rust engine marks the step ``REFUSED`` and returns ``None``."""
        try:
            return self._pair(*args, **kwargs)
        except ArmRefused as exc:
            entry.update(verdict=REFUSED, refusal=str(exc))
            return None

    # -- stages -------------------------------------------------------------------------

    def stage_h3(self, steps: Sequence[split_set.Step]) -> dict:
        args, out = self.args, []
        for step in steps:
            label = self._label(step)
            prefix = f"{args.run_id}-h3-{label}"
            config = self._config(step, f"{args.run_id}_h3_{label}.yaml")
            runs = {"python": [], "rust": []}
            pairs, missing, refusal, early = [], 0, None, None
            schedule = split_set.abab(step.runs_per_arm)[::2]
            for index, _first in schedule:
                try:
                    pair = self._pair(f"{prefix}-p{index:02d}", config, step.frames, f"h3{label}p{index:02d}")
                except ArmRefused as exc:  # no further pair of this step can run either
                    refusal, missing = str(exc), len(schedule) - len(pairs)
                    break
                if pair["python"] is None or pair["rust"] is None:
                    missing += 1
                    continue
                for kind in runs:
                    runs[kind].append(pair[kind])
                pairs.append({"pair": index, "python": self._arm_json(pair["python"]),
                              "rust": self._arm_json(pair["rust"]),
                              "live": live_pair(pair["python"]["recording_dir"], pair["rust"]["recording_dir"],
                                                "max-frames", self.fps, args.live_skip_rule,
                                                (pair["python"]["records"], pair["rust"]["records"]))})
                silent = [kind for kind in runs if not pair[kind]["latency_ms"]]
                if silent and len(pairs) < len(schedule):
                    # Criterion (b) is then MISSING whatever the other pairs show: do not spend the
                    # remaining camera time (about 70 min in the plan's schedule) on a step that fails.
                    early = (f"the {' and '.join(silent)} arm of pair {index} did not report "
                             "first_frame_latency_ns, so criterion (b) cannot pass; the remaining pairs were "
                             "not run")
                    missing = len(schedule) - len(pairs)
                    break
            entry = dict(step.as_json(), label=label, pairs=pairs, missing_pairs=missing)
            if refusal:
                entry["refusal"] = refusal
            if early:
                entry["stopped_early"] = early
            if refusal and not pairs:
                entry["verdict"] = REFUSED
            elif self.dry_run:
                entry["verdict"] = PLANNED
            elif not pairs:
                entry["verdict"] = NOT_RUN
            else:
                criteria = bench.h3_criteria(
                    [a["metrics"] for a in runs["python"]], [a["metrics"] for a in runs["rust"]],
                    [a["latency_ms"] for a in runs["python"]], [a["latency_ms"] for a in runs["rust"]],
                    deltas=self.report["deltas"], min_camera_frames=args.min_camera_frames,
                    resamples=args.bootstrap_resamples)
                sessions = os.path.join(self.campaign_dir, "sessions", f"h3-{label}")
                categories = parser_categories(
                    link_session(os.path.join(sessions, "python"), [a["recording_dir"] for a in runs["python"]]),
                    link_session(os.path.join(sessions, "rust"), [a["recording_dir"] for a in runs["rust"]]))
                criteria.append({"id": "parser_categories", "unit": "json_parser finding categories only in Rust",
                                 "margin": 0, "rust": categories["failure_count"], "pass": categories["ok"],
                                 "detail": categories})
                bad = [p["pair"] for p in pairs if not p["live"]["ok"]]
                criteria.append({"id": "live_rules", "unit": "pairs failing the E2 live rule table", "margin": 0,
                                 "rust": len(bad), "pass": not bad, "detail": {"pairs": bad}})
                entry["criteria"] = criteria
                entry["verdict"] = (INCOMPLETE if missing else PASS) if all(c["pass"] for c in criteria) else FAIL
            out.append(entry)
        return {"steps": out, "verdict": worst([s["verdict"] for s in out])}

    def stage_h4(self, steps: Sequence[split_set.Step]) -> dict:
        args, out, stopped = self.args, [], None
        for step in steps:
            label = self._label(step)
            entry = dict(step.as_json(), label=label)
            refusal = None if self.simulation else split_set.needs_idle_window(step.size, self.allocation)
            if refusal:
                entry.update(verdict=REFUSED, refusal=refusal)
            elif stopped:
                entry.update(verdict=NOT_RUN, refusal=f"the ramp stopped at {stopped}")
            else:
                config = self._config(step, f"{args.run_id}_h4_{label}.yaml")
                entry["rust_codec"] = self.stage_codec("h4")
                pair = self._try_pair(entry, f"{args.run_id}-h4-{label}", config, step.frames, f"h4{label}",
                                      rust_extra=["--encoder-topology", "production"], codec=entry["rust_codec"])
                python, rust = (pair or {}).get("python"), (pair or {}).get("rust")
                if pair is None:
                    stopped = f"{label} (the Rust engine refused that step)"
                elif self.dry_run:
                    entry["verdict"] = PLANNED
                elif python is None or rust is None:
                    entry["verdict"] = NOT_RUN
                else:
                    video = video_check(rust["recording_dir"], "mkv", entry["rust_codec"], args.video_fps,
                                        os.path.join(rust["run_dir"], "run_log.jsonl"))
                    live = live_pair(python["recording_dir"], rust["recording_dir"], "max-frames", self.fps,
                                     args.live_skip_rule)
                    gates = bench.h4_gates(rust["report"], rust["metrics"], rust["host_delta"], python["metrics"],
                                           python["report"], python["host_delta"], video_ok=video["ok"], live=live)
                    entry.update(python=self._arm_json(python), rust=self._arm_json(rust), gates=gates, video=video,
                                 live=live, verdict=PASS if bench.gates_pass(gates) else FAIL)
                    if entry["verdict"] == FAIL:
                        stopped = f"{label} (a gate failed there)"
            out.append(entry)
        return {"steps": out, "verdict": worst([s["verdict"] for s in out])}

    def stage_h4m(self, steps: Sequence[split_set.Step]) -> dict:
        args, out = self.args, []
        for step in steps:
            label = self._label(step)
            entry = dict(step.as_json(), label=label)
            config = self._config(step, f"{args.run_id}_h4m_{label}.yaml")
            entry["rust_codec"] = self.stage_codec("h4m")
            pair = self._try_pair(entry, f"{args.run_id}-h4m-{label}", config, step.frames, f"h4m{label}",
                                  arms=("rust",), rust_extra=["--synth-lanes", str(step.extra["synth_lanes"]),
                                                              "--encoder-topology", "production"],
                                  codec=entry["rust_codec"])
            rust = (pair or {}).get("rust")
            if pair is None:
                pass
            elif self.dry_run:
                entry["verdict"] = PLANNED
            elif rust is None:
                entry["verdict"] = NOT_RUN
            else:
                gates = bench.h4m_gates(rust["report"], rust["metrics"], step.serials, step.extra["lanes"])
                entry.update(rust=self._arm_json(rust), gates=gates, verdict=PASS if bench.gates_pass(gates) else FAIL)
                for text in bench.gate_warnings(gates):
                    self.report["warnings"].append(f"h4m {label}: {text}")
            out.append(entry)
        return {"steps": out, "verdict": worst([s["verdict"] for s in out])}

    def stage_h5(self, steps: Sequence[split_set.Step]) -> dict:
        args, out = self.args, []
        for step in steps:
            label, mode, stop = step.label, step.extra["mode"], step.extra["stop_after_frames"]
            entry = dict(step.as_json(), label=label)
            overrides = ({"acquisition_type": "continuous", "video_segment_len": step.extra["video_segment_len"]}
                         if mode == "continuous" else {"acquisition_type": "max-frame"})
            config = self._config(step, f"{args.run_id}_h5_{label}.yaml", **overrides)
            trial = f"h5{label}"
            pair = self._try_pair(entry, f"{args.run_id}-h5-{label}", config, step.frames, trial, stop=stop)
            python, rust = (pair or {}).get("python"), (pair or {}).get("rust")
            if pair is None:
                pass
            elif self.dry_run:
                entry["verdict"] = PLANNED
            elif python is None or rust is None:
                entry["verdict"] = NOT_RUN
            else:
                checks = {
                    "live": live_pair(python["recording_dir"], rust["recording_dir"], mode, self.fps,
                                      args.live_skip_rule, (python["records"], rust["records"]), stopped=True),
                    "naming_python": naming_check(python["recording_dir"], trial, "mp4"),
                    "naming_rust": naming_check(rust["recording_dir"], trial, "mkv"),
                    "records": records_check(python["records"], rust["records"]),
                    "video_python": video_check(python["recording_dir"], "mp4", "mp4v", args.video_fps),
                    "video_rust": video_check(rust["recording_dir"], "mkv", args.codec, args.video_fps,
                                              os.path.join(rust["run_dir"], "run_log.jsonl")),
                }
                rows = {kind: arm["metrics"]["rows"] for kind, arm in (("python", python), ("rust", rust))}
                segments = {kind: len(arm["metrics"]["files"]) for kind, arm in (("python", python), ("rust", rust))}
                failures = []
                if mode == "continuous":
                    want = -(-stop // step.extra["video_segment_len"])
                    if min(segments.values()) < 3 or any(n not in (want, want + 1) for n in segments.values()):
                        failures.append(f"segments {segments}: expected {want} (a stop at row {stop} with segment "
                                        f"length {step.extra['video_segment_len']}), at least 3")
                    if checks["naming_python"].get("segment_steps_s") != checks["naming_rust"].get("segment_steps_s"):
                        failures.append("segment file-name time steps differ between the stacks")
                else:
                    for kind, count in rows.items():
                        if not stop <= count < step.frames:
                            failures.append(f"{kind} wrote {count} rows: the stop at row {stop} did not end the "
                                            f"{step.frames}-frame trial mid-way")
                checks["stop"] = {"ok": not failures, "failures": failures, "rows": rows, "segments": segments}
                entry.update(python=self._arm_json(python), rust=self._arm_json(rust), checks=checks,
                             verdict=PASS if all(c["ok"] for c in checks.values()) else FAIL)
            out.append(entry)
        return {"steps": out, "verdict": worst([s["verdict"] for s in out])}

    def stage_h6(self, steps: Sequence[split_set.Step]) -> dict:
        args, out = self.args, []
        for step in steps:
            label = self._label(step)
            entry = dict(step.as_json(), label=label)
            config = self._config(step, f"{args.run_id}_h6_{label}.yaml")
            pair = self._try_pair(entry, f"{args.run_id}-h6-{label}", config, step.frames, f"h6{label}",
                                  arms=("rust",), rust_extra=["--raw-tap", str(step.extra["raw_tap"])])
            rust = (pair or {}).get("rust")
            if pair is None:
                pass
            elif self.dry_run:
                entry["verdict"] = PLANNED
                self.report["commands"].append({"arm": "rust-offline", "run_id": f"{args.run_id}-h6-{label}-rs",
                                                "argv": self.tap_command("<raw.npy>", "<pixel format>", self.fps,
                                                                         "<bgr.npy>", "<out.mkv>")})
            elif rust is None:
                entry["verdict"] = NOT_RUN
            else:
                cameras = {serial: self._offline_video(rust, serial) for serial in step.serials}
                contract = video_check(rust["recording_dir"], "mkv", args.codec, args.video_fps,
                                       os.path.join(rust["run_dir"], "run_log.jsonl"))
                entry.update(rust=self._arm_json(rust), cameras=cameras, ffprobe_contract=contract,
                             verdict=PASS if contract["ok"] and all(c["ok"] for c in cameras.values()) else FAIL)
            out.append(entry)
        return {"steps": out, "verdict": worst([s["verdict"] for s in out])}

    def _offline_video(self, rust: Mapping, serial: str) -> dict:
        """H6 for one camera: the tapped raw frames through both video paths, offline (K40)."""
        import numpy as np

        video_equiv = _equiv()[3]
        tap_dir = os.path.join(rust["run_dir"], "raw_tap")
        raw = os.path.join(tap_dir, f"{serial}.raw.npy")
        info = _load_json(os.path.join(tap_dir, "tap.json")) or {}
        if not os.path.isfile(raw) or "pixel_format" not in info:
            return {"ok": False, "failures": [f"no raw tap for {serial} in {tap_dir} (raw_tap/<serial>.raw.npy and "
                                              "tap.json with pixel_format)"]}
        pixel_format, fps = info["pixel_format"], float(info.get("fps") or self.fps)
        work = os.path.join(tap_dir, f"offline_{serial}")
        saved_path = os.path.join(work, OFFLINE_RESULT_NAME)
        saved = _load_json(saved_path)
        if isinstance(saved, Mapping) and self.no_run:
            return self._rescore_offline(saved, raw, work, pixel_format)
        if isinstance(saved, Mapping) and rust["reused"]:
            return dict(saved, reused=True)
        if self.no_run:  # analyze runs nothing, not even the offline encode
            return {"ok": False, "failures": [f"no saved offline result {saved_path}: run the stage (analyze "
                                              "starts no process)"]}
        os.makedirs(work, exist_ok=True)
        bgr, mkv = os.path.join(work, "rust.bgr.npy"), os.path.join(work, "rust.mkv")
        reference, baseline = os.path.join(work, "reference.npy"), os.path.join(work, "python.mp4v.mp4")
        command = self.tap_command(raw, pixel_format, fps, bgr, mkv)
        self.report["commands"].append({"arm": "rust-offline", "run_id": rust["run_id"], "argv": command})
        result: dict = {"pixel_format": pixel_format, "frames": None}
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=self.args.arm_timeout,
                                  env=dict(self.environ, PYTHONPATH=_REPO_ROOT))
            if done.returncode != 0:
                return dict(result, ok=False, failures=[f"offline Rust path exit {done.returncode}: "
                                                        f"{done.stderr.strip()[-300:]}"])
            frames = np.load(raw)
            result["frames"] = int(len(frames))
            want = np.stack([video_equiv.reference_bgr(frame, pixel_format) for frame in frames])
            np.save(reference, want)
            # Today's path: exactly what the Python recorder hands to cv2.VideoWriter (fra:527-560).
            import cv2

            height, width = want.shape[1:3]
            writer = cv2.VideoWriter(baseline, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height),
                                     isColor=want.ndim == 4)
            for frame in want:
                writer.write(frame)
            writer.release()
            mono = pixel_format == "Mono8"
            result["demosaic"] = _guarded("bgr", lambda: video_equiv.check_bgr(Path(bgr), Path(raw), pixel_format))
            result["fidelity"] = _guarded("fidelity", lambda: video_equiv.check_fidelity(
                Path(mkv), Path(reference), mp4v=Path(baseline), mono=mono))
            result["ok"] = result["demosaic"]["ok"] and result["fidelity"]["ok"]
            result["failures"] = result["demosaic"]["failures"] + result["fidelity"]["failures"]
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            result.update(ok=False, failures=[f"{type(exc).__name__}: {exc}"])
        finally:
            if not self.args.keep_offline:
                for path in (bgr, reference):
                    if os.path.isfile(path):
                        os.unlink(path)
        with open(saved_path, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=1, default=repr)
        return result

    @staticmethod
    def _rescore_offline(saved: Mapping, raw: str, work: str, pixel_format: str) -> dict:
        """``analyze``: score the saved offline videos again with today's ``check_fidelity``.

        The encode is not repeated and nothing is written: the reference frames are rebuilt
        in memory from the raw tap, and ``rust.mkv`` / ``python.mp4v.mp4`` are the files the
        run saved. The demosaic verdict is kept from ``result.json`` (its BGR dump is deleted
        after the run). Without the saved videos the saved result is returned unchanged."""
        mkv, baseline = os.path.join(work, "rust.mkv"), os.path.join(work, "python.mp4v.mp4")
        if not (os.path.isfile(mkv) and os.path.isfile(baseline)):
            return dict(saved, reused=True, rescored=False)
        import numpy as np

        video_equiv = _equiv()[3]
        try:
            frames = np.load(raw)
            want = np.stack([video_equiv.reference_bgr(frame, pixel_format) for frame in frames])
        except (OSError, ValueError) as exc:
            return dict(saved, reused=True, rescored=False, rescore_error=f"{type(exc).__name__}: {exc}")
        demosaic = saved.get("demosaic") or {"ok": False, "failures": ["no saved demosaic result"]}
        fidelity = _guarded("fidelity", lambda: video_equiv.check_fidelity(
            Path(mkv), want, mp4v=Path(baseline), mono=pixel_format == "Mono8"))
        return dict(saved, frames=int(len(frames)), demosaic=demosaic, fidelity=fidelity, reused=True,
                    rescored=True, ok=bool(demosaic.get("ok")) and fidelity["ok"],
                    failures=list(demosaic.get("failures") or []) + fidelity["failures"])

    # -- the probe ----------------------------------------------------------------------

    def _probe_enabled(self) -> bool:
        """The probe enumerates the real camera network, so it runs on hardware only: never in a
        simulation (refused in :meth:`plan`), a dry run or ``analyze``."""
        return bool(self.args.probe_cmd) and not (self.simulation or self.dry_run or self.no_run)

    def _probe(self, label: str) -> Optional[dict]:
        """Run ``--probe-cmd`` (read-only enumeration) and return ``{serial: access status}``."""
        if not self._probe_enabled():
            return None
        try:
            done = subprocess.run(shlex.split(self.args.probe_cmd), capture_output=True, text=True,
                                  timeout=self.args.probe_timeout, env=self.environ)
            document = json.loads(done.stdout[done.stdout.index("{"):])
            statuses = {str(c["serial"]): c.get("access_status") for c in document["cameras"]}
        except (OSError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
            self.report["warnings"].append(f"probe {label}: {type(exc).__name__}: {exc}")
            return None
        directory = os.path.join(self.campaign_dir, "probe")
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, f"{label}.json"), "w", encoding="utf-8") as handle:
            json.dump(statuses, handle, indent=1)
        return statuses

    def _probe_changed(self, before: Mapping, after: Mapping) -> dict:
        """Non-allowlisted cameras whose ``DeviceAccessStatus`` differs (or that appeared or vanished)."""
        allocated = set(self.allocation.serials)
        return {s: [before.get(s), after.get(s)] for s in sorted(set(before) | set(after))
                if s not in allocated and before.get(s) != after.get(s)}

    def _probe_arm(self, run_id: str, label: str, run_dir: str) -> None:
        """Plan §9.5: the probe is re-run after **each** run, so a change is tied to the arm that caused it
        and stops the campaign there."""
        if self._probe_before is None:
            return
        after = self._probe(f"after_{run_id}")
        if after is None:
            self._probe_gaps.append(run_id)
            return
        changed = self._probe_changed(self._probe_before, after)
        self._probe_arms.append({"run_id": run_id, "changed": changed})
        if changed:
            raise ArmFailed(label, EXIT_ABORTED, "DeviceAccessStatus of non-allowlisted cameras changed during "
                            f"this arm (before the campaign -> after the arm): {changed}", run_dir)

    def _probe_verdict(self) -> dict:
        if self._probe_before is None:
            return {"status": "not run", "pass": self.simulation or self.dry_run or self.no_run,
                    "note": "pass --probe-cmd '<hwprobe> probe' on hardware (plan §9.5: the probe is re-run after "
                            "each run and DeviceAccessStatus of non-allowlisted cameras must be unchanged)"}
        changed = {a["run_id"]: a["changed"] for a in self._probe_arms if a["changed"]}
        out = {"status": "compared", "pass": not changed and not self._probe_gaps, "changed": changed,
               "arms_compared": len(self._probe_arms), "arms_not_probed": list(self._probe_gaps),
               "non_allowlisted": len(set(self._probe_before) - set(self.allocation.serials))}
        if self._probe_gaps and not changed:
            out.update(status="partial", note=f"the probe failed after {len(self._probe_gaps)} arm(s); see the "
                                              "warnings")
        return out

    # -- entry --------------------------------------------------------------------------

    def _install_signals(self) -> dict:
        """SIGINT/SIGTERM stop the campaign through :meth:`_run_child` (the arm restores and releases)
        and :meth:`_between_runs`; they never interrupt this process mid-arm."""
        if threading.current_thread() is not threading.main_thread():
            return {}

        def handler(signum, _frame):
            first, self._signal = self._signal is None, signal.Signals(signum).name
            if first:
                print(f"[wp70] {self._signal} received: the running arm is asked to stop, restore and release; "
                      "nothing else starts.  Wait for it; do not signal again and do not kill this process.",
                      file=sys.stderr, flush=True)

        return {signum: signal.signal(signum, handler) for signum in (signal.SIGINT, signal.SIGTERM)}

    def run(self) -> int:
        self.plan()
        report = self.report
        if report["problems"]:
            report["verdict"] = REFUSED
            self._finish(write=False)
            return EXIT_REFUSED
        executing = not self.dry_run and not self.no_run
        if self._probe_enabled():
            # The baseline first: without it no later probe means anything, so nothing starts without it.
            os.makedirs(self.campaign_dir, exist_ok=True)
            self._probe_before = self._probe("before")
            if self._probe_before is None:
                report["problems"].append("--probe-cmd did not produce a baseline (see the warnings); no engine "
                                          "was started")
                report["verdict"] = REFUSED
                self._finish(write=True)
                return EXIT_REFUSED
        if executing:
            os.makedirs(self.campaign_dir, exist_ok=True)
        handlers = self._install_signals() if executing else {}
        try:
            return self._run_stages()
        finally:
            for signum, previous in handlers.items():
                signal.signal(signum, previous)

    def _run_stages(self) -> int:
        report = self.report
        runners = {"h3": self.stage_h3, "h4": self.stage_h4, "h4m": self.stage_h4m, "h5": self.stage_h5,
                   "h6": self.stage_h6}
        code = None
        for stage in self.stages:
            try:
                report["stages"][stage] = runners[stage](self.plan_steps.get(stage, []))
            except ArmFailed as exc:
                record = os.path.join(exc.run_dir, watchdog.ABORTED_NAME) if exc.run_dir else None
                recorded = bool(record and os.path.isfile(record))
                report["stages"][stage] = {"steps": [], "verdict": ABORTED, "reason": str(exc)}
                report["aborted"] = {
                    "stage": stage, "arm": exc.label, "returncode": exc.returncode, "reason": exc.reason,
                    "aborted_json": record if recorded else None,
                    "note": ("the campaign stopped at once; restore and release are recorded in " + record
                             if recorded else
                             "the campaign stopped at once; the arm wrote NO ABORTED.json, so restore and release "
                             "are NOT confirmed: check the arm's REPORT.json and log, and the cameras "
                             "before any further run")}
                code = EXIT_ABORTED
                break
            except Stopped as exc:
                report["stages"][stage] = {"steps": [], "verdict": INCOMPLETE, "reason": str(exc)}
                report["stopped"] = str(exc)
                break
            if not self.dry_run and not self.no_run:
                self._finish(write=True, final=False)
        for stage in self.stages:
            report["stages"].setdefault(stage, {"steps": [], "verdict": NOT_RUN})
        report["probe"] = self._probe_verdict()
        report["refused_steps"] = [f"{stage} {step.get('label')}: {step.get('refusal')}"
                                   for stage, body in report["stages"].items() for step in body.get("steps", [])
                                   if step.get("verdict") == REFUSED]
        verdicts = [s["verdict"] for s in report["stages"].values()]
        if self.dry_run:
            # OK only if a real run would start and run every step; a step that the allocation or the
            # Rust engine would refuse is named, and the exit status is 1.
            report["verdict"] = "DRY-RUN: STEPS REFUSED" if report["refused_steps"] else "DRY-RUN OK"
        else:
            report["verdict"] = worst(verdicts)
            if report["verdict"] == PASS and not report["probe"]["pass"]:
                report["verdict"] = FAIL if report["probe"].get("changed") else INCOMPLETE
        report["conformant"] = not report["overrides"] and not report["simulated"]
        self._finish(write=not self.dry_run)
        if self.dry_run:
            return EXIT_FAILED if report["refused_steps"] else EXIT_OK
        return code if code is not None else (EXIT_OK if report["verdict"] == PASS else EXIT_FAILED)

    def _finish(self, write: bool, final: bool = True) -> None:
        if final:
            self.report["finished"] = _now()
        if write:
            report_mod.write_all(self.report, self.campaign_dir)
        if final:
            print(report_mod.render_summary(self.report), flush=True)
            if getattr(self.args, "command", "") == "plan":
                for stage, rows in ((self.report.get("plan") or {}).get("stages") or {}).items():
                    for row in rows:
                        print(f"  {stage:4s} {row['label']:10s} {len(row['serials']):2d} camera(s)  {row['frames']:5d} "
                              f"frames  {row['arms']:3d} engine run(s)  ~{round(row['estimate_s'] / 60):3d} min"
                              + (f"  REFUSED: {row['refusal']}" if row.get("refusal") else ""))
            elif self.dry_run:
                for entry in self.report["commands"]:
                    print(f"  [{entry['arm']}] " + " ".join(shlex.quote(c) for c in entry["argv"]))


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run_diff", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (("plan", "print the schedule and the time estimate"), ("run", "run the stages"),
                       ("analyze", "rebuild the report from the arms on disk")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--run-id", required=name != "plan", default="plan",
                       help="prefix of the run directories under --root")
        p.add_argument("--root", default=alloc.DEFAULT_ROOT, help=f"run root (default {alloc.DEFAULT_ROOT})")
        p.add_argument("--allocation", default=None,
                       help=f"ALLOCATION.yaml (default <root>/ALLOCATION.yaml); on hardware only "
                            f"{HARDWARE_ALLOCATION} is accepted")
        p.add_argument("--base-config", default=split_set.DEFAULT_BASE_CONFIG,
                       help=f"rig config the test configs derive from (default {split_set.DEFAULT_BASE_CONFIG})")
        p.add_argument("--oracle", default=os.environ.get("MCT_ORACLE_TREE"),
                       help="oracle tree O built by oracle/make_oracle_tree.sh (default $MCT_ORACLE_TREE)")
        p.add_argument("--stages", default=",".join(STAGES), help=f"default {','.join(STAGES)}")
        p.add_argument("--serials", default=None, help="comma-separated cameras, in order (default: the allocated "
                                                       "cameras in the base config's order)")
        p.add_argument("--frames", type=int, default=1000, help="frames per run (plan: 1000)")
        p.add_argument("--fps", type=float, default=None, help="frame rate (default: the base config's frame_rate)")
        p.add_argument("--video-fps", type=float, default=None,
                       help="check the videos' frame rate against this value (default: not checked)")
        p.add_argument("--codec", choices=("h265", "h264", "mp4v"), default="h265", help="the Rust arm's codec")
        p.add_argument("--h3-sizes", default="2,4", help="H3 camera counts (plan: 2,4)")
        p.add_argument("--h3-runs", type=int, default=None, help="H3 runs per arm (plan: 15 at 2, 8 at 4 cameras)")
        p.add_argument("--min-camera-frames", type=int, default=split_set.MIN_CAMERA_FRAMES,
                       help="H3 camera-frames per arm and step (plan: 30000)")
        p.add_argument("--bootstrap-resamples", type=int, default=bench.BOOTSTRAP_RESAMPLES)
        p.add_argument("--delta", action="append", default=[], metavar="NAME=VALUE",
                       help="non-inferiority margin (D9b) replacing the proposed one, e.g. frame_id_gaps=1; "
                            "reported as a changed parameter")
        p.add_argument("--h4-step", type=int, default=2, help="H4 ramp step (plan: 2)")
        p.add_argument("--h4-max", type=int, default=None, help="H4 top camera count (plan: all allocated)")
        p.add_argument("--h4m-lanes", type=int, default=12, help="H4m lanes in total (plan: 12)")
        p.add_argument("--allow-ptp-master", default=None, metavar="SERIAL[,SERIAL]",
                       help="pass --allow-ptp-master to both arms: accept PTP Master on these allocated cameras "
                            "(default: a Master aborts the run); reported as a changed parameter")
        p.add_argument("--h4-codec", choices=("h265", "h264", "mp4v"), default=None,
                       help="the Rust arm's codec in H4 (default: --codec); for a host whose capacity check "
                            "refuses --codec at the ramp's camera counts")
        p.add_argument("--h4m-codec", choices=("h265", "h264", "mp4v"), default=None,
                       help="the Rust arm's codec in H4m (default: --codec); e.g. h264 where 12 lanes of h265 "
                            "exceed the host's capacity at the 1.3x margin")
        p.add_argument("--h5-segment-len", type=int, default=H5_SEGMENT_LEN)
        p.add_argument("--h5-continuous-stop", type=int, default=H5_CONTINUOUS_STOP,
                       help="rows after which the continuous trial is stopped")
        p.add_argument("--h5-stop-at", type=int, default=H5_STOP_AT, help="rows after which the stop trial is stopped")
        p.add_argument("--h6-sizes", default="2,4", help="H6 camera counts (plan: 2,4)")
        p.add_argument("--tap-frames", type=int, default=TAP_FRAMES, help="raw frames tapped at each end (plan: 30)")
        p.add_argument("--keep-offline", action="store_true", help="keep H6's BGR dumps and reference arrays")
        p.add_argument("--live-skip-rule", action="append", default=[], help="E2 live rule to skip (reported)")
        p.add_argument("--iface", default=safety.CAMERA_NIC, help="camera NIC (default enp6s0)")
        p.add_argument("--rust-arm", choices=("cmd", "synth"), default="cmd",
                       help="cmd: run --rust-cmd (default); synth: the simulation stand-in")
        p.add_argument("--rs-engine", default=os.environ.get("MCT_RS_ENGINE", ""),
                       help="the rs_engine binary (default $MCT_RS_ENGINE)")
        p.add_argument("--rust-cmd", default=DEFAULT_RUST_CMD, help="command template of the Rust arm")
        p.add_argument("--rust-tap-cmd", default=DEFAULT_TAP_CMD, help="command template of H6's offline Rust path")
        p.add_argument("--synth-extra", default="", help=argparse.SUPPRESS)
        p.add_argument("--probe-cmd", default="",
                       help="read-only probe run before the campaign and after every arm, e.g. '<hwprobe> probe' "
                            "(hardware only; refused with --sim-rig)")
        p.add_argument("--probe-timeout", type=float, default=120.0, help="seconds allowed for one probe")
        p.add_argument("--arm-timeout", type=float, default=900.0,
                       help="seconds before an arm is asked to stop (SIGINT: restore, release, ABORTED.json)")
        p.add_argument("--arm-grace", type=float, default=120.0,
                       help="seconds an arm gets to stop after SIGINT, and again after SIGTERM, before it is "
                            "killed (a kill leaves the cameras as they are)")
        p.add_argument("--no-rust-preflight", action="store_true",
                       help="do not ask the Rust engine (`<arm command> --dry-run`) before each step")
        p.add_argument("--preflight-timeout", type=float, default=180.0, help="seconds allowed for one preflight")
        p.add_argument("--overhead-s", type=float, default=60.0,
                       help="configure + teardown seconds per arm, for the time estimate")
        p.add_argument("--resume", action="store_true", help="reuse completed arms, rerun the others")
        p.add_argument("--sim-rig", default=None, help="simulation: fake_pyspin rig (JSON); needs MCT_NO_HW=1")
        p.add_argument("--sim-host", default=None, help="simulation only: host fixtures (JSON)")
        p.add_argument("--configs-dir", default=config_scan.PRODUCTION_CONFIGS,
                       help="simulation only: stand-in for the production config directory")
        if name == "run":
            p.add_argument("--dry-run", action="store_true", help="plan and validate only; touch no camera")
    return parser


def main(argv: Optional[list] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "py-arm":
        return py_arm_main(argv[1:])
    if argv and argv[0] == "synth-rust":
        return synth_rust_main(argv[1:])
    args = build_parser().parse_args(argv)
    try:
        return Campaign(args).run()
    except KeyboardInterrupt:  # only outside an executing campaign (planning, dry run, analyze)
        print("[wp70] interrupted; no engine was running", file=sys.stderr)
        return EXIT_FAILED
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
