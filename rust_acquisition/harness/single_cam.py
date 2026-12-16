"""Single-camera Rust recording checked against E2 and the video acceptance (plan M6, §2 E2, §6.5; WP61).

One allocated camera, one generated test YAML, ``--frames`` frames (default
300, max-frame mode).  The Rust engine records it; the Python reference (the
oracle tree O under :mod:`run_python_engine`) records the same camera with the
same YAML first, as the E2 reference.  Then, on files only:

``arms``
    each arm's ``REPORT.json`` says ``status: "ok"`` and ``released: true``;
``restore``
    each arm's restore follows the §9.3 order and every restored value read
    back (:func:`settings_diff.check_restore_report`);
``e2``
    ``tools/equiv live <python trial> <rust trial> --mode max-frames``: the
    live rule table - key set and order, types, shapes, compaction, exact
    config-derived fields, per-field invariants (with ``--reference none``:
    the Rust trial's invariants alone);
``rows``
    the Rust sidecar has exactly ``--frames`` rows for the camera and no
    frame-id gap (a clean max-frame trial);
``video``
    ``tools/equiv video check <rust sidecars> --ext mkv --codec <codec>``:
    §6.5 item 1 (ffprobe contract: matroska, codec, yuv420p, W x H,
    ``r_frame_rate``/``avg_frame_rate``, ``has_b_frames=0``, ``MCT_*`` tags,
    decoded frames = the frame-count model, i.e. ``total_acquired``) and item 2
    (downstream emulation: ``CAP_PROP_FRAME_COUNT``, ``CAP_PROP_FPS``,
    monotonic ``POS_MSEC``).  W x H and ``AcquisitionFrameRate`` come from the
    Rust arm's settings dump when it has one;
``jumbo``
    §9.6 on the Rust arm's settings dump (and the host NIC on hardware).

Not checked here, by design: §6.5 items 3-5 (bit-exact BGR stage, fidelity,
pixel-code frame identity) need the raw frames, which a live camera run does
not keep; they are proven on synthetic frames by WP32/WP33 and listed in the
report under ``not_covered``.

The arms
--------
*Python arm*: ``settings_diff python-arm`` into ``<root>/<run>-py/`` (recording
``python/rec*``).  Skipped with ``--reference none``; with ``--reference DIR``
an earlier Python trial (e.g. H1's ``<h1>-c1-pf-py/python``) is the reference
and no Python arm runs.

*Rust arm*: ``--rust-cmd``, a template with the placeholders of
:mod:`settings_diff` plus ``{name}`` (the base file name, ``rec``),
``{codec}`` and ``{recording}`` (``<run dir>/rust/rec``).  The default is ``rs_engine record``
(``crates/acquisition-hw/src/cli.rs``)::

    {rs_engine} record --config {config} --run-id {run_id} --root {root} --allocation {allocation}
        --frames {frames} --iface {iface} --configs-dir {configs_dir} --write-log {write_log}
        --settings-dump --name {name} --video mkv --codec {codec}

``--video mkv`` needs an ``rs_engine`` built with
``--features link-spinnaker,ffmpeg-nvenc``; the software encoder is the
binary's default (add ``--encoder nvenc`` or ``auto`` through ``--rust-cmd``).

It must exit 0 and leave in its run directory ``<root>/<run>-rs/``:
``REPORT.json`` (``status``, ``released``, ``restore``, ``settings_dump``) and
the trial where ``rs_engine`` writes it, next to the report: ``rec.json`` (or
``rec_<n>.json`` segments) and ``rec.<serial>.mkv``.  The driver then links
exactly those files into ``<root>/<run>-rs/rust/`` (:func:`collect_rust_trial`)
so that the trial directory holds nothing but the trial: ``equiv live`` reads
every ``*.json`` of a directory and must not see ``REPORT.json``.  A command
that makes the engine write the trial straight to ``{recording}``
(``rs_engine record --recording``, where the binary has it) is accepted too:
the files are then already in ``rust/``.

``--rust-arm synth`` (simulation: no Spinnaker fake sits under ``rs_engine``)
builds the Rust trial from the Python arm's: the sidecar is copied and each
``.mp4`` is re-encoded with libx265 to an MKV that meets the §6.4 contract.
It proves this harness, not the engine: the verdict is then ``SIMULATED``.

Usage::

    python3 -m rust_acquisition.harness.single_cam --run-id wp61-single --oracle <O> \\
        --rs-engine <rs_engine> [--serial 21182016] [--allocation /data/rust_acq_tests/ALLOCATION.yaml] \\
        [--frames 300] [--codec h265] [--dry-run]

``--dry-run`` touches no camera: allocation, window, environment, oracle tree
and binary are validated and the commands of both arms printed.  Exit status:
0 pass, 1 a check failed, 2 refused or usage, 3 an arm aborted.

Tests: ``rust_acquisition/harness/tests/test_wp61_single_cam.py``.
"""
from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import rust_acquisition.oracle.guards  # noqa: E402,F401  (first: no DataJoint, no unguarded PySpin)

import argparse  # noqa: E402
import json  # noqa: E402
import shlex  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
from typing import Mapping, Optional  # noqa: E402

from rust_acquisition.harness import alloc, config_scan, run_python_engine, safety, settings_diff  # noqa: E402
from rust_acquisition.harness import write_log_diff  # noqa: E402

SCHEMA = "mct-single-cam-report"
REPORT_NAME = "SINGLE_CAM_REPORT.json"
EQUIV = os.path.join(_REPO_ROOT, "rust_acquisition", "tools", "equiv")
#: ``rs_engine record --name BASE`` writes ``<run dir>/BASE.json`` and ``<run dir>/BASE.<serial>.mkv``.
TRIAL_NAME = "rec"
DEFAULT_RUST_CMD = settings_diff.DEFAULT_RUST_CMD + " --name {name} --video mkv --codec {codec}"
CODECS = {"h265": "libx265", "h264": "libx264", "mp4v": "mpeg4"}
NOT_COVERED = [
    "§6.5 item 3 (pre-encode BGR dump equals cv2.cvtColor): needs the raw frames; proven on synthetic frames",
    "§6.5 item 4 (PSNR/SSIM fidelity, placeholders, colour identity, Mono8 range): needs reference frames; "
    "proven on synthetic frames (WP33)",
    "§6.5 item 5 (pixel-code frame identity): real frames carry no pixel code; frame identity on hardware is the "
    "sidecar frame-id sequence checked by `rows` and E2",
]


def find_sidecars(trial_dir: str) -> list:
    """The trial's sidecars in file order: ``rec.json``, or ``rec_<n>.json`` segments, final last."""
    try:
        names = [n for n in os.listdir(trial_dir) if n.endswith(".json")]
    except OSError:
        return []

    def order(name: str):
        stem = name[:-len(".json")]
        tail = stem.rsplit("_", 1)[-1]
        return (int(tail) if tail.isdigit() else -1, name)

    return [os.path.join(trial_dir, n) for n in sorted(names, key=order)]


def collect_rust_trial(run_dir: str, name: str, trial_dir: str) -> list:
    """Link the trial ``rs_engine record --name <name>`` left in ``run_dir`` into ``trial_dir``.

    The trial's files are ``<name>.json``, ``<name>_<n>.json`` and
    ``<name>.<serial>.<ext>`` / ``<name>_<n>.<serial>.<ext>``; ``REPORT.json``,
    the write log and directories stay behind.  Hard links (a copy where links
    are not possible); returns the names collected, sorted.
    """
    try:
        names = sorted(n for n in os.listdir(run_dir)
                       if (n.startswith(name + ".") or n.startswith(name + "_"))
                       and os.path.isfile(os.path.join(run_dir, n)))
    except OSError:
        return []
    if names:
        os.makedirs(trial_dir, exist_ok=True)
    for entry in names:
        source, target = os.path.join(run_dir, entry), os.path.join(trial_dir, entry)
        if os.path.lexists(target):
            os.remove(target)
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
    return names


def check_rows(sidecars: list, serial: str, frames: int) -> dict:
    """A clean max-frame trial: ``frames`` rows for the camera, frame ids consecutive, none zero-filled."""
    failures, rows, ids = [], 0, []
    for path in sidecars:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                doc = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            failures.append(f"{path}: {exc}")
            continue
        serials = [str(s) for s in doc.get("serials", [])]
        if serial not in serials:
            failures.append(f"{os.path.basename(path)}: serials {serials} do not include {serial}")
            continue
        column = serials.index(serial)
        frame_ids = doc.get("frame_id") or []
        rows += len(frame_ids)
        ids.extend(row[column] if isinstance(row, list) else row for row in frame_ids)
    if rows != frames:
        failures.append(f"{rows} sidecar row(s), expected {frames}")
    numeric = [i for i in ids if isinstance(i, int) and not isinstance(i, bool)]
    gaps = sum(1 for a, b in zip(numeric, numeric[1:]) if b - a != 1 and not (a >= 0xFFFF and b <= 1))
    if len(numeric) != len(ids):
        failures.append("non-integer frame ids in the sidecar")
    if gaps:
        failures.append(f"{gaps} frame-id gap(s) in a clean max-frame trial")
    return {"ok": not failures, "rows": rows, "frame_id_gaps": gaps,
            "first_frame_id": numeric[0] if numeric else None, "last_frame_id": numeric[-1] if numeric else None,
            "failures": failures}


def synth_rust_trial(python_trial: str, rust_trial: str, fps: Optional[float], codec: str = "h265") -> list:
    """Simulation stand-in for the Rust recording: sidecars copied, each ``.mp4`` re-encoded to MKV.

    The MKV meets the §6.4 contract ``video check`` tests (no B-frames, closed
    GOP, yuv420p, CFR at OpenCV's rational, the ``MCT_*`` tags).  Returns the
    files written.
    """
    from rust_acquisition.tools.equiv import video_equiv

    os.makedirs(rust_trial, exist_ok=True)
    encoder = CODECS[codec]
    written = []
    for name in sorted(os.listdir(python_trial)):
        source = os.path.join(python_trial, name)
        if name.endswith(".json"):
            shutil.copyfile(source, os.path.join(rust_trial, name))
            written.append(name)
            continue
        if not name.endswith(".mp4"):
            continue
        target = os.path.join(rust_trial, name[:-len(".mp4")] + ".mkv")
        command = ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-i", source, "-an"]
        tags = {"MCT_ENCODER": encoder, "MCT_CODEC": codec}
        if fps:
            rate = video_equiv.opencv_fps_rational(fps)
            command += ["-r", f"{rate.numerator}/{rate.denominator}"]
            tags["MCT_FPS_RATIONAL"] = f"{rate.numerator}/{rate.denominator}"
        command += {"libx265": ["-c:v", "libx265", "-preset", "ultrafast", "-crf", "12", "-x265-params",
                                "bframes=0:keyint=29:min-keyint=29:scenecut=0:open-gop=0:log-level=error"],
                    "libx264": ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "12", "-bf", "0", "-g", "29"],
                    "mpeg4": ["-c:v", "mpeg4", "-q:v", "2", "-bf", "0", "-g", "29"]}[encoder]
        command += ["-pix_fmt", "yuv420p"]
        for key, value in tags.items():
            command += ["-metadata", f"{key}={value}"]
        subprocess.run(command + ["-f", "matroska", target], check=True, capture_output=True)
        written.append(os.path.basename(target))
    return written


class SingleCamDriver(settings_diff.H1Driver):
    """Plans like H1 (one camera, one step) and runs the single-camera acceptance."""

    def __init__(self, args: argparse.Namespace, environ: Optional[Mapping[str, str]] = None):
        super().__init__(args, environ)
        self.report.update(schema=SCHEMA, codec=args.codec, frames=args.frames, reference=args.reference,
                           not_covered=NOT_COVERED)

    def rust_command(self, run_id: str, config: str) -> list:
        args = self.args
        values = {"rs_engine": args.rs_engine, "config": config, "run_id": run_id, "root": args.root,
                  "run_dir": os.path.join(args.root, run_id), "allocation": self._allocation_path(),
                  "frames": str(args.frames), "iface": args.iface, "configs_dir": args.configs_dir,
                  "write_log": os.path.join(args.root, run_id, settings_diff.RUST_WRITE_LOG_NAME),
                  "name": TRIAL_NAME, "codec": args.codec,
                  "recording": os.path.join(args.root, run_id, "rust", TRIAL_NAME)}
        return settings_diff.format_command(args.rust_cmd, values)

    def _equiv(self, label: str, *argv: str) -> dict:
        command = [sys.executable, EQUIV, *argv]
        self.report["commands"].append({"arm": label, "argv": command})
        environ = dict(self.environ, PYTHONPATH=_REPO_ROOT + os.pathsep + self.environ.get("PYTHONPATH", ""),
                       MCT_NO_HW="1")
        try:
            proc = subprocess.run(command, capture_output=True, text=True, env=environ, timeout=self.args.arm_timeout)
        except (subprocess.TimeoutExpired, OSError) as exc:
            return {"ok": False, "exit": None, "output": str(exc), "failures": [f"{label}: {exc}"]}
        output = (proc.stdout + proc.stderr).strip()
        failures = [] if proc.returncode == 0 else [f"{label} exited {proc.returncode}: " + output[-1500:]]
        return {"ok": proc.returncode == 0, "exit": proc.returncode, "output": output[-6000:], "failures": failures}

    def run_step(self, step: dict) -> dict:
        args = self.args
        serial = step["serials"][0]
        py_id, rs_id = f"{args.run_id}-py", f"{args.run_id}-rs"
        py_dir, rs_dir = os.path.join(args.root, py_id), os.path.join(args.root, rs_id)
        config_dir = os.path.join(args.root, "configs")
        config_path = os.path.join(config_dir, step["config_name"])
        result = dict(step, serial=serial, python_run=None, rust_run=rs_id, config=config_path, ok=False,
                      failures=[], checks={})
        failures = result["failures"]
        if not args.dry_run:
            config_path = config_scan.write_test_config(args.base_config, self.allocation, config_dir,
                                                        serials=step["serials"], name=step["config_name"],
                                                        configs_dir=args.configs_dir)
        run_python = args.reference == "python" or args.rust_arm == "synth"
        arms = []
        if run_python:
            result["python_run"] = py_id
            arms.append(("python", lambda: self._run(self.python_command(py_id, config_path), f"{py_id}")))
        if args.rust_arm == "cmd":
            arms.append(("rust", lambda: self._run(self.rust_command(rs_id, config_path), f"{rs_id}")))
        for name, call in arms:
            status = call()
            result[f"{name}_exit"] = status
            if status != 0:
                failures.append(f"the {name} arm exited with status {status}; the run stops here")
                result["aborted"] = True
                return result
        if args.dry_run:
            result["ok"] = True
            return result

        rust_trial = os.path.join(rs_dir, "rust")
        python_trial = os.path.join(py_dir, "python") if run_python else (
            None if args.reference == "none" else args.reference)
        if args.rust_arm == "synth":
            self._synth_rust_arm(py_dir, rs_dir)
            py_dump = ((settings_diff._load_json(os.path.join(py_dir, run_python_engine.REPORT_NAME)) or {})
                       .get("settings_dump") or {}).get("dumps") or {}
            fps = ((py_dump.get("after_configure") or {}).get(serial, {}).get("camera") or {}).get(
                "AcquisitionFrameRate")
            try:
                result["synthetic_files"] = synth_rust_trial(python_trial, rust_trial, fps, args.codec)
            except (OSError, subprocess.CalledProcessError) as exc:
                failures.append(f"synthetic Rust trial: {exc} {getattr(exc, 'stderr', b'')!r}")
                return result
        else:
            result["rust_trial_files"] = collect_rust_trial(rs_dir, TRIAL_NAME, rust_trial)

        checks = result["checks"]
        # -- arms and restore
        reports = {"rust": settings_diff._load_json(os.path.join(rs_dir, run_python_engine.REPORT_NAME))}
        if run_python:
            reports["python"] = settings_diff._load_json(os.path.join(py_dir, run_python_engine.REPORT_NAME))
        arm_failures = []
        for name, arm_report in reports.items():
            if arm_report is None:
                arm_failures.append(f"the {name} arm left no REPORT.json")
            elif arm_report.get("status") != "ok":
                arm_failures.append(f"the {name} arm's status is {arm_report.get('status')!r}: "
                                    f"{settings_diff.arm_failure_reason(arm_report)}")
            elif arm_report.get("released") is not True:
                arm_failures.append(f"the {name} arm did not release its cameras")
        checks["arms"] = {"ok": not arm_failures, "failures": arm_failures}
        restore_failures, restore_detail = [], {}
        for name, arm_report in reports.items():
            if arm_report is None:
                continue
            log_name = (run_python_engine.WRITE_LOG_NAME if name == "python" else settings_diff.RUST_WRITE_LOG_NAME)
            log_path = os.path.join(py_dir if name == "python" else rs_dir, log_name)
            try:
                entries = write_log_diff.load_entries(log_path) if os.path.isfile(log_path) else None
            except write_log_diff.WriteLogError as exc:
                entries = None
                restore_failures.append(f"{name}: {exc}")
            restore_detail[name] = checked = settings_diff.check_restore_report(arm_report, entries)
            restore_failures.extend(f"{name}: {text}" for text in checked["failures"])
        checks["restore"] = {"ok": not restore_failures, "failures": restore_failures, "detail": restore_detail}

        # -- the Rust trial
        sidecars = find_sidecars(rust_trial)
        if not sidecars:
            checks["trial"] = {"ok": False, "failures": [
                f"the Rust arm left no sidecar {TRIAL_NAME}.json / {TRIAL_NAME}_<n>.json in {rs_dir} "
                f"or {rust_trial}"
                if args.rust_arm == "cmd" else f"no sidecar under {rust_trial}"]}
        else:
            checks["rows"] = check_rows(sidecars, serial, args.frames)
            live = ["live"] + ([python_trial] if python_trial else []) + [rust_trial, "--mode", "max-frames"]
            checks["e2"] = dict(self._equiv("e2", *live), reference=python_trial)
            if python_trial is None:
                checks["e2"]["note"] = "no Python reference: the Rust trial's invariants only"
            dump = {}
            try:
                dump = settings_diff.load_dumps(reports["rust"] or {})
            except settings_diff.H1Error:
                pass
            camera = ((dump.get("after_configure") or {}).get(serial) or {}).get("camera") or {}
            video = ["video", "check", *sidecars, "--ext", "mkv", "--codec", args.codec]
            notes = []
            if isinstance(camera.get("AcquisitionFrameRate"), (int, float)):
                video += ["--fps", repr(float(camera["AcquisitionFrameRate"]))]
            else:
                notes.append("AcquisitionFrameRate is not in the Rust settings dump: the frame rate is checked "
                             "against the MCT_FPS_RATIONAL tag only")
            if isinstance(camera.get("Width"), int) and isinstance(camera.get("Height"), int):
                video += ["--size", f"{camera['Width']}x{camera['Height']}"]
            else:
                notes.append("Width/Height are not in the Rust settings dump: the frame size is not checked")
            checks["video"] = dict(self._equiv("video", *video), notes=notes)
            if dump:
                checks["jumbo"] = settings_diff.verify_jumbo(dump, self.report.get("host_jumbo"))
            else:
                checks["jumbo"] = {"ok": False, "failures": ["the Rust arm's REPORT.json has no settings_dump"]}
        for name, check in checks.items():
            failures.extend(f"{name}: {text}" for text in check.get("failures", []))
        result["rust_trial"], result["python_trial"] = rust_trial, python_trial
        result["ok"] = not failures
        return result

    def plan(self) -> list:
        steps = super().plan()
        args = self.args
        if args.reference != "python" and args.rust_arm == "cmd":
            # No Python arm runs: the oracle tree is not needed.
            self.report["problems"][:] = [p for p in self.report["problems"] if not p.startswith("oracle tree ")]
        if args.reference not in ("python", "none") and not os.path.isdir(args.reference):
            self.report["problems"].append(f"--reference {args.reference!r} is not 'python', 'none' or a directory")
        if shutil.which("ffprobe") is None or shutil.which("ffmpeg") is None:
            self.report["problems"].append("ffmpeg/ffprobe are not on PATH (needed by `equiv video check`)")
        for step in steps:
            step["config_name"] = f"single_{args.run_id}_{step['serials'][0]}.yaml"
        return steps

    def _finish(self, write: bool) -> None:
        report = self.report
        if write:
            os.makedirs(self.run_dir, exist_ok=True)
            write_log_diff.write_json(os.path.join(self.run_dir, REPORT_NAME), report)
        print(format_report(report))


def format_report(report: Mapping) -> str:
    lines = [f"single-camera run {report['run_id']} ({report['mode']}, rust arm: {report['rust_arm']}, "
             f"{report['frames']} frames, {report['codec']}): {report['verdict']}"]
    lines.extend(f"  REFUSED: {problem}" for problem in report["problems"])
    lines.extend(f"  warning: {warning}" for warning in report.get("warnings", []))
    if report.get("dry_run") or report["verdict"] == "REFUSED":
        for step in report.get("planned_steps", []):
            lines.append(f"  plan: camera {step['serials'][0]}; gpio {step['gpio']['effective']}")
        for command in report["commands"]:
            lines.append(f"  would run [{command['arm']}]: " + " ".join(shlex.quote(c) for c in command["argv"]))
        return "\n".join(lines)
    for step in report["steps"]:
        lines.append(f"  camera {step['serials'][0]}: {'ok' if step['ok'] else 'FAIL'}")
        for name, check in step.get("checks", {}).items():
            lines.append(f"    {name}: {'ok' if check.get('ok') else 'FAIL'}")
            lines.extend(f"      note: {note}" for note in check.get("notes", []))
        lines.extend(f"    FAIL: {failure}" for failure in step["failures"])
    lines.extend(f"  not covered: {text}" for text in report.get("not_covered", []))
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="single_cam", description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-id", required=True, help="prefix of the run directories under --root")
    parser.add_argument("--root", default=alloc.DEFAULT_ROOT, help=f"run root (default {alloc.DEFAULT_ROOT})")
    parser.add_argument("--allocation", default=None, help="ALLOCATION.yaml (default <root>/ALLOCATION.yaml)")
    parser.add_argument("--base-config", default=settings_diff.DEFAULT_BASE_CONFIG,
                        help=f"production config the test YAML is generated from "
                             f"(default {settings_diff.DEFAULT_BASE_CONFIG})")
    parser.add_argument("--oracle", default=None, help="oracle tree O built by oracle/make_oracle_tree.sh")
    parser.add_argument("--serial", dest="serials", default=None,
                        help="the camera (default: from the allocation, line2_free cameras first)")
    parser.add_argument("--frames", type=int, default=300, help="frames to record (default 300)")
    parser.add_argument("--codec", choices=sorted(CODECS), default="h265", help="expected codec (default h265)")
    parser.add_argument("--reference", default="python",
                        help="E2 reference: 'python' runs the Python arm first (default); 'none'; or the "
                             "directory of an earlier Python trial's sidecars")
    parser.add_argument("--iface", default=safety.CAMERA_NIC, help="camera NIC (default enp6s0)")
    parser.add_argument("--rust-arm", choices=("cmd", "synth"), default="cmd",
                        help="cmd: run --rust-cmd (default); synth: derive the Rust trial from the Python arm")
    parser.add_argument("--rs-engine", default=os.environ.get("MCT_RS_ENGINE", ""),
                        help="the rs_engine binary (default $MCT_RS_ENGINE)")
    parser.add_argument("--rust-cmd", default=DEFAULT_RUST_CMD, help="command template of the Rust arm")
    parser.add_argument("--allow-synth-on-hardware", action="store_true",
                        help="accept --rust-arm synth on hardware (a Python-only rehearsal; the verdict is SIMULATED)")
    parser.add_argument("--arm-timeout", type=float, default=900.0,
        help="seconds an arm may run before it is asked to stop: SIGINT, then SIGTERM; it is never "
             "killed, so it restores and releases its cameras itself (default 900)")
    parser.add_argument("--dry-run", action="store_true", help="plan and validate only; touch no camera")
    parser.add_argument("--sim-rig", default=None, help="simulation: fake_pyspin rig (JSON); needs MCT_NO_HW=1")
    parser.add_argument("--sim-host", default=None, help="simulation: host fixtures (JSON)")
    parser.add_argument("--configs-dir", default=config_scan.PRODUCTION_CONFIGS,
                        help="simulation: stand-in for the production config directory")
    parser.set_defaults(cameras="1", orders="py-first")
    return parser


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.frames <= 0:
        print("single_cam: --frames must be positive", file=sys.stderr)
        return settings_diff.EXIT_REFUSED
    return SingleCamDriver(args).run()


if __name__ == "__main__":
    sys.exit(main())
