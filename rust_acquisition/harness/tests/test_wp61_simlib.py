"""Shared simulation fixtures of the WP61 tests (no tests here; no hardware: fake_pyspin only)."""
from __future__ import annotations

import json
import os
import subprocess
import sys

from rust_acquisition.harness import config_scan, run_python_engine

#: Allocation overrides: a window that has not opened yet, and an allocation that has expired.
WINDOW_NOT_OPEN = {"window": {"start": "2998-01-01T00:00:00+00:00", "end": "2998-01-02T00:00:00+00:00"}}
EXPIRED = {"expires": "2001-01-01T00:00:00+00:00"}

A, B, OUTSIDER = run_python_engine._A, run_python_engine._B, "24009999"
REPO_ROOT = run_python_engine._REPO_ROOT
PRODUCTION_GPIO = {"line0": "Off", "line1": "Off", "line2": "3V3_Enable", "line3": "Off"}


class Sim(run_python_engine._Sim):
    """``run_python_engine._Sim`` plus a production-like base config and a module runner."""

    def __init__(self, tmp_path, gpio=None, allocation=None, **kwargs):
        super().__init__(tmp_path, allocation=allocation, **kwargs)
        # The base config stands in for /configs/cotton_lab_config_12_cam.yaml: allocated cameras plus
        # one that is not allocated, the production GPIO script and chunk data.
        self.base_config = config_scan._write_config(
            os.path.join(self.tmp, "base", "lab.yaml"), (A, B, OUTSIDER), gpio=gpio or PRODUCTION_GPIO,
            extra={"acquisition-type": "max-frame",
                   "acquisition-settings": {"exposure_time": 15000, "frame_rate": 30,
                                            "chunk_data": ["FrameID", "SerialData"], "video_segment_len": 1000}})

    def environ(self, **extra):
        environ = {k: v for k, v in os.environ.items() if k not in ("CI", "MCT_PRODUCTION")}
        environ.update({"MCT_HW_ALLOWLIST": f"{A},{B}", "MCT_NO_HW": "1", "MCT_DATAJOINT": "off",
                        "PYTHONPATH": REPO_ROOT})
        environ.update(extra)
        return environ

    def module(self, name, *argv, env=None, timeout=300):
        """Run ``python -m rust_acquisition.harness.<name>`` in the simulation environment."""
        return subprocess.run([sys.executable, "-m", f"rust_acquisition.harness.{name}", *map(str, argv)],
                              capture_output=True, text=True, env=self.environ(**(env or {})), timeout=timeout,
                              cwd=self.tmp)

    def sim_args(self):
        return ["--root", self.root, "--sim-rig", self.rig, "--configs-dir", self.configs]

    def load(self, *parts):
        with open(os.path.join(self.root, *parts), "r", encoding="utf-8") as handle:
            return json.load(handle)

    def fake_rs_engine(self, mutate=""):
        """An executable stand-in for ``rs_engine record`` with the real binary's command line.

        It accepts exactly the options of ``crates/acquisition-hw/src/cli.rs``
        (anything else: ``unknown option``, exit 2, as the binary) and writes
        what the binary writes, where it writes it: ``REPORT.json``, the write
        log and the trial ``<base>.json`` with, unless ``--video none``,
        ``<base>.<serial>.mkv``; ``<base>`` is ``<run dir>/<--name>`` or
        ``--recording`` (a path inside the run directory).  The content comes from the Python
        reference on the fake rig (run under ``<run-id>-src``), converted to
        the Rust formats.  ``mutate`` injects a defect: ``drop-write:<node>``
        (the Rust log omits that node), ``drop-frames:<n>`` (the MKV loses its
        last ``n`` frames), ``no-restore`` (the report has no restore section),
        ``stray-write`` (a camera write in the phase ``idle``).
        """
        path = os.path.join(self.tmp, f"fake_rs_engine_{len(os.listdir(self.tmp))}.py")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(_FAKE_RS_ENGINE.format(python=sys.executable, rig=self.rig, oracle=self.oracle,
                                                mutate=mutate, valued=sorted(RS_ENGINE_VALUED),
                                                flags=sorted(RS_ENGINE_FLAGS)))
        os.chmod(path, 0o755)
        return path


#: Options of ``rs_engine`` (``crates/acquisition-hw/src/cli.rs: Cli::parse``) that the stand-in
#: knows: every one must exist in the source, which may hold more
#: (``test_wp61_h1.py::test_default_rust_commands_are_accepted_by_rs_engine``).
RS_ENGINE_VALUED = frozenset({
    "--config", "--allocation", "--root", "--run-id", "--iface", "--configs-dir", "--output-dir", "--name",
    "--recording", "--write-log", "--stop-file", "--serial", "--python", "--repo-root", "--frames",
    "--threshold-ms", "--rx-seconds", "--evidence-ttl-s", "--hold-s", "--encoder", "--codec", "--video"})
RS_ENGINE_FLAGS = frozenset({"--help", "-h", "--dry-run", "--settings-dump", "--no-restore", "--allow-non-jumbo"})
RS_ENGINE_COMMANDS = ("plan", "configure", "record", "validate-sync", "diag-recording", "status", "h2-errors")
BOGUS_OPTION = "--no-such-option"
CLI_RS = os.path.join(REPO_ROOT, "rust_acquisition", "crates", "acquisition-hw", "src", "cli.rs")


def built_rs_engine():
    """``$MCT_RS_ENGINE`` if set, else the most recently built ``rs_engine`` of the known target
    directories, else ``None``.  Used for command-line parsing checks only (``--help`` last)."""
    import glob

    chosen = os.environ.get("MCT_RS_ENGINE", "")
    if chosen and os.access(chosen, os.X_OK):
        return chosen
    built = [os.path.join(REPO_ROOT, "rust_acquisition", "target", profile, "rs_engine")
             for profile in ("release", "debug")]
    built += glob.glob("/workspaces/mct-target-*/release/rs_engine") + glob.glob(
        "/workspaces/mct-target-*/debug/rs_engine")
    built = [b for b in built if os.access(b, os.X_OK)]
    return max(built, key=os.path.getmtime) if built else None


def rs_engine_options_from_source(path=CLI_RS):
    """``(valued, flags)`` as ``Cli::parse`` matches them, read from the Rust source."""
    import re

    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read()
    body = text[text.index("while let Some(flag) = args.next()"):text.index("cli.validate()?")]
    valued, flags = set(), set()
    for arm in re.finditer(r'^\s*((?:"-[\w-]+"\s*\|?\s*)+)=>\s*(.*)$', body, re.MULTILINE):
        names = re.findall(r'"(-[\w-]+)"', arm.group(1))
        rest = arm.group(2)
        takes_value = "take(" in rest or rest.strip() == "{"
        (valued if takes_value else flags).update(names)
    return valued, flags


def check_rs_engine_argv(argv, valued=RS_ENGINE_VALUED, flags=RS_ENGINE_FLAGS):
    """The usage error ``rs_engine`` would give for ``argv`` (after the program name), or ``None``."""
    if not argv or argv[0] not in RS_ENGINE_COMMANDS:
        return f"unknown command {argv[:1]!r}"
    rest = list(argv[1:])
    while rest:
        option = rest.pop(0)
        if option in flags:
            continue
        if option not in valued:
            return f"unknown option {option!r} (try --help)"
        if not rest:
            return f"{option} needs a value"
        rest.pop(0)
    return None


_FAKE_RS_ENGINE = '''#!{python}
import json, os, shutil, subprocess, sys, tempfile
from rust_acquisition.harness import settings_diff, single_cam, write_log_diff, run_python_engine

VALUED, FLAGS = set({valued!r}), set({flags!r})
argv = sys.argv[1:]
if not argv or argv[0] != "record":
    print("rs_engine: unknown command", file=sys.stderr)
    sys.exit(2)
opts, rest = {{}}, argv[1:]
while rest:
    option = rest.pop(0)
    if option in FLAGS:
        opts[option] = True
    elif option in VALUED and rest:
        opts[option] = rest.pop(0)
    else:
        print("rs_engine: unknown option %r (try --help)" % option, file=sys.stderr)
        sys.exit(2)
mutate = {mutate!r}
root, run_id, frames = opts["--root"], opts["--run-id"], opts.get("--frames", "300")
name, video = opts.get("--name", "rec"), opts.get("--video", "mkv")
if "/" in name or "." in name:
    print("rs_engine: --name must be a plain base name", file=sys.stderr)
    sys.exit(2)
base = os.path.abspath(opts.get("--recording", os.path.join(root, run_id, name)))
if not base.startswith(os.path.abspath(os.path.join(root, run_id)) + os.sep):
    print("rs_engine: --recording must be inside the run directory", file=sys.stderr)
    sys.exit(2)
src = run_id + "-src"
# The real binary regenerates a test YAML from --config; here --config is used as it is.
status = settings_diff.python_arm_main([
    "--oracle", {oracle!r}, "--config", opts["--config"], "--run-id", src, "--root", root, "--allocation",
    opts["--allocation"], "--frames", frames, "--sim-rig", {rig!r}, "--configs-dir",
    opts.get("--configs-dir", "/configs")])
if status != 0:
    sys.exit(status)
src_dir, run_dir = os.path.join(root, src), os.path.join(root, run_id)
settings_diff.H1Driver._synth_rust_arm(None, src_dir, run_dir)
log_path = os.path.join(run_dir, settings_diff.RUST_WRITE_LOG_NAME)
if "--write-log" in opts and os.path.abspath(opts["--write-log"]) != os.path.abspath(log_path):
    shutil.move(log_path, opts["--write-log"])
    log_path = opts["--write-log"]
report_path = os.path.join(run_dir, run_python_engine.REPORT_NAME)
report = json.load(open(report_path))
# rs_engine's report: no "mode", "stack": "rust", a dump only with --settings-dump.
report.update(schema="mct-rs-engine-report", stack="rust", command="record", restored=True)
if "--settings-dump" not in opts:
    report.pop("settings_dump", None)
entries = write_log_diff.load_entries(log_path)
# rs_engine's phase names: its between-run harness operations are logged as "idle".
entries = [dict(e, phase="idle") if e.get("phase") == "watchdog" else e for e in entries]
if mutate.startswith("drop-write:"):
    node = mutate.split(":", 1)[1]
    entries = [e for e in entries if e.get("target") != node]
if mutate == "stray-write":
    serial = next(e["serial"] for e in entries if e.get("serial"))
    entries.append({{"seq": len(entries), "op": "write", "kind": "camera", "serial": serial,
                    "target": "GevIEEE1588", "value": False, "phase": "idle"}})
write_log_diff.write_jsonl(log_path, entries)
if mutate == "no-restore":
    report.pop("restore")
write_log_diff.write_json(report_path, report)
if video == "none":  # frames are counted and discarded; the sidecar JSON is still written
    for entry in os.listdir(os.path.join(src_dir, "python")):
        if entry.endswith(".json"):
            os.makedirs(os.path.dirname(base), exist_ok=True)
            shutil.copyfile(os.path.join(src_dir, "python", entry), base + entry[len("rec"):])
else:
    dumps = json.load(open(os.path.join(src_dir, run_python_engine.REPORT_NAME)))["settings_dump"]["dumps"]
    serial = sorted(dumps["after_configure"])[0]
    fps = dumps["after_configure"][serial]["camera"]["AcquisitionFrameRate"]
    with tempfile.TemporaryDirectory(dir=run_dir) as trial:
        single_cam.synth_rust_trial(os.path.join(src_dir, "python"), trial, fps, opts.get("--codec", "h265"))
        if mutate.startswith("drop-frames:"):
            keep = int(frames) - int(mutate.split(":", 1)[1])
            for entry in os.listdir(trial):
                if entry.endswith(".mkv"):
                    full = os.path.join(trial, entry)
                    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", full, "-c", "copy", "-frames:v",
                                    str(keep), "-f", "matroska", full + ".tmp"], check=True)
                    os.replace(full + ".tmp", full)
        os.makedirs(os.path.dirname(base), exist_ok=True)
        for entry in os.listdir(trial):  # rec.json -> <base>.json, rec.<serial>.mkv -> <base>.<serial>.mkv
            os.replace(os.path.join(trial, entry), base + entry[len("rec"):])
sys.exit(0)
'''
