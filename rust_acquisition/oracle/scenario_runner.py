"""Run a scenario on the Python oracle O with ``fake_pyspin`` and record everything (plan §8 B3).

Each scenario runs in **its own subprocess** with a real-time deadline.  The
child loads the guards (no DataJoint, no hardware), installs ``fake_pyspin``
as ``PySpin``, imports O's unmodified ``FlirRecorder`` on top of the real
``simple_pyspin``, installs the tracing objects and performs the scenario's
steps.  The parent enforces the deadline, post-processes the output and
writes the MANIFEST.

Commands::

    scenario_runner.py list
    scenario_runner.py run <scenario.yaml | builtin:NAME> --oracle <O> --out <dir> [--keep-media]
    scenario_runner.py project <result.json>
    scenario_runner.py selftest [--oracle <O>] [--work <dir>] [--only SUBSTR]

``--oracle`` is a tree built by ``make_oracle_tree.sh``.  It is verified with
``make_oracle_tree.sh --verify`` before every run; a tree without a valid
``ORACLE_TREE.json`` (in particular the unpatched ``4e91529``) is refused.

Output directory of one scenario
--------------------------------
``scenario.json``       the scenario as run
``result.json``         outcome, per-step results, status / diagnostic sequences, node-op
                        logs (global and per camera), per-trial sidecars, records,
                        image-queue and video frame sequences, preview sequence
``trace_<k>.json``      the interleaving trace of trial ``k`` (schema
                        ``fixtures/trace_schema.json``); validated before it is written
``e1i.json``            the E1-I projection (see :func:`e1i_projection`)
``MANIFEST.json``       generator, arguments, oracle base commit and **both patch hashes**,
                        source and fixture hashes, library versions, guard status
``rec/``                sidecars (kept) and videos (decoded, then deleted unless ``--keep-media``)
``stdout.log``          the child's console output
``hang_traceback.txt``  ``faulthandler`` dump of all threads (hang outcomes only)

Outcomes (plan §8 "Hang-class scenarios")
-----------------------------------------
``{"kind": "return"}``                    every step returned
``{"kind": "raise", "step", "op", "exception"}``   a step raised (the scenario stops there unless the
                                          step has ``continue_on_error``)
``{"kind": "hang", "site", "threads", "files_written", "statuses", "diagnostics", "stdout_tail"}``
    the deadline expired (``site`` is the innermost recorder frame of the blocked main thread,
    as ``fra:<line>`` at 4e91529 where the line maps, else ``O:<line>``), or every step finished
    but non-daemon threads never ended (``site`` = ``process-exit``; this is K32).

Determinism
-----------
The oracle is multithreaded and not byte-deterministic.  A rerun reproduces
only the E1-I projection and a schema-valid trace (plan §2); ``selftest``
checks exactly that for the clean 1/2/4/12-camera scenarios.  The projection
here implements plan Appendix A.4 for the runner's own outputs so that WP02
can prove rerun stability; ``tools/equiv/project.py`` (WP07) is the
normative projection for goldens.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import errno
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
MAKE_ORACLE = os.path.join(HERE, "make_oracle_tree.sh")
FIXTURES = os.path.normpath(os.path.join(HERE, "..", "fixtures"))
RECORDER_REL = os.path.join("multi_camera", "acquisition", "flir_recording_api.py")
MONITOR_REL = os.path.join("multi_camera", "acquisition", "diagnostics", "system_monitor.py")

DEFAULT_DEADLINE_S = 120.0
HANG_EXIT = 75
#: After the deadline the child gets this long to write its dump before the parent kills it.
PARENT_GRACE_S = 20.0
#: Non-daemon threads still alive this long after the last step make the outcome a hang (K32).
EXIT_GRACE_S = 2.0

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def jsonable(value):
    """Convert recorder values (datetimes, numpy scalars, tuples, pydantic models) for JSON."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if hasattr(value, "model_dump"):
        return jsonable(value.model_dump())
    if hasattr(value, "dict") and callable(value.dict):
        return jsonable(value.dict())
    if hasattr(value, "item") and callable(value.item):
        return jsonable(value.item())
    return repr(value)


def o_to_fra(line: int):
    """Map a line of O's recorder to the same line at 4e91529 (docs/TRACE.md §2), or ``None``."""
    if line < 488:
        return line
    if 570 <= line <= 1489:
        return line + 31
    if line >= 1496:
        return line + 25
    return None  # lines rewritten or added by the two fixes


def site_text(line: int) -> str:
    fra = o_to_fra(line)
    return f"fra:{fra}" if fra is not None else f"O:{line}"


# ======================================================================================
# Built-in scenarios
# ======================================================================================


def _camera_config(serials, acquisition_type="max_frames", segment_len=0, chunk_data=None, line3="Off"):
    return {
        "meta-info": {"setup": "synthetic", "note": "WP02 built-in scenario"},
        "acquisition-type": acquisition_type,
        "acquisition-settings": {
            "exposure_time": 15000,
            "frame_rate": 30,
            "chunk_data": list(chunk_data or []),
            "video_segment_len": segment_len,
        },
        "gpio-settings": {"line0": "Off", "line2": "Off", "line3": line3},
        "camera-info": {int(s): {"lens_info": "synthetic"} for s in serials},
    }


def _serials(n: int) -> list:
    return [str(24000000 + i) for i in range(1, n + 1)]


def _rig(serials, rate_hz=100.0, **camera_extra) -> dict:
    cameras = []
    for index, serial in enumerate(serials):
        cam = {"serial": serial, "sensor": {"width": 128, "height": 96},
               "timestamp_offset_ns": 1000 * index, "ptp_offsets_ns": [10 + index, 20 + index],
               "temperatures_c": [40.0 + index, 41.5 + index]}
        cam.update(copy.deepcopy(camera_extra.get(serial, {})))
        cameras.append(cam)
    # Enumeration order is deliberately not sorted: the recorder sorts by serial itself.
    cameras = cameras[1:] + cameras[:1]
    return {"pacing": {"mode": "realtime", "rate_hz": rate_hz}, "cameras": cameras}


def builtin_scenarios() -> dict:
    """The scenarios WP02's acceptance needs.  The full B3 matrix is WP05's (fixtures/scenarios/)."""
    out: dict = {}
    for n in (1, 2, 4, 12):
        serials = _serials(n)
        out[f"clean-{n}cam"] = {
            "name": f"clean-{n}cam",
            "description": f"{n} camera(s), clean max-frame trial of 12 frames, recording.",
            "deadline_s": 90,
            "rig": _rig(serials),
            "config": _camera_config(serials),
            "steps": [{"op": "configure"}, {"op": "camera_status"},
                      {"op": "start", "max_frames": 12, "record": True}, {"op": "close"}],
        }
        out[f"start-stop-{n}cam"] = {
            "name": f"start-stop-{n}cam",
            "description": f"{n} camera(s): configure, start a 400-frame trial, stop after 8 rows, close.",
            "deadline_s": 90,
            "rig": _rig(serials),
            "config": _camera_config(serials),
            "steps": [{"op": "configure"},
                      {"op": "start", "max_frames": 400, "record": True, "stop_after_rows": 8},
                      {"op": "close"}],
        }
    two = _serials(2)
    out["first-segment-every-frame"] = {
        "name": "first-segment-every-frame",
        "description": "Round 3: max-frame trial; every frame of every camera is in its video, the "
                       "first one included (K1 fixed in O).",
        "deadline_s": 90,
        "rig": _rig(two),
        "config": _camera_config(two),
        "steps": [{"op": "configure"}, {"op": "start", "max_frames": 15, "record": True}, {"op": "close"}],
    }
    slow = {s: {"frame_rate": 2.0} for s in two}  # 6-frame segments advance the file name by 3 s
    out["first-segment-every-frame-continuous"] = {
        "name": "first-segment-every-frame-continuous",
        "description": "Round 3: continuous mode, 6-frame segments, stop in a later segment; decoded "
                       "frames over all segments = total_acquired per camera, first segment complete.",
        "deadline_s": 90,
        "rig": _rig(two, **slow),
        "config": _camera_config(two, acquisition_type="continuous", segment_len=6),
        "steps": [{"op": "configure"},
                  {"op": "start", "record": True, "stop_after_rows": 20},
                  {"op": "close"}],
    }
    out["chunk-serial-gap"] = {
        "name": "chunk-serial-gap",
        "description": "Chunk data and SerialOn with a 3-frame drop: frame_id_abs, serial counter, "
                       "placeholders and a skip event.",
        "deadline_s": 90,
        "rig": _rig(two, **{two[0]: {"serial_data": "counter7"},
                            two[1]: {"serial_data": "counter7",
                                     "events": [{"kind": "drop", "frame": 5, "count": 3}]}}),
        "config": _camera_config(two, chunk_data=["FrameID", "SerialData"], line3="SerialOn"),
        "steps": [{"op": "configure"}, {"op": "start", "max_frames": 14, "record": True}, {"op": "close"}],
    }
    out["noconfig-2cam"] = {
        "name": "noconfig-2cam",
        "description": "No config file: configure_cameras(num_cams=2), cameras opened by index.",
        "deadline_s": 90,
        "rig": _rig(two),
        "num_cams": 2,
        "steps": [{"op": "configure"}, {"op": "start", "max_frames": 6, "record": True}, {"op": "close"}],
    }
    out["dead-camera"] = {
        "name": "dead-camera",
        "description": "-1002 mid-trial on one of two cameras: its grab thread ends, the aligner dies "
                       "(K6), and the unguarded teardown read raises out of start_acquisition (K32), "
                       "leaving the writer threads blocked.",
        "deadline_s": 60,
        "rig": _rig(two, **{two[1]: {"events": [{"kind": "disconnect", "frame": 6}]}}),
        "config": _camera_config(two),
        "steps": [{"op": "configure"},
                  {"op": "start", "max_frames": 20, "record": True, "continue_on_error": True},
                  {"op": "camera_status", "continue_on_error": True},
                  {"op": "close", "continue_on_error": True}],
    }
    out["dead-camera-raise-mode"] = {
        "name": "dead-camera-raise-mode",
        "description": "A handle killed while idle, with access checks that raise: status, start and "
                       "close all meet the dead camera.",
        "deadline_s": 60,
        "rig": _rig(two, **{two[1]: {"dead_mode": "raise"}}),
        "config": _camera_config(two),
        "steps": [{"op": "configure"}, {"op": "kill_camera", "serial": two[1]},
                  {"op": "camera_status"},
                  {"op": "start", "max_frames": 5, "record": False},
                  {"op": "close"}],
    }
    out["silent-camera-hang"] = {
        "name": "silent-camera-hang",
        "description": "One camera stops delivering frames: the max-frame trial never ends (hang-class).",
        "deadline_s": 8,
        "rig": _rig(two, **{two[1]: {"events": [{"kind": "silent", "frame": 5}]}}),
        "config": _camera_config(two),
        "steps": [{"op": "configure"}, {"op": "start", "max_frames": 12, "record": True}, {"op": "close"}],
    }
    out["camera-removed-between-enumerations"] = {
        "name": "camera-removed-between-enumerations",
        "description": "A camera removed after configure stays in a non-updating enumeration and is "
                       "absent from the next updating one; discover events carry the flags used.",
        "deadline_s": 60,
        "rig": _rig(two),
        "config": _camera_config(two),
        "steps": [{"op": "configure"},
                  {"op": "enumerate", "update_interfaces": False, "update_cameras": False},
                  {"op": "remove_camera", "serial": two[1]},
                  {"op": "enumerate", "update_interfaces": False, "update_cameras": False},
                  {"op": "enumerate"},
                  {"op": "camera_status"},
                  {"op": "close"}],
    }
    return out


def load_scenario_arg(arg: str) -> dict:
    from rust_acquisition.oracle import scenario_schema

    if arg.startswith("builtin:"):
        name = arg[len("builtin:"):]
        scenarios = builtin_scenarios()
        if name not in scenarios:
            raise SystemExit(f"no built-in scenario {name!r}; see `scenario_runner.py list`")
        scenario = scenarios[name]
        errors = scenario_schema.validate_scenario(scenario)
        if errors:
            raise SystemExit(f"built-in scenario {name} is invalid: {errors}")
        return scenario
    scenario = scenario_schema.load_scenario(arg)
    if "config_file" in scenario:
        scenario = dict(scenario)
        scenario["config_file"] = os.path.normpath(
            os.path.join(os.path.dirname(os.path.abspath(arg)), scenario["config_file"]))
    return scenario


# ======================================================================================
# Child process: runs the recorder
# ======================================================================================


class _Child:
    """State of one scenario run inside the subprocess."""

    def __init__(self, out_dir: str, oracle_dir: str):
        self.out_dir = out_dir
        self.oracle_dir = oracle_dir
        with open(os.path.join(out_dir, "scenario.json"), "r", encoding="utf-8") as f:
            self.scenario = json.load(f)
        self.lock = threading.RLock()
        self.statuses: list = []
        self.diagnostics: list = []
        self.steps: list = []
        self.trials: list = []
        self.current_step = -1
        self.current_trial = None
        self.outcome: dict = {"kind": "return"}
        self.written = False
        self.started = time.monotonic()

    # -- set-up -------------------------------------------------------------------------

    def setup(self) -> None:
        import faulthandler

        faulthandler.enable()
        import rust_acquisition.oracle.guards as guards
        from rust_acquisition.oracle import fake_pyspin, pixel_code, recording_clock
        from rust_acquisition.oracle import tracing_event, tracing_queue

        guards.verify()
        guards.install_fake_pyspin(fake_pyspin)
        self.guards = guards
        self.fake = fake_pyspin
        self.pixel_code = pixel_code
        self.tracing_event = tracing_event
        self.tracing_queue = tracing_queue

        # O first: `multi_camera` must resolve to the oracle tree, never to the working tree.
        sys.path.insert(0, self.oracle_dir)
        for name in [m for m in sys.modules if m == "multi_camera" or m.startswith("multi_camera.")]:
            del sys.modules[name]
        import PySpin  # noqa: F401  (the fake, from sys.modules)
        import simple_pyspin

        if getattr(sys.modules["PySpin"], "__mct_fake__", False) is not True:
            raise RuntimeError("PySpin is not the fake")
        import multi_camera.acquisition.flir_recording_api as fra
        import multi_camera.acquisition.diagnostics.system_monitor as sm

        for module, rel in ((fra, RECORDER_REL), (sm, MONITOR_REL)):
            expected = os.path.realpath(os.path.join(self.oracle_dir, rel))
            if os.path.realpath(module.__file__) != expected:
                raise RuntimeError(f"{module.__name__} was imported from {module.__file__}, not from O")
        self.fra = fra
        self.simple_pyspin = simple_pyspin

        with open(os.path.join(self.oracle_dir, "ORACLE_TREE.json"), "r", encoding="utf-8") as f:
            self.oracle_manifest = json.load(f)
        self.sites = tracing_queue.load_sites(fra.__file__)
        self.hub = tracing_queue.TraceHub()
        tracing_queue.install(fra, self.hub)
        self.asyncio_proxy = recording_clock.install(
            fra, self.hub, float(self.scenario.get("pure_wait_scale", 0.001)))
        self.hub.wrap_monitor(sm.SystemMonitor)

        self.fake.control.load_rig(self.scenario["rig"])
        self.fake.control.on_get_image = self.hub.on_get_image
        self._install_faults(self.scenario.get("faults", []))

    def _install_faults(self, faults: list) -> None:
        if not faults:
            return
        import builtins

        real_open = builtins.open
        counts = [0] * len(faults)

        def faulty_open(file, mode="r", *args, **kwargs):
            if isinstance(file, (str, os.PathLike)):
                path = os.fspath(file)
                for index, fault in enumerate(faults):
                    if path.endswith(fault["path_suffix"]) and fault.get("mode", "w") in mode:
                        counts[index] += 1
                        if counts[index] > int(fault.get("after_opens", 0)):
                            code = getattr(errno, fault["errno"])
                            raise OSError(code, os.strerror(code), path)
            return real_open(file, mode, *args, **kwargs)

        builtins.open = faulty_open
        self._real_open = real_open

    def open(self, *args, **kwargs):
        return getattr(self, "_real_open", open)(*args, **kwargs)

    # -- callbacks ----------------------------------------------------------------------

    def status_callback(self, status, progress=None) -> None:
        fire = []
        with self.lock:
            entry = {"step": self.current_step, "status": status}
            if progress is not None:
                entry["progress"] = progress
            self.statuses.append(entry)
            trial = self.current_trial
            if progress is not None and trial is not None:
                trial["rows_seen"] += 1
                fire = [a for a in trial["during"] if a.get("after_rows") == trial["rows_seen"]]
        for action in fire:
            self._during(action)

    def diagnostics_callback(self, envelope: dict) -> None:
        with self.lock:
            self.diagnostics.append({"step": self.current_step, "envelope": jsonable(envelope)})
        trace = self.hub.current
        if trace is not None:
            trace.on_diagnostic(envelope)

    def _frame_code(self, image):
        """A frame's identity from its pixel code: frame id, "placeholder", or None."""
        code = self.pixel_code.decode(image)
        if code is not None:
            return code.frame_id
        return "placeholder" if self.pixel_code.is_placeholder(image) else None

    def _during(self, action: dict) -> None:
        import asyncio

        op = action["op"]
        trial = self.current_trial
        if op == "stop":
            self.recorder.stop_acquisition()
        elif op == "kill_camera":
            self.fake.control.camera(action["serial"]).kill()
        elif op == "remove_camera":
            self.fake.control.camera(action["serial"]).remove()
        elif op == "restore_camera":
            self.fake.control.camera(action["serial"]).restore()
        elif op == "camera_status":
            # On its own thread, so it never blocks the aligner (it is a concurrent API call).
            def poll():
                try:
                    result = jsonable(asyncio.run(self.recorder.get_camera_status()))
                except Exception as exc:  # noqa: BLE001
                    result = {"raised": {"type": type(exc).__name__, "message": str(exc)}}
                with self.lock:
                    if trial is not None:
                        trial["during_results"].append({"op": op, "result": result})

            threading.Thread(target=poll, name="during_camera_status", daemon=True).start()
        with self.lock:
            if trial is not None:
                trial["during_fired"].append({k: v for k, v in action.items()})

    # -- steps --------------------------------------------------------------------------

    def run(self) -> None:
        fra = self.fra
        self.fake.control.oplog.phase = "construct"
        self.recorder = fra.FlirRecorder(status_callback=self.status_callback,
                                         diagnostics_callback=self.diagnostics_callback)
        self.tracing_event.install(self.recorder, self.hub)
        if "salt" in self.scenario:
            self.recorder.set_salt(self.scenario["salt"])
        for index, step in enumerate(self.scenario["steps"]):
            self.current_step = index
            record = {"step": index, "op": step["op"]}
            self.steps.append(record)
            self.fake.control.oplog.phase = f"{step['op']}#{index}"
            try:
                record["returned"] = jsonable(getattr(self, "step_" + step["op"])(step, record))
            except Exception as exc:  # noqa: BLE001 - the outcome records what the oracle raised
                record["raised"] = {"type": type(exc).__name__, "message": str(exc),
                                    "traceback": traceback.format_exc().splitlines()[-12:]}
                if self.outcome["kind"] == "return":
                    self.outcome = {"kind": "raise", "step": index, "op": step["op"],
                                    "exception": {"type": type(exc).__name__, "message": str(exc)}}
                if not step.get("continue_on_error", False):
                    break
        self.current_step = len(self.scenario["steps"])

    def step_configure(self, step, record):
        import asyncio
        import yaml

        if "excluded_serials" in step:
            self.recorder.set_excluded_serials(set(step["excluded_serials"]))
        scenario = self.scenario
        config_file = None
        if not step.get("no_config", False):
            if "config" in scenario:
                config_file = os.path.join(self.out_dir, "config.yaml")
                config = dict(scenario["config"])
                if "camera-info" in config:  # JSON turned the integer serial keys into strings
                    config["camera-info"] = {int(k): v for k, v in config["camera-info"].items()}
                with self.open(config_file, "w", encoding="utf-8") as f:
                    yaml.safe_dump(config, f, sort_keys=False)
            elif "config_file" in scenario:
                config_file = scenario["config_file"]
        kwargs = {"trigger": step.get("trigger", True)}
        if config_file is not None:
            kwargs["config_file"] = config_file
        else:
            kwargs["num_cams"] = scenario.get("num_cams")
        before = len(self.asyncio_proxy.requested)
        asyncio.run(self.recorder.configure_cameras(**kwargs))
        record["waits_requested_s"] = list(self.asyncio_proxy.requested[before:])
        return None

    def _begin_trial(self, step, record, recording: bool) -> dict:
        index = len(self.trials)
        meta = {
            "oracle_base_commit": self.oracle_manifest["base_commit"],
            "o_sha256": self.sites.o_sha256,
            "trial": str(index),
        }
        for patch in self.oracle_manifest["patches"]:
            meta[f"patch:{patch['name']}"] = patch["sha256"]
        trace = self.tracing_queue.TraceRecorder(self.sites, self.recorder,
                                                 scenario=self.scenario["name"], meta=meta)
        trial = {
            "trial": index, "step": record["step"], "op": step["op"], "recording": recording,
            "rows_seen": 0, "during": [], "during_fired": [], "during_results": [],
            "image_queue_frames": {}, "preview": [], "trace": trace,
        }
        if "stop_after_rows" in step:
            trial["during"].append({"after_rows": step["stop_after_rows"], "op": "stop"})
        if "stop_after_s" in step:
            trial["during"].append({"after_s": step["stop_after_s"], "op": "stop"})
        trial["during"].extend(step.get("during", []))

        def observe(serial, item):
            trial["image_queue_frames"].setdefault(serial, []).append(self._frame_code(item["im"]))

        trace.image_observer = observe
        with self.lock:
            self.trials.append(trial)
            self.current_trial = trial
        self.hub.current = trace
        trial["timers"] = []
        for action in trial["during"]:
            if "after_s" in action:
                timer = threading.Timer(float(action["after_s"]), self._during, args=(action,))
                timer.daemon = True
                trial["timers"].append(timer)
        return trial

    def _end_trial(self, trial: dict) -> None:
        for timer in trial.pop("timers", []):
            timer.cancel()
        self.hub.current = None
        with self.lock:
            self.current_trial = None
        trace = trial.pop("trace")
        rec = self.recorder
        trial["cam_serials"] = list(getattr(rec, "cam_serials", []))
        trial["camera_error_counters"] = jsonable(getattr(rec, "camera_error_counters", {}))
        trial["timespread_alerts"] = jsonable(getattr(rec, "_timespread_alerts", {}))
        trial["unknown_sites"] = trace.unknown_sites
        trial["trace_file"] = None
        try:
            data = trace.finalize()
        except Exception as exc:  # noqa: BLE001
            trial["trace_error"] = f"{type(exc).__name__}: {exc}"
            return
        if not data["cam_serials"]:
            trial["trace_error"] = "no trace: the trial ended before cam_serials was set"
            return
        from rust_acquisition.oracle import scenario_schema

        problems = scenario_schema.validate(data, self.sites.schema)
        problems += self.tracing_queue.check_invariants(data)
        trial["trace_problems"] = problems
        trial["trace_events"] = len(data["events"])
        name = f"trace_{trial['trial']}.json"
        with self.open(os.path.join(self.out_dir, name), "w", encoding="utf-8") as f:
            json.dump(data, f, separators=(",", ":"))
            f.write("\n")
        trial["trace_file"] = name

    def step_start(self, step, record):
        recording = step.get("record", True)
        path = None
        if recording:
            rec_dir = os.path.join(self.out_dir, step.get("recording_dir", "rec"))
            if "recording_dir" not in step:
                os.makedirs(rec_dir, exist_ok=True)
            name = step.get("recording_name", f"trial{len(self.trials)}_20260101_120000")
            path = os.path.join(rec_dir, name)
        nic = step.get("nic_interface", "lo")
        nic = {"auto": None, "none": None}.get(nic, nic)
        trial = self._begin_trial(step, record, recording)
        record["trial"] = trial["trial"]
        trial["recording_path"] = path

        def preview(images):
            entry = None if images is None else [[serial, self._frame_code(im)] for im, _conv, serial in images]
            trial["preview"].append(entry)

        kwargs = dict(
            recording_path=path,
            preview_callback=preview if step.get("preview", False) else None,
            max_frames=step.get("max_frames", 20),
            diagnostics_level=step.get("diagnostics_level", 1),
            timespread_alert_threshold_ms=step.get("timespread_alert_threshold_ms", 5.0),
            sync_timeout_s=step.get("sync_timeout_s", 5.0),
            nic_interface=nic,
            frame_skip_recovery=step.get("frame_skip_recovery", True),
        )
        for timer in trial["timers"]:
            timer.start()
        try:
            records = self.recorder.start_acquisition(**kwargs)
            trial["records"] = jsonable(records)
        finally:
            self._end_trial(trial)
        return {"records": trial["records"]}

    def step_validate_sync(self, step, record):
        trial = self._begin_trial(step, record, recording=False)
        record["trial"] = trial["trial"]
        trial["recording_path"] = None
        try:
            result = self.recorder.validate_sync(
                n_frames=step.get("n_frames", 100),
                timespread_threshold_ms=step.get("timespread_threshold_ms", 5.0))
        finally:
            self._end_trial(trial)
        return result

    def step_stop(self, step, record):
        self.recorder.stop_acquisition()

    def step_camera_status(self, step, record):
        import asyncio

        return asyncio.run(self.recorder.get_camera_status())

    def step_restore_defaults(self, step, record):
        self.recorder.restore_camera_defaults(step["serial"])

    def step_reset_cameras(self, step, record):
        import asyncio

        before = len(self.asyncio_proxy.requested)
        asyncio.run(self.recorder.reset_cameras())
        record["waits_requested_s"] = list(self.asyncio_proxy.requested[before:])

    def step_force_ip(self, step, record):
        return self.recorder.force_camera_ip(
            step["mac"], ip=step.get("ip"), mask=step.get("mask"),
            gateway=step.get("gateway", "0.0.0.0"), settle_seconds=step.get("settle_seconds", 0.05))

    def step_set_salt(self, step, record):
        self.recorder.set_salt(step["salt"])

    def step_close(self, step, record):
        self.recorder.close()

    def step_reset(self, step, record):
        self.recorder.reset()

    def step_enumerate(self, step, record):
        system = self.fake.System.GetInstance()
        cameras = system.GetCameras(step.get("update_interfaces", True), step.get("update_cameras", True))
        serials = []
        for index in range(cameras.GetSize()):
            # The handle's own id: readable even for a camera that has since been unplugged.
            serials.append(cameras.GetByIndex(index).GetUniqueID())
        cameras.Clear()
        system.ReleaseInstance()
        return {"serials": serials}

    def step_remove_camera(self, step, record):
        self.fake.control.camera(step["serial"]).remove()

    def step_restore_camera(self, step, record):
        self.fake.control.camera(step["serial"]).restore()

    def step_kill_camera(self, step, record):
        self.fake.control.camera(step["serial"]).kill()

    def step_sleep(self, step, record):
        time.sleep(float(step["seconds"]))

    # -- results ------------------------------------------------------------------------

    def thread_report(self) -> list:
        """Every live thread with its innermost recorder frame (or its top frame)."""
        frames = sys._current_frames()
        recorder_file = os.path.realpath(self.fra.__file__) if hasattr(self, "fra") else None
        report = []
        for thread in threading.enumerate():
            frame = frames.get(thread.ident)
            top = None
            site = None
            function = None
            stack = []
            while frame is not None:
                code = frame.f_code
                stack.append(f"{os.path.basename(code.co_filename)}:{frame.f_lineno} {code.co_name}")
                if top is None:
                    top = stack[-1]
                if site is None and recorder_file and os.path.realpath(code.co_filename) == recorder_file:
                    site = site_text(frame.f_lineno)
                    function = code.co_name
                    o_line = frame.f_lineno
                frame = frame.f_back
            entry = {"name": thread.name, "daemon": thread.daemon,
                     "main": thread is threading.main_thread(),
                     "site": site or top, "top": top, "stack": stack[:12]}
            if site is not None:
                entry["function"] = function
                entry["o_line"] = o_line
            report.append(entry)
        return report

    def write_result(self) -> None:
        with self.lock:
            if self.written:
                return
            self.written = True
            trials = []
            for trial in self.trials:
                trials.append({k: jsonable(v) for k, v in trial.items() if k not in ("trace", "timers")})
            oplog = self.fake.control.oplog.snapshot() if hasattr(self, "fake") else []
            result = {
                "schema": "mct-oracle-scenario-result",
                "version": 1,
                "scenario": self.scenario["name"],
                "outcome": self.outcome,
                "steps": self.steps,
                "statuses": list(self.statuses),
                "diagnostics": list(self.diagnostics),
                "trials": trials,
                "node_ops": oplog,
                "camera_stats": self.fake.control.stats() if hasattr(self, "fake") else {},
                "guards": jsonable(self.guards.status()) if hasattr(self, "guards") else {},
                "guard_violations": self.guards.violation_count() if hasattr(self, "guards") else None,
                "elapsed_s": round(time.monotonic() - self.started, 3),
            }
            tmp = os.path.join(self.out_dir, "result.json.tmp")
            with self.open(tmp, "w", encoding="utf-8") as f:
                json.dump(result, f, separators=(",", ":"))
                f.write("\n")
            os.replace(tmp, os.path.join(self.out_dir, "result.json"))

    def hang(self, site: str, reason: str) -> None:
        """Record a hang outcome with all thread stacks, then leave without unwinding."""
        import faulthandler

        try:
            with self.open(os.path.join(self.out_dir, "hang_traceback.txt"), "w") as f:
                faulthandler.dump_traceback(file=f, all_threads=True)
        except Exception:  # noqa: BLE001
            pass
        threads = self.thread_report()
        main = next((t for t in threads if t["main"]), None)
        blocked = self.outcome if self.outcome["kind"] != "return" else None
        self.outcome = {
            "kind": "hang",
            "reason": reason,
            "site": site if site else (main["site"] if main else None),
            "step": self.current_step,
            "threads": [{"name": t["name"], "site": t["site"], "daemon": t["daemon"],
                         **({"function": t["function"]} if "function" in t else {}),
                         "stack": t["stack"]} for t in threads if t["name"] != "scenario_watchdog"],
        }
        if blocked is not None:
            self.outcome["before_hang"] = blocked
        for step in self.steps:
            if "returned" not in step and "raised" not in step:
                step["blocked"] = True
        self.write_result()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(HANG_EXIT)

    def watchdog(self, deadline_s: float) -> None:
        def run():
            time.sleep(deadline_s)
            self.hang("", f"deadline of {deadline_s:g} s expired")

        threading.Thread(target=run, name="scenario_watchdog", daemon=True).start()


def child_main(out_dir: str, oracle_dir: str) -> int:
    import rust_acquisition.oracle.guards  # noqa: F401  (plan 9.0: before anything else)

    child = _Child(out_dir, oracle_dir)
    child.watchdog(float(child.scenario.get("deadline_s", DEFAULT_DEADLINE_S)))
    try:
        child.setup()
        child.run()
    except BaseException as exc:  # noqa: BLE001 - harness failure, not an oracle outcome
        child.outcome = {"kind": "harness_error", "exception": {"type": type(exc).__name__, "message": str(exc)},
                         "traceback": traceback.format_exc().splitlines()}
        child.write_result()
        sys.stdout.flush()
        os._exit(2)

    # K32: non-daemon threads the recorder left blocked keep the interpreter alive for ever.
    limit = time.monotonic() + EXIT_GRACE_S
    while time.monotonic() < limit:
        if not [t for t in threading.enumerate()
                if t is not threading.main_thread() and not t.daemon and t.is_alive()]:
            break
        time.sleep(0.05)
    else:
        child.hang("process-exit", "all steps finished but non-daemon threads are still blocked")
    child.write_result()
    return 0


# ======================================================================================
# Parent: deadline, post-processing, manifest
# ======================================================================================


def verify_oracle(oracle_dir: str) -> dict:
    """Refuse anything that is not an intact O; return its ``ORACLE_TREE.json``."""
    proc = subprocess.run(["bash", MAKE_ORACLE, "--verify", oracle_dir], capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"scenario_runner: {oracle_dir} is not the oracle tree O; refusing to run.\n"
                         f"{proc.stderr.strip()}")
    with open(os.path.join(oracle_dir, "ORACLE_TREE.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def decode_video(path: str) -> dict:
    """Decode a video and read every frame's pixel code."""
    import cv2

    from rust_acquisition.oracle import pixel_code

    capture = cv2.VideoCapture(path)
    sequence = []
    try:
        reported = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            code = pixel_code.decode(frame)
            if code is not None:
                sequence.append(code.frame_id)
            else:
                sequence.append("placeholder" if pixel_code.is_placeholder(frame) else None)
    finally:
        capture.release()
    return {"frames": len(sequence), "container_frame_count": reported, "fps": fps, "sequence": sequence}


def _multiset(items: list) -> list:
    return sorted(json.dumps(item, sort_keys=True) for item in items)


E1I_ROW_KEYS = ["timestamps", "frame_id", "frame_id_abs", "chunk_serial_data", "serial_msg"]
E1I_CONFIG_KEYS = ["serials", "camera_config_hash", "camera_info", "meta_info", "system_info",
                   "exposure_times", "frame_rates_requested", "frame_rates_binning", "diagnostics_version"]


def e1i_projection(result: dict) -> dict:
    """The interleaving-independent part of a result (plan Appendix A.4, "E1-I").

    Row arrays and the per-camera video frame-sequence model are included only
    for trials that no stop raced (the row count under a stop is E1-R).  Paths
    are reduced to base names; node-op entries lose ``seq`` and ``thread``.
    """
    projection: dict = {"scenario": result["scenario"], "outcome_kind": result["outcome"]["kind"]}
    projection["statuses"] = [s["status"] for s in result["statuses"] if "progress" not in s]
    projection["diagnostics"] = _multiset([d["envelope"] for d in result["diagnostics"]])
    serials = sorted({e["scope"][4:] for e in result["node_ops"] if e["scope"].startswith("cam:")})
    projection["node_ops"] = {
        serial: [{k: v for k, v in e.items() if k not in ("seq", "thread")}
                 for e in result["node_ops"] if e["scope"] == f"cam:{serial}" and e["part"] != "grab"]
        for serial in serials
    }
    projection["trials"] = []
    for trial in result["trials"]:
        stopped = bool(trial.get("during_fired")) or trial.get("op") != "start"
        entry: dict = {"trial": trial["trial"], "cam_serials": trial.get("cam_serials", []),
                       "stop_raced": stopped}
        files = []
        sidecars = trial.get("sidecars", {})
        for name in sorted(sidecars):
            data = sidecars[name]
            item: dict = {"file": name}
            for key in E1I_CONFIG_KEYS:
                if key in data:
                    item[key] = data[key]
            if not stopped:
                for key in E1I_ROW_KEYS:
                    if key in data:
                        item[key] = data[key]
            for key in ("frame_skip_events", "ptp_jump_events"):
                per_camera: dict = {}
                for event in data.get(key, []):
                    per_camera.setdefault(event["camera_serial"], []).append(event)
                if not stopped:
                    item[key] = {serial: _multiset(events) for serial, events in sorted(per_camera.items())}
            item["camera_stream_stats_keys"] = {
                serial: sorted(stats) for serial, stats in sorted(data.get("camera_stream_stats", {}).items())}
            files.append(item)
        entry["files"] = files
        if sidecars and not stopped:
            final = sidecars[sorted(sidecars)[-1]]
            entry["camera_error_summary"] = final.get("camera_error_summary")
        records = trial.get("records") or []
        entry["records"] = [{"filename": os.path.basename(r["filename"])} for r in records]
        if records and not stopped:
            entry["records"][-1]["frame_skip_count"] = records[-1]["frame_skip_count"]
        if not stopped:
            entry["video_frames"] = {name: video["sequence"]
                                     for name, video in sorted(trial.get("videos", {}).items())}
            entry["image_queue_frames"] = trial.get("image_queue_frames", {})
        projection["trials"].append(entry)
    return projection


def _library_versions() -> dict:
    versions = {"python": sys.version.split()[0]}
    for module in ("numpy", "cv2", "yaml", "pandas", "pydantic", "tqdm"):
        try:
            versions[module] = __import__(module).__version__
        except Exception as exc:  # noqa: BLE001
            versions[module] = f"unavailable: {exc}"
    try:
        from importlib import metadata

        for dist in ("simple-pyspin", "spinnaker-python"):
            try:
                versions[dist] = metadata.version(dist)
            except metadata.PackageNotFoundError:
                versions[dist] = "not installed"
    except Exception:  # noqa: BLE001
        pass
    try:
        import cv2

        for line in cv2.getBuildInformation().splitlines():
            if line.strip().startswith(("avcodec:", "avformat:")):
                key, value = line.strip().split(":", 1)
                versions[f"cv2.ffmpeg.{key}"] = value.split()[-1].strip("()") if value.split() else ""
    except Exception:  # noqa: BLE001
        pass
    return versions


def build_manifest(scenario: dict, oracle: dict, oracle_dir: str, argv: list, result: dict) -> dict:
    nodemaps = {}
    models = {scenario["rig"].get("nodemap", "synthetic_bfs")}
    models.update(c.get("model", scenario["rig"].get("nodemap", "synthetic_bfs"))
                  for c in scenario["rig"].get("cameras", []))
    for model in sorted(models):
        path = os.path.join(FIXTURES, "nodemap", f"{model}.json")
        with open(path, "r", encoding="utf-8") as f:
            provenance = json.load(f).get("provenance")
        nodemaps[model] = {"sha256": sha256_file(path), "provenance": provenance}
    provisional = ["D11 not provided: library versions are this container's, not production's"]
    if any(n["provenance"] == "synthetic" for n in nodemaps.values()):
        provisional.append("synthetic nodemap fixture: provisional until WP54 (D7) supplies a real dump")
    return {
        "schema": "mct-fixture-manifest",
        "version": 1,
        "generator": "rust_acquisition/oracle/scenario_runner.py",
        "arguments": argv,
        "scenario": scenario["name"],
        "scenario_sha256": hashlib.sha256(
            json.dumps(scenario, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "equivalence_level": "E1-I (rerun-stable projection: e1i.json); E1-R (recorded once: traces, "
                             "sidecars, records)",
        "oracle": {
            "base_commit": oracle["base_commit"],
            "patches": [{"name": p["name"], "sha256": p["sha256"]} for p in oracle["patches"]],
            "sources": {
                RECORDER_REL: sha256_file(os.path.join(oracle_dir, RECORDER_REL)),
                MONITOR_REL: sha256_file(os.path.join(oracle_dir, MONITOR_REL)),
            },
        },
        "harness_sources": {
            name: sha256_file(os.path.join(HERE, name))
            for name in ("fake_pyspin.py", "pixel_code.py", "tracing_queue.py", "tracing_event.py",
                         "recording_clock.py", "scenario_runner.py", "scenario_schema.py")
        },
        "fixtures": {
            "nodemap": nodemaps,
            "pyspin_surface.json": sha256_file(os.path.join(FIXTURES, "pyspin_surface.json")),
            "trace_schema.json": sha256_file(os.path.join(FIXTURES, "trace_schema.json")),
        },
        "library_versions": _library_versions(),
        "guards": result.get("guards", {}),
        "guard_violations": result.get("guard_violations"),
        "quirk_decisions": {"K1": "fixed in O (patch 0001)", "K31": "fixed in O (patch 0002)"},
        "provisional": provisional,
    }


def run_scenario(scenario: dict, oracle_dir: str, out_dir: str, keep_media: bool = False,
                 argv: list = None) -> dict:
    """Run one scenario in a subprocess and post-process its output.  Returns the result dict."""
    from rust_acquisition.oracle import scenario_schema

    errors = scenario_schema.validate_scenario(scenario)
    if errors:
        raise SystemExit("invalid scenario:\n  " + "\n  ".join(errors))
    oracle_dir = os.path.realpath(oracle_dir)
    oracle = verify_oracle(oracle_dir)
    out_dir = os.path.realpath(out_dir)
    if os.path.isdir(out_dir) and os.listdir(out_dir):
        raise SystemExit(f"scenario_runner: output directory {out_dir} is not empty")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "scenario.json"), "w", encoding="utf-8") as f:
        json.dump(scenario, f, indent=1)
        f.write("\n")

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([REPO_ROOT] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p])
    env["MCT_NO_HW"] = "1"
    env["MCT_DATAJOINT"] = "off"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    deadline = float(scenario.get("deadline_s", DEFAULT_DEADLINE_S))
    stdout_path = os.path.join(out_dir, "stdout.log")
    with open(stdout_path, "wb") as log:
        proc = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), "--child", out_dir, "--oracle", oracle_dir],
            cwd=out_dir, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        killed = False
        try:
            proc.wait(timeout=deadline + PARENT_GRACE_S)
        except subprocess.TimeoutExpired:
            killed = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()

    with open(stdout_path, "r", encoding="utf-8", errors="replace") as f:
        stdout_tail = f.read().splitlines()[-40:]
    result_path = os.path.join(out_dir, "result.json")
    if os.path.exists(result_path):
        with open(result_path, "r", encoding="utf-8") as f:
            result = json.load(f)
    else:
        result = {"schema": "mct-oracle-scenario-result", "version": 1, "scenario": scenario["name"],
                  "steps": [], "statuses": [], "diagnostics": [], "trials": [], "node_ops": [],
                  "outcome": {"kind": "hang" if killed else "harness_error",
                              "reason": "the child wrote no result" + (" and was killed" if killed else ""),
                              "site": None, "threads": []}}
    result["exit_code"] = proc.returncode
    result["stdout_tail"] = stdout_tail

    files_written = []
    for root, _dirs, files in os.walk(out_dir):
        for name in sorted(files):
            rel = os.path.relpath(os.path.join(root, name), out_dir)
            if rel.split(os.sep)[0] not in ("result.json", "stdout.log", "scenario.json", "config.yaml",
                                            "hang_traceback.txt") and not rel.startswith("trace_"):
                files_written.append({"path": rel, "bytes": os.path.getsize(os.path.join(root, name))})
    files_written.sort(key=lambda item: item["path"])
    result["files_written"] = files_written

    # Sidecars and videos per trial, matched by the trial's recording base name.
    for trial in result["trials"]:
        trial["sidecars"], trial["videos"] = {}, {}
        base = trial.get("recording_path")
        if not base:
            continue
        rec_dir, root_name = os.path.dirname(base), os.path.basename(base).rsplit("_", 2)[0]
        if not os.path.isdir(rec_dir):
            continue
        for name in sorted(os.listdir(rec_dir)):
            if not name.startswith(root_name + "_"):
                continue
            path = os.path.join(rec_dir, name)
            if name.endswith(".json"):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        trial["sidecars"][name] = json.load(f)
                except ValueError as exc:
                    trial["sidecars"][name] = {"_unreadable": str(exc)}
            elif name.endswith(".mp4"):
                trial["videos"][name] = decode_video(path)
                if not keep_media:
                    os.remove(path)

    result["per_camera_node_ops"] = {}
    for entry in result["node_ops"]:
        if entry["scope"].startswith("cam:"):
            result["per_camera_node_ops"].setdefault(entry["scope"][4:], []).append(entry)

    if result["outcome"]["kind"] == "hang":
        result["outcome"].update(
            files_written=[item["path"] for item in files_written],
            statuses=[s["status"] for s in result["statuses"] if "progress" not in s],
            diagnostics=[d["envelope"].get("code") for d in result["diagnostics"]],
            stdout_tail=stdout_tail[-15:],
        )

    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, separators=(",", ":"))
        f.write("\n")
    with open(os.path.join(out_dir, "e1i.json"), "w", encoding="utf-8") as f:
        json.dump(e1i_projection(result), f, indent=1, sort_keys=True)
        f.write("\n")
    manifest = build_manifest(scenario, oracle, oracle_dir, argv or sys.argv[1:], result)
    with open(os.path.join(out_dir, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
        f.write("\n")
    return result


def build_oracle(dest: str) -> str:
    proc = subprocess.run(["bash", MAKE_ORACLE, dest], capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"make_oracle_tree.sh failed ({proc.returncode}):\n{proc.stderr}")
    return dest


# ======================================================================================
# Self-test (WP02 acceptance)
# ======================================================================================


class _Suite:
    def __init__(self, only: str = ""):
        self.only = only
        self.passed: list = []
        self.failed: list = []

    def check(self, name: str, fn) -> None:
        if self.only and self.only not in name:
            return
        started = time.monotonic()
        try:
            detail = fn()
        except AssertionError as exc:
            self.failed.append(name)
            print(f"FAIL  {name}: {exc}", flush=True)
            return
        except Exception as exc:  # noqa: BLE001
            self.failed.append(name)
            print(f"ERROR {name}: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
            return
        self.passed.append(name)
        print(f"ok    {name} ({time.monotonic() - started:.1f}s){': ' + detail if detail else ''}", flush=True)


def _run_builtin(name: str, oracle_dir: str, work: str, tag: str = "") -> tuple:
    out = os.path.join(work, name + tag)
    if os.path.isdir(out):
        shutil.rmtree(out)
    result = run_scenario(builtin_scenarios()[name], oracle_dir, out, argv=["selftest", name])
    return result, out


def _assert_traces(result: dict, out: str) -> int:
    from rust_acquisition.oracle import scenario_schema, tracing_queue

    schema = tracing_queue.load_schema()
    events = 0
    for trial in result["trials"]:
        assert trial.get("trace_file"), f"trial {trial['trial']}: no trace ({trial.get('trace_error')})"
        assert trial["trace_problems"] == [], f"trace problems: {trial['trace_problems'][:5]}"
        assert trial["unknown_sites"] == [], f"calls from unknown lines: {trial['unknown_sites'][:5]}"
        with open(os.path.join(out, trial["trace_file"]), "r", encoding="utf-8") as f:
            data = json.load(f)
        # Validate again, independently, from the file as written.
        problems = scenario_schema.validate(data, schema) + tracing_queue.check_invariants(data)
        assert problems == [], f"{trial['trace_file']}: {problems[:5]}"
        assert data["producer"] == "python-oracle" and data["buffer_mode"] == "parity"
        assert data["meta"]["patch:0001-first-segment-dropped-frame.patch"]
        assert data["meta"]["patch:0002-stale-stop-latch.patch"]
        events += len(data["events"])
    return events


def _assert_manifest(out: str) -> None:
    with open(os.path.join(out, "MANIFEST.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    sums = {}
    with open(os.path.join(HERE, "patches", "SHA256SUMS"), "r", encoding="utf-8") as f:
        for line in f:
            digest, name = line.split()
            sums[name] = digest
    recorded = {p["name"]: p["sha256"] for p in manifest["oracle"]["patches"]}
    assert recorded == sums and len(recorded) == 2, f"MANIFEST patch hashes {recorded} != {sums}"
    assert manifest["oracle"]["base_commit"].startswith("4e91529")
    assert manifest["guard_violations"] == 0, "guard violations recorded"
    assert manifest["fixtures"]["nodemap"]["synthetic_bfs"]["provenance"] == "synthetic"


def _video_counts(trial: dict) -> dict:
    counts: dict = {}
    for name, video in trial["videos"].items():
        serial = name.split(".")[-2]
        counts[serial] = counts.get(serial, 0) + video["frames"]
    return counts


def selftest(oracle_dir: str, work: str, only: str = "") -> int:
    from rust_acquisition.oracle import fake_pyspin, pixel_code, pyspin_surface, scenario_schema

    suite = _Suite(only)
    scenarios = builtin_scenarios()

    # -- oracle tree ---------------------------------------------------------------------
    def oracle_tree():
        manifest = verify_oracle(oracle_dir)
        assert [p["name"] for p in manifest["patches"]] == [
            "0001-first-segment-dropped-frame.patch", "0002-stale-stop-latch.patch"]
        source = open(os.path.join(oracle_dir, RECORDER_REL), encoding="utf-8").read()
        assert "def _open_video_writer(" in source, "patch 0001 is not applied"
        assert "self.stop_frame_set.clear()\n        self.stop_recording.clear()\n\n        self.set_status(\"Recording\")" in source, \
            "patch 0002 is not applied"
        return f"base {manifest['base_commit'][:7]} + 2 patches"

    def oracle_refusals():
        patches = os.path.join(HERE, "patches")
        # (a) a patch that no longer matches SHA256SUMS
        bad = os.path.join(work, "patches-bad-sum")
        shutil.rmtree(bad, ignore_errors=True)
        shutil.copytree(patches, bad)
        with open(os.path.join(bad, "0002-stale-stop-latch.patch"), "a") as f:
            f.write("\n")
        dest = os.path.join(work, "O-bad-sum")
        shutil.rmtree(dest, ignore_errors=True)
        proc = subprocess.run(["bash", MAKE_ORACLE, dest], env=dict(os.environ, MCT_ORACLE_PATCH_DIR=bad),
                              capture_output=True, text=True)
        assert proc.returncode == 3 and not os.path.exists(os.path.join(dest, "ORACLE_TREE.json")), \
            f"checksum mismatch not refused: rc={proc.returncode} {proc.stderr}"
        # (b) a patch that matches its checksum but does not apply
        bad2 = os.path.join(work, "patches-no-apply")
        shutil.rmtree(bad2, ignore_errors=True)
        shutil.copytree(patches, bad2)
        target = os.path.join(bad2, "0001-first-segment-dropped-frame.patch")
        text = open(target, encoding="utf-8").read()
        # Change one context line, so the hunk no longer matches the base commit.
        context = "\n def write_image_queue(\n"
        assert context in text
        with open(target, "w", encoding="utf-8") as f:
            f.write(text.replace(context, "\n def write_image_queue_renamed(\n", 1))
        with open(os.path.join(bad2, "SHA256SUMS"), "w") as f:
            for name in sorted(n for n in os.listdir(bad2) if n.endswith(".patch")):
                f.write(f"{sha256_file(os.path.join(bad2, name))}  {name}\n")
        dest2 = os.path.join(work, "O-no-apply")
        shutil.rmtree(dest2, ignore_errors=True)
        proc = subprocess.run(["bash", MAKE_ORACLE, dest2], env=dict(os.environ, MCT_ORACLE_PATCH_DIR=bad2),
                              capture_output=True, text=True)
        assert proc.returncode == 4 and not os.path.exists(dest2), \
            f"non-applying patch not refused: rc={proc.returncode} {proc.stderr}"
        # (c) the unpatched tree is never accepted as the oracle
        plain = os.path.join(work, "unpatched-4e91529")
        shutil.rmtree(plain, ignore_errors=True)
        os.makedirs(plain)
        archive = subprocess.run(["git", "-C", REPO_ROOT, "archive", "--format=tar", "4e91529", "multi_camera"],
                                 capture_output=True, check=True)
        subprocess.run(["tar", "-x", "-C", plain], input=archive.stdout, check=True)
        try:
            run_scenario(scenarios["clean-1cam"], plain, os.path.join(work, "unpatched-run"))
        except SystemExit as exc:
            assert "not the oracle tree O" in str(exc)
        else:
            raise AssertionError("the unpatched tree was accepted as the oracle")
        # ... even with a forged manifest copied in
        shutil.copy(os.path.join(oracle_dir, "ORACLE_TREE.json"), plain)
        try:
            run_scenario(scenarios["clean-1cam"], plain, os.path.join(work, "unpatched-run2"))
        except SystemExit as exc:
            assert "not the oracle tree O" in str(exc)
        else:
            raise AssertionError("the unpatched tree with a copied manifest was accepted")
        for path in (bad, bad2, dest, plain):
            shutil.rmtree(path, ignore_errors=True)
        return "bad checksum -> 3, non-applying -> 4, unpatched tree refused twice"

    suite.check("oracle-tree: O verifies and both fixes are applied", oracle_tree)
    suite.check("oracle-tree: refusals", oracle_refusals)

    # -- static pieces -------------------------------------------------------------------
    def surface():
        assert "PySpin" not in sys.modules and "_PySpin" not in sys.modules, "PySpin was imported"
        text = pyspin_surface.render(pyspin_surface.build_surface(pyspin_surface.DEFAULT_PYSPIN))
        assert text == open(pyspin_surface.FIXTURE, encoding="utf-8").read(), "pyspin_surface.json is stale"
        data = json.loads(text)
        assert "GetValue" not in data["pointer_classes"]["CEnumerationPtr"]["capabilities"]
        defaults = data["discovery_defaults"]
        assert defaults["System"]["GetCameras"]["params"] == [
            {"name": "updateInterfaces", "default": True}, {"name": "updateCameras", "default": True}]
        assert defaults["InterfacePtr"]["GetCameras"]["params"] == [{"name": "updateCameras", "default": True}]
        problems = fake_pyspin.verify_surface()
        assert problems == [], problems
        assert "PySpin" not in sys.modules and "_PySpin" not in sys.modules, "PySpin was imported"
        return f"{len(data['pointer_classes'])} pointer classes, fake matches"

    def nodemap():
        fixture = fake_pyspin.load_nodemap_fixture("synthetic_bfs")
        assert fixture["provenance"] == "synthetic"
        names = [n["name"] for n in fixture["maps"]["camera"]["nodes"]]
        assert "StreamDroppedFrameCount" not in names and "TransferQueueOverflowCount" in names
        return f"{len(names)} camera nodes"

    def pixel():
        import cv2
        import numpy as np

        raw = np.full((96, 128), 100, dtype=np.uint8)
        assert pixel_code.stamp(raw, "24000007", 4321)
        want = (24000007, 4321)
        assert tuple(pixel_code.decode(cv2.cvtColor(raw, cv2.COLOR_BAYER_RG2RGB))) == want
        path = os.path.join(work, "pixel.mp4")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (128, 96), isColor=True)
        for frame_id in range(1, 9):
            raw = np.full((96, 128), 64 + frame_id, dtype=np.uint8)
            pixel_code.stamp(raw, "24000007", frame_id)
            writer.write(cv2.cvtColor(raw, cv2.COLOR_BAYER_RG2RGB))
        writer.write(np.zeros((96, 128, 3), dtype=np.uint8))
        writer.release()
        decoded = decode_video(path)["sequence"]
        os.remove(path)
        assert decoded == list(range(1, 9)) + ["placeholder"], decoded
        return "survives debayer and mp4v"

    def schema_docs():
        for name, scenario in scenarios.items():
            assert scenario_schema.validate_scenario(scenario) == [], name
        doc = scenario_schema.render_doc()
        for word in ("rig.cameras[]", "`drop`", "`start`", "`during[]`", "faults"):
            assert word in doc, word
        bad = copy.deepcopy(scenarios["clean-1cam"])
        bad["rig"]["cameras"][0]["events"] = [{"kind": "explode", "frame": 1}]
        bad["steps"].append({"op": "start", "max_framez": 3})
        assert len(scenario_schema.validate_scenario(bad)) >= 2
        return f"{len(scenarios)} built-in scenarios valid, reference is {len(doc.splitlines())} lines"

    suite.check("pyspin_surface: text parse, fixture current, fake matches", surface)
    suite.check("nodemap fixture: provenance synthetic", nodemap)
    suite.check("pixel_code: (serial, frame_id) round trip", pixel)
    suite.check("scenario schema: built-ins valid, reference generated, bad input rejected", schema_docs)

    # -- configure -> start -> stop on 1, 2, 4, 12 cameras -----------------------------------
    def clean(n: int):
        def run():
            name = f"clean-{n}cam"
            result, out = _run_builtin(name, oracle_dir, work)
            assert result["outcome"]["kind"] == "return", result["outcome"]
            assert result["exit_code"] == 0
            serials = sorted(_serials(n))
            trial = result["trials"][0]
            assert trial["cam_serials"] == serials
            assert len(trial["records"]) == 1
            sidecar = trial["sidecars"]["trial0_20260101_120000.json"]
            assert sidecar["serials"] == serials and len(sidecar["frame_id"]) == 12
            assert sidecar["frame_id"] == [[i] * n for i in range(1, 13)]
            for serial in serials:
                assert sidecar["camera_error_summary"][serial]["total_acquired"] == 12
                video = trial["videos"][f"trial0_20260101_120000.{serial}.mp4"]
                assert video["sequence"] == list(range(1, 13)), (serial, video["sequence"])
                assert trial["image_queue_frames"][serial] == list(range(1, 13))
                ops = [e["op"] for e in result["per_camera_node_ops"][serial]]
                for op in ("GetBySerial", "Init", "BeginAcquisition", "GetNextImage", "Release",
                           "EndAcquisition", "DeInit"):
                    assert op in ops, (serial, op)
                assert ops.count("GetNextImage") == 12 and ops.count("Release") == 12
                assert result["camera_stats"][serial]["images_in_use"] == 0
            status = result["steps"][1]["returned"]
            assert [s["SerialNumber"] for s in status] == serials
            assert [s["status"] for s in result["statuses"] if "progress" not in s] == [
                "Uninitialized", "Configuring", "Synchronized", "Idle", "Recording", "Idle"]
            discover = [e for e in result["node_ops"] if e["op"] == "discover"]
            system = [e for e in discover if e["args"]["kind"] == "system"]
            # FlirRecorder() + one per Camera(serial) construction, all with PySpin's default flags
            assert len(system) == 1 + n, len(system)
            assert all(e["args"] == {"kind": "system", "update_ifaces": 1, "update_cams": 1} for e in system)
            assert any(e["args"]["kind"] == "iface" for e in discover)
            parts = {e["part"] for e in result["node_ops"]}
            assert parts == {"setup", "grab", "teardown"}, parts
            events = _assert_traces(result, out)
            _assert_manifest(out)
            return f"12 rows, {len(result['node_ops'])} node ops, {events} trace events"

        return run

    def start_stop(n: int):
        def run():
            result, out = _run_builtin(f"start-stop-{n}cam", oracle_dir, work)
            assert result["outcome"]["kind"] == "return", result["outcome"]
            trial = result["trials"][0]
            sidecar = trial["sidecars"]["trial0_20260101_120000.json"]
            rows = len(sidecar["frame_id"])
            assert 8 <= rows < 400, rows
            assert trial["during_fired"] == [{"after_rows": 8, "op": "stop"}]
            counts = _video_counts(trial)
            for serial in sorted(_serials(n)):
                total = sidecar["camera_error_summary"][serial]["total_acquired"]
                assert counts[serial] == total >= rows, (serial, counts[serial], total, rows)
            with open(os.path.join(out, trial["trace_file"]), encoding="utf-8") as f:
                kinds = [e["kind"] for e in json.load(f)["events"]]
            for kind in ("stop_request", "set_stop_frame", "aligner_stop_frame", "grab_stop_frame", "stop_clear"):
                assert kind in kinds, kind
            _assert_traces(result, out)
            assert [s["status"] for s in result["statuses"] if "progress" not in s][-1] == "Idle"
            return f"stopped at {rows} rows"

        return run

    for n in (1, 2, 4, 12):
        suite.check(f"oracle run: clean-{n}cam (configure, status, start, close)", clean(n))
    for n in (1, 2, 4, 12):
        suite.check(f"oracle run: start-stop-{n}cam (configure, start, stop)", start_stop(n))

    # -- round 3: every frame is written -----------------------------------------------------
    def every_frame():
        result, out = _run_builtin("first-segment-every-frame", oracle_dir, work)
        assert result["outcome"]["kind"] == "return", result["outcome"]
        trial = result["trials"][0]
        sidecar = trial["sidecars"]["trial0_20260101_120000.json"]
        counts = _video_counts(trial)
        for serial in trial["cam_serials"]:
            total = sidecar["camera_error_summary"][serial]["total_acquired"]
            assert total == 15 and counts[serial] == total, (serial, counts[serial], total)
            sequence = trial["videos"][f"trial0_20260101_120000.{serial}.mp4"]["sequence"]
            assert sequence[0] == 1 and sequence == list(range(1, 16)), sequence
        assert len(sidecar["frame_id"]) == 15
        _assert_manifest(out)
        return f"decoded = total_acquired = 15 per camera, first frame present"

    def every_frame_continuous():
        result, out = _run_builtin("first-segment-every-frame-continuous", oracle_dir, work)
        assert result["outcome"]["kind"] == "return", result["outcome"]
        trial = result["trials"][0]
        names = sorted(trial["sidecars"])
        assert len(names) >= 4, names  # at least 3 rollovers
        final = trial["sidecars"][names[-1]]
        counts = _video_counts(trial)
        for serial in trial["cam_serials"]:
            total = final["camera_error_summary"][serial]["total_acquired"]
            assert counts[serial] == total, (serial, counts[serial], total)
            first = trial["videos"][f"trial0_20260101_120000.{serial}.mp4"]["sequence"]
            assert first == [1, 2, 3, 4, 5, 6], first
            joined = []
            for name in sorted(trial["videos"]):
                if name.split(".")[-2] == serial:
                    joined += trial["videos"][name]["sequence"]
            assert joined == list(range(1, total + 1)), joined
        assert len(trial["records"]) == len(names)
        _assert_traces(result, out)
        with open(os.path.join(out, trial["trace_file"]), encoding="utf-8") as f:
            events = json.load(f)["events"]
        assert sum(e["kind"] == "live_config" for e in events) == len(names)
        assert max(e["item"]["seg"] for e in events if e["kind"] == "meta_put" and e["item"]) >= 3
        return f"{len(names)} segments, decoded = total_acquired per camera"

    suite.check("round 3: first-segment-every-frame on O (decoded = total_acquired)", every_frame)
    suite.check("round 3: first-segment-every-frame, continuous with rollovers", every_frame_continuous)

    # -- other behaviours ------------------------------------------------------------------------
    def chunk_gap():
        result, out = _run_builtin("chunk-serial-gap", oracle_dir, work)
        assert result["outcome"]["kind"] == "return", result["outcome"]
        trial = result["trials"][0]
        sidecar = trial["sidecars"]["trial0_20260101_120000.json"]
        a, b = trial["cam_serials"]
        assert sidecar["frame_id"] == [[i, i] for i in range(1, 15)]
        assert [row[1] for row in sidecar["timestamps"]][4:7] == [0, 0, 0]
        assert sidecar["chunk_serial_data"][0] == [0, 0] and sidecar["chunk_serial_data"][5] == [5, -1]
        assert sidecar["frame_skip_events"] == [{
            "frame_idx": 4, "camera_serial": b, "expected_frame_id": 5, "actual_frame_id": 8,
            "gap_size": 3, "recovered": True}]
        assert trial["image_queue_frames"][b][3:8] == [4, "placeholder", "placeholder", "placeholder", 8]
        video = trial["videos"][f"trial0_20260101_120000.{b}.mp4"]["sequence"]
        assert video[3:8] == [4, "placeholder", "placeholder", "placeholder", 8], video
        with open(os.path.join(out, trial["trace_file"]), encoding="utf-8") as f:
            data = json.load(f)
        assert data["chunk_data"] and data["serial_enabled"]
        skips = [e for e in data["events"] if e["kind"] == "skip_event"]
        assert skips and skips[0]["serial"] == b and skips[0]["slot"] == 0
        puts = [e for e in data["events"] if e["kind"] == "lane_put" and e["serial"] == b]
        assert [p["placeholder"] for p in puts][3:8] == [False, True, True, True, False]
        grab_reads = [e for e in result["per_camera_node_ops"][b] if e["part"] == "grab" and e["op"] == "read"]
        assert {e["node"] for e in grab_reads} == {"ChunkSerialDataLength", "ChunkSerialData"}
        _assert_traces(result, out)
        return "placeholders, skip event, serial counter and chunk reads recorded"

    def noconfig():
        result, out = _run_builtin("noconfig-2cam", oracle_dir, work)
        assert result["outcome"]["kind"] == "return", result["outcome"]
        sidecar = result["trials"][0]["sidecars"]["trial0_20260101_120000.json"]
        assert sidecar["meta_info"] == "No Config" and sidecar["camera_config_hash"] is None
        assert any(e["op"] == "GetByIndex" for e in result["node_ops"])
        _assert_traces(result, out)
        return "opened by index"

    def dead_camera():
        result, out = _run_builtin("dead-camera", oracle_dir, work)
        a, b = sorted(_serials(2))
        start = result["steps"][1]
        assert start["raised"]["type"] == "CameraError", start
        assert start["raised"]["message"] == "Camera property 'ExposureTime' is not readable", start
        # K32: the writer threads never end, so the process cannot exit.
        assert result["outcome"]["kind"] == "hang" and result["outcome"]["site"] == "process-exit"
        names = {t["name"] for t in result["outcome"]["threads"]}
        assert f"write_image_{a}" in names and "write_metadata" in names, names
        # One from the grab thread; one from the status poll that follows the failed trial.
        assert [d["envelope"]["code"] for d in result["diagnostics"]] == [
            "camera_disconnected", "camera_status_unreadable"]
        assert "[-1002]" in result["diagnostics"][0]["envelope"]["details"]["spinnaker_error"]
        ops = result["per_camera_node_ops"][b]
        died = next(i for i, e in enumerate(ops) if e["op"] == "GetNextImage" and "error" in e)
        assert "[-1002]" in ops[died]["error"]
        after = ops[died + 1:]
        assert after, "no access after the disconnect was recorded"
        for entry in after:
            failed = "error" in entry or (entry["op"].startswith("is_") and entry["value"] is False)
            assert failed, f"access to the dead camera succeeded: {entry}"
        kinds = {e["op"] for e in after}
        assert "EndAcquisition" in kinds and "is_readable" in kinds and "DeInit" in kinds, kinds
        end = next(e for e in after if e["op"] == "EndAcquisition")
        assert "[-1002]" in end["error"]
        # The healthy camera was unaffected.
        assert sum(e["op"] == "GetNextImage" and "error" not in e for e in result["per_camera_node_ops"][a]) == 20
        return f"{len(after)} accesses after the disconnect, all failed; K32 outcome recorded"

    def dead_camera_raise():
        result, out = _run_builtin("dead-camera-raise-mode", oracle_dir, work)
        a, b = sorted(_serials(2))
        assert result["outcome"]["kind"] == "return", result["outcome"]
        status = result["steps"][2]["returned"]
        assert [s["SerialNumber"] for s in status] == [a]
        codes = [d["envelope"]["code"] for d in result["diagnostics"]]
        assert "camera_status_unreadable" in codes and "camera_handle_invalid" in codes, codes
        ops = result["per_camera_node_ops"][b]
        # Everything on the dead camera from the first status read on raises [-1002].
        after = [e for e in ops if e["phase"].split("#")[0] in ("camera_status", "start", "close")]
        assert after and all("[-1002]" in e.get("error", "") for e in after), \
            [e for e in after if "[-1002]" not in e.get("error", "")][:3]
        assert {"is_readable", "exec"} <= {e["op"] for e in after}
        assert result["trials"][0]["cam_serials"] == [a]
        return f"{len(after)} accesses, all raised SpinnakerException [-1002]"

    def hang():
        result, out = _run_builtin("silent-camera-hang", oracle_dir, work)
        outcome = result["outcome"]
        assert outcome["kind"] == "hang" and result["exit_code"] == HANG_EXIT, (outcome, result["exit_code"])
        assert outcome["site"].startswith("fra:"), outcome["site"]
        main = next(t for t in outcome["threads"] if t["name"] == "MainThread")
        assert main["function"] == "start_acquisition"
        assert any(t.get("function") == "get_camera_image" for t in outcome["threads"])
        assert any(t.get("function") == "process_synchronized_metadata" for t in outcome["threads"])
        dump = open(os.path.join(out, "hang_traceback.txt"), encoding="utf-8").read()
        assert "most recent call first" in dump and "flir_recording_api.py" in dump
        assert outcome["statuses"][-1] == "Recording" and outcome["stdout_tail"]
        assert isinstance(outcome["files_written"], list) and isinstance(outcome["diagnostics"], list)
        assert result["steps"][1].get("blocked") is True
        return f"deadline hang at {outcome['site']}, {len(outcome['threads'])} threads dumped"

    def removed():
        result, out = _run_builtin("camera-removed-between-enumerations", oracle_dir, work)
        a, b = sorted(_serials(2))
        assert result["outcome"]["kind"] == "return", result["outcome"]
        seen = [sorted(result["steps"][i]["returned"]["serials"]) for i in (1, 3, 4)]
        assert seen == [[a, b], [a, b], [a]], seen
        flags = [e["args"] for e in result["node_ops"]
                 if e["op"] == "discover" and e["phase"].startswith("enumerate")]
        assert flags == [
            {"kind": "system", "update_ifaces": 0, "update_cams": 0},
            {"kind": "system", "update_ifaces": 0, "update_cams": 0},
            {"kind": "system", "update_ifaces": 1, "update_cams": 1}], flags
        status = result["steps"][5]["returned"]
        assert [s["SerialNumber"] for s in status] == [a]
        return "non-updating enumeration keeps the removed camera, updating one drops it"

    suite.check("oracle run: chunk data, SerialOn and a 3-frame gap", chunk_gap)
    suite.check("oracle run: no-config mode", noconfig)
    suite.check("dead camera: every node, command and EndAcquisition access fails (K32)", dead_camera)
    suite.check("dead camera: access checks raise in raise mode", dead_camera_raise)
    suite.check("hang-class: deadline, thread dump and hang outcome", hang)
    suite.check("discovery honours the update flags", removed)

    # -- rerun stability ---------------------------------------------------------------------------
    def rerun(n: int):
        def run():
            name = f"clean-{n}cam"
            projections = []
            for tag in ("", "-rerun1", "-rerun2"):
                out = os.path.join(work, name + tag)
                if not os.path.exists(os.path.join(out, "e1i.json")):
                    result, out = _run_builtin(name, oracle_dir, work, tag)
                    assert result["outcome"]["kind"] == "return", result["outcome"]
                    _assert_traces(result, out)
                projections.append(open(os.path.join(out, "e1i.json"), "rb").read())
            assert projections[0] == projections[1] == projections[2], "E1-I projections differ between reruns"
            data = json.loads(projections[0])
            trial = data["trials"][0]
            assert trial["files"][0]["timestamps"] and trial["video_frames"] and data["node_ops"]
            return f"3 runs, identical {len(projections[0])}-byte projection"

        return run

    for n in (1, 2, 4, 12):
        suite.check(f"rerun stability: clean-{n}cam E1-I projection", rerun(n))

    print(f"\n{len(suite.passed)} passed, {len(suite.failed)} failed")
    for name in suite.failed:
        print(f"  failed: {name}")
    return 1 if suite.failed else 0


# ======================================================================================
# CLI
# ======================================================================================


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--child"]:
        parser = argparse.ArgumentParser()
        parser.add_argument("--child", dest="out")
        parser.add_argument("--oracle", required=True)
        args = parser.parse_args(argv)
        return child_main(args.out, args.oracle)

    import rust_acquisition.oracle.guards  # noqa: F401  (plan 9.0: every Python entrypoint)

    parser = argparse.ArgumentParser(description="Run scenarios on the Python oracle O with fake_pyspin.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list the built-in scenarios")
    run = sub.add_parser("run", help="run one scenario in a subprocess")
    run.add_argument("scenario", help="a scenario YAML file, or builtin:NAME")
    run.add_argument("--oracle", required=True, help="oracle tree built by make_oracle_tree.sh")
    run.add_argument("--out", required=True, help="output directory (new or empty)")
    run.add_argument("--keep-media", action="store_true", help="keep the .mp4 files after decoding")
    project = sub.add_parser("project", help="print the E1-I projection of a result.json")
    project.add_argument("result")
    test = sub.add_parser("selftest", help="WP02 acceptance checks")
    test.add_argument("--oracle", help="existing oracle tree (default: build one in the work directory)")
    test.add_argument("--work", help="work directory (default: a temporary directory, removed afterwards)")
    test.add_argument("--only", default="", help="run only the checks whose name contains this")
    args = parser.parse_args(argv)

    if args.command == "list":
        for name, scenario in builtin_scenarios().items():
            print(f"{name:42s} {scenario['description']}")
        return 0
    if args.command == "run":
        result = run_scenario(load_scenario_arg(args.scenario), args.oracle, args.out,
                              keep_media=args.keep_media, argv=argv)
        outcome = result["outcome"]
        print(json.dumps({"scenario": result["scenario"], "outcome": outcome["kind"],
                          "site": outcome.get("site"), "out": os.path.realpath(args.out)}))
        return 0 if outcome["kind"] != "harness_error" else 2
    if args.command == "project":
        with open(args.result, "r", encoding="utf-8") as f:
            json.dump(e1i_projection(json.load(f)), sys.stdout, indent=1, sort_keys=True)
        sys.stdout.write("\n")
        return 0
    if args.command == "selftest":
        temporary = None
        work = args.work
        if work is None:
            temporary = tempfile.mkdtemp(prefix="mct-wp02-selftest-")
            work = temporary
        os.makedirs(work, exist_ok=True)
        try:
            oracle_dir = args.oracle or build_oracle(os.path.join(work, "O"))
            return selftest(os.path.realpath(oracle_dir), os.path.realpath(work), args.only)
        finally:
            if temporary is not None:
                shutil.rmtree(temporary, ignore_errors=True)
    return 2


if __name__ == "__main__":
    sys.exit(main())
