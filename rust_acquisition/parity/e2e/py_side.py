#!/usr/bin/env python3
"""Python half of the L2.5 scripted end-to-end twin (plan section 8 "L2.5", WP48).

Runs one ``parity/e2e/scenarios/<id>.yaml`` against the **unmodified**
``multi_camera.backend.fastapi`` app, live under uvicorn on an ephemeral loopback
port, with oracle O's **unmodified** ``FlirRecorder`` on the real ``simple_pyspin``
over ``fake_pyspin`` (no PySpin, plan 9.0 guards on).  Everything comes from the
oracle tree O (``$MCT_ORACLE_TREE``), never from the working tree.

What the harness sets around the app, and nothing else:

* ``fake_pyspin`` as ``PySpin``, loaded with the engine scenario's ``rig``;
* the oracle's ``OracleHarness`` (WP06): frozen *route* clock, disk figures, the
  health data sources, the DataJoint route stubs, ``synchronize_to_datajoint``
  stubbed.  Its ``StubRecorder`` is **not** used: ``backend.FlirRecorder`` is put
  back to O's class before the app starts;
* ``CONFIG_PATH`` pointed at ``<workdir>/configs/`` (the production ``/configs`` is
  never read);
* the two pure waits of the recorder (``asyncio.sleep(10)`` after enabling PTP,
  ``asyncio.sleep(15)`` in ``reset_cameras``) shortened by the scenario's
  ``pure_wait_scale`` (``oracle/recording_clock.ShortenedAsyncio``).  The recorder's
  own ``time`` and ``datetime`` are the real ones.

Hang-class scenarios: a ``hang_check`` step that finds the app still busy at its
deadline records where the recorder's threads stand (the B3 hang golden's
vocabulary: function and ``fra:<line>`` site), the remaining steps are skipped, the
transcript is written and **the process ends itself with ``os._exit``**: the hung
recorder cannot be shut down.  The same is done when recorder threads are left
blocked after the last step (K32).  Every scenario runs in a fresh process with a
fresh ``data/`` and database, so the app is restarted after each of them.

Executed as a subprocess of ``runner.py``::

    python3 py_side.py <scenario.yaml> <out.json>
"""

from __future__ import annotations

import errno
import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
RECORDER_REL = os.path.join("multi_camera", "acquisition", "flir_recording_api.py")
BACKEND_REL = os.path.join("multi_camera", "backend", "fastapi.py")
#: How long recorder threads may linger after the last step before they count as
#: left behind (``scenario_runner.EXIT_GRACE_S``).
EXIT_GRACE_S = 2.0


def main(scenario_path: str, out_path: str) -> int:
    workdir = Path.cwd()
    oracle_dir = os.environ.get("MCT_ORACLE_TREE")
    if not oracle_dir:
        raise SystemExit("py_side.py: MCT_ORACLE_TREE is not set (runner.py sets it)")
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(HERE))
    import common

    real_stdout = sys.stdout
    sys.stdout = open(workdir / "python-app.stdout.log", "w", buffering=1)  # the app prints a lot

    # -- the fake PySpin, before anything imports the recorder (plan 9.0) -------------------
    import rust_acquisition.oracle.guards as guards
    from rust_acquisition.oracle import fake_pyspin, recording_clock, scenario_runner

    guards.verify()
    guards.install_fake_pyspin(fake_pyspin)
    import simple_pyspin  # the real one, on the fake PySpin

    if getattr(sys.modules["PySpin"], "__mct_fake__", False) is not True:
        raise RuntimeError("PySpin is not the fake")
    if getattr(simple_pyspin, "__doc__", "") and "stand-in" in simple_pyspin.__doc__:
        raise RuntimeError("simple_pyspin is a stand-in, not the installed package")

    sc = common.load_scenario(Path(scenario_path))
    engine = common.engine_scenario(sc)
    gen, sr, E2EDriver = common.make_driver_base()  # imports the backend from O
    backend = sr.backend
    import multi_camera.acquisition.flir_recording_api as fra

    for module, rel in ((fra, RECORDER_REL), (backend, BACKEND_REL)):
        expected = os.path.realpath(os.path.join(oracle_dir, rel))
        if os.path.realpath(module.__file__) != expected:
            raise RuntimeError(f"{module.__name__} was imported from {module.__file__}, not from O")
    if fra.PySpin is not fake_pyspin:
        raise RuntimeError("the recorder does not run on fake_pyspin")

    fake_pyspin.control.load_rig(engine["rig"])
    fra.asyncio = recording_clock.ShortenedAsyncio(float(sc["pure_wait_scale"]))
    configs = common.write_config(sc, workdir)
    backend.CONFIG_PATH = str(configs) + "/"
    stub = common.stub_view(sc)
    recorder_file = os.path.realpath(fra.__file__)
    faults: list[dict] = []

    def install_open_faults() -> None:
        """``scenario_runner._Child._install_faults``: ``open`` of a matching path fails."""
        import builtins

        real_open = builtins.open

        def faulty_open(file, mode="r", *args, **kwargs):
            if isinstance(file, (str, os.PathLike)):
                path = os.fspath(file)
                for fault in faults:
                    if path.endswith(fault["path_suffix"]) and "w" in mode:
                        code = getattr(errno, fault["errno"])
                        raise OSError(code, os.strerror(code), path)
            return real_open(file, mode, *args, **kwargs)

        builtins.open = faulty_open

    install_open_faults()

    def recorder_threads() -> dict:
        """Every live thread that stands inside the recorder: innermost recorder frame."""
        frames = sys._current_frames()
        out = {}
        for thread in threading.enumerate():
            frame = frames.get(thread.ident)
            while frame is not None and os.path.realpath(frame.f_code.co_filename) != recorder_file:
                frame = frame.f_back
            if frame is not None:
                out[thread.name] = {"function": frame.f_code.co_name,
                                    "site": scenario_runner.site_text(frame.f_lineno),
                                    "daemon": thread.daemon}
        return out

    class PyDriver(E2EDriver):
        side = "python"

        def rig_intervene(self, spec: dict) -> None:
            camera = fake_pyspin.control.camera(str(spec["serial"]))
            {"kill_camera": camera.kill, "remove_camera": camera.remove,
             "restore_camera": camera.restore}[spec["op"]]()

        def rig_stall(self, spec: dict) -> None:
            op, seconds = spec["op"], spec.get("seconds")
            original = getattr(fake_pyspin.CameraPtr, f"_e2e_original_{op}", None) \
                or getattr(fake_pyspin.CameraPtr, op)
            setattr(fake_pyspin.CameraPtr, f"_e2e_original_{op}", original)
            if seconds is None:
                setattr(fake_pyspin.CameraPtr, op, original)
                return

            def stalled(camera, *args, **kwargs):
                time.sleep(float(seconds))
                return original(camera, *args, **kwargs)

            setattr(fake_pyspin.CameraPtr, op, stalled)

        def sidecar_fault(self, spec: dict) -> None:
            if spec == "clear":
                faults.clear()
            else:
                faults.append({"path_suffix": spec["recording"] + ".json", "errno": spec["errno"]})

        def status_now(self) -> str:
            return self.backend.get_global_state().recording_status

        def hang_evidence(self) -> dict:
            return {"recorder_threads": recorder_threads()}

        def side_snapshot(self) -> dict:
            state = self.backend.get_global_state()
            recorder = state.acquisition
            return {"state": {
                "recording_status": state.recording_status,
                "config_file": None if recorder.config_file is None else os.path.basename(recorder.config_file),
                "cams": len(getattr(recorder, "cams", []) or []),
            }}

    error = None
    final = None
    driver = None
    leftover: dict = {}

    def write_transcript() -> None:
        transcript = {
            "schema": gen.TRANSCRIPT_SCHEMA, "id": sc["id"], "side": "python",
            "server": getattr(driver, "server_info", None),
            "oracle": {"tree": oracle_dir, "recorder": recorder_file},
            "events": sr._jsonable(driver.events) if driver is not None else [],
            "final": sr._jsonable(final) if final is not None else None,
            "leftover_recorder_threads": leftover,
            "driver_error": error,
        }
        Path(out_path).write_text(sr.dump_json(transcript), encoding="utf-8")

    def overrun() -> None:
        nonlocal error
        error = f"the Python side overran the scenario deadline of {sc['deadline_s']} s"
        try:
            write_transcript()
        finally:
            os._exit(5)

    with common.Watchdog(float(sc["deadline_s"]), overrun):
        with sr.OracleHarness(stub, workdir) as harness:
            # OracleHarness installed its StubRecorder factory; L2.5 runs O's recorder.
            backend.FlirRecorder = fra.FlirRecorder
            driver = PyDriver(sc, stub, harness, workdir)
            driver.start_server()
            if not isinstance(backend.get_global_state().acquisition, fra.FlirRecorder) \
                    or type(backend.get_global_state().acquisition) is not fra.FlirRecorder:
                raise RuntimeError("the app does not run O's FlirRecorder")
            try:
                driver.run_steps()
                final = driver.finish()
            except Exception as e:  # noqa: BLE001  (recorded: a run that cannot finish is a result)
                error = f"{type(e).__name__}: {e}"
            # Recorder threads still standing in the recorder after the grace period
            # were left behind (K32): the process cannot end by itself.
            deadline = time.monotonic() + EXIT_GRACE_S
            leftover = recorder_threads()
            while leftover and driver.hung is None and time.monotonic() < deadline:
                time.sleep(0.1)
                leftover = recorder_threads()
            if driver.hung is not None or leftover:
                write_transcript()
                sys.stdout.flush()
                os._exit(0 if error is None else 4)  # hang-class: the app is killed
            try:
                driver.stop_server()
            except Exception as e:  # noqa: BLE001
                error = error or f"stop_server: {type(e).__name__}: {e}"
    write_transcript()
    sys.stdout = real_stdout
    return 0 if error is None else 4


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
