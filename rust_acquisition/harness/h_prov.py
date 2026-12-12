"""H-PROV: does ``GetNDArray()`` alias the Spinnaker stream buffer? (plan §8 L-D H-PROV, quirk K40; WP61)

The Python recorder queues ``im_ref.GetNDArray()`` to its writer, aligner and
preview and calls ``im_ref.Release()`` in ``finally`` while those arrays are
still queued (``fra:1918-1981``).  If the array is a view of the SDK's stream
buffer, a released buffer is refilled by a later frame under the queued array
and Python's mp4 pixels can be torn under load.  Rust always copies before
``Release`` and does not replicate this; H-PROV only records whether K40 is
real, which decides how H6 compares pixels.

Method (Python only, **one** allowlisted camera)
------------------------------------------------
The run is an ordinary guarded reference run (:class:`run_python_engine.EngineRun`:
allocation and window gate, locks, ``pyspin_guard``, pre-Init gate, found-state
check, PTP gate, restore, release).  It makes **exactly the camera writes of the
H1 Python arm** and nothing else: the recorder is not modified, and
``StreamBufferCountManual`` and every other stream node are left as found.

After configure, ``GetNextImage`` on the camera's handle class is wrapped.  For
each returned image the wrapper calls ``GetNDArray()`` once more - the same
call, on the same image, that the recorder makes next - and

1. for the first ``--hold`` frames keeps **the array itself** and a **copy**
   taken at once (before the recorder's ``Release``), with the array's data
   address, ``flags.owndata`` and the type of ``base``;
2. for the next ``--recycle`` frames records the data address only (these
   frames make the SDK reuse its buffers; the recorder releases each one);
3. on frame ``hold + recycle`` - while the camera is **still streaming**, so
   the stream buffers are still allocated - compares every held array with
   its copy and drops all references.

If the run ends before step 3, the held arrays are dropped **without being
read** (after ``EndAcquisition`` an aliased buffer may be freed) and the result
is ``INCONCLUSIVE``.

Verdict (``H_PROV.json``, and ``h_prov`` in ``REPORT.json``)
-------------------------------------------------------------
* ``K40 CONFIRMED``   - a held array's contents changed after ``Release``, or a
  later frame was delivered at the address of an array that was still held
  (the array does not own its memory);
* ``K40 REFUTED``     - no held array changed and no address was reused while
  ``--recycle`` >= 4 x ``StreamBufferCountResult`` frames went by;
* ``INCONCLUSIVE``    - too few frames, or the buffer count could not be read
  and fewer than 64 frames were recycled.

Usage::

    python3 -m rust_acquisition.harness.h_prov --oracle <O> --run-id wp61-hprov \\
        --serial 21182016 [--base-config /configs/cotton_lab_config_12_cam.yaml] \\
        [--allocation /data/rust_acq_tests/ALLOCATION.yaml] [--frames 300] [--hold 8] [--recycle 128] [--dry-run]

``--dry-run`` touches no camera: it runs the refusals and start checks and
prints the generated config and the plan.  ``--sim-rig`` runs on the oracle's
``fake_pyspin`` (needs ``MCT_NO_HW=1``); the fake renders a fresh array per
call, so a simulation always ends ``K40 REFUTED`` and proves the harness only.
A hardware run needs ``MCT_NO_HW=0`` and ``MCT_HW_ALLOWLIST`` equal to the
allocation.

Exit status: that of ``run_python_engine`` (0 completed, 2 refused, 3 aborted,
1 internal error), and 1 if the run completed but the result is ``INCONCLUSIVE``.

Tests: ``rust_acquisition/harness/tests/test_wp61_h_prov.py``.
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
import threading  # noqa: E402
import traceback  # noqa: E402
from typing import Any, Optional  # noqa: E402

from rust_acquisition.harness import (alloc, config_scan, run_python_engine, safety, settings_diff,  # noqa: E402
                                      write_log_diff)

DEFAULT_BASE_CONFIG = "/configs/cotton_lab_config_12_cam.yaml"
RESULT_NAME = "H_PROV.json"
SCHEMA = "mct-h-prov"
CONFIRMED, REFUTED, INCONCLUSIVE = "K40 CONFIRMED", "K40 REFUTED", "INCONCLUSIVE"
#: Frames recycled per stream buffer before "no change" counts as a refutation.
RECYCLE_PER_BUFFER = 4
#: Recycled frames that are enough when the buffer count cannot be read (Spinnaker's default is 10).
RECYCLE_UNKNOWN_BUFFERS = 64
EXIT_INCONCLUSIVE = 1


def _address(array: Any) -> Optional[int]:
    try:
        return int(array.__array_interface__["data"][0])
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


class ProvenanceProbe:
    """Holds the first ``hold`` arrays, lets ``recycle`` frames go by, then compares (see module docstring).

    Pure numpy bookkeeping: :meth:`on_array` is called once per grabbed frame
    with the array ``GetNDArray()`` returned, from the grab thread.
    """

    def __init__(self, hold: int = 8, recycle: int = 128):
        if hold < 1 or recycle < 1:
            raise ValueError("hold and recycle must be positive")
        self.hold, self.recycle = hold, recycle
        self.frames = 0
        self.errors: list = []
        self.evaluated = False
        self._held: list = []  # (frame index, array, copy, address)
        self._held_addresses: dict = {}  # address -> frame index of the held array
        self._reused: list = []
        self._facts: list = []
        self._changed: list = []
        self._lock = threading.Lock()

    def on_array(self, array: Any) -> None:
        import numpy as np

        with self._lock:
            index = self.frames
            self.frames += 1
            if self.evaluated:
                return
            address = _address(array)
            if index < self.hold:
                copy = np.array(array, copy=True)
                self._held.append((index, array, copy, address))
                if address is not None:
                    self._held_addresses.setdefault(address, index)
                base = getattr(array, "base", None)
                self._facts.append({"frame": index, "shape": list(getattr(array, "shape", ())),
                                    "dtype": str(getattr(array, "dtype", "")), "address": address,
                                    "owndata": bool(array.flags.owndata),
                                    "writeable": bool(array.flags.writeable),
                                    "base": None if base is None else type(base).__name__})
                return
            if address is not None and address in self._held_addresses:
                self._reused.append({"frame": index, "address": address,
                                     "held_frame": self._held_addresses[address]})
            if index + 1 >= self.hold + self.recycle:
                self._evaluate(np)

    def on_error(self, text: str) -> None:
        with self._lock:
            if len(self.errors) < 20:
                self.errors.append(text)

    def _evaluate(self, np) -> None:
        for index, array, copy, _address_ in self._held:
            if array.shape != copy.shape or not np.array_equal(array, copy):
                differing = int(np.count_nonzero(array != copy)) if array.shape == copy.shape else -1
                self._changed.append({"frame": index, "differing_elements": differing, "elements": int(copy.size)})
        self.evaluated = True
        self._drop()

    def _drop(self) -> None:
        self._held.clear()

    def abandon(self) -> None:
        """Drop the held arrays without reading them (the stream may be gone)."""
        with self._lock:
            self._drop()

    def result(self, buffer_count: Optional[int] = None) -> dict:
        """The verdict; ``buffer_count`` is TL ``StreamBufferCountResult`` if it was readable."""
        with self._lock:
            recycled = max(0, self.frames - self.hold)
            enough = (recycled >= RECYCLE_PER_BUFFER * buffer_count if buffer_count
                      else recycled >= RECYCLE_UNKNOWN_BUFFERS)
            aliased = bool(self._changed or self._reused)
            if aliased:
                verdict = CONFIRMED
                reason = ("held arrays changed after Release" if self._changed else
                          "a later frame arrived at the address of an array that was still held")
            elif not self.evaluated:
                verdict, reason = INCONCLUSIVE, (f"only {self.frames} frame(s) were grabbed; "
                                                 f"{self.hold + self.recycle} are needed")
            elif not enough:
                verdict = INCONCLUSIVE
                reason = (f"{recycled} frame(s) recycled is not enough to cycle "
                          f"{buffer_count if buffer_count else 'an unknown number of'} stream buffer(s)")
            else:
                verdict, reason = REFUTED, "no held array changed and no buffer address was reused"
            owndata = sorted({fact["owndata"] for fact in self._facts})
            return {"schema": SCHEMA, "version": 1, "verdict": verdict, "reason": reason,
                    "k40": {CONFIRMED: "confirmed", REFUTED: "refuted"}.get(verdict, "open"),
                    "hold": self.hold, "recycle": self.recycle, "frames_seen": self.frames,
                    "evaluated_while_streaming": self.evaluated, "stream_buffer_count": buffer_count,
                    "held_arrays": list(self._facts), "all_held_arrays_own_their_data": owndata == [True],
                    "changed_after_release": list(self._changed), "address_reuse": self._reused[:50],
                    "address_reuse_count": len(self._reused), "errors": list(self.errors),
                    "consequence": ("Python mp4 pixels can be torn under load; H6 uses only the offline "
                                    "raw-tap comparison" if aliased else
                                    "none for H6 beyond the plan's default (offline raw-tap comparison)")}


class HProvRun(run_python_engine.EngineRun):
    """The guarded Python reference run with the provenance probe on its one camera."""

    def __init__(self, request, hold: int, recycle: int, environ=None):
        super().__init__(request, environ)
        self.probe = ProvenanceProbe(hold, recycle)
        self.buffer_count: Optional[int] = None
        self._patched: list = []

    def prepare(self) -> None:
        super().prepare()
        if len(self.serials) != 1:
            raise run_python_engine.Refused(f"H-PROV runs on exactly one camera; the config names {self.serials}")
        if self.request.frames < self.probe.hold + self.probe.recycle:
            raise run_python_engine.Refused(
                f"--frames {self.request.frames} is less than hold + recycle = "
                f"{self.probe.hold + self.probe.recycle}")

    def _install_probe(self, cameras) -> None:
        probe = self.probe
        for camera in cameras.values():
            handle = camera.cam
            owner = next((k for k in type(handle).__mro__ if "GetNextImage" in vars(k)), None)
            if owner is None:
                raise safety.SafetyError("the camera handle class has no GetNextImage to observe")
            original = vars(owner)["GetNextImage"]

            def GetNextImage(cam, *args, _original=original, **kwargs):
                image = _original(cam, *args, **kwargs)
                try:
                    probe.on_array(image.GetNDArray())
                except Exception as exc:  # noqa: BLE001 - the probe never disturbs the recorder
                    probe.on_error(f"{type(exc).__name__}: {exc}")
                return image

            setattr(owner, "GetNextImage", GetNextImage)
            self._patched.append((owner, original))
            try:
                value = self.guard.read_node(handle.GetTLStreamNodeMap(), "StreamBufferCountResult")
                self.buffer_count = int(value) if isinstance(value, int) and not isinstance(value, bool) else None
            except Exception:  # noqa: BLE001 - recorded as unknown
                self.buffer_count = None

    def _remove_probe(self) -> None:
        self.probe.abandon()
        while self._patched:
            owner, original = self._patched.pop()
            setattr(owner, "GetNextImage", original)

    def _ptp_sample(self, cameras, label):
        if label.startswith("before"):
            previous, self.guard.phase = self.guard.phase, "h-prov"
            try:
                self._install_probe(cameras)
            finally:
                self.guard.phase = previous
        else:
            self._remove_probe()
        super()._ptp_sample(cameras, label)

    def _collect(self):
        self._remove_probe()
        super()._collect()
        result = self.probe.result(self.buffer_count)
        result.update(serial=self.serials[0], run_id=self.request.run_id, mode=self.report["mode"])
        self.report["h_prov"] = result
        write_log_diff.write_json(os.path.join(self.run_dir, RESULT_NAME), result)


def format_result(result: dict) -> str:
    lines = [f"H-PROV {result.get('run_id')} camera {result.get('serial')} ({result.get('mode')}): "
             f"{result['verdict']} - {result['reason']}",
             f"  frames seen {result['frames_seen']} (held {result['hold']}, recycled over "
             f"{result['recycle']}); stream buffers {result['stream_buffer_count']}; held arrays own their data: "
             f"{result['all_held_arrays_own_their_data']}; changed {len(result['changed_after_release'])}; "
             f"address reuse {result['address_reuse_count']}",
             f"  consequence: {result['consequence']}"]
    lines.extend(f"  probe error: {text}" for text in result["errors"])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="h_prov", description=__doc__.split("\n\n")[0])
    parser.add_argument("--oracle", required=True, help="oracle tree O built by oracle/make_oracle_tree.sh")
    parser.add_argument("--run-id", required=True, help="name of the output directory under --root")
    parser.add_argument("--root", default=alloc.DEFAULT_ROOT, help=f"run root (default {alloc.DEFAULT_ROOT})")
    parser.add_argument("--allocation", default=None, help="ALLOCATION.yaml (default <root>/ALLOCATION.yaml)")
    parser.add_argument("--serial", default=None, help="the camera (default: the first allocated camera of the "
                                                       "base config)")
    parser.add_argument("--base-config", default=DEFAULT_BASE_CONFIG,
                        help=f"production config the 1-camera test YAML is generated from "
                             f"(default {DEFAULT_BASE_CONFIG})")
    parser.add_argument("--config", default=None, help="an already generated 1-camera test YAML (instead of "
                                                       "--base-config/--serial)")
    parser.add_argument("--frames", type=int, default=300, help="frames to record (default 300)")
    parser.add_argument("--hold", type=int, default=8, help="arrays held across Release (default 8)")
    parser.add_argument("--recycle", type=int, default=128,
                        help="frames that go by before the held arrays are compared (default 128)")
    parser.add_argument("--iface", default=safety.CAMERA_NIC, help="camera NIC (default enp6s0)")
    parser.add_argument("--dry-run", action="store_true", help="refusals, start checks and plan only; no camera")
    parser.add_argument("--sim-rig", default=None, help="simulation: fake_pyspin rig (JSON); needs MCT_NO_HW=1")
    parser.add_argument("--sim-host", default=None, help="simulation: host fixtures (JSON)")
    parser.add_argument("--configs-dir", default=config_scan.PRODUCTION_CONFIGS,
                        help="simulation: stand-in for the production config directory")
    return parser


def _test_config(args, dry_run: bool) -> str:
    """The 1-camera test YAML: ``--config``, or generated from the base config (not written on a dry run)."""
    if args.config:
        return args.config
    allocation = alloc.load_allocation(args.allocation, args.root)
    base = config_scan.load_config(args.base_config)
    in_base = config_scan.serials_in_config(dict(base))
    if args.serial:
        serial = str(args.serial)
        allocation.require([serial])
        if serial not in in_base:
            raise config_scan.ConfigScanError(f"camera {serial} is not in {args.base_config}")
    else:
        candidates = sorted(allocation.serials & in_base)
        if not candidates:
            raise config_scan.ConfigScanError(f"no allocated camera is in {args.base_config}")
        serial = candidates[0]
    name = f"h_prov_{args.run_id}_{serial}.yaml"
    out_dir = os.path.join(args.root, "configs")
    if dry_run:
        config = config_scan.make_test_config(base, allocation, [serial])
        config_scan.check_test_config(config, allocation)
        print(f"[h_prov] dry run: would generate {os.path.join(out_dir, name)} for camera {serial} with "
              f"gpio {dict(config.get('gpio-settings') or {})}", file=sys.stderr)
        return os.path.join(out_dir, name)
    return config_scan.write_test_config(args.base_config, allocation, out_dir, serials=[serial], name=name,
                                         configs_dir=args.configs_dir)


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if not args.dry_run:
            _gate(args)  # before anything is written, the generated test YAML included
        config = _test_config(args, args.dry_run)
    except (alloc.AllocationError, config_scan.ConfigScanError, config_scan.ExclusivityError,
            safety.SafetyError) as exc:
        print(f"[h_prov] REFUSED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return run_python_engine.EXIT_REFUSED
    request = run_python_engine.RunRequest(
        oracle_dir=os.path.abspath(args.oracle), config_file=config, run_id=args.run_id, root=args.root,
        allocation_path=args.allocation, frames=args.frames, iface=args.iface, first_frame_latency=False,
        sim_rig=args.sim_rig, sim_host=args.sim_host, configs_dir=args.configs_dir)
    if args.dry_run:
        return _dry_run(request, args)
    try:
        run = HProvRun(request, args.hold, args.recycle)
        settings_diff.install_stop_signals(run)  # SIGINT/SIGTERM: stop, restore, release
        status = run.run()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return run_python_engine.EXIT_ERROR
    result = run.report.get("h_prov")
    if result is not None:
        print(format_result(result))
    if status == run_python_engine.EXIT_OK and (result is None or result["verdict"] == INCONCLUSIVE):
        return EXIT_INCONCLUSIVE
    return status


def _gate(args, environ: Optional[dict] = None) -> None:
    """The gates that need no camera, raised as their own errors; nothing is written.

    Environment, ``MCT_NO_HW``, run directory, allocation, allowlist, window
    and exclusivity.  ``EngineRun`` evaluates them again before it opens the
    SDK; this first pass exists so that a refused run leaves no file behind.
    """
    environ = dict(os.environ) if environ is None else environ
    simulation = args.sim_rig is not None
    safety.refuse_environment(environ)
    if args.frames < args.hold + args.recycle:
        raise safety.SafetyError(f"--frames {args.frames} is less than hold + recycle = {args.hold + args.recycle}")
    no_hw = environ.get("MCT_NO_HW", "1").strip()
    if simulation and no_hw != "1":
        raise safety.SafetyError("--sim-rig is a simulation and needs MCT_NO_HW=1")
    if not simulation and no_hw != "0":
        raise safety.SafetyError("a hardware run needs MCT_NO_HW=0 in the environment (use --dry-run to plan only)")
    safety.run_dir(args.root, args.run_id, args.configs_dir, require_under=None if simulation else safety.DATA_ROOT)
    allocation = alloc.load_allocation(args.allocation, args.root)
    allocation.check_allowlist(environ)
    allocation.check_time()
    config_scan.check_exclusivity(allocation, configs_dir=args.configs_dir)


def _dry_run(request, args) -> int:
    """Every check that needs no camera, with the hardware rules unless ``--sim-rig`` is given."""
    environ = dict(os.environ)
    problems = []
    if args.frames < args.hold + args.recycle:
        problems.append(f"--frames {args.frames} is less than hold + recycle = {args.hold + args.recycle}")
    if not os.path.isfile(os.path.join(request.oracle_dir, run_python_engine.RECORDER_REL)):
        problems.append(f"oracle tree {request.oracle_dir!r} is missing: build it with "
                        "`bash rust_acquisition/oracle/make_oracle_tree.sh <dir>`")
    try:
        safety.refuse_environment(environ)
        safety.run_dir(request.root, request.run_id, request.configs_dir,
                       require_under=None if request.simulation else safety.DATA_ROOT)
        allocation = alloc.load_allocation(request.allocation_path, request.root)
        allocation.check_allowlist(environ)
        allocation.check_time()
        config_scan.check_exclusivity(allocation, configs_dir=request.configs_dir)
    except (alloc.AllocationError, config_scan.ConfigScanError, config_scan.ExclusivityError,
            safety.SafetyError) as exc:
        problems.append(f"{type(exc).__name__}: {exc}")
    plan = {"run_id": request.run_id, "config": request.config_file, "frames": request.frames,
            "hold": args.hold, "recycle": args.recycle, "mode": "simulation" if request.simulation else "hardware",
            "camera_writes": "those of the H1 Python arm (configure/start/teardown), restored per §9.3",
            "problems": problems}
    print(json.dumps(plan, indent=2))
    for problem in problems:
        print(f"[h_prov] REFUSED: {problem}", file=sys.stderr)
    return run_python_engine.EXIT_REFUSED if problems else run_python_engine.EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
