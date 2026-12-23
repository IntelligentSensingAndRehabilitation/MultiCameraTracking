#!/usr/bin/env python3
"""Demosaic + CSC benchmark: OpenCV single-thread, per frame, on a P-core and an E-core.

Plan: section 11 WP01 row (``gates/bench_demosaic.py``), section 6.4 "Demosaic +
CSC" (target <= 3 ms per frame per P-core), QA section 3.2.

Measures, on 2048x1536 BayerRG8 frames from the provisional bank:

* ``cv2.cvtColor(raw, COLOR_BAYER_RG2RGB)``  (the conversion ``fra:527-530`` uses),
* ``cv2.cvtColor(bgr, COLOR_BGR2YUV_I420)``  (BT.601 limited-range CSC to 4:2:0),
* both together (what one lane pays per frame before the encoder),

with ``cv2.setNumThreads(1)`` and the worker process pinned to one logical CPU.
Each measurement runs in its own subprocess so the affinity is in place before
OpenCV starts any thread.  The benchmark cycles over 16 distinct frames so the
source is not permanently cache-hot.

OpenCV here is a stand-in for the Rust bit-exact port (WP30); its timings are
the port's target, not its result.  Results: ``results/bench_demosaic.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gatelib as gl  # noqa: E402

TARGET_MS_P_CORE = 3.0  # plan section 6.4
CAMERA_FPS = float(gl.FPS_29_08)


def _stats(samples_ms: List[float]) -> Dict[str, float]:
    ordered = sorted(samples_ms)
    pick = lambda q: ordered[min(len(ordered) - 1, int(q * len(ordered)))]  # noqa: E731
    return {
        "median_ms": round(statistics.median(ordered), 3),
        "mean_ms": round(statistics.fmean(ordered), 3),
        "p95_ms": round(pick(0.95), 3),
        "min_ms": round(ordered[0], 3),
    }


def worker(cpu: int, bank_path: str, iterations: int) -> Dict[str, Any]:
    """Runs pinned to ``cpu``; prints nothing, returns the timing dict."""
    os.sched_setaffinity(0, {cpu})
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    frames = np.load(bank_path)
    n = len(frames)
    t_demosaic: List[float] = []
    t_csc: List[float] = []
    t_total: List[float] = []
    # Warm-up (page in the bank, code and allocator).
    for i in range(min(32, iterations)):
        cv2.cvtColor(cv2.cvtColor(frames[i % n], cv2.COLOR_BAYER_RG2RGB), cv2.COLOR_BGR2YUV_I420)
    clock = time.perf_counter
    for i in range(iterations):
        raw = frames[i % n]
        t0 = clock()
        bgr = cv2.cvtColor(raw, cv2.COLOR_BAYER_RG2RGB)
        t1 = clock()
        cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
        t2 = clock()
        t_demosaic.append((t1 - t0) * 1e3)
        t_csc.append((t2 - t1) * 1e3)
        t_total.append((t2 - t0) * 1e3)
    return {
        "cpu": cpu,
        "iterations": iterations,
        "frame_shape": list(frames.shape[1:]),
        "cv2_threads": cv2.getNumThreads(),
        "demosaic": _stats(t_demosaic),
        "csc": _stats(t_csc),
        "total": _stats(t_total),
    }


def run_pinned(cpu: int, bank_path: Path, iterations: int) -> Dict[str, Any]:
    cp = subprocess.run(
        [sys.executable, __file__, "--worker", "--cpu", str(cpu), "--bank", str(bank_path), "--iterations", str(iterations)],
        capture_output=True, timeout=600, check=False,
    )
    if cp.returncode != 0:
        raise RuntimeError(f"worker on CPU {cpu} failed: {cp.stderr.decode('utf-8', 'replace')[-500:]}")
    return json.loads(cp.stdout)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--p-cpu", type=int, default=None, help="logical CPU of a P-core (default: 10 if it is one)")
    ap.add_argument("--e-cpu", type=int, default=None, help="logical CPU of an E-core (default: the first one)")
    ap.add_argument("--iterations", type=int, default=400)
    ap.add_argument("--repeats", type=int, default=3, help="repeat each core; the fastest repeat (by median) is reported")
    ap.add_argument("--lanes", type=int, default=12, help="lane count for the core-share estimate")
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--cpu", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--bank", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.worker:
        json.dump(worker(args.cpu, args.bank, args.iterations), sys.stdout)
        return 0

    gl.enforce_guards()
    topo = gl.core_topology()
    allowed = set(topo["allowed"])
    p_cpu = args.p_cpu if args.p_cpu is not None else (10 if 10 in topo["p"] else (topo["p"] or sorted(allowed))[0])
    e_cpu = args.e_cpu if args.e_cpu is not None else (topo["e"][0] if topo["e"] else None)
    targets = [("P-core", p_cpu)] + ([("E-core", e_cpu)] if e_cpu is not None else [])
    for _, cpu in targets:
        if cpu not in allowed:
            print(f"CPU {cpu} is not in this process's affinity mask", file=sys.stderr)
            return gl.EXIT_USAGE

    import numpy as np

    env = gl.env_info()
    cores: List[Dict[str, Any]] = []
    with gl.scratch_dir("demosaic", args.workdir) as work:
        gen = gl.SceneGenerator(period=16)
        frames = np.stack([gen.bayer(i, gl.NoiseModel()) for i in range(16)])
        bank_path = work / "bayer16.npy"
        np.save(bank_path, frames)
        for kind, cpu in targets:
            repeats = [run_pinned(cpu, bank_path, args.iterations) for _ in range(args.repeats)]
            best = min(repeats, key=lambda r: r["total"]["median_ms"])
            best["kind"] = kind
            best["repeat_total_medians_ms"] = [r["total"]["median_ms"] for r in repeats]
            # Share of one such core that `lanes` cameras need at the camera rate.
            best["cores_for_lanes"] = round(args.lanes * CAMERA_FPS * best["total"]["median_ms"] / 1000.0, 2)
            cores.append(best)
            print(f"[demosaic] {kind} (cpu {cpu}): demosaic {best['demosaic']['median_ms']:.2f} ms, "
                  f"csc {best['csc']['median_ms']:.2f} ms, total median {best['total']['median_ms']:.2f} ms "
                  f"(p95 {best['total']['p95_ms']:.2f}); {args.lanes} lanes need {best['cores_for_lanes']} such cores",
                  flush=True)

    p_total = cores[0]["total"]["median_ms"]
    result = {
        "gate": "bench_demosaic",
        "status": "MEASURED",
        "note": "OpenCV single-thread stand-in for the WP30 Rust port; a measurement, with the P-core target as a reference line",
        "target_ms_per_frame_p_core": TARGET_MS_P_CORE,
        "p_core_within_target": bool(p_total <= TARGET_MS_P_CORE),
        "lanes_for_estimate": args.lanes,
        "camera_fps": CAMERA_FPS,
        "cores": cores,
        "env": env,
        "loadavg_after": list(os.getloadavg()),
    }
    path = gl.write_result("bench_demosaic", result)
    print(f"[demosaic] P-core total {p_total:.2f} ms vs target {TARGET_MS_P_CORE} ms -> "
          f"{'within' if result['p_core_within_target'] else 'ABOVE'} target; results in {path}")
    return gl.EXIT_PASS


if __name__ == "__main__":
    sys.exit(main())
