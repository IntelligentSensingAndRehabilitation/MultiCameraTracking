#!/usr/bin/env python3
"""Gate G1: NVENC session cap, throughput and placeholder cost.  NEEDS G0 (EXT-4).

Plan: section 11 WP01 row, section 6.4 (session budget, ``nvenc_fps_per_gpu``,
packet routing step 4), QA section 3.4 and 3.8, decision D3.

Until the shepherd has added the ``video`` NVIDIA driver capability (EXT-4),
NVENC cannot load here.  In that state this script still records what needs no
NVENC session, then stops with status ``pending EXT-4`` (exit status 75):

* ``AV_CODEC_CAP_ENCODER_FLUSH`` for ``hevc_nvenc``, ``h264_nvenc``, ``libx265``
  and ``libx264`` in the installed libavcodec (read from the static ``AVCodec``
  descriptors through ctypes; no encoder is opened);
* the encoder session counts of other consumers on each GPU.

Once G0 passes it measures:

1. **Session cap.**  For k = 1..K (default 32) it opens k sessions
   concurrently, paced at 29.08 fps, 2048x1536: all on GPU 0, all on GPU 1, ...
   and alternating over all GPUs.  The cap per GPU and in total, and whether it
   is per GPU or system-wide, follow from the three scans.
   ``nvidia-smi --query-gpu=encoder.stats.sessionCount`` is recorded before,
   during and after, so other consumers are visible.
2. **Throughput per preset** (p1, p4, p5): with all sessions of one GPU's cap
   open concurrently on one GPU, and with the total cap over all GPUs, paced
   (does every session keep real time?) and unpaced (aggregate fps = what one
   NVENC engine sustains; the proposed ``encoder.nvenc_fps_per_gpu``).
3. **Placeholder cost c_ph** for NVENC: black frames versus real frames, unpaced.
4. A proposed ``encoder.nvenc_session_budget`` that leaves >= 1 session of
   headroom, next to the sessions other consumers were seen to hold.

Frames come from the same provisional bank as G1x.  Sessions encode to the
null muxer, so no media is written.  Result: ``results/g1.json``.

``MCT_GATES_FFMPEG`` / ``MCT_GATES_NVIDIA_SMI`` can point at stand-ins; the unit
tests use that to exercise the whole scan against a simulated session cap.
"""

from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g0_nvenc_probe as g0  # noqa: E402
import gatelib as gl  # noqa: E402

CAMERA_FPS = gl.FPS_29_08
AV_CODEC_CAP_ENCODER_FLUSH = 1 << 21  # libavcodec/codec.h (FFmpeg 4.3+)
PRESETS = ("p1", "p4", "p5")


# --------------------------------------------------------------------------- #
# Parts that need no NVENC session
# --------------------------------------------------------------------------- #


class _AVCodecHead(ctypes.Structure):
    """Leading, ABI-stable fields of ``AVCodec`` (libavcodec 58-61)."""

    _fields_ = [("name", ctypes.c_char_p), ("long_name", ctypes.c_char_p), ("type", ctypes.c_int),
                ("id", ctypes.c_int), ("capabilities", ctypes.c_int)]


def encoder_flush_caps(soname: str = "libavcodec.so.58") -> Dict[str, Any]:
    """``AV_CODEC_CAP_ENCODER_FLUSH`` per encoder, read from the AVCodec descriptors.

    Section 6.4 step 4: ``avcodec_flush_buffers`` may be used to reuse an
    encoder context between trials only if the encoder advertises this flag;
    otherwise the context is freed and reopened.
    """
    out: Dict[str, Any] = {"library": soname, "encoders": {}}
    try:
        lib = ctypes.CDLL(soname)
    except OSError as err:
        out["error"] = f"cannot load {soname}: {err}"
        return out
    lib.avcodec_version.restype = ctypes.c_uint
    version = lib.avcodec_version()
    out["avcodec_version"] = f"{version >> 16}.{(version >> 8) & 0xFF}.{version & 0xFF}"
    lib.avcodec_find_encoder_by_name.restype = ctypes.POINTER(_AVCodecHead)
    lib.avcodec_find_encoder_by_name.argtypes = [ctypes.c_char_p]
    for name in ("hevc_nvenc", "h264_nvenc", "libx265", "libx264"):
        ptr = lib.avcodec_find_encoder_by_name(name.encode())
        if not ptr:
            out["encoders"][name] = None
            continue
        caps = ptr.contents.capabilities
        out["encoders"][name] = {"capabilities_hex": f"0x{caps & 0xFFFFFFFF:08x}",
                                 "encoder_flush": bool(caps & AV_CODEC_CAP_ENCODER_FLUSH)}
    return out


def session_counts() -> Dict[str, Optional[int]]:
    """Encoder sessions per GPU index as nvidia-smi reports them (all processes)."""
    gpus = g0.list_gpus() or []
    return {str(g["index"]): g["encoder_sessions"] for g in gpus}


# --------------------------------------------------------------------------- #
# Pure decision functions (unit-tested)
# --------------------------------------------------------------------------- #


def classify_cap_scope(per_gpu: Dict[str, Optional[int]], combined: Optional[int], k_max: int) -> Dict[str, str]:
    """Decide whether the NVENC session cap is per GPU or system-wide.

    ``per_gpu[g]`` is the largest number of concurrent sessions that opened with
    all sessions on GPU ``g``; ``combined`` is the same with sessions alternating
    over all GPUs; ``None`` means every k up to ``k_max`` opened (no cap seen).
    """
    caps = list(per_gpu.values())
    if len(caps) < 2:
        only = caps[0] if caps else None
        return {"scope": "single-gpu", "reason": f"one GPU; cap {'>= ' + str(k_max) if only is None else only}"}
    if all(c is None for c in caps) and combined is None:
        return {"scope": "no-cap-observed", "reason": f"every k up to {k_max} opened on each GPU and combined"}
    if any(c is None for c in caps) or combined is None:
        return {"scope": "indeterminate",
                "reason": f"some scans hit k_max={k_max} without a refusal; rerun with a larger --k-max"}
    if combined == sum(caps):
        return {"scope": "per-gpu", "reason": f"combined cap {combined} equals the sum of the per-GPU caps {caps}"}
    if combined == max(caps):
        return {"scope": "system-wide", "reason": f"combined cap {combined} equals the single-GPU cap {max(caps)}"}
    return {"scope": "indeterminate", "reason": f"combined cap {combined} is neither the sum nor the maximum of {caps}"}


def propose_session_budget(observed_cap: Optional[int], other_consumers_peak: int, k_max: int, reserve: int = 1) -> Dict[str, Any]:
    """``encoder.nvenc_session_budget``: what this process may hold, leaving >= ``reserve`` spare.

    ``observed_cap`` is the number of sessions the scan could open, i.e. it is
    already net of the sessions other consumers held during the scan
    (``other_consumers_peak``).  The driver's cap is therefore estimated as
    their sum, and the budget is the observed cap minus the reserve.
    """
    if observed_cap is None:
        return {"nvenc_session_budget": max(0, k_max - reserve), "driver_cap_estimate": None,
                "note": f"no cap observed up to {k_max}; the budget is bounded by the scan, not by the driver"}
    return {"nvenc_session_budget": max(0, observed_cap - reserve),
            "driver_cap_estimate": observed_cap + other_consumers_peak,
            "note": f"{observed_cap} session(s) opened while other consumers held {other_consumers_peak}; "
                    f"{reserve} kept in reserve"}


# --------------------------------------------------------------------------- #
# Measurements
# --------------------------------------------------------------------------- #


def _lanes(bank_file: Path, gpus_for_lane: List[int], preset: str, paced: bool, codec: str, geometry) -> List[gl.LaneSpec]:
    specs = []
    for i, gpu in enumerate(gpus_for_lane):
        argv = gl.ffmpeg_lane_argv(
            gl.bank_input_args(bank_file, CAMERA_FPS, paced, *geometry),
            gl.nvenc_encoder_args(codec, preset, gpu, CAMERA_FPS),
            ["-f", "null", "-"],
        )
        specs.append(gl.LaneSpec(name=f"s{i}@gpu{gpu}", argv=argv))
    return specs


def run_sessions(bank_file: Path, gpus_for_lane: List[int], preset: str, paced: bool, seconds: float, warmup: float,
                 baseline: Dict[str, Optional[int]], codec: str, geometry) -> Dict[str, Any]:
    """Open ``len(gpus_for_lane)`` sessions at once and reduce the outcome."""
    peak: Dict[str, int] = {}

    def sample(_elapsed: float) -> None:
        for gpu, count in session_counts().items():
            if count is not None:
                peak[gpu] = max(peak.get(gpu, 0), count)

    specs = _lanes(bank_file, gpus_for_lane, preset, paced, codec, geometry)
    results, load = gl.run_lanes(specs, seconds, on_tick=sample, tick_s=1.0)
    cam = float(CAMERA_FPS)
    opened = [r for r in results if r.opened()]
    fps = [r.fps(warmup, seconds) for r in opened]
    opened_per_gpu: Dict[str, int] = {}
    failures: Dict[str, int] = {}
    for gpu, res in zip(gpus_for_lane, results):
        if res.opened():
            opened_per_gpu[str(gpu)] = opened_per_gpu.get(str(gpu), 0) + 1
        else:
            cause = g0.classify_failure(res.stderr_tail)
            failures[cause] = failures.get(cause, 0) + 1
    row: Dict[str, Any] = {
        "requested": len(gpus_for_lane),
        "opened": len(opened),
        "opened_per_gpu": opened_per_gpu,
        "failure_causes": failures,
        "smi_session_peak": peak,
        # Sessions nvidia-smi saw beyond the ones this run opened on that GPU.
        "other_consumers_peak": {g: max(0, peak.get(g, 0) - opened_per_gpu.get(g, 0)) for g in peak},
        "smi_baseline": baseline,
        "aggregate_fps": round(sum(fps), 1),
        "min_session_fps": round(min(fps), 2) if fps else 0.0,
        "host": load.as_dict(),
    }
    if paced and opened:
        windows = [r.min_window_fps(warmup, seconds, span=3.0) for r in opened]
        row["min_3s_window_fps"] = round(min(windows), 2)
        row["all_kept_real_time"] = bool(min(fps) >= 0.99 * cam and min(windows) >= 0.97 * cam)
    return row


def scan_cap(bank_file: Path, assign: Callable[[int], List[int]], k_max: int, preset: str, seconds: float, warmup: float,
             codec: str, geometry, log: Callable[[str], None]) -> Dict[str, Any]:
    """Raise k until a session is refused; one confirming step beyond the first refusal."""
    steps: List[Dict[str, Any]] = []
    cap: Optional[int] = None
    refusals = 0
    for k in range(1, k_max + 1):
        row = run_sessions(bank_file, assign(k), preset, True, seconds, warmup, session_counts(), codec, geometry)
        row["k"] = k
        steps.append(row)
        log(f"k={k:2d} opened {row['opened']:2d} {row['opened_per_gpu']} failures {row['failure_causes']}")
        if row["opened"] < k:
            refusals += 1
            cap = max(s["opened"] for s in steps)
            if refusals >= 2:
                break
    return {"cap": cap, "steps": steps}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--k-max", type=int, default=32)
    ap.add_argument("--scan-preset", default="p4")
    ap.add_argument("--session-seconds", type=float, default=6.0, help="how long each cap-scan step holds its sessions")
    ap.add_argument("--throughput-seconds", type=float, default=12.0)
    ap.add_argument("--warmup-seconds", type=float, default=2.0)
    ap.add_argument("--codec", choices=("h265", "h264"), default="h265")
    ap.add_argument("--bank-frames", type=int, default=48)
    ap.add_argument("--width", type=int, default=gl.WIDTH)
    ap.add_argument("--height", type=int, default=gl.HEIGHT)
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--result-name", default="g1")
    args = ap.parse_args(argv)

    gl.enforce_guards()
    result: Dict[str, Any] = {
        "gate": "G1",
        "env": gl.env_info(with_cv2=False),
        "encoder_flush_caps": encoder_flush_caps(),
        "other_consumers_before": session_counts(),
    }
    probe = g0.probe()
    result["g0_status"] = probe["status"]
    if probe["status"] != "PASS":
        result["status"] = gl.PENDING_EXT4 if probe["status"] == gl.PENDING_EXT4 else f"blocked: G0 is {probe['status']}"
        result["detail"] = probe["detail"]
        result["pending"] = ["session cap per GPU and in total", "cap scope (per GPU or system-wide)",
                             "per-preset NVENC fps, paced and unpaced", "NVENC placeholder cost c_ph",
                             "proposed nvenc_session_budget and nvenc_fps_per_gpu"]
        gl.write_result(args.result_name, result)
        flush = result["encoder_flush_caps"].get("encoders", {})
        print(f"[g1] {result['status']}: {result['detail']}")
        flush_text = ", ".join(f"{name}: {cap['encoder_flush'] if cap else 'absent'}" for name, cap in flush.items())
        print(f"[g1] recorded without NVENC: ENCODER_FLUSH {{{flush_text}}}; "
              f"other consumers' sessions {result['other_consumers_before']}")
        return g0.exit_code(probe["status"]) if probe["status"] != "FAIL" else gl.EXIT_FAIL

    gpus = [g["index"] for g in probe["gpus"]]
    geometry = (args.width, args.height)
    log = lambda msg: print(f"[g1] {msg}", flush=True)  # noqa: E731
    with gl.scratch_dir("g1", args.workdir) as work:
        bank = gl.build_bank(work / "bank", frames=args.bank_frames, width=args.width, height=args.height)

        # 1. Session cap: each GPU alone, then alternating over all GPUs.
        scans: Dict[str, Any] = {}
        for gpu in gpus:
            log(f"cap scan: all sessions on GPU {gpu}")
            scans[f"gpu{gpu}"] = scan_cap(bank.real, lambda k, g=gpu: [g] * k, args.k_max, args.scan_preset,
                                          args.session_seconds, args.warmup_seconds, args.codec, geometry, log)
        if len(gpus) > 1:
            log("cap scan: sessions alternating over all GPUs")
            scans["all"] = scan_cap(bank.real, lambda k: [gpus[i % len(gpus)] for i in range(k)], args.k_max,
                                    args.scan_preset, args.session_seconds, args.warmup_seconds, args.codec, geometry, log)
        per_gpu = {str(g): scans[f"gpu{g}"]["cap"] for g in gpus}
        combined = scans["all"]["cap"] if "all" in scans else per_gpu[str(gpus[0])]
        scope = classify_cap_scope(per_gpu, combined, args.k_max)
        others_peak = max([0] + [v for s in scans.values() for step in s["steps"] for v in step["other_consumers_peak"].values()])
        log(f"cap per GPU {per_gpu}, combined {combined}: {scope['scope']} ({scope['reason']})")

        # 2. Throughput per preset with all sessions concurrent; 3. placeholder cost.
        one_gpu_sessions = per_gpu[str(gpus[0])] or args.k_max
        total_sessions = combined or args.k_max
        throughput: List[Dict[str, Any]] = []
        layouts = [("one-gpu", [gpus[0]] * one_gpu_sessions)]
        if len(gpus) > 1:
            layouts.append(("all-gpus", [gpus[i % len(gpus)] for i in range(total_sessions)]))
        for preset in PRESETS:
            for layout, assignment in layouts:
                for paced in (True, False):
                    row = run_sessions(bank.real, assignment, preset, paced, args.throughput_seconds, args.warmup_seconds,
                                       session_counts(), args.codec, geometry)
                    row.update({"preset": preset, "layout": layout, "mode": "paced" if paced else "unpaced", "content": "real"})
                    throughput.append(row)
                    log(f"{preset} {layout} {'paced' if paced else 'unpaced'}: {row['opened']} sessions, "
                        f"aggregate {row['aggregate_fps']} fps, min {row['min_session_fps']}")
            black = run_sessions(bank.black, layouts[0][1], preset, False, args.throughput_seconds, args.warmup_seconds,
                                 session_counts(), args.codec, geometry)
            black.update({"preset": preset, "layout": "one-gpu", "mode": "unpaced", "content": "black"})
            throughput.append(black)

    c_ph = []
    fps_per_gpu = {}
    for preset in PRESETS:
        real = next(r for r in throughput if r["preset"] == preset and r["layout"] == "one-gpu" and r["mode"] == "unpaced"
                    and r["content"] == "real")
        black = next(r for r in throughput if r["preset"] == preset and r["content"] == "black")
        fps_per_gpu[preset] = real["aggregate_fps"]
        if real["aggregate_fps"] and black["aggregate_fps"]:
            c_ph.append({"preset": preset, "sessions": real["opened"],
                         "c_ph_wall": round(real["aggregate_fps"] / black["aggregate_fps"], 3)})

    result.update({
        "status": "PASS",
        "codec": args.codec,
        "geometry": list(geometry),
        "camera_fps": float(CAMERA_FPS),
        "k_max": args.k_max,
        "cap": {"per_gpu": per_gpu, "combined": combined, **scope},
        "scans": scans,
        "throughput": throughput,
        "placeholder_cost": c_ph,
        "other_consumers_peak_during": others_peak,
        "other_consumers_after": session_counts(),
        "proposed": {
            **propose_session_budget(combined, others_peak, args.k_max),
            "nvenc_fps_per_gpu_by_preset": fps_per_gpu,
            "note_fps": "aggregate unpaced fps of one NVENC engine with all of its sessions concurrent; "
                        "use the G2-qualified preset's value",
        },
    })
    path = gl.write_result(args.result_name, result)
    print(f"[g1] PASS -> {path}; proposed budget {result['proposed']['nvenc_session_budget']}")
    return gl.EXIT_PASS


if __name__ == "__main__":
    sys.exit(main())
