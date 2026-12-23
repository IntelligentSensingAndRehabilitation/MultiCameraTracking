#!/usr/bin/env python3
"""Gate G0: does NVENC load in this container?  (plan section 0 B1, section 11 WP01 row)

Runs ``ffmpeg -c:v hevc_nvenc`` (and ``h264_nvenc``) for 30 frames of
2048x1536 on every GPU ``nvidia-smi`` lists, and classifies the outcome:

* **PASS**            every visible GPU opened an NVENC session and encoded;
* **pending EXT-4**   ``libnvidia-encode.so.1`` cannot be loaded, which is the
                      known state of this container until the shepherd adds the
                      ``video`` NVIDIA driver capability (plan section 12b).
                      Exit status 75; this is not a failure of the work package;
* **NO GPU**          ``nvidia-smi`` is absent or lists no GPU (a CPU-only host:
                      ``encoder: auto`` falls back to the CPU encoder);
* **FAIL**            anything else (the stderr tail is recorded).

This touches the GPU driver only.  It opens no camera, sends no network
traffic and imports nothing from the acquisition code.

Result: ``results/g0.json``.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gatelib as gl  # noqa: E402

NVIDIA_SMI = os.environ.get("MCT_GATES_NVIDIA_SMI", "nvidia-smi")
ENCODERS = {"h265": "hevc_nvenc", "h264": "h264_nvenc"}


def list_gpus() -> Optional[List[Dict[str, Any]]]:
    """GPUs from nvidia-smi, or ``None`` when nvidia-smi cannot be run."""
    try:
        cp = gl.run_capture(
            [NVIDIA_SMI, "--query-gpu=index,name,driver_version,encoder.stats.sessionCount", "--format=csv,noheader"],
            timeout=30,
        )
    except OSError:
        return None
    if cp.returncode != 0:
        return None
    gpus = []
    for line in cp.stdout.decode("utf-8", "replace").strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4 and parts[0].isdigit():
            sessions = int(parts[3]) if parts[3].isdigit() else None
            gpus.append({"index": int(parts[0]), "name": parts[1], "driver": parts[2], "encoder_sessions": sessions})
    return gpus


def classify_failure(stderr: str) -> str:
    """Map an ffmpeg NVENC failure to a cause (ordered: most specific first)."""
    text = stderr.lower()
    if "cannot load libnvidia-encode" in text or "libnvidia-encode.so" in text:
        return "missing_libnvidia_encode"
    if "cannot load libcuda" in text or "libcuda.so" in text:
        return "missing_libcuda"
    if "out of memory (10)" in text or "incompatible client key" in text or "session limit" in text:
        return "session_limit"
    if "no capable devices found" in text or "no nvenc capable devices" in text:
        return "no_capable_device"
    if "unknown encoder" in text:
        return "encoder_not_built"
    if "driver does not support the required nvenc api version" in text:
        return "driver_too_old"
    return "other"


def probe_gpu(gpu: int, codec: str = "h265", width: int = gl.WIDTH, height: int = gl.HEIGHT) -> Dict[str, Any]:
    """Open one NVENC session on ``gpu`` and encode 30 black frames to the null muxer."""
    fps = gl.FPS_29_08
    argv = [gl.FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
            f"color=black:s={width}x{height}:r={fps.numerator}/{fps.denominator}", "-frames:v", "30",
            *gl.nvenc_encoder_args(codec, "p4", gpu, fps), "-f", "null", "-"]
    cp = gl.run_capture(argv, timeout=120)
    stderr = cp.stderr.decode("utf-8", "replace")
    ok = cp.returncode == 0
    return {
        "gpu": gpu,
        "codec": codec,
        "encoder": ENCODERS[codec],
        "ok": ok,
        "cause": None if ok else classify_failure(stderr),
        "stderr_tail": "" if ok else "\n".join(stderr.strip().splitlines()[-6:]),
    }


def library_visible() -> bool:
    """True if the dynamic loader can see libnvidia-encode.so.1."""
    try:
        cp = gl.run_capture(["ldconfig", "-p"], timeout=20)
    except OSError:
        return False
    return b"libnvidia-encode.so.1" in cp.stdout


def probe() -> Dict[str, Any]:
    """Full G0 result dict (also used by G1 and G3 to decide whether NVENC parts can run)."""
    caps = os.environ.get("NVIDIA_DRIVER_CAPABILITIES", "")
    cap_set = {c.strip() for c in caps.split(",") if c.strip()}
    result: Dict[str, Any] = {
        "gate": "G0",
        "NVIDIA_DRIVER_CAPABILITIES": caps,
        "video_capability_declared": bool(cap_set & {"video", "all"}),
        "libnvidia_encode_visible": library_visible(),
        "probes": [],
    }
    gpus = list_gpus()
    result["gpus"] = gpus
    if not gpus:
        result["status"] = "NO GPU"
        result["detail"] = "nvidia-smi is unavailable or lists no GPU; encoder=auto would use the CPU encoder"
        return result
    for gpu in gpus:
        for codec in ("h265", "h264"):
            result["probes"].append(probe_gpu(gpu["index"], codec))
    causes = {p["cause"] for p in result["probes"] if not p["ok"]}
    if not causes:
        result["status"] = "PASS"
        result["detail"] = f"hevc_nvenc and h264_nvenc opened and encoded on {len(gpus)} GPU(s)"
    elif causes <= {"missing_libnvidia_encode", "missing_libcuda"}:
        result["status"] = gl.PENDING_EXT4
        result["detail"] = (
            "the NVENC library cannot be loaded in this container; the shepherd must add the 'video' NVIDIA "
            "driver capability (NVIDIA_DRIVER_CAPABILITIES=...,video), plan section 12b EXT-4"
        )
    else:
        result["status"] = "FAIL"
        result["detail"] = f"NVENC failed for a reason other than the missing library: {sorted(c for c in causes if c)}"
    return result


def exit_code(status: str) -> int:
    if status == "PASS":
        return gl.EXIT_PASS
    if status in (gl.PENDING_EXT4, "NO GPU"):
        return gl.EXIT_PENDING
    return gl.EXIT_FAIL


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--no-write", action="store_true", help="print the result without updating results/g0.json")
    args = ap.parse_args(argv)
    gl.enforce_guards()
    result = probe()
    result["env"] = gl.env_info(with_cv2=False)
    if not args.no_write:
        gl.write_result("g0", result)
    print(f"[g0] {result['status']}: {result['detail']}")
    for p in result["probes"]:
        print(f"[g0]   gpu {p['gpu']} {p['encoder']}: {'ok' if p['ok'] else p['cause']}")
    return exit_code(result["status"])


if __name__ == "__main__":
    sys.exit(main())
