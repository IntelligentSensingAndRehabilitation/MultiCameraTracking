#!/usr/bin/env python3
"""Gate G4: can the *processing* environment's cv2 read HEVC-in-MP4 recordings?

Plan reference: scratch/2026-12-09_rust_acquisition_plan.md, section 5.3
("Precondition, gate G4") and section 6.5 item 2 ("Downstream emulation").

This file is deliberately SELF-CONTAINED (standard library + cv2 + numpy only)
so that it can be copied, together with a "G4 kit" directory produced by
``g3_mkv_remux.py --emit-g4-kit``, into the PosePipeline processing image (or
a venv pinned to its ``pip freeze``) and run there by a human.  See
``G4_HANDOFF.md``.

It is DataJoint-free by construction:

* it never imports ``datajoint``, ``pose_pipeline`` or ``multi_camera``, and
  refuses to run if any of them is already loaded in the interpreter;
* it re-implements, as copied pure functions, exactly the cv2 calls that
  ``pose_pipeline.pipeline.VideoInfo.make`` and
  ``pose_pipeline.utils.video_format.verify_frame_count`` perform on a video
  (copied from PosePipeline commit 79fbc647, pipeline.py:107-131 and
  utils/video_format.py:114-143).

What is checked for every file listed in the kit's ``manifest.json``:

1.  ``cv2.VideoCapture`` opens the file.
2.  ``VideoInfo.make`` emulation: ``CAP_PROP_FPS`` (must be >= 1 and equal the
    expected rational within 1e-4), ``CAP_PROP_FRAME_COUNT`` and
    ``verify_frame_count`` (both must equal the expected frame count, i.e. the
    "frame count mismatch" warning path must not trigger), width and height.
3.  A full sequential decode: the number of frames read equals the expected
    count, ``CAP_PROP_POS_MSEC`` is monotonic, and the ``(serial, frame_id)``
    pixel code decoded from every frame equals the manifest's sequence (no
    dropped, duplicated or reordered frame).
4.  Random access: after ``cap.set(CAP_PROP_POS_FRAMES, k)`` the next frame
    carries frame id ``k`` (downstream code seeks by frame index).
5.  Baseline parity: when the manifest pairs an HEVC file with the mp4v file
    of the same frames (what the Python acquisition writes today), FPS, frame
    count, width and height reported by cv2 are identical for both.

Exit status: 0 = every check passed, 1 = at least one check failed,
2 = usage or environment error.  A JSON report is always written.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

_FORBIDDEN_MODULES = ("datajoint", "pose_pipeline", "multi_camera", "PySpin", "simple_pyspin")

# --------------------------------------------------------------------------- #
# Pixel code (provisional gate-local definition of the plan's section 6.5 item 5
# "(serial, frame_id) encoded in a 64x64-pixel block code, 8x8 cells, 2 levels").
# The encoder lives in gatelib.py; the decoder lives here so that this file
# stays self-contained.  WP02's oracle/pixel_code.py supersedes both.
# --------------------------------------------------------------------------- #

CODE_CELLS = 8  # cells per side
CODE_CELL_PX = 8  # pixels per cell side
CODE_SIZE_PX = CODE_CELLS * CODE_CELL_PX  # 64
CODE_LO = 16
CODE_HI = 235
CODE_SERIAL_BITS = 32
CODE_FRAME_BITS = 24
CODE_CHECK_BITS = 8


def pixel_code_checksum(serial: int, frame_id: int) -> int:
    """8-bit checksum over the 56 payload bits (CRC-8, polynomial 0x07)."""
    payload = ((serial & 0xFFFFFFFF) << CODE_FRAME_BITS) | (frame_id & 0xFFFFFF)
    crc = 0
    for shift in range(48, -8, -8):
        crc ^= (payload >> shift) & 0xFF
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    # Invert so that an all-black block (all bits 0) is not a valid code.
    return crc ^ 0xFF


def decode_pixel_code(image: Any) -> Optional[Tuple[int, int]]:
    """Decode ``(serial, frame_id)`` from the top-left 64x64 block of ``image``.

    ``image`` is a 2-D (raw/gray) or 3-D (BGR) uint8 array.  Returns ``None``
    when the block does not hold a valid code (checksum mismatch), which is
    what a black placeholder frame or a corrupt frame gives.
    """
    import numpy as np

    block = np.asarray(image)[:CODE_SIZE_PX, :CODE_SIZE_PX]
    if block.shape[0] < CODE_SIZE_PX or block.shape[1] < CODE_SIZE_PX:
        return None
    if block.ndim == 3:
        block = block.astype(np.float32).mean(axis=2)
    else:
        block = block.astype(np.float32)
    margin = CODE_CELL_PX // 4  # sample the central part of each cell
    cells = block.reshape(CODE_CELLS, CODE_CELL_PX, CODE_CELLS, CODE_CELL_PX)
    cells = cells[:, margin : CODE_CELL_PX - margin, :, margin : CODE_CELL_PX - margin]
    bits = cells.mean(axis=(1, 3)) > (CODE_LO + CODE_HI) / 2.0
    value = 0
    for bit in bits.reshape(-1):
        value = (value << 1) | int(bit)
    check = value & 0xFF
    frame_id = (value >> CODE_CHECK_BITS) & 0xFFFFFF
    serial = (value >> (CODE_CHECK_BITS + CODE_FRAME_BITS)) & 0xFFFFFFFF
    if check != pixel_code_checksum(serial, frame_id):
        return None
    return serial, frame_id


# --------------------------------------------------------------------------- #
# Copied downstream logic (PosePipeline 79fbc647).  Keep byte-for-byte in sync
# with the source; ``G4_HANDOFF.md`` tells the operator how to diff them.
# --------------------------------------------------------------------------- #


def verify_frame_count(cap: Any, reported_frames: int) -> int:
    """Copy of ``pose_pipeline.utils.video_format.verify_frame_count``."""
    import cv2

    if reported_frames <= 0:
        return 0

    # Fast path: metadata is correct if the last frame is readable
    cap.set(cv2.CAP_PROP_POS_FRAMES, reported_frames - 1)
    is_readable, _ = cap.read()
    if is_readable:
        return reported_frames

    # Verify frame 0 is readable before binary searching
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    is_readable, _ = cap.read()
    if not is_readable:
        return 0

    last_good, upper_bound = 0, reported_frames - 1
    while last_good < upper_bound:
        test_frame = (last_good + upper_bound + 1) // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, test_frame)
        is_readable, _ = cap.read()
        if is_readable:
            last_good = test_frame
        else:
            upper_bound = test_frame - 1

    return last_good + 1


def video_info_make(path: str) -> Dict[str, Any]:
    """The cv2 calls of ``VideoInfo.make`` (no DataJoint): fps, frames, w, h."""
    import cv2

    info: Dict[str, Any] = {"opened": False}
    cap = cv2.VideoCapture(path)
    try:
        info["opened"] = bool(cap.isOpened())
        if not info["opened"]:
            return info
        info["backend"] = cap.getBackendName()
        info["fps"] = fps = cap.get(cv2.CAP_PROP_FPS)
        info["fps_ge_1"] = bool(fps >= 1)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        info["reported_frames"] = frames
        confirmed = verify_frame_count(cap, frames) if frames > 0 else frames
        info["confirmed_frames"] = confirmed
        # VideoInfo.make warns and uses the confirmed count when they differ.
        info["frame_count_mismatch_warning"] = bool(frames > 0 and confirmed != frames)
        info["num_frames"] = confirmed
        info["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        info["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    return info


# --------------------------------------------------------------------------- #
# Additional decode checks
# --------------------------------------------------------------------------- #


def sequential_decode(path: str, want_codes: bool = True) -> Dict[str, Any]:
    """Read every frame in order; collect count, POS_MSEC and pixel codes."""
    import cv2

    out: Dict[str, Any] = {"decoded_frames": 0, "pos_msec_monotonic": True, "codes": []}
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            out["opened"] = False
            return out
        out["opened"] = True
        prev = None
        first_msec = None
        last_msec = None
        max_pixel_min = None
        while True:
            # video_quality_test (tests/acquisition/test_acquisition.py:127)
            # reads POS_MSEC after each successful read; do the same.
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            msec = cap.get(cv2.CAP_PROP_POS_MSEC)
            if first_msec is None:
                first_msec = msec
            if prev is not None and not msec > prev:
                out["pos_msec_monotonic"] = False
            prev = last_msec = msec
            out["decoded_frames"] += 1
            if want_codes:
                code = decode_pixel_code(frame)
                out["codes"].append(list(code) if code else None)
            peak = int(frame.max())
            max_pixel_min = peak if max_pixel_min is None else min(max_pixel_min, peak)
        out["first_pos_msec"] = first_msec
        out["last_pos_msec"] = last_msec
        out["darkest_frame_max_pixel"] = max_pixel_min
    finally:
        cap.release()
    return out


def seek_check(path: str, frame_ids: List[int], targets: List[int]) -> Dict[str, Any]:
    """``cap.set(POS_FRAMES, k)`` then ``read()`` must yield the k-th frame."""
    import cv2

    result: Dict[str, Any] = {"targets": targets, "mismatches": []}
    cap = cv2.VideoCapture(path)
    try:
        for k in targets:
            cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, frame = cap.read()
            code = decode_pixel_code(frame) if ok and frame is not None else None
            got = code[1] if code else None
            if got != frame_ids[k]:
                result["mismatches"].append({"index": k, "expected": frame_ids[k], "got": got})
    finally:
        cap.release()
    result["ok"] = not result["mismatches"]
    return result


def expected_fps(entry: Dict[str, Any]) -> float:
    return float(Fraction(entry["fps_rational"]))


def check_file(kit_dir: str, entry: Dict[str, Any], seek_samples: int, seed: int) -> Dict[str, Any]:
    """Run every G4 check on one manifest entry; returns a report dict."""
    path = os.path.join(kit_dir, entry["file"])
    report: Dict[str, Any] = {"file": entry["file"], "codec": entry.get("codec"), "checks": {}}
    checks = report["checks"]
    if not os.path.isfile(path):
        checks["exists"] = False
        report["ok"] = False
        return report
    checks["exists"] = True
    n = int(entry["frames"])
    frame_ids = entry.get("frame_ids") or list(range(n))
    serial = entry.get("serial")

    info = video_info_make(path)
    report["video_info"] = info
    checks["opens"] = bool(info.get("opened"))
    if not checks["opens"]:
        report["ok"] = False
        return report
    fps_want = expected_fps(entry)
    checks["fps_ge_1"] = bool(info["fps_ge_1"])
    checks["fps_matches"] = abs(info["fps"] - fps_want) <= 1e-4
    checks["reported_frames_exact"] = info["reported_frames"] == n
    checks["verify_frame_count_exact"] = info["confirmed_frames"] == n
    checks["no_mismatch_warning"] = not info["frame_count_mismatch_warning"]
    checks["width_height"] = [info["width"], info["height"]] == [entry["width"], entry["height"]]

    seq = sequential_decode(path)
    codes = seq.pop("codes")
    report["sequential"] = seq
    checks["decode_loop_count_exact"] = seq["decoded_frames"] == n
    checks["pos_msec_monotonic"] = bool(seq["pos_msec_monotonic"])
    want = [[serial, fid] for fid in frame_ids]
    bad = [i for i, (got, exp) in enumerate(zip(codes, want)) if got != exp]
    checks["frame_identity"] = len(codes) == n and not bad
    if bad:
        report["frame_identity_first_mismatches"] = [
            {"index": i, "expected": want[i], "got": codes[i]} for i in bad[:5]
        ]

    if n > 0:
        rng = random.Random(seed)
        targets = sorted({0, n - 1, n // 2} | {rng.randrange(n) for _ in range(min(seek_samples, n))})
        seek = seek_check(path, frame_ids, targets)
        report["seek"] = seek
        checks["seek_frame_exact"] = seek["ok"]

    report["ok"] = all(bool(v) for v in checks.values())
    return report


def environment() -> Dict[str, Any]:
    import cv2
    import numpy

    build = cv2.getBuildInformation()
    keep = ("FFMPEG", "avcodec", "avformat", "avutil", "swscale", "GStreamer", "Version control")
    lines = [ln.strip() for ln in build.splitlines() if any(k in ln for k in keep)]
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cv2": cv2.__version__,
        "numpy": numpy.__version__,
        "cv2_build_video_lines": lines,
        "OPENCV_FFMPEG_CAPTURE_OPTIONS": os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS"),
    }


def run(kit_dir: str, seek_samples: int = 8, seed: int = 20261209) -> Dict[str, Any]:
    """Run G4 on a kit directory and return the full report."""
    with open(os.path.join(kit_dir, "manifest.json"), "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    report: Dict[str, Any] = {
        "gate": "G4",
        "kit": {k: manifest.get(k) for k in ("kit_version", "created_utc", "generator", "encoder")},
        "environment": environment(),
        "files": [],
        "pairs": [],
    }
    by_name: Dict[str, Dict[str, Any]] = {}
    for entry in manifest["files"]:
        res = check_file(kit_dir, entry, seek_samples, seed)
        res["role"] = entry.get("role")
        report["files"].append(res)
        by_name[entry["file"]] = res

    # Baseline parity: cv2 must report the same properties for HEVC and mp4v.
    for entry in manifest["files"]:
        base = entry.get("mp4v_baseline")
        if not base or base not in by_name:
            continue
        a, b = by_name[entry["file"]].get("video_info", {}), by_name[base].get("video_info", {})
        keys = ("fps", "reported_frames", "confirmed_frames", "width", "height")
        diff = {k: [a.get(k), b.get(k)] for k in keys if a.get(k) != b.get(k)}
        report["pairs"].append({"hevc": entry["file"], "mp4v": base, "equal": not diff, "diff": diff})

    # Only files whose role is "required" gate the result; "informative" ones
    # (e.g. the .mkv originals, which DataJoint never sees) are reported only.
    required = [f for f in report["files"] if f.get("role") != "informative"]
    report["status"] = (
        "PASS"
        if required and all(f["ok"] for f in required) and all(p["equal"] for p in report["pairs"])
        else "FAIL"
    )
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("kit_dir", help="directory holding manifest.json and the kit's video files")
    parser.add_argument("--report", default=None, help="where to write the JSON report (default: <kit_dir>/g4_report.json)")
    parser.add_argument("--seek-samples", type=int, default=8)
    parser.add_argument(
        "--label",
        default="unspecified",
        help="free text naming the environment (e.g. 'posepipeline image sha256:...'); recorded in the report",
    )
    args = parser.parse_args(argv)

    loaded = [m for m in _FORBIDDEN_MODULES if m in sys.modules]
    if loaded:
        print(f"G4 refuses to run: forbidden modules already imported: {loaded}", file=sys.stderr)
        return 2
    try:
        import cv2  # noqa: F401
    except ImportError as err:
        print(f"G4 needs cv2 (the processing environment's own build): {err}", file=sys.stderr)
        return 2
    if not os.path.isfile(os.path.join(args.kit_dir, "manifest.json")):
        print(f"no manifest.json in {args.kit_dir}; create the kit with g3_mkv_remux.py --emit-g4-kit", file=sys.stderr)
        return 2

    report = run(args.kit_dir, seek_samples=args.seek_samples)
    report["environment"]["label"] = args.label
    loaded = [m for m in _FORBIDDEN_MODULES if m in sys.modules]
    report["forbidden_modules_loaded"] = loaded
    if loaded:
        report["status"] = "FAIL"

    out = args.report or os.path.join(args.kit_dir, "g4_report.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, sort_keys=True)
        fh.write("\n")

    for f in report["files"]:
        failed = [k for k, v in f["checks"].items() if not v]
        tag = "ok  " if f["ok"] else "FAIL"
        role = f.get("role") or "required"
        print(f"[{tag}] {f['file']} ({role})" + (f"  failed: {', '.join(failed)}" if failed else ""))
    for p in report["pairs"]:
        print(f"[{'ok  ' if p['equal'] else 'FAIL'}] cv2 properties equal: {p['hevc']} vs {p['mp4v']} {p['diff'] or ''}")
    print(f"G4 {report['status']}  cv2 {report['environment']['cv2']}  report: {out}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
