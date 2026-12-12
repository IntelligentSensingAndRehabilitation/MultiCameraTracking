#!/usr/bin/env python3
"""Gate G3: the MKV/H.265 container contract, the MKV -> MP4 remux, and rollover.

Plan: section 5.3 ("MKV -> MP4 remux ... with exact CFR timing"), section 6.4
("One contract for both", "Packet routing across segments", "Timing"),
section 6.5, section 11 WP01 row.

What it does (libx265 now; the ``hevc_nvenc`` half runs once G0 passes, and is
otherwise recorded as ``pending EXT-4``):

1. **MKV table.**  Encodes pixel-coded frames with the section 6.4 contract
   through the ffmpeg CLI (a stand-in for the Rust writer, same libavcodec and
   libavformat) and checks: Matroska, HEVC Main, yuv420p, no B-frames, frame
   count, frame rate, ``DefaultDuration``, the ``MCT_*`` tags, IDR first, and
   what cv2 reports and decodes (count, FPS, ``(serial, frame_id)`` sequence).
2. **mp4v baseline.**  Writes the same frames with ``cv2.VideoWriter('mp4v')``
   exactly as the Python acquisition does, and reads its timing (time base,
   track timescale, ``stts``).  That is the target the remux must reproduce.
3. **Remux recipes.**  Evaluates the candidate recipes of section 5.3 and
   checks each against the acceptance rule: ``nb_frames`` (mp4) equals
   ``-count_frames`` (mkv); the ``stts`` box has a single entry equal to the
   baseline's; ``time_base``, ``r_frame_rate`` and ``avg_frame_rate`` equal the
   baseline's; cv2 reports the baseline's FPS and frame count; the elementary
   stream is bit-identical (lossless); frame identity is preserved.  A long
   low-resolution clip (20,000 frames) exposes timestamp drift that short
   clips hide.  The first recipe (in the plan's order of preference) that
   passes everything is the chosen recipe.
4. **Rollover.**  One encoder context, forced IDR at each segment start, packets
   split into separate MKVs (ffmpeg's segment muxer, the CLI equivalent of the
   segment-tag routing of section 6.4) at segment lengths 2, 3 and 150: per-file
   decoded counts, frame identity across files, and the chosen remux on every
   segment.
5. **G4 kit.**  ``--emit-g4-kit DIR`` writes the files and ``manifest.json`` that
   ``g4_processing_decode.py`` needs in the processing image.

Skipped in the first pass (plan section 14.3): the DV16 ``encfail`` case and
G3-SRI.

The mp4v baseline depends on the cv2 build.  Until the production
``pip freeze`` is provided (D11) the baseline comes from this container's cv2
and every baseline-dependent number is PROVISIONAL.

Result: ``results/g3.json``.  Temp media is deleted; the G4 kit is kept.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g0_nvenc_probe as g0  # noqa: E402
import g4_processing_decode as g4  # noqa: E402
import gatelib as gl  # noqa: E402

SERIAL = 99000003  # synthetic serial carried in the pixel code
SEGMENT_LENGTHS = (2, 3, 150)
#: frames fed for each rollover length: a short tail segment in every case
SEGMENT_TOTALS = {2: 7, 3: 10, 150: 310}
X265_CRF = 24.0
RECIPE_ORDER = ("A_rawhevc_framerate", "B_setts_on_mkv", "C_input_r", "A2_rawhevc_framerate_setts")

RECIPE_NOTES = {
    "A_rawhevc_framerate": "plan 5.3 recipe 1: mkv -> Annex-B pipe -> '-f hevc -framerate R' -> mp4",
    "B_setts_on_mkv": "plan 5.3 recipe 2: '-bsf:v setts=ts=N*delta' on the mkv, single process "
                      "(ffmpeg 4.4.2's setts has no 'duration' option, so the last sample keeps the mkv's "
                      "millisecond-quantised duration)",
    "C_input_r": "single process: input option '-r R' on the mkv, stream copy",
    "A2_rawhevc_framerate_setts": "recipe 1 plus '-bsf:v setts=ts=N*delta' on the mp4 stage: the raw-HEVC demuxer "
                                  "supplies exact per-packet durations and setts supplies drift-free timestamps",
}


def sample_delta(fps: Fraction, timescale: int) -> Optional[int]:
    """Ticks per frame at the MP4 track timescale, or ``None`` if it is not an integer.

    Measured on ffmpeg 4.4.2: an output ``setts`` expression is evaluated in the
    muxer's stream time base (1/timescale), so ``ts=N*delta`` is exact CFR when
    ``delta = timescale * den / num`` is an integer.  With the timescale movenc
    and OpenCV derive (``num * 2^k >= 10000``) it always is: ``den * 2^k``.
    """
    delta = Fraction(timescale) * fps.denominator / fps.numerator
    return int(delta) if delta.denominator == 1 else None


# --------------------------------------------------------------------------- #
# Frame sources
# --------------------------------------------------------------------------- #


def full_res_frames(n: int) -> Iterator[Tuple[Any, bytes]]:
    """(BGR, I420 bytes) of pixel-coded scene frames at 2048x1536."""
    gen = gl.SceneGenerator(period=120)
    noise = gl.NoiseModel()
    for i in range(n):
        raw = gen.bayer(i, noise)
        gl.encode_pixel_code(raw, SERIAL, i)
        bgr = gl.demosaic_bgr(raw)
        yield bgr, gl.bgr_to_i420(bgr).tobytes()


def small_frames(n: int, width: int, height: int) -> Iterator[Tuple[Any, bytes]]:
    """Cheap pixel-coded frames (a moving gray ramp) for the long timing clip."""
    import numpy as np

    ramp = np.linspace(40, 200, width, dtype=np.float32)[None, :].repeat(height, axis=0)
    for i in range(n):
        gray = np.roll(ramp, i * 3, axis=1).astype(np.uint8)
        bgr = np.dstack([gray, gray, gray])
        gl.encode_pixel_code(bgr, SERIAL, i)
        yield bgr, gl.bgr_to_i420(bgr).tobytes()


# --------------------------------------------------------------------------- #
# Sinks: every clip is generated once and fed to all of its writers
# --------------------------------------------------------------------------- #


class Mp4vSink:
    """The Python acquisition's writer: ``cv2.VideoWriter(..., 'mp4v', fps, (w, h))``."""

    def __init__(self, path: Path, fps: float, size: Tuple[int, int], limit: int):
        import cv2

        self.path, self.limit, self.count = path, limit, 0
        self._writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self._writer.isOpened():
            raise RuntimeError(f"cv2.VideoWriter could not open {path} (mp4v)")

    def write(self, bgr: Any, _i420: bytes) -> None:
        if self.count < self.limit:
            self._writer.write(bgr)
            self.count += 1

    def close(self) -> None:
        self._writer.release()


def encoder_args(encoder: str, fps: Fraction) -> List[str]:
    if encoder == "libx265":
        return gl.cpu_encoder_args("h265", "ultrafast", X265_CRF, fps)
    if encoder == "hevc_nvenc":
        return gl.nvenc_encoder_args("h265", "p4", 0, fps)
    raise ValueError(f"unsupported G3 encoder {encoder!r}")


class EncoderSink:
    """One encoder context fed over a pipe; a single MKV or a rollover series of MKVs."""

    def __init__(self, out: Path, fps: Fraction, size: Tuple[int, int], limit: int, encoder: str,
                 segment_len: Optional[int] = None):
        self.out, self.limit, self.count, self.segment_len = out, limit, 0, segment_len
        self._log = open(str(out) + ".stderr", "wb")
        rate = f"{fps.numerator}/{fps.denominator}"
        tags = ["-metadata", f"MCT_FPS_RATIONAL={rate}", "-metadata", f"MCT_ENCODER={encoder}", "-metadata", "MCT_CODEC=h265"]
        argv = [gl.FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                "-video_size", f"{size[0]}x{size[1]}", "-framerate", rate, "-i", "pipe:0", "-an", *encoder_args(encoder, fps), *tags]
        if segment_len:
            # Forced IDR on the first frame of every segment, one encoder for all
            # segments; the segment muxer routes packets to the file they belong to.
            boundaries = ",".join(str(k) for k in range(segment_len, limit, segment_len))
            argv += ["-force_key_frames", f"expr:eq(mod(n,{segment_len}),0)", "-f", "segment", "-segment_format", "matroska",
                     "-reset_timestamps", "1"]
            if boundaries:
                argv += ["-segment_frames", boundaries]
            argv += [str(out)]
        else:
            argv += ["-f", "matroska", str(out)]
        self.argv = argv
        self._proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._log)

    def write(self, _bgr: Any, i420: bytes) -> None:
        if self.count < self.limit:
            self._proc.stdin.write(i420)
            self.count += 1
            if self.count == self.limit:
                self._proc.stdin.close()

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self._proc.stdin.close()
        rc = self._proc.wait(timeout=600)
        self._log.close()
        err = Path(str(self.out) + ".stderr")
        text = err.read_text(errors="replace")
        err.unlink(missing_ok=True)
        if rc != 0:
            raise RuntimeError(f"ffmpeg encoder exited {rc}: {text[-600:]}")

    def segment_files(self) -> List[Path]:
        """Rollover outputs in order (the pattern uses %04d)."""
        files, i = [], 0
        while True:
            p = Path(str(self.out) % i)
            if not p.is_file():
                return files
            files.append(p)
            i += 1


def feed(frames: Iterator[Tuple[Any, bytes]], sinks: Sequence[Any]) -> None:
    try:
        for bgr, i420 in frames:
            for sink in sinks:
                sink.write(bgr, i420)
    finally:
        errors = []
        for sink in sinks:
            try:
                sink.close()
            except Exception as err:  # close the rest before reporting
                errors.append(err)
        if errors:
            raise errors[0]


# --------------------------------------------------------------------------- #
# Remux recipes (section 5.3)
# --------------------------------------------------------------------------- #


def _mp4_out_args(timescale: int, tmp: Path) -> List[str]:
    return ["-c", "copy", "-tag:v", "hvc1", "-video_track_timescale", str(timescale), "-movflags", "+faststart",
            "-f", "mp4", "-y", str(tmp)]


def remux(recipe: str, mkv: Path, mp4: Path, fps: Fraction, timescale: int) -> Dict[str, Any]:
    """Run one recipe; the result is renamed into place atomically on success."""
    rate = f"{fps.numerator}/{fps.denominator}"
    tmp = mp4.with_name(mp4.name + ".tmp")
    base = [gl.FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error"]
    commands: List[List[str]]
    delta = sample_delta(fps, timescale)
    if delta is None and recipe in ("B_setts_on_mkv", "A2_rawhevc_framerate_setts"):
        return {"recipe": recipe, "ran": False, "commands": [],
                "stderr_tail": f"timescale {timescale} is not a multiple of the frame-rate numerator {fps.numerator}"}
    if recipe in ("A_rawhevc_framerate", "A2_rawhevc_framerate_setts"):
        first = [*base, "-i", str(mkv), "-map", "0:v:0", "-c", "copy", "-bsf:v", "hevc_mp4toannexb", "-f", "hevc", "pipe:1"]
        second = [*base, "-f", "hevc", "-framerate", rate, "-i", "pipe:0"]
        if recipe == "A2_rawhevc_framerate_setts":
            second += ["-bsf:v", f"setts=ts=N*{delta}"]
        second += _mp4_out_args(timescale, tmp)
        commands = [first, second]
        p1 = subprocess.Popen(first, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        p2 = subprocess.Popen(second, stdin=p1.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        p1.stdout.close()
        err2 = p2.communicate(timeout=900)[1]
        err1 = p1.stderr.read()
        p1.wait(timeout=60)
        rc, stderr = (p1.returncode or p2.returncode), (err1 + err2)
    elif recipe == "B_setts_on_mkv":
        cmd = [*base, "-i", str(mkv), "-map", "0:v:0", "-bsf:v", f"setts=ts=N*{delta}",
               *_mp4_out_args(timescale, tmp)]
        commands = [cmd]
        cp = gl.run_capture(cmd, timeout=900)
        rc, stderr = cp.returncode, cp.stderr
    elif recipe == "C_input_r":
        cmd = [*base, "-r", rate, "-i", str(mkv), "-map", "0:v:0", *_mp4_out_args(timescale, tmp)]
        commands = [cmd]
        cp = gl.run_capture(cmd, timeout=900)
        rc, stderr = cp.returncode, cp.stderr
    else:
        raise ValueError(f"unknown remux recipe {recipe!r}")
    ok = rc == 0 and tmp.is_file()
    if ok:
        os.replace(tmp, mp4)
    else:
        tmp.unlink(missing_ok=True)
    return {"recipe": recipe, "ran": ok, "stderr_tail": stderr.decode("utf-8", "replace")[-300:] if not ok else "",
            "commands": [" ".join(c).replace(str(mkv), "x.mkv").replace(str(tmp), "tmp.mp4") for c in commands]}


# --------------------------------------------------------------------------- #
# Probing and checks
# --------------------------------------------------------------------------- #


def probe_file(path: Path, serial: int, with_frames: bool = False) -> Dict[str, Any]:
    """Everything G3 looks at in one file: ffprobe, container timing boxes, cv2."""
    st = gl.ffprobe_stream(path, count_frames=True, frames=with_frames)
    fmt = st.pop("format", {})
    out: Dict[str, Any] = {
        "bytes": path.stat().st_size,
        "format_name": fmt.get("format_name"),
        "format_tags": {k: v for k, v in (fmt.get("tags") or {}).items() if k.upper().startswith("MCT_")},
        "format_duration": fmt.get("duration"),
        **{k: st.get(k) for k in ("codec_name", "profile", "pix_fmt", "width", "height", "has_b_frames", "time_base",
                                  "r_frame_rate", "avg_frame_rate", "nb_frames", "nb_read_frames", "duration_ts",
                                  "codec_tag_string", "color_range", "color_space")},
    }
    if with_frames:
        frames = st.get("frames", [])
        out["pict_types"] = "".join(f.get("pict_type", "?") for f in frames)
        out["key_frame_indices"] = [i for i, f in enumerate(frames) if f.get("key_frame") == 1]
        pts = [int(f["pkt_pts"]) for f in frames if str(f.get("pkt_pts", "")).lstrip("-").isdigit()]
        deltas = sorted({b - a for a, b in zip(pts, pts[1:])})
        out["pts_deltas"] = deltas
        out["first_pts"] = pts[0] if pts else None
    if "mp4" in (out["format_name"] or ""):
        out["mp4"] = gl.parse_mp4_timing(path)
    if "matroska" in (out["format_name"] or ""):
        out["mkv"] = gl.parse_mkv_timing(path)
    info = g4.video_info_make(str(path))
    seq = g4.sequential_decode(str(path))
    codes = seq.pop("codes")
    out["cv2"] = {**info, **seq}
    out["frame_ids"] = [c[1] if c and c[0] == serial else None for c in codes]
    return out


def _count(p: Dict[str, Any]) -> Optional[int]:
    value = p.get("nb_read_frames")
    return int(value) if value is not None else None


def _summary(p: Dict[str, Any]) -> Dict[str, Any]:
    """The table row kept in the result file (drops or shortens the long per-frame lists)."""
    keep = {k: v for k, v in p.items() if k not in ("frame_ids", "pict_types")}
    if "pict_types" in p:
        types = p["pict_types"]
        keep["pict_type_counts"] = {t: types.count(t) for t in sorted(set(types))}
    if len(keep.get("key_frame_indices") or []) > 16:
        keep["key_frame_count"] = len(keep["key_frame_indices"])
        keep["key_frame_indices"] = keep["key_frame_indices"][:16]
    if keep.get("mp4") and keep["mp4"].get("stts") is not None:
        # An inexact remux writes thousands of stts entries; keep the count and the head.
        keep["mp4"] = {**keep["mp4"], "stts_entry_count": len(keep["mp4"]["stts"]), "stts": keep["mp4"]["stts"][:8]}
    return keep


def check_mkv(p: Dict[str, Any], fps: Fraction, n: int, size: Tuple[int, int], expect_ids: List[int], encoder: str,
              gop: int, forced_key_every: Optional[int] = None) -> Dict[str, bool]:
    """Section 6.4 / 6.5 contract checks on one MKV."""
    want_rate = float(fps)
    rate = lambda s: float(Fraction(s)) if s and s != "0/0" else 0.0  # noqa: E731
    checks = {
        "matroska": "matroska" in (p["format_name"] or ""),
        "hevc_main_yuv420p": p["codec_name"] == "hevc" and p["profile"] == "Main" and p["pix_fmt"] == "yuv420p",
        "geometry": [p["width"], p["height"]] == list(size),
        "has_b_frames_0": p["has_b_frames"] == 0,
        "count_frames": _count(p) == n,
        "tags": p["format_tags"].get("MCT_FPS_RATIONAL") == f"{fps.numerator}/{fps.denominator}"
        and p["format_tags"].get("MCT_ENCODER") == encoder and p["format_tags"].get("MCT_CODEC") == "h265",
        "timestamp_scale_1ms": p["mkv"]["timestamp_scale_ns"] == 1_000_000,
        "cv2_decode_count": p["cv2"]["decoded_frames"] == n,
        "frame_identity": p["frame_ids"] == expect_ids,
        "vui_tv_smpte170m": p.get("color_range") == "tv" and p.get("color_space") == "smpte170m",
    }
    if n >= 2:
        # A one-frame file has no rate to measure; libavformat reports it loosely.
        checks["frame_rate"] = abs(rate(p["r_frame_rate"]) - want_rate) <= 1e-4 and abs(rate(p["avg_frame_rate"]) - want_rate) <= 1e-2
        checks["default_duration_exact"] = p["mkv"]["default_duration_ns"] in (
            int(1e9 * fps.denominator // fps.numerator), int(round(1e9 * fps.denominator / fps.numerator)))
        checks["cv2_fps"] = abs(p["cv2"]["fps"] - want_rate) <= 1e-4
        checks["cv2_frame_count"] = p["cv2"]["reported_frames"] == n and p["cv2"]["confirmed_frames"] == n
    if "pict_types" in p:
        types = p["pict_types"]
        checks["no_b_frames"] = "B" not in types
        checks["first_frame_is_key"] = bool(p["key_frame_indices"]) and p["key_frame_indices"][0] == 0
        if forced_key_every is None:
            # Closed GOP of g = round(fps): a key frame exactly every g frames.
            checks["key_every_gop"] = p["key_frame_indices"] == list(range(0, n, gop))
    return checks


def lossless_evidence(mkv: Path, mp4: Path) -> Dict[str, Any]:
    """Proof that a remux changed only the container: identical slices, identical decode."""
    a, b = gl.vcl_nal_md5(mkv), gl.vcl_nal_md5(mp4)
    return {"vcl_nals": [a["vcl_nals"], b["vcl_nals"]], "vcl_nal_md5_equal": a == b,
            "decoded_md5_equal": gl.decoded_md5(mkv) == gl.decoded_md5(mp4)}


def check_remux(mp4: Dict[str, Any], mkv: Dict[str, Any], base: Optional[Dict[str, Any]], n: int, expect_ids: List[int],
                lossless: Dict[str, Any], fps: Fraction) -> Dict[str, bool]:
    """Section 5.3 step 3 acceptance for one remuxed file (``base`` = mp4v of the same frames)."""
    timing = mp4.get("mp4") or {}
    stts = timing.get("stts") or []
    checks = {
        "nb_frames_equals_mkv_count": str(mp4["nb_frames"]) == str(_count(mkv)) == str(n),
        "stts_single_entry": len(stts) == 1 and stts[0][0] == n,
        "hvc1_faststart": timing.get("sample_entry") == "hvc1" and bool(timing.get("moov_before_mdat")),
        "lossless_identical_slices": bool(lossless["vcl_nal_md5_equal"]) and lossless["vcl_nals"][0] >= n,
        "lossless_identical_decode": bool(lossless["decoded_md5_equal"]),
        "cv2_decode_count": mp4["cv2"]["decoded_frames"] == n,
        "cv2_frame_count": mp4["cv2"]["reported_frames"] == n and mp4["cv2"]["confirmed_frames"] == n,
        "frame_identity": mp4["frame_ids"] == expect_ids,
        "pos_msec_monotonic": bool(mp4["cv2"]["pos_msec_monotonic"]) or n < 2,
    }
    if stts:
        # Exact CFR: delta / timescale must be exactly den / num.
        checks["stts_delta_exact"] = Fraction(stts[0][1], timing["media_timescale"]) == 1 / fps
    if base is not None:
        b = base.get("mp4") or {}
        checks.update({
            "stts_equals_mp4v": stts == (b.get("stts") or None),
            "timescale_equals_mp4v": timing.get("media_timescale") == b.get("media_timescale"),
            "time_base_equals_mp4v": mp4["time_base"] == base["time_base"],
            "r_frame_rate_equals_mp4v": mp4["r_frame_rate"] == base["r_frame_rate"],
            "avg_frame_rate_equals_mp4v": mp4["avg_frame_rate"] == base["avg_frame_rate"],
            "cv2_fps_equals_mp4v": mp4["cv2"]["fps"] == base["cv2"]["fps"],
            "cv2_frame_count_equals_mp4v": mp4["cv2"]["reported_frames"] == base["cv2"]["reported_frames"],
        })
    return checks


def all_ok(checks: Dict[str, bool]) -> bool:
    return all(bool(v) for v in checks.values())


def failed(checks: Dict[str, bool]) -> List[str]:
    return [k for k, v in checks.items() if not v]


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #


def run_clip(name: str, work: Path, frames: Callable[[], Iterator[Tuple[Any, bytes]]], n: int, fps_float: float,
             size: Tuple[int, int], encoder: str, segment_lengths: Sequence[int], log: Callable[[str], None],
             keep: Dict[str, Path]) -> Dict[str, Any]:
    """One clip: mp4v baseline + MKV (+ rollover series), all recipes on the MKV."""
    fps = gl.cv_fps_rational(fps_float)
    gop = int(round(float(fps)))
    ids = list(range(n))
    base_path = work / f"{name}.mp4v.mp4"
    mkv_path = work / f"{name}.{encoder}.mkv"
    sinks: List[Any] = [Mp4vSink(base_path, fps_float, size, n), EncoderSink(mkv_path, fps, size, n, encoder)]
    seg_sinks: Dict[int, EncoderSink] = {}
    for length in segment_lengths:
        total = min(n, SEGMENT_TOTALS[length])
        seg_sinks[length] = EncoderSink(work / f"{name}.{encoder}.seg{length}.%04d.mkv", fps, size, total, encoder, length)
        sinks.append(seg_sinks[length])
    log(f"{name}: generating and encoding {n} frames at {size[0]}x{size[1]}, {fps_float} fps ({fps}), {encoder}")
    feed(frames(), sinks)

    base = probe_file(base_path, SERIAL)
    mkv = probe_file(mkv_path, SERIAL, with_frames=True)
    mkv_checks = check_mkv(mkv, fps, n, size, ids, encoder, gop)
    timescale = (base.get("mp4") or {}).get("media_timescale")
    case: Dict[str, Any] = {
        "name": name, "encoder": encoder, "frames": n, "fps_float": fps_float, "fps_rational": f"{fps.numerator}/{fps.denominator}",
        "geometry": list(size),
        "baseline_mp4v": _summary(base),
        "baseline_checks": {
            "rational_as_predicted": base["r_frame_rate"] == f"{fps.numerator}/{fps.denominator}",
            "stts_single_entry": len((base.get("mp4") or {}).get("stts") or []) == 1,
            "cv2_frame_count": base["cv2"]["reported_frames"] == n and base["cv2"]["decoded_frames"] == n,
            "frame_identity": base["frame_ids"] == ids,
        },
        "mkv": _summary(mkv), "mkv_checks": mkv_checks, "remux": {}, "rollover": {},
        "mp4v_timescale": timescale,
    }
    log(f"{name}: mkv {'ok' if all_ok(mkv_checks) else 'FAILED ' + str(failed(mkv_checks))}; "
        f"mp4v baseline time_base {base['time_base']} timescale {timescale} stts {(base.get('mp4') or {}).get('stts')}")

    for recipe in RECIPE_ORDER:
        out = work / f"{name}.{encoder}.{recipe}.mp4"
        run = remux(recipe, mkv_path, out, fps, timescale)
        entry: Dict[str, Any] = {"commands": run["commands"], "note": RECIPE_NOTES[recipe], "ran": run["ran"]}
        if run["ran"]:
            probe = probe_file(out, SERIAL)
            checks = check_remux(probe, mkv, base, n, ids, lossless_evidence(mkv_path, out), fps)
            entry.update({"file": _summary(probe), "checks": checks, "ok": all_ok(checks), "failed": failed(checks)})
            keep[f"{name}.{recipe}"] = out
        else:
            entry.update({"ok": False, "failed": ["ffmpeg_error"], "stderr_tail": run["stderr_tail"]})
        case["remux"][recipe] = entry
        log(f"{name}: remux {recipe}: {'ok' if entry['ok'] else 'FAILED ' + str(entry['failed'])}")

    for length, sink in seg_sinks.items():
        total = sink.limit
        files = sink.segment_files()
        want_counts = [min(length, total - s) for s in range(0, total, length)]
        segs, counts, ident_ok, seg_ok = [], [], True, True
        for index, path in enumerate(files):
            p = probe_file(path, SERIAL, with_frames=True)
            want_ids = list(range(index * length, min(total, (index + 1) * length)))
            c = check_mkv(p, fps, len(want_ids), size, want_ids, encoder, gop, forced_key_every=length)
            counts.append(_count(p))
            ident_ok &= p["frame_ids"] == want_ids
            seg_ok &= all_ok(c)
            segs.append({"file": path.name, "frames": _count(p), "first_pts": p.get("first_pts"), "failed": failed(c),
                         "key_frame_indices": p.get("key_frame_indices"), "probe": p, "path": path, "ids": want_ids})
        case["rollover"][str(length)] = {
            "frames_fed": total, "expected_counts": want_counts, "decoded_counts": counts,
            "counts_ok": counts == want_counts, "frame_identity_ok": bool(ident_ok and len(files) == len(want_counts)),
            "segment_contract_ok": bool(seg_ok), "segments": segs,
        }
        log(f"{name}: rollover L={length}: counts {counts if len(counts) <= 6 else str(counts[:3]) + '...'} "
            f"{'ok' if counts == want_counts and ident_ok and seg_ok else 'FAILED'}")
    keep[f"{name}.baseline"] = base_path
    keep[f"{name}.mkv"] = mkv_path
    case["_base_probe"] = base
    return case


def remux_segments(case: Dict[str, Any], recipe: str, work: Path, keep: Dict[str, Path], log) -> None:
    """Apply the chosen recipe to every rollover segment and check it."""
    fps = Fraction(case["fps_rational"])
    for length, roll in case["rollover"].items():
        ok = True
        for seg in roll["segments"]:
            path: Path = seg.pop("path")
            probe = seg.pop("probe")
            ids = seg.pop("ids")
            out = path.with_suffix(".mp4")
            run = remux(recipe, path, out, fps, case["mp4v_timescale"])
            if not run["ran"]:
                seg["remux_failed"], ok = ["ffmpeg_error"], False
                continue
            p = probe_file(out, SERIAL)
            checks = check_remux(p, probe, None, len(ids), ids, lossless_evidence(path, out), fps)
            seg["remux_failed"] = failed(checks)
            seg["remux_stts"] = (p.get("mp4") or {}).get("stts")
            seg["remux_cv2"] = {k: p["cv2"].get(k) for k in ("fps", "reported_frames", "confirmed_frames", "decoded_frames")}
            ok &= all_ok(checks)
            keep[f"{case['name']}.seg{length}.{seg['file']}"] = out
        roll["remux_recipe"] = recipe
        roll["remux_ok"] = bool(ok)
        log(f"{case['name']}: rollover L={length}: remux of every segment with {recipe}: {'ok' if ok else 'FAILED'}")


def emit_g4_kit(kit_dir: Path, cases: List[Dict[str, Any]], recipe: str, keep: Dict[str, Path], encoder: str) -> Dict[str, Any]:
    """Copy the files G4 needs and write its manifest."""
    kit_dir = gl.checked_workdir(kit_dir)
    if kit_dir.exists():
        shutil.rmtree(kit_dir)
    kit_dir.mkdir(parents=True)
    files: List[Dict[str, Any]] = []

    def add(src: Path, name: str, case: Dict[str, Any], n: int, ids: List[int], role: str, codec: str, **extra: Any) -> None:
        shutil.copyfile(src, kit_dir / name)
        files.append({"file": name, "codec": codec, "role": role, "frames": n, "frame_ids": ids, "serial": SERIAL,
                      "fps_rational": case["fps_rational"], "width": case["geometry"][0], "height": case["geometry"][1], **extra})

    for case in cases:
        n, name = case["frames"], case["name"]
        ids = list(range(n))
        add(keep[f"{name}.baseline"], f"{name}.mp4v.mp4", case, n, ids, "required", "mp4v")
        add(keep[f"{name}.{recipe}"], f"{name}.hevc.mp4", case, n, ids, "required", "hevc", mp4v_baseline=f"{name}.mp4v.mp4")
        add(keep[f"{name}.mkv"], f"{name}.hevc.mkv", case, n, ids, "informative", "hevc")
        for length, roll in case["rollover"].items():
            for index, seg in enumerate(roll["segments"]):
                src = keep.get(f"{name}.seg{length}.{seg['file']}")
                if src is None:
                    continue
                first = index * int(length)
                seg_ids = list(range(first, first + seg["frames"]))
                # One-frame files are an edge of the count model (a 1-frame camera);
                # cv2 cannot derive a frame rate from them, so they do not gate G4.
                role = "required" if seg["frames"] >= 2 else "informative"
                add(src, f"{name}.seg{length}.{index:04d}.hevc.mp4", case, seg["frames"], seg_ids, role, "hevc")
    manifest = {"kit_version": 1, "created_utc": gl.utc_now(), "generator": "rust_acquisition/gates/g3_mkv_remux.py",
                "encoder": encoder, "remux_recipe": recipe, "files": files}
    import json

    (kit_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    shutil.copyfile(Path(__file__).with_name("g4_processing_decode.py"), kit_dir / "g4_processing_decode.py")
    size = sum(p.stat().st_size for p in kit_dir.iterdir())
    return {"dir": str(kit_dir), "files": len(files), "bytes": size}


def run_encoder(encoder: str, args: argparse.Namespace, work: Path, log) -> Dict[str, Any]:
    keep: Dict[str, Path] = {}
    size = (gl.WIDTH, gl.HEIGHT)
    cases: List[Dict[str, Any]] = []
    # Main clip at the production rate, with the rollover series.
    cases.append(run_clip("fps2908_full", work, lambda: full_res_frames(args.frames), args.frames, 29.08, size, encoder,
                          SEGMENT_LENGTHS, log, keep))
    # Other configured rates (YAML frame_rate 30 and 60).
    for fps_float in (30.0, 60.0):
        tag = f"fps{int(fps_float)}_full"
        cases.append(run_clip(tag, work, lambda: full_res_frames(args.short_frames), args.short_frames, fps_float, size,
                              encoder, (), log, keep))
    # Long clip: timestamp drift only shows after hundreds to thousands of frames.
    small = (args.long_width, args.long_height)
    cases.append(run_clip("fps2908_long", work, lambda: small_frames(args.long_frames, *small), args.long_frames, 29.08,
                          small, encoder, (), log, keep))

    recipes = {r: all(c["remux"][r]["ok"] for c in cases) for r in RECIPE_ORDER}
    chosen = next((r for r in RECIPE_ORDER if recipes[r]), None)
    if chosen:
        for case in cases:
            remux_segments(case, chosen, work, keep, log)
    else:
        for case in cases:
            for roll in case["rollover"].values():
                for seg in roll["segments"]:
                    for key in ("path", "probe", "ids"):
                        seg.pop(key, None)
    kit = None
    if chosen and args.emit_g4_kit and encoder == "libx265":
        kit = emit_g4_kit(Path(args.emit_g4_kit), cases, chosen, keep, encoder)
        log(f"G4 kit: {kit['files']} files, {kit['bytes'] / 1e6:.1f} MB in {kit['dir']}")
    for case in cases:
        case.pop("_base_probe", None)

    mkv_ok = all(all_ok(c["mkv_checks"]) for c in cases)
    base_ok = all(all_ok(c["baseline_checks"]) for c in cases)
    roll_ok = all(r["counts_ok"] and r["frame_identity_ok"] and r["segment_contract_ok"] and r.get("remux_ok", False)
                  for c in cases for r in c["rollover"].values())
    status = "PASS" if (mkv_ok and base_ok and roll_ok and chosen) else "FAIL"
    return {"encoder": encoder, "status": status, "mkv_contract_ok": mkv_ok, "mp4v_baseline_ok": base_ok,
            "rollover_ok": roll_ok, "recipes_pass_all_cases": recipes, "chosen_remux_recipe": chosen,
            "chosen_remux_note": RECIPE_NOTES.get(chosen or "", ""), "cases": cases, "g4_kit": kit}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--frames", type=int, default=310, help="frames of the main 29.08 fps clip (>= 310 for L=150 rollover)")
    ap.add_argument("--short-frames", type=int, default=60, help="frames of the 30 and 60 fps clips")
    ap.add_argument("--long-frames", type=int, default=20000, help="frames of the low-resolution drift clip")
    ap.add_argument("--long-width", type=int, default=320)
    ap.add_argument("--long-height", type=int, default=240)
    ap.add_argument("--emit-g4-kit", default=str(gl.TEST_DATA_ROOT / "g4_kit"), metavar="DIR",
                    help="where to write the G4 kit ('' to skip)")
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--result-name", default="g3")
    args = ap.parse_args(argv)
    if args.frames < max(SEGMENT_TOTALS.values()):
        ap.error(f"--frames must be >= {max(SEGMENT_TOTALS.values())}")

    gl.enforce_guards()
    log = lambda msg: print(f"[g3] {msg}", flush=True)  # noqa: E731
    result: Dict[str, Any] = {
        "gate": "G3", "env": gl.env_info(),
        "provisional": ["the mp4v baseline is written by this container's cv2, not the production image's (D11 pending)",
                        "the MKVs are written by the ffmpeg CLI as a stand-in for the Rust writer (WP31/WP32 re-check with video_equiv.py)"],
        "skipped_first_pass": {"DV16 encfail case": "deferred (plan 14.3, X5)", "G3-SRI": "deferred (plan 14.3, X1)"},
        "encoders": {},
    }
    with gl.scratch_dir("g3", args.workdir) as work:
        result["encoders"]["libx265"] = run_encoder("libx265", args, work, log)
        nvenc = g0.probe()
        if nvenc["status"] == "PASS":
            result["encoders"]["hevc_nvenc"] = run_encoder("hevc_nvenc", args, work, log)
        else:
            result["encoders"]["hevc_nvenc"] = {"encoder": "hevc_nvenc", "status": nvenc["status"], "detail": nvenc["detail"]}
            log(f"hevc_nvenc half: {nvenc['status']}")
    x265 = result["encoders"]["libx265"]
    nv = result["encoders"]["hevc_nvenc"]
    result["status"] = x265["status"] if nv["status"] in ("PASS", gl.PENDING_EXT4, "NO GPU") else "FAIL"
    if x265["status"] == "PASS" and nv["status"] != "PASS":
        result["status_detail"] = f"libx265 half PASS; hevc_nvenc half {nv['status']}"
    path = gl.write_result(args.result_name, result)
    log(f"{result['status']} ({result.get('status_detail', 'both encoders')}); chosen remux recipe: "
        f"{x265['chosen_remux_recipe']} -> {path}")
    return gl.EXIT_PASS if result["status"] == "PASS" else gl.EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
