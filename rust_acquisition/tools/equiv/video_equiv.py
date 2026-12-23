"""Video acceptance (plan §6.5).

Sub-commands:

``check``     one trial: ffprobe contract, the normative **frame-count model**,
              downstream emulation (``VideoInfo.make`` + ``verify_frame_count`` +
              ``video_quality_test``), and the pixel block code (frame identity).
``bgr``       pre-encode BGR dump equals ``cv2.cvtColor`` on the same raw frames.
``fidelity``  PSNR/SSIM against reference frames, ≥ mp4v − 0.5 dB, alignment,
              black placeholders, colour identity and the Mono8 range check.

Frame-count model (per camera, summed over all of its files of the trial,
including ``{base}.{serial}.encfail{n}.mkv`` unions)::

    decoded = total_acquired + extra_after_put − sink_dropped − frames_missing

* ``total_acquired``: the **final** sidecar's ``camera_error_summary`` (K8), or
  the trace's ``lane_put`` count when a trace is given (K32/DV14 paths have no
  sidecar).
* ``extra_after_put``: frames put on the image queue whose ``total_acquired``
  increment was skipped by a ``bad_frames`` exception (trace ``lane_put`` count
  minus ``total_acquired``, or the run log).
* ``sink_dropped`` (frames, not items): MKV tag ``MCT_SINK_DROPPED`` or the run
  log. ``frames_missing``: MKV tag ``MCT_TRUNCATED`` or the run log.
* a file exists iff the camera has at least one frame to show.

A lane whose video stopped (``MCT_LANE_FAILED``, reason e.g. ``encoder_error`` or
``structurally_slow`` for a shed lane) is reported as "lane failed/shed at frame
k", not as a mismatch, provided the counts agree with the model.
``MCT_RECORDER_DROPS`` (overflow refusals) changes nothing in the model and is
reported as a note. No v1 producer emits ``encfail`` files or shed lanes (plan
§14); the code paths are kept as extension points.

Tag values are read leniently: an integer, a JSON object, or ``k=v,k=v``.
Run log: JSON lines; any object with a ``serial`` and one or more of
``total_acquired``, ``extra_frames``, ``sink_dropped``, ``frames_missing``,
``lane_failed``, ``recorder_drops`` (the last line per serial and field wins, and
overrides the tags).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

if __package__ in (None, ""):  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import equiv  # noqa: F401

    __package__ = "equiv"

from .common import EquivError, Report, is_int, load_json
from . import pixel_code as builtin_pixel_code

FFPROBE = os.environ.get("MCT_EQUIV_FFPROBE", "ffprobe")
FFMPEG = os.environ.get("MCT_EQUIV_FFMPEG", "ffmpeg")

#: ``--codec`` spelling (also the ``MCT_CODEC`` tag) → ffprobe ``codec_name``.
CODEC_NAMES = {"h265": "hevc", "h264": "h264", "mp4v": "mpeg4"}
ENCFAIL_RE = re.compile(r"^encfail(\d+)$")
TAG_SINK_DROPPED = "MCT_SINK_DROPPED"
TAG_LANE_FAILED = "MCT_LANE_FAILED"
TAG_TRUNCATED = "MCT_TRUNCATED"
TAG_RECORDER_DROPS = "MCT_RECORDER_DROPS"
TAG_FPS_RATIONAL = "MCT_FPS_RATIONAL"
TAG_CODEC = "MCT_CODEC"
TAG_ENCODER = "MCT_ENCODER"

PSNR_MEAN_MIN = 38.0
PSNR_MIN_MIN = 34.0
SSIM_MIN = 0.97
PSNR_VS_MP4V_MARGIN = 0.5
#: Alignment (§6.5 item 4) is decided on ``ALIGN_BLOCK``-pixel blocks in which the two candidate
#: reference frames differ by more than ``ALIGN_DISTINCT_RATIO`` × the coding error of the decoded
#: frame (MSE; 4 = twice the RMS error, where the triangle inequality makes the nearer reference
#: unambiguous) and by at least ``ALIGN_MIN_BLOCK_MSE``.  See :func:`check_fidelity`.
#: The floor (MSE 25 = RMS 5 grey levels) keeps out blocks whose references differ by less than an
#: encoder's skip-block residual: in H6 c04 21182016 (hw-20261209T1950Z-diff2) a clipped-highlight
#: block (mean 254.9) whose references differ by MSE 2.6 was copied forward by an x265 P-frame
#: (own 3.3, neighbour 0.6), which is legal coding, not misordering. Moving content differs by
#: block MSE in the hundreds (c04 21132272: 300-1900), far above the floor.
ALIGN_BLOCK = 16
ALIGN_DISTINCT_RATIO = 4.0
ALIGN_MIN_BLOCK_MSE = 25.0
MONO_MAX_ABS = 2
MONO_MEAN_ABS = 1.0


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------


def opencv_fps_rational(fps: float) -> Fraction:
    """The rational cv2's FFmpeg ``VideoWriter`` uses for ``fps`` (``727/25`` for 29.08).

    Port of ``cap_ffmpeg_impl.hpp``: scale the base by 10 until the rounded ratio
    is within 0.001 of ``fps``; FFmpeg then reduces the fraction.
    """
    if not fps > 0 or math.isinf(fps):
        raise EquivError(f"invalid frame rate {fps!r}")
    base = 1
    rate = int(math.floor(fps + 0.5))
    while abs(rate / base - fps) > 0.001:
        base *= 10
        rate = int(math.floor(fps * base + 0.5))
    return Fraction(rate, base)


def parse_tag_value(value: Any) -> Dict[str, Any]:
    """Parse an ``MCT_*`` tag: ``"12"`` → ``{"value": 12}``; a JSON object; or ``k=v,k=v``."""
    if isinstance(value, dict):
        return value
    text = str(value).strip()
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        return parsed
    if is_int(parsed):
        return {"value": parsed}
    out: Dict[str, Any] = {}
    for part in re.split(r"[,;]\s*", text):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = int(v) if re.fullmatch(r"-?\d+", v.strip()) else v.strip()
    return out or {"value": text}


def _tag_int(parsed: Dict[str, Any], *names: str) -> Optional[int]:
    for n in names + ("value",):
        if is_int(parsed.get(n)):
            return parsed[n]
    return None


@dataclass
class FileInfo:
    """What was measured on one video file."""

    path: Path
    serial: str
    segment: int
    encfail: Optional[int] = None
    decoded: Optional[int] = None
    probe: Dict[str, Any] = field(default_factory=dict)
    tags: Dict[str, str] = field(default_factory=dict)


@dataclass
class LaneAccount:
    """Inputs of the frame-count model for one camera."""

    serial: str
    total_acquired: Optional[int] = None
    extra_after_put: int = 0
    sink_dropped: int = 0
    frames_missing: int = 0
    lane_failed: Optional[Dict[str, Any]] = None
    recorder_drops: Optional[Any] = None
    decoded_per_file: List[Tuple[str, int]] = field(default_factory=list)
    expected_per_segment: Optional[Dict[int, int]] = None

    @property
    def expected(self) -> Optional[int]:
        if self.total_acquired is None:
            return None
        return self.total_acquired + self.extra_after_put - self.sink_dropped - self.frames_missing

    @property
    def decoded(self) -> int:
        return sum(n for _, n in self.decoded_per_file)


def apply_frame_count_model(lane: LaneAccount, report: Report) -> None:
    """Check one camera against the model; add findings to ``report``."""
    report.ran("frame_count_model")
    where = f"camera {lane.serial}"
    if lane.total_acquired is None:
        report.fail("frame_count_model", "no total_acquired (no final sidecar entry and no trace)", where)
        return
    for name, value in (("sink_dropped", lane.sink_dropped), ("frames_missing", lane.frames_missing),
                        ("extra_after_put", lane.extra_after_put)):
        if value < 0:
            report.fail("frame_count_model", f"{name} is negative ({value})", where)
            return
    expected = lane.expected
    assert expected is not None
    detail = (f"total_acquired {lane.total_acquired} + extra_after_put {lane.extra_after_put} "
              f"- sink_dropped {lane.sink_dropped} - frames_missing {lane.frames_missing} = {expected}")
    if expected < 0:
        report.fail("frame_count_model", f"model is negative: {detail}", where)
        return

    if lane.lane_failed is not None or lane.sink_dropped:
        info = lane.lane_failed or {}
        at = _tag_int(info, "first_shed_frame", "first_unencoded_frame", "frame") if info else None
        reason = info.get("reason", f"not stated: no {TAG_LANE_FAILED} tag or run-log entry")
        kind = "shed" if reason == "structurally_slow" else "failed"
        report.note("lane_status", f"lane {kind} at frame {at if at is not None else '?'} "
                    f"(reason: {reason}); {lane.sink_dropped} frame(s) not encoded", where)
    if lane.frames_missing:
        report.note("lane_status", f"lane truncated: {lane.frames_missing} frame(s) missing", where)
    if lane.recorder_drops:
        report.note("lane_status", f"recorder overflow refusals (covered by placeholders): "
                    f"{lane.recorder_drops}", where)

    files = [n for n, _ in lane.decoded_per_file]
    if expected == 0 and files:
        report.fail("frame_count_model", f"{len(files)} file(s) exist for a camera with no frame to show "
                    f"({detail}): {files}", where)
    elif expected >= 1 and not files:
        report.fail("frame_count_model", f"no video file, but the model expects {expected} frame(s) ({detail})", where)
    elif lane.decoded != expected:
        per_file = ", ".join(f"{n}={c}" for n, c in lane.decoded_per_file)
        report.fail("frame_count_model", f"decoded {lane.decoded} frame(s) [{per_file}] != model {expected} "
                    f"({detail})", where)


# ---------------------------------------------------------------------------
# Probing and decoding
# ---------------------------------------------------------------------------


def ffprobe(path: Path, count_frames: bool = True) -> Dict[str, Any]:
    """ffprobe the first video stream and the container (with ``-count_frames``)."""
    cmd = [FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_format", "-show_streams", "-of", "json"]
    if count_frames:
        cmd.insert(1, "-count_frames")
    try:
        proc = subprocess.run([*cmd, str(path)], capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise EquivError(f"ffprobe failed on {path}: {e}") from e
    if proc.returncode != 0:
        raise EquivError(f"ffprobe failed on {path}: {proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    streams = data.get("streams") or []
    if not streams:
        raise EquivError(f"{path} has no video stream")
    return {"stream": streams[0], "format": data.get("format", {})}


def mct_tags(probe: Dict[str, Any]) -> Dict[str, str]:
    tags = dict(probe.get("format", {}).get("tags") or {})
    tags.update(probe.get("stream", {}).get("tags") or {})
    return {k.upper(): v for k, v in tags.items() if k.upper().startswith("MCT_")}


def iter_frames(path: Path) -> Iterator[Tuple[Any, float]]:
    """Yield ``(BGR frame, POS_MSEC)`` for every frame cv2 can read."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise EquivError(f"cv2 cannot open {path}")
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            yield frame, cap.get(cv2.CAP_PROP_POS_MSEC)
    finally:
        cap.release()


def read_y_planes(path: Path, width: int, height: int) -> Any:
    """Decode the stored Y plane of every frame (no range conversion)."""
    import numpy as np

    cmd = [FFMPEG, "-v", "error", "-nostdin", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True, timeout=600)
    if proc.returncode != 0:
        raise EquivError(f"ffmpeg cannot decode {path}: {proc.stderr.decode(errors='replace').strip()}")
    frame_bytes = width * height * 3 // 2
    n = len(proc.stdout) // frame_bytes
    data = np.frombuffer(proc.stdout[: n * frame_bytes], dtype=np.uint8).reshape(n, frame_bytes)
    return data[:, : width * height].reshape(n, height, width)


def verify_frame_count(cap: Any, reported_frames: int) -> int:
    """Copy of ``pose_pipeline.utils.video_format.verify_frame_count`` (the
    function ``VideoInfo.make`` uses). Kept textually close to the original."""
    import cv2

    if reported_frames <= 0:
        return 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, reported_frames - 1)
    is_readable, _ = cap.read()
    if is_readable:
        return reported_frames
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


def downstream_emulation(path: Path, expected_frames: int, expected_fps: Optional[Fraction], report: Report,
                         pc: Any = None, serial: Optional[str] = None) -> Tuple[int, List[Any]]:
    """What DataJoint ingest and ``video_quality_test`` would see for ``path``.

    Returns ``(frames read sequentially, per-frame identity)`` where identity is
    a frame id, ``None`` for a black placeholder or ``"?"`` when undecodable
    (only filled when a pixel-code ``Codec`` ``pc`` is given).
    """
    import cv2

    where = path.name
    report.ran("downstream_emulation")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            report.fail("downstream_emulation", "cv2.VideoCapture cannot open the file", where)
            return 0, []
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps < 1:
            report.fail("downstream_emulation", f"CAP_PROP_FPS {fps} < 1 (VideoInfo.make raises)", where)
        elif expected_fps is not None and abs(fps - float(expected_fps)) > 1e-3:
            report.fail("downstream_emulation", f"CAP_PROP_FPS {fps} != {float(expected_fps):.6f}", where)
        reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        confirmed = verify_frame_count(cap, reported) if reported > 0 else reported
        if confirmed != expected_frames:
            report.fail("downstream_emulation", f"VideoInfo num_frames would be {confirmed} "
                        f"(CAP_PROP_FRAME_COUNT {reported}), expected {expected_frames}", where)
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()

    count, prev, ids = 0, None, []
    for frame, pos in iter_frames(path):
        count += 1
        if frame is None or frame.size == 0:
            report.fail("downstream_emulation", f"corrupt frame {count}", where)
            continue
        if frame.shape[:2] != (height, width):
            report.fail("downstream_emulation", f"frame {count} is {frame.shape[1]}x{frame.shape[0]}", where)
        if prev is not None and pos <= prev:
            report.fail("downstream_emulation", f"POS_MSEC not increasing at frame {count}: {prev} then {pos}", where)
        prev = pos
        if pc is not None:
            code = pc.decode(frame)
            if code is not None:
                if serial is not None and code.serial_tag != pc.serial_tag(serial):
                    report.fail("pixel_code", f"frame {count - 1} carries serial tag {code.serial_tag:#06x}, "
                                f"not this camera's {pc.serial_tag(serial):#06x}", where)
                ids.append(code.frame_id)
            elif pc.is_black(frame):
                ids.append(None)
            else:
                ids.append("?")
    if count != expected_frames:
        report.fail("downstream_emulation", f"sequential read returns {count} frames, expected {expected_frames}", where)
    return count, ids


# ---------------------------------------------------------------------------
# check: one trial
# ---------------------------------------------------------------------------


@dataclass
class CheckOptions:
    ext: str = "mkv"
    codec: str = "h265"
    fps: Dict[str, float] = field(default_factory=dict)        #: per serial; key "*" = all
    size: Optional[Tuple[int, int]] = None
    require_tags: bool = True
    pixel_codes: bool = False
    pixel_code_module: Optional[str] = None
    expect_seq: Optional[Dict[str, List[Any]]] = None
    trace: Optional[Path] = None
    run_log: Optional[Path] = None
    downstream: bool = True


def find_videos(base: Path, serials: Sequence[str], ext: str) -> Dict[str, List[Tuple[Path, Optional[int]]]]:
    """Files of one segment base: ``{base}.{serial}.{ext}`` and its ``encfail{n}`` unions."""
    out: Dict[str, List[Tuple[Path, Optional[int]]]] = {s: [] for s in serials}
    prefix = base.name + "."
    parent = base.parent if str(base.parent) else Path(".")
    if not parent.is_dir():
        return out
    for p in sorted(parent.iterdir()):
        if not p.name.startswith(prefix) or p.suffix != f".{ext}":
            continue
        middle = p.name[len(prefix): -len(p.suffix)]
        parts = middle.split(".")
        if parts[0] not in out:
            continue
        if len(parts) == 1:
            out[parts[0]].insert(0, (p, None))
        elif len(parts) == 2 and ENCFAIL_RE.match(parts[1]):
            out[parts[0]].append((p, int(ENCFAIL_RE.match(parts[1]).group(1))))  # type: ignore[union-attr]
    return out


def read_run_log(path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except ValueError as e:
            raise EquivError(f"{path}:{n}: bad JSON line: {e}") from e
        if isinstance(obj, dict) and "serial" in obj:
            out.setdefault(str(obj["serial"]), {}).update({k: v for k, v in obj.items() if k != "serial"})
    return out


def read_trace_lane_puts(path: Path) -> Dict[str, Dict[int, int]]:
    """Per serial and segment index, the number of ``lane_put`` events of a trace."""
    trace = load_json(path)
    if not isinstance(trace, dict) or not isinstance(trace.get("events"), list):
        raise EquivError(f"{path} is not a trace (no events list)")
    out: Dict[str, Dict[int, int]] = {}
    for ev in trace["events"]:
        if isinstance(ev, dict) and ev.get("kind") == "lane_put":
            per = out.setdefault(str(ev.get("serial")), {})
            seg = ev.get("seg", 0)
            per[seg] = per.get(seg, 0) + 1
    return out


def check_trial(sidecars: Sequence[Path], opts: CheckOptions) -> Report:
    """Run the §6.5 item 1, 2 and 5 checks on one trial.

    ``sidecars`` are the trial's sidecar paths in file order (final last). The
    videos are looked up next to each: ``{sidecar without .json}.{serial}.{ext}``.
    """
    if not sidecars:
        raise EquivError("no sidecar given")
    report = Report(f"video check {sidecars[-1]}")
    docs = [load_json(p) for p in sidecars]
    final = docs[-1]
    serials = [str(s) for s in final.get("serials", [])]
    if not serials:
        raise EquivError(f"{sidecars[-1]} has no serials")
    summary = final.get("camera_error_summary") or {}
    run_log = read_run_log(opts.run_log) if opts.run_log else {}
    lane_puts = read_trace_lane_puts(opts.trace) if opts.trace else {}
    pc = builtin_pixel_code.load(opts.pixel_code_module) if opts.pixel_codes else None
    codec_name = CODEC_NAMES.get(opts.codec, opts.codec)

    lanes: Dict[str, LaneAccount] = {}
    files: Dict[str, List[FileInfo]] = {s: [] for s in serials}
    for seg, sidecar in enumerate(sidecars):
        base = Path(str(sidecar)[: -len(".json")]) if str(sidecar).endswith(".json") else Path(sidecar)
        for serial, found in find_videos(base, serials, opts.ext).items():
            for path, encfail in found:
                files[serial].append(FileInfo(path, serial, seg, encfail))

    for serial in serials:
        lane = LaneAccount(serial)
        if isinstance(summary.get(serial), dict) and is_int(summary[serial].get("total_acquired")):
            lane.total_acquired = summary[serial]["total_acquired"]
        fps = opts.fps.get(serial, opts.fps.get("*"))
        rational = opencv_fps_rational(fps) if fps else None

        for info in files[serial]:
            where = info.path.name
            try:
                info.probe = ffprobe(info.path)
            except EquivError as e:
                report.fail("ffprobe", str(e), where)
                lane.decoded_per_file.append((where, 0))
                continue
            st, fmt = info.probe["stream"], info.probe["format"]
            info.tags = mct_tags(info.probe)
            info.decoded = int(st.get("nb_read_frames") or 0)
            lane.decoded_per_file.append((where, info.decoded))

            report.ran("ffprobe")
            want_fmt = "matroska" if opts.ext == "mkv" else "mp4"
            if want_fmt not in fmt.get("format_name", ""):
                report.fail("ffprobe", f"container {fmt.get('format_name')!r}, expected {want_fmt}", where)
            if st.get("codec_name") != codec_name:
                report.fail("ffprobe", f"codec {st.get('codec_name')!r}, expected {codec_name!r}", where)
            if st.get("pix_fmt") != "yuv420p":
                report.fail("ffprobe", f"pix_fmt {st.get('pix_fmt')!r}, expected 'yuv420p'", where)
            if int(st.get("has_b_frames", 0)) != 0:
                report.fail("ffprobe", f"has_b_frames={st.get('has_b_frames')}, expected 0", where)
            if opts.size and (st.get("width"), st.get("height")) != tuple(opts.size):
                report.fail("ffprobe", f"{st.get('width')}x{st.get('height')}, expected "
                            f"{opts.size[0]}x{opts.size[1]}", where)
            if rational is not None:
                for key in ("r_frame_rate", "avg_frame_rate"):
                    # avg_frame_rate of a 1-frame file is 0/0 or derived from one sample.
                    if key == "avg_frame_rate" and info.decoded < 2:
                        continue
                    try:
                        got = Fraction(st.get(key, "0/1"))
                    except (ValueError, ZeroDivisionError):
                        got = Fraction(0)
                    if abs(float(got) - float(rational)) > 1e-4:
                        report.fail("ffprobe", f"{key} {st.get(key)} is not within 1e-4 of "
                                    f"{rational.numerator}/{rational.denominator}", where)
            if opts.ext == "mkv":
                report.ran("mct_tags")
                tag_rate = info.tags.get(TAG_FPS_RATIONAL)
                if tag_rate is None or TAG_CODEC not in info.tags or TAG_ENCODER not in info.tags:
                    if opts.require_tags:
                        missing = [t for t in (TAG_FPS_RATIONAL, TAG_CODEC, TAG_ENCODER) if t not in info.tags]
                        report.fail("mct_tags", f"missing MKV tag(s) {missing}", where)
                if tag_rate is not None and rational is not None and tag_rate != f"{rational.numerator}/{rational.denominator}":
                    report.fail("mct_tags", f"{TAG_FPS_RATIONAL}={tag_rate}, expected "
                                f"{rational.numerator}/{rational.denominator}", where)
                if TAG_CODEC in info.tags and info.tags[TAG_CODEC] != opts.codec:
                    report.fail("mct_tags", f"{TAG_CODEC}={info.tags[TAG_CODEC]}, expected {opts.codec}", where)

            # Loss accounting from tags: the last file that carries a tag wins.
            if TAG_SINK_DROPPED in info.tags:
                v = _tag_int(parse_tag_value(info.tags[TAG_SINK_DROPPED]), "sink_dropped", "frames")
                if v is None:
                    report.fail("mct_tags", f"unreadable {TAG_SINK_DROPPED}={info.tags[TAG_SINK_DROPPED]!r}", where)
                else:
                    lane.sink_dropped = v
            if TAG_TRUNCATED in info.tags:
                v = _tag_int(parse_tag_value(info.tags[TAG_TRUNCATED]), "frames_missing")
                if v is None:
                    report.fail("mct_tags", f"unreadable {TAG_TRUNCATED}={info.tags[TAG_TRUNCATED]!r}", where)
                else:
                    lane.frames_missing = v
            if TAG_LANE_FAILED in info.tags:
                lane.lane_failed = parse_tag_value(info.tags[TAG_LANE_FAILED])
            if TAG_RECORDER_DROPS in info.tags:
                lane.recorder_drops = info.tags[TAG_RECORDER_DROPS]

        log = run_log.get(serial, {})
        for key in ("total_acquired", "sink_dropped", "frames_missing"):
            if is_int(log.get(key)):
                setattr(lane, key, log[key])
        if is_int(log.get("extra_frames")):
            lane.extra_after_put = log["extra_frames"]
        if log.get("lane_failed") is not None:
            lane.lane_failed = parse_tag_value(log["lane_failed"])
        if log.get("recorder_drops") is not None:
            lane.recorder_drops = log["recorder_drops"]

        if opts.trace:
            puts = lane_puts.get(serial, {})
            total_puts = sum(puts.values())
            lane.expected_per_segment = dict(puts)
            if lane.total_acquired is None:
                lane.total_acquired = total_puts
            elif total_puts < lane.total_acquired:
                report.fail("frame_count_model", f"trace has {total_puts} lane_put event(s), fewer than "
                            f"total_acquired {lane.total_acquired}", f"camera {serial}")
            else:
                lane.extra_after_put = total_puts - lane.total_acquired
                if lane.extra_after_put:
                    report.note("frame_count_model", f"{lane.extra_after_put} frame(s) written without a "
                                "total_acquired increment (bad_frames after the image put)", f"camera {serial}")

        apply_frame_count_model(lane, report)
        lanes[serial] = lane

        # Per-segment counts (each segment holds exactly the frames carrying its base).
        if lane.expected_per_segment is not None and not (lane.sink_dropped or lane.frames_missing):
            report.ran("segment_counts")
            got: Dict[int, int] = {}
            for info in files[serial]:
                got[info.segment] = got.get(info.segment, 0) + (info.decoded or 0)
            want = {k: v for k, v in lane.expected_per_segment.items() if v}
            if got != want:
                report.fail("segment_counts", f"decoded per segment {got} != lane puts per segment {want}",
                            f"camera {serial}")

        ids_all: List[Any] = []
        for info in files[serial]:
            if info.decoded is None:
                continue
            ids: List[Any] = []
            if opts.downstream or pc is not None:
                sub = report if opts.downstream else Report("")
                _, ids = downstream_emulation(info.path, info.decoded, rational, sub, pc, serial)
                if not opts.downstream:
                    for f in sub.failures:
                        if f.rule == "pixel_code":
                            report.findings.append(f)
            if pc is not None:
                report.ran("pixel_code")
                _check_ids(ids, info, docs, serials.index(serial), report, pc.frame_id_mod)
                ids_all.extend(ids)
        if pc is not None:
            real = [i for i in ids_all if is_int(i)]
            for prev, cur in zip(real, real[1:]):
                if cur <= prev and not _is_wrap(prev, cur):
                    report.fail("pixel_code", f"frame ids not increasing across the camera's files: "
                                f"{prev} then {cur}", f"camera {serial}")
                    break
            if opts.expect_seq is not None:
                want_seq = opts.expect_seq.get(serial)
                if want_seq is None:
                    report.fail("pixel_code", "no expected sequence for this camera", f"camera {serial}")
                elif [v % pc.frame_id_mod if is_int(v) else v for v in want_seq] != ids_all:
                    k = next((i for i, (x, y) in enumerate(zip(want_seq, ids_all)) if x != y),
                             min(len(want_seq), len(ids_all)))
                    report.fail("pixel_code", f"frame sequence differs from the expected one at index {k} "
                                f"(expected {len(want_seq)} frames, decoded {len(ids_all)})", f"camera {serial}")
    return report


def _is_wrap(prev: int, cur: int) -> bool:
    """A 16-bit camera frame counter wrapping (B-29): 0xFFxx followed by 0x00xx."""
    return (prev & 0xFFFF) > 0xFF00 and (cur & 0xFFFF) < 0x100 and cur < prev


def _check_ids(ids: List[Any], info: FileInfo, docs: Sequence[dict], col: int, report: Report,
               frame_id_mod: int) -> None:
    """Frame identity rules for one file. The code carries frame ids modulo ``frame_id_mod``."""
    where = info.path.name
    bad = [i for i, v in enumerate(ids) if v == "?"]
    if bad:
        report.fail("pixel_code", f"frame(s) {bad[:10]} carry no valid code and are not black "
                    "(placeholders must decode with max pixel <= 3)", where)
    # A real frame that the trial's sidecars list must be listed in this segment's sidecar.
    def column(doc: dict) -> set:
        rows_t, rows_f = doc.get("timestamps", []), doc.get("frame_id", [])
        return {f[col] % frame_id_mod for t, f in zip(rows_t, rows_f) if col < len(f) and t[col] != 0}

    mine = column(docs[info.segment])
    others = set().union(*[column(d) for k, d in enumerate(docs) if k != info.segment]) if len(docs) > 1 else set()
    stray = [v for v in ids if is_int(v) and v in others and v not in mine]
    if stray:
        report.fail("pixel_code", f"frame id(s) {stray[:10]} belong to another segment's sidecar", where)


# ---------------------------------------------------------------------------
# bgr: bit-exact pre-encode stage
# ---------------------------------------------------------------------------

BAYER_CODES = {"BayerRG8": "COLOR_BAYER_RG2RGB", "BayerBG8": "COLOR_BAYER_BG2RGB"}


def reference_bgr(raw: Any, pixel_format: str) -> Any:
    """What Python hands to ``cv2.VideoWriter`` for one raw frame (``fra:527-530``)."""
    import cv2

    if pixel_format in BAYER_CODES:
        return cv2.cvtColor(raw, getattr(cv2, BAYER_CODES[pixel_format]))
    if pixel_format == "Mono8":
        return raw
    raise EquivError(f"unsupported pixel format {pixel_format!r}")


def check_bgr(dump: Path, raw_npy: Path, pixel_format: str) -> Report:
    """Compare a pre-encode dump with ``cv2.cvtColor`` of the same raw frames.

    ``raw_npy``: ``(N, H, W) uint8``. ``dump``: ``.npy`` of ``(N, H, W, 3)``
    (``(N, H, W)`` for Mono8) or the same as raw bytes.
    """
    import cv2
    import numpy as np

    report = Report(f"bgr {dump} vs cv2 {cv2.__version__} on {raw_npy}")
    report.ran("bgr_bit_exact")
    raw = np.load(raw_npy)
    if raw.ndim != 3 or raw.dtype != np.uint8:
        raise EquivError(f"{raw_npy}: expected (N, H, W) uint8, got {raw.shape} {raw.dtype}")
    want = np.stack([reference_bgr(f, pixel_format) for f in raw])
    if dump.suffix == ".npy":
        got = np.load(dump)
    else:
        data = np.fromfile(dump, dtype=np.uint8)
        if data.size != want.size:
            report.fail("bgr_bit_exact", f"dump has {data.size} bytes, expected {want.size}")
            return report
        got = data.reshape(want.shape)
    if got.shape != want.shape or got.dtype != np.uint8:
        report.fail("bgr_bit_exact", f"dump is {got.shape} {got.dtype}, expected {want.shape} uint8")
        return report
    if not np.array_equal(got, want):
        idx = np.argwhere(got != want)
        first = tuple(int(x) for x in idx[0])
        report.fail("bgr_bit_exact", f"{len(idx)} byte(s) differ; first at (frame, y, x[, c]) = {first}: "
                    f"dump {int(got[first])}, cv2 {int(want[first])}")
    return report


# ---------------------------------------------------------------------------
# fidelity
# ---------------------------------------------------------------------------


def psnr(a: Any, b: Any) -> float:
    import numpy as np

    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)


def luma(bgr: Any) -> Any:
    """BT.601 luma of a BGR (or already single-channel) frame, as float64."""
    import numpy as np

    if bgr.ndim == 2:
        return bgr.astype(np.float64)
    b, g, r = (bgr[..., i].astype(np.float64) for i in range(3))
    return 0.114 * b + 0.587 * g + 0.299 * r


def ssim(a: Any, b: Any) -> float:
    """Mean SSIM of two single-channel images (Gaussian 11×11, σ = 1.5)."""
    import cv2
    import numpy as np

    a, b = a.astype(np.float64), b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def blur(x: Any) -> Any:
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    mu_a, mu_b = blur(a), blur(b)
    var_a, var_b = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2
    cov = blur(a * b) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return float(s.mean())


def _load_frames(path: Path) -> List[Any]:
    return [f for f, _ in iter_frames(path)]


def _as3(frame: Any) -> Any:
    import numpy as np

    return frame if frame.ndim == 3 else np.repeat(frame[..., None], 3, axis=2)


def _block_mse(a: Any, b: Any, block: int = ALIGN_BLOCK) -> Any:
    """Mean squared difference of two frames on a grid of ``block``-pixel blocks (channels averaged)."""
    import cv2
    import numpy as np

    d = cv2.absdiff(a, b).astype(np.float32)
    d *= d
    if d.ndim == 3:
        d = d.mean(axis=2)
    block = max(1, min(block, d.shape[0], d.shape[1]))
    h, w = d.shape[0] - d.shape[0] % block, d.shape[1] - d.shape[1] % block
    return d[:h, :w].reshape(h // block, block, w // block, block).mean(axis=(1, 3))


def check_frame_identity(video: Path, serial: str, frame_ids: Sequence[int], pixel_code: Any = None) -> Report:
    """§6.5 item 5 on one file: decoded frame k carries the pixel code ``(serial, frame_ids[k])``.

    This orders frames whatever the scene shows, so it is the alignment check for content that
    :func:`check_fidelity` reports as indeterminate (a static scene)."""
    codec = pixel_code or builtin_pixel_code.load()
    report = Report(f"frame identity {video}")
    report.ran("frame_identity")
    want_tag = codec.serial_tag(serial)
    got = [codec.decode(frame) for frame in _load_frames(video)]
    if len(got) != len(frame_ids):
        report.fail("frame_identity", f"decoded {len(got)} frame(s), expected {len(frame_ids)}")
    bad = [f"frame {k}: {'no code' if code is None else f'serial tag {code.serial_tag}, id {code.frame_id}'}, "
           f"expected id {want % codec.frame_id_mod}"
           for k, (code, want) in enumerate(zip(got, frame_ids))
           if code is None or code.serial_tag != want_tag or code.frame_id != want % codec.frame_id_mod]
    if bad:
        report.fail("frame_identity", f"{len(bad)} of {len(got)} decoded frame(s) do not carry their frame id: "
                    + "; ".join(bad[:8]) + (" ..." if len(bad) > 8 else ""))
    else:
        report.note("frame_identity", f"{len(got)} decoded frame(s) carry their own frame id, in order")
    return report


def check_fidelity(video: Path, reference_npy: Any, mp4v: Optional[Path] = None, mono: bool = False,
                   red_patch: Optional[Tuple[int, int, int, int]] = None, align_window: int = 2,
                   frame_map: Optional[List[int]] = None) -> Report:
    """§6.5 item 4. ``reference_npy`` holds the reference frames handed to the
    encoder (a ``.npy`` path or the array itself): ``(N, H, W, 3)`` BGR, or
    ``(N, H, W)`` for Mono8. An all-zero reference frame is a placeholder.
    ``frame_map[k]`` is the reference index of decoded frame k (default: identity).

    **Alignment** ("decoded frame k best-matches reference ``map(k)``"). The
    comparison of the own reference m with a neighbour j is made on the blocks in
    which the two references can be told apart at this coding quality: block MSE
    (ref j, ref m) > ``ALIGN_DISTINCT_RATIO`` × the smaller of the decoded frame's
    block MSEs against the two. The frame fails if a neighbour is the nearer one
    over those blocks. A whole-frame PSNR argmax is not used: where consecutive
    reference frames differ only by sensor noise (a static scene; PSNR(ref j,
    ref m) is then the same for every j and equal to what any codec that does not
    reproduce the noise scores against either), the argmax is decided by which
    frame's noise the encoder happened to spend bits on (the GOP's IDR frame),
    not by frame order, and it fails correct files. Frames with no such block are
    counted as indeterminate in a note; :func:`check_frame_identity` (pixel
    code) orders them."""
    import numpy as np

    report = Report(f"fidelity {video}")
    ref = reference_npy if isinstance(reference_npy, np.ndarray) else np.load(reference_npy)
    frames = _load_frames(video)
    fmap = frame_map if frame_map is not None else list(range(len(frames)))
    report.ran("fidelity_frame_count")
    if len(fmap) != len(frames) or any(not 0 <= m < len(ref) for m in fmap):
        report.fail("fidelity_frame_count", f"decoded {len(frames)} frame(s); the map covers {len(fmap)} "
                    f"and the reference has {len(ref)}")
        return report

    psnrs, ssims = [], []
    between: Dict[Tuple[int, int], Any] = {}  # block MSE between two reference frames
    misaligned: List[str] = []
    determinate, adjacent = 0, []
    for k, frame in enumerate(frames):
        m = fmap[k]
        r = _as3(ref[m])
        if frame.shape != r.shape:
            report.fail("fidelity_frame_count", f"frame {k} is {frame.shape}, reference {r.shape}")
            return report
        if not r.any():
            report.ran("placeholder_black")
            if int(frame.max()) > builtin_pixel_code.BLACK_MAX:
                report.fail("placeholder_black", f"placeholder frame {k} has max pixel {int(frame.max())} > 3")
            continue
        psnrs.append(psnr(frame, r))
        ssims.append(ssim(luma(frame), luma(r)))
        # Alignment: decoded frame k must be nearer to map(k) than to its neighbours wherever
        # the two can be told apart (see the docstring).
        report.ran("alignment")
        own = _block_mse(frame, r)
        decided, worst = False, None
        for j in range(max(0, m - align_window), min(len(ref), m + align_window + 1)):
            if j == m or not ref[j].any():
                continue
            other = _as3(ref[j])
            pair = (min(j, m), max(j, m))
            if pair not in between:
                between[pair] = _block_mse(other, r)
                if pair[1] - pair[0] == 1:
                    adjacent.append(psnr(other, r))
            apart = between[pair]
            near = _block_mse(frame, other)
            blocks = (apart > ALIGN_DISTINCT_RATIO * np.minimum(own, near)) & (apart >= ALIGN_MIN_BLOCK_MSE)
            if not blocks.any():
                continue
            decided = True
            mse_own, mse_near = float(own[blocks].mean()), float(near[blocks].mean())
            if mse_near < mse_own and (worst is None or mse_near / mse_own < worst[0]):
                worst = (mse_near / mse_own, j, int(blocks.sum()))
        for pair in [p for p in between if p[1] < m - align_window]:
            del between[pair]
        determinate += decided
        if worst is not None:
            misaligned.append(f"decoded frame {k} matches reference {worst[1]}, not {m} "
                              f"({worst[2]} differing block(s))")
    if misaligned:
        report.fail("alignment", f"{len(misaligned)} of {len(psnrs)} decoded frame(s) are nearer to a neighbouring "
                    "reference than to their own where the two differ: " + "; ".join(misaligned[:8])
                    + (" ..." if len(misaligned) > 8 else ""))
    if psnrs:
        finite_adjacent = sorted(p for p in adjacent if math.isfinite(p))
        between_note = (f"; adjacent reference frames differ by median PSNR "
                        f"{finite_adjacent[len(finite_adjacent) // 2]:.2f} dB" if finite_adjacent else "")
        if determinate < len(psnrs):
            report.note("alignment", f"content orders {determinate} of {len(psnrs)} frame(s); "
                        f"{len(psnrs) - determinate} indeterminate: no {ALIGN_BLOCK}-pixel block of a neighbouring "
                        f"reference differs from the frame's own by more than {ALIGN_DISTINCT_RATIO:g}x the coding "
                        f"error (static scene), so only the frame count, the container timing and the "
                        f"frame-identity probe order them{between_note}")
        else:
            report.note("alignment", f"content orders all {len(psnrs)} frame(s){between_note}")

    if psnrs:
        report.ran("psnr")
        report.ran("ssim")
        finite = [p for p in psnrs if math.isfinite(p)]
        mean_p = sum(finite) / len(finite) if finite else float("inf")
        if mean_p < PSNR_MEAN_MIN:
            report.fail("psnr", f"mean PSNR {mean_p:.2f} dB < {PSNR_MEAN_MIN}")
        if min(psnrs) < PSNR_MIN_MIN:
            report.fail("psnr", f"min PSNR {min(psnrs):.2f} dB < {PSNR_MIN_MIN} (frame {psnrs.index(min(psnrs))})")
        if min(ssims) < SSIM_MIN:
            report.fail("ssim", f"min luma SSIM {min(ssims):.4f} < {SSIM_MIN}")
        report.note("psnr", f"mean {mean_p:.2f} dB, min {min(psnrs):.2f} dB, min SSIM {min(ssims):.4f} "
                    f"over {len(psnrs)} frame(s)")

        if mp4v is not None:
            report.ran("psnr_vs_mp4v")
            base_frames = _load_frames(mp4v)
            real = [k for k in range(len(frames)) if ref[fmap[k]].any()]
            if len(base_frames) != len(frames):
                report.fail("psnr_vs_mp4v", f"mp4v baseline has {len(base_frames)} frames, video {len(frames)}")
            else:
                base = [psnr(base_frames[k], _as3(ref[fmap[k]])) for k in real]
                mean_b = sum(base) / len(base)
                base_ssim = min(ssim(luma(base_frames[k]), luma(_as3(ref[fmap[k]]))) for k in real)
                # Today's path on the same reference: says whether a missed absolute threshold is the
                # new encoder's or the content's (sensor noise no codec reproduces at these bit rates).
                misses = [name for name, bad in (("mean PSNR", mean_b < PSNR_MEAN_MIN),
                                                 ("min PSNR", min(base) < PSNR_MIN_MIN),
                                                 ("min SSIM", base_ssim < SSIM_MIN)) if bad]
                report.note("psnr_vs_mp4v", f"mp4v baseline on the same reference: mean {mean_b:.2f} dB, min "
                            f"{min(base):.2f} dB, min SSIM {base_ssim:.4f}"
                            + (f"; the baseline itself misses the absolute threshold(s): {', '.join(misses)}"
                               if misses else ""))
                if mean_p < mean_b - PSNR_VS_MP4V_MARGIN:
                    report.fail("psnr_vs_mp4v", f"mean PSNR {mean_p:.2f} dB < mp4v {mean_b:.2f} − "
                                f"{PSNR_VS_MP4V_MARGIN} dB")
                if red_patch is not None and real:
                    report.ran("colour_identity")
                    x, y, w, h = red_patch
                    k = real[0]
                    dom = int(np.argmax(frames[k][y:y + h, x:x + w].reshape(-1, 3).mean(axis=0)))
                    dom_b = int(np.argmax(base_frames[k][y:y + h, x:x + w].reshape(-1, 3).mean(axis=0)))
                    if dom != dom_b:
                        report.fail("colour_identity", f"dominant BGR channel {dom} differs from mp4v's {dom_b}")
                if mono:
                    report.ran("mono_range")
                    hgt, wid = ref.shape[1], ref.shape[2]
                    ya, yb = read_y_planes(video, wid, hgt), read_y_planes(mp4v, wid, hgt)
                    if ya.shape != yb.shape:
                        report.fail("mono_range", f"Y planes differ in shape: {ya.shape} vs {yb.shape}")
                    else:
                        d = np.abs(ya.astype(np.int16) - yb.astype(np.int16))
                        if int(d.max()) > MONO_MAX_ABS or float(d.mean()) > MONO_MEAN_ABS:
                            report.fail("mono_range", f"decoded Y differs from mp4v's by max {int(d.max())} "
                                        f"(limit {MONO_MAX_ABS}), mean {float(d.mean()):.3f} (limit {MONO_MEAN_ABS})")
        elif mono or red_patch is not None:
            report.fail("psnr_vs_mp4v", "--mono and --red-patch need the --mp4v baseline")
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_fps(items: Sequence[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for item in items:
        if "=" in item:
            k, v = item.split("=", 1)
            out[k] = float(v)
        else:
            out["*"] = float(item)
    return out


def build_parser(prog: str = "video_equiv") -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=prog, description="Video acceptance checks (plan §6.5).")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="ffprobe contract, frame-count model, downstream emulation, pixel code")
    c.add_argument("sidecars", type=Path, nargs="+", help="the trial's sidecars in file order (final last)")
    c.add_argument("--ext", choices=("mkv", "mp4"), default="mkv", help="mp4 checks the Python oracle's files")
    c.add_argument("--codec", choices=sorted(CODEC_NAMES), default="h265")
    c.add_argument("--fps", action="append", default=[], metavar="[SERIAL=]FPS",
                   help="AcquisitionFrameRate, for all cameras or one (repeatable)")
    c.add_argument("--size", metavar="WxH")
    c.add_argument("--no-require-tags", action="store_true", help="do not require the MCT_* MKV tags")
    c.add_argument("--pixel-codes", action="store_true", help="decode the frame identity block code")
    c.add_argument("--pixel-code-module", help="pixel-code definition to use instead of oracle/pixel_code.py")
    c.add_argument("--expect-seq", type=Path, help="JSON {serial: [frame id | null, ...]} over the camera's files")
    c.add_argument("--trace", type=Path, help="interleaving trace: lane_put counts per camera and segment")
    c.add_argument("--run-log", type=Path, help="engine run log (JSON lines) with loss counters")
    c.add_argument("--no-downstream", action="store_true", help="skip the cv2 downstream emulation")

    b = sub.add_parser("bgr", help="pre-encode dump equals cv2.cvtColor on the raw frames")
    b.add_argument("dump", type=Path)
    b.add_argument("raw", type=Path, help=".npy of (N, H, W) uint8 raw frames")
    b.add_argument("--pixel-format", choices=("BayerRG8", "BayerBG8", "Mono8"), default="BayerRG8")

    f = sub.add_parser("fidelity", help="PSNR/SSIM, mp4v baseline, alignment, placeholders, colour, Mono")
    f.add_argument("video", type=Path)
    f.add_argument("reference", type=Path, help=".npy of the frames handed to the encoder")
    f.add_argument("--mp4v", type=Path, help="the same frames written by cv2 mp4v")
    f.add_argument("--mono", action="store_true")
    f.add_argument("--red-patch", metavar="X,Y,W,H")
    f.add_argument("--frame-map", type=Path, help="JSON list: reference index of each decoded frame")
    return p


def run(args: argparse.Namespace) -> Report:
    if args.cmd == "check":
        size = tuple(int(v) for v in args.size.lower().split("x")) if args.size else None
        opts = CheckOptions(
            # --ext mp4 is the Python oracle's output, which is always mp4v.
            ext=args.ext, codec="mp4v" if args.ext == "mp4" else args.codec,
            fps=_parse_fps(args.fps), size=size,  # type: ignore[arg-type]
            require_tags=not args.no_require_tags, pixel_codes=args.pixel_codes,
            pixel_code_module=args.pixel_code_module,
            expect_seq=load_json(args.expect_seq) if args.expect_seq else None,
            trace=args.trace, run_log=args.run_log, downstream=not args.no_downstream)
        return check_trial(args.sidecars, opts)
    if args.cmd == "bgr":
        return check_bgr(args.dump, args.raw, args.pixel_format)
    patch = tuple(int(v) for v in args.red_patch.split(",")) if args.red_patch else None
    return check_fidelity(args.video, args.reference, args.mp4v, args.mono, patch,  # type: ignore[arg-type]
                          frame_map=load_json(args.frame_map) if args.frame_map else None)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run(args)
    except EquivError as e:
        print(f"video_equiv: {e}", file=sys.stderr)
        return 2
    print(report.render())
    return report.exit_code()


if __name__ == "__main__":
    sys.exit(main())
