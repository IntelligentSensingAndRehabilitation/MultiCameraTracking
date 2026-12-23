"""Shared helpers for the WP01 environment gates (G0, G1, G1x, G3, G4, demosaic bench).

Everything here is hardware-free: no Spinnaker/PySpin, no camera or GigE
traffic, no DataJoint.  ``enforce_guards()`` makes that structural (plan
section 9.0): it blocks the imports and points the DataJoint environment at a
closed loopback port.

Contents
--------
* guards and work-directory policy (outputs only under ``/data/rust-acq-test``
  or a temp dir);
* environment description for the result files;
* the provisional generated Bayer bank (sensor-like noise) and the gate-local
  ``(serial, frame_id)`` pixel code;
* the concurrent ffmpeg "lane" runner with progress sampling, CPU accounting
  and host-load attribution (used by G1x and G1);
* ffprobe / MP4-box / Matroska probes used by G3.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime as _dt
import importlib.abc
import json
import math
import os
import platform
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

GATES_DIR = Path(__file__).resolve().parent
#: Result JSON directory; tests redirect it with MCT_GATES_RESULTS_DIR.
RESULTS_DIR = Path(os.environ.get("MCT_GATES_RESULTS_DIR") or GATES_DIR / "results")
TEST_DATA_ROOT = Path("/data/rust-acq-test")

#: Geometry of the BFS-PGE-31S4C-C cameras used by every production config.
WIDTH = 2048
HEIGHT = 1536
#: 29.08 fps as OpenCV's writer rationalises it (see ``cv_fps_rational``).
FPS_29_08 = Fraction(727, 25)

#: Exit codes shared by all gate scripts.
EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_USAGE = 2
EXIT_PENDING = 75  # EX_TEMPFAIL: blocked on an external dependency (EXT-4)

PENDING_EXT4 = "pending EXT-4"

FFMPEG = os.environ.get("MCT_GATES_FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("MCT_GATES_FFPROBE", "ffprobe")

# --------------------------------------------------------------------------- #
# Guards (plan section 9.0)
# --------------------------------------------------------------------------- #

_BLOCKED_TOPLEVEL = ("PySpin", "simple_pyspin", "datajoint", "pose_pipeline", "multi_camera")


class _BlockedImportFinder(importlib.abc.MetaPathFinder):
    """Refuses imports that could reach cameras or the production DataJoint."""

    def find_spec(self, fullname, path=None, target=None):  # noqa: D401
        if fullname.split(".")[0] in _BLOCKED_TOPLEVEL:
            raise ImportError(
                f"import of {fullname!r} is blocked in rust_acquisition/gates "
                "(hardware-free, DataJoint-free; plan section 9.0)"
            )
        return None


def enforce_guards() -> None:
    """Install the no-hardware / no-DataJoint guards for this process and its children."""
    already = [m for m in _BLOCKED_TOPLEVEL if m in sys.modules]
    if already:
        raise RuntimeError(f"gates must not run with these modules loaded: {already}")
    if not any(isinstance(f, _BlockedImportFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _BlockedImportFinder())
    os.environ["MCT_NO_HW"] = "1"
    os.environ["MCT_DATAJOINT"] = "off"
    os.environ.update({"DJ_HOST": "127.0.0.1", "DJ_PORT": "9", "DJ_USER": "nobody", "DJ_PASS": ""})


def checked_workdir(path: os.PathLike | str) -> Path:
    """Validate an output directory against the project's write policy.

    Allowed: anything under ``/data/rust-acq-test`` or under the system temp
    directory (or ``$TMPDIR``).  Everything else is refused, in particular
    other ``/data`` paths (production recordings) and config directories.
    """
    p = Path(path).resolve()
    roots = [TEST_DATA_ROOT.resolve(), Path(tempfile.gettempdir()).resolve(), Path("/tmp").resolve()]
    if not any(p == r or r in p.parents for r in roots):
        raise ValueError(
            f"refusing to write gate outputs to {p}: use a directory under {TEST_DATA_ROOT} or a temp dir"
        )
    return p


@contextlib.contextmanager
def scratch_dir(prefix: str, base: Optional[str] = None, keep: bool = False) -> Iterator[Path]:
    """Temporary work directory (default under ``/data/rust-acq-test``), removed on exit."""
    root = checked_workdir(base) if base else TEST_DATA_ROOT / "gates-work"
    root.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix=f"{prefix}-", dir=root))
    try:
        yield path
    finally:
        if not keep:
            shutil.rmtree(path, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_capture(argv: Sequence[str], timeout: float = 120.0, stdin: Optional[bytes] = None) -> subprocess.CompletedProcess:
    """Run a command, capture stdout/stderr as bytes, never raise on a non-zero exit."""
    return subprocess.run(list(argv), input=stdin, capture_output=True, timeout=timeout, check=False)


def parse_cpu_list(text: str) -> List[int]:
    """Parse a Linux CPU list such as ``"0-3,8,10-11"``."""
    cpus: List[int] = []
    for part in text.strip().split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return sorted(set(cpus))


def format_cpu_list(cpus: Optional[Iterable[int]]) -> str:
    if cpus is None:
        return "all"
    cpus = sorted(set(cpus))
    out, i = [], 0
    while i < len(cpus):
        j = i
        while j + 1 < len(cpus) and cpus[j + 1] == cpus[j] + 1:
            j += 1
        out.append(str(cpus[i]) if i == j else f"{cpus[i]}-{cpus[j]}")
        i = j + 1
    return ",".join(out)


def core_topology() -> Dict[str, List[int]]:
    """Logical CPUs of the performance and efficiency cores (hybrid Intel), if exposed."""
    topo: Dict[str, List[int]] = {}
    for kind, node in (("p", "/sys/devices/cpu_core/cpus"), ("e", "/sys/devices/cpu_atom/cpus")):
        try:
            topo[kind] = parse_cpu_list(Path(node).read_text())
        except OSError:
            topo[kind] = []
    topo["allowed"] = sorted(os.sched_getaffinity(0))
    return topo


def cv_fps_rational(fps: float) -> Fraction:
    """The rational OpenCV's FFmpeg writer derives from a float fps.

    ``cap_ffmpeg_impl.hpp``: start from ``round(fps)/1`` and multiply the base
    by 10 until the quotient is within 0.001 of ``fps``; FFmpeg then reduces
    the fraction.  29.08 -> 2908/100 -> 727/25.  G3 checks this against a real
    ``cv2.VideoWriter`` file rather than trusting it.
    """
    base = 1
    rate = int(round(fps))
    while abs(rate / base - fps) > 0.001:
        base *= 10
        rate = int(round(fps * base))
    return Fraction(rate, base)


def write_result(name: str, payload: Dict[str, Any]) -> Path:
    """Write ``results/<name>.json`` (sorted keys, stable formatting)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def load_result(name: str) -> Optional[Dict[str, Any]]:
    path = RESULTS_DIR / f"{name}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Environment description
# --------------------------------------------------------------------------- #


def _first_line(argv: Sequence[str]) -> str:
    try:
        cp = run_capture(argv, timeout=20)
    except (OSError, subprocess.TimeoutExpired) as err:
        return f"unavailable ({err.__class__.__name__})"
    text = (cp.stdout or cp.stderr).decode("utf-8", "replace").strip()
    return text.splitlines()[0] if text else "unavailable"


def env_info(with_cv2: bool = True) -> Dict[str, Any]:
    """Versions and host facts recorded in every result file (no host name, no user)."""
    info: Dict[str, Any] = {
        "recorded_utc": utc_now(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "ffmpeg": _first_line([FFMPEG, "-version"]),
        "logical_cpus": os.cpu_count(),
        "cores": {k: format_cpu_list(v) for k, v in core_topology().items()},
        "loadavg": list(os.getloadavg()),
        "NVIDIA_DRIVER_CAPABILITIES": os.environ.get("NVIDIA_DRIVER_CAPABILITIES", ""),
    }
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    cp = run_capture([FFMPEG, "-hide_banner", "-version"], timeout=20)
    libs = re.findall(r"^(lib\w+)\s+(\d+)\.\s*(\d+)\.\s*(\d+)", cp.stdout.decode("utf-8", "replace"), re.M)
    info["ffmpeg_libs"] = {name: f"{a}.{b}.{c}" for name, a, b, c in libs}
    if with_cv2:
        try:
            import cv2
            import numpy

            build = cv2.getBuildInformation()
            info["cv2"] = cv2.__version__
            info["numpy"] = numpy.__version__
            info["cv2_ffmpeg"] = [
                ln.strip() for ln in build.splitlines() if any(k in ln for k in ("FFMPEG", "avcodec", "avformat", "swscale"))
            ]
        except ImportError:
            info["cv2"] = "unavailable"
    return info


# --------------------------------------------------------------------------- #
# Pixel code (encoder side; the decoder lives in the self-contained G4 script)
# --------------------------------------------------------------------------- #

from g4_processing_decode import (  # noqa: E402  (single source of the code layout)
    CODE_CELL_PX,
    CODE_CELLS,
    CODE_CHECK_BITS,
    CODE_FRAME_BITS,
    CODE_HI,
    CODE_LO,
    CODE_SIZE_PX,
    decode_pixel_code,
    pixel_code_checksum,
)


def encode_pixel_code(image: Any, serial: int, frame_id: int) -> None:
    """Stamp ``(serial, frame_id)`` into the top-left 64x64 block of ``image`` in place.

    Works on raw Bayer (2-D) and BGR (3-D) uint8 arrays.  Cells are uniform
    gray at two levels, so bilinear demosaic of a stamped Bayer frame gives the
    same gray block (away from cell borders, which the decoder does not sample).
    """
    import numpy as np

    if not (0 <= serial < 1 << 32 and 0 <= frame_id < 1 << CODE_FRAME_BITS):
        raise ValueError("pixel code: serial must fit 32 bits and frame_id 24 bits")
    value = (serial << (CODE_FRAME_BITS + CODE_CHECK_BITS)) | (frame_id << CODE_CHECK_BITS)
    value |= pixel_code_checksum(serial, frame_id)
    bits = np.array([(value >> (63 - i)) & 1 for i in range(64)], dtype=np.uint8).reshape(CODE_CELLS, CODE_CELLS)
    block = np.where(bits == 1, CODE_HI, CODE_LO).astype(np.uint8)
    block = np.kron(block, np.ones((CODE_CELL_PX, CODE_CELL_PX), dtype=np.uint8))
    if image.ndim == 3:
        image[:CODE_SIZE_PX, :CODE_SIZE_PX, :] = block[:, :, None]
    else:
        image[:CODE_SIZE_PX, :CODE_SIZE_PX] = block


# --------------------------------------------------------------------------- #
# Provisional Bayer bank
# --------------------------------------------------------------------------- #


@dataclasses.dataclass(frozen=True)
class NoiseModel:
    """Temporal sensor noise in 8-bit digital numbers: var = read^2 + shot_gain * signal.

    The defaults (sigma about 4.4 DN at mid-gray) stand in for a Sony IMX265
    at the moderate auto-gain of an indoor lab.  They are an ASSUMPTION of the
    provisional bank, not a measurement; WP27's bank (ideally derived from a
    consented recording) replaces it, and G1x reports the bank's bitrate so
    the two can be compared.
    """

    read_sigma: float = 2.0
    shot_gain: float = 0.12

    def sigma_at(self, signal: float) -> float:
        return math.sqrt(self.read_sigma**2 + self.shot_gain * signal)


class SceneGenerator:
    """Renders a loopable lab-like RGB scene and mosaics it to BayerRG8 with noise.

    Scene content: an illumination gradient, 1/f-like multi-scale texture,
    hard-edged furniture-like rectangles, a calibration-board-like checker
    patch, and two moving textured subjects whose motion is periodic in
    ``period`` frames (so a looped bank has no temporal discontinuity).
    """

    def __init__(self, width: int = WIDTH, height: int = HEIGHT, period: int = 48, seed: int = 20261209):
        import cv2
        import numpy as np

        self.width, self.height, self.period = width, height, period
        self._np, self._cv2 = np, cv2
        rng = np.random.default_rng(seed)
        self._seed = seed

        def fractal(h: int, w: int, cells=(256, 64, 16, 4), weights=(1.0, 0.6, 0.35, 0.2)):
            acc = np.zeros((h, w), np.float32)
            for cell, wt in zip(cells, weights):
                small = rng.standard_normal((h // cell + 3, w // cell + 3)).astype(np.float32)
                acc += wt * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
            acc -= acc.min()
            return acc / max(float(acc.max()), 1e-6)

        h, w = height, width
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        illum = 0.55 + 0.45 * (1.0 - yy / h) * (0.8 + 0.2 * np.cos(xx / w * np.pi))
        tex = fractal(h, w)
        tint = np.array([0.95, 1.0, 0.85], np.float32)  # warm indoor light, RGB
        bg = (40.0 + 150.0 * tex * illum)[:, :, None] * tint[None, None, :]

        # Furniture-like rectangles with their own albedo and fine texture.
        # (All sizes scale with the frame so small test geometries work too.)
        for _ in range(9):
            rw = int(rng.integers(max(2, w // 17), max(3, w // 4)))
            rh = int(rng.integers(max(2, h // 19), max(3, h // 4)))
            x0, y0 = int(rng.integers(0, w - rw)), int(rng.integers(h // 4, h - rh))
            albedo = rng.uniform(0.25, 1.2, size=3).astype(np.float32)
            patch = bg[y0 : y0 + rh, x0 : x0 + rw]
            fine = 0.85 + 0.3 * fractal(patch.shape[0], patch.shape[1], cells=(32, 8, 2), weights=(1.0, 0.6, 0.4))
            bg[y0 : y0 + rh, x0 : x0 + rw] = patch * albedo[None, None, :] * fine[:, :, None]

        # Checker patch (ChArUco-board-like high-contrast edges).
        cx0, cy0, sq = w // 8, h // 8, max(2, w // 57)
        board = ((np.add.outer(np.arange(8 * sq) // sq, np.arange(11 * sq) // sq) % 2) * 190 + 30).astype(np.float32)
        region = bg[cy0 : cy0 + board.shape[0], cx0 : cx0 + board.shape[1]]
        region[:] = board[: region.shape[0], : region.shape[1], None]

        self._background = np.clip(bg, 0, 255).astype(np.float32)
        # Subject textures (clothing-like), sampled with a moving offset.
        self._subj_tex = (60.0 + 150.0 * fractal(h, w, cells=(64, 16, 4), weights=(1.0, 0.7, 0.5)))[:, :, None] * np.array(
            [0.55, 0.75, 1.1], np.float32
        )
        self._ball_tex = (90.0 + 120.0 * fractal(h, w, cells=(32, 8), weights=(1.0, 0.8)))[:, :, None] * np.array(
            [1.15, 0.6, 0.5], np.float32
        )

    def rgb(self, index: int) -> Any:
        """Noise-free RGB frame ``index`` (float32, 0..255), periodic in ``period``."""
        np, cv2 = self._np, self._cv2
        h, w = self.height, self.width
        phase = 2.0 * math.pi * (index % self.period) / self.period
        frame = self._background.copy()

        def paste(tex, centre, axes, shift):
            mask = np.zeros((h, w), np.float32)
            cv2.ellipse(mask, centre, axes, 0, 0, 360, 1.0, -1, cv2.LINE_AA)
            mask = cv2.GaussianBlur(mask, (0, 0), 1.5)[:, :, None]
            moved = np.roll(tex, shift, axis=(0, 1))
            np.multiply(frame, 1.0 - mask, out=frame)
            np.add(frame, moved * mask, out=frame)

        # A person-sized subject swaying across the room.
        px = int(w * 0.5 + w * 0.22 * math.sin(phase))
        py = int(h * 0.58 + h * 0.03 * math.sin(2 * phase))
        paste(self._subj_tex, (px, py), (max(2, w * 150 // 2048), max(2, h * 420 // 1536)), (py, px))
        # A faster small object (hand / ball).
        bx = int(w * 0.5 + w * 0.3 * math.cos(2 * phase))
        by = int(h * 0.35 + h * 0.12 * math.sin(3 * phase))
        paste(self._ball_tex, (bx, by), (max(2, w * 70 // 2048),) * 2, (by, bx))
        return frame

    def bayer(self, index: int, noise: NoiseModel, noise_seed: Optional[int] = None) -> Any:
        """BayerRG8 (R at (0,0)) frame ``index`` with temporal sensor noise."""
        np = self._np
        rgb = self.rgb(index)
        raw = np.empty((self.height, self.width), np.float32)
        raw[0::2, 0::2] = rgb[0::2, 0::2, 0]
        raw[0::2, 1::2] = rgb[0::2, 1::2, 1]
        raw[1::2, 0::2] = rgb[1::2, 0::2, 1]
        raw[1::2, 1::2] = rgb[1::2, 1::2, 2]
        rng = np.random.default_rng((self._seed, 7919, index if noise_seed is None else noise_seed))
        sigma = np.sqrt(noise.read_sigma**2 + noise.shot_gain * np.clip(raw, 0, 255))
        raw += rng.standard_normal(raw.shape, dtype=np.float32) * sigma
        return np.clip(np.rint(raw), 0, 255).astype(np.uint8)


def demosaic_bgr(raw: Any) -> Any:
    """Exactly the Python acquisition's conversion (``fra:527-530``): BayerRG8 -> "BGR"."""
    import cv2

    return cv2.cvtColor(raw, cv2.COLOR_BAYER_RG2RGB)


def bgr_to_i420(bgr: Any) -> Any:
    """BT.601 limited-range BGR -> planar YUV 4:2:0 (what the encoders are fed)."""
    import cv2

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)


def i420_frame_bytes(width: int = WIDTH, height: int = HEIGHT) -> int:
    return width * height * 3 // 2


@dataclasses.dataclass
class Bank:
    """Raw I420 bank files on disk (page-cached; read by ffmpeg with ``-stream_loop``)."""

    directory: Path
    frames: int
    width: int
    height: int
    real: Path
    black: Path
    mixed: Path
    bayer: Path
    meta: Dict[str, Any]


def build_bank(
    directory: Path,
    frames: int = 48,
    seed: int = 20261209,
    noise: NoiseModel = NoiseModel(),
    width: int = WIDTH,
    height: int = HEIGHT,
    mixed_run: int = 12,
    serial: int = 99000001,
) -> Bank:
    """Generate the provisional bank: ``real`` (demosaiced noisy scene), ``black``
    (placeholder frames, exactly what a zero Bayer frame demosaics to) and
    ``mixed`` (alternating runs of ``mixed_run`` real and black frames).

    Also stores the first 16 Bayer frames (``bayer.npy``) for the demosaic bench.
    Disk use: ``3 * frames * 4.7 MB`` at 2048x1536 (about 680 MB for 48 frames).
    """
    import numpy as np

    directory.mkdir(parents=True, exist_ok=True)
    gen = SceneGenerator(width, height, period=frames, seed=seed)
    black_raw = np.zeros((height, width), np.uint8)
    black = bgr_to_i420(demosaic_bgr(black_raw)).tobytes()
    bank = Bank(
        directory=directory,
        frames=frames,
        width=width,
        height=height,
        real=directory / "bank_real.i420",
        black=directory / "bank_black.i420",
        mixed=directory / "bank_mixed.i420",
        bayer=directory / "bank_bayer.npy",
        meta={},
    )
    bayer_keep: List[Any] = []
    t0 = time.monotonic()
    with open(bank.real, "wb") as f_real, open(bank.black, "wb") as f_black, open(bank.mixed, "wb") as f_mixed:
        for i in range(frames):
            raw = gen.bayer(i, noise)
            encode_pixel_code(raw, serial, i)
            if len(bayer_keep) < 16:
                bayer_keep.append(raw)
            yuv = bgr_to_i420(demosaic_bgr(raw)).tobytes()
            f_real.write(yuv)
            f_black.write(black)
            f_mixed.write(yuv if (i // mixed_run) % 2 == 0 else black)
    np.save(bank.bayer, np.stack(bayer_keep))
    sample = bayer_keep[0].astype(np.float32)
    bank.meta = {
        "kind": "provisional generated bank (WP27's realistic bank supersedes it)",
        "frames": frames,
        "width": width,
        "height": height,
        "pixel_format_source": "BayerRG8 -> cv2.COLOR_BAYER_RG2RGB (as BGR) -> cv2.COLOR_BGR2YUV_I420",
        "seed": seed,
        "noise_model": {"read_sigma_dn": noise.read_sigma, "shot_gain": noise.shot_gain,
                        "sigma_at_mid_gray_dn": round(noise.sigma_at(128.0), 2)},
        "mixed_run_frames": mixed_run,
        "mean_raw_level_dn": round(float(sample.mean()), 1),
        "generation_seconds": round(time.monotonic() - t0, 1),
    }
    return bank


# --------------------------------------------------------------------------- #
# Encoder argument builders (the section 6.4 contract, via the ffmpeg CLI)
# --------------------------------------------------------------------------- #

VUI_ARGS = ["-color_range", "tv", "-colorspace", "smpte170m", "-color_primaries", "smpte170m", "-color_trc", "smpte170m"]


def cpu_encoder_args(codec: str, preset: str, crf: float, fps: Fraction, contract: bool = True) -> List[str]:
    """ffmpeg output options for a CPU lane: 8-bit 4:2:0, bf=0, closed GOP, g=round(fps).

    ``contract=False`` leaves GOP length and B-frames at the encoder's preset
    defaults (x265: keyint 250, B-frames on).  That is NOT the section 6.4
    contract; G1x uses it only to reconcile its numbers with earlier
    measurements that were taken with encoder defaults.
    """
    name = {"h265": "libx265", "h264": "libx264"}.get(codec)
    if name is None:
        raise ValueError(f"unknown codec {codec!r} (expected h265 or h264)")
    quiet = ["-x265-params", "log-level=error" + (":open-gop=0" if contract else "")] if codec == "h265" else []
    if not contract:
        return ["-c:v", name, "-preset", preset, "-crf", str(crf), *quiet, "-pix_fmt", "yuv420p"]
    gop = str(int(round(float(fps))))
    forced_idr = ["-forced-idr", "1"]
    return ["-c:v", name, "-preset", preset, "-crf", str(crf), *forced_idr, *quiet,
            "-pix_fmt", "yuv420p", "-g", gop, "-bf", "0", *VUI_ARGS]


def nvenc_encoder_args(codec: str, preset: str, gpu: int, fps: Fraction, cq: int = 23) -> List[str]:
    """ffmpeg output options for an NVENC lane (section 6.4 starting point: vbr + cq)."""
    gop = str(int(round(float(fps))))
    name = {"h265": "hevc_nvenc", "h264": "h264_nvenc"}[codec]
    return ["-c:v", name, "-gpu", str(gpu), "-preset", preset, "-rc", "vbr", "-cq", str(cq), "-b:v", "0",
            "-forced-idr", "1", "-pix_fmt", "yuv420p", "-g", gop, "-bf", "0", *VUI_ARGS]


def bank_input_args(bank_file: Path, fps: Fraction, paced: bool, width: int = WIDTH, height: int = HEIGHT) -> List[str]:
    """ffmpeg input options reading a looped raw I420 bank, optionally at real-time pace."""
    args = ["-re"] if paced else []
    return [*args, "-stream_loop", "-1", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-video_size", f"{width}x{height}",
            "-framerate", f"{fps.numerator}/{fps.denominator}", "-i", str(bank_file)]


def ffmpeg_lane_argv(input_args: Sequence[str], encoder_args: Sequence[str], output: Sequence[str]) -> List[str]:
    """A lane command with machine-readable progress on stdout every 0.5 s."""
    return [FFMPEG, "-hide_banner", "-nostdin", "-nostats", "-loglevel", "error", "-progress", "pipe:1",
            "-stats_period", "0.5", "-y", *input_args, "-an", *encoder_args, *output]


# --------------------------------------------------------------------------- #
# Concurrent lane runner
# --------------------------------------------------------------------------- #


@dataclasses.dataclass
class LaneSpec:
    name: str
    argv: List[str]
    cpus: Optional[List[int]] = None
    nice: int = 0
    output: Optional[Path] = None


@dataclasses.dataclass
class LaneResult:
    name: str
    returncode: int
    samples: List[Tuple[float, int]]  # (seconds since launch, cumulative frames)
    cpu_seconds: float
    wall_seconds: float
    stderr_tail: str
    output_bytes: Optional[int] = None

    @property
    def frames(self) -> int:
        return self.samples[-1][1] if self.samples else 0

    def window(self, start: float, end: float) -> Tuple[float, int]:
        """(seconds, frames) between the first sample >= start and the last sample <= end."""
        inside = [(t, f) for t, f in self.samples if start <= t <= end]
        if len(inside) < 2:
            return 0.0, 0
        return inside[-1][0] - inside[0][0], inside[-1][1] - inside[0][1]

    def fps(self, start: float, end: float) -> float:
        seconds, frames = self.window(start, end)
        return frames / seconds if seconds > 0 else 0.0

    def min_window_fps(self, start: float, end: float, span: float = 2.0) -> float:
        """Lowest fps over any ``span``-second stretch of samples inside [start, end]."""
        inside = [(t, f) for t, f in self.samples if start <= t <= end]
        worst = math.inf
        j = 0
        for i in range(len(inside)):
            while j < len(inside) and inside[j][0] - inside[i][0] < span:
                j += 1
            if j >= len(inside):
                break
            worst = min(worst, (inside[j][1] - inside[i][1]) / (inside[j][0] - inside[i][0]))
        return 0.0 if worst is math.inf else worst

    def opened(self) -> bool:
        """True if the encoder produced at least one frame (its session opened)."""
        return self.frames > 0


@dataclasses.dataclass
class HostLoad:
    """System-wide CPU use during a run, to expose interference from other processes."""

    wall_seconds: float
    busy_cores: float  # all processes, from /proc/stat
    lane_cores: float  # our ffmpeg children, from rusage
    loadavg_before: float

    @property
    def foreign_cores(self) -> float:
        return max(0.0, self.busy_cores - self.lane_cores)

    def as_dict(self) -> Dict[str, float]:
        return {
            "wall_seconds": round(self.wall_seconds, 2),
            "busy_cores": round(self.busy_cores, 2),
            "lane_cores": round(self.lane_cores, 2),
            "foreign_cores": round(self.foreign_cores, 2),
            "loadavg_before": round(self.loadavg_before, 2),
        }


def _proc_stat_busy_seconds() -> float:
    fields = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
    user, nice, system, _idle, _iowait, irq, softirq, steal = (int(x) for x in fields[:8])
    return (user + nice + system + irq + softirq + steal) / os.sysconf("SC_CLK_TCK")


def parse_progress_line(line: str) -> Optional[int]:
    """Frame count from one ``-progress`` line (``frame=123``), else ``None``."""
    if line.startswith("frame="):
        try:
            return int(line[6:].strip())
        except ValueError:
            return None
    return None


def run_lanes(
    specs: Sequence[LaneSpec],
    duration_s: float,
    grace_s: float = 30.0,
    on_tick: Optional[Any] = None,
    tick_s: float = 1.0,
) -> Tuple[List[LaneResult], HostLoad]:
    """Run all lanes concurrently for ``duration_s`` seconds, then stop them with SIGINT.

    ffmpeg finalises its output on SIGINT (exit status 255), so files are valid.
    Lanes that exit early (for example an NVENC session that could not open)
    are reaped with their own status.  ``on_tick(elapsed)`` is called about
    every ``tick_s`` seconds while the lanes run (used by G1 to sample
    ``nvidia-smi``).
    """
    procs: List[subprocess.Popen] = []
    samples: List[List[Tuple[float, int]]] = [[] for _ in specs]
    stderr_buf: List[List[str]] = [[] for _ in specs]
    threads: List[threading.Thread] = []
    load_before = os.getloadavg()[0]
    busy0 = _proc_stat_busy_seconds()
    t_launch = time.monotonic()

    def preexec(spec: LaneSpec):
        def fn():
            if spec.cpus:
                os.sched_setaffinity(0, spec.cpus)
            if spec.nice:
                os.nice(spec.nice)
        return fn

    def read_progress(idx: int, stream):
        for raw in iter(stream.readline, b""):
            frame = parse_progress_line(raw.decode("ascii", "replace"))
            if frame is not None:
                samples[idx].append((time.monotonic() - t_launch, frame))

    def read_stderr(idx: int, stream):
        for raw in iter(stream.readline, b""):
            buf = stderr_buf[idx]
            buf.append(raw.decode("utf-8", "replace").rstrip())
            del buf[:-40]

    try:
        for idx, spec in enumerate(specs):
            proc = subprocess.Popen(spec.argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    stdin=subprocess.DEVNULL, preexec_fn=preexec(spec))
            procs.append(proc)
            for target, stream in ((read_progress, proc.stdout), (read_stderr, proc.stderr)):
                th = threading.Thread(target=target, args=(idx, stream), daemon=True)
                th.start()
                threads.append(th)

        deadline = t_launch + duration_s
        while True:
            now = time.monotonic()
            if now >= deadline:
                break
            if on_tick is not None:
                on_tick(now - t_launch)
            time.sleep(min(tick_s, max(0.0, deadline - time.monotonic())))
    finally:
        # os.kill, not Popen.send_signal: the latter polls first and would reap a
        # lane that already exited, losing its rusage.  The pids cannot be reused
        # because nothing has waited on them yet.
        for proc in procs:
            with contextlib.suppress(ProcessLookupError):
                os.kill(proc.pid, signal.SIGINT)

    # Reap with rusage; a watchdog kills anything that ignores SIGINT.
    reaped: set = set()
    all_reaped = threading.Event()

    def watchdog():
        if all_reaped.wait(grace_s):
            return
        for proc in procs:
            if proc.pid not in reaped:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(proc.pid, signal.SIGKILL)

    wd = threading.Thread(target=watchdog, daemon=True)
    wd.start()
    results: List[LaneResult] = []
    for idx, (spec, proc) in enumerate(zip(specs, procs)):
        _pid, status, usage = os.wait4(proc.pid, 0)
        reaped.add(proc.pid)
        proc.returncode = os.waitstatus_to_exitcode(status)
        results.append(
            LaneResult(
                name=spec.name,
                returncode=proc.returncode,
                samples=samples[idx],
                cpu_seconds=usage.ru_utime + usage.ru_stime,
                wall_seconds=time.monotonic() - t_launch,
                stderr_tail="",
            )
        )
    all_reaped.set()
    wall = time.monotonic() - t_launch
    busy = _proc_stat_busy_seconds() - busy0
    for th in threads:
        th.join(timeout=5)
    for idx, (spec, res) in enumerate(zip(specs, results)):
        res.stderr_tail = "\n".join(stderr_buf[idx][-12:])
        if spec.output is not None and spec.output.is_file():
            res.output_bytes = spec.output.stat().st_size
        for stream in (procs[idx].stdout, procs[idx].stderr):
            with contextlib.suppress(Exception):
                stream.close()
    load = HostLoad(wall_seconds=wall, busy_cores=busy / wall, lane_cores=sum(r.cpu_seconds for r in results) / wall,
                    loadavg_before=load_before)
    return results, load


def lane_exit_ok(returncode: int) -> bool:
    """ffmpeg exits 255 after a SIGINT-triggered clean finish and 0 on its own end."""
    return returncode in (0, 255)


# --------------------------------------------------------------------------- #
# Probes used by G3
# --------------------------------------------------------------------------- #


def ffprobe_stream(path: os.PathLike | str, count_frames: bool = True, frames: bool = False) -> Dict[str, Any]:
    """ffprobe the first video stream; ``frames=True`` adds per-frame pict_type/key_frame/pts."""
    entries = (
        "stream=codec_name,profile,pix_fmt,width,height,has_b_frames,time_base,r_frame_rate,avg_frame_rate,"
        "nb_frames,nb_read_frames,duration,duration_ts,start_time,codec_tag_string,color_range,color_space,"
        "color_transfer,color_primaries:stream_tags:format=format_name,duration,size:format_tags"
    )
    if frames:
        entries += ":frame=pict_type,key_frame,pkt_pts,pkt_duration"
    argv = [FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", entries, "-of", "json"]
    if count_frames:
        argv.insert(3, "-count_frames")
    cp = run_capture([*argv, str(path)], timeout=600)
    if cp.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {cp.stderr.decode('utf-8', 'replace')[-400:]}")
    data = json.loads(cp.stdout)
    stream = dict(data["streams"][0]) if data.get("streams") else {}
    stream["format"] = data.get("format", {})
    if frames:
        stream["frames"] = data.get("frames", [])
    return stream


_MP4_CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts"}


def _iter_boxes(buf: bytes, start: int, end: int) -> Iterator[Tuple[bytes, int, int]]:
    pos = start
    while pos + 8 <= end:
        size, kind = struct.unpack(">I4s", buf[pos : pos + 8])
        header = 8
        if size == 1:
            size = struct.unpack(">Q", buf[pos + 8 : pos + 16])[0]
            header = 16
        elif size == 0:
            size = end - pos
        if size < header or pos + size > end:
            return
        yield kind, pos + header, pos + size
        pos += size


def parse_mp4_timing(path: os.PathLike | str) -> Dict[str, Any]:
    """Timing boxes of the first video track of an MP4 (``moov`` read fully into memory).

    Returns ``movie_timescale``, ``media_timescale``, ``media_duration``,
    ``stts`` (list of ``[sample_count, sample_delta]``), ``elst`` (edit list
    entries ``[segment_duration, media_time]``), ``sample_entry`` (e.g. ``hvc1``)
    and ``moov_before_mdat`` (faststart).
    """
    data = Path(path).read_bytes()
    out: Dict[str, Any] = {"stts": None, "elst": [], "sample_entry": None}
    top = [(k, s, e) for k, s, e in _iter_boxes(data, 0, len(data))]
    order = [k.decode("latin1") for k, _, _ in top]
    if "moov" in order and "mdat" in order:
        out["moov_before_mdat"] = order.index("moov") < order.index("mdat")

    def walk(start: int, end: int, track: Dict[str, Any]):
        for kind, s, e in _iter_boxes(data, start, end):
            if kind == b"mvhd":
                version = data[s]
                out["movie_timescale"] = struct.unpack(">I", data[s + (20 if version else 12) : s + (24 if version else 16)])[0]
            elif kind == b"trak":
                tr: Dict[str, Any] = {"elst": []}
                walk(s, e, tr)
                if tr.get("handler") == "vide" and out["stts"] is None:
                    out.update({k: v for k, v in tr.items() if k != "handler"})
            elif kind == b"hdlr":
                track["handler"] = data[s + 8 : s + 12].decode("latin1")
            elif kind == b"mdhd":
                version = data[s]
                if version:
                    ts, dur = struct.unpack(">IQ", data[s + 20 : s + 32])
                else:
                    ts, dur = struct.unpack(">II", data[s + 12 : s + 20])
                track["media_timescale"], track["media_duration"] = ts, dur
            elif kind == b"elst":
                version = data[s]
                count = struct.unpack(">I", data[s + 4 : s + 8])[0]
                pos = s + 8
                for _ in range(count):
                    if version:
                        seg, media_time = struct.unpack(">Qq", data[pos : pos + 16])
                        pos += 20
                    else:
                        seg, media_time = struct.unpack(">Ii", data[pos : pos + 8])
                        pos += 12
                    track["elst"].append([seg, media_time])
            elif kind == b"stts":
                count = struct.unpack(">I", data[s + 4 : s + 8])[0]
                track["stts"] = [list(struct.unpack(">II", data[s + 8 + 8 * i : s + 16 + 8 * i])) for i in range(count)]
            elif kind == b"stsd":
                track["sample_entry"] = data[s + 12 : s + 16].decode("latin1")
            elif kind in _MP4_CONTAINERS:
                walk(s, e, track)

    walk(0, len(data), {})
    return out


def _ebml_uint_after(data: bytes, element_id: bytes) -> Optional[int]:
    pos = data.find(element_id)
    if pos < 0:
        return None
    size_byte = data[pos + len(element_id)]
    if not 0x81 <= size_byte <= 0x88:
        return None
    n = size_byte & 0x0F
    start = pos + len(element_id) + 1
    return int.from_bytes(data[start : start + n], "big")


def parse_mkv_timing(path: os.PathLike | str) -> Dict[str, Any]:
    """``TimestampScale`` and the video track's ``DefaultDuration`` (ns) of a Matroska file.

    A header byte scan (first 64 KiB) for the two element IDs, which is enough
    for libavformat-written files where SegmentInfo and Tracks come first.
    """
    with open(path, "rb") as fh:
        head = fh.read(65536)
    return {
        "timestamp_scale_ns": _ebml_uint_after(head, b"\x2a\xd7\xb1"),
        "default_duration_ns": _ebml_uint_after(head, b"\x23\xe3\x83"),
    }


def annexb_stream(path: os.PathLike | str, codec: str = "h265") -> bytes:
    """The video track as an Annex-B elementary stream (stream copy, no re-encode)."""
    bsf, fmt = {"h265": ("hevc_mp4toannexb", "hevc"), "h264": ("h264_mp4toannexb", "h264")}[codec]
    cp = run_capture([FFMPEG, "-v", "error", "-i", str(path), "-map", "0:v:0", "-c", "copy", "-bsf:v", bsf, "-f", fmt, "pipe:1"],
                     timeout=900)
    if cp.returncode != 0:
        raise RuntimeError(f"elementary stream extraction failed on {path}: {cp.stderr.decode('utf-8', 'replace')[-300:]}")
    return cp.stdout


def split_annexb(stream: bytes) -> List[bytes]:
    """NAL units of an Annex-B stream (start codes and their zero padding removed)."""
    nals: List[bytes] = []
    parts = stream.split(b"\x00\x00\x01")
    for part in parts[1:]:
        # A following 4-byte start code leaves one zero byte at the end of this
        # NAL; a NAL never ends in 0x00 (RBSP trailing bits), so stripping is exact.
        nal = part.rstrip(b"\x00")
        if nal:
            nals.append(nal)
    return nals


def vcl_nal_md5(path: os.PathLike | str, codec: str = "h265") -> Dict[str, Any]:
    """MD5 over the coded slice NAL units only, plus their count.

    Two containers of the same encode must agree on this exactly: a remux may
    move or drop parameter sets, SEI and access-unit delimiters (the MP4 muxer
    keeps parameter sets in ``hvcC`` for ``hvc1``), but never touches a slice.
    """
    import hashlib

    digest = hashlib.md5()
    count = 0
    for nal in split_annexb(annexb_stream(path, codec)):
        is_vcl = ((nal[0] >> 1) & 0x3F) < 32 if codec == "h265" else (nal[0] & 0x1F) in (1, 5)
        if is_vcl:
            digest.update(len(nal).to_bytes(4, "big"))
            digest.update(nal)
            count += 1
    return {"md5": digest.hexdigest(), "vcl_nals": count}


def decoded_md5(path: os.PathLike | str) -> str:
    """MD5 of every decoded frame (ffmpeg's ``md5`` muxer over raw yuv420p)."""
    cp = run_capture([FFMPEG, "-v", "error", "-i", str(path), "-map", "0:v:0", "-pix_fmt", "yuv420p", "-f", "md5", "pipe:1"],
                     timeout=1800)
    if cp.returncode != 0:
        raise RuntimeError(f"decode failed on {path}: {cp.stderr.decode('utf-8', 'replace')[-300:]}")
    return cp.stdout.decode("ascii", "replace").strip()
