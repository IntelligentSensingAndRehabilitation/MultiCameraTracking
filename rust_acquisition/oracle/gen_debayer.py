#!/usr/bin/env python3
"""Pixel-path goldens: demosaic, colour conversion and the Mono LUT (plan §6.4, WP30).

The Python recorder converts raw frames with ``cv2.cvtColor`` and hands the result
to ``cv2.VideoWriter`` (``flir_recording_api.py:528-552`` in the oracle tree O)::

    BayerRG8 -> cv2.COLOR_BAYER_RG2RGB (46)      BayerBG8 -> cv2.COLOR_BAYER_BG2RGB (48)
    Mono8    -> unchanged, cv2.VideoWriter(..., isColor=False)

This generator runs those cv2 calls and writes their inputs and outputs to
``rust_acquisition/fixtures/debayer/``. The Rust ``encoder`` crate
(``debayer.rs``, ``csc.rs``, ``mono.rs``) is tested against the files at E0
(bit-exact), with no Python needed at ``cargo test`` time. Three sets:

``cases.json`` + ``random/``
    50 demosaic cases. Small ones store the mosaic and both cv2 outputs as ``.npy``;
    large ones (camera geometries) are regenerated in Rust from a SplitMix64 seed
    and compared by SHA-256, because a 3 MP golden is 9 MB. Every case also has
    the reference I420 frame of each output (see below).
``csc_cases.json`` + ``csc/``
    BGR -> YUV 4:2:0 cases of the reference BT.601 limited-range conversion, and
    SHA-256 digests of Y, U and V over all 2^24 colours.
``mono_cases.json`` + ``mono_lut.npy`` + ``mono/``
    The Mono LUT, measured through ``cv2.VideoWriter(isColor=False)`` and through
    swscale, and Mono frames converted by swscale.

The reference colour conversion (normative; ``csc.rs`` documents the same)::

    Y = ( 269484*R + 528482*G + 102760*B +  16*2^20 + 2^19) >> 20     per pixel
    U = (-155188*R - 305135*G + 460324*B + 128*2^20 + 2^19) >> 20     on 2x2 block means
    V = ( 460324*R - 385875*G -  74448*B + 128*2^20 + 2^19) >> 20     on 2x2 block means
    block mean m = (p00 + p01 + p10 + p11 + 2) >> 2, edge columns/rows repeated

It is implemented here in NumPy (``ref_i420``) and anchored to cv2 on every run:
Y, U and V of all 2^24 colours equal ``cv2.cvtColor(..., COLOR_BGR2YUV_I420)``, and
the block mean equals ``cv2.resize(..., INTER_AREA)``. A failed anchor aborts the
generation.

Real frames (acceptance: 20 real frames) are derived from recorded video, which is
PHI. They are never written inside the repository::

    python3 rust_acquisition/oracle/gen_debayer.py \
        --real-source /data --real-out /data/rust-acq-test/wp30_debayer_real

Usage (the guards of plan §9.0 are loaded first, always)::

    python3 rust_acquisition/oracle/gen_debayer.py            # (re)generate in place
    python3 rust_acquisition/oracle/gen_debayer.py --check    # regenerate to a temp dir, compare

``--check`` exits 0 only if regeneration is a byte-identical no-op.

**Provisional goldens.** The acceptance row asks for the production acquisition
image's cv2 (owner decision D11, its ``pip freeze``). Until D11 is provided the
generator runs with whatever cv2 is installed and flags the MANIFEST
``"provisional": true``; pass ``--production`` only inside a venv pinned to the
production versions.

No hardware and no DataJoint: nothing here imports PySpin, ``multi_camera`` or
``datajoint``. The FFmpeg command line is used for two things only: reading back the
raw Y plane of the cv2-written Mono video, and running swscale directly.
"""

from __future__ import annotations

import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# The guards must be the first project import (plan §9.0).
import rust_acquisition.oracle.guards as guards  # noqa: E402,F401

import argparse  # noqa: E402
import filecmp  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

GENERATOR_REL = "rust_acquisition/oracle/gen_debayer.py"
DEFAULT_OUT = os.path.join(REPO_ROOT, "rust_acquisition", "fixtures", "debayer")

# --- the oracle tree O (plan §2.1): only the pixel-path lines matter here ---------------
ORACLE_BASE_COMMIT = "4e915291d884c1b8752725721feb5a589822b4c3"
FRA_REL = "multi_camera/acquisition/flir_recording_api.py"
# Source lines of O that define the pixel path. The two fixes that turn the base
# commit into O (K1, K31) do not touch them; the generator refuses to run if the
# base commit's file does not contain every one of them.
ORACLE_PIXEL_PATH_LINES = (
    'if pixel_format == "BayerRG8":',
    "im = cv2.cvtColor(im, cv2.COLOR_BAYER_RG2RGB)",
    'elif pixel_format == "BayerBG8":',
    "im = cv2.cvtColor(im, cv2.COLOR_BAYER_BG2RGB)",
    'fourcc = cv2.VideoWriter_fourcc(*"mp4v")',
    'if pixel_format == "Mono8":',
    "isColor=False,",
)

CODES = (("cv46", "COLOR_BAYER_RG2RGB", 46, "BayerRG8"), ("cv48", "COLOR_BAYER_BG2RGB", 48, "BayerBG8"))

# --- the reference colour conversion -----------------------------------------------------
SHIFT = 20
Y_FROM_BGR = (102760, 528482, 269484)
U_FROM_BGR = (460324, -305135, -155188)
V_FROM_BGR = (-74448, -385875, 460324)
Y_OFFSET = (16 << SHIFT) + (1 << (SHIFT - 1))
UV_OFFSET = (128 << SHIFT) + (1 << (SHIFT - 1))

# --- seeds ---------------------------------------------------------------------------------
SEED_BAYER = 0x4D43545F42415952  # "MCT_BAYR"
SEED_CSC = 0x4D43545F43534331  # "MCT_CSC1"
SEED_MONO = 0x4D43545F4D4F4E4F  # "MCT_MONO"
SEED_REAL = 0x4D43545F5245414C  # "MCT_REAL"

MASK64 = (1 << 64) - 1
N_REAL_FRAMES = 20


class GenError(RuntimeError):
    """The generator cannot produce trustworthy fixtures (failed anchor or self-check)."""


# ======================================================================================
# Deterministic content
# ======================================================================================


def splitmix_bytes(seed: int, n: int) -> bytes:
    """``n`` bytes: SplitMix64 outputs for states ``seed + k*GAMMA`` (k = 1, 2, ...),
    each contributing 8 bytes little-endian. The Rust tests port this exactly."""
    count = (n + 7) // 8
    with np.errstate(over="ignore"):
        z = np.uint64(seed & MASK64) + np.arange(1, count + 1, dtype=np.uint64) * np.uint64(
            0x9E3779B97F4A7C15
        )
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return z.astype("<u8").tobytes()[:n]


def content(kind: str, seed: int, shape: tuple) -> np.ndarray:
    """A deterministic ``uint8`` array. ``uniform``, ``extremes`` and ``high`` are the
    kinds the Rust tests can regenerate (large cases); the others are only stored."""
    n = int(np.prod(shape))
    base = np.frombuffer(splitmix_bytes(seed, n), dtype=np.uint8).reshape(shape)
    if kind == "uniform":
        return base.copy()
    if kind == "extremes":  # 0 or 255: every rounding carry and the saturated sums
        return np.where(base & 0x80, 255, 0).astype(np.uint8)
    if kind == "high":  # 252..255: sums next to the top of the range
        return (base | 0xFC).astype(np.uint8)
    if kind == "low":  # 0..3: rounding of small sums
        return (base & 0x03).astype(np.uint8)
    if kind == "white":
        return np.full(shape, 255, dtype=np.uint8)
    if kind == "gradient":  # smooth scene plus one bit of noise
        h, w = shape[0], shape[1]
        yy, xx = np.mgrid[0:h, 0:w]
        smooth = (xx * 255 // max(w - 1, 1) + yy * 255 // max(h - 1, 1)) // 2
        if len(shape) == 3:
            smooth = np.stack([smooth, 255 - smooth, (smooth * 3) % 256], axis=-1)
        return ((smooth + (base & 1)) % 256).astype(np.uint8)
    if kind == "primaries":  # saturated colours in 3x3 patches (BGR images only)
        h, w = shape[0], shape[1]
        yy, xx = np.mgrid[0:h, 0:w]
        idx = (xx // 3 + 2 * (yy // 3)) % 8
        return np.stack([(idx & 1) * 255, ((idx >> 1) & 1) * 255, ((idx >> 2) & 1) * 255], axis=-1).astype(
            np.uint8
        )
    raise GenError(f"unknown content kind {kind!r}")


GENERATED_KINDS = ("uniform", "extremes", "high")


# ======================================================================================
# Reference implementations
# ======================================================================================


def ref_demosaic(raw: np.ndarray, code: int) -> np.ndarray:
    """The algorithm ``debayer.rs`` documents, written independently of cv2. The
    generator asserts it equals ``cv2.cvtColor`` on every case, so the documented
    algorithm is known to be the one cv2 runs (with this cv2 version)."""
    h, w = raw.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    if h <= 2 or w <= 2:
        return out
    s = raw.astype(np.int32)
    up, down = s[:-2, 1:-1], s[2:, 1:-1]
    left, right = s[1:-1, :-2], s[1:-1, 2:]
    own = s[1:-1, 1:-1]
    vert = (up + down + 1) >> 1
    horz = (left + right + 1) >> 1
    cross = (up + down + left + right + 2) >> 2
    diag = (s[:-2, :-2] + s[:-2, 2:] + s[2:, :-2] + s[2:, 2:] + 2) >> 2
    yy, xx = np.mgrid[1 : h - 1, 1 : w - 1]
    green = ((xx + yy) % 2) == 1
    p = np.where(green, vert, diag)
    g = np.where(green, own, cross)
    q = np.where(green, horz, own)
    p_is_c0 = (code == 46) ^ ((yy % 2) == 1)
    out[1:-1, 1:-1, 0] = np.where(p_is_c0, p, q)
    out[1:-1, 1:-1, 1] = g
    out[1:-1, 1:-1, 2] = np.where(p_is_c0, q, p)
    out[1:-1, 0] = out[1:-1, 1]
    out[1:-1, w - 1] = out[1:-1, w - 2]
    out[0] = out[1]
    out[h - 1] = out[h - 2]
    return out


def _dot(coef: tuple, b: np.ndarray, g: np.ndarray, r: np.ndarray, offset: int) -> np.ndarray:
    return (coef[0] * b + coef[1] * g + coef[2] * r + offset) >> SHIFT


def ref_planes(bgr: np.ndarray) -> tuple:
    """Reference Y, U, V planes of a BGR image (module docstring)."""
    h, w, _ = bgr.shape
    v64 = bgr.astype(np.int64)
    y = _dot(Y_FROM_BGR, v64[..., 0], v64[..., 1], v64[..., 2], Y_OFFSET)
    pad = np.pad(v64, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")
    mean = (pad[0::2, 0::2] + pad[0::2, 1::2] + pad[1::2, 0::2] + pad[1::2, 1::2] + 2) >> 2
    u = _dot(U_FROM_BGR, mean[..., 0], mean[..., 1], mean[..., 2], UV_OFFSET)
    v = _dot(V_FROM_BGR, mean[..., 0], mean[..., 1], mean[..., 2], UV_OFFSET)
    for name, plane, lo, hi in (("Y", y, 16, 235), ("U", u, 16, 240), ("V", v, 16, 240)):
        if plane.size and (plane.min() < lo or plane.max() > hi):
            raise GenError(f"reference {name} outside the limited range")
    return y.astype(np.uint8), u.astype(np.uint8), v.astype(np.uint8)


def ref_i420(bgr: np.ndarray) -> np.ndarray:
    """Reference I420 frame: Y, then U, then V, no padding, as a 1-D array."""
    y, u, v = ref_planes(bgr)
    return np.concatenate([y.ravel(), u.ravel(), v.ravel()])


def mono_lut_closed_form() -> np.ndarray:
    x = np.arange(256, dtype=np.int64)
    return (16 + (2 * 219 * x + 255) // (2 * 255)).astype(np.uint8)


# ======================================================================================
# Anchors to cv2 / swscale
# ======================================================================================


def anchor_csc_to_cv2() -> dict:
    """Prove the reference formulas against ``cv2.cvtColor(COLOR_BGR2YUV_I420)`` on all
    2^24 colours, and the block mean against ``cv2.resize(INTER_AREA)``. Returns the
    colour-cube digests (index ``r << 16 | g << 8 | b``)."""
    hashes = {name: hashlib.sha256() for name in "yuv"}
    g_axis, b_axis = np.mgrid[0:256, 0:256].astype(np.uint8)
    max_float_err = 0.0
    for r in range(256):
        tile = np.stack([b_axis, g_axis, np.full_like(g_axis, r)], axis=-1)  # [g, b] -> colour
        b64, g64, r64 = (tile[..., k].astype(np.int64) for k in range(3))
        # The three formulas per colour (no block mean here).
        y = _dot(Y_FROM_BGR, b64, g64, r64, Y_OFFSET).astype(np.uint8)
        u = _dot(U_FROM_BGR, b64, g64, r64, UV_OFFSET).astype(np.uint8)
        v = _dot(V_FROM_BGR, b64, g64, r64, UV_OFFSET).astype(np.uint8)
        # cv2 samples chroma at the top-left pixel of each 2x2 block, so give every
        # colour its own block.
        blocks = np.repeat(np.repeat(tile, 2, axis=0), 2, axis=1)
        i420 = cv2.cvtColor(blocks, cv2.COLOR_BGR2YUV_I420)
        cv_y = i420[:512][::2, ::2]
        cv_u = i420[512:640].reshape(256, 256)
        cv_v = i420[640:768].reshape(256, 256)
        if not (np.array_equal(cv_y, y) and np.array_equal(cv_u, u) and np.array_equal(cv_v, v)):
            raise GenError(f"reference CSC differs from cv2.COLOR_BGR2YUV_I420 at r={r}")
        if not np.array_equal(i420[:512], np.repeat(np.repeat(y, 2, axis=0), 2, axis=1)):
            raise GenError("cv2 Y plane is not per-pixel")
        # The textbook real-valued BT.601 limited-range conversion, for the record.
        bf, gf, rf = (tile[..., k].astype(np.float64) for k in range(3))
        yf = 16 + 219 * (0.299 * rf + 0.587 * gf + 0.114 * bf) / 255
        uf = 128 + 224 * (-0.168736 * rf - 0.331264 * gf + 0.5 * bf) / 255
        vf = 128 + 224 * (0.5 * rf - 0.418688 * gf - 0.081312 * bf) / 255
        for exact, got in ((yf, y), (uf, u), (vf, v)):
            max_float_err = max(max_float_err, float(np.abs(exact - got).max()))
        for name, plane in (("y", y), ("u", u), ("v", v)):
            hashes[name].update(plane.tobytes())  # row-major: index = g << 8 | b within r
    # cv2's constants are BT.601 rounded to three decimals (0.439, 0.291, ...), so the
    # integer result can be up to ~0.1 further from the real-valued conversion than
    # rounding alone (0.5) explains. It must stay within one code value.
    if max_float_err >= 1.0:
        raise GenError(f"reference CSC is {max_float_err} away from real-valued BT.601")

    # Block mean == cv2 INTER_AREA at exactly half size (even sizes).
    for i, (w, h) in enumerate(((64, 48), (130, 6), (2, 2), (34, 34))):
        bgr = content("uniform" if i % 2 == 0 else "extremes", SEED_CSC + 0x1000 + i, (h, w, 3))
        area = cv2.resize(bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        v64 = bgr.astype(np.int64)
        mean = (v64[0::2, 0::2] + v64[0::2, 1::2] + v64[1::2, 0::2] + v64[1::2, 1::2] + 2) >> 2
        if not np.array_equal(area, mean.astype(np.uint8)):
            raise GenError("2x2 block mean differs from cv2.resize(INTER_AREA)")
        # Whole-frame statement: Y is cv2's Y; chroma is cv2's chroma of the block means.
        y, u, v = ref_planes(bgr)
        cv_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
        cv_mean = cv2.cvtColor(np.repeat(np.repeat(area, 2, axis=0), 2, axis=1), cv2.COLOR_BGR2YUV_I420)
        ch, cw = h // 2, w // 2
        if not (
            np.array_equal(cv_full[:h], y)
            and np.array_equal(cv_mean[h:].ravel()[: ch * cw].reshape(ch, cw), u)
            and np.array_equal(cv_mean[h:].ravel()[ch * cw :].reshape(ch, cw), v)
        ):
            raise GenError("reference I420 frame differs from the cv2 construction")
    return {
        "index": "r << 16 | g << 8 | b",
        "y_sha256": hashes["y"].hexdigest(),
        "u_sha256": hashes["u"].hexdigest(),
        "v_sha256": hashes["v"].hexdigest(),
        "max_abs_error_vs_real_valued_bt601": round(max_float_err, 6),
    }


def _run(cmd: list, data: bytes | None = None) -> bytes:
    proc = subprocess.run(cmd, input=data, capture_output=True, check=False)
    if proc.returncode != 0:
        raise GenError(f"{cmd[0]} failed ({proc.returncode}): {proc.stderr.decode(errors='replace')[-400:]}")
    return proc.stdout


def swscale_gray_to_yuv420p(mono: np.ndarray) -> np.ndarray:
    """GRAY8 -> YUV420P through swscale (FFmpeg command line, bicubic: the flag cv2's
    FFmpeg backend uses). Returns the I420 frame as a 1-D array."""
    h, w = mono.shape
    out = _run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-i", "-",
         "-sws_flags", "bicubic", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"],
        mono.tobytes(),
    )  # fmt: skip
    cw, ch = (w + 1) // 2, (h + 1) // 2
    if len(out) != w * h + 2 * cw * ch:
        raise GenError(f"swscale returned {len(out)} bytes for a {w}x{h} frame")
    return np.frombuffer(out, dtype=np.uint8).copy()


def measure_mono_lut(workdir: str) -> tuple:
    """Measure the Mono LUT three ways and require agreement (plan §6.4)."""
    # (1) The production path: cv2.VideoWriter(isColor=False), mp4v. One flat frame per
    # raw value: a flat MPEG-4 block is DC only, so the codec loss does not smear the
    # value (flatness is checked; exactness follows from the agreement with (2)). The
    # raw Y plane is read back with the FFmpeg command line (yuv420p out of a yuv420p
    # stream: no conversion on the way back).
    w, h = 64, 48
    path = os.path.join(workdir, "mono_flat.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h), isColor=False)
    if not writer.isOpened():
        raise GenError("cv2.VideoWriter(mp4v, isColor=False) did not open")
    for value in range(256):
        writer.write(np.full((h, w), value, dtype=np.uint8))
    writer.release()
    probe = _run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,pix_fmt,color_range", "-of", "csv=p=0", path]
    ).decode().strip()  # fmt: skip
    if not probe.startswith("mpeg4,yuv420p"):
        raise GenError(f"unexpected stream written by cv2: {probe!r}")
    raw = _run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
    frame = w * h * 3 // 2
    if len(raw) != 256 * frame:
        raise GenError(f"decoded {len(raw) / frame} frames of the Mono video, expected 256")
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(256, frame)
    luma, chroma = frames[:, : w * h], frames[:, w * h :]
    if not (luma == luma[:, :1]).all():
        raise GenError("decoded flat Mono frames are not flat: the LUT cannot be read exactly")
    if not (chroma == 128).all():
        raise GenError("Mono video has chroma other than 128")
    lut_cv2 = luma[:, 0].copy()

    # (2) swscale directly, on a ramp (and on noise: the mapping must be per pixel).
    ramp = np.repeat(np.arange(256, dtype=np.uint8)[None, :], 16, axis=0)
    sws = swscale_gray_to_yuv420p(ramp)
    sws_y = sws[: 256 * 16].reshape(16, 256)
    if not (sws_y == sws_y[0]).all() or not (sws[256 * 16 :] == 128).all():
        raise GenError("swscale GRAY8 -> YUV420P is not a per-pixel luma map with grey chroma")
    lut_sws = sws_y[0].copy()

    # (3) the closed form used by mono.rs.
    lut_formula = mono_lut_closed_form()
    if not (np.array_equal(lut_cv2, lut_sws) and np.array_equal(lut_cv2, lut_formula)):
        raise GenError(
            "Mono LUT measurements disagree: "
            f"cv2/mp4v vs swscale {int(np.abs(lut_cv2.astype(int) - lut_sws).max())}, "
            f"cv2/mp4v vs closed form {int(np.abs(lut_cv2.astype(int) - lut_formula).max())}"
        )
    if lut_cv2[0] == 16 and lut_cv2[255] == 235:
        color_range = "tv"
    elif np.array_equal(lut_cv2, np.arange(256)):
        color_range = "pc"
    else:
        raise GenError("Mono LUT is neither limited range nor the identity")
    derivation = {
        "methods": [
            "cv2.VideoWriter(fourcc=mp4v, isColor=False) on 256 flat 64x48 frames; raw Y read back "
            "with `ffmpeg -f rawvideo -pix_fmt yuv420p`",
            "swscale GRAY8 -> YUV420P (`ffmpeg -sws_flags bicubic`) on a 0..255 ramp",
            "closed form Y = 16 + (438*x + 255) // 510 = round(16 + x*219/255)",
        ],
        "all_agree": True,
        "stream_written_by_cv2": probe,
    }
    return lut_cv2, color_range, derivation


# ======================================================================================
# Case tables
# ======================================================================================

# (width, height, content): small cases, stored as .npy. Sizes cross the 16- and
# 32-pixel vector widths in both directions and include every degenerate shape.
STORED_BAYER = (
    (1, 1, "uniform"), (2, 2, "uniform"), (2, 7, "uniform"), (7, 2, "uniform"),
    (1, 9, "uniform"), (9, 1, "uniform"),
    (3, 3, "uniform"), (3, 4, "uniform"), (4, 3, "uniform"), (4, 4, "extremes"),
    (5, 5, "uniform"), (7, 9, "extremes"), (8, 8, "high"), (16, 16, "uniform"),
    (17, 16, "extremes"), (16, 17, "uniform"), (31, 33, "uniform"), (32, 32, "extremes"),
    (33, 31, "high"), (34, 34, "uniform"), (35, 35, "low"), (63, 5, "uniform"),
    (64, 6, "extremes"), (65, 7, "uniform"), (66, 8, "white"), (127, 9, "uniform"),
    (128, 10, "extremes"), (129, 11, "uniform"), (130, 12, "gradient"), (96, 64, "uniform"),
    (97, 65, "extremes"), (160, 120, "gradient"), (161, 121, "uniform"), (162, 120, "high"),
    (159, 121, "low"), (256, 192, "uniform"), (255, 193, "extremes"),
)  # fmt: skip
# Large cases, regenerated from the seed on the Rust side and compared by digest.
GENERATED_BAYER = (
    (2048, 1536, "uniform"), (2048, 1536, "extremes"), (1024, 768, "uniform"),
    (1024, 768, "high"), (2047, 1535, "uniform"), (2048, 1535, "extremes"),
    (2047, 1536, "uniform"), (1025, 769, "extremes"), (1440, 1080, "uniform"),
    (720, 540, "high"), (4096, 16, "uniform"), (3, 2000, "uniform"), (2000, 3, "extremes"),
)  # fmt: skip

CSC_CASES = (
    (1, 1, "uniform"), (2, 2, "uniform"), (1, 5, "uniform"), (5, 1, "extremes"),
    (3, 3, "uniform"), (4, 4, "extremes"), (7, 5, "uniform"), (8, 8, "primaries"),
    (16, 16, "uniform"), (17, 17, "extremes"), (31, 16, "uniform"), (32, 33, "high"),
    (33, 32, "uniform"), (64, 48, "primaries"), (65, 49, "uniform"), (66, 2, "extremes"),
    (127, 3, "uniform"), (128, 4, "low"), (129, 5, "extremes"), (160, 120, "gradient"),
    (255, 7, "uniform"), (48, 36, "white"), (35, 35, "primaries"), (130, 66, "uniform"),
)  # fmt: skip

MONO_CASES = (
    (256, 2, "ramp"), (16, 16, "uniform"), (17, 9, "uniform"), (64, 48, "extremes"),
    (33, 32, "gradient"), (255, 3, "uniform"), (1, 1, "uniform"), (160, 121, "uniform"),
)  # fmt: skip


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save_npy(root: str, rel: str, array: np.ndarray) -> str:
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, np.ascontiguousarray(array, dtype=np.uint8), allow_pickle=False)
    return rel


def bayer_case(root: str, subdir: str, case_id: str, raw: np.ndarray, *, stored: bool, meta: dict) -> dict:
    """Run cv2 on one mosaic for both codes and describe the result. ``stored`` writes
    the mosaic and the outputs as ``.npy``; otherwise only digests are recorded."""
    h, w = raw.shape
    entry = {"id": case_id, "width": w, "height": h, **meta, "bayer_sha256": sha256_bytes(raw.tobytes())}
    if stored and "bayer_file" not in entry:
        entry["bayer_file"] = save_npy(root, f"{subdir}/{case_id}.bayer.npy", raw)
    for key, name, code, _fmt in CODES:
        if getattr(cv2, name) != code:
            raise GenError(f"cv2.{name} is {getattr(cv2, name)}, expected {code}")
        bgr = cv2.cvtColor(raw, code)
        if bgr.shape != (h, w, 3) or bgr.dtype != np.uint8:
            raise GenError(f"{case_id}: unexpected cv2 output {bgr.shape} {bgr.dtype}")
        if not np.array_equal(bgr, ref_demosaic(raw, code)):
            raise GenError(f"{case_id}: cv2 code {code} differs from the documented algorithm")
        i420 = ref_i420(bgr)
        golden = {"bgr_sha256": sha256_bytes(bgr.tobytes()), "i420_sha256": sha256_bytes(i420.tobytes())}
        if stored:
            golden["bgr_file"] = save_npy(root, f"{subdir}/{case_id}.{key}.npy", bgr)
            golden["i420_file"] = save_npy(root, f"{subdir}/{case_id}.{key}.i420.npy", i420)
        entry[key] = golden
    return entry


def gen_bayer(root: str) -> dict:
    cases = []
    index = 0
    for w, h, kind in STORED_BAYER:
        seed = (SEED_BAYER + index) & MASK64
        raw = content(kind, seed, (h, w))
        meta = {"input": "stored", "content": kind, "seed": f"{seed:016x}"}
        cases.append(bayer_case(root, "random", f"c{index:02d}_{w}x{h}_{kind}", raw, stored=True, meta=meta))
        index += 1
    for w, h, kind in GENERATED_BAYER:
        if kind not in GENERATED_KINDS:
            raise GenError(f"content {kind!r} cannot be regenerated by the Rust tests")
        seed = (SEED_BAYER + index) & MASK64
        raw = content(kind, seed, (h, w))
        meta = {"input": "generated", "content": kind, "seed": f"{seed:016x}"}
        cases.append(bayer_case(root, "random", f"c{index:02d}_{w}x{h}_{kind}", raw, stored=False, meta=meta))
        index += 1
    if len(cases) != 50:
        raise GenError(f"{len(cases)} demosaic cases, the acceptance row asks for 50")
    return {
        "set": "demosaic: cv2.cvtColor codes 46 (COLOR_BAYER_RG2RGB) and 48 (COLOR_BAYER_BG2RGB)",
        "i420": "reference CSC (csc_cases.json constants) of each cv2 output: Y, U, V concatenated",
        "cases": cases,
    }


def gen_csc(root: str, cube: dict) -> dict:
    cases = []
    for index, (w, h, kind) in enumerate(CSC_CASES):
        seed = (SEED_CSC + index) & MASK64
        bgr = content(kind, seed, (h, w, 3))
        i420 = ref_i420(bgr)
        case_id = f"k{index:02d}_{w}x{h}_{kind}"
        cases.append(
            {
                "id": case_id,
                "width": w,
                "height": h,
                "content": kind,
                "bgr_file": save_npy(root, f"csc/{case_id}.bgr.npy", bgr),
                "i420_file": save_npy(root, f"csc/{case_id}.i420.npy", i420),
                "i420_sha256": sha256_bytes(i420.tobytes()),
            }
        )
    return {
        "set": "BGR -> YUV 4:2:0, BT.601 limited range, chroma from rounded 2x2 block means",
        "constants": {
            "shift": SHIFT,
            "y_from_bgr": list(Y_FROM_BGR),
            "u_from_bgr": list(U_FROM_BGR),
            "v_from_bgr": list(V_FROM_BGR),
            "y_offset": Y_OFFSET,
            "uv_offset": UV_OFFSET,
        },
        "cube": cube,
        "cases": cases,
    }


def gen_mono(root: str, workdir: str) -> tuple:
    lut, color_range, derivation = measure_mono_lut(workdir)
    lut_file = save_npy(root, "mono_lut.npy", lut)
    cases = []
    for index, (w, h, kind) in enumerate(MONO_CASES):
        seed = (SEED_MONO + index) & MASK64
        if kind == "ramp":
            mono = np.repeat(np.arange(256, dtype=np.uint8)[None, :], h, axis=0)
        else:
            mono = content(kind, seed, (h, w))
        i420 = swscale_gray_to_yuv420p(mono)
        cw, ch = (w + 1) // 2, (h + 1) // 2
        expect = np.concatenate([lut[mono].ravel(), np.full(2 * cw * ch, 128, dtype=np.uint8)])
        if not np.array_equal(i420, expect):
            raise GenError(f"mono case {index}: swscale output is not LUT[raw] with grey chroma")
        case_id = f"m{index:02d}_{w}x{h}_{kind}"
        cases.append(
            {
                "id": case_id,
                "width": w,
                "height": h,
                "content": kind,
                "mono_file": save_npy(root, f"mono/{case_id}.mono.npy", mono),
                "i420_file": save_npy(root, f"mono/{case_id}.i420.npy", i420),
                "i420_sha256": sha256_bytes(i420.tobytes()),
            }
        )
    doc = {
        "set": "Mono8 -> YUV 4:2:0: Y = LUT[raw], U = V = 128",
        "lut_file": lut_file,
        "lut_sha256": sha256_bytes(lut.tobytes()),
        "color_range": color_range,
        "i420": "swscale GRAY8 -> YUV420P output on the stored input (equal to LUT[raw], checked)",
        "cases": cases,
    }
    return doc, derivation


# ======================================================================================
# Environment and MANIFEST
# ======================================================================================


def oracle_block() -> dict:
    """Check that O's pixel path is what this generator reproduces."""
    try:
        source = subprocess.run(
            ["git", "-C", REPO_ROOT, "show", f"{ORACLE_BASE_COMMIT}:{FRA_REL}"],
            capture_output=True, check=True,
        ).stdout  # fmt: skip
    except (OSError, subprocess.CalledProcessError) as exc:
        raise GenError(f"cannot read {FRA_REL} at {ORACLE_BASE_COMMIT}: {exc}") from exc
    text = source.decode()
    missing = [line for line in ORACLE_PIXEL_PATH_LINES if line not in text]
    if missing:
        raise GenError(f"the oracle's pixel path changed; lines not found: {missing}")
    return {
        "definition": "O = base_commit + the K1/K31 fixes (plan 2.1); the fixes do not touch the pixel path",
        "base_commit": ORACLE_BASE_COMMIT,
        "source": FRA_REL,
        "sha256_at_base": sha256_bytes(source),
        "pixel_path_lines": list(ORACLE_PIXEL_PATH_LINES),
        "conversions": {fmt: {"cv2_name": name, "code": code} for _key, name, code, fmt in CODES},
    }


def versions_block() -> dict:
    info = cv2.getBuildInformation()
    backend = {}
    for lib in ("avcodec", "avformat", "avutil", "swscale"):
        match = re.search(rf"^\s*{lib}:\s+YES \(([^)]+)\)", info, flags=re.MULTILINE)
        backend[lib] = match.group(1) if match else None
    ffmpeg_cli = _run(["ffmpeg", "-version"]).decode().splitlines()[0]
    libsws = re.search(r"^libswscale\s+([\d. ]+)/", _run(["ffmpeg", "-version"]).decode(), flags=re.MULTILINE)
    return {
        "cv2": cv2.__version__,
        "numpy": np.__version__,
        "python": ".".join(str(v) for v in sys.version_info[:3]),
        "cv2_ffmpeg_backend": backend,
        "ffmpeg_cli": ffmpeg_cli,
        "ffmpeg_cli_libswscale": libsws.group(1).replace(" ", "") if libsws else None,
    }


def list_files(root: str) -> dict:
    files = {}
    for base, _dirs, names in os.walk(root):
        for name in names:
            rel = os.path.relpath(os.path.join(base, name), root)
            if rel in ("MANIFEST.json", "README.md"):
                continue
            with open(os.path.join(base, name), "rb") as fh:
                files[rel] = sha256_bytes(fh.read())
    return dict(sorted(files.items()))


def write_json(path: str, doc: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=True)
        fh.write("\n")


def generator_sha256() -> str:
    with open(os.path.join(REPO_ROOT, GENERATOR_REL), "rb") as fh:
        return sha256_bytes(fh.read())


def provisional_block(production: bool) -> dict:
    if production:
        return {"provisional": False, "cv2_source": "production acquisition image (D11), asserted by --production"}
    return {
        "provisional": True,
        "provisional_reason": (
            "D11 (production pip freeze) is not provided: generated with the development cv2, not the "
            "production acquisition image's. Regenerate with --production in a venv pinned to D11; any "
            "changed file goes through the plan 11 rework protocol."
        ),
        "version_sensitive": [
            "cases.json / random/: cv2.cvtColor demosaic (cv2 version)",
            "mono_lut.npy, mono/: cv2 FFmpeg backend + libswscale GRAY8 -> YUV420P",
        ],
        "version_independent": [
            "csc_cases.json / csc/: the reference CSC is integer arithmetic defined by this generator; "
            "cv2 only anchors it"
        ],
    }


def generate(out_dir: str, production: bool) -> None:
    cv2.setNumThreads(1)
    os.makedirs(out_dir, exist_ok=True)
    for stale in ("random", "csc", "mono", "cases.json", "csc_cases.json", "mono_cases.json", "mono_lut.npy"):
        path = os.path.join(out_dir, stale)
        if os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.exists(path):
            os.remove(path)
    oracle = oracle_block()
    cube = anchor_csc_to_cv2()
    write_json(os.path.join(out_dir, "cases.json"), gen_bayer(out_dir))
    write_json(os.path.join(out_dir, "csc_cases.json"), gen_csc(out_dir, cube))
    with tempfile.TemporaryDirectory(prefix="gen_debayer_") as workdir:
        mono_doc, derivation = gen_mono(out_dir, workdir)
    write_json(os.path.join(out_dir, "mono_cases.json"), mono_doc)
    manifest = {
        "fixture_set": "B4 pixel path: demosaic, CSC, Mono LUT",
        "work_package": "WP30",
        "equivalence_level": "E0",
        **provisional_block(production),
        "generator": GENERATOR_REL,
        "generator_sha256": generator_sha256(),
        "regeneration": "python3 rust_acquisition/oracle/gen_debayer.py --check  (byte-identical no-op expected)",
        "oracle": oracle,
        "versions": versions_block(),
        "counts": {
            "demosaic_cases": len(STORED_BAYER) + len(GENERATED_BAYER),
            "demosaic_stored": len(STORED_BAYER),
            "demosaic_generated": len(GENERATED_BAYER),
            "csc_cases": len(CSC_CASES),
            "mono_cases": len(MONO_CASES),
            "real_frames": 0,
        },
        "real_frames": (
            f"{N_REAL_FRAMES} frames derived from recorded video are PHI and are not part of this set: "
            "run with --real-source/--real-out (outside the repository) and point the ignored Rust "
            "tests at the result with MCT_DEBAYER_REAL_DIR"
        ),
        "seeds": {"bayer": f"{SEED_BAYER:016x}", "csc": f"{SEED_CSC:016x}", "mono": f"{SEED_MONO:016x}"},
        "verification": {
            "demosaic": "every case: cv2.cvtColor == ref_demosaic (the algorithm documented in debayer.rs)",
            "csc": (
                "all 2^24 colours: reference Y, U, V == cv2.cvtColor(COLOR_BGR2YUV_I420); "
                "block mean == cv2.resize(INTER_AREA); |reference - real-valued BT.601| <= "
                f"{cube['max_abs_error_vs_real_valued_bt601']}"
            ),
            "mono_lut": derivation,
        },
        "files": list_files(out_dir),
    }
    write_json(os.path.join(out_dir, "MANIFEST.json"), manifest)


# ======================================================================================
# Real frames (PHI; never inside the repository)
# ======================================================================================


def mosaic_from_bgr(bgr: np.ndarray) -> np.ndarray:
    """Re-mosaic a decoded frame as BayerRG8 (R at even x, even y)."""
    h, w, _ = bgr.shape
    raw = np.empty((h, w), dtype=np.uint8)
    raw[0::2, 0::2] = bgr[0::2, 0::2, 2]
    raw[0::2, 1::2] = bgr[0::2, 1::2, 1]
    raw[1::2, 0::2] = bgr[1::2, 0::2, 1]
    raw[1::2, 1::2] = bgr[1::2, 1::2, 0]
    return raw


def generate_real(source: str, out_dir: str, production: bool) -> None:
    out_abs = os.path.abspath(out_dir)
    if os.path.commonpath([out_abs, REPO_ROOT]) == REPO_ROOT:
        raise GenError("--real-out must be outside the repository: real frames are PHI")
    cv2.setNumThreads(1)
    videos = []
    for base, dirs, names in os.walk(source):
        dirs[:] = sorted(d for d in dirs if d != "rust-acq-test")
        videos.extend(os.path.join(base, n) for n in sorted(names) if n.endswith(".mp4"))
    videos.sort()
    if len(videos) < N_REAL_FRAMES:
        raise GenError(f"{len(videos)} videos under {source}, need at least {N_REAL_FRAMES}")
    if os.path.isdir(os.path.join(out_abs, "real")):
        shutil.rmtree(os.path.join(out_abs, "real"))
    os.makedirs(out_abs, exist_ok=True)
    cases = []
    # Evenly spaced videos; a video that does not decode is replaced by its successor.
    step = len(videos) / N_REAL_FRAMES
    queue = [int(i * step) for i in range(N_REAL_FRAMES)]
    used = set()
    while len(cases) < N_REAL_FRAMES:
        if not queue:
            raise GenError(f"only {len(cases)} of {len(videos)} videos gave a usable frame")
        candidate = queue.pop(0)
        if candidate in used or candidate >= len(videos):
            continue
        used.add(candidate)
        path = videos[candidate]
        capture = cv2.VideoCapture(path)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.set(cv2.CAP_PROP_POS_FRAMES, max(count // 2, 0))
        ok, bgr = capture.read()
        capture.release()
        if not ok or bgr is None or bgr.ndim != 3 or min(bgr.shape[:2]) < 16:
            queue.insert(0, candidate + 1)
            continue
        index = len(cases)
        # Odd and even sizes: three of every four frames keep the camera geometry, the
        # others lose a column, a row or both.
        h, w = bgr.shape[:2]
        crop = {1: (h - 1, w - 1), 5: (h, w - 1), 9: (h - 1, w), 13: (h - 1, w - 1), 17: (h - 3, w - 5)}.get(
            index, (h, w)
        )
        raw = np.ascontiguousarray(mosaic_from_bgr(bgr)[: crop[0], : crop[1]])
        case_id = f"r{index:02d}_{raw.shape[1]}x{raw.shape[0]}"
        meta = {
            "input": "stored",
            "content": "real",
            "source_sha256": sha256_bytes(os.path.relpath(path, source).encode()),
            "bayer_file": save_npy(out_abs, f"real/{case_id}.bayer.npy", raw),
        }
        cases.append(bayer_case(out_abs, "real", case_id, raw, stored=False, meta=meta))
    write_json(
        os.path.join(out_abs, "cases.json"),
        {
            "set": "demosaic on real frames: the middle frame of recorded videos, re-mosaiced as BayerRG8",
            "phi": "derived from participant video: never commit, never copy outside /data",
            "cases": cases,
        },
    )
    write_json(
        os.path.join(out_abs, "MANIFEST.json"),
        {
            "fixture_set": "B4 pixel path: real frames (PHI, not committed)",
            "work_package": "WP30",
            **provisional_block(production),
            "generator": GENERATOR_REL,
            "generator_sha256": generator_sha256(),
            "versions": versions_block(),
            "counts": {"real_frames": len(cases), "videos_found": len(videos)},
            "derivation": (
                "raw sensor frames are not kept by the recorder, so each frame is the middle frame of an "
                "mp4v recording decoded with cv2.VideoCapture and re-mosaiced as BayerRG8; cv2.cvtColor "
                "codes 46 and 48 are applied to that mosaic"
            ),
            "files": list_files(out_abs),
        },
    )
    print(f"gen_debayer: wrote {len(cases)} real-frame cases to {out_abs}")


# ======================================================================================
# CLI
# ======================================================================================


def compare_dirs(a: str, b: str) -> list:
    """Relative paths that differ between two fixture directories (README.md aside)."""
    differences = []

    def walk(cmp: filecmp.dircmp, prefix: str) -> None:
        for name in cmp.left_only:
            if os.path.join(prefix, name) != "README.md":
                differences.append(f"only in {a}: {os.path.join(prefix, name)}")
        for name in cmp.right_only:
            if os.path.join(prefix, name) != "README.md":
                differences.append(f"only in {b}: {os.path.join(prefix, name)}")
        _same, diff, errors = filecmp.cmpfiles(cmp.left, cmp.right, cmp.common_files, shallow=False)
        differences.extend(f"differs: {os.path.join(prefix, name)}" for name in diff + errors)
        for name, sub in cmp.subdirs.items():
            walk(sub, os.path.join(prefix, name))

    walk(filecmp.dircmp(a, b), "")
    return sorted(differences)


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default=DEFAULT_OUT, help="fixture directory (default: fixtures/debayer)")
    parser.add_argument("--check", action="store_true", help="regenerate to a temp dir and compare with --out")
    parser.add_argument(
        "--production",
        action="store_true",
        help="assert that the installed cv2 is the production acquisition image's (D11): MANIFEST not provisional",
    )
    parser.add_argument("--real-source", help="directory tree of recorded .mp4 files (PHI)")
    parser.add_argument("--real-out", help="where to write the real-frame set; must be outside the repository")
    args = parser.parse_args(argv)

    try:
        if bool(args.real_source) != bool(args.real_out):
            parser.error("--real-source and --real-out go together")
        if args.real_source:
            generate_real(args.real_source, args.real_out, args.production)
            return 0
        if args.check:
            with tempfile.TemporaryDirectory(prefix="gen_debayer_check_") as tmp:
                generate(tmp, args.production)
                differences = compare_dirs(args.out, tmp)
            if differences:
                print("gen_debayer --check: fixtures are stale:", file=sys.stderr)
                for line in differences[:40]:
                    print(f"  {line}", file=sys.stderr)
                return 1
            print("gen_debayer --check: byte-identical")
            return 0
        generate(args.out, args.production)
        print(f"gen_debayer: wrote {args.out}")
        return 0
    except GenError as exc:
        print(f"gen_debayer: ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
