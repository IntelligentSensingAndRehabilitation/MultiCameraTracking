#!/usr/bin/env python3
"""Preview goldens: ``receive_frames`` geometry, resize, label and pixels (plan §7.10, WP42).

The Python server renders the ``/video_ws`` preview in ``receive_frames``
(``multi_camera/backend/fastapi.py:1864-1954`` in the oracle tree O). This generator
**executes that code**: it reads ``fastapi.py`` from the oracle base commit with
``git show``, extracts the four functions ``downsample_image``, ``convert_rgb_to_jpeg``,
``draw_serial_label`` and ``receive_frames`` unmodified (by AST position), and runs
them in a namespace that holds only ``cv2``, ``np``, ``math`` and a stand-in for
``get_global_state()`` (a ``preview_queue`` and a ``selected_camera``). Nothing else
of the server is imported, so there is no PySpin, no DataJoint and no hardware. The
two fixes that turn the base commit into O (K1, K31) do not touch these functions.

It writes ``rust_acquisition/fixtures/preview/``, consumed by the tests of the Rust
``preview`` crate with no Python at ``cargo test`` time:

``geometry.json``
    Layout and output size of ``receive_frames`` for n = 1..17 frames of several
    sizes and every kind of ``selected_camera`` (none, valid, == n, negative, large),
    read back from the JPEG the oracle produced. Also the empty row (K34): the
    oracle raises ``ZeroDivisionError`` and produces nothing. Equivalence: exact.
``resize_cases.json`` + ``resize/``
    ``cv2.resize(img, (w, h))`` inputs and outputs (the default ``INTER_LINEAR``,
    including the exact-half case that OpenCV turns into ``INTER_AREA``). Exact.
``label_cases.json`` + ``label/``
    ``draw_serial_label`` on a synthetic background for the label sizes the preview
    produces. The region around the label is stored (SHA-256 always, bytes when
    small). Exact.
``pixel_cases.json`` + ``pixel/``
    Whole renders of synthetic scenes (integer formulas, regenerated in Rust; see
    ``scene``): the oracle's JPEG and the SHA-256 of the image it encoded. For grid
    cases also the **D24 reference**: the same pipeline with each cell taken from the
    superpixel half-resolution view of the raw frame instead of the full demosaic
    (owner decision D24, the path the Rust preview uses), written here with NumPy and
    the oracle's own resize/label/JPEG functions.

Tolerances (plan §7.10, §11 WP42) are recorded in ``MANIFEST.json`` and applied by the
Rust tests on decoded JPEGs: same dimensions, MAE <= 2 and SSIM >= 0.98 for the
single-camera view against the oracle and for the grid against the D24 reference;
the grid against the oracle's own (full-demosaic) grid uses the adjusted thresholds
``GRID_VS_ORACLE``. Before the JPEG step the Rust image must be byte-identical to the
oracle (single) or to the D24 reference (grid).

**OpenCV version.** The plan specifies a Hershey Simplex label. OpenCV 4.x draws
``FONT_HERSHEY_SIMPLEX`` with Hershey strokes; OpenCV 5.x draws it with a built-in
TrueType face, which looks different. The generator therefore requires cv2 4.x and
refuses anything else. If the default ``cv2`` is not 4.x, install one privately (never
into the system site-packages) and the generator picks it up::

    pip install --no-deps --target ~/.cache/mct-rust-acq/cv2-4.11 opencv-python-headless==4.11.0.86

(``MCT_PREVIEW_CV2_DIR`` overrides the directory.) Which cv2 production runs is owner
decision D11; until it is provided the MANIFEST is flagged ``"provisional": true``.

Usage (the guards of plan §9.0 are loaded first, always)::

    python3 rust_acquisition/oracle/gen_preview.py            # (re)generate in place
    python3 rust_acquisition/oracle/gen_preview.py --check    # regenerate to a temp dir, compare

``--check`` exits 0 only if regeneration is a byte-identical no-op.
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
import ast  # noqa: E402
import asyncio  # noqa: E402
import filecmp  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import types  # noqa: E402

# A private OpenCV 4.x, if one was installed for this generator (module docstring).
# The guards point HOME at an empty directory, so the real home comes from passwd.
import pwd  # noqa: E402

CV2_PRIVATE_DIR = os.environ.get(
    "MCT_PREVIEW_CV2_DIR",
    os.path.join(pwd.getpwuid(os.getuid()).pw_dir, ".cache", "mct-rust-acq", "cv2-4.11"),
)
if os.path.isdir(os.path.join(CV2_PRIVATE_DIR, "cv2")):
    sys.path.insert(0, CV2_PRIVATE_DIR)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

GENERATOR_REL = "rust_acquisition/oracle/gen_preview.py"
DEFAULT_OUT = os.path.join(REPO_ROOT, "rust_acquisition", "fixtures", "preview")

# --- the oracle tree O (plan §2.1) ----------------------------------------------------------
ORACLE_BASE_COMMIT = "4e915291d884c1b8752725721feb5a589822b4c3"
FA_REL = "multi_camera/backend/fastapi.py"
FRA_REL = "multi_camera/acquisition/flir_recording_api.py"
ORACLE_FUNCTIONS = ("downsample_image", "convert_rgb_to_jpeg", "draw_serial_label", "receive_frames")
# `FlirRecorder.pixel_format_conversion` (fra:944-948): the codes the aligner puts into
# the preview tuples. The generator refuses to run if O does not contain these lines.
ORACLE_CONVERSION_LINES = (
    '"BayerRG8": cv2.COLOR_BAYER_RG2RGB,',
    '"BayerBG8": cv2.COLOR_BAYER_BG2RGB,',
    '"Mono8": cv2.COLOR_GRAY2RGB,',
)
CONVERSIONS = {
    "BayerRG8": cv2.COLOR_BAYER_RG2RGB,
    "BayerBG8": cv2.COLOR_BAYER_BG2RGB,
    "Mono8": cv2.COLOR_GRAY2RGB,
}

# --- tolerances (applied by the Rust tests on decoded JPEGs) -------------------------------
STRICT = {"mae_max": 2.0, "ssim_min": 0.98}
# The grid compared with the oracle's own grid, which demosaics every camera at full
# resolution. The D24 superpixel path differs from it at edges and in fine texture,
# so the plan allows adjusted thresholds here. On the scenes of this set the D24
# reference measures MAE <= 0.93 and SSIM >= 0.988 against the oracle after JPEG
# ("d24_reference_vs_oracle" of each case), so no adjustment is needed and the
# strict values are kept. The generator fails if the reference itself misses them.
GRID_VS_ORACLE = {"mae_max": 2.0, "ssim_min": 0.98}

SEED_RESIZE = 0x4D43545F52535A31  # "MCT_RSZ1"
# Label crops up to this many bytes are stored next to their SHA-256.
LABEL_STORE_MAX = 200_000
SSIM_BLOCK = 8


class GenError(RuntimeError):
    """The generator cannot produce trustworthy fixtures."""


# ======================================================================================
# The oracle: receive_frames, executed from the base commit's source
# ======================================================================================


def _git_show(rel: str) -> str:
    proc = subprocess.run(
        ["git", "-C", REPO_ROOT, "show", f"{ORACLE_BASE_COMMIT}:{rel}"], capture_output=True, check=False
    )
    if proc.returncode != 0:
        raise GenError(f"cannot read {rel} at {ORACLE_BASE_COMMIT}: {proc.stderr.decode(errors='replace')[-300:]}")
    return proc.stdout.decode("utf-8")


class Oracle:
    """``receive_frames`` and its helpers, run from O's unmodified source."""

    def __init__(self) -> None:
        source = _git_show(FA_REL)
        self.file_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()
        tree = ast.parse(source)
        lines = source.splitlines(keepends=True)
        found = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in ORACLE_FUNCTIONS:
                found[node.name] = "".join(lines[node.lineno - 1 : node.end_lineno])
        missing = [name for name in ORACLE_FUNCTIONS if name not in found]
        if missing:
            raise GenError(f"{FA_REL} at the oracle base commit has no {missing}")
        self.sources = found
        self.state = types.SimpleNamespace(preview_queue=None, selected_camera=None)
        self.namespace = {
            "cv2": cv2,
            "np": np,
            "math": math,
            "asyncio": asyncio,
            "GlobalState": object,
            "get_global_state": lambda: self.state,
            "print": lambda *args, **kwargs: None,
        }
        for name in ORACLE_FUNCTIONS:
            exec(compile(found[name], f"<O:{FA_REL}:{name}>", "exec"), self.namespace)  # noqa: S102
        # Record what receive_frames encodes, without changing what it does.
        encode = self.namespace["convert_rgb_to_jpeg"]
        self.encoded: list = []

        def recording_encode(frame):
            self.encoded.append(frame.copy())
            return encode(frame)

        self.namespace["convert_rgb_to_jpeg"] = recording_encode
        self.encode = encode
        self.draw_serial_label = self.namespace["draw_serial_label"]
        self.downsample_image = self.namespace["downsample_image"]

        fra = _git_show(FRA_REL)
        for line in ORACLE_CONVERSION_LINES:
            if line not in fra:
                raise GenError(f"{FRA_REL} at the oracle base commit lacks {line!r}")

    def receive_frames(self, frames, selected):
        """Run O's ``receive_frames``. Returns ``(jpeg bytes | None, encoded image | None,
        exception name | None)``; an exception means Python's preview task died and
        nothing was queued."""

        async def run():
            self.state.preview_queue = asyncio.Queue()
            self.state.selected_camera = selected
            self.encoded.clear()
            try:
                await self.namespace["receive_frames"](frames)
            except Exception as exc:  # noqa: BLE001 - the task's exception is the observation
                return None, None, type(exc).__name__
            if self.state.preview_queue.empty():
                return None, None, None
            jpeg = self.state.preview_queue.get_nowait()
            if len(self.encoded) != 1:
                raise GenError("receive_frames encoded more than one image")
            return jpeg, self.encoded[0], None

        return asyncio.run(run())

    def block(self) -> dict:
        return {
            "definition": "O = base_commit + the K1/K31 fixes (plan 2.1); the fixes do not touch the preview functions",
            "base_commit": ORACLE_BASE_COMMIT,
            "source": FA_REL,
            "sha256_at_base": self.file_sha256,
            "executed_functions": {
                name: hashlib.sha256(self.sources[name].encode("utf-8")).hexdigest() for name in ORACLE_FUNCTIONS
            },
            "how": "functions extracted by AST position and exec'd unmodified with cv2, np, math and a stand-in get_global_state()",
            "conversions": {name: int(code) for name, code in CONVERSIONS.items()},
        }


# ======================================================================================
# Deterministic content (ported to Rust in crates/preview/tests/common)
# ======================================================================================

MASK64 = (1 << 64) - 1


def splitmix_bytes(seed: int, n: int) -> bytes:
    """``n`` bytes: SplitMix64 outputs for states ``seed + k*GAMMA`` (k = 1, 2, ...),
    8 bytes little-endian each (the stream of gen_debayer.py)."""
    count = (n + 7) // 8
    with np.errstate(over="ignore"):
        z = np.uint64(seed & MASK64) + np.arange(1, count + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return z.astype("<u8").tobytes()[:n]


def red_patch_rect(w: int, h: int) -> tuple:
    """``(x0, y0, x1, y1)`` of the scene's saturated red rectangle (exclusive ends)."""
    x0, y0 = w // 8, (h * 5) // 8
    return x0, y0, x0 + w // 6, y0 + h // 6


def scene(k: int, w: int, h: int, pixel_format: str) -> np.ndarray:
    """The raw frame of synthetic camera ``k``: a smooth colour scene with a disc, a
    striped band, a saturated red rectangle and +-3 sensor noise, mosaiced for
    ``pixel_format``. Integer arithmetic only, so the Rust tests regenerate it exactly.

    True colours per pixel (x, y)::

        r = 40 + x*150 // w + 8*(k % 5)      g = 50 + y*140 // h      b = 60 + (x + y)*120 // (w + h)
        band   (y < h // 6 and x >= w // 2):   g += |x % 32 - 16| * 4 - 32
        disc   ((x - cx)^2 + (y - cy)^2 <= rad^2, cx = w*(3 + k % 4) // 8, cy = h // 2, rad = h // 5):
                                               (r, g, b) = (40, 180, 200)
        patch  (red_patch_rect):               (r, g, b) = (230, 25, 20)

    Mosaic: BayerRG8 has R at (even y, even x) and B at (odd, odd); BayerBG8 the
    reverse; other sites are G. Mono8 is ``(r + 2*g + b) >> 2``. Then noise
    ``((hash >> 8) % 7) - 3`` with ``hash = (x*73856093 ^ y*19349663 ^ (k + 1)*83492791) & 0xFFFFFFFF``
    is added and the value clipped to 0..255.
    """
    yy, xx = np.mgrid[0:h, 0:w].astype(np.int64)
    r = 40 + (xx * 150) // w + 8 * (k % 5)
    g = 50 + (yy * 140) // h
    b = 60 + ((xx + yy) * 120) // (w + h)
    band = (yy < h // 6) & (xx >= w // 2)
    g = np.where(band, g + np.abs(xx % 32 - 16) * 4 - 32, g)
    cx, cy, rad = (w * (3 + k % 4)) // 8, h // 2, h // 5
    disc = (xx - cx) ** 2 + (yy - cy) ** 2 <= rad * rad
    r, g, b = np.where(disc, 40, r), np.where(disc, 180, g), np.where(disc, 200, b)
    x0, y0, x1, y1 = red_patch_rect(w, h)
    patch = (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
    r, g, b = np.where(patch, 230, r), np.where(patch, 25, g), np.where(patch, 20, b)

    even_y, even_x = (yy % 2) == 0, (xx % 2) == 0
    if pixel_format == "BayerRG8":
        value = np.where(even_y & even_x, r, np.where(~even_y & ~even_x, b, g))
    elif pixel_format == "BayerBG8":
        value = np.where(even_y & even_x, b, np.where(~even_y & ~even_x, r, g))
    elif pixel_format == "Mono8":
        value = (r + 2 * g + b) >> 2
    else:
        raise GenError(f"unknown pixel format {pixel_format!r}")
    hashed = ((xx * 73856093) ^ (yy * 19349663) ^ ((k + 1) * 83492791)) & 0xFFFFFFFF
    noise = ((hashed >> 8) % 7) - 3
    return np.clip(value + noise, 0, 255).astype(np.uint8)


def label_background(w: int, h: int) -> np.ndarray:
    """Background of the label cases: ``[(5x + 3y) & 255, (x ^ y) & 255, 96]``."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.int64)
    img = np.empty((h, w, 3), dtype=np.uint8)
    img[..., 0] = (5 * xx + 3 * yy) & 255
    img[..., 1] = (xx ^ yy) & 255
    img[..., 2] = 96
    return img


# ======================================================================================
# The D24 reference (superpixel grid)
# ======================================================================================


def _top_left_channel(pixel_format: str) -> int:
    """Which channel of ``cv2.cvtColor(raw, conversion)`` carries the top-left sample
    of each 2x2 Bayer cell: measured from cv2 on a mosaic that is flat per site."""
    raw = np.empty((8, 8), dtype=np.uint8)
    raw[0::2, 0::2], raw[0::2, 1::2], raw[1::2, 0::2], raw[1::2, 1::2] = 200, 90, 110, 30
    centre = cv2.cvtColor(raw, CONVERSIONS[pixel_format])[4, 4]
    if int(centre[1]) != 100 or sorted((int(centre[0]), int(centre[2]))) != [30, 200]:
        raise GenError(f"unexpected cv2 demosaic of a flat mosaic: {centre.tolist()}")
    return 0 if int(centre[0]) == 200 else 2


def superpixel(raw: np.ndarray, pixel_format: str) -> np.ndarray:
    """The half-resolution view the Rust grid resizes from (``resize.rs``): per 2x2
    cell the two non-green samples and the rounded mean of the two greens; for Mono8
    the rounded 2x2 mean in all channels. An odd last row/column is ignored."""
    h2, w2 = raw.shape[0] // 2, raw.shape[1] // 2
    v = raw[: 2 * h2, : 2 * w2].astype(np.uint16)
    tl, tr, bl, br = v[0::2, 0::2], v[0::2, 1::2], v[1::2, 0::2], v[1::2, 1::2]
    out = np.empty((h2, w2, 3), dtype=np.uint8)
    if pixel_format == "Mono8":
        out[...] = ((tl + tr + bl + br + 2) >> 2)[..., None]
        return out
    c = _top_left_channel(pixel_format)
    out[..., c] = tl
    out[..., 1] = (tr + bl + 1) >> 1
    out[..., 2 - c] = br
    return out


def d24_grid(oracle: Oracle, frames: list) -> tuple:
    """``receive_frames``' grid path with ``cv2.cvtColor`` replaced by ``superpixel``.
    Everything else (geometry, resize, label, final resize, JPEG) is O's code or a
    transcription of ``fastapi.py:1908-1952``. Returns ``(jpeg, encoded image)``."""
    num_frames = len(frames)
    grid_width = math.ceil(math.sqrt(num_frames))
    grid_height = math.ceil(num_frames / grid_width)
    frame_height, frame_width = frames[0][0].shape[:2]
    grid_frame_width = frame_width // grid_width
    grid_frame_height = frame_height // grid_height
    grid_image = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
    for i, (raw, pixel_format, serial) in enumerate(frames):
        row, col = i // grid_width, i % grid_width
        cell = cv2.resize(superpixel(raw, pixel_format), (grid_frame_width, grid_frame_height))
        oracle.draw_serial_label(cell, serial)
        y, x = row * grid_frame_height, col * grid_frame_width
        grid_image[y : y + grid_frame_height, x : x + grid_frame_width] = cell
    ratio = (frame_width / frame_height) * (grid_width / grid_height)
    out = oracle.downsample_image(grid_image, int(ratio * 1080), 1080)
    return oracle.encode(out), out


# ======================================================================================
# Metrics (the definitions the Rust tests use; values here are informative)
# ======================================================================================


def luma(bgr: np.ndarray) -> np.ndarray:
    f = bgr.astype(np.float64)
    return (114.0 * f[..., 0] + 587.0 * f[..., 1] + 299.0 * f[..., 2]) / 1000.0


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.int64) - b.astype(np.int64)).mean())


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean SSIM of the luma over non-overlapping 8x8 blocks (population statistics,
    C1 = (0.01*255)^2, C2 = (0.03*255)^2); a partial last block is ignored."""
    ya, yb = luma(a), luma(b)
    h, w = (ya.shape[0] // SSIM_BLOCK) * SSIM_BLOCK, (ya.shape[1] // SSIM_BLOCK) * SSIM_BLOCK

    def blocks(y):
        return y[:h, :w].reshape(h // SSIM_BLOCK, SSIM_BLOCK, w // SSIM_BLOCK, SSIM_BLOCK).swapaxes(1, 2)

    xa, xb = blocks(ya), blocks(yb)
    mu_a, mu_b = xa.mean(axis=(2, 3)), xb.mean(axis=(2, 3))
    var_a, var_b = xa.var(axis=(2, 3)), xb.var(axis=(2, 3))
    cov = (xa * xb).mean(axis=(2, 3)) - mu_a * mu_b
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
    return float(s.mean())


def decode(jpeg: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise GenError("cv2 cannot decode a JPEG it wrote")
    return img


# ======================================================================================
# Fixture writers
# ======================================================================================


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save(root: str, rel: str, data: bytes) -> str:
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(data)
    return rel


def write_json(path: str, doc: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, sort_keys=False)
        fh.write("\n")


def flat_frames(n: int, w: int, h: int) -> list:
    raw = np.full((h, w), 128, dtype=np.uint8)
    return [(raw, CONVERSIONS["BayerRG8"], f"{i}") for i in range(n)]


def gen_geometry(root: str, oracle: Oracle) -> dict:
    cases = []

    def add(n, w, h, selected):
        jpeg, image, exc = oracle.receive_frames(flat_frames(n, w, h), selected)
        case = {"n": n, "width": w, "height": h, "selected": selected}
        if jpeg is None:
            case.update({"mode": "none", "python_exception": exc})
        else:
            out_h, out_w = decode(jpeg).shape[:2]
            if image.shape[:2] != (out_h, out_w):
                raise GenError("JPEG size differs from the encoded image")
            single = selected is not None and 0 <= selected < n
            case.update({"mode": "single" if single else "grid", "out_width": out_w, "out_height": out_h})
        cases.append(case)

    # The production geometry, every camera count, every kind of selection.
    for n in range(1, 13):
        for selected in (None, 0, n - 1, n, -1, 99):
            add(n, 2048, 1536, selected)
    # Other sensor geometries (even, odd, small), grid and single.
    for w, h in ((1920, 1200), (1440, 1080), (2448, 2048), (720, 540), (1000, 750), (641, 479), (64, 48), (48, 64)):
        for n in range(1, 18):
            add(n, w, h, None)
        add(3, w, h, 1)
        add(3, w, h, 3)
    # K34: an all-placeholder row reaches receive_frames as [].
    for selected in (None, 0, 3, -1):
        add(0, 2048, 1536, selected)
    doc = {
        "what": "layout and output size of O's receive_frames, read back from the JPEG it queued",
        "mode": "single = selected-camera branch; grid = grid branch; none = nothing queued (python_exception names what the task died of)",
        "cases": cases,
    }
    write_json(os.path.join(root, "geometry.json"), doc)
    return {"geometry_cases": len(cases)}


def gen_resize(root: str) -> dict:
    # (src_w, src_h, dst_w, dst_h): the shapes of the preview path in miniature.
    shapes = (
        (64, 48, 32, 24),  # exact half -> INTER_AREA
        (64, 48, 16, 16),  # 4x and 3x down (grid cell from the half view)
        (64, 48, 60, 34),  # mild non-uniform down (canvas -> output)
        (32, 24, 64, 48),  # exact 2x up (n = 1 grid cell)
        (33, 17, 80, 5),  # odd sizes, up in x, down in y
        (100, 75, 54, 40),  # the single view ratio 2048 -> 1080
        (50, 40, 50, 40),  # identity
        (7, 5, 1, 1),
        (3, 2, 9, 7),
        (1, 1, 4, 3),
        (2, 9, 5, 4),
        (120, 90, 43, 90),  # one axis unchanged
        (96, 72, 48, 37),  # half in x only: stays INTER_LINEAR
        (257, 131, 131, 257),
    )
    cases = []
    for i, (sw, sh, dw, dh) in enumerate(shapes):
        src = np.frombuffer(splitmix_bytes(SEED_RESIZE + i, sw * sh * 3), dtype=np.uint8).reshape(sh, sw, 3)
        if i % 4 == 3:  # saturated content: every rounding carry
            src = np.where(src & 0x80, 255, 0).astype(np.uint8)
        dst = cv2.resize(src, (dw, dh))
        name = f"r{i:02d}_{sw}x{sh}_to_{dw}x{dh}"
        cases.append(
            {
                "id": name,
                "src_width": sw,
                "src_height": sh,
                "dst_width": dw,
                "dst_height": dh,
                "src": save(root, f"resize/{name}.src.bin", src.tobytes()),
                "dst": save(root, f"resize/{name}.dst.bin", dst.tobytes()),
                "dst_sha256": sha256_bytes(dst.tobytes()),
            }
        )
    # Large shapes of the real path, regenerated from the seed and compared by digest.
    big = ((1024, 768, 512, 512), (2048, 1536, 1920, 1080), (2048, 1536, 1080, 810), (1024, 768, 2048, 1536))
    for j, (sw, sh, dw, dh) in enumerate(big):
        seed = SEED_RESIZE + 0x100 + j
        src = np.frombuffer(splitmix_bytes(seed, sw * sh * 3), dtype=np.uint8).reshape(sh, sw, 3)
        dst = cv2.resize(src, (dw, dh))
        cases.append(
            {
                "id": f"big{j}_{sw}x{sh}_to_{dw}x{dh}",
                "src_width": sw,
                "src_height": sh,
                "dst_width": dw,
                "dst_height": dh,
                "src_seed": f"{seed:016x}",
                "src_sha256": sha256_bytes(src.tobytes()),
                "dst_sha256": sha256_bytes(dst.tobytes()),
            }
        )
    doc = {
        "what": "cv2.resize(src, (dst_width, dst_height)) with the default INTER_LINEAR; packed 3-channel uint8, row-major",
        "generated_content": "src_seed cases: SplitMix64 bytes (gen_debayer.py stream), not stored",
        "cases": cases,
    }
    write_json(os.path.join(root, "resize_cases.json"), doc)
    return {"resize_cases": len(cases)}


def gen_label(root: str, oracle: Oracle) -> dict:
    # (image width, image height, serial): the widths cover every stroke thickness
    # the preview draws (cells from 12-camera grids up to the n = 1 grid cell).
    specs = (
        (120, 60, "1"),
        (180, 135, "23336091"),
        (341, 256, "23336091"),
        (512, 512, "24253445"),
        (512, 512, "0123456789"),
        (599, 200, "ABCxyz-_/.:"),
        (600, 200, "22486193"),
        (682, 512, "23336250"),
        (899, 300, "gjpqy|(){}[]"),
        (900, 300, "25073870"),
        (1024, 768, "24122301"),
        (1080, 810, "23336091"),
        (1080, 810, "!\"#$%&'*+,<=>?@\\^`~"),
        (1224, 1024, "Cam 07"),
        (2048, 1536, "24253445"),
        (300, 30, "clipped at the bottom and right 0123456789"),
        (40, 200, "narrow"),
        (512, 512, "café"),  # non-ASCII: putText draws one "?" per UTF-8 byte
    )
    cases = []
    for i, (w, h, serial) in enumerate(specs):
        background = label_background(w, h)
        img = background.copy()
        oracle.draw_serial_label(img, serial)
        changed = np.any(img != background, axis=2)
        if not changed.any():
            raise GenError(f"label case {i} drew nothing")
        ys, xs = np.nonzero(changed)
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        # Store a crop with a 4-pixel margin; outside it the image is the background.
        cx0, cy0, cx1, cy1 = max(x0 - 4, 0), max(y0 - 4, 0), min(x1 + 4, w), min(y1 + 4, h)
        crop = np.ascontiguousarray(img[cy0:cy1, cx0:cx1]).tobytes()
        case = {
            "id": f"l{i:02d}_w{w}",
            "width": w,
            "height": h,
            "serial": serial,
            "touched": [x0, y0, x1, y1],
            "crop": [cx0, cy0, cx1, cy1],
            "crop_sha256": sha256_bytes(crop),
            "image_sha256": sha256_bytes(img.tobytes()),
        }
        if len(crop) <= LABEL_STORE_MAX:
            case["crop_file"] = save(root, f"label/{case['id']}.bin", crop)
        cases.append(case)
    doc = {
        "what": "O's draw_serial_label(img, serial) on label_background(width, height); packed 3-channel uint8",
        "background": "img[y][x] = [(5x + 3y) & 255, (x ^ y) & 255, 96]",
        "touched": "bounding box [x0, y0, x1, y1) of the pixels the label changed",
        "crop": "box [x0, y0, x1, y1) stored in crop_file / hashed in crop_sha256; image_sha256 covers the whole image",
        "non_ascii": "Python passes str; cv2's binding encodes it as UTF-8 and putText draws '?' for every byte >= 0x80",
        "cases": cases,
    }
    write_json(os.path.join(root, "label_cases.json"), doc)
    return {"label_cases": len(cases), "label_cases_stored": sum("crop_file" in c for c in cases)}


PIXEL_SPECS = (
    # id, frame size, [(pixel format, serial)], selected
    ("single_rg_2048", (2048, 1536), [("BayerRG8", "23336091")], 0),
    ("single_bg_of4_1440", (1440, 1080), [("BayerRG8", "A"), ("BayerRG8", "B"), ("BayerBG8", "24253445"), ("Mono8", "D")], 2),
    ("single_mono_of2_720", (720, 540), [("BayerBG8", "A"), ("Mono8", "22486193")], 1),
    ("single_rg_odd_1001", (1001, 751), [("BayerRG8", "odd-1001")], 0),
    ("grid12_rg_2048", (2048, 1536), [("BayerRG8", f"2333{6000 + 37 * i}") for i in range(12)], None),
    (
        "grid5_mixed_1440",
        (1440, 1080),
        [("BayerRG8", "23336091"), ("BayerBG8", "24253445"), ("Mono8", "22486193"), ("BayerBG8", "25073870"), ("BayerRG8", "24122301")],
        None,
    ),
    ("grid1_rg_2048", (2048, 1536), [("BayerRG8", "23336250")], None),
    ("grid4_rg_720_selected_99", (720, 540), [("BayerRG8", f"cam{i}") for i in range(4)], 99),
    ("grid16_bg_720", (720, 540), [("BayerBG8", f"{i:02d}") for i in range(16)], None),
    ("grid3_rg_odd_1001_selected_minus1", (1001, 751), [("BayerRG8", f"odd{i}") for i in range(3)], -1),
    ("grid2_mono_720", (720, 540), [("Mono8", "left"), ("Mono8", "right")], None),
)


def gen_pixel(root: str, oracle: Oracle) -> dict:
    cases = []
    for case_id, (w, h), cams, selected in PIXEL_SPECS:
        raws = [scene(k, w, h, fmt) for k, (fmt, _) in enumerate(cams)]
        frames = [(raw, CONVERSIONS[fmt], serial) for raw, (fmt, serial) in zip(raws, cams)]
        jpeg, image, exc = oracle.receive_frames(frames, selected)
        if jpeg is None:
            raise GenError(f"pixel case {case_id}: the oracle produced nothing ({exc})")
        single = selected is not None and 0 <= selected < len(cams)
        out_h, out_w = image.shape[:2]
        case = {
            "id": case_id,
            "width": w,
            "height": h,
            "cameras": [{"pixel_format": fmt, "serial": serial} for fmt, serial in cams],
            "raw_sha256": [sha256_bytes(raw.tobytes()) for raw in raws],
            "selected": selected,
            "mode": "single" if single else "grid",
            "out_width": out_w,
            "out_height": out_h,
            "red_patch": list(red_patch_rect(w, h)),
            "oracle_jpeg": save(root, f"pixel/{case_id}.oracle.jpg", jpeg),
            "oracle_image_sha256": sha256_bytes(image.tobytes()),
        }
        decoded = decode(jpeg)
        if single:
            case["oracle_jpeg_loss"] = {"mae": round(mae(decoded, image), 4), "ssim": round(ssim(decoded, image), 5)}
        else:
            ref_jpeg, ref_image = d24_grid(oracle, [(raw, fmt, serial) for raw, (fmt, serial) in zip(raws, cams)])
            if ref_image.shape != image.shape:
                raise GenError(f"pixel case {case_id}: D24 reference geometry differs from the oracle")
            case["d24_reference_jpeg"] = save(root, f"pixel/{case_id}.d24.jpg", ref_jpeg)
            case["d24_reference_image_sha256"] = sha256_bytes(ref_image.tobytes())
            ref_decoded = decode(ref_jpeg)
            case["d24_reference_vs_oracle"] = {
                "before_jpeg": {"mae": round(mae(ref_image, image), 4), "ssim": round(ssim(ref_image, image), 5)},
                "decoded_jpeg": {"mae": round(mae(ref_decoded, decoded), 4), "ssim": round(ssim(ref_decoded, decoded), 5)},
            }
            loose = case["d24_reference_vs_oracle"]["decoded_jpeg"]
            if loose["mae"] > GRID_VS_ORACLE["mae_max"] or loose["ssim"] < GRID_VS_ORACLE["ssim_min"]:
                raise GenError(f"pixel case {case_id}: the D24 reference itself misses GRID_VS_ORACLE: {loose}")
        cases.append(case)
    doc = {
        "what": "whole renders of synthetic scenes: scene(k, width, height, pixel_format) per camera k (gen_preview.py)",
        "oracle_jpeg": "the bytes O's receive_frames queued; oracle_image_sha256 is the array it encoded",
        "d24_reference": "grid cases: the same pipeline from the superpixel half-resolution view (D24); *_image_sha256 is the array before JPEG",
        "informative": "oracle_jpeg_loss and d24_reference_vs_oracle are measured here with cv2's decoder; the Rust tests measure with their own decoder",
        "cases": cases,
    }
    write_json(os.path.join(root, "pixel_cases.json"), doc)
    return {"pixel_cases": len(cases), "pixel_grid_cases": sum(c["mode"] == "grid" for c in cases)}


# ======================================================================================
# Anchors
# ======================================================================================


def anchor_cv2() -> dict:
    """Refuse an OpenCV that would not draw the Hershey label, and record what was checked."""
    major = int(cv2.__version__.split(".")[0])
    if major != 4:
        raise GenError(
            f"cv2 {cv2.__version__} draws FONT_HERSHEY_SIMPLEX with a TrueType face (OpenCV >= 5); "
            "the preview goldens need OpenCV 4.x. Install one privately:\n"
            "  pip install --no-deps --target ~/.cache/mct-rust-acq/cv2-4.11 opencv-python-headless==4.11.0.86"
        )
    size, baseline = cv2.getTextSize("2425 Ag", cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1)
    if (tuple(size), baseline) != ((134, 22), 10):
        raise GenError(f"cv2.getTextSize is not the Hershey Simplex metric: {size}, {baseline}")
    # imencode defaults: baseline JPEG, 3 components, 4:2:0.
    ok, jpeg = cv2.imencode(".jpg", np.zeros((16, 16, 3), dtype=np.uint8))
    data = jpeg.tobytes()
    sof = data.find(b"\xff\xc0")
    if not ok or sof < 0 or data[sof + 9] != 3 or data[sof + 11] != 0x22:
        raise GenError("cv2.imencode('.jpg') is not baseline 4:2:0")
    for fmt in ("BayerRG8", "BayerBG8"):
        _top_left_channel(fmt)
    return {
        "hershey_metric": "getTextSize('2425 Ag', FONT_HERSHEY_SIMPLEX, 1.0, 1) == ((134, 22), 10)",
        "jpeg": "imencode('.jpg'): SOF0, 3 components, luma sampling 0x22 (4:2:0), quality 95 (cv2 default)",
        "superpixel_top_left_channel": {fmt: _top_left_channel(fmt) for fmt in ("BayerRG8", "BayerBG8")},
    }


def jpeg_library() -> str:
    for line in cv2.getBuildInformation().splitlines():
        if line.strip().startswith("JPEG:"):
            return line.split(":", 1)[1].strip()
    return "unknown"


# ======================================================================================
# Driver
# ======================================================================================


def list_files(root: str) -> dict:
    out = {}
    for base, _dirs, files in os.walk(root):
        for name in sorted(files):
            rel = os.path.relpath(os.path.join(base, name), root)
            if rel in ("MANIFEST.json", "README.md"):
                continue
            with open(os.path.join(base, name), "rb") as fh:
                out[rel.replace(os.sep, "/")] = sha256_bytes(fh.read())
    return dict(sorted(out.items()))


def generator_sha256() -> str:
    with open(os.path.join(REPO_ROOT, GENERATOR_REL), "rb") as fh:
        return sha256_bytes(fh.read())


def generate(out_dir: str, production: bool) -> None:
    anchors = anchor_cv2()
    oracle = Oracle()
    os.makedirs(out_dir, exist_ok=True)
    # Remove generator output of an earlier run (never README.md).
    for sub in ("resize", "label", "pixel"):
        path = os.path.join(out_dir, sub)
        if os.path.isdir(path):
            for name in os.listdir(path):
                os.remove(os.path.join(path, name))
    counts = {}
    counts.update(gen_geometry(out_dir, oracle))
    counts.update(gen_resize(out_dir))
    counts.update(gen_label(out_dir, oracle))
    counts.update(gen_pixel(out_dir, oracle))
    manifest = {
        "fixture_set": "preview: receive_frames geometry, resize, label, pixels",
        "work_package": "WP42",
        "equivalence_level": "geometry, resize, label and pre-JPEG images: E0 (exact); decoded JPEGs: tolerance (plan 7.10)",
        "provisional": not production,
        "provisional_reason": None
        if production
        else "D11 (production pip freeze) is not provided: generated with a development cv2 4.x, not the production acquisition image's. Regenerate with --production in a venv pinned to D11; any changed file goes through the plan 11 rework protocol.",
        "opencv_major_version_matters": "OpenCV 4.x draws FONT_HERSHEY_SIMPLEX with Hershey strokes (plan 7.10 specifies this label); OpenCV 5.x draws it with a TrueType face. The generator refuses cv2 != 4.x. If production runs OpenCV 5 (D11), the label goldens and hershey.rs must be revisited.",
        "generator": GENERATOR_REL,
        "generator_sha256": generator_sha256(),
        "regeneration": "python3 rust_acquisition/oracle/gen_preview.py --check  (byte-identical no-op expected)",
        "oracle": oracle.block(),
        "versions": {
            "cv2": cv2.__version__,
            "cv2_jpeg_library": jpeg_library(),
            "numpy": np.__version__,
            "python": platform.python_version(),
        },
        "anchors": anchors,
        "tolerances": {
            "single_vs_oracle": STRICT,
            "grid_vs_d24_reference": STRICT,
            "grid_vs_oracle": GRID_VS_ORACLE,
            "metric": "decoded JPEGs, same decoder for both sides; MAE over all bytes; SSIM = mean over non-overlapping 8x8 luma blocks, luma = (299R + 587G + 114B) / 1000, C1 = 6.5025, C2 = 58.5225",
            "before_jpeg": "single: Rust image == oracle image (oracle_image_sha256); grid: Rust image == D24 reference (d24_reference_image_sha256)",
        },
        "counts": counts,
        "files": list_files(out_dir),
    }
    write_json(os.path.join(out_dir, "MANIFEST.json"), manifest)


def compare_dirs(a: str, b: str) -> list:
    """Differences between fixture dir ``a`` (committed) and ``b`` (fresh), ignoring
    the hand-written README."""
    differences = []

    def walk(root):
        found = set()
        for base, _dirs, files in os.walk(root):
            for name in files:
                rel = os.path.relpath(os.path.join(base, name), root)
                if rel != "README.md":
                    found.add(rel)
        return found

    fa, fb = walk(a), walk(b)
    for rel in sorted(fa - fb):
        differences.append(f"only in fixtures: {rel}")
    for rel in sorted(fb - fa):
        differences.append(f"missing from fixtures: {rel}")
    for rel in sorted(fa & fb):
        if not filecmp.cmp(os.path.join(a, rel), os.path.join(b, rel), shallow=False):
            differences.append(f"differs: {rel}")
    return differences


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default=DEFAULT_OUT, help="fixture directory (default: fixtures/preview)")
    parser.add_argument("--check", action="store_true", help="regenerate to a temp dir and compare with --out")
    parser.add_argument(
        "--production",
        action="store_true",
        help="assert that the installed cv2 is the production acquisition image's (D11): MANIFEST not provisional",
    )
    args = parser.parse_args(argv)
    try:
        if args.check:
            with tempfile.TemporaryDirectory(prefix="gen_preview_check_") as tmp:
                generate(tmp, args.production)
                differences = compare_dirs(args.out, tmp)
            if differences:
                print("gen_preview --check: fixtures are stale:", file=sys.stderr)
                for line in differences[:40]:
                    print(f"  {line}", file=sys.stderr)
                return 1
            print("gen_preview --check: byte-identical")
            return 0
        generate(args.out, args.production)
        print(f"gen_preview: wrote {args.out} (cv2 {cv2.__version__})")
        return 0
    except GenError as exc:
        print(f"gen_preview: ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
