"""Fixtures for the equiv self-tests.

Run from the repository root, under the plan §9.0 guards::

    PYTHONPATH=$PWD pytest -p rust_acquisition.oracle.guards rust_acquisition/tools/equiv/selftest
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[2]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from equiv import video_equiv  # noqa: E402
from equiv.common import load_guards  # noqa: E402
from equiv.selftest import run_selftest, scenario  # noqa: E402

load_guards()


@pytest.fixture(scope="session")
def runs(tmp_path_factory):
    """``(a, a2, b)``: the Python-vs-Python runs (see ``scenario.py``)."""
    return run_selftest.generate_runs(tmp_path_factory.mktemp("equiv-runs"), run_selftest.DEFAULT_SEED)


@pytest.fixture()
def mutated(runs, tmp_path):
    """A private copy of run ``a`` that the test may change."""
    return run_selftest.copy_run(runs[0], tmp_path / "m")


def encode_mkv(frames: Sequence, path: Path, fps: float = scenario.FPS, tags: Optional[Dict[str, str]] = None,
               encoder: str = "libx265", gray: bool = False, crf: int = 10, idr_black: bool = True) -> Path:
    """Stand-in for the Rust encoder: frames → MKV with the contract of plan §6.4
    (bf=0, closed GOP, yuv420p, CFR at OpenCV's rational, ``MCT_*`` tags).

    ``idr_black`` forces a key frame on every all-black (placeholder) frame. An
    inter-coded black frame after textured frames decodes with residue well above
    the "max pixel <= 3" limit of plan §6.5 at any practical quality (measured
    here: 11–39 for libx265 crf 10–28, 6–51 for libx264), so a conforming encoder
    has to intra-code placeholders; see the README's note for WP31/WP33."""
    rate = video_equiv.opencv_fps_rational(fps)
    h, w = frames[0].shape[:2]
    codec_tag = {"libx265": "h265", "libx264": "h264", "mpeg4": "mp4v"}[encoder]
    all_tags = {"MCT_FPS_RATIONAL": f"{rate.numerator}/{rate.denominator}", "MCT_ENCODER": encoder,
                "MCT_CODEC": codec_tag, **(tags or {})}
    args = {"libx265": ["-c:v", "libx265", "-preset", "ultrafast", "-crf", str(crf), "-x265-params",
                        "bframes=0:keyint=29:min-keyint=29:scenecut=0:open-gop=0:log-level=error"],
            "libx264": ["-c:v", "libx264", "-preset", "ultrafast", "-crf", str(crf), "-bf", "0", "-g", "29"],
            "mpeg4": ["-c:v", "mpeg4", "-q:v", "2", "-bf", "0", "-g", "29"]}[encoder]
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo",
           "-pix_fmt", "gray" if gray else "bgr24", "-video_size", f"{w}x{h}",
           "-framerate", f"{rate.numerator}/{rate.denominator}", "-i", "pipe:0", "-an", *args,
           "-pix_fmt", "yuv420p"]
    black = [i for i, f in enumerate(frames) if not f.any()]
    if idr_black and black:
        cmd += ["-force_key_frames", "expr:" + "+".join(f"eq(n,{i})" for i in black)]
    for k, v in all_tags.items():
        cmd += ["-metadata", f"{k}={v}"]
    cmd += ["-f", "matroska", str(path)]
    data = b"".join(f.tobytes() for f in frames)
    subprocess.run(cmd, input=data, check=True, capture_output=True)
    return path
