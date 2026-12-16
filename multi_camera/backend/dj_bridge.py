"""Acquisition-side DataJoint bridge for the Rust acquisition server.

The Rust server (``rust_acquisition/crates/api-server``, binary ``mct-acq``)
re-implements ``multi_camera/backend/fastapi.py`` but must not touch DataJoint.
It reverse-proxies the five DataJoint/SMPL routes to this small FastAPI app and
calls three internal endpoints (plan sections 5.1 and 5.3):

=========================================  =====================================
endpoint                                   purpose
=========================================  =====================================
``POST /api/v1/calibrate``                 proxied; handler body of ``fastapi.py``
``POST /api/v1/process_session``           proxied
``GET  /api/v1/mesh``                      proxied
``GET  /api/v1/smpl_trials``               proxied
``GET  /api/v1/smpl``                      proxied
``POST /internal/synchronize_to_datajoint``  startup sync, in the background (DV7)
``GET  /internal/session_summary``         body of ``/health/session_summary``
``POST /internal/session_insights``        post-trial insights (json_parser)
``GET  /internal/ingest_dry_run``          what a push would remux and find
``GET  /internal/health``                  readiness and the CWD-contract facts
=========================================  =====================================

Rules this module keeps
-----------------------

* **No camera code.** It never imports ``PySpin``, ``simple_pyspin``,
  ``flir_recording_api`` or ``multi_camera.backend.fastapi`` (whose lifespan
  constructs a ``FlirRecorder``). The models and handler bodies it needs are
  copied from ``fastapi.py``.
* **Working directory.** Recording file names and ``data/recordings.db`` are
  relative paths, so this process must run in the same directory as the Rust
  server: ``/`` (the image's ``WORKDIR``). :func:`check_cwd_contract` refuses to
  start (exit status 2) from another directory or when ``data/recordings.db``
  does not exist, so the bridge can never create a fresh empty database. Both
  processes log ``realpath("data/recordings.db")`` at startup.
* **Never block the event loop.** The handler bodies are those of
  ``fastapi.py``, but every DataJoint call (and the heavy ``run_calibration``
  import) runs through ``run_in_threadpool``, so the internal endpoints answer
  while a ``/process_session`` runs for minutes. Wire bytes are unchanged.
* **MKV to MP4.** The Rust system records ``{base}.{serial}.mkv``. DataJoint
  ingest and calibration look for ``.mp4`` only, so before DataJoint work the
  bridge remuxes losslessly with exact constant-frame-rate timestamps
  (:func:`remux_mkv_to_mp4`). ``/calibrate`` does this inside its background
  task; ``/process_session`` does it inside the request. The ``.mp4`` copies are
  kept (decision D1b), and only pushed sessions get them.

Run it with ``python3 -m multi_camera.backend.dj_bridge`` (see
``docker/entrypoints/start_rust_acquisition.sh``). It listens on
``127.0.0.1:8010`` and refuses port 8000, which belongs to the acquisition
server.
"""

import argparse
import ast
import asyncio
import datetime
import fnmatch
import hashlib
import json
import logging
import os
import re
import struct
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from datetime import date
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from fastapi import APIRouter, Depends, FastAPI, Query
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from multi_camera.acquisition.diagnostics.json_parser import (
    diagnose_session_issues,
    diagnose_sync_issues,
    format_trial_time,
    load_session,
)
from multi_camera.backend.recording_db import (
    RecordingMetadata,
    get_db,
    get_recordings,
    push_to_datajoint,
    synchronize_to_datajoint,
)

logger = logging.getLogger("dj_bridge")

#: Where the bridge listens unless told otherwise (plan section 5.1).
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8010
#: The acquisition server's port; the bridge never binds it.
ACQUISITION_PORT = 8000

#: The SQLite database, relative to the working directory (``recording_db.get_db``).
RECORDING_DB = os.path.join("data", "recordings.db")
#: The working directory both processes must share (the image's ``WORKDIR /``).
#: ``MCT_BRIDGE_ROOT`` overrides it for tests that run both processes in a
#: scratch directory; production never sets it.
DEFAULT_ROOT = "/"
ROOT_ENV = "MCT_BRIDGE_ROOT"

EXIT_CONTRACT = 2


# --------------------------------------------------------------------------------------
# Working-directory contract (plan section 5.3)
# --------------------------------------------------------------------------------------


class CwdContractError(RuntimeError):
    """The bridge was started somewhere it must not run."""


def expected_root() -> str:
    """The directory the bridge must be started in."""
    return os.environ.get(ROOT_ENV) or DEFAULT_ROOT


def check_cwd_contract() -> str:
    """Check the working directory and the database; return the database's real path.

    Raises :class:`CwdContractError` when the working directory is not the
    expected root or ``data/recordings.db`` is missing. The database is created
    by the acquisition server; the bridge must never create it, because an
    empty database in the wrong directory would silently hide every session.
    """
    root = expected_root()
    cwd = os.getcwd()
    if os.path.realpath(cwd) != os.path.realpath(root):
        raise CwdContractError(
            f"the DJ bridge must run in {root!r} (the acquisition server's working directory), "
            f"not in {cwd!r}: recording paths and {RECORDING_DB} are relative to it"
        )
    if not os.path.isfile(RECORDING_DB):
        raise CwdContractError(
            f"{os.path.join(cwd, RECORDING_DB)} does not exist: start the acquisition server "
            "first (it creates the database); the bridge never creates it"
        )
    return os.path.realpath(RECORDING_DB)


# --------------------------------------------------------------------------------------
# Discovery predicates, copied from the DataJoint and calibration code
# --------------------------------------------------------------------------------------
#
# The bridge decides what to remux, and the ingest dry-run reports what a push
# would find, with *copies* of the predicates DataJoint ingest uses. They are
# copied instead of imported because importing ``multi_camera.datajoint`` opens a
# database connection. ``PREDICATE_SOURCES`` pins a hash of each original
# statement so that a change to an original is noticed (``predicate_staleness``).

#: ``(id, file relative to the multi_camera package, function, needle, scope, sha256)``.
#: The hash is ``sha256(ast.unparse(statement))`` of the statement of ``function``
#: that contains ``needle`` (``top``: the function-level statement; ``innermost``:
#: the innermost nested one), so comments and formatting do not matter.
PREDICATE_SOURCES: Tuple[Tuple[str, str, str, str, str, str], ...] = (
    (
        "import_recording.listdir_loop",
        "datajoint/multi_camera_dj.py",
        "import_recording",
        "os.listdir(vid_path)",
        "top",
        "1bb533b15136035a9dc01db679fce7001b936e82937b8507f64d1d903eca4c79",
    ),
    (
        "push_calibration_videos.glob",
        "backend/recording_db.py",
        "_push_calibration_videos",
        "glob.glob(",
        "innermost",
        "96019aa77d59b15295ba1bc7437f9d69804a7d69134cd9a6b22e397d1d742d69",
    ),
    (
        "push_calibration_videos.prefix",
        "backend/recording_db.py",
        "_push_calibration_videos",
        "startswith('calibration_')",
        "innermost",
        "50fbfbae9351cc8b9694eeeffa3d52e9f99c763a833d25c2b6dc0ff8743081f3",
    ),
    (
        "insert_calibration_videos.glob",
        "analysis/calibration.py",
        "insert_calibration_videos",
        "glob.glob(",
        "innermost",
        "96019aa77d59b15295ba1bc7437f9d69804a7d69134cd9a6b22e397d1d742d69",
    ),
    (
        "run_AniposeLib_calibration.glob",
        "analysis/calibration.py",
        "run_AniposeLib_calibration",
        "glob.glob(",
        "innermost",
        "0b514c5c2e734a57df62953075325cfec9aeadaad542f7ab8f01aa0bead966cf",
    ),
    (
        "run_AniposeLib_calibration.regex_loop",
        "analysis/calibration.py",
        "run_AniposeLib_calibration",
        "re.search(",
        "top",
        "6648c6c742e2d1d155b631ad96842f52f5697b8ef46d5245524c3099f07cead6",
    ),
)

_PACKAGE_DIR = Path(__file__).resolve().parent.parent


def import_recording_discovery(vid_base: str, listing: Sequence[str], vid_path: str = ".") -> Tuple[List[str], List[str]]:
    """Copy of the search loop of ``multi_camera_dj.import_recording``.

    ``listing`` stands in for ``os.listdir(vid_path)``. Returns ``(vids, rejected)``.
    """
    vids = []
    rejected = []
    for v in listing:
        base, ext = os.path.splitext(v)
        if ext == ".mp4" and len(base.split(".")) == 2 and base.split(".")[0] == vid_base:
            vids.append(os.path.join(vid_path, v))
        elif ext.lower() == ".mp4":
            rejected.append(v)
    return vids, rejected


def _glob_names(listing: Sequence[str], pattern: str) -> List[str]:
    """``glob.glob`` on one directory level: fnmatch on the listing, hidden files excluded."""
    return [
        n for n in listing
        if fnmatch.fnmatchcase(n, pattern) and not (n.startswith(".") and not pattern.startswith("."))
    ]


def push_calibration_discovery(cal_filename: str, listing: Sequence[str]) -> Tuple[List[str], Optional[str]]:
    """Copy of the discovery in ``recording_db._push_calibration_videos``.

    The sorted glob ``{vid_basename}.*.mp4`` and the ``calibration_`` prefix
    rule. Returns ``(vids, skip reason or None)``.
    """
    vid_path, vid_basename = os.path.split(cal_filename)
    vids = sorted(os.path.join(vid_path, n) for n in _glob_names(listing, f"{vid_basename}.*.mp4"))
    if not vids:
        return [], "no matching .mp4 files"
    if not vid_basename.startswith("calibration_"):
        return vids, "basename must start with 'calibration_'"
    return vids, None


def calibration_camera_ids(video_paths: Sequence[str]) -> Dict[int, List[str]]:
    """Copy of the camera-id extraction of ``calibration.run_AniposeLib_calibration``."""
    camera_videos: Dict[int, List[str]] = {}
    for video_path in video_paths:
        filename = os.path.basename(video_path)
        match = re.search(r'\.(\d+)\.mp4$', filename)
        if match:
            camera_id = int(match.group(1))
            camera_videos[camera_id] = [video_path]
    return camera_videos


def _pinned_statement(tree: ast.AST, function: str, needle: str, scope: str) -> ast.stmt:
    funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function]
    if len(funcs) != 1:
        raise LookupError(f"expected exactly one function {function!r}, found {len(funcs)}")
    tops = [s for s in funcs[0].body if needle in ast.unparse(s)]
    if len(tops) != 1:
        raise LookupError(f"{function}: {len(tops)} top-level statement(s) contain {needle!r}, expected 1")
    node: ast.stmt = tops[0]
    if scope == "top":
        return node
    while True:
        # ast.walk is breadth-first, so the first hit is the outermost nested statement.
        nested = [c for c in ast.walk(node) if c is not node and isinstance(c, ast.stmt) and needle in ast.unparse(c)]
        if not nested:
            return node
        node = nested[0]


def predicate_staleness(package_dir: Path = _PACKAGE_DIR) -> List[str]:
    """Ids of the pinned originals that no longer match their copies here.

    The originals are read as text and parsed, never imported. An unreadable
    or restructured original counts as stale. Empty means the copies are current.
    """
    stale: List[str] = []
    trees: Dict[str, ast.AST] = {}
    for ident, rel, function, needle, scope, expected in PREDICATE_SOURCES:
        try:
            if rel not in trees:
                trees[rel] = ast.parse((Path(package_dir) / rel).read_text(encoding="utf-8"))
            statement = _pinned_statement(trees[rel], function, needle, scope)
            current = hashlib.sha256(ast.unparse(statement).encode("utf-8")).hexdigest()
        except (OSError, SyntaxError, LookupError) as e:
            logger.warning("cannot verify copied predicate %s: %s", ident, e)
            current = None
        if current != expected:
            stale.append(ident)
    return stale


# --------------------------------------------------------------------------------------
# MKV -> MP4 remux with exact constant-frame-rate timing (plan section 5.3, gate G3)
# --------------------------------------------------------------------------------------

FFMPEG = os.environ.get("MCT_FFMPEG", "ffmpeg")
FFPROBE = os.environ.get("MCT_FFPROBE", "ffprobe")

#: Per-codec parts of the remux: the bitstream filter that produces a raw
#: elementary stream, the raw (de)muxer name, and the MP4 sample-entry tag.
_REMUX_CODECS: Dict[str, Tuple[str, str, str]] = {
    "hevc": ("hevc_mp4toannexb", "hevc", "hvc1"),
    "h264": ("h264_mp4toannexb", "h264", "avc1"),
}

#: ``count_packets`` (default) compares container packet counts, which is exact
#: for the recording contract (one frame per packet, no B-frames) and reads only
#: the index. ``count_frames`` decodes the whole MKV, as gate G3 does.
VERIFY_ENV = "MCT_REMUX_VERIFY"

_remux_locks: Dict[str, threading.Lock] = {}
_remux_locks_guard = threading.Lock()


class RemuxError(RuntimeError):
    """A recording could not be remuxed exactly; no ``.mp4`` was left behind."""


def mp4_track_timescale(fps: Fraction) -> int:
    """The track timescale of the ``mp4v`` files the Python system writes for ``fps``.

    OpenCV's FFmpeg writer uses the time base ``den/num``; libavformat's MOV
    muxer then doubles the denominator until it is at least 10000 (measured in
    gate G3: 11632 for 727/25, 15360 for 30/1 and 60/1).
    """
    timescale = fps.numerator
    while timescale < 10000:
        timescale *= 2
    return timescale


def is_encfail_name(name: str) -> bool:
    """``{base}.{serial}.encfail{n}.mkv``: the continuation file of a failed encoder (DV16)."""
    return ".encfail" in name


def recording_mkvs(recording_filename: str) -> Tuple[List[str], List[str]]:
    """The per-camera MKVs of one recording base, relative to the working directory.

    Returns ``(to_remux, skipped_encfail)``. A file belongs to the recording when
    it is named ``{basename}.{serial}.mkv`` with no further dots, the rule
    ``import_recording`` applies to ``.mp4`` names.
    """
    vid_path, vid_base = os.path.split(recording_filename)
    try:
        listing = sorted(os.listdir(vid_path or "."))
    except OSError:
        return [], []
    mkvs: List[str] = []
    encfail: List[str] = []
    for name in listing:
        stem, ext = os.path.splitext(name)
        if ext != ".mkv" or not name.startswith(vid_base + "."):
            continue
        if is_encfail_name(name):
            encfail.append(os.path.join(vid_path, name))
        elif len(stem.split(".")) == 2 and stem.split(".")[0] == vid_base:
            mkvs.append(os.path.join(vid_path, name))
    return mkvs, encfail


def _run(argv: Sequence[str], timeout: float = 600.0) -> subprocess.CompletedProcess:
    return subprocess.run(list(argv), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, check=False)


def _ffprobe(path: str, count: Optional[str] = None) -> Dict[str, Any]:
    """The first video stream and the format tags of ``path``."""
    argv = [FFPROBE, "-v", "error", "-select_streams", "v:0"]
    if count:
        argv.append(f"-{count}")
    argv += [
        "-show_entries",
        "stream=codec_name,time_base,r_frame_rate,avg_frame_rate,nb_frames,nb_read_frames,nb_read_packets:format_tags",
        "-of", "json", path,
    ]
    cp = _run(argv, timeout=3600.0)
    if cp.returncode != 0:
        raise RemuxError(f"ffprobe failed on {path}: {cp.stderr.decode('utf-8', 'replace')[-400:]}")
    data = json.loads(cp.stdout)
    if not data.get("streams"):
        raise RemuxError(f"{path} has no video stream")
    stream = dict(data["streams"][0])
    stream["format_tags"] = {k.upper(): v for k, v in (data.get("format", {}).get("tags") or {}).items()}
    return stream


def _parse_rational(text: Optional[str]) -> Optional[Fraction]:
    try:
        value = Fraction(str(text))
    except (ValueError, ZeroDivisionError):
        return None
    return value if value > 0 else None


def mp4_video_timing(path: str) -> Dict[str, Any]:
    """``mdhd`` timescale and the ``stts`` entries of the first video track of an MP4.

    Reads only box headers and the two small boxes it needs, so it is cheap on
    large files. Returns ``{"timescale": int, "stts": [[count, delta], ...]}``.
    """
    containers = {b"moov", b"trak", b"mdia", b"minf", b"stbl"}
    out: Dict[str, Any] = {}

    def walk(f, start: int, end: int, track: Dict[str, Any]) -> None:
        pos = start
        while pos + 8 <= end:
            f.seek(pos)
            size, kind = struct.unpack(">I4s", f.read(8))
            header = 8
            if size == 1:
                size = struct.unpack(">Q", f.read(8))[0]
                header = 16
            elif size == 0:
                size = end - pos
            if size < header or pos + size > end:
                return
            body, stop = pos + header, pos + size
            if kind == b"trak":
                inner: Dict[str, Any] = {}
                walk(f, body, stop, inner)
                if inner.get("handler") == b"vide" and "timescale" not in out:
                    out.update(timescale=inner.get("timescale"), stts=inner.get("stts"))
            elif kind in containers:
                walk(f, body, stop, track)
            elif kind == b"mdhd":
                f.seek(body)
                data = f.read(min(stop - body, 36))
                version = data[0]
                track["timescale"] = struct.unpack(">I", data[20:24] if version == 1 else data[12:16])[0]
            elif kind == b"hdlr":
                f.seek(body + 8)
                track["handler"] = f.read(4)
            elif kind == b"stts":
                f.seek(body + 4)
                (count,) = struct.unpack(">I", f.read(4))
                raw = f.read(8 * count)
                track["stts"] = [list(struct.unpack(">II", raw[i : i + 8])) for i in range(0, len(raw) - 7, 8)]
            pos = stop

    with open(path, "rb") as f:
        walk(f, 0, os.fstat(f.fileno()).st_size, {})
    return out


def verify_remux(mp4: str, expected_frames: int, fps: Fraction, timescale: int) -> List[str]:
    """Plan section 5.3 step 3: what is wrong with a remuxed file (empty when exact).

    Checks the frame count, a single ``stts`` entry of exactly ``den/num``
    seconds, the track timescale, and that ``time_base``, ``r_frame_rate`` and
    ``avg_frame_rate`` are those of an ``mp4v`` file of the same frame rate.
    """
    problems: List[str] = []
    rate = f"{fps.numerator}/{fps.denominator}"
    delta = Fraction(timescale) / fps
    stream = _ffprobe(mp4)
    timing = mp4_video_timing(mp4)
    if str(stream.get("nb_frames")) != str(expected_frames):
        problems.append(f"nb_frames {stream.get('nb_frames')} != {expected_frames}")
    if timing.get("stts") != [[expected_frames, int(delta)]] or delta.denominator != 1:
        head = (timing.get("stts") or [])[:4]
        problems.append(f"stts {head} ({len(timing.get('stts') or [])} entries) != [[{expected_frames}, {delta}]]")
    if timing.get("timescale") != timescale:
        problems.append(f"track timescale {timing.get('timescale')} != {timescale}")
    if stream.get("time_base") != f"1/{timescale}":
        problems.append(f"time_base {stream.get('time_base')} != 1/{timescale}")
    for key in ("r_frame_rate", "avg_frame_rate"):
        if _parse_rational(stream.get(key)) != fps:
            problems.append(f"{key} {stream.get(key)} != {rate}")
    return problems


def remux_mkv_to_mp4(mkv: str, mp4: Optional[str] = None) -> str:
    """Losslessly remux one MKV to MP4 with exact constant-frame-rate timestamps.

    Matroska stores timestamps in milliseconds, so a plain stream copy would
    carry 34/35 ms jitter into the MP4. The frame rate is therefore taken from
    the ``MCT_FPS_RATIONAL`` tag the recorder writes (for example ``727/25``)
    and the timestamps are regenerated, with the recipe gate G3 selected
    (``A2_rawhevc_framerate_setts``)::

        ffmpeg -i x.mkv -map 0:v:0 -c copy -bsf:v hevc_mp4toannexb -f hevc pipe:1
          | ffmpeg -f hevc -framerate 727/25 -i pipe:0 -bsf:v setts=ts=N*400 -c copy
                   -tag:v hvc1 -video_track_timescale 11632 -movflags +faststart tmp.mp4

    The raw demuxer supplies exact per-packet durations, ``setts`` supplies
    drift-free timestamps, and the timescale is the one ``mp4v`` files use. The
    result is verified (:func:`verify_remux`) and only then renamed into place,
    so a partial or inexact ``.mp4`` is never visible to ingest.

    ``mkv`` is resolved against the working directory. Returns the MP4 path.
    Raises :class:`RemuxError`; the MKV is never modified.
    """
    mp4 = mp4 or os.path.splitext(mkv)[0] + ".mp4"
    with _remux_locks_guard:
        lock = _remux_locks.setdefault(os.path.abspath(mp4), threading.Lock())
    with lock:
        if os.path.exists(mp4):
            return mp4
        count_mode = os.environ.get(VERIFY_ENV, "count_packets")
        if count_mode not in ("count_packets", "count_frames"):
            raise RemuxError(f"{VERIFY_ENV} must be count_packets or count_frames, not {count_mode!r}")
        source = _ffprobe(mkv, count=count_mode)
        codec = source.get("codec_name")
        if codec not in _REMUX_CODECS:
            raise RemuxError(f"{mkv}: no exact remux recipe for codec {codec!r} (supported: {sorted(_REMUX_CODECS)})")
        fps = _parse_rational(source["format_tags"].get("MCT_FPS_RATIONAL"))
        if fps is None:
            fps = _parse_rational(source.get("r_frame_rate"))
            logger.warning("%s has no MCT_FPS_RATIONAL tag; using its r_frame_rate %s", mkv, source.get("r_frame_rate"))
        if fps is None:
            raise RemuxError(f"{mkv}: cannot determine the frame rate")
        frames = source.get("nb_read_packets" if count_mode == "count_packets" else "nb_read_frames")
        if frames is None or int(frames) <= 0:
            raise RemuxError(f"{mkv}: no frames")
        frames = int(frames)
        timescale = mp4_track_timescale(fps)
        delta = Fraction(timescale) / fps
        if delta.denominator != 1:
            raise RemuxError(f"{mkv}: frame rate {fps} has no integer sample duration at timescale {timescale}")

        bsf, raw, tag = _REMUX_CODECS[codec]
        tmp = mp4 + ".tmp"
        base = [FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error"]
        first = [*base, "-i", mkv, "-map", "0:v:0", "-c", "copy", "-bsf:v", bsf, "-f", raw, "pipe:1"]
        second = [
            *base, "-f", raw, "-framerate", f"{fps.numerator}/{fps.denominator}", "-i", "pipe:0",
            "-bsf:v", f"setts=ts=N*{int(delta)}", "-c", "copy", "-tag:v", tag,
            "-video_track_timescale", str(timescale), "-movflags", "+faststart", "-f", "mp4", "-y", tmp,
        ]
        try:
            p1 = subprocess.Popen(first, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            p2 = subprocess.Popen(second, stdin=p1.stdout, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            p1.stdout.close()
            err2 = p2.communicate()[1]
            err1 = p1.stderr.read()
            p1.wait()
            if p1.returncode != 0 or p2.returncode != 0 or not os.path.isfile(tmp):
                text = (err1 + err2).decode("utf-8", "replace")[-600:]
                raise RemuxError(f"ffmpeg could not remux {mkv}: {text}")
            problems = verify_remux(tmp, frames, fps, timescale)
            if problems:
                raise RemuxError(f"remux of {mkv} is not exact: {'; '.join(problems)}")
            os.replace(tmp, mp4)
        except OSError as e:
            raise RemuxError(f"cannot remux {mkv}: {e}") from e
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        logger.info("remuxed %s -> %s (%d frames at %s fps)", mkv, mp4, frames, fps)
        return mp4


def remux_recording(recording_filename: str) -> Dict[str, List[str]]:
    """Give every ``{base}.{serial}.mkv`` of one recording a matching ``.mp4``.

    ``recording_filename`` is the base stored in the database (for example
    ``data/p1/20260307/walk_20260307_140509``), relative to the working
    directory. Files that already have an ``.mp4`` are left alone, and so are
    recordings made by the Python system (no ``.mkv`` at all).
    ``*.encfail*.mkv`` files are skipped with a warning: their names would be
    misparsed by the ``.mp4`` discovery in DataJoint ingest.

    Returns ``{"remuxed": [...], "existing": [...], "skipped_encfail": [...]}``.
    Raises :class:`RemuxError` on the first file that cannot be remuxed exactly.
    """
    mkvs, encfail = recording_mkvs(recording_filename)
    for name in encfail:
        logger.warning("skipping %s: encoder-failure continuation files are not remuxed (the trial needs review)", name)
    result: Dict[str, List[str]] = {"remuxed": [], "existing": [], "skipped_encfail": encfail}
    for mkv in mkvs:
        mp4 = os.path.splitext(mkv)[0] + ".mp4"
        if os.path.exists(mp4):
            result["existing"].append(mp4)
        else:
            result["remuxed"].append(remux_mkv_to_mp4(mkv, mp4))
    return result


def _pushed_recordings(db, participant_name: str, session_date: date) -> List[Any]:
    """The recordings ``push_to_datajoint`` would push for this session.

    Mirrors its selection (``should_process``) without its assertions: when the
    session cannot be identified uniquely the list is empty and
    ``push_to_datajoint`` reports the problem as it always did.
    """
    participants = get_recordings(db, participant_name=participant_name, filter_by_session_date=session_date)
    if len(participants) != 1 or len(participants[0].sessions) != 1:
        return []
    return [rec for rec in participants[0].sessions[0].recordings if rec.should_process]


def remux_session(db, participant_name: str, session_date: date) -> List[Dict[str, List[str]]]:
    """Remux every recording of a session that is about to be pushed."""
    return [remux_recording(rec.filename) for rec in _pushed_recordings(db, participant_name, session_date)]


# --------------------------------------------------------------------------------------
# Ingest dry-run (plan section 9.0 item 4): no DataJoint, no file is written
# --------------------------------------------------------------------------------------


def dry_run_recording(recording_filename: str, comment: Optional[str] = None) -> Dict[str, Any]:
    """What a push would do with one recording, using the copied predicates.

    ``found_after_remux`` simulates the directory after :func:`remux_recording`
    (every pending ``.mkv`` has its ``.mp4``) and applies the ``import_recording``
    search loop, the ``_push_calibration_videos`` glob and the calibration
    camera-id regular expression to it.
    """
    vid_path, vid_base = os.path.split(recording_filename)
    exists = os.path.isdir(vid_path or ".")
    listing = sorted(os.listdir(vid_path or ".")) if exists else []
    mkvs, encfail = recording_mkvs(recording_filename)
    pending = [m for m in mkvs if not os.path.exists(os.path.splitext(m)[0] + ".mp4")]
    after = sorted(set(listing) | {os.path.basename(os.path.splitext(m)[0] + ".mp4") for m in pending})
    vids, rejected = import_recording_discovery(vid_base, after, vid_path)
    cal_vids, cal_skip = push_calibration_discovery(recording_filename, after)
    return {
        "filename": recording_filename,
        "comment": comment,
        "directory": vid_path,
        "directory_exists": exists,
        "realpath": os.path.realpath(recording_filename),
        "mkv": mkvs,
        "would_remux": pending,
        "skipped_encfail": encfail,
        "sidecar_exists": os.path.isfile(recording_filename + ".json"),
        "found_after_remux": {
            "import_recording": sorted(vids),
            "import_recording_rejected": rejected,
            "calibration_glob": cal_vids,
            "calibration_skip_reason": cal_skip,
            "calibration_camera_ids": sorted(calibration_camera_ids(cal_vids)),
        },
    }


def dry_run_session(db, participant_name: str, session_date: date) -> Dict[str, Any]:
    """The ingest dry-run of one session: its database rows resolved against the working directory."""
    recordings = _pushed_recordings(db, participant_name, session_date)
    return {
        "cwd": os.getcwd(),
        "db_realpath": os.path.realpath(RECORDING_DB),
        "participant_name": participant_name,
        "session_date": session_date.isoformat(),
        "predicates_stale": predicate_staleness(),
        "recordings": [dry_run_recording(rec.filename, rec.metadata.comment) for rec in recordings],
    }


# --------------------------------------------------------------------------------------
# Models copied from fastapi.py (the bridge must not import that module)
# --------------------------------------------------------------------------------------


class PriorRecordings(BaseModel):
    participant: str
    filename: str
    recording_timestamp: datetime.datetime
    # Metadata container (#28): {"comment": str, "10mwt_time": float, ...}. Clients must
    # round-trip unknown keys: fetch, mutate known elements, send the whole object back.
    metadata: RecordingMetadata = Field(default_factory=RecordingMetadata)
    config_file: str
    should_process: bool
    timestamp_spread: float
    duration: Optional[float] = None  # seconds; server-computed (#25), ignored on update


class ProcessSession(BaseModel):
    participant_name: str
    session_date: datetime.date
    video_project: str


class SMPLData(BaseModel):
    ids: List[int]
    frames: int
    type: str
    faces: List[List[int]]
    meshes: str  # base64 encoded


class ReconstructionTrials(BaseModel):
    participant_id: str
    session_date: date
    video_base_filename: str


class SessionSummaryReport(BaseModel):
    n_trials: int
    insights: List[str]
    recommendations: List[str]
    trial_findings: List[str] = []
    session_header: str = ""
    generated_at: datetime.datetime


class SessionInsightsRequest(BaseModel):
    session_dir: str


# --------------------------------------------------------------------------------------
# Blocking work, always run through run_in_threadpool
# --------------------------------------------------------------------------------------

_background_tasks: "set[asyncio.Task]" = set()
_session_locks: Dict[Tuple[str, date], threading.Lock] = {}
_session_locks_guard = threading.Lock()


def _import_run_calibration():
    """The heavy import ``/calibrate`` performs before it answers (it fails when DataJoint is unreachable)."""
    from multi_camera.datajoint.calibrate_cameras import run_calibration

    return run_calibration


def _calibrate_job(run_calibration, filename: str, **kwargs) -> None:
    """The fire-and-forget part of ``/calibrate``: remux, then calibrate."""
    remux_recording(filename)
    run_calibration(**kwargs)


def _process_session_job(db, participant_name: str, session_date: date, video_project: str) -> None:
    """``/process_session``: remux, then push, one push per session at a time."""
    with _session_locks_guard:
        lock = _session_locks.setdefault((participant_name, session_date), threading.Lock())
    with lock:
        remux_session(db, participant_name, session_date)
        push_to_datajoint(db, participant_name, session_date, video_project)


def _get_mesh_job(filename, downsample):
    from .annotation import get_mesh

    return get_mesh(filename, downsample)


def _get_smpl_trials_job(model):
    from .smpl import get_smpl_trials

    return get_smpl_trials(model)


def _get_smpl_trajectory_job(filename, model):
    from .smpl import get_smpl_trajectory

    return get_smpl_trajectory(filename, model)


def _synchronize_job() -> None:
    db = get_db()
    try:
        synchronize_to_datajoint(db)
    finally:
        db.close()


def _build_session_header(session_dir: str, report=None) -> str:
    """Build the one-line session-scope header for the Diagnostics tab.

    ``session_dir`` is ``RECORDING_BASE/{participant}/{YYYYMMDD}``, so the
    participant and date come from the path. The trial count and time
    range come from the loaded report; ``report`` is None when the session
    has no trials yet.
    """
    path = Path(session_dir)
    participant = path.parent.name or "unknown"
    try:
        date_label = datetime.datetime.strptime(path.name, "%Y%m%d").strftime(
            "%Y-%m-%d"
        )
    except ValueError:
        date_label = path.name
    trials = report.trials if report is not None else []
    if not trials:
        return f"Session: {participant} — {date_label} (no trials yet)"
    times = sorted(format_trial_time(t.recording_timestamp) for t in trials)
    plural = "s" if len(trials) != 1 else ""
    return (
        f"Session: {participant} — {date_label} "
        f"({len(trials)} trial{plural}, {times[0]} → {times[-1]})"
    )


def _build_session_summary(session_dir: str, now: Optional[datetime.datetime] = None) -> SessionSummaryReport:
    """Run all diagnostic detectors over the JSON sidecars in ``session_dir``.

    Combines session-level synthesizers (``diagnose_session_issues``) with
    per-trial detectors (``diagnose_sync_issues``). ``now`` is the
    ``generated_at`` stamp; the acquisition server may supply its own clock.
    """
    if now is None:
        now = datetime.datetime.now(datetime.timezone.utc)
    path = Path(session_dir)
    try:
        report = load_session(path)
    except FileNotFoundError:
        return SessionSummaryReport(
            n_trials=0,
            insights=[],
            recommendations=[],
            trial_findings=[],
            session_header=_build_session_header(session_dir),
            generated_at=now,
        )
    insights, recommendations = diagnose_session_issues(report)
    trial_findings = diagnose_sync_issues(report)
    return SessionSummaryReport(
        n_trials=len(report.trials),
        insights=insights,
        recommendations=recommendations,
        trial_findings=trial_findings,
        session_header=_build_session_header(session_dir, report),
        generated_at=now,
    )


def _session_insights(session_dir: str) -> Dict[str, Any]:
    """The detector half of ``fastapi._broadcast_new_session_insights``.

    The set difference against what was already broadcast, the trial/session
    scope and the broadcast itself stay in the acquisition server.
    """
    try:
        report = load_session(Path(session_dir))
        session_insights, _recommendations = diagnose_session_issues(report)
        per_trial_insights = diagnose_sync_issues(report)
        n_trials = len(report.trials)
    except Exception as e:  # noqa: BLE001
        logger.error(f"Could not run diagnostics: {e}", exc_info=not isinstance(e, FileNotFoundError))
        return {"found": False, "n_trials": 0, "session": [], "per_trial": [], "error": str(e)}
    return {
        "found": True,
        "n_trials": n_trials,
        "session": list(session_insights),
        "per_trial": list(per_trial_insights),
        "error": None,
    }


# --------------------------------------------------------------------------------------
# The application
# --------------------------------------------------------------------------------------



@asynccontextmanager
async def lifespan(app: FastAPI):
    # Also enforced here, so that ``uvicorn multi_camera.backend.dj_bridge:app``
    # cannot bypass the contract that ``main`` checks.
    check_cwd_contract()
    yield


app = FastAPI(
    title="MultiCameraTracking DataJoint bridge",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
api_router = APIRouter(prefix="/api/v1")


def db_dependency():
    db = get_db()
    try:
        yield db
    finally:
        db.close()


@api_router.post("/calibrate")
async def update_recording(
    recording: PriorRecordings,
    charuco_flag: bool = Query(
        ..., description="True for Charuco, False for Checkerboard"
    ),
    db=Depends(db_dependency),
):
    run_calibration = await run_in_threadpool(_import_run_calibration)

    print("Calibrating recording: ", recording)

    vid_path, vid_base = os.path.split(recording.filename)

    if charuco_flag == True:
        print("Using charuco board")
        checkerboard_size = 109.0
        checkerboard_dim = (5, 7)
        charuco = True
    else:
        print("Using checkerboard")
        checkerboard_size = 110.0
        checkerboard_dim = (4, 6)
        charuco = False

    calibration_coroutine = run_in_threadpool(
        _calibrate_job,
        run_calibration,
        recording.filename,
        vid_base=vid_base,
        vid_path=vid_path,
        checkerboard_size=checkerboard_size,
        checkerboard_dim=checkerboard_dim,
        charuco=charuco,
    )
    task = asyncio.create_task(calibration_coroutine)
    # Fire-and-forget, as in fastapi.py; the reference only keeps the task alive.
    _background_tasks.add(task)
    task.add_done_callback(_calibration_done)

    return {}


def _calibration_done(task: "asyncio.Task") -> None:
    _background_tasks.discard(task)
    if not task.cancelled() and task.exception() is not None:
        logger.error("calibration failed (not reported to the client): %r", task.exception(), exc_info=task.exception())


@api_router.post("/process_session")
async def update_recording(session: ProcessSession, db=Depends(db_dependency)):  # noqa: F811 (name as in fastapi.py)
    await run_in_threadpool(
        _process_session_job, db, session.participant_name, session.session_date, session.video_project
    )
    return {}


@api_router.get("/mesh", response_model=SMPLData)
async def get_mesh(
    filename: str = Query(None, description="Name of the file to be used."),
    downsample: int = Query(default=5),
) -> SMPLData:
    res = await run_in_threadpool(_get_mesh_job, filename, downsample)
    return SMPLData(**res)


# code for single person SMPL reconstructions


@api_router.get("/smpl_trials", response_model=List[ReconstructionTrials])
async def get_smpl_trials(
    model: str = Query(default="smpl", description="Type of SMPL model to use."),
) -> List[ReconstructionTrials]:
    print(model)

    trials = await run_in_threadpool(_get_smpl_trials_job, model)
    trials = [ReconstructionTrials(**trial) for trial in trials]
    return trials


@api_router.get("/smpl")
async def get_smpl(
    filename: str = Query(None, description="Name of the file to be used."),
    model: str = Query(default="smpl", description="Type of SMPL model to use."),
) -> SMPLData:
    res = await run_in_threadpool(_get_smpl_trajectory_job, filename, model)

    return SMPLData(
        ids=[0], frames=-1, type="smpl", faces=res["faces"], meshes=res["vertices"]
    )


app.include_router(api_router)


# -- internal endpoints (called by the Rust server only; never proxied) -----------------


@app.post("/internal/synchronize_to_datajoint")
async def internal_synchronize_to_datajoint():
    """Startup synchronisation (``fastapi.py`` lifespan). A failure is reported, not raised:
    the acquisition server logs it and keeps running, as the Python server does."""
    try:
        await run_in_threadpool(_synchronize_job)
    except Exception as e:  # noqa: BLE001
        logger.error(f"Could not synchronize to datajoint: {e}")
        return {"ok": False, "error": str(e)}
    return {"ok": True, "error": None}


@app.get("/internal/session_summary", response_model=SessionSummaryReport)
async def internal_session_summary(
    session_dir: str = Query(...),
    generated_at: Optional[datetime.datetime] = Query(default=None),
) -> SessionSummaryReport:
    """The body of ``GET /health/session_summary`` for ``session_dir``."""
    return await run_in_threadpool(_build_session_summary, session_dir, generated_at)


@app.post("/internal/session_insights")
async def internal_session_insights(request: SessionInsightsRequest):
    """``{found, n_trials, session, per_trial, error}`` for the post-trial insight pass."""
    return await run_in_threadpool(_session_insights, request.session_dir)


@app.get("/internal/ingest_dry_run")
async def internal_ingest_dry_run(
    participant_name: str = Query(...),
    session_date: datetime.date = Query(...),
    db=Depends(db_dependency),
):
    """What ``/process_session`` would remux and what DataJoint ingest would then find."""
    return await run_in_threadpool(dry_run_session, db, participant_name, session_date)


@app.get("/internal/health")
async def internal_health():
    """Readiness, and the facts of the working-directory contract."""
    return {
        "status": "ok",
        "pid": os.getpid(),
        "cwd": os.getcwd(),
        "db_realpath": os.path.realpath(RECORDING_DB),
        "db_exists": os.path.isfile(RECORDING_DB),
    }


# -- the 10422 validation envelope of fastapi.py ---------------------------------------


def _fastapi_py_endpoints() -> Dict[Tuple[str, str], Tuple[str, int, str]]:
    """``(METHOD, path) -> (file, line, function)`` of the five handlers in ``fastapi.py``.

    Newer FastAPI versions end a validation message with the handler's source
    location. For the proxied routes that location must be the one the Python
    acquisition server reports, so it is read from ``fastapi.py`` next to this
    file, as text (the module is never imported).
    """
    source = Path(__file__).with_name("fastapi.py")
    wanted = {("POST", "/calibrate"), ("POST", "/process_session"), ("GET", "/mesh"), ("GET", "/smpl_trials"), ("GET", "/smpl")}
    found: Dict[Tuple[str, str], Tuple[str, int, str]] = {}
    try:
        tree = ast.parse(source.read_text(encoding="utf-8"))
    except (OSError, SyntaxError) as e:
        logger.warning("cannot read %s for validation-message locations: %s", source, e)
        return found
    for node in ast.walk(tree):
        if not isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)):
            continue
        for decorator in node.decorator_list:
            if not (
                isinstance(decorator, ast.Call)
                and isinstance(decorator.func, ast.Attribute)
                and isinstance(decorator.func.value, ast.Name)
                and decorator.func.value.id == "api_router"
                and decorator.args
                and isinstance(decorator.args[0], ast.Constant)
            ):
                continue
            key = (decorator.func.attr.upper(), decorator.args[0].value)
            if key in wanted:
                # inspect.getsourcelines reports the first decorator's line.
                line = min(d.lineno for d in node.decorator_list)
                found[(key[0], api_router.prefix + key[1])] = (str(source), line, node.name)
    return found


_FASTAPI_PY_ENDPOINTS: Optional[Dict[Tuple[str, str], Tuple[str, int, str]]] = None


def register_exception(app: FastAPI):
    from fastapi import Request, status
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ):
        global _FASTAPI_PY_ENDPOINTS
        if getattr(exc, "endpoint_file", None):
            if _FASTAPI_PY_ENDPOINTS is None:
                _FASTAPI_PY_ENDPOINTS = _fastapi_py_endpoints()
            location = _FASTAPI_PY_ENDPOINTS.get((request.method, request.url.path))
            if location is not None:
                exc.endpoint_file, exc.endpoint_line, exc.endpoint_function = location
        exc_str = f"{exc}".replace("\n", " ").replace("   ", " ")
        # or logger.error(f'{exc}')
        # logger.error(request, exc_str)
        print(request, exc_str)
        content = {"status_code": 10422, "message": exc_str, "data": None}
        return JSONResponse(
            content=content, status_code=status.HTTP_422_UNPROCESSABLE_ENTITY
        )


register_exception(app)


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python3 -m multi_camera.backend.dj_bridge",
        description="DataJoint bridge of the Rust acquisition server. Must be started in the "
        "acquisition server's working directory (/).",
    )
    parser.add_argument("--host", default=os.environ.get("MCT_DJ_BRIDGE_HOST", DEFAULT_HOST))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MCT_DJ_BRIDGE_PORT", DEFAULT_PORT)))
    parser.add_argument(
        "--dry-run", nargs=2, metavar=("PARTICIPANT", "YYYY-MM-DD"),
        help="print the ingest dry-run of one session as JSON and exit (no DataJoint, no remux)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Check the working-directory contract, then serve (or print a dry-run)."""
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        db_realpath = check_cwd_contract()
    except CwdContractError as e:
        logger.error("%s", e)
        return EXIT_CONTRACT
    logger.info("recording database realpath=%s (cwd=%s)", db_realpath, os.getcwd())

    if args.dry_run:
        participant, day = args.dry_run
        db = get_db()
        try:
            report = dry_run_session(db, participant, datetime.date.fromisoformat(day))
        finally:
            db.close()
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    if args.port == ACQUISITION_PORT:
        logger.error("port %d belongs to the acquisition server; the bridge will not bind it", ACQUISITION_PORT)
        return EXIT_CONTRACT

    import uvicorn

    logger.info("DJ bridge listening on http://%s:%d", args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
