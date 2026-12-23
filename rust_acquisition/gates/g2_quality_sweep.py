#!/usr/bin/env python3
"""Gate G2: encoder preset / quality sweep (plan section 6.4 "Rate control", 6.5 item 4).

For every CPU encoder candidate the sweep encodes the same 2048x1536 frames
and measures, against the BGR frames the Python recorder would hand to
``cv2.VideoWriter`` (``cv2.cvtColor(raw, COLOR_BAYER_RG2RGB)``):

* per-frame PSNR (mean and min) and min luma SSIM of the cv2-decoded video,
* the same for the **mp4v baseline** written by ``cv2.VideoWriter`` exactly as
  the Python recorder does today, and for the lossless 4:2:0 round trip (the
  ceiling any 4:2:0 codec can reach on this content),
* bytes per frame (``disk.bytes_per_frame_estimate``, packet-ring sizing),
* an indicative single-lane encode rate (the capacity figures are G1x's).

Candidates: libx265 and libx264 ``ultrafast``/``superfast`` over a CRF ladder
and mpeg4 over ``q:v``.  NVENC presets are recorded as ``pending EXT-4``.

Content sets:

* ``synthetic``: the gates' generated Bayer bank (scene + modelled sensor noise);
* ``synthspin``: the frames a ``SynthSpin`` camera delivers, i.e. the content
  of the S12 soak (``topology_bench bank``; only with the Rust writer binary);
* ``corpus``: real 2048x1536 Bayer frames from ``--corpus-dir`` (PHI, never
  committed; default ``/data/rust-acq-test/wp30_debayer_real/real``).  They are
  unrelated single frames, so the clip is a scene cut on every frame: fidelity
  is representative, its bitrate is an upper bound, not a recording's bitrate.

Writers (``--writer``):

* ``ffmpeg``: the ffmpeg CLI with the section 6.4 contract options, fed the
  reference 4:2:0 conversion (as in G1x/G3);
* ``rust``: the recorder's own lane sink (``topology_bench encode``: its
  demosaic + CSC, its encoder options, its Matroska muxer), fed the raw Bayer
  frames.  This is the shipping encode path.
* ``both`` (default when the binary is found): every candidate with both.

**No selection is made.**  The quality settings of production are an owner
decision that is still open, so this gate only produces the sweep table: every
candidate with its measurements and whether it meets each section 6.5
threshold.  ``candidates_meeting_thresholds`` lists the rows that meet them on
every content set, as a fact about the table, not as a choice.

Bank validity (plan Q42): S12 is only valid if the soak content codes within
2x of the corpus.  The corpus has no sequence, so the comparison that can be
made is on intra-coded frames (every frame a key frame): ``bank_validity``
reports bytes per intra frame of each synthetic set against the corpus.
That corpus is frames decoded from mp4v recordings and re-mosaiced, not raw
sensor frames, so the intra comparison alone is weak.  ``--bank-validity-only``
therefore adds the one inter-frame comparison real data allows
(``mp4v_vs_recordings``): the SynthSpin frames written the way the Python
recorder writes them (``cv2.VideoWriter`` ``mp4v``), in bytes per frame, against
the file size per frame of real 2048x1536 production recordings under
``--recordings-dir`` (only file sizes and container headers are read).  The
S12 bank follows this comparison; where the two disagree, this one decides,
because it compares sequences with sequences.

PSNR references use the installed cv2, so results are provisional until D11
(production package versions) is provided.

Results: ``results/g2.json`` and, with ``--table``, the same table as
Markdown.  Temp media goes under ``/data/rust-acq-test`` and is deleted.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gatelib as gl  # noqa: E402

RUST_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RUST_ROOT / "tools" / "equiv"))

FPS = gl.FPS_29_08
DEFAULT_CORPUS = gl.TEST_DATA_ROOT / "wp30_debayer_real" / "real"

#: Section 6.5 item 4 thresholds (the same constants video_equiv.py enforces).
PSNR_MEAN_MIN = 38.0
PSNR_MIN_MIN = 34.0
SSIM_MIN = 0.97
PSNR_VS_MP4V_MARGIN = 0.5

PRESET_ORDER = ("ultrafast", "superfast")
SWEEP: Dict[str, Dict[str, Any]] = {
    "h265": {"presets": PRESET_ORDER, "values": (16, 18, 20, 22, 24, 26, 28), "knob": "crf"},
    "h264": {"presets": PRESET_ORDER, "values": (16, 18, 20, 23, 26, 28), "knob": "crf"},
    "mp4v": {"presets": ("-",), "values": (2, 3, 4, 5, 7), "knob": "q:v"},
}


#: The Rust writer: ``topology_bench`` (``harness/topology_bench.rs``, built with
#: ``cargo build --release -p acquisition-core --features ffmpeg-nvenc --bin topology_bench``).
WRITER_BIN_ENV = "MCT_TOPOLOGY_BENCH"
#: Settings whose intra-only size is compared between content sets (the plan's start values).
INTRA_PROBES = (("h265", "ultrafast", 24), ("h264", "ultrafast", 28))
BANK_VALIDITY_LIMIT = 2.0


def find_writer_bin(explicit: Optional[str] = None) -> Optional[Path]:
    """The ``topology_bench`` binary: ``--writer-bin``, ``$MCT_TOPOLOGY_BENCH``, then the usual target dirs."""
    candidates = [explicit, os.environ.get(WRITER_BIN_ENV)]
    target = os.environ.get("CARGO_TARGET_DIR")
    candidates += [f"{target}/release/topology_bench" if target else None,
                   str(RUST_ROOT / "target" / "release" / "topology_bench"),
                   "/workspaces/mct-target-pass2-S-bench/release/topology_bench"]
    for c in candidates:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return Path(c)
    return None


def rust_quality_args(codec: str, preset: str, value: Any) -> List[str]:
    """``topology_bench`` options for one candidate."""
    if codec == "h265":
        return ["--x265-preset", preset, "--x265-crf", str(value)]
    if codec == "h264":
        return ["--x264-preset", preset, "--x264-crf", str(value)]
    return ["--mpeg4-q", str(value)]


def encode_rust(writer_bin: Path, raw: Path, width: int, height: int, codec: str, preset: str, value: Any,
                out_base: Path, pixel_format: str = "BayerRG8", placeholders: str = "",
                extra: Sequence[str] = ()) -> Tuple[Path, float]:
    """Encode a raw frame file with the recorder's lane sink; returns ``(mkv, seconds)``."""
    argv = [str(writer_bin), "encode", "--codec", codec, "--input", str(raw), "--output-base", str(out_base),
            "--width", str(width), "--height", str(height), "--pixel-format", pixel_format,
            *rust_quality_args(codec, preset, value), *extra]
    if placeholders:
        argv += ["--placeholders", placeholders]
    env = dict(os.environ, MCT_NO_HW="1")
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=600, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"topology_bench encode failed ({proc.returncode}): {proc.stderr.strip()[-400:]}")
    info = json.loads(proc.stdout.strip().splitlines()[-1])
    if len(info["files"]) != 1:
        raise RuntimeError(f"expected one file, got {info['files']}")
    return Path(info["files"][0]), float(info["seconds"])


def export_synthspin(writer_bin: Path, work: Path, frames: int,
                     gain_db: Optional[float] = None) -> Tuple[List[Any], Dict[str, Any]]:
    """The first ``frames`` frames a SynthSpin camera delivers (the S12 content).

    ``gain_db`` replaces the noise model's assumed sensor gain (``topology_bench --bank-gain-db``).
    """
    import numpy as np

    path = work / "synthspin.bayer"
    gain = [] if gain_db is None else ["--bank-gain-db", f"{gain_db:g}"]
    proc = subprocess.run([str(writer_bin), "bank", "--output", str(path), "--frames", str(frames), *gain],
                          capture_output=True, text=True, timeout=300, env=dict(os.environ, MCT_NO_HW="1"))
    if proc.returncode != 0:
        raise RuntimeError(f"topology_bench bank failed ({proc.returncode}): {proc.stderr.strip()[-400:]}")
    meta = json.loads(proc.stdout.strip().splitlines()[-1])
    data = np.fromfile(path, dtype=np.uint8).reshape(frames, meta["height"], meta["width"])
    path.unlink(missing_ok=True)
    meta.pop("output", None)
    return list(data), {"kind": "SynthSpin bank (the S12 soak content)", **meta}


def metrics_module() -> Any:
    """``tools/equiv/video_equiv.py``: one definition of PSNR, SSIM and luma."""
    import video_equiv  # type: ignore

    return video_equiv


def encoder_args(codec: str, preset: str, value: float) -> List[str]:
    """ffmpeg output options of one candidate under the section 6.4 contract."""
    if codec == "mp4v":
        gop = str(int(round(float(FPS))))
        return ["-c:v", "mpeg4", "-q:v", str(value), "-pix_fmt", "yuv420p", "-g", gop, "-bf", "0", *gl.VUI_ARGS]
    return gl.cpu_encoder_args(codec, preset, value, FPS)


def encode_i420(i420: Path, width: int, height: int, args: Sequence[str], out: Path,
                force_key_expr: Optional[str] = None) -> float:
    """Encode a raw I420 file to ``out`` (Matroska); returns the wall seconds."""
    extra = ["-force_key_frames", force_key_expr] if force_key_expr else []
    argv = [gl.FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo",
            "-pix_fmt", "yuv420p", "-video_size", f"{width}x{height}",
            "-framerate", f"{FPS.numerator}/{FPS.denominator}", "-i", str(i420), "-an", *args, *extra, str(out)]
    t0 = time.monotonic()
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.strip()[-400:]}")
    return time.monotonic() - t0


def write_mp4v_baseline(frames: Sequence[Any], path: Path, color: bool = True) -> None:
    """Write frames as the Python recorder does (``fra:544-560``): cv2 ``mp4v``."""
    import cv2

    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(FPS), (w, h), isColor=color)
    if not writer.isOpened():
        raise RuntimeError(f"cv2.VideoWriter could not open {path}")
    try:
        for f in frames:
            writer.write(f)
    finally:
        writer.release()


def quality(decoded: Sequence[Any], reference: Sequence[Any]) -> Dict[str, Any]:
    """PSNR/SSIM of decoded BGR frames against the reference BGR frames."""
    ve = metrics_module()
    if len(decoded) != len(reference):
        return {"error": f"decoded {len(decoded)} frames, expected {len(reference)}"}
    psnrs = [ve.psnr(d, r) for d, r in zip(decoded, reference)]
    ssims = [ve.ssim(ve.luma(d), ve.luma(r)) for d, r in zip(decoded, reference)]
    return {"psnr_mean_db": round(sum(psnrs) / len(psnrs), 3), "psnr_min_db": round(min(psnrs), 3),
            "ssim_min": round(min(ssims), 5), "frames": len(psnrs)}


def load_content(name: str, work: Path, frames: int, corpus_dir: Path) -> Optional[Tuple[List[Any], Dict[str, Any]]]:
    """Return ``(raw Bayer frames, description)`` of a content set, or None if absent."""
    import numpy as np

    if name == "synthetic":
        bank = gl.build_bank(work / "bank", frames=max(frames, 16))
        raw = list(np.load(bank.bayer)[:frames])
        for p in (bank.real, bank.black, bank.mixed):
            p.unlink(missing_ok=True)
        return raw, {"kind": "generated bank", **bank.meta}
    files = sorted(corpus_dir.glob(f"*_{gl.WIDTH}x{gl.HEIGHT}.bayer.npy"))[:frames] if corpus_dir.is_dir() else []
    if not files:
        return None
    raw = [np.load(f) for f in files]
    return raw, {"kind": "corpus-derived real frames (PHI, not committed); unrelated single frames, "
                         "so every frame is a scene cut and bytes/frame is an upper bound",
                 "frames": len(raw), "source_dir": str(corpus_dir)}


def intra_only_sizes(name: str, i420: Path, w: int, h: int, frames: int, work: Path) -> Dict[str, Any]:
    """Bytes per frame with every frame a key frame, at the plan's start settings (bank validity)."""
    out: Dict[str, Any] = {}
    for codec, preset, value in INTRA_PROBES:
        mkv = work / f"{name}.{codec}.intra.mkv"
        try:
            encode_i420(i420, w, h, encoder_args(codec, preset, value), mkv, force_key_expr="expr:1")
            out[f"{codec} {preset} {SWEEP[codec]['knob']}={value}"] = round(mkv.stat().st_size / frames)
        except Exception as exc:
            out[f"{codec} {preset} {value}"] = f"error: {exc}"
        finally:
            mkv.unlink(missing_ok=True)
    return out


def intra_only_content(name: str, raw: Sequence[Any], work: Path) -> Dict[str, Any]:
    """The bank-validity measurement alone for one content set (no quality sweep)."""
    h, w = raw[0].shape[:2]
    i420 = work / f"{name}.i420"
    with open(i420, "wb") as f:
        for r in raw:
            f.write(gl.bgr_to_i420(gl.demosaic_bgr(r)).tobytes())
    try:
        return {"frames": len(raw), "width": w, "height": h,
                "intra_only_bytes_per_frame": intra_only_sizes(name, i420, w, h, len(raw), work)}
    finally:
        i420.unlink(missing_ok=True)


def real_recording_sizes(root: Path, limit: int) -> Dict[str, Any]:
    """Bytes per frame of real mp4v recordings under ``root`` (file size / container frame count).

    Reads file sizes and container headers only; no frame is decoded and no name is reported.
    """
    import cv2

    skip = ("rust-acq-test", "rust_acq_tests")
    files = sorted(p for p in root.glob("*/*/*.mp4") if not any(part in skip for part in p.parts))
    if not files:
        return {"status": "absent", "note": f"no */*/*.mp4 under {root}"}
    step = max(1, len(files) // max(1, limit))
    sizes: List[float] = []
    for path in files[::step]:
        if len(sizes) >= limit:
            break
        cap = cv2.VideoCapture(str(path))
        try:
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            cap.release()
        if (w, h) == (gl.WIDTH, gl.HEIGHT) and n >= 30:
            sizes.append(path.stat().st_size / n)
    if not sizes:
        return {"status": "absent", "note": f"no {gl.WIDTH}x{gl.HEIGHT} recording under {root}"}
    sizes.sort()

    def pct(p: float) -> int:
        return round(sizes[min(len(sizes) - 1, int(p * (len(sizes) - 1) + 0.5))])

    return {"status": "measured", "root": str(root), "videos_found": len(files), "videos_measured": len(sizes),
            "bytes_per_frame": {"min": round(sizes[0]), "p25": pct(0.25), "median": pct(0.5), "p75": pct(0.75),
                                "max": round(sizes[-1])}}


def mp4v_sequence_bytes_per_frame(raw: Sequence[Any], work: Path, name: str) -> int:
    """Bytes per frame of the frames written as the Python recorder writes them (cv2 mp4v, colour)."""
    path = work / f"{name}.seq.mp4"
    try:
        write_mp4v_baseline([gl.demosaic_bgr(r) for r in raw], path)
        return round(path.stat().st_size / len(raw))
    finally:
        path.unlink(missing_ok=True)


def mp4v_validity(recordings: Dict[str, Any], sets: Dict[str, int], frames: int) -> Dict[str, Any]:
    """Plan Q42 on sequences: each SynthSpin bank's mp4v bytes/frame against real recordings' median."""
    out: Dict[str, Any] = {
        "basis": "bytes per frame of a cv2.VideoWriter mp4v file (the Python recorder's own path): "
                 f"{frames} consecutive SynthSpin frames of camera 0 against whole real recordings",
        "limit": BANK_VALIDITY_LIMIT, "recordings": recordings, "sets": {},
        "caveats": ["D11 absent: written with the installed cv2, not production's",
                    "real recordings differ in scene, lighting, gain and length; the median is the reference"],
    }
    if recordings.get("status") != "measured":
        return out
    q = recordings["bytes_per_frame"]
    for name, size in sets.items():
        ratio = size / q["median"]
        out["sets"][name] = {"bytes_per_frame": size, "set_over_recordings_median": round(ratio, 2),
                             "within_2x": max(ratio, 1 / ratio) <= BANK_VALIDITY_LIMIT,
                             "within_recordings_range": q["min"] <= size <= q["max"]}
    return out


def run_bank_validity(args: argparse.Namespace, writer_bin: Optional[Path]) -> int:
    """``--bank-validity-only``: plan Q42 for every synthetic set, including SynthSpin at other gains."""
    gains = [float(t) for t in (args.synthspin_gain_db or "").split(",") if t]
    content: Dict[str, Dict[str, Any]] = {}
    sources: Dict[str, Any] = {}
    mp4v_sets: Dict[str, int] = {}
    recordings = real_recording_sizes(args.recordings_dir, args.recordings_limit)
    print(f"[recordings] {recordings}", flush=True)
    with gl.scratch_dir("g2bank", args.work_base) as work:
        names: List[Tuple[str, Optional[float]]] = [("synthetic", None), ("synthspin", None)]
        names += [(f"synthspin_gain{g:g}dB", g) for g in gains] + [("corpus", None)]
        for name, gain in names:
            if name.startswith("synthspin"):
                if writer_bin is None:
                    sources[name] = {"status": "absent", "note": "needs the topology_bench binary"}
                    continue
                loaded: Optional[Tuple[List[Any], Dict[str, Any]]] = export_synthspin(
                    writer_bin, work, max(args.frames, args.mp4v_frames), gain)
            else:
                loaded = load_content(name, work, args.frames, args.corpus_dir)
            if loaded is None:
                sources[name] = {"status": "absent"}
                continue
            raw, sources[name] = loaded
            if name.startswith("synthspin"):
                mp4v_sets[name] = mp4v_sequence_bytes_per_frame(raw[:args.mp4v_frames], work, name)
                print(f"[{name}] mp4v sequence: {mp4v_sets[name]} B/frame", flush=True)
            content[name] = intra_only_content(name, raw[:args.frames], work)
            print(f"[{name}] {content[name]['intra_only_bytes_per_frame']}", flush=True)
            del raw
    validity = bank_validity(content)
    validity["mp4v_vs_recordings"] = mp4v_validity(recordings, mp4v_sets, args.mp4v_frames)
    validity["deciding_basis"] = ("mp4v_vs_recordings when measured: it compares sequences with sequences; the "
                                  "intra basis compares key frames with frames that were decoded from mp4v "
                                  "recordings and re-mosaiced, not raw sensor frames")
    complete = "corpus" in content and recordings.get("status") == "measured"
    name = args.result_name if args.result_name != "g2" else "g2_bank_validity"
    path = gl.write_result(name, {
        "gate": "G2 bank validity (plan Q42)", "generated": gl.utc_now(), "env": gl.env_info(),
        "sources": sources, "bank_validity": validity, "status": "measured" if complete else "incomplete",
        "note": "the corpus is single unrelated frames decoded from mp4v recordings, so only key-frame sizes can "
                "be compared with it; mp4v_vs_recordings compares sequences; the gain of the SynthSpin noise "
                "model is an assumption either way",
    })
    print(f"bank validity: {json.dumps(validity)}\nresult: {path}")
    return gl.EXIT_PASS if complete else gl.EXIT_FAIL


def sweep_content(name: str, raw: Sequence[Any], work: Path, codecs: Sequence[str],
                  writers: Sequence[str] = ("ffmpeg",), writer_bin: Optional[Path] = None) -> Dict[str, Any]:
    """Run every candidate on one content set, with every writer."""
    import cv2
    import numpy as np

    ve = metrics_module()
    h, w = raw[0].shape
    ref = [gl.demosaic_bgr(r) for r in raw]
    i420 = work / f"{name}.i420"
    with open(i420, "wb") as f:
        for b in ref:
            f.write(gl.bgr_to_i420(b).tobytes())
    ceiling = quality([cv2.cvtColor(gl.bgr_to_i420(b), cv2.COLOR_YUV2BGR_I420) for b in ref], ref)
    base_path = work / f"{name}.mp4v.mp4"
    write_mp4v_baseline(ref, base_path)
    baseline = quality(ve._load_frames(base_path), ref)
    baseline["bytes_per_frame"] = round(base_path.stat().st_size / len(ref))
    out: Dict[str, Any] = {"frames": len(ref), "width": w, "height": h, "yuv420_ceiling": ceiling,
                           "mp4v_cv2_baseline": baseline, "candidates": []}
    print(f"[{name}] 4:2:0 ceiling {ceiling['psnr_mean_db']} dB; cv2 mp4v baseline {baseline['psnr_mean_db']} dB, "
          f"{baseline['bytes_per_frame']} B/frame", flush=True)
    bayer = work / f"{name}.bayer"
    if "rust" in writers:
        np.stack(raw).astype(np.uint8).tofile(bayer)
    out["intra_only_bytes_per_frame"] = intra_only_sizes(name, i420, w, h, len(ref), work)
    for codec, writer in [(c, wr) for c in codecs for wr in writers]:
        spec = SWEEP[codec]
        for preset in spec["presets"]:
            for value in spec["values"]:
                mkv = work / f"{name}.{codec}.{preset}.{value}.mkv"
                row: Dict[str, Any] = {"codec": codec, "writer": writer, "preset": preset, spec["knob"]: value}
                try:
                    if writer == "rust":
                        assert writer_bin is not None
                        mkv, secs = encode_rust(writer_bin, bayer, w, h, codec, preset, value,
                                                work / f"{name}.{codec}.{preset}.{value}.rust")
                    else:
                        secs = encode_i420(i420, w, h, encoder_args(codec, preset, value), mkv)
                    row.update(quality(ve._load_frames(mkv), ref))
                    row["bytes_per_frame"] = round(mkv.stat().st_size / len(ref))
                    row["encode_fps_indicative"] = round(len(ref) / secs, 1)
                except Exception as exc:  # recorded, the candidate simply does not qualify
                    row["error"] = str(exc)
                finally:
                    mkv.unlink(missing_ok=True)
                row["meets_mp4v_relative"] = bool(
                    "error" not in row
                    and row["psnr_mean_db"] >= baseline["psnr_mean_db"] - PSNR_VS_MP4V_MARGIN)
                row["meets_thresholds"] = bool(
                    "error" not in row
                    and row["psnr_mean_db"] >= PSNR_MEAN_MIN and row["psnr_min_db"] >= PSNR_MIN_MIN
                    and row["ssim_min"] >= SSIM_MIN
                    and row["psnr_mean_db"] >= baseline["psnr_mean_db"] - PSNR_VS_MP4V_MARGIN)
                out["candidates"].append(row)
                print(f"[{name}] {codec:5s} {writer:6s} {preset:9s} {spec['knob']}={value:<3} "
                      + (f"PSNR {row['psnr_mean_db']:.2f}/{row['psnr_min_db']:.2f} dB SSIM {row['ssim_min']:.4f} "
                         f"{row['bytes_per_frame']:>7} B/frame {'ok' if row['meets_thresholds'] else 'BELOW'}"
                         if "error" not in row else f"ERROR {row['error']}"), flush=True)
    i420.unlink(missing_ok=True)
    base_path.unlink(missing_ok=True)
    bayer.unlink(missing_ok=True)
    return out


def meeting_thresholds(content: Dict[str, Dict[str, Any]], codecs: Sequence[str],
                       key: str = "meets_thresholds") -> Dict[str, List[Dict[str, Any]]]:
    """Per codec, the candidates whose row has ``key`` true on every content set (a fact, not a selection)."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for codec in codecs:
        knob = SWEEP[codec]["knob"]
        seen: Dict[Tuple[str, str, Any], List[bool]] = {}
        for res in content.values():
            for c in res["candidates"]:
                if c["codec"] == codec:
                    seen.setdefault((c.get("writer", "ffmpeg"), c["preset"], c[knob]), []).append(bool(c.get(key)))
        out[codec] = [{"writer": wr, "preset": preset, knob: value}
                      for (wr, preset, value), flags in seen.items()
                      if len(flags) == len(content) and all(flags)]
    return out


def bank_validity(content: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Plan Q42: does each synthetic set code within 2x of the corpus?  Intra frames only (see module doc)."""
    if "corpus" not in content:
        return {"status": "corpus absent"}
    corpus = content["corpus"]["intra_only_bytes_per_frame"]
    out: Dict[str, Any] = {"basis": "bytes per intra-coded frame (every frame a key frame), ffmpeg CLI",
                           "limit": BANK_VALIDITY_LIMIT, "corpus": corpus, "sets": {}}
    for name, res in content.items():
        if name == "corpus":
            continue
        ratios = {}
        for key, size in res["intra_only_bytes_per_frame"].items():
            ref = corpus.get(key)
            if isinstance(size, (int, float)) and isinstance(ref, (int, float)) and size > 0 and ref > 0:
                ratios[key] = {"bytes_per_frame": size, "corpus_over_set": round(ref / size, 2),
                               "within_2x": max(ref / size, size / ref) <= BANK_VALIDITY_LIMIT}
        out["sets"][name] = ratios
    return out


def markdown_table(content: Dict[str, Dict[str, Any]], validity: Dict[str, Any]) -> str:
    """The sweep as Markdown: one table per content set."""
    lines = ["# G2 sweep table", "",
             "No selection is made here: the production quality settings are an owner decision.",
             f"Thresholds (plan 6.5): mean PSNR >= {PSNR_MEAN_MIN} dB, min PSNR >= {PSNR_MIN_MIN} dB, "
             f"min SSIM >= {SSIM_MIN}, mean PSNR >= mp4v - {PSNR_VS_MP4V_MARGIN} dB.", ""]
    for name, res in content.items():
        base, ceil = res["mp4v_cv2_baseline"], res["yuv420_ceiling"]
        lines += [f"## {name} ({res['frames']} frames, {res['width']}x{res['height']})", "",
                  f"4:2:0 ceiling: {ceil['psnr_mean_db']} dB. Today's cv2 mp4v file: {base['psnr_mean_db']} dB mean, "
                  f"{base['psnr_min_db']} dB min, SSIM {base['ssim_min']}, {base['bytes_per_frame']} B/frame.", "",
                  "| codec | writer | preset | quality | PSNR mean | PSNR min | SSIM min | B/frame | fps (1 lane) "
                  "| abs. thresholds | >= mp4v - 0.5 dB |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in res["candidates"]:
            knob = SWEEP[c["codec"]]["knob"]
            if "error" in c:
                lines.append(f"| {c['codec']} | {c.get('writer', 'ffmpeg')} | {c['preset']} | {knob}={c[knob]} "
                             f"| error: {c['error'][:60]} | | | | | | |")
                continue
            lines.append(f"| {c['codec']} | {c.get('writer', 'ffmpeg')} | {c['preset']} | {knob}={c[knob]} "
                         f"| {c['psnr_mean_db']:.2f} | {c['psnr_min_db']:.2f} | {c['ssim_min']:.4f} "
                         f"| {c['bytes_per_frame']} | {c['encode_fps_indicative']} "
                         f"| {'yes' if c['meets_absolute'] else 'no'} | {'yes' if c['meets_mp4v_relative'] else 'no'} |")
        lines.append("")
    lines += ["## Bank validity (plan Q42)", "", "```json", json.dumps(validity, indent=1), "```", ""]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--frames", type=int, default=16, help="frames per content set (default 16)")
    ap.add_argument("--codecs", default="h265,h264,mp4v")
    ap.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--work-base", help="temp directory base (under /data/rust-acq-test or a temp dir)")
    ap.add_argument("--result-name", default="g2")
    ap.add_argument("--writer", choices=("ffmpeg", "rust", "both", "auto"), default="auto",
                    help="auto: both when the topology_bench binary is found, else ffmpeg")
    ap.add_argument("--writer-bin", help=f"topology_bench binary (default: ${WRITER_BIN_ENV} or the target dir)")
    ap.add_argument("--table", type=Path, help="also write the sweep as Markdown here")
    ap.add_argument("--bank-validity-only", action="store_true",
                    help="measure only the key-frame size of each content set (plan Q42); writes g2_bank_validity")
    ap.add_argument("--synthspin-gain-db", help="with --bank-validity-only: also SynthSpin banks at these "
                                                "sensor gains, comma separated (topology_bench --bank-gain-db)")
    ap.add_argument("--recordings-dir", type=Path, default=Path("/data"),
                    help="with --bank-validity-only: real mp4v recordings (<dir>/*/*/*.mp4; sizes and headers only)")
    ap.add_argument("--recordings-limit", type=int, default=80, help="real recordings to measure (default 80)")
    ap.add_argument("--mp4v-frames", type=int, default=96,
                    help="with --bank-validity-only: SynthSpin frames in the mp4v sequence comparison (default 96)")
    args = ap.parse_args(argv)
    codecs = [c for c in args.codecs.split(",") if c]
    if any(c not in SWEEP for c in codecs) or not 2 <= args.frames <= 16:
        ap.error("--codecs must be from h265,h264,mp4v and --frames within 2..16")
    writer_bin = find_writer_bin(args.writer_bin)
    if args.writer in ("rust", "both") and writer_bin is None:
        ap.error("the topology_bench binary was not found; build it or pass --writer-bin")
    writers = {"ffmpeg": ["ffmpeg"], "rust": ["rust"], "both": ["ffmpeg", "rust"],
               "auto": ["ffmpeg", "rust"] if writer_bin else ["ffmpeg"]}[args.writer]
    gl.enforce_guards()
    if args.bank_validity_only:
        return run_bank_validity(args, writer_bin)
    if args.synthspin_gain_db:
        ap.error("--synthspin-gain-db needs --bank-validity-only")

    content: Dict[str, Dict[str, Any]] = {}
    sources: Dict[str, Any] = {}
    with gl.scratch_dir("g2", args.work_base) as work:
        for name in ("synthetic", "synthspin", "corpus"):
            if name == "synthspin":
                if writer_bin is None:
                    sources[name] = {"status": "absent", "note": "needs the topology_bench binary"}
                    continue
                loaded: Optional[Tuple[List[Any], Dict[str, Any]]] = export_synthspin(writer_bin, work, args.frames)
            else:
                loaded = load_content(name, work, args.frames, args.corpus_dir)
            if loaded is None:
                sources[name] = {"status": "absent", "note": f"no 2048x1536 frames under {args.corpus_dir}"}
                print(f"[{name}] absent: skipped", flush=True)
                continue
            raw, sources[name] = loaded
            content[name] = sweep_content(name, raw, work, codecs, writers, writer_bin)
    for res in content.values():
        for c in res["candidates"]:
            # The absolute limits alone, next to the combined flag and the mp4v-relative flag.
            c["meets_absolute"] = bool("error" not in c and c["psnr_mean_db"] >= PSNR_MEAN_MIN
                                       and c["psnr_min_db"] >= PSNR_MIN_MIN and c["ssim_min"] >= SSIM_MIN)
    # A noisy set on which even today's mp4v file and the lossless 4:2:0 round trip miss the
    # absolute thresholds: no codec setting can meet them there.  Recorded for the owner's decision.
    unattainable = [n for n, res in content.items()
                    if (res["mp4v_cv2_baseline"]["psnr_mean_db"] < PSNR_MEAN_MIN
                        or res["mp4v_cv2_baseline"]["ssim_min"] < SSIM_MIN)
                    and not any(c["meets_thresholds"] for c in res["candidates"])]
    validity = bank_validity(content)
    errors = [c for res in content.values() for c in res["candidates"] if "error" in c]
    complete = "corpus" in content and not errors
    payload = {
        "gate": "G2", "generated": gl.utc_now(), "env": gl.env_info(),
        "provisional": True,
        "provisional_reasons": [
            "D11 absent: the PSNR reference and the mp4v baseline use the installed cv2, not production's",
            "the synthetic banks' noise level is assumed; the corpus set is single unrelated frames",
        ] + ([] if "rust" in writers else ["encoder is the ffmpeg CLI only: the Rust writer binary was not found"]),
        "writers": writers, "writer_bin": str(writer_bin) if writer_bin else None,
        "thresholds": {"psnr_mean_db": PSNR_MEAN_MIN, "psnr_min_db": PSNR_MIN_MIN, "ssim_min": SSIM_MIN,
                       "psnr_vs_mp4v_margin_db": PSNR_VS_MP4V_MARGIN},
        "sources": sources, "content": content,
        "selection": None,
        "selection_note": "not made: the production quality settings are an owner decision (pending). "
                          "This result is the sweep table only.",
        "candidates_meeting_thresholds": meeting_thresholds(content, codecs),
        "candidates_meeting_mp4v_relative_rule": meeting_thresholds(content, codecs, "meets_mp4v_relative"),
        "absolute_thresholds_unattainable_on": unattainable,
        "bank_validity": validity,
        "nvenc": {"status": "pending EXT-4", "note": "hevc_nvenc/h264_nvenc presets and cq are not swept: "
                  "libnvidia-encode is not available in this container"},
        "status": "measured" if complete else "incomplete",
    }
    path = gl.write_result(args.result_name, payload)
    table = markdown_table(content, validity)
    if args.table:
        out = gl.checked_workdir(args.table.parent) / args.table.name
        out.write_text(table, encoding="utf-8")
        print(f"table: {out}")
    print(f"absolute thresholds unattainable on: {unattainable}\nbank validity: {json.dumps(validity)}\n"
          f"no selection made (owner decision pending)\nresult: {path} ({payload['status']}; "
          f"{len(errors)} candidate errors)")
    return gl.EXIT_PASS if complete else gl.EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
