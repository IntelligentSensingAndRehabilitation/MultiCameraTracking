#!/usr/bin/env python3
"""Offline encode comparison (plan B4 / section 6.5 item 4, work package WP33).

Encodes the same raw frames two ways and runs the section 6.5 fidelity checker
(``tools/equiv/video_equiv.py`` ``check_fidelity``, the single definition of
the rules) on the result:

* **new path**, with one or both writers (``--writer``):

  * ``rust``: the raw frames through the recorder's own lane sink
    (``topology_bench encode``: its demosaic + CSC or Mono LUT, its encoder
    options, its placeholder frames, its Matroska muxer) -> ``.mkv``.  This is
    the shipping encode path;
  * ``ffmpeg``: raw -> the reference conversion (``cv2.cvtColor`` demosaic and
    BT.601 limited-range 4:2:0, or the committed Mono LUT) -> the ffmpeg CLI
    with the section 6.4 contract options -> ``.mkv`` (a cross-check);
* **today's path**: the same frames through ``cv2.VideoWriter`` ``mp4v``,
  exactly as the Python recorder writes them (``fra:544-560``).

Cases, per codec:

``synthetic``  generated Bayer bank with a run of black placeholders in the
               middle and a pure-red RGGB patch: PSNR/SSIM, >= mp4v - 0.5 dB,
               alignment, placeholders black (max pixel <= 3), colour identity.
               The Rust writer codes the placeholders itself.  With the ffmpeg
               CLI the first placeholder is forced intra, as the Rust writer
               does (WP31); the max pixel without that is recorded for
               information.
``corpus``     real 2048x1536 Bayer frames (PHI, read from ``--corpus-dir``,
               never committed): PSNR/SSIM, >= mp4v - 0.5 dB, alignment.
``mono_ramp``, ``mono_random``
               a Mono8 0..255 gradient ramp, and smooth random Mono8 frames,
               through the Mono LUT: decoded Y within +-2 of the mp4v file's
               Y (mean abs <= 1).  The ramp isolates the range mapping; on
               the random frames the +-2 bound also measures coding loss.

Encoder settings: the plan's section 6.4 start values (the Rust writer's
defaults) unless ``--settings`` overrides them.  Gate G2 no longer selects
settings (the production quality is an owner decision that is still open).

Limits: NVENC is ``pending EXT-4``; references use the installed cv2
(provisional until D11).  The thresholds are the plan's and are not relaxed
here: cases that need an owner ruling (noisy synthetic content, the Mono
rules) fail until it is given.

Exit status 0 when every rule of every case passes, 1 otherwise.  Temp media
goes under ``/data/rust-acq-test`` (or ``--work-base``) and is deleted.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

RUST_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RUST_ROOT / "gates"))
sys.path.insert(0, str(RUST_ROOT / "tools" / "equiv"))
import gatelib as gl  # noqa: E402
import g2_quality_sweep as g2  # noqa: E402

MONO_LUT = RUST_ROOT / "fixtures" / "debayer" / "mono_lut.npy"
#: Start settings of plan section 6.4, used when no G2 result is available.
FALLBACK_SETTINGS = {"h265": ("ultrafast", 24), "h264": ("ultrafast", 28), "mp4v": ("-", 5)}
RED_PATCH = (512, 512, 128, 128)  # x, y, w, h (even origin: RGGB phase preserved)
PLACEHOLDERS = (5, 6, 7)


def parse_settings(text: Optional[str]) -> Dict[str, Any]:
    """``--settings h265=ultrafast:24,h264=ultrafast:28,mp4v=-:5`` over the plan's start values."""
    out: Dict[str, Any] = dict(FALLBACK_SETTINGS)
    source = "plan section 6.4 start values (the Rust writer's defaults)"
    for item in (text or "").split(","):
        if not item:
            continue
        codec, _, rest = item.partition("=")
        preset, _, value = rest.partition(":")
        if codec not in g2.SWEEP or not value:
            raise ValueError(f"--settings: {item!r} is not codec=preset:value")
        out[codec] = (preset or "-", float(value) if "." in value else int(value))
        source = "--settings"
    return {"settings": out, "source": source}


def report_dict(report: Any) -> Dict[str, Any]:
    """Flatten a tools/equiv Report into JSON."""
    failures = [{"rule": f.rule, "message": f.message} for f in report.failures]
    notes = [{"rule": f.rule, "message": f.message} for f in report.findings if f.level != "fail"]
    return {"ok": report.ok, "rules_run": list(report.checked), "failures": failures, "notes": notes}


def red_patch_raw(raw: Any) -> Any:
    """Paint a pure-red RGGB patch (R photosites high, G and B low) into a Bayer frame."""
    x, y, w, h = RED_PATCH
    out = raw.copy()
    out[y:y + h, x:x + w] = 8
    out[y:y + h:2, x:x + w:2] = 230
    return out


def case_colour(name: str, raw: Sequence[Any], work: Path, codec: str, preset: str, value: Any,
                placeholders: Sequence[int] = (), red: bool = False, writer: str = "ffmpeg",
                writer_bin: Optional[Path] = None) -> Dict[str, Any]:
    """One Bayer case: build both files, run the fidelity checker."""
    import numpy as np
    import video_equiv as ve  # type: ignore

    frames = [red_patch_raw(r) if red else r for r in raw]
    ref = [gl.demosaic_bgr(r) for r in frames]
    for k in placeholders:
        ref[k] = np.zeros_like(ref[k])  # a placeholder is a zero frame after demosaic
    h, w = ref[0].shape[:2]
    stem = work / f"{name}.{codec}.{writer}"
    i420, ref_npy, mkv, base, bayer = (stem.with_suffix(s) for s in (".i420", ".ref.npy", ".mkv", ".mp4v.mp4", ".bayer"))
    np.save(ref_npy, np.stack(ref))
    g2.write_mp4v_baseline(ref, base)
    info: Dict[str, Any] = {"case": name, "codec": codec, "writer": writer, "preset": preset, "quality": value,
                            "frames": len(ref)}
    if writer == "rust":
        # The raw frames without the placeholder positions; the writer inserts its own black frames
        # there (a contiguous run), as the recorder does for a frame-id gap.
        assert writer_bin is not None
        ph = sorted(placeholders)
        assert ph == list(range(ph[0], ph[0] + len(ph))) if ph else True, "placeholders must be one run"
        np.stack([f for k, f in enumerate(frames) if k not in ph]).astype(np.uint8).tofile(bayer)
        mkv, _ = g2.encode_rust(writer_bin, bayer, w, h, codec, preset, value, stem,
                                placeholders=f"{ph[0]}:{len(ph)}" if ph else "")
    else:
        with open(i420, "wb") as f:
            for b in ref:
                f.write(gl.bgr_to_i420(b).tobytes())
        args = g2.encoder_args(codec, preset, value)
        if placeholders:
            g2.encode_i420(i420, w, h, args, mkv)
            plain = ve._load_frames(mkv)
            info["placeholder_max_pixel_without_intra"] = max(int(plain[k].max()) for k in placeholders)
        g2.encode_i420(i420, w, h, args, mkv,
                       force_key_expr=f"expr:eq(n,{placeholders[0]})" if placeholders else None)
    report = ve.check_fidelity(mkv, ref_npy, mp4v=base, red_patch=RED_PATCH if red else None)
    info.update(report_dict(report))
    info["bytes_per_frame"] = round(mkv.stat().st_size / len(ref))
    if placeholders:
        decoded = ve._load_frames(mkv)
        if len(decoded) == len(ref):
            info["placeholder_max_pixel"] = max(int(decoded[k].max()) for k in placeholders)
    for p in (i420, ref_npy, mkv, base, bayer):
        p.unlink(missing_ok=True)
    return info


def mono_frames(kind: str, count: int, width: int = gl.WIDTH, height: int = gl.HEIGHT,
                seed: int = 20261209) -> List[Any]:
    """``ramp``: a static 0..255 horizontal gradient; ``random``: smooth random Mono8 frames
    (a 64-pixel random grid, cubic interpolation; white noise would not survive any lossy codec)."""
    import cv2
    import numpy as np

    if kind == "ramp":
        row = np.rint(np.linspace(0, 255, width)).astype(np.uint8)
        return [np.tile(row, (height, 1)) for _ in range(count)]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        coarse = rng.integers(0, 256, (height // 64, width // 64)).astype(np.float32)
        out.append(np.clip(cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC), 0, 255)
                   .astype(np.uint8))
    return out


def case_mono(kind: str, work: Path, codec: str, preset: str, value: Any, count: int = 4,
              writer: str = "ffmpeg", writer_bin: Optional[Path] = None) -> Dict[str, Any]:
    """Mono8 through the Mono LUT against the cv2 ``isColor=False`` mp4v file."""
    import numpy as np
    import video_equiv as ve  # type: ignore

    lut = np.load(MONO_LUT)
    frames = mono_frames(kind, count)
    h, w = frames[0].shape
    stem = work / f"mono_{kind}.{codec}.{writer}"
    i420, ref_npy, mkv, base, mono_raw = (stem.with_suffix(s)
                                          for s in (".i420", ".ref.npy", ".mkv", ".mp4v.mp4", ".mono"))
    np.save(ref_npy, np.stack(frames))
    g2.write_mp4v_baseline(frames, base, color=False)
    if writer == "rust":
        assert writer_bin is not None
        np.stack(frames).astype(np.uint8).tofile(mono_raw)
        mkv, _ = g2.encode_rust(writer_bin, mono_raw, w, h, codec, preset, value, stem, pixel_format="Mono8")
    else:
        chroma = np.full(w * h // 2, 128, np.uint8).tobytes()
        with open(i420, "wb") as f:
            for m in frames:
                f.write(lut[m].tobytes())
                f.write(chroma)
        g2.encode_i420(i420, w, h, g2.encoder_args(codec, preset, value), mkv)
    report = ve.check_fidelity(mkv, ref_npy, mp4v=base, mono=True)
    info = {"case": f"mono_{kind}", "codec": codec, "writer": writer, "preset": preset, "quality": value,
            "frames": count, **report_dict(report)}
    ya, yb = ve.read_y_planes(mkv, w, h), ve.read_y_planes(base, w, h)
    if ya.shape == yb.shape:
        d = np.abs(ya.astype(np.int16) - yb.astype(np.int16))
        info["mono_y_abs_diff"] = {"max": int(d.max()), "mean": round(float(d.mean()), 4)}
    for p in (i420, ref_npy, mkv, base, mono_raw):
        p.unlink(missing_ok=True)
    return info


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--settings", help="override, e.g. h265=ultrafast:22,h264=ultrafast:23,mp4v=-:5 "
                                       "(default: the plan's section 6.4 start values)")
    ap.add_argument("--writer", choices=("ffmpeg", "rust", "both", "auto"), default="auto",
                    help="auto: both when the topology_bench binary is found, else ffmpeg")
    ap.add_argument("--writer-bin", help=f"topology_bench binary (default: ${g2.WRITER_BIN_ENV} or the target dir)")
    ap.add_argument("--codecs", default="h265,h264,mp4v")
    ap.add_argument("--corpus-dir", type=Path, default=g2.DEFAULT_CORPUS)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--work-base", help="temp directory base (under /data/rust-acq-test or a temp dir)")
    ap.add_argument("--out", type=Path, help="write the JSON report here (a temp or /data/rust-acq-test path)")
    args = ap.parse_args(argv)
    codecs = [c for c in args.codecs.split(",") if c]
    if any(c not in g2.SWEEP for c in codecs) or not 9 <= args.frames <= 16:
        ap.error("--codecs must be from h265,h264,mp4v and --frames within 9..16")
    writer_bin = g2.find_writer_bin(args.writer_bin)
    if args.writer in ("rust", "both") and writer_bin is None:
        ap.error("the topology_bench binary was not found; build it or pass --writer-bin")
    writers = {"ffmpeg": ["ffmpeg"], "rust": ["rust"], "both": ["rust", "ffmpeg"],
               "auto": ["rust", "ffmpeg"] if writer_bin else ["ffmpeg"]}[args.writer]
    gl.enforce_guards()
    try:
        chosen = parse_settings(args.settings)
    except ValueError as exc:
        ap.error(str(exc))
    print(f"settings: {chosen['settings']} from {chosen['source']}; writers: {writers}", flush=True)

    cases: List[Dict[str, Any]] = []
    with gl.scratch_dir("offline-compare", args.work_base) as work:
        synth = g2.load_content("synthetic", work, args.frames, args.corpus_dir)
        corpus = g2.load_content("corpus", work, args.frames, args.corpus_dir)
        for codec, writer in [(c, wr) for c in codecs for wr in writers]:
            preset, value = chosen["settings"][codec]
            assert synth is not None
            kw = {"writer": writer, "writer_bin": writer_bin}
            cases.append(case_colour("synthetic", synth[0], work, codec, preset, value,
                                     placeholders=PLACEHOLDERS, red=True, **kw))
            if corpus is not None:
                cases.append(case_colour("corpus", corpus[0], work, codec, preset, value, **kw))
            else:
                cases.append({"case": "corpus", "codec": codec, "writer": writer, "ok": False,
                              "failures": [{"rule": "corpus_present", "message": f"no frames in {args.corpus_dir}"}]})
            cases.append(case_mono("ramp", work, codec, preset, value, **kw))
            cases.append(case_mono("random", work, codec, preset, value, **kw))
            for c in cases[-4:]:
                fails = "; ".join(f"{f['rule']}: {f['message']}" for f in c["failures"]) or "-"
                print(f"{c['codec']:5s} {c['writer']:6s} {c['case']:11s} {'PASS' if c['ok'] else 'FAIL'}  {fails}",
                      flush=True)
                for n in c.get("notes", []):
                    print(f"      note {n['rule']}: {n['message']}")
                for key in ("placeholder_max_pixel", "placeholder_max_pixel_without_intra", "mono_y_abs_diff"):
                    if key in c:
                        print(f"      {key}: {c[key]}")
    ok = all(c["ok"] for c in cases)
    payload = {"tool": "offline_encode_compare", "generated": gl.utc_now(), "env": gl.env_info(),
               "settings": {k: list(v) for k, v in chosen["settings"].items()}, "settings_source": chosen["source"],
               "writers": writers, "writer_bin": str(writer_bin) if writer_bin else None,
               "nvenc": "pending EXT-4", "provisional": True, "cases": cases, "status": "pass" if ok else "fail"}
    if args.out:
        out = gl.checked_workdir(args.out.parent) / args.out.name
        out.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"report: {out}")
    print(f"overall: {payload['status']}")
    return gl.EXIT_PASS if ok else gl.EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
