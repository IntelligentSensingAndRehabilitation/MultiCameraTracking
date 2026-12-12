#!/usr/bin/env python3
"""Bitrate report for the SynthSpin frame bank (plan WP27, QA section 6.3, Q42).

The synthetic soak (S12) and the x265 lane bench (G1x) are only meaningful if
the synthetic frames cost the encoder about what real sensor frames cost. This
tool measures the HEVC bitrate of the frames one SynthSpin camera delivers and,
once gate G2 has fixed its preset and measured its corpus, compares the two:
S12 is invalid if they differ by more than 2x.

What it does, per bank variant (modelled gain, or noise off):

1. runs the ignored unit test `synth::tests::export_delivered_frames` of
   `acquisition-core` (release build), which writes N delivered frames
   (BayerRG8, pixel code stamped) to a temporary raw file;
2. encodes the file with the ffmpeg CLI under the recorder's encoder contract
   (8-bit yuv420p, closed GOP of round(fps) frames, no B-frames) at each
   requested encoder setting;
3. records bits per second at the camera frame rate and bytes per frame, and
   checks the encoded frame count;
4. deletes the raw file and the encodes.

Nothing here touches cameras, the camera network interface, DataJoint or a
GPU. The raw files are large (3.1 MB per frame); they live in a temporary
directory and are removed as soon as they are encoded.

Examples:

    # the first-pass report (x265 ultrafast; G2 comparison pending)
    python3 rust_acquisition/harness/synth_bank/report_bitrate.py

    # after G2: add its preset and its corpus bitrate
    python3 rust_acquisition/harness/synth_bank/report_bitrate.py \\
        --g2-preset medium --g2-crf 23 --g2-corpus-kbps 9000
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent  # rust_acquisition/
EXPORT_TEST = "synth::tests::export_delivered_frames"
EXPORT_MARK = "SYNTH_BANK_EXPORT_JSON "
VALIDITY_FACTOR = 2.0


def run(cmd: list[str], env: dict[str, str] | None = None, cwd: Path | None = None) -> str:
    """Run a command and return its combined output; raise with the output on failure."""
    proc = subprocess.run(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed ({proc.returncode}):\n{proc.stdout[-4000:]}")
    return proc.stdout


def export_frames(raw: Path, frames: int, gain_db: float | None, noise: bool) -> dict:
    """Write `frames` delivered frames to `raw`; return the exporter's summary."""
    env = dict(os.environ)
    env["SYNTH_BANK_EXPORT"] = str(raw)
    env["SYNTH_BANK_EXPORT_FRAMES"] = str(frames)
    env.pop("SYNTH_BANK_GAIN_DB", None)
    env.pop("SYNTH_BANK_NOISE", None)
    if gain_db is not None:
        env["SYNTH_BANK_GAIN_DB"] = repr(gain_db)
    if not noise:
        env["SYNTH_BANK_NOISE"] = "off"
    out = run(
        ["cargo", "test", "--release", "-p", "acquisition-core", "--lib", EXPORT_TEST,
         "--", "--ignored", "--exact", "--nocapture"],
        env=env,
        cwd=WORKSPACE,
    )
    for line in out.splitlines():
        if EXPORT_MARK in line:
            return json.loads(line.split(EXPORT_MARK, 1)[1])
    raise RuntimeError(f"the exporter printed no summary:\n{out[-2000:]}")


def encoder_args(encoder: dict, gop: int) -> list[str]:
    """ffmpeg arguments for one encoder setting, under the recorder's contract."""
    common = ["-pix_fmt", "yuv420p", "-g", str(gop), "-bf", "0"]
    if encoder["codec"] == "libx265":
        return ["-c:v", "libx265", "-preset", encoder["preset"], "-crf", str(encoder["crf"]),
                "-x265-params", "log-level=error:open-gop=0", *common]
    if encoder["codec"] == "libx264":
        return ["-c:v", "libx264", "-preset", encoder["preset"], "-crf", str(encoder["crf"]), *common]
    raise ValueError(f"unknown codec {encoder['codec']}")


def encode(raw: Path, summary: dict, encoder: dict, workdir: Path) -> dict:
    """Encode `raw` with one setting; return bitrate figures."""
    fps = summary["frame_rate"]
    out = workdir / f"enc_{encoder['codec']}_{encoder['preset']}_{encoder['crf']}.mkv"
    run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bayer_rggb8",
        "-s", f"{summary['width']}x{summary['height']}", "-r", repr(fps),
        "-i", str(raw),
        *encoder_args(encoder, gop=round(fps)),
        str(out),
    ])
    probe = run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=nb_read_frames,codec_name,pix_fmt,has_b_frames",
        "-of", "json", str(out),
    ])
    stream = json.loads(probe)["streams"][0]
    decoded = int(stream["nb_read_frames"])
    if decoded != summary["frames"]:
        raise RuntimeError(f"{out.name}: {decoded} frames decoded, {summary['frames']} written")
    size = out.stat().st_size
    out.unlink()
    seconds = summary["frames"] / fps
    return {
        **encoder,
        "codec_name": stream["codec_name"],
        "pix_fmt": stream["pix_fmt"],
        "has_b_frames": stream["has_b_frames"],
        "frames": decoded,
        "bytes": size,
        "bytes_per_frame": round(size / decoded),
        "kbps": round(size * 8 / seconds / 1000, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=87,
                        help="frames to export and encode per variant (default 87: three whole GOPs; 3.1 MB each)")
    parser.add_argument("--gains", default="12,18,24",
                        help="modelled gains in dB to report, comma separated (default 12,18,24; 18 is the bank default)")
    parser.add_argument("--no-noise-free", action="store_true", help="skip the noise-free reference variant")
    parser.add_argument("--crf", type=float, default=24.0, help="x265 ultrafast crf (default 24, the encoder crate's)")
    parser.add_argument("--g2-preset", help="the G2-qualified x265 preset (WP33); omitted: reported as pending")
    parser.add_argument("--g2-crf", type=float, help="the G2-qualified x265 crf")
    parser.add_argument("--g2-corpus-kbps", type=float,
                        help="G2's corpus bitrate at its preset, in kb/s, for the 2x validity check")
    parser.add_argument("--out", type=Path, default=HERE / "bitrate_report.json", help="report file")
    args = parser.parse_args()

    for tool in ("cargo", "ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            print(f"error: {tool} not found on PATH", file=sys.stderr)
            return 2
    if (args.g2_preset is None) != (args.g2_crf is None):
        print("error: give --g2-preset and --g2-crf together", file=sys.stderr)
        return 2

    encoders = [
        {"name": "x265 ultrafast", "codec": "libx265", "preset": "ultrafast", "crf": args.crf},
        {"name": "x264 ultrafast", "codec": "libx264", "preset": "ultrafast", "crf": 28.0},
    ]
    if args.g2_preset is not None:
        encoders.append({"name": "x265 G2 preset", "codec": "libx265", "preset": args.g2_preset, "crf": args.g2_crf})

    variants: list[tuple[str, float | None, bool]] = [
        (f"gain {gain:g} dB", gain, True) for gain in (float(g) for g in args.gains.split(",") if g.strip())
    ]
    if not args.no_noise_free:
        variants.append(("noise-free", None, False))

    results = []
    workdir = Path(tempfile.mkdtemp(prefix="synth_bank_"))
    try:
        for label, gain, noise in variants:
            raw = workdir / "delivered.raw"
            summary = export_frames(raw, args.frames, gain, noise)
            encodes = [encode(raw, summary, encoder, workdir) for encoder in encoders]
            raw.unlink()
            summary.pop("path", None)
            results.append({"variant": label, "bank": summary, "encodes": encodes})
            for item in encodes:
                print(f"{label:>12}  {item['name']:<16} crf {item['crf']:<4g} "
                      f"{item['kbps']:>9.1f} kb/s  {item['bytes_per_frame']:>7d} B/frame")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    default_gain = next((r for r in results if r["bank"].get("gain_db") == 18.0), results[0])
    g2: dict = {"status": "pending WP33 (gate G2 fixes the preset and measures its corpus bitrate)"}
    if args.g2_preset is not None:
        bank_kbps = next(e["kbps"] for e in default_gain["encodes"] if e["name"] == "x265 G2 preset")
        g2 = {"status": "preset measured; corpus bitrate not given", "preset": args.g2_preset,
              "crf": args.g2_crf, "bank_kbps": bank_kbps}
        if args.g2_corpus_kbps is not None:
            ratio = bank_kbps / args.g2_corpus_kbps
            valid = 1.0 / VALIDITY_FACTOR <= ratio <= VALIDITY_FACTOR
            g2.update({"status": "compared", "corpus_kbps": args.g2_corpus_kbps, "ratio": round(ratio, 3),
                       "s12_valid": valid})
            print(f"G2 comparison: bank {bank_kbps:.1f} kb/s, corpus {args.g2_corpus_kbps:.1f} kb/s, "
                  f"ratio {ratio:.2f} -> S12 {'valid' if valid else 'INVALID (more than 2x apart)'}")

    report = {
        "schema": "synth_bank_bitrate/1",
        "tool": "rust_acquisition/harness/synth_bank/report_bitrate.py",
        "ffmpeg": run(["ffmpeg", "-hide_banner", "-version"]).splitlines()[0],
        "frames_per_variant": args.frames,
        "encoder_contract": "yuv420p, g=round(fps), bf=0, closed GOP; ffmpeg swscale demosaic of bayer_rggb8",
        "provisional": any(r["bank"].get("provisional", True) for r in results),
        "default_variant": default_gain["variant"],
        "results": results,
        "g2_comparison": g2,
    }
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {args.out}")
    if g2.get("s12_valid") is False:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
