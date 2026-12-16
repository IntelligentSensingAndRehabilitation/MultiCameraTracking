#!/usr/bin/env python3
"""Gate G1x: CPU encoder lane capacity (libx265, and libx264 for ``codec: h264``).

Plan: section 11 WP01 row ("Queue pass (revision 2): G1x"), section 6.4
("Configure-time capacity check"), QA sections 3.2 and 3.8.  Needs no NVENC.

FIRST-PASS SCOPE (plan section 14.3, X8, X19): *plain concurrent lanes*.  Each
lane is one ``ffmpeg`` process encoding 2048x1536 frames that were demosaiced
beforehand from a provisional generated Bayer bank with sensor-like noise.
Not emulated in this pass, by decision: the shared x265 pool pinned to CPUs
10-15, CPU demosaic for 12 lanes on the same set, the NVENC submission load,
and cpusets.  (``--enc-set`` only adds a reference group with lanes restricted to that
CPU list, to relate the numbers to QA section 3.2.)

What is measured, per (codec, preset, lane count, CPU set):

* **unpaced**: sustained fps per lane and aggregate, with the ratio to the
  camera rate (29.08 fps); CPU cores used; bytes per frame;
* **paced** at 29.08 fps (``ffmpeg -re``): whether every lane keeps real time
  (overall fps and the worst 3-second window);
* **placeholder cost c_ph**: a lane fed black frames versus real frames, by
  wall time (fps ratio) and by CPU time per frame, plus a ``mixed`` bank that
  alternates runs of real and black frames;
* a proposed ``encoder.cpu_capacity_fps.<codec>`` (``encoder.x265_capacity_fps``
  in round-3 naming): aggregate 2048x1536-equivalent fps;
* two reference groups that only relate these numbers to earlier ones: lanes
  restricted to the design-of-record enc set (CPUs 10-15), and libx265 with
  the encoder's default GOP instead of the contract's ``g = round(fps), bf = 0``.

Every run records the CPU used by *other* processes on the host.  Runs with
more than ``--max-foreign-cores`` of foreign load are retried and, if still
contaminated, flagged; numbers from flagged runs are lower bounds.

Results: ``results/g1x.json`` (rendered into ``RESULTS.md`` by
``render_results.py``).  Temp media goes under ``/data/rust-acq-test`` and is
deleted.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gatelib as gl  # noqa: E402

CAMERA_FPS = gl.FPS_29_08
DEFAULT_CRF = {"h265": 24.0, "h264": 28.0}  # plan section 6.4 starting points; G2 fixes them
HEADROOM = 1.3  # encoder.headroom default (plan section 6.4)
YAML_FPS = 30.0  # demand uses the YAML frame_rate, an upper bound of 29.08


@dataclasses.dataclass(frozen=True)
class RunSpec:
    codec: str
    preset: str
    lanes: int
    mode: str  # "unpaced" | "paced"
    content: str  # "real" | "black" | "mixed"
    cpus: Optional[tuple] = None  # None = no affinity (the v1 layout, X8)
    group: str = "core"
    gop: str = "contract"  # "contract" (g=round(fps), bf=0) | "encoder-default" (reference only)

    def key(self) -> str:
        tail = "" if self.gop == "contract" else f"/gop={self.gop}"
        return (f"{self.codec}/{self.preset}/k{self.lanes}/{self.mode}/{self.content}/"
                f"cpus={gl.format_cpu_list(self.cpus)}{tail}")


def first_pass_plan(provisional_preset: str, enc_set: Optional[List[int]], max_lanes: int) -> List[RunSpec]:
    """The standard matrix for the first pass (see the module docstring)."""
    plan: List[RunSpec] = []
    presets = ["ultrafast", provisional_preset]
    core_lanes = [1, 2, 3, 4]
    ext_lanes = [k for k in (6, 8, 12) if k <= max_lanes]
    # A. Acceptance core: 1-4 lanes, both presets, paced and unpaced, real content.
    for preset in presets:
        for k in core_lanes:
            for mode in ("unpaced", "paced"):
                plan.append(RunSpec("h265", preset, k, mode, "real", None, "core"))
    # B. Placeholder cost.
    for preset in presets:
        for k in (1, 4):
            for content in ("black", "mixed"):
                plan.append(RunSpec("h265", preset, k, "unpaced", content, None, "c_ph"))
    # C. Capacity beyond 4 lanes (whole CPU), needed for the aggregate figure.
    for preset in presets:
        for k in ext_lanes:
            plan.append(RunSpec("h265", preset, k, "unpaced", "real", None, "capacity"))
    for k in ext_lanes:
        plan.append(RunSpec("h265", "ultrafast", k, "paced", "real", None, "capacity"))
    # D. codec: h264 (round 4): does libx264 ultrafast fit 12 cameras?
    for k in [1, 4] + ext_lanes:
        plan.append(RunSpec("h264", "ultrafast", k, "unpaced", "real", None, "h264"))
    if ext_lanes:
        plan.append(RunSpec("h264", "ultrafast", ext_lanes[-1], "paced", "real", None, "h264"))
        plan.append(RunSpec("h264", provisional_preset, ext_lanes[-1], "unpaced", "real", None, "h264"))
    plan.append(RunSpec("h264", "ultrafast", 4, "unpaced", "black", None, "c_ph"))
    # E. Reference on the design-of-record enc set (QA 3.2 numbers were taken there).
    if enc_set:
        cp = tuple(enc_set)
        for k in (1, 2, 4):
            plan.append(RunSpec("h265", "ultrafast", k, "unpaced", "real", cp, "enc_set"))
        for k in (1, 4):
            plan.append(RunSpec("h265", "ultrafast", k, "unpaced", "black", cp, "enc_set"))
    # F. Reconciliation with QA 3.2/3.8, which were measured with encoder-default GOP
    #    settings (keyint 250, B-frames) rather than the section 6.4 contract.
    for k in (1, 4):
        for content in ("real", "black"):
            plan.append(RunSpec("h265", "ultrafast", k, "unpaced", content, None, "encoder_default_gop", "encoder-default"))
    return plan


def execute(spec: RunSpec, bank: gl.Bank, workdir: Path, crf: Dict[str, float], durations: Dict[str, float],
            warmup: float) -> Dict[str, Any]:
    """Run one matrix cell once and reduce it to a result row."""
    bank_file = {"real": bank.real, "black": bank.black, "mixed": bank.mixed}[spec.content]
    paced = spec.mode == "paced"
    lanes: List[gl.LaneSpec] = []
    for i in range(spec.lanes):
        out = workdir / f"lane{i}.mkv"
        argv = gl.ffmpeg_lane_argv(
            gl.bank_input_args(bank_file, CAMERA_FPS, paced, bank.width, bank.height),
            gl.cpu_encoder_args(spec.codec, spec.preset, crf[spec.codec], CAMERA_FPS, contract=spec.gop == "contract"),
            ["-f", "matroska", str(out)],
        )
        lanes.append(gl.LaneSpec(name=f"lane{i}", argv=argv, cpus=list(spec.cpus) if spec.cpus else None, output=out))
    duration = durations[spec.mode]
    results, load = gl.run_lanes(lanes, duration)
    cam = float(CAMERA_FPS)
    per_lane = []
    for lane, res in zip(lanes, results):
        fps = res.fps(warmup, duration)
        row = {
            "fps": round(fps, 2),
            "ratio_to_camera_fps": round(fps / cam, 3),
            "frames": res.frames,
            "cpu_cores": round(res.cpu_seconds / res.wall_seconds, 2),
            "cpu_ms_per_frame": round(1000.0 * res.cpu_seconds / res.frames, 3) if res.frames else None,
            "bytes_per_frame": round(res.output_bytes / res.frames) if res.frames and res.output_bytes else None,
            "exit_ok": gl.lane_exit_ok(res.returncode),
        }
        if paced:
            row["min_3s_window_fps"] = round(res.min_window_fps(warmup, duration, span=3.0), 2)
            row["kept_real_time"] = bool(fps >= 0.99 * cam and row["min_3s_window_fps"] >= 0.97 * cam)
        if not row["exit_ok"]:
            row["stderr_tail"] = res.stderr_tail
        per_lane.append(row)
        if lane.output is not None:
            lane.output.unlink(missing_ok=True)
    fps_all = [r["fps"] for r in per_lane]
    valid = all(r["exit_ok"] and r["frames"] > 0 for r in per_lane)
    row = {
        "key": spec.key(),
        **{k: v for k, v in dataclasses.asdict(spec).items() if k != "cpus"},
        "cpus": gl.format_cpu_list(spec.cpus),
        "crf": crf[spec.codec],
        "valid": valid,
        "per_lane": per_lane,
        "aggregate_fps": round(sum(fps_all), 1),
        "min_lane_fps": round(min(fps_all), 2),
        "min_lane_ratio": round(min(fps_all) / cam, 3),
        "cpu_ms_per_frame": round(
            1000.0 * sum(r.cpu_seconds for r in results) / max(1, sum(r.frames for r in results)), 3
        ),
        "host": load.as_dict(),
    }
    if paced:
        row["all_lanes_kept_real_time"] = all(r["kept_real_time"] for r in per_lane)
    return row


def execute_with_retry(spec: RunSpec, bank: gl.Bank, workdir: Path, crf, durations, warmup, max_foreign: float,
                       retries: int) -> Dict[str, Any]:
    """Run a cell; repeat while other processes used too much CPU; keep the cleanest attempt."""
    attempts: List[Dict[str, Any]] = []
    for attempt in range(retries + 1):
        row = execute(spec, bank, workdir, crf, durations, warmup)
        attempts.append(row)
        if row["host"]["foreign_cores"] <= max_foreign and row["valid"]:
            break
        if attempt < retries:
            time.sleep(3.0)
    best = min(attempts, key=lambda r: (not r["valid"], r["host"]["foreign_cores"]))
    best["attempts"] = len(attempts)
    best["attempt_foreign_cores"] = [a["host"]["foreign_cores"] for a in attempts]
    best["contaminated"] = bool(best["host"]["foreign_cores"] > max_foreign)
    return best


# --------------------------------------------------------------------------- #
# Derived tables (pure functions over result rows; unit-tested)
# --------------------------------------------------------------------------- #


def find(rows: List[Dict[str, Any]], **want: Any) -> Optional[Dict[str, Any]]:
    for row in rows:
        if all(row.get(k) == v for k, v in want.items()):
            return row
    return None


def placeholder_costs(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """c_ph per (codec, preset, lanes, cpus): black-frame cost relative to a real frame."""
    out = []
    for black in rows:
        if black["content"] != "black" or black["mode"] != "unpaced":
            continue
        sel = dict(codec=black["codec"], preset=black["preset"], lanes=black["lanes"], cpus=black["cpus"], mode="unpaced",
                   gop=black["gop"])
        real = find(rows, content="real", **sel)
        if not real or not real["aggregate_fps"] or not black["aggregate_fps"]:
            continue
        entry = {
            **{k: sel[k] for k in ("codec", "preset", "lanes", "cpus", "gop")},
            "real_fps_per_lane": round(real["aggregate_fps"] / real["lanes"], 1),
            "black_fps_per_lane": round(black["aggregate_fps"] / black["lanes"], 1),
            # Wall-clock cost ratio: what a lane short of encoder time experiences.
            "c_ph_wall": round(real["aggregate_fps"] / black["aggregate_fps"], 3),
            # CPU-time cost ratio: what the shared CPU budget experiences.
            "c_ph_cpu": round(black["cpu_ms_per_frame"] / real["cpu_ms_per_frame"], 3),
            "contaminated": bool(real.get("contaminated") or black.get("contaminated")),
        }
        mixed = find(rows, content="mixed", **sel)
        if mixed and mixed["aggregate_fps"]:
            # The mixed bank is half real, half black, in alternating runs; solve
            # 1/fps_mixed = (cost_real + cost_black_in_context) / 2 for the black cost.
            t_real = 1.0 / real["aggregate_fps"]
            t_mixed = 1.0 / mixed["aggregate_fps"]
            entry["c_ph_wall_in_real_context"] = round((2.0 * t_mixed - t_real) / t_real, 3)
        out.append(entry)
    return out


def capacity_proposal(rows: List[Dict[str, Any]], codec: str, preset: str, headroom: float = HEADROOM,
                      yaml_fps: float = YAML_FPS, min_lanes: int = 4) -> Optional[Dict[str, Any]]:
    """Proposed aggregate capacity for one (codec, preset) on the unrestricted CPU set.

    Rule: the LOWEST aggregate unpaced fps over all measured lane counts
    >= ``min_lanes`` (below that a few lanes cannot use the whole CPU, so their
    aggregate says nothing about a larger rig), rounded down to a multiple of 5.
    The value is then lowered, if needed, until the section 6.4 check refuses
    every measured lane count whose slowest lane missed ``headroom x fps``.
    """
    table = [r for r in rows if r["codec"] == codec and r["preset"] == preset and r["mode"] == "unpaced"
             and r["content"] == "real" and r["cpus"] == "all" and r["gop"] == "contract" and r["valid"]]
    if not table:
        return None
    table.sort(key=lambda r: r["lanes"])
    basis = [r for r in table if r["lanes"] >= min_lanes] or table
    low = min(basis, key=lambda r: r["aggregate_fps"])
    from_aggregate = int(math.floor(low["aggregate_fps"] / 5.0) * 5)

    def wrongly_admitted(capacity: int) -> List[int]:
        """Measured lane counts the check would admit although a lane missed its headroom."""
        return [r["lanes"] for r in table
                if headroom * r["lanes"] * yaml_fps <= capacity and r["min_lane_fps"] < headroom * yaml_fps]

    # The aggregate hides unequal lanes (P-cores vs E-cores).  If the check would
    # admit a measured lane count whose slowest lane is below headroom x fps,
    # lower the capacity until the check refuses that lane count.
    proposed = from_aggregate
    inconsistent = wrongly_admitted(proposed)
    while wrongly_admitted(proposed):
        refuse = min(wrongly_admitted(proposed))
        proposed = int(math.floor((headroom * refuse * yaml_fps - 1e-9) / 5.0) * 5)
        if proposed >= headroom * refuse * yaml_fps:
            proposed -= 5
    max_cams = int(math.floor(proposed / (headroom * yaml_fps)))
    return {
        "codec": codec,
        "preset": preset,
        "aggregate_fps_by_lanes": {str(r["lanes"]): r["aggregate_fps"] for r in table},
        "min_lane_fps_by_lanes": {str(r["lanes"]): r["min_lane_fps"] for r in table},
        "basis_lanes": low["lanes"],
        "capacity_from_aggregate_fps": from_aggregate,
        "proposed_capacity_fps": proposed,
        "lowered_for_per_lane_headroom": proposed < from_aggregate,
        "headroom": headroom,
        "max_cameras_2048x1536_at_30fps": max_cams,
        "validated_at_max_cameras": str(max_cams) in {str(r["lanes"]) for r in table},
        "check_more_permissive_than_measurement_at_lanes": inconsistent,
        "contaminated_inputs": sorted(r["lanes"] for r in table if r.get("contaminated")),
    }


def boundary_specs(rows: List[Dict[str, Any]], max_lanes: int) -> List[RunSpec]:
    """Runs at exactly the camera count each proposal admits, if not measured yet.

    The proposal is only trustworthy if the largest rig it admits was actually
    measured: every lane must reach headroom x fps unpaced and keep real time paced.
    """
    specs: List[RunSpec] = []
    for codec, preset in sorted({(r["codec"], r["preset"]) for r in rows}):
        cap = capacity_proposal(rows, codec, preset)
        if not cap:
            continue
        n = min(cap["max_cameras_2048x1536_at_30fps"], max_lanes)
        if n < 1:
            continue
        for mode in ("unpaced", "paced"):
            sel = dict(codec=codec, preset=preset, lanes=n, mode=mode, content="real", cpus="all", gop="contract")
            if not find(rows, **sel):
                specs.append(RunSpec(codec, preset, n, mode, "real", None, "boundary"))
    return specs


def summarize(rows: List[Dict[str, Any]], provisional_preset: str) -> Dict[str, Any]:
    combos = sorted({(r["codec"], r["preset"]) for r in rows})
    caps = [c for c in (capacity_proposal(rows, codec, preset) for codec, preset in combos) if c]
    paced = [
        {"codec": r["codec"], "preset": r["preset"], "lanes": r["lanes"], "cpus": r["cpus"],
         "all_lanes_kept_real_time": r["all_lanes_kept_real_time"],
         "min_3s_window_fps": min(l["min_3s_window_fps"] for l in r["per_lane"]),
         "lane_cores": r["host"]["lane_cores"], "contaminated": r.get("contaminated", False)}
        for r in rows if r["mode"] == "paced"
    ]
    return {
        "capacity": caps,
        "placeholder_cost": placeholder_costs(rows),
        "paced": paced,
        "g2_qualified_preset": f"pending WP33 (G2); '{provisional_preset}' measured as the provisional stand-in",
    }


def stream_profiles(presets: List[str], crf: Dict[str, float], workdir: Path) -> List[Dict[str, Any]]:
    """Profile and B-frame depth each CPU encoder signals with the lane settings.

    Section 6.4 names HEVC Main and (round 4) H.264 High.  The preset decides
    which coding tools are on, and with them the profile the stream signals,
    so this records what the measured settings actually produce.
    """
    out = []
    for codec in ("h265", "h264"):
        for preset in presets:
            path = workdir / f"profile_{codec}_{preset}.mkv"
            cp = gl.run_capture([gl.FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                                 f"testsrc2=size=640x480:rate={CAMERA_FPS.numerator}/{CAMERA_FPS.denominator}",
                                 "-frames:v", "60", *gl.cpu_encoder_args(codec, preset, crf[codec], CAMERA_FPS), str(path)])
            entry: Dict[str, Any] = {"codec": codec, "preset": preset, "encoded": cp.returncode == 0}
            if cp.returncode == 0:
                probe = gl.ffprobe_stream(path, count_frames=False)
                entry.update({"profile": probe.get("profile"), "has_b_frames": probe.get("has_b_frames"),
                              "pix_fmt": probe.get("pix_fmt")})
            path.unlink(missing_ok=True)
            out.append(entry)
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--profiles-only", action="store_true",
                    help="only record the stream profile each encoder/preset signals (results/encoder_profiles.json)")
    ap.add_argument("--provisional-preset", default="superfast",
                    help="stand-in for the G2-qualified preset until WP33 runs (default: superfast)")
    ap.add_argument("--enc-set", default="10-15", help="CPU list for the QA 3.2 enc-set reference runs ('' to skip)")
    ap.add_argument("--max-lanes", type=int, default=12, help="largest lane count of the capacity extension")
    ap.add_argument("--unpaced-seconds", type=float, default=10.0)
    ap.add_argument("--paced-seconds", type=float, default=14.0)
    ap.add_argument("--warmup-seconds", type=float, default=2.0)
    ap.add_argument("--bank-frames", type=int, default=48)
    ap.add_argument("--read-sigma", type=float, default=gl.NoiseModel().read_sigma)
    ap.add_argument("--shot-gain", type=float, default=gl.NoiseModel().shot_gain)
    ap.add_argument("--crf-h265", type=float, default=DEFAULT_CRF["h265"])
    ap.add_argument("--crf-h264", type=float, default=DEFAULT_CRF["h264"])
    ap.add_argument("--max-foreign-cores", type=float, default=1.0,
                    help="retry a run when other processes used more CPU than this")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--only-group", action="append", default=None,
                    help="run only these groups (core, c_ph, capacity, h264, enc_set, encoder_default_gop, boundary); repeatable")
    ap.add_argument("--workdir", default=None, help="base for temp media (default /data/rust-acq-test/gates-work)")
    ap.add_argument("--result-name", default="g1x", help="results/<name>.json")
    ap.add_argument("--width", type=int, default=gl.WIDTH)
    ap.add_argument("--height", type=int, default=gl.HEIGHT)
    args = ap.parse_args(argv)

    gl.enforce_guards()
    crf = {"h265": args.crf_h265, "h264": args.crf_h264}
    with gl.scratch_dir("g1x-profiles", args.workdir) as work:
        profiles = stream_profiles(["ultrafast", args.provisional_preset], crf, work)
    gl.write_result("encoder_profiles", {"gate": "G1x", "settings": "section 6.4 contract as used by the G1x lanes",
                                         "crf": crf, "env": gl.env_info(with_cv2=False), "profiles": profiles})
    for p in profiles:
        print(f"[g1x] {p['codec']}/{p['preset']} signals profile {p.get('profile')!r}, has_b_frames {p.get('has_b_frames')}")
    if args.profiles_only:
        return gl.EXIT_PASS if all(p["encoded"] for p in profiles) else gl.EXIT_FAIL
    enc_set = gl.parse_cpu_list(args.enc_set) if args.enc_set else None
    allowed = set(gl.core_topology()["allowed"])
    if enc_set and not set(enc_set) <= allowed:
        print(f"enc set {args.enc_set} is not within this process's allowed CPUs; skipping the enc-set group", file=sys.stderr)
        enc_set = None
    plan = first_pass_plan(args.provisional_preset, enc_set, args.max_lanes)
    if args.only_group:
        plan = [p for p in plan if p.group in args.only_group]
    if not plan:
        print("nothing to run", file=sys.stderr)
        return gl.EXIT_USAGE

    durations = {"unpaced": args.unpaced_seconds, "paced": args.paced_seconds}
    noise = gl.NoiseModel(args.read_sigma, args.shot_gain)
    rows: List[Dict[str, Any]] = []
    env = gl.env_info()
    with gl.scratch_dir("g1x", args.workdir) as work:
        print(f"[g1x] generating the provisional Bayer bank ({args.bank_frames} frames) in {work}", flush=True)
        bank = gl.build_bank(work / "bank", frames=args.bank_frames, noise=noise, width=args.width, height=args.height)
        for i, spec in enumerate(plan, 1):
            row = execute_with_retry(spec, bank, work, crf, durations, args.warmup_seconds, args.max_foreign_cores,
                                     args.retries)
            rows.append(row)
            flag = " CONTAMINATED" if row["contaminated"] else ""
            paced = f" kept_real_time={row['all_lanes_kept_real_time']}" if spec.mode == "paced" else ""
            print(f"[g1x {i:2d}/{len(plan)}] {spec.key():58s} agg {row['aggregate_fps']:7.1f} fps  "
                  f"min lane {row['min_lane_fps']:6.1f} ({row['min_lane_ratio']:.2f}x){paced}  "
                  f"foreign {row['host']['foreign_cores']:.1f} cores{flag}", flush=True)
        # Validate each proposal at the largest rig it admits (repeat: a boundary
        # run can lower a proposal, which moves the boundary).
        for _ in range(3):
            extra = [] if args.only_group and "boundary" not in args.only_group else boundary_specs(rows, args.max_lanes)
            if not extra:
                break
            for spec in extra:
                row = execute_with_retry(spec, bank, work, crf, durations, args.warmup_seconds, args.max_foreign_cores,
                                         args.retries)
                rows.append(row)
                paced = f" kept_real_time={row['all_lanes_kept_real_time']}" if spec.mode == "paced" else ""
                print(f"[g1x boundary] {spec.key():58s} agg {row['aggregate_fps']:7.1f} fps  "
                      f"min lane {row['min_lane_fps']:6.1f} ({row['min_lane_ratio']:.2f}x){paced}  "
                      f"foreign {row['host']['foreign_cores']:.1f} cores", flush=True)
        bank_meta = bank.meta
    all_valid = all(r["valid"] for r in rows)
    result = {
        "gate": "G1x",
        "status": "MEASURED" if all_valid else "FAIL",
        "scope": "first pass: plain concurrent lanes (X19 layout emulation and X8 cpusets skipped, plan 14.3)",
        "provisional": [
            "generated Bayer bank (WP27's bank supersedes it)",
            f"'{args.provisional_preset}' stands in for the G2-qualified preset (WP33)",
            "CRF values are the plan's starting points (G2 fixes them)",
            "one ffmpeg process per lane: no shared x265 pool, no in-process demosaic/CSC load",
        ],
        "camera_fps": float(CAMERA_FPS),
        "geometry": [args.width, args.height],
        "crf": crf,
        "durations_s": durations,
        "warmup_s": args.warmup_seconds,
        "max_foreign_cores": args.max_foreign_cores,
        "env": env,
        "bank": bank_meta,
        "runs": rows,
        "summary": summarize(rows, args.provisional_preset),
        "contaminated_runs": [r["key"] for r in rows if r["contaminated"]],
    }
    path = gl.write_result(args.result_name, result)
    print(f"[g1x] {result['status']}  -> {path}")
    for cap in result["summary"]["capacity"]:
        print(f"[g1x] proposed capacity {cap['codec']}/{cap['preset']}: {cap['proposed_capacity_fps']} fps "
              f"(max {cap['max_cameras_2048x1536_at_30fps']} cameras at 30 fps, {HEADROOM}x headroom"
              f"{'; lowered for per-lane headroom' if cap['lowered_for_per_lane_headroom'] else ''})")
    return gl.EXIT_PASS if all_valid else gl.EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
