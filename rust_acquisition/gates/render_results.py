#!/usr/bin/env python3
"""Render ``RESULTS.md`` from the gate result files in ``results/``.

Every number in ``RESULTS.md`` comes from a ``results/*.json`` file written by
a gate script; nothing is typed in by hand.  Re-run a gate, then re-run this.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gatelib as gl  # noqa: E402

OUT = gl.GATES_DIR / "RESULTS.md"


def table(header: List[str], rows: List[List[Any]]) -> List[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join("" if c is None else str(c) for c in row) + " |" for row in rows]
    return out


def yes(flag: Any) -> str:
    return "yes" if flag else "NO"


def env_lines(env: Dict[str, Any]) -> List[str]:
    cores = env.get("cores", {})
    lines = [
        f"- Recorded {env.get('recorded_utc')}; {env.get('cpu_model', 'CPU ?')}, {env.get('logical_cpus')} logical CPUs "
        f"(P-core threads {cores.get('p')}, E-cores {cores.get('e')}); kernel {env.get('kernel')}.",
        f"- {env.get('ffmpeg')}; libavcodec {env.get('ffmpeg_libs', {}).get('libavcodec')}, "
        f"libavformat {env.get('ffmpeg_libs', {}).get('libavformat')}.",
    ]
    if env.get("cv2"):
        lines.append(f"- cv2 {env['cv2']} ({'; '.join(env.get('cv2_ffmpeg', []))}), numpy {env.get('numpy')}.")
    lines.append(f"- Load average when the gate started: {', '.join(f'{x:.1f}' for x in env.get('loadavg', []))}.")
    return lines


# --------------------------------------------------------------------------- #


def section_g0(g0: Optional[Dict[str, Any]]) -> List[str]:
    out = ["## G0: NVENC loads", ""]
    if not g0:
        return out + ["Not run. `python3 g0_nvenc_probe.py`", ""]
    out += [f"**Status: {g0['status']}.** {g0['detail']}", ""]
    out += [f"- `NVIDIA_DRIVER_CAPABILITIES` = `{g0['NVIDIA_DRIVER_CAPABILITIES'] or '(empty)'}`; "
            f"`libnvidia-encode.so.1` visible to the loader: {yes(g0['libnvidia_encode_visible'])}."]
    for gpu in g0.get("gpus") or []:
        out.append(f"- GPU {gpu['index']}: {gpu['name']}, driver {gpu['driver']}, encoder sessions held by others: {gpu['encoder_sessions']}.")
    if g0.get("probes"):
        out += ["", *table(["GPU", "encoder", "result", "ffmpeg said"],
                           [[p["gpu"], p["encoder"], "ok" if p["ok"] else p["cause"],
                             (p["stderr_tail"].splitlines() or [""])[0].split("] ")[-1]] for p in g0["probes"]])]
    return out + [""]


def section_g1(g1: Optional[Dict[str, Any]]) -> List[str]:
    out = ["## G1: NVENC session cap, throughput, placeholder cost", ""]
    if not g1:
        return out + ["Not run. `python3 g1_nvenc_sessions.py`", ""]
    out += [f"**Status: {g1['status']}.** {g1.get('detail', '')}", ""]
    flush = g1.get("encoder_flush_caps", {})
    rows = [[name, "absent" if cap is None else cap["capabilities_hex"], "absent" if cap is None else yes(cap["encoder_flush"])]
            for name, cap in flush.get("encoders", {}).items()]
    out += [f"`AV_CODEC_CAP_ENCODER_FLUSH` in libavcodec {flush.get('avcodec_version')} (read from the static codec "
            "descriptors, no encoder opened; needs no NVENC):", "", *table(["encoder", "capabilities", "ENCODER_FLUSH"], rows), ""]
    nv = (flush.get("encoders", {}).get("hevc_nvenc") or {}).get("encoder_flush")
    x265 = (flush.get("encoders", {}).get("libx265") or {}).get("encoder_flush")
    out += [f"Consequence for section 6.4 step 4: `hevc_nvenc` {'may' if nv else 'may NOT'} be reused across trials with "
            f"`avcodec_flush_buffers`; `libx265` {'may' if x265 else 'may NOT (free and reopen the context between trials)'}.",
            "",
            f"Encoder sessions held by other consumers (`nvidia-smi`, before): {g1.get('other_consumers_before')}.", ""]
    if g1["status"] != "PASS":
        out += ["Pending until EXT-4:", ""] + [f"- {item}" for item in g1.get("pending", [])] + [""]
        return out
    cap = g1["cap"]
    out += [f"- Cap per GPU: {cap['per_gpu']}; combined over all GPUs: {cap['combined']} -> **{cap['scope']}** ({cap['reason']}).",
            f"- Other consumers: before {g1['other_consumers_before']}, peak during {g1['other_consumers_peak_during']}, "
            f"after {g1['other_consumers_after']}.",
            f"- **Proposed `encoder.nvenc_session_budget` = {g1['proposed']['nvenc_session_budget']}** ({g1['proposed']['note']}).",
            "", *table(["preset", "layout", "mode", "content", "sessions", "aggregate fps", "min session fps", "kept real time"],
                       [[r["preset"], r["layout"], r["mode"], r["content"], r["opened"], r["aggregate_fps"], r["min_session_fps"],
                         yes(r["all_kept_real_time"]) if "all_kept_real_time" in r else ""] for r in g1["throughput"]]),
            "", *table(["preset", "sessions", "c_ph (wall)"], [[c["preset"], c["sessions"], c["c_ph_wall"]] for c in g1["placeholder_cost"]]),
            "", f"Proposed `encoder.nvenc_fps_per_gpu` by preset: {g1['proposed']['nvenc_fps_per_gpu_by_preset']}.", ""]
    return out


def _g1x_rows(runs: List[Dict[str, Any]], **want: Any) -> List[Dict[str, Any]]:
    return [r for r in runs if all(r.get(k) == v for k, v in want.items())]


def _unpaced_table(runs: List[Dict[str, Any]]) -> List[str]:
    rows = []
    for r in sorted(runs, key=lambda r: (r["codec"], r["preset"], r["cpus"], r["gop"], r["content"], r["lanes"])):
        fps = [l["fps"] for l in r["per_lane"]]
        bpf = [l["bytes_per_frame"] for l in r["per_lane"] if l["bytes_per_frame"]]
        rows.append([r["codec"], r["preset"], r["content"], r["cpus"], r["lanes"], f"{min(fps):.1f} - {max(fps):.1f}",
                     f"{r['min_lane_ratio']:.2f}x", r["aggregate_fps"], r["host"]["lane_cores"], r["cpu_ms_per_frame"],
                     round(sum(bpf) / len(bpf) / 1000) if bpf else "", f"{r['host']['foreign_cores']:.1f}" + (" (!)" if r["contaminated"] else "")])
    return table(["codec", "preset", "content", "CPUs", "lanes", "fps per lane (min - max)", "min lane / 29.08", "aggregate fps",
                  "cores used", "CPU ms/frame", "kB/frame", "foreign cores"], rows)


def section_g1x(g: Optional[Dict[str, Any]]) -> List[str]:
    out = ["## G1x: CPU encoder lane capacity (libx265, libx264)", ""]
    if not g:
        return out + ["Not run. `python3 g1x_x265_lane.py`", ""]
    runs = g["runs"]
    summary = g["summary"]
    bank = g["bank"]
    out += [f"**Status: {g['status']}** ({g['scope']}).", "", "Provisional inputs:", ""]
    out += [f"- {p}" for p in g["provisional"]]
    out += ["", "Setup:", "", *env_lines(g["env"]),
            f"- Bank: {bank['frames']} frames {bank['width']}x{bank['height']}, {bank['pixel_format_source']}; noise "
            f"var = {bank['noise_model']['read_sigma_dn']}^2 + {bank['noise_model']['shot_gain']} x signal "
            f"(sigma {bank['noise_model']['sigma_at_mid_gray_dn']} DN at mid-gray); mean raw level {bank['mean_raw_level_dn']} DN.",
            f"- Encoder settings: the section 6.4 contract (`-g 29 -bf 0`, closed GOP, yuv420p, BT.601 limited VUI), "
            f"CRF {g['crf']['h265']} (libx265) / {g['crf']['h264']} (libx264); one ffmpeg process per lane writing a real MKV.",
            f"- Unpaced runs last {g['durations_s']['unpaced']} s, paced runs {g['durations_s']['paced']} s; the first "
            f"{g['warmup_s']} s are excluded. `-re` paces at {g['camera_fps']} fps.",
            f"- \"Foreign cores\" is the CPU other processes used during the run (other agents build in this container). "
            f"Runs above {g['max_foreign_cores']} foreign cores were retried; those still above it are marked (!) and are lower bounds.",
            ""]

    out += ["### Acceptance matrix: 1-4 concurrent libx265 lanes, unpaced (sustained fps ratio per lane)", "",
            *_unpaced_table(_g1x_rows(runs, group="core", mode="unpaced")), ""]
    paced = [r for r in runs if r["mode"] == "paced"]
    out += ["### Paced at 29.08 fps (all groups)", "",
            *table(["codec", "preset", "lanes", "fps per lane (min)", "worst 3 s window fps", "every lane kept real time", "cores used", "foreign cores"],
                   [[r["codec"], r["preset"], r["lanes"], r["min_lane_fps"], min(l["min_3s_window_fps"] for l in r["per_lane"]),
                     yes(r["all_lanes_kept_real_time"]), r["host"]["lane_cores"],
                     f"{r['host']['foreign_cores']:.1f}" + (" (!)" if r["contaminated"] else "")]
                    for r in sorted(paced, key=lambda r: (r["codec"], r["preset"], r["lanes"]))]), ""]
    ext = _g1x_rows(runs, group="capacity", mode="unpaced")
    if ext:
        out += ["### Beyond 4 lanes (whole CPU), unpaced", "", *_unpaced_table(ext), ""]
    h264 = _g1x_rows(runs, group="h264", mode="unpaced")
    if h264:
        out += ["### `codec: h264` (libx264), unpaced", "", *_unpaced_table(h264), ""]
    enc = _g1x_rows(runs, group="enc_set")
    if enc:
        out += ["### Reference: lanes restricted to the design-of-record enc set", "",
                "Cpusets are deferred in v1 (X8); these runs only relate the numbers above to QA section 3.2.", "",
                *_unpaced_table(enc), ""]
    ref = _g1x_rows(runs, group="encoder_default_gop")
    if ref:
        out += ["### Reference: libx265 with encoder-default GOP (NOT the section 6.4 contract)", "",
                "QA sections 3.2 and 3.8 quote 190-226 fps for one lane and 62-74 fps per lane for four. This table repeats "
                "the measurement on this bank with x265's default GOP (keyint 250, B-frames on) for comparison with those "
                "figures. The contract (`g = round(fps)`, `bf = 0`) codes an IDR frame every second; the capacity check "
                "must use the contract numbers above, not these.", "", *_unpaced_table(ref), ""]

    out += ["### Placeholder cost c_ph (black frame vs real frame)", "",
            "`c_ph wall` = fps(real) / fps(black) at the same lane count: the fraction of a real frame's encode time a "
            "placeholder costs a lane. `c_ph CPU` is the same ratio in CPU time per frame. `in real context` solves the "
            "mixed bank (alternating runs of 12 real and 12 black frames) for the black frames' cost, so it includes the "
            "transitions; a value near 1 means a short placeholder run inside real content saves no encoder time.", "",
            *table(["codec", "preset", "CPUs", "GOP", "lanes", "real fps/lane", "black fps/lane", "c_ph wall", "c_ph CPU", "c_ph wall in real context", "contaminated"],
                   [[c["codec"], c["preset"], c["cpus"], c["gop"], c["lanes"], c["real_fps_per_lane"], c["black_fps_per_lane"],
                     c["c_ph_wall"], c["c_ph_cpu"], c.get("c_ph_wall_in_real_context", ""), "(!)" if c["contaminated"] else ""]
                    for c in summary["placeholder_cost"]]), ""]

    bound = _g1x_rows(runs, group="boundary", mode="unpaced")
    if bound:
        out += ["### Validation at the largest rig each proposal admits, unpaced", "",
                "Lane counts equal to `max cameras` in the proposal table below that the matrix had not measured "
                "(their paced runs are in the paced table above).", "", *_unpaced_table(bound), ""]
    by_lanes = lambda d: ", ".join(f"{k}: {d[k]}" for k in sorted(d, key=int))  # noqa: E731
    out += ["### Proposed `encoder.cpu_capacity_fps` (round-3 name: `encoder.x265_capacity_fps`)", "",
            "Rule: the lowest aggregate unpaced fps over the measured lane counts >= 4, rounded down to a multiple of 5 "
            "(2048x1536-equivalent fps, whole CPU, no cpusets); then lowered, if needed, until the section 6.4 check "
            "refuses every measured lane count whose slowest lane did not reach 1.3 x 30 = 39 fps. `max cameras` = "
            "floor(capacity / (1.3 x 30)) for 2048x1536 cameras with YAML `frame_rate: 30`.", "",
            *table(["codec", "preset", "aggregate fps by lane count", "slowest lane fps by lane count", "capacity from aggregate",
                    "proposed capacity", "max cameras at 30 fps", "max-camera rig measured", "contaminated inputs"],
                   [[c["codec"], c["preset"], by_lanes(c["aggregate_fps_by_lanes"]), by_lanes(c["min_lane_fps_by_lanes"]),
                     c["capacity_from_aggregate_fps"],
                     f"**{c['proposed_capacity_fps']}**" + (" (lowered for per-lane headroom)" if c["lowered_for_per_lane_headroom"] else ""),
                     c["max_cameras_2048x1536_at_30fps"],
                     yes(c["validated_at_max_cameras"]) if c["max_cameras_2048x1536_at_30fps"] <= 12 else "n/a (> 12 lanes)",
                     c["contaminated_inputs"] or "none"]
                    for c in summary["capacity"]]), "",
            f"- G2-qualified preset: {summary['g2_qualified_preset']}.",
            "- These capacities are for encoding alone. v1 runs CPU demosaic + CSC in the same process (see the demosaic "
            "benchmark below for its share); WP33's S12 soak confirms the configured value in the real lane layout.", ""]
    if g["contaminated_runs"]:
        out += ["Runs still contaminated after retries: " + ", ".join(f"`{k}`" for k in g["contaminated_runs"]) + ".", ""]
    return out


def section_g1x_noise(base: Optional[Dict[str, Any]], variants: List[Dict[str, Any]]) -> List[str]:
    """Sensitivity of the capacity-relevant cells to the bank's assumed sensor noise."""
    if not base or not variants:
        return []
    out = ["### Sensitivity to the bank's assumed sensor noise", "",
           "The same cells measured on banks with other noise levels (`--read-sigma`, `--shot-gain`). The bank's noise "
           "is an assumption until WP27's bank exists; this shows how much the capacity depends on it.", ""]
    rows = []
    for g in [base, *variants]:
        noise = g["bank"]["noise_model"]
        for r in sorted(g["runs"], key=lambda r: (r["codec"], r["preset"], r["lanes"])):
            if r["mode"] != "unpaced" or r["content"] != "real" or r["cpus"] != "all" or r["gop"] != "contract":
                continue
            if r["lanes"] not in (4, 12) or r["preset"] != "ultrafast":
                continue
            bpf = [l["bytes_per_frame"] for l in r["per_lane"] if l["bytes_per_frame"]]
            rows.append([f"sigma {noise['sigma_at_mid_gray_dn']} DN (read {noise['read_sigma_dn']}, shot {noise['shot_gain']})",
                         r["codec"], r["preset"], r["lanes"], r["aggregate_fps"], r["min_lane_fps"],
                         round(sum(bpf) / len(bpf) / 1000, 1) if bpf else "",
                         f"{r['host']['foreign_cores']:.1f}" + (" (!)" if r["contaminated"] else "")])
    rows.sort(key=lambda x: (x[1], x[3], x[0]))
    out += table(["bank noise at mid-gray", "codec", "preset", "lanes", "aggregate fps", "slowest lane fps", "kB/frame", "foreign cores"], rows)
    return out + [""]


def section_demosaic(d: Optional[Dict[str, Any]]) -> List[str]:
    out = ["## Demosaic + CSC benchmark (`bench_demosaic.py`)", ""]
    if not d:
        return out + ["Not run. `python3 bench_demosaic.py`", ""]
    out += [f"**Status: {d['status']}.** OpenCV, one thread, process pinned to one logical CPU, 2048x1536 BayerRG8 "
            f"(`COLOR_BAYER_RG2RGB` then `COLOR_BGR2YUV_I420`), median over {d['cores'][0]['iterations']} frames "
            f"(fastest of {len(d['cores'][0]['repeat_total_medians_ms'])} repeats).", "",
            *table(["core", "CPU", "demosaic ms", "CSC ms", "total median ms", "total p95 ms", f"cores for {d['lanes_for_estimate']} lanes at {d['camera_fps']} fps"],
                   [[c["kind"], c["cpu"], c["demosaic"]["median_ms"], c["csc"]["median_ms"], c["total"]["median_ms"],
                     c["total"]["p95_ms"], c["cores_for_lanes"]] for c in d["cores"]]), "",
            f"- Section 6.4 target for the Rust port: <= {d['target_ms_per_frame_p_core']} ms per frame on a P-core. "
            f"OpenCV on a P-core is {'within' if d['p_core_within_target'] else 'ABOVE'} it.",
            f"- cv2 {d['env'].get('cv2')}; load average after the run {', '.join(f'{x:.1f}' for x in d['loadavg_after'])}.", ""]
    return out


def _fail_list(items: List[str]) -> str:
    return "ok" if not items else "FAIL: " + ", ".join(items)


def section_g3(g: Optional[Dict[str, Any]]) -> List[str]:
    out = ["## G3: MKV contract, MKV -> MP4 remux, rollover", ""]
    if not g:
        return out + ["Not run. `python3 g3_mkv_remux.py`", ""]
    out += [f"**Status: {g['status']}** ({g.get('status_detail', 'all encoders')}).", "", "Provisional inputs:", ""]
    out += [f"- {p}" for p in g["provisional"]]
    out += ["", "Skipped in the first pass: " + "; ".join(f"{k} ({v})" for k, v in g["skipped_first_pass"].items()) + ".", "",
            *env_lines(g["env"]), ""]
    for name, enc in g["encoders"].items():
        out += [f"### Encoder `{name}`: {enc['status']}", ""]
        if "cases" not in enc:
            out += [enc.get("detail", ""), ""]
            continue
        cases = enc["cases"]
        out += ["mp4v baseline (what `cv2.VideoWriter('mp4v')` writes for the same frames; the remux target):", "",
                *table(["clip", "frames", "fps", "predicted rational", "r_frame_rate", "time_base", "track timescale", "stts", "cv2 FPS", "cv2 FRAME_COUNT", "checks"],
                       [[c["name"], c["frames"], c["fps_float"], c["fps_rational"], c["baseline_mp4v"]["r_frame_rate"],
                         c["baseline_mp4v"]["time_base"], c["baseline_mp4v"]["mp4"]["media_timescale"], c["baseline_mp4v"]["mp4"]["stts"],
                         c["baseline_mp4v"]["cv2"]["fps"], c["baseline_mp4v"]["cv2"]["reported_frames"],
                         _fail_list([k for k, v in c["baseline_checks"].items() if not v])] for c in cases]), "",
                "MKV table (section 6.4 contract, section 6.5 items 1-2):", "",
                *table(["clip", "geometry", "codec / profile / pix_fmt", "has_b_frames", "frame types", "count_frames", "r_frame_rate",
                        "DefaultDuration ns", "block pts steps (ms)", "tags", "cv2 FPS / COUNT / decoded", "contract checks"],
                       [[c["name"], "x".join(map(str, c["geometry"])),
                         f"{c['mkv']['codec_name']} / {c['mkv']['profile']} / {c['mkv']['pix_fmt']}", c["mkv"]["has_b_frames"],
                         c["mkv"]["pict_type_counts"], c["mkv"]["nb_read_frames"], c["mkv"]["r_frame_rate"],
                         c["mkv"]["mkv"]["default_duration_ns"], c["mkv"]["pts_deltas"],
                         ", ".join(f"{k}={v}" for k, v in sorted(c["mkv"]["format_tags"].items())),
                         f"{c['mkv']['cv2']['fps']} / {c['mkv']['cv2']['reported_frames']} / {c['mkv']['cv2']['decoded_frames']}",
                         _fail_list([k for k, v in c["mkv_checks"].items() if not v])] for c in cases]), ""]
        plan_order = ["A_rawhevc_framerate", "B_setts_on_mkv", "C_input_r", "A2_rawhevc_framerate_setts"]
        recipes = sorted(enc["recipes_pass_all_cases"], key=lambda r: plan_order.index(r) if r in plan_order else 99)
        out += ["Remux recipes against the section 5.3 acceptance rule (single-entry `stts` equal to mp4v's, equal "
                "`time_base` / `r_frame_rate` / `avg_frame_rate`, equal cv2 FPS and frame count, identical coded slices and "
                "decoded frames, frame identity):", "",
                *table(["recipe", *[c["name"] for c in cases], "passes all"],
                       [[f"`{r}`", *[_fail_list(c["remux"][r]["failed"]) for c in cases], yes(enc["recipes_pass_all_cases"][r])]
                        for r in recipes]), ""]
        out += ["What each recipe wrote (`stts` shown as the first entries / number of entries):", "",
                *table(["recipe", "clip", "stts", "avg_frame_rate", "cv2 FPS", "cv2 FRAME_COUNT"],
                       [[f"`{r}`", c["name"],
                         f"{c['remux'][r]['file']['mp4']['stts'][:3]} / {c['remux'][r]['file']['mp4']['stts_entry_count']}",
                         c["remux"][r]["file"]["avg_frame_rate"], c["remux"][r]["file"]["cv2"]["fps"],
                         c["remux"][r]["file"]["cv2"]["reported_frames"]]
                        for r in recipes for c in cases if c["remux"][r].get("file")]), ""]
        out += ["Recipe definitions:", ""] + [f"- `{r}`: {cases[0]['remux'][r]['note']}" for r in recipes] + [""]
        chosen = enc["chosen_remux_recipe"]
        if chosen:
            out += [f"**Chosen remux recipe: `{chosen}`** ({enc['chosen_remux_note']}). Commands for the 29.08 fps clip "
                    "(`delta` = track timescale x den / num; timescale = the mp4v baseline's):", "", "```"]
            out += cases[0]["remux"][chosen]["commands"][:1] + ["  |"] + cases[0]["remux"][chosen]["commands"][1:] \
                if len(cases[0]["remux"][chosen]["commands"]) == 2 else cases[0]["remux"][chosen]["commands"]
            out += ["```", ""]
        else:
            out += ["**No recipe passed every case.**", ""]
        roll_rows = []
        for c in cases:
            for length, r in c["rollover"].items():
                counts = r["decoded_counts"]
                stts = sorted({str(s.get("remux_stts")) for s in r["segments"]})
                roll_rows.append([c["name"], length, r["frames_fed"], counts if len(counts) <= 6 else f"{counts[:3]} ... ({len(counts)} files)",
                                  yes(r["counts_ok"]), yes(r["frame_identity_ok"]), yes(r["segment_contract_ok"]),
                                  yes(r.get("remux_ok")), ", ".join(stts)])
        if roll_rows:
            out += ["Rollover (one encoder context, forced IDR at each segment start, packets routed to separate MKVs):", "",
                    *table(["clip", "segment length", "frames fed", "decoded frames per file", "counts exact", "frame identity across files",
                            "every segment meets the contract", "every segment remuxes exactly", "remuxed stts"], roll_rows), ""]
        if enc.get("g4_kit"):
            kit = enc["g4_kit"]
            out += [f"G4 kit written: {kit['files']} files, {kit['bytes'] / 1e6:.1f} MB, `{kit['dir']}`.", ""]
    return out


def section_g4(dry: Optional[Dict[str, Any]], real: Optional[Dict[str, Any]]) -> List[str]:
    out = ["## G4: HEVC-in-MP4 in the processing image", ""]
    if real:
        env = real["environment"]
        out += [f"**Status: {real['status']}** in the processing environment \"{env.get('label')}\" (cv2 {env['cv2']}); "
                "report in `results/g4.json`.", ""]
    else:
        out += ["**Status: HANDOFF (human-run).** The PosePipeline processing image is not reachable from this workflow and "
                "its `pip freeze` has not been provided (D11). `g4_processing_decode.py` is the DataJoint-free script; "
                "`G4_HANDOFF.md` has the instructions. The gate is decided by its report from the processing image "
                "(saved as `results/g4.json`).", ""]
    if dry:
        env = dry["environment"]
        req = [f for f in dry["files"] if f.get("role") != "informative"]
        out += [f"Local dry run in this development container (cv2 {env['cv2']}; **not** the gate result): **{dry['status']}**, "
                f"{sum(1 for f in req if f['ok'])}/{len(req)} required files ok, "
                f"{sum(1 for p in dry['pairs'] if p['equal'])}/{len(dry['pairs'])} HEVC/mp4v pairs with identical cv2 properties.", "",
                *table(["file", "role", "frames (cv2 / verify / decoded)", "cv2 FPS", "failed checks"],
                       [[f["file"], f.get("role"), f"{f.get('video_info', {}).get('reported_frames')} / "
                         f"{f.get('video_info', {}).get('confirmed_frames')} / {f.get('sequential', {}).get('decoded_frames')}",
                         f.get("video_info", {}).get("fps"), ", ".join(k for k, v in f["checks"].items() if not v) or "none"]
                        for f in dry["files"]]), ""]
    return out


def section_findings(g1: Optional[Dict[str, Any]], g1x: Optional[Dict[str, Any]], demosaic: Optional[Dict[str, Any]],
                     g3: Optional[Dict[str, Any]], profiles: Optional[Dict[str, Any]],
                     variants: List[Dict[str, Any]]) -> List[str]:
    """Consequences for other work packages and for the open decisions, derived from the result files."""
    out = ["## What these results change or decide", ""]
    x265 = ((g3 or {}).get("encoders") or {}).get("libx265") or {}
    if x265.get("cases"):
        cases = x265["cases"]
        chosen = x265.get("chosen_remux_recipe")
        long_case = max(cases, key=lambda c: c["frames"])

        def verdict(recipe: str) -> str:
            bad = [c for c in cases if not c["remux"][recipe]["ok"]]
            if not bad:
                return "passes every clip"
            worst = max(bad, key=lambda c: c["frames"])
            entry = worst["remux"][recipe]
            n = entry["file"]["mp4"]["stts_entry_count"] if entry.get("file") else "?"
            return (f"fails on {len(bad)} of {len(cases)} clips (for example `{worst['name']}`, {worst['frames']} frames: "
                    f"`stts` has {n} entries; cv2 FPS {entry['file']['cv2']['fps'] if entry.get('file') else '?'})")

        out += [f"1. **Remux recipe (plan section 5.3; WP46 bridge remux).** Chosen: `{chosen}`. "
                f"The plan's recipe 1 (`-f hevc -framerate R` alone) {verdict('A_rawhevc_framerate')}: the raw-HEVC demuxer "
                f"accumulates a rounded frame duration in its 1/1200000 time base, so timestamps drift on long files and "
                f"short test clips do not show it. The plan's recipe 2 (`setts` on the MKV) {verdict('B_setts_on_mkv')}: "
                "ffmpeg 4.4.2's `setts` has no `duration` option, so the last sample keeps the MKV's millisecond-rounded "
                "duration. The chosen recipe combines them: the raw-HEVC stage supplies exact per-packet durations and "
                "`setts=ts=N*delta` supplies drift-free timestamps. Measured on ffmpeg 4.4.2: an output `setts` expression "
                "is evaluated in the muxer's time base (1 / track timescale), so `delta` = timescale x den / num.",
                f"2. **Track timescale.** The mp4v baseline uses " +
                ", ".join(f"{c['baseline_mp4v']['mp4']['media_timescale']} for {c['fps_rational']}"
                          for c in {c['fps_rational']: c for c in cases}.values()) +
                " (the frame-rate numerator doubled until it is at least 10000), so `delta` is always an integer "
                "(den x 2^k). The remux must pass that timescale with `-video_track_timescale`.",
                f"3. **Long clips are needed in the remux tests.** Only `{long_case['name']}` ({long_case['frames']} frames) "
                "separates the recipes; WP46's remux test should include a clip of at least a few thousand frames."]
    flush = ((g1 or {}).get("encoder_flush_caps") or {}).get("encoders") or {}
    if flush:
        nv, x5 = flush.get("hevc_nvenc") or {}, flush.get("libx265") or {}
        out += [f"4. **Encoder reuse between trials (section 6.4 step 4; WP31/WP32).** `AV_CODEC_CAP_ENCODER_FLUSH`: "
                f"hevc_nvenc {yes(nv.get('encoder_flush'))}, libx265 {yes(x5.get('encoder_flush'))}, "
                f"libx264 {yes((flush.get('libx264') or {}).get('encoder_flush'))}. CPU encoder contexts must be freed and "
                "reopened between trials; `avcodec_flush_buffers` is only an option for NVENC."]
    if g1x:
        caps = {(c["codec"], c["preset"]): c for c in g1x["summary"]["capacity"]}
        parts = [f"{codec} `{preset}` **{c['proposed_capacity_fps']} fps** (up to {c['max_cameras_2048x1536_at_30fps']} cameras)"
                 for (codec, preset), c in sorted(caps.items())]
        four = next((r for r in g1x["runs"] if r["codec"] == "h265" and r["preset"] == "ultrafast" and r["lanes"] == 4
                     and r["mode"] == "unpaced" and r["content"] == "real" and r["cpus"] == "all" and r["gop"] == "contract"), None)
        noise_note = ""
        if variants:
            points = []
            for g in sorted([g1x, *variants], key=lambda g: g["bank"]["noise_model"]["sigma_at_mid_gray_dn"]):
                cap = next((c for c in g["summary"]["capacity"] if c["codec"] == "h265" and c["preset"] == "ultrafast"), None)
                if cap:
                    points.append(f"{cap['proposed_capacity_fps']} fps ({cap['max_cameras_2048x1536_at_30fps']} cameras) at "
                                  f"sigma {g['bank']['noise_model']['sigma_at_mid_gray_dn']} DN")
            noise_note = (" The libx265 figure depends strongly on the sensor noise assumed in the bank: `ultrafast` gives "
                          + ", ".join(points) + "; libx264 barely moves. The real noise level (WP27's bank, or G2 on raw "
                          "camera frames) therefore decides how many cameras a CPU-only H.265 host can carry.")
        out += ["5. **CPU capacity (section 6.4 capacity check; D3, D18).** Proposed `encoder.cpu_capacity_fps` on this host, "
                "2048x1536 at YAML 30 fps and 1.3x headroom: " + "; ".join(parts) + ". Encode only, generated bank, whole "
                "CPU; provisional until WP33 (G2 preset, S12)." + noise_note]
        if four:
            out += [f"6. **Hybrid 8 NVENC + 4 libx265 (D3).** Four concurrent libx265 `ultrafast` lanes sustain "
                    f"{four['min_lane_fps']} fps each ({four['min_lane_ratio']}x real time) with nothing else running, "
                    f"using {four['host']['lane_cores']} cores. That is the CPU half of the hybrid; the NVENC half and the "
                    "combined load wait for G1 (EXT-4) and S12."]
        ph = [c for c in g1x["summary"]["placeholder_cost"] if c["gop"] == "contract" and c["cpus"] == "all" and c["codec"] == "h265"]
        if ph:
            lo, hi = min(c["c_ph_wall"] for c in ph), max(c["c_ph_wall"] for c in ph)
            ctx = [c["c_ph_wall_in_real_context"] for c in ph if "c_ph_wall_in_real_context" in c]
            qa_default = 0.87
            where = "inside" if lo <= qa_default <= hi else ("above" if qa_default > hi else "below")
            out += [f"7. **Placeholder cost (QA section 3.8; D29).** libx265 c_ph = {lo} to {hi} for long black runs with the "
                    "contract GOP" + (f", and {min(ctx)} to {max(ctx)} when runs of 12 placeholders alternate with real frames"
                                      if ctx else "") +
                    f". The QA's MockEncoder default of {qa_default} is {where} the long-run range"
                    + (" and below the alternating-run values" if ctx and qa_default < min(ctx) else "")
                    + "; a short placeholder run inside real content saves little or no encoder time, so the T-tests "
                      "should also run with c_ph = 1."]
    if profiles:
        rows = profiles["profiles"]
        h264 = [p for p in rows if p["codec"] == "h264" and p.get("profile")]
        not_high = [p for p in h264 if p["profile"] != "High"]
        text = ", ".join(f"{p['codec']} `{p['preset']}` -> {p.get('profile')}" for p in rows)
        out += [f"8. **Stream profiles with the lane settings (section 6.4 contract; WP31).** {text}."
                + (" Section 6.4 (round 4) names H.264 High profile, but libx264 signals "
                   + " / ".join(sorted({p['profile'] for p in not_high}))
                   + " at " + ", ".join(f"`{p['preset']}`" for p in not_high)
                   + " because that preset turns CABAC and the 8x8 transform off. WP31 must either accept that profile "
                     "in the contract or switch those tools on, which costs encode speed and would need a new G1x run."
                   if not_high else "")]
    if demosaic:
        p_core = demosaic["cores"][0]
        out += [f"9. **CPU demosaic + CSC (section 6.4; WP30).** OpenCV needs {p_core['total']['median_ms']} ms per frame on a "
                f"P-core, so {demosaic['lanes_for_estimate']} lanes need about {p_core['cores_for_lanes']} P-core"
                + (f" (or {demosaic['cores'][1]['cores_for_lanes']} E-cores)" if len(demosaic["cores"]) > 1 else "")
                + ". The 3 ms target for the Rust port is realistic; CUDA demosaic stays optional."]
    out += ["", "Still open:", "",
            "- **EXT-4** (container `video` capability): G0, G1 and the NVENC half of G3. Rerun the three scripts afterwards.",
            "- **D11** (production `pip freeze`): the mp4v baseline and every cv2 reading here come from this container's cv2.",
            "- **G4** in the processing image: human-run, see `G4_HANDOFF.md`.",
            "- **WP27 / WP33**: the realistic bank and the G2-qualified preset replace the provisional ones in G1x.", ""]
    return out


def main() -> int:
    g0, g1, g1x = gl.load_result("g0"), gl.load_result("g1"), gl.load_result("g1x")
    demosaic, g3, g4dry = gl.load_result("bench_demosaic"), gl.load_result("g3"), gl.load_result("g4_local_dryrun")
    g4real = gl.load_result("g4")
    status = lambda r: r["status"] if r else "not run"  # noqa: E731
    lines = ["# WP01 environment gates: results", "",
             "Generated by `render_results.py` from `results/*.json`. Do not edit by hand; re-run the gate and re-render.", "",
             "First-pass scope (plan sections 14.3 to 14.5): G1x with plain concurrent lanes, the demosaic benchmark, G3 on "
             "libx265 and the G4 script run now. G0, G1 and the NVENC half of G3 wait for EXT-4 (the container's `video` "
             "driver capability). Skipped until a later pass: G3-SRI, the DV16 `encfail` case, and the X19 layout emulation.", "",
             *table(["Gate", "Status", "Result file"],
                    [["G0 NVENC loads", status(g0), "`results/g0.json`"],
                     ["G1 NVENC session cap and throughput", status(g1), "`results/g1.json`"],
                     ["G1x CPU lane capacity", status(g1x), "`results/g1x.json`, `results/g1x_noise_*.json`, `results/encoder_profiles.json`"],
                     ["Demosaic + CSC benchmark", status(demosaic), "`results/bench_demosaic.json`"],
                     ["G3 MKV / remux / rollover", (g3 or {}).get("status_detail") or status(g3), "`results/g3.json`"],
                     ["G3-SRI", "skipped in the first pass (X1)", ""],
                     ["G4 processing-image decode",
                      g4real["status"] if g4real else "handoff" + (f"; local dry run {g4dry['status']}" if g4dry else ""),
                      "`results/g4.json`" if g4real else "`results/g4_local_dryrun.json`"]]), ""]
    variants = [v for v in (gl.load_result(p.stem) for p in sorted(gl.RESULTS_DIR.glob("g1x_noise_*.json"))) if v]
    profiles = gl.load_result("encoder_profiles")
    variants = [v for v in (gl.load_result(p.stem) for p in sorted(gl.RESULTS_DIR.glob("g1x_noise_*.json"))) if v]
    lines += section_findings(g1, g1x, demosaic, g3, profiles, variants)
    lines += section_g0(g0) + section_g1(g1) + section_g1x(g1x) + section_g1x_noise(g1x, variants) + section_demosaic(demosaic) + section_g3(g3) + section_g4(g4dry, g4real)
    OUT.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
