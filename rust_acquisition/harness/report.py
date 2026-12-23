"""WP70 report writer: ``REPORT.json`` -> ``REPORT.md`` and ``REPORT.html`` (plan §11 WP70).

Pure rendering of the document :mod:`run_diff` builds; no camera, no network.

    python3 -m rust_acquisition.harness.report <campaign dir or REPORT.json>

re-renders the Markdown and HTML next to an existing ``REPORT.json``.

What every rendering states, before any number: whether the run was a
simulation (then it proves the harness, not the engine), whether the plan's
parameters were changed (then it is not a plan-conformant result), that the
non-inferiority margins are the values proposed in D9b until the owner confirms
them, and which tests are deferred in v1.

Tests: ``rust_acquisition/harness/tests/test_wp70_report.py``.
"""
from __future__ import annotations

import html
import json
import os
import sys
from typing import Any, Mapping, Optional, Sequence

JSON_NAME, MD_NAME, HTML_NAME = "REPORT.json", "REPORT.md", "REPORT.html"
STAGE_TITLES = {
    "h3": "H3 scheduled start and sync (sequential ABAB, non-inferiority)",
    "h4": "H4 throughput ramp (absolute gates for Rust, relative to Python)",
    "h4m": "H4m mixed rig (real cameras + SynthSpin lanes)",
    "h5": "H5 stop and continuous",
    "h6": "H6 video (raw tap through both paths, offline)",
}


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, Mapping):
        return ", ".join(f"{k}: {_fmt(v)}" for k, v in value.items()) or "-"
    if isinstance(value, (list, tuple)):
        return ", ".join(_fmt(v) for v in value) or "-"
    return str(value)


def _duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "-"
    minutes = int(round(seconds / 60))
    return f"{minutes // 60} h {minutes % 60:02d} min" if minutes >= 60 else f"{minutes} min"


# --------------------------------------------------------------------------------------
# A neutral block model: ("h", level, text) | ("p", text) | ("table", header, rows) | ("list", items)
# --------------------------------------------------------------------------------------


def _caveats(report: Mapping) -> list:
    out = []
    if report.get("simulated"):
        out.append("SIMULATED: this run used fake cameras and/or the stand-in for the Rust engine. It proves the "
                   "harness, not the engine, and is not evidence for any hardware criterion.")
    if report.get("dry_run"):
        out.append("DRY RUN: nothing was executed; the stages below are the plan.")
    if report.get("overrides"):
        out.append("NOT PLAN-CONFORMANT: parameters differ from the plan ("
                   + "; ".join(f"{o['option']} = {_fmt(o['used'])}, plan {_fmt(o['plan'])}"
                               for o in report["overrides"]) + ").")
    out.append(f"Non-inferiority margins: {report.get('deltas_status', 'unknown status')}.")
    return out


def _arm_cells(arm: Optional[Mapping]) -> list:
    if not arm:
        return ["-"] * 6
    m = arm.get("metrics") or {}
    return [m.get("rows"), m.get("camera_frames"), m.get("frame_id_gaps"), m.get("placeholders"),
            m.get("incomplete_frames"), (m.get("spread_ms") or {}).get("p99")]


def _gain(pair: Mapping) -> str:
    """The GainAuto confounder of a pair: the values each arm wrote (or found), per arm."""
    cells = []
    for kind in ("python", "rust"):
        per_camera = ((pair.get(kind) or {}).get("confounders") or {}).get("gain_auto") or {}
        values = sorted({str(v.get("written", v.get("reported", v.get("found")))) for v in per_camera.values()
                         if isinstance(v, Mapping)})
        cells.append("/".join(values) or "not reported")
    return " / ".join(cells)


def _check_rows(checks: Mapping) -> list:
    rows = []
    for name, check in checks.items():
        detail = "; ".join(check.get("failures") or [])[:300] or _fmt(
            {k: v for k, v in check.items() if k in ("rows", "segments", "count")})
        if check.get("tolerated"):
            detail += f" (tolerated in the final file, stop row is interleaving-dependent: {len(check['tolerated'])} "\
                      "shapes finding(s))"
        rows.append([name, "pass" if check.get("ok") else "FAIL", detail])
    return rows


def _excused_notes(criterion: Mapping) -> list:
    """The notes of a criterion that a checker reading did not count (``parser_parity``: "not counted")."""
    return [n for n in ((criterion.get("detail") or {}).get("notes") or []) if "not counted" in str(n)]


def _verdict_cell(stage: Mapping) -> str:
    """A stage verdict, flagged when it rests on findings a checker reading excused."""
    excused = [f"{step.get('label')} {c['id']}" for step in stage.get("steps", []) or []
               for c in step.get("criteria", []) or [] if _excused_notes(c)]
    verdict = str(stage.get("verdict"))
    return verdict + (f" (checker reading excuses findings in {', '.join(excused)}; see the stage section)"
                      if excused else "")


def _stage_blocks(name: str, stage: Mapping) -> list:
    blocks: list = [("h", 2, f"{STAGE_TITLES.get(name, name)}: {stage.get('verdict')}")]
    if stage.get("reason"):
        blocks.append(("p", f"Reason: {stage['reason']}"))
    for step in stage.get("steps", []):
        title = (f"{name} {step.get('label')}: {len(step.get('serials', []))} camera(s), {step.get('frames')} frames, "
                 f"{step.get('runs_per_arm')} run(s) per arm: {step.get('verdict')}")
        blocks.append(("h", 3, title))
        blocks.append(("p", "Cameras: " + ", ".join(step.get("serials", []))))
        if step.get("refusal"):
            blocks.append(("p", f"Not run: {step['refusal']}"))
        if step.get("stopped_early"):
            blocks.append(("p", f"Stopped early: {step['stopped_early']}"))
        if step.get("criteria"):
            rows, excused = [], []
            for c in step["criteria"]:
                result = "pass" if c.get("pass") else ("MISSING" if c.get("missing") else "FAIL")
                # A checker reinterpretation (parser_parity: "not counted") must be visible in the row itself.
                notes = _excused_notes(c)
                if notes:
                    result += f" ({len(notes)} excused by checker reading, see below)"
                    excused += [f"{c['id']}: {n}" for n in notes]
                rows.append([c["id"], c.get("unit"), c.get("python"), c.get("rust"), c.get("difference"),
                             c.get("upper95"), c.get("margin"), result])
            blocks.append(("table", ["criterion", "unit", "Python", "Rust", "Rust - Python", "upper 95%", "margin",
                                     "result"], rows))
            if excused:
                blocks.append(("list", excused))
            missing = [f"{c['id']}: {c['missing']}" for c in step["criteria"] if c.get("missing")]
            if missing:
                blocks.append(("list", missing))
        if step.get("pairs"):
            rows = [[p["pair"], *_arm_cells(p.get("python"))[1:], *_arm_cells(p.get("rust"))[1:],
                     "pass" if p["live"]["ok"] else "FAIL: " + ", ".join(p["live"]["failed_rules"]),
                     _gain(p)]
                    for p in step["pairs"]]
            blocks.append(("table", ["pair", "py cam-frames", "py gaps", "py placeholders", "py incomplete",
                                     "py spread p99 ms", "rs cam-frames", "rs gaps", "rs placeholders",
                                     "rs incomplete", "rs spread p99 ms", "live rules", "GainAuto py / rs"], rows))
            if step.get("missing_pairs"):
                blocks.append(("p", f"{step['missing_pairs']} pair(s) missing."))
        if step.get("gates"):
            result = {"pass": "pass", "fail": "FAIL", "missing": "MISSING", "warn": "WARN"}
            rows = [[g["id"], g["kind"], _fmt(g.get("value"))[:160], _fmt(g.get("limit"))[:80],
                     result[g["status"]], g.get("note", "")]
                    for g in step["gates"]]
            blocks.append(("table", ["gate", "kind", "value", "limit", "result", "note"], rows))
        if step.get("checks"):
            blocks.append(("table", ["check", "result", "detail"], _check_rows(step["checks"])))
        if step.get("cameras"):
            rows = [[serial, cam.get("pixel_format"), cam.get("frames"),
                     "pass" if (cam.get("demosaic") or {}).get("ok") else "FAIL",
                     "pass" if (cam.get("fidelity") or {}).get("ok") else "FAIL",
                     "; ".join(cam.get("failures") or [])[:300]] for serial, cam in step["cameras"].items()]
            blocks.append(("table", ["camera", "pixel format", "tapped frames", "demosaic bit-exact",
                                     "fidelity (PSNR/SSIM, >= mp4v)", "detail"], rows))
            contract = step.get("ffprobe_contract") or {}
            blocks.append(("p", "ffprobe contract and frame-count model on the recorded files: "
                           + ("pass" if contract.get("ok") else "FAIL " + "; ".join(contract.get("failures") or []))))
        for kind in ("python", "rust"):
            arm = step.get(kind)
            if arm and not step.get("pairs"):
                cells = _arm_cells(arm)
                blocks.append(("p", f"{kind}: run {arm['run_id']}, rows {_fmt(cells[0])}, camera-frames "
                               f"{_fmt(cells[1])}, gaps {_fmt(cells[2])}, placeholders {_fmt(cells[3])}, host deltas "
                               f"{_fmt(arm.get('host_delta'))}"
                               + (" [simulated engine]" if arm.get("simulated") else "")))
    return blocks


def blocks_of(report: Mapping) -> list:
    blocks: list = [("h", 1, f"WP70 multi-camera differential: {report.get('run_id')}: {report.get('verdict')}")]
    blocks.append(("list", _caveats(report)))
    blocks.append(("table", ["field", "value"], [
        ["mode", report.get("mode")], ["Rust arm", report.get("rust_arm")], ["started", report.get("started")],
        ["finished", report.get("finished")], ["base config", report.get("base_config")],
        ["cameras", _fmt(report.get("serials"))], ["frame rate", report.get("fps")],
        ["plan-conformant", report.get("conformant")]]))
    if report.get("problems"):
        blocks += [("h", 2, "Refused"), ("list", list(report["problems"]))]
    if report.get("aborted"):
        a = report["aborted"]
        blocks += [("h", 2, "Aborted"), ("p", f"Stage {a['stage']}, arm {a['arm']}, exit {a['returncode']}: "
                                         f"{a['reason']}. {a.get('note', '')}")]
    if report.get("stopped"):
        blocks += [("h", 2, "Stopped between runs"), ("p", report["stopped"])]
    if report.get("refused_steps"):
        blocks += [("h", 2, "Refused steps (not run; no camera was touched for them)"),
                   ("list", list(report["refused_steps"]))]
    if report.get("warnings"):
        blocks += [("h", 2, "Warnings"), ("list", list(report["warnings"]))]
    stages = report.get("stages") or {}
    if stages:
        blocks.append(("h", 2, "Stage verdicts"))
        blocks.append(("table", ["stage", "verdict"], [[STAGE_TITLES.get(n, n), _verdict_cell(s)]
                                                       for n, s in stages.items()]))
    plan = report.get("plan") or {}
    if plan.get("stages"):
        rows = [[stage, row.get("label"), len(row.get("serials", [])), row.get("frames"), row.get("arms"),
                 _duration(row.get("estimate_s")), row.get("refusal") or ""]
                for stage, steps in plan["stages"].items() for row in steps]
        blocks += [("h", 2, f"Schedule (estimate {_duration(plan.get('estimate_s'))}, "
                            f"{plan.get('overhead_s_per_arm')} s overhead per arm at {plan.get('fps')} fps)"),
                   ("table", ["stage", "step", "cameras", "frames", "engine runs", "estimate", "refused"], rows)]
    for name, stage in stages.items():
        blocks += _stage_blocks(name, stage)
    probe = report.get("probe")
    if probe:
        text = (f"Probe before the campaign and after every arm: {probe.get('status')}; "
                + (f"non-allowlisted cameras unchanged after each of {_fmt(probe.get('arms_compared'))} arm(s)"
                   if probe.get("pass") and probe.get("status") == "compared"
                   else _fmt(probe.get("changed") or probe.get("note"))))
        if probe.get("arms_not_probed"):
            text += f". Not probed after: {_fmt(probe['arms_not_probed'])}"
        blocks += [("h", 2, "Non-allowlisted cameras"), ("p", text)]
    blocks.append(("h", 2, "Deferred in v1 (not run)"))
    blocks.append(("table", ["test", "what", "reason"], [[d["id"], d["what"], d["why"]]
                                                         for d in report.get("deferred", [])]))
    blocks.append(("h", 2, "Margins"))
    blocks.append(("table", ["quantity", "margin"], [[k, v] for k, v in (report.get("deltas") or {}).items()]))
    return blocks


# --------------------------------------------------------------------------------------
# Renderers
# --------------------------------------------------------------------------------------


def _md_cell(value: Any) -> str:
    return _fmt(value).replace("|", "\\|").replace("\n", " ")


def render_md(report: Mapping) -> str:
    lines: list = []
    for block in blocks_of(report):
        if block[0] == "h":
            lines += ["#" * block[1] + " " + block[2], ""]
        elif block[0] == "p":
            lines += [block[1], ""]
        elif block[0] == "list":
            lines += [f"- {item}" for item in block[1]] + [""]
        elif block[0] == "table":
            lines.append("| " + " | ".join(block[1]) + " |")
            lines.append("|" + "---|" * len(block[1]))
            lines += ["| " + " | ".join(_md_cell(c) for c in row) + " |" for row in block[2]]
            lines.append("")
    return "\n".join(lines)


_CSS = """
body{font:14px/1.45 system-ui,sans-serif;margin:2rem auto;max-width:1100px;padding:0 1rem;color:#1c1c1c;background:#fff}
h1{font-size:1.45rem}h2{font-size:1.15rem;margin-top:2rem;border-bottom:1px solid #ccc;padding-bottom:.2rem}
h3{font-size:1rem;margin-top:1.4rem}
.wrap{overflow-x:auto}table{border-collapse:collapse;margin:.5rem 0}
th,td{border:1px solid #c8c8c8;padding:.25rem .5rem;text-align:left;vertical-align:top;font-variant-numeric:tabular-nums}
th{background:#f0f0f0}.fail{color:#a40000;font-weight:600}.pass{color:#1a6b1a}
@media (prefers-color-scheme:dark){body{background:#161616;color:#e6e6e6}th{background:#2a2a2a}
th,td{border-color:#444}h2{border-color:#444}.fail{color:#ff8a80}.pass{color:#8bd48b}}
"""


def _html_cell(value: Any) -> str:
    text = _fmt(value)
    css = ("fail" if text.startswith(("FAIL", "MISSING", "ABORTED", "REFUSED")) else
           "pass" if text in ("pass", "PASS") else "")
    return f"<td class=\"{css}\">{html.escape(text)}</td>" if css else f"<td>{html.escape(text)}</td>"


def render_html(report: Mapping) -> str:
    parts = ["<!DOCTYPE html>", "<html lang=\"en\"><head><meta charset=\"utf-8\">",
             "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">",
             f"<title>WP70 {html.escape(str(report.get('run_id')))}: {html.escape(str(report.get('verdict')))}</title>",
             f"<style>{_CSS}</style></head><body>"]
    for block in blocks_of(report):
        if block[0] == "h":
            parts.append(f"<h{block[1]}>{html.escape(block[2])}</h{block[1]}>")
        elif block[0] == "p":
            parts.append(f"<p>{html.escape(block[1])}</p>")
        elif block[0] == "list":
            parts.append("<ul>" + "".join(f"<li>{html.escape(str(item))}</li>" for item in block[1]) + "</ul>")
        elif block[0] == "table":
            head = "".join(f"<th>{html.escape(str(h))}</th>" for h in block[1])
            body = "".join("<tr>" + "".join(_html_cell(c) for c in row) + "</tr>" for row in block[2])
            parts.append(f"<div class=\"wrap\"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>")
    parts.append("</body></html>")
    return "\n".join(parts) + "\n"


def render_summary(report: Mapping) -> str:
    """A few lines for the terminal."""
    lines = [f"[wp70] {report.get('run_id')}: {report.get('verdict')}"
             + (" (SIMULATED)" if report.get("simulated") else "")]
    for name, stage in (report.get("stages") or {}).items():
        lines.append(f"[wp70]   {name}: {stage.get('verdict')}"
                     + (f" ({stage['reason']})" if stage.get("reason") else ""))
    plan = report.get("plan") or {}
    if plan.get("estimate_s") is not None:
        lines.append(f"[wp70]   estimated duration {_duration(plan['estimate_s'])}")
    lines += [f"[wp70]   refused step: {r}" for r in report.get("refused_steps", [])]
    if report.get("aborted"):
        lines.append(f"[wp70]   ABORTED at {report['aborted'].get('arm')}: {report['aborted'].get('reason')}")
        lines.append(f"[wp70]   {report['aborted'].get('note')}")
    lines += [f"[wp70]   warning: {w}" for w in report.get("warnings", [])]
    lines += [f"[wp70]   problem: {p}" for p in report.get("problems", [])]
    return "\n".join(lines)


def write_all(report: Mapping, directory: str) -> dict:
    """Write ``REPORT.json``, ``REPORT.md`` and ``REPORT.html`` into ``directory`` (atomically, each)."""
    os.makedirs(directory, exist_ok=True)
    texts = {JSON_NAME: json.dumps(report, indent=1, default=repr) + "\n", MD_NAME: render_md(report),
             HTML_NAME: render_html(report)}
    paths = {}
    for name, text in texts.items():
        paths[name] = path = os.path.join(directory, name)
        with open(path + ".tmp", "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(path + ".tmp", path)
    return paths


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0] in ("-h", "--help"):
        print("usage: python3 -m rust_acquisition.harness.report <campaign dir | REPORT.json>", file=sys.stderr)
        return 2
    path = os.path.join(argv[0], JSON_NAME) if os.path.isdir(argv[0]) else argv[0]
    try:
        with open(path, "r", encoding="utf-8") as handle:
            report = json.load(handle)
    except (OSError, ValueError) as exc:
        print(f"report: {exc}", file=sys.stderr)
        return 2
    directory = os.path.dirname(os.path.abspath(path))
    for name, text in ((MD_NAME, render_md(report)), (HTML_NAME, render_html(report))):
        with open(os.path.join(directory, name), "w", encoding="utf-8") as handle:
            handle.write(text)
    print(render_summary(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
