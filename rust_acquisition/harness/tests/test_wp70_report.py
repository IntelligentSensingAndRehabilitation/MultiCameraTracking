"""WP70 report rendering (pure)."""
from __future__ import annotations

import json
from html.parser import HTMLParser

from rust_acquisition.harness import report

DOC = {
    "run_id": "r1", "verdict": "FAIL", "mode": "hardware", "rust_arm": "cmd", "simulated": False, "dry_run": False,
    "started": "2026-12-09T00:00:00Z", "finished": "2026-12-09T01:00:00Z", "serials": ["1", "2"], "fps": 30.0,
    "base_config": "/configs/x.yaml", "conformant": True, "overrides": [], "problems": [],
    "warnings": ["GPIO differs <from> the base | config"],
    "deltas": {"frame_id_gaps": 1.0}, "deltas_status": "proposed in plan D9b; not yet confirmed by the owner",
    "deferred": [{"id": "H3b", "what": "crossover", "why": "plan §14.3"}],
    "plan": {"estimate_s": 5940, "overhead_s_per_arm": 60.0, "fps": 30.0,
             "stages": {"h4": [{"label": "c06", "serials": ["1"] * 6, "frames": 1000, "arms": 2, "estimate_s": 187,
                                "refusal": "6 cameras (> 4) need a window"}]}},
    "stages": {
        "h3": {"verdict": "PASS", "steps": [{
            "label": "c02", "serials": ["1", "2"], "frames": 1000, "runs_per_arm": 15, "verdict": "PASS",
            "criteria": [{"id": "frame_id_gaps", "unit": "per 1e4 camera-frames", "python": 0.0, "rust": 0.0,
                          "difference": 0.0, "upper95": 0.0, "margin": 1.0, "pass": True},
                         {"id": "first_frame_latency_ms", "unit": "ms (median)", "margin": 5.0, "pass": False,
                          "missing": "an engine did not report first_frame_latency_ns"}],
            "pairs": [{"pair": 0, "live": {"ok": False, "failed_rules": ["key_set"]},
                       "python": {"run_id": "a", "metrics": {"rows": 1000, "camera_frames": 2000, "frame_id_gaps": 0,
                                                             "placeholders": 0, "incomplete_frames": 0,
                                                             "spread_ms": {"p99": 0.01}}},
                       "rust": {"run_id": "b", "metrics": {"rows": 1000, "camera_frames": 2000}}}]}]},
        "h4": {"verdict": "FAIL", "steps": [{
            "label": "c02", "serials": ["1", "2"], "frames": 1000, "runs_per_arm": 1, "verdict": "FAIL",
            "gates": [{"id": "StreamMissedPacketCount_delta_zero", "kind": "absolute", "value": {"1": 3, "2": 0},
                       "limit": 0, "status": "fail", "pass": False, "note": ""},
                      {"id": "discovery_calls_zero", "kind": "absolute", "value": None, "limit": 0,
                       "status": "missing", "pass": False, "note": "REPORT.json has no x"}]},
            {"label": "c06", "serials": ["1"] * 6, "frames": 1000, "runs_per_arm": 1, "verdict": "NOT_RUN",
             "refusal": "6 cameras (> 4) need a window"}]},
        "h5": {"verdict": "PASS", "steps": [{
            "label": "stop", "serials": ["1", "2"], "frames": 1000, "runs_per_arm": 1, "verdict": "PASS",
            "checks": {"live": {"ok": True, "failures": [], "tolerated": ["x"]},
                       "stop": {"ok": True, "failures": [], "rows": {"python": 310, "rust": 305}}}}]},
        "h6": {"verdict": "PASS", "steps": [{
            "label": "c02", "serials": ["1", "2"], "frames": 100, "runs_per_arm": 1, "verdict": "PASS",
            "ffprobe_contract": {"ok": True, "failures": []},
            "cameras": {"1": {"ok": True, "pixel_format": "BayerRG8", "frames": 60, "demosaic": {"ok": True},
                              "fidelity": {"ok": True}, "failures": []}}}]}},
    "probe": {"status": "compared", "pass": True, "changed": {}},
}


class _Balanced(HTMLParser):
    VOID = {"meta", "br"}

    def __init__(self):
        super().__init__()
        self.stack, self.text = [], []

    def handle_starttag(self, tag, attrs):
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        assert self.stack and self.stack.pop() == tag, tag

    def handle_data(self, data):
        self.text.append(data)


def test_markdown_states_caveats_criteria_gates_and_deferred_tests():
    text = report.render_md(DOC)
    assert text.startswith("# WP70 multi-camera differential: r1: FAIL")
    assert "proposed in plan D9b" in text and "SIMULATED" not in text and "NOT PLAN-CONFORMANT" not in text
    assert "| frame_id_gaps | per 1e4 camera-frames | 0 | 0 | 0 | 0 | 1 | pass |" in text
    assert "MISSING" in text and "an engine did not report first_frame_latency_ns" in text
    assert "| StreamMissedPacketCount_delta_zero | absolute | 1: 3, 2: 0 | 0 | FAIL |" in text
    assert "Not run: 6 cameras (> 4) need a window" in text and "FAIL: key_set" in text
    assert "tolerated in the final file" in text and "| H3b | crossover | plan §14.3 |" in text
    assert "GPIO differs <from> the base | config" in text
    assert "estimate 1 h 39 min" in text and "non-allowlisted cameras unchanged" in text


def test_simulated_and_overridden_runs_say_so_first():
    doc = dict(DOC, simulated=True, overrides=[{"option": "frames", "plan": 1000, "used": 60}], dry_run=True)
    lines = report.render_md(doc).splitlines()
    assert lines[2].startswith("- SIMULATED") and lines[3].startswith("- DRY RUN")
    assert "frames = 60, plan 1000" in lines[4]
    assert "(SIMULATED)" in report.render_summary(doc)


def test_html_is_balanced_escaped_and_marks_failures():
    text = report.render_html(DOC)
    parser = _Balanced()
    parser.feed(text)
    assert parser.stack == [] and text.startswith("<!DOCTYPE html>")
    assert "GPIO differs &lt;from&gt; the base | config" in text and "<from>" not in text
    assert '<td class="fail">FAIL</td>' in text and '<td class="fail">MISSING</td>' in text
    assert '<td class="pass">pass</td>' in text and "prefers-color-scheme" in text


def test_write_all_and_cli_rerender(tmp_path):
    paths = report.write_all(DOC, str(tmp_path / "campaign"))
    assert sorted(p.name for p in (tmp_path / "campaign").iterdir()) == ["REPORT.html", "REPORT.json", "REPORT.md"]
    assert json.loads(open(paths["REPORT.json"]).read())["run_id"] == "r1"
    (tmp_path / "campaign" / "REPORT.md").unlink()
    assert report.main([str(tmp_path / "campaign")]) == 0
    assert (tmp_path / "campaign" / "REPORT.md").read_text().startswith("# WP70")
    assert report.main([str(tmp_path / "nothing")]) == 2 and report.main([]) == 2


def test_refused_steps_aborts_probe_gaps_and_gain_auto_are_rendered():
    doc = json.loads(json.dumps(DOC))
    doc.update(
        verdict="ABORTED", refused_steps=["h4 c02: `rs_engine ... --dry-run` for r1-h4-c02-rs: exit 2: not implemented"],
        aborted={"stage": "h3", "arm": "r1-h3-c02-p01-py (python)", "returncode": -9, "aborted_json": None,
                 "reason": "the arm exceeded --arm-timeout 900 s; the arm ignored SIGINT and SIGTERM and was KILLED",
                 "note": "the arm wrote NO ABORTED.json, so restore and release are NOT confirmed"},
        probe={"status": "partial", "pass": False, "changed": {}, "arms_compared": 3,
               "arms_not_probed": ["r1-h3-c02-p01-py"], "note": "the probe failed after 1 arm(s)"})
    pair = doc["stages"]["h3"]["steps"][0]["pairs"][0]
    pair["python"]["confounders"] = {"gain_auto": {"1": {"found": "Off", "written": "Continuous"},
                                                   "2": {"written": "Continuous"}}}
    doc["stages"]["h4"]["steps"][1]["verdict"] = "REFUSED"
    text = report.render_md(doc)
    assert "## Refused steps (not run; no camera was touched for them)" in text
    assert "- h4 c02: `rs_engine ... --dry-run` for r1-h4-c02-rs: exit 2: not implemented" in text
    assert "was KILLED. the arm wrote NO ABORTED.json, so restore and release are NOT confirmed" in text
    assert "Probe before the campaign and after every arm: partial" in text
    assert "Not probed after: r1-h3-c02-p01-py" in text
    assert "| GainAuto py / rs |" in text and "| Continuous / not reported |" in text
    summary = report.render_summary(doc)
    assert "refused step: h4 c02" in summary and "ABORTED at r1-h3-c02-p01-py (python)" in summary
    assert "NOT confirmed" in summary
    good = dict(doc, probe={"status": "compared", "pass": True, "changed": {}, "arms_compared": 46})
    assert "non-allowlisted cameras unchanged after each of 46 arm(s)" in report.render_md(good)
    html_text = report.render_html(doc)
    parser = _Balanced()
    parser.feed(html_text)
    assert parser.stack == []
