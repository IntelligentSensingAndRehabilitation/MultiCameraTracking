"""WP70 driver, end to end on fake cameras (fake_pyspin + the Rust stand-in); no hardware.

Every engine run here is a simulation: the Python reference on the oracle's ``fake_pyspin`` and, for the
Rust arm, ``run_diff synth-rust``.  These tests prove the harness (schedules, gates, comparisons through
``tools/equiv``, abort and resume handling, the report), not the Rust engine.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from rust_acquisition.harness import config_scan, report, run_diff, run_python_engine

A, B, OUTSIDER = run_python_engine._A, run_python_engine._B, "24009999"
REPO_ROOT = run_python_engine._REPO_ROOT
# H5 continuous: the fake runs at 200 Hz and the reference stops about 10 rows after the request, so a stop
# requested at row 62 ends inside the third 30-row segment in both arms (never on a segment boundary).
SMALL = ["--h3-sizes", "2", "--h3-runs", "2", "--frames", "120", "--min-camera-frames", "200",
         "--bootstrap-resamples", "500", "--h5-segment-len", "30", "--h5-continuous-stop", "62", "--h5-stop-at", "40",
         "--h6-sizes", "2", "--tap-frames", "6",
         # The start latency of a fake camera is this host's scheduling jitter; with two runs per arm it must
         # not decide a test.  The margin logic itself is tested in test_wp70_bench.py.
         "--delta", "first_frame_latency_ms=1000"]


class Sim(run_python_engine._Sim):
    """A temporary root with an allocation, a rig of fake cameras and a production-like base config."""

    def __init__(self, tmp_path, **kwargs):
        super().__init__(tmp_path, **kwargs)
        self.base_config = config_scan._write_config(
            os.path.join(self.tmp, "base", "lab.yaml"), (A, B, OUTSIDER),
            gpio={"line0": "Off", "line1": "Off", "line2": "3V3_Enable", "line3": "Off"},
            extra={"acquisition-type": "max-frame",
                   "acquisition-settings": {"exposure_time": 15000, "frame_rate": 30,
                                            "chunk_data": ["FrameID", "SerialData"], "video_segment_len": 1000}})

    def environ(self, **extra):
        environ = {k: v for k, v in os.environ.items() if k not in ("CI", "MCT_PRODUCTION", "MCT_RS_ENGINE")}
        environ.update({"MCT_HW_ALLOWLIST": f"{A},{B}", "MCT_NO_HW": "1", "MCT_DATAJOINT": "off",
                        "PYTHONPATH": REPO_ROOT})
        environ.update(extra)
        return environ

    def run_diff(self, command, run_id, *argv, env=None, rust_arm="synth", timeout=600):
        full = [sys.executable, "-m", "rust_acquisition.harness.run_diff", command, "--run-id", run_id, "--root",
                self.root, "--sim-rig", self.rig, "--configs-dir", self.configs, "--base-config", self.base_config,
                "--oracle", self.oracle, "--rust-arm", rust_arm, *SMALL, *map(str, argv)]
        done = subprocess.run(full, capture_output=True, text=True, env=self.environ(**(env or {})), timeout=timeout,
                              cwd=self.tmp)
        path = os.path.join(self.root, run_id, report.JSON_NAME)
        return done, (json.load(open(path)) if os.path.isfile(path) else None)


@pytest.fixture(scope="module")
def campaign(tmp_path_factory):
    sim = Sim(tmp_path_factory.mktemp("wp70"))
    done, document = sim.run_diff("run", "full")
    return sim, done, document


def test_all_stages_pass_end_to_end_and_say_simulated(campaign):
    sim, done, document = campaign
    assert done.returncode == run_diff.EXIT_OK, done.stdout[-3000:] + done.stderr[-3000:]
    assert document["verdict"] == "PASS" and document["simulated"] is True and document["conformant"] is False
    assert {name: stage["verdict"] for name, stage in document["stages"].items()} == dict.fromkeys(
        run_diff.STAGES, "PASS")
    assert [d["id"] for d in document["deferred"]] == ["H3b", "H4c", "H4g", "D30"]
    assert document["deltas"]["first_frame_latency_ms"] == 1000.0 and document["deltas"]["frame_id_gaps"] == 1.0
    assert {"option": "delta first_frame_latency_ms", "plan": 5.0, "used": 1000.0} in document["overrides"]
    assert document["h3b_plan"]["status"] == "deferred"
    campaign_dir = os.path.join(sim.root, "full")
    assert {"REPORT.json", "REPORT.md", "REPORT.html", "configs", "arm_logs"} <= set(os.listdir(campaign_dir))
    markdown = open(os.path.join(campaign_dir, "REPORT.md")).read()
    assert "SIMULATED" in markdown.splitlines()[2] and "NOT PLAN-CONFORMANT" in markdown
    # The base config asks for line2 3V3_Enable; the allocation does not grant it, and the report says so.
    assert any("GPIO differs" in warning for warning in document["warnings"])


def test_h3_runs_abab_on_the_same_cameras_and_uses_the_equiv_tools(campaign):
    sim, _done, document = campaign
    step = document["stages"]["h3"]["steps"][0]
    assert step["serials"] == [A, B] and len(step["pairs"]) == 2
    order = [c["run_id"] for c in document["commands"] if "-h3-" in c["run_id"]]
    assert order == ["full-h3-c02-p00-py", "full-h3-c02-p00-rs", "full-h3-c02-p01-py", "full-h3-c02-p01-rs"]
    configs = {c["argv"][c["argv"].index("--config") + 1] for c in document["commands"] if "-h3-" in c["run_id"]}
    assert len(configs) == 1, "both arms of every pair use the same generated YAML"
    criteria = {c["id"]: c for c in step["criteria"]}
    assert set(criteria) == {"sample_size", *run_diff.bench.COUNTERS, "first_frame_latency_ms", "spread_p99_ms",
                             "parser_categories", "live_rules"}
    assert criteria["sample_size"]["python"] == criteria["sample_size"]["rust"] == 2 * 2 * 120
    assert "upper95" in criteria["first_frame_latency_ms"], "both arms reported the host-side start metric"
    live = step["pairs"][0]["live"]
    assert {"key_set", "exact_config", "shapes", "spread_recomputed"} <= set(live["rules_run"]) and live["ok"]
    assert criteria["parser_categories"]["detail"]["rules_run"] == ["parser_categories"]
    for pair in step["pairs"]:
        assert pair["rust"]["simulated"] is True and pair["python"]["simulated"] is False


def test_h4_h4m_h5_h6_evidence(campaign):
    sim, _done, document = campaign
    h4 = document["stages"]["h4"]["steps"]
    assert [s["label"] for s in h4] == ["c02"]
    gates = {g["id"]: g for g in h4[0]["gates"]}
    assert gates["mkv_frame_count_model"]["status"] == "pass" and "ffprobe" in h4[0]["video"]["rules_run"]
    assert gates["rx_dropped_delta_le_python"]["status"] == "pass"
    h4m = document["stages"]["h4m"]["steps"][0]
    assert h4m["extra"] == {"synth_lanes": 10, "lanes": 12}
    assert {g["id"]: g["value"] for g in h4m["gates"]}["lane_count"] == 12
    stop, continuous = document["stages"]["h5"]["steps"]
    assert 40 <= stop["checks"]["stop"]["rows"]["python"] < 120 and 40 <= stop["checks"]["stop"]["rows"]["rust"] < 120
    assert continuous["checks"]["stop"]["segments"] == {"python": 3, "rust": 3}
    assert continuous["checks"]["naming_rust"]["segments"] == continuous["checks"]["stop"]["segments"]["rust"]
    assert continuous["checks"]["records"]["count"]["python"] == continuous["checks"]["stop"]["segments"]["python"]
    rust_dir = os.path.join(sim.root, "full-h5-continuous-rs", "rust")
    assert all(name.startswith("h5continuous_") and name.endswith((".json", ".mkv")) for name in os.listdir(rust_dir))
    h6 = document["stages"]["h6"]["steps"][0]
    assert set(h6["cameras"]) == {A, B}
    for camera in h6["cameras"].values():
        assert camera["frames"] == 12 and camera["demosaic"]["rules_run"] == ["bgr_bit_exact"]
        assert camera["fidelity"]["ok"] and camera["demosaic"]["ok"]
    tap = os.path.join(sim.root, "full-h6-c02-rs", "raw_tap", f"offline_{A}")
    assert sorted(os.listdir(tap)) == ["python.mp4v.mp4", "result.json", "rust.mkv"], \
        "the large intermediate arrays are removed; the result is saved for analyze"
    # The H4 verdict includes the NVENC balance and the E2 live rule table on the pair.
    assert gates["nvenc_sessions_balanced"]["status"] == "pass" and gates["live_rules"]["status"] == "pass"
    # Confounders per run (plan H3): GainAuto as each arm wrote it.
    pair = document["stages"]["h3"]["steps"][0]["pairs"][0]
    for kind in ("python", "rust"):
        assert pair[kind]["confounders"]["gain_auto"][A]["written"] == "Continuous", kind
    assert document["probe"]["status"] == "not run" and document["refused_steps"] == []


def test_analyze_rebuilds_the_same_verdicts_without_running(campaign):
    sim, _done, document = campaign
    before = sorted(os.listdir(sim.root))
    offline = os.path.join(sim.root, "full-h6-c02-rs", "raw_tap", f"offline_{A}")
    stamps = {name: os.stat(os.path.join(offline, name)).st_mtime_ns for name in os.listdir(offline)}
    done, again = sim.run_diff("analyze", "full")
    assert done.returncode == run_diff.EXIT_OK, done.stdout[-2000:] + done.stderr[-2000:]
    assert sorted(os.listdir(sim.root)) == before, "analyze starts no engine"
    # ... and no other process either: H6's offline encode is not repeated, its saved result is read.
    assert {name: os.stat(os.path.join(offline, name)).st_mtime_ns for name in os.listdir(offline)} == stamps
    assert not [c for c in again["commands"] if c["arm"] == "rust-offline"]
    assert all(camera["reused"] and camera["ok"] for camera in again["stages"]["h6"]["steps"][0]["cameras"].values())
    # The saved videos are scored again with today's checker (in memory), not copied from result.json.
    assert all(camera["rescored"] and camera["fidelity"]["rules_run"]
               for camera in again["stages"]["h6"]["steps"][0]["cameras"].values())
    # Without the saved result analyze fails the camera; it does not start the encode.
    os.rename(os.path.join(offline, "result.json"), os.path.join(offline, "result.json.away"))
    done, third = sim.run_diff("analyze", "full")
    assert done.returncode == run_diff.EXIT_FAILED and third["stages"]["h6"]["verdict"] == "FAIL"
    assert "no saved offline result" in third["stages"]["h6"]["steps"][0]["cameras"][A]["failures"][0]
    os.rename(os.path.join(offline, "result.json.away"), os.path.join(offline, "result.json"))
    assert {n: s["verdict"] for n, s in again["stages"].items()} == {n: s["verdict"]
                                                                    for n, s in document["stages"].items()}
    # Analysing a campaign that never ran reports every stage as not run and fails.
    done, empty = sim.run_diff("analyze", "never")
    assert done.returncode == run_diff.EXIT_FAILED and empty["verdict"] == "NOT_RUN"


def test_dry_run_and_plan_touch_nothing(tmp_path):
    sim = Sim(tmp_path)
    before = sorted(os.listdir(sim.root))
    done, document = sim.run_diff("run", "dry", "--dry-run")
    assert done.returncode == run_diff.EXIT_OK, done.stderr[-2000:]
    assert document is None and sorted(os.listdir(sim.root)) == before
    assert "DRY-RUN OK" in done.stdout and "synth-rust record" in done.stdout and "--raw-tap 6" in done.stdout
    assert "--stop-after-frames 62" in done.stdout and "--synth-lanes 10" in done.stdout
    done, _ = sim.run_diff("plan", "p")
    assert done.returncode == run_diff.EXIT_OK and "h4m  r02l12" in done.stdout
    assert sorted(os.listdir(sim.root)) == before


def test_refusals_before_any_engine_starts(tmp_path):
    sim = Sim(tmp_path)
    cases = [
        (dict(env={"CI": "true"}), "CI=true"),
        (dict(env={"MCT_NO_HW": "0"}), "needs MCT_NO_HW=1"),
        (dict(env={"MCT_HW_ALLOWLIST": A}), "MCT_HW_ALLOWLIST"),
        (dict(rust_arm="cmd"), "Rust engine binary"),
        (dict(argv=["--stages", "h3,h9"]), "unknown or empty --stages"),
        (dict(argv=["--h3-sizes", "2,4"]), "4 cameras requested, 2 allocated"),
        (dict(argv=["--oracle", str(tmp_path / "no-oracle")]), "oracle tree"),
        (dict(argv=["--h5-stop-at", "500"]), "mid-trial"),
        (dict(argv=["--delta", "nonsense=1"]), "--delta 'nonsense=1'"),
    ]
    # Allocation refusals at driver level: window outside now, expired, exclusivity conflict.
    past = {"start": "2000-01-01T00:00:00+00:00", "end": "2000-01-02T00:00:00+00:00"}
    for name, change, text in (("window", {"window": past}, "window"),
                               ("expired", {"expires": "2001-01-01T00:00:00+00:00"}, "expire")):
        other = Sim(tmp_path / name, allocation=change)
        done, document = other.run_diff("run", "refused")
        assert done.returncode == run_diff.EXIT_REFUSED and document is None, (name, done.stdout[-1500:])
        assert "problem: allocation:" in done.stdout and text in done.stdout.lower(), (name, done.stdout[-1500:])
        assert sorted(os.listdir(other.root)) == ["ALLOCATION.yaml", "configs"], name
    conflict = Sim(tmp_path / "conflict")
    config_scan._write_config(os.path.join(conflict.configs, "prod.yaml"), [A, "5"])
    done, document = conflict.run_diff("run", "refused")
    assert done.returncode == run_diff.EXIT_REFUSED and document is None, done.stdout[-1500:]
    assert "problem: allocation:" in done.stdout and "prod.yaml" in done.stdout, done.stdout[-1500:]
    assert sorted(os.listdir(conflict.root)) == ["ALLOCATION.yaml", "configs"]
    for kwargs, text in cases:
        done, document = sim.run_diff("run", "refused", *kwargs.pop("argv", []), **kwargs)
        assert done.returncode == run_diff.EXIT_REFUSED, (text, done.stdout[-1500:], done.stderr[-1500:])
        assert text in done.stdout and document is None, text
    assert sorted(os.listdir(sim.root)) == ["ALLOCATION.yaml", "configs"], "a refusal creates nothing"


def test_the_stand_in_is_refused_on_hardware_and_outside_simulation(tmp_path):
    sim = Sim(tmp_path)
    # No --sim-rig: a hardware campaign.  --rust-arm synth is refused; so is the missing MCT_NO_HW=0.
    command = [sys.executable, "-m", "rust_acquisition.harness.run_diff", "run", "--run-id", "hw", "--root", sim.root,
               "--base-config", sim.base_config, "--oracle", sim.oracle, "--rust-arm", "synth"]
    done = subprocess.run(command, capture_output=True, text=True, env=sim.environ(), cwd=sim.tmp, timeout=120)
    assert done.returncode == run_diff.EXIT_REFUSED
    assert "refused on hardware" in done.stdout and "needs MCT_NO_HW=0" in done.stdout
    assert "not under /data" in done.stdout, "a hardware run root must be under /data"
    direct = [sys.executable, "-m", "rust_acquisition.harness.run_diff", "synth-rust", "record", "--oracle",
              sim.oracle, "--config", sim.config, "--run-id", "x", "--root", sim.root]
    for env in (sim.environ(MCT_NO_HW="0"), sim.environ()):
        done = subprocess.run(direct, capture_output=True, text=True, env=env, cwd=sim.tmp, timeout=120)
        assert done.returncode == run_diff.EXIT_REFUSED and "refused" in done.stderr
    assert not os.path.exists(os.path.join(sim.root, "x"))


def test_a_failed_absolute_gate_fails_h4_and_an_abort_stops_the_campaign_then_resume(tmp_path):
    sim = Sim(tmp_path)
    done, document = sim.run_diff("run", "gate", "--stages", "h4", "--synth-extra=--fault tl-missed")
    assert done.returncode == run_diff.EXIT_FAILED and document["verdict"] == "FAIL"
    gates = {g["id"]: g for g in document["stages"]["h4"]["steps"][0]["gates"]}
    assert gates["StreamMissedPacketCount_delta_zero"]["status"] == "fail"
    assert gates["StreamMissedPacketCount_delta_zero"]["value"][A] == 3

    done, document = sim.run_diff("run", "ab", "--stages", "h4,h5", "--synth-extra=--fault abort")
    assert done.returncode == run_diff.EXIT_ABORTED, done.stdout[-2000:]
    assert document["verdict"] == "ABORTED" and document["aborted"]["returncode"] == 3
    assert document["stages"]["h5"]["verdict"] == "NOT_RUN", "nothing runs after an abort"
    assert not any(name.startswith("ab-h5") for name in os.listdir(sim.root))
    assert os.path.isfile(os.path.join(sim.root, "ab-h4-c02-rs", "ABORTED.json"))

    done, document = sim.run_diff("run", "ab", "--stages", "h4,h5", "--resume")
    assert done.returncode == run_diff.EXIT_OK, done.stdout[-2000:] + done.stderr[-2000:]
    step = document["stages"]["h4"]["steps"][0]
    assert step["python"]["reused"] is True and step["rust"]["reused"] is False
    assert os.path.isfile(os.path.join(sim.root, "ab-h4-c02-rs.stale1", "ABORTED.json")), "the evidence is kept"


def test_a_stop_file_ends_the_campaign_between_runs(tmp_path):
    sim = Sim(tmp_path)
    os.makedirs(os.path.join(sim.root, "stp"))
    open(os.path.join(sim.root, "stp", run_diff.STOP_NAME), "w").close()
    done, document = sim.run_diff("run", "stp", "--stages", "h4,h5")
    assert done.returncode == run_diff.EXIT_FAILED and document["verdict"] == "INCOMPLETE"
    assert "STOP file" in document["stopped"] and not os.path.exists(os.path.join(sim.root, "stp-h4-c02-py"))


def test_naming_and_records_checks(tmp_path):
    rec = tmp_path / "rec"
    rec.mkdir()
    for stamp in ("20260101_000000", "20260101_000005"):
        (rec / f"t_{stamp}.json").write_text(json.dumps({"serials": [A], "timestamps": [[1]]}))
        (rec / f"t_{stamp}.{A}.mkv").write_bytes(b"")
    good = run_diff.naming_check(str(rec), "t", "mkv")
    assert good == {"ok": True, "failures": [], "segments": 2, "segment_steps_s": [5]}
    (rec / f"t_20260101_000005.{A}.mkv").unlink()
    (rec / "t_20260101_000005.x.mp4").write_bytes(b"")
    bad = run_diff.naming_check(str(rec), "t", "mkv")
    assert not bad["ok"] and any("missing video" in f for f in bad["failures"])
    assert any("unexpected files" in f for f in bad["failures"])
    assert not run_diff.naming_check(str(rec), "other", "mkv")["ok"]

    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps([{"filename": "x", "timestamp_spread": 0.1, "frame_skip_count": 0}]))
    b.write_text(json.dumps([{"filename": "y", "timestamp_spread": 1, "frame_skip_count": 0}]))
    assert run_diff.records_check(str(a), str(b))["ok"], "int vs float numbers are the same kind"
    b.write_text(json.dumps([{"filename": "y", "frame_skip_count": 0, "timestamp_spread": 0.2}]))
    assert "keys" in run_diff.records_check(str(a), str(b))["failures"][0]
    b.write_text(json.dumps([]))
    assert "1 record(s), rust 0" in run_diff.records_check(str(a), str(b))["failures"][0]
    assert not run_diff.records_check(str(a), str(tmp_path / "none.json"))["ok"]


def test_worst_verdict():
    assert run_diff.worst(["PASS", "PASS"]) == "PASS" and run_diff.worst([]) == "NOT_RUN"
    assert run_diff.worst(["PASS", "NOT_RUN"]) == "INCOMPLETE" and run_diff.worst(["NOT_RUN"]) == "NOT_RUN"
    assert run_diff.worst(["PASS", "FAIL", "NOT_RUN"]) == "FAIL" and run_diff.worst(["FAIL", "ABORTED"]) == "ABORTED"
    assert run_diff.worst(["REFUSED"]) == "REFUSED" and run_diff.worst(["PASS", "REFUSED"]) == "INCOMPLETE"
    assert run_diff.worst(["PLANNED", "REFUSED"]) == "INCOMPLETE" and run_diff.worst(["PLANNED"]) == "PLANNED"
    assert run_diff.worst(["REFUSED", "NOT_RUN"]) == "REFUSED" and run_diff.worst(["FAIL", "REFUSED"]) == "FAIL"
