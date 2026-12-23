"""Single-camera acceptance (``harness/single_cam.py``): E2 and §6.5 on a simulated Rust trial."""
from __future__ import annotations

import json
import os

from rust_acquisition.harness import settings_diff as sd, single_cam
from rust_acquisition.harness.tests.test_wp61_simlib import A, Sim

FRAMES = "45"


def single(sim, run_id, *extra, env=None):
    return sim.module("single_cam", "--run-id", run_id, *sim.sim_args(), "--base-config", sim.base_config,
                      "--oracle", sim.oracle, "--frames", FRAMES, *extra, env=env)


def test_dry_run_and_synthesised_rust_trial(tmp_path):
    sim = Sim(tmp_path)
    before = sorted(os.listdir(sim.root))
    dry = single(sim, "sc", "--dry-run", "--rs-engine", sim.fake_rs_engine())
    assert dry.returncode == sd.EXIT_OK, dry.stdout + dry.stderr
    assert "DRY-RUN OK" in dry.stdout and dry.stdout.count("would run [") == 2
    assert "--name rec --video mkv --codec h265" in dry.stdout
    assert sorted(os.listdir(sim.root)) == before, "a dry run writes nothing"

    proc = single(sim, "sc", "--rust-arm", "synth")
    assert proc.returncode == sd.EXIT_OK, proc.stdout + proc.stderr[-3000:]
    report = sim.load("sc", single_cam.REPORT_NAME)
    assert report["verdict"] == "SIMULATED" and report["schema"] == single_cam.SCHEMA
    step = report["steps"][0]
    assert step["serial"] == A and set(step["checks"]) == {"arms", "restore", "rows", "e2", "video", "jumbo"}
    assert all(check["ok"] for check in step["checks"].values())
    assert step["checks"]["rows"]["rows"] == int(FRAMES) and step["checks"]["rows"]["frame_id_gaps"] == 0
    assert "PASS" in step["checks"]["e2"]["output"] and "PASS" in step["checks"]["video"]["output"]
    assert step["checks"]["e2"]["reference"].endswith(os.path.join("sc-py", "python"))
    assert sorted(os.listdir(step["rust_trial"])) == [f"rec.{A}.mkv", "rec.json"]
    assert len(report["not_covered"]) == 3
    video = next(c["argv"] for c in report["commands"] if c["arm"] == "video")
    assert video[video.index("--codec") + 1] == "h265" and "--fps" in video and "--size" in video


def test_rust_command_pass_then_engine_defects_fail(tmp_path):
    sim = Sim(tmp_path)
    proc = single(sim, "ok", "--rs-engine", sim.fake_rs_engine())
    assert proc.returncode == sd.EXIT_OK, proc.stdout + proc.stderr[-3000:]
    report = sim.load("ok", single_cam.REPORT_NAME)
    assert report["verdict"] == "PASS" and [c["arm"] for c in report["commands"]][:2] == ["ok-py", "ok-rs"]
    # The engine wrote its trial next to REPORT.json, as rs_engine does (<run>/<name>.json,
    # <run>/<name>.<serial>.mkv); the driver checked a directory that holds the trial and nothing else.
    step = report["steps"][0]
    rs_dir = os.path.join(sim.root, "ok-rs")
    assert {"REPORT.json", "rec.json", f"rec.{A}.mkv", "rust_write_log.jsonl"} <= set(os.listdir(rs_dir))
    assert step["rust_trial_files"] == [f"rec.{A}.mkv", "rec.json"]
    assert step["rust_trial"] == os.path.join(rs_dir, "rust")
    assert sorted(os.listdir(step["rust_trial"])) == [f"rec.{A}.mkv", "rec.json"]
    assert os.path.samefile(os.path.join(rs_dir, "rec.json"), os.path.join(step["rust_trial"], "rec.json"))
    assert set(step["checks"]) == {"arms", "restore", "rows", "e2", "video", "jumbo"}
    rust = next(c["argv"] for c in report["commands"] if c["arm"] == "ok-rs")
    assert rust[1] == "record" and rust[rust.index("--name") + 1] == "rec"

    # rs_engine's other way to place the trial, --recording <run>/rust/rec, is found as well.
    proc = single(sim, "rec", "--rs-engine", sim.fake_rs_engine(), "--reference", "none", "--rust-cmd",
                  sd.DEFAULT_RUST_CMD + " --recording {recording} --video mkv --codec {codec}")
    assert proc.returncode == sd.EXIT_OK, proc.stdout + proc.stderr[-3000:]
    step = sim.load("rec", single_cam.REPORT_NAME)["steps"][0]
    assert step["rust_trial_files"] == [] and sorted(os.listdir(step["rust_trial"])) == [f"rec.{A}.mkv", "rec.json"]
    assert step["python_run"] is None and "invariants only" in step["checks"]["e2"]["note"]

    # An engine command line that records no video leaves a sidecar but no MKV: the video check fails;
    # one that rs_engine rejects (an unknown option) stops at the Rust arm with exit 2.
    no_video = single_cam.DEFAULT_RUST_CMD.replace("--video mkv", "--video none")
    proc = single(sim, "nov", "--rs-engine", sim.fake_rs_engine(), "--rust-cmd", no_video)
    assert proc.returncode == sd.EXIT_FAILED, proc.stdout + proc.stderr[-3000:]
    checks = sim.load("nov", single_cam.REPORT_NAME)["steps"][0]["checks"]
    assert not checks["video"]["ok"] and checks["rows"]["ok"] and checks["e2"]["ok"] and checks["restore"]["ok"]
    assert os.listdir(os.path.join(sim.root, "nov-rs", "rust")) == ["rec.json"]
    proc = single(sim, "old", "--rs-engine", sim.fake_rs_engine(), "--reference", "none", "--rust-cmd",
                  sd.DEFAULT_RUST_CMD + " --no-such-option x")
    assert proc.returncode == sd.EXIT_ABORTED and "the rust arm exited with status 2" in proc.stdout

    # The engine's MKV is two frames short of total_acquired: the §6.5 frame-count model fails.
    proc = single(sim, "short", "--rs-engine", sim.fake_rs_engine("drop-frames:2"))
    assert proc.returncode == sd.EXIT_FAILED, proc.stdout + proc.stderr[-3000:]
    checks = sim.load("short", single_cam.REPORT_NAME)["steps"][0]["checks"]
    assert not checks["video"]["ok"] and "frame_count_model" in checks["video"]["output"]
    assert checks["e2"]["ok"] and checks["rows"]["ok"]

    # An earlier Python trial as the reference, a wrong codec expectation, and a restore-less engine report.
    reference = os.path.join(sim.root, "ok-py", "python")
    proc = single(sim, "ref", "--rs-engine", sim.fake_rs_engine("no-restore"), "--reference", reference,
                  "--codec", "h264", "--oracle", os.path.join(sim.tmp, "not-needed"), "--rust-cmd",
                  single_cam.DEFAULT_RUST_CMD.replace("{codec}", "h265"))
    assert proc.returncode == sd.EXIT_FAILED, proc.stdout + proc.stderr[-3000:]
    step = sim.load("ref", single_cam.REPORT_NAME)["steps"][0]
    assert step["python_run"] is None and step["checks"]["e2"]["ok"]
    assert not step["checks"]["video"]["ok"] and not step["checks"]["restore"]["ok"]
    assert not os.path.exists(os.path.join(sim.root, "ref-py"))


def test_the_requested_codec_reaches_the_engine_and_is_checked(tmp_path):
    sim = Sim(tmp_path)
    proc = single(sim, "h264", "--rs-engine", sim.fake_rs_engine(), "--codec", "h264")
    assert proc.returncode == sd.EXIT_OK, proc.stdout + proc.stderr[-3000:]
    report = sim.load("h264", single_cam.REPORT_NAME)
    rust = next(c["argv"] for c in report["commands"] if c["arm"] == "h264-rs")
    video = next(c["argv"] for c in report["commands"] if c["arm"] == "video")
    assert rust[rust.index("--codec") + 1] == "h264" == video[video.index("--codec") + 1]
    assert report["steps"][0]["checks"]["video"]["ok"]


def test_collect_rust_trial_takes_the_trial_files_only(tmp_path):
    run = tmp_path / "run"
    (run / "arm_logs").mkdir(parents=True)
    for name in ("REPORT.json", "rust_write_log.jsonl", "rec.json", "rec_2.json", f"rec.{A}.mkv",
                 f"rec_2.{A}.mkv", "record.json", "other.json"):
        (run / name).write_text(name)
    (run / "rec.d").mkdir()
    trial = tmp_path / "run" / "rust"
    names = single_cam.collect_rust_trial(str(run), "rec", str(trial))
    assert names == sorted(["rec.json", "rec_2.json", f"rec.{A}.mkv", f"rec_2.{A}.mkv"])
    assert sorted(os.listdir(trial)) == names and (trial / "rec.json").read_text() == "rec.json"
    assert single_cam.collect_rust_trial(str(run), "rec", str(trial)) == names  # idempotent
    assert [os.path.basename(p) for p in single_cam.find_sidecars(str(trial))] == ["rec.json", "rec_2.json"]
    assert single_cam.collect_rust_trial(str(tmp_path / "absent"), "rec", str(tmp_path / "t2")) == []
    assert not (tmp_path / "t2").exists()


def test_row_check_and_sidecar_order(tmp_path):
    trial = tmp_path / "rust"
    trial.mkdir()

    def sidecar(name, ids):
        (trial / name).write_text(json.dumps({"serials": [int(A), 5], "frame_id": [[i, i] for i in ids]}))

    sidecar("rec_10.json", range(21, 31))
    sidecar("rec_2.json", range(11, 21))
    sidecar("rec.json", range(1, 11))
    sidecars = single_cam.find_sidecars(str(trial))
    assert [os.path.basename(p) for p in sidecars] == ["rec.json", "rec_2.json", "rec_10.json"]
    good = single_cam.check_rows(sidecars, A, 30)
    assert good["ok"] and (good["first_frame_id"], good["last_frame_id"]) == (1, 30)
    assert "expected 31" in single_cam.check_rows(sidecars, A, 31)["failures"][0]
    assert "do not include" in single_cam.check_rows(sidecars, "77", 30)["failures"][0]
    sidecar("rec_10.json", [21, 22, 24, 25, 26, 27, 28, 29, 30, 31])
    gap = single_cam.check_rows(sidecars, A, 30)
    assert not gap["ok"] and gap["frame_id_gaps"] == 1
    assert single_cam.find_sidecars(str(tmp_path / "absent")) == []


def test_refusals(tmp_path):
    sim = Sim(tmp_path)
    proc = single(sim, "r1", "--rs-engine", os.path.join(sim.tmp, "absent"))
    assert proc.returncode == sd.EXIT_REFUSED and "missing or not executable" in proc.stdout
    proc = single(sim, "r2", "--rust-arm", "synth", "--reference", os.path.join(sim.tmp, "absent"))
    assert proc.returncode == sd.EXIT_REFUSED and "--reference" in proc.stdout
    proc = single(sim, "r3", "--rust-arm", "synth", env={"MCT_HW_ALLOWLIST": "1"})
    assert proc.returncode == sd.EXIT_REFUSED
    proc = sim.module("single_cam", "--run-id", "r4", "--root", sim.root, "--base-config", sim.base_config,
                      "--oracle", sim.oracle, "--rust-arm", "synth")
    assert proc.returncode == sd.EXIT_REFUSED and "needs MCT_NO_HW=0" in proc.stdout
    assert not [n for n in os.listdir(sim.root) if n.startswith("r")]
