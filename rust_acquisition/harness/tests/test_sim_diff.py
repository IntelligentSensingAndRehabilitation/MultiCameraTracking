"""WP25 simulated differential harness (``harness/sim_diff.py`` + the ``sim_engine`` binary).

Everything here is a simulation: the Rust engine on ``ScriptedSpin`` and the Python oracle O on
``fake_pyspin``.  No hardware, no DataJoint, no network port.

The unit tests need nothing but the committed fixtures.  The engine tests need the ``sim_engine``
binary (``$MCT_SIM_ENGINE``, or ``cargo build`` into ``$CARGO_TARGET_DIR``) and, for T7, an oracle
tree (``$MCT_ORACLE_TREE``, or one built in a temporary directory by ``make_oracle_tree.sh``).
"""
from __future__ import annotations

import copy
import json
import os
import shutil

import pytest

from rust_acquisition.harness import sim_diff

CLEAN = {"bad_frames": 0, "exceptions": 0}


def camera(admissions, meta, **more):
    """A ``grab_audit.json`` camera entry: ``admissions`` as ids (refused when negative)."""
    entry = {"admissions": [[abs(f), "refused" if f < 0 else "admitted"] for f in admissions],
             "meta": [[abs(f), int(f < 0)] for f in meta], "tap_overflow": False, "admissions_unmapped": 0,
             "meta_closed_after": None, "delivered": [abs(f) for f in admissions]}
    entry.update(more)
    return entry


def i4(cam, counters=CLEAN, crashes=0, grab_exit="Some(MaxFrames)", exact_fill=True, max_frames=100, wrapping=False):
    return sim_diff._i4_camera("trial 0 cam", cam, counters, crashes, grab_exit, exact_fill, max_frames, wrapping)


# -------------------------------------------------------------------------------------------
# I4 (pure)
# -------------------------------------------------------------------------------------------

def test_i4_accepts_contiguous_frames_and_a_filled_gap():
    assert i4(camera([1, 2, 3, 4], [1, 2, 3, 4])) == []
    # 3 and 4 were never delivered (a camera drop): two placeholders (negative = placeholder).
    assert i4(camera([1, 2, 5, 6], [1, 2, -3, -4, 5, 6])) == []
    # 3 and 4 were delivered and refused (DV22): the same picture.
    assert i4(camera([1, 2, -3, -4, 5, 6], [1, 2, -3, -4, 5, 6])) == []


def test_i4_reports_an_admitted_frame_without_a_metadata_item():
    # The defect I4 exists for (Q2): frame 3 was admitted and silently lost.
    problems = i4(camera([1, 2, 3, 4], [1, 2, 4]), exact_fill=False)
    assert len(problems) == 1 and "1 admitted frame(s) without a metadata item (ids [3])" in problems[0]
    # ... unless the engine counted why (a bad frame), or the thread ended mid-frame.
    assert i4(camera([1, 2, 3, 4], [1, 2, 4]), counters={"bad_frames": 1, "exceptions": 0}, exact_fill=False) == []
    assert i4(camera([1, 2, 3], [1, 2]), grab_exit="Some(Aborted)") == []
    assert i4(camera([1, 2, 3], [1, 2]), grab_exit="Some(Stop)") != []
    # After the aligner is gone (K46) the thread publishes nothing more.
    assert i4(camera([1, 2, 3, 4], [1, 2], meta_closed_after=2)) == []


def test_i4_reports_an_item_for_a_refused_or_undelivered_frame():
    problems = i4(camera([1, -2, 3], [1, 2, 3]))
    assert problems and "frame id 2, which is a refused frame" in problems[0]
    problems = i4(camera([1, 3], [1, 2, 3]))
    assert problems and "frame id 2, which is not an admitted delivered frame" in problems[0]
    assert i4(camera([1, 2, 3], [1, 2, 2, 3])) != []  # the same frame twice
    assert i4(camera([1, 2, 3], [2, 1, 3])) != []  # out of order


def test_i4_checks_the_placeholders_of_every_gap():
    assert any("expected 2" in p for p in i4(camera([1, 4], [1, -2, 4])))  # one placeholder short
    assert i4(camera([1, 4], [1, -2, 4]), exact_fill=False) == []  # recovery off, K4/K44: fewer is allowed
    assert any("3 placeholders in a gap of 2" in p for p in i4(camera([1, 4], [1, -2, -3, -3, 4]), exact_fill=False)) \
        or any("do not lie one each" in p for p in i4(camera([1, 4], [1, -2, -3, -3, 4]), exact_fill=False))
    assert any("do not lie one each" in p for p in i4(camera([1, 4], [1, -2, -7, 4])))
    assert any("negative gap" in p for p in i4(camera([5, 2], [5, -3, 2])))
    assert any("after the last real item" in p for p in i4(camera([1, 2], [1, 2, -3])))
    # ... unless they are refused frames (a refusal run that reaches the end of the trial) ...
    assert i4(camera([1, 2, -3, -4], [1, 2, -3, -4])) == []
    assert any("after the last real item" in p for p in i4(camera([1, 2, -3], [1, 2, -3, -4])))
    # ... or the gap before a delivered frame whose own item the closed channel did not take.
    assert i4(camera([1, 2, 9], [1, 2, -3, -4], meta_closed_after=4), max_frames=4) == []
    assert any("after the last real item" in p for p in i4(camera([1, 2, 9], [1, 2, -3, -3], meta_closed_after=4)))
    # K3: the fill stops at max_frames; the frame that revealed the gap is still published.
    assert i4(camera([1, 2, 9], [1, 2, -3, -4, 9]), max_frames=4) == []
    assert any("expected 2" in p for p in i4(camera([1, 2, 9], [1, 2, -3, -4, -5, 9]), max_frames=4))
    # A bad frame inside the gap is not a missing id: no exact count there.
    assert i4(camera([1, 2, 4], [1, -3, 4]), counters={"bad_frames": 1, "exceptions": 0}) == []


def test_i4_reports_a_tap_overflow_instead_of_passing():
    assert "overflowed" in i4(camera([1], [1], tap_overflow=True))[0]


# -------------------------------------------------------------------------------------------
# T7 planning and the scenario facts (committed fixtures only)
# -------------------------------------------------------------------------------------------

def test_t7_plan_is_decided_from_the_scenario_alone():
    extra, reason = sim_diff.t7_plan("drop-log-transplant")
    assert reason is None and extra[0] == "--strip-drops" and "--buffer-params" in extra
    stalls = [extra[i + 1] for i, word in enumerate(extra) if word == "--sink-stall"]
    assert [s.split(":")[0] for s in stalls] == ["24000003", "24000004"]  # the second and third camera of the rig
    for name, word in (("stall-5s", "injected"), ("continuous-rollover-stop-2cam", "max-frame"),
                       ("zero-rows", "does not finish"), ("bad-frame", "other than drops"),
                       ("start-stop-2cam", "stop"), ("gap-not-recording", "does not record"),
                       ("one-frame-trial", "too short"), ("validate-sync", "not exactly one trial")):
        extra, reason = sim_diff.t7_plan(name)
        assert extra is None and word in reason, (name, reason)


def test_drop_log_is_converted_to_sensor_frame_numbers():
    assert sim_diff.sensor_frames("drop-log-transplant", {"24000002": [30, 31]}) == {"24000002": [30, 31]}
    # frame-id-wrap-to-0: frame id 65530 is sensor frame 1 of its camera.
    serial = sim_diff._fixture_facts("frame-id-wrap-to-0")["scenario"]["rig"]["cameras"][0]["serial"]
    assert sim_diff.sensor_frames("frame-id-wrap-to-0", {str(serial): [65530, 65532]}) == {str(serial): [1, 3]}


def test_invariant_preconditions_come_from_the_script():
    clean, gap, stall = (sim_diff._fixture_facts(n) for n in ("clean-2cam", "gap-3", "stall-5s"))
    assert clean["gap_free"] and clean["ids_contiguous"] and not clean["has_gaps"]
    assert not gap["gap_free"] and gap["ids_contiguous"] and gap["has_gaps"]
    assert not stall["gap_free"] and stall["ids_contiguous"] and stall["has_gaps"]  # refusals in production
    assert not sim_diff._fixture_facts("bad-frame")["ids_contiguous"]
    assert sim_diff._fixture_facts("continuous-gap-after-first-segment")["continuous"]
    assert sim_diff._fixture_facts("frame-id-wrap-to-0")["wrapping"]


# -------------------------------------------------------------------------------------------
# Engine tests
# -------------------------------------------------------------------------------------------

@pytest.fixture(scope="session")
def binary():
    explicit = os.environ.get("MCT_SIM_ENGINE")
    if explicit:
        return explicit
    if shutil.which("cargo") is None:
        pytest.skip("no cargo and no $MCT_SIM_ENGINE")
    return sim_diff.find_sim_engine(None)


@pytest.fixture(scope="session")
def oracle(tmp_path_factory):
    explicit = os.environ.get("MCT_ORACLE_TREE")
    if explicit:
        return explicit
    dest = str(tmp_path_factory.mktemp("oracle") / "O")
    from rust_acquisition.oracle import scenario_runner
    scenario_runner.build_oracle(dest)
    return dest


def run_stages(binary, work, names, stages, oracle=None, keep=True):
    report = os.path.join(str(work), "report.json")
    argv = ["--only", *names, "--stages", stages, "--work", os.path.join(str(work), "w"), "--sim-engine", binary,
            "--report", report, "-j", "2"] + (["--keep"] if keep else []) + (["--oracle", oracle] if oracle else [])
    code = sim_diff.main(argv)
    with open(report, "r", encoding="utf-8") as f:
        return code, json.load(f)


def production_stall(binary, out, name="drop-log-transplant"):
    extra, _ = sim_diff.t7_plan(name)
    outcome, problems = sim_diff.run_rust(binary, name, str(out), "free", 120, buffer_mode="production", extra=extra)
    assert problems == [], problems
    return outcome


def test_stalled_sink_reaches_l3_and_emits_the_refused_set(binary, tmp_path):
    out = tmp_path / "run"
    production_stall(binary, out)
    tdir = out / "trials" / "0"
    drop_log = json.loads((tdir / "drop_log.json").read_text())
    audit = json.loads((tdir / "grab_audit.json").read_text())
    trial = json.loads((tdir / "trial.json").read_text())
    assert trial["buffer_mode"] == "production" and trial["rows"] == 100
    # Both stalled lanes refused frames; the other two lanes refused none.
    assert sorted(drop_log) == ["24000003", "24000004"] and all(drop_log.values())
    for serial, cam in audit["cameras"].items():
        refused = drop_log.get(serial, [])
        assert cam["refused"] == refused
        assert [fid for fid, word in cam["admissions"] if word == "refused"] == refused
        # The scripted camera drops were stripped: every sensor frame was delivered ...
        assert cam["delivered"] == list(range(1, len(cam["delivered"]) + 1))
        # ... and every refused frame is a placeholder in the metadata and in the video.
        assert [fid for fid, placeholder in cam["meta"] if placeholder] == refused
        queue = json.loads((tdir / "image_queue" / f"{serial}.json").read_text())
        assert [i + 1 for i, code in enumerate(queue) if code is None] == refused
        assert len(queue) == 100
    assert sim_diff.invariants(str(out), "drop-log-transplant", transplant=True) == []


def test_invariants_catch_seeded_violations(binary, tmp_path):
    out = tmp_path / "run"
    production_stall(binary, out)
    name, tdir = "drop-log-transplant", out / "trials" / "0"
    audit_path, sidecar = tdir / "grab_audit.json", next((tdir / "sidecars").iterdir())
    pristine_audit, pristine_sidecar = audit_path.read_text(), sidecar.read_text()

    def seeded(mutate_audit=None, mutate_sidecar=None):
        audit, doc = json.loads(pristine_audit), json.loads(pristine_sidecar)
        if mutate_audit:
            mutate_audit(audit["cameras"])
        if mutate_sidecar:
            mutate_sidecar(doc)
        audit_path.write_text(json.dumps(audit))
        sidecar.write_text(json.dumps(doc))
        return sim_diff.invariants(str(out), name, transplant=True)

    assert seeded() == []
    # I6: one allocation in a steady-state iteration.
    def allocate(cameras):
        cameras["24000001"]["allocations"].update(plain_allocations=1, first_offender={"iteration": 40, "allocations": 1})
    assert any(p.startswith("I6: trial 0 24000001") for p in seeded(allocate))
    # I6: the one-time blocking-path allocations are bounded, not free.
    def block(n):
        return lambda cameras: cameras["24000001"]["allocations"].update(lazy_blocking_allocations=n)
    assert seeded(block(sim_diff.I6_LAZY_BLOCKING_BOUND)) == []
    assert any("blocking-path allocation(s)" in p for p in seeded(block(sim_diff.I6_LAZY_BLOCKING_BOUND + 1)))
    # Parity never refuses: a refusal there is a finding whatever the sidecar says.
    trial_path = tdir / "trial.json"
    pristine_trial = trial_path.read_text()
    trial_path.write_text(json.dumps({**json.loads(pristine_trial), "buffer_mode": "parity"}))
    assert any("parity always admits" in p for p in seeded())
    trial_path.write_text(pristine_trial)
    # I4: an admitted frame lost its metadata item; a refused frame got one; a gap lost a placeholder.
    assert any(p.startswith("I4") and "without a metadata item" in p
               for p in seeded(lambda c: c["24000001"]["meta"].pop(10)))
    def publish_refused(cameras):
        cam = cameras["24000003"]
        at = next(i for i, (_, placeholder) in enumerate(cam["meta"]) if placeholder)
        cam["meta"][at][1] = 0
    assert any("which is a refused frame" in p for p in seeded(publish_refused))
    def lose_placeholder(cameras):
        cam = cameras["24000003"]
        cam["meta"].pop(next(i for i, (_, placeholder) in enumerate(cam["meta"]) if placeholder))
    assert any(p.startswith("I4") and "placeholder(s), expected" in p for p in seeded(lose_placeholder))
    # I2: a row whose cameras are one frame apart after the gap.
    def misalign(doc):
        # (All-zero rows are compacted away: the key is absent from a clean sidecar.)
        rows = [{serial: 0 for serial in doc["serials"]} for _ in doc["frame_id"]]
        rows[60][doc["serials"][1]] = 1
        doc["frame_id_cross_delta"] = rows
    assert any(p.startswith("I2: trial 0") for p in seeded(mutate_sidecar=misalign))
    seeded()  # restore


def test_i6_is_judged_only_in_live_runs_without_a_trace(binary, tmp_path):
    live, again = tmp_path / "live", tmp_path / "again"
    _, problems = sim_diff.run_rust(binary, "gap-3", str(live), "free", 120, record=True)
    assert problems == []
    _, problems = sim_diff.run_rust(binary, "gap-3", str(again), "replay", 120, traces=str(live))
    assert problems == []
    for run, why in ((live, "recorded"), (again, "replayed")):
        audit = json.loads((run / "trials" / "0" / "grab_audit.json").read_text())
        assert audit["i6_judged"] is False and why in audit["i6_not_judged_because"]
    free = tmp_path / "free"
    _, problems = sim_diff.run_rust(binary, "gap-3", str(free), "free", 120)
    assert problems == []
    audit = json.loads((free / "trials" / "0" / "grab_audit.json").read_text())
    assert audit["i6_judged"] is True
    stats = {}
    assert sim_diff.invariants(str(free), "gap-3", stats) == []
    cameras = audit["cameras"]
    assert stats["i6_cameras"] == len(cameras) and stats["i6_plain_iterations"] > 10 * len(cameras)
    # The gap is an event iteration: reported, not judged.
    assert stats["i6_event_iterations"] >= 1 and stats["i2_trials"] == 1 and stats["i4_cameras"] == len(cameras)


def test_t1b_shared_trace_bytes_equal_in_both_buffer_modes(binary, tmp_path):
    code, report = run_stages(binary, tmp_path, ["gap-3", "clean-2cam", "stall-5s-gap"], "t1b")
    stages = {name: r["stages"]["t1b"] for name, r in report["scenarios"].items()}
    assert code == 0, stages
    assert stages["gap-3"]["status"] == "pass" and stages["gap-3"]["files"] >= 6
    assert stages["clean-2cam"]["status"] == "pass"
    # A sink stall is a blocking point: outside the T1 precondition, decided from the scenario.
    assert stages["stall-5s-gap"]["status"] == "filtered"
    # The comparison is not vacuous: a changed byte or metadata item is reported.
    parity, production = (str(tmp_path / "w" / "sim" / "gap-3" / f"t1b-{mode}") for mode in ("parity", "production"))
    for mode in ("parity", "production"):
        trial = json.load(open(os.path.join(tmp_path, "w", "sim", "gap-3", f"t1b-{mode}", "trials", "0", "trial.json")))
        assert trial["buffer_mode"] == mode
    what = ("the parity replay", "the production replay")
    assert sim_diff.compare_self_replay(parity, production, what, metadata_items=True)[0] == []
    audit_path = os.path.join(production, "trials", "0", "grab_audit.json")
    audit = json.load(open(audit_path))
    mutated = copy.deepcopy(audit)
    next(iter(mutated["cameras"].values()))["meta"][5][0] += 1
    json.dump(mutated, open(audit_path, "w"))
    problems, _ = sim_diff.compare_self_replay(parity, production, what, metadata_items=True)
    assert len(problems) == 1 and "`meta` sequence differs" in problems[0]
    json.dump(audit, open(audit_path, "w"))
    sidecars = os.path.join(production, "trials", "0", "sidecars")
    target = os.path.join(sidecars, sorted(os.listdir(sidecars))[0])
    data = open(target, "rb").read()
    open(target, "wb").write(data.replace(b"1", b"2", 1))
    problems, _ = sim_diff.compare_self_replay(parity, production, what, metadata_items=True)
    assert len(problems) == 1 and "bytes differ" in problems[0]


def test_production_engine_cannot_consume_a_parity_trace_without_zero_run_expansion(binary, tmp_path):
    # Why T1(b) passes `--expand-zero-runs`: a run of placeholders is one lane item in production.
    live, again = tmp_path / "live", tmp_path / "again"
    _, problems = sim_diff.run_rust(binary, "gap-3", str(live), "free", 120, record=True)
    assert problems == []
    _, problems = sim_diff.run_rust(binary, "gap-3", str(again), "replay", 120, traces=str(live),
                                    buffer_mode="production")
    assert any("trace divergence" in p for p in problems), problems
    _, problems = sim_diff.run_rust(binary, "gap-3", str(again), "replay", 120, traces=str(live),
                                    buffer_mode="production", extra=["--expand-zero-runs"])
    assert problems == []


def test_t7_drop_log_transplant_e1i_equal(binary, oracle, tmp_path):
    code, report = run_stages(binary, tmp_path, ["drop-log-transplant", "gap-3-recovery-off", "stall-5s-gap"], "t7",
                              oracle=oracle)
    stages = {name: r["stages"]["t7"] for name, r in report["scenarios"].items()}
    assert code == 0, stages
    assert stages["drop-log-transplant"]["status"] == "pass"
    assert len(stages["drop-log-transplant"]["refused"]) == 2 and all(stages["drop-log-transplant"]["refused"].values())
    assert stages["gap-3-recovery-off"]["status"] == "pass" and stages["gap-3-recovery-off"]["refused"]
    assert stages["stall-5s-gap"]["status"] == "filtered"
    assert stages["drop-log-transplant"]["inv"]["i2_trials"] == 1


def test_t7_fails_when_the_oracle_is_given_another_drop_log(binary, oracle, tmp_path, monkeypatch):
    # The transplant must be the frames Rust refused: one frame off and E1-I differs.
    genuine = sim_diff.sensor_frames
    monkeypatch.setattr(sim_diff, "sensor_frames",
                        lambda name, log: {s: [f + 1 for f in frames] for s, frames in genuine(name, log).items()})
    code, report = run_stages(binary, tmp_path, ["drop-log-transplant"], "t7", oracle=oracle, keep=False)
    stage = report["scenarios"]["drop-log-transplant"]["stages"]["t7"]
    assert code == 1 and stage["status"] == "fail"
    assert any(p.startswith("E1-I rust production run") for p in stage["problems"]), stage["problems"]


def test_rust_expect_clauses_are_checked_on_hang_class_runs(binary, tmp_path):
    name, live = "teardown-dead-camera", tmp_path / "live"
    _, problems = sim_diff.run_rust(binary, name, str(live), "free", 180, record=True)
    assert problems == []
    problems, clauses = sim_diff.check_rust_expect(name, str(live))
    assert problems == [] and clauses >= 5  # final_status, sidecars, trial_failed, two videos
    # A wrong frame count, a missing sidecar and a failed trial are reported.
    trial_path = live / "trials" / "0" / "trial.json"
    trial = json.loads(trial_path.read_text())
    trial["lane_items"]["24000002"] += 1
    trial_path.write_text(json.dumps(trial))
    steps_path = live / "steps.json"
    steps = json.loads(steps_path.read_text())
    next(s for s in steps if s["op"] == "start")["raised"] = {"type": "OSError", "message": "x"}
    steps_path.write_text(json.dumps(steps))
    shutil.rmtree(live / "trials" / "0" / "sidecars")
    problems, _ = sim_diff.check_rust_expect(name, str(live))
    assert sorted(p.split(":")[0] for p in problems) == [
        "rust_expect sidecars", "rust_expect trial_failed", "rust_expect videos 24000002"]
    # Not hang-class: nothing to check.
    assert sim_diff.check_rust_expect("clean-2cam", str(live)) == ([], 0)


def test_cross_delta_rows_are_read_per_serial():
    assert not sim_diff._nonzero_delta({"24000001": 0, "24000002": 0})
    assert sim_diff._nonzero_delta({"24000001": 0, "24000002": 8})
    assert sim_diff._nonzero_delta([0, 1]) and not sim_diff._nonzero_delta([0, 0])
    assert sim_diff._nonzero_delta(3) and not sim_diff._nonzero_delta(0)


@pytest.mark.parametrize("name", ["sidecar-io-failure-enoent", "sidecar-io-failure-enospc"])
def test_injected_sidecar_faults_reach_the_engine(binary, tmp_path, name):
    # DV19: the scenario's `faults` entry is produced for real (a missing directory, /dev/full),
    # the trial fails with the errno and nothing hangs.
    live = tmp_path / "live"
    _, problems = sim_diff.run_rust(binary, name, str(live), "free", 120, record=True)
    assert problems == []
    raised = next(s for s in json.loads((live / "steps.json").read_text()) if s["op"] == "start")["raised"]
    assert raised["type"] == ("OSError" if name.endswith("enospc") else "FileNotFoundError")
    problems, clauses = sim_diff.check_rust_expect(name, str(live))
    assert problems == [] and clauses >= 2  # final_status, trial_failed
    # Without the fault the trial succeeds, which the clause reports.
    steps = json.loads((live / "steps.json").read_text())
    del next(s for s in steps if s["op"] == "start")["raised"]
    (live / "steps.json").write_text(json.dumps(steps))
    problems, _ = sim_diff.check_rust_expect(name, str(live))
    assert [p.split(":")[0] for p in problems] == ["rust_expect trial_failed"]
