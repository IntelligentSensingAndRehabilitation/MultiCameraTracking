"""L2.5: the scripted end-to-end twin, one test per scenario (plan section 8, WP48).

Run from ``rust_acquisition/parity``::

    (cd e2e/server && CARGO_TARGET_DIR=<dir> cargo build --offline)      # mct-acq-e2e
    MCT_ACQ_E2E_BIN=<dir>/debug/mct-acq-e2e \
      PYTHONPATH=/workspaces/MultiCameraTracking python3 -m pytest \
      -p rust_acquisition.oracle.guards -p no:cacheprovider e2e/test_l25.py

Each scenario test starts the unmodified Python app (oracle O's ``FlirRecorder`` on
``fake_pyspin``) and the Rust server (``ScriptedSpin``, the real engine, libx265), on
ephemeral loopback ports (never 8000), drives both with the one driver and requires
that the differences are exactly the ones ``known_gaps.json`` pins for the scenario:
every difference must match a pin, and every pin of the scenario must still fire.

Without ``MCT_ACQ_E2E_BIN`` the scenario tests are skipped; the tests of the scenario
set and of the comparator itself always run.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common  # noqa: E402
import compare  # noqa: E402
import runner  # noqa: E402

GAPS = json.loads((HERE / "known_gaps.json").read_text(encoding="utf-8"))

#: The WP48 list (plan section 11, WP48 row) and the scenario that covers each item.
WP48_LIST = {
    "clean trial": "clean_trial",
    "continuous with 2 rollovers": "continuous_rollover",
    "stop mid-trial": "stop_mid_trial",
    "stale-stop (K31)": "stale_stop",
    "-1002 mid-trial (K32)": "minus1002_mid_trial",
    "no-session (K23)": "no_session",
    "validate_sync": "validate_sync",
    "preview with /video_ws": "preview_video_ws",
    "restart/exclude/include": "restart_exclude_include",
    "configure with concurrent requests (DV10)": "dv10_configure_concurrent",
    "-1012 mid-trial in max-frame mode (K46)": "minus1012_max_frame",
    "hang: zero-rows (K37/DV1)": "hang_zero_rows",
    "hang: teardown-dead-camera (K32)": "hang_teardown_dead_camera",
    "hang: continuous+disconnect+stop (DV2)": "hang_continuous_disconnect_stop",
    "hang: sidecar I/O failure (DV19)": "hang_sidecar_io_failure",
}


def pins_of(sid: str) -> list[dict]:
    return [g for g in GAPS["gaps"] if sid in g["scenarios"]]


def judge(details: list[dict], pins: list[dict]) -> tuple[list[str], list[str]]:
    """``(unexplained difference lines, ids of pins that match nothing)``."""
    used = [False] * len(pins)
    unexplained = []
    for d in details:
        hit = [i for i, pin in enumerate(pins)
               if any(re.search(k, d["key"]) for k in pin["keys"]) and re.search(pin.get("text", ""), d["text"])]
        if not hit:
            unexplained.append(f"{d['key']} | {d['text'][:900]}")
        for i in hit:
            used[i] = True
    return unexplained, [pin["id"] for pin, u in zip(pins, used) if not u]


def binary() -> Path:
    path = os.environ.get("MCT_ACQ_E2E_BIN")
    if not path:
        pytest.skip("MCT_ACQ_E2E_BIN is not set (build parity/e2e/server)")
    return Path(path)


# --------------------------------------------------------------------------------------
# The scenario set
# --------------------------------------------------------------------------------------


def test_every_wp48_item_has_a_scenario():
    ids = set(common.scenario_ids())
    assert set(WP48_LIST.values()) == ids, "one scenario per WP48 item, and no scenario outside the list"


def test_scenarios_load_and_state_what_they_compare():
    for sid in common.scenario_ids():
        sc = common.load_scenario(common.scenario_path(sid))
        engine = common.engine_scenario(sc)
        assert engine["rig"]["cameras"], sid
        if sc["class"] == "hang":
            golden = json.loads((common.ENGINE_FIXTURES / sc["expect"]["golden"] / "rust_expect.json").read_text())
            assert golden["python_oracle"]["outcome_kind"] == "hang", sid
            assert golden["rust"], sid
            assert sc["expect"]["golden"] == sc["engine_scenario"], "a hang scenario runs its golden's own rig"
            assert any("hang_check" in s for s in sc["steps"]), sid
            assert not sc["trials"], "a hang scenario is judged by its golden, not by trial equality"
        else:
            assert sc["trials"], f"{sid}: a normal scenario compares at least one trial"
            assert not any("hang_check" in s for s in sc["steps"]), sid
        for trial in sc["trials"]:
            assert trial.get("compare", "both") in ("both", "rust_only")
            assert trial.get("counts", "equal") in ("equal", "model")
            if trial.get("counts") == "model":
                assert trial.get("rows") is not None, "only a stop-raced trial may have unequal counts"


def test_rigs_of_this_twin_differ_from_b3_rigs_only_in_pacing_and_segment_length():
    base = common.load_yaml(common.ENGINE_SCENARIOS / "clean-2cam.yaml")
    for path in sorted(common.LOCAL_RIGS.glob("*.yaml")):
        rig = common.load_yaml(path)
        assert rig["rig"]["cameras"] == base["rig"]["cameras"], path.name
        assert rig["rig"]["pacing"]["mode"] == "realtime"
        a, b = dict(rig["config"]), dict(base["config"])
        a.pop("acquisition-type"), b.pop("acquisition-type")
        a["acquisition-settings"] = {**a["acquisition-settings"], "video_segment_len": 0}
        assert a == b, path.name


def test_known_gaps_are_well_formed():
    ids = set(common.scenario_ids())
    seen = set()
    for gap in GAPS["gaps"]:
        assert gap["id"] not in seen
        seen.add(gap["id"])
        assert gap["owner"] and gap["where"] and gap["difference"] and gap["change"]
        assert gap["keys"] and set(gap["scenarios"]) <= ids and gap["scenarios"]
        for key in gap["keys"]:
            re.compile(key)
            assert key.startswith("^") and key.endswith("$"), "a pin names whole keys"
        assert "parity/e2e" not in gap["where"], "a gap rooted in this harness is a bug here, not a pin"


def test_dv10_expectation_is_hand_written_for_named_events():
    sc = common.load_scenario(common.scenario_path("dv10_configure_concurrent"))
    ids = {s["id"] for s in sc["steps"] if "id" in s}
    doc = json.loads((common.RESPONSIVE / "dv10_configure_concurrent.json").read_text())
    assert {e["event"] for e in doc["expect"]} == ids
    for entry in doc["expect"]:
        assert entry["why"] and entry["dv10"]
        assert entry["rust"].get("same_as_python") or "status" in entry["rust"]


# --------------------------------------------------------------------------------------
# The comparator
# --------------------------------------------------------------------------------------


def _collect():
    out = []
    return out, lambda step, field, text: out.append((f"{step}:{field}", text))


def test_judge_rejects_what_no_pin_names():
    pins = [{"id": "g", "keys": [r"^\d+:ws:diag:health_report/post_configure_refresh$"], "text": '"level":"warn"'}]
    hit = {"key": "5:ws:diag:health_report/post_configure_refresh", "text": 'python frame {"level":"warn"}'}
    assert judge([hit], pins) == ([], [])
    unexplained, stale = judge([{**hit, "key": "5:ws:diag:error/trial_failed"}], pins)
    assert unexplained and stale == ["g"]
    unexplained, _ = judge([{**hit, "text": 'python frame {"level":"error"}'}], pins)
    assert unexplained


def test_wall_clock_mask_covers_only_the_recorders_clock():
    problems: list = []
    body = json.dumps([{"filename": "a", "recording_timestamp": "2026-12-09T20:47:55.776976", "duration": 0.0016,
                        "timestamp_spread": 0.001}])
    resp = {"status": 200, "headers": [["content-length", "99"], ["content-type", "application/json"]],
            "body": body}
    view = compare.http_view(resp, problems, "x")
    assert not problems
    assert json.loads(view["body"]) == [{"filename": "a", "recording_timestamp": compare.WALL_CLOCK,
                                         "duration": compare.WALL_SECONDS, "timestamp_spread": 0.001}]
    assert [h[0] for h in view["headers"]] == ["content-type"]
    # A body without a wall-clock value is untouched, content-length included.
    plain = {"status": 200, "headers": [["content-length", "6"]], "body": '"Idle"'}
    assert compare.http_view(plain, problems, "x") == plain
    # A wrong type is a difference, not something the mask hides.
    bad = {"status": 200, "headers": [], "body": json.dumps({"recording_timestamp": "yesterday", "duration": 3})}
    compare.http_view(bad, problems, "x")
    assert len(problems) == 2


def test_db_mask_leaves_every_other_column():
    row = {"id": ["integer", 1], "filename": ["text", "data/walk_20260307_140509"],
           "recording_timestamp": ["text", "2026-12-09 20:47:55.776976"], "duration": ["real", 0.5],
           "timestamp_spread": ["real", 0.001], "comment": ["null", None]}
    problems: list = []
    a = compare.norm_db({"tables": {"recordings": [dict(row)]}}, problems, "a")
    b = compare.norm_db({"tables": {"recordings": [{**row, "duration": ["real", 9.5],
                                                    "recording_timestamp": ["text", "2026-12-10 01:00:00.000001"]}]}},
                        problems, "b")
    assert a == b and not problems
    c = compare.norm_db({"tables": {"recordings": [{**row, "timestamp_spread": ["real", 0.002]}]}}, problems, "c")
    assert a != c
    free = compare.norm_db({"tables": {"recordings": [{**row, "timestamp_spread": ["real", 0.002]}]}}, problems,
                           "c", {"data/walk"})
    assert free == compare.norm_db({"tables": {"recordings": [dict(row)]}}, problems, "a", {"data/walk"})
    compare.norm_db({"tables": {"recordings": [{**row, "duration": ["integer", 1]}]}}, problems, "d")
    assert problems


def test_tree_names_a_video_without_its_container():
    a = compare.norm_tree([{"path": "data/p/walk.24000001.mp4"}, {"path": "data/p/walk.json"}])
    b = compare.norm_tree([{"path": "data/p/walk.json"}, {"path": "data/p/walk.24000001.mkv"}])
    assert a == b == ["data/p/walk.24000001.<video>", "data/p/walk.json"]
    assert compare.norm_tree([{"path": "data/p/walk.24000002.mkv"}]) != a


def _status(*values):
    return [{"text": json.dumps({"status": "Recording", "progress": v} if isinstance(v, float) else {"status": v},
                                separators=(",", ":"))} for v in values]


def test_status_sequences_exact_frames_and_e1r_progress():
    py = _status("Recording", 0.0, 0.5, "Idle")
    out, add = _collect()
    compare.compare_status_runs(3, "status", py, _status("Recording", 0.0, 0.5, "Idle"), {}, add)
    assert not out
    compare.compare_status_runs(3, "status", py, _status("Recording", 0.0, "Idle"), {}, add)
    assert [k for k, _ in out] == ["3:ws:status:progress"]
    out.clear()
    # A stop-raced trial: the count may differ within the stated range ...
    rule = {"progress": {"min": 1, "max": 3}}
    compare.compare_status_runs(3, "status", py, _status("Recording", 0.0, "Idle"), rule, add)
    assert not out
    # ... but not outside it, and never going back within a segment,
    compare.compare_status_runs(3, "status", py, _status("Recording", 0.0, 0.25, 0.5, 0.75, "Idle"), rule, add)
    assert [k for k, _ in out] == ["3:ws:status:progress_count"]
    out.clear()
    compare.compare_status_runs(3, "status", py, _status("Recording", 0.5, 0.25, "Idle"), rule, add)
    assert [k for k, _ in out] == ["3:ws:status:progress_order"]
    out.clear()
    # (a continuous trial restarts after 1.0)
    cont = _status("Recording", 0.5, 1.0, 0.5, "Idle")
    compare.compare_status_runs(3, "status", cont, cont, {"progress": {"min": 1}}, add)
    assert not out
    # and a missing status frame is a difference whatever the progress rule says.
    compare.compare_status_runs(3, "status", py, _status("Recording", 0.0, 0.5), rule, add)
    assert out and all("progress" not in k for k, _ in out)


def test_diag_sequences_keep_order_and_set_insights_apart():
    def env(code, typ="session_insight", **extra):
        return {"text": json.dumps({"type": typ, "level": "warn", "code": code, "message": "m",
                                    "details": {"scope": "trial"}, "ts": "2026-03-07T14:05:09.123456Z", **extra})}

    problems: list = []
    frames, insights = compare.split_diag([env("camera_excluded"), env("trial_symptom_detected"),
                                           env("post_configure_refresh", "health_report")], problems, "x")
    assert [json.loads(f)["code"] for f in frames] == ["camera_excluded", "post_configure_refresh"]
    assert [i["code"] for i in insights] == ["trial_symptom_detected"] and not problems
    assert all(json.loads(f)["ts"] == "<ts>" for f in frames)
    assert not compare.check_insights(insights, "x")
    assert compare.check_insights([{"type": "session_insight", "level": "loud"}], "x")
    compare.split_diag([{"text": json.dumps({"type": "error", "code": "c", "ts": "14:05"})}], problems, "x")
    assert problems, "a ts that is not an ISO instant is a difference"


def _hang_transcript(status, idle, threads, leftover=None, statuses=("Configuring", "Synchronized", "Idle", "Recording"),
                     diag=()):
    return {
        "events": [
            {"step": 4, "kind": "ws_collect", "name": "status",
             "messages": [{"text": json.dumps({"status": s})} for s in statuses]},
            {"step": 5, "kind": "ws_collect", "name": "diag", "messages": [{"text": json.dumps(d)} for d in diag]},
            {"step": 7, "kind": "hang_check", "status": status, "idle": idle, "recorder_threads": threads},
        ],
        "final": {"ws_trailing": {}},
        "leftover_recorder_threads": leftover or {},
    }


def test_python_hang_is_judged_against_the_b3_golden():
    golden = json.loads((common.ENGINE_FIXTURES / "zero-rows" / "rust_expect.json").read_text())
    oracle = golden["python_oracle"]
    where = {"AnyIO worker thread": {"function": oracle["hang_function"], "site": oracle["hang_site"], "daemon": True}}
    out, add = _collect()
    compare.check_python_hang({}, golden, _hang_transcript("Recording", False, where), add, lambda _n: None)
    assert not out, out
    # Python returning is not the golden's outcome,
    compare.check_python_hang({}, golden, _hang_transcript("Idle", True, {}), add, lambda _n: None)
    assert {k for k, _ in out} >= {"hang:python:status", "hang:python:site"}
    out.clear()
    # nor is hanging somewhere else.
    moved = {"AnyIO worker thread": {"function": "start_acquisition", "site": "fra:1", "daemon": True}}
    compare.check_python_hang({}, golden, _hang_transcript("Recording", False, moved), add, lambda _n: None)
    assert [k for k, _ in out] == ["hang:python:site"]


def test_python_process_exit_hang_needs_the_blocked_writers_and_the_error():
    golden = json.loads((common.ENGINE_FIXTURES / "teardown-dead-camera" / "rust_expect.json").read_text())
    oracle = golden["python_oracle"]
    assert oracle.get("hang_function") is None and oracle["before_hang"]
    threads = {name: {**where, "daemon": False} for name, where in oracle["blocked_threads"].items()
               if where.get("function")}
    exc = oracle["before_hang"]["exception"]
    failed = {"type": "error", "code": "trial_failed", "message": "Recording failed: " + exc["message"],
              "details": {"exception_type": exc["type"]}}
    statuses = list(oracle["statuses"][1:]) + ["Idle"]
    out, add = _collect()
    compare.check_python_hang({}, golden, _hang_transcript("Idle", True, threads, threads, statuses, [failed]),
                              add, lambda _n: None)
    assert not out, out
    compare.check_python_hang({}, golden, _hang_transcript("Idle", True, {}, {}, statuses, []), add, lambda _n: None)
    assert {k for k, _ in out} >= {"hang:python:leftover", "hang:python:trial_failed"}


# --------------------------------------------------------------------------------------
# The twin
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("sid", common.scenario_ids())
def test_l25(sid: str, tmp_path: Path):
    result = runner.run_twin(sid, binary(), tmp_path / "e2e")
    assert not result["python_error"], result["python_error"]
    assert not result["rust_error"], result["rust_error"]
    unexplained, stale = judge(result["details"], pins_of(sid))
    assert not unexplained, "differences that known_gaps.json does not pin:\n" + "\n".join(unexplained)
    assert not stale, f"known_gaps.json pins for {sid} that no longer occur (remove them): {stale}"
