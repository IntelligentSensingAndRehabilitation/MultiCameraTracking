"""Unit tests of the individual tools, beyond the 20-mutation self-test."""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from equiv import (common, ingest_dryrun, live, oracle_src, parser_parity, pixel_code, project, replay,
                   sqldump)
from equiv.common import Report
from equiv.selftest import run_selftest, scenario

EQUIV = Path(common.EQUIV_DIR)


# --------------------------------------------------------------------------- oracle


def test_oracle_is_o_with_both_fixes():
    tree = oracle_src.oracle_tree()
    text = tree.path(oracle_src.FRA).read_text()
    assert all(marker in text for marker in oracle_src.FIX_MARKERS)
    # The working tree is the base commit, without the K1 fix: the tools must not use it.
    assert tree.root != common.REPO_ROOT


def test_oracle_functions_are_verbatim_source():
    tree = oracle_src.oracle_tree()
    src = tree.path(oracle_src.FRA).read_text()
    code = oracle_src.extract_functions(src, ["calculate_timespread_drift"])
    assert code in src and code.startswith("def calculate_timespread_drift(")
    with pytest.raises(common.EquivError):
        oracle_src.extract_functions(src, ["no_such_function"])


# --------------------------------------------------------------------------- replay


def test_replay_reports_json_path_of_first_byte():
    a = b'{"a": [1, 2, {"b": "x"}], "c": 1.5}\n'
    b = b'{"a": [1, 2, {"b": "y"}], "c": 1.5}\n'
    report = Report("t")
    assert not replay.compare_bytes(a, b, report)
    first = report.failures[0]
    assert first.rule == "bytes_equal" and first.path == "$.a[2].b"
    assert any(f.rule == "json_value" and f.path == "$.a[2].b" for f in report.failures)


@pytest.mark.parametrize("a,b,rule", [
    (b'{"x": 1.0}\n', b'{"x": 1}\n', "json_value"),            # float vs int
    (b'{"x": 1, "y": 2}\n', b'{"y": 2, "x": 1}\n', "json_value"),  # key order
    (b'{"x": 0.1}\n', b'{"x": 0.10}\n', "serialization"),      # same value, other text
    (b'{"x": NaN}\n', b'{"x": NaN}', "serialization"),         # trailing newline
    (b'{"x": "\\u00e9"}\n', '{"x": "\u00e9"}\n'.encode(), "serialization"),  # ensure_ascii
    (b"not json", b"not jsoN", "bytes_equal"),
])
def test_replay_differences(a, b, rule):
    report = Report("t")
    assert not replay.compare_bytes(a, b, report)
    assert rule in report.failed_rules()


def test_replay_equal_and_nan():
    report = Report("t")
    assert replay.compare_bytes(b'{"x": NaN, "y": -Infinity}\n', b'{"x": NaN, "y": -Infinity}\n', report)
    assert report.ok


def test_path_at_offset():
    data = b'{"rows": [[10, 20], [30, 40]], "k": {"z": null}}'
    assert replay.path_at_offset(data, data.index(b"30")) == "$.rows[1][0]"
    assert replay.path_at_offset(data, data.index(b"null")) == "$.k.z"
    assert replay.path_at_offset(data, data.index(b'"k"')) == "$.k"


def test_replay_dir_maps_video_containers(runs, tmp_path):
    a = runs[0]
    m = run_selftest.copy_run(a, tmp_path / "m")
    for p in (m.roll / "sidecars").glob("*.mp4"):
        p.rename(p.with_suffix(".mkv"))
    assert replay.compare_dirs(a.root, m.root, exclude=["*.db"]).ok
    next((m.roll / "sidecars").glob("*.mkv")).unlink()
    report = replay.compare_dirs(a.root, m.root, exclude=["*.db"])
    assert report.failed_rules() == ["file_set"]


def test_duplicate_keys_rejected():
    with pytest.raises(common.EquivError):
        common.loads_ordered('{"a": 1, "a": 2}')


# --------------------------------------------------------------------------- project


def test_projection_ignores_e1r_fields(runs, mutated):
    a = runs[0]

    def fn(doc):
        doc["queue_depths"][3][doc["serials"][0]] = 9
        doc["real_times"][5] = doc["real_times"][6]
        doc["sync_wait_cycles"][0] = 4
        doc["system_snapshots"] = [{"t": 1.0}]
    path = mutated.sidecars("clean")[-1]
    doc = common.load_json(path)
    fn(doc)
    run_selftest.write_sidecar(path, doc)
    # E1-R only: the projection is unchanged, while the bytes differ.
    assert project.compare_runs(a.clean, mutated.clean).ok
    assert not replay.compare_files(a.sidecars("clean")[-1], path).ok


def test_projection_ignores_envelope_order_and_ts_but_not_multiplicity(runs, mutated):
    a = runs[0]
    p = mutated.roll / "diagnostics.json"
    env = common.load_json(p)
    env.reverse()
    for e in env:
        e["ts"] = "2030-01-01T00:00:00.000000Z"
    p.write_text(json.dumps(env))
    assert project.compare_runs(a.roll, mutated.roll).ok
    p.write_text(json.dumps(env + [env[0]]))
    assert not project.compare_runs(a.roll, mutated.roll).ok


def test_projection_is_rerun_stable_and_lists_parts(runs):
    a, a2, b = runs
    ta = project.projection_text(project.project_run(a.roll, video_sequences=True))
    assert ta == project.projection_text(project.project_run(b.roll, video_sequences=True))
    doc = json.loads(ta)
    assert doc["parts"] == ["records", "sidecars", "nodeops_cst", "status", "diagnostics", "video_sequences"]
    assert all(e["kind"] == "status" for e in doc["status"])
    assert "queue_depths" not in doc["sidecars"][0] and "real_times" not in doc["sidecars"][0]
    # Event lists and counters come from the final file only (rollover files' live keys are E1-R).
    assert "frame_skip_events" not in doc["sidecars"][0] and "frame_skip_events" in doc["sidecars"][1]


def test_projection_missing_part_is_a_difference(runs, mutated):
    shutil.rmtree(mutated.roll / "nodeops")
    assert not project.compare_runs(runs[0].roll, mutated.roll).ok


def test_projection_rows_limit(runs, mutated):
    path = mutated.sidecars("clean")[-1]
    doc = common.load_json(path)
    for key in ("real_times", "timestamps", "frame_id", "queue_depths", "sync_wait_cycles",
                "sync_bottleneck_cameras"):
        doc[key] = doc[key][:50]  # a stop that landed 10 rows earlier
    run_selftest.write_sidecar(path, doc)
    assert not project.compare_runs(runs[0].clean, mutated.clean).ok
    assert project.compare_runs(runs[0].clean, mutated.clean, rows=50).ok


# --------------------------------------------------------------------------- live


def _edit(run, trial, fn, index=-1):
    path = run.sidecars(trial)[index]
    doc = common.load_json(path)
    out = fn(doc)
    run_selftest.write_sidecar(path, out or doc)


@pytest.mark.parametrize("count,ok", [(0, True), (1, True), (2, False)])
def test_snapshot_rule_is_plus_minus_one(runs, mutated, count, ok):
    # T = 59 / 29.08 + 1 s = 3.03 s, floor(T / 10) = 0: allowed counts are -1, 0, 1.
    _edit(mutated, "clean", lambda d: d.__setitem__("system_snapshots", [{"t": 1.0}] * count))
    report = run_selftest.check_live(runs[0], mutated, "clean")
    assert ("snapshot_count" not in report.failed_rules()) is ok


def test_snapshot_rule_long_trial():
    assert live.snapshot_count_window(34.5) == (2, 3, 4)   # T = 35.5 s
    assert live.snapshot_count_window(8.99) == (-1, 0, 1)  # T = 9.99 s
    assert live.snapshot_count_window(9.0) == (0, 1, 2)    # T = 10 s
    first = {"real_times": ["2026-12-09 12:00:00.000", "2026-12-09 12:00:10.000"]}
    final = {"real_times": ["2026-12-09 12:00:20.000", "2026-12-09 12:00:34.500"], "system_snapshots": []}
    for n, ok in ((1, False), (2, True), (3, True), (4, True), (5, False)):
        final["system_snapshots"] = [{}] * n
        report = Report("t")
        # The span is taken over the whole trial, not the final file alone.
        live.check_snapshot_count(live.Trial(["a", "b"], [first, final]), report)
        assert report.ok is ok, (n, report.render())


@pytest.mark.parametrize("name,mutate,rule", [
    ("ptp", lambda d: d["ptp_offset_end"].__setitem__(d["serials"][0], -250000), "ptp_offset_bound"),
    ("temp", lambda d: d["camera_temperature_start"].__setitem__(d["serials"][1], 49.5), "temperature"),
    ("unknown_key", lambda d: d.__setitem__("first_bad_frame", 3), "key_order"),
    ("version", lambda d: d.__setitem__("diagnostics_version", 3), "config_constants"),
    ("k2", lambda d: d.__setitem__("exposure_times", [15000, 20000]), "config_constants"),
    ("ts_decrease", lambda d: d["timestamps"][10].__setitem__(0, d["timestamps"][9][0]), "timestamps_increasing"),
    ("qd_keys", lambda d: d["queue_depths"].__setitem__(4, {d["serials"][1]: 0, d["serials"][0]: 0}),
     "queue_depths_keys"),
    ("waits", lambda d: d.__setitem__("sync_wait_cycles", [1] + [0] * (len(d["real_times"]) - 1)),
     "wait_row_fraction"),
    ("filename_time", lambda d: d.__setitem__("real_times", [t.replace("12:00:0", "12:00:1") for t in d["real_times"]]),
     "real_times_filename"),
    ("counters", lambda d: d["camera_error_summary"][d["serials"][0]].pop("frame_id_gaps"), "types_shapes"),
    ("hash_len", lambda d: d.__setitem__("camera_config_hash", "abc"), "types_shapes"),
])
def test_live_rule(runs, mutated, name, mutate, rule):
    _edit(mutated, "clean", lambda d: (mutate(d), None)[1])
    report = run_selftest.check_live(runs[0], mutated, "clean")
    assert rule in report.failed_rules(), report.render()


def test_cross_delta_rule(runs, mutated):
    def fn(doc):
        doc["frame_id_cross_delta"] = [{s: 0 for s in doc["serials"]} for _ in doc["real_times"]]
        doc["frame_id_cross_delta"][7][doc["serials"][1]] = 1
        return run_selftest.reorder(doc)
    _edit(mutated, "clean", fn)
    report = run_selftest.check_live(runs[0], mutated, "clean")
    assert "cross_delta_zero" in report.failed_rules()
    assert "compaction" not in report.failed_rules()  # not all-zero: keeping the key is correct


def test_live_accepts_unrecovered_gap_and_wrap():
    serials = ["1", "2"]
    doc = {
        "frame_id": [[65534, 5], [65535, 6], [0, 9], [1, 10]],
        "timestamps": [[10, 11], [20, 21], [30, 31], [40, 41]],
        "serials": serials,
        "frame_skip_events": [{"frame_idx": 2, "camera_serial": "2", "expected_frame_id": 7, "actual_frame_id": 9,
                               "gap_size": 2, "recovered": False}],
    }
    report = Report("t")
    opts = live.LiveOptions(skip_rules={"key_order", "required_keys", "types_shapes", "config_constants",
                                        "real_times_format", "real_times_filename", "compaction"})
    live.check_file(doc, "x", 0, 1, opts, report, "")
    assert "frame_id_step" not in report.failed_rules(), report.render()
    doc["frame_skip_events"] = []
    report = Report("t")
    live.check_file(doc, "x", 0, 1, opts, report, "")
    assert "frame_id_step" in report.failed_rules()


def test_live_single_trial_and_file_count(runs, tmp_path):
    a = runs[0]
    assert live.run_live(a.clean / "sidecars", None, run_selftest.live_opts("clean")).ok
    one = tmp_path / "one"
    one.mkdir()
    shutil.copy(a.sidecars("roll")[0], one)
    report = live.run_live(a.roll / "sidecars", one, run_selftest.live_opts("roll"))
    assert "file_count" in report.failed_rules()


def test_spread_rule_uses_oracle_function(runs):
    fn = oracle_src.load_fra_functions(["calculate_timespread_drift"])["calculate_timespread_drift"]
    doc = common.load_json(runs[0].sidecars("clean")[-1])
    record = common.load_json(runs[0].clean / "records.json")[0]
    assert live._quiet(fn, doc["timestamps"]) == record["timestamp_spread"]
    # All-placeholder timestamps give NaN, which Python reports as -1.
    assert live._quiet(fn, [[0, 0], [0, 0]]) == -1


# --------------------------------------------------------------------------- sqldump


def test_sqldump_shows_storage_classes(tmp_path):
    db = tmp_path / "x.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, spread INTEGER, name VARCHAR)")
    con.execute("INSERT INTO t (spread, name) VALUES (?, ?)", (-1.0, "a"))
    con.execute("INSERT INTO t (spread, name) VALUES (?, ?)", (0.25, None))
    con.commit()
    con.close()
    text = sqldump.dump_text(db)
    assert "integer:-1 | text:'a'" in text      # INTEGER affinity turned -1.0 into an integer
    assert "real:0.25 | null:NULL" in text
    assert "journal_mode=delete" in text
    assert text == sqldump.dump_text(db)


def test_sqldump_detects_wal_and_schema(tmp_path, runs):
    src = runs[0].root / "recordings.db"
    wal = tmp_path / "wal.db"
    shutil.copy(src, wal)
    con = sqlite3.connect(wal)
    con.execute("PRAGMA journal_mode=WAL")
    con.close()
    assert not sqldump.compare(src, wal).ok
    alt = tmp_path / "alt.db"
    shutil.copy(src, alt)
    con = sqlite3.connect(alt)
    con.execute("ALTER TABLE recordings ADD COLUMN comment VARCHAR")
    con.commit()
    con.close()
    assert not sqldump.compare(src, alt).ok


def test_sqldump_as_script(runs):
    """Rust tests call the file directly (plan §8 L-A)."""
    db = runs[0].root / "recordings.db"
    proc = subprocess.run([sys.executable, str(EQUIV / "sqldump.py"), str(db)], capture_output=True, text=True)
    assert proc.returncode == 0 and proc.stdout == sqldump.dump_text(db)
    proc = subprocess.run([sys.executable, str(EQUIV / "sqldump.py"), str(db) + ".missing"], capture_output=True)
    assert proc.returncode == 2


# --------------------------------------------------------------------------- parser parity


def test_parser_parity_detects_difference(runs, mutated):
    a = runs[0]

    def fn(doc):
        for row in doc["timestamps"][4:]:
            row[1] += 40_000_000  # 40 ms spread from row 4 on
    _edit(mutated, "roll", fn, index=0)
    report = parser_parity.compare(a.roll / "sidecars", mutated.roll / "sidecars")
    assert report.failed_rules() == ["parser_text_equal"]
    text, _ = parser_parity.session_text(a.roll / "sidecars")
    assert "<session>" in text or str(a.roll) not in text


def test_parser_categories_mode(runs):
    a, _, b = runs
    assert parser_parity.compare(a.roll / "sidecars", b.roll / "sidecars", categories_only=True).ok
    assert parser_parity.category("Camera 21219799: 3 skips (12.5 ms)") == "Camera #: # skips (# ms)"


def _ptp_session(directory, source, non_reference_end_ns):
    """A session of copies of one sidecar whose non-reference ``ptp_offset_end`` values are given (ns)."""
    directory.mkdir()
    doc = common.load_json(source)
    reference, other = [str(s) for s in doc["serials"]][:2]
    for i, value in enumerate(non_reference_end_ns):
        doc["ptp_offset_end"] = {reference: 0, other: value}
        (directory / f"t{i:02d}_20261209_12{i:02d}00.json").write_text(json.dumps(doc))
    return directory


def test_parser_categories_ptp_convergence_magnitude(runs, tmp_path):
    """H3 (d): the PTP-convergence lines only in B are excused only when both compared offsets are noise."""
    source = runs[0].sidecars("clean")[0]
    a = _ptp_session(tmp_path / "a", source, [32, 61, 49, 15, 201])  # 32 -> 201: A's session does not fire

    def notes_of(report):
        return [f.message for f in report.findings if f.level == "note"]

    # Noise (the recorded h3 c02 numbers): B "converges" 174 ns -> 24 ns, inside A's 15..201 ns. Both lines the
    # detector emits (insight and recommendation) become notes carrying the numbers.
    b = _ptp_session(tmp_path / "b", source, [174, 39, 56, 24])
    report = parser_parity.compare(a, b, categories_only=True)
    assert report.ok, report.render()
    notes = notes_of(report)
    assert len(notes) == 2
    assert all("not counted" in n and "174 -> 24 ns" in n and "15..201 ns" in n for n in notes)
    assert any("PTP offsets converging" in n for n in notes) and any("Wait longer" in n for n in notes)
    # Just above A's largest offset: fails, with the numbers, for both lines.
    above = _ptp_session(tmp_path / "above", source, [202, 39, 56, 24])
    report = parser_parity.compare(a, above, categories_only=True)
    assert report.failed_rules() == ["parser_categories"]
    assert len(report.failures) == 2 and all("202 -> 24 ns" in f.message for f in report.failures)
    # A really unconverged first trial (0.5 ms) fails even though sub-sessions of A's runs (61 -> 15) raise
    # the same number-stripped category, and even though no per-trial drift finding accompanies it.
    large = _ptp_session(tmp_path / "large", source, [500_000, 39, 56, 24])
    report = parser_parity.compare(a, large, categories_only=True)
    assert report.failed_rules() == ["parser_categories"]
    assert any("PTP offsets converging" in f.message and "500000 -> 24 ns" in f.message for f in report.failures)
    assert not notes_of(report)
    # A's own runs were far from converged (up to 60 us, but its whole session does not fire): B's 20 us first
    # trial is inside A's range yet above the absolute 10 us ceiling, so it still fails.
    loose = _ptp_session(tmp_path / "loose", source, [3_000, 60_000, 5_000, 4_000, 9_000])
    unconverged = _ptp_session(tmp_path / "unconverged", source, [20_000, 39, 56, 24])
    report = parser_parity.compare(loose, unconverged, categories_only=True)
    assert report.failed_rules() == ["parser_categories"]
    assert any("ceiling 10000 ns" in f.message for f in report.failures)
    # A's whole session raising the category itself is the plain rule: nothing to excuse.
    both = _ptp_session(tmp_path / "both", source, [180, 61, 49, 15, 20])
    report = parser_parity.compare(both, b, categories_only=True)
    assert report.ok and not notes_of(report)
    # A has no PTP offsets at all: nothing to measure B against, so it fails.
    bare = tmp_path / "bare"
    bare.mkdir()
    doc = common.load_json(source)
    doc.pop("ptp_offset_end", None)
    for i in range(4):
        (bare / f"t{i:02d}_20261209_12{i:02d}00.json").write_text(json.dumps(doc))
    assert parser_parity.compare(bare, b, categories_only=True).failed_rules() == ["parser_categories"]


def test_parser_categories_other_category_not_excused(runs, tmp_path, monkeypatch):
    """Only the convergence detector's own lines are excused: any other B-only category still fails."""
    source = runs[0].sidecars("clean")[0]
    a = _ptp_session(tmp_path / "a", source, [32, 61, 49, 15, 201])
    b = _ptp_session(tmp_path / "b", source, [174, 39, 56, 24])
    real = parser_parity.session_text

    def with_extra(directory):
        text, findings = real(directory)
        return (text, findings + ["Trial 2: frame count anomaly (#)"]) if Path(directory) == b else (text, findings)

    monkeypatch.setattr(parser_parity, "session_text", with_extra)
    report = parser_parity.compare(a, b, categories_only=True)
    assert [f.message for f in report.failures] == ["finding category only in B: Trial #: frame count anomaly (#)"]
    assert len([f for f in report.findings if f.level == "note"]) == 2


# --------------------------------------------------------------------------- ingest dry-run


def test_ingest_predicates_match_originals_on_names():
    listing = ["t_20260101_000000.123.mp4", "t_20260101_000000.124.mp4", "t_20260101_000000.json",
               "t_20260101_000000.123.encfail1.mp4", "t_20260101_000000.125.MP4", "other.123.mp4",
               "t_20260101_000000.123.mkv"]
    vids, rejected = ingest_dryrun.import_recording_discovery("t_20260101_000000", listing, "/d")
    assert vids == ["/d/t_20260101_000000.123.mp4", "/d/t_20260101_000000.124.mp4"]
    assert rejected == ["t_20260101_000000.123.encfail1.mp4", "t_20260101_000000.125.MP4", "other.123.mp4"]
    ids = ingest_dryrun.calibration_camera_ids(["/d/calibration_1.123.mp4", "/d/calibration_1.CAM_A.mp4"])
    assert ids == {123: ["/d/calibration_1.123.mp4"]}
    vids, skip = ingest_dryrun.push_calibration_discovery("/d/session_1", ["session_1.5.mp4"])
    assert vids == ["/d/session_1.5.mp4"] and "calibration_" in skip


def test_ingest_glob_copy_equals_real_glob(tmp_path):
    import glob
    import os

    names = ["calibration_20260312_151801.1.mp4", "calibration_20260312_151801.22.mp4",
             "calibration_20260312_151801.22.encfail1.mp4", "calibration_20260312_151801.json",
             "calibration_20260312_151801x.1.mp4", ".calibration_20260312_151801.1.mp4"]
    for n in names:
        (tmp_path / n).write_bytes(b"")
    base = str(tmp_path / "calibration_20260312_151801")
    vid_path, vid_basename = os.path.split(base)
    real = sorted(glob.glob(os.path.join(vid_path, f"{vid_basename}.*.mp4")))
    assert ingest_dryrun.push_calibration_discovery(base, os.listdir(tmp_path))[0] == real


def test_ingest_dryrun_mkv_only_and_encfail(runs, mutated):
    d = mutated.roll / "sidecars"
    assert ingest_dryrun.dry_run(d).ok
    stray = next(d.glob("*.mp4"))
    shutil.copy(stray, stray.with_name(stray.name.replace(".mp4", ".encfail1.mp4")))
    assert "import_recording" in ingest_dryrun.dry_run(d).failed_rules()
    for p in d.glob("*.mp4"):
        p.rename(p.with_suffix(".mkv"))
    report = ingest_dryrun.dry_run(d)
    assert "import_recording" in report.failed_rules()
    assert "remux has not run" in report.render()


def test_ingest_calibration_rules(tmp_path):
    base = "calibration_20260312_151801"
    (tmp_path / f"{base}.json").write_text(json.dumps({"serials": ["11", "12"]}))
    for s in ("11", "12"):
        (tmp_path / f"{base}.{s}.mp4").write_bytes(b"")
    assert ingest_dryrun.dry_run(tmp_path).ok
    (tmp_path / f"{base}.12.mp4").unlink()
    assert not ingest_dryrun.dry_run(tmp_path).ok


def test_ingest_staleness_trips_when_source_changes(tmp_path):
    """Source-hash staleness: a changed predicate in the DataJoint code fails the dry-run."""
    for src in ingest_dryrun.SOURCES:
        dest = tmp_path / src["file"]
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(common.REPO_ROOT / src["file"], dest)
    report = Report("t")
    assert ingest_dryrun.check_staleness(report, repo_root=tmp_path)
    # Comments and formatting do not matter ...
    dj = tmp_path / "multi_camera/datajoint/multi_camera_dj.py"
    dj.write_text(dj.read_text().replace("    for v in os.listdir(vid_path):",
                                         "    # reformatted\n    for v in os.listdir( vid_path ):"))
    assert ingest_dryrun.check_staleness(Report("t"), repo_root=tmp_path)
    # ... a changed predicate does.
    dj.write_text(dj.read_text().replace('if ext == ".mp4" and', 'if ext in (".mp4", ".mkv") and'))
    report = Report("t")
    assert not ingest_dryrun.check_staleness(report, repo_root=tmp_path)
    assert [f.path for f in report.failures] == ["import_recording.listdir_loop"]
    cal = tmp_path / "multi_camera/analysis/calibration.py"
    cal.write_text(cal.read_text().replace(r"r'\.(\d+)\.mp4$'", r"r'\.(\d+)\.(mp4|mkv)$'"))
    report = Report("t")
    ingest_dryrun.check_staleness(report, repo_root=tmp_path)
    assert "run_AniposeLib_calibration.regex_loop" in [f.path for f in report.failures]


def test_ingest_lock_is_current():
    report = Report("t")
    assert ingest_dryrun.check_staleness(report), report.render()


def test_ingest_module_has_no_datajoint_import():
    import ast

    for path in EQUIV.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or ""]
            for n in names:
                assert not n.startswith(("multi_camera", "pose_pipeline", "datajoint", "PySpin", "simple_pyspin")), \
                    f"{path}: imports {n}"


# --------------------------------------------------------------------------- CLI


def _cli(*args):
    return subprocess.run([sys.executable, str(EQUIV), *map(str, args)], capture_output=True, text=True)


def test_cli_exit_codes(runs):
    a, a2, b = runs
    side = a.sidecars("clean")[-1]
    assert _cli("replay", side, a2.sidecars("clean")[-1]).returncode == 0
    proc = _cli("replay", side, b.sidecars("clean")[-1])
    assert proc.returncode == 1 and "$." in proc.stdout
    assert _cli("replay", side, "/nonexistent/file").returncode == 2
    assert _cli("nonsense").returncode == 2
    assert _cli("project", a.roll, b.roll).returncode == 0
    assert _cli("live", a.clean / "sidecars", b.clean / "sidecars", "--healthy", "--utc-offset-hours", "0",
                "--records-a", a.clean / "records.json", "--records-b", b.clean / "records.json").returncode == 0
    assert _cli("ingest-dryrun", a.roll / "sidecars").returncode == 0
    assert _cli("parser-parity", a.roll / "sidecars", a2.roll / "sidecars").returncode == 0
    assert _cli("sqldump", a.root / "recordings.db", a2.root / "recordings.db").returncode == 0
    proc = _cli("video", "check", *a.sidecars("roll"), "--ext", "mp4", "--fps", scenario.FPS, "--pixel-codes",
                "--size", f"{scenario.WIDTH}x{scenario.HEIGHT}")
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_project_script_output_is_stable(runs, tmp_path):
    a, _, b = runs
    outs = []
    for run in (a, b):
        proc = subprocess.run([sys.executable, str(EQUIV / "project.py"), str(run.roll)], capture_output=True)
        assert proc.returncode == 0
        outs.append(proc.stdout)
    assert outs[0] == outs[1] and outs[0].endswith(b"\n")


# --------------------------------------------------------------------------- pixel code


def test_pixel_code_adapter_uses_the_oracle_definition():
    import cv2

    pc = pixel_code.load()
    assert pc.source == pixel_code.ORACLE_MODULE.resolve()  # one definition, owned by WP02
    for serial, fid in (("21219799", 1), ("CAM_A", 65535), ("21219801", 2**24 + 5), ("x", 123456)):
        raw = scenario.raw_frame(serial, fid)
        bgr = cv2.cvtColor(raw, cv2.COLOR_BAYER_RG2RGB)
        assert pc.decode(bgr) == (pc.serial_tag(serial), fid % pc.frame_id_mod)
        assert pc.decode(raw) == (pc.serial_tag(serial), fid % pc.frame_id_mod)
    black = np.zeros((scenario.HEIGHT, scenario.WIDTH, 3), np.uint8)
    assert pc.decode(black) is None and pc.is_black(black)
    dim = np.full_like(black, 4)
    assert pc.decode(dim) is None and not pc.is_black(dim)   # plan limit: max pixel <= 3
    noise = np.random.default_rng(1).integers(0, 255, (128, 160, 3), dtype=np.uint8)
    assert pc.decode(noise) is None and not pc.is_black(noise)
    assert pc.serial_tag("21219799") != pc.serial_tag("21219801")
    with pytest.raises(common.EquivError):
        pc.stamp(np.zeros((8, 8), np.uint8), "1", 1)


def test_pixel_code_module_override(tmp_path):
    with pytest.raises(common.EquivError):
        pixel_code.load(str(tmp_path / "missing.py"))
    bad = tmp_path / "bad.py"
    bad.write_text("FRAME_ID_BITS = 24\n")
    with pytest.raises(common.EquivError, match="lacks"):
        pixel_code.load(str(bad))
