"""WP70 metrics, non-inferiority statistics and gates (files only; no hardware)."""
from __future__ import annotations

import json

import pytest

from rust_acquisition.harness import bench

A, B = "24000001", "24000002"


def sidecar(path, rows=100, gaps=0, skipped=(), stream=None, alerts=0, timeouts=0, spread_ns=1000, drop=()):
    timestamps = [[0 if (r, 0) in skipped else 10**9 + r * 33_000_000, 10**9 + r * 33_000_000 + spread_ns]
                  for r in range(rows)]
    doc = {"serials": [A, B], "timestamps": timestamps,
           "camera_error_summary": {A: {"total_acquired": rows - len(skipped), "incomplete_frames": 0,
                                        "frame_id_gaps": gaps},
                                    B: {"total_acquired": rows, "incomplete_frames": 0, "frame_id_gaps": 0}},
           "timespread_alerts": {"count": alerts}, "sync_timeout_events": [{}] * timeouts,
           "camera_stream_stats": stream or {}}
    for key in drop:  # "camera_error_summary", or "<serial>.<key>" inside it
        if "." in key:
            del doc["camera_error_summary"][key.split(".")[0]][key.split(".")[1]]
        else:
            del doc[key]
    path.mkdir(parents=True, exist_ok=True)
    (path / "t_20260101_000000.json").write_text(json.dumps(doc))
    return str(path)


def run(tmp_path, name, **kwargs):
    return bench.trial_metrics(sidecar(tmp_path / name, **kwargs))


def test_trial_metrics_counts(tmp_path):
    m = run(tmp_path, "a", rows=50, gaps=2, skipped={(3, 0), (4, 0)}, alerts=1, timeouts=1)
    assert (m["rows"], m["camera_frames"], m["frame_id_gaps"], m["placeholders"]) == (50, 98, 2, 2)
    assert m["sync_timeout_events"] == 1 and m["timespread_alerts"] == 1 and len(m["spreads_ms"]) == 48
    assert bench.summarize(m)["spread_ms"]["p99"] == pytest.approx(0.001)
    with pytest.raises(bench.BenchError):
        bench.trial_metrics(str(tmp_path / "missing"))


def criteria(tmp_path, rust_kwargs, n=6, rows=300, latency=((10.0, 11.0), (10.5, 11.2)), **extra):
    python = [run(tmp_path, f"p{i}", rows=rows) for i in range(n)]
    rust = [run(tmp_path, f"r{i}", rows=rows, **(rust_kwargs if i == 0 else {})) for i in range(n)]
    out = bench.h3_criteria(python, rust, [latency[0]] * n, [latency[1]] * n, min_camera_frames=3000,
                            resamples=400, **extra)
    return {c["id"]: c for c in out}


def test_h3_equal_arms_are_non_inferior(tmp_path):
    c = criteria(tmp_path, {})
    assert all(item["pass"] for item in c.values()), c
    assert c["sample_size"]["python"] == 3600


def test_h3_fails_on_more_gaps_slower_start_wider_spread_and_small_samples(tmp_path):
    assert criteria(tmp_path, {"gaps": 9})["frame_id_gaps"]["pass"] is False
    assert criteria(tmp_path, {}, latency=((10.0, 11.0), (30.0, 31.0)))["first_frame_latency_ms"]["pass"] is False
    assert criteria(tmp_path, {"spread_ns": 2_000_000})["spread_p99_ms"]["pass"] is False
    # Failing to reject proves nothing: too few camera-frames fails by itself.
    small = criteria(tmp_path, {}, n=2, rows=50)
    assert small["sample_size"]["pass"] is False and small["frame_id_gaps"]["pass"] is True
    # A missing start metric is a failed criterion, not a skipped one.
    missing = criteria(tmp_path, {}, latency=((10.0,), ()))
    assert missing["first_frame_latency_ms"]["pass"] is False and "missing" in missing["first_frame_latency_ms"]


def test_rate_bound_is_above_the_point_estimate_when_runs_vary(tmp_path):
    python = [run(tmp_path, f"p{i}") for i in range(8)]
    rust = [run(tmp_path, f"r{i}", gaps=i % 2) for i in range(8)]
    result = bench.rate_diff_upper(python, rust, "frame_id_gaps", resamples=2000)
    assert result["difference"] == pytest.approx(25.0) and result["upper95"] > result["difference"]


def test_host_counters_read_fixtures_and_tolerate_absence(tmp_path):
    proc_root, sys_root = bench.write_host_fixture(str(tmp_path / "h1"), rx_dropped=5, rcvbuf_errors=7, time_squeeze=3)
    before = bench.HostCounters("enp6s0", proc_root, sys_root).snapshot()
    assert before == {"rx_dropped": 5, "udp_rcvbuf_errors": 7, "udp_in_errors": 7, "time_squeeze": 3}
    proc_root, sys_root = bench.write_host_fixture(str(tmp_path / "h2"), rx_dropped=6, rcvbuf_errors=7, time_squeeze=4)
    after = bench.HostCounters("enp6s0", proc_root, sys_root).snapshot()
    assert bench.HostCounters.delta(before, after) == {"rx_dropped": 1, "udp_rcvbuf_errors": 0, "udp_in_errors": 0,
                                                       "time_squeeze": 1}
    absent = bench.HostCounters("nope0", str(tmp_path / "x"), str(tmp_path / "y")).snapshot()
    assert absent["rx_dropped"] is None and bench.HostCounters.delta(before, absent)["rx_dropped"] is None


ZERO = {node: 0 for node in bench.TL_ZERO + (bench.TL_RELATIVE,)}
HOST = {"rx_dropped": 0, "udp_rcvbuf_errors": 0, "udp_in_errors": 0, "time_squeeze": 0}


def rust_report(**changes):
    report = {"tl_stream_delta": {A: dict(ZERO), B: dict(ZERO)}, "discovery_calls_during_recording": 0,
              "recorder_overflow_drops": 0, "nvenc_sessions": {"opened": 0, "closed": 0}}
    report.update(changes)
    return report


def gates(tmp_path, report=None, host=None, python_host=None, video_ok=True, **rust_kwargs):
    rust = run(tmp_path, "rs", **rust_kwargs)
    python = run(tmp_path, "py")
    out = bench.h4_gates(report or rust_report(), rust, host or HOST, python, {}, python_host or HOST, video_ok)
    return {g["id"]: g for g in out}, out


def test_h4_gates_pass_on_a_clean_step(tmp_path):
    by_id, all_gates = gates(tmp_path)
    assert bench.gates_pass(all_gates), [g for g in all_gates if not g["pass"]]
    assert by_id["StreamDroppedFrameCount_le_python"]["note"].startswith("Python did not report")


def test_h4_absolute_gates_fail_regardless_of_python(tmp_path):
    missed = rust_report()
    missed["tl_stream_delta"][A]["StreamMissedPacketCount"] = 1
    assert gates(tmp_path, missed)[0]["StreamMissedPacketCount_delta_zero"]["status"] == "fail"
    assert gates(tmp_path, gaps=1)[0]["frame_id_gaps_zero"]["status"] == "fail"
    assert gates(tmp_path, rust_report(discovery_calls_during_recording=1))[0]["discovery_calls_zero"]["pass"] is False
    # Socket-buffer overflow is absolute even if Python lost more.
    host = dict(HOST, udp_rcvbuf_errors=2)
    assert gates(tmp_path, host=host, python_host=dict(HOST, udp_rcvbuf_errors=50))[0][
        "udp_rcvbuf_errors_delta_zero"]["pass"] is False
    assert gates(tmp_path, video_ok=False)[0]["mkv_frame_count_model"]["status"] == "fail"
    unbalanced = gates(tmp_path, rust_report(nvenc_sessions={"opened": 4, "closed": 3}))[0]
    assert unbalanced["nvenc_sessions_balanced"]["pass"] is False


def test_h4_missing_evidence_is_not_a_pass(tmp_path):
    by_id, all_gates = gates(tmp_path, {"tl_stream_delta": {A: dict(ZERO)}})
    assert by_id["StreamMissedPacketCount_delta_zero"]["status"] == "missing"
    assert by_id["discovery_calls_zero"]["status"] == "missing" and not bench.gates_pass(all_gates)
    assert gates(tmp_path, video_ok=None)[0]["mkv_frame_count_model"]["status"] == "missing"
    # NVENC sessions: H4 runs the production topology, so "not reported" is missing, not a pass.
    for sessions in (None, {}, {"opened": 4}, "n/a"):
        by_id, all_gates = gates(tmp_path, rust_report(nvenc_sessions=sessions))
        assert by_id["nvenc_sessions_balanced"]["status"] == "missing" and not bench.gates_pass(all_gates), sessions
    assert gates(tmp_path, rust_report(nvenc_sessions={"opened": 4, "closed": 4}))[0][
        "nvenc_sessions_balanced"]["status"] == "pass"
    # A sidecar without camera_error_summary (or without the key) does not show "zero gaps".
    for drop in (["camera_error_summary"], [f"{B}.frame_id_gaps"]):
        by_id, all_gates = gates(tmp_path, drop=drop)
        assert by_id["frame_id_gaps_zero"]["status"] == "missing" and by_id["frame_id_gaps_zero"]["value"] is None
        assert "does not report" in by_id["frame_id_gaps_zero"]["note"] and not bench.gates_pass(all_gates)


def test_trial_metrics_lists_missing_summary_evidence(tmp_path):
    full = run(tmp_path, "full")
    assert full["missing"] == [] and full["frame_id_gaps_by_camera"] == {A: 0, B: 0}
    bare = run(tmp_path, "bare", drop=["camera_error_summary"])
    assert len(bare["missing"]) == 6 and f"camera_error_summary[{A}].frame_id_gaps" in bare["missing"]
    assert bare["frame_id_gaps_by_camera"] == {A: None, B: None} and bare["frame_id_gaps"] == 0
    part = run(tmp_path, "part", drop=[f"{A}.total_acquired"])
    assert part["missing"] == [f"camera_error_summary[{A}].total_acquired"]
    assert bench.missing_evidence([full, part], "total_acquired") == part["missing"]
    assert bench.missing_evidence([full, part], "frame_id_gaps") == []


def test_h3_counter_criteria_fail_when_a_summary_is_absent(tmp_path):
    for arm in ("python", "rust"):
        python = [run(tmp_path, f"{arm}p{i}", rows=300, drop=["camera_error_summary"] if (arm, i) == ("python", 1)
                      else []) for i in range(4)]
        rust = [run(tmp_path, f"{arm}r{i}", rows=300, drop=["camera_error_summary"] if (arm, i) == ("rust", 2)
                    else []) for i in range(4)]
        out = {c["id"]: c for c in bench.h3_criteria(python, rust, [(10.0,)] * 4, [(10.0,)] * 4,
                                                     min_camera_frames=1000, resamples=200)}
        for name in ("sample_size", "incomplete_frames", "frame_id_gaps"):
            assert out[name]["pass"] is False and "does not report" in out[name]["missing"], (arm, name)
        # These are computed from the rows, or absent-means-zero in the reference (fra:2196-2200).
        for name in ("placeholders", "sync_timeout_events", "timespread_alerts", "spread_p99_ms"):
            assert out[name]["pass"] is True and "missing" not in out[name], (arm, name)


def test_h4_live_rule_table_is_a_gate_when_given(tmp_path):
    rust, python = run(tmp_path, "rs"), run(tmp_path, "py")
    def with_live(live):
        out = bench.h4_gates(rust_report(), rust, HOST, python, {}, HOST, True, live=live)
        return {g["id"]: g for g in out}, out
    by_id, all_gates = with_live({"ok": True, "failed_rules": []})
    assert by_id["live_rules"]["status"] == "pass" and bench.gates_pass(all_gates)
    by_id, all_gates = with_live({"ok": False, "failed_rules": ["key_set"]})
    assert by_id["live_rules"]["status"] == "fail" and by_id["live_rules"]["value"] == ["key_set"]
    assert not bench.gates_pass(all_gates)


def test_h4_relative_gates_compare_with_python(tmp_path):
    worse = gates(tmp_path, host=dict(HOST, rx_dropped=5), python_host=dict(HOST, rx_dropped=4))[0]
    assert worse["rx_dropped_delta_le_python"]["pass"] is False
    better = gates(tmp_path, host=dict(HOST, rx_dropped=3), python_host=dict(HOST, rx_dropped=4))[0]
    assert better["rx_dropped_delta_le_python"]["pass"] is True
    unknown = gates(tmp_path, host=dict(HOST, rx_dropped=None))[0]
    assert unknown["rx_dropped_delta_le_python"]["status"] == "missing"


def test_h4m_gates(tmp_path):
    metrics = {"recorder_overflow_drops": 0, "synth_drops": 0, "grab_service_ms": {"p99": 0.4, "max": 3.0},
               "grab_gap_periods": {"p999": 1.2}, "lane_lag_s": {"p99": 0.1, "max": 0.3},
               "aligner_row_latency_ms": {"p99": 40.0}}
    rust = run(tmp_path, "rs")
    good = bench.h4m_gates(rust_report(lane_count=12, metrics=metrics), rust, [A, B], expected_lanes=12)
    assert bench.gates_pass(good)
    slow = dict(metrics, lane_lag_s={"p99": 0.9, "max": 0.3})
    by_id = {g["id"]: g for g in bench.h4m_gates(rust_report(lane_count=11, metrics=slow), rust, [A, B], 12)}
    assert by_id["s12_lane_lag_s_p99"]["status"] == "fail" and by_id["lane_count"]["status"] == "fail"
    bare = {g["id"]: g for g in bench.h4m_gates({}, rust, [A, B], 12)}
    assert bare["lane_count"]["status"] == "missing" and bare["s12_synth_drops"]["status"] == "missing"
    assert bare["real_camera_gaps_zero"]["status"] == "pass"
    # H4m has no Python arm, so the gap gate itself must notice a sidecar without the summary.
    empty = run(tmp_path, "rs-bare", drop=["camera_error_summary"])
    by_id = {g["id"]: g for g in bench.h4m_gates(rust_report(lane_count=12, metrics=metrics), empty, [A, B], 12)}
    assert by_id["real_camera_gaps_zero"]["status"] == "missing"
    assert by_id["real_camera_gaps_zero"]["value"] == {A: None, B: None}


def test_h4m_grab_service_p99_only_warns_and_the_hard_limit_is_50_ms(tmp_path):
    """D-new: grab_service p99 > 1 ms warns; only max (or p999 without max) > 50 ms fails."""
    metrics = {"recorder_overflow_drops": 0, "synth_drops": 0, "grab_service_ms": {"p99": 1.4, "max": 12.0},
               "grab_gap_periods": {"p999": 1.2}, "lane_lag_s": {"p99": 0.1, "max": 0.3},
               "aligner_row_latency_ms": {"p99": 40.0}}
    rust = run(tmp_path, "rs")

    def by_id(grab):
        gates = bench.h4m_gates(rust_report(lane_count=12, metrics=dict(metrics, grab_service_ms=grab)),
                                rust, [A, B], 12)
        return gates, {g["id"]: g for g in gates}

    # p99 1.4 ms and max 12 ms (both failed before D-new): pass with one warning.
    gates, rows = by_id({"p99": 1.4, "max": 12.0})
    assert bench.gates_pass(gates)
    assert rows["s12_grab_service_ms_p99"]["status"] == "warn" and rows["s12_grab_service_ms_p99"]["pass"]
    assert rows["s12_grab_service_ms_p99"]["kind"] == "warning"
    assert "warning only" in rows["s12_grab_service_ms_p99"]["note"]
    assert rows["s12_grab_service_ms_max"]["status"] == "pass" and rows["s12_grab_service_ms_max"]["limit"] == 50.0
    warnings = bench.gate_warnings(gates)
    assert len(warnings) == 1 and warnings[0].startswith("warn s12_grab_service_ms_p99: 1.4 > 1.0")
    # Below 1 ms: no warning.
    gates, rows = by_id({"p99": 0.4, "max": 3.0})
    assert rows["s12_grab_service_ms_p99"]["status"] == "pass" and bench.gate_warnings(gates) == []
    # A stall above 50 ms fails, however good the p99 is.
    gates, rows = by_id({"p99": 0.4, "max": 50.1})
    assert not bench.gates_pass(gates) and rows["s12_grab_service_ms_max"]["status"] == "fail"
    gates, _ = by_id({"p99": 0.4, "max": 50.0})
    assert bench.gates_pass(gates)
    # Without max, p999 is judged against 50 ms and the note says so.
    gates, rows = by_id({"p99": 2.0, "p999": 60.0})
    assert rows["s12_grab_service_ms_max"]["status"] == "fail" and rows["s12_grab_service_ms_max"]["value"] == 60.0
    assert "judged on p999" in rows["s12_grab_service_ms_max"]["note"]
    gates, rows = by_id({"p99": 2.0, "p999": 20.0})
    assert bench.gates_pass(gates) and rows["s12_grab_service_ms_p99"]["status"] == "warn"
    # Neither max nor p999: the hard gate is missing evidence and fails; the p99 row warns.
    gates, rows = by_id({})
    assert rows["s12_grab_service_ms_max"]["status"] == "missing" and not bench.gates_pass(gates)
    assert rows["s12_grab_service_ms_p99"]["status"] == "warn" and rows["s12_grab_service_ms_p99"]["pass"]
    # The absolute loss gates still fail on their own.
    lossy = bench.h4m_gates(rust_report(lane_count=12, metrics=dict(metrics, synth_drops=1)), rust, [A, B], 12)
    assert not bench.gates_pass(lossy)
