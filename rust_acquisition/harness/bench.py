"""Metrics, statistics and gates of the WP70 hardware differential (plan §8 L-D: H3, H4, H4m).

This module only reads files (sidecars, engine ``REPORT.json``, ``/proc`` and
``/sys`` counters).  It never touches a camera.

* :func:`trial_metrics` - the per-run counters of H3 from a trial's sidecars:
  camera-frames, incomplete frames, frame-id gaps, placeholders,
  ``sync_timeout_events``, timespread alerts, the per-row timestamp spread and
  the TL-stream deltas of ``camera_stream_stats``.
* :func:`h3_criteria` - the H3 **non-inferiority** criteria.  For each counter
  the upper bound of the one-sided 95% CI of (Rust - Python) per 10^4
  camera-frames, by block bootstrap with blocks = runs, must be ``<= delta``;
  the same for the median first-frame latency (margin 5 ms) and the pooled
  per-frame spread p99 (margin 0.1 ms).  A step with fewer camera-frames per
  arm than required fails ``sample_size``: failing to reject proves nothing.
* :class:`HostCounters` - ``rx_dropped`` of the camera NIC, ``Udp
  RcvbufErrors``/``InErrors`` and the softnet ``time_squeeze`` sum, with deltas.
* :func:`h4_gates` - the H4 absolute gates for Rust and the criteria relative to
  Python at the same step.  A value the Rust engine did not report is
  ``missing`` and fails the gate: absent evidence is not a pass.  That includes
  the sidecar's ``camera_error_summary`` (``trial_metrics()["missing"]``) and
  ``nvenc_sessions``.
* :func:`h4m_gates` - the mixed-rig gates (QA §6.3 S12 thresholds).  The grab-service p99
  (<= 1 ms) only warns (:data:`S12_WARN`, status ``"warn"``); the hard grab-service limit is
  50 ms on the max (D-new, proposed, owner may veto).

The margins in :data:`DELTAS` are the values **proposed** in plan D9b; they are
not yet confirmed by the owner, and every report says so.

Tests: ``rust_acquisition/harness/tests/test_wp70_bench.py``.
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np

#: Plan D9b (proposed): per 10^4 camera-frames for the counters, ms for the latency and the spread.
DELTAS = {"incomplete_frames": 1.0, "frame_id_gaps": 1.0, "placeholders": 1.0, "sync_timeout_events": 0.5,
          "timespread_alerts": 0.5, "first_frame_latency_ms": 5.0, "spread_p99_ms": 0.1}
DELTAS_STATUS = "proposed in plan D9b; not yet confirmed by the owner"
COUNTERS = ("incomplete_frames", "frame_id_gaps", "placeholders", "sync_timeout_events", "timespread_alerts")
BOOTSTRAP_RESAMPLES = 10_000
#: Rust must report these TL-stream deltas per camera (H4 absolute gates).
TL_ZERO = ("StreamMissedPacketCount", "StreamLostFrameCount", "TransferQueueOverflowCount")
TL_RELATIVE = "StreamDroppedFrameCount"
#: QA §6.3 S12 thresholds used by H4m that **fail** the step: (path in REPORT ``metrics``, limit, unit).
#: The grab-service gate (D-new, proposed by the lead 2026-12-10, owner may veto): each camera has
#: 10 stream buffers (~340 ms at 29 fps), so only a stall that eats a meaningful part of that buffer
#: is a loss risk.  The hard limit is 50 ms on ``max``, or on ``p999`` when ``max`` is not recorded
#: (:data:`S12_FALLBACK`).  Loss itself is gated absolutely (drops, gaps, TL counters).
S12 = (
    (("recorder_overflow_drops",), 0, "frames"),
    (("synth_drops",), 0, "frames"),
    (("grab_service_ms", "max"), 50.0, "ms"),
    (("grab_gap_periods", "p999"), 1.5, "frame periods"),
    (("lane_lag_s", "p99"), 0.5, "s"),
    (("lane_lag_s", "max"), 2.0, "s"),
    (("aligner_row_latency_ms", "p99"), 150.0, "ms"),
)
#: A hard S12 path that is judged on another quantity when the engine did not record it.
S12_FALLBACK = {("grab_service_ms", "max"): ("grab_service_ms", "p999")}
#: S12 thresholds that only **warn** (reported, never fail the step): (path, limit, unit).
#: grab_service p99 <= 1 ms was a hard gate until D-new; it is ~300x stricter than the buffer depth,
#: and real cameras exceed it from 4 lanes up on the test host while losing 0 frames.
S12_WARN = (
    (("grab_service_ms", "p99"), 1.0, "ms"),
)
D_NEW_NOTE = "D-new (proposed by lead 2026-12-10, owner may veto)"


#: Per-camera keys of the final sidecar's ``camera_error_summary`` that the criteria read.
SUMMARY_KEYS = ("total_acquired", "incomplete_frames", "frame_id_gaps")


def missing_evidence(runs: Sequence[Mapping], key: str) -> list:
    """The ``missing`` entries of :func:`trial_metrics` results that concern ``key`` (a summary key)."""
    return sorted({item for run in runs for item in run.get("missing", ()) if item.endswith("." + key)})


class BenchError(Exception):
    """A run's outputs cannot be measured."""


# --------------------------------------------------------------------------------------
# Per-run metrics
# --------------------------------------------------------------------------------------


def sidecars_of(recording_dir: str) -> list:
    """A trial's sidecars in file order (name order = time order)."""
    return sorted(glob.glob(os.path.join(recording_dir, "*.json")))


def _load(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def trial_metrics(recording_dir: str) -> dict:
    """The H3/H4 counters of one trial (all of its sidecars; the final file holds the summaries)."""
    files = sidecars_of(recording_dir)
    if not files:
        raise BenchError(f"no sidecar in {recording_dir}")
    docs = [_load(path) for path in files]
    final = docs[-1]
    serials = [str(s) for s in final.get("serials", [])]
    summary = final.get("camera_error_summary") or {}
    rows = sum(len(doc.get("timestamps", [])) for doc in docs)
    placeholders = 0
    spreads_ms: list = []
    for doc in docs:
        for row in doc.get("timestamps", []):
            live = [t for t in row if t != 0]
            placeholders += len(row) - len(live)
            if len(live) > 1:
                spreads_ms.append((max(live) - min(live)) / 1e6)
    # Evidence the final sidecar does not hold.  The counters below stay numeric (0) so that sums and
    # bootstraps work, but every gate and criterion that reads one of them consults ``missing`` first:
    # an absent ``camera_error_summary`` entry is not "zero gaps".  (``timespread_alerts`` and
    # ``sync_timeout_events`` are different: the reference writes those keys only when an event
    # occurred, fra:2196-2200, so their absence means zero.)
    missing = [f"camera_error_summary[{s}].{key}" for s in serials for key in SUMMARY_KEYS
               if not isinstance((summary.get(s) or {}).get(key), (int, float))]
    if not serials:
        missing.append("serials")
    total_acquired = sum(int((summary.get(s) or {}).get("total_acquired", 0)) for s in serials)
    alerts = final.get("timespread_alerts") or {}
    stream = final.get("camera_stream_stats") or {}
    return {
        "files": [os.path.basename(path) for path in files],
        "serials": serials,
        "rows": rows,
        "camera_frames": total_acquired if total_acquired else rows * len(serials),
        "total_acquired": {s: int((summary.get(s) or {}).get("total_acquired", 0)) for s in serials},
        "incomplete_frames": sum(int((summary.get(s) or {}).get("incomplete_frames", 0)) for s in serials),
        "frame_id_gaps": sum(int((summary.get(s) or {}).get("frame_id_gaps", 0)) for s in serials),
        "frame_id_gaps_by_camera": {s: (int(summary[s]["frame_id_gaps"])
                                        if f"camera_error_summary[{s}].frame_id_gaps" not in missing else None)
                                    for s in serials},
        "missing": missing,
        "placeholders": placeholders,
        "sync_timeout_events": len(final.get("sync_timeout_events") or []),
        "timespread_alerts": int(alerts.get("count", 0)) if isinstance(alerts, Mapping) else 0,
        "frame_skip_events": len(final.get("frame_skip_events") or []),
        "ptp_jump_events": len(final.get("ptp_jump_events") or []),
        "spreads_ms": spreads_ms,
        "camera_stream_stats": {s: dict(stream.get(s) or {}) for s in serials},
    }


def summarize(metrics: Mapping) -> dict:
    """``trial_metrics`` without the per-row list (for REPORT.json)."""
    out = {k: v for k, v in metrics.items() if k != "spreads_ms"}
    spreads = metrics.get("spreads_ms") or []
    out["spread_ms"] = ({"n": len(spreads), "median": float(np.median(spreads)),
                         "p99": float(np.percentile(spreads, 99)), "max": float(np.max(spreads))}
                        if spreads else {"n": 0})
    return out


# --------------------------------------------------------------------------------------
# Block bootstrap (blocks = runs)
# --------------------------------------------------------------------------------------


def _resample_indices(rng: np.random.Generator, n: int, resamples: int) -> np.ndarray:
    return rng.integers(0, n, size=(resamples, n))


def rate_diff_upper(python_runs: Sequence[Mapping], rust_runs: Sequence[Mapping], counter: str,
                    resamples: int = BOOTSTRAP_RESAMPLES, seed: int = 70, per: float = 1e4) -> dict:
    """Upper bound of the one-sided 95% CI of (Rust - Python) events per ``per`` camera-frames."""
    rng = np.random.default_rng(seed)

    def arm(runs):
        counts = np.array([float(r[counter]) for r in runs])
        frames = np.array([float(r["camera_frames"]) for r in runs])
        if not len(runs) or frames.sum() <= 0:
            raise BenchError(f"no camera-frames to bootstrap {counter}")
        index = _resample_indices(rng, len(runs), resamples)
        return counts.sum() / frames.sum() * per, counts[index].sum(axis=1) / frames[index].sum(axis=1) * per

    python_rate, python_boot = arm(python_runs)
    rust_rate, rust_boot = arm(rust_runs)
    return {"python": python_rate, "rust": rust_rate, "difference": rust_rate - python_rate,
            "upper95": float(np.percentile(rust_boot - python_boot, 95))}


def statistic_diff_upper(python_blocks: Sequence[Sequence[float]], rust_blocks: Sequence[Sequence[float]],
                         statistic: str, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = 71,
                         max_pool: int = 4000) -> dict:
    """Upper 95% bound of (Rust - Python) of a pooled statistic (``median`` or ``p99``), blocks = runs.

    Each run's values are thinned to at most ``max_pool // n_runs`` evenly spaced order statistics
    before the bootstrap, which keeps the quantiles and bounds the cost.
    """
    rng = np.random.default_rng(seed)
    fn = {"median": lambda a: np.median(a, axis=1), "p99": lambda a: np.percentile(a, 99, axis=1)}[statistic]
    point = {"median": np.median, "p99": lambda a: np.percentile(a, 99)}[statistic]

    def arm(blocks):
        blocks = [np.sort(np.asarray(b, dtype=float)) for b in blocks if len(b)]
        if not blocks:
            raise BenchError(f"no values to bootstrap the {statistic}")
        size = max(1, min(min(len(b) for b in blocks), max_pool // len(blocks)))
        thin = np.stack([b[np.linspace(0, len(b) - 1, size).round().astype(int)] for b in blocks])
        index = _resample_indices(rng, len(blocks), resamples)
        return float(point(np.concatenate(blocks))), fn(thin[index].reshape(resamples, -1))

    python_value, python_boot = arm(python_blocks)
    rust_value, rust_boot = arm(rust_blocks)
    return {"python": python_value, "rust": rust_value, "difference": rust_value - python_value,
            "upper95": float(np.percentile(rust_boot - python_boot, 95))}


def _criterion(name: str, result: Mapping, margin: float, unit: str) -> dict:
    return {"id": name, "unit": unit, "margin": margin, **{k: round(float(v), 6) for k, v in result.items()},
            "pass": bool(result["upper95"] <= margin)}


def h3_criteria(python_runs: Sequence[Mapping], rust_runs: Sequence[Mapping],
                python_latency_ms: Sequence[Sequence[float]], rust_latency_ms: Sequence[Sequence[float]],
                deltas: Optional[Mapping] = None, min_camera_frames: int = 30_000,
                resamples: int = BOOTSTRAP_RESAMPLES, seed: int = 70) -> list:
    """The H3 criteria (a), (b) and (c) of one step.  ``*_runs`` are :func:`trial_metrics` dicts;
    ``*_latency_ms`` hold, per run, the per-camera first-frame latencies."""
    deltas = dict(DELTAS, **(deltas or {}))
    frames = {"python": sum(r["camera_frames"] for r in python_runs),
              "rust": sum(r["camera_frames"] for r in rust_runs)}
    criteria = [{"id": "sample_size", "unit": "camera-frames per arm", "margin": min_camera_frames,
                 "python": frames["python"], "rust": frames["rust"], "runs_python": len(python_runs),
                 "runs_rust": len(rust_runs),
                 "pass": bool(min(frames.values()) >= min_camera_frames and len(python_runs) == len(rust_runs))}]
    both = list(python_runs) + list(rust_runs)
    absent = missing_evidence(both, "total_acquired")
    if absent:  # camera-frames were estimated as rows x cameras: not evidence of the sample size
        criteria[0].update({"pass": False, "missing": "the final sidecar does not report " + ", ".join(absent[:4])})
    for counter in COUNTERS:
        absent = missing_evidence(both, counter) if counter in SUMMARY_KEYS else []
        if absent:
            criteria.append({"id": counter, "unit": "per 1e4 camera-frames", "margin": deltas[counter],
                             "pass": False,
                             "missing": "the final sidecar does not report " + ", ".join(absent[:4])})
            continue
        criteria.append(_criterion(counter, rate_diff_upper(python_runs, rust_runs, counter, resamples, seed),
                                   deltas[counter], "per 1e4 camera-frames"))
    if any(len(b) for b in python_latency_ms) and any(len(b) for b in rust_latency_ms):
        criteria.append(_criterion("first_frame_latency_ms", statistic_diff_upper(
            python_latency_ms, rust_latency_ms, "median", resamples, seed + 1),
            deltas["first_frame_latency_ms"], "ms (median)"))
    else:
        criteria.append({"id": "first_frame_latency_ms", "unit": "ms (median)",
                         "margin": deltas["first_frame_latency_ms"], "pass": False,
                         "missing": "an engine did not report first_frame_latency_ns"})
    criteria.append(_criterion("spread_p99_ms", statistic_diff_upper(
        [r["spreads_ms"] for r in python_runs], [r["spreads_ms"] for r in rust_runs], "p99", resamples, seed + 2),
        deltas["spread_p99_ms"], "ms (pooled p99)"))
    return criteria


# --------------------------------------------------------------------------------------
# Host counters
# --------------------------------------------------------------------------------------


@dataclass
class HostCounters:
    """Reads the receive-loss counters of this host (read-only; ``proc_root``/``sys_root`` for fixtures)."""

    iface: str = "enp6s0"
    proc_root: str = "/proc"
    sys_root: str = "/sys"

    def snapshot(self) -> dict:
        out: dict = {}
        path = os.path.join(self.sys_root, "class", "net", self.iface, "statistics", "rx_dropped")
        try:
            with open(path, "r", encoding="ascii") as handle:
                out["rx_dropped"] = int(handle.read().strip())
        except (OSError, ValueError):
            out["rx_dropped"] = None
        out.update({"udp_rcvbuf_errors": None, "udp_in_errors": None, "time_squeeze": None})
        try:
            with open(os.path.join(self.proc_root, "net", "snmp"), "r", encoding="ascii") as handle:
                udp = [line.split() for line in handle if line.startswith("Udp:")]
            if len(udp) >= 2:
                table = dict(zip(udp[0][1:], map(int, udp[1][1:])))
                out["udp_rcvbuf_errors"] = table.get("RcvbufErrors")
                out["udp_in_errors"] = table.get("InErrors")
        except (OSError, ValueError):
            pass
        try:
            with open(os.path.join(self.proc_root, "net", "softnet_stat"), "r", encoding="ascii") as handle:
                out["time_squeeze"] = sum(int(line.split()[2], 16) for line in handle if len(line.split()) > 2)
        except (OSError, ValueError):
            pass
        return out

    @staticmethod
    def delta(before: Mapping, after: Mapping) -> dict:
        return {key: (None if before.get(key) is None or after.get(key) is None else after[key] - before[key])
                for key in ("rx_dropped", "udp_rcvbuf_errors", "udp_in_errors", "time_squeeze")}


def write_host_fixture(root: str, iface: str = "enp6s0", rx_dropped: int = 0, rcvbuf_errors: int = 0,
                       time_squeeze: int = 0) -> tuple:
    """Write fixture ``proc``/``sys`` trees (synthetic runs and tests); returns ``(proc_root, sys_root)``."""
    proc_root, sys_root = os.path.join(root, "proc"), os.path.join(root, "sys")
    stats = os.path.join(sys_root, "class", "net", iface, "statistics")
    os.makedirs(stats, exist_ok=True)
    os.makedirs(os.path.join(proc_root, "net"), exist_ok=True)
    with open(os.path.join(stats, "rx_dropped"), "w", encoding="ascii") as handle:
        handle.write(f"{rx_dropped}\n")
    with open(os.path.join(proc_root, "net", "snmp"), "w", encoding="ascii") as handle:
        handle.write("Udp: InDatagrams NoPorts InErrors OutDatagrams RcvbufErrors SndbufErrors\n"
                     f"Udp: 1000 0 {rcvbuf_errors} 1000 {rcvbuf_errors} 0\n")
    with open(os.path.join(proc_root, "net", "softnet_stat"), "w", encoding="ascii") as handle:
        handle.write(f"00000100 00000000 {time_squeeze:08x} 00000000\n")
    return proc_root, sys_root


# --------------------------------------------------------------------------------------
# H4 / H4m gates
# --------------------------------------------------------------------------------------


def gate(name: str, kind: str, value: Any, limit: Any, ok: Optional[bool], note: str = "") -> dict:
    """One gate row.  ``ok is None`` means the evidence is missing, which fails the gate."""
    status = "missing" if ok is None else ("pass" if ok else "fail")
    return {"id": name, "kind": kind, "value": value, "limit": limit, "status": status, "pass": ok is True,
            "note": note}


_gate = gate


def tl_delta(report: Mapping, metrics: Mapping, node: str) -> Optional[dict]:
    """Per-camera delta of a TL-stream counter: the engine report's ``tl_stream_delta`` first, then the
    sidecar's ``camera_stream_stats``.  ``None`` if any camera lacks the value."""
    out = {}
    reported = report.get("tl_stream_delta") or {}
    for serial in metrics["serials"]:
        value = (reported.get(serial) or {}).get(node)
        if value is None:
            value = (metrics["camera_stream_stats"].get(serial) or {}).get(node)
        if value is None:
            return None
        out[serial] = int(value)
    return out


def h4_gates(rust_report: Mapping, rust_metrics: Mapping, rust_host: Mapping,
             python_metrics: Optional[Mapping] = None, python_report: Optional[Mapping] = None,
             python_host: Optional[Mapping] = None, video_ok: Optional[bool] = None,
             live: Optional[Mapping] = None) -> list:
    """The gates of one H4 step.  ``*_host`` are :meth:`HostCounters.delta` results around each run.
    ``live`` is the result of the E2 live rule table on the pair (``{"ok", "failed_rules"}``); when
    given it is a gate, so a sidecar that lacks a key fails the step."""
    gates = []
    for node in TL_ZERO:
        delta = tl_delta(rust_report, rust_metrics, node)
        gates.append(_gate(f"{node}_delta_zero", "absolute", delta, 0,
                           None if delta is None else all(v == 0 for v in delta.values()),
                           "" if delta is not None else "not reported by the Rust engine for every camera"))
    absent = missing_evidence([rust_metrics], "frame_id_gaps")
    gates.append(_gate("frame_id_gaps_zero", "absolute", None if absent else rust_metrics["frame_id_gaps"], 0,
                       None if absent else rust_metrics["frame_id_gaps"] == 0 and rust_metrics["placeholders"] == 0,
                       ("the Rust sidecar does not report " + ", ".join(absent[:4])) if absent
                       else f"placeholders {rust_metrics['placeholders']}"))
    for key, name in (("discovery_calls_during_recording", "discovery_calls_zero"),
                      ("recorder_overflow_drops", "recorder_overflow_drops_zero")):
        value = rust_report.get(key)
        gates.append(_gate(name, "absolute", value, 0, None if value is None else value == 0,
                           "" if value is not None else f"REPORT.json has no {key}"))
    for key in ("udp_rcvbuf_errors", "udp_in_errors"):
        value = rust_host.get(key)
        gates.append(_gate(f"{key}_delta_zero", "absolute", value, 0, None if value is None else value == 0,
                           "host-wide counter; a non-zero delta needs attribution before it is blamed on Rust"))
    sessions = rust_report.get("nvenc_sessions")
    counts = [sessions.get(k) for k in ("opened", "closed")] if isinstance(sessions, Mapping) else [None, None]
    if all(isinstance(c, int) and not isinstance(c, bool) for c in counts):
        gates.append(_gate("nvenc_sessions_balanced", "absolute", dict(sessions), "opened == closed",
                           counts[0] == counts[1]))
    else:
        # H4 runs with the production encoder topology and the plan gates on balanced NVENC sessions.
        # An engine that opened none (a CPU-only topology) reports {"opened": 0, "closed": 0}.
        gates.append(_gate("nvenc_sessions_balanced", "absolute", sessions, "opened == closed", None,
                           "REPORT.json has no nvenc_sessions {opened, closed} (report 0/0 if none was opened)"))
    gates.append(_gate("mkv_frame_count_model", "absolute", video_ok, True, video_ok,
                       "tools/equiv video check (§6.5 frame-count model)"))

    python_rx = (python_host or {}).get("rx_dropped")
    rust_rx = rust_host.get("rx_dropped")
    comparable = python_rx is not None and rust_rx is not None
    gates.append(_gate("rx_dropped_delta_le_python", "relative", rust_rx, python_rx,
                       (rust_rx <= python_rx) if comparable else None,
                       "relative to Python until attributed per queue (D23)"))
    rust_dropped = tl_delta(rust_report, rust_metrics, TL_RELATIVE)
    python_dropped = (tl_delta(python_report or {}, python_metrics, TL_RELATIVE)
                      if python_metrics is not None else None)
    if rust_dropped is None:
        gates.append(_gate("StreamDroppedFrameCount_le_python", "relative", None, python_dropped, None,
                           "not reported by the Rust engine"))
    elif python_dropped is None:
        gates.append(_gate("StreamDroppedFrameCount_le_python", "relative", rust_dropped, None,
                           sum(rust_dropped.values()) == 0,
                           "Python did not report it (K14); judged against zero instead"))
    else:
        gates.append(_gate("StreamDroppedFrameCount_le_python", "relative", rust_dropped, python_dropped,
                           sum(rust_dropped.values()) <= sum(python_dropped.values())))
    recorded = {"time_squeeze_delta": rust_host.get("time_squeeze"),
                "packet_resend_delta": rust_report.get("packet_resend_delta"),
                "stream_buffer": rust_report.get("stream_buffer"),
                "lanes": rust_report.get("lanes"), "task_affinity": rust_report.get("task_affinity"),
                "net_rx_share": rust_report.get("net_rx_share")}
    gates.append({"id": "recorded", "kind": "info", "status": "pass", "pass": True, "value": recorded,
                  "limit": None, "note": "recorded, not gated (QA §6.4); None = not reported"})
    if live is not None:
        gates.append(_gate("live_rules", "relative", live.get("failed_rules"), "no failed rule",
                           bool(live.get("ok")), "tools/equiv live (E2 rule table) on the Python/Rust pair"))
    return gates


def _dig(mapping: Any, path: Sequence[str]) -> Any:
    for key in path:
        if not isinstance(mapping, Mapping) or key not in mapping:
            return None
        mapping = mapping[key]
    return mapping


def h4m_gates(rust_report: Mapping, rust_metrics: Mapping, real_serials: Sequence[str],
              expected_lanes: Optional[int] = None) -> list:
    """H4m: the real cameras show 0 gaps and 0 TL drops; the S12 thresholds hold for the whole rig.

    ``expected_lanes`` is the lane count the step asked for (real + SynthSpin); without it the engine's
    ``lane_count`` is compared with the number of serials in the sidecar."""
    gaps = {s: rust_metrics["frame_id_gaps_by_camera"].get(s) for s in real_serials}
    gates = [_gate("real_camera_gaps_zero", "absolute", gaps, 0,
                   None if any(v is None for v in gaps.values()) else all(v == 0 for v in gaps.values()),
                   "" if all(v is not None for v in gaps.values())
                   else "the sidecar's camera_error_summary does not report frame_id_gaps for every real camera")]
    reported = rust_report.get("tl_stream_delta") or {}
    for node in TL_ZERO + (TL_RELATIVE,):
        values = {s: (reported.get(s) or {}).get(node, (rust_metrics["camera_stream_stats"].get(s) or {}).get(node))
                  for s in real_serials}
        gates.append(_gate(f"real_{node}_delta_zero", "absolute", values, 0,
                           None if any(v is None for v in values.values()) else all(v == 0 for v in values.values())))
    lanes = rust_report.get("lane_count")
    want_lanes = len(rust_metrics["serials"]) if expected_lanes is None else expected_lanes
    gates.append(_gate("lane_count", "absolute", lanes, want_lanes, None if lanes is None else lanes == want_lanes))
    metrics = rust_report.get("metrics") or {}
    for path, limit, unit in S12:
        value, note = _dig(metrics, path), unit
        fallback = S12_FALLBACK.get(path)
        if value is None and fallback is not None:
            value = _dig(metrics, fallback)
            if value is not None:
                note = f"{unit}; {path[-1]} not recorded, judged on {fallback[-1]}"
        if path[0] == "grab_service_ms":
            note += f"; hard limit, {D_NEW_NOTE}"
        gates.append(_gate("s12_" + "_".join(path), "absolute", value, limit,
                           None if value is None else value <= limit, note))
    for path, limit, unit in S12_WARN:
        gates.append(warning("s12_" + "_".join(path), _dig(metrics, path), limit,
                             f"{unit}; warning only, does not fail the step ({D_NEW_NOTE})"))
    return gates


def warning(name: str, value: Any, limit: Any, note: str = "") -> dict:
    """A gate row that only warns: ``status`` is ``"warn"`` when ``value`` exceeds ``limit`` or is not
    reported, ``"pass"`` otherwise; ``pass`` is always True, so :func:`gates_pass` ignores it."""
    exceeded = value is None or value > limit
    if value is None:
        note = f"not reported; {note}" if note else "not reported"
    return {"id": name, "kind": "warning", "value": value, "limit": limit,
            "status": "warn" if exceeded else "pass", "pass": True, "note": note}


def gate_warnings(gates: Sequence[Mapping]) -> list:
    """One line per gate row whose status is ``"warn"`` (for the report's warning list)."""
    return [f"warn {g['id']}: {g['value']} > {g['limit']} ({g.get('note', '')})" if g["value"] is not None
            else f"warn {g['id']}: {g.get('note', '')}" for g in gates if g.get("status") == "warn"]


def gates_pass(gates: Sequence[Mapping]) -> bool:
    return all(g["pass"] for g in gates)
