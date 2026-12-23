"""E2 live rules: schema plus invariants for sidecars from live runs (plan §2, §8 L-D).

In a live A/B run (Python engine vs Rust engine on the same cameras and YAML) the
interleaving-dependent values differ legitimately, so the files are compared by
rules, not bytes. A *trial* is the ordered list of sidecars it wrote (rollover
files, then the final file); pass a single file or a directory holding one
trial's ``*.json``.

Rule table. "single" rules run on each trial on its own; "pair" rules compare
A (reference) with B (candidate).

====================== ====== ==================================================
rule                   kind   meaning
====================== ====== ==================================================
key_order              single keys are a subsequence of Appendix A.1's order; no
                              unknown key; ``first_bad_frame`` never appears
required_keys          single the always-present keys are present
compaction             single a compactable key that is present is not compactable
                              (Appendix A.3), so presence follows the rule
types_shapes           single per-key types and shapes (rows × cameras)
config_constants       single ``diagnostics_version == 2``, K2 constants
real_times_format      single regex, non-decreasing
real_times_filename    single first row within ±3 s of the filename time
timestamps_increasing  single strictly increasing per camera, zeros excepted
zeros_at_skips         single zero timestamps only at recorded, recovered skips
frame_id_step          single +1 per row per camera except at recorded skips
total_acquired_rows    single ``total_acquired == rows`` (max-frames, no skips)
queue_depths_keys      single every row's keys equal ``serials``
ptp_offset_bound       single \|PTP offset\| < 1e5 ns
snapshot_count         single count ∈ {⌊T/10⌋−1, ⌊T/10⌋, ⌊T/10⌋+1}, T = span + 1 s
spread_recomputed      single record ``timestamp_spread`` == Python's recomputation
queue_depths_max       single healthy runs: max depth ≤ 10 (queue pass)
wait_row_fraction      single healthy runs at 29.08 fps: share of rows with
                              ``sync_wait_cycles > 0`` ∈ [0.28, 0.40] (queue pass)
cross_delta_zero       single ``frame_id_cross_delta`` all zero when there are no
                              gaps (queue pass)
file_count             pair   same number of files in the trial
key_set                pair   same keys, data-dependent keys excepted
exact_config           pair   serials, hash, camera_info, meta_info, system_info
                              and the K2 constants are identical
shapes                 pair   same type/shape signature per key
temperature            pair   start/end temperatures within ±3 °C per camera
====================== ====== ==================================================

The snapshot rule is ±1 on purpose: the monitor starts before the first row and
stops after the teardown reads, so exact equality is not expected (plan §8).
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

if __package__ in (None, ""):  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import equiv  # noqa: F401

    __package__ = "equiv"

from .common import (EquivError, Report, is_int, is_number, json_path, load_json, tree_diff,
                     type_name)

#: Appendix A.1, in emission order.
KEY_ORDER = (
    "real_times", "timestamps", "frame_id", "sync_wait_cycles", "queue_depths", "frame_id_cross_delta",
    "sync_bottleneck_cameras", "frame_id_abs", "chunk_serial_data", "serial_msg", "serials",
    "camera_config_hash", "camera_info", "meta_info", "system_info", "exposure_times",
    "frame_rates_requested", "frame_rates_binning", "diagnostics_version", "camera_error_summary",
    "camera_stream_stats", "system_snapshots", "ptp_offset_start", "ptp_offset_end",
    "camera_temperature_start", "camera_temperature_end", "timespread_alerts", "sync_timeout_events",
    "frame_skip_events", "ptp_jump_events",
)
REQUIRED_KEYS = (
    "real_times", "timestamps", "frame_id", "queue_depths", "serials", "camera_config_hash",
    "camera_info", "meta_info", "system_info", "exposure_times", "frame_rates_requested",
    "frame_rates_binning", "diagnostics_version", "camera_error_summary", "frame_skip_events",
    "ptp_jump_events",
)
COMPACTABLE = ("frame_id_cross_delta", "sync_bottleneck_cameras", "sync_wait_cycles")
#: Keys whose presence depends on run-time data, so A and B may differ in them.
DATA_DEPENDENT = COMPACTABLE + ("timespread_alerts", "sync_timeout_events")
EXACT_KEYS = ("serials", "camera_config_hash", "camera_info", "meta_info", "system_info",
              "exposure_times", "frame_rates_requested", "frame_rates_binning", "diagnostics_version")
ERROR_COUNTERS = ("incomplete_frames", "exceptions", "image_none", "bad_frames", "total_acquired",
                  "frame_id_gaps")
SKIP_EVENT_KEYS = ("frame_idx", "camera_serial", "expected_frame_id", "actual_frame_id", "gap_size",
                   "recovered")
PTP_JUMP_KEYS = ("camera_serial", "frame_idx", "jump_ms", "direction")
ALERT_KEYS = ("count", "first_frame", "last_frame", "max_spread_ms")
SYSTEM_INFO_KEYS = ("system", "hostname", "release", "version", "architecture", "processor")

REAL_TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3}$")
FILENAME_TIME_RE = re.compile(r"_(\d{8}_\d{6})$")
FRAME_ID_WRAP = 0xFFFF


@dataclass
class LiveOptions:
    """Knobs of the rule table."""

    mode: str = "max-frames"            #: ``max-frames`` or ``continuous``
    healthy: bool = False               #: apply the queue-pass rules for healthy runs
    fps: float = 29.08
    wait_fraction: Tuple[float, float] = (0.28, 0.40)
    queue_depth_max: int = 10
    ptp_offset_max_ns: float = 1e5
    temperature_tol_c: float = 3.0
    filename_tol_s: float = 3.0
    #: Hours to add to the (local, naive) filename time to get UTC. ``None`` = use
    #: this host's time zone for that instant.
    utc_offset_hours: Optional[float] = None
    #: Records per trial side, for the spread rule: list of record dicts.
    records: Optional[List[dict]] = None
    #: ``calculate_timespread_drift`` from the oracle; loaded lazily when records are given.
    spread_fn: Optional[Callable[..., Any]] = None
    skip_rules: Set[str] = field(default_factory=set)


@dataclass
class Trial:
    """One trial's sidecars in file order."""

    names: List[str]
    docs: List[dict]

    @property
    def final(self) -> dict:
        return self.docs[-1]


def load_trial(path: Path) -> Trial:
    """Load a trial from one sidecar or from a directory of ``*.json`` (name order,
    which is time order because of the ``_YYYYMMDD_HHMMSS`` suffix)."""
    p = Path(path)
    files = sorted(p.glob("*.json")) if p.is_dir() else [p]
    if not files:
        raise EquivError(f"no sidecar found in {p}")
    docs = []
    for f in files:
        doc = load_json(f)
        if not isinstance(doc, dict):
            raise EquivError(f"{f}: a sidecar must be a JSON object")
        docs.append(doc)
    return Trial([f.stem for f in files], docs)


# ---------------------------------------------------------------------------
# Shape helpers
# ---------------------------------------------------------------------------


def _is_list_of(v: Any, pred: Callable[[Any], bool], n: Optional[int] = None) -> bool:
    return isinstance(v, list) and (n is None or len(v) == n) and all(pred(x) for x in v)


def _is_str(v: Any) -> bool:
    return isinstance(v, str)


def _is_dict_of(v: Any, pred: Callable[[Any], bool], keys: Optional[Sequence[str]] = None) -> bool:
    if not isinstance(v, dict) or not all(pred(x) for x in v.values()):
        return False
    return keys is None or list(v) == list(keys)


def _matrix(pred: Callable[[Any], bool]) -> Callable[[Any, int, int, List[str]], Optional[str]]:
    def check(v: Any, rows: int, n: int, serials: List[str]) -> Optional[str]:
        if not isinstance(v, list) or len(v) != rows:
            return f"expected a list of {rows} rows, got {type_name(v)} of length {len(v) if isinstance(v, list) else '-'}"
        for i, row in enumerate(v):
            if not _is_list_of(row, pred, n):
                return f"row {i} is not a list of {n} valid cells: {row!r}"
        return None
    return check


def _row_dicts(v: Any, rows: int, n: int, serials: List[str]) -> Optional[str]:
    if not isinstance(v, list) or len(v) != rows:
        return f"expected a list of {rows} rows"
    for i, row in enumerate(v):
        if not _is_dict_of(row, is_int, serials):
            return f"row {i} is not {{serial: int}} in serials order: {row!r}"
    return None


def _serial_msg_cell(v: Any) -> bool:
    return isinstance(v, str) or v == []


def _event_list(keys: Sequence[str], types: Dict[str, Callable[[Any], bool]]):
    def check(v: Any, rows: int, n: int, serials: List[str]) -> Optional[str]:
        if not isinstance(v, list):
            return "expected a list"
        for i, ev in enumerate(v):
            if not isinstance(ev, dict) or list(ev) != list(keys):
                return f"event {i} keys {list(ev) if isinstance(ev, dict) else ev!r} != {list(keys)}"
            for k, pred in types.items():
                if not pred(ev[k]):
                    return f"event {i} field {k!r} has type {type_name(ev[k])}"
        return None
    return check


def _per_serial(pred: Callable[[Any], bool], all_serials: bool):
    def check(v: Any, rows: int, n: int, serials: List[str]) -> Optional[str]:
        if not isinstance(v, dict):
            return "expected a dict keyed by serial"
        unknown = [k for k in v if k not in serials]
        if unknown:
            return f"unknown serial key(s) {unknown}"
        if [s for s in serials if s in v] != list(v):
            return "keys are not in serials order"
        if all_serials and list(v) != serials:
            return f"keys {list(v)} != serials {serials}"
        bad = [k for k, x in v.items() if not pred(x)]
        return f"bad value type for {bad}" if bad else None
    return check


def _counters(v: Any) -> bool:
    return isinstance(v, dict) and list(v) == list(ERROR_COUNTERS) and all(is_int(x) for x in v.values())


def _is_float(v: Any) -> bool:
    return isinstance(v, float)


def _const_list(_value: int):
    def check(v: Any, rows: int, n: int, serials: List[str]) -> Optional[str]:
        return None if _is_list_of(v, is_int, n) else f"expected a list of {n} ints"
    return check


def _alerts(v: Any, rows: int, n: int, serials: List[str]) -> Optional[str]:
    if not isinstance(v, dict) or list(v) != list(ALERT_KEYS):
        return f"keys != {list(ALERT_KEYS)}"
    if not all(is_int(v[k]) for k in ALERT_KEYS[:3]) or not is_number(v["max_spread_ms"]):
        return "count/first_frame/last_frame must be int and max_spread_ms a number"
    return None


def _timeouts(v: Any, rows: int, n: int, serials: List[str]) -> Optional[str]:
    if not isinstance(v, list):
        return "expected a list"
    base = ["frame_idx", "elapsed_s", "empty_cameras", "queue_depths"]
    for i, ev in enumerate(v):
        if not isinstance(ev, dict) or list(ev) not in (base, base + ["system_snapshot"]):
            return f"event {i} has keys {list(ev) if isinstance(ev, dict) else ev!r}"
        if not (is_int(ev["frame_idx"]) and is_number(ev["elapsed_s"])
                and _is_list_of(ev["empty_cameras"], _is_str) and _is_dict_of(ev["queue_depths"], is_int)):
            return f"event {i} has a field of the wrong type"
    return None


def _camera_info(v: Any, rows: int, n: int, serials: List[str]) -> Optional[str]:
    if isinstance(v, dict) or _is_list_of(v, _is_str):
        return None
    return "expected a dict (config) or a list of serials (no config)"


def _system_info(v: Any, rows: int, n: int, serials: List[str]) -> Optional[str]:
    return None if isinstance(v, dict) and list(v) == list(SYSTEM_INFO_KEYS) else f"keys != {list(SYSTEM_INFO_KEYS)}"


def _simple(pred: Callable[[Any], bool], what: str):
    def check(v: Any, rows: int, n: int, serials: List[str]) -> Optional[str]:
        return None if pred(v) else f"expected {what}, got {type_name(v)}"
    return check


def _rows_list(pred: Callable[[Any], bool], what: str):
    def check(v: Any, rows: int, n: int, serials: List[str]) -> Optional[str]:
        return None if _is_list_of(v, pred, rows) else f"expected {rows} rows of {what}"
    return check


SHAPE_RULES: Dict[str, Callable[[Any, int, int, List[str]], Optional[str]]] = {
    "real_times": _rows_list(_is_str, "str"),
    "timestamps": _matrix(is_int),
    "frame_id": _matrix(is_int),
    "sync_wait_cycles": _rows_list(is_int, "int"),
    "queue_depths": _rows_list(lambda r: _is_dict_of(r, is_int), "{serial: int}"),
    "frame_id_cross_delta": _row_dicts,
    "sync_bottleneck_cameras": _rows_list(lambda r: _is_list_of(r, _is_str), "list[str]"),
    "frame_id_abs": _matrix(is_int),
    "chunk_serial_data": _matrix(is_int),
    "serial_msg": _matrix(_serial_msg_cell),
    "serials": _simple(lambda v: _is_list_of(v, _is_str), "list[str]"),
    "camera_config_hash": _simple(lambda v: v is None or (isinstance(v, str) and len(v) == 10), "str(10) or null"),
    "camera_info": _camera_info,
    "meta_info": lambda v, rows, n, serials: None,
    "system_info": _system_info,
    "exposure_times": _const_list(15000),
    "frame_rates_requested": _const_list(30),
    "frame_rates_binning": _const_list(30),
    "diagnostics_version": _simple(is_int, "int"),
    "camera_error_summary": _per_serial(_counters, all_serials=True),
    "camera_stream_stats": _per_serial(lambda v: _is_dict_of(v, is_int), all_serials=True),
    "system_snapshots": _simple(lambda v: _is_list_of(v, lambda s: isinstance(s, dict)), "list[dict]"),
    "ptp_offset_start": _per_serial(is_int, all_serials=False),
    "ptp_offset_end": _per_serial(is_int, all_serials=False),
    "camera_temperature_start": _per_serial(_is_float, all_serials=False),
    "camera_temperature_end": _per_serial(_is_float, all_serials=False),
    "timespread_alerts": _alerts,
    "sync_timeout_events": _timeouts,
    "frame_skip_events": _event_list(SKIP_EVENT_KEYS, {
        "frame_idx": is_int, "camera_serial": _is_str, "expected_frame_id": is_int,
        "actual_frame_id": is_int, "gap_size": is_int, "recovered": lambda v: isinstance(v, bool)}),
    "ptp_jump_events": _event_list(PTP_JUMP_KEYS, {
        "camera_serial": _is_str, "frame_idx": is_int, "jump_ms": is_number, "direction": _is_str}),
}


def signature(v: Any, depth: int = 0) -> Any:
    """A type/shape signature that ignores values and the length of long lists."""
    if isinstance(v, dict):
        return {k: signature(x, depth + 1) for k, x in v.items()}
    if isinstance(v, list):
        sigs = []
        for x in v:
            s = signature(x, depth + 1)
            if s not in sigs:
                sigs.append(s)
        return ["list", sorted(sigs, key=repr)]
    return type_name(v)


# ---------------------------------------------------------------------------
# Single-trial rules
# ---------------------------------------------------------------------------


def _parse_real_time(s: str) -> Optional[dt.datetime]:
    try:
        return dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S.%f")
    except (ValueError, TypeError):
        return None


def _filename_time_utc(name: str, opts: LiveOptions) -> Optional[dt.datetime]:
    m = FILENAME_TIME_RE.search(name)
    if not m:
        return None
    local = dt.datetime.strptime(m.group(1), "%Y%m%d_%H%M%S")
    if opts.utc_offset_hours is not None:
        return local + dt.timedelta(hours=opts.utc_offset_hours)
    return dt.datetime.utcfromtimestamp(time.mktime(local.timetuple()))


def _skip_index(events: Any) -> Tuple[Dict[str, Set[int]], Dict[str, Set[int]]]:
    """Per serial: the placeholder frame ids of recovered skips, and the frame ids
    at which a jump is recorded (``actual_frame_id`` of any skip event)."""
    placeholders: Dict[str, Set[int]] = {}
    jumps: Dict[str, Set[int]] = {}
    for ev in events if isinstance(events, list) else []:
        if not isinstance(ev, dict):
            continue
        s = str(ev.get("camera_serial"))
        exp, act = ev.get("expected_frame_id"), ev.get("actual_frame_id")
        if is_int(act):
            jumps.setdefault(s, set()).add(act)
        if ev.get("recovered") and is_int(exp) and is_int(act) and act > exp:
            placeholders.setdefault(s, set()).update(range(exp, act))
    return placeholders, jumps


def check_file(doc: dict, name: str, index: int, n_files: int, opts: LiveOptions, report: Report,
               label: str) -> None:
    """Run the per-file rules on one sidecar."""

    def fail(rule: str, msg: str, parts: Sequence[Any] = ()) -> None:
        report.fail(rule, msg, f"{label}{name}:{json_path(parts)}")

    def want(rule: str) -> bool:
        if rule in opts.skip_rules:
            return False
        report.ran(rule)
        return True

    keys = list(doc)
    if want("key_order"):
        unknown = [k for k in keys if k not in KEY_ORDER]
        if unknown:
            fail("key_order", f"key(s) not in Appendix A.1: {unknown}")
        known = [k for k in keys if k in KEY_ORDER]
        if known != [k for k in KEY_ORDER if k in doc]:
            pos = next(i for i, (x, y) in enumerate(zip(known, [k for k in KEY_ORDER if k in doc])) if x != y)
            fail("key_order", f"keys are not in Appendix A.1 order from position {pos} ({known[pos]!r})")
    if want("required_keys"):
        missing = [k for k in REQUIRED_KEYS if k not in doc]
        if missing:
            fail("required_keys", f"missing {missing}")

    if want("compaction"):
        cd = doc.get("frame_id_cross_delta")
        if isinstance(cd, list) and cd and all(
                isinstance(r, dict) and all(v == 0 for v in r.values()) for r in cd):
            fail("compaction", "all-zero frame_id_cross_delta must be deleted", ["frame_id_cross_delta"])
        sb = doc.get("sync_bottleneck_cameras")
        if isinstance(sb, list) and all(not r for r in sb):
            fail("compaction", "all-empty sync_bottleneck_cameras must be deleted", ["sync_bottleneck_cameras"])
        sw = doc.get("sync_wait_cycles")
        if isinstance(sw, list) and all(w == 0 for w in sw):
            fail("compaction", "all-zero sync_wait_cycles must be deleted", ["sync_wait_cycles"])

    serials = doc.get("serials") if _is_list_of(doc.get("serials"), _is_str) else []
    n = len(serials)
    rows = len(doc["real_times"]) if isinstance(doc.get("real_times"), list) else 0
    shapes_ok = True
    if want("types_shapes"):
        for k in keys:
            rule = SHAPE_RULES.get(k)
            if rule is None:
                continue
            err = rule(doc[k], rows, n, serials)
            if err:
                shapes_ok = False
                fail("types_shapes", err, [k])
    if not shapes_ok:
        return  # value rules below assume well-formed arrays

    if want("config_constants"):
        if doc.get("diagnostics_version") != 2:
            fail("config_constants", f"diagnostics_version is {doc.get('diagnostics_version')!r}, expected 2")
        for k, v in (("exposure_times", 15000), ("frame_rates_requested", 30), ("frame_rates_binning", 30)):
            if k in doc and doc[k] != [v] * n:
                fail("config_constants", f"{k} must be [{v}] * {n} (K2)", [k])

    times = doc.get("real_times", [])
    if want("real_times_format"):
        prev = None
        for i, s in enumerate(times):
            if not REAL_TIME_RE.match(s) or _parse_real_time(s) is None:
                fail("real_times_format", f"{s!r} does not match YYYY-MM-DD HH:MM:SS.mmm", ["real_times", i])
                break
            if prev is not None and s < prev:
                fail("real_times_format", f"decreases: {prev!r} then {s!r}", ["real_times", i])
                break
            prev = s
    # Rollover names are computed from the first name (K9/K10), not read from the
    # clock, so the rule applies to the trial's first file only.
    if index == 0 and want("real_times_filename") and times:
        ft = _filename_time_utc(name, opts)
        first = _parse_real_time(times[0])
        if ft is None:
            report.note("real_times_filename", "file name has no _YYYYMMDD_HHMMSS suffix; rule not applied",
                        f"{label}{name}")
        elif first is not None:
            delta = (first - ft).total_seconds()
            if abs(delta) > opts.filename_tol_s:
                fail("real_times_filename", f"first row is {delta:+.3f} s from the filename time "
                     f"(limit ±{opts.filename_tol_s} s)", ["real_times", 0])

    ts, fid = doc.get("timestamps", []), doc.get("frame_id", [])
    placeholders, jumps = _skip_index(doc.get("frame_skip_events"))
    if want("timestamps_increasing"):
        for c in range(n):
            prev = 0
            for r in range(len(ts)):
                v = ts[r][c]
                if v == 0:
                    continue
                if prev and v <= prev:
                    fail("timestamps_increasing", f"{v} after {prev} (camera {serials[c]})", ["timestamps", r, c])
                    break
                prev = v
    if want("zeros_at_skips"):
        for c in range(n):
            allowed = placeholders.get(serials[c], set())
            for r in range(min(len(ts), len(fid))):
                if ts[r][c] == 0 and fid[r][c] not in allowed:
                    fail("zeros_at_skips", f"zero timestamp for frame id {fid[r][c]} of camera {serials[c]} "
                         "is not covered by a recovered frame_skip_event", ["timestamps", r, c])
                    break
    if want("frame_id_step"):
        for c in range(n):
            allowed = jumps.get(serials[c], set())
            for r in range(1, len(fid)):
                prev, cur = fid[r - 1][c], fid[r][c]
                if cur == prev + 1 or (prev & FRAME_ID_WRAP) == FRAME_ID_WRAP and cur in (0, prev + 1 - 0x10000):
                    continue
                if cur in allowed:
                    continue
                fail("frame_id_step", f"{prev} -> {cur} (camera {serials[c]}) with no frame_skip_event "
                     f"for frame id {cur}", ["frame_id", r, c])
                break

    if want("queue_depths_keys"):
        for r, row in enumerate(doc.get("queue_depths", [])):
            if list(row) != serials:
                fail("queue_depths_keys", f"keys {list(row)} != serials {serials}", ["queue_depths", r])
                break

    if want("total_acquired_rows") and opts.mode == "max-frames" and n_files == 1 \
            and not doc.get("frame_skip_events") and "camera_error_summary" in doc:
        for s in serials:
            got = doc["camera_error_summary"].get(s, {}).get("total_acquired")
            if got != rows:
                fail("total_acquired_rows", f"total_acquired {got} != rows {rows}",
                     ["camera_error_summary", s, "total_acquired"])

    if want("ptp_offset_bound"):
        for k in ("ptp_offset_start", "ptp_offset_end"):
            for s, v in doc.get(k, {}).items():
                if abs(v) >= opts.ptp_offset_max_ns:
                    fail("ptp_offset_bound", f"|{v}| ns >= {opts.ptp_offset_max_ns:g}", [k, s])

    if opts.healthy:
        if want("queue_depths_max"):
            for r, row in enumerate(doc.get("queue_depths", [])):
                worst = max(row.values(), default=0)
                if worst > opts.queue_depth_max:
                    fail("queue_depths_max", f"depth {worst} > {opts.queue_depth_max} in a healthy run",
                         ["queue_depths", r])
                    break
        if want("wait_row_fraction") and rows:
            if abs(opts.fps - 29.08) > 0.5:
                report.note("wait_row_fraction", f"rule is defined at 29.08 fps; not applied at {opts.fps}",
                            f"{label}{name}")
            else:
                waits = doc.get("sync_wait_cycles", [])
                share = sum(1 for w in waits if w > 0) / rows
                lo, hi = opts.wait_fraction
                if not lo <= share <= hi:
                    fail("wait_row_fraction", f"{share:.3f} of rows waited; expected [{lo}, {hi}]",
                         ["sync_wait_cycles"])
        if want("cross_delta_zero"):
            if doc.get("frame_skip_events"):
                report.note("cross_delta_zero", "gaps recorded; rule not applied", f"{label}{name}")
            else:
                for r, row in enumerate(doc.get("frame_id_cross_delta", [])):
                    if any(v != 0 for v in row.values()):
                        fail("cross_delta_zero", f"non-zero delta {row} with no gaps recorded",
                             ["frame_id_cross_delta", r])
                        break


def snapshot_count_window(span_s: float) -> Tuple[int, int, int]:
    """Allowed ``system_snapshots`` counts for a trial whose rows span ``span_s``
    seconds: ⌊T/10⌋ − 1, ⌊T/10⌋, ⌊T/10⌋ + 1 with T = span + 1 s (plan §8)."""
    base = math.floor((span_s + 1.0) / 10)
    return base - 1, base, base + 1


def check_snapshot_count(trial: Trial, report: Report, label: str = "") -> None:
    """The ±1 snapshot rule, over the whole trial (first file's first row to the
    final file's last row; the snapshots are in the final file)."""
    snaps = trial.final.get("system_snapshots")
    if not isinstance(snaps, list):
        return
    report.ran("snapshot_count")
    first = _parse_real_time((trial.docs[0].get("real_times") or [None])[0])
    last = _parse_real_time((trial.final.get("real_times") or [None])[-1])
    if first is None or last is None:
        return
    span = (last - first).total_seconds()
    allowed = snapshot_count_window(span)
    if len(snaps) not in allowed:
        report.fail("snapshot_count", f"{len(snaps)} snapshots for T = {span + 1.0:.3f} s; expected "
                    f"{allowed[0]}, {allowed[1]} or {allowed[2]}", f"{label}{trial.names[-1]}:$.system_snapshots")


def check_trial(trial: Trial, opts: LiveOptions, report: Report, label: str = "") -> None:
    """Run the single-trial rules on every file and the trial-level rules."""
    for i, (name, doc) in enumerate(zip(trial.names, trial.docs)):
        check_file(doc, name, i, len(trial.docs), opts, report, label)

    if "snapshot_count" not in opts.skip_rules:
        check_snapshot_count(trial, report, label)

    if opts.records is not None and "spread_recomputed" not in opts.skip_rules:
        report.ran("spread_recomputed")
        if opts.spread_fn is None:
            raise EquivError("records given but no spread function loaded")
        by_name = {Path(str(r.get("filename"))).name: r for r in opts.records}
        for name, doc in zip(trial.names, trial.docs):
            rec = by_name.get(name)
            if rec is None:
                report.fail("spread_recomputed", "no record for this sidecar", f"{label}{name}")
                continue
            want_v = _quiet(opts.spread_fn, doc["timestamps"])
            got = rec.get("timestamp_spread")
            if not is_number(got) or not _same_float(float(want_v), float(got)):
                report.fail("spread_recomputed", f"record has {got!r}, Python recomputes {float(want_v)!r}",
                            f"{label}{name}:$.timestamp_spread")


def _quiet(fn: Callable[..., Any], *args: Any) -> Any:
    """Call the oracle function with its console prints discarded."""
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


def _same_float(a: float, b: float) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return a == b


# ---------------------------------------------------------------------------
# Pair rules
# ---------------------------------------------------------------------------


def check_pair(a: Trial, b: Trial, opts: LiveOptions, report: Report) -> None:
    def want(rule: str) -> bool:
        if rule in opts.skip_rules:
            return False
        report.ran(rule)
        return True

    if want("file_count") and len(a.docs) != len(b.docs):
        report.fail("file_count", f"A wrote {len(a.docs)} sidecar(s), B wrote {len(b.docs)}")
    for i, (da, db) in enumerate(zip(a.docs, b.docs)):
        where = f"file {i} ({a.names[i]} vs {b.names[i]})"
        if want("key_set"):
            ka = [k for k in da if k not in DATA_DEPENDENT]
            kb = [k for k in db if k not in DATA_DEPENDENT]
            if ka != kb:
                report.fail("key_set", f"keys differ: only in A {[k for k in ka if k not in kb]}, "
                            f"only in B {[k for k in kb if k not in ka]}"
                            + ("" if set(ka) != set(kb) else " (same set, different order)"), where)
            for k in DATA_DEPENDENT:
                if (k in da) != (k in db):
                    report.note("key_set", f"data-dependent key {k!r} present in only one file", where)
        if want("exact_config"):
            for k in EXACT_KEYS:
                if k in da and k in db:
                    for path, desc in tree_diff(da[k], db[k], (k,), limit=5):
                        report.fail("exact_config", desc, f"{where}:{path}")
        if want("shapes"):
            for k in da:
                if k in db and k not in ("meta_info", "camera_info", "system_snapshots", "sync_timeout_events"):
                    sa, sb = signature(da[k]), signature(db[k])
                    if sa != sb and not _empty_vs_filled(da[k], db[k]):
                        report.fail("shapes", f"type/shape signatures differ: A {sa!r} vs B {sb!r}",
                                    f"{where}:$.{k}")
        if want("temperature"):
            for k in ("camera_temperature_start", "camera_temperature_end"):
                ta, tb = da.get(k, {}), db.get(k, {})
                if set(ta) != set(tb):
                    report.fail("temperature", f"camera sets differ: {sorted(ta)} vs {sorted(tb)}", f"{where}:$.{k}")
                for s in ta:
                    if s in tb and abs(ta[s] - tb[s]) > opts.temperature_tol_c:
                        report.fail("temperature", f"{ta[s]} vs {tb[s]} °C differ by more than "
                                    f"{opts.temperature_tol_c}", f"{where}:$.{k}.{s}")


def _empty_vs_filled(x: Any, y: Any) -> bool:
    """An empty list has no element signature; it is shape-compatible with any list."""
    return isinstance(x, list) and isinstance(y, list) and (not x or not y)


def run_live(a: Path, b: Optional[Path], opts: LiveOptions, records_a: Optional[Path] = None,
             records_b: Optional[Path] = None) -> Report:
    """Check trial ``a`` (and ``b``, and the pair) against the rule table."""
    report = Report(f"live {a}" + (f" vs {b}" if b else ""))
    sides = [("A:", a, records_a)] + ([("B:", b, records_b)] if b else [])
    trials = []
    for label, path, rec in sides:
        trial = load_trial(path)
        side_opts = opts
        if rec is not None:
            records = load_json(rec)
            if not isinstance(records, list):
                raise EquivError(f"{rec} must be a list of records")
            side_opts = LiveOptions(**{**vars(opts), "records": records})
            if side_opts.spread_fn is None:
                from . import oracle_src
                from .common import load_guards

                load_guards()
                side_opts.spread_fn = oracle_src.load_fra_functions(["calculate_timespread_drift"])[
                    "calculate_timespread_drift"]
        check_trial(trial, side_opts, report, label)
        trials.append(trial)
    if len(trials) == 2:
        check_pair(trials[0], trials[1], opts, report)
    return report


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("a", type=Path, help="reference trial: a sidecar or a directory of one trial's sidecars")
    p.add_argument("b", type=Path, nargs="?", help="candidate trial (omit to check A's invariants only)")
    p.add_argument("--mode", choices=("max-frames", "continuous"), default="max-frames")
    p.add_argument("--healthy", action="store_true", help="apply the queue-pass rules for healthy runs")
    p.add_argument("--fps", type=float, default=29.08)
    p.add_argument("--utc-offset-hours", type=float,
                   help="hours to add to the filename's local time to get UTC (default: this host's zone)")
    p.add_argument("--records-a", type=Path, help="records JSON of A (enables spread_recomputed)")
    p.add_argument("--records-b", type=Path, help="records JSON of B (enables spread_recomputed)")
    p.add_argument("--skip-rule", action="append", default=[], help="rule id to skip (repeatable; reported)")


def run(args: argparse.Namespace) -> Report:
    opts = LiveOptions(mode=args.mode, healthy=args.healthy, fps=args.fps,
                       utc_offset_hours=args.utc_offset_hours, skip_rules=set(args.skip_rule))
    report = run_live(args.a, args.b, opts, args.records_a, args.records_b)
    for rule in sorted(opts.skip_rules):
        report.note(rule, "rule skipped on request (--skip-rule)")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="live", description="E2 live rule table for sidecars.")
    add_arguments(p)
    try:
        report = run(p.parse_args(argv))
    except EquivError as e:
        print(f"live: {e}", file=sys.stderr)
        return 2
    print(report.render())
    return report.exit_code()


if __name__ == "__main__":
    sys.exit(main())
