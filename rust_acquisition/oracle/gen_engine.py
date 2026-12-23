"""Engine scenario goldens (plan §8 L-B "B3") and their interleaving traces (WP05).

Every scenario of the §8 B3/L-C matrix is run on the Python oracle O (``4e91529`` plus the two
fixes, plan §2.1) with ``fake_pyspin``, the real ``simple_pyspin`` and O's unmodified
``FlirRecorder``, each in **its own subprocess** with a real-time deadline, and turned into a
fixture directory under ``fixtures/engine/<scenario>/``.

Commands::

    gen_engine.py list                         # the matrix: name, expected outcome, quirks
    gen_engine.py scenarios --write | --check  # fixtures/scenarios/*.yaml + INDEX.yaml from the
                                               # definitions in this file (or check they agree)
    gen_engine.py generate [--only S] [-j N]   # record the scenarios that have NO fixture yet
    gen_engine.py --rerecord NAME [...]        # the only way to replace a committed fixture
    gen_engine.py check [--only S] [-j N]      # rerun on O; E1-I projections must be reproduced
    gen_engine.py verify                       # static check of the committed fixtures (no runs)
    gen_engine.py transplant --drop-log F --out DIR   # Python half of `drop-log-transplant`

``--oracle DIR`` names a tree built by ``make_oracle_tree.sh``; without it one is built in a
temporary directory.  Nothing here touches hardware or DataJoint: the child loads the §9.0 guards
before anything else, and ``PySpin`` is the fake.

Determinism (plan §2, normative)
--------------------------------
The oracle is multithreaded and not byte-deterministic.  A fixture therefore has two parts:

* **E1-I** (``e1i.json.gz``): the interleaving-independent projection, computed by
  ``tools/equiv/project.py`` (WP07).  A rerun must reproduce it byte for byte; ``check`` proves it.
* **E1-R** (traces, sidecars, records, grab-loop node-op sub-logs, progress): recorded **once**
  together, from one run, and never regenerated except by ``--rerecord <scenario>``.
  ``generate`` refuses to touch an existing fixture directory.

Fixture layout (``fixtures/engine/<scenario>/``)
-------------------------------------------------
======================================  ========================================================
``MANIFEST.json``                       provenance: oracle base commit, both patch hashes, source,
                                        harness and fixture hashes, library versions, file hashes
``scenario.json``                       the scenario exactly as run (= ``fixtures/scenarios/``)
``outcome.json``                        ``{kind: return | raise | hang, ...}`` (plan §8)
``steps.json``                          what each step returned or raised
``status.json``                         ``[{kind: status | progress, status[, progress]}]``
``diagnostics.json``                    diagnostic envelopes in emission order
``nodeops/<serial>.cst.jsonl``          configure/start/teardown node-op sub-log (E1-I)
``nodeops/<serial>.grab.jsonl.gz``      grab-loop node-op sub-log (E1-R)
``nodeops/global.jsonl``                every non-grab entry of every scope (system, interface,
                                        cameras) in ``seq`` order, for the Appendix D.9 partial
                                        order; its cross-camera order is interleaving-dependent
``trials/<k>/trial.json``               the trial's step, counters and flags
``trials/<k>/records.json``             the records ``start_acquisition`` returned
``trials/<k>/sidecars/*.json``          the sidecars, byte for byte as O wrote them
``trials/<k>/trace.json.gz``            the interleaving trace (``fixtures/trace_schema.json``)
``trials/<k>/image_queue/<serial>.json``  image-queue put sequence: frame id, ``null`` = placeholder
``trials/<k>/video/<serial>.json``      per file: decoded frame count and frame-id sequence
``trials/<k>/preview.json``             preview-callback sequence (when the step asked for it)
``trials/<k>/frame_count_model.json``   the §6.5 frame-count model check
``e1i.json.gz``                         the E1-I projection (run level and per trial)
``summary.json``                        the facts the index's checks are evaluated on
``rust_expect.json``                    what the Rust engine must do instead (hang-class and
                                        other deviation cases), citing the DV ledger entry
``hang_traceback.txt``                  ``faulthandler`` dump (hang outcomes only)
======================================  ========================================================

The run level (``nodeops/``, ``status.json``, ``diagnostics.json``) and every ``trials/<k>/``
directory are run directories in the layout ``tools/equiv/project.py`` documents, so
``python3 tools/equiv project fixtures/engine/<s>/trials/0`` works directly.  Paths inside the
artifacts are rewritten from the temporary run directory to the fixed root ``/mct-fixture``.
The bulk artifacts (trace, grab sub-logs, the projection) are gzip files written with ``mtime=0``.

Harness extensions
------------------
A few §8 scenarios need an event the scenario schema (``scenario_schema.py``, WP02) cannot
express.  They are listed under ``harness`` in ``fixtures/scenarios/INDEX.yaml`` and are applied
by this file's own child process, which is WP02's child plus these hooks.  None of them changes
the recorder; each stands in for a sink or device behaviour:

``sink_stall``      a queue's consumer sleeps after its N-th item (video sink, JSON sink, aligner)
``acq_put_raise``   the N-th acquisition-queue put of a camera raises (an exception after the
                    image put: the §6.5 model exception, ``bad_frames`` without a row)
``release_raise``   the N-th ``Release()`` of a camera raises after releasing (a grab-thread crash)
``during``          interventions for steps whose schema has no ``during`` (``validate_sync``)
``precreate``       directories created before the run (an unopenable video path)
``env``             environment variables of the scenario subprocess (``NETWORK_INTERFACE``)

The child also finalises the trace of a trial that is still running when the deadline expires,
so hang-class scenarios have a trace too.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import datetime
import gzip
import hashlib
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
RUST_ROOT = os.path.normpath(os.path.join(HERE, ".."))
REPO_ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
FIXTURES = os.path.join(RUST_ROOT, "fixtures")
SCENARIO_DIR = os.path.join(FIXTURES, "scenarios")
ENGINE_DIR = os.path.join(FIXTURES, "engine")
INDEX_PATH = os.path.join(SCENARIO_DIR, "INDEX.yaml")
EQUIV_DIR = os.path.join(RUST_ROOT, "tools", "equiv")
VIRTUAL_ROOT = "/mct-fixture"
HARNESS_SUFFIX = ".harness.json"
FIXTURE_VERSION = 1

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


# ======================================================================================
# Scenario definitions (the authoring source of fixtures/scenarios/)
# ======================================================================================

#: Engine-scope quirks: each must have at least one named case (WP05 acceptance).
ENGINE_QUIRKS = ["K1", "K2", "K3", "K4", "K5", "K6", "K7", "K8", "K9", "K10", "K11", "K12", "K13",
                 "K14", "K15", "K16", "K28", "K30", "K31", "K32", "K33", "K34", "K37", "K41", "K44",
                 "K45", "K46"]
#: Quirks with no engine scenario, and why.
QUIRKS_ELSEWHERE = {
    **{k: "API-level (fastapi.py / recording_db.py): covered by the B5 transcripts (WP06)"
       for k in ("K17", "K18", "K19", "K20", "K21", "K22", "K23", "K24", "K25-api", "K26", "K27",
                 "K29", "K35", "K36", "K38", "K39")},
    "K40": "hardware only (H-PROV, WP61): frame-buffer aliasing cannot be shown on fake_pyspin",
    "K42": "memory behaviour, not an output; not replicated by Rust",
    "K43": "preview task scheduling in fastapi.py; not replicated by Rust",
}
#: §8 matrix entries that have no Python engine scenario, and why.
NOT_ENGINE_SCENARIOS = {
    "selected_camera out of range": "fastapi.py only (`selected_camera` does not exist in "
                                    "flir_recording_api.py); covered by the B5 transcripts (WP06)",
    "sigterm-mid-trial": "Rust only (plan §4.6)",
    "isolation": "production buffer mode only (QA T8); no oracle half",
    "abort-epoch": "needs DV25 in trial N; O hangs there, so there is no oracle half for trial N+1",
    "continuous-recorder-drop (production half)": "the oracle half is `continuous-gap-after-first-segment` "
                                                  "(K44); DV24 is deferred, so v1 replicates it",
}

PROVISIONAL = "provisional: council recommendation applied, owner sign-off pending"


def _serials(n: int, base: int = 24000000) -> list:
    return [str(base + i) for i in range(1, n + 1)]


def _config(serials, acquisition_type="max_frames", segment_len=0, chunk_data=None, line0="Off",
            line2="Off", line3="Off", frame_rate=30, camera_info=None, note="WP05 engine scenario"):
    info = {int(s): {"lens_info": "synthetic"} for s in serials}
    for serial, extra in (camera_info or {}).items():
        info[int(serial)].update(extra)
    return {
        "meta-info": {"setup": "synthetic", "note": note},
        "acquisition-type": acquisition_type,
        "acquisition-settings": {"exposure_time": 15000, "frame_rate": frame_rate,
                                 "chunk_data": list(chunk_data or []), "video_segment_len": segment_len},
        "gpio-settings": {"line0": line0, "line2": line2, "line3": line3},
        "camera-info": info,
    }


def _rig(serials, rate_hz=100.0, mode="realtime", cams=None, rotate=True, **rig_extra) -> dict:
    """A rig of small-sensor cameras.  ``cams`` maps a serial to extra camera keys."""
    cameras = []
    for index, serial in enumerate(serials):
        cam = {"serial": serial, "sensor": {"width": 128, "height": 96},
               "timestamp_offset_ns": 1000 * index, "ptp_offsets_ns": [10 + index, 20 + index],
               "temperatures_c": [40.0 + index, 41.5 + index]}
        cam.update(copy.deepcopy((cams or {}).get(serial, {})))
        cameras.append(cam)
    if rotate and len(cameras) > 1:
        # Enumeration order is deliberately not sorted: the recorder sorts by serial itself.
        cameras = cameras[1:] + cameras[:1]
    pacing = {"mode": mode}
    if mode == "realtime" and rate_hz is not None:
        pacing["rate_hz"] = rate_hz
    rig = {"pacing": pacing, "cameras": cameras}
    rig.update(rig_extra)
    return rig


def _trial(max_frames=12, **kw) -> dict:
    step = {"op": "start", "max_frames": max_frames, "record": True}
    step.update(kw)
    return step


def _pairwise(factors: dict) -> list:
    """A deterministic greedy pairwise covering array over ``factors`` (name -> values)."""
    names = list(factors)
    rows = [dict(zip(names, combo)) for combo in itertools.product(*(factors[n] for n in names))]
    uncovered = set()
    for a, b in itertools.combinations(names, 2):
        for va in range(len(factors[a])):
            for vb in range(len(factors[b])):
                uncovered.add((a, va, b, vb))

    def pairs(row):
        return {(a, factors[a].index(row[a]), b, factors[b].index(row[b]))
                for a, b in itertools.combinations(names, 2)}

    chosen = []
    while uncovered:
        best = max(rows, key=lambda r: len(pairs(r) & uncovered))  # first maximum: stable
        chosen.append(best)
        uncovered -= pairs(best)
    return chosen


class _Matrix:
    def __init__(self) -> None:
        self.scenarios: dict = {}
        self.index: dict = {}

    def add(self, name, description, rig, steps, *, config=None, expect="return", quirks=(),
            plan="", deadline_s=60, checks=(), recorded_checks=(), rows=None, harness=None,
            rust_expect=None, heavy=False, attempts=1, model=None, stable_video=None, **top):
        if name in self.scenarios:
            raise ValueError(f"duplicate scenario {name}")
        scenario = {"name": name, "description": description, "deadline_s": deadline_s, "rig": rig}
        if config is not None:
            scenario["config"] = config
        scenario.update(top)
        scenario["steps"] = steps
        self.scenarios[name] = scenario
        entry: dict = {"expect": expect, "quirks": list(quirks)}
        if plan:
            entry["plan"] = plan
        if rows is not None:
            entry["rows"] = rows                # {trial index: N} for project.py --rows
        if stable_video is not None:
            entry["video_sequences"] = stable_video
        if harness:
            entry["harness"] = harness
        if heavy:
            entry["heavy"] = True
        if attempts != 1:
            entry["attempts"] = attempts
        if model:
            entry["frame_count_model"] = model  # {"skip": reason} for DV19 video failures
        entry["checks"] = list(checks)
        if recorded_checks:
            entry["recorded_checks"] = list(recorded_checks)
        if rust_expect:
            entry["rust_expect"] = rust_expect
        self.index[name] = entry


def _rust(dv, quirks, decision, rust, notes=(), provisional=True, alternative=None) -> dict:
    out = {"deviation": dv, "quirks": list(quirks), "decision": decision,
           "decision_status": PROVISIONAL if provisional else "decided",
           "rust": rust, "notes": list(notes)}
    if alternative:
        out["alternative"] = alternative
    return out


_NO_DEFERRED = ("v1 first pass (plan §14.5): nothing here requires the deferred DV24, DV25b or "
                "DV27 mechanisms.")


def define() -> _Matrix:  # noqa: C901 - one flat table of scenarios
    m = _Matrix()
    two, four, twelve = _serials(2), _serials(4), _serials(12)
    a, b = two

    # ---------------------------------------------------------------- clean trials
    for n in (1, 2, 4, 12):
        s = _serials(n)
        m.add(f"clean-{n}cam", f"{n} camera(s): configure, status, a clean max-frame trial of 12 frames, close.",
              _rig(s), [{"op": "configure"}, {"op": "camera_status"}, _trial(12), {"op": "close"}],
              config=_config(s), quirks=["K2"] + (["K33", "K14"] if n == 2 else []),
              plan="§8 clean max-frames",
              checks=["T0['rows'] == 12", "all(v == 12 for v in T0['decoded'].values())",
                      "T0['model'] == 'pass'", "T0['exposure_times'] == [15000] * %d" % n,
                      "T0['frame_rates_requested'] == [30] * %d" % n,
                      "ops.get('RegisterEventHandler', 0) == 0",
                      "all(k == ['TransferQueueOverflowCount'] for k in T0['stream_stats_keys'].values())"])
    m.add("first-segment-every-frame",
          "Round 3: max-frame trial; every frame of every camera is in its video, the first one included "
          "(K1 fixed in O).", _rig(two), [{"op": "configure"}, _trial(15), {"op": "close"}],
          config=_config(two), quirks=["K1"], plan="§8 round 3; §6.5",
          checks=["T0['rows'] == 15", "T0['decoded'] == {'%s': 15, '%s': 15}" % (a, b),
                  "all(seq[0] == 1 for seq in T0['video_first_ids'].values())", "T0['model'] == 'pass'"])
    slow2 = {s: {"frame_rate": 2.0} for s in two}  # 6-frame segments advance the file name by 3 s
    m.add("first-segment-every-frame-continuous",
          "Round 3: continuous, 6-frame segments, 3 rollovers, stop in the fourth segment: decoded frames "
          "over all segments = total_acquired per camera, and the first segment is complete.",
          _rig(two, cams=slow2), [{"op": "configure"}, _trial(20, stop_after_rows=21), {"op": "close"}],
          config=_config(two, "continuous", 6), quirks=["K1", "K5", "K6"], plan="§8 round 3; K6",
          rows={0: 21},
          checks=["T0['model'] == 'pass'", "T0['files_per_serial']['%s'] >= 4" % a,
                  "all(f[0] == 6 for f in T0['frames_per_file'].values())",
                  "T0['decoded'] == T0['total_acquired']", "T0['n_sidecars'] >= 4"])
    m.add("one-frame-camera",
          "Round 3: one of two cameras delivers a single frame and then its stream aborts (-1012): it gets "
          "a 1-frame file; the healthy camera records to max_frames (K46); one row.",
          _rig(two, cams={b: {"events": [{"kind": "error", "frame": 2, "error": "stream_aborted", "times": -1}]}}),
          [{"op": "configure"}, _trial(8), {"op": "close"}], config=_config(two), quirks=["K1", "K46"],
          plan="§8 round 3",
          checks=["T0['rows'] == 1", "T0['decoded'] == {'%s': 8, '%s': 1}" % (a, b), "T0['model'] == 'pass'",
                  "diag == ['stream_aborted']"])
    m.add("one-frame-trial", "Round 3: max_frames = 1: every camera has a 1-frame file and the sidecar has one row.",
          _rig(two), [{"op": "configure"}, _trial(1), {"op": "close"}], config=_config(two), quirks=["K1"],
          plan="§8 round 3", checks=["T0['rows'] == 1", "T0['decoded'] == {'%s': 1, '%s': 1}" % (a, b),
                                     "T0['model'] == 'pass'"])
    m.add("zero-frame-camera",
          "Round 3: a camera with zero frames gets no file and nothing hangs. In a completed O trial the "
          "only camera with zero image-queue items is one whose handle died before the trial: it is "
          "dropped at start (camera_handle_invalid), the other camera records normally.",
          _rig(two), [{"op": "configure"}, {"op": "kill_camera", "serial": b}, _trial(8), {"op": "close"}],
          config=_config(two), quirks=["K1"], plan="§8 round 3 (non-hang form)",
          checks=["T0['rows'] == 8", "T0['decoded'] == {'%s': 8}" % a, "T0['files_per_serial'].get('%s', 0) == 0" % b,
                  "T0['model'] == 'pass'", "diag == ['camera_handle_invalid']"])
    m.add("zero-frame-camera-zero-rows",
          "Round 3 + K37: one camera's stream aborts before its first frame. Its image writer ends "
          "cleanly without a file (the K1 fix), but with zero rows the JSON writer raises "
          "UnboundLocalError and json_queue.join() hangs.",
          _rig(two, cams={b: {"events": [{"kind": "error", "frame": 1, "error": "stream_aborted", "times": -1}]}}),
          [{"op": "configure"}, _trial(8), {"op": "close"}], config=_config(two), expect="hang",
          quirks=["K1", "K37", "K46"], plan="§8 round 3; DV1", deadline_s=8,
          checks=["outcome['function'] == 'start_acquisition'", "'write_metadata' not in thread_names",
                  "not any(n.startswith('write_image_') for n in thread_names)",
                  "T0['files_per_serial'].get('%s', 0) == 0" % b, "T0['decoded']['%s'] == 8" % a],
          rust_expect=_rust("DV1", ["K37"], "D6", {
              "outcome": "return", "hang": False, "sidecars": "none", "records": [], "final_status": "Idle",
              "videos": {a: "finalized, decoded = total_acquired", b: "no file (0 frames)"}},
              notes=["Zero synced rows: Rust writes no sidecar and returns records = [].", _NO_DEFERRED]))
    m.add("zero-rows",
          "K37/DV1: every camera's stream aborts before its first frame: zero synced rows, the JSON writer "
          "dies on an unbound `frame` and json_queue.join() hangs.",
          _rig(two, cams={s: {"events": [{"kind": "error", "frame": 1, "error": "stream_aborted", "times": -1}]}
                          for s in two}),
          [{"op": "configure"}, _trial(8), {"op": "close"}], config=_config(two), expect="hang",
          quirks=["K37"], plan="§8 round 1; DV1", deadline_s=8,
          checks=["outcome['function'] == 'start_acquisition'", "T0['rows'] == 0", "T0['n_videos'] == 0"],
          rust_expect=_rust("DV1", ["K37"], "D6", {
              "outcome": "return", "hang": False, "sidecars": "none", "records": [], "final_status": "Idle",
              "videos": "no file for any camera (0 frames each)"},
              notes=["The backend then adds no rows, as for an empty result.", _NO_DEFERRED]))

    # ---------------------------------------------------------------- stop, continuous, rollovers
    for n in (1, 2, 4, 12):
        s = _serials(n)
        m.add(f"start-stop-{n}cam", f"{n} camera(s): a 400-frame trial stopped after 8 rows (stop_frame = "
              "frame_counter + 10); grab threads run to their own stop frame (K5).",
              _rig(s), [{"op": "configure"}, _trial(400, stop_after_rows=8), {"op": "close"}],
              config=_config(s), quirks=["K5"], plan="§8 stop mid-trial", rows={0: 8},
              checks=["8 <= T0['rows'] <= 30", "T0['model'] == 'pass'",
                      "all(v >= T0['rows'] for v in T0['decoded'].values())"])
    for n in (2, 4):
        s = _serials(n)
        m.add(f"continuous-rollover-stop-{n}cam",
              f"{n} cameras, continuous with 6-frame segments: three rollovers, then a stop in the fourth "
              "segment. After segment 1 the aligner never matches stop_frame and ends on a grab thread's "
              "None (K6).",
              _rig(s, cams={x: {"frame_rate": 2.0} for x in s}),
              [{"op": "configure"}, _trial(20, stop_after_rows=21), {"op": "close"}],
              config=_config(s, "continuous", 6), quirks=["K5", "K6", "K8"], plan="§8 continuous, K6",
              rows={0: 21},
              checks=["T0['model'] == 'pass'", "T0['n_sidecars'] >= 4", "T0['n_records'] == T0['n_sidecars']",
                      "T0['rows'] >= 21"])
    for seg in (2, 3):
        m.add(f"rollover-short-segments-{seg}",
              f"Round 2: continuous with video_segment_len = {seg}. In O this is always K41: records_queue "
              f"holds video_segment_len = {seg} records and is drained only at teardown, and a stop needs 10 "
              f"more rows, so the JSON writer blocks on record {seg + 1} before any stop can complete. Every "
              "segment file written before the block holds exactly the frames of its base name.",
              _rig(two, cams={x: {"frame_rate": 1.0} for x in two}),
              [{"op": "configure"}, _trial(20, stop_after_rows=4 * seg + 1), {"op": "close"}],
              config=_config(two, "continuous", seg), expect="hang", quirks=["K41", "K6"],
              plan="§8 round 2; K41", deadline_s=10,
              checks=["outcome['function'] == 'start_acquisition'",
                      "thread_functions.get('write_metadata') == 'write_metadata_queue'",
                      "T0['n_sidecars'] == %d" % (seg + 1)],
              rust_expect=_rust("DV23", ["K41"], "D6", {
                  "outcome": "return", "hang": False,
                  "records": "kept in an unbounded Vec; the trial runs to the stop and returns one record "
                             "per segment",
                  "sidecars": "one per segment; each segment's MKV holds exactly the frames of its base name "
                              "(segment-tag packet routing, forced IDR at segment start, §6.4)",
                  "final_status": "Idle"},
                  notes=["The oracle cannot complete a continuous trial whose segment count exceeds "
                         "video_segment_len, so there is no oracle golden of the completed run; the Rust "
                         "rows are checked against the oracle rows recorded before the block (E1-I) and "
                         "the frame-count model.", _NO_DEFERRED]))
    m.add("last-camera-frame-rate",
          "K10: acquisition_frame_rate is the LAST camera's (sorted order). Camera 1 reports 2.0 Hz, camera 2 "
          "1.0 Hz; 6-frame segments are therefore named 6 s apart, and the PTP-jump threshold uses 1.0 Hz.",
          _rig(two, cams={a: {"frame_rate": 2.0}, b: {"frame_rate": 1.0}}),
          [{"op": "configure"}, _trial(20, stop_after_rows=14), {"op": "close"}],
          config=_config(two, "continuous", 6), quirks=["K10"], plan="K10", rows={0: 14},
          checks=["T0['record_names'][:2] == ['trial0_20260101_120000', 'trial0_20260101_120006']"])
    m.add("update-filename-round-half-even",
          "K11: update_filename uses Python round (ties to even): 5-frame segments at 2.0 Hz are 2.5 s, "
          "rounded to 2 s, so the names advance by 2 s, not 3.",
          _rig(two, cams={x: {"frame_rate": 2.0} for x in two}),
          [{"op": "configure"}, _trial(20, stop_after_rows=12), {"op": "close"}],
          config=_config(two, "continuous", 5), quirks=["K11"], plan="K11", rows={0: 12},
          checks=["T0['record_names'][:3] == ['trial0_20260101_120000', 'trial0_20260101_120002', "
                  "'trial0_20260101_120004']"])
    m.add("update-filename-round-half-even-odd",
          "K11: 7-frame segments at 2.0 Hz are 3.5 s, rounded to 4 s (ties to even), with a minute rollover "
          "in the names.",
          _rig(two, cams={x: {"frame_rate": 2.0} for x in two}),
          [{"op": "configure"},
           _trial(20, stop_after_rows=16, recording_name="trial0_20261231_235957"), {"op": "close"}],
          config=_config(two, "continuous", 7), quirks=["K11"], plan="K11", rows={0: 16},
          checks=["T0['record_names'][:3] == ['trial0_20261231_235957', 'trial0_20270101_000001', "
                  "'trial0_20270101_000005']"])
    m.add("drop-crossing-segment-boundary",
          "A 3-frame drop on the last camera that crosses the first segment boundary (continuous, 6-frame "
          "segments): placeholders fill up to the boundary, the filename rolls over inside the placeholder "
          "loop, and the loop breaks at frame_idx >= max_frames (K4), so one frame is never replaced.",
          _rig(two, cams={**{x: {"frame_rate": 2.0} for x in two},
                          b: {"frame_rate": 2.0, "events": [{"kind": "drop", "frame": 5, "count": 3}]}}),
          [{"op": "configure"}, _trial(20, stop_after_rows=15), {"op": "close"}],
          config=_config(two, "continuous", 6), quirks=["K4", "K9"], plan="§8 drop crossing a boundary",
          rows={0: 12},
          checks=["T0['skip_events'][0]['gap_size'] == 3", "T0['skip_events'][0]['recovered'] is True",
                  "T0['placeholders']['%s'] == 2" % b, "T0['model'] == 'pass'"])
    m.add("k9-double-update-filename",
          "K9: a 2-frame drop whose placeholders end exactly on the segment boundary, followed by a bad "
          "frame (GetNDArray raises): update_filename runs in the placeholder loop and again at the top of "
          "the grab loop, so the last camera skips a filename slot (and the sidecar names follow it).",
          _rig(two, cams={**{x: {"frame_rate": 2.0} for x in two},
                          b: {"frame_rate": 2.0, "events": [{"kind": "drop", "frame": 5, "count": 2},
                                                           {"kind": "bad_array", "frame": 7}]}}),
          [{"op": "configure"}, _trial(20, stop_after_rows=15), {"op": "close"}],
          config=_config(two, "continuous", 6), quirks=["K9"], plan="K9", rows={0: 6},
          checks=["T0['counters']['%s']['bad_frames'] == 1" % b,
                  "'trial0_20260101_120006' in T0['video_bases']['%s']" % b,
                  "'trial0_20260101_120003' not in T0['video_bases']['%s']" % b,
                  "'trial0_20260101_120003' in T0['video_bases']['%s']" % a])
    m.add("continuous-gap-after-first-segment",
          "K4/K44 (oracle half of `continuous-recorder-drop`): continuous, 10-frame segments, a 5-frame drop "
          "at frame 15, i.e. after the first segment. The placeholder loop breaks after ONE placeholder, so "
          "the camera stays 4 items short: its frame ids run 4 ahead (frame_id_cross_delta = 4) on every later row.",
          _rig(two, cams={**{x: {"frame_rate": 2.0} for x in two},
                          b: {"frame_rate": 2.0, "events": [{"kind": "drop", "frame": 15, "count": 5}]}}),
          [{"op": "configure"}, _trial(20, stop_after_rows=32), {"op": "close"}],
          config=_config(two, "continuous", 10), quirks=["K4", "K44"], plan="§8 queue pass (T7b oracle half); X3",
          rows={0: 32},
          checks=["T0['skip_events'][0]['gap_size'] == 5", "T0['skip_events'][0]['recovered'] is True",
                  "T0['placeholders']['%s'] == 1" % b, "T0['cross_delta_max']['%s'] == 4" % b,
                  "T0['model'] == 'pass'"],
          rust_expect=_rust("K44 replicated (DV24 deferred)", ["K4", "K44"], "D25 (not needed for v1)", {
              "outcome": "return", "parity_mode": "identical to the oracle (one placeholder per gap after segment 1)",
              "production_mode": "identical to the oracle in v1 (X3: K44 replicated in both modes)"},
              notes=["DV24 (continuous-gap placeholder fill) is deferred by plan §14 X3; no expectation here "
                     "requires it."], provisional=False))
    m.add("k7-event-frame-idx",
          "K7: frame_skip_events carry the camera's cumulative frame index, ptp_jump_events the "
          "segment-relative aligner index, and the PTP-jump check is skipped on the first row of a segment: "
          "a +2 s timestamp shift exactly at a segment start produces no event, the shift back three "
          "frames later does.",
          _rig(two, cams={**{x: {"frame_rate": 2.0} for x in two},
                          b: {"frame_rate": 2.0, "events": [{"kind": "drop", "frame": 9, "count": 1},
                                                           {"kind": "timestamp_shift", "frame": 13,
                                                            "delta_ns": 20000000000},
                                                           {"kind": "timestamp_shift", "frame": 16,
                                                            "delta_ns": -20000000000}]}}),
          [{"op": "configure"}, _trial(20, stop_after_rows=21), {"op": "close"}],
          config=_config(two, "continuous", 6), quirks=["K7"], plan="K7", rows={0: 21},
          checks=["T0['skip_events'][0]['frame_idx'] == 8", "len(T0['ptp_jump_events']) == 1",
                  "T0['ptp_jump_events'][0]['frame_idx'] == 3",
                  "T0['ptp_jump_events'][0]['direction'] == 'backward'"])
    big_meta = {"setup": "synthetic", "note": "late-writer-rollover: a large meta_info makes each json.dump slow",
                "padding": list(range(30000))}
    late_cfg = _config(two, "continuous", 6)
    late_cfg["meta-info"] = big_meta
    m.add("late-writer-rollover",
          "K8: the JSON writer lags (every rollover file carries a 30000-element meta_info, so each dump "
          "takes tens of ms) and reaches rollovers after teardown attached camera_stream_stats and the "
          "`*_end` keys; those rollover files contain them. Race-dependent: recorded until it shows.",
          _rig(two, mode="unpaced", cams={x: {"frame_rate": 1.0} for x in two}),
          [{"op": "configure"}, _trial(20, stop_after_rows=15), {"op": "close"}],
          config=late_cfg, quirks=["K8", "K6"], plan="§8 round 1; K8", rows={0: 15}, attempts=8,
          checks=["T0['n_sidecars'] >= 4", "T0['model'] == 'pass'"],
          recorded_checks=["any('camera_stream_stats' in keys for keys in T0['rollover_keys'])",
                           "'camera_stream_stats' not in T0['rollover_keys'][0]"])

    # ---------------------------------------------------------------- gaps and frame ids
    for gap in (1, 3, 15):
        m.add(f"gap-{gap}", f"A {gap}-frame drop on one of two cameras mid-trial: {gap} placeholder(s), one skip "
              "event, recovered." + (" Gaps over 10 print the WARNING line." if gap > 10 else ""),
              _rig(two, cams={b: {"events": [{"kind": "drop", "frame": 5, "count": gap}]}}),
              [{"op": "configure"}, _trial(30), {"op": "close"}], config=_config(two), plan="§8 gaps 1/3/15",
              checks=["T0['rows'] == 30", "T0['placeholders']['%s'] == %d" % (b, gap),
                      "T0['skip_events'] == [{'frame_idx': 4, 'camera_serial': '%s', 'expected_frame_id': 5, "
                      "'actual_frame_id': %d, 'gap_size': %d, 'recovered': True}]" % (b, 5 + gap, gap),
                      "T0['counters']['%s']['frame_id_gaps'] == %d" % (b, gap), "T0['model'] == 'pass'",
                      "T0['cross_delta_max'] == {'%s': 0, '%s': 0}" % (a, b)])
    m.add("gap-3-4cam", "A 3-frame drop on two of four cameras at different frames.",
          _rig(four, cams={four[1]: {"events": [{"kind": "drop", "frame": 5, "count": 3}]},
                           four[3]: {"events": [{"kind": "drop", "frame": 11, "count": 3}]}}),
          [{"op": "configure"}, _trial(24), {"op": "close"}], config=_config(four), plan="§8 gaps",
          checks=["T0['rows'] == 24", "len(T0['skip_events']) == 2", "T0['model'] == 'pass'"])
    m.add("gap-3-recovery-off",
          "Recovery off: the same 3-frame drop, no placeholders, the skip event says recovered: false, and "
          "the camera is 3 frames behind in every later row. Only its 27 delivered frames are aligned.",
          _rig(two, cams={b: {"events": [{"kind": "drop", "frame": 5, "count": 3}]}}),
          [{"op": "configure"}, _trial(27, frame_skip_recovery=False), {"op": "close"}], config=_config(two),
          plan="§8 recovery on and off",
          checks=["T0['placeholders']['%s'] == 0" % b, "T0['skip_events'][0]['recovered'] is False",
                  "T0['cross_delta_max']['%s'] == 3" % b, "T0['model'] == 'pass'"])
    m.add("chunk-serial-gap",
          "Chunk data (FrameID, SerialData) with SerialOn and a 3-frame drop: frame_id_abs, the serial "
          "counter, placeholder rows (frame_count -1, serial_msg []) and a skip event; line2 = 3V3_Enable "
          "adds the Line2 writes at start and teardown.",
          _rig(two, cams={a: {"serial_data": "counter7"},
                          b: {"serial_data": "counter7", "events": [{"kind": "drop", "frame": 5, "count": 3}]}}),
          [{"op": "configure"}, _trial(14), {"op": "close"}],
          config=_config(two, chunk_data=["FrameID", "SerialData"], line3="SerialOn", line2="3V3_Enable"),
          plan="§8 chunk × serial",
          checks=["T0['rows'] == 14", "T0['has_keys'](['frame_id_abs', 'chunk_serial_data', 'serial_msg'])",
                  "T0['model'] == 'pass'"])
    m.add("drop-first-frame",
          "A drop on a camera's very first frame: prev_frame_id is 0, so no gap is detected and there are no "
          "placeholders; that camera is one frame ahead in every row.",
          _rig(two, cams={b: {"events": [{"kind": "drop", "frame": 1, "count": 1}]}}),
          [{"op": "configure"}, _trial(12), {"op": "close"}], config=_config(two), quirks=["K12"],
          plan="§8 drop on the first frame",
          checks=["T0['skip_events'] == []", "T0['cross_delta_max']['%s'] == 1" % b, "T0['rows'] == 12",
                  "T0['model'] == 'pass'"])
    m.add("gap-not-recording",
          "K12: a gap while not recording (preview): the skip event is recorded as recovered, but no "
          "placeholder is queued and frame_idx does not advance.",
          _rig(two, cams={b: {"events": [{"kind": "drop", "frame": 5, "count": 3}]}}),
          [{"op": "configure"}, _trial(12, record=False, preview=True), {"op": "close"}], config=_config(two),
          quirks=["K12"], plan="K12",
          checks=["T0['rows'] == 12", "T0['n_skip_events_trace'] == 1",
                  "T0['counters']['%s']['frame_id_gaps'] == 3" % b,
                  "T0['meta_placeholders'].get('%s', 0) == 0" % b, "T0['preview_calls'] == 13"])
    m.add("gap-before-shape-known",
          "K12: the first frame is a bad frame (GetNDArray raises), then a 2-frame drop: the gap is "
          "detected before the camera's frame shape is known, so no placeholders are queued.",
          _rig(two, cams={b: {"events": [{"kind": "bad_array", "frame": 1},
                                         {"kind": "drop", "frame": 2, "count": 2}]}}),
          [{"op": "configure"}, _trial(10), {"op": "close"}], config=_config(two), quirks=["K12"], plan="K12",
          checks=["T0['skip_events'][0]['gap_size'] == 2", "T0['placeholders']['%s'] == 0" % b,
                  "T0['counters']['%s']['bad_frames'] == 1" % b, "T0['model'] == 'pass'"])
    m.add("drop-at-max-frames",
          "K3: a 3-frame drop whose placeholders reach max_frames: the loop breaks at frame_idx >= "
          "max_frames, but the real frame after the gap is still queued. That camera's video has one more "
          "frame than the JSON has rows.",
          _rig(two, cams={b: {"events": [{"kind": "drop", "frame": 11, "count": 3}]}}),
          [{"op": "configure"}, _trial(12), {"op": "close"}], config=_config(two), quirks=["K3"],
          plan="§8 drop at max_frames",
          checks=["T0['rows'] == 12", "T0['decoded'] == {'%s': 12, '%s': 13}" % (a, b),
                  "T0['total_acquired']['%s'] == 13" % b, "T0['model'] == 'pass'"])
    m.add("negative-gap",
          "A frame id that goes backwards (7 -> 5): gap_size -3, |gap| added to frame_id_gaps, recovered "
          "false, no placeholders, prev_frame_id follows the new id.",
          _rig(two, cams={b: {"events": [{"kind": "frame_id", "frame": 8, "value": 5}]}}),
          [{"op": "configure"}, _trial(12), {"op": "close"}], config=_config(two), plan="§8 negative gap",
          checks=["T0['skip_events'][0]['gap_size'] == -3", "T0['skip_events'][0]['recovered'] is False",
                  "T0['counters']['%s']['frame_id_gaps'] == 3" % b, "T0['placeholders']['%s'] == 0" % b])
    m.add("frame-id-wrap-to-1",
          "B-29 at a frame-ID wrap: ids run 65530..65535 and continue at 1 (the GigE Vision block id "
          "skips 0). The gap rule sees a negative gap of -65535: one skip event, no placeholders.",
          _rig(two, cams={b: {"first_frame_id": 65530, "events": [{"kind": "frame_id", "frame": 7, "value": 1}]}}),
          [{"op": "configure"}, _trial(12), {"op": "close"}], config=_config(two), plan="WP05 queue pass: B-29 wrap",
          checks=["T0['skip_events'][0]['gap_size'] == -65535", "T0['skip_events'][0]['recovered'] is False",
                  "T0['counters']['%s']['frame_id_gaps'] == 65535" % b, "T0['rows'] == 12"])
    m.add("frame-id-wrap-to-0",
          "B-29 at a wrap to 0: 65535 -> 0 is a gap of -65536; the id 0 then disables the gap rule for the "
          "next frame (prev_frame_id == 0).",
          _rig(two, cams={b: {"first_frame_id": 65530, "events": [{"kind": "frame_id", "frame": 7, "value": 0}]}}),
          [{"op": "configure"}, _trial(12), {"op": "close"}], config=_config(two), plan="WP05 queue pass: B-29 wrap",
          checks=["T0['skip_events'][0]['gap_size'] == -65536", "len(T0['skip_events']) == 1",
                  "T0['rows'] == 12"])
    m.add("incomplete-frame",
          "An incomplete frame is released without a row; the next frame then shows its implied 1-frame "
          "gap, which is recovered with one placeholder.",
          _rig(two, cams={b: {"events": [{"kind": "incomplete", "frame": 6}]}}),
          [{"op": "configure"}, _trial(12), {"op": "close"}], config=_config(two),
          plan="§8 incomplete frame and its implied gap",
          checks=["T0['counters']['%s']['incomplete_frames'] == 1" % b, "T0['skip_events'][0]['gap_size'] == 1",
                  "T0['placeholders']['%s'] == 1" % b, "T0['rows'] == 12", "T0['model'] == 'pass'"])
    m.add("bad-frame",
          "B-34: GetNDArray raises for one frame: bad_frames += 1, no image and no row for it, frame_idx does "
          "not advance, and no gap is seen afterwards (prev_frame_id was already updated).",
          _rig(two, cams={b: {"events": [{"kind": "bad_array", "frame": 6}]}}),
          [{"op": "configure"}, _trial(12), {"op": "close"}], config=_config(two), plan="B-34",
          checks=["T0['counters']['%s']['bad_frames'] == 1" % b, "T0['skip_events'] == []",
                  "T0['cross_delta_max']['%s'] == 1" % b, "T0['model'] == 'pass'"])
    m.add("bad-frame-after-image-put",
          "§6.5 model exception: an exception after the image-queue put (here the 6th acquisition-queue put "
          "of one camera raises): the frame is in the video, bad_frames += 1, total_acquired is not "
          "incremented and the aligner never sees it. decoded = total_acquired + 1 for that camera.",
          _rig(two), [{"op": "configure"}, _trial(12), {"op": "close"}], config=_config(two),
          plan="§8 round 1; §6.5", harness={"acq_put_raise": [{"serial": b, "at_put": 6}]},
          checks=["T0['counters']['%s']['bad_frames'] == 1" % b, "T0['extra_after_put'] == {'%s': 0, '%s': 1}" % (a, b),
                  "T0['decoded']['%s'] == T0['total_acquired']['%s'] + 1" % (b, b), "T0['model'] == 'pass'"])

    # ---------------------------------------------------------------- grab errors
    m.add("generic-exception",
          "GetNextImage raises a generic SpinnakerException twice: exceptions += 2, one camera_grab_error "
          "envelope (fired once per camera and code), a 100 ms sleep each, then the frame is delivered.",
          _rig(two, cams={b: {"events": [{"kind": "error", "frame": 5, "error": "generic", "times": 2}]}}),
          [{"op": "configure"}, _trial(12), {"op": "close"}], config=_config(two), plan="§8 generic exception",
          checks=["T0['counters']['%s']['exceptions'] == 2" % b, "diag == ['camera_grab_error']",
                  "T0['rows'] == 12", "T0['skip_events'] == []"])
    m.add("classified-grab-error",
          "A grab error whose text classify_spinnaker_error recognises (an invalid handle, -1006): the "
          "classified envelope is fired instead of camera_grab_error.",
          _rig(two, cams={b: {"events": [{"kind": "error", "frame": 5, "error": "invalid_handle", "times": 1}]}}),
          [{"op": "configure"}, _trial(12), {"op": "close"}], config=_config(two), plan="Appendix C.3",
          checks=["T0['counters']['%s']['exceptions'] == 1" % b, "len(diag) == 1", "T0['rows'] == 12"])
    for code, err in ((1012, "stream_aborted"), (1002, "camera_dead")):
        envelope = "stream_aborted" if code == 1012 else "camera_disconnected"
        m.add(f"minus{code}-max-frame",
              f"K46 (T15): one of four cameras raises -{code} at frame 9 of a 30-frame max-frame trial. Its "
              "grab thread puts None and ends, the aligner dies on the None (K6) after 8 rows, and the three "
              "healthy cameras record all 30 frames. "
              + ("The handle stays readable, so teardown, the sidecar and the records succeed."
                 if code == 1012 else
                 "Here the handle stays readable (an error, not a disconnect), so teardown succeeds; "
                 "`teardown-dead-camera` is the dead-handle case (K32)."),
              _rig(four, cams={four[2]: {"events": [{"kind": "error", "frame": 9, "error": err, "times": -1}]}}),
              [{"op": "configure"}, _trial(30), {"op": "close"}], config=_config(four), quirks=["K46", "K6"],
              plan="§8 queue pass (T15)",
              checks=["T0['rows'] == 8", "diag == ['%s']" % envelope,
                      "T0['image_queue'] == {'%s': 30, '%s': 30, '%s': 8, '%s': 30}" % tuple(four),
                      "T0['decoded'] == T0['image_queue']", "T0['model'] == 'pass'", "T0['n_sidecars'] == 1"])
    m.add("teardown-dead-camera",
          "K32: a camera disconnects (-1002, handle dead) at frame 6 of a 20-frame trial. Its grab thread "
          "ends, the aligner dies (K6), the healthy camera records to max_frames (K46), and the unguarded "
          "teardown read raises out of start_acquisition: no sidecar, no records, and the writer threads "
          "stay blocked on get(), so the process cannot exit.",
          _rig(two, cams={b: {"events": [{"kind": "disconnect", "frame": 6}]}}),
          [{"op": "configure"}, _trial(20, continue_on_error=True),
           {"op": "camera_status", "continue_on_error": True}, {"op": "close", "continue_on_error": True}],
          config=_config(two), expect="hang", quirks=["K32", "K46", "K6"], plan="§8 round 1; §7.7",
          deadline_s=30,
          checks=["outcome['site'] == 'process-exit'", "outcome['before_hang']['exception']['type'] == 'CameraError'",
                  "'write_metadata' in thread_names", "T0['n_sidecars'] == 0", "T0['records'] is None",
                  "T0['image_queue'] == {'%s': 20, '%s': 5}" % (a, b), "diag[0] == 'camera_disconnected'"],
          rust_expect=_rust("DV14b", ["K32"], "D12", {
              "outcome": "return", "hang": False,
              "teardown": "per-camera guarded reads; the dead camera's stop() is skipped",
              "sidecars": "written (5 rows: the rows aligned before the disconnect)",
              "records": "one record, as for a normal trial", "final_status": "Idle",
              "videos": {a: "finalized, 20 frames", b: "finalized, 5 frames"},
              "trial_failed": None},
              notes=["D12 is pending; the council recommends DV14b and this file encodes it.",
                     "DISCREPANCY to resolve with D12: the plan's WP24 and WP32 rows name DV14a, which is the "
                     "`alternative` below.", _NO_DEFERRED],
              alternative={"deviation": "DV14a", "rust": {
                  "outcome": "raise", "hang": False, "sidecars": "none", "records": "none",
                  "trial_failed": {"exception_type": "CameraError"}, "final_status": "Idle",
                  "videos": "every MKV finalized (writers receive end-of-stream); no thread left blocked"}}))
    m.add("dead-handle-at-start",
          "A handle that died while idle (access checks return false, so simple_pyspin raises CameraError): "
          "camera status skips it, start drops it with camera_handle_invalid and records the other camera.",
          _rig(two), [{"op": "configure"}, {"op": "kill_camera", "serial": b}, {"op": "camera_status"},
                      _trial(6), {"op": "close"}], config=_config(two), plan="§8 dead handle at start",
          checks=["T0['rows'] == 6", "T0['cam_serials'] == ['%s']" % a,
                  "sorted(set(diag)) == ['camera_handle_invalid', 'camera_status_unreadable']"])
    m.add("dead-handle-at-start-raise-mode",
          "The same with access checks that raise SpinnakerException [-1002] instead of returning false.",
          _rig(two, cams={b: {"dead_mode": "raise"}}),
          [{"op": "configure"}, {"op": "kill_camera", "serial": b}, {"op": "camera_status"},
           _trial(6, record=False), {"op": "close"}], config=_config(two), plan="§8 dead handle at start",
          checks=["T0['rows'] == 6", "T0['cam_serials'] == ['%s']" % a])
    m.add("no-live-cameras",
          "Every handle died while idle: start_acquisition raises RuntimeError('No live camera handles ...') "
          "after setting status Recording.",
          _rig(two), [{"op": "configure"}, {"op": "kill_camera", "serial": a}, {"op": "kill_camera", "serial": b},
                      _trial(6, continue_on_error=True), {"op": "close", "continue_on_error": True}],
          config=_config(two), expect="raise", plan="§8 no live cameras",
          checks=["outcome['exception']['type'] == 'RuntimeError'", "outcome['op'] == 'start'",
                  "statuses[-1] == 'Recording'", "T0['trace_absent_before_start']"])

    # ---------------------------------------------------------------- timestamps and sync diagnostics
    for direction, delta in (("forward", 1000000000), ("backward", -1000000000)):
        m.add(f"ptp-jump-{direction}",
              f"A {direction} PTP timestamp jump of 1 s on one camera at frame 7: one ptp_jump_event "
              f"(direction {direction}); the shifted timestamps also raise timespread alerts.",
              _rig(two, cams={b: {"events": [{"kind": "timestamp_shift", "frame": 7, "delta_ns": delta}]}}),
              [{"op": "configure"}, _trial(12), {"op": "close"}], config=_config(two), plan="§8 PTP jumps",
              checks=["len(T0['ptp_jump_events']) == 1", "T0['ptp_jump_events'][0]['direction'] == '%s'" % direction,
                      "T0['ptp_jump_events'][0]['frame_idx'] == 6", "T0['timespread_alerts']['count'] == 6"])
    for label, offset, count in (("at", 5000000, 0), ("above", 5000001, 12), ("below", 4999999, 0)):
        m.add(f"timespread-threshold-{label}",
              f"Timespread exactly {label} the 5.0 ms alert threshold (second camera offset {offset} ns): "
              f"{count} alert rows (the comparison is strictly greater).",
              _rig(two, cams={a: {"timestamp_offset_ns": 0}, b: {"timestamp_offset_ns": offset}}),
              [{"op": "configure"}, _trial(12), {"op": "close"}], config=_config(two),
              plan="§8 timespread at threshold ±ε",
              checks=["T0['timespread_alerts']['count'] == %d" % count,
                      "('timespread_alerts' in T0['final_keys']) == %s" % (count > 0)])
    m.add("sync-timeout-stall",
          "A camera stalls for 5.6 s mid-trial: the aligner waits (sync_wait_cycles in 100 ms sleeps, K30) "
          "and appends one sync_timeout_event once the wait exceeds sync_timeout_s = 5.0.",
          _rig(two, cams={b: {"events": [{"kind": "stall", "frame": 6, "seconds": 5.6}]}}),
          [{"op": "configure"}, _trial(12), {"op": "close"}], config=_config(two), quirks=["K30"],
          plan="§8 sync timeout", deadline_s=60,
          checks=["T0['rows'] == 12"],
          recorded_checks=["T0['n_sync_timeouts'] == 1", "T0['max_sync_wait_cycles'] >= 40",
                           "'%s' in T0['bottleneck_cameras']" % b])
    m.add("sync-wait-cycles",
          "K30: a 0.35 s stall: sync_wait_cycles counts the aligner's 100 ms sleeps and "
          "sync_bottleneck_cameras names the stalled camera; no timeout event.",
          _rig(two, cams={b: {"events": [{"kind": "stall", "frame": 6, "seconds": 0.35}]}}),
          [{"op": "configure"}, _trial(12), {"op": "close"}], config=_config(two), quirks=["K30"], plan="K30",
          checks=["T0['rows'] == 12"],
          recorded_checks=["T0['n_sync_timeouts'] == 0", "2 <= T0['max_sync_wait_cycles'] <= 6"])
    m.add("diagnostics-level-0",
          "diagnostics_level 0 with a gap and a timespread over the threshold: no ptp_offset_*, "
          "camera_temperature_*, system_snapshots, timespread_alerts or sync_timeout_events keys.",
          _rig(two, cams={a: {"timestamp_offset_ns": 0},
                          b: {"timestamp_offset_ns": 6000000, "events": [{"kind": "drop", "frame": 5, "count": 3}]}}),
          [{"op": "configure"}, _trial(14, diagnostics_level=0), {"op": "close"}], config=_config(two),
          plan="§8 level 0 vs level 1",
          checks=["not T0['has_any_key'](['ptp_offset_start', 'camera_temperature_start', 'system_snapshots', "
                  "'timespread_alerts', 'ptp_offset_end'])", "len(T0['skip_events']) == 1", "T0['rows'] == 14"])
    m.add("diagnostics-level-1",
          "The same trial at diagnostics_level 1: PTP offsets and temperatures at start and end, "
          "system_snapshots, timespread_alerts.",
          _rig(two, cams={a: {"timestamp_offset_ns": 0},
                          b: {"timestamp_offset_ns": 6000000, "events": [{"kind": "drop", "frame": 5, "count": 3}]}}),
          [{"op": "configure"}, _trial(14, diagnostics_level=1), {"op": "close"}], config=_config(two),
          plan="§8 level 0 vs level 1",
          checks=["T0['has_keys'](['ptp_offset_start', 'camera_temperature_start', 'system_snapshots', "
                  "'timespread_alerts', 'ptp_offset_end', 'camera_temperature_end'])",
                  "T0['timespread_alerts']['count'] == 11"])
    m.add("nic-autodetect",
          "K13: nic_interface = None, so the SystemMonitor interface comes from detect_network_interface() "
          "(the first `up` non-lo entry of /sys/class/net in readdir order). Host-dependent by design.",
          _rig(two), [{"op": "configure"}, _trial(8, nic_interface="auto"), {"op": "close"}],
          config=_config(two), quirks=["K13"], plan="K13",
          checks=["T0['rows'] == 8", "'system_snapshots' in T0['final_keys']"])
    m.add("stream-stats",
          "K14: camera_stream_stats holds only what the camera-nodemap name index resolves: "
          "TransferQueueOverflowCount (delta 3 here). StreamDroppedFrameCount is a TL-stream node and is "
          "absent even though it changed.",
          _rig(two, cams={b: {"transfer_queue_overflow": [0, 3], "stream_dropped": [0, 5]}}),
          [{"op": "configure"}, _trial(8), {"op": "close"}], config=_config(two), quirks=["K14"], plan="K14",
          checks=["T0['stream_stats']['%s'] == {'TransferQueueOverflowCount': 3}" % b,
                  "T0['stream_stats']['%s'] == {'TransferQueueOverflowCount': 0}" % a])

    # ---------------------------------------------------------------- stalls (queue pass)
    m.add("slow-camera",
          "T12 (the 2026-03-07 pattern): one of four cameras delivers at 4 fps while the others run at "
          "30 fps; a 40-frame max-frame trial. The rows follow the slow camera; the others queue ahead.",
          _rig(four, rate_hz=30.0,
               cams={four[3]: {"events": [{"kind": "stall", "frame": f, "seconds": 0.2167} for f in range(2, 41)]}}),
          [{"op": "configure"}, _trial(40), {"op": "close"}], config=_config(four), plan="§8 queue pass (T12)",
          deadline_s=90,
          checks=["T0['rows'] == 40", "T0['model'] == 'pass'"],
          recorded_checks=["T0['max_queue_depth']['%s'] >= 20" % four[0]])
    stall_note = ("N = 12, max_frames = 1000 (plan §4.4). ")
    m.add("stall-5s",
          stall_note + "One camera's video sink stalls for 5 s after its 300th frame. In max-frame mode the "
          "image queue (max_frames items) never fills, so nothing else is affected: the stall is shorter than "
          "the queue capacity.",
          _rig(twelve), [{"op": "configure"}, _trial(1000), {"op": "close"}], config=_config(twelve),
          plan="§8 round 1; §4.4", heavy=True, deadline_s=180,
          harness={"sink_stall": [{"queue": "image", "serial": twelve[4], "after_items": 300, "seconds": 5.0}]},
          checks=["T0['rows'] == 1000", "all(v == 1000 for v in T0['decoded'].values())", "T0['model'] == 'pass'"])
    m.add("stall-5s-over-capacity",
          "Continuous with 100-frame segments, N = 12: one camera's video sink stalls for 5 s. Its image "
          "queue (100 items) fills, its grab thread blocks, the aligner stalls and the other eleven "
          "acquisition queues fill: the stall is longer than the queue capacity.",
          _rig(twelve), [{"op": "configure"}, _trial(100, stop_after_rows=700), {"op": "close"}],
          config=_config(twelve, "continuous", 100), plan="§4.4 (stall longer than the capacity)", heavy=True,
          deadline_s=180, rows={0: 700},
          harness={"sink_stall": [{"queue": "image", "serial": twelve[4], "after_items": 150, "seconds": 5.0}]},
          checks=["T0['rows'] >= 700", "T0['model'] == 'pass'"],
          recorded_checks=["max(T0['max_queue_depth'].values()) >= 99"])
    m.add("aligner-stall",
          stall_note + "The JSON sink stalls for 5 s after its 300th row. The JSON queue (max_frames items) "
          "never fills in max-frame mode.",
          _rig(twelve), [{"op": "configure"}, _trial(1000), {"op": "close"}], config=_config(twelve),
          plan="§8 round 1; §4.4", heavy=True, deadline_s=180,
          harness={"sink_stall": [{"queue": "json", "after_items": 300, "seconds": 5.0}]},
          checks=["T0['rows'] == 1000", "all(v == 1000 for v in T0['decoded'].values())", "T0['model'] == 'pass'"])
    m.add("aligner-stall-over-capacity",
          "Continuous with 100-frame segments, N = 12: the JSON sink stalls for 5 s. The JSON queue (100 "
          "items) fills, the aligner blocks on its put, and every acquisition queue fills behind it.",
          _rig(twelve), [{"op": "configure"}, _trial(100, stop_after_rows=700), {"op": "close"}],
          config=_config(twelve, "continuous", 100), plan="§4.4 (stall longer than the capacity)", heavy=True,
          deadline_s=180, rows={0: 700},
          harness={"sink_stall": [{"queue": "json", "after_items": 150, "seconds": 5.0}]},
          checks=["T0['rows'] >= 700", "T0['model'] == 'pass'"],
          recorded_checks=["max(T0['max_queue_depth'].values()) >= 99"])
    m.add("stall-5s-gap",
          "T12c: `stall-5s` with a 20-frame gap on the stalled camera inside the stall window (frames "
          "500-519): 20 placeholder items go through the stalled camera's image queue.",
          _rig(twelve, cams={twelve[4]: {"events": [{"kind": "drop", "frame": 500, "count": 20}]}}),
          [{"op": "configure"}, _trial(1000), {"op": "close"}], config=_config(twelve),
          plan="§8 queue pass (T12c)", heavy=True, deadline_s=180,
          harness={"sink_stall": [{"queue": "image", "serial": twelve[4], "after_items": 300, "seconds": 5.0}]},
          checks=["T0['rows'] == 1000", "T0['placeholders']['%s'] == 20" % twelve[4],
                  "T0['skip_events'][0]['gap_size'] == 20", "T0['model'] == 'pass'"])
    slow_events = [{"kind": "stall", "frame": f, "seconds": 0.2167} for f in range(2, 300)]
    m.add("continuous-slow-camera-60s",
          "T12b: continuous (1000-frame segments), 12 cameras at 30 fps, one of them delivering at 4 fps, "
          "stopped after 60 s. After ~38 s the eleven healthy acquisition queues are full (1000 items) and "
          "their grab threads block: the coupling the Rust production mode removes (DV26). The healthy "
          "cameras' videos run into a second segment for which no sidecar exists (K5).",
          _rig(twelve, rate_hz=30.0, cams={twelve[7]: {"events": slow_events}}),
          [{"op": "configure"}, _trial(1000, stop_after_s=60.0), {"op": "close"}],
          config=_config(twelve, "continuous", 1000), quirks=["K5"], plan="§8 queue pass (T12b)", heavy=True,
          deadline_s=150, rows={0: 200},
          checks=["T0['rows'] >= 200", "T0['model'] == 'pass'"],
          recorded_checks=["max(T0['max_queue_depth'].values()) >= 999",
                           # K5: the healthy cameras ran into a second segment that has no sidecar.
                           "len(T0['orphan_video_bases']) == 1"],
          rust_expect=_rust("DV26", ["K5"], "D27", {
              "outcome": "return",
              "parity_mode": "identical to the oracle (metadata capacity max_frames): E1-I equal, the same coupling",
              "production_mode": "no coupling: grab-thread blocked time = 0 and 0 drops on the 11 healthy "
                                 "cameras, their videos complete; queue_depths grows linearly and may exceed "
                                 "video_segment_len (metadata capacity 3600 s)"},
              notes=["Not hang-class: the oracle run completes; this file records the production-mode "
                     "expectation of T12b.", _NO_DEFERRED]))
    m.add("continuous-silent-camera-60s",
          "T12b + K45: continuous, 12 cameras at 30 fps, one silent from frame 30, Stop after 60 s. The "
          "eleven healthy acquisition queues fill after ~33 s and their grab threads block; the stop then "
          "never completes (stop_frame needs rows the silent camera cannot give).",
          _rig(twelve, rate_hz=30.0, cams={twelve[7]: {"events": [{"kind": "silent", "frame": 30}]}}),
          [{"op": "configure"}, _trial(1000, stop_after_s=60.0), {"op": "close"}],
          config=_config(twelve, "continuous", 1000), expect="hang", quirks=["K45"],
          plan="§8 queue pass (T12b)", heavy=True, deadline_s=75,
          checks=["outcome['function'] == 'start_acquisition'", "T0['rows'] == 29"],
          rust_expect=_rust("DV25", ["K45"], "D26", {
              "outcome": "return", "hang": False,
              "stop": "after stop_liveness_s (5 s) without a completed grab on the silent camera the aligner "
                      "sets cam_abort for that camera only and exits",
              "aborted_cameras": [twelve[7]],
              "sidecars": "written (29 rows + the stop rows the healthy cameras allow)", "records": "normal",
              "final_status": "Idle", "videos": "all finalized; healthy lanes decode total_acquired",
              "production_mode": "additionally no 33 s coupling before the stop (DV26, D27)"},
              notes=[_NO_DEFERRED]))

    # ---------------------------------------------------------------- stop liveness (queue pass, K45)
    silent = {b: {"events": [{"kind": "silent", "frame": 5}]}}
    dv25 = {"outcome": "return", "hang": False,
            "stop": "after stop_liveness_s (5 s) without a completed grab on the silent camera the aligner "
                    "sets cam_abort for that camera only, exits and drops its receivers",
            "aborted_cameras": [b], "sidecars": "written (the rows aligned before the camera went silent)",
            "records": "normal", "final_status": "Idle",
            "videos": "all finalized; the healthy lane decodes its total_acquired"}
    m.add("stop-silent-camera",
          "K45 (T4b), max-frame: one camera goes silent at frame 5, Stop arrives after 1 s. stop_frame = "
          "frame_counter + 10 needs ten more rows that need the silent camera: the trial never ends.",
          _rig(two, cams=silent), [{"op": "configure"}, _trial(400, stop_after_s=1.0), {"op": "close"}],
          config=_config(two), expect="hang", quirks=["K45"], plan="§8 queue pass (T4b)", deadline_s=10,
          checks=["outcome['function'] == 'start_acquisition'", "T0['rows'] == 4",
                  "'during' in T0 and T0['stop_fired']"],
          rust_expect=_rust("DV25", ["K45"], "D26", dv25, notes=[_NO_DEFERRED]))
    m.add("stop-silent-camera-continuous",
          "K45 (T4b), continuous: the same with 50-frame segments.",
          _rig(two, cams=silent), [{"op": "configure"}, _trial(50, stop_after_s=1.0), {"op": "close"}],
          config=_config(two, "continuous", 50), expect="hang", quirks=["K45"], plan="§8 queue pass (T4b)",
          deadline_s=10, checks=["outcome['function'] == 'start_acquisition'", "T0['rows'] == 4"],
          rust_expect=_rust("DV25", ["K45"], "D26", dv25, notes=[_NO_DEFERRED]))
    m.add("stop-silent-camera-level0",
          "K45 (T4b) at diagnostics_level 0: the hang does not depend on the diagnostics level, and no "
          "sync_timeout_event is recorded at level 0.",
          _rig(two, cams=silent),
          [{"op": "configure"}, _trial(400, stop_after_s=1.0, diagnostics_level=0), {"op": "close"}],
          config=_config(two), expect="hang", quirks=["K45"], plan="§8 queue pass (T4b, level 0)", deadline_s=10,
          checks=["outcome['function'] == 'start_acquisition'", "T0['rows'] == 4"],
          rust_expect=_rust("DV25", ["K45"], "D26", {
              **dv25, "stop": dv25["stop"] + "; the stop-wait timer is independent of diagnostics_level, and "
                                             "no sync_timeout_event is appended at level 0"},
              notes=[_NO_DEFERRED]))
    m.add("stop-silent-camera-grab-crash",
          "K45 (T4b) after a grab-thread crash: Release() raises on one camera's 5th frame (in the `finally` "
          "block, so nothing catches it); that grab thread dies without a None, and a later Stop never "
          "completes.",
          _rig(two), [{"op": "configure"}, _trial(400, stop_after_s=1.0), {"op": "close"}],
          config=_config(two), expect="hang", quirks=["K45"], plan="§8 queue pass (T4b, grab-thread panic)",
          deadline_s=10, harness={"release_raise": [{"serial": b, "at_release": 5}]},
          checks=["outcome['function'] == 'start_acquisition'", "T0['rows'] == 5"],
          rust_expect=_rust("DV25", ["K45"], "D26", {
              **dv25, "sidecars": "written (the rows aligned before the grab thread died)",
              "stop": "a panicked grab thread counts as a camera with no completed grab: after "
                      "stop_liveness_s the aligner aborts that camera only and exits"},
              notes=["Rust has no Release() that can raise; the Rust half injects a grab-thread panic (T4).",
                     _NO_DEFERRED]))
    m.add("stop-silent-after-others-finished",
          "K45 (T4b): max-frame, one camera goes silent at frame 8 of 12; the other finishes its 12 frames "
          "and exits without a None; then Stop. The aligner waits for the silent camera for ever.",
          _rig(two, cams={b: {"events": [{"kind": "silent", "frame": 8}]}}),
          [{"op": "configure"}, _trial(12, stop_after_s=1.0), {"op": "close"}],
          config=_config(two), expect="hang", quirks=["K45"],
          plan="§8 queue pass (silent after the others finished at max_frames)", deadline_s=10,
          checks=["outcome['function'] == 'start_acquisition'", "T0['rows'] == 7",
                  "T0['image_queue'] == {'%s': 12, '%s': 7}" % (a, b)],
          rust_expect=_rust("DV25", ["K45"], "D26", {
              **dv25, "sidecars": "written (7 rows + any rows the stop allows)",
              "videos": {a: "finalized, 12 frames", b: "finalized, 7 frames"}}, notes=[_NO_DEFERRED]))
    m.add("continuous-disconnect-stop",
          "DV2: continuous, one camera raises -1002 (handle still readable) at frame 9, then Stop after "
          "1.5 s. The aligner died on the None (K6/K46) and nobody reads stop_recording afterwards: the "
          "healthy camera's grab thread runs until its acquisition queue (50 items) is full and blocks.",
          _rig(two, cams={b: {"events": [{"kind": "error", "frame": 9, "error": "camera_dead", "times": -1}]}}),
          [{"op": "configure"}, _trial(50, stop_after_s=1.5), {"op": "close"}],
          config=_config(two, "continuous", 50), expect="hang", quirks=["K46", "K6"],
          plan="§8 queue pass (DV2)", deadline_s=10,
          checks=["outcome['function'] == 'start_acquisition'", "T0['rows'] == 8",
                  "diag == ['camera_disconnected']"],
          rust_expect=_rust("DV2", ["K6", "K46"], "D6", {
              "outcome": "return", "hang": False,
              "stop": "the stop handler finds aligner_exited set in continuous mode and performs "
                      "set_stop_frame(10) itself with the aligner's final frame_counter (8): stop_frame = 18; "
                      "the healthy grab thread stops at its own stop_frame (K5)",
              "sidecars": "written (8 rows)", "records": "normal", "final_status": "Idle",
              "videos": "all finalized; healthy cameras are never stopped early by the aligner's death"},
              notes=["A silent camera in this state would need DV25b, which is deferred (§14 X18); this "
                     "scenario has none.", _NO_DEFERRED]))
    m.add("k41-records",
          "K41 (T13): continuous with video_segment_len = 2. records_queue = Queue(max_frames) holds 2 "
          "records and is drained only at teardown, so the JSON writer blocks on the 3rd record, then the "
          "aligner on the JSON queue, then the grab thread. (At 1000-frame segments this is the 1001st "
          "record, ~9.55 h.) The scenario would need 1100 segments; O stops after 3.",
          _rig(_serials(1), cams={_serials(1)[0]: {"frame_rate": 1.0}}),
          [{"op": "configure"}, _trial(2), {"op": "close"}],
          config=_config(_serials(1), "continuous", 2), expect="hang", quirks=["K41"],
          plan="§8 queue pass (T13)", deadline_s=10,
          checks=["outcome['function'] == 'start_acquisition'", "'write_metadata' in thread_names",
                  "thread_functions.get('write_metadata') == 'write_metadata_queue'", "T0['n_sidecars'] == 3"],
          rust_expect=_rust("DV23", ["K41"], "D6", {
              "outcome": "return (when stopped)", "hang": False,
              "records": "kept in an unbounded Vec: 1100 two-frame segments complete; no byte change for "
                         "runs under 1000 continuous segments",
              "run": "continuous, video_segment_len = 2, 1100 segments, then stop: sidecars and records for "
                     "every segment"},
              notes=["The arena size C is computed from the memory budget, not from the segment length (Q32).",
                     _NO_DEFERRED]))

    # ---------------------------------------------------------------- I/O failures (round 2, DV19)
    dv19_sidecar = {
        "outcome": "return, then trial_failed", "hang": False,
        "sidecar_writer": "stops at the first error; no further sidecars; teardown does not hang",
        "records": "the records completed before the error (none here)", "final_status": "Idle",
        "videos": "finalized, decoded = total_acquired",
        "rows_inserted": "rows already recorded are inserted"}
    for errno_name, exc_type, text in (("ENOSPC", "OSError", "[Errno 28] No space left on device"),
                                       ("ENOENT", "FileNotFoundError", "[Errno 2] No such file or directory")):
        m.add(f"sidecar-io-failure-{errno_name.lower()}",
              f"DV19: open() of the sidecar raises OSError({errno_name}). The JSON writer thread dies without "
              "task_done() and json_queue.join() hangs with the status stuck at Recording. The videos are "
              "complete.",
              _rig(two), [{"op": "configure"}, _trial(8), {"op": "close"}], config=_config(two), expect="hang",
              plan="§8 round 2; DV19", deadline_s=8,
              faults=[{"path_suffix": ".json", "errno": errno_name}],
              checks=["outcome['function'] == 'start_acquisition'", "statuses[-1] == 'Recording'",
                      "T0['n_sidecars'] == 0", "T0['decoded'] == {'%s': 8, '%s': 8}" % (a, b)],
              rust_expect=_rust("DV19", [], "D16", {
                  **dv19_sidecar,
                  "trial_failed": {"exception_type": exc_type,
                                   "message": "Recording failed: %s: '<recording base>.json'" % text}},
                  notes=["D16 is pending; the council recommends the liveness fix + trial_failed encoded here.",
                         _NO_DEFERRED]))
    m.add("video-io-failure-enoent-dir",
          "DV19: the recording directory does not exist. cv2.VideoWriter fails silently for every camera "
          "(no video, no signal), and the sidecar open() raises FileNotFoundError, so json_queue.join() "
          "hangs. (Root ignores permission bits, so EACCES cannot be reproduced on the Python side.)",
          _rig(two), [{"op": "configure"}, _trial(8, recording_dir="missing/dir"), {"op": "close"}],
          config=_config(two), expect="hang", plan="§8 round 2; DV19", deadline_s=8,
          checks=["outcome['function'] == 'start_acquisition'", "T0['n_sidecars'] == 0", "T0['n_videos'] == 0",
                  "T0['image_queue'] == {'%s': 8, '%s': 8}" % (a, b)],
          model={"skip": "DV19: O's cv2.VideoWriter silently writes nothing into a missing directory"},
          rust_expect=_rust("DV19", [], "D16", {
              "outcome": "return, then trial_failed", "hang": False,
              "video": "the open error (ENOENT) stops encoding for each camera for the rest of the trial; grab "
                       "threads keep feeding the aligner; error to stderr and metrics; no WS envelope, no "
                       "status change",
              "sidecar_writer": "stops at the first error; teardown does not hang",
              "trial_failed": {"exception_type": "FileNotFoundError",
                               "message": "Recording failed: [Errno 2] No such file or directory: "
                                          "'<recording base>.json'"},
              "records": [], "final_status": "Idle"},
              notes=["D16 is pending (sidecar part); the video part is parity.", _NO_DEFERRED]))
    m.add("video-io-failure-one-camera",
          "DV19, video only: one camera's video path cannot be opened (a directory already has its name). "
          "cv2.VideoWriter fails silently; the trial completes, the sidecar and the records are written, "
          "and that camera has no video. No API signal.",
          _rig(two), [{"op": "configure"}, _trial(8), {"op": "close"}], config=_config(two),
          plan="§8 round 2; DV19", harness={"precreate": [{"path": "rec/trial0_20260101_120000.%s.mp4" % b}]},
          checks=["T0['rows'] == 8", "T0['n_sidecars'] == 1", "T0['decoded'].get('%s', 0) == 0" % b,
                  "T0['decoded']['%s'] == 8" % a, "diag == []", "statuses[-2:] == ['Recording', 'Idle']"],
          model={"skip": "DV19: O's cv2.VideoWriter silently fails to open one camera's file",
                 "serials": [b]},
          rust_expect=_rust("DV19 (video: parity)", [], "D16", {
              "outcome": "return",
              "video": "the open error stops encoding for that camera only; its grab thread keeps grabbing "
                       "and feeding the aligner; no WS envelope and no status change (Python sends none)",
              "sidecars": "written, identical rows", "records": "normal", "final_status": "Idle",
              "frame_count_model": "MCT_SINK_DROPPED / run log account for that camera's frames"},
              notes=["Rust injects the failure through IoFaults (ENOENT, EACCES, ENOSPC, ENOTDIR).",
                     _NO_DEFERRED], provisional=False))

    # ---------------------------------------------------------------- stale stop, preview, validate_sync
    m.add("stale-stop",
          "K31 regression (fixed in O and Rust): stop_acquisition() while idle, then a 1000-frame trial. The "
          "trial is not cut short: 1000 rows.",
          _rig(two, mode="unpaced"), [{"op": "configure"}, {"op": "stop"}, _trial(1000), {"op": "close"}],
          config=_config(two), quirks=["K31"], plan="§8 round 1 / round 3", deadline_s=120,
          checks=["T0['rows'] == 1000", "T0['decoded'] == {'%s': 1000, '%s': 1000}" % (a, b),
                  "T0['model'] == 'pass'", "outcome['kind'] == 'return'"])
    m.add("preview",
          "A preview trial (no recording): the preview callback gets every row's frames in camera order, "
          "then None at the end.",
          _rig(two), [{"op": "configure"}, _trial(10, record=False, preview=True), {"op": "close"}],
          config=_config(two), plan="§8 preview",
          checks=["T0['rows'] == 10", "T0['preview_calls'] == 11", "T0['preview_last_is_none']",
                  "T0['n_sidecars'] == 0", "T0['records'] == []"])
    m.add("all-placeholder-row-preview",
          "K34: recording with a preview while both cameras drop the same two frames: those rows hold only "
          "placeholders, so the preview callback is called with an empty list.",
          _rig(two, cams={s: {"events": [{"kind": "drop", "frame": 5, "count": 2}]} for s in two}),
          [{"op": "configure"}, _trial(12, preview=True), {"op": "close"}], config=_config(two),
          quirks=["K34"], plan="§8 round 1; K34",
          checks=["T0['preview_empty'] == 2", "T0['rows'] == 12", "T0['model'] == 'pass'"])
    m.add("validate-sync",
          "validate_sync(n_frames=20) on a max-frame config: a 20-row burst without files; passed.",
          _rig(two), [{"op": "configure"}, {"op": "validate_sync", "n_frames": 20}, {"op": "close"}],
          config=_config(two), plan="§8 validate_sync",
          checks=["steps[1]['returned']['passed'] is True", "T0['rows'] == 20", "T0['recording'] is False"])
    m.add("validate-sync-alerts",
          "validate_sync with a 6 ms camera offset against a 5 ms threshold: not passed, 20 alert rows.",
          _rig(two, cams={a: {"timestamp_offset_ns": 0}, b: {"timestamp_offset_ns": 6000000}}),
          [{"op": "configure"}, {"op": "validate_sync", "n_frames": 20}, {"op": "close"}],
          config=_config(two), plan="§8 validate_sync",
          checks=["steps[1]['returned']['passed'] is False",
                  "steps[1]['returned']['timespread_alert_count'] == 20",
                  "steps[1]['returned']['max_timespread_ms'] == 6.0"])
    m.add("validate-sync-continuous",
          "DV4: validate_sync(n_frames=20) on a continuous config does not stop at n_frames; it runs until "
          "the operator presses Stop (here after 35 rows).",
          _rig(two), [{"op": "configure"}, {"op": "validate_sync", "n_frames": 20}, {"op": "close"}],
          config=_config(two, "continuous", 50), plan="§8 validate_sync (continuous, DV4)",
          harness={"during": {"1": [{"after_rows": 35, "op": "stop"}]}}, rows={0: 35},
          checks=["T0['rows'] >= 35", "steps[1]['returned']['n_frames'] == 20"],
          rust_expect=_rust("DV4 (default: replicate)", [], "D6", {
              "outcome": "return", "behaviour": "no cap at n_frames in continuous mode; ends on Stop, as O does"},
              notes=["Option DV4-cap (stop at n_frames) is adopted only if James approves it.", _NO_DEFERRED]))

    # ---------------------------------------------------------------- configure variants
    m.add("noconfig-2cam", "No config file: configure_cameras(num_cams=2); cameras are opened by index.",
          _rig(two), [{"op": "configure"}, _trial(6), {"op": "close"}], num_cams=2, plan="§8 no-config",
          checks=["T0['rows'] == 6", "T0['model'] == 'pass'"])
    m.add("ieee1588-initially-off",
          "GevIEEE1588 is off on one camera: status Synchronizing, IEEE1588 enabled on every camera, the "
          "10 s PTP wait (shortened here; the requested duration is recorded).",
          _rig(two, cams={b: {"nodes": {"GevIEEE1588": False}}}),
          [{"op": "configure"}, _trial(6), {"op": "close"}], config=_config(two),
          plan="§8 GevIEEE1588 initially off",
          checks=["'Synchronizing' in statuses", "steps[0]['waits_requested_s'] == [10]", "T0['rows'] == 6"])
    m.add("configure-no-trigger", "configure_cameras(trigger=False): no action keys and no trigger setup.",
          _rig(two), [{"op": "configure", "trigger": False}, {"op": "camera_status"}, {"op": "close"}],
          config=_config(two), plan="B-6 … B-14", checks=["ops.get('ActionCommand', 0) == 0"])
    m.add("bad-pixel-format",
          "A camera in BayerRG16: configure_cameras asserts 'Unrecognized pixel format(s)' after "
          "synchronising, leaving the status at Synchronized (never Idle).",
          _rig(two, cams={b: {"pixel_format": "BayerRG16"}}),
          [{"op": "configure", "continue_on_error": True}, {"op": "close", "continue_on_error": True}],
          config=_config(two), expect="raise", plan="§8 bad pixel format",
          checks=["outcome['exception']['type'] == 'AssertionError'", "statuses[-1] == 'Synchronized'"])
    three_pf = ["24000001", "24000002", "24000003"]
    m.add("pixel-formats",
          "B-50: BayerRG8, BayerBG8 and Mono8 cameras in one trial (Mono8 is written with isColor=False).",
          _rig(three_pf, cams={three_pf[1]: {"pixel_format": "BayerBG8"}, three_pf[2]: {"pixel_format": "Mono8"}}),
          [{"op": "configure"}, {"op": "camera_status"}, _trial(8), {"op": "close"}], config=_config(three_pf),
          plan="B-50", checks=["T0['rows'] == 8", "all(v == 8 for v in T0['decoded'].values())",
                               "T0['model'] == 'pass'"])
    sort_serials = ["9000001", "24000002", "100"]
    m.add("serial-string-sort",
          "K15: cameras are sorted by DeviceSerialNumber as strings: '100' < '24000002' < '9000001'.",
          _rig(sort_serials, rotate=False), [{"op": "configure"}, _trial(6), {"op": "close"}],
          config=_config(sort_serials), quirks=["K15"], plan="K15",
          checks=["T0['cam_serials'] == ['100', '24000002', '9000001']", "T0['rows'] == 6"])
    three = _serials(3)
    m.add("excluded-serial",
          "K16: an excluded serial is removed from camera-info before hashing; the hash equals that of the "
          "same config without the camera (`excluded-serial-baseline`).",
          _rig(three), [{"op": "configure", "excluded_serials": [three[2]]}, _trial(6), {"op": "close"}],
          config=_config(three), quirks=["K16"], plan="K16",
          checks=["T0['cam_serials'] == %r" % three[:2], "T0['rows'] == 6"])
    m.add("excluded-serial-baseline",
          "K16 baseline: the config of `excluded-serial` without the excluded camera.",
          _rig(three), [{"op": "configure"}, _trial(6), {"op": "close"}],
          config=_config(three[:2]), quirks=["K16"], plan="K16",
          checks=["T0['cam_serials'] == %r" % three[:2]])
    m.add("config-hash-salt",
          "A config-hash salt set before configure, and changed by set_salt between two trials: the two "
          "sidecars carry different camera_config_hash values, both different from the unsalted hash.",
          _rig(two), [{"op": "configure"}, _trial(4), {"op": "set_salt", "salt": "second-salt"},
                      _trial(4, recording_name="trial1_20260101_120100"), {"op": "close"}],
          config=_config(two), salt="first-salt", plan="§8 salt; §7.4",
          checks=["trials[0]['config_hash'] != trials[1]['config_hash']"])
    m.add("non-ascii-meta-info",
          "Non-ASCII meta_info and camera_info strings are written through json.dump (ensure_ascii).",
          _rig(two), [{"op": "configure"}, _trial(4), {"op": "close"}],
          config=_config(two, note="caméra — 測試 ✓", camera_info={a: {"lens_info": "Ünïcode ½\""}}),
          plan="Appendix A", checks=["T0['rows'] == 4"])
    m.add("serial-nul-high-bytes",
          "SerialOn with serial chunks containing NUL bytes and bytes >= 0x80, and one chunk that is not "
          "5 bytes long (ignored: frame_count -1, serial_msg []).",
          _rig(two, cams={a: {"serial_data": "counter7"},
                          b: {"serial_data": "counter7",
                              "events": [{"kind": "serial_data", "frame": 3, "hex": "0081ff7f00"},
                                         {"kind": "serial_data", "frame": 5, "hex": "ffffffffff"},
                                         {"kind": "serial_data", "frame": 7, "hex": "0000000000"},
                                         {"kind": "serial_data", "frame": 9, "hex": "414243"}]}}),
          [{"op": "configure"}, _trial(12), {"op": "close"}],
          config=_config(two, chunk_data=["FrameID", "SerialData"], line3="SerialOn"),
          plan="§8 SerialOn with NUL bytes and bytes >= 0x80", checks=["T0['rows'] == 12"])
    m.add("k28-serial-on-without-chunk",
          "K28: line3 = SerialOn without chunk_data: the aligner raises KeyError('frame_count') on its "
          "first row and dies silently. Not recording, so the trial returns with zero rows.",
          _rig(two), [{"op": "configure"}, _trial(8, record=False), {"op": "close"}],
          config=_config(two, line3="SerialOn"), quirks=["K28"], plan="K28",
          checks=["T0['rows'] == 1", "T0['records'] == []"])
    m.add("k28-serial-on-without-chunk-recording",
          "K28 + K37: the same while recording: the aligner dies before any row reaches the JSON queue, so "
          "the JSON writer has zero rows and json_queue.join() hangs.",
          _rig(two), [{"op": "configure"}, _trial(8), {"op": "close"}],
          config=_config(two, line3="SerialOn"), expect="hang", quirks=["K28", "K37"], plan="K28; DV1",
          deadline_s=8, checks=["outcome['function'] == 'start_acquisition'", "T0['n_sidecars'] == 0"],
          rust_expect=_rust("DV1", ["K28", "K37"], "D6", {
              "outcome": "return", "hang": False, "sidecars": "none", "records": [], "final_status": "Idle",
              "videos": "finalized, decoded = total_acquired",
              "aligner": "ends with the same error class on its first row (K28: KeyError 'frame_count')"},
              notes=[_NO_DEFERRED]))
    m.add("k28-no-interface-match",
          "K28: the config names only serials no interface has: select_interface matches nothing and "
          "configure_cameras raises TypeError.",
          _rig(two), [{"op": "configure", "continue_on_error": True}, {"op": "close", "continue_on_error": True}],
          config=_config(["24999998", "24999999"]), expect="raise", quirks=["K28"], plan="K28",
          checks=["outcome['exception']['type'] == 'TypeError'", "statuses[-1] == 'Configuring'"])
    m.add("config-missing-serial",
          "The config names one camera that is present and one that is not: select_interface prints the "
          "missing id and continues with the camera it found.",
          _rig(two), [{"op": "configure"}, {"op": "camera_status"}, _trial(4), {"op": "close"}],
          config=_config([a, "24999999"]), plan="B-6 … B-14 (select_interface)",
          checks=["T0['cam_serials'] == ['%s']" % a, "T0['rows'] == 4"])
    m.add("k28-string-yaml-keys",
          "K28: camera-info keys that are YAML strings: init_camera's camera_info[int(serial)] raises "
          "KeyError (the flip_image lookup). One camera on purpose: with several, init runs in a pool and "
          "executor.map cancels the futures that have not started when the first one raises, so how far "
          "the other cameras' init got is interleaving-dependent.",
          _rig([a]), [{"op": "configure", "continue_on_error": True}, {"op": "close", "continue_on_error": True}],
          config_file="configs/k28_string_keys.yaml", expect="raise", quirks=["K28"], plan="K28",
          checks=["outcome['exception']['type'] == 'KeyError'", "statuses[-1] == 'Configuring'"])

    # The configure matrix (plan §8): pairwise covering array over the seven factors.
    factors = {
        "line0": ["Off", "ArduinoTrigger", "Bogus0"],
        "line2": ["3V3_Enable", "Off", "Bogus2"],
        "line3": ["SerialOn", "Off", "Bogus3"],
        "chunk": [[], ["FrameID", "SerialData"]],
        "flip": [False, True],
        "fps": [30, 60],
        "excluded": [False, True],
    }
    for number, row in enumerate(_pairwise(factors), 1):
        info = {three[0]: {"flip_image": True}} if row["flip"] else {}
        step = {"op": "configure"}
        if row["excluded"]:
            step["excluded_serials"] = [three[1]]
        text = ", ".join(f"{k}={row[k]}" for k in factors)
        m.add(f"configure-matrix-{number:02d}",
              f"Configure matrix (pairwise over line0 × line2 × line3 × chunk × flip × fps × excluded): {text}. "
              "Configure, camera status, close; the node-op sub-logs are the golden.",
              _rig(three), [step, {"op": "camera_status"}, {"op": "close"}],
              config=_config(three, chunk_data=row["chunk"], line0=row["line0"], line2=row["line2"],
                             line3=row["line3"], frame_rate=row["fps"], camera_info=info),
              plan="§8 configure matrix",
              checks=["statuses[-1] == 'Idle'", "len(steps[1]['returned']) == %d" % (2 if row["excluded"] else 3),
                      "steps[1]['returned'][0]['BinningHorizontal'] == %d" % (2 if row["fps"] == 60 else 1)])

    # ---------------------------------------------------------------- maintenance and discovery
    m.add("restore-defaults",
          "restore_camera_defaults(serial): UserSetSelector = Default, UserSetLoad, UserSetDefault = Default, "
          "through explicit node pointers; then a trial still works.",
          _rig(two), [{"op": "configure"}, {"op": "restore_defaults", "serial": b}, {"op": "camera_status"},
                      {"op": "close"}], config=_config(two), plan="§8 maintenance",
          checks=["ops.get('exec', 0) >= 1", "ops.get('write_int', 0) >= 1"])
    m.add("restore-defaults-unknown-serial",
          "restore_camera_defaults for a serial that is not configured raises ValueError.",
          _rig(three), [{"op": "configure"}, {"op": "restore_defaults", "serial": three[2], "continue_on_error": True},
                        {"op": "close"}], config=_config(three[:2]), expect="raise", plan="§8 maintenance",
          checks=["outcome['exception']['type'] == 'ValueError'"])
    m.add("reset-cameras",
          "K25 (engine half): reset_cameras() resets EVERY camera Spinnaker can see, here three, although "
          "the config names two; the 15 s wait is shortened and its requested duration recorded.",
          _rig(three), [{"op": "configure"}, {"op": "reset_cameras"}, {"op": "close", "continue_on_error": True}],
          config=_config(three[:2]), plan="§8 maintenance: reset (scoped); K25",
          checks=["steps[1]['waits_requested_s'][-1] == 15", "reset_serials == %r" % three],
          rust_expect=_rust("DV21", ["K25"], "D10", {
              "reset_scope=all": "identical to the oracle: every visible camera is reset",
              "reset_scope=auto": "only the two configured serials are reset; a stderr line lists the skipped "
                                  "serial; API response and WS sequence unchanged"},
              notes=["Not hang-class. D10 (default scope on shared segments) is pending.", _NO_DEFERRED]))
    m.add("force-ip-auto",
          "force_camera_ip(mac) without an address: the subnet comes from $NETWORK_INTERFACE (here `lo`, "
          "127.0.0.0/8, set by the harness), the first free address at or above .240 is chosen, and the "
          "camera is verified on-subnet afterwards.",
          _rig(two), [{"op": "force_ip", "mac": "00:11:1c:00:00:01"}, {"op": "close", "continue_on_error": True}],
          config=_config(two), plan="§8 maintenance: force_ip (auto)", harness={"env": {"NETWORK_INTERFACE": "lo"}},
          checks=["steps[0].get('returned') is not None"])
    m.add("force-ip-auto-no-interface",
          "force_camera_ip(mac) without an address and without $NETWORK_INTERFACE raises RuntimeError.",
          _rig(two), [{"op": "force_ip", "mac": "00:11:1c:00:00:01", "continue_on_error": True},
                      {"op": "close", "continue_on_error": True}],
          config=_config(two), expect="raise", plan="§8 maintenance: force_ip (auto)",
          harness={"env": {"NETWORK_INTERFACE": ""}},
          checks=["outcome['exception']['type'] == 'RuntimeError'"])
    m.add("force-ip-override",
          "force_camera_ip(mac, ip, mask, gateway) with explicit values.",
          _rig(two), [{"op": "force_ip", "mac": "00:11:1c:00:00:01", "ip": "192.168.1.77",
                       "mask": "255.255.255.0", "gateway": "0.0.0.0"},
                      {"op": "close", "continue_on_error": True}],
          config=_config(two), plan="§8 maintenance: force_ip (override)",
          checks=["steps[0].get('returned') is not None"])
    m.add("camera-removed-between-enumerations",
          "Round 2: a camera removed after configure stays in a non-updating enumeration and is absent from "
          "the next updating GetCameras(); discover events carry the flags used (PySpin defaults: both true).",
          _rig(two), [{"op": "configure"}, {"op": "enumerate", "update_interfaces": False, "update_cameras": False},
                      {"op": "remove_camera", "serial": b},
                      {"op": "enumerate", "update_interfaces": False, "update_cameras": False},
                      {"op": "enumerate"}, {"op": "camera_status"}, {"op": "close"}],
          config=_config(two), plan="§8 round 2",
          checks=["sorted(steps[3]['returned']['serials']) == %r" % two, "steps[4]['returned']['serials'] == ['%s']" % a,
                  "[c['SerialNumber'] for c in steps[5]['returned']] == ['%s']" % a])
    m.add("health-poll-while-busy",
          "Round 2: get_camera_status() called concurrently in the middle of a trial (a health poll while "
          "BUSY): it reads through the configured handles only; there are zero discovery events during the "
          "trial.",
          _rig(two, rate_hz=30.0),
          [{"op": "configure"}, _trial(40, during=[{"after_rows": 5, "op": "camera_status"}]), {"op": "close"}],
          config=_config(two), plan="§8 round 2",
          checks=["T0['discover_ops'] == 0", "T0['rows'] == 40", "len(T0['during_results']) == 1"])
    m.add("drop-log-transplant",
          "T7 (Python half): a recorder drop log replayed through the oracle as camera drops. The committed "
          "log is a representative one (a 15-frame refusal run on one lane, a 2-frame one on another); "
          "`gen_engine.py transplant --drop-log` replays the log a Rust production run actually produced.",
          _rig(four, cams={four[1]: {"events": [{"kind": "drop", "frame": 30, "count": 15}]},
                           four[2]: {"events": [{"kind": "drop", "frame": 60, "count": 2}]}}),
          [{"op": "configure"}, _trial(100), {"op": "close"}], config=_config(four),
          plan="§8 queue pass (T7)",
          checks=["T0['rows'] == 100", "T0['placeholders'] == {'%s': 0, '%s': 15, '%s': 2, '%s': 0}" % tuple(four),
                  "len(T0['skip_events']) == 2", "T0['model'] == 'pass'"])
    return m


#: Extra files of fixtures/scenarios/ (name -> text).
EXTRA_SCENARIO_FILES = {
    "configs/k28_string_keys.yaml": (
        "# K28: camera-info keys are YAML *strings*; init_camera looks them up with int(serial).\n"
        "meta-info: {setup: synthetic, note: K28 string keys}\n"
        "acquisition-type: max_frames\n"
        "acquisition-settings: {exposure_time: 15000, frame_rate: 30, chunk_data: [], video_segment_len: 0}\n"
        "gpio-settings: {line0: 'Off', line2: 'Off', line3: 'Off'}\n"
        "camera-info:\n"
        "  '24000001': {lens_info: synthetic}\n"),
}

#: Cross-scenario equalities checked by ``verify`` (fact paths: scenario, expression).
CROSS_CHECKS = [
    ("K16: excluding a serial hashes like the config without it",
     ("excluded-serial", "trials[0]['config_hash']"), ("excluded-serial-baseline", "trials[0]['config_hash']")),
    ("level 0 and level 1 see the same frames",
     ("diagnostics-level-0", "trials[0]['skip_events']"), ("diagnostics-level-1", "trials[0]['skip_events']")),
]

SCENARIO_HEADER = ("# Generated by `rust_acquisition/oracle/gen_engine.py scenarios --write` from the definitions in\n"
                   "# that file; edit them there. Schema: `python3 rust_acquisition/oracle/scenario_schema.py --doc`.\n")


# ======================================================================================
# Scenario files
# ======================================================================================


def _yaml():
    import yaml

    return yaml


def _yaml_dump(document) -> str:
    yaml = _yaml()

    class Dumper(yaml.SafeDumper):
        def ignore_aliases(self, data):  # shared sub-objects are written out, never as &anchors
            return True

    return yaml.dump(document, Dumper=Dumper, sort_keys=False, allow_unicode=True, width=110)


def scenario_file_text(scenario: dict) -> str:
    return SCENARIO_HEADER + _yaml_dump(scenario)


def index_document(matrix: _Matrix) -> dict:
    cases: dict = {}
    for quirk in ENGINE_QUIRKS:
        cases[quirk] = [name for name, entry in matrix.index.items() if quirk in entry["quirks"]]
    return {
        "schema": "mct-engine-scenario-index",
        "version": 1,
        "quirk_cases": cases,
        "quirks_without_engine_case": QUIRKS_ELSEWHERE,
        "matrix_entries_without_oracle_scenario": NOT_ENGINE_SCENARIOS,
        "cross_checks": [{"what": what, "left": list(left), "right": list(right)}
                         for what, left, right in CROSS_CHECKS],
        "scenarios": matrix.index,
    }


def index_text(matrix: _Matrix) -> str:
    header = ("# Generated by `rust_acquisition/oracle/gen_engine.py scenarios --write`; edit the definitions there.\n"
              "# Per scenario: the expected oracle outcome class, the quirks it is the named case of, the checks\n"
              "# evaluated on the golden's summary.json (`checks`: also on every rerun; `recorded_checks`: E1-R\n"
              "# properties of the committed recording only), the E1-I row limit of stop-raced trials (`rows`),\n"
              "# harness extensions, and the Rust expectation written to rust_expect.json.\n")
    return header + _yaml_dump(index_document(matrix))


def expected_scenario_files(matrix: _Matrix) -> dict:
    files = {f"{name}.yaml": scenario_file_text(s) for name, s in matrix.scenarios.items()}
    files["INDEX.yaml"] = index_text(matrix)
    files.update(EXTRA_SCENARIO_FILES)
    return files


def cmd_scenarios(args) -> int:
    from rust_acquisition.oracle import scenario_schema

    matrix = define()
    problems = []
    for name, scenario in matrix.scenarios.items():
        doc = dict(scenario)
        for error in scenario_schema.validate_scenario(doc):
            problems.append(f"{name}: {error}")
    missing = [q for q in ENGINE_QUIRKS if not any(q in e["quirks"] for e in matrix.index.values())]
    if missing:
        problems.append(f"quirks without a named case: {missing}")
    for name, entry in matrix.index.items():
        if entry["expect"] == "hang" and "rust_expect" not in entry:
            problems.append(f"{name}: hang-class scenario without a rust_expect")
    if problems:
        print("\n".join(problems))
        return 1
    files = expected_scenario_files(matrix)
    if args.write:
        os.makedirs(os.path.join(SCENARIO_DIR, "configs"), exist_ok=True)
        for rel, text in files.items():
            path = os.path.join(SCENARIO_DIR, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        stale = [n for n in os.listdir(SCENARIO_DIR)
                 if n.endswith(".yaml") and n not in files]
        for name in stale:
            os.remove(os.path.join(SCENARIO_DIR, name))
        print(f"wrote {len(files)} files to {os.path.relpath(SCENARIO_DIR, REPO_ROOT)}"
              + (f"; removed {stale}" if stale else ""))
        return 0
    bad = scenario_files_problems(files)
    print("\n".join(bad) if bad else f"ok: {len(files)} scenario files match the definitions")
    return 1 if bad else 0


def scenario_files_problems(files: dict) -> list:
    bad = []
    for rel, text in files.items():
        path = os.path.join(SCENARIO_DIR, rel)
        if not os.path.isfile(path):
            bad.append(f"missing: fixtures/scenarios/{rel}")
        elif open(path, encoding="utf-8").read() != text:
            bad.append(f"differs from the definition: fixtures/scenarios/{rel}")
    for name in sorted(os.listdir(SCENARIO_DIR)) if os.path.isdir(SCENARIO_DIR) else []:
        if name.endswith(".yaml") and name not in files:
            bad.append(f"not in the definitions: fixtures/scenarios/{name}")
    return bad


def load_index() -> dict:
    with open(INDEX_PATH, "r", encoding="utf-8") as f:
        return _yaml().safe_load(f)


def load_scenario(name: str) -> dict:
    """Load ``fixtures/scenarios/<name>.yaml`` (what actually runs, and what Rust reads)."""
    from rust_acquisition.oracle import scenario_runner

    path = os.path.join(SCENARIO_DIR, f"{name}.yaml")
    if not os.path.isfile(path):
        raise SystemExit(f"gen_engine: no scenario file {path}; run `gen_engine.py scenarios --write`")
    return scenario_runner.load_scenario_arg(path)


# ======================================================================================
# Child process: WP02's child plus the harness extensions
# ======================================================================================

def _expected_tracing_put() -> str:
    """Source of ``TracingQueue._put`` (WP02) that the ``acq_put_raise`` hook re-states; checked at install."""
    return ("    def _put(self, item) -> None:\n"
            "        super()._put(item)\n"
            "        trace = self._trace()\n"
            "        if trace is not None:\n"
            "            # _put <- Queue.put <- the recorder\n"
            "            trace.on_put(self, item, sys._getframe(2).f_lineno)\n")


def child_main(out_dir: str, oracle_dir: str) -> int:
    import rust_acquisition.oracle.guards  # noqa: F401  (plan §9.0: before anything else)
    from rust_acquisition.oracle import scenario_runner as sr

    harness = {}
    if os.path.isfile(out_dir + HARNESS_SUFFIX):
        with open(out_dir + HARNESS_SUFFIX, "r", encoding="utf-8") as f:
            harness = json.load(f)
    for key, value in harness.get("env", {}).items():
        if value == "":
            os.environ.pop(key, None)
        else:
            os.environ[key] = value

    class HarnessChild(sr._Child):
        """WP02's scenario child with the WP05 harness extensions (module docstring)."""

        def setup(self) -> None:
            super().setup()
            for item in harness.get("precreate", []):
                os.makedirs(os.path.join(self.out_dir, item["path"]))
            self._counts: dict = {}
            self._count_lock = threading.Lock()
            if harness.get("sink_stall"):
                self._install_sink_stall(harness["sink_stall"])
            if harness.get("acq_put_raise"):
                self._install_acq_put_raise(harness["acq_put_raise"])
            if harness.get("release_raise"):
                self._install_release_raise(harness["release_raise"])

        def _count(self, key) -> int:
            with self._count_lock:
                self._counts[key] = self._counts.get(key, 0) + 1
                return self._counts[key]

        def _trial_index(self):
            trial = self.current_trial
            return None if trial is None else trial["trial"]

        def _install_sink_stall(self, stalls: list) -> None:
            """The consumer of a queue sleeps after finishing its N-th item (outside every lock)."""
            child = self
            cls = self.tracing_queue.TracingQueue
            original = cls.task_done

            def task_done(queue):
                trace = child.hub.current
                if trace is not None:
                    role, serial = queue.role(trace)
                    for index, stall in enumerate(stalls):
                        if stall["queue"] != role or stall.get("serial", serial) != serial:
                            continue
                        if stall.get("trial", 0) != child._trial_index():
                            continue
                        if child._count(("stall", index)) == int(stall["after_items"]):
                            time.sleep(float(stall["seconds"]))
                return original(queue)

            cls.task_done = task_done

        def _install_acq_put_raise(self, raises: list) -> None:
            """The N-th acquisition-queue put of a real frame raises, after the image put."""
            import inspect
            from queue import Queue

            child = self
            cls = self.tracing_queue.TracingQueue
            if inspect.getsource(cls._put) != _expected_tracing_put():
                raise RuntimeError("TracingQueue._put changed; update gen_engine's acq_put_raise hook")

            def _put(queue, item) -> None:  # TracingQueue._put with the injection in front
                trace = queue._trace()
                if trace is not None and item is not None and not item.get("skipped", False):
                    role, serial = queue.role(trace)
                    if role == "acq":
                        for index, spec in enumerate(raises):
                            if spec["serial"] == serial and spec.get("trial", 0) == child._trial_index() \
                                    and child._count(("put", index)) == int(spec["at_put"]):
                                raise RuntimeError("injected by the scenario harness: acquisition put failed")
                Queue._put(queue, item)
                if trace is not None:
                    # _put <- Queue.put <- the recorder
                    trace.on_put(queue, item, sys._getframe(2).f_lineno)

            cls._put = _put

        def _install_release_raise(self, raises: list) -> None:
            """The N-th Release() of a camera releases the image and then raises (grab-thread crash)."""
            child = self
            cls = self.fake.ImagePtr
            original = cls.Release

            def Release(image) -> None:  # noqa: N802 - PySpin's name
                original(image)
                serial = str(image._camera.spec["serial"])
                for index, spec in enumerate(raises):
                    if spec["serial"] == serial and child._count(("release", index)) == int(spec["at_release"]):
                        raise RuntimeError("injected by the scenario harness: Release failed")

            cls.Release = Release

        def _begin_trial(self, step, record, recording):
            extra = harness.get("during", {}).get(str(record["step"]))
            if extra:
                step = dict(step)
                step["during"] = list(step.get("during", [])) + list(extra)
            return super()._begin_trial(step, record, recording)

        def hang(self, site: str, reason: str) -> None:
            # Finalise the trace of the trial that is still running, so hang-class goldens have one.
            trial = self.current_trial
            if trial is not None and "trace" in trial:
                try:
                    self._end_trial(trial)
                    trial["ended_by"] = "deadline"
                except Exception as exc:  # noqa: BLE001
                    trial["trace_error"] = f"{type(exc).__name__}: {exc}"
            super().hang(site, reason)

    sr._Child = HarnessChild
    return sr.child_main(out_dir, oracle_dir)


# ======================================================================================
# Running a scenario and building its fixture
# ======================================================================================


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return sha256_bytes(f.read())


def _dumps(value, indent=None) -> str:
    if indent is None:
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False) + "\n"
    return json.dumps(value, indent=indent, ensure_ascii=False) + "\n"


def _write(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _write_gz(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as f:
            f.write(text.encode("utf-8"))


def read_gz(path: str) -> str:
    with gzip.open(path, "rb") as f:
        return f.read().decode("utf-8")


def _jsonl(entries: list) -> str:
    return "".join(json.dumps(e, separators=(",", ":"), ensure_ascii=False) + "\n" for e in entries)


def run_oracle(scenario: dict, harness: dict, oracle_dir: str, run_dir: str) -> dict:
    """Run one scenario in its own subprocess (this file's child) and return WP02's result dict."""
    from rust_acquisition.oracle import scenario_runner as sr

    # run_scenario starts `sys.executable <its own file> --child <run_dir> ...`; point it at this
    # file, whose child is WP02's child plus the harness extensions.  The harness travels in a
    # file next to the (still empty) run directory.
    sr.__file__ = os.path.abspath(__file__)
    run_dir = os.path.realpath(run_dir)
    os.makedirs(os.path.dirname(run_dir), exist_ok=True)
    harness_path = run_dir + HARNESS_SUFFIX
    with open(harness_path, "w", encoding="utf-8") as f:
        json.dump(harness or {}, f)
    try:
        return sr.run_scenario(scenario, oracle_dir, run_dir, keep_media=True,
                               argv=["gen_engine", scenario["name"]])
    finally:
        os.remove(harness_path)


def _normalise(value, run_dir: str):
    """Rewrite the temporary run directory to the fixed virtual root, in every string."""
    if isinstance(value, str):
        return value.replace(run_dir, VIRTUAL_ROOT)
    if isinstance(value, list):
        return [_normalise(v, run_dir) for v in value]
    if isinstance(value, dict):
        return {k: _normalise(v, run_dir) for k, v in value.items()}
    return value


def _serial_of_video(name: str) -> str:
    return name.rsplit(".", 2)[-2]


def _base_of_video(name: str) -> str:
    return name.rsplit(".", 2)[0]


def _load_trace(run_dir: str, trial: dict):
    name = trial.get("trace_file")
    if not name:
        return None
    with open(os.path.join(run_dir, name), "r", encoding="utf-8") as f:
        return json.load(f)


def frame_count_model(trial: dict, trace, outcome: dict, final_sidecar, skip: dict) -> dict:
    """The §6.5 frame-count model check for one trial of the oracle.

    Per camera: decoded frames over its files = ``total_acquired`` + frames put after which a
    ``bad_frames`` exception left ``total_acquired`` unchanged; a file exists iff the camera put at
    least one frame; each segment file holds exactly the frames put with its segment index; and
    the decoded pixel-code sequence equals the image-queue put sequence.
    """
    if not trial.get("recording"):
        return {"status": "not_applicable", "reason": "not recording: no image queue items and no files"}
    blocked = {t["name"][len("write_image_"):] for t in outcome.get("threads", [])
               if t.get("name", "").startswith("write_image_")} if outcome.get("kind") == "hang" else set()
    queue = trial.get("image_queue_frames", {})
    lane_segments: dict = {}
    if trace is not None:
        for event in trace["events"]:
            if event["kind"] == "lane_put":
                per = lane_segments.setdefault(event["serial"], {})
                per[event["seg"]] = per.get(event["seg"], 0) + 1
    serials = sorted(set(trial.get("cam_serials") or []) | set(queue))
    cameras: dict = {}
    statuses = []
    for serial in serials:
        puts = len(queue.get(serial, []))
        files = sorted((name, video) for name, video in trial.get("videos", {}).items()
                       if _serial_of_video(name) == serial)
        decoded = sum(video["frames"] for _n, video in files)
        if final_sidecar is not None and serial in final_sidecar.get("camera_error_summary", {}):
            total, source = final_sidecar["camera_error_summary"][serial]["total_acquired"], "final sidecar"
        elif serial in (trial.get("camera_error_counters") or {}) and trial.get("ended_by") != "deadline" \
                and outcome.get("kind") != "hang":
            total, source = trial["camera_error_counters"][serial]["total_acquired"], "live counters"
        elif serial in (trial.get("camera_error_counters") or {}):
            total, source = trial["camera_error_counters"][serial]["total_acquired"], \
                "live counters at the hang (no sidecar)"
        else:
            total, source = puts, "trace lane_put count (no sidecar)"
        extra = puts - total
        entry = {"lane_puts": puts, "total_acquired": total, "total_acquired_source": source,
                 "extra_after_put": extra, "files": len(files), "decoded": decoded,
                 "expected_decoded": total + extra,
                 "decoded_per_file": [video["frames"] for _n, video in files]}
        problems = []
        if serial in blocked:
            entry["status"] = "not_applicable"
            entry["reason"] = (f"the trial never sent the end marker: write_image_{serial} is still blocked "
                               "on get(), so its mp4 is not finalized and cannot be decoded")
        elif skip and (not skip.get("serials") or serial in skip["serials"]):
            entry["status"] = "not_applicable"
            entry["reason"] = skip["skip"]
        else:
            if extra < 0:
                problems.append(f"total_acquired {total} exceeds the {puts} image-queue puts")
            if decoded != total + extra:
                problems.append(f"decoded {decoded} != total_acquired {total} + extra_after_put {extra}")
            if (len(files) > 0) != (puts > 0):
                problems.append(f"{len(files)} file(s) for {puts} image-queue put(s)")
            if trace is not None:
                per_segment = [count for _seg, count in sorted(lane_segments.get(serial, {}).items())]
                if per_segment != entry["decoded_per_file"]:
                    problems.append(f"per-file decoded counts {entry['decoded_per_file']} != per-segment "
                                    f"lane_put counts {per_segment}")
            sequence = [f for _n, video in files for f in video["sequence"]]
            if sequence != list(queue.get(serial, [])):
                problems.append("the decoded pixel-code sequence differs from the image-queue put sequence")
            entry["status"] = "fail" if problems else "pass"
            if problems:
                entry["problems"] = problems
        statuses.append(entry["status"])
        cameras[serial] = entry
    if "fail" in statuses:
        status = "fail"
    elif "pass" in statuses:
        status = "pass"
    else:
        status = "not_applicable"
    return {"status": status, "model": "decoded = total_acquired + extra_after_put (plan §6.5, round 3)",
            "cameras": cameras}


def equiv_video_check(run_dir: str, trial: dict, sidecar_order: list) -> dict:
    """Cross-check with WP07's ``video_equiv.py check --ext mp4`` on O's own files (informational)."""
    base = trial.get("recording_path")
    if not base or not sidecar_order or not trial.get("trace_file"):
        return {"ran": False}
    rec_dir = os.path.dirname(base)
    command = [sys.executable, os.path.join(EQUIV_DIR, "video_equiv.py"), "check", "--ext", "mp4", "--codec",
               "mp4v", "--pixel-codes", "--no-require-tags", "--trace", os.path.join(run_dir, trial["trace_file"])]
    command += [os.path.join(rec_dir, name) for name in sidecar_order]
    env = dict(os.environ, PYTHONPATH=REPO_ROOT, MCT_NO_HW="1", MCT_DATAJOINT="off")
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=300, env=env)
    except subprocess.TimeoutExpired:
        return {"ran": True, "exit_code": None, "output_tail": ["timed out"]}
    tail = (proc.stdout + proc.stderr).replace(run_dir, VIRTUAL_ROOT).splitlines()[-8:]
    return {"ran": True, "exit_code": proc.returncode, "output_tail": tail}


def _fix_grab_parts(node_ops: list) -> list:
    """Correct ``part`` for a camera's reads that precede its first ``GetNextImage`` of a phase.

    ``fake_pyspin.OpLog`` recognises the grab loop by the ``id()`` of the ``get_camera_image``
    frame.  When one camera's grab function has already returned before another one starts on the
    same pool thread (a 1-frame trial), the new frame can reuse that id, and the second camera's
    preamble reads (``DeviceSerialNumber``, ``PixelFormat``; before the loop, so not B-25 … B-36)
    are labelled ``grab``.  They are ``setup`` by the log's own definition; this restores that, so
    the configure/start/teardown sub-log is the same on every run.
    """
    seen: set = set()
    fixed = []
    for op in node_ops:
        key = (op["phase"], op["scope"])
        if op["op"] == "GetNextImage":
            seen.add(key)
        elif op["part"] == "grab" and op["scope"].startswith("cam:") and key not in seen:
            op = dict(op, part="setup")
        fixed.append(op)
    return fixed


def _sidecar_order(trial: dict) -> list:
    names = sorted(trial.get("sidecars", {}))
    records = trial.get("records") or []
    wanted = [os.path.basename(r["filename"]) + ".json" for r in records]
    if wanted and sorted(wanted) == names:
        return wanted
    return names


def build_fixture(scenario: dict, entry: dict, result: dict, run_dir: str, dest: str, oracle_dir: str) -> dict:
    """Turn a finished run directory into a fixture directory at ``dest``; returns the summary."""
    name = scenario["name"]
    os.makedirs(dest)
    norm = lambda value: _normalise(value, run_dir)  # noqa: E731

    scenario_doc = copy.deepcopy(scenario)
    if "config_file" in scenario_doc:
        scenario_doc["config_file"] = os.path.relpath(scenario_doc["config_file"], SCENARIO_DIR)
    _write(os.path.join(dest, "scenario.json"), _dumps(scenario_doc, indent=1))

    outcome = norm(result["outcome"])
    _write(os.path.join(dest, "outcome.json"), _dumps(outcome, indent=1))
    steps = norm(result["steps"])
    for step in steps:
        if "raised" in step:
            step["raised"].pop("traceback", None)
    _write(os.path.join(dest, "steps.json"), _dumps(steps, indent=1))
    status = [{"kind": "progress", "status": s["status"], "progress": s["progress"]} if "progress" in s
              else {"kind": "status", "status": s["status"]} for s in result["statuses"]]
    _write(os.path.join(dest, "status.json"), _dumps(status))
    _write(os.path.join(dest, "diagnostics.json"),
           _dumps([norm(d["envelope"]) for d in result["diagnostics"]], indent=1))
    if os.path.isfile(os.path.join(run_dir, "hang_traceback.txt")):
        with open(os.path.join(run_dir, "hang_traceback.txt"), "r", encoding="utf-8", errors="replace") as f:
            _write(os.path.join(dest, "hang_traceback.txt"), f.read().replace(run_dir, VIRTUAL_ROOT))

    # -- node-op sub-logs ---------------------------------------------------------------
    threads: dict = {}
    cst_global, per_camera = [], {}
    for op in _fix_grab_parts(result["node_ops"]):
        op = norm(op)
        thread = threads.setdefault(op.pop("thread"), len(threads))
        if op["part"] != "grab":
            cst_global.append({**op, "thread": thread})
        if op["scope"].startswith("cam:"):
            body = {k: v for k, v in op.items() if k != "seq"}
            per_camera.setdefault(op["scope"][4:], {"cst": [], "grab": []})[
                "grab" if op["part"] == "grab" else "cst"].append(body)
    _write(os.path.join(dest, "nodeops", "global.jsonl"), _jsonl(cst_global))
    for serial, parts in sorted(per_camera.items()):
        _write(os.path.join(dest, "nodeops", f"{serial}.cst.jsonl"), _jsonl(parts["cst"]))
        _write_gz(os.path.join(dest, "nodeops", f"{serial}.grab.jsonl.gz"), _jsonl(parts["grab"]))

    # -- trials -------------------------------------------------------------------------
    stop_steps = {index for index, step in enumerate(scenario["steps"])
                  if "stop_after_rows" in step or "stop_after_s" in step
                  or any(a["op"] == "stop" for a in step.get("during", []))}
    stop_steps |= {int(k) for k, actions in (entry.get("harness", {}).get("during", {}) or {}).items()
                   if any(a["op"] == "stop" for a in actions)}
    facts_trials = []
    for trial in result["trials"]:
        k = trial["trial"]
        tdir = os.path.join(dest, "trials", str(k))
        trace = _load_trace(run_dir, trial)
        order = _sidecar_order(trial)
        final = trial["sidecars"].get(order[-1]) if order else None
        if isinstance(final, dict) and "_unreadable" in final:
            final = None
        base = trial.get("recording_path")
        for sidecar in order:
            with open(os.path.join(os.path.dirname(base), sidecar), "rb") as f:
                data = f.read()
            if run_dir.encode() in data:
                raise RuntimeError(f"{name}: sidecar {sidecar} contains the run directory path")
            os.makedirs(os.path.join(tdir, "sidecars"), exist_ok=True)
            with open(os.path.join(tdir, "sidecars", sidecar), "wb") as f:
                f.write(data)
        records = trial.get("records")
        if records is not None:
            _write(os.path.join(tdir, "records.json"), _dumps(norm(records), indent=1))
        if trace is not None:
            _write_gz(os.path.join(tdir, "trace.json.gz"),
                      json.dumps(norm(trace), separators=(",", ":"), ensure_ascii=False) + "\n")
        queue = {serial: [None if f == "placeholder" else ("undecodable" if f is None else f) for f in frames]
                 for serial, frames in trial.get("image_queue_frames", {}).items()}
        for serial, frames in sorted(queue.items()):
            _write(os.path.join(tdir, "image_queue", f"{serial}.json"), _dumps(frames))
        videos: dict = {}
        for video_name, video in sorted(trial.get("videos", {}).items()):
            videos.setdefault(_serial_of_video(video_name), []).append({
                "file": video_name, "frames": video["frames"],
                "container_frame_count": video["container_frame_count"], "fps": video["fps"],
                "sequence": [None if f == "placeholder" else ("undecodable" if f is None else f)
                             for f in video["sequence"]]})
        for serial, files in sorted(videos.items()):
            _write(os.path.join(tdir, "video", f"{serial}.json"), _dumps(files))
        if trial.get("preview"):
            _write(os.path.join(tdir, "preview.json"),
                   _dumps([None if call is None else [[s, None if f == "placeholder" else f] for s, f in call]
                           for call in trial["preview"]]))
        model = frame_count_model(trial, trace, result["outcome"], final, entry.get("frame_count_model"))
        if model["status"] != "not_applicable" and result["outcome"]["kind"] != "hang" and order \
                and not entry.get("frame_count_model"):
            model["tools_equiv_video_check"] = equiv_video_check(run_dir, trial, order)
        _write(os.path.join(tdir, "frame_count_model.json"), _dumps(model, indent=1))
        stop_raced = trial["step"] in stop_steps
        trial_doc = {
            "trial": k, "step": trial["step"], "op": trial["op"], "recording": trial["recording"],
            "stop_raced": stop_raced, "ended_by": trial.get("ended_by", "return"),
            "cam_serials": trial.get("cam_serials", []),
            "recording_path": norm(base), "rows": trial["rows_seen"],
            "sidecars": order, "during_fired": trial.get("during_fired", []),
            "during_results": norm(trial.get("during_results", [])),
            "camera_error_counters": trial.get("camera_error_counters", {}),
            "timespread_alerts": trial.get("timespread_alerts", {}),
            "trace": {"file": "trace.json.gz" if trace is not None else None,
                      "events": trial.get("trace_events"), "problems": trial.get("trace_problems"),
                      "unknown_sites": trial.get("unknown_sites"), "error": trial.get("trace_error")},
        }
        _write(os.path.join(tdir, "trial.json"), _dumps(trial_doc, indent=1))
        facts_trials.append(_trial_facts(trial, trial_doc, trace, final, order, model, queue, videos, result))

    summary = _summary(result, outcome, steps, facts_trials)
    _write(os.path.join(dest, "summary.json"), _dumps(summary, indent=1))
    _write_gz(os.path.join(dest, "e1i.json.gz"), e1i_text(dest, entry))
    if entry.get("rust_expect"):
        _write(os.path.join(dest, "rust_expect.json"), _dumps(rust_expect_document(name, entry, summary), indent=1))

    with open(os.path.join(run_dir, "MANIFEST.json"), "r", encoding="utf-8") as f:
        runner_manifest = json.load(f)
    files = {}
    for root, _dirs, names in os.walk(dest):
        for file_name in sorted(names):
            path = os.path.join(root, file_name)
            files[os.path.relpath(path, dest)] = sha256_file(path)
    scenario_path = os.path.join(SCENARIO_DIR, f"{name}.yaml")
    manifest = {
        "schema": "mct-fixtures-manifest",
        "fixture_set": "engine (B3)",
        "fixture_version": FIXTURE_VERSION,
        "scenario": name,
        "generator": "rust_acquisition/oracle/gen_engine.py",
        "generator_sha256": sha256_file(os.path.abspath(__file__)),
        "arguments": ["generate", name],
        "recorded_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "equivalence_level": "E1-I (e1i.json.gz: reproduced by every rerun); E1-R (traces, sidecars, records, "
                             "grab sub-logs, progress: recorded once, changed only by --rerecord)",
        "scenario_file": f"rust_acquisition/fixtures/scenarios/{name}.yaml",
        "scenario_file_sha256": sha256_file(scenario_path) if os.path.isfile(scenario_path) else None,
        "config_file_sha256": (sha256_file(os.path.join(SCENARIO_DIR, scenario_doc["config_file"]))
                               if "config_file" in scenario_doc else None),
        "index_entry_sha256": sha256_bytes(json.dumps(entry, sort_keys=True).encode()),
        "harness": entry.get("harness", {}),
        "oracle": runner_manifest["oracle"],
        "harness_sources": {**runner_manifest["harness_sources"],
                            "tools/equiv/project.py": sha256_file(os.path.join(EQUIV_DIR, "project.py"))},
        "fixtures": runner_manifest["fixtures"],
        "library_versions": runner_manifest["library_versions"],
        "guards": runner_manifest["guards"],
        "guard_violations": runner_manifest["guard_violations"],
        "quirk_decisions": runner_manifest["quirk_decisions"],
        "virtual_root": VIRTUAL_ROOT,
        "provisional": runner_manifest["provisional"],
        "files": dict(sorted(files.items())),
    }
    _write(os.path.join(dest, "MANIFEST.json"), _dumps(manifest, indent=1))
    return summary


def _trial_facts(trial, trial_doc, trace, final, order, model, queue, videos, result) -> dict:
    sidecars = [trial["sidecars"][n] for n in order]
    readable = [s for s in sidecars if "_unreadable" not in s]
    lane, meta_placeholders = {}, {}
    skip_events_trace = 0
    if trace is not None:
        for event in trace["events"]:
            if event["kind"] == "skip_event":
                skip_events_trace += 1
            if event["kind"] == "lane_put":
                lane[event["serial"]] = lane.get(event["serial"], 0) + 1
            elif event["kind"] == "meta_put" and event.get("item") and event["item"].get("skipped"):
                meta_placeholders[event["serial"]] = meta_placeholders.get(event["serial"], 0) + 1
    # frame_id_cross_delta and sync_wait_cycles are omitted from a sidecar when all zero (A.3).
    cross: dict = {serial: 0 for serial in trial.get("cam_serials", [])} if readable else {}
    depth: dict = {}
    wait = 0
    for sidecar in readable:
        for row in sidecar.get("frame_id_cross_delta", []):
            for serial, value in row.items():
                cross[serial] = max(cross.get(serial, 0), value)
        for row in sidecar.get("queue_depths", []):
            for serial, value in row.items():
                depth[serial] = max(depth.get(serial, 0), value)
        wait = max([wait] + list(sidecar.get("sync_wait_cycles", [])))
    cameras = model.get("cameras", {})
    preview = trial.get("preview", [])
    phase = f"{trial['op']}#{trial['step']}"
    return {
        "trial": trial["trial"], "op": trial["op"], "recording": trial["recording"],
        "stop_raced": trial_doc["stop_raced"], "ended_by": trial_doc["ended_by"],
        "stop_fired": any(a.get("op") == "stop" for a in trial.get("during_fired", [])),
        "during": trial.get("during", []), "during_results": trial.get("during_results", []),
        "cam_serials": trial.get("cam_serials", []),
        "rows": trial["rows_seen"],
        "n_sidecars": len(order), "sidecar_rows": [len(s.get("frame_id", [])) for s in readable],
        "records": None if trial.get("records") is None else [os.path.basename(r["filename"])
                                                               for r in trial["records"]],
        "n_records": len(trial.get("records") or []),
        "record_names": [os.path.basename(r["filename"]) for r in (trial.get("records") or [])],
        "final_keys": sorted(final) if final else [],
        "rollover_keys": [sorted(s) for s in readable[:-1]],
        "all_keys": sorted({k for s in readable for k in s}),
        "config_hash": final.get("camera_config_hash") if final else None,
        "exposure_times": final.get("exposure_times") if final else None,
        "frame_rates_requested": final.get("frame_rates_requested") if final else None,
        "counters": trial.get("camera_error_counters", {}),
        "total_acquired": {s: c["total_acquired"] for s, c in cameras.items()},
        "extra_after_put": {s: c["extra_after_put"] for s, c in cameras.items()},
        "skip_events": final.get("frame_skip_events", []) if final else [],
        "ptp_jump_events": final.get("ptp_jump_events", []) if final else [],
        "timespread_alerts": trial.get("timespread_alerts", {}),
        "n_sync_timeouts": len(final.get("sync_timeout_events", [])) if final else 0,
        "stream_stats": final.get("camera_stream_stats", {}) if final else {},
        "stream_stats_keys": {s: sorted(v) for s, v in (final.get("camera_stream_stats", {}) if final else {}).items()},
        "max_sync_wait_cycles": wait, "max_queue_depth": depth, "cross_delta_max": cross,
        "bottleneck_cameras": sorted({c for s in readable for row in s.get("sync_bottleneck_cameras", [])
                                      for c in row}),
        # Segment videos whose base name has no sidecar (grab threads ran past the aligner, K5).
        "orphan_video_bases": sorted({os.path.basename(_base_of_video(f["file"])) for v in videos.values()
                                      for f in v} - {n[:-len(".json")] for n in order}) if order else [],
        "image_queue": {s: len(f) for s, f in sorted(queue.items())},
        "placeholders": {s: sum(1 for x in f if x is None) for s, f in sorted(queue.items())},
        "meta_placeholders": meta_placeholders, "lane_puts": lane, "n_skip_events_trace": skip_events_trace,
        "n_videos": sum(len(v) for v in videos.values()),
        "files_per_serial": {s: len(v) for s, v in sorted(videos.items())},
        "frames_per_file": {s: [f["frames"] for f in v] for s, v in sorted(videos.items())},
        "decoded": {s: sum(f["frames"] for f in v) for s, v in sorted(videos.items())},
        "video_first_ids": {s: [f["sequence"][0] for f in v if f["sequence"]] for s, v in sorted(videos.items())},
        "video_bases": {s: [os.path.basename(_base_of_video(f["file"])) for f in v]
                        for s, v in sorted(videos.items())},
        "preview_calls": len(preview), "preview_empty": sum(1 for c in preview if c == []),
        "preview_last_is_none": bool(preview) and preview[-1] is None,
        "discover_ops": sum(1 for op in result["node_ops"] if op["op"] == "discover" and op["phase"] == phase),
        "model": model["status"],
        "trace_ok": trace is not None and trial.get("trace_problems") == [] and trial.get("unknown_sites") == [],
        # start_acquisition raised before cam_serials existed: there is nothing to trace.
        "trace_absent_before_start": trace is None and str(trial.get("trace_error", "")).startswith("no trace:"),
        "trace_events": trial.get("trace_events"),
    }


def _summary(result, outcome, steps, facts_trials) -> dict:
    ops: dict = {}
    reset_serials = []
    for op in result["node_ops"]:
        ops[op["op"]] = ops.get(op["op"], 0) + 1
        if op.get("node") == "DeviceReset" and op["scope"].startswith("cam:") \
                and op["scope"][4:] not in reset_serials and op["op"] == "exec":
            reset_serials.append(op["scope"][4:])
    brief = {k: outcome.get(k) for k in ("kind", "site", "step", "op", "exception", "reason", "before_hang")
             if k in outcome}
    main = next((t for t in outcome.get("threads", []) if t.get("name") == "MainThread"), None)
    if main is not None:
        brief["function"] = main.get("function")
    return {
        "scenario": result["scenario"],
        "outcome": brief,
        "statuses": [s["status"] for s in result["statuses"] if "progress" not in s],
        "diag": [d["envelope"].get("code") for d in result["diagnostics"]],
        "steps": [{k: v for k, v in step.items() if k in ("step", "op", "returned", "raised", "blocked",
                                                           "waits_requested_s", "trial")} for step in steps],
        "thread_names": sorted(t["name"] for t in outcome.get("threads", [])),
        "thread_functions": {t["name"]: t.get("function") for t in outcome.get("threads", [])},
        "thread_sites": {t["name"]: t.get("site") for t in outcome.get("threads", [])},
        "ops": dict(sorted(ops.items())),
        "reset_serials": sorted(reset_serials),
        "guard_violations": result.get("guard_violations"),
        "trials": facts_trials,
    }


class _Facts(dict):
    """A trial's facts with two helper predicates usable in check expressions."""

    def __getitem__(self, key):
        if key == "has_keys":
            return lambda keys: all(k in dict.__getitem__(self, "all_keys") for k in keys)
        if key == "has_any_key":
            return lambda keys: any(k in dict.__getitem__(self, "all_keys") for k in keys)
        return dict.__getitem__(self, key)


_SAFE_BUILTINS = {"len": len, "all": all, "any": any, "sum": sum, "sorted": sorted, "set": set, "min": min,
                  "max": max, "range": range, "list": list, "dict": dict, "tuple": tuple, "abs": abs,
                  "True": True, "False": False, "None": None}


def evaluate_checks(summary: dict, expressions: list) -> list:
    """Evaluate the index's check expressions on a summary; returns the failures."""
    trials = [_Facts(t) for t in summary["trials"]]
    namespace = {"outcome": summary["outcome"], "statuses": summary["statuses"], "diag": summary["diag"],
                 "steps": summary["steps"], "thread_names": summary["thread_names"],
                 "thread_functions": summary["thread_functions"], "thread_sites": summary["thread_sites"],
                 "ops": summary["ops"], "reset_serials": summary["reset_serials"], "trials": trials}
    for index, trial in enumerate(trials):
        namespace[f"T{index}"] = trial
    failures = []
    for expression in expressions:
        try:
            ok = bool(eval(expression, {"__builtins__": _SAFE_BUILTINS, **namespace}))  # noqa: S307 - repo-authored
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{expression}  -> {type(exc).__name__}: {exc}")
            continue
        if not ok:
            failures.append(expression)
    return failures


def standard_problems(summary: dict, entry: dict) -> list:
    """Checks every golden must satisfy, whatever the scenario."""
    problems = []
    if summary["outcome"]["kind"] != entry["expect"]:
        problems.append(f"outcome is {summary['outcome']['kind']}, the index expects {entry['expect']}: "
                        f"{json.dumps(summary['outcome'])[:400]}")
    if summary.get("guard_violations") not in (0, None):
        problems.append(f"guard violations: {summary['guard_violations']}")
    if entry["expect"] == "hang" and not summary["outcome"].get("site"):
        problems.append("hang outcome without a site")
    for trial in summary["trials"]:
        if not trial["trace_ok"] and not trial.get("trace_absent_before_start"):
            problems.append(f"trial {trial['trial']}: no valid trace")
        if trial["model"] == "fail":
            problems.append(f"trial {trial['trial']}: the frame-count model check failed")
    return problems


def rust_expect_document(name: str, entry: dict, summary: dict) -> dict:
    spec = entry["rust_expect"]
    outcome = summary["outcome"]
    python = {"outcome_kind": outcome["kind"]}
    if outcome["kind"] == "hang":
        python.update({
            "hang_site": outcome.get("site"), "hang_function": outcome.get("function"),
            "blocked_threads": {n: {"function": summary["thread_functions"].get(n),
                                    "site": summary["thread_sites"].get(n)}
                                for n in summary["thread_names"] if n != "MainThread"},
            "statuses": summary["statuses"],
        })
        if "before_hang" in outcome:
            python["before_hang"] = outcome["before_hang"]
    return {
        "schema": "mct-rust-expect", "version": 1, "scenario": name,
        "python_oracle": python,
        "deviation": spec["deviation"], "quirks": spec["quirks"],
        "decision": spec["decision"], "decision_status": spec["decision_status"],
        "rust": spec["rust"],
        **({"alternative": spec["alternative"]} if "alternative" in spec else {}),
        "notes": spec["notes"],
        "check": "A Rust test for this scenario asserts `rust`; the oracle half (`python_oracle`, incl. the "
                 "hang site) is asserted by `gen_engine.py verify` and `check`, so a change in where O hangs "
                 "is caught.",
    }


# ======================================================================================
# E1-I projection (tools/equiv/project.py)
# ======================================================================================


def _project_module():
    if EQUIV_DIR not in sys.path:
        sys.path.insert(0, os.path.dirname(EQUIV_DIR))
    import equiv.project as project  # noqa: E402

    return project


def e1i_projection(fixture_dir: str, entry: dict) -> dict:
    """The fixture's E1-I projection: ``project.py`` on the run level and on every trial.

    Trials raced by a stop are projected with ``--rows N`` (N from the index) and without video
    sequences, and their K5-dependent values are removed (see ``_reduce_stop_raced``).
    """
    project = _project_module()
    with open(os.path.join(fixture_dir, "outcome.json"), "r", encoding="utf-8") as f:
        outcome = json.load(f)
    out = {"e1i_fixture": FIXTURE_VERSION, "outcome_kind": outcome["kind"],
           "run": project.project_run(fixture_dir), "trials": []}
    trials_dir = os.path.join(fixture_dir, "trials")
    for k in sorted(os.listdir(trials_dir), key=int) if os.path.isdir(trials_dir) else []:
        tdir = os.path.join(trials_dir, k)
        with open(os.path.join(tdir, "trial.json"), "r", encoding="utf-8") as f:
            trial = json.load(f)
        raced = trial["stop_raced"] or trial["ended_by"] == "deadline"
        rows = (entry.get("rows") or {}).get(int(k), (entry.get("rows") or {}).get(str(k)))
        videos = entry.get("video_sequences", not raced)
        projection = project.project_run(tdir, rows=rows if raced else None, video_sequences=videos)
        if raced:
            projection = _reduce_stop_raced(projection, rows)
        out["trials"].append({"trial": int(k), "stop_raced": raced, "rows": rows if raced else None,
                              "projection": projection})
    return out


def _reduce_stop_raced(projection: dict, rows) -> dict:
    """Drop what a stop makes interleaving-dependent (Appendix A.4, E1-R list).

    The row the stop lands on, K5's per-camera extra frames and therefore ``total_acquired``, the
    number of segment files and the final ``frame_skip_count`` are E1-R.  What stays: the first
    ``rows`` rows of the first file(s), the config keys, and the event multisets.
    """
    projection = copy.deepcopy(projection)
    if "records" in projection:
        projection["records"] = {"first_filename": (projection["records"]["filenames"] or [None])[0]}
    kept = []
    remaining = rows if rows is not None else 0
    for sidecar in projection.get("sidecars", []):
        if remaining <= 0:
            break
        sidecar = dict(sidecar)
        n = len(sidecar.get("frame_id", []))
        for key in ("timestamps", "frame_id", "frame_id_abs", "chunk_serial_data", "serial_msg"):
            if key in sidecar:
                sidecar[key] = sidecar[key][:remaining]
        for key in ("camera_error_summary", "frame_skip_events", "ptp_jump_events", "camera_stream_stats_keys"):
            sidecar.pop(key, None)
        remaining -= min(n, remaining)
        kept.append(sidecar)
    if "sidecars" in projection:
        projection["sidecars"] = kept
    return projection


def e1i_text(fixture_dir: str, entry: dict) -> str:
    return json.dumps(e1i_projection(fixture_dir, entry), separators=(",", ":"), sort_keys=True,
                      ensure_ascii=False) + "\n"


def first_difference(a, b, path="$"):
    if type(a) is not type(b):
        return f"{path}: {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                return f"{path}.{key}: only on one side"
            diff = first_difference(a[key], b[key], f"{path}.{key}")
            if diff:
                return diff
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} vs {len(b)}"
        for index, (x, y) in enumerate(zip(a, b)):
            diff = first_difference(x, y, f"{path}[{index}]")
            if diff:
                return diff
        return None
    return None if a == b else f"{path}: {str(a)[:120]!r} vs {str(b)[:120]!r}"


# ======================================================================================
# Commands
# ======================================================================================


def ensure_oracle(args) -> str:
    from rust_acquisition.oracle import scenario_runner as sr

    if args.oracle:
        sr.verify_oracle(args.oracle)
        return os.path.realpath(args.oracle)
    dest = os.path.join(args.work, "O")
    if not os.path.isdir(dest):
        sr.build_oracle(dest)
    return dest


def record_one(name: str, entry: dict, oracle_dir: str, work: str, dest: str, enforce_recorded: bool) -> tuple:
    """Run ``name`` and build a fixture at ``dest``.  Returns (summary, problems)."""
    scenario = load_scenario(name)
    attempts = int(entry.get("attempts", 1)) if enforce_recorded else 1
    problems: list = []
    summary = None
    for attempt in range(1, attempts + 1):
        run_dir = os.path.join(work, "runs", f"{name}.{os.getpid()}.{threading.get_ident()}.{attempt}")
        shutil.rmtree(run_dir, ignore_errors=True)
        shutil.rmtree(dest, ignore_errors=True)
        try:
            result = run_oracle(scenario, entry.get("harness", {}), oracle_dir, run_dir)
            if result["outcome"]["kind"] == "harness_error":
                return None, [f"harness error: {json.dumps(result['outcome'])[:1500]}"]
            summary = build_fixture(scenario, entry, result, os.path.realpath(run_dir), dest, oracle_dir)
        finally:
            shutil.rmtree(run_dir, ignore_errors=True)
        problems = standard_problems(summary, entry)
        problems += [f"check failed: {f}" for f in evaluate_checks(summary, entry.get("checks", []))]
        recorded = [f"recorded check failed: {f}"
                    for f in evaluate_checks(summary, entry.get("recorded_checks", []))] if enforce_recorded else []
        if not problems and not recorded:
            return summary, []
        if problems or attempt == attempts:
            return summary, problems + recorded
    return summary, problems


def _select(index: dict, only) -> list:
    names = list(index["scenarios"])
    if only:
        names = [n for n in names if any(o == n or o in n for o in only)]
    return names


def _run_pool(names: list, index: dict, jobs: int, worker) -> dict:
    """Light scenarios in a pool, heavy ones (N = 12, long) one at a time afterwards."""
    light = [n for n in names if not index["scenarios"][n].get("heavy")]
    heavy = [n for n in names if index["scenarios"][n].get("heavy")]
    results: dict = {}

    def run(name):
        started = time.monotonic()
        try:
            results[name] = worker(name)
        except BaseException as exc:  # noqa: BLE001
            results[name] = [f"{type(exc).__name__}: {exc}", traceback.format_exc()[-1500:]]
        state = "ok   " if not results[name] else "FAIL "
        print(f"{state}{name} ({time.monotonic() - started:.1f}s)", flush=True)
        for problem in results[name] or []:
            print(f"      {problem}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        list(pool.map(run, light))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(jobs, 2))) as pool:
        list(pool.map(run, heavy))
    return results


def cmd_generate(args, rerecord=None) -> int:
    stale = scenario_files_problems(expected_scenario_files(define()))
    if stale:
        print("fixtures/scenarios/ does not match the definitions; run `gen_engine.py scenarios --write`:")
        print("\n".join("  " + s for s in stale))
        return 1
    index = load_index()
    if rerecord is not None:
        unknown = [n for n in rerecord if n not in index["scenarios"]]
        if unknown:
            print(f"unknown scenario(s): {unknown}")
            return 2
        names = list(rerecord)
    else:
        names = _select(index, args.only)
        existing = [n for n in names if os.path.isdir(os.path.join(ENGINE_DIR, n))]
        names = [n for n in names if n not in existing]
        if existing:
            print(f"{len(existing)} fixture(s) already recorded and left untouched "
                  "(traces and E1-R outputs change only with --rerecord <scenario>)")
    if not names:
        print("nothing to record")
        return 0
    oracle_dir = ensure_oracle(args)
    os.makedirs(ENGINE_DIR, exist_ok=True)
    staging_root = os.path.join(args.work, "staging")

    def worker(name):
        entry = index["scenarios"][name]
        staging = os.path.join(staging_root, name)
        _summary_doc, problems = record_one(name, entry, oracle_dir, args.work, staging, enforce_recorded=True)
        if problems:
            shutil.rmtree(staging, ignore_errors=True)
            return problems
        final = os.path.join(ENGINE_DIR, name)
        if os.path.isdir(final):
            if rerecord is None:
                shutil.rmtree(staging, ignore_errors=True)
                return ["a fixture appeared while recording; left untouched"]
            shutil.rmtree(final)
        shutil.move(staging, final)
        return []

    results = _run_pool(names, index, args.jobs, worker)
    failed = [n for n, problems in results.items() if problems]
    write_set_manifest()
    print(f"recorded {len(names) - len(failed)} of {len(names)} scenario(s); {len(failed)} failed"
          + (f": {failed}" if failed else ""))
    return 1 if failed else 0


def cmd_check(args) -> int:
    """Rerun scenarios on O: the E1-I projection of the committed fixture must be reproduced."""
    index = load_index()
    names = [n for n in _select(index, args.only) if os.path.isdir(os.path.join(ENGINE_DIR, n))]
    missing = [n for n in _select(index, args.only) if n not in names]
    oracle_dir = ensure_oracle(args)
    scratch_root = os.path.join(args.work, "check")

    def worker(name):
        entry = index["scenarios"][name]
        problems = []
        committed = read_gz(os.path.join(ENGINE_DIR, name, "e1i.json.gz"))
        for run in range(args.runs):
            scratch = os.path.join(scratch_root, f"{name}.{run}")
            try:
                summary, run_problems = record_one(name, entry, oracle_dir, args.work, scratch,
                                                   enforce_recorded=False)
                problems += [f"run {run}: {p}" for p in run_problems]
                if summary is not None and os.path.isfile(os.path.join(scratch, "e1i.json.gz")):
                    rerun = read_gz(os.path.join(scratch, "e1i.json.gz"))
                    if rerun != committed:
                        problems.append(f"run {run}: E1-I projection differs from the committed one at "
                                        f"{first_difference(json.loads(committed), json.loads(rerun))}")
                    if entry.get("rust_expect") and entry["expect"] == "hang":
                        with open(os.path.join(ENGINE_DIR, name, "rust_expect.json"), encoding="utf-8") as f:
                            golden = json.load(f)["python_oracle"]
                        if (golden.get("hang_site"), golden.get("hang_function")) != \
                                (summary["outcome"].get("site"), summary["outcome"].get("function")):
                            problems.append(f"run {run}: O now hangs at {summary['outcome'].get('site')} "
                                            f"({summary['outcome'].get('function')}), the golden says "
                                            f"{golden.get('hang_site')} ({golden.get('hang_function')})")
            finally:
                shutil.rmtree(scratch, ignore_errors=True)
        return problems

    results = _run_pool(names, index, args.jobs, worker)
    failed = [n for n, problems in results.items() if problems]
    print(f"check: {len(names) - len(failed)} of {len(names)} scenario(s) reproduce their E1-I projection "
          f"({args.runs} rerun(s) each); {len(failed)} failed" + (f": {failed}" if failed else "")
          + (f"; {len(missing)} without a fixture: {missing}" if missing else ""))
    return 1 if failed or missing else 0


def write_set_manifest() -> None:
    """``fixtures/engine/MANIFEST.json``: the set-level manifest (plan §8 "Layout")."""
    scenarios = {}
    oracle = None
    for name in sorted(os.listdir(ENGINE_DIR)):
        path = os.path.join(ENGINE_DIR, name, "MANIFEST.json")
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        with open(os.path.join(ENGINE_DIR, name, "outcome.json"), "r", encoding="utf-8") as f:
            kind = json.load(f)["kind"]
        oracle = oracle or manifest["oracle"]
        scenarios[name] = {"outcome": kind, "manifest_sha256": sha256_file(path),
                           "recorded_utc": manifest["recorded_utc"]}
    document = {
        "schema": "mct-fixtures-manifest",
        "fixture_set": "engine (B3)",
        "fixture_version": FIXTURE_VERSION,
        "equivalence_level": "E1-I (rerun-stable projection), E1-R (committed traces and outputs)",
        "generator": "rust_acquisition/oracle/gen_engine.py",
        "arguments": ["generate"],
        "oracle": oracle,
        "sources": {"O:" + k: v for k, v in (oracle or {}).get("sources", {}).items()},
        "provisional": {
            "D7/WP54": "built on the synthetic nodemap fixture; regenerate on the real dump (rework protocol)",
            "D11": "library versions are this container's; version-dependent goldens are provisional",
            "D12/D16/D26/D27/D6": "rust_expect.json files encode the council's recommendations; owner "
                                  "sign-off pending",
        },
        "scenarios": scenarios,
    }
    _write(os.path.join(ENGINE_DIR, "MANIFEST.json"), _dumps(document, indent=1))


def verify_fixture(name: str, entry: dict, schema, o_sha256: str) -> list:
    """Static checks of one committed fixture."""
    from rust_acquisition.oracle import scenario_schema, tracing_queue

    problems = []
    root = os.path.join(ENGINE_DIR, name)
    if not os.path.isdir(root):
        return ["no fixture directory"]

    def load(rel):
        with open(os.path.join(root, rel), "r", encoding="utf-8") as f:
            return json.load(f)

    required = ["MANIFEST.json", "scenario.json", "outcome.json", "steps.json", "status.json",
                "diagnostics.json", "e1i.json.gz", "summary.json", "nodeops/global.jsonl"]
    for rel in required:
        if not os.path.isfile(os.path.join(root, rel)):
            problems.append(f"missing {rel}")
    if problems:
        return problems
    manifest = load("MANIFEST.json")
    on_disk = set()
    for base, _dirs, names in os.walk(root):
        for file_name in names:
            on_disk.add(os.path.relpath(os.path.join(base, file_name), root))
    on_disk.discard("MANIFEST.json")
    if on_disk != set(manifest["files"]):
        problems.append(f"file set differs from MANIFEST: {sorted(on_disk ^ set(manifest['files']))[:6]}")
    for rel, digest in manifest["files"].items():
        path = os.path.join(root, rel)
        if os.path.isfile(path) and sha256_file(path) != digest:
            problems.append(f"{rel}: sha256 differs from MANIFEST (fixtures change only by --rerecord)")
    if len(manifest["oracle"]["patches"]) != 2:
        problems.append("MANIFEST does not record both patch hashes")
    recorder = manifest["oracle"]["sources"].get(os.path.join("multi_camera", "acquisition",
                                                               "flir_recording_api.py"))
    if recorder != o_sha256:
        problems.append("fixture is stale: O's flir_recording_api.py hash differs from trace_schema.json "
                        "x-oracle.o_sha256")
    scenario_path = os.path.join(SCENARIO_DIR, f"{name}.yaml")
    if manifest.get("scenario_file_sha256") != sha256_file(scenario_path):
        problems.append("the scenario file changed since the fixture was recorded (rerecord it)")
    config_file = load("scenario.json").get("config_file")
    if config_file and manifest.get("config_file_sha256") != sha256_file(os.path.join(SCENARIO_DIR, config_file)):
        problems.append("the scenario's config file changed since the fixture was recorded (rerecord it)")
    if manifest.get("guard_violations") != 0:
        problems.append("guard violations recorded")

    outcome = load("outcome.json")
    if outcome["kind"] != entry["expect"]:
        problems.append(f"outcome {outcome['kind']} != expected {entry['expect']}")
    if entry["expect"] == "hang":
        if not outcome.get("site"):
            problems.append("hang outcome without a site")
        if not os.path.isfile(os.path.join(root, "rust_expect.json")):
            problems.append("hang-class scenario without rust_expect.json")
        elif not str(load("rust_expect.json").get("deviation", "")).startswith("DV"):
            problems.append("rust_expect.json does not cite a DV id")
        else:
            expect = load("rust_expect.json")["python_oracle"]
            if expect.get("hang_site") != outcome.get("site"):
                problems.append("rust_expect.json hang site differs from outcome.json")
    summary = load("summary.json")
    problems += standard_problems(summary, entry)
    for expression in evaluate_checks(summary, entry.get("checks", []) + entry.get("recorded_checks", [])):
        problems.append(f"check failed: {expression}")

    serials = sorted({p.split(".")[0] for p in os.listdir(os.path.join(root, "nodeops")) if p != "global.jsonl"})
    for serial in serials:
        for suffix in ("cst.jsonl", "grab.jsonl.gz"):
            if not os.path.isfile(os.path.join(root, "nodeops", f"{serial}.{suffix}")):
                problems.append(f"nodeops/{serial}.{suffix} missing")
    trials_dir = os.path.join(root, "trials")
    for k in sorted(os.listdir(trials_dir), key=int) if os.path.isdir(trials_dir) else []:
        tdir = os.path.join(trials_dir, k)
        absent_ok = summary["trials"][int(k)].get("trace_absent_before_start")
        for rel in ("trial.json", "frame_count_model.json", "trace.json.gz"):
            if not os.path.isfile(os.path.join(tdir, rel)) and not (absent_ok and rel == "trace.json.gz"):
                problems.append(f"trials/{k}/{rel} missing")
        if not os.path.isfile(os.path.join(tdir, "trace.json.gz")):
            continue
        trace = json.loads(read_gz(os.path.join(tdir, "trace.json.gz")))
        trace_problems = scenario_schema.validate(trace, schema) + tracing_queue.check_invariants(trace)
        if trace_problems:
            problems.append(f"trials/{k}/trace.json.gz: {trace_problems[:3]}")
        if trace.get("producer") != "python-oracle" or trace.get("buffer_mode") != "parity":
            problems.append(f"trials/{k}: trace producer/buffer_mode")
        trial = load(os.path.join("trials", k, "trial.json"))
        if trial["recording"]:
            for serial in trial["cam_serials"]:
                if not os.path.isfile(os.path.join(tdir, "image_queue", f"{serial}.json")) \
                        and summary["trials"][int(k)]["image_queue"].get(serial, 0) > 0:
                    problems.append(f"trials/{k}/image_queue/{serial}.json missing")
            model = load(os.path.join("trials", k, "frame_count_model.json"))
            if model["status"] == "fail":
                problems.append(f"trials/{k}: frame-count model failed")
        if trial["recording"] and trial["ended_by"] == "return" and outcome["kind"] == "return" \
                and not os.path.isfile(os.path.join(tdir, "records.json")):
            problems.append(f"trials/{k}/records.json missing")
    if e1i_text(root, entry) != read_gz(os.path.join(root, "e1i.json.gz")):
        problems.append("e1i.json.gz is not the projection of the fixture's own files")
    return problems


def cmd_verify(args) -> int:
    from rust_acquisition.oracle import tracing_queue

    matrix = define()
    failures = 0
    stale = scenario_files_problems(expected_scenario_files(matrix))
    for problem in stale:
        print(f"FAIL scenarios: {problem}")
    failures += len(stale)
    index = load_index()
    schema = tracing_queue.load_schema()
    o_sha256 = schema.get("x-oracle", {}).get("o_sha256")
    names = _select(index, args.only)
    kinds: dict = {}
    for name in names:
        entry = index["scenarios"][name]
        problems = verify_fixture(name, entry, schema, o_sha256)
        kinds[entry["expect"]] = kinds.get(entry["expect"], 0) + 1
        if problems:
            failures += 1
            print(f"FAIL {name}")
            for problem in problems:
                print(f"      {problem}")
        elif args.verbose:
            print(f"ok   {name}")
    if not args.only:
        extra = sorted(n for n in os.listdir(ENGINE_DIR)
                       if os.path.isdir(os.path.join(ENGINE_DIR, n)) and n not in index["scenarios"])
        if extra:
            failures += 1
            print(f"FAIL fixtures without a scenario: {extra}")
        for quirk, cases in index["quirk_cases"].items():
            if not cases:
                failures += 1
                print(f"FAIL quirk {quirk} has no named case")
        for check in index["cross_checks"]:
            values = []
            for scenario, expression in (check["left"], check["right"]):
                with open(os.path.join(ENGINE_DIR, scenario, "summary.json"), encoding="utf-8") as f:
                    summary = json.load(f)
                values.append(eval(expression, {"__builtins__": _SAFE_BUILTINS},  # noqa: S307
                                   {"trials": summary["trials"]}))
            if values[0] != values[1] or values[0] in (None, []) and "hash" in check["what"]:
                failures += 1
                print(f"FAIL cross-check: {check['what']}: {values}")
        set_manifest = os.path.join(ENGINE_DIR, "MANIFEST.json")
        if not os.path.isfile(set_manifest):
            failures += 1
            print("FAIL fixtures/engine/MANIFEST.json missing")
        else:
            with open(set_manifest, encoding="utf-8") as f:
                recorded = json.load(f)["scenarios"]
            for name in names:
                path = os.path.join(ENGINE_DIR, name, "MANIFEST.json")
                if os.path.isfile(path) and recorded.get(name, {}).get("manifest_sha256") != sha256_file(path):
                    failures += 1
                    print(f"FAIL {name}: MANIFEST.json differs from the set manifest")
    print(f"verify: {len(names)} scenario(s) ({', '.join(f'{v} {k}' for k, v in sorted(kinds.items()))}); "
          f"{failures} problem(s)")
    return 1 if failures else 0


def cmd_list(args) -> int:
    matrix = define()
    for name, entry in matrix.index.items():
        recorded = "recorded" if os.path.isdir(os.path.join(ENGINE_DIR, name)) else "-"
        print(f"{name:44s} {entry['expect']:6s} {recorded:8s} {','.join(entry['quirks'])}")
    print(f"{len(matrix.index)} scenarios")
    return 0


def cmd_transplant(args) -> int:
    """Replay a recorder drop log through the oracle as camera drops (QA T7, Python half).

    The drop log is JSON: ``[{"serial": "...", "frame": N, "count": M}, ...]`` (sensor frame numbers,
    1-based, as the Rust run log reports refused frames) or ``{"serial": [frame ids...]}``.
    """
    index = load_index()
    entry = dict(index["scenarios"][args.scenario])
    scenario = load_scenario(args.scenario)
    with open(args.drop_log, "r", encoding="utf-8") as f:
        log = json.load(f)
    drops: dict = {}
    if isinstance(log, dict):
        for serial, frames in log.items():
            frames = sorted(int(x) for x in frames)
            run_start = None
            previous = None
            for frame in frames + [None]:
                if run_start is None:
                    run_start = frame
                elif frame is None or frame != previous + 1:
                    drops.setdefault(str(serial), []).append(
                        {"kind": "drop", "frame": run_start, "count": previous - run_start + 1})
                    run_start = frame
                previous = frame
    else:
        for item in log:
            drops.setdefault(str(item["serial"]), []).append(
                {"kind": "drop", "frame": int(item["frame"]), "count": int(item.get("count", 1))})
    for camera in scenario["rig"]["cameras"]:
        camera["events"] = [e for e in camera.get("events", []) if e["kind"] != "drop"] \
            + drops.pop(str(camera["serial"]), [])
        if not camera["events"]:
            camera.pop("events")
    if drops:
        print(f"drop log names cameras the scenario does not have: {sorted(drops)}")
        return 2
    entry["checks"] = ["T0['model'] == 'pass'"]
    oracle_dir = ensure_oracle(args)
    out = os.path.realpath(args.out)
    if os.path.exists(out) and os.listdir(out):
        print(f"{out} is not empty")
        return 2
    shutil.rmtree(out, ignore_errors=True)
    run_dir = os.path.join(args.work, "runs", f"transplant.{os.getpid()}")
    try:
        result = run_oracle(scenario, entry.get("harness", {}), oracle_dir, run_dir)
        summary = build_fixture(scenario, entry, result, os.path.realpath(run_dir), out, oracle_dir)
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)
    problems = standard_problems(summary, entry) + evaluate_checks(summary, entry["checks"])
    print(json.dumps({"out": out, "rows": summary["trials"][0]["rows"],
                      "placeholders": summary["trials"][0]["placeholders"], "problems": problems}))
    return 1 if problems else 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--child"]:
        parser = argparse.ArgumentParser()
        parser.add_argument("--child")
        parser.add_argument("--oracle", required=True)
        child = parser.parse_args(argv)
        return child_main(child.child, child.oracle)

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--oracle", help="oracle tree O (make_oracle_tree.sh); built in the work dir if absent")
    parser.add_argument("--work", help="scratch directory (default: a new temporary directory, removed at exit)")
    parser.add_argument("--fixtures", help="fixture directory to read and write instead of fixtures/engine "
                                           "(for trying a scenario out without recording it)")
    parser.add_argument("-j", "--jobs", type=int, default=6, help="parallel scenario subprocesses (default 6)")
    parser.add_argument("--rerecord", nargs="+", metavar="SCENARIO",
                        help="re-record these scenarios' fixtures (trace and E1-R outputs together)")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("list")
    p = sub.add_parser("scenarios")
    p.add_argument("--write", action="store_true")
    p.add_argument("--check", action="store_true")
    p = sub.add_parser("generate")
    p.add_argument("--only", nargs="+")
    p = sub.add_parser("check")
    p.add_argument("--only", nargs="+")
    p.add_argument("--runs", type=int, default=1, help="reruns per scenario (default 1)")
    p = sub.add_parser("verify")
    p.add_argument("--only", nargs="+")
    p.add_argument("-v", "--verbose", action="store_true")
    p = sub.add_parser("transplant")
    p.add_argument("--scenario", default="drop-log-transplant")
    p.add_argument("--drop-log", required=True)
    p.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.rerecord and args.command:
        parser.error("--rerecord is used on its own")
    if not args.rerecord and not args.command:
        parser.error("give a command or --rerecord SCENARIO")

    if args.fixtures:
        global ENGINE_DIR
        ENGINE_DIR = os.path.realpath(args.fixtures)
    if args.command == "list":
        return cmd_list(args)
    if args.command == "scenarios":
        return cmd_scenarios(args)
    if args.command == "verify":
        return cmd_verify(args)
    temporary = None
    if not args.work:
        temporary = tempfile.mkdtemp(prefix="mct-gen-engine-")
        args.work = temporary
    os.makedirs(args.work, exist_ok=True)
    try:
        if args.rerecord:
            return cmd_generate(args, rerecord=args.rerecord)
        if args.command == "generate":
            return cmd_generate(args)
        if args.command == "check":
            return cmd_check(args)
        return cmd_transplant(args)
    finally:
        if temporary:
            shutil.rmtree(temporary, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
