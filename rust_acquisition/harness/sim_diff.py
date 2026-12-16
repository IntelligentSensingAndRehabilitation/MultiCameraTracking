#!/usr/bin/env python3
"""Simulated differential harness (plan §8 L-C, WP25): Python oracle O vs the Rust engine.

Both engines run the scenarios of ``fixtures/scenarios`` without hardware: O on ``fake_pyspin``
(through ``oracle/gen_engine.py``, under the §9.0 guards) and Rust on ``ScriptedSpin`` (the
``sim_engine`` binary, ``crates/acquisition-core/src/bin/sim_engine.rs``).  Every Rust run uses
``buffers.mode=parity`` unless a stage says otherwise.

Stages (``--stages``, default: all of them)::

    replay       E1-R: Rust consumes the committed oracle trace of every trial; sidecars must be
                 byte-identical, and records, the status+progress sequence, diagnostics, lane
                 (image-queue) sequences, grab-loop call counts and step results equal.  Also B7:
                 json_parser report parity of the Rust and oracle sidecars (tools/equiv).
    self-replay  A live Rust run records its own trace through ``Sched``; replaying that trace
                 must reproduce the run's sidecars, records, status sequence, lane sequences and
                 grab-loop counts byte for byte.
    free         E1-I: ``--runs`` (default 3) free runs per engine; every projection
                 (tools/equiv/project.py, Appendix A.4) must equal the committed fixture's.
    t1           T1(a) mode equivalence: a free run in ``buffers.mode=production`` gives the same
                 E1-I projection as parity when the precondition holds (max-frame trial, nothing
                 refused); the share of scenarios filtered out by the precondition is reported.
    t1b          T1(b): one shared ``Sched`` trace (recorded by a live parity run) is replayed in
                 ``buffers.mode=parity`` and in ``buffers.mode=production``; sidecars, records,
                 the status sequence, lane sequences, grab-loop counts and the metadata item and
                 admission sequences of every camera must be byte-identical.  Scenarios with a
                 blocking point (a stalled sink) are filtered out by the precondition.
    prod         A free run of every scenario in ``buffers.mode=production``, judged by the
                 invariants alone (the E1-I comparison of that run is T1(a), where it applies).
    t7           T7 drop-log transplant, on every max-frame scenario that qualifies: a production
                 run with the scripted camera drops removed, a small arena and a stalled encoder
                 sink reaches L3; the frames the recorder refused (``drop_log.json``) are
                 replayed through the oracle as camera drops (``gen_engine.py transplant``), and
                 the E1-I projections of the two runs must be equal.

The oracle-independent invariants (QA §6.1) are asserted on every Rust run of every stage, in
both buffer modes:

    I1  ``frame_id_cross_delta == 0`` on every row of a trial whose script is gap-free.
    I2  ``frame_id_cross_delta`` stays what it was on the first row through every gap of a
        recording max-frame trial with frame-skip recovery (each gap is filled with placeholders;
        refused frames are gaps, DV22).  In continuous mode Python's K44 is replicated in both
        modes (DV24 is deferred, plan §14 X3): there I2 is recorded as deferred, not asserted.
    I3  lane items = ``total_acquired`` - ``sink_dropped`` (plus frames put before a
        ``bad_frames`` exception).
    I4  per camera, the metadata items the grab thread published are consistent with the frame
        ids the camera delivered (``grab_audit.json``): every real item is an admitted delivered
        frame, in order, none twice; an admitted frame is without an item only where the engine
        counted a bad frame or an exception; a refused frame never has one; every placeholder
        lies in the gap between its real neighbours; and in a recording max-frame trial with
        recovery a gap of g ids holds exactly g placeholders (cut at ``max_frames``, K3).
    I5  the run ends within the deadline with the expected final status; handle balance zero.
    I6  zero heap allocations of the grab threads in engine code after the warm-up, counted per
        loop iteration by ``sim_engine``'s allocator in every live run that neither records nor
        replays a trace.  Iterations with an event that allocates by design (a console line, a
        gap, a throttled error, a diagnostic, a new segment) or a camera node read are counted
        separately and reported, not asserted.  The one-time allocations of the blocking path
        (crossbeam's blocking context and waiter list on a first full channel, parking_lot's
        parking data on a first contended lock) are recognized by backtrace, reported, and
        asserted against a per-thread bound instead of zero.
    I7  lane pushed = written, not truncated.

Node-op sub-logs: the Rust log is not textually equal to ``fake_pyspin``'s (one ``access`` entry
per check run, explicit lookups), so the E1-I comparison of that part is ``sim_engine``'s
``nodeops/verdict.json`` (``scripted::diff_oracle_log`` per phase against the fixture), not a
projection byte comparison.  The configure and reset phases are compared by WP21's own tests and
are reported here as skipped.

Hang-class scenarios (O hangs; Rust follows ``rust_expect.json``) have no finished oracle run:
they are run for self-replay, ``t1b``, ``prod`` and the invariants, and listed as ``hang-class``
for the E1 stages.  The self-replay stage checks the machine-readable clauses of their
``rust_expect.json`` (final status, aborted cameras, sidecars, records, ``trial_failed``, per-camera
video frame counts) on the live run.

Exit status: 0 all selected stages pass, 1 a difference, 2 usage or setup error.  Nothing here
touches hardware, DataJoint or a network port; outputs go to ``--work`` (a temporary directory
by default, removed at exit).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RUST_ROOT = os.path.normpath(os.path.join(HERE, ".."))
REPO_ROOT = os.path.normpath(os.path.join(RUST_ROOT, ".."))
ENGINE_DIR = os.path.join(RUST_ROOT, "fixtures", "engine")
FRAME_ID_MASK = (1 << 24) - 1

for _path in (REPO_ROOT, os.path.join(RUST_ROOT, "tools")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import rust_acquisition.oracle.guards  # noqa: E402,F401  (plan §9.0: before anything else)
from rust_acquisition.oracle import gen_engine  # noqa: E402


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


def find_sim_engine(explicit):
    if explicit:
        return explicit
    target = os.environ.get("CARGO_TARGET_DIR", os.path.join(RUST_ROOT, "target"))
    built = subprocess.run(["cargo", "build", "-q", "-p", "acquisition-core", "--bin", "sim_engine"],
                           cwd=RUST_ROOT, capture_output=True, text=True)
    if built.returncode != 0:
        raise SystemExit(f"sim_diff: cargo build of sim_engine failed:\n{built.stderr[-3000:]}")
    return os.path.join(target, "debug", "sim_engine")


#: Hang-class scenarios whose scenario never stops the trial (O hangs first).  The Rust run is
#: stopped after this many rows, as the scenario's ``rust_expect.json`` describes.
LIVE_STOP_ROWS = {"k41-records": 2200}  # DV23: "1100 segments (video_segment_len = 2), then stop"


def run_rust(binary, name, out, mode, deadline, record=False, traces=None, buffer_mode="parity", extra=()):
    """One sim_engine run.  Returns (outcome dict, problems)."""
    shutil.rmtree(out, ignore_errors=True)
    command = [binary, "--fixture", os.path.join(ENGINE_DIR, name), "--out", out, "--mode", mode,
               "--buffer-mode", buffer_mode, *extra]
    if name in LIVE_STOP_ROWS:
        command += ["--stop-unstopped-after-rows", str(LIVE_STOP_ROWS[name])]
    if record:
        command.append("--record")
    if traces:
        command += ["--traces", traces]
    started = time.monotonic()
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=deadline)
    except subprocess.TimeoutExpired:
        return None, [f"I5: sim_engine {mode} did not end within {deadline} s"]
    elapsed = time.monotonic() - started
    try:
        outcome = load(os.path.join(out, "outcome.json"))
    except (OSError, ValueError):
        return None, [f"sim_engine {mode} exit {done.returncode} without an outcome: {done.stderr[-800:]}"]
    if outcome.get("kind") != "completed":
        return outcome, [f"sim_engine {mode}: {outcome.get('error')}"]
    summary = outcome["summary"]
    problems = [f"sim_engine {mode}: {p}" for p in summary.get("problems", [])]
    facts = _fixture_facts(name)
    want_status = "Idle" if facts["kind"] == "hang" else facts["final_status"]
    if want_status is not None and summary.get("final_status") != want_status:
        problems.append(f"I5: final status {summary.get('final_status')!r}, expected {want_status!r} "
                        f"({'DV: no hang' if facts['kind'] == 'hang' else 'the oracle final status'})")
    if not summary.get("handle_balance_zero"):
        problems.append(f"handle balance not zero: {summary.get('handle_balance')}")
    outcome["elapsed_s"] = round(elapsed, 2)
    return outcome, problems


def trial_dirs(run_dir):
    root = os.path.join(run_dir, "trials")
    return [(int(k), os.path.join(root, k)) for k in sorted(os.listdir(root), key=int)] if os.path.isdir(root) else []


def sidecars_of(trial_dir):
    sdir = os.path.join(trial_dir, "sidecars")
    return sorted(os.listdir(sdir)) if os.path.isdir(sdir) else []


# -------------------------------------------------------------------------------------------
# Oracle-independent invariants (QA §6.1), on a Rust run directory
# -------------------------------------------------------------------------------------------

#: Scripted camera events after which a recording max-frame trial with recovery still has
#: contiguous ids on every camera once the gaps are filled (the I2 precondition).
ID_CONTIGUOUS_EVENTS = {"drop", "stall"}
#: Grab-thread exits that never leave a frame half-processed.
CLEAN_GRAB_EXITS = ("Some(MaxFrames)", "Some(Stop)", "Some(Disconnected)", "Some(StreamAborted)")


def _i4_camera(where, cam, counters, crashes, grab_exit, exact_fill, max_frames, wrapping):
    """I4 for one camera of one trial (``cam``: its ``grab_audit.json`` entry)."""
    if cam.get("tap_overflow"):
        return [f"I4: {where}: the tap's event buffer overflowed; the camera could not be checked"]
    problems = []
    if cam.get("admissions_unmapped"):
        problems.append(f"I4: {where}: {cam['admissions_unmapped']} admission(s) without a delivered image")
    admitted = [fid for fid, word in cam["admissions"] if word != "refused"]
    refused = {fid for fid, word in cam["admissions"] if word == "refused"}
    meta = cam["meta"]
    real = [(at, fid) for at, (fid, placeholder) in enumerate(meta) if not placeholder]
    # Every real item is an admitted delivered frame, in delivery order, none twice.
    lost, cursor, in_order = [], 0, True
    for _, fid in real:
        while cursor < len(admitted) and admitted[cursor] != fid:
            lost.append(admitted[cursor])
            cursor += 1
        if cursor == len(admitted):
            what = "a refused frame" if fid in refused else "not an admitted delivered frame (or out of order, or twice)"
            problems.append(f"I4: {where}: a metadata item was published for frame id {fid}, which is {what}")
            in_order = False
            break
        cursor += 1
    if not in_order:
        return problems
    lost += admitted[cursor:]
    # An admitted frame is without an item only where the engine counted why.
    if cam.get("meta_closed_after") is None and counters is not None:
        allowed = (counters.get("bad_frames", 0) + counters.get("exceptions", 0) + crashes
                   + (0 if grab_exit in CLEAN_GRAB_EXITS else 1))
        if len(lost) > allowed:
            problems.append(f"I4: {where}: {len(lost)} admitted frame(s) without a metadata item (ids {lost[:5]}), "
                            f"the engine accounts for {allowed}")
    if wrapping:
        return problems  # scripted id jumps: positions cannot be derived from ids
    lost_ids = set(lost)
    for (at_a, a), (at_b, b) in zip(real, real[1:]):
        between = [fid for fid, _ in meta[at_a + 1:at_b]]
        gap = b - a - 1
        if gap < 0:
            if between:
                problems.append(f"I4: {where}: {len(between)} placeholder(s) in the negative gap {a} -> {b}")
            continue
        if any(not a < fid < b for fid in between) or len(set(between)) != len(between):
            problems.append(f"I4: {where}: placeholders {between[:5]} do not lie one each in the gap {a} -> {b}")
            continue
        if len(between) > gap:
            problems.append(f"I4: {where}: {len(between)} placeholders in a gap of {gap} ({a} -> {b})")
        elif exact_fill and not any(a < fid < b for fid in lost_ids):
            want = min(gap, max_frames - (at_a + 1))  # K3: the fill stops at max_frames
            if len(between) != want:
                problems.append(f"I4: {where}: the gap {a} -> {b} holds {len(between)} placeholder(s), expected {want}")
    if real:
        # After the last real item a placeholder is a frame the recorder refused (a refusal run
        # that reaches the end of the trial), or lies in a gap that a later delivered frame
        # revealed and whose own item was not published (K3: the fill reached max_frames; the
        # metadata channel closed; the frame was refused).
        trailing = [fid for fid, _ in meta[real[-1][0] + 1:]]
        last_delivered = max(cam["delivered"], default=real[-1][1])
        stray = [fid for fid in trailing if fid not in refused and not real[-1][1] < fid < last_delivered]
        if stray or len(set(trailing)) != len(trailing):
            problems.append(f"I4: {where}: {len(trailing)} placeholder(s) after the last real item, of which "
                            f"{stray[:5]} are neither refused frames nor in a gap before a delivered frame")
        leading = [fid for fid, _ in meta[:real[0][0]]]
        if leading:
            problems.append(f"I4: {where}: {len(leading)} placeholder(s) before the first real item")
    elif meta:
        problems.append(f"I4: {where}: {len(meta)} placeholder(s) and no real item")
    return problems


def _nonzero_delta(row):
    """Is one row of ``frame_id_cross_delta`` non-zero?  (``{serial: delta}``; a list or a number
    in older sidecars.)"""
    if isinstance(row, dict):
        return any(row.values())
    if isinstance(row, (list, tuple)):
        return any(row)
    return bool(row)


def invariants(run_dir, name, stats=None, transplant=False):
    """I1-I4, I6, I7 on a Rust run directory (I5 is ``run_rust``).  ``stats`` collects coverage.

    ``transplant``: the run is the Rust half of T7 (scripted drops removed, a sink stalled); its
    gaps are the recorder's refusals.
    """
    problems = []
    stats = stats if stats is not None else {}
    count = lambda key, n=1: stats.__setitem__(key, stats.get(key, 0) + n)  # noqa: E731
    facts = _fixture_facts(name)
    for k, tdir in trial_dirs(run_dir):
        trial = load(os.path.join(tdir, "trial.json"))
        step = facts["steps"][trial["step"]] if trial.get("step") is not None else {}
        names = sidecars_of(tdir)
        docs = [load(os.path.join(tdir, "sidecars", n)) for n in names]
        final = docs[-1] if docs else {}
        summary = final.get("camera_error_summary") or {}
        audit_path = os.path.join(tdir, "grab_audit.json")
        audit = load(audit_path) if os.path.isfile(audit_path) else None
        # What the recorder refused (DV22), as the tap on `Sched::admission` saw it; the engine's
        # own counters are not consulted.  Parity never refuses.
        refused = {s: len(c["refused"]) for s, c in (audit or {"cameras": {}})["cameras"].items() if c["refused"]}
        if refused and trial.get("buffer_mode") == "parity":
            problems.append(f"trial {k}: buffers.mode=parity refused frames ({refused}); parity always admits")
        # I1's precondition "all cameras deliver contiguous IDs" is read from the scenario
        # script: nothing scripted on any camera, no harness fault, no intervention.  A frame
        # the recorder refused is a gap like a camera's: that trial is I2's.
        if facts["gap_free"] and not transplant and not refused:  # I1
            count("i1_trials")
            for sidecar, doc in zip(names, docs):
                # A.3 compaction drops the key when every row is zero; a row is {serial: delta}.
                bad = [i for i, v in enumerate(doc.get("frame_id_cross_delta") or []) if _nonzero_delta(v)]
                if bad:
                    problems.append(f"I1: trial {k} {sidecar}: frame_id_cross_delta != 0 at rows {bad[:5]}")
        # I2: the gaps of a recording max-frame trial with recovery are all filled.
        recovering = (step.get("op") == "start" and step.get("record", True)
                      and step.get("frame_skip_recovery", True) and not facts["continuous"])
        if docs and facts["ids_contiguous"] and step.get("op") == "start":
            if not recovering:
                if facts["continuous"] and (transplant or facts["has_gaps"] or refused):
                    count("i2_deferred_trials")  # K44 replicated; DV24 is deferred (plan §14 X3)
            elif transplant or facts["has_gaps"] or refused:
                count("i2_trials")
                deltas = [v for doc in docs for v in (doc.get("frame_id_cross_delta") or [])]
                bad = [i for i, v in enumerate(deltas) if v != deltas[0]]
                if bad:
                    problems.append(f"I2: trial {k}: frame_id_cross_delta leaves its first-row value "
                                    f"{deltas[0]} at rows {bad[:5]} ({deltas[bad[0]]})")
        for serial, counters in summary.items():  # I3, I7
            items = (trial.get("lane_items") or {}).get(serial)
            if items is None or serial in facts["failed_lanes"]:
                continue  # a lane whose file cannot be opened (DV19) holds no frames
            dropped = (trial.get("sink_dropped") or {}).get(serial) or 0
            want = counters.get("total_acquired", 0) - dropped
            # §6.5 model exception: a frame put on the lane before its grab iteration raised
            # (counted as bad_frames/exceptions, or an injected crash that is counted nowhere).
            extra = counters.get("bad_frames", 0) + counters.get("exceptions", 0) + facts["crashes"].get(serial, 0)
            if not want <= items <= want + extra:
                problems.append(f"I3: trial {k} {serial}: {items} lane items, total_acquired - sink_dropped = {want}"
                                f" (+{extra} frames put before an exception allowed)")
            pushed = (trial.get("lane_frames_pushed") or {}).get(serial)
            written = (trial.get("lane_frames_written") or {}).get(serial)
            if pushed is not None and (pushed != written or pushed != items):
                problems.append(f"I7: trial {k} {serial}: pushed {pushed}, written {written}, received {items}")
            if (trial.get("lane_truncated") or {}).get(serial):
                problems.append(f"I7: trial {k} {serial}: lane truncated")
        if audit is None:
            if trial.get("cam_serials"):
                problems.append(f"I4/I6: trial {k}: no grab_audit.json")
            continue
        for serial, cam in audit["cameras"].items():
            count("i4_cameras")
            problems += _i4_camera(
                f"trial {k} {serial}", cam, summary.get(serial) if summary else None,
                facts["crashes"].get(serial, 0), (trial.get("grab_exits") or {}).get(serial),
                exact_fill=recovering and facts["ids_contiguous"], max_frames=int(step.get("max_frames", 20)),
                wrapping=serial in facts["wrapping"])
            allocations = cam["allocations"]
            if audit["i6_judged"]:  # I6
                count("i6_cameras")
                count("i6_plain_iterations", allocations["plain_iterations"])
                count("i6_event_iterations", allocations["event_iterations"])
                count("i6_node_iterations", allocations["node_iterations"])
                count("i6_event_allocations", allocations["event_allocations"])
                count("i6_node_allocations", allocations["node_allocations"])
                if allocations["plain_allocations"]:
                    first = allocations["first_offender"] or {}
                    problems.append(
                        f"I6: trial {k} {serial}: {allocations['plain_allocations']} grab-thread allocation(s) in "
                        f"{allocations['plain_iterations']} steady-state iteration(s) after the warm-up; the first "
                        f"in iteration {first.get('iteration')} ({first.get('allocations')} call(s)); "
                        f"backtraces in {os.path.join(tdir, 'grab_audit.json')} (offender_traces)")
                # Not zero, and reported: the one-time allocations of the blocking path (the
                # context a thread blocks with on a full channel, a channel's list of waiting
                # senders, a thread's parking data on a contended lock), which sim_engine
                # recognizes by their backtrace.  Bounded per thread and trial; more is a finding.
                lazy = allocations["lazy_blocking_allocations"]
                count("i6_lazy_allocations", lazy)
                count("i6_lazy_cameras", 1 if lazy else 0)
                if lazy > I6_LAZY_BLOCKING_BOUND:
                    problems.append(
                        f"I6: trial {k} {serial}: {lazy} blocking-path allocation(s) in steady-state "
                        f"iterations, more than the one-time bound of {I6_LAZY_BLOCKING_BOUND}")
    return problems


# -------------------------------------------------------------------------------------------
# Stage: replay (E1-R) and B7
# -------------------------------------------------------------------------------------------

def _strip_envelope(envelope):
    return {k: envelope.get(k) for k in ("level", "code", "message", "details", "remediation") if k in envelope}


#: Scenario steps that act on the rig or the harness, not on the engine: only their order counts.
HARNESS_OPS = ("kill_camera", "remove_camera", "restore_camera", "enumerate", "set_salt", "stop")


def _step_view(step):
    if step.get("op") in HARNESS_OPS:
        return {"op": step["op"]}
    return {k: step[k] for k in ("op", "returned", "raised") if k in step} | (
        {"raised": {k: step["raised"].get(k) for k in ("type", "message")}} if "raised" in step else {})


_FACTS = {}


def _fixture_facts(name):
    """Scenario facts the checks need, all read from the committed scenario (never from a run)."""
    if name not in _FACTS:
        _FACTS[name] = _read_fixture_facts(name)
    return _FACTS[name]


def _read_fixture_facts(name):
    fixture = os.path.join(ENGINE_DIR, name)
    scenario = load(os.path.join(fixture, "scenario.json"))
    harness = load(os.path.join(fixture, "MANIFEST.json")).get("harness") or {}
    cameras = (scenario.get("rig") or {}).get("cameras") or []
    interventions = any(s.get("op") in ("kill_camera", "remove_camera") or s.get("during") for s in scenario["steps"])
    kinds = {e["kind"] for c in cameras for e in c.get("events", [])}
    failed_lanes = {str(e["path"]).rsplit(".", 2)[-2] for e in harness.get("precreate", []) if "." in str(e["path"])}
    status = load(os.path.join(fixture, "status.json"))
    last = [e["status"] for e in status if e.get("kind") == "status"]
    crashes = {}
    for spec in list(harness.get("release_raise", [])) + list(harness.get("acq_put_raise", [])):
        crashes[str(spec["serial"])] = crashes.get(str(spec["serial"]), 0) + 1
    return {"gap_free": not any(c.get("events") for c in cameras) and not harness and not interventions,
            "failed_lanes": failed_lanes, "crashes": crashes, "kind": load(os.path.join(fixture, "outcome.json"))["kind"],
            "final_status": last[-1] if last else None,
            "scenario": scenario, "steps": scenario["steps"], "harness": harness,
            "continuous": (scenario.get("config") or {}).get("acquisition-type") == "continuous",
            # After the gaps are filled every camera's ids are contiguous: only drops and stalls
            # are scripted, nothing is injected but a sink stall, nobody intervenes.
            "ids_contiguous": kinds <= ID_CONTIGUOUS_EVENTS and not (set(harness) - {"sink_stall"}) and not interventions,
            "has_gaps": "drop" in kinds or bool(harness.get("sink_stall")),
            "wrapping": {str(c["serial"]) for c in cameras if any(e["kind"] == "frame_id" for e in c.get("events", []))}}


def compare_with_fixture(name, out, replayed, fixture=None):
    """Rust run directory vs the committed oracle fixture (or another oracle run directory in the
    fixture layout).  ``replayed``: E1-R comparisons apply."""
    fixture = fixture or os.path.join(ENGINE_DIR, name)
    problems, counts = [], {"sidecars": 0, "trials": 0, "lane_items": 0}
    golden_steps, steps = load(os.path.join(fixture, "steps.json")), load(os.path.join(out, "steps.json"))
    if replayed:
        for g, r in zip(golden_steps, steps):
            if _step_view(g) != _step_view(r):
                problems.append(f"step {g['step']} ({g['op']}): rust {json.dumps(_step_view(r))[:300]} vs "
                                f"oracle {json.dumps(_step_view(g))[:300]}")
        if len(golden_steps) != len(steps):
            problems.append(f"{len(steps)} steps, the oracle ran {len(golden_steps)}")
        if load(os.path.join(out, "status.json")) != load(os.path.join(fixture, "status.json")):
            problems.append("status/progress sequence differs from the oracle's")
    key = lambda e: json.dumps(_strip_envelope(e), sort_keys=True)  # noqa: E731
    got = sorted(key(e) for e in load(os.path.join(out, "diagnostics.json")))
    want = sorted(key(e) for e in load(os.path.join(fixture, "diagnostics.json")))
    if got != want:
        problems.append(f"diagnostic multiset differs: rust {got[:3]} vs oracle {want[:3]}")
    for phase, verdict in load(os.path.join(out, "nodeops", "verdict.json")).items():
        if verdict.get("equal") is False:
            problems.append(f"node-op sub-log {verdict.get('difference', phase)[:400]}")
    if replayed:
        grab = load(os.path.join(out, "nodeops", "grab_counts.json"))
        for serial, mine in grab.items():
            path = os.path.join(fixture, "nodeops", f"{serial}.grab.jsonl.gz")
            theirs = {}
            if os.path.isfile(path):
                for line in gen_engine.read_gz(path).splitlines():
                    op = json.loads(line)["op"]
                    theirs[op] = theirs.get(op, 0) + 1
            for op in ("GetNextImage", "Release"):
                if mine.get(op, 0) != theirs.get(op, 0):
                    problems.append(f"grab-loop {op} count of {serial}: rust {mine.get(op, 0)}, oracle {theirs.get(op, 0)}")
    for k, tdir in trial_dirs(fixture):
        rdir = os.path.join(out, "trials", str(k))
        info = load(os.path.join(tdir, "trial.json"))
        if not os.path.isdir(rdir):
            if info.get("cam_serials"):
                problems.append(f"trial {k}: no Rust trial directory")
            continue
        counts["trials"] += 1
        if not replayed:
            continue
        if sidecars_of(rdir) != sidecars_of(tdir):
            problems.append(f"trial {k}: sidecars {sidecars_of(rdir)}, the oracle wrote {sidecars_of(tdir)}")
            continue
        for sidecar in sidecars_of(tdir):
            a, b = read_bytes(os.path.join(rdir, "sidecars", sidecar)), read_bytes(os.path.join(tdir, "sidecars", sidecar))
            if a != b:
                at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                problems.append(f"trial {k}: sidecar {sidecar} differs at byte {at}")
            counts["sidecars"] += 1
        gq, rq = os.path.join(tdir, "image_queue"), os.path.join(rdir, "image_queue")
        failed_lanes = _fixture_facts(name)["failed_lanes"]
        for file in sorted(os.listdir(gq)) if os.path.isdir(gq) else []:
            if file[:-len(".json")] in failed_lanes:
                continue  # DV19: this camera's video cannot be opened; the lane fails
            want_q = load(os.path.join(gq, file))
            got_q = load(os.path.join(rq, file)) if os.path.isfile(os.path.join(rq, file)) else []
            norm = lambda q: [v & FRAME_ID_MASK if isinstance(v, int) else v for v in q]  # noqa: E731
            # A frame too small to carry a pixel code decodes on neither side.
            if len(got_q) != len(want_q) or any(
                    a != b and "undecodable" not in (a, b) for a, b in zip(norm(got_q), norm(want_q))):
                problems.append(f"trial {k}: lane sequence {file} differs ({len(got_q)} vs {len(want_q)} items)")
            counts["lane_items"] += len(want_q)
    return problems, counts


def parser_parity(name, out):
    """B7: json_parser report text of the Rust sidecars equals that of the oracle's."""
    problems, checked = [], 0
    for k, tdir in trial_dirs(os.path.join(ENGINE_DIR, name)):
        a, b = os.path.join(out, "trials", str(k), "sidecars"), os.path.join(tdir, "sidecars")
        if not (os.path.isdir(a) and os.path.isdir(b) and os.listdir(b)):
            continue
        done = subprocess.run([sys.executable, os.path.join(RUST_ROOT, "tools", "equiv"), "parser-parity", a, b],
                              cwd=REPO_ROOT, capture_output=True, text=True)
        checked += 1
        if done.returncode == 2:
            # json_parser itself raises on some sidecars (for example one camera: an empty
            # reduction).  Parity then means it raises the same error on the oracle's files.
            one = lambda d: subprocess.run(  # noqa: E731
                [sys.executable, os.path.join(RUST_ROOT, "tools", "equiv"), "parser-parity", d],
                cwd=REPO_ROOT, capture_output=True, text=True)
            ra, rb = one(a), one(b)
            tail = lambda r, d: (r.stdout + r.stderr).replace(d, "<dir>").strip()[-300:]  # noqa: E731
            if ra.returncode == rb.returncode == 2 and tail(ra, a) == tail(rb, b):
                continue
        if done.returncode != 0:
            problems.append(f"B7 trial {k}: parser-parity exit {done.returncode}: {(done.stdout + done.stderr)[-400:]}")
    return problems, checked


# -------------------------------------------------------------------------------------------
# Stage: self-replay
# -------------------------------------------------------------------------------------------

def _audit_sequences(path):
    """The interleaving-independent part of a ``grab_audit.json``: what every grab thread was
    given, decided and published, in order."""
    return {serial: {key: cam[key] for key in ("delivered", "admissions", "meta", "meta_end", "lane_puts")}
            for serial, cam in load(path)["cameras"].items()}


def compare_self_replay(live, replayed, what=("the live run", "its replay"), metadata_items=False):
    """Byte equality of two Rust runs driven by one ``Sched`` trace.  ``metadata_items``: also the
    per-camera metadata item and admission sequences (T1(b))."""
    problems, files = [], 0
    between = f"between {what[0]} and {what[1]}"
    pairs = [("status.json", True), ("diagnostics.json", False), ("nodeops/grab_ok_counts.json", True),
             ("steps.json", True)]
    for k, tdir in trial_dirs(live):
        rel = os.path.join("trials", str(k))
        pairs += [(os.path.join(rel, "sidecars", s), True) for s in sidecars_of(tdir)]
        pairs.append((os.path.join(rel, "records.json"), True))
        qdir = os.path.join(tdir, "image_queue")
        pairs += [(os.path.join(rel, "image_queue", q), True) for q in (sorted(os.listdir(qdir)) if os.path.isdir(qdir) else [])]
        if sidecars_of(os.path.join(replayed, rel)) != sidecars_of(tdir):
            problems.append(f"trial {k}: {what[1]} wrote {sidecars_of(os.path.join(replayed, rel))}, "
                            f"{what[0]} {sidecars_of(tdir)}")
        if metadata_items:
            a, b = (os.path.join(d, rel, "grab_audit.json") for d in (live, replayed))
            if os.path.isfile(a) != os.path.isfile(b):
                problems.append(f"{rel}/grab_audit.json: only in one of the two runs")
            elif os.path.isfile(a):
                files += 1
                one, other = _audit_sequences(a), _audit_sequences(b)
                for serial in sorted(set(one) | set(other)):
                    for key in ("delivered", "admissions", "meta", "meta_end", "lane_puts"):
                        if (one.get(serial) or {}).get(key) != (other.get(serial) or {}).get(key):
                            problems.append(f"trial {k} {serial}: the grab thread's `{key}` sequence differs {between}")
    for rel, ordered in pairs:
        a, b = os.path.join(live, rel), os.path.join(replayed, rel)
        if not os.path.isfile(a) and not os.path.isfile(b):
            continue
        if not (os.path.isfile(a) and os.path.isfile(b)):
            problems.append(f"{rel}: only in one of the two runs")
            continue
        files += 1
        if ordered:
            if read_bytes(a) != read_bytes(b):
                problems.append(f"{rel}: bytes differ {between}")
        elif sorted(json.dumps(e, sort_keys=True) for e in load(a)) != sorted(json.dumps(e, sort_keys=True) for e in load(b)):
            problems.append(f"{rel}: multiset differs {between}")
    return problems, files


# -------------------------------------------------------------------------------------------
# Stage: free (E1-I)
# -------------------------------------------------------------------------------------------

def _without_nodeops(projection):
    projection = copy.deepcopy(projection)
    projection.pop("nodeops_cst", None)
    projection["parts"] = [p for p in projection.get("parts", []) if p != "nodeops_cst"]
    if "diagnostics" in projection:
        projection["diagnostics"] = sorted(
            json.dumps(_strip_envelope(json.loads(e)), sort_keys=True) for e in projection["diagnostics"])
    return projection


def e1i_of(run_dir, name, entry, reference=None):
    """The E1-I projection of a run directory, as ``gen_engine.e1i_projection`` builds it, minus
    the node-op part (see the module docstring).  Trial flags come from the committed fixture, or
    from ``reference`` (another oracle run in the fixture layout)."""
    project = gen_engine._project_module()
    out = {"run": _without_nodeops(project.project_run(run_dir)), "trials": []}
    for k, tdir in trial_dirs(reference or os.path.join(ENGINE_DIR, name)):
        info = load(os.path.join(tdir, "trial.json"))
        raced = info["stop_raced"] or info["ended_by"] == "deadline"
        rows = (entry.get("rows") or {}).get(k, (entry.get("rows") or {}).get(str(k)))
        rdir = os.path.join(run_dir, "trials", str(k))
        if not os.path.isdir(rdir):
            out["trials"].append({"trial": k, "missing": True})
            continue
        projection = project.project_run(rdir, rows=rows if raced else None,
                                         video_sequences=entry.get("video_sequences", not raced))
        if "video_sequences" in projection:
            # A lane whose file cannot be opened (DV19) is left out: O's sequence is what was put
            # on its queue, Rust's is what the failed sink accepted.
            failed = _fixture_facts(name)["failed_lanes"]
            projection["video_sequences"] = {s: [v & FRAME_ID_MASK if isinstance(v, int) else v for v in q]
                                             for s, q in projection["video_sequences"].items() if s not in failed}
        if raced:
            projection = gen_engine._reduce_stop_raced(projection, rows)
        out["trials"].append({"trial": k, "stop_raced": raced, "projection": _without_nodeops(projection)})
    return out


def compare_e1i(label, got, want):
    difference = gen_engine.first_difference(want, got)
    return [f"E1-I {label}: {difference}"] if difference else []


# -------------------------------------------------------------------------------------------
# Hang-class scenarios: the machine-readable clauses of rust_expect.json
# -------------------------------------------------------------------------------------------

def check_rust_expect(name, run_dir):
    """The clauses of ``rust_expect.json`` this harness can read, on a live Rust run.

    Checked: ``final_status`` and ``hang: false`` (also I5), ``aborted_cameras``, ``sidecars``
    (``none`` or ``written (N rows ...)``), ``records: []``, ``trial_failed`` and the per-camera
    ``videos`` frame counts.  The prose clauses (stop mechanics, coupling, MKV contents) belong to
    the engine's own tests.  Nothing in these files requires the deferred DV24/DV25b/DV27.
    """
    path = os.path.join(ENGINE_DIR, name, "rust_expect.json")
    if not os.path.isfile(path):
        return [], 0
    document = load(path)
    expect = document.get("rust") or {}
    if (document.get("python_oracle") or {}).get("outcome_kind") != "hang":
        return [], 0
    problems, clauses = [], 0
    outcome = load(os.path.join(run_dir, "outcome.json"))
    steps = load(os.path.join(run_dir, "steps.json"))
    trials = trial_dirs(run_dir)
    last = load(os.path.join(trials[-1][1], "trial.json")) if trials else {}
    last_dir = trials[-1][1] if trials else None
    started = [s for s in steps if s.get("op") in ("start", "validate_sync")]
    if "final_status" in expect:
        clauses += 1
        if outcome["summary"].get("final_status") != expect["final_status"]:
            problems.append(f"rust_expect final_status: {outcome['summary'].get('final_status')!r}, "
                            f"expected {expect['final_status']!r}")
    if "aborted_cameras" in expect:
        clauses += 1
        if sorted(last.get("aborted_cameras") or []) != sorted(expect["aborted_cameras"]):
            problems.append(f"rust_expect aborted_cameras: {last.get('aborted_cameras')}, expected {expect['aborted_cameras']}")
    sidecars = sidecars_of(last_dir) if last_dir else []
    if isinstance(expect.get("sidecars"), str):
        clauses += 1
        text = expect["sidecars"]
        if text.startswith("none"):
            if sidecars:
                problems.append(f"rust_expect sidecars: none expected, the run wrote {sidecars}")
        elif text.startswith(("written", "one per segment")):
            rows = sum(len(load(os.path.join(last_dir, "sidecars", n)).get("timestamps") or []) for n in sidecars)
            wanted = re.match(r"written \((\d+) rows", text)
            if not sidecars:
                problems.append(f"rust_expect sidecars: {text!r}, the run wrote none")
            elif wanted and rows < int(wanted.group(1)):
                problems.append(f"rust_expect sidecars: {rows} rows, expected at least {wanted.group(1)} ({text!r})")
    if expect.get("records") == []:
        clauses += 1
        records_path = os.path.join(last_dir, "records.json") if last_dir else ""
        if os.path.isfile(records_path) and load(records_path):
            problems.append(f"rust_expect records: [] expected, the run has {len(load(records_path))}")
    if "trial_failed" in expect and started:
        clauses += 1
        raised = started[-1].get("raised")
        want = expect["trial_failed"]
        if want is None:
            if raised:
                problems.append(f"rust_expect trial_failed: null expected, the step raised {raised}")
        else:
            # `trial_failed` is the API's message: "Recording failed: " + the engine error.
            message = "Recording failed: " + re.sub(r"'[^']*\.json'", "'<recording base>.json'",
                                                    (raised or {}).get("message", ""))
            accepted = [want["message"]]
            if any(f.get("errno") == "ENOSPC" for f in _fixture_facts(name)["scenario"].get("faults") or []):
                # sim_engine makes ENOSPC by a write to /dev/full, and a write error names no
                # file (in Python as in Rust); O's harness raised it from open(), which does.
                accepted.append(want["message"].replace(": '<recording base>.json'", ""))
            if not raised or raised.get("type") != want["exception_type"] or message not in accepted:
                problems.append(f"rust_expect trial_failed: {raised}, expected {want}")
    if isinstance(expect.get("videos"), dict):
        for serial, text in expect["videos"].items():
            frames = re.search(r"(\d+) frames", text)
            if not frames:
                continue
            clauses += 1
            items = (last.get("lane_items") or {}).get(serial)
            if items != int(frames.group(1)):
                problems.append(f"rust_expect videos {serial}: {items} lane items, expected {text!r}")
    return problems, clauses


# -------------------------------------------------------------------------------------------
# Stage: t7 (drop-log transplant)
# -------------------------------------------------------------------------------------------

def t7_plan(name):
    """The Rust half of the transplant for ``name``: ``(extra sim_engine arguments, None)``, or
    ``(None, reason)`` when the scenario does not qualify.  Decided from the scenario alone.

    Qualifies: a finished oracle run with exactly one recording max-frame trial of at least 12
    frames, nobody intervening, nothing injected, real-time pacing, and no scripted camera event
    other than drops (which the transplant replaces).
    """
    facts = _fixture_facts(name)
    scenario = facts["scenario"]
    starts = [s for s in facts["steps"] if s.get("op") == "start"]
    cameras = (scenario.get("rig") or {}).get("cameras") or []
    kinds = {e["kind"] for c in cameras for e in c.get("events", [])}
    pacing = (scenario.get("rig") or {}).get("pacing") or {}
    if facts["kind"] != "return":
        return None, "the oracle run does not finish"
    if facts["continuous"]:
        return None, "not a max-frame scenario"
    if len(starts) != 1 or any(s.get("op") == "validate_sync" for s in facts["steps"]):
        return None, "not exactly one trial"
    start = starts[0]
    if not start.get("record", True):
        return None, "the trial does not record (no lane, nothing to refuse)"
    if facts["harness"] or any(key in start for key in ("during", "stop_after_rows", "stop_after_s")) or any(
            s.get("op") in ("kill_camera", "remove_camera", "restore_camera", "stop") for s in facts["steps"]):
        return None, "an injected fault, a stop or an intervention"
    if kinds - {"drop"}:
        return None, f"scripted camera events other than drops ({sorted(kinds - {'drop'})})"
    if pacing.get("mode") != "realtime" or not pacing.get("rate_hz"):
        return None, "the rig is not paced in real time"
    frames = int(start.get("max_frames", 20))
    if frames < 12:
        return None, f"too short ({frames} frames) for a refusal run that ends inside the trial"
    rate = float(pacing["rate_hz"])
    fps = float(((scenario.get("config") or {}).get("acquisition-settings") or {}).get("frame_rate") or 30)
    slabs = 3 if frames < 40 else (6 if frames < 80 else 12)
    serials = [str(c["serial"]) for c in cameras]
    # (lane, items written before the sink pauses, frames the recorder should then refuse)
    stalls = [(serials[1 % len(serials)], max(2, frames // 5), max(2, frames // 5))]
    if frames >= 60 and len(serials) >= 3:
        stalls.append((serials[2], 3 * frames // 5, max(1, frames // 12)))
    extra = ["--strip-drops", "--buffer-params",
             f"slack_seconds={(slabs - 0.5) / fps:.6f},min_slack_seconds={0.5 / fps:.6f},spare_slabs=0,"
             f"hysteresis_s={1.0 / fps:.6f}"]
    for serial, after, refused in stalls:
        # The pause lasts until the arena has filled and `refused` more frames have arrived.
        extra += ["--sink-stall", f"{serial}:{after}:{(slabs + refused + 0.5) / rate:.6f}"]
    return extra, None


def sensor_frames(name, drop_log):
    """A Rust ``drop_log.json`` (frame ids) in the oracle's unit: 1-based sensor frame numbers."""
    first = {str(c["serial"]): int(c.get("first_frame_id", 1))
             for c in (_fixture_facts(name)["scenario"].get("rig") or {}).get("cameras") or []}
    return {serial: [fid - first.get(serial, 1) + 1 for fid in ids] for serial, ids in drop_log.items()}


# -------------------------------------------------------------------------------------------
# Driver
# -------------------------------------------------------------------------------------------

STAGES = ("replay", "self-replay", "free", "t1", "t1b", "prod", "t7")
#: I6: the one-time allocation calls of the blocking path a grab thread may make in one trial:
#: crossbeam's blocking context (one per message type: metadata, lane), the waiter list of each
#: of its two channels, and parking_lot's per-thread parking data with the table growth (2).
I6_LAZY_BLOCKING_BOUND = 6
#: The production replay of T1(b).  A replay is unpaced, and the production arena is sized in
#: seconds of the configured frame rate (14 slabs at 1 fps), so the default arena could bind for
#: reasons that have nothing to do with the trace.  The precondition of T1 is that neither mode
#: reaches L3: the arena is bounded by memory instead (384 MiB of pixels over the rig, thousands
#: of slabs per camera), which no scenario's backlog approaches.
T1B_PRODUCTION = ["--expand-zero-runs", "--memory-bytes", str(1 << 29), "--buffer-params",
                  "slack_seconds=100000,lag_max_s=1000000,headroom_bytes=0"]


class Harness:
    def __init__(self, args, index):
        self.args, self.index = args, index
        self.binary = find_sim_engine(args.sim_engine)
        self.oracle_dir = None

    def oracle(self):
        if self.oracle_dir is None:
            self.oracle_dir = gen_engine.ensure_oracle(self.args)
        return self.oracle_dir

    def scenario(self, name):
        entry = self.index["scenarios"][name]
        fixture = os.path.join(ENGINE_DIR, name)
        kind = load(os.path.join(fixture, "outcome.json"))["kind"]
        deadline = float(load(os.path.join(fixture, "scenario.json")).get("deadline_s", 120)) + 60
        work = os.path.join(self.args.work, "sim", name)
        result = {"kind": kind, "stages": {}}
        stages = self.args.stages
        production = {}  # the production-mode free run, shared by t1 and prod

        def production_run():
            if not production:
                out, stats = os.path.join(work, "production"), {}
                _, problems = run_rust(self.binary, name, out, "free", deadline, buffer_mode="production")
                if not problems:
                    problems = invariants(out, name, stats)
                production.update(out=out, problems=problems, stats=stats)
            return production

        try:
            if "replay" in stages:
                if kind == "hang":
                    result["stages"]["replay"] = {"status": "hang-class"}
                else:
                    out, stats = os.path.join(work, "replay"), {}
                    _, problems = run_rust(self.binary, name, out, "replay", deadline)
                    counts, b7 = {}, 0
                    if not problems:
                        more, counts = compare_with_fixture(name, out, replayed=True)
                        problems += more + invariants(out, name, stats)
                        more, b7 = parser_parity(name, out)
                        problems += more
                    result["stages"]["replay"] = {"status": "fail" if problems else "pass", "problems": problems,
                                                  "b7_trials": b7, "inv": stats, **counts}
            if "self-replay" in stages:
                live, again, stats = os.path.join(work, "live"), os.path.join(work, "self"), {}
                _, problems = run_rust(self.binary, name, live, "free", deadline, record=True)
                files = clauses = 0
                if not problems:
                    problems += invariants(live, name, stats)
                    more, clauses = check_rust_expect(name, live)
                    problems += more
                    _, more = run_rust(self.binary, name, again, "replay", deadline, traces=live)
                    problems += more
                    if not more:
                        more, files = compare_self_replay(live, again)
                        problems += more + invariants(again, name, stats)
                result["stages"]["self-replay"] = {"status": "fail" if problems else "pass", "problems": problems,
                                                   "files": files, "rust_expect_clauses": clauses, "inv": stats}
            if "free" in stages:
                if kind == "hang":
                    result["stages"]["free"] = {"status": "hang-class"}
                else:
                    result["stages"]["free"] = self.free(name, entry, work, deadline)
            if "t1" in stages:
                result["stages"]["t1"] = self.t1(name, entry, work, deadline, kind, production_run)
            if "t1b" in stages:
                result["stages"]["t1b"] = self.t1b(name, work, deadline)
            if "prod" in stages:
                run = production_run()
                result["stages"]["prod"] = {"status": "fail" if run["problems"] else "pass",
                                            "problems": list(run["problems"]), "inv": run["stats"]}
            if "t7" in stages:
                result["stages"]["t7"] = self.t7(name, entry, work, deadline)
        finally:
            if not self.args.keep:
                shutil.rmtree(work, ignore_errors=True)
        return result

    def free(self, name, entry, work, deadline):
        problems, stats = [], {}
        committed = e1i_of(os.path.join(ENGINE_DIR, name), name, entry)
        for run in range(self.args.runs):
            out = os.path.join(work, f"free{run}")
            _, more = run_rust(self.binary, name, out, "free", deadline)
            problems += [f"rust run {run}: {p}" for p in more]
            if not more:
                problems += [f"rust run {run}: {p}" for p in invariants(out, name, stats)]
                more, _ = compare_with_fixture(name, out, replayed=False)
                problems += [f"rust run {run}: {p}" for p in more]
                problems += compare_e1i(f"rust run {run} vs the committed oracle projection",
                                        e1i_of(out, name, entry), committed)
        python_runs = 0
        if not self.args.skip_python:
            reference = gen_engine.read_gz(os.path.join(ENGINE_DIR, name, "e1i.json.gz"))
            for run in range(self.args.runs):
                scratch = os.path.join(work, f"py{run}")
                summary, more = gen_engine.record_one(name, entry, self.oracle(), self.args.work, scratch,
                                                      enforce_recorded=False)
                problems += [f"python run {run}: {p}" for p in more]
                if summary is not None and os.path.isfile(os.path.join(scratch, "e1i.json.gz")):
                    python_runs += 1
                    rerun = gen_engine.read_gz(os.path.join(scratch, "e1i.json.gz"))
                    if rerun != reference:
                        problems.append(f"python run {run}: E1-I differs from the committed projection at "
                                        f"{gen_engine.first_difference(json.loads(reference), json.loads(rerun))}")
                shutil.rmtree(scratch, ignore_errors=True)
        return {"status": "fail" if problems else "pass", "problems": problems,
                "rust_runs": self.args.runs, "python_runs": python_runs, "inv": stats}

    def t1(self, name, entry, work, deadline, kind, production_run):
        """T1(a): production vs parity, free-running, under the restated precondition."""
        fixture = os.path.join(ENGINE_DIR, name)
        infos = [load(os.path.join(t, "trial.json")) for _, t in trial_dirs(fixture)]
        facts = _fixture_facts(name)
        if kind != "return" or not infos or facts["continuous"] or any(i["stop_raced"] for i in infos):
            return {"status": "filtered", "reason": "not a finished max-frame trial without a raced stop"}
        if facts["harness"].get("sink_stall"):
            # Decided from the scenario, never from the outcome: a stalled sink is a blocking
            # point in parity and reaches L3 (refusals, DV22) in production.
            return {"status": "filtered", "reason": "a sink stall is a blocking point (L3 in production)"}
        parity, stats = os.path.join(work, "t1-parity"), {}
        _, problems = run_rust(self.binary, name, parity, "free", deadline)
        run = production_run()
        problems += run["problems"]
        if problems:
            return {"status": "fail", "problems": problems}
        production = run["out"]
        for k, tdir in trial_dirs(production):
            trial = load(os.path.join(tdir, "trial.json"))
            refused = any(c["refused"] for c in load(os.path.join(tdir, "grab_audit.json"))["cameras"].values())
            if refused or any((trial.get("sink_dropped") or {}).values()) or any((trial.get("lane_truncated") or {}).values()):
                # T1's precondition (neither mode reaches L3) is a property of the run: the tap
                # saw `Sched::admission` refuse.  That run is judged by `prod` (I2, I4).
                return {"status": "filtered", "reason": f"production trial {k} reached L3 (refused, dropped or truncated frames)"}
        problems = compare_e1i("production vs parity", e1i_of(production, name, entry), e1i_of(parity, name, entry))
        problems += invariants(parity, name, stats)
        return {"status": "fail" if problems else "pass", "problems": problems, "inv": stats}

    def t1b(self, name, work, deadline):
        """T1(b): both buffer modes replay one shared ``Sched`` trace; bytes equal."""
        if _fixture_facts(name)["harness"].get("sink_stall"):
            return {"status": "filtered", "reason": "a sink stall is a blocking point (L3 in production)"}
        live = os.path.join(work, "t1b-live")
        runs = {mode: os.path.join(work, f"t1b-{mode}") for mode in ("parity", "production")}
        _, problems = run_rust(self.binary, name, live, "free", deadline, record=True)
        files, stats = 0, {}
        if not problems:
            for mode, out in runs.items():
                # Production puts a run of k placeholders on the lane as one `Zero{k}` item,
                # parity as k items; sim_engine expands the runs so that both consume one trace.
                _, more = run_rust(self.binary, name, out, "replay", deadline, traces=live, buffer_mode=mode,
                                   extra=T1B_PRODUCTION if mode == "production" else [])
                problems += [f"{mode} replay: {p}" for p in more]
                if not more:
                    problems += [f"{mode} replay: {p}" for p in invariants(out, name, stats)]
        if not problems:
            problems, files = compare_self_replay(
                runs["parity"], runs["production"],
                what=("the parity replay", "the production replay of the same trace"), metadata_items=True)
        return {"status": "fail" if problems else "pass", "problems": problems, "files": files, "inv": stats}

    def t7(self, name, entry, work, deadline):
        """T7: recorder refusals of a production run, replayed through the oracle as camera drops."""
        extra, reason = t7_plan(name)
        if extra is None:
            return {"status": "filtered", "reason": reason}
        rust, python, stats = os.path.join(work, "t7-rust"), os.path.join(work, "t7-python"), {}
        _, problems = run_rust(self.binary, name, rust, "free", deadline, buffer_mode="production", extra=extra)
        if problems:
            return {"status": "fail", "problems": problems}
        trials = trial_dirs(rust)
        drop_log = load(os.path.join(trials[0][1], "drop_log.json")) if len(trials) == 1 else {}
        refused = {serial: len(ids) for serial, ids in drop_log.items()}
        if not refused:
            return {"status": "fail", "problems": [
                f"the production run refused no frame: L3 was not reached (sim_engine {' '.join(extra)})"]}
        problems += invariants(rust, name, stats, transplant=True)
        log_path = os.path.join(work, "t7-drop-log.json")
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(sensor_frames(name, drop_log), f)
        shutil.rmtree(python, ignore_errors=True)
        done = subprocess.run(
            [sys.executable, os.path.join(RUST_ROOT, "oracle", "gen_engine.py"), "--oracle", self.oracle(),
             "--work", os.path.join(self.args.work, "t7-oracle", name), "transplant", "--scenario", name,
             "--drop-log", log_path, "--out", python],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=deadline + 120)
        if done.returncode != 0 or not os.path.isfile(os.path.join(python, "outcome.json")):
            problems.append(f"oracle transplant exit {done.returncode}: {(done.stdout + done.stderr)[-600:]}")
            return {"status": "fail", "problems": problems, "refused": refused}
        # E1-I: the Rust run (refusals) against the oracle run (the same frames as camera drops).
        problems += compare_e1i("rust production run (recorder refusals) vs the oracle transplant (camera drops)",
                                e1i_of(rust, name, entry, reference=python), e1i_of(python, name, entry, reference=python))
        more, _ = compare_with_fixture(name, rust, replayed=False, fixture=python)
        problems += more
        return {"status": "fail" if problems else "pass", "problems": problems, "refused": refused, "inv": stats}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--all", action="store_true", help="every scenario with a committed fixture")
    parser.add_argument("--only", nargs="+", help="scenario names (substring match)")
    parser.add_argument("--stages", default=",".join(STAGES),
                        help=f"comma list of {', '.join(STAGES)} (default: all)")
    parser.add_argument("--runs", type=int, default=3, help="free runs per engine (default 3)")
    parser.add_argument("--skip-python", action="store_true",
                        help="free stage: do not rerun O; compare Rust with the committed projections only")
    parser.add_argument("-j", "--jobs", type=int, default=6)
    parser.add_argument("--oracle", help="oracle tree O (make_oracle_tree.sh); built in the work dir if absent")
    parser.add_argument("--work", help="scratch directory (default: temporary, removed at exit)")
    parser.add_argument("--sim-engine", help="path of the sim_engine binary (default: cargo build it)")
    parser.add_argument("--keep", action="store_true", help="keep the run directories under --work")
    parser.add_argument("--report", help="write the JSON report here")
    args = parser.parse_args(argv)
    if not args.all and not args.only:
        parser.error("give --all or --only")
    args.stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = set(args.stages) - set(STAGES)
    if unknown:
        parser.error(f"unknown stage(s): {sorted(unknown)}")
    temporary = None
    if not args.work:
        temporary = tempfile.mkdtemp(prefix="mct-sim-diff-")
        args.work = temporary
    args.work = os.path.realpath(args.work)
    try:
        index = gen_engine.load_index()
        names = [n for n in gen_engine._select(index, args.only) if os.path.isdir(os.path.join(ENGINE_DIR, n))]
        harness = Harness(args, index)
        if ("free" in args.stages and not args.skip_python) or "t7" in args.stages:
            harness.oracle()
        results = {}

        def worker(name):
            started = time.monotonic()
            try:
                results[name] = harness.scenario(name)
            except Exception as exc:  # noqa: BLE001 - one scenario must not end the run
                results[name] = {"kind": "?", "stages": {"harness": {"status": "fail",
                                                                     "problems": [f"{type(exc).__name__}: {exc}"]}}}
            failed = [s for s, r in results[name]["stages"].items() if r["status"] == "fail"]
            skipped = {s: r for s, r in results[name]["stages"].items() if r["status"] not in ("pass", "fail")}
            ran = len(results[name]["stages"]) - len(skipped)
            word = "FAIL" if failed else ("ok  " if ran else "skip")
            print(f"{word} {name} ({time.monotonic() - started:.1f}s)", flush=True)
            for stage, result in skipped.items():
                print(f"      [{stage}] {result['status']}: {result.get('reason', '')}", flush=True)
            for stage in failed:
                for problem in results[name]["stages"][stage]["problems"][:6]:
                    print(f"      [{stage}] {problem}", flush=True)

        light = [n for n in names if not index["scenarios"][n].get("heavy")]
        heavy = [n for n in names if index["scenarios"][n].get("heavy")]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            list(pool.map(worker, light))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(args.jobs, 2))) as pool:
            list(pool.map(worker, heavy))

        totals, coverage = {}, {}
        for name in names:
            for stage, result in results[name]["stages"].items():
                totals.setdefault(stage, {}).setdefault(result["status"], []).append(name)
                for key, value in (result.get("inv") or {}).items():
                    coverage.setdefault(stage, {})[key] = coverage.setdefault(stage, {}).get(key, 0) + value
        print("\nL-C report (buffers.mode=parity unless the stage says otherwise; goldens from the Python oracle O)")
        any_fail = False
        for stage in [s for s in (*STAGES, "harness") if s in totals]:
            by = totals[stage]
            passed, failed = len(by.get("pass", [])), len(by.get("fail", []))
            applicable = passed + failed
            share = f"{100.0 * passed / applicable:.1f}%" if applicable else "n/a"
            extra = "".join(f", {len(v)} {k}" for k, v in sorted(by.items()) if k not in ("pass", "fail"))
            print(f"  {stage:12s} {passed}/{applicable} pass ({share}){extra}"
                  + (f"; failed: {by['fail']}" if failed else ""))
            any_fail |= failed > 0
        if "replay" in totals:
            b7 = sum(r["stages"].get("replay", {}).get("b7_trials", 0) for r in results.values())
            sidecars = sum(r["stages"].get("replay", {}).get("sidecars", 0) for r in results.values())
            print(f"  replay: {sidecars} sidecars byte-equal checked; B7 json_parser parity run on {b7} trial(s)")
        if "self-replay" in totals:
            clauses = sum(r["stages"].get("self-replay", {}).get("rust_expect_clauses", 0) for r in results.values())
            print(f"  self-replay: {clauses} rust_expect.json clause(s) of hang-class scenarios checked on the live runs")
        for stage in ("t1", "t1b", "t7"):
            if stage in totals:
                filtered, total = len(totals[stage].get("filtered", [])), len(names)
                print(f"  {stage}: {filtered}/{total} scenario(s) filtered out by the precondition "
                      f"({100.0 * filtered / max(total, 1):.1f}%)")
        if "t7" in totals:
            refused = sum(sum((r["stages"].get("t7", {}).get("refused") or {}).values()) for r in results.values())
            print(f"  t7: {refused} frame(s) refused at L3 by the Rust production runs and replayed through the oracle")
        for stage in [s for s in STAGES if s in coverage]:
            c = coverage[stage]
            get = lambda key: c.get(key, 0)  # noqa: E731
            print(f"  invariants [{stage}]: I1 on {get('i1_trials')} gap-free trial(s); I2 on {get('i2_trials')} "
                  f"trial(s) with gaps, deferred with DV24 on {get('i2_deferred_trials')} continuous trial(s); "
                  f"I4 on {get('i4_cameras')} camera-trial(s); I6 on {get('i6_cameras')} grab thread(s), "
                  f"{get('i6_plain_iterations')} steady-state iteration(s) judged, "
                  f"{get('i6_event_iterations')} event and {get('i6_node_iterations')} node-read iteration(s) "
                  f"reported only ({get('i6_event_allocations')} + {get('i6_node_allocations')} allocation(s)); "
                  f"{get('i6_lazy_cameras')} grab thread(s) made one-time blocking-path allocations "
                  f"({get('i6_lazy_allocations')} call(s), bound {I6_LAZY_BLOCKING_BOUND} each)")
        print("  excluded from the comparison: system_info (injected from the golden sidecar in every Rust run); "
              "configure and reset node-op phases (their log rules are private to configure.rs)")
        if args.report:
            with open(args.report, "w", encoding="utf-8") as f:
                json.dump({"stages": args.stages, "runs": args.runs, "skip_python": args.skip_python,
                           "totals": totals, "invariant_coverage": coverage, "scenarios": results}, f, indent=1)
        return 1 if any_fail else 0
    finally:
        if temporary:
            shutil.rmtree(temporary, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
