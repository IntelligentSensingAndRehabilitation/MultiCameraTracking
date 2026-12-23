"""Self-test of the equivalence checker (plan WP07 acceptance, M0 exit criterion).

1. **Python vs Python passes.** Three runs of the oracle's own writer functions
   are generated (``selftest/scenario.py``): ``a`` and ``a2`` with identical
   seeds, ``b`` with a different interleaving seed. Every checker must pass:
   replay (``a`` vs ``a2``, bytes), E1-I projection, live rules, video checks,
   SQLite dump, ``json_parser`` parity and the ingest dry-run.
2. **20 seeded mutations all fail.** Each mutation changes one thing in a copy of
   ``a`` at a position chosen by ``random.Random(seed, index)`` and must make the
   checker responsible for it fail **with the expected rule id**. A mutation
   that passes, or fails only for another reason, fails the self-test.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sqlite3
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

from .. import ingest_dryrun, live, parser_parity, project, replay, sqldump, video_equiv
from ..common import Report, load_guards, load_json, forbidden_modules_loaded
from . import scenario

DEFAULT_SEED = 20261209


def write_sidecar(path: Path, doc: Any) -> None:
    """Serialize exactly as the engine does (``json.dump`` defaults + newline)."""
    with open(path, "w") as f:
        json.dump(doc, f)
        f.write("\n")


def reorder(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Rebuild a sidecar dict in Appendix A.1 order (after inserting a key)."""
    return {k: doc[k] for k in live.KEY_ORDER if k in doc}


@dataclass
class Ctx:
    """What a mutation gets: the pristine run ``a`` and a private copy to change."""

    a: scenario.Run
    m: scenario.Run
    rng: random.Random

    def sidecar(self, trial: str, index: int = -1) -> Path:
        return self.m.sidecars(trial)[index]

    def edit(self, trial: str, fn: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]], index: int = -1) -> None:
        path = self.sidecar(trial, index)
        doc = load_json(path)
        write_sidecar(path, fn(doc) or doc)

    def cell(self, doc: Dict[str, Any], min_row: int = 0) -> tuple:
        rows = len(doc["real_times"])
        return self.rng.randrange(min_row, rows), self.rng.randrange(len(doc["serials"]))


def live_opts(trial: str) -> live.LiveOptions:
    return live.LiveOptions(mode="max-frames" if trial == "clean" else "continuous",
                            healthy=(trial == "clean"), fps=scenario.FPS, utc_offset_hours=0)


def check_live(a: scenario.Run, b: scenario.Run, trial: str) -> Report:
    return live.run_live(a.root / trial / "sidecars", b.root / trial / "sidecars", live_opts(trial),
                         a.root / trial / "records.json", b.root / trial / "records.json")


def check_project(a: scenario.Run, b: scenario.Run, trial: str) -> Report:
    return project.compare_runs(a.root / trial, b.root / trial, video_sequences=True)


def check_replay(a: scenario.Run, b: scenario.Run) -> Report:
    # Videos are compared by video_equiv; the grab-loop logs, progress and envelope
    # order of two free runs are E1-R, so byte equality is asked of sidecars and records.
    return replay.compare_dirs(a.root, b.root, include=["*.json", "*.mp4"],
                               exclude=["status.json", "diagnostics.json"])


def check_video(run: scenario.Run, feeds: Optional[Dict[str, list]] = None) -> Report:
    feeds = feeds or run.feeds["roll"]
    opts = video_equiv.CheckOptions(
        ext="mp4", codec="mp4v", fps={"*": scenario.FPS}, size=(scenario.WIDTH, scenario.HEIGHT),
        pixel_codes=True, expect_seq={s: [fid for _, fid, _ in feed] for s, feed in feeds.items()})
    return video_equiv.check_trial(run.sidecars("roll"), opts)


def baseline(a: scenario.Run, a2: scenario.Run, b: scenario.Run) -> Dict[str, Report]:
    """Python vs Python: every check here must pass."""
    out = {
        "replay a vs a2 (same seeds: bytes)": check_replay(a, a2),
        "sqldump a vs a2": sqldump.compare(a.root / "recordings.db", a2.root / "recordings.db"),
        "json_parser parity a vs a2 (roll)": parser_parity.compare(a.roll / "sidecars", a2.roll / "sidecars"),
        "json_parser parity a vs a2 (clean)": parser_parity.compare(a.clean / "sidecars", a2.clean / "sidecars"),
        "video a (frame-count model, downstream, pixel code)": check_video(a),
        "ingest dry-run a (roll)": ingest_dryrun.dry_run(a.roll / "sidecars"),
    }
    for trial in ("clean", "roll"):
        out[f"E1-I projection a vs b ({trial})"] = check_project(a, b, trial)
        out[f"live rules a vs b ({trial})"] = check_live(a, b, trial)
        out[f"live rules a vs a ({trial})"] = check_live(a, a, trial)
    return out


# ---------------------------------------------------------------------------
# The 20 mutations. Each returns the report of the checker that must catch it.
# ---------------------------------------------------------------------------


def m_serialization(c: Ctx) -> Report:
    p = c.sidecar("clean")
    p.write_text(json.dumps(load_json(p), separators=(",", ":")) + "\n")
    return replay.compare_files(c.a.sidecars("clean")[-1], p)


def m_key_order(c: Ctx) -> Report:
    def fn(doc: dict) -> dict:
        keys = list(doc)
        i = keys.index("serials")
        keys[i], keys[i + 1] = keys[i + 1], keys[i]
        return {k: doc[k] for k in keys}
    c.edit("clean", fn)
    return check_live(c.a, c.m, "clean")


def m_timestamp_value(c: Ctx) -> Report:
    def fn(doc: dict) -> None:
        r, col = c.cell(doc)
        doc["timestamps"][r][col] += 1
    c.edit("clean", fn)
    return check_project(c.a, c.m, "clean")


def m_frame_id_jump(c: Ctx) -> Report:
    def fn(doc: dict) -> None:
        r, col = c.cell(doc, min_row=1)
        for row in doc["frame_id"][r:]:
            row[col] += 1 + c.rng.randrange(5)
    c.edit("clean", fn)
    return check_live(c.a, c.m, "clean")


def m_missing_key(c: Ctx) -> Report:
    c.edit("clean", lambda doc: {k: v for k, v in doc.items() if k != "camera_config_hash"})
    return check_live(c.a, c.m, "clean")


def m_int_to_float(c: Ctx) -> Report:
    def fn(doc: dict) -> None:
        r, col = c.cell(doc)
        doc["frame_id"][r][col] = float(doc["frame_id"][r][col])
    c.edit("clean", fn)
    return check_live(c.a, c.m, "clean")


def m_compaction(c: Ctx) -> Report:
    def fn(doc: dict) -> dict:
        doc["frame_id_cross_delta"] = [{s: 0 for s in doc["serials"]} for _ in doc["real_times"]]
        return reorder(doc)
    c.edit("clean", fn)
    return check_live(c.a, c.m, "clean")


def m_zero_timestamp(c: Ctx) -> Report:
    def fn(doc: dict) -> None:
        r, col = c.cell(doc)
        doc["timestamps"][r][col] = 0
    c.edit("clean", fn)
    return check_live(c.a, c.m, "clean")


def m_real_times_decrease(c: Ctx) -> Report:
    def fn(doc: dict) -> None:
        r = c.rng.randrange(1, len(doc["real_times"]) - 1)
        doc["real_times"][r], doc["real_times"][r + 1] = doc["real_times"][r + 1], doc["real_times"][r]
    c.edit("clean", fn)
    return check_live(c.a, c.m, "clean")


def m_total_acquired(c: Ctx) -> Report:
    def fn(doc: dict) -> None:
        doc["camera_error_summary"][c.rng.choice(doc["serials"])]["total_acquired"] += 1
    c.edit("clean", fn)
    return check_live(c.a, c.m, "clean")


def m_snapshot_count(c: Ctx) -> Report:
    def fn(doc: dict) -> None:
        doc["system_snapshots"] = [{"t": 10.0 * k, "nic": "enp6s0", "rx_dropped": 0, "cpu_percent": 9.5}
                                   for k in range(2 + c.rng.randrange(3))]
    c.edit("clean", fn)
    return check_live(c.a, c.m, "clean")


def m_spread_record(c: Ctx) -> Report:
    p = c.m.clean / "records.json"
    records = load_json(p)
    records[0]["timestamp_spread"] += 10.0 ** -(3 + c.rng.randrange(6))
    p.write_text(json.dumps(records) + "\n")
    return check_live(c.a, c.m, "clean")


def m_queue_depth(c: Ctx) -> Report:
    def fn(doc: dict) -> None:
        r, col = c.cell(doc)
        doc["queue_depths"][r][doc["serials"][col]] = 11 + c.rng.randrange(50)
    c.edit("clean", fn)
    return check_live(c.a, c.m, "clean")


def m_config_mismatch(c: Ctx) -> Report:
    def fn(doc: dict) -> None:
        doc["camera_info"][c.rng.choice(doc["serials"])]["lens"] = "F2.0/8mm"
    c.edit("clean", fn)
    return check_live(c.a, c.m, "clean")


def m_nodeop(c: Ctx) -> Report:
    p = c.m.roll / "nodeops" / f"{c.rng.choice(scenario.SERIALS)}.cst.jsonl"
    p.write_text(p.read_text().replace('"value": 9000', '"value": 1500'))
    return check_project(c.a, c.m, "roll")


def m_diagnostic_code(c: Ctx) -> Report:
    p = c.m.roll / "diagnostics.json"
    envelopes = load_json(p)
    c.rng.choice(envelopes)["code"] = "camera_disconnected"
    p.write_text(json.dumps(envelopes) + "\n")
    return check_project(c.a, c.m, "roll")


def _rewrite_videos(c: Ctx, feeds: Dict[str, list], serial: str) -> None:
    for p in (c.m.roll / "sidecars").glob(f"*.{serial}.mp4"):
        p.unlink()
    scenario.write_videos(feeds[serial], serial, c.m.roll)


def m_video_frame_dropped(c: Ctx) -> Report:
    serial = c.rng.choice(scenario.SERIALS)
    feeds = {s: list(f) for s, f in c.a.feeds["roll"].items()}
    del feeds[serial][c.rng.randrange(len(feeds[serial]))]
    _rewrite_videos(c, feeds, serial)
    # The sidecar still says total_acquired = 12: the model must notice the missing frame.
    return check_video(c.m, c.a.feeds["roll"])


def m_video_frames_swapped(c: Ctx) -> Report:
    serial = scenario.SERIALS[0]  # the camera without a placeholder
    feeds = {s: list(f) for s, f in c.a.feeds["roll"].items()}
    i = c.rng.randrange(scenario.SEG_LEN - 1)  # both inside the first segment
    feeds[serial][i], feeds[serial][i + 1] = feeds[serial][i + 1], feeds[serial][i]
    _rewrite_videos(c, feeds, serial)
    return check_video(c.m, c.a.feeds["roll"])


def m_sqlite_type(c: Ctx) -> Report:
    db = c.m.root / "recordings.db"
    con = sqlite3.connect(db)
    rowid = 1 + c.rng.randrange(con.execute("SELECT count(*) FROM recordings").fetchone()[0])
    # Same characters, other storage class: TEXT -> BLOB (what binding bytes instead of
    # a string produces). Column affinity never converts a BLOB back.
    con.execute("UPDATE recordings SET filename = CAST(filename AS BLOB) WHERE id = ?", (rowid,))
    con.commit()
    con.close()
    return sqldump.compare(c.a.root / "recordings.db", db)


def m_ingest_extension(c: Ctx) -> Report:
    videos = sorted((c.m.roll / "sidecars").glob("*.mp4"))
    victim = c.rng.choice(videos)
    victim.rename(victim.with_suffix(".MP4"))
    return ingest_dryrun.dry_run(c.m.roll / "sidecars")


@dataclass(frozen=True)
class Mutation:
    name: str
    expected_rule: str
    apply: Callable[[Ctx], Report]
    what: str


MUTATIONS: Sequence[Mutation] = (
    Mutation("serialization", "serialization", m_serialization, "sidecar re-serialized with compact separators"),
    Mutation("key_order", "key_order", m_key_order, "two sidecar keys swapped"),
    Mutation("timestamp_value", "e1i_projection_equal", m_timestamp_value, "one timestamp + 1 ns"),
    Mutation("frame_id_jump", "frame_id_step", m_frame_id_jump, "unrecorded frame-id jump on one camera"),
    Mutation("missing_key", "required_keys", m_missing_key, "camera_config_hash removed"),
    Mutation("int_to_float", "types_shapes", m_int_to_float, "one frame id written as a float"),
    Mutation("compaction", "compaction", m_compaction, "all-zero frame_id_cross_delta kept"),
    Mutation("zero_timestamp", "zeros_at_skips", m_zero_timestamp, "zero timestamp without a skip event"),
    Mutation("real_times_decrease", "real_times_format", m_real_times_decrease, "two real_times swapped"),
    Mutation("total_acquired", "total_acquired_rows", m_total_acquired, "total_acquired + 1"),
    Mutation("snapshot_count", "snapshot_count", m_snapshot_count, "system_snapshots outside the ±1 window"),
    Mutation("spread_record", "spread_recomputed", m_spread_record, "record timestamp_spread perturbed"),
    Mutation("queue_depth", "queue_depths_max", m_queue_depth, "queue depth > 10 in a healthy run"),
    Mutation("config_mismatch", "exact_config", m_config_mismatch, "camera_info differs between A and B"),
    Mutation("nodeop", "e1i_projection_equal", m_nodeop, "configure node write value changed"),
    Mutation("diagnostic_code", "e1i_projection_equal", m_diagnostic_code, "diagnostic envelope code changed"),
    Mutation("video_frame_dropped", "frame_count_model", m_video_frame_dropped, "one video frame missing"),
    Mutation("video_frames_swapped", "pixel_code", m_video_frames_swapped, "two video frames out of order"),
    Mutation("sqlite_type", "sqldump_equal", m_sqlite_type, "SQLite filename stored as BLOB instead of TEXT"),
    Mutation("ingest_extension", "import_recording", m_ingest_extension, "one video named .MP4"),
)


def copy_run(a: scenario.Run, dest: Path) -> scenario.Run:
    shutil.copytree(a.root, dest)
    return scenario.Run(dest, a.seed, a.interleave, a.feeds)


def run_mutation(index: int, a: scenario.Run, workdir: Path, seed: int) -> Report:
    mutation = MUTATIONS[index]
    m = copy_run(a, workdir / f"m{index + 1:02d}_{mutation.name}")
    try:
        return mutation.apply(Ctx(a, m, random.Random(seed * 1000 + index)))
    finally:
        shutil.rmtree(m.root, ignore_errors=True)


def generate_runs(workdir: Path, seed: int) -> tuple:
    a = scenario.generate(workdir / "a", seed, interleave=0)
    a2 = scenario.generate(workdir / "a2", seed, interleave=0)
    b = scenario.generate(workdir / "b", seed, interleave=1)
    return a, a2, b


def selftest(seed: int = DEFAULT_SEED, workdir: Optional[Path] = None, out=sys.stdout) -> bool:
    """Run the whole self-test; print a table; return success."""
    load_guards()
    tmp = None
    if workdir is None:
        tmp = tempfile.mkdtemp(prefix="mct-equiv-selftest-")
        workdir = Path(tmp)
    ok = True
    try:
        a, a2, b = generate_runs(workdir, seed)
        print(f"equiv self-test, seed {seed}", file=out)
        print("Python vs Python (must pass):", file=out)
        for name, report in baseline(a, a2, b).items():
            ok &= report.ok
            print(f"  {'pass' if report.ok else 'FAIL'}  {name}", file=out)
            if not report.ok:
                print(report.render(), file=out)
        print(f"{len(MUTATIONS)} seeded mutations (must fail with the expected rule):", file=out)
        caught = 0
        for i, mutation in enumerate(MUTATIONS):
            report = run_mutation(i, a, workdir, seed)
            good = (not report.ok) and mutation.expected_rule in report.failed_rules()
            caught += good
            ok &= good
            status = "caught" if good else ("NOT CAUGHT" if report.ok else "WRONG RULE")
            print(f"  {status:10s} {i + 1:2d} {mutation.name:22s} -> {mutation.expected_rule}"
                  f"  ({mutation.what})", file=out)
            if not good:
                print(report.render(), file=out)
        bad = forbidden_modules_loaded()
        if bad:
            ok = False
            print(f"  FAIL  forbidden modules were imported: {bad}", file=out)
        print(f"result: {'PASS' if ok else 'FAIL'} ({caught}/{len(MUTATIONS)} mutations caught)", file=out)
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
    return ok


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="selftest", description=__doc__.split("\n\n")[0])
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--workdir", type=Path, help="keep the generated runs here (must be empty or absent)")
    args = p.parse_args(argv)
    return 0 if selftest(args.seed, args.workdir) else 1


if __name__ == "__main__":
    sys.exit(main())
