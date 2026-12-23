"""Comparison of the two sides of an L2.5 run (plan section 8 "L2.5", WP48).

``compare(scenario, python, rust, py_work, rs_work, scratch)`` returns every
difference as ``{"key": "<where>:<field>", "text": ...}`` plus a list of notes.  The
expectation is always the Python run (or, where the plan lets Rust deviate, a
hand-written file: ``responsive_expect/<id>.json`` for DV10, and
``fixtures/engine/<name>/rust_expect.json`` for the hang-class scenarios).  No Rust
output is ever used as a golden.

What is compared, and how (plan section 8, L2.5 row):

==========================  ==========================================================
HTTP responses              status, header names and order, header values, body.
                            Wall-clock values the *recorder* wrote (``recording_timestamp``,
                            ``duration``) are checked for type and masked
``/ws``                     the non-progress messages, in order, exactly.  Progress
                            messages are E1-R: per run of consecutive progress
                            messages, the values must be non-decreasing within a
                            segment and the count equal (max-frame trials) or within
                            the scenario's stated range (stop-raced trials)
``/ws/diagnostics``         in order, ``ts`` normalised, tracebacks masked.  Post-trial
                            insights are functions of E1-R sidecar fields
                            (``queue_depths``, ``sync_wait_cycles``): they are checked
                            for shape, listed as notes and left out of the order
sidecars                    E1-I: ``tools/equiv/project.py`` projections byte-equal;
                            E2: ``tools/equiv/live.py`` rule table on each side and
                            on the pair
records                     the ``recordings`` rows (file names, comment, config,
                            ``timestamp_spread`` recomputed by Python's own function)
SQLite                      ``tools/equiv/sqldump.py`` dumps equal (wall-clock columns
                            masked), and the row dumps of every snapshot
file trees                  the same paths, ``.mkv`` <-> ``.mp4``
video                       plan 6.5 frame-count model on each side
                            (``tools/equiv/video_equiv.py``), per-camera decoded
                            counts Rust == Python, and for max-frame trials the
                            decoded frame-id sequences (pixel block code)
hang-class                  Python against the B3 hang golden (where the recorder's
                            threads stand, status sequence), Rust against the
                            machine-readable clauses of ``rust_expect.json`` and a
                            responsive HTTP layer
==========================  ==========================================================
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARITY = HERE.parent
RUST_ROOT = PARITY.parent
for _p in (str(PARITY), str(RUST_ROOT / "tools"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common  # noqa: E402
from twin import runner as l2  # noqa: E402  (the L2 comparator's frame and header diffing)

WALL_CLOCK = "<recorder wall clock>"
WALL_SECONDS = "<recorder wall-clock seconds>"
ISO_T = re.compile(r"^\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(\.\d{1,6})?$")
TS_Z = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d{1,6})?Z$")
INSIGHT_CODES = ("trial_symptom_detected", "session_pattern_detected")
VIDEO_EXT = {"python": ("mp4", "mp4v"), "rust": ("mkv", "h265")}


# --------------------------------------------------------------------------------------
# Normalisers
# --------------------------------------------------------------------------------------


def _mask_wall_clock(node, problems: list, where: str):
    """Replace recorder wall-clock values in a decoded JSON body; returns (node, changed)."""
    changed = False
    if isinstance(node, dict):
        out = {}
        for key, value in node.items():
            if key == "recording_timestamp" and isinstance(value, str):
                if not ISO_T.match(value):
                    problems.append(f"{where}: recording_timestamp {value!r} is not an ISO datetime")
                out[key], changed = WALL_CLOCK, True
            elif key == "duration" and isinstance(value, (int, float)) and not isinstance(value, bool):
                if isinstance(value, int) or value < 0:
                    problems.append(f"{where}: duration {value!r} is not a non-negative float")
                out[key], changed = WALL_SECONDS, True
            else:
                out[key], c = _mask_wall_clock(value, problems, where)
                changed = changed or c
        return out, changed
    if isinstance(node, list):
        out = []
        for value in node:
            v, c = _mask_wall_clock(value, problems, where)
            out.append(v)
            changed = changed or c
        return out, changed
    return node, False


def http_view(resp: dict, problems: list, where: str) -> dict:
    """The comparable part of a recorded response, wall-clock values masked.  A body
    that held one loses its ``content-length`` (the float's digits differ)."""
    view = l2._response_view(resp)
    body = view.get("body")
    if isinstance(body, str):
        try:
            decoded = json.loads(body)
        except ValueError:
            return view
        masked, changed = _mask_wall_clock(decoded, problems, where)
        if changed:
            view["body"] = json.dumps(masked, ensure_ascii=False, separators=(",", ":"))
            view["headers"] = [h for h in view.get("headers") or [] if h[0] != "content-length"]
    return view


def _frame_json(message: dict):
    text = message.get("text")
    if text is None:
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def split_status(messages: list[dict]) -> tuple[list[str], list[list[float]]]:
    """A ``/ws`` sequence as its non-progress frames with each run of progress
    messages collapsed to one marker, and the runs' values."""
    frames, runs = [], []
    for m in messages:
        data = _frame_json(m)
        if data is not None and "progress" in data:
            if not frames or frames[-1] != "<progress run>":
                frames.append("<progress run>")
                runs.append([])
            runs[-1].append(data["progress"])
        else:
            frames.append(l2._ws_repr(m))
    return frames, runs


def split_diag(messages: list[dict], problems: list, where: str) -> tuple[list[str], list[dict]]:
    """A ``/ws/diagnostics`` sequence: comparable frames (``ts`` normalised,
    tracebacks masked) and, apart, the post-trial insights."""
    frames, insights = [], []
    for m in messages:
        data = _frame_json(m)
        if data is None:
            frames.append(l2._ws_repr(m))
            continue
        if "ts" in data:
            if not (isinstance(data["ts"], str) and TS_Z.match(data["ts"])):
                problems.append(f"{where}: envelope ts {data['ts']!r} is not an ISO instant with Z")
            data["ts"] = "<ts>"
        if data.get("code") in INSIGHT_CODES:
            insights.append(data)
            continue
        if data.get("code") == "trial_failed" and isinstance(data.get("details"), dict) \
                and "traceback" in data["details"]:
            data["details"]["traceback"] = "<masked>"
        frames.append(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    return frames, insights


def check_insights(insights: list[dict], where: str) -> list[str]:
    out = []
    for env in insights:
        if env.get("type") != "session_insight" or env.get("level") not in ("info", "warn", "error") \
                or not isinstance(env.get("message"), str) or not isinstance(env.get("details"), dict) \
                or env["details"].get("scope") not in ("trial", "session"):
            out.append(f"{where}: malformed insight envelope {json.dumps(env)[:300]}")
    return out


def norm_db(db: dict, problems: list, where: str, spread_free: set[str] = frozenset()) -> dict:
    """A ``dump_sqlite`` snapshot with the recorder's wall-clock columns masked."""
    db = json.loads(json.dumps(db))
    for row in (db.get("tables") or {}).get("recordings", []):
        typ, value = row.get("recording_timestamp", [None, None])
        if typ == "text" and isinstance(value, str) and ISO_T.match(value):
            row["recording_timestamp"] = ["text", WALL_CLOCK]
        elif typ is not None:
            problems.append(f"{where}: recordings.recording_timestamp is {typ} {value!r}")
        typ, value = row.get("duration", [None, None])
        if typ == "real" and value >= 0:
            row["duration"] = ["real", WALL_SECONDS]
        elif typ is not None:
            problems.append(f"{where}: recordings.duration is {typ} {value!r}")
        name = (row.get("filename") or [None, ""])[1] or ""
        if any(name.startswith(base + "_") for base in spread_free):
            row["timestamp_spread"] = [row["timestamp_spread"][0], "<depends on the stop row>"]
    return db


def norm_tree(tree: list[dict]) -> list[str]:
    """Paths of a ``dump_tree`` snapshot; a video is named without its container."""
    out = []
    for entry in tree:
        path = entry["path"]
        if path.endswith((".mkv", ".mp4")):
            path = path[:-4] + ".<video>"
        out.append(path)
    return sorted(out)


def masked_sqldump(db_path: Path, scratch: Path, spread_free: set[str]) -> list[str]:
    """``tools/equiv/sqldump.py`` of a copy of the database in which the recorder's
    wall-clock columns hold fixed values."""
    from equiv import sqldump

    scratch.mkdir(parents=True, exist_ok=True)
    for f in db_path.parent.glob(db_path.name + "*"):
        shutil.copy2(f, scratch / f.name)
    copy = scratch / db_path.name
    con = sqlite3.connect(copy)
    try:
        con.execute("UPDATE recordings SET recording_timestamp = '2000-01-01 00:00:00.000000', duration = 0.0 "
                    "WHERE typeof(recording_timestamp) = 'text' AND typeof(duration) = 'real'")
        for base in sorted(spread_free):
            con.execute("UPDATE recordings SET timestamp_spread = 0.0 WHERE filename LIKE ? ESCAPE '\\'",
                        (base.replace("_", "\\_") + "\\_%",))
        con.commit()
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        con.close()
    return sqldump.dump_lines(copy)


# --------------------------------------------------------------------------------------
# Trials: sidecars, records and video
# --------------------------------------------------------------------------------------


def trial_sidecars(work: Path, base: str) -> list[Path]:
    """The sidecars of the trial whose recording base is ``base`` (rollovers included),
    in file order."""
    parent, stem = (work / base).parent, Path(base).name
    if not parent.is_dir():
        return []
    return sorted(p for p in parent.glob(stem + "_*.json") if p.is_file() and not p.is_symlink())


def trial_videos(work: Path, base: str, ext: str) -> dict[str, list[Path]]:
    parent, stem = (work / base).parent, Path(base).name
    out: dict[str, list[Path]] = {}
    if parent.is_dir():
        for p in sorted(parent.glob(f"{stem}_*.{ext}")):
            serial = p.name[: -len(ext) - 1].rsplit(".", 1)[-1]
            out.setdefault(serial, []).append(p)
    return out


def decode_video(path: Path) -> list:
    """Every decoded frame's pixel code: frame id, ``"placeholder"`` or ``None``."""
    import cv2

    from equiv import pixel_code

    codec = pixel_code.load()
    capture = cv2.VideoCapture(str(path))
    sequence: list = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            code = codec.decode(frame)
            if code is not None:
                sequence.append(code.frame_id)
            else:
                sequence.append("placeholder" if codec.is_black(frame, 40) else None)
    finally:
        capture.release()
    return sequence


def records_of(db_path: Path, base: str) -> list[dict]:
    """The ``recordings`` rows of a trial, in insertion order, as record dicts."""
    if not db_path.is_file():
        return []
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = con.execute("SELECT filename, timestamp_spread, recording_timestamp, duration, config_file, "
                           "recording_metadata FROM recordings ORDER BY id").fetchall()
    except sqlite3.Error:
        return []
    finally:
        con.close()
    return [{"filename": r[0], "timestamp_spread": r[1], "recording_timestamp": r[2], "duration": r[3],
             "config_file": r[4], "recording_metadata": r[5]}
            for r in rows if isinstance(r[0], str) and r[0].startswith(base + "_")]


def build_run_dir(dst: Path, work: Path, base: str, side: str, video_sequences: bool,
                  rows: int | None = None) -> dict:
    """A ``tools/equiv/project.py`` run directory of one trial, and what was found."""
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "sidecars").mkdir(parents=True)
    sidecars = trial_sidecars(work, base)
    for p in sidecars:
        shutil.copy2(p, dst / "sidecars" / p.name)
    records = records_of(work / "data" / "recordings.db", base)
    (dst / "records.json").write_text(json.dumps(records, indent=1), encoding="utf-8")
    ext = VIDEO_EXT[side][0]
    videos = trial_videos(work, base, ext)
    decoded = {serial: [decode_video(p) for p in paths] for serial, paths in videos.items()}
    if video_sequences:
        (dst / "image_queue").mkdir()
        for serial, sequences in decoded.items():
            flat = [None if v == "placeholder" else ("undecodable" if v is None else v)
                    for seq in sequences for v in seq]
            (dst / "image_queue" / f"{serial}.json").write_text(json.dumps(flat), encoding="utf-8")
    if rows is not None:
        # A stop-raced trial: E1-I holds for the rows guaranteed before the stop.  Full
        # segments (every sidecar but the last) are compared whole; the last one is cut
        # to ``rows`` and loses the count that depends on where the stop landed.
        e1i = dst / "e1i"
        (e1i / "sidecars").mkdir(parents=True)
        shutil.copy2(dst / "records.json", e1i / "records.json")
        for k, p in enumerate(sidecars):
            doc = json.loads(p.read_text(encoding="utf-8"))
            if k == len(sidecars) - 1:
                for key in ("timestamps", "frame_id", "frame_id_abs", "chunk_serial_data", "serial_msg"):
                    if isinstance(doc.get(key), list):
                        doc[key] = doc[key][:rows]
                for summary in (doc.get("camera_error_summary") or {}).values():
                    if isinstance(summary, dict):
                        summary.pop("total_acquired", None)
            (e1i / "sidecars" / p.name).write_text(json.dumps(doc), encoding="utf-8")
    return {
        "sidecars": [p.name for p in sidecars],
        "sidecar_paths": sidecars,
        "records": records,
        "videos": {serial: [p.name for p in paths] for serial, paths in videos.items()},
        "decoded": {serial: sum(len(s) for s in seqs) for serial, seqs in decoded.items()},
        "decoded_per_file": {serial: [len(s) for s in seqs] for serial, seqs in decoded.items()},
        "undecodable": {serial: sum(1 for s in seqs for v in s if v is None) for serial, seqs in decoded.items()},
    }


def frame_count_model(side: str, info: dict) -> list[str]:
    """Plan 6.5 on one side's files (``video_equiv.check_trial``)."""
    from equiv import video_equiv
    from equiv.common import EquivError

    if not info["sidecar_paths"]:
        return []
    ext, codec = VIDEO_EXT[side]
    opts = video_equiv.CheckOptions(ext=ext, codec=codec, pixel_codes=True, downstream=(side == "rust"))
    try:
        report = video_equiv.check_trial(info["sidecar_paths"], opts)
    except EquivError as e:
        return [f"video check could not run: {e}"]
    return [str(f) for f in report.failures]


def compare_trial(sc: dict, trial: dict, engine: dict, py_work: Path, rs_work: Path, scratch: Path,
                  add, note) -> None:
    from equiv import live, project
    from equiv.common import EquivError

    name, base = trial["name"], trial["base"]
    mode = trial.get("compare", "both")
    sequences = bool(trial.get("video_sequences", False))
    sides = {}
    for side, work in (("python", py_work), ("rust", rs_work)):
        if mode == "rust_only" and side == "python":
            continue
        sides[side] = build_run_dir(scratch / "runs" / name / side, work, base, side, sequences,
                                    trial.get("rows"))
        for line in frame_count_model(side, sides[side]):
            add(f"trial:{name}", f"video_model:{side}", f"trial {name}: {side}: {line}")
        for serial, n in sides[side]["undecodable"].items():
            if n:
                add(f"trial:{name}", f"pixel_code:{side}",
                    f"trial {name}: {side}: {n} frame(s) of camera {serial} carry no readable pixel code")
        for key, want in (trial.get(side) or {}).items():
            got = sides[side]
            if key == "sidecars" and len(got["sidecars"]) != want:
                add(f"trial:{name}", f"expect:{side}:sidecars",
                    f"trial {name}: {side} wrote {len(got['sidecars'])} sidecar(s), the scenario states {want}")
            elif key == "records" and len(got["records"]) != want:
                add(f"trial:{name}", f"expect:{side}:records",
                    f"trial {name}: {side} has {len(got['records'])} row(s), the scenario states {want}")
            elif key == "decoded" and got["decoded"] != {str(k): v for k, v in want.items()}:
                add(f"trial:{name}", f"expect:{side}:decoded",
                    f"trial {name}: {side} decoded {got['decoded']}, the scenario states {want}")
            elif key == "min_rows":
                rows = sum(len(json.loads(p.read_text()).get("timestamps") or []) for p in got["sidecar_paths"])
                if rows < want:
                    add(f"trial:{name}", f"expect:{side}:min_rows",
                        f"trial {name}: {side} sidecars hold {rows} row(s), the scenario states at least {want}")
    if mode == "rust_only":
        note(f"trial {name}: Rust only (Python has no finished trial): "
             f"{len(sides['rust']['sidecars'])} sidecar(s), decoded {sides['rust']['decoded']}")
        return
    py, rs = sides["python"], sides["rust"]
    where = f"trial:{name}"
    if py["sidecars"] != rs["sidecars"]:
        add(where, "sidecar_files", f"trial {name}: sidecars: python {py['sidecars']} != rust {rs['sidecars']}")
    if not py["sidecars"]:
        add(where, "no_sidecar", f"trial {name}: the Python run wrote no sidecar for base {base}")
        return
    if [r["filename"] for r in py["records"]] != [r["filename"] for r in rs["records"]]:
        add(where, "records", f"trial {name}: record file names: python "
            f"{[r['filename'] for r in py['records']]} != rust {[r['filename'] for r in rs['records']]}")
    for a, b in zip(py["records"], rs["records"]):
        for field in ("config_file", "recording_metadata"):
            if a[field] != b[field]:
                add(where, f"records:{field}", f"trial {name}: record {a['filename']}: {field}: "
                    f"python {a[field]!r} != rust {b[field]!r}")
        if trial.get("rows") is None and a["timestamp_spread"] != b["timestamp_spread"]:
            add(where, "records:timestamp_spread", f"trial {name}: record {a['filename']}: timestamp_spread: "
                f"python {a['timestamp_spread']!r} != rust {b['timestamp_spread']!r}")

    # E1-I: the projections are byte-equal.
    try:
        sub = "e1i" if trial.get("rows") is not None else ""
        report = project.compare_runs(scratch / "runs" / name / "python" / sub, scratch / "runs" / name / "rust" / sub,
                                      video_sequences=sequences and not sub)
        for f in report.failures:
            add(where, "e1i", f"trial {name}: E1-I projection: {f.message} {f.path}"[:900])
    except EquivError as e:
        add(where, "e1i", f"trial {name}: E1-I projection could not be built: {e}")

    # E2: the live rule table, each side and the pair.
    continuous = (engine.get("config") or {}).get("acquisition-type") == "continuous"
    opts = live.LiveOptions(mode="continuous" if continuous else "max-frames",
                            skip_rules=set(LIVE_SKIP) | set(trial.get("skip_live") or []))
    try:
        # A trial without rows (K23) has no record to recompute the spread from.
        with_records = bool(py["records"]) and bool(rs["records"])
        report = live.run_live(scratch / "runs" / name / "python" / "sidecars",
                               scratch / "runs" / name / "rust" / "sidecars", opts,
                               scratch / "runs" / name / "python" / "records.json" if with_records else None,
                               scratch / "runs" / name / "rust" / "records.json" if with_records else None)
        for f in report.failures:
            side = "python" if f.path.startswith("A:") else "rust" if f.path.startswith("B:") else "pair"
            add(where, f"e2:{side}:{f.rule}", f"trial {name}: live rule {f.rule} ({side}): {f.message} {f.path}"[:900])
    except EquivError as e:
        add(where, "e2", f"trial {name}: the live rules could not run: {e}")

    # Video: decoded counts (K46: per camera, equal to Python's).
    if trial.get("counts", "equal") == "equal":
        if py["decoded"] != rs["decoded"]:
            add(where, "decoded_counts", f"trial {name}: decoded frames per camera: python {py['decoded']} "
                f"!= rust {rs['decoded']}")
        if py["decoded_per_file"] != rs["decoded_per_file"]:
            add(where, "decoded_per_file", f"trial {name}: decoded frames per file: python "
                f"{py['decoded_per_file']} != rust {rs['decoded_per_file']}")
    if sorted(py["videos"]) != sorted(rs["videos"]) or any(
            [n[:-4] for n in py["videos"][s]] != [n[:-4] for n in rs["videos"][s]]
            for s in py["videos"] if s in rs["videos"]):
        add(where, "video_files", f"trial {name}: video files: python {py['videos']} != rust {rs['videos']}")
    note(f"trial {name}: {len(py['sidecars'])} sidecar(s), decoded python {py['decoded']} rust {rs['decoded']}")


#: Live rules that cannot hold in a scripted twin, with the reason.
LIVE_SKIP = {
    # The route clock is frozen (file names carry 2026-03-07) while the recorder's
    # real_times are the host's.
    "real_times_filename": "frozen route clock",
    # 100 Hz scripted pacing, trials of a few rows: the 29.08 fps wait fraction and the
    # 10 s snapshot grid do not apply.
    "wait_fraction": "scripted pacing",
    "snapshot_count": "trials shorter than one monitor interval",
}


# --------------------------------------------------------------------------------------
# Hang-class expectations
# --------------------------------------------------------------------------------------


def _all_messages(transcript: dict, socket: str) -> list[dict]:
    out = []
    for e in transcript.get("events") or []:
        if e.get("kind") == "ws_collect" and e.get("name") == socket:
            out.extend(e["messages"])
    out.extend(((transcript.get("final") or {}).get("ws_trailing") or {}).get(socket, []))
    return out


def _trial_failed(messages: list[dict]) -> list[dict]:
    return [d for d in (_frame_json(m) for m in messages) if d is not None and d.get("code") == "trial_failed"]


def check_python_hang(sc: dict, golden: dict, python: dict, add, note) -> None:
    """The Python app against the B3 hang golden (``rust_expect.json``'s
    ``python_oracle``, which ``gen_engine.py verify`` keeps equal to ``outcome.json``)."""
    oracle = golden["python_oracle"]
    if oracle.get("outcome_kind") != "hang":
        add("hang", "golden", f"{golden['scenario']}: the B3 golden is not a hang")
        return
    checks = [e for e in python.get("events") or [] if e.get("kind") == "hang_check"]
    if not checks:
        add("hang", "python:no_check", "the Python run has no hang_check event")
        return
    check = checks[-1]
    threads = dict(python.get("leftover_recorder_threads") or {})
    threads.update(check.get("recorder_threads") or {})
    standing = {(t["function"], t["site"]) for t in threads.values()}
    if oracle.get("hang_function"):
        # start_acquisition never returns: the status stays where Python left it.
        want_status = oracle["statuses"][-1]
        if check["idle"] or check["status"] != want_status:
            add("hang", "python:status", f"Python must stay at {want_status!r} (B3 hang golden, site "
                f"{oracle['hang_site']}); status at the deadline: {check['status']!r}")
        if (oracle["hang_function"], oracle["hang_site"]) not in standing:
            add("hang", "python:site", f"no Python thread stands in {oracle['hang_function']} at "
                f"{oracle['hang_site']} (B3 hang golden); recorder threads: {threads}")
    else:
        # The call returned or raised, and threads were left blocked (process-exit hang).
        if not check["idle"]:
            add("hang", "python:status", f"Python must return to Idle (B3: {oracle.get('before_hang')}); "
                f"status at the deadline: {check['status']!r}")
        if not python.get("leftover_recorder_threads"):
            add("hang", "python:leftover", "Python left no recorder thread blocked; the B3 golden has "
                f"{sorted(oracle.get('blocked_threads') or {})}")
    for name, where in sorted((oracle.get("blocked_threads") or {}).items()):
        if where.get("function") is None:
            continue  # not a recorder frame (the system monitor's own wait)
        pair = (where["function"], where["site"])
        named = threads.get(name)
        if named is not None and (named["function"], named["site"]) == pair:
            continue
        if not name.startswith("write_") and pair in standing:
            continue  # a pool thread: its name carries a pool counter
        add("hang", f"python:thread:{name}", f"B3 hang golden: thread {name} blocked in {pair[0]} at {pair[1]}; "
            f"the Python app's recorder threads: {threads}")
    before = oracle.get("before_hang")
    statuses = [json.loads(f)["status"] for f in split_status(_all_messages(python, "status"))[0]
                if f != "<progress run>"]
    want = list(oracle["statuses"][1:]) + (["Idle"] if before else [])
    if statuses[:len(want)] != want:
        add("hang", "python:statuses", f"Python /ws statuses {statuses} do not start with the B3 golden's {want}")
    failed = _trial_failed(_all_messages(python, "diag"))
    if before:
        got = [(f.get("details") or {}).get("exception_type") for f in failed]
        if got != [before["exception"]["type"]]:
            add("hang", "python:trial_failed", f"Python must report trial_failed {before['exception']['type']} "
                f"(B3 before_hang); got {got}")
        elif failed[0].get("message") != "Recording failed: " + before["exception"]["message"]:
            add("hang", "python:trial_failed_message", f"Python trial_failed message {failed[0].get('message')!r} "
                f"!= 'Recording failed: {before['exception']['message']}'")
    elif failed:
        add("hang", "python:trial_failed", f"Python reported trial_failed although the trial never ended: {failed}")
    note(f"hang golden {golden['scenario']}: Python status at the deadline {check['status']!r}, "
         f"recorder threads {sorted((n, t['function'], t['site']) for n, t in threads.items())}")


def check_rust_expect(sc: dict, golden: dict, rust: dict, rs_work: Path, scratch: Path, add, note) -> None:
    """The Rust server against the clauses of ``rust_expect.json`` this harness can
    read (as ``harness/sim_diff.py::check_rust_expect`` does for the engine alone)."""
    expect = golden.get("rust") or {}
    deviation = golden.get("deviation")
    spec = sc["expect"]
    base = spec["base"]
    checks = [e for e in rust.get("events") or [] if e.get("kind") == "hang_check"]
    if not checks:
        add("hang", "rust:no_check", "the Rust run has no hang_check event")
        return
    check = checks[-1]
    outcome = check.get("rust_outcome") or {}
    clauses = 0
    if expect.get("hang") is False or "final_status" in expect:
        clauses += 1
        if not check["idle"] or check["status"] != expect.get("final_status", "Idle"):
            add("hang", "rust:final_status", f"{deviation}: Rust must reach {expect.get('final_status', 'Idle')!r}; "
                f"status at the deadline: {check['status']!r}")
    info = build_run_dir(scratch / "runs" / "hang" / "rust", rs_work, base, "rust", False)
    rows = sum(len(json.loads(p.read_text()).get("timestamps") or []) for p in info["sidecar_paths"])
    text = expect.get("sidecars")
    if isinstance(text, str):
        clauses += 1
        wanted = re.match(r"written \((\d+) rows", text)
        if text.startswith("none") and info["sidecars"]:
            add("hang", "rust:sidecars", f"{deviation}: no sidecar expected, Rust wrote {info['sidecars']}")
        elif text.startswith(("written", "one per segment")) and not info["sidecars"]:
            add("hang", "rust:sidecars", f"{deviation}: {text!r}, Rust wrote none")
        elif wanted and rows < int(wanted.group(1)):
            add("hang", "rust:sidecars", f"{deviation}: {rows} rows, expected at least {wanted.group(1)} ({text!r})")
    records = expect.get("records")
    if records is not None:
        clauses += 1
        n = len(info["records"])
        if (records == [] or (isinstance(records, str) and "none here" in records) or records == "none") and n:
            add("hang", "rust:records", f"{deviation}: no row expected ({records!r}), Rust inserted {n}")
        elif isinstance(records, str) and records.startswith(("normal", "one record")) and n < 1:
            add("hang", "rust:records", f"{deviation}: {records!r}, Rust inserted no row")
        elif isinstance(records, str) and records.startswith("one record") and n != 1:
            add("hang", "rust:records", f"{deviation}: {records!r}, Rust inserted {n}")
        elif n != len(info["sidecars"]):
            add("hang", "rust:records", f"{deviation}: {n} row(s) for {len(info['sidecars'])} sidecar(s)")
    if "trial_failed" in expect:
        clauses += 1
        failed = _trial_failed(_all_messages(rust, "diag"))
        want = expect["trial_failed"]
        if want is None:
            if failed:
                add("hang", "rust:trial_failed", f"{deviation}: no trial_failed expected, Rust sent {failed}")
        else:
            got = [(f.get("details") or {}).get("exception_type") for f in failed]
            messages = [re.sub(r"'[^']*\.json'", "'<recording base>.json'", f.get("message") or "") for f in failed]
            # ENOSPC is made by a write to /dev/full here, and a write error names no
            # file (in Python as in Rust); O's harness raised it from open().
            accepted = [want["message"], want["message"].replace(": '<recording base>.json'", "")]
            if got != [want["exception_type"]] or messages[0] not in accepted:
                add("hang", "rust:trial_failed", f"{deviation}: expected one trial_failed {want}; got "
                    f"{[(g, m) for g, m in zip(got, messages)]}")
    videos = expect.get("videos")
    if isinstance(videos, dict):
        for serial, text in videos.items():
            frames = re.search(r"(\d+) frames", text)
            if frames:
                clauses += 1
                if info["decoded"].get(serial) != int(frames.group(1)):
                    add("hang", f"rust:videos:{serial}", f"{deviation}: camera {serial}: decoded "
                        f"{info['decoded'].get(serial)} frame(s), expected {text!r}")
    elif isinstance(videos, str):
        clauses += 1
        if videos.startswith("no file") and info["videos"]:
            add("hang", "rust:videos", f"{deviation}: {videos!r}, Rust wrote {info['videos']}")
        elif not videos.startswith("no file"):
            # "finalized": every lane wrote what it was given, and the files decode to it.
            written = outcome.get("lane_frames_written") or {}
            for serial in outcome.get("cam_serials") or []:
                if (outcome.get("lane_truncated") or {}).get(serial):
                    add("hang", f"rust:videos:{serial}", f"{deviation}: camera {serial}: file truncated")
                if written.get(serial) != (outcome.get("lane_frames_pushed") or {}).get(serial) \
                        or info["decoded"].get(serial, 0) != (written.get(serial) or 0):
                    add("hang", f"rust:videos:{serial}", f"{deviation}: camera {serial}: pushed "
                        f"{(outcome.get('lane_frames_pushed') or {}).get(serial)}, written {written.get(serial)}, "
                        f"decoded {info['decoded'].get(serial, 0)} ({videos!r})")
    orphan_files = any(len(files) > len(info["sidecars"]) for files in info["videos"].values())
    if info["sidecar_paths"] and not orphan_files:
        for line in frame_count_model("rust", info):
            add("hang", "rust:video_model", f"{deviation}: Rust: {line}")
    elif orphan_files:
        # DV2: after the aligner's death the healthy lanes go on (and roll over) without
        # rows, so there are video segments that no sidecar describes; the 6.5 model is
        # per sidecar.  What holds is checked above: every lane wrote and decodes to
        # exactly what it was given.
        note(f"{deviation}: video files without a sidecar {info['videos']}; plan 6.5 model not applicable, "
             "pushed == written == decoded checked instead")
    for key, want in (spec.get("rust") or {}).items():
        if key == "aborted_cameras" and sorted(outcome.get("aborted_cameras") or []) != sorted(map(str, want)):
            add("hang", "rust:aborted_cameras", f"{deviation}: aborted cameras {outcome.get('aborted_cameras')}, "
                f"the scenario states {want}")
        elif key == "decoded" and info["decoded"] != {str(k): v for k, v in want.items()}:
            add("hang", "rust:decoded", f"{deviation}: decoded {info['decoded']}, the scenario states {want}")
        elif key == "rows" and rows != want:
            add("hang", "rust:rows", f"{deviation}: {rows} sidecar row(s), the scenario states {want}")
    note(f"rust_expect {golden['scenario']} ({deviation}): {clauses} clause(s) checked; Rust wrote "
         f"{len(info['sidecars'])} sidecar(s) with {rows} row(s), {len(info['records'])} row(s) in the database, "
         f"decoded {info['decoded']}")


# --------------------------------------------------------------------------------------
# The comparison
# --------------------------------------------------------------------------------------


def _load_rules(sid: str) -> tuple[dict, dict]:
    rules_http, rules_ws = {}, {}
    path = common.RESPONSIVE / f"{sid}.json"
    if path.exists():
        for entry in json.loads(path.read_text(encoding="utf-8"))["expect"]:
            if "event" in entry:
                rules_http[entry["event"]] = entry
            elif "ws" in entry:
                rules_ws[entry["ws"]] = entry
    return rules_http, rules_ws


def compare_status_runs(step, name: str, py: list[dict], rs: list[dict], rule: dict, add) -> None:
    """``/ws``: non-progress frames exactly; progress runs as E1-R."""
    py_frames, py_runs = split_status(py)
    rs_frames, rs_runs = split_status(rs)
    for kind, text in l2.diff_frames(py_frames, rs_frames):
        add(step, f"ws:{name}:{kind}", f"step {step} {name}: {text}")
    if py_frames != rs_frames:
        return
    mode = rule.get("progress", "exact")
    for k, (a, b) in enumerate(zip(py_runs, rs_runs)):
        for side, run in (("python", a), ("rust", b)):
            # Within a segment progress never goes back; a continuous trial restarts at 0.
            if any(y < x and x != 1.0 and y != 0.0 for x, y in zip(run, run[1:])):
                add(step, f"ws:{name}:progress_order", f"step {step} {name}: {side} progress run {k} goes back: "
                    f"{run[:40]}")
        if mode == "exact":
            if a != b:
                add(step, f"ws:{name}:progress", f"step {step} {name}: progress run {k}: python {len(a)} "
                    f"message(s) {a[:6]}.. != rust {len(b)} message(s) {b[:6]}..")
        else:
            low, high = int(mode.get("min", 1)), mode.get("max")
            for side, run in (("python", a), ("rust", b)):
                if len(run) < low or (high is not None and len(run) > int(high)):
                    add(step, f"ws:{name}:progress_count", f"step {step} {name}: {side} progress run {k} has "
                        f"{len(run)} message(s), outside [{low}, {high}]")


def compare(sc: dict, python: dict, rust: dict, py_work: Path, rs_work: Path, scratch: Path) -> dict:
    """Every difference of one scenario; ``{"details": [...], "notes": [...]}``."""
    problems: list[dict] = []
    notes: list[str] = []

    def add(step, field: str, text: str) -> None:
        problems.append({"key": f"{step}:{field}", "text": text})

    engine = common.engine_scenario(sc)
    hang_class = sc["class"] == "hang"
    golden = None
    if hang_class:
        golden = json.loads((common.ENGINE_FIXTURES / sc["expect"]["golden"] / "rust_expect.json").read_text())
    for side, t in (("python", python), ("rust", rust)):
        if t.get("driver_error"):
            add("driver", f"{side}:error", f"{side} driver: {t['driver_error']}")
    rules_http, rules_ws = _load_rules(sc["id"]) if sc["dv10"] else ({}, {})

    # Where the two sides stop being comparable step by step (hang-class only).
    steps = sc["steps"]
    diverge = next((i for i, s in enumerate(steps) if "hang_check" in s), len(steps)) if hang_class else len(steps)
    spread_free = {t["base"] for t in sc["trials"] if t.get("rows") is not None}

    rust_events = {(e["step"], e["kind"]): e for e in rust.get("events") or []}
    matched: set[tuple] = set()
    ws_py: dict[str, list[dict]] = {}
    ws_rs: dict[str, list[dict]] = {}
    insights: dict[str, list[dict]] = {"python": [], "rust": []}
    for pe in python.get("events") or []:
        key = (pe["step"], pe["kind"])
        step = pe["step"]
        if step >= diverge or pe["kind"] == "skipped_after_hang":
            continue
        where = f"step {step} ({pe['kind']})"
        re_ = rust_events.get(key)
        if re_ is None:
            add(step, "no_event", f"{where}: no Rust event")
            continue
        matched.add(key)
        if pe["kind"] == "expect_pending":
            for rid, pending in (re_.get("pending_actual") or {}).items():
                if pending and rules_http.get(rid, {}).get("timing") == "immediate":
                    add(step, f"pending:{rid}", f"{where}: {rid} must be answered immediately (DV10) but is pending")
        elif pe["kind"] == "http":
            where = f"step {step} {pe['request']['method']} {pe['request']['target']}"
            shape: list[str] = []
            want = l2.expected_http({**pe, "response": http_view(pe["response"], shape, where + " (python)")},
                                    rules_http.get(pe.get("id")))
            got = http_view(re_.get("response") or {}, shape, where + " (rust)")
            for line in shape:
                add(step, "wall_clock", line)
            for field in sorted(set(want) | set(got)):
                if want.get(field) == got.get(field):
                    continue
                wh, gh = want.get("headers") or [], got.get("headers") or []
                if field == "headers" and [k for k, _ in wh] == [k for k, _ in gh]:
                    for (hname, a), (_, b) in zip(wh, gh):
                        if a != b:
                            add(step, f"header:{hname}", f"{where}: header {hname}: python {a!r} != rust {b!r}")
                    continue
                add(step, field, f"{where}: {field}: python {want.get(field)!r} != rust {got.get(field)!r}"[:1500])
        elif pe["kind"] == "ws_collect":
            name = pe["name"]
            ws_py.setdefault(name, []).extend(pe["messages"])
            ws_rs.setdefault(name, []).extend(re_["messages"])
            if name in rules_ws:
                continue  # stated as a whole socket by DV10; compared below
            _compare_socket(step, name, pe["messages"], re_["messages"], sc, add, insights)
        elif pe["kind"] == "ws_reject":
            for field in ("accepted", "status", "headers", "body"):
                if pe.get(field) != re_.get(field):
                    add(step, field, f"{where}: {field}: python {pe.get(field)!r} != rust {re_.get(field)!r}")
        elif pe["kind"] == "ws_open":
            if pe.get("subprotocol") != re_.get("subprotocol"):
                add(step, "subprotocol", f"{where}: subprotocol differs")
        elif pe["kind"] == "snapshot":
            shape = []
            a = norm_db(pe["db"], shape, where + " (python)", spread_free)
            b = norm_db(re_["db"], shape, where + " (rust)", spread_free)
            for line in shape:
                add(step, "wall_clock", line)
            if a != b:
                add(step, "snapshot:db", f"{where} {pe['id']}: db differs at " + l2.first_difference(a, b, "db"))
            ta, tb = norm_tree(pe["tree"]), norm_tree(re_["tree"])
            if ta != tb:
                add(step, "snapshot:tree", f"{where} {pe['id']}: file tree: only python "
                    f"{sorted(set(ta) - set(tb))}, only rust {sorted(set(tb) - set(ta))}")
    for key in sorted(set(rust_events) - matched):
        if key[0] < diverge and key[1] != "skipped_after_hang":
            add(key[0], "extra_event", f"step {key[0]} ({key[1]}): Rust event without a Python event")

    if not hang_class:
        py_final, rs_final = python.get("final") or {}, rust.get("final") or {}
        if not py_final or not rs_final:
            add("final", "no_final", "a side produced no final state")
        else:
            for name in sorted(set(py_final.get("ws_trailing", {})) | set(rs_final.get("ws_trailing", {}))):
                a = py_final.get("ws_trailing", {}).get(name, [])
                b = rs_final.get("ws_trailing", {}).get(name, [])
                ws_py.setdefault(name, []).extend(a)
                ws_rs.setdefault(name, []).extend(b)
                if name not in rules_ws:
                    _compare_socket("final", name, a, b, sc, add, insights)
            shape = []
            a = norm_db(py_final["db"], shape, "final (python)", spread_free)
            b = norm_db(rs_final["db"], shape, "final (rust)", spread_free)
            for line in shape:
                add("final", "wall_clock", line)
            if a != b:
                add("final", "snapshot:db", "final: db differs at " + l2.first_difference(a, b, "db"))
            ta, tb = norm_tree(py_final["tree"]), norm_tree(rs_final["tree"])
            if ta != tb:
                add("final", "snapshot:tree", f"final: file tree: only python {sorted(set(ta) - set(tb))}, "
                    f"only rust {sorted(set(tb) - set(ta))}")
            # The canonical dump (plan section 8: one tool for every "dump" comparison).
            try:
                la = masked_sqldump(py_work / "data" / "recordings.db", scratch / "sqldump" / "python", spread_free)
                lb = masked_sqldump(rs_work / "data" / "recordings.db", scratch / "sqldump" / "rust", spread_free)
                diff = [(i, x, y) for i, (x, y) in enumerate(zip(la, lb)) if x != y]
                if len(la) != len(lb):
                    add("final", "sqldump:lines", f"final: sqldump.py: python {len(la)} lines, rust {len(lb)}")
                for i, x, y in diff[:10]:
                    add("final", "sqldump", f"final: sqldump.py line {i + 1}: python {x!r} != rust {y!r}"[:900])
            except Exception as e:  # noqa: BLE001
                add("final", "sqldump:error", f"final: sqldump.py could not run: {type(e).__name__}: {e}")
        for name, rule in rules_ws.items():
            rust_rule = rule.get("rust") or {}
            shape = []
            got, ins = split_diag(ws_rs.get(name, []), shape, f"ws {name} (rust)")
            insights["rust"].extend(ins)
            if rust_rule.get("same_as_python"):
                want, ins = split_diag(ws_py.get(name, []), shape, f"ws {name} (python)")
                insights["python"].extend(ins)
            else:
                want, _ = split_diag([{"text": m} if isinstance(m, str) else m
                                      for m in rust_rule.get("messages", [])], [], "")
            for kind, text in l2.diff_frames(want, got):
                add("ws", f"ws:{name}:{kind}", f"ws {name} (DV10): {text}")

    for side in ("python", "rust"):
        for line in check_insights(insights[side], f"{side} insight"):
            add("ws", f"insight_shape:{side}", line)
    if insights["python"] or insights["rust"]:
        def kinds(envs):
            return sorted({re.sub(r"[-+]?\d+(?:\.\d+)?", "#", e["message"]) for e in envs})

        notes.append(f"post-trial insights (E1-R inputs, not compared): python {kinds(insights['python'])}, "
                     f"rust {kinds(insights['rust'])}")

    for trial in sc["trials"]:
        try:
            compare_trial(sc, trial, engine, py_work, rs_work, scratch, add, notes.append)
        except Exception as e:  # noqa: BLE001  (a comparator crash is a failure of the scenario)
            add(f"trial:{trial['name']}", "error", f"trial {trial['name']}: {type(e).__name__}: {e}")

    if hang_class:
        check_python_hang(sc, golden, python, add, notes.append)
        check_rust_expect(sc, golden, rust, rs_work, scratch, add, notes.append)
        # DV10 / round 3: the Rust HTTP layer is responsive in every case.  Every step
        # from the divergence on was run on the Rust side and must have been answered.
        for e in rust.get("events") or []:
            if e["step"] < diverge:
                continue
            if e["kind"] == "skipped_after_hang":
                add(e["step"], "rust:skipped", f"step {e['step']}: the Rust side skipped a step (it hung)")
            elif e["kind"] == "http":
                want = steps[e["step"]].get("rust_status", 200)
                got = (e.get("response") or {}).get("status")
                if got != want:
                    add(e["step"], "rust:status", f"step {e['step']} {e['request']['method']} "
                        f"{e['request']['target']}: Rust answered {got}, expected {want}: "
                        f"{(e.get('response') or {}).get('body', '')[:300]}")
    else:
        if python.get("leftover_recorder_threads"):
            add("final", "python:leftover_threads", "the Python app left recorder threads blocked in a scenario "
                f"that is not hang-class: {python['leftover_recorder_threads']}")
        if (python.get("final") or {}).get("hung") or (rust.get("final") or {}).get("hung"):
            add("final", "hung", "a side hung in a scenario that is not hang-class")

    # The Rust server ends cleanly: graceful shutdown completed, nothing needs a restart.
    shutdown = rust.get("shutdown") or {}
    if shutdown.get("exit_code") != 0:
        add("final", "rust:exit_code", f"mct-acq-e2e exit code after SIGTERM: {shutdown.get('exit_code')!r} "
            "(0 = every shutdown step completed)")
    end = rust.get("end_state") or {}
    if (end.get("rig") or {}).get("needs_restart"):
        add("final", "rust:needs_restart", f"the Rust engine asks for a restart: {end['rig']['needs_restart']}")
    if end and end.get("status") != "Idle":
        add("final", "rust:status", f"the Rust server ends at {end.get('status')!r}, not Idle")
    if end.get("rig"):
        balance = end["rig"]["handle_balance"]
        if balance["images_in_use"] or balance["stream_handles"]:
            add("final", "rust:handles", f"the Rust rig still has images or streams out: {balance}")
    return {"details": problems, "notes": notes}


def _compare_socket(step, name: str, py: list[dict], rs: list[dict], sc: dict, add, insights: dict) -> None:
    rule = (sc.get("ws") or {}).get(name) or {}
    if any("text" not in m for m in py + rs):
        # /video_ws: how many preview frames reach a client is a race between the
        # recorder and the 20 ms sender; the frame geometry is not.
        low = int((rule.get("frames") or {}).get("min", 1))
        a, b = [l2._ws_repr(m) for m in py], [l2._ws_repr(m) for m in rs]
        if sorted(set(a)) != sorted(set(b)):
            add(step, f"ws:{name}:frames", f"step {step} {name}: frame kinds: python {sorted(set(a))} != rust "
                f"{sorted(set(b))}")
        for side, frames in (("python", a), ("rust", b)):
            if len(frames) < low:
                add(step, f"ws:{name}:frame_count", f"step {step} {name}: {side} sent {len(frames)} frame(s), "
                    f"fewer than {low}")
        return
    data = [d for d in (_frame_json(m) for m in py + rs) if d is not None]
    if data and all("status" in d and "type" not in d for d in data):
        compare_status_runs(step, name, py, rs, rule, add)
        return
    shape: list[str] = []
    a, ia = split_diag(py, shape, f"step {step} {name} (python)")
    b, ib = split_diag(rs, shape, f"step {step} {name} (rust)")
    insights["python"].extend(ia)
    insights["rust"].extend(ib)
    for line in shape:
        add(step, f"ws:{name}:ts", line)
    for kind, text in l2.diff_frames(a, b):
        add(step, f"ws:{name}:{kind}", f"step {step} {name}: {text}")
