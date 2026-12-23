"""A small, deterministic "Python engine run" for the self-test.

The oracle fakes (``fake_pyspin``, WP02) do not exist yet, so the full
``FlirRecorder`` cannot be run here. What can be run unmodified are the two
functions that produce the outputs this package compares: O's
``write_metadata_queue`` (sidecars and records) and ``write_image_queue``
(videos). This module plays the aligner and the grab threads: it feeds those
functions a seeded, internally consistent frame stream, and writes the remaining
run artefacts (node-op log, status and diagnostic sequences, a recordings
database) in the layout ``project.py`` documents.

Two seeds: ``seed`` fixes everything that is interleaving-independent (frame
ids, timestamps, skips, config); ``interleave`` fixes what a second run of the
same scenario would do differently (wall-clock jitter, queue depths, wait
cycles, temperatures). Two runs with the same ``seed`` and different
``interleave`` are the "Python vs Python" pair.

Layout of a generated run::

    <root>/clean/   one max-frames trial, 1 file, no skips, level-1 diagnostics
    <root>/roll/    one continuous trial, 2 segments, one recovered skip, videos
    <root>/recordings.db

Each of ``clean`` and ``roll`` is a ``project.py`` run directory.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import io
import json
import os
import random
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from queue import Queue
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .. import oracle_src, pixel_code

SERIALS = ["21219799", "21219801"]
FPS = 29.08
PERIOD_NS = int(round(1e9 / FPS))
WIDTH, HEIGHT = 160, 128
T0_UTC = dt.datetime(2026, 12, 9, 12, 0, 0)
CLEAN_ROWS = 60
SEG_LEN = 6
#: Camera index and frame index (within the roll trial) of the dropped frame.
SKIP_CAM, SKIP_AT = 1, 3


@dataclass
class Run:
    root: Path
    seed: int
    interleave: int
    #: Per trial and serial: the image-queue items (raw frame or None = placeholder, frame id).
    feeds: Dict[str, Dict[str, List[Tuple[Optional[np.ndarray], Optional[int], str]]]] = field(default_factory=dict)

    @property
    def clean(self) -> Path:
        return self.root / "clean"

    @property
    def roll(self) -> Path:
        return self.root / "roll"

    def sidecars(self, trial: str) -> List[Path]:
        records = json.loads((self.root / trial / "records.json").read_text())
        return [self.root / trial / "sidecars" / (Path(r["filename"]).name + ".json") for r in records]


def raw_frame(serial: str, frame_id: int) -> np.ndarray:
    """A BayerRG8 frame: smooth gradient, a moving bright square, and the pixel code."""
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH]
    img = (40 + (x * 90) // WIDTH + (y * 60) // HEIGHT).astype(np.uint8)
    cx = 70 + (frame_id * 5) % 70
    img[80:112, cx:cx + 16] = 230
    return pixel_code.load().stamp(img, serial, frame_id)


def _real_time(t: dt.datetime) -> str:
    return t.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def _frame(base: str, t: dt.datetime, ts: List[int], ids: List[int], extra: Dict[str, Any]) -> Dict[str, Any]:
    n = len(SERIALS)
    return {"base_filename": base, "real_times": _real_time(t), "local_times": t, "timestamps": ts,
            "frame_id": ids, "camera_serials": list(SERIALS), "exposure_times": [15000] * n,
            "frame_rates_requested": [30] * n, "frame_rates_binning": [30] * n, **extra}


def _row_extra(rng: random.Random, row: int, healthy_waits: bool) -> Dict[str, Any]:
    wait = 1 if (healthy_waits and row % 3 == 1) else 0
    return {
        "sync_wait_cycles": wait,
        "queue_depths": {s: rng.randint(0, 3) for s in SERIALS},
        "frame_id_cross_delta": {s: 0 for s in SERIALS},
        "sync_bottleneck_cameras": [rng.choice(SERIALS)] if wait else [],
    }


def _config(seed_rng: random.Random, il_rng: random.Random, counters: Dict[str, Dict[str, int]],
            skips: List[dict], snapshots: int) -> Dict[str, Any]:
    temps = {s: 41.0 + i for i, s in enumerate(SERIALS)}
    return {
        "chunk_data": False,
        "camera_config_hash": "%010x" % seed_rng.getrandbits(40),
        "camera_info": {s: {"lens": "F1.4/6mm", "position": i} for i, s in enumerate(SERIALS)},
        "meta_info": {"system": "selftest", "note": "café"},
        "system_info": {"system": "Linux", "hostname": "selftest", "release": "6.8.0", "version": "#1",
                        "architecture": "x86_64", "processor": "x86_64"},
        "camera_error_counters": counters,
        "camera_stream_stats": {s: {"TransferQueueOverflowCount": 0} for s in SERIALS},
        "system_snapshots": [{"t": 10.0 * (k + 1), "nic": "enp6s0", "rx_dropped": 0,
                              "cpu_percent": round(il_rng.uniform(5, 30), 1)} for k in range(snapshots)],
        "ptp_offset_start": {s: il_rng.randint(-400, 400) for s in SERIALS},
        "ptp_offset_end": {s: il_rng.randint(-400, 400) for s in SERIALS},
        "camera_temperature_start": {s: round(temps[s] + il_rng.uniform(-0.5, 0.5), 2) for s in SERIALS},
        "camera_temperature_end": {s: round(temps[s] + 0.8 + il_rng.uniform(-0.5, 0.5), 2) for s in SERIALS},
        "frame_skip_events": skips,
        "ptp_jump_events": [],
    }


def _counters(totals: Dict[str, int], gaps: Dict[str, int]) -> Dict[str, Dict[str, int]]:
    return {s: {"incomplete_frames": 0, "exceptions": 0, "image_none": 0, "bad_frames": 0,
                "total_acquired": totals[s], "frame_id_gaps": gaps.get(s, 0)} for s in SERIALS}


@contextlib.contextmanager
def _cwd(path: Path):
    """The engine writes relative paths from its working directory (plan §6.1);
    do the same so file names in records do not depend on where the run lives."""
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def _write_metadata(frames: List[dict], first_base: str, config: Dict[str, Any], out_dir: Path) -> List[dict]:
    """Run O's ``write_metadata_queue`` synchronously; return the records."""
    fn = oracle_src.load_fra_functions(["calculate_timespread_drift", "write_metadata_queue"])
    json_queue: Queue = Queue()
    records_queue: Queue = Queue()
    for f in frames:
        json_queue.put(f)
    json_queue.put(None)
    with contextlib.redirect_stdout(io.StringIO()), _cwd(out_dir):
        fn["write_metadata_queue"](json_queue, records_queue, first_base, config)
    records = []
    while not records_queue.empty():
        records.append(records_queue.get())
    return records


def write_videos(feed: List[Tuple[Optional[np.ndarray], Optional[int], str]], serial: str, trial_dir: Path) -> None:
    """Run O's ``write_image_queue`` synchronously on one camera's image-queue items."""
    fn = oracle_src.load_fra_functions(["write_image_queue"])
    q: Queue = Queue()
    for i, (raw, _fid, base) in enumerate(feed):
        im = raw if raw is not None else np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        q.put({"im": im, "timestamps": 0 if raw is None else 10**12 + i * PERIOD_NS,
               "real_times": i / FPS, "base_filename": base})
    q.put(None)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), \
            np.errstate(all="ignore"), _cwd(trial_dir):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fn["write_image_queue"]("unused", q, serial, "BayerRG8", FPS, "continuous", SEG_LEN)


def _dump_records(records: List[dict], path: Path) -> None:
    path.write_text(json.dumps(records, default=lambda o: o.isoformat(sep=" ")) + "\n")


def _aux(trial_dir: Path, seed_rng: random.Random, il_rng: random.Random, feeds: Dict[str, list]) -> None:
    """Node-op logs, status and diagnostic sequences, image-queue sequences."""
    (trial_dir / "nodeops").mkdir()
    for s in SERIALS:
        ops = [{"op": "init"}, {"op": "set", "node": "ExposureTime", "value": 15000},
               {"op": "set", "node": "GevSCPSPacketSize", "value": 9000},
               {"op": "execute", "node": "TimestampLatch"}, {"op": "begin_acquisition"},
               {"op": "end_acquisition"}, {"op": "deinit"}]
        (trial_dir / "nodeops" / f"{s}.cst.jsonl").write_text("".join(json.dumps(o) + "\n" for o in ops))
        grabs = [{"op": "get_next_image", "n": i} for i in range(il_rng.randint(3, 9))]
        (trial_dir / "nodeops" / f"{s}.grab.jsonl").write_text("".join(json.dumps(o) + "\n" for o in grabs))
    status = [{"kind": "status", "value": "Recording"}]
    status += [{"kind": "progress", "value": i} for i in range(il_rng.randint(2, 6))]
    status += [{"kind": "status", "value": "Idle"}]
    (trial_dir / "status.json").write_text(json.dumps(status) + "\n")
    envelopes = [{"type": "session_insight", "level": "warn", "code": f"camera_note_{s}", "message": "note",
                  "details": {"serial": s}, "ts": f"2026-12-09T12:00:0{il_rng.randint(0, 9)}.000000Z"}
                 for s in SERIALS]
    il_rng.shuffle(envelopes)
    (trial_dir / "diagnostics.json").write_text(json.dumps(envelopes) + "\n")
    (trial_dir / "image_queue").mkdir()
    for s, feed in feeds.items():
        (trial_dir / "image_queue" / f"{s}.json").write_text(json.dumps([fid for _, fid, _ in feed]) + "\n")


def _write_db(path: Path, records: List[dict]) -> None:
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE recordings (id INTEGER NOT NULL, filename VARCHAR, timestamp_spread INTEGER, "
                "recording_timestamp DATETIME, duration FLOAT, frame_skip_count INTEGER, PRIMARY KEY (id))")
    for r in records:
        con.execute("INSERT INTO recordings (filename, timestamp_spread, recording_timestamp, duration, "
                    "frame_skip_count) VALUES (?, ?, ?, ?, ?)",
                    (Path(r["filename"]).name, r["timestamp_spread"],
                     r["recording_timestamp"].strftime("%Y-%m-%d %H:%M:%S.%f"), r["duration"],
                     r["frame_skip_count"]))
    con.commit()
    con.close()


def generate(root: Path, seed: int = 20261209, interleave: int = 0, videos: bool = True) -> Run:
    """Generate one run under ``root`` (which must not exist or be empty)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    seed_rng = random.Random(seed)
    il_rng = random.Random((seed << 8) ^ (interleave + 1))
    run = Run(root, seed, interleave)
    first_id = {s: seed_rng.randint(100, 5000) for s in SERIALS}
    cam_offset = {s: seed_rng.randint(0, 900) for s in SERIALS}  # ns, constant per camera
    all_records: List[dict] = []

    # --- clean: max-frames, one file -------------------------------------
    trial = root / "clean"
    (trial / "sidecars").mkdir(parents=True)
    base = f"sidecars/clean_{T0_UTC:%Y%m%d_%H%M%S}"
    jitter = il_rng.uniform(0.05, 0.4)
    frames = []
    for r in range(CLEAN_ROWS):
        t = T0_UTC + dt.timedelta(seconds=jitter + r / FPS)
        ts = [10**12 + r * PERIOD_NS + cam_offset[s] for s in SERIALS]
        frames.append(_frame(base, t, ts, [first_id[s] + r for s in SERIALS], _row_extra(il_rng, r, True)))
    config = _config(seed_rng, il_rng, _counters({s: CLEAN_ROWS for s in SERIALS}, {}), [], snapshots=0)
    # Both trials use the same camera config, as two trials of one session do.
    hash_and_info = {k: config[k] for k in ("camera_config_hash", "camera_info", "meta_info", "system_info")}
    records = _write_metadata(frames, base, config, trial)
    _dump_records(records, trial / "records.json")
    all_records += records
    _aux(trial, seed_rng, il_rng, {})

    # --- roll: continuous, 2 segments, one recovered skip on SKIP_CAM -----
    trial = root / "roll"
    (trial / "sidecars").mkdir(parents=True)
    t_roll = T0_UTC + dt.timedelta(seconds=60)
    bases = [f"sidecars/roll_{t_roll + dt.timedelta(seconds=10 * k):%Y%m%d_%H%M%S}" for k in range(2)]
    skip_serial = SERIALS[SKIP_CAM]
    frames = []
    feeds: Dict[str, list] = {s: [] for s in SERIALS}
    jitter = il_rng.uniform(0.05, 0.4)
    for r in range(2 * SEG_LEN):
        b = bases[r // SEG_LEN]
        t = t_roll + dt.timedelta(seconds=jitter + r / FPS)
        ts, ids = [], []
        for c, s in enumerate(SERIALS):
            fid = first_id[s] + r
            placeholder = c == SKIP_CAM and r == SKIP_AT
            ts.append(0 if placeholder else 10**12 + r * PERIOD_NS + cam_offset[s])
            ids.append(fid)
            feeds[s].append((None if placeholder else raw_frame(s, fid), None if placeholder else fid, b))
        frames.append(_frame(b, t, ts, ids, _row_extra(il_rng, r, False)))
    skips = [{"frame_idx": SKIP_AT, "camera_serial": skip_serial,
              "expected_frame_id": first_id[skip_serial] + SKIP_AT,
              "actual_frame_id": first_id[skip_serial] + SKIP_AT + 1, "gap_size": 1, "recovered": True}]
    config = _config(seed_rng, il_rng, _counters({s: 2 * SEG_LEN for s in SERIALS}, {skip_serial: 1}), skips,
                     snapshots=0)
    config.update(hash_and_info)
    records = _write_metadata(frames, bases[0], config, trial)
    _dump_records(records, trial / "records.json")
    all_records += records
    _aux(trial, seed_rng, il_rng, feeds)
    run.feeds["roll"] = feeds
    if videos:
        for s in SERIALS:
            write_videos(feeds[s], s, trial)

    _write_db(root / "recordings.db", all_records)
    return run
