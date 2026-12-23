# `tools/equiv`: the equivalence checker (WP07)

Compares what the Rust acquisition engine writes with what the Python oracle
writes, at the levels the plan defines (§2):

| Level | Meaning | Tool |
|---|---|---|
| E0 | same bytes | `replay`, `sqldump` |
| E1-I | same interleaving-independent values in free runs | `project` |
| E1-R | same bytes under trace replay | `replay` |
| E2 | schema plus invariants in live A/B runs | `live` |
| video | plan §6.5 | `video` (`video_equiv.py`) |
| B7 | `json_parser` report parity | `parser-parity` |
| ingest | DataJoint discovery would find the files | `ingest-dryrun` |

Python 3.10, standard library plus numpy, pandas and cv2 (already in the dev
container) and the `ffmpeg`/`ffprobe` binaries. Nothing here imports
`multi_camera.datajoint`, `pose_pipeline`, `PySpin` or `simple_pyspin`; a test
enforces it. No hardware and no network are used.

## Running

```bash
cd /workspaces/MultiCameraTracking
python3 rust_acquisition/tools/equiv <command> [args]     # 0 equivalent, 1 different, 2 usage/unreadable
python3 rust_acquisition/tools/equiv/sqldump.py db.sqlite  # every tool file also runs as a script
```

| Command | Script | Purpose |
|---|---|---|
| `replay A B` | `replay.py` | Byte diff of two files or two trees. Reports the JSON path of the first differing byte and the value-tree differences (type-exact, key-order-exact). Equal trees with different bytes fail as `serialization`. In tree mode videos are compared by name only, `.mp4` ↔ `.mkv`. |
| `project RUN [RUN2]` | `project.py` | Prints the E1-I projection of a run directory (Appendix A.4), or compares two. `--rows N` for scenarios whose stop row is interleaving-dependent. |
| `live A [B]` | `live.py` | The live rule table (§8 L-D), including the ±1 snapshot rule and, with `--healthy`, the queue-pass rules. `--records-a/-b` enables "spread recomputed by Python equals the record". |
| `video check SIDECAR...` | `video_equiv.py` | ffprobe contract, frame-count model, downstream emulation, pixel block code. |
| `video bgr DUMP RAW.npy` | | Pre-encode dump equals `cv2.cvtColor` of the raw frames, bit for bit. |
| `video fidelity VIDEO REF.npy` | | PSNR ≥ 38 dB mean / 34 dB min, luma SSIM ≥ 0.97, ≥ mp4v − 0.5 dB, alignment, black placeholders, colour identity, Mono8 range. |
| `sqldump DB [DB2]` | `sqldump.py` | Canonical SQLite dump (pragmas, `sqlite_master`, `iterdump()`, `typeof()`+`quote()` per cell), or a comparison. |
| `parser-parity A [B]` | `parser_parity.py` | `load_session` + `print_report` + `diagnose_*` text of two session directories; `--categories` for live runs. |
| `ingest-dryrun DIR` | `ingest_dryrun.py` | Runs copies of the DataJoint discovery predicates on a session directory; `--check-lock`, `--relock`. |
| `selftest` | `selftest/run_selftest.py` | Python vs Python passes; 20 seeded mutations all fail. |

Tools that execute oracle code (`live` with records, `parser-parity`,
`selftest`) load the §9.0 guards themselves.

## The oracle

`oracle_src.py` finds the oracle tree O (§2.1: `4e91529` + the two fixes):
`$MCT_ORACLE_TREE` if set, otherwise a cached copy built in the system temp
directory from `git show 4e91529:<file>` and the two patches (from
`rust_acquisition/oracle/patches/` once WP02 exports them, until then read from
the two fix worktrees with `git diff --cached 4e91529`; nothing is written
there). It refuses a tree in which either fix is missing.

`flir_recording_api.py` imports PySpin, so it is never imported. The needed
functions (`calculate_timespread_drift`, `write_metadata_queue`,
`write_image_queue`) are cut from the source with `ast` and executed verbatim.
`json_parser.py` is loaded by file path.

## Run directory layout (`project`)

```
<run>/records.json                 list of records, in file order (Appendix A.5)
<run>/sidecars/*.json              the trial's sidecars (videos may sit next to them)
<run>/nodeops/<serial>.cst.jsonl   configure/start/teardown node-op sub-log   (E1-I)
<run>/nodeops/<serial>.grab.jsonl  grab-loop sub-log                           (E1-R, ignored)
<run>/status.json                  [{"kind": "status"|"progress", ...}, ...]
<run>/diagnostics.json             diagnostic envelopes (Appendix C.1)
<run>/image_queue/<serial>.json    video frame-id sequence, null = placeholder (--video-sequences)
```

Every part is optional. The projection's `parts` list names what was found, so a
part missing on one side is a difference. This layout is the contract for WP05
(`gen_engine.py`) and WP25 (`sim_diff.py`).

## Frame-count model (`video check`)

Per camera, over all of its files of the trial, `encfail` unions included:

```
decoded = total_acquired + extra_after_put − sink_dropped − frames_missing
```

| Term | Source |
|---|---|
| `total_acquired` | final sidecar `camera_error_summary` (K8); the trace's `lane_put` count when there is no sidecar |
| `extra_after_put` | trace `lane_put` count − `total_acquired` (a `bad_frames` exception after the image put), or the run log's `extra_frames` |
| `sink_dropped` | MKV tag `MCT_SINK_DROPPED` (frames), or the run log |
| `frames_missing` | MKV tag `MCT_TRUNCATED`, or the run log |

A file exists iff the camera has at least one frame to show. With a trace, each
segment's decoded count must equal its `lane_put` count. A lane with
`MCT_LANE_FAILED` or a non-zero `MCT_SINK_DROPPED` is reported as "lane failed at
frame k" (or "lane shed at frame k" for reason `structurally_slow`) and passes
when the counts agree with the model; unexplained loss is still a mismatch.
`MCT_RECORDER_DROPS` is reported and does not enter the model.

Formats accepted, because no producer has fixed them yet:

- tag values: an integer (`12`), a JSON object (`{"first_unencoded_frame": 8, "reason": "encoder_error"}`) or `k=v,k=v`; recognised keys `sink_dropped`/`frames`, `frames_missing`, `first_shed_frame`/`first_unencoded_frame`/`frame`, `reason`;
- run log (`--run-log`): JSON lines, any object with a `serial` and one or more of `total_acquired`, `extra_frames`, `sink_dropped`, `frames_missing`, `lane_failed`, `recorder_drops`. The last line per serial and field wins and overrides the tags. Non-JSON lines are ignored.

`encfail` files (DV16) and shed lanes (L4s) are deferred mechanisms (§14): the
checker handles them, no v1 producer emits them.

`--ext mp4` checks the Python oracle's own files (mp4v), which is how the
self-test runs the model on O's output.

## Pixel block code (`pixel_code.py`)

The layout is owned by WP02 and defined once, in
`rust_acquisition/oracle/pixel_code.py` (64×64 block, 8×8 cells: 32-bit serial
code, frame id mod 2²⁴, CRC-8). `pixel_code.py` here is only an adapter that
loads that file by path; it adds the plan's placeholder rule (max pixel ≤ 3 over
the whole frame). `--pixel-code-module FILE` or `$MCT_PIXEL_CODE_MODULE` selects
another definition with the same functions. Frame ids are compared modulo 2²⁴.

## Ingest dry-run and the staleness lock

`ingest_dryrun.py` holds copies of three DataJoint-side predicates
(`import_recording`'s listing loop, `_push_calibration_videos`' glob and prefix
rule, `run_AniposeLib_calibration`'s glob and camera-id regex).
`ingest_predicates.lock.json` pins a sha256 of `ast.unparse` of each original
statement. If the original changes, every dry-run fails with `predicates_stale`
until the copy is updated and `ingest-dryrun --relock` is run. The directory is
checked in the state ingest sees it, i.e. after the bridge's `.mkv` → `.mp4`
remux; an `.mkv`-only directory fails with "the bridge remux has not run".

## Self-test

```bash
python3 rust_acquisition/tools/equiv selftest [--seed N]
PYTHONPATH=$PWD pytest -p rust_acquisition.oracle.guards rust_acquisition/tools/equiv/selftest
MCT_CORPUS_DIR=/data PYTHONPATH=$PWD pytest -p rust_acquisition.oracle.guards \
    rust_acquisition/tools/equiv/selftest/test_corpus.py     # read-only, production sidecars
```

`selftest/scenario.py` generates a small run by feeding O's unmodified
`write_metadata_queue` and `write_image_queue` a seeded frame stream: one
max-frames trial and one continuous trial with a rollover, a recovered skip and
pixel-coded videos. Runs `a` and `a2` share all seeds; `b` differs only in the
interleaving seed (wall-clock jitter, queue depths, temperatures, envelope
order). All checkers must pass on those; then each of 20 mutations, applied at a
seeded position to a copy of `a`, must fail with its expected rule id.

Limits of the self-test, stated plainly:

- The Python side is the oracle's writer functions driven by a synthetic
  aligner, not the full `FlirRecorder`: `fake_pyspin` (WP02) does not exist yet.
  WP05 will exercise the tools on full engine runs.
- The MKV tests use ffmpeg + libx265/libx264 as a stand-in for the Rust encoder.
  NVENC is not exercised (pending EXT-4).
- cv2 here is 5.0.0. Goldens that depend on the production cv2 version are
  provisional until D11.

## Notes for other packages

- **WP31/WP33 (placeholders).** With the stand-in encoder, a black placeholder
  coded as an ordinary P-frame after textured frames decoded with a maximum
  pixel of 11–39 (libx265 `ultrafast`, crf 10–28) and 6–51 (libx264), depending
  on content, against the §6.5 limit of 3. Forcing a key frame on the
  placeholder gave 0 in every case. v1 "encodes placeholders normally", so G2
  should measure this on the real encoder.
- **WP26/WP32 (tags, run log).** The accepted tag and run-log formats are listed
  above; tell this package if the producers choose something else.
- `live`'s `real_times_filename` rule converts the filename's local time to UTC
  with this host's time zone; pass `--utc-offset-hours` when checking files from
  a host in another zone.
