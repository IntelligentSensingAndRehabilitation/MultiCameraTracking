# Sidecar goldens (B2)

Golden outputs of the Python oracle's JSON sidecar writer, `write_metadata_queue`, for the
B2 matrix of the plan (§8 L-B, Appendix A), plus the scope of the production-corpus
reconstruction. Equivalence level: **E0** (the Rust writer must produce the same bytes
and the same records from the same item and mutation stream).

Everything under `cases/` and `MANIFEST.json` is generated. Do not edit by hand.

| Path | Written by | Content |
|---|---|---|
| `cases/<name>/case.json` | `oracle/gen_sidecar.py` | Writer input: initial `config_metadata`, the items, the live mutations |
| `cases/<name>/files/<base>.json` | the oracle's writer | The sidecar bytes, one file per segment |
| `cases/<name>/expected.json` | `oracle/gen_sidecar.py` | Outcome, file list with SHA-256, records |
| `cases/<name>/stdout.txt` | the oracle's writer | What the writer printed (informative, not an E0 target) |
| `MANIFEST.json` | `oracle/gen_sidecar.py` | Oracle identity, source hashes, library versions, case list, corpus scope |
| `corpus_scope.json` | `oracle/corpus_to_trace.py --update-scope` | Corpus scope; embedded in `MANIFEST.json` as `corpus` |

## The oracle

The goldens come from the unmodified `write_metadata_queue` of the oracle tree
**O = `4e91529` + the D2 fix + the D13 fix** (plan §2.1). The generator accepts only a
`flir_recording_api.py` whose SHA-256 equals `x-oracle.o_sha256` in
`../trace_schema.json`. Neither fix touches the JSON writer.

How the writer is driven (details in the docstring of `gen_sidecar.py`):

- one thread, a real `queue.Queue` filled in advance, a real unbounded records queue;
- `config_metadata` from O's `FlirRecorder._prepare_config_metadata` (hash and salt from
  `get_config_hash`), file names from O's `update_filename`, row skeletons from O's
  `initialize_frame_metadata`;
- the rows are built by a model of the grab loop and the aligner inside the generator
  (gap rule, placeholders, K3/K4 break, cross delta, segment-relative index, PTP-jump and
  timespread-alert rules). The real grab loop and aligner are tested by B3, not here;
- `system_info` is a fixed dict, so the bytes do not depend on the host.

The driver was cross-checked two ways: 34 production sidecars are re-emitted byte for
byte through it (below), and a case whose mutations all precede the first `get()` gives the
same bytes when the writer runs on its own thread behind a plain `Queue` and `join()`.

## `case.json`

```
schema            "mct-sidecar-case", version 1
name, description, covers     covers = plan quirk ids / appendix sections
aligner_reachable false for rows the current aligner cannot produce (empty_diag_lists_*)
cam_serials       column order
camera_config_yaml, config_hash_salt, diagnostics_level   informative provenance
json_file         the writer's json_file argument (base name, no directory, no extension)
config_metadata   the live dict as it is when the writer thread starts
events            in the order the writer experiences them
```

Events:

- `{"kind": "json_get", "item": <row>}`: the next item from the JSON queue; `item: null` is
  the end marker (`None`). A row has the keys of Python's `frame_metadata` in insertion
  order: `real_times`, `local_times`, `timestamps`, `frame_id`, `camera_serials`,
  `exposure_times`, `frame_rates_requested`, `frame_rates_binning`, [`frame_id_abs`],
  [`chunk_serial_data`, `serial_msg`], `sync_wait_cycles`, `sync_bottleneck_cameras`,
  `queue_depths`, `frame_id_cross_delta`, `base_filename` (a base name; a change of
  `base_filename` is what makes the writer roll over).
- `{"kind": "mutate", "at": "before_get", "ops": [...]}`: other threads changed the live
  `config_metadata` before the writer's next `get()` returned.
- `{"kind": "mutate", "at": "after_dump", "file_index": k, "ops": [...]}`: a change between
  the `json.dump` of file `k` and the reads that feed its record (the record's
  `frame_skip_count` is a second, later read of the live list; TRACE.md `record_counts`).

Mutation ops (`path` = dict keys and list indices from the `config_metadata` root):
`{"op": "set", "path", "value"}` assigns a key (a new key goes last),
`{"op": "append", "path", "value"}` appends to a list, `{"op": "add", "path", "delta"}` adds
to an integer counter.

A consumer applies the events in order: this is quirk K8 (rollover files serialize the
live state at the moment they are written, including teardown keys when the writer is
late). Changes in the middle of one `json.dump` are not modelled.

### Value encoding

The encoding keeps every distinction the Python writer can see (it follows
`trace_schema.json`):

| Python | JSON |
|---|---|
| `int`, `str`, `bool`, `None`, `list` | as is; a plain JSON number is always an integer |
| `float` | `{"$f64": "<16 hex digits, IEEE-754 bits, big-endian>", "repr": "<informative>"}` |
| naive `datetime` | `{"$datetime": "YYYY-MM-DDTHH:MM:SS.ffffff"}` |
| `dict` with `str` keys | object, insertion order significant |
| `dict` with `int` keys (YAML `camera-info`) | `{"$intkeys": {"<int>": ...}}`; `json.dump` writes such keys as strings |

`config_metadata` also holds keys the writer never reads (`acquisition_type`,
`video_segment_len`, and in the no-config case `exposure_times`, `frame_rate_requested`);
they are kept because Python's dict has them.

## `expected.json`

```
outcome                      "ok" or "raises"
exception                    exception class name when the writer raised (K37), else null
json_queue_unfinished_tasks  0 for "ok"; 1 for K37 (json_queue.join() would hang)
files[]                      in writing order: filename, path, sha256, size, rows, keys,
                             live_config {file_index, present, frame_skip_events,
                             ptp_jump_events, camera_error_counters} (the K8 view of the file,
                             same shape as the trace's live_config event)
records[]                    one per file, in order (Appendix A.5)
stdout_sha256                of stdout.txt
```

Record fields: `filename` (base name), `timestamp_spread` (`$f64`, or the plain integer
`-1` of the NaN/inf branch; `timestamp_spread_type` says which, because Python returns an
`int` there and SQLite stores it as INTEGER), `recording_timestamp` (`$datetime`),
`duration` (`$f64`), `frame_skip_count`.

`zero_rows_raises` records Python's behaviour for K37. Rust deliberately differs (DV1: no
sidecar, no records, no hang).

## The matrix

`MANIFEST.json` → `matrix` maps each plan dimension to case names, and `cases[].covers`
lists the quirks each case exercises. In short:

- `grid_{plain,chunk,serial}_d{0,1}_seg{1,2,3}`: chunk × serial × diagnostics level × 1/2/3
  files, clean rows (all three compactable keys deleted).
- `compaction_*`, `empty_diag_lists_*`: every reachable combination of kept and deleted
  keys, per-file compaction, and the empty-list rules of Appendix A.3.
- `placeholder_*`, `nan_spread_single_row_placeholder`, `negative_gap`: skip recovery rows,
  K3, K4/K44, the int `-1` spread, a negative gap.
- `no_config_*`, `salt_*`, `excluded_serial`, `meta_*`: configuration-derived keys,
  including non-ASCII and non-finite `meta_info`.
- `ptp_jump_*`, `diag_*`, `spread_aligned_exact`: level-1 diagnostics keys and K7 indices.
- `rollover_*`, `late_writer_*`, `record_count_after_dump`: K8.
- `one_camera`, `single_row`, `twelve_cameras_chunk_serial`, `zero_rows_raises`: shapes.

The generator asserts, for each case, that the golden really has the property the case
is named for (for example that the key is absent, or that the spread is the int `-1`).

## Regenerating and checking

```
python3 rust_acquisition/oracle/gen_sidecar.py            # rewrite cases/ and MANIFEST.json
python3 rust_acquisition/oracle/gen_sidecar.py --check    # two fresh runs, byte-compared with
                                                          # each other and with this directory
```

Both load the §9.0 guards first and need no hardware, no DataJoint and no network.
`--oracle-tree DIR` or `MCT_ORACLE_TREE` selects an existing checkout of O; otherwise the
one source file is materialised in a temporary directory from git objects.

**Provisional (D11).** The production acquisition image's package versions were not
available. The sidecar bytes depend only on the standard-library `json` module. The
records' `timestamp_spread` bits also depend on numpy/pandas (versions in
`MANIFEST.json`); regenerate with the production versions when D11 is answered.

## Corpus reconstruction

`oracle/corpus_to_trace.py` rebuilds every in-scope production sidecar under
`$MCT_CORPUS_DIR` into a `case.json` (same format, `"reconstructed": true`), re-emits it
with the oracle's writer and requires identical bytes. It also compares the recomputed
`timestamp_spread` with `recordings.db`.

```
MCT_CORPUS_DIR=/data python3 rust_acquisition/oracle/corpus_to_trace.py           # report
MCT_CORPUS_DIR=/data python3 rust_acquisition/oracle/corpus_to_trace.py --gate    # M1 gate
MCT_CORPUS_DIR=/data python3 rust_acquisition/oracle/corpus_to_trace.py --update-scope
```

- **Scope.** In scope = `diagnostics_version == 2`, keys within Appendix A.1 and in its
  order, every always-emitted key present, consistent per-row lists. The excluded files,
  with reasons, are in `MANIFEST.json` → `corpus.excluded` (as of 2026-12-09: 34 in scope,
  5 excluded: 4 pre-v2 files and 1 from an older v2 writer).
- **PHI.** The corpus is never copied into the repository. The committed scope identifies
  files only by the SHA-256 of their bytes, sizes, row and camera counts and key names.
  Cases, re-emitted files, `index.json` (id → path) and `report.json` are written to
  `--out`, default `/data/rust-acq-test/corpus/` (`<out>/c_<sha256[:16]>/{case.json,
  files/, expected.json}`).
- **Gate.** `--gate` fails if `MCT_CORPUS_DIR` is unset, if there are fewer in-scope files
  than `corpus.in_scope_count`, if a listed in-scope file is missing, if a file is not
  reproduced, or if an excluded file is not in the reviewed list.
- **Limits.** `local_times` is not stored in a sidecar, so a reconstructed case uses the
  parsed `real_times`; its records' `recording_timestamp` and `duration` are not the
  original values. Each file is rebuilt as a one-file trial.
