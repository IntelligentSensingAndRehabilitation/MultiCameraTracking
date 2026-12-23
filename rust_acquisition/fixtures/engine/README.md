# Engine goldens (B3) and interleaving traces

One directory per scenario of `../scenarios/`, recorded from the Python oracle O (`4e91529` plus
the two fixes, plan §2.1) on `fake_pyspin` by `rust_acquisition/oracle/gen_engine.py`. Goldens come
from O only, never from the Rust engine.

```bash
python3 rust_acquisition/oracle/gen_engine.py verify              # static: layout, hashes, traces, checks
python3 rust_acquisition/oracle/gen_engine.py check [--runs N]    # rerun on O: E1-I projections reproduced
python3 rust_acquisition/oracle/gen_engine.py generate            # record scenarios that have no fixture
python3 rust_acquisition/oracle/gen_engine.py --rerecord <name>   # the ONLY way to replace a fixture
```

## Two kinds of content (plan §2)

- **E1-I**, reproduced by every rerun: `e1i.json.gz`, the projection `tools/equiv/project.py`
  computes from the fixture's own files (run level: `nodeops/*.cst.jsonl`, `status.json` without
  progress, `diagnostics.json` as a multiset; per trial: rows, config keys, event multisets,
  counters, records' names, video frame sequences). Trials raced by a stop are projected with the
  index's `rows` and without their K5-dependent values.
- **E1-R**, recorded once from one run: `trials/<k>/trace.json.gz`, the sidecars (byte for byte),
  `records.json`, `nodeops/*.grab.jsonl.gz`, `nodeops/global.jsonl`, progress entries, the order
  of diagnostics. A Rust replay of the trace must reproduce the sidecars and records exactly.

`generate` never overwrites a fixture, and `verify` compares every file with the hashes in its
`MANIFEST.json`.

## Layout

| Path | Content |
|---|---|
| `MANIFEST.json` | Oracle base commit, both patch hashes, source/harness/fixture hashes, library versions, guard status, file hashes |
| `scenario.json` | The scenario as run |
| `outcome.json` | `{kind: return \| raise \| hang, ...}`; a hang has `site` (`fra:<line>` of the blocked main thread, or `process-exit`), `threads`, `files_written`, `statuses`, `diagnostics`, `stdout_tail` |
| `steps.json` | What each step returned or raised |
| `status.json` | `[{kind: status \| progress, status[, progress]}]` |
| `diagnostics.json` | Diagnostic envelopes in emission order |
| `nodeops/<serial>.cst.jsonl` | Configure/start/teardown node-op sub-log (E1-I) |
| `nodeops/<serial>.grab.jsonl.gz` | Grab-loop sub-log (E1-R) |
| `nodeops/global.jsonl` | Every non-grab entry of every scope in `seq` order (Appendix D.9) |
| `trials/<k>/trial.json` | Step, flags (`stop_raced`, `ended_by`), counters, trace status |
| `trials/<k>/records.json` | Records returned by `start_acquisition` |
| `trials/<k>/sidecars/*.json` | Sidecars exactly as O wrote them |
| `trials/<k>/trace.json.gz` | Interleaving trace, valid against `../trace_schema.json` and the TRACE.md §9 invariants |
| `trials/<k>/image_queue/<serial>.json` | Image-queue put sequence: frame id, `null` = placeholder |
| `trials/<k>/video/<serial>.json` | Per mp4: decoded frame count and pixel-code frame-id sequence |
| `trials/<k>/preview.json` | Preview-callback sequence |
| `trials/<k>/frame_count_model.json` | The §6.5 check: decoded = `total_acquired` + frames put before a `bad_frames` exception; a file iff ≥ 1 frame; per-segment counts; pixel-code sequence = put sequence |
| `summary.json` | The facts the index's checks use |
| `rust_expect.json` | Hang-class and other deviation cases: the oracle's hang site and the Rust behaviour, citing the DV id |
| `hang_traceback.txt` | `faulthandler` dump of all threads |

Paths inside the artifacts use the fixed root `/mct-fixture` in place of the temporary run
directory. Gzip files are written with `mtime = 0`. Videos are decoded and deleted; none is stored.

A trial that raises before `cam_serials` exists (`no-live-cameras`) has no trace, and scenarios
without a trial (configure matrix, maintenance, discovery) have no `trials/` directory.

## Hang-class scenarios

Where O hangs or leaves non-daemon threads blocked, the golden is the hang itself
(`outcome.kind = "hang"`, the site, the blocked threads) and `rust_expect.json` says what Rust does
instead, citing the Deviation Ledger. `check` fails if O starts hanging somewhere else. The trace
of the hung trial is finalised at the deadline, so it is a valid prefix.

`frame_count_model.json` is `not_applicable` for cameras whose writer thread never received the
end marker: their mp4 has no `moov` atom and cannot be decoded.

## Provisional

- **Nodemap**: built on `fixtures/nodemap/synthetic_bfs.json` (`provenance: synthetic`) until WP54
  supplies a real dump; then every fixture is re-recorded under the §11 rework protocol.
- **Versions (D11)**: recorded with this container's cv2/numpy/pandas, listed in each MANIFEST.
- **Decisions**: `rust_expect.json` files encode the council's recommendations for D12 (DV14b, with
  DV14a as the stated alternative, because the plan's WP24/WP32 rows name DV14a), D16 (DV19), D26
  (DV25), D27 (DV26) and the unsigned ledger (D6). None requires the deferred DV24, DV25b or DV27.
- **Host-dependent values**: `system_info`, the autodetected NIC of `nic-autodetect` (K13) and
  `lo`'s subnet in `force-ip-auto`.
