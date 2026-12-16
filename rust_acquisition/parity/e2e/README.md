# L2.5: scripted end-to-end twin (WP48)

Plan section 8, row "L2.5"; section 11, row WP48. This is the level between the L2
API twin (both servers on a *stub* recorder) and the bench (real cameras): both
servers run their **real recorder** on **scripted cameras**, and one driver talks to
both over REST and WebSocket.

| side | server | recorder | cameras | video |
|---|---|---|---|---|
| Python | the unmodified FastAPI app of oracle tree O | O's `FlirRecorder` | `oracle/fake_pyspin.py` | `.mp4` / `mp4v` |
| Rust | `mct-acq-e2e --backend scripted` (`server/`) | the real engine (`acquisition-core`), `buffers.mode=parity` | `ScriptedSpin` | `.mkv` / H.265 (libx265) |

Nothing here opens a camera, loads Spinnaker, talks to DataJoint or touches port
8000: both servers bind ephemeral loopback ports, the Rust binary refuses
`MCT_PRODUCTION=1`, and the Python side runs under `oracle/guards.py`.

## Running

```bash
cd rust_acquisition && source env.sh
(cd parity/e2e/server && CARGO_TARGET_DIR=<dir> cargo build --offline)

cd parity
export MCT_ACQ_E2E_BIN=<dir>/debug/mct-acq-e2e
# one test per scenario (+ the comparator's own tests); about 2.5 minutes
PYTHONPATH=/workspaces/MultiCameraTracking python3 -m pytest \
    -p rust_acquisition.oracle.guards -p no:cacheprovider e2e/test_l25.py
# or the plain runner: every difference, pinned or not
PYTHONPATH=/workspaces/MultiCameraTracking python3 -m e2e.runner -v [--only ID ...] [--keep DIR]
```

The oracle tree is `$MCT_ORACLE_TREE` or `/data/rust_acq_tests/O`; it is verified
with `oracle/make_oracle_tree.sh --verify` before every Python run. Scratch output
(two working directories with the videos, a few MB per scenario) lives in a
temporary directory and is deleted; `--keep` copies it.

## Files

| file | what |
|---|---|
| `scenarios/*.yaml` | the 15 scenarios, one per item of the WP48 list |
| `rigs/*.yaml` | two rigs of this twin: `clean-2cam` at 20 Hz, so that a REST stop lands in a known frame range. Every other scenario runs a B3 rig of `fixtures/scenarios` unchanged |
| `common.py` | scenario loading; `E2EDriver`: the oracle's `gen_api_transcripts.Driver` plus the step kinds below |
| `py_side.py` | one scenario against the Python app, in a fresh process |
| `rust_side.py` | the same scenario against `mct-acq-e2e` |
| `compare.py` | the comparison (table below) |
| `runner.py` | runs both sides and compares |
| `test_l25.py` | pytest wrapper; applies `known_gaps.json` |
| `responsive_expect/<id>.json` | hand-written DV10 expectation (schema of `fixtures/api/responsive_expect`) |
| `known_gaps.json` | differences rooted outside this directory, each with owner, place and change |
| `server/` | the `mct-acq-e2e` binary: a standalone Cargo package (own `[workspace]`, own lock file) that links the workspace crates by path, so the workspace manifest is untouched |

### Why a separate binary

`mct-acq` (`crates/api-server/src/main.rs`) has no `--backend scripted`. Until it
has, `server/src/main.rs` composes exactly the same parts (`engine_bridge::scripted`,
`ServerConfig::from_env`, `test_control::prepare`, `shutdown::serve`) and adds a
second loopback port with the rig controls the driver needs:

| control route | use |
|---|---|
| `POST /intervene {op, serial}` | `ScriptedRig::apply_intervention` (kill / remove / restore a camera) |
| `POST /stall {op, seconds}` | `ScriptedRig::set_call_stall`: a slow `Init`, for DV10 |
| `GET /outcome` | the last trial's `TrialOutcome`: records, failure, per-lane frames pushed / written, aborted cameras |
| `GET /rig` | handle balance, `needs_restart`, per-camera statistics |

The encoder is libx265 (`--encoder x265`, the default, feature `x265`);
`--encoder mock` exists for hosts without the FFmpeg libraries and is not what the
tests use. The 10 s PTP wait and the 15 s reset wait are scaled by the scenario's
`pure_wait_scale` on both sides (`recording_clock.ShortenedAsyncio` in Python,
`--pure-wait-scale` in Rust).

## Scenario format

A scenario names a rig (`engine_scenario`: `rigs/` first, then `fixtures/scenarios`;
only its `rig`, `config` and `faults` are used) and lists driver steps. The step
kinds of the L2 stub scenarios (`fixtures/stub_scenarios/README.md`: `http`,
`ws_open`, `ws_collect`, `wait_status`, `control`, `snapshot`, `join`,
`expect_pending`, ...) work unchanged; an engine-backed run adds:

| step | meaning |
|---|---|
| `rig: {op, serial}` | fake-level intervention on a camera |
| `stall: {op, seconds\|null}` | every later `Init` (...) of a camera waits |
| `wait_progress: {ws, count}` | wait until `count` progress messages arrived (to place a stop) |
| `sidecar_fault: {recording, errno}` / `clear` | the sidecar of that recording cannot be written (Python: `open` raises; Rust: the path is a link to `/dev/full`) |
| `hang_check: {deadline, settle}` | wait for `Idle`; a side still busy at the deadline is hung, and its remaining steps are skipped |

`trials:` lists what is compared file by file: `base` (recording path without the
time suffix), `video_sequences` (decoded frame-id sequences are part of E1-I),
`rows` (stop-raced trial: rows guaranteed before the stop), `counts: model`
(decoded counts need not be equal, only satisfy 6.5 on each side), `python:` /
`rust:` (facts the scenario states, e.g. `decoded` per camera), `skip_live` (E2
rules that cannot hold, with the reason next to it).

## What is compared

The expectation is always the live Python run. The two sanctioned exceptions are
hand-written files: `responsive_expect/<id>.json` (DV10) and, for the hang-class
scenarios, `fixtures/engine/<name>/rust_expect.json`. No Rust output is a golden.

| what | how |
|---|---|
| HTTP | status, header names and order, header values, body. `recording_timestamp` and `duration` (the recorder's wall clock) are type-checked and masked; such a body's `content-length` is dropped |
| `/ws` | non-progress frames in order, exactly. Progress is E1-R: equal for max-frame trials; for stop-raced trials within the scenario's `ws.status.progress` range, never going back within a segment |
| `/ws/diagnostics` | in order, `ts` shape-checked and normalised, tracebacks masked. Post-trial insights are functions of E1-R sidecar fields (`queue_depths`, `sync_wait_cycles`): shape-checked and listed as notes |
| `/video_ws` | frame geometry and a minimum count (how many frames reach a client is a race) |
| sidecars | E1-I: `tools/equiv/project.py` projections byte-equal. E2: `tools/equiv/live.py` on each side and the pair (three rules that cannot hold on a scripted rig are skipped, `compare.LIVE_SKIP`) |
| records, SQLite | row dumps of every snapshot, and `tools/equiv/sqldump.py` of the final databases (wall-clock columns masked) |
| file trees | same paths, `.mkv` <-> `.mp4` |
| video | plan 6.5 frame-count model per side (`tools/equiv/video_equiv.py`, pixel block codes), per-camera and per-file decoded counts Rust == Python, decoded frame-id sequences for max-frame trials |
| Rust end state | SIGTERM gives exit code 0 (every shutdown step completed), status `Idle`, no restart requested, no image or stream handle out |

### Hang-class scenarios

For zero-rows (K37/DV1), teardown-dead-camera (K32/DV14b),
continuous+disconnect+stop (DV2) and sidecar I/O failure (DV19) the two sides are
*meant* to differ. Up to the `hang_check` step they are compared as above. Then:

* **Python** must match the B3 hang golden (`python_oracle` of `rust_expect.json`,
  which `gen_engine.py verify` keeps equal to `outcome.json`): the status at the
  deadline, the thread standing in `hang_function` at `hang_site`, the blocked writer
  threads, the status sequence, and for a process-exit hang the `trial_failed`
  envelope of `before_hang`. The Python app is a fresh process per scenario, so it
  is "restarted after each".
* **Rust** must satisfy the machine-readable clauses of `rust_expect.json.rust`
  (final status, sidecars and rows, records, `trial_failed`, decoded frames per
  camera, finalized videos), as `harness/sim_diff.py::check_rust_expect` does for the
  engine alone, and must answer every later request (the steps after `hang_check`
  are driven on Rust only).

## Known gaps

`known_gaps.json` holds the differences this twin finds whose cause is outside
`parity/e2e`. A pin names the difference keys and text it explains; a difference no
pin explains fails the scenario, and so does a pin that no longer fires. Today:

* **G1** – with an engine attached the health checks see serials only (no
  `RecorderViewService`), so `link_speed_mbps` is null and the report is `ok` where
  Python's is `warn` (`camera_link_speed_low`).
* **G2** – after `/cameras/{serial}/exclude` the recorder's `camera_config` still
  lists the excluded serial, so `/new_trial` broadcasts `camera_missing` for it.

## Notes on particular scenarios

* `continuous_rollover`: the rollover file name adds `round(video_segment_len /
  frame_rate)` seconds, so segments shorter than about 0.5 s of nominal time share
  one name (K9). The rig uses 20-frame segments (1 s) to get three distinct files.
* `no_session` (K23): the recording directory must exist (the session route is what
  creates it); otherwise Python hangs as in `sidecar-io-failure-enoent`.
* `minus1002_mid_trial` uses the B3 rig `minus1002-max-frame` (handle readable, both
  sides return); the dead-handle form of K32 is `hang_teardown_dead_camera`.
* `dv10_configure_concurrent`: a camera-status read during the configure consumes a
  scripted PTP offset in Python (answered after the configure) and none in Rust
  (cached snapshot), so the scenario does not read `/camera_status` afterwards.
