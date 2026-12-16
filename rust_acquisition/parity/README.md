# API parity harness (WP47)

Plan: section 8 "L-API" (L2, L3), Appendix F, section 14.3 (first pass: L2/L3 with
`responsive_expect`; L5 Playwright is deferred, X15).

| Path | Content |
|---|---|
| `export_golden.py` | WP06 (not part of this package) |
| `twin/runner.py` | L2 twin runner: both servers live, comparison, DV10 expectations, CLI |
| `twin/rust_side.py` | drives `mct-acq` (`test-control` build) with the oracle's client |
| `test_l2_twin.py` | L2: one test per stub scenario |
| `test_compare_selftest.py` | the comparator reports what it must (no servers) |
| `l3/` | L3: the ported endpoint tests on `backend in {python, rust}` |
| `L3_MAP.json`, `test_l3_map.py` | Appendix F mapping of every Python test function, and its check |
| `known_gaps.json` | the differences found today, pinned, by cause and owner |
| `e2e/` | WP48 (L2.5), not part of this package |

```
cd rust_acquisition
cargo build -p api-server --features test-control --bin mct-acq
mkdir -p /data/rust-acq-test/wp47/bin           # stable: target/debug/mct-acq is overwritten by other
cp target/debug/mct-acq /data/rust-acq-test/wp47/bin/mct-acq-tc   # builds, and session scratch dirs get wiped
cd parity
export MCT_ACQ_BIN=/data/rust-acq-test/wp47/bin/mct-acq-tc
python3 -m pytest test_compare_selftest.py test_l3_map.py test_l2_twin.py l3 -p no:cacheprovider
python3 -m twin.runner --binary $MCT_ACQ_BIN --only new_trial_happy   # one scenario, every difference
```

Without `MCT_ACQ_BIN` the tests that need the Rust server are skipped; the Python half
of L3 (`pytest l3 -k python`), the self-test and the map check still run.

## L2 twin runner

For each `fixtures/stub_scenarios/<id>.yaml`:

1. **Python, live.** `oracle/gen_api_transcripts.py --child` starts the unmodified
   `multi_camera.backend.fastapi` app under uvicorn on an ephemeral loopback port with
   `StubRecorder` and the no-hardware / no-DataJoint guards (`MCT_NO_HW=1`,
   `MCT_DATAJOINT=off`). The live transcript must equal the committed golden in
   `fixtures/api/transcripts/`.
2. **Rust, live.** `twin/rust_side.py` starts `mct-acq` (built with
   `--features test-control`) in a scratch working directory, with the environment the
   oracle harness gives Python (`DEPLOYMENT_MODE=laptop`, `NETWORK_INTERFACE=enp5s0`,
   `DHCP_LEASE_FILE`, the scenario's lease file), and drives it with the same client
   class (`gen_api_transcripts.Driver`), so request bytes and recording are identical.
   What the oracle does in-process goes through the Appendix F hooks
   (`/__test/recorder`, `state`, `clock`, `health`, `bridge`, `sync_dj`, `db`, `calls`).
3. **Comparison** (`runner.compare_detailed`): per event, status, each header (names
   and order, then values) and body for HTTP; WebSocket sequences frame by frame;
   recorder call log, SQLite dump and `data/` tree for snapshots and the final state;
   events that only one side produced. Normalisers are those of
   `fixtures/api/MANIFEST.json`. Nothing is dropped between the two live sides
   (`content-length` included: both working directories have names of equal length).
   Against the committed golden, `content-length` is ignored only for bodies holding
   `<workdir>` / `<repo>`.

The expectation is always Python (or the hand-written DV10 file). No Rust output is
ever used as a golden.

### DV10 (`responsive_expect`)

For `dv10` scenarios the expectation of an event is what
`fixtures/api/responsive_expect/<id>.json` states; everything it does not list must
equal Python. A stated body carries its own `content-length` (for a merge patch on a
body recorded with `<workdir>` / `<repo>`: Python's wire length plus what the patch
changed, since the recorded text is not what was sent); a socket with a stated
message list is compared as a whole; the stated final `differs` also apply to a
snapshot taken as the last step; a request marked `timing: immediate` must already be
answered where Python still had it pending. On the Rust side a `ws_collect` on a socket
with a stated message list waits for at most the messages still expected (Python's
`count` would wait for messages a responsive server never sends), so every DV10
scenario runs to its end.

### DataJoint bridge

`mct-acq` gets `MCT_DJ_BRIDGE_URL` on a reserved ephemeral loopback port. A step that
the scenario declares in `bridge.proxied` is answered by the `/__test/bridge` stub. Any
other step on a bridge-served route (for example the 422 cases of `dj_stubbed`) reaches
the real `multi_camera/backend/dj_bridge.py`, started under the guards when first
needed. The bridge refuses to start without `data/recordings.db`; `mct-acq` creates it at
start-up, as Python does, so the bridge runs in the server's working directory.

### Ports and safety

* `mct-acq` binds `0.0.0.0:8001` outside production (there is no other port it can be
  given), so Rust runs are serialized by `flock` on `/tmp/mct-acq-8001.lock` (machine
  wide, because the port is) and refuse to start while something else listens on 8001.
  Do not run with `pytest -n`.
* Port 8000 is never bound; `MCT_PRODUCTION` is removed from the child environment.
* No camera, PySpin or DataJoint access: every Python process runs under the WP09
  guards and the Rust side has only the scripted `MockEngine`.
* Health reports come from the scenario: `POST /__test/health` replaces the health
  sources, so the Rust side reads nothing from the host it runs on.
* Everything is written under pytest's `tmp_path` (or a `TemporaryDirectory`).

### What is not compared

* **Server state in snapshots** (`state`, `recorder`): status, session, selected
  camera, insights, config file, serials, exclusions, salt and stop latch are not
  readable through the test-control surface (it has no `GET /__test/state`). They are
  compared by the in-process replay (`routes::trial::replay`) of the api-server crate.
* **Preview JPEG pixels**: frames are compared by count and dimensions (pixels are
  the preview crate's goldens).

### Known gaps

`known_gaps.json` pins every difference found today as `<step>:<field>` (optionally
with text the difference must contain), grouped by cause with the owning file.
`test_l2_twin.py` fails on any difference that no pin names and on any pin that no
longer matches, so a pin cannot hide a difference at another step or field and cannot
go stale.

State on the current tree: 38 of 38 scenarios are equal with no pin, and
`known_gaps.json` is empty.

## L3

`l3/` holds the HTTP-level ports of the four portable files of Appendix F.2, function
for function and with the original assertions:

| Python file | L3 file | functions |
|---|---|---|
| `tests/acquisition/test_recording_api.py` | `l3/test_l3_recording_api.py` | 7 |
| `tests/acquisition/test_session_summary.py` | `l3/test_l3_session_summary.py` | 4 |
| `tests/acquisition/test_health_integration.py` | `l3/test_l3_health_integration.py` | 6 |
| `tests/acquisition/test_restart_acquisition.py` | `l3/test_l3_restart_acquisition.py` | 9 |

The `twin` fixture (`l3/conftest.py`, `l3/harness.py`) runs each on `python` (the
unmodified app, live, under the guards) and on `rust` (`mct-acq`). A test states the
original fixture's setup as a stub scenario, the one description both backends
understand; the table in `l3/harness.py` maps each monkeypatch to its hook. No golden
is involved. `test_session_summary` runs the real bridge (its `json_parser`) on the
Rust side.

`L3_MAP.json` maps all 86 functions of the eleven files to an L3 port, a named Rust
test and/or L2 transcript steps; `test_l3_map.py` fails on a function without an entry,
on an entry whose target does not exist, and reports the functions with no Rust
counterpart yet as strict xfails. Functions that fail on one backend for a cause listed
in `known_gaps.json` (`l3`) are strict xfails too.

## L5

Deferred (plan 14.3, X15). Playwright is not installed and must not be.
