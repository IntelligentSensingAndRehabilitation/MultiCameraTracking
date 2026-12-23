# Nodemap fixtures

| File | Provenance | Made by |
|---|---|---|
| `synthetic_bfs.json` | `synthetic` | hand-written (WP02); every golden so far is built on it |
| `hw_<model>_<serial-hash>.json` (not yet present) | `hw:<model>:<serial-hash>` | `harness/nodemap_dump.py` on a real camera (WP54) |

Both use `schema: mct-nodemap`, version 1. Loaders: `oracle/fake_pyspin.py` (`load_nodemap_fixture`),
`crates/acquisition-core/src/scripted.rs` (`NodemapFixture`), and the policy completeness tests in
`crates/spin-api/tests` and `crates/spinnaker/tests`.

## Taking the real dump (hardware window only)

The tool Inits **one** allowlisted camera through PySpin under `pyspin_guard`, reads its camera,
TL-device, TL-stream, interface-TL and system-TL node maps, calls `BeginAcquisition` /
`EndAcquisition` once to sample access modes while streaming, and DeInits. It writes no node,
executes no command, iterates no selector, reads no register and fetches no image. Discovery and
`Init` make the SDK itself write stream-channel registers (decision D32).

Before the window, `/data/rust_acq_tests/ALLOCATION.yaml` must parse and be open. As of 2026-12-09 it
does not: `harness/alloc.py` rejects the key `default_config`, requires `expires` and a `window`
(`start`/`end`), and wants `allow_packet_size_change` as a list of serials rather than `all`. The
allocated serials are also listed in `/configs/cotton_lab_config_12_cam.yaml`, so the exclusivity
check needs `production_endpoints` plus a `rigs_offline_ack` that covers the window (plan §9.2).

Step 1, dry run (no PySpin import, no lock, no file; prints the plan or the refusal):

```bash
cd /workspaces/MultiCameraTracking
export PYTHONPATH=/workspaces/MultiCameraTracking MCT_DATAJOINT=off
export MCT_HW_ALLOWLIST=21182016,22343864,22343863,21132272,22047081,21219799,20150966,20150962,22421977,21074920,22343857,23280538
SERIAL=21182016   # any ONE serial of the allocation

python3 -m rust_acquisition.harness.nodemap_dump \
    --serial "$SERIAL" \
    --allocation /data/rust_acq_tests/ALLOCATION.yaml \
    --out /data/rust_acq_tests/nodemap/bfs_pge_31s4c.json \
    --dry-run
```

Step 2, the dump (same command, `MCT_NO_HW=0`, without `--dry-run`):

```bash
MCT_NO_HW=0 python3 -m rust_acquisition.harness.nodemap_dump \
    --serial "$SERIAL" \
    --allocation /data/rust_acq_tests/ALLOCATION.yaml \
    --out /data/rust_acq_tests/nodemap/bfs_pge_31s4c.json
```

`MCT_HW_ALLOWLIST` must equal the serials of the allocation file exactly. Exit status: 0 done,
2 refused before any camera was touched, 3 aborted (see `ABORTED.json` next to the output), 1 internal
error. Expect the pre-Init gate to take a little over 5 s (NIC idle measurement).

Options: `--no-streaming` (no `BeginAcquisition`; idle access modes only), `--keep-identity` (do not
redact the serial and MAC address), `--overwrite`, `--root`, `--iface` (default `enp6s0`).

Outputs, all under `/data/rust_acq_tests/nodemap/`:

- `bfs_pge_31s4c.json`: the dump;
- `bfs_pge_31s4c.report.json`: gate results, found state, the SDK calls made, `node_writes` (must be
  `[]`), denied operations, node counts per map;
- `bfs_pge_31s4c.guard.jsonl`: the guard's full audit log;
- `ABORTED.json`: only if the run was stopped.

Step 3, after reviewing the report, copy the dump here under its provenance name (the tool prints the
provenance; blanks become `-`, the serial is hashed):

```bash
cp /data/rust_acq_tests/nodemap/bfs_pge_31s4c.json \
   rust_acquisition/fixtures/nodemap/hw_Blackfly-S-BFS-PGE-31S4C_<serial-hash>.json
```

## What a dump contains, and what it does not

Per map: `nodes` (the seven node types the fixture format knows, in `GetNodes()` order) and
`other_nodes` (register, enum-entry, port and other nodes: name, type and access only). Per node, the
synthetic fixture's keys `name`, `type`, `access` (a mode, or `{"idle", "streaming"}` when they
differ), `value`, `min`, `max`, `entries`, plus `inc`, `unit`, `entries_not_implemented`,
`selecting_features` / `selected_by`, `redacted` and `read_errors` where they apply. The file's own
`format` section describes each key.

A dump is a faithful record, not yet a scripted fixture:

- `value` is the **current** value in the state the camera was found in, not a power-on default.
- A node that was not readable has no `value`. `scripted.rs` requires a default for every
  value-bearing node, so a raw dump with unreadable (NA) nodes does not load as a rig model.
- The tables `behaviours`, `errors`, `image_status`, `pixel_formats` and the keys `dynamic`, `effect`,
  `persistent`, `max_node` are modelling annotations of the synthetic fixture. The tool does not
  produce them; the conversion (WP02/WP05, plan §11 rework protocol) carries them over.
- Nodes behind a selector were read once, for the selector value found. Per-selector values (for
  example `ChunkEnable` per `ChunkSelector` entry) are not in the dump.
- Error texts are not sampled; they are confirmed at hardware milestone H2.

What can be used directly: node names, types, access modes per state and enumeration entries, which is
what the policy completeness tests read (`maps.<kind>.nodes[].{name,type,access}`).

## Tests

```bash
PYTHONPATH=/workspaces/MultiCameraTracking python3 -m pytest -p rust_acquisition.oracle.guards \
    rust_acquisition/harness/tests/test_nodemap_dump.py
```

They run the tool on `oracle/fake_pyspin` (where the dump must reproduce `synthetic_bfs.json`) and the
node reader on stubs shaped like the vendor binding. No test touches a camera.
