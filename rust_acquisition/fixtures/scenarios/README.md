# Engine scenarios (plan §8 B3 / L-C matrix)

One YAML file per scenario. Each file drives both the Python oracle (`fake_pyspin`) and the Rust
`ScriptedSpin`; the schema is WP02's (`python3 rust_acquisition/oracle/scenario_schema.py --doc`).

The files are **generated**: the authoring source is `define()` in
`rust_acquisition/oracle/gen_engine.py`. Edit a scenario there, then run

```bash
python3 rust_acquisition/oracle/gen_engine.py scenarios --write   # rewrite the files
python3 rust_acquisition/oracle/gen_engine.py scenarios --check   # files == definitions
```

A changed scenario file makes its fixture stale (`gen_engine.py verify` says so); re-record it with
`gen_engine.py --rerecord <scenario>`.

## `INDEX.yaml`

What is expected of each scenario, kept apart from the scenario files so those stay pure
WP02-schema documents.

| Key | Meaning |
|---|---|
| `quirk_cases` | For every engine-scope K-quirk, the scenarios that are its named case |
| `quirks_without_engine_case` | Quirks proven elsewhere (API transcripts, hardware), with the reason |
| `matrix_entries_without_oracle_scenario` | §8 entries with no Python engine half, with the reason |
| `cross_checks` | Equalities between two fixtures' facts, checked by `verify` |
| `scenarios.<name>.expect` | The oracle's outcome class: `return`, `raise` or `hang` |
| `scenarios.<name>.quirks` | The K-quirks this scenario is a named case of |
| `scenarios.<name>.checks` | Expressions over the fixture's `summary.json` that must hold on the recording **and on every rerun** (interleaving-independent facts) |
| `scenarios.<name>.recorded_checks` | The same for E1-R properties: checked on the committed recording only |
| `scenarios.<name>.rows` | Per trial, the rows guaranteed before a stop: the `--rows N` of `tools/equiv/project.py` for stop-raced trials |
| `scenarios.<name>.harness` | Harness extensions the scenario needs (below) |
| `scenarios.<name>.attempts` | For race-dependent recordings: how often to record until `recorded_checks` hold |
| `scenarios.<name>.frame_count_model.skip` | Why the §6.5 model does not apply to some cameras (DV19 video failures) |
| `scenarios.<name>.rust_expect` | What the Rust engine must do where it deviates, citing the DV ledger id; written to `fixtures/engine/<name>/rust_expect.json` |

In check expressions `T0`, `T1`, … are the trials' facts, `outcome`, `statuses`, `diag` (diagnostic
codes in order), `steps`, `ops` (node-op counts), `thread_names`, `thread_functions` and
`thread_sites` (hang outcomes) are run-level facts.

## Harness extensions

The scenario schema cannot express a few §8 events. They are applied by `gen_engine.py`'s child
process and never change the recorder; the Rust half injects the same event with its own test hook
(`IoFaults`, a stalled `MockEncoder`, a panicking grab thread).

| Key | Effect on the oracle | Rust counterpart |
|---|---|---|
| `sink_stall: [{queue: image\|json\|acq, serial?, after_items, seconds}]` | That queue's consumer sleeps after its N-th item | Encoder-sink / JSON-sink stall |
| `acq_put_raise: [{serial, at_put}]` | The N-th acquisition-queue put of a real frame raises, after the image put | An error after the lane push (§6.5 model exception) |
| `release_raise: [{serial, at_release}]` | The N-th `Release()` releases, then raises: the grab thread dies | Grab-thread panic (T4) |
| `during: {<step index>: [...]}` | `during` actions for steps whose schema has none (`validate_sync`) | The driver's stop |
| `precreate: [{path}]` | A directory created before the run (an unopenable video path) | `IoFaults` at open |
| `env: {NAME: value}` | Environment of the scenario subprocess (`""` unsets) | The same variable |

## Not in this directory

`configs/` holds camera YAMLs for scenarios that need a file rather than an inline config (string
keys cannot survive the inline form). `selected_camera` out of range, `sigterm-mid-trial`,
`isolation` and `abort-epoch` have no oracle engine half; `INDEX.yaml` says why.
