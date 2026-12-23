# Stub scenarios (WP06)

One YAML file per scenario. A scenario is the **only** behaviour source for

* `oracle/stub_recorder.py`: the Python `StubRecorder` (a `FlirRecorder` subclass whose
  PySpin-touching methods run the scripts below) inside the unmodified
  `multi_camera.backend.fastapi` app, and
* the Rust `MockEngine` (WP43), which must interpret the same file.

`oracle/gen_api_transcripts.py` runs every scenario against the Python app and writes
`fixtures/api/transcripts/<id>.json`. The L2 twin runner (WP47) replays the same
`steps` against the Rust server and compares with that transcript, or, for scenarios
tagged `dv10: true`, with `fixtures/api/responsive_expect/<id>.json`.

`_lib.yaml` holds shared values. `"@section.name"` anywhere in a scenario is replaced
by `_lib.yaml`'s `section.name` (sections: `cams`, `camera_configs`, `ops`, `health`,
`values`, `recorders`); `{use: name}` inside an op list splices the macro `ops.name`.

## Top-level keys

| key | default | meaning |
|---|---|---|
| `schema` | – | must be `1` |
| `id` | – | must equal the file stem |
| `title`, `refs` | | description; plan sections / Appendix B rows / source lines covered |
| `clock` | `2026-03-07T14:05:09.123456` | frozen UTC instant. `datetime.now()` returns it (plus `utc_offset_minutes` for naive local time); it moves only on a `control` step. `time.monotonic()` follows it |
| `utc_offset_minutes` | `0` | local-time offset |
| `disk` | `{total: 1e12, free: 4e11}` | what `shutil.disk_usage` reports (bytes) |
| `configs_dir` | `[]` | `os.listdir("/configs/")`, in this order |
| `env` | `{}` | environment variables set before the app starts (e.g. `HEALTH_IDLE_POLL_S`) |
| `sync_dj` | `noop` | startup `synchronize_to_datajoint`: `noop`, `real` (the real function, which fails on the no-DataJoint guard) or `{raise: {class, text}}` |
| `health` | `_lib.yaml` `health.default` | health data sources, see below |
| `recorder` | | `initial`, `methods`, `bump_salts`, see below |
| `dj` | `{mode: stubbed}` | the five DataJoint routes, see below |
| `bridge` | `{}` | what the Rust bridge stub must answer, see below |
| `files` | `[]` | files created under the working directory before the app starts (`{path, text \| bytes_b64 \| sidecar \| mkdir: true}`) |
| `dv10` | `false` | the scenario issues concurrent requests; a hand-written `responsive_expect/<id>.json` is required |
| `steps` | | the driver script |

The server's working directory is a scratch directory with an empty `data/`; the
SQLite file is `data/recordings.db`; the DHCP lease file is `<workdir>/dhcpd.leases`.

## `recorder`

`initial`: state of the recorder when the app starts: `cams` (list of camera specs),
`config_file`, `camera_config`, `excluded_serials`, `salt`, `status` (default
`Uninitialized`, which the constructor publishes).

Camera spec keys: `serial`, `pixel_format`, `binning_horizontal`, `binning_vertical`,
`width`, `height`, `sync_offset` (latched PTP offset, int or float), `ip`, `link_speed`
(bit/s), `throughput` (bytes/s), `read_error: {class, text, attrs?}` (reads of the
listed attributes raise; all attributes when `attrs` is absent), `latch_error:
{class, text}`. An absent key makes that attribute unreadable.

`bump_salts`: the salts successive `bump_config_hash` calls draw (instead of
`secrets.token_hex`).

`methods`: a script per method: a list of ops, or `{calls: [ops, ops, ...]}` to give
each successive call its own list (the last one repeats). Scriptable methods:
`configure_cameras`, `reset_cameras`, `start_acquisition`, `validate_sync`,
`restore_camera_defaults`, `force_camera_ip`, `reset`, `close`. Calling a method that
has no script is an error (except `reset`/`close`, whose script is optional).

Fixed behaviour, not scriptable: `close()` and `reset()` empty `cams` and clear
`config_file` (after their script, if any) and leave `camera_config`;
`start_acquisition` clears the stop latch first (K31 fix in oracle O) and clears the
diagnostic dedupe set after its first `status` op; `restore_camera_defaults` raises
the real "not found" `ValueError` for an unknown serial before its script runs.

### Ops

Each op is a single-key mapping.

| op | effect |
|---|---|
| `status: S` | `set_status(S)`: global status and a `/ws` message |
| `progress: x` | `set_progress(x)`: `/ws` `{"status":…, "progress": x}` |
| `block: s` | spend `s` seconds **holding** whatever runs the method (in Python's async methods this freezes the event loop, K35) |
| `yield: s` | spend `s` seconds without holding the loop (`await asyncio.sleep`) |
| `set: {cams \| camera_config \| config_file: …}` | replace recorder attributes |
| `clear_cams` | `cams = []` |
| `close` | call `close()` |
| `configure: path` | `await configure_cameras(path)` (async methods only; skipped when empty) |
| `raise: {class, text}` | raise; `class` is a Python builtin exception, `CameraError` or `SpinnakerException` |
| `diagnostic: {serial, code, level, message, details?, remediation?}` | `_fire_diagnostic_once` (deduplicated per `(serial, code)` until the next trial) |
| `wait_stop: s` | wait up to `s` seconds for the stop latch |
| `preview: {serials, width, height, pixel_format?, value?} \| null` | hand one synthetic frame set (or the end marker `null`) to the preview callback; pixel `(y, x)` of camera `c` is `(3x + 5y + 40c + value) % 256` |
| `write_sidecar: {path, serials, n_frames?, timestamp_offsets?, frame_id_offsets?, extra?, …}` | write the synthetic JSON sidecar defined by `synth_sidecar` in `stub_recorder.py` (the formula is normative: the bridge's `json_parser` reads these files) |
| `return: value` | return value of the method (records list, validate_sync dict, force_ip dict) |

Inside op values, `"$name"` is the typed call argument `name`, `"${name}"` is string
interpolation, `{$datetime: iso}` is a `datetime`, `{$bytes_b64: s}` is `bytes`.
Arguments: `configure_cameras`: `config_file`, `config_name`; `reset_cameras`:
`saved_config`; `start_acquisition`: `recording_path`, `max_frames`,
`diagnostics_level`, `frame_skip_recovery`; `validate_sync`: `n_frames`;
`restore_camera_defaults`: `serial`; `force_camera_ip`: `mac`, `ip`, `mask`, `gateway`.

## `health`

The injectable roots of plan 7.11. `ip_addr` (text of `ip -4 addr show`, or `{raise}`),
`host_subnet` (CIDR or null), `lease_file` (`{text, age_s}` relative to the frozen
clock, or null for "missing"), `link_state` (`{present, carrier, mtu}`), `rmem_max`,
`power` (`{ac_online, battery_percent, power_profile}`), `enumerated` (list of
`{serial, ip?, link_speed_mbps?}` or `{raise}`: what a fresh transport-layer
enumeration finds), `wrong_subnet` (list of `{mac, current_ip?, model?}`).

## `dj`

`mode: stubbed` replaces the DataJoint-backed callables: per key `calibrate`
(`import_delay`: seconds the `run_calibration` import blocks; `delay`; `raise`),
`process_session`, `mesh`, `smpl_trials`, `smpl` (`delay`, `raise`, `result`).
`mode: unreachable` leaves the real code in place; under the no-DataJoint guard it
fails at the first connection attempt, which on the wire is the same text 500.

## `bridge`

In the Rust system these bodies come from the Python bridge (plan 5). The scenario
*declares* them and the generator *verifies* the declaration against what the Python
oracle produced, so the Rust-side bridge stub can serve them verbatim:

* `session_insights`: one entry per post-trial insight pass, in order:
  `{found: false}` (no sidecars) or `{found: true, n_trials, session: [...], per_trial: [...]}`;
* `session_insights_delay`: seconds the insight pass takes;
* `proxied.<step id>`: `{status, content_type, body}` the bridge returns for the
  proxied request of that step (`/calibrate`, `/process_session`, `/mesh`,
  `/smpl_trials`, `/smpl`, `/health/session_summary`).

## `steps`

| step | meaning |
|---|---|
| `http: "METHOD target"` | one request. Options: `json` (compact body), `body` + `content_type`, `multipart: [{name, filename?, content_type?, bytes_b64 \| zeros: n \| value}]`, `headers`, `origin` (default `http://localhost:3000`; `null` for none), `body_as: sha256` (record only the digest), `background: true` + `id` (do not wait; see `join`), `id`, `covers`, `note` |
| `ws_open: name`, `path` | open a WebSocket (optionally `origin`) |
| `ws_reject: path` | a handshake that must be refused; records status and headers |
| `ws_collect: name` | collect text frames until `until: {key: value}` matches a message, or `count` messages arrived; then `settle` seconds for stragglers |
| `ws_send: name`, `text` | client → server frame |
| `ws_close: name` | close |
| `wait_status: S` | wait until the global status is `S` (`quiesce: false` skips waiting for the server to go idle) |
| `sleep: s` | wait |
| `join: [ids]` | wait for background requests; their responses are recorded at the step that issued them |
| `expect_pending: [ids]`, `pending: bool` | assert (at generation time) that the background requests are still unanswered (or already answered) in Python |
| `control: {...}` | test hooks: `state` (`recording_status`, `current_session`, `selected_camera`, `last_session_insights`, `health_cache_clear`, `deployment_mode`), `clock`, `clock_advance_s`, `health` (partial update), `disk`, `configs_dir`, `recorder` (`cams`, `camera_config`, `config_file`, `excluded_serials`), `db_exec` (SQL script), `files` |
| `snapshot: id` | record state, recorder, calls, database and file tree at this point |

Timing: scenarios only use delays of 0.3 s or more between events whose order
matters, and concurrent scenarios assert Python's deferral with `expect_pending`.
