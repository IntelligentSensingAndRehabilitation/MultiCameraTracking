# The interleaving trace and the `Sched` contract

**Version: 1**

This document, `rust_acquisition/fixtures/trace_schema.json` and the `Sched` trait in
`rust_acquisition/crates/acquisition-core/src/sched.rs` are one frozen unit (work package WP01b).
They carry the same version number: `TRACE_SCHEMA_VERSION` in the Rust source, `x-sched-version` and
`properties.version.const` in the schema, and the line above. A unit test in `sched.rs` fails if the
three disagree, if the trait's methods and the schema's observation kinds are not the same set, or if
this document lacks a row for a kind or a citation for one of its source lines.

## 1. What the trace is for

The Python recorder runs one grab thread per camera, one aligner thread, one JSON-writer thread and
one video-writer thread per camera. Several output fields depend on how the OS interleaved them
(plan Appendix A.4, the "E1-R" fields): `queue_depths`, `sync_wait_cycles`,
`sync_bottleneck_cameras`, the row a stop lands on, how many extra frames each camera grabbed after
it (K5), what a rollover file contains of the live diagnostics (K8), `sync_timeout_events`,
`real_times`, the records' `duration` and `frame_skip_count`.

Two runs of the same scenario do not agree on these fields, so they cannot be compared directly.
Instead:

1. A run of the oracle records **every observation whose value depends on interleaving**. That
   recording is the trace.
2. The Rust aligner, JSON writer and grab stop logic make those observations only through the
   `Sched` trait. Under replay, `Sched` answers from the trace, and the Rust code must then produce
   byte-identical sidecars and records.
3. A live Rust run can record its own trace through the same trait and replay it (self-replay),
   which proves that `Sched` really is the only place where interleaving enters.

A value that every interleaving produces identically is **not** in the trace. Section 4 walks the
Python source and says, for every statement, which of the two it is.

## 2. The oracle and its line numbers

The oracle is the tree O of plan §2.1: commit `4e91529` plus the two fixes
`fix/first-segment-dropped-frame` and `fix/stale-stop-latch`. Line numbers written `O:n` are lines of
`multi_camera/acquisition/flir_recording_api.py` **in O**; `fra:n` is the same line at `4e91529`,
which is how the plan cites it. `sm:n` is a line of
`multi_camera/acquisition/diagnostics/system_monitor.py` (identical in both trees).

| Region of the file | Relation |
|---|---|
| `write_metadata_queue` up to the signature of `start_acquisition` (O lines 570–1489) | `fra = O + 31` |
| O lines 1490–1495 | new in O (the stale-stop fix); no `4e91529` line |
| From O line 1496 to the end of the file | `fra = O + 25` |

So the plan's ranges are `fra:1755-2150` = `O:1730-2125` (grab loop and aligner) and `fra:662-893` =
`O:631-862` (`write_metadata_queue`).

The line numbers in this document and in the schema's `x-observation-kinds[*].sites` were checked
against a copy of O whose `flir_recording_api.py` has SHA-256
`ca25d4e36b4fc2aff3c063f011dd9409f684837430c27c5afe57de4a2293e96b`. The two patches, as
`git diff 4e91529 <fix commit> -- multi_camera/acquisition/flir_recording_api.py`, have SHA-256
`8f781a9be530d290fc7b3e666707dee3c5a767a45fbf40c580fd0aac8a4377a5` (first-segment fix, commit
`5fa6e72`) and `066669830c3669c6f995bad565921ee92fa2b42fc9fe1392ac8af0241cbb82ca` (stale-stop fix,
commit `5229b93`). If O is rebuilt on a different base (plan §2.1 "Upstream merge"), the `sites` must
be re-checked and this section updated; the observation kinds themselves do not change.

## 3. The observation kinds

Each kind is one `Sched` method of the same name, one entry in the schema's `x-observation-kinds`
and one event schema (`$defs/ev_<kind>`).

- **Class** says what replay does with it. `input`: the engine reads a value, and replay returns the
  recorded one. `check`: the engine reports an action, and replay verifies that it equals the
  recorded one. `marker`: context for a human reader; replay ignores it.
- **Sparse** kinds are recorded only when the value is not the default; on replay their absence
  means the default (`grab_cam_abort`: not active; `grab_timeout`: the wait completed; `admission`:
  admitted). This is what lets the Rust engine replay a Python trace, which has no such events.
- **Role** is the state machine that makes the observation. Replay keeps one event stream per role
  (one per camera for `grab`) and consumes each strictly in order.
- **Producers**: "both" kinds exist in Python and Rust traces. "Rust" kinds exist only in traces
  recorded by the Rust engine (liveness fixes and production buffer mode, which Python lacks); the
  loader rejects them in a `python-oracle` trace.
- A `?` after a payload field means it is optional.

| Kind = `Sched` method | Class | Role | Producers | Python source | Payload | Output it determines |
|---|---|---|---|---|---|---|
| `stop_clear` | marker | control | both | `O:1493` (new in O)<br>`O:1494` (new in O)<br>`O:2145` (`fra:2170`)<br>`O:2146` (`fra:2171`) | `site` | Context only: which trial a stop belongs to (K31). |
| `stop_request` | marker | control | both | `O:2252` (`fra:2277`) | – | Context only: the aligner's stop_recording observations carry the timing. |
| `aligner_stop_recording` | input | aligner | both | `O:1974` (`fra:1999`) | `value` | Stop row; row count under a stop. |
| `aligner_stop_frame_set` | input | aligner | both | `O:1975` (`fra:2000`) | `value` | Stop row. |
| `set_stop_frame` | check | aligner | both | `O:1977` (`fra:2002`)<br>`O:1474` (`fra:1505`)<br>`O:1475` (`fra:1506`) | `frame_counter`, `stop_frame` | stop_frame; the frame_counter read at set_stop_frame. |
| `aligner_stop_frame` | input | aligner | both | `O:1979` (`fra:2004`)<br>`O:1981` (`fra:2006`) | `value` | Stop row (K6). |
| `empty_scan_first` | input | aligner | both | `O:1986` (`fra:2011`) | `empty` | Whether the iteration waits: sync_wait_cycles. |
| `empty_scan_second` | input | aligner | both | `O:1990` (`fra:2015`) | `empty` | sync_bottleneck_cameras; sync_timeout_events[].empty_cameras. |
| `aligner_monotonic` | input | aligner | both | `O:1995` (`fra:2020`)<br>`O:1997` (`fra:2022`)<br>`O:2013` (`fra:2038`) | `site`, `t_ns` | sync_timeout_events: whether one fires, and elapsed_s. |
| `timeout_queue_depths` | input | aligner | both | `O:2004` (`fra:2029`) | `depths` | sync_timeout_events[].queue_depths. |
| `latest_snapshot` | input | aligner | both | `O:2009` (`fra:2034`)<br>`sm:236` | `snapshot` | sync_timeout_events[].system_snapshot. |
| `row_queue_depths` | input | aligner | both | `O:2021` (`fra:2046`) | `depths` | queue_depths. |
| `aligner_get` | input | aligner | both | `O:2026` (`fra:2051`) | `serial`, `item` | Every row: timestamps, frame_id, frame_id_abs, serial data, frame_id_cross_delta, K6. |
| `row_times` | input | aligner | both | `O:2040` (`fra:2065`)<br>`O:1380` (`fra:1411`)<br>`O:1381` (`fra:1412`) | `utc`, `local` | real_times; records' recording_timestamp and duration. |
| `json_put` | check | aligner | both | `O:2120` (`fra:2145`)<br>`O:2204` (`fra:2229`) | `item` | The JSON writer's item sequence (producer side). |
| `stop_liveness` | input | aligner | Rust | – (no Python line) | `now_ns`, `last_grab_ns` | DV25: which silent cameras are aborted, and when the aligner gives up. |
| `aligner_exit` | check | aligner | Rust | – (no Python line) | `reason`, `aborted` | K6/K46/DV25: when the metadata receivers are dropped. |
| `thread_map` | marker | grab | both | `O:1750` (`fra:1775`) | `serial` | Attribution of grab-thread events to a camera. |
| `grab_stop_frame_set` | input | grab | both | `O:1731` (`fra:1756`) | `serial`, `value`, `frame_idx`? | K5 per-camera extra frames; grab-loop node-op counts. |
| `grab_stop_frame` | input | grab | both | `O:1732` (`fra:1757`)<br>`O:1734` (`fra:1759`) | `serial`, `value` | K5 per-camera extra frames. |
| `grab_cam_abort` | input (sparse) | grab | Rust | – (no Python line) | `serial` | DV25: a silent camera's grab thread exits without an end marker. |
| `grab_timeout` | input (sparse) | grab | Rust | – (no Python line) | `serial` | DV3: extra stop checks between timed image waits. |
| `admission` | input (sparse) | grab | Rust | – (no Python line) | `serial`, `outcome` | DV22 (production): which frames become gaps. |
| `throttle_monotonic` | input | grab | both | `O:1721` (`fra:1746`) | `serial`, `t_ns` | Console lines only (throttled prints). |
| `skip_event` | input | grab | both | `O:1774` (`fra:1799`) | `serial`, `slot` | Cross-camera order of frame_skip_events. |
| `lane_put` | check | grab | both | `O:1806` (`fra:1831`)<br>`O:1923` (`fra:1948`) | `serial`, `placeholder`, `seg` | Trace item 6: image-queue put before acquisition-queue put. |
| `meta_put` | check | grab | both | `O:1736` (`fra:1761`)<br>`O:1830` (`fra:1855`)<br>`O:1871` (`fra:1896`)<br>`O:1884` (`fra:1909`)<br>`O:1947` (`fra:1972`) | `serial`, `item`, `closed`? | Trace item 6; the item sequence the aligner pops. |
| `diagnostic_fired` | input | control | both | `O:1027` (`fra:1058`) | `serial`, `code`, `slot` | Order of diagnostic envelopes. |
| `json_get` | input | writer | both | `O:740` (`fra:771`) | `item` | The JSON writer's item sequence (consumer side). |
| `live_config` | input | writer | both | `O:762` (`fra:793`)<br>`O:766` (`fra:797`)<br>`O:837` (`fra:868`)<br>`O:841` (`fra:872`) | `file_index`, `present`, `frame_skip_events`, `ptp_jump_events`, `camera_error_counters` | K8: live keys of rollover files (camera_error_summary, frame_skip_events, ptp_jump_events, late teardown keys). |
| `record_counts` | input | writer | both | `O:772` (`fra:803`)<br>`O:773` (`fra:804`)<br>`O:848` (`fra:879`)<br>`O:849` (`fra:880`) | `file_index`, `frame_skip_events`, `ptp_jump_events` | Records' frame_skip_count; console summaries. |
| `monitor_snapshots` | input | control | both | `O:2167` (`fra:2192`)<br>`sm:186` | `snapshots` | system_snapshots: contents and times. |

## 4. The Python source, line by line

Each row is a statement or block of O. "Observation" names the kind it produces; "none" means the
statement's effect is the same under every interleaving, with the reason.

### 4.1 Grab loop: `get_camera_image`, `O:1730-1963` (`fra:1755-1988`)

One instance per camera, on an unnamed `ThreadPoolExecutor` worker.

| O lines (`fra`) | Statement | Observation |
|---|---|---|
| 1710–1728 (1735–1753) | Locals; `throttled_print`; `current_filename = self.video_base_file` | none: per-thread state and trial constants. `time.monotonic()` at `O:1721` is read when `throttled_print` is called, see below |
| 1730 (1755) | `while self.acquisition_type == "continuous" or frame_idx < max_frames` | none: constants and the thread's own counter |
| 1731 (1756) | `if self.stop_frame_set.is_set():` | **`grab_stop_frame_set`**, every iteration. The latch is set by the aligner thread |
| 1732 (1757) | `if frame_idx >= self.stop_frame:` | **`grab_stop_frame`**, only when the latch was set |
| 1733–1735 (1758–1760) | `print(f"Stopping ... {self.stop_frame}")` | none: console; re-reads the value just read (nothing writes `stop_frame` once the latch is set) |
| 1736–1737 (1761–1762) | `self.acquisition_queue[camera_serial].put(None)`; `break` | **`meta_put`** with `item: null`. Blocks while the queue is full |
| 1739–1747 (1764–1772) | Rollover: `update_filename` when `frame_idx % video_segment_len == 0` | none: a pure function of the thread's own `frame_idx`. Its result is the item's `seg` |
| 1749–1750 (1774–1775) | `im_ref = camera.get_image()` | The first call on each thread produces **`thread_map`**. The image itself comes from the scripted camera and is not an observation; how many calls a thread makes follows from its stop observations. Rust's timed wait adds `grab_timeout` (§5) |
| 1752–1760 (1777–1785) | Incomplete image: counter, `throttled_print`, `Release`, `continue` | `incomplete_frames` is written to the shared `camera_error_counters`, which the JSON writer reads live (`live_config`). `throttled_print` reads **`throttle_monotonic`** (`O:1721`, `fra:1746`) |
| 1762–1768 (1787–1793) | `GetTimeStamp`, `GetFrameID`, chunk data, `process_serial_data` | none: values of the scripted frame |
| 1770–1772 (1795–1797) | Gap rule and `frame_id_gaps` counter | none for the rule (own `prev_frame_id`); the counter is read live by the writer |
| 1774–1783 (1799–1808) | `self._frame_skip_events.append({...})` | **`skip_event`**: all grab threads append to one list, so the entry's position in it is an observation. The entry's contents are deterministic |
| 1785–1805 (1810–1830) | Placeholder loop set-up, `self._frame_shape`, `self._zero_frames` | none: both dicts are only read and written under the thread's own serial |
| 1806–1813 (1831–1838) | `self.image_queue_dict[camera_serial].put({... zero frame ...})` | **`lane_put`** with `placeholder: true`. Blocks while the image queue is full |
| 1815–1830 (1840–1855) | Placeholder dict; `self.acquisition_queue[camera_serial].put(placeholder)` | **`meta_put`** with a `skipped: true` item |
| 1831–1843 (1856–1868) | `frame_idx += 1`, `total_acquired`, rollover inside the gap (K9), `break` at `max_frames` (K3) | none (own counter); `total_acquired` is read live by the writer |
| 1845 (1870) | `prev_frame_id = frame_id` | none |
| 1847–1853 (1872–1878) | `except`: `exceptions` counter, `throttled_print` | **`throttle_monotonic`**; counter read live by the writer |
| 1854–1872 (1879–1897) | `-1002`: `_fire_diagnostic_once`, `put(None)`, `break` | **`diagnostic_fired`** (if not a repeat, `O:1027`, `fra:1058`), then **`meta_put`** `null` (`O:1871`, `fra:1896`) |
| 1873–1885 (1898–1910) | `-1012`: the same | **`diagnostic_fired`**, **`meta_put`** `null` (`O:1884`, `fra:1909`) |
| 1886–1906 (1911–1931) | Other errors: classified code or `camera_grab_error` | **`diagnostic_fired`** |
| 1907–1908 (1932–1933) | `time.sleep(0.1)`, `continue` | none: a delay changes the interleaving, which the other observations capture |
| 1910–1913 (1935–1938) | `im_ref is None` | **`throttle_monotonic`** (unreachable in practice) |
| 1915–1920 (1940–1945) | `GetNDArray`, first-sight shape and dtype | none: own serial's entries |
| 1922–1930 (1947–1955) | `self.image_queue_dict[camera_serial].put({...})` | **`lane_put`** with `placeholder: false` (`O:1923`, `fra:1948`), only when recording |
| 1932–1947 (1957–1972) | `frame_data`; `self.acquisition_queue[camera_serial].put(frame_data)` | **`meta_put`** with the frame item. Always after the `lane_put` of the same frame: this order is trace item 6 of plan Appendix A.4 |
| 1949–1952 (1974–1977) | `bad_frames`, `throttled_print` | **`throttle_monotonic`**; counter read live by the writer |
| 1953–1960 (1978–1985) | `finally`: `Release` | none |
| 1962–1963 (1987–1988) | `frame_idx += 1`, `total_acquired += 1` | none (own counter); read live by the writer |

### 4.2 Aligner: `process_synchronized_metadata`, `O:1965-2125` (`fra:1990-2150`)

One instance, on the single worker of the metadata executor.

| O lines (`fra`) | Statement | Observation |
|---|---|---|
| 1965–1971 (1990–1996) | Locals; `self.frame_counter = 0` | none: only the aligner writes `frame_counter` during a trial |
| 1973 (1998) | Loop condition | none |
| 1974 (1999) | `if self.stop_recording.is_set():` | **`aligner_stop_recording`**, every iteration. Set by `stop_acquisition` on another thread (`stop_request`) |
| 1975 (2000) | `if not self.stop_frame_set.is_set():` | **`aligner_stop_frame_set`**, only when `stop_recording` was set |
| 1976–1977 (2001–2002) | `self.set_stop_frame(cleanup_frames)` → `O:1474-1476` (`fra:1505-1507`): `stop_frame = get_frame_count() + cleanup_frames`, then `stop_frame_set.set()` | **`set_stop_frame`** with the `frame_counter` read and the `stop_frame` stored |
| 1978–1979 (2003–2004) | `print("cleaning_up", frame_idx, self.stop_frame, max_frames)` | none: console; same value as the next line |
| 1981–1983 (2006–2008) | `if frame_idx == self.stop_frame: break` | **`aligner_stop_frame`**, once per iteration in which the latch was already set |
| 1985–1987 (2010–2012) | `empty_queues = [q.empty() for c in self.cam_serials]` | **`empty_scan_first`** |
| 1988 (2013) | `if any(empty_queues):` | none: a function of the scan |
| 1989–1991 (2014–2016) | `last_empty_serials = [c for c in self.cam_serials if q.empty()]` | **`empty_scan_second`**. A second, independent read of every queue: a frame can arrive between the scans, so it can differ from the first, and it is the one stored as `sync_bottleneck_cameras` and `empty_cameras` |
| 1992 (2017) | `sync_wait_cycles += 1` | none |
| 1994–1995 (2019–2020) | `wait_start = time.monotonic()` | **`aligner_monotonic`**, site `wait_start` |
| 1996–1998 (2021–2023) | `elapsed = time.monotonic() - wait_start; if elapsed > self._sync_timeout_s` | **`aligner_monotonic`**, site `wait_elapsed` (level ≥ 1 only) |
| 1999–2002 (2024–2027) | `frame_idx`, `round(elapsed, 2)`, `list(last_empty_serials)` | none: derived |
| 2003–2007 (2028–2032) | `{c: q.qsize() for c in self.cam_serials}` | **`timeout_queue_depths`** |
| 2008–2011 (2033–2036) | `self._system_monitor.get_latest_snapshot()` (`sm:236`) | **`latest_snapshot`**, only when a monitor exists. The monitor thread appends a snapshot every 10 s |
| 2012 (2037) | `self._sync_timeout_events.append(timeout_event)` | none: only the aligner appends |
| 2013 (2038) | `wait_start = time.monotonic()` | **`aligner_monotonic`**, site `wait_reset` |
| 2015–2016 (2040–2041) | `time.sleep(0.1); continue` | none (K30): goes through `Clock::sleep` in Rust |
| 2018 (2043) | `wait_start = None` | none |
| 2020–2022 (2045–2047) | `queue_depths = {c: q.qsize() for c in self.cam_serials}` | **`row_queue_depths`** |
| 2024–2027 (2049–2052) | `q.get()` and `task_done()` per camera | **`aligner_get`**, one per camera in `cam_serials` order |
| 2029–2034 (2054–2059) | `all_frame_ids`, `min_fid`, `frame_id_cross_delta` | none: derived from the items. A `None` item raises here and the thread dies (K6) |
| 2036 (2061) | `frame_idx = self.update_progress(frame_idx, max_frames)` | none: the progress sequence is derived from the rows |
| 2037 (2062) | `self.increment_frame_counter()` | none |
| 2039–2040 (2064–2065) | `self.frame_metadata = self.initialize_frame_metadata()` → `O:1380` (`fra:1411`) `utcnow()`, `O:1381` (`fra:1412`) `now()` | **`row_times`** |
| 2042–2062 (2067–2087) | Per-camera row fields | none: from the items and constants (K2) |
| 2064–2073 (2089–2098) | Preview tuples | none |
| 2075–2095 (2100–2120) | `initial_timestamp`, PTP-jump rule, `self._ptp_jump_events.append` | none: aligner-owned state. The list is read live by the writer (`live_config`, `record_counts`) |
| 2097–2102 (2122–2127) | Attach `sync_wait_cycles`, `sync_bottleneck_cameras`, `queue_depths`, `frame_id_cross_delta`; reset | none |
| 2104–2116 (2129–2141) | Timespread alert | none: from the row. `_timespread_alerts` reaches `config_metadata` only at teardown |
| 2118–2120 (2143–2145) | `self.json_queue.put(self.frame_metadata)` | **`json_put`** with the row's ordinal. Blocks while the JSON queue is full |
| 2122–2123 (2147–2148) | `self.preview_callback(real_time_images)` | none |
| 2125 (2150) | `frame_idx += 1` | none |

### 4.3 JSON writer: `write_metadata_queue`, `O:631-862` (`fra:662-893`)

One instance, thread `write_metadata`.

| O lines (`fra`) | Statement | Observation |
|---|---|---|
| 631–666 (662–697) | Signature, docstring, locals; `config_metadata["chunk_data"]`, `serial_enabled` | none: fixed before the thread starts |
| 668–688 (699–719) | `_print_ptp_jump_summary`, `_print_trial_skips` (definitions) | read the live lists when called, see `O:772-773` |
| 690–710 (721–741) | `_add_diagnostic_metadata` (definition) | reads the live `config_metadata` when called, see `O:762` |
| 712–738 (743–769) | `_compact_json_data`, `_append_diagnostics` | none: functions of the rows |
| 740–742 (771–773) | `for frame_num, frame in enumerate(iter(json_queue.get, None))` | **`json_get`**, once per item including the final `None` |
| 744–748 (775–779) | `first_bad_frame` (dead), `current_filename != frame["base_filename"]` | none |
| 750–760 (781–791) | Fixed keys of the file | none: row data and keys fixed at trial start |
| 762–767 (793–798) | `_add_diagnostic_metadata(json_data, config_metadata)`, `_compact_json_data`, `json.dump(json_data, f)` (rollover file) | **`live_config`**: which teardown keys exist, and the live `camera_error_counters`, `frame_skip_events` and `ptp_jump_events` **as they are serialized** (K8) |
| 769–771 (800–802) | `calculate_timespread_drift(json_data["timestamps"], ...)` | none: the file's own rows |
| 772–773 (803–804) | `_print_ptp_jump_summary(config_metadata)`, `trial_skips = _print_trial_skips(config_metadata)` | **`record_counts`**: a second, later read of the two live lists; `len(trial_skips)` is the record's `frame_skip_count` |
| 775–785 (806–816) | `records_queue.put({...})` | none: derived (K41: blocks after `max_frames` records, a hang-class case with no trace) |
| 787–805 (818–836) | Start the next file with the current row | none |
| 807–819 (838–850) | Append the row | none |
| 821 (852) | `json_queue.task_done()` | none |
| 823–835 (854–866) | Fixed keys of the final file | none |
| 837–842 (868–873) | `_add_diagnostic_metadata`, `_compact_json_data`, `json.dump` (final file) | **`live_config`** |
| 844–846 (875–877) | `calculate_timespread_drift` | none |
| 848–849 (879–880) | `_print_ptp_jump_summary`, `_print_trial_skips` | **`record_counts`** |
| 851–861 (882–892) | `records_queue.put`, `task_done` | none |

### 4.4 Statements outside those ranges that the trace needs

| O lines (`fra`) | Statement | Observation |
|---|---|---|
| 1493–1494 (new in O) | `stop_frame_set.clear(); stop_recording.clear()` at the start of `start_acquisition` | **`stop_clear`**, site `start` |
| 1576–1587 (1601–1612) | `Queue(max_frames)` for the image, acquisition, JSON and records queues | none: the capacity is a constant. `Queue(0)` is unbounded |
| 2128–2140 (2153–2165) | Thread pools; `submit(get_camera_image, camera)` per camera | The workers are unnamed; **`thread_map`** attributes them |
| 2145–2146 (2170–2171) | `stop_frame_set.clear(); stop_recording.clear()` | **`stop_clear`**, site `teardown` |
| 2164–2169 (2189–2194) | `self._system_monitor.stop()`; `get_snapshots()` (`O:2167`, `fra:2192`; each snapshot's `wall_clock` is `time.monotonic()` at `sm:186`) | **`monitor_snapshots`**: contents and times of every snapshot |
| 2204 (2229) | `self.json_queue.put(None)` | **`json_put`** with `item: null`, on the main thread |
| 2252 (2277) | `self.stop_recording.set()` in `stop_acquisition` | **`stop_request`** |
| 1021–1027 (1052–1058) | `_fire_diagnostic_once`: the once-per-(serial, code) filter | **`diagnostic_fired`** when the key is new (`O:1027`, `fra:1058`) |

The image-writer threads (`write_image_queue`) make no observation that affects an E1-R field: each
consumes its own queue in FIFO order, so the frame sequence of each video follows from the camera's
`lane_put` sequence.

## 5. Rust-only kinds

These have no Python line. They exist because the Rust engine has waits and decisions Python does not.

| Kind | When the Rust engine makes the observation |
|---|---|
| `grab_timeout` | Every image wait is timed (DV3). When it expires the grab loop goes back to its stop check, which Python's `GetNextImage(INFINITE)` never does. Recorded only on expiry. `Sched::grab_timeout` wraps the wait, so on replay a recorded expiry is returned without calling the camera. A completed wait also stamps the camera's last-grab time |
| `grab_cam_abort` | After its stop check, and after a metadata send that timed out, a grab thread reads its epoch-tagged camera abort (set by DV25 or shutdown). Recorded only when active; the thread then exits without an end marker |
| `admission` | Production buffer mode: the frame was refused (`drop_as_gap`, DV22) or admitted without a slab because the lane's video has stopped. Parity mode and Python always admit, which is never recorded |
| `stop_liveness` | Once `stop_frame_set` is set, on every iteration that waits: the monotonic time and each camera's last completed grab (DV25). Replaying a Python trace, `Sched::stop_liveness` reports every camera as having just grabbed, so the rule cannot fire |
| `aligner_exit` | The aligner leaves its loop: the reason and the cameras it aborted. Live, this drops the metadata receivers, after which `meta_put` is recorded with `closed: true` (K46). Replaying a Python trace, the exit is accepted once the aligner's stream is exhausted |

`meta_put` with `closed: true` is also Rust-only: Python's queues cannot be closed.

## 6. File format

A trace is one JSON object (schema: `fixtures/trace_schema.json`).

| Key | Meaning |
|---|---|
| `schema`, `version` | `"mct-acq-trace"` and the version above |
| `producer` | `"python-oracle"` or `"rust-live"` |
| `scenario` (optional) | The scenario name |
| `cam_serials` | `self.cam_serials`: the aligner's column order. Every per-camera array in an event (`empty`, `depths`, `last_grab_ns`) uses this order |
| `recording` | `video_base_file is not None`. When false there are no `lane_put`, `json_put`, `json_get`, `live_config` or `record_counts` events |
| `chunk_data`, `serial_enabled` | Which optional item fields are meaningful |
| `buffer_mode` | `"parity"` for every oracle trace |
| `meta` (optional) | Free-form provenance strings (oracle base commit, patch hashes) |
| `events` | The observations, in recording order |

Every event has:

- `seq`: strictly increasing. It is a total order consistent with each thread's own program order.
  The order between threads is only as precise as the recorder's lock, and replay does not use it.
- `thread`: Python's `threading.get_ident()`; in Rust traces a small number per thread.
- `line` (optional): the O line that made the observation. Informational.
- `kind` and the kind's payload.

Encodings:

- **Monotonic time** (`t_ns`, `now_ns`, `last_grab_ns`): integer nanoseconds of `CLOCK_MONOTONIC`.
  Python's `time.monotonic()` float is exactly `ns / 1e9`, so the recording clock reads
  `time.monotonic_ns()`, records it and returns `ns / 1e9` to the recorder. Rust rebuilds the same
  float (`monotonic_py_float`), so `elapsed` and `round(elapsed, 2)` are bit-identical.
- **Wall time** (`utc`, `local`): `YYYY-MM-DDTHH:MM:SS.ffffff`, always six fractional digits
  (`dt.strftime("%Y-%m-%dT%H:%M:%S.%f")`), no time zone.
- **Items** (`item` of `meta_put` and `aligner_get`): `null` for Python's `None`, otherwise the
  `frame_data` dict without the image: `timestamp`, `frame_id`, `skipped` (true for a placeholder,
  false otherwise, always written), `seg`, and when used `frame_id_abs`, `frame_count`, `serial_msg`
  (a string, or `[]` as Python has it), `base_filename`.
- **`seg`**: the number of times this camera's `base_filename` has changed so far: 0 for the first
  segment, and always 0 when not recording. The Rust engine works with segment indices, Python with
  file names; `base_filename` may be included for the reader, and the loader checks that the two
  agree.
- **JSON-channel items** (`item` of `json_put` and `json_get`): `null` for the end marker,
  otherwise `{"row": n}` where `n` counts the rows put before it. The queue is FIFO with one
  producer, so the ordinal identifies the row.
- **Value trees** (`snapshot`, `snapshots`): the SystemMonitor dicts, with key order preserved. A
  float is written as `{"$f64": "<16 hex digits>"}`, the IEEE-754 bits
  (`struct.pack(">d", x).hex()`), optionally with a `"repr"` for the reader. Plain JSON numbers
  must be integers. This keeps floats bit-exact whichever JSON parser reads the file.

## 7. How the oracle records each kind

The recorder must not change the code under test: O's `FlirRecorder` runs unmodified, and only the
objects it uses are replaced (`Queue`, the two `threading.Event`s, the clock functions) or observed
from outside. These rules are normative for WP02's `tracing_queue.py`, `tracing_event.py` and
`recording_clock.py`.

- **One lock, one counter.** Every event takes `seq` under one recorder lock, after the observed
  call has returned (for `put`: after the item is in the queue).
- **Call sites.** One Python object serves several kinds, so the recorder tells them apart by the
  caller's line (`sys._getframe`): `acquisition_queue[c].empty()` is `empty_scan_first` at `O:1986`
  and `empty_scan_second` at `O:1990`; `qsize()` is `timeout_queue_depths` at `O:2004` and
  `row_queue_depths` at `O:2021`; `stop_frame_set.is_set()` is `aligner_stop_frame_set` at `O:1975`
  and `grab_stop_frame_set` at `O:1731`; `time.monotonic()` is `aligner_monotonic` at
  `O:1995`/`O:1997`/`O:2013`, `throttle_monotonic` at `O:1721` and part of a snapshot at `sm:186`.
  A scan or depth vector is one event holding the per-camera results in `cam_serials` order.
- **`stop_frame` reads** (`aligner_stop_frame`, `grab_stop_frame`) are plain attribute reads. The
  recorder may emit them from the conditions that guard them: an `aligner_stop_frame` after every
  `aligner_stop_frame_set` that returned true, and a `grab_stop_frame` after every
  `grab_stop_frame_set` that returned true, each with the value stored by the trial's
  `set_stop_frame`. Nothing else writes `stop_frame` while the latch is set (`O:1474` assigns
  before `O:1475` sets it), so the derived value is the value read.
- **`set_stop_frame`** is recorded when `stop_frame_set.set()` is called (`O:1475`), with
  `frame_counter` and `stop_frame` read from the recorder object.
- **`thread_map`** is recorded by the fake camera at the first `get_image` on a thread. Events of a
  grab thread before that point (its first `grab_stop_frame_set`) get their `serial` when the trace
  is finalized. Every per-camera event in the file carries `serial`.
- **`grab_stop_frame_set.frame_idx`** may be read from the caller's frame; it is optional.
- **`skip_event`** is recorded when `_frame_skip_events` grows (a list subclass, or by comparing
  lengths at each `meta_put` of that thread); `slot` is the entry's index in the list.
- **`diagnostic_fired`** is recorded by the diagnostics callback, in call order; `slot` counts
  from 0.
- **`row_times`** is recorded by the recording clock at `O:1380`/`O:1381`: one event per row with
  both readings.
- **`live_config`** describes the file as written, not a snapshot taken beside it. `json.dump`
  uses the pure-Python encoder, which can be pre-empted between chunks, and it serializes the live
  lists and dicts by reference; a separate snapshot could differ from the bytes on disk. The
  recorder therefore fills `live_config` from the file after it is closed: `present` = which of
  `camera_stream_stats`, `system_snapshots`, `ptp_offset_end`, `camera_temperature_end`,
  `timespread_alerts`, `sync_timeout_events` are keys of the file; `frame_skip_events` and
  `ptp_jump_events` = the lengths of those lists in the file; `camera_error_counters` = the file's
  `camera_error_summary`. The event is placed in the writer's stream at the `json.dump` call.
- **`record_counts`** is taken from the record put on `records_queue` (`frame_skip_count`) and the
  length of the PTP-jump list at the print. `file_index` counts files from 0 in writing order.
- **`monitor_snapshots`** is the list returned by `get_snapshots()`; `latest_snapshot` is the value
  returned at `O:2009`, `null` when the monitor has no snapshot yet. Neither event exists when no
  monitor was started.
- **Not recorded:** `task_done()`, `join()`, the image-queue `get`s, `records_queue` operations and
  `set_progress`/`set_status` calls. None of them is read back by an E1-R field.

## 8. Replay semantics (`ReplaySched`)

- The trace is validated (§9), then split into streams: `aligner`, `grab[<serial>]` per camera,
  `writer`. `marker` events, `json_put` with `item: null`, `diagnostic_fired` and
  `monitor_snapshots` are not in a stream.
- Each `Sched` call consumes the next event of its stream. If that event is of another kind, or a
  `check` payload differs, the call **panics** with a `TraceDivergence` message naming the stream,
  what the engine did and what the trace holds. An observation method cannot return an error, and a
  diverged state machine must not continue on invented values. `ReplaySched::finish(roles)` returns
  the first divergence, or reports a stream of the given roles that still holds events.
- Because streams are independent, the state machines can be replayed one at a time on one thread
  (all grab loops, then the aligner, then the writer) or together on several threads.
- `aligner_get` returns the recorded item; `meta_put` verifies the grab loop's item against the
  recorded one and returns `Sent`, or `Closed` when the recorded put was closed. The loader has
  already checked that what the aligner popped is a prefix of what the grab thread put.
- `json_put` verifies the row ordinal and hands the row to `json_get`, which returns rows in the
  order the trace's `json_get` events give, then the end marker.
- `diagnostic_fired` and `skip_event` return the recorded slot: the engine stores the envelope or
  the event at that position of the trial-wide list, which reproduces the cross-camera order.
- `live_config` and `record_counts` return the recorded progress points. The writer cuts its own
  lists and counters at those points, so the file is still produced by the real serializer.
- `monitor_snapshots` returns the recorded list (or the live argument if the trace has none).
- Sleeping is not on `Sched`. The aligner's 100 ms poll goes through `Clock::sleep`; a replay passes
  a clock whose `sleep` returns at once.

## 9. Invariants checked by the loader (`Trace::validate`)

The JSON schema fixes the shape. These rules are beyond it; the loader enforces them and a recorder
should check them before committing a trace:

1. `schema` and `version` are the supported ones.
2. `cam_serials` is non-empty and has no duplicates. A `python-oracle` trace has `buffer_mode`
   `"parity"` and no Rust-only kind.
3. `seq` is strictly increasing.
4. Every `serial` (except in `diagnostic_fired`, which may name a camera that is not recording) and
   every `aborted` entry is in `cam_serials`.
5. `empty`, `depths` and `last_grab_ns` have one entry per camera; `camera_error_counters` has
   exactly the cameras of `cam_serials`.
6. `utc` and `local` parse; every item converts (a `serial_msg` fits 23 UTF-8 bytes).
7. `json_put` and `json_get` row ordinals count 0, 1, 2, ...; no more rows are got than put.
8. `skip_event` and `diagnostic_fired` slots count 0, 1, 2, ... in trace order; a (serial, code)
   pair fires once.
9. There is at most one `monitor_snapshots` event.
10. Per camera, `seg` starts at 0 and grows by at most one from one delivered item to the next, and
    agrees with `base_filename` changes where names are recorded.
11. Per camera, if the trace has that camera's `meta_put` events, the items returned by
    `aligner_get` are a prefix of the items delivered by `meta_put`.
12. `admission` never records `"admitted"` (the schema enforces this too).

## 10. Validating a trace file

The schema uses only these JSON Schema keywords, so a validator of about a hundred lines is enough
where the `jsonschema` package is not installed (it is not in the oracle environment): `type`,
`const`, `enum`, `properties`, `required`, `additionalProperties`, `items`, `maxItems`, `minimum`,
`anyOf`, `oneOf`, and `$ref` to `#/$defs/...`. The test module of `sched.rs` contains such a
validator and panics if the schema ever uses another keyword.

In Rust, `Trace::from_json_str` parses strictly (unknown keys and kinds are errors) and applies §9.

## 11. Changing the contract

A new observation kind, a new payload field or a changed method signature is one change in four
places, made together:

1. the `observation_kinds!` table and the `Observation` enum in `sched.rs`;
2. the `sched_trait!` method list, and both implementations (`LiveSched`, `ReplaySched`);
3. `fixtures/trace_schema.json`: the event schema, the `x-observation-kinds` entry, and the version
   in `x-sched-version` and `properties.version.const`;
4. this document: the table in §3, the walk in §4 or §5, and the version line at the top.

`TRACE_SCHEMA_VERSION` is bumped, and committed traces are re-recorded
(`gen_engine.py --rerecord`). The mechanisms deferred by plan §14 (the overflow ladder beyond L3,
DV25b, quarantine) will add kinds this way.
