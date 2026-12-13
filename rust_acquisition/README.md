# rust_acquisition

Rust re-implementation of the acquisition side of MultiCameraTracking: the
FLIR camera engine (`multi_camera/acquisition/flir_recording_api.py`) and the
REST and WebSocket backend (`multi_camera/backend/fastapi.py`), with the same
wire contract, so the React frontend runs unchanged. Outputs are identical to
the Python system except that video is written as `.mkv` instead of `.mp4`.

References such as "plan §6.4" or "WP31" in the code and fixtures point to internal
planning documents that are not in this repository.

## Status

The engine (`acquisition-core`), the Spinnaker bindings, the encoders and the
hardware runner `rs_engine` are implemented and have recorded on the real
12-camera rig (2026-12-10): H.265 on NVENC for all 12 cameras with no lost
frames or packets, and configure in 10.6 s instead of Python's 56 s (see
[Real-camera profile](#real-camera-profile-2026-12-10)). The REST/WebSocket
server (`api-server`) has streamed its H.264 preview from 2 real cameras
(2026-12-13, see [Running the server](#running-the-server)); it has not yet
recorded the full rig, and the Rust system is not yet the production recorder.

## Workspace layout

| Crate | Purpose |
|-------|---------|
| `spin-api` | Pure-Rust Spinnaker abstraction, no FFI: `SpinApi`, `SimpleCamOps`, `NodeMap`/`Node`, `SpinError`, and later `SimpleCam` and the `SafetyPolicy`. |
| `spinnaker-sys` | bindgen FFI for `libSpinnaker_C` 4.2.0.46. Links the SDK only with `link-spinnaker`. |
| `spinnaker` | Safe RAII wrapper over `spinnaker-sys` that implements the `spin-api` traits. |
| `pycompat` | Python-compatible bytes: `json.dumps` writer, float `repr`, `round`, `isoformat`, YAML 1.1 loader, `camera_config_hash`. |
| `acquisition-core` | The engine, without FFI: configure, grab, skip recovery, aligner, sidecar writer, per-camera lanes, status bus. |
| `acquisition-hw` | The real `SpinApi` backend and the `rs_engine` binary. Empty without `link-spinnaker`. |
| `sysmon` | Port of `system_monitor.py`. |
| `encoder` | Demosaic, colour conversion, MKV segment writer, CPU and NVENC encoders, capacity check, `MockEncoder`. |
| `preview` | The `/video_ws` JPEG renderer, and the `CV01` framing of the opt-in H.264 preview (`/video_ws?codec=h264\|auto`, DV29; encoder `MCT_PREVIEW_H264_ENCODER=libx264` (default) / `h264_nvenc` / `h264_vaapi` / `off`, builds with `ffmpeg-nvenc` only). |
| `health` | Port of the `health.py` checks, cache and idle poller. |
| `recdb` | The SQLite recording database with SQLAlchemy-identical DDL and encodings. |
| `api-server` | The axum server (`mct-acq` binary). |
| `hwprobe` | Read-only camera enumeration probe. |

Other directories: `oracle/` (Python oracle and its guards), `gates/`
(environment gates), `ci/` (checks), `docs/`.

### Crate graph

`ci/check_workspace_graph.py` checks the graph against plan §4.1 on every run of
`make check`. It is acyclic; `spinnaker` never depends on `acquisition-core`;
`encoder`, `spin-api`, `pycompat` and `spinnaker-sys` depend on no other
workspace crate; `api-server` depends on `acquisition-hw` only with
`link-spinnaker`.

Seven edges were added to the ones the plan lists, because the packages that
fill those crates need them and may not edit a `Cargo.toml` themselves:

| Edge | Reason |
|------|--------|
| `acquisition-core` → `sysmon` | The engine starts and stops the system monitor and embeds its snapshots in the sidecar. |
| `sysmon` → `pycompat` | Snapshot floats use Python rounding and `repr`. |
| `recdb` → `pycompat` | SQLAlchemy-identical datetime and JSON encodings. |
| `preview` → `encoder` | The preview demosaics with the bit-exact debayer. |
| `acquisition-hw` → `spin-api`, `encoder` | It implements the `spin-api` traits and builds the real encoder sinks. |
| `api-server` → `spin-api` | Health enumeration and the hardware backend are generic over `SpinApi`. |

### Frozen interfaces

Later packages build against these and do not change them. A change goes
through the integrator (WP99).

| Interface | File |
|-----------|------|
| `SpinApi`, `InterfaceOps`, `RawCamera`, `StreamOps`, `ImageOps`, `SimpleCamOps`, `Discover` | `crates/spin-api/src/traits.rs` |
| `NodeMap`, `Node`, `NodeMapKind`, `NodeValue`, `AccessMode`, `InterfaceType` | `crates/spin-api/src/node.rs` |
| `SpinError`, `SpinErrorCode` | `crates/spin-api/src/error.rs` |
| `FrameMeta`, `MetaItem`, `SyncedRow`, `BufferMode`, `TrialEpoch`, `CamAbort`, `HardAbort`, `LaneItem`, `Arena`, `LanePool`, `SlabRef`, `CameraGeometry` | `crates/acquisition-core/src/types.rs` |
| `EngineHandle`, `StatusBus`, `PreviewSink`, `EngineError` and the request and result types | `crates/acquisition-core/src/engine_handle.rs` |
| `Clock` (`SystemClock`, `ManualClock`) | `crates/acquisition-core/src/clock.rs` |
| The `cfg(loom)` shim | `crates/acquisition-core/src/sync_shim.rs` |
| `EncoderSink`, `SinkFactory`, `PacketKind`, `SegTag`, `LaneSpec`, `EncoderSetting`, `Codec` | `crates/encoder/src/sink.rs` |
| `capacity::check(rig, host) -> Result<Assignment, CapacityError>` | `crates/encoder/src/capacity.rs` |
| `ControlPlane` | `crates/api-server/src/ctl.rs` |

Deliberately left as placeholders in this pass (plan §14.3): `LaneHealth`
(empty struct), `EncoderSink::quarantine_gpu()` (does nothing), the `Quarantine`
trait (no methods) and `Sched` (handed to WP01b). `capacity::check` always
passes until WP31 implements the rule. `buffers::prefault` does nothing until
WP22 implements it; the arena behind `Arena`/`SlabRef` is a plain heap
allocation until then.

## Video codecs

**To choose an encoder, start with [docs/codecs.md](docs/codecs.md)**: options,
requirements and recommended settings per machine. This section holds the
measurements behind it.

Each camera is written to `{base}.{serial}.mkv`. The JSON sidecar is the same
whichever codec is used. Two per-host settings choose how video is encoded:

| Setting | Values | Meaning |
|---------|--------|---------|
| `encoder` | `auto` (default), `nvenc`, `cpu`, `vaapi` | `auto` uses NVENC on the GPUs when it is available and the CPU otherwise. `nvenc` requires NVENC; `cpu` never uses it. `vaapi` puts every lane on an Intel GPU (`auto` never picks it). `rs_engine --encoder`; `MCT_RECORDING_ENCODER` for the server. |
| `codec` | `h265` (default), `h264`, `mp4v` | `mp4v` is MPEG-4 Part 2, the codec the Python recorder writes today. It is CPU only, since NVENC has no MPEG-4 Part 2 encoder. |

The server never changes the codec by itself, so every file from a rig is
encoded the same way. At configure time it estimates whether the host can
encode the rig in real time with a 1.3× safety margin. If it can't, configure
fails with an error that names any lighter codec that would fit, instead of
dropping frames during a trial.

### Measured CPU capacity

12 encodes running at once at the cameras' 2048×1536, on the 24-core
`jc-compute02` with nothing else running. One camera at 30 fps needs 30 fps,
so 12 cameras need 360 fps.

| Codec on CPU | Measured total fps | Cameras with 1.3× safety margin | Cameras with no margin |
|---|---|---|---|
| H.265 (libx265, fastest preset) | 238 | 6 | ~8 |
| H.264 (libx264, fastest preset) | 472 | 12, exactly at the margin | ~15 |
| mp4v (MPEG-4 Part 2, today's codec) | 1014 | 26 | ~33 |

These figures are for encoding only. Receiving frames and converting the raw
camera image to colour also use CPU (about one core for 12 cameras at 30 fps),
so H.264 for 12 cameras had to be confirmed with real camera frames; it was
on 2026-12-10 (see the real-camera profile below).

**S12 topology benchmark (`harness/topology_bench.rs`, 2026-12-09).** The same
measurement through the recorder's own encode lanes (colour conversion, encoder
and Matroska writer in one process), fed synthetic camera frames by a simulated
camera driver, on the same host with nothing else running. Results are given
for two versions of the synthetic frames, which differ only in sensor noise:

- **18 dB gain (the default, and the S12 result).** Written the way the Python
  recorder writes video today (mp4v), these frames cost 52 kB per frame. 80
  real 2048×1536 recordings under `/data` have a median of 52 kB per frame
  (range 23 to 73), so this content is as hard to compress as a real recording.
- **29 dB gain (a stress bound).** Chosen earlier so that a single key frame is
  as large as one of the stored real frames. Those stored frames were decoded
  from mp4v recordings, not taken from the sensor, and as a sequence this
  content costs 277 kB per frame in mp4v, 5.3× a real recording. It is harder
  than anything the cameras have produced so far.

The comparison is in `gates/results/g2_bank_validity.json`. It was made with
the development OpenCV, not the production one.

| Codec on CPU | Content | Total fps, 6 lanes | Total fps, 12 lanes | Bytes per frame |
|---|---|---|---|---|
| H.265 (libx265 `ultrafast`, CRF 24) | 18 dB | 318 | 315 | 2,100 |
| | 29 dB | 194 | 186 | 14,500 |
| H.264 (libx264 `ultrafast`, CRF 28) | 18 dB | 884 | 897 | 2,760 |
| | 29 dB | 877 | 883 | 7,400 |
| mp4v (MPEG-4 Part 2) | 18 dB | 681 | 728 | 163,000 |
| | 29 dB | 507 | 569 | 604,000 |

30-minute runs at the camera rate (29.08 fps), every file decoded and checked,
then deleted:

| Run | Content | Result | Slowest lane, unpaced | Cores | Per camera |
|---|---|---|---|---|---|
| H.265, 6 cameras (what the built-in 238 fps accepts) | 18 dB | pass: 313,968 frames, none dropped, at most 0.07 s behind | 1.79× camera rate | 15.3 | 0.54 Mb/s (2,306 B/frame) |
| H.265, 8 cameras (what the measured 314 fps accepts) | 18 dB | pass: 418,624 frames, none dropped, at most 0.55 s behind | 1.34× | 19.6 | 0.54 Mb/s |
| H.264, 12 cameras | 18 dB | 627,648 frames, none dropped, at most one frame behind; fails the memory check only | 2.48× | 10.1 | 0.68 Mb/s (2,933 B/frame) |
| H.265, 6 cameras | 29 dB | fails: 2 s behind within a minute | 1.00× | – | – |
| H.265, 4 cameras | 29 dB | pass: 209,352 frames, none dropped | 1.68× | 16.6 | 3.4 Mb/s (14,806 B/frame) |
| H.264, 12 cameras | 29 dB | 627,600 frames, none dropped; fails the memory check only | 2.39× | 10.7 | 1.8 Mb/s (7,548 B/frame) |

- **H.265 on CPU carries 6 cameras on content like real recordings**, with the
  built-in capacity figure unchanged. Two independent 30-minute runs agree. The
  measured 314 fps would let the start-up check accept 8 cameras, and 8 also
  passed, but with little to spare (1.34× against the 1.3× margin, 19.6 of 24
  cores). On the 29 dB content H.265 carries only 4, so how much room there
  really is depends on how noisy the raw camera frames are. That is not known
  until raw frames are recorded.
- **H.264 on CPU carries 12 cameras** on both versions of the content, with
  the slowest lane able to encode about 2.4× the camera rate.
- **The H.264 12-camera runs fail one check: memory.** The process grew from
  19.25 to 19.55 GB over the first 12 minutes and then stayed flat for the
  remaining 18. The check allows 1 % per hour after a 2-minute warm-up and
  measured 2.9 % per hour; over the second half of the run the figure is −0.2 %
  per hour. The same shape appeared in all three 12-camera H.264 runs and in
  none of the H.265 runs. The growth is in the process heap and is faster with
  shorter video segments (and no faster with larger files), which points at
  something done once per segment in the H.264 lanes. The cause is not yet
  identified, and a run longer than 30 minutes has not been done.
- These runs have no network receive load and no real camera driver, so both
  results still need one confirmation on the real cameras.
- The mp4v lanes currently ignore the quality setting and write files about
  three times larger than today's recorder does, which also slows them down.
- Colour conversion takes about 1.5 to 2.2 ms per frame per lane, a small
  share of each lane's time, so a GPU colour-conversion path is not needed for
  the CPU encoders.

Approximate file size at similar quality, from 150 frames of a real recording:
today's mp4v files run at about 8 Mb/s; H.264 at about 0.7 Mb/s; H.265 at
about 0.17 Mb/s. The source frames were already mp4v-compressed, so these
ratios are only a guide until they are measured on raw camera frames.

### Real-camera profile (2026-12-10)

1000-frame recordings (about 34 s) on the real rig: BFS-PGE-31S4C cameras,
2048×1536 BayerRG8 at 29.1 fps, PTP-synchronised, through one 10 GbE NIC
into a 24-thread i9-12900K host with two RTX 3090s (driver 620.73.04). The
Python column is the current recorder (`FlirRecorder`, mp4v via OpenCV) on
the same cameras and config. Rust NVENC runs use preset p3, CQ 23; CPU runs
use libx265 `ultrafast` CRF 24 and libx264 `ultrafast` CRF 28 (the current
defaults).

| Cameras | Recorder | Codec | Result | Gaps / skipped frames / lost packets / NIC drops | Configure (s) | CPU cores busy (of 24) | NVENC load (busiest GPU) | MB per camera per minute | Rig GB per hour |
|---|---|---|---|---|---|---|---|---|---|
| 6 | Python | mp4v | pass | 0 / 0 / – / 0 | 25.7 | 7.6 | – | 67.8 | 24.4 |
| 6 | Rust, NVENC | H.265 | pass | 0 / 0 / 0 / 0 | 6.2 | 3.3–3.6 | 18 % | 117–119 | 42–43 |
| 6 | Rust, NVENC | H.264 | pass | 0 / 0 / 1 / 0 | 6.2 | 3.6 | 26 % | 126 | 45.5 |
| 6 | Rust, CPU | H.265 | pass | 0 / 0 / 0 / 0 | 5.9 | 16.1 | – | 4.7 | 1.7 |
| 6 | Rust, CPU | H.264 | pass | 0 / 0 / 0 / 0 | 5.8 | 6.5 | – | 7.8 | 2.8 |
| 12 | Python | mp4v | pass | 0 / 0 / – / 0 | 56.4 | 13.6 | – | 66.9 | 48.2 |
| 12 | Rust, NVENC | H.265 | pass | 0 / 0 / 0 / 0 | 10.8 | 8.2 | 37 % | 118 | 85.3 |
| 12 | Rust, NVENC | H.264 | pass | 0 / 0 / 0 / 0 | 10.7 | 8.1 | 51 % | 123 | 88.4 |
| 12 | Rust, CPU | H.265 | refused at configure | – | – | – | – | – | – |
| 12 | Rust, CPU | H.264 | pass | 0 / 0 / 0 / 0 | 9.9 | 12.5 | – | 7.4 | 5.3 |

- *Configure* is first camera Init to BeginAcquisition. *CPU cores busy* is
  the whole host (receive, colour conversion, encoding, writing) averaged over
  the busiest 25 s of the run. Runs are in `/data/rust_acq_tests/*-prof-*`;
  the table script is `tools/prof_table.py`.
- CPU H.265 for 12 cameras is refused by the capacity check (238 fps measured,
  360 × 1.3 needed), as designed; the error names H.264 and mp4v as fitting.
- A 12-camera H.265 NVENC ramp (2, 4, … 12 cameras against Python, run
  `hw-20261210T2320Z-h4nv12p4`) passed every step with 0 gaps, 0 lost packets
  and 0 NIC drops; synchronisation spread p99 at 12 cameras was 0.20 ms in both
  recorders.

**Quality versus file size, measured on live camera frames.** Each encoder
was compared at exactly the quality of today's Python files on the same
frames: 150 consecutive raw frames from each of the 12 cameras
(`rs_engine record --raw-tap 150`), demosaiced by the engine itself
(`encode-tap --bgr-dump`) as the reference; Python's path is OpenCV
`VideoWriter(mp4v)` on those BGR frames; every Rust setting uses the
recorder's GOP (30) and no B-frames. Each encoder was swept over its quality
setting and interpolated to Python's mean SSIM (0.967); matching on PSNR
instead gives the same order. Python's size on this sample (67.3 MB per
camera per minute) equals its size in the live recordings (66.9).
Tools: `tools/quality_live.py`, `tools/quality_live_table.py`.

| Encoder | Setting at Python quality | MB per camera per minute | Size vs Python | Real time for 12 cameras on this host |
|---|---|---|---|---|
| Python today: OpenCV mp4v (MPEG-4 Part 2) | – | 67.3 | 1.00 | yes, 13.6 cores |
| NVENC H.265 (p3) | CQ 29.3 | 27.8 | 0.41 | yes, 7.8 cores, 34 % NVENC |
| NVENC H.264 (p3) | CQ 27.6 | 34.4 | 0.51 | yes, 7.9 cores, 50 % NVENC |
| libx264 `veryfast` | CRF 20.2 | 40.1 | 0.60 | **no** over 30 min: 23.6 cores, 118 frames dropped (see below) |
| Rust mp4v (FFmpeg `mpeg4`) | qscale 3 | 50.4 | 0.75 | yes, 14.2 cores (live: 49.0 MB/min) |
| libx264 `ultrafast` | CRF 20.9 | 81.2 | 1.21 | yes, 13.0 cores |
| libx265 `veryfast` | CRF 21.6 | 21.6 | 0.32 | no (not even 6 cameras) |
| libx265 `ultrafast` | CRF 15.5 | 97.8 | 1.45 | – |

- The order matches the published comparisons: H.265 needs fewer bits than
  H.264 (here 20 % on NVENC; 25–50 % in the literature, scene dependent),
  software x265 beats NVENC H.265 (here 22 %; reported 15–30 %), and H.264 at a
  normal preset needs about 40 % fewer bits than MPEG-4 Part 2.
- The `ultrafast` presets switch off most coding tools (libx264: CABAC, the
  8×8 transform, deblocking, most motion search) and lose to mp4v on this
  noisy sensor content. Do not use them for Python-equivalent quality.
- The real-time column comes from 1000-frame live recordings at these
  settings, with 0 gaps, 0 skipped frames, 0 lost packets and 0 NIC drops.
- Rust mp4v is the same codec as Python's but writes a key frame every 30
  frames instead of OpenCV's 12, hence the smaller files. Its CPU cost is
  about Python's, not lower. Before 2026-12-11 its quality setting had no
  effect (every qscale encoded at the minimum, 2, giving 2.6× Python's size):
  libavcodec's MPEG-4 encoder takes a fixed quantiser from each frame, which
  the lanes did not set (fixed in `ffi/enc.rs`, test
  `mp4v_qscale_sets_the_quantiser`).
- **30-minute run, 12 cameras, libx264 `veryfast` CRF 20 (2026-12-11):**
  52,344 frames per camera, 0 NIC drops, 85 lost packets, process memory flat
  after the first minutes (26.6 GB at 1 min, 27.2 GB peak). But the encoders
  could not keep up: 23.6 of 24 cores busy, encode lag p99 7.0 s and max 13.7 s,
  and one camera (22421977) overran its 10 s buffer twice around minute 13,
  losing 2 × 59 frames (replaced by placeholders). The 34-second runs did not
  show this. Not suitable for 12 cameras on this host.
- An earlier offline comparison on 120 frames decoded from old mp4v
  recordings gave a different order; those frames do not have the cameras'
  sensor noise, and it should not be used.
- A scene with more motion will change every size; the order should hold.

The defaults are still NVENC CQ 23, libx265 `ultrafast` CRF 24, libx264
`ultrafast` CRF 28 and mp4v qscale 5; the settings above are passed with
`--nvenc-cq`, `--x264-preset`/`--x264-crf` and `--mpeg4-qscale`.

**Host settings this depends on.** Before the host changes below, any GPU
encoding next to 8 or more cameras made the camera NIC (an AQC113 on a
chipset PCIe 3.0 ×2 link) drop thousands of packets per minute: GPU reads of
host memory stalled the NIC's DMA.
- `intel_iommu=on iommu=pt` on the kernel command line.
- NVIDIA driver 610 or newer: GeForce allows 12 NVENC sessions per system
  (8 on driver 580). Measured: 12 open, the 13th fails.
- RX ring of the camera NIC at its maximum (`ethtool -G <nic> rx 8184`).
- NVENC lanes upload frames to the GPU in paced 64 KiB chunks
  (`--nvenc-upload-chunk`, `--nvenc-upload-pace`; on by default).

### Intel VAAPI hosts (2026-12-12)

`rs_engine --encoder vaapi` encodes every lane with `hevc_vaapi` or
`h264_vaapi` (`--codec`), at a constant quantiser (`--vaapi-qp`, default 23) on
`--vaapi-device` (default `/dev/dri/renderD128`). A probe frame is encoded at
startup; there is no fallback to the CPU.

**Setup on Ubuntu 22.04 with an Arrow Lake GPU** (in the container, which needs
`/dev/dri/renderD128`):

1. Driver: Ubuntu's `intel-media-va-driver-non-free` 22.3.1 does not know the
   GPU ("init failed"). From Intel's repository (`deb [arch=amd64 signed-by=...]
   https://repositories.intel.com/gpu/ubuntu jammy unified`) install
   `intel-media-va-driver-non-free libva2 libva-drm2 libigdgmm12 vainfo`
   (tested: iHD 25.2.4, libva 2.22, gmmlib 22.7.2).
2. FFmpeg: `h264_vaapi` works with the system FFmpeg 4.4; `hevc_vaapi` does not
   ("Failed to end picture encode issue: 24"), because 4.4 hard-codes a CTU size
   and P slices this GPU refuses. Build 7.1 into its own prefix, next to the
   system one (needs `nasm libva-dev libdrm-dev libx264-dev libx265-dev`):
   `./configure --prefix=/opt/ffmpeg-7.1 --enable-shared --disable-static
   --enable-gpl --enable-libx264 --enable-libx265 --enable-vaapi --enable-libdrm
   --disable-doc && make -j install`
3. Build against it:
   `export MCT_FFMPEG_PREFIX=/opt/ffmpeg-7.1 CARGO_TARGET_DIR=$PWD/target/vaapi;
   source env.sh; cargo build --release -p acquisition-hw --features
   link-spinnaker,ffmpeg-nvenc`. `MCT_REQUIRE_VAAPI=1` makes the VAAPI tests fail
   instead of skipping.

`hevc_qsv` was not pursued: FFmpeg 4.4's Media SDK runtime does not support the
GPU, and it drives the same hardware as VAAPI.

This GPU has no HEVC P slices: predicted frames are B slices that reference only
earlier frames. Nothing is reordered (`has_b_frames=0`).

**Measured on `jc-tower04`** (Core Ultra 9 285, 24 cores, no discrete GPU),
12 simultaneous streams of the 18 dB synthetic frames at the quality of OpenCV's
mp4v on the same frames (luma SSIM 0.953, within 0.003), one FFmpeg 7.1.6
process per stream, 25 s per run. *Unpaced* is the capacity per stream; cores
and memory are the whole encode load at 30 fps. The quantisers are matched on
synthetic frames, so qp 23 is provisional until it is swept on raw frames from
real cameras (Python's mp4v has SSIM 0.967 there).

| Encoder | 1080p unpaced fps | 1080p cores / GB at 30 fps | 2048×1536 unpaced fps | 2048×1536 cores / GB at 30 fps | Mb/s per stream, 1080p / 2048×1536 |
|---|---|---|---|---|---|
| `hevc_vaapi` qp 23 | 101 | 1.2 / 2.2 | 67 | 1.6 / 3.0 | 4.4 / 6.5 |
| libx264 `superfast` CRF 24 | 82 | 5.8 / 8.9 | 55 | 9.5 / 12.8 | 8.2 / 12.7 |
| libx264 `veryfast` CRF 21.5 | 71 | 6.9 / 9.6 | 43 | 13.7 / 14.0 | 5.3 / 12.5 |
| libx265 `ultrafast` CRF 16.5 | 23 | not real time | 15 | not real time | 6.5 / 9.6 |
| libx265 `superfast` CRF 16.5 | 14 | not real time | 9.5 | not real time | 6.6 / 9.9 |

Through the recorder's own lanes (`topology_bench capacity --vaapi-qp 23`:
demosaic, colour conversion, encode, Matroska) the GPU sustains 803 fps of
2048×1536 over 12 lanes with either codec, at 3.2 cores: 20 cameras with the
1.3× margin. libx264 `veryfast` CRF 21.5 reaches 454 fps with all cores busy.

A 10-minute run of the whole engine on 12 synthetic cameras at 29.08 fps
(`topology_bench soak --cameras 12 --vaapi-qp 23`) passed every check: 209,496
frames delivered, written, decoded and identified, none dropped, lane lag p99
0.03 s, 3.7 cores, 11.9 GB (mostly the engine's frame buffers), memory flat,
6.2 Mb/s per camera. There is no network receive load in that run; **real
cameras have not been recorded on this host yet**, and `iommu=pt` is not set.

### Recommended codec per host

For 12 cameras at the quality of today's Python recordings:

| Host | Codec and setting | Storage vs Python | CPU (of 24 cores) |
|------|-------------------|-------------------|-------------------|
| NVENC that keeps up (driver ≥ 610: 12 sessions) | `h265` on NVENC, p3, CQ 29 | 0.41× | ~8 |
| Intel Arrow Lake iGPU (see above; synthetic frames only so far) | `h265` on VAAPI, qp 23 | ~0.5× | ~4 |
| No usable GPU | `h264`, libx264 at Python quality: **open** — `veryfast` CRF 20 fell behind in a 30-minute 12-camera run; a faster preset still to be measured | ≥0.60× | 24 (saturated) |
| Fallback (CPU too busy for H.264) | `mp4v` in Rust, qscale 3, or the Python recorder | 0.75× (Rust), 1.0× (Python) | ~14 |

- With an older driver (8 NVENC sessions) 4 of 12 cameras need a CPU encoder
  and the codec is one per rig. libx265 cannot do this quality in real time,
  so use `h264` (8 lanes on NVENC, 4 on libx264); this mix has not been
  measured at these settings.
- CPU-only with up to 6 cameras: `h264` as above, with more headroom;
  `h265` on the CPU is not real time at this quality.

## Build & test

**First generate the Spinnaker bindings.** They are derived from the SDK's
proprietary headers, so they are not in this repository and nothing builds
without them. On a machine with Spinnaker SDK 4.2.0.46 in `/opt/spinnaker`:

```bash
source env.sh
cargo install bindgen-cli --version 0.70.1 --locked
rustup component add rustfmt
crates/spinnaker-sys/regen.sh
```

Do not commit the generated `bindings_4_2_0_46.rs`; `.gitignore` excludes it.

```bash
cd rust_acquisition

# Default build: no camera SDK, no GPU, no FFmpeg, no libclang.
cargo test --workspace

# The whole check: crate graph, stubs, tests, pre-commit self-test, feature builds.
make check          # or: make check-quick  (skips the feature builds)

# In-process FFmpeg encoders (libx265, libx264, mpeg4, NVENC):
source env.sh       # libclang for bindgen, pkg-config path for FFmpeg 4.4
cargo build -p encoder --features ffmpeg-nvenc
```

`make help` lists every target. Nothing in the Makefile or in `ci/` opens a
camera, uses the camera network interface, connects to DataJoint or binds
port 8000.

Verified with rustc and cargo 1.100.1.

### Features

| Feature | Crates | Effect |
|---------|--------|--------|
| `ffmpeg-nvenc` | `encoder`, `acquisition-core`, `acquisition-hw`, `api-server` | Links the system FFmpeg 4.4 through `ffmpeg-next`. Needs `source env.sh`. |
| `link-spinnaker` | `spinnaker-sys`, `spinnaker`, `acquisition-hw`, `hwprobe`, `api-server` | Links `libSpinnaker_C`. Acquisition hosts only. |
| `regen-bindings` | `spinnaker-sys` | Regenerates the bindings with bindgen. Needs `source env.sh`. |
| `turbojpeg` | `preview`, `api-server` | libjpeg-turbo for the preview JPEGs. Needs cmake; see below. |
| `test-control` | `api-server` | Test-only HTTP hooks. Never in a release build. |
| `--cfg loom` (a rustc flag, not a feature) | `acquisition-core` | Switches `sync_shim` to loom's model-checked primitives. |

### Running the server

```bash
source env.sh
cargo build --release -p api-server --features link-spinnaker,ffmpeg-nvenc
MCT_PRODUCTION=1 target/release/mct-acq          # port 8000, the cameras of the loaded config
MCT_HW_ALLOWLIST=<serial>,<serial> target/release/mct-acq   # a test: port 8001, only these cameras
```

A build without both features, or a start at which no acquisition backend can
be attached, exits 2 with the reason and never listens. The environment
variables are listed in `crates/api-server/src/backend.rs`.
`POST /api/v1/current_config {"config": "x.yaml"}` configures the cameras.

On a LAN with 20 cameras the SDK takes about 40 s to open and 17 to 39 s to
close, with or without configured cameras; send SIGTERM and wait. The cameras
are released within the first second or so of the close.

On a camera link of MTU 1500, set `MCT_JUMBO_PACKETS=0`: 9000-byte packets are
lost without an error there. One 1 Gb/s link then carries about 2 cameras.

`tests/server_boot.rs` starts this binary: on a scripted rig in
`ci/check.sh`, and on real cameras by hand
(`real_cameras_stream_h264`, ignored by default).

### `env.sh`

`source env.sh` exports what the optional features need. The default build
does not need it.

| Variable | Value |
|----------|-------|
| `LIBCLANG_PATH` | The `libclang` pip wheel, version 14.0.6, installed on first use with `pip install --target` into `~/.cache/mct-rust-acq/` (override with `MCT_TOOLCHAIN_DIR`). The system Python is not modified. `MCT_ENV_NO_BOOTSTRAP=1` forbids the download. |
| `BINDGEN_EXTRA_CLANG_ARGS` | GCC's built-in include directory. The wheel ships no `stddef.h`. |
| `PKG_CONFIG_PATH` | The directory holding `libavcodec.pc` for FFmpeg 4.4, or of the FFmpeg in `MCT_FFMPEG_PREFIX` if set (its library path then goes into `RUSTFLAGS`). |
| `RUSTC_WRAPPER` | `sccache`, if it is installed. It is not installed in the development container. |
| `CARGO_TARGET_DIR` | `/tmp/cargo-target/slot$MCT_CARGO_SLOT` when `MCT_CARGO_SLOT` is 1 to 4; otherwise unchanged. |

### FFmpeg binding

`ffmpeg-next` is pinned to `=7.1.0`, built against the system FFmpeg 4.4.2
(libavcodec 58.134.100). A test in `encoder` checks the linked libavcodec major
version and that `libx265` is present.

The plan asked for the 4.4 line first. `ffmpeg-next` 4.4.0 does build against
this FFmpeg on its own, but it cannot be used in this workspace:

- Its `ffmpeg-sys-next` needs bindgen 0.54, and so `clang-sys` 0.29. Cargo
  allows one `clang-sys` per dependency graph, so it conflicts with the bindgen
  0.70 that `spinnaker-sys` uses for `regen-bindings`.
- bindgen 0.54 fails on libclang 16 and newer, and cargo reports it as code a
  future Rust will reject.

`ffmpeg-next` 7.1.0 detects the FFmpeg version at build time (it supports 3.4 to
7.1), uses bindgen 0.70 and has the API the encoder needs. Only the `codec`,
`format` and `software-scaling` parts are enabled, because the container has no
libavfilter or libavdevice development files.

libclang 14.0.6 is the clang release of Ubuntu 22.04, the container's base.

### Optional dependencies checked here

- `turbojpeg` builds in the development container (cmake is present). nasm is
  not installed, so libjpeg-turbo is built without its SIMD code and will be
  slower than a packaged build. WP42 should measure before relying on it;
  `jpeg-encoder` is the default.
- `stats_alloc` is the counting global allocator for the "no heap allocation on
  the grab path" tests. It is a dev-dependency of `acquisition-core` and
  `encoder`.
- `rtrb` and `serde_yaml` are deliberately absent. `serde` and `serde_json` are
  for fixtures and test tooling only: output bytes come from `pycompat`.

## Conventions for work packages

- Only the integrator (WP99) edits a `Cargo.toml` or `Cargo.lock` after WP00.
  Every dependency a package is expected to need is already declared; ask the
  integrator for anything else.
- Every module already exists as a file. A package fills its own files and
  adds submodules under them; it does not add `pub mod` lines to a `lib.rs`.
- Route modules expose `pub fn router() -> Router<AppState>` and declare the
  full path of each route. `app.rs` merges them.
- The replay tests live in `crates/acquisition-core/tests/replay_{grab,aligner,engine}.rs`.
- Test output goes to a temporary directory or under `/data/rust-acq-test/`.

## Pre-commit check

`make install-hooks` installs the pre-commit hook.

The hook runs `ci/pre_commit_check.sh`, which rejects a staged file over 5 MB,
any path under a `data/` directory, and any `*.mkv`, `*.mp4` or `recordings.db`.
`make precommit` runs the same check by hand, and `make precommit-selftest`
tests the check itself in a scratch repository.
