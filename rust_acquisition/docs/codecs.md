# Video encoders: options, requirements, recommended settings

How to choose an encoder for the Rust recorder. The full measurements are in
the [README](../README.md#video-codecs).

## Recommended settings

For 12 cameras at 2048×1536, ~30 fps, at about the quality of today's Python
recorder (OpenCV `mp4v`). Options are for `rs_engine record`.

| Machine | Options | Storage vs Python | Status |
|---|---|---|---|
| NVIDIA RTX, driver ≥ 610 (12 NVENC sessions) | `--encoder nvenc --codec h265 --nvenc-cq 29 --nvenc-session-budget 12` | 0.41–0.47× | **Recommended.** Recorded with 12 real cameras. |
| NVIDIA RTX, older driver (8 sessions) | Update the driver. | – | 8 NVENC + 4 libx264 lanes were reported to drop packets at the camera NIC. |
| Intel Alder Lake iGPU (UHD 770), FFmpeg 7.1 | `--encoder vaapi --codec h265 --vaapi-low-power --vaapi-qp 24` | 0.35× | **Calibrated on live raw Bayer frames**; 12-camera engine soak passes (real-camera frame bank, no camera NIC load). No live camera recording yet. |
| Intel Arrow Lake iGPU, FFmpeg 7.1 | `--encoder vaapi --codec h265 --vaapi-qp 24` | ~0.36× | qp calibrated on Alder Lake; recheck on this GPU. `--vaapi-low-power` not tried here. |
| Any Intel iGPU with the system FFmpeg 4.4 | **not `hevc_vaapi`** | – | 4.4 writes green HEVC on Gen12 GPUs with no error; the probe now refuses it. `h264_vaapi` works. |
| No usable GPU, ≤ 6 cameras | `--encoder cpu --codec h264 --x264-preset veryfast --x264-crf 20` | 0.60× | Expected to fit; not recorded at this setting with 6 cameras. |
| No usable GPU, 12 cameras | `--encoder cpu --codec mp4v --mpeg4-qscale 3` | 0.75× | Real time at ~14 of 24 cores. libx264 `veryfast` CRF 20 lost frames in a 30-minute run. |

**The built-in defaults are not these settings.** `rs_engine` defaults to
`--encoder cpu --codec h265`, NVENC CQ 23, libx265 `ultrafast` CRF 24 and
libx264 `ultrafast` CRF 28.

## Before you change a quality setting

1. **Quality numbers do not carry over between encoders.** NVENC `-cq 29`,
   x264 `-crf 20` and VAAPI `-qp 23` (or `-global_quality`) are different
   scales. They also differ between codecs, presets and hardware generations.
   Match encoders by measured quality, never by the number.
2. **VAAPI qp 24 is calibrated on live raw Bayer frames** (12 cameras × 150
   frames, jc-compute02 UHD 770, 2026-12-13): `hevc_vaapi` qp 24 has SSIM
   0.9667 against Python's 0.9669, with or without `low_power`. qp 23 is at or
   above each camera's own Python SSIM on all 12 cameras, at 0.62× Python's
   size. The earlier qp 23 came from synthetic frames (luma SSIM 0.953). See
   "VAAPI on live raw frames" below.
3. **SSIM and PSNR are only a proxy.** Before fixing final defaults, check that
   2D keypoints and 3D reprojection error from the encoded video agree with
   those from the raw frames or from Python's files.

### Which quality target

| Frames | Python `mp4v` quality | Use |
|---|---|---|
| **Live raw Bayer, demosaiced** (12 cameras × 150 frames) | **SSIM 0.967**, 67.3 MB per camera per minute | **The target for new sweeps** |
| Synthetic, 18 dB gain | luma SSIM 0.953 | The VAAPI benchmark below only |
| Decoded from old `mp4v` files | SSIM 0.980, PSNR ~45 dB | Superseded: the frames had already lost their sensor noise |

SSIM values from different rows cannot be compared: the frames differ, and the
synthetic row is luma only while the others cover all planes.

To sweep an encoder on real frames: record with `rs_engine record --raw-tap 150`,
then run `tools/quality_live.py RAW_TAP_DIR WORK_DIR` and
`tools/quality_live_table.py`. For VAAPI put FFmpeg 7.1 first on `PATH` and
`LD_LIBRARY_PATH`, set `FAMILIES=vaapi` and optionally `VAAPI_QPS=22,23,24`.

## Selecting an encoder

| `--encoder` | What it does |
|---|---|
| `nvenc` | NVIDIA hardware. Refuses to start if it is unavailable. |
| `vaapi` | Every lane on an Intel GPU. Encodes a test frame at startup and refuses if that fails. Never falls back to the CPU. |
| `cpu` | libx265, libx264 or FFmpeg's `mpeg4`, depending on `--codec`. |
| `auto` | NVENC up to the session budget, the remaining lanes on the CPU. **Never selects `vaapi`.** |

| `--codec` | `nvenc` | `vaapi` | `cpu` |
|---|---|---|---|
| `h265` | `hevc_nvenc` | `hevc_vaapi` | libx265 |
| `h264` | `h264_nvenc` | `h264_vaapi` | libx264 |
| `mp4v` | – | – | `mpeg4` |

| Encoder | Quality | Speed and device |
|---|---|---|
| NVENC | `--nvenc-cq` 0–51 | `--nvenc-preset` p1–p7, `--nvenc-session-budget` (default 7) |
| VAAPI | `--vaapi-qp` 1–51 (default 24) | `--vaapi-low-power` (VDEnc), `--vaapi-device` (default `/dev/dri/renderD128`) |
| libx265 | `--x265-crf` | `--x265-preset`, `--x265-params` |
| libx264 | `--x264-crf` | `--x264-preset` |
| `mpeg4` | `--mpeg4-qscale` 1–31 | – |

Lower is better quality and larger files for every quality option. The codec is
the same for all cameras of a rig.

Only `rs_engine` can select an encoder today. The API server's hardware backend
is not implemented yet, and its planned per-host config refuses `vaapi`.

The recorder checks at configure time that the host can encode the rig with a
1.3× margin. The CPU figures behind that check are for the fastest presets, so
it does **not** catch a slower `--x264-preset` or `--x265-preset`.

## Requirements

| | NVIDIA RTX | Intel Arrow Lake | Intel Alder Lake |
|---|---|---|---|
| FFmpeg | system 4.4 | **7.1** for `hevc_vaapi`; 4.4 is enough for `h264_vaapi` | system 4.4 (untested) |
| Driver | NVIDIA ≥ 610 for 12 sessions (8 on 580) | Intel iHD 25.2.4 tested; Ubuntu 22.04's 22.3.1 does not know the GPU | Ubuntu 22.04's iHD (untested) |
| Container | `video` driver capability | `/dev/dri/renderD128` | `/dev/dri/renderD128` |

The normal build uses the system FFmpeg:

```bash
cd rust_acquisition && source env.sh
cargo build --release -p acquisition-hw --features link-spinnaker,ffmpeg-nvenc
```

On Arrow Lake, build against a separate FFmpeg 7.1, which leaves the system one
alone:

```bash
export MCT_FFMPEG_PREFIX=/opt/ffmpeg-7.1 CARGO_TARGET_DIR=$PWD/target/vaapi
source env.sh
cargo build --release -p acquisition-hw --features link-spinnaker,ffmpeg-nvenc
```

The README has the [driver and FFmpeg install steps](../README.md#intel-vaapi-hosts-2026-12-12).
Check the driver with `vainfo --display drm --device /dev/dri/renderD128`.

The camera NIC also needs its RX ring at the maximum, and hosts that encode on
a GPU need `intel_iommu=on iommu=pt`. See the README's
[host settings](../README.md#real-camera-profile-2026-12-10).

## Measurements

The two tables use different hosts, frames and quality references. **Do not
compare rows across them.**

### Real cameras: i9-12900K, two RTX 3090s

Live recordings of 12 cameras, 2048×1536 at 29.1 fps, about 34 s each unless
noted. Size is from the quality-matched sweep on live raw frames.

| Encoder | Setting | MB per camera per minute | vs Python | Cores (of 24) | 12 cameras in real time |
|---|---|---|---|---|---|
| Python OpenCV `mp4v` | – | 67.3 | 1.00 | 13.6 | yes |
| NVENC H.265 p3 | CQ 29 | 27.8 (31.6 in the recording) | 0.41 (0.47) | 7.8 | yes |
| NVENC H.264 p3 | CQ 27–28 | 34.4 (47.6 in the recording) | 0.51 (0.71) | 7.9 | yes |
| libx264 `veryfast` | CRF 20 | 40.1 | 0.60 | 23.6 | **no**: 118 frames lost in 30 min |
| Rust `mp4v` | qscale 3 | 50.4 | 0.75 | 14.2 | yes |
| libx264 `ultrafast` | CRF 21 | 81.2 | 1.21 | 13.0 | yes, but larger than Python |
| libx265 `veryfast` | CRF 21–22 | 21.6 | 0.32 | all | **no**, not even 6 cameras |

At these settings 12 cameras use 34 % (H.265) or 50 % (H.264) of the busier
GPU's encoder. Encoder memory was not measured on this host.

### Synthetic frames: Core Ultra 9 285 (Arrow Lake), no discrete GPU

12 streams, one FFmpeg 7.1.6 process each, matched at luma SSIM 0.953 (within
0.003). *Max fps* is per stream with no pacing. No cameras and no network load.

| Encoder | Max fps, 1080p / 2048×1536 | Cores at 30 fps | RAM (GB) at 30 fps | Mb/s per stream |
|---|---|---|---|---|
| **`hevc_vaapi` qp 23** | 101 / 67 | 1.2 / 1.6 | 2.2 / 3.0 | 4.4 / 6.5 |
| libx264 `superfast` CRF 24 | 82 / 55 | 5.8 / 9.5 | 8.9 / 12.8 | 8.2 / 12.7 |
| libx264 `veryfast` CRF 21.5 | 71 / 43 | 6.9 / 13.7 | 9.6 / 14.0 | 5.3 / 12.5 |
| libx265 `ultrafast` CRF 16.5 | 23 / 15 | not real time | – | 6.5 / 9.6 |
| libx265 `superfast` CRF 16.5 | 14 / 9.5 | not real time | – | 6.6 / 9.9 |

These figures are for encoding only. The whole recorder, with 12 synthetic
cameras on `hevc_vaapi` for 10 minutes, used 3.7 cores and 11.9 GB and dropped
no frames. Its lanes sustain about 800 fps in total at 2048×1536, which is 20
cameras with the 1.3× margin.

### VAAPI on live raw frames: i9-12900K UHD 770 (Alder Lake), FFmpeg 7.1

2026-12-13, iHD 22.3.1 (stock Ubuntu 22.04), FFmpeg 7.1 in `/opt/ffmpeg-7.1`.
Quality: the 12-camera × 150-frame raw tap of 2026-12-11 (static scene, no
person), each encoded by the FFmpeg CLI with the recorder's options (CQP, no
B-frames, GOP 30) and scored against the engine's own demosaic. Sizes are from
a static scene and will be larger with movement. The Rust lane writes files
within 6 % of the CLI's size at the same qp (SSIM within 0.001).

| `hevc_vaapi` | SSIM mean | worst camera | cameras ≥ their Python SSIM | PSNR (dB) | MB/cam/min | vs Python |
|---|---|---|---|---|---|---|
| Python `mp4v` | 0.9669 | 0.9546 | – | 43.97 | 67.3 | 1.00 |
| qp 22 | 0.9702 | 0.9611 | 12/12 | 44.54 | 71.6 | 1.06 |
| qp 23 | 0.9682 | 0.9574 | 12/12 | 44.22 | 42.4 | 0.63 |
| **qp 24** | **0.9667** | 0.9543 | 1/12 | 43.96 | **24.4** | **0.36** |
| qp 25 | 0.9655 | 0.9520 | 0/12 | 43.73 | 15.0 | 0.22 |
| qp 24, `low_power` | 0.9666 | 0.9545 | 1/12 | 43.88 | 23.6 | 0.35 |
| `h264_vaapi` qp 22 | 0.9678 | 0.9565 | 12/12 | 44.10 | 52.9 | 0.79 |
| `h264_vaapi` qp 23 | 0.9663 | 0.9534 | 0/12 | 43.85 | 29.1 | 0.43 |

At Python's mean SSIM (interpolated): `hevc_vaapi` qp 23.9 (0.39×),
`h264_vaapi` qp 22.6 (0.55×), with `low_power` qp 23.8 and 21.8. Size falls
steeply between qp 22 and 26 on this static content, where the encoder stops
coding sensor noise in predicted frames; that is also where SSIM crosses
Python's.

Throughput through the recorder's lanes (`topology_bench capacity`, bank of
64 real raw frames of one camera, qp 24, unpaced, total over all lanes):

| Path | 2048×1536, 8 / 12 lanes (fps) | 1920×1080, 8 / 12 lanes (fps) | Cores |
|---|---|---|---|
| `hevc_vaapi` default (EncSlice) | 174 / 174 | 237 / 237 | 1.2–1.5 |
| `hevc_vaapi --vaapi-low-power` (VDEnc) | 745 / 733 | 1120 / 1107 | 4.3–5.6 |
| `h264_vaapi` default | 510 / 509 | 715 / 714 | 2.2–2.6 |
| `h264_vaapi --vaapi-low-power` | 654 / 656 | 999 / 994 | 3.0 |

12 cameras at 29.08 fps need 349 fps (454 with the 1.3× margin). **Without
`--vaapi-low-power`, `hevc_vaapi` on the UHD 770 carries only 4–5 cameras.**
The capacity check's VAAPI figure (800 fps, measured on Arrow Lake) overstates
the default path here by 4.6×.

Whole engine at camera rate (`topology_bench soak`, 5 min, same frame bank,
`hevc_vaapi --vaapi-low-power` qp 24; no camera NIC traffic):

| Cameras | Resolution | Frames | Drops / gaps | Lane lag p99 | Cores | RSS | Mb/s per camera | Result |
|---|---|---|---|---|---|---|---|---|
| 12 | 2048×1536 | 104,988 | 0 / 0 | 0.034 s | 5.4 | 15.1 GB | 2.1 | PASS |
| 8 | 2048×1536 | 69,992 | 0 / 0 | 0.034 s | 2.9 | 10.1 GB | 2.1 | PASS |
| 12 | 1920×1080 | 104,748 | 0 / 0 | 0.034 s | 3.7 | 10.4 GB | 1.6 | PASS |
| 8 | 1920×1080 | 70,024 | 0 / 0 | 0.034 s | 2.0 | 7.0 GB | 1.6 | PASS |
| 12, default path | 2048×1536 | 15,188 in 2 min | 26,968 pool drops | 14.5 s | 0.9 | 15.3 GB | – | **FAIL** |

The bank loops 64 frames, so its bitrate is below a real recording's. RSS is
mostly the engine's frame buffers.

**FFmpeg 4.4 and `hevc_vaapi` on Gen12.** With the system FFmpeg 4.4 the UHD 770
encodes HEVC without any error, but every frame decodes as green apart from the
first 32×32 CTU (SSIM ~0.01), both from the CLI and from the recorder's lanes;
`low_power=1` fails outright. The one-frame startup probe passed. The probe now
refuses `hevc_vaapi` below libavcodec 60 (`MCT_VAAPI_ALLOW_OLD_FFMPEG=1`
overrides it on a GPU verified by decoding). `h264_vaapi` is correct on 4.4.

