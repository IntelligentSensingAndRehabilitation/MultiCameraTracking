# G4 handoff: HEVC-in-MP4 in the PosePipeline processing image

**Who:** James or the shepherd (plan section 12b). **Why it is a handoff:** the
gate must run with the processing environment's own cv2 and FFmpeg, and that
image is not reachable from the development container. Its `pip freeze` has
not been provided either (decision D11).

**What it decides:** whether sessions recorded as `.mkv` (H.265) and remuxed to
`.mp4` by the DJ bridge can be ingested by the unchanged processing code
(`VideoInfo.make`, `verify_frame_count`). Nothing in the first pass waits for
it; it must pass before production cutover (plan section 5.3, D1).

## What you need

1. The kit directory, about 45 MB:
   `/data/rust-acq-test/g4_kit/` on the development host. It holds synthetic
   videos only (rendered scenes with a pixel code, no recordings of people),
   `manifest.json`, and a copy of `g4_processing_decode.py`. To regenerate it:
   `cd rust_acquisition/gates && python3 g3_mkv_remux.py`.
2. The processing environment: the PosePipeline processing image, or a venv
   pinned to its `pip freeze`. Only `cv2` and `numpy` are used.

## Steps

```bash
# 1. Copy the kit to the machine that has the processing image.
rsync -a /data/rust-acq-test/g4_kit/ <processing-host>:/tmp/g4_kit/

# 2. Run the script inside the processing image. Mount only the kit.
#    No network and no DataJoint credentials are needed; pass none.
docker run --rm --network none -v /tmp/g4_kit:/g4_kit <processing-image> \
    python3 /g4_kit/g4_processing_decode.py /g4_kit --label "<image name and digest>"

# 3. Send back /tmp/g4_kit/g4_report.json.
```

The script prints one line per file and ends with `G4 PASS` or `G4 FAIL`.
Exit status: 0 pass, 1 fail, 2 could not run.

To record the result, copy the report to
`rust_acquisition/gates/results/g4.json` and run `python3 render_results.py`;
`RESULTS.md` then shows the processing-image status.

## Safety properties of the script

- It imports only the standard library, `cv2` and `numpy`. It does not import
  `datajoint`, `pose_pipeline` or `multi_camera`, and it refuses to start if
  any of them is already loaded. `--network none` makes that structural.
- It reads the kit directory and writes one file, `g4_report.json`, into it.
- The two functions it re-implements are copies of PosePipeline code at commit
  `79fbc647` (`pose_pipeline/pipeline.py` lines 107-131, the cv2 calls of
  `VideoInfo.make`; `pose_pipeline/utils/video_format.py` lines 114-143,
  `verify_frame_count`). If the processing image has a different PosePipeline
  version, compare those two functions with the copies before trusting the
  result.

## What is checked

For every file in `manifest.json`:

| Check | Meaning |
|---|---|
| `opens` | `cv2.VideoCapture` opens the file |
| `fps_ge_1`, `fps_matches` | `CAP_PROP_FPS` is at least 1 (the `VideoInfo.make` guard) and equals the expected rate within 1e-4 |
| `reported_frames_exact`, `verify_frame_count_exact`, `no_mismatch_warning` | `CAP_PROP_FRAME_COUNT` and `verify_frame_count` both equal the true count, so `VideoInfo.make` does not take its "frame count mismatch" path |
| `width_height` | 2048x1536 (320x240 for the long clip) |
| `decode_loop_count_exact`, `pos_msec_monotonic` | a sequential read returns exactly the expected number of frames with increasing `POS_MSEC` |
| `frame_identity` | the `(serial, frame_id)` code in every decoded frame matches: no dropped, repeated or reordered frame |
| `seek_frame_exact` | after `cap.set(CAP_PROP_POS_FRAMES, k)` the next frame is frame `k` |

Files and their roles:

- `*.hevc.mp4` (required): remuxed H.265, what DataJoint would ingest. Includes
  the 29.08, 30 and 60 fps clips, a 20,000-frame clip, and rollover segments of
  2, 3 and 150 frames.
- `*.mp4v.mp4` (required): the same frames as the Python acquisition writes
  them today. Each HEVC file is also compared with its mp4v twin: cv2 must
  report the same FPS, frame count, width and height for both.
- `*.hevc.mkv` and one-frame segments (informative): reported, not gating.
  DataJoint never sees `.mkv`, and cv2 cannot derive a frame rate from a
  one-frame file.

## If it fails

Send the report. The likely causes and what they mean for the plan:

- `opens` false for HEVC only: the image's cv2/FFmpeg has no HEVC decoder.
  Options are `codec: h264` on the acquisition hosts (plan section 6.4,
  round 4; rerun G3/G4 with H.264) or a processing-image change, which needs
  James's approval.
- Frame counts or FPS differ from the mp4v twin: the remux recipe needs
  another look with that cv2 version; rerun G3 in a venv pinned to the
  processing `pip freeze`.
- `seek_frame_exact` false: frame-index seeking is inexact for HEVC in that
  cv2 build; this affects any downstream code that seeks.

## Local dry run (not the gate)

`results/g4_local_dryrun.json` is the same script run in the development
container. It shows the script and the kit are sound; it says nothing about
the processing image.
