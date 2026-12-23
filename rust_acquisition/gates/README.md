# Environment gates (WP01)

Hardware-free checks of the encoding environment that the Rust acquisition
backend depends on. Plan: `scratch/2026-12-09_rust_acquisition_plan.md`,
section 11 (WP01 row), sections 5.3, 6.4, 6.5 and 14.3; queue design:
`scratch/2026-12-09_queue_architecture.md`, sections 3.2 and 3.8.

Results are in [`RESULTS.md`](RESULTS.md), rendered from `results/*.json`.

## What each gate answers

| Gate | Script | Question | Needs |
|---|---|---|---|
| G0 | `g0_nvenc_probe.py` | Does `hevc_nvenc` / `h264_nvenc` load and encode on each GPU? | EXT-4 to pass |
| G1 | `g1_nvenc_sessions.py` | NVENC session cap (per GPU or system-wide), fps per preset, placeholder cost, `nvenc_session_budget`. Also `AV_CODEC_CAP_ENCODER_FLUSH`, which needs no NVENC | G0 |
| G1x | `g1x_x265_lane.py` | How many 2048x1536 lanes can libx265 / libx264 encode in real time; placeholder cost c_ph; `encoder.cpu_capacity_fps` | nothing |
| demosaic | `bench_demosaic.py` | Cost of CPU demosaic + CSC per frame on a P-core and an E-core | nothing |
| G3 | `g3_mkv_remux.py` | Does the MKV meet the section 6.4 contract; which MKV -> MP4 remux gives exact CFR timing equal to mp4v's; does rollover keep counts and frame identity | NVENC half needs G0 |
| G4 | `g4_processing_decode.py` | Does the processing image's cv2 read HEVC-in-MP4 exactly (counts, FPS, seeking, identity) | run by a human, see `G4_HANDOFF.md` |

`g2_quality_sweep.py` belongs to WP33 and is not part of this package.

Not built in the first pass (plan section 14.3): G3-SRI (`g3_sri.*`), the DV16
`encfail` case of G3, and the X19 layout emulation of G1x (shared x265 pool on
CPUs 10-15, concurrent demosaic load, emulated NVENC submission). G1x only has a
reference group with lanes restricted to the enc set (`--enc-set`).

## Running

```bash
cd rust_acquisition/gates
./run_all.sh            # every gate that can run now, then RESULTS.md
./run_all.sh --quick    # G0, G1, demosaic and the self-tests only (about 2 minutes)

python3 g0_nvenc_probe.py
python3 g1_nvenc_sessions.py
python3 g1x_x265_lane.py            # about 13 minutes; uses the whole CPU
# optional noise sensitivity (each about 8 minutes); render_results.py picks up results/g1x_noise_*.json
python3 g1x_x265_lane.py --only-group core --only-group capacity --only-group h264 --read-sigma 5 --shot-gain 0.4  --result-name g1x_noise_high
python3 g1x_x265_lane.py --only-group core --only-group capacity --only-group h264 --read-sigma 1 --shot-gain 0.03 --result-name g1x_noise_low
python3 bench_demosaic.py
python3 g3_mkv_remux.py             # about 3 minutes; also writes the G4 kit
python3 g4_processing_decode.py /data/rust-acq-test/g4_kit --report results/g4_local_dryrun.json --label "dev container dry run"
python3 render_results.py

python3 -m pytest tests -q          # self-tests of the gate code (about 90 s)
```

Exit status of every gate: `0` pass or measured, `1` fail, `2` usage error,
`75` blocked on an external dependency (`pending EXT-4`). A pending gate is
not a failure.

After the shepherd has made the EXT-4 container change, rerun
`g0_nvenc_probe.py`, `g1_nvenc_sessions.py` and `g3_mkv_remux.py` (its NVENC
half runs automatically once G0 passes), then `render_results.py`.

## Rules the scripts enforce

- **No hardware, no DataJoint.** `gatelib.enforce_guards()` blocks imports of
  `PySpin`, `simple_pyspin`, `datajoint`, `pose_pipeline` and `multi_camera`,
  and points the DataJoint environment at a closed loopback port (plan
  section 9.0). The gates touch the CPU, the GPU driver (G0/G1 only) and
  temp files. Nothing binds a port.
- **Where files go.** Temp media is written under
  `/data/rust-acq-test/gates-work/` (or `--workdir`, which must be under
  `/data/rust-acq-test` or a temp dir) and deleted when the gate ends. G1x
  holds about 700 MB there while it runs. The only thing kept is the G4 kit in
  `/data/rust-acq-test/g4_kit` (about 45 MB). No media is stored in the repo.
- **Numbers are reproducible, not hand-typed.** Each gate writes
  `results/<gate>.json`; `render_results.py` builds `RESULTS.md` from them.

## Reading G1x numbers

- Lanes are plain concurrent `ffmpeg` processes fed with frames that were
  demosaiced beforehand, each writing a real MKV with the section 6.4 settings
  (`-g 29 -bf 0`, closed GOP). They do not include the per-lane demosaic + CSC
  cost; `bench_demosaic.py` measures that separately.
- Other agents build in this container. Every run records the CPU used by
  other processes ("foreign cores"); runs above `--max-foreign-cores` are
  retried, and runs still above it are flagged as contaminated. A contaminated
  number is a lower bound. For decision-grade numbers run G1x on an idle host.
- The bank is generated (`gatelib.SceneGenerator`): a lab-like scene with
  moving subjects and temporal sensor noise (`var = read^2 + shot_gain x
  signal`). The noise level is an assumption until WP27's bank exists. Use
  `--read-sigma` and `--shot-gain` to test sensitivity.
- The G2-qualified preset comes from WP33. Until then `ultrafast` and a
  provisional `--provisional-preset` (default `superfast`) are measured.

## Files

| File | Purpose |
|---|---|
| `gatelib.py` | Guards, work-directory policy, bank and pixel code, concurrent lane runner, ffprobe / MP4 / Matroska probes |
| `g0_nvenc_probe.py`, `g1_nvenc_sessions.py`, `g1x_x265_lane.py`, `bench_demosaic.py`, `g3_mkv_remux.py` | The gates |
| `g4_processing_decode.py` | Self-contained G4 script (stdlib + cv2 + numpy), also the single definition of the pixel-code decoder |
| `G4_HANDOFF.md` | Instructions for running G4 in the processing image |
| `render_results.py`, `RESULTS.md`, `results/` | Result files and their rendering |
| `run_all.sh` | Runs everything that can run now |
| `tests/` | Self-tests, including stand-ins for `ffmpeg` and `nvidia-smi` that simulate an NVENC session cap so the G1 scan logic is tested before NVENC exists |

The `(serial, frame_id)` pixel code here (64x64 block, 8x8 cells, 2 levels,
CRC-8) is a gate-local provisional definition. WP02's `oracle/pixel_code.py`
is the project's definition once it exists; the gates should then import it.
