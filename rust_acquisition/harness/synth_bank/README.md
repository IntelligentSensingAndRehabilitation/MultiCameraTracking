# SynthSpin frame bank

Tools and results for the frame bank that `SynthSpin`
(`crates/acquisition-core/src/synth.rs`, plan WP27, QA §6.3) delivers.

The bank itself is **not in the tree**. It is generated in memory when a
synthetic rig is built (`SynthBank::generate(&BankSpec::default())`, about half
a second, about 100 MB) and is deterministic: the default bank has SHA-256
`43e637e996279eedab38959dfddab21543f106295c823c51ea1f4ea83665c062` on this host.

## What the bank is

32 frames of 2048 x 1536 `BayerRG8`:

- a rendered room scene (textured wall and floor, posters, a checkerboard
  panel, a ceiling light that clips, lens vignetting) with a walking figure
  and a ball whose motion is periodic over the bank, so the loop has no scene
  cut;
- sampled through an RGGB colour filter array from a band-limited colour
  image, so it is demosaic-consistent (the production demosaic gives the
  colour scene back with a residual of about 0.45 DN mean, 1.2 DN RMS);
- with temporally independent Poisson-Gaussian sensor noise per photosite,
  `variance = K * signal + (K * read_noise)^2` with
  `K = 255 / full_well * 10^(gain_dB / 20)`.

Each delivered frame carries the §6.5 pixel code of its `(serial, frame_id)`
in the top-left 64 x 64 block; cameras show the bank at different phases.

## Provisional status

No consented calibration recording is available (owner decisions D7/D11 are
open). The bank is therefore a **rendered scene plus modelled noise**, and the
noise parameters are assumptions, not measurements: a nominal full well of
10 700 e- and read noise of 2.3 e- for a 3.45 um global-shutter sensor, at an
assumed auto-gain level of 18 dB. Every throughput or bitrate figure obtained
on this bank is provisional until either

- a bank derived from a real recording replaces it
  (`SynthBank::from_raw_file` / `SynthBank::from_frames` take recorded
  `BayerRG8` frames), or
- the G2 comparison below shows it within 2x of the G2 corpus bitrate.

## Bitrate report

`report_bitrate.py` exports the frames one synthetic camera delivers, encodes
them with the ffmpeg CLI under the recorder's encoder contract (yuv420p,
`g = round(fps)`, no B-frames, closed GOP) and writes `bitrate_report.json`.
Raw frames go to a temporary directory and are deleted after each encode.

```bash
python3 rust_acquisition/harness/synth_bank/report_bitrate.py
# after G2 (WP33):
python3 rust_acquisition/harness/synth_bank/report_bitrate.py \
    --g2-preset <preset> --g2-crf <crf> --g2-corpus-kbps <G2 corpus bitrate>
```

With the G2 arguments the tool prints the ratio and exits 1 when the bank and
the corpus differ by more than 2x, which makes S12 invalid (Q42).

### Results (this host, ffmpeg 4.4.2, 87 frames = 3 GOPs at 29.08 fps)

| Bank variant | x265 `ultrafast` crf 24 | x264 `ultrafast` crf 28 |
|---|---|---|
| gain 12 dB | 439 kb/s (1.9 kB/frame) | 648 kb/s (2.8 kB/frame) |
| **gain 18 dB (default)** | **526 kb/s (2.3 kB/frame)** | **698 kb/s (3.0 kB/frame)** |
| gain 24 dB | 1075 kb/s (4.6 kB/frame) | 1123 kb/s (4.8 kB/frame) |
| noise-free | 446 kb/s (1.9 kB/frame) | 1189 kb/s (5.1 kB/frame) |

- **G2-preset bitrate and the 2x check: pending WP33.** G2 has not yet fixed
  its preset or measured its corpus, so only `ultrafast` is reported.
- At crf 24 the x265 bitrate is set by the scene up to about 18 dB; the noise
  dominates only above that. The assumed gain therefore matters: a rig that
  settles at 24 dB would double the bitrate.
- For orientation only (not the G2 comparison): plan §6.4 measured 169 kb/s
  (x265 `ultrafast` crf 24) and 721 kb/s (x264 `ultrafast` crf 28) on 150
  frames re-encoded from a production mp4v recording, i.e. on frames whose
  sensor noise mp4v had already removed.
- The demosaic here is ffmpeg's swscale, not the recorder's; WP33 measures
  through the real lane.

## Full-rate check

```bash
cd rust_acquisition
cargo test --release -p acquisition-core --lib \
    synth::tests::full_rate_twelve_cameras_cost_less_than_0_3_core \
    -- --ignored --exact --nocapture
```

runs 12 cameras at 29.08 fps for 10 s (`SYNTH_FULL_RATE_SECONDS`) with
`StreamBufferCount` 10, reading and checking every delivered byte, and asserts
under 0.3 core in total, no discarded frame while the consumers keep up, and
the expected discards when one consumer stalls for a second.

## Not built in this pass

The `recvmmsg` loopback receive stand-ins (`harness/recv_standin.rs`) and the
DES harness (`harness/des/`) are deferred (plan §14.3).
