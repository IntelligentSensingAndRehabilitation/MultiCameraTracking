"""video_equiv: the frame-count model (incl. the queue-pass extensions), the MKV
contract, fidelity, Mono and the bit-exact BGR stage.

The Rust encoder does not exist yet; ``encode_mkv`` (conftest) stands in for it
with ffmpeg + libx265, so these tests exercise the checker's MKV paths. NVENC is
not used (pending EXT-4).
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
import pytest

from equiv import video_equiv
from equiv.common import Report
from equiv.selftest import scenario
from equiv.video_equiv import LaneAccount, apply_frame_count_model

from .conftest import encode_mkv

S0, S1 = scenario.SERIALS


def bgr(feed_item):
    raw = feed_item[0]
    if raw is None:
        return np.zeros((scenario.HEIGHT, scenario.WIDTH, 3), np.uint8)
    return cv2.cvtColor(raw, cv2.COLOR_BAYER_RG2RGB)


@pytest.fixture()
def mkv_trial(runs, tmp_path):
    """Run ``a``'s roll trial with the videos re-made as MKV/H.265 ("Rust" side)."""
    a = runs[0]
    d = tmp_path / "sidecars"
    d.mkdir()
    sidecars = []
    for src in a.sidecars("roll"):
        (d / src.name).write_bytes(src.read_bytes())
        sidecars.append(d / src.name)
    feeds = a.feeds["roll"]
    for s in scenario.SERIALS:
        for seg, side in enumerate(sidecars):
            items = feeds[s][seg * scenario.SEG_LEN:(seg + 1) * scenario.SEG_LEN]
            encode_mkv([bgr(i) for i in items], d / f"{side.stem}.{s}.mkv")
    return sidecars, feeds


def opts(feeds=None, **kw):
    base = dict(ext="mkv", codec="h265", fps={"*": scenario.FPS}, size=(scenario.WIDTH, scenario.HEIGHT),
                pixel_codes=True)
    if feeds is not None:
        base["expect_seq"] = {s: [fid for _, fid, _ in f] for s, f in feeds.items()}
    base.update(kw)
    return video_equiv.CheckOptions(**base)


# --------------------------------------------------------------------------- pure parts


@pytest.mark.parametrize("fps,want", [(29.08, Fraction(727, 25)), (30.0, Fraction(30)), (60.0, Fraction(60)),
                                       (29.97, Fraction(2997, 100)), (29.079999923706055, Fraction(727, 25))])
def test_opencv_fps_rational(fps, want):
    assert video_equiv.opencv_fps_rational(fps) == want


def test_cv2_writer_uses_that_rational(runs):
    """The model of cv2's rational is checked against what O's writer produced."""
    video = next((runs[0].roll / "sidecars").glob("*.mp4"))
    assert Fraction(video_equiv.ffprobe(video)["stream"]["r_frame_rate"]) == Fraction(727, 25)


@pytest.mark.parametrize("text,want", [
    ("12", {"value": 12}),
    ('{"first_unencoded_frame": 8, "reason": "encoder_error"}', {"first_unencoded_frame": 8, "reason": "encoder_error"}),
    ("first_shed_frame=40,reason=structurally_slow", {"first_shed_frame": 40, "reason": "structurally_slow"}),
    ("frames_missing=3", {"frames_missing": 3}),
])
def test_parse_tag_value(text, want):
    assert video_equiv.parse_tag_value(text) == want


def model(**kw):
    report = Report("t")
    apply_frame_count_model(LaneAccount("cam", **kw), report)
    return report


def test_model_clean_and_k1_fixed():
    # K1 fixed in O: decoded == total_acquired, not rows - 1.
    assert model(total_acquired=1000, decoded_per_file=[("a", 1000)]).ok
    assert not model(total_acquired=1000, decoded_per_file=[("a", 999)]).ok
    assert model(total_acquired=1000, decoded_per_file=[("a", 400), ("b", 600)]).ok


def test_model_file_exists_iff_frames():
    assert model(total_acquired=1, decoded_per_file=[("a", 1)]).ok          # one-frame camera
    assert model(total_acquired=0, decoded_per_file=[]).ok                  # zero-frame camera: no file
    assert not model(total_acquired=0, decoded_per_file=[("a", 0)]).ok
    assert not model(total_acquired=5, decoded_per_file=[]).ok
    assert not model(total_acquired=None, decoded_per_file=[("a", 5)]).ok


def test_model_bad_frame_after_image_put():
    assert model(total_acquired=10, extra_after_put=1, decoded_per_file=[("a", 11)]).ok
    assert not model(total_acquired=10, extra_after_put=1, decoded_per_file=[("a", 10)]).ok


def test_model_failed_lane_is_reported_not_mismatched():
    r = model(total_acquired=100, sink_dropped=60, decoded_per_file=[("a", 40)],
              lane_failed={"first_unencoded_frame": 40, "reason": "encoder_error"})
    assert r.ok
    assert any("lane failed at frame 40" in f.message for f in r.findings)
    r = model(total_acquired=100, sink_dropped=60, decoded_per_file=[("a", 40)],
              lane_failed={"first_shed_frame": 40, "reason": "structurally_slow"})
    assert r.ok and any("lane shed at frame 40" in f.message for f in r.findings)
    # The counts must still agree: a failed lane does not excuse an unexplained loss.
    assert not model(total_acquired=100, sink_dropped=60, decoded_per_file=[("a", 39)],
                     lane_failed={"first_unencoded_frame": 40, "reason": "encoder_error"}).ok
    # Everything dropped: no file is expected.
    assert model(total_acquired=7, sink_dropped=7, decoded_per_file=[],
                 lane_failed={"first_unencoded_frame": 0, "reason": "io_error"}).ok


def test_model_truncated_and_encfail_union_and_recorder_drops():
    r = model(total_acquired=100, frames_missing=12, decoded_per_file=[("a", 88)])
    assert r.ok and any("truncated" in f.message for f in r.findings)
    assert model(total_acquired=100, decoded_per_file=[("a.mkv", 30), ("a.encfail1.mkv", 70)]).ok
    r = model(total_acquired=100, recorder_drops="500-504", decoded_per_file=[("a", 100)])
    assert r.ok and any("refusals" in f.message for f in r.findings)
    assert not model(total_acquired=10, sink_dropped=11, decoded_per_file=[]).ok
    assert not model(total_acquired=10, sink_dropped=-1, decoded_per_file=[("a", 11)]).ok


# --------------------------------------------------------------------------- MKV trial


def test_mkv_trial_passes(mkv_trial):
    sidecars, feeds = mkv_trial
    report = video_equiv.check_trial(sidecars, opts(feeds))
    assert report.ok, report.render()
    assert {"ffprobe", "mct_tags", "frame_count_model", "downstream_emulation", "pixel_code"} <= set(report.checked)


def test_mkv_h264_codec_flag(mkv_trial, tmp_path):
    sidecars, feeds = mkv_trial
    for s in scenario.SERIALS:
        for seg, side in enumerate(sidecars):
            items = feeds[s][seg * scenario.SEG_LEN:(seg + 1) * scenario.SEG_LEN]
            encode_mkv([bgr(i) for i in items], side.with_name(f"{side.stem}.{s}.mkv"), encoder="libx264")
    assert video_equiv.check_trial(sidecars, opts(feeds, codec="h264")).ok
    report = video_equiv.check_trial(sidecars, opts(feeds))  # default h265
    assert {"ffprobe", "mct_tags"} <= set(report.failed_rules())


def _reencode(sidecars, feeds, serial, seg, frames=None, **kw):
    side = sidecars[seg]
    items = feeds[serial][seg * scenario.SEG_LEN:(seg + 1) * scenario.SEG_LEN]
    frames = frames if frames is not None else [bgr(i) for i in items]
    return encode_mkv(frames, side.with_name(f"{side.stem}.{serial}.mkv"), **kw)


def test_mkv_wrong_rate_tags_and_bframes(mkv_trial):
    sidecars, feeds = mkv_trial
    _reencode(sidecars, feeds, S0, 0, fps=30.0)
    report = video_equiv.check_trial(sidecars, opts(feeds))
    assert "ffprobe" in report.failed_rules() and "mct_tags" in report.failed_rules()

    _reencode(sidecars, feeds, S0, 0)
    assert video_equiv.check_trial(sidecars, opts(feeds)).ok
    # Without tags: fails unless tags are not required.
    path = _reencode(sidecars, feeds, S0, 0)
    import subprocess
    stripped = path.with_suffix(".tmp.mkv")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(path), "-c", "copy", "-map_metadata", "-1",
                    str(stripped)], check=True)
    stripped.replace(path)
    assert video_equiv.check_trial(sidecars, opts(feeds)).failed_rules() == ["mct_tags"]
    assert video_equiv.check_trial(sidecars, opts(feeds, require_tags=False)).ok


def test_mkv_resolution(mkv_trial):
    sidecars, feeds = mkv_trial
    report = video_equiv.check_trial(sidecars, opts(feeds, size=(2048, 1536)))
    assert report.failed_rules() == ["ffprobe"]


def test_mkv_missing_and_extra_frames(mkv_trial):
    sidecars, feeds = mkv_trial
    items = [bgr(i) for i in feeds[S0][: scenario.SEG_LEN]]
    _reencode(sidecars, feeds, S0, 0, frames=items[:-1])
    report = video_equiv.check_trial(sidecars, opts(feeds))
    assert "frame_count_model" in report.failed_rules()
    sidecars[0].with_name(f"{sidecars[0].stem}.{S0}.mkv").unlink()
    assert "frame_count_model" in video_equiv.check_trial(sidecars, opts(feeds)).failed_rules()


def test_mkv_failed_lane_tags(mkv_trial):
    """Queue pass: MCT_SINK_DROPPED / MCT_LANE_FAILED turn a short file into a
    reported lane failure; without them the same files are a mismatch."""
    sidecars, feeds = mkv_trial
    seg1 = [bgr(i) for i in feeds[S0][scenario.SEG_LEN:]]
    second = sidecars[1].with_name(f"{sidecars[1].stem}.{S0}.mkv")

    encode_mkv(seg1[:2], second)
    plain = video_equiv.check_trial(sidecars, opts())
    assert "frame_count_model" in plain.failed_rules()

    encode_mkv(seg1[:2], second, tags={
        "MCT_SINK_DROPPED": "4", "MCT_LANE_FAILED": json.dumps({"first_unencoded_frame": 8, "reason": "encoder_error"})})
    report = video_equiv.check_trial(sidecars, opts())
    assert report.ok, report.render()
    assert any("lane failed at frame 8" in f.message for f in report.findings)

    encode_mkv(seg1[:2], second, tags={
        "MCT_SINK_DROPPED": "4", "MCT_LANE_FAILED": "first_shed_frame=8,reason=structurally_slow",
        "MCT_RECORDER_DROPS": "1500-1504"})
    report = video_equiv.check_trial(sidecars, opts())
    assert report.ok and any("lane shed at frame 8" in f.message for f in report.findings)
    assert any("refusals" in f.message for f in report.findings)

    # A tag that understates the loss is still a mismatch.
    encode_mkv(seg1[:2], second, tags={"MCT_SINK_DROPPED": "3", "MCT_LANE_FAILED": "reason=encoder_error"})
    assert "frame_count_model" in video_equiv.check_trial(sidecars, opts()).failed_rules()


def test_mkv_truncated_tag_and_run_log(mkv_trial, tmp_path):
    sidecars, feeds = mkv_trial
    seg1 = [bgr(i) for i in feeds[S1][scenario.SEG_LEN:]]
    second = sidecars[1].with_name(f"{sidecars[1].stem}.{S1}.mkv")
    encode_mkv(seg1[:5], second, tags={"MCT_TRUNCATED": '{"frames_missing": 1}'})
    report = video_equiv.check_trial(sidecars, opts())
    assert report.ok and any("truncated" in f.message for f in report.findings)

    # The run log is authoritative over tags.
    encode_mkv(seg1[:5], second)
    log = tmp_path / "run.log"
    log.write_text("starting trial\n" + json.dumps({"serial": S1, "frames_missing": 1}) + "\n")
    assert video_equiv.check_trial(sidecars, opts(run_log=log)).ok
    log.write_text(json.dumps({"serial": S1, "sink_dropped": 1,
                               "lane_failed": {"first_unencoded_frame": 11, "reason": "io_error"}}) + "\n")
    report = video_equiv.check_trial(sidecars, opts(run_log=log))
    assert report.ok and any("lane failed at frame 11" in f.message for f in report.findings)


def test_mkv_encfail_union(mkv_trial):
    """DV16 extension point: the model holds over the union of a camera's files."""
    sidecars, feeds = mkv_trial
    seg0 = [bgr(i) for i in feeds[S0][: scenario.SEG_LEN]]
    primary = sidecars[0].with_name(f"{sidecars[0].stem}.{S0}.mkv")
    encode_mkv(seg0[:4], primary)
    assert "frame_count_model" in video_equiv.check_trial(sidecars, opts()).failed_rules()
    encode_mkv(seg0[4:], primary.with_name(f"{sidecars[0].stem}.{S0}.encfail1.mkv"))
    report = video_equiv.check_trial(sidecars, opts(feeds))
    assert report.ok, report.render()
    found = video_equiv.find_videos(Path(str(sidecars[0])[:-5]), scenario.SERIALS, "mkv")
    assert [(p.name.split(".")[-2], n) for p, n in found[S0]] == [(S0, None), ("encfail1", 1)]


def test_trace_lane_puts(mkv_trial, tmp_path):
    """bad_frames after the image put: one more written frame than total_acquired,
    known only from the trace's lane_put events."""
    sidecars, feeds = mkv_trial
    seg1 = [bgr(i) for i in feeds[S0][scenario.SEG_LEN:]]
    extra = cv2.cvtColor(scenario.raw_frame(S0, feeds[S0][-1][1] + 1), cv2.COLOR_BAYER_RG2RGB)
    encode_mkv(seg1 + [extra], sidecars[1].with_name(f"{sidecars[1].stem}.{S0}.mkv"))
    assert "frame_count_model" in video_equiv.check_trial(sidecars, opts()).failed_rules()

    events = []
    for s in scenario.SERIALS:
        n1 = scenario.SEG_LEN + (1 if s == S0 else 0)
        events += [{"kind": "lane_put", "serial": s, "placeholder": False, "seg": 0}] * scenario.SEG_LEN
        events += [{"kind": "lane_put", "serial": s, "placeholder": False, "seg": 1}] * n1
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"schema": "mct-acq-trace", "events": events}))
    report = video_equiv.check_trial(sidecars, opts(trace=trace))
    assert report.ok, report.render()
    assert "segment_counts" in report.checked

    # A frame written to the wrong segment keeps the total but breaks the per-segment counts.
    seg0 = [bgr(i) for i in feeds[S1][: scenario.SEG_LEN]]
    seg1b = [bgr(i) for i in feeds[S1][scenario.SEG_LEN:]]
    encode_mkv(seg0 + seg1b[:1], sidecars[0].with_name(f"{sidecars[0].stem}.{S1}.mkv"))
    encode_mkv(seg1b[1:], sidecars[1].with_name(f"{sidecars[1].stem}.{S1}.mkv"))
    report = video_equiv.check_trial(sidecars, opts(trace=trace))
    assert {"segment_counts", "pixel_code"} <= set(report.failed_rules()), report.render()


def test_pixel_code_rules(mkv_trial):
    sidecars, feeds = mkv_trial
    # Wrong camera's frames in this camera's file.
    other = [bgr(i) for i in feeds[S0][: scenario.SEG_LEN]]
    _reencode(sidecars, feeds, S1, 0, frames=other)
    report = video_equiv.check_trial(sidecars, opts(feeds))
    assert report.failed_rules() == ["pixel_code"]
    assert any("serial tag" in f.message for f in report.failures)


def test_placeholder_must_be_black(mkv_trial):
    sidecars, feeds = mkv_trial
    frames = [bgr(i) for i in feeds[S1][: scenario.SEG_LEN]]
    frames[scenario.SKIP_AT] = np.full_like(frames[0], 90)  # grey instead of black, and no code
    _reencode(sidecars, feeds, S1, 0, frames=frames)
    report = video_equiv.check_trial(sidecars, opts(feeds))
    assert report.failed_rules() == ["pixel_code"]


def test_inter_coded_placeholder_is_detected(tmp_path):
    """A placeholder encoded as an ordinary P-frame at a practical quality can keep
    residue from the previous frame (content-dependent); the "max pixel <= 3" rule
    catches it, and an intra-coded placeholder passes."""
    frames = [cv2.cvtColor(scenario.raw_frame(S0, 100 + i), cv2.COLOR_BAYER_RG2RGB) for i in range(6)]
    frames[3] = np.zeros_like(frames[0])
    np.save(tmp_path / "ref.npy", np.stack(frames))
    inter = encode_mkv(frames, tmp_path / "inter.mkv", crf=24, idr_black=False)
    report = video_equiv.check_fidelity(inter, tmp_path / "ref.npy")
    assert "placeholder_black" in report.failed_rules(), report.render()
    intra = encode_mkv(frames, tmp_path / "intra.mkv", crf=24, idr_black=True)
    assert "placeholder_black" not in video_equiv.check_fidelity(intra, tmp_path / "ref.npy").failed_rules()


def test_downstream_emulation_counts(runs):
    """VideoInfo.make + verify_frame_count on O's own mp4: N frames, monotonic POS_MSEC."""
    video = sorted((runs[0].roll / "sidecars").glob("*.mp4"))[0]
    report = Report("t")
    n, _ = video_equiv.downstream_emulation(video, scenario.SEG_LEN, Fraction(727, 25), report)
    assert n == scenario.SEG_LEN and report.ok, report.render()
    report = Report("t")
    video_equiv.downstream_emulation(video, scenario.SEG_LEN + 1, Fraction(30), report)
    assert len(report.failures) >= 2  # wrong count and wrong fps


# --------------------------------------------------------------------------- bgr stage


@pytest.mark.parametrize("fmt", ["BayerRG8", "BayerBG8", "Mono8"])
def test_bgr_stage(tmp_path, fmt):
    rng = np.random.default_rng(5)
    raw = rng.integers(0, 256, (3, 32, 48), dtype=np.uint8)
    np.save(tmp_path / "raw.npy", raw)
    good = np.stack([video_equiv.reference_bgr(f, fmt) for f in raw])
    good.tofile(tmp_path / "dump.bin")
    assert video_equiv.check_bgr(tmp_path / "dump.bin", tmp_path / "raw.npy", fmt).ok
    bad = good.copy()
    bad[1, 7, 9] ^= 1  # a single bit
    np.save(tmp_path / "dump.npy", bad)
    report = video_equiv.check_bgr(tmp_path / "dump.npy", tmp_path / "raw.npy", fmt)
    assert report.failed_rules() == ["bgr_bit_exact"] and "(1, 7, 9" in report.failures[0].message
    if fmt != "Mono8":
        # The channel order matters: RGB-ordered output is not what Python feeds the encoder.
        np.save(tmp_path / "dump.npy", good[..., ::-1])
        assert not video_equiv.check_bgr(tmp_path / "dump.npy", tmp_path / "raw.npy", fmt).ok


# --------------------------------------------------------------------------- fidelity


def _natural_frames(n=6, h=128, w=160, seed=3):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    frames = []
    for k in range(n):
        f = np.stack([60 + 80 * np.sin((x + 9 * k) / 23.0) + 0 * y, 110 + 70 * np.cos((y - 5 * k) / 17.0) + 0 * x,
                      128 + 60 * np.sin((x + y + 11 * k) / 31.0)], axis=2)
        f[20:60, 20 + 12 * k:60 + 12 * k] = (30, 40, 220)  # a moving red (BGR) patch
        frames.append(np.clip(f + rng.normal(0, 1.5, f.shape), 0, 255).astype(np.uint8))
    return frames


def _mp4v(frames, path, color=True):
    h, w = frames[0].shape[:2]
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), scenario.FPS, (w, h), isColor=color)
    for f in frames:
        wr.write(f)
    wr.release()
    return path


def test_fidelity_pass_and_failures(tmp_path):
    frames = _natural_frames()
    frames[3] = np.zeros_like(frames[0])  # a placeholder
    np.save(tmp_path / "ref.npy", np.stack(frames))
    base = _mp4v(frames, tmp_path / "base.mp4")
    good = encode_mkv(frames, tmp_path / "good.mkv", crf=6)
    report = video_equiv.check_fidelity(good, tmp_path / "ref.npy", mp4v=base, red_patch=(30, 25, 20, 20))
    assert report.ok, report.render()
    assert {"psnr", "ssim", "alignment", "placeholder_black", "psnr_vs_mp4v", "colour_identity"} <= set(report.checked)

    # Low quality: below the PSNR floor and worse than mp4v.
    poor = encode_mkv(frames, tmp_path / "poor.mkv", crf=45)
    assert {"psnr", "psnr_vs_mp4v"} <= set(video_equiv.check_fidelity(poor, tmp_path / "ref.npy", mp4v=base).failed_rules())

    # Two frames exchanged: alignment.
    swapped = list(frames)
    swapped[0], swapped[1] = swapped[1], swapped[0]
    report = video_equiv.check_fidelity(encode_mkv(swapped, tmp_path / "swap.mkv", crf=6), tmp_path / "ref.npy")
    assert "alignment" in report.failed_rules()
    # ... which an explicit frame map accepts (K3/K5 style reordering is declared, not guessed).
    assert video_equiv.check_fidelity(tmp_path / "swap.mkv", tmp_path / "ref.npy", frame_map=[1, 0, 2, 3, 4, 5]).ok

    # A one-frame shift of moving content (a duplicated first frame): alignment.
    dup = [frames[0]] + list(frames[:-1])
    dup[3] = frames[3]  # keep the placeholder where the reference has it
    report = video_equiv.check_fidelity(encode_mkv(dup, tmp_path / "dup.mkv", crf=6), tmp_path / "ref.npy")
    assert "alignment" in report.failed_rules(), report.render()

    # Channels exchanged (RGB fed as BGR): colour identity.
    rgb = [f[..., ::-1].copy() for f in frames]
    report = video_equiv.check_fidelity(encode_mkv(rgb, tmp_path / "rgb.mkv", crf=6), tmp_path / "ref.npy",
                                        mp4v=base, red_patch=(30, 25, 20, 20))
    assert "colour_identity" in report.failed_rules()

    # Placeholder not black.
    grey = list(frames)
    grey[3] = np.full_like(frames[0], 12)
    report = video_equiv.check_fidelity(encode_mkv(grey, tmp_path / "grey.mkv", crf=6), tmp_path / "ref.npy")
    assert report.failed_rules() == ["placeholder_black"]

    # One frame short.
    report = video_equiv.check_fidelity(encode_mkv(frames[:-1], tmp_path / "short.mkv"), tmp_path / "ref.npy",
                                        frame_map=[0, 1, 2, 3, 4, 5])
    assert report.failed_rules() == ["fidelity_frame_count"]


def test_alignment_static_scene_is_indeterminate_not_failed(tmp_path):
    """H6 field case (hw-20261209T1950Z-diff2): a static scene whose frames differ only by
    sensor noise. The coding error (~PSNR of adjacent references) leaves no block in which a
    neighbour can be told apart, so alignment must not fail a correctly ordered file; it is
    reported as indeterminate. A whole-frame PSNR argmax failed it (frame k "best matched" the
    GOP's key frame)."""
    rng = np.random.default_rng(11)
    y, x = np.mgrid[0:128, 0:160]
    scene = np.stack([90 + 60 * np.sin(x / 19.0) + 0 * y, 120 + 50 * np.cos(y / 13.0) + 0 * x,
                      110 + 40 * np.sin((x + y) / 29.0)], axis=2)
    frames = [np.clip(scene + rng.normal(0, 6, scene.shape), 0, 255).astype(np.uint8) for _ in range(12)]
    np.save(tmp_path / "ref.npy", np.stack(frames))
    video = encode_mkv(frames, tmp_path / "static.mkv", crf=24)
    report = video_equiv.check_fidelity(video, tmp_path / "ref.npy")
    assert "alignment" not in report.failed_rules(), report.render()
    assert "indeterminate" in report.render(), report.render()


def test_mono_range_check(tmp_path):
    """Mono8: the decoded Y plane must match what cv2's isColor=False writer stores."""
    ramp = np.tile(np.linspace(0, 255, 160).astype(np.uint8), (128, 1))
    rng = np.random.default_rng(9)
    frames = [ramp, np.roll(ramp, 16, axis=1), rng.integers(0, 256, (128, 160), dtype=np.uint8)]
    np.save(tmp_path / "ref.npy", np.stack(frames))
    base = _mp4v(frames, tmp_path / "base.mp4", color=False)
    y_base = video_equiv.read_y_planes(base, 160, 128)

    # The stand-in "Rust" Mono path: Y = L[raw] with the LUT measured from cv2's own
    # output on the ramp (plan §6.4), U = V = 128.
    lut = np.zeros(256, np.float64)
    cnt = np.zeros(256, np.float64)
    np.add.at(lut, ramp.ravel(), y_base[0].ravel())
    np.add.at(cnt, ramp.ravel(), 1)
    known = cnt > 0
    lut = np.interp(np.arange(256), np.flatnonzero(known), lut[known] / cnt[known]).round().astype(np.uint8)

    def write_yuv(path, luma_frames):
        import subprocess
        data = b"".join(f.tobytes() + bytes([128]) * (160 * 128 // 2) for f in luma_frames)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                        "-video_size", "160x128", "-framerate", "727/25", "-i", "pipe:0", "-c:v", "libx265",
                        "-preset", "ultrafast", "-crf", "4", "-x265-params", "bframes=0:log-level=error",
                        "-f", "matroska", str(path)], input=data, check=True)
        return path

    ramp_only = tmp_path / "ref_ramp.npy"
    np.save(ramp_only, np.stack(frames[:2]))
    base2 = _mp4v(frames[:2], tmp_path / "base2.mp4", color=False)
    good = write_yuv(tmp_path / "good.mkv", [lut[f] for f in frames[:2]])
    report = video_equiv.check_fidelity(good, ramp_only, mp4v=base2, mono=True)
    assert "mono_range" in report.checked and "mono_range" not in report.failed_rules(), report.render()

    # The wrong range mapping (Y = raw where cv2 stores limited range, or the reverse).
    wrong_lut = np.arange(256, dtype=np.uint8) if int(lut[0]) >= 8 else (16 + np.arange(256) * 219 / 255).astype(np.uint8)
    wrong = write_yuv(tmp_path / "wrong.mkv", [wrong_lut[f] for f in frames[:2]])
    report = video_equiv.check_fidelity(wrong, ramp_only, mp4v=base2, mono=True)
    assert "mono_range" in report.failed_rules()
