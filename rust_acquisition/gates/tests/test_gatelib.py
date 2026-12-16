"""Self-tests for the shared gate helpers (no hardware, no NVENC, no DataJoint)."""

import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

import gatelib as gl

GATES = Path(gl.__file__).resolve().parent


def test_pixel_code_roundtrip_raw_and_demosaiced():
    gen = gl.SceneGenerator(width=256, height=192, period=8)
    raw = gen.bayer(3, gl.NoiseModel())
    gl.encode_pixel_code(raw, 21219799, 123456)
    assert gl.decode_pixel_code(raw) == (21219799, 123456)
    assert gl.decode_pixel_code(gl.demosaic_bgr(raw)) == (21219799, 123456)


def test_pixel_code_rejects_black_and_corrupted_blocks():
    black = np.zeros((128, 128, 3), np.uint8)
    assert gl.decode_pixel_code(black) is None  # a placeholder frame carries no code
    img = np.zeros((128, 128), np.uint8)
    gl.encode_pixel_code(img, 7, 9)
    img[0:8, 0:8] = 255 - img[0:8, 0:8]  # flip one cell
    assert gl.decode_pixel_code(img) is None


def test_pixel_code_range_checked():
    img = np.zeros((64, 64), np.uint8)
    with pytest.raises(ValueError):
        gl.encode_pixel_code(img, 1, 1 << 24)


@pytest.mark.parametrize("fps,expected", [(29.08, Fraction(727, 25)), (30.0, Fraction(30)), (60.0, Fraction(60)),
                                          (59.94, Fraction(2997, 50))])
def test_cv_fps_rational(fps, expected):
    assert gl.cv_fps_rational(fps) == expected


def test_cpu_list_roundtrip():
    assert gl.parse_cpu_list("0-3,8,10-11\n") == [0, 1, 2, 3, 8, 10, 11]
    assert gl.format_cpu_list([10, 11, 12, 15]) == "10-12,15"
    assert gl.format_cpu_list(None) == "all"


def test_workdir_policy(tmp_path):
    assert gl.checked_workdir(tmp_path) == tmp_path.resolve()
    assert gl.checked_workdir("/data/rust-acq-test/x") == Path("/data/rust-acq-test/x")
    for bad in ("/data/test-111", "/data", "/configs", str(GATES)):
        with pytest.raises(ValueError):
            gl.checked_workdir(bad)


@pytest.mark.parametrize("module", ["datajoint", "pose_pipeline", "PySpin", "multi_camera.backend.recording_db"])
def test_guards_block_hardware_and_datajoint_imports(module):
    code = f"import gatelib; gatelib.enforce_guards()\nimport {module}"
    cp = subprocess.run([sys.executable, "-c", code], cwd=GATES, capture_output=True, text=True)
    assert cp.returncode != 0
    assert "is blocked in rust_acquisition/gates" in cp.stderr


def test_split_annexb_handles_three_and_four_byte_start_codes():
    stream = b"\x00\x00\x00\x01\x40\x01\xaa" + b"\x00\x00\x01\x26\x01\xbb\xcc" + b"\x00\x00\x00\x01\x02\x01\xdd"
    assert gl.split_annexb(stream) == [b"\x40\x01\xaa", b"\x26\x01\xbb\xcc", b"\x02\x01\xdd"]


def test_progress_parsing_and_lane_windows():
    assert gl.parse_progress_line("frame=42\n") == 42
    assert gl.parse_progress_line("fps=12.5\n") is None
    samples = [(t / 2, int(t / 2 * 30)) for t in range(0, 21)]  # 30 fps, a sample every 0.5 s
    res = gl.LaneResult("x", 255, samples, cpu_seconds=1.0, wall_seconds=10.0, stderr_tail="")
    assert res.frames == 300
    assert res.fps(2.0, 10.0) == pytest.approx(30.0)
    assert res.min_window_fps(2.0, 10.0, span=3.0) == pytest.approx(30.0)
    # A stall between t=5 and t=7 must show in the worst window but not vanish in the mean.
    stalled = [(t, f if t < 5 else (150 if t <= 7 else f - 60)) for t, f in samples]
    res2 = gl.LaneResult("y", 255, stalled, 1.0, 10.0, "")
    assert res2.min_window_fps(2.0, 10.0, span=2.0) == pytest.approx(0.0)
    assert not gl.LaneResult("z", 1, [], 0.0, 1.0, "").opened()


def test_bank_and_real_lanes_end_to_end(tmp_path):
    """Two real (tiny) libx264 lanes: progress sampling, rusage, clean SIGINT finish."""
    bank = gl.build_bank(tmp_path / "bank", frames=6, width=160, height=128, mixed_run=3)
    frame = gl.i420_frame_bytes(160, 128)
    assert bank.real.stat().st_size == bank.black.stat().st_size == bank.mixed.stat().st_size == 6 * frame
    black = np.frombuffer(bank.black.read_bytes()[:frame], np.uint8)
    assert black[: 160 * 128].max() == 16 and set(black[160 * 128 :]) == {128}  # limited-range black
    specs = []
    for i in range(2):
        out = tmp_path / f"lane{i}.mkv"
        argv = gl.ffmpeg_lane_argv(gl.bank_input_args(bank.real, gl.FPS_29_08, True, 160, 128),
                                   gl.cpu_encoder_args("h264", "ultrafast", 28, gl.FPS_29_08), ["-f", "matroska", str(out)])
        specs.append(gl.LaneSpec(f"lane{i}", argv, output=out))
    results, load = gl.run_lanes(specs, duration_s=3.0)
    for res in results:
        assert gl.lane_exit_ok(res.returncode), res.stderr_tail
        assert res.opened() and res.output_bytes > 0 and res.cpu_seconds > 0
        assert res.fps(0.5, 3.0) == pytest.approx(29.08, rel=0.1)  # paced by -re
        probe = gl.ffprobe_stream(specs[results.index(res)].output)
        assert probe["codec_name"] == "h264" and probe["has_b_frames"] == 0
        assert int(probe["nb_read_frames"]) == res.frames
    assert load.busy_cores >= 0 and load.foreign_cores >= 0


def test_failed_lane_is_reported_not_raised(tmp_path):
    spec = gl.LaneSpec("bad", gl.ffmpeg_lane_argv(["-f", "rawvideo", "-video_size", "16x16", "-i", str(tmp_path / "missing")],
                                                   ["-c:v", "libx264"], ["-f", "null", "-"]))
    (res,), _ = gl.run_lanes([spec], duration_s=1.0)
    assert not res.opened() and not gl.lane_exit_ok(res.returncode)
    assert "No such file" in res.stderr_tail


def test_mp4_and_mkv_timing_parsers(tmp_path):
    mp4, mkv = tmp_path / "t.mp4", tmp_path / "t.mkv"
    src = ["-f", "lavfi", "-i", "testsrc2=size=160x120:rate=727/25", "-frames:v", "10", "-c:v", "mpeg4"]
    for out, extra in ((mp4, ["-video_track_timescale", "11632"]), (mkv, [])):
        cp = gl.run_capture([gl.FFMPEG, "-v", "error", "-y", *src, *extra, str(out)])
        assert cp.returncode == 0, cp.stderr
    timing = gl.parse_mp4_timing(mp4)
    assert timing["media_timescale"] == 11632 and timing["stts"] == [[10, 400]] and timing["sample_entry"] == "mp4v"
    assert gl.parse_mkv_timing(mkv) == {"timestamp_scale_ns": 1_000_000, "default_duration_ns": 34387895}
