"""Self-tests for G0/G1: pure decision logic, and the whole G1 scan against a simulated cap.

NVENC itself is unavailable until EXT-4; these tests prove the scripts'
logic, not the driver's behaviour.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import g0_nvenc_probe as g0
import g1_nvenc_sessions as g1
import gatelib as gl

GATES = Path(gl.__file__).resolve().parent
TESTS = GATES / "tests"


@pytest.mark.parametrize("stderr,cause", [
    ("[hevc_nvenc @ 0x5] Cannot load libnvidia-encode.so.1\nThe minimum required Nvidia driver", "missing_libnvidia_encode"),
    ("[hevc_nvenc @ 0x5] OpenEncodeSessionEx failed: out of memory (10): (no details)\nNo capable devices found", "session_limit"),
    ("[hevc_nvenc @ 0x5] No capable devices found", "no_capable_device"),
    ("Unknown encoder 'hevc_nvenc'", "encoder_not_built"),
    ("something else entirely", "other"),
])
def test_classify_failure(stderr, cause):
    assert g0.classify_failure(stderr) == cause


def test_exit_codes():
    assert g0.exit_code("PASS") == 0
    assert g0.exit_code(gl.PENDING_EXT4) == gl.EXIT_PENDING == 75
    assert g0.exit_code("FAIL") == 1


@pytest.mark.parametrize("per_gpu,combined,scope", [
    ({"0": 8, "1": 8}, 8, "system-wide"),
    ({"0": 8, "1": 8}, 16, "per-gpu"),
    ({"0": None, "1": None}, None, "no-cap-observed"),
    ({"0": 8, "1": 8}, None, "indeterminate"),
    ({"0": 8, "1": 8}, 12, "indeterminate"),
    ({"0": 5}, 5, "single-gpu"),
])
def test_classify_cap_scope(per_gpu, combined, scope):
    assert g1.classify_cap_scope(per_gpu, combined, 32)["scope"] == scope


def test_session_budget_leaves_headroom():
    assert g1.propose_session_budget(8, 0, 32)["nvenc_session_budget"] == 7
    with_other = g1.propose_session_budget(6, 2, 32)  # 6 opened while others held 2
    assert with_other["nvenc_session_budget"] == 5 and with_other["driver_cap_estimate"] == 8
    assert g1.propose_session_budget(0, 8, 32)["nvenc_session_budget"] == 0
    assert g1.propose_session_budget(None, 0, 32)["nvenc_session_budget"] == 31


def test_encoder_flush_caps_reads_installed_libavcodec():
    caps = g1.encoder_flush_caps()
    assert caps["avcodec_version"].startswith("58."), caps  # FFmpeg 4.4.x
    for name in ("libx265", "libx264", "hevc_nvenc"):
        assert isinstance(caps["encoders"][name]["encoder_flush"], bool)


def _run_g1(tmp_path, cap, scope, other=0):
    state = tmp_path / "state"
    state.mkdir()
    env = dict(os.environ, MCT_GATES_FFMPEG=str(TESTS / "fake_nvenc_ffmpeg.py"),
               MCT_GATES_NVIDIA_SMI=str(TESTS / "fake_nvidia_smi.py"), MCT_GATES_RESULTS_DIR=str(tmp_path / "results"),
               FAKE_NVENC_STATE=str(state), FAKE_NVENC_CAP=str(cap), FAKE_NVENC_SCOPE=scope, FAKE_NVENC_OTHER=str(other),
               FAKE_NVENC_ENGINE_FPS="600")
    cp = subprocess.run([sys.executable, str(GATES / "g1_nvenc_sessions.py"), "--k-max", "8", "--session-seconds", "1.2",
                         "--throughput-seconds", "1.5", "--warmup-seconds", "0.3", "--width", "160", "--height", "128",
                         "--bank-frames", "4", "--workdir", str(tmp_path / "work")], env=env, capture_output=True, text=True)
    assert cp.returncode == 0, cp.stdout + cp.stderr
    return json.loads((tmp_path / "results" / "g1.json").read_text())


def test_g1_detects_system_wide_cap_with_another_consumer(tmp_path):
    result = _run_g1(tmp_path, cap=3, scope="system", other=1)
    assert result["status"] == "PASS"
    assert result["cap"]["per_gpu"] == {"0": 2, "1": 2} and result["cap"]["combined"] == 2
    assert result["cap"]["scope"] == "system-wide"
    assert result["other_consumers_before"] == {"0": 1, "1": 0}
    assert result["other_consumers_peak_during"] == 1
    assert result["proposed"]["nvenc_session_budget"] == 1 and result["proposed"]["driver_cap_estimate"] == 3
    step = result["scans"]["gpu0"]["steps"][-1]
    assert step["opened"] == 2 and step["failure_causes"] == {"session_limit": step["requested"] - 2}
    unpaced = [r for r in result["throughput"] if r["mode"] == "unpaced" and r["layout"] == "one-gpu" and r["content"] == "real"]
    assert all(r["opened"] == 2 and r["aggregate_fps"] == pytest.approx(600, rel=0.2) for r in unpaced)
    paced = [r for r in result["throughput"] if r["mode"] == "paced"]
    assert paced and all(r["min_session_fps"] == pytest.approx(29.08, rel=0.1) for r in paced)


def test_g1_detects_per_gpu_cap(tmp_path):
    result = _run_g1(tmp_path, cap=2, scope="per_gpu")
    assert result["cap"]["per_gpu"] == {"0": 2, "1": 2} and result["cap"]["combined"] == 4
    assert result["cap"]["scope"] == "per-gpu"
    assert result["proposed"]["nvenc_session_budget"] == 3
