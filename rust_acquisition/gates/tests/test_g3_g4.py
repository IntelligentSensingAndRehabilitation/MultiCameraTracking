"""End-to-end self-test of G3 and G4 on a small clip, including negative cases for G4."""

import json
import shutil
from fractions import Fraction

import pytest

import g3_mkv_remux as g3
import g4_processing_decode as g4
import gatelib as gl

SIZE = (320, 240)
N = 40


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    work = tmp_path_factory.mktemp("g3")
    keep = {}
    case = g3.run_clip("t", work, lambda: g3.small_frames(N, *SIZE), N, 29.08, SIZE, "libx265", (2, 3), lambda _m: None, keep)
    return work, keep, case


def test_sample_delta_is_exact_or_refused():
    assert g3.sample_delta(Fraction(727, 25), 11632) == 400
    assert g3.sample_delta(Fraction(30), 15360) == 512
    assert g3.sample_delta(Fraction(727, 25), 90000) is None


def test_mkv_contract_and_baseline(clip):
    _work, _keep, case = clip
    assert g3.failed(case["mkv_checks"]) == []
    assert g3.failed(case["baseline_checks"]) == []
    assert case["mkv"]["mkv"]["default_duration_ns"] == 34387895
    assert case["mkv"]["pict_type_counts"] == {"I": 2, "P": 38}  # key frames at 0 and 29, no B


def test_chosen_recipe_is_exact_and_lossless(clip):
    _work, _keep, case = clip
    entry = case["remux"]["A2_rawhevc_framerate_setts"]
    assert entry["ok"], entry["failed"]
    assert entry["file"]["mp4"]["stts"] == case["baseline_mp4v"]["mp4"]["stts"] == [[N, 400]]
    assert entry["checks"]["lossless_identical_slices"] and entry["checks"]["lossless_identical_decode"]


def test_remux_checks_reject_inexact_timing(clip):
    """The acceptance rule must be able to fail: '-r' stream copy keeps millisecond jitter."""
    _work, _keep, case = clip
    entry = case["remux"]["C_input_r"]
    assert entry["ran"] and not entry["ok"]
    assert "stts_single_entry" in entry["failed"]


def test_rollover_counts_identity_and_segment_remux(clip):
    work, keep, case = clip
    for length, total in (("2", 7), ("3", 10)):
        roll = case["rollover"][length]
        assert roll["frames_fed"] == total
        assert roll["decoded_counts"] == roll["expected_counts"]
        assert roll["counts_ok"] and roll["frame_identity_ok"] and roll["segment_contract_ok"]
        assert all(seg["key_frame_indices"][0] == 0 for seg in roll["segments"])  # every segment starts on a key frame
    g3.remux_segments(case, "A2_rawhevc_framerate_setts", work, keep, lambda _m: None)
    assert all(r["remux_ok"] for r in case["rollover"].values())


def test_g4_passes_on_kit_and_fails_on_wrong_expectations(clip, tmp_path):
    work, keep, case = clip
    if "remux_ok" not in case["rollover"]["2"]:
        g3.remux_segments(case, "A2_rawhevc_framerate_setts", work, keep, lambda _m: None)
    kit = tmp_path / "kit"
    g3.emit_g4_kit(kit, [case], "A2_rawhevc_framerate_setts", keep, "libx265")
    report = g4.run(str(kit))
    assert report["status"] == "PASS", [f for f in report["files"] if not f["ok"]]
    assert report["pairs"] and all(p["equal"] for p in report["pairs"])
    manifest = json.loads((kit / "manifest.json").read_text())

    def rerun(mutate):
        bad = tmp_path / f"kit_{mutate.__name__}"
        shutil.copytree(kit, bad)
        m = json.loads(json.dumps(manifest))
        mutate(m, bad)
        (bad / "manifest.json").write_text(json.dumps(m))
        return g4.run(str(bad))

    hevc = next(i for i, f in enumerate(manifest["files"]) if f["file"] == "t.hevc.mp4")

    def one_frame_more(m, _d):
        m["files"][hevc]["frames"] += 1
        m["files"][hevc]["frame_ids"].append(N)

    def swapped_ids(m, _d):
        ids = m["files"][hevc]["frame_ids"]
        ids[3], ids[4] = ids[4], ids[3]

    def wrong_fps(m, _d):
        m["files"][hevc]["fps_rational"] = "30/1"

    def truncated_file(_m, d):
        data = (d / "t.hevc.mp4").read_bytes()
        (d / "t.hevc.mp4").write_bytes(data[: len(data) * 2 // 3])

    for mutate, check in ((one_frame_more, "reported_frames_exact"), (swapped_ids, "frame_identity"),
                          (wrong_fps, "fps_matches"), (truncated_file, None)):
        result = rerun(mutate)
        assert result["status"] == "FAIL", mutate.__name__
        target = next(f for f in result["files"] if f["file"] == "t.hevc.mp4")
        assert not target["ok"]
        if check:
            assert target["checks"][check] is False
