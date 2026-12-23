"""WP70 planning: subsets, schedules and step configs (no hardware, no engine run)."""
from __future__ import annotations

import os

import pytest
import yaml

from rust_acquisition.harness import alloc, config_scan, split_set

SERIALS = [str(24000001 + i) for i in range(12)]
FAR = {"start": "2000-01-01T00:00:00+00:00", "end": "2999-01-01T00:00:00+00:00"}
BASE = {"camera-info": {int(s): {"lens_info": "x"} for s in reversed(SERIALS)}, "acquisition-type": "max-frame",
        "acquisition-settings": {"exposure_time": 15000, "frame_rate": 30, "video_segment_len": 1000,
                                 "chunk_data": ["FrameID", "SerialData"]},
        "gpio-settings": {"line0": "Off", "line1": "Off", "line2": "3V3_Enable", "line3": "Off"}}


def allocation(**extra):
    data = alloc.example_allocation(serials=SERIALS, window=FAR, expires="2999-01-01T00:00:00+00:00")
    data.update(extra)
    return alloc.parse_allocation(data)


def test_ordered_serials_follow_the_config_and_keep_only_allocated():
    assert split_set.ordered_serials(BASE, SERIALS[:3]) == list(reversed(SERIALS[:3]))
    with pytest.raises(split_set.SplitError):
        split_set.ordered_serials(BASE, ["1"])
    with pytest.raises(split_set.SplitError):
        split_set.ordered_serials({}, SERIALS)


def test_h3_steps_meet_the_plan_sample_sizes():
    two, four = split_set.h3_steps(SERIALS)
    assert (two.size, two.runs_per_arm, four.size, four.runs_per_arm) == (2, 15, 4, 8)
    assert two.camera_frames_per_arm >= 30_000 and four.camera_frames_per_arm >= 30_000
    assert four.serials[:2] == two.serials, "subsets are nested prefixes"
    # Shorter runs need more of them: the camera-frame floor holds, not only the run-count floor.
    assert split_set.runs_for(2, 500) == 30 and split_set.runs_for(4, 1000) == 8
    with pytest.raises(split_set.SplitError):
        split_set.h3_steps(SERIALS[:3])  # 4 cameras cannot be taken from 3


def test_ramp_in_steps_of_two_to_the_maximum():
    assert [s.size for s in split_set.ramp(SERIALS)] == [2, 4, 6, 8, 10, 12]
    assert [s.size for s in split_set.ramp(SERIALS[:5])] == [2, 4, 5], "an odd remainder ends with the full set"
    assert [s.size for s in split_set.ramp(SERIALS, max_size=6)] == [2, 4, 6]


def test_abab_alternates_and_mixed_rig_bounds():
    assert split_set.abab(2) == [(0, "python"), (0, "rust"), (1, "python"), (1, "rust")]
    assert split_set.abab(1, first="rust") == [(0, "rust"), (0, "python")]
    step = split_set.mixed_rig(SERIALS, real=4, lanes=12)
    assert step.size == 4 and step.extra == {"synth_lanes": 8, "lanes": 12}
    for real, lanes in ((1, 12), (5, 12), (4, 13), (4, 4)):
        with pytest.raises(split_set.SplitError):
            split_set.mixed_rig(SERIALS, real=real, lanes=lanes)


def test_crossover_plan_is_marked_deferred_and_balanced():
    plan = split_set.crossover_plan(SERIALS[:4])
    assert plan["status"] == "deferred" and len(plan["swaps"]) == 10
    assert sum(r["python_set"] == "A" for r in plan["swaps"]) == 5
    assert {r["sender"] for r in plan["swaps"]} == {"python", "rust"}


def test_step_config_overrides_gpio_report_and_refusals(tmp_path):
    base_path = tmp_path / "base.yaml"
    base_path.write_text(yaml.safe_dump(BASE))
    out = tmp_path / "out"
    path, gpio = split_set.write_step_config(str(base_path), allocation(), str(out), SERIALS[:2], "s.yaml",
                                             acquisition_type="continuous", video_segment_len=150)
    config = config_scan.load_config(path)
    assert sorted(map(str, config["camera-info"])) == SERIALS[:2]
    assert config["acquisition-type"] == "continuous" and config["acquisition-settings"]["video_segment_len"] == 150
    # allow_gpio is not granted by the example allocation: line2 is forced off and the report says so.
    assert gpio["replicates_base"] is False and gpio["forced_off"]["line2"]["base"] == "3V3_Enable"
    granted = allocation(allow_gpio=True, line2_free=SERIALS)
    _path, gpio = split_set.write_step_config(str(base_path), granted, str(out), SERIALS[:2], "g.yaml")
    assert gpio["replicates_base"] is True
    with pytest.raises(split_set.SplitError):
        split_set.write_step_config(str(base_path), granted, str(out), SERIALS[:2], "../x.yaml")
    with pytest.raises(split_set.SplitError):
        split_set.write_step_config(str(base_path), granted, str(tmp_path / "prod" / "sub"), SERIALS[:2], "x.yaml",
                                    configs_dir=str(tmp_path / "prod"))
    with pytest.raises(alloc.AllocationError):
        split_set.write_step_config(str(base_path), allocation(), str(out), ["99999999"], "y.yaml")


def test_more_than_four_cameras_need_an_idle_window_or_a_clean_topology():
    assert split_set.needs_idle_window(4, allocation()) is None
    assert "production_idle_window" in split_set.needs_idle_window(6, allocation())
    assert split_set.needs_idle_window(6, allocation(production_idle_window=FAR)) is None
    assert split_set.needs_idle_window(12, allocation(topology={"production_uplinks": []})) is None
    assert split_set.needs_idle_window(12, allocation(topology={"production_uplinks": ["sw1/49"]})) is not None


@pytest.mark.skipif(not os.path.isfile(split_set.DEFAULT_BASE_CONFIG), reason="the default rig config is not mounted")
def test_default_rig_is_the_twelve_cotton_cameras():
    base = config_scan.load_config(split_set.DEFAULT_BASE_CONFIG)  # read-only
    serials = split_set.ordered_serials(base, config_scan.serials_in_config(base))
    assert len(serials) == 12 and [s.size for s in split_set.ramp(serials)] == [2, 4, 6, 8, 10, 12]
