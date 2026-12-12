"""Self-tests for the G1x derived tables (pure functions over result rows)."""

import g1x_x265_lane as g1x


def row(lanes, agg, content="real", mode="unpaced", codec="h265", preset="ultrafast", cpus="all", cpu_ms=40.0,
        min_lane=None, gop="contract", contaminated=False):
    return {"codec": codec, "preset": preset, "lanes": lanes, "mode": mode, "content": content, "cpus": cpus, "gop": gop,
            "aggregate_fps": agg, "min_lane_fps": min_lane if min_lane is not None else agg / lanes,
            "cpu_ms_per_frame": cpu_ms, "valid": True, "contaminated": contaminated}


def test_plan_covers_the_acceptance_matrix():
    plan = g1x.first_pass_plan("superfast", [10, 11, 12, 13, 14, 15], 12)
    core = {(p.preset, p.lanes, p.mode) for p in plan if p.group == "core"}
    assert core == {(preset, k, mode) for preset in ("ultrafast", "superfast") for k in (1, 2, 3, 4)
                    for mode in ("paced", "unpaced")}
    assert all(p.codec == "h265" and p.content == "real" and p.cpus is None for p in plan if p.group == "core")
    assert {p.content for p in plan if p.group == "c_ph"} == {"black", "mixed"}
    assert len({p.key() for p in plan}) == len(plan)  # no duplicate cells


def test_placeholder_cost():
    rows = [row(4, 240.0, cpu_ms=80.0), row(4, 400.0, content="black", cpu_ms=20.0), row(4, 300.0, content="mixed")]
    (c,) = g1x.placeholder_costs(rows)
    assert c["c_ph_wall"] == 0.6 and c["c_ph_cpu"] == 0.25
    # mixed: half real (1/240 s) and half black-in-context; 1/300 = (1/240 + x/240)/2 -> x = 0.6
    assert c["c_ph_wall_in_real_context"] == 0.6


def test_placeholder_cost_needs_matching_real_run():
    assert g1x.placeholder_costs([row(4, 400.0, content="black"), row(2, 200.0)]) == []


def test_capacity_takes_the_lowest_aggregate_from_four_lanes_up():
    rows = [row(1, 150.0), row(2, 210.0), row(4, 262.0), row(8, 281.0), row(12, 277.0),
            row(12, 999.0, gop="encoder-default"), row(4, 999.0, cpus="10-15"), row(4, 999.0, content="black")]
    cap = g1x.capacity_proposal(rows, "h265", "ultrafast")
    assert cap["proposed_capacity_fps"] == 260 and cap["basis_lanes"] == 4
    assert cap["max_cameras_2048x1536_at_30fps"] == 6  # floor(260 / (1.3 * 30))
    assert cap["check_more_permissive_than_measurement_at_lanes"] == [] and not cap["lowered_for_per_lane_headroom"]
    assert not cap["validated_at_max_cameras"]  # 6 lanes were not measured in this table


def test_capacity_is_lowered_when_a_lane_misses_per_lane_headroom():
    # 8 lanes: the aggregate (300) would admit 7 cameras (273 <= 300), but at 7 lanes the
    # slowest lane only reaches 36 fps < 1.3 x 30, so the check must refuse 7.
    rows = [row(4, 300.0), row(6, 300.0, min_lane=48.0), row(7, 300.0, min_lane=36.0), row(8, 300.0, min_lane=34.0)]
    cap = g1x.capacity_proposal(rows, "h265", "ultrafast")
    assert cap["capacity_from_aggregate_fps"] == 300
    assert cap["check_more_permissive_than_measurement_at_lanes"] == [7]
    assert cap["lowered_for_per_lane_headroom"] and cap["proposed_capacity_fps"] == 270  # < 7 x 39 = 273
    assert cap["max_cameras_2048x1536_at_30fps"] == 6 and cap["validated_at_max_cameras"]


def test_boundary_specs_request_the_admitted_maximum_once():
    rows = [row(4, 300.0), row(6, 300.0), row(8, 300.0, min_lane=34.0)]
    specs = g1x.boundary_specs(rows, max_lanes=12)
    assert {(s.lanes, s.mode) for s in specs} == {(7, "unpaced"), (7, "paced")}
    rows += [row(7, 300.0, min_lane=40.0), row(7, 203.0, mode="paced", min_lane=29.0)]
    assert g1x.boundary_specs(rows, max_lanes=12) == []


def test_capacity_none_without_data():
    assert g1x.capacity_proposal([], "h264", "ultrafast") is None
