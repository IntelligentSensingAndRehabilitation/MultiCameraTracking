"""The poison plan (``harness/poison.py``): planned and applied on in-memory cameras only (cut for v1)."""
from __future__ import annotations

import json

import pytest

from rust_acquisition.harness import poison, restore, write_log_diff as wld
from rust_acquisition.harness.tests.test_wp61_write_log_diff import A, B, python_log


def configure_log():
    """The production init script of ``restore._SCRIPT`` as a guard-format write log for camera A."""
    entries = []
    for node, value in restore._SCRIPT:
        entries.append({"seq": len(entries), "scope": f"cam:{A}", "op": "write", "decision": "allow",
                        "phase": "configure", "map": "camera", "node": node, "value": value})
    return entries


def test_plan_covers_every_scripted_node_once_with_a_different_value():
    log = configure_log()
    plan = poison.plan_from_write_log(log)
    assert plan["schema"] == poison.SCHEMA and plan["serial"] == A
    written = {(e["node"]) for e in log if e["node"] not in restore.SELECTORS}
    listed = [t["node"] for key in ("targets", "skipped", "non_poisonable") for t in plan[key]]
    assert set(listed) == written, "every written node is a target, skipped with a reason, or non-poisonable"
    for target in plan["targets"]:
        assert target["poison_value"] != target["script_value"]
        assert type(target["poison_value"]) is bool or not isinstance(target["script_value"], bool)
        assert target["node"] not in poison.NON_POISONABLE and target["node"] not in restore.SELECTORS
    keys = [(t["node"], t["selector_value"]) for t in plan["targets"]]
    assert len(keys) == len(set(keys))
    assert {"ExposureTime", "GevSCPD", "GainAuto", "BinningHorizontal"} <= {t["node"] for t in plan["targets"]}
    assert {e["node"] for e in plan["non_poisonable"]} >= {"GevSCPSPacketSize"}
    assert all(e["reason"] for e in plan["skipped"] + plan["non_poisonable"])
    # The limitation plan H1 requires in the report names both nodes, whatever the log held.
    assert "GevIEEE1588" in plan["limitation"] and "GevSCPSPacketSize" in plan["limitation"]
    assert "cut for v1" in plan["v1_status"]


def test_poison_values():
    assert poison.poison_value("ReverseX", False) is True
    assert poison.poison_value("GainAuto", "Continuous") == "Off"
    assert poison.poison_value("GainAuto", "Off") == "Continuous"
    assert poison.poison_value("ExposureTime", 15000.0) == 5000.0
    assert poison.poison_value("ExposureTime", 5000) == 6000.0
    assert poison.poison_value("GevSCPD", 25000) == 20000
    assert poison.poison_value("Width", 1440) is None and poison.poison_value("PixelFormat", "BayerRG8") is None


def test_apply_poisons_then_the_restore_returns_the_camera_to_its_found_state():
    plan = poison.plan_from_write_log(configure_log())
    camera = restore._found_camera()
    found = camera.state()
    snapshot = restore.CameraSnapshot(A)
    seen = []
    outcome = poison.apply(camera, snapshot, plan, log=seen.append)
    assert outcome["ok"], outcome["failures"]
    assert len(seen) == len(outcome["written"]) >= len(plan["targets"])
    for target in plan["targets"]:
        if target["selector"] is None:
            assert camera.read(target["node"]) == target["poison_value"]
    assert camera.state() != found
    assert not [node for node, _value in camera.trace if node in poison.NON_POISONABLE]
    # The init script then runs over the poisoned camera; the §9.3 restore undoes both.
    restore._run_script(camera, snapshot, restore._SCRIPT)
    report = restore.restore_camera(camera, snapshot)
    assert report.ok, report.failures
    assert camera.state() == found


def test_apply_refuses_non_poisonable_nodes_and_a_streaming_camera_and_records_failures():
    camera = restore._found_camera()
    snapshot = restore.CameraSnapshot(A)
    plan = {"targets": [{"node": "GevSCPSPacketSize", "selector": None, "selector_value": None, "poison_value": 1400},
                        {"node": "GevIEEE1588", "selector": None, "selector_value": None, "poison_value": False},
                        {"node": "ReverseX", "selector": None, "selector_value": None, "poison_value": False}]}
    outcome = poison.apply(camera, snapshot, plan)
    assert not outcome["ok"] and len(outcome["failures"]) == 2 and "refused" in outcome["failures"][0]
    assert camera.read("GevSCPSPacketSize") == 9000 and camera.read("GevIEEE1588") is True
    assert [w["node"] for w in outcome["written"]] == ["ReverseX"]

    failing = restore._found_camera(fail={"GevSCPD": lambda cam, value: "access denied"})
    outcome = poison.apply(failing, restore.CameraSnapshot(A), poison.plan_from_write_log(configure_log()))
    assert not outcome["ok"] and any("GevSCPD" in f and "access denied" in f for f in outcome["failures"])
    assert len(outcome["written"]) >= 5, "one failed write does not stop the others"

    with pytest.raises(poison.PoisonError, match="streaming"):
        poison.apply(restore._found_camera(streaming=True), restore.CameraSnapshot(A), plan)


def test_plan_needs_one_camera_and_cli(tmp_path, capsys):
    both = python_log((A, B))
    with pytest.raises(poison.PoisonError, match="name one"):
        poison.plan_from_write_log(both)
    with pytest.raises(poison.PoisonError, match="no camera-nodemap write"):
        poison.plan_from_write_log(both, "99")
    plan = poison.plan_from_write_log(both, B)
    assert plan["serial"] == B and [t["node"] for t in plan["targets"]] == ["GevSCPD", "ExposureTime"]
    # ChunkEnable was written under a selector moved with SetIntValue: its entry has no name, so it is skipped.
    assert [(t["node"], t["selector"]) for t in plan["skipped"]] == [("ChunkEnable", "ChunkSelector")]
    # The Rust log format gives the same plan (text values aside, nodes and selectors agree).
    rust_plan = poison.plan_from_write_log(wld.synthesize_rust_log(both, text_values=False), B)
    assert rust_plan["targets"] == plan["targets"]

    log_path, out = str(tmp_path / "log.jsonl"), str(tmp_path / "plan.json")
    wld.write_jsonl(log_path, both)
    assert poison.main(["plan", "--write-log", log_path, "--serial", A, "--out", out]) == poison.EXIT_OK
    assert json.load(open(out))["serial"] == A
    assert poison.main(["plan", "--write-log", log_path]) == poison.EXIT_USAGE
    assert poison.main(["plan", "--write-log", str(tmp_path / "absent")]) == poison.EXIT_USAGE
    capsys.readouterr()
