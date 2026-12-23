"""H1 write-log equality (``harness/write_log_diff.py``): pure tests on hand-made logs, no hardware."""
from __future__ import annotations

import json

import pytest

from rust_acquisition.harness import write_log_diff as wld

A, B = "24000001", "24000002"
REMAP = wld.load_remap()


def python_log(serials=(A,), extra=()):
    """A guard-format audit log of a tiny configure / start / run cycle."""
    entries = []

    def add(scope, op, node=None, value=None, phase="configure", map_name="camera", **more):
        entry = {"seq": len(entries), "scope": scope, "op": op, "decision": "allow", "phase": phase}
        if node is not None:
            entry.update(map=map_name, node=node)
        if op in ("write", "write_int"):
            entry["value"] = value
        entry.update(more)
        entries.append(entry)

    add("iface:0", "write", "GevActionDeviceKey", REMAP["device_key"], map_name="tl_interface")
    for serial in serials:
        scope = f"cam:{serial}"
        add(scope, "Init")
        add(scope, "write", "GevSCPSPacketSize", 9000)
        add(scope, "write", "GevSCPD", 25000)
        add(scope, "write", "ExposureTime", 15000.0)
        add(scope, "write", "ActionDeviceKey", REMAP["device_key"])
        add(scope, "write_int", "ChunkSelector", 3)
        add(scope, "write", "ChunkEnable", True)
        add(scope, "write", "TriggerMode", "On", phase="start")
        add(scope, "BeginAcquisition", phase="start")
        add(scope, "exec", "TimestampLatch", phase="run")
        add(scope, "EndAcquisition", phase="run")
        add(scope, "write", "TriggerMode", "Off", phase="run")
        add(scope, "exec", "GevIEEE1588DataSetLatch", phase="watchdog")
        add(scope, "write", "ExposureTime", 9000.5, phase="restore")
    for item in extra:
        add(**item)
    return entries


def test_canon_treats_text_and_typed_values_alike():
    assert wld.canon("9000") == wld.canon(9000) == wld.canon(9000.0)
    assert wld.canon("true") == wld.canon(True) and wld.canon("False") == wld.canon(False)
    assert wld.canon("0x10") == wld.canon(16)
    assert wld.canon(True) != wld.canon(1) and wld.canon("Off") == ("s", "Off") and wld.canon(None) is None


@pytest.mark.parametrize("phases, text_values", [(True, True), (True, False), (False, True)])
def test_a_synthesised_rust_log_is_equal(phases, text_values):
    py = python_log((A, B))
    rust = wld.synthesize_rust_log(py, phases=phases, text_values=text_values)
    if not phases:  # an unphased Rust log must not hold harness-side operations
        allowed = [e for e in py if e["phase"] in wld.H1_PHASES]
        rust = wld.synthesize_rust_log(allowed, phases=False)
    report = wld.compare(py, rust)
    assert report["equal"], report["failures"]
    assert report["serials"] == [A, B] and report["rust_log_has_phases"] is phases
    assert report["scopes"][A]["python_ops"] == report["scopes"][A]["rust_ops"] == 9
    assert report["scopes"][wld.IFACE]["equal"] and report["markers"][A]["python"] == [
        "BeginAcquisition", "EndAcquisition"]
    assert "GevSCPSPacketSize" in report["limitations"][0]
    assert bool(report["notes"]) is (not phases)


def test_an_omitted_extra_or_changed_write_is_a_difference():
    py = python_log()
    rust = wld.synthesize_rust_log(py)
    omitted = [e for e in rust if e.get("target") != "GevSCPD"]
    report = wld.compare(py, omitted)
    assert not report["equal"]
    block = report["scopes"][A]["phases"]["configure"]["differences"][0]
    assert block["python_only"] == ["write camera:GevSCPD = 25000"] and block["rust_only"] == []
    assert "different writes" in report["failures"][0]

    extra = rust + [{"op": "write", "kind": "camera", "serial": A, "target": "Gain", "value": "3", "phase": "run"}]
    assert any("[run]" in f for f in wld.compare(py, extra)["failures"])

    changed = [dict(e, value="14999") if e.get("target") == "ExposureTime" and e.get("phase") == "configure" else e
               for e in rust]
    assert not wld.compare(py, changed)["equal"]
    text = wld.format_report(wld.compare(py, changed))
    assert "DIFFERENT" in text and "python only: write camera:ExposureTime = 15000.0" in text


def test_same_writes_in_another_order_are_reported_as_order_only():
    py = python_log()
    rust = wld.synthesize_rust_log(py)
    i = next(k for k, e in enumerate(rust) if e.get("target") == "GevSCPSPacketSize")
    rust[i], rust[i + 1] = rust[i + 1], rust[i]
    report = wld.compare(py, rust)
    assert not report["equal"] and report["scopes"][A]["phases"]["configure"]["order_only"]
    assert "different order" in report["failures"][0]


def test_harness_phases_are_not_compared_but_unphased_rust_logs_are_whole():
    py = python_log()
    rust = wld.synthesize_rust_log(py)
    # The Rust harness may restore and sample PTP differently: outside configure/start/run the
    # operations are policed (restore writes, latch commands), not compared one by one.
    rust = [e for e in rust if e.get("phase") not in ("watchdog", "restore")]
    report = wld.compare(py, rust)
    assert report["equal"] and any("differ in number" in note for note in report["notes"])
    assert report["outside_compared_phases"]["python"] == {
        "restore_ops": {A: 1}, "latches": {A: 1}, "phases": {"watchdog": 1, "restore": 1}}
    assert report["outside_compared_phases"]["rust"] == {"restore_ops": {}, "latches": {}, "phases": {}}
    unphased = wld.synthesize_rust_log(py, phases=False)  # still holds the latch and the restore write
    report = wld.compare(py, unphased)
    assert not report["equal"] and report["rust_log_has_phases"] is False


def rust_event(target, value=None, phase="idle", serial=A, kind="camera", op="write"):
    event = {"op": op, "kind": kind, "serial": serial, "target": target}
    if op == "write":
        event["value"] = value
    if phase is not None:
        event["phase"] = phase
    return event


@pytest.mark.parametrize("event, expected", [
    # A camera write tagged with a phase nobody compares (the verifier's case a).
    (rust_event("GevIEEE1588", "false", phase="teardown"), "in phase 'teardown'"),
    # The same write with no phase in an otherwise phased log (case b).
    (rust_event("GevIEEE1588", "false", phase=None), "carries no phase"),
    # A camera outside the step's serials, in a phase that is not compared (case c).
    (rust_event("ExposureTime", "1.0", phase="record", serial="999"), "outside the compared cameras"),
    # rs_engine's own non-H1 phases hold no free writes either.
    (rust_event("Gain", "3", phase="idle"), "in phase 'idle'"),
    (rust_event("Gain", "3", phase="construct"), "in phase 'construct'"),
    (rust_event("Gain", "3", phase="watchdog"), "in phase 'watchdog'"),  # runner.rs: ptp_sample, `status`
    (rust_event("UserSetLoad", op="execute", phase="close"), "in phase 'close'"),
    # An interface write outside the compared phases.
    (rust_event("GevActionDeviceKey", REMAP["device_key"], phase="idle", serial=None, kind="iface_tl"),
     "only compared cameras"),
    # The restore: only nodes this run wrote, never the excluded ones, never a command.
    (rust_event("Gain", "3", phase="restore"), "never wrote Gain"),
    (rust_event("GevSCPSPacketSize", "1400", phase="restore"), "excluded from the restore"),
    (rust_event("GevIEEE1588", "false", phase="restore"), "excluded from the restore"),
    (rust_event("DeviceReset", op="execute", phase="restore"), "only writes camera nodes"),
])
def test_no_rust_write_outside_the_compared_phases_passes_unseen(event, expected):
    py = python_log()
    rust = wld.synthesize_rust_log(py)
    assert wld.compare(py, rust, serials=[A])["equal"]
    report = wld.compare(py, rust + [event], serials=[A])
    assert not report["equal"]
    assert any(f.startswith("rust:") and expected in f for f in report["failures"]), report["failures"]
    assert "FAIL: rust:" in wld.format_report(report)


def test_allowed_harness_operations_of_the_real_engine_phases_pass():
    py = python_log()
    rust = wld.synthesize_rust_log(py) + [
        rust_event("GevIEEE1588DataSetLatch", op="execute", phase="idle"),
        rust_event("TimestampLatch", op="execute", phase="close"),
        rust_event("GevIEEE1588DataSetLatch", op="execute", phase="watchdog"),  # rs_engine's between-run sample
        rust_event("TriggerMode", "Off", phase="restore"),
        rust_event("ChunkSelector", "FrameID", phase="restore"),   # the selector of a written node
        rust_event("ChunkEnable", "false", phase="restore"),
        {"op": "denied", "kind": "camera", "serial": A, "target": "GevIEEE1588", "value": "write",
         "phase": "configure"},
    ]
    report = wld.compare(py, rust, serials=[A])
    assert report["equal"], report["failures"]
    assert report["outside_compared_phases"]["rust"]["latches"] == {A: 4}
    assert report["outside_compared_phases"]["rust"]["restore_ops"] == {A: 4}
    assert report["denied"] == {"python": 0, "rust": 1} and any("refused by the policy" in n for n in report["notes"])
    assert "rust outside the compared phases" in wld.format_report(report)


def test_python_operations_are_policed_the_same_way():
    rust = wld.synthesize_rust_log(python_log())
    # A Python write without a phase is not silently dropped from the comparison.
    no_phase = python_log(extra=[{"scope": f"cam:{A}", "op": "write", "node": "Gain", "value": 3.0, "phase": None}])
    report = wld.compare(no_phase, rust)
    assert not report["equal"] and any(f.startswith("python:") and "carries no phase" in f for f in report["failures"])
    # ... nor is one in a harness phase that is neither a restore nor a latch.
    dump = python_log(extra=[{"scope": f"cam:{A}", "op": "write", "node": "Gain", "value": 3.0, "phase": "dump"}])
    assert any(f.startswith("python:") and "'dump'" in f for f in wld.compare(dump, rust)["failures"])
    # A wholly unphased Python log cannot be aligned with a phased Rust log.
    bare = [{k: v for k, v in e.items() if k != "phase"} for e in python_log()]
    report = wld.compare(bare, rust)
    assert not report["equal"] and any("cannot be aligned" in f for f in report["failures"])
    # Unphased on both sides: one sequence per scope, as before.
    h1 = [e for e in python_log() if e["phase"] in wld.H1_PHASES]
    bare = [{k: v for k, v in e.items() if k != "phase"} for e in h1]
    assert wld.compare(bare, wld.synthesize_rust_log(h1, phases=False))["equal"]


def test_action_keys_must_carry_the_test_remap_and_the_reference_must_be_the_production_script():
    py = python_log()
    rust = wld.synthesize_rust_log(py)
    bad = [dict(e, value="12345") if e.get("target") == "ActionDeviceKey" else e for e in rust]
    failures = wld.compare(py, bad)["failures"]
    assert any(f.startswith("rust:") and "remap" in f for f in failures)
    bad_iface = [dict(e, value=7) if e.get("node") == "GevActionDeviceKey" else e for e in py]
    assert any(f.startswith("python: iface") for f in wld.compare(bad_iface, rust)["failures"])

    no_jumbo = [e for e in py if e.get("node") != "GevSCPSPacketSize"]
    report = wld.compare(no_jumbo, wld.synthesize_rust_log(no_jumbo))
    assert not report["equal"] and "never writes GevSCPSPacketSize = 9000" in report["failures"][0]
    assert wld.compare(no_jumbo, wld.synthesize_rust_log(no_jumbo), expect_configure=False)["equal"]


def test_denied_and_failed_writes_never_count_and_stray_cameras_fail():
    py = python_log(extra=[
        {"scope": f"cam:{A}", "op": "write", "node": "GevIEEE1588", "value": True, "decision": "deny"},
        {"scope": f"cam:{A}", "op": "write", "node": "Width", "value": 99999},
    ])
    py.append({"seq": len(py), "scope": f"cam:{A}", "op": "write", "decision": "error", "ref": len(py) - 1,
               "phase": "configure", "map": "camera", "node": "Width", "value": 99999})
    ops = wld.normalise(py)
    assert not [op for op in ops if op.node in ("GevIEEE1588", "Width")]
    rust = wld.synthesize_rust_log(py)
    assert not [e for e in rust if e.get("target") in ("GevIEEE1588", "Width")]
    assert wld.compare(py, rust)["equal"]

    both = python_log((A, B))
    report = wld.compare(both, wld.synthesize_rust_log(both), serials=[A])
    assert not report["equal"] and "outside the compared cameras" in report["failures"][0]
    missing = wld.compare(python_log((A,)), wld.synthesize_rust_log(python_log((A,))), serials=[A, B])
    assert any(f.startswith(f"{B}: the Python log has no writes") for f in missing["failures"])


def test_marker_mismatch_and_malformed_entries():
    py = python_log()
    rust = [e for e in wld.synthesize_rust_log(py) if e["op"] != "end_acquisition"]
    assert any("stream markers differ" in f for f in wld.compare(py, rust)["failures"])
    with pytest.raises(wld.WriteLogError, match="without a value"):
        wld.normalise([{"op": "write", "kind": "camera", "serial": A, "target": "Gain"}])
    with pytest.raises(wld.WriteLogError, match="without node, map or scope"):
        wld.normalise([{"op": "write", "value": 1, "target": "Gain"}])


def test_files_formats_and_cli(tmp_path, capsys):
    py = python_log((A, B))
    py_path, rust_path = str(tmp_path / "python_write_log.jsonl"), str(tmp_path / "rust.jsonl")
    wld.write_jsonl(py_path, py)
    assert wld.main(["synth", "--python", py_path, "--out", rust_path]) == wld.EXIT_EQUAL
    out = str(tmp_path / "out" / "diff.json")
    assert wld.main(["diff", "--python", py_path, "--rust", rust_path, "--out", out]) == wld.EXIT_EQUAL
    assert json.load(open(out))["equal"] is True and "EQUAL" in capsys.readouterr().out

    # {"events": [...]} documents, JSON lists and REPORT.json files are accepted.
    events = str(tmp_path / "events.json")
    wld.write_json(events, {"events": wld.load_entries(rust_path)})
    assert wld.compare_files(py_path, events)["equal"]
    as_list = str(tmp_path / "list.json")
    wld.write_json(as_list, wld.load_entries(rust_path))
    assert wld.compare_files(py_path, as_list)["equal"]
    report = str(tmp_path / "REPORT.json")
    h1 = [e for e in py if e["phase"] in wld.H1_PHASES and e["op"] in ("write", "write_int", "exec")]
    wld.write_json(report, {"write_log": {s: [e for e in h1 if e["scope"] == f"cam:{s}"] for s in (A, B)},
                            "interface_write_log": [e for e in h1 if e["scope"].startswith("iface")]})
    assert wld.compare_files(report, rust_path)["equal"]

    broken = [e for e in wld.load_entries(rust_path) if e.get("target") != "TriggerMode"]
    wld.write_jsonl(rust_path, broken)
    assert wld.main(["diff", "--python", py_path, "--rust", rust_path, "--serials", f"{A},{B}"]) == wld.EXIT_DIFFERENT
    assert wld.main(["diff", "--python", py_path, "--rust", str(tmp_path / "absent.jsonl")]) == wld.EXIT_USAGE
    (tmp_path / "bad.jsonl").write_text("{not json\n")
    assert wld.main(["diff", "--python", py_path, "--rust", str(tmp_path / "bad.jsonl")]) == wld.EXIT_USAGE
    (tmp_path / "empty.jsonl").write_text("")
    assert wld.load_entries(str(tmp_path / "empty.jsonl")) == []


def test_the_first_hardware_python_log_shape_is_read_and_policed():
    """The shape of the guard's log on real cameras (run wp61-20261209T1559Z-reh, 2026-12-09).

    ``ActionDeviceKey`` is write-only on the BFS cameras: the restore snapshot could not read its found
    value, so the guard denied the write (decision ``deny``) and the run restored what it had written.
    A denied write never reached the camera and is not compared; the restore-phase writes are the
    nodes written before it and their selectors, each at its found value.
    """
    cam, serial = "cam:20150962", "20150962"
    wrote = [("BinningHorizontal", 1), ("Width", 2048), ("ExposureAuto", "Off"), ("ExposureTime", 15000),
             ("GainAuto", "Continuous"), ("GevSCPSPacketSize", 9000), ("GevSCPD", 25000), ("LineSelector", "Line2"),
             ("LineMode", "Output"), ("ChunkModeActive", True), ("ChunkSelector", "FrameID"), ("ChunkEnable", True)]
    log = [{"scope": "system", "op": "guard_installed", "decision": "allow", "phase": "setup", "value": {}},
           {"scope": "system", "op": "discover", "decision": "allow", "phase": "setup"},
           {"scope": "iface:1", "op": "discover", "decision": "allow", "phase": "configure"},
           {"scope": cam, "op": "GetBySerial", "decision": "allow", "phase": "configure"}]
    log += [{"scope": "iface:1", "op": "write", "decision": "allow", "phase": "configure", "map": "tl_interface",
             "node": node, "value": REMAP[key]}
            for node, key in (("GevActionDeviceKey", "device_key"), ("GevActionGroupKey", "group_key"),
                              ("GevActionGroupMask", "group_mask"))]
    log += [{"scope": "system", "op": "enumerate", "decision": "allow", "phase": "configure", "value": 25},
            {"scope": cam, "op": "Init", "decision": "allow", "phase": "configure"}]
    log += [{"scope": cam, "op": "write", "decision": "allow", "phase": "configure", "map": "camera", "node": node,
             "value": value, "rule": "camera.x"} for node, value in wrote]
    log += [{"scope": cam, "op": "write", "decision": "deny", "phase": "configure", "map": "camera",
             "node": "ActionDeviceKey", "value": 0, "rule": "camera.action-keys",
             "reason": "pre-write listener failed: Spinnaker: GenICam::AccessException= Node is not readable. "
                       "[-2006]"}]
    found = [("GainAuto", "Continuous"), ("ExposureTime", 14998.0), ("ExposureAuto", "Off"), ("Width", 2048),
             ("BinningHorizontal", 1), ("ChunkSelector", "SerialData"), ("LineSelector", "Line0")]
    log += [{"scope": cam, "op": "write", "decision": "allow", "phase": "restore", "map": "camera", "node": node,
             "value": value} for node, value in found]
    log += [{"scope": cam, "op": "DeInit", "decision": "allow", "phase": "close"}]
    log = [dict(entry, seq=index, t_ns=index, thread=1) for index, entry in enumerate(log)]

    report = wld.compare(log, wld.synthesize_rust_log(log), serials=[serial])
    assert report["equal"], report["failures"]
    assert report["scopes"][serial]["phases"]["configure"]["python_ops"] == len(wrote)
    assert report["scopes"]["iface"]["python_ops"] == 3
    assert report["denied"]["python"] == 1 and any("refused by the policy" in note for note in report["notes"])
    assert report["outside_compared_phases"]["python"] == {"restore_ops": {serial: len(found)}, "latches": {},
                                                           "phases": {"restore": len(found)}}
    # A Rust engine that did write the key the Python guard refused is a difference, not a pass.
    rust = wld.synthesize_rust_log(log)
    position = max(i for i, e in enumerate(rust) if e.get("phase") == "configure") + 1
    rust.insert(position, {"op": "write", "kind": "camera", "serial": serial, "target": "ActionDeviceKey",
                           "value": str(REMAP["device_key"]), "phase": "configure"})
    report = wld.compare(log, rust, serials=[serial])
    assert not report["equal"] and any("[configure]" in f for f in report["failures"])
