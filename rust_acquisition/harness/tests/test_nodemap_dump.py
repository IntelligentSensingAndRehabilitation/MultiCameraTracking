"""Tests of ``harness/nodemap_dump.py`` (plan WP54): simulation only.

Every run of the tool is a subprocess on the oracle's ``fake_pyspin`` with a
temporary root, allocation and host fixture trees; the node-reading code is
also exercised in-process on stub nodes shaped like the vendor binding (node
types and failures the fake does not have).  No test touches a camera::

    PYTHONPATH=/workspaces/MultiCameraTracking python3 -m pytest -p rust_acquisition.oracle.guards \\
        rust_acquisition/harness/tests/test_nodemap_dump.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
import yaml

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rust_acquisition.harness import alloc, netns_evidence, nodemap_dump, watchdog  # noqa: E402

_A, _B, _OTHER = "24000001", "24000002", "24009999"
_FAR = {"start": "2000-01-01T00:00:00+00:00", "end": "2999-01-01T00:00:00+00:00"}
_SYNTHETIC = os.path.join(_REPO_ROOT, "rust_acquisition", "fixtures", "nodemap", "synthetic_bfs.json")
_STATE_OPS = ("write", "write_int", "exec", "GetNextImage")


class _Sim:
    """A temporary root with an allocation and a three-camera fake rig (two allocated)."""

    def __init__(self, tmp_path, allocation=None, camera_nodes=None, rig_serials=(_A, _B, _OTHER)):
        self.tmp = str(tmp_path)
        self.root = os.path.join(self.tmp, "root")
        self.configs = os.path.join(self.tmp, "configs")
        os.makedirs(self.root)
        os.makedirs(self.configs)
        data = alloc.example_allocation(serials=[_A, _B], window=_FAR, expires="2999-01-01T00:00:00+00:00")
        data.update(allocation or {})
        self.allocation = os.path.join(self.root, alloc.ALLOCATION_NAME)
        with open(self.allocation, "w", encoding="utf-8") as handle:
            yaml.safe_dump(data, handle)
        nodes = {"GevSCPSPacketSize": 9000, "GevIEEE1588": True}
        cameras = [{"serial": serial, "nodes": dict(nodes, **(camera_nodes or {}).get(serial, {}))}
                   for serial in rig_serials]
        self.rig = os.path.join(self.tmp, "rig.json")
        with open(self.rig, "w", encoding="utf-8") as handle:
            json.dump({"pacing": {"mode": "unpaced"}, "cameras": cameras}, handle)
        self.out = os.path.join(self.root, "nodemap", "dump.json")

    def run(self, serial=_A, extra=(), env=None, sim=True, out="default", drop_env=()):
        environ = {k: v for k, v in os.environ.items() if k not in ("CI", "MCT_PRODUCTION") + tuple(drop_env)}
        environ.update({"MCT_HW_ALLOWLIST": f"{_A},{_B}", "MCT_NO_HW": "1", "MCT_DATAJOINT": "off",
                        "PYTHONPATH": _REPO_ROOT})
        environ.update(env or {})
        for name in drop_env:
            environ.pop(name, None)
        command = [sys.executable, "-m", "rust_acquisition.harness.nodemap_dump", "--serial", serial,
                   "--root", self.root]
        if sim:
            command += ["--sim-rig", self.rig, "--configs-dir", self.configs]
        if out is not None:
            command += ["--out", self.out if out == "default" else out]
        return subprocess.run(command + list(extra), capture_output=True, text=True, env=environ, timeout=120,
                              cwd=self.tmp)

    def document(self):
        with open(self.out, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def report(self):
        path = nodemap_dump.side_paths(self.out)["report"]
        if not os.path.isfile(path):
            return None
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def files(self):
        """Everything under the root except the allocation file."""
        found = []
        for base, _dirs, names in os.walk(self.root):
            found += [os.path.relpath(os.path.join(base, name), self.root) for name in names]
        return sorted(set(found) - {alloc.ALLOCATION_NAME})

    def host(self, **fixtures):
        path = os.path.join(self.tmp, "host.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(fixtures, handle)
        return path


def _ops(report, *names):
    return [(e["scope"], e["op"]) for e in report["sim_device_ops"] if e["op"] in names]


def _synthetic():
    with open(_SYNTHETIC, "r", encoding="utf-8") as handle:
        return json.load(handle)


# --------------------------------------------------------------------------------------
# The whole tool on the fake
# --------------------------------------------------------------------------------------


def test_dump_reproduces_the_synthetic_fixture_and_touches_one_camera_read_only(tmp_path):
    sim = _Sim(tmp_path)
    proc = sim.run()
    assert proc.returncode == 0, proc.stderr
    document, report, fixture = sim.document(), sim.report(), _synthetic()

    # Header: the fixture format, hardware provenance with the serial hashed.
    assert (document["schema"], document["version"]) == ("mct-nodemap", 1)
    assert document["model"] == "Blackfly S BFS-PGE-31S4C"
    assert document["provenance"] == f"hw:Blackfly-S-BFS-PGE-31S4C:{nodemap_dump.serial_hash(_A)}"
    assert document["capture"]["states"] == ["idle", "streaming"]
    assert document["capture"]["selector_iteration"] is False
    assert list(document["maps"]) == list(nodemap_dump.MAP_KINDS) == list(fixture["maps"])
    assert _A not in json.dumps(document)

    # Body: names, order, types, access per state and entries equal the fixture the fake was built from.
    overrides = {"GevSCPSPacketSize": 9000, "GevIEEE1588": True}
    differing = 0
    for kind in nodemap_dump.MAP_KINDS:
        dumped, expected = document["maps"][kind]["nodes"], fixture["maps"][kind]["nodes"]
        assert document["maps"][kind]["other_nodes"] == []
        assert [n["name"] for n in dumped] == [n["name"] for n in expected]
        for node, spec in zip(dumped, expected):
            where = f"{kind}:{spec['name']}"
            assert node["type"] == spec["type"], where
            assert node["access"] == spec["access"], where
            differing += isinstance(node["access"], dict)
            if spec["type"] == "enumeration":
                assert node["entries"] == spec["entries"], where
            idle = spec["access"]["idle"] if isinstance(spec["access"], dict) else spec["access"]
            has_value = spec["type"] not in ("command", "category") and idle in ("RO", "RW")
            assert ("value" in node) == has_value, where
            if has_value and "dynamic" not in spec and not node.get("redacted"):
                expected_value = overrides.get(spec["name"], spec["value"]) if kind == "camera" else spec["value"]
                assert node["value"] == expected_value, where
            if has_value and "min" in spec:
                assert node["min"] == spec["min"], where
            if has_value and "max" in spec:
                assert node["max"] == spec["max"], where
            assert "read_errors" not in node, where
    assert differing > 0 and report["streaming_sampled"] is True
    by_name = {n["name"]: n for n in document["maps"]["camera"]["nodes"]}
    assert by_name["Width"]["access"] == {"idle": "RW", "streaming": "RO"} and by_name["Width"]["value"] == 2048
    assert by_name["DeviceSerialNumber"] == {"name": "DeviceSerialNumber", "type": "string", "access": "RO",
                                             "value": "<serial>", "redacted": True}
    assert by_name["DeviceReset"] == {"name": "DeviceReset", "type": "command", "access": "WO"}

    # The consumers' loader accepts the file as a nodemap fixture (schema + provenance).
    from rust_acquisition.oracle import fake_pyspin

    loaded = fake_pyspin.load_nodemap_fixture(sim.out)
    assert loaded["provenance"].startswith("hw:")

    # Device side: nothing written or executed, no image fetched; one Init/DeInit and one
    # BeginAcquisition/EndAcquisition, all on the requested camera, in order; system released.
    assert report["status"] == "ok" and report["node_writes"] == [] and report["denied"] == []
    assert report["released"] is True and "release_errors" not in report
    assert _ops(report, *_STATE_OPS) == []
    scope = f"cam:{_A}"
    assert _ops(report, "Init", "BeginAcquisition", "EndAcquisition", "DeInit") == [
        (scope, "Init"), (scope, "BeginAcquisition"), (scope, "EndAcquisition"), (scope, "DeInit")]
    assert _ops(report, "GetBySerial") == [(scope, "GetBySerial")]
    assert report["sim_device_ops"][-1]["op"] == "ReleaseInstance" and report["sim_device_ops"][-1]["value"] == 0
    # The gate ran before Init and passed; the found state was recorded.
    gate = report["safety"]["gate"]
    assert len(gate) == 1 and gate[0]["serial"] == _A and gate[0]["ok"] is True
    assert report["safety"]["found_state"][_A]["GevSCPSPacketSize"] == 9000
    # The audit log is on disk, and the locks are free again.
    with open(report["guard_log_file"], "r", encoding="utf-8") as handle:
        logged = [json.loads(line) for line in handle]
    assert [e["op"] for e in logged if e["op"] in ("Init", "DeInit")] == ["Init", "DeInit"]
    assert not any(e["op"] in ("write", "write_int", "exec") for e in logged)
    alloc.HwLock([_A], root=sim.root).acquire().release()

    # A second run refuses to replace the dump unless asked to.
    again = sim.run()
    assert again.returncode == 2 and "--overwrite" in again.stderr
    assert sim.run(extra=["--overwrite"]).returncode == 0


def test_no_streaming_and_keep_identity_and_default_out(tmp_path):
    sim = _Sim(tmp_path)
    proc = sim.run(extra=["--no-streaming", "--keep-identity"], out=None)
    assert proc.returncode == 0, proc.stderr
    sim.out = os.path.join(sim.root, "nodemap", f"hw_{nodemap_dump.serial_hash(_A)}.json")
    document, report = sim.document(), sim.report()
    assert document["capture"]["states"] == ["idle"] and report["streaming_sampled"] is False
    assert _ops(report, "BeginAcquisition", "EndAcquisition") == []
    assert _ops(report, "Init", "DeInit") == [(f"cam:{_A}", "Init"), (f"cam:{_A}", "DeInit")]
    by_name = {n["name"]: n for n in document["maps"]["camera"]["nodes"]}
    assert by_name["Width"]["access"] == "RW"  # idle only
    assert by_name["DeviceSerialNumber"]["value"] == _A and "redacted" not in by_name["DeviceSerialNumber"]
    assert document["capture"]["identity_redacted"] is False


def test_dry_run_checks_everything_and_touches_nothing(tmp_path):
    sim = _Sim(tmp_path)
    proc = sim.run(extra=["--dry-run"])
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["serial"] == _A and plan["node_writes"] == 0 and plan["commands"] == 0 and plan["out"] == sim.out
    assert plan["mode"] == "simulation" and any("BeginAcquisition" in step for step in plan["steps"])
    assert sim.files() == []  # no dump, no report, no lock, no guard log

    # A dry run reports the same refusals as a run.
    closed = _Sim(tmp_path / "closed", allocation={"window": {"start": "2000-01-01T00:00:00+00:00",
                                                              "end": "2000-01-02T00:00:00+00:00"}})
    proc = closed.run(extra=["--dry-run"])
    assert proc.returncode == 2 and "outside the allocation window" in proc.stderr and closed.files() == []


def test_hardware_mode_dry_run_needs_no_pyspin(tmp_path):
    """Without --sim-rig the tool is in hardware mode; --dry-run still imports no PySpin (MCT_NO_HW=1
    would make that import fail) and writes nothing.  The root must be under /data in this mode."""
    sim = _Sim(tmp_path)
    proc = sim.run(sim=False, extra=["--dry-run"])
    assert proc.returncode == 2 and "is not under /data" in proc.stderr
    root = alloc.DEFAULT_ROOT
    command_env = {k: v for k, v in os.environ.items() if k not in ("CI", "MCT_PRODUCTION")}
    command_env.update({"MCT_HW_ALLOWLIST": f"{_A},{_B}", "MCT_NO_HW": "1", "MCT_DATAJOINT": "off",
                        "PYTHONPATH": _REPO_ROOT})
    before = sorted(os.listdir(root)) if os.path.isdir(root) else None
    proc = subprocess.run([sys.executable, "-m", "rust_acquisition.harness.nodemap_dump", "--serial", _A,
                           "--allocation", sim.allocation, "--dry-run"],
                          capture_output=True, text=True, env=command_env, timeout=120, cwd=sim.tmp)
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    assert plan["mode"] == "hardware"
    assert plan["out"] == os.path.join(os.path.realpath(root), "nodemap", f"hw_{nodemap_dump.serial_hash(_A)}.json")
    assert (sorted(os.listdir(root)) if os.path.isdir(root) else None) == before
    # The real thing (no --dry-run) is refused here before PySpin is imported.
    proc = sim.run(sim=False, out=os.path.join(root, "nodemap", "never-written.json"),
                   extra=["--root", root, "--allocation", sim.allocation])
    assert proc.returncode == 2 and "needs MCT_NO_HW=0" in proc.stderr
    assert (sorted(os.listdir(root)) if os.path.isdir(root) else None) == before


@pytest.mark.parametrize("case", [
    "window-null", "window-past", "expired", "no-allocation", "allowlist-unset", "allowlist-differs",
    "serial-not-allocated", "serial-is-a-list", "ci", "production", "datajoint-on", "out-outside-root",
    "out-not-json", "sim-with-hw-enabled", "production-config-holds-the-camera",
])
def test_refusals_happen_before_any_sdk_call(tmp_path, case):
    allocation, kwargs, expect = None, {}, ""
    if case == "window-null":
        allocation, expect = {"window": None}, "AllocationError"
    elif case == "window-past":
        allocation = {"window": {"start": "2000-01-01T00:00:00+00:00", "end": "2000-01-02T00:00:00+00:00"}}
        expect = "outside the allocation window"
    elif case == "expired":
        allocation, expect = {"expires": "2001-01-01T00:00:00+00:00"}, "expired"
    elif case == "allowlist-unset":
        kwargs, expect = {"drop_env": ("MCT_HW_ALLOWLIST",)}, "MCT_HW_ALLOWLIST is not set"
    elif case == "allowlist-differs":
        kwargs, expect = {"env": {"MCT_HW_ALLOWLIST": _A}}, "does not equal the serials"
    elif case == "serial-not-allocated":
        kwargs, expect = {"serial": _OTHER}, "not in the allocation"
    elif case == "serial-is-a-list":
        kwargs, expect = {"serial": f"{_A},{_B}"}, "is not a camera serial"
    elif case == "ci":
        kwargs, expect = {"env": {"CI": "true"}}, "CI=true"
    elif case == "production":
        kwargs, expect = {"env": {"MCT_PRODUCTION": "1"}}, "MCT_PRODUCTION"
    elif case == "datajoint-on":
        kwargs, expect = {"env": {"MCT_DATAJOINT": "on"}}, "MCT_DATAJOINT"
    elif case == "out-outside-root":
        kwargs, expect = {"out": os.path.join(str(tmp_path), "elsewhere", "dump.json")}, "outside the run root"
    elif case == "out-not-json":
        kwargs, expect = {"out": os.path.join(str(tmp_path), "root", "nodemap", "dump.txt")}, "must be a .json"
    elif case == "sim-with-hw-enabled":
        kwargs, expect = {"env": {"MCT_NO_HW": "0"}}, "needs MCT_NO_HW=1"
    sim = _Sim(tmp_path, allocation=allocation)
    if case == "no-allocation":
        os.remove(sim.allocation)
        expect = "no allocation file"
    if case == "production-config-holds-the-camera":
        with open(os.path.join(sim.configs, "lab.yaml"), "w", encoding="utf-8") as handle:
            yaml.safe_dump({"camera-info": {int(_A): {"lens_info": "x"}}}, handle)
        expect = "Exclusiv"
    proc = sim.run(**kwargs)
    assert proc.returncode == 2, (proc.stdout, proc.stderr)
    assert "REFUSED" in proc.stderr and expect in proc.stderr, proc.stderr
    assert sim.files() == []  # no lock, no guard log, no report: the SDK part never started


def test_held_lock_refuses(tmp_path):
    sim = _Sim(tmp_path)
    with alloc.HwLock([_A], root=sim.root, owner="another run"):
        proc = sim.run()
    assert proc.returncode == 2 and "held by another run" in proc.stderr
    assert not os.path.exists(sim.out) and sim.report() is None


def test_pre_init_gate_failure_aborts_without_init(tmp_path):
    sim = _Sim(tmp_path)
    busy = netns_evidence.make_proc(os.path.join(sim.tmp, "proc-busy"), tcp=netns_evidence._tcp_row(8000))
    proc = sim.run(extra=["--sim-host", sim.host(proc_root=busy)])
    assert proc.returncode == 3 and "ABORTED" in proc.stderr and ":8000" in proc.stderr
    report = sim.report()
    assert report["status"] == "aborted" and not os.path.exists(sim.out)
    assert _ops(report, "Init", "BeginAcquisition", "DeInit", *_STATE_OPS) == []
    assert report["released"] is True and report["sim_device_ops"][-1]["op"] == "ReleaseInstance"
    assert report["safety"]["gate"][0]["ok"] is False
    aborted = json.load(open(os.path.join(os.path.dirname(sim.out), watchdog.ABORTED_NAME)))
    assert aborted["tool"] == "nodemap_dump" and aborted["node_writes"] == []
    alloc.HwLock([_A], root=sim.root).acquire().release()


def test_camera_off_the_nic_subnet_aborts_without_init(tmp_path):
    sim = _Sim(tmp_path)
    proc = sim.run(extra=["--sim-host", sim.host(iface=["10.99.0.1", "255.255.255.0"])])
    assert proc.returncode == 3 and "camera-subnet" in proc.stderr
    assert _ops(sim.report(), "Init", "BeginAcquisition") == []


def test_found_state_failure_deinits_and_never_streams(tmp_path):
    sim = _Sim(tmp_path, camera_nodes={_A: {"GevIEEE1588": False}})
    proc = sim.run()
    assert proc.returncode == 3 and "GevIEEE1588" in proc.stderr
    report = sim.report()
    assert _ops(report, "Init", "BeginAcquisition", "DeInit") == [(f"cam:{_A}", "Init"), (f"cam:{_A}", "DeInit")]
    assert _ops(report, *_STATE_OPS) == [] and report["node_writes"] == [] and report["released"] is True
    assert not os.path.exists(sim.out)


def test_allocated_but_absent_camera_aborts_without_a_handle(tmp_path):
    sim = _Sim(tmp_path, rig_serials=(_B, _OTHER))
    proc = sim.run()
    assert proc.returncode == 3 and "is not enumerated" in proc.stderr
    report = sim.report()
    assert _ops(report, "GetBySerial", "Init") == [] and report["released"] is True


# --------------------------------------------------------------------------------------
# The node reader on vendor-shaped stubs (what the fake does not model)
# --------------------------------------------------------------------------------------


class _Refused(Exception):
    pass


class _Node:
    """A stub node; reads count, anything that would change the device raises."""

    def __init__(self, name, kind, access=4, value=None, entries=(), raises=(), **limits):
        self.name, self.kind, self.access, self.value = name, kind, access, value
        self.entries, self.raises, self.limits = list(entries), set(raises), limits
        self.reads = self.access_reads = 0

    def GetName(self):
        return self.name

    def GetPrincipalInterfaceType(self):
        return self.kind

    def GetAccessMode(self):
        self.access_reads += 1
        if "access" in self.raises:
            raise _Refused("no access mode")
        return self.access


class _Entry:
    def __init__(self, symbol, value, access):
        self.symbol, self.value, self.access = symbol, value, access

    def GetAccessMode(self):
        if self.access == "raise":
            raise _Refused("Error reading from Device at register 000C1410")
        return self.access


class _Stub:
    """A PySpin-shaped module: the constants and pointer classes ``NodeReader`` uses."""

    NI, NA, WO, RO, RW = 0, 1, 2, 3, 4
    (intfIValue, intfIBase, intfIInteger, intfIBoolean, intfICommand, intfIFloat, intfIString, intfIRegister,
     intfICategory, intfIEnumeration, intfIEnumEntry, intfIPort) = range(12)

    class _Ptr:
        def __init__(self, node):
            self.node = node

        def GetValue(self):
            self.node.reads += 1
            if "value" in self.node.raises:
                raise _Refused("AccessException thrown in node")
            return self.node.value

        def _limit(self, key):
            if key in self.node.raises:
                raise _Refused(f"no {key}")
            return self.node.limits[key]

        def GetMin(self):
            return self._limit("min")

        def GetMax(self):
            return self._limit("max")

        def GetInc(self):
            return self._limit("inc")

        def GetUnit(self):
            return self.node.limits.get("unit", "")

        def SetValue(self, *_args):
            raise AssertionError("the dump must never write")

        FromString = SetIntValue = Execute = SetValue

    CIntegerPtr = CFloatPtr = CBooleanPtr = CStringPtr = _Ptr

    class CEnumerationPtr(_Ptr):
        def GetEntries(self):
            if "entries" in self.node.raises:
                raise _Refused("no entries")
            return self.node.entries

        def GetCurrentEntry(self):
            if "value" in self.node.raises:
                raise _Refused("not readable")
            return None  # some bindings return a null entry: fall back to ToString

        def ToString(self):
            return self.node.value

    class CEnumEntryPtr:
        def __init__(self, entry):
            self.entry = entry

        def GetSymbolic(self):
            return self.entry.symbol

        def GetValue(self):
            return self.entry.value

        def GetAccessMode(self):
            return self.entry.GetAccessMode()

    class CCommandPtr:
        def __init__(self, _node):
            raise AssertionError("the dump must never build a command pointer")


class _Map:
    def __init__(self, nodes):
        self.nodes = nodes

    def GetNodes(self):
        return list(self.nodes)


def test_reader_on_vendor_shaped_nodes():
    s = _Stub
    selector = _Node("LineSelector", s.intfIEnumeration, value="Line2",
                     entries=[_Entry("Line0", 0, s.RW), _Entry("Line2", 2, s.RW)])
    line_mode = _Node("LineMode", s.intfIEnumeration, value="Input",
                      entries=[_Entry("Input", 0, s.RW), _Entry("Output", 1, s.NA), _Entry("Strobe", 2, s.NI)])
    line_mode.GetSelectingFeatures = lambda: [selector]
    nodes = [
        _Node("Root", s.intfICategory, s.RO),
        selector, line_mode,
        _Node("Gain", s.intfIFloat, s.RW, 1.5, min=0.0, max=47.99, unit="dB"),
        _Node("Unbounded", s.intfIFloat, s.RO, 2.0, min=float("-inf"), max=float("inf")),
        _Node("BadFloat", s.intfIFloat, s.RO, float("nan"), min=0.0, max=1.0),
        _Node("Width", s.intfIInteger, s.RW, 2048, min=8, max=2048, inc=4),
        _Node("Locked", s.intfIInteger, s.NA, 7, min=0, max=9, inc=1),
        _Node("Broken", s.intfIInteger, s.RO, 7, min=0, max=9, inc=1, raises=("value", "max")),
        _Node("WriteOnly", s.intfIInteger, s.WO, 7, min=0, max=9, inc=1),
        _Node("Flag", s.intfIBoolean, s.RO, True),
        _Node("DeviceSerialNumber", s.intfIString, s.RO, "21182016"),
        _Node("DeviceID", s.intfIString, s.RO, "FLIR-21182016-x"),
        _Node("SerialAsInt", s.intfIInteger, s.RO, 21182016, min=0, max=2**32, inc=1),
        _Node("GevMACAddress", s.intfIInteger, s.RO, 0x00B09D123456, min=0, max=2**48, inc=1),
        _Node("DeviceReset", s.intfICommand, s.WO),
        _Node("NoEntries", s.intfIEnumeration, s.RO, "X", raises=("entries",)),
        _Node("OddAccess", s.intfIBoolean, 9, False),
        _Node("NoAccess", s.intfIBoolean, raises=("access",)),
        _Node("EnumEntry_LineMode_Input", s.intfIEnumEntry, s.RW),
        _Node("Reg", s.intfIRegister, s.RW, b"\x00"),
        _Node("Device", s.intfIPort, s.RW),
        _Node("Mystery", 77, s.RO),
        _Node("Width", s.intfIInteger, s.RO, 1, min=0, max=1, inc=1),  # a duplicate name
    ]
    ticks = []
    reader = nodemap_dump.NodeReader(s, serial="21182016", tick=lambda: ticks.append(1))
    dumped = reader.dump_map(_Map(nodes))
    by_name = {n["name"]: n for n in dumped["nodes"]}
    assert ticks and list(by_name) == [n.name for n in nodes[:19]]

    assert by_name["Root"] == {"name": "Root", "type": "category", "access": "RO"}
    assert by_name["LineSelector"]["value"] == "Line2"
    assert by_name["LineMode"] == {
        "name": "LineMode", "type": "enumeration", "access": "RW", "value": "Input",
        "entries": [{"name": "Input", "value": 0}, {"name": "Output", "value": 1, "access": "NA"}],
        "entries_not_implemented": ["Strobe"], "selecting_features": ["LineSelector"],
        "selected_by": "LineSelector"}
    assert by_name["Gain"] == {"name": "Gain", "type": "float", "access": "RW", "value": 1.5, "min": 0.0,
                               "max": 47.99, "unit": "dB"}
    assert by_name["Unbounded"] == {"name": "Unbounded", "type": "float", "access": "RO", "value": 2.0}
    assert "value" not in by_name["BadFloat"] and "non-finite" in by_name["BadFloat"]["read_errors"]["value"]
    assert by_name["Width"] == {"name": "Width", "type": "integer", "access": "RW", "value": 2048, "min": 8,
                                "max": 2048, "inc": 4}
    # Not readable: no read is attempted at all.
    assert by_name["Locked"] == {"name": "Locked", "type": "integer", "access": "NA"} and nodes[7].reads == 0
    assert by_name["WriteOnly"] == {"name": "WriteOnly", "type": "integer", "access": "WO"} and nodes[9].reads == 0
    # A read the SDK refuses is recorded, and the rest of the node is kept.
    assert by_name["Broken"]["read_errors"].keys() == {"value", "max"} and by_name["Broken"]["min"] == 0
    assert "value" not in by_name["Broken"]
    assert by_name["Flag"]["value"] is True
    assert by_name["DeviceSerialNumber"]["value"] == "<serial>" and by_name["DeviceSerialNumber"]["redacted"]
    assert by_name["DeviceID"]["value"] == "FLIR-<serial>-x"
    assert by_name["SerialAsInt"]["value"] == 0 and by_name["GevMACAddress"]["value"] == 0
    assert by_name["GevMACAddress"]["redacted"] is True
    assert by_name["DeviceReset"] == {"name": "DeviceReset", "type": "command", "access": "WO"}
    assert by_name["NoEntries"]["entries"] == [] and "entries" in by_name["NoEntries"]["read_errors"]
    assert by_name["OddAccess"]["access"] == "NA" and "value" not in by_name["OddAccess"]
    assert by_name["NoAccess"]["access"] == "NA" and "access" in by_name["NoAccess"]["read_errors"]

    # Not public feature nodes: listed by name and type, never asked for an access mode or a value.
    assert dumped["other_nodes"] == [
        {"name": "EnumEntry_LineMode_Input", "type": "enum_entry", "skipped": "not a feature type (enum_entry)"},
        {"name": "Reg", "type": "register", "skipped": "not a feature type (register)"},
        {"name": "Device", "type": "port", "skipped": "not a feature type (port)"},
        {"name": "Mystery", "type": "unknown:77", "skipped": "not a feature type (unknown:77)"},
        {"name": "Width", "type": "integer", "access": "RO", "value": 1, "min": 0, "max": 1, "inc": 1,
         "duplicate": True}]
    assert [n.reads + n.access_reads for n in nodes[19:23]] == [0, 0, 0, 0]
    json.dumps(dumped, allow_nan=False)

    # Identity is kept on request.
    kept = nodemap_dump.NodeReader(s, serial="21182016", keep_identity=True).describe(nodes[11])
    assert kept["value"] == "21182016" and "redacted" not in kept

    # Streaming access modes: folded in only where they differ; duplicates keep their idle mode.
    # Nodes that are not public features are not sampled while streaming either.
    nodes[6].access, nodes[20].access, nodes[23].access = s.RO, s.RO, s.NA
    streaming = reader.access_modes(_Map(nodes))
    assert "Reg" not in streaming and "EnumEntry_LineMode_Input" not in streaming and "Device" not in streaming
    changed = nodemap_dump.merge_streaming(dumped, streaming)
    assert changed == 1
    assert by_name["Width"]["access"] == {"idle": "RW", "streaming": "RO"}
    assert "access" not in dumped["other_nodes"][1] and nodes[20].access_reads == 0
    assert dumped["other_nodes"][4]["access"] == "RO" and by_name["Gain"]["access"] == "RW"


class _Fatal(_Node):
    """An implementation node: on the real SDK a read of it can end the process, so any call is a failure."""

    def GetAccessMode(self):
        raise AssertionError(f"GetAccessMode() of the implementation node {self.name}")

    def GetSelectingFeatures(self):
        raise AssertionError(f"GetSelectingFeatures() of the implementation node {self.name}")


def _hidden(name, kind, **kwargs):
    node = _Node(name, kind, **kwargs)
    node.feature_calls = 0

    def is_feature():
        node.feature_calls += 1
        return False

    node.IsFeature = is_feature
    return node


def test_only_public_feature_nodes_are_read(tmp_path, monkeypatch):
    """The 2026-12-09 hardware failures: implementation nodes are listed, never read."""
    s = _Stub

    class NoPointers(_Stub):
        """Pointer classes that refuse implementation nodes: building one would be the first step of a read."""

    def guarded(base):
        class Guarded(base):
            def __init__(self, node):
                assert not isinstance(node, _Fatal), f"a pointer was built for {node.name}"
                super().__init__(node)
        return Guarded

    NoPointers.CIntegerPtr = NoPointers.CFloatPtr = NoPointers.CBooleanPtr = NoPointers.CStringPtr = guarded(s._Ptr)
    NoPointers.CEnumerationPtr = guarded(s.CEnumerationPtr)

    suffixed = [_Fatal(f"ExposureTime{suffix}", kind, s.RW, 1, min=0, max=9, inc=1)
                for suffix, kind in zip(nodemap_dump.IMPLEMENTATION_SUFFIXES,
                                        (s.intfIInteger, s.intfIBoolean, s.intfIBoolean, s.intfIFloat,
                                         s.intfIInteger, s.intfIInteger, s.intfIInteger))]
    entry_node = _Fatal("EnumEntry_ExposureActiveMode_Line1", s.intfIEnumEntry)
    typed = [_Fatal("Device", s.intfIPort), _Fatal("ExposureRegister", s.intfIRegister),
             _Fatal("SomeValue", s.intfIValue), _Fatal("SomeBase", s.intfIBase)]
    # An IntReg has the integer interface and no telling name: IsFeature() is what keeps it from being read.
    int_reg = _hidden("ExposureTimeIntReg", s.intfIInteger, value=5, min=0, max=9, inc=1)
    public = _Node("ExposureTime", s.intfIFloat, s.RW, 15000.0, min=10.0, max=3e7, unit="us")
    public.IsFeature = lambda: True
    unsure = _Node("Unsure", s.intfIInteger, s.RW, 1, min=0, max=9, inc=1)
    unsure.IsFeature = lambda: (_ for _ in ()).throw(_Refused("no"))
    # The public enumeration: one entry's access mode needs a register the device refuses.
    active = _Node("ExposureActiveMode", s.intfIEnumeration, s.RW, "Line1",
                   entries=[_Entry("Line1", 0, "raise"), _Entry("Any", 1, s.RW), _Entry("Gone", 2, s.NI)])
    nodes = [public, *suffixed, entry_node, *typed, int_reg, unsure, active]

    reader = nodemap_dump.NodeReader(NoPointers)
    dumped = reader.dump_map(_Map(nodes))
    assert [n["name"] for n in dumped["nodes"]] == ["ExposureTime", "ExposureActiveMode"]
    assert dumped["nodes"][0]["value"] == 15000.0
    skipped = {n["name"]: n for n in dumped["other_nodes"]}
    assert set(skipped) == {n.name for n in nodes} - {"ExposureTime", "ExposureActiveMode"}
    assert all(set(n) == {"name", "type", "skipped"} for n in skipped.values())
    for suffix in nodemap_dump.IMPLEMENTATION_SUFFIXES:
        assert skipped[f"ExposureTime{suffix}"]["skipped"] == f"implementation node (*{suffix})"
    assert skipped["EnumEntry_ExposureActiveMode_Line1"]["skipped"] == "not a feature type (enum_entry)"
    assert skipped["ExposureRegister"]["skipped"] == "not a feature type (register)"
    assert skipped["Device"]["skipped"] == "not a feature type (port)"
    assert skipped["ExposureTimeIntReg"]["skipped"] == "not a feature (IsFeature() is false)"
    assert int_reg.reads == 0 and int_reg.access_reads == 0 and int_reg.feature_calls == 1
    assert skipped["Unsure"]["skipped"].startswith("IsFeature() failed: _Refused") and unsure.reads == 0
    # An entry node with an integer interface would still be recognised by its name.
    assert "GetEntries() only" in nodemap_dump.implementation_name("EnumEntry_LineMode_Input")
    assert nodemap_dump.implementation_name("ExposureTime") is None
    assert nodemap_dump.implementation_name("RegulatorMode") is None  # a suffix, not a substring

    # The enumeration keeps its entries although one access mode could not be read.
    entries = dumped["nodes"][1]
    assert entries["entries"][0]["name"] == "Line1" and entries["entries"][0]["access"] == "NA"
    assert "register 000C1410" in entries["entries"][0]["read_error"]
    assert entries["entries"][1] == {"name": "Any", "value": 1}
    assert entries["entries_not_implemented"] == ["Gone"] and "read_errors" not in entries

    # The streaming pass asks the same nodes only (a _Fatal node raises on GetAccessMode).
    assert set(reader.access_modes(_Map(nodes))) == {"ExposureTime", "ExposureActiveMode"}
    assert nodemap_dump.merge_streaming(dumped, {"ExposureTimeIntReg": "RO", "ExposureTime": "RO"}) == 1
    json.dumps(dumped, allow_nan=False)

    # The breadcrumbs: a line before every node and every read; MCT_DUMP_SKIP avoids single reads and whole nodes.
    trace = tmp_path / "trace.txt"
    with open(trace, "w", encoding="utf-8") as handle:
        monkeypatch.setattr(nodemap_dump, "_TRACE", handle)
        monkeypatch.setattr(nodemap_dump, "_SKIP_READS",
                            frozenset({"ExposureTime.max", "ExposureActiveMode.entries", "Unsure.*"}))
        again = nodemap_dump.NodeReader(NoPointers).dump_map(_Map(nodes))
    lines = trace.read_text(encoding="utf-8").splitlines()
    assert lines[:5] == ["INDEX 0", "NODE ExposureTime float", "ExposureTime float IsFeature",
                         "ExposureTime float access", "ExposureTime float pointer"]
    assert lines.index("ExposureTime float pointer") < lines.index("ExposureTime float value")
    assert "ExposureTime float value" in lines and "NODE ExposureTime_Imp integer" in lines
    assert not any(line.startswith("ExposureTime_Imp ") for line in lines), "nothing is asked of a skipped node"
    by_name = {n["name"]: n for n in again["nodes"]}
    assert "max" not in by_name["ExposureTime"] and by_name["ExposureTime"]["min"] == 10.0
    assert by_name["ExposureTime"]["read_errors"] == {"max": "skipped: known to abort the SDK"}
    assert by_name["ExposureActiveMode"]["entries"] == []
    assert by_name["ExposureActiveMode"]["read_errors"] == {"entries": "skipped: known to abort the SDK"}
    assert {n["name"]: n for n in again["other_nodes"]}["Unsure"]["skipped"] == "skipped: MCT_DUMP_SKIP"

    # The two remaining SDK calls on a public node are traced and can be skipped one by one: the typed-pointer
    # construction and GetSelectingFeatures().  A node whose call would end the process is still listed.
    calls = []

    class Counting(NoPointers):
        class CFloatPtr(NoPointers.CFloatPtr):
            def __init__(self, node):
                calls.append(f"pointer {node.name}")
                super().__init__(node)

    def selecting(node):
        def getter():
            calls.append(f"selectors {node.name}")
            return []
        return getter

    public.GetSelectingFeatures, active.GetSelectingFeatures = selecting(public), selecting(active)
    with open(trace, "w", encoding="utf-8") as handle:
        monkeypatch.setattr(nodemap_dump, "_TRACE", handle)
        monkeypatch.setattr(nodemap_dump, "_SKIP_READS", frozenset())
        nodemap_dump.NodeReader(Counting).dump_map(_Map(nodes))
        assert calls == ["pointer ExposureTime", "selectors ExposureTime", "selectors ExposureActiveMode"]
        del calls[:]
        monkeypatch.setattr(nodemap_dump, "_SKIP_READS",
                            frozenset({"ExposureTime.pointer", "ExposureActiveMode.selectors"}))
        skipped_calls = nodemap_dump.NodeReader(Counting).dump_map(_Map(nodes))
        streaming = nodemap_dump.NodeReader(Counting).access_modes(_Map(nodes))
    assert calls == ["selectors ExposureTime"], "the skipped calls were not made"
    lines = trace.read_text(encoding="utf-8").splitlines()
    # The line of a call comes before the call, whether it is then made or skipped.
    for line in ("ExposureTime float pointer", "ExposureTime float selectors",
                 "ExposureActiveMode enumeration pointer", "ExposureActiveMode enumeration selectors"):
        assert lines.count(line) == 2, line
    assert lines.count("INDEX 0") == 2 and "STREAMING INDEX 0" in lines
    assert f"INDEX {len(nodes) - 1}" in lines and f"STREAMING INDEX {len(nodes) - 1}" in lines
    by_name = {n["name"]: n for n in skipped_calls["nodes"]}
    assert by_name["ExposureTime"]["access"] == "RW" and "value" not in by_name["ExposureTime"]
    assert by_name["ExposureTime"]["read_errors"] == {"pointer": "skipped: known to abort the SDK"}
    assert by_name["ExposureActiveMode"]["value"] == "Line1"
    assert by_name["ExposureActiveMode"]["read_errors"] == {"selectors": "skipped: known to abort the SDK"}
    assert set(streaming) == {"ExposureTime", "ExposureActiveMode"}


def test_tick_aborts_a_walk():
    reader = nodemap_dump.NodeReader(_Stub, tick=lambda: (_ for _ in ()).throw(watchdog.WatchdogAbort("stop")))
    with pytest.raises(watchdog.WatchdogAbort):
        reader.dump_map(_Map([_Node("A", _Stub.intfIBoolean, _Stub.RO, True)]))


def test_provenance_and_document():
    assert nodemap_dump.serial_hash("21182016") == nodemap_dump.serial_hash(21182016)
    assert len(nodemap_dump.serial_hash("21182016")) == 12
    assert nodemap_dump.provenance("Blackfly S BFS-PGE-31S4C", "1").startswith("hw:Blackfly-S-BFS-PGE-31S4C:")
    assert nodemap_dump.provenance("a:b", "1").count(":") == 2
    assert nodemap_dump.provenance("", "1").startswith("hw:unknown:")
    maps = {kind: {"nodes": [], "other_nodes": []} for kind in reversed(nodemap_dump.MAP_KINDS)}
    document = nodemap_dump.build_document("M", "1", maps, {"states": ["idle"]})
    assert list(document["maps"]) == list(nodemap_dump.MAP_KINDS)
    assert set(document["format"]) >= {"access", "value", "entries", "other_nodes"}
    assert nodemap_dump.side_paths("/x/d.json") == {"report": "/x/d.report.json", "guard_log": "/x/d.guard.jsonl"}
