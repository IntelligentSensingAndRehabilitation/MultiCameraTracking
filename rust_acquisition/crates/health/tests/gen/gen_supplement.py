#!/usr/bin/env python3
"""Supplementary health goldens from the Python oracle (WP41).

The B6 fixture set (``fixtures/health/cases.json``, WP06) holds what the Python test
suite happens to call.  This generator adds cases the suite does not reach, computed by
the same unmodified ``multi_camera/acquisition/health.py``:

* the per-check **timeout placeholders** of ``run_health_check`` (slow sources);
* ``check_host_network`` and ``check_power`` over their whole input space;
* ``check_dhcp_server`` branches (runner errors with real ``OSError`` texts, an
  unreadable lease file, mtime boundaries, no interface);
* the two **default enumerators** (``_default_camera_enumerator``,
  ``_default_wrong_subnet_enumerator``) on a table-driven stand-in for the ``PySpin``
  module, so the Rust ``SpinApi`` enumerators have an oracle;
* corner inputs of the parsers, of ``HealthConfig.from_env``, of
  ``_snapshot_from_recorder`` and of ``check_camera_reachability``.

Cases use the B6 case format (see ``fixtures/health/cases.json`` ``comment``) with these
additions: a source call may carry ``delay_s`` (the source sleeps that long first) and
``optional`` (it may be left unconsumed, for calls behind a timed-out one); a
``lease_file`` may be ``{"kind": "dir"}``; enumerator cases carry a ``spin`` table.

No hardware, no SDK, no network: ``health.py`` is loaded by path and every source is a
stand-in.  ``sys.modules["PySpin"]`` is the stand-in below for the duration of a call.

Usage::

    python3 gen_supplement.py            # regenerate ../fixtures/oracle_supplement.json
    python3 gen_supplement.py --check    # verify the committed file is reproducible
"""
from __future__ import annotations

import datetime
import hashlib
import importlib.util
import ipaddress
import json
import os
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[4]
HEALTH_PY = REPO_ROOT / "multi_camera" / "acquisition" / "health.py"
OUT = HERE.parent / "fixtures" / "oracle_supplement.json"
UTC = datetime.timezone.utc
NOW = datetime.datetime(2026, 4, 22, 12, 0, 0, tzinfo=UTC)
TMP_TOKEN = "<tmp>"


def load_health():
    spec = importlib.util.spec_from_file_location("health_oracle", HEALTH_PY)
    module = importlib.util.module_from_spec(spec)
    sys.modules["health_oracle"] = module
    spec.loader.exec_module(module)
    return module


H = load_health()


# --------------------------------------------------------------------------------------
# Stand-in PySpin (table driven; mirrored by tests/common/fake_spin.rs)
# --------------------------------------------------------------------------------------

class SpinFailure(Exception):
    def __init__(self, message):
        super().__init__(f"Spinnaker: {message} [-1001]")


class _Node:
    def __init__(self, table, spec):
        self.table, self.spec = table, spec


class _Ptr:
    def __init__(self, node, want):
        self.node = node if node is not None and node.spec["type"] == want else None

    def _access(self):
        spec = self.node.spec
        if "access_raises" in spec:
            raise SpinFailure(spec["access_raises"])
        return spec.get("access", "RO")

    def GetValue(self):
        spec = self.node.spec
        if "values" in spec:
            index = self.node.table.selector
            value = spec["values"][index] if 0 <= index < len(spec["values"]) else None
        else:
            value = spec.get("value")
        if value is None:
            raise SpinFailure("read failed")
        return value

    def SetValue(self, value):
        spec = self.node.spec
        if "write_raises" in spec:
            raise SpinFailure(spec["write_raises"])
        self.node.table.selector = value


class _NodeMap:
    def __init__(self, spec):
        self.spec = spec
        self.selector = 0

    def GetNode(self, name):
        if name in self.spec.get("lookup_raises", {}):
            raise SpinFailure(self.spec["lookup_raises"][name])
        node = self.spec["nodes"].get(name)
        return None if node is None else _Node(self, node)


class _Handle:
    def __init__(self, spec):
        self.spec = spec

    def _map(self):
        if "map_raises" in self.spec:
            raise SpinFailure(self.spec["map_raises"])
        return _NodeMap(self.spec)

    GetTLNodeMap = _map
    GetTLDeviceNodeMap = _map


class _List:
    def __init__(self, specs):
        self.items = [_Handle(s) for s in specs]

    def GetSize(self):
        return len(self.items)

    def GetByIndex(self, i):
        return self.items[i]

    def Clear(self):
        self.items = []


def make_pyspin(spin):
    module = types.ModuleType("PySpin")

    class System:
        @staticmethod
        def GetInstance():
            return System()

        def GetInterfaces(self):
            if "interfaces_raises" in spin:
                raise SpinFailure(spin["interfaces_raises"])
            return _List(spin.get("interfaces", []))

        def GetCameras(self):
            if "cameras_raises" in spin:
                raise SpinFailure(spin["cameras_raises"])
            return _List(spin.get("cameras", []))

    module.System = System
    module.CIntegerPtr = lambda node: _Ptr(node, "int")
    module.CStringPtr = lambda node: _Ptr(node, "str")
    module.IsAvailable = lambda ptr: ptr.node is not None and ptr._access() not in ("NI", "NA")
    module.IsReadable = lambda ptr: ptr.node is not None and ptr._access() in ("RO", "RW")
    module.IsWritable = lambda ptr: ptr.node is not None and ptr._access() in ("WO", "RW")
    return module


# --------------------------------------------------------------------------------------
# Sources, recorder, lease file
# --------------------------------------------------------------------------------------

def make_exception(spec):
    cls = spec["class"]
    if cls == "TimeoutExpired":
        return subprocess.TimeoutExpired(spec["cmd"], spec["timeout"])
    if "errno" in spec:
        args = [spec["errno"], os.strerror(spec["errno"])]
        if "filename" in spec:
            args.append(spec["filename"])
        return {"OSError": OSError, "FileNotFoundError": FileNotFoundError,
                "PermissionError": PermissionError}[cls](*args)
    return {"OSError": OSError, "RuntimeError": RuntimeError}[cls](spec["text"])


class Sources:
    """Callables that replay ``case["sources"]`` and complete each entry in place."""

    #: Arguments of the calls that may stay unconsumed (``optional``), which are
    #: therefore written up front instead of being recorded.
    OPTIONAL_ARGS = {"sysctl_int": ["net.core.rmem_max"], "battery_percent": [], "power_profile": [],
                     "camera_enumerator": []}

    def __init__(self, spec):
        self.spec = spec
        self.position = {role: 0 for role in spec}
        #: Set when the case is over: a worker thread that outlived its timeout must
        #: not touch the (already exported) entries any more.
        self.closed = False
        for role, calls in spec.items():
            for entry in calls:
                if entry.get("optional"):
                    entry["args"] = list(self.OPTIONAL_ARGS[role])

    def call(self, role, args, decode=lambda v: v):
        calls = self.spec.get(role)
        if self.closed:
            entry = calls[-1]
            return decode(entry.get("returns"))
        if calls is None or self.position[role] >= len(calls):
            raise AssertionError(f"source {role} called more often than scripted")
        entry = calls[self.position[role]]
        self.position[role] += 1
        assert not entry.get("optional") or entry["args"] == list(args), (role, args)
        entry["args"] = list(args)
        if "delay_s" in entry:
            time.sleep(entry["delay_s"])
        if "raises" in entry:
            exc = make_exception(entry["raises"])
            entry["raises"] = {"class": type(exc).__name__, "text": str(exc)}
            raise exc
        return decode(entry.get("returns"))

    def unconsumed(self):
        return [role for role, calls in self.spec.items()
                if any(not c.get("optional") for c in calls[self.position[role]:])]

    # -- one callable per role -----------------------------------------------------
    def ip_addr_runner(self, interface, timeout_s=1.0):
        return self.call("ip_addr_runner", [interface])

    def camera_enumerator(self):
        return self.call("camera_enumerator", [], lambda v: [H.DetectedCamera(**c) for c in v])

    def wrong_subnet_enumerator(self):
        return self.call("wrong_subnet_enumerator", [], lambda v: [H.WrongSubnetCamera(**c) for c in v])

    def host_interface_network(self, interface):
        return self.call("host_interface_network", [interface],
                         lambda v: None if v is None else ipaddress.IPv4Network(v))

    def link_state(self, interface, timeout_s=1.0):
        return self.call("link_state", [interface], dict)

    def sysctl_int(self, key, timeout_s=1.0):
        return self.call("sysctl_int", [key])

    def ac_online(self):
        return self.call("ac_online", [])

    def battery_percent(self):
        return self.call("battery_percent", [])

    def power_profile(self):
        return self.call("power_profile", [])


MODULE_ROLES = {
    "host_interface_network": "_get_host_interface_network",
    "link_state": "_read_link_state",
    "sysctl_int": "_read_sysctl_int",
    "ac_online": "_read_ac_online",
    "battery_percent": "_read_battery_percent",
    "power_profile": "_read_power_profile",
}


class Unreadable(Exception):
    pass


class FakeCam:
    def __init__(self, spec):
        self._spec = spec

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        entry = self._spec.get(name, {"unreadable": "AttributeError"})
        (kind, value), = entry.items()
        if kind == "unreadable":
            raise Unreadable(name)
        return None if kind == "none" else value


class FakeRecorder:
    def __init__(self, spec):
        self.cams = [FakeCam(c) for c in spec["cams"]]
        if "excluded_serials" in spec:
            ex = spec["excluded_serials"]
            self.excluded_serials = None if ex is None else set(ex)


def materialise_lease(case, tmp):
    lease = case.get("lease_file")
    if lease is None:
        return
    path = Path(lease["path"].replace(TMP_TOKEN, str(tmp)))
    kind = lease["kind"]
    if kind == "missing":
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "dir":
        path.mkdir()
    else:
        path.write_text(lease["text"])
    mtime = datetime.datetime.fromisoformat(lease["mtime"]).timestamp()
    os.utime(path, (mtime, mtime))


def dt(value):
    return datetime.datetime.fromisoformat(value["$datetime"])


def dump(model):
    return None if model is None else json.loads(model.model_dump_json())


# --------------------------------------------------------------------------------------
# Running one case against the oracle
# --------------------------------------------------------------------------------------

def run_case(case):
    function, args = case["function"], case["args"]
    case.setdefault("sources", {})
    case.setdefault("injected", sorted(r for r in case["sources"] if r not in MODULE_ROLES))
    sources = Sources(case["sources"])
    saved = {name: getattr(H, name) for name in MODULE_ROLES.values()}
    saved_pyspin = sys.modules.get("PySpin")
    for role, name in MODULE_ROLES.items():
        setattr(H, name, getattr(sources, role))
    with tempfile.TemporaryDirectory() as tmp:
        materialise_lease(case, tmp)
        untoken = lambda s: s.replace(TMP_TOKEN, tmp)  # noqa: E731
        recorder = FakeRecorder(case["recorder"]) if case.get("recorder") else None
        try:
            if function == "check_host_network":
                result = dump(H.check_host_network(args["interface"]))
            elif function == "check_power":
                result = dump(H.check_power())
            elif function == "check_dhcp_server":
                result = dump(H.check_dhcp_server(
                    mode=args["mode"], lease_file=Path(untoken(args["lease_file"])),
                    interface=args["interface"], expected_interface_ip=args["expected_interface_ip"],
                    ip_addr_runner=sources.ip_addr_runner, now=dt(args["now"])))
            elif function == "check_camera_reachability":
                subnet = args["host_interface_subnet"]
                excluded = args["excluded_serials"]
                result = dump(H.check_camera_reachability(
                    expected_serials=args["expected_serials"], recorder=recorder,
                    minimum_link_speed_mbps=args["minimum_link_speed_mbps"],
                    include_unexpected=args["include_unexpected"],
                    enumerator=sources.camera_enumerator,
                    excluded_serials=None if excluded is None else set(excluded),
                    host_interface_subnet=None if subnet is None else ipaddress.IPv4Network(subnet),
                    wrong_subnet_enumerator=(sources.wrong_subnet_enumerator
                                             if "wrong_subnet_enumerator" in case["sources"] else None)))
            elif function == "run_health_check":
                cfg = dict(args["config"])
                cfg["dhcp_lease_file"] = untoken(cfg["dhcp_lease_file"])
                result = dump(H.run_health_check(
                    config=H.HealthConfig(**cfg), expected_serials=args["expected_serials"],
                    recorder=recorder, recording_state=args["recording_state"],
                    include_unexpected_cameras=args["include_unexpected_cameras"],
                    skip_camera_enumeration=args["skip_camera_enumeration"],
                    ip_addr_runner=sources.ip_addr_runner, camera_enumerator=sources.camera_enumerator,
                    wrong_subnet_enumerator=sources.wrong_subnet_enumerator, now=dt(args["now"])))
            elif function == "_parse_lease_file":
                result = H._parse_lease_file(args["lease_file_text"], dt(args["now"]))
            elif function == "_parse_interface_ipv4":
                result = H._parse_interface_ipv4(args["ip_addr_output"])
            elif function == "_int_to_ipv4":
                result = H._int_to_ipv4(args["value"])
            elif function == "_snapshot_from_recorder":
                result = dump(H._snapshot_from_recorder(FakeCam(case["cam"])))
            elif function == "HealthConfig.from_env":
                result = dump(H.HealthConfig.from_env(args["env"]))
            elif function in ("_default_camera_enumerator", "_default_wrong_subnet_enumerator"):
                sys.modules["PySpin"] = make_pyspin(case["spin"])
                try:
                    result = {"returns": [dump(m) for m in getattr(H, function)()]}
                except SpinFailure as e:
                    result = {"raises": str(e)}
            else:
                raise AssertionError(function)
        finally:
            for name, value in saved.items():
                setattr(H, name, value)
            if saved_pyspin is None:
                sys.modules.pop("PySpin", None)
            else:
                sys.modules["PySpin"] = saved_pyspin
        text = json.dumps(result, ensure_ascii=False).replace(tmp, TMP_TOKEN)
    left = sources.unconsumed()
    sources.closed = True
    assert not left, f"{case['id']}: scripted calls never made: {left}"
    case["result"] = json.loads(text)
    return case


# --------------------------------------------------------------------------------------
# The cases
# --------------------------------------------------------------------------------------

def iso(seconds_before_now=0.0):
    return (NOW - datetime.timedelta(seconds=seconds_before_now)).isoformat()


def now_arg():
    return {"$datetime": NOW.isoformat()}


CASES: list[dict] = []


def add(case_id, function, args=None, **extra):
    assert all(c["id"] != case_id for c in CASES), case_id
    CASES.append({"id": case_id, "function": function, "args": args or {}, **extra})


def host_cases():
    links = {
        "absent": {"present": False, "carrier": None, "mtu": None},
        "up_jumbo": {"present": True, "carrier": True, "mtu": 9000},
        "down_jumbo": {"present": True, "carrier": False, "mtu": 9000},
        "up_1500": {"present": True, "carrier": True, "mtu": 1500},
        "down_1500": {"present": True, "carrier": False, "mtu": 1500},
        "up_unknown_mtu": {"present": True, "carrier": True, "mtu": None},
        "unknown_carrier": {"present": True, "carrier": None, "mtu": 9000},
        "absent_but_fields": {"present": False, "carrier": False, "mtu": 1500},
    }
    rmems = {"ok": 10_000_000, "big": 1_234_567_890, "low": 212_992, "tiny": 999, "zero": 0,
             "negative": -4096, "unreadable": None}
    for lname, link in links.items():
        for rname, rmem in rmems.items():
            add(f"host/{lname}/{rname}", "check_host_network", {"interface": "enp5s0"},
                sources={"link_state": [{"returns": link}], "sysctl_int": [{"returns": rmem}]})
    add("host/odd_interface_name", "check_host_network", {"interface": "eth \"q\"\\é"},
        sources={"link_state": [{"returns": links["down_1500"]}], "sysctl_int": [{"returns": 5}]})


def power_cases():
    for ac in (True, False, None):
        for battery in (None, 0, 12, 100):
            for profile in (None, "performance", "balanced", "power-saver", ""):
                add(f"power/ac={ac}/battery={battery}/profile={profile!r}", "check_power",
                    sources={"ac_online": [{"returns": ac}], "battery_percent": [{"returns": battery}],
                             "power_profile": [{"returns": profile}]})


LIVE = "lease 192.168.1.50 {\n  ends 1 2099/01/01 12:00:00;\n}\n"
EXPIRED = "lease 192.168.1.50 {\n  ends 1 2020/01/01 12:00:00;\n}\n"


def dhcp_cases():
    def case(case_id, *, runner, lease, mode="laptop", interface="enp5s0", expected="192.168.1.1"):
        path = f"{TMP_TOKEN}/dhcp/dhcpd.leases"
        lease_file = {"path": path, **lease}
        sources = {} if runner is None else {"ip_addr_runner": [runner]}
        add(f"dhcp/{case_id}", "check_dhcp_server",
            {"mode": mode, "lease_file": path, "interface": interface,
             "expected_interface_ip": expected, "now": now_arg()},
            lease_file=lease_file, sources=sources)

    ok = {"returns": "    inet 192.168.1.1/24"}
    fresh_live = {"kind": "file", "text": LIVE, "mtime": iso(10)}
    case("runner_file_not_found", lease=fresh_live,
         runner={"raises": {"class": "FileNotFoundError", "errno": 2, "filename": "ip"}})
    case("runner_no_such_device", lease=fresh_live, runner={"raises": {"class": "OSError", "errno": 19}})
    case("runner_permission", lease=fresh_live,
         runner={"raises": {"class": "PermissionError", "errno": 13, "filename": "/usr/sbin/ip"}})
    case("runner_timeout", lease=fresh_live,
         runner={"raises": {"class": "TimeoutExpired", "cmd": ["ip", "-4", "addr", "show", "enp5s0"],
                            "timeout": 1.0}})
    case("runner_plain_oserror", lease=fresh_live, runner={"raises": {"class": "OSError", "text": "boom"}})
    case("no_ipv4", lease=fresh_live, runner={"returns": "3: enp5s0: <NO-CARRIER> mtu 9000\n"})
    case("unexpected_ip", lease=fresh_live, runner={"returns": "    inet 169.254.7.9/16 scope link"})
    case("unexpected_ip_other_expected", lease=fresh_live, runner=ok, expected="10.0.0.1")
    case("no_interface", lease=fresh_live, runner=None, interface=None)
    case("empty_interface", lease=fresh_live, runner=None, interface="")
    case("network_mode", lease={"kind": "missing"}, runner=None, mode="network")
    case("lease_missing", lease={"kind": "missing"}, runner=ok)
    case("lease_missing_and_no_ip", lease={"kind": "missing"}, runner={"returns": ""})
    case("lease_dir_old", lease={"kind": "dir", "mtime": iso(3600)}, runner=ok)
    case("lease_dir_fresh", lease={"kind": "dir", "mtime": iso(5)}, runner=ok)
    case("expired_fresh", lease={"kind": "file", "text": EXPIRED, "mtime": iso(10)}, runner=ok)
    case("expired_stale", lease={"kind": "file", "text": EXPIRED, "mtime": iso(4000)}, runner=ok)
    case("live_stale", lease={"kind": "file", "text": LIVE, "mtime": iso(86400)}, runner=ok)
    case("empty_at_300s", lease={"kind": "file", "text": "", "mtime": iso(300)}, runner=ok)
    case("empty_at_300.5s", lease={"kind": "file", "text": "", "mtime": iso(300.5)}, runner=ok)
    case("empty_at_301s", lease={"kind": "file", "text": "", "mtime": iso(301)}, runner=ok)
    case("empty_subsecond_mtime", lease={"kind": "file", "text": "", "mtime": iso(4000.123456)}, runner=ok)
    case("empty_future_mtime", lease={"kind": "file", "text": "", "mtime": iso(-120)}, runner=ok)
    case("stale_and_wrong_ip", lease={"kind": "file", "text": "", "mtime": iso(4000)},
         runner={"returns": "inet 10.9.8.7/8"})


def parser_cases():
    leases = [
        "",
        LIVE,
        EXPIRED,
        LIVE + EXPIRED + LIVE,
        "lease 1.2.3.4 { ends 3 2026/04/22 12:00:00; }",
        "lease 1.2.3.4 { ends 3 2026/04/22 12:00:01; }",
        "lease 1.2.3.4 { ends 3 2026/4/22 12:0:1; }",
        "lease 1.2.3.4 { ends 3 2026/04/22 11:59:59; }",
        "lease 1.2.3.4 {\n ends 1 2099/01/01 12:00:00;\n abandoned;\n}",
        "lease 1.2.3.4 { binding state abandoned; ends never; }",
        "lease 1.2.3.4 { ends never; }",
        "lease 1.2.3.4 { ends   never; }",
        "lease 1.2.3.4 { endsnever; }",
        "lease 1.2.3.4 { starts 1 2026/01/01 00:00:00; }",
        "lease 1.2.3.4 { ends 1 2099/13/01 12:00:00; }",
        "lease 1.2.3.4 { ends 1 2099/02/30 12:00:00; }",
        "lease 1.2.3.4 { ends 1 2099/01/01 24:00:00; }",
        "lease 1.2.3.4 { ends 1 2099/01/01 12:60:00; }",
        "lease 1.2.3.4 { ends 1 2099/01/01 12:00:60; }",
        "lease 1.2.3.4 { ends 1 0000/01/01 12:00:00; }",
        "lease 1.2.3.4 { ends 1 9999/12/31 23:59:59; }",
        "lease 1.2.3.4 { ends 1 20999/01/01 12:00:00; }",
        "lease 1.2.3.4 { ends 1 2099/001/01 12:00:00; }",
        "lease 1.2.3.4 { ends 1 2099/01/01 12:00:000; }",
        "lease 1.2.3.4 { ends 1 2099/01/01 12:00; }",
        "lease 1.2.3.4 { ends 1 2099/01/01\t\n 1:2:3; }",
        "lease 1.2.3.4 { ends 12 2099/01/01 1:2:3; }",
        "lease 1.2.3.4 { ends 2099/01/01 1:2:3; }",
        "lease 1.2.3.4 { ends 1 2020/01/01 00:00:00; ends never; }",
        "lease 1.2.3.4 { ends soon; ends 1 2099/01/01 00:00:00; }",
        "lease 1.2.3.4 { ends never; ends 1 2020/01/01 00:00:00; }",
        "lease 1.2.3.4 { ends never;",
        "lease host { ends never; }",
        "lease 1.2.3 { ends never; }",
        "lease 1.2.3.4.5 { ends never; }",
        "lease 999.999.999.999 { ends never; }",
        "lease 1.2.3.4{ends never;}",
        "lease\n\t1.2.3.4\n{\nends never;\n}",
        "lease1.2.3.4 { ends never; }",
        "release 1.2.3.4 { ends never; }",
        "lease 1.2.3.4 { uid \"}\"; ends never; }",
        "lease 1.2.3.4 { ends never; } lease 1.2.3.5 { ends never; } lease 1.2.3.6 { abandoned; }",
        "# comment\nserver-duid \"x\";\n\nlease 1.2.3.4 {\n  ends 1 2099/01/01 1:2:3;\n}\nlease 1.2.3.5{ends 2 2099/1/1 1:2:3;}",
        "lease 1.2.3.4 { lease 1.2.3.5 { ends never; } }",
        "lease 1.2.3.4 { ends never; }",
        "lease 1.2.3.4 { ends\x1cnever; }",
        "LEASE 1.2.3.4 { ends never; }",
        "lease 1.2.3.4 { ENDS never; }",
        "lease 1.2.3.4 { tstp 1 2099/01/01 00:00:00; cltt 1 2099/01/01 00:00:00; }",
        "lease 1.2.3.4 { blends 1 2099/01/01 00:00:00; }",
        # `\d` in a str pattern and `int()` take every Unicode decimal digit.
        "lease \uff11.\u0662.3.4 { ends \u0663 \uff12\uff10\uff19\uff19/\u0661/1 1:2:\U0001d7db; }",
        "lease 1.2.3.4 { ends 1 \uff12\uff10\uff12\uff10/01/01 00:00:00; }",
        "lease 1.2.3.4 { ends 1 2099/\u00b2/01 00:00:00; } lease 1.2.3.5 { ends \u2460 2099/01/01 00:00:00; }",
        "lease 1.2.3.4 { ends 1 2099/01/01 00:00:\uff16\uff10; }",
    ]
    for i, text in enumerate(leases):
        add(f"lease/{i:02d}", "_parse_lease_file", {"lease_file_text": text, "now": now_arg()})
    add("lease/now_with_microseconds", "_parse_lease_file",
        {"lease_file_text": "lease 1.2.3.4 { ends 3 2026/04/22 12:00:01; }",
         "now": {"$datetime": "2026-04-22T12:00:00.999999+00:00"}})
    outputs = [
        "", "    inet 192.168.1.1/24 brd 192.168.1.255 scope global enp5s0\n", "inet\t\n 10.0.0.2/8\ninet 10.0.0.3/8",
        "inet6 fe80::1/64", "inet 1.2.3", "inet1.2.3.4", "inet x inet 999.1.2.3456/0", "ininet 1.2.3.4",
        "INET 1.2.3.4", "inet 1.2.3.4.5", "inet  01.002.3.4/0", "inet 1.2.3.4", "inet 1. 2.3.4",
        "3: enp5s0: <BROADCAST> mtu 9000\n    inet 192.168.1.1/24\n    inet 192.168.1.2/24 secondary\n",
        "inet \uff11\uff19\uff12.\u0661\u0666\u0668.1.\U0001d7cf/24", "inet 1.2.3.\u00b2 inet 5.6.7.8",
    ]
    for i, text in enumerate(outputs):
        add(f"ipv4/{i:02d}", "_parse_interface_ipv4", {"ip_addr_output": text})
    for value in (0, 1, 2**32 - 1, 2**32, -1, 2886729729, 2**40):
        add(f"int_to_ipv4/{value}", "_int_to_ipv4", {"value": value})


def env_cases():
    envs = [
        {"DEPLOYMENT_MODE": "  NETWORK "}, {"DEPLOYMENT_MODE": "Laptop"}, {"DEPLOYMENT_MODE": "desktop"},
        {"NETWORK_INTERFACE": "   "}, {"NETWORK_INTERFACE": " enp6s0 "},
        {"DHCP_LEASE_FILE": " /tmp/x/leases ", "DHCP_EXPECTED_INTERFACE_IP": " 10.0.0.1 "},
        {"HEALTH_IDLE_POLL_S": " 15 "}, {"HEALTH_IDLE_POLL_S": "1e-7"}, {"HEALTH_IDLE_POLL_S": "0.1"},
        {"HEALTH_IDLE_POLL_S": ".5"}, {"HEALTH_IDLE_POLL_S": "5."}, {"HEALTH_IDLE_POLL_S": "1_0.5"},
        {"HEALTH_IDLE_POLL_S": "0x10"}, {"HEALTH_IDLE_POLL_S": "_1"}, {"HEALTH_IDLE_POLL_S": "1e"},
        {"HEALTH_IDLE_POLL_S": "-3"}, {"HEALTH_IDLE_POLL_S": "+2.50"}, {"HEALTH_IDLE_POLL_S": "1e16"},
        {"HEALTH_IDLE_POLL_S": "123456789.125"}, {"HEALTH_IDLE_POLL_S": "0.00001"},
        {"HEALTH_IDLE_POLL_S": "1e22"}, {"HEALTH_IDLE_POLL_S": "2e-5"}, {"HEALTH_IDLE_POLL_S": "1__0"},
        {"HEALTH_IDLE_POLL_S": "1 0"}, {"HEALTH_IDLE_POLL_S": "1.5e3"}, {"HEALTH_IDLE_POLL_S": "１５"},
        {"HEALTH_CACHE_TTL_S": "0"}, {"HEALTH_CACHE_TTL_S": "0.25", "HEALTH_IDLE_POLL_S": "bad"},
        {"UNRELATED": "x"},
        {"HEALTH_IDLE_POLL_S": "\u0663.\u0665"}, {"HEALTH_IDLE_POLL_S": "\uff11_\uff15"},
        {"HEALTH_IDLE_POLL_S": "\u00b2"}, {"HEALTH_IDLE_POLL_S": "\u2002\uff17e\uff12\u3000"},
        {"HEALTH_IDLE_POLL_S": "inf"}, {"HEALTH_IDLE_POLL_S": "-Infinity"}, {"HEALTH_IDLE_POLL_S": "NaN"},
        {"HEALTH_IDLE_POLL_S": "1e400"}, {"HEALTH_IDLE_POLL_S": "1e+5"}, {"HEALTH_IDLE_POLL_S": "infinit"},
        {"HEALTH_CACHE_TTL_S": "1.2345e16"}, {"HEALTH_CACHE_TTL_S": "9007199254740993"},
        {"HEALTH_CACHE_TTL_S": "5e-324"}, {"HEALTH_CACHE_TTL_S": "-0.0"}, {"HEALTH_CACHE_TTL_S": "1.5e300"},
        {"HEALTH_CACHE_TTL_S": "0.000015"}, {"HEALTH_CACHE_TTL_S": "1.5e-6"}, {"HEALTH_CACHE_TTL_S": "１。５"},
    ]
    for i, env in enumerate(envs):
        add(f"env/{i:02d}", "HealthConfig.from_env", {"env": env})


def snapshot_cases():
    def cam(serial, ip=None, speed=None, throughput=None):
        spec = {"DeviceSerialNumber": serial}
        for name, value in (("GevCurrentIPAddress", ip), ("GevLinkSpeed", speed),
                            ("DeviceLinkThroughputLimit", throughput)):
            if value is not None:
                spec[name] = value
        return spec

    i = lambda v: {"int": v}  # noqa: E731
    cams = [
        cam({"str": "22315678"}, i(3232235826), i(1_000_000_000), i(125_000_000)),
        cam({"str": ""}), cam({"none": True}), cam({"unreadable": "CameraError"}), cam(i(0)), cam(i(42)),
        cam({"bool": True}), cam({"bool": False}), cam({"float": 1.5}), cam({"float": 0.0}),
        cam({"str": "1"}, {"bool": True}, {"bool": True}, {"bool": True}),
        cam({"str": "1"}, {"float": 3232235826.0}, {"float": 1e9}, {"float": 1.25e8}),
        cam({"str": "1"}, {"str": "192.168.1.5"}, {"str": "1000"}, {"str": "x"}),
        cam({"str": "1"}, i(-1), i(-5), i(-7)), cam({"str": "1"}, i(2**32), i(0), i(0)),
        cam({"str": "1"}, i(0), i(999_999), i(1)), cam({"str": "1"}, i(1), i(100_000_000), i(12_500_000)),
        cam({"str": "1"}, {"none": True}, {"none": True}, {"none": True}),
    ]
    for n, spec in enumerate(cams):
        add(f"snapshot/{n:02d}", "_snapshot_from_recorder", cam=spec)


def camera_cases():
    def case(case_id, expected, *, enumerated=None, recorder=None, wrong=None, subnet=None,
             excluded=None, include_unexpected=False, minimum=1000):
        sources = {}
        if enumerated is not None:
            sources["camera_enumerator"] = [enumerated]
        if wrong is not None:
            sources["wrong_subnet_enumerator"] = [wrong]
        add(f"cameras/{case_id}", "check_camera_reachability",
            {"expected_serials": expected, "minimum_link_speed_mbps": minimum,
             "include_unexpected": include_unexpected, "excluded_serials": excluded,
             "host_interface_subnet": subnet}, recorder=recorder, sources=sources)

    def det(serial, ip=None, speed=None, tput=None):
        return {"serial": serial, "ip": ip, "link_speed_mbps": speed, "link_throughput_bytes_per_sec": tput}

    def held(serial, ip, speed, tput):
        return {"DeviceSerialNumber": {"str": serial}, "GevCurrentIPAddress": {"int": int(ipaddress.IPv4Address(ip))},
                "GevLinkSpeed": {"int": speed}, "DeviceLinkThroughputLimit": {"int": tput}}

    case("sort_order", ["b", "10", "9", "B", "a", "é"],
         enumerated={"returns": [det("9"), det("é"), det("Z"), det("10", speed=10)]}, include_unexpected=True)
    case("duplicates", ["111", "111"], enumerated={"returns": [det("111", speed=100), det("111", speed=1000)]})
    case("excluded", ["111", "222"], enumerated={"returns": [det("111")]}, excluded=["222", "999"])
    case("excluded_detected", ["111"], enumerated={"returns": [det("111"), det("999", speed=100)]},
         excluded=["999"], include_unexpected=True)
    case("minimum_speed", ["1", "2", "3"], minimum=2500,
         enumerated={"returns": [det("1", speed=1000), det("2", speed=2500), det("3", speed=0)]})
    case("outlier_three", ["1", "2", "3"], enumerated={"returns": [
        det("1", tput=125_000_000), det("2", tput=12_500_000), det("3", tput=125_000_000)]})
    case("outlier_even_count", ["1", "2", "3", "4"], enumerated={"returns": [
        det("1", tput=10), det("2", tput=125_000_000), det("3", tput=62_499_999), det("4", tput=62_500_000)]})
    case("outlier_two_only", ["1", "2"], enumerated={"returns": [det("1", tput=1), det("2", tput=125_000_000)]})
    case("outlier_odd_median", ["1", "2", "3"], enumerated={"returns": [
        det("1", tput=3), det("2", tput=7), det("3", tput=7)]})
    case("outlier_negative", ["1", "2", "3"], enumerated={"returns": [
        det("1", tput=-125_000_000), det("2", tput=-3), det("3", tput=-1)]})
    case("outlier_missing_camera", ["1", "2", "3", "4"], enumerated={"returns": [
        det("1", tput=125_000_000), det("2", tput=1_000_000), det("3", tput=125_000_000)]})
    case("off_subnet", ["1", "2", "3", "4", "5"], subnet="192.168.1.0/24", enumerated={"returns": [
        det("1", ip="192.168.1.51"), det("2", ip="169.254.3.4"), det("3", ip="not-an-ip"),
        det("4", ip="192.168.01.5"), det("5", ip="192.168.2.1")]})
    case("off_subnet_slash32", ["1"], subnet="192.168.1.1/32", enumerated={"returns": [det("1", ip="192.168.1.2")]})
    case("off_subnet_slash0", ["1"], subnet="0.0.0.0/0", enumerated={"returns": [det("1", ip="8.8.8.8")]})
    case("wrong_subnet_variants", ["1"], enumerated={"returns": [det("1")]}, wrong={"returns": [
        {"mac": "00:11:22:33:44:55", "current_ip": "169.254.12.7", "model": "Blackfly S"},
        {"mac": "00:11:22:33:44:66", "current_ip": None, "model": None},
        {"mac": "00:11:22:33:44:77", "current_ip": "", "model": ""}]})
    case("wrong_subnet_with_missing", ["1", "2"], enumerated={"returns": [det("1", ip="192.168.1.5", speed=1000)]},
         wrong={"returns": [{"mac": "aa:bb:cc:dd:ee:ff", "current_ip": "10.0.0.1", "model": "M"}]})
    case("wrong_subnet_lost_on_enumeration_failure", ["1"],
         enumerated={"raises": {"class": "RuntimeError", "text": "Spinnaker: bus [-1010]"}},
         wrong={"returns": [{"mac": "aa:bb:cc:dd:ee:ff", "current_ip": "10.0.0.1", "model": "M"}]})
    case("wrong_subnet_not_configured", [], wrong={"returns": [
        {"mac": "aa:bb:cc:dd:ee:ff", "current_ip": None, "model": "M"}]})
    case("held_everything", ["20000001", "20000002", "20000004"], subnet="192.168.1.0/24",
         excluded=["20000004"], include_unexpected=True, recorder={"cams": [
             held("20000001", "192.168.1.51", 1_000_000_000, 125_000_000),
             held("20000002", "192.168.2.52", 100_000_000, 12_500_000),
             held("20000009", "192.168.1.59", 1_000_000_000, 125_000_000),
             {"DeviceSerialNumber": {"unreadable": "CameraError"}}]},
         wrong={"returns": []})
    case("held_all_dead", ["1", "2"], recorder={"cams": [{}, {"DeviceSerialNumber": {"none": True}}]})
    case("held_only_no_expected", [], recorder={"cams": [held("7", "192.168.1.7", 1_000_000_000, 5)]})
    case("empty_enumeration_no_missing_text", ["1"], enumerated={"returns": []})
    case("all_missing_many", ["3", "1", "2"], enumerated={"returns": []})


def config(tmp_name, **overrides):
    cfg = json.loads(H.HealthConfig(dhcp_lease_file=Path(f"/x/{tmp_name}")).model_dump_json())
    cfg["dhcp_lease_file"] = f"{TMP_TOKEN}/{tmp_name}/dhcpd.leases"
    cfg.update(overrides)
    return cfg


def timeout_cases():
    """Each check slow in turn, then all of them: the placeholder sections."""
    def case(case_id, *, slow, cfg=None, recorder=None, mode="laptop", expected=("111",)):
        cfg = config(case_id.replace("/", "_"), deployment_mode=mode, **(cfg or {}))
        slow_s = 0.6

        def entry(role, returns, optional=False):
            e = {"returns": returns}
            if role in slow:
                e["delay_s"] = 2.6 if role == "ac_online" else slow_s
            if optional:
                e["optional"] = True
            return e

        sources = {
            "ip_addr_runner": [entry("ip_addr_runner", "    inet 192.168.1.1/24")],
            "host_interface_network": [entry("host_interface_network", None)],
            "wrong_subnet_enumerator": [entry("wrong_subnet_enumerator", [])],
            "link_state": [entry("link_state", {"present": True, "carrier": True, "mtu": 9000})],
            # Behind a slow link_state the sysctl read happens after the caller gave up.
            "sysctl_int": [entry("sysctl_int", 10_000_000, optional="link_state" in slow)],
            "ac_online": [entry("ac_online", True)],
            "battery_percent": [entry("battery_percent", None, optional="ac_online" in slow)],
            "power_profile": [entry("power_profile", "performance", optional="ac_online" in slow)],
        }
        if mode == "network":
            del sources["ip_addr_runner"]
        if recorder is None:
            sources["camera_enumerator"] = [entry(
                "camera_enumerator",
                [{"serial": s, "ip": None, "link_speed_mbps": 1000, "link_throughput_bytes_per_sec": None}
                 for s in expected],
                optional="wrong_subnet_enumerator" in slow)]
        add(f"timeout/{case_id}", "run_health_check",
            {"config": cfg, "expected_serials": list(expected), "recording_state": "Idle",
             "include_unexpected_cameras": False, "skip_camera_enumeration": False, "now": now_arg()},
            recorder=recorder, sources=sources,
            lease_file={"path": cfg["dhcp_lease_file"], "kind": "file", "text": LIVE, "mtime": iso(10)})

    held = {"cams": [{"DeviceSerialNumber": {"str": "111"}}]}
    case("none", slow=())
    case("dhcp", slow=("ip_addr_runner",), cfg={"dhcp_timeout_s": 0.05})
    case("dhcp_network_mode_fast", slow=(), mode="network")
    case("dhcp_float_text", slow=("ip_addr_runner",), cfg={"dhcp_timeout_s": 0.1 + 0.2})
    case("dhcp_tiny_text", slow=("ip_addr_runner",), cfg={"dhcp_timeout_s": 1e-05})
    case("dhcp_zero", slow=("ip_addr_runner",), cfg={"dhcp_timeout_s": 0.0})
    case("cameras_enumerating", slow=("wrong_subnet_enumerator",), cfg={"camera_timeout_s": 0.125},
         expected=("111", "222"))
    case("cameras_held", slow=("wrong_subnet_enumerator",), cfg={"camera_timeout_s": 0.25}, recorder=held)
    case("host", slow=("link_state",), cfg={"host_network_timeout_s": 0.05})
    case("power", slow=("ac_online",))
    case("all", slow=("ip_addr_runner", "wrong_subnet_enumerator", "link_state", "ac_online"),
         cfg={"dhcp_timeout_s": 0.05, "camera_timeout_s": 0.05, "host_network_timeout_s": 0.05})


def enumerator_cases():
    def n(kind, value=None, **extra):
        spec = {"type": kind, "access": extra.pop("access", "RO"), **extra}
        if value is not None:
            spec["value"] = value
        return spec

    def iface(count=None, selector=True, macs=None, ips=None, models=None, **extra):
        nodes = {}
        if count is not None:
            nodes["IncompatibleDeviceCount"] = count if isinstance(count, dict) else n("int", count)
        if selector:
            nodes["IncompatibleDeviceSelector"] = selector if isinstance(selector, dict) else n("int", 0, access="RW")
        for name, values, kind in (("IncompatibleGevDeviceMACAddress", macs, "int"),
                                   ("IncompatibleGevDeviceIPAddress", ips, "int"),
                                   ("IncompatibleDeviceModelName", models, "str")):
            if values is not None:
                nodes[name] = values if isinstance(values, dict) else {"type": kind, "access": "RO", "values": values}
        return {"nodes": nodes, **extra}

    def ws(case_id, interfaces, **extra):
        add(f"wrong_subnet_enum/{case_id}", "_default_wrong_subnet_enumerator",
            spin={"interfaces": interfaces, **extra})

    ip1, ip2 = int(ipaddress.IPv4Address("169.254.12.7")), int(ipaddress.IPv4Address("10.0.0.9"))
    ws("no_interfaces", [])
    ws("no_count_node", [iface()])
    ws("count_zero", [iface(0)])
    ws("count_negative", [iface(-3)])
    ws("count_not_readable", [iface(n("int", 2, access="WO"), macs=[1, 2])])
    ws("count_not_available", [iface(n("int", 2, access="NA"), macs=[1, 2])])
    ws("count_wrong_type", [iface(n("str", "2"), macs=[1, 2])])
    ws("count_read_fails", [iface(n("int"), macs=[1, 2])])
    ws("count_access_raises", [iface(n("int", 1, access_raises="access denied"), macs=[1])])
    ws("no_selector", [iface(2, selector=False, macs=[1, 2])])
    ws("selector_read_only", [iface(2, selector=n("int", 0, access="RO"), macs=[1, 2])])
    ws("selector_write_only", [iface(1, selector=n("int", 0, access="WO"), macs=[0x2CDDA3112233])])
    ws("selector_write_raises", [iface(2, selector=n("int", 0, access="RW", write_raises="locked"), macs=[1, 2])])
    ws("two_devices", [iface(2, macs=[0x001122334455, 0x001122334466], ips=[ip1, ip2],
                             models=["Blackfly S BFS-PGE-31S4C", "Oryx"])])
    ws("unreadable_ip_and_model", [iface(2, macs=[0x001122334455, 0x001122334466], ips=[ip1, None],
                                         models=[None, "Oryx"])])
    ws("no_ip_or_model_nodes", [iface(1, macs=[0xAABBCCDDEEFF])])
    ws("unreadable_mac_is_skipped", [iface(3, macs=[1, None, 3], ips=[ip1, ip2, ip1])])
    ws("mac_node_wrong_type", [iface(1, macs={"type": "str", "access": "RO", "values": ["aa"]})])
    ws("mac_not_readable", [iface(1, macs={"type": "int", "access": "NA", "values": [5]})])
    ws("mac_formats", [iface(5, macs=[0, 0xFFFFFFFFFFFF, 0x1AABBCCDDEEFF, -1, 0x2CDDA3],
                             ips=[0, 2**32 - 1, 2**32, -1, ip2])])
    ws("count_exceeds_values", [iface(3, macs=[7, 8])])
    ws("several_interfaces", [iface(), iface(1, macs=[0x10], ips=[ip1]), iface(0), iface(1, macs=[0x20], models=["M"])])
    ws("second_interface_map_raises", [iface(1, macs=[0x10]), iface(1, macs=[0x20], map_raises="iface gone")])
    ws("count_lookup_raises", [iface(1, macs=[1], lookup_raises={"IncompatibleDeviceCount": "bad node"})])
    ws("mac_lookup_raises_is_guarded", [iface(1, macs=[1], ips=[ip1],
                                              lookup_raises={"IncompatibleGevDeviceMACAddress": "bad node"})])
    ws("interfaces_raise", [], interfaces_raises="system gone")

    def cam(serial=None, ip=None, speed=None, **extra):
        nodes = {}
        for name, value, kind in (("DeviceSerialNumber", serial, "str"), ("GevDeviceIPAddress", ip, "int"),
                                  ("GevDeviceLinkSpeed", speed, "int")):
            if value is not None:
                nodes[name] = value if isinstance(value, dict) else n(kind, value)
        return {"nodes": nodes, **extra}

    def ce(case_id, cameras, **extra):
        add(f"camera_enum/{case_id}", "_default_camera_enumerator", spin={"cameras": cameras, **extra})

    a = int(ipaddress.IPv4Address("192.168.1.51"))
    ce("none", [])
    ce("two", [cam("20000001", a, 1_000_000_000), cam("20000002", a + 1, 100_000_000)])
    ce("serial_missing_or_empty", [cam(None, a, 1000), cam("", a, 1000), cam("3", a, 1_000_000_000)])
    ce("serial_not_readable", [cam(n("str", "1", access="NA")), cam(n("str", "2", access="WO")),
                               cam(n("int", 3)), cam(n("str")), cam("5")])
    ce("ip_and_speed_variants", [cam("1"), cam("2", -1, 0), cam("3", 2**32, -5), cam("4", 0, 999_999),
                                 cam("5", n("str", "x"), n("int", 1, access="NA")),
                                 cam("6", n("int"), n("int", 2_500_000_000))])
    ce("duplicate_serials", [cam("1", a, 1_000_000_000), cam("1", a + 1, 100_000_000)])
    ce("map_raises", [cam("1"), cam("2", map_raises="device removed")])
    ce("serial_lookup_raises_is_guarded", [cam("1", lookup_raises={"DeviceSerialNumber": "x"}), cam("2")])
    ce("serial_access_raises_is_guarded", [cam(n("str", "1", access_raises="x")), cam("2")])
    ce("cameras_raise", [], cameras_raises="enumeration failed")


def build():
    CASES.clear()
    host_cases()
    power_cases()
    dhcp_cases()
    parser_cases()
    env_cases()
    snapshot_cases()
    camera_cases()
    timeout_cases()
    enumerator_cases()
    cases = [run_case(c) for c in CASES]
    import pydantic

    document = {
        "comment": ("Supplementary health goldens computed by the unmodified Python oracle "
                    "(multi_camera/acquisition/health.py). Generated by "
                    "crates/health/tests/gen/gen_supplement.py; do not edit. PROVISIONAL like the "
                    "B6 set: dev-container library versions (owner decision D11)."),
        "oracle": {"health_py_sha256": hashlib.sha256(HEALTH_PY.read_bytes()).hexdigest(),
                   "python": ".".join(map(str, sys.version_info[:3])), "pydantic": pydantic.VERSION},
        "now": NOW.isoformat(),
        "cases": cases,
    }
    return json.dumps(document, ensure_ascii=False, indent=1) + "\n"


def main(argv):
    text = build()
    if "--check" in argv:
        if OUT.read_text() != text:
            print(f"STALE: {OUT} differs from a fresh generation", file=sys.stderr)
            return 1
        print(f"ok: {OUT} is reproducible ({text.count(chr(10))} lines)")
        return 0
    OUT.write_text(text)
    print(f"wrote {OUT}: {len(json.loads(text)['cases'])} cases")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
