"""The hardware safety gate of one run (plan §9.2, §9.4; WP53).

:class:`Safety` ties the pieces together for a run that touches cameras:

* **Start checks** (:meth:`Safety.start_checks`, once per run): the process is
  not CI and not production, ``MCT_HW_ALLOWLIST`` equals ``ALLOCATION.yaml``,
  now is inside the allocation window, the allocation is exclusive
  (:mod:`config_scan`), and no production endpoint is busy or holds an allocated
  camera (:mod:`prod_endpoints`).  The endpoint states become the poller's baseline.
* **Pre-Init gate** (:meth:`Safety.pre_init_gate`, before every ``Init``; the
  guard calls it): the serial is allowlisted; TL ``DeviceAccessStatus`` is
  ``ReadWrite``; the camera is on the camera NIC's subnet; the NIC receives less
  than 1 MB/s over 5 s; the window and expiry hold; the host network namespace
  shows no production backend and no foreign GVCP socket (:mod:`netns_evidence`);
  the production endpoints are idle; the allocation is still exclusive.  All
  conditions are evaluated and reported; any failure raises :class:`GateFailure`.
* **Post-Init found-state check** (:meth:`Safety.found_state_check`, right after
  ``Init`` and before any write): ``GevSCPSPacketSize`` must read 9000 (unless
  ``allow_packet_size_change`` lists the camera) and ``GevIEEE1588`` must read
  True (unless a ``production_idle_window`` contains now).  Both found values
  are recorded for REPORT / ``ABORTED.json``.  It runs after ``Init`` because
  both are camera nodes that cannot be read before it.
* **PTP gate** (:meth:`Safety.ptp_window_open`): a ``production_idle_window``
  contains now, the allocation allows enabling PTP, and no allowlisted camera
  has read ``Master``.

Host evidence comes through a :class:`HostProbe`.  :class:`LiveProbe` reads the
real host (camera enumeration through the guard, ``/proc``, ``/sys``);
:class:`StaticProbe` returns fixed values for simulations and tests.  Evidence
gathered for one ``Init`` is reused for ``Init`` calls within
``evidence_ttl_s`` (the recorder initialises all cameras of a rig at once, in
parallel); set it to 0 to re-measure for every ``Init``.

Tests: ``pytest rust_acquisition/harness/safety.py``.
"""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rust_acquisition.harness import alloc, config_scan, netns_evidence, prod_endpoints  # noqa: E402

CAMERA_NIC = "enp6s0"
DATA_ROOT = "/data"
PACKET_SIZE = 9000
ACCESS_READ_WRITE = "ReadWrite"
# James 2026-12-09 (D33): Spinnaker 4.2 reports OpenReadOnly before Init on this network even when no host
# holds the control channel (H0 GVCP capture: CCP = 0 on all 25). Init still fails if another host has control.
ACCESS_OK = frozenset({ACCESS_READ_WRITE, "OpenReadOnly"})
EVIDENCE_TTL_S = 5.0
_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class SafetyError(Exception):
    """A hardware run was refused."""


class GateFailure(SafetyError):
    """The pre-Init gate failed; ``checks`` lists every condition."""

    def __init__(self, serial: str, checks: list):
        failed = [f"{c.name} ({c.detail})" for c in checks if not c.ok]
        super().__init__(f"pre-Init gate refused camera {serial}: " + "; ".join(failed))
        self.serial = serial
        self.checks = checks


class FoundStateError(SafetyError):
    """The camera was found in a state the test may not change."""


# --------------------------------------------------------------------------------------
# Environment and paths
# --------------------------------------------------------------------------------------


def refuse_environment(environ: Optional[Mapping[str, str]] = None) -> None:
    """Refuse to run under CI, in production mode, or with the DataJoint guard off."""
    environ = os.environ if environ is None else environ
    if environ.get("CI", "").strip().lower() in ("true", "1", "yes"):
        raise SafetyError("CI=true: hardware harness entrypoints never run under CI")
    if environ.get("MCT_PRODUCTION", "").strip() not in ("", "0"):
        raise SafetyError("MCT_PRODUCTION is set: the test harness never runs in production mode")
    if environ.get("MCT_DATAJOINT", "off").strip() != "off":
        raise SafetyError("MCT_DATAJOINT must be 'off' for harness runs")


def check_output_path(path: str, root: str, configs_dir: str = config_scan.PRODUCTION_CONFIGS,
                      require_under: Optional[str] = DATA_ROOT) -> str:
    """Return the real path of an output location, or refuse it.

    It must be inside ``root``; never inside the production config directory;
    and, on hardware, the root's real path must be under ``/data``
    (``require_under=None`` lifts that for simulations).
    """
    real = os.path.realpath(path)
    if config_scan.under(real, configs_dir):
        raise SafetyError(f"refusing to write under the production config directory {configs_dir}: {path}")
    if not config_scan.under(real, root):
        raise SafetyError(f"{path} is outside the run root {root}")
    if require_under is not None and not config_scan.under(root, require_under):
        raise SafetyError(f"the run root {root} is not under {require_under}")
    return real


def run_dir(root: str, run_id: str, configs_dir: str = config_scan.PRODUCTION_CONFIGS,
            require_under: Optional[str] = DATA_ROOT) -> str:
    """The directory ``<root>/<run_id>`` for one run's outputs (validated, not created)."""
    if not _RUN_ID.match(run_id or ""):
        raise SafetyError(f"{run_id!r} is not a valid run id (letters, digits, '.', '_', '-')")
    return check_output_path(os.path.join(root, run_id), root, configs_dir, require_under)


# --------------------------------------------------------------------------------------
# Host evidence
# --------------------------------------------------------------------------------------


class HostProbe:
    """Where the gate's host evidence comes from."""

    def camera_rows(self) -> dict:
        """``serial -> {"DeviceAccessStatus": ..., "GevDeviceIPAddress": ...}`` for every visible camera."""
        raise NotImplementedError

    def iface_ipv4(self) -> tuple:
        """``(address, netmask)`` of the camera NIC."""
        raise NotImplementedError

    def rx_rate_bps(self) -> float:
        """Bytes per second received on the camera NIC, measured over 5 s."""
        raise NotImplementedError

    def netns(self) -> netns_evidence.NetnsEvidence:
        raise NotImplementedError


class StaticProbe(HostProbe):
    """Fixed evidence (simulations and tests)."""

    def __init__(self, cameras: Mapping[str, Mapping[str, Any]], iface: tuple = ("192.168.1.1", "255.255.255.0"),
                 rx_rate_bps: float = 0.0, netns: Optional[netns_evidence.NetnsEvidence] = None):
        self.cameras = {str(k): dict(v) for k, v in cameras.items()}
        self.iface = tuple(iface)
        self.rate = rx_rate_bps
        self.evidence = netns or netns_evidence.NetnsEvidence()
        self.calls = {"camera_rows": 0, "iface_ipv4": 0, "rx_rate_bps": 0, "netns": 0}

    def camera_rows(self) -> dict:
        self.calls["camera_rows"] += 1
        return {k: dict(v) for k, v in self.cameras.items()}

    def iface_ipv4(self) -> tuple:
        self.calls["iface_ipv4"] += 1
        return self.iface

    def rx_rate_bps(self) -> float:
        self.calls["rx_rate_bps"] += 1
        return self.rate

    def netns(self) -> netns_evidence.NetnsEvidence:
        self.calls["netns"] += 1
        return self.evidence


class LiveProbe(HostProbe):
    """Evidence from the real host: the guarded PySpin system, ``/proc`` and ``/sys``.

    ``list_cameras()`` returns a fresh ``CameraList`` (for example
    ``system.GetCameras``); it is read through ``guard.enumerate_cameras``,
    which never hands out a handle and never calls ``Init``.
    """

    def __init__(self, guard, list_cameras: Callable[[], Any], iface: str = CAMERA_NIC, proc_root: str = "/proc",
                 sys_root: str = "/sys", harness_pids: tuple = (), iface_ipv4: Optional[Callable[[str], tuple]] = None,
                 rate_seconds: float = netns_evidence.RX_IDLE_SECONDS, sleep: Callable[[float], None] = time.sleep):
        self.guard = guard
        self.list_cameras = list_cameras
        self.iface = iface
        self.proc_root, self.sys_root = proc_root, sys_root
        self.harness_pids = tuple(harness_pids)
        self._iface_ipv4 = iface_ipv4 or netns_evidence.iface_ipv4
        self.rate_seconds, self.sleep = rate_seconds, sleep

    def camera_rows(self) -> dict:
        cameras = self.list_cameras()
        try:
            rows = self.guard.enumerate_cameras(cameras)
        finally:
            cameras.Clear()
        return {str(row["serial"]): row for row in rows if row.get("serial")}

    def iface_ipv4(self) -> tuple:
        return self._iface_ipv4(self.iface)

    def rx_rate_bps(self) -> float:
        return netns_evidence.measure_rate(self.iface, "rx_bytes", self.rate_seconds, self.sys_root, self.sleep)

    def netns(self) -> netns_evidence.NetnsEvidence:
        return netns_evidence.collect(self.harness_pids, self.proc_root)


# --------------------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GateCheck:
    name: str
    ok: bool
    detail: str = ""

    def as_json(self) -> dict:
        return dict(vars(self))


@dataclass
class _Evidence:
    """Host evidence shared by the ``Init`` calls of one burst."""

    taken: float
    checks: list = field(default_factory=list)
    cameras: dict = field(default_factory=dict)
    iface: Optional[tuple] = None


class Safety:
    """The gate state of one hardware (or simulated) run."""

    def __init__(self, allocation: alloc.Allocation, probe: HostProbe,
                 environ: Optional[Mapping[str, str]] = None, now: Callable[[], Any] = alloc.utcnow,
                 configs_dir: str = config_scan.PRODUCTION_CONFIGS,
                 fetch: prod_endpoints.Fetch = prod_endpoints.fetch_state, evidence_ttl_s: float = EVIDENCE_TTL_S,
                 require_access_status: bool = True, clock: Callable[[], float] = time.monotonic):
        self.allocation = allocation
        self.probe = probe
        self.environ = os.environ if environ is None else environ
        self.now = now
        self.configs_dir = configs_dir
        self.fetch = fetch
        self.evidence_ttl_s = evidence_ttl_s
        #: False only for simulations whose fake cameras have no ``DeviceAccessStatus`` node.
        self.require_access_status = require_access_status
        self.clock = clock
        self.ptp_watchdog = None
        self.endpoint_baseline: list = []
        #: serial -> the found ``GevSCPSPacketSize`` / ``GevIEEE1588`` (for REPORT and ABORTED.json)
        self.found_state: dict = {}
        self.gate_log: list = []
        self.exclusivity: Optional[config_scan.Exclusivity] = None
        self._evidence: Optional[_Evidence] = None
        self._lock = threading.Lock()

    # -- once per run ---------------------------------------------------------------------

    def start_checks(self) -> dict:
        """Everything that must hold before a run starts; raises on the first refusal."""
        refuse_environment(self.environ)
        self.allocation.check_allowlist(self.environ)
        self.allocation.check_time(self.now())
        self.exclusivity = config_scan.check_exclusivity(self.allocation, self.now(), self.configs_dir)
        try:
            self.endpoint_baseline = prod_endpoints.check_endpoints(self.allocation, self.configs_dir, self.fetch)
        except prod_endpoints.EndpointAbort as exc:
            raise SafetyError(f"production endpoints: {exc}") from exc
        return {"exclusivity": self.exclusivity.as_json(),
                "endpoints": [state.as_json() for state in self.endpoint_baseline]}

    # -- before every Init ----------------------------------------------------------------

    def _host_evidence(self) -> _Evidence:
        """The conditions that do not depend on the serial (shared within the TTL)."""
        with self._lock:
            cached = self._evidence
            if cached is not None and self.clock() - cached.taken < self.evidence_ttl_s:
                return cached
            evidence = _Evidence(taken=self.clock())
            checks = evidence.checks

            def run(name: str, body: Callable[[], Optional[str]]) -> None:
                try:
                    problem = body()
                except Exception as exc:  # noqa: BLE001 - evidence that cannot be gathered is a failure
                    problem = f"{type(exc).__name__}: {exc}"
                checks.append(GateCheck(name, problem is None, problem or "ok"))

            def allocation_time() -> Optional[str]:
                self.allocation.check_allowlist(self.environ)
                self.allocation.check_time(self.now())
                return None

            def rx_idle() -> Optional[str]:
                rate = self.probe.rx_rate_bps()
                limit = netns_evidence.RX_IDLE_LIMIT_BPS
                return None if rate < limit else f"the camera NIC receives {rate:.0f} B/s (limit {limit} B/s)"

            def host_netns() -> Optional[str]:
                found = self.probe.netns()
                return None if found.ok else "; ".join(found.violations)

            def endpoints() -> Optional[str]:
                prod_endpoints.check_endpoints(self.allocation, self.configs_dir, self.fetch)
                return None

            def exclusive() -> Optional[str]:
                config_scan.check_exclusivity(self.allocation, self.now(), self.configs_dir)
                return None

            def enumerate_cameras() -> Optional[str]:
                evidence.cameras = self.probe.camera_rows()
                evidence.iface = self.probe.iface_ipv4()
                return None

            run("allocation-window", allocation_time)
            run("nic-idle", rx_idle)
            run("host-netns", host_netns)
            run("production-endpoints", endpoints)
            run("allocation-exclusive", exclusive)
            run("camera-enumeration", enumerate_cameras)
            self._evidence = evidence
            return evidence

    def gate_checks(self, serial: str) -> list:
        """Evaluate every pre-Init condition for ``serial`` (no exception for a failed check)."""
        serial = str(serial)
        checks = [GateCheck("allowlisted", serial in self.allocation.serials,
                            "ok" if serial in self.allocation.serials else "the serial is not in the allocation")]
        evidence = self._host_evidence()
        checks.extend(evidence.checks)
        row = evidence.cameras.get(serial)
        if row is None:
            checks.append(GateCheck("device-access-status", False, "the camera is not enumerated"))
            checks.append(GateCheck("camera-subnet", False, "the camera is not enumerated"))
        else:
            status = row.get("DeviceAccessStatus")
            if status is None and not self.require_access_status:
                checks.append(GateCheck("device-access-status", True, "not readable (simulation)"))
            else:
                ok = isinstance(status, str) and status in ACCESS_OK
                checks.append(GateCheck("device-access-status", ok,
                                        "ok" if ok else
                                        f"reads {status!r}, not one of {sorted(ACCESS_OK)}: another host may own it"))
            address = row.get("GevDeviceIPAddress")
            on_subnet = evidence.iface is not None and netns_evidence.same_subnet(address, *evidence.iface)
            checks.append(GateCheck("camera-subnet", on_subnet,
                                    "ok" if on_subnet else f"address {address!r} is not on {evidence.iface}"))
        return checks

    def pre_init_gate(self, serial: str) -> list:
        """The pre-Init gate; raises :class:`GateFailure` unless every condition holds."""
        checks = self.gate_checks(serial)
        ok = all(check.ok for check in checks)
        self.gate_log.append({"serial": str(serial), "at": self.now().isoformat(), "ok": ok,
                              "checks": [check.as_json() for check in checks]})
        if not ok:
            raise GateFailure(str(serial), checks)
        return checks

    # -- right after Init -----------------------------------------------------------------

    def found_state_check(self, serial: str, read: Callable[[str], Any]) -> dict:
        """Read and judge ``GevSCPSPacketSize`` and ``GevIEEE1588`` before any write."""
        serial = str(serial)
        found = {"GevSCPSPacketSize": read("GevSCPSPacketSize"), "GevIEEE1588": read("GevIEEE1588"),
                 "packet_size_change_allowed": False, "at": self.now().isoformat()}
        self.found_state[serial] = found
        problems = []
        packet = found["GevSCPSPacketSize"]
        if isinstance(packet, bool) or packet != PACKET_SIZE:
            if packet is not None and serial in self.allocation.allow_packet_size_change:
                found["packet_size_change_allowed"] = True  # recorded, and not restored
            else:
                problems.append(f"GevSCPSPacketSize is {packet!r}, not {PACKET_SIZE} "
                                "(and the camera is not in allow_packet_size_change)")
        ptp = found["GevIEEE1588"]
        if ptp is not True and not (ptp is False and self.ptp_window_open()):
            problems.append(f"GevIEEE1588 is {ptp!r}; enabling it needs a production_idle_window that contains now")
        if problems:
            raise FoundStateError(f"camera {serial} found state: " + "; ".join(problems))
        return found

    # -- PTP ------------------------------------------------------------------------------

    def ptp_window_open(self) -> bool:
        """True if PTP-affecting operations are allowed now (plan §9.3 PTP gate)."""
        if not self.allocation.allow_ptp_enable or not self.allocation.in_idle_window(self.now()):
            return False
        return not (self.ptp_watchdog is not None and self.ptp_watchdog.master_seen)

    # -- wiring ---------------------------------------------------------------------------

    def attach(self, guard) -> None:
        """Install the gate, the found-state check and the PTP gate on a :class:`pyspin_guard.Guard`."""
        guard.add_pre_init(self.pre_init_gate)
        guard.add_post_init(lambda serial, camera: self.found_state_check(
            serial, lambda name: guard.read_node(camera.GetNodeMap(), name)))
        guard.set_ptp_window(self.ptp_window_open)

    def report(self) -> dict:
        return {"allocation": self.allocation.as_json(), "found_state": self.found_state, "gate": self.gate_log,
                "exclusivity": self.exclusivity.as_json() if self.exclusivity else None,
                "endpoint_baseline": [state.as_json() for state in self.endpoint_baseline]}


# --------------------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------------------

_A, _B = "24000001", "24000002"
_ENV = {alloc.ALLOWLIST_ENV: f"{_A},{_B}"}


def _cameras(**overrides) -> dict:
    rows = {_A: {"DeviceAccessStatus": "ReadWrite", "GevDeviceIPAddress": "192.168.1.11"},
            _B: {"DeviceAccessStatus": "ReadWrite", "GevDeviceIPAddress": 0xC0A8010C}}
    for serial, change in overrides.items():
        rows[serial].update(change)
    return rows


def _safety(tmp_path, probe=None, allocation=None, environ=None, now=None, **kwargs) -> Safety:
    configs = tmp_path / "configs"
    if not configs.exists():
        config_scan._write_config(configs / "other_lab.yaml", ["5", "6"])
    return Safety(allocation or alloc.parse_allocation(alloc.example_allocation()),
                  probe or StaticProbe(_cameras()), environ=_ENV if environ is None else environ,
                  now=now or (lambda: alloc._T0), configs_dir=str(configs), **kwargs)


def _failed(error: GateFailure) -> list:
    return [check.name for check in error.checks if not check.ok]


def test_environment_refusals():
    import pytest

    refuse_environment({})
    refuse_environment({"CI": "false", "MCT_PRODUCTION": "0", "MCT_DATAJOINT": "off"})
    for env, text in (({"CI": "true"}, "CI=true"), ({"CI": "TRUE"}, "CI=true"), ({"CI": "1"}, "CI=true"),
                      ({"MCT_PRODUCTION": "1"}, "production mode"), ({"MCT_DATAJOINT": "on"}, "MCT_DATAJOINT")):
        with pytest.raises(SafetyError, match=text):
            refuse_environment(env)


def test_output_paths(tmp_path):
    import pytest

    root, configs = str(tmp_path / "root"), str(tmp_path / "configs")
    os.makedirs(root)
    os.makedirs(configs)
    assert run_dir(root, "h1-run_01", configs, require_under=None) == os.path.realpath(os.path.join(root, "h1-run_01"))
    for bad in ("", "../x", "a/b", ".hidden", "x" * 80):
        with pytest.raises(SafetyError, match="not a valid run id"):
            run_dir(root, bad, configs, require_under=None)
    with pytest.raises(SafetyError, match="outside the run root"):
        check_output_path(str(tmp_path / "elsewhere"), root, configs, require_under=None)
    with pytest.raises(SafetyError, match="production config directory"):
        check_output_path(os.path.join(configs, "out"), configs, configs, require_under=None)
    os.symlink(configs, os.path.join(root, "sneaky"))
    with pytest.raises(SafetyError, match="production config directory"):
        check_output_path(os.path.join(root, "sneaky", "out"), root, configs, require_under=None)
    # On hardware the root must be under /data; the real /configs is refused by default.
    with pytest.raises(SafetyError, match="not under /data"):
        run_dir(root, "run1", configs)
    with pytest.raises(SafetyError, match="production config directory /configs"):
        check_output_path("/configs/out", "/configs")
    assert run_dir("/data/rust_acq_tests", "run1") == "/data/rust_acq_tests/run1"


def test_start_checks_pass_and_refuse(tmp_path):
    import pytest

    assert _safety(tmp_path).start_checks()["exclusivity"]["basis"] == "no-production-config"
    with pytest.raises(SafetyError, match="CI=true"):
        _safety(tmp_path, environ=dict(_ENV, CI="true")).start_checks()
    with pytest.raises(alloc.AllocationError, match="does not equal"):
        _safety(tmp_path, environ={alloc.ALLOWLIST_ENV: _A}).start_checks()
    with pytest.raises(alloc.AllocationError, match="is not set"):
        _safety(tmp_path, environ={}).start_checks()
    import datetime

    with pytest.raises(alloc.AllocationError, match="outside the allocation window"):
        _safety(tmp_path, now=lambda: alloc._T0 + datetime.timedelta(hours=10)).start_checks()
    config_scan._write_config(tmp_path / "configs" / "prod.yaml", [_A, "77"])
    with pytest.raises(config_scan.ExclusivityError, match="prod.yaml"):
        _safety(tmp_path).start_checks()
    window = {"start": "2026-12-10T11:00:00+00:00", "end": "2026-12-10T13:00:00+00:00"}
    acked = alloc.parse_allocation(alloc.example_allocation(
        rigs_offline_ack=[{"endpoint": "local", "acknowledged_by": "owner", "window": window}]))
    assert _safety(tmp_path, allocation=acked).start_checks()["exclusivity"]["basis"] == "rigs-offline-ack"


def test_start_checks_poll_production_endpoints(tmp_path):
    import pytest

    with prod_endpoints.FakeBackend(status="Idle", config="other_lab.yaml") as backend:
        allocation = alloc.parse_allocation(alloc.example_allocation(
            production_endpoints=[{"url": backend.url, "name": "lab-a", "required": True}]))
        safety = _safety(tmp_path, allocation=allocation)
        assert safety.start_checks()["endpoints"][0]["current_config"] == "other_lab.yaml"
        assert [s.name for s in safety.endpoint_baseline] == ["lab-a"]
        backend.status = "Recording"
        with pytest.raises(SafetyError, match="production endpoints: endpoint lab-a is busy"):
            _safety(tmp_path, allocation=allocation).start_checks()
        # ... and the gate itself re-reads the endpoints before every Init.
        with pytest.raises(GateFailure) as info:
            safety.pre_init_gate(_A)
        assert _failed(info.value) == ["production-endpoints"]
        assert set(backend.requests) == {("GET", prod_endpoints.STATUS_PATH), ("GET", prod_endpoints.CONFIG_PATH)}


def test_pre_init_gate_passes_and_reports_every_condition(tmp_path):
    safety = _safety(tmp_path)
    checks = safety.pre_init_gate(_A)
    assert [c.name for c in checks] == ["allowlisted", "allocation-window", "nic-idle", "host-netns",
                                        "production-endpoints", "allocation-exclusive", "camera-enumeration",
                                        "device-access-status", "camera-subnet"]
    assert all(c.ok for c in checks) and safety.gate_log[-1]["ok"] and safety.gate_log[-1]["serial"] == _A
    safety.pre_init_gate(_B)  # the integer form of GevDeviceIPAddress


def test_pre_init_gate_fails_each_condition(tmp_path):
    import datetime

    import pytest

    def failing(**kwargs) -> list:
        safety = _safety(tmp_path, **kwargs)
        with pytest.raises(GateFailure) as info:
            safety.pre_init_gate(kwargs.pop("serial", _A))
        assert not safety.gate_log[-1]["ok"]
        return _failed(info.value)

    safety = _safety(tmp_path)
    with pytest.raises(GateFailure, match="not in the allocation") as info:
        safety.pre_init_gate("777")
    assert _failed(info.value) == ["allowlisted", "device-access-status", "camera-subnet"]
    for status in ("ReadOnly", "NoAccess", "Busy", None, 1):
        assert failing(probe=StaticProbe(_cameras(**{_A: {"DeviceAccessStatus": status}}))) == [
            "device-access-status"], status
    assert failing(probe=StaticProbe(_cameras(**{_A: {"GevDeviceIPAddress": "169.254.7.7"}}))) == ["camera-subnet"]
    assert failing(probe=StaticProbe(_cameras(**{_A: {"GevDeviceIPAddress": None}}))) == ["camera-subnet"]
    assert failing(probe=StaticProbe({_B: _cameras()[_B]})) == ["device-access-status", "camera-subnet"]
    assert failing(probe=StaticProbe(_cameras(), rx_rate_bps=1_000_000.0)) == ["nic-idle"]
    _safety(tmp_path, probe=StaticProbe(_cameras(), rx_rate_bps=999_999.0)).pre_init_gate(_A)  # just under 1 MB/s
    busy = netns_evidence.NetnsEvidence(violations=["tcp: LISTEN socket on 0.0.0.0:8000"])
    assert failing(probe=StaticProbe(_cameras(), netns=busy)) == ["host-netns"]
    assert failing(now=lambda: alloc._T0 + datetime.timedelta(days=2)) == ["allocation-window"]
    assert failing(environ={alloc.ALLOWLIST_ENV: _A}) == ["allocation-window"]
    # Evidence that cannot be gathered is a failure, not a pass.

    class Broken(StaticProbe):
        def rx_rate_bps(self):
            raise netns_evidence.EvidenceError("cannot read rx_bytes")

        def netns(self):
            raise netns_evidence.EvidenceError("cannot read /proc/net/tcp")

    assert failing(probe=Broken(_cameras())) == ["nic-idle", "host-netns"]
    # A production config that appears mid-run with an allocated camera fails the next Init.
    safety = _safety(tmp_path, evidence_ttl_s=0)
    safety.pre_init_gate(_A)
    config_scan._write_config(tmp_path / "configs" / "new_prod.yaml", [_B])
    with pytest.raises(GateFailure) as info:
        safety.pre_init_gate(_A)
    assert _failed(info.value) == ["allocation-exclusive"]


def test_access_status_may_be_unknown_only_in_simulation(tmp_path):
    import pytest

    probe = StaticProbe(_cameras(**{_A: {"DeviceAccessStatus": None}}))
    with pytest.raises(GateFailure):
        _safety(tmp_path, probe=probe).pre_init_gate(_A)
    checks = _safety(tmp_path, probe=probe, require_access_status=False).pre_init_gate(_A)
    assert [c.detail for c in checks if c.name == "device-access-status"] == ["not readable (simulation)"]
    wrong = StaticProbe(_cameras(**{_A: {"DeviceAccessStatus": "ReadOnly"}}))
    with pytest.raises(GateFailure):
        _safety(tmp_path, probe=wrong, require_access_status=False).pre_init_gate(_A)


def test_evidence_is_shared_within_the_ttl_and_refreshed_after(tmp_path):
    now = [0.0]
    probe = StaticProbe(_cameras())
    safety = _safety(tmp_path, probe=probe, clock=lambda: now[0], evidence_ttl_s=5.0)
    safety.pre_init_gate(_A)
    safety.pre_init_gate(_B)
    assert probe.calls == {"camera_rows": 1, "iface_ipv4": 1, "rx_rate_bps": 1, "netns": 1}
    now[0] = 5.0
    safety.pre_init_gate(_A)
    assert probe.calls["rx_rate_bps"] == 2 and probe.calls["netns"] == 2
    every = _safety(tmp_path, probe=StaticProbe(_cameras()), evidence_ttl_s=0)
    every.pre_init_gate(_A)
    every.pre_init_gate(_B)
    assert every.probe.calls["rx_rate_bps"] == 2


def test_found_state_check(tmp_path):
    import pytest

    def reader(packet, ptp):
        return {"GevSCPSPacketSize": packet, "GevIEEE1588": ptp}.get

    safety = _safety(tmp_path)
    found = safety.found_state_check(_A, reader(9000, True))
    assert found["GevSCPSPacketSize"] == 9000 and found["GevIEEE1588"] is True
    for packet in (1500, 1400, 8999, None, True):
        with pytest.raises(FoundStateError, match="GevSCPSPacketSize is"):
            safety.found_state_check(_A, reader(packet, True))
        assert safety.found_state[_A]["GevSCPSPacketSize"] == packet, "the found value is recorded on failure too"
    with pytest.raises(FoundStateError, match="GevIEEE1588 is False"):
        safety.found_state_check(_A, reader(9000, False))
    with pytest.raises(FoundStateError, match="GevIEEE1588 is None"):
        safety.found_state_check(_A, reader(9000, None))
    with pytest.raises(FoundStateError, match="GevSCPSPacketSize.*GevIEEE1588"):
        safety.found_state_check(_A, reader(1500, False))

    # allow_packet_size_change: recorded and accepted for the listed camera only.
    allowed = _safety(tmp_path, allocation=alloc.parse_allocation(
        alloc.example_allocation(allow_packet_size_change=[_A])))
    assert allowed.found_state_check(_A, reader(1500, True))["packet_size_change_allowed"] is True
    with pytest.raises(FoundStateError):
        allowed.found_state_check(_B, reader(1500, True))
    with pytest.raises(FoundStateError):
        allowed.found_state_check(_A, reader(None, True))

    # GevIEEE1588 False is acceptable only inside a production_idle_window (with allow_ptp_enable).
    window = {"start": "2026-12-10T11:00:00+00:00", "end": "2026-12-10T13:00:00+00:00"}
    idle = _safety(tmp_path, allocation=alloc.parse_allocation(
        alloc.example_allocation(production_idle_window=window, allow_ptp_enable=True)))
    assert idle.ptp_window_open() and idle.found_state_check(_A, reader(9000, False))["GevIEEE1588"] is False
    no_permission = _safety(tmp_path, allocation=alloc.parse_allocation(
        alloc.example_allocation(production_idle_window=window)))
    assert not no_permission.ptp_window_open()
    import datetime

    later = _safety(tmp_path, allocation=idle.allocation, now=lambda: alloc._T0 + datetime.timedelta(hours=3))
    assert not later.ptp_window_open()
    # A camera that read Master closes the PTP gate even inside the window.
    import types

    idle.ptp_watchdog = types.SimpleNamespace(master_seen=True)
    assert not idle.ptp_window_open()
    with pytest.raises(FoundStateError):
        idle.found_state_check(_A, reader(9000, False))


def test_attach_wires_the_gate_into_the_guard(tmp_path):
    """Counting double: the gate runs before Init, the found-state check after it and before any
    write, and a failing found state leaves the camera released with zero writes."""
    import pytest

    from rust_acquisition.harness import pyspin_guard

    with pyspin_guard._Rig() as rig:
        probe = StaticProbe(_cameras())
        safety = _safety(tmp_path, probe=probe)
        safety.attach(rig.guard)
        found = {"GevSCPSPacketSize": 9000, "GevIEEE1588": True}
        rig.guard.read_node = lambda nodemap, name: found[name]
        camera = rig.camera(_A)
        assert safety.gate_log[-1]["ok"] and safety.found_state[_A]["GevSCPSPacketSize"] == 9000
        assert rig.guard.held == {_A}
        with pytest.raises(pyspin_guard.GuardDenied, match="ptp_window"):
            camera.GevIEEE1588.SetValue(True)
        # Found at 1500: DeInit, no writes.
        found["GevSCPSPacketSize"] = 1500
        with pytest.raises(FoundStateError, match="1500"):
            rig.camera(_B)
        assert [op["op"] for op in rig.module.device_ops] == ["Init", "Init", "DeInit"] and rig.writes() == []
        assert safety.found_state[_B]["GevSCPSPacketSize"] == 1500 and rig.guard.held == {_A}
        # A failing gate: Init never reaches the camera.
        found["GevSCPSPacketSize"] = 9000
        probe.rate = 5e6
        safety._evidence = None
        with pytest.raises(GateFailure, match="nic-idle"):
            rig.camera(_B)
        assert [op["op"] for op in rig.module.device_ops] == ["Init", "Init", "DeInit"]
        assert "pre-Init gate" in [e for e in rig.guard.log if e["decision"] == "deny"][-1]["reason"]
        assert set(safety.report()) == {"allocation", "found_state", "gate", "exclusivity", "endpoint_baseline"}


def test_live_probe_on_fixtures_and_the_fake(tmp_path):
    """LiveProbe against fixture /proc and /sys trees and the fake PySpin system (no real host state)."""
    import pytest

    from rust_acquisition.harness import pyspin_guard

    fake = pyspin_guard._fake_world([_A, _B, "24009999"])
    guard = pyspin_guard.install(fake, pyspin_guard.GuardConfig(allowlist={_A, _B}))
    try:
        system = fake.System.GetInstance()
        proc = netns_evidence.make_proc(tmp_path / "proc")
        sysfs = netns_evidence.make_sys(tmp_path / "sys", rx_bytes=1000)
        slept = []
        probe = LiveProbe(guard, system.GetCameras, proc_root=proc, sys_root=sysfs,
                          iface_ipv4=lambda iface: ("192.168.1.1", "255.255.255.0"), sleep=slept.append)
        rows = probe.camera_rows()
        assert sorted(rows) == sorted([_A, _B, "24009999"]) and rows[_A]["DeviceAccessStatus"] is None
        assert netns_evidence.same_subnet(rows[_A]["GevDeviceIPAddress"], *probe.iface_ipv4())
        assert probe.netns().ok
        # The fixture counter does not grow: rate 0 after one 5 s wait (injected sleep; clock advances anyway).
        assert probe.rx_rate_bps() == 0.0 and slept == [5.0]
        device_ops = [e["op"] for e in fake.control.oplog.snapshot()]
        assert "Init" not in device_ops and not any(op in ("write", "write_int", "exec") for op in device_ops)

        safety = _safety(tmp_path, probe=probe, require_access_status=False)
        safety.pre_init_gate(_A)
        busy = netns_evidence.make_proc(tmp_path / "proc-busy", tcp=netns_evidence._tcp_row(8000))
        probe.proc_root = busy
        safety._evidence = None
        with pytest.raises(GateFailure, match="host-netns.*:8000"):
            safety.pre_init_gate(_A)
        system.ReleaseInstance()
    finally:
        guard.uninstall()


if __name__ != "rust_acquisition.harness.safety":  # collected by path (pytest) or run as a script
    import importlib as _importlib

    globals().update(vars(_importlib.import_module("rust_acquisition.harness.safety")))
