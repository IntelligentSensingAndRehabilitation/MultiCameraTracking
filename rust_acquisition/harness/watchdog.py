"""Run watchdog: the PTP rules and the abort conditions (plan §9.3 "PTP gate", §9.5; WP53).

PTP watchdog (:class:`PtpWatchdog`)
-----------------------------------
All cameras on the segment share one IEEE1588 domain, so a test camera that
becomes grandmaster steps production's time base.  The watchdog makes **no
extra GVCP reads during a recorded run**; it

* reads every allowlisted camera's ``GevIEEE1588Status`` and latched offset
  **between runs** (cameras held, not streaming) - :func:`read_ptp` is the one
  code path for that, on the Python reference's ``simple_pyspin`` cameras;
* after a run, checks the offsets the engine read anyway
  (``ptp_offset_start`` / ``ptp_offset_end``) - :meth:`PtpWatchdog.check_run`.

It reports a violation if an allowlisted camera reads ``Master``, if its status
is anything but ``Slave``, or if ``|offset|`` is above 1 ms.  **Convergence
gate:** after an IEEE1588 enable, the offset rule is ignored for that camera
until 3 consecutive between-run samples are below 1 ms; the status rules apply
throughout.  Every read time is kept in :attr:`PtpWatchdog.samples`.

Abort conditions (:class:`Watchdog`)
------------------------------------
A :class:`Watchdog` runs named checks at their own intervals and latches the
first failure: it calls ``on_abort(reason)`` once.  The builders below cover
the §9.5 list that needs no camera access: NIC receive rate above
``1.25 x expected + baseline``, ``rx_dropped`` growth above 1000 per 10 s,
``/data`` free space below 50 GB, allocation expiry, new ``:8000`` activity in
the host network namespace, and a ``DeviceAccessStatus`` change.  Production
endpoints are polled by :class:`prod_endpoints.EndpointPoller`, which reports
into the same :meth:`Watchdog.abort`.  Stream-counter checks for the H4/H9
ramps are further :class:`Check` objects supplied by those harnesses.

:func:`write_aborted_json` writes ``ABORTED.json``.

Tests: ``pytest rust_acquisition/harness/watchdog.py``.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rust_acquisition.harness import alloc  # noqa: E402

PTP_OFFSET_LIMIT_NS = 1_000_000
CONVERGENCE_SAMPLES = 3
STATUS_SLAVE = "Slave"
STATUS_MASTER = "Master"
MIN_FREE_BYTES = 50 * 1000**3
RX_DROPPED_LIMIT = 1000
RX_DROPPED_WINDOW_S = 10.0
NETNS_INTERVAL_S = 10.0
ABORTED_NAME = "ABORTED.json"


class WatchdogAbort(Exception):
    """A watchdog rule was violated; the run must stop, restore and release."""


# --------------------------------------------------------------------------------------
# PTP
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PtpReading:
    """One between-run read of a camera's PTP state."""

    status: Optional[str]
    offset_ns: Optional[int]


def read_ptp(cameras: Mapping[str, Any]) -> dict:
    """Read ``GevIEEE1588Status`` and the latched offset of each ``simple_pyspin`` camera.

    The same three accesses the recorder makes for its own level-1 offsets
    (``GevIEEE1588DataSetLatch``, then ``GevIEEE1588OffsetFromMasterLatched``),
    plus the status.  Call it only between runs.  A camera that cannot be read
    yields a reading with ``None`` fields, which the watchdog treats as a violation.
    """
    readings = {}
    for serial, camera in cameras.items():
        status = offset = None
        try:
            status = str(camera.GevIEEE1588Status)
            camera.GevIEEE1588DataSetLatch()
            offset = int(camera.GevIEEE1588OffsetFromMasterLatched)
        except Exception:  # noqa: BLE001 - reported as an unreadable camera
            pass
        readings[str(serial)] = PtpReading(status, offset)
    return readings


class PtpWatchdog:
    """The PTP rules with the convergence gate (see the module text)."""

    def __init__(self, serials: Iterable[str], limit_ns: int = PTP_OFFSET_LIMIT_NS,
                 convergence_samples: int = CONVERGENCE_SAMPLES, clock: Callable[[], float] = time.time,
                 allow_master: Iterable[str] = ()):
        self.serials = sorted({str(s) for s in serials})
        #: Cameras that may read ``Master`` (``--allow-ptp-master``: an explicit, logged override
        #: by the rig's owner).  Empty by default: every Master is a violation.
        self.allow_master = frozenset(str(s) for s in allow_master)
        #: The allowed cameras that did read ``Master`` (for the report).
        self.master_allowed_seen: set = set()
        self.limit_ns = limit_ns
        self.convergence_samples = convergence_samples
        self.clock = clock
        #: serial -> consecutive good between-run samples while its gate is armed
        self._converging: dict = {}
        self.master_seen = False
        self.samples: list = []

    def note_ptp_enabled(self, serials: Optional[Iterable[str]] = None) -> None:
        """Arm the convergence gate after an IEEE1588 enable (default: every camera)."""
        for serial in (self.serials if serials is None else map(str, serials)):
            self._converging[serial] = 0

    def converging(self, serial: str) -> bool:
        return str(serial) in self._converging

    def _status_violation(self, serial: str, status: Optional[str]) -> Optional[str]:
        if status == STATUS_MASTER:
            # master_seen is latched either way: the PTP gate (no PTP enable in this run) stays
            # closed even when the Master itself is accepted.
            self.master_seen = True
            if str(serial) in self.allow_master:
                self.master_allowed_seen.add(str(serial))
                return None
            return f"camera {serial} is PTP Master (it may be the grandmaster of the shared domain)"
        if status != STATUS_SLAVE:
            return f"camera {serial} PTP status is {status!r}, not {STATUS_SLAVE!r}"
        return None

    def sample_between_runs(self, readings: Mapping[str, PtpReading]) -> list:
        """Judge one between-run sample of every allowlisted camera; returns the violations."""
        violations = []
        read_at = self.clock()
        for serial in self.serials:
            reading = readings.get(serial)
            self.samples.append({"kind": "between_runs", "t": read_at, "serial": serial,
                                 "status": reading.status if reading else None,
                                 "offset_ns": reading.offset_ns if reading else None,
                                 "converging": self.converging(serial)})
            if reading is None:
                violations.append(f"camera {serial} has no PTP reading")
                continue
            status_violation = self._status_violation(serial, reading.status)
            if status_violation:
                violations.append(status_violation)
            good = reading.offset_ns is not None and abs(reading.offset_ns) < self.limit_ns
            if self.converging(serial):
                self._converging[serial] = self._converging[serial] + 1 if good else 0
                if self._converging[serial] >= self.convergence_samples:
                    del self._converging[serial]
            elif reading.offset_ns is None:
                violations.append(f"camera {serial} PTP offset cannot be read")
            elif abs(reading.offset_ns) > self.limit_ns:
                violations.append(f"camera {serial} PTP offset jumped to {reading.offset_ns} ns "
                                  f"(limit {self.limit_ns} ns)")
        return violations

    def check_run(self, offsets_start: Mapping[str, Any], offsets_end: Mapping[str, Any]) -> list:
        """Judge the offsets the engine itself read at the start and end of a run.

        In-run reads never count towards convergence, and a camera whose gate
        is armed is not judged.  Missing values are not a violation here (the
        engine skips cameras it cannot read and reports them elsewhere).
        """
        violations = []
        read_at = self.clock()
        for label, offsets in (("ptp_offset_start", offsets_start or {}), ("ptp_offset_end", offsets_end or {})):
            for serial in self.serials:
                if serial not in offsets:
                    continue
                offset = offsets[serial]
                self.samples.append({"kind": label, "t": read_at, "serial": serial, "offset_ns": offset,
                                     "converging": self.converging(serial)})
                if not self.converging(serial) and abs(int(offset)) > self.limit_ns:
                    violations.append(f"camera {serial} {label} is {offset} ns (limit {self.limit_ns} ns)")
        return violations

    def require_ok(self, violations: list) -> None:
        if violations:
            raise WatchdogAbort("PTP watchdog: " + "; ".join(violations))


# --------------------------------------------------------------------------------------
# Abort conditions
# --------------------------------------------------------------------------------------


@dataclass
class Check:
    """A named probe run every ``interval_s``; it returns a reason to abort, or ``None``."""

    name: str
    interval_s: float
    probe: Callable[[], Optional[str]]
    _due: float = field(default=0.0, repr=False)


class Watchdog:
    """Runs :class:`Check` objects and latches the first abort reason."""

    def __init__(self, checks: Iterable[Check] = (), on_abort: Optional[Callable[[str], None]] = None,
                 clock: Callable[[], float] = time.monotonic, tick_s: float = 0.5):
        self.checks = list(checks)
        self.on_abort = on_abort
        self.clock = clock
        self.tick_s = tick_s
        self.reason: Optional[str] = None
        self.history: list = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def aborted(self) -> bool:
        return self.reason is not None

    def abort(self, reason: str) -> None:
        """Latch ``reason`` (the first one wins) and call ``on_abort`` once.  Thread-safe."""
        with self._lock:
            if self.reason is not None:
                return
            self.reason = reason
        self.history.append({"t": time.time(), "abort": reason})
        if self.on_abort is not None:
            self.on_abort(reason)

    def run_due(self) -> Optional[str]:
        """Run every check whose interval has elapsed; returns the latched reason, if any."""
        now = self.clock()
        for check in self.checks:
            if self.reason is not None:
                break
            if now < check._due:
                continue
            check._due = now + check.interval_s
            try:
                reason = check.probe()
            except Exception as exc:  # noqa: BLE001 - a watchdog that cannot see must stop the run
                reason = f"check failed: {type(exc).__name__}: {exc}"
            if reason:
                self.abort(f"{check.name}: {reason}")
        return self.reason

    def require_ok(self) -> None:
        if self.reason is not None:
            raise WatchdogAbort(self.reason)

    def _loop(self) -> None:
        while not self._stop.wait(self.tick_s):
            if self.run_due():
                return

    def start(self) -> "Watchdog":
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, name="mct-watchdog", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=30)
            self._thread = None

    def __enter__(self) -> "Watchdog":
        return self.start()

    def __exit__(self, *_exc) -> None:
        self.stop()


def rate_check(read_counter: Callable[[], int], expected_bps: float, baseline_bps: float,
               interval_s: float = 1.0, clock: Callable[[], float] = time.monotonic,
               name: str = "nic-rx-rate") -> Check:
    """Abort when the NIC receive rate exceeds ``1.25 x expected + baseline`` (bytes per second)."""
    limit = 1.25 * expected_bps + baseline_bps
    last: list = []

    def probe() -> Optional[str]:
        now, value = clock(), read_counter()
        previous = last[:]
        last[:] = [now, value]
        if not previous or now <= previous[0]:
            return None
        rate = (value - previous[1]) / (now - previous[0])
        return f"receive rate {rate:.0f} B/s is above the limit {limit:.0f} B/s" if rate > limit else None

    return Check(name, interval_s, probe)


def growth_check(read_counter: Callable[[], int], limit: int = RX_DROPPED_LIMIT,
                 interval_s: float = RX_DROPPED_WINDOW_S, name: str = "nic-rx-dropped") -> Check:
    """Abort when a counter grows by more than ``limit`` within one interval."""
    last: list = []

    def probe() -> Optional[str]:
        value = read_counter()
        previous = last[:]
        last[:] = [value]
        if previous and value - previous[0] > limit:
            return f"grew by {value - previous[0]} in {interval_s:g} s (limit {limit})"
        return None

    return Check(name, interval_s, probe)


def free_space_check(path: str, min_bytes: int = MIN_FREE_BYTES, interval_s: float = 10.0,
                     statvfs: Callable[[str], Any] = os.statvfs) -> Check:
    """Abort when the free space of the filesystem holding ``path`` falls below ``min_bytes``."""

    def probe() -> Optional[str]:
        stats = statvfs(path)
        free = stats.f_bavail * stats.f_frsize
        return f"{free / 1e9:.1f} GB free on {path} (minimum {min_bytes / 1e9:.0f} GB)" if free < min_bytes else None

    return Check("free-space", interval_s, probe)


def allocation_check(allocation: alloc.Allocation, now: Callable[[], Any] = alloc.utcnow,
                     interval_s: float = 5.0) -> Check:
    """Abort when the allocation expires or its window closes."""

    def probe() -> Optional[str]:
        try:
            allocation.check_time(now())
        except alloc.AllocationError as exc:
            return str(exc)
        return None

    return Check("allocation", interval_s, probe)


def netns_check(collect: Callable[[], Any], interval_s: float = NETNS_INTERVAL_S) -> Check:
    """Abort on new ``:8000`` activity or a foreign GVCP socket (``netns_evidence.collect``)."""

    def probe() -> Optional[str]:
        evidence = collect()
        return "; ".join(evidence.violations) if not evidence.ok else None

    return Check("host-netns", interval_s, probe)


def access_status_check(read_status: Callable[[], Mapping[str, Any]], interval_s: float = 10.0) -> Check:
    """Abort when any camera's ``DeviceAccessStatus`` (or link speed) differs from the first read."""
    baseline: dict = {}

    def probe() -> Optional[str]:
        current = dict(read_status())
        if not baseline:
            baseline.update(current)
            return None
        changed = {k: (baseline.get(k), current.get(k)) for k in set(baseline) | set(current)
                   if baseline.get(k) != current.get(k)}
        return f"changed: {changed}" if changed else None

    return Check("device-access-status", interval_s, probe)


def write_aborted_json(run_dir: str, reason: str, details: Optional[Mapping[str, Any]] = None) -> str:
    """Write ``<run_dir>/ABORTED.json`` (atomically) and return its path."""
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, ABORTED_NAME)
    body = {"schema": "mct-hw-aborted", "version": 1, "reason": reason, "at": alloc.utcnow().isoformat(),
            "pid": os.getpid()}
    body.update(details or {})
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(body, handle, indent=2, default=repr)
        handle.write("\n")
    os.replace(temporary, path)
    return path


# --------------------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------------------


def _slave(offset: int = 100) -> PtpReading:
    return PtpReading(STATUS_SLAVE, offset)


def test_ptp_status_rules():
    dog = PtpWatchdog(["1", "2"])
    assert dog.sample_between_runs({"1": _slave(), "2": _slave(-999_999)}) == []
    master = dog.sample_between_runs({"1": PtpReading("Master", 0), "2": _slave()})
    assert len(master) == 1 and "camera 1 is PTP Master" in master[0] and dog.master_seen
    # The explicit override accepts a Master on the named camera only, and still latches master_seen.
    allowed = PtpWatchdog(["1", "2"], allow_master=["1"])
    assert allowed.sample_between_runs({"1": PtpReading("Master", 0), "2": PtpReading("Slave", 10)}) == []
    assert allowed.master_seen and allowed.master_allowed_seen == {"1"}
    other = allowed.sample_between_runs({"1": PtpReading("Slave", 0), "2": PtpReading("Master", 0)})
    assert len(other) == 1 and "camera 2 is PTP Master" in other[0]
    for status in ("Listening", "Uncalibrated", "Passive", "Disabled", "Initializing", None):
        left = dog.sample_between_runs({"1": _slave(), "2": PtpReading(status, 10)})
        assert len(left) == 1 and "camera 2 PTP status" in left[0], status
    missing = dog.sample_between_runs({"1": _slave()})
    assert missing == ["camera 2 has no PTP reading"]
    import pytest

    with pytest.raises(WatchdogAbort, match="PTP watchdog: camera 2 has no PTP reading"):
        dog.require_ok(missing)
    dog.require_ok([])


def test_ptp_offset_jump_rule():
    dog = PtpWatchdog(["1"])
    assert dog.sample_between_runs({"1": _slave(1_000_000)}) == [], "exactly 1 ms is not above 1 ms"
    for offset in (1_000_001, -5_000_000):
        jump = dog.sample_between_runs({"1": _slave(offset)})
        assert len(jump) == 1 and f"jumped to {offset} ns" in jump[0]
    assert "cannot be read" in dog.sample_between_runs({"1": PtpReading(STATUS_SLAVE, None)})[0]
    assert [s["offset_ns"] for s in dog.samples] == [1_000_000, 1_000_001, -5_000_000, None]
    assert all(s["kind"] == "between_runs" and s["t"] > 0 for s in dog.samples)


def test_convergence_gate_needs_three_consecutive_good_between_run_samples():
    dog = PtpWatchdog(["1", "2"])
    dog.note_ptp_enabled(["1"])
    big, good = _slave(40_000_000), _slave(500)
    # While converging, big offsets on camera 1 are ignored; camera 2 is judged normally.
    assert dog.sample_between_runs({"1": big, "2": good}) == []
    assert len(dog.sample_between_runs({"1": big, "2": big})) == 1
    # Two good samples, then a bad one: the count starts again.
    for reading in (good, good, big):
        assert dog.sample_between_runs({"1": reading, "2": good}) == [] and dog.converging("1")
    # In-run offsets do not count towards convergence and are not judged while converging.
    assert dog.check_run({"1": 100, "2": 100}, {"1": 90_000_000, "2": 100}) == [] and dog.converging("1")
    assert dog.sample_between_runs({"1": good, "2": good}) == [] and dog.converging("1")
    assert dog.sample_between_runs({"1": good, "2": good}) == [] and dog.converging("1")
    assert dog.sample_between_runs({"1": good, "2": good}) == [] and not dog.converging("1")
    # Converged: the offset rule applies again.
    assert len(dog.sample_between_runs({"1": big, "2": good})) == 1
    # The status rules apply even while converging.
    dog.note_ptp_enabled()
    assert dog.converging("1") and dog.converging("2")
    during = dog.sample_between_runs({"1": PtpReading("Master", 5), "2": PtpReading("Listening", 5)})
    assert len(during) == 2 and "Master" in during[0] and "'Listening'" in during[1]
    # An unreadable offset while converging is not good, and not a violation either.
    assert dog.sample_between_runs({"1": PtpReading(STATUS_SLAVE, None), "2": good}) == []


def test_check_run_uses_the_engines_own_offsets():
    dog = PtpWatchdog(["1", "2"])
    assert dog.check_run({"1": 10, "2": -20}, {"1": 30, "2": 999_999}) == []
    bad = dog.check_run({"1": 10, "2": 2_000_000}, {"1": -3_000_000})
    assert bad == ["camera 2 ptp_offset_start is 2000000 ns (limit 1000000 ns)",
                   "camera 1 ptp_offset_end is -3000000 ns (limit 1000000 ns)"]
    assert dog.check_run({}, None) == []
    assert {s["kind"] for s in dog.samples} == {"ptp_offset_start", "ptp_offset_end"}


def test_read_ptp_uses_latch_then_offset_and_survives_dead_cameras():
    class Camera:
        def __init__(self, status, offset, dead=False):
            self._status, self._offset, self._dead, self.calls = status, offset, dead, []

        @property
        def GevIEEE1588Status(self):
            self.calls.append("status")
            if self._dead:
                raise RuntimeError("camera gone")
            return self._status

        def GevIEEE1588DataSetLatch(self):
            self.calls.append("latch")

        @property
        def GevIEEE1588OffsetFromMasterLatched(self):
            self.calls.append("offset")
            return self._offset

    cameras = {"1": Camera("Slave", 42), "2": Camera("Master", -7), "3": Camera("Slave", 1, dead=True)}
    readings = read_ptp(cameras)
    assert readings == {"1": PtpReading("Slave", 42), "2": PtpReading("Master", -7), "3": PtpReading(None, None)}
    assert cameras["1"].calls == ["status", "latch", "offset"]
    dog = PtpWatchdog(cameras)
    assert len(dog.sample_between_runs(readings)) == 3  # Master; status None; offset unreadable


def test_read_ptp_on_the_fake_through_the_guard():
    from rust_acquisition.harness import pyspin_guard

    serial = pyspin_guard._A
    fake = pyspin_guard._fake_world([serial])
    fake.control.load_rig({"cameras": [{"serial": serial, "ptp_offsets_ns": [1234, 5678]}]})
    guard = pyspin_guard.install(fake, pyspin_guard.GuardConfig(allowlist={serial}))
    import simple_pyspin

    simple_pyspin._SYSTEM = None
    try:
        camera = simple_pyspin.Camera(serial)
        camera.init()
        first, second = read_ptp({serial: camera}), read_ptp({serial: camera})
        assert (first[serial].offset_ns, second[serial].offset_ns) == (1234, 5678)
        assert isinstance(first[serial].status, str) and first[serial].status
        assert [(e["node"], e["op"]) for e in guard.write_log(serial)] == [("GevIEEE1588DataSetLatch", "exec")] * 2
        camera.cam.DeInit()
    finally:
        guard.uninstall()
        simple_pyspin._SYSTEM = None


def test_watchdog_latches_first_reason_and_calls_on_abort_once():
    import pytest

    now = [0.0]
    reasons: list = []
    counts = {"fast": 0, "slow": 0}
    trip = {"fast": None, "slow": None}

    def probe(name):
        def run():
            counts[name] += 1
            return trip[name]
        return run

    dog = Watchdog([Check("fast", 1.0, probe("fast")), Check("slow", 10.0, probe("slow"))], reasons.append,
                   clock=lambda: now[0])
    assert dog.run_due() is None and counts == {"fast": 1, "slow": 1}
    now[0] = 0.5
    assert dog.run_due() is None and counts == {"fast": 1, "slow": 1}, "not due yet"
    now[0] = 5.0
    assert dog.run_due() is None and counts == {"fast": 2, "slow": 1}
    trip["slow"] = "disk on fire"
    now[0] = 9.0
    assert dog.run_due() is None, "the slow check is not due until t=10"
    now[0] = 10.0
    assert dog.run_due() == "slow: disk on fire" and reasons == ["slow: disk on fire"]
    dog.abort("something else")
    now[0] = 100.0
    assert dog.run_due() == "slow: disk on fire" and reasons == ["slow: disk on fire"] and dog.aborted
    with pytest.raises(WatchdogAbort, match="disk on fire"):
        dog.require_ok()
    # A probe that raises aborts the run: a blind watchdog is not a passing one.
    blind = Watchdog([Check("probe", 1.0, lambda: 1 / 0)], reasons.append, clock=lambda: 0.0)
    assert "probe: check failed: ZeroDivisionError" in blind.run_due()


def test_watchdog_thread_and_external_abort():
    fired = threading.Event()
    state = {"reason": None}
    dog = Watchdog([Check("flag", 0.01, lambda: state["reason"])], lambda reason: fired.set(), tick_s=0.01)
    with dog:
        time.sleep(0.1)
        assert not fired.is_set()
        state["reason"] = "tripped"
        assert fired.wait(5)
    assert dog.reason == "flag: tripped"
    # The endpoint poller reports into the same latch.
    other = Watchdog(on_abort=lambda reason: fired.set())
    other.abort("endpoint lab-a turned busy")
    assert other.reason == "endpoint lab-a turned busy"


def test_rate_growth_space_allocation_netns_and_status_checks():
    import types

    now, counter = [0.0], [0]
    check = rate_check(lambda: counter[0], expected_bps=1000.0, baseline_bps=100.0, clock=lambda: now[0])
    assert check.probe() is None, "the first read only sets the baseline"
    now[0], counter[0] = 1.0, 1350   # exactly the limit 1.25 * 1000 + 100
    assert check.probe() is None
    now[0], counter[0] = 2.0, 1350 + 1351
    assert "above the limit 1350 B/s" in check.probe()

    dropped = [5]
    drops = growth_check(lambda: dropped[0])
    assert drops.interval_s == 10.0 and drops.probe() is None
    dropped[0] = 1005
    assert drops.probe() is None, "exactly 1000 is not above 1000"
    dropped[0] = 2006
    assert "grew by 1001" in drops.probe()

    def statvfs(free_gb):
        return lambda path: types.SimpleNamespace(f_bavail=int(free_gb * 1e9) // 4096, f_frsize=4096)

    assert free_space_check("/data", statvfs=statvfs(51)).probe() is None
    assert "49.0 GB free on /data (minimum 50 GB)" in free_space_check("/data", statvfs=statvfs(49)).probe()

    allocation = alloc.parse_allocation(alloc.example_allocation())
    when = [alloc._T0]
    expiry = allocation_check(allocation, now=lambda: when[0])
    assert expiry.probe() is None
    when[0] = allocation.expires
    assert "expired" in expiry.probe()

    evidence = types.SimpleNamespace(ok=True, violations=[])
    net = netns_check(lambda: evidence)
    assert net.interval_s == 10.0 and net.probe() is None
    evidence.ok, evidence.violations = False, ["tcp: LISTEN socket on 0.0.0.0:8000"]
    assert ":8000" in net.probe()

    status = {"24000001": "ReadWrite", "9": "ReadOnly"}
    access = access_status_check(lambda: status)
    assert access.probe() is None and access.probe() is None
    status["9"] = "ReadWrite"
    assert "'9': ('ReadOnly', 'ReadWrite')" in access.probe()


def test_write_aborted_json(tmp_path):
    path = write_aborted_json(str(tmp_path / "run1"), "endpoint lab-a turned busy",
                              {"found_state": {"24000001": {"GevSCPSPacketSize": 9000, "GevIEEE1588": True}}})
    body = json.load(open(path))
    assert os.path.basename(path) == "ABORTED.json" and body["reason"] == "endpoint lab-a turned busy"
    assert body["found_state"]["24000001"]["GevSCPSPacketSize"] == 9000 and body["schema"] == "mct-hw-aborted"
    assert os.listdir(str(tmp_path / "run1")) == ["ABORTED.json"]


if __name__ != "rust_acquisition.harness.watchdog":  # collected by path (pytest) or run as a script
    import importlib as _importlib

    globals().update(vars(_importlib.import_module("rust_acquisition.harness.watchdog")))
