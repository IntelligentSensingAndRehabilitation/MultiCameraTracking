"""Hardware allocation and locks (plan §9.2, WP53).

The allocation file ``/data/rust_acq_tests/ALLOCATION.yaml`` is written by the
owner of the cameras.  Nothing here ever infers an allowlist: a run may touch
exactly the serials the file names, inside the time window it names, and the
environment variable ``MCT_HW_ALLOWLIST`` must repeat the same serials.

File format
-----------
Unknown keys are an error (a misspelt grant must not silently vanish).  All
times are ISO-8601 **with a UTC offset**; quote them, so YAML does not drop the
offset.

.. code-block:: yaml

    contact: "name <mail>"                     # required
    serials: ["24000001", "24000002"]          # required, non-empty
    expires: "2026-12-20T18:00:00-06:00"       # required
    window: {start: "...", end: "..."}         # required; runs refuse outside it
    production_idle_window: {start: "...", end: "..."}   # optional (PTP-affecting work)
    production_endpoints:                      # acquisition backends that may own cameras
      - {url: "http://host:8000", name: lab-a, required: true}
    topology: {...}                            # free form: switch and port per serial, uplinks
    allow_gpio: ["24000001"]                   # or true/false for all/none
    allow_ptp_enable: false
    expendable: []                             # serials; reset / UserSet work
    sacrificial_force_ip: []                   # serials
    line2_free: ["24000001"]                   # serials with nothing wired to Line2
    ptp_domain: null
    production_config_manifest:                # a directory, or a list of paths / mappings
      - /data/rust_acq_tests/prod_configs
      - {path: /data/rust_acq_tests/lab-a.yaml, endpoint: lab-a}
    rigs_offline_ack:
      - {endpoint: lab-a, acknowledged_by: "name", window: {start: "...", end: "..."}}
    allow_packet_size_change: []               # serials found at a packet size other than 9000

Locks
-----
:class:`HwLock` takes ``<root>/hw.lock`` and then one lock per serial under
``<root>/locks/`` with ``flock``; hardware runs serialise on them.

Tests: ``pytest rust_acquisition/harness/alloc.py``.
"""

from __future__ import annotations

import datetime as _dt
import errno
import fcntl
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

DEFAULT_ROOT = "/data/rust_acq_tests"
ALLOCATION_NAME = "ALLOCATION.yaml"
ALLOWLIST_ENV = "MCT_HW_ALLOWLIST"
#: The endpoint name of this host's own production backend (owner of ``/configs``).
LOCAL_ENDPOINT = "local"

_KEYS = {
    "schema", "contact", "serials", "expires", "window", "production_idle_window",
    "production_endpoints", "topology", "allow_gpio", "allow_ptp_enable", "expendable",
    "sacrificial_force_ip", "line2_free", "ptp_domain", "production_config_manifest",
    "rigs_offline_ack", "allow_packet_size_change", "notes",
}


class AllocationError(Exception):
    """The allocation is missing, malformed, expired, or does not cover the request."""


class LockError(Exception):
    """A hardware lock is held by another run."""


def utcnow() -> _dt.datetime:
    """The current time, timezone-aware (UTC)."""
    return _dt.datetime.now(_dt.timezone.utc)


def parse_time(value: Any, what: str) -> _dt.datetime:
    """Parse an ISO-8601 time that carries a UTC offset; anything else is refused."""
    if isinstance(value, _dt.datetime):
        parsed = value
    elif isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            parsed = _dt.datetime.fromisoformat(text)
        except ValueError as exc:
            raise AllocationError(f"{what}: {value!r} is not an ISO-8601 time") from exc
    else:
        raise AllocationError(f"{what}: expected an ISO-8601 time, got {type(value).__name__}")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise AllocationError(f"{what}: {value!r} has no UTC offset (write e.g. \"2026-12-20T18:00:00-06:00\")")
    return parsed


@dataclass(frozen=True)
class Window:
    """A closed time interval."""

    start: _dt.datetime
    end: _dt.datetime

    @staticmethod
    def parse(value: Any, what: str) -> "Window":
        if not isinstance(value, Mapping) or set(value) != {"start", "end"}:
            raise AllocationError(f"{what}: expected a mapping with exactly 'start' and 'end'")
        window = Window(parse_time(value["start"], f"{what}.start"), parse_time(value["end"], f"{what}.end"))
        if window.end <= window.start:
            raise AllocationError(f"{what}: end is not after start")
        return window

    def contains(self, now: _dt.datetime) -> bool:
        return self.start <= now <= self.end

    def as_json(self) -> dict:
        return {"start": self.start.isoformat(), "end": self.end.isoformat()}


@dataclass(frozen=True)
class Endpoint:
    """A production acquisition backend that may own cameras on this segment."""

    url: str
    name: str
    required: bool = False

    def matches(self, ref: str) -> bool:
        return ref in (self.url, self.name)


@dataclass(frozen=True)
class ManifestEntry:
    """A production config (file or directory) that lives outside ``/configs``."""

    path: str
    endpoint: Optional[str] = None


@dataclass(frozen=True)
class OfflineAck:
    """The owner's acknowledgment that a production rig is offline for a window."""

    endpoint: str
    acknowledged_by: str
    window: Window


def _serial(value: Any, what: str) -> str:
    text = str(value) if isinstance(value, (str, int)) and not isinstance(value, bool) else ""
    if not text or text != text.strip() or not text.isalnum():
        raise AllocationError(f"{what}: {value!r} is not a camera serial")
    return text


def _serial_set(value: Any, what: str, serials: frozenset, allow_bool: bool = False) -> frozenset:
    if value is None or value is False:
        return frozenset()
    if value is True:
        if allow_bool:
            return serials
        raise AllocationError(f"{what}: list the serials explicitly")
    if not isinstance(value, (list, tuple)):
        raise AllocationError(f"{what}: expected a list of serials")
    found = frozenset(_serial(v, what) for v in value)
    extra = sorted(found - serials)
    if extra:
        raise AllocationError(f"{what}: {extra} are not allocated serials")
    return found


@dataclass(frozen=True)
class Allocation:
    """A parsed, validated ``ALLOCATION.yaml``."""

    source: str
    contact: str
    serials: frozenset
    expires: _dt.datetime
    window: Window
    production_idle_window: Optional[Window] = None
    production_endpoints: tuple = ()
    topology: Mapping = field(default_factory=dict)
    allow_gpio: frozenset = frozenset()
    allow_ptp_enable: bool = False
    expendable: frozenset = frozenset()
    sacrificial_force_ip: frozenset = frozenset()
    line2_free: frozenset = frozenset()
    ptp_domain: Optional[int] = None
    production_config_manifest: tuple = ()
    rigs_offline_ack: tuple = ()
    allow_packet_size_change: frozenset = frozenset()

    # -- derived grants -----------------------------------------------------------------

    @property
    def gpio_serials(self) -> frozenset:
        """Cameras whose Line2 may be driven: ``allow_gpio`` and listed in ``line2_free``."""
        return self.allow_gpio & self.line2_free

    def in_idle_window(self, now: Optional[_dt.datetime] = None) -> bool:
        """True if a declared ``production_idle_window`` contains ``now``."""
        window = self.production_idle_window
        return window is not None and window.contains(now or utcnow())

    def endpoint(self, ref: str) -> Optional[Endpoint]:
        for endpoint in self.production_endpoints:
            if endpoint.matches(ref):
                return endpoint
        return None

    def acked_offline(self, endpoint_name: str, now: Optional[_dt.datetime] = None) -> bool:
        """True if ``rigs_offline_ack`` covers ``endpoint_name`` (by name or URL) now."""
        now = now or utcnow()
        endpoint = self.endpoint(endpoint_name)
        names = {endpoint_name} | ({endpoint.url, endpoint.name} if endpoint else set())
        return any(ack.endpoint in names and ack.window.contains(now) for ack in self.rigs_offline_ack)

    # -- checks -------------------------------------------------------------------------

    def check_time(self, now: Optional[_dt.datetime] = None) -> None:
        """Raise unless ``now`` is inside ``window`` and before ``expires``."""
        now = now or utcnow()
        if now >= self.expires:
            raise AllocationError(f"the allocation expired at {self.expires.isoformat()}")
        if not self.window.contains(now):
            raise AllocationError(
                f"{now.isoformat()} is outside the allocation window "
                f"{self.window.start.isoformat()} .. {self.window.end.isoformat()}")

    def check_allowlist(self, environ: Optional[Mapping[str, str]] = None) -> frozenset:
        """Raise unless ``MCT_HW_ALLOWLIST`` names exactly the allocated serials."""
        environ = os.environ if environ is None else environ
        raw = environ.get(ALLOWLIST_ENV)
        if raw is None or not raw.strip():
            raise AllocationError(f"{ALLOWLIST_ENV} is not set; it must equal the serials of {self.source}")
        listed = [part.strip() for part in raw.split(",")]
        if any(not part for part in listed) or len(set(listed)) != len(listed):
            raise AllocationError(f"{ALLOWLIST_ENV}={raw!r} has empty or repeated entries")
        if frozenset(listed) != self.serials:
            raise AllocationError(
                f"{ALLOWLIST_ENV} ({sorted(listed)}) does not equal the serials of {self.source} "
                f"({sorted(self.serials)})")
        return self.serials

    def require(self, serials: Iterable[str]) -> None:
        """Raise unless every serial is allocated."""
        extra = sorted(set(map(str, serials)) - self.serials)
        if extra:
            raise AllocationError(f"cameras {extra} are not in the allocation {self.source}")

    def as_json(self) -> dict:
        """A JSON-able summary for REPORT / ABORTED.json."""
        return {
            "source": self.source,
            "contact": self.contact,
            "serials": sorted(self.serials),
            "expires": self.expires.isoformat(),
            "window": self.window.as_json(),
            "production_idle_window": self.production_idle_window.as_json() if self.production_idle_window else None,
            "production_endpoints": [vars(e) for e in self.production_endpoints],
            "allow_gpio": sorted(self.allow_gpio),
            "allow_ptp_enable": self.allow_ptp_enable,
            "expendable": sorted(self.expendable),
            "sacrificial_force_ip": sorted(self.sacrificial_force_ip),
            "line2_free": sorted(self.line2_free),
            "ptp_domain": self.ptp_domain,
            "production_config_manifest": [vars(m) for m in self.production_config_manifest],
            "rigs_offline_ack": [
                {"endpoint": a.endpoint, "acknowledged_by": a.acknowledged_by, "window": a.window.as_json()}
                for a in self.rigs_offline_ack],
            "allow_packet_size_change": sorted(self.allow_packet_size_change),
        }


def _parse_endpoints(value: Any) -> tuple:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise AllocationError("production_endpoints: expected a list")
    endpoints = []
    for index, item in enumerate(value):
        what = f"production_endpoints[{index}]"
        if isinstance(item, str):
            item = {"url": item}
        if not isinstance(item, Mapping) or not set(item) <= {"url", "name", "required"} or "url" not in item:
            raise AllocationError(f"{what}: expected a URL or a mapping with url, name, required")
        url = str(item["url"]).rstrip("/")
        if not url.startswith(("http://", "https://")) or "/" in url.split("://", 1)[1]:
            raise AllocationError(f"{what}: {item['url']!r} must be http(s)://host[:port] with no path")
        required = item.get("required", False)
        if not isinstance(required, bool):
            raise AllocationError(f"{what}.required: expected true or false")
        name = str(item.get("name") or url)
        if name == LOCAL_ENDPOINT:
            raise AllocationError(f"{what}: the name '{LOCAL_ENDPOINT}' is reserved for this host's /configs")
        endpoints.append(Endpoint(url=url, name=name, required=required))
    refs = [e.url for e in endpoints] + [e.name for e in endpoints if e.name != e.url]
    if len(set(refs)) != len(refs):
        raise AllocationError("production_endpoints: duplicate URL or name")
    return tuple(endpoints)


def _parse_manifest(value: Any) -> tuple:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        raise AllocationError("production_config_manifest: expected a directory or a list")
    entries = []
    for index, item in enumerate(value):
        what = f"production_config_manifest[{index}]"
        if isinstance(item, str):
            item = {"path": item}
        if not isinstance(item, Mapping) or not set(item) <= {"path", "endpoint"} or not item.get("path"):
            raise AllocationError(f"{what}: expected a path or a mapping with path and endpoint")
        path = str(item["path"])
        if not os.path.isabs(path):
            raise AllocationError(f"{what}: {path!r} is not an absolute path")
        entries.append(ManifestEntry(path=path, endpoint=str(item["endpoint"]) if item.get("endpoint") else None))
    return tuple(entries)


def _parse_acks(value: Any) -> tuple:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise AllocationError("rigs_offline_ack: expected a list")
    acks = []
    for index, item in enumerate(value):
        what = f"rigs_offline_ack[{index}]"
        if not isinstance(item, Mapping) or set(item) != {"endpoint", "acknowledged_by", "window"}:
            raise AllocationError(f"{what}: expected endpoint, acknowledged_by and window")
        who = str(item["acknowledged_by"] or "").strip()
        if not who:
            raise AllocationError(f"{what}.acknowledged_by is empty")
        acks.append(OfflineAck(str(item["endpoint"]), who, Window.parse(item["window"], f"{what}.window")))
    return tuple(acks)


def parse_allocation(data: Any, source: str = "<memory>") -> Allocation:
    """Validate a loaded ``ALLOCATION.yaml`` mapping."""
    if not isinstance(data, Mapping):
        raise AllocationError(f"{source}: expected a mapping at the top level")
    unknown = sorted(set(map(str, data)) - _KEYS)
    if unknown:
        raise AllocationError(f"{source}: unknown key(s) {unknown}")
    for key in ("contact", "serials", "expires", "window"):
        if data.get(key) in (None, "", []):
            raise AllocationError(f"{source}: '{key}' is required")
    if not isinstance(data["serials"], list):
        raise AllocationError(f"{source}: serials: expected a list")
    listed = [_serial(s, "serials") for s in data["serials"]]
    if len(set(listed)) != len(listed):
        raise AllocationError(f"{source}: serials: repeated entries")
    serials = frozenset(listed)
    for key in ("allow_ptp_enable",):
        if not isinstance(data.get(key, False), bool):
            raise AllocationError(f"{source}: {key}: expected true or false")
    domain = data.get("ptp_domain")
    if domain is not None and (isinstance(domain, bool) or not isinstance(domain, int)):
        raise AllocationError(f"{source}: ptp_domain: expected an integer or null")
    topology = data.get("topology") or {}
    if not isinstance(topology, Mapping):
        raise AllocationError(f"{source}: topology: expected a mapping")
    endpoints = _parse_endpoints(data.get("production_endpoints"))
    allocation = Allocation(
        source=source,
        contact=str(data["contact"]),
        serials=serials,
        expires=parse_time(data["expires"], "expires"),
        window=Window.parse(data["window"], "window"),
        production_idle_window=(Window.parse(data["production_idle_window"], "production_idle_window")
                                if data.get("production_idle_window") is not None else None),
        production_endpoints=endpoints,
        topology=dict(topology),
        allow_gpio=_serial_set(data.get("allow_gpio"), "allow_gpio", serials, allow_bool=True),
        allow_ptp_enable=bool(data.get("allow_ptp_enable", False)),
        expendable=_serial_set(data.get("expendable"), "expendable", serials),
        sacrificial_force_ip=_serial_set(data.get("sacrificial_force_ip"), "sacrificial_force_ip", serials),
        line2_free=_serial_set(data.get("line2_free"), "line2_free", serials),
        ptp_domain=domain,
        production_config_manifest=_parse_manifest(data.get("production_config_manifest")),
        rigs_offline_ack=_parse_acks(data.get("rigs_offline_ack")),
        allow_packet_size_change=_serial_set(data.get("allow_packet_size_change"), "allow_packet_size_change",
                                             serials),
    )
    known = {LOCAL_ENDPOINT} | {e.url for e in endpoints} | {e.name for e in endpoints}
    for entry in allocation.production_config_manifest:
        if entry.endpoint is not None and entry.endpoint not in known:
            raise AllocationError(f"{source}: manifest entry {entry.path} names unknown endpoint {entry.endpoint!r}")
    for ack in allocation.rigs_offline_ack:
        if ack.endpoint not in known:
            raise AllocationError(f"{source}: rigs_offline_ack names unknown endpoint {ack.endpoint!r}")
    return allocation


def load_allocation(path: Optional[str] = None, root: str = DEFAULT_ROOT) -> Allocation:
    """Load and validate the allocation file (default ``<root>/ALLOCATION.yaml``)."""
    import yaml

    path = path or os.path.join(root, ALLOCATION_NAME)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except FileNotFoundError as exc:
        raise AllocationError(f"no allocation file at {path}; hardware runs need one from the camera owner") from exc
    except yaml.YAMLError as exc:
        raise AllocationError(f"{path}: not valid YAML: {exc}") from exc
    return parse_allocation(data, source=path)


# --------------------------------------------------------------------------------------
# Locks
# --------------------------------------------------------------------------------------


class HwLock:
    """The global hardware lock plus one lock per serial (``flock``, exclusive).

    Locks are taken in a fixed order (global, then serials sorted) and released
    in reverse.  ``timeout_s=0`` fails at once if a lock is held; a positive
    value polls until then.  Each lock file records its holder as JSON, for the
    error message of the run that has to wait.
    """

    def __init__(self, serials: Iterable[str], root: str = DEFAULT_ROOT, timeout_s: float = 0.0,
                 owner: str = "", poll_s: float = 0.05):
        self.serials = sorted({str(s) for s in serials})
        self.root = root
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.owner = owner or f"pid {os.getpid()}"
        self._held: list = []

    @property
    def paths(self) -> list:
        locks = os.path.join(self.root, "locks")
        return [os.path.join(self.root, "hw.lock")] + [os.path.join(locks, f"{s}.lock") for s in self.serials]

    @property
    def held(self) -> bool:
        return bool(self._held)

    def acquire(self) -> "HwLock":
        if self._held:
            raise LockError("lock already held by this object")
        os.makedirs(os.path.join(self.root, "locks"), exist_ok=True)
        deadline = time.monotonic() + self.timeout_s
        try:
            for path in self.paths:
                fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
                self._held.append((path, fd))
                while True:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except OSError as exc:
                        if exc.errno not in (errno.EAGAIN, errno.EACCES):
                            raise
                        if time.monotonic() >= deadline:
                            holder = os.pread(fd, 4096, 0).decode("utf-8", "replace").strip()
                            raise LockError(f"{path} is held by another run ({holder or 'unknown holder'})") from exc
                        time.sleep(self.poll_s)
                record = json.dumps({"pid": os.getpid(), "owner": self.owner, "since": utcnow().isoformat(),
                                     "serials": self.serials})
                os.ftruncate(fd, 0)
                os.pwrite(fd, record.encode("utf-8"), 0)
        except BaseException:
            self.release(clear=False)
            raise
        return self

    def release(self, clear: bool = True) -> None:
        """Release every lock.  ``clear`` empties the holder record of locks we held."""
        while self._held:
            _path, fd = self._held.pop()
            try:
                if clear:
                    os.ftruncate(fd, 0)
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            finally:
                os.close(fd)

    def __enter__(self) -> "HwLock":
        return self.acquire()

    def __exit__(self, *_exc) -> None:
        self.release()


# --------------------------------------------------------------------------------------
# Tests (pytest collects them from this file)
# --------------------------------------------------------------------------------------

_T0 = _dt.datetime(2026, 12, 10, 12, 0, tzinfo=_dt.timezone.utc)


def example_allocation(**overrides) -> dict:
    """A valid allocation mapping around the fixed test time 2026-12-10T12:00Z (test helper)."""
    data = {
        "contact": "owner <owner@example.invalid>",
        "serials": ["24000001", "24000002"],
        "expires": "2026-12-11T00:00:00+00:00",
        "window": {"start": "2026-12-10T08:00:00+00:00", "end": "2026-12-10T20:00:00+00:00"},
    }
    data.update(overrides)
    return data


def test_parse_minimal_and_defaults():
    a = parse_allocation(example_allocation())
    assert a.serials == {"24000001", "24000002"}
    assert not a.allow_gpio and not a.expendable and not a.line2_free and not a.allow_ptp_enable
    assert a.production_endpoints == () and a.production_config_manifest == () and a.rigs_offline_ack == ()
    assert not a.in_idle_window(_T0)
    a.check_time(_T0)
    json.dumps(a.as_json())


def test_parse_all_round1_and_round2_fields():
    window = {"start": "2026-12-10T11:00:00+00:00", "end": "2026-12-10T13:00:00+00:00"}
    a = parse_allocation(example_allocation(
        serials=[24000001, "24000002"],
        production_idle_window=window,
        production_endpoints=["http://10.0.0.5:8000", {"url": "http://lab-b:8000/", "name": "lab-b", "required": True}],
        topology={"24000001": {"switch": "sw1", "port": 3}, "enp6s0": {"switch": "sw1", "port": 48}},
        allow_gpio=True, allow_ptp_enable=True, expendable=["24000002"], sacrificial_force_ip=["24000002"],
        line2_free=["24000001"], ptp_domain=1,
        production_config_manifest=["/srv/a", {"path": "/srv/b.yaml", "endpoint": "lab-b"}],
        rigs_offline_ack=[{"endpoint": "lab-b", "acknowledged_by": "owner", "window": window}],
        allow_packet_size_change=["24000001"],
    ))
    assert a.allow_gpio == a.serials and a.gpio_serials == {"24000001"}
    assert a.in_idle_window(_T0) and not a.in_idle_window(_T0 + _dt.timedelta(hours=2))
    assert [e.name for e in a.production_endpoints] == ["http://10.0.0.5:8000", "lab-b"]
    assert a.production_endpoints[1].url == "http://lab-b:8000" and a.production_endpoints[1].required
    assert a.production_config_manifest[1] == ManifestEntry("/srv/b.yaml", "lab-b")
    assert a.acked_offline("lab-b", _T0) and a.acked_offline("http://lab-b:8000", _T0)
    assert not a.acked_offline("lab-b", _T0 + _dt.timedelta(hours=2))
    assert not a.acked_offline("http://10.0.0.5:8000", _T0)
    assert a.allow_packet_size_change == {"24000001"} and a.ptp_domain == 1


def test_parse_refusals():
    import pytest

    bad = [
        ({"contact": ""}, "'contact' is required"),
        ({"serials": []}, "'serials' is required"),
        ({"serials": ["1", "1"]}, "repeated"),
        ({"serials": ["12 34"]}, "not a camera serial"),
        ({"serials": [True]}, "not a camera serial"),
        ({"expires": "2026-12-11T00:00:00"}, "no UTC offset"),
        ({"expires": "tomorrow"}, "not an ISO-8601"),
        ({"window": {"start": "2026-12-10T08:00:00+00:00"}}, "exactly 'start' and 'end'"),
        ({"window": {"start": "2026-12-10T08:00:00+00:00", "end": "2026-12-10T07:00:00+00:00"}}, "not after"),
        ({"expendable": ["99"]}, "not allocated"),
        ({"expendable": True}, "explicitly"),
        ({"line2_free": "24000001"}, "expected a list"),
        ({"allow_gpoi": True}, "unknown key"),
        ({"allow_ptp_enable": "yes"}, "true or false"),
        ({"ptp_domain": "x"}, "integer"),
        ({"production_endpoints": ["ftp://x"]}, "http"),
        ({"production_endpoints": ["http://x:8000/api/v1/camera_status"]}, "no path"),
        ({"production_endpoints": [{"url": "http://x:8000", "name": "local"}]}, "reserved"),
        ({"production_endpoints": ["http://x:8000", "http://x:8000"]}, "duplicate"),
        ({"production_config_manifest": ["relative/path"]}, "absolute"),
        ({"production_config_manifest": [{"path": "/a", "endpoint": "nobody"}]}, "unknown endpoint"),
        ({"rigs_offline_ack": [{"endpoint": "nobody", "acknowledged_by": "o",
                                "window": {"start": "2026-12-10T08:00:00Z", "end": "2026-12-10T09:00:00Z"}}]},
         "unknown endpoint"),
        ({"rigs_offline_ack": [{"endpoint": "local", "acknowledged_by": " ",
                                "window": {"start": "2026-12-10T08:00:00Z", "end": "2026-12-10T09:00:00Z"}}]},
         "acknowledged_by is empty"),
    ]
    for override, text in bad:
        with pytest.raises(AllocationError, match=text):
            parse_allocation(example_allocation(**override))
    with pytest.raises(AllocationError, match="mapping at the top"):
        parse_allocation(["24000001"])


def test_time_window_and_expiry():
    import pytest

    a = parse_allocation(example_allocation())
    a.check_time(_T0)
    with pytest.raises(AllocationError, match="outside the allocation window"):
        a.check_time(_T0 - _dt.timedelta(hours=5))
    with pytest.raises(AllocationError, match="outside the allocation window"):
        a.check_time(_T0 + _dt.timedelta(hours=9))
    with pytest.raises(AllocationError, match="expired"):
        a.check_time(_T0 + _dt.timedelta(days=1))
    # An expiry inside the window wins over the window.
    early = parse_allocation(example_allocation(expires="2026-12-10T10:00:00+00:00"))
    with pytest.raises(AllocationError, match="expired"):
        early.check_time(_T0)


def test_allowlist_env_must_equal_the_file():
    import pytest

    a = parse_allocation(example_allocation())
    assert a.check_allowlist({ALLOWLIST_ENV: " 24000002, 24000001 "}) == a.serials
    for env, text in [({}, "is not set"), ({ALLOWLIST_ENV: ""}, "is not set"),
                      ({ALLOWLIST_ENV: "24000001"}, "does not equal"),
                      ({ALLOWLIST_ENV: "24000001,24000002,24000003"}, "does not equal"),
                      ({ALLOWLIST_ENV: "24000001,,24000002"}, "empty or repeated"),
                      ({ALLOWLIST_ENV: "24000001,24000001,24000002"}, "empty or repeated")]:
        with pytest.raises(AllocationError, match=text):
            a.check_allowlist(env)
    a.require(["24000001"])
    with pytest.raises(AllocationError, match="not in the allocation"):
        a.require(["24000001", "777"])


def test_load_allocation_file(tmp_path):
    import pytest
    import yaml

    with pytest.raises(AllocationError, match="no allocation file"):
        load_allocation(root=str(tmp_path))
    path = tmp_path / ALLOCATION_NAME
    path.write_text(yaml.safe_dump(example_allocation()))
    assert load_allocation(root=str(tmp_path)).source == str(path)
    path.write_text("serials: [1\n")
    with pytest.raises(AllocationError, match="not valid YAML"):
        load_allocation(str(path))


def test_hw_lock_excludes_other_holders(tmp_path):
    import subprocess

    import pytest

    root = str(tmp_path)
    with HwLock(["2", "1"], root=root, owner="first") as lock:
        assert lock.held and [os.path.basename(p) for p in lock.paths] == ["hw.lock", "1.lock", "2.lock"]
        assert json.loads(open(lock.paths[0]).read())["owner"] == "first"
        # Same process, new file description: flock excludes it.
        with pytest.raises(LockError, match="held by another run.*first"):
            HwLock(["3"], root=root).acquire()
        # Another process too.
        code = ("import sys; sys.path.insert(0, %r)\n"
                "from rust_acquisition.harness import alloc\n"
                "try:\n    alloc.HwLock(['9'], root=%r).acquire()\n"
                "except alloc.LockError as e:\n    print('refused'); sys.exit(7)\n" % (_REPO_ROOT, root))
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert proc.returncode == 7, proc.stderr
    assert not lock.held
    # Released: free again, and the holder record is cleared.
    with HwLock(["1"], root=root) as again:
        assert again.held
    assert open(os.path.join(root, "hw.lock")).read() == ""


def test_hw_lock_per_serial_and_timeout(tmp_path):
    import pytest

    root = str(tmp_path)
    # Hold only a per-serial lock (as a crashed run's surviving child would).
    os.makedirs(os.path.join(root, "locks"))
    fd = os.open(os.path.join(root, "locks", "5.lock"), os.O_RDWR | os.O_CREAT)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        started = time.monotonic()
        with pytest.raises(LockError, match="5.lock"):
            HwLock(["4", "5"], root=root, timeout_s=0.2).acquire()
        assert time.monotonic() - started >= 0.2
        # The failed attempt left nothing held: the global lock and serial 4 are free.
        with HwLock(["4"], root=root):
            pass
    finally:
        os.close(fd)
    with HwLock(["4", "5"], root=root):
        pass


if __name__ != "rust_acquisition.harness.alloc":  # collected by path (pytest) or run as a script
    import importlib as _importlib

    globals().update(vars(_importlib.import_module("rust_acquisition.harness.alloc")))
