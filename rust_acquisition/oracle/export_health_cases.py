#!/usr/bin/env python3
"""Export replayable health-check cases from every ``tests/acquisition/test_health_*`` (WP06).

The unmodified test files are run by pytest with this module loaded as a plugin.  The
plugin wraps the top-level functions of ``multi_camera.acquisition.health`` (and the
two busy-state predicates of the backend) and records, for every call a test makes:

* the arguments, in JSON form;
* every *source* the function consulted: the injected callables (``ip_addr_runner``,
  camera enumerators) and the module-level host readers (link state, sysctl, power,
  interface network), each call with its arguments and its return value or exception;
* the recorder handles (the four attributes ``_snapshot_from_recorder`` reads from each
  camera) and the DHCP lease file (text, mtime);
* the result as the JSON the API would serve (``model_dump_json``).

A case therefore contains everything a second implementation needs to recompute the
result.  That claim is checked: after the test run every case is **replayed** against
the original Python function from its JSON alone (fake sources rebuilt from the
recording, the lease file re-materialised), and the replay must reproduce the recorded
result byte for byte.

Determinism.  Tests use the real clock and real temporary files, so three things are
canonicalised, and the replay check proves the canonical case still yields the
canonical result:

* the pytest temporary directory is written ``<tmp>``;
* timestamps taken from the real clock (an omitted ``now``, a ``datetime.now()``
  argument, the mtime of a freshly written lease file) are mapped to the fixed
  ``RUN_TIME`` plus their whole-second distance from the real time of the call
  (zero when closer than a minute);
* host readers a test did not replace (``/sys/class/net``, ``/proc/sys``, power supply,
  interface ioctls) are answered with the fixed ``CANONICAL_HOST`` values (a bare CI
  container) instead of this machine's, and marked ``"canonical_default": true``.

Safety.  The run is under the WP09 guards with inert PySpin stand-ins; the sudo
remediation runner is replaced by a tripwire and the export fails if it is reached.

Outputs under ``rust_acquisition/fixtures/health/``: ``cases.json``, ``tests.json``
(every collected test with its outcome and its case ids), ``MANIFEST.json``.

Usage::

    python3 rust_acquisition/oracle/export_health_cases.py            # regenerate
    python3 rust_acquisition/oracle/export_health_cases.py --check    # verify
"""
from __future__ import annotations

import datetime
import hashlib
import inspect
import ipaddress
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
ORACLE_DIR = Path(__file__).resolve().parent
OUT_DIR = REPO_ROOT / "rust_acquisition" / "fixtures" / "health"
TEST_GLOB = "test_health_*.py"
TEST_DIR = REPO_ROOT / "tests" / "acquisition"

UTC = datetime.timezone.utc
#: What "the real time of the test run" is written as.
RUN_TIME = datetime.datetime(2026, 12, 9, 0, 0, 0, tzinfo=UTC)
#: A timestamp within this distance of the real clock is taken to derive from it ...
REAL_CLOCK_WINDOW_S = 86400.0
#: ... and one this close to it to be "now" (a file the test has just written).
REAL_CLOCK_SNAP_S = 60.0
TMP_TOKEN = "<tmp>"

#: Answers for host readers that a test left at the module default: a bare CI container
#: (no acquisition NIC, kernel-default rmem_max, no power supply information).  One test
#: (TestRunHealthCheck.test_overall_is_worst_severity) only passes on such a host: its
#: "error" comes from the missing interface, not from the missing camera it sets up.
CANONICAL_HOST = {
    "link_state": {"present": False, "carrier": None, "mtu": None},
    "sysctl_int": 212992,
    "ac_online": None,
    "battery_percent": None,
    "power_profile": None,
    "ip_addr_runner": "",
    "host_interface_network": None,
}

#: role -> module-level name in multi_camera.acquisition.health
SOURCE_GLOBALS = {
    "ip_addr_runner": "_default_ip_addr_runner",
    "camera_enumerator": "_default_camera_enumerator",
    "wrong_subnet_enumerator": "_default_wrong_subnet_enumerator",
    "host_interface_network": "_get_host_interface_network",
    "link_state": "_read_link_state",
    "sysctl_int": "_read_sysctl_int",
    "ac_online": "_read_ac_online",
    "battery_percent": "_read_battery_percent",
    "power_profile": "_read_power_profile",
}
#: explicit parameter name -> role, per traced function
PARAM_ROLES = {
    "check_dhcp_server": {"ip_addr_runner": "ip_addr_runner"},
    "check_camera_reachability": {"enumerator": "camera_enumerator",
                                  "wrong_subnet_enumerator": "wrong_subnet_enumerator"},
    "run_health_check": {"ip_addr_runner": "ip_addr_runner", "camera_enumerator": "camera_enumerator",
                         "wrong_subnet_enumerator": "wrong_subnet_enumerator"},
}
HEALTH_FUNCTIONS = (
    "check_dhcp_server", "check_camera_reachability", "check_host_network", "check_power", "run_health_check",
    "_parse_lease_file", "_parse_interface_ipv4", "_int_to_ipv4", "_snapshot_from_recorder", "severity_changed",
)
BACKEND_FUNCTIONS = ("_should_skip_camera_enumeration", "_no_cameras_to_enumerate")
CAMERA_ATTRS = ("DeviceSerialNumber", "GevCurrentIPAddress", "GevLinkSpeed", "DeviceLinkThroughputLimit")


# --------------------------------------------------------------------------------------
# Encoding (shared by the recorder and the replayer)
# --------------------------------------------------------------------------------------

class _Ctx:
    """Per-call canonicalisation context."""

    def __init__(self, tmp_root: str | None, real_now: float | None):
        self.tmp_root = tmp_root
        self.real_now = real_now

    def text(self, s: str) -> str:
        return s.replace(self.tmp_root, TMP_TOKEN) if self.tmp_root else s

    def canon_ts(self, ts: float) -> float:
        """A POSIX timestamp, moved onto the canonical clock if it is real-clock-derived."""
        if self.real_now is not None and abs(ts - self.real_now) < REAL_CLOCK_WINDOW_S:
            delta = ts - self.real_now
            return RUN_TIME.timestamp() + (0 if abs(delta) < REAL_CLOCK_SNAP_S else round(delta))
        return ts

    def canon_dt(self, dt: datetime.datetime) -> datetime.datetime:
        if self.real_now is None:
            return dt
        ts = dt.timestamp() if dt.tzinfo is not None else dt.replace(tzinfo=UTC).timestamp()
        new = self.canon_ts(ts)
        if new == ts:
            return dt
        out = datetime.datetime.fromtimestamp(new, UTC)
        return out if dt.tzinfo is not None else out.replace(tzinfo=None)


def _enc(value: Any, ctx: _Ctx) -> Any:
    from pydantic import BaseModel

    if isinstance(value, BaseModel):
        if ctx.real_now is not None:
            # Move real-clock datetimes inside the model onto the canonical clock, then
            # take the wire JSON of the result.
            def walk(v):
                if isinstance(v, datetime.datetime):
                    return ctx.canon_dt(v)
                if isinstance(v, dict):
                    return {k: walk(x) for k, x in v.items()}
                if isinstance(v, list):
                    return [walk(x) for x in v]
                return v
            try:
                value = type(value).model_validate(walk(value.model_dump(mode="python")))
            except Exception:  # noqa: BLE001 - keep the original if it does not round-trip
                pass
        return _enc(json.loads(value.model_dump_json()), ctx)
    if isinstance(value, datetime.datetime):
        return {"$datetime": ctx.canon_dt(value).isoformat()}
    if isinstance(value, Path):
        return ctx.text(str(value))
    if isinstance(value, (ipaddress.IPv4Network, ipaddress.IPv4Address)):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted(_enc(v, ctx) for v in value)
    if isinstance(value, dict):
        return {str(k): _enc(v, ctx) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_enc(v, ctx) for v in value]
    if isinstance(value, str):
        return ctx.text(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    raise TypeError(f"cannot encode {type(value).__name__}: {value!r}")


def _enc_attr(value: Any) -> dict:
    """A camera-handle attribute value; the type matters (``isinstance(x, int)``)."""
    if value is None:
        return {"none": True}
    if isinstance(value, bool):
        return {"bool": value}
    if isinstance(value, int):
        return {"int": value}
    if isinstance(value, str):
        return {"str": value}
    if isinstance(value, float):
        return {"float": value}
    return {"other": type(value).__name__}


def _snapshot_cam(cam: Any) -> dict:
    out = {}
    for attr in CAMERA_ATTRS:
        try:
            value = getattr(cam, attr)
            if callable(value):
                value = value()
        except Exception as e:  # noqa: BLE001 - mirrors _read_camera_attribute
            out[attr] = {"unreadable": type(e).__name__}
            continue
        out[attr] = _enc_attr(value)
    return out


def _snapshot_recorder(recorder: Any) -> Any:
    if recorder is None:
        return None
    cams = getattr(recorder, "cams", None)
    snap: dict[str, Any] = {"cams": None if cams is None else [_snapshot_cam(c) for c in cams]}
    if hasattr(recorder, "excluded_serials"):
        ex = getattr(recorder, "excluded_serials")
        snap["excluded_serials"] = None if ex is None else sorted(str(s) for s in ex)
    cfg = getattr(recorder, "camera_config", None)
    if isinstance(cfg, dict):
        snap["camera_config_ids"] = [str(k) for k in (cfg.get("camera-info") or {}).keys()]
    return snap


def _snapshot_lease(path: Path, ctx: _Ctx) -> dict:
    state: dict[str, Any] = {"path": ctx.text(str(path))}
    if not path.exists():
        state["kind"] = "missing"
    elif path.is_dir():
        state["kind"] = "directory"
    else:
        state["kind"] = "file"
        state["text"] = path.read_text()
        real = path.stat().st_mtime
        canon = ctx.canon_ts(real)
        state["mtime"] = datetime.datetime.fromtimestamp(canon, UTC).isoformat()
        state["_real_mtime_iso"] = datetime.datetime.fromtimestamp(real, UTC).isoformat()
    return state


# --------------------------------------------------------------------------------------
# Recording (pytest plugin side)
# --------------------------------------------------------------------------------------

class _State:
    def __init__(self):
        self.cases: list[dict] = []
        self.tests: dict[str, dict] = {}
        self.current: str | None = None
        self.depth = 0
        self.lock = threading.Lock()
        self.orig: dict[str, Any] = {}
        self.pristine: dict[str, Any] = {}
        self.backend_patched = False
        self.sudo_trips = 0
        self.problems: list[str] = []
        self.tmp_root: str | None = None


_S = _State()


class _SourceRec:
    """Wraps one source for the duration of one top-level call."""

    def __init__(self, role: str, fn: Any, calls: list, ctx: _Ctx, canonical: bool):
        self.role, self.fn, self.calls, self.ctx, self.canonical = role, fn, calls, ctx, canonical

    def __call__(self, *args, **kwargs):
        rec: dict[str, Any] = {"args": _enc([a for a in args], self.ctx)}
        if self.canonical:
            value = CANONICAL_HOST[self.role]
            rec["canonical_default"] = True
            rec["returns"] = value
            self.calls.append(rec)
            if self.role == "host_interface_network":
                return None if value is None else ipaddress.IPv4Network(value)
            return dict(value) if isinstance(value, dict) else value
        try:
            out = self.fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            rec["raises"] = {"class": type(e).__name__, "text": self.ctx.text(str(e))}
            self.calls.append(rec)
            raise
        rec["returns"] = _enc(out, self.ctx)
        self.calls.append(rec)
        return out


def _wrap(module, name: str):
    orig = getattr(module, name)
    sig = inspect.signature(orig)
    roles = PARAM_ROLES.get(name, {})

    def wrapper(*args, **kwargs):
        with _S.lock:
            top = _S.depth == 0
            _S.depth += 1
        try:
            if not top or _S.current is None:
                return orig(*args, **kwargs)
            return _record_call(module, name, orig, sig, roles, args, kwargs)
        finally:
            with _S.lock:
                _S.depth -= 1

    wrapper.__name__ = getattr(orig, "__name__", name)
    wrapper.__doc__ = orig.__doc__
    wrapper.__wrapped__ = orig
    wrapper.__signature__ = sig
    return wrapper


def _record_call(module, name, orig, sig, roles, args, kwargs):
    import multi_camera.acquisition.health as health

    ctx = _Ctx(_S.tmp_root, time.time())
    bound = sig.bind(*args, **kwargs)
    passed = set(bound.arguments)
    bound.apply_defaults()
    arguments = dict(bound.arguments)
    sources: dict[str, list] = {}
    case: dict[str, Any] = {"test": _S.current, "function": name}

    # Explicit source parameters.
    call_kwargs = dict(arguments)
    injected: dict[str, bool] = {}
    for param, role in roles.items():
        fn = arguments.get(param)
        if fn is None:
            continue  # run_health_check falls back to the module default (patched below)
        calls = sources.setdefault(role, [])
        pristine = fn is _S.pristine.get(SOURCE_GLOBALS[role])
        canonical = pristine and role in CANONICAL_HOST
        injected[role] = not pristine
        call_kwargs[param] = _SourceRec(role, fn, calls, ctx, canonical)

    # Module-level sources, whatever a test put there.
    saved = {}
    for role, gname in SOURCE_GLOBALS.items():
        cur = getattr(health, gname)
        saved[gname] = cur
        pristine = cur is _S.pristine[gname]
        injected.setdefault(role, not pristine)
        setattr(health, gname, _SourceRec(role, cur, sources.setdefault(role, []), ctx,
                                          pristine and role in CANONICAL_HOST))

    # Inputs that are not sources.
    args_json: dict[str, Any] = {}
    lease_path: Path | None = None
    recorder = None
    for pname, value in arguments.items():
        if pname in roles:
            continue
        if pname == "recorder" or (name == "_no_cameras_to_enumerate" and pname == "recorder"):
            recorder = value
            case["recorder"] = _snapshot_recorder(value)
            continue
        if name == "_snapshot_from_recorder" and pname == "cam":
            case["cam"] = _snapshot_cam(value)
            continue
        if pname == "now":
            if value is None:
                case["now_passed"] = False
                args_json["now"] = {"$datetime": RUN_TIME.isoformat()}
            else:
                case["now_passed"] = True
                args_json["now"] = _enc(value, ctx)
            continue
        if pname == "lease_file":
            lease_path = Path(value)
        if pname == "config" and hasattr(value, "dhcp_lease_file"):
            lease_path = Path(value.dhcp_lease_file)
        args_json[pname] = _enc(value, ctx)
        if pname not in passed:
            case.setdefault("defaulted", []).append(pname)
    case["args"] = args_json
    lease = None
    if lease_path is not None:
        lease = _snapshot_lease(lease_path, ctx)

    try:
        try:
            result = orig(**call_kwargs) if not _is_positional_only(sig) else orig(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            case["raises"] = {"class": type(e).__name__, "text": ctx.text(str(e))}
            raise
        else:
            encoded = _enc(result, ctx)
            if isinstance(encoded, dict) and "generated_at" in encoded and case.get("now_passed") is False:
                encoded["generated_at"] = json.loads(
                    _report_time_json(RUN_TIME))
            if lease and lease.get("_real_mtime_iso"):
                text = json.dumps(encoded, ensure_ascii=False)
                text = text.replace(lease["_real_mtime_iso"], lease["mtime"])
                encoded = json.loads(text)
            case["result"] = encoded
            return result
    finally:
        for gname, cur in saved.items():
            setattr(health, gname, cur)
        if lease is not None:
            lease.pop("_real_mtime_iso", None)
            case["lease_file"] = lease
        case["sources"] = {role: calls for role, calls in sources.items() if calls}
        case["injected"] = sorted(r for r, v in injected.items() if v and sources.get(r))
        _S.cases.append(case)
        _S.tests[_S.current]["cases"] += 1


def _is_positional_only(sig) -> bool:
    return any(p.kind in (p.POSITIONAL_ONLY, p.VAR_POSITIONAL) for p in sig.parameters.values())


def _report_time_json(dt: datetime.datetime) -> str:
    from pydantic import TypeAdapter
    return TypeAdapter(datetime.datetime).dump_json(dt).decode()


def _wrap_from_env(health):
    orig = health.HealthConfig.from_env.__func__

    def from_env(cls, env=None):
        with _S.lock:
            top = _S.depth == 0
            _S.depth += 1
        try:
            if not top or _S.current is None:
                return orig(cls, env)
            ctx = _Ctx(_S.tmp_root, None)
            keys = ("DEPLOYMENT_MODE", "NETWORK_INTERFACE", "DHCP_LEASE_FILE", "DHCP_EXPECTED_INTERFACE_IP",
                    "HEALTH_IDLE_POLL_S", "HEALTH_CACHE_TTL_S")
            effective = dict(os.environ) if env is None else env
            case = {"test": _S.current, "function": "HealthConfig.from_env",
                    "args": {"env": {k: ctx.text(v) for k, v in effective.items() if env is not None or k in keys}},
                    "env_passed": env is not None}
            try:
                result = orig(cls, env)
            except Exception as e:  # noqa: BLE001
                case["raises"] = {"class": type(e).__name__, "text": str(e)}
                raise
            else:
                case["result"] = _enc(result, ctx)
                return result
            finally:
                case["sources"] = {}
                case["injected"] = []
                _S.cases.append(case)
                _S.tests[_S.current]["cases"] += 1
        finally:
            with _S.lock:
                _S.depth -= 1

    health.HealthConfig.from_env = classmethod(from_env)
    return orig


def _install_tracing() -> None:
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(ORACLE_DIR))
    import stub_recorder  # noqa: F401  guards first, then the inert PySpin stand-ins
    import multi_camera.acquisition.health as health

    for gname in SOURCE_GLOBALS.values():
        _S.pristine[gname] = getattr(health, gname)

    def tripwire(*args, **kwargs):
        _S.sudo_trips += 1
        raise AssertionError("the sudo remediation runner must never run in the health-case export")

    _S.pristine["_default_sudo_runner"] = health._default_sudo_runner
    health._default_sudo_runner = tripwire
    orig_remediate = health.run_host_remediation

    def run_host_remediation(report, config, sudo_runner=None):
        if sudo_runner is None or sudo_runner is _S.pristine["_default_sudo_runner"]:
            return tripwire()
        return orig_remediate(report, config, sudo_runner)

    health.run_host_remediation = run_host_remediation

    for name in HEALTH_FUNCTIONS:
        orig = getattr(health, name)
        _S.orig[name] = orig
        wrapper = _wrap(health, name)
        setattr(health, name, wrapper)
        # Modules imported before this point hold the original through ``from ... import``.
        for mod in list(sys.modules.values()):
            if mod is not None and mod is not health and getattr(mod, "__dict__", {}).get(name) is orig:
                setattr(mod, name, wrapper)
    _S.orig["HealthConfig.from_env"] = _wrap_from_env(health)


def _patch_backend_once() -> None:
    backend = sys.modules.get("multi_camera.backend.fastapi")
    if backend is None or _S.backend_patched:
        return
    _S.backend_patched = True
    for name in BACKEND_FUNCTIONS:
        _S.orig[name] = getattr(backend, name)
        setattr(backend, name, _wrap(backend, name))


# pytest hooks (active only when this module is loaded with ``-p export_health_cases``)

def pytest_configure(config):
    if not os.environ.get("MCT_HEALTH_CASES_OUT"):
        return
    _S.tmp_root = os.environ.get("MCT_HEALTH_BASETEMP")
    _install_tracing()


def pytest_runtest_setup(item):
    if not os.environ.get("MCT_HEALTH_CASES_OUT"):
        return
    _patch_backend_once()
    nodeid = item.nodeid.split("tests/acquisition/", 1)[-1]
    doc = (inspect.getdoc(item.obj) or "").strip().split("\n\n")[0].replace("\n", " ") if hasattr(item, "obj") else ""
    _S.tests[nodeid] = {"outcome": None, "cases": 0, "doc": doc}
    _S.current = nodeid


def pytest_runtest_logreport(report):
    if not os.environ.get("MCT_HEALTH_CASES_OUT"):
        return
    nodeid = report.nodeid.split("tests/acquisition/", 1)[-1]
    entry = _S.tests.setdefault(nodeid, {"outcome": None, "cases": 0, "doc": ""})
    if report.when == "call" or (report.outcome != "passed" and entry["outcome"] in (None, "passed")):
        entry["outcome"] = report.outcome


def pytest_runtest_teardown(item):
    if os.environ.get("MCT_HEALTH_CASES_OUT"):
        _S.current = None


def pytest_sessionfinish(session, exitstatus):
    out = os.environ.get("MCT_HEALTH_CASES_OUT")
    if not out:
        return
    replay_failures = _replay_all(_S.cases)
    Path(out).write_text(json.dumps({
        "cases": _S.cases, "tests": _S.tests, "sudo_trips": _S.sudo_trips, "replay_failures": replay_failures,
        "exitstatus": int(exitstatus),
    }, ensure_ascii=False, allow_nan=False), encoding="utf-8")


# --------------------------------------------------------------------------------------
# Replay (proves a case is self-contained)
# --------------------------------------------------------------------------------------

class _ReplayCam:
    def __init__(self, attrs: dict):
        self._attrs = attrs

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        spec = self._attrs.get(name)
        if spec is None or "unreadable" in spec:
            raise AttributeError(name)
        if "none" in spec:
            return None
        for key in ("bool", "int", "str", "float"):
            if key in spec:
                return spec[key]
        return object()


class _ReplayRecorder:
    def __init__(self, snap: dict):
        if snap.get("cams") is not None:
            self.cams = [_ReplayCam(c) for c in snap["cams"]]
        else:
            self.cams = None
        if "excluded_serials" in snap:
            self.excluded_serials = None if snap["excluded_serials"] is None else set(snap["excluded_serials"])
        if "camera_config_ids" in snap:
            self.camera_config = {"camera-info": {k: {} for k in snap["camera_config_ids"]}}


def _replay_source(role: str, calls: list, health):
    queue = list(calls)

    def source(*args, **kwargs):
        if not queue:
            raise AssertionError(f"replay: source {role} called more often than recorded")
        rec = queue.pop(0)
        if "raises" in rec:
            exc = getattr(__import__("builtins"), rec["raises"]["class"], None)
            if not (isinstance(exc, type) and issubclass(exc, Exception)):
                exc = RuntimeError
            raise exc(rec["raises"]["text"])
        value = rec["returns"]
        if role == "camera_enumerator":
            return [health.DetectedCamera(**c) for c in value]
        if role == "wrong_subnet_enumerator":
            return [health.WrongSubnetCamera(**c) for c in value]
        if role == "host_interface_network":
            return None if value is None else ipaddress.IPv4Network(value)
        return value

    return source


def _dec(value: Any, tmp: str) -> Any:
    if isinstance(value, dict):
        if set(value) == {"$datetime"}:
            return datetime.datetime.fromisoformat(value["$datetime"])
        return {k: _dec(v, tmp) for k, v in value.items()}
    if isinstance(value, list):
        return [_dec(v, tmp) for v in value]
    if isinstance(value, str):
        return value.replace(TMP_TOKEN, tmp)
    return value


def _replay_one(case: dict, tmp: str) -> Any:
    import multi_camera.acquisition.health as health
    import unittest.mock as mock

    name = case["function"]
    ctx = _Ctx(tmp, None)
    args = _dec(case.get("args", {}), tmp)
    if name == "HealthConfig.from_env":
        env = args["env"]
        with mock.patch.dict(os.environ, env, clear=False) if not case["env_passed"] else mock.patch.dict(os.environ, {}):
            return _enc(_S.orig[name](health.HealthConfig, env if case["env_passed"] else None), ctx)

    lease = case.get("lease_file")
    if lease:
        path = Path(lease["path"].replace(TMP_TOKEN, tmp))
        if TMP_TOKEN in lease["path"]:
            path.parent.mkdir(parents=True, exist_ok=True)
            if lease["kind"] == "file":
                path.write_text(lease["text"])
                ts = datetime.datetime.fromisoformat(lease["mtime"]).timestamp()
                os.utime(path, (ts, ts))
            elif lease["kind"] == "directory":
                path.mkdir(exist_ok=True)
        elif lease["kind"] != "missing" or path.exists():
            raise AssertionError(f"replay: lease file outside the temp dir: {lease['path']} ({lease['kind']})")

    sources = case.get("sources", {})
    fn = _S.orig[name]
    kwargs: dict[str, Any] = dict(args)
    if name in ("severity_changed",):
        kwargs["new_report"] = health.HealthCheckReport.model_validate(kwargs["new_report"])
        if kwargs.get("previous") is not None:
            kwargs["previous"] = health.HealthCheckReport.model_validate(kwargs["previous"])
    if "config" in kwargs:
        kwargs["config"] = health.HealthConfig(**kwargs["config"])
    if "lease_file" in kwargs:
        kwargs["lease_file"] = Path(kwargs["lease_file"])
    if kwargs.get("host_interface_subnet") is not None:
        kwargs["host_interface_subnet"] = ipaddress.IPv4Network(kwargs["host_interface_subnet"])
    if kwargs.get("excluded_serials") is not None:
        kwargs["excluded_serials"] = set(kwargs["excluded_serials"])
    if "recorder" in case:
        kwargs["recorder"] = None if case["recorder"] is None else _ReplayRecorder(case["recorder"])
    if "cam" in case:
        kwargs["cam"] = _ReplayCam(case["cam"])
    for param, role in PARAM_ROLES.get(name, {}).items():
        if name == "run_health_check":
            continue  # served through the module defaults below
        if role in sources or param == "enumerator" or param == "ip_addr_runner":
            kwargs[param] = _replay_source(role, sources.get(role, []), health)
    patches = [mock.patch.object(health, gname, _replay_source(role, sources.get(role, []), health))
               for role, gname in SOURCE_GLOBALS.items()]
    for p in patches:
        p.start()
    try:
        if _is_positional_only(inspect.signature(fn)):
            result = fn(*kwargs.values())
        else:
            result = fn(**kwargs)
    finally:
        for p in patches:
            p.stop()
    return _enc(result, ctx)


def _replay_all(cases: list[dict]) -> list[dict]:
    failures = []
    for n, case in enumerate(cases):
        with tempfile.TemporaryDirectory(prefix="mct-wp06-health-replay-") as tmp:
            try:
                got = _replay_one(case, tmp)
            except Exception as e:  # noqa: BLE001
                if "raises" in case and case["raises"]["class"] == type(e).__name__:
                    continue
                failures.append({"index": n, "test": case["test"], "function": case["function"],
                                 "error": f"{type(e).__name__}: {e}"})
                continue
        if "raises" in case:
            failures.append({"index": n, "test": case["test"], "function": case["function"],
                             "error": "replay returned, the recording raised"})
        elif got != case["result"]:
            failures.append({"index": n, "test": case["test"], "function": case["function"],
                             "error": "replay result differs",
                             "got": json.dumps(got, ensure_ascii=False)[:1500],
                             "want": json.dumps(case["result"], ensure_ascii=False)[:1500]})
    return failures


# --------------------------------------------------------------------------------------
# Parent
# --------------------------------------------------------------------------------------

def _dump(obj: Any) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def build() -> tuple[dict[str, bytes], list[str], dict]:
    problems: list[str] = []
    tests = sorted(TEST_DIR.glob(TEST_GLOB))
    with tempfile.TemporaryDirectory(prefix="mct-wp06-health-") as tmp:
        work = Path(tmp) / "work"
        work.mkdir()
        base = Path(tmp) / "pytest-tmp"
        out = Path(tmp) / "raw.json"
        log = Path(tmp) / "guard.log"
        env = {k: v for k, v in os.environ.items()
               if k not in ("DEPLOYMENT_MODE", "NETWORK_INTERFACE", "DHCP_LEASE_FILE", "DHCP_EXPECTED_INTERFACE_IP",
                            "HEALTH_IDLE_POLL_S", "HEALTH_CACHE_TTL_S")}
        env.update({"MCT_NO_HW": "1", "MCT_DATAJOINT": "off", "MCT_GUARD_LOG": str(log), "PYTHONHASHSEED": "0",
                    "PYTHONDONTWRITEBYTECODE": "1", "MCT_HEALTH_CASES_OUT": str(out),
                    "MCT_HEALTH_BASETEMP": str(base),
                    "PYTHONPATH": os.pathsep.join([str(ORACLE_DIR), str(REPO_ROOT)])})
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "export_health_cases", "-p", "no:cacheprovider",
               "--rootdir", str(REPO_ROOT), "--basetemp", str(base), "-o", "addopts=", *map(str, tests)]
        proc = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
        tail = (proc.stdout or "").strip().splitlines()[-1:] or [""]
        tail = [re.sub(r" in [0-9.]+s.*$", "", tail[0])]  # drop the wall time
        if not out.exists():
            sys.stderr.write(proc.stdout[-4000:] + proc.stderr[-4000:])
            raise SystemExit(f"pytest produced no case file (exit {proc.returncode})")
        raw = json.loads(out.read_text(encoding="utf-8"))
        sys.path.insert(0, str(REPO_ROOT))
        sys.path.insert(0, str(ORACLE_DIR))
        import stub_recorder as sr
        guard = sr.guard_evidence(log)
        versions = sr.library_versions()
        oracle = sr.oracle_source_info()
        provisional = sr.PROVISIONAL_NOTE

    if proc.returncode != 0:
        problems.append(f"pytest exit {proc.returncode}: {tail[0]}")
    outcomes: dict[str, int] = {}
    for t in raw["tests"].values():
        outcomes[t["outcome"] or "none"] = outcomes.get(t["outcome"] or "none", 0) + 1
    if set(outcomes) != {"passed"}:
        problems.append(f"not every health test passed under the tracer: {outcomes}")
    if raw["sudo_trips"]:
        problems.append(f"the sudo remediation runner was reached {raw['sudo_trips']} time(s)")
    for f in raw["replay_failures"]:
        problems.append(f"replay mismatch: case {f['index']} {f['function']} ({f['test']}): {f['error']}"
                        + (f"\n   got  {f['got']}\n   want {f['want']}" if "got" in f else ""))
    if guard["port_3306_attempts"]:
        problems.append(f"guard recorded {guard['port_3306_attempts']} connection attempt(s) to :3306")

    per_test: dict[str, list[str]] = {}
    cases = []
    for case in raw["cases"]:
        ids = per_test.setdefault(case["test"], [])
        cid = f"{case['test']}#{len(ids)}"
        ids.append(cid)
        ordered = {"id": cid}
        for key in ("test", "function", "args", "defaulted", "now_passed", "env_passed", "recorder", "cam",
                    "lease_file", "sources", "injected", "result", "raises"):
            if key in case:
                ordered[key] = case[key]
        cases.append(ordered)
    by_function: dict[str, int] = {}
    for c in cases:
        by_function[c["function"]] = by_function.get(c["function"], 0) + 1
    by_file: dict[str, int] = {}
    for nodeid in raw["tests"]:
        by_file[nodeid.split("::")[0]] = by_file.get(nodeid.split("::")[0], 0) + 1

    cases_doc = {
        "comment": "One entry per top-level health call made by a test. To replay: build each source from "
                   "sources[role] (consume the calls in order: 'returns' or 'raises'), build the recorder "
                   "from recorder.cams (per attribute: int/str/bool/float/none, or unreadable = the read "
                   "raises), put lease_file in place (text, mtime), call the function with args, and compare "
                   "the JSON result. '<tmp>' is any scratch directory. Every case was replayed this way "
                   "against the Python function when this file was generated.",
        "run_time": RUN_TIME.isoformat(),
        "canonical_host": CANONICAL_HOST,
        "roles": SOURCE_GLOBALS,
        "cases": cases,
    }
    tests_doc = {
        "comment": "Every collected test of tests/acquisition/test_health_*.py. Tests without cases exercise "
                   "behaviour that is not a single health-function call (HealthIdlePoller threads, the TTL "
                   "FlirRecorder status flips) or belong to another fixture set: the operator-action busy "
                   "guards are fixtures/api/transcripts/matrix_409.json, the poller and routes are "
                   "health_poller.json and health_routes.json, classify_spinnaker_error and bump_config_hash "
                   "are fixtures/pure/{classify,hash}. The rest is ported by hand (plan Appendix F).",
        "tests": [{"id": nodeid, "outcome": t["outcome"], "doc": t["doc"], "cases": per_test.get(nodeid, [])}
                  for nodeid, t in raw["tests"].items()],
    }
    files = {"cases.json": _dump(cases_doc).encode("utf-8"), "tests.json": _dump(tests_doc).encode("utf-8")}
    manifest = {
        "fixture_set": "B6 health cases (plan 7.11; every tests/acquisition/test_health_* function)",
        "generator": "rust_acquisition/oracle/export_health_cases.py",
        "status": provisional,
        "equivalence_level": "E0 on the JSON result of each case",
        "oracle": oracle,
        "library_versions": versions,
        "test_files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tests},
        "pytest": {"summary": tail[0], "tests_by_file": by_file, "outcomes": outcomes},
        "cases": {"total": len(cases), "by_function": dict(sorted(by_function.items())),
                  "tests_with_cases": len(per_test), "tests_without_cases": len(raw["tests"]) - len(per_test),
                  "replayed_ok": len(cases) - len(raw["replay_failures"])},
        "sudo_remediation_runner_calls": raw["sudo_trips"],
        "files": {n: {"sha256": hashlib.sha256(d).hexdigest(), "bytes": len(d)} for n, d in sorted(files.items())},
        "guard_evidence": guard,
    }
    files["MANIFEST.json"] = _dump(manifest).encode("utf-8")
    return files, problems, manifest


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with the committed fixtures; write nothing")
    args = ap.parse_args(argv)
    files, problems, manifest = build()
    diffs = []
    for name, data in sorted(files.items()):
        target = OUT_DIR / name
        if not target.exists() or target.read_bytes() != data:
            diffs.append(name)
            if not args.check:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
    for p in problems:
        print(p, file=sys.stderr)
    verb = "differ from the committed fixtures" if args.check else "written"
    print(f"{manifest['pytest']['summary']}; {manifest['cases']['total']} case(s), "
          f"{manifest['cases']['replayed_ok']} replayed; {len(diffs)} file(s) {verb}"
          f"{': ' + ', '.join(diffs) if diffs else ''}; {len(problems)} problem(s); "
          f"guard: {json.dumps(manifest['guard_evidence'])}")
    return 1 if problems or (args.check and diffs) else 0


if __name__ == "__main__":
    sys.exit(main())
