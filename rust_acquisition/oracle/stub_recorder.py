"""Scenario-driven ``StubRecorder`` and the oracle harness around the Python app (WP06).

This module is the Python half of the L-API parity layer (plan §8 L-API, B5):

* :func:`load_scenario` reads ``fixtures/stub_scenarios/<id>.yaml`` (plus the shared
  ``_lib.yaml``) into one fully expanded dict.  Those YAML files are the **only**
  behaviour source for this stub and for the Rust ``MockEngine`` (WP43).  The format is
  documented in ``fixtures/stub_scenarios/README.md``.
* :class:`StubRecorder` subclasses the real ``FlirRecorder`` and replaces only the
  methods that touch PySpin.  Everything that is pure logic (``set_status``,
  ``set_progress``, ``_fire_diagnostic_once``, ``get_camera_status``,
  ``get_config_hash``, ``bump_config_hash``, salt and exclusion setters,
  ``stop_acquisition``) is the oracle's own code running on :class:`FakeCam` handles.
* :class:`OracleHarness` installs the stub, a frozen clock, deterministic disk,
  config-directory and health data sources and the DataJoint route stubs into the
  **unmodified** ``multi_camera.backend.fastapi`` module.

Safety (plan §9.0): importing this module loads the WP09 guards first, then registers
inert ``PySpin`` / ``simple_pyspin`` stand-ins (the same shape as
``tests/acquisition/conftest.py``).  No vendor code is imported, no camera is touched
and DataJoint cannot be reached.

The module is import-only; the generators are ``gen_api_transcripts.py``,
``gen_coercion_tables.py``, ``export_health_cases.py`` and ``parity/export_golden.py``.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import datetime as _real_datetime
import hashlib
import importlib.abc
import importlib.machinery
import importlib.metadata
import ipaddress
import json
import math
import os
import shutil as _real_shutil
import string
import subprocess
import sys
import threading
import time as _real_time
import types
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
RUST_ROOT = REPO_ROOT / "rust_acquisition"
FIXTURES = RUST_ROOT / "fixtures"
SCENARIO_DIR = FIXTURES / "stub_scenarios"
ORACLE_BASE_COMMIT = "4e91529"

# The oracle tree O (plan §2.1) is the import root when WP02 has materialised it and the
# caller points at it; otherwise the working tree, whose multi_camera/ must equal
# 4e91529 (checked by oracle_source_info()).  fastapi.py, health.py and recording_db.py
# are identical in O and 4e91529; the two O patches touch only write_image_queue and the
# first statements of start_acquisition, neither of which the stub inherits.
ORACLE_TREE = Path(os.environ.get("MCT_ORACLE_TREE") or REPO_ROOT).resolve()
for _p in (str(REPO_ROOT), str(ORACLE_TREE)):
    if _p in sys.path:
        sys.path.remove(_p)
sys.path.insert(0, str(REPO_ROOT))
if ORACLE_TREE != REPO_ROOT:
    sys.path.insert(0, str(ORACLE_TREE))

import rust_acquisition.oracle.guards as guards  # noqa: E402  (must precede multi_camera)

SCHEMA_VERSION = 1


# --------------------------------------------------------------------------------------
# PySpin stand-ins (no vendor code; plan §9.0)
# --------------------------------------------------------------------------------------


def _install_pyspin_standins() -> None:
    """Register inert ``PySpin`` and ``simple_pyspin`` modules.

    ``flir_recording_api`` needs the names at import time only (a base class for the
    interface event handler and two exception classes).  The stub recorder never calls
    into them.
    """
    if "PySpin" not in sys.modules:
        mod = types.ModuleType("PySpin")
        mod.__doc__ = "WP06 inert stand-in (not the vendor module)"

        class InterfaceEventHandler:  # noqa: D401
            def __init__(self, *args, **kwargs):
                pass

        class SpinnakerException(Exception):
            """Mirror of PySpin.SpinnakerException."""

        mod.InterfaceEventHandler = InterfaceEventHandler
        mod.SpinnakerException = SpinnakerException
        mod.IsReadable = lambda node: False
        mod.CStringPtr = lambda node: None
        guards.install_fake_pyspin(mod)
    if "simple_pyspin" not in sys.modules:
        mod = types.ModuleType("simple_pyspin")
        mod.__doc__ = "WP06 inert stand-in (not the real simple_pyspin)"

        class Camera:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("simple_pyspin stand-in: no cameras in the oracle harness")

        class CameraError(Exception):
            """Mirror of simple_pyspin.CameraError."""

        mod.Camera = Camera
        mod.CameraError = CameraError
        mod._SYSTEM = None
        mod.list_cameras = lambda: []
        sys.modules["simple_pyspin"] = mod


_install_pyspin_standins()


class _OsProxy:
    """``os`` with ``listdir`` of the config directory served from a scenario list."""

    def __init__(self, real, config_path: str):
        self._real = real
        self._config_path = config_path.rstrip("/")
        self.config_listing: list[str] = []

    def listdir(self, path="."):
        if str(path).rstrip("/") == self._config_path:
            return list(self.config_listing)
        return self._real.listdir(path)

    def __getattr__(self, name):
        return getattr(self._real, name)


def _import_backend():
    """Import the unmodified backend without reading the production ``/configs``."""
    import unittest.mock as mock

    real_listdir = os.listdir

    def safe_listdir(path="."):
        if str(path).startswith("/configs"):
            return []
        return real_listdir(path)

    with mock.patch("os.listdir", side_effect=safe_listdir):
        from multi_camera.backend import fastapi as backend
    return backend


# --------------------------------------------------------------------------------------
# Scenario loading
# --------------------------------------------------------------------------------------

TOP_KEYS = {
    "schema", "id", "title", "refs", "env", "clock", "utc_offset_minutes", "disk", "configs_dir",
    "sync_dj", "health", "recorder", "dj", "bridge", "steps", "files", "dv10", "provisional",
}
OP_KEYS = {
    "status", "progress", "block", "yield", "set", "raise", "diagnostic", "return", "wait_stop",
    "preview", "write_sidecar", "close", "configure", "use", "clear_cams",
}
STEP_KEYS = {
    "http", "ws_open", "ws_send", "ws_collect", "ws_close", "wait_status", "control", "sleep", "join",
    "expect_pending", "snapshot", "ws_reject",
}
METHODS = {
    "configure_cameras", "reset", "reset_cameras", "start_acquisition", "validate_sync",
    "restore_camera_defaults", "force_camera_ip", "close",
}


class ScenarioError(ValueError):
    """A scenario file is malformed."""


def _yaml_load(path: Path) -> Any:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_library(scenario_dir: Path = SCENARIO_DIR) -> dict:
    lib = _yaml_load(scenario_dir / "_lib.yaml") or {}
    for key in lib:
        if key not in {"schema", "cams", "camera_configs", "ops", "health", "values", "recorders"}:
            raise ScenarioError(f"_lib.yaml: unknown section {key!r}")
    return lib


def _resolve_refs(node: Any, lib: dict, where: str) -> Any:
    """Expand ``"@section.name"`` value references and ``{use: name}`` op macros."""
    if isinstance(node, str) and node.startswith("@"):
        section, _, name = node[1:].partition(".")
        try:
            return _resolve_refs(copy.deepcopy(lib[section][name]), lib, where)
        except KeyError:
            raise ScenarioError(f"{where}: unknown library reference {node!r}") from None
    if isinstance(node, list):
        out: list = []
        for item in node:
            if isinstance(item, dict) and set(item) == {"use"}:
                try:
                    macro = lib["ops"][item["use"]]
                except KeyError:
                    raise ScenarioError(f"{where}: unknown op macro {item['use']!r}") from None
                out.extend(_resolve_refs(copy.deepcopy(macro), lib, where))
            else:
                out.append(_resolve_refs(item, lib, where))
        return out
    if isinstance(node, dict):
        return {k: _resolve_refs(v, lib, where) for k, v in node.items()}
    return node


def _check_ops(ops: Any, where: str) -> None:
    if not isinstance(ops, list):
        raise ScenarioError(f"{where}: expected a list of ops, got {type(ops).__name__}")
    for i, op in enumerate(ops):
        if not isinstance(op, dict) or len(op) != 1:
            raise ScenarioError(f"{where}[{i}]: each op is a single-key mapping, got {op!r}")
        (name,) = op
        if name not in OP_KEYS:
            raise ScenarioError(f"{where}[{i}]: unknown op {name!r}")


def load_scenario(path: Path, lib: dict | None = None) -> dict:
    """Load one scenario, expand library references and validate its shape."""
    path = Path(path)
    lib = lib if lib is not None else load_library(path.parent)
    raw = _yaml_load(path)
    if not isinstance(raw, dict):
        raise ScenarioError(f"{path}: not a mapping")
    unknown = set(raw) - TOP_KEYS
    if unknown:
        raise ScenarioError(f"{path}: unknown keys {sorted(unknown)}")
    if raw.get("schema") != SCHEMA_VERSION:
        raise ScenarioError(f"{path}: schema must be {SCHEMA_VERSION}")
    if raw.get("id") != path.stem:
        raise ScenarioError(f"{path}: id {raw.get('id')!r} must equal the file stem")
    sc = _resolve_refs(raw, lib, str(path))
    sc.setdefault("title", "")
    sc.setdefault("refs", [])
    sc.setdefault("env", {})
    sc.setdefault("clock", "2026-03-07T14:05:09.123456")
    sc.setdefault("utc_offset_minutes", 0)
    sc.setdefault("disk", {"total": 1_000_000_000_000, "free": 400_000_000_000})
    sc.setdefault("configs_dir", [])
    sc.setdefault("sync_dj", "noop")
    sc["health"] = {**copy.deepcopy(lib.get("health", {}).get("default", {})), **(sc.get("health") or {})}
    sc.setdefault("recorder", {})
    sc["recorder"].setdefault("initial", {})
    sc["recorder"].setdefault("methods", {})
    sc["recorder"].setdefault("bump_salts", [])
    sc.setdefault("dj", {"mode": "stubbed"})
    sc.setdefault("bridge", {})
    sc.setdefault("files", [])
    sc.setdefault("steps", [])
    for name, script in sc["recorder"]["methods"].items():
        if name not in METHODS:
            raise ScenarioError(f"{path}: unknown recorder method {name!r}")
        calls = script["calls"] if isinstance(script, dict) else [script]
        for j, ops in enumerate(calls):
            _check_ops(ops, f"{path}: recorder.methods.{name}[{j}]")
    for i, step in enumerate(sc["steps"]):
        if not isinstance(step, dict) or not (set(step) & STEP_KEYS):
            raise ScenarioError(f"{path}: steps[{i}] has no known step kind: {step!r}")
    return sc


def scenario_paths(scenario_dir: Path = SCENARIO_DIR) -> list[Path]:
    return sorted(p for p in scenario_dir.glob("*.yaml") if not p.name.startswith("_"))


# --------------------------------------------------------------------------------------
# Frozen clock and module proxies
# --------------------------------------------------------------------------------------


class FrozenClock:
    """A wall clock that only moves when a scenario step moves it.

    ``utc`` is the frozen UTC instant; local naive time is ``utc + utc_offset``.
    ``monotonic`` is independent and starts at 1000.0 s.
    """

    def __init__(self, iso_utc: str, utc_offset_minutes: int = 0):
        self.utc = _real_datetime.datetime.fromisoformat(iso_utc)
        self.offset = _real_datetime.timedelta(minutes=utc_offset_minutes)
        self.monotonic = 1000.0

    def set(self, iso_utc: str) -> None:
        self.utc = _real_datetime.datetime.fromisoformat(iso_utc)

    def advance(self, seconds: float) -> None:
        self.utc += _real_datetime.timedelta(seconds=seconds)
        self.monotonic += seconds

    def local(self) -> _real_datetime.datetime:
        return self.utc + self.offset


def make_datetime_proxy(clock: FrozenClock):
    """A stand-in for the ``datetime`` module whose 'now' calls read ``clock``."""

    class FrozenDateTime(_real_datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return clock.local()
            return clock.utc.replace(tzinfo=_real_datetime.timezone.utc).astimezone(tz)

        @classmethod
        def utcnow(cls):
            return clock.utc

        @classmethod
        def today(cls):
            return clock.local()

    class FrozenDate(_real_datetime.date):
        @classmethod
        def today(cls):
            return clock.local().date()

    class Proxy:
        datetime = FrozenDateTime
        date = FrozenDate

        def __getattr__(self, name):
            return getattr(_real_datetime, name)

    return Proxy()


class _TimeProxy:
    def __init__(self, clock: FrozenClock):
        self._clock = clock

    def monotonic(self) -> float:
        return self._clock.monotonic

    def __getattr__(self, name):
        return getattr(_real_time, name)


class _ShutilProxy:
    """``shutil`` with ``disk_usage`` answered from the scenario."""

    def __init__(self, disk: dict):
        self.disk = disk

    def disk_usage(self, path):
        if "error" in self.disk:
            raise OSError(self.disk["error"])
        total, free = int(self.disk["total"]), int(self.disk["free"])
        return _real_shutil._ntuple_diskusage(total, total - free, free)

    def __getattr__(self, name):
        return getattr(_real_shutil, name)


# --------------------------------------------------------------------------------------
# Fake camera handles and exceptions
# --------------------------------------------------------------------------------------


def make_exception(spec: dict) -> BaseException:
    """Build the exception a scenario names as ``{class: Name, text: "..."}``."""
    import builtins

    name, text = spec["class"], spec.get("text", "")
    if name == "CameraError":
        cls = sys.modules["simple_pyspin"].CameraError
    elif name == "SpinnakerException":
        cls = sys.modules["PySpin"].SpinnakerException
    else:
        cls = getattr(builtins, name, None)
        if not (isinstance(cls, type) and issubclass(cls, BaseException)):
            raise ScenarioError(f"unknown exception class {name!r}")
    return cls(text) if text != "" or "text" in spec else cls()


class _NodeMapReached(Exception):
    """Raised by FakeCam.cam.GetNodeMap(): the real lookup in restore_camera_defaults passed."""


class _FakeSpinHandle:
    def GetNodeMap(self):
        raise _NodeMapReached()


class FakeCam:
    """What the oracle reads from a ``simple_pyspin.Camera`` outside a trial.

    Spec keys: ``serial``, ``pixel_format``, ``binning_horizontal``, ``binning_vertical``,
    ``width``, ``height``, ``sync_offset`` (int or float, the latched PTP offset),
    ``ip`` (dotted quad), ``link_speed`` (bit/s), ``throughput`` (bytes/s),
    ``read_error`` ``{class, text, attrs?}`` (every listed attribute read raises; all
    of them when ``attrs`` is absent) and ``latch_error`` ``{class, text}``
    (``GevIEEE1588DataSetLatch()`` raises).  A key that is absent makes the attribute
    read raise ``AttributeError``, which the health snapshot treats as "unreadable".
    """

    _ATTRS = {
        "DeviceSerialNumber": "serial",
        "PixelFormat": "pixel_format",
        "BinningHorizontal": "binning_horizontal",
        "BinningVertical": "binning_vertical",
        "Width": "width",
        "Height": "height",
        "GevIEEE1588OffsetFromMasterLatched": "sync_offset",
        "GevLinkSpeed": "link_speed",
        "DeviceLinkThroughputLimit": "throughput",
    }

    def __init__(self, spec: dict):
        self.__dict__["_spec"] = dict(spec)
        self.__dict__["cam"] = _FakeSpinHandle()

    def _maybe_fail(self, name: str) -> None:
        err = self._spec.get("read_error")
        if err and ("attrs" not in err or name in err["attrs"]):
            raise make_exception(err)

    def GevIEEE1588DataSetLatch(self) -> None:
        err = self._spec.get("latch_error")
        if err:
            raise make_exception(err)

    def __getattr__(self, name: str):
        if name == "GevCurrentIPAddress":
            self._maybe_fail(name)
            if "ip" not in self._spec:
                raise AttributeError(name)
            return int(ipaddress.IPv4Address(self._spec["ip"]))
        key = self._ATTRS.get(name)
        if key is None:
            raise AttributeError(name)
        self._maybe_fail(name)
        if key not in self._spec:
            raise AttributeError(name)
        return self._spec[key]

    def spec(self) -> dict:
        return dict(self._spec)


# --------------------------------------------------------------------------------------
# StubRecorder
# --------------------------------------------------------------------------------------

backend = _import_backend()
from multi_camera.acquisition import health as health_module  # noqa: E402
from multi_camera.acquisition.flir_recording_api import FlirRecorder  # noqa: E402


def _substitute(node: Any, args: dict) -> Any:
    """``"$name"`` → the typed call argument; ``"...${name}..."`` → string substitution;
    ``{"$datetime": iso}`` → ``datetime``; ``{"$bytes_b64": s}`` → ``bytes``."""
    if isinstance(node, str):
        if node.startswith("$") and node[1:] in args:
            return args[node[1:]]
        if "${" in node:
            return string.Template(node).safe_substitute({k: "" if v is None else v for k, v in args.items()})
        return node
    if isinstance(node, list):
        return [_substitute(x, args) for x in node]
    if isinstance(node, dict):
        if set(node) == {"$datetime"}:
            return _real_datetime.datetime.fromisoformat(_substitute(node["$datetime"], args))
        if set(node) == {"$bytes_b64"}:
            return base64.b64decode(node["$bytes_b64"])
        return {k: _substitute(v, args) for k, v in node.items()}
    return node


def synth_sidecar(spec: dict) -> dict:
    """The synthetic JSON sidecar of the ``write_sidecar`` op (formula is normative for
    the Rust mock, which must write the same file bytes: ``json.dumps`` defaults)."""
    serials = [str(s) for s in spec["serials"]]
    n = int(spec.get("n_frames", 30))
    base = int(spec.get("base_timestamp_ns", 1_000_000_000_000))
    period = int(spec.get("frame_period_ns", 34_400_000))
    first_id = int(spec.get("first_frame_id", 1000))
    ts = [[base + i * period + c * 100 for c in range(len(serials))] for i in range(n)]
    ids = [[first_id + i for _ in serials] for i in range(n)]
    for o in spec.get("timestamp_offsets", []):
        ts[o["frame"]][o["cam"]] += int(o["add_ns"])
    for o in spec.get("frame_id_offsets", []):
        for i in range(o["frame"], n):
            ids[i][o["cam"]] += int(o["add"])
    data = {
        "serials": serials,
        "timestamps": ts,
        "frame_id": ids,
        "real_times": [[0.0] * len(serials) for _ in range(n)],
        "exposure_times": [15000] * len(serials),
        "frame_rates_requested": [30] * len(serials),
        "frame_rates_binning": [30] * len(serials),
        "camera_config_hash": spec.get("camera_config_hash", "deadbeef"),
        "camera_info": {s: {} for s in serials},
        "meta_info": {},
        "system_info": {},
    }
    data.update(spec.get("extra", {}))
    return data


def synth_preview_frames(spec: dict) -> list:
    """Deterministic raw frames for the ``preview`` op: pixel (y, x) of camera c is
    ``(x * 3 + y * 5 + c * 40 + value) % 256`` as uint8, single channel."""
    import cv2
    import numpy as np

    h, w = int(spec["height"]), int(spec["width"])
    conv = {"BayerRG8": cv2.COLOR_BAYER_RG2RGB, "BayerBG8": cv2.COLOR_BAYER_BG2RGB, "Mono8": cv2.COLOR_GRAY2RGB}
    yy, xx = np.mgrid[0:h, 0:w]
    frames = []
    for c, serial in enumerate(spec["serials"]):
        img = ((xx * 3 + yy * 5 + c * 40 + int(spec.get("value", 0))) % 256).astype(np.uint8)
        frames.append((img, conv[spec.get("pixel_format", "BayerRG8")], str(serial)))
    return frames


class StubRecorder(FlirRecorder):
    """``FlirRecorder`` with every PySpin-touching method replaced by a scenario script.

    Hard-coded invariants (they are properties of the real class, not of a scenario):

    * construction calls ``set_status("Uninitialized")`` (``fra:942``);
    * ``close()`` empties ``cams`` and clears ``config_file`` and leaves
      ``camera_config`` alone (``fra:2537-2587``); ``reset()`` is ``close()``;
    * ``start_acquisition`` clears the stop latch first (oracle O patch 2, K31 fix) and
      clears the diagnostic dedupe set after its first ``status`` op (``fra:1522``);
    * ``restore_camera_defaults`` runs the real handle lookup, so the not-found
      ``ValueError`` text is the oracle's.

    A method without a script raises ``AssertionError`` so that an incomplete scenario
    fails loudly instead of inventing behaviour.
    """

    def __init__(self, scenario: dict, status_callback=None, diagnostics_callback=None):
        # Deliberately no super().__init__(): it opens the Spinnaker system.
        self._scenario = scenario
        self._script = scenario["recorder"]
        self._call_counts: dict[str, int] = {}
        self.calls: list[dict] = []
        self.stop_recording = threading.Event()
        self.stop_frame_set = threading.Event()
        self.frame_counter_lock = threading.Lock()
        self.stop_frame = 0
        self.preview_callback = None
        self.image_queue_dict = {}
        self.iface = None
        self.system = None
        self.status_callback = status_callback
        self.diagnostics_callback = diagnostics_callback
        self._diagnostics_fired: set[tuple[str, str]] = set()
        self._diagnostics_fired_lock = threading.Lock()
        self._event_handlers: list = []
        self._bump_salts = list(self._script["bump_salts"])
        initial = self._script["initial"]
        self.cams = [FakeCam(c) for c in initial.get("cams", [])]
        self.config_file = initial.get("config_file")
        self.camera_config = copy.deepcopy(initial.get("camera_config"))
        self.excluded_serials = {str(s) for s in initial.get("excluded_serials", [])}
        self._config_hash_salt = initial.get("salt", "")
        self.set_status(initial.get("status", "Uninitialized"))

    # -- bookkeeping -------------------------------------------------------------------

    def _log(self, method: str, **args) -> None:
        self.calls.append({"method": method, "args": _jsonable(args)})

    def _ops_for(self, method: str) -> list:
        script = self._script["methods"].get(method)
        if script is None:
            raise AssertionError(f"StubRecorder.{method} called but the scenario has no script for it")
        n = self._call_counts.get(method, 0)
        self._call_counts[method] = n + 1
        calls = script["calls"] if isinstance(script, dict) else [script]
        return calls[min(n, len(calls) - 1)]

    def _steps(self, method: str, ops: list, args: dict) -> Iterator[tuple]:
        """Interpret ops.  Yields ``("sleep", s, frees_loop)`` / ``("await", coro)``
        requests to the sync or async driver and finally ``("return", value)``."""
        first_status_seen = False
        for raw in ops:
            ((name, value),) = raw.items()
            value = _substitute(value, args)
            if name == "status":
                self.set_status(value)
                if method == "start_acquisition" and not first_status_seen:
                    with self._diagnostics_fired_lock:
                        self._diagnostics_fired.clear()
                first_status_seen = True
            elif name == "progress":
                self.set_progress(value)
            elif name == "block":
                yield ("sleep", float(value), False)
            elif name == "yield":
                yield ("sleep", float(value), True)
            elif name == "set":
                for k, v in value.items():
                    if k == "cams":
                        self.cams = [FakeCam(c) for c in v]
                    elif k in ("camera_config", "config_file"):
                        setattr(self, k, copy.deepcopy(v))
                    else:
                        raise ScenarioError(f"set: unknown attribute {k!r}")
            elif name == "clear_cams":
                self.cams = []
            elif name == "close":
                self.close()
            elif name == "configure":
                if value is not None and value != "":
                    yield ("await", self.configure_cameras(value))
            elif name == "raise":
                raise make_exception(value)
            elif name == "diagnostic":
                self._fire_diagnostic_once(
                    camera_serial=value["serial"], code=value["code"], level=value["level"],
                    message=value["message"], details=value.get("details"),
                    remediation=value.get("remediation"),
                )
            elif name == "wait_stop":
                deadline = _real_time.monotonic() + float(value)
                while not self.stop_recording.is_set() and _real_time.monotonic() < deadline:
                    yield ("sleep", 0.02, True)
            elif name == "preview":
                cb = args.get("preview_callback")
                if cb is not None:
                    cb(None if value is None else synth_preview_frames(value))
            elif name == "write_sidecar":
                path = Path(value["path"])
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(synth_sidecar(value)))
            elif name == "return":
                yield ("return", value)
                return
            else:  # pragma: no cover - load_scenario validates op names
                raise ScenarioError(f"unknown op {name!r}")
        yield ("return", None)

    def _run_sync(self, method: str, args: dict):
        for req in self._steps(method, self._ops_for(method), args):
            if req[0] == "sleep":
                _real_time.sleep(req[1])
            elif req[0] == "await":
                raise ScenarioError(f"{method}: 'configure' op needs an async method")
            else:
                return req[1]

    async def _run_async(self, method: str, args: dict):
        for req in self._steps(method, self._ops_for(method), args):
            if req[0] == "sleep":
                if req[2]:
                    await asyncio.sleep(req[1])
                else:
                    _real_time.sleep(req[1])  # holds the event loop, as PySpin calls do (K35)
            elif req[0] == "await":
                await req[1]
            else:
                return req[1]

    # -- scripted FlirRecorder surface ---------------------------------------------------

    async def configure_cameras(self, config_file: str = None, num_cams: int = None, trigger: bool = True):
        self._log("configure_cameras", config_file=config_file)
        return await self._run_async(
            "configure_cameras",
            {"config_file": config_file, "config_name": os.path.basename(config_file or "")},
        )

    async def reset_cameras(self):
        self._log("reset_cameras")
        return await self._run_async("reset_cameras", {"saved_config": self.config_file})

    def start_acquisition(self, recording_path=None, preview_callback=None, max_frames: int = 1000,
                          diagnostics_level: int = 1, timespread_alert_threshold_ms: float = 5.0,
                          sync_timeout_s: float = 5.0, nic_interface=None, disk_device=None,
                          frame_skip_recovery: bool = True):
        self._log("start_acquisition", recording_path=recording_path, max_frames=max_frames,
                  diagnostics_level=diagnostics_level, frame_skip_recovery=frame_skip_recovery,
                  preview=preview_callback is not None)
        self.stop_frame_set.clear()
        self.stop_recording.clear()
        return self._run_sync("start_acquisition", {
            "recording_path": recording_path, "max_frames": max_frames,
            "diagnostics_level": diagnostics_level, "frame_skip_recovery": frame_skip_recovery,
            "preview_callback": preview_callback,
        })

    def validate_sync(self, n_frames: int = 100, timespread_threshold_ms: float = 5.0) -> dict:
        self._log("validate_sync", n_frames=n_frames)
        return self._run_sync("validate_sync", {"n_frames": n_frames})

    def stop_acquisition(self):
        self._log("stop_acquisition")
        super().stop_acquisition()

    def set_excluded_serials(self, serials) -> None:
        super().set_excluded_serials(serials)
        self._log("set_excluded_serials", serials=sorted(self.excluded_serials))

    def set_salt(self, salt: str) -> None:
        self._log("set_salt", salt=salt)
        super().set_salt(salt)

    def bump_config_hash(self, reason: str | None = None) -> str:
        import unittest.mock as mock

        self._log("bump_config_hash", reason=reason)
        if not self._bump_salts:
            raise AssertionError("bump_config_hash called but recorder.bump_salts is exhausted")
        salt = self._bump_salts.pop(0)
        with mock.patch("secrets.token_hex", lambda n=None: salt):
            return super().bump_config_hash(reason)

    def restore_camera_defaults(self, serial: str) -> None:
        self._log("restore_camera_defaults", serial=serial)
        try:
            super().restore_camera_defaults(serial)  # real lookup; ValueError text is the oracle's
        except _NodeMapReached:
            pass
        self._run_sync("restore_camera_defaults", {"serial": serial})

    def force_camera_ip(self, mac: str, ip=None, mask=None, gateway: str = "0.0.0.0", **kwargs) -> dict:
        self._log("force_camera_ip", mac=mac, ip=ip, mask=mask, gateway=gateway)
        return self._run_sync("force_camera_ip", {"mac": mac, "ip": ip, "mask": mask, "gateway": gateway})

    def close(self):
        self._log("close")
        if "close" in self._script["methods"]:
            self._run_sync("close", {})
        self.cams = []
        self.iface = None
        self.system = None
        self.config_file = None

    def reset(self):
        self._log("reset")
        if "reset" in self._script["methods"]:
            self._run_sync("reset", {})
        self.cams = []
        self.iface = None
        self.system = None
        self.config_file = None

    def _get_pyspin_system(self):  # never reached; belt and braces
        raise AssertionError("StubRecorder must not open a Spinnaker system")


def _jsonable(value: Any) -> Any:
    """A JSON-safe, deterministic rendering used for call logs and snapshots."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_jsonable(v) for v in value)
    if isinstance(value, float):
        if math.isnan(value):
            return {"$float": "nan"}
        if math.isinf(value):
            return {"$float": "inf" if value > 0 else "-inf"}
        return value
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, (_real_datetime.datetime, _real_datetime.date)):
        return value.isoformat()
    if isinstance(value, bytes):
        return {"$bytes_b64": base64.b64encode(value).decode()}
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return repr(value)


# --------------------------------------------------------------------------------------
# DataJoint route stubs
# --------------------------------------------------------------------------------------

_CALIBRATE_MOD = "multi_camera.datajoint.calibrate_cameras"
_STUB_MODS = (_CALIBRATE_MOD, "multi_camera.backend.annotation", "multi_camera.backend.smpl")


class _DelayedStubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Serves ``multi_camera.datajoint.calibrate_cameras`` as a stub whose *import*
    takes ``import_delay`` seconds, like the real module's heavy import that freezes
    the Python event loop inside ``/calibrate`` (Appendix B, "F (import phase)")."""

    def __init__(self, harness: "OracleHarness"):
        self.harness = harness

    def find_spec(self, fullname, path=None, target=None):
        if fullname == _CALIBRATE_MOD:
            return importlib.machinery.ModuleSpec(fullname, self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        cfg = self.harness.scenario["dj"].get("calibrate", {})
        _real_time.sleep(float(cfg.get("import_delay", 0)))
        harness = self.harness

        def run_calibration(**kwargs):
            harness.dj_calls.append({"fn": "run_calibration", "args": _jsonable(kwargs)})
            _real_time.sleep(float(cfg.get("delay", 0)))
            if cfg.get("raise"):
                raise make_exception(cfg["raise"])

        module.run_calibration = run_calibration


# --------------------------------------------------------------------------------------
# Harness
# --------------------------------------------------------------------------------------


class OracleHarness:
    """Wire one scenario into the unmodified backend module.

    Use as a context manager around the lifetime of the app (TestClient or uvicorn).
    The process's CWD must be a scratch directory: the backend resolves
    ``data/recordings.db`` and recording paths against it, exactly as production does
    against ``/``.
    """

    def __init__(self, scenario: dict, workdir: Path):
        self.scenario = scenario
        self.workdir = Path(workdir)
        self.clock = FrozenClock(scenario["clock"], scenario["utc_offset_minutes"])
        self.stub: StubRecorder | None = None
        self.dj_calls: list[dict] = []
        self.insight_calls: list[dict] = []
        self.health = copy.deepcopy(scenario["health"])
        self._saved: list[tuple[Any, str, Any]] = []
        self._saved_env: dict[str, str | None] = {}
        self._finder: _DelayedStubFinder | None = None
        self._saved_modules: dict[str, Any] = {}
        self._os_proxy = _OsProxy(os, backend.CONFIG_PATH)
        self._shutil_proxy = _ShutilProxy(dict(scenario["disk"]))
        self.lease_path = self.workdir / "dhcpd.leases"

    # -- patch helpers -------------------------------------------------------------------

    def _patch(self, obj: Any, name: str, value: Any) -> None:
        self._saved.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def __enter__(self) -> "OracleHarness":
        sc = self.scenario
        if Path.cwd().resolve() != self.workdir.resolve():
            raise RuntimeError("OracleHarness needs CWD == workdir (data/ is CWD-relative)")
        (self.workdir / "data").mkdir(exist_ok=True)
        for k, v in {"DEPLOYMENT_MODE": "laptop", "NETWORK_INTERFACE": "enp5s0",
                     "DHCP_LEASE_FILE": str(self.lease_path), **sc["env"]}.items():
            self._saved_env[k] = os.environ.get(k)
            os.environ[k] = str(v)
        for k in ("DHCP_EXPECTED_INTERFACE_IP", "HEALTH_IDLE_POLL_S", "HEALTH_CACHE_TTL_S"):
            if k not in sc["env"]:
                self._saved_env.setdefault(k, os.environ.get(k))
                os.environ.pop(k, None)

        # Fresh process-global state: the previous app instance may have bound these to
        # another event loop.
        self._patch(backend, "_global_state", backend.GlobalState())
        self._patch(backend, "manager", backend.ConnectionManager())
        self._patch(backend, "diagnostics_manager", backend.DiagnosticsManager())
        backend.AppStatus.should_exit = False

        dt_proxy = make_datetime_proxy(self.clock)
        self._patch(backend, "datetime", dt_proxy)
        self._patch(health_module, "datetime", dt_proxy)
        self._patch(backend, "time", _TimeProxy(self.clock))
        self._patch(backend, "shutil", self._shutil_proxy)
        self._os_proxy.config_listing = list(sc["configs_dir"])
        self._patch(backend, "os", self._os_proxy)

        def make_recorder(status_callback=None, diagnostics_callback=None):
            self.stub = StubRecorder(sc, status_callback, diagnostics_callback)
            return self.stub

        self._patch(backend, "FlirRecorder", make_recorder)

        if sc["sync_dj"] == "noop":
            self._patch(backend, "synchronize_to_datajoint", lambda db: None)
        elif isinstance(sc["sync_dj"], dict) and "raise" in sc["sync_dj"]:
            def failing_sync(db, _spec=sc["sync_dj"]["raise"]):
                raise make_exception(_spec)
            self._patch(backend, "synchronize_to_datajoint", failing_sync)
        elif sc["sync_dj"] != "real":
            raise ScenarioError(f"sync_dj: {sc['sync_dj']!r}")

        self._install_health_sources()
        self._install_dj()
        self._install_insight_tap()
        self._write_lease_file()
        for f in sc["files"]:
            self.write_file(f)
        return self

    def __exit__(self, *exc) -> None:
        if self._finder is not None:
            sys.meta_path.remove(self._finder)
        for name in _STUB_MODS:
            sys.modules.pop(name, None)
        for name, mod in self._saved_modules.items():
            if mod is not None:
                sys.modules[name] = mod
        for obj, name, value in reversed(self._saved):
            setattr(obj, name, value)
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        backend.AppStatus.should_exit = False

    # -- health data sources (the "injectable roots" of plan §7.11) ------------------------

    def _install_health_sources(self) -> None:
        h = self

        def ip_addr_runner(interface, timeout_s=1.0):
            src = h.health.get("ip_addr")
            if isinstance(src, dict) and "raise" in src:
                raise make_exception(src["raise"])
            return src or ""

        def host_subnet(interface):
            net = h.health.get("host_subnet")
            return ipaddress.IPv4Network(net) if net else None

        def camera_enumerator():
            src = h.health.get("enumerated", [])
            if isinstance(src, dict) and "raise" in src:
                raise make_exception(src["raise"])
            return [health_module.DetectedCamera(**c) for c in src]

        def wrong_subnet_enumerator():
            return [health_module.WrongSubnetCamera(**c) for c in h.health.get("wrong_subnet", [])]

        def link_state(interface, timeout_s=1.0):
            return dict(h.health.get("link_state", {"present": False, "carrier": None, "mtu": None}))

        def sysctl_int(key, timeout_s=1.0):
            return h.health.get("rmem_max") if key == "net.core.rmem_max" else None

        power = lambda key: (lambda: (h.health.get("power") or {}).get(key))  # noqa: E731
        self._patch(health_module, "_default_ip_addr_runner", ip_addr_runner)
        self._patch(health_module, "_get_host_interface_network", host_subnet)
        self._patch(health_module, "_default_camera_enumerator", camera_enumerator)
        self._patch(health_module, "_default_wrong_subnet_enumerator", wrong_subnet_enumerator)
        self._patch(health_module, "_read_link_state", link_state)
        self._patch(health_module, "_read_sysctl_int", sysctl_int)
        self._patch(health_module, "_read_ac_online", power("ac_online"))
        self._patch(health_module, "_read_battery_percent", power("battery_percent"))
        self._patch(health_module, "_read_power_profile", power("power_profile"))

        # check_camera_reachability binds its default enumerator at def time; the
        # /new_trial preflight calls it without one.
        real_check = backend.check_camera_reachability

        def check_camera_reachability(*args, **kwargs):
            kwargs.setdefault("enumerator", camera_enumerator)
            return real_check(*args, **kwargs)

        self._patch(backend, "check_camera_reachability", check_camera_reachability)

    def _write_lease_file(self) -> None:
        lease = self.health.get("lease_file")
        if lease is None:
            if self.lease_path.exists():
                self.lease_path.unlink()
            return
        self.lease_path.write_text(lease.get("text", ""))
        mtime = (self.clock.utc.replace(tzinfo=_real_datetime.timezone.utc).timestamp()
                 - float(lease.get("age_s", 0)))
        os.utime(self.lease_path, (mtime, mtime))

    # -- DataJoint routes ------------------------------------------------------------------

    def _install_dj(self) -> None:
        dj = self.scenario["dj"]
        mode = dj.get("mode", "stubbed")
        if mode == "unreachable":
            # The real code runs and dies on the no-DataJoint guard (RuntimeError at the
            # first datajoint.conn()).  On the wire that is the same unhandled-exception
            # 500 as a refused MySQL connection.
            return
        if mode != "stubbed":
            raise ScenarioError(f"dj.mode: {mode!r}")
        for name in _STUB_MODS:
            self._saved_modules[name] = sys.modules.pop(name, None)
        self._finder = _DelayedStubFinder(self)
        sys.meta_path.insert(0, self._finder)
        h = self

        def stub_fn(key: str, fn_name: str):
            def fn(*args, **kwargs):
                cfg = dj.get(key, {})
                h.dj_calls.append({"fn": fn_name, "args": _jsonable(list(args)), "kwargs": _jsonable(kwargs)})
                _real_time.sleep(float(cfg.get("delay", 0)))
                if cfg.get("raise"):
                    raise make_exception(cfg["raise"])
                return _substitute(copy.deepcopy(cfg.get("result")), {})
            return fn

        annotation = types.ModuleType("multi_camera.backend.annotation")
        annotation.get_mesh = stub_fn("mesh", "get_mesh")
        smpl = types.ModuleType("multi_camera.backend.smpl")
        smpl.get_smpl_trials = stub_fn("smpl_trials", "get_smpl_trials")
        smpl.get_smpl_trajectory = stub_fn("smpl", "get_smpl_trajectory")
        sys.modules[annotation.__name__] = annotation
        sys.modules[smpl.__name__] = smpl

        push = stub_fn("process_session", "push_to_datajoint")

        def push_to_datajoint(db, participant_id, session_date, video_project):
            return push(participant_id, session_date, video_project)

        self._patch(backend, "push_to_datajoint", push_to_datajoint)

    def _install_insight_tap(self) -> None:
        """Record what the real json_parser returned inside the post-trial insight pass
        and ``/health/session_summary``: these are the bodies the Rust side receives
        from the bridge (``/internal/session_insights``, ``/internal/session_summary``)."""
        h = self
        real_session, real_sync, real_load = (
            backend.diagnose_session_issues, backend.diagnose_sync_issues, backend.load_session)

        local = threading.local()
        real_build = backend._build_session_summary

        def build_session_summary(session_dir):
            local.via = "session_summary"
            try:
                return real_build(session_dir)
            finally:
                local.via = None

        delay = float((self.scenario.get("bridge") or {}).get("session_insights_delay", 0))

        def load_session(path):
            via = getattr(local, "via", None) or "session_insights"
            if via == "session_insights":
                _real_time.sleep(delay)  # "stub with slow insights": the done-callback holds the loop
            try:
                report = real_load(path)
            except FileNotFoundError:
                h.insight_calls.append({"via": via, "session_dir": str(path), "found": False})
                raise
            h.insight_calls.append(
                {"via": via, "session_dir": str(path), "found": True, "n_trials": len(report.trials)})
            return report

        def diagnose_session_issues(report):
            insights, recs = real_session(report)
            h.insight_calls[-1].update(session=list(insights), recommendations=list(recs))
            return insights, recs

        def diagnose_sync_issues(report):
            out = real_sync(report)
            h.insight_calls[-1]["per_trial"] = list(out)
            return out

        self._patch(backend, "_build_session_summary", build_session_summary)
        self._patch(backend, "load_session", load_session)
        self._patch(backend, "diagnose_session_issues", diagnose_session_issues)
        self._patch(backend, "diagnose_sync_issues", diagnose_sync_issues)

    # -- test_control equivalents (plan Appendix F.1) ---------------------------------------

    def write_file(self, spec: dict) -> None:
        path = self.workdir / spec["path"]
        if spec.get("mkdir"):
            path.mkdir(parents=True, exist_ok=True)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        if "sidecar" in spec:
            path.write_text(json.dumps(synth_sidecar(spec["sidecar"])))
        elif "bytes_b64" in spec:
            path.write_bytes(base64.b64decode(spec["bytes_b64"]))
        else:
            path.write_text(spec.get("text", ""))

    def control(self, spec: dict) -> None:
        """Apply one ``control`` step.  Each key maps to an Appendix F hook."""
        state = backend.get_global_state()
        for key, value in spec.items():
            if key == "state":  # POST /__test/state
                for k, v in value.items():
                    if k == "current_session":
                        state.current_session = None if v is None else backend.Session(**v)
                    elif k == "last_session_insights":
                        state.last_session_insights = set(v)
                    elif k in ("recording_status", "selected_camera"):
                        setattr(state, k, v)
                    elif k == "health_cache_clear":
                        state._health_cache = None
                        state._health_cache_ts = 0.0
                    elif k == "deployment_mode":
                        state.health_config = state.health_config.model_copy(update={"deployment_mode": v})
                    else:
                        raise ScenarioError(f"control.state: unknown field {k!r}")
            elif key == "clock":  # POST /__test/clock
                self.clock.set(value)
            elif key == "clock_advance_s":
                self.clock.advance(float(value))
            elif key == "health":  # POST /__test/health
                self.health.update(copy.deepcopy(value))
                if "lease_file" in value:
                    self._write_lease_file()
            elif key == "disk":
                self._shutil_proxy.disk = dict(value)
            elif key == "configs_dir":
                self._os_proxy.config_listing = list(value)
            elif key == "recorder":  # POST /__test/recorder (partial update)
                for k, v in value.items():
                    if k == "cams":
                        self.stub.cams = [FakeCam(c) for c in v]
                    elif k in ("camera_config", "config_file"):
                        setattr(self.stub, k, copy.deepcopy(v))
                    elif k == "excluded_serials":
                        self.stub.excluded_serials = {str(s) for s in v}
                    else:
                        raise ScenarioError(f"control.recorder: unknown field {k!r}")
            elif key == "db_exec":  # POST /__test/db
                import sqlite3

                con = sqlite3.connect(self.workdir / "data" / "recordings.db")
                try:
                    con.executescript(value)
                    con.commit()
                finally:
                    con.close()
            elif key == "files":
                for f in value:
                    self.write_file(f)
            else:
                raise ScenarioError(f"control: unknown key {key!r}")


# --------------------------------------------------------------------------------------
# Snapshots, provenance and fixture I/O shared by the generators
# --------------------------------------------------------------------------------------

DB_MASKED_COLUMNS = {("participant_fin", "created_at"), ("participant_fin", "updated_at")}


def dump_sqlite(path: Path) -> dict:
    """Canonical dump: schema SQL, then every row with ``typeof`` per value (the same
    information as WP07's ``sqldump.py``; kept here so transcripts are self-contained)."""
    import sqlite3

    if not path.exists():
        return {"exists": False}
    con = sqlite3.connect(path)
    try:
        schema = [r[0] for r in con.execute(
            "SELECT sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY type DESC, name")]
        tables = {}
        for (table,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
            cols = [r[1] for r in con.execute(f'PRAGMA table_info("{table}")')]
            select = ", ".join(f'"{c}", typeof("{c}")' for c in cols)
            rows = []
            for row in con.execute(f'SELECT {select} FROM "{table}" ORDER BY rowid'):
                out = {}
                for i, c in enumerate(cols):
                    v, t = row[2 * i], row[2 * i + 1]
                    if (table, c) in DB_MASKED_COLUMNS and v is not None:
                        v = "<masked>"
                    out[c] = [t, _jsonable(v)]
                rows.append(out)
            tables[table] = rows
        return {"exists": True, "schema": schema, "tables": tables}
    finally:
        con.close()


def dump_tree(root: Path) -> list[dict]:
    """Every file and directory under ``root`` (relative paths, sizes, sha256)."""
    out = []
    if not root.exists():
        return out
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root.parent).as_posix()
        if p.is_dir():
            out.append({"path": rel + "/", "type": "dir"})
        elif p.name == "recordings.db" or p.name.startswith("recordings.db-"):
            out.append({"path": rel, "type": "file", "content": "sqlite (see db)"})
        else:
            data = p.read_bytes()
            out.append({"path": rel, "type": "file", "size": len(data),
                        "sha256": hashlib.sha256(data).hexdigest()})
    return out


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


LIBRARIES = ("fastapi", "starlette", "pydantic", "pydantic-core", "uvicorn", "websockets", "httptools",
             "uvloop", "h11", "anyio", "python-multipart", "jinja2", "sqlalchemy", "pyyaml",
             "opencv-python", "numpy", "httpx")


def library_versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for name in LIBRARIES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    try:
        importlib.metadata.version("wsproto")
        out["wsproto"] = importlib.metadata.version("wsproto")
    except importlib.metadata.PackageNotFoundError:
        out["wsproto"] = None
    return out


ORACLE_SOURCES = (
    "multi_camera/backend/fastapi.py",
    "multi_camera/backend/recording_db.py",
    "multi_camera/backend/templates/index.html",
    "multi_camera/acquisition/health.py",
    "multi_camera/acquisition/flir_recording_api.py",
    "multi_camera/acquisition/diagnostics/json_parser.py",
)


def oracle_source_info() -> dict:
    """Provenance of the Python sources the goldens exercise (staleness key, plan §8)."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True).stdout.strip()

    info: dict[str, Any] = {
        "oracle_tree": "O" if ORACLE_TREE != REPO_ROOT else "working tree (multi_camera/ == base commit)",
        "base_commit": ORACLE_BASE_COMMIT,
        "sources_sha256": {s: sha256_file(ORACLE_TREE / s) for s in ORACLE_SOURCES},
        "imported_from": {
            "fastapi.py": _rel(backend.__file__),
            "health.py": _rel(health_module.__file__),
        },
    }
    if ORACLE_TREE == REPO_ROOT:
        diff = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "diff", "--quiet", ORACLE_BASE_COMMIT, "--", "multi_camera"],
            capture_output=True)
        info["multi_camera_equals_base_commit"] = diff.returncode == 0
        info["head"] = git("rev-parse", "HEAD")
    patches = RUST_ROOT / "oracle" / "patches"
    info["o_patches_sha256"] = (
        {p.name: sha256_file(p) for p in sorted(patches.glob("*.patch"))} if patches.is_dir() else None)
    info["o_patches_note"] = (
        "The two O patches (plan 2.1) change only write_image_queue and the first statements of "
        "start_acquisition in flir_recording_api.py. The API oracle never executes either: StubRecorder "
        "overrides start_acquisition (and reproduces the K31 latch clear). fastapi.py, health.py and "
        "recording_db.py are identical in O and the base commit.")
    return info


def _rel(path: str) -> str:
    p = Path(path).resolve()
    for root in (ORACLE_TREE, REPO_ROOT):
        try:
            return p.relative_to(root).as_posix()
        except ValueError:
            continue
    return str(p)


PROVISIONAL_NOTE = (
    "PROVISIONAL (owner decision D11 not provided): generated with the dev-container library versions "
    "recorded here, not the production acquisition image's. Regenerate with the production pip freeze "
    "before these goldens are final.")


def dump_json(obj: Any) -> str:
    """The on-disk form of every generated fixture: stable key order as built, 1-space
    indent (compact diffs), UTF-8, trailing newline."""
    return json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def write_outputs(out_dir: Path, files: dict[str, bytes | str], check: bool) -> list[str]:
    """Write ``files`` (relative name → content) under ``out_dir``; with ``check`` only
    compare.  Returns the list of names that differ (or would be removed)."""
    out_dir = Path(out_dir)
    diffs: list[str] = []
    for name, content in sorted(files.items()):
        data = content.encode("utf-8") if isinstance(content, str) else content
        target = out_dir / name
        if not target.exists() or target.read_bytes() != data:
            diffs.append(name)
            if not check:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
    return diffs


def guard_evidence(log_path: Path) -> dict:
    """Summarise the WP09 guard log of a generator run (plan §9.0: zero :3306)."""
    events = guards.read_log(str(log_path)) if Path(log_path).exists() else []
    kinds: dict[str, int] = {}
    for e in events:
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    port_3306 = [e for e in events if e.get("port") == 3306]
    return {
        "guard_installed_processes": kinds.get("guard_installed", 0),
        "port_3306_attempts": len(port_3306),
        "socket_blocked": kinds.get("socket_blocked", 0),
        "dns_blocked": kinds.get("dns_blocked", 0),
        "pyspin_blocked": kinds.get("pyspin_blocked", 0),
        "dj_blocked": kinds.get("dj_blocked", 0),
    }
