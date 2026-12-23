"""Production-config scans and test-config generation (plan §9.2, §9.3 GPIO, §9.4; WP53).

Allocation exclusivity
----------------------
A production host that is idle could load a config containing an allocated
camera in the middle of a test; its ``Init`` would then fail against the
control channel the test holds.  So before a run, and again before every
``Init``, :func:`check_exclusivity` requires one of:

1. no allocated serial appears in the ``camera-info`` of any production config:
   every ``*.yaml`` / ``*.yml`` under ``/configs`` (recursively) and every file
   named by ``ALLOCATION.yaml: production_config_manifest``; or
2. ``ALLOCATION.yaml: rigs_offline_ack`` covers, for a window that contains
   now, every production endpoint whose configs contain an allocated serial.

Which endpoint a config belongs to: ``/configs`` belongs to this host's own
backend (endpoint name ``local``); a manifest entry belongs to the endpoint it
names; a manifest entry that names none could be loaded by any rig, so a hit in
it needs an acknowledgment for **every** declared endpoint and for ``local``.

A config that cannot be read or parsed counts against the run (it may contain
the serial), unless an acknowledgment covers its endpoint(s) as above.

Everything here only reads ``/configs``.  :func:`write_test_config` writes the
generated test YAML and refuses any destination under ``/configs``.

Tests: ``pytest rust_acquisition/harness/config_scan.py``.
"""

from __future__ import annotations

import copy
import datetime as _dt
import os
import sys
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from rust_acquisition.harness import alloc  # noqa: E402

PRODUCTION_CONFIGS = "/configs"
_SUFFIXES = (".yaml", ".yml")
GPIO_LINES = ("line0", "line2", "line3")


class ConfigScanError(Exception):
    """A config could not be read, or a test config would be unsafe to write."""


class ExclusivityError(Exception):
    """An allocated camera appears in a production config that is not acknowledged offline."""


def under(path: str, parent: str) -> bool:
    """True if the real path of ``path`` is ``parent`` or inside it."""
    real, base = os.path.realpath(path), os.path.realpath(parent)
    return real == base or real.startswith(base.rstrip(os.sep) + os.sep)


def load_config(path: str) -> dict:
    """Load a camera config YAML (read-only)."""
    import yaml

    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ConfigScanError(f"{path}: cannot read config: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigScanError(f"{path}: not a camera config (top level is {type(data).__name__})")
    return data


def serials_in_config(path_or_data) -> frozenset:
    """The camera serials in a config's ``camera-info`` (as strings)."""
    data = load_config(path_or_data) if isinstance(path_or_data, str) else path_or_data
    info = data.get("camera-info")
    if info is None:
        return frozenset()
    if not isinstance(info, Mapping):
        raise ConfigScanError("camera-info is not a mapping")
    return frozenset(str(key) for key in info)


def _yaml_files(path: str) -> list:
    if os.path.isfile(path):
        return [path]
    if not os.path.isdir(path):
        raise ConfigScanError(f"{path}: no such file or directory")
    found = []
    for base, _dirs, names in os.walk(path):
        found.extend(os.path.join(base, n) for n in names if n.lower().endswith(_SUFFIXES))
    return sorted(found)


@dataclass
class ScanResult:
    """What the scan read and where allocated serials were found."""

    scanned: list = field(default_factory=list)
    #: path -> (endpoint or None, sorted allocated serials found)
    hits: dict = field(default_factory=dict)
    #: path -> (endpoint or None, error text)
    unreadable: dict = field(default_factory=dict)

    @property
    def clean(self) -> bool:
        return not self.hits and not self.unreadable

    def as_json(self) -> dict:
        return {
            "scanned": len(self.scanned),
            "hits": {p: {"endpoint": e, "serials": s} for p, (e, s) in sorted(self.hits.items())},
            "unreadable": {p: {"endpoint": e, "error": t} for p, (e, t) in sorted(self.unreadable.items())},
        }


def scan_configs(allocated: Iterable[str], configs_dir: str = PRODUCTION_CONFIGS,
                 manifest: Iterable[alloc.ManifestEntry] = ()) -> ScanResult:
    """Scan every production config for allocated serials (read-only)."""
    allocated = frozenset(map(str, allocated))
    result = ScanResult()
    sources = [(configs_dir, alloc.LOCAL_ENDPOINT, True)] + [(m.path, m.endpoint, False) for m in manifest]
    for root, endpoint, optional in sources:
        if optional and not os.path.exists(root):
            continue  # a host without /configs has no local production configs
        try:
            files = _yaml_files(root)
        except ConfigScanError as exc:
            result.unreadable[root] = (endpoint, str(exc))
            continue
        for path in files:
            result.scanned.append(path)
            try:
                found = serials_in_config(path) & allocated
            except ConfigScanError as exc:
                result.unreadable[path] = (endpoint, str(exc))
                continue
            if found:
                result.hits[path] = (endpoint, sorted(found))
    return result


@dataclass
class Exclusivity:
    """The outcome of the allocation-exclusivity check."""

    ok: bool
    basis: str  # "no-production-config" | "rigs-offline-ack" | "refused"
    scan: ScanResult
    needed_acks: list = field(default_factory=list)
    missing_acks: list = field(default_factory=list)

    def as_json(self) -> dict:
        return {"ok": self.ok, "basis": self.basis, "needed_acks": self.needed_acks,
                "missing_acks": self.missing_acks, "scan": self.scan.as_json()}


def evaluate_exclusivity(allocation: alloc.Allocation, now: Optional[_dt.datetime] = None,
                         configs_dir: str = PRODUCTION_CONFIGS) -> Exclusivity:
    """Scan and decide; never raises for a failed check (see :func:`check_exclusivity`)."""
    now = now or alloc.utcnow()
    scan = scan_configs(allocation.serials, configs_dir, allocation.production_config_manifest)
    if scan.clean:
        return Exclusivity(True, "no-production-config", scan)
    everyone = [alloc.LOCAL_ENDPOINT] + [e.name for e in allocation.production_endpoints]
    needed: list = []
    for endpoint, _detail in list(scan.hits.values()) + list(scan.unreadable.values()):
        for name in ([endpoint] if endpoint is not None else everyone):
            resolved = allocation.endpoint(name)
            name = resolved.name if resolved else name
            if name not in needed:
                needed.append(name)
    missing = [name for name in needed if not allocation.acked_offline(name, now)]
    return Exclusivity(not missing, "refused" if missing else "rigs-offline-ack", scan, needed, missing)


def check_exclusivity(allocation: alloc.Allocation, now: Optional[_dt.datetime] = None,
                      configs_dir: str = PRODUCTION_CONFIGS) -> Exclusivity:
    """Raise :class:`ExclusivityError` unless the allocation is exclusive (see the module text)."""
    outcome = evaluate_exclusivity(allocation, now, configs_dir)
    if not outcome.ok:
        where = [f"{p} ({', '.join(s)})" for p, (_e, s) in sorted(outcome.scan.hits.items())]
        where += [f"{p} (unreadable)" for p in sorted(outcome.scan.unreadable)]
        raise ExclusivityError(
            "allocated cameras appear in production configs: " + "; ".join(where)
            + f". No current rigs_offline_ack for: {outcome.missing_acks}")
    return outcome


def find_named_config(name: str, configs_dir: str = PRODUCTION_CONFIGS,
                      manifest: Iterable[alloc.ManifestEntry] = (), endpoint: Optional[alloc.Endpoint] = None) -> list:
    """Every known file whose base name is ``name`` (what ``GET /current_config`` reports).

    Looks directly in ``/configs`` (where the backend loads from) and in the
    manifest entries that belong to ``endpoint`` or to no endpoint.
    """
    candidates = []
    direct = os.path.join(configs_dir, name)
    if os.path.isfile(direct):
        candidates.append(direct)
    for entry in manifest:
        if entry.endpoint is not None and (endpoint is None or not endpoint.matches(entry.endpoint)):
            continue
        try:
            candidates.extend(p for p in _yaml_files(entry.path) if os.path.basename(p) == name)
        except ConfigScanError:
            continue
    return candidates


def loaded_config_conflict(name: str, allocated: Iterable[str], configs_dir: str = PRODUCTION_CONFIGS,
                           manifest: Iterable[alloc.ManifestEntry] = (),
                           endpoint: Optional[alloc.Endpoint] = None) -> Optional[str]:
    """Why the config an endpoint reports as loaded conflicts with the allocation, or ``None``.

    ``name`` is the reply of ``GET /api/v1/current_config`` (a file name, or
    ``""`` when nothing is loaded).  A loaded config that cannot be found or
    read is a conflict: the cameras it holds are unknown.
    """
    if not name:
        return None
    if os.path.basename(name) != name:
        return f"reports the loaded config {name!r}, which is not a plain file name"
    allocated = frozenset(map(str, allocated))
    paths = find_named_config(name, configs_dir, manifest, endpoint)
    if not paths:
        return f"has {name!r} loaded, which is not under {configs_dir} or the config manifest (cameras unknown)"
    for path in paths:
        try:
            shared = serials_in_config(path) & allocated
        except ConfigScanError as exc:
            return f"has {name!r} loaded, which cannot be read ({exc})"
        if shared:
            return f"has {name!r} loaded ({path}), which contains allocated camera(s) {sorted(shared)}"
    return None


# --------------------------------------------------------------------------------------
# Generated test configs
# --------------------------------------------------------------------------------------


def make_test_config(base: Mapping, allocation: alloc.Allocation, serials: Optional[Iterable[str]] = None) -> dict:
    """A test config derived from ``base`` that is safe under the allocation.

    * ``camera-info`` keeps only the requested serials (default: every
      allocated serial present in ``base``); all of them must be allocated.
      Keys stay integers where the base had integers (the recorder indexes
      ``camera_info[int(serial)]``).
    * ``gpio-settings``: ``line0``, ``line2`` and ``line3`` are forced to
      ``"Off"`` unless every selected camera has ``allow_gpio``.  ``line2:
      3V3_Enable`` (it drives external hardware) additionally needs every
      selected camera in ``line2_free``; otherwise it is forced to ``"Off"``.
    """
    config = copy.deepcopy(dict(base))
    info = config.get("camera-info")
    if not isinstance(info, Mapping) or not info:
        raise ConfigScanError("the base config has no camera-info")
    by_serial = {str(key): key for key in info}
    wanted = sorted(map(str, serials)) if serials is not None else sorted(set(by_serial) & allocation.serials)
    if not wanted:
        raise ConfigScanError("no allocated camera is in the base config")
    allocation.require(wanted)
    missing = [s for s in wanted if s not in by_serial]
    if missing:
        raise ConfigScanError(f"cameras {missing} are not in the base config's camera-info")
    config["camera-info"] = {by_serial[s]: info[by_serial[s]] for s in wanted}

    gpio = dict(config.get("gpio-settings") or {})
    selected = frozenset(wanted)
    if not selected <= allocation.allow_gpio:
        gpio = {line: "Off" for line in GPIO_LINES}
    else:
        for line in GPIO_LINES:
            gpio.setdefault(line, "Off")
        if gpio["line2"] != "Off" and not selected <= allocation.line2_free:
            gpio["line2"] = "Off"
    config["gpio-settings"] = gpio
    meta = dict(config.get("meta-info") or {})
    meta["rust_acq_test"] = f"generated from a base config for allocation {allocation.source}"
    config["meta-info"] = meta
    return config


def check_test_config(config: Mapping, allocation: alloc.Allocation) -> None:
    """Raise unless ``config`` only names allocated cameras and granted GPIO lines."""
    serials = serials_in_config(dict(config))
    if not serials:
        raise ConfigScanError("the config has no camera-info")
    allocation.require(serials)
    gpio = config.get("gpio-settings") or {}
    active = {line: gpio.get(line, "Off") for line in GPIO_LINES if gpio.get(line, "Off") != "Off"}
    if active and not serials <= allocation.allow_gpio:
        raise ConfigScanError(f"gpio-settings {active} need allow_gpio for every camera in the config")
    if "line2" in active and not serials <= allocation.line2_free:
        raise ConfigScanError("gpio-settings line2 is active but not every camera is in line2_free")


def write_test_config(base_path: str, allocation: alloc.Allocation, out_dir: str,
                      serials: Optional[Iterable[str]] = None, name: Optional[str] = None,
                      configs_dir: str = PRODUCTION_CONFIGS) -> str:
    """Generate a test YAML from ``base_path`` into ``out_dir`` and return its path.

    ``out_dir`` must not be (inside) the production config directory.
    """
    import yaml

    if under(out_dir, configs_dir):
        raise ConfigScanError(f"refusing to write a test config under {configs_dir}")
    config = make_test_config(load_config(base_path), allocation, serials)
    check_test_config(config, allocation)
    os.makedirs(out_dir, exist_ok=True)
    name = name or "test_" + os.path.basename(base_path)
    if os.path.basename(name) != name or not name.lower().endswith(_SUFFIXES):
        raise ConfigScanError(f"{name!r} is not a plain .yaml file name")
    path = os.path.join(out_dir, name)
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    return path


# --------------------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------------------


def _write_config(path, serials, gpio=None, extra=None):
    import yaml

    data = {
        "meta-info": {"setup": "test"},
        "acquisition-type": "max_frames",
        "acquisition-settings": {"exposure_time": 15000, "frame_rate": 30, "chunk_data": [], "video_segment_len": 0},
        "gpio-settings": gpio or {"line0": "Off", "line2": "Off", "line3": "Off"},
        "camera-info": {int(s): {"lens_info": "x"} for s in serials},
    }
    data.update(extra or {})
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    with open(str(path), "w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)
    return str(path)


def _alloc(**overrides):
    return alloc.parse_allocation(alloc.example_allocation(**overrides))


def test_scan_finds_serials_recursively_and_in_manifest(tmp_path):
    configs = tmp_path / "configs"
    _write_config(configs / "lab.yaml", ["111", "24000001"])
    _write_config(configs / "archive" / "old.yml", ["24000002"])
    _write_config(configs / "other.yaml", ["333"])
    (configs / "notes.txt").write_text("24000001")
    manifest_dir = tmp_path / "remote"
    _write_config(manifest_dir / "b.yaml", ["24000002", "24000001"])
    single = _write_config(tmp_path / "single.yaml", ["555"])
    manifest = (alloc.ManifestEntry(str(manifest_dir), "lab-b"), alloc.ManifestEntry(single))
    result = scan_configs(["24000001", "24000002"], str(configs), manifest)
    assert len(result.scanned) == 5 and not result.unreadable
    assert result.hits == {
        str(configs / "lab.yaml"): ("local", ["24000001"]),
        str(configs / "archive" / "old.yml"): ("local", ["24000002"]),
        str(manifest_dir / "b.yaml"): ("lab-b", ["24000001", "24000002"]),
    }
    assert scan_configs(["999"], str(configs), manifest).clean


def test_scan_counts_unreadable_configs_and_missing_manifest_paths(tmp_path):
    configs = tmp_path / "configs"
    _write_config(configs / "ok.yaml", ["333"])
    (configs / "broken.yaml").write_text("camera-info: [unclosed\n")
    (configs / "list.yaml").write_text("- 1\n- 2\n")
    result = scan_configs(["24000001"], str(configs), (alloc.ManifestEntry(str(tmp_path / "gone"), None),))
    assert not result.hits and not result.clean
    assert set(result.unreadable) == {str(configs / "broken.yaml"), str(configs / "list.yaml"), str(tmp_path / "gone")}
    # A host without a /configs directory simply has no local configs.
    assert scan_configs(["24000001"], str(tmp_path / "no-configs")).clean


def test_exclusivity_clean_passes_without_acks(tmp_path):
    configs = tmp_path / "configs"
    _write_config(configs / "lab.yaml", ["111", "222"])
    outcome = check_exclusivity(_alloc(), alloc._T0, str(configs))
    assert outcome.ok and outcome.basis == "no-production-config" and outcome.needed_acks == []


def test_exclusivity_hit_needs_ack_for_the_owning_endpoint(tmp_path):
    import pytest

    configs = tmp_path / "configs"
    _write_config(configs / "lab.yaml", ["24000001"])
    window = {"start": "2026-12-10T11:00:00+00:00", "end": "2026-12-10T13:00:00+00:00"}
    with pytest.raises(ExclusivityError, match=r"lab.yaml \(24000001\).*\['local'\]"):
        check_exclusivity(_alloc(), alloc._T0, str(configs))
    acked = _alloc(rigs_offline_ack=[{"endpoint": "local", "acknowledged_by": "owner", "window": window}])
    outcome = check_exclusivity(acked, alloc._T0, str(configs))
    assert outcome.ok and outcome.basis == "rigs-offline-ack" and outcome.needed_acks == ["local"]
    # The acknowledgment's window must contain now.
    with pytest.raises(ExclusivityError):
        check_exclusivity(acked, alloc._T0 + _dt.timedelta(hours=3), str(configs))


def test_exclusivity_manifest_attribution(tmp_path):
    import pytest

    configs = tmp_path / "configs"
    _write_config(configs / "lab.yaml", ["111"])
    owned = _write_config(tmp_path / "b" / "b.yaml", ["24000002"])
    loose = _write_config(tmp_path / "loose.yaml", ["24000001"])
    window = {"start": "2026-12-10T11:00:00+00:00", "end": "2026-12-10T13:00:00+00:00"}
    endpoints = [{"url": "http://a:8000", "name": "lab-a"}, {"url": "http://b:8000", "name": "lab-b"}]

    def ack(*names):
        return [{"endpoint": n, "acknowledged_by": "owner", "window": window} for n in names]

    # A config owned by lab-b needs lab-b's acknowledgment only (given by URL here).
    base = dict(production_endpoints=endpoints, production_config_manifest=[{"path": owned, "endpoint": "lab-b"}])
    with pytest.raises(ExclusivityError, match=r"\['lab-b'\]"):
        check_exclusivity(_alloc(**base, rigs_offline_ack=ack("lab-a", "local")), alloc._T0, str(configs))
    assert check_exclusivity(_alloc(**base, rigs_offline_ack=ack("http://b:8000")), alloc._T0, str(configs)).ok
    # A config with no owner could be loaded anywhere: every endpoint and local must be acknowledged.
    base = dict(production_endpoints=endpoints, production_config_manifest=[loose])
    outcome = evaluate_exclusivity(_alloc(**base, rigs_offline_ack=ack("lab-a", "lab-b")), alloc._T0, str(configs))
    assert not outcome.ok and outcome.needed_acks == ["local", "lab-a", "lab-b"] and outcome.missing_acks == ["local"]
    assert check_exclusivity(_alloc(**base, rigs_offline_ack=ack("lab-a", "lab-b", "local")), alloc._T0,
                             str(configs)).ok


def test_exclusivity_unreadable_config_refuses(tmp_path):
    import pytest

    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "broken.yaml").write_text(": : :\n- x\n")
    with pytest.raises(ExclusivityError, match="unreadable"):
        check_exclusivity(_alloc(), alloc._T0, str(configs))


def test_loaded_config_conflict(tmp_path):
    configs = tmp_path / "configs"
    _write_config(configs / "mine.yaml", ["24000001", "5"])
    _write_config(configs / "theirs.yaml", ["5", "6"])
    remote = _write_config(tmp_path / "remote" / "far.yaml", ["24000002"])
    (configs / "broken.yaml").write_text("camera-info: [\n")
    allocated = ["24000001", "24000002"]
    endpoint = alloc.Endpoint("http://b:8000", "lab-b")
    manifest = (alloc.ManifestEntry(os.path.dirname(remote), "lab-b"),)
    assert loaded_config_conflict("", allocated, str(configs)) is None
    assert loaded_config_conflict("theirs.yaml", allocated, str(configs)) is None
    assert "contains allocated camera(s) ['24000001']" in loaded_config_conflict("mine.yaml", allocated, str(configs))
    assert "cameras unknown" in loaded_config_conflict("elsewhere.yaml", allocated, str(configs))
    assert "cannot be read" in loaded_config_conflict("broken.yaml", allocated, str(configs))
    assert "not a plain file name" in loaded_config_conflict("../x.yaml", allocated, str(configs))
    assert "24000002" in loaded_config_conflict("far.yaml", allocated, str(configs), manifest, endpoint)
    # Another endpoint's manifest entry is not where this endpoint loads from.
    other = alloc.Endpoint("http://a:8000", "lab-a")
    assert "cameras unknown" in loaded_config_conflict("far.yaml", allocated, str(configs), manifest, other)


def test_make_test_config_restricts_cameras_and_forces_gpio_off(tmp_path):
    import pytest

    base = load_config(_write_config(tmp_path / "base.yaml", ["24000001", "24000002", "777"],
                                     gpio={"line0": "ArduinoTrigger", "line2": "3V3_Enable", "line3": "SerialOn"}))
    plain = make_test_config(base, _alloc())
    assert list(plain["camera-info"]) == [24000001, 24000002]
    assert plain["gpio-settings"] == {"line0": "Off", "line2": "Off", "line3": "Off"}
    assert base["gpio-settings"]["line2"] == "3V3_Enable", "the base mapping must not be modified"
    # allow_gpio without line2_free: lines 0 and 3 stay, the 3V3 output is forced off.
    gpio_only = make_test_config(base, _alloc(allow_gpio=True, line2_free=["24000001"]))
    assert gpio_only["gpio-settings"] == {"line0": "ArduinoTrigger", "line2": "Off", "line3": "SerialOn"}
    # allow_gpio and line2_free for every selected camera: the production GPIO script runs.
    one = make_test_config(base, _alloc(allow_gpio=["24000001"], line2_free=["24000001"]), serials=["24000001"])
    assert one["gpio-settings"]["line2"] == "3V3_Enable" and list(one["camera-info"]) == [24000001]
    # allow_gpio for only one of two selected cameras: everything off.
    mixed = make_test_config(base, _alloc(allow_gpio=["24000001"], line2_free=["24000001"]))
    assert mixed["gpio-settings"] == {"line0": "Off", "line2": "Off", "line3": "Off"}
    with pytest.raises(alloc.AllocationError, match="777"):
        make_test_config(base, _alloc(), serials=["777"])
    with pytest.raises(ConfigScanError, match="not in the base config"):
        make_test_config({"camera-info": {24000001: {}}}, _alloc(), serials=["24000002"])
    with pytest.raises(ConfigScanError, match="no allocated camera"):
        make_test_config({"camera-info": {5: {}}}, _alloc())


def test_check_test_config_refuses_unsafe_configs(tmp_path):
    import pytest

    gpio_on = {"line0": "Off", "line2": "3V3_Enable", "line3": "Off"}
    with pytest.raises(alloc.AllocationError, match="777"):
        check_test_config(load_config(_write_config(tmp_path / "a.yaml", ["24000001", "777"])), _alloc())
    cfg = load_config(_write_config(tmp_path / "b.yaml", ["24000001"], gpio=gpio_on))
    with pytest.raises(ConfigScanError, match="allow_gpio"):
        check_test_config(cfg, _alloc())
    with pytest.raises(ConfigScanError, match="line2_free"):
        check_test_config(cfg, _alloc(allow_gpio=True))
    check_test_config(cfg, _alloc(allow_gpio=True, line2_free=["24000001"]))
    with pytest.raises(ConfigScanError, match="no camera-info"):
        check_test_config({"gpio-settings": {}}, _alloc())


def test_write_test_config_refuses_production_dir(tmp_path):
    import pytest

    configs = tmp_path / "configs"
    base = _write_config(configs / "lab.yaml", ["24000001", "9"])
    with pytest.raises(ConfigScanError, match="refusing to write a test config under"):
        write_test_config(base, _alloc(), str(configs / "generated"), configs_dir=str(configs))
    link = tmp_path / "link"
    os.symlink(str(configs), str(link))
    with pytest.raises(ConfigScanError, match="refusing"):
        write_test_config(base, _alloc(), str(link), configs_dir=str(configs))
    with pytest.raises(ConfigScanError, match="plain .yaml"):
        write_test_config(base, _alloc(), str(tmp_path / "out"), name="../x.yaml", configs_dir=str(configs))
    path = write_test_config(base, _alloc(), str(tmp_path / "out"), configs_dir=str(configs))
    assert os.path.basename(path) == "test_lab.yaml"
    assert serials_in_config(path) == {"24000001"}
    assert sorted(os.listdir(str(configs))) == ["lab.yaml"], "/configs stand-in must be untouched"


def test_real_configs_directory_is_scanned_read_only():
    """The scan of the real /configs (read-only) parses every file or reports it; nothing is written."""
    import pytest

    if not os.path.isdir(PRODUCTION_CONFIGS):
        pytest.skip("no /configs on this host")
    before = sorted(os.listdir(PRODUCTION_CONFIGS))
    result = scan_configs(["0"])
    assert result.scanned and not result.hits
    assert sorted(os.listdir(PRODUCTION_CONFIGS)) == before


if __name__ != "rust_acquisition.harness.config_scan":  # collected by path (pytest) or run as a script
    import importlib as _importlib

    globals().update(vars(_importlib.import_module("rust_acquisition.harness.config_scan")))
