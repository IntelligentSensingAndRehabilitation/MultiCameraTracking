#!/usr/bin/env python3
"""B2 sidecar goldens: drive the oracle's ``write_metadata_queue`` and record its output.

Plan: ``scratch/2026-12-09_rust_acquisition_plan.md`` §8 L-B (row B2), §6.2, Appendix A,
work package WP04. The format of what this writes is described in
``rust_acquisition/fixtures/sidecar/README.md``.

What runs
---------
The **unmodified** ``write_metadata_queue`` of the oracle tree O (``4e91529`` + the D2 and
D13 fixes, plan §2.1) is called on one thread with

* a real ``queue.Queue`` subclass that is filled before the call and whose ``get()``
  applies the scripted mutations of the live ``config_metadata`` that the case places
  before that item (the grab threads, the aligner and teardown mutate that dict while
  the writer runs, quirk K8);
* a real, unbounded ``queue.Queue`` for the records;
* a wrapper around the module-level ``calculate_timespread_drift`` that applies the
  mutations a case places between a file's ``json.dump`` and the record put (the second,
  later read of the live lists; TRACE.md ``record_counts``).

``config_metadata`` comes from O's own ``FlirRecorder._prepare_config_metadata`` (and so
``get_config_hash`` with the salt), file names from O's ``update_filename`` and row
skeletons from O's ``initialize_frame_metadata``. The rows themselves are built here by a
small model of the grab loop and the aligner (``Trial``): B2 tests the writer, the real
grab loop and aligner are the subject of B3 (WP05).

Nothing here touches hardware or DataJoint: the §9.0 guards are loaded first and PySpin
is a two-attribute stub (the writer never uses it).

Usage
-----
::

    python3 rust_acquisition/oracle/gen_sidecar.py            # (re)write the fixtures
    python3 rust_acquisition/oracle/gen_sidecar.py --check    # regenerate twice, compare
    python3 rust_acquisition/oracle/gen_sidecar.py --list     # case names

``--oracle-tree DIR`` (or ``MCT_ORACLE_TREE``) names a checkout of O. Without it the one
file that is needed is materialised in a temporary directory from git objects (base
commit plus the two fixes). Either way the file is accepted only if its SHA-256 equals
the pin in ``fixtures/trace_schema.json`` (``x-oracle.o_sha256``).
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import importlib.util
import io
import json
import os
import queue
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
RUST_ROOT = HERE.parent
REPO_ROOT = RUST_ROOT.parent
FIXTURES_DIR = RUST_ROOT / "fixtures" / "sidecar"
TRACE_SCHEMA = RUST_ROOT / "fixtures" / "trace_schema.json"
CORPUS_SCOPE_NAME = "corpus_scope.json"

ORACLE_BASE_COMMIT = "4e91529"
ORACLE_FIX_BRANCHES = ("fix/first-segment-dropped-frame", "fix/stale-stop-latch")
ORACLE_PATCH_DIR = HERE / "patches"  # WP02; used when present
FRA_RELPATH = "multi_camera/acquisition/flir_recording_api.py"

CASE_SCHEMA = "mct-sidecar-case"
EXPECTED_SCHEMA = "mct-sidecar-expected"
FORMAT_VERSION = 1

# Appendix A.1, in emission order.
APPENDIX_A_KEYS = [
    "real_times",
    "timestamps",
    "frame_id",
    "sync_wait_cycles",
    "queue_depths",
    "frame_id_cross_delta",
    "sync_bottleneck_cameras",
    "frame_id_abs",
    "chunk_serial_data",
    "serial_msg",
    "serials",
    "camera_config_hash",
    "camera_info",
    "meta_info",
    "system_info",
    "exposure_times",
    "frame_rates_requested",
    "frame_rates_binning",
    "diagnostics_version",
    "camera_error_summary",
    "camera_stream_stats",
    "system_snapshots",
    "ptp_offset_start",
    "ptp_offset_end",
    "camera_temperature_start",
    "camera_temperature_end",
    "timespread_alerts",
    "sync_timeout_events",
    "frame_skip_events",
    "ptp_jump_events",
]
# The keys teardown attaches (TRACE.md ``live_config.present``).
TEARDOWN_KEYS = [
    "camera_stream_stats",
    "system_snapshots",
    "ptp_offset_end",
    "camera_temperature_end",
    "timespread_alerts",
    "sync_timeout_events",
]


class GenError(RuntimeError):
    """A fixture could not be generated, or a generated fixture is not what its case claims."""


# --------------------------------------------------------------------------------------
# Value codec (shared with corpus_to_trace.py)
# --------------------------------------------------------------------------------------

_DT_FORMAT = "%Y-%m-%dT%H:%M:%S.%f"


def f64_hex(x: float) -> str:
    return struct.pack(">d", float(x)).hex()


def enc(value: Any) -> Any:
    """Encode a Python value tree as JSON that keeps every distinction the writer can see.

    * ``int``, ``str``, ``bool``, ``None`` and lists are written as they are;
    * a float is ``{"$f64": <16 hex digits of the IEEE-754 bits>, "repr": ...}`` (the
      convention of ``trace_schema.json``), so a plain JSON number is always an integer;
    * a naive ``datetime`` is ``{"$datetime": "YYYY-MM-DDTHH:MM:SS.ffffff"}``;
    * a dict with string keys is an object in insertion order; a dict whose keys are all
      ``int`` (YAML ``camera-info``) is ``{"$intkeys": {"<int>": ...}}``.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return {"$f64": f64_hex(value), "repr": repr(float(value))}
    if isinstance(value, datetime.datetime):
        if value.tzinfo is not None:
            raise TypeError("only naive datetimes are supported")
        return {"$datetime": value.strftime(_DT_FORMAT)}
    if isinstance(value, (list, tuple)):
        return [enc(v) for v in value]
    if isinstance(value, dict):
        keys = list(value.keys())
        if all(isinstance(k, str) for k in keys):
            for k in keys:
                if k.startswith("$"):
                    raise TypeError(f"dict key {k!r} collides with the codec's tag prefix")
            return {k: enc(v) for k, v in value.items()}
        if keys and all(isinstance(k, int) and not isinstance(k, bool) for k in keys):
            return {"$intkeys": {str(k): enc(v) for k, v in value.items()}}
        raise TypeError(f"unsupported dict key types: {sorted({type(k).__name__ for k in keys})}")
    # numpy scalars and anything else with an exact Python equivalent
    item = getattr(value, "item", None)
    if callable(item):
        return enc(item())
    raise TypeError(f"cannot encode {type(value).__name__}")


def dec(value: Any) -> Any:
    """Inverse of :func:`enc`. Builds fresh objects, so the result can be mutated."""
    if isinstance(value, list):
        return [dec(v) for v in value]
    if isinstance(value, dict):
        if "$f64" in value:
            return struct.unpack(">d", bytes.fromhex(value["$f64"]))[0]
        if "$datetime" in value:
            return datetime.datetime.strptime(value["$datetime"], _DT_FORMAT)
        if "$intkeys" in value:
            return {int(k): dec(v) for k, v in value["$intkeys"].items()}
        return {k: dec(v) for k, v in value.items()}
    if isinstance(value, float):
        raise TypeError("plain JSON floats are not allowed in a case; use the $f64 form")
    return value


def dump_compact(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=True, separators=(", ", ": "), allow_nan=False)


def dump_document(doc: dict, one_per_line: tuple[str, ...] = ()) -> str:
    """Serialise a fixture document: one top-level key per line, and one element per line
    for the list-valued keys named in ``one_per_line``. Pure ASCII, ``\\n`` line ends."""
    lines = ["{"]
    keys = list(doc.keys())
    for n, key in enumerate(keys):
        comma = "," if n < len(keys) - 1 else ""
        value = doc[key]
        if key in one_per_line and isinstance(value, list) and value:
            lines.append(f" {json.dumps(key)}: [")
            for m, element in enumerate(value):
                inner = "," if m < len(value) - 1 else ""
                lines.append(f"  {dump_compact(element)}{inner}")
            lines.append(f" ]{comma}")
        else:
            lines.append(f" {json.dumps(key)}: {dump_compact(value)}{comma}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------------------
# Guards and the oracle module
# --------------------------------------------------------------------------------------


def load_guards():
    """Install the §9.0 guards (no DataJoint, no hardware) and return the guards package."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import rust_acquisition.oracle.guards as guards  # noqa: PLC0415

    guards.install()
    guards.verify()
    return guards


def pinned_oracle_sha256() -> str:
    schema = json.loads(TRACE_SCHEMA.read_text())
    pin = schema.get("x-oracle", {})
    if pin.get("base_commit") != ORACLE_BASE_COMMIT or "o_sha256" not in pin:
        raise GenError(f"{TRACE_SCHEMA} does not pin the oracle at {ORACLE_BASE_COMMIT}")
    return pin["o_sha256"]


def _git(*args: str, cwd: Path = REPO_ROOT) -> bytes:
    proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=False)
    if proc.returncode != 0:
        raise GenError(f"git {' '.join(args)} failed: {proc.stderr.decode(errors='replace').strip()}")
    return proc.stdout


def materialise_oracle(dest: Path) -> dict:
    """Write O's ``flir_recording_api.py`` under ``dest`` from git objects (read-only git use).

    The base file is ``git show 4e91529:<path>``. The two fixes come from
    ``oracle/patches/0001*.patch`` and ``0002*.patch`` when WP02 has exported them, else from
    ``git diff 4e91529 <fix branch>``. Returns provenance for the MANIFEST. The caller
    still checks the result against the pinned SHA-256.
    """
    target = dest / FRA_RELPATH
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(_git("show", f"{ORACLE_BASE_COMMIT}:{FRA_RELPATH}"))
    exported = sorted(ORACLE_PATCH_DIR.glob("000[12]-*.patch")) if ORACLE_PATCH_DIR.is_dir() else []
    patches: list[tuple[str, bytes]] = []
    if len(exported) == 2:
        patches = [(p.name, p.read_bytes()) for p in exported]
        source = "oracle/patches"
    else:
        for branch in ORACLE_FIX_BRANCHES:
            patches.append((branch, _git("diff", ORACLE_BASE_COMMIT, branch, "--", FRA_RELPATH)))
        source = "fix branches"
    for label, patch in patches:
        if not patch.strip():
            raise GenError(f"oracle patch {label} is empty")
        proc = subprocess.run(
            ["git", "apply", "--include", FRA_RELPATH, "-"],
            cwd=dest,
            input=patch,
            capture_output=True,
            check=False,
            env={**os.environ, "GIT_DIR": os.devnull, "GIT_CEILING_DIRECTORIES": str(dest.parent)},
        )
        if proc.returncode != 0:
            raise GenError(f"oracle patch {label} does not apply: {proc.stderr.decode().strip()}")
    return {"materialised_from": source}


def _install_pyspin_stubs(guards) -> None:
    """``flir_recording_api`` imports PySpin and simple_pyspin at module level and subclasses
    ``PySpin.InterfaceEventHandler``. The writer uses neither, so two inert stubs suffice.
    The stub goes through the guard's ``install_fake_pyspin`` so that it is logged."""
    if "PySpin" not in sys.modules:
        stub = types.ModuleType("PySpin")
        stub.__doc__ = "inert PySpin stub of gen_sidecar.py (B2 drives the JSON writer only)"

        class InterfaceEventHandler:  # noqa: D401 - stand-in base class
            pass

        stub.InterfaceEventHandler = InterfaceEventHandler
        guards.install_fake_pyspin(stub)
    if "simple_pyspin" not in sys.modules:
        stub = types.ModuleType("simple_pyspin")

        class CameraError(Exception):
            pass

        class Camera:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("simple_pyspin stub of gen_sidecar.py: no cameras here")

        stub.Camera = Camera
        stub.CameraError = CameraError
        stub._SYSTEM = None
        stub.list_cameras = lambda: []
        sys.modules["simple_pyspin"] = stub


@dataclass
class Oracle:
    module: Any
    fra_path: Path
    sha256: str
    provenance: dict
    _tmp: Any = None

    def close(self) -> None:
        """Remove the temporary tree and fail if a §9.0 guard was tripped while it was in use."""
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None
        tripped = load_guards().violation_count()
        if tripped:
            raise GenError(f"{tripped} guard violation(s) (DataJoint or hardware access) during generation")


def load_oracle(tree: str | None = None) -> Oracle:
    """Load O's ``flir_recording_api`` by file path, after the guards, and verify the pin.

    The module is loaded under a private name and by path, so the working tree's (or an
    installed) ``multi_camera`` package can never be picked up instead of O.
    """
    guards = load_guards()
    tree = tree or os.environ.get("MCT_ORACLE_TREE") or None
    tmp = None
    if tree:
        root = Path(tree).resolve()
        provenance = {"materialised_from": "oracle tree given by the caller"}
    else:
        tmp = tempfile.TemporaryDirectory(prefix="mct-oracle-")
        root = Path(tmp.name)
        provenance = materialise_oracle(root)
    fra = root / FRA_RELPATH
    if not fra.is_file():
        raise GenError(f"{fra} not found: --oracle-tree must point at a checkout of the oracle tree O")
    digest = sha256_file(fra)
    pin = pinned_oracle_sha256()
    if digest != pin:
        raise GenError(
            f"{fra} has sha256 {digest}, but the oracle O is pinned at {pin} "
            f"({TRACE_SCHEMA.name}, x-oracle). Refusing to generate goldens from another tree."
        )
    _install_pyspin_stubs(guards)
    name = "mct_oracle_flir_recording_api"
    spec = importlib.util.spec_from_file_location(name, fra)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(module)
    try:
        provenance["fix_commits"] = {
            b: _git("rev-parse", b).decode().strip() for b in ORACLE_FIX_BRANCHES
        }
    except GenError:
        provenance["fix_commits"] = None
    sums = ORACLE_PATCH_DIR / "SHA256SUMS"
    provenance["patch_sha256sums"] = sums.read_text().splitlines() if sums.is_file() else None
    return Oracle(module=module, fra_path=fra, sha256=digest, provenance=provenance, _tmp=tmp)


# --------------------------------------------------------------------------------------
# The driver: one case through the unmodified writer
# --------------------------------------------------------------------------------------


def apply_op(config_metadata: dict, op: dict) -> None:
    """Apply one mutation of the live ``config_metadata``.

    ``set``: assign a dict key (a new key goes last, as in Python); ``append``: append to a
    list; ``add``: add ``delta`` to an integer. ``path`` holds dict keys (str) and list
    indices (int), from the ``config_metadata`` root.
    """
    path = op["path"]
    target: Any = config_metadata
    for step in path[:-1]:
        target = target[step]
    kind = op["op"]
    if kind == "set":
        target[path[-1]] = dec(op["value"])
    elif kind == "append":
        target[path[-1]].append(dec(op["value"]))
    elif kind == "add":
        target[path[-1]] += op["delta"]
    else:
        raise GenError(f"unknown mutation op {kind!r}")


class _ScriptedQueue(queue.Queue):
    """A real ``queue.Queue`` whose ``get`` first applies the case's ``before_get`` mutations."""

    def __init__(self, before_get: Callable[[], None]):
        super().__init__()
        self._before_get = before_get

    def get(self, block=True, timeout=None):  # noqa: D102
        self._before_get()
        return super().get(block=False)


@dataclass
class RunResult:
    outcome: str  # "ok" or "raises"
    exception: str | None
    files: list[tuple[str, bytes]]  # (base name without .json, bytes), in writing order
    records: list[dict]  # native Python records, ``filename`` relative
    stdout: str
    unfinished_tasks: int


def run_case(oracle: Oracle, case: dict, workdir: Path) -> RunResult:
    """Run the oracle's writer on ``case`` (the decoded JSON document) inside ``workdir``."""
    module = oracle.module
    config_metadata = dec(case["config_metadata"])
    events = case["events"]
    cursor = 0
    file_index = 0
    written: list[str] = []

    def full(rel: str) -> str:
        return os.path.join(str(workdir), rel)

    def apply_mutations(at: str) -> None:
        nonlocal cursor
        while cursor < len(events) and events[cursor]["kind"] == "mutate" and events[cursor]["at"] == at:
            event = events[cursor]
            if at == "after_dump" and event["file_index"] != file_index:
                raise GenError(
                    f"after_dump mutation for file {event['file_index']} reached at file {file_index}"
                )
            for op in event["ops"]:
                apply_op(config_metadata, op)
            cursor += 1

    def before_get() -> None:
        nonlocal cursor
        apply_mutations("before_get")
        if cursor >= len(events) or events[cursor]["kind"] != "json_get":
            raise GenError(f"event {cursor}: the writer called get() but the case has no json_get here")
        cursor += 1

    json_queue = _ScriptedQueue(before_get)
    for event in events:
        if event["kind"] != "json_get":
            continue
        if event["item"] is None:
            json_queue.put(None)
        else:
            item = dec(event["item"])
            item["base_filename"] = full(item["base_filename"])
            json_queue.put(item)
    records_queue: queue.Queue = queue.Queue()

    original_spread = module.calculate_timespread_drift

    def spread_then_mutations(timestamps, camera_serials=None):
        # Runs between a file's json.dump and the reads that feed its record.
        nonlocal file_index
        result = original_spread(timestamps, camera_serials=camera_serials)
        apply_mutations("after_dump")
        file_index += 1
        return result

    real_open = open

    def tracking_open(path, mode="r", *args, **kwargs):
        if "w" in mode:
            written.append(str(path))
        return real_open(path, mode, *args, **kwargs)

    stdout = io.StringIO()
    exception: str | None = None
    module.calculate_timespread_drift = spread_then_mutations
    module.open = tracking_open  # module-global lookup; records the order files are opened
    try:
        with contextlib.redirect_stdout(stdout):
            try:
                module.write_metadata_queue(
                    json_queue, records_queue, full(case["json_file"]), config_metadata
                )
            except Exception as e:  # noqa: BLE001 - the exception class is the golden
                exception = type(e).__name__
    finally:
        module.calculate_timespread_drift = original_spread
        del module.open
    if exception is None and cursor != len(events):
        raise GenError(f"the writer consumed {cursor} of {len(events)} events")

    files: list[tuple[str, bytes]] = []
    prefix = str(workdir) + os.sep
    for path in written:
        if not path.startswith(prefix) or not path.endswith(".json"):
            raise GenError(f"the writer opened an unexpected path: {path}")
        files.append((path[len(prefix) : -len(".json")], Path(path).read_bytes()))
    if len({name for name, _ in files}) != len(files):
        raise GenError("the writer wrote the same file twice (a later segment overwrote an earlier one)")

    records = []
    while not records_queue.empty():
        record = dict(records_queue.get_nowait())
        if not record["filename"].startswith(prefix):
            raise GenError(f"record filename outside the work directory: {record['filename']}")
        record["filename"] = record["filename"][len(prefix) :]
        records.append(record)
    return RunResult(
        outcome="ok" if exception is None else "raises",
        exception=exception,
        files=files,
        records=records,
        stdout=stdout.getvalue(),
        unfinished_tasks=json_queue.unfinished_tasks,
    )


def encode_record(record: dict) -> dict:
    """A record as the writer put it, with its types kept: ``timestamp_spread`` is a float
    (``numpy.float64``) or the **int** ``-1`` of the NaN/inf branch."""
    spread = record["timestamp_spread"]
    return {
        "filename": record["filename"],
        "timestamp_spread": enc(spread),
        "timestamp_spread_type": "int" if isinstance(spread, int) else "float",
        "recording_timestamp": enc(record["recording_timestamp"]),
        "duration": enc(record["duration"]),
        "frame_skip_count": enc(record["frame_skip_count"]),
    }


def check_sidecar_shape(name: str, data: bytes) -> dict:
    """Checks that hold for every file the current writer can produce (Appendix A)."""
    if not data.endswith(b"\n") or data.endswith(b"\n\n"):
        raise GenError(f"{name}: a sidecar ends with exactly one newline")
    try:
        data.decode("ascii")
    except UnicodeDecodeError as e:
        raise GenError(f"{name}: json.dump output must be ASCII") from e
    doc = json.loads(data)
    keys = list(doc.keys())
    unknown = [k for k in keys if k not in APPENDIX_A_KEYS]
    if unknown:
        raise GenError(f"{name}: keys outside Appendix A.1: {unknown}")
    if [k for k in APPENDIX_A_KEYS if k in doc] != keys:
        raise GenError(f"{name}: keys are not in Appendix A.1 order: {keys}")
    if doc.get("diagnostics_version") != 2:
        raise GenError(f"{name}: diagnostics_version != 2")
    return doc


def build_expected(case: dict, result: RunResult) -> dict:
    """The golden description of a run: outcome, files (with the K8 live view), records."""
    files = []
    for index, (name, data) in enumerate(result.files):
        doc = check_sidecar_shape(name, data)
        files.append(
            {
                "filename": name,
                "path": f"files/{name}.json",
                "sha256": sha256_bytes(data),
                "size": len(data),
                "rows": len(doc["timestamps"]),
                "keys": list(doc.keys()),
                "live_config": {
                    "file_index": index,
                    "present": [k for k in TEARDOWN_KEYS if k in doc],
                    "frame_skip_events": len(doc.get("frame_skip_events", [])),
                    "ptp_jump_events": len(doc.get("ptp_jump_events", [])),
                    "camera_error_counters": doc.get("camera_error_summary"),
                },
            }
        )
    expected = {
        "schema": EXPECTED_SCHEMA,
        "version": FORMAT_VERSION,
        "name": case["name"],
        "outcome": result.outcome,
        "exception": result.exception,
        "json_queue_unfinished_tasks": result.unfinished_tasks,
        "files": files,
        "records": [encode_record(r) for r in result.records],
        "stdout_sha256": sha256_bytes(result.stdout.encode("utf-8")),
    }
    if result.outcome == "ok":
        if result.unfinished_tasks != 0:
            raise GenError(f"{case['name']}: task_done() count does not match the items")
        if len(result.records) != len(result.files):
            raise GenError(f"{case['name']}: {len(result.files)} files but {len(result.records)} records")
        for f, r in zip(files, result.records):
            if f["filename"] != r["filename"]:
                raise GenError(f"{case['name']}: record order differs from file order")
    return expected


# --------------------------------------------------------------------------------------
# Trial model: builds the rows and the mutation timeline of a case
# --------------------------------------------------------------------------------------

SYSTEM_INFO = {
    "system": "Linux",
    "hostname": "acq-fixture-host",
    "release": "6.8.0-139-generic",
    "version": "#149-Ubuntu SMP PREEMPT_DYNAMIC Fri Oct 2 12:00:00 UTC 2026",
    "architecture": "x86_64",
    "processor": "Intel(R) Core(TM) i9-14900K",
}
SERIALS = [21990101 + 17 * n for n in range(12)]  # synthetic serials, not real cameras
VIDEO_DIR = "/rec"  # stand-in for the session directory; stripped from every stored name
FPS = 29.08
PERIOD_NS = round(1e9 / FPS)
UTC_T0 = datetime.datetime(2026, 7, 16, 19, 30, 0, 250_000)
LOCAL_OFFSET = datetime.timedelta(hours=-5)
TS_BASE_UPTIME = 84_740_823_605_936  # camera clock a day after power-up, as in production files
TS_BASE_PTP = 1_784_230_200_123_456_789  # PTP-epoch scale: floats lose integer precision here

DEFAULT_META = {"system": "Fixture-Rig", "location": "Test Lab"}


def make_camera_config(
    serials: list[int],
    *,
    continuous: bool = False,
    segment_len: int = 1000,
    chunk: list[str] | None = None,
    line3: str = "Off",
    meta: Any = None,
    camera_info: dict | None = None,
) -> dict:
    """A camera config with the structure of the production YAMLs (synthetic content)."""
    return {
        "camera-info": camera_info
        if camera_info is not None
        else {s: {"lens_info": "F1.4/6mm"} for s in serials},
        "acquisition-type": "continuous" if continuous else "max-frame",
        "acquisition-settings": {
            "exposure_time": 15000,
            "frame_rate": 30,
            "video_segment_len": segment_len,
            "chunk_data": list(chunk or []),
        },
        "gpio-settings": {"line0": "Off", "line1": "Off", "line2": "3V3_Enable", "line3": line3},
        "meta-info": DEFAULT_META if meta is None else meta,
    }


def _rng(*parts: Any) -> random.Random:
    return random.Random(":".join(str(p) for p in parts))  # str seeds are stable across runs


def encode_serial_count(count: int) -> str:
    """The 5-character ``ChunkSerialData`` string that ``process_serial_data`` decodes to
    ``count`` (7-bit little-endian groups)."""
    return "".join(chr((count >> (7 * i)) & 0x7F) for i in range(5))


def default_snapshots(n: int, *, disk: bool = False, nic: bool = True) -> list[dict]:
    """SystemMonitor snapshots (§7.9): the first has no ``cpu`` (no previous sample)."""
    out = []
    for i in range(n):
        snap: dict = {"wall_clock": 1197880.948861968 + 10.000213 * i}
        if nic:
            snap["nic"] = {
                "rx_dropped": 0 if i < 2 else 3,
                "rx_errors": 0,
                "rx_crc_errors": 0,
                "rx_missed_errors": 0,
                "rx_packets": 435874 + 104233 * i,
                "tx_packets": 1370652 + 17 * i,
            }
        if i > 0:
            snap["cpu"] = {"cpu_percent": round(61.3 + 1.9 * i, 1), "iowait_percent": round(0.1 * i, 1)}
            if disk:
                snap["disk"] = {"read_sectors": 0, "write_sectors": 180224 + 512 * i}
        out.append(snap)
    return out


@dataclass
class Trial:
    """A scripted trial. ``build`` returns the case document (already encoded).

    ``streams[c]`` is what camera ``c`` delivers, in order: an ``int`` is a frame at that
    frame offset (frame id ``first_frame_id + offset``), and the strings ``"incomplete"``,
    ``"exception"``, ``"none"`` and ``"bad:<offset>"`` are the four error exits of the grab
    loop. The grab model follows ``get_camera_image`` (gap rule, placeholders, K3/K4 break,
    both ``update_filename`` sites); the row model follows ``process_synchronized_metadata``
    (cross delta, segment-relative index, PTP-jump and timespread-alert rules).

    Time: a delivery happens at tick = the largest frame offset the camera has reached.
    Row ``i`` is formed when every camera has delivered its item ``i``. The writer takes row
    ``i`` when row ``i + writer_lag`` has been formed, and sees every mutation up to then.
    From ``late_from`` on (a row index, or ``"end"`` for the final ``None``) the writer runs
    after teardown: all mutations and the first ``late_ops`` teardown keys are visible; the
    remaining teardown keys appear at ``late_rest_from``.
    """

    name: str
    description: str
    covers: list[str]
    n_cams: int = 3
    rows: int = 6
    continuous: bool = False
    segment_len: int = 15
    chunk: bool = False
    serial: bool = False
    level: int = 1
    recovery: bool = True
    config: bool = True
    salt: str = ""
    excluded: tuple[int, ...] = ()  # indices into the configured serials
    n_configured: int | None = None
    meta: Any = None
    camera_info: dict | None = None
    streams: dict[int, list] = field(default_factory=dict)
    first_frame_id: int = 1
    ts_base: int = TS_BASE_UPTIME
    aligned: bool = False  # identical timestamps on all cameras
    ts_shift: dict[tuple[int, int], int] = field(default_factory=dict)  # (cam, from offset) -> ns
    no_serial_data: set[tuple[int, int]] = field(default_factory=set)  # (cam, offset)
    waits: dict[int, tuple[int, list[int]]] = field(default_factory=dict)  # row -> (cycles, cams)
    timeouts: dict[int, list[tuple[float, bool]]] = field(default_factory=dict)
    depths: dict[int, list[int]] = field(default_factory=dict)
    alert_threshold_ms: float = 5.0
    monitor: bool = True
    snapshots: list[dict] | None = None
    stream_stats: dict[int, dict | None] = field(default_factory=dict)  # cam -> stats, None = {}
    ptp_start: dict[int, int | None] = field(default_factory=dict)  # cam -> offset, None = unreadable
    ptp_end: dict[int, int | None] = field(default_factory=dict)
    temp_unreadable: set[int] = field(default_factory=set)
    writer_lag: int = 0
    late_from: int | str = "end"
    late_ops: int | None = None
    late_rest_from: int | str = "end"
    after_dump_rows: dict[int, int] = field(default_factory=dict)  # file index -> rows formed by then
    seed: str | None = None  # random stream name; defaults to the case name
    legacy_rows: bool = False  # rows without the four per-row diagnostics (not aligner-reachable)
    expect_files: int = 1
    expect_absent: list[tuple[int, str]] = field(default_factory=list)
    expect_present: list[tuple[int, str]] = field(default_factory=list)
    check: Callable[[RunResult], None] | None = None

    # -- configuration -----------------------------------------------------------------

    def _recorder(self, oracle: Oracle):
        """An O ``FlirRecorder`` without ``__init__`` (which opens the PySpin system), with
        the attributes ``configure_cameras`` and ``start_acquisition`` would have set."""
        import yaml  # noqa: PLC0415

        module = oracle.module
        rec = module.FlirRecorder.__new__(module.FlirRecorder)
        configured = SERIALS[: (self.n_configured or self.n_cams + len(self.excluded))]
        yaml_text = None
        if self.config:
            source = make_camera_config(
                configured,
                continuous=self.continuous,
                segment_len=self.segment_len,
                chunk=(["FrameID", "SerialData"] if self.serial else ["FrameID"]) if self.chunk else [],
                line3="SerialOn" if self.serial else "Off",
                meta=self.meta,
                camera_info=self.camera_info,
            )
            yaml_text = yaml.safe_dump(source, sort_keys=False, allow_unicode=True)
            rec.camera_config = yaml.safe_load(yaml_text)
            excluded = {str(configured[i]) for i in self.excluded}
            if excluded:  # fra:1145-1150
                rec.camera_config["camera-info"] = {
                    k: v for k, v in rec.camera_config["camera-info"].items() if str(k) not in excluded
                }
            rec.gpio_settings = rec.camera_config["gpio-settings"]
            rec.chunk_data = rec.camera_config["acquisition-settings"]["chunk_data"]
            serials = [str(k) for k in rec.camera_config["camera-info"].keys()]
        else:
            rec.camera_config = {}
            rec.gpio_settings = {"line0": "Off", "line2": "Off", "line3": "Off"}
            rec.chunk_data = []
            serials = [str(s) for s in configured]
        if len(serials) != self.n_cams:
            raise GenError(f"{self.name}: {len(serials)} cameras after exclusion, expected {self.n_cams}")
        rec.serial_enabled = rec.gpio_settings.get("line3") == "SerialOn"
        rec._config_hash_salt = self.salt
        rec.cams = [types.SimpleNamespace(DeviceSerialNumber=s) for s in serials]
        rec.cam_serials = serials
        rec.get_system_info = lambda: dict(SYSTEM_INFO)  # host-independent goldens
        rec.acquisition_frame_rate = FPS
        rec.video_base_file = f"{VIDEO_DIR}/{self.base_name}"
        rec.video_base_name = rec.video_base_file.split("/")[-1]
        rec.video_path = "/".join(rec.video_base_file.split("/")[:-1])
        rec.video_root = "_".join(rec.video_base_name.split("_")[:-2])
        return rec, serials, yaml_text

    @property
    def base_name(self) -> str:
        return "fixture_trial_20260716_143000"

    # -- grab model ----------------------------------------------------------------------

    def _timestamp(self, cam: int, offset: int) -> int:
        ts = self.ts_base + offset * PERIOD_NS
        if not self.aligned:
            ts += 1500 * cam + _rng(self.seed or self.name, "ts", cam, offset).randrange(-400, 401)
        for (c, start), shift in self.ts_shift.items():
            if c == cam and offset >= start:
                ts += shift
        return ts

    def _grab(self, rec, cam: int, serial: str, max_frames: int, timeline: list) -> list[dict]:
        """Model of ``get_camera_image`` (fra:1735-1988) for one camera. Appends
        ``(tick, op)`` to ``timeline`` and returns the acquisition-queue items."""
        stream = self.streams.get(cam)
        if stream is None:
            stream = list(range(self.rows + 4))
        items: list[dict] = []
        frame_idx = 0
        prev_frame_id = 0
        current_filename = rec.video_base_file
        tick = 0

        def count(counter: str, delta: int = 1) -> None:
            timeline.append(
                (tick, {"op": "add", "path": ["camera_error_counters", serial, counter], "delta": delta})
            )

        # K5: after a stop each grab thread runs on until its own stop check, so cameras end a
        # few frames past the last row, and not by the same amount.
        stop_at = self.rows + cam % 3
        for token in stream:
            if not (self.continuous or frame_idx < max_frames) or len(items) >= stop_at:
                break
            if frame_idx % rec.video_segment_len == 0 and frame_idx != 0:
                current_filename = rec.update_filename(current_filename)
            if token == "incomplete":
                count("incomplete_frames")
                continue
            if token == "exception":
                count("exceptions")
                continue
            if token == "none":
                count("image_none")
                continue
            bad = isinstance(token, str) and token.startswith("bad:")
            offset = int(token[4:]) if bad else int(token)
            tick = max(tick, offset)
            frame_id = self.first_frame_id + offset
            if frame_id != prev_frame_id + 1 and prev_frame_id != 0:
                gap = frame_id - prev_frame_id - 1
                count("frame_id_gaps", abs(gap))
                recovered = self.recovery and gap > 0
                event = {
                    "frame_idx": frame_idx,
                    "camera_serial": serial,
                    "expected_frame_id": prev_frame_id + 1,
                    "actual_frame_id": frame_id,
                    "gap_size": gap,
                    "recovered": recovered,
                }
                timeline.append((tick, {"op": "append", "path": ["frame_skip_events"], "value": enc(event)}))
                if recovered:
                    for g in range(gap):
                        missing = prev_frame_id + 1 + g
                        placeholder = {
                            "timestamp": 0,
                            "frame_id": missing,
                            "camera_serial": serial,
                            "base_filename": current_filename,
                            "tick": tick,
                        }
                        if rec.chunk_data:
                            placeholder["frame_id_abs"] = missing
                        if rec.serial_enabled:
                            placeholder["serial_msg"] = []
                            placeholder["frame_count"] = -1
                        items.append(placeholder)
                        frame_idx += 1
                        count("total_acquired")
                        if frame_idx % rec.video_segment_len == 0 and frame_idx != 0:
                            current_filename = rec.update_filename(current_filename)
                        if frame_idx >= max_frames:
                            break  # K3 / K4
            prev_frame_id = frame_id
            if bad:
                count("bad_frames")
                continue
            item = {
                "timestamp": self._timestamp(cam, offset),
                "frame_id": frame_id,
                "camera_serial": serial,
                "base_filename": current_filename,
                "tick": tick,
            }
            if rec.chunk_data:
                item["frame_id_abs"] = 5000 + 311 * cam + offset
                if rec.serial_enabled and (cam, offset) not in self.no_serial_data:
                    pulse = 16_300 + offset
                    item["serial_msg"] = encode_serial_count(pulse)
                    item["frame_count"] = pulse
                else:
                    item["serial_msg"] = []
                    item["frame_count"] = -1
            items.append(item)
            frame_idx += 1
            count("total_acquired")
        return items

    # -- the case ------------------------------------------------------------------------

    def build(self, oracle: Oracle) -> dict:
        rec, serials, yaml_text = self._recorder(oracle)
        with contextlib.redirect_stdout(io.StringIO()):
            requested_max = self.rows if not self.continuous else 1000
            config_metadata = rec._prepare_config_metadata(requested_max)
        max_frames = rec.video_segment_len  # fra:1598
        # start_acquisition, in its order (fra:1584-1585, 1689-1700, 1716-1720)
        config_metadata["frame_skip_events"] = []
        config_metadata["ptp_jump_events"] = []
        config_metadata["camera_error_counters"] = {
            s: {
                "incomplete_frames": 0,
                "exceptions": 0,
                "image_none": 0,
                "bad_frames": 0,
                "total_acquired": 0,
                "frame_id_gaps": 0,
            }
            for s in serials
        }
        if self.level >= 1:
            config_metadata["ptp_offset_start"] = {
                s: self.ptp_start.get(c, -8 * c)
                for c, s in enumerate(serials)
                if self.ptp_start.get(c, 0) is not None
            }
            config_metadata["camera_temperature_start"] = {
                s: 49.875 - 0.375 * c for c, s in enumerate(serials) if c not in self.temp_unreadable
            }
        initial_config = enc(config_metadata)

        timeline: list[tuple[int, dict]] = []  # (tick, op), stable order within a tick
        with contextlib.redirect_stdout(io.StringIO()):
            items = [self._grab(rec, c, s, max_frames, timeline) for c, s in enumerate(serials)]
        n_rows = min([self.rows] + [len(i) for i in items])
        if not self.continuous:
            n_rows = min(n_rows, max_frames)
        if n_rows != self.rows:
            raise GenError(f"{self.name}: only {n_rows} rows can be formed, the case asks for {self.rows}")

        # Aligner model (fra:1990-2141)
        rows: list[dict] = []
        formed_at: list[int] = []
        row_ops: list[list[dict]] = []
        alerts = {"count": 0, "first_frame": -1, "last_frame": -1, "max_spread_ms": 0.0}
        timeout_events: list[dict] = []
        prev_timestamp = {s: 0 for s in serials}
        frame_idx = 0
        for i in range(n_rows):
            ops: list[dict] = []
            acquisition_frames = [items[c][i] for c in range(len(serials))]
            formed = max(fd["tick"] for fd in acquisition_frames)
            cycles, empty_cams = self.waits.get(i, (0, []))
            last_empty = [serials[c] for c in empty_cams]
            default_depths = [1 + _rng(self.seed or self.name, "depth", i, c).randrange(0, 3) for c in range(len(serials))]
            depth_list = self.depths.get(i, default_depths)
            queue_depths = {s: depth_list[c] for c, s in enumerate(serials)}
            for elapsed, with_snapshot in self.timeouts.get(i, []):
                if not cycles:
                    raise GenError(f"{self.name}: a sync timeout needs a wait at row {i}")
                event = {
                    "frame_idx": frame_idx,
                    "elapsed_s": round(elapsed, 2),
                    "empty_cameras": list(last_empty),
                    "queue_depths": {s: (0 if s in last_empty else queue_depths[s]) for s in serials},
                }
                if with_snapshot:
                    event["system_snapshot"] = default_snapshots(2)[1]
                timeout_events.append(event)
            min_fid = min(fd["frame_id"] for fd in acquisition_frames)
            cross_delta = {fd["camera_serial"]: fd["frame_id"] - min_fid for fd in acquisition_frames}
            if self.continuous and frame_idx != 0 and frame_idx % max_frames == 0:
                frame_idx = 0  # update_progress, fra:1402-1405
            row = rec.initialize_frame_metadata()
            utc = UTC_T0 + datetime.timedelta(
                microseconds=round((formed + 1) * PERIOD_NS / 1000)
                + 400 * i
                + _rng(self.seed or self.name, "clock", i).randrange(0, 300)
            )
            row["real_times"] = utc.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            row["local_times"] = utc + LOCAL_OFFSET + datetime.timedelta(microseconds=3 + i % 5)
            for fd in acquisition_frames:
                serial = fd["camera_serial"]
                row["timestamps"].append(fd["timestamp"])
                row["frame_id"].append(fd["frame_id"])
                row["camera_serials"].append(serial)
                row["exposure_times"].append(15000)
                row["frame_rates_binning"].append(30)
                row["frame_rates_requested"].append(30)
                if rec.chunk_data:
                    row["frame_id_abs"].append(fd["frame_id_abs"])
                if rec.serial_enabled:
                    row["chunk_serial_data"].append(fd["frame_count"])
                    row["serial_msg"].append(fd["serial_msg"])
                prev_ts = prev_timestamp[serial]
                cur_ts = fd["timestamp"]
                if frame_idx > 0 and prev_ts > 0 and cur_ts > 0:
                    interval_ms = (cur_ts - prev_ts) / 1e6
                    expected_ms = 1000.0 / rec.acquisition_frame_rate
                    if abs(interval_ms - expected_ms) > expected_ms * 10:
                        jump_ms = interval_ms - expected_ms
                        jump = {
                            "camera_serial": serial,
                            "frame_idx": frame_idx,
                            "jump_ms": round(jump_ms, 3),
                            "direction": "forward" if jump_ms > 0 else "backward",
                        }
                        ops.append({"op": "append", "path": ["ptp_jump_events"], "value": enc(jump)})
                prev_timestamp[serial] = cur_ts
            row["sync_wait_cycles"] = cycles
            row["sync_bottleneck_cameras"] = last_empty
            row["queue_depths"] = queue_depths
            row["frame_id_cross_delta"] = cross_delta
            if self.level >= 1:
                ts_array = [t for t in row["timestamps"] if t != 0]
                if len(ts_array) >= 2:
                    spread_ms = (max(ts_array) - min(ts_array)) / 1e6
                    if spread_ms > self.alert_threshold_ms:
                        alerts["count"] += 1
                        if alerts["first_frame"] == -1:
                            alerts["first_frame"] = frame_idx
                        alerts["last_frame"] = frame_idx
                        if spread_ms > alerts["max_spread_ms"]:
                            alerts["max_spread_ms"] = round(spread_ms, 3)
            base = acquisition_frames[-1]["base_filename"]
            if not base.startswith(VIDEO_DIR + "/"):
                raise GenError(f"{self.name}: unexpected file name {base}")
            row["base_filename"] = base[len(VIDEO_DIR) + 1 :]
            if self.legacy_rows:
                for key in ("sync_wait_cycles", "sync_bottleneck_cameras", "queue_depths", "frame_id_cross_delta"):
                    del row[key]
            rows.append(row)
            formed_at.append(formed)
            row_ops.append(ops)
            frame_idx += 1

        # Teardown (fra:2174-2203), in its order
        teardown: list[dict] = []
        stream_stats = {}
        for c, s in enumerate(serials):
            stats = self.stream_stats.get(c, {"TransferQueueOverflowCount": 0})
            stream_stats[s] = {} if stats is None else stats
        teardown.append({"op": "set", "path": ["camera_stream_stats"], "value": enc(stream_stats)})
        if self.level >= 1:
            ptp_end = {
                s: self.ptp_end.get(c, -8 * c - 24)
                for c, s in enumerate(serials)
                if self.ptp_end.get(c, 0) is not None
            }
            teardown.append({"op": "set", "path": ["ptp_offset_end"], "value": enc(ptp_end)})
            temps = {s: 51.25 - 0.375 * c for c, s in enumerate(serials) if c not in self.temp_unreadable}
            teardown.append({"op": "set", "path": ["camera_temperature_end"], "value": enc(temps)})
            if self.monitor:
                snaps = self.snapshots if self.snapshots is not None else default_snapshots(2)
                teardown.append({"op": "set", "path": ["system_snapshots"], "value": enc(snaps)})
            if alerts["count"] > 0:
                teardown.append({"op": "set", "path": ["timespread_alerts"], "value": enc(alerts)})
            if timeout_events:
                teardown.append({"op": "set", "path": ["sync_timeout_events"], "value": enc(timeout_events)})

        # Interleave: what the writer has seen before each get() and after each dump.
        events: list[dict] = []
        pending_grab = sorted(range(len(timeline)), key=lambda k: (timeline[k][0], k))
        grab_pos = 0
        rows_seen = 0  # aligner mutations of rows < rows_seen are applied
        teardown_pos = 0

        def advance(to_rows: int, at: str, file_index: int | None = None, teardown_to: int = 0) -> None:
            nonlocal grab_pos, rows_seen, teardown_pos
            ops: list[dict] = []
            to_rows = min(to_rows, n_rows)
            horizon = None if to_rows >= n_rows else formed_at[to_rows - 1] if to_rows > 0 else -1
            while grab_pos < len(pending_grab) and (
                horizon is None or timeline[pending_grab[grab_pos]][0] <= horizon
            ):
                ops.append(timeline[pending_grab[grab_pos]][1])
                grab_pos += 1
            while rows_seen < to_rows:
                ops.extend(row_ops[rows_seen])
                rows_seen += 1
            while teardown_pos < teardown_to:
                ops.append(teardown[teardown_pos])
                teardown_pos += 1
            if ops:
                event = {"kind": "mutate", "at": at, "ops": ops}
                if file_index is not None:
                    event["file_index"] = file_index
                events.append(event)

        def is_late(marker: int | str, i: int | None) -> bool:
            if marker == "end":
                return i is None
            return i is None or i >= marker

        def before(i: int | None) -> None:
            if is_late(self.late_from, i):
                shown = len(teardown) if self.late_ops is None else self.late_ops
                if is_late(self.late_rest_from, i):
                    shown = len(teardown)
                advance(n_rows, "before_get", teardown_to=shown)
            else:
                advance(i + 1 + self.writer_lag, "before_get")

        file_index = 0
        current = self.base_name
        for i, row in enumerate(rows):
            before(i)
            events.append({"kind": "json_get", "item": enc(row)})
            if row["base_filename"] != current:
                if file_index in self.after_dump_rows:
                    advance(self.after_dump_rows[file_index], "after_dump", file_index=file_index)
                file_index += 1
                current = row["base_filename"]
        before(None)
        events.append({"kind": "json_get", "item": None})
        if file_index in self.after_dump_rows:
            raise GenError(f"{self.name}: nothing can change after the final file's dump")

        case = {
            "schema": CASE_SCHEMA,
            "version": FORMAT_VERSION,
            "name": self.name,
            "description": self.description,
            "covers": self.covers,
            "aligner_reachable": not self.legacy_rows,
            "cam_serials": serials,
            "camera_config_yaml": yaml_text,
            "config_hash_salt": self.salt,
            "diagnostics_level": self.level,
            "json_file": self.base_name,
            "config_metadata": initial_config,
            "events": events,
        }
        return case

    # -- checks on the generated golden --------------------------------------------------

    def verify(self, result: RunResult) -> None:
        if result.outcome != "ok":
            raise GenError(f"{self.name}: the writer raised {result.exception}")
        if len(result.files) != self.expect_files:
            raise GenError(f"{self.name}: {len(result.files)} files, the case expects {self.expect_files}")
        docs = [json.loads(data) for _, data in result.files]
        for index, key in self.expect_absent:
            if key in docs[index]:
                raise GenError(f"{self.name}: file {index} should not contain {key}")
        for index, key in self.expect_present:
            if key not in docs[index]:
                raise GenError(f"{self.name}: file {index} should contain {key}")
        if self.check is not None:
            self.check(result)


@dataclass
class RawCase:
    """A hand-written case (no trial model). ``expect_exception`` names the exception class
    the writer must raise."""

    name: str
    description: str
    covers: list[str]
    document: Callable[[Oracle], dict]
    expect_exception: str | None = None

    def build(self, oracle: Oracle) -> dict:
        return self.document(oracle)

    def verify(self, result: RunResult) -> None:
        if result.exception != self.expect_exception:
            raise GenError(f"{self.name}: outcome {result.exception}, expected {self.expect_exception}")


# --------------------------------------------------------------------------------------
# The B2 matrix
# --------------------------------------------------------------------------------------

COMPACTED = ["frame_id_cross_delta", "sync_bottleneck_cameras", "sync_wait_cycles"]
LEVEL1_START = ["ptp_offset_start", "camera_temperature_start"]


def _docs(result: RunResult) -> list[dict]:
    return [json.loads(data) for _, data in result.files]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise GenError(message)


def _check_spread_int_minus_one(file_index: int) -> Callable[[RunResult], None]:
    def check(result: RunResult) -> None:
        spread = result.records[file_index]["timestamp_spread"]
        _require(isinstance(spread, int) and spread == -1, f"file {file_index}: spread {spread!r} is not int -1")

    return check


def _all_keys(index: int, keys: list[str]) -> list[tuple[int, str]]:
    return [(index, k) for k in keys]


def grid_cases() -> list[Trial]:
    """chunk x serial x diagnostics level x 1/2/3 segments, clean rows (everything compacts)."""
    cases = []
    modes = [("plain", False, False), ("chunk", True, False), ("serial", True, True)]
    for mode, chunk, serial in modes:
        for level in (0, 1):
            for segments in (1, 2, 3):
                rows = 9 if segments == 1 else 15 * (segments - 1) + 7
                absent = [(f, k) for f in range(segments) for k in COMPACTED]
                present = [(segments - 1, "camera_stream_stats")]
                for f in range(segments):
                    (present if chunk else absent).append((f, "frame_id_abs"))
                    (present if serial else absent).extend(_all_keys(f, ["chunk_serial_data", "serial_msg"]))
                    (present if level else absent).extend(_all_keys(f, LEVEL1_START))
                    if f < segments - 1:
                        absent.extend(_all_keys(f, TEARDOWN_KEYS))
                (present if level else absent).extend(
                    _all_keys(segments - 1, ["ptp_offset_end", "camera_temperature_end", "system_snapshots"])
                )
                cases.append(
                    Trial(
                        name=f"grid_{mode}_d{level}_seg{segments}",
                        description=(
                            f"Matrix cell: chunk_data={'on' if chunk else 'off'}, "
                            f"serial={'on' if serial else 'off'}, diagnostics_level={level}, "
                            f"{segments} file(s); clean rows, so the three compactable keys are deleted."
                        ),
                        covers=["A.1", "A.2", "A.3", "K2"],
                        rows=rows,
                        continuous=segments > 1,
                        chunk=chunk,
                        serial=serial,
                        level=level,
                        expect_files=segments,
                        expect_absent=absent,
                        expect_present=present,
                    )
                )
    return cases


def _raw_zero_rows(oracle: Oracle) -> dict:
    trial = Trial(name="zero_rows_raises", description="", covers=[], rows=1)
    case = trial.build(oracle)
    case["description"] = (
        "K37: the aligner emitted no row, so the writer only receives None and raises "
        "UnboundLocalError at `json_data[\"serials\"] = frame[...]` without calling task_done() "
        "(json_queue.join() would hang: json_queue_unfinished_tasks is 1). No file, no record. "
        "Rust does not replicate this (DV1): it writes no sidecar and returns no records."
    )
    case["covers"] = ["K37", "DV1"]
    case["events"] = [{"kind": "json_get", "item": None}]
    return case


def targeted_cases() -> list[Any]:
    gap3 = [0, 1, 2, 6, 7, 8, 9, 10, 11]  # frames 3, 4, 5 lost
    cases: list[Any] = [
        # ---- compaction -------------------------------------------------------------
        Trial(
            name="compaction_waits_kept",
            description=(
                "Some rows waited (sync_wait_cycles > 0 with bottleneck cameras) while the frame ids "
                "stayed aligned: frame_id_cross_delta is deleted, the two wait keys are kept."
            ),
            covers=["A.3", "K30"],
            rows=8,
            waits={0: (3, [0, 1, 2]), 4: (1, [2]), 5: (2, [0, 2])},
            expect_absent=[(0, "frame_id_cross_delta")],
            expect_present=_all_keys(0, ["sync_wait_cycles", "sync_bottleneck_cameras"]),
        ),
        Trial(
            name="compaction_cross_delta_kept",
            description=(
                "Frame-skip recovery off and camera 1 loses one frame: later rows have a non-zero "
                "frame_id_cross_delta, which is kept; no waits, so both wait keys are deleted."
            ),
            covers=["A.3"],
            rows=8,
            recovery=False,
            streams={1: [0, 1, 2, 4, 5, 6, 7, 8, 9, 10]},
            expect_absent=_all_keys(0, ["sync_wait_cycles", "sync_bottleneck_cameras"]),
            expect_present=[(0, "frame_id_cross_delta"), (0, "timespread_alerts")],
        ),
        Trial(
            name="compaction_nothing_deleted",
            description="Waits and a non-zero cross delta in one file: no key is deleted.",
            covers=["A.3"],
            rows=8,
            recovery=False,
            streams={2: [0, 1, 3, 4, 5, 6, 7, 8, 9, 10]},
            waits={3: (2, [1])},
            expect_present=_all_keys(0, COMPACTED),
        ),
        Trial(
            name="compaction_per_file",
            description=(
                "Three files compacted independently: file 0 has waits, file 1 is clean, file 2 has a "
                "non-zero cross delta after an unrecovered gap."
            ),
            covers=["A.3", "K8"],
            rows=40,
            continuous=True,
            recovery=False,
            streams={0: list(range(33)) + list(range(34, 50))},
            waits={2: (1, [1]), 9: (4, [0, 1])},
            expect_files=3,
            expect_absent=[(0, "frame_id_cross_delta")]
            + _all_keys(1, COMPACTED)
            + _all_keys(2, ["sync_wait_cycles", "sync_bottleneck_cameras"]),
            expect_present=_all_keys(0, ["sync_wait_cycles", "sync_bottleneck_cameras"])
            + [(2, "frame_id_cross_delta")],
        ),
        Trial(
            name="empty_diag_lists_1file",
            description=(
                "Rows without the four per-row diagnostics (the frames of "
                "tests/acquisition/test_recording_duration.py; the current aligner always sets them). "
                "The lists stay empty: queue_depths [] and frame_id_cross_delta [] are written (an "
                "empty cross-delta list is not deleted), the two wait keys are deleted (vacuous all())."
            ),
            covers=["A.3"],
            rows=5,
            legacy_rows=True,
            expect_absent=_all_keys(0, ["sync_wait_cycles", "sync_bottleneck_cameras"]),
            expect_present=_all_keys(0, ["queue_depths", "frame_id_cross_delta"]),
            check=lambda r: _require(
                _docs(r)[0]["queue_depths"] == [] and _docs(r)[0]["frame_id_cross_delta"] == [],
                "the diagnostic lists should be empty",
            ),
        ),
        Trial(
            name="empty_diag_lists_2files",
            description="The empty-list compaction case across a rollover (both emit sites).",
            covers=["A.3"],
            rows=19,
            continuous=True,
            legacy_rows=True,
            level=0,
            expect_files=2,
            expect_absent=_all_keys(0, ["sync_wait_cycles", "sync_bottleneck_cameras"])
            + _all_keys(1, ["sync_wait_cycles", "sync_bottleneck_cameras"]),
            expect_present=_all_keys(0, ["queue_depths", "frame_id_cross_delta"])
            + _all_keys(1, ["queue_depths", "frame_id_cross_delta"]),
        ),
        # ---- placeholders -----------------------------------------------------------
        Trial(
            name="placeholder_single",
            description=(
                "Camera 1 loses one frame; recovery inserts one placeholder row entry (timestamp 0, "
                "frame_id = the missing id). The spread interpolates the zero."
            ),
            covers=["A.1", "K7"],
            rows=8,
            streams={1: [0, 1, 2, 4, 5, 6, 7, 8, 9]},
            expect_absent=_all_keys(0, COMPACTED),
            check=lambda r: _require(
                _docs(r)[0]["timestamps"][3][1] == 0 and _docs(r)[0]["frame_skip_events"][0]["recovered"] is True,
                "expected a recovered placeholder at row 3",
            ),
        ),
        Trial(
            name="placeholder_run_chunk_serial",
            description=(
                "Camera 2 loses three consecutive frames with chunk data and serial on: placeholders "
                "carry frame_id_abs = missing id, chunk_serial_data -1 and serial_msg []. The spread's "
                "limit=1 interpolation fills the first and last zero of the run only. One real frame "
                "has no 5-byte serial message (-1, [])."
            ),
            covers=["A.1", "K7"],
            rows=9,
            chunk=True,
            serial=True,
            streams={2: gap3},
            no_serial_data={(0, 7)},
            check=lambda r: _require(
                _docs(r)[0]["serial_msg"][4][2] == [] and _docs(r)[0]["chunk_serial_data"][4][2] == -1,
                "expected a serial placeholder at row 4",
            ),
        ),
        Trial(
            name="placeholder_k3_break_at_max_frames",
            description=(
                "K3: a gap whose placeholders reach max_frames. The placeholder loop breaks and the "
                "rows stop at max_frames."
            ),
            covers=["K3"],
            rows=6,
            streams={0: [0, 1, 2, 3, 9, 10]},
        ),
        Trial(
            name="placeholder_k4_continuous_misaligned",
            description=(
                "K4/K44: continuous mode, a gap of three in the second segment gets one placeholder and "
                "still reports recovered: true; the camera stays two items short, so every later row "
                "has a cross delta of 2 and a timespread alert. Camera 2 (the last column) is the "
                "short one, so the file name of the rows follows it."
            ),
            covers=["K4", "K44", "K7", "K8"],
            rows=38,
            continuous=True,
            streams={2: list(range(20)) + list(range(23, 50))},
            expect_files=3,
            expect_present=[(1, "frame_id_cross_delta"), (2, "frame_id_cross_delta"), (2, "timespread_alerts")],
        ),
        Trial(
            name="nan_spread_single_row_placeholder",
            description=(
                "NaN spread: the last file has one row and camera 0's entry is a placeholder, so the "
                "first timestamp stays NaN after interpolation and calculate_timespread_drift returns "
                "the int -1. The record's duration is 0.0."
            ),
            covers=["A.5"],
            rows=16,
            continuous=True,
            streams={0: list(range(15)) + [16, 17, 18]},
            expect_files=2,
            check=_check_spread_int_minus_one(1),
        ),
        Trial(
            name="negative_gap",
            description=(
                "Camera 2's frame id steps back by two: a frame_skip_event with a negative gap_size and "
                "recovered: false, frame_id_gaps += abs(gap), no placeholder; the cross delta is "
                "non-zero from then on."
            ),
            covers=["A.1", "K7"],
            rows=8,
            streams={2: [0, 1, 2, 3, 2, 3, 4, 5, 6, 7]},
            expect_present=[(0, "frame_id_cross_delta")],
            check=lambda r: _require(
                _docs(r)[0]["frame_skip_events"][0]["gap_size"] == -2
                and _docs(r)[0]["frame_skip_events"][0]["recovered"] is False,
                "expected one negative, unrecovered gap",
            ),
        ),
        # ---- config: no-config, salt, exclusion, meta_info -----------------------------
        Trial(
            name="no_config_d1",
            description=(
                "No config file: camera_config_hash null, camera_info = list of serials, meta_info "
                '"No Config", no chunk keys.'
            ),
            covers=["A.2"],
            rows=5,
            config=False,
            check=lambda r: _require(
                _docs(r)[0]["camera_config_hash"] is None
                and _docs(r)[0]["meta_info"] == "No Config"
                and isinstance(_docs(r)[0]["camera_info"], list),
                "not a no-config sidecar",
            ),
        ),
        Trial(
            name="no_config_d0",
            description="No config file at diagnostics level 0.",
            covers=["A.2"],
            rows=5,
            config=False,
            level=0,
            expect_absent=_all_keys(0, LEVEL1_START + ["system_snapshots"]),
        ),
        Trial(
            name="salt_empty",
            seed="salt",
            description="Reference for salt_set: the same config with an empty config_hash_salt.",
            covers=["A.1"],
            rows=4,
            n_cams=4,
        ),
        Trial(
            name="salt_set",
            seed="salt",
            description=(
                "The config of salt_empty after 'Camera moved' (config_hash_salt set): only "
                "camera_config_hash differs."
            ),
            covers=["A.1"],
            rows=4,
            n_cams=4,
            salt="9f3c1a7be2d40586",
        ),
        Trial(
            name="excluded_serial",
            description=(
                "The config of salt_empty with one camera excluded by the operator: camera_info and "
                "serials have three cameras and the hash is that of the reduced config."
            ),
            covers=["A.1"],
            rows=4,
            n_cams=3,
            excluded=(1,),
        ),
        Trial(
            name="meta_non_ascii",
            description=(
                "Non-ASCII meta_info and camera_info (BMP and astral characters, quotes, backslashes, "
                "control characters, DEL): json.dump escapes with ensure_ascii."
            ),
            covers=["A.1"],
            rows=4,
            meta={
                "system": "Laboratoire d'analyse — Zürich",
                "location": "東京 リハビリ室 №3",
                "operator": "Zoë \"Zed\" O'Néill \\ ΔT",
                "note": "tab\there, newline\nthere, bell\x07, del\x7f, emoji 🎥🦿, nbsp end",
                "ключ": ["µs", "½", "퟿"],
            },
            camera_info={s: {"lens_info": "F1.4/6mm", "position": f"Wand {n} – süd"} for n, s in enumerate(SERIALS[:3])},
        ),
        Trial(
            name="meta_special_values",
            description=(
                "meta_info value types a YAML can hold: floats (incl. exponents, -0.0, NaN and "
                "infinities, written as NaN/Infinity/-Infinity), big integers, booleans, null, nested "
                "lists and dicts, an empty dict and list."
            ),
            covers=["A.1"],
            rows=4,
            level=0,
            meta={
                "floats": [1.5, 0.1, 1e-7, 1e22, 1e16, 123456789012345680.0, -0.0, 5e-324, 1.7976931348623157e308],
                "specials": [float("nan"), float("inf"), float("-inf")],
                "ints": [0, -1, 2**53 + 1, 2**63, -(2**70)],
                "flags": {"calibrated": True, "archived": False, "reviewer": None},
                "nested": {"a": {"b": {"c": [1, [2, [3, {}]], []]}}},
                "empty": {},
            },
        ),
        Trial(
            name="meta_scalar_string",
            description="meta-info that is a plain string instead of a mapping.",
            covers=["A.1"],
            rows=3,
            level=0,
            meta="bench test, no rig",
        ),
        # ---- spread, PTP jumps, alerts, timeouts ---------------------------------------
        Trial(
            name="spread_aligned_exact",
            description="Identical timestamps on all cameras: the spread is exactly 0.0 (PTP-epoch scale).",
            covers=["A.5"],
            rows=6,
            aligned=True,
            ts_base=TS_BASE_PTP,
            check=lambda r: _require(float(r.records[0]["timestamp_spread"]) == 0.0, "spread should be 0.0"),
        ),
        Trial(
            name="ptp_jump_forward_backward",
            description=(
                "Camera 1's clock jumps forward by 0.5 s at one frame and back later: two "
                "ptp_jump_events (forward, backward; jump_ms rounded to 3 places), timespread_alerts "
                "with first/last frame and max_spread_ms, and a spread above 5 ms."
            ),
            covers=["A.1", "K7"],
            rows=10,
            ts_base=TS_BASE_PTP,
            ts_shift={(1, 3): 500_000_123, (1, 7): -500_000_123},
            expect_present=[(0, "timespread_alerts")],
            check=lambda r: _require(
                [e["direction"] for e in _docs(r)[0]["ptp_jump_events"]] == ["forward", "backward"],
                "expected a forward and a backward jump",
            ),
        ),
        Trial(
            name="ptp_jump_segment_relative",
            description=(
                "K7: a PTP jump in the second file is reported with the segment-relative frame_idx, "
                "and the jump check is skipped on each file's first row (a jump exactly at a rollover "
                "is not reported). The rollover file shows the cumulative list at that time (K8)."
            ),
            covers=["K7", "K8"],
            rows=36,
            continuous=True,
            ts_shift={(0, 15): 400_000_000, (2, 20): 400_000_000, (2, 21): -400_000_000},
            expect_files=3,
        ),
        Trial(
            name="diag_timeouts_and_alerts",
            description=(
                "Level 1 with sync_timeout_events (one with a system_snapshot, one without; elapsed_s "
                "rounded to 2 places) and three SystemMonitor snapshots with disk deltas."
            ),
            covers=["A.1"],
            rows=8,
            waits={2: (61, [1]), 6: (104, [0, 2])},
            timeouts={2: [(5.07349, False)], 6: [(5.00501, True), (5.1, True)]},
            snapshots=default_snapshots(3, disk=True),
            expect_present=[(0, "sync_timeout_events"), (0, "system_snapshots")],
        ),
        Trial(
            name="diag_no_monitor",
            description=(
                "Level 1 but no SystemMonitor was started (no interface found): no system_snapshots; "
                "the timeout event has no system_snapshot."
            ),
            covers=["A.1", "K13"],
            rows=6,
            monitor=False,
            waits={1: (55, [2])},
            timeouts={1: [(5.5, False)]},
            expect_absent=[(0, "system_snapshots")],
            expect_present=[(0, "sync_timeout_events")],
        ),
        Trial(
            name="diag_unreadable_cameras",
            description=(
                "Cameras whose nodes could not be read: one serial missing from ptp_offset_start, "
                "another from ptp_offset_end, one without temperatures, one with empty stream stats, "
                "one with both stream counters (K14 normally leaves only TransferQueueOverflowCount), "
                "and a snapshot without nic statistics."
            ),
            covers=["A.1", "K14"],
            rows=5,
            n_cams=4,
            ptp_start={0: None, 2: 1200},
            ptp_end={1: None, 3: -96},
            temp_unreadable={2},
            stream_stats={1: None, 3: {"StreamDroppedFrameCount": 2, "TransferQueueOverflowCount": 5}},
            snapshots=default_snapshots(2, nic=False),
        ),
        Trial(
            name="diag_error_counters",
            description=(
                "The four non-gap counters of camera_error_summary: incomplete frames, exceptions, "
                "None images and bad frames (a bad frame still advances the gap rule)."
            ),
            covers=["A.1"],
            rows=6,
            streams={
                0: [0, "incomplete", "incomplete", 1, 2, 3, 4, 5, 6],
                1: [0, 1, "exception", 2, "none", 3, 4, 5, 6],
                2: [0, 1, 2, "bad:3", 4, 5, 6, 7, 8],
            },
        ),
        # ---- shapes ---------------------------------------------------------------------
        Trial(
            name="one_camera",
            description="A single camera: one column; the spread is 0.0.",
            covers=["A.1"],
            rows=5,
            n_cams=1,
        ),
        Trial(
            name="single_row",
            description="One row in the file: duration 0.0.",
            covers=["A.5"],
            rows=1,
            check=lambda r: _require(r.records[0]["duration"] == 0.0, "duration should be 0.0"),
        ),
        Trial(
            name="twelve_cameras_chunk_serial",
            description="The production shape: 12 cameras, chunk data and serial on, level 1, 30 rows.",
            covers=["A.1"],
            rows=30,
            n_cams=12,
            chunk=True,
            serial=True,
            waits={0: (2, list(range(12)))},
        ),
        # ---- K8: live state, late writer ------------------------------------------------
        Trial(
            name="rollover_live_cumulative",
            description=(
                "K8, writer in step with the aligner: each rollover file serializes the live "
                "camera_error_summary and frame_skip_events as they are when the next file's first row "
                "arrives (cumulative, K7 cumulative frame_idx), without teardown keys."
            ),
            covers=["K8", "K7"],
            rows=38,
            continuous=True,
            streams={0: list(range(5)) + list(range(6, 50)), 1: list(range(20)) + list(range(21, 50))},
            expect_files=3,
            expect_absent=_all_keys(0, TEARDOWN_KEYS) + _all_keys(1, TEARDOWN_KEYS),
            check=lambda r: _require(
                [len(d["frame_skip_events"]) for d in _docs(r)] == [1, 2, 2]
                and [x["frame_skip_count"] for x in r.records] == [1, 2, 2],
                "expected cumulative skip counts 1, 2, 2",
            ),
        ),
        Trial(
            name="rollover_writer_lag",
            description=(
                "K8, writer 12 rows behind: the first rollover file already lists a skip that happened "
                "in the second segment, and its counters are ahead of its rows."
            ),
            covers=["K8"],
            rows=38,
            continuous=True,
            writer_lag=12,
            streams={1: list(range(22)) + list(range(23, 50))},
            expect_files=3,
            check=lambda r: _require(
                [len(d["frame_skip_events"]) for d in _docs(r)] == [1, 1, 1],
                "the lagging writer should see the skip in every file",
            ),
        ),
        Trial(
            name="late_writer_all_files",
            description=(
                "K8 late writer: the whole backlog is written after teardown, so both rollover files "
                "carry every teardown key (stream stats, *_end, snapshots, alerts, timeouts) and the "
                "final counters."
            ),
            covers=["K8"],
            rows=37,
            continuous=True,
            late_from=0,
            recovery=False,
            streams={2: list(range(34)) + list(range(35, 50))},
            waits={20: (70, [0])},
            timeouts={20: [(5.31, True)]},
            expect_files=3,
            expect_present=[(f, k) for f in range(3) for k in TEARDOWN_KEYS],
        ),
        Trial(
            name="late_writer_second_rollover",
            description=(
                "K8 late writer: the first rollover is written during the trial, the second after "
                "teardown; only the second rollover file and the final file carry the teardown keys."
            ),
            covers=["K8"],
            rows=37,
            continuous=True,
            late_from=20,
            expect_files=3,
            expect_absent=_all_keys(0, TEARDOWN_KEYS),
            expect_present=_all_keys(1, ["camera_stream_stats", "ptp_offset_end", "system_snapshots"]),
        ),
        Trial(
            name="late_writer_partial_teardown",
            description=(
                "K8 late writer caught mid-teardown: at the first rollover only camera_stream_stats and "
                "ptp_offset_end are attached; the rest appears before the second rollover."
            ),
            covers=["K8"],
            rows=37,
            continuous=True,
            late_from=10,
            late_ops=2,
            late_rest_from=20,
            expect_files=3,
            expect_present=_all_keys(0, ["camera_stream_stats", "ptp_offset_end"])
            + _all_keys(1, ["camera_temperature_end", "system_snapshots"]),
            expect_absent=_all_keys(0, ["camera_temperature_end", "system_snapshots"]),
        ),
        Trial(
            name="late_writer_d0",
            description="K8 late writer at diagnostics level 0: camera_stream_stats is the only late key.",
            covers=["K8"],
            rows=22,
            continuous=True,
            level=0,
            late_from=3,
            expect_files=2,
            expect_present=[(0, "camera_stream_stats")],
            expect_absent=_all_keys(0, ["ptp_offset_end", "system_snapshots"]),
        ),
        Trial(
            name="record_count_after_dump",
            description=(
                "The record's frame_skip_count is a second, later read of the live list: a skip lands "
                "between the rollover file's json.dump and the record, so the record counts one more "
                "event than the file lists."
            ),
            covers=["K8", "A.5"],
            rows=37,
            continuous=True,
            streams={0: list(range(4)) + list(range(5, 50)), 2: list(range(18)) + list(range(19, 50))},
            after_dump_rows={0: 22},
            expect_files=3,
            check=lambda r: _require(
                len(_docs(r)[0]["frame_skip_events"]) == 1 and r.records[0]["frame_skip_count"] == 2,
                "the first record should count one more skip than its file",
            ),
        ),
        RawCase(
            name="zero_rows_raises",
            description="K37",
            covers=["K37", "DV1"],
            document=_raw_zero_rows,
            expect_exception="UnboundLocalError",
        ),
    ]
    return cases


def all_cases() -> list[Any]:
    cases = grid_cases() + targeted_cases()
    names = [c.name for c in cases]
    if len(set(names)) != len(names):
        raise GenError("duplicate case names")
    return cases


def cross_checks(results: dict[str, RunResult]) -> None:
    """Relations between cases that the matrix relies on."""

    def doc(name: str) -> dict:
        return json.loads(results[name].files[0][1])

    plain, salted, excluded = doc("salt_empty"), doc("salt_set"), doc("excluded_serial")
    differing = [k for k in plain if plain[k] != salted[k]]
    _require(differing == ["camera_config_hash"], f"salt changed more than the hash: {differing}")
    _require(excluded["camera_config_hash"] != plain["camera_config_hash"], "exclusion did not change the hash")
    _require(len(excluded["serials"]) == 3 and len(excluded["camera_info"]) == 3, "exclusion did not drop a camera")
    late = [json.loads(d) for _, d in results["late_writer_all_files"].files]
    _require(
        late[0]["camera_error_summary"] == late[2]["camera_error_summary"],
        "a fully late writer sees the final counters in every file",
    )


# --------------------------------------------------------------------------------------
# Writing the fixtures
# --------------------------------------------------------------------------------------


def library_versions() -> dict:
    import numpy  # noqa: PLC0415
    import pandas  # noqa: PLC0415
    import yaml  # noqa: PLC0415

    return {
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "pyyaml": yaml.__version__,
        "json_c_speedups": bool(getattr(json.encoder, "c_make_encoder", None)),
    }


def generate(oracle: Oracle, out_dir: Path, only: list[str] | None = None) -> dict:
    """Run every case and write ``out_dir/cases/<name>/…`` and ``out_dir/MANIFEST.json``."""
    cases = all_cases()
    if only:
        unknown = sorted(set(only) - {c.name for c in cases})
        if unknown:
            raise GenError(f"unknown case(s): {unknown}")
        cases = [c for c in cases if c.name in only]
    cases_dir = out_dir / "cases"
    if cases_dir.exists():
        shutil.rmtree(cases_dir)
    cases_dir.mkdir(parents=True)
    results: dict[str, RunResult] = {}
    manifest_cases = []
    for spec in cases:
        case = spec.build(oracle)
        case_text = dump_document(case, one_per_line=("events",))
        case = json.loads(case_text)  # run exactly what is stored
        with tempfile.TemporaryDirectory(prefix="mct-sidecar-") as work:
            result = run_case(oracle, case, Path(work))
        spec.verify(result)
        expected = build_expected(case, result)
        case_dir = cases_dir / spec.name
        (case_dir / "files").mkdir(parents=True)
        (case_dir / "case.json").write_text(case_text, encoding="ascii", newline="\n")
        for name, data in result.files:
            (case_dir / "files" / f"{name}.json").write_bytes(data)
        (case_dir / "expected.json").write_text(
            dump_document(expected, one_per_line=("files", "records")), encoding="ascii", newline="\n"
        )
        (case_dir / "stdout.txt").write_bytes(result.stdout.encode("utf-8"))
        results[spec.name] = result
        manifest_cases.append(
            {
                "name": spec.name,
                "covers": case["covers"],
                "aligner_reachable": case.get("aligner_reachable", True),
                "outcome": result.outcome if result.exception is None else f"raises {result.exception}",
                "files": len(result.files),
                "case_sha256": sha256_bytes(case_text.encode("ascii")),
                "file_sha256": {name: sha256_bytes(data) for name, data in result.files},
            }
        )
    if not only:
        cross_checks(results)

    writer_source = _writer_source(oracle)
    scope_path = FIXTURES_DIR / CORPUS_SCOPE_NAME
    manifest = {
        "schema": "mct-fixtures-manifest",
        "fixture_set": "sidecar (B2)",
        "equivalence_level": "E0",
        "generator": "rust_acquisition/oracle/gen_sidecar.py",
        "arguments": [] if not only else ["--only", *only],
        "generator_sha256": sha256_file(Path(__file__).resolve()),
        "format": {"case_schema": CASE_SCHEMA, "expected_schema": EXPECTED_SCHEMA, "version": FORMAT_VERSION},
        "oracle": {
            "tree": "O = base commit + D2 fix (first-segment-dropped-frame) + D13 fix (stale-stop-latch), plan 2.1",
            "base_commit": ORACLE_BASE_COMMIT,
            "fix_branches": list(ORACLE_FIX_BRANCHES),
            "fix_commits": oracle.provenance.get("fix_commits"),
            "patch_sha256sums": oracle.provenance.get("patch_sha256sums"),
            "pin": "rust_acquisition/fixtures/trace_schema.json x-oracle.o_sha256",
        },
        "sources": {
            f"O:{FRA_RELPATH}": oracle.sha256,
            "O:write_metadata_queue (function source)": sha256_bytes(writer_source.encode("utf-8")),
        },
        "library_versions": library_versions(),
        "provisional": {
            "D11": (
                "The production acquisition image's pip freeze was not provided. The sidecar bytes "
                "depend only on the standard-library json module; the records' timestamp_spread bits "
                "also depend on numpy/pandas, so those values are provisional until regenerated with "
                "the production versions."
            )
        },
        "quirk_decisions": {
            "D2/K1": "fixed in O; does not touch the JSON writer",
            "D13/K31": "fixed in O; does not touch the JSON writer",
            "K8": "live config_metadata replicated; the late-writer cases script it",
            "K37/DV1": "zero_rows_raises records Python's UnboundLocalError; Rust writes no sidecar (DV1)",
            "K41/DV23": "records queue is unbounded here; the 1001-record block is a hang class, not a B2 case",
            "first_bad_frame": "dead code, never emitted, no case",
        },
        "matrix": {
            "grid": "chunk x serial x diagnostics level (0, 1) x 1/2/3 files: grid_*",
            "compaction": "compaction_*, empty_diag_lists_* (empty lists)",
            "placeholders": "placeholder_*, nan_spread_single_row_placeholder",
            "no_config": "no_config_d0, no_config_d1",
            "salt": "salt_empty, salt_set, excluded_serial",
            "non_ascii_meta_info": "meta_non_ascii, meta_special_values, meta_scalar_string",
            "nan_spread": "nan_spread_single_row_placeholder",
            "negative_gap": "negative_gap",
            "late_writer_rollover": "rollover_*, late_writer_*, record_count_after_dump",
        },
        "cases": manifest_cases,
        "corpus": json.loads(scope_path.read_text()) if scope_path.is_file() else None,
    }
    (out_dir / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=True) + "\n", encoding="ascii", newline="\n"
    )
    return manifest


def _writer_source(oracle: Oracle) -> str:
    import inspect  # noqa: PLC0415

    return inspect.getsource(oracle.module.write_metadata_queue)


def tree_digest(root: Path, subpaths: tuple[str, ...] = ("cases", "MANIFEST.json")) -> dict[str, str]:
    out = {}
    for sub in subpaths:
        p = root / sub
        if p.is_file():
            out[sub] = sha256_file(p)
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file():
                    out[str(f.relative_to(root))] = sha256_file(f)
    return out


def check(oracle: Oracle) -> int:
    """Regenerate twice into temporary directories and compare with each other and with the
    committed fixtures, byte for byte."""
    with tempfile.TemporaryDirectory(prefix="mct-sidecar-check-") as a, tempfile.TemporaryDirectory(
        prefix="mct-sidecar-check-"
    ) as b:
        generate(oracle, Path(a))
        generate(oracle, Path(b))
        first, second, committed = tree_digest(Path(a)), tree_digest(Path(b)), tree_digest(FIXTURES_DIR)
    status = 0
    if first != second:
        print("FAIL: two generator runs differ:", sorted(k for k in first if first[k] != second.get(k))[:10])
        status = 1
    differing = sorted(set(first) ^ set(committed)) + sorted(
        k for k in first if k in committed and first[k] != committed[k]
    )
    if differing:
        print(f"FAIL: {len(differing)} committed fixture file(s) differ from a fresh run:", differing[:10])
        status = 1
    if status == 0:
        print(f"OK: {len(first)} files, two runs byte-identical and equal to {FIXTURES_DIR}")
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--oracle-tree", help="checkout of the oracle tree O (default: materialise from git)")
    parser.add_argument("--out", default=str(FIXTURES_DIR), help="fixture directory to write")
    parser.add_argument("--check", action="store_true", help="regenerate twice and compare with the fixtures")
    parser.add_argument("--list", action="store_true", help="print the case names and exit")
    parser.add_argument("--only", nargs="+", metavar="CASE", help="generate only these cases (debugging; "
                        "requires --out outside the fixture directory)")
    args = parser.parse_args(argv)
    if args.list:
        for spec in all_cases():
            print(spec.name)
        return 0
    if args.only and Path(args.out).resolve() == FIXTURES_DIR.resolve():
        parser.error("--only would leave a partial fixture set; give another --out")
    oracle = load_oracle(args.oracle_tree)
    try:
        if args.check:
            return check(oracle)
        manifest = generate(oracle, Path(args.out), args.only)
        n_files = sum(c["files"] for c in manifest["cases"])
        print(f"wrote {len(manifest['cases'])} cases ({n_files} sidecar files) to {args.out}")
        return 0
    finally:
        oracle.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except GenError as e:
        print(f"gen_sidecar: {e}", file=sys.stderr)
        sys.exit(2)
