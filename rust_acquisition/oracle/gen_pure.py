#!/usr/bin/env python3
"""B1 golden fixtures: pure functions of the Python acquisition oracle (plan §8 L-B, WP03).

Runs the *unmodified* pure functions of the oracle tree O (plan §2.1: commit
``4e91529`` plus the two upstream fixes) and of the Python standard library /
pandas / Starlette they rely on, and writes their inputs and outputs to
``rust_acquisition/fixtures/pure/``. The Rust crates (``pycompat``,
``acquisition-core``, ``sysmon``) are tested against these files at E0
(byte/bit-exact), with no Python needed at ``cargo test`` time.

Sets (see ``fixtures/pure/README.md`` for the file formats):

* ``hash``            ``FlirRecorder.get_config_hash`` over every camera config YAML
                      x 4 salts x exclusion subsets (K16), plus the PyYAML parse.
* ``pyjson``          10,000 value trees dumped with ``json.dump`` (sidecar profile),
                      ``json.dumps(sort_keys=True)`` (hash pre-image profile) and the
                      Starlette REST / WebSocket profiles (compact).
* ``pyround``         50,000 ``round(x)`` / ``round(x, n)`` cases.
* ``timespread``      ``calculate_timespread_drift``: explicit edge cases and 100,000
                      property cases from a small integer-only generator.
* ``update_filename`` rollover names (K9/K10/K11), incl. ties and calendar rollovers.
* ``serial_decode``   ``process_serial_data``.
* ``classify``        ``classify_spinnaker_error``.
* ``sysmon``          ``system_monitor`` on declarative sysfs/procfs trees.
* ``system_info``     ``get_system_info`` with a scripted ``platform`` and ``/proc/cpuinfo``.

Usage (from anywhere; the guards of plan §9.0 are loaded first, always)::

    python3 rust_acquisition/oracle/gen_pure.py            # (re)generate in place
    python3 rust_acquisition/oracle/gen_pure.py --check    # regenerate to a temp dir, compare

``--check`` exits 0 only if regeneration is a byte-identical no-op.

The generator is single-threaded in effect: the 100,000 pandas cases are computed
in worker processes, but every case depends only on its index, so the output does
not depend on the number of jobs. No random source other than the SplitMix64
generator defined here is used, and nothing time- or host-dependent is written.

No hardware and no DataJoint: ``PySpin`` is an inert stub (none of the functions
exercised here touch it), and nothing under ``multi_camera.datajoint`` or
``pose_pipeline`` is imported.
"""

from __future__ import annotations

import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# The guards must be the first project import (plan §9.0).
import rust_acquisition.oracle.guards as guards  # noqa: E402

import argparse  # noqa: E402
import asyncio  # noqa: E402
import contextlib  # noqa: E402
import copy  # noqa: E402
import errno  # noqa: E402
import filecmp  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import inspect  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import locale  # noqa: E402
import math  # noqa: E402
import multiprocessing  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import struct  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import types  # noqa: E402
import warnings  # noqa: E402

GENERATOR_REL = "rust_acquisition/oracle/gen_pure.py"
DEFAULT_OUT = os.path.join(REPO_ROOT, "rust_acquisition", "fixtures", "pure")
DEFAULT_CONFIGS = "/configs"
PATCH_DIR = os.path.join(REPO_ROOT, "rust_acquisition", "oracle", "patches")

# --- the oracle tree O (plan §2.1) ---------------------------------------------------
ORACLE_BASE_COMMIT = "4e915291d884c1b8752725721feb5a589822b4c3"
ORACLE_FIXES = (
    # (patch file prefix under oracle/patches/, local fix branch, plan quirk)
    ("0001", "fix/first-segment-dropped-frame", "K1"),
    ("0002", "fix/stale-stop-latch", "K31"),
)
FRA_REL = "multi_camera/acquisition/flir_recording_api.py"
SM_REL = "multi_camera/acquisition/diagnostics/system_monitor.py"

# --- sizes (acceptance: plan §11 WP03) -------------------------------------------------
N_PYJSON_TREES = 10_000
N_PYROUND = 50_000
N_TIMESPREAD_PROPERTY = 100_000
TIMESPREAD_BLOCK = 1_000
TIMESPREAD_EXPLICIT_PREFIX = 200
SHARD_BYTES = 3_500_000  # fixture files stay well under the 5 MB pre-commit limit

# --- seeds -----------------------------------------------------------------------------
SEED_PYJSON = 0x4D43545F4A534F4E  # "MCT_JSON"
SEED_PYROUND = 0x4D43545F524F554E  # "MCT_ROUN"
SEED_TIMESPREAD = 0x4D43545F54535F31  # "MCT_TS_1"
SEED_HASH = 0x4D43545F48415348  # "MCT_HASH"
SEED_SERIAL = 0x4D43545F53455231  # "MCT_SER1"
SEED_CPU = 0x4D43545F43505531  # "MCT_CPU1"

HASH_SALTS = ("", "0f1e2d3c4b5a6978", "00000000deadbeef", "s\u00e5lt \u2713 \u65e5\u672c")

MASK64 = (1 << 64) - 1


class GenError(RuntimeError):
    """The generator cannot produce trustworthy fixtures (bad oracle, self-check failure)."""


# ======================================================================================
# Deterministic random source
# ======================================================================================


def mix64(x: int) -> int:
    """The SplitMix64 output function (finalizer) applied to ``x``."""
    z = x & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


class SplitMix64:
    """SplitMix64 (Steele, Lea, Flood 2014). Integer-only, trivially portable to Rust.

    ``next()`` adds the golden gamma to the state and returns ``mix64(state)``.
    ``below(n)`` is ``next() % n`` (the small modulo bias is irrelevant here, and the
    definition must stay this simple because Rust re-implements it for the
    timespread property cases).
    """

    GAMMA = 0x9E3779B97F4A7C15

    def __init__(self, seed: int):
        self.state = seed & MASK64

    def next(self) -> int:
        self.state = (self.state + self.GAMMA) & MASK64
        return mix64(self.state)

    def below(self, n: int) -> int:
        return self.next() % n

    def chance(self, num: int, den: int) -> bool:
        return self.below(den) < num

    def pick(self, seq):
        return seq[self.below(len(seq))]

    def span(self, lo: int, hi: int) -> int:
        """Uniform integer in ``[lo, hi]``."""
        return lo + self.below(hi - lo + 1)


# ======================================================================================
# Lossless value encoding used inside fixture files ("typed value", README §2)
# ======================================================================================


def f64_bits(x: float) -> str:
    return "%016x" % struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def bits_f64(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", bits & MASK64))[0]


def has_surrogate(s: str) -> bool:
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in s)


def tv(value):
    """Encode a Python value so that type, bits and order survive a JSON round trip.

    ``None``/``bool`` -> JSON null/bool; ``int`` -> ``{"i": "<decimal>"}``; ``float`` ->
    ``{"f": "<16 hex digits, IEEE-754 bits>"}``; ``str`` -> a JSON string, or
    ``{"u": [code points]}`` if it contains a lone surrogate; ``list``/``tuple`` -> a
    JSON array; ``dict`` -> ``{"d": [[key, value], ...]}`` in insertion order.
    """
    if value is None or value is True or value is False:
        return value
    if isinstance(value, bool):  # numpy.bool_ is not a bool; keep this explicit
        return bool(value)
    if isinstance(value, int):
        return {"i": str(int(value))}
    if isinstance(value, float):
        return {"f": f64_bits(value)}
    if isinstance(value, str):
        return {"u": [ord(ch) for ch in value]} if has_surrogate(value) else value
    if isinstance(value, (list, tuple)):
        return [tv(v) for v in value]
    if isinstance(value, dict):
        return {"d": [[tv(k), tv(v)] for k, v in value.items()]}
    raise GenError(f"cannot encode a {type(value).__name__} as a typed value")


def _check_plain(obj, where: str) -> None:
    """Fixture JSON must be readable by strict parsers: no lone surrogates, no NaN."""
    if isinstance(obj, str):
        if has_surrogate(obj):
            raise GenError(f"lone surrogate in a fixture string ({where})")
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise GenError(f"non-finite float in fixture JSON ({where})")
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _check_plain(v, where)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_plain(k, where)
            _check_plain(v, where)


def json_line(obj, where: str = "?") -> str:
    _check_plain(obj, where)
    return json.dumps(obj, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def err_name(exc: BaseException) -> dict:
    return {"err": type(exc).__name__}


# ======================================================================================
# Output staging
# ======================================================================================


class Staging:
    """Collects the generated files in a temp dir; knows nothing about their content."""

    def __init__(self, root: str):
        self.root = root
        self.files: list[str] = []

    def write_bytes(self, rel: str, data: bytes) -> None:
        path = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path):
            raise GenError(f"fixture file written twice: {rel}")
        with open(path, "wb") as fh:
            fh.write(data)
        self.files.append(rel)

    def write_text(self, rel: str, text: str) -> None:
        self.write_bytes(rel, text.encode("ascii"))

    def write_jsonl(self, rel: str, rows) -> int:
        lines = [json_line(row, rel) for row in rows]
        self.write_text(rel, "".join(line + "\n" for line in lines))
        return len(lines)

    def write_jsonl_sharded(self, stem: str, rows) -> list[str]:
        """Write ``<stem>_<k>.jsonl`` shards of at most ``SHARD_BYTES`` each."""
        names, chunk, size = [], [], 0

        def flush():
            nonlocal chunk, size
            if chunk:
                name = "%s_%02d.jsonl" % (stem, len(names))
                self.write_text(name, "".join(chunk))
                names.append(name)
                chunk, size = [], 0

        for row in rows:
            line = json_line(row, stem) + "\n"
            if size + len(line) > SHARD_BYTES:
                flush()
            chunk.append(line)
            size += len(line)
        flush()
        return names


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ======================================================================================
# The oracle tree O
# ======================================================================================


def _git(*args: str) -> bytes:
    """Read-only git plumbing in the main repository (never changes refs or the tree)."""
    cmd = ["git", "-C", REPO_ROOT, "-c", "core.quotepath=true", *args]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise GenError(f"{' '.join(cmd)} failed: {proc.stderr.decode(errors='replace').strip()}")
    return proc.stdout


def _find_patch_files() -> "list[str] | None":
    """WP02's exported patches (``oracle/patches/0001-*.patch``, ``0002-*.patch``), if present."""
    if not os.path.isdir(PATCH_DIR):
        return None
    found = []
    for prefix, _branch, _quirk in ORACLE_FIXES:
        names = sorted(n for n in os.listdir(PATCH_DIR) if n.startswith(prefix) and n.endswith(".patch"))
        if len(names) != 1:
            return None
        found.append(os.path.join(PATCH_DIR, names[0]))
    return found


def _verify_patch_sums(paths: "list[str]") -> None:
    sums_path = os.path.join(PATCH_DIR, "SHA256SUMS")
    if not os.path.exists(sums_path):
        return
    wanted = {}
    with open(sums_path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 2:
                wanted[parts[1].lstrip("*")] = parts[0]
    for path in paths:
        name = os.path.basename(path)
        if name in wanted and wanted[name] != sha256_file(path):
            raise GenError(f"{name} does not match oracle/patches/SHA256SUMS; refusing to build O")


def _verify_tree_sums(sources: "dict[str, str]") -> None:
    """Cross-check O's files against ``oracle/patches/TREE_SHA256SUMS`` (WP02), when present."""
    sums_path = os.path.join(PATCH_DIR, "TREE_SHA256SUMS")
    if not os.path.exists(sums_path):
        return
    with open(sums_path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 2 and parts[1] in sources and parts[0] != sources[parts[1]]:
                raise GenError(f"{parts[1]} of this O differs from oracle/patches/TREE_SHA256SUMS; refusing to use it")


def materialise_oracle(workdir: str) -> dict:
    """Build the two exercised source files of O under ``workdir`` and describe O.

    O = ``ORACLE_BASE_COMMIT`` + the K1 fix + the K31 fix (plan §2.1). The base files
    come from git objects (``git show``), never from the working tree. The fixes come
    from WP02's exported patches when they exist, otherwise from the local fix
    branches (``git diff base..branch``). Refuses to continue if a patch does not
    apply. Nothing is written inside the repository.
    """
    tree = os.path.join(workdir, "O")
    for rel in (FRA_REL, SM_REL):
        path = os.path.join(tree, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(_git("show", f"{ORACLE_BASE_COMMIT}:{rel}"))
    base_hashes = {rel: sha256_file(os.path.join(tree, rel)) for rel in (FRA_REL, SM_REL)}

    patch_files = _find_patch_files()
    patches = []
    if patch_files is not None:
        _verify_patch_sums(patch_files)
        for (prefix, _branch, quirk), path in zip(ORACLE_FIXES, patch_files):
            with open(path, "rb") as fh:
                data = fh.read()
            patches.append(
                {
                    "id": prefix,
                    "fixes": quirk,
                    "source": "rust_acquisition/oracle/patches/" + os.path.basename(path),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "_data": data,
                }
            )
    else:
        for prefix, branch, quirk in ORACLE_FIXES:
            commit = _git("rev-parse", "--verify", f"{branch}^{{commit}}").decode().strip()
            merge_base = _git("merge-base", ORACLE_BASE_COMMIT, commit).decode().strip()
            if merge_base != ORACLE_BASE_COMMIT:
                raise GenError(f"{branch} is not based on {ORACLE_BASE_COMMIT[:7]}; refusing to build O")
            data = _git(
                "-c", "diff.algorithm=myers", "-c", "diff.noprefix=false", "-c", "diff.mnemonicprefix=false",
                "diff", "--no-color", "--no-ext-diff", "--no-renames", "--full-index", "-U3",
                ORACLE_BASE_COMMIT, commit, "--", "multi_camera", "tests",
            )  # fmt: skip
            patches.append(
                {
                    "id": prefix,
                    "fixes": quirk,
                    "source": f"git diff {ORACLE_BASE_COMMIT[:7]}..{branch} -- multi_camera tests",
                    "commit": commit,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "_data": data,
                }
            )

    for patch in patches:
        proc = subprocess.run(
            ["patch", "-p1", "--batch", "--forward", "--no-backup-if-mismatch", "-d", tree],
            input=patch.pop("_data"),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if proc.returncode != 0:
            raise GenError(
                f"patch {patch['id']} ({patch['source']}) does not apply to {ORACLE_BASE_COMMIT[:7]}; "
                f"refusing to build O:\n{proc.stdout.decode(errors='replace')}"
            )

    sources = {rel: sha256_file(os.path.join(tree, rel)) for rel in (FRA_REL, SM_REL)}
    if sources[FRA_REL] == base_hashes[FRA_REL]:
        raise GenError("the oracle fixes changed nothing in flir_recording_api.py; O was not built")
    _verify_tree_sums(sources)
    return {
        "tree": tree,
        "description": {
            "definition": "O = base_commit + patches, otherwise unmodified (plan 2.1)",
            "base_commit": ORACLE_BASE_COMMIT,
            "patches": patches,
            "sources": {rel: {"sha256": sources[rel], "sha256_at_base": base_hashes[rel]} for rel in (FRA_REL, SM_REL)},
        },
    }


def describe_external_oracle(tree: str) -> dict:
    """Describe an O tree built elsewhere (``--oracle-tree``, WP02's ``make_oracle_tree.sh``)."""
    for rel in (FRA_REL, SM_REL):
        if not os.path.isfile(os.path.join(tree, rel)):
            raise GenError(f"--oracle-tree: {rel} not found under {tree}")
    base = {rel: hashlib.sha256(_git("show", f"{ORACLE_BASE_COMMIT}:{rel}")).hexdigest() for rel in (FRA_REL, SM_REL)}
    sources = {rel: sha256_file(os.path.join(tree, rel)) for rel in (FRA_REL, SM_REL)}
    if sources[FRA_REL] == base[FRA_REL]:
        raise GenError("--oracle-tree holds the unpatched 4e91529 engine, which is never the oracle")
    _verify_tree_sums(sources)
    patches = []
    patch_files = _find_patch_files()
    if patch_files is None:
        raise GenError("--oracle-tree needs rust_acquisition/oracle/patches/ to record the patch hashes")
    _verify_patch_sums(patch_files)
    for (prefix, _branch, quirk), path in zip(ORACLE_FIXES, patch_files):
        patches.append(
            {
                "id": prefix,
                "fixes": quirk,
                "source": "rust_acquisition/oracle/patches/" + os.path.basename(path),
                "sha256": sha256_file(path),
            }
        )
    return {
        "tree": tree,
        "description": {
            "definition": "O = base_commit + patches, otherwise unmodified (plan 2.1)",
            "base_commit": ORACLE_BASE_COMMIT,
            "patches": patches,
            "sources": {rel: {"sha256": sources[rel], "sha256_at_base": base[rel]} for rel in (FRA_REL, SM_REL)},
        },
    }


class _InertPySpin(types.ModuleType):
    """Stand-in for ``PySpin`` so that the engine module can be *imported*.

    B1 exercises only functions that never reach PySpin. Any attribute resolves to
    an inert placeholder class; calling a placeholder raises, so an accidental use
    fails loudly instead of producing a golden from fake behaviour.
    """

    def __getattr__(self, name: str):
        if name.startswith("__"):
            raise AttributeError(name)

        def _refuse(*_args, **_kwargs):
            raise GenError(f"PySpin.{name} was used by a B1 generator; B1 must not touch PySpin")

        placeholder = type(name, (), {"__init__": _refuse})
        setattr(self, name, placeholder)
        return placeholder


def load_oracle(tree: str):
    """Import O's engine module and system monitor by file path (no package import)."""
    guards.install_fake_pyspin(_InertPySpin("PySpin"))
    modules = []
    for name, rel in (("mct_oracle_fra", FRA_REL), ("mct_oracle_sm", SM_REL)):
        spec = importlib.util.spec_from_file_location(name, os.path.join(tree, rel))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        modules.append(module)
    return modules[0], modules[1]


def source_sha(obj) -> str:
    return hashlib.sha256(inspect.getsource(obj).encode("utf-8")).hexdigest()


def require_snippet(module, lines: "list[str]", what: str) -> None:
    """Fail if ``lines`` (compared stripped, consecutively) are not in the module source.

    A few inputs are derived by logic that sits inline in a large engine method
    (e.g. the camera exclusion before hashing). The generator transcribes those
    lines and uses this check so the transcription cannot silently go stale.
    """
    source = [ln.strip() for ln in inspect.getsource(module).splitlines()]
    want = [ln.strip() for ln in lines]
    for start in range(len(source) - len(want) + 1):
        if source[start : start + len(want)] == want:
            return
    raise GenError(f"oracle source no longer contains the transcribed snippet for {what}")


def bare_recorder(fra, **attrs):
    """A ``FlirRecorder`` without ``__init__`` (which would open the Spinnaker system)."""
    recorder = fra.FlirRecorder.__new__(fra.FlirRecorder)
    for key, value in attrs.items():
        setattr(recorder, key, value)
    return recorder


# ======================================================================================
# Set: hash
# ======================================================================================

_EXCLUSION_SNIPPET = [
    "if self.excluded_serials:",
    'self.camera_config["camera-info"] = {',
    "k: v",
    'for k, v in self.camera_config["camera-info"].items()',
    "if str(k) not in self.excluded_serials",
    "}",
]


def apply_exclusion(camera_config, excluded_serials: "set[str]"):
    """Transcription of the exclusion step of ``configure_cameras`` (K16; see snippet check)."""
    if excluded_serials:
        camera_config["camera-info"] = {
            k: v for k, v in camera_config["camera-info"].items() if str(k) not in excluded_serials
        }
    return camera_config


def exclusion_subsets(cameras: "list[str]", rng: SplitMix64) -> "list[list[str]]":
    subsets = [[]]
    subsets += [[c] for c in cameras]
    if len(cameras) >= 2:
        subsets += [cameras[:2], cameras[-2:], cameras[1:], cameras[:-1]]
    subsets.append(list(cameras))
    subsets.append(["99999999"])
    if cameras:
        subsets.append([cameras[0], "99999999"])
    for _ in range(3):
        subsets.append([c for c in cameras if rng.chance(1, 2)])
    seen, out = set(), []
    for subset in subsets:
        key = tuple(sorted(subset))
        if key not in seen:
            seen.add(key)
            out.append(list(key))
    return out


def find_configs(configs_dir: str) -> "list[str]":
    rels = []
    for dirpath, dirnames, filenames in os.walk(configs_dir):
        dirnames.sort()
        for name in sorted(filenames):
            if name.endswith((".yaml", ".yml")):
                rels.append(os.path.relpath(os.path.join(dirpath, name), configs_dir).replace(os.sep, "/"))
    return sorted(rels)


def gen_hash(stage: Staging, fra, configs_dir: str) -> dict:
    import yaml

    require_snippet(fra, _EXCLUSION_SNIPPET, "camera exclusion before hashing (K16)")
    rels = find_configs(configs_dir)
    if not rels:
        raise GenError(f"no camera config YAMLs under {configs_dir}")
    rows, n_hashes, n_cases = [], 0, 0
    for index, rel in enumerate(rels):
        with open(os.path.join(configs_dir, rel), "rb") as fh:
            raw = fh.read()
        stage.write_bytes("hash/configs/" + rel, raw)
        row = {"config": rel, "yaml_sha256": hashlib.sha256(raw).hexdigest()}
        try:
            parsed = yaml.safe_load(raw)
        except Exception as exc:  # a config PyYAML rejects is a golden too
            row["load"] = err_name(exc)
            rows.append(row)
            continue
        row["value"] = tv(parsed)
        row["dump"] = json.dumps(parsed)
        cams = []
        if isinstance(parsed, dict) and isinstance(parsed.get("camera-info"), dict):
            cams = [str(k) for k in parsed["camera-info"]]
        row["cameras"] = cams
        rng = SplitMix64(mix64(SEED_HASH + index))
        cases = []
        for excluded in exclusion_subsets(cams, rng):
            case = {"excluded": excluded}
            try:
                config = apply_exclusion(yaml.safe_load(raw), set(excluded))
                preimage = json.dumps(config, sort_keys=True)
                hashes = []
                for salt in HASH_SALTS:
                    digest = bare_recorder(fra, _config_hash_salt=salt).get_config_hash(config)
                    text = preimage if not salt else f"{preimage}\nsalt={salt}"
                    if digest != hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]:
                        raise GenError(f"hash pre-image model is wrong for {rel}")
                    hashes.append([salt, digest])
                    n_hashes += 1
                case["preimage"] = preimage
                case["hashes"] = hashes
            except GenError:
                raise
            except Exception as exc:
                case["result"] = err_name(exc)
            cases.append(case)
            n_cases += 1
        row["cases"] = cases
        rows.append(row)
    stage.write_jsonl("hash/cases.jsonl", rows)
    return {
        "configs": len(rels),
        "salts": list(HASH_SALTS),
        "exclusion_cases": n_cases,
        "hashes": n_hashes,
        "functions": ["FlirRecorder.get_config_hash", "yaml.safe_load", "json.dumps(sort_keys=True)"],
        "depends_on": ["PyYAML", "libyaml", "cpython json"],
    }


# ======================================================================================
# Set: pyjson
# ======================================================================================

_WORDS = (
    "real_times", "timestamps", "frame_id", "serials", "camera_info", "meta_info", "system", "location",
    "lens_info", "count", "first_frame", "max_spread_ms", "nic", "cpu", "wall_clock", "a", "b", "key", "",
    "F1.4/6mm", "Cotton Lab", "No Config", "x86_64", "22343864", "1", "01", "-1", "1.0", "true", "null",
)  # fmt: skip
_ESCAPES = ('"', "\\", "/", "\b", "\f", "\n", "\r", "\t", "\x00", "\x01", "\x1f", "\x7f", " ", "'")
_NON_ASCII = (
    "\u00e9", "\u00fc", "\u00df", "\u0130", "\u03a9", "\u2028", "\u2029", "\u2713", "\u65e5\u672c\u8a9e",
    "\ufeff", "\uffff", "\U0001f600", "\U00010000", "\U0010ffff", "\u21b3", "\u00a0", "\u0080", "\u00ff",
)  # fmt: skip
_SURROGATES = ("\ud800", "\udbff", "\udc00", "\udc80", "\udcff", "\udfff", "\udc80\ud800", "\ud83d")
_FLOAT_EDGES = (
    0.0, -0.0, 1.0, -1.0, 0.1, 0.2, 0.30000000000000004, 1e16, 9999999999999998.0, 1e15, 123456789012345680.0,
    1e-05, 0.0001, 9.999999999999999e-05, 1e22, 1e21, 5e-324, 2.2250738585072014e-308, 1.7976931348623157e308,
    9007199254740992.0, 9007199254740993.0, 4503599627370496.5, 1.5, 2.5, 100.0, 29.08, 34.388583, 1e100,
    5.555555555555556e-05, 1765238400.123456, 0.001, 33.998847999999995, 1e-7, 123456.789, 1e23, 8.41e21,
)  # fmt: skip
_INT_EDGES = (
    0, 1, -1, 2, 10, 255, 15000, 30, 2**31 - 1, 2**31, -(2**31), 2**53, 2**53 + 1, 2**63 - 1, 2**63, -(2**63),
    2**64, 10**30, -(10**25), 1765238400000000000, 22343864, 34388583,
)  # fmt: skip
_SPECIAL_FLOATS = (float("nan"), float("inf"), float("-inf"))


def _gen_float(rng: SplitMix64, special_den: int) -> float:
    if special_den and rng.below(special_den) == 0:
        return rng.pick(_SPECIAL_FLOATS)
    kind = rng.below(6)
    if kind == 0:
        return rng.pick(_FLOAT_EDGES)
    if kind == 1:  # any finite bit pattern
        while True:
            bits = rng.next()
            if (bits >> 52) & 0x7FF != 0x7FF:
                return bits_f64(bits)
    if kind == 2:  # short decimals, e.g. 12.5, 0.003
        value = rng.below(10 ** rng.span(1, 9)) / 10 ** rng.span(0, 9)
        return -value if rng.chance(1, 4) else value
    if kind == 3:  # around the repr switch points 1e16 and 1e-4
        mant = rng.span(1, 99999)
        return float(mant) * 10.0 ** rng.span(-9, 20)
    if kind == 4:  # timestamps and spreads as the sidecar holds them
        return (1_700_000_000_000_000 + rng.below(10**14)) / 1e6
    return rng.span(-(10**6), 10**6) / 1000.0


def _gen_int(rng: SplitMix64) -> int:
    kind = rng.below(5)
    if kind == 0:
        return rng.pick(_INT_EDGES)
    if kind == 1:
        return rng.span(-1000, 1000)
    if kind == 2:
        return 1_700_000_000_000_000_000 + rng.below(10**17)
    if kind == 3:
        return rng.next() - (1 << 63)
    return rng.span(-(10**30), 10**30)


def _gen_str(rng: SplitMix64, surrogate_den: int) -> str:
    parts = []
    for _ in range(rng.below(4) + (1 if rng.chance(7, 8) else 0)):
        kind = rng.below(8)
        if kind <= 2:
            parts.append(rng.pick(_WORDS))
        elif kind == 3:
            parts.append(rng.pick(_ESCAPES))
        elif kind == 4:
            parts.append(rng.pick(_NON_ASCII))
        elif kind == 5:
            parts.append(chr(rng.span(0x20, 0x7E)))
        elif kind == 6:  # any scalar value that is not a surrogate
            cp = rng.below(0x110000)
            parts.append(chr(cp if not 0xD800 <= cp <= 0xDFFF else 0xFFFD))
        elif surrogate_den and rng.below(surrogate_den) == 0:
            parts.append(rng.pick(_SURROGATES))
        else:
            parts.append(chr(rng.below(0x20)))
    return "".join(parts)


def _gen_scalar(rng: SplitMix64, opts: dict):
    kind = rng.below(10)
    if kind <= 2:
        return _gen_float(rng, opts["special_den"])
    if kind <= 4:
        return _gen_int(rng)
    if kind <= 7:
        return _gen_str(rng, opts["surrogate_den"])
    return rng.pick((None, True, False))


def _gen_key(rng: SplitMix64, opts: dict):
    mode = opts["keys"]
    if mode == "str":
        return _gen_str(rng, opts["surrogate_den"]) if rng.chance(1, 3) else rng.pick(_WORDS)
    if mode == "int":
        return rng.span(20_000_000, 24_000_000) if rng.chance(1, 2) else _gen_int(rng)
    if mode == "mixed":
        return _gen_int(rng) if rng.chance(1, 2) else rng.pick(_WORDS)
    # "exotic": float, bool and None keys as json.dumps converts them
    kind = rng.below(5)
    if kind == 0:
        return rng.pick((True, False, None))
    if kind == 1:
        return _gen_float(rng, 0)
    if kind == 2:
        return rng.span(-3, 3)
    return rng.pick(_WORDS)


def _gen_tree(rng: SplitMix64, depth: int, opts: dict):
    if depth <= 0 or rng.chance(2, 5):
        return _gen_scalar(rng, opts)
    if rng.chance(1, 2):
        return [_gen_tree(rng, depth - 1, opts) for _ in range(rng.below(5))]
    out = {}
    for _ in range(rng.below(5)):
        out[_gen_key(rng, opts)] = _gen_tree(rng, depth - 1, opts)
    return out


def _sidecar_like(rng: SplitMix64) -> dict:
    """A miniature sidecar: the key families and value shapes of Appendix A."""
    n_cam, n_rows = rng.span(1, 3), rng.span(0, 3)
    base = 1_700_000_000_000_000_000 + rng.below(10**17)
    serials = [str(rng.span(20_000_000, 24_000_000)) for _ in range(n_cam)]
    doc = {
        "real_times": ["2026-12-09 12:%02d:%02d.%03d" % (rng.below(60), rng.below(60), rng.below(1000)) for _ in range(n_rows)],
        "timestamps": [[0 if rng.chance(1, 12) else base + r * 34_388_583 + rng.below(5000) for _ in range(n_cam)] for r in range(n_rows)],
        "frame_id": [[rng.below(100_000) for _ in range(n_cam)] for _ in range(n_rows)],
        "queue_depths": [[rng.below(4) for _ in range(n_cam)] for _ in range(n_rows)],
    }  # fmt: skip
    if rng.chance(1, 2):
        doc["chunk_serial_data"] = [[rng.below(1 << 35) if rng.chance(3, 4) else -1 for _ in range(n_cam)] for _ in range(n_rows)]
        doc["serial_msg"] = [[_gen_str(rng, 3) if rng.chance(1, 2) else [] for _ in range(n_cam)] for _ in range(n_rows)]  # fmt: skip
    doc["serials"] = serials
    doc["camera_config_hash"] = None if rng.chance(1, 5) else "%010x" % rng.below(16**10)
    if rng.chance(1, 5):
        doc["camera_info"] = serials
        doc["meta_info"] = "No Config"
    else:
        doc["camera_info"] = {int(s): {"lens_info": rng.pick(("F1.4/6mm", "F1.6/4.4-11mm", "F1.8/12mm"))} for s in serials}
        doc["meta_info"] = {"system": rng.pick(("JC-Compute02", "M\u00f6bile \u2713")), "location": _gen_str(rng, 0)}
    doc["exposure_times"] = [15000] * n_cam
    doc["frame_rates_requested"] = [30] * n_cam
    doc["diagnostics_version"] = 2
    if rng.chance(1, 2):
        doc["ptp_offset_start"] = {s: rng.span(-500, 500) for s in serials}
        doc["camera_temperature_start"] = {s: rng.span(3000, 6000) / 100.0 for s in serials}
    if rng.chance(1, 2):
        doc["system_snapshots"] = [
            {
                "wall_clock": rng.below(10**12) / 1000.0,
                "nic": {"rx_dropped": rng.below(5), "rx_packets": rng.below(10**12)},
                "cpu": {"cpu_percent": rng.below(1001) / 10.0, "iowait_percent": rng.below(100) / 10.0},
            }
            for _ in range(rng.below(3))
        ]
    if rng.chance(1, 3):
        spread = rng.below(10**7) / 1000.0
        doc["timespread_alerts"] = {"count": rng.span(1, 50), "first_frame": rng.below(100), "last_frame": rng.below(1000), "max_spread_ms": spread}  # fmt: skip
    if rng.chance(1, 6):
        doc["timestamp_spread"] = rng.pick((float("nan"), -1, 0.001, 33.998847999999995))
    return doc


_PYJSON_CLASSES = (
    # (name, weight, builder)
    ("sidecar_like", 8, lambda rng: _sidecar_like(rng)),
    ("nested", 22, lambda rng: _gen_tree(rng, 4, {"keys": "str", "special_den": 40, "surrogate_den": 0})),
    ("float_list", 14, lambda rng: [_gen_float(rng, 30) for _ in range(rng.span(1, 12))]),
    ("int_list", 6, lambda rng: [_gen_int(rng) for _ in range(rng.span(1, 10))]),
    ("strings", 12, lambda rng: [_gen_str(rng, 0) for _ in range(rng.span(1, 6))]),
    ("surrogates", 5, lambda rng: _gen_tree(rng, 2, {"keys": "str", "special_den": 0, "surrogate_den": 1}) if rng.chance(1, 2) else [_gen_str(rng, 1) for _ in range(rng.span(1, 4))]),
    ("scalar", 5, lambda rng: _gen_scalar(rng, {"special_den": 8, "surrogate_den": 0})),
    ("int_keys", 6, lambda rng: _gen_tree(rng, 3, {"keys": "int", "special_den": 0, "surrogate_den": 0})),
    ("mixed_keys", 4, lambda rng: _gen_tree(rng, 3, {"keys": "mixed", "special_den": 0, "surrogate_den": 0})),
    ("exotic_keys", 3, lambda rng: _gen_tree(rng, 3, {"keys": "exotic", "special_den": 0, "surrogate_den": 0})),
    ("special_floats", 3, lambda rng: _gen_tree(rng, 3, {"keys": "str", "special_den": 3, "surrogate_den": 0})),
)  # fmt: skip
_PYJSON_FIXED = (
    {}, [], "", None, True, False, 0, -0.0, [[]], [{}], {"": ""}, {"a": []}, [None, True, False],
    {1: "int key", "1": "str key"}, {2: "b", 10: "a", 1: "c"}, {"b": 1, "a": 2}, {True: 1, 2: 3},
    {1.5: "x", None: "y"}, [float("nan")], [float("inf"), float("-inf")], "\ud800", {"\udc80": 1},
    [1e16, 1e-5, 0.0001, 1e22, 5e-324], "\u2028\u2029", "\x7f", "</script>", [2**64, -(2**63), 10**40],
)  # fmt: skip


def _starlette_dumpers():
    """REST and WebSocket serializers, taken from the installed Starlette itself."""
    from starlette.responses import JSONResponse
    from starlette.websockets import WebSocket, WebSocketState

    response = JSONResponse(content=None)
    loop = asyncio.new_event_loop()

    def rest(value) -> bytes:
        return response.render(value)

    def ws(value) -> bytes:
        sent = []

        async def receive():  # pragma: no cover - never called
            raise GenError("unexpected websocket receive")

        async def send(message):
            sent.append(message)

        socket = WebSocket({"type": "websocket"}, receive, send)
        socket.application_state = WebSocketState.CONNECTED
        loop.run_until_complete(socket.send_json(value))
        if len(sent) != 1 or sent[0].get("type") != "websocket.send":
            raise GenError("unexpected ASGI message from WebSocket.send_json")
        # The ASGI server encodes the text frame as UTF-8; a lone surrogate fails there.
        return sent[0]["text"].encode("utf-8")

    return rest, ws, loop.close


def _outcome(fn, value):
    try:
        result = fn(value)
    except (ValueError, TypeError) as exc:  # incl. UnicodeEncodeError
        return err_name(exc)
    return result.decode("utf-8") if isinstance(result, bytes) else result


def _sidecar_dump(value) -> str:
    """``json.dump`` to a file object, as the sidecar writer does (not ``dumps``)."""
    buf = io.StringIO()
    json.dump(value, buf)
    return buf.getvalue()


def gen_pyjson(stage: Staging) -> dict:
    rest, ws, close = _starlette_dumpers()
    total_weight = sum(w for _n, w, _b in _PYJSON_CLASSES)
    counts: dict[str, int] = {}
    errors = {"sidecar_sorted": 0, "compact": 0, "compact_strict": 0}

    def rows():
        for index in range(N_PYJSON_TREES):
            if index < len(_PYJSON_FIXED):
                name, value = "fixed", _PYJSON_FIXED[index]
            else:
                rng = SplitMix64(mix64(SEED_PYJSON + index))
                ticket = rng.below(total_weight)
                for name, weight, builder in _PYJSON_CLASSES:
                    if ticket < weight:
                        break
                    ticket -= weight
                value = builder(rng)
            counts[name] = counts.get(name, 0) + 1
            sidecar = _sidecar_dump(value)
            if sidecar != json.dumps(value):
                raise GenError(f"json.dump and json.dumps disagree on pyjson tree {index}")
            row = {
                "id": index,
                "class": name,
                "value": tv(value),
                "sidecar": sidecar,
                "sidecar_sorted": _outcome(lambda v: json.dumps(v, sort_keys=True), value),
                "compact": _outcome(ws, value),
                "compact_strict": _outcome(rest, value),
            }
            # Self-check: Starlette does what plan §7.10 says it does.
            if row["compact"] != _outcome(
                lambda v: json.dumps(v, separators=(",", ":"), ensure_ascii=False).encode("utf-8"), value
            ) or row["compact_strict"] != _outcome(
                lambda v: json.dumps(v, ensure_ascii=False, allow_nan=False, indent=None, separators=(",", ":")).encode("utf-8"),
                value,
            ):  # fmt: skip
                raise GenError(f"Starlette serialization differs from the plan 7.10 profile on tree {index}")
            for key in errors:
                if isinstance(row[key], dict):
                    errors[key] += 1
            yield row

    files = stage.write_jsonl_sharded("pyjson/trees", rows())
    close()
    return {
        "trees": N_PYJSON_TREES,
        "files": files,
        "classes": dict(sorted(counts.items())),
        "error_outcomes": errors,
        "profiles": {
            "sidecar": "json.dump(value, file) with defaults (fra write_metadata_queue); the file adds no newline here",
            "sidecar_sorted": "json.dumps(value, sort_keys=True) (get_config_hash pre-image)",
            "compact": "starlette WebSocket.send_json text, UTF-8 encoded (plan 7.10 pyjson-compact, K36)",
            "compact_strict": "starlette JSONResponse.render (plan 7.10 pyjson-compact-strict, K20)",
        },
        "functions": ["json.dump", "json.dumps", "starlette.responses.JSONResponse.render", "starlette.websockets.WebSocket.send_json"],
        "depends_on": ["cpython json", "starlette"],
    }  # fmt: skip


# ======================================================================================
# Set: pyround
# ======================================================================================

_ROUND_NDIGITS = (None, None, None, 1, 1, 1, 3, 3, 3, 2, 2, 0, 4, 6, -1, -2)
_ROUND_FPS = (30.0, 29.08, 29.97002997002997, 60.0, 59.94, 25.0, 15.0, 30.000300003000028, 29.079999923706055, 120.0)
_ROUND_SPECIALS = (
    float("nan"), float("inf"), float("-inf"), 0.0, -0.0, 5e-324, -5e-324, 1e-320, 1.7976931348623157e308,
    -1.7976931348623157e308, 4503599627370496.5, 4503599627370497.5, 9007199254740992.0, 0.5, -0.5, 1.5, 2.5,
    -1.5, -2.5, 0.49999999999999994, 2.675, 1.005, 0.05, -0.05, 0.25, 0.35, 0.045, 0.0005, 1e22, 1e23, 0.04,
    -0.04, 0.0004, -0.0004, 99.95, 99.94999999999999, 100.0, 5e-05, 0.15, 0.25, 0.35, 2.5e-05,
)  # fmt: skip


def _round_input(rng: SplitMix64, ndigits) -> float:
    kind = rng.below(8)
    if kind == 0:  # exact binary ties for round(x); decimal "ties" (nearest double) for round(x, n)
        if ndigits is None or ndigits <= 0:
            value = rng.below(1 << 20) + 0.5
            if ndigits is not None and ndigits < 0:
                value = (rng.below(10**6) * 10 + 5) * 10.0 ** (-ndigits - 1)
        else:
            value = (rng.below(10**6) * 10 + 5) / 10 ** (ndigits + 1)
        return -value if rng.chance(1, 3) else value
    if kind == 1:  # quantities the engine really rounds
        if ndigits is None:
            return rng.span(1, 5000) / rng.pick(_ROUND_FPS)  # update_filename
        if ndigits == 1:
            total = rng.span(1, 10**6)
            return 100.0 * (1.0 - rng.below(total + 1) / total)  # sysmon cpu_percent
        if ndigits == 3:
            return rng.below(10**10) / 1e6  # spread and jump in ms
        return rng.below(10**9) / 1e3  # elapsed seconds, GB, MB
    if kind == 2:  # any finite bit pattern; mostly moderate exponents so integers stay short
        while True:
            bits = rng.next()
            exponent = (bits >> 52) & 0x7FF
            if exponent == 0x7FF:
                continue
            if rng.chance(15, 16):
                exponent = 1023 + rng.span(-40, 70)
                bits = (bits & ~(0x7FF << 52)) | (exponent << 52)
            return bits_f64(bits)
    if kind == 3:  # short decimals around the rounding digit
        digits = (ndigits or 0) + rng.span(0, 3)
        value = rng.below(10**7) / 10 ** max(digits, 0)
        return -value if rng.chance(1, 3) else value
    if kind == 4:
        return rng.pick(_ROUND_SPECIALS)
    if kind == 5:  # magnitude sweep
        value = rng.span(1, 9999) * 10.0 ** rng.span(-30, 30)
        return -value if rng.chance(1, 3) else value
    if kind == 6:  # one ulp either side of a decimal tie
        tie = (rng.below(10**5) * 10 + 5) / 10 ** ((ndigits or 0) + 1)
        return math.nextafter(tie, math.inf if rng.chance(1, 2) else -math.inf)
    return rng.span(-(10**9), 10**9) / 1024.0


def round_result(x: float, ndigits) -> str:
    try:
        result = round(x) if ndigits is None else round(x, ndigits)
    except (ValueError, OverflowError) as exc:
        return "e:" + type(exc).__name__
    if isinstance(result, float):
        return "f:" + f64_bits(result)
    return "i:%d" % result


def gen_pyround(stage: Staging) -> dict:
    rng = SplitMix64(SEED_PYROUND)
    rows, by_n = [], {}
    for x in _ROUND_SPECIALS:  # every special under every ndigits, first
        for ndigits in sorted(set(_ROUND_NDIGITS), key=lambda n: (n is not None, n or 0)):
            rows.append([f64_bits(x), ndigits, round_result(x, ndigits)])
    while len(rows) < N_PYROUND:
        ndigits = rng.pick(_ROUND_NDIGITS)
        x = _round_input(rng, ndigits)
        rows.append([f64_bits(x), ndigits, round_result(x, ndigits)])
    for _bits, ndigits, _result in rows:
        key = "none" if ndigits is None else str(ndigits)
        by_n[key] = by_n.get(key, 0) + 1
    stage.write_jsonl("pyround/cases.jsonl", rows)
    return {
        "cases": len(rows),
        "by_ndigits": dict(sorted(by_n.items())),
        "functions": ["round(float)", "round(float, int)"],
        "depends_on": ["cpython float"],
    }


# ======================================================================================
# Set: timespread
# ======================================================================================

_TS_PERIODS = (34_388_583, 33_333_333, 16_666_667, 1_000_000_000)
_TS_AMPS = (0, 500, 50_000, 5_000_000, 40_000_000)
_TS_JITTERS = (0, 100, 20_000)


def timespread_property_case(index: int) -> "list[list[int]]":
    """Timestamp matrix (rows x cameras, int64 ns, 0 = missing) of property case ``index``.

    Integer arithmetic only. This function is normative: the Rust tests re-implement
    it (README §"timespread") and are checked against ``property_digests.json`` and
    the explicit matrices in ``property_first_cases.jsonl``.
    """
    rng = SplitMix64(mix64(SEED_TIMESPREAD + index))
    large = rng.below(10) == 0
    rows = 1 + rng.below(40 if large else 12)
    cols = 1 + rng.below(12 if large else 6)
    kind = rng.below(4)
    if kind == 0:
        base = 1_700_000_000_000_000_000 + rng.below(10**17)
    elif kind == 1:
        base = 1 + rng.below(10**13)
    elif kind == 2:
        base = 1 + rng.below(1 << 62)
    else:
        base = 1 + rng.below(10**6)
    period = _TS_PERIODS[rng.below(4)]
    amp = _TS_AMPS[rng.below(5)]
    jitter = _TS_JITTERS[rng.below(3)]
    offsets = [rng.below(2 * amp + 1) - amp for _ in range(cols)]
    m = [[base + r * period + offsets[c] + (rng.below(2 * jitter + 1) - jitter) for c in range(cols)] for r in range(rows)]
    if rng.below(8) == 0:  # a PTP-style step in one camera
        c = rng.below(cols)
        r0 = rng.below(rows)
        magnitude = 1_000_000 + rng.below(1_000_000_000)
        negative = rng.below(2) == 1
        for r in range(r0, rows):
            m[r][c] += -magnitude if negative else magnitude
    mode = rng.below(6)
    if mode in (1, 2):  # scattered missing frames
        den = 16 if mode == 1 else 4
        for r in range(rows):
            for c in range(cols):
                if rng.below(den) == 0:
                    m[r][c] = 0
    elif mode == 3:  # one run of missing frames in one camera
        c = rng.below(cols)
        r0 = rng.below(rows)
        length = 1 + rng.below(4)
        for r in range(r0, min(rows, r0 + length)):
            m[r][c] = 0
    elif mode == 4:  # a dead camera plus scattered missing frames
        c = rng.below(cols)
        for r in range(rows):
            m[r][c] = 0
        for r in range(rows):
            for c2 in range(cols):
                if rng.below(16) == 0:
                    m[r][c2] = 0
    elif mode == 5:  # a whole row missing, sometimes the first row as well
        r = rng.below(rows)
        for c in range(cols):
            m[r][c] = 0
        if rng.below(2) == 0:
            for c in range(cols):
                m[0][c] = 0
    return m


def matrix_digest_update(h, matrix: "list[list[int]]") -> None:
    h.update(struct.pack("<II", len(matrix), len(matrix[0]) if matrix else 0))
    for row in matrix:
        h.update(struct.pack("<%dq" % len(row), *row))


def run_timespread(fra, timestamps, serials=None):
    """Call the oracle; return (result record, captured stdout)."""
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            value = fra.calculate_timespread_drift(copy.deepcopy(timestamps), serials)
    except Exception as exc:
        return err_name(exc), out.getvalue()
    if isinstance(value, float):  # numpy.float64 is a float
        if math.isnan(value) or math.isinf(value):
            raise GenError("calculate_timespread_drift returned a non-finite float")
        return {"type": "float", "bits": f64_bits(value), "repr": float.__repr__(value)}, out.getvalue()
    if isinstance(value, int) and not isinstance(value, bool):
        return {"type": "int", "value": int(value)}, out.getvalue()
    raise GenError(f"unexpected return type {type(value).__name__} from calculate_timespread_drift")


_WORKER_FRA = None


def _timespread_block(block_index: int):
    start = block_index * TIMESPREAD_BLOCK
    h = hashlib.sha256()
    lines, explicit = [], []
    for index in range(start, min(start + TIMESPREAD_BLOCK, N_TIMESPREAD_PROPERTY)):
        matrix = timespread_property_case(index)
        matrix_digest_update(h, matrix)
        result, _stdout = run_timespread(_WORKER_FRA, matrix)
        if "err" in result:
            lines.append("e:" + result["err"])
        elif result["type"] == "float":
            lines.append("f:" + result["bits"])
        else:
            lines.append("i:%d" % result["value"])
        if index < TIMESPREAD_EXPLICIT_PREFIX:
            explicit.append({"i": index, "timestamps": matrix, "expected": lines[-1]})
    return block_index, h.hexdigest(), lines, explicit


def _grid(rows, cols, base, period=34_388_583, offsets=None):
    offsets = offsets or [0] * cols
    return [[base + r * period + offsets[c] for c in range(cols)] for r in range(rows)]


def timespread_edge_cases() -> "list[dict]":
    """Hand-written and systematically enumerated cases (zero runs, thresholds, PTP jumps)."""
    big = 1_765_238_400_000_000_000  # PTP/TAI-epoch nanoseconds: above 2**53
    small = 5_000_000_000  # nanoseconds since camera boot: exact in float64
    cases = []

    def add(name, timestamps, serials=None, tags=()):
        cases.append({"name": name, "timestamps": timestamps, "camera_serials": serials, "tags": list(tags)})

    # Every pattern of missing values in a 4 x 2 trial, for both timestamp magnitudes.
    for label, base in (("big", big), ("small", small)):
        for mask in range(256):
            m = _grid(4, 2, base, offsets=[0, 1500])
            for bit in range(8):
                if mask >> bit & 1:
                    m[bit // 2][bit % 2] = 0
            add("mask4x2/%s/%02x" % (label, mask), m)
    # Zero runs of each length at each position of an 8 x 3 trial.
    for label, base in (("big", big), ("small", small)):
        for col in range(3):
            for start in range(8):
                for length in (1, 2, 3, 4, 8):
                    m = _grid(8, 3, base, offsets=[0, 700, -1300])
                    for r in range(start, min(8, start + length)):
                        m[r][col] = 0
                    add("run8x3/%s/c%d/r%d/n%d" % (label, col, start, length), m)

    add("empty", [], tags=["unreachable_in_engine"])
    add("single_cell", [[big]])
    add("single_zero", [[0]])
    add("single_row", [[big, big + 900, big - 40]])
    add("single_row_one_zero", [[big, 0, big + 5]])
    add("single_column", [[small], [small + 34_388_583], [small + 68_777_166]])
    add("single_column_zero_first", [[0], [small + 34_388_583], [small + 68_777_166]])
    add("all_equal", [[small, small], [small, small]])
    add("all_zero", [[0, 0, 0], [0, 0, 0]])
    add("first_two_rows_zero_col0", [[0, small + 5], [0, small + 34_388_588], [small + 68_777_166, small + 68_777_171]])
    add("first_row_zero", [[0, 0]] + _grid(3, 2, small))
    add("last_row_zero", _grid(3, 2, small) + [[0, 0]])
    add("col0_dead", [[0, r * 34_388_583 + small, r * 34_388_583 + small + 250] for r in range(5)])
    add("col1_dead", [[r * 34_388_583 + small, 0, r * 34_388_583 + small + 250] for r in range(5)])
    add("non_monotonic", [[small + 100, small], [small, small + 100], [small + 50, small + 50]])
    add("negative_timestamps", [[-5, 1], [5, 7], [-(10**9), 10**9]])
    add("int64_extremes", [[2**63 - 1, 2**63 - 2], [2**63 - 1, 1]], tags=["extreme"])
    add("int64_min", [[-(2**63), -(2**63) + 1], [1, 2]], tags=["extreme"])
    add("above_int64", [[2**63, 1], [2**63 + 5, 7]], tags=["out_of_domain"])
    add("mixed_magnitude", [[1, big], [small, big + 1]])
    # The "well aligned" print threshold: spread < 1e-6 s.
    for delta in (0, 1, 999, 1000, 1001, 1024, 2000):
        add("aligned_threshold/small/%d" % delta, _grid(3, 2, small, offsets=[0, delta]))
        add("aligned_threshold/big/%d" % delta, _grid(3, 2, big, offsets=[0, delta]))
        add("aligned_threshold/big_with_zero/%d" % delta, [[big, big + delta], [0, big + 34_388_583 + delta], [big + 68_777_166, big + 68_777_166 + delta]])  # fmt: skip
    # The outlier report: max spread > 5 ms and one camera explains > 90 % of it.
    serials3 = ["21182016", "22343864", "22343863"]
    for delta_ms in (4.9, 5.0, 5.000001, 10.0, 500.0):
        delta = int(delta_ms * 1e6)
        for col in (0, 1, 2):
            m = _grid(6, 3, big, offsets=[0, 300, -200])
            for r in range(3, 6):
                m[r][col] += delta
            add("ptp_jump/%sms/c%d/serials" % (delta_ms, col), m, serials3)
            add("ptp_jump/%sms/c%d/no_serials" % (delta_ms, col), m)
    jump = _grid(6, 3, small, offsets=[0, 300, -200])
    for r in range(2, 6):
        jump[r][2] += 20_000_000
    add("ptp_jump/short_serial_list", jump, ["21182016"])
    add("ptp_jump/empty_serial_list", jump, [])
    two = _grid(6, 4, small)
    for r in range(6):
        two[r][1] += 9_000_000
        two[r][3] -= 9_000_000
    add("ptp_jump/two_outliers", two, ["a", "b", "c", "d"])
    below = _grid(6, 3, small)
    for r in range(6):
        below[r][1] += 6_000_000
        below[r][2] += 3_000_000 if r else 0
    add("ptp_jump/no_single_culprit", below, serials3)
    jump_zero = copy.deepcopy(jump)
    jump_zero[3][2] = 0
    jump_zero[0][0] = 0
    add("ptp_jump/with_missing", jump_zero, serials3)
    # Realistic trials: 12 cameras, per-camera offsets and jitter, a few missing frames.
    rng = SplitMix64(mix64(SEED_TIMESPREAD ^ 0xE06E))
    for label, rows, base in (("60rows_big", 60, big), ("300rows_big", 300, big), ("60rows_small", 60, small)):
        offsets = [rng.span(-2000, 2000) for _ in range(12)]
        m = [[base + r * 34_388_583 + offsets[c] + rng.span(-300, 300) for c in range(12)] for r in range(rows)]
        add("realistic12/%s/clean" % label, copy.deepcopy(m))
        for _ in range(rows // 10):
            m[rng.below(rows)][rng.below(12)] = 0
        add("realistic12/%s/missing" % label, m, [str(21_000_000 + c) for c in range(12)])
    return cases


def gen_timespread(stage: Staging, fra, jobs: int) -> dict:
    global _WORKER_FRA
    # --- explicit edge cases -----------------------------------------------------------
    edge_rows, outcomes = [], {"float": 0, "int_minus_one": 0, "error": 0}
    for case in timespread_edge_cases():
        result, stdout = run_timespread(fra, case["timestamps"], case["camera_serials"])
        if "err" in result:
            outcomes["error"] += 1
        elif result["type"] == "int":
            outcomes["int_minus_one"] += 1
        else:
            outcomes["float"] += 1
        edge_rows.append({**case, "result": result, "stdout": stdout})
    stage.write_jsonl("timespread/edge_cases.jsonl", edge_rows)

    # --- property cases ----------------------------------------------------------------
    _WORKER_FRA = fra
    n_blocks = (N_TIMESPREAD_PROPERTY + TIMESPREAD_BLOCK - 1) // TIMESPREAD_BLOCK
    if jobs > 1:
        with multiprocessing.get_context("fork").Pool(jobs) as pool:
            blocks = pool.map(_timespread_block, range(n_blocks), chunksize=1)
    else:
        blocks = [_timespread_block(b) for b in range(n_blocks)]
    blocks.sort(key=lambda item: item[0])
    lines, digests, explicit = [], [], []
    for _index, digest, block_lines, block_explicit in blocks:
        digests.append(digest)
        lines.extend(block_lines)
        explicit.extend(block_explicit)
    if len(lines) != N_TIMESPREAD_PROPERTY:
        raise GenError("timespread property generation lost cases")
    stage.write_text("timespread/property_expected.txt", "".join(line + "\n" for line in lines))
    stage.write_jsonl("timespread/property_first_cases.jsonl", explicit)
    stage.write_text(
        "timespread/property_digests.json",
        json.dumps(
            {
                "seed": "%016x" % SEED_TIMESPREAD,
                "cases": N_TIMESPREAD_PROPERTY,
                "block": TIMESPREAD_BLOCK,
                "digest": "sha256 over, per case in order: u32le rows, u32le cols, then the values row-major as i64le",
                "block_sha256": digests,
            },
            indent=1,
        )
        + "\n",
    )
    prop = {"float": 0, "int_minus_one": 0, "error": 0, "zero_spread": 0}
    for line in lines:
        if line.startswith("f:"):
            prop["float"] += 1
            prop["zero_spread"] += line == "f:0000000000000000"
        elif line.startswith("i:"):
            prop["int_minus_one"] += 1
        else:
            prop["error"] += 1
    return {
        "edge_cases": len(edge_rows),
        "edge_outcomes": outcomes,
        "property_cases": N_TIMESPREAD_PROPERTY,
        "property_outcomes": prop,
        "property_generator": "timespread_property_case() in the generator; SplitMix64, integer-only (README)",
        "functions": ["calculate_timespread_drift"],
        "depends_on": ["pandas", "numpy"],
    }


# ======================================================================================
# Set: update_filename
# ======================================================================================

_VIDEO_NAME_SNIPPET = [
    'self.video_base_name = self.video_base_file.split("/")[-1]',
    'self.video_path = "/".join(self.video_base_file.split("/")[:-1])',
]
_VIDEO_ROOT_SNIPPET = ['self.video_root = "_".join(self.video_base_name.split("_")[:-2])']


def run_update_filename(fra, recording_path: str, segment_len, fps, steps: int) -> dict:
    """Roll the file name over ``steps`` times, as the grab thread does (fra B-26)."""
    # Transcription of start_acquisition (see the snippet checks in gen_update_filename).
    video_base_name = recording_path.split("/")[-1]
    video_path = "/".join(recording_path.split("/")[:-1])
    video_root = "_".join(video_base_name.split("_")[:-2])
    recorder = bare_recorder(
        fra, video_segment_len=segment_len, acquisition_frame_rate=fps, video_root=video_root, video_path=video_path
    )
    names, current = [], recording_path
    for _ in range(steps):
        try:
            current = recorder.update_filename(current)
        except Exception as exc:
            return {"video_root": video_root, "video_path": video_path, "names": names, **err_name(exc)}
        names.append(current)
    return {"video_root": video_root, "video_path": video_path, "names": names}


def update_filename_cases() -> "list[dict]":
    cases = []

    def add(name, recording_path, segment_len, fps, steps=3, tags=()):
        cases.append(
            {"name": name, "recording_path": recording_path, "video_segment_len": segment_len, "fps": fps, "steps": steps, "tags": list(tags)}
        )  # fmt: skip

    base = "data/p123/20261209/trial_20261209_120000"
    # K11: Python round() is ties-to-even.
    for seg, fps in ((15, 30.0), (45, 30.0), (75, 30.0), (105, 30.0), (135, 30.0), (1, 2.0), (3, 2.0), (5, 2.0), (30, 60.0), (90, 60.0), (150, 60.0)):
        add("tie/%d_over_%s" % (seg, fps), base, seg, fps, tags=["K11"])
    # Realistic camera frame rates (AcquisitionFrameRate is a float read from the camera).
    for fps in _ROUND_FPS:
        for seg in (1000, 100, 150, 2, 1):
            add("fps/%r/seg%d" % (fps, seg), base, seg, fps)
    add("fps/int_30", base, 1000, 30, tags=["int_fps"])
    add("fps/int_tie", base, 45, 30, tags=["int_fps", "K11"])
    # Calendar and clock rollovers.
    for label, stamp in (
        ("second", "20261209_120059"), ("minute", "20261209_125959"), ("day", "20261209_235959"),
        ("month", "20261130_235945"), ("year", "20261231_235930"), ("leap_feb28", "20240228_235950"),
        ("leap_feb29", "20240229_235950"), ("nonleap_feb28", "20260228_235950"), ("century_2100", "21000228_235950"),
        ("century_2000", "20000228_235950"), ("year_9999", "99991231_235900"),
    ):  # fmt: skip
        add("rollover/" + label, "data/p123/20261209/trial_" + stamp, 1000, 29.08, steps=4)
    # glibc strftime("%Y") does not zero-pad years below 1000, so the second rollover fails to parse.
    add("rollover/year_1", "data/x/trial_00010101_000000", 1000, 29.08, steps=4, tags=["error", "libc_strftime"])
    add("rollover/year_9999_overflow", "data/x/trial_99991231_235959", 1000, 29.08, steps=2, tags=["error"])
    add("rollover/year_1_backwards", "data/x/trial_00010101_000000", 1000, -29.08, steps=2, tags=["error"])
    # K9: a placeholder on a segment boundary calls update_filename twice (a skipped slot).
    add("chain/k9_double_call", base, 1000, 29.08, steps=6, tags=["K9"])
    add("chain/half_second_never_advances", base, 15, 30.0, steps=3, tags=["K11"])
    add("chain/long", base, 1000, 30.0, steps=30)
    # Path and root shapes.
    add("path/no_directory", "trial_20261209_120000", 1000, 30.0)
    add("path/absolute", "/data/p123/20261209/trial_20261209_120000", 1000, 30.0)
    add("path/root_with_underscores", "data/p123/20261209/my_long_trial_name_20261209_120000", 1000, 30.0)
    add("path/dir_with_underscores", "data/p_1_2/2026_12_09/trial_20261209_120000", 1000, 30.0)
    add("path/empty_root", "data/p123/20261209/_20261209_120000", 1000, 30.0)
    add("path/no_root", "data/p123/20261209/20261209_120000", 1000, 30.0)
    add("path/double_slash", "data//p123/trial_20261209_120000", 1000, 30.0)
    add("path/trailing_slash_dir", "data/p123/./trial_20261209_120000", 1000, 30.0)
    add("path/unicode_root", "data/p123/20261209/pr\u00fcfung \u2713_20261209_120000", 1000, 30.0)
    add("path/root_with_spaces", "data/p 1/a trial_20261209_120000", 1000, 30.0)
    add("path/root_looks_like_date", "data/p123/20261209_20261209_120000", 1000, 30.0)
    # Frame-rate and segment-length extremes.
    add("extreme/huge_segment", base, 10**6, 1.0)
    add("extreme/zero_segment", base, 0, 30.0)
    add("extreme/sub_second", base, 10, 29.08)
    add("extreme/negative_fps", base, 1000, -30.0)
    add("extreme/zero_fps", base, 1000, 0.0, tags=["error"])
    add("extreme/nan_fps", base, 1000, float("nan"), tags=["error"])
    add("extreme/inf_fps", base, 1000, float("inf"))
    add("extreme/tiny_fps", base, 1000, 1e-300, tags=["error"])
    # Names strptime rejects, and names it accepts leniently.
    add("malformed/no_underscore", "data/x/trial", 1000, 30.0, tags=["error"])
    add("malformed/one_underscore", "data/x/trial_120000", 1000, 30.0, tags=["error"])
    add("malformed/bad_month", "data/x/trial_20261309_120000", 1000, 30.0, tags=["error"])
    add("malformed/bad_hour", "data/x/trial_20261209_250000", 1000, 30.0, tags=["error"])
    add("malformed/letters", "data/x/trial_2026120X_120000", 1000, 30.0, tags=["error"])
    add("malformed/empty", "", 1000, 30.0, tags=["error"])
    add("lenient/short_seconds", "data/x/trial_20261209_12345", 1000, 30.0, tags=["lenient_strptime"])
    add("lenient/short_day", "data/x/trial_2026129_120000", 1000, 30.0, tags=["lenient_strptime"])
    add("lenient/short_time", "data/x/trial_20261209_1234", 1000, 30.0, tags=["lenient_strptime"])
    add("lenient/extension_like_suffix", "data/x/trial_20261209_120000.json", 1000, 30.0, tags=["lenient_strptime"])
    return cases


def gen_update_filename(stage: Staging, fra) -> dict:
    require_snippet(fra, _VIDEO_NAME_SNIPPET, "video_base_name / video_path derivation")
    require_snippet(fra, _VIDEO_ROOT_SNIPPET, "video_root derivation")
    rows = []
    for case in update_filename_cases():
        result = run_update_filename(fra, case["recording_path"], case["video_segment_len"], case["fps"], case["steps"])
        rows.append({**case, "fps": tv(case["fps"]), **result})
    stage.write_jsonl("update_filename/cases.jsonl", rows)
    return {
        "cases": len(rows),
        "errors": sum(1 for r in rows if "err" in r),
        "functions": ["FlirRecorder.update_filename", "datetime.strptime", "round"],
        "depends_on": ["cpython datetime"],
        "quirks": ["K9", "K10", "K11"],
    }


# ======================================================================================
# Set: serial_decode
# ======================================================================================


class _RecordingCamera:
    """A camera stand-in exposing only the two chunk attributes, logging every read."""

    def __init__(self, length, data, reads):
        self._length, self._data, self._reads = length, data, reads

    @property
    def ChunkSerialDataLength(self):
        self._reads.append("ChunkSerialDataLength")
        return self._length

    @property
    def ChunkSerialData(self):
        self._reads.append("ChunkSerialData")
        return self._data


def pyspin_string_model(raw: bytes) -> str:
    """How a ``ChunkSerialData`` byte buffer becomes the Python ``str`` the engine sees.

    Model (plan §7.6; not verifiable without the vendor module, which the
    no-hardware guard blocks): the GenICam string is NUL-terminated, and SWIG
    converts it with ``PyUnicode_DecodeUTF8(..., "surrogateescape")``.
    """
    return raw.split(b"\x00", 1)[0].decode("utf-8", "surrogateescape")


def run_serial_decode(fra, line3, length, data: str) -> dict:
    reads = []
    recorder = bare_recorder(fra, gpio_settings={"line0": "Off", "line1": "Off", "line2": "Off", "line3": line3})
    try:
        serial_msg, frame_count = recorder.process_serial_data(_RecordingCamera(length, data, reads))
    except Exception as exc:
        return {"reads": reads, **err_name(exc)}
    return {"reads": reads, "serial_msg": tv(serial_msg), "frame_count": tv(frame_count)}


def encode_count(count: int) -> bytes:
    """Five 7-bit groups, least significant first (what the trigger box sends)."""
    return bytes((count >> (7 * i)) & 0x7F for i in range(5))


def gen_serial_decode(stage: Staging, fra) -> dict:
    rows = []

    def add_str(name, line3, length, data, tags=()):
        rows.append(
            {"name": name, "line3": line3, "length": length, "data": [ord(ch) for ch in data], "tags": list(tags),
             **run_serial_decode(fra, line3, length, data)}
        )  # fmt: skip

    def add_raw(name, raw: bytes, line3="SerialOn", length=5, tags=()):
        data = pyspin_string_model(raw)
        rows.append(
            {"name": name, "line3": line3, "length": length, "raw_bytes": raw.hex(), "data": [ord(ch) for ch in data],
             "tags": ["raw_model", *tags], **run_serial_decode(fra, line3, length, data)}
        )  # fmt: skip

    # str-level cases: the oracle's own input type.
    for line3 in ("Off", "SerialOn", "serialon", "", "ArduinoTrigger"):
        add_str("line3/%s" % (line3 or "empty"), line3, 5, "\x01\x02\x03\x04\x05")
    for length in (0, 1, 4, 5, 6, 255, -1):
        add_str("length/%d" % length, "SerialOn", length, "\x01\x02\x03\x04\x05")
    for label, data in (
        ("empty", ""), ("one", "\x7f"), ("four", "\x01\x02\x03\x04"), ("five_max", "\x7f\x7f\x7f\x7f\x7f"),
        ("six", "\x01\x02\x03\x04\x05\x06"), ("eight", "\x01" * 8), ("ascii_text", "12345"), ("latin1", "\u00e9\u00ff\u0080\x01\x02"),
        ("escaped_bytes", "\udc80\udcff\udc81\x00\x01"), ("astral", "\U0001f600\x01\x02\x03\x04"), ("nul_inside", "\x01\x00\x02\x00\x03"),
    ):  # fmt: skip
        add_str("str/" + label, "SerialOn", 5, data)
    # Raw-buffer cases through the PySpin string model.
    for count in (0, 1, 2, 127, 128, 129, 16383, 16384, 2**21 - 1, 2**21, 2**28 - 1, 2**28, 2**35 - 1, 123456789, 1000, 29080):
        add_raw("count/%d" % count, encode_count(count), tags=["counter"])
    add_raw("nul/first", b"\x00\x01\x02\x03\x04", tags=["nul_truncation"])
    add_raw("nul/middle", b"\x01\x02\x00\x03\x04", tags=["nul_truncation"])
    add_raw("nul/last", b"\x01\x02\x03\x04\x00", tags=["nul_truncation"])
    add_raw("nul/all", b"\x00" * 5, tags=["nul_truncation"])
    add_raw("high/all_ff", b"\xff" * 5, tags=["high_bytes"])
    add_raw("high/0x80", b"\x80\x81\x82\x83\x84", tags=["high_bytes"])
    add_raw("high/valid_utf8_2byte", b"\xc3\xa9\x01\x02\x03", tags=["high_bytes", "utf8_merges_bytes"])
    add_raw("high/valid_utf8_3byte", b"\xe2\x9c\x93\x01\x02", tags=["high_bytes", "utf8_merges_bytes"])
    add_raw("high/valid_utf8_4byte", b"\xf0\x9f\x98\x80\x01", tags=["high_bytes", "utf8_merges_bytes"])
    add_raw("high/truncated_utf8", b"\x01\x02\x03\xc3\xa9"[:4] + b"\xc3", tags=["high_bytes"])
    add_raw("high/overlong", b"\xc0\x80\x01\x02\x03", tags=["high_bytes"])
    add_raw("high/surrogate_encoded", b"\xed\xa0\x80\x01\x02", tags=["high_bytes"])
    add_raw("length/raw_not_5", b"\x01\x02\x03\x04\x05", length=4)
    add_raw("line3/raw_off", b"\x01\x02\x03\x04\x05", line3="Off")
    rng = SplitMix64(SEED_SERIAL)
    for index in range(400):  # arbitrary buffers: low bytes, high bytes, NULs
        kind = rng.below(4)
        if kind == 0:
            raw = encode_count(rng.below(1 << 35))
        elif kind == 1:
            raw = bytes(rng.below(256) for _ in range(5))
        elif kind == 2:
            raw = bytes(rng.pick((0, 1, 0x7F, 0x80, 0xC3, 0xA9, 0xE2, 0xFF, 0x41)) for _ in range(5))
        else:
            raw = bytes(rng.span(1, 0x7F) for _ in range(5))
        add_raw("random/%03d" % index, raw, tags=["random"])
    stage.write_jsonl("serial_decode/cases.jsonl", rows)
    return {
        "cases": len(rows),
        "raw_model_cases": sum(1 for r in rows if "raw_bytes" in r),
        "raw_model": "NUL-terminated buffer, UTF-8 decoded with surrogateescape (plan 7.6; SWIG string conversion). "
        "The str-level input ('data') is the oracle's real input; the byte level is a model to confirm on hardware.",
        "functions": ["FlirRecorder.process_serial_data"],
        "depends_on": ["cpython str"],
    }


# ======================================================================================
# Set: classify
# ======================================================================================

_CLASSIFY_TRIGGERS = (
    "GevIEEE1588DataSetLatch",
    "LineMode not writable",
    "wrong subnet",
    "incompatible device",
    "DeviceSerialNumber not readable",
    "NoneType GetInterfaces",
)


def classify_messages() -> "list[tuple[str, str]]":
    out = [
        ("real/ptp_latch", "Spinnaker: GenICam::AccessException= Node is not writable. : AccessException thrown in node 'GevIEEE1588DataSetLatch' while calling 'GevIEEE1588DataSetLatch.Execute()' (file 'CommandT.h', line 61) [-2006]"),
        ("real/linemode", "Error: LineMode not writable"),
        ("real/linemode_camera_error", "CameraError('LineMode is not writable')"),
        ("real/wrong_subnet", "Spinnaker: Error opening device: camera is on the wrong subnet [-1015]"),
        ("real/incompatible", "Spinnaker: Incompatible device detected [-1016]"),
        ("real/serial_not_readable", "DeviceSerialNumber is not readable"),
        ("real/none_getinterfaces", "'NoneType' object has no attribute 'GetInterfaces'"),
        ("real/minus1002", "Spinnaker: Camera is no longer valid [-1002]"),
        ("real/minus1012", "Spinnaker: Stream has been aborted [-1012]"),
        ("real/timeout", "Spinnaker: Failed waiting for EventData on NEW_BUFFER_DATA event. [-1011]"),
        ("empty", ""),
        ("whitespace", "   \n"),
        ("unrelated", "Something else went wrong"),
        ("case/upper_latch", "GEVIEEE1588DATASETLATCH"),
        ("case/lower_latch", "gevieee1588datasetlatch"),
        ("case/upper_linemode", "LINEMODE NOT WRITABLE"),
        ("case/mixed_subnet", "Wrong Subnet"),
        ("partial/linemode_only", "LineMode failed"),
        ("partial/not_writable_only", "Gain is not writable"),
        ("partial/serial_only", "DeviceSerialNumber = 22343864"),
        ("partial/not_readable_only", "ExposureTime is not readable"),
        ("partial/nonetype_only", "'NoneType' object is not subscriptable"),
        ("partial/getinterfaces_only", "system.GetInterfaces() failed"),
        ("partial/wrong_only", "wrong  subnet"),
        ("split/linemode_far_apart", "not writable ... much later ... LineMode"),
        ("split/serial_reversed", "not readable: DeviceSerialNumber"),
        ("substring/latch_inside_word", "xxGevIEEE1588DataSetLatchyy"),
        ("substring/linemode_inside_word", "MyLineModeNode not writableish"),
        ("unicode/dotted_capital_i", "L\u0130NEMODE NOT WRITABLE"),
        ("unicode/kelvin_sign", "GevIEEE1588DataSetLatch \u212a"),
        ("unicode/final_sigma", "WRONG SUBNET \u039f\u0394\u039f\u03a3"),
        ("unicode/sharp_s", "wrong \u1e9eubnet"),
        ("unicode/non_ascii_context", "Kamera \u00fcberhitzt: wrong subnet \u2713"),
        ("newline/inside_phrase", "wrong\nsubnet"),
        ("newline/around", "line one\nLineMode\nnot writable\n"),
    ]  # fmt: skip
    # Precedence: every ordered pair of triggers in one message.
    for i, first in enumerate(_CLASSIFY_TRIGGERS):
        for j, second in enumerate(_CLASSIFY_TRIGGERS):
            if i != j:
                out.append(("pair/%d_%d" % (i, j), f"{first}; {second}"))
    out.append(("all_triggers", " | ".join(reversed(_CLASSIFY_TRIGGERS))))
    return out


def gen_classify(stage: Staging, fra) -> dict:
    rows, codes = [], {}
    for name, message in classify_messages():
        result = fra.classify_spinnaker_error(message)
        code = None if result is None else result["code"]
        codes[str(code)] = codes.get(str(code), 0) + 1
        rows.append({"name": name, "message": message, "result": result, "sidecar": json.dumps(result)})
    # Non-str arguments go through str(err).
    for name, err in (
        ("object/exception", RuntimeError("LineMode not writable")),
        ("object/exception_two_args", ValueError("wrong subnet", 7)),
        ("object/none", None),
        ("object/int", -1015),
        ("object/attribute_error", AttributeError("'NoneType' object has no attribute 'GetInterfaces'")),
        ("object/key_error", KeyError("GevIEEE1588DataSetLatch")),
    ):
        result = fra.classify_spinnaker_error(err)
        code = None if result is None else result["code"]
        codes[str(code)] = codes.get(str(code), 0) + 1
        rows.append({"name": name, "message": str(err), "result": result, "sidecar": json.dumps(result), "tags": ["via_str"]})
    stage.write_jsonl("classify/cases.jsonl", rows)
    return {
        "cases": len(rows),
        "by_code": dict(sorted(codes.items())),
        "functions": ["classify_spinnaker_error"],
        "depends_on": ["cpython str.lower"],
    }


# ======================================================================================
# Set: sysmon
# ======================================================================================


def D(*entries):
    """Directory node; ``entries`` are ``(name, node)`` in readdir order."""
    return {"type": "dir", "entries": [[name, node] for name, node in entries]}


def F(text: str):
    return {"type": "file", "text": text}


def FB(raw: bytes):
    return {"type": "file", "bytes_hex": raw.hex()}


def E(exception: str):
    """A file whose read fails with the named ``OSError`` subclass."""
    return {"type": "error", "exception": exception}


_NIC_FIELDS = ("rx_dropped", "rx_errors", "rx_crc_errors", "rx_missed_errors", "rx_packets", "tx_packets")


_SCRIPTED_ERRNO = {
    "PermissionError": errno.EACCES,
    "OSError": errno.EIO,
    "FileNotFoundError": errno.ENOENT,
    "IsADirectoryError": errno.EISDIR,
}


def _scripted_os_error(name: str, path: str) -> OSError:
    """The ``OSError`` a scripted failure stands for (``OSError`` itself means EIO)."""
    exc = OSError(_SCRIPTED_ERRNO[name], os.strerror(_SCRIPTED_ERRNO[name]), path)
    if type(exc).__name__ != name:
        raise GenError(f"scripted error {name} maps to {type(exc).__name__}")
    return exc


class FakeFS:
    """In-memory tree with explicit readdir order and injectable read errors."""

    def __init__(self, root):
        self.root = copy.deepcopy(root)

    @staticmethod
    def parts(path: str) -> "list[str]":
        return [p for p in path.split("/") if p]

    def node(self, path: str):
        node = self.root
        for part in self.parts(path):
            if node["type"] != "dir":
                raise NotADirectoryError(20, "Not a directory", path)
            for name, child in node["entries"]:
                if name == part:
                    node = child
                    break
            else:
                raise FileNotFoundError(2, "No such file or directory", path)
        return node

    def set(self, path: str, new) -> None:
        """Create/replace (``new`` is a node) or remove (``new`` is None) ``path``."""
        parts = self.parts(path)
        node = self.root
        for part in parts[:-1]:
            for name, child in node["entries"]:
                if name == part:
                    node = child
                    break
            else:
                child = D()
                node["entries"].append([part, child])
                node = child
        for entry in node["entries"]:
            if entry[0] == parts[-1]:
                if new is None:
                    node["entries"].remove(entry)
                else:
                    entry[1] = copy.deepcopy(new)
                return
        if new is not None:
            node["entries"].append([parts[-1], copy.deepcopy(new)])


class FakePath:
    """The slice of ``pathlib.Path`` that ``system_monitor`` uses, over a :class:`FakeFS`."""

    def __init__(self, fs: FakeFS, path: str):
        self._fs, self._path = fs, "/" + "/".join(FakeFS.parts(path))

    def __truediv__(self, other: str) -> "FakePath":
        return FakePath(self._fs, self._path + "/" + other)

    @property
    def name(self) -> str:
        return self._path.rsplit("/", 1)[-1]

    def exists(self) -> bool:
        try:
            self._fs.node(self._path)
        except (FileNotFoundError, NotADirectoryError):
            return False
        return True

    def is_dir(self) -> bool:
        try:
            return self._fs.node(self._path)["type"] == "dir"
        except (FileNotFoundError, NotADirectoryError):
            return False

    def iterdir(self):
        node = self._fs.node(self._path)
        if node["type"] != "dir":
            raise NotADirectoryError(20, "Not a directory", self._path)
        for name, _child in list(node["entries"]):
            yield FakePath(self._fs, self._path + "/" + name)

    def read_text(self) -> str:
        node = self._fs.node(self._path)
        if node["type"] == "dir":
            raise IsADirectoryError(21, "Is a directory", self._path)
        if node["type"] == "error":
            raise _scripted_os_error(node["exception"], self._path)
        raw = bytes.fromhex(node["bytes_hex"]) if "bytes_hex" in node else node["text"].encode("utf-8")
        # Same decoding as Path.read_text() under a UTF-8 locale (strict, universal newlines).
        return io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8").read()


class RealFS:
    """The same tree on a real temp directory (used to validate :class:`FakeFS`)."""

    def __init__(self, root, tmp: str):
        self.tmp = tmp
        self._write(tmp, root)

    def _write(self, path: str, node) -> None:
        if node["type"] == "dir":
            os.makedirs(path, exist_ok=True)
            for name, child in node["entries"]:
                self._write(os.path.join(path, name), child)
        else:
            raw = bytes.fromhex(node["bytes_hex"]) if "bytes_hex" in node else node["text"].encode("utf-8")
            with open(path, "wb") as fh:
                fh.write(raw)

    def path(self, path: str):
        import pathlib

        return pathlib.Path(self.tmp).joinpath(*FakeFS.parts(path))

    def set(self, path: str, new) -> None:
        target = str(self.path(path))
        if os.path.isdir(target):
            shutil.rmtree(target)
        elif os.path.exists(target):
            os.unlink(target)
        if new is not None:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            self._write(target, new)


def _has_error_node(node) -> bool:
    if node is None:
        return False
    if node["type"] == "error":
        return True
    return node["type"] == "dir" and any(_has_error_node(child) for _name, child in node["entries"])


def _call(fn, *args):
    try:
        return {"value": fn(*args)}
    except Exception as exc:
        return err_name(exc)


def _nic_dir(stats: dict, operstate: "str | None" = "up\n"):
    entries = []
    if operstate is not None:
        entries.append(("operstate", F(operstate)))
    entries.append(("statistics", D(*[(k, v if isinstance(v, dict) else F(v)) for k, v in stats.items()])))
    return D(*entries)


def _full_stats(seed: int) -> dict:
    return {name: "%d\n" % (seed * (i + 1)) for i, name in enumerate(_NIC_FIELDS)}


def sysmon_nic_cases():
    net = "/sys/class/net"
    cases = []

    def add(name, iface_node, interface="enp6s0", tags=()):
        tree = D(("sys", D(("class", D(("net", D((interface, iface_node)) if iface_node is not None else D()))))))
        cases.append({"name": name, "tree": tree, "sysfs_root": net, "interface": interface, "tags": list(tags)})

    add("all_fields", _nic_dir(_full_stats(7)))
    add("zero_counters", _nic_dir({k: "0\n" for k in _NIC_FIELDS}))
    add("some_fields_missing", _nic_dir({"rx_dropped": "3\n", "rx_packets": "123456789\n", "tx_packets": "42\n"}))
    add("only_last_field", _nic_dir({"tx_packets": "1\n"}))
    add("extra_files_ignored", _nic_dir({**_full_stats(3), "rx_bytes": "999\n", "collisions": "0\n"}))
    add("no_statistics_dir", D(("operstate", F("up\n"))))
    add("interface_missing", None)
    add("statistics_is_a_file", D(("statistics", F("oops\n"))), tags=["thread_dies"])
    add("field_is_a_directory", _nic_dir({**_full_stats(2), "rx_errors": D()}), tags=["thread_dies"])
    add("permission_error", _nic_dir({**_full_stats(2), "rx_crc_errors": E("PermissionError")}), tags=["thread_dies"])
    add("io_error", _nic_dir({**_full_stats(2), "rx_packets": E("OSError")}), tags=["thread_dies"])
    add("value_abc_skipped", _nic_dir({**_full_stats(2), "rx_errors": "abc\n"}))
    add("empty_file_skipped", _nic_dir({**_full_stats(2), "rx_errors": ""}))
    add("float_text_skipped", _nic_dir({**_full_stats(2), "rx_errors": "1.0\n"}))
    add("hex_text_skipped", _nic_dir({**_full_stats(2), "rx_errors": "0x10\n"}))
    add("two_numbers_skipped", _nic_dir({**_full_stats(2), "rx_errors": "1 2\n"}))
    add("invalid_utf8_skipped", _nic_dir({**_full_stats(2), "rx_errors": FB(b"\xff\xfe1\n")}))
    add("whitespace_padding", _nic_dir({**_full_stats(2), "rx_errors": "  \t17 \r\n\n"}))
    add("no_trailing_newline", _nic_dir({**_full_stats(2), "rx_errors": "17"}))
    add("u64_max", _nic_dir({**_full_stats(2), "rx_packets": "18446744073709551615\n"}))
    add("beyond_u64", _nic_dir({**_full_stats(2), "rx_packets": "340282366920938463463374607431768211456\n"}), tags=["python_int_syntax"])
    add("negative", _nic_dir({**_full_stats(2), "rx_dropped": "-5\n"}), tags=["python_int_syntax"])
    add("plus_sign", _nic_dir({**_full_stats(2), "rx_dropped": "+5\n"}), tags=["python_int_syntax"])
    add("leading_zeros", _nic_dir({**_full_stats(2), "rx_dropped": "007\n"}), tags=["python_int_syntax"])
    add("underscore_digits", _nic_dir({**_full_stats(2), "rx_dropped": "1_000\n"}), tags=["python_int_syntax"])
    add("bad_underscore_skipped", _nic_dir({**_full_stats(2), "rx_dropped": "1__0\n"}), tags=["python_int_syntax"])
    add("fullwidth_digits", _nic_dir({**_full_stats(2), "rx_dropped": "\uff11\uff12\n"}), tags=["python_int_syntax"])
    add("interface_name_veth", _nic_dir(_full_stats(5)), interface="vethc1b6e3a")
    return cases


def sysmon_cpu_tick_cases():
    cases = []

    def add(name, node, tags=()):
        cases.append({"name": name, "tree": D(("proc", D(("stat", node)) if node is not None else D())), "proc_stat": "/proc/stat", "tags": list(tags)})  # fmt: skip

    add("typical", F("cpu  4705 356 584 3699 23 0 0 0 0 0\ncpu0 1393 0 100 900 5 0 0 0 0 0\nintr 100\n"))
    add("large_counters", F("cpu  184467440737095 1 2 99999999999999 123456 7 8 9 0 0\n"))
    add("exactly_five_fields", F("cpu 1 2 3 4 5\n"))
    add("four_fields", F("cpu 1 2 3 4\n"))
    add("one_field", F("cpu 9\n"))
    add("label_only", F("cpu\n"))
    add("empty_file", F(""))
    add("blank_first_line", F("\ncpu 1 2 3 4 5\n"))
    add("tabs_and_spaces", F("cpu\t1  2\t3   4 5 6\n"))
    add("no_trailing_newline", F("cpu 10 20 30 40 50 60 70"))
    add("crlf", F("cpu 1 2 3 4 5\r\ncpu0 1 1 1 1 1\r\n"))
    add("first_line_not_cpu", F("intr 5 4 3 2 1 0\ncpu 1 2 3 4 5\n"))
    add("non_numeric", F("cpu 1 two 3 4 5\n"), tags=["thread_dies"])
    add("float_field", F("cpu 1 2.5 3 4 5\n"), tags=["thread_dies"])
    add("non_numeric_beyond_fifth", F("cpu 1 2 3 4 5 x y\n"))
    add("negative_field", F("cpu 1 -2 3 4 5\n"), tags=["python_int_syntax"])
    add("underscore_field", F("cpu 1_0 2 3 4 5\n"), tags=["python_int_syntax"])
    add("missing", None, tags=["thread_dies"])
    add("is_a_directory", D(), tags=["thread_dies"])
    add("permission_error", E("PermissionError"), tags=["thread_dies"])
    add("invalid_utf8", FB(b"cpu 1 2 3 4 5\n\xff"), tags=["thread_dies"])
    return cases


def sysmon_detect_cases():
    cases = []

    def add(name, net_node, tags=()):
        tree = D(("sys", D(("class", D(("net", net_node)) if net_node is not None else D()))))
        cases.append({"name": name, "tree": tree, "tags": list(tags)})

    def iface(state):
        return _nic_dir(_full_stats(1), state)

    add("no_sys_class_net", None)
    add("empty", D())
    add("only_lo", D(("lo", iface("unknown\n"))))
    add("lo_then_eth_up", D(("lo", iface("unknown\n")), ("enp6s0", iface("up\n"))))
    add("k13_veth_before_enp", D(("vethc1b6e3a", iface("up\n")), ("lo", iface("unknown\n")), ("enp6s0", iface("up\n"))), tags=["K13"])
    add("k13_enp_before_veth", D(("enp6s0", iface("up\n")), ("lo", iface("unknown\n")), ("vethc1b6e3a", iface("up\n"))), tags=["K13"])
    add("first_down_second_up", D(("eth0", iface("down\n")), ("eth1", iface("up\n"))))
    add("none_up_fallback_first", D(("lo", iface("unknown\n")), ("eth1", iface("down\n")), ("eth0", iface("down\n"))), tags=["K13"])
    add("all_unknown_fallback_first", D(("docker0", iface("unknown\n")), ("tun0", iface("unknown\n"))), tags=["K13"])
    add("operstate_missing_first", D(("eth0", iface(None)), ("eth1", iface("up\n"))))
    add("operstate_missing_all", D(("eth0", iface(None)), ("eth1", iface(None))), tags=["K13"])
    add("operstate_uppercase", D(("eth0", iface("UP\n")), ("eth1", iface("down\n"))))
    add("operstate_padded", D(("eth0", iface("  up \n\n")), ("eth1", iface("up\n"))))
    add("operstate_no_newline", D(("eth0", iface("down")), ("eth1", iface("up"))))
    add("operstate_empty", D(("eth0", iface("")), ("eth1", iface("up\n"))))
    add("files_are_not_candidates", D(("bonding_masters", F("bond0\n")), ("eth1", iface("up\n"))))
    add("only_files", D(("bonding_masters", F("bond0\n"))))
    add("file_and_lo", D(("bonding_masters", F("")), ("lo", iface("unknown\n"))))
    add("lo_prefix_names_are_candidates", D(("lo", iface("unknown\n")), ("lo0", iface("down\n")), ("loop", iface("up\n"))))
    add("dir_without_anything", D(("eth0", D())))
    add("operstate_is_a_directory", D(("eth0", D(("operstate", D()))), ("eth1", iface("up\n"))), tags=["error"])
    add("operstate_permission_error", D(("eth0", D(("operstate", E("PermissionError")))), ("eth1", iface("up\n"))), tags=["error"])
    add("operstate_invalid_utf8", D(("eth0", D(("operstate", FB(b"\xff")))), ("eth1", iface("up\n"))), tags=["error"])
    add("net_is_a_file", F("not a directory\n"), tags=["error"])
    return cases


def sysmon_monitor_cases():
    cases = []

    def tree(stat_text, stats, interface="enp6s0"):
        proc = D(("stat", F(stat_text))) if stat_text is not None else D()
        net = D((interface, _nic_dir(stats))) if stats is not None else D()
        return D(("sys", D(("class", D(("net", net))))), ("proc", proc))

    def stat(user, nice, system, idle, iowait, rest="0 0 0 0 0"):
        return "cpu  %d %d %d %d %d %s\ncpu0 1 1 1 1 1 0 0 0 0 0\n" % (user, nice, system, idle, iowait, rest)

    def add(name, initial, steps, interface="enp6s0", tags=()):
        cases.append({"name": name, "interface": interface, "tree": initial, "steps": steps, "tags": list(tags)})

    def step(mono, *updates):
        return {"monotonic": mono, "set": [[path, node] for path, node in updates]}

    stats_dir = "/sys/class/net/enp6s0/statistics/"

    add("no_snapshots_short_trial", tree(stat(100, 0, 50, 800, 5), _full_stats(1)), [])
    add(
        "three_snapshots",
        tree(stat(1000, 10, 500, 8000, 50), _full_stats(1)),
        [
            step(5123.456789, ("/proc/stat", F(stat(1400, 10, 700, 8800, 90))), (stats_dir + "rx_packets", F("900000\n"))),
            step(5133.456912, ("/proc/stat", F(stat(1500, 12, 720, 9700, 91))), (stats_dir + "rx_dropped", F("12\n"))),
            step(5143.457001, ("/proc/stat", F(stat(2500, 12, 900, 9700, 300)))),
        ],
        tags=["cpu_on_snapshot_0"],
    )
    add(
        "cpu_on_snapshot_0_only",
        tree(stat(0, 0, 0, 0, 0), _full_stats(4)),
        [step(10.0, ("/proc/stat", F(stat(37, 0, 13, 949, 1))))],
        tags=["cpu_on_snapshot_0"],
    )
    add(
        "zero_tick_delta",
        tree(stat(100, 0, 50, 800, 5), _full_stats(1)),
        [step(20.5), step(30.5, ("/proc/stat", F(stat(100, 0, 50, 800, 5, "9 9 9 9 9"))))],
    )
    add(
        "ticks_beyond_fifth_field_ignored",
        tree(stat(100, 0, 50, 800, 5, "0 0 0 0 0"), _full_stats(1)),
        [step(42.0, ("/proc/stat", F(stat(150, 0, 60, 880, 10, "500 600 700 0 0"))))],
    )
    add(
        "counters_go_backwards",
        tree(stat(1000, 0, 500, 8000, 50), _full_stats(1)),
        [step(77.25, ("/proc/stat", F(stat(900, 0, 450, 7900, 40)))), step(87.25, ("/proc/stat", F(stat(900, 0, 450, 8900, 20))))],
    )
    add(
        "rounding_ties",
        tree(stat(0, 0, 0, 0, 0), _full_stats(1)),
        [
            step(1.0, ("/proc/stat", F(stat(5, 0, 0, 1995, 1)))),  # 0.25 % and 0.05 %
            step(2.0, ("/proc/stat", F(stat(8, 0, 0, 3992, 4)))),  # 0.15 % and 0.15 %
            step(3.0, ("/proc/stat", F(stat(1341, 0, 0, 4659, 671)))),  # 66.65 % and 33.35 %
            step(4.0, ("/proc/stat", F(stat(1341, 0, 0, 5659, 671)))),  # 0 % busy
            step(5.0, ("/proc/stat", F(stat(2341, 0, 0, 5659, 671)))),  # 100 % busy
        ],
    )
    add(
        "wall_clock_repr",
        tree(stat(1, 1, 1, 1, 1), _full_stats(1)),
        [
            step(0.0), step(1e-05), step(0.1), step(1234567.890123), step(8640000.000000001), step(1e16), step(1.2345678901234567e17),
            step(2.5e22), step(4611686018.427388), step(0.30000000000000004),
        ],
        tags=["wall_clock"],
    )  # fmt: skip
    add("no_nic_key_without_stats", tree(stat(1, 2, 3, 4, 5), None), [step(11.0, ("/proc/stat", F(stat(2, 3, 4, 5, 6))))])
    add(
        "nic_appears_and_disappears",
        tree(stat(1, 2, 3, 4, 5), None),
        [
            step(11.0, ("/sys/class/net/enp6s0", _nic_dir({"rx_packets": "5\n", "tx_packets": "6\n"}))),
            step(21.0, ("/sys/class/net/enp6s0", None)),
            step(31.0, ("/sys/class/net/enp6s0", _nic_dir(_full_stats(9)))),
        ],
    )
    add(
        "nic_partial_fields",
        tree(stat(1, 2, 3, 4, 5), {"rx_errors": "1\n", "rx_missed_errors": "abc\n", "tx_packets": "3\n"}),
        [step(11.0), step(21.0, (stats_dir + "rx_missed_errors", F("4\n")))],
    )
    add(
        "nic_down_interface_still_read",
        tree(stat(1, 2, 3, 4, 5), None),
        [step(11.0, ("/sys/class/net/enp6s0", _nic_dir(_full_stats(2), "down\n")))],
        tags=["K13"],
    )
    add("proc_stat_unreadable_at_start", tree(None, _full_stats(1)), [step(11.0), step(21.0)], tags=["thread_dies"])
    add(
        "proc_stat_disappears",
        tree(stat(1, 2, 3, 4, 5), _full_stats(1)),
        [step(11.0, ("/proc/stat", F(stat(2, 3, 4, 5, 6)))), step(21.0, ("/proc/stat", None)), step(31.0, ("/proc/stat", F(stat(3, 4, 5, 6, 7))))],
        tags=["thread_dies"],
    )
    add(
        "proc_stat_garbage",
        tree(stat(1, 2, 3, 4, 5), _full_stats(1)),
        [step(11.0, ("/proc/stat", F("cpu a b c d e\n"))), step(21.0)],
        tags=["thread_dies"],
    )
    add(
        "nic_permission_error",
        tree(stat(1, 2, 3, 4, 5), _full_stats(1)),
        [step(11.0), step(21.0, (stats_dir + "rx_crc_errors", E("PermissionError"))), step(31.0)],
        tags=["thread_dies"],
    )
    add(
        "nic_stat_becomes_directory",
        tree(stat(1, 2, 3, 4, 5), _full_stats(1)),
        [step(11.0, (stats_dir + "rx_packets", D())), step(21.0)],
        tags=["thread_dies"],
    )
    add(
        "proc_stat_empty_then_back",
        tree(stat(1, 2, 3, 4, 5), _full_stats(1)),
        [step(11.0, ("/proc/stat", F(""))), step(21.0, ("/proc/stat", F(stat(10, 20, 30, 40, 50)))), step(31.0, ("/proc/stat", F(stat(20, 20, 30, 130, 50))))],
    )
    add(
        "proc_stat_empty_at_start",
        tree("", _full_stats(1)),
        [step(11.0, ("/proc/stat", F(stat(10, 20, 30, 40, 50)))), step(21.0, ("/proc/stat", F(stat(20, 20, 30, 130, 50))))],
    )
    add(
        "proc_stat_short_line",
        tree("cpu 10 20 30\n", _full_stats(1)),
        [step(11.0, ("/proc/stat", F("cpu 20 20 40\n"))), step(21.0, ("/proc/stat", F("cpu 20 20 40 100 7\n"))), step(31.0, ("/proc/stat", F("cpu 30 20 40\n")))],
    )
    add(
        "veth_interface",
        tree(stat(1, 2, 3, 4, 5), _full_stats(6), interface="vethc1b6e3a"),
        [step(99.5, ("/proc/stat", F(stat(11, 2, 3, 94, 5))))],
        interface="vethc1b6e3a",
        tags=["K13"],
    )
    return cases  # fmt: skip


def _run_monitor(sm, case, backend, make_path) -> dict:
    """Drive the unmodified ``SystemMonitor._loop`` with a scripted stop event and clock."""
    clock = {"now": None}
    waits = []

    class ScriptedEvent:
        def __init__(self):
            self.pending = list(case["steps"])

        def wait(self, timeout=None):
            waits.append(timeout)
            if not self.pending:
                return True  # stop() was called
            step = self.pending.pop(0)
            for path, node in step["set"]:
                backend.set(path, node)
            clock["now"] = step["monotonic"]
            return False  # the 10 s interval elapsed

    monitor = sm.SystemMonitor(
        interface=case["interface"],
        disk_device=None,
        interval_s=10.0,
        sysfs_root=make_path("/sys/class/net"),
        proc_stat=make_path("/proc/stat"),
    )
    monitor._stop_event = ScriptedEvent()
    real_time = sm.time
    sm.time = types.SimpleNamespace(monotonic=lambda: clock["now"])
    try:
        try:
            monitor._loop()
            outcome = "completed"
        except Exception as exc:
            outcome = {"thread_died": type(exc).__name__, "snapshots_before_death": len(monitor.get_snapshots())}
    finally:
        sm.time = real_time
    return {"snapshots": monitor.get_snapshots(), "outcome": outcome, "waits": waits}


def _run_detect(sm, make_path):
    real_path = sm.Path
    sm.Path = make_path
    try:
        return _call(sm.detect_network_interface)
    finally:
        sm.Path = real_path


def gen_sysmon(stage: Staging, sm, tmp: str) -> dict:
    checked = {"nic": 0, "cpu_ticks": 0, "detect": 0, "monitor": 0}
    counter = [0]

    def real_fs(tree):
        counter[0] += 1
        return RealFS(tree, os.path.join(tmp, "sysmon-%04d" % counter[0]))

    def same(kind, name, fake, real):
        if fake != real and not (fake != fake and real != real):
            raise GenError(f"sysmon {kind} case {name}: fake filesystem disagrees with the real one: {fake!r} != {real!r}")
        checked[kind] += 1

    # --- read_nic_stats ----------------------------------------------------------------
    nic_rows = []
    for case in sysmon_nic_cases():
        fs = FakeFS(case["tree"])
        result = _call(sm.read_nic_stats, case["interface"], FakePath(fs, case["sysfs_root"]))
        if not _has_error_node(case["tree"]):
            real = real_fs(case["tree"])
            same("nic", case["name"], result, _call(sm.read_nic_stats, case["interface"], real.path(case["sysfs_root"])))
        nic_rows.append({**case, "result": tv(result["value"]) if "value" in result else result})
    stage.write_jsonl("sysmon/read_nic_stats.jsonl", nic_rows)

    # --- read_cpu_ticks ----------------------------------------------------------------
    tick_rows = []
    for case in sysmon_cpu_tick_cases():
        fs = FakeFS(case["tree"])
        result = _call(sm.read_cpu_ticks, FakePath(fs, case["proc_stat"]))
        if not _has_error_node(case["tree"]):
            real = real_fs(case["tree"])
            same("cpu_ticks", case["name"], result, _call(sm.read_cpu_ticks, real.path(case["proc_stat"])))
        tick_rows.append({**case, "result": tv(result["value"]) if "value" in result else result})
    stage.write_jsonl("sysmon/read_cpu_ticks.jsonl", tick_rows)

    # --- compute_cpu_utilization -------------------------------------------------------
    util_rows = []
    keys = ("user", "nice", "system", "idle", "iowait")

    def add_util(name, prev, curr):
        result = _call(sm.compute_cpu_utilization, dict(prev), dict(curr))
        util_rows.append({"name": name, "prev": tv(prev), "curr": tv(curr), "result": tv(result["value"]) if "value" in result else result})  # fmt: skip

    add_util("no_delta", dict(zip(keys, (1, 2, 3, 4, 5))), dict(zip(keys, (1, 2, 3, 4, 5))))
    add_util("both_empty", {}, {})
    add_util("prev_empty", {}, dict(zip(keys, (10, 0, 5, 80, 5))))
    add_util("curr_empty", dict(zip(keys, (10, 0, 5, 80, 5))), {})
    add_util("no_idle_keys", {"user": 1, "nice": 1, "system": 1}, {"user": 5, "nice": 1, "system": 2})
    add_util("idle_only_in_curr", {"user": 1, "nice": 1, "system": 1}, {"user": 5, "nice": 1, "system": 2, "idle": 10, "iowait": 1})
    add_util("all_idle", dict(zip(keys, (0, 0, 0, 0, 0))), dict(zip(keys, (0, 0, 0, 1000, 0))))
    add_util("all_busy", dict(zip(keys, (0, 0, 0, 0, 0))), dict(zip(keys, (1000, 0, 0, 0, 0))))
    add_util("all_iowait", dict(zip(keys, (0, 0, 0, 0, 0))), dict(zip(keys, (0, 0, 0, 0, 1000))))
    add_util("negative_delta", dict(zip(keys, (100, 0, 50, 800, 50))), dict(zip(keys, (90, 0, 45, 700, 40))))
    add_util("idle_decreases", dict(zip(keys, (100, 0, 50, 800, 50))), dict(zip(keys, (300, 0, 50, 700, 50))))
    add_util("huge_counters", dict(zip(keys, (2**62, 2**61, 2**60, 2**63, 2**59))), dict(zip(keys, (2**62 + 7, 2**61, 2**60 + 3, 2**63 + 90, 2**59 + 1))))
    rng = SplitMix64(SEED_CPU)
    for index in range(2000):
        scale = rng.pick((20, 1000, 24_000, 10**7))
        prev = {k: rng.below(10**9) for k in keys}
        curr = {k: prev[k] + rng.below(scale) for k in keys}
        if rng.chance(1, 20):
            curr["idle"] = prev["idle"]
        if rng.chance(1, 20):
            curr = dict(list(curr.items())[: rng.span(1, 4)])
            prev = {k: prev[k] for k in curr}
        add_util("random/%04d" % index, prev, curr)
    stage.write_jsonl("sysmon/compute_cpu_utilization.jsonl", util_rows)

    # --- detect_network_interface ------------------------------------------------------
    detect_rows = []
    for case in sysmon_detect_cases():
        fs = FakeFS(case["tree"])
        result = _run_detect(sm, lambda p, fs=fs: FakePath(fs, p))
        if not _has_error_node(case["tree"]):
            # The real directory order is the kernel's; replay it through the fake.
            real = real_fs(case["tree"])
            reordered = FakeFS(case["tree"])
            try:
                net = reordered.node("/sys/class/net")
            except (FileNotFoundError, NotADirectoryError):
                net = None
            if net is not None and net["type"] == "dir":
                order = os.listdir(str(real.path("/sys/class/net")))
                net["entries"].sort(key=lambda entry: order.index(entry[0]))
            same(
                "detect",
                case["name"],
                _run_detect(sm, lambda p, fs=reordered: FakePath(fs, p)),
                _run_detect(sm, lambda p, real=real: real.path(p)),
            )
        detect_rows.append({**case, "result": result["value"] if "value" in result else result})
    stage.write_jsonl("sysmon/detect_network_interface.jsonl", detect_rows)

    # --- SystemMonitor -----------------------------------------------------------------
    monitor_rows = []
    for case in sysmon_monitor_cases():
        fs = FakeFS(case["tree"])
        result = _run_monitor(sm, case, fs, lambda p, fs=fs: FakePath(fs, p))
        scripted_errors = _has_error_node(case["tree"]) or any(_has_error_node(n) for s in case["steps"] for _p, n in s["set"])
        if not scripted_errors:
            real = real_fs(case["tree"])
            same("monitor", case["name"], result, _run_monitor(sm, case, real, real.path))
        # Event.wait(10.0) is called once per elapsed interval plus the final, stopping call. A
        # monitor that died made 0 calls (baseline read failed) or one per snapshot attempt.
        n_waits = len(result["waits"])
        if result["outcome"] == "completed":
            waits_ok = n_waits == len(case["steps"]) + 1
        else:
            taken = result["outcome"]["snapshots_before_death"]
            waits_ok = n_waits == taken + 1 or (n_waits == 0 and taken == 0)
        if not waits_ok or any(w != 10.0 for w in result["waits"]):
            raise GenError(f"sysmon monitor case {case['name']}: unexpected Event.wait sequence {result['waits']}")
        monitor_rows.append(
            {
                "name": case["name"],
                "interface": case["interface"],
                "interval_s": tv(10.0),
                "tree": case["tree"],
                "steps": [{"monotonic": tv(float(s["monotonic"])), "set": s["set"]} for s in case["steps"]],
                "tags": case["tags"],
                "outcome": result["outcome"],
                "waits": len(result["waits"]),
                "snapshots": tv(result["snapshots"]),
                "sidecar": json.dumps(result["snapshots"]),
            }
        )
    stage.write_jsonl("sysmon/system_monitor.jsonl", monitor_rows)
    return {
        "read_nic_stats": len(nic_rows),
        "read_cpu_ticks": len(tick_rows),
        "compute_cpu_utilization": len(util_rows),
        "detect_network_interface": len(detect_rows),
        "system_monitor": len(monitor_rows),
        "cross_checked_against_real_filesystem": checked,
        "functions": ["read_nic_stats", "read_cpu_ticks", "compute_cpu_utilization", "detect_network_interface", "SystemMonitor._loop", "SystemMonitor._take_snapshot"],
        "depends_on": ["cpython int/str/round", "utf-8 locale"],
        "quirks": ["K13"],
    }  # fmt: skip


# ======================================================================================
# Set: system_info
# ======================================================================================

_CPUINFO_TYPICAL = (
    "processor\t: 0\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 183\n"
    "model name\t: 13th Gen Intel(R) Core(TM) i9-13900K\nstepping\t: 1\ncpu MHz\t\t: 3000.000\n\n"
    "processor\t: 1\nvendor_id\t: GenuineIntel\nmodel name\t: A different second core\n"
)


def system_info_cases():
    linux = {"system": "Linux", "node": "acq-host-01", "release": "6.8.0-139-generic", "version": "#149-Ubuntu SMP PREEMPT_DYNAMIC Tue Sep  9 10:00:00 UTC 2025", "machine": "x86_64"}  # fmt: skip
    cases = []

    def add(name, cpuinfo, plat=None, tags=()):
        cases.append({"name": name, "platform": plat or linux, "cpuinfo": cpuinfo, "tags": list(tags)})

    def text(s):
        return {"text": s}

    add("typical_intel", text(_CPUINFO_TYPICAL))
    add("amd", text("processor\t: 0\nmodel name\t: AMD Ryzen 9 7950X 16-Core Processor\n"))
    add("value_with_colons", text("model name\t: Vendor: Model: X\n"))
    add("no_space_after_colon", text("model name:Tight\n"))
    add("no_model_name_arm", text("processor\t: 0\nBogoMIPS\t: 108.00\nFeatures\t: fp asimd\nHardware\t: BCM2835\n"))
    add("empty_file", text(""))
    add("empty_value", text("model name\t:\n"))
    add("whitespace_value", text("model name\t:   \t \n"))
    add("padded_value", text("model name\t:    Padded   CPU  \t\n"))
    add("no_colon", text("model name without a colon\nmodel name\t: Never reached\n"), tags=["exception_branch"])
    add("substring_in_other_line", text("flags\t: fpu model name vme\nmodel name\t: Never reached\n"))
    add("substring_in_other_line_no_colon", text("x model name y\n"), tags=["exception_branch"])
    add("capitalised_not_matched", text("Model Name\t: Not matched\n"))
    add("crlf", text("processor\t: 0\r\nmodel name\t: CRLF CPU\r\n"))
    add("no_trailing_newline", text("model name\t: Last line"))
    add("non_ascii", text("model name\t: Pr\u00fcf\u2713 CPU \u65e5\u672c\n"))
    add("first_of_many", text("model name\t: First\nmodel name\t: Second\n"))
    add("missing_file", {"raise": "FileNotFoundError"}, tags=["exception_branch"])
    add("permission_denied", {"raise": "PermissionError"}, tags=["exception_branch"])
    add("is_a_directory", {"raise": "IsADirectoryError"}, tags=["exception_branch"])
    add("invalid_utf8_before_match", {"bytes_hex": b"vendor\t: \xff\xfe\nmodel name\t: Never reached\n".hex()}, tags=["exception_branch", "utf8_locale"])
    add("platform_other_os", text(_CPUINFO_TYPICAL), {"system": "Darwin", "node": "mac.local", "release": "23.1.0", "version": "Darwin Kernel Version 23.1.0", "machine": "arm64"})
    add("platform_empty", text(""), {"system": "", "node": "", "release": "", "version": "", "machine": ""})
    add("platform_non_ascii", text(_CPUINFO_TYPICAL), {"system": "Linux", "node": "labor-rechner-\u00fc\u2713", "release": "6.8.0", "version": '#1 SMP "quoted" \\ backslash', "machine": "x86_64"})
    return cases  # fmt: skip


def run_system_info(fra, case) -> dict:
    spec = case["cpuinfo"]
    opened = []

    def fake_open(path, mode="r", *args, **kwargs):
        opened.append([path, mode])
        if path != "/proc/cpuinfo" or mode != "r" or args or kwargs:
            raise GenError(f"get_detailed_processor_info opened {path!r} with unexpected arguments")
        if "raise" in spec:
            raise _scripted_os_error(spec["raise"], path)
        raw = bytes.fromhex(spec["bytes_hex"]) if "bytes_hex" in spec else spec["text"].encode("utf-8")
        # open(path, "r") under a UTF-8 locale: strict decoding, universal newlines.
        return io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8")

    plat = case["platform"]
    fake_platform = types.SimpleNamespace(
        system=lambda: plat["system"],
        node=lambda: plat["node"],
        release=lambda: plat["release"],
        version=lambda: plat["version"],
        machine=lambda: plat["machine"],
    )
    real_platform = fra.platform
    fra.platform = fake_platform
    fra.open = fake_open  # module global, shadows the builtin inside the engine module only
    try:
        info = bare_recorder(fra).get_system_info()
    finally:
        fra.platform = real_platform
        del fra.open
    if opened != [["/proc/cpuinfo", "r"]]:
        raise GenError(f"unexpected opens in get_system_info: {opened}")
    return info


def gen_system_info(stage: Staging, fra) -> dict:
    rows = []
    for case in system_info_cases():
        info = run_system_info(fra, case)
        rows.append({**case, "result": info, "sidecar": json.dumps(info)})
    stage.write_jsonl("system_info/cases.jsonl", rows)
    return {
        "cases": len(rows),
        "functions": ["FlirRecorder.get_system_info", "FlirRecorder.get_detailed_processor_info"],
        "depends_on": ["cpython str", "utf-8 locale"],
        "note": "platform.* and /proc/cpuinfo are scripted; no value of the generating host is recorded",
    }


# ======================================================================================
# MANIFEST and driver
# ======================================================================================


def library_versions() -> dict:
    import numpy
    import pandas
    import starlette
    import yaml

    def optional(name):
        try:
            return __import__(name).__version__
        except ImportError:
            return None

    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "json_c_accelerator": json.encoder.c_make_encoder is not None,
        "float_repr_style": sys.float_repr_style,
        "preferred_encoding": locale.getpreferredencoding(False),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "bottleneck": optional("bottleneck"),
        "numexpr": optional("numexpr"),
        "PyYAML": yaml.__version__,
        "libyaml": bool(yaml.__with_libyaml__),
        "starlette": starlette.__version__,
    }


def build_manifest(stage: Staging, oracle: dict, fra, sm, sets: dict) -> dict:
    functions = {
        "flir_recording_api.calculate_timespread_drift": fra.calculate_timespread_drift,
        "flir_recording_api.classify_spinnaker_error": fra.classify_spinnaker_error,
        "flir_recording_api.FlirRecorder.get_config_hash": fra.FlirRecorder.get_config_hash,
        "flir_recording_api.FlirRecorder.get_system_info": fra.FlirRecorder.get_system_info,
        "flir_recording_api.FlirRecorder.get_detailed_processor_info": fra.FlirRecorder.get_detailed_processor_info,
        "flir_recording_api.FlirRecorder.update_filename": fra.FlirRecorder.update_filename,
        "flir_recording_api.FlirRecorder.process_serial_data": fra.FlirRecorder.process_serial_data,
        "system_monitor.read_nic_stats": sm.read_nic_stats,
        "system_monitor.read_cpu_ticks": sm.read_cpu_ticks,
        "system_monitor.compute_cpu_utilization": sm.compute_cpu_utilization,
        "system_monitor.detect_network_interface": sm.detect_network_interface,
        "system_monitor.SystemMonitor": sm.SystemMonitor,
    }
    files = {}
    for rel in sorted(stage.files):
        path = os.path.join(stage.root, rel)
        files[rel] = {"bytes": os.path.getsize(path), "sha256": sha256_file(path)}
    status = guards.status()
    return {
        "fixture_set": "B1 pure functions",
        "work_package": "WP03",
        "equivalence_level": "E0",
        "generator": GENERATOR_REL,
        "generator_sha256": sha256_file(os.path.join(REPO_ROOT, GENERATOR_REL)),
        "arguments": {
            "pyjson_trees": N_PYJSON_TREES,
            "pyround_cases": N_PYROUND,
            "timespread_property_cases": N_TIMESPREAD_PROPERTY,
            "seeds": {
                "hash": "%016x" % SEED_HASH,
                "pyjson": "%016x" % SEED_PYJSON,
                "pyround": "%016x" % SEED_PYROUND,
                "timespread": "%016x" % SEED_TIMESPREAD,
                "serial_decode": "%016x" % SEED_SERIAL,
                "sysmon_cpu": "%016x" % SEED_CPU,
            },
        },
        "regeneration": "python3 rust_acquisition/oracle/gen_pure.py --check  (byte-identical no-op expected)",
        "oracle": {
            **oracle,
            "function_source_sha256": {name: source_sha(obj) for name, obj in functions.items()},
            "pyspin": "inert stub; no function exercised by B1 touches PySpin",
        },
        "guards": {"no_hw": bool(status["no_hw"]), "no_datajoint": bool(status["no_datajoint"])},
        "libraries": library_versions(),
        "provisional": {
            "status": "provisional",
            "reason": "D11 (pip freeze of the production acquisition image) has not been provided. These goldens were "
            "generated with the development container's packages listed under 'libraries'.",
            "version_sensitive_sets": {
                "timespread": ["pandas", "numpy"],
                "hash": ["PyYAML", "libyaml"],
                "pyjson": ["starlette (compact profiles only)"],
            },
            "version_insensitive_sets": ["pyround", "update_filename", "serial_decode", "classify", "sysmon", "system_info"],
            "action": "when D11 arrives, rerun the generator in a venv pinned to it; any changed file goes through the "
            "plan 11 rework protocol",
        },
        "quirk_decisions": {
            "K1": "fixed in O (D2); not exercised by B1",
            "K31": "fixed in O (D13); not exercised by B1",
            "K9": "update_filename chains record every successive name, so a double call is two steps",
            "K10": "acquisition_frame_rate is an input of the update_filename cases",
            "K11": "round() is ties-to-even; tie cases are tagged K11",
            "K13": "detect_network_interface: first 'up' non-lo entry in readdir order, else the first candidate; "
            "readdir order is explicit in every fixture tree",
            "K16": "excluded serials are removed from camera-info before hashing",
            "K36": "compact (WebSocket) allows NaN; compact_strict (REST) fails with ValueError",
        },
        "sets": sets,
        "files": files,
    }


def generate(root: str, configs_dir: str, oracle_tree: "str | None", jobs: int) -> None:
    """Generate the complete fixture set under ``root`` (an empty directory)."""
    guards.verify()
    if locale.getpreferredencoding(False).lower().replace("-", "") != "utf8":
        raise GenError("the generator needs a UTF-8 locale (file reads in the oracle use the locale encoding)")
    stage = Staging(root)
    with tempfile.TemporaryDirectory(prefix="mct-gen-pure-") as tmp:
        oracle = describe_external_oracle(oracle_tree) if oracle_tree else materialise_oracle(tmp)
        fra, sm = load_oracle(oracle["tree"])
        sets = {
            "hash": gen_hash(stage, fra, configs_dir),
            "pyjson": gen_pyjson(stage),
            "pyround": gen_pyround(stage),
            "timespread": gen_timespread(stage, fra, jobs),
            "update_filename": gen_update_filename(stage, fra),
            "serial_decode": gen_serial_decode(stage, fra),
            "classify": gen_classify(stage, fra),
            "sysmon": gen_sysmon(stage, sm, tmp),
            "system_info": gen_system_info(stage, fra),
        }
        guards.verify()
        if guards.violation_count() != 0:
            raise GenError("a guard was tripped while generating; the fixtures are not trustworthy")
        manifest = build_manifest(stage, oracle["description"], fra, sm, sets)
    _check_plain(manifest, "MANIFEST.json")
    stage.write_text("MANIFEST.json", json.dumps(manifest, indent=1, ensure_ascii=True, allow_nan=False) + "\n")


HAND_WRITTEN = ("README.md",)  # files in the fixture dir that the generator does not own


def list_files(root: str) -> "list[str]":
    out = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            out.append(os.path.relpath(os.path.join(dirpath, name), root).replace(os.sep, "/"))
    return sorted(out)


def compare(staged: str, target: str) -> "tuple[list[str], list[str], list[str]]":
    new = set(list_files(staged))
    old = set(list_files(target)) - set(HAND_WRITTEN) if os.path.isdir(target) else set()
    added = sorted(new - old)
    removed = sorted(old - new)
    changed = sorted(
        rel for rel in new & old if not filecmp.cmp(os.path.join(staged, rel), os.path.join(target, rel), shallow=False)
    )
    return added, removed, changed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default=DEFAULT_OUT, help="fixture directory (default: %(default)s)")
    parser.add_argument("--check", action="store_true", help="regenerate into a temp dir and compare with --out; write nothing")
    parser.add_argument(
        "--configs",
        default=None,
        help="directory of camera config YAMLs, read-only (default: /configs, or the copies under "
        "<out>/hash/configs when /configs does not exist)",
    )
    parser.add_argument("--oracle-tree", default=None, help="an O tree built by oracle/make_oracle_tree.sh (default: build O from git objects)")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="worker processes for the pandas cases (does not affect the output)")
    args = parser.parse_args(argv)  # fmt: skip

    out = os.path.abspath(args.out)
    configs = args.configs
    if configs is None:
        configs = DEFAULT_CONFIGS if os.path.isdir(DEFAULT_CONFIGS) else os.path.join(out, "hash", "configs")
    if not os.path.isdir(configs):
        parser.error(f"camera config directory not found: {configs}")

    with tempfile.TemporaryDirectory(prefix="mct-gen-pure-out-") as staged:
        try:
            generate(staged, os.path.abspath(configs), args.oracle_tree, max(1, args.jobs))
        except GenError as exc:
            print(f"gen_pure: FAILED: {exc}", file=sys.stderr)
            return 2
        added, removed, changed = compare(staged, out)
        total = len(list_files(staged))
        if args.check:
            for label, rels in (("missing", added), ("stale", removed), ("differs", changed)):
                for rel in rels:
                    print(f"gen_pure --check: {label}: {rel}")
            if added or removed or changed:
                print(f"gen_pure --check: FAILED ({len(added)} missing, {len(removed)} stale, {len(changed)} differing of {total})")
                return 1
            print(f"gen_pure --check: OK, regeneration is a no-op ({total} files byte-identical)")
            return 0
        for rel in removed:
            os.unlink(os.path.join(out, rel))
        for rel in added + changed:
            dest = os.path.join(out, rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.copyfile(os.path.join(staged, rel), dest)
        for dirpath, dirnames, filenames in os.walk(out, topdown=False):
            if not dirnames and not filenames and dirpath != out:
                os.rmdir(dirpath)
        print(f"gen_pure: {total} files; {len(added)} added, {len(changed)} changed, {len(removed)} removed in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
