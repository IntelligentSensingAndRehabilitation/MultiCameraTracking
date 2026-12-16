"""Locate the Python oracle tree O and load functions from it without PySpin.

O (plan §2.1) is commit ``4e91529`` plus the two upstream fixes
(``fix/first-segment-dropped-frame`` and ``fix/stale-stop-latch``). The tools
need three things from it:

* ``calculate_timespread_drift`` (live rule "spread recomputed by Python"),
* ``write_metadata_queue`` / ``write_image_queue`` (self-test: Python vs Python),
* ``diagnostics/json_parser.py`` (B7 parity).

``flir_recording_api.py`` imports ``PySpin`` at module level, so it is never
imported. Instead the wanted function definitions are cut out of the source with
``ast`` and executed, unmodified, in a namespace holding only the library names
they use. The code that runs is therefore exactly the oracle's.

Where O comes from, first match wins:

1. ``$MCT_ORACLE_TREE``: a directory containing ``multi_camera/`` (what WP02's
   ``oracle/make_oracle_tree.sh`` builds).
2. A cached build under the system temp directory, made here from
   ``git show 4e91529:<file>`` plus the two patches. The patches are taken from
   ``rust_acquisition/oracle/patches/000{1,2}-*.patch`` when WP02 has exported
   them, otherwise from the two fix worktrees (``git diff --cached 4e91529``,
   which reads them whether the fix is staged or committed; nothing is written
   there).
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .common import REPO_ROOT, RUST_ACQ_DIR, EquivError

BASE_COMMIT = "4e91529"
FRA = "multi_camera/acquisition/flir_recording_api.py"
JSON_PARSER = "multi_camera/acquisition/diagnostics/json_parser.py"
#: (worktree, patch-file glob) in application order (plan §2.1).
PATCH_SOURCES = (
    (Path("/workspaces/mct-worktrees/fix-dropped-frame"), "0001-*.patch"),
    (Path("/workspaces/mct-worktrees/fix-stale-stop"), "0002-*.patch"),
)
#: Marker strings that prove each fix is present in O's ``fra:``.
FIX_MARKERS = ("out_video is not None", "self.stop_frame_set.clear()")


@dataclass(frozen=True)
class OracleTree:
    root: Path
    provenance: str
    fra_sha256: str

    def path(self, rel: str) -> Path:
        return self.root / rel


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git(args: Sequence[str], cwd: Path) -> bytes:
    try:
        return subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        err = getattr(e, "stderr", b"") or b""
        raise EquivError(f"git {' '.join(args)} failed in {cwd}: {err.decode(errors='replace').strip() or e}") from e


def _patches() -> List[bytes]:
    out = []
    exported = RUST_ACQ_DIR / "oracle" / "patches"
    for worktree, pattern in PATCH_SOURCES:
        files = sorted(exported.glob(pattern)) if exported.is_dir() else []
        if files:
            out.append(files[0].read_bytes())
        elif worktree.is_dir():
            out.append(_git(["diff", "--cached", BASE_COMMIT, "--", FRA], worktree))
        else:
            raise EquivError(
                f"cannot build the oracle tree: neither {exported}/{pattern} nor {worktree} exists; "
                "set MCT_ORACLE_TREE to a tree built by oracle/make_oracle_tree.sh")
    return out


def _check_fra(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    missing = [m for m in FIX_MARKERS if m not in text]
    if missing:
        raise EquivError(f"{path} is not the oracle O: fix marker(s) missing: {missing}")


def _build_cached() -> OracleTree:
    patches = _patches()
    base = {rel: _git(["show", f"{BASE_COMMIT}:{rel}"], REPO_ROOT) for rel in (FRA, JSON_PARSER)}
    h = hashlib.sha256()
    for blob in [*base.values(), *patches]:
        h.update(hashlib.sha256(blob).digest())
    key = h.hexdigest()[:16]
    root = Path(tempfile.gettempdir()) / f"mct-equiv-oracle-{os.getuid()}-{key}"
    done = root / ".complete"
    if not done.exists():
        build = Path(tempfile.mkdtemp(prefix=f"mct-equiv-oracle-build-{key}-"))
        for rel, blob in base.items():
            (build / rel).parent.mkdir(parents=True, exist_ok=True)
            (build / rel).write_bytes(blob)
        for i, patch in enumerate(patches, 1):
            pf = build / f".patch{i}"
            pf.write_bytes(patch)
            proc = subprocess.run(["patch", "-p1", "--no-backup-if-mismatch", "-s", "-i", pf.name],
                                  cwd=str(build), capture_output=True, text=True)
            if proc.returncode != 0:
                raise EquivError(f"oracle patch {i} does not apply: {proc.stdout}{proc.stderr}")
        (build / ".complete").write_text(key)
        try:
            os.rename(build, root)
        except OSError:
            if not done.exists():  # lost a race to something that is not a finished build
                raise
    _check_fra(root / FRA)
    return OracleTree(root, f"built from {BASE_COMMIT} + {len(patches)} patch(es), key {key}",
                      sha256_file(root / FRA))


_CACHE: Dict[str, OracleTree] = {}


def oracle_tree() -> OracleTree:
    """Return O, building the cached copy on first use."""
    env = os.environ.get("MCT_ORACLE_TREE", "")
    if env in _CACHE:
        return _CACHE[env]
    if env:
        root = Path(env)
        if not (root / FRA).is_file():
            raise EquivError(f"MCT_ORACLE_TREE={env} has no {FRA}")
        _check_fra(root / FRA)
        tree = OracleTree(root, f"MCT_ORACLE_TREE={env}", sha256_file(root / FRA))
    else:
        tree = _build_cached()
    _CACHE[env] = tree
    return tree


def extract_functions(source: str, names: Sequence[str], optional: Sequence[str] = ()) -> str:
    """Return the verbatim source of the named module-level functions.

    ``optional`` names are included when the source defines them (helpers that
    exist in O but not in every base revision)."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    out = []
    found = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and (node.name in names or node.name in optional):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
            out.append("".join(lines[start:node.end_lineno]))
            found.add(node.name)
    missing = [n for n in names if n not in found]
    if missing:
        raise EquivError(f"function(s) not found in the oracle source: {missing}")
    return "\n\n".join(out)


#: Module-level helpers of ``fra:`` that the loadable functions call.
FRA_HELPERS = ("_open_video_writer",)


def load_fra_functions(names: Sequence[str], tree: Optional[OracleTree] = None) -> Dict[str, Any]:
    """Execute the named functions of O's ``flir_recording_api.py`` and return them.

    The namespace holds the same library names the module binds at its top (minus
    PySpin and simple_pyspin, which the writer and spread functions do not use).
    """
    tree = tree or oracle_tree()
    src_path = tree.path(FRA)
    code = extract_functions(src_path.read_text(encoding="utf-8"), names, FRA_HELPERS)
    import datetime
    import json
    import time
    from queue import Queue

    import cv2
    import numpy as np
    import pandas as pd

    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover - tqdm is a dependency of the Python engine
        class tqdm:  # type: ignore[no-redef]
            @staticmethod
            def write(msg: str) -> None:
                print(msg)

    ns: Dict[str, Any] = {
        "__name__": "mct_oracle_fra", "np": np, "pd": pd, "cv2": cv2, "json": json, "os": os,
        "time": time, "datetime": datetime, "Queue": Queue, "tqdm": tqdm,
    }
    exec(compile(code, str(src_path), "exec"), ns)  # noqa: S102 - the oracle's own code
    return {n: ns[n] for n in names}


def load_json_parser(tree: Optional[OracleTree] = None) -> Any:
    """Import O's ``json_parser`` by file path (no ``multi_camera`` package import)."""
    tree = tree or oracle_tree()
    path = tree.path(JSON_PARSER)
    name = f"mct_oracle_json_parser_{hashlib.sha256(str(path).encode()).hexdigest()[:8]}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise EquivError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return mod
