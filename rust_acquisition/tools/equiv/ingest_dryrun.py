"""Ingest dry-run: would DataJoint ingest find these recordings? (plan §9.0 item 4)

DataJoint ingest and calibration hard-code ``.mp4`` (blocker B4); the DJ bridge
therefore remuxes ``{base}.{serial}.mkv`` to ``{base}.{serial}.mp4`` before a
push. This tool checks a session directory **in the state ingest would see it**
(after the remux), using copies of the discovery predicates:

=====================================  ========================================
copied predicate                       source
=====================================  ========================================
:func:`import_recording_discovery`     ``multi_camera/datajoint/multi_camera_dj.py``
                                       ``import_recording`` (``os.listdir`` loop)
:func:`push_calibration_discovery`     ``multi_camera/backend/recording_db.py``
                                       ``_push_calibration_videos`` (``glob``)
:func:`calibration_camera_ids`         ``multi_camera/analysis/calibration.py``
                                       ``run_AniposeLib_calibration`` (regex) and
                                       ``insert_calibration_videos`` (``glob``)
=====================================  ========================================

It must never import ``multi_camera.datajoint`` (that connects to the production
database), so the predicates are **copied pure functions**. To notice when the
originals change, ``ingest_predicates.lock.json`` pins a hash of each original
statement (``ast.unparse`` of the statement, so comments and formatting do not
matter). The dry-run fails with ``predicates_stale`` when a hash differs; the
copy below must then be updated and the lock regenerated with ``--relock``.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if __package__ in (None, ""):  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import equiv  # noqa: F401

    __package__ = "equiv"

from .common import EQUIV_DIR, REPO_ROOT, EquivError, Report, load_json

LOCK_FILE = EQUIV_DIR / "ingest_predicates.lock.json"

#: The original statements the copies are taken from. ``scope`` selects the
#: innermost statement containing ``needle`` or the function-level one (``top``).
SOURCES: Tuple[Dict[str, str], ...] = (
    {"id": "import_recording.listdir_loop", "file": "multi_camera/datajoint/multi_camera_dj.py",
     "function": "import_recording", "needle": "os.listdir(vid_path)", "scope": "top"},
    {"id": "push_calibration_videos.glob", "file": "multi_camera/backend/recording_db.py",
     "function": "_push_calibration_videos", "needle": "glob.glob(", "scope": "innermost"},
    {"id": "push_calibration_videos.prefix", "file": "multi_camera/backend/recording_db.py",
     "function": "_push_calibration_videos", "needle": "startswith('calibration_')", "scope": "innermost"},
    {"id": "insert_calibration_videos.glob", "file": "multi_camera/analysis/calibration.py",
     "function": "insert_calibration_videos", "needle": "glob.glob(", "scope": "innermost"},
    {"id": "run_AniposeLib_calibration.glob", "file": "multi_camera/analysis/calibration.py",
     "function": "run_AniposeLib_calibration", "needle": "glob.glob(", "scope": "innermost"},
    {"id": "run_AniposeLib_calibration.regex_loop", "file": "multi_camera/analysis/calibration.py",
     "function": "run_AniposeLib_calibration", "needle": "re.search(", "scope": "top"},
)


# ---------------------------------------------------------------------------
# Copied predicates (keep textually close to the originals)
# ---------------------------------------------------------------------------


def import_recording_discovery(vid_base: str, listing: Sequence[str], vid_path: str = ".") -> Tuple[List[str], List[str]]:
    """Copy of the search loop of ``import_recording``. ``listing`` stands in for
    ``os.listdir(vid_path)``. Returns ``(vids, rejected)``."""
    vids = []
    rejected = []
    for v in listing:
        base, ext = os.path.splitext(v)
        if ext == ".mp4" and len(base.split(".")) == 2 and base.split(".")[0] == vid_base:
            vids.append(os.path.join(vid_path, v))
        elif ext.lower() == ".mp4":
            rejected.append(v)
    return vids, rejected


def push_calibration_discovery(cal_filename: str, listing: Sequence[str]) -> Tuple[List[str], Optional[str]]:
    """Copy of the discovery in ``_push_calibration_videos``: the sorted glob
    ``{vid_basename}.*.mp4`` and the ``calibration_`` prefix rule. Returns
    ``(vids, skip reason or None)``."""
    vid_path, vid_basename = os.path.split(cal_filename)
    # glob.glob(os.path.join(vid_path, f"{vid_basename}.*.mp4")): fnmatch on the
    # directory listing, hidden files excluded, with glob's escaping rules.
    pattern = f"{vid_basename}.*.mp4"
    vids = sorted(os.path.join(vid_path, n) for n in listing
                  if fnmatch.fnmatchcase(n, pattern) and not (n.startswith(".") and not pattern.startswith(".")))
    if not vids:
        return [], "no matching .mp4 files"
    if not vid_basename.startswith("calibration_"):
        return vids, "basename must start with 'calibration_'"
    return vids, None


def calibration_camera_ids(video_paths: Sequence[str]) -> Dict[int, List[str]]:
    """Copy of the camera-id extraction of ``run_AniposeLib_calibration``."""
    camera_videos: Dict[int, List[str]] = {}
    for video_path in video_paths:
        filename = os.path.basename(video_path)
        match = re.search(r'\.(\d+)\.mp4$', filename)
        if match:
            camera_id = int(match.group(1))
            camera_videos[camera_id] = [video_path]
    return camera_videos


# ---------------------------------------------------------------------------
# Staleness
# ---------------------------------------------------------------------------


def _statement(tree: ast.AST, function: str, needle: str, scope: str) -> ast.stmt:
    funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function]
    if len(funcs) != 1:
        raise EquivError(f"expected exactly one function {function!r}, found {len(funcs)}")
    body = funcs[0].body
    tops = [s for s in body if needle in ast.unparse(s)]
    if len(tops) != 1:
        raise EquivError(f"{function}: {len(tops)} top-level statement(s) contain {needle!r}, expected 1")
    node: ast.stmt = tops[0]
    if scope == "top":
        return node
    while True:
        # ast.walk is breadth-first, so the first hit is the outermost nested statement.
        nested = [c for c in ast.walk(node)
                  if c is not node and isinstance(c, ast.stmt) and needle in ast.unparse(c)]
        if not nested:
            return node
        node = nested[0]


def source_hashes(repo_root: Path = REPO_ROOT) -> Dict[str, str]:
    """sha256 of ``ast.unparse`` of every pinned original statement."""
    out: Dict[str, str] = {}
    trees: Dict[str, ast.AST] = {}
    for src in SOURCES:
        path = Path(repo_root) / src["file"]
        if src["file"] not in trees:
            try:
                trees[src["file"]] = ast.parse(path.read_text(encoding="utf-8"))
            except (OSError, SyntaxError) as e:
                raise EquivError(f"cannot read {path}: {e}") from e
        stmt = _statement(trees[src["file"]], src["function"], src["needle"], src["scope"])
        out[src["id"]] = hashlib.sha256(ast.unparse(stmt).encode("utf-8")).hexdigest()
    return out


def check_staleness(report: Report, repo_root: Path = REPO_ROOT, lock_file: Path = LOCK_FILE) -> bool:
    """Compare the working tree's predicate sources with the lock. Returns freshness."""
    report.ran("predicates_stale")
    try:
        lock = load_json(lock_file)["sha256"]
        current = source_hashes(repo_root)
    except (EquivError, KeyError, TypeError) as e:
        report.fail("predicates_stale", f"cannot verify the copied predicates: {e}")
        return False
    fresh = True
    for src in SOURCES:
        if lock.get(src["id"]) != current[src["id"]]:
            fresh = False
            report.fail("predicates_stale", f"{src['file']}::{src['function']} changed where it contains "
                        f"{src['needle']!r}; update the copy in ingest_dryrun.py, then --relock", src["id"])
    return fresh


def write_lock(repo_root: Path = REPO_ROOT, lock_file: Path = LOCK_FILE) -> None:
    doc = {"comment": "Hashes of the DataJoint discovery statements copied into ingest_dryrun.py. "
                      "Regenerate with: python3 rust_acquisition/tools/equiv ingest-dryrun --relock",
           "sources": list(SOURCES), "sha256": source_hashes(repo_root)}
    Path(lock_file).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------


def dry_run(session_dir: Path, bases: Optional[Sequence[str]] = None, repo_root: Path = REPO_ROOT,
            lock_file: Path = LOCK_FILE) -> Report:
    """Check that every recording of ``session_dir`` would be discovered.

    ``bases`` are recording base names (no directory, no extension); by default
    every ``*.json`` sidecar in the directory names one. For each base the
    sidecar's ``serials`` say which per-camera videos must be found.
    """
    session_dir = Path(session_dir)
    report = Report(f"ingest dry-run {session_dir}")
    check_staleness(report, repo_root, lock_file)
    if not session_dir.is_dir():
        raise EquivError(f"not a directory: {session_dir}")
    listing = sorted(os.listdir(session_dir))
    if bases is None:
        bases = [n[: -len(".json")] for n in listing if n.endswith(".json")]
    if not bases:
        raise EquivError(f"no recording found in {session_dir}")

    for base in bases:
        sidecar = session_dir / f"{base}.json"
        serials: List[str] = []
        if sidecar.is_file():
            doc: Any = load_json(sidecar)
            serials = [str(s) for s in doc.get("serials", [])] if isinstance(doc, dict) else []
        report.ran("import_recording")
        vids, rejected = import_recording_discovery(base, listing, str(session_dir))
        found = sorted(os.path.splitext(os.path.basename(v))[0].split(".")[1] for v in vids)
        mine = [r for r in rejected if r.startswith(base + ".")]
        if not vids:
            mkv = [n for n in listing if n.startswith(base + ".") and n.endswith(".mkv")]
            hint = f" ({len(mkv)} .mkv present: the bridge remux has not run)" if mkv else ""
            report.fail("import_recording", f"FileNotFoundError: no '{base}.<serial>.mp4' found{hint}", base)
        elif serials and found != sorted(serials):
            report.fail("import_recording", f"found cameras {found}, the sidecar lists {sorted(serials)}", base)
        if mine:
            report.fail("import_recording", f".mp4 file(s) present but rejected by the predicate: {mine}", base)

        if base.startswith("calibration_"):
            report.ran("calibration")
            cvids, skip = push_calibration_discovery(str(session_dir / base), listing)
            if skip:
                report.fail("calibration", f"_push_calibration_videos would skip it: {skip}", base)
            ids = calibration_camera_ids(cvids)
            unparsed = [os.path.basename(v) for v in cvids
                        if not re.search(r'\.(\d+)\.mp4$', os.path.basename(v))]
            if unparsed:
                report.fail("calibration", f"camera id not parseable (regex \\.(\\d+)\\.mp4$) for {unparsed}", base)
            extra = [os.path.basename(v) for v in cvids if os.path.basename(v).count(".") != 2]
            if extra:
                report.fail("calibration", f"the glob also matches non-camera file(s) {extra}", base)
            if serials and all(s.isdigit() for s in serials) and sorted(ids) != sorted(int(s) for s in serials):
                report.fail("calibration", f"camera ids {sorted(ids)} != sidecar serials {sorted(serials)}", base)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="ingest-dryrun", description="DataJoint discovery dry-run (no DataJoint import).")
    p.add_argument("session_dir", type=Path, nargs="?")
    p.add_argument("--base", action="append", help="recording base name (default: every *.json sidecar)")
    p.add_argument("--check-lock", action="store_true", help="only verify the predicate copies are not stale")
    p.add_argument("--relock", action="store_true", help="rewrite the lock after updating the copies")
    args = p.parse_args(argv)
    try:
        if args.relock:
            write_lock()
            print(f"wrote {LOCK_FILE}")
            return 0
        if args.check_lock or args.session_dir is None:
            report = Report("ingest predicates lock")
            check_staleness(report)
        else:
            report = dry_run(args.session_dir, args.base)
    except EquivError as e:
        print(f"ingest-dryrun: {e}", file=sys.stderr)
        return 2
    print(report.render())
    return report.exit_code()


if __name__ == "__main__":
    sys.exit(main())
