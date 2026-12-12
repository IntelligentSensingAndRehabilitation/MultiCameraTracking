#!/usr/bin/env python3
"""Runs operation scripts against the Python oracle's ``recording_db.py``.

The Rust ``recdb`` crate must write and read ``data/recordings.db`` exactly as
``multi_camera/backend/recording_db.py`` of the oracle tree O does (plan §2.1,
§6.3, L4). This module executes a list of operations with the *unmodified*
oracle module and records what each returned, so that the Rust tests can run
the same list and compare results and the resulting file.

It is used in two ways:

* by ``gen_fixtures.py``, to produce the committed goldens;
* by ``tests/live_python.rs``, as a subprocess, for the live cross-read /
  cross-write and concurrent-writer checks:

      oracle_ops.py run <root> <ops.json> <results.json>
      oracle_ops.py writer <root> <count> <tag>

``<root>`` stands for the server's working directory: the database is
``<root>/data/recordings.db`` (the oracle hard-codes the relative URL
``sqlite:///data/recordings.db``, so the process chdirs into ``<root>``), and
recording paths are resolved against it.

The oracle module comes from ``$MCT_ORACLE_TREE`` if set, otherwise from
``git show 4e91529:multi_camera/backend/recording_db.py``; either way its
SHA-256 must equal ``ORACLE_RDB_SHA256`` (the two oracle fixes do not touch
this file). Only ``sqlalchemy`` and ``pydantic`` are imported: no DataJoint, no
PySpin, no network. The §9.0 guards are loaded when available.

Operations (JSON objects, key ``op``):

    add_recording, add_photo, store_fin, get_fin, get_participant_by_fin,
    get_recordings, modify_recording_entry, rename_recording_entry
        the oracle functions; like a FastAPI request, each runs on its own
        ``get_db()`` session (which re-runs create_all and the migrations)
    sql      {"script": ...}   raw ``sqlite3`` executescript (test scaffolding:
                               rows the API cannot produce)
    mkdir / touch {"path": ...} files under <root>
    tree                        sorted listing of <root> without the database
    reopen                      nothing here; the Rust side reopens its connection

Each result is ``[status, class, text]``:

    ["ok", "", text]      text is "" for writes; for reads it is the body FastAPI
                          would send: ``model_dump(mode="json", by_alias=True)``
                          rendered as Starlette's JSONResponse does
    ["err", class, text]  the exception class name and message. For a DBAPI error
                          the class and message of the underlying ``sqlite3``
                          exception; for a pydantic ValidationError
                          ``<title>|<loc>:<type>;...``
"""

from __future__ import annotations

import datetime
import hashlib
import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", ".."))

ORACLE_COMMIT = "4e91529"
RDB_REL = "multi_camera/backend/recording_db.py"
ORACLE_RDB_SHA256 = "1ac52bfa35857600ea544b18cad98cd48f9adff72595c75ba60136c8af8ffc7a"


def _load_guards() -> None:
    """Install the plan §9.0 guards (no DataJoint, no real PySpin) if present."""
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    try:
        import rust_acquisition.oracle.guards  # noqa: F401
    except ImportError:
        # The guards are defence in depth here: nothing below imports DataJoint
        # or PySpin (recording_db.py imports them only inside the bridge
        # functions, which are never called).
        pass


def git_show(commit: str, rel: str) -> bytes:
    return subprocess.run(
        ["git", "-C", REPO_ROOT, "show", f"{commit}:{rel}"], check=True, capture_output=True
    ).stdout


def load_module_from_bytes(source: bytes, expect_sha256: str, name: str):
    """Import ``source`` as module ``name`` after checking its hash."""
    digest = hashlib.sha256(source).hexdigest()
    if digest != expect_sha256:
        raise SystemExit(f"oracle_ops: {name}: sha256 {digest} != expected {expect_sha256}")
    cache = os.path.join(tempfile.gettempdir(), f"mct-recdb-oracle-{os.getuid()}")
    os.makedirs(cache, exist_ok=True)
    path = os.path.join(cache, f"{name}_{digest[:16]}.py")
    if not os.path.exists(path):
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(source)
        os.replace(tmp, path)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_RDB = None


def load_rdb():
    """The oracle's ``recording_db`` module (O = 4e91529 + the two fixes)."""
    global _RDB
    if _RDB is None:
        _load_guards()
        tree = os.environ.get("MCT_ORACLE_TREE")
        if tree:
            with open(os.path.join(tree, RDB_REL), "rb") as f:
                source = f.read()
        else:
            source = git_show(ORACLE_COMMIT, RDB_REL)
        _RDB = load_module_from_bytes(source, ORACLE_RDB_SHA256, "mct_oracle_recording_db")
    return _RDB


# --------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------


def render_body(value: Any) -> str:
    """Starlette ``JSONResponse.render``: the bytes of a REST body, as text."""
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=None, separators=(",", ":"))
        .encode("utf-8")
        .decode("utf-8")
    )


def wire(rdb, annotation, value) -> str:
    """What FastAPI sends for ``value`` declared as ``response_model=annotation``."""
    from pydantic import TypeAdapter

    return render_body(TypeAdapter(annotation).dump_python(value, mode="json", by_alias=True))


def error_result(e: BaseException) -> List[str]:
    from pydantic import ValidationError
    from sqlalchemy.exc import DBAPIError

    if isinstance(e, DBAPIError) and e.orig is not None:
        return ["err", type(e.orig).__name__, str(e.orig)]
    if isinstance(e, ValidationError):
        parts = [
            ".".join(str(p) for p in err["loc"]) + ":" + err["type"] for err in e.errors()
        ]
        return ["err", "ValidationError", e.title + "|" + ";".join(parts)]
    return ["err", type(e).__name__, str(e)]


def _date(text: Optional[str]):
    return None if text is None else datetime.date.fromisoformat(text)


def _datetime(text: Optional[str]):
    return None if text is None else datetime.datetime.fromisoformat(text)


def db_path(root: str) -> str:
    return os.path.join(root, "data", "recordings.db")


def tree_listing(root: str) -> str:
    entries = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        rel = os.path.relpath(dirpath, root)
        for d in dirnames:
            entries.append(os.path.normpath(os.path.join(rel, d)) + "/")
        for f in filenames:
            p = os.path.normpath(os.path.join(rel, f))
            if not p.startswith(os.path.join("data", "recordings.db")):
                entries.append(p)
    return "\n".join(sorted(entries))


def run_op(rdb, root: str, op: Dict[str, Any]) -> List[str]:
    """Execute one operation with the process working directory at ``root``."""
    from typing import List as TList

    kind = op["op"]
    if kind == "reopen":
        return ["ok", "", ""]
    if kind == "mkdir":
        os.makedirs(os.path.join(root, op["path"]), exist_ok=True)
        return ["ok", "", ""]
    if kind == "touch":
        with open(os.path.join(root, op["path"]), "w"):
            pass
        return ["ok", "", ""]
    if kind == "tree":
        return ["ok", "", tree_listing(root)]
    if kind == "sql":
        con = sqlite3.connect(db_path(root))
        try:
            con.executescript(op["script"])
            con.commit()
        finally:
            con.close()
        return ["ok", "", ""]

    db = None
    try:
        db = rdb.get_db()
        if kind == "add_recording":
            rdb.add_recording(
                db,
                participant_name=op["participant_name"],
                session_date=_date(op["session_date"]),
                session_path=op["session_path"],
                filename=op["filename"],
                recording_timestamp=_datetime(op["recording_timestamp"]),
                config_file=op.get("config_file"),
                comment=op.get("comment"),
                should_process=op.get("should_process", True),
                timestamp_spread=op.get("timestamp_spread"),
                duration=op.get("duration"),
            )
            return ["ok", "", ""]
        if kind == "add_photo":
            rdb.add_photo(
                db,
                participant_name=op["participant_name"],
                session_date=_date(op["session_date"]),
                session_path=op["session_path"],
                filename=op["filename"],
                original_filename=op["original_filename"],
                saved_path=op["saved_path"],
                file_size_mb=op["file_size_mb"],
                upload_timestamp=_datetime(op["upload_timestamp"]),
                description=op.get("description"),
            )
            return ["ok", "", ""]
        if kind == "store_fin":
            rdb.store_fin(
                db,
                participant_name=op["participant_name"],
                session_date=_date(op["session_date"]),
                session_path=op["session_path"],
                fin=op["fin"],
            )
            return ["ok", "", ""]
        if kind == "get_fin":
            fin = rdb.get_fin(db, op["participant_name"], _date(op["session_date"]))
            return ["ok", "", render_body(fin)]
        if kind == "get_participant_by_fin":
            match = rdb.get_participant_by_fin(db, op["fin"])
            return ["ok", "", wire(rdb, Optional[rdb.ParticipantByFinOut], match)]
        if kind == "get_recordings":
            out = rdb.get_recordings(
                db,
                participant_name=op.get("participant_name"),
                filter_by_session_date=_date(op.get("filter_by_session_date")),
                order_by_date=op.get("order_by_date", False),
            )
            if op.get("order_by_date", False):
                sessions, names = out
                body = [
                    json.loads(wire(rdb, TList[rdb.SessionOut], sessions)),
                    names,
                ]
                return ["ok", "", render_body(body)]
            return ["ok", "", wire(rdb, TList[rdb.ParticipantOut], out)]
        if kind == "modify_recording_entry":
            metadata = rdb.RecordingMetadata.model_validate(op["metadata"])
            # As POST /update_recording builds it; only metadata and should_process
            # are persisted.
            updated = rdb.RecordingOut(
                filename=op["filename"],
                recording_timestamp=datetime.datetime(2000, 1, 1),
                metadata=metadata,
                config_file=None,
                should_process=op["should_process"],
                timestamp_spread=None,
            )
            rdb.modify_recording_entry(
                db, rdb.ParticipantOut(name=op["participant"], sessions=[]), updated
            )
            return ["ok", "", ""]
        if kind == "rename_recording_entry":
            rdb.rename_recording_entry(db, op["participant"], op["filename"], op["new_filename"])
            return ["ok", "", ""]
        raise SystemExit(f"oracle_ops: unknown op {kind!r}")
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001 - the exception *is* the result
        return error_result(e)
    finally:
        if db is not None:
            db.close()
            db.get_bind().dispose()


def run_ops(root: str, ops: List[Dict[str, Any]], quiet: bool = True) -> List[List[str]]:
    """Run ``ops`` with the working directory at ``root`` (needs ``root/data/``)."""
    import contextlib
    import io

    rdb = load_rdb()
    previous = os.getcwd()
    os.chdir(root)
    try:
        results = []
        for op in ops:
            if quiet:  # add_recording prints its arguments
                with contextlib.redirect_stdout(io.StringIO()):
                    results.append(run_op(rdb, root, op))
            else:
                results.append(run_op(rdb, root, op))
        return results
    finally:
        os.chdir(previous)


def dump_results(results: List[List[str]]) -> str:
    return json.dumps(results, ensure_ascii=True, indent=0) + "\n"


def writer(root: str, count: int, tag: str) -> None:
    """Insert ``count`` recordings, one request-like session and commit each.

    This is the shape of the Python bridge writing while the Rust server
    writes: every insert takes the write lock on its own and waits for the
    other side under sqlite3's default 5 s timeout.
    """
    ops = [
        {
            "op": "add_recording",
            "participant_name": f"writer_{tag}",
            "session_date": "2026-05-06",
            "session_path": f"data/writer_{tag}/20260506",
            "filename": f"data/writer_{tag}/20260506/trial_{i:05d}",
            "recording_timestamp": "2026-05-06T07:08:09",
            "config_file": "cfg.yaml",
            "comment": f"{tag} {i}",
            "timestamp_spread": 1.5,
            "duration": float(i),
        }
        for i in range(count)
    ]
    for i, op in enumerate(ops):
        (result,) = run_ops(root, [op])
        if result[0] != "ok":  # stop at the first failure instead of timing out on each
            raise SystemExit(f"oracle_ops writer {tag}: insert {i} failed: {result}")


def main(argv: List[str]) -> int:
    if len(argv) == 5 and argv[1] == "run":
        root, ops_path, out_path = argv[2:5]
        with open(ops_path, encoding="utf-8") as f:
            ops = json.load(f)
        results = run_ops(os.path.abspath(root), ops)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(dump_results(results))
        return 0
    if len(argv) == 5 and argv[1] == "writer":
        writer(os.path.abspath(argv[2]), int(argv[3]), argv[4])
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
