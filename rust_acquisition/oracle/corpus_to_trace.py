#!/usr/bin/env python3
"""B2 corpus reconstruction: rebuild production sidecars into writer cases and re-emit them.

Plan: ``scratch/2026-12-09_rust_acquisition_plan.md`` §8 L-B (row B2, "corpus reconstruction,
scoped"), §8 CI ("Corpus gate"), work package WP04.

For every sidecar JSON under the corpus directory whose key signature the current writer
can produce, this tool

1. rebuilds the writer's inputs from the file alone (rows, ``config_metadata``) as a
   ``mct-sidecar-case`` document, the format of ``fixtures/sidecar/cases/*/case.json``;
2. runs the oracle's unmodified ``write_metadata_queue`` on that case
   (``gen_sidecar.run_case``);
3. requires the output to equal the original file byte for byte;
4. compares the recomputed ``timestamp_spread`` with the value in ``recordings.db``.

Files outside the scope are listed with a reason. The corpus is PHI: it is read only, and
every output that holds corpus content or paths (cases, re-emitted files, ``index.json``,
``report.json``) is written under ``--out`` (default ``/data/rust-acq-test/corpus``), never
into the repository. The committed scope file ``fixtures/sidecar/corpus_scope.json`` (also
embedded in ``MANIFEST.json`` under ``corpus``) identifies files only by the SHA-256 of
their bytes, row and camera counts, and key signature.

Usage
-----
::

    MCT_CORPUS_DIR=/data python3 rust_acquisition/oracle/corpus_to_trace.py
    MCT_CORPUS_DIR=/data python3 rust_acquisition/oracle/corpus_to_trace.py --gate
    MCT_CORPUS_DIR=/data python3 rust_acquisition/oracle/corpus_to_trace.py --update-scope

``--gate`` is the M1 corpus gate: it fails if ``MCT_CORPUS_DIR`` is unset, if the corpus
holds fewer in-scope files than the MANIFEST count, if an in-scope file listed in the
MANIFEST is missing, or if any in-scope file is not reproduced byte-identically.
``--update-scope`` rewrites the committed scope after a human has reviewed a changed corpus.

What cannot be recovered from a file (documented limits)
--------------------------------------------------------
* ``local_times`` (the local wall clock of each row) is not stored. It is rebuilt as the
  parsed ``real_times`` (UTC, millisecond precision), so the reproduced records'
  ``recording_timestamp`` and ``duration`` are **not** the original ones; only the bytes,
  ``timestamp_spread`` and ``frame_skip_count`` are meaningful.
* Whether a file was a rollover or the final file of its trial, and what the live state
  was at other moments: each file is rebuilt as a one-file trial whose ``config_metadata``
  is already in the state the file shows.
* The members of ``chunk_data`` (only its truthiness reaches the writer) and the keys of
  ``config_metadata`` the writer does not read.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import gen_sidecar as gs  # noqa: E402

DEFAULT_OUT = "/data/rust-acq-test/corpus"
# Never scanned: this project's own test output trees (either spelling).
SKIP_DIR_NAMES = {"rust-acq-test", "rust_acq_tests"}
SCOPE_PATH = gs.FIXTURES_DIR / gs.CORPUS_SCOPE_NAME
MANIFEST_PATH = gs.FIXTURES_DIR / "MANIFEST.json"

# Keys every file of the current writer has (Appendix A.1/A.2; fra:1584-1585 and 1700 make
# the last three unconditional).
ALWAYS_EMITTED = [
    "real_times",
    "timestamps",
    "frame_id",
    "queue_depths",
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
    "frame_skip_events",
    "ptp_jump_events",
]
PER_ROW_KEYS = [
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
]
# config_metadata keys copied verbatim from the file when present, under the writer's names.
LIVE_KEYS = [
    ("camera_error_counters", "camera_error_summary"),
    ("camera_stream_stats", "camera_stream_stats"),
    ("system_snapshots", "system_snapshots"),
    ("ptp_offset_start", "ptp_offset_start"),
    ("ptp_offset_end", "ptp_offset_end"),
    ("camera_temperature_start", "camera_temperature_start"),
    ("camera_temperature_end", "camera_temperature_end"),
    ("timespread_alerts", "timespread_alerts"),
    ("sync_timeout_events", "sync_timeout_events"),
    ("frame_skip_events", "frame_skip_events"),
    ("ptp_jump_events", "ptp_jump_events"),
]


class _DuplicateKey(ValueError):
    pass


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise _DuplicateKey(key)
        out[key] = value
    return out


def parse_sidecar(data: bytes):
    """Return ``(doc, problem)``. ``doc`` is None when the bytes are not a sidecar at all."""
    try:
        doc = json.loads(data, object_pairs_hook=_pairs)
    except _DuplicateKey as e:
        return None, f"duplicate key {e}"
    except (ValueError, UnicodeDecodeError):
        return None, "not JSON"
    if not isinstance(doc, dict) or not all(k in doc for k in ("timestamps", "frame_id", "serials")):
        return None, "not a sidecar (no timestamps/frame_id/serials)"
    return doc, None


def classify(doc: dict) -> tuple[str | None, str | None]:
    """``(None, None)`` if the current writer can have produced a file with this key
    signature and structure, else ``(reason_code, detail)``."""
    keys = list(doc.keys())
    if "diagnostics_version" not in doc:
        return (
            "pre_v2_writer",
            "no diagnostics_version: written before the diagnostics (v2) writer; keys "
            + ", ".join(k for k in gs.APPENDIX_A_KEYS if k not in doc and k in ALWAYS_EMITTED)
            + " are missing",
        )
    if doc["diagnostics_version"] != 2:
        return "other_diagnostics_version", f"diagnostics_version = {doc['diagnostics_version']!r}"
    unknown = [k for k in keys if k not in gs.APPENDIX_A_KEYS]
    if unknown:
        return "keys_outside_appendix_a", "unknown keys: " + ", ".join(unknown)
    if [k for k in gs.APPENDIX_A_KEYS if k in doc] != keys:
        return "key_order", "keys are not in Appendix A.1 order"
    missing = [k for k in ALWAYS_EMITTED if k not in doc]
    if missing:
        return (
            "older_v2_writer",
            "diagnostics_version 2 but without " + ", ".join(missing) + ", which the current "
            "writer always emits (fra:1584-1585): written by an older v2 writer",
        )
    if ("chunk_serial_data" in doc) != ("serial_msg" in doc):
        return "serial_keys_unpaired", "chunk_serial_data and serial_msg must appear together"
    n_rows = len(doc["timestamps"])
    if n_rows == 0:
        return "zero_rows", "the current writer cannot write a file without rows (K37)"
    lengths = {k: len(doc[k]) for k in PER_ROW_KEYS if k in doc}
    bad = {k: n for k, n in lengths.items() if n != n_rows}
    if bad:
        return "row_lists_inconsistent", f"per-row lists differ in length from timestamps ({n_rows}): {bad}"
    n_cams = len(doc["serials"])
    if any(len(row) != n_cams for row in doc["timestamps"]):
        return "row_width_inconsistent", "a timestamps row does not have one entry per serial"
    return None, None


def to_case(doc: dict, name: str) -> dict:
    """Rebuild the writer's inputs for one file (see the module docstring for the limits)."""
    serials = doc["serials"]
    n_rows = len(doc["timestamps"])
    chunk = "frame_id_abs" in doc
    serial = "chunk_serial_data" in doc

    config_metadata: dict = {
        "meta_info": doc["meta_info"],
        "camera_info": doc["camera_info"],
        "camera_config_hash": doc["camera_config_hash"],
        "system_info": doc["system_info"],
        "chunk_data": (["FrameID", "SerialData"] if serial else ["FrameID"]) if chunk else [],
        "serial_enabled": serial,
    }
    for config_key, file_key in LIVE_KEYS:
        if file_key in doc:
            config_metadata[config_key] = doc[file_key]

    events = []
    for i in range(n_rows):
        real_time = doc["real_times"][i]
        row = {
            "real_times": real_time,
            "local_times": datetime.datetime.strptime(real_time, "%Y-%m-%d %H:%M:%S.%f"),
            "timestamps": doc["timestamps"][i],
            "frame_id": doc["frame_id"][i],
            "camera_serials": serials,
            "exposure_times": doc["exposure_times"],
            "frame_rates_requested": doc["frame_rates_requested"],
            "frame_rates_binning": doc["frame_rates_binning"],
        }
        if chunk:
            row["frame_id_abs"] = doc["frame_id_abs"][i]
        if serial:
            row["chunk_serial_data"] = doc["chunk_serial_data"][i]
            row["serial_msg"] = doc["serial_msg"][i]
        # A compacted key is absent exactly when every row had its neutral value (A.3).
        row["sync_wait_cycles"] = doc["sync_wait_cycles"][i] if "sync_wait_cycles" in doc else 0
        row["sync_bottleneck_cameras"] = (
            doc["sync_bottleneck_cameras"][i] if "sync_bottleneck_cameras" in doc else []
        )
        row["queue_depths"] = doc["queue_depths"][i]
        row["frame_id_cross_delta"] = (
            doc["frame_id_cross_delta"][i] if "frame_id_cross_delta" in doc else {s: 0 for s in serials}
        )
        row["base_filename"] = name
        events.append({"kind": "json_get", "item": gs.enc(row)})
    events.append({"kind": "json_get", "item": None})
    return {
        "schema": gs.CASE_SCHEMA,
        "version": gs.FORMAT_VERSION,
        "name": name,
        "description": "Reconstructed from a production sidecar (corpus_to_trace.py). PHI: do not commit.",
        "covers": ["corpus"],
        "aligner_reachable": True,
        "reconstructed": True,
        "cam_serials": serials,
        "camera_config_yaml": None,
        "config_hash_salt": None,
        "diagnostics_level": 1 if "ptp_offset_start" in doc else 0,
        "json_file": name,
        "config_metadata": gs.enc(config_metadata),
        "events": events,
    }


def cross_delta_consistent(doc: dict) -> bool:
    """The aligner's rule ``frame_id - min(frame_id)`` holds for the file (incl. a compacted,
    all-zero ``frame_id_cross_delta``). Informational: a file that fails it is still
    reproduced from what it contains."""
    serials = doc["serials"]
    for i, ids in enumerate(doc["frame_id"]):
        low = min(ids)
        want = {s: fid - low for s, fid in zip(serials, ids)}
        have = doc["frame_id_cross_delta"][i] if "frame_id_cross_delta" in doc else {s: 0 for s in serials}
        if want != have:
            return False
    return True


def scan(corpus_dir: Path, out_dir: Path) -> list[Path]:
    found = []
    out_resolved = out_dir.resolve()
    for root, dirs, files in os.walk(corpus_dir):
        dirs[:] = sorted(
            d for d in dirs if d not in SKIP_DIR_NAMES and (Path(root) / d).resolve() != out_resolved
        )
        found.extend(Path(root) / f for f in sorted(files) if f.endswith(".json"))
    return found


def load_db_spreads(db_path: Path) -> list[tuple[str, object]] | None:
    """``(filename, timestamp_spread)`` of every recording; the database is opened read-only."""
    if not db_path.is_file():
        return None
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return list(con.execute("SELECT filename, timestamp_spread FROM recordings"))
    finally:
        con.close()


def db_spread_for(sidecar: Path, rows: list[tuple[str, object]]):
    """The database's spread for a sidecar, or ``None`` if not exactly one recording matches.
    ``recordings.filename`` is the base path as the backend saw it (often relative)."""
    base = str(sidecar)[: -len(".json")]
    hits = [v for f, v in rows if f and (base == f or base.endswith("/" + f.lstrip("./")))]
    if len(hits) != 1:
        hits = [v for f, v in rows if f and os.path.basename(f) == os.path.basename(base)]
    return hits[0] if len(hits) == 1 else None


def process(oracle: gs.Oracle, corpus_dir: Path, out_dir: Path, db_path: Path) -> dict:
    """Scan, classify, rebuild and re-emit. Returns the report (which holds paths: PHI)."""
    if out_dir.exists():
        for child in out_dir.iterdir():
            if child.is_dir() and child.name.startswith("c_"):
                shutil.rmtree(child)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_rows = load_db_spreads(db_path)
    in_scope, excluded, not_sidecars = [], [], []
    for path in scan(corpus_dir, out_dir):
        data = path.read_bytes()
        digest = gs.sha256_bytes(data)
        doc, problem = parse_sidecar(data)
        if doc is None:
            not_sidecars.append({"path": str(path), "sha256": digest, "why": problem})
            continue
        entry = {
            "path": str(path),
            "sha256": digest,
            "size": len(data),
            "rows": len(doc["timestamps"]),
            "cameras": len(doc["serials"]),
            "keys": list(doc.keys()),
        }
        reason, detail = classify(doc)
        if reason is not None:
            entry.update(reason=reason, detail=detail)
            excluded.append(entry)
            continue

        case_id = "c_" + digest[:16]
        case = to_case(doc, case_id)
        case_text = gs.dump_document(case, one_per_line=("events",))
        case_dir = out_dir / case_id
        (case_dir / "files").mkdir(parents=True)
        (case_dir / "case.json").write_text(case_text, encoding="ascii", newline="\n")
        with tempfile.TemporaryDirectory(prefix="mct-corpus-") as work:
            result = gs.run_case(oracle, json.loads(case_text), Path(work))
        entry["id"] = case_id
        entry["cross_delta_consistent"] = cross_delta_consistent(doc)
        if result.outcome != "ok" or len(result.files) != 1:
            entry.update(reproduced=False, why=f"writer outcome {result.outcome} {result.exception}")
            in_scope.append(entry)
            continue
        name, emitted = result.files[0]
        (case_dir / "files" / f"{name}.json").write_bytes(emitted)
        expected = gs.build_expected(case, result)
        expected["original_sha256"] = digest
        (case_dir / "expected.json").write_text(
            gs.dump_document(expected, one_per_line=("files", "records")), encoding="ascii", newline="\n"
        )
        entry["reproduced"] = emitted == data
        if not entry["reproduced"]:
            entry["why"] = f"bytes differ (emitted sha256 {gs.sha256_bytes(emitted)}, {len(emitted)} bytes)"
        record = result.records[0]
        spread = record["timestamp_spread"]
        entry["frame_skip_count"] = record["frame_skip_count"]
        entry["timestamp_spread"] = gs.enc(spread)
        if db_rows is not None:
            db_value = db_spread_for(path, db_rows)
            if db_value is None:
                entry["db_spread"] = "no unique recording row"
            else:
                same = type(db_value) is type(spread.item() if hasattr(spread, "item") else spread) and (
                    gs.enc(db_value) == gs.enc(spread)
                )
                entry["db_spread"] = "equal" if same else "differs"
                if not same:
                    entry["db_spread_value"] = gs.enc(db_value)
        in_scope.append(entry)

    return {
        "corpus_dir": str(corpus_dir),
        "oracle_sha256": oracle.sha256,
        "library_versions": gs.library_versions(),
        "in_scope": in_scope,
        "excluded": excluded,
        "not_sidecars": not_sidecars,
        "db": str(db_path) if db_rows is not None else None,
    }


def public_scope(report: dict) -> dict:
    """The committed view of a report: no paths, no content; files identified by SHA-256."""

    def strip(entry: dict, keep: tuple[str, ...]) -> dict:
        return {k: entry[k] for k in keep if k in entry}

    in_scope = sorted(report["in_scope"], key=lambda e: e["sha256"])
    excluded = sorted(report["excluded"], key=lambda e: e["sha256"])
    spreads = [e.get("db_spread") for e in in_scope]
    return {
        "generator": "rust_acquisition/oracle/corpus_to_trace.py --update-scope",
        "scope_rule": (
            "in scope = diagnostics_version == 2, key set within Appendix A.1 and in its order, "
            "every always-emitted key present, per-row lists consistent (classify())"
        ),
        "phi_note": (
            "Corpus files are PHI and are never committed. Entries are identified by the SHA-256 of "
            "the file bytes; paths, cases and re-emitted files stay under the tool's --out directory."
        ),
        "output_dir_default": DEFAULT_OUT,
        "as_of": report.get("as_of"),
        "sidecars_found": len(in_scope) + len(excluded),
        "in_scope_count": len(in_scope),
        "in_scope_reproduced": sum(1 for e in in_scope if e.get("reproduced")),
        "excluded_count": len(excluded),
        "db_spread": {
            "equal": spreads.count("equal"),
            "differs": spreads.count("differs"),
            "no_unique_recording_row": spreads.count("no unique recording row"),
            "not_checked": spreads.count(None),
        },
        "library_versions": report["library_versions"],
        "in_scope": [strip(e, ("sha256", "size", "rows", "cameras", "reproduced", "db_spread")) for e in in_scope],
        "excluded": [strip(e, ("sha256", "size", "rows", "cameras", "reason", "detail", "keys")) for e in excluded],
    }


def write_scope(scope: dict) -> None:
    SCOPE_PATH.write_text(json.dumps(scope, indent=1, ensure_ascii=True) + "\n", encoding="ascii", newline="\n")
    if MANIFEST_PATH.is_file():
        manifest = json.loads(MANIFEST_PATH.read_text())
        manifest["corpus"] = scope
        MANIFEST_PATH.write_text(
            json.dumps(manifest, indent=1, ensure_ascii=True) + "\n", encoding="ascii", newline="\n"
        )


def committed_scope() -> dict | None:
    if not MANIFEST_PATH.is_file():
        return None
    return json.loads(MANIFEST_PATH.read_text()).get("corpus")


def gate(report: dict) -> list[str]:
    """The M1 corpus gate; returns the failures."""
    failures = []
    scope = committed_scope()
    if scope is None:
        return ["fixtures/sidecar/MANIFEST.json has no corpus section (run --update-scope and review it)"]
    in_scope = report["in_scope"]
    if len(in_scope) < scope["in_scope_count"]:
        failures.append(
            f"the corpus holds {len(in_scope)} in-scope files, fewer than the MANIFEST count "
            f"{scope['in_scope_count']}"
        )
    have = {e["sha256"] for e in in_scope}
    missing = [e["sha256"][:16] for e in scope["in_scope"] if e["sha256"] not in have]
    if missing:
        failures.append(f"{len(missing)} in-scope file(s) of the MANIFEST are not in the corpus: {missing[:5]}")
    bad = [e["id"] for e in in_scope if not e.get("reproduced")]
    if bad:
        failures.append(f"{len(bad)} in-scope file(s) were not reproduced byte-identically: {bad[:5]}")
    listed = {e["sha256"] for e in scope["excluded"]}
    new_excluded = [e["sha256"][:16] for e in report["excluded"] if e["sha256"] not in listed]
    if new_excluded:
        failures.append(
            f"{len(new_excluded)} excluded file(s) are not in the MANIFEST's excluded list "
            f"(review, then --update-scope): {new_excluded[:5]}"
        )
    return failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--corpus-dir", help="directory to scan for sidecars (default: $MCT_CORPUS_DIR)")
    parser.add_argument("--out", default=os.environ.get("MCT_CORPUS_OUT", DEFAULT_OUT),
                        help=f"where cases and re-emitted files go (default {DEFAULT_OUT}; PHI)")
    parser.add_argument("--db", help="recordings.db for the spread comparison (default: <corpus-dir>/recordings.db)")
    parser.add_argument("--oracle-tree", help="checkout of the oracle tree O (default: materialise from git)")
    parser.add_argument("--gate", action="store_true", help="M1 corpus gate (see the module docstring)")
    parser.add_argument("--update-scope", action="store_true",
                        help="rewrite fixtures/sidecar/corpus_scope.json and the MANIFEST's corpus section")
    parser.add_argument("--as-of", help="date recorded by --update-scope (YYYY-MM-DD; default: today)")
    args = parser.parse_args(argv)

    corpus = args.corpus_dir or os.environ.get("MCT_CORPUS_DIR")
    if not corpus:
        print("corpus_to_trace: MCT_CORPUS_DIR is not set (and no --corpus-dir): the corpus gate cannot "
              "pass without the corpus", file=sys.stderr)
        return 2
    corpus_dir = Path(corpus)
    if not corpus_dir.is_dir():
        print(f"corpus_to_trace: {corpus_dir} is not a directory", file=sys.stderr)
        return 2
    out_dir = Path(args.out)
    repo = gs.REPO_ROOT.resolve()
    if repo == out_dir.resolve() or repo in out_dir.resolve().parents:
        print("corpus_to_trace: --out must be outside the repository (corpus content is PHI)", file=sys.stderr)
        return 2
    db_path = Path(args.db) if args.db else corpus_dir / "recordings.db"

    oracle = gs.load_oracle(args.oracle_tree)
    try:
        report = process(oracle, corpus_dir, out_dir, db_path)
    finally:
        oracle.close()
    report["as_of"] = args.as_of or datetime.date.today().isoformat()
    (out_dir / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    (out_dir / "index.json").write_text(
        json.dumps({e["id"]: e["path"] for e in report["in_scope"]}, indent=1) + "\n"
    )

    scope = public_scope(report)
    print(f"sidecars found: {scope['sidecars_found']}  in scope: {scope['in_scope_count']}  "
          f"reproduced byte-identically: {scope['in_scope_reproduced']}  excluded: {scope['excluded_count']}  "
          f"other JSON files: {len(report['not_sidecars'])}")
    for entry in scope["excluded"]:
        print(f"  excluded {entry['sha256'][:16]}  rows={entry['rows']} cameras={entry['cameras']}  "
              f"{entry['reason']}")
    for entry in report["in_scope"]:
        if not entry.get("reproduced"):
            print(f"  NOT reproduced {entry['id']}: {entry.get('why')}")
    print(f"timestamp_spread vs recordings.db: {scope['db_spread']}")
    inconsistent = sum(1 for e in report["in_scope"] if not e["cross_delta_consistent"])
    if inconsistent:
        print(f"  note: {inconsistent} file(s) do not follow the aligner's cross-delta rule")
    print(f"cases and re-emitted files: {out_dir} (PHI, not committed)")

    status = 0
    if scope["in_scope_reproduced"] != scope["in_scope_count"]:
        status = 1
    if args.update_scope:
        if status != 0:
            print("corpus_to_trace: not updating the scope: some in-scope files were not reproduced",
                  file=sys.stderr)
        else:
            write_scope(scope)
            print(f"updated {SCOPE_PATH} and the corpus section of {MANIFEST_PATH}")
    if args.gate:
        failures = gate(report)
        for failure in failures:
            print(f"GATE FAIL: {failure}")
        if failures:
            status = 1
        else:
            print(f"GATE OK: {scope['in_scope_count']} in-scope files (MANIFEST count "
                  f"{committed_scope()['in_scope_count']}), all byte-identical")
    return status


if __name__ == "__main__":
    try:
        sys.exit(main())
    except gs.GenError as e:
        print(f"corpus_to_trace: {e}", file=sys.stderr)
        sys.exit(2)
