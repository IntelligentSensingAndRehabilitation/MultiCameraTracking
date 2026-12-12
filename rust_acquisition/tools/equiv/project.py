"""E1-I projection of one engine run (plan §2 and Appendix A.4).

The multithreaded recorder is not byte-deterministic: some output fields depend
on thread interleaving (E1-R) and are proven only under trace replay. The rest
(E1-I) must be identical between two free runs of the same scenario, on either
engine. This tool reduces a run to exactly that interleaving-independent part and
prints it as canonical JSON, so "E1-I equal" is a byte comparison of projections.

Run directory layout (every part is optional; ``parts`` in the output lists what
was found, so a missing part on one side is a visible difference):

==============================  ================================================
``records.json``                list of record dicts in file order (Appendix A.5)
``sidecars/*.json``             the sidecars, one per file (rollovers + final).
                                Ordered by ``records.json`` filenames when
                                present, otherwise by name
``nodeops/<serial>.cst.jsonl``  configure/start/teardown node-op sub-log (E1-I)
``nodeops/<serial>.grab.jsonl`` grab-loop sub-log (E1-R, **ignored** here)
``status.json``                 list of ``{"kind": "status"|"progress", ...}``
``diagnostics.json``            list of diagnostic envelopes (Appendix C.1)
``image_queue/<serial>.json``   per-camera video frame-id sequence (§6.5 item 5);
                                projected only with ``--video-sequences``
==============================  ================================================

What is projected (Appendix A.4, E1-I list):

* per file: ``timestamps``, ``frame_id``, ``frame_id_abs``, ``chunk_serial_data``,
  ``serial_msg``; keys 11–19 (``serials`` … ``diagnostics_version``) verbatim;
* final file: ``frame_skip_events`` and ``ptp_jump_events`` as per-camera
  multisets, ``camera_error_summary`` counters, ``camera_stream_stats`` key sets;
* records: ``filename`` (basename) of every record, ``frame_skip_count`` of the
  final record only;
* the configure/start/teardown node-op sub-logs, per camera, verbatim;
* the non-progress status sequence;
* diagnostic envelopes as a multiset, without ``ts``.

Everything else (``queue_depths``, ``sync_wait_cycles``, ``real_times``, rollover
files' live keys, progress, …) is E1-R and is left out.

``--rows N`` keeps only the first N rows of the per-row arrays. Scenarios in
which a stop races the grab threads have an interleaving-dependent row count;
their scenario definition supplies N (the rows guaranteed before the stop).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

if __package__ in (None, ""):  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import equiv  # noqa: F401

    __package__ = "equiv"

from .common import (EquivError, Report, canonical_dumps, load_json, loads_ordered, sorted_dumps,
                     write_text)
from . import replay

PROJECTION_VERSION = 1

#: Per-row arrays that are interleaving-independent "for the rows that exist".
ROW_KEYS = ("timestamps", "frame_id", "frame_id_abs", "chunk_serial_data", "serial_msg")
#: Appendix A.1 keys 11–19, in emission order.
CONFIG_KEYS = ("serials", "camera_config_hash", "camera_info", "meta_info", "system_info",
               "exposure_times", "frame_rates_requested", "frame_rates_binning", "diagnostics_version")
EVENT_KEYS = ("frame_skip_events", "ptp_jump_events")


def _multiset(items: Sequence[Any]) -> List[str]:
    """A multiset as a sorted list of canonical strings (duplicates kept)."""
    return sorted(sorted_dumps(i) for i in items)


def project_sidecar(doc: Dict[str, Any], final: bool, rows: Optional[int] = None) -> Dict[str, Any]:
    """Project one sidecar document."""
    if not isinstance(doc, dict):
        raise EquivError("a sidecar must be a JSON object")
    out: Dict[str, Any] = {}
    for key in ROW_KEYS:
        if key in doc:
            value = doc[key]
            out[key] = value[:rows] if rows is not None and isinstance(value, list) else value
    for key in CONFIG_KEYS:
        if key in doc:
            out[key] = doc[key]
    if final:
        for key in EVENT_KEYS:
            if key in doc:
                per_cam: Dict[str, List[Any]] = {}
                for ev in doc[key]:
                    serial = str(ev.get("camera_serial")) if isinstance(ev, dict) else "?"
                    per_cam.setdefault(serial, []).append(ev)
                out[key] = {s: _multiset(per_cam[s]) for s in sorted(per_cam)}
        if "camera_error_summary" in doc:
            out["camera_error_summary"] = doc["camera_error_summary"]
        if "camera_stream_stats" in doc:
            stats = doc["camera_stream_stats"]
            out["camera_stream_stats_keys"] = {
                s: sorted(v) if isinstance(v, dict) else v for s, v in stats.items()}
    return out


def _read_jsonl(path: Path) -> List[Any]:
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append(loads_ordered(line))
        except ValueError as e:
            raise EquivError(f"{path}:{n}: not valid JSON: {e}") from e
    return out


def _basename(filename: Any) -> Any:
    return Path(filename).name if isinstance(filename, str) else filename


def project_run(run_dir: Path, rows: Optional[int] = None, video_sequences: bool = False) -> Dict[str, Any]:
    """Build the E1-I projection of a run directory (layout in the module docstring)."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise EquivError(f"not a run directory: {run_dir}")
    out: Dict[str, Any] = {"e1i_projection": PROJECTION_VERSION, "parts": []}

    records = None
    if (run_dir / "records.json").is_file():
        records = load_json(run_dir / "records.json")
        if not isinstance(records, list):
            raise EquivError("records.json must be a list")
        out["parts"].append("records")
        out["records"] = {
            "filenames": [_basename(r.get("filename")) for r in records],
            "final_frame_skip_count": records[-1].get("frame_skip_count") if records else None,
        }

    sdir = run_dir / "sidecars"
    if sdir.is_dir():
        files = {p.stem: p for p in sorted(sdir.glob("*.json"))}
        order = sorted(files)
        if records:
            wanted = [str(_basename(r.get("filename"))) for r in records]
            missing = [w for w in wanted if w not in files]
            extra = [n for n in order if n not in wanted]
            if missing or extra:
                raise EquivError(f"sidecars/ and records.json disagree: no sidecar for {missing}, "
                                 f"no record for {extra}")
            order = wanted
        out["parts"].append("sidecars")
        out["sidecars"] = [
            {"file": name, **project_sidecar(load_json(files[name]), final=(i == len(order) - 1), rows=rows)}
            for i, name in enumerate(order)
        ]

    ndir = run_dir / "nodeops"
    if ndir.is_dir():
        logs = sorted(ndir.glob("*.cst.jsonl"))
        if logs:
            out["parts"].append("nodeops_cst")
            out["nodeops_cst"] = {p.name[: -len(".cst.jsonl")]: _read_jsonl(p) for p in logs}

    if (run_dir / "status.json").is_file():
        events = load_json(run_dir / "status.json")
        out["parts"].append("status")
        out["status"] = [e for e in events if not (isinstance(e, dict) and e.get("kind") == "progress")]

    if (run_dir / "diagnostics.json").is_file():
        envelopes = load_json(run_dir / "diagnostics.json")
        out["parts"].append("diagnostics")
        out["diagnostics"] = _multiset(
            [{k: v for k, v in e.items() if k != "ts"} if isinstance(e, dict) else e for e in envelopes])

    qdir = run_dir / "image_queue"
    if video_sequences and qdir.is_dir():
        out["parts"].append("video_sequences")
        out["video_sequences"] = {p.stem: load_json(p) for p in sorted(qdir.glob("*.json"))}
    return out


def projection_text(projection: Dict[str, Any]) -> str:
    return canonical_dumps(projection) + "\n"


def compare_runs(a: Path, b: Path, rows: Optional[int] = None, video_sequences: bool = False) -> Report:
    """Project two run directories and compare the projections byte for byte."""
    report = Report(f"E1-I {a} vs {b}")
    ta = projection_text(project_run(a, rows, video_sequences)).encode()
    tb = projection_text(project_run(b, rows, video_sequences)).encode()
    report.ran("e1i_projection_equal")
    inner = Report("")
    if not replay.compare_bytes(ta, tb, inner):
        for f in inner.failures:
            report.fail("e1i_projection_equal", f"{f.rule}: {f.message}", f.path)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="project", description="E1-I projection of an engine run (Appendix A.4).")
    p.add_argument("run_dir", type=Path)
    p.add_argument("other", type=Path, nargs="?", help="second run directory: compare the two projections")
    p.add_argument("--rows", type=int, help="keep only the first N rows of the per-row arrays")
    p.add_argument("--video-sequences", action="store_true",
                   help="include image_queue/ sequences (only for scenarios that stop on max_frames)")
    p.add_argument("-o", "--output", help="write the projection here instead of stdout")
    args = p.parse_args(argv)
    try:
        if args.other is not None:
            report = compare_runs(args.run_dir, args.other, args.rows, args.video_sequences)
            print(report.render())
            return report.exit_code()
        write_text(args.output, projection_text(project_run(args.run_dir, args.rows, args.video_sequences)))
        return 0
    except EquivError as e:
        print(f"project: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
