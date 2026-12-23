"""L2.5 scripted end-to-end twin runner (plan section 8 "L2.5", WP48, M4 exit).

For one scenario of ``parity/e2e/scenarios`` this

1. runs the **unmodified Python app** with oracle O's ``FlirRecorder`` on
   ``fake_pyspin`` (``py_side.py``, a fresh process and scratch directory);
2. runs the **Rust server** ``mct-acq-e2e --backend scripted`` (``ScriptedSpin``,
   the real engine, the real encoder) with the same driver and the same scenario
   (``rust_side.py``);
3. compares the two (``compare.py``).

CLI::

    python3 -m e2e.runner --binary <mct-acq-e2e> [--only id ...] [--keep DIR] [--json FILE]

``--binary`` defaults to ``$MCT_ACQ_E2E_BIN``.  Exit status 0: every scenario equal
(known gaps of ``known_gaps.json`` are still reported and still fail here; the pytest
wrapper ``test_l25.py`` is what applies the pins).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARITY = HERE.parent
for _p in (str(PARITY), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common  # noqa: E402

PY_SIDE = HERE / "py_side.py"
RUST_SIDE = HERE / "rust_side.py"
#: Seconds added to a scenario's own deadline before the parent kills a side.
PARENT_GRACE_S = 30.0


def _run_side(cmd: list[str], work: Path, out: Path, env: dict, deadline_s: float) -> tuple[dict | None, str]:
    work.mkdir(parents=True)
    started = time.monotonic()
    proc = subprocess.Popen(cmd, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        _, stderr = proc.communicate(timeout=deadline_s + PARENT_GRACE_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        _, stderr = proc.communicate()
        stderr = (stderr or "") + f"\nkilled by the runner after {time.monotonic() - started:.0f} s"
    tail = "\n".join((stderr or "").strip().splitlines()[-15:])
    if not out.exists():
        return None, f"exit {proc.returncode}\n{tail}"
    return json.loads(out.read_text(encoding="utf-8")), ("" if proc.returncode == 0 else
                                                         f"exit {proc.returncode}\n{tail}")


def run_python(scenario: Path, tmp: Path, deadline_s: float) -> tuple[dict | None, str]:
    """The Python app on ``fake_pyspin``, live (working directory ``tmp/py-work``)."""
    out = tmp / "python.json"
    env = common.guard_env(tmp / "guard-python.jsonl")
    env["MCT_ORACLE_TREE"] = str(common.oracle_tree())
    return _run_side([sys.executable, str(PY_SIDE), str(scenario), str(out)], tmp / "py-work", out, env,
                     deadline_s)


def run_rust(scenario: Path, tmp: Path, binary: Path, deadline_s: float) -> tuple[dict | None, str]:
    """The Rust server on ``ScriptedSpin``, live (working directory ``tmp/rs-work``, the
    same length as Python's so that paths in bodies have equal lengths)."""
    out = tmp / "rust.json"
    env = common.guard_env(tmp / "guard-rust.jsonl")
    return _run_side([sys.executable, str(RUST_SIDE), str(scenario), str(out), str(binary)],
                     tmp / "rs-work", out, env, deadline_s)


def run_twin(sid: str, binary: Path, tmp: Path) -> dict:
    """Run both sides of one scenario and compare them."""
    import compare

    path = common.scenario_path(sid)
    sc = common.load_scenario(path)
    python, py_err = run_python(path, tmp, sc["deadline_s"])
    rust, rs_err = run_rust(path, tmp, binary, sc["deadline_s"])
    result = {"id": sid, "class": sc["class"], "python_error": py_err, "rust_error": rs_err,
              "details": [], "notes": []}
    if python is None or rust is None:
        result["details"] = [{"key": "driver:no_transcript", "text": "a side produced no transcript: "
                              f"python {py_err!r}, rust {rs_err!r}"}]
    else:
        result.update(compare.compare(sc, python, rust, tmp / "py-work", tmp / "rs-work", tmp / "compare"))
    result["problems"] = [p["text"] for p in result["details"]]
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--binary", type=Path, default=os.environ.get("MCT_ACQ_E2E_BIN"),
                    help="mct-acq-e2e (parity/e2e/server); default $MCT_ACQ_E2E_BIN")
    ap.add_argument("--only", nargs="*", help="scenario ids (default: all)")
    ap.add_argument("--keep", type=Path, help="copy the scratch directory here (videos included)")
    ap.add_argument("--json", type=Path, help="write the per-scenario results here")
    ap.add_argument("-v", "--verbose", action="store_true", help="print the notes of every scenario")
    args = ap.parse_args(argv)
    if not args.binary or not Path(args.binary).is_file():
        ap.error("--binary (or $MCT_ACQ_E2E_BIN) must name the built mct-acq-e2e")
    results = []
    with tempfile.TemporaryDirectory(prefix="mct-e2e-", ignore_cleanup_errors=True) as top:
        for sid in args.only or common.scenario_ids():
            started = time.monotonic()
            r = run_twin(sid, Path(args.binary).resolve(), Path(top) / sid)
            results.append(r)
            ok = not (r["problems"] or r["python_error"] or r["rust_error"])
            print(f"{'PASS' if ok else 'FAIL'} {sid} [{r['class']}] ({time.monotonic() - started:.1f} s)"
                  + ("" if ok else f" ({len(r['problems'])} differences)"))
            for line in ([r["python_error"], r["rust_error"]] + r["problems"])[:12]:
                if line:
                    print("     " + line[:700])
            if args.verbose:
                for line in r["notes"]:
                    print("     note: " + line[:700])
        if args.keep:
            shutil.copytree(top, args.keep, dirs_exist_ok=True)
            print(f"kept: {args.keep}")
    if args.json:
        args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    failed = [r["id"] for r in results if r["problems"] or r["python_error"] or r["rust_error"]]
    print(f"{len(results) - len(failed)}/{len(results)} scenarios equal; failing: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
