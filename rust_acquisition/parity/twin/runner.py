"""L2 twin runner (plan section 8, L-API L2; WP47).

For one stub scenario this

1. runs the **unmodified Python app** live (``oracle/gen_api_transcripts.py --child``:
   uvicorn on an ephemeral loopback port, ``StubRecorder``, the WP09 no-hardware and
   no-DataJoint guards) and checks that the live transcript equals the committed
   golden ``fixtures/api/transcripts/<id>.json``;
2. runs the **Rust server** live (``rust_side.py``: ``mct-acq`` with ``test-control``
   on port 8001) with the same client code and the same scenario YAML;
3. compares the two transcripts event by event with the normalisers declared in
   ``fixtures/api/MANIFEST.json``.  For ``dv10`` scenarios the expectation of an
   event is what ``fixtures/api/responsive_expect/<id>.json`` states (plan DV10);
   everything it does not list must equal Python.  WebSocket sequences are compared
   frame by frame, and events that only the Rust side produced are reported.

Nothing here reads a Rust-produced golden: the expectation is always the Python
transcript (or the hand-written DV10 file).

CLI::

    python3 -m twin.runner --binary <mct-acq> [--only id ...] [--keep]
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
RUST_ROOT = REPO_ROOT / "rust_acquisition"
FIXTURES = RUST_ROOT / "fixtures"
SCENARIO_DIR = FIXTURES / "stub_scenarios"
TRANSCRIPTS = FIXTURES / "api" / "transcripts"
RESPONSIVE = FIXTURES / "api" / "responsive_expect"
GEN = RUST_ROOT / "oracle" / "gen_api_transcripts.py"
RUST_SIDE = HERE / "rust_side.py"
# Snapshot parts the Rust side can produce through the test-control surface.
SNAPSHOT_KEYS = ("recorder_calls", "db", "tree")
INSIGHT_CODES = ('"code":"trial_symptom_detected"', '"code":"session_pattern_detected"')


def scenario_ids() -> list[str]:
    return sorted(p.stem for p in SCENARIO_DIR.glob("*.yaml") if not p.stem.startswith("_"))


def guard_env(guard_log: Path) -> dict:
    """The environment of every process started here: WP09 guards on (plan 9.0)."""
    env = dict(os.environ)
    env.pop("MCT_PRODUCTION", None)
    env.update({"MCT_NO_HW": "1", "MCT_DATAJOINT": "off", "MCT_GUARD_LOG": str(guard_log),
                "PYTHONPATH": str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", ""),
                "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0"})
    return env


def _run_side(cmd: list[str], work: Path, out: Path, env: dict) -> tuple[dict | None, str]:
    work.mkdir(parents=True)
    proc = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True, timeout=300)
    tail = "\n".join((proc.stderr or "").strip().splitlines()[-15:])
    if not out.exists():
        return None, f"exit {proc.returncode}\n{tail}"
    return json.loads(out.read_text(encoding="utf-8")), ("" if proc.returncode == 0 else
                                                         f"exit {proc.returncode}\n{tail}")


def scenario_path(sid: str) -> Path:
    return SCENARIO_DIR / f"{sid}.yaml"


def run_python(scenario: Path, tmp: Path) -> tuple[dict | None, str]:
    """The Python app, live, through the oracle's own child mode (working directory
    ``tmp/py-work``)."""
    out = tmp / "python.json"
    return _run_side([sys.executable, str(GEN), "--child", str(scenario), str(out)],
                     tmp / "py-work", out, guard_env(tmp / "guard-python.jsonl"))


def run_rust(scenario: Path, tmp: Path, binary: Path, real_bridge: bool = False) -> tuple[dict | None, str]:
    """The Rust server, live, through ``rust_side.py`` (working directory ``tmp/rs-work``,
    the same length as Python's so that paths in bodies have equal lengths)."""
    out = tmp / "rust.json"
    env = guard_env(tmp / "guard-rust.jsonl")
    if real_bridge:
        env["MCT_TWIN_REAL_BRIDGE"] = "1"
    return _run_side([sys.executable, str(RUST_SIDE), str(scenario), str(out), str(binary)],
                     tmp / "rs-work", out, env)


# --------------------------------------------------------------------------------------
# Normalisers (fixtures/api/MANIFEST.json "normalisers")
# --------------------------------------------------------------------------------------


def _mask_traceback(text: str) -> str:
    try:
        value = json.loads(text)
    except ValueError:
        return text
    if isinstance(value, dict) and value.get("code") == "trial_failed" \
            and isinstance(value.get("details"), dict) and "traceback" in value["details"]:
        value["details"]["traceback"] = "<masked>"
        return "masked:" + json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return text


def _ws_repr(message: dict) -> str:
    if "text" in message:
        return _mask_traceback(message["text"])
    if "jpeg" in message:  # preview frames: count and dimensions (pixels are WP42's goldens)
        return f"jpeg {message['jpeg']['width']}x{message['jpeg']['height']}"
    return f"binary {message.get('binary_length')} bytes"


def _sort_insight_runs(frames: list[str]) -> list[str]:
    """Normaliser ``insight_set_order``: runs of post-trial insights are multisets."""
    out, run = [], []
    for f in frames:
        if any(code in f for code in INSIGHT_CODES):
            run.append(f)
            continue
        out.extend(sorted(run))
        run = []
        out.append(f)
    return out + sorted(run)


def ws_sequence(messages: list[dict]) -> list[str]:
    return _sort_insight_runs([_ws_repr(m) for m in messages])


def _frame_kind(frame: str) -> str:
    """What a normalised frame is, for naming a difference: the envelope ``type`` (and
    ``code``), ``status`` for a status message, ``jpeg`` / ``binary`` / ``text``."""
    if frame.startswith("jpeg "):
        return "jpeg"
    if frame.startswith("binary "):
        return "binary"
    text = frame[len("masked:"):] if frame.startswith("masked:") else frame
    try:
        data = json.loads(text)
    except ValueError:
        return "text"
    if not isinstance(data, dict):
        return "text"
    if "type" in data:
        return f"{data['type']}/{data['code']}" if "code" in data else str(data["type"])
    return "status" if "status" in data else "json"


def diff_frames(want: list[str], got: list[str]) -> list[tuple[str, str]]:
    """Frame-by-frame differences of two message sequences as ``(kind, text)``: frames
    that are equal on both sides are not reported, so one wrong frame cannot hide
    behind another in the same collect."""
    out = []
    matcher = difflib.SequenceMatcher(a=want, b=got, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        py, rs = want[i1:i2], got[j1:j2]
        for k in range(max(len(py), len(rs))):
            a = py[k] if k < len(py) else None
            b = rs[k] if k < len(rs) else None
            if a is not None and b is not None and _frame_kind(a) != _frame_kind(b):
                out.append((_frame_kind(a), f"python frame {a!r} has no Rust counterpart"))
                out.append((_frame_kind(b), f"Rust frame {b!r} has no Python counterpart"))
            elif a is not None and b is not None:
                out.append((_frame_kind(a), f"python frame {a!r} != rust frame {b!r}"))
            elif a is not None:
                out.append((_frame_kind(a), f"python frame {a!r} has no Rust counterpart"))
            else:
                out.append((_frame_kind(b), f"Rust frame {b!r} has no Python counterpart"))
    return out


def _response_view(resp: dict, portable: bool = False) -> dict:
    """The comparable part of a recorded response.

    ``portable``: the oracle records bodies with the scratch directory and the
    repository root replaced by ``<workdir>`` / ``<repo>`` but ``content-length`` as
    sent, so against the *committed golden* the length of such a body depends on where
    the run happened and is dropped.  Between the two live sides nothing is dropped:
    their working directories have names of equal length.
    """
    view = {k: resp.get(k) for k in ("status", "headers", "body", "body_b64", "body_sha256",
                                     "body_length", "client_error") if k in resp}
    body = view.get("body") or ""
    if portable and ("<workdir>" in body or "<repo>" in body):
        view["headers"] = [h for h in view.get("headers") or [] if h[0] != "content-length"]
    return view


def _events_view(events: list[dict]) -> list[dict]:
    return [{**e, "response": _response_view(e["response"], portable=True)}
            if e.get("kind") == "http" and "response" in e else e for e in events]


# --------------------------------------------------------------------------------------
# DV10 expectations
# --------------------------------------------------------------------------------------


def _apply_final_differs(final: dict, differs: list[dict]) -> dict:
    final = json.loads(json.dumps(final))
    for d in differs:
        node, parts = final, d["path"].split(".")
        missing = False
        for p in parts[:-1]:
            if not isinstance(node, dict) or p not in node:
                missing = True
                break
            node = node[p]
        if missing:
            continue
        if "value" in d:
            node[parts[-1]] = d["value"]
        elif "remove" in d and isinstance(node.get(parts[-1]), list):
            # ``remove`` names list items, or the ``path`` of file-tree entries.
            node[parts[-1]] = [x for x in node[parts[-1]] if x not in d["remove"]
                               and not (isinstance(x, dict) and x.get("path") in d["remove"])]
    return final


def first_difference(want, got, path: str = "") -> str:
    """Where two JSON values first differ, as ``path: python X != rust Y``."""
    if isinstance(want, dict) and isinstance(got, dict):
        for key in list(want) + [k for k in got if k not in want]:
            if key not in got:
                return f"{path}.{key}: python {json.dumps(want[key])[:300]} != rust <absent>"
            if key not in want:
                return f"{path}.{key}: python <absent> != rust {json.dumps(got[key])[:300]}"
            if want[key] != got[key]:
                return first_difference(want[key], got[key], f"{path}.{key}")
    if isinstance(want, list) and isinstance(got, list):
        for i, (a, b) in enumerate(zip(want, got)):
            if a != b:
                return first_difference(a, b, f"{path}[{i}]")
        if len(want) != len(got):
            longer, side = (want, "python") if len(want) > len(got) else (got, "rust")
            return (f"{path}: python has {len(want)} items, rust {len(got)}; first extra on {side}: "
                    f"{json.dumps(longer[min(len(want), len(got))])[:300]}")
    return f"{path}: python {json.dumps(want)[:300]} != rust {json.dumps(got)[:300]}"


def expected_http(py_event: dict, rule: dict | None) -> dict:
    """The response Rust must give for ``py_event`` under the DV10 ``rule`` (or none).

    A DV10 body replaces Python's; its ``content-length`` is that of the stated body,
    and every other header, in Python's order, still applies.  The oracle records a
    body with ``<workdir>`` / ``<repo>`` in place of the real paths but
    ``content-length`` as sent, so for a patched body of that kind the expected length
    is Python's wire length plus what the patch changed, not the length of the
    recorded text.
    """
    want = _response_view(py_event["response"])
    rust = (rule or {}).get("rust") or {"same_as_python": True}
    if rust.get("same_as_python"):
        return want
    recorded = want.get("body")
    want["status"] = rust["status"]
    if "body" in rust:
        want["body"] = rust["body"]
    elif "body_merge_patch" in rust:
        body = json.loads(want["body"])
        body.update(rust["body_merge_patch"])
        want["body"] = json.dumps(body, ensure_ascii=False, separators=(",", ":"))
    if "body" in want:
        stated = len(want["body"].encode("utf-8"))
        placeholders = isinstance(recorded, str) and ("<workdir>" in recorded or "<repo>" in recorded)

        def length(sent: str) -> str:
            if placeholders and sent.isdigit():
                return str(int(sent) + stated - len(recorded.encode("utf-8")))
            return str(stated)

        want["headers"] = [[k, length(v)] if k == "content-length" else [k, v]
                           for k, v in want.get("headers") or []]
    return want


def _load_rules(sid: str) -> tuple[dict, dict, dict | None]:
    rules_http, rules_ws, rule_final = {}, {}, None
    rpath = RESPONSIVE / f"{sid}.json"
    if rpath.exists():
        for entry in json.loads(rpath.read_text(encoding="utf-8"))["expect"]:
            if "event" in entry:
                rules_http[entry["event"]] = entry
            elif "ws" in entry:
                rules_ws[entry["ws"]] = entry
            elif entry.get("final"):
                rule_final = entry
    return rules_http, rules_ws, rule_final


def compare_detailed(sid: str, python: dict, rust: dict) -> list[dict]:
    """Every difference between the two live transcripts.

    Each difference is ``{"key": "<step>:<field>", "text": ...}``.  ``step`` is the step
    number, ``final``, ``ws`` (a whole socket stated by DV10) or ``driver``; ``field``
    names what differs (``status``, ``body``, ``header:<name>`` or ``headers`` when the
    header names or their order differ, ``ws:<socket>:<frame kind>``, ``snapshot:<part>``,
    ``no_event``, ``extra_event``, ...).  ``known_gaps.json`` pins
    declared gaps by these keys.
    """
    problems: list[dict] = []

    def add(step, field: str, text: str) -> None:
        problems.append({"key": f"{step}:{field}", "text": text})

    if rust.get("driver_error"):
        add("driver", "error", f"rust driver: {rust['driver_error']}")
    rules_http, rules_ws, rule_final = _load_rules(sid)
    differs = ((rule_final or {}).get("rust") or {}).get("differs")
    rust_events = {(e["step"], e["kind"]): e for e in rust.get("events") or []}
    matched: set[tuple] = set()
    last_step = max((e["step"] for e in python["events"]), default=-1)
    ws_py: dict[str, list[dict]] = {}
    ws_rs: dict[str, list[dict]] = {}
    for pe in python["events"]:
        key = (pe["step"], pe["kind"])
        step = pe["step"]
        where = f"step {step} ({pe['kind']})"
        re_ = rust_events.get(key)
        if re_ is None:
            add(step, "no_event", f"{where}: no Rust event")
            continue
        matched.add(key)
        if pe["kind"] == "expect_pending":
            # DV10: a request marked ``timing: immediate`` must already be answered.
            for rid, pending in (re_.get("pending_actual") or {}).items():
                if pending and rules_http.get(rid, {}).get("timing") == "immediate":
                    add(step, f"pending:{rid}",
                        f"{where}: {rid} must be answered immediately (DV10) but is pending")
            continue
        if pe["kind"] == "http":
            where = f"step {step} {pe['request']['method']} {pe['request']['target']}"
            want = expected_http(pe, rules_http.get(pe.get("id")))
            got = _response_view(re_.get("response") or {})
            for field in sorted(set(want) | set(got)):
                if want.get(field) == got.get(field):
                    continue
                wh, gh = want.get("headers") or [], got.get("headers") or []
                if field == "headers" and [k for k, _ in wh] == [k for k, _ in gh]:
                    # Same header names in the same order: name each differing value.
                    for (name, a), (_, b) in zip(wh, gh):
                        if a != b:
                            add(step, f"header:{name}", f"{where}: header {name}: python {a!r} != rust {b!r}")
                    continue
                add(step, field, f"{where}: {field}: python {want.get(field)!r} != rust {got.get(field)!r}")
        elif pe["kind"] == "ws_collect":
            ws_py.setdefault(pe["name"], []).extend(pe["messages"])
            ws_rs.setdefault(pe["name"], []).extend(re_["messages"])
            if pe["name"] in rules_ws:
                continue  # stated as a whole socket by DV10; compared below
            for kind, text in diff_frames(ws_sequence(pe["messages"]), ws_sequence(re_["messages"])):
                add(step, f"ws:{pe['name']}:{kind}", f"{where} {pe['name']}: {text}")
        elif pe["kind"] == "ws_reject":
            for field in ("accepted", "status", "headers", "body"):
                if pe.get(field) != re_.get(field):
                    add(step, field, f"{where}: {field}: python {pe.get(field)!r} != rust {re_.get(field)!r}")
        elif pe["kind"] == "ws_open":
            if pe.get("subprotocol") != re_.get("subprotocol"):
                add(step, "subprotocol", f"{where}: subprotocol differs")
        elif pe["kind"] == "snapshot":
            # DV10 states the final state; a snapshot taken as the last step differs the same way.
            want_snap = _apply_final_differs(pe, differs) if differs and step == last_step else pe
            for part in SNAPSHOT_KEYS:
                if want_snap.get(part) != re_.get(part):
                    add(step, f"snapshot:{part}", f"{where} {pe['id']}: {part} differs at "
                        + first_difference(want_snap.get(part), re_.get(part), part))
    for key in sorted(set(rust_events) - matched):
        add(key[0], "extra_event", f"step {key[0]} ({key[1]}): Rust event without a Python event")
    py_final, rs_final = python["final"], rust.get("final") or {}
    for name in sorted(set(py_final.get("ws_trailing", {})) | set(rs_final.get("ws_trailing", {}))):
        ws_py.setdefault(name, []).extend(py_final.get("ws_trailing", {}).get(name, []))
        ws_rs.setdefault(name, []).extend(rs_final.get("ws_trailing", {}).get(name, []))
        if name not in rules_ws:
            for kind, text in diff_frames(ws_sequence(py_final.get("ws_trailing", {}).get(name, [])),
                                          ws_sequence(rs_final.get("ws_trailing", {}).get(name, []))):
                add("final", f"ws_trailing:{name}:{kind}", f"final ws_trailing {name}: {text}")
    for name, rule in rules_ws.items():
        rust_rule = rule.get("rust") or {}
        if rust_rule.get("same_as_python"):
            want = ws_sequence(ws_py.get(name, []))
        else:
            want = _sort_insight_runs([_mask_traceback(m if isinstance(m, str) else m.get("text", ""))
                                       for m in rust_rule.get("messages", [])])
        for kind, text in diff_frames(want, ws_sequence(ws_rs.get(name, []))):
            add("ws", f"ws:{name}:{kind}", f"ws {name} (DV10): {text}")
    want_final = _apply_final_differs(py_final, differs) if differs else py_final
    if rust.get("final") is None:
        add("final", "no_final", "final: the Rust run produced no final state")
    else:
        for part in SNAPSHOT_KEYS:
            if want_final.get(part) != rs_final.get(part):
                add("final", f"snapshot:{part}", f"final: {part} differs at "
                    + first_difference(want_final.get(part), rs_final.get(part), part))
    return problems


def compare(sid: str, python: dict, rust: dict) -> list[str]:
    """Every difference between the two live transcripts, as readable lines."""
    return [p["text"] for p in compare_detailed(sid, python, rust)]


def golden_drift(sid: str, python: dict) -> list[str]:
    """The live Python run must reproduce the committed golden (same events and final)."""
    golden = json.loads((TRANSCRIPTS / f"{sid}.json").read_text(encoding="utf-8"))
    drift = []
    if _events_view(golden["events"]) != _events_view(python["events"]):
        drift.append(f"live Python differs from fixtures/api/transcripts/{sid}.json in 'events'")
    if golden["final"] != python["final"]:
        drift.append(f"live Python differs from fixtures/api/transcripts/{sid}.json in 'final'")
    return drift


def run_twin(sid: str, binary: Path, tmp: Path) -> dict:
    """Run both sides of one scenario; returns ``{python_error, rust_error, drift, problems}``."""
    python, py_err = run_python(scenario_path(sid), tmp)
    rust, rs_err = run_rust(scenario_path(sid), tmp, binary)
    result = {"id": sid, "python_error": py_err, "rust_error": rs_err, "drift": [], "problems": [],
              "details": []}
    if python is None or rust is None:
        result["details"] = [{"key": "driver:no_transcript", "text": "a side produced no transcript"}]
    else:
        result["drift"] = golden_drift(sid, python)
        result["details"] = compare_detailed(sid, python, rust)
    result["problems"] = [p["text"] for p in result["details"]]
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--binary", required=True, type=Path, help="mct-acq built with --features test-control")
    ap.add_argument("--only", nargs="*", help="scenario ids (default: all)")
    ap.add_argument("--keep", action="store_true", help="keep the scratch directory")
    ap.add_argument("--json", type=Path, help="write the per-scenario results here")
    args = ap.parse_args(argv)
    results = []
    with tempfile.TemporaryDirectory(prefix="mct-twin-", ignore_cleanup_errors=True) as top:
        for sid in args.only or scenario_ids():
            r = run_twin(sid, args.binary, Path(top) / sid)
            results.append(r)
            ok = not (r["problems"] or r["drift"] or r["python_error"])
            print(f"{'PASS' if ok else 'FAIL'} {sid}" + ("" if ok else f" ({len(r['problems'])} differences)"))
            for line in (r["drift"] + r["problems"])[:8]:
                print("     " + line[:600])
        if args.keep:
            import shutil
            kept = Path(tempfile.mkdtemp(prefix="mct-twin-kept-"))
            shutil.copytree(top, kept, dirs_exist_ok=True)
            print(f"kept: {kept}")
    if args.json:
        args.json.write_text(json.dumps(results, indent=1), encoding="utf-8")
    failed = [r["id"] for r in results if r["problems"] or r["drift"] or r["python_error"]]
    print(f"{len(results) - len(failed)}/{len(results)} scenarios equal; failing: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
