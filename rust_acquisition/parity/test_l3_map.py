"""L3 map check (plan Appendix F): ``L3_MAP.json`` names, for every function of the
Python endpoint/unit test files, where its behaviour is tested for the Rust server.

* the keys are exactly the test functions of the listed files (a missing entry fails,
  and so does an entry for a function that no longer exists);
* ``ported``: the L3 function exists in ``parity/l3`` and takes the ``twin`` fixture
  (so it runs on both backends);
* ``rust``: the named ``fn`` exists in the named file as a test (or, with
  ``instantiated_in``, as a shared case instantiated by that ``manager_ports!`` module);
* ``l2``: the transcript exists and carries the listed ``covers`` labels;
* ``not_reimplemented``: the Python function it points at exists;
* ``missing``: no Rust counterpart yet: a strict xfail naming the owner.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
RUST_ROOT = HERE.parent
REPO_ROOT = RUST_ROOT.parent
MAP = json.loads((HERE / "L3_MAP.json").read_text(encoding="utf-8"))
FUNCTIONS: dict[str, dict] = MAP["functions"]
TRANSCRIPTS = RUST_ROOT / "fixtures" / "api" / "transcripts"
# Appendix F.2: functions per file.
EXPECTED_COUNTS = {
    "tests/acquisition/test_recording_api.py": 7,
    "tests/acquisition/test_session_summary.py": 4,
    "tests/acquisition/test_health_integration.py": 6,
    "tests/acquisition/test_restart_acquisition.py": 9,
    "tests/acquisition/test_health_poller_busy_states.py": 9,
    "tests/acquisition/test_force_ip_endpoint.py": 9,
    "tests/acquisition/test_session_salt_persistence.py": 8,
    "tests/acquisition/test_main_ws_broadcast.py": 11,
    "tests/acquisition/test_diagnostics_manager.py": 9,
    "tests/backend/test_recording_db.py": 10,
    "tests/backend/test_recording_db_migration.py": 4,
}


def python_tests(path: Path) -> dict[str, ast.AST]:
    """``Class::test_fn`` / ``test_fn`` -> node, for every test function of a file."""
    out = {}
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            out[node.name] = node
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name.startswith("test_"):
                    out[f"{node.name}::{sub.name}"] = sub
    return out


def all_python_functions() -> set[str]:
    return {f"{rel}::{name}" for rel in MAP["files"] for name in python_tests(REPO_ROOT / rel)}


def test_map_lists_the_files_of_appendix_f():
    assert set(MAP["files"]) == set(EXPECTED_COUNTS)
    for rel, count in EXPECTED_COUNTS.items():
        assert len(python_tests(REPO_ROOT / rel)) == count, rel


def test_every_python_function_has_exactly_one_entry():
    actual = all_python_functions()
    assert not actual - set(FUNCTIONS), f"functions without an L3_MAP.json entry: {sorted(actual - set(FUNCTIONS))}"
    assert not set(FUNCTIONS) - actual, f"entries for functions that do not exist: {sorted(set(FUNCTIONS) - actual)}"


def test_the_portable_files_are_ported_whole():
    """F.2: every function of the four portable files is ``ported``; none elsewhere is."""
    portable = [rel for rel in MAP["files"] if Path(rel).name in (
        "test_recording_api.py", "test_session_summary.py", "test_health_integration.py",
        "test_restart_acquisition.py")]
    for key, entry in FUNCTIONS.items():
        rel = key.split("::", 1)[0]
        assert (entry["disposition"] == "ported") == (rel in portable), key


def rust_test_exists(target: dict) -> str | None:
    """``None`` when the Rust test exists, else what is wrong."""
    path = RUST_ROOT / target["file"]
    if not path.is_file():
        return f"{target['file']} does not exist"
    text = path.read_text(encoding="utf-8")
    name = re.escape(target["fn"])
    if "instantiated_in" in target:
        if not re.search(rf"pub async fn {name}\s*\(", text):
            return f"no shared case `{target['fn']}` in {target['file']}"
        block = re.search(rf"manager_ports!\(\s*{re.escape(target['instantiated_in'])}\s*,(.*?)\);", text, re.S)
        if not block or not re.search(rf"\b{name}\b", block.group(1)):
            return f"`{target['fn']}` is not instantiated by manager_ports!({target['instantiated_in']}, ...)"
        return None
    if not re.search(rf"#\[(tokio::)?test[^\]]*\]\s*(?:#\[[^\]]*\]\s*)*(?:async\s+)?fn {name}\s*\(", text):
        return f"no #[test] fn `{target['fn']}` in {target['file']}"
    return None


def l2_target_exists(target: dict) -> str | None:
    path = TRANSCRIPTS / f"{target['transcript']}.json"
    if not path.is_file():
        return f"no transcript {target['transcript']}"
    labels = set()
    for event in json.loads(path.read_text(encoding="utf-8"))["events"]:
        covers = event.get("covers") or []
        labels.update([covers] if isinstance(covers, str) else covers)
    absent = [c for c in target.get("covers", []) if c not in labels]
    return f"transcript {target['transcript']} has no step labelled {absent}" if absent else None


def _params():
    for key, entry in sorted(FUNCTIONS.items()):
        marks = []
        if entry["disposition"] == "missing":
            marks.append(pytest.mark.xfail(strict=True, reason=f"no Rust test yet ({entry['owner']}): {entry['what']}"))
        yield pytest.param(key, id=key.split("/")[-1], marks=marks)


@pytest.mark.parametrize("key", list(_params()))
def test_mapped_target_exists(key: str):
    entry = FUNCTIONS[key]
    disposition = entry["disposition"]
    problems = [p for p in map(rust_test_exists, entry.get("rust", [])) if p]
    problems += [p for p in map(l2_target_exists, entry.get("l2", [])) if p]
    if disposition == "ported":
        rel, _, name = entry["l3"].partition("::")
        tests = python_tests(HERE / rel) if (HERE / rel).is_file() else {}
        assert name in tests, f"{entry['l3']} does not exist"
        assert name == key.rsplit("::", 1)[1], "a ported function keeps its name"
        assert "twin" in [a.arg for a in tests[name].args.args], "a ported function runs on the twin fixture"
    elif disposition == "not_portable":
        assert entry.get("rust") or entry.get("l2"), "a non-portable function needs a Rust test or an L2 transcript"
    elif disposition == "not_reimplemented":
        rel, _, name = entry["python_test"].partition("::")
        assert name in python_tests(REPO_ROOT / rel)
    elif disposition == "missing":
        assert not problems, problems  # its partial targets must still be real
        pytest.fail(f"no Rust test yet ({entry['owner']}): {entry['what']}")
    else:
        pytest.fail(f"unknown disposition {disposition!r}")
    assert not problems, problems


def test_the_checkers_reject_targets_that_do_not_exist():
    ws = "crates/api-server/src/ws.rs"
    assert rust_test_exists({"file": ws, "fn": "no_such_test"})
    assert rust_test_exists({"file": "crates/api-server/tests/ws_hub.rs", "fn": "anything"})
    assert rust_test_exists({"file": ws, "fn": "connect_accepts_and_registers", "instantiated_in": "no_such_module"})
    # A helper that is not a test does not count.
    assert rust_test_exists({"file": "crates/recdb/tests/python_ports.rs", "fn": "seeded"})
    assert l2_target_exists({"transcript": "no_such_transcript"})
    assert l2_target_exists({"transcript": "force_ip", "covers": ["force_ip:409_mode"]})
    assert l2_target_exists({"transcript": "force_ip", "covers": ["force_ip:200"]}) is None
