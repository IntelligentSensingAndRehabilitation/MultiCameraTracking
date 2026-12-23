"""The comparator must report what it is there to catch (no servers needed).

The Python golden of a scenario stands in for the Rust transcript; it compares equal
unmodified, and each single mutation must be reported.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from twin import runner  # noqa: E402


def golden(sid: str) -> dict:
    return json.loads((runner.TRANSCRIPTS / f"{sid}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("sid", [s for s in runner.scenario_ids() if not s.startswith("dv10_")])
def test_identical_transcripts_compare_equal(sid: str):
    g = golden(sid)
    assert runner.compare(sid, g, copy.deepcopy(g)) == []


def _first(events: list[dict], kind: str) -> dict:
    return next(e for e in events if e["kind"] == kind)


def test_mutations_are_reported():
    g = golden("new_trial_happy")
    cases = []

    m = copy.deepcopy(g)
    _first(m["events"], "http")["response"]["status"] = 418
    cases.append(("status", m))

    m = copy.deepcopy(g)
    http = _first(m["events"], "http")["response"]
    http["headers"] = list(reversed(http["headers"]))
    cases.append(("header order", m))

    m = copy.deepcopy(g)
    http = _first(m["events"], "http")["response"]
    http["body"] = http.get("body", "") + " "
    cases.append(("body byte", m))

    m = copy.deepcopy(g)
    ws = next(e for e in m["events"] if e["kind"] == "ws_collect" and len(e["messages"]) >= 2)
    ws["messages"] = list(reversed(ws["messages"]))
    cases.append(("ws order", m))

    m = copy.deepcopy(g)
    m["final"]["recorder_calls"] = m["final"]["recorder_calls"][:-1]
    cases.append(("call log", m))

    m = copy.deepcopy(g)
    m["final"]["tree"] = m["final"]["tree"][:-1]
    cases.append(("file tree", m))

    m = copy.deepcopy(g)
    m["events"] = m["events"][:-1]
    cases.append(("missing event", m))

    for name, mutated in cases:
        assert runner.compare("new_trial_happy", g, mutated), f"mutation not reported: {name}"


def test_ws_frames_are_compared_one_by_one():
    """One changed frame in a collect is reported alone, under its own kind."""
    g = golden("new_trial_happy")
    m = copy.deepcopy(g)
    ws = next(e for e in m["events"] if e["kind"] == "ws_collect"
              and sum("text" in x for x in e["messages"]) >= 3)
    texts = [x for x in ws["messages"] if "text" in x]
    texts[1]["text"] = '{"status":"Bogus"}'
    details = runner.compare_detailed("new_trial_happy", g, m)
    assert [d["key"] for d in details] == [f"{ws['step']}:ws:{ws['name']}:status"]
    assert "Bogus" in details[0]["text"]


def test_rust_only_events_are_reported():
    g = golden("new_trial_happy")
    m = copy.deepcopy(g)
    extra = copy.deepcopy(_first(m["events"], "http"))
    extra["step"] = 9999
    m["events"].append(extra)
    assert [d["key"] for d in runner.compare_detailed("new_trial_happy", g, m)] == ["9999:extra_event"]


def test_a_run_without_final_state_is_reported():
    g = golden("new_trial_happy")
    m = copy.deepcopy(g)
    m["final"] = None
    assert "final:no_final" in [d["key"] for d in runner.compare_detailed("new_trial_happy", g, m)]


DV10 = [s for s in runner.scenario_ids() if s.startswith("dv10_")]


@pytest.mark.parametrize("sid", DV10)
def test_dv10_python_behaviour_is_rejected_exactly_where_dv10_differs(sid: str):
    """Python's own transcript, offered as the Rust one, is refused at every event,
    socket and final state for which responsive_expect states something else, and
    nowhere else."""
    g = golden(sid)
    rules_http, rules_ws, rule_final = runner._load_rules(sid)
    by_id = {e["id"]: e for e in g["events"] if e.get("kind") == "http" and "id" in e}
    last = max(e["step"] for e in g["events"])
    allowed = set()
    required = set()
    for rid, rule in rules_http.items():
        rust = rule.get("rust") or {}
        if rust.get("same_as_python"):
            continue
        step = by_id[rid]["step"]
        want = runner.expected_http(by_id[rid], rule)
        have = runner._response_view(by_id[rid]["response"])
        fields = {f for f in set(want) | set(have) if want.get(f) != have.get(f)}
        assert fields, f"{sid}: the rule for {rid} states Python's own response"
        required |= {f"{step}:{f}" for f in fields - {"headers"}}
        if "headers" in fields:  # reported per header value (here: the stated body's length)
            required.add(f"{step}:header:content-length")
    for name, rule in rules_ws.items():
        if not (rule.get("rust") or {}).get("same_as_python"):
            allowed.add(f"ws:ws:{name}:")
    if ((rule_final or {}).get("rust") or {}).get("differs"):
        allowed |= {"final:snapshot:", f"{last}:snapshot:"}
    keys = {d["key"] for d in runner.compare_detailed(sid, g, copy.deepcopy(g))}
    assert required <= keys
    stray = {k for k in keys - required if not any(k.startswith(a) for a in allowed)}
    assert not stray, stray


def test_dv10_stated_body_carries_its_own_content_length():
    sid = "dv10_configure_new_trial_deferred"
    g = golden(sid)
    rules_http, _, _ = runner._load_rules(sid)
    event = next(e for e in g["events"] if e.get("id") == "g_new_trial")
    want = runner.expected_http(event, rules_http["g_new_trial"])
    length = dict(map(tuple, want["headers"]))["content-length"]
    assert int(length) == len(rules_http["g_new_trial"]["rust"]["body"].encode("utf-8"))
    assert [k for k, _ in want["headers"]] == [k for k, _ in event["response"]["headers"]]


def test_dv10_patched_body_with_placeholders_keeps_the_wire_length():
    """The oracle records a body with ``<workdir>`` / ``<repo>`` but ``content-length`` as
    sent.  For a merge patch on such a body the expected length is Python's wire length
    plus what the patch changed, not the length of the recorded text."""
    sid = "dv10_configure_reads"
    g = golden(sid)
    rules_http, _, _ = runner._load_rules(sid)
    event = next(e for e in g["events"] if e.get("id") == "r_health")
    recorded = event["response"]["body"]
    assert "<workdir>" in recorded or "<repo>" in recorded
    sent = int(dict(map(tuple, event["response"]["headers"]))["content-length"])
    assert sent != len(recorded.encode("utf-8")), "the golden no longer shows the case"
    want = runner.expected_http(event, rules_http["r_health"])
    assert want["body"] != recorded
    length = int(dict(map(tuple, want["headers"]))["content-length"])
    assert length - sent == len(want["body"].encode("utf-8")) - len(recorded.encode("utf-8"))


def test_dv10_immediate_request_must_not_be_pending():
    sid = "dv10_reset_cameras"
    g = golden(sid)
    rust = copy.deepcopy(g)
    for e in rust["events"]:
        if e["kind"] == "expect_pending":
            e["pending_actual"] = {rid: True for rid in e["ids"]}
    problems = runner.compare(sid, g, rust)
    assert any("must be answered immediately" in p for p in problems)
