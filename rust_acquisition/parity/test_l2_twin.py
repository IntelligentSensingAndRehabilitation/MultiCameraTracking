"""L2: live Python app vs live Rust server, one test per stub scenario (plan 8, L-API L2).

Run from this directory::

    cargo build -p api-server --features test-control --bin mct-acq   # in rust_acquisition/
    MCT_ACQ_BIN=<path to that mct-acq> python3 -m pytest test_l2_twin.py -p no:cacheprovider

Each test starts both servers (Python on an ephemeral loopback port, ``mct-acq`` on
8001; never 8000), drives the scenario and requires:

* the live Python transcript equals the committed golden;
* the differences between Python and Rust are exactly the ones ``known_gaps.json``
  pins for the scenario: every difference must match a pin (same step and field, and
  the pin's ``contains`` text when it has one), and every pin must still match a
  difference.

A scenario without an entry in ``known_gaps.json`` must be equal.  A pin names one
field of one step, so it cannot cover a difference anywhere else.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from twin import runner  # noqa: E402

GAPS = json.loads((HERE / "known_gaps.json").read_text(encoding="utf-8"))


def pins_of(sid: str) -> list[dict]:
    """The pins of a scenario as ``{"class", "key", "contains"}``."""
    out = []
    for name, pins in GAPS["scenarios"].get(sid, {}).items():
        for pin in pins:
            pin = {"key": pin} if isinstance(pin, str) else pin
            out.append({"class": name, "key": pin["key"], "contains": pin.get("contains", "")})
    return out


def judge(details: list[dict], pins: list[dict]) -> tuple[list[str], list[dict]]:
    """``(unexplained difference lines, pins that match nothing)``."""
    used = [False] * len(pins)
    unexplained = []
    for d in details:
        hit = [i for i, pin in enumerate(pins) if pin["key"] == d["key"] and pin["contains"] in d["text"]]
        if not hit:
            unexplained.append(f"{d['key']} | {d['text'][:900]}")
        for i in hit:
            used[i] = True
    return unexplained, [pin for pin, u in zip(pins, used) if not u]


def binary() -> Path:
    path = os.environ.get("MCT_ACQ_BIN")
    if not path:
        pytest.skip("MCT_ACQ_BIN is not set (mct-acq built with --features test-control)")
    return Path(path)


def test_known_gaps_name_real_scenarios_and_classes():
    ids = set(runner.scenario_ids())
    assert set(GAPS["scenarios"]) <= ids
    used = set()
    for sid, classes in GAPS["scenarios"].items():
        assert classes, sid
        used |= set(classes)
        for pins in classes.values():
            assert pins, f"{sid}: a class without pins"
            for pin in pins:
                key = pin if isinstance(pin, str) else pin["key"]
                step, _, field = key.partition(":")
                assert field and (step.isdigit() or step in ("final", "ws", "driver")), key
    used |= {gap for by_backend in GAPS["l3"].values() for gap in by_backend.values()}
    assert used == set(GAPS["classes"]), "every class is used and every used class is described"
    for info in GAPS["classes"].values():
        assert info["owner"] and info["what"]


def test_judge_rejects_what_no_pin_names():
    pins = [{"class": "c", "key": "3:body", "contains": "/api/v1/health"}]
    assert judge([{"key": "3:body", "text": "step 3 GET /api/v1/health: body: ..."}], pins) == ([], [])
    unexplained, stale = judge([{"key": "3:status", "text": "step 3 GET /api/v1/health: status"}], pins)
    assert unexplained and stale == pins
    unexplained, _ = judge([{"key": "3:body", "text": "step 3 GET /api/v1/session: body"}], pins)
    assert unexplained


@pytest.mark.parametrize("sid", runner.scenario_ids())
def test_twin(sid: str, tmp_path: Path):
    result = runner.run_twin(sid, binary(), tmp_path / "twin")
    assert not result["python_error"], result["python_error"]
    assert not result["drift"], result["drift"]
    unexplained, stale = judge(result["details"], pins_of(sid))
    assert not unexplained, "differences that known_gaps.json does not pin:\n" + "\n".join(unexplained)
    assert not stale, f"known_gaps.json pins for {sid} that no longer occur (remove them): {stale}"
