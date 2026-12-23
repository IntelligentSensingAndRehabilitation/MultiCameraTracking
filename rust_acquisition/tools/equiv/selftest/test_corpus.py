"""Live rules against real sidecars written by the production Python engine.

Runs only when ``MCT_CORPUS_DIR`` is set (plan §8 CI, corpus gate): the corpus
holds PHI-adjacent recordings and is never committed or copied. Read-only.

In scope are the files the current writer can produce: ``diagnostics_version ==
2`` with ``frame_skip_events`` and ``ptp_jump_events`` (plan §8 L-B, B2). Each
must satisfy every single-trial rule. This guards the rule table against being
stricter than the engine it describes.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from equiv import common, live

CORPUS = os.environ.get("MCT_CORPUS_DIR")

pytestmark = pytest.mark.skipif(not CORPUS, reason="MCT_CORPUS_DIR is not set (corpus gate)")


def _in_scope():
    out, skipped = [], []
    for path in sorted(Path(CORPUS).glob("*/*/*.json")):
        if "rust-acq-test" in path.parts:
            continue
        try:
            doc = common.load_json(path)
        except common.EquivError:
            continue
        if isinstance(doc, dict) and "real_times" in doc:
            if doc.get("diagnostics_version") == 2 and "frame_skip_events" in doc and "ptp_jump_events" in doc:
                out.append((path, doc))
            else:
                skipped.append(path)
    return out, skipped


def test_production_sidecars_satisfy_the_single_trial_rules():
    in_scope, skipped = _in_scope()
    assert in_scope, f"no in-scope sidecar under {CORPUS}"
    failures = []
    for path, doc in in_scope:
        report = common.Report(str(path))
        # The trial mode is not recorded in the sidecar, so the max-frames-only rule is left out.
        opts = live.LiveOptions(skip_rules={"total_acquired_rows"})
        live.check_trial(live.Trial([path.stem], [doc]), opts, report)
        if not report.ok:
            failures.append(report.render())
    print(f"corpus: {len(in_scope)} in scope, {len(skipped)} older-writer file(s) out of scope")
    assert not failures, "\n".join(failures)
