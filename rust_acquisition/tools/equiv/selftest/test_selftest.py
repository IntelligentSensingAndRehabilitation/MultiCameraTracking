"""The WP07 acceptance: Python vs Python passes, 20 seeded mutations all fail."""

from __future__ import annotations

import io

import pytest

from equiv.common import forbidden_modules_loaded
from equiv.selftest import run_selftest


def test_python_vs_python_passes(runs):
    a, a2, b = runs
    reports = run_selftest.baseline(a, a2, b)
    assert len(reports) >= 12
    failed = {name: r.render() for name, r in reports.items() if not r.ok}
    assert not failed, "\n".join(failed.values())
    # Every checker really ran rules (a report with nothing checked would pass vacuously).
    assert all(r.checked for r in reports.values())


def test_there_are_exactly_twenty_mutations():
    assert len(run_selftest.MUTATIONS) == 20
    assert len({m.name for m in run_selftest.MUTATIONS}) == 20


@pytest.mark.parametrize("index", range(20), ids=[m.name for m in run_selftest.MUTATIONS])
def test_seeded_mutation_fails(runs, tmp_path, index):
    mutation = run_selftest.MUTATIONS[index]
    report = run_selftest.run_mutation(index, runs[0], tmp_path, run_selftest.DEFAULT_SEED)
    assert not report.ok, f"mutation {mutation.name} was not detected"
    assert mutation.expected_rule in report.failed_rules(), report.render()


@pytest.mark.parametrize("seed", [1, 42, 987654321])
def test_selftest_other_seeds(seed):
    out = io.StringIO()
    assert run_selftest.selftest(seed, out=out), out.getvalue()
    assert "20/20 mutations caught" in out.getvalue()


def test_no_forbidden_imports(runs):
    """Plan §9.0: the tools never import multi_camera.datajoint, pose_pipeline or PySpin."""
    run_selftest.baseline(*runs)
    assert forbidden_modules_loaded() == []
