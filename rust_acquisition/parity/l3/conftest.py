"""Fixtures of the L3 suite: ``twin`` is parametrised over ``backend in {python, rust}``."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness  # noqa: E402

GAPS = json.loads((HERE.parent / "known_gaps.json").read_text(encoding="utf-8")).get("l3", {})


@pytest.fixture(params=harness.BACKENDS)
def backend(request) -> str:
    return request.param


@pytest.fixture
def twin(backend: str, tmp_path: Path, request) -> harness.Twin:
    binary = None
    if backend == "rust":
        path = os.environ.get("MCT_ACQ_BIN")
        if not path:
            pytest.skip("MCT_ACQ_BIN is not set (mct-acq built with --features test-control)")
        binary = Path(path)
    return harness.Twin(backend, tmp_path, binary)


def pytest_collection_modifyitems(items):
    """A function listed in known_gaps.json ``l3`` for a backend is a strict xfail: it
    must fail for the declared cause's owner to fix, and the entry must be removed as
    soon as it passes (strict), so the list cannot go stale."""
    for item in items:
        if not str(item.fspath).startswith(str(HERE)):
            continue
        name = getattr(item, "originalname", None) or item.name
        backend = getattr(getattr(item, "callspec", None), "params", {}).get("backend")
        gap = GAPS.get(f"{Path(str(item.fspath)).name}::{name}", {}).get(backend or "")
        if gap:
            item.add_marker(pytest.mark.xfail(reason=f"known gap: {gap}", strict=True))
