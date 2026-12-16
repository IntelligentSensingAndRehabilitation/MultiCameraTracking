"""Shared helpers for the guards self-tests (WP09).

Every trip test runs its probe in a **subprocess** with its own ``MCT_GUARD_LOG``,
so that tripping a guard on purpose does not fail the pytest session that runs the
self-tests (the plugin fails a session in which a guard was tripped).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

GUARDS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = GUARDS_DIR.parents[2]

#: Variables removed from the probe environment so each probe starts like a fresh,
#: unguarded shell would (a production-like HOME, no guard variables).
_SCRUB = (
    "MCT_NO_HW",
    "MCT_DATAJOINT",
    "MCT_DJ_BLOCKED_HOSTS",
    "MCT_GUARD_ORIG_HOME",
    "MCT_GUARD_HOME",
    "MCT_GUARD_LOG",
    "DJ_HOST",
    "DJ_PORT",
    "DJ_USER",
    "DJ_PASS",
    "PYTHONPATH",
    "CI",
)


class Probe:
    def __init__(self, proc: subprocess.CompletedProcess, log_path: Path):
        self.returncode = proc.returncode
        self.stdout = proc.stdout
        self.stderr = proc.stderr
        self.log_path = log_path

    @property
    def log(self) -> list:
        if not self.log_path.exists():
            return []
        return [json.loads(line) for line in self.log_path.read_text().splitlines() if line.strip()]

    def kinds(self, kind: str) -> list:
        return [e for e in self.log if e["kind"] == kind]

    def socket_events(self) -> list:
        return [e for e in self.log if e["kind"] in ("socket_connect", "socket_blocked", "dns_blocked")]

    def describe(self) -> str:
        return f"rc={self.returncode}\n--- stdout\n{self.stdout}\n--- stderr\n{self.stderr}"


@pytest.fixture
def fake_home(tmp_path):
    """A HOME that looks like production: it holds a ``.datajoint_config.json``.

    The host is in the RFC 5737 documentation range, so even a broken guard cannot
    reach anything real from these tests.
    """
    home = tmp_path / "home"
    home.mkdir()
    (home / ".datajoint_config.json").write_text(
        json.dumps(
            {
                "database.host": "192.0.2.55",
                "database.port": 3306,
                "database.user": "prod_user",
                "database.password": "not-a-real-password",
                "enable_python_native_blobs": True,
            }
        )
    )
    return home


@pytest.fixture
def run_probe(tmp_path, fake_home):
    """Run ``python -c code`` in a clean environment and return a :class:`Probe`.

    ``load``: ``"sitecustomize"`` puts the guards directory on ``PYTHONPATH`` (the
    harness route), ``"import"`` puts only the repository root there (the code must
    import ``rust_acquisition.oracle.guards`` itself), ``"none"`` is unguarded.
    """
    counter = {"n": 0}

    def _run(code: str, *, load: str = "sitecustomize", env: dict | None = None, timeout: float = 300):
        counter["n"] += 1
        log_path = tmp_path / f"guard-{counter['n']}.jsonl"
        child = {k: v for k, v in os.environ.items() if k not in _SCRUB}
        child["HOME"] = str(fake_home)
        child["MCT_GUARD_HOME"] = str(tmp_path / "guard-home")
        child["MCT_GUARD_LOG"] = str(log_path)
        if load == "sitecustomize":
            child["PYTHONPATH"] = os.pathsep.join([str(GUARDS_DIR), str(REPO_ROOT)])
        elif load == "import":
            child["PYTHONPATH"] = str(REPO_ROOT)
        elif load != "none":
            raise ValueError(load)
        if env:
            child.update(env)
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(tmp_path),
            env=child,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return Probe(proc, log_path)

    return _run
