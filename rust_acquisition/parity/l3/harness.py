"""L3 twin fixture (plan section 8 "L3", Appendix F; WP47).

The HTTP-level assertions of the existing endpoint tests in ``tests/acquisition`` run
against ``backend in {python, rust}``.  A ported test states its setup as a stub
scenario (the format of ``fixtures/stub_scenarios``, written to a scratch directory),
which is the one description both backends understand:

=====================================  ================================================
original test (in-process)             here
=====================================  ================================================
``monkeypatch`` of ``FlirRecorder``    ``recorder:`` -> Python ``StubRecorder`` /
                                       ``POST /__test/recorder``
``synchronize_to_datajoint`` no-op     ``sync_dj: noop`` / ``POST /__test/sync_dj``
``dependency_overrides[db]``           a seeded ``data/recordings.db`` /
                                       ``POST /__test/db``
direct ``state`` edits                 ``control: {state: ...}`` / ``POST /__test/state``
``run_health_check`` fakes, TTL sleep  ``health:``, ``control: {clock_advance_s}`` /
                                       ``POST /__test/health``, ``POST /__test/clock``
DataJoint call stubs                   ``dj:`` / ``POST /__test/bridge``
assertions on ``stub.calls``           the recorder call log / ``GET /__test/calls``
``db_session`` assertions              ``sqlite3`` reads of the per-test database file
``TestClient`` requests                real HTTP requests to a live server
=====================================  ================================================

* ``python``: the unmodified ``multi_camera.backend.fastapi`` app under uvicorn on an
  ephemeral loopback port (the oracle's child mode, WP09 guards on).
* ``rust``: ``mct-acq`` built with ``--features test-control`` on port 8001
  (``MCT_ACQ_BIN``), driven through the Appendix F hooks by ``twin/rust_side.py``.

The assertions are those of the original test functions; no golden is involved.
"""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from twin import runner  # noqa: E402

BACKENDS = ("python", "rust")
WORKDIR_NAME = {"python": "py-work", "rust": "rs-work"}


class Response:
    """One recorded HTTP exchange, with the part of ``requests.Response`` the tests use."""

    def __init__(self, event: dict):
        self.event = event
        self.status_code = event["response"].get("status")
        self.text = event["response"].get("body", "")

    def json(self):
        return json.loads(self.text)

    def __repr__(self) -> str:
        return f"<{self.event['request']['method']} {self.event['request']['target']} -> {self.status_code} {self.text[:300]!r}>"


class Run:
    """What one scenario produced on one backend."""

    def __init__(self, backend: str, transcript: dict):
        self.backend = backend
        self.transcript = transcript
        self.responses = [Response(e) for e in transcript["events"] if e["kind"] == "http"]
        self._by_id = {r.event["id"]: r for r in self.responses if "id" in r.event}

    def __getitem__(self, step_id: str) -> Response:
        return self._by_id[step_id]

    @property
    def calls(self) -> list:
        """The recorder call log as the original stubs kept it: ``"reset"`` for a call
        without arguments, else ``(method, argument)`` with the single argument."""
        out = []
        for call in self.transcript["final"]["recorder_calls"]:
            args = list(call["args"].values())
            out.append(call["method"] if not args else (call["method"], args[0] if len(args) == 1 else call["args"]))
        return out

    def rows(self, table: str) -> list[dict]:
        """The rows of ``table`` in the per-test SQLite file at the end of the run."""
        db = self.transcript["final"]["db"]
        assert db.get("exists"), "the server left no data/recordings.db"
        return [{col: value for col, (_type, value) in row.items()} for row in db["tables"][table]]


class Twin:
    """The fixture value: runs scenarios on one backend."""

    def __init__(self, backend: str, tmp: Path, binary: Path | None):
        self.backend = backend
        self.tmp = tmp
        self.binary = binary
        self.n = 0

    @property
    def workdir(self) -> Path:
        """The working directory the *next* run's server will have (for absolute paths)."""
        return self.tmp / f"run{self.n}" / WORKDIR_NAME[self.backend]

    def run(self, scenario: dict, real_bridge: bool = False) -> Run:
        """Run ``scenario`` (a stub-scenario mapping without ``schema``/``id``).

        ``real_bridge``: on Rust the bridge-served routes reach the real
        ``dj_bridge.py`` (its ``json_parser``) instead of scripted answers.
        """
        top = self.tmp / f"run{self.n}"
        self.n += 1
        sdir = top / "scenario"
        sdir.mkdir(parents=True)
        shutil.copy(runner.SCENARIO_DIR / "_lib.yaml", sdir / "_lib.yaml")
        path = sdir / "l3.yaml"
        path.write_text(yaml.safe_dump({"schema": 1, "id": "l3", **scenario}, sort_keys=False,
                                       allow_unicode=True), encoding="utf-8")
        if self.backend == "python":
            transcript, error = runner.run_python(path, top)
            # Exit 3 is the generator noting that a bridge-served body was not declared
            # for the Rust stub; with the real bridge on the Rust side nothing is declared.
            if error.startswith("exit 3") and real_bridge:
                error = ""
        else:
            transcript, error = runner.run_rust(path, top, self.binary, real_bridge=real_bridge)
        assert transcript is not None, f"{self.backend}: no transcript: {error}"
        assert not transcript.get("driver_error"), f"{self.backend}: {transcript['driver_error']}"
        assert not error, f"{self.backend}: {error}"
        return Run(self.backend, transcript)


SEED_DB = r"""
import rust_acquisition.oracle.guards  # noqa: F401  (WP09: before multi_camera)
import datetime, sys
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from multi_camera.backend.recording_db import Base, add_recording, store_fin

SESSION_DATE = datetime.date(2026, 7, 16)
engine = create_engine(f"sqlite:///{sys.argv[1]}")
Base.metadata.create_all(bind=engine)
session = sessionmaker(autocommit=False, autoflush=False, bind=engine)()
add_recording(session, participant_name="P001", session_date=SESSION_DATE, session_path="rec",
              filename="rec/P001_10mwt_20260716_143052",
              recording_timestamp=datetime.datetime(2026, 7, 16, 14, 30, 52),
              config_file="config.yaml", comment="Baseline", timestamp_spread=0.003, duration=14.2)
if sys.argv[2] == "fin":
    store_fin(session, "P001", SESSION_DATE, "rec", fin="12345")
session.close()
engine.dispose()
"""


def seeded_db_b64(tmp: Path, with_fin: bool = False) -> str:
    """The database of ``test_recording_api.py``'s ``db_session`` fixture, made with the
    real ``recording_db`` functions (``add_recording``, and ``store_fin`` on request)."""
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / ("seed_fin.db" if with_fin else "seed.db")
    proc = subprocess.run([sys.executable, "-c", SEED_DB, str(path), "fin" if with_fin else "plain"],
                          env=runner.guard_env(tmp / "guard-seed.jsonl"), cwd=tmp,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0 and path.is_file(), proc.stderr[-2000:]
    return base64.b64encode(path.read_bytes()).decode()
