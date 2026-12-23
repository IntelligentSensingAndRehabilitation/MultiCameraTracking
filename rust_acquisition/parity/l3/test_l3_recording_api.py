"""L3 port of ``tests/acquisition/test_recording_api.py`` (Appendix F.2: ported; hooks:
recorder, sync_dj, db, bridge).  Same seven functions, same assertions; the direct
``db_session`` assertions are ``sqlite3`` reads of the per-test database file.

The database is the one the original ``db_session`` fixture builds, made with the real
``recording_db.add_recording`` (and ``store_fin``) and placed at ``data/recordings.db``
before the first request."""

from __future__ import annotations

import json

import pytest

import harness

SESSION_DATE = "2026-07-16"
TIMESTAMP = "2026-07-16T14:30:52"  # datetime(2026, 7, 16, 14, 30, 52).isoformat()
FILENAME = "rec/P001_10mwt_20260716_143052"


@pytest.fixture(scope="module")
def seeds(tmp_path_factory) -> dict:
    tmp = tmp_path_factory.mktemp("l3-seed")
    return {False: harness.seeded_db_b64(tmp, with_fin=False), True: harness.seeded_db_b64(tmp, with_fin=True)}


def scenario(seeds: dict, steps: list, *, with_fin: bool = False, **extra) -> dict:
    return {
        "recorder": {"initial": {"camera_config": {"camera-info": {}}, "cams": []}},
        "files": [{"path": "data/recordings.db", "bytes_b64": seeds[with_fin]}],
        "steps": [{"control": {"state": {"current_session": {
            "participant_name": "P001", "session_date": SESSION_DATE, "recording_path": "rec"}}}}] + steps,
        **extra,
    }


def test_prior_recordings_returns_metadata_container_and_duration(twin, seeds):
    r = twin.run(scenario(seeds, [{"http": "GET /api/v1/prior_recordings", "id": "r"}]))["r"]
    assert r.status_code == 200
    (entry,) = r.json()

    assert entry["filename"] == FILENAME
    assert entry["metadata"]["comment"] == "Baseline"
    assert entry["metadata"]["10mwt_time"] is None  # wire key is the alias
    assert entry["duration"] == 14.2
    assert "comment" not in entry  # flat field is gone from the wire shape


def test_update_recording_round_trips_whole_container(twin, seeds):
    payload = {
        "participant": "P001",
        "filename": FILENAME,
        "recording_timestamp": TIMESTAMP,
        "metadata": {"comment": "Edited", "10mwt_time": 12.34, "custom": "kept"},
        "config_file": "config.yaml",
        "should_process": False,
        "timestamp_spread": 0.003,
    }
    run = twin.run(scenario(seeds, [
        {"http": "POST /api/v1/update_recording", "json": payload, "id": "update"},
        {"http": "GET /api/v1/prior_recordings", "id": "list"},
    ]))
    assert run["update"].status_code == 200

    (row,) = run.rows("recordings")
    assert json.loads(row["recording_metadata"]) == {
        "comment": "Edited",
        "10mwt_time": 12.34,
        "custom": "kept",
    }
    assert bool(row["should_process"]) is False
    assert row["duration"] == 14.2  # server-computed; update must not touch it

    (entry,) = run["list"].json()
    assert entry["metadata"]["10mwt_time"] == 12.34
    assert entry["metadata"]["custom"] == "kept"


def test_update_recording_unknown_filename_returns_404(twin, seeds):
    payload = {
        "participant": "P001",
        "filename": "rec/does_not_exist",
        "recording_timestamp": TIMESTAMP,
        "metadata": {"comment": "x"},
        "config_file": "",
        "should_process": True,
        "timestamp_spread": 0.0,
    }
    r = twin.run(scenario(seeds, [{"http": "POST /api/v1/update_recording", "json": payload, "id": "r"}]))["r"]
    assert r.status_code == 404


def test_calibrate_accepts_container_body(twin, seeds):
    payload = {
        "participant": "P001",
        "filename": FILENAME,
        "recording_timestamp": TIMESTAMP,
        "metadata": {"comment": "charuco"},
        "config_file": "config.yaml",
        "should_process": True,
        "timestamp_spread": 0.003,
    }
    # ``run_calibration`` is a stub, as in the original; on Rust the bridge hook answers
    # with the body the Python handler returns (the generator checks that declaration).
    r = twin.run(scenario(
        seeds, [{"http": "POST /api/v1/calibrate?charuco_flag=True", "json": payload, "id": "r"}],
        dj={"mode": "stubbed", "calibrate": {"import_delay": 0, "delay": 0}},
        bridge={"proxied": {"r": {"status": 200, "content_type": "application/json", "body": "{}"}}},
    ))["r"]
    assert r.status_code == 200


# --- GET /participant_by_fin (#51) ------------------------------------------


def test_participant_by_fin_returns_most_recent_match(twin, seeds):
    r = twin.run(scenario(seeds, [{"http": "GET /api/v1/participant_by_fin?fin=+12345+", "id": "r"}],
                          with_fin=True))["r"]
    assert r.status_code == 200
    assert r.json() == {"participant_name": "P001", "session_date": "2026-07-16"}


def test_participant_by_fin_unseen_returns_404(twin, seeds):
    r = twin.run(scenario(seeds, [{"http": "GET /api/v1/participant_by_fin?fin=99999", "id": "r"}]))["r"]
    assert r.status_code == 404


def test_participant_by_fin_rejects_empty_and_overlong(twin, seeds):
    run = twin.run(scenario(seeds, [
        {"http": "GET /api/v1/participant_by_fin?fin=+++", "id": "blank"},
        {"http": "GET /api/v1/participant_by_fin?fin=" + "x" * 21, "id": "long"},
        {"http": "GET /api/v1/participant_by_fin", "id": "absent"},
    ]))
    assert run["blank"].status_code == 422
    assert run["long"].status_code == 422
    assert run["absent"].status_code == 422
