"""L3 port of ``tests/acquisition/test_restart_acquisition.py`` (Appendix F.2: ported;
hooks: recorder, state, calls).  Same nine functions, same assertions."""

from __future__ import annotations

SAVED_CONFIG = "/configs/test.yaml"


def scenario(steps: list, *, config_file=SAVED_CONFIG, known_serials=(), excluded=(), recording=False) -> dict:
    """The original ``StubRecorder``: ``reset()`` logs and clears ``config_file``,
    ``configure_cameras`` logs and stores it, ``restore_camera_defaults`` raises
    ``ValueError`` for a serial outside ``known_serials``; the status is Idle."""
    pre = [{"control": {"state": {"recording_status": "Recording"}}}] if recording else []
    return {
        "recorder": {
            "initial": {"config_file": config_file, "camera_config": {"camera-info": {}},
                        "cams": [{"serial": s} for s in known_serials],
                        "excluded_serials": list(excluded), "status": "Idle"},
            "methods": {"reset": [], "restore_camera_defaults": [], "close": [],
                        "configure_cameras": [{"set": {"config_file": "$config_file"}}]},
        },
        "steps": pre + steps,
    }


def test_restart_when_idle_resets_then_reconfigures(twin) -> None:
    run = twin.run(scenario([{"http": "POST /api/v1/restart_acquisition", "id": "r"}]))
    r = run["r"]
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "success"
    assert body["config"] == SAVED_CONFIG
    # reset() ran first, then configure_cameras with the saved path.
    assert run.calls[0] == "reset"
    assert run.calls[1] == ("configure_cameras", SAVED_CONFIG)


def test_restart_returns_409_while_recording(twin) -> None:
    run = twin.run(scenario([{"http": "POST /api/v1/restart_acquisition", "id": "r"}], recording=True))
    assert run["r"].status_code == 409
    assert run.calls == []


def test_restore_defaults_runs_then_reinits(twin) -> None:
    run = twin.run(scenario([{"http": "POST /api/v1/cameras/23280538/restore_defaults", "id": "r"}],
                            known_serials=["23280538", "20150962"]))
    r = run["r"]
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "success"
    assert body["serial"] == "23280538"
    # Order: per-camera restore first, then full reset, then reconfigure.
    assert run.calls == [
        ("restore_camera_defaults", "23280538"),
        "reset",
        ("configure_cameras", SAVED_CONFIG),
    ]


def test_restore_defaults_returns_404_for_unknown_serial(twin) -> None:
    run = twin.run(scenario([{"http": "POST /api/v1/cameras/99999999/restore_defaults", "id": "r"}],
                            known_serials=["20150962"]))
    assert run["r"].status_code == 404
    # No reset/reconfigure when the target serial isn't recognized.
    assert "reset" not in run.calls


def test_restore_defaults_returns_409_while_recording(twin) -> None:
    run = twin.run(scenario([{"http": "POST /api/v1/cameras/23280538/restore_defaults", "id": "r"}],
                            known_serials=["23280538"], recording=True))
    assert run["r"].status_code == 409
    assert run.calls == []


def test_exclude_camera_sets_then_reconfigures(twin) -> None:
    run = twin.run(scenario([{"http": "POST /api/v1/cameras/23280538/exclude", "id": "r"}]))
    r = run["r"]
    assert r.status_code == 200
    body = r.json()
    assert body["excluded"] is True
    assert body["excluded_serials"] == ["23280538"]
    # Order: set the exclusion, then reset, then configure_cameras.
    assert run.calls == [
        ("set_excluded_serials", ["23280538"]),
        "reset",
        ("configure_cameras", SAVED_CONFIG),
    ]


def test_include_camera_clears_exclusion(twin) -> None:
    run = twin.run(scenario([{"http": "POST /api/v1/cameras/23280538/include", "id": "r"}],
                            excluded=["23280538", "20150962"]))
    r = run["r"]
    assert r.status_code == 200
    body = r.json()
    assert body["excluded"] is False
    assert body["excluded_serials"] == ["20150962"]


def test_exclude_returns_409_while_recording(twin) -> None:
    run = twin.run(scenario([{"http": "POST /api/v1/cameras/23280538/exclude", "id": "r"}], recording=True))
    assert run["r"].status_code == 409
    assert run.calls == []


def test_restart_without_saved_config_skips_configure(twin) -> None:
    """If the recorder has no config_file (e.g. never configured), restart
    still tears down PySpin but skips the configure call."""
    run = twin.run(scenario([{"http": "POST /api/v1/restart_acquisition", "id": "r"}], config_file=None))
    assert run["r"].status_code == 200
    assert run.calls == ["reset"]
