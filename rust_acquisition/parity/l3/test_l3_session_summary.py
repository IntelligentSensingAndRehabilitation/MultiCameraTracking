"""L3 port of ``tests/acquisition/test_session_summary.py`` (Appendix F.2: ported;
hooks: recorder, state; on Rust the bridge's real ``json_parser`` runs on the same
synthetic sidecars).  Same four functions, same assertions."""

from __future__ import annotations

import json

CAMERA_IDS = ["CAM_A", "CAM_B", "CAM_C"]
BASE_TIMESTAMP_NS = 1_000_000_000_000
FRAME_PERIOD_NS = 34_400_000  # ~29 fps


def _make_trial_data(n_frames: int = 30) -> dict:
    """Build a single-trial JSON sidecar matching the schema json_parser expects."""
    n_cams = len(CAMERA_IDS)
    timestamps = []
    frame_ids = []
    for i in range(n_frames):
        timestamps.append([BASE_TIMESTAMP_NS + i * FRAME_PERIOD_NS + c * 100 for c in range(n_cams)])
        frame_ids.append([1000 + i for _ in range(n_cams)])
    return {
        "serials": list(CAMERA_IDS),
        "timestamps": timestamps,
        "frame_id": frame_ids,
        "real_times": [[0.0] * n_cams] * n_frames,
        "exposure_times": [15000] * n_cams,
        "frame_rates_requested": [30] * n_cams,
        "frame_rates_binning": [30] * n_cams,
        "camera_config_hash": "deadbeef",
        "camera_info": {c: {} for c in CAMERA_IDS},
        "meta_info": {},
        "system_info": {},
    }


def scenario(twin, session: dict | None, extra_files: list | None = None) -> dict:
    """Three trial sidecars named ``{root}_{YYYYMMDD}_{HHMMSS}.json`` under
    ``participant_1/20260422`` and the original minimal recorder stub."""
    files = [{"path": f"participant_1/20260422/trial_20260422_12000{i}.json",
              "text": json.dumps(_make_trial_data(n_frames=30))} for i in range(3)]
    return {
        "recorder": {"initial": {"camera_config": {"camera-info": {}}, "cams": []}},
        "files": files + (extra_files or []),
        "steps": [
            {"control": {"state": {"current_session": session, "health_cache_clear": True}}},
            {"http": "GET /api/v1/health/session_summary", "id": "r"},
        ],
    }


def participant_1(twin) -> dict:
    return {"participant_name": "participant_1", "session_date": "2026-04-22",
            "recording_path": str(twin.workdir / "participant_1" / "20260422")}


def test_session_summary_endpoint_returns_insights_list(twin) -> None:
    r = twin.run(scenario(twin, participant_1(twin)), real_bridge=True)["r"]
    assert r.status_code == 200
    body = r.json()
    assert body["n_trials"] == 3
    assert "insights" in body
    assert "recommendations" in body
    assert "trial_findings" in body
    assert isinstance(body["insights"], list)
    assert isinstance(body["recommendations"], list)
    assert isinstance(body["trial_findings"], list)


def test_session_summary_includes_session_header(twin) -> None:
    """The summary carries a one-line session-scope header so the operator
    can tell which participant / date / trial range is being shown.
    """
    r = twin.run(scenario(twin, participant_1(twin)), real_bridge=True)["r"]
    assert r.status_code == 200
    header = r.json()["session_header"]
    assert "participant_1" in header
    assert "2026-04-22" in header
    assert "3 trials" in header
    # The three trial sidecars are named ..._120000 / _120001 / _120002.
    assert "12:00:00" in header
    assert "12:00:02" in header


def test_session_summary_returns_404_without_session(twin) -> None:
    r = twin.run(scenario(twin, None), real_bridge=True)["r"]
    assert r.status_code == 404


def test_session_summary_returns_empty_when_no_trials_yet(twin) -> None:
    """A session that's been created but hasn't recorded yet returns an empty
    summary instead of crashing — this is the common case right after the
    operator sets a participant ID.
    """
    session = {"participant_name": "participant_2", "session_date": "2026-04-30",
               "recording_path": str(twin.workdir / "participant_2" / "20260430")}
    r = twin.run(scenario(twin, session, [{"path": "participant_2/20260430", "mkdir": True}]),
                 real_bridge=True)["r"]
    assert r.status_code == 200
    body = r.json()
    assert body["n_trials"] == 0
    assert body["insights"] == []
    assert body["recommendations"] == []
    assert body["trial_findings"] == []
    assert "no trials yet" in body["session_header"]
    assert "participant_2" in body["session_header"]
