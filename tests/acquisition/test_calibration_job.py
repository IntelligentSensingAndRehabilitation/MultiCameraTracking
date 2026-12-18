"""Tests for running GUI calibrations in a child process (multi_camera.backend.calibration_job).

These import the real calibration modules, so a renamed function or a changed signature
fails here. Importing ``calibrate_cameras`` declares its DataJoint schema, which needs a
DataJoint connection; the module is skipped without one. Nothing is inserted: every test
either fails before the insert or replaces the insert.
"""

from __future__ import annotations

import subprocess
import sys
import time
from unittest import mock

import pytest

try:
    import multi_camera.datajoint.calibrate_cameras as calibrate_cameras
    from multi_camera.analysis import calibration
except Exception as exc:  # pragma: no cover
    pytest.skip(f"Calibration modules not importable: {exc}", allow_module_level=True)

from multi_camera.backend import calibration_job

CAL_KEY = {"cal_timestamp": "2026-12-18 10:15:00", "camera_config_hash": "abc123"}


@pytest.fixture
def vid_base(tmp_path):
    return str(tmp_path / "calibration_20261218_101500")


@pytest.fixture
def started(vid_base):
    """A result file as start_calibration leaves it, just before the child runs."""
    calibration_job.write_result(
        vid_base, "running", board="charuco", started_at="2026-12-18T10:15:05"
    )
    return vid_base


@pytest.fixture
def no_inserts(monkeypatch):
    """Fail the test instead of writing to DataJoint if a code path reaches the insert."""

    def refuse(*args, **kwargs):
        raise AssertionError("test reached a DataJoint insert")

    monkeypatch.setattr(calibrate_cameras.Calibration, "insert1", refuse)
    monkeypatch.setattr(calibration, "insert_calibration_videos", refuse)


def _autospec(monkeypatch, module, name, **kwargs):
    fake = mock.create_autospec(getattr(module, name), **kwargs)
    monkeypatch.setattr(module, name, fake)
    return fake


def test_high_reprojection_error_is_rejected_without_insert(
    monkeypatch, started, no_inserts
):
    apl = _autospec(
        monkeypatch,
        calibration,
        "run_calibration_APL",
        return_value=({"reprojection_error": 0.45}, None),
    )

    assert calibration_job.run_child(started, "charuco") == 0

    apl.assert_called_once_with(
        started,
        plot=False,
        charuco="charuco",
        checkerboard_size=109.0,
        checkerboard_dim=(5, 7),
    )
    record = calibration_job.read_status(started)
    assert record["status"] == "rejected"
    assert record["reprojection_error"] == pytest.approx(0.45)
    assert record["max_reprojection_error"] == calibration.MAX_REPROJECTION_ERROR
    assert record["started_at"] == "2026-12-18T10:15:05"


def test_checkerboard_board_reaches_calibration(monkeypatch, started, no_inserts):
    apl = _autospec(
        monkeypatch,
        calibration,
        "run_calibration_APL",
        return_value=({"reprojection_error": 0.45}, None),
    )

    calibration_job.run_child(started, "checkerboard")

    apl.assert_called_once_with(
        started,
        plot=False,
        charuco="checkerboard",
        checkerboard_size=110.0,
        checkerboard_dim=(4, 6),
    )


def test_calibration_exception_is_recorded_as_failed(monkeypatch, started, no_inserts):
    _autospec(
        monkeypatch,
        calibration,
        "run_calibration_APL",
        side_effect=FileNotFoundError("no calibration videos"),
    )

    assert calibration_job.run_child(started, "charuco") == 1

    record = calibration_job.read_status(started)
    assert record["status"] == "failed"
    assert record["error"] == "FileNotFoundError: no calibration videos"
    assert "FileNotFoundError" in record["traceback"]


def test_inserted_calibration_records_key_and_error(monkeypatch, started):
    _autospec(
        monkeypatch,
        calibration,
        "run_calibration_and_insert",
        return_value=(CAL_KEY, 0.12),
    )

    assert calibration_job.run_child(started, "charuco") == 0

    record = calibration_job.read_status(started)
    assert record["status"] == "inserted"
    assert record["reprojection_error"] == pytest.approx(0.12)
    assert record["cal_timestamp"] == CAL_KEY["cal_timestamp"]
    assert record["camera_config_hash"] == CAL_KEY["camera_config_hash"]


def test_child_exit_without_result_is_recorded_as_failed(started):
    proc = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(3)"])
    calibration_job._running[started] = proc

    calibration_job.watch_child(started, proc)

    record = calibration_job.read_status(started)
    assert record["status"] == "failed"
    assert "exited with code 3" in record["error"]
    assert started not in calibration_job._running


def test_running_record_without_a_child_reads_as_interrupted(started):
    assert calibration_job.read_status(started)["status"] == "interrupted"


def test_missing_result_file_reads_as_not_run(vid_base):
    assert calibration_job.read_status(vid_base) == {"status": "not_run"}


def test_second_start_for_the_same_recording_is_refused(monkeypatch, started):
    monkeypatch.setitem(
        calibration_job._running, started, mock.Mock(spec=subprocess.Popen)
    )

    with pytest.raises(calibration_job.CalibrationRefused):
        calibration_job.start_calibration(started, "charuco")


def test_child_process_runs_and_exits_end_to_end(vid_base):
    """Start a real child on a folder with no videos: it must fail, record it, and exit."""
    calibration_job.start_calibration(vid_base, "charuco")

    # The watcher leaves the registry only after the child has exited and been reaped.
    deadline = time.monotonic() + 300
    while vid_base in calibration_job._running:
        assert time.monotonic() < deadline, "calibration child did not exit"
        time.sleep(1)

    record = calibration_job.read_status(vid_base)
    assert record["status"] == "failed"
    assert record["error"].startswith("FileNotFoundError: No videos matching")
    assert record["board"] == "charuco"
