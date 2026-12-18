"""Run a calibration requested from the acquisition GUI in a child process.

The calibration runs in its own Python process so that its imports (JAX, aniposelib) and its
CPU-bound Python code stay out of the acquisition API process. The outcome is recorded in a
result file next to the calibration videos, so it survives a closed browser tab or an API
restart.

Result file states:

- ``running``: written by the API just before the child starts.
- ``inserted``: the child inserted the ``Calibration`` row.
- ``rejected``: the calibration finished, but its reprojection error is above
  ``MAX_REPROJECTION_ERROR``, so nothing was inserted.
- ``failed``: the child raised, or exited without writing a final state.

A file that says ``running`` for a calibration this API process is not running is reported as
``interrupted``: the API restarted while that child was running, and the child died with it.

Run as a module, this file is the child's entry point::

    python -m multi_camera.backend.calibration_job --vid-base /data/.../calibration_20261218_101500 --board charuco
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
import threading
import traceback

# Not ".json": json_parser.load_session reads every *.json file in a session folder as
# recording metadata, and fails on names that do not end in _YYYYMMDD_HHMMSS.
RESULT_SUFFIX = ".calibration_result"

BOARDS = {
    "charuco": {
        "charuco": "charuco",
        "checkerboard_size": 109.0,
        "checkerboard_dim": (5, 7),
    },
    "checkerboard": {
        "charuco": "checkerboard",
        "checkerboard_size": 110.0,
        "checkerboard_dim": (4, 6),
    },
}

# vid_base -> child process, for calibrations started by this API process. Held only in
# memory on purpose: after an API restart it is empty, which is how a "running" result file
# left behind by the restart is recognized as interrupted.
_running: dict[str, subprocess.Popen] = {}
_lock = threading.Lock()


class CalibrationRefused(Exception):
    """The calibration cannot be started for this recording."""


def result_path(vid_base: str) -> str:
    return vid_base + RESULT_SUFFIX


def write_result(vid_base: str, status: str, **fields) -> None:
    """Replace the result file atomically, so a reader never sees a partial write."""
    record = {
        "status": status,
        "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        **fields,
    }
    path = result_path(vid_base)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(record, f, indent=2)
    os.replace(tmp_path, path)


def _read_record(vid_base: str) -> dict:
    with open(result_path(vid_base)) as f:
        return json.load(f)


def read_status(vid_base: str) -> dict:
    with _lock:
        if not os.path.exists(result_path(vid_base)):
            return {"status": "not_run"}
        record = _read_record(vid_base)
        if record["status"] == "running" and vid_base not in _running:
            record["status"] = "interrupted"
    return record


def pushed_calibration_key(vid_base: str) -> dict:
    """Return the ``MultiCameraCalibration`` key for this calibration recording.

    Raises ``CalibrationRefused`` if the recording has not been pushed to DataJoint, or if it
    already has a ``Calibration`` row.
    """
    from multi_camera.datajoint.calibrate_cameras import Calibration
    from multi_camera.datajoint.multi_camera_dj import MultiCameraCalibration

    basename = os.path.basename(vid_base)
    keys = (MultiCameraCalibration & {"video_base_filename": basename}).fetch("KEY")
    if not keys:
        raise CalibrationRefused(
            f"{basename} has not been pushed to DataJoint. Push the session, with this "
            "recording's Should Process switch on, before calibrating."
        )
    if len(keys) > 1:
        raise CalibrationRefused(
            f"{basename} matches {len(keys)} MultiCameraCalibration rows: {keys}"
        )
    if Calibration & keys[0]:
        raise CalibrationRefused(f"{basename} already has a Calibration row: {keys[0]}")
    return keys[0]


def start_calibration(vid_base: str, board: str) -> None:
    """Start the child process for one calibration and return without waiting for it."""
    if board not in BOARDS:
        raise ValueError(f"Unknown board {board!r}; expected one of {sorted(BOARDS)}")

    with _lock:
        if vid_base in _running:
            raise CalibrationRefused(
                f"{os.path.basename(vid_base)} is already calibrating"
            )
        write_result(
            vid_base,
            "running",
            board=board,
            started_at=datetime.datetime.now().isoformat(timespec="seconds"),
        )
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "multi_camera.backend.calibration_job",
                "--vid-base",
                vid_base,
                "--board",
                board,
            ]
        )
        _running[vid_base] = proc

    threading.Thread(
        target=watch_child,
        args=(vid_base, proc),
        name=f"calibration-watch-{os.path.basename(vid_base)}",
        daemon=True,
    ).start()


def watch_child(vid_base: str, proc: subprocess.Popen) -> None:
    """Wait for the child to exit, and record a failure if it died without a final state."""
    returncode = proc.wait()
    with _lock:
        record = _read_record(vid_base)
        if record["status"] == "running":
            write_result(
                vid_base,
                "failed",
                board=record["board"],
                started_at=record["started_at"],
                error=f"Calibration process exited with code {returncode} without a result",
            )
        _running.pop(vid_base, None)


def run_child(vid_base: str, board: str) -> int:
    """Run one calibration, write its final state, and return the process exit code."""
    from multi_camera.analysis import calibration

    common = {"board": board, "started_at": _read_record(vid_base)["started_at"]}
    try:
        cal_key, reprojection_error = calibration.run_calibration_and_insert(
            vid_base, plot=False, **BOARDS[board]
        )
    except calibration.HighReprojectionError as e:
        write_result(
            vid_base,
            "rejected",
            reprojection_error=e.reprojection_error,
            max_reprojection_error=calibration.MAX_REPROJECTION_ERROR,
            **common,
        )
        return 0
    except Exception as e:
        write_result(
            vid_base,
            "failed",
            error=f"{type(e).__name__}: {e}"[:2000],
            traceback=traceback.format_exc(),
            **common,
        )
        return 1

    write_result(
        vid_base,
        "inserted",
        reprojection_error=reprojection_error,
        cal_timestamp=str(cal_key["cal_timestamp"]),
        camera_config_hash=cal_key["camera_config_hash"],
        **common,
    )
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--vid-base", required=True)
    parser.add_argument("--board", required=True, choices=sorted(BOARDS))
    args = parser.parse_args()
    sys.exit(run_child(args.vid_base, args.board))
