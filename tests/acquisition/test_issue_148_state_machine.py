"""Regression tests for capture-system#148: 409s and Start Recording no-ops
caused by recording_status getting stranded in a busy state.

(a) a missing or broken YAML is rejected before set_status("Configuring")
(b) configure / reset / acquisition / preview failures roll back to a non-busy state
(c) every 409 from preview() and new_trial() is logged with the state behind it
(d) /api/v1/ws pushes the current status on connect
(e) one POST /stop route, which clears a busy state no operation owns
(f) a dropped or stalled camera cannot wedge an acquisition in "Recording"

PySpin is stubbed (conftest); nothing here opens a camera.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from typing import Any
from unittest import mock

import pytest


def _import_backend():
    real_listdir = os.listdir

    def safe_listdir(path):
        if str(path).startswith("/configs"):
            return []
        return real_listdir(path)

    os.makedirs("data", exist_ok=True)
    with mock.patch("os.listdir", side_effect=safe_listdir):
        from fastapi.testclient import TestClient as _TestClient

        from multi_camera.backend import fastapi as _backend
    return _TestClient, _backend


try:
    TestClient, backend = _import_backend()
    from multi_camera.acquisition import flir_recording_api as fra
except Exception as exc:  # noqa: BLE001  # pragma: no cover
    pytest.skip(f"Backend not importable: {exc}", allow_module_level=True)


VALID_YAML = """\
acquisition-type: max-frame
acquisition-settings:
  exposure_time: 15000
  frame_rate: 30
  video_segment_len: 1000
  chunk_data: []
gpio-settings: {line0: 'Off', line1: 'Off', line2: 'Off', line3: 'Off'}
camera-info:
  '11111111': {lens_info: test}
"""


class _Capture(logging.Handler):
    """The acquisition logger does not propagate, so caplog cannot see it."""

    def __init__(self):
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record):
        self.records.append(record)

    def messages(self, level=logging.WARNING) -> list[str]:
        return [r.getMessage() for r in self.records if r.levelno >= level]


@pytest.fixture
def acq_log():
    handler = _Capture()
    backend.acquisition_logger.addHandler(handler)
    yield handler
    backend.acquisition_logger.removeHandler(handler)


def _bare_recorder(**attrs) -> fra.FlirRecorder:
    """A FlirRecorder without __init__ (no PySpin), with a recording set_status."""
    rec = fra.FlirRecorder.__new__(fra.FlirRecorder)
    rec._ops_lock = threading.Lock()
    rec._ops_active = 0
    rec._camera_dropped_events = []
    rec.statuses = []
    rec.status = "Idle"
    rec.status_callback = None
    rec.preview_callback = None
    rec.cams = []
    rec.config_file = None
    rec.camera_config = None
    rec.excluded_serials = set()
    rec.stop_recording = threading.Event()
    rec.stop_frame_set = threading.Event()

    def set_status(status):
        rec.status = status
        rec.statuses.append(status)

    rec.set_status = set_status
    for k, v in attrs.items():
        setattr(rec, k, v)
    return rec


# --------------------------------------------------------------------------
# (a) validate the config before "Configuring"
# --------------------------------------------------------------------------


class TestLoadCameraConfig:
    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="not found"):
            fra.load_camera_config(str(tmp_path / "local_1080p30.yaml"))

    def test_invalid_yaml(self, tmp_path):
        p = tmp_path / "bad.yaml"
        p.write_text("camera-info: [unclosed\n")
        with pytest.raises(ValueError, match="not valid YAML"):
            fra.load_camera_config(str(p))

    def test_not_a_mapping(self, tmp_path):
        p = tmp_path / "list.yaml"
        p.write_text("- a\n- b\n")
        with pytest.raises(ValueError, match="mapping"):
            fra.load_camera_config(str(p))

    def test_missing_keys(self, tmp_path):
        p = tmp_path / "partial.yaml"
        p.write_text("camera-info: {'1': {}}\nacquisition-settings: {frame_rate: 30}\n")
        with pytest.raises(ValueError) as e:
            fra.load_camera_config(str(p))
        assert "gpio-settings" in str(e.value)
        assert "acquisition-settings.exposure_time" in str(e.value)
        assert "acquisition-settings.chunk_data" in str(e.value)

    def test_no_cameras(self, tmp_path):
        p = tmp_path / "empty.yaml"
        p.write_text(VALID_YAML.split("camera-info:")[0] + "camera-info: {}\n")
        with pytest.raises(ValueError, match="no cameras"):
            fra.load_camera_config(str(p))

    def test_valid(self, tmp_path):
        p = tmp_path / "ok.yaml"
        p.write_text(VALID_YAML)
        config = fra.load_camera_config(str(p))
        assert list(config["camera-info"]) == ["11111111"]

    def test_every_shipped_test_config_is_valid(self):
        here = os.path.join(os.path.dirname(__file__), "test_configs")
        for name in sorted(os.listdir(here)):
            if name.endswith(".yaml"):
                fra.load_camera_config(os.path.join(here, name))


class TestConfigureRejectsBadYamlWithoutStatusChange:
    def test_missing_yaml_keeps_status_and_previous_config(self, tmp_path):
        rec = _bare_recorder(
            status="Idle",
            config_file="/configs/good.yaml",
            cams=["cam"],
            system=mock.MagicMock(),
        )
        with pytest.raises(FileNotFoundError):
            asyncio.run(rec.configure_cameras(str(tmp_path / "local_1080p30.yaml")))
        assert rec.statuses == [], "no status change for a rejected config"
        assert rec.status == "Idle"
        assert rec.config_file == "/configs/good.yaml"
        assert rec.cams == ["cam"]
        assert not rec.operation_in_progress()
        rec.system.GetInterfaces.assert_not_called()

    def test_broken_yaml_keeps_status(self, tmp_path):
        p = tmp_path / "bad.yaml"
        p.write_text("::: not yaml [")
        rec = _bare_recorder(status="Idle", system=mock.MagicMock())
        with pytest.raises(ValueError):
            asyncio.run(rec.configure_cameras(str(p)))
        assert rec.statuses == []
        rec.system.GetInterfaces.assert_not_called()


# --------------------------------------------------------------------------
# (b) rollback on failure
# --------------------------------------------------------------------------


class TestRollback:
    def test_configure_failure_after_configuring_rolls_back(self, tmp_path):
        p = tmp_path / "ok.yaml"
        p.write_text(VALID_YAML)
        system = mock.MagicMock()
        system.GetInterfaces.side_effect = RuntimeError("Spinnaker -1004")
        rec = _bare_recorder(status="Idle", system=system)
        rec.reset = mock.MagicMock(side_effect=lambda: setattr(rec, "cams", []))
        with pytest.raises(RuntimeError, match="-1004"):
            asyncio.run(rec.configure_cameras(str(p)))
        assert rec.statuses == ["Configuring", "Uninitialized"]
        rec.reset.assert_called_once()
        assert not rec.operation_in_progress()

    def test_configure_rollback_survives_a_failing_reset(self, tmp_path):
        p = tmp_path / "ok.yaml"
        p.write_text(VALID_YAML)
        system = mock.MagicMock()
        system.GetInterfaces.side_effect = RuntimeError("boom")
        rec = _bare_recorder(status="Idle", system=system, cams=["stale"])
        rec.reset = mock.MagicMock(side_effect=RuntimeError("reset also broke"))
        with pytest.raises(RuntimeError, match="boom"):
            asyncio.run(rec.configure_cameras(str(p)))
        assert rec.status == "Uninitialized"
        assert rec.cams == []

    def test_start_acquisition_failure_returns_to_idle(self):
        cam = mock.MagicMock()
        rec = _bare_recorder(status="Idle", cams=[cam])
        rec._start_acquisition = mock.MagicMock(
            side_effect=RuntimeError("BeginAcquisition")
        )
        with pytest.raises(RuntimeError):
            rec.start_acquisition(max_frames=10)
        assert rec.status == "Idle"
        cam.stop.assert_called_once()
        assert not rec.operation_in_progress()
        assert not rec.stop_recording.is_set()

    def test_start_acquisition_failure_without_cams_is_uninitialized(self):
        rec = _bare_recorder(status="Recording", cams=[])
        rec._start_acquisition = mock.MagicMock(side_effect=RuntimeError("x"))
        with pytest.raises(RuntimeError):
            rec.start_acquisition()
        assert rec.status == "Uninitialized"

    def test_operation_flag_is_held_during_acquisition(self):
        rec = _bare_recorder()
        seen = []
        rec._start_acquisition = lambda **kw: (
            seen.append(rec.operation_in_progress()) or []
        )
        rec.start_acquisition(max_frames=1)
        assert seen == [True]
        assert not rec.operation_in_progress()

    def test_reset_cameras_failure_rolls_back(self):
        import PySpin

        rec = _bare_recorder(
            status="Idle", config_file="/configs/good.yaml", cams=["c"]
        )
        rec.close = lambda: None
        rec._get_pyspin_system = mock.MagicMock()
        rec.configure_cameras = mock.AsyncMock()
        fake_system = mock.MagicMock()
        fake_system.GetInstance.side_effect = RuntimeError("system gone")
        with mock.patch.object(PySpin, "System", fake_system, create=True):  # noqa: SIM117
            with pytest.raises(RuntimeError, match="system gone"):
                asyncio.run(rec.reset_cameras())
        assert rec.statuses[-1] == "Uninitialized"
        assert "Resetting" in rec.statuses
        assert rec.cams == []
        rec.configure_cameras.assert_not_called()
        assert not rec.operation_in_progress()

    def test_reset_cameras_success_reconfigures(self, monkeypatch):
        import PySpin

        rec = _bare_recorder(status="Idle", config_file="/configs/good.yaml")
        rec.close = lambda: None
        rec._get_pyspin_system = mock.MagicMock()
        rec.configure_cameras = mock.AsyncMock()
        cams = mock.MagicMock()
        cams.GetSize.return_value = 0
        fake_system = mock.MagicMock()
        fake_system.GetInstance.return_value.GetCameras.return_value = cams
        monkeypatch.setattr(fra.asyncio, "sleep", mock.AsyncMock())
        with mock.patch.object(PySpin, "System", fake_system, create=True):
            asyncio.run(rec.reset_cameras())
        assert rec.statuses == ["Resetting", "Reset complete. Waiting to reconfigure."]
        rec.configure_cameras.assert_awaited_once_with("/configs/good.yaml")
        assert not rec.operation_in_progress()

    @pytest.mark.parametrize("config_file", [None, ""])
    def test_reset_cameras_without_config_ends_uninitialized(
        self, monkeypatch, config_file
    ):
        """No config to reconfigure from: the reset must not strand the busy
        "Reset complete. Waiting to reconfigure." (review #161 (b))."""
        import PySpin

        rec = _bare_recorder(status="Idle", config_file=config_file)
        rec.close = lambda: None
        rec._get_pyspin_system = mock.MagicMock()
        rec.configure_cameras = mock.AsyncMock()
        cams = mock.MagicMock()
        cams.GetSize.return_value = 0
        fake_system = mock.MagicMock()
        fake_system.GetInstance.return_value.GetCameras.return_value = cams
        monkeypatch.setattr(fra.asyncio, "sleep", mock.AsyncMock())
        with mock.patch.object(PySpin, "System", fake_system, create=True):
            asyncio.run(rec.reset_cameras())
        assert rec.statuses == [
            "Resetting",
            "Reset complete. Waiting to reconfigure.",
            "Uninitialized",
        ]
        assert rec.status not in backend._BUSY_PYSPIN_STATES
        rec.configure_cameras.assert_not_called()
        assert not rec.operation_in_progress()

    def test_reconfigure_after_reset_runs_inside_the_operation(self, monkeypatch):
        """Between the reset and its reconfigure the status is busy ("Reset
        complete..."); the operation must still be counted then, so /stop
        cannot mistake it for an orphaned state (review #161 (b))."""
        import PySpin

        rec = _bare_recorder(status="Idle", config_file="/configs/good.yaml")
        rec.close = lambda: None
        rec._get_pyspin_system = mock.MagicMock()
        seen = {}

        async def configure(config_file):
            seen["status"] = rec.status
            seen["in_progress"] = rec.operation_in_progress()

        rec.configure_cameras = configure
        cams = mock.MagicMock()
        cams.GetSize.return_value = 0
        fake_system = mock.MagicMock()
        fake_system.GetInstance.return_value.GetCameras.return_value = cams
        monkeypatch.setattr(fra.asyncio, "sleep", mock.AsyncMock())
        with mock.patch.object(PySpin, "System", fake_system, create=True):
            asyncio.run(rec.reset_cameras())
        assert seen == {
            "status": "Reset complete. Waiting to reconfigure.",
            "in_progress": True,
        }
        assert not rec.operation_in_progress()

    def test_failed_reconfigure_after_reset_ends_the_operation(self, monkeypatch):
        import PySpin

        rec = _bare_recorder(status="Idle", config_file="/configs/good.yaml")
        rec.close = lambda: None
        rec._get_pyspin_system = mock.MagicMock()
        rec.configure_cameras = mock.AsyncMock(side_effect=RuntimeError("bad config"))
        cams = mock.MagicMock()
        cams.GetSize.return_value = 0
        fake_system = mock.MagicMock()
        fake_system.GetInstance.return_value.GetCameras.return_value = cams
        monkeypatch.setattr(fra.asyncio, "sleep", mock.AsyncMock())
        with mock.patch.object(PySpin, "System", fake_system, create=True):  # noqa: SIM117
            with pytest.raises(RuntimeError, match="bad config"):
                asyncio.run(rec.reset_cameras())
        assert not rec.operation_in_progress()

    def test_recorders_do_not_share_dropped_events(self):
        """No class-level mutable defaults (review #161 (d))."""
        assert "_camera_dropped_events" not in vars(fra.FlirRecorder)
        assert "_ops_lock" not in vars(fra.FlirRecorder)
        a, b = _bare_recorder(), _bare_recorder()
        a._camera_dropped_events.append({"reason": "x"})
        assert b._camera_dropped_events == []


# --------------------------------------------------------------------------
# HTTP-level tests with a stub recorder
# --------------------------------------------------------------------------


class StubRecorder:
    def __init__(self, cams=("c1",), busy_op=False):
        self.cams = list(cams)
        self.config_file = "/configs/good.yaml"
        self.camera_config: dict[str, Any] = {"camera-info": {}}
        self.known_serials: list[str] = []
        self.excluded_serials: set[str] = set()
        self.busy_op = busy_op
        self.ops = 0
        self.stop_calls = 0
        self.start_error: Exception | None = None
        self.configure_error: Exception | None = None

    def set_status(self, status):
        # receive_status needs the server's event loop; set the state directly.
        backend.get_global_state().recording_status = status

    def operation_in_progress(self):
        return self.busy_op or self.ops > 0

    def begin_operation(self):
        self.ops += 1

    def end_operation(self):
        self.ops -= 1

    def stop_acquisition(self):
        self.stop_calls += 1

    def start_acquisition(self, **kwargs):
        self.set_status("Recording")
        if self.start_error is not None:
            raise self.start_error
        self.set_status("Idle")
        return []

    async def configure_cameras(self, config_file=None, **kwargs):
        if self.configure_error is not None:
            raise self.configure_error
        self.config_file = config_file

    def reset(self):
        pass


@pytest.fixture
def client_with(monkeypatch):
    state = backend.get_global_state()
    saved = (state.acquisition, state.recording_status)

    def make(recorder, status="Idle"):
        state.acquisition = recorder
        state.recording_status = status
        monkeypatch.setattr(
            backend, "_refresh_health_after_configure", mock.AsyncMock()
        )
        from fastapi import FastAPI

        app = FastAPI()  # the routes without the lifespan (no FlirRecorder)
        app.include_router(backend.api_router)
        return TestClient(app)

    yield make
    state.acquisition, state.recording_status = saved


class TestConflictLogging:
    @pytest.mark.parametrize("status", sorted(backend._BUSY_PYSPIN_STATES))
    def test_preview_409_is_logged_with_state(self, client_with, acq_log, status):
        client = client_with(StubRecorder(busy_op=True), status=status)
        r = client.post("/api/v1/preview", json={"max_frames": 10})
        assert r.status_code == 409
        msgs = acq_log.messages()
        assert any(
            "409 Conflict endpoint=preview" in m
            and f"recording_status={status!r}" in m
            and "n_cams=1" in m
            for m in msgs
        ), msgs

    def test_preview_409_without_cams(self, client_with, acq_log):
        client = client_with(StubRecorder(cams=()), status="Idle")
        r = client.post("/api/v1/preview", json={"max_frames": 10})
        assert r.status_code == 409
        assert any(
            "endpoint=preview" in m and "n_cams=0" in m for m in acq_log.messages()
        )

    def test_new_trial_409_is_logged_with_state(self, client_with, acq_log):
        client = client_with(StubRecorder(busy_op=True), status="Recording")
        body = {
            "recording_dir": "data/x",
            "recording_filename": "t",
            "comment": "",
            "max_frames": 10,
        }
        r = client.post("/api/v1/new_trial", json=body)
        assert r.status_code == 409
        assert any(
            "endpoint=new_trial" in m
            and "recording_status='Recording'" in m
            and "n_cams=1" in m
            for m in acq_log.messages()
        )


class TestPreviewRollback:
    def test_preview_failure_is_500_and_not_busy(self, client_with):
        rec = StubRecorder()
        rec.start_error = RuntimeError("camera vanished")
        client = client_with(rec, status="Idle")
        r = client.post("/api/v1/preview", json={"max_frames": 10})
        assert r.status_code == 500
        assert backend.get_global_state().recording_status == "Idle"

    def test_preview_success(self, client_with):
        client = client_with(StubRecorder(), status="Idle")
        assert (
            client.post("/api/v1/preview", json={"max_frames": 10}).status_code == 200
        )
        assert backend.get_global_state().recording_status == "Idle"


class TestCurrentConfigErrors:
    def test_missing_yaml_is_404_and_status_unchanged(self, client_with, acq_log):
        rec = StubRecorder()
        rec.configure_error = FileNotFoundError(
            "Camera config not found: /configs/local_1080p30.yaml"
        )
        client = client_with(rec, status="Idle")
        r = client.post("/api/v1/current_config", json={"config": "local_1080p30.yaml"})
        assert r.status_code == 404
        assert "local_1080p30.yaml" in r.json()["detail"]
        assert backend.get_global_state().recording_status == "Idle"
        assert any("current_config rejected" in m for m in acq_log.messages())

    def test_bad_yaml_is_422(self, client_with):
        rec = StubRecorder()
        rec.configure_error = ValueError("Camera config x is missing: gpio-settings")
        client = client_with(rec, status="Idle")
        r = client.post("/api/v1/current_config", json={"config": "x.yaml"})
        assert r.status_code == 422

    def test_real_recorder_missing_yaml_end_to_end(
        self, client_with, monkeypatch, tmp_path
    ):
        rec = _bare_recorder(
            status="Idle", config_file="/configs/good.yaml", cams=["c"]
        )
        rec.set_status = lambda s: backend.receive_status(s)
        rec.system = mock.MagicMock()
        monkeypatch.setattr(backend, "CONFIG_PATH", str(tmp_path))
        client = client_with(rec, status="Idle")
        r = client.post("/api/v1/current_config", json={"config": "local_1080p30.yaml"})
        assert r.status_code == 404
        assert backend.get_global_state().recording_status == "Idle"
        assert rec.config_file == "/configs/good.yaml"


# --------------------------------------------------------------------------
# (d) initial status on /api/v1/ws connect
# --------------------------------------------------------------------------


class FakeWebSocket:
    def __init__(self, fail_send=False):
        self.sent: list[dict] = []
        self.fail_send = fail_send

    async def accept(self):
        pass

    async def send_json(self, message):
        if self.fail_send:
            raise ConnectionError("gone")
        self.sent.append(message)


class TestInitialStatusOnConnect:
    def _connect(self, status, ws):
        state = backend.get_global_state()
        saved = state.recording_status
        state.recording_status = status
        try:
            mgr = backend.ConnectionManager()
            asyncio.run(mgr.connect(ws))
            return mgr
        finally:
            state.recording_status = saved

    def test_pushes_current_status(self):
        ws = FakeWebSocket()
        mgr = self._connect("Recording", ws)
        assert ws.sent == [{"status": "Recording"}]
        assert ws in mgr.active_connections

    def test_nothing_when_no_status_yet(self):
        ws = FakeWebSocket()
        self._connect("", ws)
        assert ws.sent == []

    def test_failed_initial_send_drops_connection(self):
        ws = FakeWebSocket(fail_send=True)
        mgr = self._connect("Idle", ws)
        assert ws not in mgr.active_connections


# --------------------------------------------------------------------------
# (e) single /stop route that clears orphaned busy states
# --------------------------------------------------------------------------


class TestStop:
    def test_exactly_one_stop_route(self):
        routes = [
            r
            for r in backend.api_router.routes
            if getattr(r, "path", None) == "/api/v1/stop"
            and "POST" in getattr(r, "methods", ())
        ]
        assert len(routes) == 1

    @pytest.mark.parametrize("status", sorted(backend._BUSY_PYSPIN_STATES))
    def test_stop_clears_orphaned_busy_state(self, client_with, acq_log, status):
        rec = StubRecorder(cams=("c1",), busy_op=False)
        client = client_with(rec, status=status)
        r = client.post("/api/v1/stop")
        assert r.status_code == 200
        assert r.json() == {"cleared_orphaned_state": True}
        assert backend.get_global_state().recording_status == "Idle"
        assert rec.stop_calls == 1
        assert any("Clearing orphaned busy state" in m for m in acq_log.messages())

    def test_orphan_without_cams_becomes_uninitialized(self, client_with):
        client = client_with(StubRecorder(cams=()), status="Configuring")
        client.post("/api/v1/stop")
        assert backend.get_global_state().recording_status == "Uninitialized"

    def test_stop_leaves_live_operation_alone(self, client_with):
        rec = StubRecorder(busy_op=True)
        client = client_with(rec, status="Recording")
        r = client.post("/api/v1/stop")
        assert r.json() == {}
        assert backend.get_global_state().recording_status == "Recording"
        assert rec.stop_calls == 1

    def test_stop_when_idle_is_a_noop(self, client_with):
        client = client_with(StubRecorder(), status="Idle")
        assert client.post("/api/v1/stop").json() == {}
        assert backend.get_global_state().recording_status == "Idle"

    def test_recorder_without_flag_is_never_cleared(self, client_with):
        rec = mock.MagicMock()
        rec.cams = ["c"]
        del rec.operation_in_progress
        client = client_with(rec, status="Recording")
        client.post("/api/v1/stop")
        assert backend.get_global_state().recording_status == "Recording"

    def test_new_trial_holds_operation_while_starting(self, monkeypatch):
        """Between the "Starting" flip and the worker starting, /stop must not
        clear the state: new_trial counts as an operation until its task ends."""
        rec = StubRecorder()
        gate = threading.Event()

        def slow_start(**kwargs):
            gate.wait(5)
            return []

        rec.start_acquisition = slow_start
        state = backend.get_global_state()
        saved = (state.acquisition, state.recording_status, state.current_session)
        monkeypatch.setattr(backend, "_expected_serials", lambda acq: [])
        monkeypatch.setattr(
            backend, "get_current_config", mock.AsyncMock(return_value="good.yaml")
        )
        monkeypatch.setattr(backend, "_broadcast_new_session_insights", lambda: None)
        data = backend.NewTrialData(
            recording_dir="data/x", recording_filename="t", comment="", max_frames=10
        )

        async def body():
            state.acquisition, state.recording_status = rec, "Idle"
            await backend.new_trial(data, db=mock.MagicMock())
            assert state.recording_status == "Starting"
            assert rec.ops == 1
            assert backend._clear_orphaned_busy_state("test") is False
            assert state.recording_status == "Starting"
            gate.set()
            for _ in range(200):
                if rec.ops == 0:
                    break
                await asyncio.sleep(0.01)
            assert rec.ops == 0

        try:
            asyncio.run(body())
        finally:
            gate.set()
            state.acquisition, state.recording_status, state.current_session = saved


class TestNewTrialSetupCannotLeakOperation:
    """review #161 (c): new_trial awaits nothing between begin() and attaching
    the done callback, and a failure there ends the operation."""

    @pytest.fixture
    def trial(self, monkeypatch):
        state = backend.get_global_state()
        saved = (state.acquisition, state.recording_status, state.current_session)
        monkeypatch.setattr(backend, "_expected_serials", lambda acq: [])
        monkeypatch.setattr(backend, "_broadcast_new_session_insights", lambda: None)
        data = backend.NewTrialData(
            recording_dir="data/x", recording_filename="t", comment="", max_frames=10
        )
        yield state, data
        state.acquisition, state.recording_status, state.current_session = saved

    def test_config_lookup_happens_before_starting(self, monkeypatch, trial):
        state, data = trial
        rec = StubRecorder()
        seen = {}

        async def current_config():
            seen["status"] = state.recording_status
            seen["ops"] = rec.ops
            raise RuntimeError("config lookup failed")

        monkeypatch.setattr(backend, "get_current_config", current_config)

        async def body():
            state.acquisition, state.recording_status = rec, "Idle"
            with pytest.raises(RuntimeError, match="config lookup failed"):
                await backend.new_trial(data, db=mock.MagicMock())

        asyncio.run(body())
        assert seen == {"status": "Idle", "ops": 0}
        assert state.recording_status == "Idle"
        assert rec.ops == 0

    def test_failure_scheduling_the_task_ends_the_operation(self, monkeypatch, trial):
        state, data = trial
        rec = StubRecorder()
        monkeypatch.setattr(
            backend, "get_current_config", mock.AsyncMock(return_value="good.yaml")
        )

        def broken_create_task(coro):
            coro.close()
            raise RuntimeError("no task")

        async def body():
            state.acquisition, state.recording_status = rec, "Idle"
            monkeypatch.setattr(backend.asyncio, "create_task", broken_create_task)
            try:
                with pytest.raises(RuntimeError, match="no task"):
                    await backend.new_trial(data, db=mock.MagicMock())
            finally:
                monkeypatch.undo()

        asyncio.run(body())
        assert rec.ops == 0
        assert state.recording_status == "Idle"

    def test_failure_attaching_the_callback_cancels_and_ends(self, monkeypatch, trial):
        state, data = trial
        rec = StubRecorder()
        monkeypatch.setattr(
            backend, "get_current_config", mock.AsyncMock(return_value="good.yaml")
        )
        created = []
        real_create_task = asyncio.create_task

        def create_task(coro):
            task = real_create_task(coro)
            created.append(task)
            proxy = mock.MagicMock(wraps=task)
            proxy.add_done_callback.side_effect = RuntimeError("no callback")
            return proxy

        async def body():
            state.acquisition, state.recording_status = rec, "Idle"
            monkeypatch.setattr(backend.asyncio, "create_task", create_task)
            try:
                with pytest.raises(RuntimeError, match="no callback"):
                    await backend.new_trial(data, db=mock.MagicMock())
            finally:
                monkeypatch.undo()
            await asyncio.sleep(0)

        asyncio.run(body())
        assert rec.ops == 0
        assert state.recording_status == "Idle"
        assert created and created[0].cancelled()


# --------------------------------------------------------------------------
# (f) dropped / stalled camera cannot wedge the acquisition
# --------------------------------------------------------------------------


class FakeImage:
    def __init__(self, frame_id):
        self.frame_id = frame_id

    def IsIncomplete(self):
        return False

    def GetTimeStamp(self):
        return int(self.frame_id * 1e9 / 30)

    def GetFrameID(self):
        return self.frame_id

    def GetNDArray(self):
        import numpy as np

        return np.zeros((4, 4), dtype=np.uint8)

    def Release(self):
        pass


class FakeCamera:
    """Delivers frames at ~200 fps. mode: "ok", "drop" (disconnect after
    drop_after frames) or "stall" (blocks after drop_after frames until stop())."""

    def __init__(self, serial, mode="ok", drop_after=5):
        self.DeviceSerialNumber = serial
        self.PixelFormat = "BayerRG8"
        self.AcquisitionFrameRate = 30.0
        self.AcquisitionResultingFrameRate = 30.0
        self.ExposureTime = 15000
        self.DeviceLinkThroughputLimit = 0
        self.Width = 4
        self.Height = 4
        self.GevSCPSPacketSize = 9000
        self.GevSCPD = 0
        self.BinningHorizontal = 1
        self.TimestampLatchValue = 0
        self.mode = mode
        self.drop_after = drop_after
        self.frame = 0
        self.stopped = threading.Event()
        self.stop_count = 0

    def start(self):
        pass

    def TimestampLatch(self):
        pass

    def stop(self):
        self.stop_count += 1
        self.stopped.set()

    def get_image(self):
        if self.stopped.is_set():
            raise RuntimeError("Spinnaker: [-1012] Stream has been aborted")
        if self.mode != "ok" and self.frame >= self.drop_after:
            if self.mode == "drop":
                raise RuntimeError("Spinnaker: [-1002] Camera is no longer valid")
            self.stopped.wait()  # stall: like GetNextImage(EVENT_TIMEOUT_INFINITE)
            raise RuntimeError("Spinnaker: [-1012] Stream has been aborted")
        time.sleep(0.005)
        self.frame += 1
        return FakeImage(self.frame)


def _acquisition_recorder(cams) -> fra.FlirRecorder:
    rec = _bare_recorder(cams=cams)
    rec.stop_frame = 0
    rec.frame_counter = 0
    rec.frame_counter_lock = threading.Lock()
    rec.iface = mock.MagicMock()
    rec.gpio_settings = {"line0": "Off", "line2": "Off", "line3": "Off"}
    rec.chunk_data = []
    rec.serial_enabled = False
    rec.acquisition_type = "max-frame"
    rec.video_segment_len = 100000
    rec._config_hash_salt = ""
    rec._diagnostics_fired = set()
    rec._diagnostics_fired_lock = threading.Lock()
    rec.diagnostics_callback = None
    rec._system_monitor = None
    rec.pixel_format_conversion = {"BayerRG8": 0}

    def prepare_config_metadata(max_frames):
        # As the real one does for a max-frame config: one segment of max_frames.
        rec.video_segment_len = max_frames
        return {}

    rec._prepare_config_metadata = prepare_config_metadata
    rec._read_camera_stats = dict
    rec._frame_shape = {}
    rec._frame_dtype = {}
    rec._zero_frames = {}
    return rec


def _run_with_deadline(fn, seconds):
    result: dict[str, Any] = {}

    def target():
        try:
            result["value"] = fn()
        except BaseException as e:  # noqa: BLE001
            result["error"] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(seconds)
    assert not t.is_alive(), f"acquisition still running after {seconds} s (wedged)"
    if "error" in result:
        raise result["error"]
    return result.get("value")


class TestAcquisitionCannotWedge:
    def test_normal_run_completes(self):
        cams = [FakeCamera("1"), FakeCamera("2")]
        rec = _acquisition_recorder(cams)
        _run_with_deadline(
            lambda: rec.start_acquisition(max_frames=20, diagnostics_level=0), 15
        )
        assert rec.status == "Idle"
        assert rec._camera_dropped_events == []
        assert not rec.operation_in_progress()

    def test_dropped_camera_ends_the_take(self):
        cams = [FakeCamera("1"), FakeCamera("2", mode="drop", drop_after=5)]
        rec = _acquisition_recorder(cams)
        _run_with_deadline(
            lambda: rec.start_acquisition(max_frames=100000, diagnostics_level=0), 20
        )
        assert rec.status == "Idle"
        assert rec._camera_dropped_events, "the drop must be recorded"
        assert "2" in rec._camera_dropped_events[0]["cameras"]

    def test_stalled_camera_with_stop_is_bounded(self, monkeypatch):
        monkeypatch.setattr(fra, "STOP_DRAIN_TIMEOUT_S", 0.5)
        monkeypatch.setattr(fra, "WORKER_JOIN_TIMEOUT_S", 0.5)
        stalled = FakeCamera("2", mode="stall", drop_after=5)
        cams = [FakeCamera("1"), stalled]
        rec = _acquisition_recorder(cams)
        threading.Timer(0.5, rec.stop_acquisition).start()
        _run_with_deadline(
            lambda: rec.start_acquisition(max_frames=100000, diagnostics_level=0), 20
        )
        assert rec.status == "Idle"
        assert stalled.stop_count >= 1, "the stalled stream must be ended to unblock it"
        reasons = {e["reason"] for e in rec._camera_dropped_events}
        assert reasons & {"stop_drain_timeout", "worker_exited", "sentinel"}

    def test_stop_during_healthy_run(self):
        cams = [FakeCamera("1"), FakeCamera("2")]
        rec = _acquisition_recorder(cams)
        threading.Timer(0.3, rec.stop_acquisition).start()
        _run_with_deadline(
            lambda: rec.start_acquisition(max_frames=100000, diagnostics_level=0), 15
        )
        assert rec.status == "Idle"
        assert not rec.stop_recording.is_set()
