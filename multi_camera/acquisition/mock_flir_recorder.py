"""A camera-free stand-in for ``FlirRecorder``, used by the backend when ``MCT_SIM_MODE=1``.

It needs neither the Spinnaker SDK nor cameras. Synthetic Bayer frames reach the preview callback
exactly as ``FlirRecorder`` delivers them; nothing is ever written to disk, so a simulated trial
returns no recordings.
"""

from __future__ import annotations

import os
import secrets
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import yaml

from multi_camera.acquisition.camera_status import CameraStatus

DEFAULT_NUM_CAMERAS = 4
# The built-in rig's config name: the GUI offers a preview only when a config is loaded.
DEFAULT_CONFIG = "simulated.yaml"
FRAME_RATE = 30
WIDTH, HEIGHT = 1024, 768


def sim_mode() -> bool:
    return os.environ.get("MCT_SIM_MODE", "") == "1"


@dataclass
class SimCamera:
    """The ``simple_pyspin.Camera`` attributes that the backend and the health check read."""

    DeviceSerialNumber: str
    PixelFormat: str = "BayerRG8"
    BinningHorizontal: int = 1
    BinningVertical: int = 1
    Width: int = WIDTH
    Height: int = HEIGHT
    GevCurrentIPAddress: int = 0x7F000001
    GevLinkSpeed: int = 1_000_000_000


class MockFlirRecorder:
    def __init__(
        self,
        status_callback: Callable[..., None] | None = None,
        diagnostics_callback: Callable[[dict], None] | None = None,
    ) -> None:
        self.status_callback = status_callback
        self.diagnostics_callback = diagnostics_callback
        self.stop_recording = threading.Event()
        self.excluded_serials: set[str] = set()
        self._salt = ""
        self.reset()

    def reset(self) -> None:
        """Back to the default cameras, which need no config file."""
        self.config_file = DEFAULT_CONFIG
        self.camera_config: dict = {}
        self._set_cameras([f"SIM{i:05d}" for i in range(1, DEFAULT_NUM_CAMERAS + 1)])
        self.set_status("Idle")

    def _set_cameras(self, serials: list[str]) -> None:
        self.cams = [SimCamera(s) for s in sorted(serials) if s not in self.excluded_serials]
        ramp = np.add.outer(np.arange(HEIGHT), np.arange(WIDTH)) // 8
        self._backgrounds = [(ramp + 60 * i).astype(np.uint8) for i in range(len(self.cams))]

    async def configure_cameras(self, config_file: str) -> None:
        if Path(config_file).name == DEFAULT_CONFIG:
            self.reset()
            return
        self.set_status("Configuring")
        self.camera_config = yaml.safe_load(Path(config_file).read_text())
        self._set_cameras([str(s) for s in self.camera_config["camera-info"]])
        self.config_file = config_file
        self.set_status("Idle")

    async def reset_cameras(self) -> None:
        await self.configure_cameras(self.config_file)

    def close(self) -> None:
        self.stop_acquisition()
        self.cams = []

    async def get_camera_status(self) -> list[CameraStatus]:
        return [
            CameraStatus(
                SerialNumber=c.DeviceSerialNumber,
                Status="Initialized",
                PixelFormat=c.PixelFormat,
                BinningHorizontal=c.BinningHorizontal,
                BinningVertical=c.BinningVertical,
                Width=c.Width,
                Height=c.Height,
            )
            for c in self.cams
        ]

    def set_status(self, status: str) -> None:
        self.status = status
        if self.status_callback is not None:
            self.status_callback(status)

    def set_progress(self, progress: float) -> None:
        if self.status_callback is not None:
            self.status_callback(self.status, progress=progress)

    def _frame(self, camera_index: int, frame_index: int) -> np.ndarray:
        """A raw Bayer frame: a fixed ramp with a moving square."""
        image = self._backgrounds[camera_index].copy()
        x = (frame_index * 8) % (WIDTH - 128)
        image[HEIGHT // 2 : HEIGHT // 2 + 128, x : x + 128] = 255
        return image

    def start_acquisition(
        self,
        recording_path: str | None = None,
        preview_callback: Callable[[list | None], None] | None = None,
        max_frames: int = 1000,
        diagnostics_level: int = 1,
        frame_skip_recovery: bool = True,
    ) -> list[dict]:
        self.stop_recording.clear()
        self.set_status("Recording")
        if recording_path is not None:
            print(f"MCT_SIM_MODE: simulated trial, nothing is written to {recording_path}")
        for n in range(max_frames):
            if self.stop_recording.wait(1 / FRAME_RATE):
                break
            self.set_progress(n / max_frames)
            if preview_callback is not None:
                preview_callback(
                    [
                        (self._frame(i, n), cv2.COLOR_BAYER_RG2RGB, c.DeviceSerialNumber)
                        for i, c in enumerate(self.cams)
                    ]
                )
        if preview_callback is not None:
            preview_callback(None)
        self.set_status("Idle")
        return []

    def stop_acquisition(self) -> None:
        self.stop_recording.set()

    def validate_sync(self, n_frames: int = 100) -> dict:
        self.start_acquisition(max_frames=n_frames)
        return {
            "passed": True,
            "n_frames": n_frames,
            "max_timespread_ms": 0.0,
            "timespread_alert_count": 0,
            "ptp_offsets": {c.DeviceSerialNumber: 0 for c in self.cams},
            "camera_temperatures": {},
        }

    def set_excluded_serials(self, serials: set[str]) -> None:
        self.excluded_serials = {str(s) for s in serials}

    def restore_camera_defaults(self, serial: str) -> None:
        pass

    def force_camera_ip(self, **kwargs: str) -> dict:
        raise RuntimeError("Simulated cameras have no IP address to force (MCT_SIM_MODE=1)")

    def get_salt(self) -> str:
        return self._salt

    def set_salt(self, salt: str) -> None:
        self._salt = salt

    def bump_config_hash(self, reason: str | None = None) -> str:
        self._salt = secrets.token_hex(8)
        return self._salt[:10]
