"""The acquisition backend with simulated cameras (``MCT_SIM_MODE=1``), over real sockets.

The server runs in its own process and directory: the mode is chosen when the backend is imported,
and its SQLite file must not be the developer's. PySpin is made unimportable there.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
from websockets.sync.client import ClientConnection, connect

from multi_camera.acquisition.preview_h264 import (
    FLAG_CONFIG,
    FLAG_KEYFRAME,
    HEADER,
    annexb_nal_types,
    is_keyframe,
)

SERVER = """
import sys
for name in ["PySpin", "simple_pyspin", *sys.argv[2:]]:
    sys.modules[name] = None
import uvicorn
uvicorn.run("multi_camera.backend.fastapi:app", host="127.0.0.1", port=int(sys.argv[1]))
"""


def _start(
    cwd: Path, unimportable: tuple[str, ...] = (), **env: str
) -> tuple[subprocess.Popen, str]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with open(cwd / "server.log", "w") as log:
        process = subprocess.Popen(
            [sys.executable, "-c", SERVER, str(port), *unimportable],
            cwd=cwd,
            env={**os.environ, "MCT_SIM_MODE": "1", **env},
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    address = f"127.0.0.1:{port}/api/v1"
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and process.poll() is None:
        try:
            httpx.get(f"http://{address}/recording_status")
            return process, address
        except httpx.TransportError:
            time.sleep(0.2)
    process.kill()
    pytest.fail(f"server did not start:\n{(cwd / 'server.log').read_text()}")


def _stop(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    process, address = _start(tmp_path_factory.mktemp("sim"), MCT_PREVIEW_H264_ENCODER="libx264")
    yield address
    _stop(process)


@pytest.fixture
def preview(server: str) -> Iterator[str]:
    """A running preview; yields the WebSocket URL."""
    with _running_preview(server) as url:
        yield url


class _running_preview:
    def __init__(self, address: str) -> None:
        self.address = address

    def __enter__(self) -> str:
        # /preview answers when the preview ends, so it is not waited for.
        with pytest.raises(httpx.ReadTimeout):
            httpx.post(
                f"http://{self.address}/preview",
                json={"max_frames": 3000},
                timeout=httpx.Timeout(5, read=0.5),
            )
        return f"ws://{self.address}/video_ws"

    def __exit__(self, *_: object) -> None:
        httpx.post(f"http://{self.address}/stop")
        for _ in range(100):
            if httpx.get(f"http://{self.address}/recording_status").json() == "Idle":
                return
            time.sleep(0.1)
        pytest.fail("the preview did not stop")


def _receive(ws: ClientConnection, n: int) -> list[bytes]:
    return [ws.recv(timeout=10) for _ in range(n)]


def _assert_jpeg(message: bytes) -> None:
    assert message[:2] == b"\xff\xd8"
    image = cv2.imdecode(np.frombuffer(message, np.uint8), cv2.IMREAD_COLOR)
    assert image.shape == (1080, 1440, 3)


@pytest.mark.parametrize("query", ["", "?codec=jpeg", "?codec=vp9"])
def test_default_is_jpeg(preview: str, query: str) -> None:
    with connect(preview + query) as ws:
        for message in _receive(ws, 3):
            _assert_jpeg(message)


@pytest.mark.parametrize("query", ["?codec=h264", "?codec=auto"])
def test_h264_starts_with_sps_pps_idr(preview: str, query: str) -> None:
    av = pytest.importorskip("av")
    with connect(preview + query) as ws:
        messages = _receive(ws, 45)
    headers = [HEADER.unpack_from(m) for m in messages]
    assert {(magic, codec, index, count, width, height)
            for magic, codec, _, index, count, width, height, _ in headers} == {
        (b"CV01", 1, 0, 1, 1440, 1080)
    }  # fmt: skip
    payload = messages[0][HEADER.size :]
    assert payload.startswith(b"\x00\x00\x00\x01")
    types = annexb_nal_types(payload)
    assert types[:2] == [7, 8] and 5 in types
    assert headers[0][2] == FLAG_KEYFRAME | FLAG_CONFIG
    assert headers[1][2] == 0

    pts = [h[-1] for h in headers]
    assert pts == sorted(set(pts))
    keyframe_pts = [p for p, m in zip(pts, messages) if is_keyframe(m)]
    assert len(keyframe_pts) >= 2
    assert max(np.diff(keyframe_pts)) < 1.5e6

    decoder = av.CodecContext.create("h264", "r")
    frames = [f for m in messages for f in decoder.decode(av.Packet(m[HEADER.size :]))]
    frames += decoder.decode(None)
    assert len(frames) == len(messages)


def test_a_second_h264_viewer_gets_a_keyframe_at_once(preview: str) -> None:
    pytest.importorskip("av")
    with connect(preview + "?codec=h264") as first:
        _receive(first, 5)
        started = time.monotonic()
        with connect(preview + "?codec=h264") as second:
            message = second.recv(timeout=10)
        assert is_keyframe(message)
        assert time.monotonic() - started < 0.9, "waited for the periodic keyframe"
        _receive(first, 5)


def test_jpeg_and_h264_viewers_together(preview: str) -> None:
    pytest.importorskip("av")
    with connect(preview) as jpeg, connect(preview + "?codec=h264") as h264:
        assert all(m[:4] == b"CV01" for m in _receive(h264, 10))
        for message in _receive(jpeg, 5):
            _assert_jpeg(message)


def test_h264_viewer_survives_selecting_a_camera(server: str, preview: str) -> None:
    pytest.importorskip("av")
    with connect(preview + "?codec=h264") as ws:
        _receive(ws, 3)
        httpx.post(f"http://{server}/select_camera", json={"camera_index": 1})
        sizes = {}
        for message in _receive(ws, 30):
            *_, width, height, _ = HEADER.unpack_from(message)
            sizes.setdefault((width, height), is_keyframe(message))
    assert sizes[(1080, 810)], "a new size starts with a keyframe"


def test_h264_falls_back_to_jpeg_without_an_encoder(tmp_path: Path) -> None:
    process, address = _start(tmp_path, MCT_PREVIEW_H264_ENCODER="off")
    try:
        with _running_preview(address) as url, connect(url + "?codec=h264") as ws:
            _assert_jpeg(_receive(ws, 2)[-1])
    finally:
        _stop(process)


def test_missing_pyav_is_warned_about_at_startup(tmp_path: Path) -> None:
    process, address = _start(tmp_path, unimportable=("av",))
    try:
        assert (tmp_path / "server.log").read_text().count("H.264 PREVIEW DISABLED") == 1
        with _running_preview(address) as url, connect(url + "?codec=auto") as ws:
            _assert_jpeg(_receive(ws, 1)[0])
    finally:
        _stop(process)


def test_simulated_cameras_are_reported(server: str) -> None:
    cameras = httpx.get(f"http://{server}/camera_status").json()
    assert httpx.get(f"http://{server}/current_config").json() == "simulated.yaml"
    assert [c["SerialNumber"] for c in cameras] == ["SIM00001", "SIM00002", "SIM00003", "SIM00004"]
