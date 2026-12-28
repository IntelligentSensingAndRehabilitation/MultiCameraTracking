"""CV01 framing, the preview encoder and its viewers (no server, no cameras)."""

from __future__ import annotations

import io

import numpy as np
import pytest

from multi_camera.acquisition import preview_h264
from multi_camera.acquisition.preview_h264 import (
    FLAG_CONFIG,
    FLAG_KEYFRAME,
    HEADER,
    VIEWER_QUEUE_LEN,
    H264Preview,
    PreviewH264Encoder,
    annexb_nal_types,
    cv01_message,
    encoders_from_env,
    is_keyframe,
)

SPS = b"\x00\x00\x00\x01\x67\x42\xc0\x1f"
PPS = b"\x00\x00\x00\x01\x68\xce\x3c\x80"
IDR = b"\x00\x00\x01\x65\x88\x84"
P = b"\x00\x00\x00\x01\x41\x9a\x02"

KEY_MESSAGE = cv01_message(SPS + PPS + IDR, 64, 48, 0)
P_MESSAGE = cv01_message(P, 64, 48, 0)


def test_header_is_the_layout_the_clients_parse() -> None:
    # capture-app PreviewPacketCodec.kt: 20 bytes, big-endian, stream_count at 7, int64 pts at 12.
    message = cv01_message(SPS + PPS + IDR, 1920, 1080, 0x0102030405060708)
    assert message[:20] == b"CV01" + bytes(
        [1, 3, 0, 1, 0x07, 0x80, 0x04, 0x38, 1, 2, 3, 4, 5, 6, 7, 8]
    )
    assert message[20:] == SPS + PPS + IDR


def test_flags_follow_the_nal_units() -> None:
    assert annexb_nal_types(SPS + PPS + IDR) == [7, 8, 5]
    assert KEY_MESSAGE[5] == FLAG_KEYFRAME | FLAG_CONFIG
    assert P_MESSAGE[5] == 0
    assert cv01_message(IDR, 2, 2, 0)[5] == FLAG_KEYFRAME


def test_encoder_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(preview_h264, "av", object())
    for setting, expected in {
        "": ("h264_nvenc", "libx264"),
        "libx264": ("libx264",),
        "off": (),
        "vp9": ("h264_nvenc", "libx264"),
    }.items():
        monkeypatch.setenv("MCT_PREVIEW_H264_ENCODER", setting)
        assert encoders_from_env() == expected
    monkeypatch.setattr(preview_h264, "av", None)
    assert encoders_from_env() == ()
    assert not H264Preview().available


def test_viewers_start_at_a_keyframe_and_skip_to_one_after_an_overflow() -> None:
    preview = H264Preview(("libx264",))
    assert not preview.take_idr_request()
    viewer = preview.connect()
    assert preview.take_idr_request()
    assert not preview.take_idr_request()

    preview.publish([P_MESSAGE])
    assert viewer.queue.empty()
    preview.publish([KEY_MESSAGE] + [P_MESSAGE] * (VIEWER_QUEUE_LEN - 1))
    assert viewer.queue.full()
    assert not preview.take_idr_request()

    preview.publish([P_MESSAGE])
    assert preview.take_idr_request()
    while not viewer.queue.empty():
        viewer.queue.get_nowait()
    preview.publish([P_MESSAGE])
    assert viewer.queue.empty()
    preview.publish([KEY_MESSAGE])
    assert is_keyframe(viewer.queue.get_nowait())


class TestLibx264:
    """The real encoder; PyAV is the optional ``preview`` extra."""

    @pytest.fixture(autouse=True)
    def _need_av(self) -> None:
        pytest.importorskip("av")

    @staticmethod
    def image(n: int, height: int = 241, width: int = 321) -> np.ndarray:
        image = np.zeros((height, width, 3), np.uint8)
        image[:, :, 2] = 200
        image[40:80, 10 * n : 10 * n + 40] = 255
        return image

    def test_one_access_unit_per_frame_and_forced_idr(self) -> None:
        encoder = PreviewH264Encoder(("libx264",), 321, 241)
        flags = []
        for n in range(6):
            (message,) = encoder.encode(self.image(n), force_idr=n == 3)
            _, codec, flag, index, count, width, height, _ = HEADER.unpack_from(message)
            assert (codec, index, count, width, height) == (1, 0, 1, 320, 240)
            flags.append(flag)
        both = FLAG_KEYFRAME | FLAG_CONFIG
        assert flags == [both, 0, 0, both, 0, 0]

    def test_idr_after_one_second_at_any_frame_rate(self, monkeypatch: pytest.MonkeyPatch) -> None:
        now = [100.0]
        monkeypatch.setattr(preview_h264.time, "monotonic", lambda: now[0])
        encoder = PreviewH264Encoder(("libx264",), 64, 48)
        keyframes = []
        for n in range(9):
            (message,) = encoder.encode(self.image(0, 48, 64))
            if is_keyframe(message):
                keyframes.append(n)
            assert HEADER.unpack_from(message)[-1] == n * 250_000
            now[0] = 100.0 + (n + 1) * 0.25
        assert keyframes == [0, 4, 8]

    def test_stream_decodes_to_the_image(self) -> None:
        import av

        encoder = PreviewH264Encoder(("libx264",), 321, 241)
        stream = b"".join(encoder.encode(self.image(n))[0][HEADER.size :] for n in range(5))
        with av.open(io.BytesIO(stream), format="h264") as container:
            frames = [f.to_ndarray(format="bgr24") for f in container.decode(video=0)]
        assert len(frames) == 5
        error = np.abs(frames[-1].astype(int) - self.image(4)[:240, :320])
        assert error.mean() < 5

    def test_encoder_lives_only_while_there_are_viewers(self) -> None:
        preview = H264Preview(("libx264",))
        viewer = preview.connect()
        preview.publish(preview.encode(self.image(0), force_idr=True))
        assert preview._encoder is not None
        # Another size (grid / single camera): a new encoder, so a keyframe.
        (resized,) = preview.encode(self.image(0, 100, 100), force_idr=False)
        assert is_keyframe(resized)
        preview.disconnect(viewer)
        assert preview._encoder is None

    def test_unavailable_encoder_falls_back(self) -> None:
        assert PreviewH264Encoder(("no_such_encoder", "libx264"), 64, 48).name == "libx264"
