"""Low-latency H.264 preview for ``/api/v1/video_ws?codec=h264|auto`` (issue #155).

Each WebSocket message is a ``CV01`` header followed by one Annex-B access unit. Keyframes carry
their SPS and PPS, so a client can start at any of them. The layout is the one the capture-app
clients parse (``PreviewPacketCodec.kt``), big-endian, 20 bytes:

====== ==== ================ ==============================================================
Offset Size Field            Value
====== ==== ================ ==============================================================
0      4    ``magic``        ``"CV01"``
4      1    ``codec``        1 (H.264 Annex-B)
5      1    ``flags``        bit 0: IDR, bit 1: SPS/PPS, bits 2-3: rotation / 90 (always 0)
6      1    ``stream_index`` 0
7      1    ``stream_count`` 1
8      2    ``width``        coded width
10     2    ``height``       coded height
12     8    ``pts_us``       int64, microseconds since the encoder was opened
====== ==== ================ ==============================================================

Issue #155 calls this a 16-byte header, which is too short for the fields it lists; with 16 bytes
every client would drop the first start code of the payload.

Without PyAV (an environment older than the ``av`` dependency) every viewer gets JPEG, and the
backend warns at startup.
"""

from __future__ import annotations

import asyncio
import logging
import os
import struct
import time
from dataclasses import dataclass, field
from fractions import Fraction

import cv2
import numpy as np

try:
    import av
except ImportError:
    av = None

logger = logging.getLogger("acquisition")

MAGIC = b"CV01"
HEADER = struct.Struct(">4sBBBBHHq")
CODEC_H264 = 1
FLAG_KEYFRAME = 0x01
FLAG_CONFIG = 0x02

NAL_IDR, NAL_SPS, NAL_PPS = 5, 7, 8

NOMINAL_FPS = 30
# The encoder's GOP counts frames and the preview rate depends on the rig, so the one-second
# keyframe interval is also enforced by the clock.
IDR_INTERVAL_S = 1.0
# Messages a viewer may have queued before it skips ahead to the next keyframe.
VIEWER_QUEUE_LEN = 16

ENCODER_OPTIONS = {
    "h264_nvenc": {
        "preset": "p1",
        "tune": "ull",
        "zerolatency": "1",
        "forced-idr": "1",
    },
    "libx264": {
        "preset": "ultrafast",
        "tune": "zerolatency",
        "crf": "28",
        "forced-idr": "1",
    },
}

# MCT_PREVIEW_H264_ENCODER -> encoders to try, in order.
ENCODER_SETTINGS = {
    "auto": ("h264_nvenc", "libx264"),
    "h264_nvenc": ("h264_nvenc", "libx264"),
    "libx264": ("libx264",),
    "off": (),
}


def encoders_from_env() -> tuple[str, ...]:
    """The encoders to try, in order; empty when H.264 is off or PyAV is not installed."""
    setting = os.environ.get("MCT_PREVIEW_H264_ENCODER", "").strip() or "auto"
    if setting not in ENCODER_SETTINGS:
        logger.warning(
            f"MCT_PREVIEW_H264_ENCODER={setting!r} is not one of {', '.join(ENCODER_SETTINGS)}; "
            "using auto"
        )
        setting = "auto"
    if av is None:
        return ()
    return ENCODER_SETTINGS[setting]


def warn_if_pyav_missing() -> None:
    if av is None:
        logger.warning(
            "H.264 PREVIEW DISABLED: PyAV is not installed, so every viewer gets JPEG, also with "
            "?codec=h264. Install it with: pip install 'av>=14'"
        )


def annexb_nal_types(stream: bytes) -> list[int]:
    """The ``nal_unit_type`` of every NAL unit of an Annex-B stream, in order."""
    types = []
    start = stream.find(b"\x00\x00\x01")
    while 0 <= start < len(stream) - 3:
        types.append(stream[start + 3] & 0x1F)
        start = stream.find(b"\x00\x00\x01", start + 3)
    return types


def cv01_message(access_unit: bytes, width: int, height: int, pts_us: int) -> bytes:
    types = annexb_nal_types(access_unit)
    flags = 0
    if NAL_IDR in types:
        flags |= FLAG_KEYFRAME
    if NAL_SPS in types and NAL_PPS in types:
        flags |= FLAG_CONFIG
    return HEADER.pack(MAGIC, CODEC_H264, flags, 0, 1, width, height, pts_us) + access_unit


def is_keyframe(message: bytes) -> bool:
    return bool(message[5] & FLAG_KEYFRAME)


class PreviewH264Encoder:
    """One open encoder for composed BGR images of a fixed size.

    4:2:0 needs even dimensions: an odd last row or column is dropped.
    """

    def __init__(self, encoders: tuple[str, ...], width: int, height: int) -> None:
        self.width, self.height = width & ~1, height & ~1
        self.context = self._open(encoders)
        self.name = self.context.name
        self._started = time.monotonic()
        self._last_idr = float("-inf")
        self._frame_index = 0
        logger.info(f"H.264 preview: {self.name} {self.width}x{self.height}")

    def _open(self, encoders: tuple[str, ...]) -> av.VideoCodecContext:
        *preferred, last = encoders
        for name in preferred:
            try:
                return self._open_one(name)
            except (av.error.FFmpegError, av.codec.codec.UnknownCodecError) as e:
                logger.info(f"H.264 preview: {name} is not available ({e})")
        return self._open_one(last)

    def _open_one(self, name: str) -> av.VideoCodecContext:
        context = av.CodecContext.create(name, "w")
        context.width, context.height = self.width, self.height
        context.pix_fmt = "yuv420p"
        context.time_base = Fraction(1, NOMINAL_FPS)
        context.framerate = Fraction(NOMINAL_FPS)
        context.gop_size = NOMINAL_FPS
        context.max_b_frames = 0
        if name == "libx264":
            context.thread_count = 4
        # What cv2.COLOR_BGR2YUV_I420 produces: limited-range BT.601.
        context.color_range = av.video.reformatter.ColorRange.MPEG
        context.colorspace = av.video.reformatter.Colorspace.SMPTE170M
        context.options = ENCODER_OPTIONS[name]
        context.open()
        return context

    def encode(self, bgr: np.ndarray, force_idr: bool = False) -> list[bytes]:
        """Encode one image into ``CV01`` messages (one, with the zero-latency settings)."""
        now = time.monotonic()
        even = np.ascontiguousarray(bgr[: self.height, : self.width])
        frame = av.VideoFrame.from_ndarray(
            cv2.cvtColor(even, cv2.COLOR_BGR2YUV_I420), format="yuv420p"
        )
        frame.pts = self._frame_index
        self._frame_index += 1
        if force_idr or now - self._last_idr >= IDR_INTERVAL_S:
            frame.pict_type = av.video.frame.PictureType.I
        pts_us = int((now - self._started) * 1e6)
        messages = [
            cv01_message(bytes(packet), self.width, self.height, pts_us)
            for packet in self.context.encode(frame)
        ]
        if any(is_keyframe(message) for message in messages):
            self._last_idr = now
        return messages


@dataclass(eq=False)
class H264Viewer:
    queue: asyncio.Queue[bytes] = field(
        default_factory=lambda: asyncio.Queue(maxsize=VIEWER_QUEUE_LEN)
    )
    # A P-frame without its predecessors is useless, so a new viewer, or one that overflowed its
    # queue, waits for a keyframe.
    needs_keyframe: bool = True


class H264Preview:
    """The H.264 viewers and the encoder, which is open only while there are any.

    ``encode`` runs on a worker thread, one call at a time (``rendering``); everything else runs
    on the event loop.
    """

    def __init__(self, encoders: tuple[str, ...] | None = None) -> None:
        self._encoders = encoders_from_env() if encoders is None else encoders
        self._encoder: PreviewH264Encoder | None = None
        self._viewers: list[H264Viewer] = []
        self._idr_requested = False
        self.rendering = False

    @property
    def available(self) -> bool:
        return bool(self._encoders)

    @property
    def viewer_count(self) -> int:
        return len(self._viewers)

    def connect(self) -> H264Viewer:
        viewer = H264Viewer()
        self._viewers.append(viewer)
        self._idr_requested = True
        return viewer

    def disconnect(self, viewer: H264Viewer) -> None:
        self._viewers.remove(viewer)
        self._close_if_unused()

    def _close_if_unused(self) -> None:
        if not self._viewers and not self.rendering:
            self._encoder = None

    def take_idr_request(self) -> bool:
        requested, self._idr_requested = self._idr_requested, False
        return requested

    def encode(self, bgr: np.ndarray, force_idr: bool) -> list[bytes]:
        height, width = bgr.shape[:2]
        encoder = self._encoder
        if encoder is None or (encoder.width, encoder.height) != (width & ~1, height & ~1):
            encoder = self._encoder = PreviewH264Encoder(self._encoders, width, height)
        try:
            return encoder.encode(bgr, force_idr)
        except av.error.FFmpegError:
            # The next frame starts over with a new encoder.
            self._encoder = None
            raise

    def publish(self, messages: list[bytes]) -> None:
        for message in messages:
            for viewer in self._viewers:
                if viewer.needs_keyframe and not is_keyframe(message):
                    continue
                if viewer.queue.full():
                    viewer.needs_keyframe = True
                    self._idr_requested = True
                    continue
                viewer.needs_keyframe = False
                viewer.queue.put_nowait(message)
        self._close_if_unused()
