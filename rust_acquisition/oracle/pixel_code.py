"""The ``(serial, frame_id)`` pixel block code carried by synthetic frames (plan §6.5 item 5).

Every frame produced by ``fake_pyspin`` (and by the Rust ``ScriptedSpin`` /
``SynthSpin``) carries its identity in a 64x64-pixel block in the top-left
corner: an 8x8 grid of 8x8-pixel cells, each cell one bit, two grey levels.
The code survives Bayer demosaicing (a cell is uniform in the raw mosaic, so
every colour channel reproduces its level away from the cell border) and lossy
video coding (only the centre 4x4 pixels of each cell are read, against a mid
threshold), which is what lets ``video_equiv.py`` recover the per-camera
frame-id sequence from an encoded video, and lets B3 recover it from Python's
``image_queue`` items, which carry no ``frame_id``.

Bit layout (normative; cell ``(row, col)`` holds bit ``63 - (8*row + col)`` of
a 64-bit word, i.e. the word is written MSB first, row-major):

======  =====  ==========================================================
bits    width  meaning
======  =====  ==========================================================
63..32  32     ``serial_code(serial)``
31..8   24     ``frame_id mod 2**24``
7..0    8      CRC-8 (polynomial 0x07, init 0x00) of the upper seven bytes
======  =====  ==========================================================

``serial_code`` is the serial as a decimal integer when it consists of 1-10
digits and is below 2**32 (every FLIR serial is); otherwise the CRC-32 of its
UTF-8 bytes.  A bit of 1 is level ``HIGH`` (208), 0 is ``LOW`` (48).  An
all-black placeholder frame therefore decodes to the word 0, whose CRC is
valid: :func:`decode` reports it as ``None`` ("no code"), so placeholders are
distinguishable from every real frame (a real frame has ``frame_id >= 1`` or a
non-zero serial code).

Frames smaller than 64x64 pixels carry no code.
"""

from __future__ import annotations

import zlib
from typing import NamedTuple, Optional

import numpy as np

BLOCK = 64  #: side of the code block in pixels
CELLS = 8  #: cells per side
CELL = BLOCK // CELLS  #: side of one cell in pixels
LOW = 48  #: grey level of a 0 bit
HIGH = 208  #: grey level of a 1 bit
THRESHOLD = (LOW + HIGH) // 2
FRAME_ID_BITS = 24
FRAME_ID_MASK = (1 << FRAME_ID_BITS) - 1


class PixelCode(NamedTuple):
    """A decoded block: the 32-bit serial code and the frame id modulo 2**24."""

    serial_code: int
    frame_id: int


def serial_code(serial: str) -> int:
    """Map a camera serial to its 32-bit code (see the module docstring)."""
    text = str(serial)
    if text.isascii() and text.isdigit() and len(text) <= 10 and int(text) < (1 << 32):
        return int(text)
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


def crc8(data: bytes) -> int:
    """CRC-8, polynomial x^8 + x^2 + x + 1 (0x07), initial value 0, no reflection."""
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def encode_word(serial: str, frame_id: int) -> int:
    """The 64-bit word for ``(serial, frame_id)``."""
    upper = (serial_code(serial) << FRAME_ID_BITS) | (int(frame_id) & FRAME_ID_MASK)
    return (upper << 8) | crc8(upper.to_bytes(7, "big"))


def block(serial: str, frame_id: int) -> np.ndarray:
    """The 64x64 ``uint8`` block for ``(serial, frame_id)``."""
    word = encode_word(serial, frame_id)
    bits = np.array([(word >> (63 - i)) & 1 for i in range(64)], dtype=np.uint8).reshape(CELLS, CELLS)
    cells = np.where(bits == 1, HIGH, LOW).astype(np.uint8)
    return np.kron(cells, np.ones((CELL, CELL), dtype=np.uint8))


def stamp(image: np.ndarray, serial: str, frame_id: int) -> bool:
    """Write the block into the top-left corner of ``image`` in place.

    ``image`` is a single-channel frame (raw Bayer mosaic or Mono8).  Returns
    ``False``, leaving the image untouched, when it is smaller than the block.
    """
    if image.ndim != 2 or image.shape[0] < BLOCK or image.shape[1] < BLOCK:
        return False
    image[:BLOCK, :BLOCK] = block(serial, frame_id)
    return True


def read_word(image: np.ndarray) -> Optional[int]:
    """Read the raw 64-bit word from a frame (raw, grey or colour); ``None`` if too small."""
    if image.ndim not in (2, 3) or image.shape[0] < BLOCK or image.shape[1] < BLOCK:
        return None
    region = image[:BLOCK, :BLOCK].astype(np.float32)
    if region.ndim == 3:
        region = region.mean(axis=2)
    lo = (CELL - 4) // 2
    centres = region.reshape(CELLS, CELL, CELLS, CELL)[:, lo:lo + 4, :, lo:lo + 4].mean(axis=(1, 3))
    word = 0
    for bit in (centres > THRESHOLD).reshape(-1):
        word = (word << 1) | int(bit)
    return word


def decode(image: np.ndarray) -> Optional[PixelCode]:
    """Decode a frame.  ``None`` for a frame without a valid code (incl. black placeholders)."""
    word = read_word(image)
    if word is None or word == 0:
        return None
    upper, crc = word >> 8, word & 0xFF
    if crc8(upper.to_bytes(7, "big")) != crc:
        return None
    return PixelCode(serial_code=upper >> FRAME_ID_BITS, frame_id=upper & FRAME_ID_MASK)


def is_placeholder(image: np.ndarray) -> bool:
    """True for an all-black block (the recorder's zero frame for a skipped frame id)."""
    word = read_word(image)
    return word == 0 and float(np.asarray(image[:BLOCK, :BLOCK]).max()) <= 16.0


def _selftest() -> None:
    import cv2

    for serial, frame_id in [("24000001", 1), ("4294967295", FRAME_ID_MASK), ("TF47", 77), ("0", 5)]:
        raw = np.full((96, 128), 90, dtype=np.uint8)
        assert stamp(raw, serial, frame_id)
        want = PixelCode(serial_code(serial), frame_id & FRAME_ID_MASK)
        assert decode(raw) == want, (serial, frame_id)
        for conversion in (cv2.COLOR_BAYER_RG2RGB, cv2.COLOR_BAYER_BG2RGB):
            assert decode(cv2.cvtColor(raw, conversion)) == want, (serial, frame_id, conversion)
    zero = np.zeros((96, 128), dtype=np.uint8)
    assert decode(zero) is None and is_placeholder(zero)
    assert decode(np.full((96, 128), 255, dtype=np.uint8)) is None  # bad CRC
    assert not stamp(np.zeros((32, 32), dtype=np.uint8), "1", 1)
    print("pixel_code selftest ok")


if __name__ == "__main__":
    _selftest()
