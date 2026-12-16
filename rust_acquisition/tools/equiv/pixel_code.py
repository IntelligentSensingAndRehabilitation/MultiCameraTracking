"""Frame identity block code (plan §6.5 item 5): adapter to the oracle's definition.

Synthetic frames carry ``(serial, frame_id)`` in a 64×64-pixel block in the
top-left corner (8×8 cells, two grey levels). **The layout is owned by WP02 and
defined once, in ``rust_acquisition/oracle/pixel_code.py``**; ``fake_pyspin`` and
the Rust ``ScriptedSpin``/``SynthSpin`` stamp it. This module loads that file by
path and gives ``video_equiv`` a small, stable interface, so there is no second
copy of the layout to drift:

* :meth:`Codec.serial_tag` – the number a camera's frames carry for its serial;
* :meth:`Codec.decode` – ``PixelCode(serial_tag, frame_id)`` or ``None``;
* :meth:`Codec.is_black` – the plan's placeholder rule, max pixel ≤ 3 over the
  **whole frame** (stricter than the oracle module's own block test);
* :attr:`Codec.frame_id_mod` – frame ids are carried modulo this (2**24).

``--pixel-code-module FILE`` / ``$MCT_PIXEL_CODE_MODULE`` substitute another
implementation with the oracle module's functions (``serial_code``, ``decode``,
``stamp``, ``FRAME_ID_BITS``).
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any, NamedTuple, Optional

from .common import RUST_ACQ_DIR, EquivError

#: The authoritative definition (WP02).
ORACLE_MODULE = RUST_ACQ_DIR / "oracle" / "pixel_code.py"
#: Largest pixel value a decoded placeholder may have (plan §6.5 item 4).
BLACK_MAX = 3


class PixelCode(NamedTuple):
    serial_tag: int
    frame_id: int


class Codec:
    """The pixel code as ``video_equiv`` uses it, backed by a definition module."""

    def __init__(self, module: Any, source: Path):
        self._m = module
        self.source = source
        self.frame_id_mod = 1 << int(module.FRAME_ID_BITS)

    def serial_tag(self, serial: str) -> int:
        return int(self._m.serial_code(str(serial)))

    def decode(self, frame: Any) -> Optional[PixelCode]:
        """Decode a decoded video frame (BGR or grey); ``None`` without a valid code."""
        if frame is None:
            return None
        code = self._m.decode(frame)
        return None if code is None else PixelCode(int(code.serial_code), int(code.frame_id))

    def is_black(self, frame: Any, limit: int = BLACK_MAX) -> bool:
        return frame is not None and int(frame.max()) <= limit

    def stamp(self, raw: Any, serial: str, frame_id: int) -> Any:
        """Stamp a raw (Bayer or Mono) frame in place and return it."""
        if not self._m.stamp(raw, str(serial), int(frame_id)):
            raise EquivError(f"frame of shape {getattr(raw, 'shape', None)} is too small for the pixel code")
        return raw


_CACHE: dict = {}


def load(path: Optional[str] = None) -> Codec:
    """The codec for ``path``, ``$MCT_PIXEL_CODE_MODULE`` or the oracle's module."""
    source = Path(path or os.environ.get("MCT_PIXEL_CODE_MODULE") or ORACLE_MODULE).resolve()
    if source in _CACHE:
        return _CACHE[source]
    if not source.is_file():
        raise EquivError(f"pixel-code definition not found: {source} (WP02 owns oracle/pixel_code.py)")
    spec = importlib.util.spec_from_file_location(f"mct_pixel_code_{abs(hash(str(source)))}", source)
    if spec is None or spec.loader is None:
        raise EquivError(f"cannot load pixel-code module {source}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as e:
        raise EquivError(f"cannot load pixel-code module {source}: {type(e).__name__}: {e}") from e
    missing = [n for n in ("serial_code", "decode", "stamp", "FRAME_ID_BITS") if not hasattr(module, n)]
    if missing:
        raise EquivError(f"pixel-code module {source} lacks {missing}")
    _CACHE[source] = Codec(module, source)
    return _CACHE[source]
