"""Decode RoboTwin / XPolicyLab camera buffers to RGB.

Stored image bits come in two byte formats (see ``RoboTwin/data/decode_image_bit.py``
and ``XPolicyLab.utils.process_data``):

* **legacy**: an RGB array handed straight to ``cv2.imencode``. The bytes are
  channel-reversed against the JPEG standard, so ``cv2.imdecode`` already
  returns RGB.
* **standard**: a conforming JPEG stamped with a ``COM`` segment holding
  ``XPL-RGB1``. ``cv2.imdecode`` returns BGR and needs one swap.

This is a compact port of that decoder for single buffers; the marker walk is
the same. ``tests/test_data.py`` compares it with the reference implementation.
"""

from __future__ import annotations

import cv2
import numpy as np

_RGB_MARKER_PAYLOAD = b"XPL-RGB1"
_SOI, _EOI, _SOS, _COM, _TEM = 0xD8, 0xD9, 0xDA, 0xFE, 0x01


def has_rgb_marker(buf: bytes) -> bool:
    """Whether a JPEG buffer carries the ``XPL-RGB1`` COM segment in its header."""
    size = len(buf)
    if size < 4 or buf[0] != 0xFF or buf[1] != _SOI:
        return False
    offset = 2
    while offset + 4 <= size:
        if buf[offset] != 0xFF:
            return False
        marker = buf[offset + 1]
        if marker == 0xFF:  # fill byte ahead of the real marker
            offset += 1
            continue
        if marker == 0x00 or marker == _SOS:  # stuffed byte / start of entropy-coded data
            return False
        if marker in (_TEM, _SOI, _EOI) or 0xD0 <= marker <= 0xD7:  # markers without a length
            offset += 2
            continue
        length = (buf[offset + 2] << 8) | buf[offset + 3]
        if length < 2:
            return False
        if marker == _COM and bytes(buf[offset + 4 : offset + 2 + length]) == _RGB_MARKER_PAYLOAD:
            return True
        offset += 2 + length
    return False


def decode_image(buf) -> np.ndarray:
    """One encoded camera buffer (bytes / ``np.bytes_`` / uint8 array) -> ``(H, W, 3)`` uint8 RGB."""
    if isinstance(buf, np.ndarray):
        buf = buf.item() if buf.dtype.kind in "SU" and buf.ndim == 0 else buf.tobytes()
    if isinstance(buf, str):
        buf = buf.encode("utf-8")
    buf = bytes(buf).rstrip(b"\0")  # fixed-width HDF5 byte columns pad the tail with NUL
    image = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed to decode an image buffer of {len(buf)} bytes")
    if has_rgb_marker(buf):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image
