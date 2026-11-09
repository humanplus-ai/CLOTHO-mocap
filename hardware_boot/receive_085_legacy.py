"""Original 341-byte float32 protocol and its 12 -> 11 sensor selection.

This retains the original data conversion, not the old busy-wait or shutdown
bugs. The undocumented final checksum byte is not verified by the old code.
"""

from dataclasses import dataclass
import struct
import time

import numpy as np

from hardware_boot import receive_085_COM as receiver


@dataclass
class LegacyFrame:
    data: np.ndarray
    valid: np.ndarray
    received_at: float
    raw: bytes
    link: str = "combined"


def decode_legacy_frame(binary_data, received_at=None):
    frame = bytes(binary_data)
    if len(frame) != 341 or frame[:2] != b"\xff\xfe":
        raise ValueError("Invalid legacy frame header/size")
    # Original layout: 2-byte header, u16 length, 12*(3f acc + 4f xyzw), checksum.
    values = np.asarray(struct.unpack_from("<84f", frame, 4), dtype=np.float32).reshape(12, 7)
    data = values[[i for i in range(12) if i != 9]][:, [0, 1, 2, 6, 3, 4, 5]].copy()
    valid = np.isfinite(data).all(axis=1) & (np.square(data[:, 3:]).sum(axis=1) >= 1e-3)
    if not valid.all():
        raise ValueError("Legacy frame contains invalid acceleration/quaternion")
    return LegacyFrame(data, valid, time.monotonic() if received_at is None else received_at, frame)


class LegacyFrameParser(receiver.FrameParser):
    header = b"\xff\xfe"
    frame_size = 341
    decode = staticmethod(decode_legacy_frame)


class LegacyFrameRouter(receiver.FrameRouter):
    def push(self, frame):
        with receiver._buffer_lock:
            self.publish_pair(frame.data[:6], frame.data[6:], frame.received_at)
        return True
