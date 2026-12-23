"""Decode G.711 telephone audio to 16-bit PCM.

G.711 stores each sample in one byte, as mu-law or A-law, so a 256-entry table
holds every value it can take. Python's ``audioop`` did this until 3.13.
"""

import struct


def _ulaw_sample(code: int) -> int:
    code ^= 0xFF
    magnitude = ((((code & 0x0F) << 3) + 0x84) << ((code & 0x70) >> 4)) - 0x84
    return -magnitude if code & 0x80 else magnitude


def _alaw_sample(code: int) -> int:
    code ^= 0x55
    segment = (code & 0x70) >> 4
    magnitude = ((code & 0x0F) << 4) + 8
    if segment:
        magnitude = (magnitude + 0x100) << (segment - 1)
    return magnitude if code & 0x80 else -magnitude


_ULAW = [struct.pack("<h", _ulaw_sample(code)) for code in range(256)]
_ALAW = [struct.pack("<h", _alaw_sample(code)) for code in range(256)]


def decode_ulaw(data: bytes) -> bytes:
    """Return mu-law audio as little-endian 16-bit PCM."""
    return b"".join(map(_ULAW.__getitem__, data))


def decode_alaw(data: bytes) -> bytes:
    """Return A-law audio as little-endian 16-bit PCM."""
    return b"".join(map(_ALAW.__getitem__, data))
