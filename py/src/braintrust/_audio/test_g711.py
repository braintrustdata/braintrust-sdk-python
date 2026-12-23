import struct
import warnings

import pytest
from braintrust._audio.g711 import decode_alaw, decode_ulaw


EVERY_CODE = bytes(range(256))


def samples(pcm):
    return struct.unpack(f"<{len(pcm) // 2}h", pcm)


# Silence, the quietest and loudest steps, and one step in the middle, from ITU-T G.711.
@pytest.mark.parametrize(
    "decode, expected",
    [
        (decode_ulaw, {0xFF: 0, 0x7F: 0, 0xFE: 8, 0x7E: -8, 0x80: 32124, 0x00: -32124, 0xBF: 1980, 0x3F: -1980}),
        (decode_alaw, {0xD5: 8, 0x55: -8, 0xAA: 32256, 0x2A: -32256, 0xC5: 264, 0x45: -264}),
    ],
    ids=["ulaw", "alaw"],
)
def test_decodes_known_values(decode, expected):
    assert dict(zip(expected, samples(decode(bytes(expected))))) == expected


@pytest.mark.parametrize("decode", [decode_ulaw, decode_alaw], ids=["ulaw", "alaw"])
def test_every_code_has_a_mirrored_sample(decode):
    decoded = samples(decode(EVERY_CODE))
    # The top bit is the sign.
    assert [-value for value in decoded[:128]] == list(decoded[128:])
    assert decode(b"") == b""


@pytest.mark.parametrize("decode, name", [(decode_ulaw, "ulaw2lin"), (decode_alaw, "alaw2lin")], ids=["ulaw", "alaw"])
def test_matches_audioop(decode, name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        audioop = pytest.importorskip("audioop", reason="audioop was removed in Python 3.13")
    assert samples(decode(EVERY_CODE)) == struct.unpack("=256h", getattr(audioop, name)(EVERY_CODE, 2))
