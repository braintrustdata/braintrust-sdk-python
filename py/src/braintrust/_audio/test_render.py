import importlib.util
import math
import random
import subprocess
import sys
from array import array
from fractions import Fraction
from types import ModuleType

import pytest
from braintrust._audio import recorder
from braintrust._audio.recorder import Packet, render


@pytest.fixture
def loop(monkeypatch):
    """Render as an app that has not loaded NumPy does."""
    monkeypatch.delitem(sys.modules, "numpy", raising=False)


@pytest.fixture
def numpy():
    """Render as an app that has loaded NumPy does. Only ``test_audio_numpy`` installs it."""
    return pytest.importorskip("numpy")


class Clock:
    """Stand in for ``time``, where only decoding audio and slow sleeps take any."""

    def __init__(self, monkeypatch, *, seconds_per_sample, seconds_per_sleep=0.0):
        self.now = 0.0
        self.pauses = []
        self.seconds_per_sleep = seconds_per_sleep
        decode = recorder._samples

        def decode_slowly(data):
            self.now += len(data) // 2 * seconds_per_sample
            return decode(data)

        monkeypatch.setattr(recorder, "_samples", decode_slowly)
        monkeypatch.setattr(recorder, "time", self, raising=False)

    def perf_counter(self):
        return self.now

    def sleep(self, seconds):
        self.pauses.append((self.now, seconds))
        self.now += self.seconds_per_sleep


def stream(source, values, *, rate, start=Fraction(0)):
    """Split mono samples into contiguous 20 ms packets."""
    size = rate // 50
    return [
        Packet(source, array("h", values[i : i + size]).tobytes(), rate, 1, start + Fraction(i * 48000, rate))
        for i in range(0, len(values), size)
    ]


def two_speakers(rate):
    """Return 100 ms of packets for two speakers who both pause briefly, and their exact audio."""
    rng = random.Random(rate)
    expected = array("h", [0]) * (4800 * 2)
    packets = []
    for channel, (source, start) in enumerate((("input", Fraction(0)), ("output", Fraction(1000, 7)))):
        while start < 4800:
            values = [rng.randrange(-32768, 32768) for _ in range(rate // 25)]
            packets += stream(source, values, rate=rate, start=start)
            end = start + 1920
            for position in range(math.ceil(start), min(4800, math.ceil(end))):
                sample, fraction = divmod((position - start) * rate / 48000, 1)
                following = values[min(sample + 1, len(values) - 1)]
                expected[position * 2 + channel] = values[sample] + math.floor((following - values[sample]) * fraction)
            start = end + Fraction(1, 3)
    return tuple(packets), expected.tobytes()


@pytest.mark.usefixtures("loop")
def test_rendering_a_long_segment_pauses_for_the_event_loop(monkeypatch):
    # Each 20 ms packet takes 0.2 ms.
    clock = Clock(monkeypatch, seconds_per_sample=0.0002 / 160)
    packets = [*stream("input", [100] * 40000, rate=8000), *stream("output", [200] * 40000, rate=8000)]
    render(tuple(packets), ("input", "output"), 0, 5 * 48000)
    # Sleeping for zero seconds takes the interpreter lock back before the event
    # loop can use it.
    assert all(seconds > 0 for _, seconds in clock.pauses)
    times = [0, *(now for now, _ in clock.pauses), clock.now]
    assert max(after - before for before, after in zip(times, times[1:])) < recorder._RENDER_TURN + 0.0005
    assert len(clock.pauses) <= clock.now / recorder._RENDER_TURN  # Pausing for every packet would slow rendering.


@pytest.mark.parametrize(
    "platform, version, turn",
    [("win32", (3, 10), 0.004), ("win32", (3, 11), 0.001), ("linux", (3, 10), 0.001), ("darwin", (3, 10), 0.001)],
)
def test_turns_are_longer_only_where_sleeps_are_slow(monkeypatch, platform, version, turn):
    spec = importlib.util.find_spec(recorder.__name__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(sys, "version_info", version)
    spec.loader.exec_module(module)
    assert module._RENDER_TURN == turn


@pytest.mark.usefixtures("loop")
def test_slow_sleeps_stay_in_proportion_to_the_work(monkeypatch):
    # Windows can round every sleep up to 15.6 ms before Python 3.11.
    monkeypatch.setattr(recorder, "_RENDER_TURN", 0.004)
    clock = Clock(monkeypatch, seconds_per_sample=0.0002 / 160, seconds_per_sleep=0.0156)
    packets = [*stream("input", [100] * 80000, rate=8000), *stream("output", [200] * 80000, rate=8000)]
    render(tuple(packets), ("input", "output"), 0, 10 * 48000)
    asleep = len(clock.pauses) * 0.0156
    assert len(clock.pauses) > 1
    assert asleep < 5 * (clock.now - asleep)


@pytest.mark.usefixtures("loop")
def test_turns_do_not_depend_on_how_long_sleeps_take(monkeypatch):
    # A sleep also waits for a busy app to give the interpreter lock back. Working
    # for longer after a long one would put the app further behind each time.
    packets = [*stream("input", [100] * 40000, rate=8000), *stream("output", [200] * 40000, rate=8000)]
    pauses = []
    for seconds_per_sleep in (0, 0.005, 0.1):
        with monkeypatch.context() as patch:
            clock = Clock(patch, seconds_per_sample=0.0002 / 160, seconds_per_sleep=seconds_per_sleep)
            render(tuple(packets), ("input", "output"), 0, 5 * 48000)
        pauses.append([now - index * seconds_per_sleep for index, (now, _) in enumerate(clock.pauses)])
    assert pauses[0]
    assert pauses[1] == pytest.approx(pauses[0])
    assert pauses[2] == pytest.approx(pauses[0])


@pytest.mark.usefixtures("loop")
@pytest.mark.parametrize("rate", [8000, 16000, 24000, 44100, 48000])
def test_pauses_do_not_change_rendered_audio(monkeypatch, rate):
    clock = Clock(monkeypatch, seconds_per_sample=1)  # Pause at every opportunity.
    packets, expected = two_speakers(rate)
    data, _ = render(packets, ("input", "output"), 0, 4800)
    assert clock.pauses
    assert data == expected


@pytest.mark.parametrize("rate", [8000, 16000, 24000, 44100, 48000])
def test_numpy_renders_exact_audio(numpy, monkeypatch, rate):
    monkeypatch.setattr(recorder, "_samples", lambda data: pytest.fail("The loop rendered this"))
    packets, expected = two_speakers(rate)
    data, channels = render(packets, ("input", "silent", "output"), 0, 4800)
    samples = numpy.frombuffer(data, dtype="<i2").reshape(-1, 3)
    assert samples[:, [0, 2]].tobytes() == expected
    assert not samples[:, 1].any()
    assert [channel.sources for channel in channels] == [("input",), (), ("output",)]


def random_packets(rng):
    """Speakers with odd offsets, gaps, overlaps and changes of format."""
    packets = []
    for source in ("input", "output"):
        start = Fraction(rng.randrange(4000), rng.choice([1, 7, 62500]))
        rate, channels = 0, 0
        for _ in range(40):
            if not rate or rng.random() < 0.05:
                rate = rng.choice([8000, 11025, 16000, 24000, 44100, 48000, 96000])
                channels = rng.choice([1, 2, 3])
            count = rng.choice([1, 2, rate // 100, rate // 50, rate // 5])
            data = rng.choice([rng.randbytes, lambda size: b"\x00\x80" * (size // 2)])(count * channels * 2)
            packets.append(Packet(source, data, rate, channels, start))
            start = max(Fraction(0), packets[-1].end + rng.choice([0, 0, 0, 0, Fraction(1, 3), -200, 3000]))
    return tuple(sorted(packets, key=lambda packet: packet.start))


@pytest.mark.parametrize("seed", range(50))
def test_audio_is_the_same_with_and_without_numpy(numpy, monkeypatch, seed):
    rng = random.Random(seed)
    first = rng.randrange(5000)
    segment = random_packets(rng), ("input", "output"), first, first + rng.choice([1, 9000, 90000])
    with monkeypatch.context() as patch:
        patch.setattr(recorder, "_samples", lambda data: pytest.fail("The loop rendered this"))
        actual = render(*segment)
    monkeypatch.delitem(sys.modules, "numpy")
    assert actual == render(*segment)


def test_long_speech_has_no_seams_with_numpy(numpy, monkeypatch):
    # NumPy mixes about a second at a time.
    rng = random.Random(0)
    packets = stream("input", [rng.randrange(-32768, 32768) for _ in range(28000)], rate=8000)
    segment = tuple(packets), ("input",), 0, 168000
    actual = render(*segment)
    monkeypatch.delitem(sys.modules, "numpy")
    assert actual == render(*segment)


def test_offsets_too_fine_for_numpy_render_the_same_audio(numpy, monkeypatch):
    # Exact positions for this offset do not fit in 64 bits.
    packets = stream("input", list(range(0, 32000, 10)), rate=16000, start=Fraction(1, 10**15 + 37))
    segment = tuple(packets), ("input",), 0, 9600
    actual = render(*segment)
    monkeypatch.delitem(sys.modules, "numpy")
    assert actual == render(*segment)


def test_numpy_also_pauses_for_the_event_loop(numpy, monkeypatch):
    # Frames that each arrive a little late cannot be joined, so NumPy gets them
    # one at a time and spends much of its time holding the interpreter lock.
    monkeypatch.setattr(recorder, "_RENDER_TURN", 0.001)  # Python 3.10 on Windows uses longer turns.
    clock = Clock(monkeypatch, seconds_per_sample=0)
    monkeypatch.setattr(clock, "perf_counter", lambda: setattr(clock, "now", clock.now + 0.0004) or clock.now)
    packets = [Packet("input", bytes(320), 16000, 1, Fraction(index * 481)) for index in range(100)]
    render(tuple(packets), ("input",), 0, 48100)
    assert len(clock.pauses) > 10
    assert all(seconds > 0 for _, seconds in clock.pauses)


@pytest.mark.parametrize("module", [None, ModuleType("numpy")], ids=["blocked", "unusable"])
def test_a_broken_numpy_does_not_lose_audio(monkeypatch, module):
    packets, expected = two_speakers(16000)
    monkeypatch.setitem(sys.modules, "numpy", module)
    data, _ = render(packets, ("input", "output"), 0, 4800)
    assert data == expected


def test_numpy_failing_partway_does_not_lose_audio(numpy, monkeypatch):
    # Each speaker has three stretches of audio. This fails on the third.
    packets, expected = two_speakers(16000)
    arange, calls = numpy.arange, []

    def fail_later(*args, **kwargs):
        calls.append(args)
        if len(calls) % 3 == 0:
            raise MemoryError
        return arange(*args, **kwargs)

    monkeypatch.setattr(numpy, "arange", fail_later)
    data, channels = render(packets, ("input", "output"), 0, 4800)
    assert len(calls) == 6
    assert data == expected
    assert [channel.sources for channel in channels] == [("input",), ("output",)]


def test_rendering_does_not_load_numpy():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from fractions import Fraction
from braintrust._audio.recorder import Packet, render
render((Packet("input", bytes(960), 24000, 1, Fraction(0)),), ("input",), 0, 960)
assert "numpy" not in sys.modules
""",
        ],
        check=True,
    )
