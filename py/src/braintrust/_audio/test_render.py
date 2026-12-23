import importlib.util
import math
import random
import sys
from array import array
from fractions import Fraction

import pytest
from braintrust._audio import recorder
from braintrust._audio.recorder import Packet, render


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


def test_slow_sleeps_stay_in_proportion_to_the_work(monkeypatch):
    # Windows can round every sleep up to 15.6 ms before Python 3.11.
    monkeypatch.setattr(recorder, "_RENDER_TURN", 0.004)
    clock = Clock(monkeypatch, seconds_per_sample=0.0002 / 160, seconds_per_sleep=0.0156)
    packets = [*stream("input", [100] * 80000, rate=8000), *stream("output", [200] * 80000, rate=8000)]
    render(tuple(packets), ("input", "output"), 0, 10 * 48000)
    asleep = len(clock.pauses) * 0.0156
    assert len(clock.pauses) > 1
    assert asleep < 5 * (clock.now - asleep)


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


@pytest.mark.parametrize("rate", [8000, 16000, 24000, 44100, 48000])
def test_pauses_do_not_change_rendered_audio(monkeypatch, rate):
    clock = Clock(monkeypatch, seconds_per_sample=1)  # Pause at every opportunity.
    rng = random.Random(rate)
    expected = array("h", [0]) * (4800 * 2)
    packets = []
    for channel, (source, start) in enumerate((("input", Fraction(0)), ("output", Fraction(1000, 7)))):
        values = [rng.randrange(-32768, 32768) for _ in range(rate // 12)]
        packets += stream(source, values, rate=rate, start=start)
        for position in range(math.ceil(start), 4800):
            sample, fraction = divmod((position - start) * rate / 48000, 1)
            if sample < len(values):
                following = values[min(sample + 1, len(values) - 1)]
                expected[position * 2 + channel] = values[sample] + math.floor((following - values[sample]) * fraction)
    data, _ = render(tuple(packets), ("input", "output"), 0, 4800)
    assert clock.pauses
    assert data == expected.tobytes()
