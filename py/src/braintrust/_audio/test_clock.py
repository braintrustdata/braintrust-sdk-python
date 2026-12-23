import time

import pytest
from braintrust import logger
from braintrust._audio.clock import SessionClock
from braintrust._audio.session import AudioSessionRecorder
from braintrust.test_helpers import init_test_logger


@pytest.fixture(autouse=True)
def _restore_logger_metadata(monkeypatch):
    # init_test_logger replaces this global; restore it after each test.
    monkeypatch.setattr(logger, "_compute_logger_metadata", logger._compute_logger_metadata)


@pytest.fixture
def clock():
    init_test_logger("audio-tests")
    with logger._internal_with_memory_background_logger():
        yield SessionClock(AudioSessionRecorder(logger.start_span(name="session")))


def _framework_clock(started_ns):
    return lambda: time.monotonic_ns() - started_ns


def test_events_pin_now_to_framework_timestamps(clock):
    read_clock = _framework_clock(time.monotonic_ns() - 5_000_000_000)
    with clock.event(5_000_000_000, read_clock):
        first = clock.now_ms()
    with clock.event(5_250_000_000, read_clock):
        assert clock.now_ms() == pytest.approx(first + 250)
        # Every reading within one event shares its instant.
        assert clock.now_ms() == clock.now_ms()
        assert clock.wall() - clock.wall(first) == pytest.approx(0.25, abs=1e-6)


def test_nested_events_restore_the_outer_instant(clock):
    read_clock = _framework_clock(time.monotonic_ns() - 1_000_000_000)
    with clock.event(1_000_000_000, read_clock):
        outer = clock.now_ns()
        with clock.event(1_500_000_000, read_clock):
            assert clock.now_ns() == outer + 500_000_000
        assert clock.now_ns() == outer


def test_late_delivery_of_the_first_event_does_not_shift_the_timeline(clock, monkeypatch):
    now = clock._recorder.monotonic_ns
    monkeypatch.setattr(time, "monotonic_ns", lambda: now)
    read_clock = _framework_clock(now - 1)
    stamp = read_clock()
    now += 15_000_000  # Windows' clock ticks while the event waits in a queue.
    with clock.event(stamp, read_clock):
        assert clock.now_ns() == 0
    with clock.event(read_clock(), read_clock):
        assert clock.now_ns() == 15_000_000


def test_a_tick_between_clock_reads_does_not_shift_the_timeline(clock, monkeypatch):
    started = clock._recorder.monotonic_ns + 100_000_000
    now = started + 100_000_000
    reads = 0

    def tick_after_second_read():
        nonlocal reads
        reads += 1
        return now if reads <= 2 else now + 15_000_000

    # The first read checks that the framework clock runs; the second starts a sample.
    monkeypatch.setattr(time, "monotonic_ns", tick_after_second_read)
    read_clock = _framework_clock(started)
    with clock.event(1, read_clock):
        assert clock.now_ns() == 100_000_001


def test_events_before_the_framework_clock_starts_do_not_fix_the_offset(clock, monkeypatch):
    now = clock._recorder.monotonic_ns
    monkeypatch.setattr(time, "monotonic_ns", lambda: now)
    now += 1_000
    for unavailable in (None, lambda: 0):
        with clock.event(0, unavailable):
            assert clock.now_ns() == 1_000
            now += 1_000
            # The handling instant is pinned too.
            assert clock.now_ns() == 1_000
        now -= 1_000
    now += 5_000  # The framework clock starts after those events.
    read_clock = _framework_clock(now)
    now += 2_000
    with clock.event(500, read_clock):
        assert clock.now_ns() == 6_500


def test_wall_conversion_round_trips_and_clamps_to_session_start(clock):
    origin = clock.wall(0)
    assert clock.from_wall_ms(origin + 1.5) == pytest.approx(1500, abs=1e-3)
    assert clock.from_wall_ms(origin - 10) == 0


def test_outside_events_now_is_live(clock):
    before = clock.now_ms()
    assert clock.now_ms() >= before >= 0
