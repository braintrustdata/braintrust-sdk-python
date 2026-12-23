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


def test_events_pin_now_to_framework_timestamps(clock):
    clock.sync(5_000_000_000)
    with clock.event(5_000_000_000):
        first = clock.now_ms()
    with clock.event(5_250_000_000):
        assert clock.now_ms() == pytest.approx(first + 250)
        # Every reading within one event shares its instant.
        assert clock.now_ms() == clock.now_ms()
    assert clock.now_ms() < first + 250


def test_nested_events_restore_the_outer_instant(clock):
    clock.sync(1_000_000_000)
    with clock.event(1_000_000_000):
        outer = clock.now_ns()
        with clock.event(1_500_000_000):
            assert clock.now_ns() == outer + 500_000_000
        assert clock.now_ns() == outer


def test_late_delivery_of_the_first_event_does_not_shift_the_timeline(clock, monkeypatch):
    origin = clock._recorder.monotonic_ns
    # The first event is stamped 100 ms into the session and handled 15 ms later.
    monkeypatch.setattr(time, "monotonic_ns", lambda: origin + 115_000_000)
    clock.sync(65_000_000)
    with clock.event(50_000_000):
        assert clock.now_ns() == 100_000_000
    # Later readings do not move the timeline.
    clock.sync(1)
    with clock.event(65_000_000):
        assert clock.now_ns() == 115_000_000


def test_events_before_the_framework_clock_starts_use_their_handling_time(clock, monkeypatch):
    origin = clock._recorder.monotonic_ns
    monkeypatch.setattr(time, "monotonic_ns", lambda: origin + 1_000)
    clock.sync(0)
    with clock.event(0):
        assert clock.now_ns() == 1_000
    monkeypatch.setattr(time, "monotonic_ns", lambda: origin + 8_000)
    clock.sync(2_000)
    with clock.event(500):
        assert clock.now_ns() == 6_500


def test_wall_conversion_round_trips_and_clamps_to_session_start(clock):
    origin = clock.wall(0)
    assert clock.from_wall_ms(origin + 1.5) == pytest.approx(1500, abs=1e-3)
    assert clock.from_wall_ms(origin - 10) == 0


def test_outside_events_now_is_live(clock):
    before = clock.now_ms()
    assert clock.now_ms() >= before >= 0
