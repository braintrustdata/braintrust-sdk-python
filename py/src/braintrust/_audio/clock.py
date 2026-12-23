"""Session-relative time for frameworks that stamp events with their own clock."""

from collections.abc import Iterator
from contextlib import contextmanager

from .session import AudioSessionRecorder


class SessionClock:
    """Milliseconds on the session audio timeline.

    Frameworks stamp events with their own monotonic clock and may deliver them
    later, so ``sync`` lines the clocks up from a current reading, not a stamp.
    While an event is handled, "now" is pinned to its stamp, so every operation
    the event opens or closes shares one instant. Outside events, "now" is live.

    Events nest: a nested event restores the outer instant on exit. A clock
    tracks one event at a time, so it must not be shared by concurrent tasks;
    give each concurrently handled stream its own clock or serialize events.
    """

    def __init__(self, recorder: AudioSessionRecorder) -> None:
        self._recorder = recorder
        self._offset_ns: int | None = None
        self._event_ns: int | None = None

    def sync(self, framework_now_ns: int) -> None:
        """Line up the framework's clock with the session, given its current time.

        Only the first running reading counts; a clock reads 0 before it starts.
        """
        if self._offset_ns is None and framework_now_ns > 0:
            self._offset_ns = self._recorder.elapsed_ns() - framework_now_ns

    @contextmanager
    def event(self, timestamp_ns: int) -> Iterator[None]:
        # Before sync, a stamp has no place on the timeline: use handling time.
        event_ns = self._recorder.elapsed_ns() if self._offset_ns is None else timestamp_ns + self._offset_ns
        outer, self._event_ns = self._event_ns, max(0, event_ns)
        try:
            yield
        finally:
            self._event_ns = outer

    def now_ns(self) -> int:
        return self._recorder.elapsed_ns() if self._event_ns is None else self._event_ns

    def now_ms(self) -> float:
        return self.now_ns() / 1_000_000

    def wall(self, offset_ms: float | None = None) -> float:
        """Unix seconds for a session offset (default: now)."""
        offset = self.now_ms() if offset_ms is None else offset_ms
        return self._recorder.to_wall(round(offset * 1_000_000))

    def from_wall_ms(self, seconds: float) -> float:
        """Session offset for Unix seconds, clamped to the session start."""
        return max(0, self._recorder.from_wall(seconds) / 1_000_000)
