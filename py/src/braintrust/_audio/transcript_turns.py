"""Group a connection's transcript fragments into turns.

For providers that send transcripts in small pieces and don't say where a turn
starts or ends. Each speaker is grouped alone, because the two can overlap: a
pause in the times the provider reports ends that speaker's turn.
"""

import time
from dataclasses import dataclass, field
from typing import Any, Literal

from braintrust.logger import Span
from braintrust.span_types import SpanTypeAttribute

from .connection import RECEIVED, SENT
from .schema import SOURCE_ID, TURN_ID, set_links, span_id


# The longest pause within a turn. LiveKit and Pipecat use the same length.
PAUSE_MS = 800

_SPEAKERS = {"user": ("user_turn", SENT), "assistant": ("agent_turn", RECEIVED)}


@dataclass
class _Turn:
    span: Span
    transcript: Span
    text: list[str] = field(default_factory=list)
    # The reported times, and the latest of them.
    start_ms: float | None = None
    end_ms: float | None = None
    last_ms: float | None = None
    received: float = 0.0
    ended: bool = False

    def paused(self, now_ms: float | None) -> bool:
        return now_ms is not None and self.last_ms is not None and now_ms - self.last_ms > PAUSE_MS

    def distance(self, start_ms: float, end_ms: float) -> float:
        """How long the speaker was silent between this turn and a fragment, before or after it."""
        if self.last_ms is None:
            return float("inf")
        first_ms = self.last_ms if self.start_ms is None else self.start_ms
        return max(start_ms - self.last_ms, first_ms - end_ms, 0)


class TranscriptTurns:
    """The turns of one connection, as children of its span. Not thread-safe.

    ``prefix`` starts the provider's own metadata keys. Set ``sources`` to the
    audio sources declared on the span, so that transcripts name only those.
    """

    def __init__(self, span: Span, *, prefix: str, instrumentation: str) -> None:
        self.sources: tuple[str, ...] = ()
        self._span = span
        self._prefix = prefix
        self._instrumentation = instrumentation
        # Each speaker's last two turns, in the order they were said. One that has ended can still get late text.
        self._turns: dict[str, list[_Turn]] = {role: [] for role in _SPEAKERS}

    def add(
        self,
        role: Literal["user", "assistant"],
        text: str | None,
        *,
        start_ms: float | None = None,
        end_ms: float | None = None,
    ) -> None:
        """Add a fragment as it arrives. The times are the provider's, on the connection's own timeline.

        A late fragment joins the turn that its times belong to, or gets its own
        if that isn't one of the speaker's last two.
        """
        if not text:
            return
        start_ms, end_ms = _number(start_ms), _number(end_ms)
        self.advance(start_ms)
        now = time.time()
        turns = self._turns[role]
        turn = self._find(turns, start_ms, end_ms)
        if turn is None:
            turn = self._start(role, now)
            turns.append(turn)
        turn.ended = False
        turn.received = now
        # In delivery order and with the provider's own spacing.
        turn.text.append(text)
        if start_ms is not None:
            turn.start_ms = start_ms if turn.start_ms is None else min(turn.start_ms, start_ms)
        if end_ms is not None:
            turn.end_ms = end_ms if turn.end_ms is None else max(turn.end_ms, end_ms)
        turn.last_ms = max((ms for ms in (turn.last_ms, start_ms, end_ms) if ms is not None), default=None)
        turns.sort(key=lambda turn: float("inf") if turn.last_ms is None else turn.last_ms)
        if len(turns) > 2:
            oldest = turns.pop(0)
            if not oldest.ended:
                self._end(role, oldest)

    @staticmethod
    def _find(turns: list[_Turn], start_ms: float | None, end_ms: float | None) -> _Turn | None:
        """Return the turn that a fragment belongs to, or ``None`` if it starts one."""
        if start_ms is not None:
            end_ms = start_ms if end_ms is None else end_ms
            # The nearest, and the newer one if both are as near.
            nearest = min(reversed(turns), key=lambda turn: turn.distance(start_ms, end_ms), default=None)
            if nearest is not None and nearest.distance(start_ms, end_ms) <= PAUSE_MS:
                return nearest
        # If either has no times there is no pause to see, so the fragment joins a turn that is still open.
        return next(
            (turn for turn in reversed(turns) if not turn.ended and (start_ms is None or turn.last_ms is None)), None
        )

    def advance(self, now_ms: float | None) -> None:
        """End turns that the connection's timeline has left behind."""
        now_ms = _number(now_ms)
        for role, turns in self._turns.items():
            for turn in turns:
                if not turn.ended and turn.paused(now_ms):
                    self._end(role, turn)

    def end(self) -> None:
        """End every open turn, because the connection ended."""
        for role, turns in self._turns.items():
            for turn in turns:
                if not turn.ended:
                    self._end(role, turn)

    def _start(self, role: str, now: float) -> _Turn:
        name, source = _SPEAKERS[role]
        span = self._child(self._span, name, now)
        turn_id = {TURN_ID: span_id(span)}
        span.log(
            metadata={
                **turn_id,
                self._prefix + "turn_grouping": "transcript_pause",
                self._prefix + "turn_pause_ms": PAUSE_MS,
            }
        )
        transcript = self._child(span, "transcript_received", now)
        transcript.log(metadata={**turn_id, **({SOURCE_ID: source} if source in self.sources else {})})
        set_links(transcript, [("generated_by", self._span)])
        return _Turn(span, transcript)

    def _child(self, parent: Span, name: str, now: float) -> Span:
        return parent.start_span(
            name=name,
            type=SpanTypeAttribute.TASK,
            start_time=now,
            set_current=False,
            internal={"instrumentation": self._instrumentation},
        )

    def _end(self, role: str, turn: _Turn) -> None:
        turn.ended = True
        times = {"start_ms": turn.start_ms, "end_ms": turn.end_ms}
        turn.transcript.log(
            output=[{"role": role, "content": "".join(turn.text)}],
            metadata={self._prefix + key: value for key, value in times.items() if value is not None},
        )
        for span in (turn.transcript, turn.span):
            # Logged, because ``end()`` keeps the first end time when a late fragment moves it.
            span.log(metrics={"end": turn.received})
            span.end()


def _number(value: Any) -> float | None:
    return value if isinstance(value, (int, float)) else None
