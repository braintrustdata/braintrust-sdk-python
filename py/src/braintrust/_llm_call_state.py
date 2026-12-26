"""Tracks whether a Braintrust wrapper is recording the current LLM call."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar


class _Recording:
    """One wrapped call, which accounts for at most one provider span."""

    def __init__(self) -> None:
        self.span_id: int | None = None


_recording: ContextVar[_Recording | None] = ContextVar("braintrust_recording_llm_call", default=None)


@contextmanager
def recording_llm_call(active: bool) -> Iterator[None]:
    """Mark the enclosed provider call as recorded by Braintrust, if ``active``."""
    token = _recording.set(_Recording() if active else None)
    try:
        yield
    finally:
        _recording.reset(token)


def claim_recorded_llm_span(span_id: int) -> bool:
    """Whether this provider span is the one for the call being recorded.

    The first span to ask claims the call. Later spans, such as other calls made while it is in
    flight or by tasks it started, do not. Repeat asks for the same span (one per span processor)
    get the same answer.
    """
    recording = _recording.get()
    if recording is None:
        return False
    if recording.span_id is None:
        recording.span_id = span_id
    return recording.span_id == span_id
