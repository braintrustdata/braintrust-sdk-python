"""Record the audio one provider connection sends and receives.

For integrations that trace a connection the application opened itself. The
connection's own span gets one recording, made by ``AudioSessionRecorder``, with
sent and received audio on separate channels. Works from any thread, with or
without an event loop. It never raises into the caller or makes it wait. A
process that exits normally finishes its recordings and waits for them instead.
"""

import asyncio
import atexit
import contextlib
import functools
import logging
import os
import threading
import time
import weakref
from concurrent.futures import Future, wait
from typing import Any

from braintrust.logger import NOOP_SPAN, Span

from .codec import create_stack
from .config import AudioEncoding, AudioRecordingOptions
from .schema import SCHEMA_VERSION
from .session import AudioSessionRecorder
from .worker import background_loop


_log = logging.getLogger(__name__)

SENT, RECEIVED = "provider-input", "provider-output"
_LABELS = {SENT: "Audio sent", RECEIVED: "Audio received"}

# The longest an exiting process waits, for all its recordings together.
_EXIT_TIMEOUT_SECONDS = AudioRecordingOptions().shutdown_timeout_seconds

# Weak, so that a recording nobody finishes doesn't stay in memory.
_started: "set[weakref.ref[ConnectionAudio]]" = set()
_finishing: "set[Future[None]]" = set()
_finishes_at_exit = False


def _finish_at_exit() -> None:
    for started in list(_started):
        audio = started()
        if audio is not None:
            audio.finish()
    # Someone who interrupts the wait wants to leave now.
    with contextlib.suppress(KeyboardInterrupt):
        wait(list(_finishing), timeout=_EXIT_TIMEOUT_SECONDS)


def _forget_parent() -> None:
    # A child has no threads to finish its parent's recordings, and a
    # multiprocessing worker doesn't keep its parent's exit handlers.
    global _finishes_at_exit
    _started.clear()
    _finishing.clear()
    _finishes_at_exit = False


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_parent)


def connection_input(messages: list[dict[str, Any]], *, audio: bool) -> Any:
    """Return the span's ``input``: a list of messages, or a map that leaves room for the recording.

    The recorder adds its files under ``input.audio``, so nothing else may write
    that key. Decide ``audio`` once, from the capture settings, so the shape
    doesn't depend on whether recording worked.
    """
    return {"messages": messages} if audio else messages


def connection_metadata() -> dict[str, Any]:
    """Return what the span of a connection that isn't recorded needs, so its turns can be read as a conversation.

    Call it once the connection is open, which is when its timeline starts, and
    log the result with the first turn. A recording logs its own.
    """
    return {"audio.schema.version": SCHEMA_VERSION, "audio.timeline": {"origin_unix_ms": time.time_ns() // 1_000_000}}


@functools.cache
def _load_encoder() -> None:
    # Tried once per process, because an application may wrap a client for every request.
    try:
        create_stack(AudioEncoding())
    except Exception:
        # The first recording tries again, and warns that it stores raw PCM.
        _log.debug("Could not load the audio encoder during setup", exc_info=True)


class ConnectionAudio:
    """One connection's recording. ``start()`` it once the connection is open."""

    def __init__(self, span: Span, sources: tuple[str, ...]) -> None:
        self._span = span
        self.sources = sources
        self._recorder = AudioSessionRecorder(span, sources=sources)
        span.log(metadata={"audio.sources": {source: {"label": _LABELS[source]} for source in sources}})
        self._loop = background_loop()
        self._owner = os.getpid()
        self._lock = threading.Lock()
        self._finished: Future[None] | None = None
        self._failed = False

    @staticmethod
    def prepare(*, user: bool, agent: bool) -> None:
        """Load the encoder if either direction will be recorded. Call it when setting up tracing.

        The first load in a process can take seconds and holds the GIL, so during a
        call it would stop the application, even from another thread.
        """
        if user or agent:
            _load_encoder()

    @classmethod
    def start(cls, span: Span, *, user: bool, agent: bool) -> "ConnectionAudio | None":
        """Record the opted-in directions onto ``span``, or return ``None`` if there is nothing to record."""
        global _finishes_at_exit
        sources = tuple(source for source, enabled in ((SENT, user), (RECEIVED, agent)) if enabled)
        if not sources or span is NOOP_SPAN:
            return None
        try:
            audio = cls(span, sources)
            _started.add(weakref.ref(audio, _started.discard))
            if not _finishes_at_exit:
                # Exit handlers run newest first. The logger's last flush is already
                # registered, so it comes later and sends what recordings log. A child of
                # ``os.fork()`` still has its parent's handler, and must not wait twice.
                atexit.unregister(_finish_at_exit)
                atexit.register(_finish_at_exit)
                _finishes_at_exit = True
            return audio
        except Exception:
            _log.warning("Could not record a connection's audio; the connection is unaffected", exc_info=True)
            return None

    def sent(self, pcm: bytes, sample_rate_hz: int, channels: int = 1) -> None:
        """Record 16-bit PCM that was just sent."""
        self._add(SENT, pcm, sample_rate_hz, channels)

    def received(self, pcm: bytes, sample_rate_hz: int, channels: int = 1) -> None:
        """Record 16-bit PCM that just arrived."""
        self._add(RECEIVED, pcm, sample_rate_hz, channels)

    def finish(self) -> "Future[None]":
        """Save the rest of the recording in the background. Call it after ending the span.

        Returns at once, so don't make the application wait for the result. The
        future completes when everything is stored or given up, and never fails.
        A recording that is still open when the process exits is finished then, but
        its span is yours to end.
        """
        # A forked child has no thread to finish its copy, and the lock may have been held when it was copied.
        if self._owner != os.getpid():
            finished: Future[None] = Future()
            finished.set_result(None)
            return finished
        with self._lock:
            if self._finished is None:
                self._finished = asyncio.run_coroutine_threadsafe(self._finish(), self._loop)
                _finishing.add(self._finished)
                self._finished.add_done_callback(_finishing.discard)
            return self._finished

    def _add(self, source: str, pcm: bytes, sample_rate_hz: int, channels: int) -> None:
        # A forked child has a copy of the recording, but not the thread that makes it.
        if source not in self.sources or self._owner != os.getpid():
            return
        try:
            # The recorder rejects a message that isn't whole samples. None has been seen; don't lose one over a byte.
            pcm = bytes(pcm[: len(pcm) - len(pcm) % (2 * channels)])
            # The recorder needs arrival times in order, whichever thread they come from.
            with self._lock:
                if self._finished is None:
                    now_ns = self._recorder.elapsed_ns()
                    self._loop.call_soon_threadsafe(self._record, source, pcm, sample_rate_hz, channels, now_ns)
        except Exception:
            self._report_failure()

    def _record(self, source: str, pcm: bytes, sample_rate_hz: int, channels: int, now_ns: int) -> None:
        try:
            self._recorder.record_stream(source, pcm, sample_rate_hz=sample_rate_hz, channels=channels, now_ns=now_ns)
        except Exception:
            self._report_failure()

    async def _finish(self) -> None:
        try:
            # The ended span holds what the connection cost. Deliver it before starting
            # on the last file, in case the process is stopped during that upload.
            sending = asyncio.get_running_loop().run_in_executor(None, self._send_span)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(sending, _EXIT_TIMEOUT_SECONDS)
            await self._recorder.finish()
        except Exception:
            self._report_failure()

    def _send_span(self) -> None:
        try:
            self._span.flush()
        except Exception:
            # This sends everything the application has logged, so the error may not be about this connection.
            _log.warning("Could not send some logged data to Braintrust", exc_info=True)

    def _report_failure(self) -> None:
        # A failure can repeat for every message, so warn once.
        level = logging.DEBUG if self._failed else logging.WARNING
        self._failed = True
        _log.log(level, "Could not record part of a connection's audio; the connection is unaffected", exc_info=True)
