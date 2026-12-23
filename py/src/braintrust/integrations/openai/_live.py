"""Trace direct GPT-Live sessions opened with ``client.live.connect()``.

Each WebSocket connection is one ``openai.live`` model operation, billed by the
second. Each backend response OpenAI runs for the session is a nested
``openai.live.response``, billed by token. OpenAI sends transcripts in fragments
and reports no turns, so each speaker's fragments are grouped by the pauses
between them. It reports nothing about what the caller heard.

The provider connection stays the application's own object. Its public methods
are observed in place, so events, exceptions and types reach the application
unchanged, and observation errors are logged instead of raised.
"""

import atexit
import base64
import contextlib
import contextvars
import functools
import json
import logging
import os
import queue
import re
import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlsplit

from braintrust._audio.connection import ConnectionAudio, connection_input, connection_metadata
from braintrust._audio.g711 import decode_alaw, decode_ulaw
from braintrust._audio.transcript_turns import TranscriptTurns
from braintrust.integrations.utils import (
    _image_attachment_from_base64,
    _metered_duration_metrics,
    _resolve_audio_attachment_options,
    _ServedServiceTierTracker,
    _service_tier_metadata,
    _try_to_dict,
)
from braintrust.logger import NOOP_SPAN, Span, current_span
from braintrust.span_types import SpanTypeAttribute
from wrapt import ObjectProxy

from .tracing import (
    _INSTRUMENTATION,
    _RESPONSE_TOOL_ITEM_INPUT_KEYS,
    _RESPONSES_RESULT_METADATA_KEYS,
    _parse_metrics_from_usage,
    _response_tool_span_error,
    _response_tool_span_input,
    _response_tool_span_metadata,
    _response_tool_span_name,
    _response_tool_span_output,
    start_span,
)


_log = logging.getLogger(__name__)

# Delegations, context and errors kept per connection. Later ones are counted
# as omitted.
_MAX_RECORDS = 256

# Client events kept while no WebSocket is open. The OpenAI client limits its own
# queue to 1 MiB by default, so this is reached only if a new session stays silent.
_MAX_QUEUED_BYTES = 2 * 1024 * 1024

_INCOMPLETE = "contrib.openai.incomplete"
_LIVE = "contrib.openai.live."

_DEFAULT_AUDIO_FORMAT = {"type": "audio/pcm", "rate": 24000}
# GPT-Live audio is mono. Each format's decoder returns 16-bit PCM.
_AUDIO_DECODERS = {"audio/pcm": bytes, "audio/pcmu": decode_ulaw, "audio/pcma": decode_alaw}

_INPUT_AUDIO = "session.input_audio.append"
_CONTEXT_EVENTS = {
    "session.commentary.append": "commentary",
    "session.thinking.append": "thinking",
    "session.instructions.append": "instructions",
}
_TRANSCRIPTS: dict[Any, Literal["user", "assistant"]] = {
    "session.input_transcript.delta": "user",
    "session.output_transcript.delta": "assistant",
}
# Text of an unfinished output item. OpenAI repeats it whole when the item is done.
_ITEM_TEXT_EVENTS = {
    "response.output_text.delta",
    "response.function_call_arguments.delta",
    "response.mcp_call_arguments.delta",
    "response.code_interpreter_call_code.delta",
}
# Events that show OpenAI running a tool, such as ``response.web_search_call.searching``.
# It reports ``in_progress`` when it starts writing the call, and an MCP call has
# nothing later until its result, so ``_log_tool()`` also checks its arguments.
_TOOL_RUNNING_EVENT = re.compile(r"response\.(mcp_call\.\w+|\w+_call\.(?!in_progress)\w+)")
_TOOL_RESULT_KEYS = ("output", "outputs", "result", "results", "error")
_CONTEXT_ACKNOWLEDGEMENTS = {f"session.{kind}.appended" for kind in _CONTEXT_EVENTS.values()}
_TERMINAL_RESPONSE_STATUSES = {"completed", "failed", "incomplete", "cancelled"}
# The application runs function and computer calls, so their execution isn't ours to observe.
_HOSTED_TOOL_ITEMS = _RESPONSE_TOOL_ITEM_INPUT_KEYS.keys() - {"function_call", "computer_call"}

# Audio and other binary data as base64, on one line or wrapped. Line breaks can
# also be escaped, in JSON text. A provider error can quote a rejected event.
_ENCODED_DATA = re.compile(
    r"[A-Za-z0-9+/=_-]{100,}"
    r"|[A-Za-z0-9+/=_-]{40,}(?:(?:\s|\\[rn])+[A-Za-z0-9+/=_-]{40,})+(?:(?:\s|\\[rn])+[A-Za-z0-9+/=_-]+)?"
)


def _scrub(value: Any) -> Any:
    return _ENCODED_DATA.sub("<omitted>", value) if isinstance(value, str) else value


def _isolated(method):
    """Run an observer under the connection's lock and keep its errors away from the application.

    A forked child inherits its parent's traces, and anything it logged would end
    or bill a span that the parent still has open, so it records nothing.
    """

    @functools.wraps(method)
    def observe(self, *args, **kwargs):
        if self._owner not in (None, os.getpid()):
            return None
        try:
            with self._lock:
                return method(self, *args, **kwargs)
        except Exception:
            self._report_failure()
            return None

    return observe


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return _scrub(content)
    parts = content if isinstance(content, list) else ()
    return "".join(_scrub(part.get("text")) or "" for part in parts if isinstance(part, dict))


def _text_only(value: Any) -> Any:
    """Keep the text of an item the application sent; name other parts without their data."""
    if isinstance(value, str):
        return _scrub(value)
    if isinstance(value, list):
        return [_text_only(part) for part in value]
    if isinstance(value, dict) and isinstance(value.get("text"), str):
        return {"type": _scrub(value.get("type")), "text": _scrub(value["text"])}
    return {"type": _scrub(value.get("type")) if isinstance(value, dict) else type(value).__name__, "omitted": True}


def _server(url: Any) -> str:
    """Reduce a URL to its scheme, host and port. Any other part can hold a credential."""
    with contextlib.suppress(ValueError):
        parts = urlsplit(str(url))
        # Reading the port also checks it.
        if parts.scheme and parts.hostname and parts.port != 0:
            return f"{parts.scheme}://{parts.netloc.rpartition('@')[2]}"
    return "<omitted>"


def _tools_metadata(tools: Any) -> list[Any]:
    # Remote MCP tools can carry credentials.
    return [
        {
            key: _server(value) if key == "server_url" and value is not None else value
            for key, value in tool.items()
            if key not in ("authorization", "headers")
        }
        for tool in tools or ()
        if isinstance(tool, dict)
    ]


def _client_event(event: dict[str, Any]) -> dict[str, Any] | None:
    """Reduce a client event to what tracing records, or ``None`` when that is nothing."""
    kind = event.get("type")
    if kind == _INPUT_AUDIO:
        return {"type": kind, "audio": event.get("audio")}
    if kind == "session.start":
        return {"type": kind, "session": _requested_session(_try_to_dict(event.get("session")))}
    if kind in _CONTEXT_EVENTS:
        record = {"type": _CONTEXT_EVENTS[kind], "content": _text_only(event.get("content"))}
        if event.get("delegation_id"):
            record["delegation_id"] = event["delegation_id"]
        return {"type": kind, "event_id": event.get("event_id"), "record": record}
    if kind == "response.item.create":
        item = _try_to_dict(event.get("item"))
        item = item if isinstance(item, dict) else {}
        record = {key: item[key] for key in ("type", "role", "call_id") if item.get(key)}
        record.update({key: _text_only(item[key]) for key in ("content", "output") if item.get(key) is not None})
        return {"type": kind, "record": record}
    return None


def _requested_session(config: Any) -> dict[str, Any]:
    """The parts of a requested configuration that ``_Session._configure()`` reads."""
    if not isinstance(config, dict):
        return {}
    audio = config.get("audio") or {}
    delegation = config.get("delegation") or {}
    backend = delegation.get("responses") or {}
    return {
        **{key: config[key] for key in ("model", "instructions", "speech_eagerness") if config.get(key)},
        "input": [
            {"role": item.get("role"), "content": _message_text(item.get("content"))}
            for item in config.get("input") or ()
        ],
        "audio": {"format": audio.get("format"), "output": {"voice": (audio.get("output") or {}).get("voice")}},
        "delegation": {
            "type": delegation.get("type"),
            "responses": {
                **{key: backend[key] for key in ("model", "instructions", "service_tier") if backend.get(key)},
                "tools": _tools_metadata(backend.get("tools")),
            }
            if backend
            else None,
        },
    }


@dataclass
class _Response:
    """One backend response that OpenAI runs for the session."""

    span: Span
    tier: _ServedServiceTierTracker
    started: float
    items: dict[Any, dict[str, Any]] = field(default_factory=dict)
    # When each unfinished output item started, and the text received for it.
    pending: dict[Any, tuple[float, list[str]]] = field(default_factory=dict)
    # Output items with a ``_TOOL_RUNNING_EVENT``.
    running: set[Any] = field(default_factory=set)
    first_content: bool = False
    ended: bool = False


class _Session:
    """One WebSocket connection's ``openai.live`` span and what it has reported so far."""

    def __init__(self, span: Span, *, capture_user_audio: bool, capture_agent_audio: bool) -> None:
        self.span = span
        self.capture_user_audio = capture_user_audio
        self.capture_agent_audio = capture_agent_audio
        self.audio: ConnectionAudio | None = None
        self.audio_format: dict[str, Any] = _DEFAULT_AUDIO_FORMAT
        self.session_id: str | None = None
        self.messages: list[dict[str, Any]] = []
        self.turns = TranscriptTurns(span, prefix=_LIVE, instrumentation=_INSTRUMENTATION)
        # Logged with the first turn. A session without turns isn't shown as a conversation.
        self.conversation: dict[str, Any] | None = None
        self.backend: dict[str, Any] = {}
        self.delegations: dict[str, dict[str, Any]] = {}
        self.context: list[dict[str, Any]] = []
        self.context_by_event_id: dict[str, dict[str, Any]] = {}
        self.errors: list[dict[str, Any]] = []
        self.last_error: str | None = None
        self.omitted = 0
        self.unmatched = 0
        self.usage: dict[str, Any] = {}
        self.responses: dict[str, _Response] = {}
        self.active_response: dict[str | None, _Response] = {}
        self.started = False
        self.ended = False

    def start_audio(self) -> None:
        self.audio = ConnectionAudio.start(self.span, user=self.capture_user_audio, agent=self.capture_agent_audio)
        if self.audio is None:
            self.conversation = connection_metadata()
        else:
            self.turns.sources = self.audio.sources

    def _decode(self, encoded: str) -> tuple[bytes, int]:
        """Return mono 16-bit PCM and its sample rate."""
        decode = _AUDIO_DECODERS[self.audio_format["type"]]
        return decode(base64.b64decode(encoded)), self.audio_format["rate"]

    def _log_input(self, messages: list[dict[str, Any]]) -> None:
        if messages:
            audio = self.capture_user_audio or self.capture_agent_audio
            self.span.log(input=connection_input(messages, audio=audio))

    # Client events

    def sent(self, event: dict[str, Any]) -> None:
        """Record a client event reduced by ``_client_event()``."""
        if self.ended:
            return
        kind = event["type"]
        if kind == _INPUT_AUDIO:
            if self.audio is not None and self.capture_user_audio:
                self.audio.sent(*self._decode(event["audio"]))
        elif kind == "session.start":
            self._configure(event["session"])
        elif self._remember(self.context, event["record"]) and event.get("event_id"):
            self.context_by_event_id[event["event_id"]] = event["record"]

    def not_sent(self, event: dict[str, Any]) -> None:
        """Forget context that ``sent()`` recorded, because sending it failed."""
        self.context = [record for record in self.context if record is not event["record"]]
        self.context_by_event_id.pop(event.get("event_id"), None)

    def _remember(self, records: list[dict[str, Any]], record: dict[str, Any]) -> bool:
        if len(records) < _MAX_RECORDS:
            records.append(record)
            return True
        self.omitted += 1
        return False

    # Server events

    def received(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "session.output_audio.delta":
            if self.audio is not None and self.capture_agent_audio:
                self.audio.received(*self._decode(event["delta"]))
        elif kind in _TRANSCRIPTS:
            self.turns.add(
                _TRANSCRIPTS[kind], event.get("delta"), start_ms=event.get("start_ms"), end_ms=event.get("end_ms")
            )
            if self.conversation is not None and event.get("delta"):
                self.span.log(metadata=self.conversation)
                self.conversation = None
        elif kind == "response.event":
            self._response_event(event)
        elif kind in ("session.started", "session.updated"):
            self.started = True
            self._configure(event.get("session"))
        elif kind == "session.delegation.created":
            self._delegation(event)
            self.turns.advance(event.get("offset_ms"))
        elif kind in _CONTEXT_ACKNOWLEDGEMENTS:
            # The SDK adds no event ID, so this matches only when the application did.
            record = self.context_by_event_id.pop(event.get("client_event_id"), None)
            if record is not None:
                record.update({key: event[key] for key in ("start_ms", "end_ms") if key in event})
            self.turns.advance(event.get("start_ms"))
        elif kind == "session.usage.updated":
            self._usage(event, confirmed=False)
            # The session has lasted at least as long as it has been billed for.
            self.turns.advance((self.usage.get("seconds") or 0) * 1000)
        elif kind == "session.closed":
            self._usage(event, confirmed=True)
            reason = event.get("reason")
            self.span.log(metadata={_LIVE + "close_reason": reason})
            failed = reason == "connection_lost"
            self.finish(confirmed=True, error="OpenAI lost the connection to the session" if failed else None)
        elif kind == "error":
            self._error(event.get("error") or {})

    def _configure(self, config: Any) -> None:
        """Apply the requested configuration, then the resolved one OpenAI returns."""
        config = _try_to_dict(config)
        if not isinstance(config, dict):
            return
        audio = config.get("audio") or {}
        delegation = config.get("delegation") or {}
        self.audio_format = audio.get("format") or self.audio_format
        self.backend = delegation.get("responses") or self.backend
        self.session_id = config.get("id") or self.session_id
        metadata = {
            "model": config.get("model"),
            _LIVE + "session_id": self.session_id,
            _LIVE + "voice": (audio.get("output") or {}).get("voice"),
            _LIVE + "audio_format": audio.get("format"),
            _LIVE + "speech_eagerness": config.get("speech_eagerness"),
            _LIVE + "delegation": delegation.get("type"),
        }
        self.span.log(metadata={key: value for key, value in metadata.items() if value is not None})
        messages = []
        if config.get("instructions"):
            messages.append({"role": "system", "content": config["instructions"]})
        for item in config.get("input") or ():
            messages.append({"role": item.get("role"), "content": _message_text(item.get("content"))})
        self.messages = messages or self.messages
        self._log_input(self.messages)

    def _usage(self, event: dict[str, Any], *, confirmed: bool) -> None:
        usage = event.get("usage")
        if not isinstance(usage, dict):
            return
        # Totals are cumulative: each report replaces the one before it. Braintrust
        # stores a cost for the first ``usage_seconds`` it processes and keeps it
        # when the total changes, so the metric waits for the end of the session.
        self.usage = usage
        metadata = {_LIVE + "usage": usage, _LIVE + "usage_confirmed": confirmed}
        if event.get("context_window"):
            metadata[_LIVE + "context_window"] = event["context_window"]
        self.span.log(metadata=metadata)

    def _delegation(self, event: dict[str, Any]) -> None:
        delegation = event.get("delegation") or {}
        identifier = delegation.get("id")
        if not identifier:
            return
        if identifier not in self.delegations and len(self.delegations) >= _MAX_RECORDS:
            self.omitted += 1
            return
        record = {"id": identifier, "target": delegation.get("target"), "offset_ms": event.get("offset_ms")}
        if delegation.get("response_id"):
            record["response_id"] = delegation["response_id"]
        self.delegations[identifier] = record

    def _error(self, error: dict[str, Any]) -> None:
        # Errors are often about one rejected command, and the session continues.
        # ``finish()`` decides whether the session itself failed.
        keys = ("type", "code", "param", "client_event_id", "message")
        record = {key: _scrub(error[key]) for key in keys if error.get(key) is not None}
        self._remember(self.errors, record)
        # A rejected command is never acknowledged.
        self.context_by_event_id.pop(error.get("client_event_id"), None)
        self.last_error = record.get("message") or record.get("code") or "GPT-Live reported an error"

    # Backend responses

    def _response_event(self, envelope: dict[str, Any]) -> None:
        event = envelope.get("event") or {}
        kind = event.get("type") or ""
        delegation_id = envelope.get("delegation_id")
        snapshot = event.get("response") if isinstance(event.get("response"), dict) else {}
        identifier = snapshot.get("id")
        if identifier:
            response = self.responses.get(identifier)
            if response is None:
                response = self._start_response(
                    identifier, delegation_id, snapshot, observed=kind == "response.created"
                )
        else:
            # Output events name only their delegation.
            response = self.active_response.get(delegation_id)
        if response is None:
            self.unmatched += 1
            return
        if response.ended:
            return
        response.tier.observe(snapshot.get("service_tier"))
        if kind.endswith(".delta") and event.get("delta") and not response.first_content:
            response.first_content = True
            response.span.log(metrics={"time_to_first_token": time.time() - response.started})
        if kind == "response.output_item.added":
            self._item_added(response, event)
        elif kind in _ITEM_TEXT_EVENTS:
            pending = response.pending.get(event.get("output_index"))
            if pending is not None:
                pending[1].append(event.get("delta") or "")
        elif _TOOL_RUNNING_EVENT.fullmatch(kind):
            response.running.add(event.get("output_index"))
        elif kind == "response.output_item.done":
            self._item_done(response, event)
        elif snapshot.get("status") in _TERMINAL_RESPONSE_STATUSES:
            self._finish_response(response, snapshot)

    def _start_response(
        self, identifier: str, delegation_id: str | None, snapshot: dict[str, Any], *, observed: bool
    ) -> _Response:
        started = time.time()
        metadata = {
            "provider": "openai",
            "model": snapshot.get("model") or self.backend.get("model"),
            "id": identifier,
            _LIVE + "session_id": self.session_id,
            _LIVE + "delegation_id": delegation_id,
            _LIVE + "delegation_offset_ms": self.delegations.get(delegation_id or "", {}).get("offset_ms"),
            "previous_response_id": snapshot.get("previous_response_id"),
            "tools": _tools_metadata(self.backend.get("tools")) or None,
            **_service_tier_metadata(requested=self.backend.get("service_tier")),
            # OpenAI reports the backend's instructions but not the rest of its input.
            _LIVE + "input_partial": True,
            _INCOMPLETE: None if observed else True,
        }
        instructions = self.backend.get("instructions")
        span = self.span.start_span(
            name="openai.live.response",
            type=SpanTypeAttribute.LLM,
            start_time=started,
            set_current=False,
            input=[{"role": "system", "content": instructions}] if instructions else None,
            metadata={key: value for key, value in metadata.items() if value is not None},
            internal={"instrumentation": _INSTRUMENTATION},
        )
        response = _Response(span, _ServedServiceTierTracker(span), started)
        self.responses[identifier] = self.active_response[delegation_id] = response
        return response

    @staticmethod
    def _item_added(response: _Response, event: dict[str, Any]) -> None:
        index = event.get("output_index")
        response.items[index] = event.get("item") or {}
        response.pending[index] = (time.time(), [])

    def _item_done(self, response: _Response, event: dict[str, Any]) -> None:
        index = event.get("output_index")
        started, _ = response.pending.pop(index, (time.time(), []))
        item = response.items[index] = self._materialize_item(event.get("item") or {}, index)
        self._log_tool(response, index, started)

    @staticmethod
    def _materialize_item(item: dict[str, Any], index: Any) -> dict[str, Any]:
        if item.get("type") != "image_generation_call" or not item.get("result"):
            return item
        resolved, _ = _image_attachment_from_base64(
            item["result"], output_format=item.get("output_format"), index=index or 0
        )
        return item if resolved is None else {**item, "result": resolved.attachment}

    @staticmethod
    def _log_tool(response: _Response, index: Any, started: float) -> None:
        """Log a hosted tool, unless nothing shows that it ran. OpenAI can stop while still writing the call."""
        item = response.items[index]
        # An unused code interpreter has an empty list, and an MCP tool can return an empty string.
        has_result = any(item.get(key) not in (None, []) for key in _TOOL_RESULT_KEYS)
        finished = has_result or item.get("status") in ("completed", "failed")
        if item.get("type") == "mcp_call":
            # A cancelled call can be reported in progress with its arguments cut off.
            written = isinstance(_response_tool_span_input(item), dict)
            ran = has_result or (index in response.running and written)
        else:
            ran = finished or index in response.running
        if item.get("type") not in _HOSTED_TOOL_ITEMS or not ran:
            return
        metadata = _response_tool_span_metadata(item) or {}
        if not finished:
            metadata[_INCOMPLETE] = True
        span = response.span.start_span(
            name=_response_tool_span_name(item),
            type=SpanTypeAttribute.TOOL,
            start_time=started,
            set_current=False,
            input=_response_tool_span_input(item),
            metadata=metadata,
            internal={"instrumentation": _INSTRUMENTATION},
        )
        error = _response_tool_span_error(item)
        if error is not None:
            span.log(error=error)
        else:
            span.log(output=_response_tool_span_output(item))
        span.end()

    def _finish_response(self, response: _Response, snapshot: dict[str, Any] | None) -> None:
        """End a response from its terminal snapshot, or as incomplete without one."""
        if response.ended:
            return
        response.ended = True
        try:
            for index, (started, text) in response.pending.items():
                item = response.items[index]
                keys = _RESPONSE_TOOL_ITEM_INPUT_KEYS.get(item.get("type"), ())
                if text and keys:
                    item["code" if "code" in keys else "arguments"] = "".join(text)
                elif text:
                    item["content"] = [{"type": "output_text", "text": "".join(text)}]
                self._log_tool(response, index, started)
            metadata: dict[str, Any] = {_INCOMPLETE: True}
            if snapshot is not None:
                metadata = {
                    key: snapshot[key] for key in _RESPONSES_RESULT_METADATA_KEYS if snapshot.get(key) is not None
                }
                response.span.log(metrics=_parse_metrics_from_usage(snapshot.get("usage")))
                if snapshot.get("status") == "failed":
                    response.span.log(error=snapshot.get("error") or "Backend response failed")
            response.span.log(output=[response.items[index] for index in response.items], metadata=metadata)
        finally:
            response.span.end()
            response.items = {}
            response.pending = {}

    # End of the connection

    def finish(self, *, confirmed: bool = False, error: Any = None) -> None:
        if self.ended:
            return
        self.ended = True
        if error is None and not self.started and not confirmed:
            # OpenAI refused the session.
            error = self.last_error
        try:
            self.span.log(
                metrics=_metered_duration_metrics(
                    self.usage.get("seconds"), standby_seconds=self.usage.get("paused_seconds")
                )
            )
            for response in self.responses.values():
                self._finish_response(response, None)
            metadata: dict[str, Any] = {
                _LIVE + "delegations": list(self.delegations.values()),
                _LIVE + "context": self.context,
                _LIVE + "errors": self.errors,
                _LIVE + "records_omitted": self.omitted,
                _LIVE + "unmatched_response_events": self.unmatched,
                _INCOMPLETE: not confirmed,
            }
            self.span.log(metadata={key: value for key, value in metadata.items() if value})
            if error is not None:
                self.span.log(error=error)
        finally:
            try:
                self.turns.end()
            finally:
                self.span.end()
                if self.audio is not None:
                    self.audio.finish()


class _Closer:
    """End traces whose connection the application abandoned.

    Python can collect an abandoned connection on a thread that already holds the
    lock on Braintrust's log queue, where ending a span would wait forever. The
    collector therefore only puts the trace on a ``SimpleQueue``, which is safe to
    use there, and a thread of ours ends the span.
    """

    def __init__(self) -> None:
        self._queue: queue.SimpleQueue[_LiveTrace] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        # Traces of connections that are still open.
        self.traces: set[_LiveTrace] = set()

    def watch(self, trace: "_LiveTrace") -> None:
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, args=(self._queue,), name="braintrust-openai-live", daemon=True
                )
                self._thread.start()
            # Exit handlers run newest first, and this one must precede the logger's last flush.
            atexit.unregister(self.end_all)
            atexit.register(self.end_all)
        self.traces.add(trace)

    def end_soon(self, trace: "_LiveTrace") -> None:
        self._queue.put(trace)

    def end_all(self) -> None:
        for trace in list(self.traces):
            trace.end()

    @staticmethod
    def _run(abandoned: "queue.SimpleQueue[_LiveTrace]") -> None:
        while True:
            abandoned.get().end()


_closer = _Closer()
if hasattr(os, "register_at_fork"):
    # The thread doesn't survive a fork, and the parent ends its own traces.
    os.register_at_fork(after_in_child=_closer.__init__)


class _LiveTrace:
    """Follow an application's Live connection across every WebSocket the SDK opens for it.

    The SDK can reconnect one connection object to a new WebSocket. That is a new
    billed session whose usage starts again at zero, so it gets its own span.
    """

    def __init__(self) -> None:
        # Senders and the receiver can run in different threads.
        self._lock = threading.RLock()
        # The process that owns the span. See ``_isolated()``.
        self._owner: int | None = None
        self._failed = False
        self._capture_user_audio, self._capture_agent_audio = _resolve_audio_attachment_options()
        self._context: contextvars.Context | None = None
        self._parent: Span = NOOP_SPAN
        self._session: _Session | None = None
        # Client events the SDK queued while no WebSocket was open, and their sizes.
        self._queued: list[tuple[dict[str, Any], int]] = []
        self._queued_bytes = 0
        self._queue_omitted = 0
        self.opened = False
        self._closing = False
        self._closed = False

    def _report_failure(self) -> None:
        # A failure can repeat for every audio chunk, so warn once.
        level = logging.DEBUG if self._failed else logging.WARNING
        self._failed = True
        _log.log(level, "Could not trace part of a GPT-Live session; the session is unaffected", exc_info=True)

    @_isolated
    def open(self) -> bool:
        """Start the span under the span that is active now. Return whether tracing is on."""
        self.opened = True
        self._owner = os.getpid()
        self._context = contextvars.copy_context()
        self._parent = current_span()
        return self._start_session(start_span)

    def _start_session(self, start: Any) -> bool:
        assert self._context is not None
        span = self._context.run(
            start,
            name="openai.live",
            type=SpanTypeAttribute.LLM,
            set_current=False,
            metadata={"provider": "openai", "audio.scope": "session"},
            internal={"instrumentation": _INSTRUMENTATION},
        )
        if span is NOOP_SPAN:
            self._release()
            return False
        self._session = _Session(
            span, capture_user_audio=self._capture_user_audio, capture_agent_audio=self._capture_agent_audio
        )
        return True

    @_isolated
    def connected(self) -> None:
        if self._session is not None:
            self._session.start_audio()
        self._send_queued()

    def _send_queued(self) -> None:
        queued, self._queued, self._queued_bytes = self._queued, [], 0
        omitted, self._queue_omitted = self._queue_omitted, 0
        if self._session is not None:
            self._session.omitted += omitted
            for event, _ in queued:
                self._session.sent(event)

    @_isolated
    def connect_failed(self, error: BaseException) -> None:
        session, queued = self._session, self._queued
        self._release()
        if session is not None:
            for event, _ in queued:
                if event["type"] == "session.start":
                    session.sent(event)
            # Cancelling isn't an error, and the incomplete marker shows it.
            failed = isinstance(error, Exception)
            session.finish(error=(_scrub(str(error)) or type(error).__name__) if failed else None)

    @_isolated
    def sending(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any] | None:
        """Record a client event just before it is sent, from the arguments of the send call.

        OpenAI's reply can arrive before ``send()`` returns. Audio has no reply,
        so ``sent()`` records it once it is known to have left. The result is for
        ``sent()`` or ``send_failed()``.
        """
        if self._closed:
            return None
        event = args[0] if args else next(iter(kwargs.values()), None)
        if isinstance(event, (str, bytes, bytearray)):
            try:
                event = json.loads(event)
            except ValueError:
                return None
        kind = event.get("type") if isinstance(event, dict) else getattr(event, "type", None)
        if kind == _INPUT_AUDIO and not self._capture_user_audio:
            return None
        event = _try_to_dict(event)
        pending = _client_event(event) if isinstance(event, dict) else None
        if pending is not None and kind != _INPUT_AUDIO:
            self._record(pending)
        return pending

    def _record(self, event: dict[str, Any]) -> None:
        if self._session is not None:
            self._session.sent(event)
            return
        size = len(json.dumps(event, default=str))
        if self._queued_bytes + size > _MAX_QUEUED_BYTES:
            self._queue_omitted += 1
        else:
            self._queued.append((event, size))
            self._queued_bytes += size

    @_isolated
    def sent(self, pending: dict[str, Any] | None) -> None:
        if pending is not None and pending["type"] == _INPUT_AUDIO and not self._closed:
            self._record(pending)

    @_isolated
    def send_failed(self, pending: dict[str, Any] | None) -> None:
        if pending is None:
            return
        self._queued = [entry for entry in self._queued if entry[0] is not pending]
        self._queued_bytes = sum(size for _, size in self._queued)
        if self._session is not None and "record" in pending:
            self._session.not_sent(pending)

    @_isolated
    def received(self, data: bytes | str) -> None:
        if self._closed:
            return
        event = json.loads(data)
        if not isinstance(event, dict):
            return
        if self._session is None:
            # Data after a dropped WebSocket means the SDK reconnected. The context
            # skips a span that has ended since, which would start another trace.
            if not self._start_session(start_span if self._parent is NOOP_SPAN else self._parent.start_span):
                return
            assert self._session is not None
            self._session.start_audio()
            self._send_queued()
        if not self._session.ended:
            self._session.received(event)

    @_isolated
    def receive_failed(self, error: BaseException) -> None:
        """End the span if the WebSocket closed. Other errors leave it open, like the connection."""
        from websockets.exceptions import ConnectionClosed, ConnectionClosedOK

        if not isinstance(error, ConnectionClosed) or self._session is None:
            return
        dropped = not isinstance(error, ConnectionClosedOK) and not self._closing
        session, self._session = self._session, None
        session.finish(error=_scrub(str(error)) if dropped else None)

    def closing(self) -> None:
        self._closing = True

    @_isolated
    def end(self) -> None:
        """End the span, because the application closed or abandoned the connection.

        A final report can still be read after this, but isn't recorded. Waiting
        for it would lose the last total if the process stopped first.
        """
        session = self._session
        # Release first, so a failure here isn't retried when the connection is collected.
        self._release()
        try:
            if session is not None:
                session.finish()
        finally:
            _closer.traces.discard(self)
            if session is not None and session.audio is not None:
                session.audio.finish()

    def _release(self) -> None:
        self._closed = True
        self._session = None
        self._context = None
        self._parent = NOOP_SPAN
        self._queued = []
        self._queued_bytes = 0

    def observe(self, connection: Any, *, is_async: bool) -> None:
        """Observe the connection's public methods, or stop tracing if that isn't possible."""
        try:
            install = _observe_async if is_async else _observe_sync
            hooks = install(connection, self)
            for name, hook in hooks.items():
                setattr(connection, name, hook)
            # Ends the span if the application drops the connection without closing it.
            _closer.watch(self)
            weakref.finalize(connection, _closer.end_soon, self).atexit = False
        except Exception:
            self._report_failure()
            self.end()


# ``recv()``, iteration and ``dispatch_events()`` all read through
# ``recv_bytes()``. ``send()`` and ``send_raw()`` don't call each other, and the
# ``connection.session`` helpers call ``send()``.


def _observe_sync(connection: Any, trace: _LiveTrace) -> dict[str, Any]:
    recv_bytes, close = connection.recv_bytes, connection.close

    @functools.wraps(recv_bytes)
    def traced_recv_bytes(*args, **kwargs):
        try:
            data = recv_bytes(*args, **kwargs)
        except Exception as error:
            trace.receive_failed(error)
            raise
        trace.received(data)
        return data

    def traced_send(send):
        @functools.wraps(send)
        def wrapper(*args, **kwargs):
            pending = trace.sending(args, kwargs)
            try:
                result = send(*args, **kwargs)
            except Exception:
                trace.send_failed(pending)
                raise
            trace.sent(pending)
            return result

        return wrapper

    @functools.wraps(close)
    def traced_close(*args, **kwargs):
        trace.closing()
        try:
            return close(*args, **kwargs)
        finally:
            trace.end()

    return {
        "recv_bytes": traced_recv_bytes,
        "send": traced_send(connection.send),
        "send_raw": traced_send(connection.send_raw),
        "close": traced_close,
    }


def _observe_async(connection: Any, trace: _LiveTrace) -> dict[str, Any]:
    recv_bytes, close = connection.recv_bytes, connection.close

    @functools.wraps(recv_bytes)
    async def traced_recv_bytes(*args, **kwargs):
        try:
            data = await recv_bytes(*args, **kwargs)
        except Exception as error:
            trace.receive_failed(error)
            raise
        trace.received(data)
        return data

    def traced_send(send):
        @functools.wraps(send)
        async def wrapper(*args, **kwargs):
            pending = trace.sending(args, kwargs)
            try:
                result = await send(*args, **kwargs)
            except Exception:
                trace.send_failed(pending)
                raise
            trace.sent(pending)
            return result

        return wrapper

    @functools.wraps(close)
    async def traced_close(*args, **kwargs):
        trace.closing()
        try:
            return await close(*args, **kwargs)
        finally:
            trace.end()

    return {
        "recv_bytes": traced_recv_bytes,
        "send": traced_send(connection.send),
        "send_raw": traced_send(connection.send_raw),
        "close": traced_close,
    }


class _TracedManager(ObjectProxy):
    """The SDK's connection manager, with its connection observed on entry."""

    def __init__(self, manager: Any) -> None:
        super().__init__(manager)
        self._self_trace = _LiveTrace()

    def send(self, *args: Any, **kwargs: Any) -> Any:
        result = self.__wrapped__.send(*args, **kwargs)
        self._self_trace.sent(self._self_trace.sending(args, kwargs))
        return result

    def _self_begin(self) -> "_LiveTrace":
        # Entering the same manager again opens another connection.
        if self._self_trace.opened:
            self._self_trace = _LiveTrace()
        return self._self_trace

    # These return the manager for chaining, so keep the chain on this proxy.
    def _self_chain(self, result: Any) -> Any:
        return self if result is self.__wrapped__ else result

    def on(self, *args: Any, **kwargs: Any) -> Any:
        return self._self_chain(self.__wrapped__.on(*args, **kwargs))

    def off(self, *args: Any, **kwargs: Any) -> Any:
        return self._self_chain(self.__wrapped__.off(*args, **kwargs))

    def once(self, *args: Any, **kwargs: Any) -> Any:
        return self._self_chain(self.__wrapped__.once(*args, **kwargs))


class _TracedConnectionManager(_TracedManager):
    def __enter__(self) -> Any:
        trace = self._self_begin()
        tracing = trace.open()
        try:
            connection = self.__wrapped__.__enter__()
        except BaseException as error:
            trace.connect_failed(error)
            raise
        if tracing:
            trace.connected()
            trace.observe(connection, is_async=False)
        else:
            trace.end()
        return connection

    enter = __enter__

    def __exit__(self, *args: Any, **kwargs: Any) -> Any:
        return self.__wrapped__.__exit__(*args, **kwargs)


class _TracedAsyncConnectionManager(_TracedManager):
    async def __aenter__(self) -> Any:
        trace = self._self_begin()
        tracing = trace.open()
        try:
            connection = await self.__wrapped__.__aenter__()
        except BaseException as error:
            trace.connect_failed(error)
            raise
        if tracing:
            trace.connected()
            trace.observe(connection, is_async=True)
        else:
            trace.end()
        return connection

    enter = __aenter__

    async def __aexit__(self, *args: Any, **kwargs: Any) -> Any:
        return await self.__wrapped__.__aexit__(*args, **kwargs)


def prepare_audio() -> None:
    """Get ready to record calls, if the current settings ask for it."""
    user, agent = _resolve_audio_attachment_options()
    ConnectionAudio.prepare(user=user, agent=agent)


def _live_connect_wrapper(wrapped, instance, args, kwargs):
    manager = wrapped(*args, **kwargs)
    try:
        if hasattr(type(manager), "__aenter__"):
            return _TracedAsyncConnectionManager(manager)
        return _TracedConnectionManager(manager)
    except Exception:
        _log.warning("Could not trace a GPT-Live session; the session is unaffected", exc_info=True)
        return manager
