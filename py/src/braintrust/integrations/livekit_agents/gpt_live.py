"""GPT-Live duplex sessions, observed through LiveKit's own protocol client.

LiveKit implements the GPT-Live WebSocket protocol itself for both the stock
OpenAI plugin and LiveKit Inference; neither route calls the OpenAI SDK. This
controller emits one ``livekit.live`` session model operation per connection,
one session-level ``llm_response`` per hosted backend response, framework user
turns with transcript receipts, and assistant transcript receipts under the
agent turn that played them. Tool executions follow LiveKit's public tool
lifecycle.
"""

import asyncio
import contextlib
import logging
import re
import time
import weakref
from collections import OrderedDict, deque
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from braintrust.integrations.utils import _metered_duration_metrics


_log = logging.getLogger("braintrust")
# Bounds for per-session bookkeeping. Older entries are dropped first and the
# drop is flagged on the session model span.
_MAX_RECORDS = 256
_MAX_EVENT_IDS = 1024
_SAFE = re.compile(r"[a-zA-Z0-9_.:-]{1,120}")
# The execute wrapper's pending GPT-Live dispatch, read by the RunContext hook.
_DISPATCH: ContextVar[Any] = ContextVar("braintrust_livekit_gpt_live_dispatch", default=None)
# message_ch of a generation the controller saw created -> (controller, burst id)
_BURSTS: "weakref.WeakKeyDictionary[Any, tuple[Any, str]]" = weakref.WeakKeyDictionary()

# Exact stock classes. Subclasses and other DuplexModels are custom clients.
_QUALIFIED = frozenset(
    {
        ("livekit.plugins.openai.realtime.gpt_live_model", "GPTLiveModel", "openai"),
        ("livekit.agents.inference.realtime.gpt_live", "DuplexModel", "livekit"),
    }
)


def _isolated(callback):
    """Observer errors never reach LiveKit."""

    def observe(*args, **kwargs):
        try:
            return callback(*args, **kwargs)
        except Exception:
            _log.debug("LiveKit GPT-Live observation failed", exc_info=True)
            return None

    return observe


def duplex(model) -> bool:
    """Whether ``model`` adapts a duplex model, whose bursts are not model responses."""
    try:
        from livekit.agents.llm.duplex_adapter import DuplexRealtimeAdapter
    except ImportError:
        return False
    return isinstance(model, DuplexRealtimeAdapter)


def route(model) -> str | None:
    """The billing provider for a supported GPT-Live adapter, else None."""
    try:
        from livekit.agents.llm.duplex_adapter import DuplexRealtimeAdapter
    except ImportError:
        return None
    if type(model) is not DuplexRealtimeAdapter:
        return None
    duplex = getattr(model, "duplex_model", None)
    kind = type(duplex)
    provider = next(
        (name for module, qualname, name in _QUALIFIED if kind.__module__ == module and kind.__qualname__ == qualname),
        None,
    )
    options = getattr(duplex, "_opts", None)
    if provider is None or options is None or getattr(options, "is_azure", True):
        return None
    return provider


def qualified_session(native) -> Any:
    """The inner GPT-Live session when it exposes the public events we observe."""
    inner = getattr(native, "duplex_session", None)
    if inner is None or not callable(getattr(inner, "on", None)) or not callable(getattr(inner, "off", None)):
        return None
    return inner


def _safe(value):
    return value if isinstance(value, str) and _SAFE.fullmatch(value) else None


def _numeric(value):
    if isinstance(value, dict):
        result = {key: _numeric(item) for key, item in value.items()}
        return {key: item for key, item in result.items() if item is not None and item != {}}
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    return None


def _usage_metrics(usage):
    from braintrust.integrations.openai.tracing import _parse_metrics_from_usage

    return {key: value for key, value in _parse_metrics_from_usage(usage).items() if type(value) in (int, float)}


def _bounded_put(mapping: OrderedDict, key, value, on_evict=None) -> bool:
    mapping[key] = value
    mapping.move_to_end(key)
    evicted = False
    while len(mapping) > _MAX_RECORDS:
        _, old = mapping.popitem(last=False)
        evicted = True
        if on_evict is not None:
            on_evict(old)
    return evicted


def _tool_metadata(tools):
    result = []
    for tool in tools or ():
        if isinstance(tool, dict) and tool.get("type") == "function" and tool.get("name"):
            result.append(
                {
                    "type": "function",
                    "function": {
                        key: tool[key] for key in ("name", "description", "parameters", "strict") if key in tool
                    },
                }
            )
    return result


@dataclass
class Hosted:
    """One backend Responses response the Live service ran for a delegation."""

    epoch: int
    identifier: str
    delegation: str | None
    span: Any
    llm: Any
    created: float
    outputs: "OrderedDict[str, tuple[int, dict]]" = field(default_factory=OrderedDict)
    calls: list = field(default_factory=list)
    first_content: float | None = None
    ended: bool = False


@dataclass
class UserItem:
    turn: Any
    receipt: Any
    text: str = ""
    final: bool = False


@dataclass
class Burst:
    """A LiveKit generation the adapter opened, and the agent turn that owns it."""

    identifier: str
    created: float
    handle: Any = None
    turn: Any = None
    held: bool = False
    closed: float | None = None
    # Whether the group carried transcript text; the text itself is kept only
    # while content is permitted.
    has_text: bool = False
    text: str | None = None
    abandoned: bool = False
    emitted: bool = False


class GPTLive:
    """Observe one GPT-Live facade and its inner protocol session."""

    def __init__(self, owner, activity, native, model, provider):
        self.owner, self.activity, self.native, self.model = owner, activity, native, model
        self.provider = provider
        self.inner = qualified_session(native)
        duplex = model.duplex_model
        self.configured_model = getattr(duplex, "model", None)
        options = getattr(duplex, "_opts", None)
        self.delegation_mode = getattr(options, "delegation", None)
        self.epoch = 0
        self.live = None
        self.live_closed = True
        self._usage_metrics: dict[str, int | float] = {}
        self.session_id = None
        self.backend: dict[str, Any] = {}
        self.responses: OrderedDict[tuple[int, str], Hosted] = OrderedDict()
        self.active: dict[str | None, Hosted] = {}
        self.users: OrderedDict[tuple[int, str], UserItem] = OrderedDict()
        self.bursts: OrderedDict[str, Burst] = OrderedDict()
        self.event_ids: deque = deque(maxlen=_MAX_EVENT_IDS)
        self.seen_ids: set = set()
        self.omitted = False
        self.closing = False
        self.closed = False
        self.listeners = []
        self.burst_hook = _burst_hook_active()
        reference, facade = weakref.ref(self), weakref.ref(native)
        self.tools = Tools.for_owner(owner)
        targets = [
            (self.inner, "openai_client_event_queued", self.client),
            (self.inner, "openai_server_event_received", self.server),
            (self.inner, "input_audio_transcription_completed", self.user_transcript),
            (self.inner, "session_reconnected", self.reconnected),
            (native, "generation_created", self.generation),
        ]
        if not self.burst_hook:
            targets.append((owner.native, "conversation_item_added", self.item_added))
        for emitter, name, callback in targets:
            callback = _isolated(callback)
            emitter.on(name, callback)
            self.listeners.append((emitter, name, callback))
        task = getattr(self.inner, "_main_atask", None)
        if isinstance(task, asyncio.Task):

            def retire(_):
                # The connection loop is over; nothing else will arrive.
                controller, key = reference(), facade()
                if controller is not None and key is not None and controller.owner.realtime.get(key) is controller:
                    controller.owner.realtime.pop(key, None)
                    _isolated(controller.close)()

            task.add_done_callback(retire)

    # session model operation

    def _flag_omitted(self, _=None):
        if not self.omitted:
            self.omitted = True
            if self.live is not None:
                self.live.log(metadata={"contrib.livekit.records_omitted": True})

    def client(self, event):
        if self.closed or not isinstance(event, dict):
            return
        kind = event.get("type")
        if kind == "session.start":
            self._start_connection(event.get("session") or {})
        elif kind == "session.close":
            self.closing = True
        elif kind == "session.update":
            delegation = (event.get("session") or {}).get("delegation") or {}
            self._configure_backend(delegation.get("responses"))

    def _configure_backend(self, responses):
        if isinstance(responses, dict):
            # Instructions and tool definitions are content: keep them only
            # while the session permits content.
            keys = ("model", "instructions", "tools", "tool_choice") if self.owner.permits() else ("model",)
            for key in keys:
                if key in responses:
                    self.backend[key] = responses[key]

    def _start_connection(self, config):
        from .tracing import _new

        now = time.time()
        self._end_connection(now, incomplete=True)
        self.epoch += 1
        self.session_id = None
        self.live_closed = False
        self.closing = False
        metadata = {"audio.scope": "session", "provider": self.provider}
        model = config.get("model") or self.configured_model
        if isinstance(model, str):
            metadata["model"] = model
        if (attempt := self.epoch) > 1:
            metadata["contrib.livekit.connection"] = attempt
        self.live = _new(self.owner.span, "livekit.live", kind="llm", start_time=now, metadata=metadata)
        self.backend = {}
        self._configure_backend((config.get("delegation") or {}).get("responses"))
        if self.owner.permits():
            messages = []
            if isinstance(config.get("instructions"), str):
                messages.append({"role": "system", "content": config["instructions"]})
            for item in config.get("input") or ():
                text = "".join(part.get("text", "") for part in item.get("content") or () if isinstance(part, dict))
                if item.get("role") and text:
                    messages.append({"role": item["role"], "content": text})
            if messages:
                self.owner.log(self.live, input=messages)

    def _end_connection(self, end, *, incomplete):
        if self.live is None or self.live_closed:
            return
        self.live_closed = True
        span = self.live
        usage, self._usage_metrics = self._usage_metrics, {}
        try:
            if incomplete:
                _isolated(span.log)(metadata={"contrib.livekit.incomplete": True})
            # Brainstore prices the first reported usage, so publish it only at close.
            if usage:
                _isolated(span.log)(metrics=usage)
        finally:
            _isolated(span.end)(end)

    def _usage(self, event):
        usage = event.get("usage")
        if not isinstance(usage, dict) or self.live is None or self.live_closed:
            return
        # A sparse report only replaces the valid fields it carries.
        self._usage_metrics.update(
            _metered_duration_metrics(usage.get("seconds"), standby_seconds=usage.get("paused_seconds"))
        )
        metadata = {"contrib.livekit.usage": _numeric(usage)}
        window = _numeric(event.get("context_window"))
        if window:
            metadata["contrib.livekit.context_window"] = window
        self.live.log(metadata=metadata)

    def server(self, event):
        if self.closed or not isinstance(event, dict):
            return
        identifier = event.get("event_id")
        if isinstance(identifier, str):
            if identifier in self.seen_ids:
                return
            if len(self.event_ids) == self.event_ids.maxlen:
                self.seen_ids.discard(self.event_ids[0])
            self.event_ids.append(identifier)
            self.seen_ids.add(identifier)
        kind = event.get("type", "")
        if kind == "session.started":
            session = event.get("session") or {}
            self.session_id = _safe(session.get("id"))
            metadata = {}
            if self.session_id:
                metadata["contrib.livekit.session_id"] = self.session_id
            if isinstance(session.get("model"), str):
                metadata["model"] = session["model"]
            if (eagerness := _safe(session.get("speech_eagerness"))) is not None:
                metadata["contrib.livekit.speech_eagerness"] = eagerness
            if self.live is not None and metadata:
                self.live.log(metadata=metadata)
            self._configure_backend(((session.get("delegation") or {}).get("responses")))
        elif kind == "session.usage.updated":
            self._usage(event)
        elif kind == "session.closed":
            self._usage(event)
            if self.live is not None and not self.live_closed:
                if (reason := _safe(event.get("reason"))) is not None:
                    self.live.log(metadata={"contrib.livekit.close_reason": reason})
                self._end_connection(time.time(), incomplete=False)
        elif kind == "response.event":
            self.hosted(event)
        elif kind in ("session.output_transcript.delta", "session.input_transcript.delta") and self.closing:
            # LiveKit ignores transcript text that arrives while it closes, so
            # no transcript group carries it. Flag the omission, not the text.
            if self.live is not None and event.get("delta"):
                self.live.log(metadata={"contrib.livekit.transcript_ungrouped": True})
        elif kind == "error":
            error = event.get("error") or {}
            metadata = {
                f"contrib.livekit.error_{name}": value
                for name in ("type", "code")
                if (value := _safe(error.get(name))) is not None
            }
            if self.live is not None and metadata:
                self.live.log(metadata=metadata)

    # hosted backend responses

    def hosted(self, envelope):
        event = envelope.get("event") or {}
        delegation = envelope.get("delegation_id")
        kind = event.get("type")
        response = event.get("response") if isinstance(event.get("response"), dict) else {}
        identifier = response.get("id")
        if kind == "response.created" and isinstance(identifier, str):
            if (self.epoch, identifier) in self.responses:
                return
            previous = self.active.get(delegation)
            if previous is not None and previous.identifier != identifier:
                self._finish_hosted(previous, status="superseded")
            self._open_hosted(identifier, delegation, response)
            return
        record = None
        if isinstance(identifier, str):
            record = self.responses.get((self.epoch, identifier))
        elif delegation in self.active:
            # Inner events carry no response ID; the service runs one response
            # per delegation at a time.
            record = self.active[delegation]
        if record is None or record.ended:
            return
        if kind in ("response.output_text.delta", "response.function_call_arguments.delta"):
            if record.first_content is None:
                record.first_content = time.time()
        elif kind == "response.output_item.done":
            self._hosted_item(record, event.get("item"), event.get("output_index"))
        elif kind in ("response.completed", "response.failed", "response.incomplete"):
            for index, item in enumerate(response.get("output") or ()):
                self._hosted_item(record, item, index)
            self._finish_hosted(record, status=kind.removeprefix("response."), response=response)

    def _open_hosted(self, identifier, delegation, response):
        from .tracing import _new

        now = time.time()
        model = response.get("model") or self.backend.get("model")
        native = {"contrib.livekit.response_id": identifier}
        if isinstance(delegation, str):
            native["contrib.livekit.delegation_id"] = delegation
        identity = {"provider": self.provider, **({"model": model} if isinstance(model, str) else {})}
        span = _new(self.owner.span, "llm_response", start_time=now, metadata={**identity, **native})
        child_metadata = {**identity, **native}
        if self.session_id:
            child_metadata["contrib.livekit.session_id"] = self.session_id
        if (tier := _safe(response.get("service_tier"))) is not None:
            child_metadata["contrib.livekit.service_tier"] = tier
        if (previous := _safe(response.get("previous_response_id"))) is not None:
            child_metadata["contrib.livekit.previous_response_id"] = previous
        llm = _new(span, "livekit.live.backend_response", kind="llm", start_time=now, metadata=child_metadata)
        record = Hosted(self.epoch, identifier, delegation, span, llm, now)
        if _bounded_put(self.responses, (self.epoch, identifier), record, self._evict_hosted):
            self._flag_omitted()
        self.active[delegation] = record
        if not self.owner.permits():
            # Content permission was revoked: stop retaining backend content.
            for key in ("instructions", "tools", "tool_choice"):
                self.backend.pop(key, None)
        else:
            tools = _tool_metadata(self.backend.get("tools"))
            choice = self.backend.get("tool_choice")
            extra = {}
            if tools:
                extra["tools"] = tools
            if isinstance(choice, str) and choice in ("auto", "none", "required"):
                extra["tool_choice"] = choice
            if extra:
                llm.log(metadata=extra)
            if isinstance(self.backend.get("instructions"), str):
                # The service owns the rest of the backend context.
                self.owner.log(llm, input=[{"role": "system", "content": self.backend["instructions"]}])
                llm.log(metadata={"contrib.livekit.input_partial": True})

    def _evict_hosted(self, record):
        if not record.ended:
            self._finish_hosted(record, status="omitted")

    def _hosted_item(self, record, item, index):
        if not isinstance(item, dict) or item.get("status") not in (None, "completed"):
            return
        key = item.get("id") or str(index)
        kind = item.get("type")
        if kind == "function_call" and item.get("call_id") and item.get("name"):
            call = item["call_id"]
            if call not in record.calls:
                record.calls.append(call)
                self.tools.request(call, record.span)
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call,
                        "type": "function",
                        "function": {"name": item["name"], "arguments": item.get("arguments") or ""},
                    }
                ],
            }
        elif kind == "message":
            text = "".join(
                part.get("text") or part.get("refusal") or ""
                for part in item.get("content") or ()
                if isinstance(part, dict)
            )
            message = {"role": item.get("role") or "assistant", "content": text}
        else:
            return
        if self.owner.permits() and key not in record.outputs:
            record.outputs[key] = (len(record.outputs), message)

    def _finish_hosted(self, record, *, status, response=None):
        if record.ended:
            return
        record.ended = True
        if self.active.get(record.delegation) is record:
            del self.active[record.delegation]
        now = time.time()
        response = response or {}
        metadata = {"contrib.livekit.response_status": status}
        usage = response.get("usage")
        metrics = {}
        if isinstance(usage, dict):
            metrics.update(_usage_metrics(usage))
            metadata["contrib.livekit.usage"] = _numeric(usage)
        if record.first_content is not None:
            metrics["time_to_first_token"] = record.first_content - record.created
        if isinstance(response.get("model"), str):
            record.llm.log(metadata={"model": response["model"]})
        error = response.get("error") if isinstance(response.get("error"), dict) else {}
        incomplete = response.get("incomplete_details") if isinstance(response.get("incomplete_details"), dict) else {}
        if (code := _safe(error.get("code"))) is not None:
            metadata["contrib.livekit.response_code"] = code
        if (reason := _safe(incomplete.get("reason"))) is not None:
            metadata["contrib.livekit.response_reason"] = reason
        terminal = {}
        if status != "completed":
            terminal = self.owner.terminal_metadata(incomplete=True)
        if self.owner.permits() and record.outputs:
            messages = [message for _, message in record.outputs.values()]
            self.owner.log(record.span, output=messages)
            self.owner.log(
                record.llm,
                output=[
                    {
                        "index": index,
                        "message": message,
                        "finish_reason": "tool_calls" if status == "completed" and message.get("tool_calls") else None,
                    }
                    for index, message in enumerate(messages)
                ],
            )
        record.outputs.clear()
        record.llm.log(metrics=metrics, metadata={**metadata, **terminal})
        record.span.log(metadata={"contrib.livekit.response_status": status, **terminal})
        if status in ("failed", "incomplete"):
            for span in (record.llm, record.span):
                self.owner.log(span, error="LiveKit GPT-Live backend response " + status)
        record.llm.end(now)
        record.span.end(now)

    # user turns

    def user_transcript(self, event):
        from .tracing import _new

        if self.closed or not getattr(event, "item_id", None):
            return
        key = (self.epoch, event.item_id)
        record = self.users.get(key)
        now = time.time()
        if record is None:
            if event.is_final and not event.transcript:
                return
            started = getattr(event, "turn_started_at", None)
            start = started if isinstance(started, (int, float)) and started <= now else now
            metadata = {
                **self.owner.source_metadata("session-input"),
                "contrib.livekit.item_id": event.item_id,
                "contrib.livekit.alignment": "unknown",
            }
            turn = _new(self.owner.span, "user_turn", start_time=start, metadata=metadata)
            receipt = _new(turn, "transcript_received", start_time=now, metadata=metadata)
            record = UserItem(turn, receipt)
            if _bounded_put(self.users, key, record, self._evict_user):
                self._flag_omitted()
        if record.final:
            return
        # Updates carry the cumulative transcript; the latest replaces earlier text.
        if self.owner.permits():
            record.text = event.transcript or record.text
        if event.is_final:
            record.final = True
            if self.owner.permits() and record.text:
                message = [{"role": "user", "content": record.text}]
                self.owner.log(record.receipt, output=message)
                self.owner.log(record.turn, input=message)
            record.receipt.end(now)
            record.turn.end(now)
            del self.users[key]

    def _evict_user(self, record):
        if not record.final:
            self._abandon_user(record, time.time())

    def _abandon_user(self, record, end):
        record.final = True
        for span in (record.receipt, record.turn):
            span.log(metadata={"turn.incomplete": True})
            span.end(end)

    # assistant transcript receipts

    def generation(self, event):
        if self.closed or not getattr(event, "response_id", None):
            return
        burst = Burst(event.response_id, time.time())
        if _bounded_put(self.bursts, burst.identifier, burst, self._evict_burst):
            self._flag_omitted()
        stream = getattr(event, "message_stream", None)
        if stream is not None:
            with contextlib.suppress(TypeError):
                _BURSTS[stream] = (self, burst.identifier)

    def _evict_burst(self, burst):
        if burst.closed is not None and not burst.emitted:
            self._emit_receipt(burst)
        self._release(burst)

    def generate(self, event, handle):
        """Associate a generation with the speech handle that plays it."""
        if self.closed or handle is None:
            return
        burst = self.bursts.get(event.response_id)
        if burst is None or burst.handle is not None:
            return
        burst.handle = handle
        burst.turn = self.owner.turns.get(handle)
        if burst.closed is not None:
            self._emit_receipt(burst)
        elif burst.turn is not None:
            burst.held = True
            self.owner.hold_turn(burst.turn)

    def burst_closed(self, identifier, message, abandoned):
        burst = self.bursts.get(identifier)
        if self.closed or burst is None or burst.closed is not None:
            return
        burst.closed = time.time()
        burst.abandoned = bool(abandoned)
        content = getattr(message, "text_content", None) if message is not None else None
        self._set_text(burst, content)
        if burst.handle is not None:
            self._emit_receipt(burst)

    def item_added(self, event):
        # Fallback without the _Burst.close hook: the framework's committed
        # (possibly truncated) assistant message, once per generation.
        item = getattr(event, "item", None)
        if getattr(item, "role", None) != "assistant" or getattr(item, "type", None) != "message":
            return
        burst = self.bursts.get(getattr(item, "id", None))
        if burst is None or burst.emitted:
            return
        burst.closed = burst.closed or time.time()
        self._set_text(burst, item.text_content)
        burst.abandoned = bool(getattr(item, "interrupted", False))
        if burst.turn is None and burst.handle is not None:
            burst.turn = self.owner.turns.get(burst.handle)
        self._emit_receipt(burst, source="conversation_item")

    def _set_text(self, burst, content):
        burst.has_text = isinstance(content, str) and bool(content)
        burst.text = content if burst.has_text and self.owner.permits() else None

    def _emit_receipt(self, burst, source=None):
        from .tracing import _new

        if burst.emitted:
            return
        burst.emitted = True
        if burst.has_text:
            metadata = {
                **self.owner.source_metadata("agent-output"),
                "contrib.livekit.item_id": burst.identifier,
                "contrib.livekit.alignment": "unknown",
            }
            interrupted = burst.abandoned or bool(getattr(burst.handle, "interrupted", False))
            if interrupted:
                metadata["contrib.livekit.interrupted"] = True
            if source is not None:
                metadata["contrib.livekit.transcript_source"] = source
            parent = burst.turn or self.owner.span
            receipt = _new(parent, "transcript_received", start_time=burst.created, metadata=metadata)
            if self.owner.permits() and burst.text is not None:
                self.owner.log(receipt, output=[{"role": "assistant", "content": burst.text}])
            receipt.end(burst.closed or time.time())
        self._release(burst)

    def _release(self, burst):
        if burst.held:
            burst.held = False
            self.owner.release_turn(burst.turn)

    # lifecycle

    def reconnected(self, _):
        now = time.time()
        for record in list(self.active.values()):
            self._finish_hosted(record, status="session_reconnected")
        for record in list(self.users.values()):
            if not record.final:
                self._abandon_user(record, now)
        self.users.clear()
        self._end_connection(now, incomplete=True)

    def close(self):
        if self.closed:
            return
        now = time.time()
        for record in list(self.responses.values()):
            if not record.ended:
                # Abandoned locally, not reported by the provider: no error.
                self._finish_hosted(record, status="session_closed")
        for record in list(self.users.values()):
            if not record.final:
                self._abandon_user(record, now)
        for burst in list(self.bursts.values()):
            if burst.closed is not None and not burst.emitted:
                # A finalized group with no playing handle stays at session level.
                self._emit_receipt(burst)
            self._release(burst)
        self._end_connection(now, incomplete=True)
        self.closed = True
        for emitter, name, callback in self.listeners:
            with contextlib.suppress(Exception):
                emitter.off(name, callback)
        self.listeners.clear()
        self.responses.clear()
        self.active.clear()
        self.users.clear()
        self.bursts.clear()
        self.seen_ids.clear()
        self.event_ids.clear()
        self.native = self.inner = self.activity = self.model = None


@dataclass
class Dispatch:
    """One actual tool execution, from LiveKit dispatch through its terminal event."""

    call: str
    name: str
    handle: Any
    arguments: Any
    span: Any = None
    turn: Any = None
    updates: int = 0
    returned: bool = False
    result: Any = None
    terminal: Any = None
    done: bool = False
    # The RunContext hook made the span current in the dispatching task.
    current: bool = False


class Tools:
    """Public tool lifecycle for one AgentSession with a GPT-Live controller."""

    def __init__(self, owner):
        self.owner = owner
        self.requests: OrderedDict[str, Any] = OrderedDict()
        self.conflicts: set = set()
        self.dispatches: OrderedDict[str, Dispatch] = OrderedDict()
        self.callback = _isolated(self.updated)
        owner.native.on("tool_execution_updated", self.callback)

    @classmethod
    def for_owner(cls, owner):
        if owner.live_tools is None:
            owner.live_tools = cls(owner)
        return owner.live_tools

    def request(self, call, span):
        """A hosted response requested ``call``; links need a unique match."""
        if call in self.requests and self.requests[call] is not span:
            self.conflicts.add(call)
        _bounded_put(self.requests, call, span)

    def dispatch(self, context, arguments) -> Dispatch:
        call = context.function_call
        permitted = self.owner.permits()
        record = Dispatch(call.call_id, call.name, context.speech_handle, arguments if permitted else None)
        existing = self.dispatches.get(record.call)
        if existing is not None and not existing.done:
            # LiveKit rejects a second dispatch of a running call_id. The
            # running execution keeps its record; this one stays detached.
            return record
        _bounded_put(self.dispatches, record.call, record, self._evict)
        return record

    def _evict(self, record):
        if record.span is not None and not record.done:
            self._finish(record, incomplete=True)

    def start(self, record):
        """Open the tool span for an actual execution, once."""
        from .tracing import _new, link

        if record.span is not None:
            return record.span
        owner = self.owner
        record.turn = owner.turns.get(record.handle)
        parent = record.turn or owner.span
        record.span = _new(parent, "tool", kind="tool", metadata={"gen_ai.tool.call.id": record.call})
        if record.turn is not None:
            owner.hold_turn(record.turn)
        if owner.permits():
            record.span.log(span_attributes={"name": record.name})
            owner.log(record.span, input=record.arguments)
        target = self.requests.get(record.call)
        if target is not None and record.call not in self.conflicts and (relationship := link(target, "requested_by")):
            record.span.log(metadata={"links": [relationship]})
        return record.span

    def updated(self, event):
        update = getattr(event, "update", None)
        kind = getattr(update, "type", None)
        if kind == "tool_call_started":
            record = self.dispatches.get(update.function_call.call_id)
            if record is not None:
                # Without the RunContext hook the span starts here, without
                # nested context.
                self.start(record)
        elif kind == "tool_call_updated":
            record = self.dispatches.get(update.call_id)
            if record is not None and record.span is not None:
                record.updates += 1
                record.span.log(metadata={"contrib.livekit.tool_updates": record.updates})
        elif kind == "tool_call_ended":
            record = self.dispatches.get(update.call_id)
            if record is not None and record.span is not None:
                record.terminal = update
                if record.returned or record.updates:
                    self._finish(record)

    def returned(self, record, result=None, *, error=None):
        record.returned = True
        if error is None and not record.updates and self.owner.permits():
            record.result = result
        if record.terminal is not None:
            self._finish(record)

    def _finish(self, record, *, incomplete=False):
        if record.done or record.span is None:
            return
        record.done = True
        owner = self.owner
        terminal = record.terminal
        status = getattr(terminal, "status", None)
        if status == "done":
            if record.updates:
                owner.log(record.span, output=getattr(terminal, "message", None))
            else:
                owner.log(record.span, output=record.result)
        elif status == "error":
            owner.log(record.span, error="LiveKit tool operation failed")
        else:
            metadata = owner.terminal_metadata(
                interrupted=bool(getattr(record.handle, "interrupted", False)), incomplete=True
            )
            if status == "cancelled":
                metadata["contrib.livekit.cancelled"] = True
            record.span.log(metadata=metadata)
        record.span.end()
        self.dispatches.pop(record.call, None)
        if record.turn is not None:
            owner.release_turn(record.turn)

    def close(self):
        for record in list(self.dispatches.values()):
            if record.span is not None:
                self._finish(record, incomplete=True)
        self.dispatches.clear()
        self.requests.clear()
        self.conflicts.clear()
        if self.owner.native is not None:
            with contextlib.suppress(Exception):
                self.owner.native.off("tool_execution_updated", self.callback)


def owns(owner, context) -> bool:
    if owner.live_tools is None:
        return False
    activity = getattr(context.session, "_activity", None)
    return isinstance(owner.realtime.get(getattr(activity, "_rt_session", None)), GPTLive)


async def execute_tool(owner, wrapped, args, kwargs, values):
    """Run one GPT-Live tool dispatch; only actual executions get a span."""
    tools = owner.live_tools
    record = tools.dispatch(values["run_ctx"], values.get("raw_arguments"))
    token = _DISPATCH.set(record)
    try:
        result = await wrapped(*args, **kwargs)
    except BaseException as error:
        if record.span is not None:
            _isolated(tools.returned)(record, error=error)
        elif tools.dispatches.get(record.call) is record:
            tools.dispatches.pop(record.call, None)
        raise
    else:
        if record.span is not None:
            _isolated(tools.returned)(record, result)
        else:
            # Rejected as a duplicate, or dispatch never started it.
            if tools.dispatches.get(record.call) is record:
                tools.dispatches.pop(record.call, None)
        return result
    finally:
        _DISPATCH.reset(token)
        if record.current:
            # Only undo what the hook did; otherwise the caller's span stays current.
            record.current = False
            record.span.unset_current()


def attach_executor(wrapped, instance, args, kwargs):
    """After LiveKit accepts a dispatch, make its tool span current for the task it creates."""
    result = wrapped(*args, **kwargs)
    record = _DISPATCH.get()
    if record is not None and getattr(getattr(instance, "function_call", None), "call_id", None) == record.call:
        try:
            owner = _owner_of(instance)
            if owner is not None and owner.live_tools is not None:
                owner.live_tools.start(record).set_current()
                record.current = True
        except Exception:
            _log.debug("LiveKit GPT-Live tool context failed", exc_info=True)
    return result


def _owner_of(context):
    from .compat import state_for

    return state_for(context.session)


def burst_close(wrapped, instance, args, kwargs):
    result = wrapped(*args, **kwargs)
    try:
        entry = _BURSTS.get(getattr(instance, "message_ch", None))
        if entry is not None and entry[1] == getattr(instance, "id", None):
            entry[0].burst_closed(instance.id, result, getattr(instance, "abandoned", False))
    except Exception:
        _log.debug("LiveKit GPT-Live transcript observation failed", exc_info=True)
    return result


def _burst_hook_active() -> bool:
    from .patchers import GPTLiveTranscriptPatcher

    try:
        return GPTLiveTranscriptPatcher.is_patched(None, None)
    except Exception:
        return False
