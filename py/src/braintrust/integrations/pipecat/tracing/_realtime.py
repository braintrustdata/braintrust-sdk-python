"""Pipecat's direct OpenAI Realtime socket and the frames it projects."""

import asyncio
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any
from weakref import ref

from braintrust._audio.schema import SOURCE_ID, TURN_INCOMPLETE, set_links
from braintrust.integrations.utils import _parse_openai_audio_usage_metrics, _pcm_to_wav
from braintrust.logger import Span, SpanTypeAttribute

from ._common import LOG, MAX_PENDING, SpanFactory, metadata_from_processor
from ._model import ModelOperation, _wav_part, client_covered


FAILED_RESULT = "Realtime tool failed"
# These frames project events already handled by the service or receive hook.
TOOL_FRAMES = {"FunctionCallInProgressFrame", "FunctionCallResultFrame", "FunctionCallCancelFrame"}
REALTIME_PROJECTIONS = {
    "LLMFullResponseStartFrame",
    "LLMFullResponseEndFrame",
    "LLMTextFrame",
    "TTSStartedFrame",
    "TTSStoppedFrame",
    "TTSTextFrame",
    "TranscriptionFrame",
    *TOOL_FRAMES,
    "FunctionCallsStartedFrame",
    "UserStartedSpeakingFrame",
    "UserStoppedSpeakingFrame",
}


def is_realtime(service: Any) -> bool:
    return any(
        cls.__module__ == "pipecat.services.openai.realtime.llm" and cls.__name__ == "OpenAIRealtimeLLMService"
        for cls in type(service).__mro__
    )


def _identifier(value):
    return value if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", value) else None


def _remember(mapping, key, value):
    if key:
        mapping[key] = value
        if len(mapping) > MAX_PENDING:
            del mapping[next(iter(mapping))]


def _message(item, failed=False):
    # A failed result can echo the application's error. Keep only its role.
    if item.get("type") == "function_call_output":
        output = FAILED_RESULT if failed else item.get("output")
        return {"role": "tool", "tool_call_id": item.get("call_id"), "content": output}
    # The server adds a call before its arguments exist, then reports it done.
    if item.get("type") == "function_call" and item.get("status") != "in_progress":
        call = _Item(0)
        call.update(item)
        return call.message()
    if item.get("role") in {"system", "user", "assistant"}:
        # The model hears input audio. Its transcript is not text the model read.
        text = "".join(
            part.get("text") or part.get("transcript") or ""
            for part in item.get("content") or []
            if part.get("type") != "input_audio"
        )
        if text:
            return {"role": item["role"], "content": FAILED_RESULT if failed else text}
    return None


@dataclass
class _Item:
    index: int
    id: str | None = None
    parts: dict[int, str] = field(default_factory=dict)
    name: str | None = None
    call_id: str | None = None
    arguments: str = ""
    transcript_start: float | None = None
    audio: bytearray = field(default_factory=bytearray)
    file: dict | None = None
    pending_attachment: ref | None = None
    rate: int = 24000
    channels: int = 1

    def update(self, item):
        self.id = _identifier(item.get("id")) or self.id
        if item.get("type") == "function_call":
            self.name = item.get("name") or self.name
            self.call_id = _identifier(item.get("call_id")) or self.call_id
            self.arguments = item.get("arguments") or self.arguments
        for index, part in enumerate(item.get("content") or []):
            self.part(index, part)

    def part(self, index, part):
        text = part.get("text") or part.get("transcript")
        if text:
            self.parts[index] = text

    def message(self):
        message = {"role": "assistant", "content": "".join(self.parts[i] for i in sorted(self.parts)) or None}
        if self.name:
            message["tool_calls"] = [
                {"id": self.call_id, "type": "function", "function": {"name": self.name, "arguments": self.arguments}}
            ]
        return message

    def choice(self, message, status=None, reason=None):
        choice = {"index": self.index, "message": message}
        if message.get("tool_calls"):
            choice["finish_reason"] = "tool_calls"
        elif status == "completed":
            choice["finish_reason"] = "stop"
        elif reason in {"max_output_tokens", "max_tokens"}:
            choice["finish_reason"] = "length"
        elif reason == "content_filter":
            choice["finish_reason"] = "content_filter"

        attachment = self.pending_attachment() if self.pending_attachment else None
        if self.audio:
            try:
                wav = _pcm_to_wav(self.audio, sample_rate=self.rate, num_channels=self.channels)
                file = _wav_part(wav, f"response-{self.index}.wav")["file"]
                attachment = file["file_data"]
                self.file = {**file, "file_data": attachment.reference}
                # The logger merges pending output updates before extracting
                # attachments. Reuse that same upload until the logger lets go.
                self.pending_attachment = ref(attachment)
            except Exception:
                LOG.warning("Unable to attach Pipecat Realtime audio")
            finally:
                self.audio.clear()
        if self.file:
            file = {**self.file, "file_data": attachment} if attachment else self.file
            text = message["content"]
            content = ([{"type": "text", "text": text}] if text else []) + [{"type": "file", "file": file}]
            choice["message"] = {**message, "content": content}
        return choice


@dataclass
class _Response:
    """Reserve the start time until an identified assistant frame establishes a turn."""

    id: str | None
    started: float
    created: bool
    covered: bool
    settings: dict
    inputs: list
    links: list
    start_clock: float = field(default_factory=time.monotonic)
    items: dict[int, _Item] = field(default_factory=dict)
    span: Span | None = None
    model: ModelOperation | None = None
    turn: Span | None = None
    interrupted: bool = False
    stopped: bool = False
    incomplete: bool = False
    ended: bool = False

    def item(self, index, item_id):
        # Finals can omit the index. Keep the original output slot by item ID.
        if item_id:
            for item in self.items.values():
                if item.id == item_id:
                    return item
        if index is None:
            index = len(self.items)
        item = self.items.get(index)
        if item is not None and item_id and item.id and item.id != item_id:
            index = max(self.items) + 1
            item = None
        if item is None:
            item = self.items[index] = _Item(index)
        if item_id:
            item.id = item_id
        return item

    def stop_turn(self, clock, *, incomplete=False):
        self.stopped = True
        self.incomplete = self.incomplete or incomplete
        if self.turn is not None and self.ended:
            self.turn.log(metadata={TURN_INCOMPLETE: self.incomplete or self.interrupted})
            self.turn.end(end_time=clock.wall())
            self.turn = None


@dataclass(eq=False)
class _Execution:
    call_id: str | None
    arguments: Any
    span: Span


@dataclass(frozen=True)
class _Submission:
    """What one pushed result or cancellation answers, fixed before Pipecat sends it."""

    call_id: str | None
    tool: Span | None = None
    failed: bool = False
    unassigned: bool = False


class RealtimeTracker:
    """Local tool executions outlive the socket that requested them."""

    def __init__(self, observer, service):
        self.observer = observer
        self.service = service
        self.session = observer._session
        self.clock = self.session.clock
        self.spans = SpanFactory(self.session.span, self.clock)
        self.connection = None
        self.speaking = None
        self.executions: list[_Execution] = []
        # Frame ID -> submission. The service sends the frame after this
        # tracker or the observer has admitted it.
        self.submissions: dict[int, _Submission] = {}
        self.turns: list[_Response] = []
        self.fragments = []
        self.transcript_start = None

    def connect(self):
        if self.connection is not None:
            self.connection.close()
        self.connection = Connection(self)
        return self.connection

    def frame(self, frame, connection):
        kind = type(frame).__name__
        # In 1.3 a stalled observer can lose the initial push and see a
        # later hop of the same frame during shutdown. Admit it at the source.
        if kind in REALTIME_PROJECTIONS and not self.observer._admission.admit(frame):
            return
        if kind in TOOL_FRAMES:
            return self.tool(frame, kind)
        if kind == "LLMFullResponseStartFrame":
            self.observer._enqueue_controller(self.session.agent.reply_started)
        if self.connection is None and kind == "TTSTextFrame" and frame.text:
            if not self.fragments:
                self.transcript_start = self.clock.now_ms()
            self.fragments.append(frame.text)
        elif kind == "LLMFullResponseEndFrame" and self.fragments:
            self.transcript("assistant", "".join(self.fragments), None, start_ms=self.transcript_start)
            self.fragments.clear()
        elif kind == "TranscriptionFrame":
            # A frame can be the only observation on an incompatible receive loop.
            result = getattr(frame, "result", None)
            if connection is None or not connection.received_transcript:
                self.transcript("user", frame.text, _identifier(getattr(result, "item_id", None)))
        elif kind in {
            "ProposedUserStartedSpeakingFrame",
            "UserStartedSpeakingFrame",
            "ProposedUserStoppedSpeakingFrame",
            "UserStoppedSpeakingFrame",
        }:
            if self.connection is None:
                self.user_speech(None, None, "Started" in kind)
        elif connection is not None:
            connection.frame(frame, kind)

    def user_speech(self, connection, key, start, *, incomplete=False):
        user = self.session.user
        timestamp = self.clock.now_ms()

        def observe():
            if user._vad_seen:
                return
            if start:
                self.speaking = (connection, key)
                user.start_speech(timestamp, server=True)
            elif self.speaking and self.speaking[0] is connection:
                _, started_id = self.speaking
                self.speaking = None
                speech = user.stop_speech(timestamp, incomplete=incomplete)
                if speech is not None and connection is not None and key == started_id:
                    _remember(connection.speech, key, speech)

        self.observer._enqueue_controller(observe)

    def transcript(self, role, text, item_id, turn=None, *, start_ms=None):
        if not text:
            return None
        metadata = {"contrib.pipecat.item_id": item_id} if item_id else {}
        if role == "user":
            metadata[SOURCE_ID] = "session-input"
        span = self.spans.start(
            "transcript_received",
            turn=turn,
            start_ms=start_ms,
            metadata=metadata,
            output=[{"role": role, "content": text}],
        )
        end_time = self.clock.wall()
        connection = self.connection if role == "user" else None

        def link():
            speech = connection.speech.get(item_id) if connection is not None else None
            if speech is not None:
                set_links(span, [("transcribes", speech)])
            span.end(end_time=end_time)

        if connection is None or item_id in connection.speech:
            link()
        else:
            # The speech stop is queued for the observer and may not have run
            # yet. Queue behind it so the speech span exists before linking.
            self.observer._enqueue_controller(link)
        return span

    def owns(self, frame):
        call_id = _identifier(frame.tool_call_id)
        return any(e.call_id == call_id for e in self.executions)

    def submission(self, frame):
        return self.submissions.pop(frame.id, None)

    def _submit(self, frame, submission):
        # Either broadcast copy can reach the service's send path.
        for key in (frame.id, getattr(frame, "broadcast_sibling_id", None)):
            if key is not None:
                self.submissions[key] = submission
        while len(self.submissions) > MAX_PENDING:
            del self.submissions[next(iter(self.submissions))]

    def tool(self, frame, kind):
        call_id = _identifier(frame.tool_call_id)
        candidates = [e for e in self.executions if e.call_id == call_id]
        arguments = getattr(frame, "arguments", None)
        failed = bool(getattr(frame, "error", None))
        if candidates and (not call_id or len(candidates) > 1):
            matching = [e for e in candidates if arguments is not None and e.arguments is arguments]
            if kind != "FunctionCallInProgressFrame" and len(matching) != 1:
                # No execution is established. A result submission is unlinked evidence.
                self._submit(frame, _Submission(call_id, failed=failed, unassigned=kind == "FunctionCallResultFrame"))
                return
            candidates = matching
        progress = kind == "FunctionCallInProgressFrame"
        cancel = kind == "FunctionCallCancelFrame"
        if progress or not candidates:
            if cancel:
                self._submit(frame, _Submission(call_id))
                return
            span = self.spans.start(
                frame.function_name,
                type=SpanTypeAttribute.TOOL,
                input=arguments,
                metadata={"gen_ai.tool.call.id": call_id} if call_id else {},
            )
            if progress and self.connection is not None:
                self.connection.results.pop(call_id, None)
                requester = self.connection.requesters.pop(call_id, None)
                if requester is not None:
                    set_links(span, [("requested_by", requester)])
            execution = _Execution(call_id, arguments, span)
            self.executions.append(execution)
            if progress:
                return
        else:
            execution = candidates[0]
        span = execution.span
        if cancel:
            span.log(metadata={"contrib.pipecat.cancelled": True})
            self._submit(frame, _Submission(call_id))
        else:
            self._submit(frame, _Submission(call_id, span, failed))
            if failed:
                span.log(error=self.observer._safe_error(frame.error))
            else:
                span.log(output=frame.result)
            if not getattr(getattr(frame, "properties", None), "is_final", True):
                return
            if self.connection and not any(e is not execution and e.call_id == call_id for e in self.executions):
                _remember(self.connection.results, call_id, span)
        span.end(end_time=self.clock.wall())
        self.executions.remove(execution)

    def close(self):
        if self.connection:
            self.connection.close()
        for execution in self.executions:
            execution.span.log(metadata={"contrib.pipecat.incomplete": True})
            execution.span.end(end_time=self.clock.wall())
        self.executions.clear()
        self.submissions.clear()
        for response in self.turns:
            response.stop_turn(self.clock, incomplete=True)
        self.turns.clear()
        self.fragments.clear()


class Connection:
    """Remote IDs, pending inputs and response media belong to one receive loop."""

    def __init__(self, tracker):
        self.tracker = tracker
        self.task = asyncio.current_task()
        self.metadata = {}
        self.settings = {}
        self.responses: dict[str | None, _Response] = {}
        self.completed = deque(maxlen=MAX_PENDING)
        self.requesters = {}
        self.results = {}
        # Confirmed conversation: item ID -> text message, in the server's order.
        # Every later model input repeats it. An item without text only holds its
        # place, as None.
        self.context = {}
        # Tool result item ID -> the tool span that produced it.
        self.tools = {}
        # Items no model input has taken in yet. Only these produce new links.
        self.pending = {}
        # Outbound item ID -> the submission it carried, bound at send time.
        self.outbound = {}
        self.speech = {}
        self.transcripts = {}
        self.transcript_starts = {}
        self.request = None
        self.current = None
        self.audio = None
        self.received_transcript = False

    def sent(self, event, submission):
        if event.type == "response.create":
            # Intent alone does not establish which response consumed an override.
            request = event.response
            self.request = None
            if request and getattr(request, "metadata", None):
                self.request = request.model_dump(
                    include={"metadata", "instructions", "tools", "tool_choice"}, exclude_none=True
                )
        elif submission is not None and (key := _identifier(event.item.id)):
            # Bind the actual item to what it answers. A later acknowledgement
            # resolves this record, never the latest execution for the call ID.
            _remember(self.outbound, key, submission)
            message = _message(event.item.model_dump(exclude_none=True), submission.failed)
            if submission.unassigned and message:
                # Preserve the submission without attributing it to any execution.
                self.tracker.session.span.log(
                    metadata={
                        "contrib.pipecat.unassigned_tool_submissions": {
                            key: {"call_id": submission.call_id, "message": message}
                        }
                    }
                )

    def start(self, key, response, created):
        settings = self.settings.copy()
        inputs, links = [], []
        request, self.request = self.request, None
        if request and request.get("metadata") and request["metadata"] == response.get("metadata"):
            settings.update(request)
        for name in ("instructions", "tools", "tool_choice", "input"):
            if name in response:
                settings[name] = response[name]
        explicit = settings.pop("input", None)
        active = _Response(
            key,
            self.tracker.clock.now_ms(),
            created,
            client_covered(self.tracker.service, "llm_response"),
            settings,
            inputs,
            links,
        )
        if explicit is not None:
            for item in explicit:
                if item.get("type") == "item_reference":
                    item_id = _identifier(item.get("id"))
                    if message := self.context.get(item_id):
                        inputs.append(message)
                    self.link_input(active, item_id)
                elif message := _message(item):
                    inputs.append(message)
        elif created and _identifier(response.get("conversation_id")):
            # A default-conversation response takes in every item confirmed before
            # creation. Freeze the inputs now, never at output placement.
            inputs.extend(message for message in self.context.values() if message)
            for item_id in self.pending:
                self.link_input(active, item_id)
            self.pending.clear()
        self.responses[key] = active
        return active

    def open(self, response, *, assistant=False):
        if response.span is not None:
            return
        tracker = self.tracker
        observer = tracker.observer
        if assistant and id(tracker.service) in observer._native_turn_processors:
            response.turn = tracker.spans.turn("agent_turn", start_ms=response.started)
            tracker.turns = [turn for turn in tracker.turns if turn.turn is not None]
            tracker.turns.append(response)
        instructions = response.settings.get("instructions")
        messages = ([{"role": "system", "content": instructions}] if instructions else []) + response.inputs
        response.span = tracker.spans.start(
            "llm_response",
            turn=response.turn,
            start_ms=response.started,
            input=messages or None,
            metadata=metadata_from_processor(tracker.service),
        )
        if response.links:
            set_links(response.span, response.links)
        model = response.model = ModelOperation.start(
            tracker.spans,
            response.span,
            tracker.service,
            "llm_response",
            covered=response.covered,
            input=messages or None,
            start_ms=response.started,
        )
        model.started = response.start_clock
        if model.span:
            metadata = self.metadata.copy()
            if response.id:
                metadata["contrib.pipecat.response_id"] = response.id
            if metadata:
                model.span.log(metadata=metadata)
            tools = response.settings.get("tools") or []
            choice = response.settings.get("tool_choice")
            if isinstance(choice, dict) and choice.get("type") == "function" and choice.get("name"):
                choice = {"type": "function", "function": {"name": choice["name"]}}
            model.request(
                {
                    "tool_choice": choice,
                    "tools": [
                        {"type": "function", "function": {k: v for k, v in t.items() if k != "type"}}
                        if t.get("type") == "function"
                        else t
                        for t in tools
                    ],
                }
            )

    def server(self, event):
        kind = event["type"]
        self.current = self.audio = None
        self.received_transcript = False
        if kind == "error":
            self.tracker.session.span.log(error="Realtime request failed")
        elif kind in {"session.created", "session.updated"}:
            session = event["session"]
            if key := _identifier(session.get("id")):
                self.metadata["contrib.pipecat.session_id"] = key
            if model := _identifier(session.get("model")):
                self.metadata["model"] = model
            self.settings = {k: session[k] for k in ("instructions", "tools", "tool_choice") if k in session}
        elif kind == "conversation.item.added":
            self.conversation(event)
        elif kind == "conversation.item.done":
            # Generated items are added empty. Fill in their final content, but
            # never replace a message, which can be a redacted tool failure.
            key = _identifier(event["item"].get("id"))
            if key in self.context and self.context[key] is None:
                self.context[key] = _message(event["item"])
        elif kind in {"conversation.item.deleted", "conversation.item.truncated"}:
            # A confirmed deletion leaves the conversation before any later
            # response takes it in. Truncating an interrupted reply's audio also
            # removes its text. Already frozen inputs stay as observed.
            key = _identifier(event.get("item_id"))
            for mapping in (self.context, self.tools, self.pending, self.outbound):
                mapping.pop(key, None)
        elif kind == "conversation.item.input_audio_transcription.delta" and event.get("delta"):
            key = _identifier(event.get("item_id"))
            if key not in self.transcript_starts:
                _remember(self.transcript_starts, key, self.tracker.clock.now_ms())
        elif kind == "conversation.item.input_audio_transcription.completed":
            self.received_transcript = True
            key = _identifier(event.get("item_id"))
            if not key or key not in self.transcripts:
                span = self.tracker.transcript(
                    "user", event.get("transcript"), key, start_ms=self.transcript_starts.pop(key, None)
                )
                _remember(self.transcripts, key, span)
        elif kind in {"input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped"}:
            self.tracker.user_speech(self, _identifier(event.get("item_id")), kind.endswith("started"))
        elif kind.startswith("response."):
            self.generated(kind, event)

    def link_input(self, response, key):
        if key in self.tools:
            response.links.append(("consumes_tool_result", self.tools[key]))
        for source in (self.speech, self.transcripts):
            if source.get(key) is not None:
                response.links.append(("uses_context", source[key]))

    def conversation(self, event):
        item = event["item"]
        key = _identifier(item.get("id"))
        if not key:
            return
        submission = self.outbound.pop(key, None)
        # Only retain the textual projection, never inline media or past audio.
        message = _message(item, submission is not None and submission.failed)
        tool = None
        if item.get("role") in {"user", "system"} or item.get("type") == "function_call_output":
            call_id = item.get("call_id")
            if submission is not None:
                tool = submission.tool
                if tool is not None and self.results.get(call_id) is tool:
                    del self.results[call_id]
            elif item.get("type") == "function_call_output":
                # Results written from context are sent without a pushed frame.
                tool = self.results.pop(call_id, None)
            _remember(self.pending, key, True)
        self.tools.pop(key, None)
        if message and tool is not None:
            _remember(self.tools, key, tool)
        self.context.pop(key, None)
        order = list(self.context)
        # The server names the item before this one. Null means it is the first.
        previous = event.get("previous_item_id", "")
        index = 0 if previous is None else order.index(previous) + 1 if previous in order else len(order)
        order.insert(index, key)
        self.context[key] = message
        # Text stays until the server drops it. Bound only the items without any,
        # oldest first. A reply still being generated has no text yet, so keep it.
        silent = [item_id for item_id in order if self.context[item_id] is None]
        if len(silent) > MAX_PENDING:
            keep = {key, *(part.id for r in self.responses.values() for part in r.items.values())}
            for item_id in [i for i in silent if i not in keep][: len(silent) - MAX_PENDING]:
                order.remove(item_id)
        self.context = {item_id: self.context[item_id] for item_id in order}
        for response in self.responses.values():
            if not any(part.id == key for part in response.items.values()):
                continue
            self.current = response
            break

    def generated(self, kind, event):
        data = event.get("response") or {}
        key = _identifier(data.get("id") or event.get("response_id"))
        item = event.get("item") or {}
        item_id = _identifier(item.get("id") or event.get("item_id"))
        if key and key in self.completed:
            return
        if not key and kind != "response.created":
            ids = {item_id} if item_id else {_identifier(i.get("id")) for i in data.get("output") or []}
            owners = [r for r in self.responses.values() if any(i.id and i.id in ids for i in r.items.values())]
            if len(owners) == 1:
                key = owners[0].id
            elif len(self.responses) == 1:
                key = next(iter(self.responses))
            elif len(self.responses) > 1:
                if kind == "response.done":
                    # No recipient is established. Retain this terminal observation independently.
                    self.finish(
                        _Response(
                            None,
                            self.tracker.clock.now_ms(),
                            False,
                            client_covered(self.tracker.service, "llm_response"),
                            {},
                            [],
                            [],
                        ),
                        data,
                    )
                return
        if not key and kind == "response.created" and None in self.responses:
            self.finish(self.responses[None], {})
        response = self.responses.get(key) or self.start(key, data, kind == "response.created")
        self.current = response
        if kind == "response.created":
            return
        if kind == "response.done":
            self.finish(response, data)
            return
        if not (item_id or "output_index" in event):
            return
        part = response.item(event.get("output_index"), item_id)
        content_index = event.get("content_index", 0)
        delta = event.get("delta")
        if item:
            part.update(item)
        elif kind.startswith("response.function_call_arguments."):
            part.call_id = _identifier(event.get("call_id")) or part.call_id
            part.name = event.get("name") or part.name
            part.arguments = event.get("arguments") or (part.arguments + (delta or ""))
        elif kind.startswith("response.output_audio."):
            self.audio = part
        elif delta and kind in {"response.output_text.delta", "response.output_audio_transcript.delta"}:
            if kind == "response.output_audio_transcript.delta" and part.transcript_start is None:
                part.transcript_start = self.tracker.clock.now_ms()
            part.parts[content_index] = part.parts.get(content_index, "") + delta
        else:
            part.part(content_index, event.get("part") or event)
        if part.call_id and kind == "response.function_call_arguments.done":
            self.open(response)
            _remember(self.requesters, part.call_id, response.span)
        if delta or part.parts or part.arguments:
            self.open(response)
            if response.created:
                response.model.content()
        if kind == "response.output_item.done" and part.audio:
            # Item finalization can be the last event for this response. Give
            # the logger its clip now, even if terminal usage never arrives.
            response.model.span.log(output=[item.choice(item.message()) for _, item in sorted(response.items.items())])
        if kind == "response.output_audio_transcript.done":
            self.tracker.transcript(
                "assistant", event.get("transcript"), item_id, response.turn, start_ms=part.transcript_start
            )

    def frame(self, frame, kind):
        response = self.current
        if response is None or response.ended:
            return
        if kind == "LLMFullResponseStartFrame":
            self.open(response, assistant=True)
            self.tracker.observer._remember_response(frame.id, response.span, response)
        elif kind == "LLMTextFrame":
            self.open(response)
            self.tracker.observer._remember_response(frame.id, response.span, None)
        elif kind == "TTSAudioRawFrame" and self.audio and self.tracker.observer.capture_agent_audio_attachments:
            if response.model and response.model.span and self.audio.file is None:
                self.audio.rate, self.audio.channels = frame.sample_rate, frame.num_channels
                self.audio.audio.extend(frame.audio)

    def finish(self, response, data):
        self.open(response)
        if self.responses.get(response.id) is response:
            del self.responses[response.id]
        if response.id:
            self.completed.append(response.id)
        model = response.model
        status = data.get("status")
        ended = self.tracker.clock.wall()
        usage = data.get("usage")
        if isinstance(usage, dict):
            model.report_usage(
                _parse_openai_audio_usage_metrics(usage),
                metadata={"contrib.pipecat.usage": usage},
            )
        for index, item in enumerate(data.get("output") or []):
            response.item(index, _identifier(item.get("id"))).update(item)
        if response.created and any(part.parts or part.arguments for part in response.items.values()):
            model.content()
        details = data.get("status_details")
        reason = details.get("reason") if isinstance(details, dict) else None
        messages, choices = [], []
        for _, item in sorted(response.items.items()):
            message = item.message()
            messages.append(message)
            choices.append(item.choice(message, status, reason))
        if messages:
            response.span.log(output=messages)
        if status != "completed":
            response.span.log(metadata={"contrib.pipecat.incomplete": True})
        if response.interrupted or status in {"cancelled", "canceled"}:
            response.span.log(metadata={"contrib.pipecat.interrupted": True})
        error = "Realtime response failed" if status == "failed" else None
        if error:
            response.span.log(error=error)
        model.finish(end_time=ended, output=choices or None, error=error)
        response.span.end(end_time=ended)
        response.ended = True
        response.items.clear()
        response.model = None
        response.links.clear()
        response.inputs.clear()
        response.settings.clear()
        if response.stopped or status != "completed":
            response.stop_turn(self.tracker.clock, incomplete=status != "completed")

    def close(self):
        if self.tracker.connection is self:
            self.tracker.connection = None
            # Serialize the disconnect behind the server speech frames, even
            # if the observer has yet to process the corresponding start.
            self.tracker.user_speech(self, None, False, incomplete=True)
        for response in list(self.responses.values()):
            self.finish(response, {})
        self.requesters.clear()
        self.results.clear()
        self.context.clear()
        self.tools.clear()
        self.pending.clear()
        self.outbound.clear()
        self.speech.clear()
        self.transcripts.clear()
        self.transcript_starts.clear()
        self.settings.clear()
        self.request = None
        self.current = self.audio = self.task = None
