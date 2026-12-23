"""GPT-Live duplex sessions on the stock OpenAI plugin and LiveKit Inference.

Recorded with real provider calls through ``LiveCassette`` and replayed offline
over a loopback WebSocket. Re-record (never in CI) from ``py/`` with:

    BRAINTRUST_LIVEKIT_RECORD_REALTIME=1 \
    BRAINTRUST_LIVEKIT_RECORD_KEY_FILE=/path/to/.env \
    BRAINTRUST_LIVEKIT_INFERENCE_KEY_FILE=/path/to/livekit-cloud.env \
    nox -s "test_livekit_agents(latest)" -- -k "test_gpt_live_conversation"

Repeat for every ``livekit-agents`` matrix version. The key files hold
``OPENAI_API_KEY`` and LiveKit Cloud ``LIVEKIT_API_KEY``/``LIVEKIT_API_SECRET``.
"""

import asyncio
import io
import json
import os
import time
from pathlib import Path

import pytest
from braintrust import logger
from braintrust._audio.config import AudioEncoding, AudioRecordingOptions
from braintrust.integrations.livekit_agents.test_realtime_helpers import LiveCassette, RealtimeCassette


ROUTES = ("plugin", "inference")
INSTRUCTIONS = (
    "You are a phone agent for a fictional demo store. Use lookup_order for any order status question. "
    "Speak English. Keep each reply to one or two short sentences unless the caller asks for detail."
)


def named(rows, name):
    return [row for row in rows if row.get("span_attributes", {}).get("name") == name]


def _live_model(route, tape, *, conn_options=None):
    from livekit.agents import APIConnectOptions

    options = conn_options or APIConnectOptions(max_retry=0)
    if route == "plugin":
        from livekit.plugins import openai

        return openai.realtime.GPTLiveModel(api_key="test-key", base_url=tape.base_url, conn_options=options)
    from livekit.agents import inference

    return inference.DuplexModel(
        "openai/gpt-live-1", base_url=tape.base_url, conn_options=options, **tape.inference_credentials()
    )


class Conversation:
    """Drives one scripted call through a real AgentSession, RoomIO and local LiveKit server."""

    def __init__(self, route, tape, rooms, folder):
        self.route, self.tape, self.rooms, self.folder = route, tape, rooms, folder
        self.states = []
        self.tool_updates = []
        self.items = []
        self.changed = asyncio.Event()
        self.queue = asyncio.Queue()
        self.session = self.model = self.source = self.pump = None
        self.nested = {}
        self.controllers = []

    def tool(self):
        from livekit.agents import RunContext, function_tool

        nested = self.nested

        @function_tool
        async def lookup_order(ctx: RunContext, order_id: str) -> dict:
            """Look up the delivery status of a fictional demo order."""
            # Customer spans opened inside the tool, before and after its first update.
            with logger.start_span(name="order_database") as span:
                nested["before"] = span
            await ctx.update("Checking the order system.")
            await asyncio.sleep(0.3)
            with logger.start_span(name="carrier_lookup") as span:
                nested["after"] = span
            return {"order_id": order_id, "status": "in_transit", "delivery": "Friday"}

        return lookup_order

    def _state(self, event):
        self.states.append((time.monotonic(), event.new_state))
        self.changed.set()

    def _tool(self, event):
        self.tool_updates.append((time.monotonic(), event.update))
        self.changed.set()

    def _item(self, event):
        self.items.append((time.monotonic(), event.item))
        self.changed.set()

    async def until(self, predicate, timeout=45):
        deadline = time.monotonic() + timeout
        while not predicate():
            self.changed.clear()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("conversation did not reach the expected state")
            try:
                await asyncio.wait_for(self.changed.wait(), min(remaining, 0.25))
            except asyncio.TimeoutError:
                pass

    def quiet_for(self, seconds, since=0.0):
        """The agent has listened for ``seconds`` after speaking at least once after ``since``."""

        def check():
            spoke = any(at >= since and state == "speaking" for at, state in self.states)
            if not spoke or not self.states or self.states[-1][1] != "listening":
                return False
            return time.monotonic() - self.states[-1][0] >= seconds

        return check

    def say(self, filename):
        data = (self.folder / filename).read_bytes() + bytes(24000)
        for offset in range(0, len(data), 480):
            self.queue.put_nowait(data[offset : offset + 480])

    async def feed(self):
        from livekit import rtc

        while True:
            data = self.queue.get_nowait() if not self.queue.empty() else bytes(480)
            await self.source.capture_frame(
                rtc.AudioFrame(data=data, sample_rate=24000, num_channels=1, samples_per_channel=len(data) // 2)
            )

    async def run(self, *, interrupt=True, configure=None, close_at_tool=False, after_greeting=None):
        from braintrust.integrations.livekit_agents.compat import state_for
        from livekit import rtc
        from livekit.agents import Agent, AgentSession

        self.model = _live_model(self.route, self.tape)
        self.session = AgentSession(llm=self.model)
        self.session.on("agent_state_changed", self._state)
        self.session.on("tool_execution_updated", self._tool)
        self.session.on("conversation_item_added", self._item)
        if configure is not None:
            configure(self.session)
        self.source = rtc.AudioSource(24000, 1)
        track = rtc.LocalAudioTrack.create_audio_track("caller", self.source)
        try:
            await self.session.start(
                Agent(instructions=INSTRUCTIONS, tools=[self.tool()]), room=self.rooms[0], record=False
            )
            owner = state_for(self.session)
            self.controllers = list(owner.realtime.values()) if owner is not None else []
            # GPT-Live's clock advances with input audio, as with a joined caller.
            await self.rooms[1].local_participant.publish_track(
                track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
            )
            self.pump = asyncio.create_task(self.feed())
            greeting = self.session.generate_reply(instructions="Greet the caller in one short sentence.")
            await asyncio.wait_for(greeting.wait_for_playout(), 30)
            if after_greeting is not None:
                after_greeting(self.session)
            await self.until(self.quiet_for(1.0), timeout=30)
            self.say("order-24khz.pcm")
            if close_at_tool:
                # Shut down while the tool, its speech and a hosted response are in flight.
                await self.until(lambda: any(u.type == "tool_call_started" for _, u in self.tool_updates), 60)
                return
            await self.until(
                lambda: any(update.type == "tool_call_ended" for _, update in self.tool_updates), timeout=60
            )
            ended = next(at for at, update in self.tool_updates if update.type == "tool_call_ended")
            await self.until(self.quiet_for(3.0, since=ended), timeout=60)
            asked = time.monotonic()
            self.say("followup-24khz.pcm")
            if interrupt:
                # Interrupt the long answer once it has played for a moment.
                # The question lasts about four seconds; then wait for the agent to be speaking.
                await self.until(
                    lambda: time.monotonic() > asked + 4.5 and bool(self.states) and self.states[-1][1] == "speaking",
                    timeout=60,
                )
                await asyncio.sleep(1.5)
                self.session.interrupt()
            await self.until(self.quiet_for(3.0, since=asked), timeout=60)
        finally:
            if self.pump is not None:
                self.pump.cancel()
                await asyncio.gather(self.pump, return_exceptions=True)
            await self.session.aclose()
            await self.source.aclose()
            await self.model.aclose()


def merged(rows):
    spans = {}
    for row in rows:
        span = spans.setdefault(row["span_id"], {})
        for key, value in row.items():
            if isinstance(value, dict) and isinstance(span.get(key), dict):
                span[key] = {**span[key], **value}
            else:
                span[key] = value
    return list(spans.values())


def parent(span):
    return (span.get("span_parents") or [None])[0]


def compact(text):
    return "".join(text.split()).replace("\u2019", "'")


def recorded(tape):
    """Facts from the provider's own recorded events, never from our spans."""
    facts = {"responses": {}, "calls": {}, "usage": None, "assistant": "", "user": "", "ungrouped": False}
    closing = False
    for entry in tape.events:
        event = entry["message"]
        kind = event["type"]
        if entry["direction"] == "send":
            closing = closing or kind == "session.close"
            continue
        if closing and kind in ("session.output_transcript.delta", "session.input_transcript.delta"):
            # LiveKit drops transcript text that arrives while it closes.
            facts["ungrouped"] = True
            continue
        if kind == "session.started":
            facts["model"] = event["session"]["model"]
        elif kind in ("session.usage.updated", "session.closed") and event.get("usage"):
            facts["usage"] = event["usage"]["seconds"]
        elif kind == "session.output_transcript.delta":
            facts["assistant"] += event["delta"]
        elif kind == "session.input_transcript.delta":
            facts["user"] += event["delta"]
        elif kind == "response.event":
            inner = event["event"]
            if inner["type"] == "response.created":
                facts["responses"][inner["response"]["id"]] = None
                current = inner["response"]["id"]
            elif inner["type"] == "response.output_item.done" and inner["item"]["type"] == "function_call":
                facts["calls"][inner["item"]["call_id"]] = current
                facts["arguments"] = json.loads(inner["item"]["arguments"])
            elif inner["type"] == "response.completed":
                facts["responses"][inner["response"]["id"]] = inner["response"]["usage"]
    return facts


# Route and mode, with the audio directions each mode opts into. Content modes:
# native, restricted (redaction from the start), revoked (redaction enabled
# after the greeting) and degraded (both private hooks unavailable).
MODES = {
    ("plugin", "native"): ("USER", "AGENT"),
    ("inference", "native"): ("USER",),
    ("inference", "restricted"): ("USER", "AGENT"),
    ("inference", "revoked"): ("USER", "AGENT"),
    ("plugin", "degraded"): ("AGENT",),
}
SOURCES = {"USER": "session-input", "AGENT": "agent-output"}


def observe_audio(monkeypatch):
    """Keep encoded audio parts and their attachments instead of uploading them."""
    from braintrust._audio.session import AudioSessionRecorder

    audio = {"uploads": [], "encoded": {}}
    original_export = AudioSessionRecorder._export

    async def observe_export(instance, result):
        audio["encoded"][f"part-{result.meta.index}"] = result.meta
        return await original_export(instance, result)

    def uploaded(attachment):
        audio["uploads"].append(attachment)
        return {"upload_status": "done"}

    monkeypatch.setattr(AudioSessionRecorder, "_export", observe_export)
    monkeypatch.setattr(logger.Attachment, "upload", uploaded)
    return audio


def envelope(samples, size):
    samples = samples[: len(samples) // size * size].reshape(-1, size)
    return (samples**2).mean(axis=1) ** 0.5


def best_match(template, signal):
    """Highest Pearson correlation of ``template`` at any lag within ``signal``."""
    import numpy as np

    windows = np.lib.stride_tricks.sliding_window_view(signal, len(template))
    centered = windows - windows.mean(axis=1, keepdims=True)
    reference = template - template.mean()
    denominator = np.linalg.norm(centered, axis=1) * np.linalg.norm(reference)
    return float(np.max(centered @ reference / np.where(denominator == 0, np.inf, denominator)))


def check_audio(spans, audio, directions, tape, folder):
    """Decode every channel and compare it with the audio that was actually supplied and generated."""
    import base64

    import av
    import numpy as np

    session = named(spans, "session")[0]
    segments = session["metadata"]["audio.segments"]
    sources = [SOURCES[direction] for direction in directions]
    uploads = audio["uploads"]
    assert uploads and len(uploads) == len(segments)
    timeline = {source: [] for source in sources}
    labeled = set()
    for attachment in uploads:
        identifier = attachment.reference["filename"].removesuffix(".ogg")
        declared, meta = segments[identifier], audio["encoded"][identifier]
        with av.open(io.BytesIO(attachment.data)) as container:
            frames = list(container.decode(audio=0))
        assert sum(frame.samples for frame in frames) == meta.sample_count
        assert abs(declared["duration_ms"] - meta.sample_count / 48) <= 1
        data = np.concatenate([frame.to_ndarray() for frame in frames], axis=1)
        # One decoded channel per opted-in direction, each labeled only with its own source.
        assert data.shape[0] == len(sources) == len(declared["channels"])
        for index, source in enumerate(sources):
            assert declared["channels"][str(index)]["sources"] in ([], [source])
            if declared["channels"][str(index)]["sources"]:
                labeled.add(source)
            timeline[source].append((declared["start_offset_ms"], data[index]))
    assert labeled == set(sources)
    end_ms = max(segment["start_offset_ms"] + segment["duration_ms"] for segment in segments.values())

    def channel(source):
        total = np.zeros(int(end_ms * 48) + 48)
        for start, samples in timeline[source]:
            offset = int(round(start * 48))
            total[offset : offset + len(samples)] = samples[: len(total) - offset]
        return total

    if "session-input" in sources:
        # The caller's question, through RTC and Opus, is on the user channel.
        expected = np.frombuffer((folder / "order-24khz.pcm").read_bytes(), dtype="<i2").astype(float) / 32768
        assert best_match(envelope(expected, 240), envelope(channel("session-input"), 480)) > 0.8
    speeches = named(spans, "agent_speech")
    selections = [selection for speech in speeches for selection in speech["metadata"]["audio.selections"].values()]
    assert selections
    for selection in selections:
        assert 0 <= selection["start_offset_ms"] <= selection["end_offset_ms"] <= end_ms + 1
    if "agent-output" in sources:
        # Each completed playback selection on the agent channel is audio the
        # provider generated: find it in the recorded output stream.
        generated = np.frombuffer(
            b"".join(
                base64.b64decode(entry["message"]["delta"])
                for entry in tape.events
                if entry["direction"] == "receive" and entry["message"]["type"] == "session.output_audio.delta"
            ),
            dtype="<i2",
        ).astype(float)
        generated = envelope(generated / 32768, 240)
        agent = channel("agent-output")
        checked = 0
        for speech in speeches:
            if speech["metadata"].get("contrib.livekit.interrupted"):
                continue
            for selection in speech["metadata"]["audio.selections"].values():
                start, end = selection["start_offset_ms"], selection["end_offset_ms"]
                if end - start < 1000:
                    continue
                played = envelope(agent[start * 48 : end * 48], 480)
                assert best_match(played, generated) > 0.8
                checked += 1
        assert checked


def _assert_usage_writes(memory_logger, tape, *, expected_metrics=None):
    rows = [record.get() for record in memory_logger.logs]
    (start,) = named(rows, "livekit.live")
    rows = [row for row in rows if row["span_id"] == start["span_id"]]
    usage = [
        event["usage"]
        for event in tape.delivered
        if event["type"] in ("session.usage.updated", "session.closed") and isinstance(event.get("usage"), dict)
    ]
    assert len(usage) >= 2
    assert [
        row["metadata"]["contrib.livekit.usage"] for row in rows if "contrib.livekit.usage" in row.get("metadata", {})
    ] == usage
    if expected_metrics is None:
        expected_metrics = {"usage_seconds": usage[-1]["seconds"]}
        if "paused_seconds" in usage[-1]:
            expected_metrics["usage_standby_seconds"] = usage[-1]["paused_seconds"]
    end = next(i for i, row in enumerate(rows) if "end" in row.get("metrics", {}))
    usage_writes = [
        (i, {key: value for key, value in row.get("metrics", {}).items() if key.startswith("usage_")})
        for i, row in enumerate(rows)
    ]
    assert [(i, metrics) for i, metrics in usage_writes if metrics] == (
        [(end - 1, expected_metrics)] if expected_metrics else []
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "termination"),
    [("plugin", "drop"), ("plugin", "partial"), ("inference", "partial"), ("plugin", "billing_error")],
)
async def test_gpt_live_partial_usage(rooms, memory_logger, monkeypatch, vcr_cassette_dir, route, termination):
    from braintrust.integrations.livekit_agents import setup_livekit_agents

    monkeypatch.delenv("BRAINTRUST_LIVEKIT_RECORD_REALTIME", raising=False)
    drop = termination != "partial"
    attempts = []
    if termination == "billing_error":
        log = logger.SpanImpl.log

        def fail_billing_write(span, **fields):
            if span.name == "livekit.live" and "usage_seconds" in (fields.get("metrics") or {}):
                attempts.append(span.span_id)
                raise RuntimeError("usage write failed")
            return log(span, **fields)

        monkeypatch.setattr(logger.SpanImpl, "log", fail_billing_write)

    setup_livekit_agents()
    folder = Path(vcr_cassette_dir)
    async with LiveCassette(
        folder / f"gpt-live-{route}.json", route=route, drop_final_report=drop, partial_usage=not drop
    ) as tape:
        call = Conversation(route, tape, rooms, folder)
        await call.run()

    assert tape.dropped == (["session.closed"] if drop else [])
    expected = None
    if termination == "billing_error":
        expected = {}
    elif not drop:
        latest = [event["usage"]["seconds"] for event in tape.delivered if event["type"] == "session.usage.updated"]
        assert len(latest) >= 2
        expected = {"usage_seconds": latest[-1], "usage_standby_seconds": 0 if route == "plugin" else 0.25}
    _assert_usage_writes(memory_logger, tape, expected_metrics=expected)
    (live,) = named(memory_logger.pop(), "livekit.live")
    assert live["metadata"].get("contrib.livekit.incomplete", False) is drop
    assert "end" in live["metrics"]
    assert attempts == ([live["span_id"]] if termination == "billing_error" else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES)
async def test_gpt_live_reconnect_after_incomplete_log_failure(memory_logger, monkeypatch, vcr_cassette_dir, route):
    from aiohttp import web
    from braintrust.integrations.livekit_agents import setup_livekit_agents
    from livekit.agents import Agent, AgentSession, APIConnectOptions

    monkeypatch.delenv("BRAINTRUST_LIVEKIT_RECORD_REALTIME", raising=False)
    setup_livekit_agents()
    drop = asyncio.Event()
    second_started = asyncio.Event()
    connections = []
    failures = []
    billed = None
    log = logger.SpanImpl.log

    def fail_first_incomplete_write(span, **fields):
        if span.name == "livekit.live" and (fields.get("metadata") or {}).get("contrib.livekit.incomplete"):
            if not failures:
                failures.append(span.span_id)
                raise RuntimeError("incomplete metadata write failed")
        return log(span, **fields)

    monkeypatch.setattr(logger.SpanImpl, "log", fail_first_incomplete_write)

    class ReconnectCassette(RealtimeCassette):
        async def _connect(self, request):
            nonlocal billed
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            try:
                connections.append(await ws.receive_json())
                assert connections[-1]["type"] == "session.start"
                events = [entry["message"] for entry in self.events if entry["direction"] == "receive"]
                started = next(event for event in events if event["type"] == "session.started")
                if len(connections) == 1:
                    await ws.send_json(started)
                    updates = [event for event in events if event["type"] == "session.usage.updated"]
                    assert len(updates) >= 2
                    for update in updates:
                        usage = {**update["usage"], "paused_seconds": 0.25}
                        await ws.send_json({**update, "usage": usage})
                        billed = {"usage_seconds": usage["seconds"], "usage_standby_seconds": 0.25}
                    await drop.wait()
                    await ws.close(code=1011)
                else:
                    assert len(connections) == 2
                    await ws.send_json(
                        {
                            **started,
                            "event_id": started["event_id"] + "_reconnected",
                            "session": {**started["session"], "id": started["session"]["id"] + "_reconnected"},
                        }
                    )
                    async for item in ws:
                        if item.json()["type"] == "session.close":
                            closed = next(event for event in events if event["type"] == "session.closed")
                            await ws.send_json({key: value for key, value in closed.items() if key != "usage"})
                            break
            except Exception as exc:
                self.error = exc
                second_started.set()
            finally:
                await ws.close()
            return ws

    path = Path(vcr_cassette_dir) / f"gpt-live-{route}.json"
    async with ReconnectCassette(path, operation="live/sessions") as tape:
        model = _live_model(route, tape, conn_options=APIConnectOptions(max_retry=1, retry_interval=0))
        session = AgentSession(llm=model)
        try:
            await session.start(Agent(instructions=INSTRUCTIONS), record=False)

            @session._activity._rt_session.duplex_session.on("openai_server_event_received")
            def on_event(event):
                if event["type"] == "session.started" and event["event_id"].endswith("_reconnected"):
                    second_started.set()

            drop.set()
            await asyncio.wait_for(second_started.wait(), 10)
        finally:
            drop.set()
            await session.aclose()
            await model.aclose()

    assert len(connections) == 2
    rows = [record.get() for record in memory_logger.logs]
    first, second = named(rows, "livekit.live")
    assert failures == [first["span_id"]]
    assert billed is not None
    observed = []
    for start in (first, second):
        span_rows = [row for row in rows if row["span_id"] == start["span_id"]]
        usage_writes = [
            {key: value for key, value in row.get("metrics", {}).items() if key.startswith("usage_")}
            for row in span_rows
        ]
        observed.append(
            (
                [metrics for metrics in usage_writes if metrics],
                sum("end" in row.get("metrics", {}) for row in span_rows),
            )
        )
    assert observed == [([billed], 1), ([], 1)]

    first, second = named(memory_logger.pop(), "livekit.live")
    assert second["metadata"]["contrib.livekit.connection"] == 2
    assert second["metadata"]["contrib.livekit.session_id"] == first["metadata"]["contrib.livekit.session_id"] + (
        "_reconnected"
    )
    assert "contrib.livekit.usage" not in second["metadata"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("route", "mode"), list(MODES), ids=[f"{route}-{mode}" for route, mode in MODES])
async def test_gpt_live_conversation(rooms, memory_logger, monkeypatch, vcr_cassette_dir, route, mode):
    from braintrust.integrations.livekit_agents import gpt_live, setup_livekit_agents
    from braintrust.integrations.livekit_agents.patchers import GPTLiveToolContextPatcher, GPTLiveTranscriptPatcher

    monkeypatch.setenv("BRAINTRUST_LEGACY_IDS", "false")
    logger._state._reset_id_generator()
    directions = MODES[(route, mode)]
    for direction in directions:
        monkeypatch.setenv(f"BRAINTRUST_CAPTURE_{direction}_AUDIO_ATTACHMENTS", "true")
    audio = observe_audio(monkeypatch)
    setup_livekit_agents(audio=AudioRecordingOptions(encoding=AudioEncoding()))
    if mode == "degraded":
        # Both private hooks unavailable: the wrappers pass straight through.
        def passthrough(wrapped, instance, args, kwargs):
            return wrapped(*args, **kwargs)

        monkeypatch.setattr(GPTLiveTranscriptPatcher, "wrapper", staticmethod(passthrough))
        monkeypatch.setattr(GPTLiveToolContextPatcher, "wrapper", staticmethod(passthrough))
        monkeypatch.setattr(gpt_live, "_burst_hook_active", lambda: False)

    def configure(session):
        if mode == "restricted":
            session._redaction_enabled = True

    def revoke(session):
        if mode == "revoked":
            session._redaction_enabled = True

    folder = Path(vcr_cassette_dir)
    async with LiveCassette(folder / f"gpt-live-{route}.json", route=route) as tape:
        call = Conversation(route, tape, rooms, folder)
        await call.run(configure=configure, after_greeting=revoke)
    if not tape.record:
        _assert_usage_writes(memory_logger, tape)
    rows = memory_logger.pop()
    if artifact_dir := os.getenv("BRAINTRUST_LIVEKIT_GPT_LIVE_ARTIFACT_DIR"):
        from braintrust.bt_json import bt_dumps

        destination = Path(artifact_dir)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / f"{route}-{mode}.json").write_text(bt_dumps(rows))
        for attachment in audio["uploads"]:
            (destination / f"{route}-{mode}-{attachment.reference['filename']}").write_bytes(attachment.data)

    # The replay followed the recording: no early-close jumps, and client events
    # released at most a few server events ahead of their input-audio gate.
    assert not tape.dropped and not tape.jumped and not tape.skipped
    assert len(tape.forced) <= 4 and all(deficit <= 24000 for _, deficit in tape.forced), tape.forced
    facts = recorded(tape)
    if route == "inference":
        assert tape.query_model == "openai/gpt-live-1"
    spans = merged(rows)
    by_id = {span["span_id"]: span for span in spans}
    restricted = mode in ("restricted", "revoked")
    for span in spans:
        assert "end" in span["metrics"], span["span_attributes"]
        if restricted and span["span_attributes"]["name"] not in ("order_database", "carrier_lookup"):
            assert "input" not in span and "output" not in span, span["span_attributes"]
            assert "tools" not in span.get("metadata", {})
    (session,) = named(spans, "session")
    assert not named(spans, "livekit.llm_response"), "GPT-Live bursts are not model responses"

    # One session model operation owns the metered seconds, replaced by the final total.
    (live,) = named(spans, "livekit.live")
    assert parent(live) == session["span_id"] and live["span_attributes"]["type"] == "llm"
    assert live["metadata"]["audio.scope"] == "session"
    assert live["metadata"]["provider"] == {"plugin": "openai", "inference": "livekit"}[route]
    assert live["metadata"]["model"] == facts["model"] == "gpt-live-1"
    assert live["metrics"]["usage_seconds"] == facts["usage"]
    assert live["metadata"]["contrib.livekit.close_reason"] == "close_requested"
    assert "contrib.livekit.incomplete" not in live["metadata"]
    assert live["metadata"].get("contrib.livekit.transcript_ungrouped", False) == facts["ungrouped"]
    assert not any("tokens" in key for key in live["metrics"])
    assert [span for span in spans if "usage_seconds" in span.get("metrics", {})] == [live]

    # Hosted backend responses are session children with their own token usage.
    wrappers = named(spans, "llm_response")
    assert {span["metadata"]["contrib.livekit.response_id"] for span in wrappers} == set(facts["responses"])
    leaves = named(spans, "livekit.live.backend_response")
    assert len(leaves) == len(wrappers)
    for wrapper in wrappers:
        assert parent(wrapper) == session["span_id"]
        assert wrapper["metadata"]["contrib.livekit.delegation_id"].startswith("item_")
        assert not any(key in wrapper["metrics"] for key in ("tokens", "prompt_tokens", "time_to_first_token"))
        (leaf,) = [span for span in leaves if parent(span) == wrapper["span_id"]]
        usage = facts["responses"][wrapper["metadata"]["contrib.livekit.response_id"]]
        assert leaf["span_attributes"]["type"] == "llm"
        assert leaf["metadata"]["model"] == "gpt-5.6-luna"
        assert (leaf["metrics"]["prompt_tokens"], leaf["metrics"]["completion_tokens"], leaf["metrics"]["tokens"]) == (
            usage["input_tokens"],
            usage["output_tokens"],
            usage["total_tokens"],
        )
        assert leaf["metrics"]["time_to_first_token"] > 0
        if not restricted:
            assert leaf["metadata"]["tools"][0]["function"]["name"] == "lookup_order"

    # The actual execution: under its agent turn, requested by the hosted response,
    # open until LiveKit's terminal event, with nested customer spans.
    (call_id,) = facts["calls"]
    (tool,) = [span for span in spans if span.get("metadata", {}).get("gen_ai.tool.call.id") == call_id]
    assert tool["span_attributes"]["name"] == ("tool" if restricted else "lookup_order")
    assert by_id[parent(tool)]["span_attributes"]["name"] == "agent_turn"
    requester = next(
        span for span in wrappers if span["metadata"]["contrib.livekit.response_id"] == facts["calls"][call_id]
    )
    assert [link["context"]["spanId"] for link in tool["metadata"]["links"]] == [requester["span_id"]]
    assert tool["metadata"]["contrib.livekit.tool_updates"] == 1
    before, after = call.nested["before"], call.nested["after"]
    assert tool["metrics"]["end"] >= by_id[after.span_id]["metrics"]["end"]
    if mode == "degraded":
        assert parent(by_id[before.span_id]) != tool["span_id"]
    else:
        assert parent(by_id[before.span_id]) == parent(by_id[after.span_id]) == tool["span_id"]
        if not restricted:
            order = facts["arguments"]["order_id"]
            assert tool["output"] == str({"order_id": order, "status": "in_transit", "delivery": "Friday"})

    # Framework user turns, each with its transcript receipt.
    users = named(spans, "user_turn")
    assert users
    receipts = named(spans, "transcript_received")
    user_receipts = [span for span in receipts if span["metadata"]["audio.source_id"] == "session-input"]
    assert sorted(parent(span) for span in user_receipts) == sorted(span["span_id"] for span in users)
    for span in users:
        assert parent(span) == session["span_id"]
        assert span["metadata"]["contrib.livekit.alignment"] == "unknown"
    ordered = lambda items: sorted(items, key=lambda span: span["metrics"]["start"])
    if not restricted:
        assert compact("".join(span["output"][0]["content"] for span in ordered(user_receipts))) == compact(
            facts["user"]
        )

    # Assistant receipts under the agent turn that played them.
    assistant = [span for span in receipts if span["metadata"]["audio.source_id"] == "agent-output"]
    turns = {span["span_id"]: span for span in named(spans, "agent_turn")}
    assert assistant and all(parent(span) in turns for span in assistant)
    speeches = named(spans, "agent_speech")
    interrupted = [turns[parent(span)] for span in speeches if span["metadata"].get("contrib.livekit.interrupted")]
    assert len(interrupted) == 1
    (late,) = [span for span in assistant if parent(span) == interrupted[0]["span_id"]]
    assert late["metadata"]["contrib.livekit.interrupted"] is True
    for turn in turns.values():
        children = [span for span in spans if parent(span) == turn["span_id"]]
        assert all(child["metrics"]["end"] <= turn["metrics"]["end"] + 0.05 for child in children)
    if mode == "degraded":
        assert all(span["metadata"]["contrib.livekit.transcript_source"] == "conversation_item" for span in assistant)
    elif not restricted:
        played = next(span for span in speeches if parent(span) == interrupted[0]["span_id"])
        assert len(late["output"][0]["content"]) > len(played["output"][0]["content"])
        text = compact("".join(span["output"][0]["content"] for span in ordered(assistant)))
        # Every recorded assistant word arrives in exactly one receipt.
        assert text == compact(facts["assistant"])

    # Recorded audio: decoded channels per opted-in direction, or nothing when
    # content is restricted or revoked.
    if restricted:
        assert not audio["uploads"]
        assert all(segment["state"] == "omitted" for segment in session["metadata"].get("audio.segments", {}).values())
    else:
        check_audio(spans, audio, directions, tape, folder)

    # Disallowed backend content is not retained by the controller either.
    (controller,) = call.controllers
    if restricted:
        assert set(controller.backend) <= {"model"}
    else:
        assert controller.backend["tools"][0]["name"] == "lookup_order"


@pytest.mark.asyncio
async def test_gpt_live_route_qualification(memory_logger):
    from braintrust.integrations.livekit_agents import realtime
    from braintrust.integrations.livekit_agents.gpt_live import route
    from braintrust.integrations.livekit_agents.tracing import Session
    from livekit.agents import AgentSession, inference
    from livekit.agents.llm.duplex_adapter import DuplexRealtimeAdapter
    from livekit.plugins import openai

    class CustomGPTLive(openai.realtime.GPTLiveModel):
        pass

    plugin = openai.realtime.GPTLiveModel(api_key="test-key")
    gateway = inference.DuplexModel("openai/gpt-live-1", api_key="test-key", api_secret="test-secret")
    azure = openai.realtime.GPTLiveModel.with_azure(
        azure_deployment="gpt-live",
        azure_endpoint="https://example.openai.azure.com",
        api_key="test-key",
        responses_options={"model": "backend-deployment"},
    )
    assert route(DuplexRealtimeAdapter(plugin)) == "openai"
    assert route(DuplexRealtimeAdapter(gateway)) == "livekit"
    assert route(DuplexRealtimeAdapter(azure)) is None
    assert route(DuplexRealtimeAdapter(CustomGPTLive(api_key="test-key"))) is None
    assert route(openai.realtime.RealtimeModel(api_key="test-key")) is None
    # Unqualified duplex models keep framework telemetry but get no per-burst model spans.
    owner = Session(AgentSession(), None)
    try:
        for model in (azure, CustomGPTLive(api_key="test-key")):
            assert realtime.bind(owner, None, object(), DuplexRealtimeAdapter(model)) is None
        assert not owner.realtime
    finally:
        await owner.finish()


def test_gpt_live_hook_guards():
    import types

    from braintrust.integrations.livekit_agents.integration import LiveKitAgentsIntegration
    from braintrust.integrations.livekit_agents.patchers import GPTLiveToolContextPatcher, GPTLiveTranscriptPatcher
    from livekit.agents.llm import duplex_adapter

    assert GPTLiveTranscriptPatcher.applies(None, None)
    assert GPTLiveToolContextPatcher.applies(None, None)

    # A changed private signature or shape disables only that hook.
    class Burst:
        def close(self, reason):
            return None

    changed = types.SimpleNamespace(_Burst=Burst)
    assert not GPTLiveTranscriptPatcher.applies(None, None, target=changed)

    class Context:
        def _attach_executor(self, executor):
            return None

    assert not GPTLiveToolContextPatcher.applies(None, None, target=types.SimpleNamespace(RunContext=Context))
    assert not GPTLiveToolContextPatcher.applies(None, None, target=types.SimpleNamespace())

    # Setup is idempotent: the hook is wrapped once.
    LiveKitAgentsIntegration.setup()
    LiveKitAgentsIntegration.setup()
    close = duplex_adapter._Burst.__dict__["close"]
    assert GPTLiveTranscriptPatcher.is_patched(None, None)
    assert not hasattr(close.__wrapped__, "__wrapped__")


@pytest.mark.asyncio
async def test_gpt_live_hook_observer_errors_are_isolated(monkeypatch):
    from braintrust.integrations.livekit_agents import gpt_live
    from braintrust.integrations.livekit_agents.integration import LiveKitAgentsIntegration
    from livekit.agents import llm
    from livekit.agents.llm.duplex_adapter import _Burst
    from livekit.agents.utils import aio

    LiveKitAgentsIntegration.setup()

    class Failing:
        def burst_closed(self, *args):
            raise RuntimeError("observer failure")

    burst = _Burst(
        id="item_test",
        message_ch=aio.Chan(),
        function_ch=aio.Chan(),
        text_ch=aio.Chan(),
        audio_ch=aio.Chan(),
        audio_start_ms=0,
        heard_ms=0,
    )
    burst.transcript = "Still delivered."
    gpt_live._BURSTS[burst.message_ch] = (Failing(), burst.id)
    message = burst.close()
    # LiveKit still receives its message and its channels close.
    assert isinstance(message, llm.ChatMessage) and message.text_content == "Still delivered."
    assert burst.message_ch.closed and burst.text_ch.closed


async def _isolated_call(spec):
    from braintrust.integrations.livekit_agents.conftest import LIVEKIT_URL, room_name, room_token
    from livekit import rtc

    name = room_name()
    pair = (rtc.Room(), rtc.Room())
    await pair[0].connect(LIVEKIT_URL, room_token(name, "agent"))
    await pair[1].connect(LIVEKIT_URL, room_token(name, "caller"))
    try:
        folder = Path(spec["folder"])
        async with LiveCassette(folder / f"gpt-live-{spec['route']}.json", route=spec["route"]) as tape:
            call = Conversation(spec["route"], tape, pair, folder)
            await call.run()
        return [update.type for _, update in call.tool_updates]
    finally:
        await asyncio.gather(pair[0].disconnect(), pair[1].disconnect())


def _isolated_main():
    """Replay one call in a clean process with the requested integrations enabled."""

    from braintrust.test_helpers import init_test_logger

    spec = json.loads(os.environ["BRAINTRUST_GPT_LIVE_ISOLATED"])
    init_test_logger("test-project-livekit-gpt-live")
    with logger._internal_with_memory_background_logger() as memory:
        logger._state._global_bg_logger = logger.LazyValue(lambda: memory, use_mutex=False)
        if spec["openai"]:
            from braintrust.integrations.openai import OpenAIIntegration

            assert OpenAIIntegration.setup()
        if spec["livekit"]:
            from braintrust.integrations.livekit_agents import setup_livekit_agents

            assert setup_livekit_agents()
        tools = asyncio.run(_isolated_call(spec))
        spans = merged(memory.pop())
    print(
        "RESULT "
        + json.dumps(
            {
                "tools": tools,
                "names": sorted(span["span_attributes"]["name"] for span in spans),
                "llm": sorted(
                    span["span_attributes"]["name"] for span in spans if span["span_attributes"].get("type") == "llm"
                ),
                "audio": sorted(
                    key for span in spans for key in span.get("metadata", {}) if key.startswith("audio.segments")
                ),
            }
        )
    )


@pytest.mark.parametrize(
    ("route", "livekit", "openai"),
    [("plugin", True, True), ("inference", False, True)],
    ids=["plugin-both", "inference-openai-only"],
)
def test_gpt_live_integration_ownership(livekit_server, vcr_cassette_dir, route, livekit, openai):
    import subprocess
    import sys

    spec = {"route": route, "livekit": livekit, "openai": openai, "folder": vcr_cassette_dir}
    # Audio capture is off by default: nothing is recorded.
    env = {key: value for key, value in os.environ.items() if not key.startswith("BRAINTRUST_CAPTURE_")}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from braintrust.integrations.livekit_agents.test_gpt_live import _isolated_main; _isolated_main()",
        ],
        env={**env, "BRAINTRUST_GPT_LIVE_ISOLATED": json.dumps(spec), "BRAINTRUST_LEGACY_IDS": "false"},
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    (line,) = [line for line in result.stdout.splitlines() if line.startswith("RESULT ")]
    observed = json.loads(line.removeprefix("RESULT "))
    # The replay matched every recorded client event, so the conversation and
    # its protocol traffic were unchanged by which integrations were enabled.
    calls = [kind for kind in observed["tools"] if kind.startswith("tool_call_")]
    assert calls == ["tool_call_started", "tool_call_updated", "tool_call_ended"]
    assert not observed["audio"]
    if livekit:
        # LiveKit owns its GPT-Live client; OpenAI SDK instrumentation adds nothing.
        responses = observed["names"].count("llm_response")
        assert responses >= 2
        assert observed["llm"] == sorted(["livekit.live"] + ["livekit.live.backend_response"] * responses)
    else:
        # Without LiveKit instrumentation no GPT-Live spans exist, and none are substituted.
        assert observed["names"] == ["carrier_lookup", "order_database"]


@pytest.mark.asyncio
async def test_gpt_live_shutdown_mid_tool(rooms, memory_logger, monkeypatch, vcr_cassette_dir):
    """Replay perturbation: the app closes while a tool, its turn and backend work are running.

    The recording ran the whole call, so the replay jumps from the early close
    to the recorded close. Server events in between are dropped (and counted),
    and the final usage is the recorded full-call total, not a measured
    early-close total: the test checks that the last delivered total wins.
    """
    from braintrust.integrations.livekit_agents import setup_livekit_agents

    monkeypatch.setenv("BRAINTRUST_LEGACY_IDS", "false")
    logger._state._reset_id_generator()
    setup_livekit_agents()
    folder = Path(vcr_cassette_dir)
    async with LiveCassette(folder / "gpt-live-plugin.json", route="plugin", early_close=True) as tape:
        call = Conversation("plugin", tape, rooms, folder)
        await call.run(close_at_tool=True)
    # Only the tool continuation the recording answered later may go unanswered.
    assert set(tape.skipped) <= {"session.thinking.append", "response.item.create", "response.create"}, tape.skipped
    # The close really was early: recorded traffic was jumped over.
    assert tape.dropped and "session.closed" not in tape.dropped
    spans = merged(memory_logger.pop())
    assert all("end" in span["metrics"] for span in spans)
    (live,) = named(spans, "livekit.live")
    delivered = [
        event["usage"]["seconds"]
        for event in tape.delivered
        if event["type"] in ("session.usage.updated", "session.closed") and event.get("usage")
    ]
    assert live["metrics"]["usage_seconds"] == delivered[-1]
    assert "contrib.livekit.incomplete" not in live["metadata"]
    (tool,) = named(spans, "lookup_order")
    ended = [update for _, update in call.tool_updates if update.type == "tool_call_ended"]
    if ended and ended[0].status == "done":
        # LiveKit let the tool finish while closing; the span follows its terminal event.
        assert "contrib.livekit.incomplete" not in tool["metadata"]
        assert tool["metrics"]["end"] >= named(spans, "carrier_lookup")[0]["metrics"]["end"]
    else:
        assert tool["metadata"]["contrib.livekit.incomplete"] is True
    # Backend work the local shutdown abandoned is not reported as a provider error.
    wrappers = named(spans, "llm_response") + named(spans, "livekit.live.backend_response")
    statuses = {span["metadata"]["contrib.livekit.response_status"] for span in wrappers}
    assert statuses <= {"completed", "session_closed"} and "completed" in statuses
    for span in wrappers:
        if span["metadata"]["contrib.livekit.response_status"] == "session_closed":
            assert "error" not in span and span["metadata"]["contrib.livekit.incomplete"] is True
    open_turn = next(span for span in named(spans, "agent_turn") if span["span_id"] == tool["span_parents"][0])
    assert open_turn["metadata"]["turn.incomplete"] is True
    assert open_turn["metrics"]["end"] >= tool["metrics"]["end"]


@pytest.mark.asyncio
@pytest.mark.parametrize("hook", ["active", "absent", "failing"])
async def test_gpt_live_tool_dispatch_context(memory_logger, monkeypatch, hook):
    """LiveKit's real tool executor: caller context survives every hook state, and a
    second dispatch of a running call_id neither replaces nor orphans the first."""
    from braintrust import current_span
    from braintrust.integrations.livekit_agents import gpt_live, setup_livekit_agents
    from braintrust.integrations.livekit_agents.compat import STATE_ATTR
    from braintrust.integrations.livekit_agents.patchers import GPTLiveToolContextPatcher
    from braintrust.integrations.livekit_agents.tracing import Session
    from livekit.agents import AgentSession, RunContext, function_tool, llm
    from livekit.agents.voice.speech_handle import SpeechHandle
    from livekit.agents.voice.tool_executor import _ToolExecutor

    monkeypatch.setenv("BRAINTRUST_LEGACY_IDS", "false")
    setup_livekit_agents()
    if hook == "absent":
        monkeypatch.setattr(
            GPTLiveToolContextPatcher,
            "wrapper",
            staticmethod(lambda wrapped, instance, args, kwargs: wrapped(*args, **kwargs)),
        )
    elif hook == "failing":

        def fail(context):
            raise RuntimeError("hook failure")

        monkeypatch.setattr(gpt_live, "_owner_of", fail)

    session = AgentSession()
    owner = Session(session, None)
    setattr(session, STATE_ATTR, owner)
    gpt_live.Tools.for_owner(owner)
    release, ended = asyncio.Event(), asyncio.Event()
    session.on("tool_execution_updated", lambda event: event.update.type == "tool_call_ended" and ended.set())
    nested = {}

    @function_tool
    async def lookup_order(ctx: RunContext, order_id: str) -> dict:
        """Look up a fictional demo order."""
        with logger.start_span(name="order_database") as span:
            nested["span"] = span
        await ctx.update("Checking the order system.")
        await release.wait()
        return {"order_id": order_id}

    executor = _ToolExecutor()
    call = llm.FunctionCall(call_id="call_demo", name="lookup_order", arguments='{"order_id": "A1"}')
    handle = SpeechHandle.create()

    # The executor is instrumented by setup; route its calls to GPT-Live tools
    # without starting a provider session.
    monkeypatch.setattr(gpt_live, "owns", lambda instrumented, context: instrumented is owner)

    def dispatch():
        context = RunContext(session=session, speech_handle=handle, function_call=call)
        return executor.execute(tool=lookup_order, run_ctx=context, raw_arguments={"order_id": "A1"})

    try:
        with logger.start_span(name="outer") as outer:
            await dispatch()  # returns at the tool's first update
            assert current_span() is outer
            with pytest.raises(ValueError, match="already running"):
                await dispatch()
            assert current_span() is outer
            release.set()
            await asyncio.wait_for(ended.wait(), 5)
            await asyncio.sleep(0)
            assert not owner.live_tools.dispatches
    finally:
        await owner.finish()
    spans = merged(memory_logger.pop())
    by_id = {span["span_id"]: span for span in spans}
    (tool,) = [span for span in spans if span.get("metadata", {}).get("gen_ai.tool.call.id") == "call_demo"]
    # Finished by LiveKit's terminal event, not by session close. With no agent
    # running, LiveKit fails delivering the final result: status "error".
    assert "end" in tool["metrics"] and "contrib.livekit.incomplete" not in tool["metadata"]
    assert tool["error"] == "LiveKit tool operation failed"
    assert "output" not in tool
    assert tool["metadata"]["contrib.livekit.tool_updates"] == 1
    expected = tool["span_id"] if hook == "active" else outer.span_id
    assert parent(by_id[nested["span"].span_id]) == expected
