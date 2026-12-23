"""Direct GPT-Live sessions, replayed through the real OpenAI client.

``_test_live_sessions.py`` describes the recorded calls and how to record them.
"""

import asyncio
import base64
import contextlib
import gc
import json
import os
import socket
import subprocess
import sys
import textwrap
import threading
import time
from types import SimpleNamespace

import braintrust
import openai
import pytest
from braintrust import logger, wrap_openai
from braintrust._audio._test_api import braintrust_api, merged
from braintrust._audio.connection import ConnectionAudio
from braintrust._audio.g711 import decode_ulaw
from braintrust._audio.schema import SCHEMA_VERSION
from braintrust._audio.session import AudioSessionRecorder
from braintrust._audio.types import AudioChannel
from braintrust.integrations.openai import _live
from braintrust.integrations.openai._test_live_sessions import Call, Client, Hosted, Refused, Tape, serving
from braintrust.integrations.test_utils import run_in_subprocess, verify_autoinstrument_script
from braintrust.test_helpers import init_test_logger
from websockets.exceptions import ConnectionClosedError


LIVE = "contrib.openai.live."
USER_AUDIO = "BRAINTRUST_CAPTURE_USER_AUDIO_ATTACHMENTS"
AGENT_AUDIO = "BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS"
AUDIO_ON = {USER_AUDIO: "true", AGENT_AUDIO: "true"}
# For calls that end while someone is talking, which no recording does.
UNFINISHED = {"type": "session.input_transcript.delta", "delta": " Wait", "start_ms": 0, "end_ms": 200}
# The client raises its own error instead if audio was still queued.
DROPPED = (ConnectionClosedError, openai.WebSocketConnectionClosedError)


@pytest.fixture(autouse=True, scope="module")
def no_uploads():
    """Point Braintrust at a closed local port, here and in subprocesses."""
    with pytest.MonkeyPatch.context() as patch:
        for name in ("BRAINTRUST_API_URL", "BRAINTRUST_APP_URL"):
            patch.setenv(name, "http://127.0.0.1:1")
        yield


@pytest.fixture(autouse=True)
def audio_settings(monkeypatch):
    monkeypatch.delenv(USER_AUDIO, raising=False)
    monkeypatch.delenv(AGENT_AUDIO, raising=False)


@pytest.fixture
def recordings(monkeypatch):
    """Recordings that were asked to finish, which they do in the background."""
    finish, finishing = ConnectionAudio.finish, []

    def finish_and_remember(self):
        finishing.append(finish(self))
        return finishing[-1]

    monkeypatch.setattr(ConnectionAudio, "finish", finish_and_remember)
    return finishing


@pytest.fixture
def memory_logger(monkeypatch, recordings):
    init_test_logger("test-openai-live")
    with logger._internal_with_memory_background_logger() as bgl:
        # The override above is per thread, and spans can also end on ours.
        monkeypatch.setattr(logger._state, "_global_bg_logger", logger.LazyValue(lambda: bgl, use_mutex=False))
        yield bgl
        # Leave nothing to end or upload later, when the real logger is back.
        gc.collect()
        _live._closer.end_all()
        for recording in recordings:
            recording.result(20)


def sync_client(tape):
    return wrap_openai(openai.OpenAI(api_key="test-key", base_url=tape.base_url))


def async_client(tape):
    return wrap_openai(openai.AsyncOpenAI(api_key="test-key", base_url=tape.base_url))


def replay(scenario, *, is_async=False, on_event=None, **tape_options):
    """Run one whole call and return what the application and the provider saw."""
    call = Call(scenario, on_event=on_event)
    with serving(Tape(scenario, **tape_options)) as tape:
        if is_async:
            asyncio.run(call.arun(async_client(tape).live.connect()))
        else:
            call.run(sync_client(tape).live.connect())
    return call, tape


def name(row):
    return row["span_attributes"]["name"]


def named(rows, wanted):
    return [row for row in rows if name(row) == wanted]


def only(rows, wanted):
    (row,) = named(rows, wanted)
    return row


def children(rows, parent):
    return [row for row in rows if parent["span_id"] in (row.get("span_parents") or ())]


def heard(call, kind):
    """One direction's transcript, exactly as OpenAI sent it."""
    return "".join(event.delta for event in call.events if event.type == f"session.{kind}_transcript.delta")


def turns(rows, session, turn_name):
    """The transcript spans of one speaker's turns, checked against the turns they belong to."""
    transcripts = []
    for turn in named(children(rows, session), turn_name):
        (transcript,) = children(rows, turn)
        assert name(transcript) == "transcript_received"
        assert transcript["metadata"]["turn.id"] == turn["metadata"]["turn.id"] == turn["span_id"]
        assert transcript["metadata"]["links"][0]["context"]["spanId"] == session["span_id"]
        assert turn["metrics"]["end"] and transcript["metrics"]["end"]
        transcripts.append(transcript)
    return transcripts


def said(rows, session, turn_name):
    """What one speaker said, turn by turn."""
    messages = [message for transcript in turns(rows, session, turn_name) for message in transcript["output"]]
    assert {message["role"] for message in messages} <= {"user" if turn_name == "user_turn" else "assistant"}
    return [message["content"] for message in messages]


def assert_nothing_is_lost(rows, session, call):
    """Every word is in a turn, and only there."""
    for kind, turn_name in (("input", "user_turn"), ("output", "agent_turn")):
        assert "".join(said(rows, session, turn_name)) == heard(call, kind) != ""
    assert not session.get("output")
    messages = session["input"]["messages"] if isinstance(session["input"], dict) else session["input"]
    assert [message["role"] for message in messages] == ["system"]


def recorded(tape, kind):
    """Backend response events of one type, as OpenAI sent them."""
    events = [message["event"] for message in tape.delivered if message["type"] == "response.event"]
    return [event for event in events if event["type"] == kind]


def until(condition):
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.005)


def trace_of(connection):
    """The trace behind a connection, to check what it holds in memory."""
    hooks = [cell.cell_contents for cell in connection.recv_bytes.__closure__]
    return next(hook for hook in hooks if isinstance(hook, _live._LiveTrace))


def warnings(caplog):
    return [record for record in caplog.records if record.name.startswith("braintrust") and record.levelno >= 30]


@pytest.mark.parametrize("is_async", [False, True], ids=["wrap-sync", "wrap-async"])
def test_session_spans(memory_logger, is_async, caplog):
    call, tape = replay(Hosted(), is_async=is_async)
    rows = memory_logger.pop()

    session = only(rows, "openai.live")
    responses = named(rows, "openai.live.response")
    assert sorted(name(row) for row in children(rows, session)) == [
        "agent_turn",
        "agent_turn",
        "openai.live.response",
        "openai.live.response",
        "user_turn",
    ]
    assert [name(row) for row in children(rows, responses[0])] == ["web_search_call"]
    # The function call runs in the application, so it isn't a span of ours.
    assert len(rows) == 4 + 2 * 3
    assert [row["span_attributes"]["type"] for row in (session, *responses)] == ["llm"] * 3
    assert not session.get("span_parents")
    assert {row["context"]["span_origin"]["instrumentation"]["name"] for row in rows} == {"openai-auto"}
    assert not any(row.get("error") for row in rows)
    assert not warnings(caplog)

    metadata = session["metadata"]
    assert (metadata["provider"], metadata["model"]) == ("openai", "gpt-live-1.2")
    assert metadata["audio.scope"] == "session"
    assert metadata[LIVE + "session_id"].startswith("live_")
    assert metadata[LIVE + "voice"] == "marin"
    assert metadata[LIVE + "audio_format"] == {"type": "audio/pcm", "rate": 24000}
    assert metadata[LIVE + "delegation"] == "responses"
    assert metadata[LIVE + "close_reason"] == "close_requested"
    assert "contrib.openai.incomplete" not in metadata
    assert session["input"] == [{"role": "system", "content": Hosted().session["instructions"]}]
    assert_nothing_is_lost(rows, session, call)
    # The agent paused for 2.8 seconds while its backend worked. The user never paused for more than 0.6.
    assert said(rows, session, "agent_turn") == [
        " One moment, I’m checking.",
        "Your order is in transit and expected to arrive Friday.",
    ]
    ranges = [
        [row["metadata"][LIVE + key] for key in ("start_ms", "end_ms")] for row in turns(rows, session, "agent_turn")
    ]
    assert ranges == [[4600, 5800], [8600, 11600]]
    # Nothing is recorded, but the conversation view needs these to read the turns.
    assert metadata["audio.schema.version"] == SCHEMA_VERSION
    # The origin is in whole milliseconds, so it can round down to just before the start.
    start_ms, end_ms = session["metrics"]["start"] * 1000, session["metrics"]["end"] * 1000
    assert start_ms - 1 < metadata["audio.timeline"]["origin_unix_ms"] <= end_ms
    # OpenAI doesn't say which turn a backend response belongs to.
    assert not any("turn.id" in row["metadata"] for row in (session, *responses))
    (delegation,) = metadata[LIVE + "delegations"]
    assert delegation["target"] == "responses"
    assert metadata[LIVE + "context"] == [
        {"type": "function_call_output", "call_id": call_id(tape), "output": tool_output(tape)}
    ]

    first, second = responses
    for response in responses:
        details = response["metadata"]
        assert (details["provider"], details["model"], details["status"]) == ("openai", "gpt-6-luna", "completed")
        assert details["served_service_tier"] == "default"
        assert details[LIVE + "delegation_id"] == delegation["id"]
        assert details[LIVE + "session_id"] == metadata[LIVE + "session_id"]
        assert {tool["type"] for tool in details["tools"]} == {"web_search", "function"}
        # OpenAI doesn't report the conversation it gave the backend.
        assert details[LIVE + "input_partial"] is True
        assert response["input"] == [
            {"role": "system", "content": Hosted.delegation["responses"]["instructions"]},
        ]
    assert first["metadata"]["id"] == delegation["response_id"] != second["metadata"]["id"]
    assert [item["type"] for item in first["output"]] == ["reasoning", "web_search_call", "function_call"]
    assert [item["type"] for item in second["output"]] == ["message"]
    assert "in transit" in second["output"][0]["content"][0]["text"]
    assert only(rows, "web_search_call")["span_attributes"]["type"] == "tool"


def call_id(tape):
    (event,) = [e for e in recorded(tape, "response.output_item.done") if e["item"]["type"] == "function_call"]
    return event["item"]["call_id"]


def tool_output(tape):
    (entry,) = [e for e in tape.events if e["message"]["type"] == "response.item.create"]
    return entry["message"]["item"]["output"]


def test_usage_is_counted_once(memory_logger):
    _, tape = replay(Hosted())
    rows = memory_logger.pop()

    reports = [message["usage"]["seconds"] for message in tape.delivered if "usage" in message]
    # Cumulative periodic reports, then the final one.
    assert len(reports) == 3 and reports == sorted(set(reports))
    session = only(rows, "openai.live")
    assert session["metrics"]["usage_seconds"] == reports[-1]
    assert session["metadata"][LIVE + "usage"] == {"seconds": reports[-1]}
    assert session["metadata"][LIVE + "usage_confirmed"] is True
    assert session["metadata"][LIVE + "context_window"]["usage_ratio"] > 0

    usage = {event["response"]["id"]: event["response"]["usage"] for event in recorded(tape, "response.completed")}
    responses = named(rows, "openai.live.response")
    assert {row["metadata"]["id"] for row in responses} == usage.keys() and len(usage) == 2
    for row in responses:
        expected = usage[row["metadata"]["id"]]
        assert row["metrics"]["prompt_tokens"] == expected["input_tokens"]
        assert row["metrics"]["completion_tokens"] == expected["output_tokens"]
        assert row["metrics"]["prompt_cached_tokens"] == expected["input_tokens_details"]["cached_tokens"]

    # Each kind of usage is only on the span it belongs to.
    assert [name(row) for row in rows if "usage_seconds" in row["metrics"]] == ["openai.live"]
    assert {name(row) for row in rows if any("tokens" in key for key in row["metrics"])} == {"openai.live.response"}


def test_billed_usage_is_logged_only_at_the_end(memory_logger):
    """Braintrust keeps the cost of the first ``usage_seconds`` it processes, so an early total would stick."""
    uploaded = []

    def upload(event):
        if event.type == "session.usage.updated":
            uploaded.append((event.usage.seconds, memory_logger.pop()))

    call = Call(Hosted(), on_event=upload)
    with serving(Tape(Hosted())) as tape:
        call.run(sync_client(tape).live.connect())
    (final,) = [row for row in memory_logger.pop() if "usage_seconds" in row.get("metrics", {})]
    assert final["metrics"]["usage_seconds"] == call.events[-1].usage.seconds

    assert not any("usage_seconds" in row.get("metrics", {}) for _, rows in uploaded for row in rows)
    seconds, rows = uploaded[0]
    first = only(rows, "openai.live")
    # A process that dies mid-call still leaves the last total it knew.
    assert first["metadata"][LIVE + "usage"] == {"seconds": seconds}
    assert first["metadata"][LIVE + "usage_confirmed"] is False


@pytest.fixture
def recorded_audio(monkeypatch, recordings):
    """What reaches the shared recorder, what is decoded for it, and the files it uploads."""
    seen = SimpleNamespace(recorders=[], frames=[], payloads=[], files=[])
    seen.wait = lambda: [recording.result(20) for recording in recordings]
    start, record_stream = AudioSessionRecorder.__init__, AudioSessionRecorder.record_stream

    def started(self, *args, **kwargs):
        seen.recorders.append(self)
        start(self, *args, **kwargs)

    def frame(self, source, pcm, *, sample_rate_hz, channels, now_ns):
        seen.frames.append((source, pcm, sample_rate_hz, channels, now_ns))
        return record_stream(self, source, pcm, sample_rate_hz=sample_rate_hz, channels=channels, now_ns=now_ns)

    def b64decode(encoded):
        seen.payloads.append(encoded)
        return base64.b64decode(encoded)

    def upload(attachment):
        seen.files.append(attachment.data)
        return {"upload_status": "done"}

    def silence(packets, sources, start, end):
        return bytes(2 * len(sources) * (end - start)), tuple(AudioChannel((source,)) for source in sources)

    monkeypatch.setattr("braintrust._audio.session.encoding_stack", lambda *args, **kwargs: ())
    # Rendering costs seconds of CPU per call. ``test_connection.py`` checks what it produces.
    monkeypatch.setattr("braintrust._audio.recorder.render", silence)
    monkeypatch.setattr(AudioSessionRecorder, "__init__", started)
    monkeypatch.setattr(AudioSessionRecorder, "record_stream", frame)
    monkeypatch.setattr(_live, "base64", SimpleNamespace(b64decode=b64decode))
    monkeypatch.setattr(logger.Attachment, "upload", upload)
    return seen


@pytest.mark.parametrize("agent", [False, True], ids=["", "agent"])
@pytest.mark.parametrize("user", [False, True], ids=["", "user"])
@pytest.mark.parametrize("scenario", [Hosted, Client], ids=["pcm", "g711"])
def test_audio_settings_are_independent(memory_logger, monkeypatch, recorded_audio, scenario, user, agent):
    monkeypatch.setenv(USER_AUDIO, str(user).lower())
    monkeypatch.setenv(AGENT_AUDIO, str(agent).lower())
    call, _ = replay(scenario())
    recorded_audio.wait()
    rows = memory_logger.pop()
    session = only(rows, "openai.live")

    to_pcm, rate = (bytes, 24000) if scenario is Hosted else (decode_ulaw, 8000)
    sources = []
    for enabled, source, audio in (
        (user, "provider-input", bytes(call.sent_audio)),
        (agent, "provider-output", call.received_audio()),
    ):
        frames = [frame for frame in recorded_audio.frames if frame[0] == source]
        assert b"".join(pcm for _, pcm, *_ in frames) == (to_pcm(audio) if enabled else b"")
        assert {(rate, channels) for _, _, rate, channels, _ in frames} == ({(rate, 1)} if enabled else set())
        sources += [source] if enabled else []
    # Nothing else was decoded, so an off direction stayed encoded.
    assert len(recorded_audio.payloads) == len(recorded_audio.frames)
    assert len(recorded_audio.recorders) == bool(sources)

    # Transcripts don't depend on the settings. Only the input's shape does, and which source a transcript names.
    messages = [{"role": "system", "content": scenario().session["instructions"]}]
    assert_nothing_is_lost(rows, session, call)
    for turn_name, source in (("user_turn", "provider-input"), ("agent_turn", "provider-output")):
        for transcript in turns(rows, session, turn_name):
            assert transcript["metadata"].get("audio.source_id") == (source if source in sources else None)
    assert session["metadata"]["audio.schema.version"] == SCHEMA_VERSION
    assert session["metadata"]["audio.timeline"]["origin_unix_ms"] > 0
    segments = session["metadata"].get("audio.segments", {})
    if sources:
        assert session["input"]["messages"] == messages
        assert session["input"]["audio"].keys() == segments.keys() and len(segments) == len(recorded_audio.files)
        assert list(session["metadata"]["audio.sources"]) == sources
        assert {segment["state"] for segment in segments.values()} == {"ready"}
        assert {len(segment["channels"]) for segment in segments.values()} == {len(sources)}
    else:
        assert session["input"] == messages
        described = {key for key in session["metadata"] if key.startswith("audio.")}
        assert described == {"audio.scope", "audio.schema.version", "audio.timeline"}
    # One recording, on the connection's own span.
    assert not any("audio.segments" in row.get("metadata", {}) for row in rows if row is not session)

    logged = json.dumps(rows)
    assert not _live._ENCODED_DATA.search(logged)
    for audio in (bytes(call.sent_audio), call.received_audio()):
        loud = next(i for i in range(0, len(audio), 480) if len(set(audio[i : i + 480])) > 100)
        assert base64.b64encode(audio[loud : loud + 480])[:60].decode() not in logged


def test_audio_is_recorded_as_it_arrives(memory_logger, monkeypatch, recorded_audio):
    monkeypatch.setenv(USER_AUDIO, "true")
    monkeypatch.setenv(AGENT_AUDIO, "true")
    handed, add = [], ConnectionAudio._add

    def hand_over(self, source, pcm, *args):
        handed.append((source, pcm))
        add(self, source, pcm, *args)

    monkeypatch.setattr(ConnectionAudio, "_add", hand_over)
    checked = []

    def check(event):
        if event.type == "session.output_audio.delta":
            # Nothing runs between the read and this check, so the chunk is the latest.
            assert handed[-1] == ("provider-output", base64.b64decode(event.delta))
            sent = sum(len(pcm) for source, pcm in handed if source == "provider-input")
            # At most one chunk is still being sent.
            assert len(call.sent_audio) - call.chunk_bytes <= sent <= len(call.sent_audio)
            checked.append(sent)

    call = Call(Hosted(), on_event=check)
    with serving(Tape(Hosted())) as tape:
        asyncio.run(call.arun(async_client(tape).live.connect()))
    recorded_audio.wait()
    # The two directions really did overlap.
    assert len(set(checked)) > 10
    # The recorder saw the same order, with arrival times that never go back.
    assert [(source, pcm) for source, pcm, *_ in recorded_audio.frames] == handed
    times = [now_ns for *_, now_ns in recorded_audio.frames]
    assert times == sorted(times)


def test_audio_sent_after_the_session_closed_is_ignored(memory_logger, monkeypatch, recorded_audio):
    monkeypatch.setenv(USER_AUDIO, "true")
    late = base64.b64encode(b"late" * 240).decode()

    def send_late(event):
        if event.type == "session.closed":
            trace_of(call.connection).sent({"type": "session.input_audio.append", "audio": late})

    call = Call(Hosted(), on_event=send_late)
    with serving(Tape(Hosted())) as tape:
        call.run(sync_client(tape).live.connect())
    recorded_audio.wait()
    assert call.types[-1] == "session.closed" and recorded_audio.payloads
    assert late not in recorded_audio.payloads


def recorder_fails_to_start(monkeypatch):
    monkeypatch.setattr(AudioSessionRecorder, "__init__", broken)


def recorder_fails_mid_call(monkeypatch):
    record_stream, frames = AudioSessionRecorder.record_stream, []

    def fail_later(self, *args, **kwargs):
        frames.append(args)
        return record_stream(self, *args, **kwargs) if len(frames) < 20 else broken()

    monkeypatch.setattr(AudioSessionRecorder, "record_stream", fail_later)


def recorder_fails_to_upload(monkeypatch):
    monkeypatch.setattr(logger.Attachment, "upload", broken)


def broken(*args, **kwargs):
    raise RuntimeError("tracing broke")


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "break_it", [recorder_fails_to_start, recorder_fails_mid_call, recorder_fails_to_upload], ids=lambda f: f.__name__
)
def test_recorder_failures_cost_only_the_recording(
    memory_logger, monkeypatch, recorded_audio, caplog, break_it, is_async
):
    monkeypatch.setenv(USER_AUDIO, "true")
    monkeypatch.setenv(AGENT_AUDIO, "true")
    break_it(monkeypatch)
    # The replay server checks every event the application sends.
    call, tape = replay(Hosted(), is_async=is_async)
    assert call.types[-1] == "session.closed"
    assert len(call.events) == sum(entry["direction"] == "receive" for entry in tape.events)

    recorded_audio.wait()
    rows = memory_logger.pop()
    session = only(rows, "openai.live")
    assert_nothing_is_lost(rows, session, call)
    assert session["metadata"]["audio.schema.version"] == SCHEMA_VERSION
    assert session["metrics"]["usage_seconds"] == call.events[-1].usage.seconds
    assert session["metrics"]["end"] and not session.get("error")
    assert len(warnings(caplog)) == (break_it is not recorder_fails_to_upload)
    if break_it is recorder_fails_to_upload:
        states = {segment["state"] for segment in session["metadata"]["audio.segments"].values()}
        assert states == {"omitted"} and "audio" not in session["input"]


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_closing_does_not_wait_for_the_recording(memory_logger, monkeypatch, recorded_audio, is_async):
    monkeypatch.setenv(USER_AUDIO, "true")
    release, upload = threading.Event(), logger.Attachment.upload
    monkeypatch.setattr(logger.Attachment, "upload", lambda self: release.wait(20) and upload(self))
    try:
        call, _ = replay(Client(), is_async=is_async)
        # The connection is closed, and its span is complete without the recording.
        row = only(memory_logger.pop(), "openai.live")
        assert row["metrics"]["usage_seconds"] == call.events[-1].usage.seconds and row["metrics"]["end"]
        assert "audio" not in row["input"]
    finally:
        release.set()
    recorded_audio.wait()
    (row,) = memory_logger.pop()
    assert list(row["input"]["audio"]) == ["part-0"]
    assert "usage_seconds" not in row.get("metrics", {}) and "end" not in row.get("metrics", {})


def test_reconnecting_starts_a_new_recording(memory_logger, monkeypatch, recorded_audio):
    monkeypatch.setenv(USER_AUDIO, "true")
    monkeypatch.setenv(AGENT_AUDIO, "true")
    call = Call(Hosted())
    drop = lambda message: message["type"] == "session.usage.updated"

    def reconnecting(event):
        call.start()

    with serving(Tape(Hosted(), drop_when=drop)) as tape:
        call.run(sync_client(tape).live.connect(on_reconnecting=reconnecting))
    recorded_audio.wait()
    sessions = named(memory_logger.pop(), "openai.live")
    assert len(sessions) == len(recorded_audio.recorders) == 2
    for session in sessions:
        assert session["input"]["audio"].keys() == session["metadata"]["audio.segments"].keys() != set()


def test_abandoned_connection_does_not_wait_for_its_recording(memory_logger, monkeypatch, recorded_audio):
    monkeypatch.setenv(AGENT_AUDIO, "true")
    entered, release = threading.Event(), threading.Event()

    def stuck_upload(attachment):
        entered.set()
        release.wait(20)
        return {"upload_status": "done"}

    monkeypatch.setattr(logger.Attachment, "upload", stuck_upload)
    traces = []
    try:
        for _ in range(2):
            with serving(Tape(Refused())) as tape:
                connection = sync_client(tape).live.connect().enter()
                connection.session.start(session=Refused().session)
                connection.recv()
                connection._connection.close()
                traces.append(trace_of(connection))
                traces[-1]._session.audio.received(bytes(960), 24000)
                del connection
                gc.collect()
        # The second ends while the first one's upload is still stuck.
        until(lambda: not _live._closer.traces.intersection(traces))
        assert entered.wait(10)
        assert all(row["metrics"]["end"] for row in named(memory_logger.pop(), "openai.live"))
    finally:
        release.set()


@pytest.mark.skipif(os.name == "nt", reason="needs SIGKILL")
def test_voice_cost_survives_a_kill_during_the_last_upload():
    """A deploy can stop the process at any time after a call, so the cost goes first."""
    code = """
        import openai
        from braintrust import init_logger, wrap_openai
        from braintrust.integrations.openai._test_live_sessions import Call, Client, Tape, serving

        init_logger(project="kill", project_id="project")
        with serving(Tape(Client())) as tape:
            Call(Client()).run(wrap_openai(openai.OpenAI(api_key="test-key", base_url=tape.base_url)).live.connect())
    """
    with braintrust_api(hang="/attachment") as api:
        process = subprocess.Popen(
            [sys.executable, "-c", textwrap.dedent(code)],
            env={**os.environ, **api.env, **AUDIO_ON},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        try:
            assert api.hanging.wait(20)
        finally:
            process.kill()
            output = process.communicate()[0].decode()
    assert not api.files, output
    live = merged(api.rows, "openai.live")
    assert live.metrics["usage_seconds"] > 0 and live.metrics["end"]


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_closing_is_prompt_while_braintrust_hangs(is_async):
    code = f"""
        import asyncio, os, time
        import openai
        from braintrust import init_logger, wrap_openai
        from braintrust.integrations.openai import _live
        from braintrust.integrations.openai._test_live_sessions import Refused, Tape, serving

        init_logger(project="hang", project_id="project")
        waits = []

        def speak():
            (trace,) = _live._closer.traces
            trace._session.audio.received(bytes(48000), 24000)

        def timed(started):
            waits.append(round(time.monotonic() - started, 2))

        def close(client):
            with client.live.connect() as connection:
                connection.session.start(session=Refused().session)
                connection.recv()
                speak()
                started = time.monotonic()
                connection.close()
                timed(started)
                started = time.monotonic()
            timed(started)

        async def aclose(client):
            async with client.live.connect() as connection:
                await connection.session.start(session=Refused().session)
                await connection.recv()
                speak()
                started = time.monotonic()
                await connection.close()
                timed(started)
                started = time.monotonic()
            timed(started)

        with serving(Tape(Refused())) as tape:
            options = dict(api_key="test-key", base_url=tape.base_url)
            if {is_async}:
                asyncio.run(aclose(wrap_openai(openai.AsyncOpenAI(**options))))
            else:
                close(wrap_openai(openai.OpenAI(**options)))
        print("waits", *waits, flush=True)
        time.sleep(0.5)
        # The logger's own last flush would hang.
        os._exit(0)
    """
    with braintrust_api(hang="/logs3") as api:
        result = run_in_subprocess(code, env={**api.env, **AUDIO_ON})
    assert "waits" in result.stdout, result.stderr
    waits = [float(wait) for wait in result.stdout.split("waits")[1].split()]
    assert api.hanging.is_set() and len(waits) == 2 and max(waits) < 0.5


@pytest.mark.parametrize("abandoned", [False, True], ids=["open", "abandoned"])
def test_exiting_saves_the_recording_of_a_connection_nobody_closed(abandoned):
    code = f"""
        import gc, logging
        import openai
        from braintrust import init_logger, wrap_openai
        from braintrust.integrations.openai import _live
        from braintrust.integrations.openai._test_live_sessions import Refused, Tape, serving

        logging.basicConfig(level=logging.WARNING)
        init_logger(project="exit", project_id="project")
        with serving(Tape(Refused())) as tape:
            client = wrap_openai(openai.OpenAI(api_key="test-key", base_url=tape.base_url))
            connection = client.live.connect().enter()
            connection.session.start(session=Refused().session)
            connection.recv()
            (trace,) = _live._closer.traces
            trace._session.audio.received(bytes(48000), 24000)
            trace.received({json.dumps(UNFINISHED)!r})
            del trace
            if {abandoned}:
                connection._connection.close()
                del connection
                gc.collect()
    """
    with braintrust_api(hang="/attachment", seconds=0.5) as api:
        result = run_in_subprocess(code, env={**api.env, **AUDIO_ON})
    # Without PyAV the recorder says once that it stores raw PCM.
    noise = [line for line in result.stderr.splitlines() if "PyAV" not in line]
    assert result.returncode == 0 and not noise, result.stderr
    live = merged(api.rows, "openai.live")
    assert live.metrics["end"] and len(api.files) == 1
    assert merged(api.rows, "user_turn").metrics["end"]
    assert merged(api.rows, "transcript_received").output == [{"role": "user", "content": " Wait"}]
    assert list(live.input["audio"]) == ["part-0"]


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_client_delegation(memory_logger, is_async):
    call, tape = replay(Client(), is_async=is_async)
    rows = memory_logger.pop()

    # The application runs the backend, so there is no backend response to report.
    session = only(rows, "openai.live")
    assert sorted(name(row) for row in children(rows, session)) == ["agent_turn", "user_turn"]
    assert_nothing_is_lost(rows, session, call)
    metadata = session["metadata"]
    (created,) = [message for message in tape.delivered if message["type"] == "session.delegation.created"]
    identifier = created["delegation"]["id"]
    assert metadata[LIVE + "delegation"] == "client"
    assert metadata[LIVE + "delegations"] == [
        {"id": identifier, "target": "client", "offset_ms": created["offset_ms"]}
    ]
    (placed,) = [message for message in tape.delivered if message["type"] == "session.thinking.appended"]
    assert metadata[LIVE + "context"] == [
        {
            "type": "thinking",
            "content": "Checking the order system.",
            "delegation_id": identifier,
            "start_ms": placed["start_ms"],
            "end_ms": placed["end_ms"],
        },
        # Without an event ID from the application, its acknowledgement can't be matched.
        {"type": "commentary", "content": "Order DMO1042 arrives on Friday.", "delegation_id": identifier},
    ]

    # One rejected command is reported, but the session itself didn't fail.
    (error,) = [event.error for event in call.events if event.type == "error"]
    assert not session.get("error")
    assert metadata[LIVE + "errors"] == [
        {
            "type": error.type,
            "code": error.code,
            "param": error.param,
            "client_event_id": "rejected_1",
            "message": error.message,
        }
    ]
    assert metadata[LIVE + "close_reason"] == "close_requested"
    assert "contrib.openai.incomplete" not in metadata


def test_acknowledgement_received_before_send_returns(memory_logger, monkeypatch):
    connection = openai.resources.live.live.AsyncLiveConnection
    send = connection.send

    async def slow_send(self, event):
        await send(self, event)
        await asyncio.sleep(0.2)

    monkeypatch.setattr(connection, "send", slow_send)
    # Fewer chunks, because each one now waits too.
    monkeypatch.setattr("braintrust.integrations.openai._test_live_sessions.REPLAY_CHUNK_SECONDS", 1.0)
    replay(Client(), is_async=True)
    metadata = only(memory_logger.pop(), "openai.live")["metadata"]
    assert metadata[LIVE + "context"][0]["start_ms"] > 0


def test_command_that_could_not_be_sent(memory_logger):
    with serving(Tape(Refused())) as tape:
        with sync_client(tape).live.connect() as connection:
            with pytest.raises(TypeError):
                connection.send({"type": "session.thinking.append", "content": object()})
            connection.session.start(session=Refused().session)
            connection.recv()
    assert LIVE + "context" not in only(memory_logger.pop(), "openai.live")["metadata"]


@pytest.mark.parametrize("ending", ["acknowledged", "rejected", "failed to send"])
def test_context_is_only_held_until_it_is_answered(memory_logger, monkeypatch, ending):
    monkeypatch.setattr(_live, "_MAX_RECORDS", 2)
    with serving(Tape(Refused())) as tape:
        with sync_client(tape).live.connect() as connection:
            trace = trace_of(connection)
            commands = [
                {"type": "session.commentary.append", "content": f"update {index}", "event_id": f"context_{index}"}
                for index in range(3)
            ]
            pending = [trace.sending((command,), {}) for command in commands]
            waiting = trace._session.context_by_event_id
            # The third is over the limit, so it is only counted.
            assert list(waiting) == ["context_0", "context_1"]
            for index, command in enumerate(commands):
                answer = {"client_event_id": command["event_id"]}
                if ending == "acknowledged":
                    trace.received(json.dumps({"type": "session.commentary.appended", "start_ms": index, **answer}))
                elif ending == "rejected":
                    trace.received(json.dumps({"type": "error", "error": {"message": "No.", **answer}}))
                else:
                    trace.send_failed(pending[index])
            assert not waiting
            connection.session.start(session=Refused().session)
            connection.recv()
    metadata = only(memory_logger.pop(), "openai.live")["metadata"]
    kept = [record["content"] for record in metadata.get(LIVE + "context", ())]
    # A command that never left was never context. A rejected one was sent, and the error says what happened to it.
    assert kept == ([] if ending == "failed to send" else ["update 0", "update 1"])
    assert metadata[LIVE + "records_omitted"] >= 1


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_refused_session(memory_logger, is_async):
    call, _ = replay(Refused(), is_async=is_async)
    session = only(memory_logger.pop(), "openai.live")
    assert "is not supported" in session["error"] and session["error"] == call.events[0].error.message
    assert session["metadata"]["model"] == "gpt-live-does-not-exist"
    assert session["metadata"]["contrib.openai.incomplete"] is True
    assert "usage_seconds" not in session["metrics"]
    assert "output" not in session
    # Nothing was said or recorded, so this isn't shown as a conversation.
    assert {key for key in session["metadata"] if key.startswith("audio.")} == {"audio.scope"}


def test_failed_connection(memory_logger):
    # Nothing listens on this port.
    client = wrap_openai(openai.OpenAI(api_key="test-key", base_url="http://127.0.0.1:1/v1"))
    with pytest.raises(ConnectionRefusedError) as raised:
        client.live.connect().enter()
    session = only(memory_logger.pop(), "openai.live")
    # Each operating system has its own words for this.
    assert session["error"] == str(raised.value) != ""
    assert session["metadata"]["contrib.openai.incomplete"] is True


@pytest.mark.parametrize(
    "later",
    [
        {"type": "session.delegation.created", "offset_ms": 1001, "delegation": {"id": "item_1"}},
        {"type": "session.commentary.appended", "start_ms": 1001, "end_ms": 1001},
        {"type": "session.usage.updated", "usage": {"seconds": 2}},
    ],
    ids=lambda event: event["type"],
)
def test_turn_ends_when_openai_reports_a_later_time(memory_logger, later):
    with serving(Tape(Refused())) as tape:
        with sync_client(tape).live.connect() as connection:
            trace_of(connection).received(json.dumps(UNFINISHED))
            assert "end" not in only(memory_logger.pop(), "user_turn")["metrics"]
            trace_of(connection).received(json.dumps(later))
            # The speaker's next words may be minutes away, or never come.
            ended = [row for row in memory_logger.pop() if "end" in row.get("metrics", {})]
            assert len(ended) == 2 and [row["output"][0]["content"] for row in ended if "output" in row] == [" Wait"]
            connection.session.start(session=Refused().session)
            connection.recv()


def test_first_turn_marks_the_session_as_a_conversation(memory_logger):
    with serving(Tape(Refused())) as tape:
        before = time.time_ns() // 1_000_000
        with sync_client(tape).live.connect() as connection:
            connected = time.time_ns() // 1_000_000
            assert "audio.schema.version" not in only(memory_logger.pop(), "openai.live")["metadata"]
            time.sleep(0.02)
            for event in (UNFINISHED | {"delta": ""}, UNFINISHED, UNFINISHED | {"delta": " please."}):
                trace_of(connection).received(json.dumps(event))
                rows = memory_logger.pop()
                described = [row["metadata"] for row in rows if "audio.schema.version" in row.get("metadata", {})]
                # Logged once, with the first text.
                assert len(described) == (event["delta"] == UNFINISHED["delta"])
                if described:
                    assert described[0]["audio.schema.version"] == SCHEMA_VERSION
                    # OpenAI's times count from the connection, not from the first words.
                    assert before <= described[0]["audio.timeline"]["origin_unix_ms"] <= connected
            connection.session.start(session=Refused().session)
            connection.recv()


def test_failed_grouping_keeps_the_cost_and_the_close_reason(memory_logger, monkeypatch, caplog):
    monkeypatch.setattr(_live.TranscriptTurns, "advance", broken)
    monkeypatch.setattr(_live.TranscriptTurns, "end", broken)
    call, _ = replay(Hosted())
    rows = memory_logger.pop()
    session = only(rows, "openai.live")
    metadata = session["metadata"]
    assert "tracing broke" in caplog.text
    assert session["metrics"]["usage_seconds"] == call.events[-1].usage.seconds
    assert metadata[LIVE + "usage"]["seconds"] == call.events[-1].usage.seconds
    assert metadata[LIVE + "usage_confirmed"] is True
    assert metadata[LIVE + "close_reason"] == call.events[-1].reason
    assert metadata[LIVE + "delegations"] and "contrib.openai.incomplete" not in metadata
    assert session["metrics"]["end"]
    assert all(row["metrics"]["end"] for row in named(rows, "openai.live.response"))


def test_masking_applies_to_turns(memory_logger):
    # Masking gets each field whole, so it has to find the text itself.
    memory_logger.set_masking_function(lambda value: json.loads(json.dumps(value).replace("order", "[masked]")))
    call, _ = replay(Hosted())
    rows = memory_logger.pop()
    assert "order" in heard(call, "input") and "order" in heard(call, "output")
    session = only(rows, "openai.live")
    for turn_name in ("user_turn", "agent_turn"):
        text = "".join(said(rows, session, turn_name))
        assert "[masked]" in text and "order" not in text


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_dropped_connection_keeps_what_arrived(memory_logger, is_async):
    call = Call(Hosted())
    # The second backend response has started but not finished.
    drop = lambda message: message.get("event", {}).get("type") == "response.output_text.delta"
    with serving(Tape(Hosted(), drop_when=drop)) as tape:
        with pytest.raises(DROPPED):
            if is_async:
                asyncio.run(call.arun(async_client(tape).live.connect()))
            else:
                call.run(sync_client(tape).live.connect())
    rows = memory_logger.pop()

    session = only(rows, "openai.live")
    metadata = session["metadata"]
    assert "close frame" in session["error"]
    assert metadata["contrib.openai.incomplete"] is True
    assert LIVE + "close_reason" not in metadata
    # The connection dropped before OpenAI's first usage report, so none is made up.
    assert "usage_seconds" not in session["metrics"] and LIVE + "usage" not in metadata
    assert_nothing_is_lost(rows, session, call)

    first, second = named(rows, "openai.live.response")
    assert first["metadata"]["status"] == "completed" and first["metrics"]["prompt_tokens"] > 0
    assert second["metadata"]["contrib.openai.incomplete"] is True
    assert not any("tokens" in key and key != "time_to_first_token" for key in second["metrics"])
    assert "in transit" in second["output"][0]["content"][0]["text"]
    assert all(row["metrics"]["end"] for row in rows)


def test_dropped_connection_keeps_partial_function_arguments(memory_logger):
    call = Call(Hosted())
    drop = lambda message: message.get("event", {}).get("type") == "response.function_call_arguments.done"
    with serving(Tape(Hosted(), drop_when=drop)) as tape, pytest.raises(DROPPED):
        call.run(sync_client(tape).live.connect())
    arrived = "".join(event["delta"] for event in recorded(tape, "response.function_call_arguments.delta"))
    response = only(memory_logger.pop(), "openai.live.response")
    (item,) = [item for item in response["output"] if item["type"] == "function_call"]
    assert item["arguments"] == arrived != ""
    assert "content" not in item
    assert response["metadata"]["contrib.openai.incomplete"] is True


@pytest.mark.parametrize("last, ran", [("in_progress", False), ("searching", True)])
def test_web_search_gets_a_span_once_it_is_searching(memory_logger, last, ran):
    drop = lambda message: message.get("event", {}).get("type") == f"response.web_search_call.{last}"
    with serving(Tape(Hosted(), drop_when=drop)) as tape, pytest.raises(DROPPED):
        Call(Hosted()).run(sync_client(tape).live.connect())
    rows = memory_logger.pop()
    assert only(rows, "openai.live.response")["output"][-1]["type"] == "web_search_call"
    searches = named(rows, "web_search_call")
    assert len(searches) == ran
    assert all(search["metadata"]["contrib.openai.incomplete"] is True for search in searches)


def backend_response(*events):
    """Trace backend events that no recording has, in the order OpenAI's Responses API sends them.

    A recording would need a remote MCP server, or a tool that stops halfway.
    """
    trace = _live._LiveTrace()
    trace.open()
    created = {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}}
    for event in (created, *events):
        trace.received(json.dumps({"type": "response.event", "delegation_id": "delegation_1", "event": event}))
    return trace


def tool_events(kind, *phases):
    """An item is added, reported in progress, written, and only then run."""
    empty = {
        "file_search_call": {"queries": [], "results": None},
        "code_interpreter_call": {"code": "", "container_id": "container_1", "outputs": []},
        "mcp_call": {**MCP, "arguments": "", "output": None, "error": None},
    }
    item = {"id": "item_1", "type": kind, **empty.get(kind, {})}
    text = {"mcp_call": "mcp_call_arguments", "code_interpreter_call": "code_interpreter_call_code"}.get(kind)
    return [
        {"type": "response.output_item.added", "output_index": 0, "item": {**item, "status": "in_progress"}},
        {"type": f"response.{kind}.in_progress", "output_index": 0, "item_id": "item_1"},
        *(
            [{"type": f"response.{text}.delta", "output_index": 0, "item_id": "item_1", "delta": '{"a'}]
            if text
            else []
        ),
        *({"type": f"response.{kind}.{phase}", "output_index": 0, "item_id": "item_1"} for phase in phases),
    ]


MCP = {"server_label": "orders", "name": "lookup"}
HOSTED_TOOLS = {
    # The first phase that shows the tool running, and how its finished item looks.
    "web_search_call": ("searching", {"action": {"type": "search", "query": "holidays"}}),
    "file_search_call": ("searching", {"queries": ["holidays"]}),
    "code_interpreter_call": ("interpreting", {"code": "1 + 1", "container_id": "container_1"}),
    "image_generation_call": ("generating", {}),
    "mcp_call": ("completed", {**MCP, "arguments": "{}", "output": "Friday"}),
}


def tool_spans(memory_logger):
    return [row for row in memory_logger.pop() if row["span_attributes"]["type"] == "tool"]


@pytest.mark.parametrize("ending", ["dropped", "incomplete"])
@pytest.mark.parametrize("kind", HOSTED_TOOLS)
def test_hosted_tool_that_never_ran_has_no_span(memory_logger, kind, ending):
    events = tool_events(kind)
    if ending == "incomplete":
        stopped = {**events[0]["item"], "status": "incomplete"}
        snapshot = {"id": "resp_1", "status": "incomplete"}
        events += [
            {"type": "response.output_item.done", "output_index": 0, "item": stopped},
            {"type": "response.incomplete", "response": snapshot},
        ]
    backend_response(*events).end()
    rows = memory_logger.pop()
    assert not [row for row in rows if row["span_attributes"]["type"] == "tool"]
    (item,) = only(rows, "openai.live.response")["output"]
    assert item["type"] == kind
    if ending == "dropped":
        # What OpenAI had written so far is kept with the response.
        written = {"mcp_call": "arguments", "code_interpreter_call": "code"}.get(kind)
        assert item.get(written) == ('{"a' if written else None) and "content" not in item


@pytest.mark.parametrize("kind", [kind for kind in HOSTED_TOOLS if kind != "mcp_call"])
def test_hosted_tool_dropped_while_running_has_an_incomplete_span(memory_logger, kind):
    phase, _ = HOSTED_TOOLS[kind]
    backend_response(*tool_events(kind, phase)).end()
    (span,) = tool_spans(memory_logger)
    assert span["metadata"]["tool_type"] == kind and span["metadata"]["contrib.openai.incomplete"] is True


@pytest.mark.parametrize("ending", ["dropped", "incomplete"])
@pytest.mark.parametrize("reported", [False, True])
@pytest.mark.parametrize("arguments", ["", '{"order": "DMO', '{"order": "DMO1042"}'])
def test_mcp_call_without_a_result_needs_complete_arguments(memory_logger, arguments, reported, ending):
    """OpenAI also reports a call in progress when it was cancelled before its arguments were complete."""
    added, in_progress, delta = tool_events("mcp_call")
    events = [added, *([in_progress] if reported else []), {**delta, "delta": arguments}]
    if ending == "incomplete":
        item = {**added["item"], "arguments": arguments, "status": "incomplete"}
        events.append({"type": "response.output_item.done", "output_index": 0, "item": item})
    backend_response(*events).end()
    rows = memory_logger.pop()
    assert only(rows, "openai.live.response")["output"][0]["arguments"] == arguments
    spans = [row for row in rows if row["span_attributes"]["type"] == "tool"]
    assert len(spans) == (reported and arguments.endswith("}"))
    for span in spans:
        assert span["input"] == {"order": "DMO1042"} and span["metadata"]["contrib.openai.incomplete"] is True


@pytest.mark.parametrize(
    "kind, outcome",
    [
        *((kind, {**item, "status": "completed"}) for kind, (_, item) in HOSTED_TOOLS.items()),
        # Older MCP items have no status.
        ("mcp_call", {**MCP, "arguments": "{}", "output": ""}),
        ("mcp_call", {**MCP, "arguments": "{}", "error": {"type": "http_error", "code": 500, "message": "Broken"}}),
        ("web_search_call", {"status": "failed"}),
    ],
)
def test_finished_hosted_tool_has_a_span(memory_logger, kind, outcome):
    # No phase events, so the item itself has to show that the tool ran.
    item = {"id": "item_1", "type": kind, **outcome}
    backend_response({"type": "response.output_item.done", "output_index": 0, "item": item}).end()
    (span,) = tool_spans(memory_logger)
    assert "contrib.openai.incomplete" not in span["metadata"]
    assert ("error" in span) == ("error" in outcome)


def test_computer_call_has_no_tool_span(memory_logger):
    """The application runs it, like a function call."""
    item = {"id": "item_1", "type": "computer_call", "status": "completed", "action": {"type": "screenshot"}}
    backend_response({"type": "response.output_item.done", "output_index": 0, "item": item}).end()
    assert not tool_spans(memory_logger)


def test_mcp_credentials_are_left_out_of_tool_definitions(memory_logger):
    def session(label):
        tool = {
            "type": "mcp",
            "server_label": label,
            "server_url": "https://user:SECRET@mcp.example.com:8443/SECRET/mcp?api_key=SECRET",
            "authorization": "SECRET",
            "headers": {"X-Key": "SECRET"},
        }
        return {"delegation": {"type": "responses", "responses": {"model": "gpt-6-luna", "tools": [tool]}}}

    def respond(status, identifier):
        # OpenAI repeats the tools in every response.
        tools = session("response")["delegation"]["responses"]["tools"]
        response = {"id": identifier, "status": status, "tools": tools}
        event = {"type": f"response.{status}", "response": response}
        trace.received(json.dumps({"type": "response.event", "delegation_id": "delegation_1", "event": event}))

    trace = _live._LiveTrace()
    trace.open()
    trace.sending(({"type": "session.start", "session": session("requested")},), {})
    respond("in_progress", "resp_1")
    respond("completed", "resp_1")
    for kind in ("started", "updated"):
        trace.received(json.dumps({"type": f"session.{kind}", "session": {"id": "live_1", **session(kind)}}))
        respond("in_progress", f"resp_{kind}")
        respond("completed", f"resp_{kind}")
    trace.end()

    rows = memory_logger.pop()
    assert "SECRET" not in json.dumps(rows)
    assert [row["metadata"]["tools"] for row in named(rows, "openai.live.response")] == [
        [{"type": "mcp", "server_label": label, "server_url": "https://mcp.example.com:8443"}]
        for label in ("requested", "started", "updated")
    ]


@pytest.mark.parametrize(
    "url, recorded",
    [
        ("https://user:PASS@host/mcp?api_key=SECRET", "https://host"),
        ("https://host:8443/key/SECRET#SECRET", "https://host:8443"),
        ("http://user:PASS@[::1]:8000/mcp", "http://[::1]:8000"),
        ("https://mcp.example.com", "https://mcp.example.com"),
        ("https://user:SECRET@host:port/mcp", "<omitted>"),
        ("https://[SECRET", "<omitted>"),
        ("user:SECRET@host/mcp", "<omitted>"),
    ],
)
def test_mcp_server_url_keeps_only_the_server(url, recorded):
    assert _live._tools_metadata([{"type": "mcp", "server_url": url}]) == [{"type": "mcp", "server_url": recorded}]


def test_unconfirmed_usage(memory_logger):
    drop = lambda message: message["type"] == "session.usage.updated"
    call = Call(Hosted())
    with serving(Tape(Hosted(), drop_when=drop)) as tape, pytest.raises(DROPPED):
        call.run(sync_client(tape).live.connect())
    session = only(memory_logger.pop(), "openai.live")
    (reported,) = [event.usage.seconds for event in call.events if event.type == "session.usage.updated"]
    assert session["metrics"]["usage_seconds"] == reported
    assert session["metadata"][LIVE + "usage_confirmed"] is False
    assert session["metadata"]["contrib.openai.incomplete"] is True


def test_hanging_up_without_closing_the_session(memory_logger):
    def hang_up(event):
        if event.type == "session.delegation.created":
            raise KeyboardInterrupt

    call = Call(Client(), on_event=hang_up)
    with serving(Tape(Client())) as tape:
        with pytest.raises(KeyboardInterrupt):
            call.run(sync_client(tape).live.connect())
        tape.index = len(tape.events)
    rows = memory_logger.pop()
    session = only(rows, "openai.live")
    assert session["metadata"]["contrib.openai.incomplete"] is True
    assert not session.get("error")
    # The user's turn was still open, and is kept.
    assert said(rows, session, "user_turn") == [heard(call, "input")]


def test_reconnecting_starts_a_new_span(memory_logger):
    """The SDK reopens the WebSocket on the same connection object, and OpenAI bills a new session."""
    call = Call(Hosted())
    drop = lambda message: message["type"] == "session.usage.updated"

    def reconnecting(event):
        call.start()

    @contextlib.contextmanager
    def connect(client):
        with braintrust.start_span(name="phone_call"):
            connection = client.live.connect(on_reconnecting=reconnecting, initial_delay=0.01).enter()
        # The call's span is no longer active when the SDK reconnects.
        with braintrust.start_span(name="receiver"), contextlib.closing(connection):
            yield connection

    with serving(Tape(Hosted(), drop_when=drop)) as tape:
        call.run(connect(sync_client(tape)))
    rows = memory_logger.pop()

    assert tape.dropped_connections == 1
    dropped, resumed = named(rows, "openai.live")
    assert dropped["metadata"]["contrib.openai.incomplete"] is True and dropped["error"]
    assert "contrib.openai.incomplete" not in resumed["metadata"] and not resumed.get("error")
    assert dropped["metrics"]["usage_seconds"] < resumed["metrics"]["usage_seconds"]
    assert resumed["metadata"]["model"] == "gpt-live-1.2"
    # Each session has its own turns, and the first one's don't continue in the second.
    assert said(rows, resumed, "user_turn") == said(rows, dropped, "user_turn") != []
    assert [len(named(children(rows, row), "openai.live.response")) for row in (dropped, resumed)] == [2, 2]
    assert children(rows, only(rows, "phone_call")) == [dropped, resumed]


FAILURES = {
    "start": ("start_span", None),
    "observe": ("_observe_sync", None),
    "receive": ("_Session", "received"),
    "send": ("_Session", "sent"),
    "finish": ("_Session", "finish"),
    "capture": ("_Session", "_decode"),
    "record": ("_Session", "start_audio"),
}


@pytest.mark.parametrize("failure", FAILURES)
def test_tracing_failures_do_not_reach_the_application(memory_logger, monkeypatch, recorded_audio, caplog, failure):
    monkeypatch.setenv(USER_AUDIO, "true")
    monkeypatch.setenv(AGENT_AUDIO, "true")

    owner, attribute = FAILURES[failure]
    with monkeypatch.context() as patch:
        if attribute is None:
            patch.setattr(_live, owner, broken)
        else:
            patch.setattr(getattr(_live, owner), attribute, broken)
        # The replay server checks every event the application sends.
        call, tape = replay(Hosted())

    assert call.types[-1] == "session.closed"
    assert len(call.events) == sum(entry["direction"] == "receive" for entry in tape.events)
    assert "tracing broke" in caplog.text
    assert len(warnings(caplog)) == 1

    # The recording is saved even if ending the span failed.
    until(lambda: all(recorder._closed for recorder in recorded_audio.recorders))

    recorded_audio.wait()

    # Once it has given up, collecting the connection doesn't try again.
    memory_logger.pop()
    call.connection = None
    gc.collect()
    assert not memory_logger.pop()


def test_application_gets_its_own_objects(memory_logger):
    with serving(Tape(Refused())) as tape:
        plain = openai.OpenAI(api_key="test-key", base_url=tape.base_url).live.connect()
        manager = sync_client(tape).live.connect()
        assert isinstance(manager, type(plain))
        assert manager.on("error", print) is manager
        assert manager.off("error", print) is manager
        with manager as connection:
            assert type(connection) is openai.resources.live.live.LiveConnection
            connection.session.start(session=Refused().session)
            # Raw reads and writes are recorded, and return exactly what OpenAI sent.
            data = connection.recv_bytes()
            assert json.loads(data)["error"]["code"] == "invalid_model"
    assert only(memory_logger.pop(), "openai.live")["error"]


def test_commands_queued_before_connecting(memory_logger):
    with serving(Tape(Refused())) as tape:
        manager = sync_client(tape).live.connect()
        manager.send({"type": "session.start", "session": Refused().session})
        assert not memory_logger.pop()
        with manager as connection:
            assert connection.recv().type == "error"
    session = only(memory_logger.pop(), "openai.live")
    assert session["metadata"]["model"] == "gpt-live-does-not-exist"
    assert session["input"][0]["role"] == "system"


def test_events_sent_as_json(memory_logger):
    with serving(Tape(Refused())) as tape:
        with sync_client(tape).live.connect() as connection:
            connection.send_raw(json.dumps({"type": "session.start", "session": Refused().session}))
            assert connection.recv().type == "error"
    assert only(memory_logger.pop(), "openai.live")["metadata"]["model"] == "gpt-live-does-not-exist"


def test_abandoned_connection_still_ends(memory_logger):
    with serving(Tape(Refused())) as tape:
        connection = sync_client(tape).live.connect().enter()
        connection.session.start(session=Refused().session)
        assert connection.recv().type == "error"
        connection._connection.close()
        trace = trace_of(connection)
        trace.received(json.dumps(UNFINISHED))
        del connection
        gc.collect()
    until(lambda: trace not in _live._closer.traces)
    rows = memory_logger.pop()
    session = only(rows, "openai.live")
    assert said(rows, session, "user_turn") == [" Wait"]
    assert session["metrics"]["end"] and session["metadata"]["contrib.openai.incomplete"] is True


def test_collecting_a_connection_takes_no_locks(memory_logger, monkeypatch):
    """Collection can start on a thread that already holds the lock on Braintrust's log queue."""
    lock = threading.Lock()
    log = type(memory_logger).log
    blocked = []

    def log_with_lock(self, *args):
        # A real queue would wait here forever.
        if not lock.acquire(timeout=0.5):
            blocked.append(threading.current_thread())
            return None
        try:
            return log(self, *args)
        finally:
            lock.release()

    with serving(Tape(Refused())) as tape:
        connection = sync_client(tape).live.connect().enter()
        connection.session.start(session=Refused().session)
        connection.recv()
        connection._connection.close()
        trace = trace_of(connection)
        monkeypatch.setattr(type(memory_logger), "log", log_with_lock)
        with lock:
            del connection
            gc.collect()
    until(lambda: trace not in _live._closer.traces)
    assert threading.current_thread() not in blocked


def test_connection_open_at_exit_still_ends():
    result = run_in_subprocess(
        """
        import openai
        from braintrust import logger, wrap_openai
        from braintrust.integrations.openai._test_live_sessions import Refused, Tape, serving
        from braintrust.test_helpers import init_test_logger

        init_test_logger("exit")
        rows = []

        class Uploader(logger._HTTPBackgroundLogger):
            def flush(self, *args, **kwargs):
                rows.extend(item.get() for item in self.queue.drain_all())

            def _finalize(self):
                self.flush()
                print("ended", any("end" in row.get("metrics", {}) for row in rows))

        uploader = Uploader(logger.LazyValue(lambda: None, use_mutex=False))
        logger._state._global_bg_logger = logger.LazyValue(lambda: uploader, use_mutex=False)
        with serving(Tape(Refused())) as tape:
            client = wrap_openai(openai.OpenAI(api_key="test-key", base_url=tape.base_url))
            connection = client.live.connect().enter()
            connection.session.start(session=Refused().session)
            connection.recv()
        """
    )
    assert "ended True" in result.stdout, result.stderr


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork()")
def test_forked_child_leaves_the_parents_span_alone():
    # In a fresh process, because forking copies whatever the test runner is doing.
    result = run_in_subprocess(
        """
        import gc, os, time
        import openai
        from braintrust import logger, wrap_openai
        from braintrust.integrations.openai import _live
        from braintrust.integrations.openai._test_live_sessions import Refused, Tape, serving
        from braintrust.test_helpers import init_test_logger

        init_test_logger("fork")
        memory = logger._MemoryBackgroundLogger()
        logger._state._global_bg_logger = logger.LazyValue(lambda: memory, use_mutex=False)
        with serving(Tape(Refused())) as tape:
            client = wrap_openai(openai.OpenAI(api_key="test-key", base_url=tape.base_url))
            connection = client.live.connect().enter()
            connection.session.start(session=Refused().session)
            connection.recv()
            (trace,) = _live._closer.traces
            memory.pop()

            child = os.fork()
            if child == 0:
                # Ending it directly, then dropping the copied connection. The
                # child's next connection would start its thread.
                trace.end()
                del connection
                gc.collect()
                _live._closer.watch(_live._LiveTrace())
                time.sleep(0.3)
                print("child logged", len(memory.pop()), flush=True)
                os._exit(0)
            os.waitpid(child, 0)
            connection.close()
            (row,) = memory.pop()
            print("parent ended", "end" in row["metrics"], flush=True)
        """
    )
    assert "child logged 0" in result.stdout, result.stderr
    assert "parent ended True" in result.stdout, result.stderr


SEND_CALLS = [("send", "event", dict), ("send_raw", "data", json.dumps)]


@pytest.mark.parametrize("keyword", [False, True], ids=["positional", "keyword"])
@pytest.mark.parametrize(("method", "argument", "encode"), SEND_CALLS, ids=["send", "send_raw"])
def test_wrapped_methods_keep_their_signatures(memory_logger, method, argument, encode, keyword):
    start = {"type": "session.start", "session": Refused().session}

    def call(send, value):
        return send(**{argument: value}) if keyword else send(value)

    def close(connection):
        return connection.close(code=1000, reason="bye") if keyword else connection.close()

    async def use_async(client):
        connection = await client.live.connect().enter()
        await call(getattr(connection, method), encode(start))
        assert (await connection.recv()).type == "error"
        await close(connection)

    with serving(Tape(Refused())) as tape:
        connection = sync_client(tape).live.connect().enter()
        call(getattr(connection, method), encode(start))
        assert connection.recv().type == "error"
        close(connection)
    with serving(Tape(Refused())) as tape:
        asyncio.run(use_async(async_client(tape)))
    # Queued before connecting, which only the manager's send() supports.
    with serving(Tape(Refused())) as tape:
        manager = sync_client(tape).live.connect()
        manager.send(event=start) if keyword else manager.send(start)
        with manager as connection:
            assert connection.recv().type == "error"

    sessions = named(memory_logger.pop(), "openai.live")
    assert [row["metadata"]["model"] for row in sessions] == ["gpt-live-does-not-exist"] * 3


ENCODED = base64.b64encode(bytes(range(256)) * 40).decode()
AUDIO_COMMANDS = [
    {"type": "session.input_audio.append", "audio": ENCODED},
    {"type": "session.output_audio.fixture.play", "audio": ENCODED},
    {
        "type": "response.item.create",
        "item": {"type": "message", "role": "user", "content": [{"type": "input_audio", "audio": ENCODED}]},
    },
    {
        "type": "session.start",
        "session": {
            "model": "gpt-live-1.2",
            "input": [{"role": "user", "content": [{"type": "input_audio", "audio": ENCODED}]}],
        },
    },
]


def held(trace):
    return repr([vars(trace), trace._session and vars(trace._session)])


def test_audio_is_not_queued_when_capture_is_off(memory_logger):
    client = wrap_openai(openai.OpenAI(api_key="test-key", base_url="http://127.0.0.1:1/v1"))
    manager = client.live.connect()
    for command in AUDIO_COMMANDS:
        manager.send(command)
    trace = manager._self_trace
    # Commands tracing has no use for aren't kept at all.
    assert len(trace._queued) == 2
    assert ENCODED[:60] not in held(trace)
    with pytest.raises(ConnectionRefusedError):
        manager.enter()
    assert ENCODED[:60] not in json.dumps(memory_logger.pop(), default=str)


def test_audio_is_not_queued_while_reconnecting(memory_logger):
    """Between two WebSockets, the SDK queues what the application sends."""
    seen = []
    call = Call(Hosted())

    def reconnecting(event):
        for command in AUDIO_COMMANDS[:3]:
            call.connection.send(command)
        seen.append((len(trace_of(call.connection)._queued), held(trace_of(call.connection))))
        return {"abort": True}

    drop = lambda message: message["type"] == "session.started"
    with serving(Tape(Hosted(), drop_when=drop)) as tape, pytest.raises(DROPPED):
        call.run(sync_client(tape).live.connect(on_reconnecting=reconnecting))
    ((queued, memory),) = seen
    assert queued == 1
    assert ENCODED[:60] not in memory


def test_failed_sends_are_not_queued(memory_logger, monkeypatch):
    monkeypatch.setenv(USER_AUDIO, "true")
    drop = lambda message: message["type"] == "session.started"
    with serving(Tape(Hosted(), drop_when=drop)) as tape:
        connection = sync_client(tape).live.connect().enter()
        connection.session.start(session=Hosted().session)
        with pytest.raises(ConnectionClosedError):
            while True:
                connection.recv()
        for command in AUDIO_COMMANDS:
            with pytest.raises(ConnectionClosedError):
                connection.send(command)
        assert not trace_of(connection)._queued
        connection.close()


def test_queue_is_bounded(memory_logger, monkeypatch):
    monkeypatch.setattr(_live, "_MAX_QUEUED_BYTES", 1000)
    with serving(Tape(Refused())) as tape:
        manager = sync_client(tape).live.connect()
        manager.send({"type": "session.start", "session": Refused().session})
        with manager as connection:
            assert connection.recv().type == "error"
    trace = _live._LiveTrace()
    for _ in range(100):
        trace.sending(({"type": "session.commentary.append", "content": "x" * 100},), {})
    assert 0 < len(trace._queued) < 10
    assert trace.open()
    trace.connected()
    trace.end()
    session = named(memory_logger.pop(), "openai.live")[-1]
    metadata = session["metadata"]
    assert len(metadata[LIVE + "context"]) + metadata[LIVE + "records_omitted"] == 100


def test_last_total_is_billed_when_the_application_disconnects(memory_logger):
    """The process can be frozen right after ``close()``, so a known cost can't wait for the final report."""
    rows = []

    def hang_up(event):
        if event.type == "session.usage.updated":
            # Stop talking first. The client can't finish closing while more events than it buffers wait to be read.
            call.over = True
            call.speaker.join(10)
            call.connection.session.close()
            time.sleep(0.1)
            call.connection.close()
            rows.extend(memory_logger.pop())
            raise KeyboardInterrupt

    call = Call(Hosted(), on_event=hang_up)
    with serving(Tape(Hosted(), early_close=True)) as tape, pytest.raises(KeyboardInterrupt):
        call.run(sync_client(tape).live.connect())
    session = only(rows, "openai.live")
    assert session["metrics"]["end"]
    assert session["metrics"]["usage_seconds"] == call.events[-1].usage.seconds
    assert session["metadata"][LIVE + "usage_confirmed"] is False
    assert session["metadata"]["contrib.openai.incomplete"] is True

    # Braintrust would keep the first cost, so a later total isn't logged.
    assert list(call.connection)[-1].type == "session.closed"
    assert not memory_logger.pop()


@pytest.mark.parametrize(("reason", "failed"), [("connection_lost", True), ("expired", False)])
def test_close_reason_that_means_failure(memory_logger, reason, failed):
    """Synthetic: the recorded client call with only its final reason changed, which OpenAI can't be made to send."""
    tape = Tape(Client())
    assert tape.events[-1]["message"]["type"] == "session.closed"
    tape.events[-1]["message"]["reason"] = reason
    with serving(tape):
        Call(Client()).run(sync_client(tape).live.connect())
    session = only(memory_logger.pop(), "openai.live")
    assert session["metadata"][LIVE + "close_reason"] == reason
    assert bool(session.get("error")) is failed
    assert session["metadata"][LIVE + "usage_confirmed"] is True


@pytest.mark.parametrize(
    "output",
    [
        ENCODED,
        base64.encodebytes(bytes(range(256)) * 4).decode(),
        json.dumps({"audio": base64.encodebytes(bytes(range(256)) * 4).decode()}),
        {"type": "input_audio", "audio": ENCODED},
        [{"type": "input_audio", "audio": ENCODED}, ENCODED],
        [{"type": "input_text", "text": ENCODED}],
    ],
    ids=["string", "wrapped", "json", "dict", "list", "text"],
)
def test_encoded_data_is_left_out_of_context(memory_logger, output):
    trace = _live._LiveTrace()
    trace.open()
    trace.sending(({"type": "response.item.create", "item": {"type": "function_call_output", "output": output}},), {})
    trace.end()
    (record,) = only(memory_logger.pop(), "openai.live")["metadata"][LIVE + "context"]
    assert "omitted" in json.dumps(record)
    assert not any(line in json.dumps(record) for line in (ENCODED[:40], ENCODED[76:116], ENCODED[152:192]))


def test_ordinary_text_is_kept_in_context():
    text = "Order DMO1042 ships Friday.\n" + "\n".join(["one", "two", "three"] * 30)
    assert _live._text_only(text) == text
    assert _live._text_only([{"type": "output_text", "text": text}]) == [{"type": "output_text", "text": text}]


def test_cancelled_connect(memory_logger):
    async def cancel():
        with contextlib.closing(socket.create_server(("127.0.0.1", 0))) as listener:
            client = wrap_openai(
                openai.AsyncOpenAI(api_key="test-key", base_url=f"http://127.0.0.1:{listener.getsockname()[1]}/v1")
            )
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(client.live.connect().enter(), 0.1)

    asyncio.run(cancel())
    session = only(memory_logger.pop(), "openai.live")
    assert session["metadata"]["contrib.openai.incomplete"] is True
    assert "error" not in session


def test_application_spans_nest_where_the_application_put_them(memory_logger):
    seen = {}

    def lookup(event):
        inner = getattr(event, "event", None) or {}
        if inner.get("type") == "response.output_item.done" and inner["item"]["type"] == "function_call":
            seen["current"] = braintrust.current_span()
            # The receive task runs in its own context, and names a parent itself.
            with braintrust.start_span(name="lookup_order", parent=seen["session"]):
                with braintrust.start_span(name="order_database"):
                    pass

    async def call_center():
        call = Call(Hosted(), on_event=lookup)
        with braintrust.start_span(name="phone_call") as span:
            seen["session"] = span.export()
            await call.arun(async_client(tape).live.connect())
            with braintrust.start_span(name="wrap_up"):
                pass
        seen["span"] = span

    with serving(Tape(Hosted())) as tape:
        asyncio.run(call_center())
    rows = memory_logger.pop()

    # Ours is never current, so application spans don't land in it by accident.
    assert seen["current"] is seen["span"]
    phone_call = only(rows, "phone_call")
    assert {name(row) for row in children(rows, phone_call)} == {"openai.live", "lookup_order", "wrap_up"}
    assert [name(row) for row in children(rows, only(rows, "lookup_order"))] == ["order_database"]
    assert not {"lookup_order", "wrap_up"} & {name(row) for row in children(rows, only(rows, "openai.live"))}
    assert {row["root_span_id"] for row in rows} == {phone_call["root_span_id"]}


def test_without_a_logger_nothing_is_recorded(monkeypatch):
    monkeypatch.setattr(logger._state, "_local_logger", None)
    logger._state._cv_logger.set(None)
    monkeypatch.setattr(_live, "_Session", None)
    call, _ = replay(Refused())
    assert call.types == ["error"]


# Stand-ins for PyAV, which this session doesn't have, and which can't otherwise be slow or broken on demand.
SLOW_ENCODER = """
import time
print("encoder loading", flush=True)
time.sleep(0.5)
print("encoder loaded", flush=True)

class codec:
    Codec = staticmethod(lambda name, mode: None)
"""
BROKEN_ENCODERS = {
    "missing": "raise ModuleNotFoundError(\"No module named 'av'\")",
    "broken": "raise OSError('libavcodec could not be loaded')",
}
SETUPS = {
    "setup_openai": "assert setup_openai(project_name='encoder', project_id='project')",
    "auto_instrument": "assert auto_instrument()['openai']",
    "wrap_openai": "wrap_openai(client)",
}


def record_call(tmp_path, encoder, setup, *, settings=None, before_connecting=""):
    """Set up tracing in a new process, then make a call that receives a second of audio."""
    (tmp_path / "av.py").write_text(encoder)
    code = f"""
        import logging, os, sys
        import openai
        from braintrust import auto_instrument, init_logger, wrap_openai
        from braintrust.integrations.openai import _live, setup_openai
        from braintrust.integrations.openai._test_live_sessions import Refused, Tape, serving

        sys.path.insert(0, {str(tmp_path)!r})
        logging.basicConfig(level=logging.WARNING, stream=sys.stdout, format="%(message)s")
        init_logger(project="encoder", project_id="project")
        with serving(Tape(Refused())) as tape:
            client = openai.OpenAI(api_key="test-key", base_url=tape.base_url)
            {SETUPS[setup]}
            print("set up", flush=True)
            {before_connecting}
            with client.live.connect() as connection:
                connection.session.start(session=Refused().session)
                connection.recv()
                print("connected", flush=True)
                (trace,) = _live._closer.traces
                if trace._session.audio:
                    trace._session.audio.received(bytes(48000), 24000)
                del trace
    """
    with braintrust_api() as api:
        result = run_in_subprocess(code, env={**api.env, **(settings or {})})
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines(), api


@pytest.mark.parametrize(
    "setup, setting", [("setup_openai", USER_AUDIO), ("auto_instrument", AGENT_AUDIO), ("wrap_openai", USER_AUDIO)]
)
def test_encoder_is_loaded_during_setup(tmp_path, setup, setting):
    """Loading it can take seconds and holds the GIL, so during a call it would stop the whole application."""
    output, _ = record_call(tmp_path, SLOW_ENCODER, setup, settings={setting: "true"})
    assert output[:4] == ["encoder loading", "encoder loaded", "set up", "connected"]


@pytest.mark.parametrize("setup", SETUPS)
def test_encoder_is_never_loaded_without_recording(tmp_path, setup):
    output, api = record_call(tmp_path, SLOW_ENCODER, setup)
    assert output == ["set up", "connected"] and not api.files


def test_recording_turned_on_after_setup_loads_the_encoder_when_connecting(tmp_path):
    turn_on = f"os.environ[{AGENT_AUDIO!r}] = 'true'"
    output, _ = record_call(tmp_path, SLOW_ENCODER, "setup_openai", before_connecting=turn_on)
    assert output[:4] == ["set up", "encoder loading", "encoder loaded", "connected"]


@pytest.mark.parametrize(
    "setup, encoder",
    [
        ("setup_openai", "missing"),
        ("setup_openai", "broken"),
        ("auto_instrument", "broken"),
        ("wrap_openai", "broken"),
    ],
)
def test_setup_and_calls_work_without_an_encoder(tmp_path, setup, encoder):
    output, api = record_call(tmp_path, BROKEN_ENCODERS[encoder], setup, settings=AUDIO_ON)
    # As before, the first recording says that it stores raw PCM. Setup says nothing, since a call may never come.
    first, warning, *rest = output
    assert (first, rest) == ("set up", ["connected"]) and "PyAV" in warning
    assert len(api.files) == 1
    assert list(merged(api.rows, "openai.live").input["audio"]) == ["part-0"]


def test_setup_openai():
    verify_autoinstrument_script("test_auto_openai_live.py", timeout=60)
