# pylint: disable=protected-access
"""Pipecat tracing, exercised through real pipelines and the public setup.

Every test instruments Pipecat with ``setup_pipecat`` and runs a real
``PipelineWorker`` with real Pipecat processors and
OpenAI, ElevenLabs and Bedrock services replayed from cassettes; websocket
services replay through ``_WebsocketCassette``. Voice tests stream a speech fixture
from a websocket client through Silero VAD, exactly as a caller would. Tests
assert only on exported trace rows.
"""

import asyncio
import base64
import functools
import importlib
import inspect
import json
import logging
import math
import os
import socket
import sys
import tempfile
import time
import wave
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit, urlunsplit

import pytest
import pytest_asyncio
from braintrust import SpanCustomizer, logger, set_span_customizers
from braintrust.integrations.pipecat import set_model_client, setup_pipecat, wrap_pipeline_worker
from braintrust.integrations.test_utils import verify_autoinstrument_script
from braintrust.merge_row_batch import merge_row_batch
from braintrust.test_helpers import init_test_logger


if TYPE_CHECKING:
    from .tracing._eou import ControllerWait
    from .tracing.observer import BraintrustPipecatObserver, _Session


TEST_MODEL = "gpt-6-luna"
PROJECT = "test-project-pipecat-py-tracing"
SPEECH = Path(__file__).parents[2] / "fixtures/test_speech.wav"
INPUT_RATE = 16000
CHUNK_SECONDS = 0.02


# Speech-to-text uploads; replay matches method and URL only, so their audio
# bodies are never read back and need not be stored.
_AUDIO_UPLOAD_PATHS = ("/v1/audio/transcriptions", "/v1/audio/translations", "/v1/speech-to-text")
# Synthesized PCM kept per response: 1.5s at 24kHz 16-bit mono. Barge-in needs
# the agent still audible when VAD detects the user (~0.25s in); nothing else
# depends on its length.
_MAX_RECORDED_SPEECH_BYTES = 72_000


def _scrub_recording_upload(request, sanitize=lambda request: request):
    # aiohttp names some headers with its own str subclass, which YAML rejects,
    # and keeps multipart uploads as writer objects.
    request.headers = {str(name): value for name, value in request.headers.items()}
    url = urlsplit(request.uri)
    if request.body is not None and not isinstance(request.body, (bytes, str)):
        request.body = b""
    if request.method == "POST" and url.path.endswith(_AUDIO_UPLOAD_PATHS):
        request.body = b""
    request = sanitize(request)
    if request.method == "PUT" and ".amazonaws.com" in (url.hostname or ""):
        # Outbound session PCM varies with wall-clock latency. Playback checks
        # its placement and metadata; the upload body need not be retained.
        request.body = b""
        request.uri = urlunsplit((url.scheme, url.netloc, url.path, "", ""))
    return request


@pytest.fixture(scope="module")
def vcr_config(vcr_config, request):
    config = dict(vcr_config)
    if not _recording(request.config):
        config["record_mode"] = "none"
        if (
            request.config.getoption("--vcr-record") not in (None, "none")
            or request.config.getoption("--vcr-record-mode") not in (None, "none")
            or request.config.getoption("--disable-vcr")
        ):
            pytest.fail("Pipecat recording requires explicit local opt-in")
    scrub_response = config["before_record_response"]

    def scrub_audio_response(response):
        response = scrub_response(response)
        response["headers"] = {str(name): value for name, value in response.get("headers", {}).items()}
        body = response.get("body", {}).get("string")
        content_type = next(
            (values for name, values in response["headers"].items() if name.lower() == "content-type"), ""
        )
        content_type = str(content_type[0] if isinstance(content_type, list) and content_type else content_type)
        if body and content_type.startswith("audio/pcm") and len(body) > _MAX_RECORDED_SPEECH_BYTES:
            response["body"]["string"] = body[:_MAX_RECORDED_SPEECH_BYTES]
            return response
        if body:
            try:
                data = json.loads(body)
            except (ValueError, UnicodeDecodeError):
                return response
            if isinstance(data, dict) and "signedUrl" in data:
                data["signedUrl"] = data["signedUrl"].split("?", 1)[0]
                response["body"]["string"] = json.dumps(data).encode()
        return response

    config.update(
        before_record_request=functools.partial(_scrub_recording_upload, sanitize=config["before_record_request"]),
        before_record_response=scrub_audio_response,
    )
    return config


@pytest.fixture
def memory_logger(monkeypatch):
    # init_test_logger replaces this global; restore it after each test.
    monkeypatch.setattr(logger, "_compute_logger_metadata", logger._compute_logger_metadata)
    init_test_logger(PROJECT)
    with logger._internal_with_memory_background_logger() as bgl:
        yield bgl


@pytest.fixture
def attachment_uploads():
    # Real attachment uploads replay through VCR; rows stay in the memory logger.
    logger.login(api_key=os.environ.get("BRAINTRUST_API_KEY") or "sk-bt-pipecat-vcr")


def _instrument(**options):
    """Instrument Pipecat through the public setup, with this test's options."""
    assert setup_pipecat(project_name=PROJECT, **options)
    # Setup initializes a real project logger; trace into the local one instead.
    init_test_logger(PROJECT)


def _import(path):
    # Pipecat 1.3 downloads NLTK punkt_tab on import and splits TTS text with
    # it. Empty English parameters split on sentence punctuation, offline.
    data_dir = Path(tempfile.gettempdir()) / "braintrust-pipecat-nltk-data"
    english = data_dir / "tokenizers" / "punkt_tab" / "english"
    english.mkdir(parents=True, exist_ok=True)
    for name in ("collocations.tab", "sent_starters.txt", "abbrev_types.txt", "ortho_context.tab"):
        (english / name).touch()
    os.environ.setdefault("NLTK_DATA", str(data_dir))
    module_name, attr = path.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), attr)


def _private_words_context():
    LLMContext = _import("pipecat.processors.aggregators.llm_context.LLMContext")
    return LLMContext(messages=[{"role": "user", "content": "Reply with exactly: Private words."}])


def _as_list(result):
    # Pipecat 1.19 serializers return a list of frames/messages; older ones a
    # single value or None.
    if result is None:
        return []
    return result if isinstance(result, list) else [result]


def _frames():
    _import("pipecat.frames.frames.Frame")
    return importlib.import_module("pipecat.frames.frames")


def _spans_named(logs, name):
    return sorted(
        (log for log in logs if log.get("span_attributes", {}).get("name") == name),
        key=lambda log: log["metrics"]["start"],
    )


def _single_span(logs, name):
    matches = _spans_named(logs, name)
    assert len(matches) == 1, (name, matches)
    return matches[0]


def _link_targets(span, relationship):
    return [
        link["context"]["spanId"]
        for link in span["metadata"].get("links", [])
        if link["attributes"]["braintrust.relationship.type"] == relationship
    ]


def _assert_no_errors(logs):
    # A recorded provider error (quota, plan, auth) must not pass as a recording.
    assert not [row["span_attributes"]["name"] for row in logs if row.get("error")]


def _assert_all_ended(logs):
    for row in logs:
        assert row["metrics"].get("end") is not None, row
        if row["span_attributes"].get("name") in {"llm_response", "stt", "tts"}:
            assert set(row["metrics"]) <= {"start", "end"}, row


def _make_worker(pipeline, **overrides):
    PipelineWorker = _import("pipecat.pipeline.worker.PipelineWorker")
    signature = inspect.signature(PipelineWorker)
    kwargs = {"idle_timeout_secs": None}
    for name, value in {"enable_turn_tracking": False, "enable_rtvi": False, "check_dangling_tasks": False}.items():
        if name in signature.parameters:
            kwargs[name] = value
    kwargs.update(overrides)
    return PipelineWorker(pipeline, **kwargs)


@asynccontextmanager
async def _running(worker, *, cancel=False):
    """Run a worker; on exit, end it with an ``EndFrame`` and wait for shutdown."""
    WorkerRunner = _import("pipecat.workers.runner.WorkerRunner")
    kwargs = {"handle_sigint": False}
    if "check_dangling_tasks" in inspect.signature(WorkerRunner).parameters:
        kwargs["check_dangling_tasks"] = False
    runner = WorkerRunner(**kwargs)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())
    try:
        yield
        if cancel:
            await worker.cancel()
        else:
            await worker.queue_frame(_frames().EndFrame(reason="pipeline complete"))
        await asyncio.wait_for(running, 20)
    finally:
        if not running.done():
            await worker.cancel()
            await asyncio.wait_for(running, 10)


def _openai_llm(max_tokens=20, model=TEST_MODEL, **settings):
    OpenAILLMService = _import("pipecat.services.openai.llm.OpenAILLMService")
    return OpenAILLMService(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=OpenAILLMService.Settings(
            model=model,
            temperature=1.0,
            extra={"reasoning_effort": "none"},
            max_completion_tokens=max_tokens,
            **settings,
        ),
    )


def _openai_stt():
    OpenAISTTService = _import("pipecat.services.openai.stt.OpenAISTTService")
    return OpenAISTTService(
        api_key=os.environ["OPENAI_API_KEY"], settings=OpenAISTTService.Settings(model="whisper-1")
    )


def _openai_tts():
    OpenAITTSService = _import("pipecat.services.openai.tts.OpenAITTSService")
    return OpenAITTSService(
        api_key=os.environ["OPENAI_API_KEY"], settings=OpenAITTSService.Settings(model="tts-1", voice="alloy")
    )


async def _run_text_pipeline(processors, steps, *, until="LLMFullResponseEndFrame"):
    """Run each step in turn, waiting for ``until`` to reach the sink.

    A step is a context to submit, or a callable run once the previous step
    completes that returns the frames to queue, as an application would.
    """
    Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
    PipelineParams = _import("pipecat.pipeline.worker.PipelineParams")
    frames = _frames()
    worker = _make_worker(
        Pipeline(processors),
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
    )
    boundary = getattr(frames, until)
    worker.set_reached_downstream_filter((boundary,))
    reached = asyncio.Queue()
    errors = []

    @worker.event_handler("on_frame_reached_downstream")
    async def on_reached(_worker, frame):
        reached.put_nowait(frame)

    @worker.event_handler("on_pipeline_error")
    async def on_error(_worker, frame):
        errors.append(frame)
        reached.put_nowait(frame)

    async with _running(worker):
        for step in steps:
            await worker.queue_frames(step() if callable(step) else [frames.LLMContextFrame(step)])
            await asyncio.wait_for(reached.get(), 20)
    return errors


async def _run_frame_sequence(processors, conversation, *, expressive=False, metrics=False):
    """Submit native input through the real runner, waiting for downstream delivery."""
    frames = _frames()
    options = {}
    if expressive or metrics:
        options["params"] = _import("pipecat.pipeline.worker.PipelineParams")(
            enable_expressive_conversation=expressive, enable_metrics=metrics, enable_usage_metrics=metrics
        )
    worker = _make_worker(_import("pipecat.pipeline.pipeline.Pipeline")(processors), **options)
    worker.set_reached_downstream_filter((frames.Frame,))
    reached, started = asyncio.Queue(), asyncio.Event()
    retained = []

    @worker.event_handler("on_pipeline_started")
    async def on_started(_worker, _frame):
        retained.append(worker._braintrust_pipecat_observer._session)
        started.set()

    @worker.event_handler("on_frame_reached_downstream")
    async def on_reached(_worker, frame):
        reached.put_nowait(frame)

    @worker.event_handler("on_pipeline_error")
    async def on_error(_worker, frame):
        reached.put_nowait(frame)

    async def send(frame, *, until=None, wait=True):
        await worker.queue_frame(frame)
        if not wait:
            return None
        while True:
            received = await asyncio.wait_for(reached.get(), 20)
            assert not isinstance(received, frames.ErrorFrame), received.error
            matches = received is frame if until is None else isinstance(received, until)
            if matches:
                return received

    async with _running(worker):
        await asyncio.wait_for(started.wait(), 10)
        await conversation(send)
    observer = worker._braintrust_pipecat_observer
    _assert_cascade_released(observer, retained[0])


def _assert_cascade_released(observer, session):
    assert observer._session is None
    assert session.user._turn is session.user._speech is None
    assert not session.user._recognitions and not session.user._transcribed and not session.user._recognized_until
    assert session.agent._turn is session.agent._response is session.agent._playback is None
    assert not session.agent._synthesis and not session.agent._tools and not session.agent._requesters
    assert not session.agent._finished_tools
    assert session.linker.messages is session.linker.reply_to is None
    assert not session.linker._raw and not session.linker._submitted and not session.linker._transcripts
    assert not session.linker._provenance and not session.linker._tool_results
    assert not observer._response_frames and not observer._aggregation_parts and not observer._handled_metrics
    assert not observer._response_waiters and not observer._native_turn_processors
    assert not observer._response_turns and not observer._response_executions
    assert not observer._assistant_turns and not observer._assistant_handlers
    assert observer._terminal_processor is None


@dataclass
class _VoiceSession:
    """A websocket caller talking to STT -> LLM -> TTS -> playback."""

    system: str
    max_tokens: int = 20
    speaking_frames: bool = True
    inference_gate: bool = False
    smart_turn: bool = False
    delay_observer: bool = False
    hold_inflight_audio: bool = False
    cancel: bool = False
    # Without Pipecat's assistant aggregator there are no agent turns; a reply
    # is done once its response reaches the sink, or once it is interrupted.
    assistant_aggregator: bool = True
    observer: "BraintrustPipecatObserver | None" = field(init=False, default=None)
    tracker: "_Session | None" = field(init=False, default=None)
    controllers: "tuple[ControllerWait, ...]" = field(init=False, default=())
    assistant_turns: list = field(default_factory=list)
    played: bytearray = field(default_factory=bytearray)

    async def run(self, *, utterances=1, barge_in=False, services=None, shutdown_during_playback=False):
        frames = _frames()
        Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
        PipelineParams = _import("pipecat.pipeline.worker.PipelineParams")
        LLMContext = _import("pipecat.processors.aggregators.llm_context.LLMContext")
        universal = "pipecat.processors.aggregators.llm_response_universal"
        LLMContextAggregatorPair = _import(f"{universal}.LLMContextAggregatorPair")
        LLMUserAggregatorParams = _import(f"{universal}.LLMUserAggregatorParams")
        UserTurnStrategies = _import("pipecat.turns.user_turn_strategies.UserTurnStrategies")
        SpeechTimeout = _import("pipecat.turns.user_stop.SpeechTimeoutUserTurnStopStrategy")
        VADStart = _import("pipecat.turns.user_start.VADUserTurnStartStrategy")
        SileroVADAnalyzer = _import("pipecat.audio.vad.silero.SileroVADAnalyzer")
        VADParams = _import("pipecat.audio.vad.vad_analyzer.VADParams")
        stt_factory, llm_factory, tts_factory = services or (_openai_stt, _openai_llm, _openai_tts)
        WebsocketServerTransport = _import("pipecat.transports.websocket.server.WebsocketServerTransport")
        WebsocketServerParams = _import("pipecat.transports.websocket.server.WebsocketServerParams")
        ProtobufFrameSerializer = _import("pipecat.serializers.protobuf.ProtobufFrameSerializer")
        connect = _import("websockets.asyncio.client.connect")

        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        serializer = ProtobufFrameSerializer()
        transport = WebsocketServerTransport(
            host="127.0.0.1",
            port=port,
            params=WebsocketServerParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                audio_in_sample_rate=INPUT_RATE,
                audio_out_sample_rate=24000,
                serializer=serializer,
            ),
        )
        stt = stt_factory()
        stop = [SpeechTimeout(user_speech_timeout=0.5, enable_user_speaking_frames=self.speaking_frames)]
        if self.smart_turn:
            Analyzer = _import("pipecat.audio.turn.smart_turn.local_smart_turn_v3.LocalSmartTurnAnalyzerV3")
            AnalyzerStrategy = _import("pipecat.turns.user_stop.TurnAnalyzerUserTurnStopStrategy")
            stop = [AnalyzerStrategy(turn_analyzer=Analyzer())]
        if self.inference_gate:
            Gate = _import("pipecat.turns.user_stop.LLMTurnCompletionUserTurnStopStrategy")
            stop.append(Gate())
        aggregators = LLMContextAggregatorPair(
            LLMContext(messages=[{"role": "system", "content": self.system}]),
            user_params=LLMUserAggregatorParams(
                vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.5)),
                user_turn_strategies=UserTurnStrategies(
                    start=None if self.speaking_frames else [VADStart(enable_user_speaking_frames=False)],
                    stop=stop,
                ),
            ),
        )
        worker = _make_worker(
            Pipeline(
                [
                    transport.input(),
                    stt,
                    aggregators.user(),
                    llm_factory(self.max_tokens),
                    tts_factory(),
                    transport.output(),
                    *([aggregators.assistant()] if self.assistant_aggregator else []),
                ]
            ),
            params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
        )
        ready, turn_stopped = asyncio.Event(), asyncio.Event()
        self.observer = getattr(worker, "_braintrust_pipecat_observer")
        release_observer = asyncio.Event()
        if self.delay_observer:
            on_push = self.observer.on_push_frame
            started_turns = 0

            @aggregators.user().event_handler("on_user_turn_started")
            async def on_user_started(*_args):
                nonlocal started_turns
                started_turns += 1
                # Hold first-turn observations through commitment and the next
                # native turn's start, reproducing the ownership race through
                # the real audio pipeline without changing turn-taking.
                if started_turns == 2:
                    release_observer.set()

            async def delayed_push(data):
                if isinstance(data.frame, frames.VADUserStartedSpeakingFrame):
                    await release_observer.wait()
                await on_push(data)

            self.observer.on_push_frame = delayed_push
        retained = []

        @worker.event_handler("on_pipeline_started")
        async def on_started(_worker, _frame):
            retained.append(worker._braintrust_pipecat_observer._session)

        @transport.event_handler("on_websocket_ready")
        async def on_ready(_transport):
            ready.set()

        if self.assistant_aggregator:

            @aggregators.assistant().event_handler("on_assistant_turn_stopped")
            async def on_stopped(_aggregator, message, *_args):
                self.assistant_turns.append(message)
                turn_stopped.set()

        else:
            worker.set_reached_downstream_filter(
                (frames.LLMFullResponseStartFrame, frames.LLMFullResponseEndFrame, frames.InterruptionFrame)
            )
            responding = False

            @worker.event_handler("on_frame_reached_downstream")
            async def on_reply_done(_worker, frame):
                nonlocal responding
                if isinstance(frame, frames.LLMFullResponseStartFrame):
                    responding = True
                elif responding:
                    # The interrupted reply's end frame is dropped with it.
                    responding = False
                    self.assistant_turns.append(frame)
                    turn_stopped.set()

        with wave.open(str(SPEECH)) as audio:
            assert audio.getframerate() == INPUT_RATE
            pcm = audio.readframes(audio.getnframes())

        async with _running(worker, cancel=self.cancel):
            await asyncio.wait_for(ready.wait(), 10)
            self.tracker = self.observer._session
            hold_audio = self._hold_inflight_audio(transport.output()) if self.hold_inflight_audio else None
            async with connect(f"ws://127.0.0.1:{port}") as websocket:
                agent_audio = asyncio.Event()

                async def receive():
                    async for payload in websocket:
                        for frame in _as_list(await serializer.deserialize(payload)):
                            if isinstance(frame, frames.InputAudioRawFrame):
                                self.played.extend(frame.audio)
                                agent_audio.set()

                reading = asyncio.create_task(receive())
                for index in range(utterances):
                    if index and barge_in:
                        # Speak over the agent once its reply is audible.
                        await asyncio.wait_for(agent_audio.wait(), 30)
                        if hold_audio is not None:
                            hold_audio.set()
                    elif index:
                        await self._wait_for_turns(turn_stopped, index)
                    if shutdown_during_playback:
                        speaking = asyncio.create_task(self._speak(websocket, serializer, pcm))
                        try:
                            await asyncio.wait_for(agent_audio.wait(), 30)
                            await worker.cancel()
                        finally:
                            speaking.cancel()
                            await asyncio.gather(speaking, return_exceptions=True)
                        break
                    await self._speak(websocket, serializer, pcm)
                if not shutdown_during_playback:
                    await self._wait_for_turns(turn_stopped, utterances)
                release_observer.set()
                if self.observer._controller_queue is not None:
                    await asyncio.wait_for(self.observer._controller_queue.join(), 5)
                self.controllers = tuple(self.observer._controllers.values())
                reading.cancel()
                await asyncio.gather(reading, return_exceptions=True)
        _assert_cascade_released(worker._braintrust_pipecat_observer, retained[0])

    @staticmethod
    def _hold_inflight_audio(output):
        """Once armed, hold the next chunk the transport dequeues until it handles the interruption.

        Current Pipecat keeps the output audio task running through an
        interruption, so a chunk it already dequeued is still written and
        restarts bot speech. A loaded runner hits that window by chance; this
        reaches it on every run without replacing any Pipecat object.
        """
        OutputAudioRawFrame = _frames().OutputAudioRawFrame
        sender = output._media_senders[None]
        handle_frame, handle_interruptions = sender._handle_frame, sender.handle_interruptions
        armed, interrupted = asyncio.Event(), asyncio.Event()

        async def held_handle_frame(frame):
            if armed.is_set() and not interrupted.is_set() and isinstance(frame, OutputAudioRawFrame):
                await interrupted.wait()
            await handle_frame(frame)

        async def tracked_handle_interruptions(frame):
            await handle_interruptions(frame)
            if armed.is_set():
                interrupted.set()

        sender._handle_frame = held_handle_frame
        sender.handle_interruptions = tracked_handle_interruptions
        return armed

    async def _wait_for_turns(self, turn_stopped, count):
        while len(self.assistant_turns) < count:
            turn_stopped.clear()
            await asyncio.wait_for(turn_stopped.wait(), 30)

    @staticmethod
    async def _speak(websocket, serializer, pcm):
        # Real-time pacing lets VAD and turn-stop timers behave as in a call.
        # The wire has one audio message: a client's outgoing audio is the
        # server's input, serialized like any outgoing audio frame.
        chunk = int(INPUT_RATE * CHUNK_SECONDS) * 2
        audio = [pcm[offset : offset + chunk] for offset in range(0, len(pcm), chunk)]
        audio += [bytes(chunk)] * int(1.5 / CHUNK_SECONDS)
        OutputAudioRawFrame = _frames().OutputAudioRawFrame
        for samples in audio:
            for message in _as_list(await serializer.serialize(OutputAudioRawFrame(samples, INPUT_RATE, 1))):
                await websocket.send(message)
            await asyncio.sleep(CHUNK_SECONDS)


# Setup


@pytest.mark.parametrize("hook", range(4))
@pytest.mark.parametrize("change", ["missing", "signature", "async"])
def test_eou_optional_hooks_are_gated_together(monkeypatch, hook, change):
    """Pure patch routing, independent of provider response payloads."""
    from .patchers import EOUWaitPatcher

    patcher = EOUWaitPatcher.sub_patchers[hook]
    parent, name = patcher.target_path.rsplit(".", 1)
    target = _import(f"{patcher.target_module}.{parent}")
    method = getattr(target, name)
    assert EOUWaitPatcher.applies(None, None)
    replacement = None if change == "missing" else dict.get
    if change == "async" and not inspect.iscoroutinefunction(method):
        replacement = _import("pipecat.turns.user_turn_controller.UserTurnController").process_frame
    monkeypatch.setattr(target, name, replacement)
    assert not EOUWaitPatcher.applies(None, None)


def test_setup_and_wrap_pipeline_worker_are_idempotent(memory_logger):
    PipelineWorker = _import("pipecat.pipeline.worker.PipelineWorker")
    Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
    IdentityFilter = _import("pipecat.processors.filters.identity_filter.IdentityFilter")
    _instrument()
    _instrument()
    assert wrap_pipeline_worker(PipelineWorker) is PipelineWorker

    async def run():
        async with _running(_make_worker(Pipeline([IdentityFilter()]))):
            pass

    # Repeated setup and wrapping still trace each worker exactly once.
    asyncio.run(run())
    asyncio.run(run())
    sessions = _spans_named(memory_logger.pop(), "session")
    assert len(sessions) == 2
    assert all(session["metadata"]["contrib.pipecat.terminal_frame"] == "EndFrame" for session in sessions)


# Recording setup


@pytest.fixture
def install_codec(tmp_path, monkeypatch):
    """Install a stand-in PyAV that is not loaded yet, so loading it shows in sys.modules.

    This session has no PyAV, and only a stand-in can be missing or broken on demand.
    """
    from .patchers import _DEFAULT_OBSERVER_OPTIONS
    from .tracing._common import can_record

    monkeypatch.setitem(sys.modules, "av", None)  # Restores the original entry after the test.
    for option in _DEFAULT_OBSERVER_OPTIONS:
        monkeypatch.setitem(_DEFAULT_OBSERVER_OPTIONS, option, None)
    for direction in ("USER", "AGENT"):
        monkeypatch.delenv(f"BRAINTRUST_CAPTURE_{direction}_AUDIO_ATTACHMENTS", raising=False)
    can_record.cache_clear()

    def install(source):
        (tmp_path / "av.py").write_text(source)
        monkeypatch.syspath_prepend(tmp_path)
        monkeypatch.delitem(sys.modules, "av")

    yield install
    can_record.cache_clear()


_WORKING_CODEC = "class codec:\n    Codec = staticmethod(lambda name, mode: None)\n"
_BROKEN_CODEC = "raise OSError('libavcodec could not be loaded')\n"
# Slow only the first time: the import, then the first lookup of each codec.
_COLD_CODEC = """
import functools, time
time.sleep(7)
class codec:
    Codec = functools.cache(lambda name, mode: time.sleep(1))
"""


def _wrap(**options):
    return wrap_pipeline_worker(_import("pipecat.pipeline.worker.PipelineWorker"), **options)


@pytest.mark.parametrize("entrypoint", [setup_pipecat, _wrap])
def test_setup_loads_the_recording_codec_before_any_call(install_codec, memory_logger, entrypoint):
    # A cold load holds the GIL for seconds, so a call would stall even if a thread did it.
    install_codec(_WORKING_CODEC)
    entrypoint(capture_user_audio_attachments=True)
    assert "av" in sys.modules


@pytest.mark.parametrize("entrypoint", [setup_pipecat, _wrap])
@pytest.mark.parametrize("enabled", ["1", 2])
def test_setup_accepts_any_truthy_capture_option(install_codec, memory_logger, caplog, entrypoint, enabled):
    # Applications pass values such as os.getenv("RECORD_CALLS"); each enables one channel.
    install_codec(_WORKING_CODEC)
    with caplog.at_level(logging.WARNING, logger="braintrust"):
        entrypoint(capture_user_audio_attachments=enabled, capture_agent_audio_attachments=True)
    assert not [record.getMessage() for record in caplog.records if record.name == "braintrust"]
    assert "av" in sys.modules


def test_auto_instrument_loads_the_recording_codec_when_the_environment_enables_capture(install_codec, monkeypatch):
    from braintrust.integrations.pipecat import PipecatIntegration

    install_codec(_WORKING_CODEC)
    monkeypatch.setenv("BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS", "true")
    assert PipecatIntegration.setup()
    assert "av" in sys.modules


@pytest.mark.parametrize("entrypoint", [setup_pipecat, _wrap])
def test_setup_without_recording_never_loads_the_codec(install_codec, memory_logger, entrypoint):
    install_codec(_WORKING_CODEC)
    entrypoint()
    assert "av" not in sys.modules


def test_session_startup_after_setup_does_no_cold_codec_work(install_codec, memory_logger, monkeypatch):
    now_ns, cold_work = 1_000_000_000, []

    def wait(seconds):
        nonlocal now_ns
        now_ns += round(seconds * 1_000_000_000)

    def sleep(seconds):
        cold_work.append(seconds)
        wait(seconds)

    # Pipecat and the recorder share this clock, and only cold codec work and the caller move it.
    monkeypatch.setattr(time, "monotonic_ns", lambda: now_ns)
    monkeypatch.setattr(time, "sleep", sleep)
    install_codec(_COLD_CODEC)
    _instrument(capture_user_audio_attachments=True)
    during_setup = list(cold_work)

    async def speak(send):
        wait(0.25)
        await send(_frames().InputAudioRawFrame(b"\1\0" * 320, INPUT_RATE, 1))

    asyncio.run(_run_frame_sequence([], speak))

    # The recording runs from the session start through the 20 ms of speech at 250 ms.
    # The stand-in cannot encode it, so the segment is omitted but keeps its placement.
    (segment,) = _single_span(memory_logger.pop(), "session")["metadata"]["audio.segments"].values()
    assert (segment["start_offset_ms"], segment["duration_ms"]) == (0, 270)
    assert cold_work == during_setup == [7, 1]


@pytest.mark.vcr(cassette_name="test_voice_session_traces_turns_speech_recognition_generation_and_playback")
@pytest.mark.asyncio
@pytest.mark.parametrize("capture_after_setup", [False, True])
@pytest.mark.parametrize("codec", [None, _BROKEN_CODEC], ids=["missing", "broken"])
async def test_call_completes_without_recording_when_requested_opus_is_unavailable(
    install_codec, memory_logger, monkeypatch, caplog, codec, capture_after_setup
):
    from braintrust.audio import AudioEncoding, AudioRecordingOptions

    if codec is not None:
        install_codec(codec)
    opus = AudioRecordingOptions(encoding=AudioEncoding(codec="opus", container="ogg"))
    with caplog.at_level(logging.WARNING, logger="braintrust"):
        _instrument(capture_audio_attachments=None if capture_after_setup else True, audio_recording_options=opus)
        if capture_after_setup:
            assert not caplog.records
            monkeypatch.setenv("BRAINTRUST_CAPTURE_USER_AUDIO_ATTACHMENTS", "true")
            monkeypatch.setenv("BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS", "true")
        session = _VoiceSession(system="Reply with exactly: Hi.")
        await session.run()

    # The application is unaffected, and one error says how to restore recording.
    assert session.played
    (record,) = [record for record in caplog.records if record.name == "braintrust"]
    assert record.levelno == logging.ERROR
    assert "without audio recording" in record.getMessage()
    assert "Install braintrust[audio]" in record.getMessage()
    logs = memory_logger.pop()
    root = _single_span(logs, "session")
    assert "audio.segments" not in root["metadata"]
    assert "audio" not in (root.get("input") or {})
    assert _single_span(logs, "user_speech") and _single_span(logs, "agent_speech")
    _assert_no_errors(logs)
    _assert_all_ended(logs)


@pytest.mark.vcr(cassette_name="test_voice_session_traces_turns_speech_recognition_generation_and_playback")
@pytest.mark.asyncio
async def test_call_is_recorded_as_pcm_by_default_when_opus_is_unavailable(
    install_codec, memory_logger, attachment_uploads, monkeypatch, caplog
):
    from braintrust._audio import middleware

    monkeypatch.setattr(middleware, "_warned_missing_codec", False)
    with caplog.at_level(logging.WARNING, logger="braintrust"):
        _instrument(capture_audio_attachments=True)
        await _VoiceSession(system="Reply with exactly: Hi.").run()

    (record,) = [record for record in caplog.records if record.name == "braintrust"]
    assert record.levelno == logging.WARNING
    assert "recording raw PCM" in record.getMessage()
    segments = _single_span(memory_logger.pop(), "session")["metadata"]["audio.segments"]
    assert segments
    for segment in segments.values():
        assert (segment["state"], segment["mime_type"], segment["encoding"]) == ("ready", "audio/pcm", "pcm")


@pytest.mark.vcr
@pytest.mark.skipif(__import__("sys").version_info < (3, 11), reason="Pipecat AI 1.x requires Python 3.11+")
@pytest.mark.parametrize("entrypoint", ["auto", "wrap"])
def test_auto_instrument_pipecat_subprocess(monkeypatch, entrypoint):
    pytest.importorskip("pipecat")
    _replay_environment(monkeypatch)
    monkeypatch.setenv("BRAINTRUST_TEST_PIPECAT_ENTRYPOINT", entrypoint)
    verify_autoinstrument_script("test_auto_pipecat.py")


# Voice sessions


@pytest.mark.vcr(cassette_name="test_voice_session_traces_turns_speech_recognition_generation_and_playback")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "speaking_frames,inference_gate,smart_turn,cancel",
    [
        (True, False, False, False),
        (False, False, False, False),
        (True, True, False, False),
        (True, False, True, False),
        (True, False, False, True),
    ],
)
async def test_voice_session_traces_turns_speech_recognition_generation_and_playback(
    memory_logger, attachment_uploads, speaking_frames, inference_gate, smart_turn, cancel
):
    from braintrust._audio.config import AudioEncoding, AudioRecordingOptions
    from braintrust.integrations.versioning import detect_module_version, version_satisfies

    pipecat = pytest.importorskip("pipecat")
    if inference_gate and not version_satisfies(detect_module_version(pipecat, ("pipecat",)), ">=1.16.0"):
        pytest.skip("ALL stop-strategy composition is qualified on Pipecat 1.16.0")
    _instrument(
        capture_audio_attachments=True,
        audio_recording_options=AudioRecordingOptions(encoding=AudioEncoding(codec="pcm", container="wav")),
    )
    session = _VoiceSession(
        system="Reply with exactly: Hi.",
        speaking_frames=speaking_frames,
        inference_gate=inference_gate,
        smart_turn=smart_turn,
        cancel=cancel,
    )
    await session.run()

    logs = memory_logger.pop()
    root = _single_span(logs, "session")
    assert root["metadata"]["audio.schema.version"] == "3.2.0"
    assert root["metadata"]["audio.sources"] == {
        "session-input": {"label": "Agent input audio"},
        "agent-output": {"label": "Agent audio"},
    }
    assert root["metadata"]["contrib.pipecat.terminal_frame"] == ("CancelFrame" if cancel else "EndFrame")
    if not cancel:
        assert root["metadata"]["contrib.pipecat.reason"] == "pipeline complete"
    assert session.observer._controllers == {}
    assert session.observer._controller_queue is None
    for controller in session.controllers:
        assert controller.span is None and controller.turn is None
        assert controller.session is None and controller.controller is None
    user_turn = _single_span(logs, "user_turn")
    agent_turn = _single_span(logs, "agent_turn")
    speech = _single_span(logs, "user_speech")
    wait = _single_span(logs, "eou_wait")
    assert wait["metadata"]["eou.outcome"] == "committed"
    assert wait["metadata"]["eou.speech_end_source"] == "vad"
    assert wait["span_parents"] == [user_turn["span_id"]]
    assert wait["metadata"]["turn.id"] == user_turn["span_id"]
    assert wait["metrics"]["start"] == pytest.approx(speech["metrics"]["end"], abs=0.03)
    assert "eou.detection_methods" not in wait["metadata"]
    recognition = _single_span(logs, "stt")
    model = _single_span(logs, "llm_response")
    if inference_gate:
        assert wait["metrics"]["start"] < model["metrics"]["start"] < wait["metrics"]["end"]
        assert "eou.end_reason" not in wait["metadata"]
    synthesis = _single_span(logs, "tts")
    playback = _single_span(logs, "agent_speech")

    # User side: VAD speech within the native turn, recognized from its start.
    assert speech["span_parents"] == [user_turn["span_id"]]
    assert user_turn["metadata"]["turn.incomplete"] is False
    assert (
        user_turn["metadata"]["audio.selections"]["selection-0"]
        == speech["metadata"]["audio.selections"]["selection-0"]
    )
    assert recognition["span_parents"] == [user_turn["span_id"]]
    assert recognition["metrics"]["start"] == pytest.approx(speech["metrics"]["start"], abs=1e-6)
    assert recognition["output"][0]["role"] == "user" and recognition["output"][0]["content"]
    assert recognition["metadata"]["provider"] == "openai"
    assert _link_targets(recognition, "transcribes") == [speech["span_id"]]
    assert user_turn["input"] == recognition["output"]

    # Agent side: the reply turn owns generation, synthesis and playback.
    assert agent_turn["metadata"]["turn.reply_to"] == user_turn["span_id"]
    assert agent_turn["metadata"]["turn.incomplete"] is False
    for operation in (model, synthesis, playback):
        assert operation["span_parents"] == [agent_turn["span_id"]]
        assert operation["metadata"]["turn.id"] == agent_turn["span_id"]
        assert operation["metrics"]["end"] <= agent_turn["metrics"]["end"]
    assert model["span_attributes"]["type"] == "task"
    assert model["metadata"]["model"] == TEST_MODEL
    assert model["metadata"]["provider"] == "openai"
    assert model["input"][-1] == recognition["output"][0]
    if inference_gate:
        assert any(message.get("content") == session.system for message in model["input"])
    else:
        assert model["input"][0] == {"role": "system", "content": session.system}
    assert model["output"][0]["role"] == "assistant"
    assert model["output"][0]["content"].strip() == "Hi."
    assert set(model["output"][0]) == {"role", "content"}
    # Token usage belongs to provider spans; the request settings are here.
    assert not {"prompt_tokens", "completion_tokens", "tokens"} & set(model["metrics"])
    assert "time_to_first_token" not in model["metrics"]
    assert {key: model["metadata"][key] for key in ("temperature", "max_completion_tokens", "reasoning_effort")} == {
        "temperature": 1.0,
        "max_completion_tokens": 20,
        "reasoning_effort": "none",
    }
    assert _link_targets(model, "uses_context") == [recognition["span_id"]]
    assert synthesis["metadata"]["model"] == "tts-1"
    assert synthesis["input"]["text"].strip() == "Hi."
    assert "characters" not in synthesis["metrics"]
    assert _link_targets(synthesis, "generated_by") == [model["span_id"]]
    assert _link_targets(playback, "generated_by") == [synthesis["span_id"]]
    assert playback["metadata"]["audio.speaker_ids"] == synthesis["metadata"]["audio.speaker_ids"]
    assert playback["metadata"]["contrib.pipecat.interrupted"] is False
    assert playback["output"] == [{"role": "assistant", "content": synthesis["input"]["text"]}]
    assert "audio.participant_ids" in playback["metadata"]
    # Covered clients without their provider integration emit only Pipecat wrappers.
    assert not [row for row in logs if row["span_attributes"].get("type") == "llm"]

    # Both directions land in shared recordings; playback is what was sent.
    assert session.played
    segments = root["metadata"]["audio.segments"]
    assert segments and all(segment["state"] == "ready" for segment in segments.values()), segments
    for segment in segments.values():
        assert segment["channels"] == {"0": {"sources": ["session-input"]}, "1": {"sources": ["agent-output"]}}
        assert segment["attachment"]["ref"].startswith("/input/audio/")
    _assert_all_ended(logs)


@pytest.mark.vcr(cassette_name="test_consecutive_voice_turns_reply_to_and_link_only_their_own_speech")
@pytest.mark.asyncio
@pytest.mark.parametrize("delayed", [False, True])
async def test_consecutive_voice_turns_reply_to_and_link_only_their_own_speech(
    memory_logger, attachment_uploads, delayed
):
    from braintrust._audio.config import AudioEncoding, AudioRecordingOptions

    # User audio only, configured when wrapping: agent playback is not recorded.
    _instrument()
    assert wrap_pipeline_worker(
        _import("pipecat.pipeline.worker.PipelineWorker"),
        capture_user_audio_attachments=True,
        capture_agent_audio_attachments=False,
        audio_recording_options=AudioRecordingOptions(encoding=AudioEncoding(codec="pcm", container="wav")),
    ) is _import("pipecat.pipeline.worker.PipelineWorker")
    await _VoiceSession(system="Reply with exactly one word: Okay.", delay_observer=delayed).run(utterances=2)

    logs = memory_logger.pop()
    user_turns = _spans_named(logs, "user_turn")
    agent_turns = _spans_named(logs, "agent_turn")
    speeches = _spans_named(logs, "user_speech")
    recognitions = _spans_named(logs, "stt")
    models = _spans_named(logs, "llm_response")
    waits = _spans_named(logs, "eou_wait")
    assert len(waits) == 2
    for wait, turn in zip(waits, user_turns):
        assert wait["span_parents"] == [turn["span_id"]]
        assert wait["metadata"]["turn.id"] == turn["span_id"]
    for synthesis in _spans_named(logs, "tts"):
        assert "characters" not in synthesis["metrics"]
    assert len(user_turns) == len(agent_turns) == len(speeches) == len(recognitions) == len(models) == 2
    for index, (user_turn, agent_turn, speech, recognition, model) in enumerate(
        zip(user_turns, agent_turns, speeches, recognitions, models)
    ):
        assert agent_turn["metadata"]["turn.incomplete"] is False
        # VAD confirms speech after it starts; the turn starts with the speech.
        assert user_turn["metrics"]["start"] == pytest.approx(speech["metrics"]["start"], abs=1e-6, rel=0)
        if delayed and index == 0:
            # Provider execution preceded the queued speech/turn observations.
            # Keep the native context-item link below without guessing which
            # speech interval or turn that execution belonged to.
            assert "turn.reply_to" not in agent_turn["metadata"]
            assert recognition["span_parents"] == [_single_span(logs, "session")["span_id"]]
            assert "turn.id" not in recognition["metadata"]
            assert not _link_targets(recognition, "transcribes")
        else:
            assert agent_turn["metadata"]["turn.reply_to"] == user_turn["span_id"]
            assert recognition["span_parents"] == [user_turn["span_id"]]
            assert recognition["metrics"]["start"] == pytest.approx(speech["metrics"]["start"], abs=1e-6)
            assert _link_targets(recognition, "transcribes") == [speech["span_id"]]
        # The second request repeats the first utterance in its context, but
        # links only the transcript it newly consumes.
        assert _link_targets(model, "uses_context") == [recognition["span_id"]]
        assert model["metadata"]["turn.id"] == agent_turn["span_id"]
    assert user_turns[0]["metrics"]["end"] <= user_turns[1]["metrics"]["start"]
    assert agent_turns[0]["metrics"]["end"] <= agent_turns[1]["metrics"]["start"]
    segments = _single_span(logs, "session")["metadata"]["audio.segments"]
    assert segments
    for segment in segments.values():
        assert segment["channels"] == {"0": {"sources": ["session-input"]}}
    _assert_all_ended(logs)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_user_barge_in_interrupts_agent_playback(memory_logger):
    _instrument(capture_audio_attachments=False)
    session = _VoiceSession(
        system="Count from one to ten in words, then stop. If interrupted, reply exactly: Okay.",
        max_tokens=30,
        # The transport still writes the chunk it dequeued before the
        # interruption. That audio must not open speech without a turn.
        hold_inflight_audio=True,
    )
    await session.run(utterances=2, barge_in=True)

    logs = memory_logger.pop()
    user_turns = _spans_named(logs, "user_turn")
    interrupted, reply = _spans_named(logs, "agent_turn")
    assert len(user_turns) == 2
    # The interrupted reply ends incomplete, with its playback cut short.
    assert interrupted["metadata"]["turn.incomplete"] is True
    assert interrupted["metadata"]["turn.reply_to"] == user_turns[0]["span_id"]
    speech = _spans_named(logs, "agent_speech")
    assert [row["metadata"].get("turn.id") for row in speech] == [interrupted["span_id"], reply["span_id"]]
    cut = speech[0]
    assert cut["metadata"]["contrib.pipecat.interrupted"] is True
    assert interrupted["metrics"]["end"] <= user_turns[1]["metrics"]["end"]
    # The answer to the interruption is a separate, complete turn.
    assert reply["metadata"]["turn.incomplete"] is False
    assert reply["metrics"]["start"] >= interrupted["metrics"]["end"]
    _assert_all_ended(logs)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_barge_in_without_assistant_aggregator_opens_no_leftover_speech(memory_logger):
    _instrument(capture_audio_attachments=False)
    session = _VoiceSession(
        system="Count from one to ten in words, then stop. If interrupted, reply exactly: Okay.",
        max_tokens=30,
        hold_inflight_audio=True,
        assistant_aggregator=False,
    )
    await session.run(utterances=2, barge_in=True)

    logs = memory_logger.pop()
    assert not _spans_named(logs, "agent_turn")
    # The interrupted reply's speech, then the answer's. The chunk the transport
    # still writes after the interruption must not open a third.
    cut, answer = _spans_named(logs, "agent_speech")
    assert cut["metadata"]["contrib.pipecat.interrupted"] is True
    assert answer["metadata"]["contrib.pipecat.interrupted"] is False
    assert answer["metrics"]["start"] >= cut["metrics"]["end"]
    _assert_all_ended(logs)


# Text pipelines


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_responses_without_assistant_aggregator_remain_under_session(memory_logger):
    LLMContext = _import("pipecat.processors.aggregators.llm_context.LLMContext")
    first = LLMContext(messages=[{"role": "user", "content": "Reply with exactly: One."}])
    second = LLMContext(messages=[{"role": "user", "content": "Reply with exactly: Two."}])
    _instrument()
    await _run_text_pipeline([_openai_llm()], [first, second])

    logs = memory_logger.pop()
    assert not _spans_named(logs, "agent_turn")
    responses = _spans_named(logs, "llm_response")
    assert len(responses) == 2
    for response in responses:
        assert response["span_parents"] == [_single_span(logs, "session")["span_id"]]
        assert "turn.id" not in response["metadata"]
        assert "turn.reply_to" not in response["metadata"]
    assert [row["output"][0]["content"].strip() for row in responses] == ["One.", "Two."]
    _assert_all_ended(logs)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_unrelated_transcript_text_does_not_establish_context_provenance(memory_logger):
    frames = _frames()
    LLMContext = _import("pipecat.processors.aggregators.llm_context.LLMContext")
    context = LLMContext(messages=[{"role": "user", "content": "Hello"}])

    def first():
        # A text application feeds transcripts natively, then requests a reply.
        return [frames.TranscriptionFrame("Hello", "caller", "0"), frames.LLMContextFrame(context)]

    def edited():
        # The application extends the existing user message in place.
        # Its text matches the two transcripts joined, which is not provenance.
        context.get_messages()[0]["content"] = "Hello again"
        return [frames.TranscriptionFrame("again", "caller", "1"), frames.LLMContextFrame(context)]

    _instrument()
    await _run_text_pipeline([_openai_llm()], [first, edited])

    logs = memory_logger.pop()
    transcripts = {row["output"][0]["content"]: row["span_id"] for row in _spans_named(logs, "transcript_received")}
    first_response, second_response = _spans_named(logs, "llm_response")
    assert set(transcripts) == {"Hello", "again"}
    assert _link_targets(first_response, "uses_context") == []
    assert _link_targets(second_response, "uses_context") == []
    _assert_all_ended(logs)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_synthesis_without_output_transport_is_not_playback_and_respects_customizers(memory_logger):
    class Redact(SpanCustomizer):
        def on_span_export(self, data):
            if "input" in data:
                data["input"] = "[redacted]"
            return data

    context = _private_words_context()
    # Synthesized buffers never reached a transport, so nobody heard them.
    _instrument(capture_agent_audio_attachments=True)
    set_span_customizers([Redact()])
    try:
        await _run_text_pipeline([_openai_llm(), _openai_tts()], [context], until="TTSStoppedFrame")
    finally:
        set_span_customizers(None)

    logs = memory_logger.pop()
    synthesis = [row for row in logs if row.get("span_attributes", {}).get("name") == "tts"]
    assert synthesis and all(row["input"] == "[redacted]" for row in synthesis if "input" in row)
    assert "characters" not in _single_span(logs, "tts")["metrics"]
    assert not _spans_named(logs, "agent_speech")
    assert "audio.segments" not in _single_span(logs, "session")["metadata"]
    _assert_all_ended(logs)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_failed_transport_writes_do_not_emit_agent_speech(memory_logger):
    WebsocketServerTransport = _import("pipecat.transports.websocket.server.WebsocketServerTransport")
    WebsocketServerParams = _import("pipecat.transports.websocket.server.WebsocketServerParams")
    ProtobufFrameSerializer = _import("pipecat.serializers.protobuf.ProtobufFrameSerializer")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    transport = WebsocketServerTransport(
        host="127.0.0.1",
        port=port,
        params=WebsocketServerParams(
            audio_out_enabled=True,
            audio_out_sample_rate=24000,
            serializer=ProtobufFrameSerializer(),
        ),
    )
    context = _private_words_context()
    # No client connects: the real transport rejects every write after Pipecat
    # has emitted BotStartedSpeakingFrame. No replacement transport or write
    # method is needed.
    _instrument(capture_agent_audio_attachments=True)
    await _run_text_pipeline(
        [transport.input(), _openai_llm(), _openai_tts(), transport.output()],
        [context],
        until="TTSStoppedFrame",
    )
    logs = memory_logger.pop()
    assert _spans_named(logs, "llm_response")
    assert _spans_named(logs, "tts")
    assert not _spans_named(logs, "agent_speech")
    assert "audio.segments" not in _single_span(logs, "session")["metadata"]
    assert not _spans_named(logs, "agent_turn")
    _assert_all_ended(logs)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_service_errors_are_attributed_to_the_failing_service(memory_logger):
    LLMContext = _import("pipecat.processors.aggregators.llm_context.LLMContext")
    context = LLMContext(messages=[{"role": "user", "content": "Hello."}])
    _instrument()
    errors = await _run_text_pipeline([_openai_llm(model="braintrust-nonexistent-model")], [context])
    assert errors

    logs = memory_logger.pop()
    response = _single_span(logs, "llm_response")
    assert "braintrust-nonexistent-model" in response["error"]
    assert "braintrust-nonexistent-model" in _single_span(logs, "session")["error"]
    _assert_all_ended(logs)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_tracing_failures_never_break_the_pipeline_or_session(memory_logger, monkeypatch, caplog):
    from braintrust.logger import SpanImpl

    LLMContext = _import("pipecat.processors.aggregators.llm_context.LLMContext")
    end = SpanImpl.end

    # Narrow injected failure: exporting a model span fails during the run and
    # again at shutdown. Recordings cannot provoke this.
    def failing_end(span, *args, **kwargs):
        if span._name == "llm_response":
            raise RuntimeError("span export failed")
        return end(span, *args, **kwargs)

    monkeypatch.setattr(SpanImpl, "end", failing_end)
    context = LLMContext(messages=[{"role": "user", "content": "Reply with exactly: Fine."}])
    _instrument()
    with caplog.at_level(logging.WARNING, logger="braintrust"):
        await _run_text_pipeline([_openai_llm()], [context])

    assert "Unable to trace Pipecat" in caplog.text
    assert "Unable to close Pipecat trace" in caplog.text
    logs = memory_logger.pop()
    root = _single_span(logs, "session")
    assert root["metrics"].get("end") is not None
    assert root["metadata"]["contrib.pipecat.terminal_frame"] == "EndFrame"


LIVE_MODEL = "gpt-live-1"
LIVE_BACKEND_MODEL = "gpt-5.4-mini"
LIVE_INSTRUCTIONS = (
    "Speak English. When the caller asks about an order, use lookup_order. "
    "If it is unavailable, briefly say you cannot look it up right now."
)
LIVE_CALLER_PROMPT = "Hi, can you check the status of order demo 1042 for me?"
LIVE_TOOL = {
    "name": "lookup_order",
    "description": "Look up a demo order.",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
}


async def _record_live_capture(path):
    """Capture a real GPT-Live session for ``test_live_observations``.

    A local proxy forwards Pipecat's real ``OpenAILiveLLMService`` to the Live
    API and logs every JSON event in order, dropping audio payloads. The caller
    speaks a TTS-synthesized order question; Pipecat's real missing-tool handler
    answers ``lookup_order``. Like VCR's ``once`` mode, this runs only when the
    capture is missing, and never in CI.
    """
    from openai import AsyncOpenAI
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve
    from websockets.exceptions import ConnectionClosed

    live = _import("pipecat.services.openai.live.llm")
    FunctionSchema = _import("pipecat.adapters.llm.schemas.function_schema.FunctionSchema")
    ToolsSchema = _import("pipecat.adapters.llm.schemas.tools_schema.ToolsSchema")
    Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
    LLMContext = _import("pipecat.processors.aggregators.llm_context.LLMContext")
    LLMContextAggregatorPair = _import(
        "pipecat.processors.aggregators.llm_response_universal.LLMContextAggregatorPair"
    )
    OpenAIResponsesLLMService = _import("pipecat.services.openai.responses.llm.OpenAIResponsesLLMService")
    WorkerRunner = _import("pipecat.workers.runner.WorkerRunner")
    frames = _frames()

    api_key = os.environ["OPENAI_API_KEY"]
    sample_rate = 24000
    speech = await AsyncOpenAI(api_key=api_key).audio.speech.create(
        model="tts-1", voice="alloy", input=LIVE_CALLER_PROMPT, response_format="pcm"
    )
    pcm = speech.content + b"\x00" * (sample_rate * 2 * 2)  # 2s of trailing silence ends the turn.

    records = []
    started, replied = asyncio.Event(), asyncio.Event()
    last_output = [0.0]

    def log(direction, raw):
        event = json.loads(raw)
        kind = event.get("type", "")
        if kind == "session.started":
            started.set()
        if kind == "session.output_transcript.delta":
            last_output[0] = time.monotonic()
        if (
            kind == "response.event"
            and event["event"]["type"] == "response.completed"
            and any(r["event"]["type"] == "response.create" for r in records)
        ):
            replied.set()
        if "audio" not in kind:
            records.append({"direction": direction, "event": event})

    async def proxy(client):
        upstream_url = "wss://api.openai.com/v1/live/sessions"
        async with connect(upstream_url, additional_headers={"Authorization": f"Bearer {api_key}"}) as upstream:

            async def pump(source, sink, direction):
                try:
                    async for raw in source:
                        log(direction, raw)
                        await sink.send(raw)
                except ConnectionClosed:
                    pass
                finally:
                    await sink.close()

            await asyncio.gather(pump(client, upstream, "client"), pump(upstream, client, "server"))

    async with serve(proxy, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        service = live.OpenAILiveLLMService(
            api_key="sent-by-the-proxy",
            base_url=f"ws://127.0.0.1:{port}",
            settings=live.OpenAILiveLLMService.Settings(model=LIVE_MODEL, system_instruction=LIVE_INSTRUCTIONS),
            delegation=live.ResponsesDelegation(
                settings=OpenAIResponsesLLMService.Settings(
                    model=LIVE_BACKEND_MODEL, system_instruction=LIVE_INSTRUCTIONS
                )
            ),
        )
        context = LLMContext(
            messages=[],
            tools=ToolsSchema(
                standard_tools=[
                    FunctionSchema(
                        name=LIVE_TOOL["name"],
                        description=LIVE_TOOL["description"],
                        properties=LIVE_TOOL["parameters"]["properties"],
                        required=LIVE_TOOL["parameters"]["required"],
                    )
                ]
            ),
        )
        aggregators = LLMContextAggregatorPair(context)
        worker = _make_worker(Pipeline([aggregators.user(), service, aggregators.assistant()]))
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        try:
            await worker.queue_frame(frames.LLMContextFrame(context))
            await asyncio.wait_for(started.wait(), 30)
            chunk = int(sample_rate * CHUNK_SECONDS) * 2
            for offset in range(0, len(pcm), chunk):
                await worker.queue_frame(frames.InputAudioRawFrame(pcm[offset : offset + chunk], sample_rate, 1))
                await asyncio.sleep(CHUNK_SECONDS)
            await asyncio.wait_for(replied.wait(), 60)
            # Let the spoken reply's transcript finish before closing.
            while time.monotonic() - last_output[0] < 3:
                await asyncio.sleep(0.25)
            await worker.queue_frame(frames.EndFrame())
            await asyncio.wait_for(running, 30)
        finally:
            if not running.done():
                await worker.cancel()
                await asyncio.wait_for(running, 10)

    kinds = [r["event"]["type"] for r in records]
    for required in ("session.start", "response.item.create", "response.create", "session.close", "session.closed"):
        assert required in kinds, (required, kinds)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def _live_plugin_usage_events():
    # The Pipecat recording was too short for periodic usage. These reports
    # were captured from the same OpenAI /live/sessions endpoint.
    capture = Path(__file__).resolve().parents[1] / "livekit_agents/cassettes/latest/gpt-live-plugin.json"
    return [
        row["message"]
        for row in json.loads(capture.read_text())
        if row["message"]["type"] in ("session.started", "session.usage.updated", "session.closed")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "boundary", ["reset", "reset_without_usage", "partial_close", "reset_billing_failure", "close_billing_failure"]
)
async def test_live_connection_usage(memory_logger, vcr_cassette_dir, boundary, monkeypatch):
    live = pytest.importorskip("pipecat.services.openai.live.llm")
    from websockets.asyncio.server import serve

    Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
    LLMContext = _import("pipecat.processors.aggregators.llm_context.LLMContext")
    WorkerRunner = _import("pipecat.workers.runner.WorkerRunner")
    capture = Path(vcr_cassette_dir) / "test_live_observations.jsonl"
    events = [json.loads(line)["event"] for line in capture.read_text().splitlines()]
    started = next(event for event in events if event["type"] == "session.started")
    closed = next(event for event in events if event["type"] == "session.closed")
    plugin_started, *updates, plugin_closed = _live_plugin_usage_events()
    second_session_id = plugin_started["session"]["id"]
    original_session_id = started["session"]["id"]
    assert second_session_id != original_session_id
    resetting = boundary.startswith("reset")
    attempts = []
    if boundary.endswith("billing_failure"):
        log = logger.SpanImpl.log

        def fail_first_usage_write(span, **fields):
            metrics = fields.get("metrics") or {}
            if span.name == "pipecat.live" and "usage_seconds" in metrics and not attempts:
                attempts.append((span.span_id, metrics))
                raise RuntimeError("Pipecat Live usage write failed")
            return log(span, **fields)

        monkeypatch.setattr(logger.SpanImpl, "log", fail_first_usage_write)
    if boundary == "close_billing_failure":
        closed["usage"] = plugin_closed["usage"]
    elif boundary == "partial_close":
        # Perturb only usage fields in the replay to cover sparse reports and
        # zero/fractional values absent from the WebSocket recordings.
        updates[-1]["usage"] = {"seconds": 30.5, "paused_seconds": 0.25}
        closed["usage"] = {"paused_seconds": 0}
    elif boundary in ("reset_without_usage", "reset_billing_failure"):
        closed.pop("usage")
    started_sessions = asyncio.Queue()
    connections = 0
    trackers = []

    async def replay(websocket):
        nonlocal connections
        connections += 1
        connection = connections
        assert json.loads(await websocket.recv())["type"] == "session.start"
        if connection == 1:
            await websocket.send(json.dumps(started))
            for update in updates:
                await websocket.send(json.dumps(update))
            # A repeated start with the same ID also confirms the service
            # processed both usage reports before the caller resets it.
            await websocket.send(json.dumps(started))
            if resetting:
                await websocket.wait_closed()
                return
        else:
            assert connection == 2
            await websocket.send(json.dumps({**started, "session": {**started["session"], "id": second_session_id}}))
        assert json.loads(await websocket.recv())["type"] == "session.close"
        await websocket.send(json.dumps(closed))

    _instrument()
    async with serve(replay, "127.0.0.1", 0) as server:
        service = live.OpenAILiveLLMService(
            api_key="unused-in-replay",
            base_url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}",
            settings=live.OpenAILiveLLMService.Settings(model=started["session"]["model"]),
        )

        @service.event_handler("on_session_started")
        async def on_session_started(_service, resource):
            started_sessions.put_nowait(resource.id)

        worker = _make_worker(Pipeline([service]))
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        try:
            await worker.queue_frame(_frames().LLMContextFrame(LLMContext(messages=[])))
            for _ in range(2):
                assert await asyncio.wait_for(started_sessions.get(), 10) == original_session_id
            observer = worker._braintrust_pipecat_observer
            trackers.append(observer._session.live)
            if resetting:
                # Invoke the public reset from the caller, outside the worker's context.
                await service.reset_conversation()
                assert await asyncio.wait_for(started_sessions.get(), 10) == second_session_id
                trackers.append(observer._session.live)
            await worker.queue_frame(_frames().EndFrame())
            await asyncio.wait_for(asyncio.shield(running), 15)
        finally:
            if not running.done():
                await worker.cancel()
                await asyncio.wait_for(running, 10)

    writes = [deepcopy(record.get()) for record in memory_logger.logs]
    logs = memory_logger.pop()
    models = _spans_named(logs, "pipecat.live")
    expected = (
        [(original_session_id, {"usage_seconds": 30.5, "usage_standby_seconds": 0})]
        if boundary == "partial_close"
        else [
            (original_session_id, {"usage_seconds": 30}),
            (second_session_id, {"usage_seconds": 12} if boundary == "reset" else {}),
        ]
    )
    if boundary == "close_billing_failure":
        expected = [(original_session_id, {})]
    elif boundary == "reset_billing_failure":
        expected[0] = (original_session_id, {})
    assert len(models) == connections == len(expected)
    if boundary.endswith("billing_failure"):
        expected_seconds = 30 if resetting else plugin_closed["usage"]["seconds"]
        assert attempts == [(models[0]["span_id"], {"usage_seconds": expected_seconds})]
    else:
        assert not attempts
    assert all(not tracker._usage_metrics and tracker.phase.name == "CLOSED" for tracker in trackers)
    session = _single_span(logs, "session")
    for model, (identifier, billed) in zip(models, expected):
        assert model["span_parents"] == [session["span_id"]]
        assert model["metadata"]["contrib.pipecat.live.session_id"] == identifier
        rows = [row for row in writes if row["span_id"] == model["span_id"]]
        ids = [
            row["metadata"]["contrib.pipecat.live.session_id"]
            for row in rows
            if "contrib.pipecat.live.session_id" in row.get("metadata", {})
        ]
        assert ids == [identifier]
        (end,) = [i for i, row in enumerate(rows) if "end" in row.get("metrics", {})]
        usage_writes = [
            (i, {key: value for key, value in row.get("metrics", {}).items() if key.startswith("usage_")})
            for i, row in enumerate(rows)
        ]
        assert [(i, metrics) for i, metrics in usage_writes if metrics] == ([(end - 1, billed)] if billed else [])
    assert [model["metadata"]["contrib.pipecat.live.finalization_confirmed"] for model in models] == (
        [False, True] if resetting else [True]
    )
    if boundary in ("reset_without_usage", "reset_billing_failure"):
        assert "contrib.pipecat.live.usage" not in models[-1]["metadata"]


@pytest.mark.asyncio
@pytest.mark.parametrize("delay", ["response_start", "first_text", "shutdown"])
async def test_live_reset_drains_queued_transcript(memory_logger, vcr_cassette_dir, monkeypatch, delay):
    live = pytest.importorskip("pipecat.services.openai.live.llm")
    from braintrust.integrations.pipecat.tracing.observer import BraintrustPipecatObserver
    from websockets.asyncio.server import serve

    Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
    LLMContext = _import("pipecat.processors.aggregators.llm_context.LLMContext")
    WorkerRunner = _import("pipecat.workers.runner.WorkerRunner")
    frames = _frames()
    capture = Path(vcr_cassette_dir) / "test_live_observations.jsonl"
    events = [json.loads(line)["event"] for line in capture.read_text().splitlines()]
    started = next(event for event in events if event["type"] == "session.started")
    closed = next(event for event in events if event["type"] == "session.closed")
    second, *updates, _ = _live_plugin_usage_events()
    second_started = {**started, "session": {**started["session"], "id": second["session"]["id"]}}
    fragments = [event for event in events if event["type"] == "session.output_transcript.delta"][:4]
    assert len(fragments) == 4

    paused, resume, fragments_pushed, connected = (asyncio.Event() for _ in range(4))
    original = BraintrustPipecatObserver.on_push_frame
    delayed_frame = frames.LLMFullResponseStartFrame if delay == "response_start" else frames.LLMTextFrame

    async def delayed_push(observer, data):
        if isinstance(data.frame, delayed_frame) and isinstance(data.source, live.OpenAILiveLLMService):
            if not paused.is_set():
                if delay == "shutdown":
                    # The native observer will cancel this callback during cleanup.
                    # Consume the in-flight item before holding the queue open.
                    await original(observer, data)
                paused.set()
                await resume.wait()
                if delay == "shutdown":
                    return
        await original(observer, data)

    monkeypatch.setattr(BraintrustPipecatObserver, "on_push_frame", delayed_push)
    connections = 0

    async def replay(websocket):
        nonlocal connections
        connections += 1
        assert json.loads(await websocket.recv())["type"] == "session.start"
        if connections == 1:
            for event in [started, *updates, *fragments]:
                await websocket.send(json.dumps(event))
            await websocket.wait_closed()
        else:
            assert connections == 2
            await websocket.send(json.dumps(second_started))
            assert json.loads(await websocket.recv())["type"] == "session.close"
            await websocket.send(json.dumps(closed))

    _instrument()
    async with serve(replay, "127.0.0.1", 0) as server:
        service = live.OpenAILiveLLMService(
            api_key="unused-in-replay",
            base_url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}",
            settings=live.OpenAILiveLLMService.Settings(model=started["session"]["model"]),
        )

        @service.event_handler("on_after_push_frame")
        async def on_frame(_service, frame):
            if isinstance(frame, frames.LLMTextFrame) and frame.text == fragments[-1]["delta"]:
                fragments_pushed.set()

        @service.event_handler("on_session_started")
        async def on_session_started(_service, resource):
            if resource.id == second_started["session"]["id"]:
                connected.set()

        worker = _make_worker(Pipeline([service]))
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        observer = worker._braintrust_pipecat_observer
        running = asyncio.create_task(runner.run())
        try:
            await worker.queue_frame(frames.LLMContextFrame(LLMContext(messages=[])))
            await asyncio.wait_for(paused.wait(), 10)
            await asyncio.wait_for(fragments_pushed.wait(), 10)
            first = observer._session.live
            await asyncio.wait_for(service.reset_conversation(), 10)
            await asyncio.wait_for(connected.wait(), 10)
            second = observer._session.live
            if delay != "shutdown":
                resume.set()
                await asyncio.wait_for(observer._controller_queue.join(), 10)
            await worker.queue_frame(frames.EndFrame())
            await asyncio.wait_for(asyncio.shield(running), 15)
        finally:
            resume.set()
            if not running.done():
                await worker.cancel()
                await asyncio.wait_for(running, 10)

    assert first.phase.name == second.phase.name == "CLOSED"
    assert not first.turns and not second.turns
    assert not first.outputs and not second.outputs
    assert observer._session is None and observer._controller_queue is None
    logs = memory_logger.pop()
    first_model, second_model = _spans_named(logs, "pipecat.live")
    assert first_model["metadata"]["contrib.pipecat.live.session_id"] == started["session"]["id"]
    assert second_model["metadata"]["contrib.pipecat.live.session_id"] == second_started["session"]["id"]
    assert [model["metrics"]["usage_seconds"] for model in (first_model, second_model)] == [30, 12]
    transcript = [{"role": "assistant", "content": "".join(event["delta"] for event in fragments)}]
    assert (first_model.get("output"), second_model.get("output")) == (transcript, None)
    assert _single_span(logs, "transcript_received")["output"] == transcript
    assert all("end" in row["metrics"] for row in logs)


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["late_transcript", "drop", "cancel", "cancel_callback"])
async def test_live_observations(memory_logger, vcr_cassette_dir, boundary, request):
    live = pytest.importorskip("pipecat.services.openai.live.llm")
    from websockets.asyncio.server import serve
    from websockets.exceptions import ConnectionClosed

    FunctionSchema = _import("pipecat.adapters.llm.schemas.function_schema.FunctionSchema")
    ToolsSchema = _import("pipecat.adapters.llm.schemas.tools_schema.ToolsSchema")
    Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
    LLMContext = _import("pipecat.processors.aggregators.llm_context.LLMContext")
    LLMContextAggregatorPair = _import(
        "pipecat.processors.aggregators.llm_response_universal.LLMContextAggregatorPair"
    )
    OpenAIResponsesLLMService = _import("pipecat.services.openai.responses.llm.OpenAIResponsesLLMService")
    WorkerRunner = _import("pipecat.workers.runner.WorkerRunner")

    # Native WebSocket capture, including the real built-in missing-tool result.
    # Audio payloads are omitted. Only explicit local capture can use the provider.
    capture = Path(vcr_cassette_dir) / "test_live_observations.jsonl"
    if not capture.exists() and _recording(request.config):
        capture.parent.mkdir(parents=True, exist_ok=True)
        await _record_live_capture(capture)
        # Earlier tests leave Pipecat instrumented; drop the recording session's own spans.
        memory_logger.pop()
    _require_fixture(capture)
    recording = [json.loads(line) for line in capture.read_text().splitlines()]
    replay_to_close = boundary in ("late_transcript", "drop")
    if replay_to_close:
        _, *usage_events = _live_plugin_usage_events()
        first_report = next(i for i, row in enumerate(recording) if row["event"]["type"] == "session.started") + 1
        recording[first_report:first_report] = [{"direction": "server", "event": event} for event in usage_events[:-1]]
        closed = next(row["event"] for row in recording if row["event"]["type"] == "session.closed")
        closed["usage"] = usage_events[-1]["usage"]

    config = recording[0]["event"]["session"]
    backend = config["delegation"]["responses"]
    server_events = [r["event"] for r in recording if r["direction"] == "server"]
    transcripts = [
        e for e in server_events if e["type"] in ("session.input_transcript.delta", "session.output_transcript.delta")
    ]
    late = transcripts[-1]
    # Live speech is independent of the backend, so a capture may emit its first
    # output delta before or after the tool call starts.
    first_output = next(e for e in transcripts if e["type"] == "session.output_transcript.delta")
    sent, outgoing = [], []
    ready, callback_cancelled = asyncio.Event(), asyncio.Event()
    replay_errors = []

    async def replay(websocket):
        delayed_transcripts = []
        tool_arguments_started = False
        try:
            for record in recording:
                event = record["event"]
                if record["direction"] == "client":
                    actual = json.loads(await websocket.recv())
                    outgoing.append(actual)
                    assert actual["type"] == event["type"]
                    if actual["type"] == "session.start":
                        assert actual["session"]["instructions"] == event["session"]["instructions"]
                    if actual["type"] == "response.item.create":
                        assert actual["item"] == event["item"]
                    if actual["type"] == "session.close":
                        # Deliver a captured fragment late, while the real
                        # service awaits the server's close acknowledgment.
                        await websocket.send(json.dumps(late))
                        sent.append(late)
                else:
                    if boundary == "drop" and event["type"] == "session.closed":
                        await websocket.close(code=1011)
                        return
                    if event == late:
                        ready.set()
                        continue
                    if (
                        boundary == "cancel"
                        and event["type"] == "session.output_transcript.delta"
                        and not tool_arguments_started
                    ):
                        # Live speech is independent of the backend; captures
                        # can interleave it before the tool call starts. Hold it
                        # so cancellation always lands mid-function-call.
                        delayed_transcripts.append(event)
                        continue
                    if boundary == "cancel_callback" and event["type"] == "session.output_transcript.delta":
                        # Delay the independent speech stream until backend
                        # text has arrived, then cancel inside its public callback.
                        delayed_transcripts.append(event)
                        continue
                    if (
                        boundary == "cancel_callback"
                        and event["type"] == "response.event"
                        and event["event"]["type"] == "response.output_text.done"
                    ):
                        await websocket.send(json.dumps(delayed_transcripts[0]))
                        sent.append(delayed_transcripts[0])
                        await websocket.wait_closed()
                        return
                    await websocket.send(json.dumps(event))
                    sent.append(event)
                    if event["type"] == "response.event" and event["event"]["type"] == (
                        "response.function_call_arguments.delta"
                    ):
                        tool_arguments_started = True
                        if boundary == "cancel":
                            await websocket.send(json.dumps(first_output))
                            sent.append(first_output)
                            await websocket.wait_closed()
                            return
                    if not replay_to_close and event["type"] == "session.output_transcript.delta":
                        await websocket.wait_closed()
                        return
        except ConnectionClosed:
            if replay_to_close:
                raise
        except Exception as exc:
            replay_errors.append(exc)
            ready.set()

    _instrument()
    async with serve(replay, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        service = live.OpenAILiveLLMService(
            api_key="unused-in-replay",
            base_url=f"ws://127.0.0.1:{port}",
            settings=live.OpenAILiveLLMService.Settings(
                model=config["model"], system_instruction=config["instructions"]
            ),
            delegation=live.ResponsesDelegation(
                settings=OpenAIResponsesLLMService.Settings(
                    model=backend["model"], system_instruction=backend["instructions"]
                )
            ),
        )
        context = LLMContext(
            messages=[{"role": "system", "content": "Superseded context instructions."}]
            if boundary == "cancel_callback"
            else [],
            tools=ToolsSchema(
                standard_tools=[
                    FunctionSchema(
                        name=t["name"],
                        description=t["description"],
                        properties=t["parameters"]["properties"],
                        required=t["parameters"]["required"],
                    )
                    for t in backend["tools"]
                ]
            ),
        )

        # Pipecat executes its real missing-tool handler. No replacement tool,
        # provider client, frame processor, or observer stands in for the SDK.
        @service.event_handler("on_after_push_frame")
        async def on_frame(_service, frame):
            if isinstance(frame, _frames().LLMTextFrame) and not replay_to_close:
                ready.set()
                if boundary == "cancel_callback":
                    try:
                        await asyncio.Event().wait()
                    finally:
                        callback_cancelled.set()

        # Live's proposed turn frames also reach the universal user controller.
        # Those callbacks must not create a second, cascade-owned user turn.
        aggregators = LLMContextAggregatorPair(context)
        worker = _make_worker(Pipeline([aggregators.user(), service, aggregators.assistant()]))
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(worker)
        running = asyncio.create_task(runner.run())
        try:
            await worker.queue_frame(_frames().LLMContextFrame(context))
            await asyncio.wait_for(ready.wait(), 10)
            if replay_errors:
                raise replay_errors[0]
            tracker = worker._braintrust_pipecat_observer._session.live
            assert tracker is not None
            if replay_to_close:
                await worker.queue_frame(_frames().EndFrame())
            else:
                await worker.cancel()
            # The native service waits up to 10 seconds for session.closed.
            await asyncio.wait_for(running, 15 if boundary == "drop" else 10)
        finally:
            if not running.done():
                await worker.cancel()
                await asyncio.wait_for(running, 10)
    assert not replay_errors
    # Cleanup releases the tracker's own payload buffers and correlation
    # caches, even if a caller retains the tracker after pipeline shutdown.
    assert not {name: len(value) for name, value in vars(tracker).items() if isinstance(value, (dict, list)) and value}
    if boundary == "cancel_callback":
        assert callback_cancelled.is_set()

    writes = [record.get() for record in memory_logger.logs]
    (start,) = _spans_named(writes, "pipecat.live")
    model_writes = [row for row in writes if row["span_id"] == start["span_id"]]
    usage_reports = [event["usage"] for event in sent if event["type"] in ("session.usage.updated", "session.closed")]
    usage_key = "contrib.pipecat.live.usage"
    assert [
        row["metadata"][usage_key] for row in model_writes if usage_key in row.get("metadata", {})
    ] == usage_reports
    billed_writes = [i for i, row in enumerate(model_writes) if "usage_seconds" in row.get("metrics", {})]
    if replay_to_close:
        assert len(usage_reports) >= 2
        (billed,) = billed_writes
        assert billed == next(i for i, row in enumerate(model_writes) if "end" in row.get("metrics", {})) - 1
        assert model_writes[billed]["metrics"]["usage_seconds"] == usage_reports[-1]["seconds"]
    else:
        assert not billed_writes and not usage_reports

    logs = memory_logger.pop()
    session = _single_span(logs, "session")
    model = _single_span(logs, "pipecat.live")
    assert model["span_attributes"]["type"] == "llm"
    assert model["metadata"]["audio.scope"] == "session"
    assert model["span_parents"] == [session["span_id"]]
    assert model["metadata"]["contrib.pipecat.live.finalization_confirmed"] is (boundary == "late_transcript")
    assert all(row["metrics"].get("end") is not None for row in logs)
    turns = _spans_named(logs, "user_turn") + _spans_named(logs, "agent_turn")
    by_id = {row["span_id"]: row for row in turns}
    received = _spans_named(logs, "transcript_received")
    assert turns and len(turns) == len(received)
    assert not _spans_named(logs, "eou_wait")
    assert all(row["metadata"].get("contrib.pipecat.live.grouping") == "pipecat_transcript_gap" for row in turns)
    for role in ("user", "assistant"):
        kind = "session.input_transcript.delta" if role == "user" else "session.output_transcript.delta"
        observed = "".join(e["delta"] for e in sent if e["type"] == kind)
        assert "".join(r["output"][0]["content"] for r in received if r["output"][0]["role"] == role) == observed
    for row in received:
        turn = by_id[row["metadata"]["turn.id"]]
        assert row["span_parents"] == [turn["span_id"]]
        assert turn["metadata"]["turn.id"] == turn["span_id"]
        assert turn["span_attributes"]["name"] == ("user_turn" if row["output"][0]["role"] == "user" else "agent_turn")
        assert turn["metrics"]["start"] <= row["metrics"]["start"] <= row["metrics"]["end"] <= turn["metrics"]["end"]
        assert "audio.selections" not in row["metadata"]
        assert "audio.selections" not in turn["metadata"]
        assert "turn.reply_to" not in turn["metadata"]
    # Cancellation, or a group opened by late text after native stop, must not
    # be presented as a normally completed framework turn.
    if boundary != "drop":
        assert any(row["metadata"].get("turn.incomplete") for row in turns)
    assert all("turn.id" not in row.get("metadata", {}) for row in logs if row not in turns + received)
    responses = _spans_named(logs, "llm_response")
    assert all(row["span_attributes"]["type"] == "task" and "tokens" not in row["metrics"] for row in responses)
    assert all({"usage_seconds", "usage_standby_seconds"}.isdisjoint(row["metrics"]) for row in [session, *responses])
    assert "tokens" not in model["metrics"]
    assert all(not _link_targets(row, "consumes_tool_result") for row in responses)
    llms = _spans_named(logs, "pipecat.live.backend_response")
    if replay_to_close:
        assert len(responses) == 2
        assert (
            responses[1]["metadata"]["contrib.pipecat.live.previous_response_id"]
            == responses[0]["metadata"]["contrib.pipecat.live.response_id"]
        )
        delegation = next(e for e in server_events if e["type"] == "session.delegation.created")
        assert all(
            row["metadata"]["contrib.pipecat.live.delegation_offset_ms"] == delegation["offset_ms"]
            for row in responses
        )
        tool = _single_span(logs, "lookup_order")
        assert tool["span_parents"] == [responses[0]["span_id"]]
        assert _link_targets(tool, "requested_by")
        assert responses[0]["metrics"]["end"] >= tool["metrics"]["end"]
        assert any(e["type"] == "response.item.create" for e in outgoing)
        completions = [
            e["event"]["response"]
            for e in server_events
            if e["type"] == "response.event" and e["event"]["type"] == "response.completed"
        ]
        assert [r["metrics"]["tokens"] for r in llms] == [r["usage"]["total_tokens"] for r in completions]
        assert [r["metadata"]["model"] for r in llms] == [r["model"] for r in completions]
        assert [r["metadata"]["contrib.pipecat.live.response_usage"] for r in llms] == [
            r["usage"] for r in completions
        ]
        assert all({"usage_seconds", "usage_standby_seconds"}.isdisjoint(row["metrics"]) for row in llms)
        assert [r["metrics"]["prompt_cache_creation_tokens"] for r in llms] == [
            r["usage"]["input_tokens_details"]["cache_write_tokens"] for r in completions
        ]
        completed_items = [
            e["event"]["item"]
            for e in sent
            if e["type"] == "response.event" and e["event"]["type"] == "response.output_item.done"
        ]
        assert [r["output"] for r in llms] == [[item] for item in completed_items]
        final_usage = usage_reports[-1]
        reported_standby = final_usage.get("paused_seconds")
        if reported_standby is None:
            assert "usage_standby_seconds" not in model["metrics"]
        else:
            assert model["metrics"]["usage_standby_seconds"] == reported_standby
        assert "contrib.pipecat.live.usage_seconds" not in model["metadata"]
        assert model["metadata"]["contrib.pipecat.live.usage"] == final_usage
        assert model["metrics"]["usage_seconds"] == final_usage["seconds"]
        assert "usage_seconds" not in model["metadata"]
    else:
        assert "usage_seconds" not in model["metrics"]
        assert responses[-1]["metadata"].get("contrib.pipecat.incomplete")
        assert llms[-1]["metadata"].get("contrib.pipecat.incomplete")
        events = [e["event"] for e in sent if e["type"] == "response.event"]
        item = [e["item"] for e in events if e["type"] == "response.output_item.added"][-1]
        assert not any(e["type"] == "response.output_item.done" and e["item"]["id"] == item["id"] for e in events)
        if boundary == "cancel":
            arguments = "".join(e["delta"] for e in events if e["type"] == "response.function_call_arguments.delta")
            assert arguments
            expected = {**item, "arguments": arguments}
        else:
            part = next(e["part"] for e in events if e["type"] == "response.content_part.added")
            text = "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
            assert text
            expected = {**item, "content": [{**part, "text": text}]}
        assert llms[-1]["output"] == responses[-1]["output"] == [expected]
    started = next(e for e in server_events if e["type"] == "session.started")
    assert model["metadata"]["model"] == started["session"]["model"]
    assert model["metadata"]["provider"] == "openai"
    assert all(row["metadata"]["contrib.pipecat.live.session_id"] == started["session"]["id"] for row in llms)
    assert [message for message in model["input"] if message.get("role") == "system"] == [
        {"role": "system", "content": started["session"]["instructions"]}
    ]
    by_id = {row["span_id"]: row for row in logs}
    for row in logs:
        for parent_id in row.get("span_parents") or []:
            parent = by_id[parent_id]
            parent_start = parent["metrics"]["start"]
            if parent_id == session["span_id"]:
                # The session uses time.time(); recorder-derived child times
                # can round the same Windows clock tick one float apart.
                parent_start = math.nextafter(parent_start, -math.inf)
            assert parent_start <= row["metrics"]["start"], row["span_attributes"]["name"]
            assert row["metrics"]["end"] <= parent["metrics"]["end"], row["span_attributes"]["name"]


@pytest.mark.vcr(cassette_name="test_voice_session_traces_turns_speech_recognition_generation_and_playback")
@pytest.mark.asyncio
@pytest.mark.parametrize("capture", [False, True])
async def test_live_traces_only_startup_text_pipecat_sent(
    memory_logger, attachment_uploads, vcr_cassette_dir, capture
):
    """Context media and unsent messages stay out of the trace, at startup and after a reset."""
    live = pytest.importorskip("pipecat.services.openai.live.llm")
    from websockets.asyncio.server import serve

    llm_context = importlib.import_module("pipecat.processors.aggregators.llm_context")
    LLMContextAggregatorPair = _import(
        "pipecat.processors.aggregators.llm_response_universal.LLMContextAggregatorPair"
    )
    recording = Path(vcr_cassette_dir) / "test_live_observations.jsonl"
    events = {(event := json.loads(line)["event"])["type"]: event for line in recording.read_text().splitlines()}
    started, closed = events["session.started"], events["session.closed"]
    sent = []

    async def replay(websocket):
        sent.append(json.loads(await websocket.recv())["session"])
        # The reset opens a second session with its own ID.
        session = {**started["session"], "id": f"{started['session']['id']}-{len(sent)}"}
        await websocket.send(json.dumps({**started, "session": session}))
        async for message in websocket:
            if json.loads(message)["type"] == "session.close":
                await websocket.send(json.dumps(closed))

    _instrument(capture_audio_attachments=capture)
    frames = _frames()
    image = base64.b64encode(b"synthetic image").decode()
    lookup = {"id": "call_1", "type": "function", "function": {"name": "lookup_order", "arguments": "{}"}}
    context = llm_context.LLMContext(
        messages=[
            # Pipecat drops this before it looks for a leading system message.
            llm_context.LLMSpecificMessage(llm="openai-live", message={"text": "Unsent provider message"}),
            {"role": "system", "content": "Unsent superseded instructions"},
            {"role": "assistant", "content": "How can I help?"},
            {"role": "system", "content": "Be brief."},
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}}],
            },
            {"role": "assistant", "content": "Unsent tool request", "tool_calls": [lookup]},
            {"role": "tool", "tool_call_id": "call_1", "content": "Unsent tool result"},
            {"role": "function", "content": "Unsent role"},
            {"content": "Unsent message without a role"},
        ]
    )
    media = {"image": image}

    async def add_audio(name, sample, text):
        pcm = sample * INPUT_RATE
        await context.add_audio_frames_message(audio_frames=[frames.InputAudioRawFrame(pcm, INPUT_RATE, 1)], text=text)
        media[name] = context.get_messages()[-1]["content"][1]["input_audio"]["data"]
        return pcm

    starting, caller_spoke, restarted = asyncio.Event(), asyncio.Event(), asyncio.Event()
    turn_started, replied, send_returned = asyncio.Event(), asyncio.Event(), asyncio.Event()
    async with serve(replay, "127.0.0.1", 0) as server:
        service = live.OpenAILiveLLMService(
            api_key="unused-in-replay",
            base_url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}",
            settings=live.OpenAILiveLLMService.Settings(
                model=started["session"]["model"], system_instruction="Configured instructions."
            ),
        )

        @service.event_handler("on_before_process_frame")
        async def on_frame(_service, frame):
            if isinstance(frame, frames.StartFrame):
                # The pipeline is still starting when the caller first speaks.
                starting.set()
                await caller_spoke.wait()

        @service.event_handler("on_session_started")
        async def on_started(_service, resource):
            replied.set()
            await send_returned.wait()
            if resource.id.endswith("-2"):
                restarted.set()
                return
            replied.clear()
            send_returned.clear()
            await add_audio("reset audio", b"\x03\x04", "Restored question")
            # Pipecat sends a trailing developer message separately, to open the call.
            context.add_message({"role": "developer", "content": "Greet the caller."})
            await service.reset_conversation()

        ws_send = service._ws_send

        async def slow_send(message):
            await ws_send(message)
            if message["type"] == "session.start":
                # The server can reply, and the application can edit its context,
                # before a congested send returns.
                context.add_message({"role": "user", "content": "Unsent late message"})
                await replied.wait()
                context.set_messages(context.get_messages()[:-1])
                send_returned.set()

        service._ws_send = slow_send
        user = LLMContextAggregatorPair(context).user()

        @user.event_handler("on_user_turn_started")
        async def on_turn_started(*_args):
            turn_started.set()

        worker = _make_worker(_import("pipecat.pipeline.pipeline.Pipeline")([user, service]))
        async with _running(worker):
            await asyncio.wait_for(starting.wait(), 10)
            pcm = await add_audio("startup audio", b"\x01\x02", "Startup question")
            media["microphone audio"] = base64.b64encode(pcm).decode()
            await user.queue_frame(frames.VADUserStartedSpeakingFrame())
            await asyncio.wait_for(turn_started.wait(), 10)
            await user.push_frame(frames.InputAudioRawFrame(pcm, INPUT_RATE, 1))
            await user.push_frame(frames.LLMContextFrame(context))
            # The observer must see all of this before the service starts.
            await asyncio.wait_for(worker._braintrust_pipecat_observer._controller_queue.join(), 10)
            caller_spoke.set()
            await asyncio.wait_for(restarted.wait(), 10)

    # Search unmerged rows: a later update must not hide what an earlier one exposed.
    rows = [json.dumps(row.get(), default=str) for row in memory_logger.logs]
    exposed = [name for name, data in media.items() if any(data in row for row in rows)]
    exposed += [text for text in ("Unsent", "input_audio", "image_url") if any(text in row for row in rows)]
    # An attachment hides its audio from a text search. The recorder uploads its
    # own files, so any attachment left in a row came from the context.
    memory_logger.flush()
    exposed += [f"{item.reference['content_type']} attachment" for item in memory_logger.upload_attempts]
    assert exposed == []

    received = [
        [
            {"role": "system", "content": session["instructions"]},
            *({"role": item["role"], "content": item["content"][0]["text"]} for item in session["input"]),
        ]
        for session in sent
    ]
    startup = [
        {"role": "system", "content": "Configured instructions."},
        {"role": "assistant", "content": "How can I help?"},
        {"role": "developer", "content": "Be brief."},
        {"role": "user", "content": "Startup question"},
    ]
    assert received == [startup, [*startup, {"role": "user", "content": "Restored question"}]]
    logs = memory_logger.pop()
    live_inputs = [row["input"] for row in _spans_named(logs, "pipecat.live")]
    assert live_inputs[-1] == [*received[1], {"role": "developer", "content": "Greet the caller."}]
    recordings = (_single_span(logs, "session").get("input") or {}).get("audio", {})
    assert [item["type"] for item in recordings.values()] == (["braintrust_attachment"] if capture else [])
    _assert_all_ended(logs)


_RECORD_FLAG = "BRAINTRUST_TEST_PIPECAT_RECORD"


def _recording(config):
    return (
        os.environ.get(_RECORD_FLAG) == "1"
        and config.getoption("--vcr-record") in {"once", "all"}
        and "CI" not in os.environ
        and "GITHUB_ACTIONS" not in os.environ
    )


def _require_fixture(path):
    if not path.is_file():
        raise AssertionError(f"Missing Pipecat recording: {path.name}")


def _replay_environment(monkeypatch):
    monkeypatch.delenv(_RECORD_FLAG, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("BRAINTRUST_API_KEY", "test")
    monkeypatch.setenv("BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS", "false")
    monkeypatch.setenv("BRAINTRUST_CAPTURE_USER_AUDIO_ATTACHMENTS", "false")


def _client_event(event):
    # Match what the worker sent, excluding randomly generated event IDs.
    import hashlib

    event.pop("event_id", None)
    if "audio" in event:
        event["sha256"] = hashlib.sha256(base64.b64decode(event.pop("audio"))).hexdigest()
    if "item" in event:
        event["item"].pop("id", None)
    return event


@asynccontextmanager
async def _realtime_socket(path, record, interrupted, barge):
    from websockets.asyncio.client import connect
    from websockets.asyncio.server import serve

    events = [] if record else [json.loads(line) for line in path.read_text().splitlines()]
    ready = asyncio.Event()
    consumed = asyncio.Event()
    failures = []

    async def emit(ws, event):
        await ws.send(json.dumps(event))
        if event["type"] == "session.updated":
            ready.set()

    async def proxy(ws):
        async with connect(
            "wss://api.openai.com/v1/realtime?model=gpt-realtime",
            additional_headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]},
        ) as remote:

            async def send():
                async for message in ws:
                    events.append({"client": _client_event(json.loads(message))})
                    await remote.send(message)
                await remote.close()

            async def receive():
                async for message in remote:
                    event = json.loads(message)
                    assert event["type"] != "error", event.get("error", {}).get("code")
                    if "session" in event:
                        event["session"].pop("client_secret", None)
                    events.append({"server": event})
                    await emit(ws, event)

            await asyncio.gather(send(), receive())

    async def handle(ws):
        try:
            if record:
                await proxy(ws)
            else:
                for step in events:
                    if "server" in step:
                        await emit(ws, step["server"])
                        if interrupted is not None and step["server"]["type"] == "input_audio_buffer.speech_started":
                            # A burst of loopback messages can overtake the local controller.
                            await asyncio.wait_for(interrupted.wait(), 5)
                            first = next(
                                (
                                    step["server"]
                                    for step in events
                                    if step.get("server", {}).get("type") == "response.output_audio.delta"
                                ),
                                None,
                            )
                            if barge and first is not None:
                                # Mutate only the local playback boundary. The service
                                # now truncates the already generated first message.
                                truncate = json.loads(await asyncio.wait_for(ws.recv(), 5))
                                assert truncate["type"] == "conversation.item.truncate"
                                assert truncate["item_id"] == first["item_id"]
                                assert truncate["content_index"] == first["content_index"]
                    else:
                        if _client_event(json.loads(await ws.recv())) != step["client"]:
                            raise AssertionError("Mismatched Pipecat Realtime client event")
                async for message in ws:
                    raise AssertionError(f"Unexpected client event: {json.loads(message)['type']}")
            consumed.set()
        except Exception as exc:
            failures.append(exc)

    async with serve(handle, "127.0.0.1", 0) as server:
        url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        try:
            yield url, ready, events
        finally:
            if failures:
                raise failures[0]
    assert consumed.is_set() and events and not failures
    if record:
        path.write_text("".join(json.dumps(step) + "\n" for step in events))


async def _realtime_conversation(
    mode, url, configured, interrupted, barge, *, delay=False, aggregators=False, text_processors=()
):
    from websockets.asyncio.client import connect

    frames = _frames()
    Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
    Params = _import("pipecat.pipeline.worker.PipelineParams")
    Context = _import("pipecat.processors.aggregators.llm_context.LLMContext")
    universal = "pipecat.processors.aggregators.llm_response_universal"
    Pair = _import(f"{universal}.LLMContextAggregatorPair")
    UserParams = _import(f"{universal}.LLMUserAggregatorParams")
    External = _import("pipecat.turns.user_turn_strategies.ExternalUserTurnStrategies")
    Service = _import("pipecat.services.openai.realtime.llm.OpenAIRealtimeLLMService")
    events = importlib.import_module("pipecat.services.openai.realtime.events")
    Transport = _import("pipecat.transports.websocket.server.WebsocketServerTransport")
    TransportParams = _import("pipecat.transports.websocket.server.WebsocketServerParams")
    serializer = _import("pipecat.serializers.protobuf.ProtobufFrameSerializer")()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    transport = Transport(
        host="127.0.0.1",
        port=port,
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=24000,
            audio_out_sample_rate=24000,
            serializer=serializer,
        ),
    )
    tools = []
    instruction = "Reply in English with exactly these two sentences: Hello there. Have a nice day."
    if mode == "audio":
        instruction = "For order questions call lookup_order once. After its result say only: Friday. For greetings or tests say only: Hello."
        tools = [
            {
                "type": "function",
                "name": "lookup_order",
                "description": "Look up my order.",
                "parameters": {"type": "object", "properties": {}},
            }
        ]
    properties = events.SessionProperties(
        output_modalities=[mode],
        tools=tools,
        instructions=instruction,
        audio=events.AudioConfiguration(
            input=events.AudioInput(
                transcription=events.InputAudioTranscription(model="whisper-1"),
                turn_detection=events.TurnDetection(),
            )
        ),
    )
    service = Service(
        api_key="test", base_url=url, settings=Service.Settings(model="gpt-realtime", session_properties=properties)
    )
    assert urlsplit(service.base_url).hostname == "127.0.0.1"
    context = Context(messages=[{"role": "user", "content": "Please call lookup_order now to check my order."}])
    pair = Pair(context, user_params=UserParams(user_turn_strategies=External()))
    aggregators = aggregators or mode == "audio"
    processors = [transport.input(), *([pair.user()] if aggregators else []), service]
    if mode == "text":
        processors.extend([*text_processors, _openai_tts()])
    worker = _make_worker(
        Pipeline([*processors, transport.output(), *([pair.assistant()] if aggregators else [])]),
        params=Params(
            audio_in_sample_rate=24000, audio_out_sample_rate=24000, enable_metrics=True, enable_usage_metrics=True
        ),
    )
    if delay:
        observer = worker._braintrust_pipecat_observer
        original = observer.on_push_frame
        release, observed = asyncio.Event(), asyncio.Event()

        async def delayed_push(data):
            if isinstance(data.frame, frames.InterruptionFrame):
                await asyncio.wait_for(release.wait(), 5)
            await original(data)
            if isinstance(data.frame, frames.InterruptionFrame):
                observed.set()

        observer.on_push_frame = delayed_push

        @service.event_handler("on_before_push_frame")
        async def release_after_creation(_service, frame):
            if interrupted.is_set() and isinstance(frame, frames.LLMFullResponseStartFrame):
                release.set()
                await asyncio.wait_for(observed.wait(), 5)

    ready, audible, user_started = asyncio.Event(), asyncio.Event(), asyncio.Event()
    stopped = asyncio.Queue()
    accepted = bytearray()
    playback_contexts = set()

    @transport.event_handler("on_websocket_ready")
    async def on_ready(*_args):
        ready.set()

    @transport.output().event_handler("on_after_push_frame")
    async def on_accepted(_transport, frame):
        if isinstance(frame, frames.OutputAudioRawFrame):
            accepted.extend(frame.audio)
            audible.set()
        if isinstance(frame, (frames.OutputAudioRawFrame, frames.TTSTextFrame)) and audible.is_set():
            if context_id := getattr(frame, "context_id", None):
                playback_contexts.add(context_id)

    @pair.user().event_handler("on_user_turn_started")
    async def on_user_started(*_args):
        user_started.set()

    worker.set_reached_downstream_filter((frames.BotStoppedSpeakingFrame, frames.InterruptionFrame))

    @worker.event_handler("on_frame_reached_downstream")
    async def on_stopped(_worker, frame):
        if isinstance(frame, frames.BotStoppedSpeakingFrame):
            stopped.put_nowait(len(accepted))
        elif interrupted is not None:
            if aggregators:
                # The server hears the caller out before it replies. The replay
                # must not finish the speech before Pipecat starts its turn.
                await user_started.wait()
            interrupted.set()

    import numpy as np

    with wave.open(str(SPEECH)) as source:
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
        pcm = (
            np.interp(np.arange(len(samples) * 3 // 2) * 2 / 3, np.arange(len(samples)), samples)
            .astype("<i2")
            .tobytes()
        )
    played = bytearray()
    cut = None
    async with _running(worker):
        await asyncio.wait_for(asyncio.gather(ready.wait(), configured.wait()), 15)
        async with connect(f"ws://127.0.0.1:{port}") as client:

            async def receive():
                async for message in client:
                    for frame in _as_list(await serializer.deserialize(message)):
                        if isinstance(frame, frames.InputAudioRawFrame):
                            played.extend(frame.audio)

            reader = asyncio.create_task(receive())
            try:
                if aggregators:
                    await worker.queue_frame(frames.LLMContextFrame(context))
                    if barge:
                        await asyncio.wait_for(audible.wait(), 20)
                    else:
                        await asyncio.wait_for(stopped.get(), 20)
                audio = frames.OutputAudioRawFrame(pcm + bytes(48000), 24000, 1)
                for message in _as_list(await serializer.serialize(audio)):
                    await client.send(message)
                if barge:
                    cut = await asyncio.wait_for(stopped.get(), 20)
                await asyncio.wait_for(stopped.get(), 20)
            finally:
                await client.close()
                await reader
    if delay:
        assert observed.is_set() and release.is_set()
    packet = transport.output().audio_chunk_size
    if cut is not None and len(played) > len(accepted):
        # 1.3 can cancel write_audio_frame after the socket send and before
        # the downstream push. Only that in-flight packet may differ.
        assert played[:cut] + played[cut + packet :] == accepted
    else:
        assert played == accepted
    return accepted, packet, playback_contexts


async def _run_realtime(mode, directory, provider, *, record=False):
    import vcr
    from braintrust.conftest import get_vcr_config

    fallback = mode == "fallback"
    if fallback:
        from braintrust.integrations.pipecat.patchers import OpenAIRealtimePatcher

        mode = "audio"
        # This test runs in a fresh subprocess. Simulate an incompatible private receive hook.
        OpenAIRealtimePatcher.applies = classmethod(lambda cls, *args, **kwargs: False)
    path = directory / f"test_realtime_{mode}.jsonl"
    speech = directory / "test_realtime_text.yaml"
    if record:
        assert os.environ.get(_RECORD_FLAG) == "1" and "CI" not in os.environ and "GITHUB_ACTIONS" not in os.environ
    else:
        _require_fixture(path)
        if mode == "text":
            _require_fixture(speech)
    config = get_vcr_config()
    config.update(record_mode="once" if record and mode == "text" else "none", match_on=["method", "uri", "body"])

    def scrub(request):
        assert request.uri == "https://api.openai.com/v1/audio/speech"
        request.headers = {"content-type": "application/json"}
        return request

    def scrub_speech_response(response):
        response["headers"] = {k: v for k, v in response["headers"].items() if k.lower() == "content-type"}
        return response

    config["before_record_request"] = scrub
    config["before_record_response"] = scrub_speech_response
    capture = provider and mode == "audio"
    if capture:
        # Reuse only the login and session upload interactions from the voice test.
        speech = directory / "test_voice_session_traces_turns_speech_recognition_generation_and_playback.yaml"
        _require_fixture(speech)
        config = get_vcr_config()
        config.update(
            record_mode="none",
            before_record_request=functools.partial(_scrub_recording_upload, sanitize=config["before_record_request"]),
        )
    if provider:
        from braintrust.integrations.openai import setup_openai

        assert setup_openai(project_name=PROJECT)
    from braintrust.audio import AudioEncoding, AudioRecordingOptions

    _instrument(
        capture_user_audio_attachments=False,
        capture_agent_audio_attachments=capture,
        audio_recording_options=AudioRecordingOptions(encoding=AudioEncoding(codec="pcm", container="wav")),
    )
    interrupted = asyncio.Event() if mode == "audio" else None
    barge = mode == "audio" and not provider and not record
    with logger._internal_with_memory_background_logger() as memory:
        with vcr.VCR(**config).use_cassette(
            str(speech if mode == "text" or capture else path.with_suffix(".yaml"))
        ) as cassette:
            if capture:
                logger.login(api_key="test")
            async with _realtime_socket(path, record, interrupted, barge) as (url, configured, events):
                played, packet, playback_contexts = await _realtime_conversation(
                    mode, url, configured, interrupted, barge, delay=capture
                )
            if not record:
                if capture:
                    assert cassette.play_count == 4
                else:
                    assert cassette.all_played
            requests = [json.loads(request.body) for request in cassette.requests] if mode == "text" else []
        logs = memory.pop()
    assert played
    _assert_all_ended(logs)
    _assert_no_errors(logs)
    assert _single_span(logs, "session")["metadata"]["audio.schema.version"] == "3.2.0"
    speech_span = _single_span(logs, "user_speech")
    receipts = _spans_named(logs, "transcript_received")
    (user,) = [row for row in receipts if row["output"][0]["role"] == "user"]
    if not fallback:
        assert _link_targets(user, "transcribes") == [speech_span["span_id"]]
    assert user["span_parents"] == [_single_span(logs, "session")["span_id"]]
    assert "audio.selections" not in speech_span["metadata"]
    if mode == "audio":
        assert speech_span["metadata"]["turn.id"] == _single_span(logs, "user_turn")["span_id"]
    else:
        assert not _spans_named(logs, "user_turn") and not _spans_named(logs, "agent_turn")
    assert len(_spans_named(logs, "agent_speech")) == (2 if mode == "audio" else 1)
    assert not _spans_named(logs, "stt")
    done = [step["server"]["response"] for step in events if step.get("server", {}).get("type") == "response.done"]
    (instructions,) = {
        step["server"]["session"]["instructions"]
        for step in events
        if step.get("server", {}).get("type") == "session.updated"
    }
    models = _spans_named(logs, "pipecat.llm_response")
    tasks = _spans_named(logs, "llm_response")
    if mode == "audio":
        assistant = [r for r in receipts if r["output"][0]["role"] == "assistant"]
        assert [r["output"][0]["content"] for r in assistant] == [
            r["output"][0]["content"][0]["transcript"] for r in done if r["output"][0]["type"] == "message"
        ]
        # Replayed events can share one tick of a coarse clock, such as Windows'.
        assert all(r["metrics"]["start"] <= r["metrics"]["end"] for r in assistant)
        if fallback:
            assert not models and not tasks and not _spans_named(logs, "tts")
            return
        if capture:
            assert "contrib.pipecat.interrupted" not in tasks[-1]["metadata"]
            assert not _spans_named(logs, "agent_turn")[-1]["metadata"]["turn.incomplete"]
    assert len(models) == len(tasks) == len(done)
    for model, task, response in zip(models, tasks, done):
        assert model["span_parents"] == [task["span_id"]]
        assert model["metadata"]["contrib.pipecat.response_id"] == response["id"]
        assert model["metadata"]["contrib.pipecat.usage"] == response["usage"]
        assert model["metrics"]["tokens"] == response["usage"]["total_tokens"]
        assert model["metrics"]["time_to_first_token"] >= 0
        message = model["output"][0]["message"]
        assert model["output"][0]["finish_reason"] == ("tool_calls" if message.get("tool_calls") else "stop")
        assert model["metadata"]["tool_choice"] == "auto"
        assert model["metadata"]["provider"] == "openai" and model["metadata"]["model"].startswith("gpt-realtime")
        assert model["context"]["span_origin"]["instrumentation"]["name"] == "pipecat-auto"
        assert model["input"] == task["input"]
        if capture and response["output"][0]["type"] == "message":
            text, file = message["content"]
            assert text["text"] == task["output"][0]["content"]
            assert file["file"]["byte_size"] - 44 == sum(
                len(base64.b64decode(evt["delta"]))
                for step in events
                if (evt := step.get("server", {})).get("type") == "response.output_audio.delta"
                and evt["response_id"] == response["id"]
            )
        else:
            assert message == task["output"][0]
    if mode == "text":
        tts = _single_span(logs, "tts")
        assert len(requests) == 2
        assert tts["input"]["text"] == "".join(req["input"] for req in requests)
        assert all(req["model"] == "tts-1" and req["voice"] == "alloy" for req in requests)
        assert abs(sum(len(response["body"]["string"]) for response in cassette.responses) - len(played)) < packet
        assert _link_targets(tts, "generated_by") == [tasks[-1]["span_id"]]
        speech = _single_span(logs, "agent_speech")
        expected = [tts["span_id"]] if tts["metadata"]["contrib.pipecat.context_id"] in playback_contexts else []
        assert _link_targets(speech, "generated_by") == expected
        assert "output" not in speech
        calls = _spans_named(logs, "Speech")
        assert len(calls) == (len(requests) if provider else 0)
        assert all(call["span_parents"] == [tts["span_id"]] for call in calls)
    else:
        tool = _single_span(logs, "lookup_order")
        assert _link_targets(tool, "requested_by") == [tasks[0]["span_id"]]
        assert _link_targets(tasks[1], "consumes_tool_result") == [tool["span_id"]]
        assert tasks[0]["output"][0]["tool_calls"][0]["id"] == tool["metadata"]["gen_ai.tool.call.id"]
        # Each call keeps the text and tool history before it. The caller's
        # speech reached the model as audio, so its late transcript is absent.
        call = done[0]["output"][0]
        (result,) = [
            step["server"]["item"]["output"]
            for step in events
            if step.get("server", {}).get("type") == "conversation.item.added"
            and step["server"]["item"]["type"] == "function_call_output"
        ]
        history = [
            {"role": "system", "content": instructions},
            {"role": "user", "content": "Please call lookup_order now to check my order."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call["call_id"],
                        "type": "function",
                        "function": {"name": "lookup_order", "arguments": call["arguments"]},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": call["call_id"], "content": result},
            {"role": "assistant", "content": "Friday."},
        ]
        assert [task["input"] for task in tasks] == [history[:2], history[:4], history]
        # Later inputs repeat the result, but only the first call to take it in links it.
        assert not _link_targets(tasks[2], "consumes_tool_result")
        generated = b"".join(
            base64.b64decode(evt["delta"])
            for step in events
            if (evt := step.get("server", {})).get("type") == "response.output_audio.delta"
        )
        playback = _spans_named(logs, "agent_speech")
        if barge:
            assert playback[0]["metadata"]["contrib.pipecat.interrupted"]
            assert len(played) < len(generated)
        else:
            # The transport rechunks PCM and may pad or drop a final partial packet.
            assert abs(len(played) - len(generated)) < len(playback) * packet
        assert len(receipts) == 3
        agent_turns = _spans_named(logs, "agent_turn")
        # A barge-in after generation cuts short only the reply it interrupted.
        assert [turn["metadata"]["turn.incomplete"] for turn in agent_turns] == [barge, False]
        assert all("contrib.pipecat.incomplete" not in task["metadata"] for task in tasks)
        assert "turn.id" not in tasks[0]["metadata"]
        assert all(task["span_parents"] == [task["metadata"]["turn.id"]] for task in tasks[1:])
        assert not any("output" in span for span in _spans_named(logs, "agent_speech"))
        assert not _spans_named(logs, "tts")
    assert not _spans_named(logs, "pipecat.tts")


@pytest.mark.parametrize(
    "provider,mode", [(False, "audio"), (False, "text"), (True, "audio"), (True, "text"), (False, "fallback")]
)
def test_realtime(request, monkeypatch, vcr_cassette_dir, mode, provider):
    directory = Path(vcr_cassette_dir)
    if (
        mode != "fallback"
        and _recording(request.config)
        and not provider
        and not (directory / f"test_realtime_{mode}.jsonl").exists()
    ):
        asyncio.run(_run_realtime(mode, directory, provider, record=True))
        return
    _replay_environment(monkeypatch)
    monkeypatch.setenv("BRAINTRUST_TEST_PIPECAT_REALTIME", mode)
    monkeypatch.setenv("BRAINTRUST_TEST_PIPECAT_OPENAI", str(int(provider)))
    verify_autoinstrument_script("test_auto_pipecat.py", timeout=50)


def _delay_realtime_speech_stop(monkeypatch):
    from braintrust.integrations.pipecat.tracing.observer import BraintrustPipecatObserver, _ControllerObservation

    original = BraintrustPipecatObserver.on_process_frame
    delayed = asyncio.Event()

    def speech_stop(action):
        return "user_speech" in action.__qualname__ and not inspect.getclosurevars(action).nonlocals["start"]

    async def lagging(observer, data):
        # Delay only speech stops; the socket delivers the transcript meanwhile.
        if isinstance(data, _ControllerObservation) and speech_stop(data.action):
            delayed.set()
            await asyncio.sleep(0.05)
        await original(observer, data)

    monkeypatch.setattr(BraintrustPipecatObserver, "on_process_frame", lagging)
    return delayed


@pytest.mark.asyncio
async def test_realtime_replay_fails_closed(monkeypatch, tmp_path, vcr_cassette_dir):
    from websockets.asyncio.client import connect

    _replay_environment(monkeypatch)
    monkeypatch.setenv("BRAINTRUST_TEST_PACKAGE_VERSION", str(tmp_path))
    monkeypatch.setenv("BRAINTRUST_TEST_PIPECAT_REALTIME", "text")
    monkeypatch.setenv("BRAINTRUST_TEST_PIPECAT_OPENAI", "0")
    path = Path(vcr_cassette_dir) / "test_realtime_text.jsonl"
    with pytest.raises(AssertionError, match="Missing Pipecat recording: test_realtime_text.jsonl"):
        verify_autoinstrument_script("test_auto_pipecat.py")
    (tmp_path / path.name).write_bytes(path.read_bytes())
    with pytest.raises(AssertionError, match="Missing Pipecat recording: test_realtime_text.yaml"):
        await _run_realtime("text", tmp_path, False)

    # Replay a real operation out of order, without connecting to OpenAI.
    with pytest.raises(AssertionError, match="Mismatched Pipecat Realtime client event"):
        async with _realtime_socket(path, False, None, False) as (url, _, events):
            async with connect(url) as ws:
                await ws.send(json.dumps([step["client"] for step in events if "client" in step][1]))
                await asyncio.wait_for(ws.wait_closed(), 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("reused", [False, True])
async def test_realtime_ambiguous_response_and_reused_tool_id(memory_logger, vcr_cassette_dir, caplog, reused):
    """Omit a recorded terminal ID and reuse a tool ID across a real reconnect."""
    from websockets.asyncio.server import serve

    path = Path(vcr_cassette_dir) / "test_realtime_audio.jsonl"
    events = [step["server"] for line in path.read_text().splitlines() if "server" in (step := json.loads(line))]
    created = [event for event in events if event["type"] == "response.created"]
    terminal = [event for event in events if event["type"] == "response.done"][-1]
    terminal["response"]["id"] = ""  # Pipecat 1.3 requires a string.
    call = next(event for event in events if event["type"] == "response.function_call_arguments.done")
    updated = next(event for event in events if event["type"] == "session.updated")
    received, reconnected, forwarded = asyncio.Event(), asyncio.Event(), asyncio.Event()
    submissions = []

    async def replay(ws):
        await ws.send(json.dumps(events[0]))
        assert json.loads(await ws.recv())["type"] == "session.update"
        await ws.send(json.dumps(updated))
        if received.is_set():
            reconnected.set()
            async for message in ws:
                event = json.loads(message)
                if event["type"] == "conversation.item.create":
                    submissions.append(event["item"])
        else:
            while json.loads(await ws.recv())["type"] != "response.create":
                pass
            for event in [*created[:2], terminal]:
                await ws.send(json.dumps(event))
        await ws.wait_closed()

    _instrument(capture_audio_attachments=False)
    # Manual wrapping after setup must not observe each service push twice.
    wrap_pipeline_worker(_import("pipecat.pipeline.worker.PipelineWorker"))
    Service = _import("pipecat.services.openai.realtime.llm.OpenAIRealtimeLLMService")
    Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
    frames = _frames()
    async with serve(replay, "127.0.0.1", 0) as server:
        service = Service(api_key="test", base_url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        worker = _make_worker(Pipeline([service]))
        worker.set_reached_downstream_filter(
            (frames.LLMFullResponseEndFrame, frames.FunctionCallResultFrame, frames.FunctionCallCancelFrame)
        )
        secret = "secret-exception-message"
        independent = None
        queued = None

        async def forward(frame):
            nonlocal queued
            queued = frame
            forwarded.clear()
            await worker.queue_frame(frame)
            await asyncio.wait_for(forwarded.wait(), 5)

        @worker.event_handler("on_frame_reached_downstream")
        async def on_response_end(_worker, frame):
            if frame is queued:
                forwarded.set()
            elif isinstance(frame, frames.LLMFullResponseEndFrame):
                received.set()

        async def broadcast(frame, arguments, **kwargs):
            await service.broadcast_frame(
                frame, function_name=call["name"], tool_call_id=call["call_id"], arguments=arguments, **kwargs
            )

        first, second = json.loads(call["arguments"]), json.loads(call["arguments"])
        async with _running(worker):
            await worker.queue_frame(frames.LLMContextFrame(_private_words_context()))
            await asyncio.wait_for(received.wait(), 5)
            await broadcast(frames.FunctionCallInProgressFrame, first)
            await service.reset_conversation()
            await asyncio.wait_for(reconnected.wait(), 5)
            if reused:
                await broadcast(frames.FunctionCallInProgressFrame, second)
                # Equal arguments do not identify an execution. There are still just two calls.
                await forward(frames.FunctionCallResultFrame(call["name"], call["call_id"], dict(first), "unassigned"))
                await broadcast(frames.FunctionCallResultFrame, first, result="first")
                await broadcast(frames.FunctionCallResultFrame, dict(second), result="second")
            else:
                await forward(frames.FunctionCallResultFrame(call["name"], call["call_id"], first, "first"))
                await broadcast(frames.FunctionCallInProgressFrame, second)
                await forward(frames.FunctionCallCancelFrame(call["name"], call["call_id"]))
            await broadcast(frames.FunctionCallInProgressFrame, second)
            if "error" in inspect.signature(frames.FunctionCallResultFrame).parameters:
                independent = frames.FunctionCallResultFrame(
                    "independent_tool", "safe-id", {}, "placeholder", error=secret
                )
                await forward(independent)
                assert independent.error == secret

    logs = memory_logger.pop()
    if independent is not None:
        assert secret not in repr(logs)
        assert not any(
            secret in r.getMessage() or r.exc_info for r in caplog.records if r.name.startswith("braintrust")
        )
        assert _single_span(logs, "independent_tool")["error"]
    evidence = _single_span(logs, "session")["metadata"].get("contrib.pipecat.unassigned_tool_submissions", {})
    submitted = [item for item in submissions if "unassigned" in str(item)]
    assert len(submitted) == (1 if reused and independent is not None else 0)
    assert evidence == {
        item["id"]: {
            "call_id": call["call_id"],
            "message": {"role": item["role"], "content": item["content"][0]["text"]},
        }
        for item in submitted
    }
    tools = _spans_named(logs, call["name"])
    assert len(tools) == 3, [(tool["metadata"], tool.get("output")) for tool in tools]
    older, newer, pending = tools
    assert older["output"] == "first"
    if reused:
        assert newer["output"] == "second"
    else:
        assert newer["metadata"]["contrib.pipecat.cancelled"]
    assert pending["metadata"]["contrib.pipecat.incomplete"]
    children = _spans_named(logs, "pipecat.llm_response")
    assert len(children) == 3
    (standalone,) = [row for row in children if "contrib.pipecat.response_id" not in row["metadata"]]
    assert standalone["metadata"]["contrib.pipecat.usage"] == terminal["response"]["usage"]
    assert "time_to_first_token" not in standalone["metrics"]
    assert all("tokens" not in row["metrics"] for row in children if row is not standalone)
    _assert_all_ended(logs)


@pytest.mark.asyncio
async def test_realtime_delayed_tool_acknowledgements(memory_logger, vcr_cassette_dir, caplog):
    """Acknowledge every tool submission only after both real executions finish."""
    from websockets.asyncio.server import serve

    frames = _frames()
    if "error" not in inspect.signature(frames.FunctionCallResultFrame).parameters:
        pytest.skip("This Pipecat version submits results via the aggregator, without a frame error field")
    api = importlib.import_module("pipecat.services.openai.realtime.events")
    path = Path(vcr_cassette_dir) / "test_realtime_audio.jsonl"
    events = [step["server"] for line in path.read_text().splitlines() if "server" in (step := json.loads(line))]
    updated = next(event for event in events if event["type"] == "session.updated")
    starts = [i for i, event in enumerate(events) if event["type"] == "response.created"]
    ends = [i for i, event in enumerate(events) if event["type"] == "response.done"]
    call = next(event for event in events if event["type"] == "response.function_call_arguments.done")
    first = json.loads(call["arguments"])
    identity = {"function_name": call["name"], "tool_call_id": call["call_id"]}
    secret = "private-failure-echo"
    ready, finished = asyncio.Event(), asyncio.Event()
    submissions = []

    async def replay(ws):
        await ws.send(json.dumps(events[0]))
        assert json.loads(await ws.recv())["type"] == "session.update"
        await ws.send(json.dumps(updated))
        if not ready.is_set():
            while json.loads(await ws.recv())["type"] != "response.create":
                pass
            ready.set()
        else:
            for event in events[starts[0] : ends[0] + 1]:
                await ws.send(json.dumps(event))
            while len(submissions) < 4:
                event = json.loads(await ws.recv())
                if event["type"] == "conversation.item.create":
                    submissions.append(event["item"])
            for item in submissions:
                # The server repeats each item when it is final, including a failed result.
                for cls, kind in ((api.ConversationItemAdded, "added"), (api.ConversationItemDone, "done")):
                    ack = cls(event_id=item["id"], type=f"conversation.item.{kind}", item=item)
                    await ws.send(ack.model_dump_json(exclude_none=True))
            for event in [events[starts[1]], events[ends[1]]]:
                await ws.send(json.dumps(event))
        await ws.wait_closed()

    _instrument(capture_audio_attachments=False)
    Service = _import("pipecat.services.openai.realtime.llm.OpenAIRealtimeLLMService")
    Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
    async with serve(replay, "127.0.0.1", 0) as server:
        service = Service(api_key="test", base_url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        worker = _make_worker(Pipeline([service]))
        failure = frames.FunctionCallResultFrame(**identity, arguments=dict(first), result=secret, error=secret)
        injected = False

        @service.event_handler("on_before_push_frame")
        async def submit(_service, frame):
            nonlocal injected
            if isinstance(frame, frames.FunctionCallInProgressFrame) and frame.arguments is not first and not injected:
                injected = True
                await service.broadcast_frame(
                    frames.FunctionCallResultFrame, **identity, arguments=dict(first), result="unassigned"
                )
                await service.broadcast_frame_instance(failure)
                await service.broadcast_frame(
                    frames.FunctionCallResultFrame, **identity, arguments=first, result="first"
                )
                # Pipecat's missing-tool handler completes the other execution.

        @service.event_handler("on_conversation_item_updated")
        async def on_item(_service, item_id, _item):
            if item_id == events[ends[1]]["response"]["output"][0]["id"]:
                finished.set()

        async with _running(worker):
            await worker.queue_frame(frames.LLMContextFrame(_private_words_context()))
            await asyncio.wait_for(ready.wait(), 5)
            await service.broadcast_frame(frames.FunctionCallInProgressFrame, **identity, arguments=first)
            await service.reset_conversation()
            await asyncio.wait_for(finished.wait(), 5)

    logs = memory_logger.pop()
    assert submissions[0]["type"] == "function_call_output" and "unassigned" in submissions[0]["output"]
    assert secret in submissions[1]["content"][0]["text"] and failure.error == failure.result == secret
    tools = _spans_named(logs, call["name"])
    assert len(tools) == 2 and any(tool["output"] == "first" for tool in tools)
    task = _spans_named(logs, "llm_response")[-1]
    assert task["input"] == _spans_named(logs, "pipecat.llm_response")[-1]["input"]
    assert any(message["content"] == submissions[0]["output"] for message in task["input"])
    assert {"role": "system", "content": "Realtime tool failed"} in task["input"]
    assert secret not in repr(logs)
    # Each acknowledged item links the execution it answered when sent. The
    # unassigned output and the failure stay unlinked evidence.
    assert sorted(_link_targets(task, "consumes_tool_result")) == sorted(tool["span_id"] for tool in tools)
    assert not any(secret in r.getMessage() or r.exc_info for r in caplog.records if r.name.startswith("braintrust"))
    _assert_all_ended(logs)


def _recorded_conversation(vcr_cassette_dir):
    """Load the recorded tool conversation, and a way to reuse a response under a new ID."""
    path = Path(vcr_cassette_dir) / "test_realtime_audio.jsonl"
    events = [step["server"] for line in path.read_text().splitlines() if "server" in (step := json.loads(line))]
    configured = [next(e for e in events if e["type"] == kind) for kind in ("session.created", "session.updated")]
    created, done = ([e for e in events if e["type"] == f"response.{kind}"][1] for kind in ("created", "done"))

    def respond(identifier, *during, **changes):
        response = {"id": identifier, "output": []}
        yield {**created, "response": {**created["response"], **response, **changes}}
        yield from during
        yield {**done, "response": {**done["response"], **response}}

    return configured, [e for e in events if e["type"].startswith("conversation.item.")], respond


def _edit(kind, **fields):
    """Build a server event for a conversation item, as Pipecat models it."""
    api = importlib.import_module("pipecat.services.openai.realtime.events")
    cls = getattr(api, f"ConversationItem{kind.title()}")
    event = cls(event_id=f"edit-{kind}", type=f"conversation.item.{kind}", **fields)
    # Unset fields stay absent. An explicit null predecessor means first.
    return json.loads(event.model_dump_json(exclude_unset=True))


def _added_text(role, text, identifier, previous):
    api = importlib.import_module("pipecat.services.openai.realtime.events")
    content = [api.ItemContent(type="input_text", text=text)]
    item = api.ConversationItem(id=identifier, type="message", role=role, content=content)
    return [_edit(kind, item=item, previous_item_id=previous) for kind in ("added", "done")]


async def _replay_conversations(configured, *scripts):
    """Send each script on its own connection, resetting the conversation in between."""
    from websockets.asyncio.server import serve

    Service = _import("pipecat.services.openai.realtime.llm.OpenAIRealtimeLLMService")
    Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
    finished = asyncio.Queue()
    remaining = iter(scripts)

    async def replay(ws):
        script = next(remaining)
        await ws.send(json.dumps(configured[0]))
        assert json.loads(await ws.recv())["type"] == "session.update"
        for event in [configured[1], *script]:
            await ws.send(json.dumps(event))
        await ws.wait_closed()

    _instrument(capture_audio_attachments=False)
    async with serve(replay, "127.0.0.1", 0) as server:
        service = Service(api_key="test", base_url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        worker = _make_worker(Pipeline([service]))

        @service.event_handler("on_after_push_frame")
        async def on_end(_service, frame):
            if isinstance(frame, _frames().LLMFullResponseEndFrame):
                finished.put_nowait(frame)

        async with _running(worker):
            await worker.queue_frame(_frames().LLMContextFrame(_private_words_context()))
            for index, script in enumerate(scripts):
                if index:
                    await service.reset_conversation()
                for _ in [event for event in script if event["type"] == "response.done"]:
                    await asyncio.wait_for(finished.get(), 5)


def _inputs_by_response(logs):
    models = _spans_named(logs, "pipecat.llm_response")
    inputs = {model["metadata"]["contrib.pipecat.response_id"]: model["input"] for model in models}
    assert [task["input"] for task in _spans_named(logs, "llm_response")] == list(inputs.values())
    return inputs


@pytest.mark.asyncio
async def test_realtime_history_follows_confirmed_changes(memory_logger, vcr_cassette_dir):
    """Rebuild each input from the conversation as the server last confirmed it."""
    configured, events, respond = _recorded_conversation(vcr_cassette_dir)
    items = [e for e in events if e["type"] in {"conversation.item.added", "conversation.item.done"}]
    user, call, result, answer, spoken = [e["item"] for e in items if e["type"] == "conversation.item.done"][:5]
    spoken["content"][0]["transcript"] = "Transcribed after the model heard it."
    # A text reply, as half-cascade generates it.
    path = Path(vcr_cassette_dir) / "test_realtime_text.jsonl"
    text_events = [step["server"] for line in path.read_text().splitlines() if "server" in (step := json.loads(line))]
    written = [e for e in text_events if e.get("item", {}).get("role") == "assistant" and "previous_item_id" in e][:2]
    script = [
        *items[:6],
        *respond("resp_tool"),
        *items[6:10],
        # Changes confirmed while a response runs reach only the next one.
        *respond(
            "resp_answered",
            _edit("deleted", item_id=user["id"]),
            *_added_text("user", "Check order 7 instead.", "item_replacement", None),
        ),
        # Insert a note mid-history and cut the answer short.
        *_added_text("system", "The caller is in a hurry.", "item_note", call["id"]),
        _edit("truncated", item_id=answer["id"], content_index=0, audio_end_ms=10),
        # Its final content can still arrive after the truncation.
        items[7],
        *respond("resp_edited"),
        # A response can name its own input instead of the whole conversation.
        *respond("resp_referenced", input=[{"type": "item_reference", "id": call["id"]}]),
        # A response outside the default conversation says nothing about its input.
        *respond("resp_separate", conversation_id=None),
        _edit("deleted", item_id=result["id"]),
        *({**event, "previous_item_id": call["id"]} for event in written),
        *respond("resp_deleted"),
    ]
    await _replay_conversations(configured, script, list(respond("resp_reconnected")))

    logs = memory_logger.pop()
    system = {"role": "system", "content": configured[1]["session"]["instructions"]}
    asked = {"role": "user", "content": user["content"][0]["text"]}
    function = {"name": call["name"], "arguments": call["arguments"]}
    called = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": call["call_id"], "type": "function", "function": function}],
    }
    returned = {"role": "tool", "tool_call_id": call["call_id"], "content": result["output"]}
    replacement = {"role": "user", "content": "Check order 7 instead."}
    note = {"role": "system", "content": "The caller is in a hurry."}
    reply = {"role": "assistant", "content": "Hello there. Have a nice day."}
    assert _inputs_by_response(logs) == {
        "resp_tool": [system, asked, called, returned],
        "resp_answered": [system, asked, called, returned, {"role": "assistant", "content": "Friday."}],
        "resp_edited": [system, replacement, called, note, returned],
        "resp_referenced": [system, called],
        "resp_separate": [system],
        "resp_deleted": [system, replacement, called, reply, note],
        "resp_reconnected": [system],
    }
    _assert_all_ended(logs)


@pytest.mark.asyncio
async def test_realtime_history_keeps_all_confirmed_text_and_tools(memory_logger, vcr_cassette_dir):
    """A long call must not lose its start, or a tool result's call, from later inputs."""
    configured, events, respond = _recorded_conversation(vcr_cassette_dir)
    items = [e for e in events if e["type"] in {"conversation.item.added", "conversation.item.done"}]
    user, call, result = [e["item"] for e in items[:6] if e["type"] == "conversation.item.done"]
    transcribed = events[-1]
    assert transcribed["type"] == "conversation.item.input_audio_transcription.completed"
    script = [
        *items[:6],
        # Speech has no text to repeat, only a link to its transcript.
        *items[8:10],
        transcribed,
        *respond("resp_spoken"),
        # An unnamed predecessor places each note last.
        *(event for n in range(300) for event in _added_text("user", f"Note {n}", f"item_note_{n}", "item_unknown")),
        *respond("resp_long"),
    ]
    await _replay_conversations(configured, script)

    logs = memory_logger.pop()
    inputs = _inputs_by_response(logs)
    spoken, _ = _spans_named(logs, "llm_response")
    assert _link_targets(spoken, "uses_context") == [_single_span(logs, "transcript_received")["span_id"]]
    assert inputs["resp_spoken"] == inputs["resp_long"][:4]
    _, asked, called, returned, *notes = inputs["resp_long"]
    assert asked == {"role": "user", "content": user["content"][0]["text"]}
    assert [tool_call["id"] for tool_call in called["tool_calls"]] == [call["call_id"]]
    assert returned == {"role": "tool", "tool_call_id": call["call_id"], "content": result["output"]}
    assert notes == [{"role": "user", "content": f"Note {n}"} for n in range(300)]
    _assert_all_ended(logs)


@pytest.mark.asyncio
async def test_realtime_history_bounds_only_items_without_text(memory_logger, vcr_cassette_dir):
    """Keep places for the latest 256 items without text, and for a call still being generated."""
    configured, events, respond = _recorded_conversation(vcr_cassette_dir)
    items = [e for e in events if e["type"] in {"conversation.item.added", "conversation.item.done"}]
    asked, (call_added, call_done), returned, speech_added = items[:2], items[2:4], items[4:6], items[8]
    call = call_added["item"]
    assert call["type"] == "function_call" and call["status"] == "in_progress"

    def speech(number):
        item = {**speech_added["item"], "id": f"item_speech_{number}"}
        previous = f"item_speech_{number - 1}" if number else call["id"]
        return {**speech_added, "item": item, "previous_item_id": previous}

    script = [
        *asked,
        # The call has no content yet, so it is the oldest of 258 such items.
        *respond(
            "resp_calling",
            {"type": "response.output_item.added", "event_id": "output", "response_id": "resp_calling"}
            | {"output_index": 0, "item": call},
            call_added,
            *(speech(number) for number in range(257)),
            call_done,
        ),
        *returned,
        *_added_text("user", "Last", "item_last", "item_speech_256"),
        # A note goes after the item it names, or last when that item's place is gone.
        *_added_text("user", "After speech 2", "item_after_2", "item_speech_2"),
        *_added_text("user", "After speech 1", "item_after_1", "item_speech_1"),
        *respond("resp_long"),
    ]
    await _replay_conversations(configured, script)

    logs = memory_logger.pop()
    _, user, called, tool, *notes = _inputs_by_response(logs)["resp_long"]
    assert user["role"] == "user"
    assert called["tool_calls"][0]["id"] == tool["tool_call_id"] == call["call_id"]
    assert [note["content"] for note in notes] == ["After speech 2", "Last", "After speech 1"]
    _assert_all_ended(logs)


@pytest.mark.asyncio
async def test_realtime_missing_terminals_release_audio_and_freeze_inputs(memory_logger, vcr_cassette_dir):
    from websockets.asyncio.server import serve

    path = Path(vcr_cassette_dir) / "test_realtime_audio.jsonl"
    events = [step["server"] for line in path.read_text().splitlines() if "server" in (step := json.loads(line))]
    updated = next(e for e in events if e["type"] == "session.updated")
    result = next(
        e for e in events if e["type"] == "conversation.item.added" and e["item"]["type"] == "function_call_output"
    )
    starts = [i for i, e in enumerate(events) if e["type"] == "response.created"]
    terminal = [i for i, e in enumerate(events) if e["type"] == "response.done"]
    ready, received = asyncio.Event(), asyncio.Event()

    async def replay(ws):
        await ws.send(json.dumps(events[0]))
        assert json.loads(await ws.recv())["type"] == "session.update"
        await ws.send(json.dumps(updated))
        # Wait for Pipecat to observe a subsequent event before issuing the next update.
        await ws.send(json.dumps(next(e for e in events if e["type"] == "conversation.item.done")))
        assert json.loads(await ws.recv())["type"] == "session.update"  # Intentionally unacknowledged.
        for start, end in zip(starts[1:], terminal[1:]):
            await ws.send(json.dumps(events[start]))
            if start == starts[1]:
                # The assistant still names this previous item, which arrived too late.
                await ws.send(json.dumps(result))
                deleted = api.ConversationItemDeleted(
                    event_id="delete-result", type="conversation.item.deleted", item_id=result["item"]["id"]
                )
                await ws.send(deleted.model_dump_json())
            for event in events[start + 1 : end]:
                await ws.send(json.dumps(event))
        await ws.send(json.dumps(events[-1]))
        await ws.wait_closed()

    _instrument(capture_user_audio_attachments=False, capture_agent_audio_attachments=True)
    Service = _import("pipecat.services.openai.realtime.llm.OpenAIRealtimeLLMService")
    api = importlib.import_module("pipecat.services.openai.realtime.events")
    Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
    async with serve(replay, "127.0.0.1", 0) as server:
        service = Service(api_key="test", base_url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        worker = _make_worker(Pipeline([service]))

        @service.event_handler("on_conversation_item_updated")
        async def on_item(_service, _item_id, _item):
            ready.set()

        @service.event_handler("on_after_push_frame")
        async def transcript(_service, frame):
            if isinstance(frame, _frames().TranscriptionFrame):
                received.set()

        async with _running(worker):
            await asyncio.wait_for(ready.wait(), 5)
            await service.send_client_event(
                api.SessionUpdateEvent(session=api.SessionProperties(instructions="unacknowledged"))
            )
            await asyncio.wait_for(received.wait(), 5)
            connection = worker._braintrust_pipecat_observer._trackers[service].connection
            retained = sum(
                len(part.audio) for response in connection.responses.values() for part in response.items.values()
            )
            memory_logger.flush()
            uploaded = len(memory_logger.upload_attempts)

    logs = memory_logger.pop()
    models = _spans_named(logs, "pipecat.llm_response")
    assert len(models) == 2
    history = [
        {"role": "system", "content": updated["session"]["instructions"]},
        {"role": "assistant", "content": "Friday."},
    ]
    for index, (model, task) in enumerate(zip(models, _spans_named(logs, "llm_response"), strict=True), start=1):
        assert model["input"] == task["input"] == history[:index]
        assert not _link_targets(task, "consumes_tool_result")
    assert retained == 0 and uploaded == 2
    assert all("finish_reason" not in model["output"][0] for model in models)
    assert all(model["output"][0]["message"]["content"][1]["file"]["byte_size"] > 44 for model in models)
    _assert_all_ended(logs)


def _half_cascade_greeting(directory):
    """Splice recorded events into the microphone example's order: a greeting, then a spoken turn."""

    def steps(mode):
        return [json.loads(line) for line in (directory / f"test_realtime_{mode}.jsonl").read_text().splitlines()]

    text, audio = steps("text"), steps("audio")
    kinds = [next(iter(step.values()))["type"] for step in text]
    speech = kinds.index("input_audio_buffer.append")
    reply = text[kinds.index("response.created") : kinds.index("response.done") + 1]
    (user,) = [step["server"] for step in text if step.get("server", {}).get("type") == "conversation.item.added"][:1]
    # The context Pipecat submits first, with this mode's settings.
    item, _, create = [step for step in audio if "client" in step][1:4]
    create["client"]["response"]["output_modalities"] = ["text"]
    added = next(step for step in audio if step.get("server", {}).get("type") == "conversation.item.added")
    greeting = json.dumps(reply)
    for identifier in (reply[-1]["server"]["response"]["id"], reply[-1]["server"]["response"]["output"][0]["id"]):
        greeting = greeting.replace(identifier, f"{identifier}_greeting")
    greeting = json.loads(greeting.replace(user["item"]["id"], added["server"]["item"]["id"]))
    user["previous_item_id"] = greeting[-1]["server"]["response"]["output"][0]["id"]
    update = json.loads(json.dumps(next(step for step in text if "client" in step)))
    update["client"]["session"]["tools"] = []  # Explicit once Pipecat has a context.
    return [*text[:speech], item, update, create, added, *greeting, *text[speech:]]


@pytest.mark.asyncio
@pytest.mark.parametrize("caller", ["waits", "barges_in", "barges_in_on_uninterruptible_reply"])
async def test_realtime_half_cascade_groups_turns(memory_logger, vcr, vcr_cassette_dir, tmp_path, caller):
    """Group a greeting and a spoken exchange with both aggregators, as the example does."""
    barge = caller != "waits"
    # An uninterruptible reply plays on, so its interruption outcome stays unknown.
    outcome = {"waits": False, "barges_in": True, "barges_in_on_uninterruptible_reply": None}[caller]
    text_processors = []
    if outcome is None:
        frames = _frames()
        if not hasattr(frames.LLMTextFrame(""), "interruptible"):
            pytest.skip("This Pipecat version has no uninterruptible replies")
        reply_text = _import("pipecat.processors.aggregators.llm_text_processor.LLMTextProcessor")()
        text_processors.append(reply_text)

        @reply_text.event_handler("on_before_push_frame")
        async def protect(_processor, frame):
            if isinstance(frame, frames.AggregatedTextFrame):
                frame.interruptible = False

    path = tmp_path / "half_cascade.jsonl"
    path.write_text("".join(json.dumps(step) + "\n" for step in _half_cascade_greeting(Path(vcr_cassette_dir))))
    _instrument(capture_audio_attachments=False)
    interrupted = asyncio.Event()
    with vcr.use_cassette("test_realtime_text.yaml", match_on=["method", "uri", "body"], allow_playback_repeats=True):
        async with _realtime_socket(path, False, interrupted, barge) as (url, configured, _):
            await _realtime_conversation(
                "text", url, configured, interrupted, barge, aggregators=True, text_processors=text_processors
            )
    logs = memory_logger.pop()
    _assert_all_ended(logs)
    _assert_no_errors(logs)
    session = _single_span(logs, "session")
    user_turn = _single_span(logs, "user_turn")
    speech = _single_span(logs, "user_speech")
    assert speech["span_parents"] == [user_turn["span_id"]]
    assert not user_turn["metadata"]["turn.incomplete"]

    turns, tasks = _spans_named(logs, "agent_turn"), _spans_named(logs, "llm_response")
    assert [task["span_parents"] for task in tasks] == [[turn["span_id"]] for turn in turns]
    assert [turn["metadata"]["turn.incomplete"] for turn in turns] == [caller == "barges_in", False]
    models = _spans_named(logs, "pipecat.llm_response")
    assert [model["span_parents"] for model in models] == [[task["span_id"]] for task in tasks]
    assert [model["output"][0]["finish_reason"] for model in models] == ["stop", "stop"]
    for task in tasks:
        assert not {"contrib.pipecat.interrupted", "contrib.pipecat.incomplete"} & set(task["metadata"])
        assert task["output"] == [{"role": "assistant", "content": "Hello there. Have a nice day."}]

    synthesis, playback = _spans_named(logs, "tts"), _spans_named(logs, "agent_speech")
    assert [_link_targets(tts, "generated_by") for tts in synthesis] == [[task["span_id"]] for task in tasks]
    assert [played["metadata"].get("contrib.pipecat.interrupted") for played in playback] == [outcome, False]
    assert all(row["span_parents"] == [session["span_id"]] for row in [*turns, user_turn, *synthesis, *playback])
    # Order by the speech, which shares a clock with the replies. Its turn uses the
    # system clock, which can be off by 16 ms on Windows before Python 3.13.
    starts = [row["metrics"]["start"] for row in (turns[0], speech, turns[1])]
    assert starts == sorted(starts)


@pytest.mark.asyncio
async def test_realtime_half_cascade_barge_in_ends_queued_synthesis(memory_logger, vcr_cassette_dir, vcr):
    """Barge in after HTTP synthesis finished while its audio and stop frame are still queued."""
    from websockets.asyncio.server import serve

    frames = _frames()
    path = Path(vcr_cassette_dir) / "test_realtime_text.jsonl"
    events = [step["server"] for line in path.read_text().splitlines() if "server" in (step := json.loads(line))]
    updated = next(event for event in events if event["type"] == "session.updated")
    start = next(i for i, event in enumerate(events) if event["type"] == "response.created")
    end = next(i for i, event in enumerate(events) if event["type"] == "response.done")

    async def replay(ws):
        await ws.send(json.dumps(events[0]))
        assert json.loads(await ws.recv())["type"] == "session.update"
        await ws.send(json.dumps(updated))
        for event in events[start : end + 1]:
            await ws.send(json.dumps(event))
        await ws.wait_closed()

    _instrument(capture_audio_attachments=False)
    Service = _import("pipecat.services.openai.realtime.llm.OpenAIRealtimeLLMService")
    Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
    dropped, observed = asyncio.Event(), asyncio.Event()
    async with serve(replay, "127.0.0.1", 0) as server:
        service = Service(api_key="test", base_url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        tts = _openai_tts()
        worker = _make_worker(Pipeline([service, tts]))
        observer = worker._braintrust_pipecat_observer
        original = observer.on_push_frame

        async def watched(data):
            await original(data)
            if isinstance(data.frame, frames.InterruptionFrame):
                observed.set()

        observer.on_push_frame = watched

        @tts.event_handler("on_before_push_frame")
        async def barge_in(_tts, frame):
            # Every run_tts call has returned. Pipecat queued this stop behind
            # the reply's audio, then drops it with the interruptible context.
            if isinstance(frame, frames.TTSStoppedFrame) and not dropped.is_set():
                await worker.queue_frame(frames.InterruptionFrame())
                try:
                    await asyncio.wait_for(asyncio.Event().wait(), 5)
                except asyncio.CancelledError:
                    dropped.set()
                    raise

        with vcr.use_cassette("test_realtime_text.yaml", match_on=["method", "uri", "body"]):
            async with _running(worker):
                await asyncio.wait_for(asyncio.gather(dropped.wait(), observed.wait()), 10)
                # The session is still running. Interruption, not teardown, ends synthesis.
                during = memory_logger.pop()
                ended = [row for row in _spans_named(during, "tts") if row["metrics"].get("end") is not None]
                assert len(ended) == 1, _spans_named(during, "tts")
                assert ended[0]["metadata"].get("contrib.pipecat.interrupted") is True
                assert "Have a nice day." in ended[0]["input"]["text"]
    after = memory_logger.pop()
    # Teardown neither ends it again nor marks it incomplete. Rows logged after
    # a mid-session pop carry only the span ID.
    assert not [row for row in after if row.get("span_id") == ended[0]["span_id"]]
    assert "contrib.pipecat.incomplete" not in ended[0]["metadata"]
    _assert_no_errors(during + after)


@pytest.mark.asyncio
async def test_realtime_half_cascade_barge_in_keeps_uninterruptible_synthesis(memory_logger, vcr_cassette_dir, vcr):
    """Pipecat keeps playing an uninterruptible context through a barge-in, then stops it."""
    from websockets.asyncio.server import serve

    frames = _frames()
    speak = frames.TTSSpeakFrame("Private words.")
    if not hasattr(speak, "interruptible"):
        pytest.skip("This Pipecat version drops every synthesis context on interruption")
    speak.interruptible = False
    path = Path(vcr_cassette_dir) / "test_realtime_text.jsonl"
    events = [step["server"] for line in path.read_text().splitlines() if "server" in (step := json.loads(line))]
    updated = next(event for event in events if event["type"] == "session.updated")
    ready, observed, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def replay(ws):
        await ws.send(json.dumps(events[0]))
        assert json.loads(await ws.recv())["type"] == "session.update"
        await ws.send(json.dumps(updated))
        ready.set()
        await ws.wait_closed()

    _instrument(capture_audio_attachments=False)
    Service = _import("pipecat.services.openai.realtime.llm.OpenAIRealtimeLLMService")
    Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
    async with serve(replay, "127.0.0.1", 0) as server:
        service = Service(api_key="test", base_url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        tts = _openai_tts()
        worker = _make_worker(Pipeline([service, tts]))
        observer = worker._braintrust_pipecat_observer
        original = observer.on_push_frame

        async def watched(data):
            await original(data)
            if isinstance(data.frame, frames.InterruptionFrame):
                observed.set()
            elif isinstance(data.frame, frames.TTSStoppedFrame):
                stopped.set()

        observer.on_push_frame = watched
        during = []

        @tts.event_handler("on_before_push_frame")
        async def barge_in(_tts, frame):
            if isinstance(frame, frames.TTSStoppedFrame) and not observed.is_set():
                await worker.queue_frame(frames.InterruptionFrame())
                await asyncio.wait_for(observed.wait(), 5)
                during.extend(memory_logger.pop())

        cassette = "test_synthesis_without_output_transport_is_not_playback_and_respects_customizers.yaml"
        with vcr.use_cassette(cassette, match_on=["method", "uri", "body"]):
            async with _running(worker):
                await asyncio.wait_for(ready.wait(), 5)
                await worker.queue_frame(speak)
                await asyncio.wait_for(stopped.wait(), 10)
                after = memory_logger.pop()
    after += memory_logger.pop()
    # The interruption left the synthesis open. Its own stop ended it once, uninterrupted.
    started = _single_span(during, "tts")
    assert started["metrics"].get("end") is None
    # Rows logged after a mid-session pop carry only the span ID.
    (ended,) = [row for row in after if row.get("span_id") == started["span_id"]]
    assert ended["metrics"].get("end") is not None
    assert ended["input"]["text"] == "Private words."
    assert not {"contrib.pipecat.interrupted", "contrib.pipecat.incomplete"} & set(ended.get("metadata") or {})
    _assert_no_errors(during + after)


@pytest.mark.asyncio
@pytest.mark.parametrize("plays_through", [False, True])
async def test_realtime_barge_in_after_generation_marks_turn(memory_logger, vcr_cassette_dir, vcr, plays_through):
    """A reply cut off after generation leaves its turn incomplete, unless Pipecat keeps playing it."""
    from websockets.asyncio.server import serve

    frames = _frames()
    if plays_through and not hasattr(frames.LLMTextFrame(""), "interruptible"):
        pytest.skip("This Pipecat version has no uninterruptible replies")
    path = Path(vcr_cassette_dir) / "test_realtime_text.jsonl"
    events = [step["server"] for line in path.read_text().splitlines() if "server" in (step := json.loads(line))]
    updated = next(event for event in events if event["type"] == "session.updated")
    start = next(i for i, event in enumerate(events) if event["type"] == "response.created")
    end = next(i for i, event in enumerate(events) if event["type"] == "response.done")

    async def replay(ws):
        await ws.send(json.dumps(events[0]))
        assert json.loads(await ws.recv())["type"] == "session.update"
        for event in [updated, *events[start : end + 1]]:
            await ws.send(json.dumps(event))
        await ws.wait_closed()

    _instrument(capture_audio_attachments=False)
    Service = _import("pipecat.services.openai.realtime.llm.OpenAIRealtimeLLMService")
    Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
    Context = _import("pipecat.processors.aggregators.llm_context.LLMContext")
    universal = "pipecat.processors.aggregators.llm_response_universal"
    External = _import("pipecat.turns.user_turn_strategies.ExternalUserTurnStrategies")
    user_params = _import(f"{universal}.LLMUserAggregatorParams")(user_turn_strategies=External())
    pair = _import(f"{universal}.LLMContextAggregatorPair")(Context(), user_params=user_params)
    reply_text = _import("pipecat.processors.aggregators.llm_text_processor.LLMTextProcessor")()
    tts, assistant = _openai_tts(), pair.assistant()
    stopped, checked = asyncio.Queue(), asyncio.Event()

    @reply_text.event_handler("on_before_push_frame")
    async def protect(_processor, frame):
        if plays_through and isinstance(frame, frames.AggregatedTextFrame):
            frame.interruptible = False

    @assistant.event_handler("on_assistant_turn_stopped")
    async def on_stopped(_aggregator, message):
        stopped.put_nowait(message)

    @tts.event_handler("on_before_push_frame")
    async def barge_in(_tts, frame):
        # Generation and synthesis have finished. Only the queued audio remains.
        if isinstance(frame, frames.TTSStoppedFrame) and stopped.empty():
            await worker.queue_frame(frames.InterruptionFrame())
            await asyncio.wait_for(checked.wait(), 5)

    async with serve(replay, "127.0.0.1", 0) as server:
        service = Service(api_key="test", base_url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        worker = _make_worker(Pipeline([pair.user(), service, reply_text, tts, assistant]))
        with vcr.use_cassette("test_realtime_text.yaml", match_on=["method", "uri", "body"]):
            async with _running(worker):
                message = await asyncio.wait_for(stopped.get(), 10)
                checked.set()
    # Pipecat reports an interruption either way.
    assert message.interrupted
    logs = memory_logger.pop()
    turn, task = _single_span(logs, "agent_turn"), _single_span(logs, "llm_response")
    assert turn["metadata"]["turn.incomplete"] is not plays_through
    assert task["span_parents"] == [turn["span_id"]]
    assert task["output"] == [{"role": "assistant", "content": "Hello there. Have a nice day."}]
    assert not {"contrib.pipecat.interrupted", "contrib.pipecat.incomplete"} & set(task["metadata"])
    _assert_no_errors(logs)
    _assert_all_ended(logs)


@pytest.mark.asyncio
async def test_realtime_reconnect_keeps_partial_output_and_safe_errors(
    memory_logger, vcr_cassette_dir, caplog, monkeypatch
):
    """Reset a real client mid-response, then replay the same IDs on the new socket."""
    from websockets.asyncio.server import serve

    Service = _import("pipecat.services.openai.realtime.llm.OpenAIRealtimeLLMService")
    Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
    frames = _frames()
    path = Path(vcr_cassette_dir) / "test_realtime_text.jsonl"
    events = [step["server"] for line in path.read_text().splitlines() if "server" in (step := json.loads(line))]
    delta = next(event for event in events if event["type"] == "response.output_text.delta")
    start = next(i for i, event in enumerate(events) if event["type"] == "response.created")
    speaking = next(event for event in events if event["type"] == "input_audio_buffer.speech_started")
    update = next(event for event in events if event["type"] == "session.updated")
    connections = 0
    reconnect_ready = asyncio.Event()

    async def replay(ws):
        nonlocal connections
        connections += 1
        await ws.send(json.dumps(events[0]))
        assert json.loads(await ws.recv())["type"] == "session.update"
        if connections == 2:
            reconnect_ready.set()
        await ws.send(json.dumps(update))
        async for message in ws:
            if connections == 1 and json.loads(message)["type"] != "response.create":
                continue
            # Drop the speech stop and transcript at the disconnect too.
            await ws.send(json.dumps(speaking))
            for event in events[start:]:
                await ws.send(json.dumps(event))
                if event is delta or event["type"] == "response.done":
                    break
            await ws.wait_closed()
            return

    _instrument(capture_audio_attachments=False)
    _observe_response_end(monkeypatch, delay_start=False, stall_start=True)
    received = asyncio.Queue()
    error_frame = asyncio.Event()
    secret = "sensitive-audio-and-request"
    failure = ValueError(secret)
    async with serve(replay, "127.0.0.1", 0) as server:
        service = Service(api_key="test", base_url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}")
        worker = _make_worker(Pipeline([service]))
        worker.set_reached_downstream_filter((frames.LLMTextFrame,))

        @worker.event_handler("on_frame_reached_downstream")
        async def on_delta(_worker, frame):
            received.put_nowait(frame.text)

        @worker.event_handler("on_pipeline_error")
        async def on_error(_worker, frame):
            if frame.exception is failure and secret in frame.error:
                error_frame.set()

        async with _running(worker):
            await worker.queue_frame(frames.LLMContextFrame(_private_words_context()))
            assert await asyncio.wait_for(received.get(), 5) == delta["delta"]
            await service.reset_conversation()
            await asyncio.wait_for(reconnect_ready.wait(), 5)
            await service.send_client_event(
                importlib.import_module("pipecat.services.openai.realtime.events").ResponseCreateEvent()
            )
            assert await asyncio.wait_for(received.get(), 5) == delta["delta"]
            try:
                raise failure
            except ValueError as exc:
                await service.push_error(error_msg=secret, exception=exc)
            await asyncio.wait_for(error_frame.wait(), 5)
    logs = memory_logger.pop()
    assert connections == 2
    speech = _spans_named(logs, "user_speech")
    assert len(speech) == 2 and all(row["metadata"]["contrib.pipecat.incomplete"] for row in speech)
    assert secret not in repr(logs)
    assert not any(
        secret in record.getMessage() or record.exc_info
        for record in caplog.records
        if record.name.startswith("braintrust")
    )
    assert _single_span(logs, "session")["error"]
    tasks = _spans_named(logs, "llm_response")
    assert len(tasks) == len(_spans_named(logs, "pipecat.llm_response")) == 2
    for task in tasks:
        assert task["output"] == [{"role": "assistant", "content": delta["delta"]}]
        assert task["metadata"]["contrib.pipecat.incomplete"]
    _assert_all_ended(logs)


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_unusable_tts_announces_context_without_synthesis(memory_logger):
    service = _openai_tts()
    if not hasattr(service, "set_usable"):
        pytest.skip("Pipecat before service usability checks")
    await service.set_usable(False)
    _instrument()
    await _run_text_pipeline([service], [lambda: [_frames().TTSSpeakFrame("Skip this.")]], until="TTSStoppedFrame")
    logs = memory_logger.pop()
    _single_span(logs, "session")
    assert not _spans_named(logs, "tts")
    _assert_all_ended(logs)


@pytest.mark.asyncio
async def test_realtime_cached_audio_usage_after_interruption(memory_logger):
    realtime = pytest.importorskip("pipecat.services.openai.realtime.llm")
    from websockets.asyncio.server import serve

    LLMContext = _import("pipecat.processors.aggregators.llm_context.LLMContext")
    # Replay the same provider WebSocket payloads used by the LiveKit integration.
    cassette = Path(__file__).parent.parent / "livekit_agents" / "cassettes" / "latest" / "realtime-conversation.json"
    received = [entry["message"] for entry in json.loads(cassette.read_text()) if entry["direction"] == "receive"]
    events = {
        kind: next(event for event in received if event["type"] == kind)
        for kind in ("session.created", "session.updated", "response.created", "response.done")
    }
    usage = events["response.done"]["response"]["usage"]
    input_details = usage["input_token_details"]
    output_details = usage["output_token_details"]
    created, release_usage, response_done = asyncio.Event(), asyncio.Event(), asyncio.Event()
    interrupted = asyncio.Event()

    async def replay(websocket):
        await websocket.send(json.dumps(events["session.created"]))
        async for message in websocket:
            kind = json.loads(message)["type"]
            if kind == "session.update":
                await websocket.send(json.dumps(events["session.updated"]))
            elif kind == "response.create":
                await websocket.send(json.dumps(events["response.created"]))
                created.set()
                await release_usage.wait()
                await websocket.send(json.dumps(events["response.done"]))

    _instrument()
    async with serve(replay, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        service = realtime.OpenAIRealtimeLLMService(api_key="test", base_url=f"ws://127.0.0.1:{port}")
        context = LLMContext(messages=[{"role": "user", "content": "Tell me about my order."}])
        frames = _frames()
        Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
        PipelineParams = _import("pipecat.pipeline.worker.PipelineParams")
        worker = _make_worker(
            Pipeline([service]), params=PipelineParams(enable_metrics=True, enable_usage_metrics=True)
        )
        worker.set_reached_downstream_filter((frames.InterruptionFrame, frames.LLMFullResponseEndFrame))

        @worker.event_handler("on_frame_reached_downstream")
        async def on_frame(_worker, frame):
            if isinstance(frame, frames.InterruptionFrame):
                interrupted.set()
            elif release_usage.is_set():
                response_done.set()

        async with _running(worker):
            await worker.queue_frame(frames.LLMContextFrame(context))
            await asyncio.wait_for(created.wait(), 5)
            await worker.queue_frame(frames.InterruptionFrame())
            await asyncio.wait_for(interrupted.wait(), 5)
            await asyncio.wait_for(worker._braintrust_pipecat_observer._controller_queue.join(), 5)
            release_usage.set()
            await asyncio.wait_for(response_done.wait(), 5)

    logs = memory_logger.pop()
    task = _single_span(logs, "llm_response")
    # The Realtime completion reports into the one general Pipecat model child.
    span = _single_span(logs, "pipecat.llm_response")
    assert [row for row in logs if row["span_attributes"].get("type") == "llm"] == [span]
    assert task["span_attributes"]["type"] == "task"
    assert span["span_attributes"]["type"] == "llm"
    assert span["span_parents"] == [task["span_id"]]
    assert span["metadata"]["provider"] == "openai"
    assert span["metadata"]["model"]
    assert span["metadata"]["contrib.pipecat.response_id"] == events["response.done"]["response"]["id"]
    assert span["metadata"]["contrib.pipecat.session_id"] == events["session.created"]["session"]["id"]
    assert span["metadata"]["contrib.pipecat.usage"] == usage
    assert "contrib.pipecat.usage" not in task["metadata"]
    assert span["context"]["span_origin"]["instrumentation"]["name"] == "pipecat-auto"
    assert span["output"][0]["message"] == task["output"][0]
    assert task["metadata"]["contrib.pipecat.interrupted"] is True
    assert task["output"][0]["role"] == "assistant"
    assert task["metrics"]["start"] <= span["metrics"]["start"] <= span["metrics"]["end"] <= task["metrics"]["end"]
    expected = {
        "tokens": usage["total_tokens"],
        "prompt_tokens": usage["input_tokens"],
        "completion_tokens": usage["output_tokens"],
        "prompt_audio_tokens": input_details["audio_tokens"],
        "completion_audio_tokens": output_details["audio_tokens"],
        "prompt_cached_tokens": input_details["cached_tokens"],
        "prompt_cached_audio_tokens": input_details["cached_tokens_details"]["audio_tokens"],
    }
    assert not expected.keys() & task["metrics"].keys()
    assert {key: span["metrics"][key] for key in expected} == expected


# Keep provider tests last: enabling OpenAI patches the client for the process.
@pytest.mark.asyncio
# Order matters: the disabled case must run before OpenAI is patched.
@pytest.mark.parametrize("provider_integration", [False, True])
async def test_bound_sdk_clients_leave_model_children_to_the_provider(memory_logger, vcr, provider_integration):
    """Real SDK delegation hidden behind application-owned dynamic dispatch."""
    from braintrust.integrations.openai import OpenAIIntegration

    _instrument(capture_audio_attachments=False)
    if provider_integration:
        OpenAIIntegration.setup()
    with vcr.use_cassette("test_voice_session_traces_turns_speech_recognition_generation_and_playback.yaml"):
        await _VoiceSession(system="Reply with exactly: Hi.").run(services=_bound_services())
    logs = memory_logger.pop()
    # A bound SDK client owns the operation even when its integration is off.
    assert not any(_spans_named(logs, "pipecat." + task) for task in ("llm_response", "stt", "tts"))
    models = [row for row in logs if row["span_attributes"].get("type") == "llm"]
    if not provider_integration:
        assert not models
    else:
        for task, name in (("llm_response", "Chat Completion"), ("stt", "Transcription"), ("tts", "Speech")):
            wrapper, model = _single_span(logs, task), _single_span(logs, name)
            assert model["span_parents"] == [wrapper["span_id"]]
            assert set(wrapper["metrics"]) == {"start", "end"}
    _assert_all_ended(logs)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_provider_llm_spans_nest_under_llm_response_and_own_tokens(memory_logger):
    import braintrust
    import openai
    from braintrust.integrations.openai import OpenAIIntegration

    LLMContext = _import("pipecat.processors.aggregators.llm_context.LLMContext")
    LLMAssistantAggregator = _import("pipecat.processors.aggregators.llm_response_universal.LLMAssistantAggregator")
    ToolsSchema = _import("pipecat.adapters.schemas.tools_schema.ToolsSchema")
    FunctionSchema = _import("pipecat.adapters.schemas.function_schema.FunctionSchema")
    Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
    _instrument()
    OpenAIIntegration.setup()

    async def lookup(params):
        # Application code traced with plain Braintrust spans.
        with braintrust.start_span(name="lookup database"):
            await params.result_callback({"answer": "42"})

    instruction = "Call lookup exactly once. After its result reply exactly: Done."
    llm = _openai_llm(max_tokens=60, system_instruction=instruction)
    llm.register_function("lookup", lookup)
    context = LLMContext(
        messages=[
            {"role": "user", "content": "Look it up."},
        ],
        tools=ToolsSchema(
            standard_tools=[FunctionSchema(name="lookup", description="Look up.", properties={}, required=[])]
        ),
    )
    aggregator = LLMAssistantAggregator(context)
    worker = _make_worker(Pipeline([llm, aggregator]))
    completed = asyncio.Event()

    @aggregator.event_handler("on_assistant_turn_stopped")
    async def on_stopped(_aggregator, message, *_args):
        if message.content:
            completed.set()

    async def conversation():
        async with _running(worker):
            await worker.queue_frame(_frames().LLMContextFrame(context))
            await asyncio.wait_for(completed.wait(), 20)

    async def unrelated():
        # Application code outside the pipeline, running concurrently.
        async with openai.AsyncOpenAI() as client:
            await client.embeddings.create(model="text-embedding-3-small", input="unrelated")

    await asyncio.gather(conversation(), unrelated())

    logs = memory_logger.pop()
    session = _single_span(logs, "session")
    responses = _spans_named(logs, "llm_response")
    provider = _spans_named(logs, "Chat Completion")
    # Each model call has exactly one LLM span: the provider's, under its
    # llm_response, carrying the tokens llm_response never logs.
    assert len(provider) == len(responses) == 2
    for response, call in zip(responses, provider):
        assert response["input"][0] == {"role": "system", "content": instruction}
        assert response["input"] == call["input"]
        assert response["span_attributes"]["type"] == "task"
        assert not {"prompt_tokens", "completion_tokens", "tokens"} & set(response["metrics"])
        assert call["span_attributes"]["type"] == "llm"
        assert call["span_parents"] == [response["span_id"]]
        assert call["metrics"]["prompt_tokens"] > 0 and call["metrics"]["completion_tokens"] > 0
    # Pipecat runs tools outside the response, so tool code joins the session.
    custom = _single_span(logs, "lookup database")
    assert custom["root_span_id"] == session["root_span_id"]
    assert custom["span_parents"] == [session["span_id"]]
    # Concurrent application calls outside the pipeline stay independent.
    embedding = _single_span(logs, "Embedding")
    assert embedding["root_span_id"] != session["root_span_id"]
    assert not embedding.get("span_parents")


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["setup", "wrap"])
async def test_provider_transcriptions_nest_under_their_stt_spans(memory_logger, vcr, entrypoint):
    from braintrust.integrations.openai import OpenAIIntegration

    options = {"capture_audio_attachments": False}
    if entrypoint == "setup":
        _instrument(**options)
    else:
        wrap_pipeline_worker(_import("pipecat.pipeline.worker.PipelineWorker"), **options)
    OpenAIIntegration.setup()

    # Same real speech/provider exchanges, with provider tracing enabled.
    with vcr.use_cassette("test_consecutive_voice_turns_reply_to_and_link_only_their_own_speech.yaml"):
        await _VoiceSession(system="Reply with exactly one word: Okay.").run(utterances=2)

    logs = memory_logger.pop()
    recognitions = _spans_named(logs, "stt")
    provider = _spans_named(logs, "Transcription")
    turns = _spans_named(logs, "user_turn")
    assert len(recognitions) == len(provider) == len(turns) == 2
    for recognition, call, turn in zip(recognitions, provider, turns):
        assert recognition["span_parents"] == [turn["span_id"]]
        assert call["span_parents"] == [recognition["span_id"]]
        # Pipecat maps monotonic timestamps to wall time; provider spans use
        # time.time(). Allow one coarse Windows clock tick between those clocks.
        clock_tolerance = 0.02
        assert recognition["metrics"]["start"] <= call["metrics"]["start"] + clock_tolerance
        assert call["metrics"]["end"] <= recognition["metrics"]["end"] + clock_tolerance
        assert "tokens" not in recognition["metrics"]
    # Subsequent model calls must retain their own scope, never the STT scope.
    for response, call in zip(_spans_named(logs, "llm_response"), _spans_named(logs, "Chat Completion")):
        assert call["span_parents"] == [response["span_id"]]
    assert all(row["metrics"].get("end") is not None for row in logs)


@pytest_asyncio.fixture
async def tracker_observer(memory_logger):
    """Supplemental timestamp/layout cases; recorded pipelines cover behavior."""
    _frames()
    from braintrust.integrations.pipecat.tracing.observer import BraintrustPipecatObserver

    observer = BraintrustPipecatObserver(capture_audio_attachments=False)
    yield observer
    await observer.cleanup()


@asynccontextmanager
async def _native_eou_controller(observer, strategies, *, observe_start=True, begin_turn=True):
    """Synthetic native frames + real controller/strategies/timers, no provider IO."""
    from braintrust.integrations.pipecat.patchers import _ACTIVE_OBSERVER

    Controller = _import("pipecat.turns.user_turn_controller.UserTurnController")
    TaskManager = _import("pipecat.utils.asyncio.task_manager.TaskManager")
    TaskManagerParams = _import("pipecat.utils.asyncio.task_manager.TaskManagerParams")
    controller = Controller(user_turn_strategies=strategies, user_turn_stop_timeout=30)
    manager = TaskManager()
    manager.setup(TaskManagerParams(loop=asyncio.get_running_loop()))
    if "task_manager" in inspect.signature(controller.setup).parameters:
        await controller.setup(manager)
    else:
        Setup = _import("pipecat.processors.frame_processor.FrameProcessorSetup")
        Clock = _import("pipecat.clocks.system_clock.SystemClock")
        Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
        Identity = _import("pipecat.processors.filters.identity_filter.IdentityFilter")
        await controller.setup(
            Setup(clock=Clock(), task_manager=manager, pipeline_worker=_make_worker(Pipeline([Identity()])))
        )
    token = _ACTIVE_OBSERVER.set(observer if observe_start else None)
    try:
        if begin_turn:
            await controller.process_frame(_frames().VADUserStartedSpeakingFrame())
        await asyncio.sleep(0.02)
        if not observe_start:
            _ACTIVE_OBSERVER.reset(token)
            token = _ACTIVE_OBSERVER.set(observer)
        yield controller
    finally:
        await controller.cleanup()
        _ACTIVE_OBSERVER.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    [
        "committed",
        "resumed",
        "transcript_late",
        "finalization_frame",
        "shutdown",
        "unassociated",
        "multiple",
        "audio_only",
        "text_late",
        "gate_changed",
    ],
)
async def test_eou_native_controller_lifecycle(memory_logger, tracker_observer, mode):

    _instrument()
    frames = _frames()
    if mode == "finalization_frame" and not hasattr(frames, "TranscriptionFinalizedFrame"):
        pytest.skip("Pipecat does not support a separate transcription finalization frame")
    Strategies = _import("pipecat.turns.user_turn_strategies.UserTurnStrategies")
    SpeechTimeout = _import("pipecat.turns.user_stop.SpeechTimeoutUserTurnStopStrategy")
    options = {}
    if mode in ("audio_only", "gate_changed"):
        if "wait_for_transcript" not in inspect.signature(SpeechTimeout).parameters:
            pytest.skip("wait_for_transcript=False requires current Pipecat")
        options["wait_for_transcript"] = False
    strategies = [SpeechTimeout(user_speech_timeout=0.03, **options)]
    if mode == "multiple":
        strategies.append(SpeechTimeout(user_speech_timeout=0.06))
    stopped = asyncio.Event()
    async with _native_eou_controller(
        tracker_observer, Strategies(stop=strategies), observe_start=mode != "unassociated"
    ) as controller:

        @controller.event_handler("on_user_turn_stopped")
        async def on_stopped(*_args):
            stopped.set()

        await controller.process_frame(
            frames.STTMetadataFrame(
                service_name="local-test",
                ttfs_p99_latency=0 if mode in ("audio_only", "text_late", "gate_changed") else 1.0,
            )
        )
        pause = frames.VADUserStoppedSpeakingFrame(stop_secs=0.01)
        await controller.process_frame(pause)
        if mode == "gate_changed":
            strategies[0].wait_for_transcript = True
            await asyncio.sleep(0.06)
            assert not stopped.is_set(), "The controller must still require text"
        if mode == "resumed":
            resume = frames.VADUserStartedSpeakingFrame(start_secs=0.001)
            await controller.process_frame(resume)
            await asyncio.sleep(0.02)
            pause = frames.VADUserStoppedSpeakingFrame(stop_secs=0.01)
            await controller.process_frame(pause)
        # Multiple transcriptions/evaluations during this pause must not split it.
        await controller.process_frame(frames.InterimTranscriptionFrame("Hi", "caller", "0"))
        await controller.process_frame(pause)  # Re-evaluate/re-arm this same pause.
        if mode in ("transcript_late", "text_late", "finalization_frame"):
            await asyncio.sleep(0.06)
        if mode != "shutdown":
            if mode == "finalization_frame":
                await controller.process_frame(frames.TranscriptionFrame("Hi", "caller", "0"))
                assert not stopped.is_set()
                await controller.process_frame(frames.TranscriptionFinalizedFrame())
            elif mode != "audio_only":
                await controller.process_frame(frames.TranscriptionFrame("Hi", "caller", "0", finalized=True))
            await asyncio.wait_for(stopped.wait(), 2)
        else:
            assert not stopped.is_set()
    await tracker_observer.cleanup()
    logs = memory_logger.pop()
    emitted = _spans_named(logs, "eou_wait")
    assert len(emitted) == (2 if mode == "resumed" else 1)
    final = emitted[-1]
    assert final["metrics"]["start"] == pause.timestamp - pause.stop_secs
    assert final["metadata"]["contrib.pipecat.vad_timestamp"] == pause.timestamp
    assert final["metadata"]["contrib.pipecat.vad_stop_secs"] == pause.stop_secs
    assert len(final["metadata"]["contrib.pipecat.configured_stop_strategies"]) == len(strategies)
    if mode == "shutdown":
        assert "eou.outcome" not in final["metadata"]
        assert "eou.end_reason" not in final["metadata"]
    else:
        assert final["metadata"]["eou.outcome"] == "committed"
    if mode in ("transcript_late", "finalization_frame"):
        assert final["metadata"]["eou.end_reason"] == "transcription_finalized"
    if mode == "text_late":
        assert "eou.end_reason" not in final["metadata"]
    if mode == "resumed":
        assert emitted[0]["metadata"]["eou.outcome"] == "user_resumed"
        assert emitted[0]["metrics"]["end"] == resume.timestamp - resume.start_secs
        assert "eou.end_reason" not in emitted[0]["metadata"]
    if mode == "unassociated":
        assert "turn.id" not in final["metadata"]
        assert final["span_parents"] == [_single_span(logs, "session")["span_id"]]
    else:
        assert final["span_parents"] == [final["metadata"]["turn.id"]]
    for wait in emitted:
        assert wait["metadata"]["eou.speech_end_source"] == "vad"
        if mode == "audio_only":
            assert wait["metadata"]["eou.end_reason"] == "silence_timeout"
        assert "eou.detection_methods" not in wait["metadata"]
        assert wait["context"]["span_origin"]["instrumentation"]["name"] == "pipecat-auto"
    _assert_all_ended(logs)


def _http_llm(*, sdk_configuration=False, remove_followup_tools=False, max_tokens=20):
    """An LLM service whose model call no provider integration covers.

    Every Pipecat LLM service in the test environment calls through an SDK the
    provider integrations cover, so this is the one hand-written stand-in: the
    real OpenAI service with its request sent over httpx instead of the SDK.
    Native Pipecat parsing/aggregation is retained, and the provider traffic is
    recorded and parsed into OpenAI's actual response classes. The inherited SDK
    client deliberately remains unused: ownership must follow the overridden
    execution path rather than a service label or attribute.
    """
    httpx = importlib.import_module("httpx2" if importlib.util.find_spec("httpx2") else "httpx")
    from openai._utils import strip_not_given
    from openai.types.chat import ChatCompletionChunk

    OpenAILLM = _import("pipecat.services.openai.llm.OpenAILLMService")

    class HTTPCompletions(OpenAILLM):
        def build_chat_completion_params(self, invocation):
            params = super().build_chat_completion_params(invocation)
            if remove_followup_tools and any(message.get("role") == "tool" for message in params["messages"]):
                # A custom service can change its actual request after adapter
                # conversion; the fallback must observe this final snapshot.
                params["tools"] = []
                params["tool_choice"] = "none"
            return params

        async def get_chat_completions(self, context):
            invocation = self.get_llm_adapter().get_llm_invocation_params(
                context,
                system_instruction=self._settings.system_instruction
                if isinstance(self._settings.system_instruction, str)
                else None,
                convert_developer_to_user=not self.supports_developer_role,
            )
            if inspect.isawaitable(invocation):
                invocation = await invocation
            params = strip_not_given(self.build_chat_completion_params(invocation))

            async def chunks():
                # The default 5s read timeout trips when the API pauses mid-stream.
                async with httpx.AsyncClient(timeout=30) as client:
                    async with client.stream(
                        "POST",
                        getattr(self, "_http_base_url", "https://api.openai.com/v1/") + "chat/completions",
                        headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]},
                        json=params,
                    ) as response:
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            if line.startswith("data: ") and line != "data: [DONE]":
                                yield ChatCompletionChunk.model_validate_json(line[6:])

            return chunks()

    class ConfiguredHTTPCompletions(HTTPCompletions):
        async def get_chat_completions(self, context):
            # This SDK read supplies configuration; HTTP still executes the request.
            self._http_base_url = str(self._client.base_url)
            return await super().get_chat_completions(context)

    service = ConfiguredHTTPCompletions if sdk_configuration else HTTPCompletions
    instance = service(
        api_key=os.environ["OPENAI_API_KEY"],
        settings=HTTPCompletions.Settings(
            model=TEST_MODEL,
            temperature=1.0,
            extra={"reasoning_effort": "none"},
            max_completion_tokens=max_tokens,
        ),
    )
    set_model_client(instance, operation="llm_response", client=None)
    return instance


def _bound_services():
    """Real SDK delegation hidden behind application-owned dynamic dispatch."""
    NativeSTT = _import("pipecat.services.openai.stt.OpenAISTTService")
    NativeLLM = _import("pipecat.services.openai.llm.OpenAILLMService")
    NativeTTS = _import("pipecat.services.openai.tts.OpenAITTSService")

    class BoundSTT(NativeSTT):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.request = super().run_stt
            set_model_client(self, operation="stt", client=self._client)

        async def run_stt(self, audio):
            async for frame in self.request(audio):
                yield frame

    class BoundLLM(NativeLLM):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.request = super().get_chat_completions
            set_model_client(self, operation="llm_response", client=self._client)

        async def get_chat_completions(self, context):
            return await self.request(context)

    class BoundTTS(NativeTTS):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.request = super().run_tts
            set_model_client(self, operation="tts", client=self._client)

        async def run_tts(self, text, context_id):
            async for frame in self.request(text, context_id):
                yield frame

    def llm(max_tokens=20):
        return BoundLLM(
            api_key=os.environ["OPENAI_API_KEY"],
            settings=BoundLLM.Settings(
                model=TEST_MODEL,
                temperature=1.0,
                extra={"reasoning_effort": "none"},
                max_completion_tokens=max_tokens,
            ),
        )

    def tts():
        return BoundTTS(api_key=os.environ["OPENAI_API_KEY"], settings=BoundTTS.Settings(model="tts-1", voice="alloy"))

    return BoundSTT, llm, tts


# ElevenLabs services call their API over aiohttp, which no provider
# integration covers: real services that own their pipecat.<op> model child.
# A premade voice: free accounts cannot use library voices through the API.
ELEVENLABS_VOICE = "EXAVITQu4vr4xnSDxMaL"


def _elevenlabs_stt(http):
    Service = _import("pipecat.services.elevenlabs.stt.ElevenLabsSTTService")
    return Service(
        api_key=os.environ["ELEVENLABS_API_KEY"], aiohttp_session=http, settings=Service.Settings(model="scribe_v2")
    )


def _elevenlabs_tts(http):
    Service = _import("pipecat.services.elevenlabs.tts.ElevenLabsHttpTTSService")
    return Service(
        api_key=os.environ["ELEVENLABS_API_KEY"],
        aiohttp_session=http,
        settings=Service.Settings(model="eleven_flash_v2_5", voice=ELEVENLABS_VOICE),
    )


class _WebsocketCassette:
    """Record a provider's websocket sessions once, then replay them locally.

    VCR does not record websockets. Pipecat's websocket services keep their
    real protocol code; only their connection is routed to a local server. When
    recording (cassette missing, outside CI) the server proxies to the provider
    and stores what it received. On replay it sends each recorded message once
    the client has sent as many messages as it had at that point. Client
    messages are not stored, so audio and keys stay out of the file; only the
    IDs a client chooses (``context_id``) are kept, so replay can map the
    recorded IDs in server messages to the live client's IDs.
    """

    _CONNECT_MODULES = (
        "pipecat.services.websocket_service",
        "pipecat.services.elevenlabs.stt",
        "pipecat.services.elevenlabs.tts",
    )

    def __init__(self, path, monkeypatch, config, *, upstream="wss://api.elevenlabs.io", headers=("xi-api-key",)):
        self.path, self.monkeypatch, self.upstream, self.headers = path, monkeypatch, upstream, headers
        self.record = not path.exists()
        if self.record and not _recording(config):
            raise AssertionError(f"Missing websocket cassette {path.name}; record it locally.")
        self.sessions = [] if self.record else json.loads(path.read_text())
        self._replayed = 0

    async def __aenter__(self):
        from websockets.asyncio.server import serve

        self._server = await serve(self._handle, "127.0.0.1", 0, max_size=None)
        local = "ws://127.0.0.1:%d" % self._server.sockets[0].getsockname()[1]
        for name in self._CONNECT_MODULES:
            module = importlib.import_module(name)
            original = getattr(module, "websocket_connect", None)
            if original is not None:
                routed = functools.partial(self._connect, original, local)
                self.monkeypatch.setattr(module, "websocket_connect", routed)
        return self

    async def __aexit__(self, *exc_info):
        self._server.close()
        await self._server.wait_closed()
        if self.record and exc_info[0] is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.sessions, indent=1) + "\n")

    def _connect(self, original, local, uri, *args, **kwargs):
        routed = uri.replace(self.upstream, local, 1)
        assert urlsplit(routed).hostname == "127.0.0.1"
        return original(routed, *args, **kwargs)

    async def _handle(self, websocket):
        if self.record:
            await self._proxy(websocket)
        else:
            await self._replay(websocket, self.sessions[self._replayed])

    async def _proxy(self, websocket):
        from websockets.asyncio.client import connect

        events: list[dict] = []
        self.sessions.append(events)
        headers = {name: websocket.request.headers[name] for name in self.headers if name in websocket.request.headers}
        async with connect(
            self.upstream + websocket.request.path, additional_headers=headers, max_size=None
        ) as upstream:

            async def forward(source, target, direction):
                async for message in source:
                    if direction == "send":
                        events.append({"direction": "send", **_client_ids(message)})
                    elif isinstance(message, bytes):
                        events.append({"direction": "receive", "binary": base64.b64encode(message).decode()})
                    else:
                        events.append({"direction": "receive", "text": message})
                    await target.send(message)
                await target.close()

            await asyncio.gather(
                forward(websocket, upstream, "send"), forward(upstream, websocket, "receive"), return_exceptions=True
            )

    async def _replay(self, websocket, events):
        self._replayed += 1
        sent, changed = 0, asyncio.Condition()
        recorded = [event for event in events if event["direction"] == "send"]
        ids: dict[str, str] = {}

        async def count():
            nonlocal sent
            async for message in websocket:
                async with changed:
                    if sent < len(recorded):
                        for key, live in _client_ids(message).items():
                            if key in recorded[sent]:
                                ids[recorded[sent][key]] = live
                    sent += 1
                    changed.notify_all()

        counting = asyncio.create_task(count())
        expected = 0
        try:
            for event in events:
                if event["direction"] == "send":
                    expected += 1
                    continue
                async with changed:
                    await changed.wait_for(lambda: sent >= expected or counting.done())
                if counting.done():
                    return
                if "binary" in event:
                    await websocket.send(base64.b64decode(event["binary"]))
                    continue
                text = event["text"]
                for old, live in ids.items():
                    text = text.replace(old, live)
                await websocket.send(text)
            await counting
        finally:
            counting.cancel()


def _client_ids(message):
    """The IDs a websocket client chose in one message, for replay mapping."""
    try:
        data = json.loads(message)
    except (TypeError, ValueError):
        return {}
    return {key: data[key] for key in ("context_id",) if isinstance(data, dict) and isinstance(data.get(key), str)}


def _elevenlabs_realtime_stt():
    Service = _import("pipecat.services.elevenlabs.stt.ElevenLabsRealtimeSTTService")
    return Service(api_key=os.environ["ELEVENLABS_API_KEY"], settings=Service.Settings(model="scribe_v2_realtime"))


def _elevenlabs_websocket_tts():
    Service = _import("pipecat.services.elevenlabs.tts.ElevenLabsTTSService")
    return Service(
        api_key=os.environ["ELEVENLABS_API_KEY"],
        settings=Service.Settings(model="eleven_flash_v2_5", voice=ELEVENLABS_VOICE),
    )


@pytest.mark.vcr
@pytest.mark.asyncio
# capture and sdk_configuration are independent; two cases cover both branches.
@pytest.mark.parametrize("capture,sdk_configuration", [(False, False), (True, True)])
async def test_uncovered_clients_own_model_children_and_usage(
    memory_logger, attachment_uploads, capture, sdk_configuration
):
    import aiohttp
    from braintrust.audio import AudioEncoding, AudioRecordingOptions

    _instrument(
        capture_audio_attachments=capture,
        audio_recording_options=AudioRecordingOptions(encoding=AudioEncoding(codec="pcm", container="wav")),
    )
    async with aiohttp.ClientSession() as http:
        services = (
            lambda: _elevenlabs_stt(http),
            lambda max_tokens: _http_llm(sdk_configuration=sdk_configuration, max_tokens=max_tokens),
            lambda: _elevenlabs_tts(http),
        )
        await _VoiceSession(system="Reply with exactly one word: Okay.").run(utterances=2, services=services)
    logs = memory_logger.pop()
    for wrapper, child in (("llm_response", "pipecat.llm_response"), ("stt", "pipecat.stt"), ("tts", "pipecat.tts")):
        parents, children = _spans_named(logs, wrapper), _spans_named(logs, child)
        assert len(parents) == len(children) == 2
        for parent, model in zip(parents, children):
            assert model["span_attributes"]["type"] == "llm"
            assert model["span_parents"] == [parent["span_id"]]
            assert model["metadata"]["provider"] == ("openai" if wrapper == "llm_response" else "elevenlabs")
            assert model["metadata"]["model"]
            assert set(parent["metrics"]) == {"start", "end"}
            assert "characters" not in model["metrics"]
            assert model["metrics"].get("time_to_first_token", -1) >= 0, model
            if wrapper == "llm_response":
                assert model["input"] == parent["input"]
                assert model["output"] == parent["output"]
                assert model["metrics"]["prompt_tokens"] > 0
                assert model["metrics"]["completion_tokens"] > 0
                assert (
                    model["metadata"]["contrib.pipecat.llm_token_usage"]["total_tokens"] == model["metrics"]["tokens"]
                )
                assert (
                    model["metrics"]["tokens"]
                    == model["metrics"]["prompt_tokens"] + model["metrics"]["completion_tokens"]
                )
            elif wrapper == "stt":
                assert model["input"]["operation"] == "transcribe"
                if capture:
                    part = model["input"]["content"][0]["file"]
                    assert part["file_data"].reference["type"] == "braintrust_attachment"
                    assert part["byte_size"] > 44
                else:
                    assert model["input"] == {"operation": "transcribe"}
                assert model["output"] == {"content": [{"type": "text", "text": parent["output"][0]["content"]}]}
                assert "tokens" not in model["metrics"]
            else:
                assert model["input"]["operation"] == "speech"
                assert model["input"]["prompt"] == parent["input"]["text"]
                assert sum(model["metadata"]["contrib.pipecat.tts_usage"]) == len(model["input"]["prompt"])
                if capture:
                    part = model["output"]["content"][0]["file"]
                    assert part["file_data"].reference["type"] == "braintrust_attachment"
                    assert part["byte_size"] > 44
                else:
                    assert model["output"] == {"content": []}
                assert "tokens" not in model["metrics"]
    assert not any(row["context"]["span_origin"]["instrumentation"]["name"] == "openai-auto" for row in logs)
    _assert_no_errors(logs)
    _assert_all_ended(logs)


async def _exercise_speech_stream(tts, mode):
    Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
    worker = _make_worker(Pipeline([tts]))
    finished = asyncio.Event()
    failures = []

    @worker.event_handler("on_pipeline_started")
    async def consume(_worker, _frame):
        caller = logger.current_span()
        stream = tts.run_tts("Private words.", "native-synthesis")
        try:
            if mode == "full":
                chunks = [frame async for frame in stream]
                assert chunks
            else:
                chunk = await anext(stream)
                assert chunk.audio
                # Yielding audio must restore the consumer's parent context.
                assert logger.current_span() is caller
                if mode == "error":
                    with pytest.raises(RuntimeError, match="consumer stopped"):
                        await stream.athrow(RuntimeError("consumer stopped"))
                elif mode == "cancel":
                    with pytest.raises(asyncio.CancelledError):
                        await stream.athrow(asyncio.CancelledError())
        except BaseException as exc:
            failures.append(exc)
        finally:
            await stream.aclose()
            assert logger.current_span() is caller
            finished.set()

    async with _running(worker):
        await asyncio.wait_for(finished.wait(), 10)
    if failures:
        raise failures[0]


@pytest.mark.vcr(cassette_name="test_provider_speech_stream_cleanup_and_simultaneous_sessions")
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["full", "close", "error", "cancel"])
async def test_provider_speech_stream_cleanup_and_simultaneous_sessions(memory_logger, mode):
    from braintrust.integrations.openai import OpenAIIntegration

    _instrument(capture_audio_attachments=False)
    OpenAIIntegration.setup()
    await asyncio.gather(*(_exercise_speech_stream(_openai_tts(), mode) for _ in range(2)))
    logs = memory_logger.pop()
    sessions, wrappers, models = (_spans_named(logs, name) for name in ("session", "tts", "Speech"))
    assert len(sessions) == len(wrappers) == len(models) == 2
    assert len({session["root_span_id"] for session in sessions}) == 2
    for model in models:
        wrapper = next(wrapper for wrapper in wrappers if wrapper["span_id"] in model["span_parents"])
        assert model["span_parents"] == [wrapper["span_id"]]
        assert model["root_span_id"] == wrapper["root_span_id"]
        assert model["span_attributes"]["type"] == "llm"
        assert model["input"]["operation"] == "speech"
        assert model["input"]["prompt"] == "Private words."
        assert wrapper["input"] == {"text": "Private words."}
    assert not _spans_named(logs, "pipecat.tts")
    assert not _spans_named(logs, "agent_speech")
    _assert_all_ended(logs)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_native_tts_transform_is_captured_at_the_model_boundary(memory_logger):
    import aiohttp

    _instrument(capture_audio_attachments=False)
    http = aiohttp.ClientSession()
    tts = _elevenlabs_tts(http)

    async def spoken_text(_text, _aggregation_type):
        return "Private words."

    tts.add_text_transformer(spoken_text)
    context = _private_words_context()
    try:
        await _run_text_pipeline(
            [_openai_llm(), tts],
            [context, lambda: [_frames().TTSSpeakFrame("placeholder")]],
            until="TTSStoppedFrame",
        )
    finally:
        await http.close()
    logs = memory_logger.pop()
    models, wrappers = _spans_named(logs, "pipecat.tts"), _spans_named(logs, "tts")
    assert len(models) == len(wrappers) == 2
    assert [wrapper["input"]["text"] for wrapper in wrappers] == ["Private words."] * 2
    assert all(model["input"]["prompt"] == "Private words." for model in models)
    assert _link_targets(wrappers[0], "generated_by") == [_single_span(logs, "llm_response")["span_id"]]
    # Independent application speech does not consume the previous response.
    assert not _link_targets(wrappers[1], "generated_by")
    assert not _spans_named(logs, "agent_speech")
    _assert_no_errors(logs)
    _assert_all_ended(logs)


@pytest.mark.asyncio
async def test_delayed_native_turn_event_cannot_finish_a_subsequent_turn(memory_logger, vcr, monkeypatch):
    """Delay public event delivery while keeping its originating task context."""
    Assistant = _import("pipecat.processors.aggregators.llm_response_universal.LLMAssistantAggregator")
    Context = _import("pipecat.processors.aggregators.llm_context.LLMContext")
    first = Context(messages=[{"role": "user", "content": "Reply with exactly: One."}])
    second = Context(messages=[{"role": "user", "content": "Reply with exactly: Two."}])
    assistant = Assistant(first)
    pending = asyncio.Queue()
    add, remove = assistant.add_event_handler, getattr(assistant, "remove_event_handler", None)
    registrations = {}

    def register(name, handler):
        if name != "on_assistant_turn_stopped" or handler.__module__ != "braintrust.integrations.pipecat.patchers":
            return add(name, handler)

        async def delayed(*args, **kwargs):
            release, finished = asyncio.Event(), asyncio.Event()
            pending.put_nowait((release, finished))
            try:
                await asyncio.wait_for(release.wait(), 5)
                handler(*args, **kwargs)
            finally:
                finished.set()

        registrations[handler] = delayed
        return add(name, delayed)

    def unregister(name, handler):
        return remove(name, registrations.pop(handler, handler))

    # Scheduling-only injection; provider traffic and native turn events are real.
    monkeypatch.setattr(assistant, "add_event_handler", register)
    if remove is not None:
        monkeypatch.setattr(assistant, "remove_event_handler", unregister)
    _instrument(capture_audio_attachments=False)
    observed = []
    llm = _openai_llm()
    second_ending, release_end = asyncio.Event(), asyncio.Event()
    current_turn = []
    response_ends = 0

    @llm.event_handler("on_before_push_frame")
    async def pause_second_end(_processor, frame):
        nonlocal response_ends
        if isinstance(frame, _frames().LLMFullResponseEndFrame):
            response_ends += 1
            if response_ends == 2:
                from braintrust.integrations.pipecat.patchers import _ACTIVE_OBSERVER

                current_turn.append(_ACTIVE_OBSERVER.get()._session.agent._turn)
                second_ending.set()
                await asyncio.wait_for(release_end.wait(), 5)

    async def converse(send):
        await send(_frames().LLMContextFrame(first), wait=False)
        first_release, first_finished = await asyncio.wait_for(pending.get(), 5)
        await send(_frames().InterruptionFrame())
        await send(_frames().LLMContextFrame(second), wait=False)
        await asyncio.wait_for(second_ending.wait(), 5)
        try:
            assert current_turn[0].completion_requested is False
            first_release.set()
            await asyncio.wait_for(first_finished.wait(), 5)
            assert current_turn[0].completion_requested is False
            rows = memory_logger.pop()
            observed.extend(rows)
            turns = _spans_named(rows, "agent_turn")
            assert len(turns) == 2
            assert turns[0]["metrics"].get("end") is not None
            assert "end" not in turns[1]["metrics"]
        finally:
            first_release.set()
            release_end.set()
        second_release, second_finished = await asyncio.wait_for(pending.get(), 5)
        second_release.set()
        await asyncio.wait_for(second_finished.wait(), 5)

    with vcr.use_cassette("test_responses_without_assistant_aggregator_remain_under_session.yaml"):
        await _run_frame_sequence([llm, assistant], converse)
    if remove is not None:
        assert not registrations
    rows = observed + memory_logger.pop()
    # The final completion belongs to the second native group.
    turns = _spans_named(rows, "agent_turn")
    assert len({turn["span_id"] for turn in turns}) == 2


def _observe_response_end(monkeypatch, *, delay_start, stall_start=False):
    """Return an event set once the observer has handled a response end.

    With ``delay_start``, the observer handles each response start late, after
    the service has already executed its request. With ``stall_start`` it never
    does; native cleanup cancels the observer.
    """
    from braintrust.integrations.pipecat.tracing.observer import BraintrustPipecatObserver

    original = BraintrustPipecatObserver.on_push_frame
    observed = asyncio.Event()

    async def observe(observer, data):
        if isinstance(data.frame, _frames().LLMFullResponseStartFrame):
            if stall_start:
                await asyncio.Event().wait()
            if delay_start:
                await asyncio.sleep(0.1)
        await original(observer, data)
        if isinstance(data.frame, _frames().LLMFullResponseEndFrame):
            observed.set()

    monkeypatch.setattr(BraintrustPipecatObserver, "on_push_frame", observe)
    return observed


@pytest.mark.vcr(cassette_name="test_fallback_llm_input_observes_native_adapter_transform")
@pytest.mark.asyncio
@pytest.mark.parametrize("delayed_observer", [False, True])
async def test_fallback_llm_input_observes_native_adapter_transform(memory_logger, monkeypatch, delayed_observer):
    _instrument(capture_audio_attachments=False)
    llm = _http_llm()
    llm.supports_developer_role = False
    context = _import("pipecat.processors.aggregators.llm_context.LLMContext")(
        messages=[{"role": "developer", "content": "Reply with exactly: Private words."}]
    )
    processed = _observe_response_end(monkeypatch, delay_start=delayed_observer)

    async def converse(send):
        await send(_frames().LLMContextFrame(context), until=_frames().LLMFullResponseEndFrame)
        if delayed_observer:
            # Prepare a real SDK execution route for a future operation after
            # HTTP work completed, while its observer start is still queued.
            NativeLLM = _import("pipecat.services.openai.llm.OpenAILLMService")
            llm.get_chat_completions = NativeLLM.get_chat_completions.__get__(llm)
            set_model_client(llm, operation="llm_response", client=llm._client)
        await asyncio.wait_for(processed.wait(), 5)

    await _run_frame_sequence([llm], converse, metrics=True)
    logs = memory_logger.pop()
    assert _single_span(logs, "llm_response")["input"][0]["content"] == "Reply with exactly: Private words."
    assert _single_span(logs, "pipecat.llm_response")["input"] == [
        {"role": "user", "content": "Reply with exactly: Private words."}
    ]
    assert _single_span(logs, "pipecat.llm_response")["metrics"]["prompt_tokens"] > 0
    _assert_all_ended(logs)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_streaming_stt_silence_after_a_transcript_opens_no_recognition(
    memory_logger, vcr_cassette_dir, monkeypatch, request
):
    """Streaming STT receives every input frame, including silence after each turn."""
    _instrument(capture_user_audio_attachments=True)
    path = Path(vcr_cassette_dir) / "test_streaming_stt_silence_after_a_transcript_opens_no_recognition.ws.json"
    async with _WebsocketCassette(path, monkeypatch, request.config):
        await _VoiceSession(system="Reply with exactly one word: Okay.").run(
            utterances=2, services=(_elevenlabs_realtime_stt, _openai_llm, _openai_tts)
        )
    logs = memory_logger.pop()
    # One recognition per utterance: trailing silence opens no other recognition.
    recognitions, models = _spans_named(logs, "stt"), _spans_named(logs, "pipecat.stt")
    assert len(recognitions) == len(models) == len(_spans_named(logs, "user_turn")) == 2
    for recognition, model in zip(recognitions, models):
        assert recognition["output"][0]["content"]
        assert model["span_parents"] == [recognition["span_id"]]
        assert model["metadata"]["provider"] == "elevenlabs"
        assert model["input"]["content"][0]["file"]["byte_size"] > 44
    _assert_no_errors(logs)
    _assert_all_ended(logs)


@pytest.mark.asyncio
async def test_eou_cleanup_continues_after_wait_close_fails(memory_logger, tracker_observer, monkeypatch):
    from braintrust.integrations.pipecat.tracing._eou import ControllerWait

    _instrument()
    Strategies = _import("pipecat.turns.user_turn_strategies.UserTurnStrategies")
    Timeout = _import("pipecat.turns.user_stop.SpeechTimeoutUserTurnStopStrategy")

    def fail_close(_wait, _ended):
        raise RuntimeError("wait cleanup failed")

    async with _native_eou_controller(tracker_observer, Strategies(stop=[Timeout()])):
        monkeypatch.setattr(ControllerWait, "close", fail_close)
        await tracker_observer.cleanup()

    assert not tracker_observer._controllers
    rows = memory_logger.pop()
    _single_span(rows, "session")
    _single_span(rows, "user_turn")
    _assert_all_ended(rows)


@pytest.mark.asyncio
@pytest.mark.parametrize("delayed", [False, True])
async def test_eou_queued_observations_keep_turn_ownership(memory_logger, tracker_observer, monkeypatch, delayed):
    """Real WorkerObserver queue falls behind two real native controller turns."""
    _instrument()
    WorkerObserver = _import("pipecat.pipeline.worker_observer.WorkerObserver")
    FramePushed = _import("pipecat.observers.base_observer.FramePushed")
    Direction = _import("pipecat.processors.frame_processor.FrameDirection")
    Identity = _import("pipecat.processors.filters.identity_filter.IdentityFilter")
    Manager = _import("pipecat.utils.asyncio.task_manager.TaskManager")
    Params = _import("pipecat.utils.asyncio.task_manager.TaskManagerParams")
    Strategies = _import("pipecat.turns.user_turn_strategies.UserTurnStrategies")
    Timeout = _import("pipecat.turns.user_stop.SpeechTimeoutUserTurnStopStrategy")
    manager = Manager()
    manager.setup(Params(loop=asyncio.get_running_loop()))
    worker = WorkerObserver(observers=[tracker_observer])
    release = asyncio.Event()
    entered = asyncio.Event()
    original = tracker_observer.on_push_frame

    async def on_push(data):
        if delayed and not entered.is_set():
            entered.set()
            await release.wait()
        await original(data)

    monkeypatch.setattr(tracker_observer, "on_push_frame", on_push)
    await worker.setup(manager)
    if hasattr(worker, "start"):
        await worker.start()
    source, destination = Identity(), Identity()
    session = tracker_observer._start_session()
    with session.clock.event(time.monotonic_ns()):
        pass

    async def push(frame):
        await worker.on_push_frame(FramePushed(source, destination, frame, Direction.DOWNSTREAM, time.monotonic_ns()))

    try:
        async with _native_eou_controller(
            tracker_observer, Strategies(stop=[Timeout(user_speech_timeout=0.03)]), begin_turn=False
        ) as controller:
            committed = asyncio.Queue()
            committed_at = []

            @controller.event_handler("on_user_turn_stopped")
            async def on_stopped(*_args):
                committed_at.append(time.time())
                committed.put_nowait(True)

            async def process(frame):
                await push(frame)
                await controller.process_frame(frame)

            for index in range(2):
                await process(_frames().VADUserStartedSpeakingFrame())
                await asyncio.sleep(0.005)  # Speech must outlast the stop correction.
                await process(_frames().VADUserStoppedSpeakingFrame(stop_secs=0.001))
                await process(_frames().TranscriptionFrame(f"Turn {index}", "caller", "0", finalized=True))
                await asyncio.wait_for(committed.get(), 2)
            if delayed:
                await asyncio.wait_for(entered.wait(), 2)
            release.set()
            await asyncio.wait_for(worker._proxies[tracker_observer].queue.join(), 2)
    finally:
        release.set()
        if hasattr(worker, "stop"):
            await worker.stop()
        await worker.cleanup()
    logs = memory_logger.pop()
    turns = _spans_named(logs, "user_turn")
    assert len(turns) == 2
    for name in ("user_speech", "eou_wait"):
        rows = _spans_named(logs, name)
        assert len(rows) == 2
        for row, turn in zip(rows, turns):
            assert row["span_parents"] == [turn["span_id"]], (name, row, turn)
            assert row["metadata"]["turn.id"] == turn["span_id"]
    # The controller establishes these turns, but these receipts have no STT
    # operation or native item lineage establishing their membership.
    receipts = _spans_named(logs, "transcript_received")
    assert len(receipts) == 2
    for receipt in receipts:
        assert receipt["span_parents"] == [_single_span(logs, "session")["span_id"]]
        assert "turn.id" not in receipt["metadata"]
        assert not _link_targets(receipt, "transcribes")
    for wait, turn, accepted_at in zip(_spans_named(logs, "eou_wait"), turns, committed_at):
        assert wait["metrics"]["end"] <= accepted_at
        assert turn["metrics"]["end"] == pytest.approx(wait["metrics"]["end"], abs=1e-6, rel=0)
    _assert_all_ended(logs)


@pytest.mark.vcr(cassette_name="test_native_user_boundaries_and_delayed_receipts_through_pipeline")
@pytest.mark.asyncio
@pytest.mark.parametrize("new_turn", [False, True])
async def test_native_user_boundaries_and_delayed_receipts_through_pipeline(memory_logger, new_turn):
    _instrument(capture_audio_attachments=False)
    frames = _frames()
    context = _private_words_context()

    async def conversation(send):
        await send(frames.UserStartedSpeakingFrame())
        for _ in range(2):
            await send(frames.VADUserStartedSpeakingFrame())
            await asyncio.sleep(0.02)
            await send(frames.VADUserStoppedSpeakingFrame())
            await asyncio.sleep(0.02)
        await send(frames.UserStoppedSpeakingFrame())
        # No speech in this native turn: it must not inherit the previous one.
        await send(frames.UserStartedSpeakingFrame())
        await send(frames.UserStoppedSpeakingFrame())
        if new_turn:
            await send(frames.UserStartedSpeakingFrame())
        await send(frames.TranscriptionFrame("yes", "caller", "delayed"))
        await send(frames.LLMContextFrame(context), until=frames.LLMFullResponseEndFrame)

    await _run_frame_sequence([_openai_llm()], conversation)
    logs = memory_logger.pop()
    turns = _spans_named(logs, "user_turn")
    speech = _spans_named(logs, "user_speech")
    assert len(speech) == 2 and len(turns) == 2 + new_turn
    intervals = [row["metadata"]["audio.selections"]["selection-0"] for row in speech]
    assert intervals[0]["end_offset_ms"] < intervals[1]["start_offset_ms"]
    assert turns[0]["metadata"]["audio.selections"] == {
        "selection-0": {
            "start_offset_ms": intervals[0]["start_offset_ms"],
            "end_offset_ms": intervals[1]["end_offset_ms"],
        }
    }
    assert turns[0]["metrics"]["end"] > speech[-1]["metrics"]["end"]
    assert all("audio.selections" not in row["metadata"] for row in turns[1:])
    receipt = _single_span(logs, "transcript_received")
    assert receipt["span_parents"] == [_single_span(logs, "session")["span_id"]]
    assert "turn.id" not in receipt["metadata"] and not _link_targets(receipt, "transcribes")
    response = _single_span(logs, "llm_response")
    assert not _link_targets(response, "uses_context") and "turn.id" not in response["metadata"]
    assert not _spans_named(logs, "agent_turn")
    _assert_all_ended(logs)


@pytest.mark.asyncio
async def test_user_turn_starts_with_only_the_speech_it_owns(memory_logger):
    _instrument(capture_audio_attachments=False)
    frames = _frames()

    async def conversation(send):
        await send(frames.VADUserStartedSpeakingFrame(start_secs=0.2))
        await send(frames.UserStartedSpeakingFrame())
        await send(frames.UserStoppedSpeakingFrame())
        # The first turn owns this speech, even though it is still going.
        await send(frames.UserStartedSpeakingFrame())
        await send(frames.VADUserStoppedSpeakingFrame())
        await send(frames.UserStoppedSpeakingFrame())
        # No speech in this turn.
        await send(frames.UserStartedSpeakingFrame())
        await send(frames.UserStoppedSpeakingFrame())

    await _run_frame_sequence([_import("pipecat.processors.filters.identity_filter.IdentityFilter")()], conversation)
    logs = memory_logger.pop()
    first, second, silent = _spans_named(logs, "user_turn")
    speech = _single_span(logs, "user_speech")
    assert speech["span_parents"] == [first["span_id"]]
    assert first["metrics"]["start"] == pytest.approx(speech["metrics"]["start"], abs=1e-6, rel=0)
    assert first["metrics"]["end"] <= second["metrics"]["start"]
    assert second["metrics"]["end"] <= silent["metrics"]["start"]
    _assert_all_ended(logs)


@pytest.mark.asyncio
@pytest.mark.parametrize("turn_first", [False, True])
async def test_user_turn_owns_speech_confirmed_before_or_after_it_opens(memory_logger, tracker_observer, turn_first):
    """Explicit offsets in ms: a turn opens at 500, and VAD confirms speech that began at 300."""
    session = tracker_observer._start_session()
    user, exported = session.user, []
    if turn_first:
        user.start_turn(500)
        exported = memory_logger.pop()  # The original start is already on its way to Braintrust.
        user.start_speech(300)
    else:
        user.start_speech(300)
        user.start_turn(500)
    user.start_speech(100)  # Speech already in progress keeps its first start.
    user.stop_speech(700)
    user.start_speech(800)  # A later interval in the same turn.
    user.stop_speech(900)
    user.stop_turn(1000)
    # Speech that ends before the next turn opens belongs to the session.
    user.start_speech(1100)
    user.stop_speech(1200)
    user.start_turn(1300)
    user.stop_turn(1400)

    logs = merge_row_batch([*exported, *memory_logger.pop()])
    turns, speech = _spans_named(logs, "user_turn"), _spans_named(logs, "user_speech")

    def interval(row):
        return pytest.approx((row["metrics"]["start"], row["metrics"]["end"]), abs=1e-6, rel=0)

    def expected(*offsets):
        return [(session.clock.wall(start), session.clock.wall(end)) for start, end in offsets]

    assert expected((300, 1000), (1300, 1400)) == [interval(row) for row in turns]
    assert expected((300, 700), (800, 900), (1100, 1200)) == [interval(row) for row in speech]
    owner, root = turns[0]["span_id"], session.span.span_id
    assert [row["span_parents"] for row in speech] == [[owner], [owner], [root]]


class _SpeechFeed:
    """Real processors and frames, reported to the observer at explicit session times in ms.

    Pipecat gives the user aggregator and STT their own copy of each VAD frame. Before 1.12 the
    observer handles both, and STT's can arrive first or seconds late. Since 1.12 it handles one.
    """

    def __init__(self, observer):
        self.observer, self.session = observer, observer._start_session()
        self.session.clock._offset_ns = 0  # Frame times below are session offsets.
        self.stt = _openai_stt()
        Context = _import("pipecat.processors.aggregators.llm_context.LLMContext")
        Pair = _import("pipecat.processors.aggregators.llm_response_universal.LLMContextAggregatorPair")
        self.aggregator = Pair(Context()).user()

    def vad(self, kind, detected, secs=0.2):
        """The aggregator's and STT's copies. Create frames in the order VAD detects them."""
        name, delay = {"start": ("Started", "start_secs"), "stop": ("Stopped", "stop_secs")}[kind]
        Frame = getattr(_frames(), f"VADUser{name}SpeakingFrame")
        return [Frame(timestamp=self.session.clock.wall(detected), **{delay: secs}) for _ in range(2)]

    def handle(self, at, processor, frame):
        observed, Direction = (
            "pipecat.observers.base_observer",
            _import("pipecat.processors.frame_processor.FrameDirection"),
        )
        direction = Direction.UPSTREAM if processor is self.stt else Direction.DOWNSTREAM
        at = round(at * 1_000_000)
        self.observer._process_frame(_import(f"{observed}.FrameProcessed")(processor, frame, direction, at))
        self.observer._push_frame(_import(f"{observed}.FramePushed")(processor, processor, frame, direction, at))

    def turn(self, at, state):
        self.handle(at, self.aggregator, getattr(_frames(), f"User{state}SpeakingFrame")())

    def turn_starts(self, memory_logger):
        logs, origin = merge_row_batch(memory_logger.pop()), self.session.clock.wall(0)
        return [round((row["metrics"]["start"] - origin) * 1000, 3) for row in _spans_named(logs, "user_turn")]


@pytest.mark.asyncio
@pytest.mark.parametrize("opens_first", [False, True])
@pytest.mark.parametrize("gap,stop_secs", [(40, 0.2), (40, 0.5), (40, 0.8), (0, 0.2)])
async def test_user_turn_ignores_a_late_stt_copy_of_finished_speech(
    memory_logger, tracker_observer, gap, stop_secs, opens_first
):
    """STT was busy, so VAD heard queued audio in a burst and STT reached its copies a turn later."""
    feed = _SpeechFeed(tracker_observer)
    started, stt_started = feed.vad("start", 1000)
    stopped, stt_stopped = feed.vad("stop", 1000 + gap, stop_secs)
    feed.handle(1000, feed.aggregator, started)
    feed.turn(1001, "Started")
    feed.handle(1041, feed.aggregator, stopped)
    feed.turn(2000, "Stopped")
    if opens_first:
        feed.turn(4000, "Started")
        feed.handle(4001, feed.stt, stt_started)
    else:
        feed.handle(3999, feed.stt, stt_started)
        feed.turn(4000, "Started")
    feed.handle(4002, feed.stt, stt_stopped)
    feed.turn(5000, "Stopped")
    assert feed.turn_starts(memory_logger) == [800, 4000]


@pytest.mark.asyncio
async def test_user_turn_ignores_late_stt_copies_of_several_intervals(memory_logger, tracker_observer):
    """STT replays its copies in order, after VAD has already detected newer speech and its end."""
    feed = _SpeechFeed(tracker_observer)
    copies = [feed.vad(kind, at, 0.5) if kind == "stop" else feed.vad(kind, at) for kind, at in (
        ("start", 1000), ("stop", 1010), ("start", 1020), ("stop", 1030), ("start", 1040), ("stop", 1050),
    )]  # fmt: skip
    feed.handle(1000, feed.aggregator, copies[0][0])
    feed.turn(1001, "Started")
    for at, (frame, _) in enumerate(copies[1:], 1002):
        feed.handle(at, feed.aggregator, frame)
    feed.turn(2000, "Stopped")
    feed.turn(4000, "Started")
    for at, (_, frame) in enumerate(copies, 4001):
        feed.handle(at, feed.stt, frame)
    feed.turn(5000, "Stopped")
    assert feed.turn_starts(memory_logger) == [800, 4000]


@pytest.mark.asyncio
@pytest.mark.parametrize("opened_by", ["vad", "transcript"])
async def test_user_turn_starts_with_speech_stt_handled_first(memory_logger, tracker_observer, opened_by):
    """After a backlog, STT can handle a whole utterance before the aggregator handles its start."""
    feed = _SpeechFeed(tracker_observer)
    started, stt_started = feed.vad("start", 1000)
    stopped, stt_stopped = feed.vad("stop", 1006)
    if opened_by == "transcript":
        feed.turn(999, "Started")
    feed.handle(1000, feed.stt, stt_started)
    feed.handle(1006, feed.stt, stt_stopped)
    feed.handle(1070, feed.aggregator, started)
    if opened_by == "vad":
        feed.turn(1071, "Started")
    feed.handle(1072, feed.aggregator, stopped)
    feed.turn(1700, "Stopped")
    assert feed.turn_starts(memory_logger) == [800]


@pytest.mark.asyncio
@pytest.mark.parametrize("gap", [0, 80])
async def test_user_turn_starts_with_speech_detected_just_after_a_stop(memory_logger, tracker_observer, gap):
    """After a stall, VAD can report an onset before the previous end, or stop and start at one clock tick."""
    feed = _SpeechFeed(tracker_observer)
    order = [feed.vad("start", 1000, 0.4), feed.vad("stop", 2000), feed.vad("start", 2000 + gap, 0.4)]
    for at, copies in zip((1000, 2000, 2080), order):
        if copies is order[-1]:
            feed.turn(2079, "Started")  # A transcript opens the turn.
        feed.handle(at, feed.stt, copies[1])
        feed.handle(at, feed.aggregator, copies[0])
    feed.turn(3600, "Stopped")
    assert feed.turn_starts(memory_logger) == [1600 + gap]


@pytest.mark.asyncio
async def test_user_turn_starts_with_vad_speech_that_overlaps_server_speech(memory_logger, tracker_observer):
    """Server speech ends when its event arrives, which can be after VAD's next onset."""
    feed = _SpeechFeed(tracker_observer)
    feed.session.user.start_speech(300, server=True)
    feed.turn(500, "Started")
    feed.session.user.stop_speech(1000)
    feed.turn(1050, "Stopped")
    feed.turn(1100, "Started")
    started, stt_started = feed.vad("start", 1150)
    feed.handle(1150, feed.stt, stt_started)
    feed.handle(1151, feed.aggregator, started)
    feed.turn(1400, "Stopped")
    assert feed.turn_starts(memory_logger) == [300, 950]


@pytest.mark.asyncio
async def test_user_turn_opened_by_a_transcript_starts_with_its_speech(
    memory_logger, vcr_cassette_dir, monkeypatch, request
):
    """A recorded interim transcript opens the turn, and only then does VAD confirm the speech."""
    _instrument(capture_audio_attachments=False)
    frames = _frames()
    universal = "pipecat.processors.aggregators.llm_response_universal"
    Context = _import("pipecat.processors.aggregators.llm_context.LLMContext")
    # Neither strategy needs VAD, so Pipecat adds none and only the frames below report speech.
    strategies = _import("pipecat.turns.user_turn_strategies.UserTurnStrategies")(
        start=[_import("pipecat.turns.user_start.TranscriptionUserTurnStartStrategy")()],
        stop=[_import("pipecat.turns.user_stop.ExternalUserTurnStopStrategy")()],
    )
    params = _import(f"{universal}.LLMUserAggregatorParams")(user_turn_strategies=strategies)
    user = _import(f"{universal}.LLMContextAggregatorPair")(Context(), user_params=params).user()
    opened = asyncio.Event()

    @user.event_handler("on_user_turn_started")
    async def on_started(*_args):
        opened.set()

    with wave.open(str(SPEECH)) as audio:
        pcm, size = audio.readframes(audio.getnframes()), INPUT_RATE // 50 * 2

    async def conversation(send):
        began = time.time()
        for start in range(0, len(pcm), size):
            await send(frames.InputAudioRawFrame(pcm[start : start + size], INPUT_RATE, 1))
            if opened.is_set():
                break
        await asyncio.wait_for(opened.wait(), 10)
        await send(frames.VADUserStartedSpeakingFrame(start_secs=0.2, timestamp=began + 0.2))
        await send(frames.VADUserStoppedSpeakingFrame())

    path = Path(vcr_cassette_dir) / "test_streaming_stt_silence_after_a_transcript_opens_no_recognition.ws.json"
    cassette = _WebsocketCassette(path, monkeypatch, request.config)
    events = cassette.sessions[0]
    interim = next(i for i, event in enumerate(events) if "partial_transcript" in event.get("text", ""))
    cassette.sessions = [events[: interim + 1]]
    async with cassette:
        await _run_frame_sequence([_elevenlabs_realtime_stt(), user], conversation)
    logs = memory_logger.pop()
    turn, speech = _single_span(logs, "user_turn"), _single_span(logs, "user_speech")
    assert speech["span_parents"] == [turn["span_id"]]
    assert turn["metrics"]["start"] == pytest.approx(speech["metrics"]["start"], abs=1e-6, rel=0)
    _assert_all_ended(logs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stamp,correction", [(0, 0), (-1, 0), (float("nan"), 0), (float("inf"), 0), (None, 0), (None, -1)]
)
async def test_eou_omits_invalid_speech_timestamps(memory_logger, tracker_observer, stamp, correction):
    _instrument()
    Strategies = _import("pipecat.turns.user_turn_strategies.UserTurnStrategies")
    SpeechTimeout = _import("pipecat.turns.user_stop.SpeechTimeoutUserTurnStopStrategy")
    async with _native_eou_controller(
        tracker_observer, Strategies(stop=[SpeechTimeout(user_speech_timeout=1)])
    ) as controller:
        frame = _frames().VADUserStoppedSpeakingFrame(timestamp=stamp, stop_secs=correction)
        await controller.process_frame(frame)
    await tracker_observer.cleanup()
    assert not _spans_named(memory_logger.pop(), "eou_wait")


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["external", "inactive"])
async def test_eou_external_turns_do_not_make_a_wait_from_vad(memory_logger, tracker_observer, mode):
    _instrument()
    Strategies = _import("pipecat.turns.user_turn_strategies.ExternalUserTurnStrategies")
    if mode == "external":
        strategies = Strategies()
    else:
        Local = _import("pipecat.turns.user_turn_strategies.UserTurnStrategies")
        Timeout = _import("pipecat.turns.user_stop.SpeechTimeoutUserTurnStopStrategy")
        strategies = Local(stop=[Timeout()])
    async with _native_eou_controller(tracker_observer, strategies, begin_turn=mode != "inactive") as controller:
        await controller.process_frame(_frames().VADUserStoppedSpeakingFrame())
    await tracker_observer.cleanup()
    assert not _spans_named(memory_logger.pop(), "eou_wait")


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_shutdown_during_native_playback_keeps_interruption_unknown(memory_logger):
    _instrument(capture_audio_attachments=False)
    await _VoiceSession(system="Reply with exactly: Hi.").run(shutdown_during_playback=True)
    logs = memory_logger.pop()
    playback = _single_span(logs, "agent_speech")
    assert playback["metadata"]["contrib.pipecat.incomplete"] is True
    assert "contrib.pipecat.interrupted" not in playback["metadata"]
    _assert_all_ended(logs)


@pytest.mark.parametrize(
    "missing,incompatible", [("run_tts", "absent"), ("push_frame", "signature"), ("process_frame", "absent")]
)
def test_tts_execution_hooks_require_compatible_complete_surface(monkeypatch, missing, incompatible):
    from braintrust.integrations.pipecat.patchers import TTSExecutionPatcher

    service = _openai_tts()
    assert TTSExecutionPatcher.applies(None, None, target=service)
    # A local compatibility gate test, not a simulated provider response.
    monkeypatch.setattr(service, missing, None if incompatible == "absent" else service.cleanup)
    assert not TTSExecutionPatcher.applies(None, None, target=service)
    assert not TTSExecutionPatcher.is_patched(None, None, target=service)


@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.parametrize("expressive,ignored_transcript", [(False, False), (False, True), (True, False)])
async def test_native_formatted_context_retains_observed_transcript_provenance(
    memory_logger, expressive, ignored_transcript
):
    perception = pytest.importorskip("pipecat.expressive.perception") if expressive else None
    _instrument(capture_audio_attachments=False)
    frames = _frames()
    universal = "pipecat.processors.aggregators.llm_response_universal"
    context = _import("pipecat.processors.aggregators.llm_context.LLMContext")()
    StartStrategy = _import("pipecat.turns.user_start.ExternalUserTurnStartStrategy")
    start_options = (
        {"enable_interruptions": False}
        if "enable_interruptions" in inspect.signature(StartStrategy).parameters
        else {}
    )
    strategies = _import("pipecat.turns.user_turn_strategies.UserTurnStrategies")(
        start=[StartStrategy(**start_options)],
        stop=[_import("pipecat.turns.user_stop.ExternalUserTurnStopStrategy")(wait_for_transcript=False)],
    )
    pair = _import(f"{universal}.LLMContextAggregatorPair")(
        context, user_params=_import(f"{universal}.LLMUserAggregatorParams")(user_turn_strategies=strategies)
    )

    started = asyncio.Event()
    pair.user().add_event_handler("on_user_turn_started", lambda *_args: started.set())

    async def conversation(send):
        await send(getattr(frames, "ProposedUserStartedSpeakingFrame", frames.UserStartedSpeakingFrame)(), wait=False)
        await asyncio.wait_for(started.wait(), 5)
        await send(
            frames.TranscriptionFrame(
                "Reply with exactly: Private words.",
                "caller",
                "external-transcript",
                **(
                    {"perception": [perception.PerceptionSignal("tone", labels=[("neutral", 1.0)])]}
                    if perception
                    else {}
                ),
            ),
            wait=False,
        )
        if ignored_transcript:
            await send(frames.TranscriptionFrame(" ", "caller", "ignored-transcript"), wait=False)
        await send(
            getattr(frames, "ProposedUserStoppedSpeakingFrame", frames.UserStoppedSpeakingFrame)(),
            until=frames.LLMFullResponseEndFrame,
        )

    await _run_frame_sequence([pair.user(), _openai_llm()], conversation, expressive=expressive)
    logs = memory_logger.pop()
    receipts = _spans_named(logs, "transcript_received")
    receipt = next(row for row in receipts if row["output"][0]["content"].strip())
    response = _single_span(logs, "llm_response")
    assert (
        response["input"][-1]["content"]
        == ("([tone neutral=1.00]) " if expressive else "") + receipt["output"][0]["content"]
    )
    assert _link_targets(response, "uses_context") == [receipt["span_id"]]
    _assert_all_ended(logs)


@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["sdk", "http"])
async def test_tool_request_result_and_followup_use_native_missing_tool_handler(memory_logger, transport):
    LLMContext = _import("pipecat.processors.aggregators.llm_context.LLMContext")
    LLMAssistantAggregator = _import("pipecat.processors.aggregators.llm_response_universal.LLMAssistantAggregator")
    ToolsSchema = _import("pipecat.adapters.schemas.tools_schema.ToolsSchema")
    FunctionSchema = _import("pipecat.adapters.schemas.function_schema.FunctionSchema")
    # Pipecat's built-in missing-tool handler executes the call and returns its
    # terminal result, so no replacement tool implementation is needed.
    context = LLMContext(
        messages=[
            {
                "role": "system",
                "content": "Call unavailable_tool exactly once with query='hello'. After its result reply exactly: Done.",
            },
            {"role": "user", "content": "Run the tool."},
        ],
        tools=ToolsSchema(
            standard_tools=[
                FunctionSchema(
                    name="unavailable_tool",
                    description="An unavailable tool.",
                    properties={"query": {"type": "string"}},
                    required=["query"],
                )
            ]
        ),
        tool_choice="auto",
    )
    llm = (_openai_llm if transport == "sdk" else functools.partial(_http_llm, remove_followup_tools=True))(
        max_tokens=60
    )
    aggregator = LLMAssistantAggregator(context)
    Pipeline = _import("pipecat.pipeline.pipeline.Pipeline")
    PipelineParams = _import("pipecat.pipeline.worker.PipelineParams")
    _instrument()
    if transport == "sdk":
        from braintrust.integrations.openai import OpenAIIntegration

        OpenAIIntegration.setup()
    worker = _make_worker(
        Pipeline([llm, aggregator]),
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
    )
    completed = asyncio.Event()

    @aggregator.event_handler("on_assistant_turn_stopped")
    async def on_stopped(_aggregator, message, *_args):
        if message.content:
            completed.set()

    async with _running(worker):
        await worker.queue_frame(_frames().LLMContextFrame(context))
        await asyncio.wait_for(completed.wait(), 20)

    logs = memory_logger.pop()
    responses = _spans_named(logs, "llm_response")
    assert len(responses) == 2
    requester, followup = responses
    tool = _single_span(logs, "unavailable_tool")
    assert requester["output"][0]["role"] == "assistant"
    assert set(requester["output"][0]) == {"role", "content", "tool_calls"}
    calls = requester["output"][0]["tool_calls"]
    assert len(calls) == 1
    call = calls[0]
    assert json.loads(call["function"]["arguments"]) == {"query": "hello"}
    assert tool["input"] == {"query": "hello"}
    assert tool["output"]
    assert tool["span_parents"] == [requester["span_id"]]
    assert tool["metadata"]["gen_ai.tool.call.id"] == call["id"]
    assert _link_targets(tool, "requested_by") == [requester["span_id"]]
    assert _link_targets(followup, "consumes_tool_result") == [tool["span_id"]]
    assert requester["metadata"]["model"] == followup["metadata"]["model"] == TEST_MODEL
    models = _spans_named(logs, "Chat Completion" if transport == "sdk" else "pipecat.llm_response")
    assert len(models) == 2
    for response, model in zip(responses, models):
        assert model["span_parents"] == [response["span_id"]]
        if transport == "http" and response is followup:
            assert "tools" not in model["metadata"]
            assert model["metadata"]["tool_choice"] == "none"
            assert response["metadata"]["tools"]  # The final builder removed these.
        else:
            assert model["metadata"]["tools"] == response["metadata"]["tools"]
            assert model["metadata"]["tool_choice"] == "auto"
    # One agent turn spans the request, the tool and the follow-up.
    agent_turn = _single_span(logs, "agent_turn")
    assert agent_turn["metadata"]["turn.incomplete"] is False
    for operation in (requester, tool, followup):
        assert operation["metadata"]["turn.id"] == agent_turn["span_id"]
        assert operation["metrics"]["end"] <= agent_turn["metrics"]["end"]
    _assert_all_ended(logs)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_deferred_websocket_speech_captures_each_operation(
    memory_logger, vcr_cassette_dir, monkeypatch, request
):
    """Websocket TTS delivers a reply's audio after run_tts returns, in one context."""
    from braintrust.integrations.versioning import detect_module_version, version_satisfies

    pipecat = pytest.importorskip("pipecat")
    if not version_satisfies(detect_module_version(pipecat, ("pipecat",)), ">=1.16.0"):
        # Without tracing or the recorder, Pipecat 1.3.0's ElevenLabs websocket
        # TTS never lets the EndFrame finish in a pipeline without a transport.
        pytest.skip("ElevenLabs websocket TTS shutdown is qualified on Pipecat 1.16.0")
    _instrument(capture_agent_audio_attachments=True)
    context = _import("pipecat.processors.aggregators.llm_context.LLMContext")(
        messages=[{"role": "user", "content": "Reply with exactly: Private words. More words."}]
    )
    path = Path(vcr_cassette_dir) / "test_deferred_websocket_speech_captures_each_operation.ws.json"
    async with _WebsocketCassette(path, monkeypatch, request.config):
        await _run_text_pipeline([_openai_llm(), _elevenlabs_websocket_tts()], [context], until="TTSStoppedFrame")
    logs = memory_logger.pop()
    # Both sentences stream into the reply's one ElevenLabs context, whose audio
    # is a single generation: one model child with all text sent and its audio.
    synthesis, model = _single_span(logs, "tts"), _single_span(logs, "pipecat.tts")
    assert model["span_parents"] == [synthesis["span_id"]]
    assert model["metadata"]["provider"] == "elevenlabs"
    assert "Private words." in model["input"]["prompt"] and "More words." in model["input"]["prompt"]
    assert synthesis["metrics"]["start"] <= model["metrics"]["start"] <= model["metrics"]["end"]
    assert model["output"]["content"][0]["file"]["byte_size"] > 44
    assert not _spans_named(logs, "agent_speech")
    _assert_no_errors(logs)
    _assert_all_ended(logs)


@pytest.mark.asyncio
@pytest.mark.parametrize("layout", ["bare", "bare_undrained", "native_turn", "nested_native_turn"])
async def test_provider_response_parent_survives_delayed_observation(memory_logger, vcr, monkeypatch, layout):
    from braintrust.integrations.openai import OpenAIIntegration

    drain = layout != "bare_undrained"
    context = _private_words_context()
    processors = [_openai_llm()]
    if layout == "nested_native_turn":
        # The model runs inside a nested pipeline, upstream of the aggregator.
        processors = [_import("pipecat.pipeline.pipeline.Pipeline")(processors)]
    native_turn = layout.endswith("native_turn")
    if native_turn:
        processors.extend(
            [
                _openai_tts(),
                _import("pipecat.processors.aggregators.llm_response_universal.LLMAssistantAggregator")(context),
            ]
        )
    # Tracing scopes execution through public service APIs only: private
    # execution hooks on instances and on segmented STT stay native.
    SegmentedSTT = _import("pipecat.services.stt_service.SegmentedSTTService")
    private = [(processors[-1], "_trigger_assistant_turn_stopped")] if native_turn else []
    if layout != "nested_native_turn":
        private.append((processors[0], "_process_context"))
    originals = [getattr(type(obj), name) for obj, name in private]
    segment_frames = vars(SegmentedSTT).get("_push_segment_frames")

    _instrument(capture_audio_attachments=False)
    OpenAIIntegration.setup()
    observed = _observe_response_end(monkeypatch, delay_start=True, stall_start=not drain)

    async def converse(send):
        await send(
            _frames().LLMContextFrame(context),
            until=_frames().TTSStoppedFrame if native_turn else _frames().LLMFullResponseEndFrame,
        )
        if drain:
            await asyncio.wait_for(observed.wait(), 5)

    cassette = "bare" if layout == "bare_undrained" else layout
    with vcr.use_cassette(f"test_provider_response_parent_survives_delayed_observation[{cassette}].yaml"):
        await _run_frame_sequence(processors, converse)
    for (obj, name), original in zip(private, originals):
        assert name not in vars(obj) and getattr(type(obj), name) is original
    assert vars(SegmentedSTT).get("_push_segment_frames") is segment_frames
    logs = memory_logger.pop()
    wrapper, model = _single_span(logs, "llm_response"), _single_span(logs, "Chat Completion")
    assert model["span_parents"] == [wrapper["span_id"]]
    assert model["metrics"]["tokens"] > 0
    assert set(wrapper["metrics"]) == {"start", "end"}
    parent = _single_span(logs, "agent_turn" if native_turn else "session")
    assert wrapper["span_parents"] == [parent["span_id"]]
    if native_turn:
        assert parent["metadata"]["turn.incomplete"] is False
    if not drain:
        # The observer never handled the start; the service's exit still ends it.
        assert wrapper["metadata"]["contrib.pipecat.incomplete"] is True
    _assert_all_ended(logs)


@pytest.mark.asyncio
@pytest.mark.parametrize("dispatcher", ["frame", "generator"])
async def test_custom_tts_dispatch_is_not_a_known_native_route(memory_logger, vcr, dispatcher):
    from braintrust.integrations.openai import OpenAIIntegration
    from braintrust.integrations.pipecat._compat import executing_client

    Native = _import("pipecat.services.openai.tts.OpenAITTSService")

    class FrameDispatch(Native):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)

    class GeneratorDispatch(Native):
        async def tts_process_generator(self, context_id, generator):
            await super().tts_process_generator(context_id, generator)

    _instrument(capture_audio_attachments=False)
    OpenAIIntegration.setup()
    Custom = FrameDispatch if dispatcher == "frame" else GeneratorDispatch
    service = Custom(api_key=os.environ["OPENAI_API_KEY"], settings=Native.Settings(model="tts-1", voice="alloy"))
    with vcr.use_cassette("test_synthesis_without_output_transport_is_not_playback_and_respects_customizers.yaml"):
        await _run_text_pipeline(
            [service], [lambda: [_frames().TTSSpeakFrame("Private words.")]], until="TTSStoppedFrame"
        )
    logs = memory_logger.pop()
    # An inherited run_tts alone cannot prove what an application dispatcher
    # executes. Natural SDK children still trace the SDK work that did run.
    assert executing_client(service, "tts") == (False, None)
    wrapper, model = _single_span(logs, "tts"), _single_span(logs, "Speech")
    assert model["span_parents"] == [wrapper["span_id"]]
    assert not _spans_named(logs, "pipecat.tts")
    _assert_all_ended(logs)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_bedrock_llm_is_owned_by_the_bedrock_integration(memory_logger, monkeypatch):
    """Pipecat's Bedrock service calls aiobotocore, which the Bedrock integration traces."""
    from braintrust.integrations.bedrock_runtime import BedrockRuntimeIntegration

    # Pipecat 1.3.0's Bedrock service uses aioboto3, which this session does not install.
    bedrock = pytest.importorskip("pipecat.services.aws.llm", exc_type=ImportError)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_REGION", os.environ.get("AWS_REGION", "us-east-1"))
    if os.environ.get("CI") or not os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
        # Playback signs requests with placeholder credentials; nothing is sent.
        for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
            monkeypatch.setenv(name, "testing")
    _instrument(capture_audio_attachments=False)
    BedrockRuntimeIntegration.setup()
    Service = bedrock.AWSBedrockLLMService
    llm = Service(settings=Service.Settings(model="us.amazon.nova-lite-v1:0", max_tokens=20))
    await _run_text_pipeline([llm], [_private_words_context()])

    logs = memory_logger.pop()
    response = _single_span(logs, "llm_response")
    models = [row for row in logs if row["span_attributes"].get("type") == "llm"]
    # Exactly one model span, the provider integration's; no Pipecat duplicate.
    assert len(models) == 1 and models[0]["span_parents"] == [response["span_id"]]
    assert models[0]["context"]["span_origin"]["instrumentation"]["name"] != "pipecat-auto"
    assert models[0]["metrics"]["prompt_tokens"] > 0
    _assert_no_errors(logs)
    _assert_all_ended(logs)
