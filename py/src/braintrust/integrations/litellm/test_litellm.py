import asyncio
import base64
import gc
import inspect
import os
import re
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx
import litellm
import pytest
from braintrust import Attachment, logger
from braintrust.conftest import get_vcr_config, sanitize_generated_images
from braintrust.integrations.litellm import patch_litellm, tracing, wrap_litellm
from braintrust.integrations.test_decisions import (
    DECISIONS_INPUT,
    DECISIONS_MODEL,
    DECISIONS_QUESTIONS,
    assert_decisions_image_span,
    assert_decisions_span,
    decisions_image_input,
)
from braintrust.integrations.test_utils import (
    assert_metrics_are_valid,
    assert_service_tiers,
    verify_autoinstrument_script,
)
from braintrust.integrations.versioning import detect_module_version, version_satisfies
from braintrust.test_helpers import assert_dict_matches, init_test_logger
from litellm.types.llms.openai import ResponsesAPIOptionalRequestParams
from openai import AsyncOpenAI, AsyncStream, OpenAI, Stream


TEST_ORG_ID = "test-org-litellm-py-tracing"
PROJECT_NAME = "test-project-litellm-py-tracing"
# Use the bundled chat model for the legacy recordings.
LEGACY_CASSETTES = os.getenv("BRAINTRUST_TEST_PACKAGE_VERSION") == "1.74.0"
LATEST_TEST_MODEL = "gpt-6-luna"
TEST_MODEL = "gpt-4.1-mini" if LEGACY_CASSETTES else LATEST_TEST_MODEL
TEST_TRANSCRIPTION_MODEL = "gpt-transcribe"
COMPLETION_REASONING_PARAMS = (
    {} if LEGACY_CASSETTES else {"reasoning_effort": "none", "allowed_openai_params": ["reasoning_effort"]}
)
TEST_TEXT_MODEL = "anthropic/claude-haiku-5-5"
TEST_GENERATE_CONTENT_MODEL = "gemini/gemini-2.5-flash-lite"
TEST_PROMPT = "What's 12 + 12?"
TEST_CACHE_MODEL = TEST_TEXT_MODEL
TEST_CACHEABLE_PROMPT = "Braintrust LiteLLM prompt caching regression context. " * 400
TEST_IMAGE_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="
TEST_AUDIO_FILE = os.path.join(os.path.dirname(__file__), "..", "..", "fixtures", "test_audio.wav")
TEST_TRANSCRIPTION_FILE = str(Path(TEST_AUDIO_FILE).with_name("test_speech.wav"))
# Newer LiteLLM forwards Responses ``background_options`` to the provider. It arrives through
# ``**kwargs``, so ``inspect.signature(litellm.responses)`` can't detect it; read the TypedDict.
SUPPORTS_BACKGROUND_OPTIONS = "background_options" in ResponsesAPIOptionalRequestParams.__annotations__


@pytest.fixture(scope="module")
def vcr_config():
    # The LiteLLM 1.103.0 win_amd64 wheel ships its vendored tiktoken rank files
    # with CRLF line endings, so tiktoken's hash check fails and it re-downloads
    # cl100k_base on first use. Let that fetch through rather than record a
    # ~1.7MB blob into every cassette.
    config = get_vcr_config()
    config["ignore_hosts"] = ["openaipublic.blob.core.windows.net"]
    config["filter_query_parameters"] = ["key"]

    def scrub_cloudflare_account(request):
        if request.host == "api.cloudflare.com":
            request.uri = re.sub(r"/accounts/[^/]+/", "/accounts/test-account/", request.uri)
        return request

    config["before_record_request"] = scrub_cloudflare_account
    return config


RERANK_MODEL = "cohere/rerank-english-v3.0"
RERANK_QUERY = "What is the capital of France?"
RERANK_DOCUMENTS = [
    "Paris is the capital of France.",
    "Berlin is the capital of Germany.",
    "Madrid is the capital of Spain.",
]

# Applied to every sync/async pair below. The ``is_async`` param selects the
# async LiteLLM entrypoint (e.g. ``acompletion``) over the sync one; the two
# variants share a single test body and record to ``...[sync]`` / ``...[async]``
# cassettes.
#
# The parametrized tests are plain (non-``async``) functions so the ``sync``
# variant calls LiteLLM with no running event loop, exactly as ordinary
# synchronous callers do -- ``_run``/``_run_stream`` drive the ``async`` variant
# with ``asyncio.run`` instead. Running the sync entrypoints inside a coroutine
# would let LiteLLM take loop-dependent code paths and hide sync-only failures.
sync_async = pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])


def _run(is_async, sync_fn, async_fn, *args, **kwargs):
    """Call ``sync_fn`` directly, or drive ``async_fn`` with ``asyncio.run``."""
    if is_async:
        return asyncio.run(async_fn(*args, **kwargs))
    return sync_fn(*args, **kwargs)


def _run_stream(is_async, sync_fn, async_fn, *args, **kwargs):
    """Open a streaming request and drain it into a list of chunks."""
    if is_async:

        async def _drain():
            stream = await async_fn(*args, **kwargs)
            return [chunk async for chunk in stream]

        return asyncio.run(_drain())
    return list(sync_fn(*args, **kwargs))


def _run_stream_mutating_chunks(is_async, sync_fn, async_fn, *args, **kwargs):
    """Drain a stream while mutating each yielded content delta after capture."""
    if is_async:

        async def _drain():
            stream = await async_fn(*args, **kwargs)
            chunks = []
            content = []
            async for chunk in stream:
                chunks.append(chunk)
                if chunk.choices and chunk.choices[0].delta.content:
                    content.append(chunk.choices[0].delta.content)
                    chunk.choices[0].delta.content = "mutated by consumer"
            return chunks, "".join(content)

        return asyncio.run(_drain())

    chunks = []
    content = []
    for chunk in sync_fn(*args, **kwargs):
        chunks.append(chunk)
        if chunk.choices and chunk.choices[0].delta.content:
            content.append(chunk.choices[0].delta.content)
            chunk.choices[0].delta.content = "mutated by consumer"
    return chunks, "".join(content)


def _image_messages():
    """The request recorded by ``test_litellm_image_input_materializes_attachment``."""
    image_url = f"data:image/png;base64,{TEST_IMAGE_BASE64}"
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What color is this image?"},
                {"type": "image_url", "image_url": {"url": image_url, "detail": "low"}},
            ],
        }
    ]


class _StalledBody(httpx.SyncByteStream, httpx.AsyncByteStream):
    """Passes on the first ``events`` server-sent events of a response, then times out."""

    def __init__(self, body: bytes, events: int) -> None:
        self._events = re.findall(rb".*?\r?\n\r?\n", body, re.DOTALL)[:events]

    def __iter__(self):
        yield from self._events
        raise httpx.ReadTimeout("read timed out")

    async def __aiter__(self):
        for event in self:
            yield event


def _client_stalling_first_stream(is_async, *, after_events):
    """Real OpenAI client whose first response times out mid-body, which a recording can't reproduce."""
    responses = 0

    def stall_first(response, body):
        nonlocal responses
        responses += 1
        stream = _StalledBody(body, after_events) if responses == 1 else httpx.ByteStream(body)
        return httpx.Response(response.status_code, headers=response.headers, stream=stream)

    class Transport(httpx.HTTPTransport):
        def handle_request(self, request):
            response = super().handle_request(request)
            return stall_first(response, response.read())

    class AsyncTransport(httpx.AsyncHTTPTransport):
        async def handle_async_request(self, request):
            response = await super().handle_async_request(request)
            return stall_first(response, await response.aread())

    if is_async:
        return AsyncOpenAI(max_retries=0, http_client=httpx.AsyncClient(transport=AsyncTransport()))
    return OpenAI(max_retries=0, http_client=httpx.Client(transport=Transport()))


def _assert_speech_output_attachment(span) -> None:
    assert span["output"]["type"] == "audio"
    assert span["output"]["audio_size_bytes"] > 0
    attachment = span["output"]["file"]["file_data"]
    assert isinstance(attachment, Attachment)
    assert attachment.reference["content_type"].startswith("audio/")
    assert attachment.reference["filename"].startswith("generated_speech")


@pytest.fixture(autouse=True)
def _patch():
    patch_litellm()


@pytest.fixture
def memory_logger():
    init_test_logger(PROJECT_NAME)
    with logger._internal_with_memory_background_logger() as bgl:
        yield bgl


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "query", "body"])
@sync_async
@pytest.mark.parametrize("stream", [False, True], ids=["blocking", "streaming"])
def test_litellm_image_input_materializes_attachment(memory_logger, is_async, stream):
    """Completion spans capture output, usage, and attachments in every call mode."""
    messages = _image_messages()
    run = _run_stream_mutating_chunks if stream else _run
    start = time.time()
    response = run(
        is_async,
        litellm.completion,
        litellm.acompletion,
        model=TEST_MODEL,
        messages=messages,
        stream=stream,
        **COMPLETION_REASONING_PARAMS,
    )
    end = time.time()
    if stream:
        response, content = response
        assert len(response) > 1
    else:
        content = response.choices[0].message.content
    assert content
    assert messages == _image_messages()
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["context"]["span_origin"]["instrumentation"]["name"] == "litellm-auto"
    assert span["span_attributes"]["name"] == "Completion"
    assert span["span_attributes"]["type"] == "llm"
    assert span["metadata"]["model"] == TEST_MODEL
    assert span["metadata"]["provider"] == "openai"
    if not stream:
        assert_service_tiers(span["metadata"], served="default")
    assert_metrics_are_valid(span["metrics"], start, end)
    assert span["metrics"]["time_to_first_token"] >= 0
    assert span["output"][0]["message"]["content"] == content
    assert span["input"][0]["role"] == "user"
    assert span["input"][0]["content"][0] == messages[0]["content"][0]
    logged_image = span["input"][0]["content"][1]["image_url"]
    assert logged_image["detail"] == "low"
    attachment = logged_image["url"]
    assert isinstance(attachment, Attachment)
    assert attachment.data == base64.b64decode(TEST_IMAGE_BASE64)
    assert attachment.reference["content_type"] == "image/png"


@pytest.mark.vcr(
    cassette_name="test_litellm_image_input_materializes_attachment[streaming-async]",
    allow_playback_repeats=True,
    match_on=["method", "scheme", "host", "port", "path", "query", "body"],
)
@sync_async
def test_litellm_router_falls_back_when_stream_breaks(memory_logger, is_async):
    """litellm.Router only recovers a broken stream that is an instance of LiteLLM's stream class."""
    if not hasattr(litellm.exceptions, "MidStreamFallbackError"):
        pytest.skip("this LiteLLM Router does not fall back when a stream breaks")

    router = litellm.Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": TEST_MODEL, **COMPLETION_REASONING_PARAMS}}
            for name in ("primary", "backup")
        ],
        fallbacks=[{"primary": ["backup"]}],
        num_retries=0,
    )

    chunks = _run_stream(
        is_async,
        router.completion,
        router.acompletion,
        model="primary",
        messages=_image_messages(),
        stream=True,
        client=_client_stalling_first_stream(is_async, after_events=0),
    )

    content = "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices)
    assert content
    failed, fallback = sorted(memory_logger.pop(), key=lambda span: span["metrics"]["start"])
    assert "Timeout" in failed["error"]
    assert "output" not in failed
    assert failed["metrics"]["end"] >= failed["metrics"]["start"]
    assert "error" not in fallback
    assert fallback["output"][0]["message"]["content"] == content
    assert fallback["metrics"]["tokens"] > 0


@pytest.mark.vcr(
    cassette_name="test_litellm_image_input_materializes_attachment[streaming-async]",
    match_on=["method", "scheme", "host", "port", "path", "query", "body"],
)
@sync_async
@pytest.mark.parametrize("consumption", ["close", "drop", "drop_unstarted"])
def test_litellm_completion_streaming_abandoned(memory_logger, is_async, consumption):
    """A completion stream that is not read to its end still ends its span once, with what was read."""
    request = dict(model=TEST_MODEL, messages=_image_messages(), stream=True, **COMPLETION_REASONING_PARAMS)
    caller_span = logger.current_span()

    def has_content(chunk):
        return bool(chunk.choices and chunk.choices[0].delta.content)

    def read_span():
        gc.collect()
        assert logger.current_span() is caller_span
        (span,) = memory_logger.pop()
        return span

    if is_async:

        async def consume():
            stream = await litellm.acompletion(**request)
            assert isinstance(stream, litellm.CustomStreamWrapper)
            content = None
            while consumption != "drop_unstarted" and content is None:
                chunk = await anext(stream)
                content = chunk.choices[0].delta.content if has_content(chunk) else None
            if consumption == "close":
                await stream.aclose()
            del stream
            # Inspect the span before asyncio.run() shuts down async generators.
            return content, read_span()

        content, span = asyncio.run(consume())
    else:
        stream = litellm.completion(**request)
        assert isinstance(stream, litellm.CustomStreamWrapper)
        content = None
        while consumption != "drop_unstarted" and content is None:
            chunk = next(stream)
            content = chunk.choices[0].delta.content if has_content(chunk) else None
        if consumption == "close":
            stream.close()
        del stream
        span = read_span()

    assert "error" not in span
    assert span["metrics"]["end"] >= span["metrics"]["start"]
    if consumption == "drop_unstarted":
        assert "output" not in span
    else:
        assert span["output"][0]["message"]["content"] == content
    gc.collect()
    assert not memory_logger.pop()


def _sanitize_gemini_streaming_audio(response):
    response = get_vcr_config()["before_record_response"](response)
    body = response.get("body", {}).get("string")
    if response["status"]["code"] != 200 or not body:
        return response

    def shorten_audio(match):
        # Keep four PCM samples per recorded chunk, including base64 padding.
        samples = base64.b64decode(match[2], validate=True)[:8]
        return match[1] + base64.b64encode(samples) + match[3]

    encoded = body.encode() if isinstance(body, str) else body
    sanitized = re.sub(rb'("inlineData"\s*:\s*\{[^{}]*?"data"\s*:\s*")([A-Za-z0-9+/=]+)(")', shorten_audio, encoded)
    response["body"]["string"] = sanitized.decode() if isinstance(body, str) else sanitized
    for header in response["headers"]:
        if header.lower() == "content-length":
            response["headers"][header] = [str(len(sanitized))]
    return response


@pytest.mark.vcr(
    cassette_name="test_litellm_streaming_audio",
    filter_query_parameters=["key"],
    before_record_response=_sanitize_gemini_streaming_audio,
    match_on=["method", "scheme", "host", "port", "path", "query", "body"],
)
@sync_async
@pytest.mark.parametrize("capture", [None, "false", "true"], ids=["default", "disabled", "enabled"])
def test_litellm_streaming_audio(memory_logger, is_async, capture, monkeypatch):
    if not version_satisfies(detect_module_version(litellm, ("litellm",)), ">=1.111.0"):
        pytest.skip("Gemini chat audio deltas require LiteLLM >=1.111.0")

    if capture is None:
        monkeypatch.delenv("BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS", raising=False)
    else:
        monkeypatch.setenv("BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS", capture)

    model = "gemini/gemini-3.8-flash-lite-tts"
    chunks = _run_stream(
        is_async,
        litellm.completion,
        litellm.acompletion,
        model=model,
        messages=[{"role": "user", "content": "Read aloud: Hello from Braintrust."}],
        modalities=["audio"],
        audio={"voice": "Kore", "format": "pcm16"},
        stream=True,
        stream_options={"include_usage": True},
    )

    audio_chunks = [
        chunk.choices[0].delta.audio["data"]
        for chunk in chunks
        if chunk.choices and chunk.choices[0].delta.audio and chunk.choices[0].delta.audio.get("data")
    ]
    assert len(audio_chunks) > 1
    expected_audio = b"".join(base64.b64decode(data, validate=True) for data in audio_chunks)
    usage = chunks[-1].usage
    assert usage.completion_tokens_details.audio_tokens > 0

    memory_logger.flush()
    (span,) = memory_logger.pop()
    assert span["span_attributes"]["type"] == "llm"
    assert span["metadata"]["model"] == model
    assert span["metadata"]["provider"] == "gemini"
    assert span["metrics"]["completion_audio_tokens"] == usage.completion_tokens_details.audio_tokens
    assert span["metrics"]["completion_audio_tokens"] <= span["metrics"]["completion_tokens"]
    assert span["metrics"]["time_to_first_token"] >= 0
    audio = span["output"][0]["message"].get("audio", {})
    if capture != "true":
        assert "data" not in audio
        assert not memory_logger.upload_attempts
        return

    assert audio["mime_type"] == "audio/pcm"
    assert audio["audio_size_bytes"] == len(expected_audio)
    (attachment,) = memory_logger.upload_attempts
    assert isinstance(attachment, Attachment)
    assert attachment.reference["content_type"] == "audio/pcm"
    assert audio["data"] == attachment.reference
    assert attachment.data == expected_audio


TEST_SPEECH_MODEL = "openai/gpt-4o-mini-tts"


def _read_speech(is_async: bool, stream: bool, **kwargs) -> bytes:
    """Call LiteLLM speech and read the whole body the way callers do for each mode."""

    async def _async_read() -> bytes:
        response = await litellm.aspeech(stream=stream, **kwargs)
        if not stream:
            return response.content
        # The legacy binary response's aiter_bytes() is a coroutine returning the iterator.
        return b"".join([chunk async for chunk in await response.aiter_bytes()])

    if is_async:
        return asyncio.run(_async_read())
    response = litellm.speech(stream=stream, **kwargs)
    return b"".join(response.iter_bytes()) if stream else response.content


@pytest.mark.parametrize(
    "extra,stream,is_async",
    [
        pytest.param(
            extra,
            stream,
            is_async,
            id=f"{fmt}-{mode}-{flavor}",
            marks=pytest.mark.vcr(
                cassette_name=f"{cassette}[{mode}-{flavor}]",
                match_on=["method", "scheme", "host", "port", "path", "query", "body"],
            ),
        )
        for fmt, extra, cassette in (
            ("mp3", {"response_format": "mp3"}, "test_litellm_speech"),
            # Without ``response_format``, the attachment still gets the provider's audio type.
            ("default", {}, "test_litellm_speech_default_format"),
        )
        for stream, mode in ((False, "blocking"), (True, "streaming"))
        for is_async, flavor in ((False, "sync"), (True, "async"))
    ],
)
def test_litellm_speech(memory_logger, is_async, stream, extra):
    if not version_satisfies(detect_module_version(litellm, ("litellm",)), ">=1.112.0"):
        pytest.skip("speech(stream=True) and OpenAI speech usage require LiteLLM >=1.112.0")

    audio = _read_speech(
        is_async, stream, model=TEST_SPEECH_MODEL, input="Hello from Braintrust.", voice="alloy", **extra
    )
    assert audio

    memory_logger.flush()
    (span,) = memory_logger.pop()
    assert span["span_attributes"]["name"] == "Speech"
    assert span["span_attributes"]["type"] == "llm"
    assert span["input"] == "Hello from Braintrust."
    assert span["output"]["type"] == "audio"
    assert span["output"]["mime_type"] == "audio/mpeg"
    assert span["output"]["audio_size_bytes"] == len(audio)
    (attachment,) = memory_logger.upload_attempts
    assert isinstance(attachment, Attachment)
    assert attachment.reference["filename"].startswith("generated_speech")
    assert attachment.reference["filename"].endswith(".mp3")
    assert attachment.reference["content_type"] == "audio/mpeg"
    assert span["output"]["file"]["file_data"] == attachment.reference
    assert attachment.data == audio
    assert span["metrics"]["prompt_tokens"] > 0
    assert span["metrics"]["completion_tokens"] > 0
    assert span["metrics"]["duration"] >= 0
    if stream:
        assert span["metadata"]["stream"] is True
        assert 0 <= span["metrics"]["time_to_first_token"] <= span["metrics"]["duration"]


@pytest.mark.vcr(
    cassette_name="test_litellm_speech[streaming-sync]",
    match_on=["method", "scheme", "host", "port", "path", "query", "body"],
)
def test_litellm_speech_stream_closed_early_ends_span(memory_logger):
    if not version_satisfies(detect_module_version(litellm, ("litellm",)), ">=1.112.0"):
        pytest.skip("speech(stream=True) requires LiteLLM >=1.112.0")

    response = litellm.speech(
        model=TEST_SPEECH_MODEL,
        input="Hello from Braintrust.",
        voice="alloy",
        response_format="mp3",
        stream=True,
    )
    first = next(response.iter_bytes())
    response.close()

    memory_logger.flush()
    (span,) = memory_logger.pop()
    assert span["metadata"]["stream"] is True
    assert span["output"]["audio_size_bytes"] >= len(first) > 0
    assert "error" not in span


def test_litellm_streaming_audio_transcript_and_timing(memory_logger, monkeypatch, vcr):
    # LiteLLM rejects this recorded OpenAI stream at EOF because it has no finish reason.
    # Replay with OpenAI's client to exercise the tracing wrapper on the real audio deltas.
    cassette = (
        Path(__file__).resolve().parents[1]
        / "openai/cassettes/latest/test_openai_chat_streaming_sync_preserves_audio_attachment.yaml"
    )
    monkeypatch.setenv("BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS", "false")
    elapsed = 0
    monkeypatch.setattr(tracing, "time", SimpleNamespace(time=lambda: elapsed))
    transcripts = []
    audio_id = None
    saw_audio_data = False
    with vcr.use_cassette(str(cassette), record_mode="none"), OpenAI() as client:
        response = client.chat.completions.create(
            model="gpt-audio-1.5",
            messages=[{"role": "user", "content": "Say exactly hello."}],
            modalities=["text", "audio"],
            audio={"voice": "alloy", "format": "pcm16"},
            max_completion_tokens=128,
            temperature=0,
            stream=True,
            stream_options={"include_usage": True},
        )
        span = tracing.start_span(name="Completion")
        stream = tracing._handle_completion_streaming(response, span, elapsed, audio_format="pcm16")
        for index, chunk in enumerate(stream):
            if chunk.choices:
                delta = chunk.choices[0].delta
                audio = delta.model_dump().get("audio") or {}
                if index == 0:
                    assert delta.role == "assistant"
                    assert not delta.content and not audio
                elif index == 1:
                    assert audio["transcript"]
                if transcript := audio.get("transcript"):
                    transcripts.append(transcript)
                audio_id = audio.get("id") or audio_id
                saw_audio_data |= bool(audio.get("data"))
            elapsed += 1

    assert len(transcripts) > 1 and audio_id and saw_audio_data
    memory_logger.flush()
    (logged,) = memory_logger.pop()
    assert logged["metrics"]["time_to_first_token"] == 1
    audio = logged["output"][0]["message"]["audio"]
    assert audio["transcript"] == "".join(transcripts)
    assert audio["id"] == audio_id
    assert "data" not in audio
    assert not memory_logger.upload_attempts


@pytest.mark.vcr
def test_litellm_prompt_caching_metrics(memory_logger) -> None:
    package_version = os.environ.get("BRAINTRUST_TEST_PACKAGE_VERSION", "direct")
    cacheable_prompt = f"{TEST_CACHEABLE_PROMPT}\n\nCache salt: {uuid.uuid4().hex}\n"
    messages = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": cacheable_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
        {"role": "user", "content": "Reply with OK."},
    ]

    response = litellm.completion(
        model=TEST_CACHE_MODEL,
        messages=messages,
        max_tokens=1024,
    )
    assert response.choices[0].message.content

    spans = memory_logger.pop()
    assert len(spans) == 1
    first_metrics = spans[0]["metrics"]
    first_has_ttl_breakdown = (
        "prompt_cache_creation_5m_tokens" in first_metrics or "prompt_cache_creation_1h_tokens" in first_metrics
    )
    first_cache_creation_tokens = (
        first_metrics.get("prompt_cache_creation_5m_tokens", 0)
        + first_metrics.get("prompt_cache_creation_1h_tokens", 0)
        if first_has_ttl_breakdown
        else first_metrics.get("prompt_cache_creation_tokens", 0)
    )

    assert first_cache_creation_tokens > 0
    assert first_metrics["prompt_cached_tokens"] == 0
    if first_has_ttl_breakdown:
        assert "prompt_cache_creation_tokens" not in first_metrics

    second_metrics = None
    for attempt in range(3):
        response = litellm.completion(
            model=TEST_CACHE_MODEL,
            messages=messages,
            max_tokens=1024,
        )
        assert response.choices[0].message.content

        spans = memory_logger.pop()
        assert len(spans) == 1
        second_metrics = spans[0]["metrics"]
        if second_metrics.get("prompt_cached_tokens", 0) > 0:
            break
        if attempt < 2:
            time.sleep(1)

    assert second_metrics is not None
    assert second_metrics["prompt_cached_tokens"] > 0
    second_has_ttl_breakdown = (
        "prompt_cache_creation_5m_tokens" in second_metrics or "prompt_cache_creation_1h_tokens" in second_metrics
    )
    if second_has_ttl_breakdown:
        assert "prompt_cache_creation_tokens" not in second_metrics

    if package_version == "latest":
        assert first_has_ttl_breakdown
        assert second_has_ttl_breakdown

    unsupported_cache_metrics = {
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
        "prompt_cache_write_tokens",
    }
    assert unsupported_cache_metrics.isdisjoint(first_metrics)
    assert unsupported_cache_metrics.isdisjoint(second_metrics)


@pytest.mark.vcr
@sync_async
def test_litellm_text_completion_metrics(memory_logger, is_async) -> None:
    assert not memory_logger.pop()

    start = time.time()
    response = _run(
        is_async,
        litellm.text_completion,
        litellm.atext_completion,
        model=TEST_TEXT_MODEL,
        max_tokens=1024,
        prompt=TEST_PROMPT,
    )
    end = time.time()

    assert response
    assert response.choices[0].text
    assert "24" in response.choices[0].text or "twenty-four" in response.choices[0].text.lower()

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span
    metrics = span["metrics"]
    assert_metrics_are_valid(metrics, start, end)
    assert span["metadata"]["model"] == TEST_TEXT_MODEL
    assert span["metadata"]["provider"] == "anthropic"
    assert TEST_PROMPT in str(span["input"])
    assert "text" in span["output"][0]


@pytest.mark.vcr
@sync_async
def test_litellm_decisions_metrics(memory_logger, is_async):
    if not version_satisfies(detect_module_version(litellm, ("litellm",)), ">=1.105.0"):
        pytest.skip("Decisions requires LiteLLM >=1.105.0")

    model = f"openai/{DECISIONS_MODEL}"
    start = time.time()
    response = _run(
        is_async,
        litellm.decisions,
        litellm.adecisions,
        model,
        DECISIONS_INPUT,
        DECISIONS_QUESTIONS,
        safety_identifier="do-not-log-this-identifier",
    )
    end = time.time()

    assert_decisions_span(
        memory_logger.pop(),
        response,
        name="Decision",
        model=model,
        instrumentation="litellm-auto",
        start=start,
        end=end,
    )


@pytest.mark.parametrize(
    "is_async",
    [
        pytest.param(
            is_async, id=variant, marks=pytest.mark.vcr(cassette_name=f"test_litellm_decisions_metrics[{variant}]")
        )
        for is_async, variant in ((False, "sync"), (True, "async"))
    ],
)
def test_litellm_router_decisions(memory_logger, is_async):
    # litellm.Router reads ``decisions``/``adecisions`` from the ``litellm.decisions``
    # module, not from ``litellm``: patching only the top-level names leaves Router
    # calls untraced. Same request as the direct call above.
    if not version_satisfies(detect_module_version(litellm, ("litellm",)), ">=1.105.0"):
        pytest.skip("Decisions requires LiteLLM >=1.105.0")

    model = f"openai/{DECISIONS_MODEL}"
    router = litellm.Router(model_list=[{"model_name": model, "litellm_params": {"model": model}}])
    start = time.time()
    response = _run(
        is_async,
        router.decisions,
        router.adecisions,
        model=model,
        input=DECISIONS_INPUT,
        questions=DECISIONS_QUESTIONS,
        safety_identifier="do-not-log-this-identifier",
    )
    end = time.time()

    assert_decisions_span(
        memory_logger.pop(),
        response,
        name="Decision",
        model=model,
        instrumentation="litellm-auto",
        start=start,
        end=end,
    )


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "query", "body"])
@sync_async
def test_litellm_decisions_image(memory_logger, is_async):
    if not version_satisfies(detect_module_version(litellm, ("litellm",)), ">=1.105.0"):
        pytest.skip("Decisions requires LiteLLM >=1.105.0")

    messages = decisions_image_input()
    response = _run(
        is_async,
        litellm.decisions,
        litellm.adecisions,
        model=f"openai/{DECISIONS_MODEL}",
        input=messages,
        questions=DECISIONS_QUESTIONS[:1],
    )
    assert_decisions_image_span(memory_logger.pop(), response, messages)


def _assert_decision_media_span(memory_logger, response, model):
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert_dict_matches(span["span_attributes"], {"name": "Decision", "type": "decision"})
    assert span["metadata"] == {"model": model, "provider": model.split("/", 1)[0]}
    assert span["context"]["span_origin"]["instrumentation"]["name"] == "litellm-auto"
    assert span["metrics"]["start"] <= span["metrics"]["end"]
    assert all(span["metrics"][key] >= 0 for key in ("tokens", "prompt_tokens", "completion_tokens"))
    assert span["metrics"]["tokens"] == response.usage.input_tokens + response.usage.output_tokens
    assert span["metrics"]["prompt_tokens"] == response.usage.input_tokens
    assert span["metrics"]["completion_tokens"] == response.usage.output_tokens
    return span


@pytest.mark.vcr(
    cassette_name="test_litellm_decisions_media[decisions-sync]",
    match_on=["method", "scheme", "host", "port", "path", "query", "body"],
)
@pytest.mark.parametrize(
    "is_async,systemone,conversion_fails",
    [
        # Exercise each API and call mode; conversion fallback is shared.
        pytest.param(False, False, False, id="decisions-sync"),
        pytest.param(True, True, False, id="systemone-async"),
        pytest.param(False, False, True, id="conversion-failure"),
    ],
)
def test_litellm_decisions_media(memory_logger, monkeypatch, is_async, systemone, conversion_fails):
    if not version_satisfies(detect_module_version(litellm, ("litellm",)), ">=1.106.0"):
        pytest.skip("Decision audio and video require LiteLLM >=1.106.0")

    from litellm.types.decisions import DecisionsBase64Video

    if conversion_fails:
        from braintrust.integrations.litellm import tracing

        materialize = tracing._materialize_attachment

        def fail_video(value, **kwargs):
            if kwargs.get("mime_type") == "video/mp4":
                raise RuntimeError("attachment conversion failed")
            return materialize(value, **kwargs)

        monkeypatch.setattr(tracing, "_materialize_attachment", fail_video)

    audio_bytes = Path(TEST_AUDIO_FILE).read_bytes()
    video_bytes = (Path(TEST_AUDIO_FILE).parent / "decision-video.mp4").read_bytes()
    audio_url = "data:audio/wav;base64," + base64.b64encode(audio_bytes).decode()
    audio = [audio_url]
    videos = [DecisionsBase64Video(content_type="video/mp4", base64=base64.b64encode(video_bytes).decode())]
    model = "cloudflare/clef-omni"
    instructions = "Does the video show a red background?"
    questions = (
        {"red": {"type": "noul", "instructions": instructions}}
        if systemone
        else [{"type": "predicate", "name": "red", "instructions": instructions}]
    )
    # Use the real account only when recording; playback needs no credentials.
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "test-account")
    response = _run(
        is_async,
        litellm.systemone if systemone else litellm.decisions,
        litellm.asystemone if systemone else litellm.adecisions,
        model,
        "Inspect the supplied audio and video.",
        questions,
        audio=audio,
        videos=videos,
        api_base=f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run",
        api_key=os.getenv("CLOUDFLARE_API_TOKEN", "test-cloudflare-key"),
    )
    span = _assert_decision_media_span(memory_logger, response, model)
    assert set(span["input"]) == {"state", "questions"}
    state = span["input"]["state"]
    assert state["state"] == "Inspect the supplied audio and video."
    if conversion_fails:
        assert state == {
            "state": "Inspect the supplied audio and video.",
            "audio": audio,
            "videos": [video.model_dump() for video in videos],
        }
    else:
        for field, data, content_type in (("audio", audio_bytes, "audio/wav"), ("videos", video_bytes, "video/mp4")):
            attachment = state[field][0]
            assert isinstance(attachment, Attachment)
            assert attachment.data == data
            assert attachment.reference["content_type"] == content_type
    kind = "noul" if systemone else "boolean"
    answer = response.answers["red"].noul if systemone else response.answers[0].probability
    assert span["input"]["questions"] == [{"id": "red", "type": kind, "instructions": instructions}]
    assert span["output"] == {"answers": [{"id": "red", "type": kind, "noul" if systemone else "probability": answer}]}
    assert audio == [audio_url]
    assert base64.b64decode(videos[0].base64) == video_bytes


@pytest.mark.parametrize(
    "media_kind,systemone,is_async",
    [
        pytest.param(
            media_kind,
            systemone,
            is_async,
            id=f"{media_kind}-{'systemone' if systemone else 'decisions'}-{'async' if is_async else 'sync'}",
            marks=pytest.mark.vcr(
                cassette_name=f"test_litellm_decisions_state_media[{cassette_case}]",
                match_on=["method", "scheme", "host", "port", "path", "query", "body"],
            ),
        )
        for media_kind, systemone, is_async, cassette_case in (
            ("images", False, False, "images-decisions-sync"),
            ("assets", False, True, "assets-decisions-async"),
            ("images", True, True, "images-decisions-sync"),
            ("assets", True, False, "assets-decisions-async"),
        )
    ],
)
def test_litellm_decisions_state_media(memory_logger, is_async, systemone, media_kind):
    if not version_satisfies(detect_module_version(litellm, ("litellm",)), ">=1.106.0"):
        pytest.skip("Decisions state media forwarding requires LiteLLM >=1.106.0")

    from litellm.types.decisions import DecisionsAsset, DecisionsBase64Image

    image_bytes = (Path(TEST_AUDIO_FILE).parent / "decision-box.png").read_bytes()
    image_base64 = base64.b64encode(image_bytes).decode()
    image_url = "data:image/png;base64," + image_base64
    state = {"description": "Inspect this image: photo"}
    instructions = "Does the image show a red object?"
    questions = {"red": {"type": "noul", "instructions": instructions}}
    if media_kind == "images":
        model = f"openai/{DECISIONS_MODEL}"
        media = {"images": [image_url, DecisionsBase64Image(content_type="image/png", base64=image_base64)]}
        extra_headers = {}
    else:
        model = "typesafe/jev-1.14.0"
        media = {"assets": {"photo": DecisionsAsset(type="image", format="png", data_base64=image_base64)}}
        extra_headers = {"TypeSafe-Danger-Zone-Images": "true"}
    response = _run(
        is_async,
        litellm.systemone if systemone else litellm.decisions,
        litellm.asystemone if systemone else litellm.adecisions,
        model=model,
        state=state,
        questions=questions,
        extra_headers=extra_headers,
        **media,
    )
    span = _assert_decision_media_span(memory_logger, response, model)
    assert set(span["input"]) == {"state", "questions"}
    assert span["input"]["state"]["state"] == state
    captured = span["input"]["state"][media_kind]
    attachments = captured if media_kind == "images" else captured.values()
    for attachment in attachments:
        assert isinstance(attachment, Attachment)
        assert attachment.data == image_bytes
        assert attachment.reference["content_type"] == "image/png"
    assert span["input"]["questions"] == [{"id": "red", "type": "noul", "instructions": instructions}]
    assert span["output"] == {"answers": [{"id": "red", "type": "noul", "noul": response.answers["red"].noul}]}
    assert state == {"description": "Inspect this image: photo"}
    assert questions == {"red": {"type": "noul", "instructions": instructions}}
    if media_kind == "images":
        assert media["images"][0] == image_url
        assert media["images"][1].base64 == image_base64
    else:
        assert media["assets"]["photo"].data_base64 == image_base64


@pytest.mark.vcr(
    cassette_name="test_litellm_systemone_metrics[async]",
    match_on=["method", "scheme", "host", "port", "path", "query", "body"],
)
@sync_async
def test_litellm_systemone_metrics(memory_logger, is_async):
    if not version_satisfies(detect_module_version(litellm, ("litellm",)), ">=1.105.0"):
        pytest.skip("System One requires LiteLLM >=1.105.0")

    model = f"openai/{DECISIONS_MODEL}"
    questions = {"positive": {"type": "noul", "instructions": "Is the sentiment positive?"}}
    # Wrap the real provider entrypoints without the package-level patch.
    # Repeating setup must still produce exactly one span.
    module = SimpleNamespace(systemone=litellm.systemone.__wrapped__, asystemone=litellm.asystemone.__wrapped__)
    wrap_litellm(module)
    wrap_litellm(module)
    response = _run(is_async, module.systemone, module.asystemone, model, DECISIONS_INPUT, questions)
    span = _assert_decision_media_span(memory_logger, response, model)
    assert span["input"] == {
        "state": DECISIONS_INPUT,
        "questions": [{"id": "positive", **questions["positive"]}],
    }
    assert span["output"] == {
        "answers": [{"id": "positive", "type": "noul", "noul": response.answers["positive"].noul}]
    }


@pytest.mark.vcr(
    cassette_name="test_litellm_systemone_metrics[async]",
    match_on=["method", "scheme", "host", "port", "path", "query", "body"],
)
@sync_async
def test_litellm_router_systemone(memory_logger, is_async):
    # Like ``decisions``, litellm.Router reads ``systemone`` from its submodule.
    if not version_satisfies(detect_module_version(litellm, ("litellm",)), ">=1.105.0"):
        pytest.skip("System One requires LiteLLM >=1.105.0")

    model = f"openai/{DECISIONS_MODEL}"
    questions = {"positive": {"type": "noul", "instructions": "Is the sentiment positive?"}}
    router = litellm.Router(model_list=[{"model_name": model, "litellm_params": {"model": model}}])
    response = _run(
        is_async, router.systemone, router.asystemone, model=model, state=DECISIONS_INPUT, questions=questions
    )
    span = _assert_decision_media_span(memory_logger, response, model)
    assert span["input"] == {
        "state": DECISIONS_INPUT,
        "questions": [{"id": "positive", **questions["positive"]}],
    }


@pytest.mark.parametrize(
    "stream,is_async",
    [
        pytest.param(
            stream,
            is_async,
            id=f"{'streaming' if stream else 'blocking'}-{'async' if is_async else 'sync'}",
            marks=pytest.mark.vcr(cassette_name=cassette_name),
        )
        for stream, is_async, cassette_name in (
            (False, False, "test_litellm_responses_service_tier"),
            (False, True, "test_litellm_responses_metrics[async]"),
            (True, False, "test_litellm_responses_streaming[sync]"),
            (True, True, "test_litellm_responses_streaming[async]"),
        )
    ],
)
def test_litellm_responses(memory_logger, is_async, stream):
    """Reuse the existing blocking/streaming recordings for the Responses API."""
    run = _run_stream if stream else _run
    params = {} if LEGACY_CASSETTES else {"reasoning": {"effort": "low"}}
    if stream:
        params["stream"] = True
    elif is_async:
        params["instructions"] = "Just the number please"
    else:
        params["service_tier"] = "auto"
        if SUPPORTS_BACKGROUND_OPTIONS:
            params["background_options"] = {"completion_window": "soonest"}
    start = time.time()
    response = run(
        is_async,
        litellm.responses,
        litellm.aresponses,
        model=TEST_MODEL,
        input=TEST_PROMPT,
        **params,
    )
    end = time.time()

    if stream:
        assert len(response) > 1
        content = "".join(
            chunk.delta for chunk in response if getattr(chunk, "type", None) == "response.output_text.delta"
        )
    else:
        assert TEST_MODEL in response.model
        content = next(item for item in response.output if item.type == "message").content[0].text
        assert response.service_tier == "default"
    assert "24" in content or "twenty-four" in content.lower()

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    metrics = span["metrics"]
    assert_metrics_are_valid(metrics, start, end)
    assert span["metadata"]["model"] == TEST_MODEL
    assert span["metadata"]["provider"] == "openai"
    assert TEST_PROMPT in str(span["input"])
    assert "24" in str(span["output"]) or "twenty-four" in str(span["output"]).lower()
    if stream:
        assert span["metadata"]["stream"] is True
    # Older LiteLLM drops the requested tier on Responses calls.
    forwards_tier = "service_tier" in inspect.signature(litellm.responses).parameters
    assert_service_tiers(
        span["metadata"], requested=params.get("service_tier") if forwards_tier else None, served="default"
    )
    if "background_options" in params:
        assert span["metadata"]["background_options"] == {"completion_window": "soonest"}


@sync_async
@pytest.mark.parametrize(
    "thinking_budget",
    [
        pytest.param(
            budget,
            id=case,
            marks=pytest.mark.vcr(
                cassette_name=cassette_name,
                match_on=["method", "scheme", "host", "port", "path", "query", "body"],
            ),
        )
        for budget, case, cassette_name in (
            (1024, "success", "test_litellm_generate_content"),
            (128, "bad-request", "test_litellm_generate_content_bad_request"),
        )
    ],
)
def test_litellm_generate_content(memory_logger, is_async, thinking_budget):
    if not hasattr(litellm, "generate_content") or not hasattr(litellm, "agenerate_content"):
        pytest.skip("LiteLLM does not export GenerateContent at the top level")

    contents = [{"role": "user", "parts": [{"text": TEST_PROMPT}]}]
    config = {"temperature": 0, "thinking_config": {"thinking_budget": thinking_budget}}
    module = litellm
    if is_async and thinking_budget == 1024:
        module = SimpleNamespace(agenerate_content=litellm.agenerate_content.__wrapped__)
        wrap_litellm(module)
        wrap_litellm(module)
    call_args = (
        is_async,
        litellm.generate_content,
        module.agenerate_content,
        TEST_GENERATE_CONTENT_MODEL,
        contents,
        config,
    )
    api_key = os.getenv("GEMINI_API_KEY") or os.environ["GOOGLE_API_KEY"]
    if thinking_budget == 128:
        with pytest.raises(litellm.BadRequestError, match="thinking budget"):
            _run(*call_args, api_key=api_key)
        response = None
    else:
        response = _run(*call_args, api_key=api_key)

    [span] = memory_logger.pop()
    assert_dict_matches(span["span_attributes"], {"type": "llm", "name": "generate_content"})
    assert span["input"] == {"model": TEST_GENERATE_CONTENT_MODEL, "contents": contents, "config": config}
    assert_dict_matches(span["metadata"], {"model": TEST_GENERATE_CONTENT_MODEL, "provider": "gemini"})
    assert "api_key" not in span["metadata"]
    assert span["context"]["span_origin"]["instrumentation"]["name"] == "litellm-auto"
    assert span["metrics"]["end"] >= span["metrics"]["start"]
    if response is None:
        assert "thinking budget" in span["error"]
        return

    assert span["output"]["candidates"] == response.candidates
    assert response.candidates[0]["content"]["parts"]
    usage = response.usageMetadata
    metrics = span["metrics"]
    assert metrics["tokens"] == usage["totalTokenCount"]
    assert metrics["prompt_tokens"] == usage["promptTokenCount"]
    assert metrics["completion_tokens"] == usage["candidatesTokenCount"] + usage.get("thoughtsTokenCount", 0)
    assert metrics["completion_reasoning_tokens"] == usage["thoughtsTokenCount"]
    assert metrics["time_to_first_token"] >= 0
    assert_service_tiers(span["metadata"], served="standard")


@pytest.mark.vcr(cassette_name="test_auto_litellm")
@sync_async
def test_litellm_generate_content_adapter(memory_logger, is_async):
    if not hasattr(litellm, "generate_content") or not hasattr(litellm, "agenerate_content"):
        pytest.skip("LiteLLM does not export GenerateContent at the top level")

    response = _run(
        is_async,
        litellm.generate_content,
        litellm.agenerate_content,
        model=f"openai/{LATEST_TEST_MODEL}",
        contents=[{"role": "user", "parts": [{"text": "Say hi"}]}],
        config={"temperature": 1},
    )

    spans = memory_logger.pop()
    assert len(spans) == 2
    by_name = {span["span_attributes"]["name"]: span for span in spans}
    generate = by_name["generate_content"]
    completion = by_name["Completion"]
    assert generate["span_attributes"]["type"] == "task"
    assert generate["output"]["candidates"] == response["candidates"]
    assert "tokens" not in generate["metrics"]
    assert completion["span_attributes"]["type"] == "llm"
    assert completion["span_parents"] == [generate["span_id"]]
    assert completion["metrics"]["tokens"] == response["usageMetadata"]["totalTokenCount"]


@pytest.mark.vcr
@sync_async
def test_litellm_embedding(memory_logger, is_async):
    assert not memory_logger.pop()

    response = _run(
        is_async,
        litellm.embedding,
        litellm.aembedding,
        model="text-embedding-3-small",
        input="This is a test",
    )

    assert response
    assert response.data
    assert response.data[0]["embedding"]

    # Verify spans were created
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span
    assert span["metadata"]["model"] == ("text-embedding-3-small")
    assert span["metadata"]["provider"] == "openai"
    assert "This is a test" in str(span["input"])


@pytest.mark.vcr
@sync_async
def test_litellm_moderation(memory_logger, is_async):
    assert not memory_logger.pop()

    response = _run(
        is_async,
        litellm.moderation,
        litellm.amoderation,
        model="omni-moderation-latest",
        input="This is a test message",
    )

    assert response
    assert response.results

    # Verify spans were created
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span
    assert span["metadata"]["model"] == "omni-moderation-latest"
    assert span["metadata"]["provider"] == "openai"
    assert "This is a test message" in str(span["input"])


@pytest.mark.vcr(
    before_record_response=sanitize_generated_images,
    match_on=["method", "scheme", "host", "port", "path", "query", "body"],
)
@sync_async
def test_litellm_image_generation(memory_logger, is_async):
    assert not memory_logger.pop()

    # Distinct prompts per variant to match the recorded [sync]/[async] cassettes.
    prompt = "A tiny blue square on a white background" if is_async else "A tiny red square on a white background"
    # The 1.74.0 catalog lacks this model. The prefix routes to OpenAI
    # while keeping the model sent to the API identical to the recording.
    model = "openai/gpt-image-2.6-flare" if LEGACY_CASSETTES else "gpt-image-2.6-flare"

    response = _run(
        is_async,
        litellm.image_generation,
        litellm.aimage_generation,
        model=model,
        prompt=prompt,
        size="1024x1024",
    )

    assert response
    assert response.data
    assert response.data[0].b64_json or response.data[0].url

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["metadata"]["model"] == model
    assert span["metadata"]["provider"] == "openai"
    assert span["input"] == prompt
    assert span["output"]["images_count"] == 1
    assert span["metrics"]["duration"] >= 0
    # Only spec'd usage detail metrics; image models report completion_image_tokens.
    assert not {"prompt_image_tokens", "prompt_text_tokens", "completion_text_tokens"} & set(span["metrics"])
    if "completion_tokens" in span["metrics"]:
        assert span["metrics"]["completion_image_tokens"] > 0


# Metric keys the instrumentation spec allows on a streaming image span.
_IMAGE_STREAM_METRIC_KEYS = {
    "start",
    "end",
    "time_to_first_token",
    "prompt_tokens",
    "completion_tokens",
    "tokens",
    "completion_image_tokens",
}
_TINY_PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="


def _sanitize_image_stream_events(response):
    """Replace streamed ``b64_json`` image payloads with a tiny PNG, keeping the SSE event shape."""
    response = sanitize_generated_images(response)
    body = response.get("body", {}).get("string")
    if not body:
        return response
    text = body.decode() if isinstance(body, bytes) else body
    if "b64_json" not in text:
        return response
    sanitized = re.sub(r'"b64_json":\s*"[^"]*"', f'"b64_json":"{_TINY_PNG_B64}"', text)
    response["body"]["string"] = sanitized.encode() if isinstance(body, bytes) else sanitized
    for name in response.get("headers", {}):
        if name.lower() == "content-length":
            response["headers"][name] = [str(len(sanitized.encode()))]
    return response


@pytest.mark.parametrize(
    "is_async",
    [
        pytest.param(
            is_async,
            id=case,
            marks=pytest.mark.vcr(
                cassette_name=f"test_litellm_image_generation_streaming[{case}]",
                before_record_response=_sanitize_image_stream_events,
            ),
        )
        for is_async, case in ((False, "sync"), (True, "async"))
    ],
)
@pytest.mark.parametrize("consumption", ["exhaust", "close"])
def test_litellm_image_generation_streaming(memory_logger, is_async, consumption):
    image_streaming = pytest.importorskip("litellm.images.streaming")
    assert not memory_logger.pop()

    caller_span = logger.current_span()
    prompt = "A tiny green square on a white background"
    request = dict(
        # The provider prefix is stripped before the request, so the response reports a different model string.
        model="openai/gpt-image-2.6-flare",
        prompt=prompt,
        size="1024x1024",
        quality="low",
        stream=True,
        partial_images=1,
    )
    start = time.time()
    if is_async:

        async def consume():
            stream = await litellm.aimage_generation(**request)
            assert isinstance(stream, image_streaming.AsyncImageStream)
            assert logger.current_span() is caller_span
            events = []
            if consumption == "close":
                await stream.aclose()
                return events
            async for event in stream:
                events.append(event)
                # Consumers may drop the image payload once saved; the span must keep its copy.
                event.b64_json = None
            return events

        events = asyncio.run(consume())
    else:
        stream = litellm.image_generation(**request)
        assert isinstance(stream, image_streaming.ImageStream)
        assert logger.current_span() is caller_span
        events = []
        if consumption == "close":
            stream.close()
        else:
            for event in stream:
                events.append(event)
                event.b64_json = None
    end = time.time()

    assert logger.current_span() is caller_span
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert "error" not in span
    assert span["span_attributes"]["name"] == "Image Generation"
    assert span["span_attributes"]["type"] == "llm"
    assert span["context"]["span_origin"]["instrumentation"]["name"] == "litellm-auto"
    assert span["input"] == prompt
    # Spec: metadata.model SHOULD be the model string from the API response.
    assert span["metadata"]["model"] == "gpt-image-2.6-flare"
    assert span["metadata"]["provider"] == "openai"
    assert span["metadata"]["stream"] is True
    assert span["metadata"]["partial_images"] == 1
    metrics = span["metrics"]
    assert start <= metrics["start"] <= metrics["end"] <= end
    assert set(metrics) <= _IMAGE_STREAM_METRIC_KEYS

    output = span["output"]
    assert output["images_count"] == 1
    assert output["size"] == "1024x1024"
    assert output["quality"] == "low"
    (image,) = output["images"]
    assert isinstance(image["image_url"]["url"], Attachment)
    assert image["mime_type"] == f"image/{output['output_format']}"
    assert image["image_size_bytes"] > 0
    # Usage is billed even when the caller closes early; LiteLLM reads the rest of the stream.
    assert metrics["prompt_tokens"] > 0
    assert metrics["completion_tokens"] > 0
    assert metrics["tokens"] == metrics["prompt_tokens"] + metrics["completion_tokens"]
    assert 0 < metrics["completion_image_tokens"] <= metrics["completion_tokens"]
    # The spec has no field for a partial-image count, so it is not logged.
    assert "partial_images_count" not in output

    if consumption == "close":
        # The caller never saw an event, so there is no time to first token.
        assert "time_to_first_token" not in metrics
        return

    partials = [event for event in events if event.type == "image_generation.partial_image"]
    completed = events[-1]
    assert completed.type == "image_generation.completed"
    # The provider may skip partial images for fast generations.
    assert len(partials) + 1 == len(events)
    assert output["output_format"] == completed.output_format
    assert metrics["prompt_tokens"] == completed.usage.input_tokens
    assert metrics["completion_tokens"] == completed.usage.output_tokens
    assert metrics["tokens"] == completed.usage.total_tokens
    assert metrics["completion_image_tokens"] == completed.usage.output_tokens_details["image_tokens"]
    assert 0 <= metrics["time_to_first_token"] <= metrics["end"] - metrics["start"]


@pytest.mark.vcr(
    cassette_name="test_litellm_image_generation[async]",
    before_record_response=sanitize_generated_images,
    match_on=["method", "scheme", "host", "port", "path", "query", "body"],
)
@pytest.mark.asyncio
async def test_litellm_aimage_generation_cancelled(memory_logger):
    assert not memory_logger.pop()
    response_received = asyncio.Event()

    async def pause_response(_response):
        # Hold the replayed response in the HTTP client until the caller cancels.
        response_received.set()
        await asyncio.Future()

    model = "openai/gpt-image-2.6-flare" if LEGACY_CASSETTES else "gpt-image-2.6-flare"
    async with AsyncOpenAI(http_client=httpx.AsyncClient(event_hooks={"response": [pause_response]})) as client:
        attempt = asyncio.create_task(
            litellm.aimage_generation(
                client=client,
                model=model,
                prompt="A tiny blue square on a white background",
                size="1024x1024",
            )
        )
        await asyncio.wait_for(response_received.wait(), timeout=10)
        attempt.cancel()
        with pytest.raises(asyncio.CancelledError):
            await attempt

    (span,) = memory_logger.pop()
    assert span["span_attributes"]["name"] == "Image Generation"
    assert span["metadata"]["cancelled"] is True
    assert "error" not in span
    assert "output" not in span
    assert span["metrics"]["end"] >= span["metrics"]["start"]


@pytest.mark.vcr(filter_post_data_parameters=[("file", "<audio>")])
@sync_async
def test_litellm_transcription(memory_logger, is_async):
    assert not memory_logger.pop()

    # LiteLLM 1.74.0 needs an explicit provider for models outside its bundled catalog.
    model = f"openai/{TEST_TRANSCRIPTION_MODEL}" if LEGACY_CASSETTES else TEST_TRANSCRIPTION_MODEL
    with open(TEST_TRANSCRIPTION_FILE, "rb") as f:
        response = _run(
            is_async,
            litellm.transcription,
            litellm.atranscription,
            model=model,
            file=f,
            response_format="json",
            extra_body={"response_format": "json"},
        )

    assert response
    assert "braintrust" in response.text.lower()

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["metadata"]["provider"] == "openai"
    assert isinstance(span["input"]["file"], Attachment)
    assert span["input"]["file"].reference["filename"] == Path(TEST_TRANSCRIPTION_FILE).name
    assert span["input"]["file"].reference["content_type"] in ("audio/x-wav", "audio/wav")  # OS-dependent
    assert span["output"] == response.text
    assert "seconds" not in span["metrics"]
    assert span["metrics"]["usage_seconds"] == 3
    assert span["metadata"]["contrib.litellm.usage"] == {"type": "duration", "seconds": 3}
    assert span["metadata"]["model"] == TEST_TRANSCRIPTION_MODEL
    if LEGACY_CASSETTES:
        assert getattr(response, "usage", None) is None
    if "languages" in inspect.signature(litellm.transcription).parameters:
        assert span["metadata"]["languages"] == [{"code": "en"}]


@pytest.mark.vcr(
    cassette_name="test_litellm_transcription_streaming", filter_post_data_parameters=[("file", "<audio>")]
)
@sync_async
@pytest.mark.parametrize("consumption", ["exhaust", "context_exit", "close", "drop", "drop_unstarted"])
def test_litellm_transcription_streaming(memory_logger, is_async, consumption):
    if "stream" not in inspect.signature(litellm.transcription).parameters:
        pytest.skip("LiteLLM does not support streaming transcription")

    caller_span = logger.current_span()
    abandoning = consumption in {"drop", "drop_unstarted"}

    def read_span():
        if abandoning:
            gc.collect()
        assert logger.current_span() is caller_span
        (span,) = memory_logger.pop()
        return span

    start = time.time()
    with open(TEST_TRANSCRIPTION_FILE, "rb") as f:
        request = dict(
            model="gpt-transcribe",
            file=f,
            response_format="json",
            stream=True,
        )
        if is_async:

            async def consume():
                stream = await litellm.atranscription(**request)
                assert isinstance(stream, AsyncStream)
                assert logger.current_span() is caller_span
                if consumption == "exhaust":
                    events = [event async for event in stream]
                elif consumption == "context_exit":
                    async with stream as entered:
                        events = [await anext(entered)]
                elif consumption == "close":
                    await stream.close()
                    events = []
                else:
                    events = [await anext(stream)] if consumption == "drop" else []
                    stream = None
                # Inspect the span before asyncio.run() shuts down async generators.
                return stream, events, read_span()

            stream, events, span = asyncio.run(consume())
        else:
            stream = litellm.transcription(**request)
            assert isinstance(stream, Stream)
            assert logger.current_span() is caller_span
            if consumption == "exhaust":
                events = list(stream)
            elif consumption == "context_exit":
                with stream as entered:
                    events = [next(entered)]
                del entered
            elif consumption == "close":
                stream.close()
                events = []
            else:
                events = [next(stream)] if consumption == "drop" else []
                stream = None
            span = read_span()
    end = time.time()

    assert "error" not in span
    assert span["span_attributes"]["name"] == "Transcription"
    assert span["span_attributes"]["type"] == "llm"
    assert span["metadata"]["model"] == "gpt-transcribe"
    assert span["metadata"]["provider"] == "openai"
    assert span["metadata"]["stream"] is True
    assert isinstance(span["input"]["file"], Attachment)
    assert span["context"]["span_origin"]["instrumentation"]["name"] == "litellm-auto"
    metrics = span["metrics"]
    assert start <= metrics["start"] <= metrics["end"] <= end
    if events:
        assert events[0].type == "transcript.text.delta"
        assert 0 <= metrics["time_to_first_token"] <= metrics["end"] - metrics["start"]
    else:
        assert "output" not in span
        assert "time_to_first_token" not in metrics

    if consumption == "exhaust":
        done = events[-1]
        assert done.type == "transcript.text.done"
        assert "braintrust" in done.text.lower()
        assert span["output"] == done.text
        assert "seconds" not in metrics
        assert metrics["usage_seconds"] == done.usage.seconds > 0
        assert span["metadata"]["contrib.litellm.usage"] == {"type": "duration", "seconds": done.usage.seconds}
        assert span["metadata"]["languages"] == [{"code": "en"}]
    else:
        if events:
            assert span["output"] == events[0].delta
        assert "seconds" not in metrics
        assert "usage_seconds" not in metrics
        assert "languages" not in span["metadata"]

    del stream
    gc.collect()
    assert not memory_logger.pop()


@pytest.mark.vcr(
    cassette_name="test_litellm_transcription_streaming",
    allow_playback_repeats=True,
    filter_post_data_parameters=[("file", "<audio>")],
)
def test_litellm_router_cools_down_after_stream_breaks(memory_logger):
    """litellm.Router tracks how a stream ends by replacing its inner iterator, through the traced stream."""
    if "stream" not in inspect.signature(litellm.transcription).parameters:
        pytest.skip("LiteLLM does not support streaming transcription")

    router = litellm.Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": "gpt-transcribe"}, "model_info": {"id": name}}
            for name in ("primary", "backup")
        ],
        fallbacks=[{"primary": ["backup"]}],
        num_retries=0,
        allowed_fails=0,
        cooldown_time=60,
    )
    client = _client_stalling_first_stream(True, after_events=1)

    async def transcribe():
        with open(TEST_TRANSCRIPTION_FILE, "rb") as f:
            return await router.atranscription(
                model="primary", file=f, response_format="json", stream=True, client=client
            )

    async def break_then_retry():
        broken = await transcribe()
        assert broken._hidden_params["model_id"] == "primary"
        with pytest.raises(litellm.Timeout):
            async for _ in broken:
                pass
        # The Router records the failure in the background.
        await asyncio.sleep(0.1)
        retried = await transcribe()
        async for _ in retried:
            pass
        return retried._hidden_params["model_id"]

    assert asyncio.run(break_then_retry()) == "backup"
    broken_span, retried_span = memory_logger.pop()
    assert "Timeout" in broken_span["error"]
    assert "error" not in retried_span


@sync_async
def test_litellm_completion_error(memory_logger, is_async):
    assert not memory_logger.pop()

    # Use a non-existent model to force an error
    fake_model = "non-existent-model"

    with pytest.raises(litellm.BadRequestError) as exc_info:
        _run(
            is_async,
            litellm.completion,
            litellm.acompletion,
            model=fake_model,
            messages=[{"role": "user", "content": TEST_PROMPT}],
            service_tier="flex",
        )

    logs = memory_logger.pop()
    assert len(logs) == 1
    log = logs[0]
    assert log["project_id"] == PROJECT_NAME
    assert log["metadata"]["model"] == fake_model
    # The requested tier is retained on a failed call; no served tier is fabricated.
    assert_service_tiers(log["metadata"], requested="flex")
    assert str(exc_info.value) in log["error"]


@pytest.mark.vcr(
    cassette_name="test_litellm_completion_service_tier",
    allow_playback_repeats=True,
    match_on=["method", "scheme", "host", "port", "path", "query", "body"],
)
@pytest.mark.asyncio
async def test_litellm_acompletion_timeout_then_fallback(memory_logger):
    response_received = asyncio.Event()

    async def pause_response(_response):
        # Hold the first replayed response in the HTTP client until the caller times out.
        response_received.set()
        await asyncio.Future()

    params = {
        "model": TEST_MODEL,
        "messages": [{"role": "user", "content": TEST_PROMPT}],
        "service_tier": "auto",
        **COMPLETION_REASONING_PARAMS,
    }
    async with AsyncOpenAI(http_client=httpx.AsyncClient(event_hooks={"response": [pause_response]})) as client:
        attempt = asyncio.create_task(litellm.acompletion(client=client, **params))
        try:
            await asyncio.wait_for(response_received.wait(), timeout=10)
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(attempt, timeout=0)
        finally:
            attempt.cancel()
            await asyncio.gather(attempt, return_exceptions=True)

    response = await litellm.acompletion(**params)
    assert TEST_MODEL in response.model
    assert response.service_tier == "default"

    failed, fallback = memory_logger.pop()
    assert "CancelledError" in failed["error"]
    assert_service_tiers(failed["metadata"], requested="auto")
    assert failed["metrics"]["end"] >= failed["metrics"]["start"]
    assert not fallback.get("error")
    assert fallback["output"][0]["message"]["content"] == response.choices[0].message.content
    assert_service_tiers(fallback["metadata"], requested="auto", served="default")


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_litellm_async_parallel_requests(memory_logger):
    """Test multiple parallel async requests."""
    assert not memory_logger.pop()

    # Create multiple prompts
    prompts = [f"What is {i} + {i}?" for i in range(3, 6)]

    # Run requests in parallel
    tasks = [
        litellm.acompletion(
            model=TEST_MODEL,
            **COMPLETION_REASONING_PARAMS,
            messages=[{"role": "user", "content": prompt}],
        )
        for prompt in prompts
    ]

    # Wait for all to complete
    results = await asyncio.gather(*tasks)

    # Check all results
    assert len(results) == 3
    for result in results:
        assert result.choices[0].message.content

    # Check that all spans were created
    spans = memory_logger.pop()
    assert len(spans) == 3

    # Verify each span has proper data
    for i, span in enumerate(spans):
        assert span["metadata"]["model"] == TEST_MODEL
        assert span["metadata"]["provider"] == "openai"
        assert prompts[i] in str(span["input"])
        assert_metrics_are_valid(span["metrics"])


@pytest.mark.vcr
def test_litellm_tool_calls(memory_logger):
    """Test tool calls with LiteLLM."""
    assert not memory_logger.pop()

    # Define tools that can be called
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather for a location",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string", "description": "The location to get weather for"}},
                    "required": ["location"],
                },
            },
        },
    ]

    start = time.time()
    response = litellm.completion(
        model=TEST_MODEL,
        **COMPLETION_REASONING_PARAMS,
        messages=[{"role": "user", "content": "What's the weather in New York?"}],
        tools=tools,
        temperature=0,
    )
    end = time.time()

    assert response
    assert response.choices

    # Verify spans were created
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]

    # Validate the span structure
    assert_dict_matches(
        span,
        {
            "span_attributes": {"type": "llm", "name": "Completion"},
            "metadata": {
                "model": TEST_MODEL,
                "provider": "openai",
                "tools": lambda tools_list: (
                    len(tools_list) == 1
                    and any(tool.get("function", {}).get("name") == "get_weather" for tool in tools_list)
                ),
            },
            "input": lambda inp: "What's the weather in New York?" in str(inp),
            "metrics": lambda m: assert_metrics_are_valid(m, start, end) is None,
        },
    )


@pytest.mark.vcr
def test_litellm_openrouter_no_booleans_in_metrics(memory_logger):
    """Reproduce issue #1357: OpenRouter returns is_byok boolean in usage.

    Makes a real litellm.completion call via OpenRouter. The response includes
    `is_byok: true` in usage, which must be filtered out of metrics to avoid
    a 400 from the Braintrust API.
    """
    import os

    assert not memory_logger.pop()

    start = time.time()
    response = litellm.completion(
        model=f"openrouter/openai/{LATEST_TEST_MODEL}",
        reasoning_effort="none",
        allowed_openai_params=["reasoning_effort"],
        messages=[{"role": "user", "content": "What is 2+2? Reply with just the number."}],
        max_tokens=10,
        api_key=os.environ.get("OPENROUTER_API_KEY", "fake-key"),
    )
    end = time.time()

    assert response
    assert response.choices[0].message.content

    spans = memory_logger.pop()
    assert len(spans) == 1
    metrics = spans[0]["metrics"]
    metadata = spans[0]["metadata"]
    assert "api_key" not in metadata
    assert metadata["provider"] == "openrouter"

    for key, value in metrics.items():
        assert not isinstance(value, bool)
    assert "is_byok" not in metrics


@pytest.mark.vcr
@sync_async
def test_litellm_rerank(memory_logger, is_async):
    assert not memory_logger.pop()

    start = time.time()
    response = _run(
        is_async,
        litellm.rerank,
        litellm.arerank,
        model=RERANK_MODEL,
        query=RERANK_QUERY,
        documents=RERANK_DOCUMENTS,
        top_n=2,
    )
    end = time.time()

    assert response
    assert response.results
    assert len(response.results) == 2
    # Paris should rank first for "capital of France".
    assert response.results[0]["index"] == 0

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["span_attributes"]["name"] == "Rerank"
    assert span["span_attributes"]["type"] == "llm"
    assert span["metadata"]["provider"] == "cohere"
    assert span["metadata"]["model"] == RERANK_MODEL
    assert span["metadata"]["top_n"] == 2
    assert span["metadata"]["document_count"] == 3
    assert span["input"] == {"query": RERANK_QUERY, "documents": RERANK_DOCUMENTS}

    assert isinstance(span["output"], list)
    assert len(span["output"]) == 2
    assert span["output"][0]["index"] == 0
    assert isinstance(span["output"][0]["relevance_score"], float)
    # Document payload must not leak into the span output.
    for entry in span["output"]:
        assert set(entry.keys()) == {"index", "relevance_score"}

    metrics = span["metrics"]
    assert metrics["start"] >= start
    assert metrics["end"] <= end
    assert metrics["end"] >= metrics["start"]
    assert metrics["duration"] >= 0
    # Cohere rerank bills in search_units.
    assert metrics.get("search_units") == 1


def test_litellm_parse_rerank_metrics_from_meta():
    """Unit-level sanity check for ``_parse_rerank_metrics``.

    LiteLLM rerank responses follow Cohere's shape: usage lives under
    ``meta.billed_units`` and ``meta.tokens``.  ``billed_units`` wins when
    both are present.
    """
    from braintrust.integrations.litellm.tracing import _parse_rerank_metrics

    response = {
        "meta": {
            "billed_units": {
                "input_tokens": 7,
                "output_tokens": 3,
                "search_units": 1,
            },
            "tokens": {
                "input_tokens": 999,
                "output_tokens": 999,
            },
        }
    }
    metrics = _parse_rerank_metrics(response)
    # billed_units overrides the matching fields in tokens.
    assert metrics["prompt_tokens"] == 7
    assert metrics["completion_tokens"] == 3
    assert metrics["search_units"] == 1
    # derived total when no total_tokens is reported.
    assert metrics["tokens"] == 10

    # meta.billed_units alone also yields a derived total.
    metrics2 = _parse_rerank_metrics({"meta": {"billed_units": {"search_units": 1}}})
    assert metrics2 == {"search_units": 1}


class TestAutoInstrumentLiteLLM:
    """Tests for auto_instrument() with LiteLLM."""

    def test_auto_instrument_litellm(self):
        """Test auto_instrument patches LiteLLM, creates spans, and uninstrument works."""
        verify_autoinstrument_script("test_auto_litellm.py")

    def test_manual_wrap_litellm_router(self):
        """wrap_litellm(litellm) and setup(target=litellm) trace Router Decisions with one span each."""
        verify_autoinstrument_script("test_manual_wrap_litellm_router.py")

    def test_setup_with_litellm_target_traces_router_decisions_once(self):
        """setup(target=litellm) wraps the submodule attributes, not the top-level names a second time."""
        verify_autoinstrument_script("test_manual_wrap_litellm_setup_target.py")
