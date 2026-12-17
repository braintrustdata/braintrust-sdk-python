import contextlib
import gzip
import json
import os
import subprocess
import time
from pathlib import Path

import google.genai as genai
import pytest
from braintrust import logger
from braintrust.integrations.google_genai import setup_genai
from braintrust.integrations.google_genai.tracing import _extract_interaction_usage_metrics, _serialize_contents
from braintrust.integrations.test_utils import assert_service_tiers, verify_autoinstrument_script
from braintrust.integrations.utils import _extract_google_usage_metadata_metrics
from braintrust.integrations.versioning import detect_module_version, version_satisfies
from braintrust.logger import Attachment
from braintrust.span_types import SpanTypeAttribute
from braintrust.test_helpers import find_span_by_name, find_spans_by_type, init_test_logger
from google.genai import types
from google.oauth2.credentials import Credentials


try:
    from google.genai import interactions
except ImportError:
    interactions = None

_needs_interactions = pytest.mark.skipif(
    interactions is None or tuple(int(p) for p in genai.__version__.split(".")[:2]) < (2, 0),
    reason="current Interactions API requires the google-genai 2.0+ wire schema",
)
from google.genai.client import Client


PROJECT_NAME = "test-genai-app"
VERTEX_RECORDING_PROJECT_ENV = "BRAINTRUST_GOOGLE_GENAI_VERTEX_PROJECT"
VERTEX_CASSETTE_PROJECT = "test-project"
MODEL = "gemini-2.5-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"
REASONING_MODEL = "gemini-3.5-flash-lite"
TOOL_MODEL = "gemini-3.5-flash-lite"
INTERACTIONS_MODEL = REASONING_MODEL
GENERATED_AUDIO_MODEL = "gemini-3.8-flash-lite-tts"
GENERATED_IMAGE_MODEL = "gemini-3.1-flash-lite-image"
FIXTURES_DIR = Path(__file__).parent.parent.parent / "fixtures"
TINY_PNG_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="
TINY_WAV_BASE64 = "UklGRiQAAABXQVZFZm10IBAAAAABAAEAgD4AAAB9AAACABAAZGF0YQAAAAA="


def _v1beta_client():
    """Client pinned to the Developer API ``v1beta`` surface.

    google-genai 3.0 switched the Developer API default to ``v1``, which rejects
    tools, system instructions, thinking, speech config, code execution, cached
    content, and parts of the Interactions API ("... is not enabled for api
    version v1. Use api version v1beta instead."). ``v1beta`` was the default
    before 3.0, so older matrix versions keep requesting the same URLs.
    """
    return Client(http_options=types.HttpOptions(api_version="v1beta"))


_GENAI_VERSION = detect_module_version(genai, ("google.genai",))
_needs_genai_3_4 = pytest.mark.skipif(
    not version_satisfies(_GENAI_VERSION, ">=3.4"), reason="requires google-genai 3.4+"
)
# ``types.ServiceTier`` / ``GenerateContentConfig.service_tier`` were added
# after google-genai 1.30.0; older SDKs cannot request a tier.
_HAS_GENERATE_CONTENT_SERVICE_TIER = hasattr(types, "ServiceTier")
NEEDS_GENERATE_CONTENT_SERVICE_TIER = pytest.mark.skipif(
    not _HAS_GENERATE_CONTENT_SERVICE_TIER,
    reason="google-genai too old for GenerateContentConfig.service_tier",
)
SERVICE_TIER_MODEL = "gemini-2.5-flash-lite"
# ``interactions.create(cache_control=...)`` arrived in google-genai 3.9 together
# with this type.
_needs_interaction_cache_control = pytest.mark.skipif(
    not hasattr(interactions, "CreateModelInteractionCacheControlParam"),
    reason="google-genai too old for interactions cache_control",
)


def _sanitize_media_body(value):
    if isinstance(value, dict):
        sanitized = {
            key: (
                TINY_PNG_BASE64 if key == "bytesBase64Encoded" and isinstance(val, str) else _sanitize_media_body(val)
            )
            for key, val in value.items()
        }
        inline_data = sanitized.get("inlineData")
        if isinstance(inline_data, dict) and isinstance(inline_data.get("data"), str):
            mime_type = inline_data.get("mimeType")
            if isinstance(mime_type, str) and mime_type.startswith("image/"):
                inline_data["data"] = TINY_PNG_BASE64
            elif isinstance(mime_type, str) and mime_type.startswith("audio/"):
                inline_data["data"] = TINY_WAV_BASE64
        # Interactions API media content: {"type": "image", "mime_type": ..., "data": <base64>}
        mime_type = sanitized.get("mime_type")
        if (
            sanitized.get("type") == "image"
            and isinstance(sanitized.get("data"), str)
            and isinstance(mime_type, str)
            and mime_type.startswith("image/")
        ):
            sanitized["data"] = TINY_PNG_BASE64
        return sanitized
    if isinstance(value, list):
        return [_sanitize_media_body(item) for item in value]
    return value


def _sanitize_media_payload(payload):
    if not payload:
        return payload

    is_bytes = isinstance(payload, bytes)
    is_gzipped = is_bytes and payload[:2] == b"\x1f\x8b"
    raw_payload = gzip.decompress(payload) if is_gzipped else payload
    if is_bytes:
        raw_payload = raw_payload.decode("utf-8")

    try:
        parsed = json.loads(raw_payload)
    except Exception:
        return payload

    sanitized = _sanitize_media_body(parsed)
    if sanitized == parsed:
        return payload

    sanitized_payload = json.dumps(sanitized)
    if not is_bytes:
        return sanitized_payload
    sanitized_bytes = sanitized_payload.encode("utf-8")
    return gzip.compress(sanitized_bytes) if is_gzipped else sanitized_bytes


def _sanitize_media_response(response):
    body = response.get("body", {})
    payload = body.get("string")
    if payload:
        body["string"] = _sanitize_media_payload(payload)
    return response


@pytest.fixture(scope="module")
def vcr_config():
    """Google-specific VCR config - needs to uppercase HTTP methods."""
    record_mode = "none" if (os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS")) else "once"
    vertex_project = os.environ.get(VERTEX_RECORDING_PROJECT_ENV)

    def before_record_request(request):
        # Normalize HTTP method to uppercase for consistency (Google API quirk)
        request.method = request.method.upper()
        request.body = _sanitize_media_payload(request.body)
        if vertex_project and request.uri.startswith("https://aiplatform.googleapis.com/"):
            request.uri = request.uri.replace(f"/projects/{vertex_project}/", f"/projects/{VERTEX_CASSETTE_PROJECT}/")
        return request

    def before_record_response(response):
        return _sanitize_media_response(response)

    return {
        "record_mode": record_mode,
        "decode_compressed_response": True,
        "filter_headers": [
            "authorization",
            "Authorization",
            "x-api-key",
            "x-goog-api-key",
            "x-goog-user-project",
        ],
        "before_record_request": before_record_request,
        "before_record_response": before_record_response,
    }


@pytest.fixture(scope="module", autouse=True)
def setup_wrapper():
    """Setup genai wrapper once for all tests."""
    setup_genai(project_name=PROJECT_NAME)


@pytest.fixture
def memory_logger():
    init_test_logger(PROJECT_NAME)
    with logger._internal_with_memory_background_logger() as bgl:
        yield bgl


# Helper to assert metrics are valid
def _assert_metrics_are_valid(metrics, start=None, end=None):
    assert metrics["tokens"] > 0
    assert metrics["prompt_tokens"] > 0
    assert metrics["completion_tokens"] > 0
    if start and end:
        assert start <= metrics["start"] <= metrics["end"] <= end
    else:
        assert metrics["start"] <= metrics["end"]


def _assert_timing_metrics_are_valid(metrics, start=None, end=None):
    assert metrics["duration"] >= 0
    if start and end:
        assert start <= metrics["start"] <= metrics["end"] <= end
    else:
        assert metrics["start"] <= metrics["end"]


def get_weather(location: str, unit: str = "celsius") -> str:
    """Get the current weather for a location.

    Args:
        location: The city and state, e.g. San Francisco, CA
        unit: The unit of temperature (celsius or fahrenheit)
    """
    return f"22 degrees {unit} and sunny in {location}"


def _has_function_call(responses):
    """True if any response/chunk has function_calls or automatic_function_calling_history."""
    return any(
        getattr(r, "function_calls", None) or getattr(r, "automatic_function_calling_history", None) for r in responses
    )


def _assert_tool_use_span(span, start, end):
    assert span["metadata"]["model"] == TOOL_MODEL
    assert span["metadata"]["provider"] == "google"
    assert span["metadata"]["tools"], "tools should be surfaced on metadata.tools"
    assert "get_weather" in str(span["metadata"]["tools"])
    assert "tools" not in (span["input"].get("config") or {}), "tools should not leak into input.config"
    assert "Paris" in str(span["input"]) or "weather" in str(span["input"])
    assert span["output"]
    _assert_metrics_are_valid(span["metrics"], start, end)


def _assert_embed_span(span, start, end):
    assert span["metadata"]["model"] == EMBEDDING_MODEL
    assert "RETRIEVAL_DOCUMENT" in str(span["input"])
    assert "This is a test" in str(span["input"])
    assert span["output"]["embedding_length"] == 32
    assert span["output"]["embeddings_count"] == 2
    _assert_timing_metrics_are_valid(span["metrics"], start, end)


def _assert_attachment_part(part, *, content_type, filename):
    if content_type.startswith("image/"):
        assert "image_url" in part
        assert "url" in part["image_url"]
        attachment = part["image_url"]["url"]
    else:
        assert "file" in part
        assert "file_data" in part["file"]
        assert part["file"]["filename"] == filename
        attachment = part["file"]["file_data"]

    assert isinstance(attachment, Attachment)
    assert attachment.reference["type"] == "braintrust_attachment"
    assert attachment.reference["content_type"] == content_type
    assert attachment.reference["filename"] == filename
    assert attachment.reference["key"]
    return attachment


def _assert_binary_not_logged(span, binary_data):
    span_str = str(span).lower()
    assert binary_data[:8].hex() not in span_str


def _modality_token_count(details, modality):
    return sum(
        detail.token_count or 0
        for detail in details or []
        if getattr(detail.modality, "value", detail.modality) == modality
    )


def _serialized_modality_details(details):
    return [detail.model_dump(exclude_none=True) for detail in details or []]


# Test 1: Basic Completion
@pytest.mark.skipif(
    not hasattr(genai.models.Models, "_generate_content_with_continuation"),
    reason="installed Google GenAI SDK does not support automatic continuation",
)
@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("vcr_cassette_name", ["test_automatic_continuation"])
async def test_automatic_continuation(memory_logger, mode, vcr_cassette, vcr_cassette_name):
    """A continued generation is traced as one merged model response."""
    client = Client()
    kwargs = dict(
        model="gemini-4-carbon",
        contents=(
            "Write a complete graduate textbook on algebraic geometry, with detailed proofs and exercises for each "
            "chapter. Continue for at least 100 pages without summarizing or stopping early."
        ),
        config=types.GenerateContentConfig(
            max_output_tokens=65536,
            thinking_config=types.ThinkingConfig(thinking_level="high"),
        ),
    )
    if mode == "sync":
        response = client.models.generate_content(**kwargs)
    else:
        response = await client.aio.models.generate_content(**kwargs)

    assert len(vcr_cassette.responses) == 2
    first_response = json.loads(vcr_cassette.responses[0]["body"]["string"])
    assert first_response["candidates"][0]["finishReason"] == "CONTINUATION"
    spans = memory_logger.pop()
    assert len(spans) == 1
    assert spans[0]["span_attributes"]["type"] == "llm"
    assert spans[0]["metadata"]["model"] == "gemini-4-carbon"
    assert spans[0]["metadata"]["provider"] == "google"
    assert spans[0]["context"]["span_origin"]["instrumentation"]["name"] == "google-genai-auto"
    assert spans[0]["metrics"]["tokens"] == response.usage_metadata.total_token_count
    assert spans[0]["output"]["candidates"][0]["content"] == response.candidates[0].content.model_dump(
        exclude_none=True
    )


@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    ["sync", "stream", "async", "async_stream"],
)
async def test_basic_completion(memory_logger, mode):
    """Test basic text completion in sync and async modes."""
    assert not memory_logger.pop()

    client = Client()
    start = time.time()

    if mode == "sync":
        response = client.models.generate_content(
            model=MODEL,
            contents="What is the capital of France?",
            config=types.GenerateContentConfig(
                max_output_tokens=100,
            ),
        )
        text = response.text
    elif mode == "stream":
        stream = client.models.generate_content_stream(
            model=MODEL,
            contents="What is the capital of France?",
            config=types.GenerateContentConfig(
                max_output_tokens=100,
            ),
        )
        text = ""
        for chunk in stream:
            if chunk.text:
                text += chunk.text
    elif mode == "async":
        response = await client.aio.models.generate_content(
            model=MODEL,
            contents="What is the capital of France?",
            config=types.GenerateContentConfig(
                max_output_tokens=100,
            ),
        )
        text = response.text
    elif mode == "async_stream":
        stream = await client.aio.models.generate_content_stream(
            model=MODEL,
            contents="What is the capital of France?",
            config=types.GenerateContentConfig(
                max_output_tokens=100,
            ),
        )
        text = ""
        async for chunk in stream:
            if chunk.text:
                text += chunk.text

    end = time.time()

    # Verify response contains expected content
    assert "Paris" in text

    # Verify logging
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["context"]["span_origin"]["instrumentation"]["name"] == "google-genai-auto"
    assert span["metadata"]["model"] == MODEL
    assert span["metadata"]["provider"] == "google"
    assert "What is the capital of France?" in str(span["input"])
    assert span["output"]
    assert "Paris" in str(span["output"])
    _assert_metrics_are_valid(span["metrics"], start, end)
    # Fresh responses report a tier even when the SDK cannot request one.
    assert_service_tiers(span["metadata"], served="standard")


async def _start_text_stream(client, mode):
    kwargs = {
        "model": MODEL,
        "contents": "What is the capital of France?",
        "config": types.GenerateContentConfig(max_output_tokens=100),
    }
    if mode == "async":
        return await client.aio.models.generate_content_stream(**kwargs)
    return client.models.generate_content_stream(**kwargs)


async def _consume_text_stream(stream, mode):
    text = ""
    if mode == "async":
        async for chunk in stream:
            if chunk.text:
                text += chunk.text
    else:
        for chunk in stream:
            if chunk.text:
                text += chunk.text
    return text


@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("parent_wraps", ["creation", "consumption"])
async def test_stream_completion_parent(memory_logger, mode, parent_wraps):
    """A stream span is parented to the span active when the stream was created, not when it is consumed."""
    assert not memory_logger.pop()

    client = Client()
    with logger.start_span(name="stream_parent") if parent_wraps == "creation" else contextlib.nullcontext():
        stream = await _start_text_stream(client, mode)
    with logger.start_span(name="stream_parent") if parent_wraps == "consumption" else contextlib.nullcontext():
        text = await _consume_text_stream(stream, mode)

    assert "Paris" in text
    spans = memory_logger.pop()
    stream_span = find_span_by_name(spans, "generate_content_stream")
    if parent_wraps == "creation":
        assert stream_span["span_parents"] == [find_span_by_name(spans, "stream_parent")["span_id"]]
    else:
        assert stream_span.get("span_parents") is None


@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_embed_content(memory_logger, mode):
    assert not memory_logger.pop()

    client = Client()
    start = time.time()
    kwargs = {
        "model": EMBEDDING_MODEL,
        "contents": ["This is a test", "This is another test"],
        "config": types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=32,
        ),
    }
    if mode == "async":
        response = await client.aio.models.embed_content(**kwargs)
    else:
        response = client.models.embed_content(**kwargs)
    end = time.time()

    assert response.embeddings
    assert len(response.embeddings) == 2
    assert response.embeddings[0].values
    assert len(response.embeddings[0].values) == 32

    spans = memory_logger.pop()
    assert len(spans) == 1
    _assert_embed_span(spans[0], start, end)


@pytest.fixture
def batch_embedding_client(request, vertex):
    client_options = {}
    if vertex:
        project = VERTEX_CASSETTE_PROJECT
        token = "vcr-playback-token"
        if request.config.getoption("--vcr-record") == "all":
            project = os.environ[VERTEX_RECORDING_PROJECT_ENV]
            # Refresh outside the recorded request so authentication traffic stays out of the cassette.
            token = subprocess.check_output(
                ["gcloud", "auth", "application-default", "print-access-token"], text=True
            ).strip()
        client_options = {
            "vertexai": True,
            "credentials": Credentials(token=token),
            "project": project,
            "location": "global",
            "http_options": types.HttpOptions(api_version="v1"),
        }
    with Client(**client_options) as client:
        yield client


@_needs_genai_3_4
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "vertex",
    [
        pytest.param(False, id="developer", marks=pytest.mark.vcr(cassette_name="test_embed_content_batch_usage")),
        pytest.param(True, id="vertex", marks=pytest.mark.vcr(cassette_name="test_embed_content_batch_usage_vertex")),
    ],
)
async def test_embed_content_batch_usage(memory_logger, mode, batch_embedding_client):
    kwargs = {
        "model": "gemini-embedding-2",
        "contents": [types.Content(parts=[types.Part(text=text)]) for text in ("This is a test", "Another test")],
        "config": types.EmbedContentConfig(output_dimensionality=32),
    }
    if mode == "async":
        async with batch_embedding_client.aio as async_client:
            response = await async_client.models.embed_content(**kwargs)
    else:
        response = batch_embedding_client.models.embed_content(**kwargs)

    assert len(response.embeddings) == 2
    assert all(embedding.statistics is None for embedding in response.embeddings)
    assert response.usage_metadata.prompt_token_count > 0

    (span,) = find_spans_by_type(memory_logger.pop(), SpanTypeAttribute.LLM)
    assert span["metrics"]["prompt_tokens"] == response.usage_metadata.prompt_token_count
    assert span["metrics"]["tokens"] == response.usage_metadata.prompt_token_count


def test_inline_data_decodes_base64_when_a_file_has_the_same_name(tmp_path, monkeypatch):
    data = "aGVsbG8="
    monkeypatch.chdir(tmp_path)
    (tmp_path / data).write_bytes(b"file contents")

    [part] = _serialize_contents([{"inlineData": {"data": data, "mimeType": "application/octet-stream"}}])

    assert part["file"]["file_data"].data == b"hello"


@pytest.mark.vcr
@pytest.mark.parametrize(
    "fixture_name,mime_type,filename,prompt",
    [
        ("test-image.png", "image/png", "file.png", "What color is this image?"),
        ("test-document.pdf", "application/pdf", "file.pdf", "What is in this document?"),
    ],
    ids=["image", "document"],
)
def test_binary_input(memory_logger, fixture_name, mime_type, filename, prompt):
    """Verify image and document inputs are traced as attachments instead of raw bytes."""
    assert not memory_logger.pop()

    binary_data = (FIXTURES_DIR / fixture_name).read_bytes()

    client = Client()
    start = time.time()
    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(data=binary_data, mime_type=mime_type),
            types.Part.from_text(text=prompt),
        ],
        config=types.GenerateContentConfig(
            max_output_tokens=150,
        ),
    )
    end = time.time()

    assert response.text

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["metadata"]["model"] == MODEL
    contents = span["input"]["contents"]
    assert len(contents) == 2
    _assert_attachment_part(contents[0], content_type=mime_type, filename=filename)
    assert contents[1] == {"text": prompt}
    _assert_binary_not_logged(span, binary_data)
    assert span["output"]
    _assert_metrics_are_valid(span["metrics"], start, end)


@pytest.mark.vcr
def test_audio_input_usage(memory_logger):
    """Map Google prompt-side audio modality details to prompt_audio_tokens."""
    assert not memory_logger.pop()

    audio_data = (FIXTURES_DIR / "test_audio.wav").read_bytes()
    client = Client()
    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Part.from_bytes(data=audio_data, mime_type="audio/wav"),
            types.Part.from_text(text="Describe this audio in five words or less."),
        ],
        config=types.GenerateContentConfig(max_output_tokens=100),
    )

    assert response.text
    assert response.usage_metadata
    expected_audio_tokens = _modality_token_count(response.usage_metadata.prompt_tokens_details, "AUDIO")
    assert expected_audio_tokens > 0

    spans = memory_logger.pop()
    assert len(spans) == 1
    assert spans[0]["metrics"]["prompt_audio_tokens"] == expected_audio_tokens
    assert "prompt_cached_audio_tokens" not in spans[0]["metrics"]


@pytest.mark.parametrize("cached_audio", [None, 0, 5])
def test_cached_audio_usage_metadata(cached_audio):
    details = [types.ModalityTokenCount(modality="TEXT", token_count=3)]
    if cached_audio is not None:
        details.append(types.ModalityTokenCount(modality="AUDIO", token_count=cached_audio))
    usage = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=20,
        cached_content_token_count=3 + (cached_audio or 0),
        prompt_tokens_details=[types.ModalityTokenCount(modality="AUDIO", token_count=10)],
        cache_tokens_details=details,
    )

    metrics = _extract_google_usage_metadata_metrics(usage)

    assert metrics == {
        "prompt_tokens": 20,
        "prompt_audio_tokens": 10,
        "prompt_cached_tokens": 3 + (cached_audio or 0),
        **({"prompt_cached_audio_tokens": cached_audio} if cached_audio is not None else {}),
    }


@pytest.mark.vcr
def test_image_input_wrapped_in_content(memory_logger):
    """Verify binary Parts inside a Content wrapper are traced as attachments.

    This is a regression test for the case where the user passes a
    ``types.Content(parts=[Part.from_bytes(...), ...])`` instead of a flat
    list of Part objects.  Previously the Content object was returned
    un-serialized, leaking raw bytes into the logged span.
    """
    assert not memory_logger.pop()

    image_data = (FIXTURES_DIR / "test-image.png").read_bytes()

    client = Client()
    start = time.time()
    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part.from_bytes(data=image_data, mime_type="image/png"),
                    types.Part.from_text(text="What color is this image?"),
                ],
            ),
        ],
        config=types.GenerateContentConfig(
            max_output_tokens=150,
        ),
    )
    end = time.time()

    assert response.text

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["metadata"]["model"] == MODEL

    # The contents list should contain one serialized Content dict.
    contents = span["input"]["contents"]
    assert len(contents) == 1
    content = contents[0]
    assert content["role"] == "user"
    assert len(content["parts"]) == 2

    # Binary part must be an attachment, not raw bytes.
    _assert_attachment_part(content["parts"][0], content_type="image/png", filename="file.png")
    assert content["parts"][1] == {"text": "What color is this image?"}
    _assert_binary_not_logged(span, image_data)
    assert span["output"]
    _assert_metrics_are_valid(span["metrics"], start, end)


# Test 3: Tool Use
@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    ["sync", "stream", "async", "async_stream"],
)
async def test_tool_use(memory_logger, mode):
    """Test function calling / tool use in sync and async modes."""
    assert not memory_logger.pop()

    client = _v1beta_client()
    start = time.time()
    has_function_call = False

    if mode == "sync":
        response = client.models.generate_content(
            model=TOOL_MODEL,
            contents="What is the weather like in Paris, France?",
            config=types.GenerateContentConfig(
                tools=[get_weather],
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                max_output_tokens=500,
            ),
        )
        has_function_call = _has_function_call([response])
    elif mode == "stream":
        stream = client.models.generate_content_stream(
            model=TOOL_MODEL,
            contents="What is the weather like in Paris, France?",
            config=types.GenerateContentConfig(
                tools=[get_weather],
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                max_output_tokens=500,
            ),
        )
        chunks = list(stream)
        has_function_call = _has_function_call(chunks)
    elif mode == "async":
        response = await client.aio.models.generate_content(
            model=TOOL_MODEL,
            contents="What is the weather like in Paris, France?",
            config=types.GenerateContentConfig(
                tools=[get_weather],
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                max_output_tokens=500,
            ),
        )
        has_function_call = _has_function_call([response])
    elif mode == "async_stream":
        stream = await client.aio.models.generate_content_stream(
            model=TOOL_MODEL,
            contents="What is the weather like in Paris, France?",
            config=types.GenerateContentConfig(
                tools=[get_weather],
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                max_output_tokens=500,
            ),
        )
        chunks = []
        async for chunk in stream:
            chunks.append(chunk)
        has_function_call = _has_function_call(chunks)

    end = time.time()

    # Verify function call was made
    assert has_function_call, f"Expected function call in {mode} mode but got has_function_call={has_function_call}"

    # Automatic function calling may create multiple spans; check the initial request.
    spans = memory_logger.pop()
    assert len(spans) >= 1
    _assert_tool_use_span(spans[0], start, end)


# Test 4: System Prompt
@pytest.mark.vcr
def test_system_prompt(memory_logger):
    """Test system instruction handling."""
    assert not memory_logger.pop()

    client = _v1beta_client()
    response = client.models.generate_content(
        model=MODEL,
        contents="Tell me about the weather.",
        config=types.GenerateContentConfig(
            system_instruction="You are a pirate. Always respond in pirate speak.",
            max_output_tokens=150,
        ),
    )

    text = response.text
    assert text

    # Verify logging
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["metadata"]["model"] == MODEL
    assert span["input"]
    assert span["output"]
    # Check that system instruction is captured
    assert span["input"]["config"]["system_instruction"] == "You are a pirate. Always respond in pirate speak."


# Test 7: Error Handling
@pytest.mark.vcr
def test_error_handling(memory_logger):
    """Test that errors are properly logged."""
    assert not memory_logger.pop()

    client = Client()
    fake_model = "there-is-no-such-model"

    try:
        client.models.generate_content(
            model=fake_model,
            contents="Hello",
            config=types.GenerateContentConfig(
                max_output_tokens=100,
            ),
        )
    except Exception:
        pass
    else:
        raise Exception("should have raised an exception")

    logs = memory_logger.pop()
    assert len(logs) == 1
    log = logs[0]
    assert log["project_id"] == PROJECT_NAME
    assert log["error"]


@NEEDS_GENERATE_CONTENT_SERVICE_TIER
@pytest.mark.vcr
def test_service_tier(memory_logger):
    """Requested ``config.service_tier`` (as an enum) and the served tier are recorded separately."""
    assert not memory_logger.pop()

    client = Client()
    response = client.models.generate_content(
        model=SERVICE_TIER_MODEL,
        contents="What is the capital of France?",
        config=types.GenerateContentConfig(max_output_tokens=100, service_tier=types.ServiceTier.FLEX),
    )
    assert "Paris" in response.text

    spans = memory_logger.pop()
    assert len(spans) == 1
    metadata = spans[0]["metadata"]
    assert_service_tiers(metadata, requested="flex", served="flex")


@pytest.mark.vcr
def test_prefill(memory_logger):
    """Verify prefilled model context is preserved in traced input."""
    assert not memory_logger.pop()

    client = Client()
    response = client.models.generate_content(
        model=MODEL,
        contents=[
            types.Content(role="user", parts=[types.Part.from_text(text="Write a haiku about coding.")]),
            types.Content(role="model", parts=[types.Part.from_text(text="Here is a haiku:")]),
        ],
        config=types.GenerateContentConfig(
            max_output_tokens=200,
        ),
    )

    assert response.text

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["metadata"]["model"] == MODEL
    assert span["input"]["contents"] == [
        {"role": "user", "parts": [{"text": "Write a haiku about coding."}]},
        {"role": "model", "parts": [{"text": "Here is a haiku:"}]},
    ]
    assert span["output"]


@pytest.mark.vcr
def test_tool_use_with_result(memory_logger):
    """Verify function-response turns are captured in traced conversation history."""
    assert not memory_logger.pop()
    model = TOOL_MODEL

    client = _v1beta_client()

    function = types.FunctionDeclaration(
        name="calculate",
        description="Perform a mathematical calculation",
        parameters_json_schema={
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["add", "subtract", "multiply", "divide"],
                    "description": "The mathematical operation",
                },
                "a": {"type": "number", "description": "First number"},
                "b": {"type": "number", "description": "Second number"},
            },
            "required": ["operation", "a", "b"],
        },
    )
    tool = types.Tool(function_declarations=[function])

    first_response = client.models.generate_content(
        model=model,
        contents="What is 127 multiplied by 49?",
        config=types.GenerateContentConfig(
            tools=[tool],
            max_output_tokens=500,
        ),
    )

    assert first_response.candidates
    assert first_response.function_calls
    tool_call = first_response.function_calls[0]
    assert tool_call.name == "calculate"

    second_response = client.models.generate_content(
        model=model,
        contents=[
            types.Content(role="user", parts=[types.Part.from_text(text="What is 127 multiplied by 49?")]),
            first_response.candidates[0].content,
            types.Content(
                role="user",
                parts=[
                    types.Part.from_function_response(
                        name=tool_call.name,
                        response={"result": 127 * 49},
                    )
                ],
            ),
        ],
        config=types.GenerateContentConfig(
            tools=[tool],
            max_output_tokens=500,
        ),
    )

    assert second_response.text
    assert "6223" in second_response.text.replace(",", "")

    spans = memory_logger.pop()
    assert len(spans) == 2

    first_span, second_span = spans
    assert first_span["metadata"]["model"] == model
    assert "calculate" in str(first_span["metadata"]["tools"])
    assert first_span["output"]

    assert second_span["metadata"]["model"] == model
    assert "calculate" in str(second_span["metadata"]["tools"])
    assert "function_response" in str(second_span["input"])
    assert "6223" in str(second_span["input"])
    assert "6223" in str(second_span["output"]).replace(",", "")


@pytest.mark.vcr
def test_reasoning(memory_logger):
    """Verify reasoning-enabled responses log reasoning metrics across follow-up calls."""
    assert not memory_logger.pop()

    client = _v1beta_client()

    first_prompt = (
        "Look at this sequence: 2, 6, 12, 20, 30. What is the pattern and what would be the formula for the nth term?"
    )
    follow_up_prompt = "Using the pattern you discovered, what would be the 10th term? And can you find the sum of the first 10 terms?"
    reasoning_config = types.GenerateContentConfig(
        max_output_tokens=2048,
        thinking_config=types.ThinkingConfig(include_thoughts=True),
        http_options=types.HttpOptions(extra_body={"generationConfig": {"thinkingConfig": {"thinkingLevel": "high"}}}),
    )

    first_response = client.models.generate_content(
        model=REASONING_MODEL,
        contents=first_prompt,
        config=reasoning_config,
    )
    assert first_response.candidates

    follow_up_response = client.models.generate_content(
        model=REASONING_MODEL,
        contents=[
            types.Content(role="user", parts=[types.Part.from_text(text=first_prompt)]),
            first_response.candidates[0].content,
            types.Content(role="user", parts=[types.Part.from_text(text=follow_up_prompt)]),
        ],
        config=reasoning_config,
    )

    assert follow_up_response.text
    assert "110" in follow_up_response.text
    assert "sum" in follow_up_response.text.lower()

    spans = memory_logger.pop()
    assert len(spans) == 2

    first_span, second_span = spans
    for span, response in zip(spans, (first_response, follow_up_response), strict=True):
        usage_metadata = response.usage_metadata
        assert usage_metadata is not None
        assert span["metadata"]["model"] == REASONING_MODEL
        assert span["input"]["config"]["thinking_config"]["include_thoughts"] is True
        assert span["metrics"]["completion_reasoning_tokens"] == usage_metadata.thoughts_token_count
        assert span["metrics"]["completion_tokens"] == (
            usage_metadata.candidates_token_count + usage_metadata.thoughts_token_count
        )
        assert span["output"]

    assert first_prompt in str(first_span["input"])
    assert follow_up_prompt in str(second_span["input"])


@pytest.mark.vcr
def test_generated_audio_usage(memory_logger):
    """Map Google candidate-side audio modality details to completion_audio_tokens."""
    assert not memory_logger.pop()

    client = _v1beta_client()
    response = client.models.generate_content(
        model=GENERATED_AUDIO_MODEL,
        contents="Read this sentence aloud in a warm voice: Hello and welcome to Braintrust.",
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Kore"),
                )
            ),
        ),
    )

    assert response.candidates
    assert response.usage_metadata
    expected_audio_tokens = _modality_token_count(response.usage_metadata.candidates_tokens_details, "AUDIO")
    assert expected_audio_tokens > 0

    spans = memory_logger.pop()
    assert len(spans) == 1
    assert spans[0]["metrics"]["completion_audio_tokens"] == expected_audio_tokens


@pytest.mark.vcr
def test_generated_image_usage(memory_logger):
    """Map Google candidate-side image modality details to completion_image_tokens."""
    assert not memory_logger.pop()

    client = Client()
    response = client.models.generate_content(
        model=GENERATED_IMAGE_MODEL,
        contents="Generate a simple blue square icon.",
        config=types.GenerateContentConfig(response_modalities=["TEXT", "IMAGE"]),
    )

    assert response.candidates
    assert response.usage_metadata
    expected_image_tokens = _modality_token_count(response.usage_metadata.candidates_tokens_details, "IMAGE")
    assert expected_image_tokens > 0

    spans = memory_logger.pop()
    assert len(spans) == 1
    assert spans[0]["metrics"]["completion_image_tokens"] == expected_image_tokens


def test_interaction_materialization_only_converts_multimodal_payloads():
    """Interaction helpers should only materialize attachments, not re-serialize values."""
    from datetime import datetime
    from enum import Enum

    from braintrust.integrations.google_genai.tracing import _materialize_interaction_value
    from pydantic import BaseModel

    class Mode(Enum):
        CHAT = "chat"

    class InteractionPayload(BaseModel):
        created_at: datetime
        mode: Mode
        media: dict[str, object]

    created_at = datetime(2024, 1, 2, 3, 4, 5)
    materialized = _materialize_interaction_value(
        InteractionPayload(
            created_at=created_at,
            mode=Mode.CHAT,
            media={
                "type": "image",
                "data": TINY_PNG_BASE64,
                "mime_type": "image/png",
                "caption": None,
            },
        )
    )

    assert materialized["created_at"] == created_at
    assert materialized["mode"] is Mode.CHAT
    assert materialized["media"]["caption"] is None
    assert isinstance(materialized["media"]["data"], Attachment)
    assert materialized["media"]["image_url"]["url"] is materialized["media"]["data"]


def test_interaction_materialization_preserves_pydantic_model_classes():
    from braintrust.integrations.google_genai.tracing import _materialize_interaction_value
    from pydantic import BaseModel

    class ResponseFormat(BaseModel):
        answer: str

    assert _materialize_interaction_value(ResponseFormat) is ResponseFormat


@pytest.mark.vcr
def test_generate_content_stream_code_execution_part_order(memory_logger):
    assert not memory_logger.pop()

    client = _v1beta_client()
    model = TOOL_MODEL
    chunks = list(
        client.models.generate_content_stream(
            model=model,
            contents=(
                "Use the code execution tool to calculate 17 * 19. Include one short sentence before the code, "
                "then give the answer after the code execution result."
            ),
            config=types.GenerateContentConfig(
                tools=[types.Tool(code_execution=types.ToolCodeExecution())],
                temperature=0,
                max_output_tokens=200,
            ),
        )
    )

    raw_parts = [
        part
        for chunk in chunks
        for candidate in getattr(chunk, "candidates", None) or []
        if candidate.index in (None, 0)
        for part in (getattr(getattr(candidate, "content", None), "parts", None) or [])
    ]
    raw_part_kinds = []
    for part in raw_parts:
        field = next(
            (
                field
                for field in ("text", "executable_code", "code_execution_result", "function_call")
                if getattr(part, field, None) is not None
            ),
            None,
        )
        if field is None:
            continue
        kind = "thought" if field == "text" and getattr(part, "thought", None) else field
        if kind in {"text", "thought"} and raw_part_kinds and raw_part_kinds[-1] == kind:
            continue
        raw_part_kinds.append(kind)

    spans = memory_logger.pop()
    assert len(spans) == 1
    logged_parts = spans[0]["output"]["candidates"][0]["content"]["parts"]
    logged_part_kinds = []
    for part in logged_parts:
        field = next(
            (
                field
                for field in ("text", "executable_code", "code_execution_result", "function_call")
                if field in part
            ),
            None,
        )
        if field is None:
            continue
        kind = "thought" if field == "text" and part.get("thought") else field
        if kind in {"text", "thought"} and logged_part_kinds and logged_part_kinds[-1] == kind:
            continue
        logged_part_kinds.append(kind)

    assert {"text", "executable_code", "code_execution_result"}.issubset(raw_part_kinds)
    assert logged_part_kinds == raw_part_kinds


GROUNDING_MODEL = "gemini-3.5-flash-lite"


def _assert_grounding_metadata(span_output):
    """Assert that grounding metadata is present and well-structured in span output."""
    # The grounding_metadata should be present on the first candidate
    candidates = span_output.get("candidates", [])
    assert candidates, "Expected candidates in span output"

    first_candidate = candidates[0]
    grounding = first_candidate.get("grounding_metadata")
    assert grounding is not None, (
        f"Expected grounding_metadata on first candidate, got keys: {list(first_candidate.keys())}"
    )

    # web_search_queries should be a non-empty list of strings
    web_search_queries = grounding.get("web_search_queries")
    assert web_search_queries, "Expected web_search_queries in grounding_metadata"
    assert isinstance(web_search_queries, list)
    assert all(isinstance(q, str) for q in web_search_queries)

    # Newer Gemini grounding responses may include only rendered search entry
    # points and web search queries, without chunks/supports. If chunks/supports
    # are present, verify their shape, but do not require them for all models.
    grounding_chunks = grounding.get("grounding_chunks")
    if grounding_chunks is not None:
        assert isinstance(grounding_chunks, list)

    grounding_supports = grounding.get("grounding_supports")
    if grounding_supports is not None:
        assert isinstance(grounding_supports, list)

    assert grounding_chunks or grounding.get("search_entry_point") or grounding_supports, (
        "Expected grounding metadata to include chunks, search_entry_point, or supports"
    )


def _assert_url_context_metadata(span_output):
    candidates = span_output.get("candidates", [])
    assert candidates, "Expected candidates in span output"

    url_context = candidates[0].get("url_context_metadata")
    assert url_context is not None, f"Expected url_context_metadata, got keys: {list(candidates[0])}"
    url_metadata = url_context.get("url_metadata")
    assert url_metadata, "Expected retrieved URL details in url_context_metadata"
    assert any(item.get("retrieved_url") for item in url_metadata)


@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_url_context_metadata_stream(memory_logger, mode):
    assert not memory_logger.pop()

    client = _v1beta_client()
    kwargs = dict(
        model=GROUNDING_MODEL,
        contents="Summarize the article at https://ai.google.dev/gemini-api/docs/url-context",
        config=types.GenerateContentConfig(
            tools=[types.Tool(url_context=types.UrlContext())],
            max_output_tokens=300,
        ),
    )
    if mode == "async":
        stream = await client.aio.models.generate_content_stream(**kwargs)
        text = "".join([chunk.text or "" async for chunk in stream])
    else:
        text = "".join(chunk.text or "" for chunk in client.models.generate_content_stream(**kwargs))

    assert text
    spans = memory_logger.pop()
    assert len(spans) == 1
    _assert_url_context_metadata(spans[0]["output"])


# Test: Google Search Grounding
@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    ["sync", "stream", "async", "async_stream"],
)
async def test_google_search_grounding(memory_logger, mode):
    """Test that Google Search grounding metadata is captured in span output."""
    assert not memory_logger.pop()

    client = _v1beta_client()
    start = time.time()

    usage_metadata = None
    if mode == "sync":
        response = client.models.generate_content(
            model=GROUNDING_MODEL,
            contents="What is the current population of Tokyo, Japan?",
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
                max_output_tokens=300,
            ),
        )
        text = response.text
        usage_metadata = response.usage_metadata
    elif mode == "stream":
        stream = client.models.generate_content_stream(
            model=GROUNDING_MODEL,
            contents="What is the current population of Tokyo, Japan?",
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
                max_output_tokens=300,
            ),
        )
        text = ""
        for chunk in stream:
            if chunk.text:
                text += chunk.text
            if chunk.usage_metadata:
                usage_metadata = chunk.usage_metadata
    elif mode == "async":
        response = await client.aio.models.generate_content(
            model=GROUNDING_MODEL,
            contents="What is the current population of Tokyo, Japan?",
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
                max_output_tokens=300,
            ),
        )
        text = response.text
        usage_metadata = response.usage_metadata
    elif mode == "async_stream":
        stream = await client.aio.models.generate_content_stream(
            model=GROUNDING_MODEL,
            contents="What is the current population of Tokyo, Japan?",
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
                max_output_tokens=300,
            ),
        )
        text = ""
        async for chunk in stream:
            if chunk.text:
                text += chunk.text
            if chunk.usage_metadata:
                usage_metadata = chunk.usage_metadata

    end = time.time()

    # Verify response contains expected content
    assert text
    assert len(text) > 0

    # Verify logging
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["metadata"]["model"] == GROUNDING_MODEL
    assert "population" in str(span["input"]).lower() or "Tokyo" in str(span["input"])
    assert span["output"]
    _assert_metrics_are_valid(span["metrics"], start, end)
    assert usage_metadata is not None
    assert span["metrics"]["prompt_tokens"] == usage_metadata.prompt_token_count + (
        usage_metadata.tool_use_prompt_token_count or 0
    )
    assert span["metrics"]["completion_tokens"] == usage_metadata.candidates_token_count + (
        usage_metadata.thoughts_token_count or 0
    )
    assert span["metrics"]["tokens"] == (span["metrics"]["prompt_tokens"] + span["metrics"]["completion_tokens"])
    tool_use_details = _serialized_modality_details(usage_metadata.tool_use_prompt_tokens_details)
    if tool_use_details:
        assert span["metadata"]["usage_by_modality"]["tool_use_prompt_tokens_details"] == tool_use_details

    # Verify grounding metadata is captured
    _assert_grounding_metadata(span["output"])


@pytest.mark.vcr
def test_cached_content_usage_metadata(memory_logger):
    """Preserve Google's cache modality details as provider-specific metadata."""
    assert not memory_logger.pop()

    client = _v1beta_client()
    cached_content = client.caches.create(
        model=REASONING_MODEL,
        config=types.CreateCachedContentConfig(
            display_name="braintrust-google-genai-vcr-test",
            contents="The sky is blue because molecules scatter blue light. " * 150,
            ttl="300s",
        ),
    )
    try:
        response = client.models.generate_content(
            model=REASONING_MODEL,
            contents="In one sentence, why is the sky blue?",
            config=types.GenerateContentConfig(cached_content=cached_content.name, max_output_tokens=100),
        )
    finally:
        client.caches.delete(name=cached_content.name)

    assert response.text
    assert response.usage_metadata
    cache_details = _serialized_modality_details(response.usage_metadata.cache_tokens_details)
    assert cache_details

    spans = memory_logger.pop()
    assert len(spans) == 1
    assert spans[0]["metadata"]["usage_by_modality"]["cache_tokens_details"] == cache_details
    assert "prompt_cached_audio_tokens" not in spans[0]["metrics"]


@_needs_interactions
@pytest.mark.parametrize("cached_audio", [None, 0, 5])
def test_interaction_cached_audio_usage(cached_audio):
    details = [interactions.ModalityTokens(modality="text", tokens=3)]
    if cached_audio is not None:
        details.append(interactions.ModalityTokens(modality="audio", tokens=cached_audio))
    usage = interactions.Usage(
        total_input_tokens=20,
        total_cached_tokens=3 + (cached_audio or 0),
        input_tokens_by_modality=[interactions.ModalityTokens(modality="audio", tokens=10)],
        cached_tokens_by_modality=details,
    )
    metrics = {}

    _extract_interaction_usage_metrics(usage, metrics)

    assert metrics == {
        "prompt_tokens": 20,
        "prompt_cached_tokens": 3 + (cached_audio or 0),
        **({"prompt_cached_audio_tokens": cached_audio} if cached_audio is not None else {}),
    }


@_needs_interactions
@pytest.mark.parametrize(
    "input_tokens,tool_use_tokens,expected",
    [(None, None, None), (20, None, 20), (None, 7, 7), (20, 0, 20), (20, 7, 27)],
)
def test_interaction_tool_use_prompt_tokens(input_tokens, tool_use_tokens, expected):
    # Recordings always report both counts; this covers the spec's missing-component-is-zero rule.
    usage = interactions.Usage(total_input_tokens=input_tokens, total_tool_use_tokens=tool_use_tokens)
    metrics = {}

    _extract_interaction_usage_metrics(usage, metrics)

    assert metrics.get("prompt_tokens") == expected
    assert "tool_use_tokens" not in metrics


def _assert_interaction_usage_metrics(span, usage):
    """Check the Interactions usage mapping in the Google Gemini usage metadata spec."""
    metrics = span["metrics"]
    assert metrics["prompt_tokens"] == usage.total_input_tokens + (usage.total_tool_use_tokens or 0)
    assert metrics["completion_tokens"] == (usage.total_output_tokens or 0) + (usage.total_thought_tokens or 0)
    if usage.total_thought_tokens is not None:
        assert metrics["completion_reasoning_tokens"] == usage.total_thought_tokens
    assert metrics["tokens"] == usage.total_tokens
    assert metrics["tokens"] == metrics["prompt_tokens"] + metrics["completion_tokens"]
    assert "tool_use_tokens" not in metrics
    if usage.total_tool_use_tokens is not None:
        assert span["metadata"]["total_tool_use_tokens"] == usage.total_tool_use_tokens


def _interaction_function_tool():
    return interactions.Function(
        type="function",
        name="get_weather",
        description="Get the current weather for a location.",
        parameters={
            "type": "object",
            "properties": {"location": {"type": "string"}},
            "required": ["location"],
        },
    )


def _interaction_outputs(response):
    outputs = getattr(response, "outputs", None)
    if outputs is not None:
        return outputs

    extracted = []
    for step in getattr(response, "steps", []) or []:
        if getattr(step, "type", None) == "thought":
            continue
        if getattr(step, "type", None) == "model_output":
            extracted.extend(getattr(step, "content", []) or [])
        else:
            extracted.append(step)
    return extracted


def _function_result_content(**kwargs):
    cls = getattr(interactions, "FunctionResultContent", None) or getattr(interactions, "FunctionResultStep")
    return cls(**kwargs)


@_needs_interactions
@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_interactions_round_trip(memory_logger, mode):
    assert not memory_logger.pop()

    client = _v1beta_client()
    if mode == "async":
        response = await client.aio.interactions.create(
            model=INTERACTIONS_MODEL, input="What is the capital of France?"
        )
        fetched = await client.aio.interactions.get(response.id, include_input=True)
        deleted = await client.aio.interactions.delete(response.id)
    else:
        response = client.interactions.create(model=INTERACTIONS_MODEL, input="What is the capital of France?")
        fetched = client.interactions.get(response.id, include_input=True)
        deleted = client.interactions.delete(response.id)

    assert response.status == "completed"
    assert fetched.id == response.id
    assert fetched.status == "completed"
    assert deleted in ({}, None)

    spans = memory_logger.pop()
    create_span = find_span_by_name(find_spans_by_type(spans, SpanTypeAttribute.LLM), "interactions.create")
    get_span = find_span_by_name(find_spans_by_type(spans, SpanTypeAttribute.TASK), "interactions.get")
    delete_span = find_span_by_name(find_spans_by_type(spans, SpanTypeAttribute.TASK), "interactions.delete")

    assert create_span["metadata"]["model"] == INTERACTIONS_MODEL
    assert create_span["metadata"]["provider"] == "google"
    assert create_span["metadata"]["interaction_id"] == response.id
    assert create_span["metadata"]["status"] == response.status
    assert "response_mime_type" not in create_span["metadata"]
    assert "response_modalities" not in create_span["metadata"]
    assert create_span["output"]["status"] == "completed"
    assert "Paris" in create_span["output"]["text"]
    _assert_interaction_usage_metrics(create_span, response.usage)

    assert response.service_tier == "standard"
    assert_service_tiers(create_span["metadata"], served="standard")
    # Only the model-call span carries tier metadata.
    assert_service_tiers(get_span["metadata"])

    assert get_span["metadata"]["provider"] == "google"
    assert get_span["input"]["id"] == response.id
    assert get_span["metadata"]["interaction_id"] == response.id
    assert get_span["output"]["status"] == "completed"
    assert "Paris" in get_span["output"]["text"]
    assert "France" in str(get_span["output"]["outputs"])

    assert delete_span["input"]["id"] == response.id
    assert delete_span.get("output") in ({}, None)
    assert delete_span["metrics"]["duration"] >= 0


@_needs_interactions
@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_interactions_create_stream(memory_logger, mode):
    assert not memory_logger.pop()

    client = Client()
    kwargs = dict(model=INTERACTIONS_MODEL, input="Say hi in five words or less.", stream=True)
    if mode == "async":
        events = [event async for event in await client.aio.interactions.create(**kwargs)]
    else:
        events = list(client.interactions.create(**kwargs))

    assert events

    spans = memory_logger.pop()
    create_span = find_span_by_name(find_spans_by_type(spans, SpanTypeAttribute.LLM), "interactions.create")

    assert create_span["metadata"]["model"] == INTERACTIONS_MODEL
    assert create_span["output"]["status"] == "completed"
    assert create_span["output"]["text"]
    assert create_span["metrics"]["time_to_first_token"] >= 0
    final_interaction = next(event.interaction for event in reversed(events) if getattr(event, "interaction", None))
    _assert_interaction_usage_metrics(create_span, final_interaction.usage)
    assert any(
        event_type in create_span["metadata"]["stream_event_types"] for event_type in ("content.start", "step.start")
    )
    assert any(
        event_type in create_span["metadata"]["stream_event_types"]
        for event_type in ("interaction.complete", "interaction.completed")
    )
    assert final_interaction.service_tier == "standard"
    assert_service_tiers(create_span["metadata"], served="standard")


@_needs_interactions
@pytest.mark.vcr
@pytest.mark.parametrize(
    "stream,prompt,location",
    [
        pytest.param(False, "What is the weather like in Paris? Use the tool.", "Paris", id="create"),
        # A long location makes the recording split the streamed arguments across several ``arguments_delta`` events.
        pytest.param(
            True,
            "Use the tool to get the weather for San Francisco, California, United States.",
            "San Francisco, California, United States",
            id="stream_function_call_arguments",
        ),
    ],
)
def test_interactions_tool_call_and_follow_up(memory_logger, stream, prompt, location):
    assert not memory_logger.pop()

    client = _v1beta_client()
    tool = _interaction_function_tool()

    if stream:
        events = list(
            client.interactions.create(
                model=INTERACTIONS_MODEL,
                input=prompt,
                tools=[tool],
                generation_config={"stream_function_call_arguments": True},
                stream=True,
            )
        )
        arguments_deltas = [
            event for event in events if getattr(getattr(event, "delta", None), "type", None) == "arguments_delta"
        ]
        assert len(arguments_deltas) > 1, "recording should split the arguments across several deltas"
        first_interaction = next(
            event.interaction for event in reversed(events) if getattr(event, "interaction", None)
        )
        tool_call = next(
            event.step for event in events if getattr(getattr(event, "step", None), "type", None) == "function_call"
        )
    else:
        first_interaction = client.interactions.create(model=INTERACTIONS_MODEL, input=prompt, tools=[tool])
        tool_call = next(
            output for output in _interaction_outputs(first_interaction) if output.type == "function_call"
        )

    # Local tool work between the two calls should nest under the still-active tool span.
    with logger.start_span(name="nested_tool_work", type=SpanTypeAttribute.TASK) as nested_tool_work:
        nested_tool_work.log(output={"forecast": "sunny"})

    second_response = client.interactions.create(
        model=INTERACTIONS_MODEL,
        previous_interaction_id=first_interaction.id,
        input=[
            _function_result_content(
                type="function_result",
                call_id=tool_call.id,
                name=tool_call.name,
                result={"forecast": "sunny"},
            )
        ],
        tools=[tool],
    )

    assert first_interaction.status == "requires_action"
    assert second_response.status == "completed"
    assert "sunny" in _interaction_outputs(second_response)[-1].text.lower()

    spans = memory_logger.pop()
    llm_spans = find_spans_by_type(spans, SpanTypeAttribute.LLM)
    tool_spans = find_spans_by_type(spans, SpanTypeAttribute.TOOL)

    first_span = next(span for span in llm_spans if span["metadata"]["interaction_id"] == first_interaction.id)
    second_span = next(span for span in llm_spans if span["metadata"]["interaction_id"] == second_response.id)
    tool_span = find_span_by_name(tool_spans, "get_weather")

    assert first_span["output"]["status"] == "requires_action"
    assert first_span["metadata"]["tools"], "interactions tools should be on metadata.tools"
    assert "tools" not in first_span["input"], "tools should not leak into input"
    function_call = next(item for item in first_span["output"]["outputs"] if item.get("type") == "function_call")
    assert function_call["name"] == "get_weather"
    assert function_call["arguments"] == {"location": location}
    assert second_span["metadata"]["previous_interaction_id"] == first_interaction.id
    assert second_span["output"]["status"] == "completed"
    assert "sunny" in second_span["output"]["text"].lower()

    assert tool_span["input"] == {"location": location}
    assert tool_span["span_parents"] == [first_span["span_id"]]
    assert tool_span["output"] == {"forecast": "sunny"}

    nested_span = find_span_by_name(spans, "nested_tool_work")
    assert nested_span["span_parents"] == [tool_span["span_id"]]
    assert tool_span["metrics"]["start"] <= nested_span["metrics"]["start"]
    assert tool_span["metrics"]["end"] >= nested_span["metrics"]["end"]
    assert second_span.get("span_parents") in (None, [])


@_needs_interactions
@pytest.mark.vcr
def test_interactions_code_execution_tool_span(memory_logger):
    assert not memory_logger.pop()

    client = _v1beta_client()
    response = client.interactions.create(
        model=INTERACTIONS_MODEL,
        input="Use code execution to plot y = x**2 for x from 0 to 10 with matplotlib and show the figure.",
        tools=[{"type": "code_execution"}],
    )
    outputs = _interaction_outputs(response)
    code_call = next(output for output in outputs if output.type == "code_execution_call")
    code_result = next(output for output in outputs if output.type == "code_execution_result")

    spans = memory_logger.pop()
    llm_span = find_span_by_name(find_spans_by_type(spans, SpanTypeAttribute.LLM), "interactions.create")
    tool_span = find_span_by_name(find_spans_by_type(spans, SpanTypeAttribute.TOOL), "code_execution_call")

    # Server-side tool spans are logged after the LLM span closes but must still nest under it.
    assert tool_span["span_parents"] == [llm_span["span_id"]]
    assert tool_span["input"]["code"] == code_call.arguments.code
    assert tool_span["metadata"]["call_id"] == code_call.id
    assert tool_span["output"] == code_result.result
    # Code execution reports tool-use prompt tokens outside ``total_input_tokens``.
    assert response.usage.total_tool_use_tokens
    _assert_interaction_usage_metrics(llm_span, response.usage)

    # The plot comes back as image content and must be logged as an attachment, not base64.
    images = [item for item in llm_span["output"]["outputs"] if item.get("type") == "image"]
    assert images
    for image in images:
        assert isinstance(image["data"], Attachment)
        assert image["image_url"]["url"] is image["data"]


@_needs_interactions
@pytest.mark.parametrize("tool_type", ["google_maps", pytest.param("tool_search", marks=_needs_genai_3_4)])
@pytest.mark.vcr
def test_interactions_server_tool_span(memory_logger, tool_type):
    with _v1beta_client() as client:
        if tool_type == "tool_search":
            deferred_tool = _interaction_function_tool()
            deferred_tool.defer_loading = True
            tools = [{"type": "tool_search"}, deferred_tool]
            prompt = "Use the deferred get_weather tool to look up the current weather in Paris."
        else:
            tools = [interactions.GoogleMaps()]
            prompt = "Use Google Maps to find the street address of the Art Gallery of Ontario in Toronto."

        response = client.interactions.create(model="gemini-3.8-flash", input=prompt, tools=tools)
        outputs = _interaction_outputs(response)
        if response.status == "requires_action":
            function_call = next(step for step in outputs if step.type == "function_call")
            client.interactions.create(
                model="gemini-3.8-flash",
                previous_interaction_id=response.id,
                input=[_function_result_content(call_id=function_call.id, name=function_call.name, result="Sunny")],
                tools=tools,
            )

    call = next(step for step in outputs if step.type == f"{tool_type}_call")
    result = next(step for step in outputs if step.type == f"{tool_type}_result")
    assert result.call_id == call.id

    spans = memory_logger.pop()
    llm_span = next(
        span
        for span in find_spans_by_type(spans, SpanTypeAttribute.LLM)
        if span["metadata"]["interaction_id"] == response.id
    )
    _assert_interaction_usage_metrics(llm_span, response.usage)
    tool_span = find_span_by_name(find_spans_by_type(spans, SpanTypeAttribute.TOOL), call.type)
    assert tool_span["span_parents"] == [llm_span["span_id"]]
    assert tool_span["metadata"]["call_id"] == call.id
    assert tool_span["input"] == call.arguments.model_dump(exclude_none=True)
    assert tool_span["output"] == [item.model_dump(exclude_none=True) for item in result.result]


@_needs_interactions
@pytest.mark.vcr
def test_interactions_service_tier(memory_logger):
    """Interactions record request ``service_tier`` and the interaction's reported ``service_tier``."""
    assert not memory_logger.pop()

    client = Client()
    response = client.interactions.create(
        model=INTERACTIONS_MODEL, input="Say hi in five words or less.", service_tier="flex"
    )

    spans = memory_logger.pop()
    create_span = find_span_by_name(find_spans_by_type(spans, SpanTypeAttribute.LLM), "interactions.create")
    assert response.service_tier == "flex"
    assert_service_tiers(create_span["metadata"], requested="flex", served="flex")


@_needs_interaction_cache_control
@pytest.mark.vcr
def test_interactions_cache_control(memory_logger):
    """``cache_control`` passed to ``interactions.create()`` is recorded on the span input."""
    assert not memory_logger.pop()

    client = _v1beta_client()
    response = client.interactions.create(
        model=INTERACTIONS_MODEL, input="Say hi in five words or less.", cache_control={"mode": "off"}
    )
    assert response.status == "completed"

    spans = memory_logger.pop()
    create_span = find_span_by_name(find_spans_by_type(spans, SpanTypeAttribute.LLM), "interactions.create")
    assert create_span["input"]["cache_control"] == {"mode": "off"}
    # Spec: metadata.model comes from the response, and Interactions
    # total_cached_tokens maps to prompt_cached_tokens (reported zeros preserved).
    assert create_span["metadata"]["model"] == response.model
    assert create_span["metadata"]["provider"] == "google"
    assert "cache_control" not in create_span["metadata"]
    assert create_span["metrics"]["prompt_cached_tokens"] == response.usage.total_cached_tokens


class TestAutoInstrumentGoogleGenAI:
    """Tests for auto_instrument() with Google GenAI."""

    def test_auto_instrument_google_genai(self):
        """Test auto_instrument patches Google GenAI and creates spans."""
        verify_autoinstrument_script("test_auto_google_genai.py")
