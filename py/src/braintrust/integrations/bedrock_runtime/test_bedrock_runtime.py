"""Tests for the boto3 Bedrock Runtime integration."""

import base64
import inspect
import json
import os
import time
from pathlib import Path

import pytest
import yaml
from braintrust import Attachment
from braintrust.integrations.bedrock_runtime import setup_bedrock, wrap_bedrock
from braintrust.integrations.bedrock_runtime.patchers import (
    BedrockClientCreatorPatcher,
    BedrockRuntimeClientMethodsPatcher,
)
from braintrust.integrations.bedrock_runtime.tracing import _claude_chunk_has_output
from braintrust.integrations.test_utils import (
    assert_metrics_are_valid,
    assert_service_tiers,
    verify_autoinstrument_script,
)


pytest.importorskip("boto3")
pytest.importorskip("botocore")

import boto3  # noqa: E402
import botocore.client  # noqa: E402


# Match the Java SDK Bedrock test defaults in Bedrock30TestUtils / BraintrustAWSBedrockTest.
AWS_REGION = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "us-east-1"
CONVERSE_MODEL = os.getenv("BRAINTRUST_BEDROCK_CONVERSE_MODEL", "us.amazon.nova-lite-v1:0")
CONVERSE_STREAM_MODEL = os.getenv("BRAINTRUST_BEDROCK_CONVERSE_STREAM_MODEL", "us.amazon.nova-lite-v1:0")
INVOKE_MODEL = os.getenv("BRAINTRUST_BEDROCK_INVOKE_MODEL", "us.amazon.nova-lite-v1:0")


@pytest.fixture
def clean_client_creator():
    original = inspect.getattr_static(botocore.client.ClientCreator, "create_client")
    marker = BedrockClientCreatorPatcher.patch_marker_attr()
    try:
        yield
    finally:
        setattr(botocore.client.ClientCreator, "create_client", original)
        for obj in (botocore.client.ClientCreator, original):
            if hasattr(obj, marker):
                try:
                    delattr(obj, marker)
                except AttributeError:
                    pass


def _bedrock_client():
    return boto3.client("bedrock-runtime", region_name=AWS_REGION)


def _s3_client():
    return boto3.client("s3", region_name=AWS_REGION)


def test_claude_tool_block_start_counts_as_output():
    # The Anthropic wire recording has a tool call. Bedrock carries the same
    # Claude event JSON inside its EventStream frames.
    cassette = Path(__file__).parent.parent / "anthropic/cassettes/latest/test_anthropic_tool_runner[stream-sync].yaml"
    body = yaml.safe_load(cassette.read_text())["interactions"][0]["response"]["body"]["string"]
    events = (json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: "))
    start = next(event for event in events if event.get("content_block", {}).get("type") == "tool_use")
    assert start["content_block"]["input"] == {}
    assert _claude_chunk_has_output(start)


@pytest.mark.vcr(cassette_name="test_wrap_bedrock_invoke_claude_stream")
@pytest.mark.parametrize("drain", [False, True])
def test_wrap_bedrock_invoke_claude_stream(drain, memory_logger, claude_invoke_kwargs):
    client = wrap_bedrock(boto3.client("bedrock-runtime", region_name="us-east-2"))
    response = client.invoke_model_with_response_stream(**claude_invoke_kwargs)
    body = response["body"]
    events = iter(body)
    assert json.loads(next(events)["chunk"]["bytes"])["type"] == "message_start"
    if drain:
        chunks = [json.loads(event["chunk"]["bytes"]) for event in events]
        assert any(chunk.get("delta", {}).get("text") for chunk in chunks)
    body.close()

    (span,) = memory_logger.pop()
    assert span["span_attributes"]["name"] == "bedrock.invoke_model_stream"
    assert span["span_attributes"]["type"] == "llm"
    assert span["metadata"]["provider"] == "bedrock"
    assert span["metadata"]["model"] == "us.anthropic.claude-sonnet-5-5"
    metrics = span["metrics"]
    assert metrics["prompt_tokens"] == 26
    assert metrics["completion_tokens"] == (17 if drain else 6)
    assert metrics["tokens"] == (43 if drain else 32)
    assert metrics["prompt_cached_tokens"] == 0
    assert metrics["prompt_cache_creation_5m_tokens"] == 0
    assert metrics["prompt_cache_creation_1h_tokens"] == 0
    assert "prompt_cache_creation_tokens" not in metrics
    if drain:
        assert metrics["completion_reasoning_tokens"] == 0
        assert metrics["time_to_first_token"] >= 0
    else:
        assert "time_to_first_token" not in metrics


@pytest.mark.vcr
def test_wrap_bedrock_invoke_titan_stream(memory_logger):
    client = wrap_bedrock(boto3.client("bedrock-runtime", region_name="us-east-1"))
    response = client.invoke_model_with_response_stream(
        modelId="amazon.titan-text-lite-v1",
        body=json.dumps(
            {
                "inputText": "Say this is a test",
                "textGenerationConfig": {
                    "maxTokenCount": 10,
                    "temperature": 0.8,
                    "topP": 1,
                    "stopSequences": ["|"],
                },
            }
        ),
    )
    (chunk,) = [json.loads(event["chunk"]["bytes"]) for event in response["body"]]
    assert "usage" not in chunk

    (span,) = memory_logger.pop()
    assert span["span_attributes"]["name"] == "bedrock.invoke_model_stream"
    metrics = span["metrics"]
    assert metrics["prompt_tokens"] == 5
    assert metrics["completion_tokens"] == 10
    assert metrics["tokens"] == 15


def _converse_kwargs(model_id=CONVERSE_MODEL):
    return {
        "modelId": model_id,
        "system": [{"text": "You answer with concise lowercase text."}],
        "messages": [{"role": "user", "content": [{"text": "Say hello in one word."}]}],
        "inferenceConfig": {"maxTokens": 20, "temperature": 0, "topP": 0.9, "stopSequences": ["STOP"]},
    }


def _assert_converse_span(span, *, name: str, start: float, end: float, model_id=CONVERSE_MODEL):
    assert span["span_attributes"]["name"] == name
    assert span["span_attributes"]["type"] == "llm"
    assert span["metadata"]["provider"] == "bedrock"
    assert span["metadata"]["model"] == model_id
    assert span["metadata"]["max_tokens"] == 20
    assert span["metadata"]["temperature"] == 0
    assert span["metadata"]["top_p"] == 0.9
    assert span["metadata"]["stop_sequences"] == ["STOP"]

    assert span["input"][0] == {
        "role": "system",
        "content": [{"type": "text", "text": "You answer with concise lowercase text."}],
    }
    assert span["input"][1] == {
        "role": "user",
        "content": [{"type": "text", "text": "Say hello in one word."}],
    }
    assert span["output"][0]["role"] == "assistant"
    assert span["output"][0]["content"]
    assert span["output"][0]["content"][0]["type"] == "text"
    assert "stop_reason" in span["metadata"]
    assert_metrics_are_valid(span["metrics"], start, end)


# ---------------------------------------------------------------------------
# Local integration boilerplate tests
# ---------------------------------------------------------------------------


def test_wrap_bedrock_returns_non_bedrock_clients_unchanged():
    client = _s3_client()

    assert wrap_bedrock(client) is client
    assert not BedrockRuntimeClientMethodsPatcher.is_patched(None, None, target=client)


def test_wrap_bedrock_is_idempotent():
    client = _bedrock_client()

    assert wrap_bedrock(client) is client
    assert wrap_bedrock(client) is client
    assert BedrockRuntimeClientMethodsPatcher.is_patched(None, None, target=client)


def test_setup_bedrock_wraps_only_new_bedrock_clients(clean_client_creator):
    assert setup_bedrock() is True
    assert setup_bedrock() is True

    bedrock = _bedrock_client()
    s3 = _s3_client()

    assert BedrockRuntimeClientMethodsPatcher.is_patched(None, None, target=bedrock)
    assert not BedrockRuntimeClientMethodsPatcher.is_patched(None, None, target=s3)


# ---------------------------------------------------------------------------
# VCR-backed integration tests
# ---------------------------------------------------------------------------


@pytest.mark.vcr
def test_wrap_bedrock_converse(memory_logger):
    assert not memory_logger.pop()
    client = wrap_bedrock(_bedrock_client())

    start = time.time()
    response = client.converse(**_converse_kwargs())
    end = time.time()

    assert response["output"]["message"]["role"] == "assistant"
    assert response["usage"]["totalTokens"] > 0

    spans = memory_logger.pop()
    assert len(spans) == 1
    _assert_converse_span(spans[0], name="bedrock.converse", start=start, end=end)
    assert spans[0]["metadata"]["endpoint"] == "converse"


@pytest.mark.vcr
def test_wrap_bedrock_converse_stream(memory_logger):
    assert not memory_logger.pop()
    client = wrap_bedrock(_bedrock_client())

    start = time.time()
    response = client.converse_stream(**_converse_kwargs(CONVERSE_STREAM_MODEL))
    chunks = []
    for event in response["stream"]:
        if "contentBlockDelta" in event:
            delta = event["contentBlockDelta"].get("delta", {})
            if "text" in delta:
                chunks.append(delta["text"])
    end = time.time()

    assert "".join(chunks).strip()

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["context"]["span_origin"]["instrumentation"]["name"] == "bedrock-runtime-auto"
    _assert_converse_span(span, name="bedrock.converse-stream", start=start, end=end, model_id=CONVERSE_STREAM_MODEL)
    assert span["metadata"]["endpoint"] == "converse-stream"
    assert span["metadata"]["stream"] is True
    assert span["metrics"]["time_to_first_token"] >= 0


@pytest.mark.vcr
def test_wrap_bedrock_invoke_model_preserves_response_body_and_logs_json(memory_logger):
    assert not memory_logger.pop()
    client = wrap_bedrock(_bedrock_client())
    body = {
        "messages": [{"role": "user", "content": [{"text": "Say hello in one word."}]}],
        "inferenceConfig": {"max_new_tokens": 20, "temperature": 0},
    }

    start = time.time()
    response = client.invoke_model(
        modelId=INVOKE_MODEL,
        body=json.dumps(body),
        contentType="application/json",
        accept="application/json",
    )
    end = time.time()

    # The integration reads the body for tracing and must replace it so user code
    # can still consume the provider response normally.
    response_body = json.loads(response["body"].read())
    assert response_body["output"]["message"]["content"]

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["span_attributes"]["name"] == "bedrock.invoke_model"
    assert span["span_attributes"]["type"] == "llm"
    assert span["metadata"]["provider"] == "bedrock"
    assert span["metadata"]["endpoint"] == "invoke_model"
    assert span["metadata"]["model"] == INVOKE_MODEL
    assert span["input"]["modelId"] == INVOKE_MODEL
    assert span["input"]["body"] == body
    assert span["output"] == response_body
    assert_metrics_are_valid(span["metrics"], start, end)


@pytest.mark.vcr
def test_wrap_bedrock_invoke_model_titan_embedding_logs_token_metrics(memory_logger):
    assert not memory_logger.pop()
    client = wrap_bedrock(_bedrock_client())

    response = client.invoke_model(
        modelId="amazon.titan-embed-text-v2:0",
        body=json.dumps({"inputText": "hello", "dimensions": 256}),
        contentType="application/json",
        accept="application/json",
    )
    response_body = json.loads(response["body"].read())
    assert len(response_body["embedding"]) == 256

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["metrics"]["prompt_tokens"] == 2
    assert span["metrics"]["tokens"] == 2
    # The embedding vector is summarized instead of logged in full.
    assert span["output"] == {"count": 1}


@pytest.mark.vcr
def test_wrap_bedrock_invoke_model_cohere_embedding_summarizes_vectors(memory_logger):
    assert not memory_logger.pop()
    client = wrap_bedrock(_bedrock_client())

    response = client.invoke_model(
        modelId="cohere.embed-english-v3",
        body=json.dumps({"texts": ["hello", "hi"], "input_type": "search_document"}),
        contentType="application/json",
        accept="application/json",
    )
    assert len(json.loads(response["body"].read())["embeddings"]) == 2

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    # Cohere reports no token counts in the body; Bedrock sends them in response headers.
    assert span["metrics"]["prompt_tokens"] == 2
    assert span["output"] == {"count": 2}


# A 1x1 transparent PNG for image tests.
_TINY_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)

# A minimal valid PDF for document tests.
_TINY_PDF_BYTES = (
    b"%PDF-1.1\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
    b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 8 8]>>endobj\n"
    b"xref\n0 4\n0000000000 65535 f\n"
    b"0000000010 00000 n\n0000000053 00000 n\n0000000096 00000 n\n"
    b"trailer<</Size 4/Root 1 0 R>>\nstartxref\n144\n%%EOF"
)


_WEATHER_TOOL = {
    "toolSpec": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "inputSchema": {
            "json": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                },
                "required": ["city"],
            }
        },
    }
}


def _converse_tool_kwargs(model_id=CONVERSE_MODEL):
    return {
        "modelId": model_id,
        "messages": [{"role": "user", "content": [{"text": "What's the weather in Paris? Use the tool."}]}],
        "inferenceConfig": {"maxTokens": 200, "temperature": 0},
        "toolConfig": {
            "tools": [_WEATHER_TOOL],
            "toolChoice": {"tool": {"name": "get_weather"}},
        },
    }


@pytest.mark.vcr
def test_wrap_bedrock_converse_normalizes_tool_config_and_output(memory_logger):
    assert not memory_logger.pop()
    client = wrap_bedrock(_bedrock_client())

    response = client.converse(**_converse_tool_kwargs())

    assert response["output"]["message"]["role"] == "assistant"

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]

    # Tools are normalized to OpenAI shape and live in metadata.
    assert span["metadata"]["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string", "description": "City name"}},
                    "required": ["city"],
                },
            },
        }
    ]
    assert span["metadata"]["tool_choice"] == {"type": "function", "function": {"name": "get_weather"}}
    # No raw Bedrock-shaped copy left behind.
    assert "tool_config" not in span["metadata"]

    # Output tool_use block is normalized.
    content = span["output"][0]["content"]
    tool_uses = [block for block in content if block.get("type") == "tool_use"]
    assert tool_uses, f"expected a tool_use block in {content!r}"
    tool_use = tool_uses[0]
    assert tool_use.get("name") == "get_weather"
    assert "id" in tool_use
    assert isinstance(tool_use.get("input"), dict)


@pytest.mark.vcr
def test_wrap_bedrock_converse_with_image_input_materializes_attachment(memory_logger):
    assert not memory_logger.pop()
    client = wrap_bedrock(_bedrock_client())

    kwargs = {
        "modelId": CONVERSE_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"text": "Describe this image in one word."},
                    {"image": {"format": "png", "source": {"bytes": _TINY_PNG_BYTES}}},
                ],
            }
        ],
        "inferenceConfig": {"maxTokens": 20, "temperature": 0},
    }
    response = client.converse(**kwargs)
    assert response["output"]["message"]["role"] == "assistant"

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]

    parts = span["input"][0]["content"]
    image_part = next(p for p in parts if p.get("type") == "image_url")
    assert image_part["format"] == "png"
    assert isinstance(image_part["image_url"]["url"], Attachment)
    assert image_part["image_url"]["url"].reference["content_type"] == "image/png"
    # No raw bytes hanging around next to the attachment.
    assert "source" not in image_part
    # Original request kwargs are not mutated.
    assert kwargs["messages"][0]["content"][1]["image"]["source"]["bytes"] == _TINY_PNG_BYTES


@pytest.mark.vcr
def test_wrap_bedrock_converse_with_document_input_materializes_attachment(memory_logger):
    assert not memory_logger.pop()
    client = wrap_bedrock(_bedrock_client())
    if "document" not in client.meta.service_model.shape_for("ContentBlock").members:
        pytest.skip("installed botocore does not support Converse document content blocks")

    kwargs = {
        "modelId": CONVERSE_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"text": "Summarize this document."},
                    {
                        "document": {
                            "format": "pdf",
                            "name": "tiny-pdf",
                            "source": {"bytes": _TINY_PDF_BYTES},
                        }
                    },
                ],
            }
        ],
        "inferenceConfig": {"maxTokens": 40, "temperature": 0},
    }
    response = client.converse(**kwargs)
    assert response["output"]["message"]["role"] == "assistant"

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]

    parts = span["input"][0]["content"]
    file_part = next(p for p in parts if p.get("type") == "file")
    assert file_part["format"] == "pdf"
    assert file_part["name"] == "tiny-pdf"
    assert file_part["file"]["filename"] == "tiny-pdf"
    assert isinstance(file_part["file"]["file_data"], Attachment)
    assert file_part["file"]["file_data"].reference["content_type"] == "application/pdf"
    assert "source" not in file_part


# ---------------------------------------------------------------------------
# Service tier metadata
# ---------------------------------------------------------------------------

_SERVICE_TIER = "flex"
# Nova Lite v1 only accepts the "default" tier; Nova 2 Lite also accepts "flex" and "priority".
SERVICE_TIER_MODEL = os.getenv("BRAINTRUST_BEDROCK_SERVICE_TIER_MODEL", "us.amazon.nova-2-lite-v1:0")


def _skip_if_service_tier_unsupported(client, operation: str) -> None:
    input_members = client.meta.service_model.operation_model(operation).input_shape.members
    if "serviceTier" not in input_members:
        pytest.skip(f"installed botocore does not support serviceTier on {operation}")


@pytest.mark.vcr
def test_wrap_bedrock_converse_service_tier(memory_logger):
    assert not memory_logger.pop()
    client = wrap_bedrock(_bedrock_client())
    _skip_if_service_tier_unsupported(client, "Converse")

    kwargs = {**_converse_kwargs(SERVICE_TIER_MODEL), "serviceTier": {"type": _SERVICE_TIER}}
    response = client.converse(**kwargs)

    assert response["serviceTier"]["type"] == _SERVICE_TIER

    spans = memory_logger.pop()
    assert len(spans) == 1
    assert_service_tiers(spans[0]["metadata"], requested=_SERVICE_TIER, served=_SERVICE_TIER)


@pytest.mark.vcr
def test_wrap_bedrock_converse_stream_service_tier(memory_logger):
    assert not memory_logger.pop()
    client = wrap_bedrock(_bedrock_client())
    _skip_if_service_tier_unsupported(client, "ConverseStream")

    response = client.converse_stream(
        **{**_converse_kwargs(SERVICE_TIER_MODEL), "serviceTier": {"type": _SERVICE_TIER}}
    )
    for _ in response["stream"]:
        pass

    spans = memory_logger.pop()
    assert len(spans) == 1
    assert_service_tiers(spans[0]["metadata"], requested=_SERVICE_TIER, served=_SERVICE_TIER)


@pytest.mark.vcr
def test_wrap_bedrock_invoke_model_service_tier(memory_logger):
    assert not memory_logger.pop()
    client = wrap_bedrock(_bedrock_client())
    _skip_if_service_tier_unsupported(client, "InvokeModel")

    response = client.invoke_model(
        modelId=SERVICE_TIER_MODEL,
        body=json.dumps(
            {
                "messages": [{"role": "user", "content": [{"text": "Say hello in one word."}]}],
                "inferenceConfig": {"max_new_tokens": 20, "temperature": 0},
            }
        ),
        contentType="application/json",
        accept="application/json",
        serviceTier=_SERVICE_TIER,
    )
    assert json.loads(response["body"].read())["output"]["message"]["content"]
    # boto3 surfaces the X-Amzn-Bedrock-Service-Tier response header as a top-level string.
    assert response.get("serviceTier") == _SERVICE_TIER

    spans = memory_logger.pop()
    assert len(spans) == 1
    assert_service_tiers(spans[0]["metadata"], requested=_SERVICE_TIER, served=_SERVICE_TIER)


@pytest.mark.vcr
def test_auto_instrument_bedrock_runtime_subprocess():
    verify_autoinstrument_script("test_auto_bedrock_runtime.py", timeout=60)


@pytest.mark.parametrize(
    "output, expected",
    [
        ({"embeddings": {"float": [[0.1, 0.2], [0.3, 0.4]]}}, {"count": 2}),
        (
            {"embeddingsByType": {"binary": [1, 0, 1]}, "inputTextTokenCount": 3},
            {"count": 1},
        ),
        ({"embedding": [0.1, 0.2]}, {"count": 1}),
        ({"embeddings": [[0.1, 0.2]]}, {"count": 1}),
        ({"embeddings": {}}, {"embeddings": {}}),
        ({"message": "text"}, {"message": "text"}),
    ],
)
def test_summarize_embeddings(output, expected):
    from braintrust.integrations.bedrock_runtime.tracing import _summarize_embeddings

    assert _summarize_embeddings(output) == expected
