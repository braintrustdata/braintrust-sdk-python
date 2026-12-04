import asyncio
import base64
import binascii
import inspect
import os
import struct
import sys
import tempfile
import time
import zlib

import openai
import pytest
from braintrust import Attachment, logger, wrap_openai
from braintrust.conftest import sanitize_generated_images
from braintrust.integrations.openai import OpenAIIntegration
from braintrust.integrations.openai.tracing import (
    RAW_RESPONSE_HEADER,
    ChatCompletionWrapper,
    EmbeddingWrapper,
    ModerationWrapper,
    ResponseWrapper,
    _materialize_logged_file_input,
    _parse_metrics_from_usage,
    _process_attachments_in_chat_output,
)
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
from braintrust.integrations.utils import _try_to_dict
from braintrust.integrations.versioning import version_satisfies
from braintrust.span_types import SpanTypeAttribute
from braintrust.test_helpers import assert_dict_matches, init_test_logger
from openai import AsyncOpenAI
from openai._types import NOT_GIVEN, Omit
from packaging.version import Version
from pydantic import BaseModel


TEST_ORG_ID = "test-org-openai-py-tracing"
PROJECT_NAME = "test-project-openai-py-tracing"
TEST_MODEL = "gpt-6-luna"
RESPONSES_TOOL_MODEL = "gpt-6-luna"
# Chat Completions tools require reasoning disabled; low Responses effort works across the SDK matrix.
CHAT_OPTIONS = {"reasoning_effort": "none"}
RESPONSES_OPTIONS = {"reasoning": {"effort": "low"}}
EMBEDDING_MODEL = "text-embedding-3-small"
IMAGE_MODEL = "gpt-image-2.6-flare"
TRANSCRIPTION_MODEL = "gpt-transcribe"
TEST_TRANSCRIPT = "Hello, this is a recording test for Braintrust."
_requires_decisions = pytest.mark.skipif(
    not version_satisfies(openai.__version__, ">=3.26.0"), reason="Decisions requires OpenAI >=3.26.0"
)
_requires_svg_output = pytest.mark.skipif(
    not version_satisfies(openai.__version__, ">=3.46.0"), reason="SVG image output requires OpenAI 3.46.0+"
)
TEST_PROMPT = "What's 12 + 12?"


@pytest.fixture
def memory_logger():
    init_test_logger(PROJECT_NAME)
    with logger._internal_with_memory_background_logger() as bgl:
        yield bgl


def _find_spans_by_type(spans, span_type):
    return [span for span in spans if span["span_attributes"]["type"] == span_type]


def _find_span_by_name(spans, name):
    return next(span for span in spans if span["span_attributes"]["name"] == name)


def _response_message_output(output):
    return next(item for item in output if item["type"] == "message")


# Applied to sync/async twin tests. The ``is_async`` param swaps ``openai.OpenAI``
# for ``AsyncOpenAI``; both variants share one test body and record to
# ``...[sync]`` / ``...[async]`` cassettes.
sync_async = pytest.mark.parametrize("is_async", (False, True), ids=("sync", "async"))


def _client(is_async):
    return AsyncOpenAI() if is_async else openai.OpenAI()


async def _call(is_async, fn, *args, **kwargs):
    """Call ``fn`` and await the result when it came from an async client."""
    result = fn(*args, **kwargs)
    return await result if is_async else result


async def _drain(is_async, stream):
    """Collect every item from a sync or async stream."""
    return [item async for item in stream] if is_async else list(stream)


def _supports_response_function_tools() -> bool:
    try:
        from openai.types.responses import ResponseFunctionToolCall

        del ResponseFunctionToolCall
    except ImportError:
        return False
    return True


def _supports_inline_moderation() -> bool:
    try:
        from openai.resources.chat.completions.completions import Completions
        from openai.resources.responses.responses import Responses

        return (
            "moderation" in inspect.signature(Completions.create).parameters
            and "moderation" in inspect.signature(Responses.create).parameters
        )
    except (ImportError, AttributeError, ValueError):
        return False


def _supports_response_web_search_tools() -> bool:
    try:
        from openai.types.responses import ResponseFunctionWebSearch, WebSearchPreviewToolParam

        del ResponseFunctionWebSearch, WebSearchPreviewToolParam
    except ImportError:
        return False
    return True


def _supports_agents_api() -> bool:
    try:
        from openai.resources.beta.agents.sessions.sessions import Sessions

        del Sessions
    except ImportError:
        return False
    return True


def _supports_responses_access_programs() -> bool:
    try:
        from openai.resources.responses import Responses

        return "access_programs" in inspect.signature(Responses.create).parameters
    except (ImportError, AttributeError, ValueError):
        return False


def _supports_responses_service_tier() -> bool:
    try:
        from openai.resources.responses import Responses

        return "service_tier" in inspect.signature(Responses.create).parameters
    except (ImportError, AttributeError, ValueError):
        return False


@sync_async
@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_chat_metrics(memory_logger, is_async):
    assert not memory_logger.pop()

    client = wrap_openai(_client(is_async))
    start = time.time()
    response = await _call(
        is_async,
        client.chat.completions.create,
        model=TEST_MODEL,
        messages=[{"role": "user", "content": TEST_PROMPT}],
        extra_headers={RAW_RESPONSE_HEADER: "true"},
        **CHAT_OPTIONS,
    )
    end = time.time()

    assert response
    assert response.headers

    parsed_response = response.parse()
    assert parsed_response.choices[0].message.content
    assert (
        "24" in parsed_response.choices[0].message.content
        or "twenty-four" in parsed_response.choices[0].message.content.lower()
    )

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span
    assert span["context"]["span_origin"]["instrumentation"]["name"] == "openai-auto"
    metrics = span["metrics"]
    assert_metrics_are_valid(metrics, start, end)
    assert TEST_MODEL in span["metadata"]["model"]
    assert span["metadata"]["provider"] == "openai"
    assert span["input"] == [{"role": "user", "content": TEST_PROMPT}]
    # No tier was requested, but the provider still reports the tier that served it.
    assert parsed_response.service_tier == "default"
    assert_service_tiers(span["metadata"], served="default")


@pytest.mark.asyncio
@pytest.mark.vcr
@pytest.mark.parametrize(
    "is_async,vcr_cassette_name",
    [(False, "test_openai_chat_metrics[sync]"), (True, "test_openai_chat_metrics[async]")],
    ids=["sync", "async"],
)
async def test_unwrapped_client_emits_no_spans(memory_logger, is_async, vcr_cassette_name):
    """A plain OpenAI client is untouched by wrap_openai() elsewhere and logs nothing."""
    assert not memory_logger.pop()

    client = _client(is_async)
    assert not _is_wrapped(client)
    response = await _call(
        is_async,
        client.chat.completions.create,
        model=TEST_MODEL,
        messages=[{"role": "user", "content": TEST_PROMPT}],
        **CHAT_OPTIONS,
    )

    assert response.choices[0].message.content
    assert not memory_logger.pop()


@sync_async
@_requires_decisions
@pytest.mark.asyncio
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "query", "body"])
async def test_openai_decisions_metrics(memory_logger, is_async):
    client = wrap_openai(wrap_openai(_client(is_async)))
    questions = [dict(question) for question in DECISIONS_QUESTIONS]
    choices = iter(DECISIONS_QUESTIONS[1]["choices"])
    levels = iter(DECISIONS_QUESTIONS[2]["levels"])
    questions[1]["choices"] = choices
    questions[2]["levels"] = levels
    start = time.time()
    response = await _call(
        is_async,
        client.decisions.create,
        model=DECISIONS_MODEL,
        input=DECISIONS_INPUT,
        questions=iter(questions),
        safety_identifier="do-not-log-this-identifier",
    )
    end = time.time()

    assert questions[1]["choices"] is choices
    assert questions[2]["levels"] is levels
    assert_decisions_span(
        memory_logger.pop(),
        response,
        name="openai.decisions.create",
        model=DECISIONS_MODEL,
        instrumentation="openai-auto",
        start=start,
        end=end,
    )
    with pytest.raises(TypeError, match="required keyword-only arguments"):
        await _call(is_async, client.decisions.create, model=DECISIONS_MODEL)


@sync_async
@_requires_decisions
@pytest.mark.asyncio
@pytest.mark.vcr(
    cassette_name="test_openai_decisions_with_raw_response_create",
    match_on=["method", "scheme", "host", "port", "path", "query", "body"],
)
async def test_openai_decisions_with_raw_response_create(memory_logger, is_async):
    client = wrap_openai(_client(is_async))
    raw = await _call(
        is_async,
        client.decisions.with_raw_response.create,
        model=DECISIONS_MODEL,
        input=DECISIONS_INPUT,
        questions=DECISIONS_QUESTIONS,
    )

    assert raw.headers["content-type"] == "application/json"
    assert_decisions_span(
        memory_logger.pop(),
        raw.parse(),
        name="openai.decisions.create",
        model=DECISIONS_MODEL,
        instrumentation="openai-auto",
    )


@sync_async
@pytest.mark.asyncio
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "query", "body"])
async def test_openai_decisions_iterable_input(memory_logger, is_async):
    if not version_satisfies(openai.__version__, ">=3.37.0"):
        pytest.skip("Iterable Decisions instructions require OpenAI >=3.37.0")

    instructions = [{"type": "input_text", "text": "Is the sentiment positive?"}]
    output = [{"type": "input_text", "text": DECISIONS_INPUT}]
    messages = [
        {"role": "user", "content": [{"type": "input_text", "text": "Look up the customer feedback."}]},
        {"type": "function_call", "call_id": "feedback", "name": "get_feedback", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "feedback", "output": output},
    ]
    content = iter(messages[0]["content"])
    instruction_parts = (part for part in instructions)
    output_parts = (part for part in output)
    questions = [{"type": "predicate", "name": "positive", "instructions": instruction_parts}]
    request_messages = [{**messages[0], "content": content}, messages[1], {**messages[2], "output": output_parts}]
    client = wrap_openai(_client(is_async))
    response = await _call(
        is_async,
        client.decisions.create,
        model=DECISIONS_MODEL,
        input=iter(request_messages),
        questions=iter(questions),
    )

    assert request_messages[0]["content"] is content
    assert questions[0]["instructions"] is instruction_parts
    assert request_messages[2]["output"] is output_parts
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["input"] == {
        "state": messages,
        "questions": [{"id": "positive", "type": "boolean", "instructions": instructions}],
    }
    assert span["output"]["answers"] == [
        {"id": "positive", "type": "boolean", "probability": response.answers[0].probability}
    ]


@sync_async
@_requires_decisions
@pytest.mark.asyncio
@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "query", "body"])
async def test_openai_decisions_image(memory_logger, is_async):
    messages = decisions_image_input()
    client = wrap_openai(_client(is_async))
    response = await _call(
        is_async,
        client.decisions.create,
        model=DECISIONS_MODEL,
        input=messages,
        questions=DECISIONS_QUESTIONS[:1],
    )
    assert_decisions_image_span(memory_logger.pop(), response, messages)


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("as_model", [False, True], ids=["dict", "sdk-model"])
@pytest.mark.parametrize(
    "details, expected_cache_metrics",
    [
        (
            {
                "cached_tokens": 2048,
                "cache_write_tokens": 9600,
                "cache_write_tokens_details": {"ttl_30m_tokens": 1600, "ttl_12h_tokens": 8000},
            },
            {
                "prompt_cached_tokens": 2048,
                "prompt_cache_creation_30m_tokens": 1600,
                "prompt_cache_creation_12h_tokens": 8000,
            },
        ),
        (
            {
                "cached_tokens": 0,
                "cache_write_tokens": 0,
                "cache_write_tokens_details": {"ttl_30m_tokens": 0, "ttl_12h_tokens": 0},
            },
            {"prompt_cached_tokens": 0, "prompt_cache_creation_30m_tokens": 0, "prompt_cache_creation_12h_tokens": 0},
        ),
        (
            {
                "cache_write_tokens": 1600,
                "cache_write_tokens_details": {"ttl_30m_tokens": 1600, "ttl_12h_tokens": None},
            },
            {"prompt_cache_creation_30m_tokens": 1600},
        ),
        (
            {"cache_write_tokens": 1600, "cache_write_tokens_details": None},
            {"prompt_cache_creation_tokens": 1600},
        ),
        ({"cache_write_tokens": 0}, {"prompt_cache_creation_tokens": 0}),
        ({"cached_tokens": 2048}, {"prompt_cached_tokens": 2048}),
        ({"cached_tokens": None, "cache_write_tokens": None}, {}),
        (None, {}),
    ],
    ids=["mixed", "zero", "partial", "aggregate", "zero-aggregate", "legacy", "null", "missing"],
)
def test_openai_cache_metrics(api, as_model, details, expected_cache_metrics):
    if api == "chat":
        usage = {"prompt_tokens": 12500, "completion_tokens": 420, "total_tokens": 12920}
        if details is not None:
            usage["prompt_tokens_details"] = details
        if as_model:
            usage = openai.types.CompletionUsage.model_validate(usage)
    else:
        usage = {"input_tokens": 12500, "output_tokens": 420, "total_tokens": 12920}
        if details is not None:
            usage["input_tokens_details"] = details
        if as_model:
            # construct() also represents SDK responses whose optional usage fields are missing.
            usage = openai.types.responses.ResponseUsage.model_construct(**usage)

    assert _parse_metrics_from_usage(usage) == {
        "prompt_tokens": 12500,
        "completion_tokens": 420,
        "tokens": 12920,
        **expected_cache_metrics,
    }


@sync_async
@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_responses_metrics(memory_logger, is_async):
    assert not memory_logger.pop()

    client = wrap_openai(_client(is_async))
    start = time.time()
    response = await _call(
        is_async,
        client.responses.create,
        model=TEST_MODEL,
        input=TEST_PROMPT,
        instructions="Just the number please",
        **RESPONSES_OPTIONS,
    )
    end = time.time()

    assert response
    # Extract content from output field
    assert response.output
    assert len(response.output) > 0
    wrapped_content = response.output_text
    assert "24" in wrapped_content or "twenty-four" in wrapped_content.lower()

    # Verify spans were created with wrapped client
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span
    metrics = span["metrics"]
    assert_metrics_are_valid(metrics, start, end)
    assert "time_to_first_token" in metrics
    assert 0 <= metrics.get("prompt_cached_tokens", 0)
    assert 0 <= metrics.get("completion_reasoning_tokens", 0)
    assert TEST_MODEL in span["metadata"]["model"]
    assert span["metadata"]["provider"] == "openai"
    assert span["metadata"]["instructions"] == "Just the number please"
    if hasattr(response, "access_programs"):
        # Current OpenAI cassettes include the field with a null value. Older
        # provider pins do not expose it; neither shape should add null metadata.
        assert response.access_programs is None
        assert "access_programs" not in span["metadata"]
    assert TEST_PROMPT in str(span["input"])
    assert len(span["output"]) > 0
    span_output_text = _response_message_output(span["output"])["content"][0]["text"]
    assert "24" in span_output_text or "twenty-four" in span_output_text.lower()

    # Test responses.parse method
    class NumberAnswer(BaseModel):
        value: int
        reasoning: str

    start = time.time()
    parse_response = await _call(
        is_async,
        client.responses.parse,
        model=TEST_MODEL,
        input=TEST_PROMPT,
        text_format=NumberAnswer,
        **RESPONSES_OPTIONS,
    )
    end = time.time()

    assert parse_response
    # Access the structured output via text_format
    assert parse_response.output_parsed
    assert parse_response.output_parsed.value == 24
    assert parse_response.output_parsed.reasoning

    # Verify spans are generated
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span
    metrics = span["metrics"]
    assert_metrics_are_valid(metrics, start, end)
    assert 0 <= metrics.get("prompt_cached_tokens", 0)
    assert 0 <= metrics.get("completion_reasoning_tokens", 0)
    assert TEST_MODEL in span["metadata"]["model"]
    assert span["metadata"]["provider"] == "openai"
    assert TEST_PROMPT in str(span["input"])
    assert len(span["output"]) > 0
    assert _response_message_output(span["output"])["content"][0]["parsed"]
    assert _response_message_output(span["output"])["content"][0]["parsed"]["value"] == 24
    assert (
        _response_message_output(span["output"])["content"][0]["parsed"]["reasoning"]
        == parse_response.output_parsed.reasoning
    )


@pytest.mark.vcr
def test_openai_responses_access_programs(memory_logger):
    if not _supports_responses_access_programs():
        pytest.skip("Responses access_programs is not available in this SDK version")

    access_programs = {"cyber": "standard"}
    client = wrap_openai(openai.OpenAI())
    response = client.responses.create(
        model=TEST_MODEL, input="Say hello in one word.", access_programs=access_programs, **RESPONSES_OPTIONS
    )

    spans = memory_logger.pop()
    assert len(spans) == 1
    assert _try_to_dict(response.access_programs) == access_programs
    assert _try_to_dict(spans[0]["metadata"]["access_programs"]) == access_programs


@pytest.mark.vcr
def test_openai_chat_service_tier(memory_logger):
    """A requested policy ("auto") and the served tier are recorded independently."""
    assert not memory_logger.pop()

    client = wrap_openai(openai.OpenAI())
    response = client.chat.completions.create(
        model=TEST_MODEL,
        messages=[{"role": "user", "content": TEST_PROMPT}],
        service_tier="auto",
        **CHAT_OPTIONS,
    )
    assert TEST_MODEL in response.model
    assert response.service_tier == "default"

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert_service_tiers(span["metadata"], requested="auto", served="default")


@pytest.mark.vcr
def test_openai_responses_service_tier(memory_logger):
    if not _supports_responses_service_tier():
        pytest.skip("Responses service_tier is not available in this SDK version")
    assert not memory_logger.pop()

    client = wrap_openai(openai.OpenAI())
    response = client.responses.create(model=TEST_MODEL, input=TEST_PROMPT, service_tier="auto", **RESPONSES_OPTIONS)
    assert TEST_MODEL in response.model
    assert response.service_tier == "default"

    spans = memory_logger.pop()
    assert len(spans) == 1
    assert_service_tiers(spans[0]["metadata"], requested="auto", served="default")


@pytest.mark.vcr
def test_openai_chat_completion_inline_moderation_metadata(memory_logger):
    if not _supports_inline_moderation():
        pytest.skip("Inline moderation is not available in this SDK version")

    assert not memory_logger.pop()

    client = wrap_openai(openai.OpenAI())
    # The lint env may resolve an OpenAI version whose stubs do not include this newer API.
    # pylint: disable-next=unexpected-keyword-arg
    response = client.chat.completions.create(
        model=TEST_MODEL,
        messages=[{"role": "user", "content": "Say hello in one word."}],
        moderation={"model": "omni-moderation-latest"},
        **CHAT_OPTIONS,
    )

    assert response.choices[0].message.content
    assert response.moderation

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    logged_moderation = span["metadata"]["moderation"]
    response_moderation = _try_to_dict(response.moderation)
    assert logged_moderation["model"] == "omni-moderation-latest"
    assert logged_moderation["input"] == response_moderation["input"]
    assert logged_moderation["output"] == response_moderation["output"]


@pytest.mark.vcr
def test_openai_responses_stream_inline_moderation_metadata(memory_logger):
    if not _supports_inline_moderation():
        pytest.skip("Inline moderation is not available in this SDK version")

    assert not memory_logger.pop()

    client = wrap_openai(openai.OpenAI())
    # The lint env may resolve an OpenAI version whose stubs do not include this newer API.
    # pylint: disable-next=unexpected-keyword-arg
    stream = client.responses.create(
        model=TEST_MODEL,
        input="Say hello in one word.",
        moderation={"model": "omni-moderation-latest"},
        stream=True,
        **RESPONSES_OPTIONS,
    )

    events = list(stream)
    completed = next(event for event in events if event.type == "response.completed")
    assert completed.response.moderation

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    logged_moderation = span["metadata"]["moderation"]
    response_moderation = _try_to_dict(completed.response.moderation)
    assert logged_moderation["model"] == "omni-moderation-latest"
    assert logged_moderation["input"] == response_moderation["input"]
    assert logged_moderation["output"] == response_moderation["output"]


@pytest.mark.vcr
def test_openai_responses_function_call_tool_spans(memory_logger):
    if not _supports_response_function_tools():
        pytest.skip("Responses function tool calls are not available in this SDK version")

    assert not memory_logger.pop()

    client = wrap_openai(openai.OpenAI())
    response = client.responses.create(
        model=RESPONSES_TOOL_MODEL,
        input="Use the get_weather tool with location Paris. Do not answer directly.",
        tools=[
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get the weather for a location.",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"],
                },
            }
        ],
        tool_choice={"type": "function", "name": "get_weather"},
        **RESPONSES_OPTIONS,
    )

    function_call = next(output for output in response.output if getattr(output, "type", None) == "function_call")
    assert function_call.name == "get_weather"
    assert "Paris" in function_call.arguments

    spans = memory_logger.pop()
    llm_spans = _find_spans_by_type(spans, SpanTypeAttribute.LLM)
    tool_spans = _find_spans_by_type(spans, SpanTypeAttribute.TOOL)

    assert len(llm_spans) == 1
    tool_span = _find_span_by_name(tool_spans, "get_weather")
    assert tool_span["span_parents"] == [llm_spans[0]["span_id"]]
    assert tool_span["metadata"]["tool_type"] == "function_call"
    assert tool_span["metadata"]["call_id"] == function_call.call_id
    assert "Paris" in str(tool_span["input"])


@pytest.mark.vcr
def test_openai_responses_web_search_tool_spans(memory_logger):
    if not _supports_response_web_search_tools():
        pytest.skip("Responses web search tools are not available in this SDK version")

    assert not memory_logger.pop()

    client = wrap_openai(openai.OpenAI())
    response = client.responses.create(
        model=RESPONSES_TOOL_MODEL,
        input="Search the web for the current weather in Paris and answer in one sentence.",
        tools=[{"type": "web_search_preview", "search_context_size": "low"}],
        tool_choice={"type": "web_search_preview"},
        **RESPONSES_OPTIONS,
    )

    web_search_call = next(output for output in response.output if getattr(output, "type", None) == "web_search_call")
    assert getattr(web_search_call, "status", None)
    assert response.output_text

    spans = memory_logger.pop()
    llm_spans = _find_spans_by_type(spans, SpanTypeAttribute.LLM)
    tool_spans = _find_spans_by_type(spans, SpanTypeAttribute.TOOL)

    assert len(llm_spans) == 1
    if version_satisfies(openai.__version__, ">=3.41.0"):
        tool_usage = response.tool_usage.model_dump(exclude_none=True)
        assert tool_usage["web_search"]["num_requests"] == 1
        assert _try_to_dict(llm_spans[0]["metadata"]["tool_usage"]) == tool_usage
    tool_span = _find_span_by_name(tool_spans, "web_search_call")
    assert tool_span["span_parents"] == [llm_spans[0]["span_id"]]
    assert tool_span["metadata"]["tool_type"] == "web_search_call"
    assert tool_span["metadata"]["status"] == web_search_call.status


@pytest.mark.vcr
def test_openai_responses_web_search_tool_spans_stream(memory_logger):
    if not _supports_response_web_search_tools():
        pytest.skip("Responses web search tools are not available in this SDK version")

    client = openai.OpenAI()
    if not hasattr(client.responses, "stream"):
        pytest.skip("openai.responses.stream is not available in this SDK version")

    assert not memory_logger.pop()

    wrapped_client = wrap_openai(openai.OpenAI())
    with wrapped_client.responses.stream(
        model=RESPONSES_TOOL_MODEL,
        input="Search the web for the latest weather in Paris and answer briefly.",
        tools=[{"type": "web_search_preview", "search_context_size": "low"}],
        tool_choice={"type": "web_search_preview"},
        **RESPONSES_OPTIONS,
    ) as stream:
        event_types = []
        for event in stream:
            event_types.append(event.type)
        final_response = stream.get_final_response()

    assert any(event_type.startswith("response.web_search_call.") for event_type in event_types)
    web_search_call = next(
        output for output in final_response.output if getattr(output, "type", None) == "web_search_call"
    )
    assert final_response.output_text
    assert getattr(web_search_call, "status", None)

    spans = memory_logger.pop()
    llm_spans = _find_spans_by_type(spans, SpanTypeAttribute.LLM)
    tool_spans = _find_spans_by_type(spans, SpanTypeAttribute.TOOL)

    assert len(llm_spans) == 1
    if version_satisfies(openai.__version__, ">=3.41.0"):
        tool_usage = final_response.tool_usage.model_dump(exclude_none=True)
        assert tool_usage["web_search"]["num_requests"] == 1
        assert _try_to_dict(llm_spans[0]["metadata"]["tool_usage"]) == tool_usage
    tool_span = _find_span_by_name(tool_spans, "web_search_call")
    assert tool_span["span_parents"] == [llm_spans[0]["span_id"]]
    assert tool_span["metadata"]["tool_type"] == "web_search_call"
    assert tool_span["metadata"]["status"] == web_search_call.status


@pytest.mark.parametrize("is_async", (False, True), ids=("sync", "async"))
@pytest.mark.vcr
def test_openai_agents_session_stream(memory_logger, is_async):
    if not _supports_agents_api():
        pytest.skip("OpenAI Agents API is not available in this SDK version")

    input_text = "Reply with 25." if is_async else "Run `printf 24` in the terminal."
    environment_type = "none" if is_async else "openai_hosted"
    expected_text = "25" if is_async else "24"
    instructions = (
        "Answer with only the requested number."
        if is_async
        else "Run the requested command, then answer with only its output."
    )
    client = wrap_openai(AsyncOpenAI() if is_async else openai.OpenAI())
    sessions = getattr(client.beta, "agents").sessions
    params = dict(
        agent={
            "model": "gpt-6-astra",
            "instructions": instructions,
        },
        environment={"type": environment_type},
        input=input_text,
        stream=True,
    )

    if is_async:

        async def collect_events():
            async with sessions.with_streaming_response.create(**params) as raw_response:
                assert raw_response.headers
                parse_result = raw_response.parse()
                assert inspect.isawaitable(parse_result)
                stream = await parse_result
                assert stream.response
                async with stream:
                    if Version(openai.__version__) >= Version("3.23.0"):
                        result = await stream.get_final_result()
                        return None, result
                    return [event async for event in stream], None

        events, result = asyncio.run(collect_events())
    else:
        raw_response = sessions.with_raw_response.create(**params)
        assert raw_response.headers
        with raw_response.parse() as stream:
            assert stream.response
            if Version(openai.__version__) >= Version("3.23.0"):
                result = stream.get_final_result()
                events = None
            else:
                events = list(stream)
                result = None

    completed = (
        next(
            event
            for event in events
            if event.type == "agent.session.turn.completed" and event.turn.subagent_id is None
        )
        if events is not None
        else None
    )

    spans = memory_logger.pop()
    task_spans = _find_spans_by_type(spans, SpanTypeAttribute.TASK)
    tool_spans = _find_spans_by_type(spans, SpanTypeAttribute.TOOL)

    assert len(task_spans) == 1
    task_span = task_spans[0]
    assert task_span["span_attributes"]["name"] == "openai.agents.sessions.create"
    assert task_span["input"] == input_text
    assert expected_text in task_span["output"]
    if result is not None:
        assert expected_text in result.output_text
        expected_session_id = result.session_id
        expected_turn_id = result.turn_id
    else:
        expected_session_id = completed.session_id
        expected_turn_id = completed.turn_id
    assert task_span["metadata"]["provider"] == "openai"
    assert task_span["metadata"]["model"] == "gpt-6-astra"
    assert task_span["metadata"]["environment_type"] == environment_type
    assert task_span["metadata"]["session_id"] == expected_session_id
    assert task_span["metadata"]["turn_id"] == expected_turn_id
    assert task_span["metadata"]["status"] == "completed"
    assert task_span["context"]["span_origin"]["instrumentation"]["name"] == "openai-auto"
    assert task_span["metrics"]["time_to_first_token"] >= 0
    assert task_span["metrics"]["start"] <= task_span["metrics"]["end"]

    if not is_async:
        command_span = _find_span_by_name(tool_spans, "command_execution")
        assert command_span["span_parents"] == [task_span["span_id"]]
        assert "printf 24" in command_span["input"]["command"]
        assert "24" in command_span["output"]["output"]
        assert command_span["metadata"]["status"] == "completed"


@pytest.mark.skipif(
    not version_satisfies(openai.__version__, ">=3.60.0"), reason="Agents API spend controls require OpenAI 3.60.0+"
)
@pytest.mark.vcr
def test_openai_agents_session_budget_reached(memory_logger):
    client = wrap_openai(openai.OpenAI())
    with client.beta.agents.sessions.create(
        agent={"model": "gpt-6-astra"},
        environment={"type": "none"},
        input="Reply with exactly OK.",
        spend_control={"limit": 1},
        stream=True,
        stream_options={"include_obfuscation": False},
    ) as stream:
        (task_span,) = _find_spans_by_type(memory_logger.pop(), SpanTypeAttribute.TASK)
        events = list(stream)

    budget_reached = next(event for event in events if event.type == "agent.session.budget_reached")
    spend_control = budget_reached.session.spend_control
    assert spend_control.limit == 1

    (span_update,) = memory_logger.pop()
    assert span_update["id"] == task_span["id"]
    assert span_update["metadata"]["session_id"] == budget_reached.session.id
    assert span_update["metadata"]["session_status"] == "budget_reached"
    assert span_update["metadata"]["status"] == "completed"
    assert span_update["metadata"]["spend_control"] == {
        "limit": 1,
        "consumed": spend_control.consumed,
    }
    assert task_span["metadata"]["spend_control"] == {"limit": 1}
    assert task_span["metrics"]["start"] <= span_update["metrics"]["end"]


@sync_async
@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_embeddings(memory_logger, is_async):
    assert not memory_logger.pop()

    client = wrap_openai(_client(is_async))
    response = await _call(is_async, client.embeddings.create, model=EMBEDDING_MODEL, input="This is a test")

    assert response
    assert response.data
    assert response.data[0].embedding

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span
    assert span["metadata"]["model"] == EMBEDDING_MODEL
    assert span["metadata"]["provider"] == "openai"
    assert "This is a test" in str(span["input"])


def test_openai_embedding_mapping_response(memory_logger):
    wrapper = EmbeddingWrapper(
        lambda: {"data": [{"embedding": [0.1, 0.2]}], "usage": {"prompt_tokens": 2}},
        None,
    )

    wrapper.create()

    spans = memory_logger.pop()
    assert len(spans) == 1
    assert spans[0]["output"] == {"embedding_length": 2}


def test_openai_moderation_mapping_response(memory_logger):
    response_results = [{"flagged": False, "categories": {"violence": False}}]
    wrapper = ModerationWrapper(lambda: {"results": response_results}, None)

    wrapper.create()

    spans = memory_logger.pop()
    assert len(spans) == 1
    assert spans[0]["output"] == response_results


@pytest.mark.vcr
def test_openai_chat_streaming_sync(memory_logger):
    assert not memory_logger.pop()

    client = wrap_openai(openai.OpenAI())
    start = time.time()

    stream = client.chat.completions.create(
        model=TEST_MODEL,
        messages=[{"role": "user", "content": TEST_PROMPT}],
        stream=True,
        stream_options={"include_usage": True},
        **CHAT_OPTIONS,
    )

    chunks = []
    for chunk in stream:
        chunks.append(chunk)
    end = time.time()

    # Verify streaming works
    assert chunks
    assert len(chunks) > 1

    # Concatenate content from chunks to verify
    content = ""
    for chunk in chunks:
        if chunk.choices and chunk.choices[0].delta.content:
            content += chunk.choices[0].delta.content

    # Make sure we got a valid answer in the content
    assert "24" in content or "twenty-four" in content.lower()

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span
    metrics = span["metrics"]
    assert_metrics_are_valid(metrics, start, end)
    assert TEST_MODEL in span["metadata"]["model"]
    # assert span["metadata"]["provider"] == "openai"
    assert TEST_PROMPT in str(span["input"])
    assert "24" in str(span["output"]) or "twenty-four" in str(span["output"]).lower()
    # Every chunk, including the usage-only final chunk, reports the served tier.
    assert chunks[-1].service_tier == "default"
    assert_service_tiers(span["metadata"], served="default")


@pytest.mark.vcr
def test_openai_chat_streaming_sync_context_manager_partial_close(memory_logger):
    """Partial context-manager exit should close the span without fabricating final output."""
    assert not memory_logger.pop()

    client = wrap_openai(openai.OpenAI())
    with client.chat.completions.create(
        model=TEST_MODEL,
        messages=[{"role": "user", "content": TEST_PROMPT}],
        stream=True,
        stream_options={"include_usage": True},
        **CHAT_OPTIONS,
    ) as stream:
        first_chunk = next(stream)

    assert first_chunk.choices
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    metrics = span["metrics"]
    assert metrics["time_to_first_token"] >= 0
    assert span["metadata"]["stream"] == True
    assert TEST_MODEL in span["metadata"]["model"]
    assert TEST_PROMPT in str(span["input"])
    assert "output" not in span
    # A tier observed before the stream was closed is retained.
    assert first_chunk.service_tier == "default"
    assert_service_tiers(span["metadata"], served="default")


@sync_async
@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_chat_stream_helper(memory_logger, is_async):
    assert not memory_logger.pop()

    if not hasattr(_client(is_async).chat.completions, "stream"):
        pytest.skip("openai.chat.completions.stream is not available in this SDK version")

    client = wrap_openai(_client(is_async))
    start = time.time()

    stream_kwargs = dict(
        **CHAT_OPTIONS,
        model=TEST_MODEL,
        messages=[{"role": "user", "content": TEST_PROMPT}],
        stream_options={"include_usage": True},
    )
    if is_async:
        async with client.chat.completions.stream(**stream_kwargs) as stream:
            events = await _drain(is_async, stream)
            final = await stream.get_final_completion()
    else:
        with client.chat.completions.stream(**stream_kwargs) as stream:
            events = await _drain(is_async, stream)
            final = stream.get_final_completion()
    end = time.time()

    event_types = [event.type for event in events]
    content = "".join(event.delta for event in events if event.type == "content.delta")
    assert event_types
    assert "content.delta" in event_types
    assert final.choices[0].message.content
    assert "24" in final.choices[0].message.content or "twenty-four" in final.choices[0].message.content.lower()
    assert "24" in content or "twenty-four" in content.lower()

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    metrics = span["metrics"]
    assert_metrics_are_valid(metrics, start, end)
    assert span["metadata"]["stream"] == True
    assert "extra_headers" not in span["metadata"]
    assert TEST_MODEL in span["metadata"]["model"]
    assert span["metadata"]["provider"] == "openai"
    assert TEST_PROMPT in str(span["input"])
    assert "24" in str(span["output"]) or "twenty-four" in str(span["output"]).lower()


@pytest.mark.vcr
def test_openai_chat_streaming_sync_preserves_logprobs(memory_logger, monkeypatch):
    assert not memory_logger.pop()

    def unexpected_serialization(_value):
        raise AssertionError("stream chunks should be passed through without serialization")

    monkeypatch.setattr("braintrust.integrations.openai.tracing._try_to_dict", unexpected_serialization)

    client = wrap_openai(openai.OpenAI())
    stream = client.chat.completions.create(
        model=TEST_MODEL,
        messages=[
            {"role": "system", "content": "Reply with exactly OK and nothing else."},
            {"role": "user", "content": "Reply with exactly: OK"},
        ],
        stream=True,
        temperature=0,
        seed=1,
        logprobs=True,
        top_logprobs=2,
        **CHAT_OPTIONS,
    )

    chunk_logprob_tokens = []
    content = ""
    for chunk in stream:
        if not chunk.choices:
            continue

        choice = chunk.choices[0]
        if choice.delta.content:
            content += choice.delta.content
        if choice.logprobs and choice.logprobs.content:
            chunk_logprob_tokens.extend(entry.token for entry in choice.logprobs.content)

    assert "OK" in content
    assert "OK" in "".join(chunk_logprob_tokens)

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["output"]

    output_choice = span["output"][0]
    assert output_choice["finish_reason"] == "stop"
    assert output_choice["logprobs"] is not None
    assert output_choice["logprobs"]["content"]
    assert "OK" in "".join(entry["token"] for entry in output_choice["logprobs"]["content"])
    assert all("bytes" not in entry or entry["bytes"] is not None for entry in output_choice["logprobs"]["content"])


@pytest.mark.vcr
def test_openai_chat_audio_input_tokens(memory_logger):
    assert not memory_logger.pop()

    with open(TEST_AUDIO_FILE, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode()

    client = wrap_openai(openai.OpenAI())
    response = client.chat.completions.create(
        model="gpt-audio-mini",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Transcribe this audio."},
                    {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
                ],
            }
        ],
    )

    prompt_details = response.usage.prompt_tokens_details
    assert prompt_details.audio_tokens > 0

    spans = memory_logger.pop()
    assert len(spans) == 1
    metrics = spans[0]["metrics"]
    assert metrics["prompt_audio_tokens"] == prompt_details.audio_tokens
    assert metrics["prompt_audio_tokens"] <= metrics["prompt_tokens"]
    assert metrics["completion_audio_tokens"] == response.usage.completion_tokens_details.audio_tokens == 0


@pytest.mark.parametrize("value", [None, "false", "invalid", "true"])
@pytest.mark.vcr(cassette_name="test_openai_chat_streaming_sync_preserves_audio_attachment")
def test_openai_chat_streaming_sync_preserves_audio_attachment(memory_logger, monkeypatch, value):
    enabled = value == "true"
    if value is None:
        monkeypatch.delenv("BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS", raising=False)
    else:
        monkeypatch.setenv("BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS", value)
    monkeypatch.setenv("BRAINTRUST_CAPTURE_USER_AUDIO_ATTACHMENTS", "false" if enabled else "true")
    assert not memory_logger.pop()

    client = wrap_openai(openai.OpenAI())
    stream = client.chat.completions.create(
        model="gpt-audio-1.5",
        max_completion_tokens=128,
        messages=[{"role": "user", "content": "Say exactly hello."}],
        modalities=["text", "audio"],
        audio={"voice": "alloy", "format": "pcm16"},
        stream=True,
        stream_options={"include_usage": True},
        temperature=0,
    )

    transcript = ""
    saw_audio_data = False
    usage = None
    for chunk in stream:
        if chunk.usage is not None:
            usage = chunk.usage
        chunk_dict = chunk.model_dump()
        choices = chunk_dict.get("choices") or []
        if not choices:
            continue

        delta_audio = (choices[0].get("delta") or {}).get("audio")
        if isinstance(delta_audio, dict) and delta_audio.get("transcript"):
            transcript += delta_audio["transcript"]
        if isinstance(delta_audio, dict) and delta_audio.get("data"):
            saw_audio_data = True

    assert saw_audio_data
    assert transcript
    assert "hello" in transcript.lower()

    memory_logger.flush()
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert usage is not None
    assert usage.completion_tokens_details is not None
    audio_tokens = usage.completion_tokens_details.audio_tokens
    assert audio_tokens is not None and 0 < audio_tokens <= usage.completion_tokens
    assert span["metrics"]["completion_audio_tokens"] == audio_tokens
    assert span["metrics"]["completion_tokens"] == usage.completion_tokens
    output_choice = span["output"][0]
    message = output_choice["message"]
    assert message["role"] == "assistant"
    assert message["content"] is None
    if enabled:
        _assert_chat_audio_attachment(
            message["audio"],
            transcript=transcript,
            content_type="audio/pcm",
            filename="generated_audio.pcm",
        )
    else:
        assert message["audio"]["transcript"] == transcript
        assert not {"data", "_decoded_data", "file"} & message["audio"].keys()
    assert len(memory_logger.upload_attempts) == (1 if enabled else 0)


@sync_async
@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_client_error(memory_logger, is_async):
    assert not memory_logger.pop()

    # For the wrapped client only, since we need special error handling
    client = wrap_openai(_client(is_async))

    # Use a non-existent model to force an error
    fake_model = "non-existent-model"

    try:
        await _call(
            is_async,
            client.chat.completions.create,
            model=fake_model,
            messages=[{"role": "user", "content": TEST_PROMPT}],
        )
        pytest.fail("Expected an exception but none was raised")
    except Exception as e:
        # We expect an error here
        pass

    logs = memory_logger.pop()
    assert len(logs) == 1
    log = logs[0]
    assert log["project_id"] == PROJECT_NAME
    # It seems the error field may not be present in newer OpenAI versions
    # Just check that we got a log entry with the fake model
    assert fake_model in str(log)


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_chat_streaming_async(memory_logger):
    assert not memory_logger.pop()

    client = wrap_openai(AsyncOpenAI())
    start = time.time()

    async with client.chat.completions.with_streaming_response.create(
        model=TEST_MODEL,
        messages=[{"role": "user", "content": TEST_PROMPT}],
        stream=True,
        stream_options={"include_usage": True},
        **CHAT_OPTIONS,
    ) as raw_response:
        assert raw_response.headers
        parse_result = raw_response.parse()
        assert inspect.isawaitable(parse_result)
        stream = await parse_result
        assert stream.response
        chunks = [chunk async for chunk in stream]
    end = time.time()

    assert chunks
    assert len(chunks) > 1

    # Concatenate content from chunks to verify
    content = ""
    for chunk in chunks:
        if chunk.choices and chunk.choices[0].delta.content:
            content += chunk.choices[0].delta.content

    # Make sure we got a valid answer in the content
    assert "24" in content or "twenty-four" in content.lower()

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span
    metrics = span["metrics"]
    assert_metrics_are_valid(metrics, start, end)
    assert span["metadata"]["stream"] == True
    assert TEST_MODEL in span["metadata"]["model"]
    # assert span["metadata"]["provider"] == "openai"
    assert TEST_PROMPT in str(span["input"])
    assert "24" in str(span["output"]) or "twenty-four" in str(span["output"]).lower()


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_chat_streaming_async_context_manager_partial_close(memory_logger):
    """Partial async context-manager exit should close the span without fabricating final output."""
    assert not memory_logger.pop()

    client = wrap_openai(AsyncOpenAI())
    stream = await client.chat.completions.create(
        model=TEST_MODEL,
        messages=[{"role": "user", "content": TEST_PROMPT}],
        stream=True,
        stream_options={"include_usage": True},
        **CHAT_OPTIONS,
    )
    async with stream as traced_stream:
        first_chunk = await traced_stream.__anext__()

    assert first_chunk.choices
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    metrics = span["metrics"]
    assert metrics["time_to_first_token"] >= 0
    assert span["metadata"]["stream"] == True
    assert TEST_MODEL in span["metadata"]["model"]
    assert TEST_PROMPT in str(span["input"])
    assert "output" not in span


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_chat_async_context_manager(memory_logger):
    """Test async context manager behavior for chat completions streams."""
    assert not memory_logger.pop()

    client = wrap_openai(AsyncOpenAI())
    start = time.time()
    stream = await client.chat.completions.create(
        model=TEST_MODEL,
        messages=[{"role": "user", "content": TEST_PROMPT}],
        stream=True,
        stream_options={"include_usage": True},
        **CHAT_OPTIONS,
    )

    # Test the context manager behavior
    chunks = []
    async with stream as s:
        async for chunk in s:
            chunks.append(chunk)
    end = time.time()

    # Verify we got chunks from the stream
    assert chunks
    assert len(chunks) > 1

    # Concatenate content from chunks to verify
    content = ""
    for chunk in chunks:
        if chunk.choices and chunk.choices[0].delta.content:
            content += chunk.choices[0].delta.content

    # Make sure we got a valid answer in the content
    assert "24" in content or "twenty-four" in content.lower()

    # Check metrics
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    metrics = span["metrics"]
    assert_metrics_are_valid(metrics, start, end)
    assert span["metadata"]["stream"] == True
    assert "24" in str(span["output"]) or "twenty-four" in str(span["output"]).lower()


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_streaming_with_break(memory_logger):
    """Test breaking out of the streaming loop early."""
    assert not memory_logger.pop()

    # Only test with wrapped client
    client = wrap_openai(AsyncOpenAI())

    start = time.time()
    stream = await client.chat.completions.create(
        model=TEST_MODEL,
        messages=[{"role": "user", "content": TEST_PROMPT}],
        stream=True,
        **CHAT_OPTIONS,
    )

    # Only process the first few chunks
    counter = 0
    async for chunk in stream:
        counter += 1
        if counter >= 2:
            break
    end = time.time()

    # We should still get valid metrics even with early break
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    metrics = span["metrics"]
    assert metrics["time_to_first_token"] >= 0


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_chat_error_in_async_context(memory_logger):
    """Test error handling inside the async context manager."""
    assert not memory_logger.pop()

    # We only test the wrapped client for this test since we need to check span error handling
    client = wrap_openai(AsyncOpenAI())

    stream = await client.chat.completions.create(
        model=TEST_MODEL,
        messages=[{"role": "user", "content": TEST_PROMPT}],
        stream=True,
        **CHAT_OPTIONS,
    )

    # Simulate an error during streaming
    try:
        async with stream as s:
            counter = 0
            async for chunk in s:
                counter += 1
                if counter >= 2:
                    raise ValueError("Intentional test error")
        pytest.fail("Expected an exception but none was raised")
    except ValueError as e:
        assert "Intentional test error" in str(e)

    # We should still get valid metrics even with error
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    # The error field might not be present in newer versions
    # Just check that we got a span with time metrics
    assert span["metrics"]["time_to_first_token"] >= 0


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_response_streaming_async(memory_logger):
    """Test the newer responses API with streaming."""
    assert not memory_logger.pop()

    client = wrap_openai(openai.AsyncOpenAI())

    start = time.time()

    prompt = TEST_PROMPT + " Explain your answer in one sentence."
    stream = await client.responses.create(model=TEST_MODEL, input=prompt, stream=True, **RESPONSES_OPTIONS)

    chunks = []
    async for chunk in stream:
        if chunk.type == "response.output_text.delta":
            chunks.append(chunk.delta)
    end = time.time()
    output = "".join(chunks)

    assert chunks
    assert len(chunks) > 1

    assert "24" in output

    # verify the span is created
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    metrics = span["metrics"]
    assert_metrics_are_valid(metrics, start, end)
    assert span["metadata"]["stream"] == True
    assert "What's 12 + 12?" in str(span["input"])
    assert "24" in str(span["output"])
    # Lifecycle events report "auto" before the terminal event reports "default";
    # the final reported tier wins.
    assert_service_tiers(span["metadata"], served="default")


@sync_async
@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_responses_stream_incomplete(memory_logger, is_async):
    """Incomplete streams retain final usage/output; failed events use the same contract."""
    from openai.types.responses import ResponseError, ResponseFailedEvent

    client = wrap_openai(_client(is_async))
    stream = await _call(
        is_async,
        client.responses.create,
        model=TEST_MODEL,
        input="Write a long essay about the history of mathematics.",
        max_output_tokens=16,
        stream=True,
        **RESPONSES_OPTIONS,
    )
    events = await _drain(is_async, stream)
    assert events[-1].type == "response.incomplete"
    response = events[-1].response
    assert response.incomplete_details.reason == "max_output_tokens"
    assert response.usage is not None
    assert response.output

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    metrics = span["metrics"]
    assert metrics["prompt_tokens"] == response.usage.input_tokens
    assert metrics["completion_tokens"] == response.usage.output_tokens
    assert metrics["tokens"] == response.usage.total_tokens
    assert span["output"] == [item.model_dump(exclude_none=True) for item in response.output]

    # Server failures aren't deterministic. Reuse the recorded response to check
    # failed-event extraction with and without usage, using real SDK event classes.
    for usage in (response.usage, None):
        failed_response = response.model_copy(
            update={
                "status": "failed",
                "incomplete_details": None,
                "error": ResponseError(code="server_error", message="Injected terminal failure"),
                "usage": usage,
            }
        )
        failed_event = ResponseFailedEvent(
            response=failed_response, sequence_number=events[-1].sequence_number, type="response.failed"
        )
        result = ResponseWrapper._postprocess_streaming_results([failed_event])
        assert result["output"] == response.output
        if usage is None:
            assert result["metrics"] == {}
        else:
            for key in ("prompt_tokens", "completion_tokens", "tokens"):
                assert result["metrics"][key] == metrics[key]


@sync_async
@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_responses_stream_helper(memory_logger, is_async):
    """responses.stream() should preserve the helper interface and emit a tracing span."""
    assert not memory_logger.pop()

    if not hasattr(_client(is_async).responses, "stream"):
        pytest.skip("openai.responses.stream is not available in this SDK version")

    client = wrap_openai(_client(is_async))
    start = time.time()
    stream_kwargs = dict(
        **RESPONSES_OPTIONS,
        model=TEST_MODEL,
        input=TEST_PROMPT,
        instructions="Just the number please",
    )
    if is_async:
        async with client.responses.stream(**stream_kwargs) as stream:
            events = await _drain(is_async, stream)
            final_response = await stream.get_final_response()
    else:
        with client.responses.stream(**stream_kwargs) as stream:
            events = await _drain(is_async, stream)
            final_response = stream.get_final_response()
    end = time.time()

    event_types = [event.type for event in events]
    output = "".join(event.delta for event in events if event.type == "response.output_text.delta")
    assert "response.output_text.delta" in event_types
    assert final_response.output_text
    assert "24" in output or "twenty-four" in output.lower()
    assert "24" in final_response.output_text or "twenty-four" in final_response.output_text.lower()

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    metrics = span["metrics"]
    assert_metrics_are_valid(metrics, start, end)
    assert span["metadata"]["stream"] == True
    assert TEST_MODEL in span["metadata"]["model"]
    assert span["metadata"]["provider"] == "openai"
    assert TEST_PROMPT in str(span["input"])
    assert "24" in str(span["output"]) or "twenty-four" in str(span["output"]).lower()


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_async_parallel_requests(memory_logger):
    """Test multiple parallel async requests with the wrapped client."""
    assert not memory_logger.pop()

    client = wrap_openai(AsyncOpenAI())

    # Create multiple prompts
    prompts = [f"What is {i} + {i}?" for i in range(3, 6)]

    # Run requests in parallel
    tasks = [
        client.chat.completions.create(
            model=TEST_MODEL, messages=[{"role": "user", "content": prompt}], **CHAT_OPTIONS
        )
        for prompt in prompts
    ]

    # Wait for all to complete
    results = await asyncio.gather(*tasks)

    # Check all results
    assert len(results) == 3
    for i, result in enumerate(results):
        assert result.choices[0].message.content

    # Check that all spans were created
    spans = memory_logger.pop()
    assert len(spans) == 3

    # Verify each span has proper data
    for i, span in enumerate(spans):
        assert TEST_MODEL in span["metadata"]["model"]
        # assert span["metadata"]["provider"] == "openai"
        assert prompts[i] in str(span["input"])
        assert_metrics_are_valid(span["metrics"])


@pytest.mark.vcr
@pytest.mark.skipif(
    Version(openai.__version__) < Version("3.19.1"), reason="iterable tools are supported by OpenAI 3.19.1+"
)
def test_openai_chat_parse_generator_tools_are_logged_as_list(memory_logger):
    assert not memory_logger.pop()

    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up a value",
                "strict": True,
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        }
    ]
    client = wrap_openai(openai.OpenAI())

    response = client.chat.completions.parse(
        model=TEST_MODEL,
        messages=[{"role": "user", "content": "Say 24."}],
        tools=(tool for tool in tools),
        tool_choice="none",
        **CHAT_OPTIONS,
    )

    assert response.choices[0].message.content
    spans = memory_logger.pop()
    assert len(spans) == 1
    assert spans[0]["metadata"]["tools"] == tools


@pytest.mark.parametrize(
    "sentinel,sentinel_name",
    (
        pytest.param(NOT_GIVEN, "NOT_GIVEN", id="not_given"),
        pytest.param(
            Omit(),
            "Omit",
            id="omit",
            marks=pytest.mark.skipif(
                Version(openai.__version__) < Version("2.0.0"), reason="openai.Omit is not omitted by OpenAI 1.x"
            ),
        ),
    ),
)
@pytest.mark.vcr
def test_openai_sentinel_filtering(memory_logger, sentinel, sentinel_name):
    """Test that NOT_GIVEN/Omit values are filtered out of logged inputs but API call still works."""
    assert not memory_logger.pop()

    client = wrap_openai(openai.OpenAI())

    # Make a call with the sentinel for optional parameters
    response = client.chat.completions.create(
        model=TEST_MODEL,
        messages=[{"role": "user", "content": TEST_PROMPT}],
        max_tokens=sentinel,
        top_p=sentinel,
        frequency_penalty=sentinel,
        temperature=0.5,  # one real one
        presence_penalty=sentinel,
        tools=sentinel,
        **CHAT_OPTIONS,
    )

    # Verify the API call worked normally
    assert response
    assert response.choices[0].message.content
    assert "24" in response.choices[0].message.content or "twenty-four" in response.choices[0].message.content.lower()

    # Check the logged span
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]

    assert_dict_matches(
        span,
        {
            "input": [{"role": "user", "content": TEST_PROMPT}],
            "metadata": {
                "model": TEST_MODEL,
                "provider": "openai",
                "temperature": 0.5,
            },
        },
    )
    # Verify sentinel values are not in the logged metadata
    meta = span["metadata"]
    assert sentinel_name not in str(meta)
    for k in ["max_tokens", "top_p", "frequency_penalty", "presence_penalty", "tools"]:
        assert k not in meta


@pytest.mark.vcr
def test_openai_responses_not_given_filtering(memory_logger):
    """Test that NOT_GIVEN values are filtered out of logged inputs for responses API."""
    assert not memory_logger.pop()

    client = wrap_openai(openai.OpenAI())

    # Make a call with NOT_GIVEN for optional parameters
    response = client.responses.create(
        model=TEST_MODEL,
        input=TEST_PROMPT,
        instructions="Just the number please",
        max_output_tokens=NOT_GIVEN,
        tools=NOT_GIVEN,
        temperature=NOT_GIVEN,
        parallel_tool_calls=True,  # one real parameter
        top_p=NOT_GIVEN,
        metadata=NOT_GIVEN,
        store=NOT_GIVEN,
        **RESPONSES_OPTIONS,
    )

    # Verify the API call worked normally
    assert response
    assert response.output
    assert len(response.output) > 0
    content = response.output_text
    assert "24" in content or "twenty-four" in content.lower()

    # Check the logged span
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]

    assert_dict_matches(
        span,
        {
            "input": [
                {"role": "system", "content": "Just the number please"},
                {"role": "user", "content": TEST_PROMPT},
            ],
            "metadata": {
                "model": lambda x: TEST_MODEL in x,
                "provider": "openai",
                "parallel_tool_calls": True,
                "instructions": "Just the number please",
            },
        },
    )
    # Verify NOT_GIVEN values are not in the logged metadata (only check original request params)
    # Note: Response fields like max_output_tokens may appear in metadata from the actual response
    meta = span["metadata"]
    assert "NOT_GIVEN" not in str(meta)

    # Test responses.parse with NOT_GIVEN filtering
    class NumberAnswer(BaseModel):
        value: int
        reasoning: str

    # Make a parse call with NOT_GIVEN for optional parameters
    parse_response = client.responses.parse(
        model=TEST_MODEL,
        input=TEST_PROMPT,
        text_format=NumberAnswer,
        max_output_tokens=NOT_GIVEN,
        tools=NOT_GIVEN,
        temperature=NOT_GIVEN,
        parallel_tool_calls=False,  # one real parameter
        top_p=NOT_GIVEN,
        metadata=NOT_GIVEN,
        store=NOT_GIVEN,
        **RESPONSES_OPTIONS,
    )

    # Verify the API call worked normally
    assert parse_response
    assert parse_response.output_parsed
    assert parse_response.output_parsed.value == 24
    assert parse_response.output_parsed.reasoning

    # Check the logged span for parse
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]

    assert_dict_matches(
        span,
        {
            "input": TEST_PROMPT,
            "metadata": {
                "model": lambda x: TEST_MODEL in x,
                "provider": "openai",
                "parallel_tool_calls": False,
                "text_format": lambda tf: tf is not None and "NumberAnswer" in str(tf),
            },
        },
    )
    # Verify NOT_GIVEN values are not in the logged metadata (only check original request params)
    # Note: Response fields like max_output_tokens may appear in metadata from the actual response
    meta = span["metadata"]
    assert "NOT_GIVEN" not in str(meta)
    # Verify the output is properly logged in the span
    assert span["output"]
    assert isinstance(span["output"], list)
    assert len(span["output"]) > 0
    assert _response_message_output(span["output"])["content"][0]["parsed"]
    assert _response_message_output(span["output"])["content"][0]["parsed"]["value"] == 24
    assert _response_message_output(span["output"])["content"][0]["parsed"]["reasoning"]


@sync_async
@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_responses_with_raw_response_create(memory_logger, is_async):
    """Test that with_raw_response.create returns HTTP response headers AND generates a tracing span."""
    assert not memory_logger.pop()

    client = wrap_openai(_client(is_async))
    start = time.time()
    raw = await _call(
        is_async,
        client.responses.with_raw_response.create,
        model=TEST_MODEL,
        input=TEST_PROMPT,
        instructions="Just the number please",
        **RESPONSES_OPTIONS,
    )
    end = time.time()

    # The raw HTTP response (with headers) must be returned to the caller.
    assert raw.headers
    response = raw.parse()
    assert response.output
    content = response.output_text
    assert "24" in content or "twenty-four" in content.lower()

    # A span must have been recorded with correct metrics and metadata.
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    metrics = span["metrics"]
    assert_metrics_are_valid(metrics, start, end)
    assert TEST_MODEL in span["metadata"]["model"]
    assert span["metadata"]["provider"] == "openai"
    assert TEST_PROMPT in str(span["input"])
    assert len(span["output"]) > 0
    span_content = _response_message_output(span["output"])["content"][0]["text"]
    assert "24" in span_content or "twenty-four" in span_content.lower()


@pytest.mark.vcr
def test_openai_responses_with_raw_response_create_stream(memory_logger):
    """Test that with_raw_response.create with stream=True returns headers AND generates a tracing span."""
    assert not memory_logger.pop()

    # Headers still accessible, parse() yields traced stream, span generated.
    client = wrap_openai(openai.OpenAI())
    start = time.time()
    raw = client.responses.with_raw_response.create(
        model=TEST_MODEL, input=TEST_PROMPT, stream=True, **RESPONSES_OPTIONS
    )
    assert raw.headers
    stream = raw.parse()
    assert stream.response  # SDK-specific attribute preserved
    chunks = []
    for chunk in stream:
        if chunk.type == "response.output_text.delta":
            chunks.append(chunk.delta)
    end = time.time()
    assert "24" in "".join(chunks) or "twenty-four" in "".join(chunks).lower()

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    metrics = span["metrics"]
    assert_metrics_are_valid(metrics, start, end)
    assert span["metadata"]["stream"] == True
    assert TEST_MODEL in span["metadata"]["model"]
    assert TEST_PROMPT in str(span["input"])
    assert "24" in str(span["output"]) or "twenty-four" in str(span["output"]).lower()


@pytest.mark.vcr
def test_openai_responses_with_raw_response_parse(memory_logger):
    """Test that with_raw_response.parse returns HTTP response headers AND generates a tracing span."""
    assert not memory_logger.pop()

    class NumberAnswer(BaseModel):
        value: int
        reasoning: str

    if not hasattr(openai.OpenAI().responses.with_raw_response, "parse"):
        pytest.skip("openai.responses.with_raw_response.parse is not available in this SDK version")

    client = wrap_openai(openai.OpenAI())
    start = time.time()
    raw_parse = client.responses.with_raw_response.parse(
        model=TEST_MODEL, input=TEST_PROMPT, text_format=NumberAnswer, **RESPONSES_OPTIONS
    )
    end = time.time()

    assert raw_parse.headers
    parse_response = raw_parse.parse()
    assert parse_response.output_parsed
    assert parse_response.output_parsed.value == 24

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    metrics = span["metrics"]
    assert_metrics_are_valid(metrics, start, end)
    assert TEST_MODEL in span["metadata"]["model"]
    assert span["metadata"]["provider"] == "openai"
    assert TEST_PROMPT in str(span["input"])
    assert _response_message_output(span["output"])["content"][0]["parsed"]["value"] == 24


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_responses_with_raw_response_create_stream_async(memory_logger):
    """Async raw-response variants preserve headers, parsing, streams, and tracing."""
    assert not memory_logger.pop()

    # The streaming-response wrapper keeps async parse() and tracing.
    client = wrap_openai(AsyncOpenAI())
    start = time.time()
    async with client.responses.with_streaming_response.create(
        model=TEST_MODEL, input=TEST_PROMPT, stream=True, **RESPONSES_OPTIONS
    ) as raw:
        assert raw.headers
        parse_result = raw.parse()
        assert inspect.isawaitable(parse_result)
        stream = await parse_result
        assert stream.response  # SDK-specific attribute preserved
        chunks = []
        async for chunk in stream:
            if chunk.type == "response.output_text.delta":
                chunks.append(chunk.delta)
    end = time.time()
    assert "24" in "".join(chunks) or "twenty-four" in "".join(chunks).lower()

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    metrics = span["metrics"]
    assert_metrics_are_valid(metrics, start, end)
    assert span["metadata"]["stream"] == True
    assert TEST_MODEL in span["metadata"]["model"]
    assert TEST_PROMPT in str(span["input"])
    assert "24" in str(span["output"]) or "twenty-four" in str(span["output"]).lower()


@pytest.mark.vcr
def test_openai_parallel_tool_calls(memory_logger):
    """Test parallel tool calls with both streaming and non-streaming modes."""
    assert not memory_logger.pop()

    # Define tools that can be called in parallel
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
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "Get the current time for a timezone",
                "parameters": {
                    "type": "object",
                    "properties": {"timezone": {"type": "string", "description": "The timezone to get time for"}},
                    "required": ["timezone"],
                },
            },
        },
    ]

    client = wrap_openai(openai.OpenAI())

    for stream in [False, True]:
        start = time.time()

        resp = client.chat.completions.create(
            model=TEST_MODEL,
            messages=[{"role": "user", "content": "What's the weather in New York and the time in Tokyo?"}],
            tools=tools,
            temperature=0,
            stream=stream,
            stream_options={"include_usage": True} if stream else None,
            **CHAT_OPTIONS,
        )

        if stream:
            # Consume the stream
            for chunk in resp:  # type: ignore
                # Exhaust the stream
                pass

        end = time.time()

        spans = memory_logger.pop()
        assert len(spans) == 1
        span = spans[0]

        # Validate the span structure
        assert_dict_matches(
            span,
            {
                "span_attributes": {"type": "llm", "name": "Chat Completion"},
                "metadata": {
                    "model": TEST_MODEL,
                    "provider": "openai",
                    "stream": stream,
                    "tools": lambda tools_list: (
                        len(tools_list) == 2
                        and any(tool.get("function", {}).get("name") == "get_weather" for tool in tools_list)
                        and any(tool.get("function", {}).get("name") == "get_time" for tool in tools_list)
                    ),
                },
                "input": lambda inp: "What's the weather in New York and the time in Tokyo?" in str(inp),
                "metrics": lambda m: assert_metrics_are_valid(m, start, end) is None,
            },
        )

        # Verify tool calls are in the output (if present)
        if span.get("output") and isinstance(span["output"], list) and len(span["output"]) > 0:
            message = span["output"][0].get("message", {})
            tool_calls = message.get("tool_calls")
            if tool_calls and len(tool_calls) >= 2:
                # Extract tool names, handling cases where function.name might be None
                tool_names = []
                for call in tool_calls:
                    func = call.get("function", {})
                    name = func.get("name") if isinstance(func, dict) else None
                    if name:
                        tool_names.append(name)

                # Check if we have the expected tools (only if names are available)
                if tool_names:
                    assert "get_weather" in tool_names or "get_time" in tool_names, (
                        f"Expected weather/time tools, got: {tool_names}"
                    )


def _is_wrapped(client):
    """Return True if *client* has been instrumented by wrap_openai()."""
    import inspect

    from wrapt import FunctionWrapper

    completions = getattr(getattr(client, "chat", None), "completions", None)
    if completions is None:
        return False
    attr = inspect.getattr_static(completions, "create", None)
    return isinstance(attr, FunctionWrapper)


# Real speech keeps modern transcription coverage independent of silence hallucinations.
TEST_AUDIO_FILE = os.path.join(os.path.dirname(__file__), "..", "..", "fixtures", "test_speech.wav")
STREAMING_TRANSCRIPTION_MODEL = "gpt-transcribe"


def _assert_audio_input_attachment(span) -> None:
    attachment = span["input"]["file"]
    reference = attachment.reference if isinstance(attachment, Attachment) else attachment
    assert reference["type"] == "braintrust_attachment"
    assert reference["filename"] == os.path.basename(TEST_AUDIO_FILE)
    assert reference["content_type"].startswith("audio/")


def _assert_chat_audio_attachment(
    audio,
    *,
    transcript: str,
    audio_size_bytes: int | None = None,
    content_type: str,
    filename: str,
    audio_id: str | None = None,
    expires_at: int | None = None,
) -> None:
    if audio_id is not None:
        assert audio["id"] == audio_id
    if expires_at is not None:
        assert audio["expires_at"] == expires_at
    assert audio["transcript"] == transcript
    if audio_size_bytes is not None:
        assert audio["audio_size_bytes"] == audio_size_bytes
    else:
        assert audio["audio_size_bytes"] > 0
    assert "data" not in audio

    attachment = audio["file"]["file_data"]
    reference = attachment.reference if isinstance(attachment, Attachment) else attachment
    assert reference["type"] == "braintrust_attachment"
    assert reference["content_type"] == content_type
    assert reference["filename"] == filename


def _write_test_png(path: str, *, width: int = 64, height: int = 64) -> None:
    """Write a simple opaque red RGBA PNG without external dependencies."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", binascii.crc32(tag + data) & 0xFFFFFFFF)

    row = b"\x00" + bytes([255, 0, 0, 255]) * width
    raw_rows = row * height
    header = struct.pack("!IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw_rows)) + chunk(b"IEND", b"")

    with open(path, "wb") as image_file:
        image_file.write(png)


@pytest.mark.vcr(before_record_response=sanitize_generated_images)
def test_openai_images_generate(memory_logger):
    assert not memory_logger.pop()

    prompt = "A tiny red square on a white background"
    client = wrap_openai(openai.OpenAI())
    response = client.images.generate(
        model=IMAGE_MODEL,
        prompt=prompt,
        size="1024x1024",
    )

    assert response
    assert response.data
    assert response.data[0].b64_json or response.data[0].url

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["metadata"]["model"] == IMAGE_MODEL
    assert span["metadata"]["provider"] == "openai"
    assert span["input"] == prompt
    assert span["output"]["images_count"] == 1
    assert span["metrics"]["duration"] >= 0


@pytest.mark.vcr
@_requires_svg_output
def test_openai_images_generate_svg(memory_logger):
    assert not memory_logger.pop()

    client = wrap_openai(openai.OpenAI())
    response = client.images.generate(
        model="gpt-image-2.6-flare",
        prompt="A simple flat icon of a red circle",
        output_format="svg",
        complexity="low",
        n=1,
        size="1024x1024",
        svg={"model": "gpt-5.6", "reasoning": {"effort": "low"}},
    )

    assert response.output_format == "svg"
    assert response.data and response.data[0].b64_json

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["metadata"]["output_format"] == "svg"
    assert span["metadata"]["complexity"] == "low"
    assert span["metadata"]["svg"] == {"model": "gpt-5.6", "reasoning": {"effort": "low"}}

    image = span["output"]["images"][0]
    assert image["mime_type"] == "image/svg+xml"
    attachment = image["image_url"]["url"]
    assert isinstance(attachment, Attachment)
    assert attachment.reference["content_type"] == "image/svg+xml"
    assert attachment.reference["filename"].endswith(".svg")
    assert b"<svg" in attachment.data

    # SVG authoring usage is logged as metadata, not as (non-standard) metrics.
    assert span["metadata"]["svg_usage"] == response.svg_usage.model_dump()
    assert not any(key.startswith("svg") for key in span["metrics"])


@pytest.mark.vcr
@_requires_svg_output
def test_openai_responses_image_generation_svg(memory_logger):
    assert not memory_logger.pop()

    client = wrap_openai(openai.OpenAI())
    response = client.responses.create(
        model="gpt-5.6",
        input="Draw a simple flat icon of a red circle.",
        tools=[
            {
                "type": "image_generation",
                "model": "gpt-image-2.6-flare",
                "output_format": "svg",
                "size": "1024x1024",
                "svg": {"model": "gpt-5.6", "reasoning": {"effort": "low"}},
            }
        ],
        tool_choice={"type": "image_generation"},
        image={"context_compression": "auto"},
        prompt_cache_options={"ttl": "12h"},
    )

    image_call = next(output for output in response.output if output.type == "image_generation_call")
    assert image_call.output_format == "svg"

    spans = memory_logger.pop()
    llm_spans = _find_spans_by_type(spans, SpanTypeAttribute.LLM)
    tool_spans = _find_spans_by_type(spans, SpanTypeAttribute.TOOL)
    assert len(llm_spans) == 1
    assert llm_spans[0]["metadata"]["image"] == {"context_compression": "auto"}
    assert llm_spans[0]["metadata"]["prompt_cache_options"] == {"ttl": "12h"}

    tool_span = _find_span_by_name(tool_spans, "image_generation_call")
    assert tool_span["span_parents"] == [llm_spans[0]["span_id"]]
    assert "svg_usage" not in tool_span["output"]
    assert tool_span["metadata"]["svg_usage"] == image_call.svg_usage.model_dump()
    assert not any(key.startswith("svg") for key in tool_span.get("metrics", {}))


def test_materialize_logged_file_input_preserves_unrecognized_values():
    file_id = "file-123"
    values = [file_id, NOT_GIVEN]

    materialized = _materialize_logged_file_input(values)

    assert materialized[0] == file_id
    assert materialized[1] is NOT_GIVEN


@pytest.mark.vcr(before_record_response=sanitize_generated_images)
def test_openai_images_edit(memory_logger):
    assert not memory_logger.pop()

    prompt = "Add a blue border"
    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = os.path.join(temp_dir, "braintrust-test-image.png")
        _write_test_png(image_path)

        client = wrap_openai(openai.OpenAI())
        with open(image_path, "rb") as image_file:
            response = client.images.edit(
                model=IMAGE_MODEL,
                prompt=prompt,
                image=image_file,
                size="1024x1024",
            )

        assert response
        assert response.data
        assert response.data[0].b64_json or response.data[0].url

        spans = memory_logger.pop()
        assert len(spans) == 1
        span = spans[0]
        assert span["metadata"]["model"] == IMAGE_MODEL
        assert span["metadata"]["provider"] == "openai"
        assert span["input"]["prompt"] == prompt
        assert isinstance(span["input"]["image"], Attachment)
        assert span["input"]["image"].reference["filename"] == "braintrust-test-image.png"
        assert span["input"]["image"].reference["content_type"] == "image/png"
        assert span["output"]["images_count"] == 1
        assert span["metrics"]["duration"] >= 0


@sync_async
@pytest.mark.asyncio
@pytest.mark.parametrize("value", [None, "false", "invalid", "true"])
async def test_openai_audio_transcription(memory_logger, is_async, monkeypatch, value, vcr):
    enabled = value == "true"
    if value is None:
        monkeypatch.delenv("BRAINTRUST_CAPTURE_USER_AUDIO_ATTACHMENTS", raising=False)
    else:
        monkeypatch.setenv("BRAINTRUST_CAPTURE_USER_AUDIO_ATTACHMENTS", value)
    monkeypatch.setenv("BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS", "false" if enabled else "true")
    assert not memory_logger.pop()

    client = wrap_openai(_client(is_async))
    cassette = f"test_openai_audio_transcription[{'async' if is_async else 'sync'}].yaml"
    with vcr.use_cassette(cassette):
        with open(TEST_AUDIO_FILE, "rb") as f:
            response = await _call(is_async, client.audio.transcriptions.create, model=TRANSCRIPTION_MODEL, file=f)
    assert response

    memory_logger.flush()
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["metadata"]["model"] == TRANSCRIPTION_MODEL
    assert span["metadata"]["provider"] == "openai"
    if enabled:
        _assert_audio_input_attachment(span)
    else:
        assert span.get("input") is None
    assert len(memory_logger.upload_attempts) == (1 if enabled else 0)
    assert span["output"] == response.text
    assert response.text.lower() == TEST_TRANSCRIPT.lower()
    assert span["metadata"]["contrib.openai.usage"]["type"] == "duration"
    assert span["metrics"]["usage_seconds"] == span["metadata"]["contrib.openai.usage"]["seconds"] == 3
    assert "usage_seconds" not in span["metadata"]
    assert span["metadata"]["contrib.openai.request_id"] == response._request_id
    assert "seconds" not in span["metrics"]


@sync_async
@pytest.mark.asyncio
@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.vcr(cassette_name="test_openai_audio_speech_capture")
async def test_openai_audio_speech_capture(memory_logger, monkeypatch, is_async, capture):
    monkeypatch.setenv("BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS", str(capture).lower())
    monkeypatch.setenv("BRAINTRUST_CAPTURE_USER_AUDIO_ATTACHMENTS", str(not capture).lower())
    client = wrap_openai(_client(is_async))
    response = await _call(
        is_async,
        client.audio.speech.create,
        model="tts-1",
        voice="alloy",
        input="Hi.",
        response_format="wav",
        span_info={"name": "custom speech", "metadata": {"request_tag": "speech-test"}},
    )
    assert response.content.startswith(b"RIFF")
    memory_logger.flush()
    (span,) = memory_logger.pop()
    assert span["span_attributes"]["name"] == "custom speech"
    assert span["metadata"] == {
        "model": "tts-1",
        "provider": "openai",
        "request_tag": "speech-test",
        "contrib.openai.request_id": response.response.headers["x-request-id"],
    }
    assert span["input"] == {"operation": "speech", "prompt": "Hi.", "parameters": {"voice": "alloy", "format": "wav"}}
    if capture:
        attachment = span["output"]["content"][0]["file"]["file_data"]
        assert attachment["type"] == "braintrust_attachment"
        assert attachment["content_type"].startswith("audio/")
        assert len(memory_logger.upload_attempts) == 1
    else:
        assert span["output"] == {"content": []}
        assert not memory_logger.upload_attempts


async def _consume_speech(is_async, response, consumption, tmp_path):
    """Read a streamed speech response one way and return the audio bytes seen."""
    if consumption in {"read", "parse"}:
        return await _call(is_async, getattr(response, consumption))
    if consumption == "text":
        await _call(is_async, response.text)
        return response.http_response.content
    if consumption == "stream_to_file":
        path = tmp_path / "speech.wav"
        await _call(is_async, response.stream_to_file, path, chunk_size=128)
        return path.read_bytes()
    if consumption in {"iter_text", "iter_lines"}:
        chunks = response.iter_text(128) if consumption == "iter_text" else response.iter_lines()
        return b"RIFF" if "".join(await _drain(is_async, chunks)).startswith("RIFF") else b""
    if consumption == "partial":
        stream = response.iter_bytes(128)
        chunk = await anext(stream) if is_async else next(stream)
        await stream.aclose() if is_async else stream.close()
        return chunk
    if consumption == "full":
        return b"".join(await _drain(is_async, response.iter_bytes(128)))
    return b""


@sync_async
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("consumption", "capture"),
    [
        *(
            (consumption, True)
            for consumption in (
                "full",
                "partial",
                "read",
                "parse",
                "text",
                "stream_to_file",
                "iter_text",
                "iter_lines",
                "empty",
            )
        ),
        # Capture gating does not depend on how the body is consumed.
        ("full", False),
    ],
)
@pytest.mark.vcr(cassette_name="test_openai_audio_speech_capture")
async def test_openai_streaming_speech_preserves_consumption_and_parent(
    memory_logger, monkeypatch, tmp_path, is_async, capture, consumption
):
    monkeypatch.setenv("BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS", str(capture).lower())
    client = wrap_openai(_client(is_async))
    audio = bytearray()
    # Create the manager outside the parent: the request (and its span) must
    # start when the context is entered, even though the async SDK builds its
    # request coroutine as soon as create() is called.
    manager = client.audio.speech.with_streaming_response.create(
        model="tts-1",
        voice="alloy",
        input="Hi.",
        response_format="wav",
        span_info={"name": "custom speech", "metadata": {"request_tag": "speech-test"}},
    )
    with logger.start_span(name="tts", type="task") as parent:
        if is_async:
            async with manager as response:
                audio.extend(await _consume_speech(is_async, response, consumption, tmp_path))
        else:
            with manager as response:
                audio.extend(await _consume_speech(is_async, response, consumption, tmp_path))
        assert logger.current_span() is parent
    memory_logger.flush()
    spans = memory_logger.pop()
    model = _find_span_by_name(spans, "custom speech")
    assert len(spans) == 2
    assert model["span_parents"] == [parent.span_id]
    assert model["span_attributes"]["type"] == "llm"
    assert model["metadata"] == {
        "model": "tts-1",
        "provider": "openai",
        "request_tag": "speech-test",
        "contrib.openai.request_id": response.headers["x-request-id"],
    }
    assert model["context"]["span_origin"]["instrumentation"]["name"] == "openai-auto"
    assert model["input"] == {
        "operation": "speech",
        "prompt": "Hi.",
        "parameters": {"voice": "alloy", "format": "wav"},
    }
    assert model["metrics"]["end"] >= model["metrics"]["start"]
    assert not {"tokens", "prompt_tokens", "completion_tokens"} & set(model["metrics"])
    if consumption == "empty":
        assert not audio
        assert "time_to_first_token" not in model["metrics"]
    else:
        assert audio.startswith(b"RIFF")
        assert model["metrics"]["time_to_first_token"] >= 0
    if capture and consumption in {"full", "read", "parse", "text", "stream_to_file"}:
        part = model["output"]["content"][0]["file"]
        assert part["file_data"]["type"] == "braintrust_attachment"
        assert part["file_data"]["content_type"] == "audio/wav"
        assert part["byte_size"] == len(audio)
        assert len(memory_logger.upload_attempts) == 1
    else:
        assert model["output"] == {"content": []}
        assert not memory_logger.upload_attempts


@sync_async
@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_streaming_speech_request_error(memory_logger, is_async):
    # A real provider rejection: the request fails before any audio streams.
    client = wrap_openai(_client(is_async))
    manager = client.audio.speech.with_streaming_response.create(
        model="tts-1", voice="not-a-voice", input="Hi.", response_format="wav"
    )
    with logger.start_span(name="tts", type="task") as parent:
        with pytest.raises(openai.BadRequestError):
            if is_async:
                async with manager:
                    pass
            else:
                with manager:
                    pass
    memory_logger.flush()
    model = _find_span_by_name(memory_logger.pop(), "Speech")
    assert model["span_parents"] == [parent.span_id]
    assert "400" in model["error"] and "voice" in model["error"]
    assert model["metrics"]["end"] >= model["metrics"]["start"]
    assert "time_to_first_token" not in model["metrics"]
    assert "output" not in model or model["output"] is None


@sync_async
@pytest.mark.asyncio
@pytest.mark.vcr(cassette_name="test_openai_audio_speech_capture")
async def test_openai_streaming_speech_errors_omit_partial_attachments(memory_logger, monkeypatch, is_async):
    monkeypatch.setenv("BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS", "true")
    client = wrap_openai(_client(is_async))
    manager = client.audio.speech.with_streaming_response.create(
        model="tts-1", voice="alloy", input="Hi.", response_format="wav"
    )
    if is_async:
        async with manager as response:
            stream = response.iter_bytes(128)
            assert await anext(stream)
            with pytest.raises(asyncio.CancelledError):
                await stream.athrow(asyncio.CancelledError())
    else:
        with manager as response:
            stream = response.iter_bytes(128)
            assert next(stream)
            with pytest.raises(RuntimeError, match="stopped"):
                stream.throw(RuntimeError("stopped"))
    memory_logger.flush()
    (span,) = memory_logger.pop()
    assert "error" in span
    assert span["metrics"]["end"] >= span["metrics"]["start"]
    assert span["output"] == {"content": []}
    assert not memory_logger.upload_attempts


@sync_async
@pytest.mark.asyncio
@pytest.mark.parametrize("consume_one", [False, True])
@pytest.mark.vcr(cassette_name="test_openai_audio_speech_capture")
async def test_abandoned_speech_response_finalizes_without_partial_audio(
    memory_logger, monkeypatch, is_async, consume_one
):
    import gc

    monkeypatch.setenv("BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS", "true")
    client = wrap_openai(_client(is_async))
    manager = client.audio.speech.with_streaming_response.create(
        model="tts-1", voice="alloy", input="Hi.", response_format="wav"
    )
    response = await manager.__aenter__() if is_async else manager.__enter__()
    if consume_one:
        stream = response.iter_bytes(128)
        assert await anext(stream) if is_async else next(stream)
        del stream
    # Release the real transport resource, then abandon the SDK response.
    # Its trace must finalize without asking the transport for more bytes.
    if is_async:
        await response.http_response.aclose()
    else:
        response.http_response.close()
    del response, manager
    gc.collect()
    if is_async:
        # Python first schedules async-generator close, then releases its
        # response reference. Trace finalization itself does no async work.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
    memory_logger.flush()
    (span,) = memory_logger.pop()
    assert "end" in span["metrics"]
    assert span["output"] == {"content": []}
    assert not memory_logger.upload_attempts
    gc.collect()
    assert memory_logger.pop() == []


@sync_async
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "consumption",
    [
        "empty",
        "partial",
        pytest.param(
            "exhaust",
            marks=pytest.mark.skipif(
                openai.__version__ == "1.92.0" and sys.version_info >= (3, 14),
                reason="OpenAI 1.92.0 cannot decode terminal transcription events on Python 3.14+",
            ),
        ),
    ],
)
async def test_openai_audio_transcription_streaming(memory_logger, is_async, monkeypatch, vcr, consumption):
    monkeypatch.delenv("BRAINTRUST_CAPTURE_USER_AUDIO_ATTACHMENTS", raising=False)
    assert not memory_logger.pop()

    client = wrap_openai(_client(is_async))
    start = time.time()
    recorded_case = "no_events_omits_output" if consumption == "empty" else "early_close"
    mode = "async" if is_async else "sync"
    cassette = f"test_openai_audio_transcription_streaming_{recorded_case}[{mode}].yaml"
    events = []
    with vcr.use_cassette(cassette), open(TEST_AUDIO_FILE, "rb") as f:
        create_kwargs = dict(model=STREAMING_TRANSCRIPTION_MODEL, file=f, stream=True)
        if is_async:
            stream = await client.audio.transcriptions.create(**create_kwargs)
            async with stream as traced_stream:
                if consumption == "exhaust":
                    events = [event async for event in traced_stream]
                elif consumption == "partial":
                    events = [await anext(traced_stream)]
        else:
            with client.audio.transcriptions.create(**create_kwargs) as stream:
                if consumption == "exhaust":
                    events = list(stream)
                elif consumption == "partial":
                    events = [next(stream)]
    end = time.time()

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["metadata"]["model"] == STREAMING_TRANSCRIPTION_MODEL
    assert span["metadata"]["stream"] == True
    assert span.get("input") is None
    metrics = span["metrics"]
    assert start <= metrics["start"] <= metrics["end"] <= end
    assert metrics["duration"] >= 0
    assert "seconds" not in metrics
    if events:
        assert events[0].type == "transcript.text.delta"
        assert metrics["time_to_first_token"] >= 0
    else:
        assert "output" not in span
        assert "time_to_first_token" not in metrics
    if consumption == "exhaust":
        done = events[-1]
        assert done.type == "transcript.text.done"
        assert span["output"] == done.text
        assert metrics["usage_seconds"] == 3
        native_usage = span["metadata"]["contrib.openai.usage"]
        assert native_usage["type"] == "duration"
        assert native_usage["seconds"] == 3
    else:
        assert "usage_seconds" not in metrics
        if events:
            assert span["output"] == events[0].delta


@pytest.mark.vcr
def test_openai_audio_transcription_text_format(memory_logger, monkeypatch):
    monkeypatch.setenv("BRAINTRUST_CAPTURE_USER_AUDIO_ATTACHMENTS", "true")
    """When response_format='text', the API returns a plain string (not JSON)."""
    assert not memory_logger.pop()

    client = wrap_openai(openai.OpenAI())
    with open(TEST_AUDIO_FILE, "rb") as f:
        response = client.audio.transcriptions.create(model=TRANSCRIPTION_MODEL, file=f, response_format="text")
    assert response

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["metadata"]["model"] == TRANSCRIPTION_MODEL
    assert span["metadata"]["provider"] == "openai"
    _assert_audio_input_attachment(span)
    assert span["output"] == response.strip()
    assert response.strip().lower() == TEST_TRANSCRIPT.lower()


class TestOpenAIIntegrationSetupSpans:
    """VCR-based tests verifying that OpenAIIntegration.setup() produces spans."""

    @pytest.mark.vcr
    def test_setup_stream_helper_creates_spans(self, memory_logger):
        """OpenAIIntegration.setup() should trace chat.completions.stream()."""
        assert not memory_logger.pop()

        if not hasattr(openai.OpenAI().chat.completions, "stream"):
            pytest.skip("openai.chat.completions.stream is not available in this SDK version")

        OpenAIIntegration.setup()
        client = openai.OpenAI()

        start = time.time()
        with client.chat.completions.stream(
            model=TEST_MODEL,
            messages=[{"role": "user", "content": TEST_PROMPT}],
            stream_options={"include_usage": True},
            **CHAT_OPTIONS,
        ) as stream:
            event_types = [event.type for event in stream]
            final = stream.get_final_completion()
        end = time.time()

        assert event_types
        assert "content.delta" in event_types
        assert final.choices[0].message.content
        assert "24" in final.choices[0].message.content or "twenty-four" in final.choices[0].message.content.lower()

        spans = memory_logger.pop()
        assert len(spans) == 1
        span = spans[0]
        assert_metrics_are_valid(span["metrics"], start, end)
        assert span["metadata"]["stream"] == True
        assert "extra_headers" not in span["metadata"]
        assert span["metadata"]["provider"] == "openai"
        assert TEST_MODEL in span["metadata"]["model"]
        assert TEST_PROMPT in str(span["input"])


class TestOpenAIIntegrationSetupAsyncSpans:
    """VCR-based tests verifying that OpenAIIntegration.setup() produces spans for async clients."""

    @pytest.mark.vcr
    @pytest.mark.asyncio
    async def test_setup_async_creates_spans(self, memory_logger):
        """OpenAIIntegration.setup() should create spans for async API calls."""
        assert not memory_logger.pop()

        OpenAIIntegration.setup()
        client = openai.AsyncOpenAI()
        response = await client.chat.completions.create(
            model=TEST_MODEL,
            **CHAT_OPTIONS,
            messages=[{"role": "user", "content": "Say hi async"}],
        )
        assert response.choices[0].message.content

        # Verify span was created
        spans = memory_logger.pop()
        assert len(spans) == 1
        span = spans[0]
        assert span["metadata"]["provider"] == "openai"
        assert TEST_MODEL in span["metadata"]["model"]
        assert span["input"]


class TestAutoInstrumentOpenAI:
    """Tests for auto_instrument() with OpenAI."""

    def test_auto_instrument_openai(self):
        """Test auto_instrument patches OpenAI, creates spans, and uninstrument works."""
        verify_autoinstrument_script("test_auto_openai.py")


def test_wrap_openai_wraps_images_methods():
    """wrap_openai() should instrument every OpenAI images resource method."""
    import inspect

    from wrapt import FunctionWrapper

    for client in (wrap_openai(openai.OpenAI()), wrap_openai(openai.AsyncOpenAI())):
        for method_name in ("generate", "edit", "create_variation"):
            method = inspect.getattr_static(client.images, method_name, None)
            assert isinstance(method, FunctionWrapper), f"images.{method_name} was not wrapped"


class TestOpenAIIntegrationSetupImages:
    """Non-network tests for OpenAIIntegration.setup() images patchers."""

    def test_setup_wraps_images_methods(self):
        import inspect

        from openai.resources.images import AsyncImages, Images
        from wrapt import FunctionWrapper

        OpenAIIntegration.setup()

        for cls in (Images, AsyncImages):
            for method_name in ("generate", "edit", "create_variation"):
                method = inspect.getattr_static(cls, method_name, None)
                assert isinstance(method, FunctionWrapper), f"{cls.__name__}.{method_name} was not patched"


def test_wrap_openai_and_setup_use_same_wrappers():
    """Ensure the wrapper functions used by setup() and wrap_openai() stay in sync.

    Both paths should cover the same set of wrapper callables so that the
    traced span shape is identical regardless of which entry-point the user
    chooses.  If this test fails, a wrapper was added to one path but not
    the other.
    """
    from braintrust.integrations.openai.integration import OpenAIIntegration
    from braintrust.integrations.openai.patchers import _WRAP_TARGETS

    # Collect wrapper functions from module-level patchers (setup path).
    setup_wrappers: set = set()
    for patcher in OpenAIIntegration.patchers:
        for sub in patcher.sub_patchers:
            setup_wrappers.add(sub.wrapper)

    # Collect wrapper functions from instance-level patchers (wrap_openai path).
    wrap_wrappers: set = set()
    for _path, patcher in _WRAP_TARGETS:
        for sub in patcher.sub_patchers:
            wrap_wrappers.add(sub.wrapper)

    assert setup_wrappers == wrap_wrappers, (
        f"Wrapper function mismatch between setup() and wrap_openai().\n"
        f"  Only in setup:       {setup_wrappers - wrap_wrappers}\n"
        f"  Only in wrap_openai: {wrap_wrappers - setup_wrappers}"
    )


class TestZAICompatibleOpenAI:
    """Tests for validating some ZAI compatibility with OpenAI wrapper."""

    def test_chat_completion_streaming_none_arguments(self, memory_logger):
        """Test that ChatCompletionWrapper handles None arguments in tool calls (e.g., GLM-4.6 behavior)."""
        assert not memory_logger.pop()

        # Simulate streaming results with None arguments in tool calls
        # This mimics the behavior of GLM-4.6 which returns {'arguments': None, 'name': 'weather'}
        all_results = [
            # First chunk: initial tool call with None arguments
            {
                "choices": [
                    {
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call_123",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": None,  # GLM-4.6 returns None here
                                    },
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ],
            },
            # Second chunk: subsequent tool call arguments (also None)
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "arguments": None,  # Subsequent chunks can also have None
                                    }
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ],
            },
            # Third chunk: actual arguments
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "arguments": '{"city": "New York"}',
                                    }
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ],
            },
            # Final chunk
            {
                "choices": [
                    {
                        "delta": {},
                        "finish_reason": "tool_calls",
                    }
                ],
            },
        ]

        # Process the results
        wrapper = ChatCompletionWrapper(None, None)
        result = wrapper._postprocess_streaming_results(all_results)

        # Verify the output was built correctly
        assert "output" in result
        assert len(result["output"]) == 1
        message = result["output"][0]["message"]
        assert message["role"] == "assistant"
        assert message["tool_calls"] is not None
        assert len(message["tool_calls"]) == 1

        # Verify the tool call was assembled correctly despite None arguments
        tool_call = message["tool_calls"][0]
        assert tool_call["id"] == "call_123"
        assert tool_call["type"] == "function"
        assert tool_call["function"]["name"] == "get_weather"
        # The arguments should be the concatenation: "" + "" + '{"city": "New York"}'
        assert tool_call["function"]["arguments"] == '{"city": "New York"}'

        # No spans should be generated from this unit test
        assert not memory_logger.pop()

    def test_chat_completion_streaming_audio_is_materialized_as_attachment(self, memory_logger, monkeypatch):
        monkeypatch.setenv("BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS", "true")
        assert not memory_logger.pop()

        all_results = [
            {
                "choices": [
                    {
                        "delta": {
                            "role": "assistant",
                            "audio": {
                                "id": "audio_123",
                                "transcript": "He",
                                "data": "aGU=",
                            },
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "choices": [
                    {
                        "delta": {
                            "audio": {
                                "transcript": "llo",
                                "data": "bGxv",
                                "expires_at": 123,
                            }
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        ]

        wrapper = ChatCompletionWrapper(None, None)
        result = wrapper._postprocess_streaming_results(all_results, audio_format="wav")

        message = result["output"][0]["message"]
        _assert_chat_audio_attachment(
            message["audio"],
            audio_id="audio_123",
            transcript="Hello",
            expires_at=123,
            audio_size_bytes=len(b"hello"),
            content_type="audio/wav",
            filename="generated_audio.wav",
        )
        assert not memory_logger.pop()

    def test_chat_completion_non_stream_audio_is_materialized_as_attachment(self, memory_logger, monkeypatch):
        monkeypatch.setenv("BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS", "true")
        assert not memory_logger.pop()

        output = _process_attachments_in_chat_output(
            [
                {
                    "message": {
                        "role": "assistant",
                        "audio": {
                            "id": "audio_456",
                            "transcript": "Hello",
                            "data": "aGVsbG8=",
                            "expires_at": 456,
                        },
                    }
                }
            ],
            audio_format="wav",
        )

        message = output[0]["message"]
        _assert_chat_audio_attachment(
            message["audio"],
            audio_id="audio_456",
            transcript="Hello",
            expires_at=456,
            audio_size_bytes=len(b"hello"),
            content_type="audio/wav",
            filename="generated_audio.wav",
        )
        assert not memory_logger.pop()
