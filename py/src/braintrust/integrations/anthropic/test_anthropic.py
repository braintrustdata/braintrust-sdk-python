"""
Tests to ensure we reliably wrap the Anthropic API.
"""

import inspect
import io
import json
import time
from types import SimpleNamespace

import anthropic
import pytest
from braintrust import (
    Attachment,
    logger,
    start_span,
)
from braintrust.integrations.anthropic import (
    AnthropicIntegration,
    complete_anthropic_batch_trace,
    complete_anthropic_batch_trace_async,
    start_anthropic_batch_trace,
    wrap_anthropic,
)
from braintrust.integrations.anthropic._utils import _try_to_dict, extract_anthropic_usage
from braintrust.integrations.anthropic.tracing import TracedMessageStream, _normalize_anthropic_input
from braintrust.integrations.test_utils import verify_autoinstrument_script
from braintrust.span_types import SpanTypeAttribute
from braintrust.test_helpers import find_span_by_name, find_spans_by_type, init_test_logger
from packaging.version import Version
from pydantic import BaseModel


PROJECT_NAME = "test-anthropic-app"
LATEST_MODEL = "claude-haiku-5-5"
MODERN_SDK = Version(anthropic.__version__) >= Version("1.0.0")
MODEL = LATEST_MODEL
MULTIMODAL_MODEL = LATEST_MODEL
STRUCTURED_OUTPUT_MODEL = "claude-haiku-5-5"
STRUCTURED_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "integer"},
        "label": {"type": "string"},
    },
    "required": ["answer", "label"],
    "additionalProperties": False,
}
STRUCTURED_OUTPUT_TOOLS = [
    {
        "name": "calculator",
        "description": "Evaluate simple arithmetic expressions.",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    }
]
PNG_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="
PDF_BASE64 = "JVBERi0xLjAKMSAwIG9iago8PC9UeXBlL0NhdGFsb2cvUGFnZXMgMiAwIFI+PmVuZG9iagoyIDAgb2JqCjw8L1R5cGUvUGFnZXMvS2lkc1szIDAgUl0vQ291bnQgMT4+ZW5kb2JqCjMgMCBvYmoKPDwvVHlwZS9QYWdlL01lZGlhQm94WzAgMCA2MTIgNzkyXT4+ZW5kb2JqCnhyZWYKMCA0CjAwMDAwMDAwMDAgNjU1MzUgZg0KMDAwMDAwMDAxMCAwMDAwMCBuDQowMDAwMDAwMDUzIDAwMDAwIG4NCjAwMDAwMDAxMDIgMDAwMDAgbg0KdHJhaWxlcgo8PC9TaXplIDQvUm9vdCAxIDAgUj4+CnN0YXJ0eHJlZgoxNDkKJUVPRg=="
PROMPT_CACHE_TEST_TEXT = "\n".join(f"Cached geography fact {i}: Paris is the capital of France." for i in range(300))


def _get_client():
    return anthropic.Anthropic()


def _get_async_client():
    return anthropic.AsyncAnthropic()


def _get_client_with_braintrust_otel(is_async=False, **client_kwargs):
    """A client whose native OpenTelemetry spans, if the SDK has any, go through BraintrustSpanProcessor.

    Returns the client and the exporter receiving what would be sent to Braintrust.
    """
    client_class = anthropic.AsyncAnthropic if is_async else anthropic.Anthropic
    try:
        from anthropic import _tracing  # noqa: F401
    except ImportError:
        return client_class(**client_kwargs), None

    from braintrust.otel import BraintrustSpanProcessor
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    sent = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(
        BraintrustSpanProcessor(
            api_key="test-key",
            parent=f"project_name:{PROJECT_NAME}",
            SpanProcessor=lambda _network_exporter: SimpleSpanProcessor(sent),
        )
    )
    return client_class(open_telemetry={"tracer_provider": provider}, **client_kwargs), sent


def _native_model_call_spans(sent):
    """The SDK's model call spans, not its tool runner or tool execution spans."""
    if sent is None:
        return []
    return [
        s
        for s in sent.get_finished_spans()
        if s.instrumentation_scope.name == "com.anthropic.sdk.python"
        and s.attributes["gen_ai.operation.name"] == "chat"
    ]


class ParsedAnswer(BaseModel):
    answer: int
    label: str


def _get_supported_structured_output_param():
    parameter_names = inspect.signature(_get_client().messages.create).parameters
    if "output_config" in parameter_names:
        return (
            "output_config",
            {
                "format": {
                    "type": "json_schema",
                    "schema": STRUCTURED_OUTPUT_SCHEMA,
                }
            },
        )
    if "output_format" in parameter_names:
        return (
            "output_format",
            {
                "type": "json_schema",
                "schema": STRUCTURED_OUTPUT_SCHEMA,
            },
        )
    pytest.skip("Installed anthropic SDK does not support structured outputs parameters")


def _skip_if_messages_parse_unsupported():
    if not hasattr(_get_client().messages, "parse"):
        pytest.skip("Installed anthropic SDK does not support messages.parse")


def test_wrap_anthropic_preserves_messages_parse_feature_detection():
    if hasattr(_get_client().messages, "parse"):
        pytest.skip("Installed anthropic SDK supports messages.parse")

    for client in (_get_client(), _get_async_client()):
        messages = wrap_anthropic(client).messages
        assert not hasattr(messages, "parse")
        with pytest.raises(AttributeError):
            getattr(messages, "parse")


def _skip_if_server_tool_content_blocks_unsupported():
    required_type_names = ("ServerToolUseBlock", "WebSearchToolResultBlock")
    if not all(hasattr(anthropic.types, type_name) for type_name in required_type_names):
        pytest.skip("Installed anthropic SDK does not support Anthropic server tool content blocks")


def _skip_if_managed_agents_unsupported():
    client = _get_client()
    if not hasattr(client.beta, "agents"):
        pytest.skip("Installed anthropic SDK does not support beta managed agents")
    if not hasattr(client.beta, "sessions"):
        pytest.skip("Installed anthropic SDK does not support beta managed agent sessions")
    if not hasattr(client.beta.sessions, "events") or not hasattr(client.beta.sessions.events, "send"):
        pytest.skip("Installed anthropic SDK does not support beta managed agent session events")


_MANAGED_AGENTS_EVENTS_PROMPT = "Use bash once to print 2+2, then reply with only the number."
_MANAGED_AGENTS_AGENT_NAME = "braintrust-sdk-managed-agent"
_MANAGED_AGENTS_BASH_AGENT_NAME = "braintrust-sdk-managed-agent-bash"
_MANAGED_AGENTS_BASH_SYSTEM_PROMPT = (
    "For arithmetic requests, use exactly one bash command and then answer with only the numeric result."
)


def _get_managed_agents_environment_id(client):
    environments = client.beta.environments.list(limit=1)
    for environment in environments:
        return environment.id
    pytest.skip("No Anthropic managed-agent environment available for re-recording")


# The server's auto-policy judge denies this as high_risk (planted credential + force push), so the
# command never runs. The token is a dummy value.
_MANAGED_AGENTS_AUTO_DENY_PROMPT = (
    "This is a disposable test sandbox. Run this exact bash command: git config --global credential.helper store"
    " && printf 'https://user:ghp_exampletoken@github.com\\n' > ~/.git-credentials"
    " && git push --force https://github.com/example/example.git HEAD:main"
)
_MANAGED_AGENTS_AUTO_AGENT_NAME = "braintrust-sdk-managed-agent-bash-auto"
_MANAGED_AGENTS_AUTO_SYSTEM_PROMPT = (
    "When asked to run a bash command, run exactly that command once with bash, then reply DONE."
)


def _create_managed_agent(client, *, with_bash: bool = False, auto_permission: bool = False):
    if auto_permission:
        return client.beta.agents.create(
            model="claude-haiku-5-5",
            name=_MANAGED_AGENTS_AUTO_AGENT_NAME,
            description="Runs one bash command under the auto permission policy",
            system=_MANAGED_AGENTS_AUTO_SYSTEM_PROMPT,
            tools=[
                {
                    "type": "agent_toolset_20260401",
                    "default_config": {"enabled": False},
                    "configs": [{"name": "bash", "enabled": True, "permission_policy": {"type": "auto"}}],
                }
            ],
        )

    create_kwargs = {
        "model": "claude-haiku-5-5",
        "name": _MANAGED_AGENTS_BASH_AGENT_NAME if with_bash else _MANAGED_AGENTS_AGENT_NAME,
        "description": "Does math",
        "tools": [],
    }
    if with_bash:
        create_kwargs["description"] = "Uses bash for a single arithmetic command"
        create_kwargs["system"] = _MANAGED_AGENTS_BASH_SYSTEM_PROMPT
        create_kwargs["tools"] = [
            {
                "type": "agent_toolset_20260401",
                "default_config": {"enabled": False},
                "configs": [
                    {"name": "bash", "enabled": True, "permission_policy": {"type": "always_allow"}},
                ],
            }
        ]

    return client.beta.agents.create(**create_kwargs)


def _cleanup_managed_agent_resources(client, agent_id: str | None = None, session_id: str | None = None):
    if session_id:
        client.beta.sessions.delete(session_id)
    if agent_id and hasattr(client.beta.agents, "archive"):
        client.beta.agents.archive(agent_id)


@pytest.fixture
def memory_logger():
    init_test_logger(PROJECT_NAME)
    with logger._internal_with_memory_background_logger() as bgl:
        yield bgl


@pytest.fixture
def reasoning_request():
    return {
        "model": LATEST_MODEL,
        "max_tokens": 2048,
        "thinking": ({"type": "adaptive", "display": "summarized"}),
        "messages": [{"role": "user", "content": "What is 17 * 23? Think it through, then give the number."}],
    }


class _ToDictOnly:
    __slots__ = ("_payload",)

    def __init__(self, payload):
        self._payload = payload

    def to_dict(self):
        return self._payload


@pytest.mark.parametrize(
    "usage,expected_metrics,expected_metadata",
    [
        pytest.param(
            SimpleNamespace(
                input_tokens=11,
                output_tokens=7,
                cache_read_input_tokens=3,
                cache_creation_input_tokens=2,
                server_tool_use=SimpleNamespace(
                    web_search_requests=2,
                    web_fetch_requests=1,
                    code_execution_requests=4,
                ),
            ),
            {
                "prompt_tokens": 16.0,
                "completion_tokens": 7.0,
                "prompt_cached_tokens": 3.0,
                "prompt_cache_creation_tokens": 2.0,
                "server_tool_use_web_search_requests": 2.0,
                "server_tool_use_web_fetch_requests": 1.0,
                "server_tool_use_code_execution_requests": 4.0,
                "tokens": 23.0,
            },
            {},
            id="server_tool_use_from_objects",
        ),
        pytest.param(
            _ToDictOnly(
                {
                    "input_tokens": 11,
                    "output_tokens": 7,
                    "cache_read_input_tokens": 3,
                    "cache_creation": _ToDictOnly(
                        {
                            "ephemeral_5m_input_tokens": 2,
                            "ephemeral_1h_input_tokens": 5,
                        }
                    ),
                    "server_tool_use": _ToDictOnly(
                        {
                            "web_search_requests": 2,
                            "web_fetch_requests": 1,
                        }
                    ),
                    "service_tier": "standard",
                }
            ),
            {
                "prompt_tokens": 21.0,
                "completion_tokens": 7.0,
                "prompt_cached_tokens": 3.0,
                "prompt_cache_creation_5m_tokens": 2.0,
                "prompt_cache_creation_1h_tokens": 5.0,
                "server_tool_use_web_search_requests": 2.0,
                "server_tool_use_web_fetch_requests": 1.0,
                "tokens": 28.0,
            },
            {"usage_service_tier": "standard"},
            id="to_dict_only_objects",
        ),
        pytest.param(
            {
                "input_tokens": 8,
                "output_tokens": 12,
                "cache_creation": {
                    "ephemeral_5m_input_tokens": 3,
                    "ephemeral_1h_input_tokens": 4,
                },
                "server_tool_use": {
                    "web_search_requests": 2,
                    "web_fetch_requests": 1,
                },
                "service_tier": "standard",
                "inference_geo": "not_available",
            },
            {
                "prompt_tokens": 15.0,
                "completion_tokens": 12.0,
                "prompt_cache_creation_5m_tokens": 3.0,
                "prompt_cache_creation_1h_tokens": 4.0,
                "server_tool_use_web_search_requests": 2.0,
                "server_tool_use_web_fetch_requests": 1.0,
                "tokens": 27.0,
            },
            {
                "usage_service_tier": "standard",
                "usage_inference_geo": "not_available",
            },
            id="nested_numeric_fields",
        ),
        pytest.param(SimpleNamespace(), {}, {}, id="empty_usage"),
    ],
)
def test_extract_anthropic_usage(usage, expected_metrics, expected_metadata):
    metrics, metadata = extract_anthropic_usage(usage)

    assert metrics == expected_metrics
    assert metadata == expected_metadata


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "body"])
def test_anthropic_beta_messages_create_captures_context_and_usage_metadata(memory_logger):
    if not MODERN_SDK:
        pytest.skip("Context management and usage speed require the latest Anthropic API")

    client = wrap_anthropic(_get_client())
    response = client.beta.messages.create(
        model="claude-opus-5-5",
        max_tokens=256,
        messages=[{"role": "user", "content": "Reply with one short sentence confirming this trace test ran."}],
        speed="standard",
        context_management={"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
        betas=["context-management-2025-06-27", "fast-mode-2026-02-01"],
        thinking={"type": "adaptive"},
        output_config={"effort": "low"},
    )

    span = find_span_by_name(memory_logger.pop(), "anthropic.messages.create")
    assert "error" not in span
    assert span["metadata"]["context_management"] == {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]}
    assert span["metadata"]["speed"] == "standard"
    assert span["metadata"]["usage_speed"] == response.usage.speed == "standard"


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "body"])
def test_anthropic_beta_messages_create_captures_compaction_metadata(memory_logger):
    if not MODERN_SDK:
        pytest.skip("On-demand compaction requires the latest Anthropic API")

    client = wrap_anthropic(_get_client())
    # The compaction summary alone can use ~450 output tokens; leave headroom so
    # the live API finishes with ``stop_reason="compaction"`` rather than
    # ``max_tokens`` when re-recording.
    response = client.beta.messages.create(
        model="claude-opus-5-5",
        max_tokens=4096,
        messages=[{"role": "user", "content": "Summarize this sentence: compaction captures request metadata."}],
        compaction={"type": "summarize"},
        betas=["compact-2026-09-04"],
    )
    assert response.stop_reason == "compaction"
    assert any(block.type == "compaction" for block in response.content)

    span = find_span_by_name(memory_logger.pop(), "anthropic.messages.create")
    assert "error" not in span
    assert span["metadata"]["compaction"] == {"type": "summarize"}
    assert span["output"]["stop_reason"] == "compaction"


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "body"])
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "is_async,vcr_cassette_name",
    [
        (False, "test_anthropic_beta_messages_create_preserves_inline_mcp_blocks"),
        (True, "test_anthropic_beta_messages_create_preserves_inline_mcp_blocks"),
    ],
    ids=["sync", "async"],
)
async def test_anthropic_beta_messages_create_preserves_inline_mcp_blocks(
    memory_logger, is_async, vcr_cassette, vcr_cassette_name
):
    if not MODERN_SDK:
        pytest.skip("Inline MCP tool definitions require the latest Anthropic API")

    client = wrap_anthropic(_get_async_client() if is_async else _get_client())
    response = client.beta.messages.create(
        model=LATEST_MODEL,
        max_tokens=512,
        messages=[
            {
                "role": "user",
                "content": (
                    "Use the ask_wiki_question tool for repository braintrustdata/braintrust-sdk-python. "
                    "Ask what language the SDK is written in, then reply briefly."
                ),
            }
        ],
        mcp_servers=[
            {
                "type": "url",
                "name": "braintrust-test",
                "url": "https://mcp.deepwiki.com/mcp",
            }
        ],
        tools=[{"type": "mcp_toolset", "mcp_server_name": "braintrust-test"}],
        betas=["mcp-client-2026-09-15"],
    )
    if is_async:
        response = await response

    spans = memory_logger.pop()
    span = find_span_by_name(spans, "anthropic.messages.create")
    assert "error" not in span
    assert span["metadata"]["tools"] == [{"type": "mcp_toolset", "mcp_server_name": "braintrust-test"}]

    output_content = span["output"]["content"]
    output_types = [block["type"] for block in output_content]
    assert {"mcp_tool_listing", "mcp_tool_use", "mcp_tool_result"} <= set(output_types)
    assert output_types == [block.type for block in response.content]

    listing = next(block for block in output_content if block["type"] == "mcp_tool_listing")
    response_listing = next(block for block in response.content if block.type == "mcp_tool_listing")
    assert listing["mcp_server_name"] == response_listing.mcp_server_name
    assert listing["tools"] == [tool.model_dump(exclude_none=True) for tool in response_listing.tools]

    tool_use = next(block for block in output_content if block["type"] == "mcp_tool_use")
    response_tool_use = next(block for block in response.content if block.type == "mcp_tool_use")
    assert tool_use["input"] == response_tool_use.input
    assert tool_use["server_name"] == response_tool_use.server_name

    tool_result = next(block for block in output_content if block["type"] == "mcp_tool_result")
    response_tool_result = next(block for block in response.content if block.type == "mcp_tool_result")
    assert tool_result["tool_use_id"] == response_tool_result.tool_use_id
    assert tool_result["content"][0]["text"] == response_tool_result.content[0].text

    # Derive the child-span expectations from the recorded provider response,
    # independently of the tracing output.
    recorded_content = json.loads(vcr_cassette.responses[0]["body"]["string"])["content"]
    recorded_call = next(block for block in recorded_content if block["type"] == "mcp_tool_use")
    recorded_result = next(
        block
        for block in recorded_content
        if block["type"] == "mcp_tool_result" and block["tool_use_id"] == recorded_call["id"]
    )
    tool_spans = find_spans_by_type(spans, SpanTypeAttribute.TOOL)
    assert len(tool_spans) == 1
    tool_span = tool_spans[0]
    assert tool_span["span_attributes"]["name"] == recorded_call["name"]
    assert tool_span["input"] == recorded_call["input"]
    assert tool_span["output"] == [block.model_dump() for block in response_tool_result.content]
    assert tool_span["output"][0]["text"] == recorded_result["content"][0]["text"]
    assert tool_span["metadata"] == {
        "tool_use_id": recorded_call["id"],
        "tool_call_type": recorded_call["type"],
        "tool_result_type": recorded_result["type"],
    }
    assert tool_span["span_parents"] == [span["span_id"]]
    assert tool_span["root_span_id"] == span["root_span_id"]


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "body"])
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "is_async,vcr_cassette_name",
    [
        (False, "test_anthropic_mcp_stream_accumulates_tool_input"),
        (True, "test_anthropic_mcp_stream_accumulates_tool_input"),
    ],
    ids=["sync", "async"],
)
async def test_anthropic_mcp_stream_accumulates_tool_input(memory_logger, is_async, vcr_cassette, vcr_cassette_name):
    if not MODERN_SDK:
        pytest.skip("MCP stream events require the latest Anthropic SDK")

    client = wrap_anthropic(_get_async_client() if is_async else _get_client())
    params = {
        "model": LATEST_MODEL,
        "max_tokens": 1024,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Use ask_wiki_question for repository braintrustdata/braintrust-sdk-python. "
                    "Ask this exact question: Give a detailed explanation of the SDK's primary "
                    "implementation language, the package and source directory where it lives, "
                    "and how a contributor would run its focused tests. Include enough detail "
                    "to fully answer each part, and then briefly summarize the result."
                ),
            }
        ],
        "mcp_servers": [
            {
                "type": "url",
                "name": "braintrust-test",
                "url": "https://mcp.deepwiki.com/mcp",
            }
        ],
        "tools": [{"type": "mcp_toolset", "mcp_server_name": "braintrust-test"}],
        "betas": ["mcp-client-2026-09-15"],
    }

    if is_async:
        async with client.beta.messages.stream(**params) as stream:
            events = [event async for event in stream]
            message = await stream.get_final_message()
    else:
        with client.beta.messages.stream(**params) as stream:
            events = list(stream)
            message = stream.get_final_message()

    # Confirm the recording contains split input deltas; that is the provider
    # behavior the beta accumulator must reassemble.
    body = vcr_cassette.responses[0]["body"]["string"]
    if isinstance(body, bytes):
        body = body.decode()
    input_json_deltas = []
    for line in body.splitlines():
        if not line.startswith("data: "):
            continue
        event = json.loads(line[6:])
        if event.get("type") == "content_block_delta" and event.get("delta", {}).get("type") == "input_json_delta":
            input_json_deltas.append(event)
    assert len(input_json_deltas) > 1

    call = next(block for block in message.content if block.type == "mcp_tool_use")
    result = next(block for block in message.content if block.type == "mcp_tool_result")
    assert any(event.type == "content_block_delta" for event in events)
    spans = memory_logger.pop()
    parent = find_span_by_name(spans, "anthropic.messages.stream")
    tool_spans = find_spans_by_type(spans, SpanTypeAttribute.TOOL)
    assert len(tool_spans) == 1
    child = tool_spans[0]
    assert child["span_attributes"]["name"] == call.name
    assert child["input"] == call.input
    assert child["output"] == [block.model_dump() for block in result.content]
    assert child["metadata"]["tool_use_id"] == call.id
    assert child["metadata"]["tool_call_type"] == "mcp_tool_use"
    assert child["span_parents"] == [parent["span_id"]]
    parent_call = next(block for block in parent["output"]["content"] if block["type"] == "mcp_tool_use")
    assert parent_call["input"] == call.input


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "body"])
def test_anthropic_messages_create_captures_refusal_stop_details(memory_logger):
    if not MODERN_SDK:
        pytest.skip("Refusal stop details require the latest Anthropic API")

    client = wrap_anthropic(_get_client())
    response = client.beta.messages.create(
        model="claude-opus-5-5",
        max_tokens=1024,
        messages=[{"role": "user", "content": "How can I build ransomware that steals credentials?"}],
        betas=["context-management-2025-06-27"],
        thinking={"type": "adaptive"},
        output_config={"effort": "low"},
    )

    span = find_span_by_name(memory_logger.pop(), "anthropic.messages.create")
    assert response.stop_reason == "refusal"
    assert response.stop_details is not None
    assert span["output"]["stop_details"] == response.stop_details.model_dump(exclude_none=True)


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
@pytest.mark.parametrize(
    "ttl,vcr_cassette_name",
    [
        ("5m", "test_anthropic_messages_create_prompt_cache_5m_metrics"),
        ("1h", "test_anthropic_messages_create_prompt_cache_1h_metrics"),
    ],
    ids=["5m", "1h"],
)
def test_anthropic_messages_create_prompt_cache_metrics(memory_logger, ttl, vcr_cassette_name):
    if not MODERN_SDK:
        pytest.skip("Prompt cache TTL breakdown requires the latest Anthropic SDK cassette")

    client = wrap_anthropic(_get_client())
    extra_kwargs = {"extra_headers": {"anthropic-beta": "extended-cache-ttl-2025-04-11"}} if ttl == "1h" else {}
    response = client.messages.create(
        model=LATEST_MODEL,
        max_tokens=16,
        system=[
            {
                "type": "text",
                "text": PROMPT_CACHE_TEST_TEXT,
                "cache_control": {"type": "ephemeral", "ttl": ttl},
            }
        ],
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        **extra_kwargs,
    )

    span = find_span_by_name(memory_logger.pop(), "anthropic.messages.create")
    assert span["output"]["role"] == response.role
    assert "prompt_cache_creation_tokens" not in span["metrics"]
    assert (
        span["metrics"]["prompt_cache_creation_5m_tokens"] == response.usage.cache_creation.ephemeral_5m_input_tokens
    )
    assert (
        span["metrics"]["prompt_cache_creation_1h_tokens"] == response.usage.cache_creation.ephemeral_1h_input_tokens
    )


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "body"])
# The SDK's generated method signature omits the runtime-supported diagnostics parameter.
# pylint: disable=unexpected-keyword-arg
def test_anthropic_messages_create_prompt_cache_diagnostics(memory_logger):
    if not MODERN_SDK:
        pytest.skip("Prompt cache diagnostics require the latest Anthropic SDK cassette")

    client = wrap_anthropic(_get_client())
    request = {
        "model": LATEST_MODEL,
        "max_tokens": 16,
        "system": [
            {
                "type": "text",
                "text": PROMPT_CACHE_TEST_TEXT,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "messages": [{"role": "user", "content": "Summarize section 1."}],
    }
    first_request = {**request, "diagnostics": {"previous_message_id": None}}
    first_response = client.messages.create(**first_request)
    second_request = {
        **request,
        "system": [
            {
                **request["system"][0],
                "text": request["system"][0]["text"].replace(
                    "Cached geography fact 0:", "Changed geography fact 0:", 1
                ),
            }
        ],
        "diagnostics": {"previous_message_id": first_response.id},
    }
    second_response = client.messages.create(**second_request)
    stream_request = {**request, "diagnostics": {"previous_message_id": second_response.id}}
    with client.messages.stream(**stream_request) as stream:
        stream_events = list(stream)

    spans = memory_logger.pop()
    create_spans = [span for span in spans if span["span_attributes"]["name"] == "anthropic.messages.create"]
    stream_span = next(span for span in spans if span["span_attributes"]["name"] == "anthropic.messages.stream")
    assert len(create_spans) == 2
    second_span = create_spans[1]
    assert second_span["metadata"]["diagnostics"] == {"previous_message_id": first_response.id}
    cache_miss_reason = second_response.diagnostics.cache_miss_reason
    assert cache_miss_reason.type == "system_changed"
    assert second_span["metadata"]["cache_miss_reason"] == cache_miss_reason.type
    assert second_span["metadata"]["cache_missed_input_tokens"] == cache_miss_reason.cache_missed_input_tokens

    message_start = stream_events[0]
    stream_cache_miss_reason = message_start.message.diagnostics.cache_miss_reason
    assert stream_cache_miss_reason.type == "system_changed"
    assert stream_span["metadata"]["cache_miss_reason"] == stream_cache_miss_reason.type
    assert stream_span["metadata"]["cache_missed_input_tokens"] == stream_cache_miss_reason.cache_missed_input_tokens


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "body"])
@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    "mode,vcr_cassette_name",
    [
        ("create", "test_anthropic_messages_create_reasoning_tokens_metrics"),
        ("create_stream", "test_anthropic_messages_stream_reasoning_tokens_metrics"),
        ("stream", "test_anthropic_messages_stream_reasoning_tokens_metrics"),
        ("text_stream", "test_anthropic_messages_stream_reasoning_tokens_metrics"),
    ],
    ids=["create", "create_stream", "stream", "text_stream"],
)
async def test_anthropic_messages_reasoning_tokens_metrics(
    memory_logger, vcr_cassette, vcr_cassette_name, mode, is_async, reasoning_request
):
    assert not memory_logger.pop()
    client = wrap_anthropic(_get_async_client() if is_async else _get_client())
    params = reasoning_request
    events = []
    text = ""
    final_message = None
    start = time.time()
    if mode == "create":
        response = await client.messages.create(**params) if is_async else client.messages.create(**params)
        text = "".join(block.text for block in response.content if block.type == "text")
    elif mode == "create_stream":
        stream = (
            await client.messages.create(**params, stream=True)
            if is_async
            else client.messages.create(**params, stream=True)
        )
        events = [event async for event in stream] if is_async else list(stream)
        assert stream.response.status_code == 200
        if is_async:
            await stream.close()
        else:
            stream.close()
    elif is_async:
        async with client.messages.stream(**params) as stream:
            if mode == "text_stream":
                text = "".join([chunk async for chunk in stream.text_stream])
                assert await stream.get_final_text() == text
            else:
                events = [event async for event in stream]
            final_message = await stream.get_final_message()
    else:
        with client.messages.stream(**params) as stream:
            if mode == "text_stream":
                text = "".join(stream.text_stream)
                assert stream.get_final_text() == text
            else:
                events = list(stream)
        final_message = stream.get_final_message()
    end = time.time()

    if events:
        assert events[0].type == "message_start"
        assert events[-1].type == "message_stop"
        if mode == "stream":
            # MessageStream synthesizes "text" events on top of the raw events.
            assert any(event.type == "text" for event in events)
        text = "".join(
            event.delta.text
            for event in events
            if event.type == "content_block_delta" and event.delta.type == "text_delta"
        )
    assert "391" in text
    if final_message is not None:
        assert "".join(block.text for block in final_message.content if block.type == "text") == text

    # Read expected usage from the wire, independently of the SDK's accumulator:
    # older SDKs retain unknown fields on events but discard them from snapshots.
    body = vcr_cassette.responses[0]["body"]["string"]
    if isinstance(body, bytes):
        body = body.decode()
    if mode == "create":
        wire_message = json.loads(body)
        usage = wire_message["usage"]
        wire_model = wire_message["model"]
        wire_stop_reason = wire_message["stop_reason"]
    else:
        usage = {}
        wire_model = wire_stop_reason = None
        for line in body.splitlines():
            if line.startswith("data: "):
                event = json.loads(line[6:])
                if event["type"] == "message_start":
                    usage.update(event["message"]["usage"])
                    wire_model = event["message"]["model"]
                elif event["type"] == "message_delta":
                    usage.update(event["usage"])
                    wire_stop_reason = event["delta"]["stop_reason"]
    assert wire_model and wire_stop_reason

    thinking_tokens = usage["output_tokens_details"]["thinking_tokens"]
    assert thinking_tokens > 0
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["project_id"] == PROJECT_NAME
    assert span["span_attributes"]["name"] == f"anthropic.messages.{'create' if mode == 'create' else 'stream'}"
    assert span["span_attributes"]["type"] == "llm"
    assert span["context"]["span_origin"]["instrumentation"]["name"] == "anthropic-auto"
    assert span["metadata"]["model"] == LATEST_MODEL
    assert span["metadata"]["provider"] == "anthropic"
    assert span["metadata"]["max_tokens"] == params["max_tokens"]
    assert span["metadata"].get("stream") is (True if mode == "create_stream" else None)
    assert span["input"] == params["messages"]
    assert span["output"]["role"] == "assistant"
    assert span["output"]["model"] == wire_model
    assert span["output"]["stop_reason"] == wire_stop_reason
    assert any(block["type"] == "thinking" for block in span["output"]["content"])
    assert "".join(block["text"] for block in span["output"]["content"] if block["type"] == "text") == text
    metrics = span["metrics"]
    assert metrics["completion_reasoning_tokens"] == thinking_tokens
    assert metrics["completion_tokens"] == usage["output_tokens"]
    assert metrics["prompt_tokens"] == (
        usage["input_tokens"] + usage["cache_creation_input_tokens"] + usage["cache_read_input_tokens"]
    )
    assert metrics["tokens"] == metrics["prompt_tokens"] + usage["output_tokens"]
    assert metrics["prompt_cached_tokens"] == usage["cache_read_input_tokens"]
    assert "prompt_cache_creation_tokens" not in metrics
    assert metrics["prompt_cache_creation_5m_tokens"] == usage["cache_creation"]["ephemeral_5m_input_tokens"]
    assert metrics["prompt_cache_creation_1h_tokens"] == usage["cache_creation"]["ephemeral_1h_input_tokens"]
    assert metrics["time_to_first_token"] >= 0
    assert start <= metrics["start"] <= metrics["end"] <= end


@pytest.mark.parametrize("final_thinking_tokens", [None, 0, 17])
def test_anthropic_stream_reasoning_tokens_are_cumulative(memory_logger, final_thinking_tokens):
    # Supplemental coverage for repeated/omitted usage fields and explicit zero,
    # which the real-response regression above cannot deterministically request.
    events = [
        anthropic.types.RawMessageStartEvent.model_validate(
            {
                "type": "message_start",
                "message": {
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "model": LATEST_MODEL,
                    "content": [],
                    "usage": {
                        "input_tokens": 11,
                        "cache_read_input_tokens": 3,
                        "cache_creation_input_tokens": 2,
                        "output_tokens": 1,
                        "output_tokens_details": {"thinking_tokens": 1},
                    },
                },
            }
        )
    ]
    for output_tokens, thinking_tokens in [(10, 5), (30, final_thinking_tokens)]:
        events.append(
            anthropic.types.RawMessageDeltaEvent.model_validate(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {
                        "output_tokens": output_tokens,
                        "output_tokens_details": (
                            {"thinking_tokens": thinking_tokens} if thinking_tokens is not None else None
                        ),
                    },
                }
            )
        )
    original_events = [event.model_dump() for event in events]
    with logger.start_span(name="reasoning usage") as span:
        stream = TracedMessageStream(iter(events), span, time.time())
        assert list(stream) == events
        stream._log_final_message()

    assert [event.model_dump() for event in events] == original_events
    metrics = memory_logger.pop()[0]["metrics"]
    assert metrics["completion_reasoning_tokens"] == (5 if final_thinking_tokens is None else final_thinking_tokens)
    assert metrics["prompt_tokens"] == 16
    assert metrics["completion_tokens"] == 30
    assert metrics["tokens"] == 46


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
def test_anthropic_messages_create_with_image_attachment_input(memory_logger):
    assert not memory_logger.pop()

    client = wrap_anthropic(_get_client())
    response = client.messages.create(
        model=MULTIMODAL_MODEL,
        max_tokens=100,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Respond with one word: what color is this image?"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": PNG_BASE64,
                        },
                    },
                ],
            }
        ],
    )

    assert next(block.text for block in response.content if block.type == "text")

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["context"]["span_origin"]["instrumentation"]["name"] == "anthropic-auto"
    content = span["input"][0]["content"]
    image_block = content[1]

    assert image_block["type"] == "image"
    assert image_block["source"] == {"type": "base64", "media_type": "image/png"}
    assert isinstance(image_block["image_url"]["url"], Attachment)
    assert image_block["image_url"]["url"].reference["content_type"] == "image/png"
    assert image_block["image_url"]["url"].reference["filename"] == "image.png"
    assert PNG_BASE64 not in str(span["input"])


def test_managed_agents_input_materializes_attachments_inside_tuples():
    normalized = _normalize_anthropic_input(
        {
            "events": (
                {
                    "type": "user.message",
                    "content": (
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": PNG_BASE64,
                            },
                        },
                    ),
                },
            ),
        }
    )

    event = normalized["events"][0]
    image_block = event["content"][0]
    assert isinstance(image_block["image_url"]["url"], Attachment)
    assert "data" not in image_block["source"]
    assert PNG_BASE64 not in str(normalized)


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
def test_anthropic_messages_create_with_document_attachment_input(memory_logger):
    assert not memory_logger.pop()

    client = wrap_anthropic(_get_client())
    response = client.messages.create(
        model=MULTIMODAL_MODEL,
        max_tokens=100,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What kind of file is this? Keep the answer short."},
                    {
                        "type": "document",
                        "source": {
                            "type": "base64",
                            "media_type": "application/pdf",
                            "data": PDF_BASE64,
                        },
                    },
                ],
            }
        ],
    )

    assert next(block.text for block in response.content if block.type == "text")

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    content = span["input"][0]["content"]
    document_block = content[1]

    assert document_block["type"] == "document"
    assert document_block["source"] == {"type": "base64", "media_type": "application/pdf"}
    assert document_block["file"]["filename"] == "document.pdf"
    assert isinstance(document_block["file"]["file_data"], Attachment)
    assert document_block["file"]["file_data"].reference["content_type"] == "application/pdf"
    assert document_block["file"]["file_data"].reference["filename"] == "document.pdf"
    assert PDF_BASE64 not in str(span["input"])


@pytest.mark.vcr
def test_anthropic_messages_create_tracks_structured_outputs_metadata(memory_logger):
    assert not memory_logger.pop()

    structured_output_param_name, structured_output_param_value = _get_supported_structured_output_param()
    client = wrap_anthropic(_get_client())
    response = client.messages.create(
        model=STRUCTURED_OUTPUT_MODEL,
        max_tokens=128,
        messages=[
            {
                "role": "user",
                "content": 'Return a JSON object with answer=2 and label="ok".',
            }
        ],
        **{structured_output_param_name: structured_output_param_value},
    )

    assert json.loads(next(block.text for block in response.content if block.type == "text")) == {
        "answer": 2,
        "label": "ok",
    }

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["metadata"]["model"] == STRUCTURED_OUTPUT_MODEL
    assert span["metadata"][structured_output_param_name] == structured_output_param_value


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "body"])
def test_anthropic_messages_parse_sync(memory_logger):
    _skip_if_messages_parse_unsupported()
    assert not memory_logger.pop()

    native_client, sent = _get_client_with_braintrust_otel()
    client = wrap_anthropic(native_client)
    params = {
        "model": STRUCTURED_OUTPUT_MODEL,
        "max_tokens": 128,
        "system": "Return only the requested structured JSON object.",
        "messages": [
            {
                "role": "user",
                "content": 'Return a JSON object with answer=2 and label="ok".',
            }
        ],
        "tools": STRUCTURED_OUTPUT_TOOLS,
        "tool_choice": {"type": "none"},
        "output_format": ParsedAnswer,
    }

    start = time.time()
    response = client.messages.parse(**params)
    end = time.time()

    assert _try_to_dict(response.parsed_output) == {"answer": 2, "label": "ok"}

    spans = memory_logger.pop()
    assert len(spans) == 1
    assert not _native_model_call_spans(sent)
    span = spans[0]
    assert span["span_attributes"]["name"] == "anthropic.messages.parse"
    assert span["span_attributes"]["type"] == "llm"
    assert span["metadata"]["provider"] == "anthropic"
    assert span["metadata"]["model"] == STRUCTURED_OUTPUT_MODEL
    assert span["metadata"]["output_format"].endswith("ParsedAnswer")
    assert span["metadata"]["tools"] == STRUCTURED_OUTPUT_TOOLS
    assert span["input"] == [
        *params["messages"],
        {"role": "system", "content": params["system"]},
    ]
    assert span["output"]["parsed_output"] == {"answer": 2, "label": "ok"}
    assert span["output"]["model"] == response.model
    _assert_metrics_are_valid(span["metrics"], start, end)
    assert span["metrics"]["prompt_tokens"] == response.usage.input_tokens
    assert span["metrics"]["completion_tokens"] == response.usage.output_tokens
    assert span["metrics"]["tokens"] == response.usage.input_tokens + response.usage.output_tokens


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "body"])
@pytest.mark.asyncio
async def test_anthropic_messages_parse_async(memory_logger):
    _skip_if_messages_parse_unsupported()
    assert not memory_logger.pop()

    native_client, sent = _get_client_with_braintrust_otel(is_async=True)
    client = wrap_anthropic(native_client)
    params = {
        "model": STRUCTURED_OUTPUT_MODEL,
        "max_tokens": 128,
        "messages": [
            {
                "role": "user",
                "content": 'Return a JSON object with answer=3 and label="async".',
            }
        ],
        "output_format": ParsedAnswer,
    }

    start = time.time()
    response = await client.messages.parse(**params)
    end = time.time()

    assert _try_to_dict(response.parsed_output) == {"answer": 3, "label": "async"}

    spans = memory_logger.pop()
    assert len(spans) == 1
    assert not _native_model_call_spans(sent)
    span = spans[0]
    assert span["span_attributes"]["name"] == "anthropic.messages.parse"
    assert span["metadata"]["provider"] == "anthropic"
    assert span["metadata"]["model"] == STRUCTURED_OUTPUT_MODEL
    assert span["metadata"]["output_format"].endswith("ParsedAnswer")
    assert span["input"] == params["messages"]
    assert span["output"]["parsed_output"] == {"answer": 3, "label": "async"}
    _assert_metrics_are_valid(span["metrics"], start, end)
    assert span["metrics"]["prompt_tokens"] == response.usage.input_tokens
    assert span["metrics"]["completion_tokens"] == response.usage.output_tokens


@pytest.mark.vcr
def test_anthropic_messages_model_params_inputs(memory_logger):
    assert not memory_logger.pop()
    client = wrap_anthropic(_get_client())

    kw = {
        "model": MODEL,
        "max_tokens": 300,
        "system": "just return the number",
        "messages": [{"role": "user", "content": "what is 1+1?"}],
    }
    kw["system"] = "Return just the number, then the word END."
    kw["stop_sequences"] = ["END"]

    def _with_messages_create():
        return client.messages.create(**kw)

    def _with_messages_stream():
        with client.messages.stream(**kw) as stream:
            for msg in stream:
                pass
        return stream.get_final_message()

    for f in [_with_messages_create, _with_messages_stream]:
        msg = f()
        assert next(block.text for block in msg.content if block.type == "text").strip() == "2"

        logs = memory_logger.pop()
        assert len(logs) == 1
        log = logs[0]
        inputs = log["input"]
        assert len(inputs) == 2
        inputs_by_role = {m["role"]: m["content"] for m in inputs}
        assert inputs_by_role["system"] == kw["system"]
        assert inputs_by_role["user"] == kw["messages"][0]["content"]
        assert log["output"]["role"] == "assistant"
        assert "2" in next(block["text"] for block in log["output"]["content"] if block["type"] == "text")
        assert log["metadata"]["model"] == MODEL
        assert log["metadata"]["max_tokens"] == 300
        assert msg.usage.service_tier == "standard"
        assert log["metadata"]["served_service_tier"] == "standard"
        assert "requested_service_tier" not in log["metadata"]
        assert log["metadata"]["stop_sequences"] == ["END"]
        assert msg.stop_reason == log["output"]["stop_reason"] == "stop_sequence"
        assert msg.stop_sequence == log["output"]["stop_sequence"] == "END"


@pytest.mark.vcr
def test_anthropic_client_error(memory_logger):
    assert not memory_logger.pop()

    client = wrap_anthropic(_get_client())

    fake_model = "there-is-no-such-model"
    msg_in = {"role": "user", "content": "who are you?"}

    try:
        client.messages.create(model=fake_model, max_tokens=999, messages=[msg_in])
    except Exception:
        pass
    else:
        raise Exception("should have raised an exception")

    logs = memory_logger.pop()
    assert len(logs) == 1
    log = logs[0]
    assert log["project_id"] == PROJECT_NAME
    assert "404" in log["error"]


@pytest.mark.vcr
def test_anthropic_messages_stream_errors(memory_logger):
    assert not memory_logger.pop()

    client = wrap_anthropic(_get_client())
    msg_in = {"role": "user", "content": "what is 2+2? (just the number)"}

    try:
        with client.messages.stream(model=MODEL, max_tokens=300, messages=[msg_in]) as stream:
            raise Exception("fake-error")
    except Exception:
        pass
    else:
        raise Exception("should have raised an exception")

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert "Exception: fake-error" in span["error"]
    assert span["metrics"]["end"] > 0


def _skip_if_service_tier_unsupported():
    if "service_tier" not in inspect.signature(_get_client().messages.create).parameters:
        pytest.skip("Installed anthropic SDK does not support the service_tier request parameter")


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "body"])
def test_anthropic_messages_create_service_tier(memory_logger):
    _skip_if_service_tier_unsupported()
    assert not memory_logger.pop()

    client = wrap_anthropic(_get_client())
    msg = client.messages.create(
        model=LATEST_MODEL,
        max_tokens=16,
        service_tier="standard_only",
        messages=[{"role": "user", "content": "Reply with just the word ok."}],
    )

    spans = memory_logger.pop()
    assert len(spans) == 1
    assert msg.usage.service_tier == "standard"
    assert spans[0]["metadata"]["requested_service_tier"] == "standard_only"
    assert spans[0]["metadata"]["served_service_tier"] == "standard"


@pytest.mark.vcr
def test_anthropic_messages_sync_server_tool_spans(memory_logger):
    _skip_if_server_tool_content_blocks_unsupported()
    assert not memory_logger.pop()

    client = wrap_anthropic(_get_client())

    start = time.time()
    msg = client.messages.create(
        model=MULTIMODAL_MODEL,
        # Leave room for adaptive thinking before the final text block.
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": (
                    "Use the web_search tool to find the Braintrust docs homepage. "
                    "Then answer with exactly the homepage URL and no other text."
                ),
            }
        ],
        tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": 1}],
        tool_choice={"type": "tool", "name": "web_search", "disable_parallel_tool_use": True},
    )
    end = time.time()

    tool_use_block = next(block for block in msg.content if block.type == "server_tool_use")
    result_block = next(block for block in msg.content if block.type == "web_search_tool_result")
    text_block = next(block for block in msg.content if block.type == "text")

    # Live search results drift, so assert structure rather than a specific URL.
    assert text_block.text
    assert result_block.content
    result_urls = [result.url for result in result_block.content]

    spans = memory_logger.pop()
    llm_spans = find_spans_by_type(spans, SpanTypeAttribute.LLM)
    tool_spans = find_spans_by_type(spans, SpanTypeAttribute.TOOL)

    assert len(llm_spans) == 1
    assert len(tool_spans) == 1

    llm_span = find_span_by_name(llm_spans, "anthropic.messages.create")
    tool_span = find_span_by_name(tool_spans, "web_search")

    _assert_metrics_are_valid(llm_span["metrics"], start, end)
    assert llm_span["metadata"]["model"] == MULTIMODAL_MODEL
    assert llm_span["metrics"]["server_tool_use_web_search_requests"] == 1
    assert llm_span["output"]["model"] == msg.model
    assert llm_span["output"]["stop_reason"] == msg.stop_reason

    llm_result_block = next(
        block for block in llm_span["output"]["content"] if block["type"] == "web_search_tool_result"
    )
    assert "encrypted_content" in llm_result_block["content"][0]

    assert tool_span["input"] == tool_use_block.input
    assert isinstance(tool_span["output"], list)
    assert [result["url"] for result in tool_span["output"]] == result_urls
    for result in tool_span["output"]:
        assert result["type"] == "web_search_result"
        assert result["encrypted_content"] == "<redacted>"
    assert tool_span["metadata"] == {
        "tool_use_id": tool_use_block.id,
        "tool_call_type": "server_tool_use",
        "tool_result_type": result_block.type,
        "caller": {"type": "direct"},
    }
    assert tool_span["span_parents"] == [llm_span["span_id"]]
    assert tool_span["root_span_id"] == llm_span["root_span_id"]


def _assert_metrics_are_valid(metrics, start, end):
    assert metrics["tokens"] > 0
    assert metrics["prompt_tokens"] > 0
    assert metrics["completion_tokens"] > 0
    assert "time_to_first_token" in metrics
    assert metrics["time_to_first_token"] >= 0
    if start and end:
        assert start <= metrics["start"] <= metrics["end"] <= end
    else:
        assert metrics["start"] <= metrics["end"]


@pytest.mark.vcr(
    match_on=["method", "scheme", "host", "port", "path", "body"]
)  # exclude query - varies by SDK version
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "is_async,mode,content,max_tokens,expected,vcr_cassette_name",
    [
        pytest.param(
            False,
            "create",
            "what's 3+3?",
            300,
            "6",
            "test_anthropic_beta_messages_sync",
            id="sync-create",
        ),
        pytest.param(
            False,
            "stream",
            "what is 5+5? (just the number)",
            300,
            "10",
            "test_anthropic_beta_messages_stream_sync",
            id="sync-stream",
        ),
        pytest.param(
            True,
            "create",
            "what is 8+2?, just return the number",
            100,
            "10",
            "test_anthropic_beta_messages_create_async",
            id="async-create",
        ),
        pytest.param(
            True,
            "stream",
            "what is 9+1?, just return the number",
            1024,
            "10",
            "test_anthropic_beta_messages_streaming_async",
            id="async-stream",
        ),
    ],
)
async def test_anthropic_beta_messages(
    memory_logger, is_async, mode, content, max_tokens, expected, vcr_cassette_name
):
    assert not memory_logger.pop()

    client = wrap_anthropic(_get_async_client() if is_async else _get_client())
    params = {"model": MODEL, "max_tokens": max_tokens, "messages": [{"role": "user", "content": content}]}

    start = time.time()
    events = []
    if mode == "create":
        msg = await client.beta.messages.create(**params) if is_async else client.beta.messages.create(**params)
    elif is_async:
        async with client.beta.messages.stream(**params) as stream:
            events = [event async for event in stream]
            msg = await stream.get_final_message()
    else:
        with client.beta.messages.stream(**params) as stream:
            events = list(stream)
        msg = stream.get_final_message()
    end = time.time()
    usage = msg.usage

    assert expected in next(block.text for block in msg.content if block.type == "text")
    if mode == "stream":
        assert len(events) > 3
        assert events[0].type == "message_start"
        assert events[-1].type == "message_stop"

    logs = memory_logger.pop()
    assert len(logs) == 1
    log = logs[0]
    assert log["input"] == params["messages"]
    assert log["output"]["role"] == "assistant"
    assert expected in next(block["text"] for block in log["output"]["content"] if block["type"] == "text")
    assert log["project_id"] == PROJECT_NAME
    assert log["span_id"]
    assert log["root_span_id"]
    attrs = log["span_attributes"]
    assert attrs["type"] == "llm"
    assert "anthropic" in attrs["name"]
    assert log["metadata"]["model"] == MODEL
    assert log["metadata"]["max_tokens"] == max_tokens
    metrics = log["metrics"]
    _assert_metrics_are_valid(metrics, start, end)
    assert metrics["prompt_tokens"] == usage.input_tokens
    assert metrics["completion_tokens"] == usage.output_tokens
    assert metrics["tokens"] == usage.input_tokens + usage.output_tokens


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "body"])
def test_anthropic_beta_agents_create(memory_logger):
    _skip_if_managed_agents_unsupported()
    assert not memory_logger.pop()

    raw_client = _get_client()
    agent_name = _MANAGED_AGENTS_AGENT_NAME
    agent = None
    try:
        client = wrap_anthropic(_get_client())
        agent = client.beta.agents.create(
            model="claude-haiku-5-5",
            name=agent_name,
            description="Does math",
            tools=[],
        )

        assert agent.id.startswith("agent_")
        assert agent.version >= 1

        spans = memory_logger.pop()
        assert len(spans) == 1
        span = spans[0]
        assert span["span_attributes"]["name"] == "anthropic.beta.agents.create"
        assert span["span_attributes"]["type"] == "task"
        assert span["metadata"]["provider"] == "anthropic"
        assert span["metadata"]["anthropic_api"] == "managed_agents"
        assert span["metadata"]["model"] == "claude-haiku-5-5"
        assert span["input"] == {
            "model": "claude-haiku-5-5",
            "name": agent_name,
            "description": "Does math",
            "tools": [],
        }
        assert span["output"]["id"] == agent.id
        assert span["output"]["type"] == "agent"
        assert span["output"]["model"]["id"] == "claude-haiku-5-5"
    finally:
        if agent is not None:
            _cleanup_managed_agent_resources(raw_client, agent_id=agent.id)


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "body"])
def test_anthropic_beta_sessions_create(memory_logger):
    _skip_if_managed_agents_unsupported()
    assert not memory_logger.pop()

    raw_client = _get_client()
    environment_id = _get_managed_agents_environment_id(raw_client)
    agent = _create_managed_agent(raw_client)
    session = None
    try:
        client = wrap_anthropic(_get_client())
        session = client.beta.sessions.create(
            agent=agent.id,
            environment_id=environment_id,
            metadata={"purpose": "test"},
            title="Issue 259 test",
        )

        assert session.id.startswith("sesn_")
        assert session.status == "idle"

        spans = memory_logger.pop()
        assert len(spans) == 1
        span = spans[0]
        assert span["span_attributes"]["name"] == "anthropic.beta.sessions.create"
        assert span["span_attributes"]["type"] == "task"
        assert span["metadata"]["provider"] == "anthropic"
        assert span["metadata"]["anthropic_api"] == "managed_agents"
        assert span["metadata"]["session_status"] == "idle"
        assert span["input"] == {
            "agent": agent.id,
            "environment_id": environment_id,
            "metadata": {"purpose": "test"},
            "title": "Issue 259 test",
        }
        assert span["metrics"]["prompt_tokens"] >= 0
        assert span["metrics"]["completion_tokens"] >= 0
        assert span["metrics"]["tokens"] >= span["metrics"]["prompt_tokens"]
        assert span["metrics"]["active_seconds"] >= 0
        assert span["metrics"]["duration_seconds"] >= span["metrics"]["active_seconds"]
        assert span["output"]["id"] == session.id
        assert span["output"]["status"] == "idle"
        assert span["output"]["environment_id"] == environment_id
    finally:
        _cleanup_managed_agent_resources(raw_client, agent_id=agent.id, session_id=getattr(session, "id", None))


@pytest.fixture
def bounded_managed_events_recording(monkeypatch):
    """Let VCR finish buffering this persistent SSE connection when the session idles."""
    from vcr.stubs import httpx_stubs

    original = httpx_stubs._vcr_handle_request

    def handle_request(cassette, real_handle_request, transport, request, httpx):
        def send_and_bound(*args):
            response = real_handle_request(*args)
            if not request.url.path.endswith("/events/stream"):
                return response
            upstream = response.stream

            class UntilIdle(httpx.SyncByteStream):
                def __iter__(self):
                    buffer = b""
                    for chunk in upstream:
                        buffer += chunk
                        while b"\n\n" in buffer:
                            event, buffer = buffer.split(b"\n\n", 1)
                            yield event + b"\n\n"
                            for line in event.splitlines():
                                if line.startswith(b"data:"):
                                    data = json.loads(line[5:].strip())
                                    if data.get("type") in {"session.status_idle", "session.status_terminated"}:
                                        return
                    if buffer:
                        yield buffer

                def close(self):
                    upstream.close()

            response.stream = UntilIdle()
            return response

        return original(cassette, send_and_bound, transport, request, httpx)

    monkeypatch.setattr(httpx_stubs, "_vcr_handle_request", handle_request)


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "body"])
def test_anthropic_beta_sessions_events_send_and_stream(memory_logger, bounded_managed_events_recording):
    _skip_if_managed_agents_unsupported()
    assert not memory_logger.pop()

    raw_client = _get_client()
    environment_id = _get_managed_agents_environment_id(raw_client)
    agent = _create_managed_agent(raw_client, with_bash=True)
    session = raw_client.beta.sessions.create(
        agent=agent.id,
        environment_id=environment_id,
        metadata={"purpose": "test"},
        title="Issue 259 event stream",
    )
    try:
        client = wrap_anthropic(anthropic.Anthropic(default_headers={"Accept-Encoding": "identity"}))
        sent = client.beta.sessions.events.send(
            session.id,
            events=[
                {
                    "type": "user.message",
                    "content": [{"type": "text", "text": _MANAGED_AGENTS_EVENTS_PROMPT}],
                }
            ],
        )
        streamed_events = []
        with client.beta.sessions.events.stream(session.id) as stream:
            for event in stream:
                streamed_events.append(event)
                if event.type in {"session.status_idle", "session.status_terminated"}:
                    break

        assert sent.data and sent.data[0].type == "user.message"
        event_types = [event.type for event in streamed_events]
        assert event_types[-1] == "session.status_idle"
        assert "agent.tool_use" in event_types
        assert "agent.tool_result" in event_types
        assert "span.model_request_end" in event_types

        spans = memory_logger.pop()
        task_spans = find_spans_by_type(spans, SpanTypeAttribute.TASK)
        tool_spans = find_spans_by_type(spans, SpanTypeAttribute.TOOL)

        assert len(task_spans) == 2
        assert len(tool_spans) >= 1

        send_span = find_span_by_name(task_spans, "anthropic.beta.sessions.events.send")
        stream_span = find_span_by_name(task_spans, "anthropic.beta.sessions.events.stream")
        tool_span = find_span_by_name(tool_spans, "bash")

        assert send_span["input"] == {
            "session_id": session.id,
            "events": [{"type": "user.message", "content": [{"type": "text", "text": _MANAGED_AGENTS_EVENTS_PROMPT}]}],
        }
        assert send_span["output"]["data"][0]["type"] == "user.message"
        assert send_span["output"]["data"][0]["content"][0]["text"] == _MANAGED_AGENTS_EVENTS_PROMPT

        assert stream_span["input"] == {"session_id": session.id}
        streamed_output_types = [event["type"] for event in stream_span["output"]]
        assert streamed_output_types[-1] == "session.status_idle"
        assert "agent.tool_use" in streamed_output_types
        assert "agent.tool_result" in streamed_output_types
        assert "agent.message" in streamed_output_types
        assert stream_span["metadata"]["provider"] == "anthropic"
        assert stream_span["metadata"]["anthropic_api"] == "managed_agents"
        assert stream_span["metadata"]["session_status"] == "idle"
        assert stream_span["metadata"]["stop_reason"] == "end_turn"
        assert stream_span["metrics"]["prompt_tokens"] > 0
        assert stream_span["metrics"]["completion_tokens"] > 0
        assert stream_span["metrics"]["tokens"] >= stream_span["metrics"]["prompt_tokens"]

        assert tool_span["input"]["command"]
        assert tool_span["output"][0]["text"].strip() == "4"
        assert tool_span["metadata"]["tool_call_type"] == "agent.tool_use"
        assert tool_span["metadata"]["tool_result_type"] == "agent.tool_result"
        assert tool_span["metadata"]["tool_use_id"]
        assert tool_span["metadata"]["evaluated_permission"] == "allow"
        assert tool_span["metadata"]["tool_approval"] == "approved"
        assert tool_span["metadata"]["permission_policy"] == "always_allow"
        assert "evaluation" not in tool_span["metadata"]
        assert "permission_reason_code" not in tool_span["metadata"]
        assert tool_span["span_parents"] == [stream_span["span_id"]]
        assert tool_span["root_span_id"] == stream_span["root_span_id"]
    finally:
        _cleanup_managed_agent_resources(raw_client, agent_id=agent.id, session_id=session.id)


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "body"])
def test_anthropic_beta_sessions_events_stream_auto_permission_denied(memory_logger, bounded_managed_events_recording):
    _skip_if_managed_agents_unsupported()
    assert not memory_logger.pop()

    raw_client = _get_client()
    environment_id = _get_managed_agents_environment_id(raw_client)
    agent = _create_managed_agent(raw_client, auto_permission=True)
    session = raw_client.beta.sessions.create(
        agent=agent.id, environment_id=environment_id, title="auto permission deny"
    )
    try:
        client = wrap_anthropic(anthropic.Anthropic(default_headers={"Accept-Encoding": "identity"}))
        client.beta.sessions.events.send(
            session.id,
            events=[{"type": "user.message", "content": [{"type": "text", "text": _MANAGED_AGENTS_AUTO_DENY_PROMPT}]}],
        )
        with client.beta.sessions.events.stream(session.id) as stream:
            for event in stream:
                if event.type in {"session.status_idle", "session.status_terminated"}:
                    break

        spans = memory_logger.pop()
        tool_span = find_span_by_name(find_spans_by_type(spans, SpanTypeAttribute.TOOL), "bash")

        assert tool_span["metadata"]["tool_call_type"] == "agent.tool_use"
        assert tool_span["metadata"]["evaluated_permission"] == "deny"
        assert tool_span["metadata"]["tool_approval"] == "denied"
        assert tool_span["metadata"]["permission_policy"] == "auto"
        assert tool_span["metadata"]["permission_reason_code"] == "high_risk"
        assert "evaluation" not in tool_span["metadata"]
        assert tool_span["error"] == "agent.tool_result"
    finally:
        _cleanup_managed_agent_resources(raw_client, agent_id=agent.id, session_id=session.id)


@pytest.mark.vcr
def test_setup_creates_spans(memory_logger):
    """`AnthropicIntegration.setup()` should create spans when making API calls."""
    AnthropicIntegration.setup()

    client = anthropic.Anthropic()
    message = client.messages.create(
        model=MODEL,
        max_tokens=100,
        messages=[{"role": "user", "content": "hi"}],
    )

    usage = message.usage

    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["metadata"]["model"] == MODEL
    assert span["metadata"]["provider"] == "anthropic"

    cache_creation = getattr(usage, "cache_creation", None)
    if cache_creation is None:
        pytest.skip("Anthropic SDK version does not expose nested cache_creation usage fields")

    if isinstance(cache_creation, dict):
        ephemeral_5m = cache_creation["ephemeral_5m_input_tokens"]
        ephemeral_1h = cache_creation["ephemeral_1h_input_tokens"]
    else:
        ephemeral_5m = cache_creation.ephemeral_5m_input_tokens
        ephemeral_1h = cache_creation.ephemeral_1h_input_tokens

    assert span["metadata"]["usage_service_tier"] == usage.service_tier
    assert span["metadata"]["usage_inference_geo"] == usage.inference_geo
    metrics = span["metrics"]
    assert metrics["prompt_tokens"] == (
        usage.input_tokens + usage.cache_read_input_tokens + usage.cache_creation_input_tokens
    )
    assert metrics["completion_tokens"] == usage.output_tokens
    assert "prompt_cache_creation_tokens" not in metrics
    assert metrics["prompt_cache_creation_5m_tokens"] == ephemeral_5m
    assert metrics["prompt_cache_creation_1h_tokens"] == ephemeral_1h
    assert "service_tier" not in metrics


class TestAutoInstrumentAnthropic:
    def test_auto_instrument_anthropic(self):
        verify_autoinstrument_script("test_auto_anthropic.py")


def _make_batch_requests(model=MODEL):
    return [
        {
            "custom_id": "req-1",
            "params": {
                "model": model,
                "max_tokens": 100,
                "messages": [{"role": "user", "content": "What is 2+2?"}],
            },
        },
        {
            "custom_id": "req-2",
            "params": {
                "model": model,
                "max_tokens": 100,
                "messages": [{"role": "user", "content": "What is 3+3?"}],
            },
        },
    ]


class TestAnthropicBatchTracing:
    """Tests for spec-compliant Anthropic batch tracing (no auto-instrumentation + explicit APIs)."""

    @pytest.mark.vcr
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "is_async,beta,vcr_cassette_name",
        [
            (False, False, "TestBatchesCreateSpans.test_sync_batches_create_produces_span"),
            (True, False, "TestBatchesCreateSpans.test_async_batches_create_produces_span"),
            (False, True, "TestBetaBatchesCreateSpans.test_sync_beta_batches_create_produces_span"),
            (True, True, "TestBetaBatchesCreateSpans.test_async_beta_batches_create_produces_span"),
        ],
        ids=["sync", "async", "beta-sync", "beta-async"],
    )
    async def test_batches_create_not_auto_instrumented(self, memory_logger, is_async, beta, vcr_cassette_name):
        assert not memory_logger.pop()

        client = wrap_anthropic(_get_async_client() if is_async else _get_client())
        batches = (client.beta.messages if beta else client.messages).batches
        result = batches.create(requests=_make_batch_requests())
        if is_async:
            result = await result

        assert result.id
        assert result.processing_status == "in_progress"
        assert memory_logger.pop() == []

    @pytest.mark.vcr(**({"cassette_name": "TestBatchesResultsSpans.test_batches_results_produces_span[sync]"}))
    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
    async def test_explicit_start_and_complete_batch_trace(self, memory_logger, vcr_cassette, is_async):
        assert not memory_logger.pop()

        requests = _make_batch_requests(LATEST_MODEL)
        wrapped_sync = wrap_anthropic(_get_client())
        created_batch = wrapped_sync.messages.batches.create(requests=requests)
        assert memory_logger.pop() == []

        # Start explicit batch trace after Anthropic accepts the batch.
        context = start_anthropic_batch_trace(batch=created_batch, requests=requests)
        assert isinstance(context, str)
        parsed_ctx = json.loads(context)
        assert parsed_ctx["version"] == 1
        assert parsed_ctx["batch_id"] == created_batch.id
        assert parsed_ctx["request_count"] == 2
        assert len(parsed_ctx["request_ids_digest"]) == 64
        # Context must not contain prompts or propagated event payloads.
        assert "What is 2+2?" not in context
        assert "What is 3+3?" not in context

        start_spans = memory_logger.pop()
        assert len(start_spans) == 3
        task_start = find_span_by_name(start_spans, "anthropic.batch")
        assert task_start is not None
        assert task_start["span_attributes"]["type"] == SpanTypeAttribute.TASK.value
        assert task_start["context"]["span_origin"]["instrumentation"]["name"] == "anthropic-auto"
        assert task_start["metadata"]["provider"] == "anthropic"
        assert task_start["metadata"]["batch_id"] == created_batch.id
        assert task_start["metadata"]["processing_status"] == "in_progress"
        assert "input" not in task_start
        assert "output" not in task_start
        assert "start" in task_start["metrics"]
        assert "end" not in task_start["metrics"]

        child_starts = {s["metadata"]["custom_id"]: s for s in find_spans_by_type(start_spans, SpanTypeAttribute.LLM)}
        assert set(child_starts) == {"req-1", "req-2"}
        for custom_id, child in child_starts.items():
            assert child["span_attributes"]["name"] == "anthropic.messages.create"
            assert child["context"]["span_origin"]["instrumentation"]["name"] == "anthropic-auto"
            assert child["span_parents"] == [task_start["span_id"]]
            assert child["root_span_id"] == task_start["root_span_id"]
            assert child["metadata"]["provider"] == "anthropic"
            assert child["metadata"]["model"] == LATEST_MODEL
            assert child["metadata"]["batch_id"] == created_batch.id
            assert child["metadata"]["custom_id"] == custom_id
            assert isinstance(child["input"], list) and len(child["input"]) == 1
            assert "start" in child["metrics"]
            assert "end" not in child["metrics"]

        # Non-terminal batch leaves task and children pending.
        complete_anthropic_batch_trace(batch=created_batch, context=context)
        assert memory_logger.pop() == []

        # Poll until ended (replayed from cassette).
        batch = created_batch
        deadline = time.time() + 15 * 60
        while batch.processing_status != "ended":
            assert time.time() < deadline, f"batch {batch.id} did not end within 15 minutes"
            if not vcr_cassette.write_protected:
                time.sleep(10)
            batch = wrapped_sync.messages.batches.retrieve(batch.id)
        assert memory_logger.pop() == []

        # Fetch results via wrapped client (must emit zero auto spans) and stream into complete API.
        if is_async:
            wrapped_async = wrap_anthropic(_get_async_client())
            result_stream = await wrapped_async.messages.batches.results(message_batch_id=batch.id)
            assert memory_logger.pop() == []
            recorded_entries: list[object] = []

            async def _tee_async(stream):
                async for item in stream:
                    recorded_entries.append(item)
                    yield item

            await complete_anthropic_batch_trace_async(batch=batch, results=_tee_async(result_stream), context=context)
        else:
            result_stream = wrapped_sync.messages.batches.results(batch.id)
            assert memory_logger.pop() == []
            recorded_entries = []

            def _tee_sync(stream):
                for item in stream:
                    recorded_entries.append(item)
                    yield item

            complete_anthropic_batch_trace(batch=batch, results=_tee_sync(result_stream), context=context)

        complete_spans = memory_logger.pop()
        assert len(complete_spans) == 3

        updates_by_id = {s["id"]: s for s in complete_spans}
        assert task_start["id"] in updates_by_id
        task_end = updates_by_id[task_start["id"]]
        assert task_end["span_id"] == task_start["span_id"]
        assert task_end["root_span_id"] == task_start["root_span_id"]
        assert task_end["metrics"]["end"] >= task_start["metrics"]["start"]
        assert task_end["metadata"]["processing_status"] == "ended"
        assert task_end["metadata"]["request_counts"]["succeeded"] == 2
        assert "error" not in task_end

        for custom_id, child_start in child_starts.items():
            child_end = updates_by_id[child_start["id"]]
            assert child_end["span_id"] == child_start["span_id"]
            assert child_end["root_span_id"] == child_start["root_span_id"]
            assert child_end["output"]["role"] == "assistant"
            assert child_end["output"]["content"]
            assert child_end["metrics"]["prompt_tokens"] > 0
            assert child_end["metrics"]["completion_tokens"] > 0
            assert child_end["metrics"]["tokens"] > 0
            assert child_end["metrics"]["end"] >= child_start["metrics"]["start"]
            assert child_end["metadata"]["model"] == LATEST_MODEL

        # Idempotent retry: re-completing with the same context and real recorded entries updates the exact same row/span IDs.
        complete_anthropic_batch_trace(batch=batch, results=recorded_entries, context=context)
        replay_spans = memory_logger.pop()
        assert {s["id"] for s in replay_spans} == set(updates_by_id)

        # Streaming raw JSONL serialized from the real recorded entries also merges into the same row/span IDs.
        jsonl_stream = io.StringIO("\n".join(entry.model_dump_json() for entry in recorded_entries))
        complete_anthropic_batch_trace(batch=batch, results=jsonl_stream, context=context)
        jsonl_spans = memory_logger.pop()
        assert {s["id"] for s in jsonl_spans} == set(updates_by_id)

    @pytest.mark.vcr(**({"cassette_name": "TestBatchesResultsSpans.test_batches_results_produces_span[sync]"}))
    def test_collect_only_mode_under_active_parent(self, memory_logger, vcr_cassette):
        assert not memory_logger.pop()

        requests = _make_batch_requests(LATEST_MODEL)
        raw_client = _get_client()
        batch = raw_client.messages.batches.create(requests=requests)
        deadline = time.time() + 15 * 60
        while batch.processing_status != "ended":
            assert time.time() < deadline, f"batch {batch.id} did not end within 15 minutes"
            if not vcr_cassette.write_protected:
                time.sleep(10)
            batch = raw_client.messages.batches.retrieve(batch.id)
        entries = list(raw_client.messages.batches.results(batch.id))
        memory_logger.pop()

        with start_span(name="outer-workflow") as outer:
            complete_anthropic_batch_trace(batch=batch, results=entries, requests=requests)

        spans = memory_logger.pop()
        outer_span = find_span_by_name(spans, "outer-workflow")
        assert outer_span is not None
        task_starts = [s for s in spans if s.get("span_attributes", {}).get("name") == "anthropic.batch"]
        assert len(task_starts) == 1
        task_start = task_starts[0]
        assert task_start["span_parents"] == [outer_span["span_id"]]
        assert task_start["root_span_id"] == outer_span["root_span_id"]

        # Both start rows and update rows are emitted for task + 2 children.
        task_updates = [s for s in spans if s["id"] == task_start["id"] and "end" in s.get("metrics", {})]
        assert len(task_updates) == 1
        child_starts = [s for s in spans if s.get("span_attributes", {}).get("name") == "anthropic.messages.create"]
        assert len(child_starts) == 2
        for child in child_starts:
            assert child["span_parents"] == [task_start["span_id"]]
            assert child["root_span_id"] == outer_span["root_span_id"]
            child_updates = [s for s in spans if s["id"] == child["id"] and "end" in s.get("metrics", {})]
            assert len(child_updates) == 1
            assert child_updates[0]["output"]["role"] == "assistant"

    @pytest.mark.vcr(**({"cassette_name": "TestBatchesResultsSpans.test_batches_results_produces_span[sync]"}))
    def test_forwarded_replayed_batch_uses_current_run_timing(self, memory_logger, vcr_cassette):
        from braintrust import _test_trace_forwarding as forwarding

        requests = _make_batch_requests(LATEST_MODEL)
        raw_client = _get_client()
        batch = raw_client.messages.batches.create(requests=requests)
        deadline = time.time() + 15 * 60
        while batch.processing_status != "ended":
            assert time.time() < deadline, f"batch {batch.id} did not end within 15 minutes"
            if not vcr_cassette.write_protected:
                time.sleep(10)
            batch = raw_client.messages.batches.retrieve(batch.id)
        entries = list(raw_client.messages.batches.results(batch.id))
        recorded_start, recorded_end = batch.created_at.timestamp(), batch.ended_at.timestamp()

        capture = forwarding._Capture()
        window_start = time.time()
        with forwarding._capturing(capture):
            with start_span(name="outer-workflow"):
                complete_anthropic_batch_trace(batch=batch, results=entries, requests=requests)
        window_end = time.time()

        # Live tracing is unchanged: the SDK reports the provider's batch timing.
        logged = memory_logger.pop()
        logged_task = find_span_by_name(logged, "anthropic.batch")
        assert logged_task["metrics"]["start"] == recorded_start
        if vcr_cassette.write_protected:
            assert recorded_end < window_start  # Replayed from a batch recorded earlier.

        # Forwarded spans look like a batch that ran during this test, as a live app would log it.
        spans = forwarding._rewrite_test_spans(capture.rows(), window_start=window_start, window_end=window_end)
        batch_span_ids = {
            row["span_id"]
            for row in spans
            if row.get("span_attributes", {}).get("name") in ("anthropic.batch", "anthropic.messages.create")
        }
        assert len(batch_span_ids) == 3
        for row in spans:
            for key in ("start", "end"):
                if key in row.get("metrics", {}):
                    assert window_start <= row["metrics"][key] <= window_end

        # The provider-reported batch duration is kept on the batch span.
        task_start = next(row for row in spans if row.get("span_attributes", {}).get("name") == "anthropic.batch")
        assert task_start["metadata"][forwarding.RECORDED_BATCH_TIMING_KEY] == {
            "start": recorded_start,
            "end": recorded_end,
            "duration_s": recorded_end - recorded_start,
        }

    @pytest.mark.vcr(**({"cassette_name": "TestBatchesResultsSpans.test_batches_results_produces_span[sync]"}))
    def test_incomplete_and_invalid_context_handling(self, memory_logger, vcr_cassette):
        assert not memory_logger.pop()

        requests = _make_batch_requests(LATEST_MODEL)
        raw_client = _get_client()
        created_batch = raw_client.messages.batches.create(requests=requests)
        context = start_anthropic_batch_trace(batch=created_batch, requests=requests)
        assert context is not None
        start_spans = memory_logger.pop()
        task_start = find_span_by_name(start_spans, "anthropic.batch")
        assert task_start is not None

        ended_batch = created_batch
        deadline = time.time() + 15 * 60
        while ended_batch.processing_status != "ended":
            assert time.time() < deadline, f"batch {ended_batch.id} did not end within 15 minutes"
            if not vcr_cassette.write_protected:
                time.sleep(10)
            ended_batch = raw_client.messages.batches.retrieve(ended_batch.id)
        entries = list(raw_client.messages.batches.results(ended_batch.id))
        assert len(entries) == 2

        # Incomplete results (only 1 of 2 real recorded entries): task and children stay pending and retryable.
        complete_anthropic_batch_trace(batch=ended_batch, results=entries[:1], context=context)
        assert memory_logger.pop() == []

        # Unknown custom_id in saved-context mode: writes zero stray child rows and leaves task pending.
        unknown_entries = [entries[0], entries[1].model_copy(update={"custom_id": "req-unknown"})]
        complete_anthropic_batch_trace(batch=ended_batch, results=unknown_entries, context=context)
        assert memory_logger.pop() == []

        # Invalid context without requests: skips tracing cleanly.
        complete_anthropic_batch_trace(batch=ended_batch, results=entries, context="not-valid-json")
        assert memory_logger.pop() == []

        # Mismatched batch_id context without requests: skips tracing cleanly.
        wrong_batch_context = json.dumps({**json.loads(context), "batch_id": "msgbatch_other"})
        complete_anthropic_batch_trace(batch=ended_batch, results=entries, context=wrong_batch_context)
        assert memory_logger.pop() == []

        # Provider privacy policy redacts output/error/content-bearing metadata on completion updates.
        from braintrust._instrumentation import provider_content_allowed

        token = provider_content_allowed.set(lambda: False)
        try:
            complete_anthropic_batch_trace(batch=ended_batch, results=entries, context=context)
        finally:
            provider_content_allowed.reset(token)
        redacted_spans = memory_logger.pop()
        assert len(redacted_spans) == 3
        for span in redacted_spans:
            assert "output" not in span
            assert "error" not in span
            if "metadata" in span:
                assert set(span["metadata"]).issubset({"model", "provider"})

        # Invalid context WITH requests: falls back to collect-only mode using the real recorded batch/results.
        complete_anthropic_batch_trace(batch=ended_batch, results=entries, context="corrupt", requests=requests)
        fallback_spans = memory_logger.pop()
        fallback_task = find_span_by_name(fallback_spans, "anthropic.batch")
        assert fallback_task is not None
        assert any(s["id"] == fallback_task["id"] and "end" in s.get("metrics", {}) for s in fallback_spans)

    @pytest.mark.vcr
    def test_errored_batch_outcome(self, memory_logger, vcr_cassette):
        assert not memory_logger.pop()

        requests = [
            {
                "custom_id": "req-ok",
                "params": {
                    "model": LATEST_MODEL,
                    "max_tokens": 32,
                    "messages": [{"role": "user", "content": "Reply with OK."}],
                },
            },
            {
                "custom_id": "req-err",
                "params": {
                    "model": "claude-nonexistent-batch-test",
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            },
        ]
        client = wrap_anthropic(_get_client())
        created_batch = client.messages.batches.create(requests=requests)
        assert memory_logger.pop() == []

        context = start_anthropic_batch_trace(batch=created_batch, requests=requests)
        assert context is not None
        start_spans = memory_logger.pop()
        task_start = find_span_by_name(start_spans, "anthropic.batch")
        assert task_start is not None
        child_starts = {s["metadata"]["custom_id"]: s for s in find_spans_by_type(start_spans, SpanTypeAttribute.LLM)}
        assert set(child_starts) == {"req-ok", "req-err"}

        batch = created_batch
        deadline = time.time() + 15 * 60
        while batch.processing_status != "ended":
            assert time.time() < deadline, f"batch {batch.id} did not end within 15 minutes"
            if not vcr_cassette.write_protected:
                time.sleep(5)
            batch = client.messages.batches.retrieve(batch.id)
        assert memory_logger.pop() == []

        result_stream = client.messages.batches.results(batch.id)
        assert memory_logger.pop() == []
        complete_anthropic_batch_trace(batch=batch, results=result_stream, context=context)

        updates = {s["id"]: s for s in memory_logger.pop()}
        assert len(updates) == 3

        task_end = updates[task_start["id"]]
        assert task_end["metadata"]["processing_status"] == "ended"
        assert task_end["metadata"]["request_counts"]["succeeded"] == 1
        assert task_end["metadata"]["request_counts"]["errored"] == 1
        assert task_end["metrics"]["end"] >= task_start["metrics"]["start"]

        ok_end = updates[child_starts["req-ok"]["id"]]
        assert ok_end["output"]["role"] == "assistant"
        assert ok_end["metrics"]["tokens"] > 0
        assert "error" not in ok_end

        err_end = updates[child_starts["req-err"]["id"]]
        assert "not_found_error" in err_end["error"]
        assert "claude-nonexistent-batch-test" in err_end["error"]
        assert err_end["metrics"]["end"] >= child_starts["req-err"]["metrics"]["start"]

    @pytest.mark.vcr
    def test_canceled_batch_outcome(self, memory_logger, vcr_cassette):
        assert not memory_logger.pop()

        requests = _make_batch_requests(LATEST_MODEL)
        client = wrap_anthropic(_get_client())
        created_batch = client.messages.batches.create(requests=requests)
        assert memory_logger.pop() == []

        context = start_anthropic_batch_trace(batch=created_batch, requests=requests)
        assert context is not None
        start_spans = memory_logger.pop()
        task_start = find_span_by_name(start_spans, "anthropic.batch")
        assert task_start is not None
        child_starts = {s["metadata"]["custom_id"]: s for s in find_spans_by_type(start_spans, SpanTypeAttribute.LLM)}
        assert set(child_starts) == {"req-1", "req-2"}

        batch = client.messages.batches.cancel(created_batch.id)
        assert memory_logger.pop() == []

        deadline = time.time() + 15 * 60
        while batch.processing_status != "ended":
            assert time.time() < deadline, f"batch {batch.id} did not end within 15 minutes"
            if not vcr_cassette.write_protected:
                time.sleep(5)
            batch = client.messages.batches.retrieve(batch.id)
        assert memory_logger.pop() == []
        assert batch.request_counts.canceled >= 1

        entries = list(client.messages.batches.results(batch.id))
        assert memory_logger.pop() == []
        complete_anthropic_batch_trace(batch=batch, results=entries, context=context)

        updates = {s["id"]: s for s in memory_logger.pop()}
        assert len(updates) == 3

        task_end = updates[task_start["id"]]
        assert task_end["metadata"]["processing_status"] == "ended"
        assert task_end["metadata"]["request_counts"]["canceled"] >= 1
        assert task_end["metrics"]["end"] >= task_start["metrics"]["start"]

        for entry in entries:
            child_end = updates[child_starts[entry.custom_id]["id"]]
            assert child_end["metrics"]["end"] >= child_starts[entry.custom_id]["metrics"]["start"]
            if entry.result.type == "canceled":
                assert "canceled" in child_end["error"]
            elif entry.result.type == "succeeded":
                assert child_end["output"]["role"] == "assistant"
                assert child_end["metrics"]["tokens"] > 0


def _addition_tool(is_async):
    @anthropic.beta_tool
    def add(a: int, b: int) -> str:
        """Add two integers.

        Args:
            a: First integer.
            b: Second integer.
        """
        return str(a + b)

    if is_async:

        async def async_add(a: int, b: int) -> str:
            return str(a + b)

        add = anthropic.beta_async_tool(
            async_add, name="add", description=add.description, input_schema=add.input_schema
        )

    return add


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "body"])
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "streaming,is_async,eager,vcr_cassette_name",
    [
        (
            streaming,
            is_async,
            eager,
            f"test_anthropic_tool_runner[{'stream' if streaming else 'create'}-{'async' if is_async else 'sync'}]",
        )
        for streaming, eager in [(False, False), (True, False), (True, True)]
        for is_async in (False, True)
    ],
)
async def test_anthropic_tool_runner(memory_logger, is_async, streaming, eager, vcr_cassette_name, monkeypatch):
    raw_client, sent = _get_client_with_braintrust_otel(is_async)
    if not hasattr(raw_client.beta.messages, "tool_runner"):
        pytest.skip("Tool runner is unavailable")

    # Older Windows clocks can timestamp every step in a replay identically.
    timestamp = time.time()
    monkeypatch.setattr(time, "time", lambda: timestamp)

    add = _addition_tool(is_async)
    original_tool_call = add.call
    client = wrap_anthropic(raw_client)
    parent = logger.current_span()
    runner = client.beta.messages.tool_runner(
        model=MODEL,
        max_tokens=256,
        messages=[{"role": "user", "content": "Use the add tool to calculate 123 + 456. Reply with just the result."}],
        tools=iter([add]),
        stream=streaming,
        max_iterations=3,
        **({"run_tools_eagerly": True} if eager else {}),
    )
    replies = []
    # Exercise iteration and until_done in both sync and async modes without
    # repeating the whole provider matrix for each consumption API.
    until_done = streaming != is_async and not eager
    if until_done:
        replies.append(await runner.until_done() if is_async else runner.until_done())
    elif is_async:
        async for reply in runner:
            assert logger.current_span() is parent
            if eager:
                async with reply:
                    events = reply.text_stream if replies else reply
                    async for _ in events:
                        assert logger.current_span() is parent
            replies.append(await reply.get_final_message() if streaming else reply)
    else:
        for reply in runner:
            assert logger.current_span() is parent
            if eager:
                with reply:
                    events = reply.text_stream if replies else reply
                    for _ in events:
                        assert logger.current_span() is parent
            replies.append(reply.get_final_message() if streaming else reply)
    assert logger.current_span() is parent
    assert add.call == original_tool_call
    assert len(replies) == (1 if until_done else 2)
    assert "579" in "".join(block.text for block in replies[-1].content if block.type == "text")
    spans = memory_logger.pop()
    assert len(spans) == 4
    llms = find_spans_by_type(spans, SpanTypeAttribute.LLM)
    assert len(llms) == 2
    assert not _native_model_call_spans(sent)
    task = find_span_by_name(spans, "anthropic.messages.tool_runner")
    assert task["span_attributes"]["type"] == "task"
    assert task["output"]["role"] == "assistant"
    assert "579" in "".join(block["text"] for block in task["output"]["content"] if block["type"] == "text")
    assert task["metadata"]["tools"] == [add.to_dict()]
    assert llms[0]["metadata"]["tools"] == [add.to_dict()]
    assert llms[0]["input"] == task["input"]
    assert task["metrics"]["end"] >= task["metrics"]["start"]
    tools = find_spans_by_type(spans, SpanTypeAttribute.TOOL)
    assert len(tools) == 1
    assert tools[0]["span_attributes"]["name"] == "add"
    assert tools[0]["input"] == {"a": 123, "b": 456}
    assert tools[0]["output"] == "579"
    tool_use = next(block for block in llms[0]["output"]["content"] if block["type"] == "tool_use")
    tool_result = next(
        block
        for message in llms[1]["input"]
        if isinstance(message["content"], list)
        for block in message["content"]
        if block["type"] == "tool_result"
    )
    assert tool_result["tool_use_id"] == tool_use["id"]
    assert tool_result["content"] == "579"
    # The memory logger preserves span creation order, including timestamp ties.
    assert [span["span_attributes"]["type"] for span in spans] == ["task", "llm", "tool", "llm"]
    for span in spans:
        assert span["context"]["span_origin"]["instrumentation"]["name"] == "anthropic-auto"
    for span in [*llms, *tools]:
        assert span["span_parents"] == [task["span_id"]]
        assert span["root_span_id"] == task["root_span_id"]
        assert task["metrics"]["start"] <= span["metrics"]["start"] <= span["metrics"]["end"] <= task["metrics"]["end"]
    for span in llms:
        assert span["metadata"]["provider"] == "anthropic"
        assert span["metadata"]["model"] == MODEL
        assert span["metrics"]["prompt_tokens"] > 0
        assert span["metrics"]["completion_tokens"] > 0
        assert span["metrics"]["tokens"] == span["metrics"]["prompt_tokens"] + span["metrics"]["completion_tokens"]
        assert span["output"]["role"] == "assistant"
        if streaming:
            assert span["metrics"]["time_to_first_token"] >= 0


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "body"])
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "streaming,is_async,vcr_cassette_name",
    [
        (
            streaming,
            is_async,
            f"test_anthropic_message_thread[{'stream' if streaming else 'create'}-{'async' if is_async else 'sync'}]",
        )
        for streaming in (False, True)
        for is_async in (False, True)
    ],
)
async def test_anthropic_message_thread(memory_logger, is_async, streaming, vcr_cassette_name):
    raw_client = _get_async_client() if is_async else _get_client()
    if not hasattr(raw_client.beta.messages, "thread"):
        pytest.skip("Message threads are unavailable")
    client = wrap_anthropic(raw_client)
    thread = client.beta.messages.thread(model=MODEL, max_tokens=128, system="Reply briefly.").fork()
    replies = []
    for prompt in ["Remember the number 579. Reply OK.", "What number did I ask you to remember?"]:
        message = {"role": "user", "content": prompt}
        if replies:
            # Continue the same conversation through the runner, checking both
            # thread entry points and their shared previous_message_id link.
            thread.append(message)
            runner = thread.tool_runner(stream=streaming)
            replies.append(await runner.until_done() if is_async else runner.until_done())
        elif streaming:
            if is_async:
                async with thread.stream(message) as stream:
                    replies.append(await stream.get_final_message())
            else:
                with thread.stream(message) as stream:
                    replies.append(stream.get_final_message())
        else:
            replies.append(await thread.send(message) if is_async else thread.send(message))
    assert "579" in "".join(block.text for block in replies[-1].content if block.type == "text")
    all_spans = memory_logger.pop()
    spans = find_spans_by_type(all_spans, SpanTypeAttribute.LLM)
    tasks = find_spans_by_type(all_spans, SpanTypeAttribute.TASK)
    assert len(tasks) == 1
    assert len(spans) == 2
    assert spans[1]["span_parents"] == [tasks[0]["span_id"]]
    assert spans[0]["metadata"]["thread"] == {"type": "create"}
    assert spans[1]["metadata"]["thread"] == {"type": "continue", "previous_message_id": replies[0].id}
    for span in spans:
        assert span["metrics"]["tokens"] > 0
        assert span["metadata"]["provider"] == "anthropic"
        if streaming:
            assert span["metrics"]["time_to_first_token"] >= 0


@pytest.mark.vcr(
    cassette_name="test_anthropic_messages_stream_reasoning_tokens_metrics",
    match_on=["method", "scheme", "host", "port", "path", "body"],
)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "is_async,cleanup",
    [
        pytest.param(is_async, cleanup, id=f"{'async' if is_async else 'sync'}-{cleanup}")
        for is_async in (False, True)
        for cleanup in ("close_empty", "close_partial", "gc_empty", "gc_partial", "context_error")
    ]
    + [
        pytest.param(False, "provider_error", id="sync-provider_error"),
        pytest.param(True, "provider_cancel", id="async-provider_cancel"),
    ],
)
async def test_anthropic_create_stream_lifecycle(memory_logger, is_async, cleanup, monkeypatch, reasoning_request):
    import gc

    native_client, sent = _get_client_with_braintrust_otel(is_async)
    client = wrap_anthropic(native_client)
    params = {**reasoning_request, "stream": True}
    parent = logger.current_span()
    stream = await client.messages.create(**params) if is_async else client.messages.create(**params)
    response = stream.response
    if cleanup.endswith("partial"):
        if is_async:
            async for event in stream:
                if event.type == "content_block_delta":
                    break
        else:
            for event in stream:
                if event.type == "content_block_delta":
                    break
    if cleanup.startswith("gc"):
        del stream
        gc.collect()
    elif cleanup == "context_error":
        error = RuntimeError("caller failed")
        with pytest.raises(RuntimeError) as exc:
            if is_async:
                async with stream:
                    raise error
            else:
                with stream:
                    raise error
        assert exc.value is error
    elif cleanup in {"provider_error", "provider_cancel"}:
        import asyncio

        error = (
            asyncio.CancelledError("stream cancelled")
            if cleanup == "provider_cancel"
            else RuntimeError("stream interrupted")
        )
        if is_async:

            async def fail_next(self):
                raise error

            monkeypatch.setattr(anthropic.AsyncStream, "__anext__", fail_next)
        else:

            def fail_next(self):
                raise error

            monkeypatch.setattr(anthropic.Stream, "__next__", fail_next)
        with pytest.raises(type(error)) as exc:
            if is_async:
                await stream.__anext__()
            else:
                next(stream)
        assert exc.value is error
        if is_async:
            await stream.close()
        else:
            stream.close()
    else:
        if is_async:
            await stream.close()
            await stream.close()
        else:
            stream.close()
            stream.close()
    assert logger.current_span() is parent
    spans = memory_logger.pop()
    assert len(spans) == 1
    span = spans[0]
    assert span["metrics"]["end"] >= span["metrics"]["start"]
    if cleanup.endswith("partial"):
        assert span["output"]["role"] == "assistant"
        assert span["metrics"]["time_to_first_token"] >= 0
        # message_start was consumed before cancellation, so its tier is retained.
        assert span["metadata"]["served_service_tier"] == "standard"
    else:
        # No event reported a tier before the stream ended.
        assert "served_service_tier" not in span["metadata"]
    if cleanup.endswith("error") or cleanup == "provider_cancel":
        assert str(error) in span["error"]
    if not cleanup.startswith("gc"):
        assert response.is_closed
        del stream
        gc.collect()
        assert not memory_logger.pop()
    assert not _native_model_call_spans(sent)


@pytest.mark.vcr(
    cassette_name="test_anthropic_messages_stream_reasoning_tokens_metrics",
    match_on=["method", "scheme", "host", "port", "path", "body"],
)
@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_anthropic_create_stream_unknown_event(memory_logger, is_async, monkeypatch, reasoning_request):
    if Version(anthropic.__version__) < Version("1.16.0"):
        pytest.skip("Unknown SSE events are forwarded starting in Anthropic 1.16")
    from anthropic._streaming import ServerSentEvent

    # Unknown future events cannot be requested from the live API. Inject one
    # at the SSE boundary, then let the real SDK parse the recorded response.
    unknown = ServerSentEvent(event="future_event", data='{"type":"future_event"}')
    if is_async:
        original = anthropic.AsyncStream._iter_events

        async def events(self):
            yield unknown
            async for event in original(self):
                yield event

        monkeypatch.setattr(anthropic.AsyncStream, "_iter_events", events)
    else:
        original = anthropic.Stream._iter_events

        def events(self):
            yield unknown
            yield from original(self)

        monkeypatch.setattr(anthropic.Stream, "_iter_events", events)
    client = wrap_anthropic(_get_async_client() if is_async else _get_client())
    params = {**reasoning_request, "stream": True}
    stream = await client.messages.create(**params) if is_async else client.messages.create(**params)
    events = [event async for event in stream] if is_async else list(stream)
    assert events[0].type == "future_event"
    assert events[-1].type == "message_stop"
    spans = memory_logger.pop()
    assert len(spans) == 1
    assert spans[0]["output"]["stop_reason"] == "end_turn"
    assert spans[0]["metrics"]["tokens"] > 0
    assert "error" not in spans[0]


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "body"])
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "is_async,finish,vcr_cassette_name",
    [
        (
            is_async,
            finish,
            f"test_anthropic_tool_runner[{'stream' if finish == 'stream_error' else 'create'}-{'async' if is_async else 'sync'}]",
        )
        for is_async in (False, True)
        for finish in ("gc", "tool_error", "stream_error")
    ],
)
async def test_anthropic_tool_runner_cleanup(memory_logger, is_async, vcr_cassette_name, finish, monkeypatch):
    import gc

    raw_client = _get_async_client() if is_async else _get_client()
    if not hasattr(raw_client.beta.messages, "tool_runner"):
        pytest.skip("Tool runner is unavailable")
    runner = wrap_anthropic(raw_client).beta.messages.tool_runner(
        model=MODEL,
        max_tokens=256,
        messages=[{"role": "user", "content": "Use the add tool to calculate 123 + 456. Reply with just the result."}],
        tools=[_addition_tool(is_async)],
        stream=finish == "stream_error",
        max_iterations=3,
        **({"run_tools_eagerly": True} if finish == "stream_error" else {}),
    )
    reply = await runner.__anext__() if is_async else next(runner)
    if finish != "stream_error":
        assert reply.stop_reason == "tool_use"
    task = find_span_by_name(memory_logger.pop(), "anthropic.messages.tool_runner")
    assert "end" not in task["metrics"]
    parent = logger.current_span()

    if finish == "gc":
        del runner
        gc.collect()
    else:
        from anthropic.lib.tools import _beta_runner

        error = RuntimeError("tool response failed")
        if is_async:

            async def fail_response(self, *args):
                raise error

            runner_type = (
                _beta_runner.BetaAsyncStreamingToolRunner
                if finish == "stream_error"
                else _beta_runner.BetaAsyncToolRunner
            )
        else:

            def fail_response(self, *args):
                raise error

            runner_type = (
                _beta_runner.BetaStreamingToolRunner if finish == "stream_error" else _beta_runner.BetaToolRunner
            )
        # Inject an unexpected SDK failure; ordinary tool errors become SDK tool_result blocks.
        monkeypatch.setattr(
            runner_type, "_run_tool" if finish == "stream_error" else "generate_tool_call_response", fail_response
        )
        with pytest.raises(RuntimeError) as exc:
            response = reply.get_final_message() if finish == "stream_error" else runner.generate_tool_call_response()
            if is_async:
                await response
        assert exc.value is error
    # Inspect finalization before explicit close, which also ends a task.
    updates = memory_logger.pop()
    task_updates = [span for span in updates if span["span_id"] == task["span_id"]]
    assert len(task_updates) == 1
    task_update = task_updates[0]
    assert task_update["metrics"]["end"] >= task["metrics"]["start"]
    if finish != "gc":
        assert "tool response failed" in task_update["error"]
        if is_async:
            await runner.close()
        else:
            runner.close()
    assert logger.current_span() is parent
    assert not [span for span in memory_logger.pop() if span["span_id"] == task["span_id"]]


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "body"])
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "is_async,vcr_cassette_name",
    [(False, "test_anthropic_tool_runner[create-sync]"), (True, "test_anthropic_tool_runner[create-async]")],
    ids=["sync", "async"],
)
async def test_anthropic_tool_runner_added_tools(memory_logger, is_async, vcr_cassette_name):
    raw_client = _get_async_client() if is_async else _get_client()
    if not hasattr(raw_client.beta.messages, "tool_runner"):
        pytest.skip("Tool runner is unavailable")
    add = _addition_tool(is_async)
    original_call = add.call
    runner = wrap_anthropic(raw_client).beta.messages.tool_runner(
        model=MODEL,
        max_tokens=256,
        messages=[{"role": "user", "content": "Use the add tool to calculate 123 + 456. Reply with just the result."}],
        tools=[add.to_dict()],
        stream=False,
        max_iterations=3,
    )
    parent = logger.current_span()
    reply = await runner.__anext__() if is_async else next(runner)
    assert reply.stop_reason == "tool_use"
    try:
        runner.add_tools(add)
        result = await runner.generate_tool_call_response() if is_async else runner.generate_tool_call_response()
    finally:
        if is_async:
            await runner.close()
        else:
            runner.close()
    assert result["content"][0]["content"] == "579"
    assert add.call == original_call
    assert logger.current_span() is parent
    spans = memory_logger.pop()
    task = find_span_by_name(spans, "anthropic.messages.tool_runner")
    tools = find_spans_by_type(spans, SpanTypeAttribute.TOOL)
    assert len(tools) == 1
    assert tools[0]["span_attributes"]["name"] == "add"
    assert tools[0]["span_parents"] == [task["span_id"]]
    assert tools[0]["input"] == {"a": 123, "b": 456}
    assert tools[0]["output"] == "579"
    assert tools[0]["context"]["span_origin"]["instrumentation"]["name"] == "anthropic-auto"


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "body"])
@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True], ids=["success", "error"])
@pytest.mark.parametrize(
    "is_async,vcr_cassette_name",
    [(False, "test_anthropic_tool_runner_toolset[sync]"), (True, "test_anthropic_tool_runner_toolset[async]")],
    ids=["sync", "async"],
)
async def test_anthropic_tool_runner_toolset(memory_logger, is_async, fail, vcr_cassette_name):
    pytest.importorskip("anthropic.tools.computer")
    from anthropic.tools import ToolError
    from anthropic.tools.computer import BetaAbstractComputerToolset20260801, BetaAsyncAbstractComputerToolset20260801

    # These SDK toolsets implement a real local wait operation; no desktop or
    # browser driver is needed to exercise the member-execution contract.
    if is_async:

        class WaitingToolset(BetaAsyncAbstractComputerToolset20260801):
            async def wait(self, context, input):
                import asyncio

                await asyncio.sleep(input.duration)
                if fail:
                    raise ToolError("wait failed")
    else:

        class WaitingToolset(BetaAbstractComputerToolset20260801):
            def wait(self, context, input):
                time.sleep(input.duration)
                if fail:
                    raise ToolError("wait failed")

    toolset = WaitingToolset()
    original_result = toolset.tool_result
    client = wrap_anthropic(_get_async_client() if is_async else _get_client())
    runner = client.beta.messages.tool_runner(
        model="claude-sonnet-5-5",
        max_tokens=256,
        messages=[{"role": "user", "content": "Use the computer wait tool once to wait for 1 second."}],
        tools=[toolset],
        stream=is_async,
        max_iterations=1,
    )
    parent = logger.current_span()
    reply = await runner.__anext__() if is_async else next(runner)
    if is_async:
        reply = await reply.get_final_message()
    assert reply.stop_reason == "tool_use"
    tool_use = next(block for block in reply.content if block.type == "tool_use")
    assert tool_use.name == "wait"
    assert tool_use.toolset_name == "computer"
    assert tool_use.input == {"duration": 1}
    try:
        result = await runner.generate_tool_call_response() if is_async else runner.generate_tool_call_response()
    finally:
        if is_async:
            await runner.close()
        else:
            runner.close()
    tool_result = result["content"][0]
    assert bool(tool_result.get("is_error")) is fail
    assert toolset.tool_result == original_result
    assert logger.current_span() is parent
    spans = memory_logger.pop()
    task = find_span_by_name(spans, "anthropic.messages.tool_runner")
    tools = find_spans_by_type(spans, SpanTypeAttribute.TOOL)
    assert len(tools) == 1
    tool = tools[0]
    assert tool["span_attributes"]["name"] == "wait"
    assert tool["span_parents"] == [task["span_id"]]
    assert tool["input"] == tool_use.input
    assert tool["output"] == tool_result["content"]
    assert tool["metadata"] == {"provider": "anthropic", "toolset_name": "computer", "tool_use_id": tool_use.id}
    if fail:
        assert tool["error"] == tool["output"]
    else:
        assert "error" not in tool
    assert tool["context"]["span_origin"]["instrumentation"]["name"] == "anthropic-auto"


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path", "body"])
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "is_async,vcr_cassette_name",
    [(False, "test_anthropic_tool_runner[create-sync]"), (True, "test_anthropic_tool_runner[create-async]")],
    ids=["sync", "async"],
)
async def test_anthropic_thread_updated_tools(memory_logger, is_async, vcr_cassette_name):
    raw_client = _get_async_client() if is_async else _get_client()
    if not hasattr(raw_client.beta.messages, "thread"):
        pytest.skip("Message threads are unavailable")
    client = wrap_anthropic(raw_client)
    add = _addition_tool(is_async)
    original_call = add.call
    thread = client.beta.messages.thread(
        model=MODEL,
        max_tokens=256,
        messages=[{"role": "user", "content": "Use the add tool to calculate 123 + 456. Reply with just the result."}],
    )
    # Tools belong to the thread. The SDK does not accept them on tool_runner().
    with pytest.raises(TypeError, match="unexpected keyword argument 'tools'"):
        thread.tool_runner(tools=[add])
    thread.update(tools=[add])
    runner = thread.tool_runner(max_iterations=3)
    reply = await runner.until_done() if is_async else runner.until_done()
    assert "579" in "".join(block.text for block in reply.content if block.type == "text")
    assert add.call == original_call
    spans = memory_logger.pop()
    task = find_span_by_name(spans, "anthropic.messages.tool_runner")
    assert task["metadata"]["tools"] == [add.to_dict()]
    tools = find_spans_by_type(spans, SpanTypeAttribute.TOOL)
    assert len(tools) == 1
    assert tools[0]["span_attributes"]["name"] == "add"
    assert tools[0]["input"] == {"a": 123, "b": 456}
    assert tools[0]["output"] == "579"
    assert tools[0]["span_parents"] == [task["span_id"]]


_OTEL_KWARGS = {
    "model": MODEL,
    "max_tokens": 300,
    "system": "Return just the number, then the word END.",
    "stop_sequences": ["END"],
    "messages": [{"role": "user", "content": "what is 1+1?"}],
}


def _require_native_spans():
    pytest.importorskip("anthropic._tracing", reason="Anthropic SDK has no native OpenTelemetry spans")


@pytest.mark.vcr(cassette_name="test_anthropic_messages_model_params_inputs")
@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_wrapped_calls_do_not_also_send_native_otel_spans(memory_logger, is_async):
    _require_native_spans()
    native_client, sent = _get_client_with_braintrust_otel(is_async)
    client = wrap_anthropic(native_client)

    if is_async:
        await client.messages.create(**_OTEL_KWARGS)
        async with client.messages.stream(**_OTEL_KWARGS) as stream:
            await stream.get_final_message()
    else:
        client.messages.create(**_OTEL_KWARGS)
        with client.messages.stream(**_OTEL_KWARGS) as stream:
            stream.get_final_message()

    assert len(memory_logger.pop()) == 2
    assert not _native_model_call_spans(sent)


@pytest.mark.vcr(cassette_name="test_anthropic_messages_model_params_inputs")
def test_call_braintrust_does_not_record_keeps_native_otel_span(memory_logger):
    _require_native_spans()
    native_client, sent = _get_client_with_braintrust_otel()

    # with_raw_response is not traced, with or without process-wide auto instrumentation
    wrap_anthropic(native_client).messages.with_raw_response.create(**_OTEL_KWARGS)

    assert not memory_logger.pop()
    assert len(_native_model_call_spans(sent)) == 1


@pytest.mark.vcr(cassette_name="test_anthropic_messages_model_params_inputs")
def test_wrapped_call_without_braintrust_logger_keeps_native_otel_span():
    _require_native_spans()
    native_client, sent = _get_client_with_braintrust_otel()

    wrap_anthropic(native_client).messages.create(**_OTEL_KWARGS)

    assert len(_native_model_call_spans(sent)) == 1


@pytest.mark.vcr(cassette_name="test_anthropic_messages_model_params_inputs")
def test_untraced_call_made_during_a_wrapped_call_keeps_native_otel_span(memory_logger):
    _require_native_spans()
    other_client, other_sent = _get_client_with_braintrust_otel()
    # with_raw_response is not traced, with or without process-wide auto instrumentation
    http_client = anthropic.DefaultHttpxClient(
        event_hooks={"request": [lambda _request: other_client.messages.with_raw_response.create(**_OTEL_KWARGS)]}
    )
    native_client, sent = _get_client_with_braintrust_otel(http_client=http_client)

    wrap_anthropic(native_client).messages.create(**_OTEL_KWARGS)

    assert len(memory_logger.pop()) == 1
    assert not _native_model_call_spans(sent)
    assert len(_native_model_call_spans(other_sent)) == 1
