# pyright: reportUntypedFunctionDecorator=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownParameterType=false
# pyright: reportPrivateUsage=false
import inspect
import os
import time
from contextlib import nullcontext
from dataclasses import replace

import pydantic_ai
import pytest
from braintrust import current_span, logger, setup_pydantic_ai, traced
from braintrust.integrations.test_utils import verify_autoinstrument_script
from braintrust.span_types import SpanTypeAttribute
from braintrust.test_helpers import init_test_logger
from packaging.version import Version
from pydantic import BaseModel
from pydantic_ai import Agent, ModelSettings
from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.usage import UsageLimits


PROJECT_NAME = "test-pydantic-ai-integration"
MODEL = "openai:gpt-6-luna"
OPENAI_SETTINGS = {"openai_reasoning_effort": "none"}
TEST_PROMPT = "What is 2+2? Answer with just the number."
MAX_REASONABLE_TTFT_SECONDS = 30.0
CONVERSATION_SUPPORTED = Version(pydantic_ai.__version__) >= Version("2.55.0")
COMPACTION_SUPPORTED = Version(pydantic_ai.__version__) >= Version("2.77.0")
ANSWERED_BY_SUPPORTED = Version(pydantic_ai.__version__) >= Version("2.81.0")
COMPACTION_PROMPT = "Remember that my favorite color is blue. Reply with just the color."
COMPACTION_FOCUS = "Keep the user's favorite color."


@pytest.fixture(scope="module", autouse=True)
def setup_wrapper():
    """Setup pydantic_ai wrapper before any tests run."""
    setup_pydantic_ai(project_name=PROJECT_NAME)
    yield


@pytest.fixture(scope="module")
def direct():
    """Provide pydantic_ai.direct module after setup_wrapper has run."""
    import pydantic_ai.direct as direct_module

    return direct_module


@pytest.fixture
def memory_logger():
    init_test_logger(PROJECT_NAME)
    with logger._internal_with_memory_background_logger() as bgl:
        yield bgl


def _model_with_customization_counter():
    from pydantic_ai.models import infer_model

    inferred_model = infer_model(MODEL)
    customization_calls = []

    class SideEffectModel(type(inferred_model)):
        def __str__(self):
            return MODEL

        def customize_request_parameters(self, model_request_parameters):
            customization_calls.append(model_request_parameters)
            return super().customize_request_parameters(model_request_parameters)

    return SideEffectModel(inferred_model.model_name), customization_calls


def _find_agent_span(spans):
    """Return the agent_run* wrapper span (not the nested chat span), or None."""
    return next(
        (
            s
            for s in spans
            if "agent_run" in s["span_attributes"]["name"] and "chat" not in s["span_attributes"]["name"]
        ),
        None,
    )


def _assert_wrapped_model_spans(spans):
    (model_span,) = [span for span in spans if span["span_attributes"]["type"] == SpanTypeAttribute.LLM]
    (wrapper_span,) = [
        span for span in spans if span["span_attributes"]["name"] == "model_request [ConcurrencyLimitedModel]"
    ]
    agent_span = _find_agent_span(spans)
    assert agent_span is not None
    assert wrapper_span["span_parents"] == [agent_span["span_id"]]
    assert wrapper_span["span_attributes"]["type"] == SpanTypeAttribute.TASK
    assert model_span["span_parents"] == [wrapper_span["span_id"]]
    assert model_span["metadata"]["model"] == "gpt-6-luna"
    assert model_span["metadata"]["provider"] == "openai"
    for key in ("prompt_tokens", "completion_tokens"):
        assert model_span["metrics"][key] > 0
        assert key not in wrapper_span["metrics"]
    assert "tokens" not in wrapper_span["metrics"]


def _has_binary_attachment(span_input, media_type=None):
    """Check if an agent_run (user_prompt) or chat (messages[].parts) span input contains
    BinaryContent shaped into a Braintrust Attachment, optionally of the given media type."""
    from braintrust.logger import Attachment

    def check_item(item):
        if not isinstance(item, dict):
            return False
        attachment = item.get("attachment")
        if item.get("type") == "binary" and isinstance(attachment, Attachment):
            if media_type is None or (
                item.get("media_type") == media_type and attachment._reference.get("content_type") == media_type
            ):
                return True
        # Check nested content field (for UserPromptPart-like structures)
        content = item.get("content")
        return isinstance(content, list) and any(check_item(sub_item) for sub_item in content)

    if not span_input:
        return False
    user_prompt = span_input.get("user_prompt")
    if isinstance(user_prompt, list) and any(check_item(item) for item in user_prompt):
        return True
    messages = span_input.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            parts = msg.get("parts") if isinstance(msg, dict) else None
            if isinstance(parts, list) and any(check_item(part) for part in parts):
                return True
    return False


def _is_descendant(span_by_id, child_span, ancestor_id):
    """Check if child_span is a descendant of ancestor_id."""
    parents = child_span.get("span_parents") or []
    if ancestor_id in parents:
        return True
    return any(
        parent_id in span_by_id and _is_descendant(span_by_id, span_by_id[parent_id], ancestor_id)
        for parent_id in parents
    )


def _assert_metrics_are_valid(metrics, start, end):
    """Assert that metrics contain expected fields and values."""
    assert "start" in metrics
    assert "end" in metrics
    assert "duration" in metrics
    assert start <= metrics["start"] <= metrics["end"] <= end
    assert metrics["duration"] >= 0
    assert metrics["duration"] == pytest.approx(metrics["end"] - metrics["start"], abs=1e-9)

    # Windows can report identical timestamps for very fast synchronous operations,
    # so duration may legitimately be 0.0 for those spans.
    if metrics["end"] > metrics["start"]:
        assert metrics["duration"] > 0

    # Token metrics (if present)
    if "tokens" in metrics:
        assert metrics["tokens"] > 0
    if "prompt_tokens" in metrics:
        assert metrics["prompt_tokens"] > 0
    if "completion_tokens" in metrics:
        assert metrics["completion_tokens"] > 0


def test_extract_response_metrics_leaf_fields():
    """`_extract_response_metrics` is the only path that populates token metrics on
    the leaf chat span post-#312/strip-wrapper-tokens. Verify the audio-token and
    dict-style `details` fields that were dropped when `_extract_usage_metrics`
    went away are read back. `RequestUsage.details` is `dict[str, int]`, so
    attribute-style lookups on it (the prior implementation) silently no-op.
    """
    from braintrust.integrations.pydantic_ai.tracing import _extract_response_metadata, _extract_response_metrics
    from pydantic_ai.usage import RequestUsage

    usage = RequestUsage(
        input_tokens=100,
        output_tokens=50,
        cache_read_tokens=10,
        cache_write_tokens=20,
        input_audio_tokens=7,
        output_audio_tokens=11,
        details={"reasoning_tokens": 13, "cached_tokens": 17},
    )
    # Exercise the legacy details fallback when normalized reasoning usage is unavailable.
    if hasattr(usage, "output_reasoning_tokens"):
        setattr(usage, "output_reasoning_tokens", None)
    supports_audio_seconds = hasattr(usage, "audio_seconds")
    if supports_audio_seconds:
        setattr(usage, "audio_seconds", 2.5)
    response = ModelResponse(parts=[], usage=usage)

    maybe_metrics = _extract_response_metrics(response, start_time=1.0, end_time=2.0)
    assert maybe_metrics is not None

    # pylint: disable=unsupported-membership-test,unsubscriptable-object
    assert maybe_metrics["prompt_tokens"] == 100
    assert maybe_metrics["completion_tokens"] == 50
    assert maybe_metrics["tokens"] == 150  # total_tokens is a property: input + output
    assert maybe_metrics["prompt_cache_creation_tokens"] == 20
    assert maybe_metrics["prompt_audio_tokens"] == 7
    assert maybe_metrics["completion_audio_tokens"] == 11
    assert maybe_metrics["completion_reasoning_tokens"] == 13
    # details["cached_tokens"] is read after cache_read_tokens, so it wins when both
    # are populated; this preserves the pre-strip behavior of `_extract_usage_metrics`.
    assert maybe_metrics["prompt_cached_tokens"] == 17
    if supports_audio_seconds:
        assert maybe_metrics["usage_seconds"] == 2.5
        assert _extract_response_metadata(response) == {"contrib.pydantic_ai.usage": {"audio_seconds": 2.5}}
    else:
        assert "usage_seconds" not in maybe_metrics
        assert _extract_response_metadata(response) is None
    # pylint: enable=unsupported-membership-test,unsubscriptable-object


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "agent_kind",
    [
        pytest.param(
            "configured", marks=pytest.mark.vcr(cassette_name="test_agent_run_async", allow_playback_repeats=True)
        ),
        pytest.param("runtime_model", marks=pytest.mark.vcr(cassette_name="test_no_model_agent_run")),
        pytest.param("wrapper", marks=pytest.mark.vcr(cassette_name="test_wrapper_agent_run_is_traced")),
    ],
)
async def test_agent_run_async(memory_logger, agent_kind, recwarn):
    """Configured, runtime-selected, and wrapped agents emit the same span tree.

    Runtime model selection covers #1324; WrapperAgent exercises tracing inherited
    from AbstractAgent rather than patched directly on Agent.
    """
    from pydantic_ai.models.concurrency import ConcurrencyLimitedModel

    assert not memory_logger.pop()
    model_settings = ModelSettings(**OPENAI_SETTINGS, max_tokens=50)
    run_kwargs = {}
    if agent_kind == "runtime_model":
        agent = Agent(model_settings=model_settings)
        run_kwargs["model"] = MODEL
    elif agent_kind == "wrapper":
        from pydantic_ai.agent.wrapper import WrapperAgent

        agent = WrapperAgent(Agent(MODEL, name="wrapped-agent", model_settings=model_settings))
    else:
        agent = Agent(MODEL, model_settings=model_settings)
        if COMPACTION_SUPPORTED:
            run_kwargs["compact"] = False

    start = time.time()
    result = await agent.run(TEST_PROMPT, **run_kwargs)
    end = time.time()
    assert "4" in str(result.output)

    spans = memory_logger.pop()
    assert len(spans) == 2
    agent_span = _find_agent_span(spans)
    chat_span = next(span for span in spans if span["span_attributes"]["type"] == SpanTypeAttribute.LLM)
    assert agent_span is not None
    assert agent_span["span_attributes"]["type"] == SpanTypeAttribute.TASK
    # Unnamed agents must get the caller's variable name, not the wrapper's `instance` argument.
    expected_name = "wrapped-agent" if agent_kind == "wrapper" else "agent"
    assert agent_span["span_attributes"]["name"] == f"agent_run [{expected_name}]"
    assert agent_span["input"]["user_prompt"] == TEST_PROMPT
    if "compact" in run_kwargs:
        assert agent_span["input"]["compact"] is False
        assert "compaction_count" not in agent_span["metadata"]
    assert "4" in str(agent_span["output"])
    assert chat_span["span_parents"] == [agent_span["span_id"]]
    assert chat_span["span_attributes"]["name"].startswith("chat gpt-6-luna")
    for span in (agent_span, chat_span):
        assert span["metadata"]["model"] == "gpt-6-luna"
        assert span["metadata"]["provider"] == "openai"
        assert span["context"]["span_origin"]["instrumentation"]["name"] == "pydantic-ai-auto"
        _assert_metrics_are_valid(span["metrics"], start, end)
        assert "usage_seconds" not in span["metrics"]

    # Only the leaf LLM owns token metrics; parents would double-count rollups.
    for token_key in ("prompt_tokens", "completion_tokens", "tokens", "prompt_cached_tokens"):
        assert token_key not in agent_span["metrics"]
    assert chat_span["metrics"]["prompt_tokens"] > 0
    assert chat_span["metrics"]["completion_tokens"] > 0

    if agent_kind == "configured":
        # This call reuses the model class patched by the preceding direct run.
        wrapped_agent = Agent(ConcurrencyLimitedModel(MODEL, limiter=1), model_settings=model_settings)
        assert "4" in (await wrapped_agent.run(TEST_PROMPT)).output
        _assert_wrapped_model_spans(memory_logger.pop())

    assert not any("wrap_model_class() is deprecated" in str(warning.message) for warning in recwarn)


@pytest.mark.skipif(not COMPACTION_SUPPORTED, reason="Native compaction requires pydantic-ai >= 2.77.0")
@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "settings"),
    [
        pytest.param(MODEL, OPENAI_SETTINGS, id="openai"),
        pytest.param("anthropic:claude-opus-5-5", {}, id="anthropic"),
    ],
)
async def test_agent_native_compaction(memory_logger, model, settings):
    from pydantic_ai.agent import CompactionOptions
    from pydantic_ai.capabilities import NativeCompaction

    agent = Agent(
        model,
        model_settings=ModelSettings(**settings, max_tokens=4096),
        capabilities=[NativeCompaction(focus_as_system_prompt=True)],
    )
    first_result = await agent.run(COMPACTION_PROMPT)
    memory_logger.pop()

    compact: CompactionOptions = {"reason": "cache_expiry", "focus": COMPACTION_FOCUS}
    event_kinds = []
    async with agent.run_stream_events(
        "What is my favorite color? Reply with just the color.",
        message_history=first_result.all_messages(),
        compact=compact,
    ) as events:
        async for event in events:
            event_kinds.append(event.event_kind)

    assert "blue" in events.result.output.lower()
    assert [kind for kind in event_kinds if kind.startswith("compaction_")] == ["compaction_start", "compaction_end"]
    assert [record.reason for record in events.result.compactions] == [compact["reason"]]

    spans = memory_logger.pop()
    (agent_span,) = [span for span in spans if span["span_attributes"]["name"] == "agent_run_stream_events [agent]"]
    assert agent_span["input"].get("compact") == compact
    assert agent_span["metadata"].get("compaction_count") == 1
    assert agent_span["metadata"]["compaction_reasons"] == [compact["reason"]]
    assert "tokens" not in agent_span["metrics"]

    provider, model_name = model.split(":", 1)
    (compaction_span,) = [span for span in spans if span["span_attributes"]["name"] == f"compact {model_name}"]
    assert compaction_span["span_attributes"]["type"] == SpanTypeAttribute.LLM
    span_by_id = {span["span_id"]: span for span in spans}
    assert _is_descendant(span_by_id, compaction_span, agent_span["span_id"])
    assert compaction_span["context"]["span_origin"]["instrumentation"]["name"] == "pydantic-ai-auto"
    assert compaction_span["metadata"]["provider"] == provider
    assert compaction_span["metadata"]["model"] == model_name
    assert compaction_span["input"]["messages"][0]["parts"][0]["content"] == COMPACTION_PROMPT
    assert compaction_span["input"]["instructions"] == compact["focus"]
    assert compaction_span["input"]["model_settings"]["max_tokens"] == 4096
    assert "invocation_params" not in compaction_span["metadata"]
    assert compaction_span["output"]["parts"][0]["part_kind"] == "compaction"
    metrics = compaction_span["metrics"]
    assert metrics["prompt_tokens"] > 0
    assert metrics["completion_tokens"] > 0
    assert metrics["tokens"] == metrics["prompt_tokens"] + metrics["completion_tokens"]


@pytest.mark.skipif(not COMPACTION_SUPPORTED, reason="Native compaction requires pydantic-ai >= 2.77.0")
@pytest.mark.vcr(cassette_name="test_agent_native_compaction[openai]")
@pytest.mark.asyncio
@pytest.mark.parametrize("model_kind", ["subclass", "concurrency_limited"])
async def test_agent_compact_history_with_wrapped_model(memory_logger, model_kind):
    from pydantic_ai.capabilities import NativeCompaction
    from pydantic_ai.models.concurrency import ConcurrencyLimitedModel
    from pydantic_ai.models.openai import OpenAIResponsesModel

    model = OpenAIResponsesModel("gpt-6-luna")
    agent = Agent(
        model,
        model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=4096),
        capabilities=[NativeCompaction(focus_as_system_prompt=True)],
    )
    first_result = await agent.run(COMPACTION_PROMPT)
    memory_logger.pop()

    if model_kind == "subclass":

        class InheritedResponsesModel(OpenAIResponsesModel):
            pass

        compaction_model = InheritedResponsesModel(model.model_name)
    else:
        compaction_model = ConcurrencyLimitedModel(model, limiter=1)

    model_class = type(compaction_model)
    compact_messages = inspect.getattr_static(model_class, "compact_messages")
    result = await agent.compact_history(
        first_result.all_messages(), model=compaction_model, reason="cache_expiry", focus=COMPACTION_FOCUS
    )

    assert inspect.getattr_static(model_class, "compact_messages") is compact_messages
    assert len(result.compactions) == 1
    spans = memory_logger.pop()
    (agent_span,) = [span for span in spans if span["span_attributes"]["name"] == "agent_run [agent]"]
    assert agent_span["metadata"]["model"] == model.model_name
    assert agent_span["metadata"]["provider"] == "openai"

    (compaction_span,) = [span for span in spans if span["span_attributes"]["name"] == "compact gpt-6-luna"]
    assert compaction_span["metrics"]["tokens"] > 0


@pytest.mark.vcr
def test_agent_run_sync(memory_logger):
    """Test Agent.run_sync() synchronous method."""
    assert not memory_logger.pop()

    agent = Agent(MODEL, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=50))

    start = time.time()
    result = agent.run_sync(TEST_PROMPT)
    end = time.time()

    # Verify the result
    assert result.output
    assert "4" in str(result.output)

    # Check spans - should have parent agent_run_sync + nested spans
    spans = memory_logger.pop()
    assert len(spans) >= 2, f"Expected at least 2 spans (agent_run_sync + chat), got {len(spans)}"

    # Find agent_run_sync and chat spans
    agent_sync_span = next((s for s in spans if "agent_run_sync" in s["span_attributes"]["name"]), None)
    chat_span = next((s for s in spans if "chat" in s["span_attributes"]["name"]), None)

    assert agent_sync_span is not None, "agent_run_sync span not found"
    assert chat_span is not None, "chat span not found"

    # Check agent span
    assert agent.name == "agent"
    assert agent_sync_span["span_attributes"]["name"] == "agent_run_sync [agent]"
    assert agent_sync_span["span_attributes"]["type"] == SpanTypeAttribute.TASK
    assert agent_sync_span["metadata"]["model"] == "gpt-6-luna"
    assert agent_sync_span["metadata"]["provider"] == "openai"
    assert TEST_PROMPT in str(agent_sync_span["input"])
    assert "4" in str(agent_sync_span["output"])
    _assert_metrics_are_valid(agent_sync_span["metrics"], start, end)

    # Check chat span is a descendant of agent_run_sync span
    # Build span tree to verify nesting
    span_by_id = {s["span_id"]: s for s in spans}

    assert _is_descendant(span_by_id, chat_span, agent_sync_span["span_id"]), (
        "chat span should be nested under agent_run_sync"
    )
    assert chat_span["metadata"]["model"] == "gpt-6-luna"
    assert chat_span["metadata"]["provider"] == "openai"
    _assert_metrics_are_valid(chat_span["metrics"], start, end)

    # Wrapper agent_run_sync span must not log token metrics (would double-count at rollup).
    assert "prompt_tokens" not in agent_sync_span["metrics"]
    assert "completion_tokens" not in agent_sync_span["metrics"]
    # Tokens live on the leaf chat span only.
    assert chat_span["metrics"]["prompt_tokens"] > 0
    assert chat_span["metrics"]["completion_tokens"] > 0


def test_agent_to_cli_sync(memory_logger, monkeypatch):
    """Test Agent.to_cli_sync() records a CLI session span."""
    assert not memory_logger.pop()

    cli_signature = inspect.signature(Agent.to_cli_sync)
    message_history = [ModelRequest(parts=[UserPromptPart(content="Previous question")])]
    agent = Agent(MODEL, name="cli-agent", model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=50))
    captured = {}

    async def fake_run_chat(
        *,
        stream,
        agent,
        deps,
        console,
        code_theme,
        prog_name,
        message_history,
        model=None,
        model_settings=None,
        usage_limits=None,
    ):
        assert stream is True
        assert prog_name == "braintrust-cli"
        assert message_history is not None
        assert model is None
        captured["model_settings"] = model_settings
        captured["usage_limits"] = usage_limits
        return 0

    monkeypatch.setattr("pydantic_ai._cli.run_chat", fake_run_chat)

    cli_kwargs = {
        "prog_name": "braintrust-cli",
        "message_history": message_history,
    }
    # pydantic_ai 1.10.0 exposes a smaller to_cli_sync API; newer versions add
    # model, model_settings, and usage_limits, so accept the expanded run_chat
    # call and assert optional input fields only when present.
    if "model_settings" in cli_signature.parameters:
        cli_kwargs["model_settings"] = ModelSettings(**OPENAI_SETTINGS, max_tokens=20, temperature=0.2)
    if "usage_limits" in cli_signature.parameters:
        cli_kwargs["usage_limits"] = UsageLimits(request_limit=3)

    start = time.time()
    agent.to_cli_sync(**cli_kwargs)
    end = time.time()

    spans = memory_logger.pop()
    assert len(spans) == 1, f"Expected 1 CLI span, got {len(spans)}"

    cli_span = spans[0]
    assert cli_span["span_attributes"]["type"] == SpanTypeAttribute.TASK
    assert cli_span["span_attributes"]["name"] == "agent_to_cli_sync [cli-agent]"
    assert cli_span["metadata"]["model"] == "gpt-6-luna"
    assert cli_span["metadata"]["provider"] == "openai"
    assert cli_span["input"]["prog_name"] == "braintrust-cli"
    assert "message_history" in cli_span["input"]
    if "model_settings" in cli_signature.parameters:
        assert captured["model_settings"] is not None
        assert cli_span["input"]["model_settings"]["max_tokens"] == 20
        assert cli_span["input"]["model_settings"]["temperature"] == 0.2
    if "usage_limits" in cli_signature.parameters:
        assert captured["usage_limits"] is not None
        assert cli_span["input"]["usage_limits"]["request_limit"] == 3
    _assert_metrics_are_valid(cli_span["metrics"], start, end)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_multiple_identical_sequential_streams(memory_logger):
    """Test multiple identical sequential streaming calls to ensure offsets don't accumulate.

    This test makes 3 identical streaming calls in sequence. If timing is captured correctly,
    each chat span's offset relative to its parent agent span should be roughly the same
    (typically < 100ms). If offsets are accumulating incorrectly, we'd see the second and
    third chat spans having much larger offsets than the first.
    """
    assert not memory_logger.pop()

    @traced
    async def run_multiple_identical_streams():
        # Make 3 identical streaming calls
        for i in range(3):
            agent = Agent(MODEL, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=50))
            async with agent.run_stream("Count from 1 to 3.") as result:
                full_text = ""
                async for text in result.stream_text(delta=True):
                    full_text += text

    await run_multiple_identical_streams()

    # Check spans
    spans = memory_logger.pop()

    # Find agent and chat spans
    agent_spans = [s for s in spans if "agent_run" in s["span_attributes"]["name"]]
    chat_spans = [s for s in spans if "chat" in s["span_attributes"]["name"]]

    assert len(agent_spans) >= 3, f"Expected at least 3 agent spans, got {len(agent_spans)}"
    assert len(chat_spans) >= 3, f"Expected at least 3 chat spans, got {len(chat_spans)}"

    # Sort by creation time
    agent_spans.sort(key=lambda s: s["created"])
    chat_spans.sort(key=lambda s: s["created"])

    # Calculate time-to-first-token for each pair
    time_to_first_tokens = []
    for i in range(3):
        agent_start = agent_spans[i]["metrics"]["start"]
        chat_start = chat_spans[i]["metrics"]["start"]
        ttft = chat_start - agent_start
        time_to_first_tokens.append(ttft)

        # Each agent run must start after the previous one finished.
        if i > 0:
            prev_end = agent_spans[i - 1]["metrics"]["end"]
            assert agent_start >= prev_end - 0.1, f"Stream {i + 1} started too early: {agent_start} vs {prev_end}"

    # CRITICAL: All three time-to-first-token values should be similar (within 0.5s of each other)
    # If they're accumulating, the second and third would be much larger
    min_ttft = min(time_to_first_tokens)
    max_ttft = max(time_to_first_tokens)
    ttft_spread = max_ttft - min_ttft

    # All should be small (< 3s)
    for i, ttft in enumerate(time_to_first_tokens):
        assert ttft < 3.0, f"Stream {i + 1} time to first token too large: {ttft}s"

    # Spread should be small (< 0.5s) - this catches the accumulation bug
    assert ttft_spread < 0.5, (
        f"Time-to-first-token spread too large: {ttft_spread}s - suggests timing is accumulating from previous calls"
    )


@pytest.mark.vcr(allow_playback_repeats=True)
@pytest.mark.asyncio
async def test_agent_run_stream(memory_logger):
    """Test Agent.run_stream() streaming method."""
    from pydantic_ai.models.concurrency import ConcurrencyLimitedModel

    assert not memory_logger.pop()

    model_settings = ModelSettings(**OPENAI_SETTINGS, max_tokens=100)
    agent = Agent(MODEL, model_settings=model_settings)
    prompt = "Count from 1 to 5"

    start = time.time()
    full_text = ""
    stream = agent.run_stream(prompt)
    assert agent.name is None
    async with stream as result:
        async for text in result.stream_text(delta=True):
            full_text += text
    end = time.time()

    # Verify we got streaming content
    assert full_text
    assert any(str(i) in full_text for i in range(1, 6))

    # Check spans - should now have parent agent_run_stream + nested chat span
    spans = memory_logger.pop()
    assert len(spans) == 2, f"Expected 2 spans (agent_run_stream + chat), got {len(spans)}"

    # Find agent_run_stream and chat spans
    agent_span = next((s for s in spans if "agent_run_stream" in s["span_attributes"]["name"]), None)
    chat_span = next((s for s in spans if "chat" in s["span_attributes"]["name"]), None)

    assert agent_span is not None, "agent_run_stream span not found"
    assert chat_span is not None, "chat span not found"

    # Check agent span
    assert agent_span["span_attributes"]["type"] == SpanTypeAttribute.TASK
    assert agent_span["span_attributes"]["name"] == "agent_run_stream [agent]"
    assert agent_span["metadata"]["model"] == "gpt-6-luna"
    assert prompt in str(agent_span["input"])
    _assert_metrics_are_valid(agent_span["metrics"], start, end)

    # Check chat span is nested under agent span
    assert chat_span["span_parents"] == [agent_span["span_id"]], "chat span should be nested under agent_run_stream"
    assert chat_span["metadata"]["model"] == "gpt-6-luna"
    assert chat_span["metadata"]["provider"] == "openai"
    _assert_metrics_are_valid(chat_span["metrics"], start, end)

    # CRITICAL: Check that time_to_first_token is captured
    assert "time_to_first_token" in agent_span["metrics"], (
        "agent_run_stream span should have time_to_first_token metric"
    )
    ttft = agent_span["metrics"]["time_to_first_token"]
    duration = agent_span["metrics"]["duration"]

    # time_to_first_token should be reasonable: >= 0 and <= duration. VCR replay is near-instant
    # and Windows clocks tick coarsely, so the first chunk can land in the same tick as start.
    assert ttft >= 0, f"time_to_first_token should be >= 0, got {ttft}"
    assert ttft <= duration, f"time_to_first_token ({ttft}s) should be <= duration ({duration}s)"
    assert ttft < MAX_REASONABLE_TTFT_SECONDS, (
        f"time_to_first_token should be < {MAX_REASONABLE_TTFT_SECONDS}s for API call, got {ttft}s"
    )

    # Wrapper stream span must not log token metrics (would double-count at rollup).
    # time_to_first_token is asserted above; it's a non-summable timing metric and stays.
    assert "prompt_tokens" not in agent_span["metrics"]
    assert "completion_tokens" not in agent_span["metrics"]
    assert chat_span["metrics"]["prompt_tokens"] > 0
    assert chat_span["metrics"]["completion_tokens"] > 0

    wrapped_agent = Agent(ConcurrencyLimitedModel(MODEL, limiter=1), model_settings=model_settings)
    async with wrapped_agent.run_stream(prompt) as result:
        wrapped_output = await result.get_output()
    assert any(str(i) in wrapped_output for i in range(1, 6))
    _assert_wrapped_model_spans(memory_logger.pop())


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_direct_model_request(memory_logger, direct):
    """Test direct API model_request() without tracing changing model preparation."""
    assert not memory_logger.pop()

    model, customization_calls = _model_with_customization_counter()
    messages = [ModelRequest(parts=[UserPromptPart(content=TEST_PROMPT)])]

    start = time.time()
    response = await direct.model_request(model=model, messages=messages, model_settings=OPENAI_SETTINGS)
    end = time.time()

    # Verify response
    assert response.parts
    assert "4" in str(response.parts[0].content)
    assert len(customization_calls) == 1

    # Check spans
    spans = memory_logger.pop()
    # A custom subclass can emit both its own span and its base model's span.
    assert len(spans) >= 2
    direct_span = next(span for span in spans if span["span_attributes"]["name"] == "model_request")
    assert direct_span["context"]["span_origin"]["instrumentation"]["name"] == "pydantic-ai-auto"

    assert direct_span["span_attributes"]["type"] == SpanTypeAttribute.TASK
    assert direct_span["metadata"]["model"] == "gpt-6-luna"
    assert direct_span["metadata"]["provider"] == "openai"
    assert TEST_PROMPT in str(direct_span["input"])
    assert "4" in str(direct_span["output"])
    _assert_metrics_are_valid(direct_span["metrics"], start, end)


@pytest.mark.vcr
def test_direct_model_request_sync(memory_logger, direct):
    """Test direct API model_request_sync()."""
    assert not memory_logger.pop()

    messages = [ModelRequest(parts=[UserPromptPart(content=TEST_PROMPT)])]

    start = time.time()
    response = direct.model_request_sync(model=MODEL, messages=messages, model_settings=OPENAI_SETTINGS)
    end = time.time()

    # Verify response
    assert response.parts
    assert "4" in str(response.parts[0].content)

    # Check spans - direct API may create 2-3 spans depending on wrapping layers
    spans = memory_logger.pop()
    assert len(spans) >= 2

    # Find the model_request_sync span
    span = next((s for s in spans if s["span_attributes"]["name"] == "model_request_sync"), None)
    assert span is not None, "model_request_sync span not found"
    assert span["span_attributes"]["type"] == SpanTypeAttribute.TASK
    assert span["metadata"]["model"] == "gpt-6-luna"
    assert TEST_PROMPT in str(span["input"])
    _assert_metrics_are_valid(span["metrics"], start, end)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_direct_model_request_with_settings(memory_logger, direct):
    """Test that model_settings appears in input for direct API calls, and that the
    non-allowlisted `instrument` kwarg (telemetry routing config) does not leak."""
    from pydantic_ai.models import ModelRequestParameters

    assert not memory_logger.pop()

    messages = [ModelRequest(parts=[UserPromptPart(content="Say hello")])]
    custom_settings = ModelSettings(
        **OPENAI_SETTINGS, max_tokens=50, temperature=0.7, extra_headers={"X-Application-State": "internal"}
    )

    start = time.time()
    result = await direct.model_request(
        model=MODEL,
        messages=messages,
        model_settings=custom_settings,
        model_request_parameters=ModelRequestParameters(),
        # Does not affect the outbound HTTP request; must be dropped from span input.
        instrument=False,
    )
    end = time.time()

    assert result.parts

    spans = memory_logger.pop()
    assert len(spans) >= 1

    direct_span = next((s for s in spans if s["span_attributes"]["name"] == "model_request"), None)
    assert direct_span is not None

    assert direct_span["span_attributes"]["type"] == SpanTypeAttribute.TASK

    # Verify model_settings is in input (NOT metadata)
    assert "model_settings" in direct_span["input"], "model_settings should be in input"
    settings = direct_span["input"]["model_settings"]
    assert settings["max_tokens"] == 50
    assert settings["temperature"] == 0.7
    assert "extra_headers" not in settings
    request_parameters = direct_span["input"]["model_request_parameters"]
    assert request_parameters["allow_text_output"] is True
    assert "function_tools" not in request_parameters

    assert "model_settings" not in direct_span["metadata"], "model_settings should NOT be in metadata"

    # Security invariant: `instrument` is telemetry-routing config, not user input.
    assert "instrument" not in direct_span["input"]
    chat_span = next(span for span in spans if span["span_attributes"]["type"] == SpanTypeAttribute.LLM)
    assert direct_span["context"]["span_origin"]["instrumentation"]["name"] == "pydantic-ai-auto"
    assert chat_span["span_parents"] == [direct_span["span_id"]]
    assert chat_span["input"]["model_settings"] == settings
    assert chat_span["metadata"]["invocation_params"] == settings
    assert chat_span["metadata"]["model"] == "gpt-6-luna"
    assert chat_span["metadata"]["provider"] == "openai"
    _assert_metrics_are_valid(chat_span["metrics"], start, end)

    assert direct_span["metadata"]["model"] == "gpt-6-luna"
    assert direct_span["metadata"]["provider"] == "openai"

    _assert_metrics_are_valid(direct_span["metrics"], start, end)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_direct_model_request_stream(memory_logger, direct):
    """Test direct API model_request_stream() - verifies time_to_first_token is captured
    and that all text is surfaced, including the first chunk from PartStartEvent."""
    assert not memory_logger.pop()

    model, customization_calls = _model_with_customization_counter()
    messages = [ModelRequest(parts=[UserPromptPart(content="Count from 1 to 3")])]

    start = time.time()
    chunk_count = 0
    collected_text = ""
    seen_delta = False
    async with direct.model_request_stream(model=model, messages=messages, model_settings=OPENAI_SETTINGS) as stream:
        async for chunk in stream:
            chunk_count += 1
            # Extract text, skipping final PartStartEvent after deltas
            if hasattr(chunk, "part") and hasattr(chunk.part, "content") and not seen_delta:
                # PartStartEvent has part.content with initial text
                collected_text += str(chunk.part.content)
            elif hasattr(chunk, "delta") and chunk.delta:
                seen_delta = True
                # PartDeltaEvent has delta.content_delta
                if hasattr(chunk.delta, "content_delta") and chunk.delta.content_delta:
                    collected_text += chunk.delta.content_delta
    end = time.time()

    # Verify we got chunks and tracing did not rerun request customization.
    assert chunk_count > 0
    assert len(customization_calls) == 1

    # Verify we got complete output including the first chunk ("1")
    assert "1" in collected_text
    assert "2" in collected_text
    assert "3" in collected_text

    # Check spans
    spans = memory_logger.pop()
    # Direct API calls may create 1 or 2 spans depending on model wrapping
    assert len(spans) >= 1

    # Find the direct API span
    direct_span = next((s for s in spans if s["span_attributes"]["name"] == "model_request_stream"), None)
    assert direct_span is not None

    assert direct_span["span_attributes"]["type"] == SpanTypeAttribute.TASK
    assert direct_span["metadata"]["model"] == "gpt-6-luna"
    _assert_metrics_are_valid(direct_span["metrics"], start, end)

    # CRITICAL: Verify time_to_first_token is captured in direct streaming
    assert "time_to_first_token" in direct_span["metrics"], (
        "model_request_stream span should have time_to_first_token metric"
    )
    ttft = direct_span["metrics"]["time_to_first_token"]
    duration = direct_span["metrics"]["duration"]

    # time_to_first_token should be reasonable: >= 0 and <= duration. VCR replay is near-instant
    # and Windows clocks tick coarsely, so the first chunk can land in the same tick as start.
    assert ttft >= 0, f"time_to_first_token should be >= 0, got {ttft}"
    assert ttft <= duration, f"time_to_first_token ({ttft}s) should be <= duration ({duration}s)"
    assert ttft < MAX_REASONABLE_TTFT_SECONDS, (
        f"time_to_first_token should be < {MAX_REASONABLE_TTFT_SECONDS}s for API call, got {ttft}s"
    )

    # Regression: model_request_stream wrapper span (TASK) must NOT log token metrics.
    # `_DirectStreamWrapper` here is constructed with span_type=TASK, so __aexit__
    # routes to `_wrapper_span_metrics`. The leaf chat span (when present) is the only
    # place tokens should be recorded.
    for token_key in ("prompt_tokens", "completion_tokens", "tokens", "prompt_cached_tokens"):
        assert token_key not in direct_span["metrics"], (
            f"wrapper span must not log {token_key}; it duplicates the leaf chat span"
        )


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_agent_structured_output(memory_logger):
    """Test Agent with structured output (Pydantic model)."""
    assert not memory_logger.pop()

    class MathAnswer(BaseModel):
        answer: int
        explanation: str

    agent = Agent(MODEL, output_type=MathAnswer, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=200))

    start = time.time()
    result = await agent.run("What is 10 + 15?")
    end = time.time()

    # Verify structured output
    assert isinstance(result.output, MathAnswer)
    assert result.output.answer == 25
    assert result.output.explanation

    # Check spans - should have parent agent_run + nested spans
    spans = memory_logger.pop()
    assert len(spans) >= 2, f"Expected at least 2 spans (agent_run + chat), got {len(spans)}"

    assert not [s for s in spans if s["span_attributes"]["type"] == SpanTypeAttribute.TOOL]

    # Find agent_run and chat spans
    agent_span = _find_agent_span(spans)
    chat_span = next((s for s in spans if "chat" in s["span_attributes"]["name"]), None)

    assert agent_span is not None, "agent_run span not found"
    assert chat_span is not None, "chat span not found"

    # Check agent span
    assert agent_span["span_attributes"]["type"] == SpanTypeAttribute.TASK
    assert agent_span["metadata"]["model"] == "gpt-6-luna"
    assert agent_span["metadata"]["provider"] == "openai"
    assert "10 + 15" in str(agent_span["input"])
    assert "25" in str(agent_span["output"])
    _assert_metrics_are_valid(agent_span["metrics"], start, end)

    # Check chat span is a descendant of agent_run
    span_by_id = {s["span_id"]: s for s in spans}

    assert _is_descendant(span_by_id, chat_span, agent_span["span_id"]), "chat span should be nested under agent_run"
    assert chat_span["metadata"]["model"] == "gpt-6-luna"
    assert chat_span["metadata"]["provider"] == "openai"
    output_tool = next(
        (
            tool
            for tool in chat_span["metadata"]["tools"]
            if tool.get("type") == "function" and tool.get("function", {}).get("name") == "final_result"
        ),
        None,
    )
    assert output_tool is not None
    assert set(output_tool["function"]) == {"name", "description", "parameters", "strict"}
    assert output_tool["function"]["parameters"]["properties"]["answer"]["type"] == "integer"
    assert output_tool["function"]["strict"] is True
    _assert_metrics_are_valid(chat_span["metrics"], start, end)

    # Wrapper agent_run span must not log token metrics (would double-count at rollup).
    assert "prompt_tokens" not in agent_span["metrics"]
    assert "completion_tokens" not in agent_span["metrics"]
    assert chat_span["metrics"]["prompt_tokens"] > 0
    assert chat_span["metrics"]["completion_tokens"] > 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "settings_source",
    [
        pytest.param("agent", marks=pytest.mark.vcr(cassette_name="test_agent_with_model_settings_in_metadata")),
        pytest.param("run", marks=pytest.mark.vcr(cassette_name="test_agent_with_model_settings_override_in_input")),
    ],
)
async def test_agent_model_settings(memory_logger, settings_source):
    """Agent defaults go in metadata; run overrides go in input and reach the model."""
    from pydantic_ai.usage import RunUsage

    assert not memory_logger.pop()
    run_kwargs = {}
    headers = {"X-Application-State": "internal"}
    if settings_source == "run":
        agent = Agent(MODEL, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=50))
        settings = ModelSettings(**OPENAI_SETTINGS, max_tokens=200, temperature=0.9, extra_headers=headers)
        prompt = "Tell me a story"
        run_kwargs = {"model_settings": settings, "infer_name": False, "usage": RunUsage()}
    else:
        settings = ModelSettings(**OPENAI_SETTINGS, max_tokens=100, temperature=0.5, extra_headers=headers)
        agent = Agent(MODEL, model_settings=settings)
        prompt = "Say hello"

    start = time.time()
    result = await agent.run(prompt, metadata={"application_state": "internal"}, **run_kwargs)
    end = time.time()
    assert result.output

    spans = memory_logger.pop()
    assert len(spans) == 2
    agent_span = _find_agent_span(spans)
    chat_span = next(span for span in spans if span["span_attributes"]["type"] == SpanTypeAttribute.LLM)
    assert agent_span is not None
    assert "metadata" not in agent_span["input"]
    expected_settings = {key: value for key, value in settings.items() if key != "extra_headers"}
    if settings_source == "run":
        assert agent_span["input"]["model_settings"] == expected_settings
        assert "model_settings" not in agent_span["metadata"]
    else:
        assert agent_span["metadata"]["model_settings"] == expected_settings
        assert "model_settings" not in agent_span["input"]
    assert "infer_name" not in agent_span["input"]
    assert "usage" not in agent_span["input"]

    assert chat_span["input"]["model_settings"] == expected_settings
    assert chat_span["metadata"]["invocation_params"] == expected_settings
    assert "model_settings" not in chat_span["metadata"]
    assert chat_span["span_parents"] == [agent_span["span_id"]]
    for span in (agent_span, chat_span):
        assert span["metadata"]["model"] == "gpt-6-luna"
        assert span["metadata"]["provider"] == "openai"
        _assert_metrics_are_valid(span["metrics"], start, end)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_agent_with_system_prompt_in_metadata(memory_logger):
    """Test that system_prompt from agent config appears in input (it's semantically part of LLM input)."""
    assert not memory_logger.pop()

    system_prompt = "You are a helpful AI assistant who speaks like a pirate."
    agent = Agent(MODEL, system_prompt=system_prompt, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=100))

    start = time.time()
    result = await agent.run("What is the weather?")
    end = time.time()

    assert result.output

    # Check spans
    spans = memory_logger.pop()
    assert len(spans) == 2, f"Expected 2 spans (agent_run + chat), got {len(spans)}"

    # Find agent_run span
    agent_span = _find_agent_span(spans)
    assert agent_span is not None, "agent_run span not found"

    # Verify system_prompt is in input (because it's semantically part of the LLM input)
    assert "system_prompt" in agent_span["input"], "system_prompt should be in agent_run input"
    assert agent_span["input"]["system_prompt"] == system_prompt, (
        "system_prompt should be the actual string, not a method reference"
    )

    # Verify system_prompt is NOT in metadata
    assert "system_prompt" not in agent_span["metadata"], "system_prompt should NOT be in agent_run metadata"

    # Verify other metadata is present
    assert agent_span["metadata"]["model"] == "gpt-6-luna"
    assert agent_span["metadata"]["provider"] == "openai"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_agent_with_instructions_and_dynamic_system_prompt(memory_logger):
    """Resolved instructions and system prompts should appear on agent and model spans."""
    assert not memory_logger.pop()

    instructions = "Answer with only the number requested by the user."
    dynamic_system_prompt = "The user is currently taking a math quiz."
    agent = Agent(MODEL, instructions=instructions, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=100))

    @agent.system_prompt
    def add_dynamic_system_prompt():
        return dynamic_system_prompt

    result = await agent.run(TEST_PROMPT)
    assert "4" in str(result.output)

    spans = memory_logger.pop()
    assert len(spans) == 2, f"Expected 2 spans (agent_run + chat), got {len(spans)}"

    agent_span = next(span for span in spans if span["span_attributes"]["type"] == SpanTypeAttribute.TASK)
    chat_span = next(span for span in spans if span["span_attributes"]["type"] == SpanTypeAttribute.LLM)

    assert agent_span["input"]["instructions"] == instructions
    assert agent_span["input"]["system_prompt"] == dynamic_system_prompt

    request = chat_span["input"]["messages"][0]
    assert request["instructions"] == instructions
    assert any(
        part["part_kind"] == "system-prompt" and part["content"] == dynamic_system_prompt for part in request["parts"]
    )


@pytest.mark.vcr(cassette_name="test_agent_run_stream_sync")
@pytest.mark.parametrize("method", ["stream_text", "get_output", "stream_response"])
def test_agent_run_stream_sync(memory_logger, method):
    """Full consumption finalizes the agent and model spans before the result is dropped."""
    assert not memory_logger.pop()

    agent = Agent(MODEL, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=100))

    start = time.time()
    parent_span = current_span()
    result = agent.run_stream_sync("Count from 1 to 3")
    if method == "stream_text":
        full_text = "".join(result.stream_text(delta=True))
    elif method == "get_output":
        full_text = result.get_output()
    else:
        full_text = list(result.stream_response())[-1].text
    end = time.time()
    assert current_span() is parent_span

    # Verify we got streaming content
    assert full_text
    assert any(str(i) in full_text for i in range(1, 4))

    # Check spans - should have parent agent_run_stream_sync + nested spans
    spans = memory_logger.pop()
    assert len(spans) >= 2, f"Expected at least 2 spans (agent_run_stream_sync + chat), got {len(spans)}"

    # Find agent_run_stream_sync and chat spans
    agent_span = next((s for s in spans if "agent_run_stream_sync" in s["span_attributes"]["name"]), None)
    chat_span = next((s for s in spans if "chat" in s["span_attributes"]["name"]), None)

    assert agent_span is not None, "agent_run_stream_sync span not found"
    assert chat_span is not None, "chat span not found"

    # Check agent span
    assert agent_span["span_attributes"]["type"] == SpanTypeAttribute.TASK
    assert agent_span["span_attributes"]["name"] == "agent_run_stream_sync [agent]"
    assert agent_span["metadata"]["model"] == "gpt-6-luna"
    assert "Count from 1 to 3" in str(agent_span["input"])
    _assert_metrics_are_valid(agent_span["metrics"], start, end)

    if method != "get_output":
        ttft = agent_span["metrics"]["time_to_first_token"]
        # VCR replay is near-instant and Windows clocks can put start and the first chunk in the same tick.
        assert 0 <= ttft <= agent_span["metrics"]["duration"]
        assert ttft < MAX_REASONABLE_TTFT_SECONDS

    # Check chat span is a descendant of agent_run_stream_sync
    span_by_id = {s["span_id"]: s for s in spans}

    assert _is_descendant(span_by_id, chat_span, agent_span["span_id"]), (
        "chat span should be nested under agent_run_stream_sync"
    )
    assert chat_span["metadata"]["model"] == "gpt-6-luna"
    assert chat_span["metadata"]["provider"] == "openai"
    nested_agent = next(s for s in spans if s["span_attributes"]["name"] == "agent_run_stream [agent]")
    _assert_metrics_are_valid(nested_agent["metrics"], start, end)
    assert nested_agent["output"]["response"]["state"] == "complete"
    assert chat_span["span_parents"] == [nested_agent["span_id"]]
    _assert_metrics_are_valid(chat_span["metrics"], start, end)
    assert full_text == "".join(p["content"] for p in chat_span["output"]["parts"] if p["part_kind"] == "text")
    assert chat_span["metrics"]["prompt_tokens"] > 0
    assert chat_span["metrics"]["completion_tokens"] > 0
    assert chat_span["metrics"]["tokens"] > 0

    # Wrapper agent_run_stream_sync span must not log token metrics.
    assert "prompt_tokens" not in agent_span["metrics"]
    assert "completion_tokens" not in agent_span["metrics"]

    del result
    assert not memory_logger.pop()


@pytest.mark.vcr(cassette_name="test_agent_run_stream_sync")
@pytest.mark.parametrize("read_chunk", [False, True])
def test_agent_run_stream_sync_abandoned(memory_logger, read_chunk):
    agent = Agent(MODEL, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=100))
    parent_span = current_span()
    result = agent.run_stream_sync("Count from 1 to 3")
    if read_chunk:
        chunks = result.stream_text(delta=True)
        assert next(chunks)
        chunks.close()

    del result

    assert current_span() is parent_span
    spans = {span["span_attributes"]["name"]: span for span in memory_logger.pop()}
    for name in ("agent_run_stream_sync [agent]", "agent_run_stream [agent]", "chat gpt-6-luna"):
        assert spans[name]["metrics"]["end"] >= spans[name]["metrics"]["start"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("direct_iteration", "prompt", "max_tokens"),
    [
        pytest.param(False, "What is 5+5?", 100, marks=pytest.mark.vcr(cassette_name="test_agent_run_stream_events")),
        pytest.param(
            True,
            "What is 3+7?",
            50,
            marks=pytest.mark.vcr(cassette_name="test_agent_run_stream_events_direct_async_for_compatibility"),
        ),
    ],
    ids=["context-manager", "direct-iteration"],
)
async def test_agent_run_stream_events(memory_logger, direct_iteration, prompt, max_tokens):
    assert not memory_logger.pop()

    agent = Agent(MODEL, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=max_tokens))

    start = time.time()
    # Consume all events. Pydantic AI <2 returned a directly async-iterable
    # object; v2 returns an async context manager whose entered value is
    # async-iterable. Exercise the real provider-backed path for both shapes.
    event_stream = agent.run_stream_events(prompt)
    if not direct_iteration and hasattr(event_stream, "__aenter__"):
        async with event_stream as entered_event_stream:
            events = [event async for event in entered_event_stream]
    else:
        events = [event async for event in event_stream]
    end = time.time()

    assert events
    assert all(event is not None for event in events)

    # Check spans - should have agent_run_stream_events span
    spans = memory_logger.pop()
    assert len(spans) >= 1, f"Expected at least 1 span, got {len(spans)}"

    # Find agent_run_stream_events span
    agent_span = next((s for s in spans if "agent_run_stream_events" in s["span_attributes"]["name"]), None)
    assert agent_span is not None, "agent_run_stream_events span not found"

    # Check agent span has basic structure
    assert agent_span["span_attributes"]["type"] == SpanTypeAttribute.TASK
    assert agent_span["span_attributes"]["name"] == "agent_run_stream_events [agent]"
    assert agent_span["metadata"]["model"] == "gpt-6-luna"
    assert prompt in str(agent_span["input"])
    assert agent_span["metrics"]["event_count"] == len(events)
    assert agent_span["output"]
    assert "10" in str(agent_span["output"])
    _assert_metrics_are_valid(agent_span["metrics"], start, end)

    # Regression: wrapper agent_run_stream_events span must NOT log token metrics.
    # Trace-tree rollup over non-scorer spans plus experiment-level token sums would
    # otherwise double-count against the leaf chat span.
    for token_key in ("prompt_tokens", "completion_tokens", "tokens", "prompt_cached_tokens"):
        assert token_key not in agent_span["metrics"], (
            f"wrapper span must not log {token_key}; it duplicates the leaf chat span"
        )


@pytest.mark.vcr
def test_direct_model_request_stream_sync(memory_logger, direct):
    """Test direct API model_request_stream_sync() - verifies time_to_first_token."""
    assert not memory_logger.pop()

    messages = [ModelRequest(parts=[UserPromptPart(content="Count from 1 to 3")])]

    start = time.time()
    chunk_count = 0
    with direct.model_request_stream_sync(model=MODEL, messages=messages, model_settings=OPENAI_SETTINGS) as stream:
        for chunk in stream:
            chunk_count += 1
    end = time.time()

    # Verify we got chunks
    assert chunk_count > 0

    # Check spans
    spans = memory_logger.pop()
    assert len(spans) >= 1

    span = next((s for s in spans if s["span_attributes"]["name"] == "model_request_stream_sync"), None)
    assert span is not None
    assert span["span_attributes"]["type"] == SpanTypeAttribute.TASK
    assert span["metadata"]["model"] == "gpt-6-luna"
    assert "output" in span
    assert "parts" in span["output"]
    _assert_metrics_are_valid(span["metrics"], start, end)

    # CRITICAL: Verify time_to_first_token is captured in sync direct streaming
    assert "time_to_first_token" in span["metrics"], (
        "model_request_stream_sync span should have time_to_first_token metric"
    )
    ttft = span["metrics"]["time_to_first_token"]
    duration = span["metrics"]["duration"]

    # time_to_first_token should be reasonable: >= 0 and <= duration. VCR replay is near-instant
    # and Windows clocks tick coarsely, so the first chunk can land in the same tick as start.
    assert ttft >= 0, f"time_to_first_token should be >= 0, got {ttft}"
    assert ttft <= duration, f"time_to_first_token ({ttft}s) should be <= duration ({duration}s)"
    assert ttft < MAX_REASONABLE_TTFT_SECONDS, (
        f"time_to_first_token should be < {MAX_REASONABLE_TTFT_SECONDS}s for API call, got {ttft}s"
    )

    # Regression: model_request_stream_sync wrapper span must NOT log token metrics.
    # `_DirectStreamWrapperSync.__exit__` always uses `_wrapper_span_metrics`; sync
    # direct streaming has no leaf chat span, so this is the only span we emit and
    # token totals would otherwise be derived twice once a leaf is added.
    for token_key in ("prompt_tokens", "completion_tokens", "tokens", "prompt_cached_tokens"):
        assert token_key not in span["metrics"], (
            f"wrapper span must not log {token_key}; it duplicates the leaf chat span"
        )


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_stream_early_break_async_generator(memory_logger, direct):
    """Test breaking early from an async generator wrapper around a stream.

    This reproduces the 'Token was created in a different Context' error that occurs
    when breaking early from async generators. The cleanup happens in a different
    async context, causing ContextVar token errors.

    Our fix: Clear the context token before cleanup to make unset_current() use
    the safe set(None) path instead of reset(token).
    """
    assert not memory_logger.pop()

    messages = [ModelRequest(parts=[UserPromptPart(content="Count from 1 to 5")])]

    async def stream_wrapper():
        """Wrap the stream in an async generator (common customer pattern)."""
        async with direct.model_request_stream(
            model=MODEL, messages=messages, model_settings=OPENAI_SETTINGS
        ) as stream:
            count = 0
            async for chunk in stream:
                yield chunk
                count += 1
                if count >= 3:
                    # Break early - this triggers cleanup in different context
                    break

    start = time.time()
    chunk_count = 0

    # This should NOT raise ValueError about "different Context"
    async for chunk in stream_wrapper():
        chunk_count += 1

    end = time.time()

    # Should not raise ValueError about context token
    assert chunk_count == 3

    # Check spans - should have created a span despite early break
    spans = memory_logger.pop()
    assert len(spans) >= 1, "Should have at least one span even with early break"

    span = spans[0]
    assert span["span_attributes"]["type"] == SpanTypeAttribute.TASK
    assert span["span_attributes"]["name"] == "model_request_stream"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_agent_stream_early_break(memory_logger):
    """Test breaking early from agent.run_stream() context manager.

    Verifies that breaking early from the stream doesn't cause context token errors
    and that spans are still properly logged.
    """
    assert not memory_logger.pop()

    agent = Agent(MODEL, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=100))

    start = time.time()
    text_count = 0

    # Break early from stream - should not raise context token error
    async with agent.run_stream("Count from 1 to 10") as result:
        async for text in result.stream_text(delta=True):
            text_count += 1
            if text_count >= 2:  # Lower threshold - streaming may not produce many chunks
                break  # Early break

    end = time.time()

    assert text_count >= 1  # At least one chunk received

    # Check spans - may have incomplete spans due to early break
    spans = memory_logger.pop()
    assert len(spans) >= 1, f"Expected at least 1 span, got {len(spans)}"

    agent_span = next((s for s in spans if "agent_run_stream" in s["span_attributes"]["name"]), None)
    assert agent_span is not None, "agent_run_stream span should survive an early break"
    assert agent_span["span_attributes"]["type"] == SpanTypeAttribute.TASK
    _assert_metrics_are_valid(agent_span["metrics"], start, end)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_stream_buffer_pattern_early_return(memory_logger, direct):
    """Test the _stream_single/_buffer_stream pattern with early return.

    This tests a common customer pattern where:
    1. An async generator wraps a stream and yields chunks + final response
    2. A consumer function returns early when it sees the final ModelResponse
    3. The generator cleanup happens in a different async context

    This pattern would trigger 'Token was created in a different Context' errors
    before the task-tracking fix, because the consumer's early return causes
    the generator to be cleaned up in a different task context.
    """
    from collections.abc import AsyncIterator

    from pydantic_ai.messages import ModelResponse

    assert not memory_logger.pop()

    messages = [ModelRequest(parts=[UserPromptPart(content="Count from 1 to 5")])]

    class LLMStreamResponse:
        """Wrapper for streaming responses."""

        def __init__(self, llm_response, is_final=False):
            self.llm_response = llm_response
            self.is_final = is_final

    async def _stream_single() -> AsyncIterator[LLMStreamResponse]:
        """Async generator that yields streaming chunks and final response."""
        async with direct.model_request_stream(
            model=MODEL, messages=messages, model_settings=OPENAI_SETTINGS
        ) as stream:
            async for chunk in stream:
                yield LLMStreamResponse(llm_response=chunk, is_final=False)

            # Yield the final response after streaming completes
            response = stream.get()
            yield LLMStreamResponse(llm_response=response, is_final=True)

    async def _buffer_stream() -> LLMStreamResponse:
        """Consumer that returns early when it gets a ModelResponse.

        This early return causes the generator to be cleaned up in a different
        async context than where it was created, triggering the context issue.
        """
        async for event in _stream_single():
            if isinstance(event.llm_response, ModelResponse):
                # Early return - generator cleanup happens in different context
                return event
        raise RuntimeError("No ModelResponse received")

    start = time.time()

    # This should NOT raise ValueError about "different Context"
    result = await _buffer_stream()
    end = time.time()

    # Verify we got the final response
    assert isinstance(result.llm_response, ModelResponse)
    assert result.is_final

    # Check spans - should have created a span despite early generator cleanup
    spans = memory_logger.pop()
    assert len(spans) >= 1, "Should have at least one span even with early return"

    span = spans[0]
    assert span["span_attributes"]["type"] == SpanTypeAttribute.TASK
    assert span["span_attributes"]["name"] == "model_request_stream"
    assert "start" in span["metrics"]
    assert span["metrics"]["start"] >= start
    # "end" may not be present if span was terminated early, but if present it should be valid
    if "end" in span["metrics"]:
        assert span["metrics"]["end"] <= end


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_agent_stream_buffer_pattern_early_return(memory_logger):
    """Test the _stream_single/_buffer_stream pattern with agent.run_stream().

    This tests the same buffer/stream pattern but with the high-level Agent API
    to ensure _AgentStreamWrapper also handles context cleanup correctly.

    Pattern:
    1. An async generator wraps agent.run_stream() and yields events + final result
    2. A consumer returns early when it sees the final result
    3. Generator cleanup happens in a different context

    This verifies both _AgentStreamWrapper and _DirectStreamWrapper handle
    task context changes correctly.
    """
    from collections.abc import AsyncIterator

    assert not memory_logger.pop()

    agent = Agent(MODEL, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=100))

    class StreamEvent:
        """Wrapper for stream events."""

        def __init__(self, data, is_final=False):
            self.data = data
            self.is_final = is_final

    async def _agent_stream_wrapper() -> AsyncIterator[StreamEvent]:
        """Async generator that wraps agent streaming."""
        async with agent.run_stream("Count from 1 to 5") as result:
            # Yield text chunks
            async for text in result.stream_text(delta=True):
                yield StreamEvent(data=text, is_final=False)

            # Yield final result after streaming
            # Note: We can't call result.output here as it's consumed during streaming,
            # so we yield a marker for the final event
            yield StreamEvent(data="FINAL", is_final=True)

    async def _consume_until_final() -> StreamEvent:
        """Consumer that returns early when it sees final event.

        This early return causes generator cleanup in different context.
        """
        async for event in _agent_stream_wrapper():
            if event.is_final:
                # Early return - generator cleanup in different context
                return event
        raise RuntimeError("No final event received")

    start = time.time()

    # This should NOT raise ValueError about "different Context"
    result = await _consume_until_final()
    end = time.time()

    # Verify we got the final event
    assert result.is_final
    assert result.data == "FINAL"

    # Check spans - should have created spans despite early generator cleanup
    spans = memory_logger.pop()
    assert len(spans) >= 1, "Should have at least one span"

    # Find agent_run_stream span
    agent_span = next((s for s in spans if "agent_run_stream" in s["span_attributes"]["name"]), None)
    assert agent_span is not None, "agent_run_stream span should exist"
    assert agent_span["span_attributes"]["type"] == SpanTypeAttribute.TASK
    assert "start" in agent_span["metrics"]


# Small test image (1x1 PNG)
_TINY_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
# Minimal PDF (this is a valid but minimal PDF structure)
_TINY_PDF = b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj 2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj 3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R>>endobj 4 0 obj<</Length 44>>stream\nBT /F1 12 Tf 100 700 Td (Test Document) Tj ET\nendstream\nendobj\nxref\n0 5\n0000000000 65535 f\n0000000009 00000 n\n0000000058 00000 n\n0000000115 00000 n\n0000000214 00000 n\ntrailer<</Size 5/Root 1 0 R>>\nstartxref\n307\n%%EOF"


@pytest.mark.vcr
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "data,media_type,prompt,max_tokens",
    [
        (_TINY_PNG, "image/png", "What color is this image?", 50),
        (_TINY_PDF, "application/pdf", "What is in this document?", 150),
    ],
    ids=["image", "pdf"],
)
async def test_agent_with_binary_input(memory_logger, data, media_type, prompt, max_tokens):
    """Test that agents with binary input (images, PDFs) work correctly.

    Verifies that BinaryContent is properly converted to Braintrust attachments
    in both the agent_run span (parent) and chat span (child).
    """
    from pydantic_ai.models.function import BinaryContent

    assert not memory_logger.pop()

    agent = Agent(MODEL, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=max_tokens))

    start = time.time()
    result = await agent.run(
        [
            BinaryContent(data=data, media_type=media_type),
            prompt,
        ]
    )
    end = time.time()

    assert result.output
    assert isinstance(result.output, str)

    # Check spans - should have both agent_run and chat spans
    spans = memory_logger.pop()
    assert len(spans) >= 2, f"Expected at least 2 spans (agent_run + chat), got {len(spans)}"

    # Find agent_run span (parent)
    agent_span = _find_agent_span(spans)
    assert agent_span is not None, "agent_run span not found"

    # Find chat span (child)
    chat_span = next((s for s in spans if "chat" in s["span_attributes"]["name"]), None)
    assert chat_span is not None, "chat span not found"

    # Verify basic span structure
    assert agent_span["span_attributes"]["type"] == SpanTypeAttribute.TASK
    assert agent_span["metadata"]["model"] == "gpt-6-luna"
    _assert_metrics_are_valid(agent_span["metrics"], start, end)
    _assert_metrics_are_valid(chat_span["metrics"], start, end)

    # CRITICAL: Verify that BOTH spans properly serialize BinaryContent to attachments
    # Verify agent_run span has attachment
    assert _has_binary_attachment(agent_span.get("input", {}), media_type), (
        "agent_run span should have BinaryContent converted to Braintrust Attachment. "
        f"Input: {agent_span.get('input', {})}"
    )

    # Verify chat span has attachment (this is the key test for the bug)
    assert _has_binary_attachment(chat_span.get("input", {}), media_type), (
        "chat span should have BinaryContent converted to Braintrust Attachment. "
        "The child span should process attachments the same way as the parent. "
        f"Input: {chat_span.get('input', {})}"
    )


@pytest.mark.vcr(cassette_name="test_agent_with_tool_execution")
@pytest.mark.asyncio
@pytest.mark.parametrize("method,tool_logging", [("run", None), ("iter", None), ("run", "names"), ("run", "none")])
async def test_agent_with_tool_execution(request, method, tool_logging):
    """Test that tool execution creates proper span hierarchy.

    Verifies that:
    1. Agent creates proper spans for tool calls
    2. Tool execution is captured in spans (ideally with "running tools" parent)
    3. Individual tool calls create child spans
    """
    if tool_logging is not None:
        assert setup_pydantic_ai(project_name=PROJECT_NAME, tool_logging=tool_logging)
        request.addfinalizer(lambda: setup_pydantic_ai(project_name=PROJECT_NAME, tool_logging="full"))
    memory_logger = request.getfixturevalue("memory_logger")

    agent = Agent(MODEL, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=200))

    @agent.tool_plain
    def calculate(operation: str, a: float, b: float) -> str:
        """Perform a mathematical calculation.

        Args:
            operation: The mathematical operation (add, subtract, multiply, divide)
            a: First number
            b: Second number
        """
        ops = {
            "add": a + b,
            "subtract": a - b,
            "multiply": a * b,
            "divide": a / b if b != 0 else "Error: Division by zero",
        }
        return str(ops.get(operation, "Invalid operation"))

    prompt = "What is 127 multiplied by 49?"
    parent_span = logger.current_span()
    start = time.time()
    if method == "iter":
        async with agent.iter(prompt) as run:
            async for _ in run:
                pass
            result = run.result
            active_span = logger.current_span()
        assert active_span is not parent_span
    else:
        result = await agent.run(prompt)
    end = time.time()
    assert logger.current_span() is parent_span

    assert result.output
    assert "6" in str(result.output) and "223" in str(result.output)  # Result contains 6223 (possibly formatted)

    # Check spans
    spans = memory_logger.pop()

    # We should have at least agent_run and chat spans
    # TODO: Add "running tools" parent span and "running tool: calculate" child span
    assert len(spans) >= 2, f"Expected at least 2 spans, got {len(spans)}"

    # Find agent_run span
    agent_span = _find_agent_span(spans)
    assert agent_span is not None, "agent_run span not found"
    assert [s for s in spans if not s["span_parents"]] == [agent_span]
    assert [s for s in spans if s["span_attributes"]["type"] == SpanTypeAttribute.TASK] == [agent_span]
    assert agent_span["span_attributes"]["name"] == "agent_run [agent]"
    assert agent_span["input"]["user_prompt"] == prompt
    assert agent_span["output"]["output"] == result.output
    assert agent_span["context"]["span_origin"]["instrumentation"]["name"] == "pydantic-ai-auto"
    _assert_metrics_are_valid(agent_span["metrics"], start, end)

    # Verify that toolsets are captured in input with correct tool names
    assert "toolsets" in agent_span["input"], "toolsets should be in input (not metadata)"
    toolsets = agent_span["input"]["toolsets"]
    assert len(toolsets) > 0, "At least one toolset should be present"

    # Find the agent toolset
    agent_toolset = None
    for ts in toolsets:
        if ts.get("id") == "<agent>":
            agent_toolset = ts
            break

    assert agent_toolset is not None, "Agent toolset not found"
    assert "tools" in agent_toolset, "tools should be in agent toolset"

    # Verify calculate tool is present (tools are now dicts with full schemas in input)
    tools = agent_toolset["tools"]
    assert isinstance(tools, list), "tools should be a list"
    tool_names = [t["name"] for t in tools if isinstance(t, dict)]
    assert "calculate" in tool_names, f"calculate tool should be in tools list, got: {tool_names}"

    # Tool definitions passed to each leaf model call belong in metadata.tools.
    chat_spans = [s for s in spans if "chat" in s["span_attributes"]["name"]]
    assert chat_spans, "chat span not found"
    for chat_span in chat_spans:
        assert chat_span["span_parents"] == [agent_span["span_id"]]
        if tool_logging == "none":
            assert "tools" not in chat_span["metadata"]
            continue
        model_tools = chat_span["metadata"]["tools"]
        if tool_logging == "names":
            assert model_tools == ["calculate"]
            continue
        calculate_tool = next(
            (
                tool
                for tool in model_tools
                if tool.get("type") == "function" and tool.get("function", {}).get("name") == "calculate"
            ),
            None,
        )
        assert calculate_tool is not None, f"calculate tool should be in chat metadata.tools, got: {model_tools}"
        assert set(calculate_tool) == {"type", "function"}
        assert set(calculate_tool["function"]) == {"name", "description", "parameters", "strict"}
        assert "operation" in calculate_tool["function"]["parameters"]["properties"]
        assert calculate_tool["function"]["strict"] is True

    # Verify toolsets are NOT in metadata (following the principle: agent.run() accepts it)
    assert "toolsets" not in agent_span["metadata"], "toolsets should NOT be in metadata"

    tool_spans = [s for s in spans if s["span_attributes"].get("type") == SpanTypeAttribute.TOOL]
    assert len(tool_spans) >= 1, f"Expected at least 1 TOOL span, got {len(tool_spans)}"

    calc_tool_span = next((s for s in tool_spans if s["span_attributes"]["name"] == "calculate"), None)
    assert calc_tool_span is not None, "calculate TOOL span not found"
    assert calc_tool_span["input"] is not None, "tool span should have input"
    assert calc_tool_span["output"] is not None, "tool span should have output"
    assert calc_tool_span["span_parents"] == [agent_span["span_id"]], "tool span should be nested under agent_run"


@pytest.mark.vcr(cassette_name="test_agent_run_async")
@pytest.mark.asyncio
@pytest.mark.parametrize("body_raises", [False, True])
async def test_agent_iter_exits_before_completion(memory_logger, body_raises):
    agent = Agent(MODEL, name="early-exit", model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=50))
    parent_span = logger.current_span()
    start = time.time()
    with pytest.raises(RuntimeError, match="stop iterating") if body_raises else nullcontext():
        async with agent.iter(TEST_PROMPT) as run:
            request_node = await run.next(run.next_node)
            assert Agent.is_model_request_node(request_node)
            await run.next(request_node)
            assert run.result is None
            if body_raises:
                raise RuntimeError("stop iterating")
    end = time.time()

    assert logger.current_span() is parent_span
    spans = memory_logger.pop()
    assert len(spans) == 2
    agent_span = _find_agent_span(spans)
    assert agent_span is not None
    assert agent_span["span_attributes"]["name"] == "agent_run [early-exit]"
    assert agent_span.get("output") is None
    if body_raises:
        assert "stop iterating" in agent_span["error"]
    else:
        assert not agent_span.get("error")
    (llm_span,) = [span for span in spans if span["span_attributes"]["type"] == SpanTypeAttribute.LLM]
    assert llm_span["span_parents"] == [agent_span["span_id"]]
    _assert_metrics_are_valid(agent_span["metrics"], start, end)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_tool_execution_tracing_does_not_depend_on_message_reconstruction(memory_logger, monkeypatch):
    """Real tool execution spans should be emitted even if message reconstruction is unavailable."""
    from braintrust.integrations.pydantic_ai import tracing as pydantic_ai_tracing

    assert not memory_logger.pop()

    def fail_if_called(result):
        raise AssertionError("message-based tool span reconstruction should not run")

    monkeypatch.setattr(pydantic_ai_tracing, "_create_tool_spans_from_messages_impl", fail_if_called)

    agent = Agent(MODEL, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=200))

    @agent.tool_plain
    def get_weather(city: str) -> str:
        return f"It's sunny in {city}"

    start = time.time()
    result = await agent.run("What's the weather in Paris?")
    end = time.time()

    assert result.output
    assert "Paris" in str(result.output) or "sunny" in str(result.output)

    spans = memory_logger.pop()
    agent_span = _find_agent_span(spans)
    tool_span = next((s for s in spans if s["span_attributes"].get("name") == "get_weather"), None)
    chat_spans = [s for s in spans if "chat" in s["span_attributes"]["name"]]

    assert agent_span is not None, "agent_run span not found"
    assert tool_span is not None, "runtime tool span not found"
    assert chat_spans, "chat span not found"
    for chat_span in chat_spans:
        weather_tool = next(
            tool for tool in chat_span["metadata"]["tools"] if tool["function"]["name"] == "get_weather"
        )
        assert weather_tool["function"].get("description") in (None, "")
    assert tool_span["span_attributes"]["type"] == SpanTypeAttribute.TOOL
    assert tool_span["span_parents"] == [agent_span["span_id"]]
    assert tool_span["metadata"].get("tool_call_id")
    assert tool_span["metrics"]["duration"] >= 0
    assert "paris" in str(tool_span["input"]).lower()
    assert "sunny" in str(tool_span["output"]).lower()
    _assert_metrics_are_valid(agent_span["metrics"], start, end)


@pytest.fixture(params=["executed", "reconstructed"], ids=["live", "from-messages"])
def tool_span_outcome(request, monkeypatch):
    if request.param == "reconstructed":
        from braintrust.integrations.pydantic_ai.patchers import ToolManagerFunctionToolPatcher
        from pydantic_ai._agent_graph import ToolManager

        # Exercise fallback tracing with the real tool execution method.
        for patcher in ToolManagerFunctionToolPatcher.sub_patchers:
            if patcher.applies(pydantic_ai, None):
                name = patcher.target_path.rsplit(".", 1)[-1]
                method = getattr(ToolManager, name)
                monkeypatch.setattr(ToolManager, name, method.__wrapped__)
    return request.param


@pytest.mark.vcr(cassette_name="test_tool_execution_creates_spans")
def test_tool_execution_creates_spans(memory_logger, tool_span_outcome):
    """A synchronous agent run emits one span per tool call."""
    assert not memory_logger.pop()

    agent = Agent(MODEL, name="calculator", model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=500))

    @agent.tool_plain
    def calculate(operation: str, a: float, b: float) -> float:
        """Perform a mathematical calculation."""
        if operation == "multiply":
            return a * b
        elif operation == "add":
            return a + b
        else:
            return 0.0

    # Run the agent with a query that will use the tool
    result = agent.run_sync("What is 127 multiplied by 49?")

    # Verify the tool was actually called and result is correct
    assert result.output
    assert "6223" in str(result.output) or "6,223" in str(result.output), (
        f"Expected calculation result in output: {result.output}"
    )

    # Get logged spans
    spans = memory_logger.pop()

    # Find spans by type
    sync_span = next(s for s in spans if s["span_attributes"]["name"] == "agent_run_sync [calculator]")
    agent_span = next(s for s in spans if s["span_attributes"]["name"] == "agent_run [calculator]")
    chat_spans = [s for s in spans if "chat" in s["span_attributes"]["name"]]

    # Assertions - verify basic tracing works with tools
    assert len(chat_spans) >= 1, f"Expected at least 1 chat span, got {len(chat_spans)}"

    # Verify agent span has tool information in input
    assert "toolsets" in sync_span["input"], "Tool information should be captured in agent input"
    toolsets = sync_span["input"]["toolsets"]
    agent_toolset = next((ts for ts in toolsets if ts.get("id") == "<agent>"), None)
    assert agent_toolset is not None, "Agent toolset should be in input"

    # Verify calculate tool is in the toolset
    tools = agent_toolset.get("tools", [])
    tool_names = [t["name"] for t in tools if isinstance(t, dict)]
    assert "calculate" in tool_names, f"calculate tool should be in toolset, got: {tool_names}"

    tool_call_count = sum(
        isinstance(part, ToolCallPart) for message in result.new_messages() for part in message.parts
    )
    tool_spans = [s for s in spans if s["span_attributes"].get("type") == SpanTypeAttribute.TOOL]
    assert len(tool_spans) == tool_call_count >= 1, (
        f"Expected one TOOL span per tool call ({tool_call_count}), got {len(tool_spans)}"
    )
    calc_tool_span = _single_tool_span(tool_spans, "calculate")
    assert calc_tool_span["metadata"]["tool_outcome"] == tool_span_outcome
    assert calc_tool_span["input"] is not None, "tool span should have input"
    assert calc_tool_span["output"] == 6223.0
    assert agent_span["span_parents"] == [sync_span["span_id"]]
    assert calc_tool_span["span_parents"] == [agent_span["span_id"]]


@pytest.mark.vcr(cassette_name="test_tool_execution_logs_binary_attachments")
@pytest.mark.asyncio
@pytest.mark.parametrize("result_kind", ["binary", "list", "tool-return"])
async def test_tool_execution_logs_binary_attachments(memory_logger, tool_span_outcome, result_kind):
    from braintrust.logger import Attachment
    from pydantic_ai.messages import BinaryContent, ToolReturn, ToolReturnPart

    image = BinaryContent(data=_TINY_PNG, media_type="image/png")
    return_value = image if result_kind == "binary" else ["Template screenshot", image]
    tool_result = return_value
    if result_kind == "tool-return":
        tool_result = ToolReturn(
            return_value=return_value, content=("Preview", image), metadata={"source": "template"}
        )

    agent = Agent(MODEL, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=200))

    @agent.tool_plain
    def get_screenshot():
        """Get the template screenshot."""
        return tool_result

    result = await agent.run("Call get_screenshot and briefly describe the screenshot.")
    (tool_return,) = [
        part for message in result.new_messages() for part in message.parts if isinstance(part, ToolReturnPart)
    ]
    assert tool_return.content == return_value

    span = _single_tool_span(memory_logger.pop(), "get_screenshot")
    assert span["metadata"]["tool_outcome"] == tool_span_outcome
    output = span["output"]

    def assert_attachment(value):
        assert set(value) == {"type", "attachment", "media_type"}
        assert value["type"] == "binary"
        assert value["media_type"] == "image/png"
        attachment = value["attachment"]
        assert isinstance(attachment, Attachment)
        assert attachment.reference["content_type"] == "image/png"
        assert attachment.data == _TINY_PNG

    if result_kind == "tool-return" and tool_span_outcome == "executed":
        assert output["metadata"] == {"source": "template"}
        label, preview = output["content"]
        assert label == "Preview"
        assert_attachment(preview)
        output = output["return_value"]

    if result_kind != "binary":
        label, output = output
        assert label == "Template screenshot"

    assert_attachment(output)


def test_shape_tool_output_preserves_attachment_next_to_cyclic_list():
    from braintrust.integrations.pydantic_ai.tracing import _shape_tool_output
    from braintrust.logger import Attachment
    from pydantic_ai.messages import BinaryContent

    cyclic = []
    cyclic.append(cyclic)
    image = BinaryContent(data=_TINY_PNG, media_type="image/png")

    shaped = _shape_tool_output([cyclic, image])

    assert shaped[0] is cyclic
    assert isinstance(shaped[1]["attachment"], Attachment)


def _single_tool_span(spans, name):
    tool_spans = [s for s in spans if s["span_attributes"]["name"] == name]
    assert len(tool_spans) == 1, f"Expected exactly 1 {name} span, got {len(tool_spans)}"
    assert tool_spans[0]["span_attributes"]["type"] == SpanTypeAttribute.TOOL
    return tool_spans[0]


def _assert_deferred_tool_span(span, tool_call_id, kind):
    assert span.get("error") is None
    assert span.get("output") is None
    assert span["metadata"]["tool_call_id"] == tool_call_id
    assert span["metadata"]["deferred"] == kind
    assert span["metadata"]["tool_outcome"] == "deferred"
    assert span["metrics"]["duration"] >= 0


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_call_deferred_tool_is_not_logged_as_error(memory_logger):
    """A tool raising CallDeferred hands the call back to the caller; that is not a tool failure."""
    from pydantic_ai import DeferredToolRequests
    from pydantic_ai.exceptions import CallDeferred

    assert not memory_logger.pop()

    # CallDeferred(metadata=...) is only available in newer pydantic_ai versions.
    supports_metadata = hasattr(CallDeferred(), "metadata")

    agent = Agent(
        MODEL, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=200), output_type=[str, DeferredToolRequests]
    )

    @agent.tool_plain
    def run_long_job(job_name: str) -> str:
        """Start a long-running background job by name."""
        if supports_metadata:
            raise CallDeferred(metadata={"job_id": "job-123"})
        raise CallDeferred()

    result = await agent.run("Start the background job named 'nightly-report'.")

    assert isinstance(result.output, DeferredToolRequests)
    assert [call.tool_name for call in result.output.calls] == ["run_long_job"]

    tool_span = _single_tool_span(memory_logger.pop(), "run_long_job")
    _assert_deferred_tool_span(tool_span, result.output.calls[0].tool_call_id, "external")
    assert "deferred_metadata" not in tool_span["metadata"]


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_approval_required_tool_is_not_logged_as_error_and_resumes(memory_logger):
    """ApprovalRequired defers the call without an error span; the approved re-run logs normal output."""
    from pydantic_ai import DeferredToolRequests, DeferredToolResults, RunContext
    from pydantic_ai.exceptions import ApprovalRequired

    assert not memory_logger.pop()

    agent = Agent(
        MODEL, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=200), output_type=[str, DeferredToolRequests]
    )

    @agent.tool
    def delete_file(ctx: RunContext[None], path: str) -> str:
        """Delete the file at the given path."""
        if not ctx.tool_call_approved:
            raise ApprovalRequired()
        return f"Deleted {path}"

    first = await agent.run("Delete the file at /tmp/report.txt.")

    assert isinstance(first.output, DeferredToolRequests)
    assert [call.tool_name for call in first.output.approvals] == ["delete_file"]
    tool_call_id = first.output.approvals[0].tool_call_id

    _assert_deferred_tool_span(_single_tool_span(memory_logger.pop(), "delete_file"), tool_call_id, "unapproved")

    # answered_by is client-side only, so it doesn't change the recorded requests.
    answered_by = {"answered_by": {tool_call_id: "reviewer@example.com"}} if ANSWERED_BY_SUPPORTED else {}
    second = await agent.run(
        message_history=first.all_messages(),
        deferred_tool_results=DeferredToolResults(approvals={tool_call_id: True}, **answered_by),
    )

    assert isinstance(second.output, str)

    approved_span = _single_tool_span(memory_logger.pop(), "delete_file")
    assert approved_span.get("error") is None
    assert approved_span["output"] == "Deleted /tmp/report.txt"
    assert approved_span["metadata"]["tool_call_id"] == tool_call_id
    assert approved_span["metadata"]["tool_approval"] == "approved"
    if ANSWERED_BY_SUPPORTED:
        assert approved_span["metadata"]["tool_approval_answered_by"] == "reviewer@example.com"
    assert "deferred" not in approved_span["metadata"]


@pytest.mark.vcr(cassette_name="test_answered_external_call_has_no_approval_metadata")
@pytest.mark.asyncio
@pytest.mark.skipif(not ANSWERED_BY_SUPPORTED, reason="answered_by requires pydantic-ai >= 2.81.0")
async def test_answered_external_call_has_no_approval_metadata(memory_logger, tool_span_outcome):
    """answered_by on a deferred call that was never an approval must not surface as approval metadata."""
    from pydantic_ai import DeferredToolRequests, DeferredToolResults, RunContext
    from pydantic_ai.capabilities import HandleDeferredToolCalls
    from pydantic_ai.exceptions import CallDeferred

    assert not memory_logger.pop()

    async def answer(ctx: RunContext[None], requests: DeferredToolRequests) -> DeferredToolResults:
        return DeferredToolResults(
            calls={call.tool_call_id: "Job finished." for call in requests.calls},
            answered_by={call.tool_call_id: "job-runner" for call in requests.calls},
        )

    agent = Agent(
        MODEL,
        model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=200),
        capabilities=[HandleDeferredToolCalls(answer)],
    )

    @agent.tool_plain
    def run_long_job(job_name: str) -> str:
        """Start a long-running background job by name."""
        raise CallDeferred()

    result = await agent.run("Start the background job named 'nightly-report', then report its result.")

    assert isinstance(result.output, str)
    tool_span = _single_tool_span(memory_logger.pop(), "run_long_job")
    assert "tool_approval" not in tool_span["metadata"]
    assert "tool_approval_answered_by" not in tool_span["metadata"]


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_tool_exception_is_logged_as_error(memory_logger):
    """Genuine tool failures must still be logged as errors on the tool span."""
    assert not memory_logger.pop()

    agent = Agent(MODEL, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=200))

    @agent.tool_plain
    def publish_flow(flow_id: str) -> str:
        """Publish the flow with the given id."""
        raise RuntimeError("publish failed")

    with pytest.raises(RuntimeError, match="publish failed"):
        await agent.run("Publish the flow with id 'abc'.")

    tool_span = _single_tool_span(memory_logger.pop(), "publish_flow")
    assert "publish failed" in tool_span["error"]
    assert "deferred" not in tool_span["metadata"]
    assert tool_span["metadata"]["tool_outcome"] == "executed"


def test_agent_tool_metadata_extraction(memory_logger):
    """Test that agent tools are properly extracted with full schemas in INPUT (not metadata).

    Principle: If agent.run() accepts it, it goes in input only.
    """
    from braintrust.integrations.pydantic_ai.tracing import _build_agent_input_and_metadata

    agent = Agent(MODEL, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=100))

    # Add multiple tools with different signatures
    @agent.tool_plain
    def calculate(operation: str, a: float, b: float) -> str:
        """Perform a mathematical calculation."""
        return str(a + b)

    @agent.tool_plain
    def get_weather(location: str) -> str:
        """Get weather for a location."""
        return f"Weather in {location}"

    @agent.tool_plain
    def search_database(query: str, limit: int = 10) -> str:
        """Search the database."""
        return "Results"

    # Tool registered under a custom name (differs from the function name)
    @agent.tool_plain(name="custom_calculator")
    def calc(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    # Extract metadata using the actual function signature
    args = ("Test prompt",)
    kwargs = {}
    input_data, metadata = _build_agent_input_and_metadata(args, kwargs, agent)

    # Verify toolsets are in INPUT (since agent.run() accepts toolsets parameter)
    assert "toolsets" in input_data, "toolsets should be in input (can be passed to agent.run())"
    toolsets = input_data["toolsets"]
    assert len(toolsets) > 0, "At least one toolset should be present"

    # Verify toolsets are NOT in metadata (following the principle)
    assert "toolsets" not in metadata, "toolsets should NOT be in metadata (it's a run() parameter)"

    # Find the agent toolset
    agent_toolset = None
    for ts in toolsets:
        if ts.get("id") == "<agent>":
            agent_toolset = ts
            break

    assert agent_toolset is not None, "Agent toolset not found in input"
    assert agent_toolset.get("label") == "the agent", "Agent toolset should have correct label"
    assert "tools" in agent_toolset, "tools should be in agent toolset"

    # Verify all tools are present with FULL SCHEMAS
    tools = agent_toolset["tools"]
    assert isinstance(tools, list), "tools should be a list"
    assert len(tools) == 4, f"Should have exactly 4 tools, got {len(tools)}"

    # Check each tool has full schema information
    tool_names = [t["name"] for t in tools]
    assert "calculate" in tool_names, f"calculate tool should be present, got: {tool_names}"
    assert "get_weather" in tool_names, f"get_weather tool should be present, got: {tool_names}"
    assert "search_database" in tool_names, f"search_database tool should be present, got: {tool_names}"
    assert "custom_calculator" in tool_names, f"Should use custom tool name, got: {tool_names}"
    assert "calc" not in tool_names, f"Should not use the function name for a custom-named tool, got: {tool_names}"

    # Verify calculate tool has full schema
    calculate_tool = next(t for t in tools if t["name"] == "calculate")
    assert "description" in calculate_tool, "Tool should have description"
    assert "Perform a mathematical calculation" in calculate_tool["description"]
    assert "parameters" in calculate_tool, "Tool should have parameters schema"
    params = calculate_tool["parameters"]
    assert "properties" in params, "Parameters should have properties"
    assert "operation" in params["properties"], "Should have 'operation' parameter"
    assert "a" in params["properties"], "Should have 'a' parameter"
    assert "b" in params["properties"], "Should have 'b' parameter"
    assert params["properties"]["operation"]["type"] == "string"
    assert params["properties"]["a"]["type"] == "number"
    assert params["properties"]["b"]["type"] == "number"

    # Verify search_database has optional parameter
    search_tool = next(t for t in tools if t["name"] == "search_database")
    assert "parameters" in search_tool
    search_params = search_tool["parameters"]
    assert "query" in search_params["properties"]
    assert "limit" in search_params["properties"]
    # 'query' should be required, 'limit' should be optional (has default)
    assert "query" in search_params.get("required", [])


@pytest.mark.vcr(match_on=["method", "scheme", "host", "port", "path"])
@pytest.mark.asyncio
async def test_agent_run_anthropic_reasoning_tokens(memory_logger):
    """Real Anthropic extended-thinking response through pydantic-ai's own usage mapping.

    Verify the normalized usage field works even without the legacy details keys.
    """
    if os.environ.get("BRAINTRUST_TEST_PACKAGE_VERSION") != "latest":
        pytest.skip("Anthropic extended-thinking usage requires the latest pydantic-ai cassette")

    import anthropic
    from braintrust.integrations.pydantic_ai.tracing import _extract_response_metrics
    from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
    from pydantic_ai.providers.anthropic import AnthropicProvider

    assert not memory_logger.pop()

    model = AnthropicModel(
        "claude-haiku-5-5",
        provider=AnthropicProvider(anthropic_client=anthropic.AsyncAnthropic()),
    )
    agent = Agent(
        model,
        model_settings=AnthropicModelSettings(
            max_tokens=2048,
            anthropic_thinking=({"type": "adaptive", "display": "summarized"}),
        ),
    )

    result = await agent.run("What is 17 * 23? Think it through, then give the number.")
    assert "391" in str(result.output)

    spans = memory_logger.pop()
    chat_span = next((s for s in spans if "chat" in s["span_attributes"]["name"]), None)
    assert chat_span is not None, "chat span not found"
    assert chat_span["metadata"]["provider"] == "anthropic"

    response = result.all_messages()[-1]
    assert isinstance(response, ModelResponse)
    reasoning_tokens = response.usage.output_reasoning_tokens
    assert reasoning_tokens > 0
    # Reasoning is a subset of completion usage, not an additional token class.
    # pylint: disable=unsupported-membership-test,unsubscriptable-object
    assert chat_span["metrics"]["completion_reasoning_tokens"] == reasoning_tokens
    assert reasoning_tokens <= chat_span["metrics"]["completion_tokens"]
    assert chat_span["metrics"]["completion_tokens"] == response.usage.output_tokens
    for span in spans:
        if span["span_attributes"]["type"] == SpanTypeAttribute.TASK:
            assert "completion_reasoning_tokens" not in span["metrics"]
    # pylint: enable=unsupported-membership-test,unsubscriptable-object

    # Reuse the real provider usage without its legacy, provider-specific details.
    normalized_response = replace(response, usage=replace(response.usage, details={}))
    metrics = _extract_response_metrics(normalized_response, start_time=1.0, end_time=2.0)
    assert metrics is not None
    # pylint: disable=unsupported-membership-test,unsubscriptable-object
    assert metrics["completion_reasoning_tokens"] == reasoning_tokens
    # pylint: enable=unsupported-membership-test,unsubscriptable-object


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_agent_run_openai_web_search_usage(memory_logger):
    """Capture native web-search usage reported in RequestUsage.details."""
    if os.environ.get("BRAINTRUST_TEST_PACKAGE_VERSION") != "latest":
        pytest.skip("Native web search usage is covered by the latest pydantic-ai cassette")

    from pydantic_ai.capabilities import NativeTool
    from pydantic_ai.native_tools import WebSearchTool

    agent = Agent(
        "openai-responses:gpt-6-luna",
        capabilities=[NativeTool(WebSearchTool())],
        model_settings={"openai_reasoning_effort": "low"},
    )
    result = await agent.run("Search the web for the current weather in Paris and answer in one sentence.")
    assert result.output

    spans = memory_logger.pop()
    chat_span = next((s for s in spans if "chat" in s["span_attributes"]["name"]), None)
    assert chat_span is not None, "chat span not found"
    # pylint: disable=unsupported-membership-test,unsubscriptable-object
    assert chat_span["metadata"]["pydantic_ai_usage"]["web_search_requests"] > 0
    # pylint: enable=unsupported-membership-test,unsubscriptable-object


@pytest.mark.parametrize(
    "details_key, reasoning_tokens, expected",
    [
        pytest.param("thinking_tokens", None, 128, id="anthropic-fallback"),
        pytest.param("thoughts_tokens", None, 128, id="google-fallback"),
        pytest.param("reasoning_tokens", 64, 64, id="normalized-precedence"),
        pytest.param("reasoning_tokens", 0, 0, id="normalized-zero"),
    ],
)
def test_reasoning_tokens_extraction(details_key, reasoning_tokens, expected):
    """Prefer normalized usage, including zero, with legacy provider-key fallbacks."""
    from braintrust.integrations.pydantic_ai.tracing import _extract_response_metrics
    from pydantic_ai.usage import RequestUsage

    usage = RequestUsage(input_tokens=10, output_tokens=200, details={details_key: 128})
    if reasoning_tokens is not None and not hasattr(usage, "output_reasoning_tokens"):
        pytest.skip("Normalized reasoning tokens require newer pydantic-ai")
    if hasattr(usage, "output_reasoning_tokens"):
        setattr(usage, "output_reasoning_tokens", reasoning_tokens)
    response = ModelResponse(parts=[], usage=usage)

    metrics = _extract_response_metrics(response, start_time=1.0, end_time=2.0)

    assert metrics is not None
    # pylint: disable=unsupported-membership-test,unsubscriptable-object
    assert metrics["completion_reasoning_tokens"] == expected
    # pylint: enable=unsupported-membership-test,unsubscriptable-object


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_agent_run_stream_structured_output(memory_logger):
    """Test Agent.run_stream() with structured output (Pydantic model).

    Verifies that streaming structured output creates proper spans and
    that the result can be accessed via get_output() method.
    """
    assert not memory_logger.pop()

    class Product(BaseModel):
        name: str
        price: float

    agent = Agent(MODEL, output_type=Product, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=200))

    start = time.time()
    async with agent.run_stream("Create a product: wireless mouse for $29.99") as result:
        # For structured output, use get_output() instead of streaming text
        product = await result.get_output()
    end = time.time()

    # Verify structured output
    assert isinstance(product, Product)
    assert product.name
    assert product.price > 0

    # Check spans
    spans = memory_logger.pop()
    assert len(spans) >= 2, f"Expected at least 2 spans (agent_run_stream + chat), got {len(spans)}"
    assert not [s for s in spans if s["span_attributes"]["type"] == SpanTypeAttribute.TOOL]

    # Find agent_run_stream and chat spans
    agent_span = next((s for s in spans if "agent_run_stream" in s["span_attributes"]["name"]), None)
    chat_span = next((s for s in spans if "chat" in s["span_attributes"]["name"]), None)

    assert agent_span is not None, "agent_run_stream span not found"
    assert chat_span is not None, "chat span not found"

    # Check agent span
    assert agent_span["span_attributes"]["type"] == SpanTypeAttribute.TASK
    assert agent_span["metadata"]["model"] == "gpt-6-luna"
    _assert_metrics_are_valid(agent_span["metrics"], start, end)

    # Check chat span is nested
    assert chat_span["span_parents"] == [agent_span["span_id"]], "chat span should be nested under agent_run_stream"
    assert chat_span["metadata"]["model"] == "gpt-6-luna"
    _assert_metrics_are_valid(chat_span["metrics"], start, end)


@pytest.mark.asyncio
async def test_agent_stream_events_enter_error_cleans_up(memory_logger):
    from braintrust.integrations.pydantic_ai.tracing import _AgentStreamEventsWrapper, _tool_trace_state

    class FailingEventSource:
        async def __aenter__(self):
            raise RuntimeError("enter boom")

    assert not memory_logger.pop()

    with pytest.raises(RuntimeError, match="enter boom"):
        async with _AgentStreamEventsWrapper(FailingEventSource(), "agent_run_stream_events", {}, {}):
            pass

    assert _tool_trace_state.get() is None


@pytest.mark.asyncio
async def test_agent_stream_events_iteration_error_is_logged(memory_logger):
    from braintrust.integrations.pydantic_ai.tracing import _AgentStreamEventsWrapper

    class FailingEventStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise RuntimeError("iterate boom")

    assert not memory_logger.pop()

    async def consume_events():
        async for _event in _AgentStreamEventsWrapper(FailingEventStream(), "agent_run_stream_events", {}, {}):
            pass

    with pytest.raises(RuntimeError, match="iterate boom"):
        await consume_events()

    spans = memory_logger.pop()
    assert len(spans) == 1
    assert "iterate boom" in str(spans[0].get("error"))


def test_shape_message_and_response_pass_through_when_no_binary():
    # No binary content -> return the object unchanged so Braintrust's dataclass/Pydantic
    # serializer preserves every field (including new v2 fields like state, provider_name,
    # run_id, conversation_id, metadata, ...). Reshaping was dropping those.
    from types import SimpleNamespace

    from braintrust.integrations.pydantic_ai.tracing import _shape_message, _shape_model_response

    message = SimpleNamespace(
        kind="request",
        state="complete",
        instructions="Be concise.",
        parts=[SimpleNamespace(part_kind="system-prompt", content="Use the supplied context."), "hello"],
        new_pydantic_ai_field="preserve me",
    )
    assert _shape_message(message) is message

    response = SimpleNamespace(
        kind="response",
        state="complete",
        model_name="gpt-6-luna",
        provider_name="openai",
        parts=["done"],
    )
    assert _shape_model_response(response) is response


def test_conversation_messages_serialize_same_with_or_without_adapter_dump():
    """Raw Pydantic AI messages log the same structure as adapter-dumped messages."""
    from braintrust.bt_json import bt_safe_deep_copy
    from braintrust.integrations.pydantic_ai.tracing import _shape_messages
    from pydantic_ai.messages import (
        ModelMessagesTypeAdapter,
        ModelRequest,
        ModelResponse,
        SystemPromptPart,
        TextPart,
        ToolCallPart,
        UserPromptPart,
    )

    messages = [
        ModelRequest(
            instructions="Be concise.",
            parts=[
                SystemPromptPart(content="Use the supplied context."),
                UserPromptPart(content="Find the current weather."),
            ],
        ),
        ModelResponse(
            parts=[
                TextPart(content="I will check."),
                ToolCallPart(tool_name="weather", args={"city": "Toronto"}, tool_call_id="call_1"),
            ]
        ),
    ]

    raw_shape = bt_safe_deep_copy(_shape_messages(messages))
    dumped_shape = bt_safe_deep_copy(_shape_messages(ModelMessagesTypeAdapter.dump_python(messages)))

    # pydantic_ai >= 2.61 drops a zero ``usage.unmeasured_requests`` from adapter dumps via
    # ``Field(exclude_if=...)``; the raw dataclass serializer keeps it.
    for message in raw_shape:
        usage = message.get("usage")
        if isinstance(usage, dict) and usage.get("unmeasured_requests") == 0:
            del usage["unmeasured_requests"]

    assert raw_shape == dumped_shape

    def assert_same_key_sets(raw, dumped):
        if isinstance(raw, dict):
            assert isinstance(dumped, dict)
            assert raw.keys() == dumped.keys()
            for key in raw:
                assert_same_key_sets(raw[key], dumped[key])
        elif isinstance(raw, list):
            assert isinstance(dumped, list)
            assert len(raw) == len(dumped)
            for raw_item, dumped_item in zip(raw, dumped):
                assert_same_key_sets(raw_item, dumped_item)

    assert_same_key_sets(raw_shape, dumped_shape)


def test_v2_model_provider_inference():
    from braintrust.integrations.pydantic_ai.tracing import _extract_model_info_from_model_instance

    GoogleModel = type("GoogleModel", (), {})
    google_model = GoogleModel()
    google_model.model_name = "gemini-2.0-flash"

    GoogleCloud = type("GoogleCloud", (), {})
    google_cloud_model = GoogleCloud()
    google_cloud_model.model_name = "gemini-2.0-flash"

    XaiModel = type("XaiModel", (), {})
    xai_model = XaiModel()
    xai_model.model_name = "grok-2"

    assert _extract_model_info_from_model_instance(google_model) == ("gemini-2.0-flash", "google")
    assert _extract_model_info_from_model_instance(google_cloud_model) == ("gemini-2.0-flash", "google-cloud")
    assert _extract_model_info_from_model_instance(xai_model) == ("grok-2", "xai")


@pytest.mark.vcr(cassette_name="test_agent_run_async")
@pytest.mark.asyncio
async def test_wrapper_model_traces_failure_before_delegating(memory_logger, vcr_cassette):
    from pydantic_ai.concurrency import ConcurrencyLimiter
    from pydantic_ai.exceptions import ConcurrencyLimitExceeded
    from pydantic_ai.models.concurrency import ConcurrencyLimitedModel

    limiter = ConcurrencyLimiter(max_running=1, max_queued=0)
    agent = Agent(ConcurrencyLimitedModel(MODEL, limiter))
    request_count = (len(vcr_cassette.requests), vcr_cassette.play_count)
    await limiter.acquire("test")
    try:
        with pytest.raises(ConcurrencyLimitExceeded):
            await agent.run(TEST_PROMPT)
    finally:
        limiter.release()

    assert (len(vcr_cassette.requests), vcr_cassette.play_count) == request_count
    (model_span,) = [
        span for span in memory_logger.pop() if span["span_attributes"].get("type") == SpanTypeAttribute.LLM
    ]
    assert model_span["metadata"]["model"] == "gpt-6-luna"
    assert model_span["metadata"]["provider"] == "openai"
    assert model_span["error"]


def test_wrap_model_class_is_idempotent():
    from braintrust.integrations.pydantic_ai.patchers import ModelClassesPatcher, wrap_model_class

    class DummyModel:
        async def request(self, *args, **kwargs):
            return None

        def request_stream(self, *args, **kwargs):
            return iter(())

    with pytest.deprecated_call(match=r"wrap_model_class\(\) is deprecated"):
        wrap_model_class(DummyModel)
    first_request = DummyModel.__dict__["request"]
    first_request_stream = DummyModel.__dict__["request_stream"]

    assert ModelClassesPatcher.has_patch_marker(DummyModel) is True

    with pytest.deprecated_call(match=r"wrap_model_class\(\) is deprecated"):
        wrap_model_class(DummyModel)

    assert DummyModel.__dict__["request"] is first_request
    assert DummyModel.__dict__["request_stream"] is first_request_stream


def test_wrap_model_classes_is_deprecated(monkeypatch):
    from braintrust.integrations.pydantic_ai.patchers import wrap_model_classes

    monkeypatch.setattr(
        "braintrust.integrations.pydantic_ai.patchers.ModelClassesPatcher.applies", lambda *_args, **_kwargs: False
    )

    with pytest.deprecated_call(match=r"wrap_model_classes\(\) is deprecated"):
        assert wrap_model_classes() is False


def test_setup_pydantic_ai_is_idempotent_across_new_patch_points():
    import pydantic_ai._agent_graph as agent_graph_module
    import pydantic_ai.direct as direct_module
    from braintrust.integrations.pydantic_ai.integration import PydanticAIIntegration
    from pydantic_ai.agent.abstract import AbstractAgent

    run = AbstractAgent.__dict__["run"]
    prepare_model = direct_module.__dict__["_prepare_model"]
    tool_method_name = next(
        name
        for name in ("_execute_function_tool_call", "execute_tool_call", "_call_function_tool")
        if name in agent_graph_module.ToolManager.__dict__
    )
    tool_method = agent_graph_module.ToolManager.__dict__[tool_method_name]

    assert PydanticAIIntegration.setup() is True
    assert AbstractAgent.__dict__["run"] is run
    assert direct_module.__dict__["_prepare_model"] is prepare_model
    assert agent_graph_module.ToolManager.__dict__[tool_method_name] is tool_method


class TestAutoInstrumentPydanticAI:
    """Tests for auto_instrument() with Pydantic AI."""

    def test_auto_instrument_pydantic_ai(self):
        """Test auto_instrument patches Pydantic AI and creates spans."""
        verify_autoinstrument_script("test_auto_pydantic_ai.py")


@pytest.mark.vcr
def test_model_request_stream_sync_thread_context_propagation(memory_logger, direct):
    """Test that Braintrust context propagates into the background thread created by model_request_stream_sync.

    When using model_request_stream_sync, pydantic_ai creates a background thread to run the async
    stream producer. This test verifies that Braintrust context (current_span) is available inside
    that background thread, which is necessary for nested instrumentation (e.g., if wrap_openai is
    also used, the OpenAI spans should be children of the outer span).
    """
    from braintrust import current_span, start_span
    from pydantic_ai.messages import ModelRequest, UserPromptPart

    assert not memory_logger.pop()

    # We'll capture the span seen inside the background thread / portal task.
    captured_spans = []

    import pydantic_ai.direct as pydantic_direct

    original_class = pydantic_direct.StreamedResponseSync

    if not hasattr(original_class, "_async_producer"):
        # Pydantic AI 2.5+ moved sync streaming to SyncStreamBridge. Exercise the bridge with a tiny
        # async context manager so this remains a pure context propagation regression test.
        class CapturingAsyncContextManager:
            async def __aenter__(self):
                captured_spans.append(current_span())
                return object()

            async def __aexit__(self, exc_type, exc_val, exc_tb):
                return False

        with start_span(name="outer_span") as outer_span:
            with original_class(CapturingAsyncContextManager()):
                pass
    else:

        class InstrumentedStreamedResponseSync(original_class):
            def _async_producer(self):
                # Capture the current span at the start of the background thread
                captured_spans.append(current_span())
                return super()._async_producer()

        # Temporarily replace StreamedResponseSync
        pydantic_direct.StreamedResponseSync = InstrumentedStreamedResponseSync

        try:
            messages = [ModelRequest(parts=[UserPromptPart(content="Hello")])]

            with start_span(name="outer_span") as outer_span:
                with direct.model_request_stream_sync(
                    model=MODEL, messages=messages, model_settings=OPENAI_SETTINGS
                ) as stream:
                    # Consume the stream
                    for _ in stream:
                        pass
        finally:
            # Restore original class
            pydantic_direct.StreamedResponseSync = original_class

    # Verify we captured something
    assert len(captured_spans) == 1, f"Expected 1 captured span, got {len(captured_spans)}"
    thread_span = captured_spans[0]

    # The span seen in the background thread should be related to the outer span
    # Either it's the outer span itself, or it's a child span with the same root
    if hasattr(thread_span, "root_span_id") and thread_span.root_span_id:
        # If we have a real span, verify it shares the same trace root
        assert thread_span.root_span_id == outer_span.root_span_id, (
            f"Background thread span should share root with outer span. "
            f"Got thread root={thread_span.root_span_id}, outer root={outer_span.root_span_id}"
        )
    else:
        # If we got NOOP_SPAN (empty id), context didn't propagate - this is the bug we're testing for
        # After the fix, this branch should not be reached
        assert thread_span.id != "", (
            "Background thread received NOOP_SPAN - context did not propagate to the thread. "
            "This indicates the bug: sync streaming started background work without copying context."
        )


def test_start_producer_wrapper_exception_does_not_double_invoke_producer():
    """Regression test: producer exceptions must not trigger a second producer call."""
    from braintrust.integrations.pydantic_ai.tracing import _create_start_producer_wrapper

    class StreamLike:
        def __init__(self):
            self.call_count = 0

        def _async_producer(self):
            self.call_count += 1
            raise RuntimeError("boom")

    instance = StreamLike()
    original_async_producer = instance._async_producer
    wrapper = _create_start_producer_wrapper()

    def wrapped():
        return instance._async_producer()

    with pytest.raises(RuntimeError, match="boom"):
        wrapper(wrapped, instance, (), {})

    assert instance.call_count == 1


def _assert_conversation_input(spans, conversation, output, method):
    agent_spans = [span for span in spans if span["span_attributes"]["name"].startswith("agent_run")]
    assert any(span["span_attributes"]["name"] == f"agent_{method} [conversation-agent]" for span in agent_spans)
    for span in agent_spans:
        assert span["span_attributes"]["type"] == SpanTypeAttribute.TASK
        assert span["context"]["span_origin"]["instrumentation"]["name"] == "pydantic-ai-auto"
        assert span["input"]["user_prompt"] == "What is my name? Answer with just the name."
        captured = span["input"]
        assert "conversation" not in captured
        assert captured["conversation_id"] == conversation.conversation_id
        assert len(captured["message_history"]) == len(conversation.messages) == 2
        assert captured["message_history"][0]["parts"][0]["content"] == "My name is Ada. Reply with just my name."
        assert captured["message_history"][1]["parts"][0]["content"] == conversation.messages[1].parts[0].content

    assert "Ada" in output
    chat_span = next(span for span in spans if span["span_attributes"]["name"].startswith("chat "))
    assert chat_span["metadata"]["model"] == "gpt-6-luna"
    assert chat_span["metadata"]["provider"] == "openai"
    assert chat_span["metrics"]["prompt_tokens"] > 0
    assert chat_span["metrics"]["completion_tokens"] > 0
    span_by_id = {span["span_id"]: span for span in spans}
    assert all(_is_descendant(span_by_id, chat_span, span["span_id"]) for span in agent_spans)


@pytest.mark.skipif(not CONVERSATION_SUPPORTED, reason="conversation= requires pydantic-ai >= 2.55.0")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method",
    [
        pytest.param("run", marks=pytest.mark.vcr(cassette_name="test_agent_with_conversation")),
        pytest.param("run_stream", marks=pytest.mark.vcr(cassette_name="test_agent_with_conversation_stream")),
        pytest.param("run_stream_events", marks=pytest.mark.vcr(cassette_name="test_agent_with_conversation_stream")),
    ],
)
async def test_agent_with_conversation(memory_logger, method):
    """Conversation history is captured on every async agent wrapper span."""
    # Python 3.10 lint uses an older SDK; the version gate excludes it at runtime.
    # pylint: disable=unexpected-keyword-arg
    agent = Agent(MODEL, name="conversation-agent", model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=50))
    first_result = await agent.run("My name is Ada. Reply with just my name.")
    conversation = first_result.conversation
    memory_logger.pop()
    prompt = "What is my name? Answer with just the name."

    if method == "run":
        result = await agent.run(prompt, conversation=conversation)
        output = result.output
    elif method == "run_stream":
        async with agent.run_stream(prompt, conversation=conversation) as result:
            output = await result.get_output()
    else:
        async with agent.run_stream_events(prompt, conversation=conversation) as events:
            async for event in events:
                pass
        output = events.result.output

    _assert_conversation_input(memory_logger.pop(), conversation, output, method)


@pytest.mark.skipif(not CONVERSATION_SUPPORTED, reason="conversation= requires pydantic-ai >= 2.55.0")
@pytest.mark.parametrize(
    "method",
    [
        pytest.param("run_sync", marks=pytest.mark.vcr(cassette_name="test_agent_with_conversation")),
        pytest.param("run_stream_sync", marks=pytest.mark.vcr(cassette_name="test_agent_with_conversation_stream")),
    ],
)
def test_agent_with_conversation_sync(memory_logger, method):
    """Conversation history is captured on every sync agent wrapper span."""
    # Python 3.10 lint uses an older SDK; the version gate excludes it at runtime.
    # pylint: disable=unexpected-keyword-arg
    agent = Agent(MODEL, name="conversation-agent", model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=50))
    first_result = agent.run_sync("My name is Ada. Reply with just my name.")
    conversation = first_result.conversation
    memory_logger.pop()
    prompt = "What is my name? Answer with just the name."

    if method == "run_sync":
        result = agent.run_sync(prompt, conversation=conversation)
        output = result.output
    else:
        result = agent.run_stream_sync(prompt, conversation=conversation)
        output = "".join(result.stream_text(delta=True))

    _assert_conversation_input(memory_logger.pop(), conversation, output, method)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_agent_with_prefill(memory_logger):
    """Test Agent with a partial assistant response in message_history.

    The 'prefill' pattern puts an incomplete assistant message at the end of the
    history so the model continues from that point.
    """
    from pydantic_ai.messages import ModelResponse, TextPart

    assert not memory_logger.pop()

    agent = Agent(MODEL, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=200))

    prefill_history = [
        ModelRequest(parts=[UserPromptPart(content="Write a haiku about coding.")]),
        ModelResponse(parts=[TextPart(content="Here is a haiku:")]),
    ]

    start = time.time()
    result = await agent.run("Write a haiku about coding.", message_history=prefill_history)
    end = time.time()

    assert result.output

    spans = memory_logger.pop()
    assert len(spans) >= 2

    agent_span = _find_agent_span(spans)
    assert agent_span is not None, "agent_run span not found"
    assert agent_span["metadata"]["model"] == "gpt-6-luna"

    # The prefill history (including the partial assistant TextPart) must appear
    # in the span input so that the trace is complete and auditable.
    assert "message_history" in str(agent_span["input"])
    assert "Here is a haiku" in str(agent_span["input"])
    assert agent_span["output"]

    _assert_metrics_are_valid(agent_span["metrics"], start, end)


@pytest.mark.vcr(cassette_name="test_model_fallback_traces_each_attempt")
@pytest.mark.asyncio
@pytest.mark.parametrize("candidate_kind", ["instance", "string"])
async def test_model_fallback_traces_each_attempt(memory_logger, candidate_kind):
    """A failed provider request and the model that answers each get their own span."""
    try:
        from pydantic_ai.capabilities import ModelFallback
    except ImportError:
        pytest.skip("ModelFallback is unavailable in this Pydantic AI version")
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel

    fallback = "openai-responses:gpt-6-luna" if candidate_kind == "string" else OpenAIResponsesModel("gpt-6-luna")
    agent = Agent(
        OpenAIChatModel("braintrust-nonexistent-model-for-fallback-test"),
        capabilities=[ModelFallback(fallback, sticky=True)],
        model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=50),
    )
    result = await agent.run(TEST_PROMPT)
    assert "4" in result.output

    spans = memory_logger.pop()
    agent_span = _find_agent_span(spans)
    model_spans = [span for span in spans if span["span_attributes"].get("type") == SpanTypeAttribute.LLM]
    assert agent_span is not None
    assert len(model_spans) == 2
    failed = next(
        span
        for span in model_spans
        if span["metadata"].get("model") == "braintrust-nonexistent-model-for-fallback-test"
    )
    answered = next(span for span in model_spans if span["metadata"].get("model") == "gpt-6-luna")
    assert failed.get("error")
    assert not answered.get("error")
    assert agent_span["metadata"]["model"] == "gpt-6-luna"
    assert agent_span["metadata"]["provider"] == "openai"
    for span in model_spans:
        assert span["metadata"]["provider"] == "openai"
        assert span["span_parents"] == [agent_span["span_id"]]
        assert span["context"]["span_origin"]["instrumentation"]["name"] == "pydantic-ai-auto"

    continued = await agent.run("What is 3+3? Answer with just the number.", message_history=result.all_messages())
    assert "6" in continued.output
    spans = memory_logger.pop()
    agent_span = _find_agent_span(spans)
    model_spans = [span for span in spans if span["span_attributes"].get("type") == SpanTypeAttribute.LLM]
    assert len(model_spans) == 1
    assert model_spans[0]["metadata"]["model"] == "gpt-6-luna"
    assert agent_span["metadata"]["model"] == "gpt-6-luna"
    assert agent_span["metadata"]["provider"] == "openai"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_model_fallback_stream_closes_failed_attempt(memory_logger):
    try:
        from pydantic_ai.capabilities import ModelFallback
    except ImportError:
        pytest.skip("ModelFallback is unavailable in this Pydantic AI version")
    from pydantic_ai.models.openai import OpenAIChatModel, OpenAIResponsesModel

    agent = Agent(
        OpenAIChatModel("braintrust-nonexistent-model-for-fallback-test"),
        capabilities=[ModelFallback(OpenAIResponsesModel("gpt-6-luna"))],
        model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=50),
    )
    async with agent.run_stream(TEST_PROMPT) as result:
        output = await result.get_output()
    assert "4" in output

    spans = memory_logger.pop()
    agent_span = _find_agent_span(spans)
    model_spans = [span for span in spans if span["span_attributes"].get("type") == SpanTypeAttribute.LLM]
    assert agent_span is not None
    assert len(model_spans) == 2
    failed = next(
        span
        for span in model_spans
        if span["metadata"].get("model") == "braintrust-nonexistent-model-for-fallback-test"
    )
    answered = next(span for span in model_spans if span["metadata"].get("model") == "gpt-6-luna")
    assert failed.get("error")
    assert failed["metrics"].get("end") is not None
    assert not answered.get("error")
    assert answered["metrics"].get("end") is not None
    assert failed["span_parents"] == answered["span_parents"] == [agent_span["span_id"]]


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_agent_with_error_handling(memory_logger):
    """Test Agent propagates API errors for invalid binary content.

    Sends corrupted image bytes; the API returns a 400 error.  The exception must
    propagate to the caller rather than being silently swallowed.
    """
    from pydantic_ai.models.function import BinaryContent

    assert not memory_logger.pop()

    agent = Agent(MODEL, model_settings=ModelSettings(**OPENAI_SETTINGS, max_tokens=100))

    corrupted_data = b"INVALID_PNG_DATA_NOT_A_REAL_IMAGE"

    with pytest.raises(Exception):
        await agent.run(
            [
                BinaryContent(data=corrupted_data, media_type="image/png"),
                "What's in this image?",
            ]
        )
