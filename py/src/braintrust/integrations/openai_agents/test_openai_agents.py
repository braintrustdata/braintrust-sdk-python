import asyncio

import braintrust
import pytest
from braintrust import logger
from braintrust.integrations.openai_agents import BraintrustTracingProcessor, OpenAIAgentsIntegration
from braintrust.integrations.test_utils import verify_autoinstrument_script
from braintrust.span_types import SpanTypeAttribute
from braintrust.test_helpers import find_spans_by_type, init_test_logger


PROJECT_NAME = "test-project-openai-agents-tracing"
TEST_MODEL = "gpt-6-luna"
TEST_PROMPT = "What is 2+2? Just the number."
TEST_AGENT_INSTRUCTIONS = "You are a helpful assistant. Be very concise."

# Expected metadata allowlists. Kept independent of the integration's own
# constants so a newly emitted field fails the tests until it is reviewed.
RESPONSE_METADATA_ALLOWLIST = {
    "id",
    "object",
    "created_at",
    "status",
    "incomplete_details",
    "background",
    "model",
    "instructions",
    "temperature",
    "top_p",
    "max_output_tokens",
    "frequency_penalty",
    "presence_penalty",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "max_tool_calls",
    "reasoning",
    "text",
    "truncation",
    "store",
    "previous_response_id",
    "conversation",
    "tool_usage",
    "served_service_tier",
}
GENERATION_METADATA_ALLOWLIST = {
    "model",
    "tools",
    "temperature",
    "top_p",
    "max_tokens",
    "frequency_penalty",
    "presence_penalty",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning",
    "verbosity",
    "truncation",
    "requested_service_tier",
}


@pytest.fixture
def memory_logger():
    init_test_logger(PROJECT_NAME)
    with logger._internal_with_memory_background_logger() as bgl:
        yield bgl


@pytest.fixture(autouse=True)
def isolate_openai_agents_tracing(monkeypatch):
    pytest.importorskip("agents", reason="agents package not available")

    import agents
    from agents.models import openai_provider

    # OpenAIProvider shares one process-wide HTTP client. Each async test runs
    # on its own event loop, so a pooled connection opened by an earlier test
    # fails with "Event loop is closed" when recording. Start each test fresh.
    if hasattr(openai_provider, "_http_client"):
        monkeypatch.setattr(openai_provider, "_http_client", None)

    provider = agents.tracing.get_trace_provider()
    processors = tuple(getattr(getattr(provider, "_multi_processor", None), "_processors", ()))
    manual_disabled = getattr(provider, "_manual_disabled", None)

    yield

    provider.set_processors(list(processors))
    provider._manual_disabled = manual_disabled
    if hasattr(provider, "_refresh_disabled_flag"):
        provider._refresh_disabled_flag()


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_agents_integration_setup_creates_spans(memory_logger, monkeypatch):
    import agents
    from agents import Agent
    from agents.run import AgentRunner
    from braintrust.integrations.openai_agents import tracing

    assert not memory_logger.pop()

    assert OpenAIAgentsIntegration.setup() is True
    assert agents.tracing.get_trace_provider()._disabled is False

    response_metadata = []
    response_log_data = tracing.BraintrustTracingProcessor._response_log_data

    def capture_response_metadata(self, span):
        response = span.span_data.response
        if response is not None:
            response.metadata["user"] = "preserve-me"
            response_metadata.append((response.metadata, dict(response.metadata or {})))
        return response_log_data(self, span)

    monkeypatch.setattr(tracing.BraintrustTracingProcessor, "_response_log_data", capture_response_metadata)

    agent = Agent(name="test-agent", model=TEST_MODEL, instructions=TEST_AGENT_INSTRUCTIONS)
    result = await AgentRunner().run(agent, TEST_PROMPT)

    assert result is not None
    assert hasattr(result, "final_output") or hasattr(result, "output")

    spans = memory_logger.pop()
    assert len(spans) >= 2

    root_spans = [
        span
        for span in spans
        if span.get("span_attributes", {}).get("name") == "Agent workflow" and not span.get("span_parents")
    ]
    assert len(root_spans) == 1
    assert TEST_PROMPT in str(root_spans[0].get("input"))
    assert root_spans[0].get("output") is not None

    llm_spans = [span for span in spans if span.get("span_attributes", {}).get("type") == "llm"]
    assert llm_spans
    llm_metrics = [span.get("metrics", {}) for span in llm_spans]
    assert any(metrics.get("prompt_tokens") is not None for metrics in llm_metrics)
    assert any(metrics.get("completion_tokens") is not None for metrics in llm_metrics)
    assert any(metrics.get("tokens") is not None for metrics in llm_metrics)
    assert any(metrics.get("prompt_cached_tokens") == 0 for metrics in llm_metrics)
    assert any(metrics.get("prompt_cache_creation_tokens") == 0 for metrics in llm_metrics)
    assert all("prompt_cache_write_tokens" not in metrics for metrics in llm_metrics)
    assert any(metrics.get("completion_reasoning_tokens") == 0 for metrics in llm_metrics)

    assert response_metadata
    for metadata, original_metadata in response_metadata:
        assert metadata == original_metadata

    response_spans = [span for span in llm_spans if span.get("span_attributes", {}).get("name") == "Response"]
    assert response_spans
    for span in response_spans:
        metadata = span["metadata"]
        # Only individually allowlisted Response fields reach span metadata.
        assert set(metadata) <= RESPONSE_METADATA_ALLOWLIST, set(metadata) - RESPONSE_METADATA_ALLOWLIST
        assert metadata["model"] == TEST_MODEL
        assert metadata["instructions"] == TEST_AGENT_INSTRUCTIONS
        assert metadata["temperature"] == 1.0
        assert metadata["top_p"] == 0.98
        assert metadata["tool_choice"] == "auto"
        assert metadata["parallel_tool_calls"] is True
        assert metadata["status"] == "completed"
        assert metadata["id"].startswith("resp_")
        # No tier was requested; the Responses API reports the tier that served the call.
        assert metadata["served_service_tier"] == "default"
        assert all(value is not None for value in metadata.values())

    # v0.14.0+ produces TaskSpanData and TurnSpanData wrapping agent runs. The
    # tracing processor must give them proper names, metadata, and usage
    # metrics rather than returning "Unknown" / empty dicts.
    if not hasattr(agents.tracing, "TaskSpanData") or not hasattr(agents.tracing, "TurnSpanData"):
        return

    assert len(spans) >= 3  # root + task + turn + agent + response at minimum

    # There should be no spans named "Unknown".
    unknown_spans = [s for s in spans if s.get("span_attributes", {}).get("name") == "Unknown"]
    assert unknown_spans == [], f"Found Unknown spans: {unknown_spans}"

    # Find TaskSpanData-derived span (name should be the workflow name, not "Unknown").
    task_spans = [
        s
        for s in spans
        if s.get("span_attributes", {}).get("name") == "Agent workflow"
        and s.get("span_parents")  # child of the root trace span, not the root itself
    ]
    assert task_spans, "Expected a task span child of the root trace"
    task_span = task_spans[0]
    assert task_span.get("span_attributes", {}).get("type") == "task"

    # Find TurnSpanData-derived span.
    turn_spans = [s for s in spans if "Turn" in (s.get("span_attributes", {}).get("name") or "")]
    assert turn_spans, "Expected at least one turn span"
    turn_span = turn_spans[0]
    assert turn_span.get("span_attributes", {}).get("type") == "task"
    # Turn span should have turn number and agent_name in metadata.
    assert turn_span.get("metadata", {}).get("turn") is not None
    assert turn_span.get("metadata", {}).get("agent_name") is not None


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_braintrust_tracing_processor_current_span_detection(memory_logger):
    import agents
    from agents import Agent
    from agents.run import AgentRunner

    assert not memory_logger.pop()

    @braintrust.traced(name="parent_span_test")
    async def test_function(instructions: str):
        detected_parent = braintrust.current_span()
        assert detected_parent is not None
        assert detected_parent != braintrust.logger.NOOP_SPAN

        processor = BraintrustTracingProcessor()

        agents.set_tracing_disabled(False)
        agents.add_trace_processor(processor)

        try:
            agent = Agent(name="test-agent", model=TEST_MODEL, instructions=TEST_AGENT_INSTRUCTIONS)
            runner = AgentRunner()
            result = await runner.run(agent, instructions)
            assert result is not None
            assert hasattr(result, "final_output") or hasattr(result, "output")
            return result
        finally:
            processor.shutdown()

    result = await test_function(TEST_PROMPT)
    assert result is not None

    spans = memory_logger.pop()
    assert len(spans) >= 2

    parent_span = None
    child_spans = []
    for span in spans:
        if span.get("span_attributes", {}).get("name") == "parent_span_test":
            parent_span = span
        elif span.get("span_attributes", {}).get("name") == "Agent workflow":
            child_spans.append(span)

    assert parent_span is not None
    assert child_spans

    child_span = child_spans[0]
    child_span_parents = child_span.get("span_parents", [])
    parent_span_id = parent_span.get("span_id")

    assert parent_span_id is not None
    assert isinstance(child_span_parents, list) and child_span_parents
    assert parent_span_id in child_span_parents
    assert child_span.get("root_span_id") == parent_span.get("root_span_id")
    assert parent_span.get("input") is not None
    assert parent_span.get("output") is not None

    all_child_spans = [s for s in spans if parent_span_id in (s.get("span_parents") or [])]
    assert all_child_spans
    span_types = [s.get("span_attributes", {}).get("type") for s in all_child_spans]
    assert "llm" in span_types or "task" in span_types


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_braintrust_tracing_processor_concurrency_bug(memory_logger):
    import agents
    from agents import Agent
    from agents.run import AgentRunner

    assert not memory_logger.pop()

    processor = BraintrustTracingProcessor()
    agents.set_tracing_disabled(False)
    agents.add_trace_processor(processor)

    try:
        agent_a = Agent(
            name="agent-a",
            model=TEST_MODEL,
            instructions="You are agent A. Just respond with 'A' and nothing else.",
        )
        agent_b = Agent(
            name="agent-b",
            model=TEST_MODEL,
            instructions="You are agent B. Just respond with 'B' and nothing else.",
        )
        runner = AgentRunner()

        async def run_agent_a():
            result = await runner.run(agent_a, "What's your name?")
            await asyncio.sleep(0.1)
            return result

        async def run_agent_b():
            return await runner.run(agent_b, "Who are you?")

        result_a, result_b = await asyncio.gather(run_agent_a(), run_agent_b())
        assert result_a is not None
        assert result_b is not None
    finally:
        processor.shutdown()

    spans = memory_logger.pop()
    assert len(spans) >= 2

    trace_spans = [
        span
        for span in spans
        if span.get("span_attributes", {}).get("name", "") == "Agent workflow" and not span.get("span_parents")
    ]
    assert len(trace_spans) == 2

    agent_a_trace = None
    agent_b_trace = None
    for trace in trace_spans:
        input_str = str(trace.get("input", ""))
        if "What's your name?" in input_str:
            agent_a_trace = trace
        elif "Who are you?" in input_str:
            agent_b_trace = trace

    assert agent_a_trace is not None
    assert agent_b_trace is not None
    assert agent_a_trace.get("input") is not None
    assert agent_a_trace.get("output") is not None
    assert agent_b_trace.get("input") is not None
    assert agent_b_trace.get("output") is not None
    assert agent_a_trace.get("input") != agent_b_trace.get("input")
    if agent_a_trace.get("output") and agent_b_trace.get("output"):
        assert agent_a_trace.get("output") != agent_b_trace.get("output")


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_agents_chat_completions_requested_service_tier(memory_logger):
    import agents
    from agents import Agent, ModelSettings, OpenAIChatCompletionsModel, function_tool
    from agents.run import AgentRunner
    from openai import AsyncOpenAI
    from openai.types.shared import Reasoning

    agents.set_tracing_disabled(False)
    agents.set_trace_processors([BraintrustTracingProcessor()])

    @function_tool
    def double(value: int) -> int:
        """Double an integer."""
        return 2 * value

    traces_tools = hasattr(agents.tracing.GenerationSpanData, "tools")

    agent = Agent(
        name="test-agent",
        model=OpenAIChatCompletionsModel(model=TEST_MODEL, openai_client=AsyncOpenAI()),
        instructions=TEST_AGENT_INSTRUCTIONS,
        tools=[double] if traces_tools else [],
        model_settings=ModelSettings(
            reasoning=Reasoning(effort="none"),
            extra_args={"service_tier": "auto"},
            tool_choice="none" if traces_tools else None,
        ),
    )
    result = await AgentRunner().run(agent, TEST_PROMPT)
    assert result.final_output

    spans = memory_logger.pop()
    generation_spans = [s for s in spans if s.get("span_attributes", {}).get("name") == "Generation"]
    assert len(generation_spans) == 1
    metadata = generation_spans[0]["metadata"]
    # The traced ModelSettings dump is not copied; allowlisted settings are selected individually.
    assert set(metadata) <= GENERATION_METADATA_ALLOWLIST, set(metadata) - GENERATION_METADATA_ALLOWLIST
    assert metadata["model"] == TEST_MODEL
    assert metadata["reasoning"]["effort"] == "none"
    assert all(value is not None for value in metadata.values())
    if traces_tools:
        assert metadata["tool_choice"] == "none"
        (tool,) = metadata["tools"]
        assert tool["type"] == "function"
        assert tool["function"]["name"] == "double"
        parameters = tool["function"]["parameters"]
        assert parameters["properties"]["value"]["type"] == "integer"
        assert parameters["required"] == ["value"]
    else:
        assert "tools" not in metadata
        assert "tool_choice" not in metadata
    metrics = generation_spans[0]["metrics"]
    if traces_tools:
        assert metrics["prompt_cache_creation_tokens"] == 0
    assert "prompt_cache_write_tokens" not in metrics
    # Generation spans carry no response tier, so only the requested tier can be recorded.
    assert "served_service_tier" not in metadata
    # openai-agents >= 0.14 traces ``ModelSettings.to_traceable_dict()``, which omits
    # ``extra_args``, so the requested tier is unavailable there.
    if not hasattr(agents.ModelSettings, "to_traceable_dict"):
        assert metadata["requested_service_tier"] == "auto"
    else:
        assert "requested_service_tier" not in metadata


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_agents_incomplete_response_usage(memory_logger):
    import agents
    from agents import Agent, ModelSettings
    from agents.exceptions import ModelBehaviorError
    from agents.run import AgentRunner
    from openai.types.shared import Reasoning

    if not hasattr(agents.tracing.ResponseSpanData, "usage"):
        pytest.skip("This OpenAI Agents version does not trace usage for incomplete responses")

    agents.set_tracing_disabled(False)
    agents.set_trace_processors([BraintrustTracingProcessor()])
    agent = Agent(
        name="test-agent",
        model=TEST_MODEL,
        model_settings=ModelSettings(max_tokens=16, reasoning=Reasoning(effort="low")),
    )
    result = AgentRunner().run_streamed(agent, "Write a long essay about the history of mathematics.")

    incomplete_response = None
    with pytest.raises(ModelBehaviorError, match="max_output_tokens"):
        async for event in result.stream_events():
            if event.type == "raw_response_event" and event.data.type == "response.incomplete":
                incomplete_response = event.data.response

    assert incomplete_response is not None
    usage = incomplete_response.usage
    assert usage is not None
    (response_span,) = [span for span in memory_logger.pop() if span["span_attributes"]["name"] == "Response"]
    assert response_span["error"]
    assert response_span.get("output") is None
    metadata = response_span.get("metadata", {})
    assert metadata.get("model") == incomplete_response.model
    assert metadata["served_service_tier"] == incomplete_response.service_tier
    metrics = response_span["metrics"]
    assert metrics["prompt_tokens"] == usage.input_tokens
    assert metrics["completion_tokens"] == usage.output_tokens
    assert metrics["tokens"] == usage.total_tokens
    assert metrics["prompt_cached_tokens"] == usage.input_tokens_details.cached_tokens
    assert metrics["prompt_cache_creation_tokens"] == usage.input_tokens_details.cache_write_tokens
    assert "prompt_cache_write_tokens" not in metrics
    assert metrics["completion_reasoning_tokens"] == usage.output_tokens_details.reasoning_tokens


def test_trace_span_nesting(memory_logger):
    """A trace nests under the current Braintrust span, is current while open, and keeps its metadata."""
    import agents
    from agents.tracing import trace

    agents.set_tracing_disabled(False)
    agents.set_trace_processors([BraintrustTracingProcessor()])

    with braintrust.start_span(name="parent-span") as parent_span:
        with trace("user-workflow", metadata={"conversation_id": "conv-123", "application_state": "internal"}):
            assert braintrust.current_span() != parent_span
        assert braintrust.current_span() == parent_span

    spans = {span["span_attributes"]["name"]: span for span in memory_logger.pop()}
    trace_span = spans["user-workflow"]
    assert trace_span["span_parents"] == [spans["parent-span"]["span_id"]]
    assert trace_span["context"]["span_origin"]["instrumentation"]["name"] == "openai-agents-auto"
    assert trace_span["metadata"]["conversation_id"] == "conv-123"
    assert "application_state" not in trace_span["metadata"]


def test_user_supplied_span_data(memory_logger):
    """Custom span data is user-authored and passes through; metadata slots on
    agent/task/turn spans are not copied into span metadata."""
    import agents
    from agents.tracing import agent_span, custom_span, trace

    agents.set_tracing_disabled(False)
    agents.set_trace_processors([BraintrustTracingProcessor()])

    # AgentSpanData gained a metadata slot, and task/turn spans were added, in openai-agents 0.14.0.
    has_span_metadata = hasattr(agents.tracing, "TaskSpanData")

    with trace("user-workflow"):
        with custom_span(
            "custom-step", data={"input": "question", "output": "answer", "metadata": {"step": "lookup"}}
        ):
            pass
        with agent_span("test-agent", tools=["double"]) as span:
            if has_span_metadata:
                span.span_data.metadata = {"tenant": "acme"}
        if has_span_metadata:
            from agents.tracing import task_span, turn_span

            with task_span("task-step") as span:
                span.span_data.metadata = {"tenant": "acme"}
            with turn_span(1, "test-agent") as span:
                span.span_data.metadata = {"tenant": "acme"}

    spans = {span["span_attributes"]["name"]: span for span in memory_logger.pop()}
    custom = spans["custom-step"]
    assert custom["input"] == "question"
    assert custom["output"] == "answer"
    assert custom["metadata"] == {"step": "lookup"}
    assert set(spans["test-agent"]["metadata"]) == {"tools", "handoffs", "output_type"}
    if has_span_metadata:
        assert "tenant" not in (spans["task-step"].get("metadata") or {})
        assert spans["Turn 1 (test-agent)"]["metadata"] == {"turn": 1, "agent_name": "test-agent"}


def test_voice_span_model_config_allowlist(memory_logger):
    """Transcription/speech spans keep allowlisted voice settings, not the whole model_config."""
    import agents
    from agents.tracing import speech_span, trace, transcription_span

    agents.set_tracing_disabled(False)
    agents.set_trace_processors([BraintrustTracingProcessor()])

    with trace("voice-workflow"):
        with transcription_span(
            model="gpt-4o-transcribe",
            input="<audio>",
            output="hello",
            model_config={
                "temperature": 0.2,
                "language": "en",
                "prompt": "Customer support call for account 1234",
                "keywords": ["account"],
                "turn_detection": {"type": "server_vad"},
            },
        ):
            pass
        with speech_span(
            model="gpt-4o-mini-tts",
            input="hello",
            output="<audio>",
            model_config={"voice": "ash", "speed": 1.0, "instructions": "Speak like a pirate."},
        ):
            pass

    spans = {span["span_attributes"]["name"]: span for span in memory_logger.pop()}
    assert spans["Transcription"]["metadata"] == {"model": "gpt-4o-transcribe", "temperature": 0.2, "language": "en"}
    assert spans["Speech"]["metadata"] == {"model": "gpt-4o-mini-tts", "voice": "ash", "speed": 1.0}


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_openai_agents_function_tool_call_id(memory_logger):
    import agents
    from agents import Agent, ModelSettings, function_tool
    from agents.items import ToolCallItem
    from agents.run import AgentRunner

    agents.set_tracing_disabled(False)
    agents.set_trace_processors([BraintrustTracingProcessor()])

    @function_tool
    def double(value: int) -> int:
        """Double an integer."""
        return 2 * value

    agent = Agent(
        name="test-agent",
        model=TEST_MODEL,
        instructions="Use the double tool to answer.",
        tools=[double],
        tool_use_behavior="stop_on_first_tool",
        model_settings=ModelSettings(tool_choice="required"),
    )
    result = await AgentRunner().run(agent, "What is 21 doubled?")
    assert result.final_output == "42"

    (tool_call,) = [item for item in result.new_items if isinstance(item, ToolCallItem)]
    call_id = tool_call.raw_item.call_id
    assert call_id

    (function_span,) = find_spans_by_type(memory_logger.pop(), SpanTypeAttribute.TOOL)
    assert function_span["span_attributes"]["name"] == "double"
    # openai-agents >= 0.27 passes the tool call ID through an opt-in processor hook.
    if hasattr(agents.tracing.TracingProcessor, "on_function_tool_call_id"):
        assert function_span["metadata"]["tool_call_id"] == call_id
    else:
        assert "tool_call_id" not in (function_span.get("metadata") or {})


class TestAutoInstrumentOpenAIAgents:
    """Tests for auto_instrument() with the OpenAI Agents SDK."""

    def test_auto_instrument_openai_agents(self):
        verify_autoinstrument_script("test_auto_openai_agents.py")
