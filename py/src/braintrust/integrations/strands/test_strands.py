# pylint: disable=import-error

import asyncio
from io import BytesIO
from pathlib import Path

import pytest
from braintrust import Attachment, auto_instrument, logger
from braintrust._instrumentation import _provider_span_scopes
from braintrust.integrations.strands import StrandsIntegration
from braintrust.integrations.test_utils import autoinstrument_test_context, run_in_subprocess
from braintrust.span_types import SpanTypeAttribute
from braintrust.test_helpers import find_spans_by_type, init_test_logger


TEST_MODEL = "gpt-6-luna"
MODEL_OPTIONS = {"reasoning_effort": "none"}
DECISION_MODEL = "gpt-6.1-terra"

PROJECT_NAME = "test-project-strands-py-tracing"


@pytest.fixture
def memory_logger():
    init_test_logger(PROJECT_NAME)
    with logger._internal_with_memory_background_logger() as bgl:
        yield bgl
    logger._state.reset_parent_state()


async def _assert_openai_agent_trace(memory_logger, *, provider_instrumented, model_not_found):
    from openai import NotFoundError
    from strands import Agent
    from strands.models.openai import OpenAIModel

    model_id = "non-existent-model" if model_not_found else TEST_MODEL
    model = OpenAIModel(
        model_id=model_id,
        params={
            "temperature": 0,
            **MODEL_OPTIONS,
            "max_completion_tokens": 16,
        },
    )
    agent = Agent(model=model, name="bt-test-agent", system_prompt="Answer with one short sentence.")

    if model_not_found:
        with pytest.raises(NotFoundError, match=model_id) as error:
            await agent.invoke_async("What is 2 + 2?")
        assert error.value.code == "model_not_found"
    else:
        result = await agent.invoke_async("What is 2 + 2?")
        assert result.message["role"] == "assistant"

    spans = memory_logger.pop()
    assert len(spans) == 2, [span["span_attributes"]["name"] for span in spans]
    (agent_span,) = find_spans_by_type(spans, SpanTypeAttribute.TASK)
    assert agent_span["span_attributes"]["name"] == "bt-test-agent.invoke"
    assert agent_span["context"]["span_origin"]["instrumentation"]["name"] == "strands-auto"
    assert "end" in agent_span["metrics"]
    (llm_span,) = find_spans_by_type(spans, SpanTypeAttribute.LLM)
    assert llm_span["span_parents"] == [agent_span["span_id"]]
    assert llm_span["metrics"]["end"] >= llm_span["metrics"]["start"]
    assert llm_span["metadata"]["model"] == model_id
    instrumentation = "openai-auto" if provider_instrumented else "strands-auto"
    assert llm_span["context"]["span_origin"]["instrumentation"]["name"] == instrumentation
    assert not _provider_span_scopes

    if model_not_found:
        assert model_id in llm_span["error"]
        return

    assert agent_span["output"]["message"]["role"] == "assistant"
    if provider_instrumented:
        assert llm_span["metrics"]["prompt_tokens"] > 0
    else:
        assert llm_span["input"]["messages"][0]["role"] == "user"
        assert llm_span["span_attributes"]["name"] == f"{TEST_MODEL}.chat"
        assert llm_span["metadata"]["stop_reason"] == "end_turn"
        assert llm_span["metadata"]["strands_usage"]["input_tokens"] > 0
        assert llm_span["metadata"]["strands_usage"]["output_tokens"] > 0
        assert not {"prompt_tokens", "completion_tokens", "tokens"} & llm_span["metrics"].keys()


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_strands_openai_agent_traces_native_otel_lifecycle(memory_logger):
    assert StrandsIntegration.setup()
    # A repeated setup() must not double-patch: the span counts below would duplicate.
    assert StrandsIntegration.setup()
    await _assert_openai_agent_trace(memory_logger, provider_instrumented=False, model_not_found=False)


def _replay_openai_agent_trace(*, provider_instrumented, model_not_found):
    if provider_instrumented:
        instrumentation = auto_instrument()
        assert instrumentation["strands"] and instrumentation["openai"]
    else:
        assert StrandsIntegration.setup()

    cassette = "test_strands_openai_agent_traces_native_otel_lifecycle"
    cassette_dir = None
    if model_not_found:
        # Reuse OpenAI's recorded 404 from the Chat Completions endpoint.
        cassette = "test_openai_client_error[async]"
        cassette_dir = Path(__file__).parent.parent / "openai" / "cassettes" / "latest"
    with autoinstrument_test_context(
        cassette, integration="strands", cassettes_dir=cassette_dir, vcr_config={"record_mode": "none"}
    ) as memory_logger:
        asyncio.run(
            _assert_openai_agent_trace(
                memory_logger, provider_instrumented=provider_instrumented, model_not_found=model_not_found
            )
        )


@pytest.mark.parametrize(
    "provider_instrumented,model_not_found",
    [(True, False), (False, True), (True, True)],
    ids=["auto-success", "strands-only-error", "auto-error"],
)
def test_strands_model_span_in_subprocess(provider_instrumented, model_not_found):
    result = run_in_subprocess(f"""
        from braintrust.integrations.strands.test_strands import _replay_openai_agent_trace

        _replay_openai_agent_trace(provider_instrumented={provider_instrumented!r}, model_not_found={model_not_found!r})
        """)
    assert result.returncode == 0, result.stderr


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_strands_decision_models_in_tool_trace_decision_spans(memory_logger):
    decisions = pytest.importorskip("strands.decisions", reason="DecisionModel requires strands-agents >= 1.63.0")
    if not hasattr(decisions, "TypeSafeDecisionModel"):
        pytest.skip("TypeSafeDecisionModel requires strands-agents >= 1.64.0")
    from strands import Agent, tool
    from strands.models.openai import OpenAIModel

    assert StrandsIntegration.setup()

    questions = {
        "department": {"question": "Which team should handle this?", "choices": ["billing", "support"]},
        "urgent": {"question": "Is this urgent?", "choices": "boolean"},
    }
    llm_decision_model = decisions.LLMDecisionModel(model=OpenAIModel(model_id=DECISION_MODEL, params=MODEL_OPTIONS))
    typesafe_decision_model = decisions.TypeSafeDecisionModel()

    @tool
    async def route_ticket(ticket: str) -> str:
        """Route a customer support ticket to the right team.

        Args:
            ticket: The customer's message.
        """
        llm_result = await llm_decision_model.ask(ticket, questions)
        typesafe_result = await typesafe_decision_model.ask(ticket, questions)
        return f"llm={llm_result.answers} typesafe={typesafe_result.answers}"

    agent = Agent(
        model=OpenAIModel(model_id=TEST_MODEL, params=MODEL_OPTIONS),
        tools=[route_ticket],
        system_prompt="Always call route_ticket exactly once with the user's message, then report its result.",
    )

    await agent.invoke_async("I was charged twice for my subscription this month, please refund one charge.")

    spans = memory_logger.pop()
    names = [span["span_attributes"]["name"] for span in spans]
    tool_spans = [
        span
        for span in find_spans_by_type(spans, SpanTypeAttribute.TOOL)
        if span["span_attributes"]["name"] == "route_ticket.execute"
    ]
    assert len(tool_spans) == 1, names
    tool_span = tool_spans[0]
    (agent_span,) = find_spans_by_type(spans, SpanTypeAttribute.TASK)
    assert len(agent_span["input"]["messages"]) == 1
    children = [span for span in spans if span.get("span_parents") == [agent_span["span_id"]]]
    children.sort(key=lambda span: span["metrics"]["start"])
    assert [span["span_attributes"]["type"] for span in children] == ["llm", "tool", "llm"]
    assert any("toolResult" in block for message in children[-1]["input"]["messages"] for block in message["content"])
    decision_spans = {
        span["span_attributes"]["name"]: span for span in find_spans_by_type(spans, SpanTypeAttribute.DECISION)
    }
    assert set(decision_spans) == {"LLMDecisionModel.ask", "TypeSafeDecisionModel.ask"}, names

    expected_input = {
        "state": "I was charged twice for my subscription this month, please refund one charge.",
        "questions": [
            {
                "id": "department",
                "type": "choice",
                "instructions": "Which team should handle this?",
                "criteria": {"billing": None, "support": None},
            },
            {"id": "urgent", "type": "boolean", "instructions": "Is this urgent?"},
        ],
    }
    for span in decision_spans.values():
        assert span["span_parents"] == [tool_span["span_id"]]
        assert span["input"] == expected_input
        assert span["context"]["span_origin"]["instrumentation"]["name"] == "strands-auto"
        assert span["metadata"]["latency_ms"] >= 0

    # LLMDecisionModel: answers only; the vended model's provider integration owns token metrics.
    llm_span = decision_spans["LLMDecisionModel.ask"]
    llm_answers = {answer["id"]: answer for answer in llm_span["output"]["answers"]}
    assert llm_answers["department"] == {"id": "department", "type": "choice", "choice": "billing"}
    # A forced categorical boolean is recorded as probability 1.0 / 0.0.
    assert llm_answers["urgent"]["type"] == "boolean"
    assert llm_answers["urgent"]["probability"] in (0.0, 1.0)
    assert llm_span["metadata"]["decision_model"] == "LLMDecisionModel"
    assert llm_span["metadata"]["provider"] == "openai"
    assert llm_span["metadata"]["model"] == DECISION_MODEL
    assert "tokens" not in llm_span.get("metrics", {})

    # TypeSafeDecisionModel: System One probabilities and confidence over raw HTTP.
    typesafe_span = decision_spans["TypeSafeDecisionModel.ask"]
    typesafe_answers = {answer["id"]: answer for answer in typesafe_span["output"]["answers"]}
    assert typesafe_answers["department"]["choice"] == "billing"
    assert set(typesafe_answers["department"]["probabilities"]) == {"billing", "support"}
    assert 0 <= typesafe_answers["department"]["confidence"] <= 1
    assert set(typesafe_answers["urgent"]) == {"id", "type", "probability"}
    assert typesafe_answers["urgent"]["type"] == "boolean"
    assert 0 <= typesafe_answers["urgent"]["probability"] <= 1
    assert typesafe_span["metadata"]["decision_model"] == "TypeSafeDecisionModel"
    assert typesafe_span["metadata"]["provider"] == "typesafe"
    # The provider-reported model replaces the requested ``jev-latest`` alias.
    assert typesafe_span["metadata"]["model"] == "jev-1.14.0"
    assert typesafe_span["metrics"]["tokens"] == (
        typesafe_span["metrics"]["prompt_tokens"] + typesafe_span["metrics"]["completion_tokens"]
    )


@pytest.mark.asyncio
async def test_strands_sagemaker_decision_logs_provider(memory_logger):
    sagemaker = pytest.importorskip(
        "strands.decisions.sagemaker_decision_model", reason="SageMakerDecisionModel requires strands-agents >= 1.68.0"
    )
    import boto3
    from botocore.response import StreamingBody
    from botocore.stub import Stubber

    assert StrandsIntegration.setup()

    client = boto3.client(
        "sagemaker-runtime", region_name="us-east-1", aws_access_key_id="testing", aws_secret_access_key="testing"
    )
    decision_model = sagemaker.SageMakerDecisionModel("test-endpoint", client=client)
    # Recording a live response requires a deployed System One SageMaker endpoint.
    body = b'{"model":"jev-1.14.0","answers":{"urgent":{"type":"noul","noul":0.9}}}'
    with Stubber(client) as stubber:
        stubber.add_response("invoke_endpoint", {"Body": StreamingBody(BytesIO(body), len(body))})
        await decision_model.ask(
            "My account is locked.", {"urgent": {"question": "Is this urgent?", "choices": "boolean"}}
        )

    (span,) = find_spans_by_type(memory_logger.pop(), SpanTypeAttribute.DECISION)
    assert span["span_attributes"]["name"] == "SageMakerDecisionModel.ask"
    assert span["metadata"]["provider"] == "sagemaker"
    assert span["metadata"]["model"] == "jev-1.14.0"
    assert span["output"]["answers"] == [{"id": "urgent", "type": "boolean", "probability": 0.9}]
    assert span["context"]["span_origin"]["instrumentation"]["name"] == "strands-auto"


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_strands_decision_image_state_is_logged_as_attachment(memory_logger):
    decisions = pytest.importorskip("strands.decisions", reason="DecisionModel requires strands-agents >= 1.63.0")
    from strands.models.openai import OpenAIModel

    assert StrandsIntegration.setup()

    image = (Path(__file__).parent.parent.parent / "fixtures" / "test-image.png").read_bytes()
    state = [{"text": "Describe the attached image."}, {"image": {"format": "png", "source": {"bytes": image}}}]
    decision_model = decisions.LLMDecisionModel(model=OpenAIModel(model_id=DECISION_MODEL, params=MODEL_OPTIONS))

    await decision_model.ask(state, {"has_image": {"question": "Is an image attached?", "choices": "boolean"}})

    (span,) = find_spans_by_type(memory_logger.pop(), SpanTypeAttribute.DECISION)
    logged_state = span["input"]["state"]
    assert logged_state[0] == {"text": "Describe the attached image."}
    attachment = logged_state[1]["image"]["source"]["bytes"]
    assert isinstance(attachment, Attachment)
    assert attachment.reference["content_type"] == "image/png"
    assert logged_state[1]["image"]["format"] == "png"
    # The model request keeps the original bytes.
    assert state[1]["image"]["source"]["bytes"] == image


@pytest.mark.asyncio
@pytest.mark.vcr
@pytest.mark.parametrize(
    "kind,media_format,mime_type",
    [("image", "png", "image/png"), ("document", "pdf", "application/pdf")],
    ids=["image", "document"],
)
async def test_strands_native_agent_preserves_media(memory_logger, kind, media_format, mime_type):
    from strands import Agent
    from strands.models.openai import OpenAIModel

    assert StrandsIntegration.setup()
    filename = "test-image.png" if kind == "image" else "test-document.pdf"
    data = (Path(__file__).parent.parent.parent / "fixtures" / filename).read_bytes()
    text = "data:text/plain;base64,aGVsbG8="
    media = {"format": media_format, "source": {"bytes": data}}
    if kind == "document":
        media["name"] = filename
    content = [{kind: media}, {"text": text}]
    agent = Agent(
        model=OpenAIModel(model_id=DECISION_MODEL, params={**MODEL_OPTIONS, "max_completion_tokens": 16}),
        name="bt-media-agent",
        system_prompt="Acknowledge the attached media with one short sentence.",
    )

    result = await agent.invoke_async(content)

    assert result.message["role"] == "assistant"
    spans = memory_logger.pop()
    (llm_span,) = find_spans_by_type(spans, SpanTypeAttribute.LLM)
    task_spans = {span["span_attributes"]["name"]: span for span in find_spans_by_type(spans, SpanTypeAttribute.TASK)}
    assert set(task_spans) == {"bt-media-agent.invoke"}
    assert llm_span["span_parents"] == [task_spans["bt-media-agent.invoke"]["span_id"]]
    for span in [*task_spans.values(), llm_span]:
        logged_content = span["input"]["messages"][0]["content"]
        attachment = logged_content[0][kind]["source"]["bytes"]
        assert isinstance(attachment, Attachment)
        assert attachment.reference["content_type"] == mime_type
        assert attachment.data == data
        assert logged_content[0][kind]["format"] == media_format
        assert logged_content[1]["text"] == text
        assert span["output"]["message"]["role"] == result.message["role"]
        assert span["output"]["message"]["content"] == result.message["content"]
        assert span["context"]["span_origin"]["instrumentation"]["name"] == "strands-auto"
    # Instrumentation leaves the original bytes available to the model and caller.
    assert content[0][kind]["source"]["bytes"] == data
    assert agent.messages[0]["content"][0][kind]["source"]["bytes"] == data
