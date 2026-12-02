"""Tests for the Braintrust Instructor integration.

These tests target the public Instructor surface (``Instructor.create`` /
``AsyncInstructor.create``) using VCR cassettes recorded against the
underlying provider HTTP traffic.  The Instructor integration itself does
not emit ``llm``-typed spans — the existing provider integrations
(OpenAI/Anthropic/etc.) already do — so these tests assert:

* exactly one parent ``task``-typed Instructor span,
* Instructor-only metadata on the parent (``response_model``, ``mode``,
  ``max_retries``, ``retry_count``, ``validation_errors``),
* the final extracted Pydantic dict as the parent ``output``,
* no token ``metrics`` on the parent,
* the underlying provider's ``llm`` child spans still fire once per HTTP
  call.
"""

import json
from typing import Annotated

import instructor
import openai
import pytest
from braintrust.span_types import SpanTypeAttribute
from braintrust.test_helpers import find_spans_by_type, init_test_logger, memory_logger
from pydantic import BaseModel, Field, field_validator


# memory_logger fixture from braintrust.test_helpers is imported above
__all__ = ["memory_logger"]


PROJECT_NAME = "test-instructor-app"
TEST_MODEL = "gpt-6-luna"
MODEL_OPTIONS = {"reasoning_effort": "none"}
DECISIONS_CASSETTE = "test_instructor_decisions"
DECISIONS_MATCH_ON = ["method", "scheme", "host", "port", "path", "query", "body"]
DECISIONS_INPUT = [
    {"role": "user", "content": [{"type": "input_text", "text": "The customer says: I love this product!"}]}
]
DECISIONS_CONTEXT = {"subject": "sentiment"}


def decisions_request():
    from instructor.decisions import Noul

    class Sentiment(BaseModel):
        positive: Annotated[float, Noul("Is the {{ subject }} positive?")]

    return dict(response_model=Sentiment, context=DECISIONS_CONTEXT, input=DECISIONS_INPUT, strict=False)


def _iter_decisions_input():
    for message in DECISIONS_INPUT:
        item = dict(message)
        yield item
        item.clear()


class Person(BaseModel):
    name: str = Field(..., description="The person's name")
    age: int = Field(..., description="The person's age")


# A ``Person`` whose name must be upper-case. Instructor sends the class name
# and docstring as the tool schema, so neither may hint at the rule: a live
# model then answers "Ada" first, fails validation, and fixes it on the retry
# once Instructor feeds the validation error back.
class ExtractedPerson(BaseModel):
    name: str = Field(..., description="The person's name")
    age: int = Field(..., description="The person's age")

    @field_validator("name")
    @classmethod
    def name_must_be_upper_case(cls, value: str) -> str:
        if value != value.upper():
            raise ValueError("name must be written in ALL UPPER-CASE letters")
        return value


def _make_openai_client():
    # Read the key from the environment rather than hard-coding a dummy one.
    # ``conftest.py`` injects the same dummy value via ``setdefault``, so
    # playback still works with no key configured, while re-recording
    # (``--vcr-record=all``) can reach the real API.  The ``authorization``
    # header is stripped by ``filter_headers`` before a cassette is written.
    return openai.OpenAI()


def _all_spans(memory_logger):
    spans = memory_logger.pop()
    out = []
    for s in spans:
        if isinstance(s, list):
            out.extend(s)
        else:
            out.append(s)
    return out


def _names(spans):
    return [s.get("span_attributes", {}).get("name") for s in spans]


def _dump(value):
    if isinstance(value, BaseModel):
        return value.model_dump()
    if isinstance(value, list):
        return [_dump(item) for item in value]
    return value


@pytest.fixture
def setup_logger():
    from braintrust.integrations import InstructorIntegration

    init_test_logger(PROJECT_NAME)
    InstructorIntegration.setup()


class TestInstructorOpenAISpans:
    """End-to-end: real instructor.from_openai against a VCR cassette."""

    @pytest.mark.parametrize("method", ["create", "create_with_completion"])
    @pytest.mark.vcr(cassette_name="TestInstructorOpenAISpans.test_instructor_openai_single_success")
    def test_instructor_openai_single_success(self, memory_logger, method):
        """One LLM call, valid on first try -> parent task span + 1 child llm span."""
        from braintrust import wrap_instructor, wrap_openai

        init_test_logger(PROJECT_NAME)
        # wrap_openai must remain compatible: it provides the llm child span.
        client = wrap_openai(_make_openai_client())
        patched = wrap_instructor(instructor.from_openai(client, mode=instructor.Mode.TOOLS))

        messages = [{"role": "user", "content": "Extract Grace, age 45."}]
        if method == "create":
            result = patched.create(Person, messages, model=TEST_MODEL, **MODEL_OPTIONS)
        else:
            result, completion = patched.create_with_completion(messages, Person, model=TEST_MODEL, **MODEL_OPTIONS)
            assert completion.choices
        assert isinstance(result, Person)
        assert result.model_dump() == {"name": "Grace", "age": 45}

        spans = _all_spans(memory_logger)
        # Should have 1 parent (task) + 1 child (llm)
        task_spans = find_spans_by_type(spans, SpanTypeAttribute.TASK)
        llm_spans = find_spans_by_type(spans, SpanTypeAttribute.LLM)
        assert len(task_spans) == 1, f"Expected 1 task span, got {len(task_spans)}: names={_names(spans)}"
        assert len(llm_spans) == 1, f"Expected 1 llm span, got {len(llm_spans)}: names={_names(spans)}"

        parent = task_spans[0]
        assert parent["context"]["span_origin"]["instrumentation"]["name"] == "instructor-auto"
        assert parent["span_attributes"]["name"] == f"instructor.{method}"
        assert parent["input"] == {"response_model": "Person", "mode": "TOOLS", "messages": messages}
        meta = parent.get("metadata", {})
        assert meta.get("model") == TEST_MODEL
        assert meta.get("provider") == "openai"
        assert meta.get("response_model") == "Person"
        assert meta.get("mode") == "TOOLS"
        assert meta.get("max_retries") == 3
        assert meta.get("retry_count") == 0
        assert meta.get("validation_errors") == []
        assert _dump(parent.get("output")) == {"name": "Grace", "age": 45}

        # Critical invariant: no token metrics on the parent (avoid
        # double-counting against the llm child).
        parent_metrics = parent.get("metrics") or {}
        for k in ("tokens", "prompt_tokens", "completion_tokens", "total_tokens"):
            assert k not in parent_metrics, f"parent must not log {k!r}; child llm span owns it"

        # The OpenAI child span keeps its usage.
        child = llm_spans[0]
        child_metrics = child.get("metrics") or {}
        assert child_metrics.get("tokens", 0) > 0 or child_metrics.get("total_tokens", 0) > 0

    @pytest.mark.vcr
    def test_instructor_openai_retries_then_succeeds(self, setup_logger, memory_logger):
        """First LLM call fails validation; instructor retries and succeeds.

        The validator on ``ExtractedPerson`` rejects the model's natural
        mixed-case "Ada", so a live run takes exactly one retry. Expect
        exactly: 1 task parent + 2 llm children. Parent records
        retry_count=1 and one validation_errors entry. Token totals across
        the trace equal the sum across the *children*; parent contributes
        zero tokens.
        """
        from braintrust import wrap_openai

        client = wrap_openai(_make_openai_client())
        patched = instructor.from_openai(client, mode=instructor.Mode.TOOLS)

        result = patched.chat.completions.create(
            model=TEST_MODEL,
            **MODEL_OPTIONS,
            response_model=ExtractedPerson,
            max_retries=3,
            messages=[{"role": "user", "content": "Extract Ada, age 30."}],
        )
        assert result.model_dump() == {"name": "ADA", "age": 30}

        spans = _all_spans(memory_logger)
        task_spans = find_spans_by_type(spans, SpanTypeAttribute.TASK)
        llm_spans = find_spans_by_type(spans, SpanTypeAttribute.LLM)
        assert len(task_spans) == 1, f"Expected 1 task span, got {len(task_spans)}: names={_names(spans)}"
        assert len(llm_spans) == 2, f"Expected 2 llm spans (retry), got {len(llm_spans)}: names={_names(spans)}"

        parent = task_spans[0]
        meta = parent.get("metadata", {})
        assert meta.get("model") == TEST_MODEL
        assert meta.get("provider") == "openai"
        assert meta.get("response_model") == "ExtractedPerson"
        assert meta.get("mode") == "TOOLS"
        assert meta.get("max_retries") == 3
        assert meta.get("retry_count") == 1, f"Expected retry_count=1, got {meta.get('retry_count')}"
        ve = meta.get("validation_errors")
        assert isinstance(ve, list) and len(ve) == 1, f"Expected 1 validation_errors entry, got {ve!r}"
        assert "UPPER-CASE" in json.dumps(ve), f"validation_errors should carry the validator message: {ve!r}"
        assert _dump(parent.get("output")) == {"name": "ADA", "age": 30}

        # No double counting: parent has no tokens.
        parent_metrics = parent.get("metrics") or {}
        for k in ("tokens", "prompt_tokens", "completion_tokens", "total_tokens"):
            assert k not in parent_metrics

    @pytest.mark.vcr
    def test_instructor_openai_create_partial_logs_final_snapshot(self, setup_logger, memory_logger):
        """Partial snapshots are yielded to callers, but only the final one is logged."""
        from braintrust import wrap_openai

        client = wrap_openai(_make_openai_client())
        patched = instructor.from_openai(client, mode=instructor.Mode.TOOLS)

        result = list(
            patched.chat.completions.create_partial(
                model=TEST_MODEL,
                **MODEL_OPTIONS,
                response_model=Person,
                max_retries=3,
                messages=[{"role": "user", "content": "Extract Grace, age 45."}],
            )
        )
        assert len(result) > 1, "create_partial should yield progressive snapshots"
        assert _dump(result[-1]) == {"name": "Grace", "age": 45}

        spans = _all_spans(memory_logger)
        task_spans = find_spans_by_type(spans, SpanTypeAttribute.TASK)
        assert len(task_spans) == 1
        parent = task_spans[0]
        assert parent["span_attributes"]["name"] == "instructor.create_partial"
        assert _dump(parent["output"]) == _dump(result[-1])

    def test_instructor_openai_create_iterable_positional_input(self, setup_logger, memory_logger):
        client = instructor.from_openai(_make_openai_client(), mode=instructor.Mode.TOOLS)

        # Local validation fails before any provider request. The span should
        # still attribute the positional response model and messages correctly.
        with pytest.raises(TypeError, match="not iterable"):
            list(client.create_iterable(None, Person))

        (parent,) = find_spans_by_type(_all_spans(memory_logger), SpanTypeAttribute.TASK)
        assert parent["span_attributes"]["name"] == "instructor.create_iterable"
        assert parent["input"] == {"response_model": "Person", "mode": "TOOLS", "messages": None}
        assert parent["error"]


class TestInstructorAutoInstrumentSubprocess:
    """auto_instrument() must instrument Instructor in a fresh subprocess too."""

    def test_subprocess_auto_instrument_instructor(self):
        from braintrust.integrations.test_utils import verify_autoinstrument_script

        verify_autoinstrument_script("test_auto_instructor.py", timeout=30)


@pytest.mark.skipif(not hasattr(instructor.Mode, "DECISIONS"), reason="Instructor Decisions is unavailable")
@pytest.mark.parametrize("factory", ["from_openai", "from_provider"])
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("method", ["create", "create_with_completion"])
@pytest.mark.asyncio
@pytest.mark.vcr(cassette_name=DECISIONS_CASSETTE, match_on=DECISIONS_MATCH_ON)
async def test_instructor_decisions(memory_logger, factory, is_async, method):
    from braintrust.integrations.instructor import InstructorIntegration, wrap_instructor
    from braintrust.integrations.openai import OpenAIIntegration

    init_test_logger(PROJECT_NAME)
    kwargs = decisions_request()
    if factory == "from_openai":
        InstructorIntegration.setup()
        OpenAIIntegration.setup()
        sdk_client = openai.AsyncOpenAI() if is_async else openai.OpenAI()
        client = instructor.from_openai(sdk_client, mode=instructor.Mode.DECISIONS, model=TEST_MODEL)
    else:
        client = instructor.from_provider(
            f"openai/{TEST_MODEL}", async_client=is_async, mode=instructor.Mode.DECISIONS
        )
        assert wrap_instructor(wrap_instructor(client)) is client
        kwargs["input"] = _iter_decisions_input()

    if is_async:
        async with client:
            result = await getattr(client, method)(**kwargs)
    else:
        with client:
            result = getattr(client, method)(**kwargs)
    if method == "create_with_completion":
        result, raw = result
        assert raw["answers"][0]["probability"] == result.positive

    assert isinstance(result, kwargs["response_model"])
    assert result.positive > 0.5

    spans = _all_spans(memory_logger)
    (parent,) = find_spans_by_type(spans, SpanTypeAttribute.TASK)
    assert parent["span_attributes"]["name"] == f"instructor.{method}"
    assert parent["context"]["span_origin"]["instrumentation"]["name"] == "instructor-auto"
    assert parent["input"] == {
        "response_model": "Sentiment",
        "mode": "DECISIONS",
        "context": DECISIONS_CONTEXT,
        "input": DECISIONS_INPUT,
    }
    assert parent["metadata"] == {
        "model": TEST_MODEL,
        "provider": "openai",
        "mode": "DECISIONS",
        "response_model": "Sentiment",
        "strict": False,
    }
    assert _dump(parent["output"]) == result.model_dump()
    assert "tokens" not in parent["metrics"]

    if factory == "from_openai":
        assert len(spans) == 2
        (child,) = find_spans_by_type(spans, SpanTypeAttribute.DECISION)
        assert child["span_parents"] == [parent["span_id"]]
        assert child["span_attributes"]["name"] == "openai.decisions.create"
        assert child["output"]["answers"] == [{"id": "positive", "type": "boolean", "probability": result.positive}]
        assert child["metrics"]["tokens"] > 0
    else:
        assert len(spans) == 1
