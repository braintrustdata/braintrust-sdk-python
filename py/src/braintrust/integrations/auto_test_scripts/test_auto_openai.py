"""Test auto_instrument for OpenAI."""

import asyncio
import inspect

import openai
from braintrust import wrap_openai
from braintrust.auto import auto_instrument
from braintrust.integrations.test_decisions import (
    DECISIONS_INPUT,
    DECISIONS_MODEL,
    DECISIONS_QUESTIONS,
    assert_decisions_span,
)
from braintrust.integrations.test_utils import autoinstrument_test_context
from braintrust.integrations.versioning import version_satisfies
from wrapt import FunctionWrapper


def _is_braintrust_wrapped(resource, method="create") -> bool:
    attr = inspect.getattr_static(resource, method, None)
    return isinstance(attr, FunctionWrapper)


TEST_MODEL = "gpt-6-luna"


resources = [openai.resources.chat.completions.Completions]
if version_satisfies(openai.__version__, ">=3.26.0"):
    from openai.resources.decisions import AsyncDecisions, Decisions

    resources.extend((Decisions, AsyncDecisions))
try:
    from openai.resources.beta.agents.sessions.sessions import Sessions

    resources.append(Sessions)
except ImportError:
    pass


try:
    from openai.resources.beta.responses.responses import AsyncResponses as AsyncBetaResponses
    from openai.resources.beta.responses.responses import Responses as BetaResponses

    resources.extend((BetaResponses, AsyncBetaResponses))
except ImportError:
    pass

from openai.resources.responses.responses import AsyncResponses, Responses


compact_resources = [resource for resource in [Responses, AsyncResponses, *resources] if hasattr(resource, "compact")]


# 1. Verify not patched initially
assert all(not _is_braintrust_wrapped(resource) for resource in resources)
assert all(not _is_braintrust_wrapped(resource, "compact") for resource in compact_resources)

# 2. Instrument
results = auto_instrument()
assert results.get("openai") == True
assert all(_is_braintrust_wrapped(resource) for resource in resources)
assert all(_is_braintrust_wrapped(resource, "compact") for resource in compact_resources)

# 3. Idempotent
results2 = auto_instrument()
assert results2.get("openai") == True

# 4. Make API call and verify span
with autoinstrument_test_context("test_auto_openai", integration="openai") as memory_logger:
    client = openai.OpenAI()
    response = client.chat.completions.create(
        model=TEST_MODEL,
        messages=[{"role": "user", "content": "Say hi"}],
    )
    assert response.choices[0].message.content

    spans = memory_logger.pop()
    assert len(spans) == 1, f"Expected 1 span, got {len(spans)}"
    span = spans[0]
    assert span["metadata"]["provider"] == "openai"
    assert TEST_MODEL in span["metadata"]["model"]

# 5. Manual wrapping after auto-instrumentation must not duplicate the span or tokens.
with autoinstrument_test_context("test_openai_responses_metrics[sync]", integration="openai") as memory_logger:
    client = wrap_openai(openai.OpenAI())
    response = client.responses.create(
        model=TEST_MODEL,
        input="What's 12 + 12?",
        reasoning={"effort": "low"},
        instructions="Just the number please",
    )
    assert response.output

    spans = memory_logger.pop()
    assert len(spans) == 1, f"Expected 1 Responses span, got {len(spans)}"
    assert spans[0]["span_attributes"]["name"] == "openai.responses.create"
    assert spans[0]["metrics"]["prompt_tokens"] == response.usage.input_tokens
    assert spans[0]["metrics"]["completion_tokens"] == response.usage.output_tokens

if version_satisfies(openai.__version__, ">=3.26.0"):
    with autoinstrument_test_context("test_openai_decisions_metrics[async]", integration="openai") as memory_logger:
        client = wrap_openai(wrap_openai(openai.AsyncOpenAI()))
        response = asyncio.run(
            client.decisions.create(
                model=DECISIONS_MODEL,
                input=DECISIONS_INPUT,
                questions=DECISIONS_QUESTIONS,
                safety_identifier="do-not-log-this-identifier",
            )
        )
        assert_decisions_span(
            memory_logger.pop(),
            response,
            name="openai.decisions.create",
            model=DECISIONS_MODEL,
            instrumentation="openai-auto",
        )

print("SUCCESS")
