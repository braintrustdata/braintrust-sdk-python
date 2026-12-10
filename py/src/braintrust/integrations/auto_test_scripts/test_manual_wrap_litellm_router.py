"""Verify manual LiteLLM wrapping traces Decisions made through litellm.Router, once.

Runs in a fresh process: the test module's autouse ``patch_litellm()`` would
otherwise install the submodule wrappers before ``wrap_litellm`` runs.
"""

import asyncio

import litellm
from braintrust.integrations.litellm import wrap_litellm
from braintrust.integrations.test_decisions import (
    DECISIONS_INPUT,
    DECISIONS_MODEL,
    DECISIONS_QUESTIONS,
    assert_decisions_span,
)
from braintrust.integrations.test_utils import autoinstrument_test_context
from braintrust.integrations.versioning import detect_module_version, version_satisfies


MODEL = f"openai/{DECISIONS_MODEL}"
KWARGS = {
    "model": MODEL,
    "input": DECISIONS_INPUT,
    "questions": DECISIONS_QUESTIONS,
    "safety_identifier": "do-not-log-this-identifier",
}


def assert_one_decision_span(call):
    with autoinstrument_test_context("test_litellm_decisions_metrics[async]", integration="litellm") as memory_logger:
        response = asyncio.run(call(**KWARGS))
        assert_decisions_span(
            memory_logger.pop(), response, name="Decision", model=MODEL, instrumentation="litellm-auto"
        )


if version_satisfies(detect_module_version(litellm, ("litellm",)), ">=1.105.0"):
    # Manual wrapping, twice: a Router call and a direct call each produce one span.
    wrap_litellm(litellm)
    wrap_litellm(litellm)
    router = litellm.Router(model_list=[{"model_name": MODEL, "litellm_params": {"model": MODEL}}])
    assert_one_decision_span(router.adecisions)
    assert_one_decision_span(litellm.adecisions)

print("SUCCESS")
