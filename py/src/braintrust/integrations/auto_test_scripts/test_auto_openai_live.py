"""Test setup_openai() and auto_instrument() for direct GPT-Live sessions."""

import asyncio

import openai
from braintrust import auto_instrument, wrap_openai
from braintrust.integrations.openai import setup_openai
from braintrust.integrations.openai._test_live_sessions import Call, Hosted, Tape, serving
from braintrust.integrations.test_utils import autoinstrument_test_context
from openai.resources.live import AsyncLive, Live
from wrapt import FunctionWrapper


EXPECTED = [
    *["agent_turn"] * 2,
    "openai.live",
    *["openai.live.response"] * 2,
    *["transcript_received"] * 3,
    "user_turn",
    "web_search_call",
]


def spans(memory_logger):
    return sorted(row["span_attributes"]["name"] for row in memory_logger.pop())


resources = (Live, AsyncLive)
assert not any(isinstance(resource.__dict__["connect"], FunctionWrapper) for resource in resources)

assert setup_openai(project_name="test-openai-live")
assert auto_instrument().get("openai") is True
assert all(isinstance(resource.__dict__["connect"], FunctionWrapper) for resource in resources)

with autoinstrument_test_context("unused", use_vcr=False) as memory_logger:
    with serving(Tape(Hosted())) as tape:
        Call(Hosted()).run(openai.OpenAI(api_key="test-key", base_url=tape.base_url).live.connect())
    assert spans(memory_logger) == EXPECTED

    # Using both setup paths together still traces each session once.
    with serving(Tape(Hosted())) as tape:
        client = wrap_openai(openai.AsyncOpenAI(api_key="test-key", base_url=tape.base_url))
        asyncio.run(Call(Hosted()).arun(client.live.connect()))
    assert spans(memory_logger) == EXPECTED

print("SUCCESS")
