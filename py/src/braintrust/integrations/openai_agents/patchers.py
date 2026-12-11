"""OpenAI Agents SDK patchers."""

import inspect
from contextlib import aclosing

from braintrust.integrations.base import CallbackPatcher, FunctionWrapperPatcher
from braintrust.integrations.utils import _service_tier_metadata
from braintrust.logger import current_span


def _setup_openai_agents_tracing() -> None:
    from .tracing import _setup_openai_agents_tracing as setup_openai_agents_tracing

    setup_openai_agents_tracing()


def _has_braintrust_tracing_processor() -> bool:
    from .tracing import _has_braintrust_tracing_processor as has_braintrust_tracing_processor

    return has_braintrust_tracing_processor()


class OpenAIAgentsTracingPatcher(CallbackPatcher):
    """Register the Braintrust tracing processor with the OpenAI Agents SDK."""

    name = "openai_agents.tracing"
    target_module = "agents"
    callback = _setup_openai_agents_tracing
    state_getter = _has_braintrust_tracing_processor


async def _stream_response(wrapped, _instance, args, kwargs):
    from agents import tracing

    async with aclosing(wrapped(*args, **kwargs)) as stream:
        async for event in stream:
            if getattr(event, "type", None) == "response.incomplete":
                # Agents reports usage but omits the terminal response from its tracing callback.
                # The matching Braintrust span is still current when Agents yields the event.
                agents_span = tracing.get_current_span()
                span = current_span()
                response = getattr(event, "response", None)
                model = getattr(response, "model", None)
                if model and agents_span is not None and span.id == agents_span.span_id:
                    model_tracing = inspect.signature(wrapped).bind(*args, **kwargs).arguments.get("tracing")
                    if model_tracing is not None and model_tracing.include_data():
                        span.log(
                            metadata={
                                "model": model,
                                **_service_tier_metadata(served=getattr(response, "service_tier", None)),
                            }
                        )
            yield event


class OpenAIAgentsResponseStreamPatcher(FunctionWrapperPatcher):
    name = "openai_agents.response_stream"
    target_path = "stream_response"
    wrapper = _stream_response
