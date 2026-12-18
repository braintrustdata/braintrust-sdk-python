import asyncio
import json
import logging
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any, TypedDict
from uuid import UUID

from braintrust.generated_types import SpanAttributes
from braintrust.integrations.utils import _ServedServiceTierTracker, _service_tier_metadata, _service_tier_type
from braintrust.logger import NOOP_SPAN, Logger, Span, current_span, init_logger
from braintrust.logger import start_span as _bt_start_span
from braintrust.span_types import SpanTypeAttribute
from braintrust.util import ToolLoggingMode, coalesce, validate_tool_logging
from braintrust.version import VERSION as sdk_version
from langchain_core.agents import AgentAction, AgentFinish
from langchain_core.callbacks.base import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.outputs.llm_result import LLMResult
from tenacity import RetryCallState
from typing_extensions import NotRequired


_INSTRUMENTATION = "langchain-auto"
_INTEGRATION_NAME = "langchain-py"

_logger = logging.getLogger("braintrust.wrappers.langchain")

# ``ExpectedCancellation`` was added in langchain-core 1.9.2.
_EXPECTED_CANCELLATION_TYPES: tuple[type[BaseException], ...] = ()
try:
    from langchain_core.exceptions import ExpectedCancellation

    _EXPECTED_CANCELLATION_TYPES = (ExpectedCancellation,)
except ImportError:
    pass


def start_span(*args, **kwargs):
    internal = dict(kwargs.get("internal") or {})
    internal.setdefault("instrumentation", _INSTRUMENTATION)
    kwargs["internal"] = internal
    return _bt_start_span(*args, **kwargs)


class LogEvent(TypedDict):
    input: NotRequired[Any]
    output: NotRequired[Any]
    expected: NotRequired[Any]
    error: NotRequired[str]
    tags: NotRequired[Sequence[str] | None]
    scores: NotRequired[Mapping[str, int | float]]
    metadata: NotRequired[Mapping[str, Any]]
    metrics: NotRequired[Mapping[str, int | float]]
    id: NotRequired[str]
    dataset_record_id: NotRequired[str]


# Only aliases where the package name doesn't strip cleanly to the provider.
_PROVIDER_ALIASES: dict[str, str] = {
    "langchain_google_vertexai": "google",
    "langchain_google_genai": "google",
    "langchain_google": "google",
    "langchain_aws": "aws",
    "langchain_bedrock": "aws",
    "langchain_azure_ai": "azure",
    "langchain_azure": "azure",
    "langchain_mistralai": "mistral",
}


def _provider_from_serialized(serialized: Mapping[str, Any] | None) -> str | None:
    if not serialized:
        return None
    for part in serialized.get("id") or []:
        if not isinstance(part, str):
            continue
        head = part.lower().split(".", 1)[0]
        if head in _PROVIDER_ALIASES:
            return _PROVIDER_ALIASES[head]
        if head.startswith("langchain_"):
            return head[len("langchain_") :]
    return None


def _provider_from_start(serialized: Mapping[str, Any] | None, metadata: Mapping[str, Any] | None) -> str | None:
    provider = _provider_from_serialized(serialized)
    if provider:
        return provider
    # Chat models report ``ls_provider`` in callback metadata on every
    # langchain-core version; responses only carry ``model_provider`` on 1.x.
    ls_provider = (metadata or {}).get("ls_provider")
    return ls_provider.lower() if isinstance(ls_provider, str) and ls_provider else None


def _run_status_from_error(error: BaseException) -> str | None:
    """Return ``cancelled``/``interrupted`` when the error marks an intentional stop.

    Based on ``langchain_core.tracers.core._run_status_from_error`` (private): an
    ``ls_run_status`` attribute on the error, or a task cancelled with an
    ``ExpectedCancellation`` message. Unlike upstream, LangGraph's ``GraphInterrupt``
    and a raised ``ExpectedCancellation`` also count. A bare ``CancelledError`` or a timeout
    carries no marker and stays an error, unlike ``Span.__exit__``, which never
    treats ``CancelledError`` as an error.
    """
    status = getattr(error, "ls_run_status", None)
    if status in ("cancelled", "interrupted"):
        return status
    # LangGraph's ``interrupt()`` raises ``GraphInterrupt``; no released version sets
    # ``ls_run_status`` on it yet. Look it up rather than import it: if LangGraph
    # raised the error, ``langgraph.errors`` is already loaded.
    graph_interrupt = getattr(sys.modules.get("langgraph.errors"), "GraphInterrupt", None)
    if isinstance(graph_interrupt, type) and isinstance(error, graph_interrupt):
        return "interrupted"
    cause = error.args[0] if isinstance(error, asyncio.CancelledError) and error.args else error
    if isinstance(cause, _EXPECTED_CANCELLATION_TYPES):
        return "cancelled"
    return None


def _error_fields(error: BaseException) -> dict[str, Any]:
    """Build the ``error``/``metadata`` fields to end a span with for ``error``.

    ``GeneratorExit`` means the consumer stopped a stream early, and cancelled or
    interrupted runs were stopped on purpose; none of them are failures. They are
    flagged as ``metadata.cancelled`` / ``metadata.interrupted``, matching the
    ``{"cancelled": True}`` that ``Span.__exit__`` logs.
    """
    if isinstance(error, GeneratorExit):
        return {}
    status = _run_status_from_error(error)
    if status is not None:
        return {"metadata": {status: True}}
    # ``str(CancelledError())`` is empty, so fall back to the type name.
    return {"error": str(error) or type(error).__name__}


def _resolve_name(name: str | None, serialized: Mapping[str, Any] | None, default: str) -> str:
    return name or (serialized or {}).get("name") or last_item((serialized or {}).get("id") or []) or default


_CALLBACK_METADATA_KEYS = (
    "langgraph_node",
    "langgraph_step",
    "ls_integration",
    "ls_model_name",
    "ls_model_type",
    "ls_provider",
    "ls_temperature",
    "ls_max_tokens",
    "ls_stop",
    "lc_agent_name",
)
_CALLBACK_VERSION_KEYS = ("deepagents", "langchain", "langchain_core", "langgraph")
_INVOCATION_PARAM_KEYS = (
    "_type",
    "model",
    "model_name",
    "model_id",
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "max_completion_tokens",
    "max_output_tokens",
    "stop",
    "stop_sequences",
    "frequency_penalty",
    "presence_penalty",
    "n",
    "seed",
    "logprobs",
    "top_logprobs",
    "logit_bias",
    "response_format",
    "reasoning",
    "reasoning_effort",
    "thinking",
    "verbosity",
    "parallel_tool_calls",
    "max_tool_calls",
    "stream",
    "streaming",
    "stream_options",
    "service_tier",
    "serviceTier",
)


def _callback_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    if not metadata:
        return {}
    result = {key: metadata[key] for key in _CALLBACK_METADATA_KEYS if key in metadata}
    versions = metadata.get("lc_versions")
    if isinstance(versions, Mapping):
        selected = {key: versions[key] for key in _CALLBACK_VERSION_KEYS if key in versions}
        if selected:
            result["lc_versions"] = selected
    return result


_TOOL_KEYS = ("tools", "functions")
_TOOL_CHOICE_KEYS = ("tool_choice", "function_call")


def _tool_name(tool: Any) -> str | None:
    if not isinstance(tool, Mapping):
        return None
    tool_type = tool.get("type")
    definition = tool.get(tool_type) if tool_type in ("function", "custom") else None
    name = definition.get("name") if isinstance(definition, Mapping) else tool.get("name")
    if isinstance(name, str):
        return name
    # Provider built-ins can be identified by type alone (e.g. web_search).
    return tool_type if isinstance(tool_type, str) and tool_type not in ("function", "custom") else None


def _split_tools(
    invocation_params: Mapping[str, Any] | None, tool_logging: ToolLoggingMode
) -> tuple[dict[str, Any], Any, Any]:
    if not invocation_params:
        return {}, None, None
    tools: Any = None
    tool_choice: Any = None
    remaining: dict[str, Any] = {}
    for key, value in invocation_params.items():
        if key in _TOOL_KEYS:
            if tools is None and value:
                tools = value
                continue
            if tool_logging != "full":
                continue
        if key in _TOOL_CHOICE_KEYS and tool_choice is None and value is not None:
            tool_choice = value
            continue
        if key in _INVOCATION_PARAM_KEYS:
            remaining[key] = value
    if tool_logging == "names":
        definitions = tools if isinstance(tools, Sequence) else ()
        tools = [name for tool in definitions if (name := _tool_name(tool)) is not None]
    elif tool_logging == "none":
        tools = None
    return remaining, tools, tool_choice


def _tier_from(source: Mapping[str, Any]) -> Any:
    return _service_tier_type(coalesce(source.get("service_tier"), source.get("serviceTier")))


def _requested_service_tier(invocation_params: Any) -> dict[str, str]:
    """Requested tier from the effective (default + per-call) invocation params."""
    if not isinstance(invocation_params, Mapping):
        return {}
    return _service_tier_metadata(requested=_tier_from(invocation_params))


def _served_service_tier_from_source(source: Any) -> Any:
    """Raw served tier from a response metadata dict, its ``usage``, or its ``usage_metadata``."""
    if not isinstance(source, Mapping):
        return None
    for candidate in (source, source.get("usage"), source.get("usage_metadata")):
        if isinstance(candidate, Mapping) and (tier := _tier_from(candidate)) is not None:
            return tier
    return None


def _served_service_tiers_from_generation(generation: Any) -> list[Any]:
    message = getattr(generation, "message", None)
    return [
        _served_service_tier_from_source(getattr(generation, "generation_info", None)),
        _served_service_tier_from_source(getattr(message, "response_metadata", None)),
    ]


def _served_service_tier_from_response(response: LLMResult) -> dict[str, str]:
    """Served tier reported in an LLM result; later sources replace earlier ones."""
    metadata = _service_tier_metadata(served=_served_service_tier_from_source(response.llm_output))
    for generation in _walk_generations(response):
        for tier in _served_service_tiers_from_generation(generation):
            metadata.update(_service_tier_metadata(served=tier))
    return metadata


class BraintrustCallbackHandler(BaseCallbackHandler):
    root_run_id: UUID | None = None

    def __init__(
        self,
        logger: Logger | Span | None = None,
        debug: bool = False,
        *,
        tool_logging: ToolLoggingMode = "full",
    ):
        validate_tool_logging(tool_logging)
        self.tool_logging = tool_logging
        self.logger = logger
        self.spans: dict[UUID, Span] = {}
        self.debug = debug
        self.skipped_runs: set[UUID] = set()
        # Preserve memory logger context across async callbacks.
        self.run_inline = True

        self._start_times: dict[UUID, float] = {}
        self._first_token_times: dict[UUID, float] = {}
        self._ttft_ms: dict[UUID, float] = {}
        # Served tier observed on streamed chunks, keyed by LLM run.
        self._streamed_service_tiers: dict[UUID, _ServedServiceTierTracker] = {}

    def _start_span(
        self,
        parent_run_id: UUID | None,
        run_id: UUID,
        name: str | None = None,
        type: SpanTypeAttribute | None = SpanTypeAttribute.TASK,
        span_attributes: SpanAttributes | Mapping[str, Any] | None = None,
        start_time: float | None = None,
        set_current: bool | None = None,
        parent: str | None = None,
        event: LogEvent | None = None,
    ) -> Span | None:
        if run_id in self.spans:
            _logger.warning(f"Span already exists for run_id {run_id} (this is likely a bug)")
            return

        if not parent_run_id:
            self.root_run_id = run_id

        current_parent = current_span()
        parent_span = None
        if parent_run_id and parent_run_id in self.spans:
            parent_span = self.spans[parent_run_id]
        elif current_parent != NOOP_SPAN:
            parent_span = current_parent
        elif self.logger is not None:
            parent_span = self.logger

        if event is None:
            event = {}

        tags = event.get("tags") or []
        event = {
            **event,
            "tags": None,
            "metadata": {
                "tags": tags,
                **(event.get("metadata") or {}),
                "run_id": run_id,
                "parent_run_id": parent_run_id,
                "braintrust": {
                    "integration_name": _INTEGRATION_NAME,
                    "sdk_version": sdk_version,
                    "language": "python",
                },
            },
        }

        if parent_span is None:
            span = start_span(
                name=name,
                type=type,
                span_attributes=span_attributes,
                start_time=start_time,
                set_current=set_current,
                parent=parent,
                **event,
            )
        else:
            span = parent_span.start_span(
                name=name,
                type=type,
                span_attributes=span_attributes,
                start_time=start_time,
                set_current=set_current,
                parent=parent,
                internal={"instrumentation": _INSTRUMENTATION},
                **event,
            )

        if self.logger != NOOP_SPAN and span == NOOP_SPAN:
            _logger.warning(
                "Braintrust logging not configured. Pass a `logger`, call `init_logger`, or run an experiment to configure Braintrust logging. Setting up a default."
            )
            span = init_logger().start_span(
                name=name,
                type=type,
                span_attributes=span_attributes,
                start_time=start_time,
                set_current=set_current,
                parent=parent,
                internal={"instrumentation": _INSTRUMENTATION},
                **event,
            )

        span.set_current()
        self.spans[run_id] = span
        return span

    def _end_span(
        self,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        input: Any | None = None,
        output: Any | None = None,
        expected: Any | None = None,
        error: str | None = None,
        tags: Sequence[str] | None = None,
        scores: Mapping[str, int | float] | None = None,
        metadata: Mapping[str, Any] | None = None,
        metrics: Mapping[str, int | float] | None = None,
        dataset_record_id: str | None = None,
    ) -> None:
        if run_id not in self.spans:
            return

        if run_id in self.skipped_runs:
            self.skipped_runs.discard(run_id)
            return

        span = self.spans.pop(run_id)

        if self.root_run_id == run_id:
            self.root_run_id = None

        span.log(
            input=input,
            output=output,
            expected=expected,
            error=error,
            tags=None,
            scores=scores,
            metadata={
                **({"tags": tags} if tags else {}),
                **(metadata or {}),
            },
            metrics=metrics,
            dataset_record_id=dataset_record_id,
        )

        span.unset_current()

        span.end()

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self._end_span(run_id, **_error_fields(error))
        self._start_times.pop(run_id, None)
        self._first_token_times.pop(run_id, None)
        self._ttft_ms.pop(run_id, None)
        self._streamed_service_tiers.pop(run_id, None)

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self._end_span(run_id, **_error_fields(error))

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self._end_span(run_id, **_error_fields(error))

    def on_retriever_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self._end_span(run_id, **_error_fields(error))

    def on_agent_action(
        self,
        action: AgentAction,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self._start_span(
            parent_run_id,
            run_id,
            type=SpanTypeAttribute.TOOL,
            name=action.tool,
            event={"input": action},
        )

    def on_agent_finish(
        self,
        finish: AgentFinish,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self._end_span(run_id, output=finish)

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        tags = tags or []
        if "langsmith:hidden" in tags:
            self.skipped_runs.add(run_id)
            return

        metadata = metadata or {}
        resolved_name = (
            name
            or metadata.get("langgraph_node")
            or (serialized or {}).get("name")
            or last_item((serialized or {}).get("id") or [])
            or "Chain"
        )

        self._start_span(
            parent_run_id,
            run_id,
            name=resolved_name,
            event={
                "input": inputs,
                "tags": tags,
                "metadata": {"metadata": _callback_metadata(metadata)},
            },
        )

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        self._end_span(run_id, output=outputs, tags=tags)

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        self._start_times[run_id] = time.perf_counter()
        self._first_token_times.pop(run_id, None)
        self._ttft_ms.pop(run_id, None)
        self._streamed_service_tiers.pop(run_id, None)

        span_metadata: dict[str, Any] = {"metadata": _callback_metadata(metadata)}
        provider = _provider_from_start(serialized, metadata)
        if provider:
            span_metadata["provider"] = provider
        span_metadata.update(_requested_service_tier(kwargs.get("invocation_params")))

        self._start_span(
            parent_run_id,
            run_id,
            name=_resolve_name(name, serialized, "LLM"),
            type=SpanTypeAttribute.LLM,
            event={"input": prompts, "tags": tags, "metadata": span_metadata},
        )

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list["BaseMessage"]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        name: str | None = None,
        invocation_params: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self._start_times[run_id] = time.perf_counter()
        self._first_token_times.pop(run_id, None)
        self._ttft_ms.pop(run_id, None)
        self._streamed_service_tiers.pop(run_id, None)

        remaining_params, tools, tool_choice = _split_tools(invocation_params, self.tool_logging)
        provider = _provider_from_start(serialized, metadata)

        span_metadata: dict[str, Any] = {
            "invocation_params": remaining_params,
            "metadata": _callback_metadata(metadata),
        }
        if tools:
            span_metadata["tools"] = tools
        if tool_choice is not None:
            span_metadata["tool_choice"] = tool_choice
        if provider:
            span_metadata["provider"] = provider
        span_metadata.update(_requested_service_tier(invocation_params))

        self._start_span(
            parent_run_id,
            run_id,
            name=_resolve_name(name, serialized, "Chat Model"),
            type=SpanTypeAttribute.LLM,
            event={"input": messages, "tags": tags, "metadata": span_metadata},
        )

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        if run_id not in self.spans:
            return

        metrics = _get_metrics_from_response(response)
        ttft = self._ttft_ms.pop(run_id, None)
        if ttft is not None:
            metrics["time_to_first_token"] = ttft

        self._start_times.pop(run_id, None)
        self._first_token_times.pop(run_id, None)

        model_name, provider = _model_and_provider_from_response(response)
        end_metadata: dict[str, Any] = {}
        if model_name:
            end_metadata["model"] = model_name
        if provider:
            end_metadata["provider"] = provider
        # A streamed result's generations are chunks merged by LangChain, which
        # concatenates repeated string fields, so prefer the tier seen per chunk.
        streamed = self._streamed_service_tiers.pop(run_id, None)
        if streamed is None or streamed.tier is None:
            end_metadata.update(_served_service_tier_from_response(response))

        self._end_span(
            run_id,
            output=response,
            metrics=metrics,
            tags=tags,
            metadata=end_metadata,
        )

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        self._start_span(
            parent_run_id,
            run_id,
            name=_resolve_name(name, serialized, "Tool"),
            type=SpanTypeAttribute.TOOL,
            event={
                "input": inputs if inputs is not None else safe_parse_serialized_json(input_str),
                "tags": tags,
                "metadata": {"metadata": _callback_metadata(metadata)},
            },
        )

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self._end_span(run_id, output=output)

    def on_retriever_start(
        self,
        serialized: dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        name: str | None = None,
        **kwargs: Any,
    ) -> None:
        self._start_span(
            parent_run_id,
            run_id,
            name=_resolve_name(name, serialized, "Retriever"),
            type=SpanTypeAttribute.FUNCTION,
            event={
                "input": query,
                "tags": tags,
                "metadata": {"metadata": _callback_metadata(metadata)},
            },
        )

    def on_retriever_end(
        self,
        documents: Sequence[Document],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self._end_span(run_id, output=documents)

    def on_llm_new_token(
        self,
        token: str,
        *,
        chunk: "GenerationChunk | ChatGenerationChunk | None" = None,  # type: ignore
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        if run_id not in self._first_token_times:
            now = time.perf_counter()
            self._first_token_times[run_id] = now
            start = self._start_times.get(run_id)
            if start is not None:
                self._ttft_ms[run_id] = now - start

        if chunk is not None and run_id in self.spans:
            # The tracker logs on change, so the tier survives if the stream later errors.
            tracker = self._streamed_service_tiers.get(run_id)
            if tracker is None:
                tracker = self._streamed_service_tiers[run_id] = _ServedServiceTierTracker(self.spans[run_id])
            for tier in _served_service_tiers_from_generation(chunk):
                tracker.observe(tier)

    def on_text(
        self,
        text: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        pass

    def on_retry(
        self,
        retry_state: RetryCallState,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        pass

    def on_custom_event(
        self,
        name: str,
        data: Any,
        *,
        run_id: UUID,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        pass


def clean_object(obj: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in obj.items()
        if v is not None and not (isinstance(v, list) and not v) and not (isinstance(v, dict) and not v)
    }


def safe_parse_serialized_json(input_str: str) -> Any:
    try:
        return json.loads(input_str)
    except Exception:
        return input_str


def last_item(items: list[Any]) -> Any:
    return items[-1] if items else None


def _walk_generations(response: LLMResult):
    for generations in response.generations or []:
        yield from generations or []


def _model_and_provider_from_response(response: LLMResult) -> tuple[str | None, str | None]:
    model_name: str | None = None
    provider: str | None = None
    for generation in _walk_generations(response):
        message = getattr(generation, "message", None)
        if not message:
            continue
        rmeta = getattr(message, "response_metadata", None)
        if not isinstance(rmeta, dict):
            continue
        if not model_name:
            model_name = rmeta.get("model_name") or None
        if not provider:
            prov = rmeta.get("model_provider")
            if isinstance(prov, str) and prov:
                provider = prov.lower()
        if model_name and provider:
            break

    if not model_name:
        llm_output: dict[str, Any] = response.llm_output or {}
        model_name = llm_output.get("model_name") or llm_output.get("model") or None

    return model_name, provider


def _cache_read_tokens(input_token_details: dict[str, Any]) -> Any:
    # langchain-openai renames ``cache_read`` to ``{service_tier}_cache_read``
    # (e.g. ``flex_cache_read``, ``priority_cache_read``) for non-default tiers.
    return next(
        (value for key, value in input_token_details.items() if key == "cache_read" or key.endswith("_cache_read")),
        None,
    )


def _get_metrics_from_response(response: LLMResult):
    metrics: dict[str, Any] = {}

    for generation in _walk_generations(response):
        message = getattr(generation, "message", None)
        if not message:
            continue

        usage_metadata = getattr(message, "usage_metadata", None)
        if not (usage_metadata and isinstance(usage_metadata, dict)):
            continue

        metrics.update(
            clean_object(
                {
                    "total_tokens": usage_metadata.get("total_tokens"),
                    "prompt_tokens": usage_metadata.get("input_tokens"),
                    "completion_tokens": usage_metadata.get("output_tokens"),
                }
            )
        )

        output_token_details = usage_metadata.get("output_token_details")
        if isinstance(output_token_details, dict):
            if output_token_details.get("audio") is not None:
                metrics["completion_audio_tokens"] = output_token_details["audio"]
            if output_token_details.get("reasoning") is not None:
                metrics["completion_reasoning_tokens"] = output_token_details["reasoning"]

        input_token_details = usage_metadata.get("input_token_details")
        if not (input_token_details and isinstance(input_token_details, dict)):
            continue

        if input_token_details.get("audio") is not None:
            metrics["prompt_audio_tokens"] = input_token_details["audio"]

        cache_read = _cache_read_tokens(input_token_details)
        cache_creation = input_token_details.get("cache_creation")
        cache_creation_5m = input_token_details.get("ephemeral_5m_input_tokens")
        cache_creation_1h = input_token_details.get("ephemeral_1h_input_tokens")
        has_cache_creation_split = cache_creation_5m is not None or cache_creation_1h is not None

        if cache_read is not None:
            metrics["prompt_cached_tokens"] = cache_read
        if has_cache_creation_split:
            if cache_creation_5m is not None:
                metrics["prompt_cache_creation_5m_tokens"] = cache_creation_5m
            if cache_creation_1h is not None:
                metrics["prompt_cache_creation_1h_tokens"] = cache_creation_1h
            effective_cache_creation = (cache_creation_5m or 0) + (cache_creation_1h or 0)
        else:
            if cache_creation is not None:
                metrics["prompt_cache_creation_tokens"] = cache_creation
            effective_cache_creation = cache_creation or 0
        cache_tokens = (cache_read or 0) + effective_cache_creation

        prompt_tokens = metrics.get("prompt_tokens")
        completion_tokens = metrics.get("completion_tokens")
        total_tokens = metrics.get("total_tokens")
        if prompt_tokens is not None and completion_tokens is not None:
            # LangChain's input_token_details is a breakdown of input_tokens.
            # Fold cache tokens back into prompt/total only if the integration
            # reported uncached-input-only (cache tokens exceeding prompt total).
            if cache_tokens > prompt_tokens and total_tokens == prompt_tokens + completion_tokens:
                prompt_tokens += cache_tokens
                metrics["prompt_tokens"] = prompt_tokens
                metrics["total_tokens"] = total_tokens + cache_tokens
            metrics["tokens"] = prompt_tokens + completion_tokens

    if not metrics or not any(metrics.values()):
        llm_output: dict[str, Any] = response.llm_output or {}
        metrics = llm_output.get("token_usage") or llm_output.get("estimatedTokens") or {}

    return clean_object(metrics)
