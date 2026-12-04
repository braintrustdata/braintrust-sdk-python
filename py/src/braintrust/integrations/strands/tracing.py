"""Strands Agents tracing helpers."""

import logging
import time
import weakref
from dataclasses import dataclass
from typing import Any

from braintrust._instrumentation import (
    _ProviderSpanScope,
    _register_provider_span_scope,
    _unregister_provider_span_scope,
)
from braintrust.integrations.question import _question_span_input, _question_span_output
from braintrust.integrations.utils import _is_supported_metric_value, _materialize_attachment
from braintrust.logger import Span
from braintrust.logger import start_span as _bt_start_span
from braintrust.span_types import SpanTypeAttribute


_INSTRUMENTATION = "strands-auto"
_log = logging.getLogger(__name__)

_SPANS_BY_OTEL_SPAN: "weakref.WeakKeyDictionary[Any, Span]" = weakref.WeakKeyDictionary()


@dataclass
class _ModelCall:
    scope: _ProviderSpanScope
    start_time: float
    messages: list[Any]
    metadata: dict[str, Any]


_MODEL_CALLS: weakref.WeakKeyDictionary[Any, _ModelCall] = weakref.WeakKeyDictionary()

_STRANDS_USAGE_KEYS = {
    "inputTokens": "input_tokens",
    "outputTokens": "output_tokens",
    "totalTokens": "total_tokens",
    "cacheReadInputTokens": "cache_read_input_tokens",
    "cacheCreationInputTokens": "cache_creation_input_tokens",
    "cacheWriteInputTokens": "cache_write_input_tokens",
}

_STRANDS_METRIC_KEYS: dict[str, str] = {"latencyMs": "latencyMs", "timeToFirstByteMs": "timeToFirstByteMs"}


def start_span(*args, **kwargs):
    internal = dict(kwargs.get("internal") or {})
    internal.setdefault("instrumentation", _INSTRUMENTATION)
    kwargs["internal"] = internal
    return _bt_start_span(*args, **kwargs)


class _InvalidOtelSpanKey:
    """Per-call key for OTEL's shared INVALID_SPAN singleton."""

    def __init__(self, otel_span: Any):
        self._otel_span = otel_span

    def __getattr__(self, name: str) -> Any:
        return getattr(self._otel_span, name)

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, _InvalidOtelSpanKey):
            return self is other
        return self._otel_span == other

    __hash__ = object.__hash__

    def __bool__(self) -> bool:
        return bool(self._otel_span)


def _arg(args: Any, kwargs: dict[str, Any], index: int, name: str, default: Any = None) -> Any:
    if len(args) > index:
        return args[index]
    return kwargs.get(name, default)


def _pick_numeric(source: Any, keys: dict[str, str]) -> dict[str, Any]:
    if not isinstance(source, dict):
        return {}
    result: dict[str, Any] = {}
    for src_key, dst_key in keys.items():
        value = source.get(src_key)
        if _is_supported_metric_value(value):
            result[dst_key] = value
    return result


def _agent_metadata_from_result(result: Any) -> dict[str, Any]:
    metrics_obj = getattr(result, "metrics", None)
    if metrics_obj is None:
        return {}
    metadata: dict[str, Any] = {}
    cycle_count = getattr(metrics_obj, "cycle_count", None)
    if _is_supported_metric_value(cycle_count):
        metadata["cycle_count"] = cycle_count
    strands_usage = _pick_numeric(getattr(metrics_obj, "accumulated_usage", None), _STRANDS_USAGE_KEYS)
    if strands_usage:
        metadata["strands_usage"] = strands_usage
    strands_metrics = _pick_numeric(getattr(metrics_obj, "accumulated_metrics", None), _STRANDS_METRIC_KEYS)
    if strands_metrics:
        metadata["strands_metrics"] = strands_metrics
    return metadata


def _is_valid_otel_span(otel_span: Any) -> bool:
    span_context = getattr(otel_span, "get_span_context", lambda: None)()
    return bool(getattr(span_context, "is_valid", False))


def _span_for_otel(otel_span: Any) -> Span | None:
    return _SPANS_BY_OTEL_SPAN.get(otel_span) if otel_span is not None else None


def _start_span_for_otel(
    otel_span: Any,
    *,
    name: str,
    span_type: str,
    input: Any = None,
    metadata: Any = None,
    parent_otel_span: Any = None,
) -> Any:
    if otel_span is None:
        return otel_span
    span_key = otel_span if _is_valid_otel_span(otel_span) else _InvalidOtelSpanKey(otel_span)
    parent = _span_for_otel(parent_otel_span)
    start = parent.start_span if parent is not None else start_span
    span = start(
        name=name,
        type=span_type,
        input=_strands_media(input),
        metadata=metadata,
        internal={"instrumentation": _INSTRUMENTATION},
    )
    _SPANS_BY_OTEL_SPAN[span_key] = span
    return span_key


def _end_span_for_otel(
    otel_span: Any,
    *,
    output: Any = None,
    metadata: Any = None,
    error: BaseException | None = None,
) -> None:
    span = _SPANS_BY_OTEL_SPAN.pop(otel_span, None) if otel_span is not None else None
    if span is None:
        return
    if error is not None:
        span.log(error=repr(error))
    span.log(output=_strands_media(output), metadata=metadata)
    span.end()


def _start_agent_span_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    otel_span = wrapped(*args, **kwargs)
    messages = _arg(args, kwargs, 0, "messages")
    agent_name = _arg(args, kwargs, 1, "agent_name")
    model_id = _arg(args, kwargs, 2, "model_id")
    metadata = {
        "agent_name": agent_name,
        "model": model_id,
        "tools": _arg(args, kwargs, 3, "tools"),
        "trace_attributes": _arg(args, kwargs, 4, "custom_trace_attributes"),
        "tools_config": _arg(args, kwargs, 5, "tools_config"),
    }
    return _start_span_for_otel(
        otel_span,
        name=f"{agent_name or 'Agent'}.invoke",
        span_type=SpanTypeAttribute.TASK,
        input={"messages": messages},
        metadata=metadata,
    )


def _end_agent_span_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    span = _arg(args, kwargs, 0, "span")
    response = _arg(args, kwargs, 1, "response")
    error = _arg(args, kwargs, 2, "error")
    try:
        return wrapped(*args, **kwargs)
    finally:
        output = (
            {
                "stop_reason": getattr(response, "stop_reason", None),
                "message": getattr(response, "message", None),
                "structured_output": getattr(response, "structured_output", None),
            }
            if response is not None
            else None
        )
        metadata = _agent_metadata_from_result(response)
        _end_span_for_otel(span, output=output, metadata=metadata, error=error)


def _start_event_loop_cycle_span_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    otel_span = wrapped(*args, **kwargs)
    invocation_state = _arg(args, kwargs, 0, "invocation_state")
    parent_otel_span = _arg(args, kwargs, 2, "parent_span")
    if parent_otel_span is None and isinstance(invocation_state, dict):
        parent_otel_span = invocation_state.get("event_loop_parent_span")
    parent = _span_for_otel(parent_otel_span)
    if otel_span is None or parent is None:
        return otel_span

    # Keep Strands' native cycle but parent its Braintrust children to the agent.
    span_key = otel_span if _is_valid_otel_span(otel_span) else _InvalidOtelSpanKey(otel_span)
    _SPANS_BY_OTEL_SPAN[span_key] = parent
    return span_key


def _start_model_invoke_span_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    start_time = time.time()
    otel_span = wrapped(*args, **kwargs)
    parent = _span_for_otel(_arg(args, kwargs, 1, "parent_span"))
    if otel_span is None or parent is None:
        return otel_span

    metadata = {
        "model": _arg(args, kwargs, 2, "model_id"),
        "trace_attributes": _arg(args, kwargs, 3, "custom_trace_attributes"),
        "system_prompt": _arg(args, kwargs, 4, "system_prompt"),
        "system_prompt_content": _arg(args, kwargs, 5, "system_prompt_content"),
    }
    span_key = otel_span if _is_valid_otel_span(otel_span) else _InvalidOtelSpanKey(otel_span)
    scope = _register_provider_span_scope(span_key, parent)
    messages = list(_arg(args, kwargs, 0, "messages") or [])
    _MODEL_CALLS[span_key] = _ModelCall(scope, start_time, messages, metadata)
    return span_key


def _end_model_call(
    otel_span: Any,
    *,
    message: Any = None,
    usage: Any = None,
    metrics: Any = None,
    stop_reason: Any = None,
    error: BaseException | str | None = None,
) -> None:
    if otel_span is None:
        return
    call = _MODEL_CALLS.pop(otel_span, None)
    if call is None:
        return
    _unregister_provider_span_scope(otel_span)
    if call.scope.provider_instrumented:
        return

    strands_usage = _pick_numeric(usage, _STRANDS_USAGE_KEYS)
    metadata = {**call.metadata, "stop_reason": stop_reason, "strands_usage": strands_usage}
    strands_metrics = _pick_numeric(metrics, _STRANDS_METRIC_KEYS)
    if strands_metrics:
        metadata["strands_metrics"] = strands_metrics
    span = call.scope.parent.start_span(
        name=f"{metadata['model'] or 'Model'}.chat",
        type=SpanTypeAttribute.LLM,
        start_time=call.start_time,
        input={"messages": _strands_media(call.messages)},
        metadata=metadata,
        internal={"instrumentation": _INSTRUMENTATION},
    )
    if error is not None:
        span.log(error=error)
    else:
        span.log(output={"message": _strands_media(message)})
    span.end()


def _end_model_invoke_span_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    span = _arg(args, kwargs, 0, "span")
    message = _arg(args, kwargs, 1, "message")
    usage = _arg(args, kwargs, 2, "usage")
    metrics = _arg(args, kwargs, 3, "metrics")
    stop_reason = _arg(args, kwargs, 4, "stop_reason")
    try:
        return wrapped(*args, **kwargs)
    finally:
        _end_model_call(span, message=message, usage=usage, metrics=metrics, stop_reason=stop_reason)


def _end_span_with_error_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    span = _arg(args, kwargs, 0, "span")
    error = _arg(args, kwargs, 2, "exception") or _arg(args, kwargs, 1, "error_message")
    try:
        return wrapped(*args, **kwargs)
    finally:
        _end_model_call(span, error=error)


def _start_tool_call_span_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    otel_span = wrapped(*args, **kwargs)
    tool = _arg(args, kwargs, 0, "tool")
    parent_span = _arg(args, kwargs, 1, "parent_span")
    name = tool.get("name") if isinstance(tool, dict) else None
    tool_use_id = tool.get("toolUseId") if isinstance(tool, dict) else None
    return _start_span_for_otel(
        otel_span,
        name=f"{name or 'tool'}.execute",
        span_type=SpanTypeAttribute.TOOL,
        input=tool,
        metadata={"tool_name": name, "tool_use_id": tool_use_id},
        parent_otel_span=parent_span,
    )


def _end_tool_call_span_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    span = _arg(args, kwargs, 0, "span")
    tool_result = _arg(args, kwargs, 1, "tool_result")
    error = _arg(args, kwargs, 2, "error")
    try:
        return wrapped(*args, **kwargs)
    finally:
        _end_span_for_otel(
            span,
            output=tool_result,
            metadata={"status": tool_result.get("status") if isinstance(tool_result, dict) else None},
            error=error,
        )


def _current_parent_span() -> Span | None:
    """Return the Braintrust span mirroring the active Strands OTEL span, if any."""
    try:
        from opentelemetry import context as context_api
        from opentelemetry.trace.propagation import _SPAN_KEY
    except ImportError:
        return None
    # Read the raw context value: without an OTEL SDK, Strands' spans are invalid and we hand back
    # an ``_InvalidOtelSpanKey`` in their place, which ``get_current_span()`` rejects (not a ``Span``).
    return _span_for_otel(context_api.get_value(_SPAN_KEY))


def _decision_questions(questions: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map Strands questions to the shared decision question shape, keyed by question ID."""
    normalized = {}
    for question_id, question in questions.items():
        choices = question["choices"]
        if choices == "boolean":
            normalized[question_id] = {"type": "boolean", "instructions": question["question"]}
        else:
            normalized[question_id] = {
                "type": "choice",
                "instructions": question["question"],
                "criteria": {choice: None for choice in choices},
            }
    return normalized


def _decision_answers(result: Any, questions: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map a Strands ``DecisionResult`` to the shared decision answer shape, keyed by question ID.

    Boolean answers carry ``probability`` and choice answers carry ``choice``. System One
    providers return probabilities, which are preserved. ``LLMDecisionModel`` forces a
    categorical answer, so a boolean is recorded with probability 1.0 or 0.0. ``Uncertain`` is
    recorded as the provider's underlying answer when probabilities are available, since
    Strands only applied a confidence cutoff. Otherwise the model declined, which is a ``refusal``.
    """
    probabilities = result.metadata.probabilities or {}
    confidence = result.metadata.confidence or {}
    normalized: dict[str, dict[str, Any]] = {}
    for question_id, answer in result.answers.items():
        question_probabilities = probabilities.get(question_id)
        payload: dict[str, Any] | None
        if questions[question_id]["choices"] == "boolean":
            probability = question_probabilities["true"] if question_probabilities else None
            if probability is None and isinstance(answer, bool):
                probability = 1.0 if answer else 0.0
            payload = None if probability is None else {"type": "boolean", "probability": probability}
        else:
            choice = answer if isinstance(answer, str) else None
            if choice is None and question_probabilities:
                # Strands validated that the provider's choice has the highest probability.
                choice = max(question_probabilities, key=question_probabilities.__getitem__)
            payload = None if choice is None else {"type": "choice", "choice": choice}
            if payload is not None and question_probabilities:
                payload["probabilities"] = question_probabilities
            if payload is not None and question_id in confidence:
                payload["confidence"] = confidence[question_id]
        normalized[question_id] = payload or {"type": "refusal"}
    return normalized


def _strands_media(value: Any) -> Any:
    transformed = _strands_media_transform(value)
    if transformed is not value:
        return transformed
    if isinstance(value, dict):
        return {key: _strands_media(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strands_media(item) for item in value]
    return value


def _strands_media_transform(value: Any) -> Any:
    """Convert inline bytes in Strands ``image``/``document``/``video`` content blocks to attachments."""
    if not isinstance(value, dict) or len(value) != 1:
        return value
    ((kind, media),) = value.items()
    if kind not in ("image", "document", "video") or not isinstance(media, dict):
        return value
    source = media.get("source")
    if not isinstance(source, dict) or not isinstance(source.get("bytes"), (bytes, bytearray)):
        return value
    resolved = _materialize_attachment(source["bytes"], filename=f"{kind}.{media.get('format')}")
    if resolved is None or resolved.attachment.reference.get("content_type") == "application/octet-stream":
        return value
    return {kind: {**media, "source": {**source, "bytes": resolved.attachment}}}


def _decision_model_metadata(instance: Any) -> dict[str, Any]:
    metadata: dict[str, Any] = {"decision_model": type(instance).__name__}
    provider_config = getattr(instance, "_provider_config", None)
    if provider_config is not None:
        # System One models (TypeSafeDecisionModel, DecisionsAPIDecisionModel).
        metadata["provider"] = provider_config.provider_name
        metadata["model"] = provider_config.model_id
    model = getattr(instance, "_model", None)
    if model is not None:
        # LLMDecisionModel wraps a vended Strands ``Model`` such as ``OpenAIModel``.
        model_class = type(model).__name__
        metadata["provider"] = model_class.removesuffix("Model").lower() or model_class
        metadata["model"] = model.get_config().get("model_id")
    return {key: value for key, value in metadata.items() if value is not None}


def _log_decision_result(span: Span, instance: Any, result: Any, questions: dict[str, Any]) -> None:
    metadata: dict[str, Any] = {"latency_ms": result.metadata.latency_ms}
    provider_name = getattr(result.metadata, "provider_name", None)
    if provider_name is not None:
        metadata["provider"] = provider_name
    if result.metadata.model_id is not None:
        # The provider-reported model, e.g. ``jev-1.14.0`` for a requested ``jev-latest``.
        metadata["model"] = result.metadata.model_id

    metrics: dict[str, Any] = {}
    usage = _pick_numeric(result.usage, _STRANDS_USAGE_KEYS)
    if getattr(instance, "_model", None) is not None:
        # LLMDecisionModel calls a vended model whose provider integration already records these
        # tokens on a child LLM span; recording them as metrics here would double count.
        if usage:
            metadata["strands_usage"] = usage
    else:
        # System One providers are called over raw HTTP, so this span is the only one with these tokens.
        for src_key, dst_key in (
            ("input_tokens", "prompt_tokens"),
            ("output_tokens", "completion_tokens"),
            ("total_tokens", "tokens"),
        ):
            if src_key in usage:
                metrics[dst_key] = usage[src_key]

    span.log(output=_question_span_output(_decision_answers(result, questions)), metadata=metadata)
    if metrics:
        span.log(metrics=metrics)


async def _decision_model_ask_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    try:
        state = _arg(args, kwargs, 0, "state")
        questions = _arg(args, kwargs, 1, "questions")
        parent = _current_parent_span()
        start = parent.start_span if parent is not None else start_span
        span = start(
            name=f"{type(instance).__name__}.ask",
            type=SpanTypeAttribute.DECISION,
            input=_question_span_input(
                state, _decision_questions(questions), media_transform=_strands_media_transform
            ),
            metadata=_decision_model_metadata(instance),
            internal={"instrumentation": _INSTRUMENTATION},
        )
    except Exception:
        _log.debug("Failed to start Strands decision span", exc_info=True)
        return await wrapped(*args, **kwargs)

    with span:
        result = await wrapped(*args, **kwargs)
        try:
            _log_decision_result(span, instance, result, questions)
        except Exception:
            _log.debug("Failed to log Strands decision result", exc_info=True)
        return result
