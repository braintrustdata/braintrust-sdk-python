import asyncio
import contextvars
import dataclasses
import inspect
import logging
import sys
import time
from collections.abc import Callable, Mapping
from contextlib import AbstractAsyncContextManager, aclosing, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from braintrust.integrations.utils import _materialize_attachment, _metered_duration_metrics, _timing_metrics
from braintrust.logger import _internal_get_global_state, current_span
from braintrust.logger import start_span as _bt_start_span
from braintrust.util import ToolLoggingMode


_INSTRUMENTATION = "pydantic-ai-auto"
_AGENT_WRAPPER_MODULES = (__name__, "braintrust.integrations.base", "wrapt.wrappers", "contextlib")
_delegated_iter = contextvars.ContextVar("braintrust_pydantic_ai_delegated_iter", default=False)
_StreamSpanFinalizers = dict[Callable[[], None], contextvars.Context]
_sync_stream_spans: contextvars.ContextVar[_StreamSpanFinalizers | None] = contextvars.ContextVar(
    "braintrust_pydantic_ai_sync_stream_spans", default=None
)
_BACKGROUND_TOOLS_CAPABILITY_MODULE = "pydantic_ai_harness.background_tools._capability"
_MAX_TOOL_OUTPUT_DEPTH = 128
_tool_logging: ToolLoggingMode = "full"


def start_span(*args, **kwargs):
    internal = dict(kwargs.get("internal") or {})
    internal.setdefault("instrumentation", _INSTRUMENTATION)
    kwargs["internal"] = internal
    return _bt_start_span(*args, **kwargs)


from braintrust.span_types import SpanTypeAttribute
from wrapt import wrap_function_wrapper


logger = logging.getLogger(__name__)


@dataclass
class _ToolTraceState:
    agent_span: Any
    emitted: bool = False
    non_execution_call_ids: set[str] = field(default_factory=set)


@dataclass
class _SyncToolTraceState(_ToolTraceState):
    traced_run_result: Any = None


_tool_trace_state: contextvars.ContextVar[_ToolTraceState | None] = contextvars.ContextVar(
    "braintrust_pydantic_ai_tool_trace_state", default=None
)
_background_tools_run_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "braintrust_pydantic_ai_background_tools_run_id", default=None
)


def wrap_agent(Agent: Any) -> Any:
    from .patchers import AgentPatcher  # pylint: disable=import-outside-toplevel

    return AgentPatcher.wrap_target(Agent)


def _wrap_model_instance(model: Any) -> Any:
    if model is None:
        return model

    from .patchers import _wrap_model_class_no_warning  # pylint: disable=import-outside-toplevel

    _wrap_model_class_no_warning(type(model))
    return model


def _agent_get_model_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
    return _wrap_model_instance(wrapped(*args, **kwargs))


async def _agent_resolve_model_selection_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
    return _wrap_model_instance(await wrapped(*args, **kwargs))


async def _resolve_retry_model_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
    model, model_id = await wrapped(*args, **kwargs)
    return _wrap_model_instance(model), model_id


def _direct_prepare_model_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
    return _wrap_model_instance(wrapped(*args, **kwargs))


def _start_tool_trace_capture(agent_span: Any) -> Any:
    return _tool_trace_state.set(_ToolTraceState(agent_span))


def _current_agent_span() -> Any:
    state = _tool_trace_state.get()
    if state is not None and state.agent_span is current_span():
        return state.agent_span
    return None


def _reset_tool_trace_capture(token: Any) -> None:
    _tool_trace_state.reset(token)


def _mark_tool_span_emitted() -> None:
    state = _tool_trace_state.get()
    if state is not None:
        state.emitted = True


def _maybe_create_tool_spans_from_messages(result: Any) -> None:
    state = _tool_trace_state.get()
    if state is not None and state.emitted:
        return
    _create_tool_spans_from_messages(result)


def _log_agent_result(span: Any, input_data: dict[str, Any], result: Any, output: Any, metrics: Any) -> None:
    resolved_input = input_data
    metadata = {}
    if result is not None:
        resolved_input = dict(input_data)
        new_messages = result.new_messages()
        for message in reversed(new_messages):
            model_id = getattr(message, "model_id", None)
            if model_id:
                model_name, provider = _parse_model_string(model_id)
                metadata = _build_model_metadata(model_name, getattr(message, "provider_name", None) or provider)
                break
        for message in reversed(new_messages):
            instructions = getattr(message, "instructions", None)
            if instructions:
                resolved_input["instructions"] = instructions
                break

        system_prompts = [
            part.content
            for message in result.all_messages()
            for part in getattr(message, "parts", ())
            if getattr(part, "part_kind", None) == "system-prompt" and getattr(part, "content", None)
        ]
        if system_prompts:
            resolved_input["system_prompt"] = "\n\n".join(system_prompts)

        if compactions := getattr(result, "compactions", None):
            metadata["compaction_count"] = len(compactions)
            metadata["compaction_reasons"] = [record.reason for record in compactions]

    span.log(input=resolved_input, output=output, metrics=metrics, metadata=metadata)


def _should_infer_agent_name(wrapped: Any, instance: Any, kwargs: dict[str, Any]) -> bool:
    try:
        if not kwargs.get("infer_name", True) or not callable(getattr(instance, "_infer_name", None)):
            return False

        # Manual wrapping can also target overrides with a different signature.
        param = inspect.signature(wrapped).parameters.get("infer_name")
        return (
            param is not None
            and param.kind == inspect.Parameter.KEYWORD_ONLY
            and ("infer_name" in kwargs or param.default is True)
        )
    except Exception:
        logger.debug("Failed to inspect Pydantic AI agent name inference", exc_info=True)
        return False


def _infer_name_from_caller(instance: Any) -> None:
    # Pydantic AI looks one frame back from the frame we pass it. Skip Braintrust
    # and wrapt so its normal locals/globals lookup runs in the caller's frame.
    frame = inspect.currentframe()
    try:
        while frame is not None and (caller := frame.f_back) is not None:
            if caller.f_globals.get("__name__") not in _AGENT_WRAPPER_MODULES:
                instance._infer_name(frame)
                return
            frame = caller
    except Exception:
        logger.debug("Failed to infer Pydantic AI agent name", exc_info=True)
    finally:
        del frame


def _infer_agent_name(wrapped: Any, instance: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    if getattr(instance, "name", "") is None and _should_infer_agent_name(wrapped, instance, kwargs):
        _infer_name_from_caller(instance)
        if instance.name is None:
            # With no caller binding, a second lookup would see the wrapper's locals.
            return {**kwargs, "infer_name": False}
    return kwargs


async def _agent_run_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
    kwargs = _infer_agent_name(wrapped, instance, kwargs)
    input_data, metadata = _build_agent_input_and_metadata(args, kwargs, instance)

    with start_span(
        name=f"agent_run [{instance.name}]" if hasattr(instance, "name") and instance.name else "agent_run",
        type=SpanTypeAttribute.TASK,
        input=input_data if input_data else None,
        metadata=metadata,
    ) as agent_span:
        tool_trace_token = _start_tool_trace_capture(agent_span)
        try:
            start_time = time.time()
            iter_token = _delegated_iter.set(True)
            try:
                result = await wrapped(*args, **kwargs)
            finally:
                _delegated_iter.reset(iter_token)
            end_time = time.time()

            _maybe_create_tool_spans_from_messages(result)

            _log_agent_result(
                agent_span,
                input_data,
                result,
                _shape_result_output(result),
                _wrapper_span_metrics(start_time, end_time),
            )
            parent_capture = tool_trace_token.old_value
            if isinstance(parent_capture, _SyncToolTraceState):
                parent_capture.traced_run_result = result
            return result
        finally:
            _reset_tool_trace_capture(tool_trace_token)


def _agent_iter_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
    if _delegated_iter.get():
        # Only skip the internal dispatch, not direct iter() calls from run hooks or tools.
        _delegated_iter.set(False)
        return wrapped(*args, **kwargs)

    @asynccontextmanager
    async def traced_iter():
        iter_kwargs = _infer_agent_name(wrapped, instance, kwargs)
        input_data, metadata = _build_agent_input_and_metadata(args, iter_kwargs, instance)
        agent_name = getattr(instance, "name", None)

        with start_span(
            name=f"agent_run [{agent_name}]" if agent_name else "agent_run",
            type=SpanTypeAttribute.TASK,
            input=input_data if input_data else None,
            metadata=metadata,
        ) as agent_span:
            tool_trace_token = _start_tool_trace_capture(agent_span)
            start_time = time.time()
            run = None
            try:
                async with wrapped(*args, **iter_kwargs) as run:
                    yield run
            finally:
                try:
                    result = getattr(run, "result", None)
                    if result is not None:
                        _maybe_create_tool_spans_from_messages(result)
                    _log_agent_result(
                        agent_span,
                        input_data,
                        result,
                        _shape_result_output(result),
                        _wrapper_span_metrics(start_time, time.time()),
                    )
                finally:
                    _reset_tool_trace_capture(tool_trace_token)

    return traced_iter()


def _agent_run_sync_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
    kwargs = _infer_agent_name(wrapped, instance, kwargs)
    input_data, metadata = _build_agent_input_and_metadata(args, kwargs, instance)

    with start_span(
        name=f"agent_run_sync [{instance.name}]" if hasattr(instance, "name") and instance.name else "agent_run_sync",
        type=SpanTypeAttribute.TASK,
        input=input_data if input_data else None,
        metadata=metadata,
    ) as agent_span:
        tool_trace_state = _SyncToolTraceState(agent_span)
        tool_trace_token = _tool_trace_state.set(tool_trace_state)
        try:
            start_time = time.time()
            result = wrapped(*args, **kwargs)
            end_time = time.time()

            # run_sync normally delegates to run, which already traced this result.
            if result is not tool_trace_state.traced_run_result:
                _maybe_create_tool_spans_from_messages(result)

            _log_agent_result(
                agent_span,
                input_data,
                result,
                _shape_result_output(result),
                _wrapper_span_metrics(start_time, end_time),
            )
            return result
        finally:
            _reset_tool_trace_capture(tool_trace_token)


def _agent_to_cli_sync_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
    input_data, metadata = _build_agent_input_and_metadata(args, kwargs, instance)

    with start_span(
        name=f"agent_to_cli_sync [{instance.name}]"
        if hasattr(instance, "name") and instance.name
        else "agent_to_cli_sync",
        type=SpanTypeAttribute.TASK,
        input=input_data if input_data else None,
        metadata=metadata,
    ) as agent_span:
        start_time = time.time()
        result = wrapped(*args, **kwargs)
        end_time = time.time()
        agent_span.log(metrics=_wrapper_span_metrics(start_time, end_time))
        return result


def _agent_run_stream_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
    input_data, metadata = _build_agent_input_and_metadata(args, kwargs, instance)
    # Pydantic AI infers the name on stream entry, in the frame that enters it.
    infer_name = _should_infer_agent_name(wrapped, instance, kwargs)
    stream_kwargs = {**kwargs, "infer_name": False} if infer_name else kwargs

    return _AgentStreamWrapper(
        wrapped(*args, **stream_kwargs),
        instance,
        infer_name,
        input_data,
        metadata,
    )


def _agent_run_stream_sync_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
    kwargs = _infer_agent_name(wrapped, instance, kwargs)
    input_data, metadata = _build_agent_input_and_metadata(args, kwargs, instance)
    agent_name = instance.name if hasattr(instance, "name") else None
    span_name = f"agent_run_stream_sync [{agent_name}]" if agent_name else "agent_run_stream_sync"

    # Create span context BEFORE calling wrapped function so internal spans nest under it
    span_cm = start_span(
        name=span_name,
        type=SpanTypeAttribute.TASK,
        input=input_data if input_data else None,
        metadata=metadata,
    )
    span = span_cm.__enter__()
    tool_trace_token = _start_tool_trace_capture(span)
    start_time = time.time()

    nested_spans: _StreamSpanFinalizers = {}
    nested_spans_token = _sync_stream_spans.set(nested_spans)
    try:
        stream_result = wrapped(*args, **kwargs)
        return _AgentStreamResultSyncProxy(
            stream_result,
            span,
            start_time,
            input_data,
            tool_trace_token,
            nested_spans,
        )
    except BaseException:
        _reset_tool_trace_capture(tool_trace_token)
        span_cm.__exit__(*sys.exc_info())
        raise
    finally:
        _sync_stream_spans.reset(nested_spans_token)


def _agent_run_stream_events_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
    kwargs = _infer_agent_name(wrapped, instance, kwargs)
    input_data, metadata = _build_agent_input_and_metadata(args, kwargs, instance)

    agent_name = instance.name if hasattr(instance, "name") else None
    span_name = f"agent_run_stream_events [{agent_name}]" if agent_name else "agent_run_stream_events"

    return _AgentStreamEventsWrapper(
        wrapped(*args, **kwargs),
        span_name,
        input_data,
        metadata,
    )


def _create_direct_model_request_wrapper():
    async def wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
        input_data, metadata = _build_direct_model_input_and_metadata(args, kwargs)

        with start_span(
            name="model_request",
            type=SpanTypeAttribute.TASK,
            input=input_data,
            metadata=metadata,
        ) as span:
            start_time = time.time()
            result = await wrapped(*args, **kwargs)
            end_time = time.time()

            output = _shape_model_response(result)
            span.log(output=output, metrics=_wrapper_span_metrics(start_time, end_time))
            return result

    return wrapper


def _create_direct_model_request_sync_wrapper():
    def wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
        input_data, metadata = _build_direct_model_input_and_metadata(args, kwargs)

        with start_span(
            name="model_request_sync",
            type=SpanTypeAttribute.TASK,
            input=input_data,
            metadata=metadata,
        ) as span:
            start_time = time.time()
            result = wrapped(*args, **kwargs)
            end_time = time.time()

            output = _shape_model_response(result)
            span.log(output=output, metrics=_wrapper_span_metrics(start_time, end_time))
            return result

    return wrapper


def _create_direct_model_request_stream_wrapper():
    def wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
        input_data, metadata = _build_direct_model_input_and_metadata(args, kwargs)

        return _DirectStreamWrapper(
            wrapped(*args, **kwargs),
            "model_request_stream",
            input_data,
            metadata,
            span_type=SpanTypeAttribute.TASK,
        )

    return wrapper


def _create_direct_model_request_stream_sync_wrapper():
    def wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
        input_data, metadata = _build_direct_model_input_and_metadata(args, kwargs)

        return _DirectStreamWrapperSync(
            wrapped(*args, **kwargs),
            "model_request_stream_sync",
            input_data,
            metadata,
        )

    return wrapper


def wrap_model_request(original_func: Any) -> Any:
    async def wrapper(*args, **kwargs):
        input_data, metadata = _build_direct_model_input_and_metadata(args, kwargs)

        with start_span(
            name="model_request",
            type=SpanTypeAttribute.TASK,
            input=input_data,
            metadata=metadata,
        ) as span:
            start_time = time.time()
            result = await original_func(*args, **kwargs)
            end_time = time.time()

            output = _shape_model_response(result)
            span.log(output=output, metrics=_wrapper_span_metrics(start_time, end_time))
            return result

    return wrapper


def wrap_model_request_sync(original_func: Any) -> Any:
    def wrapper(*args, **kwargs):
        input_data, metadata = _build_direct_model_input_and_metadata(args, kwargs)

        with start_span(
            name="model_request_sync",
            type=SpanTypeAttribute.TASK,
            input=input_data,
            metadata=metadata,
        ) as span:
            start_time = time.time()
            result = original_func(*args, **kwargs)
            end_time = time.time()

            output = _shape_model_response(result)
            span.log(output=output, metrics=_wrapper_span_metrics(start_time, end_time))
            return result

    return wrapper


def wrap_model_request_stream(original_func: Any) -> Any:
    def wrapper(*args, **kwargs):
        input_data, metadata = _build_direct_model_input_and_metadata(args, kwargs)

        return _DirectStreamWrapper(
            original_func(*args, **kwargs),
            "model_request_stream",
            input_data,
            metadata,
            span_type=SpanTypeAttribute.TASK,
        )

    return wrapper


def wrap_model_request_stream_sync(original_func: Any) -> Any:
    def wrapper(*args, **kwargs):
        input_data, metadata = _build_direct_model_input_and_metadata(args, kwargs)

        return _DirectStreamWrapperSync(
            original_func(*args, **kwargs),
            "model_request_stream_sync",
            input_data,
            metadata,
        )

    return wrapper


def _set_tool_logging(mode: ToolLoggingMode) -> None:
    global _tool_logging
    _tool_logging = mode


def _shape_model_tool_definition(tool: Any, name: str) -> dict[str, Any]:
    description = _field_value(tool, "description")

    parameters = _field_value(tool, "parameters_json_schema")
    if parameters is _MISSING:
        parameters = _field_value(tool, "parameters")
    if parameters is _MISSING:
        parameters = {"type": "object", "properties": {}, "required": []}

    function = {"name": name, "parameters": parameters}
    if description is not _MISSING and description is not None:
        function["description"] = description
    strict = _field_value(tool, "strict")
    if strict is not _MISSING and strict is not None:
        function["strict"] = strict

    return {"type": "function", "function": function}


def _extract_model_request_tools(model_request_parameters: Any, tool_logging: ToolLoggingMode) -> list[Any]:
    if model_request_parameters is None:
        return []

    tools = []
    for field in ("function_tools", "output_tools"):
        definitions = _field_value(model_request_parameters, field)
        if definitions is _MISSING or not definitions:
            continue
        for definition in definitions:
            name = _field_value(definition, "name")
            if isinstance(name, str):
                tools.append(name if tool_logging == "names" else _shape_model_tool_definition(definition, name))

    return tools


def _build_model_class_input_and_metadata(instance: Any, args: Any, kwargs: Any):
    model_name, provider = _extract_model_info_from_model_instance(instance)
    display_name = model_name or type(instance).__name__

    messages = args[0] if len(args) > 0 else kwargs.get("messages")
    model_settings = _select_model_settings(args[1] if len(args) > 1 else kwargs.get("model_settings"))

    shaped_messages = _shape_messages(messages)

    input_data = {"messages": shaped_messages}
    if model_settings is not None:
        input_data["model_settings"] = model_settings

    metadata = _build_model_metadata(model_name, provider)
    if model_settings is not None:
        metadata["invocation_params"] = model_settings

    return model_name, display_name, input_data, metadata


def _model_prepare_request_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
    prepared = wrapped(*args, **kwargs)
    tool_logging = _tool_logging
    if tool_logging == "none":
        return prepared

    span = current_span()
    if getattr(span, "_instrumentation", None) != _INSTRUMENTATION or not span.name.startswith("chat "):
        return prepared

    try:
        model_request_parameters = prepared[1] if isinstance(prepared, tuple) and len(prepared) > 1 else None
        tools = _extract_model_request_tools(model_request_parameters, tool_logging)
    except Exception as e:
        logger.debug(f"Failed to extract prepared model request parameters for tracing: {e}")
        return prepared

    if tools:
        # prepare_request() runs inside the traced request/request_stream call, so
        # this captures Pydantic AI's normal customization result without invoking
        # a potentially stateful customization hook a second time.
        span.log(metadata={"tools": tools})
    return prepared


def _start_model_request_span(model: Any, name: str, input_data: Any, metadata: Any, span_type: SpanTypeAttribute):
    if model is None:
        return start_span(name=name, type=span_type, input=input_data, metadata=metadata)

    from pydantic_ai.models.wrapper import WrapperModel  # pylint: disable=import-outside-toplevel

    parent = current_span()
    wrapper = getattr(parent, "_pydantic_ai_model_wrapper", None)
    if wrapper is not None and not getattr(parent, "_pydantic_ai_model_delegated", False):
        candidate = wrapper
        while candidate is not model and isinstance(candidate, WrapperModel):
            candidate = candidate.wrapped
        if candidate is model:
            # Keep the wrapper's timing and errors while the nested model owns usage.
            parent._pydantic_ai_model_delegated = True
            parent.set_attributes(name=f"model_request [{type(wrapper).__name__}]", type=SpanTypeAttribute.TASK)

    is_wrapper = isinstance(model, WrapperModel)
    if is_wrapper and metadata is not None and "provider" not in metadata:
        provider = getattr(model, "system", None)
        if provider:
            metadata["provider"] = provider

    span = start_span(name=name, type=span_type, input=input_data, metadata=metadata)
    if is_wrapper and getattr(span, "_instrumentation", None) == _INSTRUMENTATION:
        span._pydantic_ai_model_wrapper = model
    return span


async def _model_compact_messages_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
    try:
        request_context = args[0] if args else kwargs["request_context"]
        model_name = instance.model_name
        metadata = _build_model_metadata(model_name, instance.system)
        input_data = {"messages": _shape_messages(request_context.messages)}
        if (model_settings := _select_model_settings(request_context.model_settings)) is not None:
            input_data["model_settings"] = model_settings
        if (instructions := kwargs.get("instructions")) is not None:
            input_data["instructions"] = instructions
    except Exception:
        logger.debug("Failed to extract Pydantic AI compaction request for tracing", exc_info=True)
        return await wrapped(*args, **kwargs)

    with start_span(
        name=f"compact {model_name}",
        type=SpanTypeAttribute.LLM,
        input=input_data,
        metadata=metadata,
    ) as span:
        start_time = time.time()
        result = await wrapped(*args, **kwargs)
        end_time = time.time()

        try:
            output = _shape_model_response(result)
            metrics = _extract_response_metrics(result, start_time, end_time)
            response_metadata = _build_model_metadata(result.model_name, result.provider_name)
            response_metadata.update(_extract_response_metadata(result) or {})
        except Exception:
            logger.debug("Failed to extract Pydantic AI compaction response for tracing", exc_info=True)
        else:
            span.log(output=output, metadata=response_metadata, metrics=metrics)
        return result


def _wrap_concrete_model_class(model_class: Any):
    async def model_request_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
        model_name, display_name, input_data, metadata = _build_model_class_input_and_metadata(instance, args, kwargs)

        with _start_model_request_span(
            instance, f"chat {display_name}", input_data, metadata, SpanTypeAttribute.LLM
        ) as span:
            start_time = time.time()
            result = await wrapped(*args, **kwargs)
            end_time = time.time()

            if getattr(span, "_pydantic_ai_model_delegated", False):
                span.log(metrics=_wrapper_span_metrics(start_time, end_time))
            else:
                output = _shape_model_response(result)
                metrics = _extract_response_metrics(result, start_time, end_time)
                response_metadata = _extract_response_metadata(result)
                span.log(output=output, metadata=response_metadata, metrics=metrics)
            return result

    def model_request_stream_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
        model_name, display_name, input_data, metadata = _build_model_class_input_and_metadata(instance, args, kwargs)

        return _DirectStreamWrapper(
            wrapped(*args, **kwargs),
            f"chat {display_name}",
            input_data,
            metadata,
            model=instance,
        )

    wrap_function_wrapper(model_class, "request", model_request_wrapper)
    wrap_function_wrapper(model_class, "request_stream", model_request_stream_wrapper)
    if hasattr(model_class, "prepare_request"):
        wrap_function_wrapper(model_class, "prepare_request", _model_prepare_request_wrapper)
    return model_class


class _AgentStreamEventsWrapper(AbstractAsyncContextManager):
    """agent.run_stream_events() wrapper supporting pre-v2 and v2 stream shapes."""

    def __init__(self, event_source: Any, span_name: str, input_data: Any, metadata: Any):
        self.event_source = event_source
        self.span_name = span_name
        self.input_data = input_data
        self.metadata = metadata
        self.span_cm = None
        self.agent_span = None
        self.start_time = None
        self._enter_task = None
        self._tool_trace_token = None
        self._entered_event_source = None
        self._event_count = 0
        self._final_result = None

    def __aiter__(self):
        async def _iterate():
            async with self as event_stream:
                async for event in event_stream:
                    yield event

        return _iterate()

    async def __aenter__(self):
        self._enter_task = asyncio.current_task()
        self.span_cm = start_span(
            name=self.span_name,
            type=SpanTypeAttribute.TASK,
            input=self.input_data if self.input_data else None,
            metadata=self.metadata,
        )
        self.agent_span = self.span_cm.__enter__()
        self._tool_trace_token = _start_tool_trace_capture(self.agent_span)
        self.start_time = time.time()

        try:
            if hasattr(self.event_source, "__aenter__"):
                self._entered_event_source = await self.event_source.__aenter__()
            else:
                self._entered_event_source = self.event_source
        except BaseException:
            if self._tool_trace_token is not None:
                _reset_tool_trace_capture(self._tool_trace_token)
                self._tool_trace_token = None
            if self.span_cm:
                self.span_cm.__exit__(*sys.exc_info())
            raise

        return _AgentStreamEventsIteratorProxy(self._entered_event_source, self)

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        suppress = False
        span_exit_args = (exc_type, exc_val, exc_tb)
        try:
            if hasattr(self.event_source, "__aexit__"):
                suppress = bool(await self.event_source.__aexit__(exc_type, exc_val, exc_tb))
                if suppress:
                    span_exit_args = (None, None, None)
        except BaseException:
            span_exit_args = sys.exc_info()
            raise
        finally:
            if self.agent_span and self.start_time is not None:
                end_time = time.time()

                if self._final_result is not None:
                    _maybe_create_tool_spans_from_messages(self._final_result)

                metrics: dict[str, float] = {
                    **_wrapper_span_metrics(self.start_time, end_time),
                    "event_count": self._event_count,
                }
                output = _shape_result_output(self._final_result) if self._final_result is not None else None
                _log_agent_result(self.agent_span, self.input_data, self._final_result, output, metrics)

            if self.span_cm:
                if asyncio.current_task() is self._enter_task:
                    self.span_cm.__exit__(*span_exit_args)
                else:
                    self.span_cm.end()
            if self._tool_trace_token is not None:
                _reset_tool_trace_capture(self._tool_trace_token)
                self._tool_trace_token = None

        return suppress


class _AgentStreamEventsIteratorProxy:
    def __init__(self, event_stream: Any, wrapper: _AgentStreamEventsWrapper):
        self._event_stream = event_stream
        self._wrapper = wrapper
        self._iterator = None

    def __getattr__(self, name: str):
        return getattr(self._event_stream, name)

    def __aiter__(self):
        self._iterator = _async_iterator(self._event_stream)
        return self

    async def __anext__(self):
        if self._iterator is None:
            self._iterator = _async_iterator(self._event_stream)

        event = await self._iterator.__anext__()
        self._wrapper._event_count += 1

        event_kind = getattr(event, "event_kind", None)
        is_agent_run_result_event = event_kind == "agent_run_result" or type(event).__name__ == "AgentRunResultEvent"
        result = getattr(event, "result", _MISSING)
        if is_agent_run_result_event and result is not _MISSING and result is not None:
            self._wrapper._final_result = result
        elif hasattr(event, "output"):
            # Older event shapes exposed the final output directly on the event.
            self._wrapper._final_result = event

        return event


def _async_iterator(value: Any) -> Any:
    return value.__aiter__() if hasattr(value, "__aiter__") else value


def _extract_stream_response(stream: Any) -> Any:
    response = getattr(stream, "response", _MISSING)
    if response is not _MISSING and response is not None:
        return response

    get_response = getattr(stream, "get", None)
    if callable(get_response):
        return get_response()

    if response is not _MISSING:
        return response

    raise AttributeError("stream does not expose response or get()")


class _AgentStreamWrapper(AbstractAsyncContextManager):
    def __init__(
        self,
        stream_cm: Any,
        agent: Any,
        infer_name: bool,
        input_data: Any,
        metadata: Any,
    ):
        self.stream_cm = stream_cm
        self.agent = agent
        self.infer_name = infer_name
        self.input_data = input_data
        self.metadata = metadata
        self.span_cm = None
        self.start_time = None
        self.stream_result = None
        self._enter_task = None
        self._first_token_time = None
        self._sync_spans = _sync_stream_spans.get()
        self._tool_trace_token = None

    async def __aenter__(self):
        self._enter_task = asyncio.current_task()

        if self.infer_name and self.agent.name is None:
            _infer_name_from_caller(self.agent)
        agent_name = getattr(self.agent, "name", None)
        if agent_name is not None:
            self.metadata["agent_name"] = agent_name
        else:
            self.metadata.pop("agent_name", None)

        self.span_cm = start_span(
            name=f"agent_run_stream [{agent_name}]" if agent_name else "agent_run_stream",
            type=SpanTypeAttribute.TASK,
            input=self.input_data if self.input_data else None,
            metadata=self.metadata,
        )
        self.span_cm.__enter__()

        self._tool_trace_token = _start_tool_trace_capture(self.span_cm)
        self.start_time = time.time()
        if self._sync_spans is not None:
            self._sync_spans[self._finish_span] = contextvars.copy_context()
        iter_token = _delegated_iter.set(True)
        try:
            self.stream_result = await self.stream_cm.__aenter__()
        except BaseException:
            if self._sync_spans is not None:
                self._sync_spans.pop(self._finish_span, None)
            self.span_cm.__exit__(*sys.exc_info())
            _reset_tool_trace_capture(self._tool_trace_token)
            raise
        finally:
            _delegated_iter.reset(iter_token)

        return _StreamResultProxy(self.stream_result, self)

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        try:
            await self.stream_cm.__aexit__(exc_type, exc_val, exc_tb)
        finally:
            self._finish_span()
            if asyncio.current_task() is self._enter_task:
                self.span_cm.unset_current()
            if self._tool_trace_token is not None and asyncio.current_task() is self._enter_task:
                _reset_tool_trace_capture(self._tool_trace_token)
                self._tool_trace_token = None

        return False

    def _finish_span(self):
        if self._sync_spans is not None and self._sync_spans.pop(self._finish_span, None) is None:
            return
        try:
            if self.span_cm and self.start_time and self.stream_result:
                end_time = time.time()

                _maybe_create_tool_spans_from_messages(self.stream_result)

                _log_agent_result(
                    self.span_cm,
                    self.input_data,
                    self.stream_result,
                    _shape_stream_output(self.stream_result),
                    _wrapper_span_metrics(self.start_time, end_time, self._first_token_time),
                )
        except Exception:
            logger.debug("Failed to extract Pydantic AI agent stream result for tracing", exc_info=True)
        finally:
            self.span_cm.end()


class _StreamResultProxy:
    def __init__(self, stream_result: Any, wrapper: _AgentStreamWrapper):
        self._stream_result = stream_result
        self._wrapper = wrapper

    def __getattr__(self, name: str):
        attr = getattr(self._stream_result, name)

        if callable(attr) and name in ("stream_text", "stream_output"):

            async def wrapped_method(*args, **kwargs):
                result = attr(*args, **kwargs)
                async for item in result:
                    if self._wrapper._first_token_time is None:
                        self._wrapper._first_token_time = time.time()
                    yield item

            return wrapped_method

        return attr


class _DirectStreamWrapper(AbstractAsyncContextManager):
    """Wrapper for model_request_stream. LLM span for leaf model calls, TASK when nested."""

    def __init__(
        self,
        stream_cm: Any,
        span_name: str,
        input_data: Any,
        metadata: Any,
        span_type: SpanTypeAttribute = SpanTypeAttribute.LLM,
        model: Any = None,
    ):
        self.stream_cm = stream_cm
        self.span_name = span_name
        self.input_data = input_data
        self.metadata = metadata
        self.span_type = span_type
        self.model = model
        self.span_cm = None
        self.start_time = None
        self.stream = None
        self._enter_task = None
        self._first_token_time = None
        self._sync_spans = _sync_stream_spans.get()

    async def __aenter__(self):
        self._enter_task = asyncio.current_task()

        self.span_cm = _start_model_request_span(
            self.model, self.span_name, self.input_data or None, self.metadata, self.span_type
        )
        self.span_cm.__enter__()

        self.start_time = time.time()
        if self._sync_spans is not None:
            self._sync_spans[self._finish_span] = contextvars.copy_context()
        try:
            self.stream = await self.stream_cm.__aenter__()
        except BaseException:
            if self._sync_spans is not None:
                self._sync_spans.pop(self._finish_span, None)
            self.span_cm.__exit__(*sys.exc_info())
            raise

        return _DirectStreamIteratorProxy(self.stream, self)

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        try:
            await self.stream_cm.__aexit__(exc_type, exc_val, exc_tb)
        finally:
            self._finish_span()
            if asyncio.current_task() is self._enter_task:
                self.span_cm.unset_current()

        return False

    def _finish_span(self):
        if self._sync_spans is not None and self._sync_spans.pop(self._finish_span, None) is None:
            return
        try:
            if self.stream is not None:
                end_time = time.time()
                delegated = getattr(self.span_cm, "_pydantic_ai_model_delegated", False)
                final_response = None if delegated else _extract_stream_response(self.stream)
                if self.span_type == SpanTypeAttribute.LLM and not delegated:
                    metrics = _extract_response_metrics(
                        final_response, self.start_time, end_time, self._first_token_time
                    )
                    response_metadata = _extract_response_metadata(final_response)
                else:
                    metrics = _wrapper_span_metrics(self.start_time, end_time, self._first_token_time)
                    response_metadata = None
                self.span_cm.log(
                    output=_shape_model_response(final_response), metadata=response_metadata, metrics=metrics
                )
        except Exception:
            logger.debug("Failed to extract Pydantic AI model stream result for tracing", exc_info=True)
        finally:
            self.span_cm.end()


class _DirectStreamIteratorProxy:
    def __init__(self, stream: Any, wrapper: _DirectStreamWrapper):
        self._stream = stream
        self._wrapper = wrapper
        self._iterator = None

    def __getattr__(self, name: str):
        return getattr(self._stream, name)

    def __aiter__(self):
        self._iterator = self._stream.__aiter__() if hasattr(self._stream, "__aiter__") else self._stream
        return self

    async def __anext__(self):
        if self._iterator is None:
            self._iterator = self._stream.__aiter__() if hasattr(self._stream, "__aiter__") else self._stream

        item = await self._iterator.__anext__()
        if self._wrapper._first_token_time is None:
            self._wrapper._first_token_time = time.time()
        return item


class _AgentStreamResultSyncProxy:
    def __init__(
        self,
        stream_result: Any,
        span: Any,
        start_time: float,
        input_data: dict[str, Any],
        tool_trace_token: Any,
        nested_spans: _StreamSpanFinalizers,
    ):
        self._stream_result = stream_result
        self._span = span
        self._start_time = start_time
        self._input_data = input_data
        self._first_token_time = None
        self._tool_trace_token = tool_trace_token
        self._nested_spans = nested_spans
        self._finalized = False

    def __getattr__(self, name: str):
        attr = getattr(self._stream_result, name)

        if callable(attr) and name in (
            "stream_text",
            "stream_output",
            "stream_response",
            "stream_responses",
            "__iter__",
        ):

            def wrapped_method(*args, **kwargs):
                try:
                    for item in attr(*args, **kwargs):
                        if self._first_token_time is None:
                            self._first_token_time = time.time()
                        yield item
                except GeneratorExit:
                    # The result can still be consumed through another iterator or get_output().
                    raise
                except BaseException:
                    self._finalize()
                    raise
                else:
                    self._finalize()

            return wrapped_method

        if callable(attr) and name == "get_output":

            def get_output(*args, **kwargs):
                try:
                    return attr(*args, **kwargs)
                finally:
                    self._finalize()

            return get_output

        return attr

    def _finalize(self):
        if self._finalized:
            return
        self._finalized = True

        try:
            # Consuming a sync stream can finish before Pydantic AI exits the
            # delegated async contexts. Close their spans without closing the provider stream.
            for finish_span, context in reversed(tuple(self._nested_spans.items())):
                context.run(finish_span)

            end_time = time.time()
            _maybe_create_tool_spans_from_messages(self._stream_result)
            _log_agent_result(
                self._span,
                self._input_data,
                self._stream_result,
                _shape_stream_output(self._stream_result),
                _wrapper_span_metrics(self._start_time, end_time, self._first_token_time),
            )
        except Exception:
            logger.debug("Failed to extract Pydantic AI sync stream result for tracing", exc_info=True)
        finally:
            self._span.__exit__(None, None, None)
            try:
                _reset_tool_trace_capture(self._tool_trace_token)
            except ValueError:
                # The last reference can be dropped in a different context.
                pass

    def __del__(self):
        if not getattr(self, "_finalized", True):
            self._finalize()


class _DirectStreamWrapperSync:
    def __init__(self, stream_cm: Any, span_name: str, input_data: Any, metadata: Any):
        self.stream_cm = stream_cm
        self.span_name = span_name
        self.input_data = input_data
        self.metadata = metadata
        self.span_cm = None
        self.start_time = None
        self.stream = None
        self._first_token_time = None

    def __enter__(self):
        self.span_cm = start_span(
            name=self.span_name,
            type=SpanTypeAttribute.TASK,
            input=self.input_data if self.input_data else None,
            metadata=self.metadata,
        )
        self.span_cm.__enter__()

        self.start_time = time.time()
        self.stream = self.stream_cm.__enter__()

        return _DirectStreamIteratorSyncProxy(self.stream, self)

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            if self.span_cm and self.start_time and self.stream:
                end_time = time.time()

                try:
                    final_response = _extract_stream_response(self.stream)
                    output = _shape_model_response(final_response)
                    self.span_cm.log(
                        output=output,
                        metrics=_wrapper_span_metrics(self.start_time, end_time, self._first_token_time),
                    )
                except Exception as e:
                    logger.debug(f"Failed to extract stream output/metrics: {e}")

            self.stream_cm.__exit__(exc_type, exc_val, exc_tb)
        finally:
            if self.span_cm:
                self.span_cm.__exit__(None, None, None)

        return False


class _DirectStreamIteratorSyncProxy:
    def __init__(self, stream: Any, wrapper: _DirectStreamWrapperSync):
        self._stream = stream
        self._wrapper = wrapper
        self._iterator = None

    def __getattr__(self, name: str):
        return getattr(self._stream, name)

    def __iter__(self):
        self._iterator = self._stream.__iter__() if hasattr(self._stream, "__iter__") else self._stream
        return self

    def __next__(self):
        if self._iterator is None:
            self._iterator = self._stream.__iter__() if hasattr(self._stream, "__iter__") else self._stream

        item = self._iterator.__next__()
        if self._wrapper._first_token_time is None:
            self._wrapper._first_token_time = time.time()
        return item


def _extract_tool_call(call_or_validated: Any) -> Any:
    if hasattr(call_or_validated, "call"):
        return call_or_validated.call
    return call_or_validated


def _tool_call_input(call: Any) -> Any:
    try:
        return call.args_as_dict()
    except Exception:
        return getattr(call, "args", None)


async def _process_tool_calls_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
    from pydantic_ai.messages import FunctionToolResultEvent, ToolReturnPart

    state = _tool_trace_state.get()
    calls_by_id = {}
    if state is not None:
        try:
            tool_manager = args[0] if args else kwargs["tool_manager"]
            calls = args[1] if len(args) > 1 else kwargs["tool_calls"]
            for call in calls:
                calls_by_id[call.tool_call_id] = call
                definition = tool_manager.get_tool_def(call.tool_name)
                if definition is not None and definition.kind in ("output", "external"):
                    state.non_execution_call_ids.add(call.tool_call_id)
        except Exception as e:
            logger.debug(f"Failed to classify tool calls for tracing: {e}")

    async with aclosing(wrapped(*args, **kwargs)) as events:
        async for event in events:
            if state is not None and isinstance(event, FunctionToolResultEvent):
                part = event.part
                if isinstance(part, ToolReturnPart) and getattr(part, "outcome", None) == "denied":
                    call = calls_by_id.get(part.tool_call_id)
                    if call is not None and call.tool_name == part.tool_name:
                        state.non_execution_call_ids.add(part.tool_call_id)
                        metadata = {"tool_call_id": part.tool_call_id}
                        _set_tool_approval(metadata, "denied", getattr(part, "answered_by", None))
                        with start_span(
                            name=call.tool_name,
                            type=SpanTypeAttribute.TOOL,
                            input=_tool_call_input(call),
                            metadata=metadata,
                        ):
                            pass
            yield event


def _set_tool_approval(metadata: dict[str, Any], approval: str, answered_by: Any) -> None:
    metadata["tool_approval"] = approval
    # pydantic_ai >= 2.81 records who answered a deferred call (DeferredToolResults.answered_by). It also
    # covers answered external calls, so only record it next to a known approval decision.
    if answered_by is not None:
        metadata["tool_approval_answered_by"] = answered_by


async def _trace_tool_execution(
    call: Any,
    wrapped: Any,
    args: Any,
    kwargs: Any,
    *,
    ctx: Any,
    args_valid: bool = True,
    deferred_is_error: bool = False,
):
    from pydantic_ai.exceptions import ApprovalRequired, CallDeferred

    tool_name = getattr(call, "tool_name", None) or "unknown_tool"
    tool_call_id = getattr(call, "tool_call_id", None)

    input_data = _tool_call_input(call)
    metadata = {"tool_call_id": tool_call_id} if tool_call_id else {}
    if args_valid:
        metadata["tool_outcome"] = "executed"
    if getattr(ctx, "tool_call_approved", False):
        # Private, but the only place the approver exists while the span is open (pydantic_ai's own instrumentation reads it too).
        _set_tool_approval(metadata, "approved", getattr(ctx, "_answered_by", None))

    _mark_tool_span_emitted()
    deferral: CallDeferred | ApprovalRequired | None = None
    with start_span(name=tool_name, type=SpanTypeAttribute.TOOL, input=input_data, metadata=metadata) as tool_span:
        start_time = time.time()
        try:
            result = await wrapped(*args, **kwargs)
        except (CallDeferred, ApprovalRequired) as exc:
            if deferred_is_error:
                raise
            # The tool handed the call back to the caller as DeferredToolRequests.
            # That is control flow, not a tool failure, so the span must not record an error.
            deferral = exc
        end_time = time.time()
        metrics = _timing_metrics(start_time, end_time)
        if deferral is None:
            tool_span.log(output=_shape_tool_output(result), metrics=metrics)
        else:
            if isinstance(deferral, ApprovalRequired):
                kind = "unapproved"
            else:
                kind = "question" if getattr(deferral, "kind", None) == "question" else "external"
            tool_span.log(metadata={"tool_outcome": "deferred", "deferred": kind}, metrics=metrics)
    if deferral is not None:
        try:
            raise deferral
        finally:
            # Break the exception -> traceback -> frame -> deferral reference cycle.
            deferral = None
    return result


async def _tool_manager_execute_tool_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
    from pydantic_ai.exceptions import ApprovalRequired, CallDeferred

    validated = args[0] if args else kwargs.get("validated") or kwargs.get("call")
    call = _extract_tool_call(validated)
    if call is None or isinstance(getattr(validated, "deferral", None), (ApprovalRequired, CallDeferred)):
        return await wrapped(*args, **kwargs)

    ctx = getattr(validated, "ctx", None)
    args_valid = getattr(validated, "args_valid", True)
    if (
        _is_background_tools_run(ctx)
        and getattr(instance, "root_capability", None) is not None
        and args_valid
        and validated.tool.tool_def.kind not in ("output", "external")
    ):
        # Only the lifecycle hook sees the actual execution, not the pending receipt.
        _mark_tool_span_emitted()
        return await wrapped(*args, **kwargs)
    return await _trace_tool_execution(call, wrapped, args, kwargs, ctx=ctx, args_valid=args_valid)


def _is_background_tools_run(ctx: Any) -> bool:
    run_id = _background_tools_run_id.get()
    return run_id is not None and getattr(ctx, "run_id", None) == run_id


async def _background_tools_run_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
    ctx = args[0] if args else kwargs.get("ctx")
    token = _background_tools_run_id.set(getattr(ctx, "run_id", None))
    try:
        return await wrapped(*args, **kwargs)
    finally:
        _background_tools_run_id.reset(token)


async def _background_tool_execution_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any):
    ctx = args[1] if len(args) > 1 else kwargs.get("ctx")
    call = args[2] if len(args) > 2 else kwargs.get("call")
    if call is None or not _is_background_tools_run(ctx):
        return await wrapped(*args, **kwargs)
    backgrounded_call = getattr(sys.modules.get(_BACKGROUND_TOOLS_CAPABILITY_MODULE), "_backgrounded_call", None)
    return await _trace_tool_execution(
        call,
        wrapped,
        args,
        kwargs,
        ctx=ctx,
        deferred_is_error=backgrounded_call is not None and backgrounded_call.get() is call,
    )


def _create_tool_spans_from_messages(result: Any) -> None:
    # Reconstruct TOOL-type spans from tool call/return message parts, using
    # ModelResponse/ModelRequest timestamps to position spans in the trace.
    try:
        _create_tool_spans_from_messages_impl(result)
    except Exception as e:
        logger.debug(f"Failed to reconstruct tool spans from messages: {e}")


def _create_tool_spans_from_messages_impl(result: Any) -> None:
    from pydantic_ai.messages import ToolCallPart, ToolReturnPart

    try:
        from pydantic_ai._tool_status import TOOL_STATUS_TEXTS
    except ImportError:
        TOOL_STATUS_TEXTS = {"Final result processed.", "Tool not executed - a final result was already processed."}

    state = _tool_trace_state.get()
    pending_calls: dict[tuple[str, str], tuple[Any, float | None]] = {}
    for msg in result.new_messages():
        if not hasattr(msg, "parts"):
            continue
        msg_ts = _msg_timestamp(msg)
        for part in msg.parts:
            if not isinstance(part, (ToolCallPart, ToolReturnPart)) or not part.tool_call_id:
                continue

            tool_name, tool_call_id = part.tool_name, part.tool_call_id
            if state is not None and tool_call_id in state.non_execution_call_ids:
                continue
            key = (tool_name, tool_call_id)
            if isinstance(part, ToolCallPart):
                pending_calls[key] = (part, msg_ts)
                continue
            matched_call = pending_calls.pop(key, None)
            if matched_call is None:
                continue

            outcome = getattr(part, "outcome", "success")
            if outcome not in ("success", "denied"):
                continue
            if outcome == "success" and isinstance(part.content, str) and part.content in TOOL_STATUS_TEXTS:
                continue

            call, call_ts = matched_call
            metadata = {"tool_outcome": "reconstructed", "tool_call_id": tool_call_id}
            if outcome == "denied":
                _set_tool_approval(metadata, "denied", getattr(part, "answered_by", None))

            with start_span(
                name=tool_name,
                type=SpanTypeAttribute.TOOL,
                input=_tool_call_input(call),
                start_time=call_ts,
                metadata=metadata,
            ) as tool_span:
                metrics = {}
                if call_ts is not None:
                    metrics["start"] = call_ts
                if msg_ts is not None:
                    metrics["end"] = msg_ts
                if call_ts is not None and msg_ts is not None:
                    metrics["duration"] = max(0, msg_ts - call_ts)
                if outcome == "success":
                    tool_span.log(output=_shape_tool_output(part.content))
                if metrics:
                    tool_span.log(metrics=metrics)
                tool_span.end(end_time=msg_ts)


def _msg_timestamp(msg: Any) -> float | None:
    ts = getattr(msg, "timestamp", None)
    if ts is None:
        return None
    try:
        return ts.timestamp()  # datetime → float
    except Exception:
        return None


_MISSING = object()
_MESSAGE_FIELDS = (
    "kind",
    "role",
    "timestamp",
    "state",
    "instructions",
    "run_id",
    "conversation_id",
    "metadata",
)
_PART_FIELDS = ("kind", "part_kind", "tool_name", "tool_call_id", "timestamp", "dynamic_ref", "id", "args")
_RESPONSE_FIELDS = (
    "kind",
    "model_name",
    "timestamp",
    "usage",
    "provider_response_id",
    "provider_details",
    "state",
    "provider_name",
    "provider_url",
    "finish_reason",
    "run_id",
    "conversation_id",
)

# Agent.run / run_sync / run_stream / run_stream_events / to_cli_sync kwargs we
# pass through to the span. Allowlisted so future pydantic_ai versions can add
# kwargs (including secrets like `deps` or callables like `event_stream_handler`)
# without them silently landing in spans.
_AGENT_INPUT_ALLOWLIST = (
    "output_type",
    "message_history",
    "deferred_tool_results",
    "instructions",
    "model_settings",
    "usage_limits",
    "toolsets",
    "retries",
    "capabilities",
    "spec",
    "conversation_id",
    "compact",
    "prog_name",
)

# Tool definitions are captured from the prepared request on the model span.
_DIRECT_MODEL_REQUEST_PARAMETER_FIELDS = (
    "output_mode",
    "output_object",
    "prompted_output_template",
    "allow_text_output",
    "allow_image_output",
    "thinking",
    "cache",
)


def _shape_user_prompt(user_prompt: Any) -> Any:
    if user_prompt is None or isinstance(user_prompt, str):
        return user_prompt

    if isinstance(user_prompt, list):
        if not any(_has_binary_leaf(part) for part in user_prompt):
            return user_prompt
        return [_shape_content_part(part) for part in user_prompt]

    return _shape_content_part(user_prompt)


def _shape_messages(messages: Any) -> Any:
    if not messages:
        return []
    return [_shape_message(message) for message in messages]


def _has_binary_leaf(part: Any) -> bool:
    if part is None or isinstance(part, str):
        return False
    if isinstance(part, list):
        return any(_has_binary_leaf(item) for item in part)
    if _field_value(part, "kind") == "binary":
        return True
    content = _field_value(part, "content")
    if content is _MISSING:
        return False
    return _has_binary_leaf(content)


def _shape_message(message: Any) -> Any:
    parts = _field_value(message, "parts")
    if not parts:
        return message
    if not any(_has_binary_leaf(part) for part in parts):
        # Let Braintrust's serializer preserve every field unless binary content needs
        # materializing. In particular, this keeps newer pydantic_ai fields intact.
        return message
    return _shape_object(
        message, fields=_MESSAGE_FIELDS, overrides={"parts": [_shape_content_part(part) for part in parts]}
    )


def _shape_content_part(part: Any) -> Any:
    if part is None or isinstance(part, str):
        return part

    attachment_payload = _shape_binary_content(part)
    if attachment_payload is not None:
        return attachment_payload

    content = _field_value(part, "content")
    if content is _MISSING:
        return part

    shaped_content = content
    if _has_binary_leaf(content):
        shaped_content = (
            [_shape_content_part(item) for item in content]
            if isinstance(content, list)
            else _shape_content_part(content)
        )
    return _shape_object(part, fields=_PART_FIELDS, overrides={"content": shaped_content})


def _shape_binary_content(part: Any) -> dict[str, Any] | None:
    if _field_value(part, "kind") != "binary":
        return None

    data = _field_value(part, "data")
    media_type = _field_value(part, "media_type")
    if data is _MISSING or media_type is _MISSING:
        return None

    resolved_attachment = _materialize_attachment(data, mime_type=media_type)
    if resolved_attachment is None:
        return None

    return {
        "type": "binary",
        "attachment": resolved_attachment.attachment,
        "media_type": resolved_attachment.mime_type,
    }


def _shape_tool_output(output: Any) -> Any:
    """Materialize binary content in the logged copy of a tool result."""
    from pydantic_ai.messages import BinaryContent, ToolReturn

    ancestors: set[int] = set()

    def shape_content(value: Any) -> Any:
        if isinstance(value, BinaryContent):
            return _shape_binary_content(value) or value
        if not isinstance(value, (list, tuple)):
            return value

        identity = id(value)
        if identity in ancestors or len(ancestors) >= _MAX_TOOL_OUTPUT_DEPTH:
            return value

        ancestors.add(identity)
        try:
            shaped = None
            for index, item in enumerate(value):
                shaped_item = shape_content(item)
                if shaped_item is not item:
                    if shaped is None:
                        shaped = list(value)
                    shaped[index] = shaped_item
            return value if shaped is None else shaped
        finally:
            ancestors.remove(identity)

    try:
        if not isinstance(output, ToolReturn):
            return shape_content(output)

        return_value = shape_content(output.return_value)
        content = shape_content(output.content)
        if return_value is output.return_value and content is output.content:
            return output

        shaped_output = {item.name: getattr(output, item.name) for item in dataclasses.fields(output)}
        shaped_output.update(return_value=return_value, content=content)
        return shaped_output
    except Exception:
        logger.debug("Failed to shape binary tool output", exc_info=True)
        return output


def _shape_object(value: Any, *, fields: tuple[str, ...], overrides: dict[str, Any]) -> dict[str, Any]:
    shaped = {}
    for field in fields:
        field_value = _field_value(value, field)
        if field_value is not _MISSING:
            shaped[field] = field_value
    shaped.update(overrides)
    return shaped


def _field_value(value: Any, field: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(field, _MISSING)
    return getattr(value, field, _MISSING)


def _shape_result_output(result: Any) -> Any:
    if not result:
        return None

    output_dict = {}

    if hasattr(result, "output"):
        output_dict["output"] = result.output

    if hasattr(result, "response"):
        output_dict["response"] = _shape_model_response(result.response)

    return output_dict if output_dict else result


def _shape_stream_output(stream_result: Any) -> Any:
    if not stream_result:
        return None

    output_dict = {}

    if hasattr(stream_result, "response"):
        output_dict["response"] = _shape_model_response(stream_result.response)

    return output_dict if output_dict else None


def _shape_model_response(response: Any) -> Any:
    if not response:
        return None

    parts = _field_value(response, "parts")
    if parts is _MISSING:
        return response
    if not any(_has_binary_leaf(part) for part in parts):
        return response
    return _shape_object(
        response,
        fields=_RESPONSE_FIELDS,
        overrides={"parts": [_shape_content_part(part) for part in parts]},
    )


def _extract_model_info_from_model_instance(model: Any) -> tuple[str | None, str | None]:
    if not model:
        return None, None

    if isinstance(model, str):
        return _parse_model_string(model)

    if hasattr(model, "model_name"):
        model_name = model.model_name
        if provider := getattr(model, "system", None):
            return model_name, provider

        class_name = type(model).__name__
        provider = None
        if "OpenAI" in class_name:
            provider = "openai"
        elif "Anthropic" in class_name:
            provider = "anthropic"
        elif "GoogleCloud" in class_name:
            provider = "google-cloud"
        elif "Google" in class_name:
            provider = "google"
        elif "Gemini" in class_name:
            provider = "gemini"
        elif "Groq" in class_name:
            provider = "groq"
        elif "Mistral" in class_name:
            provider = "mistral"
        elif "VertexAI" in class_name:
            provider = "vertexai"
        elif "Xai" in class_name or "XAI" in class_name:
            provider = "xai"

        return model_name, provider

    if hasattr(model, "name"):
        return _parse_model_string(model.name)

    return None, None


def _extract_model_info(agent: Any) -> tuple[str | None, str | None]:
    if not hasattr(agent, "model"):
        return None, None

    return _extract_model_info_from_model_instance(agent.model)


_MODEL_SETTINGS_KEYS = (
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "stop_sequences",
    "parallel_tool_calls",
    "tool_choice",
    "logit_bias",
    "thinking",
    "openai_reasoning_effort",
    "openai_reasoning_mode",
    "openai_reasoning_summary",
    "openai_text_verbosity",
    "openai_logprobs",
    "openai_top_logprobs",
    "openai_service_tier",
    "openai_store",
    "openai_truncation",
    "openai_background",
    "openai_prompt_cache_retention",
    "openai_prompt_cache_options",
    "anthropic_thinking",
    "anthropic_effort",
    "anthropic_cache_instructions",
    "anthropic_cache_messages",
    "anthropic_cache_tool_definitions",
    "google_thinking_config",
    "google_safety_settings",
)


def _select_model_settings(settings: Any) -> dict[str, Any] | None:
    if not isinstance(settings, Mapping):
        return None
    return {key: settings[key] for key in _MODEL_SETTINGS_KEYS if key in settings}


def _build_model_metadata(model_name: str | None, provider: str | None, model_settings: Any = None) -> dict[str, Any]:
    metadata = {}
    if model_name:
        metadata["model"] = model_name
    if provider:
        metadata["provider"] = provider
    if selected := _select_model_settings(model_settings):
        metadata["model_settings"] = selected
    return metadata


def _parse_model_string(model: Any) -> tuple[str | None, str | None]:
    """Parse pydantic_ai's "provider:model-name" string form."""
    if not model:
        return None, None

    model_str = str(model)

    if ":" in model_str:
        parts = model_str.split(":", 1)
        return parts[1], parts[0]  # (model_name, provider)

    return model_str, None


def _wrapper_span_metrics(
    start_time: float, end_time: float, first_token_time: float | None = None
) -> dict[str, float]:
    # Wrapper spans must NOT log tokens/cost — the leaf `chat <model>` owns them,
    # and trace-tree rollup would double-count at every wrapper ancestor.
    metrics: dict[str, float] = {
        "start": start_time,
        "end": end_time,
        "duration": end_time - start_time,
    }
    if first_token_time is not None:
        metrics["time_to_first_token"] = first_token_time - start_time
    return metrics


def _extract_response_metrics(
    response: Any, start_time: float, end_time: float, first_token_time: float | None = None
) -> dict[str, float] | None:
    metrics: dict[str, float] = {}

    metrics["start"] = start_time
    metrics["end"] = end_time
    metrics["duration"] = end_time - start_time

    if first_token_time:
        metrics["time_to_first_token"] = first_token_time - start_time

    usage = getattr(response, "usage", None)
    metrics.update(_metered_duration_metrics(getattr(usage, "__dict__", {}).get("audio_seconds")))
    if usage:
        if hasattr(usage, "input_tokens") and usage.input_tokens is not None:
            metrics["prompt_tokens"] = float(usage.input_tokens)

        if hasattr(usage, "output_tokens") and usage.output_tokens is not None:
            metrics["completion_tokens"] = float(usage.output_tokens)

        if hasattr(usage, "total_tokens") and usage.total_tokens is not None:
            metrics["tokens"] = float(usage.total_tokens)

        if hasattr(usage, "cache_read_tokens") and usage.cache_read_tokens is not None:
            metrics["prompt_cached_tokens"] = float(usage.cache_read_tokens)

        if hasattr(usage, "cache_write_tokens") and usage.cache_write_tokens is not None:
            metrics["prompt_cache_creation_tokens"] = float(usage.cache_write_tokens)

        if hasattr(usage, "input_audio_tokens") and usage.input_audio_tokens is not None:
            metrics["prompt_audio_tokens"] = float(usage.input_audio_tokens)

        cached_audio = _reported_cached_audio_tokens(usage)
        if cached_audio is not None:
            metrics["prompt_cached_audio_tokens"] = cached_audio

        if hasattr(usage, "output_audio_tokens") and usage.output_audio_tokens is not None:
            metrics["completion_audio_tokens"] = float(usage.output_audio_tokens)

        # Prefer normalized reasoning usage; older versions use provider-specific details.
        reasoning = getattr(usage, "output_reasoning_tokens", None)
        details = getattr(usage, "details", None)
        if isinstance(details, dict):
            if reasoning is None:
                reasoning = next(
                    (
                        details[key]
                        for key in ("reasoning_tokens", "thinking_tokens", "thoughts_tokens")
                        if details.get(key) is not None
                    ),
                    None,
                )
            cached = details.get("cached_tokens")
            if cached is not None:
                metrics["prompt_cached_tokens"] = float(cached)
        if reasoning is not None:
            metrics["completion_reasoning_tokens"] = float(reasoning)

    return metrics if metrics else None


def _reported_cached_audio_tokens(usage: Any) -> int | None:
    count = getattr(usage, "__dict__", {}).get("cache_audio_read_tokens")
    if type(count) is not int or count < 0:
        return None
    # Older RequestUsage dataclasses populate all defaults on the instance.
    dataclass_options = getattr(type(usage), "__dataclass_params__", None)
    return None if count == 0 and getattr(dataclass_options, "init", False) else count


def _extract_response_metadata(response: Any) -> dict[str, Any] | None:
    usage = getattr(response, "usage", None)
    usage_fields = getattr(usage, "__dict__", {})
    audio_fields = {"audio_seconds": usage_fields["audio_seconds"]} if "audio_seconds" in usage_fields else {}
    if (cached_audio := _reported_cached_audio_tokens(usage)) is not None:
        audio_fields["cache_audio_read_tokens"] = cached_audio
    native_metadata = {"contrib.pydantic_ai.usage": audio_fields} if audio_fields else {}
    if audio_fields and (response_id := getattr(response, "provider_response_id", None)):
        native_metadata["contrib.pydantic_ai.provider_response_id"] = response_id

    details = getattr(usage, "details", None)
    if isinstance(details, Mapping) and (web_search_requests := details.get("web_search_requests")) is not None:
        native_metadata["pydantic_ai_usage"] = {"web_search_requests": web_search_requests}
    return native_metadata or None


class _ContextPropagatingAsyncContextManager(AbstractAsyncContextManager):
    def __init__(self, cm: Any, ctx: contextvars.Context):
        self._cm = cm
        self._ctx = ctx
        self._tokens: list[tuple[contextvars.ContextVar[Any], contextvars.Token[Any]]] = []
        state = _internal_get_global_state()
        self._background_logger = getattr(state._override_bg_logger, "logger", None)
        self._previous_background_logger: Any = None
        self._background_logger_applied = False

    def _apply_context(self) -> None:
        self._tokens = [(var, var.set(value)) for var, value in self._ctx.items()]
        if self._background_logger is not None:
            state = _internal_get_global_state()
            self._previous_background_logger = getattr(state._override_bg_logger, "logger", None)
            state._override_bg_logger.logger = self._background_logger
            self._background_logger_applied = True

    def _reset_context(self) -> None:
        if self._background_logger_applied:
            state = _internal_get_global_state()
            state._override_bg_logger.logger = self._previous_background_logger
            self._background_logger_applied = False
        while self._tokens:
            var, token = self._tokens.pop()
            var.reset(token)

    async def __aenter__(self) -> Any:
        self._apply_context()
        try:
            return await self._cm.__aenter__()
        except BaseException:
            self._reset_context()
            raise

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Any:
        try:
            return await self._cm.__aexit__(exc_type, exc_val, exc_tb)
        finally:
            self._reset_context()


def _sync_stream_bridge_init_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> None:
    # Propagate Braintrust context into Pydantic AI's SyncStreamBridge portal thread.
    ctx = contextvars.copy_context()
    if args:
        args = (_ContextPropagatingAsyncContextManager(args[0], ctx), *args[1:])
    elif "cm" in kwargs:
        kwargs = {**kwargs, "cm": _ContextPropagatingAsyncContextManager(kwargs["cm"], ctx)}
    return wrapped(*args, **kwargs)


def _create_start_producer_wrapper():
    # StreamedResponseSync._start_producer spawns a thread that doesn't inherit contextvars.
    # Propagate Braintrust context so nested instrumentation nests spans correctly.

    def wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> None:
        ctx = contextvars.copy_context()
        original_async_producer = instance._async_producer

        def _context_wrapped_async_producer() -> None:
            ctx.run(original_async_producer)

        instance._async_producer = _context_wrapped_async_producer
        try:
            return wrapped(*args, **kwargs)
        finally:
            instance._async_producer = original_async_producer

    return wrapper


def _shape_type(obj: Any) -> Any:
    if isinstance(obj, (list, tuple)):
        return [_shape_type(item) for item in obj]

    # Pydantic AI's output wrappers: ToolOutput, NativeOutput, PromptedOutput, TextOutput.
    if hasattr(obj, "output"):
        wrapper_info = {"wrapper": type(obj).__name__}
        if hasattr(obj, "name") and obj.name:
            wrapper_info["name"] = obj.name
        if hasattr(obj, "description") and obj.description:
            wrapper_info["description"] = obj.description
        wrapper_info["output"] = _shape_type(obj.output)
        return wrapper_info

    if inspect.isclass(obj):
        try:
            from pydantic import BaseModel

            if issubclass(obj, BaseModel):
                return obj.model_json_schema()
        except (ImportError, AttributeError, TypeError):
            pass

        return obj.__name__

    if hasattr(obj, "__name__"):
        return obj.__name__

    return obj


def _build_agent_input_and_metadata(args: Any, kwargs: Any, instance: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    input_data: dict[str, Any] = {}

    user_prompt = args[0] if len(args) > 0 else kwargs.get("user_prompt")
    if user_prompt is not None:
        input_data["user_prompt"] = _shape_user_prompt(user_prompt)

    for key in _AGENT_INPUT_ALLOWLIST:
        if key not in kwargs:
            continue
        value = kwargs[key]
        if value is None:
            input_data[key] = None
        elif key == "message_history":
            input_data[key] = _shape_messages(value)
        elif key == "model_settings":
            input_data[key] = _select_model_settings(value)
        elif key in ("output_type", "toolsets"):
            input_data[key] = _shape_type(value)
        else:
            input_data[key] = value

    conversation = kwargs.get("conversation")
    if conversation is not None:
        try:
            # Use the existing normalizer fields after delegated kwargs have logged their None defaults.
            input_data.update(
                _shape_object(
                    conversation,
                    fields=("conversation_id",),
                    overrides={"message_history": _shape_messages(_field_value(conversation, "messages"))},
                )
            )
        except Exception as e:
            logger.debug(f"Failed to extract conversation for tracing: {e}")

    if "model" in kwargs:
        model_name, provider = _extract_model_info_from_model_instance(kwargs["model"])
    else:
        model_name, provider = _extract_model_info(instance)

    agent_model_settings = None
    if "model_settings" not in kwargs and hasattr(instance, "model_settings") and instance.model_settings is not None:
        agent_model_settings = instance.model_settings

    metadata = _build_model_metadata(model_name, provider, agent_model_settings)

    if "name" not in kwargs and hasattr(instance, "name") and instance.name is not None:
        metadata["agent_name"] = instance.name

    if "end_strategy" not in kwargs and hasattr(instance, "end_strategy") and instance.end_strategy is not None:
        metadata["end_strategy"] = str(instance.end_strategy)

    if "output_type" not in kwargs and hasattr(instance, "output_type") and instance.output_type is not None:
        try:
            metadata["output_type"] = _shape_type(instance.output_type)
        except Exception as e:
            logger.debug(f"Failed to extract output_type from agent: {e}")

    # Toolsets on the agent go in input (not metadata) because agent.run() accepts them too.
    if "toolsets" not in kwargs and hasattr(instance, "toolsets"):
        try:
            toolsets = instance.toolsets
            if toolsets:
                input_data["toolsets"] = [_shape_toolset(ts) for ts in toolsets]
        except Exception as e:
            logger.debug(f"Failed to extract toolsets from agent: {e}")

    # Accessing `_system_prompts` is private API; guard against removal.
    if "system_prompt" not in kwargs:
        try:
            if hasattr(instance, "_system_prompts") and instance._system_prompts:
                input_data["system_prompt"] = "\n\n".join(instance._system_prompts)
        except Exception as e:
            logger.debug(f"Failed to extract system_prompt from agent: {e}")

    return input_data, metadata


def _shape_toolset(ts: Any) -> dict[str, Any]:
    ts_info: dict[str, Any] = {
        "id": getattr(ts, "id", type(ts).__name__),
        "label": getattr(ts, "label", None),
    }
    tools_dict = getattr(ts, "tools", None)
    if tools_dict:
        tools_list = []
        for tool_name, tool_obj in tools_dict.items():
            tool_dict: dict[str, Any] = {"name": tool_name}
            description = getattr(tool_obj, "description", None)
            if description:
                tool_dict["description"] = description
            function_schema = getattr(tool_obj, "function_schema", None)
            json_schema = getattr(function_schema, "json_schema", None) if function_schema is not None else None
            if json_schema is not None:
                tool_dict["parameters"] = json_schema
            tools_list.append(tool_dict)
        ts_info["tools"] = tools_list
    return ts_info


def _build_direct_model_input_and_metadata(args: Any, kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    input_data: dict[str, Any] = {}

    model = args[0] if len(args) > 0 else kwargs.get("model")
    if model is not None:
        input_data["model"] = str(model)

    messages = args[1] if len(args) > 1 else kwargs.get("messages", [])
    if messages:
        input_data["messages"] = _shape_messages(messages)

    if "model_settings" in kwargs:
        input_data["model_settings"] = _select_model_settings(kwargs["model_settings"])
    if "model_request_parameters" in kwargs:
        parameters = kwargs["model_request_parameters"]
        input_data["model_request_parameters"] = (
            _shape_object(parameters, fields=_DIRECT_MODEL_REQUEST_PARAMETER_FIELDS, overrides={})
            if parameters is not None
            else None
        )

    model_name, provider = _parse_model_string(model)
    metadata = _build_model_metadata(model_name, provider)

    return input_data, metadata
