"""Tracing helpers for the Instructor integration.

The Instructor integration emits a single ``task``-typed parent span per
``Instructor.create*`` call.  It does **not** emit ``llm``-typed spans —
the existing provider integrations (OpenAI / Anthropic / Cohere / …) own
LLM telemetry on the underlying ``client.chat.completions.create`` /
``client.messages.create`` call that Instructor invokes internally.
Putting token / usage metrics on this parent span would double-count
against those provider children in dashboard aggregations.

Parent span shape:

- ``type``  : ``task``
- ``name``  : ``instructor.create`` (or ``.create_with_completion`` etc.)
- ``input`` : ``{"response_model": <name>, "mode": <str>, "messages": [...]}``
- ``output``: the extracted Pydantic model (or list of models for
  iterable helpers). Partial helpers log only their final snapshot. This is
  Instructor's product and is not present on any provider child span.
- ``metadata``: ``model``, ``provider``, ``response_model`` (class name),
  ``mode``, ``max_retries``, ``retry_count``, ``validation_errors``.  The
  ``model`` / ``provider`` pair carries attribution for the framework span
  per the SKILL "framework delegates transport" rule; the provider child
  span still owns token accounting.
- ``metrics``: empty.  Token usage stays on the provider child span.
"""

import inspect
import logging
from collections.abc import AsyncIterator, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from braintrust.logger import start_span as _bt_start_span
from braintrust.span_types import SpanTypeAttribute


_INSTRUMENTATION = "instructor-auto"


def start_span(*args, **kwargs):
    internal = dict(kwargs.get("internal") or {})
    internal.setdefault("instrumentation", _INSTRUMENTATION)
    kwargs["internal"] = internal
    return _bt_start_span(*args, **kwargs)


log = logging.getLogger(__name__)


# Hooks moved to ``instructor.core.hooks`` in 1.10+; both paths still work in
# 1.x.  Prefer the canonical path and fall back to the deprecated alias.
try:
    from instructor.core.hooks import HookName  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - older instructor
    try:
        from instructor.hooks import HookName  # type: ignore[import-not-found]
    except ImportError:  # pragma: no cover - instructor missing
        HookName = None  # type: ignore[assignment]


def _response_model_name(model: Any) -> str | None:
    """Return a short name for the response model, suitable as metadata."""
    if model is None:
        return None
    if isinstance(model, type):
        return model.__name__
    # Iterable[Person] / Partial[Person] expose __args__
    inner = getattr(model, "__args__", None)
    if inner:
        first = inner[0]
        if isinstance(first, type):
            return first.__name__
    return repr(model)


def _mode_name(instance: Any) -> str | None:
    """Read the configured Instructor mode from the client instance."""
    mode = getattr(instance, "mode", None)
    if mode is None:
        return None
    return getattr(mode, "name", None) or str(mode)


def _provider_name(instance: Any) -> str | None:
    """Read the underlying provider ("openai", "anthropic", ...) from the client.

    Instructor exposes a ``Provider`` enum on every ``Instructor`` /
    ``AsyncInstructor`` instance whose ``value`` is exactly the short provider
    string we want for ``metadata.provider``.  Fall back to the enum ``name``
    lowercased for older builds that only expose the name.
    """
    provider = getattr(instance, "provider", None)
    if provider is None:
        return None
    value = getattr(provider, "value", None)
    if isinstance(value, str) and value:
        return value
    name = getattr(provider, "name", None)
    if isinstance(name, str) and name:
        return name.lower()
    return None


def _model_name(kwargs: Any, instance: Any) -> str | None:
    """Pull the underlying model name from call kwargs (or the client default)."""
    model = kwargs.get("model") if isinstance(kwargs, dict) else None
    if isinstance(model, str) and model:
        return model
    default = getattr(instance, "default_model", None)
    if isinstance(default, str) and default:
        return default
    return None


def _max_retries_value(max_retries: Any) -> Any:
    """Normalize Instructor's ``max_retries`` argument for metadata logging.

    ``max_retries`` may be an ``int`` or a ``tenacity.Retrying`` /
    ``AsyncRetrying`` instance.  Log the int directly; for Retrying objects
    extract a stop attempt number when one is configured, otherwise log the
    repr so users can see what was passed.
    """
    if isinstance(max_retries, int):
        return max_retries
    stop = getattr(max_retries, "stop", None)
    max_attempt = getattr(stop, "max_attempt_number", None)
    if isinstance(max_attempt, int):
        return max_attempt
    return repr(max_retries)


def _extract_output(result: Any) -> Any:
    """Return the Instructor-produced model while leaving serialization to Braintrust."""
    if isinstance(result, tuple) and len(result) == 2:
        # create_with_completion returns (model, raw_completion). The model is
        # Instructor's output; provider integrations own the raw completion span.
        return result[0]
    if isinstance(result, list):
        return [_extract_output(item) for item in result]
    return result


def _get_call_arg(args: Any, kwargs: Any, name: str, position: int, default: Any = None) -> Any:
    return kwargs.get(name, args[position] if len(args) > position else default)


def _call_details(instance: Any, args: Any, kwargs: Any, *, messages_first: bool):
    model_position, messages_position = (1, 0) if messages_first else (0, 1)
    response_model = _get_call_arg(args, kwargs, "response_model", model_position)
    span_input = {
        "response_model": _response_model_name(response_model),
        "mode": _mode_name(instance),
        "messages": _get_call_arg(args, kwargs, "messages", messages_position),
    }
    return response_model, span_input, _get_call_arg(args, kwargs, "max_retries", 2, 3)


def _build_metadata(
    *,
    response_model: Any,
    instance: Any,
    kwargs: Any,
    max_retries: Any,
    retry_count: int,
    validation_errors: list[str],
) -> dict[str, Any]:
    return {
        "model": _model_name(kwargs, instance),
        "provider": _provider_name(instance),
        "response_model": _response_model_name(response_model),
        "mode": _mode_name(instance),
        "max_retries": _max_retries_value(max_retries),
        "retry_count": retry_count,
        "validation_errors": list(validation_errors),
    }


class _CallTracker:
    """Per-call hook listeners that count retries and capture validation errors.

    Instructor emits ``PARSE_ERROR`` on every Pydantic validation failure that
    triggers a retry, and ``COMPLETION_RESPONSE`` after every successful
    underlying provider call.  Registering listeners on the client's existing
    ``hooks`` object lets us observe retry behavior without touching the
    retry loop itself; the listeners are removed in ``finally`` so per-call
    state never leaks across calls.
    """

    def __init__(self, instance: Any) -> None:
        self.instance = instance
        self.validation_errors: list[str] = []
        self._hooks = getattr(instance, "hooks", None)
        self._registered: list[tuple[Any, Any]] = []

    def __enter__(self) -> "_CallTracker":
        if self._hooks is None or HookName is None:
            return self

        def _on_parse_error(error: Any) -> None:
            self.validation_errors.append(str(error))

        try:
            self._hooks.on(HookName.PARSE_ERROR, _on_parse_error)
            self._registered.append((HookName.PARSE_ERROR, _on_parse_error))
        except Exception:  # pragma: no cover - defensive
            log.debug("braintrust instructor: hooks.on failed", exc_info=True)
        return self

    def __exit__(self, *exc_info: Any) -> None:
        if self._hooks is None:
            return
        for event, handler in self._registered:
            try:
                self._hooks.off(event, handler)
            except Exception:  # pragma: no cover - defensive
                log.debug("braintrust instructor: hooks.off failed", exc_info=True)
        self._registered.clear()

    @property
    def retry_count(self) -> int:
        return len(self.validation_errors)


def _make_sync_wrapper(span_name: str, *, messages_first: bool = False):
    def _wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
        response_model, span_input, max_retries = _call_details(instance, args, kwargs, messages_first=messages_first)
        with (
            _CallTracker(instance) as tracker,
            start_span(
                name=span_name,
                type=SpanTypeAttribute.TASK,
                input=span_input,
            ) as span,
        ):
            try:
                result = wrapped(*args, **kwargs)
            except Exception as exc:
                span.log(
                    error=exc,
                    metadata=_build_metadata(
                        response_model=response_model,
                        instance=instance,
                        kwargs=kwargs,
                        max_retries=max_retries,
                        retry_count=tracker.retry_count,
                        validation_errors=tracker.validation_errors,
                    ),
                )
                raise
            span.log(
                output=_extract_output(result),
                metadata=_build_metadata(
                    response_model=response_model,
                    instance=instance,
                    kwargs=kwargs,
                    max_retries=max_retries,
                    retry_count=tracker.retry_count,
                    validation_errors=tracker.validation_errors,
                ),
            )
            return result

    return _wrapper


def _make_async_wrapper(span_name: str, *, messages_first: bool = False):
    async def _wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
        response_model, span_input, max_retries = _call_details(instance, args, kwargs, messages_first=messages_first)
        with (
            _CallTracker(instance) as tracker,
            start_span(
                name=span_name,
                type=SpanTypeAttribute.TASK,
                input=span_input,
            ) as span,
        ):
            try:
                result = await wrapped(*args, **kwargs)
            except Exception as exc:
                span.log(
                    error=exc,
                    metadata=_build_metadata(
                        response_model=response_model,
                        instance=instance,
                        kwargs=kwargs,
                        max_retries=max_retries,
                        retry_count=tracker.retry_count,
                        validation_errors=tracker.validation_errors,
                    ),
                )
                raise
            span.log(
                output=_extract_output(result),
                metadata=_build_metadata(
                    response_model=response_model,
                    instance=instance,
                    kwargs=kwargs,
                    max_retries=max_retries,
                    retry_count=tracker.retry_count,
                    validation_errors=tracker.validation_errors,
                ),
            )
            return result

    return _wrapper


def _make_sync_iterable_wrapper(span_name: str, *, messages_first: bool = False, final_only: bool = False):
    def _wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
        response_model, span_input, max_retries = _call_details(instance, args, kwargs, messages_first=messages_first)

        def _iterate() -> Iterator[Any]:
            output = []
            with (
                _CallTracker(instance) as tracker,
                start_span(
                    name=span_name,
                    type=SpanTypeAttribute.TASK,
                    input=span_input,
                ) as span,
            ):
                try:
                    result = wrapped(*args, **kwargs)
                    for item in result:
                        extracted = _extract_output(item)
                        if final_only:
                            output = extracted
                        else:
                            output.append(extracted)
                        yield item
                except Exception as exc:
                    span.log(
                        error=exc,
                        metadata=_build_metadata(
                            response_model=response_model,
                            instance=instance,
                            kwargs=kwargs,
                            max_retries=max_retries,
                            retry_count=tracker.retry_count,
                            validation_errors=tracker.validation_errors,
                        ),
                    )
                    raise
                span.log(
                    output=output,
                    metadata=_build_metadata(
                        response_model=response_model,
                        instance=instance,
                        kwargs=kwargs,
                        max_retries=max_retries,
                        retry_count=tracker.retry_count,
                        validation_errors=tracker.validation_errors,
                    ),
                )

        return _iterate()

    return _wrapper


def _make_async_iterable_wrapper(span_name: str, *, messages_first: bool = False, final_only: bool = False):
    def _wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
        response_model, span_input, max_retries = _call_details(instance, args, kwargs, messages_first=messages_first)

        async def _iterate() -> AsyncIterator[Any]:
            output = []
            with (
                _CallTracker(instance) as tracker,
                start_span(
                    name=span_name,
                    type=SpanTypeAttribute.TASK,
                    input=span_input,
                ) as span,
            ):
                try:
                    result = wrapped(*args, **kwargs)
                    if inspect.isawaitable(result):
                        result = await result
                    async for item in result:
                        extracted = _extract_output(item)
                        if final_only:
                            output = extracted
                        else:
                            output.append(extracted)
                        yield item
                except Exception as exc:
                    span.log(
                        error=exc,
                        metadata=_build_metadata(
                            response_model=response_model,
                            instance=instance,
                            kwargs=kwargs,
                            max_retries=max_retries,
                            retry_count=tracker.retry_count,
                            validation_errors=tracker.validation_errors,
                        ),
                    )
                    raise
                span.log(
                    output=output,
                    metadata=_build_metadata(
                        response_model=response_model,
                        instance=instance,
                        kwargs=kwargs,
                        max_retries=max_retries,
                        retry_count=tracker.retry_count,
                        validation_errors=tracker.validation_errors,
                    ),
                )

        return _iterate()

    return _wrapper


_decisions_create_client: ContextVar[Any] = ContextVar("instructor_decisions_create_client", default=None)


def _capture_decisions_input(native_input: Iterable[Any], captured: list[Any]) -> Iterator[Any]:
    for item in native_input:
        # Instructor converts each mapping to a dict. Capture the same
        # snapshot before the iterable can mutate or reuse the mapping.
        snapshot = dict(item)
        captured.append(snapshot)
        yield snapshot


@contextmanager
def _trace_decisions(method: str, instance: Any, kwargs: dict[str, Any]):
    # create() delegates to create_with_completion(). Consume the guard at that
    # boundary so any calls made during the provider request are traced normally.
    delegates = method == "create"
    caller = _decisions_create_client.get()
    token = _decisions_create_client.set(instance if delegates else None)
    try:
        if not delegates and caller is instance:
            yield None, kwargs
            return

        response_model = _response_model_name(kwargs.get("response_model"))
        native_input = kwargs.get("input")
        if isinstance(native_input, Iterable) and not isinstance(native_input, (str, list, tuple)):
            # Capture lazy inputs as Instructor consumes them.
            captured: list[Any] = []
            kwargs = {**kwargs, "input": _capture_decisions_input(native_input, captured)}
            native_input = captured

        with start_span(
            name=f"instructor.{method}",
            type=SpanTypeAttribute.TASK,
            metadata={
                "model": instance.model,
                "provider": instance._provider,
                "response_model": response_model,
                "mode": "DECISIONS",
                "strict": kwargs.get("strict", True),
            },
        ) as span:
            try:
                yield span, kwargs
            finally:
                span.log(
                    input={
                        "response_model": response_model,
                        "mode": "DECISIONS",
                        "context": kwargs.get("context"),
                        "input": native_input,
                    }
                )
    finally:
        _decisions_create_client.reset(token)


def _make_decisions_wrapper(method: str):
    def _wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
        with _trace_decisions(method, instance, kwargs) as (span, call_kwargs):
            result = wrapped(*args, **call_kwargs)
            if span is not None:
                span.log(output=_extract_output(result))
            return result

    return _wrapper


def _make_async_decisions_wrapper(method: str):
    async def _wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
        with _trace_decisions(method, instance, kwargs) as (span, call_kwargs):
            result = await wrapped(*args, **call_kwargs)
            if span is not None:
                span.log(output=_extract_output(result))
            return result

    return _wrapper


# Public wrapper callables, one per Instructor entry point.  Names match the
# patcher targets in ``patchers.py``.
_create_wrapper = _make_sync_wrapper("instructor.create")
_create_with_completion_wrapper = _make_sync_wrapper("instructor.create_with_completion", messages_first=True)
_create_partial_wrapper = _make_sync_iterable_wrapper("instructor.create_partial", final_only=True)
_create_iterable_wrapper = _make_sync_iterable_wrapper("instructor.create_iterable", messages_first=True)

_async_create_wrapper = _make_async_wrapper("instructor.create")
_async_create_with_completion_wrapper = _make_async_wrapper("instructor.create_with_completion", messages_first=True)
_async_create_partial_wrapper = _make_async_iterable_wrapper("instructor.create_partial", final_only=True)
_async_create_iterable_wrapper = _make_async_iterable_wrapper("instructor.create_iterable", messages_first=True)
