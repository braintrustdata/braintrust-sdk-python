"""LiteLLM tracing helpers — spans, metadata extraction, stream handling."""

import asyncio
import logging
import time
import weakref
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable, Generator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from inspect import Signature
from types import TracebackType
from typing import Any

from braintrust.env import BraintrustEnv
from braintrust.integrations.google_genai.tracing import _serialize_contents
from braintrust.integrations.openai.tracing import (
    _AsyncTracedStream,
    _decisions_input,
    _decisions_output,
    _process_attachments_in_input,
    _responses_event_served_tier,
    _TracedStream,
)
from braintrust.integrations.utils import (
    _decode_chat_completion_audio_chunk,
    _extract_audio_output,
    _extract_google_usage_metadata_metrics,
    _extract_google_usage_metadata_provider_metadata,
    _get_google_usage_field,
    _get_requested_audio_format,
    _image_attachment_from_base64,
    _infer_audio_mime_type,
    _log_and_end_span,
    _materialize_attachment,
    _metered_duration_metrics,
    _parse_openai_usage_metrics,
    _prettify_response_params,
    _ServedServiceTierTracker,
    _service_tier_metadata,
    _timing_metrics,
    _try_to_dict,
)
from braintrust.logger import Span, current_span, log_exc_info_to_span
from braintrust.logger import start_span as _bt_start_span
from braintrust.span_types import SpanTypeAttribute
from braintrust.util import clean_nones, get_signature, is_numeric, merge_dicts


_INSTRUMENTATION = "litellm-auto"

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class _CompletionStreamChunk:
    """Snapshot the provider fields used for logging."""

    metrics: dict[str, Any]
    choices: list[dict[str, Any]]


@dataclass
class _GenerateContentTrace:
    span: Span
    delegated_to_completion: bool = False


_generate_content_trace: ContextVar[_GenerateContentTrace | None] = ContextVar(
    "litellm_generate_content", default=None
)


def start_span(*args, **kwargs):
    internal = dict(kwargs.get("internal") or {})
    internal.setdefault("instrumentation", _INSTRUMENTATION)
    kwargs["internal"] = internal
    return _bt_start_span(*args, **kwargs)


# LiteLLM's representation to Braintrust's representation
TOKEN_NAME_MAP: dict[str, str] = {
    # chat API
    "total_tokens": "tokens",
    "prompt_tokens": "prompt_tokens",
    "completion_tokens": "completion_tokens",
    # responses API
    "tokens": "tokens",
    "input_tokens": "prompt_tokens",
    "output_tokens": "completion_tokens",
    # provider prompt caching aliases preserved by LiteLLM
    "cache_creation_input_tokens": "prompt_cache_creation_tokens",
    "cache_read_input_tokens": "prompt_cached_tokens",
}

TOKEN_PREFIX_MAP: dict[str, str] = {
    "input": "prompt",
    "output": "completion",
}


_RERANK_MAX_RESULTS = 100

# litellm reports the legacy /v1/completions endpoint under its own routing
# key, but pricing/billing is against the underlying provider — normalize so
# metadata.provider stays consistent across chat and text-completion calls.
_PROVIDER_ALIASES: dict[str, str] = {
    "text-completion-openai": "openai",
    "azure_text": "azure",
    "text-completion-codestral": "codestral",
    "text-completion-inception": "inception",
}


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    """Read *key* off *obj* whether it's a dict or an SDK/pydantic object."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


@lru_cache(maxsize=256)
def _resolve_provider(model: str) -> str:
    # Lazy import: tracing.py loads eagerly via auto.py even when litellm isn't installed.
    try:
        import litellm

        _, provider, _, _ = litellm.get_llm_provider(model)
        if isinstance(provider, str) and provider:
            return _PROVIDER_ALIASES.get(provider, provider)
    except Exception:
        _log.debug("litellm.get_llm_provider failed for model=%r", model, exc_info=True)
    return "litellm"


# ---------------------------------------------------------------------------
# Async response wrapper (preserves async context manager / iterator behavior)
# ---------------------------------------------------------------------------


class AsyncResponseWrapper:
    """Wrapper that properly preserves async context manager behavior for LiteLLM responses."""

    def __init__(self, response: Any) -> None:
        self._response = response

    async def __aenter__(self) -> Any:
        if hasattr(self._response, "__aenter__"):
            return await self._response.__aenter__()
        return self._response

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: TracebackType | None
    ) -> bool | None:
        if hasattr(self._response, "__aexit__"):
            return await self._response.__aexit__(exc_type, exc_val, exc_tb)
        return None

    def __aiter__(self) -> AsyncGenerator[Any, None]:
        if hasattr(self._response, "__aiter__"):
            return self._response.__aiter__()
        raise TypeError("Response object is not an async iterator")

    async def __anext__(self) -> Any:
        if hasattr(self._response, "__anext__"):
            return await self._response.__anext__()
        raise StopAsyncIteration

    def __getattr__(self, name: str) -> Any:
        return getattr(self._response, name)


# ---------------------------------------------------------------------------
# Streaming helpers
# ---------------------------------------------------------------------------


def _handle_completion_streaming(
    raw_response: Any, span: Span, start_time: float, *, is_async: bool = False, audio_format: str | None = None
) -> AsyncResponseWrapper | Generator[Any, None, None]:
    """Handle streaming response for completion (sync and async)."""
    first = True
    all_results: list[_CompletionStreamChunk] = []
    served_tier = _ServedServiceTierTracker(span)
    capture_audio = BraintrustEnv.CAPTURE_AGENT_AUDIO_ATTACHMENTS.get(False)

    def observe(item: Any) -> None:
        nonlocal first
        if first and _has_completion_stream_content(item):
            span.log(metrics={"time_to_first_token": time.time() - start_time})
            first = False
        served_tier.observe(_get_field(item, "service_tier"))
        all_results.append(_snapshot_completion_stream_chunk(item, capture_audio=capture_audio))

    if is_async:

        async def async_gen() -> AsyncGenerator[Any, None]:
            try:
                async for item in raw_response:
                    observe(item)
                    yield item

                span.log(**_postprocess_completion_streaming_results(all_results, audio_format=audio_format))
            except (Exception, asyncio.CancelledError) as e:
                log_exc_info_to_span(span, type(e), e, e.__traceback__)
                raise
            finally:
                span.end()

        return AsyncResponseWrapper(async_gen())
    else:

        def sync_gen() -> Generator[Any, None, None]:
            try:
                for item in raw_response:
                    observe(item)
                    yield item

                span.log(**_postprocess_completion_streaming_results(all_results, audio_format=audio_format))
            except Exception as e:
                log_exc_info_to_span(span, type(e), e, e.__traceback__)
                raise
            finally:
                span.end()

        return sync_gen()


def _handle_responses_streaming(
    raw_response: Any, span: Span, start_time: float, is_async: bool = False
) -> AsyncResponseWrapper | Generator[Any, None, None]:
    """Handle streaming response for responses API (sync and async)."""
    if is_async:

        async def async_gen() -> AsyncGenerator[Any, None]:
            try:
                first = True
                all_results: list[Any] = []
                served_tier = _ServedServiceTierTracker(span)
                async for item in raw_response:
                    if first:
                        span.log(metrics={"time_to_first_token": time.time() - start_time})
                        first = False
                    served_tier.observe(_responses_event_served_tier(item))
                    all_results.append(item)
                    yield item

                span.log(**_postprocess_responses_streaming_results(all_results))
            except (Exception, asyncio.CancelledError) as e:
                log_exc_info_to_span(span, type(e), e, e.__traceback__)
                raise
            finally:
                span.end()

        return AsyncResponseWrapper(async_gen())
    else:

        def sync_gen() -> Generator[Any, None, None]:
            try:
                first = True
                all_results: list[Any] = []
                served_tier = _ServedServiceTierTracker(span)
                for item in raw_response:
                    if first:
                        span.log(metrics={"time_to_first_token": time.time() - start_time})
                        first = False
                    served_tier.observe(_responses_event_served_tier(item))
                    all_results.append(item)
                    yield item

                span.log(**_postprocess_responses_streaming_results(all_results))
            except Exception as e:
                log_exc_info_to_span(span, type(e), e, e.__traceback__)
                raise
            finally:
                span.end()

        return sync_gen()


class _ProxyTracedStream(_TracedStream):
    """Traced stream that reports the wrapped stream's class, so ``isinstance`` checks keep working.

    ``drain``, when set, reads the rest of the stream through the tracer before closing.
    """

    def __init__(
        self,
        original_stream: Any,
        traced_generator: Any,
        on_close: Callable[[], Any] | None = None,
        drain: Callable[[], None] | None = None,
    ) -> None:
        self._drain = drain
        super().__init__(original_stream, traced_generator, on_close=on_close)

    @property
    def __class__(self):
        return self._wrapped.__class__

    def close(self) -> Any:
        if self._drain is not None:
            self._drain()
        return super().close()


class _AsyncProxyTracedStream(_AsyncTracedStream):
    """Async twin of ``_ProxyTracedStream``."""

    def __init__(
        self,
        original_stream: Any,
        traced_generator: Any,
        on_close: Callable[[], Any] | None = None,
        drain: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._drain = drain
        super().__init__(original_stream, traced_generator, on_close=on_close)

    @property
    def __class__(self):
        return self._wrapped.__class__

    async def aclose(self) -> Any:
        if self._drain is not None:
            await self._drain()
        return await super().aclose()


class _AsyncTracedTranscriptionStream(_AsyncProxyTracedStream):
    # LiteLLM's async transcription stream exposes an awaitable close().
    close = _AsyncProxyTracedStream.aclose


def _trace_event_stream(
    raw_response: Any,
    span: Span,
    *,
    observe: Callable[[Any], None],
    finish: Callable[[], None],
    is_async: bool,
    on_drain: Callable[[], None] | None = None,
    async_stream_cls: type[_AsyncProxyTracedStream] = _AsyncProxyTracedStream,
) -> Any:
    """Wrap a provider event stream: ``observe`` each event, then ``finish`` exactly once.

    ``finish`` runs when the stream is exhausted, fails, is closed, or is garbage collected.
    With ``on_drain``, closing the stream first reads the remaining events through ``observe``
    (``on_drain`` runs before that read starts).
    """

    def sync_gen():
        try:
            for event in raw_response:
                observe(event)
                yield event
        except Exception as error:
            log_exc_info_to_span(span, type(error), error, error.__traceback__)
            raise
        finally:
            finalize()

    async def async_gen():
        try:
            async for event in raw_response:
                observe(event)
                yield event
        except (Exception, asyncio.CancelledError) as error:
            # Event-loop shutdown can cancel cleanup after GC has ended the span.
            if finalize.alive:
                log_exc_info_to_span(span, type(error), error, error.__traceback__)
            raise
        finally:
            finalize()

    if is_async:
        traced = async_gen()

        async def drain() -> None:
            on_drain()
            try:
                async for _ in traced:
                    pass
            except Exception:
                pass  # Already logged on the span; the provider's close swallows it too.

        stream_cls = async_stream_cls
    else:
        traced = sync_gen()

        def drain() -> None:
            on_drain()
            try:
                for _ in traced:
                    pass
            except Exception:
                pass  # Already logged on the span; the provider's close swallows it too.

        stream_cls = _ProxyTracedStream

    stream = stream_cls(
        raw_response, traced, on_close=lambda: finalize(), drain=drain if on_drain is not None else None
    )
    # The callback only holds span data, so an abandoned stream can be collected.
    finalize = weakref.finalize(stream, finish)
    finalize.atexit = False
    return stream


def _handle_transcription_streaming(raw_response: Any, span: Span, start: float, *, is_async: bool) -> Any:
    deltas: list[str] = []
    done_text: str | None = None
    metrics: dict[str, Any] = {}
    metadata: dict[str, Any] = {"stream": True, **_audio_request_metadata(raw_response)}

    def observe(event: Any) -> None:
        nonlocal done_text
        event_type = _get_field(event, "type")
        if event_type == "transcript.text.delta":
            text = _get_field(event, "delta")
            if isinstance(text, str):
                deltas.append(text)
        elif event_type == "transcript.text.done":
            text = _extract_transcription_text(event)
            if isinstance(text, str):
                done_text = text
                deltas.clear()
            usage_metrics, usage_metadata = _transcription_usage(_get_field(event, "usage"))
            metrics.update(usage_metrics)
            metadata.update(usage_metadata)
            metadata.update(_transcription_response_metadata(event))
        else:
            return

        if isinstance(text, str) and text and "time_to_first_token" not in metrics:
            metrics["time_to_first_token"] = time.time() - start

    def finish() -> None:
        output = done_text if done_text is not None else "".join(deltas) or None
        _log_and_end_span(span, output=output, metrics=metrics, metadata=metadata)

    return _trace_event_stream(
        raw_response,
        span,
        observe=observe,
        finish=finish,
        is_async=is_async,
        async_stream_cls=_AsyncTracedTranscriptionStream,
    )


# ---------------------------------------------------------------------------
# wrapt-style wrapper functions (used by FunctionWrapperPatcher)
# ---------------------------------------------------------------------------


def _completion_wrapper_impl(wrapped, args, kwargs, *, input_key: str):
    updated_span_payload = _update_llm_span_payload_from_params(kwargs, input_key=input_key)
    is_streaming = kwargs.get("stream", False)

    span = start_span(
        **merge_dicts(dict(name="Completion", span_attributes={"type": SpanTypeAttribute.LLM}), updated_span_payload)
    )
    should_end = True

    try:
        start = time.time()
        completion_response = wrapped(*args, **kwargs)

        if is_streaming:
            should_end = False
            return _handle_completion_streaming(
                completion_response, span, start, audio_format=_get_requested_audio_format(kwargs)
            )

        metrics = _parse_metrics_from_usage(_get_field(completion_response, "usage"))
        metrics["time_to_first_token"] = time.time() - start
        span.log(
            metrics=metrics,
            output=_get_field(completion_response, "choices"),
            metadata=_service_tier_metadata(served=_get_field(completion_response, "service_tier")),
        )
        return completion_response
    except Exception as e:
        log_exc_info_to_span(span, type(e), e, e.__traceback__)
        raise
    finally:
        if should_end:
            span.end()


async def _acompletion_wrapper_impl(wrapped, args, kwargs, *, input_key: str):
    updated_span_payload = _update_llm_span_payload_from_params(kwargs, input_key=input_key)
    is_streaming = kwargs.get("stream", False)

    span = start_span(
        **merge_dicts(dict(name="Completion", span_attributes={"type": SpanTypeAttribute.LLM}), updated_span_payload)
    )
    should_end = True

    try:
        start = time.time()
        completion_response = await wrapped(*args, **kwargs)

        if is_streaming:
            should_end = False
            return _handle_completion_streaming(
                completion_response, span, start, is_async=True, audio_format=_get_requested_audio_format(kwargs)
            )

        metrics = _parse_metrics_from_usage(_get_field(completion_response, "usage"))
        metrics["time_to_first_token"] = time.time() - start
        span.log(
            metrics=metrics,
            output=_get_field(completion_response, "choices"),
            metadata=_service_tier_metadata(served=_get_field(completion_response, "service_tier")),
        )
        return completion_response
    except (Exception, asyncio.CancelledError) as e:
        log_exc_info_to_span(span, type(e), e, e.__traceback__)
        raise
    finally:
        if should_end:
            span.end()


def _completion_wrapper(wrapped, instance, args, kwargs):
    _mark_generate_content_adapter()
    return _completion_wrapper_impl(wrapped, args, kwargs, input_key="messages")


def _text_completion_wrapper(wrapped, instance, args, kwargs):
    return _completion_wrapper_impl(wrapped, args, kwargs, input_key="prompt")


async def _acompletion_wrapper_async(wrapped, instance, args, kwargs):
    _mark_generate_content_adapter()
    return await _acompletion_wrapper_impl(wrapped, args, kwargs, input_key="messages")


async def _atext_completion_wrapper_async(wrapped, instance, args, kwargs):
    return await _acompletion_wrapper_impl(wrapped, args, kwargs, input_key="prompt")


def _responses_wrapper(wrapped, instance, args, kwargs):
    updated_span_payload = _update_llm_span_payload_from_params(
        kwargs, input_key="input", forwards_service_tier=_accepts_service_tier(wrapped)
    )
    is_streaming = kwargs.get("stream", False)

    span = start_span(
        **merge_dicts(dict(name="Response", span_attributes={"type": SpanTypeAttribute.LLM}), updated_span_payload)
    )
    should_end = True

    try:
        start = time.time()
        response = wrapped(*args, **kwargs)

        if is_streaming:
            should_end = False
            return _handle_responses_streaming(response, span, start, is_async=False)

        metrics = _parse_metrics_from_usage(_get_field(response, "usage"))
        metrics["time_to_first_token"] = time.time() - start
        span.log(
            metrics=metrics,
            output=_get_field(response, "output"),
            metadata=_service_tier_metadata(served=_get_field(response, "service_tier")),
        )
        return response
    except Exception as e:
        log_exc_info_to_span(span, type(e), e, e.__traceback__)
        raise
    finally:
        if should_end:
            span.end()


async def _aresponses_wrapper_async(wrapped, instance, args, kwargs):
    updated_span_payload = _update_llm_span_payload_from_params(
        kwargs, input_key="input", forwards_service_tier=_accepts_service_tier(wrapped)
    )
    is_streaming = kwargs.get("stream", False)

    span = start_span(
        **merge_dicts(dict(name="Response", span_attributes={"type": SpanTypeAttribute.LLM}), updated_span_payload)
    )
    should_end = True

    try:
        start = time.time()
        response = await wrapped(*args, **kwargs)

        if is_streaming:
            should_end = False
            return _handle_responses_streaming(response, span, start, is_async=True)

        metrics = _parse_metrics_from_usage(_get_field(response, "usage"))
        metrics["time_to_first_token"] = time.time() - start
        span.log(
            metrics=metrics,
            output=_get_field(response, "output"),
            metadata=_service_tier_metadata(served=_get_field(response, "service_tier")),
        )
        return response
    except (Exception, asyncio.CancelledError) as e:
        log_exc_info_to_span(span, type(e), e, e.__traceback__)
        raise
    finally:
        if should_end:
            span.end()


@lru_cache(maxsize=8)
def _generate_content_signature(wrapped: Any) -> Signature:
    return get_signature(wrapped)


def _start_generate_content_span(wrapped, args, kwargs) -> Span:
    payload = {}
    try:
        params = kwargs
        if args:
            positional = _generate_content_signature(wrapped).bind_partial(*args)
            params = positional.arguments | kwargs
        model = params.get("model")
        config = params.get("config")
        if config is None:
            config = params.get("generationConfig")
        config = _try_to_dict(config)
        metadata = _build_span_metadata({}, model)
        provider = params.get("custom_llm_provider")
        if isinstance(provider, str) and provider:
            metadata["provider"] = _PROVIDER_ALIASES.get(provider, provider)
        tools = params.get("tools") or _get_field(config, "tools")
        if tools is not None:
            metadata["tools"] = tools
        if isinstance(config, dict):
            config = {
                key: value for key, value in config.items() if key not in ("tools", "http_options", "httpOptions")
            }
        system_instruction = params.get("systemInstruction") or params.get("system_instruction")
        span_input = clean_nones(
            {
                "model": model,
                "contents": _serialize_contents(params.get("contents")),
                "config": config,
                "system_instruction": _serialize_contents(system_instruction),
            }
        )
        payload = merge_dicts(params.get("span_info", {}), {"input": span_input, "metadata": metadata})
    except Exception:
        _log.debug("Could not extract LiteLLM GenerateContent request", exc_info=True)

    return start_span(
        **merge_dicts(dict(name="generate_content", span_attributes={"type": SpanTypeAttribute.LLM}), payload)
    )


def _mark_generate_content_adapter() -> None:
    trace = _generate_content_trace.get()
    if trace is not None and current_span() is trace.span:
        trace.delegated_to_completion = True


@contextmanager
def _trace_generate_content(wrapped, args, kwargs) -> Iterator[_GenerateContentTrace]:
    with _start_generate_content_span(wrapped, args, kwargs) as span:
        trace = _GenerateContentTrace(span)
        token = _generate_content_trace.set(trace)
        try:
            yield trace
        finally:
            _generate_content_trace.reset(token)
            if trace.delegated_to_completion:
                # LiteLLM's adapter calls its own completion API, whose span owns usage.
                span.set_attributes(type=SpanTypeAttribute.TASK)


def _log_generate_content_response(trace: _GenerateContentTrace, response: Any, start: float) -> None:
    metrics = {} if trace.delegated_to_completion else {"time_to_first_token": time.time() - start}
    output = None
    metadata = {}
    try:
        candidates = _get_field(response, "candidates")
        prompt_feedback = _get_field(response, "prompt_feedback", _get_field(response, "promptFeedback"))
        output = clean_nones({"candidates": candidates, "prompt_feedback": prompt_feedback})
        if isinstance(candidates, list):
            output["candidates"] = []
            for candidate in candidates:
                candidate_data = _try_to_dict(candidate)
                if isinstance(candidate_data, dict) and candidate_data.get("content") is not None:
                    candidate = {**candidate_data, "content": _serialize_contents(candidate_data["content"])}
                output["candidates"].append(candidate)

        if not trace.delegated_to_completion:
            usage = _get_field(response, "usage_metadata", _get_field(response, "usageMetadata"))
            metrics.update(_extract_google_usage_metadata_metrics(usage))
            metadata = _extract_google_usage_metadata_provider_metadata(usage) or {}
            metadata.update(_service_tier_metadata(served=_get_google_usage_field(usage, "service_tier")))
    except Exception:
        _log.debug("Could not extract LiteLLM GenerateContent response", exc_info=True)
    trace.span.log(output=output, metadata=metadata, metrics=metrics)


def _generate_content_wrapper(wrapped, instance, args, kwargs):
    with _trace_generate_content(wrapped, args, kwargs) as trace:
        start = time.time()
        response = wrapped(*args, **kwargs)
        _log_generate_content_response(trace, response, start)
        return response


async def _agenerate_content_wrapper_async(wrapped, instance, args, kwargs):
    with _trace_generate_content(wrapped, args, kwargs) as trace:
        start = time.time()
        response = await wrapped(*args, **kwargs)
        _log_generate_content_response(trace, response, start)
        return response


def _decisions_media(value: Any) -> Any:
    """Capture OpenAI content parts and LiteLLM base64 media in decision inputs."""
    media = _try_to_dict(value)
    if not isinstance(media, dict):
        return value
    if media.get("type") in ("input_image", "image_url", "file"):
        return _process_attachments_in_input(media)
    data = media.get("base64")
    mime_type = media.get("content_type")
    if "data_base64" in media and media.get("format") in ("png", "jpg", "jpeg"):
        data = media["data_base64"]
        mime_type = "image/png" if media["format"] == "png" else "image/jpeg"
    if isinstance(data, str) and isinstance(mime_type, str) and mime_type.startswith(("image/", "audio/", "video/")):
        resolved = _materialize_attachment(data, mime_type=mime_type)
        if resolved is not None:
            return resolved.attachment
    return value


def _decisions_span_payload(args, kwargs):
    # Decisions and System One accept model, input/state and questions positionally.
    params = dict(zip(("model", "input", "questions"), args))
    params.update(kwargs)
    state = params.get("state", params.get("input"))
    media = {key: params[key] for key in ("images", "assets", "audio", "videos") if params.get(key) is not None}
    if media:
        # Keep the complete request state under the decision span's canonical
        # state field, without overwriting keys in user-supplied JSON state.
        state = {"state": state, **media}
    span_input = _decisions_input(state, params.get("questions") or [], media_transform=_decisions_media)
    return merge_dicts(
        params.get("span_info", {}),
        {
            "input": span_input,
            "metadata": _build_span_metadata({}, params.get("model")),
        },
    )


def _decisions_metrics(usage):
    metrics = _parse_metrics_from_usage(usage)
    # System One reports input/output counts without total_tokens.
    if "prompt_tokens" in metrics and "completion_tokens" in metrics:
        metrics.setdefault("tokens", metrics["prompt_tokens"] + metrics["completion_tokens"])
    return metrics


def _decisions_wrapper(wrapped, instance, args, kwargs):
    payload = _decisions_span_payload(args, kwargs)
    with start_span(
        **merge_dicts(
            dict(name="Decision", span_attributes={"type": SpanTypeAttribute.DECISION}),
            payload,
        )
    ) as span:
        response = wrapped(*args, **kwargs)
        span.log(
            output=_decisions_output(
                _get_field(response, "answers"),
                kwargs.get("questions", args[2] if len(args) > 2 else []),
                payload.get("input"),
            ),
            metrics=_decisions_metrics(_get_field(response, "usage")),
        )
        return response


async def _adecisions_wrapper_async(wrapped, instance, args, kwargs):
    payload = _decisions_span_payload(args, kwargs)
    with start_span(
        **merge_dicts(
            dict(name="Decision", span_attributes={"type": SpanTypeAttribute.DECISION}),
            payload,
        )
    ) as span:
        response = await wrapped(*args, **kwargs)
        span.log(
            output=_decisions_output(
                _get_field(response, "answers"),
                kwargs.get("questions", args[2] if len(args) > 2 else []),
                payload.get("input"),
            ),
            metrics=_decisions_metrics(_get_field(response, "usage")),
        )
        return response


def _extract_image_generation_output(response: Any) -> Any:
    images: list[dict[str, Any]] = []
    output_format = _get_field(response, "output_format")

    for index, image in enumerate(_get_field(response, "data") or []):
        image_entry = clean_nones({"revised_prompt": _get_field(image, "revised_prompt")})

        url = _get_field(image, "url")
        if isinstance(url, str):
            image_entry["image_url"] = {"url": url}

        b64_json = _get_field(image, "b64_json")
        resolved_attachment, image_size_bytes = _image_attachment_from_base64(
            b64_json,
            output_format=output_format,
            index=index,
        )
        if resolved_attachment is not None:
            image_entry.update(resolved_attachment.multimodal_part_payload)
            image_entry["image_size_bytes"] = image_size_bytes
            image_entry["mime_type"] = resolved_attachment.mime_type
        elif isinstance(b64_json, str):
            image_entry["b64_json_present"] = True

        images.append(image_entry)

    return clean_nones(
        {
            "created": _get_field(response, "created"),
            "background": _get_field(response, "background"),
            "output_format": output_format,
            "quality": _get_field(response, "quality"),
            "size": _get_field(response, "size"),
            "images_count": len(images),
            "images": images,
        }
    )


# Token metrics the instrumentation spec defines. Image usage also reports per-modality
# text/image splits; only ``completion_image_tokens`` among those is a spec metric.
_SPEC_TOKEN_METRICS = frozenset(
    {
        "tokens",
        "prompt_tokens",
        "completion_tokens",
        "completion_reasoning_tokens",
        "prompt_cached_tokens",
        "prompt_cache_creation_tokens",
        "prompt_cache_creation_5m_tokens",
        "prompt_cache_creation_1h_tokens",
        "prompt_audio_tokens",
        "prompt_cached_audio_tokens",
        "completion_audio_tokens",
        "completion_image_tokens",
    }
)


def _image_usage_metrics(usage: Any) -> dict[str, Any]:
    return {key: value for key, value in _parse_metrics_from_usage(usage).items() if key in _SPEC_TOKEN_METRICS}


def _log_image_generation(span: Span, image_response: Any, start: float) -> None:
    metrics = _timing_metrics(start, time.time())
    metrics.update(_image_usage_metrics(_get_field(image_response, "usage")))
    span.log(metrics=metrics, output=_extract_image_generation_output(image_response))


@lru_cache(maxsize=1)
def _image_stream_types() -> tuple[type, ...]:
    # LiteLLM added streaming image generation in 1.113; older releases lack the module.
    try:
        from litellm.images.streaming import AsyncImageStream, ImageStream
    except ImportError:
        return ()
    return (ImageStream, AsyncImageStream)


def _is_image_stream(response: Any) -> bool:
    # isinstance() with an empty tuple is False, so this is safe on older LiteLLM.
    return isinstance(response, _image_stream_types())


def _snapshot_completed_image_event(completed: Any) -> dict[str, Any]:
    """Copy the fields we log, since callers may mutate the event after it is yielded."""
    return {
        "created": _get_field(completed, "created_at"),
        "background": _get_field(completed, "background"),
        "output_format": _get_field(completed, "output_format"),
        "quality": _get_field(completed, "quality"),
        "size": _get_field(completed, "size"),
        "data": [{"b64_json": _get_field(completed, "b64_json"), "url": _get_field(completed, "url")}],
    }


def _handle_image_generation_streaming(raw_response: Any, span: Span, start: float, *, is_async: bool) -> Any:
    completed: dict[str, Any] | None = None
    draining = False
    metrics: dict[str, Any] = {}
    metadata: dict[str, Any] = {"stream": True}

    def observe(event: Any) -> None:
        nonlocal completed
        event_type = _get_field(event, "type")
        is_partial = isinstance(event_type, str) and event_type.endswith(".partial_image")
        is_completed = isinstance(event_type, str) and event_type.endswith(".completed")
        if not (is_partial or is_completed):
            return
        # Only image-bearing events count, and events read while draining on close()
        # never reached the caller.
        if not draining and "time_to_first_token" not in metrics:
            metrics["time_to_first_token"] = time.time() - start
        if is_completed and completed is None:
            completed = _snapshot_completed_image_event(event)
            metrics.update(_image_usage_metrics(_get_field(event, "usage")))
            # The spec prefers the model string the API reports over the requested one.
            model = _get_field(event, "model")
            if isinstance(model, str) and model:
                metadata["model"] = model

    def on_drain() -> None:
        nonlocal draining
        draining = True

    def finish() -> None:
        output = _extract_image_generation_output(completed) if completed is not None else None
        _log_and_end_span(span, output=output, metrics=metrics, metadata=metadata)

    # LiteLLM's close() reads the rest of the stream because the image is billed either way,
    # so drain it through the tracer to record the image and usage on the span.
    return _trace_event_stream(
        raw_response, span, observe=observe, finish=finish, is_async=is_async, on_drain=on_drain
    )


@contextmanager
def _trace_image_generation(kwargs) -> Iterator[Callable[[Any], Any]]:
    updated_span_payload = _update_span_payload_from_params(kwargs, input_key="prompt")
    span = start_span(
        **merge_dicts(
            dict(name="Image Generation", span_attributes={"type": SpanTypeAttribute.LLM}), updated_span_payload
        )
    )
    stream_owns_span = False

    def trace_response(response: Any) -> Any:
        nonlocal stream_owns_span
        if _is_image_stream(response):
            stream_owns_span = True
            return _handle_image_generation_streaming(
                response, span, start, is_async=isinstance(response, AsyncIterable)
            )
        _log_image_generation(span, response, start)
        return response

    span.set_current()
    try:
        start = time.time()
        yield trace_response
    except asyncio.CancelledError:
        # Keep the marker ``Span.__exit__`` logs for cancelled calls.
        span.log(metadata={"cancelled": True})
        raise
    except BaseException as error:
        log_exc_info_to_span(span, type(error), error, error.__traceback__)
        raise
    finally:
        span.unset_current()
        if not stream_owns_span:
            span.end()


def _image_generation_wrapper(wrapped, instance, args, kwargs):
    with _trace_image_generation(kwargs) as trace_response:
        return trace_response(wrapped(*args, **kwargs))


async def _aimage_generation_wrapper_async(wrapped, instance, args, kwargs):
    with _trace_image_generation(kwargs) as trace_response:
        return trace_response(await wrapped(*args, **kwargs))


def _log_embedding_response(span: Span, embedding_response: Any) -> None:
    data = _get_field(embedding_response, "data") or []
    first = data[0] if data else None
    length = len(_get_field(first, "embedding") or [])
    span.log(
        metrics=_parse_metrics_from_usage(_get_field(embedding_response, "usage")),
        output={"embedding_length": length},
    )


def _embedding_wrapper(wrapped, instance, args, kwargs):
    updated_span_payload = _update_span_payload_from_params(kwargs, input_key="input")
    with start_span(
        **merge_dicts(dict(name="Embedding", span_attributes={"type": SpanTypeAttribute.LLM}), updated_span_payload)
    ) as span:
        embedding_response = wrapped(*args, **kwargs)
        _log_embedding_response(span, embedding_response)
        return embedding_response


async def _aembedding_wrapper_async(wrapped, instance, args, kwargs):
    updated_span_payload = _update_span_payload_from_params(kwargs, input_key="input")
    with start_span(
        **merge_dicts(dict(name="Embedding", span_attributes={"type": SpanTypeAttribute.LLM}), updated_span_payload)
    ) as span:
        embedding_response = await wrapped(*args, **kwargs)
        _log_embedding_response(span, embedding_response)
        return embedding_response


def _log_moderation_response(span: Span, moderation_response: Any) -> None:
    span.log(
        metrics=_parse_metrics_from_usage(_get_field(moderation_response, "usage")),
        output=_get_field(moderation_response, "results"),
    )


def _moderation_wrapper(wrapped, instance, args, kwargs):
    updated_span_payload = _update_span_payload_from_params(kwargs, input_key="input")
    with start_span(
        **merge_dicts(dict(name="Moderation", span_attributes={"type": SpanTypeAttribute.LLM}), updated_span_payload)
    ) as span:
        moderation_response = wrapped(*args, **kwargs)
        _log_moderation_response(span, moderation_response)
        return moderation_response


async def _amoderation_wrapper_async(wrapped, instance, args, kwargs):
    updated_span_payload = _update_span_payload_from_params(kwargs, input_key="input")
    with start_span(
        **merge_dicts(dict(name="Moderation", span_attributes={"type": SpanTypeAttribute.LLM}), updated_span_payload)
    ) as span:
        moderation_response = await wrapped(*args, **kwargs)
        _log_moderation_response(span, moderation_response)
        return moderation_response


def _unread_speech_body(speech_response: Any) -> Any | None:
    """Return the unread httpx response behind a ``speech(stream=True)`` result, else ``None``."""
    raw_response = getattr(speech_response, "response", None)
    if raw_response is None or not hasattr(raw_response, "stream"):
        return None
    try:
        raw_response.content
    except RuntimeError:  # httpx.ResponseNotRead: the caller still has to stream the body.
        return raw_response
    return None


def _speech_metrics(speech_response: Any, start: float, end: float) -> dict[str, Any]:
    metrics: dict[str, Any] = _timing_metrics(start, end)
    metrics.update(_parse_metrics_from_usage(_get_field(speech_response, "usage")))
    return metrics


def _log_speech_response(span: Span, speech_response: Any, start: float, response_format: Any) -> None:
    span.log(
        metrics=_speech_metrics(speech_response, start, time.time()),
        metadata=_audio_request_metadata(speech_response),
        output=_extract_audio_output(speech_response, response_format=response_format, prefix="generated_speech"),
    )


@lru_cache(maxsize=1)
def _traced_speech_byte_streams() -> tuple[type, type]:
    import httpx

    class _TracedSyncSpeechStream(httpx.SyncByteStream):
        def __init__(self, stream: Any, observe: Callable[[bytes], None], fail: Callable, finish: Callable) -> None:
            self._stream = stream
            self._observe = observe
            self._fail = fail
            self._finish = finish

        def __iter__(self) -> Iterator[bytes]:
            try:
                for chunk in self._stream:
                    self._observe(chunk)
                    yield chunk
            except Exception as error:
                self._fail(error)
                raise
            finally:
                self._finish()

        def close(self) -> None:
            try:
                self._stream.close()
            finally:
                self._finish()

    class _TracedAsyncSpeechStream(httpx.AsyncByteStream):
        def __init__(self, stream: Any, observe: Callable[[bytes], None], fail: Callable, finish: Callable) -> None:
            self._stream = stream
            self._observe = observe
            self._fail = fail
            self._finish = finish

        async def __aiter__(self) -> AsyncGenerator[bytes, None]:
            try:
                async for chunk in self._stream:
                    self._observe(chunk)
                    yield chunk
            except (Exception, asyncio.CancelledError) as error:
                self._fail(error)
                raise
            finally:
                self._finish()

        async def aclose(self) -> None:
            try:
                await self._stream.aclose()
            finally:
                self._finish()

    return _TracedSyncSpeechStream, _TracedAsyncSpeechStream


def _trace_speech_stream(
    speech_response: Any, raw_response: Any, span: Span, start: float, response_format: Any
) -> None:
    """End the span once the caller has read, closed or dropped the streamed speech body."""
    import httpx

    chunks: list[bytes] = []
    first_audio_time: list[float] = []
    metadata: dict[str, Any] = {"stream": True, **_audio_request_metadata(speech_response)}
    # The collected bytes carry no headers, so resolve the MIME type now. LiteLLM
    # already sets the audio content type when ``response_format`` is omitted.
    mime_type = _infer_audio_mime_type(speech_response, response_format)
    # LiteLLM sets ``usage`` while the body streams, so read it at the end without keeping the response alive.
    response_ref = weakref.ref(speech_response)

    def observe(chunk: bytes) -> None:
        if chunk and not first_audio_time:
            first_audio_time.append(time.time())
        chunks.append(chunk)

    def fail(error: BaseException) -> None:
        if finalize.alive:
            log_exc_info_to_span(span, type(error), error, error.__traceback__)

    def finish() -> None:
        metrics: dict[str, Any] = _timing_metrics(
            start, time.time(), first_audio_time[0] if first_audio_time else None
        )
        response = response_ref()
        if response is not None:
            metrics.update(_parse_metrics_from_usage(_get_field(response, "usage")))
        output = (
            _extract_audio_output(b"".join(chunks), response_format=mime_type, prefix="generated_speech")
            if chunks
            else None
        )
        _log_and_end_span(span, output=output, metrics=metrics, metadata=metadata)

    sync_stream, async_stream = _traced_speech_byte_streams()
    traced = async_stream if isinstance(raw_response.stream, httpx.AsyncByteStream) else sync_stream
    raw_response.stream = traced(raw_response.stream, observe, fail, lambda: finalize())
    # The callback only holds span data, so an abandoned response can be collected.
    finalize = weakref.finalize(speech_response, finish)


def _start_speech_span(kwargs: dict[str, Any]) -> Span:
    updated_span_payload = _update_span_payload_from_params(kwargs, input_key="input")
    return start_span(
        **merge_dicts(dict(name="Speech", span_attributes={"type": SpanTypeAttribute.LLM}), updated_span_payload)
    )


def _finish_speech_call(span: Span, speech_response: Any, start: float, response_format: Any) -> None:
    raw_response = _unread_speech_body(speech_response)
    if raw_response is not None:
        _trace_speech_stream(speech_response, raw_response, span, start, response_format)
        return
    try:
        _log_speech_response(span, speech_response, start, response_format)
    finally:
        span.end()


def _speech_wrapper(wrapped, instance, args, kwargs):
    span = _start_speech_span(kwargs)
    start = time.time()
    try:
        speech_response = wrapped(*args, **kwargs)
    except Exception as error:
        log_exc_info_to_span(span, type(error), error, error.__traceback__)
        span.end()
        raise
    _finish_speech_call(span, speech_response, start, kwargs.get("response_format"))
    return speech_response


async def _aspeech_wrapper_async(wrapped, instance, args, kwargs):
    span = _start_speech_span(kwargs)
    start = time.time()
    try:
        speech_response = await wrapped(*args, **kwargs)
    except (Exception, asyncio.CancelledError) as error:
        log_exc_info_to_span(span, type(error), error, error.__traceback__)
        span.end()
        raise
    _finish_speech_call(span, speech_response, start, kwargs.get("response_format"))
    return speech_response


def _rerank_wrapper(wrapped, instance, args, kwargs):
    updated_span_payload = _update_rerank_span_payload_from_params(kwargs)
    with start_span(
        **merge_dicts(dict(name="Rerank", span_attributes={"type": SpanTypeAttribute.LLM}), updated_span_payload)
    ) as span:
        start = time.time()
        rerank_response = wrapped(*args, **kwargs)
        metrics = _timing_metrics(start, time.time())
        metrics.update(_parse_rerank_metrics(rerank_response))
        span.log(metrics=metrics, output=_extract_rerank_output(rerank_response))
        return rerank_response


async def _arerank_wrapper_async(wrapped, instance, args, kwargs):
    updated_span_payload = _update_rerank_span_payload_from_params(kwargs)
    with start_span(
        **merge_dicts(dict(name="Rerank", span_attributes={"type": SpanTypeAttribute.LLM}), updated_span_payload)
    ) as span:
        start = time.time()
        rerank_response = await wrapped(*args, **kwargs)
        metrics = _timing_metrics(start, time.time())
        metrics.update(_parse_rerank_metrics(rerank_response))
        span.log(metrics=metrics, output=_extract_rerank_output(rerank_response))
        return rerank_response


@dataclass
class _TranscriptionUsageCapture:
    response: Any = None
    usage: Any = None


_transcription_usage_capture: ContextVar[_TranscriptionUsageCapture | None] = ContextVar(
    "litellm_transcription_usage_capture", default=None
)


def _audio_transcription_conversion_wrapper(wrapped, instance, args, kwargs):
    response = wrapped(*args, **kwargs)
    capture = _transcription_usage_capture.get()
    if capture is not None:
        # LiteLLM 1.74.0 filters usage out of the OpenAI response during conversion.
        capture.response = response
        capture.usage = _get_field(kwargs.get("response_object"), "usage")
    return response


@contextmanager
def _trace_transcription(args, kwargs) -> Iterator[Callable[[Any], Any]]:
    params = dict(zip(("model", "file"), args)) | kwargs
    updated_span_payload = _update_audio_span_payload_from_params(params)
    span = start_span(
        **merge_dicts(
            dict(name="Transcription", span_attributes={"type": SpanTypeAttribute.LLM}), updated_span_payload
        )
    )
    stream_owns_span = False
    capture = _TranscriptionUsageCapture()

    def trace_response(response: Any) -> Any:
        nonlocal stream_owns_span
        is_async_stream = isinstance(response, AsyncIterable)
        if is_async_stream or isinstance(response, Iterator):
            stream = _handle_transcription_streaming(response, span, start, is_async=is_async_stream)
            stream_owns_span = True
            return stream

        usage = _get_field(response, "usage")
        if usage is None and capture.response is response:
            usage = capture.usage
        usage_metrics, usage_metadata = _transcription_usage(usage)
        span.log(
            metrics=usage_metrics,
            output=_extract_transcription_text(response),
            metadata={
                **_audio_request_metadata(response),
                **_transcription_response_metadata(response),
                **usage_metadata,
            },
        )
        return response

    span.set_current()
    token = _transcription_usage_capture.set(capture)
    try:
        start = time.time()
        yield trace_response
    except BaseException as error:
        log_exc_info_to_span(span, type(error), error, error.__traceback__)
        raise
    finally:
        _transcription_usage_capture.reset(token)
        span.unset_current()
        if not stream_owns_span:
            span.end()


def _transcription_wrapper(wrapped, instance, args, kwargs):
    with _trace_transcription(args, kwargs) as trace_response:
        return trace_response(wrapped(*args, **kwargs))


async def _atranscription_wrapper_async(wrapped, instance, args, kwargs):
    with _trace_transcription(args, kwargs) as trace_response:
        return trace_response(await wrapped(*args, **kwargs))


# ---------------------------------------------------------------------------
# Streaming post-processing
# ---------------------------------------------------------------------------


def _has_completion_stream_content(item: Any) -> bool:
    for choice in _get_field(item, "choices") or []:
        delta = _get_field(choice, "delta")
        audio = _get_field(delta, "audio")
        if (
            _get_field(choice, "text")
            or _get_field(audio, "data")
            or _get_field(audio, "transcript")
            or any(
                _get_field(delta, key)
                for key in (
                    "content",
                    "tool_calls",
                    "function_call",
                    "reasoning_content",
                    "thinking_blocks",
                    "images",
                    "refusal",
                )
            )
        ):
            return True
    return False


def _snapshot_completion_stream_chunk(item: Any, *, capture_audio: bool) -> _CompletionStreamChunk:
    """Capture the small subset of a chunk used by aggregation, before yielding it."""
    usage = _get_field(item, "usage")
    metrics = _parse_metrics_from_usage(usage) if usage else {}

    choices = []
    for choice in _get_field(item, "choices") or []:
        delta = _get_field(choice, "delta")
        delta_snapshot = None
        if delta:
            tool_calls = _get_field(delta, "tool_calls")
            audio = _get_field(delta, "audio")
            delta_snapshot = {
                "role": _get_field(delta, "role"),
                "finish_reason": _get_field(delta, "finish_reason"),
                "content": _get_field(delta, "content"),
                "tool_calls": [
                    {
                        "id": _get_field(tool_call, "id"),
                        "type": _get_field(tool_call, "type"),
                        "function": {
                            "name": _get_field(_get_field(tool_call, "function"), "name"),
                            "arguments": _get_field(_get_field(tool_call, "function"), "arguments"),
                        },
                    }
                    for tool_call in tool_calls or []
                ]
                if tool_calls is not None
                else None,
            }
            if audio is not None:
                delta_snapshot["audio"] = {
                    "data": _get_field(audio, "data") if capture_audio else None,
                    "transcript": _get_field(audio, "transcript"),
                    "id": _get_field(audio, "id"),
                    "expires_at": _get_field(audio, "expires_at"),
                }

        choices.append(
            {
                "finish_reason": _get_field(choice, "finish_reason"),
                "text": _get_field(choice, "text"),
                "delta": delta_snapshot,
            }
        )

    return _CompletionStreamChunk(metrics=metrics, choices=choices)


def _aggregate_completion_audio(deltas: list[dict[str, Any]], audio_format: str | None) -> dict[str, Any]:
    audio: dict[str, Any] = {}
    audio_chunks: list[str] = []
    transcript_chunks: list[str] = []
    for delta in deltas:
        data = delta["data"]
        if isinstance(data, str) and data:
            audio_chunks.append(data)
        transcript = delta["transcript"]
        if isinstance(transcript, str):
            transcript_chunks.append(transcript)
        for key in ("id", "expires_at"):
            if (value := delta[key]) is not None:
                audio[key] = value

    if transcript_chunks:
        audio["transcript"] = "".join(transcript_chunks)
    if not audio_chunks:
        return audio

    # Decode independently padded chunks in order, with a fallback for providers
    # that split a single base64 stream across deltas.
    audio_bytes = bytearray()
    for chunk in audio_chunks:
        decoded = _decode_chat_completion_audio_chunk(chunk)
        if decoded is None:
            encoded = "".join(audio_chunks)
            decoded = _decode_chat_completion_audio_chunk(encoded)
            if decoded is None:
                return {**audio, "data": encoded}
            audio_bytes[:] = decoded
            break
        audio_bytes.extend(decoded)

    audio_output = _extract_audio_output(audio_bytes, response_format=audio_format)
    if audio_file := audio_output.get("file"):
        audio.update(
            data=audio_file["file_data"],
            mime_type=audio_output["mime_type"],
            audio_size_bytes=audio_output["audio_size_bytes"],
        )
    else:
        audio["data"] = "".join(audio_chunks)
    return audio


def _postprocess_completion_streaming_results(
    all_results: list[_CompletionStreamChunk], *, audio_format: str | None = None
) -> dict[str, Any]:
    """Process streaming results to extract final response."""
    role = None
    content = None
    text = None
    tool_calls: list[dict[str, Any]] = []
    audio_deltas: list[dict[str, Any]] = []
    finish_reason = None
    metrics: dict[str, float] = {}

    for result in all_results:
        metrics.update(_get_field(result, "metrics", {}))

        choices = _get_field(result, "choices", [])
        if not choices:
            continue
        choice = choices[0]
        choice_finish_reason = _get_field(choice, "finish_reason")
        if choice_finish_reason is not None:
            finish_reason = choice_finish_reason
        choice_text = _get_field(choice, "text")
        if choice_text is not None:
            text = (text or "") + choice_text
            continue

        delta = _get_field(choice, "delta")
        if not delta:
            continue

        delta_role = _get_field(delta, "role")
        if role is None and delta_role is not None:
            role = delta_role

        delta_finish_reason = _get_field(delta, "finish_reason")
        if delta_finish_reason is not None:
            finish_reason = delta_finish_reason

        delta_content = _get_field(delta, "content")
        if delta_content is not None:
            content = (content or "") + delta_content

        if delta_audio := _get_field(delta, "audio"):
            audio_deltas.append(delta_audio)

        delta_tool_calls = _get_field(delta, "tool_calls")
        if delta_tool_calls is not None:
            if not delta_tool_calls:
                continue
            tool_delta = delta_tool_calls[0]
            function_delta = _get_field(tool_delta, "function")
            function_arguments = _get_field(function_delta, "arguments")

            if not tool_calls or (
                _get_field(tool_delta, "id") and tool_calls[-1]["id"] != _get_field(tool_delta, "id")
            ):
                tool_calls.append(
                    {
                        "id": _get_field(tool_delta, "id"),
                        "type": _get_field(tool_delta, "type"),
                        "function": {
                            "name": _get_field(function_delta, "name"),
                            "arguments": function_arguments or "",
                        },
                    }
                )
            else:
                tool_calls[-1]["function"]["arguments"] += function_arguments or ""

    if text is not None:
        output = [{"index": 0, "text": text, "logprobs": None, "finish_reason": finish_reason}]
    else:
        message = {"role": role, "content": content, "tool_calls": tool_calls or None}
        if audio_deltas and (audio := _aggregate_completion_audio(audio_deltas, audio_format)):
            message["audio"] = audio
        output = [
            {
                "index": 0,
                "message": message,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ]

    return {"metrics": metrics, "output": output}


def _postprocess_responses_streaming_results(all_results: list[Any]) -> dict[str, Any]:
    """Process responses API streaming results."""
    metrics: dict[str, Any] = {}
    output: list[dict[str, Any]] = []

    for result in all_results:
        usage = None
        if hasattr(result, "usage"):
            usage = getattr(result, "usage")
        elif result.type == "response.completed" and hasattr(result, "response"):
            usage = getattr(result.response, "usage")

        if usage:
            parsed_metrics = _parse_metrics_from_usage(usage)
            metrics.update(parsed_metrics)

        if result.type == "response.output_item.added":
            output.append({"id": result.item.get("id"), "type": result.item.get("type")})
            continue

        if not hasattr(result, "output_index"):
            continue

        output_index = result.output_index
        current_output = output[output_index]
        if result.type == "response.output_item.done":
            current_output["status"] = result.item.get("status")
            continue

        if result.type == "response.output_item.delta":
            current_output["delta"] = result.delta
            continue

        if hasattr(result, "content_index"):
            if "content" not in current_output:
                current_output["content"] = []
            content_index = result.content_index
            if content_index == len(current_output["content"]):
                current_output["content"].append({})
            current_content = current_output["content"][content_index]
            if hasattr(result, "delta") and result.delta:
                current_content["text"] = (current_content.get("text") or "") + result.delta

            if result.type == "response.output_text.annotation.added":
                annotation_index = result.annotation_index
                if "annotations" not in current_content:
                    current_content["annotations"] = []
                if annotation_index == len(current_content["annotations"]):
                    current_content["annotations"].append({})
                current_content["annotations"][annotation_index] = result.annotation

    return {
        "metrics": metrics,
        "output": output,
    }


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


_SAFE_METADATA_KEYS = frozenset(
    {
        "allowed_openai_params",
        "audio",
        "background",
        "background_options",
        "best_of",
        "caching",
        "custom_llm_provider",
        "deployment_id",
        "dimensions",
        "echo",
        "enable_json_schema_validation",
        "encoding_format",
        "frequency_penalty",
        "function_call",
        "functions",
        "include",
        "include_server_side_tool_invocations",
        "instructions",
        "language",
        "litellm_call_id",
        "logit_bias",
        "logprobs",
        "max_chunks_per_doc",
        "max_completion_tokens",
        "max_output_tokens",
        "max_retries",
        "max_tokens",
        "max_tokens_per_doc",
        "metadata",
        "modalities",
        "n",
        "organization",
        "parallel_tool_calls",
        "partial_images",
        "prediction",
        "presence_penalty",
        "previous_response_id",
        "project",
        "quality",
        "rank_fields",
        "reasoning",
        "reasoning_effort",
        "response_format",
        "return_documents",
        "safety_identifier",
        "seed",
        "service_tier",
        "size",
        "speed",
        "stop",
        "store",
        "stream",
        "stream_options",
        "style",
        "suffix",
        "temperature",
        "text",
        "text_format",
        "thinking",
        "timeout",
        "timestamp_granularities",
        "tool_choice",
        "tools",
        "top_logprobs",
        "top_n",
        "top_p",
        "truncation",
        "user",
        "verbosity",
        "voice",
        "web_search_options",
    }
)


def _build_span_metadata(params: dict[str, Any], model: Any) -> dict[str, Any]:
    """Build span metadata from known-safe LiteLLM request parameters plus provider/model."""
    metadata = {key: value for key, value in params.items() if key in _SAFE_METADATA_KEYS}
    provider = _resolve_provider(model) if isinstance(model, str) and model else "litellm"
    metadata.update(provider=provider, model=model)
    return metadata


def _update_span_payload_from_params(params: dict[str, Any], input_key: str = "input") -> dict[str, Any]:
    """Updates the span payload with the parameters into LiteLLM's completion/acompletion methods.

    Works on a shallow copy so the caller's kwargs dict is never mutated.
    """
    params = _prettify_response_params(params)
    span_info_d = params.pop("span_info", {})
    input_data = params.pop(input_key, None)
    model = params.pop("model", None)
    metadata = _build_span_metadata(params, model)

    return merge_dicts(
        span_info_d,
        {"input": _process_attachments_in_input(input_data), "metadata": metadata},
    )


@lru_cache(maxsize=8)
def _accepts_service_tier(fn: Any) -> bool:
    """Whether a LiteLLM entry point forwards ``service_tier`` to the provider.

    Older LiteLLM ``responses()``/``aresponses()`` (e.g. 1.74.0) have no
    ``service_tier`` parameter and silently drop it from ``**kwargs``.
    """
    try:
        return "service_tier" in get_signature(fn).parameters
    except (NameError, TypeError, ValueError):
        return True


def _update_llm_span_payload_from_params(
    params: dict[str, Any], input_key: str, *, forwards_service_tier: bool = True
) -> dict[str, Any]:
    """Span payload for model calls: request params plus the canonical requested service tier."""
    payload = _update_span_payload_from_params(params, input_key=input_key)
    if not forwards_service_tier:
        return payload
    requested_tier = _service_tier_metadata(requested=params.get("service_tier"))
    if requested_tier:
        payload["metadata"] = {**(payload.get("metadata") or {}), **requested_tier}
    return payload


def _update_rerank_span_payload_from_params(params: dict[str, Any]) -> dict[str, Any]:
    """Build the span payload for a LiteLLM rerank/arerank call.

    The request shape is modeled after Cohere's rerank API: ``query`` plus a
    list of ``documents``.  The span input captures both, metadata records the
    model and reranker-specific request parameters, and ``document_count`` is
    derived for convenience.
    """
    params = _prettify_response_params(params)
    span_info_d = params.pop("span_info", {})
    query = params.pop("query", None)
    documents = params.pop("documents", None)
    model = params.pop("model", None)

    metadata = _build_span_metadata(params, model)
    if isinstance(documents, (list, tuple)):
        metadata["document_count"] = len(documents)

    return merge_dicts(
        span_info_d,
        {"input": {"query": query, "documents": documents}, "metadata": metadata},
    )


def _update_audio_span_payload_from_params(params: dict[str, Any]) -> dict[str, Any]:
    """Update the span payload for audio transcription calls."""
    params = _prettify_response_params(params)
    span_info_d = params.pop("span_info", {})
    audio_file = _materialize_attachment(params.pop("file", None))
    model = params.pop("model", None)

    input_data = {"file": audio_file.attachment} if audio_file is not None else None
    metadata = _build_span_metadata(params, model)
    if metadata["provider"] == "openai" and isinstance(model, str):
        # The routing prefix is not part of the provider's pricing model ID.
        metadata["model"] = model.removeprefix("openai/")

    return merge_dicts(
        span_info_d,
        {"input": input_data, "metadata": metadata},
    )


def _extract_transcription_text(response: Any) -> str | None:
    if isinstance(response, str):
        return response.strip()
    return _get_field(response, "text")


def _transcription_response_metadata(response: Any) -> dict[str, Any]:
    languages = _get_field(response, "languages")
    if isinstance(languages, (list, tuple)):
        return {"languages": [_try_to_dict(language) for language in languages]}
    return {}


def _audio_request_metadata(response: Any) -> dict[str, str]:
    hidden = _get_field(response, "_hidden_params")
    headers = _get_field(hidden, "headers") or _get_field(_get_field(response, "response"), "headers")
    request_id = headers.get("x-request-id") if hasattr(headers, "get") else None
    return {"contrib.litellm.request_id": request_id} if isinstance(request_id, str) and request_id else {}


def _transcription_usage(usage: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    usage = usage.model_dump(exclude_none=True) if hasattr(usage, "model_dump") else _try_to_dict(usage)
    if not isinstance(usage, dict):
        return {}, {}
    metrics = _parse_metrics_from_usage(usage)
    metrics.pop("seconds", None)
    metrics.pop("prompt_audio_seconds", None)
    metrics.update(_metered_duration_metrics(usage.get("seconds", usage.get("prompt_audio_seconds"))))
    audio_tokens = _get_field(_get_field(usage, "input_token_details"), "audio_tokens")
    if is_numeric(audio_tokens):
        metrics["prompt_audio_tokens"] = audio_tokens
    return metrics, {"contrib.litellm.usage": usage}


def _parse_metrics_from_usage(usage: Any) -> dict[str, Any]:
    """Parse usage metrics from API response, including provider prompt caching aliases."""
    usage_dict = _try_to_dict(usage)
    metrics = _parse_openai_usage_metrics(
        usage_dict,
        token_name_map=TOKEN_NAME_MAP,
        token_prefix_map=TOKEN_PREFIX_MAP,
    )

    # LiteLLM exposes cache writes under both OpenAI-style token details and
    # provider-native Anthropic aliases. Normalize all of them to the metric
    # names defined by the Braintrust instrumentation spec.
    cache_write_tokens = metrics.pop("prompt_cache_write_tokens", None)
    if is_numeric(cache_write_tokens):
        metrics.setdefault("prompt_cache_creation_tokens", cache_write_tokens)

    if not isinstance(usage_dict, dict):
        return metrics

    cache_creation_details = []
    for token_details_name in ("prompt_tokens_details", "input_tokens_details"):
        token_details = _get_field(usage_dict, token_details_name)
        details = _get_field(token_details, "cache_creation_token_details")
        if details is not None:
            cache_creation_details.append(details)

    provider_cache_creation = _get_field(usage_dict, "cache_creation")
    if provider_cache_creation is not None:
        cache_creation_details.append(provider_cache_creation)

    ttl_metric_names = {
        "ephemeral_5m_input_tokens": "prompt_cache_creation_5m_tokens",
        "ephemeral_1h_input_tokens": "prompt_cache_creation_1h_tokens",
    }
    has_ttl_breakdown = False
    for details in cache_creation_details:
        for source_name, metric_name in ttl_metric_names.items():
            value = _get_field(details, source_name)
            if is_numeric(value):
                metrics[metric_name] = value
                has_ttl_breakdown = True

    if has_ttl_breakdown:
        metrics.pop("prompt_cache_creation_tokens", None)

    return metrics


_RERANK_BILLED_UNITS_MAP: dict[str, str] = {
    "input_tokens": "prompt_tokens",
    "output_tokens": "completion_tokens",
    "search_units": "search_units",
    "classifications": "classifications",
    "total_tokens": "tokens",
}

_RERANK_TOKENS_MAP: dict[str, str] = {
    "input_tokens": "prompt_tokens",
    "output_tokens": "completion_tokens",
    "total_tokens": "tokens",
}


def _parse_rerank_metrics(response: Any) -> dict[str, Any]:
    """Parse token / billed-unit metrics from a LiteLLM rerank response.

    Why: LiteLLM follows Cohere's shape — usage lives under ``meta.billed_units``
    (authoritative billing counter) and ``meta.tokens``. ``billed_units`` wins
    when both are present.
    """
    metrics: dict[str, Any] = {}
    meta = _get_field(response, "meta")
    if meta is None:
        return metrics

    def _read(block: Any, mapping: dict[str, str]) -> None:
        if block is None:
            return
        for src_key, dst_key in mapping.items():
            value = _get_field(block, src_key)
            if is_numeric(value):
                metrics[dst_key] = value

    _read(_get_field(meta, "tokens"), _RERANK_TOKENS_MAP)
    _read(_get_field(meta, "billed_units"), _RERANK_BILLED_UNITS_MAP)

    if "tokens" not in metrics and "prompt_tokens" in metrics and "completion_tokens" in metrics:
        metrics["tokens"] = metrics["prompt_tokens"] + metrics["completion_tokens"]
    return metrics


def _extract_rerank_output(response: Any) -> list[dict[str, Any]] | None:
    """Return the ranked ``{index, relevance_score}`` list from a rerank response.

    The document payload (from ``return_documents=True``) is dropped and the
    list is capped at ``_RERANK_MAX_RESULTS`` to keep the span compact.
    """
    results = _get_field(response, "results")
    if not isinstance(results, list):
        return None

    out: list[dict[str, Any]] = []
    for item in results[:_RERANK_MAX_RESULTS]:
        if item is None:
            continue
        out.append(
            {
                "index": _get_field(item, "index"),
                "relevance_score": _get_field(item, "relevance_score"),
            }
        )
    return out
