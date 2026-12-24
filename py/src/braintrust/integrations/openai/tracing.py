"""OpenAI-specific tracing wrappers, stream proxies, and serialization helpers."""

import abc
import inspect
import json
import logging
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from braintrust.env import BraintrustEnv
from braintrust.integrations.question import _question_span_input, _question_span_output
from braintrust.integrations.utils import (
    _decode_chat_completion_audio_chunk,
    _get_requested_audio_format,
    _image_attachment_from_base64,
    _infer_audio_mime_type,
    _is_not_given,
    _materialize_attachment,
    _parse_openai_audio_usage_metrics,
    _parse_openai_usage_metrics,
    _serialize_response_format,
    _ServedServiceTierTracker,
    _service_tier_metadata,
    _timing_metrics,
    _try_to_dict,
)
from braintrust.logger import Span
from braintrust.logger import start_span as _bt_start_span

from ._speech import _response_headers, speech_filename, speech_input, speech_mime_type, speech_output, trace_stream


_INSTRUMENTATION = "openai-auto"
_log = logging.getLogger(__name__)


def start_span(*args, **kwargs):
    internal = dict(kwargs.get("internal") or {})
    internal.setdefault("instrumentation", _INSTRUMENTATION)
    kwargs["internal"] = internal
    return _bt_start_span(*args, **kwargs)


from braintrust.span_types import SpanTypeAttribute
from braintrust.util import clean_nones, merge_dicts
from wrapt import FunctionWrapper


X_LEGACY_CACHED_HEADER = "x-cached"
X_CACHED_HEADER = "x-bt-cached"
RAW_RESPONSE_HEADER = "x-stainless-raw-response"


# Allowlists filter request/result kwargs into span metadata. Anything outside
# these tuples (extra_headers, user, safety_identifier, ...) is dropped.
_CHAT_COMPLETION_METADATA_PARAMS = (
    "model",
    "temperature",
    "top_p",
    "top_logprobs",
    "logprobs",
    "n",
    "max_tokens",
    "max_completion_tokens",
    "stream",
    "stream_options",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "functions",
    "function_call",
    "response_format",
    "seed",
    "modalities",
    "audio",
    "reasoning_effort",
    "service_tier",
    "store",
    "prediction",
    "web_search_options",
    "verbosity",
    "moderation",
)

_RESPONSES_METADATA_PARAMS = (
    "model",
    "instructions",
    "temperature",
    "top_p",
    "max_output_tokens",
    "stream",
    "stream_options",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning",
    "reasoning_effort",
    "text",
    "text_format",
    "response_format",
    "include",
    "truncation",
    "background",
    "service_tier",
    "store",
    "previous_response_id",
    "conversation",
    "verbosity",
    "moderation",
    "access_programs",
    "image",
    "prompt_cache_options",
)

_RESPONSES_RESULT_METADATA_KEYS = (
    "id",
    "model",
    "status",
    "created_at",
    "moderation",
    "service_tier",
    "access_programs",
    "object",
    "background",
    "incomplete_details",
    "tool_usage",
)

_EMBEDDING_METADATA_PARAMS = (
    "model",
    "dimensions",
    "encoding_format",
)

_MODERATION_METADATA_PARAMS = ("model",)

_AUDIO_FILE_METADATA_PARAMS = (
    "model",
    "language",
    "prompt",
    "response_format",
    "temperature",
    "stream",
    "include",
    "timestamp_granularities",
    "chunking_strategy",
)

_IMAGE_METADATA_PARAMS = (
    "model",
    "n",
    "size",
    "quality",
    "style",
    "response_format",
    "background",
    "moderation",
    "output_format",
    "output_compression",
    "complexity",
    "frame_count",
    "frame_duration_ms",
    "svg",
)


def _filter_metadata(params: dict[str, Any], allowlist: tuple[str, ...]) -> dict[str, Any]:
    metadata: dict[str, Any] = {"provider": "openai"}
    for key in allowlist:
        if key not in params:
            continue
        value = params[key]
        if _is_not_given(value):
            continue
        if key == "tools" and not isinstance(value, (list, str, bytes, Mapping)) and isinstance(value, Iterable):
            value = list(value)
            params[key] = value
        if key in ("response_format", "text_format"):
            value = _serialize_response_format(value)
        metadata[key] = value
    return metadata


class NamedWrapper:
    def __init__(self, wrapped: Any):
        self.__wrapped = wrapped

    @property
    def _wrapped(self) -> Any:
        return self.__wrapped

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__wrapped, name)


class AsyncResponseWrapper:
    """Wrapper that properly preserves async context manager behavior for OpenAI responses."""

    def __init__(self, response: Any):
        self._response = response

    async def __aenter__(self):
        if hasattr(self._response, "__aenter__"):
            await self._response.__aenter__()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if hasattr(self._response, "__aexit__"):
            return await self._response.__aexit__(exc_type, exc_val, exc_tb)

    def __aiter__(self):
        if hasattr(self._response, "__aiter__"):
            return self._response.__aiter__()
        raise TypeError("Response object is not an async iterator")

    async def __anext__(self):
        if hasattr(self._response, "__anext__"):
            return await self._response.__anext__()
        raise StopAsyncIteration

    def __getattr__(self, name: str) -> Any:
        return getattr(self._response, name)

    @property
    def __class__(self):  # type: ignore
        return self._response.__class__

    def __str__(self) -> str:
        return str(self._response)

    def __repr__(self) -> str:
        return repr(self._response)


def log_headers(response: Any, span: Span):
    cached_value = response.headers.get(X_CACHED_HEADER) or response.headers.get(X_LEGACY_CACHED_HEADER)

    if cached_value:
        span.log(
            metrics={
                "cached": 1 if cached_value.lower() in ["true", "hit"] else 0,
            }
        )


def _log_audio_headers(response: Any, span: Span) -> None:
    log_headers(response, span)
    span.log(metadata=_audio_request_metadata(response))


def _audio_request_metadata(response: Any) -> dict[str, str]:
    request_id = getattr(response, "_request_id", None)
    if not request_id and (headers := _response_headers(response)) is not None:
        request_id = headers.get("x-request-id")
    return {"contrib.openai.request_id": request_id} if isinstance(request_id, str) and request_id else {}


def _responses_event_served_tier(event: Any) -> Any:
    # Lifecycle events (created/in_progress/completed/...) carry the response.
    return _get_attr_or_item(_get_attr_or_item(event, "response"), "service_tier")


def _extract_moderation_metadata(response: Any) -> dict[str, Any]:
    moderation = response.get("moderation") if isinstance(response, dict) else getattr(response, "moderation", None)
    return {"moderation": moderation} if moderation is not None else {}


def _raw_response_mode(kwargs: dict[str, Any]) -> str | None:
    """Return ``"stream"`` (with_streaming_response), ``"raw"`` (with_raw_response),
    or ``None`` when the raw-response header is absent or falsy."""
    extra_headers = kwargs.get("extra_headers")
    if not isinstance(extra_headers, dict):
        return None

    for key, value in extra_headers.items():
        if isinstance(key, str) and key.lower() == RAW_RESPONSE_HEADER:
            if isinstance(value, str):
                value = value.lower()
                return "stream" if value == "stream" else ("raw" if value == "true" else None)
            return "raw" if value else None

    return None


def _raw_response_requested(kwargs: dict[str, Any]) -> bool:
    return _raw_response_mode(kwargs) is not None


def _materialize_logged_file_input(value: Any) -> Any:
    if isinstance(value, list):
        return [_materialize_logged_file_input(item) for item in value]

    resolved = _materialize_attachment(value)
    return resolved.attachment if resolved is not None else value


def _materialize_data_url(value: Any, *, prefix: str) -> Any:
    if not isinstance(value, str) or not value.startswith("data:"):
        return value
    resolved = _materialize_attachment(value, prefix=prefix)
    return resolved.attachment if resolved is not None else value


def _process_user_audio_url(audio: dict[str, Any], *, prefix: str) -> dict[str, Any]:
    """Materialize a user-supplied ``audio_url`` data URL, or drop it when audio capture is off."""
    if "audio_url" not in audio:
        return audio
    if not BraintrustEnv.CAPTURE_USER_AUDIO_ATTACHMENTS.get(False):
        return {key: value for key, value in audio.items() if key != "audio_url"}
    return {**audio, "audio_url": _materialize_data_url(audio["audio_url"], prefix=prefix)}


def _process_video_frame(frame: Any) -> Any:
    if not isinstance(frame, dict) or "image_url" not in frame:
        return frame
    return {**frame, "image_url": _materialize_data_url(frame["image_url"], prefix="video_frame")}


def _process_video_media_input(output: dict[str, Any]) -> dict[str, Any]:
    """Materialize the frame and audio data URLs a client sends back for a ``video_read_call``."""
    processed = dict(output)
    if isinstance(frames := output.get("frames"), (list, tuple)):
        processed["frames"] = [_process_video_frame(frame) for frame in frames]
    if isinstance(audio := output.get("audio"), dict):
        processed["audio"] = _process_user_audio_url(audio, prefix="video_audio")
    return processed


def _process_attachments_in_input(input_data: Any) -> Any:
    """Process input to convert data URL images and base64 documents to Attachment objects."""
    if isinstance(input_data, list):
        return [_process_attachments_in_input(item) for item in input_data]

    if isinstance(input_data, dict):
        if input_data.get("type") == "video_read_call_output" and isinstance(input_data.get("output"), dict):
            return {**input_data, "output": _process_video_media_input(input_data["output"])}
        if input_data.get("type") == "input_audio":
            if "input_audio" not in input_data:
                # Responses audio parts: a data URL in `audio_url`, or a Files API `file_id` (left unchanged).
                return _process_user_audio_url(input_data, prefix="input_audio")
            if not BraintrustEnv.CAPTURE_USER_AUDIO_ATTACHMENTS.get(False):
                return {"type": "input_audio"}
            audio = input_data.get("input_audio", {})
            resolved = _materialize_attachment(
                audio.get("data"),
                mime_type=_infer_audio_mime_type(None, response_format=audio.get("format")),
                prefix="input_audio",
            )
            return {
                **input_data,
                "input_audio": {**audio, "data": resolved.attachment if resolved else audio.get("data")},
            }
        if input_data.get("type") == "input_image" and isinstance(input_data.get("image_url"), str):
            resolved = _materialize_attachment(input_data["image_url"])
            if resolved is None:
                return input_data
            image_part = dict(input_data)
            image_part["type"] = "image_url"
            image_part["image_url"] = {"url": resolved.attachment}
            if "detail" in image_part:
                image_part["image_url"]["detail"] = image_part.pop("detail")
            return image_part

        if (
            input_data.get("type") == "image_url"
            and isinstance(input_data.get("image_url"), dict)
            and isinstance(input_data["image_url"].get("url"), str)
        ):
            url = input_data["image_url"]["url"]
            resolved = _materialize_attachment(url)
            return {
                **input_data,
                "image_url": {
                    **input_data["image_url"],
                    "url": resolved.attachment if resolved is not None else url,
                },
            }

        if (
            input_data.get("type") == "file"
            and isinstance(input_data.get("file"), dict)
            and isinstance(input_data["file"].get("file_data"), str)
        ):
            file_data = input_data["file"]["file_data"]
            file_filename = input_data["file"].get("filename")
            resolved = _materialize_attachment(
                file_data,
                filename=file_filename if isinstance(file_filename, str) else None,
            )
            return {
                **input_data,
                "file": {
                    **input_data["file"],
                    "file_data": resolved.attachment if resolved is not None else file_data,
                },
            }

        return {key: _process_attachments_in_input(value) for key, value in input_data.items()}

    return input_data


def _process_chat_completion_audio(audio: Any, *, audio_format: str | None = None) -> Any:
    if not isinstance(audio, dict):
        return audio

    processed_audio = {key: value for key, value in audio.items() if key not in {"data", "_decoded_data"}}
    audio_data = audio.get("_decoded_data", audio.get("data"))
    if audio_data is None or not BraintrustEnv.CAPTURE_AGENT_AUDIO_ATTACHMENTS.get(False):
        return processed_audio

    resolved = _materialize_attachment(
        audio_data,
        mime_type=_infer_audio_mime_type(None, response_format=audio_format),
        prefix="generated_audio",
    )
    if resolved is None:
        processed_audio["data"] = audio.get("data", audio_data)
        return processed_audio

    processed_audio.update(
        {
            "mime_type": resolved.mime_type,
            "audio_size_bytes": len(resolved.attachment.data),
            **resolved.multimodal_part_payload,
        }
    )
    return processed_audio


def _process_attachments_in_chat_output(output_data: Any, *, audio_format: str | None = None) -> Any:
    if isinstance(output_data, list):
        return [_process_attachments_in_chat_output(item, audio_format=audio_format) for item in output_data]

    if isinstance(output_data, dict):
        processed = {}
        for key, value in output_data.items():
            if key == "audio" and isinstance(value, dict):
                processed[key] = _process_chat_completion_audio(value, audio_format=audio_format)
            else:
                processed[key] = _process_attachments_in_chat_output(value, audio_format=audio_format)
        return processed

    return output_data


def _is_async_callable(fn: Any) -> bool:
    fn = getattr(fn, "__func__", fn)
    # Walk the __wrapped__ chain to see through decorators (e.g. OpenAI's
    # @required_args) that hide the underlying coroutine function.
    while fn is not None:
        if inspect.iscoroutinefunction(fn):
            return True
        next_fn = getattr(fn, "__wrapped__", None)
        if next_fn is fn:
            break
        fn = next_fn
    return False


def _get_raw_callable(instance: Any, method_name: str) -> Any | None:
    """Return the ``with_raw_response`` variant of *method_name* on *instance*.

    This allows wrappers to route through the raw-response path so that
    ``log_headers`` can capture Braintrust proxy headers (e.g. cache status)
    even when the user called the regular (non-raw) method.

    Returns ``None`` when:
    * the resource does not expose ``with_raw_response``
    * the requested method does not exist on it
    * the class-level method is already a wrapt ``FunctionWrapper`` — in that
      case the raw callable would internally call the patched class method,
      causing infinite recursion.
    """
    raw_resource = getattr(instance, "with_raw_response", None)
    if raw_resource is None:
        return None
    raw_callable = getattr(raw_resource, method_name, None)
    if raw_callable is None:
        return None
    # When setup() patches the class method or wrap_openai() patches the
    # instance method, the with_raw_response object captures the already-
    # wrapped method.  Calling it would re-enter our wrapper.  Detect this
    # by checking whether the descriptor (class-level from setup() or
    # instance-level from wrap_openai()) is a FunctionWrapper.
    cls_attr = inspect.getattr_static(type(instance), method_name, None)
    if isinstance(cls_attr, FunctionWrapper):
        return None
    inst_attr = inspect.getattr_static(instance, method_name, None)
    if isinstance(inst_attr, FunctionWrapper):
        return None
    return raw_callable


# ---------------------------------------------------------------------------
# wrapt wrapper callbacks — used by FunctionWrapperPatcher classes
# ---------------------------------------------------------------------------


def _chat_completion_create_wrapper(wrapped, instance, args, kwargs):
    # Route through with_raw_response to capture response headers.
    create_fn = _get_raw_callable(instance, "create") or wrapped
    if _is_async_callable(wrapped):

        async def call():
            response = await ChatCompletionWrapper(None, create_fn).acreate(*args, **kwargs)
            return AsyncResponseWrapper(response)

        return call()
    return ChatCompletionWrapper(create_fn, None).create(*args, **kwargs)


def _chat_completion_parse_wrapper(wrapped, instance, args, kwargs):
    if _is_async_callable(wrapped):

        async def call():
            response = await ChatCompletionWrapper(None, wrapped).acreate(*args, **kwargs)
            return AsyncResponseWrapper(response)

        return call()
    return ChatCompletionWrapper(wrapped, None).create(*args, **kwargs)


def _embedding_create_wrapper(wrapped, instance, args, kwargs):
    create_fn = _get_raw_callable(instance, "create") or wrapped
    if _is_async_callable(wrapped):

        async def call():
            response = await EmbeddingWrapper(None, create_fn).acreate(*args, **kwargs)
            return AsyncResponseWrapper(response)

        return call()
    return EmbeddingWrapper(create_fn, None).create(*args, **kwargs)


def _moderation_create_wrapper(wrapped, instance, args, kwargs):
    create_fn = _get_raw_callable(instance, "create") or wrapped
    if _is_async_callable(wrapped):

        async def call():
            response = await ModerationWrapper(None, create_fn).acreate(*args, **kwargs)
            return AsyncResponseWrapper(response)

        return call()
    return ModerationWrapper(create_fn, None).create(*args, **kwargs)


def _make_base_wrapper_callback(
    wrapper_cls: type["BaseWrapper"],
    *,
    method_name: str = "create",
):
    """Create a wrapt callback that routes through with_raw_response for header capture."""

    def wrapper(wrapped, instance, args, kwargs):
        if type(instance).__name__.endswith("WithStreamingResponse") or _raw_response_requested(kwargs):
            return wrapped(*args, **kwargs)
        stream = bool(kwargs.get("stream", False))
        create_fn = wrapped if stream else (_get_raw_callable(instance, method_name) or wrapped)
        if _is_async_callable(wrapped):

            async def call():
                response = await wrapper_cls(None, create_fn).acreate(*args, **kwargs)
                return AsyncResponseWrapper(response)

            return call()
        return wrapper_cls(create_fn, None).create(*args, **kwargs)

    return wrapper


def _responses_create_wrapper(wrapped, instance, args, kwargs):
    if _is_async_callable(wrapped):

        async def call():
            response = await ResponseWrapper(None, wrapped).acreate(*args, **kwargs)
            return AsyncResponseWrapper(response)

        return call()
    return ResponseWrapper(wrapped, None).create(*args, **kwargs)


def _responses_parse_wrapper(wrapped, instance, args, kwargs):
    if _is_async_callable(wrapped):

        async def call():
            response = await ResponseWrapper(None, wrapped, "openai.responses.parse").acreate(*args, **kwargs)
            return AsyncResponseWrapper(response)

        return call()
    return ResponseWrapper(wrapped, None, "openai.responses.parse").create(*args, **kwargs)


def _responses_raw_create_wrapper(wrapped, instance, args, kwargs):
    if _is_async_callable(wrapped):

        async def call():
            return await ResponseWrapper(None, wrapped, return_raw=True).acreate(*args, **kwargs)

        return call()
    return ResponseWrapper(wrapped, None, return_raw=True).create(*args, **kwargs)


def _responses_raw_parse_wrapper(wrapped, instance, args, kwargs):
    if _is_async_callable(wrapped):

        async def call():
            return await ResponseWrapper(
                None,
                wrapped,
                "openai.responses.parse",
                return_raw=True,
            ).acreate(*args, **kwargs)

        return call()
    return ResponseWrapper(wrapped, None, "openai.responses.parse", return_raw=True).create(*args, **kwargs)


def _make_responses_wrapper(name: str, *, return_raw: bool = False):
    """Trace another Responses API method using the existing response/stream parser."""

    def wrapper(wrapped, instance, args, kwargs):
        if _is_async_callable(wrapped):

            async def call():
                response = await ResponseWrapper(None, wrapped, name, return_raw=return_raw).acreate(*args, **kwargs)
                return response if return_raw else AsyncResponseWrapper(response)

            return call()
        return ResponseWrapper(wrapped, None, name, return_raw=return_raw).create(*args, **kwargs)

    return wrapper


_responses_compact_wrapper = _make_responses_wrapper("openai.responses.compact")
_responses_raw_compact_wrapper = _make_responses_wrapper("openai.responses.compact", return_raw=True)
_beta_responses_create_wrapper = _make_responses_wrapper("openai.beta.responses.create")
_beta_responses_raw_create_wrapper = _make_responses_wrapper("openai.beta.responses.create", return_raw=True)
_beta_responses_compact_wrapper = _make_responses_wrapper("openai.beta.responses.compact")
_beta_responses_raw_compact_wrapper = _make_responses_wrapper("openai.beta.responses.compact", return_raw=True)


def _agents_session_create_wrapper(wrapped, instance, args, kwargs):
    # Non-streaming session creation only submits detached work. The Agents API
    # delivers a complete turn through this invocation only when stream=True.
    if kwargs.get("stream") is not True:
        return wrapped(*args, **kwargs)

    if _is_async_callable(wrapped):

        async def call():
            return await AgentSessionWrapper(None, wrapped).acreate(*args, **kwargs)

        return call()
    return AgentSessionWrapper(wrapped, None).create(*args, **kwargs)


# ---------------------------------------------------------------------------
# Core tracing wrappers
# ---------------------------------------------------------------------------


def _choices_output(response: Any, *, audio_format: str | None) -> Any:
    choices = getattr(response, "choices", None)
    if choices is None:
        return None
    dumped = [_try_to_dict(choice) for choice in choices]
    return _process_attachments_in_chat_output(dumped, audio_format=audio_format)


def _get_attr_or_item(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(key, default)
    return getattr(value, key, default)


class ChatCompletionWrapper:
    def __init__(self, create_fn: Callable[..., Any] | None, acreate_fn: Callable[..., Any] | None):
        self.create_fn = create_fn
        self.acreate_fn = acreate_fn

    def create(self, *args: Any, **kwargs: Any) -> Any:
        raw_requested = _raw_response_requested(kwargs)
        audio_format = _get_requested_audio_format(kwargs)
        params = self._parse_params(kwargs)
        stream = kwargs.get("stream", False)

        span = start_span(
            **merge_dicts(dict(name="Chat Completion", span_attributes={"type": SpanTypeAttribute.LLM}), params)
        )
        should_end = True

        try:
            start = time.time()
            create_response = self.create_fn(*args, **kwargs)
            if hasattr(create_response, "parse"):
                raw_response = create_response.parse()
                log_headers(create_response, span)
            else:
                raw_response = create_response
            if stream:

                def gen():
                    try:
                        first = True
                        all_results = []
                        served_tier = _ServedServiceTierTracker(span)
                        for item in raw_response:
                            if first:
                                span.log(
                                    metrics={
                                        "time_to_first_token": time.time() - start,
                                    }
                                )
                                first = False
                            served_tier.observe(_get_attr_or_item(item, "service_tier"))
                            all_results.append(item)
                            yield item

                        span.log(**self._postprocess_streaming_results(all_results, audio_format=audio_format))
                    finally:
                        span.end()

                should_end = False
                if raw_requested and hasattr(create_response, "parse"):
                    return _RawResponseWithTracedStream(create_response, _TracedStream(raw_response, gen()))
                return _TracedStream(raw_response, gen())
            else:
                metrics = _parse_metrics_from_usage(getattr(raw_response, "usage", None))
                metrics["time_to_first_token"] = time.time() - start
                span.log(
                    metrics=metrics,
                    output=_choices_output(raw_response, audio_format=audio_format),
                    metadata={
                        **_extract_moderation_metadata(raw_response),
                        **_service_tier_metadata(served=getattr(raw_response, "service_tier", None)),
                    },
                )
                return create_response if (raw_requested and hasattr(create_response, "parse")) else raw_response
        except Exception as error:
            span.log(error=error)
            raise
        finally:
            if should_end:
                span.end()

    async def acreate(self, *args: Any, **kwargs: Any) -> Any:
        raw_requested = _raw_response_requested(kwargs)
        audio_format = _get_requested_audio_format(kwargs)
        params = self._parse_params(kwargs)
        stream = kwargs.get("stream", False)

        span = start_span(
            **merge_dicts(dict(name="Chat Completion", span_attributes={"type": SpanTypeAttribute.LLM}), params)
        )
        should_end = True

        try:
            start = time.time()
            create_response = await self.acreate_fn(*args, **kwargs)

            parse_was_awaitable = False
            if hasattr(create_response, "parse"):
                raw_response = create_response.parse()
                if inspect.isawaitable(raw_response):
                    parse_was_awaitable = True
                    raw_response = await raw_response
                log_headers(create_response, span)
            else:
                raw_response = create_response

            if stream:

                async def gen():
                    try:
                        first = True
                        all_results = []
                        served_tier = _ServedServiceTierTracker(span)
                        async for item in raw_response:
                            if first:
                                span.log(
                                    metrics={
                                        "time_to_first_token": time.time() - start,
                                    }
                                )
                                first = False
                            served_tier.observe(_get_attr_or_item(item, "service_tier"))
                            all_results.append(item)
                            yield item

                        span.log(**self._postprocess_streaming_results(all_results, audio_format=audio_format))
                    finally:
                        span.end()

                should_end = False
                streamer = gen()
                if raw_requested and hasattr(create_response, "parse"):
                    return _RawResponseWithTracedStream(
                        create_response,
                        _AsyncTracedStream(raw_response, streamer),
                        async_parse=parse_was_awaitable,
                    )
                return _AsyncTracedStream(raw_response, streamer)
            else:
                metrics = _parse_metrics_from_usage(getattr(raw_response, "usage", None))
                metrics["time_to_first_token"] = time.time() - start
                span.log(
                    metrics=metrics,
                    output=_choices_output(raw_response, audio_format=audio_format),
                    metadata={
                        **_extract_moderation_metadata(raw_response),
                        **_service_tier_metadata(served=getattr(raw_response, "service_tier", None)),
                    },
                )
                return create_response if (raw_requested and hasattr(create_response, "parse")) else raw_response
        except Exception as error:
            span.log(error=error)
            raise
        finally:
            if should_end:
                span.end()

    @classmethod
    def _parse_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        ret = params.pop("span_info", {})
        processed_input = _process_attachments_in_input(params.get("messages"))
        metadata = _filter_metadata(params, _CHAT_COMPLETION_METADATA_PARAMS)
        # DeepSeek uses the SDK's extra_body option for its Chat Completions thinking setting.
        extra_body = params.get("extra_body")
        thinking = extra_body.get("thinking") if isinstance(extra_body, Mapping) else None
        if isinstance(thinking, Mapping) and thinking.get("type") in ("enabled", "disabled"):
            metadata["thinking"] = {"type": thinking["type"]}
        return merge_dicts(
            ret,
            {
                "input": processed_input,
                "metadata": {
                    **metadata,
                    **_service_tier_metadata(requested=params.get("service_tier")),
                },
            },
        )

    @classmethod
    def _postprocess_streaming_results(
        cls,
        all_results: list[Any],
        *,
        audio_format: str | None = None,
    ) -> dict[str, Any]:
        indices: set[int] = set()
        for result in all_results:
            choices = _get_attr_or_item(result, "choices", []) or []
            for choice in choices:
                indices.add(_get_attr_or_item(choice, "index", 0))

        if len(indices) <= 1:
            result = cls._postprocess_streaming_choice(all_results, audio_format=audio_format)
            if indices:
                result["output"][0]["index"] = next(iter(indices))
            return result
        result = cls._postprocess_streaming_choice(all_results, audio_format=audio_format, choice_index=min(indices))
        for index in sorted(indices)[1:]:
            choice = cls._postprocess_streaming_choice(all_results, audio_format=audio_format, choice_index=index)
            result["output"].extend(choice["output"])
        return result

    @classmethod
    def _postprocess_streaming_choice(
        cls, all_results: list[Any], *, audio_format: str | None = None, choice_index: int | None = None
    ) -> dict[str, Any]:
        role = None
        content = None
        refusal = None
        audio: dict[str, Any] | None = None
        tool_calls: list[Any] | None = None
        finish_reason = None
        logprobs_content: list[Any] | None = None
        logprobs_refusal: list[Any] | None = None
        saw_logprobs = False
        metrics: dict[str, float] = {}
        metadata: dict[str, Any] = {}
        for result in all_results:
            metadata.update(_extract_moderation_metadata(result))
            usage = _get_attr_or_item(result, "usage")
            if usage:
                metrics.update(_parse_metrics_from_usage(usage))

            choices = _get_attr_or_item(result, "choices", []) or []
            if choice_index is not None:
                choices = [choice for choice in choices if _get_attr_or_item(choice, "index", 0) == choice_index]
            if not choices:
                continue

            choice = choices[0]
            fr = _get_attr_or_item(choice, "finish_reason")
            if fr is not None:
                finish_reason = fr

            choice_logprobs = _get_attr_or_item(choice, "logprobs")
            if choice_logprobs is not None:
                saw_logprobs = True

                chunk_content_logprobs = _get_attr_or_item(choice_logprobs, "content")
                if chunk_content_logprobs is not None:
                    if logprobs_content is None:
                        logprobs_content = []
                    logprobs_content.extend(chunk_content_logprobs)

                chunk_refusal_logprobs = _get_attr_or_item(choice_logprobs, "refusal")
                if chunk_refusal_logprobs is not None:
                    if logprobs_refusal is None:
                        logprobs_refusal = []
                    logprobs_refusal.extend(chunk_refusal_logprobs)

            delta = _get_attr_or_item(choice, "delta")
            if not delta:
                continue

            if role is None and _get_attr_or_item(delta, "role") is not None:
                role = _get_attr_or_item(delta, "role")

            if _get_attr_or_item(delta, "content") is not None:
                content = (content or "") + _get_attr_or_item(delta, "content")

            if _get_attr_or_item(delta, "refusal") is not None:
                refusal = (refusal or "") + _get_attr_or_item(delta, "refusal")

            # Some OpenAI versions expose this Pydantic extra as a raw dict;
            # newer versions model it as an object.
            delta_audio = _get_attr_or_item(delta, "audio")
            if isinstance(delta_audio, dict) or hasattr(delta_audio, "transcript"):
                if audio is None:
                    audio = {}

                delta_audio_id = _get_attr_or_item(delta_audio, "id")
                if delta_audio_id is not None:
                    audio["id"] = delta_audio_id
                delta_audio_transcript = _get_attr_or_item(delta_audio, "transcript")
                if delta_audio_transcript is not None:
                    audio["transcript"] = (audio.get("transcript") or "") + delta_audio_transcript
                delta_audio_data = _get_attr_or_item(delta_audio, "data")
                if delta_audio_data is not None and BraintrustEnv.CAPTURE_AGENT_AUDIO_ATTACHMENTS.get(False):
                    decoded_audio = _decode_chat_completion_audio_chunk(delta_audio_data)
                    if decoded_audio is not None:
                        audio["_decoded_data"] = (audio.get("_decoded_data") or b"") + decoded_audio
                    else:
                        audio["data"] = (audio.get("data") or "") + delta_audio_data
                delta_audio_expires_at = _get_attr_or_item(delta_audio, "expires_at")
                if delta_audio_expires_at is not None:
                    audio["expires_at"] = delta_audio_expires_at

            if _get_attr_or_item(delta, "tool_calls") is not None:
                delta_tool_calls = _get_attr_or_item(delta, "tool_calls")
                if not delta_tool_calls:
                    continue
                tool_delta = delta_tool_calls[0]

                # pylint: disable=unsubscriptable-object
                tool_id = _get_attr_or_item(tool_delta, "id")
                if not tool_calls or (tool_id and tool_calls[-1]["id"] != tool_id):
                    function_arg = _get_attr_or_item(tool_delta, "function")
                    tool_calls = (tool_calls or []) + [
                        {
                            "id": tool_id,
                            "type": _get_attr_or_item(tool_delta, "type"),
                            "function": {
                                "name": _get_attr_or_item(function_arg, "name"),
                                "arguments": _get_attr_or_item(function_arg, "arguments") or "",
                            },
                        }
                    ]
                else:
                    # pylint: disable=unsubscriptable-object
                    # append to existing tool call
                    function_arg = _get_attr_or_item(tool_delta, "function")
                    args = _get_attr_or_item(function_arg, "arguments") or ""
                    if isinstance(args, str):
                        # pylint: disable=unsubscriptable-object
                        tool_calls[-1]["function"]["arguments"] += args

        processed_audio = (
            _process_chat_completion_audio(audio, audio_format=audio_format) if audio is not None else None
        )
        return {
            "metrics": metrics,
            "metadata": metadata,
            "output": [
                {
                    "index": choice_index if choice_index is not None else 0,
                    "message": {
                        "role": role,
                        "content": content,
                        "tool_calls": tool_calls,
                        **({"refusal": refusal} if refusal is not None else {}),
                        **({"audio": processed_audio} if processed_audio is not None else {}),
                    },
                    "logprobs": (
                        {
                            "content": logprobs_content,
                            "refusal": logprobs_refusal,
                        }
                        if saw_logprobs
                        else None
                    ),
                    "finish_reason": finish_reason,
                }
            ],
        }


class _TracedStream(NamedWrapper):
    """Traced sync stream. Iterates via the traced generator while delegating
    SDK-specific attributes (e.g. .close(), .response) to the original stream."""

    def __init__(
        self,
        original_stream: Any,
        traced_generator: Any,
        on_close: Callable[[], Any] | None = None,
    ) -> None:
        self._traced_generator = traced_generator
        self._on_close = on_close
        super().__init__(original_stream)

    def __iter__(self) -> Any:
        return self

    def __next__(self) -> Any:
        return next(self._traced_generator)

    def __enter__(self) -> Any:
        if hasattr(self._wrapped, "__enter__"):
            self._wrapped.__enter__()
        return self

    def _close_traced_generator(self) -> None:
        close = getattr(self._traced_generator, "close", None)
        if callable(close):
            close()
        # Closing a generator that was never advanced does not run its
        # ``finally`` block. The explicit close callback lets callers finalize
        # spans for streams that are opened and then closed before iteration.
        if self._on_close is not None:
            self._on_close()

    def close(self) -> Any:
        close = getattr(self._wrapped, "close", None)
        try:
            self._close_traced_generator()
        except Exception:
            if callable(close):
                close()
            raise
        if callable(close):
            return close()
        return None

    def __exit__(self, exc_type, exc_val, exc_tb) -> Any:
        result = None
        try:
            self._close_traced_generator()
        except Exception:
            if exc_type is None:
                raise
        finally:
            if hasattr(self._wrapped, "__exit__"):
                result = self._wrapped.__exit__(exc_type, exc_val, exc_tb)
        return result


class _AsyncTracedStream(NamedWrapper):
    """Traced async stream. Iterates via the traced generator while delegating
    SDK-specific attributes (e.g. .close(), .response) to the original stream."""

    def __init__(
        self,
        original_stream: Any,
        traced_generator: Any,
        on_close: Callable[[], Any] | None = None,
    ) -> None:
        self._traced_generator = traced_generator
        self._on_close = on_close
        super().__init__(original_stream)

    def __aiter__(self) -> Any:
        return self

    async def __anext__(self) -> Any:
        return await self._traced_generator.__anext__()

    async def __aenter__(self) -> Any:
        if hasattr(self._wrapped, "__aenter__"):
            await self._wrapped.__aenter__()
        return self

    async def _aclose_traced_generator(self) -> None:
        aclose = getattr(self._traced_generator, "aclose", None)
        if callable(aclose):
            await aclose()
        else:
            close = getattr(self._traced_generator, "close", None)
            if callable(close):
                close()
        # Closing a generator that was never advanced does not run its
        # ``finally`` block. The explicit close callback lets callers finalize
        # spans for streams that are opened and then closed before iteration.
        if self._on_close is not None:
            result = self._on_close()
            if inspect.isawaitable(result):
                await result

    async def aclose(self) -> Any:
        aclose = getattr(self._wrapped, "aclose", None)
        close = getattr(self._wrapped, "close", None)
        try:
            await self._aclose_traced_generator()
        except Exception:
            if callable(aclose):
                await aclose()
            elif callable(close):
                result = close()
                if inspect.isawaitable(result):
                    await result
            raise
        if callable(aclose):
            return await aclose()
        if callable(close):
            result = close()
            if inspect.isawaitable(result):
                return await result
            return result
        return None

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> Any:
        result = None
        try:
            await self._aclose_traced_generator()
        except Exception:
            if exc_type is None:
                raise
        finally:
            if hasattr(self._wrapped, "__aexit__"):
                result = await self._wrapped.__aexit__(exc_type, exc_val, exc_tb)
        return result


class _TracedAgentSessionStream(_TracedStream):
    """Agent session stream methods must drain through the traced iterator."""

    def with_result_collection(self) -> Any:
        self._wrapped.with_result_collection()
        return self

    def get_final_result(self) -> Any:
        self._wrapped.with_result_collection()
        for _ in self:
            pass
        return self._wrapped.get_final_result()


class _AsyncTracedAgentSessionStream(_AsyncTracedStream):
    """Async agent session stream methods must drain through the traced iterator."""

    def with_result_collection(self) -> Any:
        self._wrapped.with_result_collection()
        return self

    async def get_final_result(self) -> Any:
        self._wrapped.with_result_collection()
        async for _ in self:
            pass
        result = self._wrapped.get_final_result()
        if inspect.isawaitable(result):
            return await result
        return result


class _RawResponseWithTracedStream(NamedWrapper):
    """Proxy for LegacyAPIResponse that replaces parse() with a traced stream,
    so that with_raw_response + stream=True preserves both headers and tracing."""

    def __init__(self, raw_response: Any, traced_stream: Any, *, async_parse: bool = False) -> None:
        self._traced_stream = traced_stream
        self._async_parse = async_parse
        super().__init__(raw_response)

    def parse(self, *args: Any, **kwargs: Any) -> Any:
        if self._async_parse:
            return self._aparse()
        return self._traced_stream

    async def _aparse(self) -> Any:
        return self._traced_stream


_RESPONSE_TOOL_ITEM_INPUT_KEYS = {
    "function_call": ("arguments",),
    "web_search_call": ("action",),
    "file_search_call": ("queries",),
    "code_interpreter_call": ("code", "container_id"),
    "computer_call": ("action",),
    "image_generation_call": (),
    "mcp_call": ("arguments",),
}


def _maybe_parse_json_string(value: Any) -> Any:
    if not isinstance(value, str):
        return value

    stripped = value.strip()
    if not stripped or stripped[0] not in "[{":
        return value

    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return value


def _serialize_response_output_items(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []

    items = value if isinstance(value, Iterable) and not isinstance(value, (str, bytes, Mapping)) else [value]
    serialized_items = []
    for item in items:
        item_type = getattr(item, "type", item.get("type") if isinstance(item, Mapping) else None)
        if item_type not in _RESPONSE_TOOL_ITEM_INPUT_KEYS:
            continue
        item_dict = _try_to_dict(item)
        if isinstance(item_dict, dict):
            serialized_items.append(item_dict)
    return serialized_items


def _response_tool_span_name(item: dict[str, Any]) -> str:
    if item.get("server_label") and item.get("name"):
        return f"{item['server_label']}.{item['name']}"
    if item.get("name"):
        return str(item["name"])
    return str(item.get("type") or "response_tool")


def _response_tool_span_input(item: dict[str, Any]) -> Any:
    input_keys = _RESPONSE_TOOL_ITEM_INPUT_KEYS.get(item.get("type"), ())
    if not input_keys:
        return None

    input_data = clean_nones({key: _maybe_parse_json_string(item.get(key)) for key in input_keys})
    if not input_data:
        return None

    if input_keys == ("arguments",):
        return input_data["arguments"]
    return input_data


def _response_tool_span_output(item: dict[str, Any]) -> Any:
    if item.get("type") == "function_call":
        return None

    excluded_keys = {
        "id",
        "type",
        "name",
        "call_id",
        "server_label",
        "error",
        "svg_usage",
        *(_RESPONSE_TOOL_ITEM_INPUT_KEYS.get(item.get("type"), ())),
    }
    output = clean_nones(
        {
            key: _maybe_parse_json_string(value) if key in {"output", "error"} else value
            for key, value in item.items()
            if key not in excluded_keys
        }
    )
    return output or None


def _response_tool_span_error(item: dict[str, Any]) -> Any:
    error = item.get("error")
    if error is None:
        return None
    parsed_error = _maybe_parse_json_string(error)
    if isinstance(parsed_error, (dict, list)):
        return parsed_error
    return str(parsed_error)


def _response_tool_span_metadata(item: dict[str, Any]) -> dict[str, Any] | None:
    return (
        clean_nones(
            {
                "tool_type": item.get("type"),
                "tool_id": item.get("id"),
                "call_id": item.get("call_id"),
                "status": item.get("status"),
                "server_label": item.get("server_label"),
                **_svg_usage_metadata(item),
            }
        )
        or None
    )


def _log_response_tool_spans(output: Any, *, parent_export: str | None) -> None:
    for item in _serialize_response_output_items(output):
        span_args = {
            "name": _response_tool_span_name(item),
            "type": SpanTypeAttribute.TOOL,
            "input": _response_tool_span_input(item),
            "metadata": _response_tool_span_metadata(item),
        }
        if parent_export is not None:
            span_args["parent"] = parent_export

        with start_span(**span_args) as tool_span:
            error = _response_tool_span_error(item)
            if error is not None:
                tool_span.log(error=error)
                continue

            output_data = _response_tool_span_output(item)
            if output_data is not None:
                tool_span.log(output=output_data)


_AGENT_TOOL_ITEM_INPUT_KEYS = {
    "command_execution": ("command", "cwd"),
    "mcp_call": ("arguments",),
    "web_search_call": ("action",),
    "computer_use_call": ("title",),
    "browser_authentication_request": ("request_id",),
    "computer_use_approval_request": ("request_id", "request"),
    "computer_use_approval_request_result": ("request_id",),
    "create_subagent_call": ("content", "model", "reasoning_effort"),
    "send_subagent_input_call": ("content", "recipient_agent_id"),
    "resume_subagent_call": ("recipient_agent_id",),
    "wait_for_subagents_call": ("recipient_agent_ids",),
    "interrupt_subagent_call": ("recipient_agent_id",),
    "close_subagent_call": ("recipient_agent_id",),
}

_AGENT_TOOL_ITEM_OUTPUT_KEYS = {
    "command_execution": ("output", "exit_code", "duration_ms"),
    "mcp_call": ("output",),
    "computer_use_approval_request_result": ("response",),
}

_AGENT_TURN_EVENTS = {
    "agent.session.turn.created",
    "agent.session.turn.in_progress",
    "agent.session.turn.completed",
    "agent.session.turn.failed",
    "agent.session.turn.cancelled",
}

_AGENT_TERMINAL_TURN_EVENTS = {
    "agent.session.turn.completed",
    "agent.session.turn.failed",
    "agent.session.turn.cancelled",
}


def _normalize_agent_tools(tools: Any) -> Any:
    """Normalize function definitions while leaving built-in tool config untouched."""
    if not isinstance(tools, (list, tuple)):
        return tools

    normalized = None
    for index, tool in enumerate(tools):
        if not isinstance(tool, dict) or tool.get("type") != "function":
            continue
        if normalized is None:
            normalized = list(tools)
        normalized[index] = {
            "type": "function",
            "function": clean_nones(
                {
                    "name": tool.get("name"),
                    "description": tool.get("description"),
                    "parameters": tool.get("parameters"),
                }
            ),
        }
    return normalized if normalized is not None else tools


def _agent_session_params(params: dict[str, Any]) -> dict[str, Any]:
    metadata = clean_nones(_filter_metadata(params, ("agent_id", "spend_control", "access_programs")))
    # Not cleaned with the others: an explicit None disables session expiration.
    if "expires_after" in params and not _is_not_given(params["expires_after"]):
        metadata["expires_after"] = params["expires_after"]
    agent = params.get("agent")
    if isinstance(agent, dict):
        metadata.update(
            clean_nones(
                {
                    key: agent.get(key)
                    for key in ("model", "instructions", "reasoning", "service_tier", "text", "multi_agent")
                }
            )
        )
        tools = agent.get("tools")
        if tools:
            metadata["tools"] = _normalize_agent_tools(tools)

    # OpenAI 3.73 made `environment` optional: an omitted one falls back to the
    # agent's default environment.
    environment = params.get("environment")
    if environment is None and isinstance(agent, dict):
        environment = agent.get("default_environment")
    if isinstance(environment, dict) and environment.get("type") is not None:
        metadata["environment_type"] = environment["type"]

    return {
        "input": _process_attachments_in_input(params.get("input")),
        "metadata": metadata,
    }


def _agent_tool_span_name(item: Any) -> str:
    server_label = getattr(item, "server_label", None)
    name = getattr(item, "name", None)
    if server_label and name:
        return f"{server_label}.{name}"
    return str(name or item.type)


def _agent_tool_span_data(item: Any, keys: tuple[str, ...]) -> Any:
    values = clean_nones({key: value for key in keys if (value := getattr(item, key, None)) is not None})
    if not values:
        return None
    if keys == ("arguments",):
        return values["arguments"]
    return values


def _agent_tool_span_metadata(item: Any) -> dict[str, Any]:
    return clean_nones(
        {
            "tool_type": item.type,
            "tool_id": item.id,
            "call_id": getattr(item, "call_id", None),
            "status": getattr(item, "status", None),
            "turn_id": item.turn_id,
            "server_label": getattr(item, "server_label", None),
            "agent_id": getattr(item, "agent_id", None),
            "sender_agent_id": getattr(item, "sender_agent_id", None),
        }
    )


def _agent_tool_span_error(item: Any) -> Any:
    error = getattr(item, "error", None)
    if error is not None:
        return error
    if getattr(item, "status", None) == "failed":
        return "Agent tool call failed"
    return None


class _AgentSessionTrace:
    """Accumulate one directly streamed Agents API turn into a task span."""

    def __init__(self, span: Span, start_time: float) -> None:
        self.span = span
        self.start_time = start_time
        self.parent_export = span.export()
        self.root_turn_id: str | None = None
        self.tool_start_times: dict[str, float] = {}
        self.first_token_logged = False
        self.finished = False

    def observe(self, event: Any) -> None:
        event_type = event.type
        if event_type in {
            "agent.session.created",
            "agent.session.in_progress",
            "agent.session.idle",
            "agent.session.budget_reached",
        }:
            self._observe_session(event.session)

        if event_type in _AGENT_TURN_EVENTS and event.turn.subagent_id is None:
            self.root_turn_id = event.turn_id
            if event_type in _AGENT_TERMINAL_TURN_EVENTS:
                self._observe_terminal_turn(event)

        if event_type in {"agent.session.turn.output_text.delta", "agent.session.turn.output_text.done"}:
            if event.turn_id == self.root_turn_id and not self.first_token_logged:
                text = getattr(event, "delta", None) or getattr(event, "text", None)
                if text:
                    self.span.log(metrics={"time_to_first_token": time.time() - self.start_time})
                    self.first_token_logged = True

        if event_type == "agent.session.turn.item.added":
            item = event.item
            if item.type in _AGENT_TOOL_ITEM_INPUT_KEYS:
                self.tool_start_times[item.id] = time.time()

        if event_type == "agent.session.turn.item.done":
            self._observe_completed_item(event.item)

        if event_type == "error":
            self.span.log(error=event.error)
        elif event_type == "agent.session.failed":
            self.span.log(error=event.session.error or "Agent session failed")
        elif event_type == "agent.session.environment.failed":
            self.span.log(error=event.environment.error or "Agent session environment failed")

    def _observe_session(self, session: Any) -> None:
        metadata = clean_nones(
            {
                "session_id": session.id,
                "session_status": session.status,
                "agent_id": session.agent.id,
                "model": session.agent.model,
                "agent_name": session.agent.name,
                "environment_type": session.environment.type,
            }
        )
        spend_control = getattr(session, "spend_control", None)
        if spend_control is not None:
            metadata["spend_control"] = {
                "limit": _get_attr_or_item(spend_control, "limit"),
                "consumed": _get_attr_or_item(spend_control, "consumed"),
            }
        self.span.log(metadata=metadata)

    def _observe_completed_item(self, item: Any) -> None:
        if item.type == "message" and item.phase == "final_answer":
            if item.turn_id == self.root_turn_id:
                self.span.log(output="".join(part.text for part in item.content))
            return

        if item.type not in _AGENT_TOOL_ITEM_INPUT_KEYS:
            return

        start_time = self.tool_start_times.pop(item.id, None)
        with start_span(
            name=_agent_tool_span_name(item),
            type=SpanTypeAttribute.TOOL,
            start_time=start_time,
            set_current=False,
            parent=self.parent_export,
            input=_agent_tool_span_data(item, _AGENT_TOOL_ITEM_INPUT_KEYS[item.type]),
            metadata=_agent_tool_span_metadata(item),
        ) as tool_span:
            error = _agent_tool_span_error(item)
            if error is not None:
                tool_span.log(error=error)
            output = _agent_tool_span_output(item)
            if output is not None:
                tool_span.log(output=output)

    def _observe_terminal_turn(self, event: Any) -> None:
        turn = event.turn
        self.span.log(
            metadata=clean_nones(
                {
                    "session_id": event.session_id,
                    "turn_id": event.turn_id,
                    "agent_id": turn.agent_id,
                    "status": turn.status,
                }
            )
        )
        self.span.log(metrics=_parse_metrics_from_usage(event.usage or turn.usage))
        if turn.status == "failed":
            self.span.log(error=turn.error or "Agent turn failed")
        elif turn.status == "cancelled":
            self.span.log(error="Agent turn cancelled")

    def finish(self) -> None:
        if self.finished:
            return
        self.finished = True
        self.span.end()


def _agent_tool_span_output(item: Any) -> Any:
    if item.type == "computer_use_call":
        output = getattr(item, "output", None)
        screenshot = getattr(output, "image_url", None)
        if screenshot is None and isinstance(output, Mapping):
            screenshot = output.get("image_url")
        if screenshot is not None:
            resolved = _materialize_attachment(screenshot, prefix="computer_use_screenshot")
            if resolved is not None:
                output_data = _try_to_dict(output)
                if isinstance(output_data, dict):
                    return {
                        **output_data,
                        "image_url": resolved.multimodal_part_payload["image_url"],
                    }
                return resolved.multimodal_part_payload
        return output

    return _agent_tool_span_data(item, _AGENT_TOOL_ITEM_OUTPUT_KEYS.get(item.type, ()))


class AgentSessionWrapper:
    def __init__(self, create_fn: Callable[..., Any] | None, acreate_fn: Callable[..., Any] | None) -> None:
        self.create_fn = create_fn
        self.acreate_fn = acreate_fn

    def create(self, *args: Any, **kwargs: Any) -> Any:
        raw_requested = _raw_response_requested(kwargs)
        params = _agent_session_params(kwargs)
        span = start_span(
            name="openai.agents.sessions.create",
            span_attributes={"type": SpanTypeAttribute.TASK},
            **params,
        )
        start_time = time.time()
        try:
            create_response = self.create_fn(*args, **kwargs)
            if raw_requested:
                stream = create_response.parse()
                log_headers(create_response, span)
            else:
                stream = create_response
        except Exception as error:
            span.log(error=error)
            span.end()
            raise

        trace = _AgentSessionTrace(span, start_time)

        def gen():
            try:
                for event in stream:
                    trace.observe(event)
                    yield event
            except Exception as error:
                span.log(error=error)
                raise
            finally:
                trace.finish()

        traced_stream = _TracedAgentSessionStream(stream, gen(), trace.finish)
        if raw_requested:
            return _RawResponseWithTracedStream(create_response, traced_stream)
        return traced_stream

    async def acreate(self, *args: Any, **kwargs: Any) -> Any:
        raw_requested = _raw_response_requested(kwargs)
        params = _agent_session_params(kwargs)
        span = start_span(
            name="openai.agents.sessions.create",
            span_attributes={"type": SpanTypeAttribute.TASK},
            **params,
        )
        start_time = time.time()
        try:
            create_response = await self.acreate_fn(*args, **kwargs)
            parse_was_awaitable = False
            if raw_requested:
                stream = create_response.parse()
                if inspect.isawaitable(stream):
                    parse_was_awaitable = True
                    stream = await stream
                log_headers(create_response, span)
            else:
                stream = create_response
        except Exception as error:
            span.log(error=error)
            span.end()
            raise

        trace = _AgentSessionTrace(span, start_time)

        async def gen():
            try:
                async for event in stream:
                    trace.observe(event)
                    yield event
            except Exception as error:
                span.log(error=error)
                raise
            finally:
                trace.finish()

        traced_stream = _AsyncTracedAgentSessionStream(stream, gen(), trace.finish)
        if raw_requested:
            return _RawResponseWithTracedStream(
                create_response,
                traced_stream,
                async_parse=parse_was_awaitable,
            )
        return traced_stream


class ResponseWrapper:
    def __init__(
        self,
        create_fn: Callable[..., Any] | None,
        acreate_fn: Callable[..., Any] | None,
        name: str = "openai.responses.create",
        return_raw: bool = False,
    ):
        self.create_fn = create_fn
        self.acreate_fn = acreate_fn
        self.name = name
        self.return_raw = return_raw

    def create(self, *args: Any, **kwargs: Any) -> Any:
        raw_requested = self.return_raw or _raw_response_requested(kwargs)
        params = self._parse_params(kwargs)
        stream = kwargs.get("stream", False)

        span = start_span(**merge_dicts(dict(name=self.name, span_attributes={"type": SpanTypeAttribute.LLM}), params))
        should_end = True

        try:
            start = time.time()
            create_response = self.create_fn(*args, **kwargs)
            if hasattr(create_response, "parse"):
                raw_response = create_response.parse()
                log_headers(create_response, span)
            else:
                raw_response = create_response
            if stream:

                def gen():
                    try:
                        first = True
                        all_results = []
                        served_tier = _ServedServiceTierTracker(span)
                        for item in raw_response:
                            if first:
                                span.log(
                                    metrics={
                                        "time_to_first_token": time.time() - start,
                                    }
                                )
                                first = False
                            served_tier.observe(_responses_event_served_tier(item))
                            all_results.append(item)
                            yield item

                        event_data = self._postprocess_streaming_results(all_results)
                        span.log(**event_data)
                        _log_response_tool_spans(event_data.get("output"), parent_export=span.export())
                    finally:
                        span.end()

                should_end = False
                if raw_requested and hasattr(create_response, "parse"):
                    return _RawResponseWithTracedStream(create_response, _TracedStream(raw_response, gen()))
                return _TracedStream(raw_response, gen())
            else:
                event_data = self._parse_event_from_result(raw_response)
                if "metrics" not in event_data:
                    event_data["metrics"] = {}
                event_data["metrics"]["time_to_first_token"] = time.time() - start
                span.log(**event_data)
                _log_response_tool_spans(event_data.get("output"), parent_export=span.export())
                return create_response if (raw_requested and hasattr(create_response, "parse")) else raw_response
        finally:
            if should_end:
                span.end()

    async def acreate(self, *args: Any, **kwargs: Any) -> Any:
        raw_requested = self.return_raw or _raw_response_requested(kwargs)
        params = self._parse_params(kwargs)
        stream = kwargs.get("stream", False)

        span = start_span(**merge_dicts(dict(name=self.name, span_attributes={"type": SpanTypeAttribute.LLM}), params))
        should_end = True

        try:
            start = time.time()
            create_response = await self.acreate_fn(*args, **kwargs)
            parse_was_awaitable = False
            if hasattr(create_response, "parse"):
                raw_response = create_response.parse()
                if inspect.isawaitable(raw_response):
                    parse_was_awaitable = True
                    raw_response = await raw_response
                log_headers(create_response, span)
            else:
                raw_response = create_response
            if stream:

                async def gen():
                    try:
                        first = True
                        all_results = []
                        served_tier = _ServedServiceTierTracker(span)
                        async for item in raw_response:
                            if first:
                                span.log(
                                    metrics={
                                        "time_to_first_token": time.time() - start,
                                    }
                                )
                                first = False
                            served_tier.observe(_responses_event_served_tier(item))
                            all_results.append(item)
                            yield item

                        event_data = self._postprocess_streaming_results(all_results)
                        span.log(**event_data)
                        _log_response_tool_spans(event_data.get("output"), parent_export=span.export())
                    finally:
                        span.end()

                should_end = False
                streamer = gen()
                if raw_requested and hasattr(create_response, "parse"):
                    return _RawResponseWithTracedStream(
                        create_response,
                        _AsyncTracedStream(raw_response, streamer),
                        async_parse=parse_was_awaitable,
                    )
                return _AsyncTracedStream(raw_response, streamer)
            else:
                event_data = self._parse_event_from_result(raw_response)
                if "metrics" not in event_data:
                    event_data["metrics"] = {}
                event_data["metrics"]["time_to_first_token"] = time.time() - start
                span.log(**event_data)
                _log_response_tool_spans(event_data.get("output"), parent_export=span.export())
                return create_response if (raw_requested and hasattr(create_response, "parse")) else raw_response
        finally:
            if should_end:
                span.end()

    @classmethod
    def _parse_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        ret = params.pop("span_info", {})
        processed_input = _process_attachments_in_input(params.get("input"))
        instructions = params.get("instructions")
        if isinstance(instructions, str):
            if isinstance(processed_input, str):
                processed_input = [{"role": "user", "content": processed_input}]
            if isinstance(processed_input, list):
                processed_input = [{"role": "system", "content": instructions}, *processed_input]
        return merge_dicts(
            ret,
            {
                "input": processed_input,
                "metadata": {
                    **_filter_metadata(params, _RESPONSES_METADATA_PARAMS),
                    **_service_tier_metadata(requested=params.get("service_tier")),
                },
            },
        )

    @classmethod
    def _parse_event_from_result(cls, result: Any) -> dict[str, Any]:
        data: dict[str, Any] = {"metrics": {}}

        if not result:
            return data

        output = getattr(result, "output", None)
        if output is not None:
            data["output"] = output

        metadata = {}
        for key in _RESPONSES_RESULT_METADATA_KEYS:
            value = getattr(result, key, None)
            if value is not None:
                metadata[key] = value
        metadata.update(_service_tier_metadata(served=getattr(result, "service_tier", None)))
        if metadata:
            data["metadata"] = metadata

        usage = getattr(result, "usage", None)
        if usage is not None:
            data["metrics"] = _parse_metrics_from_usage(usage)

        return data

    @classmethod
    def _postprocess_streaming_results(cls, all_results: list[Any]) -> dict[str, Any]:
        """Process streaming results - minimal version focused on metrics extraction."""
        metrics = {}
        metadata = {}
        output = []

        for result in all_results:
            usage = getattr(result, "usage", None)
            if getattr(result, "type", None) in ("response.completed", "response.incomplete", "response.failed"):
                tool_usage = getattr(getattr(result, "response", None), "tool_usage", None)
                if tool_usage is not None:
                    metadata["tool_usage"] = tool_usage
            if (
                not usage
                and hasattr(result, "type")
                and result.type in ("response.completed", "response.incomplete", "response.failed")
                and hasattr(result, "response")
            ):
                metadata.update(_extract_moderation_metadata(result.response))
                # Handle summaries from the terminal response if present
                if hasattr(result.response, "output") and result.response.output:
                    output_by_id = {item.get("id"): item for item in output if item.get("id")}
                    for output_item in result.response.output:
                        if hasattr(output_item, "summary") and output_item.summary:
                            matched = output_by_id.get(output_item.id)
                            if matched:
                                matched["summary"] = output_item.summary
                usage = getattr(result.response, "usage", None)

            if usage:
                parsed_metrics = _parse_metrics_from_usage(usage)
                metrics.update(parsed_metrics)

            # Skip processing if result doesn't have a type attribute
            if not hasattr(result, "type"):
                continue

            if result.type == "response.output_item.added":
                item_data = {"id": result.item.id, "type": result.item.type}
                if hasattr(result.item, "role"):
                    item_data["role"] = result.item.role
                output.append(item_data)
                continue

            if result.type in ("response.completed", "response.incomplete", "response.failed"):
                if hasattr(result, "response") and hasattr(result.response, "output"):
                    metadata.update(_extract_moderation_metadata(result.response))
                    return {
                        "metrics": metrics,
                        "metadata": metadata,
                        "output": result.response.output,
                    }
                continue

            # Handle output_index based updates
            if hasattr(result, "output_index"):
                output_index = result.output_index
                if output_index < len(output):
                    current_output = output[output_index]

                    if result.type == "response.output_item.done":
                        status = getattr(result.item, "status", None)
                        if status is not None:
                            current_output["status"] = status
                        continue

                    if result.type == "response.output_item.delta":
                        current_output["delta"] = result.delta
                        continue

                    # Handle content_index based updates
                    if hasattr(result, "content_index"):
                        if "content" not in current_output:
                            current_output["content"] = []
                        content_index = result.content_index
                        # Fill any gaps in the content array
                        while len(current_output["content"]) <= content_index:
                            current_output["content"].append({})
                        current_content = current_output["content"][content_index]
                        current_content["type"] = "output_text"
                        if hasattr(result, "delta") and result.delta:
                            current_content["text"] = (current_content.get("text") or "") + result.delta

                        if result.type == "response.output_text.annotation.added":
                            annotation_index = result.annotation_index
                            if "annotations" not in current_content:
                                current_content["annotations"] = []
                            # Fill any gaps in the annotations array
                            while len(current_content["annotations"]) <= annotation_index:
                                current_content["annotations"].append({})
                            current_content["annotations"][annotation_index] = result.annotation

        return {
            "metrics": metrics,
            "metadata": metadata,
            "output": output,
        }


def _extract_images_output(response: dict[str, Any]) -> dict[str, Any]:
    images = []
    output_format = response.get("output_format")

    for index, image in enumerate(response.get("data") or []):
        image_dict = _try_to_dict(image)
        if not isinstance(image_dict, dict):
            continue

        image_entry = clean_nones(
            {
                "revised_prompt": image_dict.get("revised_prompt"),
            }
        )

        if isinstance(image_dict.get("url"), str):
            image_entry["image_url"] = {"url": image_dict["url"]}

        b64_json = image_dict.get("b64_json")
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
            "created": response.get("created"),
            "background": response.get("background"),
            "output_format": output_format,
            "quality": response.get("quality"),
            "size": response.get("size"),
            "images_count": len(images),
            "images": images,
        }
    )


class BaseWrapper(abc.ABC):
    _log_headers = staticmethod(log_headers)

    def __init__(self, create_fn: Callable[..., Any] | None, acreate_fn: Callable[..., Any] | None, name: str):
        self._create_fn = create_fn
        self._acreate_fn = acreate_fn
        self._name = name

    @abc.abstractmethod
    def process_output(self, response: dict[str, Any], span: Span):
        """Process the API response and log relevant information to the span."""
        pass

    def create(self, *args: Any, **kwargs: Any) -> Any:
        params = self._parse_params(kwargs)

        with start_span(
            **merge_dicts(dict(name=self._name, span_attributes={"type": SpanTypeAttribute.LLM}), params)
        ) as span:
            create_response = self._create_fn(*args, **kwargs)
            if hasattr(create_response, "parse"):
                raw_response = create_response.parse()
                self._log_headers(create_response, span)
            else:
                raw_response = create_response

            self.process_output(raw_response, span)
            return raw_response

    async def acreate(self, *args: Any, **kwargs: Any) -> Any:
        params = self._parse_params(kwargs)

        with start_span(
            **merge_dicts(dict(name=self._name, span_attributes={"type": SpanTypeAttribute.LLM}), params)
        ) as span:
            create_response = await self._acreate_fn(*args, **kwargs)
            if hasattr(create_response, "parse"):
                raw_response = create_response.parse()
                if inspect.isawaitable(raw_response):
                    raw_response = await raw_response
                self._log_headers(create_response, span)
            else:
                raw_response = create_response
            self.process_output(raw_response, span)
            return raw_response

    _metadata_params: tuple[str, ...] = ()

    @classmethod
    def _parse_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        ret = params.pop("span_info", {})
        processed_input = _process_attachments_in_input(params.get("input"))
        return merge_dicts(
            ret,
            {
                "input": processed_input,
                "metadata": _filter_metadata(params, cls._metadata_params),
            },
        )


class _ImageBaseWrapper(BaseWrapper):
    def _log_result(self, log_response: Any, start: float, span: Span) -> None:
        end = time.time()
        metrics = _timing_metrics(start, end)
        metadata = _svg_usage_metadata(log_response)
        if isinstance(log_response, dict):
            metrics.update(_parse_metrics_from_usage(log_response.get("usage")))
            if isinstance(served_model := log_response.get("model"), str):
                # The response names the dated model that served the request.
                metadata["model"] = served_model
        output = _extract_images_output(log_response) if isinstance(log_response, dict) else log_response
        span.log(metrics=metrics, output=output, metadata=metadata)

    def create(self, *args: Any, **kwargs: Any) -> Any:
        params = self._parse_params(kwargs)

        with start_span(
            **merge_dicts(dict(name=self._name, span_attributes={"type": SpanTypeAttribute.LLM}), params)
        ) as span:
            start = time.time()
            create_response = self._create_fn(*args, **kwargs)
            if hasattr(create_response, "parse"):
                raw_response = create_response.parse()
                log_headers(create_response, span)
            else:
                raw_response = create_response

            self._log_result(_try_to_dict(raw_response), start, span)
            return raw_response

    async def acreate(self, *args: Any, **kwargs: Any) -> Any:
        params = self._parse_params(kwargs)

        with start_span(
            **merge_dicts(dict(name=self._name, span_attributes={"type": SpanTypeAttribute.LLM}), params)
        ) as span:
            start = time.time()
            create_response = await self._acreate_fn(*args, **kwargs)
            if hasattr(create_response, "parse"):
                raw_response = create_response.parse()
                log_headers(create_response, span)
            else:
                raw_response = create_response

            self._log_result(_try_to_dict(raw_response), start, span)
            return raw_response

    def process_output(self, response: Any, span: Span):
        output = _extract_images_output(response) if isinstance(response, dict) else response
        span.log(output=output)

    @classmethod
    def _parse_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        ret = params.pop("span_info", {})
        prompt = params.get("prompt")
        image = params.get("image")
        mask = params.get("mask")

        input_data = clean_nones(
            {
                "prompt": prompt,
                "image": _materialize_logged_file_input(image),
                "mask": _materialize_logged_file_input(mask),
            }
        )

        return merge_dicts(
            ret,
            {
                "input": prompt if (prompt is not None and len(input_data) == 1) else (input_data or None),
                "metadata": _filter_metadata(params, _IMAGE_METADATA_PARAMS),
            },
        )


class ImageGenerateWrapper(_ImageBaseWrapper):
    def __init__(self, create_fn: Callable[..., Any] | None, acreate_fn: Callable[..., Any] | None):
        super().__init__(create_fn, acreate_fn, "Image Generation")


class ImageEditWrapper(_ImageBaseWrapper):
    def __init__(self, create_fn: Callable[..., Any] | None, acreate_fn: Callable[..., Any] | None):
        super().__init__(create_fn, acreate_fn, "Image Edit")


class ImageVariationWrapper(_ImageBaseWrapper):
    def __init__(self, create_fn: Callable[..., Any] | None, acreate_fn: Callable[..., Any] | None):
        super().__init__(create_fn, acreate_fn, "Image Variation")


class EmbeddingWrapper(BaseWrapper):
    _metadata_params = _EMBEDDING_METADATA_PARAMS

    def __init__(self, create_fn: Callable[..., Any] | None, acreate_fn: Callable[..., Any] | None):
        super().__init__(create_fn, acreate_fn, "Embedding")

    def process_output(self, response: Any, span: Span):
        usage = _get_attr_or_item(response, "usage")
        metrics = _parse_metrics_from_usage(usage)
        data = _get_attr_or_item(response, "data")
        embedding = _get_attr_or_item(data[0], "embedding")
        span.log(
            metrics=metrics,
            # TODO: Add a flag to control whether to log the full embedding vector,
            # possibly w/ JSON compression.
            output={"embedding_length": len(embedding)},
        )


def _decision_question_ids(questions: list[dict[str, Any]]) -> list[str]:
    names = {question.get("name") for question in questions if isinstance(question.get("name"), str)}
    used: set[str] = set()
    ids = []
    for index, question in enumerate(questions):
        identifier = question.get("name")
        if not isinstance(identifier, str) or not identifier or identifier in used:
            identifier = f"question_{index}"
            while identifier in names or identifier in used:
                identifier += "_"
        used.add(identifier)
        ids.append(identifier)
    return ids


def _decision_choice_keys(question: dict[str, Any]) -> dict[tuple[type, Any], str]:
    choices = question.get("choices", [])
    string_values = {choice["value"] for choice in choices if isinstance(choice.get("value"), str)}
    keys = {}
    for choice in choices:
        value = choice["value"]
        key = value
        if isinstance(value, bool):
            key = str(value).lower()
            while key in string_values:
                key = f"boolean:{key}"
        keys[type(value), value] = key
    return keys


def _decisions_input(
    state: Any, questions: Any, *, media_transform: Callable[[Any], Any] | None = None
) -> dict[str, Any]:
    try:
        # A provider transform handles media within the shared fallback boundary.
        if media_transform is None:
            state = _process_attachments_in_input(state)
        if isinstance(questions, Mapping):
            return _question_span_input(state, questions, media_transform=media_transform)
        questions = [_try_to_dict(question) for question in questions]
        normalized = []
        for identifier, question in zip(_decision_question_ids(questions), questions):
            kind = question.get("type")
            payload = {
                "id": identifier,
                "type": "boolean" if kind == "predicate" else kind,
                "instructions": question.get("instructions"),
            }
            if kind == "choice":
                keys = _decision_choice_keys(question)
                payload["criteria"] = {
                    keys[type(choice["value"]), choice["value"]]: choice.get("description")
                    for choice in question.get("choices", [])
                }
            elif kind == "score":
                payload["criteria"] = [
                    {key: level[key] for key in ("label", "description") if key in level}
                    for level in question.get("levels", [])
                ]
            normalized.append(payload)
        return _question_span_input(state, normalized, media_transform=media_transform)
    except Exception:
        _log.debug("Failed to normalize Decisions questions", exc_info=True)
        return {"state": state, "questions": []}


def _decisions_output(answers: Any, questions: Any, span_input: Any = None) -> dict[str, Any]:
    try:
        if isinstance(answers, Mapping):
            return _question_span_output(answers, span_input)
        questions = [_try_to_dict(question) for question in questions]
        identifiers = _decision_question_ids(questions)
        named_questions = {
            question["name"]: (identifier, question)
            for identifier, question in zip(identifiers, questions)
            if question.get("name") == identifier
        }
        answers = [_try_to_dict(answer) for answer in answers or []]
        named_answer_ids = {
            answer["name"] for answer in answers if isinstance(answer, dict) and answer.get("name") in named_questions
        }
        remaining_questions = iter(
            (identifier, question)
            for identifier, question in zip(identifiers, questions)
            if identifier not in named_answer_ids
        )
        normalized = []
        # Reserve named matches before pairing the remaining answers and
        # questions in order, so reordering cannot duplicate a question ID.
        for answer in answers:
            if not isinstance(answer, dict):
                continue
            match = named_questions.pop(answer.get("name"), None)
            if match is None:
                match = next(remaining_questions, None)
            if match is None:
                continue
            identifier, question = match
            kind = answer.get("type")
            payload = {"id": identifier, "type": "boolean" if kind == "predicate" else kind}
            for key in ("noul", "probability", "score", "confidence", "box", "image_path"):
                if key in answer:
                    payload[key] = _try_to_dict(answer[key]) if key == "box" else answer[key]
            if kind == "choice":
                keys = _decision_choice_keys(question)
                if "choice" in answer:
                    value = answer["choice"]
                    payload["choice"] = keys.get((type(value), value), str(value))
                if "probabilities" in answer:
                    payload["probabilities"] = {
                        keys.get((type(item["value"]), item["value"]), str(item["value"])): item["probability"]
                        for item in answer["probabilities"]
                    }
            elif kind == "score" and "probabilities" in answer:
                payload["probabilities"] = {
                    str(item["value"]): item["probability"] for item in answer["probabilities"]
                }
                payload["legend"] = {str(item["value"]): item["label"] for item in answer["probabilities"]}
            normalized.append(payload)
        return _question_span_output(normalized, span_input)
    except Exception:
        _log.debug("Failed to normalize Decisions answers", exc_info=True)
        return {"answers": []}


def _materialize_decision_items(values: Any, nested_fields: tuple[str, ...]) -> Any:
    if not isinstance(values, Iterable) or isinstance(values, (str, bytes, Mapping)):
        return values
    # Logging and the SDK must see the same values without consuming a caller's
    # iterators twice or replacing fields on their objects.
    items = []
    for item in values:
        if isinstance(item, Mapping):
            item = dict(item)
            for field in nested_fields:
                nested = item.get(field)
                if isinstance(nested, Iterable) and not isinstance(nested, (list, str, bytes, Mapping)):
                    item[field] = list(nested)
        items.append(item)
    return items


def _decisions_span_params(params: dict[str, Any]) -> dict[str, Any]:
    ret = params.pop("span_info", {})
    for field, nested_fields in (
        ("questions", ("choices", "levels", "instructions")),
        ("input", ("content", "output")),
    ):
        if field in params:
            params[field] = _materialize_decision_items(params[field], nested_fields)
    return merge_dicts(
        ret,
        {
            "input": _decisions_input(params.get("input"), params.get("questions") or []),
            "metadata": _filter_metadata(params, ("model",)),
        },
    )


def _log_decisions_response(span: Span, response: Any, kwargs: dict[str, Any], span_input: Any):
    if _raw_response_mode(kwargs) == "raw":
        try:
            response = response.parse()
        except Exception:
            _log.debug("Failed to parse raw Decisions response", exc_info=True)
            return

    response = _try_to_dict(response)
    if isinstance(response, dict):
        span.log(
            output=_decisions_output(response.get("answers"), kwargs.get("questions") or [], span_input),
            metrics=_parse_metrics_from_usage(response.get("usage")),
        )


def _decisions_create_wrapper(wrapped, instance, args, kwargs):
    if _is_async_callable(wrapped):

        async def call():
            params = _decisions_span_params(kwargs)
            with start_span(
                **merge_dicts(
                    dict(name="openai.decisions.create", span_attributes={"type": SpanTypeAttribute.DECISION}),
                    params,
                )
            ) as span:
                response = await wrapped(*args, **kwargs)
                _log_decisions_response(span, response, kwargs, params.get("input"))
                return response

        return call()
    params = _decisions_span_params(kwargs)
    with start_span(
        **merge_dicts(
            dict(name="openai.decisions.create", span_attributes={"type": SpanTypeAttribute.DECISION}),
            params,
        )
    ) as span:
        response = wrapped(*args, **kwargs)
        _log_decisions_response(span, response, kwargs, params.get("input"))
        return response


class ModerationWrapper(BaseWrapper):
    _metadata_params = _MODERATION_METADATA_PARAMS

    def __init__(self, create_fn: Callable[..., Any] | None, acreate_fn: Callable[..., Any] | None):
        super().__init__(create_fn, acreate_fn, "Moderation")

    def process_output(self, response: Any, span: Span):
        span.log(
            output=_get_attr_or_item(response, "results"),
        )


class SpeechWrapper(BaseWrapper):
    _log_headers = staticmethod(_log_audio_headers)

    def __init__(self, create_fn: Callable[..., Any] | None, acreate_fn: Callable[..., Any] | None):
        super().__init__(create_fn, acreate_fn, "Speech")

    def process_output(self, response: Any, span: Span):
        data = getattr(response, "content", b"")
        span.log(
            output=speech_output(data, speech_mime_type(response), speech_filename(response)),
            metadata=_audio_request_metadata(response),
        )

    @classmethod
    def _parse_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        return merge_dicts(
            params.pop("span_info", {}),
            {
                "input": speech_input(params),
                "metadata": {"model": params.get("model"), "provider": "openai"},
            },
        )


class _AudioFileWrapper(BaseWrapper):
    """Base for transcription/translation wrappers that accept audio file input."""

    _metadata_params = _AUDIO_FILE_METADATA_PARAMS
    _log_headers = staticmethod(_log_audio_headers)

    @classmethod
    def _parse_params(cls, params: dict[str, Any]) -> dict[str, Any]:
        ret = params.pop("span_info", {})
        # Input audio is opt-in even outside a voice framework. Do not read or
        # materialize the file for telemetry unless the customer enabled it.
        input_data = None
        if BraintrustEnv.CAPTURE_USER_AUDIO_ATTACHMENTS.get(False):
            file_input = _materialize_logged_file_input(params.get("file"))
            if file_input is not None:
                input_data = {"file": file_input}
        return merge_dicts(
            ret,
            {
                "input": input_data,
                "metadata": _filter_metadata(params, cls._metadata_params),
            },
        )

    @staticmethod
    def _extract_text(response: Any) -> str | None:
        if isinstance(response, dict):
            return response.get("text")
        if isinstance(response, str):
            return response.strip()
        return getattr(response, "text", None)

    def process_output(self, response: Any, span: Span):
        metrics, metadata = _audio_file_usage(_get_attr_or_item(response, "usage"))
        metadata.update(_audio_request_metadata(response))
        span.log(metrics=metrics, metadata=metadata, output=self._extract_text(response))


def _audio_file_usage(usage: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    usage = _try_to_dict(usage)
    if not isinstance(usage, dict):
        return {}, {}
    return _parse_openai_audio_usage_metrics(usage), {"contrib.openai.usage": usage}


class TranscriptionWrapper(_AudioFileWrapper):
    def __init__(self, create_fn: Callable[..., Any] | None, acreate_fn: Callable[..., Any] | None):
        super().__init__(create_fn, acreate_fn, "Transcription")

    @staticmethod
    def _stream_event_type(event: Any) -> str | None:
        if isinstance(event, dict):
            value = event.get("type")
            return value if isinstance(value, str) else None
        value = getattr(event, "type", None)
        return value if isinstance(value, str) else None

    @staticmethod
    def _stream_event_value(event: Any, key: str) -> Any:
        if isinstance(event, dict):
            return event.get(key)
        return getattr(event, key, None)

    @classmethod
    def _postprocess_streaming_results(
        cls,
        all_results: list[Any],
        *,
        start: float,
        end: float,
        first_token_time: float | None,
    ) -> dict[str, Any]:
        deltas = []
        segments = []
        done_text = None
        usage = None

        for result in all_results:
            event_type = cls._stream_event_type(result)
            if event_type == "transcript.text.delta":
                delta = cls._stream_event_value(result, "delta")
                if isinstance(delta, str):
                    deltas.append(delta)
                continue
            if event_type == "transcript.text.done":
                text = cls._stream_event_value(result, "text")
                if isinstance(text, str):
                    done_text = text
                event_usage = cls._stream_event_value(result, "usage")
                if event_usage is not None:
                    usage = event_usage
                continue
            if event_type == "transcript.text.segment":
                text = cls._stream_event_value(result, "text")
                if isinstance(text, str):
                    segments.append(text)

        output = done_text if done_text is not None else "".join(deltas)
        if not output and segments:
            output = "".join(segments)

        metrics = _timing_metrics(start, end, first_token_time)
        usage_metrics, metadata = _audio_file_usage(usage)
        metrics.update(usage_metrics)
        result: dict[str, Any] = {"metrics": metrics, "metadata": metadata}
        if output:
            result["output"] = output
        return result

    def create(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("stream", False) is not True:
            return super().create(*args, **kwargs)

        params = self._parse_params(kwargs)
        span = start_span(
            **merge_dicts(dict(name=self._name, span_attributes={"type": SpanTypeAttribute.LLM}), params)
        )
        should_end = True

        try:
            start = time.time()
            raw_response = self._create_fn(*args, **kwargs)
            if (http_response := getattr(raw_response, "response", None)) is not None:
                self._log_headers(http_response, span)
            all_results = []
            first_token_time = None
            last_event_time = None
            finalized = False

            def finalize() -> None:
                nonlocal finalized
                if finalized:
                    return
                finalized = True
                span.log(
                    **self._postprocess_streaming_results(
                        all_results,
                        start=start,
                        end=last_event_time or time.time(),
                        first_token_time=first_token_time,
                    )
                )
                span.end()

            def gen():
                nonlocal first_token_time, last_event_time
                try:
                    for item in raw_response:
                        event_time = time.time()
                        if first_token_time is None and self._stream_event_type(item) in {
                            "transcript.text.delta",
                            "transcript.text.done",
                        }:
                            first_token_time = event_time
                        last_event_time = event_time
                        all_results.append(item)
                        yield item
                finally:
                    finalize()

            should_end = False
            return _TracedStream(raw_response, gen(), on_close=finalize)
        finally:
            if should_end:
                span.end()

    async def acreate(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("stream", False) is not True:
            return await super().acreate(*args, **kwargs)

        params = self._parse_params(kwargs)
        span = start_span(
            **merge_dicts(dict(name=self._name, span_attributes={"type": SpanTypeAttribute.LLM}), params)
        )
        should_end = True

        try:
            start = time.time()
            raw_response = await self._acreate_fn(*args, **kwargs)
            if (http_response := getattr(raw_response, "response", None)) is not None:
                self._log_headers(http_response, span)
            all_results = []
            first_token_time = None
            last_event_time = None
            finalized = False

            def finalize() -> None:
                nonlocal finalized
                if finalized:
                    return
                finalized = True
                span.log(
                    **self._postprocess_streaming_results(
                        all_results,
                        start=start,
                        end=last_event_time or time.time(),
                        first_token_time=first_token_time,
                    )
                )
                span.end()

            async def gen():
                nonlocal first_token_time, last_event_time
                try:
                    async for item in raw_response:
                        event_time = time.time()
                        if first_token_time is None and self._stream_event_type(item) in {
                            "transcript.text.delta",
                            "transcript.text.done",
                        }:
                            first_token_time = event_time
                        last_event_time = event_time
                        all_results.append(item)
                        yield item
                finally:
                    finalize()

            should_end = False
            return _AsyncTracedStream(raw_response, gen(), on_close=finalize)
        finally:
            if should_end:
                span.end()


class TranslationWrapper(_AudioFileWrapper):
    def __init__(self, create_fn: Callable[..., Any] | None, acreate_fn: Callable[..., Any] | None):
        super().__init__(create_fn, acreate_fn, "Translation")


_audio_speech_base_wrapper = _make_base_wrapper_callback(SpeechWrapper)


def _audio_speech_create_wrapper(wrapped, instance, args, kwargs):
    # with_streaming_response sets this header before invoking create; trace it
    # here instead of letting the base callback skip raw-response calls.
    if _raw_response_mode(kwargs) == "stream":
        return trace_stream(
            wrapped,
            args,
            kwargs,
            is_async=_is_async_callable(wrapped),
            start_span=start_span,
            log_headers=_log_audio_headers,
            params=SpeechWrapper._parse_params(kwargs),
        )
    return _audio_speech_base_wrapper(wrapped, instance, args, kwargs)


_audio_transcription_create_wrapper = _make_base_wrapper_callback(TranscriptionWrapper)
_audio_translation_create_wrapper = _make_base_wrapper_callback(TranslationWrapper)


_image_generate_wrapper = _make_base_wrapper_callback(ImageGenerateWrapper, method_name="generate")
_image_edit_wrapper = _make_base_wrapper_callback(ImageEditWrapper, method_name="edit")
_image_create_variation_wrapper = _make_base_wrapper_callback(ImageVariationWrapper, method_name="create_variation")


# OpenAI's representation to Braintrust's representation
TOKEN_NAME_MAP = {
    # chat API
    "total_tokens": "tokens",
    "prompt_tokens": "prompt_tokens",
    "completion_tokens": "completion_tokens",
    # responses API
    "tokens": "tokens",
    "input_tokens": "prompt_tokens",
    "output_tokens": "completion_tokens",
}

TOKEN_PREFIX_MAP = {
    "input": "prompt",
    "output": "completion",
}


def _parse_metrics_from_usage(usage: Any) -> dict[str, Any]:
    metrics = _parse_openai_usage_metrics(
        usage,
        token_name_map=TOKEN_NAME_MAP,
        token_prefix_map=TOKEN_PREFIX_MAP,
    )
    cache_write_tokens = metrics.pop("prompt_cache_write_tokens", None)
    if cache_write_tokens is not None:
        metrics.setdefault("prompt_cache_creation_tokens", cache_write_tokens)
    return metrics


def _svg_usage_metadata(response: Any) -> dict[str, Any]:
    """Return `svg_usage` (usage of the model that authors SVG image output) as metadata.

    It is reported separately from the image model's `usage` and may come from a
    different model. It has no standard metric keys and must not be folded into
    the image model's token totals, so it is kept verbatim as metadata.
    """
    svg_usage = _try_to_dict(response.get("svg_usage")) if isinstance(response, Mapping) else None
    return {"svg_usage": svg_usage} if svg_usage else {}
