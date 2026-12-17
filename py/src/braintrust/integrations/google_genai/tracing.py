"""Google GenAI-specific span creation, metadata extraction, stream handling, and output normalization."""

import contextlib
import contextvars
import dataclasses
import json
import logging
import time
from collections.abc import Awaitable, Callable, Iterable
from typing import TYPE_CHECKING, Any, TypeAlias

from braintrust.integrations.utils import (
    _extract_google_modality_token_count,
    _extract_google_usage_metadata_metrics,
    _extract_google_usage_metadata_provider_metadata,
    _materialize_attachment,
    _normalize_service_tier,
    _resolved_attachment_from_base64,
    _resolved_attachment_from_bytes,
    _ServedServiceTierTracker,
    _service_tier_metadata,
)
from braintrust.logger import (
    NOOP_SPAN,
    _state,
    current_logger,
    current_span,
    parent_context,
)
from braintrust.logger import (
    start_span as _bt_start_span,
)


_INSTRUMENTATION = "google-genai-auto"


def start_span(*args, **kwargs):
    internal = dict(kwargs.get("internal") or {})
    internal.setdefault("instrumentation", _INSTRUMENTATION)
    kwargs["internal"] = internal
    return _bt_start_span(*args, **kwargs)


from braintrust.span_types import SpanTypeAttribute
from braintrust.util import clean_nones, coalesce


if TYPE_CHECKING:
    from google.genai._interactions.types.interaction import Interaction
    from google.genai.types import (
        EmbedContentResponse,
        GenerateContentResponse,
        GenerateContentResponseUsageMetadata,
    )

logger = logging.getLogger(__name__)

_PROVIDER = "google"
_MEDIA_CONTENT_TYPES = {"image", "audio", "video", "document"}
_TOOL_CALL_TYPES = {
    "function_call",
    "code_execution_call",
    "url_context_call",
    "google_search_call",
    "google_maps_call",
    "mcp_server_tool_call",
    "file_search_call",
    "retrieval_call",
    "tool_search_call",
}
_TOOL_RESULT_TYPES = {
    "function_result",
    "code_execution_result",
    "url_context_result",
    "google_search_result",
    "google_maps_result",
    "mcp_server_tool_result",
    "file_search_result",
    "retrieval_result",
    "tool_search_result",
}
_LoggedResult: TypeAlias = tuple[Any, dict[str, Any]] | tuple[Any, dict[str, Any], dict[str, Any] | None]


@dataclasses.dataclass
class _ActiveInteractionToolSpan:
    span: Any
    is_current: bool = False


_interaction_tool_spans: contextvars.ContextVar[dict[str, _ActiveInteractionToolSpan] | None] = contextvars.ContextVar(
    "braintrust_google_genai_interaction_tool_spans", default=None
)


# ---------------------------------------------------------------------------
# Interaction payload helpers
# ---------------------------------------------------------------------------


def _config_for_input(config: Any) -> Any:
    """Return a shallow view of *config* with ``tools`` stripped.

    Tools live on ``metadata.tools``; keep the rest of config as-is so
    bt_json handles pydantic model_dump at log time.
    """
    if config is None:
        return None
    if isinstance(config, dict):
        return {k: v for k, v in config.items() if k != "tools"}
    fields = getattr(type(config), "model_fields", None)
    if fields is not None:
        return {k: getattr(config, k) for k in fields if k != "tools" and getattr(config, k, None) is not None}
    if hasattr(config, "__dict__"):
        return {k: v for k, v in vars(config).items() if k != "tools" and v is not None}
    return config


def _serialize_contents(contents: Any) -> Any:
    if contents is None:
        return None
    if isinstance(contents, list):
        return [_serialize_content_item(item) for item in contents]
    return _serialize_content_item(contents)


def _serialize_content_item(item: Any) -> Any:
    if item is None or isinstance(item, (str, int, float, bool)):
        return item

    parts = _get_parts(item)
    if parts is not None:
        serialized_parts = [_serialize_content_item(p) for p in parts]
        if isinstance(item, dict):
            return {**item, "parts": serialized_parts}
        result: dict[str, Any] = {"parts": serialized_parts}
        role = getattr(item, "role", None)
        if role is not None:
            result["role"] = role
        return result

    resolved = _try_materialize_inline_data(item)
    if resolved is not None:
        return resolved

    return item


def _get_parts(item: Any) -> list[Any] | None:
    if isinstance(item, dict):
        parts = item.get("parts")
        return parts if isinstance(parts, list) else None
    if getattr(getattr(item, "__class__", None), "__name__", None) == "Part":
        return None
    parts = getattr(item, "parts", None)
    return parts if isinstance(parts, list) else None


def _try_materialize_inline_data(item: Any) -> Any | None:
    if isinstance(item, dict):
        inline_data = item.get("inline_data") or item.get("inlineData")
    else:
        inline_data = getattr(item, "inline_data", None)

    if inline_data is None:
        return None

    if isinstance(inline_data, dict):
        data = inline_data.get("data")
        mime_type = inline_data.get("mime_type") or inline_data.get("mimeType")
    else:
        data = getattr(inline_data, "data", None)
        mime_type = getattr(inline_data, "mime_type", None)

    if not isinstance(mime_type, str):
        return None

    if isinstance(data, str):
        resolved = _resolved_attachment_from_base64(data, mime_type, prefix="file")
    elif isinstance(data, bytes):
        resolved = _resolved_attachment_from_bytes(data, mime_type, prefix="file")
    else:
        return None
    return resolved.multimodal_part_payload if resolved is not None else None


def _serialize_tools(api_client: Any, input: Any | None) -> Any | None:
    """Reuse google-genai's internal serializer so python callables become tool declarations."""
    config = input.get("config") if isinstance(input, dict) else None
    tools = config.get("tools") if isinstance(config, dict) else getattr(config, "tools", None)
    if not tools:
        return None

    try:
        from google.genai.models import (
            _GenerateContentParameters_to_mldev,  # pyright: ignore [reportPrivateUsage]
            _GenerateContentParameters_to_vertex,  # pyright: ignore [reportPrivateUsage]
        )

        serializer_input = {key: input.get(key) for key in ("model", "config")}
        if api_client.vertexai:
            serialized = _GenerateContentParameters_to_vertex(api_client, serializer_input)
        else:
            serialized = _GenerateContentParameters_to_mldev(api_client, serializer_input)

        return serialized.get("tools")
    except Exception:
        return None


def _materialize_interaction_content_dict(value: dict[str, Any]) -> dict[str, Any]:
    materialized = {key: _materialize_interaction_value(val) for key, val in value.items()}

    content_type = materialized.get("type")
    data = materialized.get("data")
    mime_type = materialized.get("mime_type")
    if content_type in _MEDIA_CONTENT_TYPES and isinstance(mime_type, str):
        resolved_attachment = _materialize_attachment(data, mime_type=mime_type, label=content_type)
        if resolved_attachment is not None:
            materialized["data"] = resolved_attachment.attachment
            materialized.update(resolved_attachment.multimodal_part_payload)

    return materialized


def _materialize_interaction_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_materialize_interaction_value(item) for item in value]
    if isinstance(value, dict):
        return _materialize_interaction_content_dict(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _materialize_interaction_value(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if hasattr(value, "model_dump") and not isinstance(value, type):
        try:
            return _materialize_interaction_value(value.model_dump(exclude_none=True))
        except TypeError:
            return _materialize_interaction_value(value.model_dump())
    if hasattr(value, "dict") and not isinstance(value, type):
        try:
            return _materialize_interaction_value(value.dict(exclude_none=True))
        except TypeError:
            return _materialize_interaction_value(value.dict())
    return value


# ---------------------------------------------------------------------------
# Argument extraction helpers
# ---------------------------------------------------------------------------


def _omit(obj: dict[str, Any], keys: Iterable[str]) -> dict[str, Any]:
    return {k: v for k, v in obj.items() if k not in keys}


def _get_args_kwargs(
    args: list[str], kwargs: dict[str, Any], keys: Iterable[str], omit_keys: Iterable[str] | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    return {k: args[i] if args else kwargs.get(k) for i, k in enumerate(keys)}, _omit(kwargs, omit_keys or keys)


def _config_service_tier(config: Any) -> Any:
    """Return the requested ``service_tier`` from a dict or ``GenerateContentConfig``.

    Older google-genai versions have no such field, so this simply yields ``None``.
    """
    if isinstance(config, dict):
        return coalesce(config.get("service_tier"), config.get("serviceTier"))
    return getattr(config, "service_tier", None)


class _WireServiceTier:
    """Served tier read from raw GenerateContent wire payloads for one traced call.

    google-genai's ``GenerateContentResponseUsageMetadata`` does not declare
    ``serviceTier`` (through at least 3.0.0), so the SDK strips
    ``usageMetadata.serviceTier`` while parsing a response. The response
    converter wrapper below records it here before that happens.
    """

    __slots__ = ("tier",)

    def __init__(self) -> None:
        self.tier: str | None = None

    def served(self, response: Any) -> Any:
        """Return the raw served tier for *response* (a full response or stream chunk)."""
        # Prefer the parsed field if a future google-genai exposes it.
        return coalesce(getattr(getattr(response, "usage_metadata", None), "service_tier", None), self.tier)


_wire_service_tier: contextvars.ContextVar[_WireServiceTier | None] = contextvars.ContextVar(
    "braintrust_google_genai_wire_service_tier", default=None
)


def _call_capturing_wire_service_tier(capture: _WireServiceTier, call: Callable[[], Any]) -> Any:
    token = _wire_service_tier.set(capture)
    try:
        return call()
    finally:
        _wire_service_tier.reset(token)


async def _await_capturing_wire_service_tier(capture: _WireServiceTier, call: Callable[[], Awaitable[Any]]) -> Any:
    token = _wire_service_tier.set(capture)
    try:
        return await call()
    finally:
        _wire_service_tier.reset(token)


def _iter_capturing_wire_service_tier(capture: _WireServiceTier, call: Callable[[], Any]) -> Any:
    # Capture only while the SDK produces each chunk, so the context variable
    # never leaks into caller code that runs between chunks.
    iterator = iter(_call_capturing_wire_service_tier(capture, call))
    while True:
        token = _wire_service_tier.set(capture)
        try:
            chunk = next(iterator)
        except StopIteration:
            return
        finally:
            _wire_service_tier.reset(token)
        yield chunk


async def _aiter_capturing_wire_service_tier(capture: _WireServiceTier, call: Callable[[], Awaitable[Any]]) -> Any:
    iterator = await _await_capturing_wire_service_tier(capture, call)

    async def capturing_iterator():
        while True:
            token = _wire_service_tier.set(capture)
            try:
                chunk = await iterator.__anext__()
            except StopAsyncIteration:
                return
            finally:
                _wire_service_tier.reset(token)
            yield chunk

    return capturing_iterator()


def _generate_content_response_from_wire_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    """Wrap ``_GenerateContentResponse_from_{mldev,vertex}`` to read ``usageMetadata.serviceTier``."""
    del instance
    capture = _wire_service_tier.get()
    if capture is not None:
        from_object = args[0] if args else kwargs.get("from_object")
        usage = from_object.get("usageMetadata") if isinstance(from_object, dict) else None
        if isinstance(usage, dict):
            # A later reported tier replaces an earlier one; a missing tier never erases it.
            tier = _normalize_service_tier(usage.get("serviceTier"))
            if tier is not None:
                capture.tier = tier
    return wrapped(*args, **kwargs)


def _interaction_event_service_tier(event: Any) -> Any:
    return getattr(getattr(event, "interaction", None), "service_tier", None)


def _prepare_traced_call(
    api_client: Any, args: list[Any], kwargs: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    input, clean_kwargs = _get_args_kwargs(args, kwargs, ["model", "contents", "config"], ["contents", "config"])

    metadata: dict[str, Any] = {
        "provider": _PROVIDER,
        **clean_kwargs,
        **_service_tier_metadata(requested=_config_service_tier(input.get("config"))),
    }
    tools = _serialize_tools(api_client, input)
    if tools is not None:
        metadata["tools"] = tools

    if "contents" in input:
        input["contents"] = _serialize_contents(input["contents"])
    if input.get("config") is not None:
        input["config"] = _config_for_input(input["config"])

    return input, metadata


def _prepare_embed_content_traced_call(
    api_client: Any, args: list[Any], kwargs: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    del api_client
    input, clean_kwargs = _get_args_kwargs(args, kwargs, ["model", "contents", "config"], ["contents", "config"])
    if "contents" in input:
        input["contents"] = _serialize_contents(input["contents"])
    if input.get("config") is not None:
        input["config"] = _config_for_input(input["config"])
    return input, {"provider": _PROVIDER, **clean_kwargs}


def _prepare_generate_images_traced_call(
    api_client: Any, args: list[Any], kwargs: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    del api_client
    input, clean_kwargs = _get_args_kwargs(args, kwargs, ["model", "prompt", "config"], ["prompt", "config"])
    return clean_nones(input), {"provider": _PROVIDER, **clean_kwargs}


def _prepare_interaction_create_traced_call(
    api_client: Any, args: list[Any], kwargs: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    del api_client, args

    input_data = clean_nones(
        {
            "model": kwargs.get("model"),
            "agent": kwargs.get("agent"),
            "input": _materialize_interaction_value(kwargs.get("input")),
            "background": kwargs.get("background"),
            "cache_control": kwargs.get("cache_control"),
            "generation_config": kwargs.get("generation_config"),
            "previous_interaction_id": kwargs.get("previous_interaction_id"),
            "response_format": kwargs.get("response_format"),
            "response_mime_type": kwargs.get("response_mime_type"),
            "response_modalities": kwargs.get("response_modalities"),
            "store": kwargs.get("store"),
            "stream": kwargs.get("stream"),
            "system_instruction": kwargs.get("system_instruction"),
            "agent_config": kwargs.get("agent_config"),
        }
    )
    metadata = clean_nones(
        {
            "provider": _PROVIDER,
            "api_version": kwargs.get("api_version"),
            "model": kwargs.get("model"),
            "agent": kwargs.get("agent"),
            "previous_interaction_id": kwargs.get("previous_interaction_id"),
            "tools": kwargs.get("tools"),
        }
    )
    metadata.update(_service_tier_metadata(requested=kwargs.get("service_tier")))
    return input_data, metadata


def _prepare_interaction_get_traced_call(
    api_client: Any, args: list[Any], kwargs: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    del api_client

    interaction_id = args[0] if args else kwargs.get("id")
    input_data = clean_nones(
        {
            "id": interaction_id,
            "include_input": kwargs.get("include_input"),
            "last_event_id": kwargs.get("last_event_id"),
            "stream": kwargs.get("stream"),
        }
    )
    metadata = clean_nones({"provider": _PROVIDER, "api_version": kwargs.get("api_version")})
    return input_data, metadata


def _prepare_interaction_id_traced_call(
    api_client: Any, args: list[Any], kwargs: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    del api_client

    interaction_id = args[0] if args else kwargs.get("id")
    input_data = clean_nones({"id": interaction_id})
    metadata = clean_nones({"provider": _PROVIDER, "api_version": kwargs.get("api_version")})
    return input_data, metadata


# ---------------------------------------------------------------------------
# Metric extraction helpers
# ---------------------------------------------------------------------------


def _extract_usage_metadata_provider_metadata(
    usage_metadata: "GenerateContentResponseUsageMetadata",
) -> dict[str, Any] | None:
    metadata = _extract_google_usage_metadata_provider_metadata(usage_metadata)
    return metadata


def _extract_generate_content_metrics(response: "GenerateContentResponse", start: float) -> dict[str, Any]:
    end_time = time.time()
    metrics = dict(
        start=start,
        end=end_time,
        duration=end_time - start,
    )

    if hasattr(response, "usage_metadata") and response.usage_metadata:
        metrics.update(_extract_google_usage_metadata_metrics(response.usage_metadata))

    return clean_nones(dict(metrics))


def _extract_embed_content_output(response: "EmbedContentResponse") -> dict[str, Any]:
    embeddings = getattr(response, "embeddings", None) or []
    first_embedding = embeddings[0] if embeddings else None
    first_values = getattr(first_embedding, "values", None) or []

    return clean_nones(
        {
            "embedding_length": len(first_values) if first_values else None,
            "embeddings_count": len(embeddings) if embeddings else None,
        }
    )


def _extract_embed_content_metrics(response: "EmbedContentResponse", start: float) -> dict[str, Any]:
    end_time = time.time()
    metrics = dict(
        start=start,
        end=end_time,
        duration=end_time - start,
    )

    embeddings = getattr(response, "embeddings", None) or []
    token_counts = []
    for embedding in embeddings:
        statistics = getattr(embedding, "statistics", None)
        token_count = getattr(statistics, "token_count", None)
        if token_count is not None:
            token_counts.append(token_count)

    if token_counts:
        prompt_tokens = sum(token_counts)
    else:
        usage_metadata = getattr(response, "usage_metadata", None)
        prompt_tokens = getattr(usage_metadata, "prompt_token_count", None)

    if prompt_tokens is not None:
        metrics["prompt_tokens"] = prompt_tokens
        metrics["tokens"] = prompt_tokens

    metadata = getattr(response, "metadata", None)
    billable_character_count = getattr(metadata, "billable_character_count", None)
    if billable_character_count is not None:
        metrics["billable_characters"] = billable_character_count

    return clean_nones(metrics)


def _extract_generate_images_output(response: Any) -> dict[str, Any]:
    generated_images = getattr(response, "generated_images", None) or []
    serialized_images = []

    for i, generated_image in enumerate(generated_images):
        image = getattr(generated_image, "image", None)
        image_bytes = getattr(image, "image_bytes", None)
        mime_type = getattr(image, "mime_type", None)
        safety_attributes = getattr(generated_image, "safety_attributes", None)

        image_entry: dict[str, Any] = clean_nones(
            {
                "mime_type": mime_type,
                "gcs_uri": getattr(image, "gcs_uri", None),
                "image_size_bytes": len(image_bytes) if image_bytes is not None else None,
                "rai_filtered_reason": getattr(generated_image, "rai_filtered_reason", None),
                "enhanced_prompt": getattr(generated_image, "enhanced_prompt", None),
                "safety_categories": getattr(safety_attributes, "categories", None),
                "safety_scores": getattr(safety_attributes, "scores", None),
                "safety_content_type": getattr(safety_attributes, "content_type", None),
            }
        )

        if isinstance(image_bytes, bytes) and mime_type:
            resolved_attachment = _materialize_attachment(
                image_bytes,
                mime_type=mime_type,
                prefix=f"generated_image_{i}",
            )
            if resolved_attachment is not None:
                image_entry.update(resolved_attachment.multimodal_part_payload)

        serialized_images.append(image_entry)

    positive_prompt_safety_attributes = getattr(response, "positive_prompt_safety_attributes", None)
    positive_prompt_summary = None
    if positive_prompt_safety_attributes is not None:
        positive_prompt_summary = clean_nones(
            {
                "categories": getattr(positive_prompt_safety_attributes, "categories", None),
                "scores": getattr(positive_prompt_safety_attributes, "scores", None),
                "content_type": getattr(positive_prompt_safety_attributes, "content_type", None),
            }
        )

    return clean_nones(
        {
            "generated_images_count": len(generated_images),
            "generated_images": serialized_images,
            "has_positive_prompt_safety_attributes": positive_prompt_safety_attributes is not None,
            "positive_prompt_safety_attributes": positive_prompt_summary,
        }
    )


def _extract_generic_timing_metrics(start: float) -> dict[str, Any]:
    end_time = time.time()
    return clean_nones(
        {
            "start": start,
            "end": end_time,
            "duration": end_time - start,
        }
    )


def _extract_interaction_usage_metrics(usage: Any, metrics: dict[str, Any]) -> None:
    if usage is None:
        return

    # ``total_input_tokens`` excludes tool-use prompt tokens (code execution, tool search), but
    # they are input usage, so fold them into ``prompt_tokens`` as GenerateContent does with
    # ``tool_use_prompt_token_count``. The raw count is kept in ``metadata.total_tool_use_tokens``.
    total_input_tokens = getattr(usage, "total_input_tokens", None)
    total_tool_use_tokens = getattr(usage, "total_tool_use_tokens", None)
    if total_input_tokens is not None or total_tool_use_tokens is not None:
        metrics["prompt_tokens"] = (total_input_tokens or 0) + (total_tool_use_tokens or 0)

    total_output_tokens = getattr(usage, "total_output_tokens", None)
    total_thought_tokens = getattr(usage, "total_thought_tokens", None)
    if total_output_tokens is not None or total_thought_tokens is not None:
        metrics["completion_tokens"] = (total_output_tokens or 0) + (total_thought_tokens or 0)

    if hasattr(usage, "total_tokens") and usage.total_tokens is not None:
        metrics["tokens"] = usage.total_tokens
    if hasattr(usage, "total_cached_tokens") and usage.total_cached_tokens is not None:
        metrics["prompt_cached_tokens"] = usage.total_cached_tokens
    cached_audio_tokens = _extract_google_modality_token_count(
        getattr(usage, "cached_tokens_by_modality", None), "AUDIO", count_field="tokens"
    )
    if cached_audio_tokens is not None:
        metrics["prompt_cached_audio_tokens"] = cached_audio_tokens
    if total_thought_tokens is not None:
        metrics["completion_reasoning_tokens"] = total_thought_tokens


def _extract_interaction_text(outputs: list[dict[str, Any]]) -> str | None:
    text_parts = []
    for item in outputs:
        if item.get("type") == "text" and isinstance(item.get("text"), str):
            text_parts.append(item["text"])
    return "".join(text_parts) or None


def _interaction_outputs_from_steps(response: "Interaction") -> list[dict[str, Any]]:
    steps = _materialize_interaction_value(getattr(response, "steps", None))
    if not isinstance(steps, list):
        return []

    outputs: list[dict[str, Any]] = []
    for step in steps:
        if not isinstance(step, dict) or step.get("type") == "thought":
            continue
        if step.get("type") == "model_output" and isinstance(step.get("content"), list):
            outputs.extend(item for item in step["content"] if isinstance(item, dict))
        else:
            outputs.append(step)
    return outputs


def _serialize_interaction_outputs(response: "Interaction") -> list[dict[str, Any]]:
    outputs = _materialize_interaction_value(getattr(response, "outputs", None))
    if isinstance(outputs, list):
        return outputs
    if outputs is not None:
        return [outputs]
    return _interaction_outputs_from_steps(response)


def _extract_interaction_output(
    response: "Interaction", serialized_outputs: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    outputs_list = serialized_outputs if serialized_outputs is not None else _serialize_interaction_outputs(response)

    return clean_nones(
        {
            "status": getattr(response, "status", None),
            "outputs": outputs_list,
            "text": _extract_interaction_text(outputs_list),
        }
    )


def _extract_interaction_metadata(response: "Interaction") -> dict[str, Any]:
    usage = getattr(response, "usage", None)
    usage_by_modality = clean_nones(
        {
            "input_tokens_by_modality": getattr(usage, "input_tokens_by_modality", None),
            "output_tokens_by_modality": getattr(usage, "output_tokens_by_modality", None),
            "cached_tokens_by_modality": getattr(usage, "cached_tokens_by_modality", None),
            "tool_use_tokens_by_modality": getattr(usage, "tool_use_tokens_by_modality", None),
        }
    )

    return clean_nones(
        {
            "interaction_id": getattr(response, "id", None),
            "previous_interaction_id": getattr(response, "previous_interaction_id", None),
            "role": getattr(response, "role", None),
            "status": getattr(response, "status", None),
            "continuation_token": getattr(response, "continuation_token", None),
            "total_tool_use_tokens": getattr(usage, "total_tool_use_tokens", None),
            "usage_by_modality": usage_by_modality,
        }
    )


def _extract_interaction_metrics(response: "Interaction", start: float) -> dict[str, Any]:
    metrics = _extract_generic_timing_metrics(start)
    _extract_interaction_usage_metrics(getattr(response, "usage", None), metrics)
    return metrics


# ---------------------------------------------------------------------------
# Result processing helpers
# ---------------------------------------------------------------------------


def _gc_process_result(
    result: "GenerateContentResponse", start: float, capture: _WireServiceTier
) -> tuple[Any, dict[str, Any], dict[str, Any] | None]:
    usage_metadata = getattr(result, "usage_metadata", None)
    metadata = {
        **((_extract_usage_metadata_provider_metadata(usage_metadata) or {}) if usage_metadata is not None else {}),
        **_service_tier_metadata(served=capture.served(result)),
    }
    return result, _extract_generate_content_metrics(result, start), metadata or None


def _embed_process_result(result: "EmbedContentResponse", start: float) -> tuple[Any, dict[str, Any]]:
    return _extract_embed_content_output(result), _extract_embed_content_metrics(result, start)


def _generate_images_process_result(result: Any, start: float) -> tuple[Any, dict[str, Any]]:
    return _extract_generate_images_output(result), _extract_generic_timing_metrics(start)


def _tool_span_name(call_item: dict[str, Any] | None, result_item: dict[str, Any] | None) -> str:
    item = call_item or result_item or {}
    if item.get("server_name") and item.get("name"):
        return f"{item['server_name']}.{item['name']}"
    if item.get("name"):
        return str(item["name"])
    return str(item.get("type") or "interaction_tool")


_TOOL_CALL_INPUT_FIELDS = ("arguments", "code", "language", "url", "query")
_TOOL_RESULT_OUTPUT_FIELDS = ("result", "output", "outcome", "content")


def _tool_span_input(call_item: dict[str, Any] | None) -> Any:
    if not call_item:
        return None
    if call_item.get("arguments") is not None:
        return call_item["arguments"]
    return clean_nones({k: call_item.get(k) for k in _TOOL_CALL_INPUT_FIELDS}) or None


def _tool_span_output(result_item: dict[str, Any] | None) -> Any:
    if not result_item:
        return None
    if result_item.get("result") is not None:
        return result_item["result"]
    return clean_nones({k: result_item.get(k) for k in _TOOL_RESULT_OUTPUT_FIELDS}) or None


def _interaction_process_result(
    result: "Interaction", start: float
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    outputs_list = _serialize_interaction_outputs(result)
    return (
        _extract_interaction_output(result, outputs_list),
        _extract_interaction_metrics(result, start),
        _extract_interaction_metadata(result),
    )


def _interaction_create_process_result(
    result: "Interaction", start: float
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    output, metrics, metadata = _interaction_process_result(result, start)
    return output, metrics, {**metadata, **_service_tier_metadata(served=getattr(result, "service_tier", None))}


def _generic_process_result(result: Any, start: float) -> tuple[Any, dict[str, Any]]:
    return result, _extract_generic_timing_metrics(start)


# ---------------------------------------------------------------------------
# Stream aggregation
# ---------------------------------------------------------------------------


def _aggregate_generate_content_chunks(
    chunks: "list[GenerateContentResponse]", start: float, first_token_time: float | None = None
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    end_time = time.time()
    metrics = dict(
        start=start,
        end=end_time,
        duration=end_time - start,
    )

    if first_token_time is not None:
        metrics["time_to_first_token"] = first_token_time - start

    if not chunks:
        return {}, metrics, None

    text = ""
    usage_metadata = None
    last_response = None
    candidate_fields: list[dict[str, Any]] = []
    candidate_parts: list[list[dict[str, Any]]] = []

    for chunk in chunks:
        last_response = chunk

        if hasattr(chunk, "usage_metadata") and chunk.usage_metadata:
            usage_metadata = chunk.usage_metadata

        if hasattr(chunk, "candidates") and chunk.candidates:
            for candidate_index, candidate in enumerate(chunk.candidates):
                while len(candidate_fields) <= candidate_index:
                    candidate_fields.append({})
                    candidate_parts.append([])
                parts = candidate_parts[candidate_index]
                for field_name in type(candidate).model_fields:
                    if field_name == "content":
                        continue
                    value = getattr(candidate, field_name, None)
                    if value is not None:
                        candidate_fields[candidate_index][field_name] = value

                if hasattr(candidate, "content") and candidate.content:
                    if hasattr(candidate.content, "parts") and candidate.content.parts:
                        for part in candidate.content.parts:
                            if hasattr(part, "text") and part.text:
                                is_thought = bool(getattr(part, "thought", None))
                                if not is_thought:
                                    text += part.text
                                if parts and "text" in parts[-1] and bool(parts[-1].get("thought")) == is_thought:
                                    parts[-1]["text"] += part.text
                                elif is_thought:
                                    parts.append({"text": part.text, "thought": True})
                                else:
                                    parts.append({"text": part.text})
                            elif getattr(part, "function_call", None) is not None:
                                parts.append({"function_call": part.function_call})
                            elif getattr(part, "code_execution_result", None) is not None:
                                parts.append({"code_execution_result": part.code_execution_result})
                            elif getattr(part, "executable_code", None) is not None:
                                parts.append({"executable_code": part.executable_code})

    aggregated = {}

    if any(candidate_parts) and last_response and hasattr(last_response, "candidates"):
        candidates = []
        for candidate_index, _candidate in enumerate(last_response.candidates):
            candidate_dict = dict(candidate_fields[candidate_index])
            candidate_dict["content"] = {"parts": candidate_parts[candidate_index], "role": "model"}
            candidates.append(candidate_dict)

        aggregated["candidates"] = candidates

    if usage_metadata:
        aggregated["usage_metadata"] = usage_metadata
        metrics.update(_extract_google_usage_metadata_metrics(usage_metadata))

    if text:
        aggregated["text"] = text

    return (
        aggregated,
        clean_nones(dict(metrics)),
        _extract_usage_metadata_provider_metadata(usage_metadata) if usage_metadata is not None else None,
    )


def _is_interaction_content_event(event: Any) -> bool:
    return getattr(event, "event_type", None) in {"content.start", "content.delta", "step.start", "step.delta"}


def _merge_interaction_content_delta(item: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
    delta_type = delta.get("type")
    if item.get("type") is None or item.get("type") == "model_output":
        if delta_type == "thought_signature":
            item["type"] = "thought"
        elif delta_type == "thought_summary":
            item["type"] = "thought"
        elif delta_type is not None:
            item["type"] = delta_type

    for key, value in delta.items():
        if key == "type" or value is None:
            continue
        if (
            key in item
            and isinstance(item[key], str)
            and isinstance(value, str)
            and key in {"text", "data", "signature"}
        ):
            item[key] += value
        else:
            item[key] = value

    return item


def _reconstruct_interaction_outputs_from_events(events: list[Any]) -> list[dict[str, Any]]:
    outputs_by_index: dict[int, dict[str, Any]] = {}
    # With ``stream_function_call_arguments`` the arguments of one call arrive as
    # several ``arguments_delta`` JSON fragments; join them and parse at the end.
    arguments_fragments: dict[int, list[str]] = {}

    for event in events:
        event_type = getattr(event, "event_type", None)
        index = getattr(event, "index", None)
        if not isinstance(index, int):
            continue

        if event_type == "content.start":
            outputs_by_index[index] = _materialize_interaction_value(getattr(event, "content", None)) or {}
        elif event_type == "step.start":
            step = _materialize_interaction_value(getattr(event, "step", None)) or {}
            if isinstance(step, dict) and step.get("type") == "model_output" and isinstance(step.get("content"), list):
                outputs_by_index[index] = next((item for item in step["content"] if isinstance(item, dict)), {})
            else:
                outputs_by_index[index] = step if isinstance(step, dict) else {}
        elif event_type in {"content.delta", "step.delta"}:
            item = outputs_by_index.setdefault(index, {})
            delta = _materialize_interaction_value(getattr(event, "delta", None)) or {}
            if not isinstance(delta, dict):
                continue
            if delta.get("type") == "arguments_delta":
                arguments_fragments.setdefault(index, []).append(delta.get("arguments") or "")
            else:
                outputs_by_index[index] = _merge_interaction_content_delta(item, delta)

    for index, fragments in arguments_fragments.items():
        arguments = "".join(fragments)
        try:
            outputs_by_index[index]["arguments"] = json.loads(arguments)
        except ValueError:
            outputs_by_index[index]["arguments"] = arguments

    return [outputs_by_index[index] for index in sorted(outputs_by_index)]


def _get_active_interaction_tool_spans() -> dict[str, _ActiveInteractionToolSpan]:
    active_tool_spans = _interaction_tool_spans.get()
    if active_tool_spans is None:
        active_tool_spans = {}
        _interaction_tool_spans.set(active_tool_spans)
    return active_tool_spans


def _tool_span_metadata(call_item: dict[str, Any] | None, result_item: dict[str, Any] | None) -> dict[str, Any] | None:
    return (
        clean_nones(
            {
                "tool_type": (call_item or result_item or {}).get("type"),
                "call_id": (call_item or {}).get("id") or (result_item or {}).get("call_id"),
                "server_name": (call_item or result_item or {}).get("server_name"),
                "signature": (call_item or result_item or {}).get("signature"),
            }
        )
        or None
    )


def _log_posthoc_interaction_tool_span(
    call_item: dict[str, Any] | None, result_item: dict[str, Any] | None, *, parent_export: str
) -> None:
    with start_span(
        name=_tool_span_name(call_item, result_item),
        parent=parent_export,
        type=SpanTypeAttribute.TOOL,
        input=_tool_span_input(call_item),
        metadata=_tool_span_metadata(call_item, result_item),
    ) as tool_span:
        if not result_item:
            return
        if result_item.get("is_error"):
            tool_span.log(error=_tool_span_output(result_item))
        else:
            tool_span.log(output=_tool_span_output(result_item))


def _cleanup_interaction_tool_span_state(active_tool_spans: dict[str, _ActiveInteractionToolSpan]) -> None:
    if active_tool_spans:
        return
    _interaction_tool_spans.set(None)


def _close_active_interaction_tool_span(
    call_id: str, result_item: dict[str, Any] | None = None, *, end_time: float | None = None
) -> bool:
    active_tool_spans = _get_active_interaction_tool_spans()
    active_tool_span = active_tool_spans.pop(call_id, None)
    if active_tool_span is None:
        return False

    if active_tool_span.is_current:
        active_tool_span.span.unset_current()

    if result_item is not None:
        if result_item.get("is_error"):
            active_tool_span.span.log(error=_tool_span_output(result_item))
        else:
            active_tool_span.span.log(output=_tool_span_output(result_item))

    active_tool_span.span.end(end_time=end_time)
    _cleanup_interaction_tool_span_state(active_tool_spans)
    return True


def _activate_interaction_tool_span(
    call_item: dict[str, Any], *, parent_export: str, start_time: float | None = None, set_current: bool = False
) -> None:
    # Keep the tool span open across local tool execution so any nested spans
    # started by user code naturally inherit from it until the corresponding
    # function_result is submitted on a follow-up interactions.create call.
    call_id = call_item.get("id")
    if not isinstance(call_id, str):
        _log_posthoc_interaction_tool_span(call_item, None, parent_export=parent_export)
        return

    active_tool_spans = _get_active_interaction_tool_spans()
    if call_id in active_tool_spans:
        return

    tool_span = start_span(
        name=_tool_span_name(call_item, None),
        type=SpanTypeAttribute.TOOL,
        input=_tool_span_input(call_item),
        metadata=_tool_span_metadata(call_item, None),
        parent=parent_export,
        start_time=start_time,
        set_current=True,
    )
    active_tool_spans[call_id] = _ActiveInteractionToolSpan(span=tool_span, is_current=False)

    if set_current:
        tool_span.set_current()
        active_tool_spans[call_id].is_current = True


def _serialize_interaction_items(value: Any) -> list[dict[str, Any]]:
    serialized = _materialize_interaction_value(value)
    if serialized is None:
        return []
    items = serialized if isinstance(serialized, list) else [serialized]
    return [item for item in items if isinstance(item, dict)]


def _close_interaction_tool_spans_from_input(input_value: Any) -> None:
    # Tool spans should end when the client hands the tool result back to the
    # interactions API, before the follow-up LLM/TASK span begins.
    if not _interaction_tool_spans.get():
        return

    end_time = time.time()
    items = input_value if isinstance(input_value, list) else [input_value]
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("type") not in _TOOL_RESULT_TYPES:
            continue
        call_id = item.get("call_id")
        if isinstance(call_id, str):
            _close_active_interaction_tool_span(call_id, item, end_time=end_time)


def _finalize_interaction_tool_spans(
    output: Any, metrics: dict[str, Any], metadata: dict[str, Any] | None, parent_export: str
) -> None:
    del metadata

    if not isinstance(output, dict):
        return

    outputs = output.get("outputs")
    if not isinstance(outputs, list):
        return

    active_tool_spans = _get_active_interaction_tool_spans()
    calls_by_id: dict[str, dict[str, Any]] = {}
    pending_results: dict[str, list[dict[str, Any]]] = {}
    pairs: list[tuple[dict[str, Any] | None, dict[str, Any] | None]] = []
    emitted_call_ids: set[str] = set()

    for item in outputs:
        item_type = item.get("type")
        if item_type in _TOOL_CALL_TYPES:
            call_id = item.get("id")
            if isinstance(call_id, str):
                calls_by_id[call_id] = item
                for pending in pending_results.pop(call_id, []):
                    pairs.append((item, pending))
                    emitted_call_ids.add(call_id)
            else:
                pairs.append((item, None))
        elif item_type in _TOOL_RESULT_TYPES:
            call_id = item.get("call_id")
            if isinstance(call_id, str) and call_id in active_tool_spans:
                _close_active_interaction_tool_span(call_id, item, end_time=time.time())
                emitted_call_ids.add(call_id)
            elif isinstance(call_id, str) and call_id in calls_by_id:
                pairs.append((calls_by_id[call_id], item))
                emitted_call_ids.add(call_id)
            elif isinstance(call_id, str):
                pending_results.setdefault(call_id, []).append(item)
            else:
                pairs.append((None, item))

    for call_id, result_items in pending_results.items():
        call_item = calls_by_id.get(call_id)
        for result_item in result_items:
            pairs.append((call_item, result_item))
            if call_item is not None:
                emitted_call_ids.add(call_id)

    unpaired_call_items: list[dict[str, Any]] = []
    for call_id, call_item in calls_by_id.items():
        if call_id not in emitted_call_ids:
            unpaired_call_items.append(call_item)

    for call_item, result_item in pairs:
        _log_posthoc_interaction_tool_span(call_item, result_item, parent_export=parent_export)

    activatable_call_items = [
        call_item
        for call_item in unpaired_call_items
        if isinstance(call_item.get("id"), str) and call_item.get("id") not in active_tool_spans
    ]
    claim_current = len(activatable_call_items) == 1 and not any(
        active_tool_span.is_current for active_tool_span in active_tool_spans.values()
    )

    for call_item in unpaired_call_items:
        call_id = call_item.get("id")
        if not isinstance(call_id, str):
            _log_posthoc_interaction_tool_span(call_item, None, parent_export=parent_export)
            continue
        if call_id in active_tool_spans:
            continue
        _activate_interaction_tool_span(
            call_item,
            parent_export=parent_export,
            start_time=metrics.get("end"),
            set_current=claim_current and call_item is activatable_call_items[0],
        )


def _aggregate_interaction_events(
    events: list[Any], start: float, first_token_time: float | None = None
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    metrics = _extract_generic_timing_metrics(start)
    if first_token_time is not None:
        metrics["time_to_first_token"] = first_token_time - start

    metadata = clean_nones(
        {"stream_event_types": [et for event in events if (et := getattr(event, "event_type", None))]}
    )
    reconstructed_outputs = _reconstruct_interaction_outputs_from_events(events)

    final_interaction = next(
        (
            event.interaction
            for event in reversed(events)
            if hasattr(event, "interaction") and getattr(event, "interaction", None) is not None
        ),
        None,
    )
    if final_interaction is None:
        if reconstructed_outputs:
            return (
                {"outputs": reconstructed_outputs, "text": _extract_interaction_text(reconstructed_outputs)},
                clean_nones(metrics),
                metadata,
            )
        error_event = next(
            (
                event
                for event in reversed(events)
                if getattr(event, "event_type", None) == "error" and getattr(event, "error", None) is not None
            ),
            None,
        )
        if error_event is not None:
            metadata["stream_error"] = error_event.error
        return {"events": _materialize_interaction_value(events)}, clean_nones(metrics), metadata

    final_outputs_list = _serialize_interaction_outputs(final_interaction)

    _extract_interaction_usage_metrics(getattr(final_interaction, "usage", None), metrics)
    metadata.update(_extract_interaction_metadata(final_interaction))

    output = _extract_interaction_output(final_interaction, final_outputs_list)
    if reconstructed_outputs and not output.get("outputs"):
        output["outputs"] = reconstructed_outputs
        output["text"] = _extract_interaction_text(reconstructed_outputs)

    return output, clean_nones(metrics), clean_nones(metadata)


# ---------------------------------------------------------------------------
# Traced call orchestration
# ---------------------------------------------------------------------------


def _normalize_logged_result(result: Any) -> tuple[Any, dict[str, Any], dict[str, Any] | None]:
    if isinstance(result, tuple) and len(result) == 3:
        output, metrics, metadata = result
        return output, metrics, metadata
    if isinstance(result, tuple) and len(result) == 2:
        output, metrics = result
        return output, metrics, None
    raise ValueError("Expected process_result/aggregate to return a 2-tuple or 3-tuple")


def _run_traced_call(
    api_client: Any,
    args: list[Any],
    kwargs: dict[str, Any],
    *,
    name: str,
    invoke: Callable[[], Any],
    process_result: Callable[[Any, float], _LoggedResult],
    prepare_call: Callable[
        [Any, list[Any], dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]
    ] = _prepare_traced_call,
    span_type: SpanTypeAttribute = SpanTypeAttribute.LLM,
    before_invoke: Callable[[dict[str, Any]], None] | None = None,
    finalize_logged_output: Callable[[Any, dict[str, Any], dict[str, Any] | None, str], None] | None = None,
) -> Any:
    input, clean_kwargs = prepare_call(api_client, args, kwargs)

    if before_invoke is not None:
        before_invoke(input)

    start = time.time()
    parent_export = None
    output = None
    metrics = None
    metadata = None
    with start_span(name=name, type=span_type, input=input, metadata=clean_kwargs or None) as span:
        result = invoke()
        output, metrics, metadata = _normalize_logged_result(process_result(result, start))
        span.log(output=output, metrics=metrics, metadata=metadata)
        parent_export = span.export()

    if finalize_logged_output is not None and parent_export is not None:
        finalize_logged_output(output, metrics, metadata, parent_export)

    return result


async def _run_async_traced_call(
    api_client: Any,
    args: list[Any],
    kwargs: dict[str, Any],
    *,
    name: str,
    invoke: Callable[[], Awaitable[Any]],
    process_result: Callable[[Any, float], _LoggedResult],
    prepare_call: Callable[
        [Any, list[Any], dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]
    ] = _prepare_traced_call,
    span_type: SpanTypeAttribute = SpanTypeAttribute.LLM,
    before_invoke: Callable[[dict[str, Any]], None] | None = None,
    finalize_logged_output: Callable[[Any, dict[str, Any], dict[str, Any] | None, str], None] | None = None,
) -> Any:
    input, clean_kwargs = prepare_call(api_client, args, kwargs)

    if before_invoke is not None:
        before_invoke(input)

    start = time.time()
    parent_export = None
    output = None
    metrics = None
    metadata = None
    with start_span(name=name, type=span_type, input=input, metadata=clean_kwargs or None) as span:
        result = await invoke()
        output, metrics, metadata = _normalize_logged_result(process_result(result, start))
        span.log(output=output, metrics=metrics, metadata=metadata)
        parent_export = span.export()

    if finalize_logged_output is not None and parent_export is not None:
        finalize_logged_output(output, metrics, metadata, parent_export)

    return result


def _current_parent_export() -> str | None:
    span = current_span()
    if span != NOOP_SPAN:
        return span.export()
    return _state.current_parent.get()


@contextlib.contextmanager
def _stream_span_context(
    *,
    parent: str | None,
    name: str,
    span_type: SpanTypeAttribute,
    input: dict[str, Any],  # pylint: disable=redefined-builtin
    metadata: dict[str, Any] | None,
):
    if parent is None:
        logger = current_logger()
        if logger is not None:
            with logger._start_span_impl(  # pylint: disable=protected-access
                name=name,
                type=span_type,
                input=input,
                metadata=metadata,
                lookup_span_parent=False,
                internal={"instrumentation": _INSTRUMENTATION},
            ) as span:
                yield span
            return

    token = _state.context_manager.set_current_span(None)
    legacy_token = _state.current_span.set(NOOP_SPAN)
    try:
        with parent_context(parent), start_span(name=name, type=span_type, input=input, metadata=metadata) as span:
            yield span
    finally:
        _state.current_span.reset(legacy_token)
        _state.context_manager.unset_current_span(token)


def _run_stream_traced_call(
    api_client: Any,
    args: list[Any],
    kwargs: dict[str, Any],
    *,
    name: str,
    invoke: Callable[[], Any],
    aggregate: Callable[[list[Any], float, float | None], _LoggedResult],
    span_type: SpanTypeAttribute = SpanTypeAttribute.LLM,
    first_token_predicate: Callable[[Any], bool] | None = None,
    prepare_call: Callable[
        [Any, list[Any], dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]
    ] = _prepare_traced_call,
    before_invoke: Callable[[dict[str, Any]], None] | None = None,
    finalize_logged_output: Callable[[Any, dict[str, Any], dict[str, Any] | None, str], None] | None = None,
    chunk_service_tier: Callable[[Any], Any] | None = None,
) -> Any:
    input, clean_kwargs = prepare_call(api_client, args, kwargs)
    captured_parent = _current_parent_export()

    def stream_generator():
        if before_invoke is not None:
            before_invoke(input)

        start = time.time()
        first_token_time = None
        output = None
        metrics = None
        metadata = None
        parent_export = None
        with _stream_span_context(
            parent=captured_parent,
            name=name,
            span_type=span_type,
            input=input,
            metadata=clean_kwargs or None,
        ) as span:
            chunks = []
            served_tier = _ServedServiceTierTracker(span)
            for chunk in invoke():
                if first_token_time is None and (
                    first_token_predicate(chunk) if first_token_predicate is not None else True
                ):
                    first_token_time = time.time()
                chunks.append(chunk)
                if chunk_service_tier is not None:
                    served_tier.observe(chunk_service_tier(chunk))
                yield chunk

            output, metrics, metadata = _normalize_logged_result(aggregate(chunks, start, first_token_time))
            span.log(output=output, metrics=metrics, metadata=metadata)
            parent_export = span.export()

        if finalize_logged_output is not None and parent_export is not None:
            finalize_logged_output(output, metrics, metadata, parent_export)

        return output

    return stream_generator()


def _run_async_stream_traced_call(
    api_client: Any,
    args: list[Any],
    kwargs: dict[str, Any],
    *,
    name: str,
    invoke: Callable[[], Awaitable[Any]],
    aggregate: Callable[[list[Any], float, float | None], _LoggedResult],
    span_type: SpanTypeAttribute = SpanTypeAttribute.LLM,
    first_token_predicate: Callable[[Any], bool] | None = None,
    prepare_call: Callable[
        [Any, list[Any], dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]
    ] = _prepare_traced_call,
    before_invoke: Callable[[dict[str, Any]], None] | None = None,
    finalize_logged_output: Callable[[Any, dict[str, Any], dict[str, Any] | None, str], None] | None = None,
    chunk_service_tier: Callable[[Any], Any] | None = None,
) -> Any:
    input, clean_kwargs = prepare_call(api_client, args, kwargs)
    captured_parent = _current_parent_export()

    async def stream_generator():
        if before_invoke is not None:
            before_invoke(input)

        start = time.time()
        first_token_time = None
        output = None
        metrics = None
        metadata = None
        parent_export = None
        with _stream_span_context(
            parent=captured_parent,
            name=name,
            span_type=span_type,
            input=input,
            metadata=clean_kwargs or None,
        ) as span:
            chunks = []
            served_tier = _ServedServiceTierTracker(span)
            async for chunk in await invoke():
                if first_token_time is None and (
                    first_token_predicate(chunk) if first_token_predicate is not None else True
                ):
                    first_token_time = time.time()
                chunks.append(chunk)
                if chunk_service_tier is not None:
                    served_tier.observe(chunk_service_tier(chunk))
                yield chunk

            output, metrics, metadata = _normalize_logged_result(aggregate(chunks, start, first_token_time))
            span.log(output=output, metrics=metrics, metadata=metadata)
            parent_export = span.export()

        if finalize_logged_output is not None and parent_export is not None:
            finalize_logged_output(output, metrics, metadata, parent_export)

    return stream_generator()


# ---------------------------------------------------------------------------
# wrapt wrapper functions (used by patchers)
# ---------------------------------------------------------------------------


def _generate_content_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    capture = _WireServiceTier()
    return _run_traced_call(
        instance._api_client,
        args,
        kwargs,
        name="generate_content",
        invoke=lambda: _call_capturing_wire_service_tier(capture, lambda: wrapped(*args, **kwargs)),
        process_result=lambda result, start: _gc_process_result(result, start, capture),
    )


def _generate_content_stream_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    capture = _WireServiceTier()
    return _run_stream_traced_call(
        instance._api_client,
        args,
        kwargs,
        name="generate_content_stream",
        invoke=lambda: _iter_capturing_wire_service_tier(capture, lambda: wrapped(*args, **kwargs)),
        aggregate=_aggregate_generate_content_chunks,
        chunk_service_tier=capture.served,
    )


def _embed_content_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    return _run_traced_call(
        instance._api_client,
        args,
        kwargs,
        name="embed_content",
        invoke=lambda: wrapped(*args, **kwargs),
        process_result=_embed_process_result,
        prepare_call=_prepare_embed_content_traced_call,
    )


def _generate_images_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    return _run_traced_call(
        instance._api_client,
        args,
        kwargs,
        name="generate_images",
        invoke=lambda: wrapped(*args, **kwargs),
        process_result=_generate_images_process_result,
        prepare_call=_prepare_generate_images_traced_call,
    )


async def _async_generate_content_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    capture = _WireServiceTier()
    return await _run_async_traced_call(
        instance._api_client,
        args,
        kwargs,
        name="generate_content",
        invoke=lambda: _await_capturing_wire_service_tier(capture, lambda: wrapped(*args, **kwargs)),
        process_result=lambda result, start: _gc_process_result(result, start, capture),
    )


async def _async_generate_content_stream_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    capture = _WireServiceTier()
    return _run_async_stream_traced_call(
        instance._api_client,
        args,
        kwargs,
        name="generate_content_stream",
        invoke=lambda: _aiter_capturing_wire_service_tier(capture, lambda: wrapped(*args, **kwargs)),
        aggregate=_aggregate_generate_content_chunks,
        chunk_service_tier=capture.served,
    )


async def _async_embed_content_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    return await _run_async_traced_call(
        instance._api_client,
        args,
        kwargs,
        name="embed_content",
        invoke=lambda: wrapped(*args, **kwargs),
        process_result=_embed_process_result,
        prepare_call=_prepare_embed_content_traced_call,
    )


async def _async_generate_images_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    return await _run_async_traced_call(
        instance._api_client,
        args,
        kwargs,
        name="generate_images",
        invoke=lambda: wrapped(*args, **kwargs),
        process_result=_generate_images_process_result,
        prepare_call=_prepare_generate_images_traced_call,
    )


def _interactions_create_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    before_invoke = lambda input: _close_interaction_tool_spans_from_input(input.get("input"))

    if kwargs.get("stream"):
        return _run_stream_traced_call(
            getattr(instance, "_client", None),
            args,
            kwargs,
            name="interactions.create",
            invoke=lambda: wrapped(*args, **kwargs),
            aggregate=_aggregate_interaction_events,
            first_token_predicate=_is_interaction_content_event,
            prepare_call=_prepare_interaction_create_traced_call,
            span_type=SpanTypeAttribute.LLM,
            before_invoke=before_invoke,
            finalize_logged_output=_finalize_interaction_tool_spans,
            chunk_service_tier=_interaction_event_service_tier,
        )

    return _run_traced_call(
        getattr(instance, "_client", None),
        args,
        kwargs,
        name="interactions.create",
        invoke=lambda: wrapped(*args, **kwargs),
        process_result=_interaction_create_process_result,
        prepare_call=_prepare_interaction_create_traced_call,
        span_type=SpanTypeAttribute.LLM,
        before_invoke=before_invoke,
        finalize_logged_output=_finalize_interaction_tool_spans,
    )


async def _async_interactions_create_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    before_invoke = lambda input: _close_interaction_tool_spans_from_input(input.get("input"))

    if kwargs.get("stream"):
        return _run_async_stream_traced_call(
            getattr(instance, "_client", None),
            args,
            kwargs,
            name="interactions.create",
            invoke=lambda: wrapped(*args, **kwargs),
            aggregate=_aggregate_interaction_events,
            first_token_predicate=_is_interaction_content_event,
            prepare_call=_prepare_interaction_create_traced_call,
            span_type=SpanTypeAttribute.LLM,
            before_invoke=before_invoke,
            finalize_logged_output=_finalize_interaction_tool_spans,
            chunk_service_tier=_interaction_event_service_tier,
        )

    return await _run_async_traced_call(
        getattr(instance, "_client", None),
        args,
        kwargs,
        name="interactions.create",
        invoke=lambda: wrapped(*args, **kwargs),
        process_result=_interaction_create_process_result,
        prepare_call=_prepare_interaction_create_traced_call,
        span_type=SpanTypeAttribute.LLM,
        before_invoke=before_invoke,
        finalize_logged_output=_finalize_interaction_tool_spans,
    )


def _interactions_get_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    if kwargs.get("stream"):
        return _run_stream_traced_call(
            getattr(instance, "_client", None),
            args,
            kwargs,
            name="interactions.get",
            invoke=lambda: wrapped(*args, **kwargs),
            aggregate=_aggregate_interaction_events,
            first_token_predicate=_is_interaction_content_event,
            prepare_call=_prepare_interaction_get_traced_call,
            span_type=SpanTypeAttribute.TASK,
            finalize_logged_output=_finalize_interaction_tool_spans,
        )

    return _run_traced_call(
        getattr(instance, "_client", None),
        args,
        kwargs,
        name="interactions.get",
        invoke=lambda: wrapped(*args, **kwargs),
        process_result=_interaction_process_result,
        prepare_call=_prepare_interaction_get_traced_call,
        span_type=SpanTypeAttribute.TASK,
        finalize_logged_output=_finalize_interaction_tool_spans,
    )


async def _async_interactions_get_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    if kwargs.get("stream"):
        return _run_async_stream_traced_call(
            getattr(instance, "_client", None),
            args,
            kwargs,
            name="interactions.get",
            invoke=lambda: wrapped(*args, **kwargs),
            aggregate=_aggregate_interaction_events,
            first_token_predicate=_is_interaction_content_event,
            prepare_call=_prepare_interaction_get_traced_call,
            span_type=SpanTypeAttribute.TASK,
            finalize_logged_output=_finalize_interaction_tool_spans,
        )

    return await _run_async_traced_call(
        getattr(instance, "_client", None),
        args,
        kwargs,
        name="interactions.get",
        invoke=lambda: wrapped(*args, **kwargs),
        process_result=_interaction_process_result,
        prepare_call=_prepare_interaction_get_traced_call,
        span_type=SpanTypeAttribute.TASK,
        finalize_logged_output=_finalize_interaction_tool_spans,
    )


def _interactions_cancel_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    return _run_traced_call(
        getattr(instance, "_client", None),
        args,
        kwargs,
        name="interactions.cancel",
        invoke=lambda: wrapped(*args, **kwargs),
        process_result=_interaction_process_result,
        prepare_call=_prepare_interaction_id_traced_call,
        span_type=SpanTypeAttribute.TASK,
    )


async def _async_interactions_cancel_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    return await _run_async_traced_call(
        getattr(instance, "_client", None),
        args,
        kwargs,
        name="interactions.cancel",
        invoke=lambda: wrapped(*args, **kwargs),
        process_result=_interaction_process_result,
        prepare_call=_prepare_interaction_id_traced_call,
        span_type=SpanTypeAttribute.TASK,
    )


def _interactions_delete_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    return _run_traced_call(
        getattr(instance, "_client", None),
        args,
        kwargs,
        name="interactions.delete",
        invoke=lambda: wrapped(*args, **kwargs),
        process_result=_generic_process_result,
        prepare_call=_prepare_interaction_id_traced_call,
        span_type=SpanTypeAttribute.TASK,
    )


async def _async_interactions_delete_wrapper(wrapped: Any, instance: Any, args: Any, kwargs: Any) -> Any:
    return await _run_async_traced_call(
        getattr(instance, "_client", None),
        args,
        kwargs,
        name="interactions.delete",
        invoke=lambda: wrapped(*args, **kwargs),
        process_result=_generic_process_result,
        prepare_call=_prepare_interaction_id_traced_call,
        span_type=SpanTypeAttribute.TASK,
    )
