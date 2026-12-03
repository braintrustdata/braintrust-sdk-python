"""Shared tracing utilities for Braintrust SDK integrations.

These helpers are common building blocks used across multiple provider
integrations. Keeping them here avoids duplication and makes behavioral fixes
propagate to all providers at once.

Names are prefixed with ``_`` so that consumer modules can import them
directly without aliasing (e.g. ``from braintrust.integrations.utils import
_try_to_dict``).
"""

import base64
import binascii
import io
import math
import mimetypes
import os
import re
import time
import warnings
import wave
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from numbers import Real
from typing import Any

from braintrust.env import BraintrustEnv
from braintrust.logger import Attachment, Span
from braintrust.util import is_numeric


_DATA_URL_RE = re.compile(r"^data:([^;]+);base64,(.+)$")

# Keep these overrides narrow and deterministic across platforms. Python's
# mimetypes registry varies by OS (notably on Windows), which can otherwise
# produce verbose vendor-subtype suffixes instead of common file extensions.
_KNOWN_ATTACHMENT_EXTENSIONS = {
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
}


def _try_to_dict(obj: Any) -> dict[str, Any] | Any:
    """Best-effort conversion of an SDK response object to a plain dict.

    Tries, in order:
      1. ``model_dump(mode="python")`` (preferred for Pydantic v2 objects)
      2. ``model_dump()``               (fallback for SDKs with custom signatures)
      3. ``to_dict()``                  (used by some provider SDK response objects)
      4. ``dict()``                     (Pydantic v1 / legacy)
      5. ``vars(obj)``                  (plain Python attribute bags)
      6. returns *obj* unchanged

    Only dict-like conversion results are accepted; non-dict results are
    ignored so later fallbacks still run.

    Pydantic serializer warnings (common with generic/discriminated-union
    models such as OpenAI's ``ParsedResponse[T]``) are suppressed.
    """
    if isinstance(obj, dict):
        return obj

    model_dump = getattr(obj, "model_dump", None)

    def _call_model_dump_python() -> Any:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Pydantic serializer warnings", category=UserWarning)
            return model_dump(mode="python")

    def _call_model_dump() -> Any:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Pydantic serializer warnings", category=UserWarning)
            return model_dump()

    to_dict = getattr(obj, "to_dict", None)
    dict_method = getattr(obj, "dict", None)

    converters: list[Callable[[], Any]] = []
    if callable(model_dump):
        converters.extend((_call_model_dump_python, _call_model_dump))
    if callable(to_dict):
        converters.append(to_dict)
    if callable(dict_method):
        converters.append(dict_method)
    converters.append(lambda: vars(obj))

    for converter in converters:
        try:
            result = converter()
        except Exception:
            continue
        if isinstance(result, dict):
            return result

    return obj


def _camel_to_snake(value: str) -> str:
    """Convert a camelCase or PascalCase string into snake_case."""
    out = []
    for char in value:
        if char.isupper():
            out.append("_")
            out.append(char.lower())
        else:
            out.append(char)
    return "".join(out).lstrip("_")


def _is_supported_metric_value(value: Any) -> bool:
    """Return ``True`` for numeric metric values, excluding booleans."""
    return isinstance(value, Real) and not isinstance(value, bool)


def _tensor_shape(result: object) -> list[int] | None:
    """Read tensor dimensions from runtime shape metadata without inspecting values."""
    shape = getattr(result, "shape", None)
    if shape is None:
        return None
    try:
        return [int(dimension) for dimension in shape]
    except (TypeError, ValueError, OverflowError):
        return None


def _attachment_filename_for_mime_type(mime_type: str, *, prefix: str = "file") -> str:
    """Return a stable filename for *mime_type* using *prefix*.

    Examples:
    - ``image/png`` with prefix ``image`` -> ``image.png``
    - ``application/pdf`` with prefix ``document`` -> ``document.pdf``
    - ``image/svg+xml`` with prefix ``file`` -> ``file.svg``
    - ``application/vnd.openxmlformats-officedocument.spreadsheetml.sheet``
      with prefix ``file`` -> ``file.xlsx``
    """
    extension = _KNOWN_ATTACHMENT_EXTENSIONS.get(mime_type)
    if extension is None:
        guessed_extension = mimetypes.guess_extension(mime_type)
        if guessed_extension:
            extension = guessed_extension.lstrip(".")
        else:
            extension = mime_type.split("/", 1)[1] if "/" in mime_type else "bin"
            extension = extension.split("+", 1)[0]
    return f"{prefix}.{extension}"


@dataclass(frozen=True)
class _ResolvedAttachment:
    attachment: Attachment

    @property
    def mime_type(self) -> str:
        return self.attachment.reference.get("content_type") or "application/octet-stream"

    @property
    def filename(self) -> str:
        return self.attachment.reference.get("filename") or "file"

    @property
    def is_image(self) -> bool:
        return self.mime_type.startswith("image/")

    @property
    def multimodal_part_payload(self) -> dict[str, Any]:
        if self.is_image:
            return {"image_url": {"url": self.attachment}}
        return {"file": {"file_data": self.attachment, "filename": self.filename}}


def _label_for_mime_type(mime_type: str, label: str | None) -> str:
    if label is not None:
        return label
    return "image" if mime_type.startswith("image/") else "file"


def _default_attachment_filename(
    mime_type: str,
    *,
    filename: str | None = None,
    label: str | None = None,
    prefix: str | None = None,
) -> str:
    return filename or _attachment_filename_for_mime_type(
        mime_type,
        prefix=prefix or _label_for_mime_type(mime_type, label),
    )


def _resolved_attachment_from_bytes(
    data: bytes | bytearray,
    mime_type: str,
    *,
    filename: str | None = None,
    label: str | None = None,
    prefix: str | None = None,
) -> _ResolvedAttachment:
    resolved_filename = _default_attachment_filename(mime_type, filename=filename, label=label, prefix=prefix)
    attachment = Attachment(
        data=data if isinstance(data, bytes) else bytes(data),
        filename=resolved_filename,
        content_type=mime_type,
    )
    return _ResolvedAttachment(attachment=attachment)


def _resolved_attachment_from_base64(
    data: str,
    mime_type: str,
    *,
    filename: str | None = None,
    label: str | None = None,
    prefix: str | None = None,
) -> _ResolvedAttachment | None:
    raw_data = data.partition(",")[2] if data.startswith("data:") else data

    try:
        decoded = base64.b64decode(raw_data, validate=True)
    except (binascii.Error, ValueError):
        return None

    return _resolved_attachment_from_bytes(decoded, mime_type, filename=filename, label=label, prefix=prefix)


def _materialize_attachment(
    value: Any,
    *,
    mime_type: str | None = None,
    filename: str | None = None,
    label: str | None = None,
    prefix: str | None = None,
) -> _ResolvedAttachment | None:
    """Resolve common attachment inputs into a concrete attachment object.

    Supports existing :class:`Attachment` objects, bytes-like data, raw base64
    strings, data URLs, filesystem paths, file-like objects, and common
    ``(filename, value, content_type)`` tuple inputs.
    """
    if value is None:
        return None

    if isinstance(value, Attachment):
        ref_ct = value.reference.get("content_type")
        ref_fn = value.reference.get("filename")
        resolved_mime_type = mime_type or ref_ct or "application/octet-stream"
        resolved_filename = (
            filename
            or ref_fn
            or _default_attachment_filename(
                resolved_mime_type,
                label=label,
                prefix=prefix,
            )
        )
        if ref_ct != resolved_mime_type or ref_fn != resolved_filename:
            attachment = Attachment(
                data=value.data,
                filename=resolved_filename,
                content_type=resolved_mime_type,
            )
            return _ResolvedAttachment(attachment=attachment)
        return _ResolvedAttachment(attachment=value)

    if isinstance(value, tuple):
        tuple_filename = value[0] if value and isinstance(value[0], (str, os.PathLike)) else None
        tuple_value = value[1] if len(value) > 1 else None
        tuple_content_type = value[2] if len(value) > 2 and isinstance(value[2], str) else None
        return _materialize_attachment(
            tuple_value,
            mime_type=mime_type or tuple_content_type,
            filename=filename or (os.path.basename(os.fspath(tuple_filename)) if tuple_filename is not None else None),
            label=label,
            prefix=prefix,
        )

    if isinstance(value, (bytes, bytearray)):
        resolved_mime_type = (
            mime_type
            or (mimetypes.guess_type(filename)[0] if filename is not None else None)
            or "application/octet-stream"
        )
        return _resolved_attachment_from_bytes(
            value, resolved_mime_type, filename=filename, label=label, prefix=prefix
        )

    if isinstance(value, (str, os.PathLike)):
        path_or_data = os.fspath(value)
        data_url_match = _DATA_URL_RE.match(path_or_data) if isinstance(value, str) else None
        if data_url_match:
            data_url_mime_type, _ = data_url_match.groups()
            return _resolved_attachment_from_base64(
                path_or_data,
                mime_type or data_url_mime_type,
                filename=filename,
                label=label,
                prefix=prefix,
            )

        try:
            with open(path_or_data, "rb") as file_obj:
                data = file_obj.read()
        except OSError:
            if isinstance(value, str) and mime_type is not None:
                return _resolved_attachment_from_base64(
                    value,
                    mime_type,
                    filename=filename,
                    label=label,
                    prefix=prefix,
                )
            return None

        resolved_filename = filename or os.path.basename(path_or_data)
        resolved_mime_type = mime_type or mimetypes.guess_type(resolved_filename)[0] or "application/octet-stream"
        return _resolved_attachment_from_bytes(
            data,
            resolved_mime_type,
            filename=resolved_filename,
            label=label,
            prefix=prefix,
        )

    read = getattr(value, "read", None)
    if callable(read):
        file_name_attr = getattr(value, "name", None)
        resolved_filename = filename or (os.path.basename(file_name_attr) if isinstance(file_name_attr, str) else None)
        resolved_mime_type = (
            mime_type
            or (mimetypes.guess_type(resolved_filename)[0] if resolved_filename is not None else None)
            or "application/octet-stream"
        )

        position = None
        try:
            position = value.tell()
        except Exception:
            pass

        try:
            data = value.read()
        finally:
            if position is not None:
                try:
                    value.seek(position)
                except Exception:
                    pass

        if isinstance(data, str):
            data = data.encode()
        if isinstance(data, (bytes, bytearray)):
            return _resolved_attachment_from_bytes(
                data,
                resolved_mime_type,
                filename=resolved_filename,
                label=label,
                prefix=prefix,
            )
        return None

    return None


def _materialize_chat_message_content_part(part: Any) -> Any:
    """Materialize binary payloads inside one OpenAI-style message content part.

    Handles the three part types that Braintrust integrations commonly see in
    chat-completions ``messages``:

    - ``{"type": "image_url", "image_url": {"url": ...}}``
    - ``{"type": "input_audio", "input_audio": {"data": ..., "format": ...}}``
    - ``{"type": "file", "file": {"file_data": ..., "filename": ...}}``

    Data URLs, raw base64 strings, and bytes are converted into
    :class:`braintrust.logger.Attachment` objects; plain remote URLs and
    already-materialized attachments pass through unchanged. Unrecognized part
    shapes are returned untouched.
    """
    if not isinstance(part, dict):
        return part

    part_type = part.get("type")
    if part_type == "image_url":
        image_url = part.get("image_url")
        url = image_url.get("url") if isinstance(image_url, dict) else image_url
        if isinstance(url, str) and url.startswith("data:"):
            resolved = _materialize_attachment(url)
            if resolved is not None:
                return {**part, "image_url": {"url": resolved.attachment}}
    elif part_type == "input_audio":
        audio = part.get("input_audio") if isinstance(part.get("input_audio"), dict) else {}
        data = audio.get("data")
        fmt = audio.get("format")
        if isinstance(data, str) and data:
            mime = f"audio/{fmt}" if fmt else None
            resolved = _materialize_attachment(data, mime_type=mime)
            if resolved is not None:
                return {**part, "input_audio": {**audio, "data": resolved.attachment}}
    elif part_type == "file":
        file_obj = part.get("file") if isinstance(part.get("file"), dict) else {}
        data = file_obj.get("file_data")
        if isinstance(data, str) and data:
            filename = file_obj.get("filename")
            resolved = _materialize_attachment(data, filename=filename if isinstance(filename, str) else None)
            if resolved is not None:
                return {**part, "file": {**file_obj, "file_data": resolved.attachment}}

    return part


def _normalize_chat_messages(messages: Any) -> Any:
    """Return *messages* with binary multimodal content parts materialized.

    Plain strings, ``None`` and non-list inputs are returned unchanged. Each
    list element with ``list`` content has its parts walked through
    :func:`_materialize_chat_message_content_part`; messages with string
    content pass through untouched.
    """
    if not isinstance(messages, list):
        return messages

    normalized: list[Any] = []
    for msg in messages:
        if not isinstance(msg, dict):
            normalized.append(msg)
            continue
        content = msg.get("content")
        if isinstance(content, list):
            normalized.append({**msg, "content": [_materialize_chat_message_content_part(p) for p in content]})
        else:
            normalized.append(msg)
    return normalized


# Image `output_format` values whose MIME type is not `image/<format>`.
_IMAGE_FORMAT_TO_MIME_TYPE = {
    "svg": "image/svg+xml",
}


def _image_attachment_from_base64(
    data: Any,
    *,
    output_format: Any,
    index: int,
) -> tuple[_ResolvedAttachment | None, int | None]:
    """Materialize a generated base64 image as an attachment, returning it and its size in bytes."""
    if not isinstance(data, str):
        return None, None

    extension = output_format if isinstance(output_format, str) and output_format else "png"
    mime_type = extension if "/" in extension else _IMAGE_FORMAT_TO_MIME_TYPE.get(extension, f"image/{extension}")
    resolved_attachment = _materialize_attachment(
        data,
        mime_type=mime_type,
        prefix=f"generated_image_{index}",
    )
    if resolved_attachment is None:
        return None, None
    return resolved_attachment, len(resolved_attachment.attachment.data)


_AUDIO_FORMAT_TO_MIME_TYPE = {
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
    "opus": "audio/opus",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "pcm": "audio/pcm",
    "pcm16": "audio/pcm",
}


def _get_requested_audio_format(params: dict[str, Any]) -> str | None:
    audio = params.get("audio")
    if not isinstance(audio, dict):
        return None

    audio_format = audio.get("format")
    return audio_format if isinstance(audio_format, str) else None


def _decode_chat_completion_audio_chunk(data: Any) -> bytes | None:
    if isinstance(data, (bytes, bytearray)):
        return bytes(data)
    if not isinstance(data, str):
        return None

    raw_data = data.partition(",")[2] if data.startswith("data:") else data
    try:
        return base64.b64decode(raw_data, validate=True)
    except (binascii.Error, ValueError):
        return None


def _infer_audio_mime_type(response: Any, response_format: Any = None) -> str:
    raw_response = getattr(response, "response", None)
    if raw_response is None and isinstance(response, Mapping):
        raw_response = response.get("response")

    headers = getattr(raw_response, "headers", None)
    if headers is not None:
        content_type = headers.get("content-type")
        if isinstance(content_type, str) and content_type:
            return content_type.split(";", 1)[0].strip()

    if isinstance(response_format, str) and response_format:
        normalized = response_format.lower()
        return _AUDIO_FORMAT_TO_MIME_TYPE.get(
            normalized,
            normalized if "/" in normalized else f"audio/{normalized}",
        )

    return "application/octet-stream"


def _resolve_audio_attachment_options(
    *,
    capture_audio_attachments: bool | None = None,
    capture_user_audio_attachments: bool | None = None,
    capture_agent_audio_attachments: bool | None = None,
) -> tuple[bool, bool]:
    """Resolve generic user and agent audio attachment settings.

    Per-speaker arguments take precedence over the aggregate argument, which
    takes precedence over ``BRAINTRUST_CAPTURE_USER_AUDIO_ATTACHMENTS`` or
    ``BRAINTRUST_CAPTURE_AGENT_AUDIO_ATTACHMENTS``. Audio attachments are
    disabled when no argument or environment variable enables them. The returned tuple is
    ``(capture_user_audio_attachments, capture_agent_audio_attachments)``.
    """

    def resolve(specific: bool | None, environment: bool) -> bool:
        if specific is not None:
            return specific
        if capture_audio_attachments is not None:
            return capture_audio_attachments
        return environment

    return (
        resolve(
            capture_user_audio_attachments,
            BraintrustEnv.CAPTURE_USER_AUDIO_ATTACHMENTS.get(False),
        ),
        resolve(
            capture_agent_audio_attachments,
            BraintrustEnv.CAPTURE_AGENT_AUDIO_ATTACHMENTS.get(False),
        ),
    )


def _pcm_to_wav(audio: bytes, *, sample_rate: int, num_channels: int) -> bytes:
    """Wrap signed 16-bit PCM audio bytes in a WAV container."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        writer: Any = wav_file
        writer.setnchannels(num_channels)  # pylint: disable=no-member
        writer.setsampwidth(2)  # pylint: disable=no-member
        writer.setframerate(sample_rate)  # pylint: disable=no-member
        writer.writeframes(audio)  # pylint: disable=no-member
    return buffer.getvalue()


def _extract_audio_output(
    response: Any,
    *,
    response_format: Any = None,
    prefix: str = "generated_audio",
) -> dict[str, Any]:
    """Materialize audio from a binary response or already assembled bytes."""
    audio_bytes = response if isinstance(response, (bytes, bytearray)) else getattr(response, "content", None)
    if not isinstance(audio_bytes, (bytes, bytearray)) and isinstance(response, Mapping):
        raw_response = response.get("response")
        audio_bytes = getattr(raw_response, "content", None)

    if not isinstance(audio_bytes, (bytes, bytearray)):
        return {"type": "audio"}

    mime_type = _infer_audio_mime_type(response, response_format)
    resolved_attachment = _materialize_attachment(
        audio_bytes,
        mime_type=mime_type,
        prefix=prefix,
    )
    if resolved_attachment is None:
        return {
            "type": "audio",
            "mime_type": mime_type,
            "audio_size_bytes": len(audio_bytes),
        }

    return {
        "type": "audio",
        "mime_type": resolved_attachment.mime_type,
        "audio_size_bytes": len(audio_bytes),
        **resolved_attachment.multimodal_part_payload,
    }


def _is_not_given(value: object) -> bool:
    """Return ``True`` when *value* is a provider omitted-parameter sentinel.

    Works by type-name inspection so that Braintrust does not need a
    direct import dependency on any provider SDK.
    """
    if value is None:
        return False
    try:
        return type(value).__name__ in {"NotGiven", "Omit"}
    except Exception:
        return False


def _normalize_service_tier(value: Any) -> str | None:
    """Normalize a provider service tier identifier, or return ``None`` if unusable."""
    if isinstance(value, Enum):
        value = value.value
    if not isinstance(value, str):
        return None
    tier = value.strip().lower()
    return tier or None


def _service_tier_metadata(*, requested: Any = None, served: Any = None) -> dict[str, str]:
    """Return canonical ``requested_service_tier`` / ``served_service_tier`` metadata.

    The fields are independent: a requested tier (or policy such as ``"auto"``)
    never implies the served tier. Absent, empty, or non-string values are omitted.
    """
    metadata: dict[str, str] = {}
    if (tier := _normalize_service_tier(requested)) is not None:
        metadata["requested_service_tier"] = tier
    if (tier := _normalize_service_tier(served)) is not None:
        metadata["served_service_tier"] = tier
    return metadata


def _service_tier_type(value: Any) -> Any:
    """Reduce a ``{"type": tier}`` object (e.g. Bedrock ``serviceTier``) to its ``type``."""
    return value.get("type") if isinstance(value, Mapping) else value


class _ServedServiceTierTracker:
    """Log a streamed call's served tier on its span as soon as it is reported or changes.

    Logging on change, not at stream end, keeps an observed tier when the caller
    stops early or the stream fails. Absent or empty values never erase a captured tier.
    """

    __slots__ = ("_raw", "_span", "tier")

    def __init__(self, span: Span) -> None:
        self._span = span
        self._raw: Any = None
        self.tier: str | None = None

    def observe(self, served: Any) -> None:
        # Most streams repeat the same raw value on every chunk; skip normalizing it again.
        if served is None or served == self._raw:
            return
        self._raw = served
        tier = _normalize_service_tier(served)
        if tier is not None and tier != self.tier:
            self.tier = tier
            self._span.log(metadata={"served_service_tier": tier})


def _serialize_response_format(response_format: Any) -> Any:
    """Serialize a Pydantic ``BaseModel`` subclass into a JSON-schema dict.

    Non-Pydantic values pass through unchanged. Used when logging
    ``response_format`` parameters so the span metadata contains a
    readable schema rather than a Python class reference.
    """
    try:
        from pydantic import BaseModel
    except ImportError:
        return response_format

    if isinstance(response_format, type) and issubclass(response_format, BaseModel):
        return dict(
            type="json_schema",
            json_schema=dict(
                name=response_format.__name__,
                schema=response_format.model_json_schema(),
            ),
        )
    return response_format


def _prettify_response_params(params: dict[str, Any], *, drop_not_given: bool = False) -> dict[str, Any]:
    """Return a shallow copy of traced request params with logging-friendly values."""
    ret = params.copy()
    if drop_not_given:
        ret = {key: value for key, value in ret.items() if not _is_not_given(value)}

    if "response_format" in ret:
        ret["response_format"] = _serialize_response_format(ret["response_format"])
    return ret


def _get_google_usage_field(usage: Any, field: str) -> Any:
    if isinstance(usage, dict):
        if field in usage:
            return usage[field]
        # LiteLLM can return the raw Gemini JSON instead of typed Google SDK objects.
        prefix, *rest = field.split("_")
        return usage.get(prefix + "".join(word.capitalize() for word in rest))
    return getattr(usage, field, None)


def _extract_google_modality_token_count(
    details: Any, modality: str, *, count_field: str = "token_count"
) -> int | float | None:
    counts = []
    for detail in details or []:
        detail_modality = _get_google_usage_field(detail, "modality")
        detail_modality = getattr(detail_modality, "value", detail_modality)
        token_count = _get_google_usage_field(detail, count_field)
        if isinstance(detail_modality, str) and detail_modality.upper() == modality and token_count is not None:
            counts.append(token_count)
    return sum(counts) if counts else None


def _extract_google_usage_metadata_metrics(usage_metadata: Any) -> dict[str, Any]:
    """Normalize Google GenerateContent usage metadata into Braintrust metrics."""
    if usage_metadata is None:
        return {}

    metrics: dict[str, Any] = {}
    prompt_token_count = _get_google_usage_field(usage_metadata, "prompt_token_count")
    tool_use_prompt_token_count = _get_google_usage_field(usage_metadata, "tool_use_prompt_token_count")
    if prompt_token_count is not None or tool_use_prompt_token_count is not None:
        metrics["prompt_tokens"] = (prompt_token_count or 0) + (tool_use_prompt_token_count or 0)

    candidates_token_count = _get_google_usage_field(usage_metadata, "candidates_token_count")
    thoughts_token_count = _get_google_usage_field(usage_metadata, "thoughts_token_count")
    if candidates_token_count is not None or thoughts_token_count is not None:
        metrics["completion_tokens"] = (candidates_token_count or 0) + (thoughts_token_count or 0)

    total_token_count = _get_google_usage_field(usage_metadata, "total_token_count")
    if total_token_count is not None:
        metrics["tokens"] = total_token_count

    cached_content_token_count = _get_google_usage_field(usage_metadata, "cached_content_token_count")
    if cached_content_token_count is not None:
        metrics["prompt_cached_tokens"] = cached_content_token_count

    if thoughts_token_count is not None:
        metrics["completion_reasoning_tokens"] = thoughts_token_count

    prompt_audio_tokens = _extract_google_modality_token_count(
        _get_google_usage_field(usage_metadata, "prompt_tokens_details"), "AUDIO"
    )
    if prompt_audio_tokens is not None:
        metrics["prompt_audio_tokens"] = prompt_audio_tokens

    prompt_cached_audio_tokens = _extract_google_modality_token_count(
        _get_google_usage_field(usage_metadata, "cache_tokens_details"), "AUDIO"
    )
    if prompt_cached_audio_tokens is not None:
        metrics["prompt_cached_audio_tokens"] = prompt_cached_audio_tokens

    candidates_tokens_details = _get_google_usage_field(usage_metadata, "candidates_tokens_details")
    completion_audio_tokens = _extract_google_modality_token_count(candidates_tokens_details, "AUDIO")
    if completion_audio_tokens is not None:
        metrics["completion_audio_tokens"] = completion_audio_tokens
    completion_image_tokens = _extract_google_modality_token_count(candidates_tokens_details, "IMAGE")
    if completion_image_tokens is not None:
        metrics["completion_image_tokens"] = completion_image_tokens

    return metrics


def _extract_google_usage_metadata_provider_metadata(usage_metadata: Any) -> dict[str, Any] | None:
    """Preserve Google's full cache and tool-use modality breakdowns."""
    if usage_metadata is None:
        return None

    usage_by_modality = {}
    for name in ("cache_tokens_details", "tool_use_prompt_tokens_details"):
        details = _get_google_usage_field(usage_metadata, name)
        if details:
            usage_by_modality[name] = details
    return {"usage_by_modality": usage_by_modality} if usage_by_modality else None


def _extract_openai_cached_audio_tokens(usage: Any) -> int | None:
    if not isinstance(usage, dict):
        return None
    for key in ("input_token_details", "input_tokens_details", "prompt_tokens_details"):
        details = usage.get(key)
        if isinstance(details, dict):
            cached_details = details.get("cached_tokens_details")
            if isinstance(cached_details, dict):
                count = cached_details.get("audio_tokens")
                if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                    return count
    return None


def _metered_duration_metrics(seconds: Any, *, standby_seconds: Any = None) -> dict[str, int | float]:
    return {
        name: value
        for name, value in (("usage_seconds", seconds), ("usage_standby_seconds", standby_seconds))
        if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value < math.inf
    }


def _parse_openai_audio_usage_metrics(usage: dict[str, Any]) -> dict[str, int | float]:
    input_details = (
        usage.get("input_token_details") or usage.get("input_tokens_details") or usage.get("prompt_tokens_details")
    )
    output_details = (
        usage.get("output_token_details")
        or usage.get("output_tokens_details")
        or usage.get("completion_tokens_details")
    )
    input_details = input_details if isinstance(input_details, dict) else {}
    output_details = output_details if isinstance(output_details, dict) else {}
    counts = {
        "prompt_tokens": usage.get("input_tokens", usage.get("prompt_tokens")),
        "completion_tokens": usage.get("output_tokens", usage.get("completion_tokens")),
        "tokens": usage.get("total_tokens", usage.get("tokens")),
        "prompt_audio_tokens": input_details.get("audio_tokens"),
        "prompt_cached_tokens": input_details.get("cached_tokens"),
        "prompt_cached_audio_tokens": _extract_openai_cached_audio_tokens(usage),
        "prompt_cache_creation_tokens": usage.get(
            "prompt_cache_creation_tokens", input_details.get("cache_write_tokens")
        ),
        "completion_audio_tokens": output_details.get("audio_tokens"),
        "completion_image_tokens": output_details.get("image_tokens"),
        "completion_reasoning_tokens": output_details.get("reasoning_tokens"),
    }
    return {
        **{key: value for key, value in counts.items() if type(value) is int and value >= 0},
        **_metered_duration_metrics(usage.get("seconds")),
    }


def _parse_openai_usage_metrics(
    usage: Any,
    *,
    token_name_map: Mapping[str, str],
    token_prefix_map: Mapping[str, str],
) -> dict[str, Any]:
    """Parse usage payloads that follow OpenAI's ``*_tokens`` conventions."""
    metrics: dict[str, Any] = {}

    if not usage:
        return metrics

    usage = _try_to_dict(usage)
    if not isinstance(usage, dict):
        return metrics

    cached_audio_tokens = _extract_openai_cached_audio_tokens(usage)
    if cached_audio_tokens is not None:
        metrics["prompt_cached_audio_tokens"] = cached_audio_tokens

    for name, value in usage.items():
        if name.endswith("_tokens_details"):
            if not isinstance(value, dict):
                continue
            raw_prefix = name[: -len("_tokens_details")]
            prefix = token_prefix_map.get(raw_prefix, raw_prefix)
            for nested_name, nested_value in value.items():
                if is_numeric(nested_value):
                    metrics[f"{prefix}_{nested_name}"] = nested_value
        elif is_numeric(value):
            metrics[token_name_map.get(name, name)] = value

    return metrics


def _timing_metrics(start_time: float, end_time: float, first_token_time: float | None = None) -> dict[str, float]:
    """Build a standard ``start / end / duration`` metrics dict.

    Optionally includes ``time_to_first_token`` when *first_token_time*
    is provided.
    """
    metrics: dict[str, float] = {
        "start": start_time,
        "end": end_time,
        "duration": end_time - start_time,
    }
    if first_token_time is not None:
        metrics["time_to_first_token"] = first_token_time - start_time
    return metrics


def _merge_timing_and_usage_metrics(
    start_time: float,
    usage: Any,
    usage_parser: Callable[[Any], dict[str, Any]],
    first_token_time: float | None = None,
) -> dict[str, Any]:
    """Combine standard timing metrics with provider-specific usage parsing."""
    return {
        **_timing_metrics(start_time, time.time(), first_token_time),
        **usage_parser(usage),
    }


def _log_and_end_span(
    span: Span,
    *,
    output: Any = None,
    metrics: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Log *output*, *metrics* and *metadata* (when present) then end the span."""
    event: dict[str, Any] = {}
    if output is not None:
        event["output"] = output
    if metrics:
        event["metrics"] = metrics
    if metadata:
        event["metadata"] = metadata
    if event:
        span.log(**event)
    span.end()


def _log_error_and_end_span(span: Span, error: BaseException) -> None:
    """Log an error to *span* and immediately end it."""
    span.log(error=error)
    span.end()
