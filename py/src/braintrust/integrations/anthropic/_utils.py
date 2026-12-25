"""Shared utilities for Anthropic API wrappers."""

from typing import Any

from braintrust.integrations.utils import _try_to_dict as _shared_try_to_dict
from braintrust.util import is_numeric


class Wrapper:
    """Base wrapper class with __getattr__ delegation to preserve original types."""

    def __init__(self, wrapped: Any):
        self.__wrapped = wrapped

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__wrapped, name)


_ANTHROPIC_USAGE_METRIC_FIELDS = (
    ("input_tokens", "prompt_tokens"),
    ("output_tokens", "completion_tokens"),
    ("cache_read_input_tokens", "prompt_cached_tokens"),
    ("cache_creation_input_tokens", "prompt_cache_creation_tokens"),
)

_ANTHROPIC_CACHE_CREATION_METRIC_FIELDS = (
    ("ephemeral_5m_input_tokens", "prompt_cache_creation_5m_tokens"),
    ("ephemeral_1h_input_tokens", "prompt_cache_creation_1h_tokens"),
)

_ANTHROPIC_USAGE_METADATA_FIELDS = frozenset(
    {
        "service_tier",
        "inference_geo",
        "speed",
        "fallback_credit",
    }
)


def _try_to_dict(obj: Any) -> dict[str, Any] | None:
    """Anthropic-flavoured object→dict conversion.

    Delegates to the shared ``_try_to_dict`` first, then returns ``None``
    (instead of the original object) when conversion fails.
    """
    result = _shared_try_to_dict(obj)
    if isinstance(result, dict):
        return result
    return None


def _set_numeric_metric(metrics: dict[str, float], name: str, value: Any) -> None:
    if is_numeric(value):
        metrics[name] = float(value)


def extract_anthropic_usage(
    usage: Any,
    *,
    include_output: bool = True,
    include_legacy_cache_creation: bool = True,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Extract normalized metrics and allowlisted metadata from Anthropic usage.

    Numeric usage fields are converted into Braintrust metrics. Allowlisted
    non-numeric fields are attached as span metadata with a ``usage_`` prefix.
    Anthropic's per-TTL cache creation breakdown supersedes the legacy aggregate
    metric, and totals are emitted only when completion usage is known.
    ``compaction`` iterations are added to the token metrics because the top-level
    usage fields exclude them.
    """
    usage = _try_to_dict(usage)
    if usage is None:
        return {}, {}

    metrics: dict[str, float] = {}
    metadata: dict[str, Any] = {}
    for source_name, metric_name in _ANTHROPIC_USAGE_METRIC_FIELDS:
        if metric_name == "completion_tokens" and not include_output:
            continue
        if metric_name == "prompt_cache_creation_tokens" and not include_legacy_cache_creation:
            continue
        _set_numeric_metric(metrics, metric_name, usage.get(source_name))

    cache_creation = _try_to_dict(usage.get("cache_creation"))
    cache_creation_breakdown: list[float] = []
    if cache_creation is not None:
        for source_name, metric_name in _ANTHROPIC_CACHE_CREATION_METRIC_FIELDS:
            value = cache_creation.get(source_name)
            if is_numeric(value):
                metrics[metric_name] = float(value)
                cache_creation_breakdown.append(float(value))

    if cache_creation_breakdown:
        metrics.pop("prompt_cache_creation_tokens", None)

    output_tokens_details = _try_to_dict(usage.get("output_tokens_details"))
    if include_output and output_tokens_details is not None:
        # Anthropic reports extended-thinking usage as a subset of output_tokens, under the
        # nested output_tokens_details.thinking_tokens field. Surface it as the normalized
        # completion_reasoning_tokens metric (matching the OpenAI/pydantic-ai integrations).
        _set_numeric_metric(metrics, "completion_reasoning_tokens", output_tokens_details.get("thinking_tokens"))

    server_tool_use = _try_to_dict(usage.get("server_tool_use"))
    if server_tool_use is not None:
        for source_name, value in server_tool_use.items():
            _set_numeric_metric(metrics, f"server_tool_use_{source_name}", value)

    has_prompt_usage = any(
        metric_name in metrics
        for metric_name in (
            "prompt_tokens",
            "prompt_cached_tokens",
            "prompt_cache_creation_tokens",
            "prompt_cache_creation_5m_tokens",
            "prompt_cache_creation_1h_tokens",
        )
    )
    if has_prompt_usage:
        effective_cache_creation_tokens = (
            sum(cache_creation_breakdown)
            if cache_creation_breakdown
            else metrics.get("prompt_cache_creation_tokens", 0)
        )
        total_prompt_tokens = (
            metrics.get("prompt_tokens", 0) + metrics.get("prompt_cached_tokens", 0) + effective_cache_creation_tokens
        )
        metrics["prompt_tokens"] = total_prompt_tokens
        if "completion_tokens" in metrics:
            metrics["tokens"] = total_prompt_tokens + metrics["completion_tokens"]

    iterations = usage.get("iterations")
    for iteration in iterations if isinstance(iterations, list) else ():
        iteration = _try_to_dict(iteration)
        # The top-level fields already include ``message`` iterations, and
        # ``advisor_message`` iterations are billed at another model's rates.
        if iteration is None or iteration.get("type") != "compaction":
            continue
        iteration_metrics, _ = extract_anthropic_usage(
            iteration,
            include_output=include_output,
            include_legacy_cache_creation=include_legacy_cache_creation,
        )
        for name, value in iteration_metrics.items():
            metrics[name] = metrics.get(name, 0.0) + value

    for name, value in usage.items():
        if name in _ANTHROPIC_USAGE_METADATA_FIELDS and value is not None:
            metadata[f"usage_{name}"] = value
    return metrics, metadata
