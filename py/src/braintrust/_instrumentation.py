"""Framework context used by automatic provider telemetry."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

from .span_customizer import SpanCustomizer, SpanExportData


if TYPE_CHECKING:
    from .logger import Span


class _ProviderPrivacyCustomizer(SpanCustomizer):
    """Recheck the owning framework's policy when a provider record resolves."""

    def __init__(self, policy: Callable[[], bool]) -> None:
        self.policy = policy

    def on_span_export(self, data: SpanExportData) -> SpanExportData:
        if not self.policy():
            for field in ("input", "output", "error"):
                data.pop(field, None)
            # Tools, schemas, stop strings, and arbitrary provider settings can
            # contain customer content. Retain only model attribution instead
            # of maintaining a growing list of content-bearing metadata keys.
            metadata = data.get("metadata")
            if metadata is not None:
                data["metadata"] = {key: metadata[key] for key in ("model", "provider") if key in metadata}
        return data


provider_content_allowed: ContextVar[Callable[[], bool] | None] = ContextVar(
    "braintrust_provider_content_allowed", default=None
)

ANTHROPIC_OTEL_INSTRUMENTATION_SCOPE = "com.anthropic.sdk.python"

_suppressed_otel_scopes: ContextVar[frozenset[str]] = ContextVar(
    "braintrust_suppressed_otel_scopes", default=frozenset()
)


def get_suppressed_otel_scopes() -> frozenset[str]:
    """Return provider OTel instrumentation scopes suppressed in the current context."""
    return _suppressed_otel_scopes.get()


@contextmanager
def suppress_native_otel_scope(scope: str, *, active: bool = True) -> Iterator[None]:
    """Suppress matching SDK-native OTel spans in Braintrust processors while active.

    Decision is captured at span start so deferred stream span endings remain
    suppressed without mutating spans seen by non-Braintrust OTel processors.
    """
    if not active:
        yield
        return
    current = _suppressed_otel_scopes.get()
    if scope in current:
        yield
        return
    token = _suppressed_otel_scopes.set(current | {scope})
    try:
        yield
    finally:
        _suppressed_otel_scopes.reset(token)

# Explicit provider allowlist. User/tool/framework spans remain visible.
AUTOMATIC_PROVIDERS = frozenset(
    {
        "openai-auto",
        "anthropic-auto",
        "google-genai-auto",
        "litellm-auto",
        "cohere-auto",
        "mistral-auto",
        "bedrock-runtime-auto",
        "openrouter-auto",
        "huggingface-hub-auto",
        "ai-sdk-auto",
    }
)


@dataclass(kw_only=True)
class _ProviderSpanScope:
    parent: "Span"
    provider_instrumented: bool = False


# The framework's native span carries the scope through streaming and async
# execution. Weak keys release abandoned invocations with their native spans.
_provider_span_scopes: WeakKeyDictionary[Any, _ProviderSpanScope] = WeakKeyDictionary()


def _register_provider_span_scope(otel_span: Any, scope: _ProviderSpanScope) -> None:
    _provider_span_scopes[otel_span] = scope


def _pop_provider_span_scope(otel_span: Any) -> _ProviderSpanScope | None:
    return _provider_span_scopes.pop(otel_span, None) if otel_span is not None else None


def _claim_provider_span_parent(instrumentation: str | None) -> "Span | None":
    if not _provider_span_scopes or instrumentation not in AUTOMATIC_PROVIDERS:
        return None

    from opentelemetry import context
    from opentelemetry.trace.propagation import _SPAN_KEY

    otel_span = context.get_value(_SPAN_KEY)
    scope = _provider_span_scopes.get(otel_span) if otel_span is not None else None
    if scope is None:
        return None

    # The provider owns capture even when a privacy policy suppresses its span.
    scope.provider_instrumented = True
    return scope.parent
