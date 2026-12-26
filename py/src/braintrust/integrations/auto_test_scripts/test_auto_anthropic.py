"""Test auto_instrument for Anthropic."""

import anthropic
from braintrust.auto import auto_instrument
from braintrust.integrations.test_utils import autoinstrument_test_context


# 1. Verify not patched initially
original_sync_module = type(anthropic.Anthropic(api_key="test-key").messages).__module__
original_async_module = type(anthropic.AsyncAnthropic(api_key="test-key").messages).__module__

# 2. Instrument
results = auto_instrument()
assert results.get("anthropic") == True

patched_sync = anthropic.Anthropic(api_key="test-key")
patched_async = anthropic.AsyncAnthropic(api_key="test-key")
assert type(patched_sync.messages).__module__ == "braintrust.integrations.anthropic.tracing"
assert type(patched_async.messages).__module__ == "braintrust.integrations.anthropic.tracing"
assert type(patched_sync.messages).__module__ != original_sync_module
assert type(patched_async.messages).__module__ != original_async_module

# 3. Idempotent
results2 = auto_instrument()
assert results2.get("anthropic") == True

# 4. Make API call and verify span
model = "claude-haiku-5-5"
with autoinstrument_test_context("test_auto_anthropic", integration="anthropic") as memory_logger:
    # Native OpenTelemetry spans, where the SDK has them, must not repeat the Braintrust span.
    otel_kwargs, sent = {}, None
    try:
        from anthropic import _tracing  # noqa: F401
    except ImportError:
        pass
    else:
        from braintrust.otel import BraintrustSpanProcessor
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        sent = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(
            BraintrustSpanProcessor(api_key="test-key", SpanProcessor=lambda _: SimpleSpanProcessor(sent))
        )
        otel_kwargs = {"open_telemetry": {"tracer_provider": provider}}

    client = anthropic.Anthropic(**otel_kwargs)
    response = client.messages.create(
        model=model,
        max_tokens=100,
        messages=[{"role": "user", "content": "Say hi"}],
    )
    assert next(block.text for block in response.content if block.type == "text")

    spans = memory_logger.pop()
    assert len(spans) == 1, f"Expected 1 span, got {len(spans)}"
    span = spans[0]
    assert span["metadata"]["provider"] == "anthropic"
    assert "claude" in span["metadata"]["model"]
    assert sent is None or not sent.get_finished_spans()

print("SUCCESS")
