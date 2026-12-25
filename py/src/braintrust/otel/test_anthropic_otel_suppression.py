"""Regression tests for suppressing duplicate Anthropic SDK-native OTel spans (#1364)."""

import asyncio
import unittest
from types import SimpleNamespace

from braintrust._instrumentation import (
    ANTHROPIC_OTEL_INSTRUMENTATION_SCOPE,
    get_suppressed_otel_scopes,
    suppress_native_otel_scope,
)
from braintrust.integrations.anthropic import tracing as anthropic_tracing
from braintrust.logger import NOOP_SPAN, _NoopSpan
from braintrust.otel import AISpanProcessor, BraintrustSpanProcessor


class _RecordingSpan:
    """Minimal stand-in for an active Braintrust span."""

    def __init__(self, name: str):
        self.name = name
        self.logged = []
        self.ended = False

    def log(self, **kwargs):
        self.logged.append(kwargs)

    def end(self):
        self.ended = True

    def export(self):
        return ""

    def set_current(self):
        pass

    def unset_current(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        pass


class _FakeOtelSpan:
    """Minimal stand-in for an OTel Span / ReadableSpan."""

    def __init__(
        self,
        name: str,
        scope_name: str,
        trace_id: int,
        span_id: int,
        attributes: dict | None = None,
    ):
        self.name = name
        self.instrumentation_scope = SimpleNamespace(name=scope_name)
        self.context = SimpleNamespace(trace_id=trace_id, span_id=span_id)
        self.attributes = dict(attributes or {})

    def get_span_context(self):
        return self.context

    def set_attribute(self, key: str, value) -> None:
        self.attributes[key] = value


class _RecordingProcessor:
    def __init__(self):
        self.started = []
        self.ending = []
        self.ended = []

    def on_start(self, span, parent_context=None):
        self.started.append(span)

    def _on_ending(self, span):
        self.ending.append(span)

    def on_end(self, span):
        self.ended.append(span)

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis=30000):
        return True


class _FakeTracer:
    """Simulates anthropic>=1.14.0 calling start_span/end on SpanProcessors."""

    def __init__(self, processor, scope_name: str = ANTHROPIC_OTEL_INSTRUMENTATION_SCOPE):
        self._processor = processor
        self._scope_name = scope_name
        self._next_id = 1
        self._ended_ids = set()

    def start_span(self, name: str, attributes: dict | None = None) -> _FakeOtelSpan:
        span_id = self._next_id
        self._next_id += 1
        span = _FakeOtelSpan(
            name=name,
            scope_name=self._scope_name,
            trace_id=0x1234567890ABCDEF1234567890ABCDEF,
            span_id=span_id,
            attributes=attributes,
        )
        self._processor.on_start(span, None)
        return span

    def end_span(self, span: _FakeOtelSpan) -> None:
        # Match OpenTelemetry SDK single-end semantics (and Anthropic's FirstEnd guard).
        key = (span.context.trace_id, span.context.span_id)
        if key in self._ended_ids:
            return
        self._ended_ids.add(key)
        self._processor._on_ending(span)
        self._processor.on_end(span)


class _FakeSyncStream:
    def __init__(self, tracer: _FakeTracer, otel_span: _FakeOtelSpan, events):
        self._tracer = tracer
        self._otel_span = otel_span
        self._events = iter(events)

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self._events)
        except StopIteration:
            self._tracer.end_span(self._otel_span)
            raise

    def close(self):
        self._tracer.end_span(self._otel_span)


class _FakeAsyncStream:
    def __init__(self, tracer: _FakeTracer, otel_span: _FakeOtelSpan, events):
        self._tracer = tracer
        self._otel_span = otel_span
        self._events = iter(events)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._events)
        except StopIteration:
            self._tracer.end_span(self._otel_span)
            raise StopAsyncIteration

    async def close(self):
        self._tracer.end_span(self._otel_span)


class _FakeSyncStreamManager:
    def __init__(self, tracer: _FakeTracer):
        self._tracer = tracer
        self._stream = None

    def __enter__(self):
        otel_span = self._tracer.start_span(
            "anthropic.messages.create",
            attributes={"gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 5},
        )
        self._stream = _FakeSyncStream(self._tracer, otel_span, [])
        return self._stream

    def __exit__(self, exc_type, exc_value, traceback):
        if self._stream is not None:
            self._stream.close()


class _FakeAsyncStreamManager:
    def __init__(self, tracer: _FakeTracer):
        self._tracer = tracer
        self._stream = None

    async def __aenter__(self):
        otel_span = self._tracer.start_span(
            "anthropic.messages.create",
            attributes={"gen_ai.usage.input_tokens": 10, "gen_ai.usage.output_tokens": 5},
        )
        self._stream = _FakeAsyncStream(self._tracer, otel_span, [])
        return self._stream

    async def __aexit__(self, exc_type, exc_value, traceback):
        if self._stream is not None:
            await self._stream.close()


def _make_message():
    return SimpleNamespace(
        role="assistant",
        content=[SimpleNamespace(type="text", text="ok")],
        model="claude-test",
        stop_reason="end_turn",
        stop_sequence=None,
        stop_details=None,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        diagnostics=None,
    )


def _make_bt_processor(inner):
    processor = BraintrustSpanProcessor.__new__(BraintrustSpanProcessor)
    processor._exporter = SimpleNamespace(initialize=lambda: None)
    processor._processor = inner
    processor._native_otel_suppressor = None
    from braintrust.otel import _NativeOtelSpanSuppressor

    processor._native_otel_suppressor = _NativeOtelSpanSuppressor()
    return processor


class _FakeSyncMessages:
    def __init__(self, tracer: _FakeTracer, should_raise: Exception | None = None):
        self._tracer = tracer
        self._should_raise = should_raise

    def create(self, *args, **kwargs):
        otel_span = self._tracer.start_span(
            "anthropic.messages.create",
            attributes={
                "gen_ai.provider.name": "anthropic",
                "gen_ai.usage.input_tokens": 10,
                "gen_ai.usage.output_tokens": 5,
            },
        )
        if kwargs.get("stream"):
            return _FakeSyncStream(self._tracer, otel_span, [])
        try:
            if self._should_raise is not None:
                raise self._should_raise
            return _make_message()
        finally:
            self._tracer.end_span(otel_span)

    def stream(self, *args, **kwargs):
        return _FakeSyncStreamManager(self._tracer)

    def parse(self, *args, **kwargs):
        return self.create(*args, **kwargs)

    def count_tokens(self, *args, **kwargs):
        otel_span = self._tracer.start_span(
            "anthropic.messages.count_tokens",
            attributes={"gen_ai.provider.name": "anthropic"},
        )
        try:
            return SimpleNamespace(input_tokens=10)
        finally:
            self._tracer.end_span(otel_span)


class _FakeAsyncMessages:
    def __init__(self, tracer: _FakeTracer, should_raise: Exception | None = None):
        self._tracer = tracer
        self._should_raise = should_raise

    async def create(self, *args, **kwargs):
        otel_span = self._tracer.start_span(
            "anthropic.messages.create",
            attributes={
                "gen_ai.provider.name": "anthropic",
                "gen_ai.usage.input_tokens": 10,
                "gen_ai.usage.output_tokens": 5,
            },
        )
        if kwargs.get("stream"):
            return _FakeAsyncStream(self._tracer, otel_span, [])
        try:
            if self._should_raise is not None:
                raise self._should_raise
            return _make_message()
        finally:
            self._tracer.end_span(otel_span)

    def stream(self, *args, **kwargs):
        return _FakeAsyncStreamManager(self._tracer)

    async def parse(self, *args, **kwargs):
        return await self.create(*args, **kwargs)


class _FakeAnthropicClient:
    def __init__(self, messages):
        self.messages = messages
        self.beta = SimpleNamespace(messages=messages, agents=SimpleNamespace(), sessions=SimpleNamespace())


class _FakeAsyncAnthropicClient:
    def __init__(self, messages):
        self.messages = messages
        self.beta = SimpleNamespace(messages=messages, agents=SimpleNamespace(), sessions=SimpleNamespace())


class AnthropicOtelSuppressionTest(unittest.TestCase):
    def setUp(self):
        self._orig_start_span = anthropic_tracing.start_span
        self.bt_spans = []

        def fake_start_span(**kwargs):
            span = _RecordingSpan(kwargs["name"])
            self.bt_spans.append(span)
            return span

        anthropic_tracing.start_span = fake_start_span

    def tearDown(self):
        anthropic_tracing.start_span = self._orig_start_span
        self.assertEqual(get_suppressed_otel_scopes(), frozenset())

    def test_sync_create_suppresses_native_otel_span_and_preserves_result(self):
        inner = _RecordingProcessor()
        processor = _make_bt_processor(inner)
        tracer = _FakeTracer(processor)
        wrapped = anthropic_tracing.wrap_anthropic(_FakeAnthropicClient(_FakeSyncMessages(tracer)))

        result = wrapped.messages.create(model="claude-test", messages=[{"role": "user", "content": "hi"}])

        self.assertEqual(result.usage.input_tokens, 10)
        self.assertEqual(result.usage.output_tokens, 5)
        self.assertEqual(len(self.bt_spans), 1)
        self.assertTrue(self.bt_spans[0].ended)
        self.assertEqual(self.bt_spans[0].logged[0]["metrics"]["prompt_tokens"], 10.0)
        self.assertEqual(self.bt_spans[0].logged[0]["metrics"]["completion_tokens"], 5.0)
        self.assertEqual(inner.started, [])
        self.assertEqual(inner.ending, [])
        self.assertEqual(inner.ended, [])

    def test_async_create_suppresses_native_otel_span(self):
        inner = _RecordingProcessor()
        processor = _make_bt_processor(inner)
        tracer = _FakeTracer(processor)
        wrapped = anthropic_tracing.wrap_anthropic(_FakeAsyncAnthropicClient(_FakeAsyncMessages(tracer)))

        result = asyncio.run(
            wrapped.messages.create(model="claude-test", messages=[{"role": "user", "content": "hi"}])
        )

        self.assertEqual(result.role, "assistant")
        self.assertEqual(len(self.bt_spans), 1)
        self.assertTrue(self.bt_spans[0].ended)
        self.assertEqual(inner.started, [])
        self.assertEqual(inner.ending, [])
        self.assertEqual(inner.ended, [])

    def test_sync_and_async_streams_suppress_deferred_otel_end(self):
        inner = _RecordingProcessor()
        processor = _make_bt_processor(inner)
        tracer = _FakeTracer(processor)

        sync_wrapped = anthropic_tracing.wrap_anthropic(_FakeAnthropicClient(_FakeSyncMessages(tracer)))
        stream = sync_wrapped.messages.create(
            model="claude-test", messages=[{"role": "user", "content": "hi"}], stream=True
        )
        self.assertEqual(list(stream), [])

        with sync_wrapped.messages.stream(model="claude-test", messages=[{"role": "user", "content": "hi"}]) as s:
            self.assertEqual(list(s), [])

        async def run_async():
            async_wrapped = anthropic_tracing.wrap_anthropic(_FakeAsyncAnthropicClient(_FakeAsyncMessages(tracer)))
            astream = await async_wrapped.messages.create(
                model="claude-test", messages=[{"role": "user", "content": "hi"}], stream=True
            )
            async for _ in astream:
                pass

            async with async_wrapped.messages.stream(
                model="claude-test", messages=[{"role": "user", "content": "hi"}]
            ) as s:
                async for _ in s:
                    pass

        asyncio.run(run_async())

        self.assertEqual(len(self.bt_spans), 4)
        self.assertTrue(all(span.ended for span in self.bt_spans))
        self.assertEqual(inner.started, [])
        self.assertEqual(inner.ending, [])
        self.assertEqual(inner.ended, [])

    def test_sync_and_async_parse_suppress_native_otel_span(self):
        inner = _RecordingProcessor()
        processor = _make_bt_processor(inner)
        tracer = _FakeTracer(processor)

        sync_wrapped = anthropic_tracing.wrap_anthropic(_FakeAnthropicClient(_FakeSyncMessages(tracer)))
        sync_wrapped.messages.parse(model="claude-test", messages=[{"role": "user", "content": "hi"}])

        async_wrapped = anthropic_tracing.wrap_anthropic(_FakeAsyncAnthropicClient(_FakeAsyncMessages(tracer)))
        asyncio.run(async_wrapped.messages.parse(model="claude-test", messages=[{"role": "user", "content": "hi"}]))

        self.assertEqual(len(self.bt_spans), 2)
        self.assertEqual(inner.started, [])
        self.assertEqual(inner.ending, [])
        self.assertEqual(inner.ended, [])

    def test_ai_span_processor_suppresses_wrapped_but_keeps_unwrapped_and_other_scopes(self):
        inner = _RecordingProcessor()
        ai_processor = AISpanProcessor(inner)
        anthropic_tracer = _FakeTracer(ai_processor)
        other_tracer = _FakeTracer(ai_processor, scope_name="opentelemetry.instrumentation.httpx")

        class _NestedMessages(_FakeSyncMessages):
            def create(self, *args, **kwargs):
                http_span = other_tracer.start_span("POST /v1/messages", attributes={"gen_ai.system": "anthropic"})
                try:
                    return super().create(*args, **kwargs)
                finally:
                    other_tracer.end_span(http_span)

        wrapped = anthropic_tracing.wrap_anthropic(_FakeAnthropicClient(_NestedMessages(anthropic_tracer)))
        wrapped.messages.create(model="claude-test", messages=[{"role": "user", "content": "hi"}])

        unwrapped = _FakeAnthropicClient(_FakeSyncMessages(anthropic_tracer))
        unwrapped.messages.create(model="claude-test", messages=[{"role": "user", "content": "hi"}])
        wrapped.messages.count_tokens(model="claude-test", messages=[{"role": "user", "content": "hi"}])

        self.assertEqual([s.name for s in inner.ended], [
            "POST /v1/messages",
            "anthropic.messages.create",
            "anthropic.messages.count_tokens",
        ])

    def test_noop_braintrust_span_preserves_native_otel_span(self):
        inner = _RecordingProcessor()
        processor = _make_bt_processor(inner)
        tracer = _FakeTracer(processor)

        for noop in (NOOP_SPAN, _NoopSpan()):
            anthropic_tracing.start_span = lambda **kwargs: noop
            wrapped = anthropic_tracing.wrap_anthropic(_FakeAnthropicClient(_FakeSyncMessages(tracer)))
            wrapped.messages.create(model="claude-test", messages=[{"role": "user", "content": "hi"}])

        self.assertEqual(len(inner.started), 2)
        self.assertEqual(len(inner.ended), 2)

    def test_exception_preserves_error_and_resets_suppression(self):
        inner = _RecordingProcessor()
        processor = _make_bt_processor(inner)
        tracer = _FakeTracer(processor)
        boom = RuntimeError("provider failure")
        wrapped = anthropic_tracing.wrap_anthropic(
            _FakeAnthropicClient(_FakeSyncMessages(tracer, should_raise=boom))
        )

        with self.assertRaises(RuntimeError) as ctx:
            wrapped.messages.create(model="claude-test", messages=[{"role": "user", "content": "hi"}])

        self.assertIs(ctx.exception, boom)
        self.assertEqual(get_suppressed_otel_scopes(), frozenset())
        self.assertEqual(inner.started, [])
        self.assertEqual(inner.ended, [])
        self.assertTrue(self.bt_spans[0].ended)
        self.assertIs(self.bt_spans[0].logged[0]["error"], boom)

        # Subsequent unwrapped call must emit its native OTel span normally.
        unwrapped = _FakeAnthropicClient(_FakeSyncMessages(tracer))
        unwrapped.messages.create(model="claude-test", messages=[{"role": "user", "content": "hi"}])
        self.assertEqual(len(inner.ended), 1)

    def test_concurrent_async_unwrapped_call_is_not_suppressed(self):
        inner = _RecordingProcessor()
        processor = _make_bt_processor(inner)
        tracer = _FakeTracer(processor)

        class _SlowSyncLikeAsyncMessages(_FakeAsyncMessages):
            async def create(self, *args, **kwargs):
                await asyncio.sleep(0)
                return await super().create(*args, **kwargs)

        async def run():
            wrapped = anthropic_tracing.wrap_anthropic(
                _FakeAsyncAnthropicClient(_SlowSyncLikeAsyncMessages(tracer))
            )
            unwrapped = _FakeAsyncAnthropicClient(_SlowSyncLikeAsyncMessages(tracer))
            await asyncio.gather(
                wrapped.messages.create(model="claude-test", messages=[{"role": "user", "content": "w"}]),
                unwrapped.messages.create(model="claude-test", messages=[{"role": "user", "content": "u"}]),
            )

        asyncio.run(run())
        self.assertEqual(len(self.bt_spans), 1)
        self.assertEqual(len(inner.ended), 1)

    def test_nested_suppression_context_resets_cleanly(self):
        with suppress_native_otel_scope(ANTHROPIC_OTEL_INSTRUMENTATION_SCOPE):
            self.assertIn(ANTHROPIC_OTEL_INSTRUMENTATION_SCOPE, get_suppressed_otel_scopes())
            with suppress_native_otel_scope(ANTHROPIC_OTEL_INSTRUMENTATION_SCOPE):
                self.assertIn(ANTHROPIC_OTEL_INSTRUMENTATION_SCOPE, get_suppressed_otel_scopes())
            self.assertIn(ANTHROPIC_OTEL_INSTRUMENTATION_SCOPE, get_suppressed_otel_scopes())
        self.assertEqual(get_suppressed_otel_scopes(), frozenset())

    def test_managed_agents_sessions_create_suppresses_native_otel_span(self):
        inner = _RecordingProcessor()
        processor = _make_bt_processor(inner)
        tracer = _FakeTracer(processor)

        class _FakeSessions:
            def create(self, *args, **kwargs):
                otel_span = tracer.start_span(
                    "anthropic.sessions.create",
                    attributes={"gen_ai.provider.name": "anthropic"},
                )
                try:
                    return SimpleNamespace(id="sess_1", status="idle")
                finally:
                    tracer.end_span(otel_span)

        client = SimpleNamespace(messages=_FakeSyncMessages(tracer), beta=SimpleNamespace(
            messages=_FakeSyncMessages(tracer),
            agents=SimpleNamespace(),
            sessions=_FakeSessions(),
        ))
        typed_client = type("Anthropic", (), client.__dict__)()
        wrapped = anthropic_tracing.wrap_anthropic(typed_client)
        result = wrapped.beta.sessions.create(environment_id="env_1")

        self.assertEqual(result.id, "sess_1")
        self.assertEqual(len(self.bt_spans), 1)
        self.assertEqual(inner.started, [])
        self.assertEqual(inner.ended, [])

    def test_braintrust_span_processor_skips_parent_attr_and_exporter_init(self):
        inner = _RecordingProcessor()
        init_calls = []
        processor = _make_bt_processor(inner)
        processor._exporter = SimpleNamespace(initialize=lambda: init_calls.append(True))
        tracer = _FakeTracer(processor)

        # Even if a Braintrust parent value were set in OTel context, suppressed spans stay untouched.
        try:
            from opentelemetry import context as otel_context
        except ImportError:
            self.skipTest("opentelemetry-api not installed")

        token = otel_context.attach(otel_context.set_value("braintrust.parent", "project_name:test"))
        try:
            wrapped = anthropic_tracing.wrap_anthropic(_FakeAnthropicClient(_FakeSyncMessages(tracer)))
            wrapped.messages.create(model="claude-test", messages=[{"role": "user", "content": "hi"}])
            self.assertEqual(init_calls, [])
            self.assertEqual(inner.started, [])
            self.assertEqual(inner.ended, [])

            # Unwrapped call still receives braintrust.parent and initializes the exporter.
            unwrapped = _FakeAnthropicClient(_FakeSyncMessages(tracer))
            unwrapped.messages.create(model="claude-test", messages=[{"role": "user", "content": "hi"}])
            self.assertEqual(len(init_calls), 1)
            self.assertEqual(len(inner.ended), 1)
            self.assertEqual(inner.ended[0].attributes["braintrust.parent"], "project_name:test")
        finally:
            otel_context.detach(token)

    def test_other_otel_processor_receives_unmodified_span(self):
        bt_inner = _RecordingProcessor()
        bt_processor = _make_bt_processor(bt_inner)
        other_processor = _RecordingProcessor()

        class _FanoutProcessor:
            def on_start(self, span, parent_context=None):
                bt_processor.on_start(span, parent_context)
                other_processor.on_start(span, parent_context)

            def _on_ending(self, span):
                bt_processor._on_ending(span)
                other_processor._on_ending(span)

            def on_end(self, span):
                bt_processor.on_end(span)
                other_processor.on_end(span)

        tracer = _FakeTracer(_FanoutProcessor())
        wrapped = anthropic_tracing.wrap_anthropic(_FakeAnthropicClient(_FakeSyncMessages(tracer)))
        wrapped.messages.create(model="claude-test", messages=[{"role": "user", "content": "hi"}])

        self.assertEqual(bt_inner.ended, [])
        self.assertEqual(len(other_processor.ended), 1)
        self.assertEqual(other_processor.ended[0].attributes["gen_ai.usage.input_tokens"], 10)
        self.assertNotIn("braintrust.parent", other_processor.ended[0].attributes)

    def test_ai_span_processor_custom_filter_true_still_drops_suppressed_span(self):
        inner = _RecordingProcessor()
        ai_processor = AISpanProcessor(inner, custom_filter=lambda _span: True)
        tracer = _FakeTracer(ai_processor)
        wrapped = anthropic_tracing.wrap_anthropic(_FakeAnthropicClient(_FakeSyncMessages(tracer)))
        wrapped.messages.create(model="claude-test", messages=[{"role": "user", "content": "hi"}])

        self.assertEqual(inner.started, [])
        self.assertEqual(inner.ending, [])
        self.assertEqual(inner.ended, [])

    def test_with_raw_response_preserves_native_otel_span(self):
        inner = _RecordingProcessor()
        processor = _make_bt_processor(inner)
        tracer = _FakeTracer(processor)
        client = _FakeAnthropicClient(_FakeSyncMessages(tracer))
        client.with_raw_response = SimpleNamespace(messages=_FakeSyncMessages(tracer))

        wrapped = anthropic_tracing.wrap_anthropic(client)
        wrapped.with_raw_response.messages.create(model="claude-test", messages=[{"role": "user", "content": "hi"}])

        self.assertEqual(self.bt_spans, [])
        self.assertEqual(len(inner.ended), 1)

    def test_tool_runner_suppresses_model_call_but_keeps_unwrapped_tool_span(self):
        inner = _RecordingProcessor()
        processor = _make_bt_processor(inner)
        tracer = _FakeTracer(processor)
        unwrapped_client = _FakeAnthropicClient(_FakeSyncMessages(tracer))

        class _ToolCallingUnwrappedAnthropic:
            name = "sub_llm"

            def call(self, tool_input):
                unwrapped_client.messages.create(model="claude-test", messages=[{"role": "user", "content": "sub"}])
                return "tool-ok"

        class _RunnerMessages(_FakeSyncMessages):
            def __init__(self, client_ref):
                super().__init__(tracer)
                self._client = client_ref

            def tool_runner(self, *args, **kwargs):
                tool = kwargs["tools"][0]
                # Mirror anthropic SDK: tool_runner binds to the resource's _client (wrapped copy).
                bound_client = self._client

                class _Runner:
                    def __init__(self):
                        self._done = False

                    def __iter__(self):
                        return self

                    def __next__(self):
                        if self._done:
                            raise StopIteration
                        self._done = True
                        bound_client.messages.create(model="claude-test", messages=[{"role": "user", "content": "hi"}])
                        tool.call({"q": "x"})
                        return _make_message()

                    def until_done(self):
                        return _make_message()

                return _Runner()

        client = _FakeAnthropicClient(None)
        client.messages = _RunnerMessages(client)
        wrapped = anthropic_tracing.wrap_anthropic(client)
        runner = wrapped.messages.tool_runner(
            model="claude-test",
            messages=[{"role": "user", "content": "hi"}],
            tools=[_ToolCallingUnwrappedAnthropic()],
        )
        self.assertEqual(len(list(runner)), 1)
        # Wrapped model call suppressed; tool's unwrapped client call preserved.
        self.assertEqual(len(inner.ended), 1)

    def test_suppress_native_otel_helper_has_no_otel_dependency(self):
        # Verify _suppress_native_otel works cleanly even when OTEL_AVAILABLE is False
        # and does not touch or depend on braintrust.otel.
        import braintrust.otel as bt_otel

        orig_available = bt_otel.OTEL_AVAILABLE
        bt_otel.OTEL_AVAILABLE = False
        try:
            with anthropic_tracing._suppress_native_otel(_RecordingSpan("test")):
                self.assertIn(ANTHROPIC_OTEL_INSTRUMENTATION_SCOPE, get_suppressed_otel_scopes())
            self.assertEqual(get_suppressed_otel_scopes(), frozenset())
        finally:
            bt_otel.OTEL_AVAILABLE = orig_available


if __name__ == "__main__":
    unittest.main()
