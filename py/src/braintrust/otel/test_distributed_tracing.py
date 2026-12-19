"""
Unit tests for distributed tracing between Braintrust and OpenTelemetry.

Tests simulated cross-service/cross-process scenarios where trace context
is exported from one service and imported in another service.
"""

import os

import pytest
from braintrust.logger import _internal_with_memory_background_logger
from braintrust.otel import BraintrustSpanProcessor, context_from_span_export
from braintrust.test_helpers import init_test_logger, preserve_env_vars


OTEL_AVAILABLE = True
try:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
except ImportError:

    class InMemorySpanExporter:
        def __init__(self):
            pass

        def get_finished_spans(self):
            return []

        def clear(self):
            pass

    OTEL_AVAILABLE = False

from dataclasses import dataclass


@dataclass
class OtelFixture:
    tracer: object
    exporter: InMemorySpanExporter
    memory_logger: object


@pytest.fixture
def otel_fixture():
    """OTEL fixture for distributed tracing tests with memory exporters."""
    if not OTEL_AVAILABLE:
        pytest.skip("OpenTelemetry not installed")

    with preserve_env_vars("BRAINTRUST_OTEL_COMPAT", "BRAINTRUST_API_KEY"):
        # Enable OTEL compatibility mode
        os.environ["BRAINTRUST_OTEL_COMPAT"] = "true"
        os.environ["BRAINTRUST_API_KEY"] = "test-api-key-for-fixture"

        # Set up memory logger for BT spans
        with _internal_with_memory_background_logger() as memory_logger:
            # Set up OTEL components
            parent = "project_name:distributed-tracing-test"
            exporter = InMemorySpanExporter()
            processor = SimpleSpanProcessor(exporter)

            # Wrap with BraintrustSpanProcessor to handle braintrust.parent
            btsp = BraintrustSpanProcessor(parent=parent)
            btsp._processor = processor

            tp = TracerProvider()
            tp.add_span_processor(btsp)
            tracer = tp.get_tracer("distributed-tracing-test")

            fixture = OtelFixture(exporter=exporter, tracer=tracer, memory_logger=memory_logger)
            yield fixture
            tp.shutdown()


def test_bt_to_otel_simple_distributed_trace(otel_fixture):
    """
    Test simple distributed trace: BT span in Service A, OTEL span in Service B.

    Simulates:
    - Service A: Creates BT span, exports context
    - Service B: Imports context, creates OTEL child span

    Verifies exported spans have:
    - Unified trace_id
    - Correct parent relationship
    - braintrust.parent attribute
    """
    project_name = "service-a-project"
    tracer = otel_fixture.tracer
    otel_exporter = otel_fixture.exporter
    memory_logger = otel_fixture.memory_logger

    logger = init_test_logger(project_name)

    # ===== Service A: Create BT span and export =====
    with logger.start_span(name="service_a_span") as service_a_span:
        # Export context for sending to Service B
        exported_context = service_a_span.export()

        service_a_trace_id = service_a_span.root_span_id
        service_a_span_id = service_a_span.span_id

    # ===== Service B: Import context and create OTEL child span =====
    # Simulate receiving exported_context over network (e.g., in HTTP header)
    from opentelemetry import context as otel_context

    ctx = context_from_span_export(exported_context)

    # Attach the context to make it current, then create the span
    token = otel_context.attach(ctx)
    try:
        with tracer.start_as_current_span("service_b_span") as service_b_span:
            service_b_span.set_attribute("service", "service_b")
    finally:
        otel_context.detach(token)

    # ===== Verify exported spans =====
    bt_spans = memory_logger.pop()
    assert len(bt_spans) == 1, "Should have 1 BT span from Service A"

    otel_spans = otel_exporter.get_finished_spans()
    assert len(otel_spans) == 1, "Should have 1 OTEL span from Service B"

    # Get the spans
    service_a_exported = bt_spans[0]
    service_b_exported = otel_spans[0]

    # Convert OTEL IDs to hex for comparison
    service_b_trace_id = format(service_b_exported.context.trace_id, "032x")
    service_b_parent_span_id = format(service_b_exported.parent.span_id, "016x") if service_b_exported.parent else None

    # Assert unified trace ID
    assert service_a_trace_id == service_b_trace_id, (
        f"Trace IDs should match: {service_a_trace_id} != {service_b_trace_id}"
    )

    # Assert Service B span has Service A span as parent
    assert service_b_parent_span_id == service_a_span_id, (
        f"Service B parent should be Service A span: {service_b_parent_span_id} != {service_a_span_id}"
    )

    # Assert braintrust.parent attribute is set on OTEL span
    assert "braintrust.parent" in service_b_exported.attributes, "OTEL span should have braintrust.parent attribute"
    assert service_b_exported.attributes["braintrust.parent"] == f"project_name:{project_name}", (
        f"braintrust.parent should be 'project_name:{project_name}'"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_bt_export_passed_via_explicit_context_kwarg(otel_fixture):
    """context_from_span_export passed as context= to start_as_current_span/start_span propagates braintrust.parent."""
    import braintrust
    from braintrust.otel import add_span_parent_to_baggage, parent_from_headers
    from opentelemetry.propagate import inject

    project_a = "service-a-explicit-ctx"
    tracer = otel_fixture.tracer
    otel_exporter = otel_fixture.exporter
    memory_logger = otel_fixture.memory_logger

    logger_a = init_test_logger(project_a)
    init_test_logger("service-c-default")

    with logger_a.start_span(name="service_a_span") as service_a_span:
        exported_context = service_a_span.export()
        service_a_trace_id = service_a_span.root_span_id
        service_a_span_id = service_a_span.span_id

    ctx = context_from_span_export(exported_context)
    with tracer.start_as_current_span("service_b_root", context=ctx) as service_b_root:
        with tracer.start_as_current_span("service_b_child"):
            pass
        token = add_span_parent_to_baggage(service_b_root)
        try:
            outbound_headers = {}
            inject(outbound_headers)
        finally:
            if token is not None:
                from opentelemetry import context as otel_context

                otel_context.detach(token)

    direct_span = tracer.start_span("service_b_start_span", context=ctx)
    direct_span.end()

    parent_for_c = parent_from_headers(outbound_headers)
    assert parent_for_c is not None
    with braintrust.start_span(name="service_c_span", parent=parent_for_c):
        pass

    bt_spans = memory_logger.pop()
    assert len(bt_spans) == 2

    otel_spans = {s.name: s for s in otel_exporter.get_finished_spans()}
    assert set(otel_spans) == {"service_b_root", "service_b_child", "service_b_start_span"}

    for name, span in otel_spans.items():
        assert format(span.context.trace_id, "032x") == service_a_trace_id, name
        assert span.attributes.get("braintrust.parent") == f"project_name:{project_a}", name

    assert format(otel_spans["service_b_root"].parent.span_id, "016x") == service_a_span_id
    assert otel_spans["service_b_child"].parent.span_id == otel_spans["service_b_root"].context.span_id
    assert format(otel_spans["service_b_start_span"].parent.span_id, "016x") == service_a_span_id
    assert bt_spans[1]["project_id"] == project_a
    assert bt_spans[1]["root_span_id"] == service_a_trace_id
    assert bt_spans[1]["span_parents"] == [format(otel_spans["service_b_root"].context.span_id, "016x")]


def test_w3c_extract_passed_via_explicit_context_kwarg(otel_fixture):
    """W3C traceparent + baggage extracted via opentelemetry.propagate.extract sets braintrust.parent via context=."""
    from opentelemetry.propagate import extract

    tracer = otel_fixture.tracer
    otel_exporter = otel_fixture.exporter
    memory_logger = otel_fixture.memory_logger

    logger = init_test_logger("w3c-upstream-project")
    with logger.start_span(name="upstream_bt") as bt_span:
        headers = bt_span.inject({})
        expected_trace_id = bt_span.root_span_id
        expected_parent_id = bt_span.span_id

    extracted_ctx = extract(headers)
    with tracer.start_as_current_span("http_server_request", context=extracted_ctx):
        with tracer.start_as_current_span("db_query"):
            pass

    memory_logger.pop()
    spans_by_name = {s.name: s for s in otel_exporter.get_finished_spans()}
    server_span = spans_by_name["http_server_request"]
    child_span = spans_by_name["db_query"]

    assert format(server_span.context.trace_id, "032x") == expected_trace_id
    assert format(server_span.parent.span_id, "016x") == expected_parent_id
    assert server_span.attributes.get("braintrust.parent") == "project_name:w3c-upstream-project"
    assert child_span.attributes.get("braintrust.parent") == "project_name:w3c-upstream-project"


def test_explicit_parent_context_overrides_ambient_context_and_supports_detached_root(otel_fixture):
    """Explicit context= takes precedence over unrelated ambient BT/baggage state, and empty Context() isolates."""
    from braintrust.otel import add_parent_to_baggage
    from braintrust.test_helpers import init_test_exp
    from opentelemetry import context as otel_context
    from opentelemetry.propagate import extract

    tracer = otel_fixture.tracer
    otel_exporter = otel_fixture.exporter
    memory_logger = otel_fixture.memory_logger

    remote_logger = init_test_logger("remote-caller")
    ambient_logger = init_test_logger("ambient-local")
    object_exp = init_test_exp("exp-object-route", "exp-project")

    with remote_logger.start_span(name="remote_span") as remote_span:
        inbound_headers = remote_span.inject({})

    baggage_token = add_parent_to_baggage("project_name:ambient-baggage")
    try:
        with ambient_logger.start_span(name="ambient_bt_span"):
            remote_ctx = extract(inbound_headers)
            object_ctx = context_from_span_export(object_exp.export())

            with tracer.start_as_current_span("handled_remote", context=remote_ctx):
                with tracer.start_as_current_span("handled_remote_child"):
                    pass

            with tracer.start_as_current_span("handled_object_export", context=object_ctx) as obj_span:
                assert obj_span.parent is None

            with tracer.start_as_current_span("isolated_root", context=otel_context.Context()):
                pass

            with tracer.start_as_current_span(
                "explicit_attr_span",
                attributes={"braintrust.parent": "experiment_id:explicit-override"},
            ):
                pass
    finally:
        otel_context.detach(baggage_token)

    memory_logger.pop()
    got = {s.name: s.attributes.get("braintrust.parent") for s in otel_exporter.get_finished_spans()}
    assert got == {
        "handled_remote": "project_name:remote-caller",
        "handled_remote_child": "project_name:remote-caller",
        "handled_object_export": f"experiment_id:{object_exp.id}",
        "isolated_root": None,
        "explicit_attr_span": "experiment_id:explicit-override",
    }


def test_nested_bt_span_inside_otel_span_overrides_parent_for_inner_otel_child(otel_fixture):
    """A nested Braintrust span inside an OTel span updates braintrust.parent for inner OTel children."""
    from opentelemetry.propagate import extract

    tracer = otel_fixture.tracer
    otel_exporter = otel_fixture.exporter
    memory_logger = otel_fixture.memory_logger

    outer_logger = init_test_logger("outer-project")
    inner_logger = init_test_logger("inner-project")

    with outer_logger.start_span(name="outer_bt") as outer_bt:
        headers = outer_bt.inject({})

    with tracer.start_as_current_span("outer_otel", context=extract(headers)):
        with inner_logger.start_span(name="inner_bt"):
            with tracer.start_as_current_span("inner_otel"):
                pass

    memory_logger.pop()
    got = {s.name: s.attributes.get("braintrust.parent") for s in otel_exporter.get_finished_spans()}
    assert got == {
        "outer_otel": "project_name:outer-project",
        "inner_otel": "project_name:inner-project",
    }
