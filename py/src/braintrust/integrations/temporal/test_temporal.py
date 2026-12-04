"""Unit tests for Braintrust Temporal interceptor."""

import asyncio
import concurrent.futures
import dataclasses
import os
import threading
import uuid
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, cast

import pytest
import pytest_asyncio
from braintrust.integrations.test_utils import verify_autoinstrument_script


pytest.importorskip("temporalio")

import braintrust
import temporalio.activity
import temporalio.api.common.v1
import temporalio.converter
import temporalio.exceptions
import temporalio.testing
import temporalio.worker
import temporalio.workflow
from braintrust.integrations.temporal import BraintrustInterceptor, BraintrustPlugin
from braintrust.integrations.temporal.plugin import _workflow_span_context, _workflow_span_ids
from braintrust.span_identifier_v3 import SpanComponentsV3, SpanObjectTypeV3
from braintrust.span_identifier_v4 import SpanComponentsV4
from braintrust.test_helpers import init_test_logger, preserve_env_vars
from temporalio.client import Client, WorkflowFailureError
from temporalio.common import RetryPolicy
from temporalio.worker import Worker


@dataclass
class WorkflowInfoForTest:
    namespace: str
    workflow_type: str
    workflow_id: str
    run_id: str


class TestHeaderSerialization:
    """Unit tests for header serialization/deserialization."""

    def test_span_context_header_roundtrip(self):
        interceptor = BraintrustInterceptor()

        # An empty span context adds no header, and a missing header reads back as None.
        empty_headers: dict[str, temporalio.api.common.v1.Payload] = {}
        assert interceptor._span_context_to_headers({}, empty_headers) == {}
        assert interceptor._span_context_from_headers(empty_headers) is None

        original_context = {
            "trace_id": "test-trace-id",
            "span_id": "test-span-id",
            "root_span_id": "test-root-span-id",
        }
        existing_payload = interceptor.payload_converter.to_payloads(["existing_value"])[0]

        headers = interceptor._span_context_to_headers(original_context, {"existing_header": existing_payload})

        # Existing headers are preserved alongside the Braintrust span header.
        assert set(headers) == {"existing_header", "_braintrust-span"}
        assert headers["existing_header"] == existing_payload
        assert interceptor._span_context_from_headers(headers) == original_context


class TestWorkflowSpanContext:
    def test_workflow_span_context_preserves_legacy_parent_encoding(self):
        parent_components = SpanComponentsV3(
            object_type=SpanObjectTypeV3.PROJECT_LOGS,
            object_id=str(uuid.uuid4()),
            row_id=str(uuid.uuid4()),
            span_id=str(uuid.uuid4()),
            root_span_id=str(uuid.uuid4()),
        )
        parent = parent_components.to_str()
        info = WorkflowInfoForTest(
            namespace="default",
            workflow_type="ReplayAfterSignalWorkflow",
            workflow_id="workflow-id",
            run_id="run-id",
        )

        with preserve_env_vars("BRAINTRUST_LEGACY_IDS"):
            os.environ.pop("BRAINTRUST_LEGACY_IDS", None)
            ids = _workflow_span_ids(cast(temporalio.workflow.Info, info), parent)
            context = _workflow_span_context(parent, ids)

        assert SpanComponentsV4.get_version(context) == 3
        parsed = SpanComponentsV3.from_str(context)
        assert parsed.row_id == ids["row_id"]
        assert parsed.span_id == ids["span_id"]
        assert parsed.root_span_id == parent_components.root_span_id

    def test_workflow_span_context_uses_stable_root_for_object_parent(self):
        parent = SpanComponentsV4(
            object_type=SpanObjectTypeV3.PROJECT_LOGS,
            object_id=str(uuid.uuid4()),
        ).to_str()
        info = WorkflowInfoForTest(
            namespace="default",
            workflow_type="ReplayAfterSignalWorkflow",
            workflow_id="workflow-id",
            run_id="run-id",
        )

        ids = _workflow_span_ids(cast(temporalio.workflow.Info, info), parent)
        context = _workflow_span_context(parent, ids)

        assert SpanComponentsV4.get_version(context) == 4
        parsed = SpanComponentsV4.from_str(context)
        assert parsed.row_id == ids["row_id"]
        assert parsed.span_id == ids["span_id"]
        assert parsed.root_span_id == ids["root_span_id"]


# Integration Test Infrastructure


@dataclass
class TaskInput:
    """Input for test activities and workflows."""

    value: int


# Test Workflows and Activities


@temporalio.activity.defn
async def simple_activity(input: TaskInput) -> int:
    """Simple test activity."""
    await asyncio.sleep(0.1)
    return input.value + 10


@temporalio.activity.defn
async def failing_activity(input: TaskInput) -> int:
    """Activity that fails on first attempt."""
    info = temporalio.activity.info()
    attempt = info.attempt

    if attempt == 1:
        raise ValueError("Simulated failure on first attempt")

    return input.value + 20


@temporalio.activity.defn
async def simple_local_activity(input: TaskInput) -> int:
    """Simple local activity."""
    return input.value + 5


@temporalio.workflow.defn
class WorkflowWithRetry:
    """Workflow that executes an activity with retries."""

    @temporalio.workflow.run
    async def run(self, input: TaskInput) -> int:
        result = await temporalio.workflow.execute_activity(
            failing_activity,
            input,
            start_to_close_timeout=timedelta(seconds=10),
            retry_policy=RetryPolicy(
                maximum_attempts=3,
                initial_interval=timedelta(seconds=1),
            ),
        )

        return result


@temporalio.workflow.defn
class WorkflowWithLocalActivity:
    """Workflow that executes a local activity."""

    @temporalio.workflow.run
    async def run(self, input: TaskInput) -> int:
        result = await temporalio.workflow.execute_local_activity(
            simple_local_activity,
            input,
            start_to_close_timeout=timedelta(seconds=5),
        )

        return result


@temporalio.workflow.defn
class WorkflowWithOtelSpan:
    @temporalio.workflow.run
    async def run(self, input: TaskInput) -> int:
        assert not temporalio.workflow.unsafe.is_sandbox_unrestricted()
        with temporalio.workflow.unsafe.imports_passed_through():
            from opentelemetry import baggage, trace

        with trace.get_tracer(__name__).start_as_current_span("otel_workflow_work") as span:
            span.set_attribute("braintrust.parent", baggage.get_baggage("braintrust.parent") or "")
        return input.value + 5


@temporalio.workflow.defn
class ChildWorkflow:
    """Child workflow for testing child workflow tracing."""

    @temporalio.workflow.run
    async def run(self, input: TaskInput) -> int:
        result = await temporalio.workflow.execute_activity(
            simple_activity,
            input,
            start_to_close_timeout=timedelta(seconds=10),
        )

        return result


@temporalio.workflow.defn
class DelegatingParentWorkflow:
    """Parent workflow that starts a child workflow and an activity inside an in-workflow span.

    Mirrors Pydantic AI's TemporalAgent, where a tool such as ``delegate_task`` runs in
    workflow code and starts a subagent child workflow.
    """

    @temporalio.workflow.run
    async def run(self, input: TaskInput) -> int:
        with braintrust.start_span(name="delegate_task", type="tool"):
            child_result = await temporalio.workflow.execute_child_workflow(
                ChildWorkflow.run,
                input,
                id=f"child-{temporalio.workflow.info().workflow_id}",
            )
            return await temporalio.workflow.execute_activity(
                simple_activity,
                TaskInput(value=child_result),
                start_to_close_timeout=timedelta(seconds=10),
            )


@temporalio.workflow.defn
class ReplayAfterSignalWorkflow:
    """Workflow that schedules an activity after a later workflow task."""

    def __init__(self) -> None:
        self._continue = False
        self._state = "starting"

    @temporalio.workflow.run
    async def run(self, input: TaskInput) -> int:
        first_result = await temporalio.workflow.execute_activity(
            simple_activity,
            input,
            start_to_close_timeout=timedelta(seconds=10),
        )
        self._state = "waiting"
        await temporalio.workflow.wait_condition(lambda: self._continue)
        self._state = "continued"
        return await temporalio.workflow.execute_activity(
            simple_activity,
            TaskInput(value=first_result),
            start_to_close_timeout=timedelta(seconds=10),
        )

    @temporalio.workflow.signal
    def continue_workflow(self) -> None:
        self._continue = True

    @temporalio.workflow.query
    def state(self) -> str:
        return self._state


@temporalio.workflow.defn
class InWorkflowSpanReplayWorkflow:
    """Opens in-workflow spans across workflow tasks, like a Pydantic AI agent_run span."""

    def __init__(self) -> None:
        self._continue = False
        self._state = "starting"

    @temporalio.workflow.run
    async def run(self, input: TaskInput) -> int:
        with braintrust.start_span(name="agent_run", type="task"):
            with braintrust.start_span(name="first_tool", type="tool"):
                first = await temporalio.workflow.execute_activity(
                    simple_activity, input, start_to_close_timeout=timedelta(seconds=10)
                )
            self._state = "waiting"
            await temporalio.workflow.wait_condition(lambda: self._continue)
            with braintrust.start_span(name="second_tool", type="tool"):
                return await temporalio.workflow.execute_activity(
                    simple_activity, TaskInput(value=first), start_to_close_timeout=timedelta(seconds=10)
                )

    @temporalio.workflow.signal
    def continue_workflow(self) -> None:
        self._continue = True

    @temporalio.workflow.query
    def state(self) -> str:
        return self._state


@temporalio.activity.defn
async def waiting_activity() -> None:
    with braintrust.start_span(name="activity_work"):
        while True:
            temporalio.activity.heartbeat()
            await asyncio.sleep(0.1)


@temporalio.workflow.defn
class CancellationWorkflow:
    @temporalio.workflow.run
    async def run(self, mode: str) -> None:
        if mode == "temporal":
            raise temporalio.exceptions.CancelledError("Chat stopped")
        if mode == "failure":
            raise temporalio.exceptions.ApplicationError("Cancellation failed", non_retryable=True)
        if mode == "activity":
            await temporalio.workflow.execute_activity(
                waiting_activity,
                start_to_close_timeout=timedelta(minutes=5),
                heartbeat_timeout=timedelta(seconds=5),
                cancellation_type=temporalio.workflow.ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
            )
        elif mode == "child":
            await temporalio.workflow.execute_child_workflow(
                CancellationWorkflow.run,
                "timer",
                id=f"child-{temporalio.workflow.info().workflow_id}",
                cancellation_type=temporalio.workflow.ChildWorkflowCancellationType.WAIT_CANCELLATION_COMPLETED,
            )
        else:
            await temporalio.workflow.wait_condition(lambda: False)

    @temporalio.workflow.query
    def state(self) -> str:
        return "waiting"


@temporalio.activity.defn
async def traced_activity(iteration: int) -> None:
    with braintrust.start_span(name="activity_work", input=iteration):
        pass


@temporalio.workflow.defn(name="continue-workflow")
class ContinueAsNewWorkflow:
    @temporalio.workflow.run
    async def run(self, iteration: int) -> int:
        start_activity = (
            temporalio.workflow.execute_local_activity if iteration == 0 else temporalio.workflow.execute_activity
        )
        await start_activity(traced_activity, iteration, start_to_close_timeout=timedelta(seconds=10))
        if iteration < 2:
            # Cover both workflow-level parenting and a nested span in the same chain.
            with braintrust.start_span(name="continue") if iteration == 1 else nullcontext():
                temporalio.workflow.continue_as_new(iteration + 1)
        return iteration


class TestAutoInstrumentation:
    """Tests for Temporal auto-instrumentation helpers."""

    def test_auto_instrument_temporal_subprocess(self):
        verify_autoinstrument_script("test_auto_temporal.py")

    def test_contrib_temporal_compat_import_deprecated(self):
        with pytest.warns(DeprecationWarning, match="braintrust.contrib.temporal is deprecated"):
            import importlib
            import sys

            sys.modules.pop("braintrust.contrib.temporal", None)
            compat = importlib.import_module("braintrust.contrib.temporal")

        assert compat.BraintrustPlugin is BraintrustPlugin


# Integration Tests


class _NewThreadPerTaskExecutor(concurrent.futures.ThreadPoolExecutor):
    """Runs every workflow activation on a new thread.

    A shared worker pool can hand each activation of a workflow to a different thread; this makes
    that happen every time, so thread-local state cannot be relied on between activations.
    """

    def submit(self, fn, /, *args, **kwargs):
        future: concurrent.futures.Future = concurrent.futures.Future()

        def run() -> None:
            if not future.set_running_or_notify_cancel():
                return
            try:
                future.set_result(fn(*args, **kwargs))
            except BaseException as e:
                future.set_exception(e)

        threading.Thread(target=run, daemon=True).start()
        return future


@pytest_asyncio.fixture(scope="function")
async def temporal_env():
    """Create a Temporal test environment.

    If ``BRAINTRUST_TEMPORAL_TEST_SERVER_DIR`` is set, point the SDK's binary
    download cache at that directory and pin a long TTL so existing binaries
    are reused. CI sets this so a cached directory restored from the GitHub
    Actions cache shortcuts the download to temporal.download (which rate
    limits CI runners). When the var is unset (the local default), the SDK
    falls back to its built-in temp-dir download behavior.
    """
    kwargs: dict[str, Any] = {}
    cache_dir = os.environ.get("BRAINTRUST_TEMPORAL_TEST_SERVER_DIR")
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        kwargs["download_dest_dir"] = cache_dir
        kwargs["test_server_download_ttl"] = timedelta(days=365)
    async with await temporalio.testing.WorkflowEnvironment.start_time_skipping(**kwargs) as env:
        yield env


@pytest.fixture
def memory_logger():
    """Set up memory logger to capture spans for testing."""
    init_test_logger("temporal-test")
    with braintrust.logger._internal_with_memory_background_logger() as bgl:
        yield bgl


def _spans_named(spans: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    return [span for span in spans if span.get("span_attributes", {}).get("name") == name]


async def _wait_for_workflow_state(handle: Any, expected: str) -> None:
    for _ in range(50):
        if await handle.query("state") == expected:
            return
        await asyncio.sleep(0.1)
    raise AssertionError(f"Workflow did not reach state {expected!r}")


class TestBraintrustPluginIntegration:
    """Integration tests for BraintrustPlugin with real Temporal workflows."""

    @pytest.mark.parametrize(
        "workflow,parent",
        [
            pytest.param(WorkflowWithLocalActivity, "workflow", id="activity-workflow-parent"),
            pytest.param(WorkflowWithLocalActivity, "caller", id="activity-caller-parent"),
            pytest.param(WorkflowWithLocalActivity, "project", id="activity-project-routing"),
            pytest.param(WorkflowWithOtelSpan, "caller", id="workflow-caller-parent"),
            pytest.param(WorkflowWithOtelSpan, "project", id="workflow-project-routing"),
        ],
    )
    @pytest.mark.asyncio
    async def test_otel_spans_without_temporal_wrappers(
        self, temporal_env, memory_logger, monkeypatch, workflow, parent
    ):
        pytest.importorskip("opentelemetry.sdk.trace")
        from opentelemetry import baggage, trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        monkeypatch.setenv("BRAINTRUST_OTEL_COMPAT", "true")
        braintrust.logger._state._reset_context_manager()
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        monkeypatch.setattr(trace, "_TRACER_PROVIDER", provider)
        tracer = provider.get_tracer(__name__)

        @temporalio.activity.defn(name="simple_local_activity")
        async def traced_local_activity(input: TaskInput) -> int:
            with tracer.start_as_current_span("otel_activity_work") as span:
                span.set_attribute("braintrust.parent", baggage.get_baggage("braintrust.parent") or "")
            return input.value + 5

        caller = Client(
            temporal_env.client.service_client,
            namespace=temporal_env.client.namespace,
            plugins=[BraintrustPlugin(logger=memory_logger)],
        )
        task_queue = f"test-queue-otel-{uuid.uuid4()}"
        try:
            async with Worker(
                temporal_env.client,
                task_queue=task_queue,
                workflows=[workflow],
                activities=[traced_local_activity],
                plugins=[
                    BraintrustPlugin(
                        logger=memory_logger,
                        activity_spans=False,
                        span_free_workflows=[workflow] if parent != "workflow" else (),
                    )
                ],
            ):
                with braintrust.start_span(name="caller") if parent == "caller" else nullcontext():
                    assert (
                        await asyncio.wait_for(
                            caller.execute_workflow(
                                workflow.run,
                                TaskInput(value=100),
                                id=f"test-otel-workflow-{uuid.uuid4()}",
                                task_queue=task_queue,
                            ),
                            timeout=10,
                        )
                        == 105
                    )

            spans = memory_logger.pop()
            (otel_span,) = exporter.get_finished_spans()
            assert otel_span.context is not None
            if parent == "project":
                assert not spans
                assert otel_span.parent is None
            else:
                (parent_span,) = spans
                assert otel_span.parent is not None
                assert otel_span.parent.is_remote
                assert otel_span.parent.span_id == int(parent_span["span_id"], 16)
                assert otel_span.context.trace_id == int(parent_span["root_span_id"], 16)
            assert otel_span.attributes is not None
            assert otel_span.attributes["braintrust.parent"] in {
                "project_name:temporal-test",
                "project_id:temporal-test",
            }
        finally:
            provider.shutdown()
            monkeypatch.delenv("BRAINTRUST_OTEL_COMPAT")
            braintrust.logger._state._reset_context_manager()

    @pytest.mark.parametrize(
        "mode,activity_spans",
        [
            pytest.param("temporal", True, id="temporal"),
            pytest.param("activity", True, id="activity"),
            pytest.param("activity", False, id="activity-no-wrapper"),
            pytest.param("child", True, id="child"),
            pytest.param("failure", True, id="failure"),
        ],
    )
    @pytest.mark.asyncio
    async def test_workflow_cancellation_metadata(self, temporal_env, memory_logger, mode, activity_spans):
        task_queue = f"test-queue-{uuid.uuid4()}"
        worker = Worker(
            temporal_env.client,
            task_queue=task_queue,
            workflows=[CancellationWorkflow],
            activities=[waiting_activity],
            plugins=[BraintrustPlugin(logger=memory_logger, activity_spans=activity_spans)],
        )
        with nullcontext() if activity_spans else braintrust.start_span(name="worker-startup"):
            async with worker:
                handle = await temporal_env.client.start_workflow(
                    CancellationWorkflow.run,
                    mode,
                    id=f"test-workflow-{uuid.uuid4()}",
                    task_queue=task_queue,
                )
                if mode not in {"temporal", "failure"}:
                    await _wait_for_workflow_state(handle, "waiting")
                    await handle.cancel()
                with pytest.raises(WorkflowFailureError) as exc:
                    await handle.result()
                if mode == "failure":
                    assert isinstance(exc.value.cause, temporalio.exceptions.ApplicationError)
                else:
                    assert isinstance(exc.value.cause, temporalio.exceptions.CancelledError)

        spans = memory_logger.pop()
        workflow_name = "temporal.workflow.CancellationWorkflow"
        activity_name = "temporal.activity.waiting_activity"
        temporal_spans = [span for span in spans if span["span_attributes"]["name"].startswith("temporal.")]
        expected_span_counts = {workflow_name: 2 if mode == "child" else 1}
        if mode == "activity" and activity_spans:
            expected_span_counts[activity_name] = 1
        assert Counter(span["span_attributes"]["name"] for span in temporal_spans) == expected_span_counts
        if mode == "activity":
            (activity_work,) = _spans_named(spans, "activity_work")
            (parent,) = _spans_named(spans, activity_name if activity_spans else workflow_name)
            assert activity_work["span_parents"] == [parent["span_id"]]
            assert activity_work["metadata"]["cancelled"] is True
            assert "error" not in activity_work
            assert "end" in activity_work["metrics"]
        for span in temporal_spans:
            assert span["context"]["span_origin"]["instrumentation"]["name"] == "temporal-auto"
            assert "end" in span["metrics"]
            if mode == "failure":
                assert "Cancellation failed" in span["error"]
                assert "temporal.cancelled" not in span["metadata"]
            else:
                assert span["metadata"]["temporal.cancelled"] is True
                assert not span.get("error")

    @pytest.mark.parametrize(
        "with_client_parent,span_free",
        [
            pytest.param(False, False, id="without-parent"),
            pytest.param(True, False, id="with-parent"),
            pytest.param(True, True, id="span-free"),
        ],
    )
    @pytest.mark.parametrize("max_cached_workflows", [1000, 0], ids=["cached", "replay"])
    @pytest.mark.asyncio
    async def test_continue_as_new_preserves_trace_context(
        self, temporal_env, memory_logger, with_client_parent, span_free, max_cached_workflows
    ):
        client = temporal_env.client
        if with_client_parent:
            client = await Client.connect(
                client.service_client.config.target_host,
                namespace=client.namespace,
                plugins=[BraintrustPlugin(logger=memory_logger)],
            )
        task_queue = f"test-queue-continue-{uuid.uuid4()}"
        async with Worker(
            temporal_env.client,
            task_queue=task_queue,
            workflows=[ContinueAsNewWorkflow],
            activities=[traced_activity],
            max_cached_workflows=max_cached_workflows,
            plugins=[
                BraintrustPlugin(
                    logger=memory_logger, activity_spans=False, span_free_workflows=[ContinueAsNewWorkflow]
                )
                if span_free
                else BraintrustPlugin(logger=memory_logger)
            ],
        ):
            caller_span = (
                braintrust.start_span(name="client-continue", set_current=False)
                if with_client_parent
                else nullcontext()
            )
            with caller_span as caller, braintrust.logger.parent_context(caller.export() if caller else None):
                assert (
                    await client.execute_workflow(
                        ContinueAsNewWorkflow.run,
                        0,
                        id=f"test-workflow-{uuid.uuid4()}",
                        task_queue=task_queue,
                    )
                    == 2
                )

        braintrust.flush()
        spans = memory_logger.pop()
        workflows = sorted(
            _spans_named(spans, "temporal.workflow.continue-workflow"), key=lambda span: span["metrics"]["start"]
        )
        (continuation_span,) = _spans_named(spans, "continue")
        activities = _spans_named(spans, "temporal.activity.traced_activity")
        activity_work = sorted(_spans_named(spans, "activity_work"), key=lambda span: span["input"])
        assert [span["input"] for span in activity_work] == [0, 1, 2]
        assert len({span["root_span_id"] for span in spans}) == 1
        if span_free:
            (client_span,) = _spans_named(spans, "client-continue")
            assert not workflows
            assert not activities
            assert continuation_span["span_parents"] == [client_span["span_id"]]
            assert [span["span_parents"] for span in activity_work] == [
                [client_span["span_id"]],
                [client_span["span_id"]],
                [continuation_span["span_id"]],
            ]
            return

        assert len(workflows) == 3
        assert len({span["metadata"]["temporal.run_id"] for span in workflows}) == 3
        assert len({span["span_id"] for span in workflows}) == 3
        for span in workflows:
            assert not span.get("error"), span
        first, second, third = workflows
        assert second["span_parents"] == [first["span_id"]]
        assert continuation_span["span_parents"] == [second["span_id"]]
        assert third["span_parents"] == [continuation_span["span_id"]]
        assert len(activities) == 3
        assert {span["span_parents"][0] for span in activities} == {span["span_id"] for span in workflows}
        assert {span["span_parents"][0] for span in activity_work} == {span["span_id"] for span in activities}
        if with_client_parent:
            (client_span,) = _spans_named(spans, "client-continue")
            assert workflows[0]["span_parents"] == [client_span["span_id"]]

    @pytest.mark.parametrize("with_client_parent", [False, True])
    @pytest.mark.asyncio
    async def test_plugin_activity_after_replay_stays_under_workflow_span(
        self, temporal_env, memory_logger, with_client_parent
    ):
        task_queue = f"test-queue-replay-{with_client_parent}-{uuid.uuid4()}"
        workflow_id = f"test-workflow-replay-{with_client_parent}-{uuid.uuid4()}"
        workflow_client = temporal_env.client
        if with_client_parent:
            workflow_client = await Client.connect(
                temporal_env.client.service_client.config.target_host,
                namespace=temporal_env.client.namespace,
                plugins=[BraintrustPlugin(logger=memory_logger)],
            )

        async with Worker(
            temporal_env.client,
            task_queue=task_queue,
            workflows=[ReplayAfterSignalWorkflow],
            activities=[simple_activity],
            max_cached_workflows=0,
            plugins=[BraintrustPlugin(logger=memory_logger)],
        ):
            if with_client_parent:
                with braintrust.start_span(name="test.client_replay_operation", type="task"):
                    handle = await workflow_client.start_workflow(
                        ReplayAfterSignalWorkflow.run,
                        TaskInput(value=10),
                        id=workflow_id,
                        task_queue=task_queue,
                    )
            else:
                handle = await workflow_client.start_workflow(
                    ReplayAfterSignalWorkflow.run,
                    TaskInput(value=10),
                    id=workflow_id,
                    task_queue=task_queue,
                )
            await _wait_for_workflow_state(handle, "waiting")
            await handle.signal(ReplayAfterSignalWorkflow.continue_workflow)
            assert await handle.result() == 30

        braintrust.flush()
        spans = memory_logger.pop()
        workflow_spans = _spans_named(spans, "temporal.workflow.ReplayAfterSignalWorkflow")
        activity_spans = _spans_named(spans, "temporal.activity.simple_activity")

        assert len(workflow_spans) == 1
        assert len(activity_spans) == 2
        workflow_span = workflow_spans[0]
        assert "temporal.cancelled" not in workflow_span["metadata"]
        assert not workflow_span.get("error")
        # Evicting the workflow between tasks unwinds its coroutine; the span must still end when the
        # workflow really finishes, not when it was first evicted.
        assert workflow_span["metrics"]["end"] >= max(span["metrics"]["start"] for span in activity_spans)
        assert workflow_span["context"]["span_origin"]["instrumentation"]["name"] == "temporal-auto"
        assert all(
            span["context"]["span_origin"]["instrumentation"]["name"] == "temporal-auto" for span in activity_spans
        )
        assert all(workflow_span["span_id"] in span.get("span_parents", []) for span in activity_spans)
        assert all(workflow_span["root_span_id"] == span["root_span_id"] for span in activity_spans)
        if with_client_parent:
            client_spans = _spans_named(spans, "test.client_replay_operation")
            assert len(client_spans) == 1
            assert workflow_span["root_span_id"] == client_spans[0]["root_span_id"]

    @pytest.mark.parametrize(
        "workflow,input_value,expected_result,expected_span_counts,expected_activity_errors,expected_activity_attempts",
        [
            # failing_activity fails its first attempt, so the retry yields a second activity span.
            pytest.param(
                WorkflowWithRetry,
                30,
                50,
                {"temporal.workflow.WorkflowWithRetry": 1, "temporal.activity.failing_activity": 2},
                [True, False],
                [1, 2],
                id="activity_retry",
            ),
            # Local activities execute in the worker process and are traced like regular activities.
            pytest.param(
                WorkflowWithLocalActivity,
                100,
                105,
                {"temporal.workflow.WorkflowWithLocalActivity": 1, "temporal.activity.simple_local_activity": 1},
                [False],
                [1],
                id="local_activity",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_plugin_workflow_tracing(
        self,
        temporal_env,
        memory_logger,
        workflow,
        input_value,
        expected_result,
        expected_span_counts,
        expected_activity_errors,
        expected_activity_attempts,
    ):
        task_queue = f"test-queue-{uuid.uuid4()}"
        async with Worker(
            temporal_env.client,
            task_queue=task_queue,
            workflows=[WorkflowWithRetry, WorkflowWithLocalActivity],
            activities=[failing_activity, simple_local_activity],
            plugins=[BraintrustPlugin(logger=memory_logger)],
        ):
            result = await temporal_env.client.execute_workflow(
                workflow.run,
                TaskInput(value=input_value),
                id=f"test-workflow-{uuid.uuid4()}",
                task_queue=task_queue,
            )
        assert result == expected_result

        spans = memory_logger.pop()
        assert Counter(span["span_attributes"]["name"] for span in spans) == expected_span_counts

        activity_spans = sorted(
            (span for span in spans if span["span_attributes"]["name"].startswith("temporal.activity.")),
            key=lambda span: span["metrics"]["start"],
        )
        assert [bool(span.get("error")) for span in activity_spans] == expected_activity_errors
        assert [span["metadata"]["temporal.activity_attempt"] for span in activity_spans] == expected_activity_attempts
        if any(expected_activity_errors):
            assert "Simulated failure on first attempt" in activity_spans[0]["error"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "new_thread_per_task,skip_parent_span",
        [
            pytest.param(False, False, id="shared_pool"),
            pytest.param(True, False, id="new_thread_per_task"),
            pytest.param(True, True, id="span_free_parent"),
        ],
    )
    async def test_child_workflow_and_activity_nest_under_in_workflow_span(
        self, temporal_env, memory_logger, new_thread_per_task, skip_parent_span
    ):
        task_queue = f"test-queue-delegate-{uuid.uuid4()}"
        executor = _NewThreadPerTaskExecutor() if new_thread_per_task else None
        async with Worker(
            temporal_env.client,
            task_queue=task_queue,
            workflows=[DelegatingParentWorkflow, ChildWorkflow],
            activities=[simple_activity],
            workflow_task_executor=executor,
            plugins=[
                BraintrustPlugin(
                    logger=memory_logger, span_free_workflows=[DelegatingParentWorkflow] if skip_parent_span else ()
                )
            ],
        ):
            result = await temporal_env.client.execute_workflow(
                DelegatingParentWorkflow.run,
                TaskInput(value=1),
                id=f"test-workflow-{uuid.uuid4()}",
                task_queue=task_queue,
            )
        assert result == 21

        braintrust.flush()
        spans = memory_logger.pop()
        # Every row of every span reaches the plugin's logger, whichever thread ran the activation.
        assert all("span_attributes" in span for span in spans)
        assert all(span["metrics"].get("end") is not None for span in spans)
        expected_spans = {
            "delegate_task": 1,
            "temporal.workflow.ChildWorkflow": 1,
            "temporal.activity.simple_activity": 2,
        }
        if not skip_parent_span:
            expected_spans["temporal.workflow.DelegatingParentWorkflow"] = 1
        assert Counter(span["span_attributes"]["name"] for span in spans) == expected_spans
        (tool,) = _spans_named(spans, "delegate_task")
        (child_wf,) = _spans_named(spans, "temporal.workflow.ChildWorkflow")
        activities = _spans_named(spans, "temporal.activity.simple_activity")
        assert all(not span.get("error") for span in activities)
        assert all(span["metadata"]["temporal.activity_attempt"] == 1 for span in activities)

        if skip_parent_span:
            assert not tool.get("span_parents")
        else:
            (parent_wf,) = _spans_named(spans, "temporal.workflow.DelegatingParentWorkflow")
            assert tool["span_parents"] == [parent_wf["span_id"]]
        assert child_wf["span_parents"] == [tool["span_id"]]
        parent_activity = next(
            a
            for a in activities
            if a["metadata"]["temporal.workflow_id"] != child_wf["metadata"]["temporal.workflow_id"]
        )
        assert parent_activity["span_parents"] == [tool["span_id"]]
        (child_activity,) = [span for span in activities if span is not parent_activity]
        assert child_activity["span_parents"] == [child_wf["span_id"]]

    @pytest.mark.asyncio
    async def test_in_workflow_spans_are_not_duplicated_on_replay(self, temporal_env, memory_logger):
        task_queue = f"test-queue-span-replay-{uuid.uuid4()}"
        async with Worker(
            temporal_env.client,
            task_queue=task_queue,
            workflows=[InWorkflowSpanReplayWorkflow],
            activities=[simple_activity],
            max_cached_workflows=0,
            plugins=[BraintrustPlugin(logger=memory_logger)],
        ):
            handle = await temporal_env.client.start_workflow(
                InWorkflowSpanReplayWorkflow.run,
                TaskInput(value=10),
                id=f"test-workflow-{uuid.uuid4()}",
                task_queue=task_queue,
            )
            await _wait_for_workflow_state(handle, "waiting")
            await handle.signal(InWorkflowSpanReplayWorkflow.continue_workflow)
            assert await handle.result() == 30

        braintrust.flush()
        spans = memory_logger.pop()
        (workflow_span,) = _spans_named(spans, "temporal.workflow.InWorkflowSpanReplayWorkflow")
        (agent_run,) = _spans_named(spans, "agent_run")
        (first_tool,) = _spans_named(spans, "first_tool")
        (second_tool,) = _spans_named(spans, "second_tool")
        # Spans still open across a replay must end when the workflow really finishes.
        assert workflow_span["metrics"]["end"] >= second_tool["metrics"]["start"]
        assert agent_run["metrics"]["end"] >= second_tool["metrics"]["start"]
        assert agent_run["span_parents"] == [workflow_span["span_id"]]
        assert first_tool["span_parents"] == [agent_run["span_id"]]
        assert second_tool["span_parents"] == [agent_run["span_id"]]
        activities = _spans_named(spans, "temporal.activity.simple_activity")
        assert sorted(a["span_parents"][0] for a in activities) == sorted(
            [first_tool["span_id"], second_tool["span_id"]]
        )

    @pytest.mark.asyncio
    async def test_plugin_workflow_span_records_original_execution_run_id(self, temporal_env, memory_logger):
        task_queue = f"test-queue-original-run-{uuid.uuid4()}"
        async with Worker(
            temporal_env.client,
            task_queue=task_queue,
            workflows=[WorkflowWithLocalActivity],
            activities=[simple_local_activity],
            plugins=[BraintrustPlugin(logger=memory_logger)],
        ):
            handle = await temporal_env.client.start_workflow(
                WorkflowWithLocalActivity.run,
                TaskInput(value=100),
                id=f"test-workflow-original-run-{uuid.uuid4()}",
                task_queue=task_queue,
            )
            assert await handle.result() == 105

        spans = memory_logger.pop()
        workflow_spans = _spans_named(spans, "temporal.workflow.WorkflowWithLocalActivity")
        assert len(workflow_spans) == 1
        metadata = workflow_spans[0]["metadata"]
        assert metadata["temporal.run_id"] == handle.first_execution_run_id

        # temporalio 1.34.0 added Info.original_execution_run_id, which survives workflow resets
        # (run_id changes on reset). Older pins don't have it, so the key is omitted there.
        if "original_execution_run_id" in {field.name for field in dataclasses.fields(temporalio.workflow.Info)}:
            assert metadata["temporal.original_execution_run_id"] == handle.first_execution_run_id
        else:
            assert "temporal.original_execution_run_id" not in metadata
