"""Braintrust integration for Temporal workflows and activities.

This module provides Temporal integration that automatically traces workflow executions
and activities in Braintrust. To use this integration, install braintrust with the
temporal extra:

    pip install braintrust[temporal]

Components
----------

There are two main components:

- **BraintrustPlugin**: Use this for both Temporal clients and workers. It's a convenience
  wrapper that automatically configures the interceptor and sandbox settings.

- **BraintrustInterceptor**: The underlying interceptor. You can use this directly if you
  need more control, but ``BraintrustPlugin`` is recommended for most use cases.

Worker Setup
------------

Use ``BraintrustPlugin`` when creating a worker::

    import braintrust
    from braintrust.integrations.temporal import BraintrustPlugin
    from temporalio.client import Client
    from temporalio.worker import Worker

    braintrust.init_logger(project="my-project")

    client = await Client.connect("localhost:7233")

    worker = Worker(
        client,
        task_queue="my-queue",
        workflows=[MyWorkflow],
        activities=[my_activity],
        plugins=[BraintrustPlugin()],
    )

    await worker.run()

Client Setup
------------

Use ``BraintrustPlugin`` when creating a client to propagate span context to workflows::

    import braintrust
    from braintrust.integrations.temporal import BraintrustPlugin
    from temporalio.client import Client

    braintrust.init_logger(project="my-project")

    client = await Client.connect(
        "localhost:7233",
        plugins=[BraintrustPlugin()],
    )

    # Spans created around workflow calls will be linked as parents
    with braintrust.start_span(name="my-operation") as span:
        result = await client.execute_workflow(
            MyWorkflow.run,
            args,
            id="workflow-id",
            task_queue="my-queue",
        )

What Gets Traced
----------------

The integration will automatically:

- Trace workflow executions
- Trace all activity executions
- Trace local activities
- Maintain parent-child relationships between client calls, workflows, and activities
- Handle child workflows
- Preserve trace context across continue-as-new runs
- Respect Temporal replay safety (no duplicate spans during replay)
- Record cancellations as ``metadata["temporal.cancelled"] = True`` instead of errors
"""

import asyncio
import dataclasses
import hashlib
import uuid
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import ExitStack, contextmanager
from typing import Any, NoReturn

import braintrust
import temporalio.activity
import temporalio.api.common.v1
import temporalio.client
import temporalio.converter
import temporalio.exceptions
import temporalio.worker
import temporalio.workflow
from braintrust.context import _isolated_span_context
from braintrust.span_identifier_v3 import SpanComponentsV3
from braintrust.span_identifier_v4 import SpanComponentsV4
from temporalio.plugin import SimplePlugin
from temporalio.worker import WorkflowRunner
from temporalio.worker.workflow_sandbox import SandboxedWorkflowRunner


# Braintrust picks its context implementation on first access by reading
# BRAINTRUST_OTEL_COMPAT from os.environ, which the sandbox blocks. Force
# init at import time so the first access doesn't happen inside the sandbox.
try:
    braintrust.current_span()
except Exception:
    pass

_current_span = braintrust.current_span

_HEADER_KEY = "_braintrust-span"
_SPAN_ID_NAMESPACE = "braintrust.temporal.workflow"
_SPAN_CONTEXT_PATCH_ID = "braintrust-temporal-workflow-span-context-v1"
_SPAN_FREE_WORKFLOW_PATCH_ID = "braintrust-temporal-span-free-workflow-v1"


@contextmanager
def _propagated_parent_context(parent: str | dict | None) -> Iterator[None]:
    state = braintrust.logger._state
    otel_parent = parent if isinstance(parent, str) else None
    with (
        _isolated_span_context(state.context_manager, otel_parent=otel_parent),
        braintrust.logger.parent_context(parent, state=state),
    ):
        yield


class BraintrustInterceptor(temporalio.client.Interceptor, temporalio.worker.Interceptor):
    """Braintrust interceptor for tracing Temporal workflows and activities.

    This interceptor can be used with both Temporal clients and workers to automatically
    trace workflow executions and activity runs. It maintains proper parent-child
    relationships in the trace hierarchy and respects Temporal's replay safety requirements.

    The interceptor:
    - Creates spans for workflow executions (using sandbox_unrestricted)
    - Captures activity execution as spans with metadata
    - Propagates span context from client → workflow → activities
    - Handles both regular activities and local activities
    - Supports child workflows
    - Logs errors from failed activities and workflows
    - Ensures replay safety (no duplicate spans during workflow replay)

    Args:
        logger: Optional Braintrust background logger.
        activity_spans: Emit spans for activity executions, including local activities.
            Set to False to pass the incoming parent context directly to spans in the activity.
        span_free_workflows: Workflow classes decorated with ``@workflow.defn`` or registered
            workflow type names to skip. Spans inside these workflows inherit the incoming parent
            context. The worker setting applies when a workflow run begins and is preserved on replay.
    """

    def __init__(
        self,
        logger: Any | None = None,
        *,
        activity_spans: bool = True,
        span_free_workflows: Collection[type | str] = (),
    ) -> None:
        self.payload_converter = temporalio.converter.PayloadConverter.default
        self._activity_spans = activity_spans
        if isinstance(span_free_workflows, str):
            span_free_workflows = (span_free_workflows,)
        workflow_types = set()
        for workflow in span_free_workflows:
            if isinstance(workflow, str):
                workflow_types.add(workflow)
            else:
                name = temporalio.workflow._Definition.must_from_class(workflow).name
                if name is None:
                    raise ValueError("Use a workflow type name to skip spans for a dynamic workflow")
                workflow_types.add(name)
        self._span_free_workflows = frozenset(workflow_types)
        self._bg_logger = logger
        if logger:
            braintrust.logger._state._override_bg_logger.logger = logger
        self._logger = braintrust.current_logger()

    def _get_logger(self) -> Any | None:
        if self._bg_logger:
            braintrust.logger._state._override_bg_logger.logger = self._bg_logger
        return self._logger

    def intercept_client(self, next: temporalio.client.OutboundInterceptor) -> temporalio.client.OutboundInterceptor:
        return _BraintrustClientOutboundInterceptor(next, self)

    def intercept_activity(
        self, next: temporalio.worker.ActivityInboundInterceptor
    ) -> temporalio.worker.ActivityInboundInterceptor:
        return _BraintrustActivityInboundInterceptor(next, self)

    def workflow_interceptor_class(
        self, input: temporalio.worker.WorkflowInterceptorClassInput
    ) -> type["BraintrustWorkflowInboundInterceptor"] | None:
        input.unsafe_extern_functions["__braintrust_get_logger"] = self._get_logger
        input.unsafe_extern_functions["__braintrust_is_span_free_workflow"] = self._span_free_workflows.__contains__
        return BraintrustWorkflowInboundInterceptor

    def _span_context_to_headers(
        self,
        span_context: Any,
        headers: Mapping[str, temporalio.api.common.v1.Payload],
    ) -> Mapping[str, temporalio.api.common.v1.Payload]:
        if span_context:
            payloads = self.payload_converter.to_payloads([span_context])
            if payloads:
                headers = {
                    **headers,
                    _HEADER_KEY: payloads[0],
                }
        return headers

    def _span_context_from_headers(self, headers: Mapping[str, temporalio.api.common.v1.Payload]) -> Any | None:
        if _HEADER_KEY not in headers:
            return None
        header_payload = headers.get(_HEADER_KEY)
        if not header_payload:
            return None
        payloads = self.payload_converter.from_payloads([header_payload])
        if not payloads:
            return None
        return payloads[0] if payloads[0] else None


class _BraintrustClientOutboundInterceptor(temporalio.client.OutboundInterceptor):
    """Client interceptor that propagates span context to workflows."""

    def __init__(self, next: temporalio.client.OutboundInterceptor, root: BraintrustInterceptor) -> None:
        super().__init__(next)
        self.root = root

    async def start_workflow(
        self, input: temporalio.client.StartWorkflowInput
    ) -> temporalio.client.WorkflowHandle[Any, Any]:
        span_context = _current_span().export() or braintrust.logger._state.current_parent.get()
        if isinstance(span_context, str):
            input.headers = self.root._span_context_to_headers(span_context, input.headers)
        return await super().start_workflow(input)


class _BraintrustActivityInboundInterceptor(temporalio.worker.ActivityInboundInterceptor):
    """Activity interceptor that creates spans for activity executions."""

    def __init__(
        self,
        next: temporalio.worker.ActivityInboundInterceptor,
        root: BraintrustInterceptor,
    ) -> None:
        super().__init__(next)
        self.root = root

    async def execute_activity(self, input: temporalio.worker.ExecuteActivityInput) -> Any:
        parent_span_context = self.root._span_context_from_headers(input.headers)
        logger = self.root._get_logger()
        if not self.root._activity_spans:
            parent = parent_span_context or (logger.export() if logger else None)
            with _propagated_parent_context(parent):
                return await super().execute_activity(input)

        if not logger:
            return await super().execute_activity(input)

        info = temporalio.activity.info()
        span = logger.start_span(
            internal={"instrumentation": "temporal-auto"},
            name=f"temporal.activity.{info.activity_type}",
            type="task",
            parent=parent_span_context or None,
            metadata={
                "temporal.activity_type": info.activity_type,
                "temporal.activity_id": info.activity_id,
                "temporal.activity_attempt": info.attempt,
                "temporal.workflow_id": info.workflow_id,
                "temporal.workflow_run_id": info.workflow_run_id,
            },
        )
        span.set_current()

        try:
            return await super().execute_activity(input)
        except (Exception, asyncio.CancelledError) as e:
            if temporalio.exceptions.is_cancelled_exception(e):
                span.log(metadata={"temporal.cancelled": True})
            else:
                span.log(error=e)
            raise
        finally:
            span.unset_current()
            span.end()


class BraintrustWorkflowInboundInterceptor(temporalio.worker.WorkflowInboundInterceptor):
    """Workflow interceptor that creates workflow spans and propagates context to activities.

    This interceptor creates a span for the workflow execution using sandbox_unrestricted
    to bypass Temporal's sandbox restrictions. The workflow span is the parent for all
    activities and child workflows executed within it.
    """

    def __init__(self, next: temporalio.worker.WorkflowInboundInterceptor) -> None:
        super().__init__(next)
        self.payload_converter = temporalio.converter.PayloadConverter.default
        self._parent_span_context: Any | None = None
        self._workflow_span: Any | None = None
        self._span_hooks: _WorkflowSpanHooks | None = None
        self._span_hooks_token: Any | None = None

    def init(self, outbound: temporalio.worker.WorkflowOutboundInterceptor) -> None:
        super().init(_BraintrustWorkflowOutboundInterceptor(outbound, self))

    async def execute_workflow(self, input: temporalio.worker.ExecuteWorkflowInput) -> Any:
        parent_span_context = None
        if _HEADER_KEY in input.headers:
            header_payload = input.headers.get(_HEADER_KEY)
            if header_payload:
                payloads = self.payload_converter.from_payloads([header_payload])
                if payloads:
                    parent_span_context = payloads[0]

        self._parent_span_context = parent_span_context

        # sandbox_unrestricted lets us touch logger state that the workflow sandbox would otherwise block.
        span = None
        span_free = False
        with temporalio.workflow.unsafe.sandbox_unrestricted():
            extern = temporalio.workflow.extern_functions()
            get_logger = extern["__braintrust_get_logger"]
            logger = get_logger()

            if logger:
                info = temporalio.workflow.info()
                parent = parent_span_context or None
                replaying = temporalio.workflow.unsafe.is_replaying()
                has_span_context_patch = temporalio.workflow.patched(_SPAN_CONTEXT_PATCH_ID)
                if has_span_context_patch:
                    parent = parent or logger.export()
                    # New runs opt in through worker configuration. Replays use the recorded
                    # decision so restarting a run with different settings preserves its parents.
                    is_span_free_workflow = extern.get("__braintrust_is_span_free_workflow")
                    if replaying or (is_span_free_workflow is not None and is_span_free_workflow(info.workflow_type)):
                        span_free = temporalio.workflow.patched(_SPAN_FREE_WORKFLOW_PATCH_ID)
                    # Spans opened in workflow code (the workflow span, user spans, Pydantic AI
                    # agent/tool spans) get deterministic IDs and are not written while replaying,
                    # so a replay rebuilds the same span tree instead of logging a second copy.
                    self._span_hooks = _WorkflowSpanHooks(
                        _workflow_span_id_base(info),
                        legacy_ids=SpanComponentsV4.get_version(parent) < 4,
                        bind_logger=get_logger,
                    )
                    self._span_hooks_token = braintrust.logger._internal_set_span_hooks(self._span_hooks)

                if span_free:
                    self._parent_span_context = parent
                elif has_span_context_patch or not replaying:
                    # Rebuild the current workflow span on replay so it can be ended later.
                    ids = _workflow_span_ids(info, parent) if has_span_context_patch else None
                    span_ids = {}
                    if ids:
                        span_ids = {
                            "id": ids["row_id"],
                            "span_id": ids["span_id"],
                            "root_span_id": ids["root_span_id"],
                        }
                    span = logger.start_span(
                        internal={"instrumentation": "temporal-auto"},
                        name=f"temporal.workflow.{info.workflow_type}",
                        type="task",
                        parent=parent,
                        metadata=_workflow_span_metadata(info),
                        **span_ids,
                    )
                    span.set_current()
                    self._parent_span_context = _workflow_span_context(parent, ids) if ids else span.export()

        self._workflow_span = span

        try:
            if span_free:
                with ExitStack() as stack:
                    # Attach the context outside sandbox restrictions, then run the workflow in its sandbox.
                    with (
                        temporalio.workflow.unsafe.sandbox_unrestricted(),
                        temporalio.workflow.unsafe.imports_passed_through(),
                    ):
                        stack.enter_context(_propagated_parent_context(self._parent_span_context))
                    return await super().execute_workflow(input)
            return await super().execute_workflow(input)
        except (Exception, asyncio.CancelledError) as e:
            if self._workflow_span:
                with temporalio.workflow.unsafe.sandbox_unrestricted():
                    if temporalio.exceptions.is_cancelled_exception(e):
                        self._workflow_span.log(metadata={"temporal.cancelled": True})
                    else:
                        self._workflow_span.log(error=e)
            raise
        finally:
            with temporalio.workflow.unsafe.sandbox_unrestricted():
                if self._workflow_span:
                    self._workflow_span.unset_current()
                    self._workflow_span.end()
                if self._span_hooks_token is not None:
                    braintrust.logger._internal_reset_span_hooks(self._span_hooks_token)
                    self._span_hooks_token = None


class _BraintrustWorkflowOutboundInterceptor(temporalio.worker.WorkflowOutboundInterceptor):
    """Outbound workflow interceptor that propagates span context to activities."""

    def __init__(
        self,
        next: temporalio.worker.WorkflowOutboundInterceptor,
        root: BraintrustWorkflowInboundInterceptor,
    ) -> None:
        super().__init__(next)
        self.root = root

    def _add_span_context_to_headers(
        self, headers: Mapping[str, temporalio.api.common.v1.Payload]
    ) -> Mapping[str, temporalio.api.common.v1.Payload]:
        # Always propagate context — even during replay — so activities can find their parent.
        # Replay safety is enforced in the activity interceptor, which only spans on real execution.
        parent = self._current_parent_span_context()
        if parent:
            payloads = self.root.payload_converter.to_payloads([parent])
            if payloads:
                return {**headers, _HEADER_KEY: payloads[0]}
        return headers

    def _current_parent_span_context(self) -> Any | None:
        # Prefer a span opened inside workflow code (e.g. a Pydantic AI tool span) so activities
        # and child workflows nest under it. Without span hooks (workflows started before the
        # span-context patch), spans created during replay have fresh IDs, so only trust the
        # current span on real execution there.
        if self.root._span_hooks is not None or not temporalio.workflow.unsafe.is_replaying():
            with temporalio.workflow.unsafe.sandbox_unrestricted():
                span = _current_span()
                if span is not braintrust.logger.NOOP_SPAN and span is not self.root._workflow_span:
                    return span.export()
        return self.root._parent_span_context

    def start_activity(self, input: temporalio.worker.StartActivityInput) -> temporalio.workflow.ActivityHandle:
        input.headers = self._add_span_context_to_headers(input.headers)
        return super().start_activity(input)

    def start_local_activity(
        self, input: temporalio.worker.StartLocalActivityInput
    ) -> temporalio.workflow.ActivityHandle:
        input.headers = self._add_span_context_to_headers(input.headers)
        return super().start_local_activity(input)

    def start_child_workflow(
        self, input: temporalio.worker.StartChildWorkflowInput
    ) -> temporalio.workflow.ChildWorkflowHandle:
        input.headers = self._add_span_context_to_headers(input.headers)
        return super().start_child_workflow(input)

    def continue_as_new(self, input: temporalio.worker.ContinueAsNewInput) -> NoReturn:
        input.headers = self._add_span_context_to_headers(input.headers)
        super().continue_as_new(input)


def _modify_workflow_runner(existing: WorkflowRunner | None) -> WorkflowRunner | None:
    if isinstance(existing, SandboxedWorkflowRunner):
        new_restrictions = existing.restrictions.with_passthrough_modules("braintrust")
        return dataclasses.replace(existing, restrictions=new_restrictions)
    return existing


class _WorkflowSpanHooks:
    """Span hooks for one workflow run: deterministic IDs and no writes while replaying.

    Workflow code is deterministic, so the Nth span opened in a run is the same span on every
    replay. Numbering spans per run therefore gives a replayed span the ID it was first logged with.
    """

    def __init__(self, base: str, legacy_ids: bool, bind_logger: Callable[[], Any]) -> None:
        self._base = base
        self._legacy_ids = legacy_ids
        # Points this thread at the plugin's logger. The logger override is thread-local, and
        # Temporal can run each activation of a workflow on a different worker thread.
        self._bind_logger = bind_logger
        self._counter = 0

    def next_ids(self) -> tuple[str, str, str]:
        self._counter += 1
        ids = _deterministic_span_ids(f"{self._base}:span:{self._counter}", self._legacy_ids)
        return ids["row_id"], ids["span_id"], ids["root_span_id"]

    def should_write(self) -> bool:
        try:
            if temporalio.workflow.unsafe.is_replaying():
                return False
        except Exception:
            # Not in workflow code (e.g. the span is ended from outside the workflow event loop).
            return True
        self._bind_logger()
        return True


def _workflow_span_id_base(info: temporalio.workflow.Info) -> str:
    namespace = getattr(info, "namespace", "")
    return f"{_SPAN_ID_NAMESPACE}:{namespace}:{info.workflow_type}:{info.workflow_id}:{info.run_id}"


def _workflow_span_metadata(info: temporalio.workflow.Info) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "temporal.workflow_type": info.workflow_type,
        "temporal.workflow_id": info.workflow_id,
        "temporal.run_id": info.run_id,
    }
    # Added in temporalio 1.34.0. Unlike run_id, it stays the same when a workflow is reset.
    original_execution_run_id = getattr(info, "original_execution_run_id", None)
    if original_execution_run_id:
        metadata["temporal.original_execution_run_id"] = original_execution_run_id
    return metadata


def _workflow_span_ids(info: temporalio.workflow.Info, parent: str) -> dict[str, str]:
    return _deterministic_span_ids(_workflow_span_id_base(info), SpanComponentsV4.get_version(parent) < 4)


def _deterministic_span_ids(base: str, legacy_ids: bool) -> dict[str, str]:
    if not legacy_ids:
        digest = hashlib.sha256(base.encode()).hexdigest()
        return {
            "row_id": str(uuid.uuid5(uuid.NAMESPACE_URL, base)),
            "span_id": digest[:16],
            "root_span_id": digest[16:48],
        }
    return {
        "row_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{base}:row")),
        "span_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{base}:span")),
        "root_span_id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{base}:root")),
    }


def _workflow_span_context(parent: str, ids: dict[str, str]) -> str:
    component_cls = SpanComponentsV4 if SpanComponentsV4.get_version(parent) >= 4 else SpanComponentsV3
    parent_components = component_cls.from_str(parent)
    return component_cls(
        object_type=parent_components.object_type,
        object_id=parent_components.object_id,
        compute_object_metadata_args=parent_components.compute_object_metadata_args,
        row_id=ids["row_id"],
        span_id=ids["span_id"],
        root_span_id=parent_components.root_span_id or ids["root_span_id"],
        propagated_event=parent_components.propagated_event,
    ).to_str()


class BraintrustPlugin(SimplePlugin):
    """Braintrust plugin for Temporal that automatically configures tracing.

    This plugin simplifies Braintrust integration with Temporal by:
    - Automatically adding BraintrustInterceptor to the worker
    - Configuring the sandbox to allow braintrust imports without unsafe.imports_passed_through()

    Args:
        logger: Optional Braintrust background logger.
        activity_spans: Set to False to skip activity spans, including local activities.
        span_free_workflows: Workflow classes decorated with ``@workflow.defn`` or registered
            workflow type names to skip. The worker setting applies when a workflow run begins.

    Both options preserve the parent context for spans created inside the workflow or activity.

    Example usage:
        from braintrust.integrations.temporal import BraintrustPlugin
        from temporalio.worker import Worker

        worker = Worker(
            client,
            task_queue="my-queue",
            workflows=[MyWorkflow],
            activities=[my_activity],
            plugins=[BraintrustPlugin()],
        )

    Requires temporalio >= 1.19.0.
    """

    def __init__(
        self,
        logger: Any | None = None,
        *,
        activity_spans: bool = True,
        span_free_workflows: Collection[type | str] = (),
    ) -> None:
        interceptor = BraintrustInterceptor(
            logger=logger, activity_spans=activity_spans, span_free_workflows=span_free_workflows
        )
        import inspect

        params = inspect.signature(SimplePlugin.__init__).parameters

        # Newer temporalio exposes a merged `interceptors` kwarg; older releases keep separate
        # client_/worker_interceptors. Build kwargs dynamically to stay compatible.
        kwargs: dict[str, Any] = {
            "name": "braintrust",
            "workflow_runner": _modify_workflow_runner,
        }
        if "interceptors" in params:
            kwargs["interceptors"] = [interceptor]
        else:
            kwargs["client_interceptors"] = [interceptor]
            kwargs["worker_interceptors"] = [interceptor]

        super().__init__(**kwargs)


__all__ = ["BraintrustInterceptor", "BraintrustPlugin"]
