"""Pydantic AI patchers."""

import sys
import warnings
from typing import Any, ClassVar

from braintrust.integrations.base import ClassScanPatcher, CompositeFunctionWrapperPatcher, FunctionWrapperPatcher

from .tracing import (
    _BACKGROUND_TOOLS_CAPABILITY_MODULE,
    _agent_get_model_wrapper,
    _agent_iter_wrapper,
    _agent_resolve_model_selection_wrapper,
    _agent_run_stream_events_wrapper,
    _agent_run_stream_sync_wrapper,
    _agent_run_stream_wrapper,
    _agent_run_sync_wrapper,
    _agent_run_wrapper,
    _agent_to_cli_sync_wrapper,
    _background_tool_execution_wrapper,
    _background_tools_run_wrapper,
    _create_direct_model_request_stream_sync_wrapper,
    _create_direct_model_request_stream_wrapper,
    _create_direct_model_request_sync_wrapper,
    _create_direct_model_request_wrapper,
    _create_start_producer_wrapper,
    _direct_prepare_model_wrapper,
    _model_compact_messages_wrapper,
    _process_tool_calls_wrapper,
    _resolve_retry_model_wrapper,
    _sync_stream_bridge_init_wrapper,
    _tool_manager_execute_tool_wrapper,
    _wrap_concrete_model_class,
)


class _AgentRunPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.agent.run"
    target_module = "pydantic_ai.agent.abstract"
    target_path = "AbstractAgent.run"
    wrapper = _agent_run_wrapper


class _AgentIterPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.agent.iter"
    target_module = "pydantic_ai"
    target_path = "Agent.iter"
    wrapper = _agent_iter_wrapper


class _AgentRunSyncPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.agent.run_sync"
    target_module = "pydantic_ai.agent.abstract"
    target_path = "AbstractAgent.run_sync"
    wrapper = _agent_run_sync_wrapper


class _AgentToCliSyncPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.agent.to_cli_sync"
    target_module = "pydantic_ai.agent.abstract"
    target_path = "AbstractAgent.to_cli_sync"
    wrapper = _agent_to_cli_sync_wrapper


class _AgentRunStreamPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.agent.run_stream"
    target_module = "pydantic_ai.agent.abstract"
    target_path = "AbstractAgent.run_stream"
    wrapper = _agent_run_stream_wrapper


class _AgentRunStreamSyncPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.agent.run_stream_sync"
    target_module = "pydantic_ai.agent.abstract"
    target_path = "AbstractAgent.run_stream_sync"
    wrapper = _agent_run_stream_sync_wrapper


class _AgentRunStreamEventsPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.agent.run_stream_events"
    target_module = "pydantic_ai.agent.abstract"
    target_path = "AbstractAgent.run_stream_events"
    wrapper = _agent_run_stream_events_wrapper


class _AgentGetModelPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.agent.get_model"
    target_module = "pydantic_ai"
    target_path = "Agent._get_model"
    wrapper = _agent_get_model_wrapper


class _AgentResolveModelSelectionPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.agent.resolve_model_selection"
    target_module = "pydantic_ai"
    target_path = "Agent._resolve_model_selection"
    wrapper = _agent_resolve_model_selection_wrapper


class AgentPatcher(CompositeFunctionWrapperPatcher):
    name = "pydantic_ai.agent"
    sub_patchers = (
        _AgentRunPatcher,
        _AgentIterPatcher,
        _AgentRunSyncPatcher,
        _AgentToCliSyncPatcher,
        _AgentRunStreamPatcher,
        _AgentRunStreamSyncPatcher,
        _AgentRunStreamEventsPatcher,
        _AgentGetModelPatcher,
        _AgentResolveModelSelectionPatcher,
    )


class RetryModelPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.resolve_retry_model"
    target_module = "pydantic_ai._agent_graph"
    target_path = "ModelRequestNode._resolve_retry_model"
    wrapper = _resolve_retry_model_wrapper


class DirectPrepareModelPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.direct.prepare_model"
    target_module = "pydantic_ai.direct"
    target_path = "_prepare_model"
    wrapper = _direct_prepare_model_wrapper


class DirectModelRequestPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.direct.model_request"
    target_module = "pydantic_ai.direct"
    target_path = "model_request"
    wrapper = _create_direct_model_request_wrapper()


class DirectModelRequestSyncPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.direct.model_request_sync"
    target_module = "pydantic_ai.direct"
    target_path = "model_request_sync"
    wrapper = _create_direct_model_request_sync_wrapper()


class DirectModelRequestStreamPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.direct.model_request_stream"
    target_module = "pydantic_ai.direct"
    target_path = "model_request_stream"
    wrapper = _create_direct_model_request_stream_wrapper()


class DirectModelRequestStreamSyncPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.direct.model_request_stream_sync"
    target_module = "pydantic_ai.direct"
    target_path = "model_request_stream_sync"
    wrapper = _create_direct_model_request_stream_sync_wrapper()


class SyncStreamBridgeInitPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.sync_stream_bridge.init"
    target_module = "pydantic_ai._sync_stream"
    target_path = "SyncStreamBridge.__init__"
    wrapper = _sync_stream_bridge_init_wrapper
    priority: ClassVar[int] = 50


class StreamedResponseSyncStartProducerPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.direct.streamed_response_sync.start_producer"
    target_module = "pydantic_ai.direct"
    target_path = "StreamedResponseSync._start_producer"
    wrapper = _create_start_producer_wrapper()
    priority: ClassVar[int] = 50


class _ToolManagerExecuteFunctionToolPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.tool_manager.execute_function_tool"
    # pydantic_ai 1.78.0 relocated ToolManager; `_agent_graph.ToolManager` is a stable alias.
    target_module = "pydantic_ai._agent_graph"
    target_path = "ToolManager._execute_function_tool_call"
    wrapper = _tool_manager_execute_tool_wrapper


class _ToolManagerExecuteToolCallPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.tool_manager.execute_tool_call"
    target_module = "pydantic_ai._agent_graph"
    target_path = "ToolManager.execute_tool_call"
    wrapper = _tool_manager_execute_tool_wrapper
    superseded_by = (_ToolManagerExecuteFunctionToolPatcher,)


class _ToolManagerCallFunctionToolPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.tool_manager.call_function_tool"
    target_module = "pydantic_ai._agent_graph"
    target_path = "ToolManager._call_function_tool"
    wrapper = _tool_manager_execute_tool_wrapper
    superseded_by = (_ToolManagerExecuteFunctionToolPatcher,)


class ToolManagerFunctionToolPatcher(CompositeFunctionWrapperPatcher):
    name = "pydantic_ai.tool_manager"
    sub_patchers = (
        _ToolManagerExecuteFunctionToolPatcher,
        _ToolManagerExecuteToolCallPatcher,
        _ToolManagerCallFunctionToolPatcher,
    )


class ToolCallClassificationPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.process_tool_calls"
    target_module = "pydantic_ai._agent_graph"
    target_path = "process_tool_calls"
    wrapper = _process_tool_calls_wrapper


class _BackgroundToolsRunPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.harness.background_tools_run"
    target_module = _BACKGROUND_TOOLS_CAPABILITY_MODULE
    target_path = "BackgroundTools.wrap_run"
    wrapper = _background_tools_run_wrapper


class _BackgroundToolHandlerPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.harness.background_tool_handler"
    target_module = "pydantic_ai.tool_manager"
    target_path = "ToolManager._run_execution_lifecycle"
    wrapper = _background_tool_execution_wrapper


class BackgroundToolExecutionPatcher(CompositeFunctionWrapperPatcher):
    name = "pydantic_ai.harness.background_tool_execution"
    version_spec = ">=2.0.0"
    sub_patchers = (_BackgroundToolHandlerPatcher, _BackgroundToolsRunPatcher)

    @classmethod
    def applies(cls, module: Any | None, version: str | None, *, target: Any | None = None) -> bool:
        return super().applies(module, version, target=target) and all(
            patcher.applies(module, version, target=target) for patcher in cls.sub_patchers
        )


def wrap_agent(Agent: Any) -> Any:
    return AgentPatcher.wrap_target(Agent)


class ModelClassesPatcher(ClassScanPatcher):
    """Deprecated fallback; normal setup wraps models via `Agent._get_model` and `_prepare_model`."""

    name = "pydantic_ai.models"
    priority: ClassVar[int] = 200
    target_module = "pydantic_ai.models"
    root_class_path = "Model"

    patch_class = staticmethod(_wrap_concrete_model_class)


class _NativeCompactionPatcher(FunctionWrapperPatcher):
    name = "pydantic_ai.models.compact_messages"
    target_path = "compact_messages"
    wrapper = _model_compact_messages_wrapper


def _wrap_native_compaction_models() -> None:
    # Patch provider implementations once. Inherited methods and forwarding
    # wrappers reach the same provider implementation without an extra span.
    for module_name, class_name in (
        ("pydantic_ai.models.openai", "OpenAIResponsesModel"),
        ("pydantic_ai.models.anthropic", "AnthropicModel"),
    ):
        model_class = getattr(sys.modules.get(module_name), class_name, None)
        if model_class is not None:
            _NativeCompactionPatcher.wrap_target(model_class)


def _wrap_model_class_no_warning(model_class: Any) -> Any:
    if hasattr(model_class, "compact_messages"):
        _wrap_native_compaction_models()
    if ModelClassesPatcher.has_patch_marker(model_class):
        return model_class
    _wrap_concrete_model_class(model_class)
    ModelClassesPatcher.mark_patched(model_class)
    return model_class


def wrap_model_class(model_class: Any) -> Any:
    warnings.warn(
        "wrap_model_class() is deprecated and no longer needed for normal setup. "
        "setup_pydantic_ai() now wraps models at runtime via model resolution seams.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _wrap_model_class_no_warning(model_class)


def wrap_model_classes() -> bool:
    """Deprecated compatibility shim for scanning currently loaded model subclasses."""
    warnings.warn(
        "wrap_model_classes() is deprecated and no longer needed. "
        "setup_pydantic_ai() now wraps models at runtime via model resolution seams.",
        DeprecationWarning,
        stacklevel=2,
    )
    if not ModelClassesPatcher.applies(None, None):
        return False
    _wrap_native_compaction_models()
    # pylint 4.1 miscounts the explicit cls passed to the unbound classmethod.
    return ClassScanPatcher.patch.__func__(ModelClassesPatcher, None, None)  # pylint: disable=too-many-function-args
