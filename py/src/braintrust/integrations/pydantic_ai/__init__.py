"""Braintrust integration for Pydantic AI."""

import logging

from braintrust.logger import NOOP_SPAN, current_span, init_logger
from braintrust.util import ToolLoggingMode, validate_tool_logging

from .integration import PydanticAIIntegration
from .patchers import wrap_agent, wrap_model_classes
from .tracing import (
    _set_tool_logging,
    wrap_model_request,
    wrap_model_request_stream,
    wrap_model_request_stream_sync,
    wrap_model_request_sync,
)


logger = logging.getLogger(__name__)

__all__ = [
    "PydanticAIIntegration",
    "setup_pydantic_ai",
    "wrap_agent",
    "wrap_model_classes",
    "wrap_model_request",
    "wrap_model_request_sync",
    "wrap_model_request_stream",
    "wrap_model_request_stream_sync",
]


def setup_pydantic_ai(
    api_key: str | None = None,
    project_id: str | None = None,
    project_name: str | None = None,
    *,
    tool_logging: ToolLoggingMode | None = None,
) -> bool:
    """
    Setup Braintrust integration with Pydantic AI. Will automatically patch Pydantic AI
    agents and direct API functions for automatic tracing.

    Args:
        api_key: Braintrust API key.
        project_id: Braintrust project ID.
        project_name: Braintrust project name.
        tool_logging: Tool detail on LLM spans. ``"full"`` logs schemas (the initial default),
            ``"names"`` logs tool names, and ``"none"`` omits ``metadata.tools``. The setting
            applies process-wide to Pydantic AI tracing. ``None`` keeps the current setting.

    Returns:
        True if setup was successful, False otherwise.
    """
    if tool_logging is not None:
        validate_tool_logging(tool_logging)

    span = current_span()
    if span == NOOP_SPAN:
        init_logger(project=project_name, api_key=api_key, project_id=project_id)

    configured = PydanticAIIntegration.setup()
    if configured and tool_logging is not None:
        _set_tool_logging(tool_logging)
    return configured
