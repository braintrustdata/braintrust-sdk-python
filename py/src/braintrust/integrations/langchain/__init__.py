"""Braintrust integration for LangChain."""

from braintrust.logger import NOOP_SPAN, current_span, init_logger
from braintrust.util import ToolLoggingMode, validate_tool_logging

from .integration import LangChainIntegration


try:
    from .callbacks import BraintrustCallbackHandler
    from .context import get_global_handler, set_global_handler
except ImportError as exc:  # pragma: no cover - optional dependency not installed
    _IMPORT_ERROR = exc
    get_global_handler = None

    class BraintrustCallbackHandler:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise ImportError("langchain-core is required for braintrust.integrations.langchain") from _IMPORT_ERROR

    def set_global_handler(handler):  # type: ignore[no-redef]
        raise ImportError("langchain-core is required for braintrust.integrations.langchain") from _IMPORT_ERROR


__all__ = [
    "BraintrustCallbackHandler",
    "LangChainIntegration",
    "set_global_handler",
    "setup_langchain",
]


def setup_langchain(
    api_key: str | None = None,
    project_id: str | None = None,
    project_name: str | None = None,
    *,
    tool_logging: ToolLoggingMode | None = None,
) -> bool:
    """Set up Braintrust tracing for LangChain.

    Set ``tool_logging`` to ``"full"`` for schemas (the initial default),
    ``"names"`` for tool names, or ``"none"`` to omit ``metadata.tools`` on
    LLM spans. ``None`` keeps the registered callback handler's setting.
    """
    if tool_logging is not None:
        validate_tool_logging(tool_logging)

    if current_span() == NOOP_SPAN:
        init_logger(project=project_name, api_key=api_key, project_id=project_id)

    configured = LangChainIntegration.setup()
    if configured and tool_logging is not None and get_global_handler is not None:
        handler = get_global_handler()
        if handler is not None:
            handler.tool_logging = tool_logging
    return configured
