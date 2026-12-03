"""Abstract context management interface for Braintrust."""

import logging
from abc import ABC, abstractmethod
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from .env import BraintrustEnv


@dataclass
class SpanInfo:
    """Information about a span in the context."""

    trace_id: str
    span_id: str
    span_object: Any = None


@dataclass
class ParentSpanIds:
    root_span_id: str
    span_parents: list[str]


@dataclass(frozen=True)
class _SpanContextEntry:
    span_object: Any
    parent: "_SpanContextEntry | None"


class ContextManager(ABC):
    """Abstract base class for managing span context in Braintrust.

    This provides a common interface for different context management
    implementations (e.g., OTEL-based, native Braintrust, etc.).
    """

    @abstractmethod
    def get_current_span_info(self) -> Any | None:
        """Get information about the currently active span.

        Returns:
            Information about the active span, or None if no span is active.
            The format of the returned data depends on the implementation.
        """
        pass

    @abstractmethod
    def get_parent_span_ids(self) -> ParentSpanIds | None:
        """Get parent span IDs for creating a new Braintrust span.

        Returns:
            ParentSpanIds with root_span_id and span_parents if available,
            None if no parent context exists.
        """
        pass

    @abstractmethod
    def set_current_span(self, span_object: Any) -> Any:
        """Set the current active span.

        Args:
            span_object: The span to set as current. Type depends on implementation.

        Returns:
            Context token for cleanup, or None if no cleanup is needed.
        """
        pass

    @abstractmethod
    def unset_current_span(self, context_token: Any = None) -> None:
        """Unset the current active span.

        Args:
            context_token: Token returned by set_current_span for cleanup.
        """
        pass


class BraintrustContextManager(ContextManager):
    """Braintrust-only context manager using contextvars when OTEL is not available."""

    def __init__(self):
        self._current_span: ContextVar[_SpanContextEntry | None] = ContextVar("braintrust_current_span", default=None)

    def _get_active_entry(self) -> _SpanContextEntry | None:
        entry = self._current_span.get()
        # Async cleanup can end a span from a copied context without clearing
        # the original context. Skip that stale span while preserving any active
        # parent that preceded it.
        while entry is not None and getattr(entry.span_object, "_logged_end_time", None) is not None:
            entry = entry.parent
        return entry

    def get_current_span_info(self) -> SpanInfo | None:
        """Get information about the currently active span."""
        entry = self._get_active_entry()
        if entry is None:
            return None

        current_span = entry.span_object
        # Return SpanInfo for BT spans
        return SpanInfo(trace_id=current_span.root_span_id, span_id=current_span.span_id, span_object=current_span)

    def get_parent_span_ids(self) -> ParentSpanIds | None:
        """Get parent information for creating a new Braintrust span."""
        entry = self._get_active_entry()
        if entry is None:
            return None

        current_span = entry.span_object
        # If current span is a BT span, use it as parent
        return ParentSpanIds(root_span_id=current_span.root_span_id, span_parents=[current_span.span_id])

    def set_current_span(self, span_object: Any) -> Any:
        """Set the current active span."""
        entry = None
        if span_object is not None:
            entry = _SpanContextEntry(span_object=span_object, parent=self._get_active_entry())
        return self._current_span.set(entry)

    def unset_current_span(self, context_token: Any = None) -> None:
        """Unset the current active span."""
        if context_token:
            try:
                self._current_span.reset(context_token)
            except ValueError:
                self._current_span.set(None)
        else:
            self._current_span.set(None)


@contextmanager
def _isolated_span_context(context_manager: ContextManager, *, otel_parent: str | None = None):
    """Isolate the span context from the caller and optionally attach an OpenTelemetry parent."""
    if isinstance(context_manager, BraintrustContextManager):
        token = context_manager.set_current_span(None)
        reset = context_manager.unset_current_span
    else:
        from opentelemetry import context as otel_context

        ctx = otel_context.Context()
        if otel_parent:
            from braintrust.otel import _context_from_span_export

            try:
                ctx = _context_from_span_export(otel_parent, ctx=ctx)
            except Exception:
                logging.debug("Failed to attach the propagated OpenTelemetry parent", exc_info=True)
        token = otel_context.attach(ctx)
        reset = otel_context.detach
    try:
        yield
    finally:
        reset(token)


def get_context_manager() -> ContextManager:
    """Get the appropriate context manager based on OTEL availability and configuration.

    Returns:
        OTEL-based context manager if OTEL is explicitly enabled,
        Braintrust-only context manager by default.
    """

    # Check if OTEL should be explicitly enabled via environment variable
    if BraintrustEnv.OTEL_COMPAT.get(False):
        try:
            from braintrust.otel.context import ContextManager as OtelContextManager

            return OtelContextManager()
        except ImportError:
            logging.warning("OTEL not available, falling back to Braintrust-only version")

    # Default to Braintrust-only context manager
    return BraintrustContextManager()
