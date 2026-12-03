"""Braintrust integration for the Instructor structured-output library."""

from typing import Any

from .integration import InstructorIntegration
from .patchers import InstructorDecisionsPatcher, InstructorPatcher


def wrap_instructor(client: Any) -> Any:
    """Instrument an Instructor or Decisions client in place.

    Clients emit a Braintrust ``task`` span for each ``create`` or
    ``create_with_completion`` call. Instructor clients also trace
    ``create_partial`` and ``create_iterable``. Provider integrations
    supply child spans when the underlying provider client is instrumented.

    Returns *client* for chaining.
    """
    patcher = InstructorDecisionsPatcher if InstructorDecisionsPatcher.handles(client) else InstructorPatcher
    patcher.wrap_target(type(client))
    return client


__all__ = [
    "InstructorIntegration",
    "wrap_instructor",
]
