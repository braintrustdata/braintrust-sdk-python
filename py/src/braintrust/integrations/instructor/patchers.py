"""Patchers for the Instructor integration.

Targets:

* ``instructor.core.client.Instructor`` — sync structured-output client.
* ``instructor.core.client.AsyncInstructor`` — async structured-output client.

Each client exposes four entry points:
``create``, ``create_with_completion``, ``create_partial``, ``create_iterable``.

Only the Instructor layer is patched.  The underlying provider client
(``OpenAI``, ``Anthropic``, ``Cohere`` …) is left to the existing provider
integrations to instrument so that the LLM span stays a single child of the
Instructor parent and token usage is not double-counted.
"""

import inspect
import sys
from typing import Any, ClassVar

from braintrust.integrations.base import CompositeFunctionWrapperPatcher, FunctionWrapperPatcher

from .tracing import (
    _async_create_iterable_wrapper,
    _async_create_partial_wrapper,
    _async_create_with_completion_wrapper,
    _async_create_wrapper,
    _create_iterable_wrapper,
    _create_partial_wrapper,
    _create_with_completion_wrapper,
    _create_wrapper,
    _make_async_decisions_wrapper,
    _make_decisions_wrapper,
)


_TARGET_MODULE = "instructor.core.client"
_DECISIONS_TARGET_MODULE = "instructor.decisions.client"


class _InstructorMethodPatcher(FunctionWrapperPatcher):
    @classmethod
    def patch_marker_attr(cls) -> str:
        # wrapt stores _self_ attributes on the wrapper, including when it
        # wraps a subclass's inherited method.
        return "_self_" + super().patch_marker_attr()

    @classmethod
    def wrap_target(cls, target: Any) -> Any:
        method = cls.target_path.rsplit(".", 1)[-1]
        original = inspect.getattr_static(target, method, None)
        if not cls.has_patch_marker(original):
            super().wrap_target(target)
            wrapped = inspect.getattr_static(target, method, None)
            if wrapped is not original:
                cls.mark_patched(wrapped)
        return target


# ---------------------------------------------------------------------------
# sync — Instructor
# ---------------------------------------------------------------------------


class InstructorCreatePatcher(_InstructorMethodPatcher):
    name = "instructor.create"
    target_module = _TARGET_MODULE
    target_path = "Instructor.create"
    wrapper = _create_wrapper


class InstructorCreateWithCompletionPatcher(_InstructorMethodPatcher):
    name = "instructor.create_with_completion"
    target_module = _TARGET_MODULE
    target_path = "Instructor.create_with_completion"
    wrapper = _create_with_completion_wrapper


class InstructorCreatePartialPatcher(_InstructorMethodPatcher):
    name = "instructor.create_partial"
    target_module = _TARGET_MODULE
    target_path = "Instructor.create_partial"
    wrapper = _create_partial_wrapper


class InstructorCreateIterablePatcher(_InstructorMethodPatcher):
    name = "instructor.create_iterable"
    target_module = _TARGET_MODULE
    target_path = "Instructor.create_iterable"
    wrapper = _create_iterable_wrapper


# ---------------------------------------------------------------------------
# async — AsyncInstructor
# ---------------------------------------------------------------------------


class AsyncInstructorCreatePatcher(_InstructorMethodPatcher):
    name = "instructor.async.create"
    target_module = _TARGET_MODULE
    target_path = "AsyncInstructor.create"
    wrapper = _async_create_wrapper


class AsyncInstructorCreateWithCompletionPatcher(_InstructorMethodPatcher):
    name = "instructor.async.create_with_completion"
    target_module = _TARGET_MODULE
    target_path = "AsyncInstructor.create_with_completion"
    wrapper = _async_create_with_completion_wrapper


class AsyncInstructorCreatePartialPatcher(_InstructorMethodPatcher):
    name = "instructor.async.create_partial"
    target_module = _TARGET_MODULE
    target_path = "AsyncInstructor.create_partial"
    wrapper = _async_create_partial_wrapper


class AsyncInstructorCreateIterablePatcher(_InstructorMethodPatcher):
    name = "instructor.async.create_iterable"
    target_module = _TARGET_MODULE
    target_path = "AsyncInstructor.create_iterable"
    wrapper = _async_create_iterable_wrapper


# ---------------------------------------------------------------------------
# Composite — one patcher per logical Instructor surface
# ---------------------------------------------------------------------------


class _InstructorClientPatcher(CompositeFunctionWrapperPatcher):
    sync_patchers: ClassVar[tuple[type[FunctionWrapperPatcher], ...]]
    async_patchers: ClassVar[tuple[type[FunctionWrapperPatcher], ...]]

    @classmethod
    def wrap_target(cls, target: Any) -> Any:
        # Manual patching targets one class, where the sync and async methods
        # share the same names. Select the matching wrappers before patching.
        patchers = (
            cls.async_patchers if inspect.iscoroutinefunction(getattr(target, "create", None)) else cls.sync_patchers
        )
        for patcher in patchers:
            patcher.wrap_target(target)
        return target


class InstructorPatcher(_InstructorClientPatcher):
    """Patches every Instructor / AsyncInstructor create-style entry point."""

    name = "instructor"
    sync_patchers = (
        InstructorCreatePatcher,
        InstructorCreateWithCompletionPatcher,
        InstructorCreatePartialPatcher,
        InstructorCreateIterablePatcher,
    )
    async_patchers = (
        AsyncInstructorCreatePatcher,
        AsyncInstructorCreateWithCompletionPatcher,
        AsyncInstructorCreatePartialPatcher,
        AsyncInstructorCreateIterablePatcher,
    )
    sub_patchers = (*sync_patchers, *async_patchers)


class DecisionsCreatePatcher(_InstructorMethodPatcher):
    name = "instructor.decisions.create"
    target_module = _DECISIONS_TARGET_MODULE
    target_path = "DecisionsClient.create"
    wrapper = _make_decisions_wrapper("create")


class DecisionsCreateWithCompletionPatcher(_InstructorMethodPatcher):
    name = "instructor.decisions.create_with_completion"
    target_module = _DECISIONS_TARGET_MODULE
    target_path = "DecisionsClient.create_with_completion"
    wrapper = _make_decisions_wrapper("create_with_completion")


class AsyncDecisionsCreatePatcher(_InstructorMethodPatcher):
    name = "instructor.decisions.async.create"
    target_module = _DECISIONS_TARGET_MODULE
    target_path = "AsyncDecisionsClient.create"
    wrapper = _make_async_decisions_wrapper("create")


class AsyncDecisionsCreateWithCompletionPatcher(_InstructorMethodPatcher):
    name = "instructor.decisions.async.create_with_completion"
    target_module = _DECISIONS_TARGET_MODULE
    target_path = "AsyncDecisionsClient.create_with_completion"
    wrapper = _make_async_decisions_wrapper("create_with_completion")


class InstructorDecisionsPatcher(_InstructorClientPatcher):
    name = "instructor.decisions"
    sync_patchers = (DecisionsCreatePatcher, DecisionsCreateWithCompletionPatcher)
    async_patchers = (AsyncDecisionsCreatePatcher, AsyncDecisionsCreateWithCompletionPatcher)
    sub_patchers = (*sync_patchers, *async_patchers)

    @staticmethod
    def handles(client: Any) -> bool:
        # An existing Decisions client already has its defining module loaded.
        module = sys.modules.get(_DECISIONS_TARGET_MODULE)
        return module is not None and (
            isinstance(client, getattr(module, "DecisionsClient", ()))
            or isinstance(client, getattr(module, "AsyncDecisionsClient", ()))
        )
