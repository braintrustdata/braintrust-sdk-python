"""Optional Pydantic AI Harness capability instrumentation."""

import sys
from contextvars import ContextVar

from braintrust.integrations.base import CompositeFunctionWrapperPatcher, FunctionWrapperPatcher
from braintrust.span_types import SpanTypeAttribute

from .tracing import start_span


async def _compact_messages(wrapped, _instance, args, kwargs):
    background = kwargs.get("background")
    if background == "used":
        return await wrapped(*args, **kwargs)
    messages = kwargs["messages"]
    before = len(messages)
    compacted = await wrapped(*args, **kwargs)
    # Harness returns the original list when compaction leaves the history unchanged.
    if compacted is not messages:
        metadata = {"strategy": kwargs["strategy"]}
        if kwargs.get("model_requested"):
            metadata["model_requested"] = True
        if background is not None:
            metadata["background"] = background
        start_span(
            name="harness_message_compaction",
            type=SpanTypeAttribute.TASK,
            input={"messages": before},
            output={"messages": len(compacted)},
            metadata=metadata,
        ).end()
    return compacted


async def _traced_compaction(wrapped, _instance, args, kwargs):
    # Harness sets `_traced` while a handler runs inside another one (a TieredCompaction tier,
    # FallbackCompaction's chain) or as a background compaction, and emits no span for those.
    traced = getattr(sys.modules.get(wrapped.__module__), "_traced", None)
    if traced is not None and traced.get():
        return await wrapped(*args, **kwargs)
    request = kwargs["request"]
    before = len(request.messages)
    result = await wrapped(*args, **kwargs)
    if result is not None:
        start_span(
            name="harness_message_compaction",
            type=SpanTypeAttribute.TASK,
            input={"messages": before},
            output={"messages": len(result.messages)},
            metadata={"strategy": kwargs["strategy"], "handler": result.handler, "reason": request.reason},
        ).end()
    return result


def _record_memory_injection(wrapped, instance, args, kwargs):
    result = wrapped(*args, **kwargs)
    _, main, subfiles, files_truncated, snapshot, appended, withheld = args
    main_chars = len(main.content) if main is not None else 0
    has_memory = bool(main_chars or subfiles or files_truncated)
    start_span(
        name="harness_memory_injection",
        type=SpanTypeAttribute.TASK,
        input={"main_chars": main_chars, "files": len(subfiles)},
        output={
            "appended": appended is not None,
            "injected_chars": len(appended or ""),
            "outcome": "budget_exhausted" if snapshot is None and has_memory else "ok",
        },
        metadata={
            "files_truncated": files_truncated,
            "main_truncated": main is not None and main.truncated,
            **({"main_withheld": withheld} if instance.scanner is not None else {}),
        },
    ).end()
    return result


def _trace_guardrail_block(wrapped, _instance, args, kwargs):
    result = wrapped(*args, **kwargs)
    metadata = {"direction": kwargs["direction"]}
    tool_name = kwargs.get("tool_name")
    if tool_name is not None:
        metadata["tool_name"] = tool_name
    start_span(
        name="harness_guardrail_block",
        type=SpanTypeAttribute.TASK,
        output={"action": "block"},
        metadata=metadata,
    ).end()
    return result


# Decision fields of the routing in progress. Harness >= 0.83 records them on its own span
# inline, so they are read from `_route` and `_accept`, which every ModelRouter release calls.
_router_decision = ContextVar[dict | None]("pydantic_ai_harness_router_decision", default=None)


def _cached_router_choice(instance, run_ctx):
    if hasattr(instance, "_cached_choice"):  # harness < 0.83
        return instance._cached_choice
    routing = getattr(instance, "_routing", None)
    return routing(run_ctx).choice if routing is not None else None


async def _select_model(wrapped, instance, args, kwargs):
    # Bootstrap and cached lookups do not make a routing decision.
    run_ctx = instance._run_ctx
    if run_ctx is None or (instance.mode == "once" and _cached_router_choice(instance, run_ctx) is not None):
        return await wrapped(*args, **kwargs)
    ctx = args[0] if args else kwargs.get("ctx")
    decision = {"mode": instance.mode, "run_step": getattr(ctx, "run_step", None)}
    with start_span(
        name="harness_model_selection",
        type=SpanTypeAttribute.TASK,
        input={"choices": list(instance.choices), "default": instance.default},
    ) as span:
        token = _router_decision.set(decision)
        try:
            return await wrapped(*args, **kwargs)
        finally:
            _router_decision.reset(token)
            if "fallback_reason" in decision:
                span.log(
                    output={"choice": decision.get("choice"), "fallback_reason": decision["fallback_reason"]},
                    metadata={
                        key: decision[key]
                        for key in ("mode", "run_step", "probability", "error.type")
                        if decision.get(key) is not None
                    },
                )


async def _route_model(wrapped, _instance, args, kwargs):
    decision = _router_decision.get()
    try:
        result = await wrapped(*args, **kwargs)
    except Exception as error:
        if decision is not None:
            decision.update({"choice": None, "fallback_reason": "error", "error.type": type(error).__name__})
        raise
    if decision is not None:
        _candidate, probability, error_type, user_error = result
        decision.update({"probability": probability, "error.type": error_type})
        if user_error is not None:
            # The router surfaces this error instead of falling back to the default choice.
            decision.update({"choice": None, "fallback_reason": "error"})
    return result


def _accept_model(wrapped, _instance, args, kwargs):
    result = wrapped(*args, **kwargs)
    decision = _router_decision.get()
    if decision is not None:
        decision["choice"], decision["fallback_reason"] = result
    return result


class _HarnessPatcher(FunctionWrapperPatcher):
    version_spec = ">=2.75"


class _SharedHarnessFunctionPatcher(_HarnessPatcher):
    @classmethod
    def patch(cls, module, version, *, target=None):
        root = cls.resolve_root(module, version, target=target)
        original = cls.resolve_target(module, version, target=target)
        if not super().patch(module, version, target=target):
            return False
        wrapped = cls.resolve_target(module, version, target=target)
        # Harness imports these helpers by name while initializing their feature packages.
        prefix = root.__package__ + "."
        for name, imported in sys.modules.copy().items():
            if name.startswith(prefix) and getattr(imported, cls.target_path, None) is original:
                setattr(imported, cls.target_path, wrapped)
        return True


class HarnessCompactionPatcher(_SharedHarnessFunctionPatcher):
    name = "pydantic_ai.harness.compaction"
    target_module = "pydantic_ai_harness.compaction._shared"
    target_path = "compact_with_span"
    wrapper = _compact_messages


class HarnessCompactionHandlerPatcher(_SharedHarnessFunctionPatcher):
    name = "pydantic_ai.harness.compaction_handler"
    target_module = "pydantic_ai_harness.compaction._handler"
    target_path = "traced_compaction"
    wrapper = _traced_compaction


class HarnessMemoryInjectionPatcher(_HarnessPatcher):
    name = "pydantic_ai.harness.memory_injection"
    target_module = "pydantic_ai_harness.memory._capability"
    target_path = "Memory._record_injection"
    wrapper = _record_memory_injection


class HarnessGuardrailBlockPatcher(_SharedHarnessFunctionPatcher):
    name = "pydantic_ai.harness.guardrail_block"
    target_module = "pydantic_ai_harness.guardrails._shared"
    target_path = "trace_block"
    wrapper = _trace_guardrail_block


class _HarnessModelRouterSelectPatcher(_HarnessPatcher):
    name = "pydantic_ai.harness.model_router.select"
    target_module = "pydantic_ai_harness.model_router._capability"
    target_path = "ModelRouter._select_model"
    wrapper = _select_model


class _HarnessModelRouterRoutePatcher(_HarnessPatcher):
    name = "pydantic_ai.harness.model_router.route"
    target_module = "pydantic_ai_harness.model_router._capability"
    target_path = "ModelRouter._route"
    wrapper = _route_model


class _HarnessModelRouterAcceptPatcher(_HarnessPatcher):
    name = "pydantic_ai.harness.model_router.accept"
    target_module = "pydantic_ai_harness.model_router._capability"
    target_path = "ModelRouter._accept"
    wrapper = _accept_model


class HarnessModelRouterPatcher(CompositeFunctionWrapperPatcher):
    name = "pydantic_ai.harness.model_router"
    sub_patchers = (
        _HarnessModelRouterSelectPatcher,
        _HarnessModelRouterRoutePatcher,
        _HarnessModelRouterAcceptPatcher,
    )

    @classmethod
    def applies(cls, module, version, *, target=None):
        return all(patcher.applies(module, version, target=target) for patcher in cls.sub_patchers)
