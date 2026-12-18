"""DSPy-specific callback, span creation, and metadata extraction."""

import json
import logging
from typing import Any

from braintrust.integrations.utils import _materialize_attachment, _parse_openai_usage_metrics, _try_to_dict
from braintrust.logger import start_span as _bt_start_span
from braintrust.span_types import SpanTypeAttribute


_INSTRUMENTATION = "dspy-auto"
_log = logging.getLogger(__name__)
_CUSTOM_TYPE_START = "<<CUSTOM-TYPE-START-IDENTIFIER>>"
_CUSTOM_TYPE_END = "<<CUSTOM-TYPE-END-IDENTIFIER>>"

_LM_METADATA_PARAM_ALLOWLIST = ("temperature", "max_tokens", "top_p", "top_k", "stop")
_EVALUATE_METADATA_ALLOWLIST = ("accuracy", "score", "total", "correct")


def start_span(*args, **kwargs):
    internal = dict(kwargs.get("internal") or {})
    internal.setdefault("instrumentation", _INSTRUMENTATION)
    kwargs["internal"] = internal
    return _bt_start_span(*args, **kwargs)


def _extract_provider(instance: Any, model: Any) -> str | None:
    provider = getattr(instance, "provider", None)
    if isinstance(provider, str) and provider:
        return provider
    if isinstance(model, str) and "/" in model:
        return model.split("/", 1)[0]
    return None


try:
    from dspy import Example, Image
    from dspy.utils.callback import BaseCallback
    from pydantic import BaseModel

    _HAS_DSPY = True
except ImportError:
    _HAS_DSPY = False
    BaseCallback = object  # type: ignore[assignment,misc]

try:
    from dspy import lm15
    from dspy.adapters.base import Prompt, prompt_to_openai_messages

    _HAS_LM15 = True
except ImportError:
    _HAS_LM15 = False


def _prompt_messages(value: Any) -> list[dict[str, Any]]:
    return prompt_to_openai_messages(Prompt(messages=value.messages, system=value.system))


def _process_images(value: Any) -> Any:
    """Materialize images in DSPy values while preserving Pydantic serialization.

    Honor Pydantic serializers, then materialize their image representations.
    Only the logged copy changes; provider inputs and outputs stay intact.
    """
    try:
        return _process_images_impl(value)
    except Exception:
        _log.debug("Failed to materialize DSPy images", exc_info=True)
        return value


def _process_images_impl(value: Any) -> Any:
    if _HAS_LM15:
        if isinstance(value, (Prompt, lm15.Request)):
            return _process_images(_prompt_messages(value))
        if isinstance(value, lm15.Response):
            return [
                {
                    "index": 0,
                    "message": _process_images(prompt_to_openai_messages(Prompt(messages=(value.message,)))[0]),
                    "finish_reason": value.finish_reason,
                }
            ]
    if isinstance(value, str) and value.startswith("data:image/"):
        resolved = _materialize_attachment(value)
        return resolved.attachment if resolved is not None else value
    if isinstance(value, str) and value.startswith(_CUSTOM_TYPE_START) and value.endswith(_CUSTOM_TYPE_END):
        # DSPy serializes nested Image fields as reserved prompt strings.
        # Decode the complete wrapper after the user's serializers have run,
        # so omitted fields stay omitted and custom output shapes survive.
        parts = json.loads(value[len(_CUSTOM_TYPE_START) : -len(_CUSTOM_TYPE_END)])
        if isinstance(parts, list):
            converted_parts = []
            for part in parts:
                # Only marker payloads identify lm15 image parts; user dictionaries
                # with type="image" must retain their fields and original shape.
                if isinstance(part, dict) and part.get("type") == "image":
                    url = part.get("url")
                    if part.get("data") is not None and isinstance(part.get("media_type"), str):
                        url = f"data:{part['media_type']};base64,{part['data']}"
                    if isinstance(url, str):
                        part = {"type": "image_url", "image_url": {"url": url}}
                converted_parts.append(_process_images(part))
            if any(item is not original for item, original in zip(converted_parts, parts)):
                if (
                    len(converted_parts) == 1
                    and isinstance(converted_parts[0], dict)
                    and converted_parts[0].get("type") == "image_url"
                ):
                    return converted_parts[0]
                return converted_parts
        return value
    if isinstance(value, (list, tuple)):
        converted = [_process_images(item) for item in value]
        if all(item is original for item, original in zip(converted, value)):
            return value
        return tuple(converted) if isinstance(value, tuple) else converted
    if isinstance(value, Example):
        # toDict() serializes nested Pydantic fields in DSPy >= 3.4.
        return {key: _process_images(item) for key, item in value.items()}
    if isinstance(value, BaseModel):
        try:
            serialized = value.model_dump(exclude_none=True)
        except ValueError:
            # DSPy 3.5's prompt serializer rejects malformed image data. Its
            # round-trip serializer retains the raw fields without rendering.
            serialized = value.model_dump(exclude_none=True, round_trip=True)
            if type(value) is Image:
                serialized = {"image_url": serialized}
        converted_model = _process_images(serialized)
        if converted_model is serialized:
            return serialized
        # DSPy 2.6 serializes Image as {"url": ...}; later versions use the
        # reserved prompt wrapper handled above. Normalize only this SDK type.
        if type(value) is Image and isinstance(converted_model, dict) and set(converted_model) == {"url"}:
            return {"image_url": converted_model}
        return converted_model
    if isinstance(value, dict):
        converted_dict = {key: _process_images(item) for key, item in value.items()}
        return value if all(converted_dict[key] is item for key, item in value.items()) else converted_dict
    return value


class BraintrustDSpyCallback(BaseCallback):
    """Callback handler that logs DSPy execution traces to Braintrust.

    This callback integrates DSPy with Braintrust's observability platform, automatically
    logging language model calls, module executions, tool invocations, and evaluations.

    Logged information includes:
    - Input parameters and output results
    - Execution latency
    - Error information when exceptions occur
    - Hierarchical span relationships for nested operations

    Basic Example:
        ```python
        import dspy
        from braintrust import init_logger
        from braintrust.integrations.dspy import BraintrustDSpyCallback

        # Initialize Braintrust
        init_logger(project="dspy-example")

        # Configure DSPy with callback
        lm = dspy.LM("openai/gpt-4o-mini")
        dspy.configure(lm=lm, callbacks=[BraintrustDSpyCallback()])

        # Use DSPy - execution is automatically logged
        predictor = dspy.Predict("question -> answer")
        result = predictor(question="What is 2+2?")
        ```

    Advanced Example with LiteLLM Patching:
        To capture additional provider-level spans from LiteLLM, patch before importing DSPy and
        disable DSPy's disk cache:

        ```python
        from braintrust.integrations.litellm import patch_litellm
        patch_litellm()

        import dspy
        from braintrust import init_logger
        from braintrust.integrations.dspy import BraintrustDSpyCallback

        init_logger(project="dspy-example")

        # Disable disk cache to ensure LiteLLM calls are traced
        dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=True)

        lm = dspy.LM("openai/gpt-4o-mini")
        dspy.configure(lm=lm, callbacks=[BraintrustDSpyCallback()])
        ```

    The callback creates Braintrust spans for:
    - DSPy module executions (Predict, ChainOfThought, ReAct, etc.)
    - Adapter formatting and parsing steps
    - LLM calls with latency metrics
    - Tool calls
    - Evaluation runs

    Token usage metrics are read from the DSPy response or LM history. LiteLLM patching (see Advanced Example
    above) can additionally create "Completion" spans with provider-level details.

    Spans are automatically nested based on the execution hierarchy.
    """

    def __init__(self):
        """Initialize the Braintrust DSPy callback handler."""
        if not _HAS_DSPY:
            raise ImportError("DSPy is not installed. Please install it with: pip install dspy")
        super().__init__()
        # Map call_id to span objects for proper nesting
        self._spans: dict[str, Any] = {}
        self._lm_calls: dict[str, tuple[Any, dict[str, Any], Any | None]] = {}

    def on_lm_start(
        self,
        call_id: str,
        instance: Any,
        inputs: dict[str, Any],
    ):
        """Log the start of a language model call.

        Args:
            call_id: Unique identifier for this call
            instance: The LM instance being called
            inputs: Input parameters to the LM
        """
        metadata: dict[str, Any] = {}
        model = getattr(instance, "model", None)
        if model is not None:
            metadata["model"] = model
        provider = _extract_provider(instance, model)
        if provider is not None:
            metadata["provider"] = provider

        logged_inputs = {key: inputs[key] for key in ("prompt", "messages") if key in inputs}
        try:
            prompt = inputs.get("prompt")
            if _HAS_LM15 and isinstance(prompt, lm15.Request):
                logged_inputs.pop("prompt", None)
                logged_inputs["messages"] = _prompt_messages(prompt)
                parameters = {key: getattr(prompt.config, key, None) for key in _LM_METADATA_PARAM_ALLOWLIST}
                if prompt.tools:
                    metadata["tools"] = [
                        {
                            "type": "function",
                            "function": {
                                "name": tool.name,
                                "parameters": tool.parameters,
                                **({"description": tool.description} if tool.description is not None else {}),
                            },
                        }
                        if isinstance(tool, lm15.FunctionTool)
                        else {"type": tool.name, **(tool.config or {})}
                        for tool in prompt.tools
                    ]
            else:
                parameters = {
                    **(getattr(instance, "kwargs", None) or {}),
                    **(inputs.get("kwargs") or inputs.get("options") or {}),
                    **inputs,
                }
            for key in _LM_METADATA_PARAM_ALLOWLIST:
                if parameters.get(key) is not None:
                    metadata[key] = parameters[key]
        except Exception:
            _log.debug("Failed to extract DSPy request metadata", exc_info=True)

        span = start_span(
            name="dspy.lm",
            input=_process_images(logged_inputs),
            metadata=metadata,
        )
        span.set_current()
        self._spans[call_id] = span
        try:
            history = getattr(instance, "history", None)
            last_history_entry = history[-1] if isinstance(history, list) and history else None
        except Exception:
            last_history_entry = None
        self._lm_calls[call_id] = (instance, dict(inputs), last_history_entry)

    def _end_span(
        self,
        call_id: str,
        outputs: Any | None,
        exception: Exception | None = None,
        metrics: dict[str, int] | None = None,
    ):
        """Pop span by call_id, log outputs/exception, and end it."""
        span = self._spans.pop(call_id, None)
        if not span:
            return

        try:
            log_data = {}
            if exception:
                log_data["error"] = exception
            if outputs is not None:
                log_data["output"] = _process_images(outputs)
            if metrics:
                log_data["metrics"] = metrics

            if log_data:
                span.log(**log_data)
        finally:
            span.unset_current()
            span.end()

    def on_lm_end(
        self,
        call_id: str,
        outputs: Any | None,
        exception: Exception | None = None,
    ):
        """Log the end of a language model call.

        Args:
            call_id: Unique identifier for this call
            outputs: Output from the LM, or None if there was an exception
            exception: Exception raised during execution, if any
        """
        call = self._lm_calls.pop(call_id, None)
        metrics: dict[str, int] = {}
        try:
            if _HAS_LM15 and isinstance(outputs, lm15.Response):
                for source, target in (
                    ("input_tokens", "prompt_tokens"),
                    ("output_tokens", "completion_tokens"),
                    ("total_tokens", "tokens"),
                    ("cache_read_tokens", "prompt_cached_tokens"),
                    ("cache_write_tokens", "prompt_cache_creation_tokens"),
                    ("reasoning_tokens", "completion_reasoning_tokens"),
                    ("input_audio_tokens", "prompt_audio_tokens"),
                    ("output_audio_tokens", "completion_audio_tokens"),
                ):
                    value = getattr(outputs.usage, source, None)
                    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                        metrics[target] = value
            elif call is not None and outputs is not None:
                instance, inputs, last_history_entry = call
                history = getattr(instance, "history", None)
                if isinstance(history, list):
                    if last_history_entry is None:
                        new_entries = history
                    else:
                        marker_index = next(
                            (index for index, entry in enumerate(history) if entry is last_history_entry), None
                        )
                        new_entries = history[marker_index + 1 :] if marker_index is not None else []

                    input_matches = [
                        entry
                        for entry in new_entries
                        if isinstance(entry, dict)
                        and entry.get("prompt") == inputs.get("prompt")
                        and (inputs.get("messages") is None or entry.get("messages") == inputs["messages"])
                    ]
                    # DSPy stores the same outputs object it returns to on_lm_end. Identity
                    # disambiguates concurrent calls with equal input and output values.
                    matching_entries = [entry for entry in input_matches if entry.get("outputs") is outputs]
                    if not matching_entries:
                        matching_entries = [entry for entry in input_matches if entry.get("outputs") == outputs]
                    usage = matching_entries[0].get("usage") if len(matching_entries) == 1 else None
                    if isinstance(usage, dict):
                        # DSPy copies LiteLLM's usage shallowly, so token details can still be objects.
                        parsed = _parse_openai_usage_metrics(
                            {
                                key: _try_to_dict(value) if key.endswith("_tokens_details") else value
                                for key, value in usage.items()
                            },
                            token_name_map={"total_tokens": "tokens"},
                            token_prefix_map={},
                        )
                        for source, target in (
                            ("prompt_tokens", "prompt_tokens"),
                            ("completion_tokens", "completion_tokens"),
                            ("tokens", "tokens"),
                            ("prompt_cached_tokens", "prompt_cached_tokens"),
                            ("prompt_cache_write_tokens", "prompt_cache_creation_tokens"),
                            ("prompt_cache_creation_tokens", "prompt_cache_creation_tokens"),
                            ("completion_reasoning_tokens", "completion_reasoning_tokens"),
                            ("prompt_audio_tokens", "prompt_audio_tokens"),
                            ("completion_audio_tokens", "completion_audio_tokens"),
                        ):
                            value = parsed.get(source)
                            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                                metrics[target] = value
        except Exception:
            # Usage extraction is best-effort and must not affect the DSPy call.
            pass

        self._end_span(call_id, outputs, exception, metrics or None)

    def on_module_start(
        self,
        call_id: str,
        instance: Any,
        inputs: dict[str, Any],
    ):
        """Log the start of a DSPy module execution.

        Args:
            call_id: Unique identifier for this call
            instance: The Module instance being called
            inputs: Input parameters to the module's forward() method
        """
        cls = instance.__class__
        cls_name = cls.__name__
        module_name = f"{cls.__module__}.{cls_name}"

        span = start_span(
            name=f"dspy.module.{cls_name}",
            type=SpanTypeAttribute.TASK,
            input=_process_images(inputs),
            metadata={"module_class": module_name},
        )
        span.set_current()
        self._spans[call_id] = span

    def on_module_end(
        self,
        call_id: str,
        outputs: Any | None,
        exception: Exception | None = None,
    ):
        """Log the end of a DSPy module execution.

        Args:
            call_id: Unique identifier for this call
            outputs: Output from the module, or None if there was an exception
            exception: Exception raised during execution, if any
        """
        self._end_span(call_id, outputs, exception)

    def _start_adapter_span(
        self,
        call_id: str,
        instance: Any,
        inputs: dict[str, Any],
        span_name: str,
    ):
        """Create and store a span for an adapter format/parse call."""
        cls = instance.__class__
        metadata = {"adapter_class": f"{cls.__module__}.{cls.__name__}"}

        span = start_span(
            name=span_name,
            type=SpanTypeAttribute.TASK,
            input=_process_images(inputs),
            metadata=metadata,
        )
        span.set_current()
        self._spans[call_id] = span

    def on_adapter_format_start(
        self,
        call_id: str,
        instance: Any,
        inputs: dict[str, Any],
    ):
        """Log the start of an adapter format call.

        Args:
            call_id: Unique identifier for this call
            instance: The Adapter instance being called
            inputs: Input parameters to the adapter's format() method
        """
        self._start_adapter_span(call_id, instance, inputs, "dspy.adapter.format")

    def on_adapter_format_end(
        self,
        call_id: str,
        outputs: Any | None,
        exception: Exception | None = None,
    ):
        """Log the end of an adapter format call.

        Args:
            call_id: Unique identifier for this call
            outputs: Output from the adapter's format() method, or None if there was an exception
            exception: Exception raised during execution, if any
        """
        self._end_span(call_id, outputs, exception)

    def on_adapter_parse_start(
        self,
        call_id: str,
        instance: Any,
        inputs: dict[str, Any],
    ):
        """Log the start of an adapter parse call.

        Args:
            call_id: Unique identifier for this call
            instance: The Adapter instance being called
            inputs: Input parameters to the adapter's parse() method
        """
        self._start_adapter_span(call_id, instance, inputs, "dspy.adapter.parse")

    def on_adapter_parse_end(
        self,
        call_id: str,
        outputs: dict[str, Any] | None,
        exception: Exception | None = None,
    ):
        """Log the end of an adapter parse call.

        Args:
            call_id: Unique identifier for this call
            outputs: Output from the adapter's parse() method, or None if there was an exception
            exception: Exception raised during execution, if any
        """
        self._end_span(call_id, outputs, exception)

    def on_tool_start(
        self,
        call_id: str,
        instance: Any,
        inputs: dict[str, Any],
    ):
        """Log the start of a tool invocation.

        Args:
            call_id: Unique identifier for this call
            instance: The Tool instance being called
            inputs: Input parameters to the tool
        """
        tool_name = "unknown"
        if hasattr(instance, "name"):
            tool_name = instance.name
        elif hasattr(instance, "__name__"):
            tool_name = instance.__name__
        elif hasattr(instance, "func") and hasattr(instance.func, "__name__"):
            tool_name = instance.func.__name__

        span = start_span(
            name=tool_name,
            type=SpanTypeAttribute.TOOL,
            input=_process_images(inputs),
        )
        span.set_current()
        self._spans[call_id] = span

    def on_tool_end(
        self,
        call_id: str,
        outputs: dict[str, Any] | None,
        exception: Exception | None = None,
    ):
        """Log the end of a tool invocation.

        Args:
            call_id: Unique identifier for this call
            outputs: Output from the tool, or None if there was an exception
            exception: Exception raised during execution, if any
        """
        self._end_span(call_id, outputs, exception)

    def on_evaluate_start(
        self,
        call_id: str,
        instance: Any,
        inputs: dict[str, Any],
    ):
        """Log the start of an evaluation run.

        Args:
            call_id: Unique identifier for this call
            instance: The Evaluate instance
            inputs: Input parameters to the evaluation
        """
        metadata = {}
        if hasattr(instance, "metric") and instance.metric:
            if hasattr(instance.metric, "__name__"):
                metadata["metric"] = instance.metric.__name__
        if hasattr(instance, "num_threads"):
            metadata["num_threads"] = instance.num_threads

        span = start_span(
            name="dspy.evaluate",
            type=SpanTypeAttribute.TASK,
            input=_process_images(inputs),
            metadata=metadata,
        )
        span.set_current()
        self._spans[call_id] = span

    def on_evaluate_end(
        self,
        call_id: str,
        outputs: Any | None,
        exception: Exception | None = None,
    ):
        """Log the end of an evaluation run.

        Args:
            call_id: Unique identifier for this call
            outputs: Output from the evaluation, or None if there was an exception
            exception: Exception raised during execution, if any
        """
        span = self._spans.pop(call_id, None)
        if not span:
            return

        try:
            log_data: dict[str, Any] = {}
            if exception:
                log_data["error"] = exception
            if outputs is not None:
                log_data["output"] = _process_images(outputs)
                if isinstance(outputs, dict):
                    metadata: dict[str, Any] = {}
                    for key in _EVALUATE_METADATA_ALLOWLIST:
                        if key in outputs:
                            metadata[key] = outputs[key]
                    if metadata:
                        log_data["metadata"] = metadata

            if log_data:
                span.log(**log_data)
        finally:
            span.unset_current()
            span.end()


def _configure_wrapper(wrapped, instance, args, kwargs):
    """Wrapper for dspy.configure that auto-adds BraintrustDSpyCallback."""
    callbacks = kwargs.get("callbacks")
    if callbacks is None:
        callbacks = []
    else:
        callbacks = list(callbacks)

    if not any(isinstance(cb, BraintrustDSpyCallback) for cb in callbacks):
        callbacks.append(BraintrustDSpyCallback())

    kwargs["callbacks"] = callbacks
    return wrapped(*args, **kwargs)
