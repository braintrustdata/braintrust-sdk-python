"""Host-side ATIF to Braintrust span conversion."""

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from braintrust.logger import Attachment

from .atif_v2 import ConsolidatedTrajectory
from .compat import read_trajectory
from .config import PluginConfig
from .identity import NormalizedValue, child_span_id, normalize_json


_INSTRUMENTATION = "braintrust.plugin.harbor"
_WARNING_LIMIT = 100


class _Notes:
    """Collect deduplicated conversion warnings for one trajectory import.

    Normalization warnings must reach the eval root: a silently truncated or
    redacted payload is indistinguishable from a faithful one.
    """

    def __init__(self) -> None:
        # An insertion-ordered dict is both the dedup index and the message list.
        self._seen: dict[str, None] = {}
        self._suppressed = 0

    def add(self, message: str) -> None:
        if message in self._seen:
            return
        if len(self._seen) >= _WARNING_LIMIT:
            self._suppressed += 1
            return
        self._seen[message] = None

    def extend(self, messages: Iterable[str]) -> None:
        for message in messages:
            self.add(message)

    def record(self, normalized: NormalizedValue, context: str) -> None:
        for warning in normalized.warnings:
            self.add(f"{context}: {warning}")

    def finish(self) -> tuple[str, ...]:
        if self._suppressed:
            return (*self._seen, f"{self._suppressed} further normalization warning(s) suppressed")
        return tuple(self._seen)


@dataclass(frozen=True)
class ATIFImportResult:
    final_message: Any = None
    schema_version: str | None = None
    root_extra: dict[str, Any] | None = None
    warnings: tuple[str, ...] = ()
    repairs: tuple[str, ...] = ()
    imported_llm_spans: int = 0
    imported_tool_spans: int = 0


def _timestamp(value: Any) -> tuple[float | None, bool]:
    """Parse an ATIF timestamp, reporting whether it carried no timezone."""
    if not isinstance(value, str):
        return None, False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        # A naive value is interpreted in the host timezone, matching how the
        # plugin reads Harbor's own naive job timestamps. Assuming UTC here
        # instead would offset every step of a naive producer on a non-UTC host
        # and collapse the whole trajectory onto one clamped instant.
        return parsed.timestamp(), parsed.tzinfo is None
    except (ValueError, OverflowError):
        return None, False


def _step_times(steps: list[dict[str, Any]], start: float, end: float) -> tuple[list[float], list[str]]:
    if end < start:
        end = start
    repairs: list[str] = []
    parsed = [_timestamp(step.get("timestamp")) for step in steps]
    if any(naive for _, naive in parsed):
        repairs.append("interpreted timezone-naive trajectory timestamps in the host timezone")
    count = max(len(steps), 1)
    result: list[float] = []
    previous = start
    for index, (value, _naive) in enumerate(parsed):
        if value is None:
            value = start + (end - start) * index / count
            repairs.append(f"step {index + 1}: interpolated missing timestamp")
        clamped = min(max(value, start), end)
        if clamped != value:
            repairs.append(f"step {index + 1}: clamped timestamp to agent phase")
        if clamped < previous:
            clamped = previous
            repairs.append(f"step {index + 1}: repaired non-monotonic timestamp")
        result.append(clamped)
        previous = clamped
    return result, repairs


def _provider(model: str | None) -> tuple[str | None, str | None]:
    if not model:
        return None, None
    if "/" in model:
        provider, model_name = model.split("/", 1)
        return provider.lower(), model_name
    return "unknown", model


def _known_single_llm_step(agent: dict[str, Any], step: dict[str, Any], metrics: dict[str, int | float]) -> bool:
    # Harbor 0.20's Terminus 2 producer creates one agent step immediately
    # after each LLM interaction but omits ATIF-v1.7's llm_call_count field.
    # Keep this exception producer/version-specific rather than inferring from
    # token usage for arbitrary ATIF producers.
    return (
        agent.get("name") == "terminus-2"
        and agent.get("version") == "2.0.0"
        and step.get("llm_call_count") is None
        and "tokens" in metrics
    )


def _valid_count(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _valid_cost(value: Any) -> float | None:
    return (
        float(value)
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and value >= 0
        else None
    )


def _usage_metrics(raw: Any) -> dict[str, int | float]:
    if not isinstance(raw, dict):
        return {}
    prompt = _valid_count(raw.get("prompt_tokens"))
    completion = _valid_count(raw.get("completion_tokens"))
    cached = _valid_count(raw.get("cached_tokens"))
    cost = _valid_cost(raw.get("cost_usd"))
    metrics: dict[str, int | float] = {}
    if prompt is not None:
        metrics["prompt_tokens"] = prompt
    if completion is not None:
        metrics["completion_tokens"] = completion
    if prompt is not None and completion is not None:
        metrics["tokens"] = prompt + completion
    if cached is not None:
        metrics["prompt_cached_tokens"] = cached
    if cost is not None:
        metrics["estimated_cost"] = cost
    extra = raw.get("extra")
    if isinstance(extra, dict):
        reasoning = _valid_count(extra.get("reasoning_tokens"))
        first_token_ms = _valid_cost(extra.get("time_to_first_token_ms"))
        cache_write = _valid_count(extra.get("cache_write_tokens"))
        if reasoning is not None:
            metrics["completion_reasoning_tokens"] = reasoning
        if first_token_ms is not None:
            metrics["time_to_first_token"] = first_token_ms / 1000
        if cache_write is not None:
            metrics["prompt_cache_creation_tokens"] = cache_write
    return metrics


def _bounded(value: Any, config: PluginConfig, notes: _Notes, context: str) -> NormalizedValue:
    """Bound one trajectory payload and record what normalization removed."""
    normalized = normalize_json(
        value,
        max_bytes=config.max_content_bytes,
        redact_patterns=config.redact_patterns,
        max_depth=10,
        # Trajectory content is written inside the task sandbox, so its absolute
        # paths name container files the agent read and wrote.
        redact_absolute_paths=False,
    )
    notes.record(normalized, context)
    return normalized


def _content(
    value: Any,
    trajectory_dir: Path,
    config: PluginConfig,
    notes: _Notes,
    context: str,
) -> tuple[Any, bool]:
    if isinstance(value, str) or value is None:
        bounded = _bounded(value, config, notes, context)
        return bounded.value, bounded.complete
    if not isinstance(value, list):
        return _bounded(value, config, notes, context).value, False
    result: list[Any] = []
    complete = True
    trajectory_root = trajectory_dir.resolve()
    for index, part in enumerate(value):
        part_context = f"{context}[{index}]"
        if isinstance(part, dict):
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                text = _bounded(part["text"], config, notes, part_context)
                complete = complete and text.complete
                result.append({"type": "text", "text": text.value})
                continue
            source = part.get("source")
            if part.get("type") == "image" and isinstance(source, dict) and isinstance(source.get("path"), str):
                raw_path = Path(source["path"])
                if raw_path.is_absolute():
                    complete = False
                    notes.add(f"{part_context}: image omitted because its path escapes the trajectory directory")
                    result.append({"type": "text", "text": "[image omitted: absolute path]"})
                    continue
                path = (trajectory_dir / raw_path).resolve()
                try:
                    path.relative_to(trajectory_root)
                    data = path.read_bytes()
                except (OSError, ValueError):
                    complete = False
                    result.append(_bounded(part, config, notes, part_context).value)
                    continue
                result.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": Attachment(
                                data=data,
                                filename=path.name,
                                content_type=source.get("media_type", "application/octet-stream"),
                            )
                        },
                    }
                )
                continue
        complete = False
        result.append(_bounded(part, config, notes, part_context).value)
    return result, complete


def _step_observations(step: dict[str, Any]) -> dict[str, Any]:
    """Index one step's tool results by the call they answer.

    ATIF scopes correlation to the step: an observation result must reference a
    tool_call_id declared by the same step. Indexing across the whole trajectory
    instead would let a producer that reuses a tool_call_id in a later turn
    overwrite an earlier turn's result.
    """
    observation = step.get("observation")
    if not isinstance(observation, dict) or not isinstance(observation.get("results"), list):
        return {}
    return {
        result["source_call_id"]: result
        for result in observation["results"]
        if isinstance(result, dict) and isinstance(result.get("source_call_id"), str)
    }


def _end_time(times: list[float], index: int, phase_end: float) -> float:
    if index + 1 < len(times):
        return max(times[index], times[index + 1])
    return max(times[index], phase_end)


def _recorded_time(value: Any, fallback: float, start: float, end: float) -> float:
    timestamp, _ = _timestamp(value)
    return fallback if timestamp is None else min(max(timestamp, start), max(start, end))


def _root_extra(trajectory: dict[str, Any], config: PluginConfig, notes: _Notes) -> dict[str, Any] | None:
    extra = trajectory.get("extra")
    root_extra = dict(extra) if isinstance(extra, dict) else {}
    if isinstance(trajectory.get("final_metrics"), dict):
        root_extra["final_metrics"] = _bounded(trajectory["final_metrics"], config, notes, "final_metrics").value
    if isinstance(trajectory, ConsolidatedTrajectory):
        lineage = [
            record["lineage"] for record in [trajectory, *trajectory.get("branches", [])] if "lineage" in record
        ]
        if lineage:
            root_extra["lineage"] = _bounded(lineage, config, notes, "trajectory lineage").value
    return root_extra or None


def summarize_trajectory(trajectory_path: Path, config: PluginConfig) -> ATIFImportResult:
    """Read bounded trajectory summary data without creating detailed leaves."""
    trajectory, warning = read_trajectory(trajectory_path, config.max_trajectory_bytes)
    if trajectory is None:
        return ATIFImportResult(warnings=(warning,) if warning else ())
    notes = _Notes()
    final_message = None
    # Only the last agent step is kept, so normalize that one rather than every
    # step: the discarded walks would also report warnings for messages that are
    # never logged.
    steps = trajectory["steps"]
    for index in range(len(steps) - 1, -1, -1):
        step = steps[index]
        if (
            isinstance(step, dict)
            and step.get("source") == "agent"
            and not step.get("is_copied_context")
            and (
                not isinstance(trajectory, ConsolidatedTrajectory)
                or (config.content_mode != "metadata" and step["is_final_candidate"])
            )
        ):
            final_message = _bounded(step.get("message"), config, notes, f"step {index + 1} message").value
            break
    return ATIFImportResult(
        final_message=final_message,
        schema_version=(
            trajectory.get("schema_version") if isinstance(trajectory.get("schema_version"), str) else None
        ),
        root_extra=_root_extra(trajectory, config, notes),
        warnings=notes.finish(),
    )


def import_trajectory(
    parent: Any,
    trajectory_path: Path,
    *,
    trial_id: str,
    semantic_prefix: str,
    phase_start: float,
    phase_end: float,
    config: PluginConfig,
    _trajectory_data: dict[str, Any] | None = None,
) -> ATIFImportResult:
    notes = _Notes()
    if _trajectory_data is not None:
        trajectory = _trajectory_data
    else:
        trajectory, warning = read_trajectory(trajectory_path, config.max_trajectory_bytes)
        if trajectory is None:
            return ATIFImportResult(warnings=(warning,) if warning else ())
    if not isinstance(trajectory, dict) or not isinstance(trajectory.get("steps"), list):
        return ATIFImportResult(warnings=("trajectory malformed: steps must be an array",))

    steps = [step for step in trajectory["steps"] if isinstance(step, dict)]
    v2 = isinstance(trajectory, ConsolidatedTrajectory)
    times, repairs = _step_times(steps, phase_start, phase_end)
    agent = trajectory.get("agent") if isinstance(trajectory.get("agent"), dict) else {}
    default_model = agent.get("model_name")
    tools = agent.get("tool_definitions") if isinstance(agent.get("tool_definitions"), list) else None
    # The tool configuration is one value for the whole trajectory. Normalize it
    # once: doing it per step both repeats the work and, because each context
    # names a different step, defeats warning dedup. Bounding auxiliary metadata
    # is always allowed, but a truncated tool list must be omitted rather than
    # logged as if it were the model's real tool configuration.
    llm_tools: Any = None
    if tools:
        bounded_tools = _bounded(tools, config, notes, "tool definitions")
        if bounded_tools.complete:
            llm_tools = bounded_tools.value
        else:
            notes.add("tool definitions omitted after normalization")
    messages: list[dict[str, Any]] = []
    final_message: Any = None
    llm_count = 0
    tool_count = 0
    for index, step in enumerate(steps):
        start = times[index]
        end = _end_time(times, index, phase_end)
        if v2:
            end = _recorded_time(step.get("end_time"), end, start, phase_end)
        source = step.get("source")
        context = f"step {index + 1} message"
        if v2:
            bounded = _bounded(
                step.get("message") if config.content_mode != "metadata" else None, config, notes, context
            )
            content, content_complete = bounded.value, bounded.complete
        else:
            content, content_complete = _content(step.get("message"), trajectory_path.parent, config, notes, context)
        if source in {"system", "user"}:
            if config.content_mode != "metadata":
                messages.append({"role": source, "content": content})
            continue
        if source != "agent":
            notes.add(f"step {index + 1}: unknown source")
            continue

        tool_calls = step.get("tool_calls") if isinstance(step.get("tool_calls"), list) else []
        assistant_message: dict[str, Any] = {"role": "assistant", "content": content}
        normalized_calls: list[dict[str, Any]] = []
        bounded_arguments: dict[int, NormalizedValue] = {}
        calls_complete = True
        for call_index, call in enumerate(tool_calls):
            if not isinstance(call, dict):
                continue
            call_id, name, arguments = call.get("tool_call_id"), call.get("function_name"), call.get("arguments")
            if isinstance(call_id, str) and isinstance(name, str) and isinstance(arguments, dict):
                if v2:
                    bounded_id = _bounded(call_id, config, notes, f"step {index + 1} action id")
                    bounded_name = _bounded(name, config, notes, f"step {index + 1} action name")
                    # A truncated or redacted identity can collide with another
                    # call in the exported transcript.
                    if (
                        not bounded_id.complete
                        or not bounded_name.complete
                        or bounded_id.value != call_id
                        or bounded_name.value != name
                    ):
                        calls_complete = False
                        notes.add(f"step {index + 1} tool {call_index + 1}: omitted because action identity changed")
                        continue
                    call_payload = _bounded(
                        arguments, config, notes, f"step {index + 1} tool {call_index + 1} arguments"
                    )
                    calls_complete = calls_complete and call_payload.complete
                    arguments = call_payload.value
                    bounded_arguments[call_index] = call_payload
                normalized_calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments, sort_keys=True)},
                    }
                )
        if normalized_calls:
            assistant_message["tool_calls"] = normalized_calls

        llm_call_count = step.get("llm_call_count")
        metrics = _usage_metrics(step.get("metrics"))
        if _known_single_llm_step(agent, step, metrics):
            llm_call_count = 1
            repairs.append(f"step {index + 1}: inferred one model call from terminus-2 2.0.0 trajectory")
        provider, model = _provider(step.get("model_name") or default_model)
        if v2:
            provider = (
                step.get("provider") or (agent.get("provider") if not step.get("model_name") else None) or provider
            )
        metadata: dict[str, Any] = {"provider": provider, "model": model}
        copied = v2 and step.get("is_copied_context")
        can_be_llm = (
            config.content_mode != "metadata"
            and llm_call_count == 1
            and content_complete
            and calls_complete
            and provider is not None
            and model is not None
            and "tokens" in metrics
        )
        if v2 and can_be_llm and not copied:
            bounded_model = _bounded(metadata, config, notes, f"step {index + 1} model")
            metadata = bounded_model.value
            can_be_llm = bounded_model.complete
        path = f"{semantic_prefix}/turn/{step.get('step_id', index + 1)}"
        # Replayed context informs later turns without emitting duplicate
        # model or tool executions.
        if not copied and can_be_llm:
            if llm_tools is not None:
                metadata["tools"] = llm_tools
            llm_span = parent.start_span(
                name="chat.completions.create",
                type="llm",
                id=child_span_id(trial_id, f"{path}/llm"),
                start_time=start,
                set_current=False,
                input=list(messages),
                metadata=metadata,
                internal={"instrumentation": _INSTRUMENTATION},
            )
            llm_span.log(output=assistant_message, metrics=metrics)
            llm_span.end(end_time=end)
            llm_count += 1
        elif not copied:
            reason = "not exactly one conforming model call"
            if llm_call_count == 1 and "tokens" not in metrics:
                reason = "model call missing token usage"
            elif llm_call_count == 1 and not (content_complete and calls_complete):
                reason = "message content was truncated or redacted"
            notes.add(f"step {index + 1}: downgraded to task ({reason})")
            summary_span = parent.start_span(
                name=f"trajectory.step.{step.get('step_id', index + 1)}",
                type="task",
                id=child_span_id(trial_id, f"{path}/summary"),
                start_time=start,
                set_current=False,
                input={"source": source},
                internal={"instrumentation": _INSTRUMENTATION},
            )
            summary_span.log(
                output={"message": content, "tool_call_count": len(tool_calls if v2 else normalized_calls)}
            )
            summary_span.end(end_time=end)

        if config.content_mode != "metadata":
            messages.append(assistant_message)
        if not step.get("is_copied_context") and (
            not v2 or (step["is_final_candidate"] and config.content_mode != "metadata")
        ):
            final_message = assistant_message

        observations = _step_observations(step)
        for call_index, call in enumerate(tool_calls):
            if v2 and call_index not in bounded_arguments:
                continue
            if not isinstance(call, dict):
                continue
            call_id, name, arguments = call.get("tool_call_id"), call.get("function_name"), call.get("arguments")
            result = observations.get(call_id) if isinstance(call_id, str) else None
            # Scope the span id to the turn, for the reason _step_observations gives.
            tool_path = f"{path}/tool/{call_id or call_index}"
            if (
                isinstance(call_id, str)
                and isinstance(name, str)
                and isinstance(arguments, dict)
                and isinstance(result, dict)
            ):
                tool_context = f"step {index + 1} tool {call_index + 1 if v2 else call_id}"
                if v2:
                    bounded_result = _bounded(result.get("content"), config, notes, f"{tool_context} result")
                    tool_output, tool_complete = bounded_result.value, bounded_result.complete
                    tool_input = bounded_arguments[call_index]
                else:
                    tool_output, tool_complete = _content(
                        result.get("content"), trajectory_path.parent, config, notes, f"{tool_context} result"
                    )
                    tool_input = _bounded(arguments, config, notes, f"{tool_context} arguments")
                result_extra = result.get("extra") if isinstance(result.get("extra"), dict) else {}
                tool_error = result_extra.get("error") if isinstance(result_extra.get("error"), str) else None
                has_result = result.get("content") is not None or tool_error is not None
                if (
                    not copied
                    and config.content_mode != "metadata"
                    and tool_complete
                    and tool_input.complete
                    and has_result
                ):
                    tool_start, tool_end = start, end
                    if v2:
                        tool_start = _recorded_time(result.get("start_time"), start, phase_start, phase_end)
                        tool_end = _recorded_time(result.get("end_time"), max(tool_start, end), tool_start, phase_end)
                    tool_metadata = {"tool_call_id": call_id}
                    if v2 and result.get("metrics"):
                        tool_metadata["atif_usage"] = _bounded(
                            result["metrics"], config, notes, f"{tool_context} usage"
                        ).value
                    tool_span = parent.start_span(
                        name=name,
                        type="tool",
                        id=child_span_id(trial_id, tool_path),
                        start_time=tool_start,
                        set_current=False,
                        input=tool_input.value,
                        metadata=tool_metadata,
                        internal={"instrumentation": _INSTRUMENTATION},
                    )
                    if tool_error is not None:
                        if v2:
                            tool_error = _bounded(tool_error, config, notes, f"{tool_context} error").value
                        tool_span.log(error=tool_error)
                    else:
                        tool_span.log(output=tool_output)
                    tool_span.end(end_time=tool_end)
                    tool_count += 1
                elif not copied:
                    notes.add(f"{tool_context}: downgraded because payload is incomplete")
                if config.content_mode != "metadata":
                    messages.append({"role": "tool", "tool_call_id": call_id, "content": tool_output})
            else:
                action_label = call_index + 1 if v2 else call_id or call_index
                notes.add(f"step {index + 1} tool {action_label}: missing correlated arguments or result")

    # Preserve subagents as explicit nested task trees. Their detailed leaves use
    # the same conformance gate recursively.
    for sub_index, subagent in enumerate(trajectory.get("subagent_trajectories") or []):
        if not isinstance(subagent, dict):
            continue
        sub_parent = parent.start_span(
            name=f"subagent:{(subagent.get('agent') or {}).get('name', sub_index)}",
            type="task",
            id=child_span_id(trial_id, f"{semantic_prefix}/subagent/{sub_index}"),
            start_time=phase_start,
            set_current=False,
            internal={"instrumentation": _INSTRUMENTATION},
        )
        imported = import_trajectory(
            sub_parent,
            trajectory_path,
            trial_id=trial_id,
            semantic_prefix=f"{semantic_prefix}/subagent/{sub_index}",
            phase_start=phase_start,
            phase_end=phase_end,
            config=config,
            _trajectory_data=subagent,
        )
        sub_parent.end(end_time=phase_end)
        # Step numbers restart inside a subagent, so namespace its warnings the way
        # span identity is namespaced. Otherwise dedup silently drops a subagent
        # warning that reads identically to one from the parent's own steps.
        notes.extend(f"subagent {sub_index}: {warning}" for warning in imported.warnings)
        repairs.extend(f"subagent {sub_index}: {repair}" for repair in imported.repairs)
        llm_count += imported.imported_llm_spans
        tool_count += imported.imported_tool_spans

    if v2:
        for branch in trajectory.get("branches", []):
            lineage = branch["lineage"]
            branch_prefix = f"{semantic_prefix}/trajectory/{lineage['trajectory_id']}"
            branch_start = _recorded_time(branch["start_time"], phase_start, phase_start, phase_end)
            branch_end = _recorded_time(branch["end_time"], phase_end, branch_start, phase_end)
            branch_span = parent.start_span(
                name="trajectory.branch",
                type="task",
                id=child_span_id(trial_id, branch_prefix),
                start_time=branch_start,
                set_current=False,
                metadata={"atif": _bounded(lineage, config, notes, "branch lineage").value},
                internal={"instrumentation": _INSTRUMENTATION},
            )
            imported = import_trajectory(
                branch_span,
                trajectory_path,
                trial_id=trial_id,
                semantic_prefix=branch_prefix,
                phase_start=branch_start,
                phase_end=branch_end,
                config=config,
                _trajectory_data=branch,
            )
            branch_span.end(end_time=branch_end)
            notes.extend(imported.warnings)
            repairs.extend(imported.repairs)
            llm_count += imported.imported_llm_spans
            tool_count += imported.imported_tool_spans
    return ATIFImportResult(
        final_message=final_message,
        schema_version=trajectory.get("schema_version") if isinstance(trajectory.get("schema_version"), str) else None,
        root_extra=_root_extra(trajectory, config, notes),
        warnings=notes.finish(),
        repairs=tuple(repairs),
        imported_llm_spans=llm_count,
        imported_tool_spans=tool_count,
    )
