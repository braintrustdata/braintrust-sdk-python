"""Adapt consolidated ATIF records to Harbor's trajectory importer."""

from typing import Any


_LINEAGE_FIELDS = (
    "parent_trajectory_id",
    "parent_reason",
    "parent_event_id",
    "parent_action_id",
    "parent_step_id",
    "parent_steps_excluded",
    "status",
)


class ConsolidatedTrajectory(dict[str, Any]):
    """Normalized trajectory produced by the consolidated ATIF reader."""


def _content(parts: list[dict[str, Any]]) -> Any:
    # The action body is represented separately as a tool call and result.
    # Blob references stay as metadata-shaped content; the importer never
    # resolves a v2 blob reference to a local file or remote URL.
    visible = [part for part in parts if part.get("type") != "action"]
    if all(part.get("type") == "text" for part in visible):
        return "".join(part.get("text", "") for part in visible) if visible else None
    return visible


def _step(step: dict[str, Any]) -> dict[str, Any]:
    metrics = step.get("metrics", {})
    actions = [
        action for action in step.get("actions", []) if action.get("type") in {None, "tool"} and action.get("name")
    ]
    parts = step.get("content", [])
    content = _content(parts)
    native = not step.get("original_trajectory_id")
    final = (
        native
        and step.get("stop_reason") not in {"tools", "cancelled", "errored", "timed_out"}
        and not step.get("error")
        and any(
            part.get("type") in {"data", "image", "audio", "video", "document"} or bool(part.get("text", "").strip())
            for part in parts
        )
    )
    model = step.get("model", {})
    return {
        "step_id": step["step_id"],
        "source": step["source"],
        "timestamp": step.get("start_time"),
        "end_time": step.get("end_time"),
        "message": content,
        "is_copied_context": not native,
        "is_final_candidate": final,
        "llm_call_count": 1,
        "model_name": model.get("name"),
        "provider": model.get("provider"),
        "metrics": {
            "prompt_tokens": metrics.get("input_tokens"),
            "completion_tokens": metrics.get("output_tokens"),
            "cached_tokens": metrics.get("cache_read_tokens"),
            "cost_usd": metrics.get("cost_usd"),
            "extra": {
                key: metrics[key]
                for key in ("reasoning_tokens", "cache_write_tokens", "time_to_first_token_ms")
                if key in metrics
            },
        },
        "tool_calls": [
            {
                "tool_call_id": action["action_id"],
                "function_name": action["name"],
                "arguments": action.get("arguments", {}),
            }
            for action in actions
        ],
        "observation": {
            "results": [
                {
                    "source_call_id": action["action_id"],
                    "content": _content(action.get("output", [])),
                    "start_time": action.get("start_time"),
                    "end_time": action.get("end_time"),
                    "metrics": action.get("metrics"),
                    "extra": {"error": action.get("error", {}).get("message") or "ATIF action failed"}
                    if action.get("errored") or action.get("error")
                    else {},
                }
                for action in actions
            ]
        },
    }


def _lineage(record: dict[str, Any]) -> dict[str, Any]:
    trajectory = record["trajectory"]
    return {
        "trajectory_id": record["trajectory_id"],
        "session_id": record.get("session_id"),
        **{key: trajectory[key] for key in _LINEAGE_FIELDS if key in trajectory},
    }


def _trajectory(record: dict[str, Any], schema: str) -> ConsolidatedTrajectory:
    trajectory = record["trajectory"]
    model = trajectory.get("agent", {}).get("model", {})
    return ConsolidatedTrajectory(
        {
            "schema_version": schema,
            "steps": [_step(step) for step in sorted(record["steps"], key=lambda step: step["step_id"])],
            "agent": {"model_name": model.get("name"), "provider": model.get("provider")},
            "final_metrics": trajectory.get("final_metrics"),
            "lineage": _lineage(record),
            "start_time": trajectory.get("start_time"),
            "end_time": trajectory.get("end_time"),
        }
    )


def adapt_consolidated(document: dict[str, Any]) -> ConsolidatedTrajectory:
    trajectories = document["trajectories"]
    schema = document["meta"]["schema_version"]
    main = next(
        (
            record
            for record in trajectories
            if not record["trajectory"].get("parent_trajectory_id")
            and record["trajectory"].get("status") != "cancelled"
            and record["trajectory"].get("agent", {}).get("role") != "subagent"
        ),
        None,
    )
    result = _trajectory(main, schema) if main else ConsolidatedTrajectory(schema_version=schema, steps=[])
    result["branches"] = [_trajectory(record, schema) for record in trajectories if record is not main]
    return result
