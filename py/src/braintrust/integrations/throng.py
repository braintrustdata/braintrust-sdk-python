"""A repository-planning task for Braintrust Eval and EvalAsync."""

import asyncio
import json
import math
import os
import signal
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from braintrust.framework import EvalHooks


_RELEASE = "aqua:Mattbusel/throng@0.5.20"


async def _run(*argv: str, cwd: Path, stdin: bytes | None = None) -> bytes:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=cwd,
        start_new_session=os.name == "posix",
        stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        stdout, _ = await proc.communicate(stdin)
    except BaseException:
        # Tools can keep stdout open even after the CLI exits.
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            elif proc.returncode is None:
                proc.kill()
        except ProcessLookupError:
            pass
        await proc.wait()
        raise
    if proc.returncode != 0:
        raise RuntimeError(f"Throng task failed with process status {proc.returncode}")
    return stdout


async def _install(repo: Path) -> str:
    # Resolve the executable so cancellation stops the agent, not a mise wrapper.
    await _run("mise", "--no-config", "install", _RELEASE, cwd=repo)
    path = await _run("mise", "--no-config", "which", "--tool", _RELEASE, "throng", cwd=repo)
    binary = os.fsdecode(path).strip()
    if not os.path.isabs(binary):
        raise RuntimeError("mise did not return an absolute Throng path")
    return binary


def _plan(stream: bytes) -> tuple[str, dict[str, float]]:
    # A turn event can contain the task itself. Only the final result is scoreable.
    try:
        result = json.loads(stream.rstrip().rsplit(b"\n", 1)[-1])
    except (ValueError, UnicodeError):
        raise RuntimeError("Missing Throng result") from None
    if not isinstance(result, dict) or result.get("type") != "result" or result.get("exit_code") != 0:
        raise RuntimeError("Unsuccessful Throng result")
    outcome = result.get("outcome")
    if not isinstance(outcome, dict) or outcome.get("stopped"):
        raise RuntimeError("Incomplete Throng turn")
    text = outcome.get("text")
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("Empty Throng plan")

    metrics: dict[str, float] = {}
    cost = result.get("cost")
    totals = cost.get("total") if isinstance(cost, dict) else None
    if isinstance(totals, dict):
        for key, metric in (
            ("input_tokens", "prompt_tokens"),
            ("output_tokens", "completion_tokens"),
            ("usd", "estimated_cost"),
        ):
            value = totals.get(key)
            if isinstance(value, (float, int)) and not isinstance(value, bool) and value >= 0 and math.isfinite(value):
                metrics[metric] = value
    if "prompt_tokens" in metrics and "completion_tokens" in metrics:
        metrics["tokens"] = metrics["prompt_tokens"] + metrics["completion_tokens"]
    return text, metrics


def throng_task(
    repo: str | Path,
    *,
    model: str,
    install: bool = False,
    timeout: float = 300,
) -> Callable[[str, EvalHooks[Any]], Awaitable[str]]:
    """Evaluate Throng plans against one trusted checkout.

    Pass the returned function as the task in Eval or EvalAsync. Each input
    is a plain-text request. The task logs aggregate usage on its task span
    and returns only the plan. Braintrust's normal input/output logging applies.

    Requires the Throng CLI on PATH. Explicitly setting install=True lets
    mise download and cache the 0.5.20 GitHub release at evaluation time.
    Use an isolated, trusted checkout. Plan mode is not an OS sandbox.
    The configured provider can receive repository content and bill for it.
    Throng may retain local history. Do not delegate installation, checkout
    selection or model selection to dataset inputs. A timeout stops the process
    group on POSIX and the direct child on Windows.
    """
    root = Path(repo).resolve(strict=True)
    if not root.is_dir() or not model.strip() or model.startswith("-"):
        raise ValueError("Provide a checkout directory and a model")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")

    async def run(prompt: str) -> bytes:
        if any(os.path.lexists(root / name) for name in (".mcp.json", ".throng/mcp.json", ".throng/config.toml")):
            raise ValueError("Throng task requires a checkout without repository MCP or provider configuration")
        binary = await _install(root) if install else "throng"
        return await _run(
            binary,
            "--repo",
            ".",
            "--mode",
            "plan",
            "--model",
            model,
            "--json",
            "-p",
            "-",
            stdin=prompt.encode("utf-8"),
            cwd=root,
        )

    async def plan(input: str, hooks: EvalHooks[Any]) -> str:
        if not isinstance(input, str) or not input.strip():
            raise ValueError("Throng task inputs must be non-empty strings")
        text, metrics = _plan(await asyncio.wait_for(run(input), timeout=timeout))
        if metrics:
            hooks.span.log(metrics=metrics)
        return text

    return plan
