import asyncio
import json
import os
import sys
from pathlib import Path

import pytest
from braintrust import Eval
from braintrust.integrations.throng import _plan, _run, throng_task


# Captured with the 0.5.20 CLI and local Ollama, session ID redacted.
# No Python HTTP client is involved in this subprocess recording.
_RECORD = b'{"cost":{"by_agent":{"lead":{"cache_read_tokens":0,"cache_write_tokens":0,"calls":1,"input_tokens":1841,"output_tokens":5,"usd":0.0}},"by_model":{"ollama/qwen3:4b-instruct-2507-q4_K_M":{"cache_read_tokens":0,"cache_write_tokens":0,"calls":1,"input_tokens":1841,"output_tokens":5,"usd":0.0}},"total":{"cache_read_tokens":0,"cache_write_tokens":0,"calls":1,"input_tokens":1841,"output_tokens":5,"usd":0.0},"unpriced":{}},"exit_code":0,"outcome":{"applied":[],"changed":[],"check":null,"cost_usd":0.0,"pending":[],"steps":1,"stopped":null,"text":"Review the migration.","verified":null,"verify_note":null},"session":"redacted","type":"result"}'


def test_plan_from_cli_record():
    text, metrics = _plan(b"previous event\n" + _RECORD + b"\n")
    assert text == "Review the migration."
    assert metrics == {"prompt_tokens": 1841, "completion_tokens": 5, "tokens": 1846, "estimated_cost": 0}


@pytest.mark.parametrize("record", [b"", b"truncated", _RECORD[:-5], _RECORD + b"\npartial"])
def test_rejects_missing_final_result(record):
    with pytest.raises(RuntimeError, match="Missing Throng result"):
        _plan(record)


def test_rejects_stopped_plan():
    result = json.loads(_RECORD)
    result["outcome"]["stopped"] = "budget"
    with pytest.raises(RuntimeError, match="Incomplete"):
        _plan(json.dumps(result).encode())


@pytest.mark.parametrize("path", [".mcp.json", ".throng/mcp.json", ".throng/config.toml"])
def test_refuses_workspace_configuration_before_install(tmp_path: Path, path: str):
    task = throng_task(tmp_path, model="ollama/local", install=True)
    file = tmp_path / path
    file.parent.mkdir(exist_ok=True)
    file.write_text("{}")
    result = Eval("guard", data=[{"input": "plan"}], task=task, scores=[], no_send_logs=True)
    assert "without repository MCP" in str(result.results[0].error)


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_timeout_must_be_positive(tmp_path: Path, timeout: float):
    with pytest.raises(ValueError, match="timeout"):
        throng_task(tmp_path, model="ollama/local", timeout=timeout)


@pytest.mark.skipif(os.name != "posix", reason="Requires POSIX process groups")
def test_cancellation_stops_tool_after_cli_exits(tmp_path: Path):
    # The parent exits, but its tool still holds the stdout pipe.
    script = """
import os, time
from pathlib import Path
if not os.fork():
    Path("ready").touch()
    time.sleep(1)
    Path("survived").touch()
"""

    async def cancel():
        task = asyncio.create_task(_run(sys.executable, "-c", script, cwd=tmp_path))
        while not (tmp_path / "ready").exists():
            if task.done():
                await task
                pytest.fail("Tool did not start")
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(1.1)

    asyncio.run(asyncio.wait_for(cancel(), timeout=10))
    assert not (tmp_path / "survived").exists()
