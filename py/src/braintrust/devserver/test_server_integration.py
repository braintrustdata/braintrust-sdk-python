import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from braintrust.framework import _evals
from braintrust.test_helpers import has_devserver_installed


HAS_PYDANTIC = __import__("importlib.util").util.find_spec("pydantic") is not None


@pytest.fixture
def client():
    """Create test client using the real simple_eval.py example."""
    # Skip if devserver dependencies are not installed
    if not has_devserver_installed():
        pytest.skip("Devserver dependencies not installed (requires .[cli])")

    # Import CLI dependencies inside the fixture
    from braintrust.devserver.server import create_app
    from starlette.testclient import TestClient

    # Use the real simple_eval.py example
    eval_file = Path(__file__).parent.parent.parent.parent / "examples" / "evals" / "simple_eval.py"

    # Clear any existing evaluators
    _evals.clear()

    # Load the eval file to register evaluators (but don't run them)
    spec = __import__("importlib.util").util.spec_from_file_location("simple_eval", str(eval_file))
    module = __import__("importlib.util").util.module_from_spec(spec)

    # Get evaluators from the module without executing Eval()
    # We need to parse the file and extract the Evaluator definition
    import re

    from braintrust import Evaluator

    def task(input: str, hooks) -> str:
        """Simple math task."""
        match = re.search(r"(\d+)\+(\d+)", input)
        if match:
            return str(int(match.group(1)) + int(match.group(2)))
        return "I don't know"

    def scorer(input: str, output: str, expected: str) -> float:
        """Simple exact match scorer."""
        return 1.0 if output == expected else 0.0

    def classifier(input: str, output: str, expected: str) -> dict[str, str]:
        return {"id": "correct" if output == expected else "incorrect", "name": "answer_type"}

    evaluator = Evaluator(
        project_name="test-math-eval",
        eval_name="simple-math-eval",
        data=lambda: [
            {"input": "What is 2+2?", "expected": "4"},
            {"input": "What is 3+3?", "expected": "6"},
            {"input": "What is 5+5?", "expected": "10"},
        ],
        task=task,
        scores=[scorer],
        classifiers=[classifier],
        experiment_name=None,
        metadata=None,
    )

    # Create app with the evaluator
    app = create_app([evaluator])
    return TestClient(app)


@pytest.fixture
def api_key():
    """Provide test API key."""
    return os.getenv("BRAINTRUST_API_KEY", "test-api-key")


@pytest.fixture
def org_name():
    """Provide test org name."""
    return os.getenv("BRAINTRUST_ORG_NAME", "matt-test-org")


def test_devserver_health_check(client):
    """Test that server responds to health check."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.text == "Hello, world!"


def test_cors_preflight_allows_gateway_header(client):
    """Test that CORS preflight accepts x-bt-use-gateway header.

    The Braintrust Playground sends this header when gateway routing is
    enabled.  If it is missing from the devserver's allowed-headers list
    the browser blocks the actual request with a CORS error.
    """
    response = client.options(
        "/eval",
        headers={
            "origin": "https://www.braintrust.dev",
            "access-control-request-method": "POST",
            "access-control-request-headers": "x-bt-use-gateway",
        },
    )
    assert response.status_code == 200
    allowed = response.headers.get("access-control-allow-headers", "")
    assert "x-bt-use-gateway" in allowed, f"x-bt-use-gateway not found in access-control-allow-headers: {allowed}"


@pytest.mark.parametrize("app_url", [None, "https://app.example.com"])
@pytest.mark.parametrize("origin", [None, "https://build.preview.braintrust.dev", "https://frontend.example.com"])
def test_devserver_login_uses_server_app_url(client, monkeypatch, app_url, origin):
    from braintrust.devserver import server
    from braintrust.logger import BraintrustState

    if app_url is None:
        monkeypatch.delenv("BRAINTRUST_APP_URL", raising=False)
    else:
        monkeypatch.setenv("BRAINTRUST_APP_URL", app_url)
    monkeypatch.setenv("WHITELISTED_ORIGIN", "https://frontend.example.com")
    login = AsyncMock(return_value=BraintrustState())
    monkeypatch.setattr(server, "cached_login", login)

    headers = {"x-bt-auth-token": "test-token", "x-bt-org-name": "test-org"}
    if origin is not None:
        headers["origin"] = origin
    response = client.get("/list", headers=headers)

    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == origin
    login.assert_awaited_once_with(
        api_key="test-token", app_url=app_url or "https://www.braintrust.dev", org_name="test-org"
    )


def test_devserver_explicit_app_url_sets_login_and_cors(monkeypatch):
    if not has_devserver_installed():
        pytest.skip("Devserver dependencies not installed (requires .[cli])")

    from braintrust.devserver import server
    from braintrust.logger import BraintrustState
    from starlette.testclient import TestClient

    monkeypatch.setenv("BRAINTRUST_APP_URL", "https://env.example.com")
    monkeypatch.delenv("WHITELISTED_ORIGIN", raising=False)
    login = AsyncMock(return_value=BraintrustState())
    monkeypatch.setattr(server, "cached_login", login)
    client = TestClient(server.create_app([], app_url="https://bt.corp.example"))

    headers = {"x-bt-auth-token": "test-token", "x-bt-org-name": "test-org", "origin": "https://bt.corp.example"}
    response = client.get("/list", headers=headers)

    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "https://bt.corp.example"
    login.assert_awaited_once_with(api_key="test-token", app_url="https://bt.corp.example", org_name="test-org")

    response = client.get("/list", headers={**headers, "origin": "https://env.example.com"})
    assert "access-control-allow-origin" not in response.headers


def test_run_dev_server_logs_only_app_origin(monkeypatch, capsys):
    if not has_devserver_installed():
        pytest.skip("Devserver dependencies not installed (requires .[cli])")

    from braintrust.devserver import server

    monkeypatch.setattr(server.uvicorn, "run", MagicMock())
    server.run_dev_server([], app_url="https://user:secret@bt.corp.example:443/path?token=abc")

    output = capsys.readouterr().out
    assert "Logging in against Braintrust app at https://bt.corp.example\n" in output
    assert "secret" not in output
    assert "token" not in output


def test_eval_cli_dev_mode_passes_app_url(monkeypatch, tmp_path):
    if not has_devserver_installed():
        pytest.skip("Devserver dependencies not installed (requires .[cli])")

    import sys

    from braintrust.cli.__main__ import main
    from braintrust.devserver import server

    monkeypatch.setattr(sys, "path", list(sys.path))
    run_dev_server = MagicMock()
    monkeypatch.setattr(server, "run_dev_server", run_dev_server)

    with pytest.raises(SystemExit) as exc_info:
        main(["eval", "--dev", "--app-url", "https://bt.corp.example", str(tmp_path)])

    assert exc_info.value.code == 0
    run_dev_server.assert_called_once()
    assert run_dev_server.call_args.kwargs["app_url"] == "https://bt.corp.example"


@pytest.mark.vcr
def test_devserver_list_evaluators(client, api_key, org_name):
    """Test listing evaluators endpoint."""
    response = client.get("/list", headers={"x-bt-auth-token": api_key, "x-bt-org-name": org_name})
    assert response.status_code == 200
    evaluators = response.json()
    assert "simple-math-eval" in evaluators
    assert evaluators["simple-math-eval"]["scores"] == [{"name": "scorer"}]
    assert evaluators["simple-math-eval"]["classifiers"] == [{"name": "classifier"}]


def parse_sse_events(response_text: str) -> list[dict[str, Any]]:
    """Parse SSE events from response text."""
    events = []
    lines = response_text.strip().split("\n")
    i = 0

    while i < len(lines):
        if lines[i].startswith("event: "):
            event_type = lines[i][7:].strip()
            i += 1

            if i < len(lines) and lines[i].startswith("data: "):
                data_str = lines[i][6:].strip()
                try:
                    data = json.loads(data_str) if data_str else None
                except json.JSONDecodeError:
                    data = data_str

                events.append({"event": event_type, "data": data})
                i += 1
            else:
                events.append({"event": event_type, "data": None})
        else:
            i += 1

    return events


@pytest.mark.skip
@pytest.mark.vcr
def test_eval_sse_streaming(client, api_key, org_name):
    """
    Comprehensive test for SSE streaming during eval execution.

    Verifies:
    1. Event order: start → progress* → summary → done
    2. Progress events are emitted
    3. Start event has metadata (experimentName, projectName)
    4. Summary event has camelCase fields (not snake_case)
    5. Response format is correct
    """
    response = client.post(
        "/eval",
        headers={
            "x-bt-auth-token": api_key,
            "x-bt-org-name": org_name,
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        json={
            "name": "simple-math-eval",
            "stream": True,
            "data": [
                {"input": "What is 2+2?", "expected": "4"},
                {"input": "What is 3+3?", "expected": "6"},
            ],
        },
    )

    assert response.status_code == 200
    assert response.headers["Content-Type"] == "text/event-stream; charset=utf-8"

    events = parse_sse_events(response.text)
    event_types = [e["event"] for e in events]

    # Verify event order
    assert len(event_types) > 0
    assert event_types[0] == "start"
    assert event_types[-1] == "done"
    assert "summary" in event_types

    # Verify progress events exist
    progress_events = [e for e in events if e["event"] == "progress"]
    assert len(progress_events) > 0

    # Verify start event has metadata
    start_event = next(e for e in events if e["event"] == "start")
    assert "experimentName" in start_event["data"]
    assert "projectName" in start_event["data"]

    # Verify summary event has camelCase fields
    summary_event = next(e for e in events if e["event"] == "summary")
    assert summary_event is not None
    summary_data = summary_event["data"]
    assert summary_data is not None

    assert "experimentName" in summary_data
    assert "projectName" in summary_data
    assert "scores" in summary_data

    # Should NOT have snake_case fields
    assert "experiment_name" not in summary_data
    assert "project_name" not in summary_data


@pytest.mark.vcr
def test_eval_error_handling(client, api_key, org_name):
    """Test error handling for non-existent evaluator."""
    response = client.post(
        "/eval",
        headers={
            "x-bt-auth-token": api_key,
            "x-bt-org-name": org_name,
            "Content-Type": "application/json",
        },
        json={"name": "non-existent-eval", "stream": False},
    )

    assert response.status_code == 404
    error = response.json()
    assert "error" in error
    assert "not found" in error["error"].lower()


def test_remote_scorer_serializes_readonly_attachments(monkeypatch):
    from braintrust.devserver.server import make_scorer
    from braintrust.logger import BraintrustState, ReadonlyAttachment

    attachment_reference = {
        "type": "braintrust_attachment",
        "filename": "document.pdf",
        "content_type": "application/pdf",
        "key": "attachment-key",
    }
    attachment = ReadonlyAttachment(attachment_reference)

    response = MagicMock()
    response.json.return_value = {"score": 1}
    proxy_conn = MagicMock()
    proxy_conn.post.return_value = response

    state = BraintrustState()
    monkeypatch.setattr(state, "proxy_conn", lambda: proxy_conn)

    scorer = make_scorer(state, "remote-scorer", {"function_id": "scorer-id"}, project_id="project-id")
    result = scorer(
        input={"file": attachment},
        output="extracted text",
        expected="expected text",
        metadata={"source": "test"},
    )

    assert result == {"score": 1}
    response.raise_for_status.assert_called_once_with()
    proxy_conn.post.assert_called_once()

    args, kwargs = proxy_conn.post.call_args
    assert args == ("function/invoke",)
    assert set(kwargs) == {"data", "headers"}
    assert kwargs["headers"] == {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "x-bt-project-id": "project-id",
    }
    assert isinstance(kwargs["data"], bytes)

    request = json.loads(kwargs["data"].decode("utf-8"))
    assert request["input"] == {
        "input": {"file": attachment_reference},
        "output": "extracted text",
        "expected": "expected text",
        "metadata": {"source": "test"},
    }


@pytest.mark.skipif(not HAS_PYDANTIC, reason="pydantic not installed")
def test_eval_uses_inline_request_parameters(api_key, org_name, monkeypatch):
    from braintrust import Evaluator
    from braintrust.devserver import server as devserver_module
    from braintrust.devserver.server import create_app
    from braintrust.logger import BraintrustState
    from pydantic import BaseModel
    from starlette.testclient import TestClient

    class RequiredInt(BaseModel):
        value: int

    def task(input: str, hooks) -> dict[str, Any]:
        return {"input": input, "num_samples": hooks.parameters["num_samples_without_default"]}

    evaluator = Evaluator(
        project_name="test-math-eval",
        eval_name="inline-parameter-eval",
        data=lambda: [{"input": "What is 2+2?", "expected": "4"}],
        task=task,
        scores=[],
        experiment_name=None,
        metadata=None,
        parameters={"num_samples_without_default": RequiredInt},
    )

    async def fake_cached_login(**_kwargs):
        return BraintrustState()

    class FakeSummary:
        def as_dict(self):
            return {"experiment_name": "inline-parameter-eval", "project_name": "test-math-eval", "scores": {}}

    class FakeResult:
        summary = FakeSummary()

    async def fake_eval_async(*, task, data, parameters, **_kwargs):
        assert parameters == {"num_samples_without_default": 1}
        datum = data[0]
        hooks = type("Hooks", (), {"parameters": parameters, "report_progress": lambda self, _progress: None})()
        await task(datum["input"], hooks)
        return FakeResult()

    monkeypatch.setattr(devserver_module, "cached_login", fake_cached_login)
    monkeypatch.setattr(devserver_module, "EvalAsync", fake_eval_async)

    response = TestClient(create_app([evaluator])).post(
        "/eval",
        headers={
            "x-bt-auth-token": api_key,
            "x-bt-org-name": org_name,
            "Content-Type": "application/json",
        },
        json={
            "name": "inline-parameter-eval",
            "stream": False,
            "parameters": {"num_samples_without_default": 1},
            "data": [{"input": "What is 2+2?", "expected": "4"}],
        },
    )

    assert response.status_code == 200


@pytest.mark.parametrize("request_project_id", [pytest.param("", id="empty"), pytest.param("__omit__", id="omitted")])
def test_eval_falls_back_to_evaluator_project_id_when_request_omits_or_empty_it(
    api_key, org_name, monkeypatch, request_project_id
):
    """run_eval must honor the registered evaluator's project_id when the request omits/empties it.

    Regression: ``run_eval`` builds ``EvalAsync(...)`` kwargs with
    ``{**eval_kwargs, ..., "project_id": eval_data.get("project_id")}``.
    The trailing key always wins in dict-spread merging, so a request
    that omits ``project_id`` clobbers the registered evaluator's
    ``project_id`` to ``None``. ``EvalAsync`` then falls back to using
    ``name`` as the project name (per ``framework.Eval`` docstring),
    routing experiments into a per-evaluator-name auto-created project
    instead of the project the evaluator was registered against.
    """
    from braintrust import Evaluator
    from braintrust.devserver import server as devserver_module
    from braintrust.devserver.server import create_app
    from braintrust.logger import BraintrustState
    from starlette.testclient import TestClient

    evaluator = Evaluator(
        project_name="ignored-project-name",
        eval_name="project-id-fallback-eval",
        data=lambda: [{"input": "ping", "expected": "pong"}],
        task=lambda input, _hooks: "pong",
        scores=[],
        experiment_name=None,
        metadata=None,
        project_id="evaluator-registered-project-id",
    )

    captured: dict[str, Any] = {}

    async def fake_cached_login(**_kwargs):
        return BraintrustState()

    class FakeSummary:
        def as_dict(self):
            return {"experiment_name": evaluator.eval_name, "project_name": "", "scores": {}}

    class FakeResult:
        summary = FakeSummary()

    async def fake_eval_async(*, project_id, **_kwargs):
        captured["project_id"] = project_id
        return FakeResult()

    monkeypatch.setattr(devserver_module, "cached_login", fake_cached_login)
    monkeypatch.setattr(devserver_module, "EvalAsync", fake_eval_async)

    eval_request = {
        "name": "project-id-fallback-eval",
        "stream": False,
        "data": [{"input": "ping", "expected": "pong"}],
    }
    if request_project_id != "__omit__":
        eval_request["project_id"] = request_project_id

    response = TestClient(create_app([evaluator])).post(
        "/eval",
        headers={
            "x-bt-auth-token": api_key,
            "x-bt-org-name": org_name,
            "Content-Type": "application/json",
        },
        json=eval_request,
    )

    assert response.status_code == 200
    assert captured["project_id"] == "evaluator-registered-project-id"


def test_eval_request_project_id_overrides_evaluator(api_key, org_name, monkeypatch):
    """An explicit ``project_id`` in the request body still takes precedence."""
    from braintrust import Evaluator
    from braintrust.devserver import server as devserver_module
    from braintrust.devserver.server import create_app
    from braintrust.logger import BraintrustState
    from starlette.testclient import TestClient

    evaluator = Evaluator(
        project_name="ignored-project-name",
        eval_name="project-id-override-eval",
        data=lambda: [{"input": "ping", "expected": "pong"}],
        task=lambda input, _hooks: "pong",
        scores=[],
        experiment_name=None,
        metadata=None,
        project_id="evaluator-registered-project-id",
    )

    captured: dict[str, Any] = {}

    async def fake_cached_login(**_kwargs):
        return BraintrustState()

    class FakeSummary:
        def as_dict(self):
            return {"experiment_name": evaluator.eval_name, "project_name": "", "scores": {}}

    class FakeResult:
        summary = FakeSummary()

    async def fake_eval_async(*, project_id, **_kwargs):
        captured["project_id"] = project_id
        return FakeResult()

    monkeypatch.setattr(devserver_module, "cached_login", fake_cached_login)
    monkeypatch.setattr(devserver_module, "EvalAsync", fake_eval_async)

    response = TestClient(create_app([evaluator])).post(
        "/eval",
        headers={
            "x-bt-auth-token": api_key,
            "x-bt-org-name": org_name,
            "Content-Type": "application/json",
        },
        json={
            "name": "project-id-override-eval",
            "stream": False,
            "data": [{"input": "ping", "expected": "pong"}],
            "project_id": "request-explicit-project-id",
        },
    )

    assert response.status_code == 200
    assert captured["project_id"] == "request-explicit-project-id"


_OMIT = object()


@pytest.mark.parametrize(
    "evaluator_max_concurrency,request_max_concurrency,expected",
    [
        pytest.param(5, 2, 2, id="request-lowers-evaluator"),
        pytest.param(5, 10, 5, id="request-cannot-raise-evaluator"),
        pytest.param(None, 3, 3, id="request-applies-when-evaluator-unset"),
        pytest.param(5, None, 5, id="null-request-keeps-evaluator"),
        pytest.param(5, _OMIT, 5, id="omitted-request-keeps-evaluator"),
        pytest.param(None, _OMIT, None, id="both-unset"),
    ],
)
def test_eval_request_max_concurrency_caps_evaluator(
    api_key, org_name, monkeypatch, evaluator_max_concurrency, request_max_concurrency, expected
):
    """The playground's max concurrency can lower, but never raise, the evaluator's own limit."""
    from braintrust import Evaluator
    from braintrust.devserver import server as devserver_module
    from braintrust.devserver.server import create_app
    from braintrust.logger import BraintrustState
    from starlette.testclient import TestClient

    evaluator = Evaluator(
        project_name="test-max-concurrency",
        eval_name="max-concurrency-eval",
        data=lambda: [{"input": "ping", "expected": "pong"}],
        task=lambda input, _hooks: "pong",
        scores=[],
        experiment_name=None,
        metadata=None,
        max_concurrency=evaluator_max_concurrency,
    )

    captured: dict[str, Any] = {}

    async def fake_cached_login(**_kwargs):
        return BraintrustState()

    class FakeSummary:
        def as_dict(self):
            return {"experiment_name": evaluator.eval_name, "project_name": "", "scores": {}}

    class FakeResult:
        summary = FakeSummary()

    async def fake_eval_async(*, max_concurrency, **_kwargs):
        captured["max_concurrency"] = max_concurrency
        return FakeResult()

    monkeypatch.setattr(devserver_module, "cached_login", fake_cached_login)
    monkeypatch.setattr(devserver_module, "EvalAsync", fake_eval_async)

    eval_request: dict[str, Any] = {
        "name": "max-concurrency-eval",
        "stream": False,
        "data": [{"input": "ping", "expected": "pong"}],
    }
    if request_max_concurrency is not _OMIT:
        eval_request["max_concurrency"] = request_max_concurrency

    response = TestClient(create_app([evaluator])).post(
        "/eval",
        headers={
            "x-bt-auth-token": api_key,
            "x-bt-org-name": org_name,
            "Content-Type": "application/json",
        },
        json=eval_request,
    )

    assert response.status_code == 200
    assert captured["max_concurrency"] == expected


def test_parse_eval_body_rounds_down_fractional_max_concurrency():
    from braintrust.devserver.schemas import parse_eval_body

    assert parse_eval_body({"name": "eval", "max_concurrency": 2.5})["max_concurrency"] == 2


@pytest.mark.parametrize("max_concurrency", [0, -1, 0.5, "2", True])
def test_parse_eval_body_rejects_invalid_max_concurrency(max_concurrency):
    from braintrust.devserver.schemas import ValidationError, parse_eval_body

    with pytest.raises(ValidationError, match="max_concurrency must be a number greater than or equal to 1"):
        parse_eval_body({"name": "eval", "max_concurrency": max_concurrency})


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("result_kind", ["dataclass", "dict"])
def test_eval_supports_one_arg_task_and_bt_dumps_result(api_key, org_name, monkeypatch, is_async, result_kind):
    """Devserver POST /eval supports 1-arg tasks and non-stdlib-JSON results via bt_dumps."""
    if not has_devserver_installed():
        pytest.skip("Devserver dependencies not installed (requires .[cli])")

    from dataclasses import dataclass

    from braintrust import Evaluator
    from braintrust.devserver import server as devserver_module
    from braintrust.devserver.server import create_app
    from braintrust.logger import BraintrustState
    from starlette.testclient import TestClient

    @dataclass
    class TaskOutput:
        answer: str
        nan_value: float
        inf_value: float
        mixed_keys: dict[Any, Any]

    def make_result(input: str) -> Any:
        if result_kind == "dataclass":
            return TaskOutput(
                answer=f"echo:{input}",
                nan_value=float("nan"),
                inf_value=float("inf"),
                mixed_keys={1: "a", "b": 2},
            )
        return {
            "answer": f"echo:{input}",
            "nan_value": float("nan"),
            "inf_value": float("inf"),
            "mixed_keys": {1: "a", "b": 2},
        }

    if is_async:

        async def one_arg_task(input: str) -> Any:
            return make_result(input)
    else:

        def one_arg_task(input: str) -> Any:
            return make_result(input)

    evaluator = Evaluator(
        project_name="test-one-arg-task",
        eval_name="one-arg-task-eval",
        data=lambda: [{"input": "ping", "expected": "pong"}],
        task=one_arg_task,
        scores=[],
        experiment_name=None,
        metadata=None,
    )

    progress_events: list[dict[str, Any]] = []
    task_results: list[Any] = []

    async def fake_cached_login(**_kwargs):
        return BraintrustState()

    class FakeHooks:
        parameters: dict[str, Any] = {}

        def report_progress(self, event: dict[str, Any]) -> None:
            progress_events.append(event)

    class FakeSummary:
        def as_dict(self):
            return {"experiment_name": evaluator.eval_name, "project_name": "", "scores": {}}

    class FakeResult:
        summary = FakeSummary()

    async def fake_eval_async(*, task, **_kwargs):
        task_results.append(await task("ping", FakeHooks()))
        return FakeResult()

    monkeypatch.setattr(devserver_module, "cached_login", fake_cached_login)
    monkeypatch.setattr(devserver_module, "EvalAsync", fake_eval_async)

    response = TestClient(create_app([evaluator])).post(
        "/eval",
        headers={
            "x-bt-auth-token": api_key,
            "x-bt-org-name": org_name,
            "Content-Type": "application/json",
        },
        json={
            "name": "one-arg-task-eval",
            "stream": False,
            "data": [{"input": "ping", "expected": "pong"}],
        },
    )

    assert response.status_code == 200
    assert len(task_results) == 1
    if result_kind == "dataclass":
        assert isinstance(task_results[0], TaskOutput)
        assert task_results[0].answer == "echo:ping"
        assert task_results[0].nan_value != task_results[0].nan_value  # NaN
        assert task_results[0].inf_value == float("inf")
        assert task_results[0].mixed_keys == {1: "a", "b": 2}
    else:
        assert isinstance(task_results[0], dict)
        assert task_results[0]["answer"] == "echo:ping"
        assert task_results[0]["nan_value"] != task_results[0]["nan_value"]  # NaN
        assert task_results[0]["inf_value"] == float("inf")
        assert task_results[0]["mixed_keys"] == {1: "a", "b": 2}
    assert len(progress_events) == 1
    assert json.loads(progress_events[0]["data"]) == {
        "answer": "echo:ping",
        "nan_value": "NaN",
        "inf_value": "Infinity",
        "mixed_keys": {"1": "a", "b": 2},
    }
