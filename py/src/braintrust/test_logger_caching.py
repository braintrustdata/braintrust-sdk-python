"""Regression tests for shared login and project resolution."""

import concurrent.futures
import json
import multiprocessing
import os
import threading
import time
import warnings
from unittest.mock import MagicMock, patch

import pytest
from braintrust import logger
from braintrust.api import BraintrustClient, RetryPolicy
from braintrust.api._test_server import scripted_server
from braintrust.api._transport import Transport
from braintrust.logger import BraintrustState, _compute_logger_metadata
from braintrust.util import GLOBAL_PROJECT


@pytest.fixture
def project_state():
    state = logger.login_to_state(api_key=logger.TEST_API_KEY)
    client = MagicMock()
    client.transport = Transport()
    client.projects.post_project.side_effect = lambda *, body: {
        "id": "project-id",
        "name": body["name"],
        "metadata": {"nested": [1]},
    }
    client.projects.get_project_id.side_effect = lambda project_id: {"id": project_id, "name": "project"}
    with patch.object(state, "api_client", return_value=client):
        yield state, client


def _observe_request_waiters(state, count):
    joined = threading.Event()
    lock = threading.Lock()
    waiting = 0
    start_request = state._start_request

    def start(future, *args, **kwargs):
        result = future.result
        exception = future.exception

        def wait(method, *args, **kwargs):
            nonlocal waiting
            with lock:
                waiting += 1
                if waiting == count:
                    joined.set()
            return method(*args, **kwargs)

        future.result = lambda *args, **kwargs: wait(result, *args, **kwargs)
        future.exception = lambda *args, **kwargs: wait(exception, *args, **kwargs)
        return start_request(future, *args, **kwargs)

    return patch.object(state, "_start_request", side_effect=start), joined


def _observe_discard(state):
    discarded = threading.Event()
    start_request = state._start_request

    def start(*args, on_discard=None, **kwargs):
        def discard(value):
            if on_discard is not None:
                on_discard(value)
            discarded.set()

        return start_request(*args, on_discard=discard, **kwargs)

    return patch.object(state, "_start_request", side_effect=start), discarded


def test_concurrent_project_objects_share_one_http_registration(monkeypatch):
    response = {"id": "project-id", "name": "project"}
    script = [(200, {"Content-Type": "application/json"}, json.dumps(response).encode())]
    state = logger.login_to_state(api_key=logger.TEST_API_KEY)
    monkeypatch.setattr(logger, "_state", state)
    with scripted_server(script) as (url, server):
        with BraintrustClient(api_key=logger.TEST_API_KEY, api_url=url) as client:
            monkeypatch.setattr(state, "api_client", lambda: client.openapi)
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                ids = list(pool.map(lambda _: logger.Project(name="project").id, range(16)))

    assert ids == ["project-id"] * 16
    assert server.request_count == 1


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
@pytest.mark.parametrize(
    "held_lock", [None, "state", "process"], ids=["pending-lookup", "inherited-lock", "inherited-process-lock"]
)
def test_forked_project_lookup_does_not_wait_for_parent(project_state, monkeypatch, held_lock):
    state, client = project_state
    monkeypatch.setattr(logger, "_state", state)
    parent_pid = os.getpid()
    entered = threading.Event()
    locked = threading.Event()
    release = threading.Event()

    def lookup(*, body):
        if os.getpid() == parent_pid:
            entered.set()
            assert release.wait(5)
            return {"id": "parent-project", "name": body["name"]}
        return {"id": "child-project", "name": body["name"]}

    def hold_request_lock():
        lock = state._client_lock if held_lock == "state" else logger._REQUEST_PROCESS_LOCK
        with lock:
            locked.set()
            assert release.wait(5)

    def resolve_in_child():
        assert logger.Project(name="project").id == "child-project"
        assert logger.Project(name="project").id == "child-project"
        assert client.projects.post_project.call_count == 2

    client.projects.post_project.side_effect = lookup
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        parent = pool.submit(_compute_logger_metadata, project_name="project", state=state)
        assert entered.wait(5)
        if held_lock is not None:
            pool.submit(hold_request_lock)
            assert locked.wait(5)
        child = multiprocessing.get_context("fork").Process(target=resolve_in_child)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                child.start()
            child.join(timeout=2)
            assert child.exitcode == 0, "child hung or failed while resolving an inherited project"
        finally:
            if child.is_alive():
                child.kill()
            child.join()
            child.close()
            release.set()
        assert parent.result(5).project.id == "parent-project"

    assert _compute_logger_metadata(project_name="project", state=state).project.id == "parent-project"
    client.projects.post_project.assert_called_once()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
def test_concurrent_first_child_logins_share_one_login():
    state = BraintrustState()

    def login_in_child():
        pid_checks = threading.Barrier(2)
        credentials_ready = threading.Barrier(2)
        comparison_lock = threading.Lock()

        class InheritedPID(int):
            checks = 0

            def __ne__(self, pid):
                # Force both callers to observe the parent PID before either
                # can finish resetting the inherited request state.
                with comparison_lock:
                    synchronize = self.checks < 2
                    self.checks += 1
                if synchronize:
                    pid_checks.wait(timeout=5)
                return int.__ne__(self, pid)

        state._request_pid = InheritedPID(state._request_pid)
        require_api_key = logger._require_api_key

        def credentials(api_key):
            # Both callers must capture their login generation before either
            # proceeds, exposing a duplicate child reset as a cancelled login.
            credentials_ready.wait(timeout=5)
            return require_api_key(api_key)

        with patch.object(logger, "_require_api_key", side_effect=credentials):
            with patch.object(logger, "login_to_state", wraps=logger.login_to_state) as login:
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    calls = [pool.submit(state.login, api_key=logger.TEST_API_KEY) for _ in range(2)]
                    for call in calls:
                        call.result(timeout=5)
                assert state.logged_in
                assert state.login_token == logger.TEST_API_KEY
                login.assert_called_once()

    child = multiprocessing.get_context("fork").Process(target=login_in_child)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            child.start()
        child.join(timeout=8)
        assert child.exitcode == 0, "concurrent first logins in the child failed or hung"
    finally:
        if child.is_alive():
            child.kill()
        child.join()
        child.close()

    assert not state.logged_in


@pytest.mark.parametrize(("request_timeout", "retry_after"), [(None, 35), (120, 150)])
def test_project_lookup_allows_transport_retry_budget(monkeypatch, request_timeout, retry_after):
    scale = 0.01
    timer = threading.Timer
    monkeypatch.setattr(threading, "Timer", lambda interval, *args, **kwargs: timer(interval * scale, *args, **kwargs))
    state = logger.login_to_state(api_key=logger.TEST_API_KEY)
    response = {"id": "project-id", "name": "project"}
    script = [
        (429, {"Retry-After": str(retry_after)}, b"limited"),
        (200, {"Content-Type": "application/json"}, json.dumps(response).encode()),
    ]
    with scripted_server(script) as (url, server):
        with Transport(
            request_timeout=request_timeout,
            sleep=lambda delay: time.sleep(delay * scale),
            monotonic=lambda: time.monotonic() / scale,
        ) as transport:
            with BraintrustClient(api_key=logger.TEST_API_KEY, api_url=url, transport=transport) as client:
                monkeypatch.setattr(state, "api_client", lambda: client.openapi)
                assert logger.init_logger(project="project", state=state, set_current=False).id == "project-id"
                assert logger.init_logger(project="project", state=state, set_current=False).id == "project-id"

    assert server.request_count == 2


@pytest.mark.parametrize("resource", ["experiment", "dataset", "project", "functions"])
@pytest.mark.parametrize("warm", [False, True])
def test_resource_initializers_share_project_registration(project_state, monkeypatch, resource, warm):
    from braintrust.framework2 import ProjectIdCache
    from braintrust.git_fields import RepoInfo

    state, client = project_state
    monkeypatch.setattr(logger, "_state", state)
    client.experiments.post_experiment.return_value = {"id": "experiment-id", "name": "experiment"}
    client.datasets.post_dataset.return_value = {"id": "dataset-id", "name": "dataset"}
    initializers = {
        "experiment": lambda: (
            logger.init(project="project", state=state, set_current=False, repo_info=RepoInfo(commit="abc")).project.id
        ),
        "dataset": lambda: logger.init_dataset(project="project", state=state).project.id,
        "project": lambda: logger.Project(name="project").id,
        "functions": lambda: ProjectIdCache().get_by_name("project"),
    }
    if warm:
        assert logger.init_logger(project="project", state=state, set_current=False).id == "project-id"

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(lambda _: initializers[resource](), range(20)))

    assert ids == ["project-id"] * 20
    assert logger.init_logger(project="project", state=state, set_current=False).id == "project-id"
    client.projects.post_project.assert_called_once_with(body={"name": "project", "org_name": state.org_name})
    if resource == "experiment":
        assert client.experiments.post_experiment.call_count == 20
        assert all(
            call.kwargs["body"]["project_id"] == "project-id"
            for call in client.experiments.post_experiment.call_args_list
        )
    elif resource == "dataset":
        assert client.datasets.post_dataset.call_count == 20
        assert all(
            call.kwargs["body"]["project_id"] == "project-id" for call in client.datasets.post_dataset.call_args_list
        )


@pytest.mark.parametrize("resource", ["experiment", "dataset"])
def test_resource_initializers_preserve_project_id_precedence(project_state, resource):
    from braintrust.git_fields import RepoInfo

    state, client = project_state
    client.experiments.post_experiment.return_value = {"id": "experiment-id", "name": "experiment"}
    client.datasets.post_dataset.return_value = {"id": "dataset-id", "name": "dataset"}
    for _ in range(2):
        if resource == "experiment":
            instance = logger.init(
                project="ignored",
                project_id="project-id",
                state=state,
                set_current=False,
                repo_info=RepoInfo(commit="abc"),
            )
        else:
            instance = logger.init_dataset(project="ignored", project_id="project-id", state=state)
        assert instance.project.id == "project-id"
        assert instance.project.name == "project"
        assert instance.project.full_info == {"id": "project-id", "name": "project"}
    client.projects.post_project.assert_not_called()
    client.projects.get_project_id.assert_called_once_with("project-id")


def test_project_cache_default_id_name_and_group_keys(project_state):
    state, client = project_state
    for name in (None, "", GLOBAL_PROJECT):
        _compute_logger_metadata(project_name=name, state=state)
    assert client.projects.post_project.call_count == 1
    for group in (None, "one", "two", "one"):
        _compute_logger_metadata(project_name="project", project_group_name=group, state=state)
    assert client.projects.post_project.call_count == 4
    for _ in range(2):
        _compute_logger_metadata(project_id="project", state=state)
    client.projects.get_project_id.assert_called_once_with("project")


def test_project_cache_shares_pending_lookup_and_expires_after_success(project_state, monkeypatch):
    state, client = project_state
    now = [100.0]
    monkeypatch.setattr(logger.time, "monotonic", lambda: now[0])
    entered = threading.Event()
    release = threading.Event()
    first = logger.init_logger(project="project", state=state, set_current=False)
    response = {"id": "project-id", "name": "project", "metadata": {"nested": [1]}}

    def lookup(*, body):
        entered.set()
        assert release.wait(5)
        return response

    client.projects.post_project.side_effect = lookup
    observe, joined = _observe_request_waiters(state, 2)
    with observe, concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        original = pool.submit(lambda: first.id)
        assert entered.wait(5)
        now[0] += 901
        shared = pool.submit(_compute_logger_metadata, project_name="project", state=state)
        assert joined.wait(5)
        release.set()
        assert original.result(5) == shared.result(5).project.id == "project-id"
    client.projects.post_project.assert_called_once()

    # Each logger owns a copy, including nested metadata.
    first.project.name = "changed"
    first.project.full_info["metadata"]["nested"].append(2)
    assert shared.result().project.name == "project"
    assert shared.result().project.full_info["metadata"]["nested"] == [1]
    now[0] += 899
    cached = _compute_logger_metadata(project_name="project", state=state)
    assert cached.project.name == "project"
    assert cached.project.full_info["metadata"]["nested"] == [1]
    client.projects.post_project.assert_called_once()

    # Cache hits do not slide expiry; resolved loggers keep their original ID.
    now[0] += 1
    client.projects.post_project.side_effect = None
    client.projects.post_project.return_value = {"id": "new-id", "name": "project"}
    assert _compute_logger_metadata(project_name="project", state=state).project.id == "new-id"
    assert first.id == "project-id"
    assert client.projects.post_project.call_count == 2


def test_project_cache_shares_errors_and_retries_later(project_state):
    state, client = project_state
    entered = threading.Event()
    release = threading.Event()
    error = ValueError("lookup failed")

    def lookup(*, body):
        entered.set()
        assert release.wait(5)
        raise error

    client.projects.post_project.side_effect = lookup
    observe, joined = _observe_request_waiters(state, 4)
    with observe, concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = [pool.submit(_compute_logger_metadata, project_name="project", state=state) for _ in range(4)]
        assert entered.wait(5)
        assert joined.wait(5)
        release.set()
        assert all(result.exception(5) is error for result in results)
    client.projects.post_project.assert_called_once()
    client.projects.post_project.side_effect = None
    client.projects.post_project.return_value = {"id": "project-id", "name": "project"}
    for _ in range(2):
        assert _compute_logger_metadata(project_name="project", state=state).project.id == "project-id"
    assert client.projects.post_project.call_count == 2


def test_old_project_failure_does_not_remove_replacement_after_reset(project_state):
    state, client = project_state
    entered = threading.Event()
    release = threading.Event()

    def lookup(*, body):
        entered.set()
        assert release.wait(5)
        raise ValueError("old failure")

    client.projects.post_project.side_effect = lookup
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(_compute_logger_metadata, project_name="project", state=state)
        assert entered.wait(5)
        state.copy_state(logger.login_to_state(api_key=logger.TEST_API_KEY))
        client.projects.post_project.side_effect = None
        client.projects.post_project.return_value = {"id": "new-id", "name": "project"}
        assert _compute_logger_metadata(project_name="project", state=state).project.id == "new-id"
        release.set()
        with pytest.raises(ValueError, match="old failure"):
            first.result(5)
    assert _compute_logger_metadata(project_name="project", state=state).project.id == "new-id"
    assert client.projects.post_project.call_count == 2


@pytest.mark.parametrize("invalidate", ["reset", "copy", "adapter"])
def test_project_cache_invalidated_by_login_context(project_state, invalidate):
    state, client = project_state
    _compute_logger_metadata(project_name="project", state=state)
    if invalidate == "reset":
        state.reset_login_info()
        state.login(api_key=logger.TEST_API_KEY)
    elif invalidate == "copy":
        state.copy_state(logger.login_to_state(api_key=logger.TEST_API_KEY))
    else:
        with patch.object(logger, "_state", state), patch.object(logger, "_http_adapter", None):
            logger.set_http_adapter(MagicMock())
    _compute_logger_metadata(project_name="project", state=state)
    assert client.projects.post_project.call_count == 2


def test_project_cache_lru_bound_and_state_isolation(project_state):
    state, client = project_state
    for index in range(1000):
        _compute_logger_metadata(project_name=str(index), state=state)
    _compute_logger_metadata(project_name="0", state=state)
    _compute_logger_metadata(project_name="1000", state=state)
    _compute_logger_metadata(project_name="0", state=state)
    assert client.projects.post_project.call_count == 1001
    _compute_logger_metadata(project_name="1", state=state)
    assert client.projects.post_project.call_count == 1002
    other = logger.login_to_state(api_key=logger.TEST_API_KEY)
    with patch.object(other, "api_client", return_value=client):
        _compute_logger_metadata(project_name="0", state=other)
    assert client.projects.post_project.call_count == 1003


def test_login_shares_cold_requests_and_preserves_forced_logins():
    state = BraintrustState()
    logged_in = logger.login_to_state(api_key=logger.TEST_API_KEY)
    entered = threading.Event()
    release = threading.Event()

    def login(**kwargs):
        entered.set()
        assert release.wait(5)
        return logged_in

    with patch.object(logger, "login_to_state", side_effect=login) as request:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            results = [pool.submit(state.login, api_key=logger.TEST_API_KEY) for _ in range(8)]
            assert entered.wait(5)
            release.set()
            for result in results:
                result.result(5)
        request.assert_called_once()
        state.login(api_key=logger.TEST_API_KEY)
        state.login(api_key=logger.TEST_API_KEY, force_login=True)
        state.login(api_key=logger.TEST_API_KEY, force_login=True)
        assert request.call_count == 3


@pytest.mark.parametrize(
    ("changed_param", "changed_value", "conflicts"),
    [
        pytest.param("api_key", "second", True, id="api-key"),
        pytest.param("org_name", "second", True, id="organization"),
        pytest.param("app_url", "https://second.example.com", True, id="app-url"),
        pytest.param("org_name", None, False, id="reuse-active-org"),
    ],
)
@pytest.mark.parametrize("force_login", [False, True], ids=["non-forced", "forced"])
def test_queued_login_requires_force_to_switch_credentials(
    changed_param, changed_value, conflicts, force_login, monkeypatch
):
    monkeypatch.delenv("BRAINTRUST_ORG_NAME", raising=False)
    state = BraintrustState()
    first_options = {"api_key": logger.TEST_API_KEY, "org_name": "first-org", "app_url": "https://first.example.com"}
    second_options = {**first_options, changed_param: changed_value}
    first_state = logger.login_to_state(**first_options)
    second_state = logger.login_to_state(
        api_key=logger.TEST_API_KEY, org_name=second_options["org_name"], app_url=second_options["app_url"]
    )
    second_state.login_token = second_options["api_key"]
    entered = threading.Event()
    release = threading.Event()

    def login(**options):
        if options == first_options:
            entered.set()
            assert release.wait(5)
            return first_state
        return second_state

    observe, joined = _observe_request_waiters(state, 2)
    with observe, patch.object(logger, "login_to_state", side_effect=login) as request:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(state.login, **first_options)
            assert entered.wait(5)
            second = pool.submit(state.login, **second_options, force_login=force_login)
            assert joined.wait(5)
            release.set()
            first.result(5)
            if force_login or not conflicts:
                second.result(5)
            else:
                with pytest.raises(Exception, match="force_login=True") as exc_info:
                    second.result(5)
                if changed_param == "api_key":
                    assert first_options["api_key"] not in str(exc_info.value)
                    assert changed_value not in str(exc_info.value)
        assert request.call_count == (2 if force_login else 1)
    expected = second_state if force_login else first_state
    assert (state.app_url, state.login_token, state.org_name) == (
        expected.app_url,
        expected.login_token,
        expected.org_name,
    )


def test_login_shares_failure_and_retries_later():
    state = BraintrustState()
    entered = threading.Event()
    release = threading.Event()
    error = ValueError("login failed")

    def fail(**kwargs):
        entered.set()
        assert release.wait(5)
        raise error

    with patch.object(logger, "login_to_state", side_effect=fail) as request:
        observe, joined = _observe_request_waiters(state, 4)
        with observe, concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = [pool.submit(state.login, api_key=logger.TEST_API_KEY) for _ in range(4)]
            assert entered.wait(5)
            assert joined.wait(5)
            release.set()
            for result in results:
                assert result.exception(5) is error
        request.assert_called_once()
    state.login(api_key=logger.TEST_API_KEY)
    assert state.logged_in


@pytest.mark.parametrize("force_login", [False, True], ids=["non-forced", "forced"])
def test_reset_cancels_pending_and_queued_logins(force_login):
    state = BraintrustState()
    old_state = logger.login_to_state(api_key=logger.TEST_API_KEY, org_name="old")
    new_state = logger.login_to_state(api_key=logger.TEST_API_KEY, org_name="new")
    entered = threading.Event()
    release = threading.Event()

    def blocked(**kwargs):
        entered.set()
        assert release.wait(5)
        return old_state

    observe, discarded = _observe_discard(state)
    with observe, patch.object(logger, "login_to_state", side_effect=blocked) as request:
        observe_waiters, joined = _observe_request_waiters(state, 2)
        with observe_waiters, concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(state.login, api_key=logger.TEST_API_KEY)
            assert entered.wait(5)
            queued = pool.submit(
                state.login, api_key=logger.TEST_API_KEY, org_name="queued-org", force_login=force_login
            )
            assert joined.wait(5)
            state.reset_login_info()
            for result in (first, queued):
                with pytest.raises(RuntimeError, match="cancelled by a reset"):
                    result.result(5)
            request.side_effect = None
            request.return_value = new_state
            state.login(api_key=logger.TEST_API_KEY)
            release.set()
            assert discarded.wait(5)
    assert state.org_name == "new"
    assert request.call_count == 2


@pytest.mark.parametrize("force_login", [False, True], ids=["non-forced", "forced"])
def test_failed_login_does_not_block_queued_login(force_login):
    state = BraintrustState()
    logged_in = logger.login_to_state(api_key=logger.TEST_API_KEY, org_name="retry-org")
    entered = threading.Event()
    release = threading.Event()

    def fail(**kwargs):
        entered.set()
        assert release.wait(5)
        raise ValueError("login failed")

    with patch.object(logger, "login_to_state") as request:

        def dispatch(**kwargs):
            return fail(**kwargs) if request.call_count == 1 else logged_in

        request.side_effect = dispatch
        observe, joined = _observe_request_waiters(state, 2)
        with observe, concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(state.login, api_key=logger.TEST_API_KEY)
            assert entered.wait(5)
            second = pool.submit(
                state.login, api_key=logger.TEST_API_KEY, org_name="retry-org", force_login=force_login
            )
            assert joined.wait(5)
            release.set()
            with pytest.raises(ValueError, match="login failed"):
                first.result(5)
            second.result(5)
    assert state.logged_in
    assert request.call_count == 2


def test_login_reset_during_credential_discovery():
    state = BraintrustState()

    def credentials(api_key):
        state.reset_login_info()
        return logger.TEST_API_KEY

    with patch.object(logger, "_require_api_key", side_effect=credentials):
        with pytest.raises(RuntimeError, match="cancelled by a reset"):
            state.login()
    assert not state.logged_in


def test_project_lookup_reset_before_client_capture(project_state):
    state, client = project_state
    with patch.object(state, "login", side_effect=state.reset_login_info):
        with pytest.raises(RuntimeError, match="cancelled by a login reset"):
            _compute_logger_metadata(project_name="project", state=state)
    client.projects.post_project.assert_not_called()


@pytest.mark.parametrize("kind", ["login", "project"])
def test_stalled_requests_timeout_and_allow_retry(project_state, monkeypatch, kind):
    state, client = project_state
    entered = threading.Event()
    release = threading.Event()

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        if kind == "login":
            return old_state
        return {"id": "stale-id", "name": "project"}

    if kind == "login":
        old_state = logger.login_to_state(api_key=logger.TEST_API_KEY, org_name="old")
        old_state._client = MagicMock()
        old_state._api_conn = MagicMock()
        old_state._app_conn = MagicMock()
        old_state._proxy_conn = MagicMock()
        state.reset_login_info()
        monkeypatch.setattr(logger, "_LOGIN_TIMEOUT_SECONDS", 0.5)
        target = patch.object(logger, "login_to_state", side_effect=blocked)
        invoke = lambda: state.login(api_key=logger.TEST_API_KEY)
    else:
        monkeypatch.setattr(logger, "_PROJECT_LOOKUP_TIMEOUT_GRACE_SECONDS", 0.03)
        monkeypatch.setattr(
            client.transport,
            "_get_request_policy",
            lambda mode: RetryPolicy(max_attempts=1, timeout=0.01, max_elapsed_time=0.02),
        )
        target = patch.object(client.projects, "post_project", side_effect=blocked)
        invoke = lambda: _compute_logger_metadata(project_name="project", state=state)
    observe, discarded = _observe_discard(state)
    with observe:
        with target:
            with pytest.raises(TimeoutError, match="timed out"):
                invoke()
            assert entered.is_set()
        if kind == "login":
            state.login(api_key=logger.TEST_API_KEY, org_name="new")
        else:
            assert invoke().project.id == "project-id"
        release.set()
        assert discarded.wait(5)
    if kind == "login":
        assert state.org_name == "new"
        old_state._client.close.assert_called_once()
        old_state._api_conn.close.assert_called_once()
        old_state._app_conn.close.assert_called_once()
        old_state._proxy_conn.close.assert_called_once()
    else:
        assert invoke().project.id == "project-id"
