"""Authentication tests for the devserver's protected endpoints.

These drive the real Starlette app and its real authentication middleware;
nothing in the auth path is mocked. Every request here is rejected before any
network call, so no cassette is needed.
"""

import asyncio
from collections.abc import Iterator

import pytest
from braintrust.logger import TEST_API_KEY
from braintrust.test_helpers import has_devserver_installed


if not has_devserver_installed():
    pytest.skip("Devserver dependencies not installed (requires .[cli])", allow_module_level=True)

from braintrust import Evaluator
from braintrust.devserver import cache
from braintrust.devserver.server import create_app
from braintrust.framework import _evals
from starlette.testclient import TestClient


ORG = "some-customer-org"


def _evaluator() -> Evaluator:
    return Evaluator(
        project_name="auth-test-project",
        eval_name="auth-test-eval",
        data=lambda: [{"input": "a", "expected": "a"}],
        task=lambda input: input,
        scores=[],
        experiment_name=None,
        metadata=None,
    )


@pytest.fixture(autouse=True)
def _clean_state() -> Iterator[None]:
    _evals.clear()
    cache._login_cache.cache.clear()
    cache._login_cache.access_order.clear()
    yield
    _evals.clear()
    cache._login_cache.cache.clear()
    cache._login_cache.access_order.clear()


def _client(org_name: str | None = None) -> TestClient:
    return TestClient(create_app([_evaluator()], org_name=org_name))


TEST_CREDENTIAL_HEADERS = [
    pytest.param({"x-bt-auth-token": TEST_API_KEY}, id="x-bt-auth-token"),
    pytest.param({"authorization": f"Bearer {TEST_API_KEY}"}, id="authorization-bearer"),
    pytest.param({"authorization": f"bearer {TEST_API_KEY}"}, id="authorization-bearer-lowercase"),
    pytest.param({"authorization": TEST_API_KEY}, id="authorization-raw"),
]


@pytest.mark.parametrize("auth_headers", TEST_CREDENTIAL_HEADERS)
@pytest.mark.parametrize("allowed_org", [None, ORG], ids=["default-config", "org-restricted"])
def test_list_rejects_test_credentials(auth_headers, allowed_org):
    client = _client(org_name=allowed_org)

    response = client.get("/list", headers={**auth_headers, "x-bt-org-name": ORG})

    assert response.status_code == 401
    assert "auth-test-eval" not in response.text


@pytest.mark.parametrize("auth_headers", TEST_CREDENTIAL_HEADERS)
def test_eval_rejects_test_credentials(auth_headers):
    client = _client()

    response = client.post(
        "/eval",
        headers={**auth_headers, "x-bt-org-name": ORG},
        json={"name": "auth-test-eval", "data": {"data": [{"input": "a"}]}},
    )

    assert response.status_code == 401


def test_list_rejects_test_credentials_on_repeated_requests():
    client = _client()
    headers = {"x-bt-auth-token": TEST_API_KEY, "x-bt-org-name": ORG}

    for _ in range(3):
        response = client.get("/list", headers=headers)
        assert response.status_code == 401

    # A rejected credential must never be cached as a logged-in state.
    assert cache._login_cache.cache == {}


@pytest.mark.parametrize(
    "token", [TEST_API_KEY, f"{TEST_API_KEY}\n", f"  {TEST_API_KEY}  "], ids=["exact", "newline", "padded"]
)
def test_cached_login_rejects_test_credentials_without_caching(token):
    with pytest.raises(ValueError, match="[Tt]est"):
        asyncio.run(cache.cached_login(token, "https://www.braintrust.dev", org_name=ORG))

    assert cache._login_cache.cache == {}


def test_list_rejects_org_name_without_token():
    response = _client().get("/list", headers={"x-bt-org-name": ORG})

    assert response.status_code == 401


@pytest.mark.parametrize("token", ["null", "NULL"])
def test_list_rejects_null_token(token):
    response = _client().get("/list", headers={"x-bt-auth-token": token, "x-bt-org-name": ORG})

    assert response.status_code == 401


def test_list_rejects_disallowed_org_before_login():
    client = _client(org_name="other-org")

    response = client.get("/list", headers={"x-bt-auth-token": TEST_API_KEY, "x-bt-org-name": ORG})

    assert response.status_code == 403
