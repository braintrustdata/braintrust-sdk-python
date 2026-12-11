import asyncio

import pytest
from braintrust.devserver.cors import check_origin, create_cors_middleware


@pytest.mark.parametrize(
    "origin",
    [
        "https://www.braintrust.dev",
        "https://www.braintrustdata.com",
        "https://build.preview.braintrust.dev",
        "https://nested.build-123.preview.braintrust.dev",
    ],
)
def test_builtin_origins(origin):
    assert check_origin(origin)


@pytest.mark.parametrize(
    "origin",
    [
        "https://preview.braintrust.dev",
        "https://.preview.braintrust.dev",
        "https://build.preview.braintrust.dev.example.com",
        "https://build.preview.braintrust.dev:8443",
        "http://build.preview.braintrust.dev",
        "null",
    ],
)
def test_disallowed_origins(origin):
    assert not check_origin(origin)


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
def test_configured_origins(monkeypatch, host):
    monkeypatch.setenv("WHITELISTED_ORIGIN", f"http://{host}:3000")
    monkeypatch.setenv("BRAINTRUST_APP_URL", "https://app.example.com:8443")
    assert check_origin(f"http://{host}:3000")
    assert check_origin("https://app.example.com:8443")
    assert not check_origin(f"http://{host}:3001")
    assert not check_origin("https://app.example.com")


@pytest.mark.parametrize(
    ("configured", "origin"),
    [
        ("https://bt.corp.example/", "https://bt.corp.example"),
        ("https://bt.corp.example:443", "https://bt.corp.example"),
        ("https://BT.Corp.Example/app", "https://bt.corp.example"),
        ("https://user:secret@bt.corp.example/path?token=abc#x", "https://bt.corp.example"),
        ("http://localhost:80/", "http://localhost"),
        ("https://app.example.com:8443/", "https://app.example.com:8443"),
        ("http://[::1]:3000/", "http://[::1]:3000"),
    ],
)
@pytest.mark.parametrize("source", ["app_url", "BRAINTRUST_APP_URL", "WHITELISTED_ORIGIN"])
def test_configured_url_matches_its_origin(monkeypatch, source, configured, origin):
    monkeypatch.delenv("BRAINTRUST_APP_URL", raising=False)
    monkeypatch.delenv("WHITELISTED_ORIGIN", raising=False)
    if source == "app_url":
        assert check_origin(origin, app_url=configured)
    else:
        monkeypatch.setenv(source, configured)
        assert check_origin(origin)


@pytest.mark.parametrize("configured", ["https://bt.corp.example:443/", "https://bt.corp.example:8443"])
def test_configured_url_rejects_other_origins(configured):
    assert not check_origin("https://bt.corp.example:444", app_url=configured)
    assert not check_origin("http://bt.corp.example", app_url=configured)
    assert not check_origin("https://other.example", app_url=configured)


@pytest.mark.parametrize(
    "configured", ["not a url", "ftp://bt.corp.example", "https://bt.corp.example:99999", "https://"]
)
def test_unparseable_configured_url_allows_nothing(configured):
    assert not check_origin("https://bt.corp.example", app_url=configured)


@pytest.mark.parametrize(
    "origin",
    [
        "null",
        "https://app.example.com/",
        "https://app.example.com?",
        "https://app.example.com#",
        "https://app.example.com:",
        "https://app.example.com:65536",
        "https://user@app.example.com",
        "https://app\\name.example.com",
        "https://app.example.com\t",
    ],
)
def test_malformed_configured_origins(monkeypatch, origin):
    monkeypatch.setenv("WHITELISTED_ORIGIN", origin)
    assert not check_origin(origin)


@pytest.mark.parametrize("method", ["GET", "OPTIONS"])
@pytest.mark.parametrize(
    "origins",
    [
        [b"https://build.preview.braintrust.dev:invalid"],
        [b"\xff"],
        [b"https://www.braintrustdata.com", b"https://www.braintrust.dev"],
    ],
    ids=["invalid-port", "non-ascii", "duplicate"],
)
def test_middleware_does_not_reflect_invalid_origin(method, origins):
    async def app(scope, receive, send):
        if scope["method"] == "OPTIONS":
            raise AssertionError("OPTIONS requests should be handled by the CORS middleware")
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    middleware = create_cors_middleware()(app)
    messages = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "method": method,
        "headers": [(b"origin", origin) for origin in origins],
    }
    if method == "OPTIONS":
        scope["headers"].append((b"access-control-request-method", b"POST"))

    asyncio.run(middleware(scope, receive, send))

    response_start = next(message for message in messages if message["type"] == "http.response.start")
    headers = dict(response_start["headers"])
    assert response_start["status"] == 200
    assert b"access-control-allow-origin" not in headers
    assert b"access-control-allow-credentials" not in headers
