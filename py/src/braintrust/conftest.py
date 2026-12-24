import json
import os
import sys
from importlib.util import find_spec
from unittest.mock import MagicMock

import pytest
from braintrust import _test_cassette_usage, _test_trace_forwarding
from braintrust.framework2 import ProjectIdCache


# Record cassette reads when check-unused-cassettes.py is collecting usage.
_test_cassette_usage.install()


def pytest_configure(config):
    # Send memory-logger spans to Braintrust when BRAINTRUST_TEST_TRACES_API_KEY is set.
    _test_trace_forwarding.install(config)


def _skip_reason(report) -> str:
    longrepr = report.longrepr
    return longrepr[2] if isinstance(longrepr, tuple) and len(longrepr) == 3 else str(longrepr)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.skipped and not hasattr(report, "wasxfail"):
        _test_cassette_usage.record_skip(item.path, item.nodeid, _skip_reason(report))


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    # Whole modules skipped at collection (e.g. importorskip) never reach makereport.
    outcome = yield
    report = outcome.get_result()
    if report.skipped:
        _test_cassette_usage.record_skip(collector.path, report.nodeid, _skip_reason(report))


def _patch_vcr_aiohttp_stubs():
    """Fill gaps in VCR.py's aiohttp response stubs.

    Cassettes store gzip-compressed response bodies (from Accept-Encoding: gzip).
    VCR's httpx stubs handle decompression, but the aiohttp stubs return raw gzip
    bytes, causing UnicodeDecodeError. Fix: decompress gzip in text() and read().

    VCR.py 8.5.0 (the last Python 3.10 release) also omits raw_headers, which
    aiobotocore requires. Populate them as newer VCR.py releases do.
    """
    try:
        from vcr.stubs import aiohttp_stubs
    except ImportError:
        return

    if getattr(aiohttp_stubs.MockClientResponse, "_bt_patched", False):
        return

    import gzip

    def _decompress_body(body):
        """Decompress gzip body if needed."""
        if body and body[:2] == b"\x1f\x8b":
            return gzip.decompress(body)
        return body

    async def patched_text(self, encoding="utf-8", errors="strict"):
        return _decompress_body(self._body).decode(encoding, errors=errors)

    aiohttp_stubs.MockClientResponse.text = patched_text

    async def patched_read(self):
        return _decompress_body(self._body)

    aiohttp_stubs.MockClientResponse.read = patched_read

    original_build_response = aiohttp_stubs.build_response

    def patched_build_response(vcr_request, vcr_response, history):
        response = original_build_response(vcr_request, vcr_response, history)
        # Reading raw_headers first would cache the missing value in aiohttp.
        if response._raw_headers is None:
            response._raw_headers = tuple(
                (name.encode("utf-8", "surrogateescape"), value.encode("utf-8", "surrogateescape"))
                for name, value in response.headers.items()
            )
        return response

    aiohttp_stubs.build_response = patched_build_response
    aiohttp_stubs.MockClientResponse._bt_patched = True


_patch_vcr_aiohttp_stubs()


def _skip_missing_pyreqwest_adapter(monkeypatch):
    if find_spec("pyreqwest") is None:
        # VCR probes this optional adapter for every cassette. Cache the missing
        # adapter so Windows takes VCR's ImportError path without an import lock.
        monkeypatch.setitem(sys.modules, "pyreqwest.compatibility.httpx", None)


@pytest.fixture(scope="session", autouse=True)
def _patch_vcr_pyreqwest_import():
    with pytest.MonkeyPatch.context() as monkeypatch:
        if sys.platform == "win32":
            _skip_missing_pyreqwest_adapter(monkeypatch)
        yield


@pytest.fixture
def mock_project_ids():
    mock = MagicMock(spec=ProjectIdCache)
    mock.get.return_value = "project-123"
    mock.get_by_name.return_value = "project-123"
    return mock


@pytest.fixture(autouse=True)
def override_app_url_for_tests():
    """
    Temporarily override BRAINTRUST_APP_URL to production URL for consistent test behavior.

    This fixture ensures that tests always use the production URL (https://www.braintrust.dev)
    regardless of the local development environment settings. This prevents test failures
    when BRAINTRUST_APP_URL is set to localhost for development.
    """
    original_app_url = os.environ.get("BRAINTRUST_APP_URL")
    original_app_public_url = os.environ.get("BRAINTRUST_APP_PUBLIC_URL")

    # Set to production URL for consistent test behavior
    os.environ["BRAINTRUST_APP_URL"] = "https://www.braintrust.dev"
    if "BRAINTRUST_APP_PUBLIC_URL" in os.environ:
        del os.environ["BRAINTRUST_APP_PUBLIC_URL"]

    try:
        yield
    finally:
        # Restore original environment variables
        if original_app_url is not None:
            os.environ["BRAINTRUST_APP_URL"] = original_app_url
        elif "BRAINTRUST_APP_URL" in os.environ:
            del os.environ["BRAINTRUST_APP_URL"]

        if original_app_public_url is not None:
            os.environ["BRAINTRUST_APP_PUBLIC_URL"] = original_app_public_url


@pytest.fixture(autouse=True)
def setup_braintrust():
    os.environ.setdefault("GOOGLE_API_KEY", os.getenv("GEMINI_API_KEY", "your_google_api_key_here"))
    os.environ.setdefault("OPENAI_API_KEY", "sk-test-dummy-api-key-for-vcr-tests")
    os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-test-dummy-api-key-for-vcr-tests")
    os.environ.setdefault("MISTRAL_API_KEY", "mistral-test-dummy-api-key-for-vcr-tests")
    os.environ.setdefault("TYPESAFE_API_KEY", "typesafe-test-dummy-api-key-for-vcr-tests")
    os.environ.setdefault("ELEVENLABS_API_KEY", "elevenlabs-test-dummy-api-key-for-vcr-tests")
    os.environ.setdefault("CO_API_KEY", os.getenv("COHERE_API_KEY", "co-test-dummy-api-key-for-vcr-tests"))
    os.environ.setdefault("COHERE_API_KEY", os.getenv("CO_API_KEY", "co-test-dummy-api-key-for-vcr-tests"))


@pytest.fixture(autouse=True)
def reset_braintrust_state():
    """Reset all Braintrust global state after each test."""
    yield
    from braintrust import logger

    logger._state = logger.BraintrustState()


_SENSITIVE_RESPONSE_HEADERS = {
    "openai-organization",
    "openai-project",
    "set-cookie",
}


def _scrub_sensitive_response_headers(response):
    """Remove sensitive provider headers before writing a cassette."""
    response["headers"] = {
        name: value
        for name, value in response.get("headers", {}).items()
        if name.lower() not in _SENSITIVE_RESPONSE_HEADERS
    }
    return response


def sanitize_generated_images(response):
    """Keep image response metadata while replacing generated PNGs with a tiny PNG."""
    response = _scrub_sensitive_response_headers(response)
    body = response.get("body", {}).get("string")
    if not body:
        return response
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return response
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        return response
    tiny_png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="
    changed = False
    for image in payload["data"]:
        if isinstance(image, dict) and isinstance(image.get("b64_json"), str):
            image["b64_json"] = tiny_png
            changed = True
    if changed:
        encoded = json.dumps(payload)
        response["body"]["string"] = encoded.encode() if isinstance(body, bytes) else encoded
        for name in response.get("headers", {}):
            if name.lower() == "content-length":
                response["headers"][name] = [str(len(encoded.encode()))]
    return response


_SANITIZED_AUDIO = "<sanitized audio>"


def _replace_input_audio_data(value) -> bool:
    changed = False
    if isinstance(value, dict):
        audio = value.get("input_audio")
        if isinstance(audio, dict) and isinstance(audio.get("data"), str) and audio["data"] != _SANITIZED_AUDIO:
            audio["data"] = _SANITIZED_AUDIO
            changed = True
        for item in value.values():
            changed = _replace_input_audio_data(item) or changed
    elif isinstance(value, list):
        for item in value:
            changed = _replace_input_audio_data(item) or changed
    return changed


def sanitize_input_audio(request):
    """Replace base64 ``input_audio.data`` in JSON request bodies with a placeholder."""
    body = request.body
    if not body:
        return request
    if isinstance(body, (dict, list)):
        _replace_input_audio_data(body)
        return request
    try:
        payload = json.loads(body)
    except (TypeError, ValueError, UnicodeDecodeError):
        return request
    if _replace_input_audio_data(payload):
        encoded = json.dumps(payload, separators=(",", ":"))
        request.body = encoded.encode() if isinstance(body, bytes) else encoded
    return request


def get_vcr_config():
    """
    Get VCR configuration for recording/playing back HTTP interactions.

    In CI, use "none" to fail if cassette is missing.
    Locally, use "once" to record new cassettes if they don't exist.
    """
    record_mode = "none" if (os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS")) else "once"
    return {
        "record_mode": record_mode,
        "decode_compressed_response": True,
        "filter_headers": [
            "authorization",
            "Authorization",
            "openai-organization",
            "openai-project",
            "cookie",
            "Cookie",
            "x-api-key",
            "api-key",
            "openai-api-key",
            "x-goog-api-key",
            "x-bt-auth-token",
            "x-amz-security-token",
            "x-amz-date",
            "x-amz-content-sha256",
            "amz-sdk-invocation-id",
            "amz-sdk-request",
            "x-amzn-bedrock-api-key",
            "xi-api-key",
        ],
        "before_record_request": sanitize_input_audio,
        "before_record_response": _scrub_sensitive_response_headers,
    }


@pytest.fixture(scope="session")
def vcr_config():
    """Pytest fixture wrapper for get_vcr_config()."""
    return get_vcr_config()


@pytest.fixture
def vcr_cassette_name(request):
    """Name of the VCR cassette, overridable with ``@pytest.mark.vcr(cassette_name=...)``.

    pytest-vcr forwards marker kwargs to vcrpy as config and ignores
    ``cassette_name``, so without this override tests that share a cassette
    silently record and replay their own.
    """
    marker = request.node.get_closest_marker("vcr")
    if marker and "cassette_name" in marker.kwargs:
        return marker.kwargs["cassette_name"]
    if request.cls:
        return f"{request.cls.__name__}.{request.node.name}"
    return request.node.name
