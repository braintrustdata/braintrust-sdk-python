"""Tests for the invoke module, particularly init_function."""

import http.server
import inspect
import json
import threading
from unittest.mock import MagicMock, patch

import pytest
from braintrust import invoke_async
from braintrust.functions.invoke import init_function, invoke
from braintrust.logger import (
    TEST_API_KEY,
    _internal_get_global_state,
    _internal_reset_global_state,
    login,
    proxy_conn,
)


class TestInitFunction:
    """Tests for init_function."""

    def setup_method(self):
        """Reset state before each test."""
        _internal_reset_global_state()

    def teardown_method(self):
        """Clean up after each test."""
        _internal_reset_global_state()

    def test_init_function_disables_span_cache(self):
        """Test that init_function disables the span cache."""
        state = _internal_get_global_state()

        # Cache should be disabled by default (it's only enabled during evals)
        assert state.span_cache.disabled is True

        # Enable the cache (simulating what happens during eval)
        state.span_cache.start()
        assert state.span_cache.disabled is False

        # Call init_function
        f = init_function("test-project", "test-function")

        # Cache should now be disabled (init_function explicitly disables it)
        assert state.span_cache.disabled is True
        assert f.__name__ == "init_function-test-project-test-function-latest"

    def test_init_function_with_version(self):
        """Test that init_function creates a function with the correct name including version."""
        f = init_function("my-project", "my-scorer", version="v1")
        assert f.__name__ == "init_function-my-project-my-scorer-v1"

    def test_init_function_without_version_uses_latest(self):
        """Test that init_function uses 'latest' in name when version not specified."""
        f = init_function("my-project", "my-scorer")
        assert f.__name__ == "init_function-my-project-my-scorer-latest"

    def test_init_function_permanently_disables_cache(self):
        """Test that init_function permanently disables the cache (can't be re-enabled)."""
        state = _internal_get_global_state()

        # Enable the cache
        state.span_cache.start()
        assert state.span_cache.disabled is False

        # Call init_function
        init_function("test-project", "test-function")
        assert state.span_cache.disabled is True

        # Try to start again - should still be disabled because of explicit disable
        state.span_cache.start()
        assert state.span_cache.disabled is True


def _invoke_with_messages(messages):
    """Call invoke() with mocked proxy_conn; return the parsed request body."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {}
    mock_conn = MagicMock()
    mock_conn.post.return_value = mock_resp

    with (
        patch("braintrust.functions.invoke.login"),
        patch("braintrust.functions.invoke.get_span_parent_object") as mock_parent,
        patch("braintrust.functions.invoke.proxy_conn", return_value=mock_conn),
    ):
        mock_parent.return_value.export.return_value = "span-export"
        invoke(project_name="test-project", slug="test-fn", messages=messages)

    kwargs = mock_conn.post.call_args.kwargs
    assert "data" in kwargs, "invoke must use data= (bt_dumps) not json= (json.dumps) (see issue 38)"
    assert "json" not in kwargs
    data = kwargs["data"]
    assert isinstance(data, bytes), "body must be bytes so requests does not re-encode as Latin-1"
    return json.loads(data.decode("utf-8"))


def test_invoke_async_signature_matches_invoke():
    assert inspect.signature(invoke_async).parameters == inspect.signature(invoke).parameters


def test_invoke_serializes_openai_messages():
    openai_chat = pytest.importorskip("openai.types.chat")
    msg = openai_chat.ChatCompletionMessage(role="assistant", content="The answer is X.")
    parsed = _invoke_with_messages([msg])
    assert isinstance(parsed, dict) and parsed


def test_invoke_serializes_anthropic_messages():
    anthropic_types = pytest.importorskip("anthropic.types")
    msg = anthropic_types.Message(
        id="msg_123",
        type="message",
        role="assistant",
        content=[anthropic_types.TextBlock(type="text", text="The answer is X.")],
        model="claude-3-5-sonnet-20241022",
        stop_reason="end_turn",
        stop_sequence=None,
        usage=anthropic_types.Usage(input_tokens=10, output_tokens=20),
    )
    parsed = _invoke_with_messages([msg])
    assert isinstance(parsed, dict) and parsed


def test_invoke_serializes_google_messages():
    google_types = pytest.importorskip("google.genai.types")
    msg = google_types.Content(role="model", parts=[google_types.Part(text="The answer is X.")])
    parsed = _invoke_with_messages([msg])
    assert isinstance(parsed, dict) and parsed


@pytest.mark.vcr
def test_invoke_encodes_body_as_utf8_bytes(monkeypatch):
    """Regression test for BT-4620: non-Latin-1 Unicode must not be corrupted.

    When invoke() serializes the request body via bt_dumps() and passes it to
    requests.post(data=...), the body must be UTF-8 encoded bytes — not a str.
    Passing a str causes requests to re-encode with Latin-1, which raises
    UnicodeEncodeError (or silently corrupts data) for characters outside U+007F.

    Uses TEST_API_KEY to skip the HTTP login entirely, so the cassette only needs
    to capture the single POST to /function/invoke.  BRAINTRUST_PROXY_URL is
    cleared so the proxy URL is always the predictable test stub value
    (https://proxy.braintrust.ai) regardless of the local environment.
    """
    # Prevent local env overrides from changing the proxy URL used in the cassette.
    monkeypatch.delenv("BRAINTRUST_PROXY_URL", raising=False)
    monkeypatch.delenv("BRAINTRUST_API_URL", raising=False)
    _internal_reset_global_state()

    em_dash = "\u2014"  # — (U+2014) is outside Latin-1; triggers the bug when body is str
    result = invoke(
        project_name="test-project",
        slug="test-fn",
        input={"text": f"result {em_dash} excellent"},
        parent="",  # skip span-parent lookup; no extra HTTP call needed
        api_key=TEST_API_KEY,
    )
    assert result["output"] == f"result {em_dash} excellent"


@pytest.mark.asyncio
@pytest.mark.vcr
async def test_invoke_async_encodes_body_as_utf8_bytes(monkeypatch):
    """The async API returns the same decoded response as invoke()."""
    monkeypatch.delenv("BRAINTRUST_PROXY_URL", raising=False)
    monkeypatch.delenv("BRAINTRUST_API_URL", raising=False)
    _internal_reset_global_state()

    em_dash = "\u2014"
    result = await invoke_async(
        project_name="test-project",
        slug="test-fn",
        input={"text": f"result {em_dash} excellent"},
        parent="",
        api_key=TEST_API_KEY,
    )
    assert result["output"] == f"result {em_dash} excellent"


@pytest.fixture
def paused_sse_server(monkeypatch):
    """Serve an SSE response that pauses after its first event.

    A local server is needed because a cassette replays the whole body at once,
    which hides when each event becomes readable.
    """
    resume = threading.Event()
    body_finished = threading.Event()

    class PausedSSEHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            pass

        def _write_chunk(self, data):
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self._write_chunk(b'event: text_delta\ndata: "first"\n\n')
            resume.wait(timeout=2)
            body_finished.set()
            self._write_chunk(b'event: text_delta\ndata: "second"\n\n')
            self._write_chunk(b"event: done\ndata: \n\n")
            self._write_chunk(b"")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), PausedSSEHandler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()

    monkeypatch.setenv("BRAINTRUST_PROXY_URL", f"http://127.0.0.1:{server.server_address[1]}")
    _internal_reset_global_state()
    login(api_key=TEST_API_KEY)
    # A real login does this too; the test API key skips it.
    proxy_conn().make_long_lived()

    yield resume, body_finished

    resume.set()
    server.shutdown()
    server.server_close()
    _internal_reset_global_state()


def test_invoke_stream_yields_chunks_before_response_finishes(paused_sse_server):
    resume, body_finished = paused_sse_server

    chunks = iter(invoke(function_id="fn", stream=True, parent="", api_key=TEST_API_KEY))

    assert next(chunks).data == "first"
    assert not body_finished.is_set()

    resume.set()
    assert [chunk.data for chunk in chunks] == ["second"]


@pytest.mark.asyncio
async def test_invoke_async_stream_yields_chunks_before_response_finishes(paused_sse_server):
    resume, body_finished = paused_sse_server

    stream = await invoke_async(function_id="fn", stream=True, parent="", api_key=TEST_API_KEY)

    assert (await anext(stream)).data == "first"
    assert not body_finished.is_set()

    resume.set()
    assert [chunk.data async for chunk in stream] == ["second"]
