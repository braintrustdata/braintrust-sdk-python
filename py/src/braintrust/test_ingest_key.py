"""Ingest key tests against a local data plane, so they cover the requests that are really sent."""

import base64
import datetime
import json
import logging
import threading
import uuid
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import braintrust
import pytest
from braintrust import Attachment, logger
from braintrust.api import _ingest_key
from braintrust.api._ingest_key import IngestKey, IngestKeyError, parse_ingest_key
from braintrust.api._transport import RetryRequestExceptionsAdapter
from braintrust.api.client import BraintrustClient
from braintrust.logger import BraintrustState, LazyValue, _compute_logger_metadata, init_logger
from braintrust.span_identifier_v3 import SpanObjectTypeV3
from braintrust.span_identifier_v4 import SpanComponentsV4
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


TRACE_ID = "0af7651916cd43dd8448eb211c80319c"
SPAN_ID = "b7ad6b7169203331"
TRACEPARENT = f"00-{TRACE_ID}-{SPAN_ID}-01"
_Response = tuple[int, dict[str, str], bytes]


class _Handler(BaseHTTPRequestHandler):
    server: "_DataPlane"

    def _handle(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        request = {
            "method": self.command,
            "path": self.path,
            "headers": {k.lower(): v for k, v in self.headers.items()},
            "bytes": len(body),
            "rows": json.loads(body).get("rows", []) if body else [],
            "body": json.loads(body) if body else {},
        }
        with self.server.lock:
            self.server.requests.append(request)
        response = self.server.respond(request)
        if response is None:
            self.close_connection = True
            return
        status, headers, payload = response
        self.send_response(status)
        for name, value in {"Content-Length": str(len(payload)), **headers}.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(payload)

    do_GET = do_POST = _handle

    def log_message(self, *_args):
        pass


class _DataPlane(ThreadingHTTPServer):
    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []
        self.respond: Callable[[dict[str, Any]], _Response | None] = lambda _request: (200, {}, b"{}")
        self.url = f"http://127.0.0.1:{self.server_port}"

    def ingest_key(self, path: str = "/ingest") -> str:
        # Pauses belong to the credential, so every test uses its own.
        return f"http://bt-ik-{uuid.uuid4().hex}@127.0.0.1:{self.server_port}{path}"

    @property
    def rows(self) -> list[dict[str, Any]]:
        return [row for request in self.requests for row in request["rows"]]


@pytest.fixture
def data_plane(monkeypatch):
    monkeypatch.setenv("BRAINTRUST_DISABLE_ATEXIT_FLUSH", "1")
    # Keep partial batches queued until an explicit flush.
    monkeypatch.setenv("BRAINTRUST_FLUSH_DELAY_MS", "600000")
    # A proxy would change the headers that this server receives.
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    for name in ("BRAINTRUST_API_KEY", "BRAINTRUST_INGEST_KEY", "BRAINTRUST_API_URL", "BRAINTRUST_ORG_NAME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(logger, "_http_adapter", None)
    # `init_test_logger` in other tests replaces this function permanently.
    monkeypatch.setattr(logger, "_compute_logger_metadata", _compute_logger_metadata)
    monkeypatch.setattr(_ingest_key, "_warnings", set())
    with _DataPlane() as server:
        threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        # Any control plane request would show up as a request to this server.
        monkeypatch.setenv("BRAINTRUST_APP_URL", server.url)
        logger._state = BraintrustState()
        yield server
        server.shutdown()


def _log_and_flush(instance: logger.Logger, *inputs: Any) -> None:
    for value in inputs:
        instance.log(input=value)
    instance.flush()


def _end_pause(credential: str, seconds: float) -> None:
    key = parse_ingest_key(credential)
    if key in _ingest_key._pause_deadlines:
        _ingest_key._pause_deadlines[key] -= seconds


class TestCredentials:
    def test_parses_the_url_without_changing_the_endpoint(self):
        key = parse_ingest_key(" https://bt-ik-abc@api.example.com:8443/prefix/ingest?region=eu%20west#x\n")
        assert key == IngestKey(token="bt-ik-abc", url="https://api.example.com:8443/prefix/ingest?region=eu%20west#x")
        assert "bt-ik-abc" not in repr(key)

    @pytest.mark.parametrize("credential", ["sk-abc", "https://example.com/ingest", "https://user:pw@example.com"])
    def test_other_credentials_are_not_ingest_keys(self, credential):
        assert parse_ingest_key(credential) is None

    @pytest.mark.parametrize(
        "credential",
        ["bt-ik-secret", "bt-ik-secret@example.com/ingest", "https://bt-ik-secret@/ingest", "https://bt-ik-@h/"],
    )
    @pytest.mark.parametrize("source", ["api_key", "ingest_key", "BRAINTRUST_API_KEY", "BRAINTRUST_INGEST_KEY"])
    def test_malformed_ingest_keys_are_rejected_locally(self, data_plane, monkeypatch, credential, source):
        options = {}
        if source.startswith("BRAINTRUST"):
            monkeypatch.setenv(source, credential)
        else:
            options[source] = credential
            # A lower-priority source must not replace the invalid credential.
            monkeypatch.setenv("BRAINTRUST_INGEST_KEY", data_plane.ingest_key())
        for call in (init_logger, braintrust.login):
            with pytest.raises(ValueError, match="full ingest key URL") as exc_info:
                call(**options)
            assert "secret" not in str(exc_info.value)
        assert data_plane.requests == []

    @pytest.mark.parametrize("value", ["sk-regular", ""])
    def test_ingest_key_option_rejects_other_credentials(self, data_plane, monkeypatch, value):
        monkeypatch.setenv("BRAINTRUST_API_KEY", "sk-ambient")
        with pytest.raises(ValueError, match="ingest_key must be a full ingest key URL"):
            init_logger(ingest_key=value)

    def test_ingest_key_environment_variable_rejects_other_credentials(self, data_plane, monkeypatch):
        monkeypatch.setenv("BRAINTRUST_INGEST_KEY", "sk-regular")
        with pytest.raises(ValueError, match="BRAINTRUST_INGEST_KEY must be a full ingest key URL"):
            init_logger()

    def test_credential_order(self, data_plane, monkeypatch, tmp_path):
        keys = {
            name: data_plane.ingest_key(f"/{name}") for name in ("api_key", "ingest_key", "env", "file", "env_ingest")
        }
        monkeypatch.chdir(tmp_path)

        def used(**options: str) -> str:
            _log_and_flush(init_logger(state=BraintrustState(), **options), "a")
            return data_plane.requests[-1]["path"]

        monkeypatch.setenv("BRAINTRUST_INGEST_KEY", keys["env_ingest"])
        assert used() == "/env_ingest"
        (tmp_path / ".env.braintrust").write_text(f"BRAINTRUST_API_KEY={keys['file']}\n")
        assert used() == "/file"
        monkeypatch.setenv("BRAINTRUST_API_KEY", keys["env"])
        assert used() == "/env"
        assert used(ingest_key=keys["ingest_key"]) == "/ingest_key"
        assert used(ingest_key=keys["ingest_key"], api_key=keys["api_key"]) == "/api_key"

    def test_missing_credential_error_mentions_every_source(self, data_plane, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ValueError) as exc_info:
            braintrust.login()
        for source in ("api_key", "BRAINTRUST_API_KEY", ".env.braintrust", "ingest_key", "BRAINTRUST_INGEST_KEY"):
            assert source in str(exc_info.value)

    def test_different_credential_needs_force_login(self, data_plane):
        init_logger(ingest_key=data_plane.ingest_key())
        with pytest.raises(Exception, match="force_login=True") as exc_info:
            init_logger(ingest_key=data_plane.ingest_key())
        assert "bt-ik-" not in str(exc_info.value)


class TestRequests:
    @pytest.mark.parametrize("path", ["/ingest", "/logs3", "/custom/events?region=eu"])
    def test_only_posts_logs_to_the_url_in_the_key(self, data_plane, monkeypatch, path):
        monkeypatch.setenv("BRAINTRUST_API_KEY", "sk-ambient")
        monkeypatch.setenv("BRAINTRUST_API_URL", "http://127.0.0.1:1")
        credential = data_plane.ingest_key(path)
        instance = init_logger(project="ignored", project_id="ignored", ingest_key=credential)
        _log_and_flush(instance, "question")

        [request] = data_plane.requests
        assert (request["method"], request["path"]) == ("POST", path)
        assert request["headers"]["authorization"] == f"Bearer {parse_ingest_key(credential).token}"
        assert request["headers"]["host"] == f"127.0.0.1:{data_plane.server_port}"
        # Everything else is set by the HTTP client and needs no preflight permission.
        assert set(request["headers"]) == {
            "host",
            "user-agent",
            "accept-encoding",
            "accept",
            "connection",
            "content-type",
            "content-length",
            "authorization",
        }
        [row] = request["rows"]
        assert row["input"] == "question"
        assert row["log_id"] == "g"
        assert "project_id" not in row

    def test_netrc_does_not_replace_the_token(self, data_plane, monkeypatch, tmp_path):
        (tmp_path / "netrc").write_text("machine 127.0.0.1 login user password secret\n")
        monkeypatch.setenv("NETRC", str(tmp_path / "netrc"))
        _log_and_flush(init_logger(ingest_key=data_plane.ingest_key()), "a")
        assert data_plane.requests[0]["headers"]["authorization"].startswith("Bearer bt-ik-")

    def test_redirects_are_not_followed(self, data_plane):
        data_plane.respond = lambda _request: (302, {"Location": f"{data_plane.url}/elsewhere"}, b"")
        _log_and_flush(init_logger(ingest_key=data_plane.ingest_key()), "a")
        assert [r["path"] for r in data_plane.requests] == ["/ingest"]

    def test_unsupported_operations_fail_locally(self, data_plane, monkeypatch):
        credential = data_plane.ingest_key()
        instance = init_logger(ingest_key=credential)
        monkeypatch.setenv("BRAINTRUST_API_KEY", credential)
        state = instance.state
        operations = [
            lambda: instance.project,
            lambda: instance.id,
            lambda: instance.org_id,
            state.api_client,
            state.app_conn,
            lambda: state.api_conn().get_json("version"),
            lambda: state.proxy_conn().post("function/invoke"),
            state.user_info,
            lambda: braintrust.init(project="p"),
            lambda: braintrust.init(project="p", experiment="e", open=True),
            lambda: braintrust.init_dataset(project="p"),
            lambda: braintrust.load_prompt(project="p", slug="s").id,
            lambda: braintrust.load_parameters(project="p", slug="s"),
            lambda: braintrust.invoke(project_name="p", slug="s"),
            BraintrustClient,
        ]
        for operation in operations:
            with pytest.raises(IngestKeyError, match="only support logging"):
                operation()
        assert data_plane.requests == []

    @pytest.mark.parametrize("custom_state", [False, True])
    def test_links_report_that_they_are_unsupported(self, data_plane, monkeypatch, custom_state):
        monkeypatch.setenv("BRAINTRUST_ORG_NAME", "org")
        state = BraintrustState() if custom_state else None
        span = init_logger(ingest_key=data_plane.ingest_key(), project="p", state=state).start_span()
        for link in (span.link(), span.permalink(), braintrust.permalink(span.export())):
            assert "links-not-supported-with-ingest-keys" in link

    def test_custom_adapter_does_not_retry(self, data_plane):
        data_plane.respond = lambda _request: (503, {}, b"")
        retrying = [
            HTTPAdapter(max_retries=Retry(total=3, status_forcelist=[503], allowed_methods=None, backoff_factor=0)),
            RetryRequestExceptionsAdapter(base_num_retries=3, backoff_factor=0),
        ]
        instance = init_logger(ingest_key=data_plane.ingest_key())
        for index, adapter in enumerate(retrying, 1):
            braintrust.set_http_adapter(adapter)
            _log_and_flush(instance, "a")
            assert len(data_plane.requests) == index
        # A dropped connection must not be retried either.
        data_plane.respond = lambda _request: None
        _log_and_flush(instance, "a")
        assert len(data_plane.requests) == 3
        assert retrying[0].max_retries.total == 3
        assert retrying[1].base_num_retries == 3


class TestRows:
    def test_removes_blocked_fields_only_at_the_top_level(self, data_plane):
        instance = init_logger(ingest_key=data_plane.ingest_key())
        blocked = [
            *("project_id", "experiment_id", "dataset_id", "prompt_session_id", "function_data"),
            *("comment", "comments", "_is_standalone_comment", "audit_data", "_self_audit_data", "user_id"),
            *("_audit_metadata", "_bt_internal_override_pagination_key", "_bt_internal_override_xact_id"),
            *("_async_scoring_state", "_async_scoring_control", "_row_ref"),
        ]
        payload = {name: "kept" for name in (*blocked, "log_id")}
        row = {"id": "row", "span_id": "s", "root_span_id": "r", "span_parents": ["p"], "metadata": payload}
        instance.state.global_bg_logger().log(
            LazyValue(lambda: {**row, "log_id": "x", **{name: None for name in blocked}}, use_mutex=False)
        )
        instance.flush()
        assert data_plane.rows == [{**row, "log_id": "g"}]

    def test_feedback_is_dropped_with_one_warning(self, data_plane, caplog):
        instance = init_logger(ingest_key=data_plane.ingest_key())
        span = instance.start_span(name="span")
        with caplog.at_level(logging.WARNING, logger="braintrust"):
            span.log_feedback(scores={"quality": 1})
            instance.log_feedback(id=span.id, scores={"quality": 1}, comment="great")
        span.end()
        instance.flush()

        [row] = data_plane.rows
        assert row["id"] == span.id
        assert "scores" not in row
        assert sum("Feedback is not supported" in record.message for record in caplog.records) == 1

    def test_feedback_from_before_the_login_does_not_merge_into_spans(self, data_plane, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        instance = init_logger()
        span = instance.start_span(name="span")
        span.log_feedback(scores={"quality": 1}, comment="great")
        monkeypatch.setenv("BRAINTRUST_INGEST_KEY", data_plane.ingest_key())
        instance.flush()

        [row] = data_plane.rows
        assert row["id"] == span.id
        assert "scores" not in row

    def test_attachments_are_not_uploaded(self, data_plane):
        instance = init_logger(ingest_key=data_plane.ingest_key())
        attachment = Attachment(data=b"data", filename="a.txt", content_type="text/plain")
        _log_and_flush(instance, {"file": attachment})
        [row] = data_plane.rows
        assert row["input"] == {"file": attachment.reference}

    def test_update_span_logs_to_the_loggers_state(self, data_plane):
        state = BraintrustState()
        instance = init_logger(ingest_key=data_plane.ingest_key(), state=state, set_current=False)
        instance.update_span(id="row", output="new")
        instance.flush()
        [row] = data_plane.rows
        assert row == {"id": "row", "output": "new", "_is_merge": True, "log_id": "g"}


class TestBatches:
    @pytest.mark.parametrize("batch_size,limit", [("2000", 1000), ("50", 50)])
    def test_row_limit(self, data_plane, monkeypatch, batch_size, limit):
        monkeypatch.setenv("BRAINTRUST_DEFAULT_BATCH_SIZE", batch_size)
        instance = init_logger(ingest_key=data_plane.ingest_key())
        # A full batch can flush between a span's input and its end time. Flush both together.
        monkeypatch.setattr(instance.state.global_bg_logger(), "sync_flush", True)
        _log_and_flush(instance, *range(1001))
        assert max(len(r["rows"]) for r in data_plane.requests) == limit
        assert sorted(row["input"] for row in data_plane.rows) == list(range(1001))

    def test_byte_limit_counts_utf8_bytes_and_omits_oversized_rows(self, data_plane, monkeypatch):
        monkeypatch.setenv("BRAINTRUST_MAX_REQUEST_SIZE", str(100 * 1024 * 1024))
        instance = init_logger(ingest_key=data_plane.ingest_key())
        _log_and_flush(instance, "中" * 1_000_000, "中" * 2_000_000, "中" * 1_000_000, "small")
        assert len(data_plane.requests) == 2
        assert max(r["bytes"] for r in data_plane.requests) <= 5 * 1024 * 1024
        assert sorted(len(row["input"]) for row in data_plane.rows) == [5, 1_000_000, 1_000_000]

    def test_text_that_utf8_cannot_encode_is_escaped(self, data_plane):
        _log_and_flush(init_logger(ingest_key=data_plane.ingest_key()), "中\ud83d", "中")
        assert [row["input"] for row in data_plane.rows] == ["中\ud83d", "中"]

    def test_byte_limit_includes_the_envelope_and_can_be_lowered(self, data_plane, monkeypatch):
        credential = data_plane.ingest_key()

        def send(limit: int | None, *ids: str) -> list[int]:
            if limit is not None:
                monkeypatch.setenv("BRAINTRUST_MAX_REQUEST_SIZE", str(limit))
            instance = init_logger(ingest_key=credential, state=BraintrustState())
            for id in ids:
                instance.state.global_bg_logger().log(LazyValue(lambda id=id: {"id": id}, use_mutex=False))
            data_plane.requests.clear()
            instance.flush()
            return sorted(r["bytes"] for r in data_plane.requests)

        [both] = send(None, "a", "b")
        [one] = send(None, "a")
        assert send(both, "a", "b") == [both]
        assert send(both - 1, "a", "b") == [one, one]
        assert send(one, "a") == [one]
        assert send(one - 1, "a") == []


class TestFailures:
    @pytest.mark.parametrize(
        "response",
        [
            None,
            (400, {}, b""),
            (403, {}, b""),
            (403, {}, b'{"reason": "other", "message": "not origin_not_allowed"}'),
            (403, {}, b'["origin_not_allowed"]'),
            (413, {}, b""),
            (429, {"Retry-After": "soon"}, b""),
            (503, {}, b""),
            (401, {"Retry-After": "0"}, b""),
        ],
    )
    def test_failed_batches_are_dropped_without_retry_or_pause(self, data_plane, response):
        data_plane.respond = lambda request: response if request["rows"][0]["input"] == "a" else (200, {}, b"{}")
        instance = init_logger(ingest_key=data_plane.ingest_key())
        _log_and_flush(instance, "a", "a")
        _log_and_flush(instance, "b")
        assert [[row["input"] for row in r["rows"]] for r in data_plane.requests] == [["a", "a"], ["b"]]

    @pytest.mark.parametrize(
        "status,retry_after,body,seconds",
        [
            (401, None, b"", 60),
            (401, "soon", b"", 60),
            (401, "10", b"", 10),
            (403, None, b'{"reason": "origin_not_allowed"}', 60),
            (403, "15", b'{"reason": "origin_not_allowed"}', 15),
            (403, "15", b"", 15),
            (503, "date", b"", 120),
        ],
    )
    def test_pauses_and_then_sends_only_new_events(self, data_plane, status, retry_after, body, seconds):
        if retry_after == "date":
            date = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=seconds)
            retry_after = date.strftime("%a, %d %b %Y %H:%M:%S GMT")
        headers = {"Retry-After": retry_after} if retry_after else {}
        data_plane.respond = lambda _request: (status, headers, body)
        credential = data_plane.ingest_key()
        instance = init_logger(ingest_key=credential)
        _log_and_flush(instance, "a")
        data_plane.respond = lambda _request: (200, {}, b"{}")

        _end_pause(credential, seconds - 5)
        _log_and_flush(instance, "b")
        # The pause belongs to the credential, so logging in again doesn't end it.
        braintrust.login(ingest_key=credential, force_login=True)
        _log_and_flush(instance, "c")
        assert [row["input"] for row in data_plane.rows] == ["a"]

        _end_pause(credential, 5)
        _log_and_flush(instance, "d")
        assert [row["input"] for row in data_plane.rows] == ["a", "d"]

    def test_a_later_response_does_not_shorten_the_pause(self, data_plane, monkeypatch):
        monkeypatch.setenv("BRAINTRUST_DEFAULT_BATCH_SIZE", "1")
        both_sent, long_pause_set = threading.Barrier(2), threading.Event()

        def respond(request):
            both_sent.wait(10)
            if request["rows"][0]["input"] == "short":
                long_pause_set.wait(10)
                return 429, {"Retry-After": "10"}, b""
            return 429, {"Retry-After": "60"}, b""

        data_plane.respond = respond
        credential = data_plane.ingest_key()
        key = parse_ingest_key(credential)
        conn = _ingest_key.IngestKeyConnection(key)

        def send(name: str) -> None:
            with pytest.raises(RuntimeError, match="429"):
                conn.send_logs(json.dumps({"rows": [{"input": name}]}).encode())

        threads = {name: threading.Thread(target=send, args=(name,)) for name in ("long", "short")}
        for thread in threads.values():
            thread.start()
        threads["long"].join(10)
        deadline = _ingest_key._pause_deadlines[key]
        long_pause_set.set()
        threads["short"].join(10)
        assert len(data_plane.requests) == 2
        assert _ingest_key._pause_deadlines[key] == deadline

    def test_a_new_key_can_send_while_the_old_one_is_paused(self, data_plane):
        key_a, key_b = data_plane.ingest_key("/a"), data_plane.ingest_key("/b")
        data_plane.respond = lambda request: (401 if request["path"] == "/a" else 200, {}, b"")
        instance = init_logger(ingest_key=key_a)
        _log_and_flush(instance, 1)
        braintrust.login(ingest_key=key_b, force_login=True)
        _log_and_flush(instance, 2)
        braintrust.login(ingest_key=key_a, force_login=True)
        _log_and_flush(instance, 3)
        assert [r["path"] for r in data_plane.requests] == ["/a", "/b"]


class TestTracePropagation:
    @pytest.mark.parametrize("receiver", ["default", "standalone", "other-current", "global"])
    def test_api_key_receiver_keeps_trace_without_destination(self, data_plane, monkeypatch, receiver):
        options = _use_api_key(data_plane, monkeypatch, "option")
        if receiver == "other-current":
            init_logger(project="other", **options)
        project = "configured" if receiver in ("standalone", "other-current") else None
        instance = init_logger(project=project, set_current=project is None, **options)
        start_span = braintrust.start_span if receiver == "global" else instance.start_span
        context = braintrust.extract_trace_context({"traceparent": TRACEPARENT, "tracestate": "vendor=1"})
        with start_span(name="child", parent=context) as child:
            assert child.inject()["tracestate"] == "vendor=1"
        instance.flush()
        [row] = data_plane.rows
        assert row["project_id"] == f"id-of-{project or 'Global'}"
        assert (row["root_span_id"], row["span_parents"]) == (TRACE_ID, [SPAN_ID])

    @pytest.mark.parametrize(
        "destination", ["project_id:other", "project_name:other", "experiment_id:other", "bad", None]
    )
    @pytest.mark.parametrize("start_from", ["logger", "global"])
    def test_continues_the_trace_without_the_received_destination(self, data_plane, destination, start_from):
        instance = init_logger(project="configured", ingest_key=data_plane.ingest_key())
        baggage = ["vendor=a%2Fb"] + ([f"braintrust.parent={destination}"] if destination else [])
        context = braintrust.extract_trace_context(
            {"traceparent": TRACEPARENT, "tracestate": "vendor=1", "baggage": ",".join(baggage)}
        )
        start_span = instance.start_span if start_from == "logger" else braintrust.start_span
        with start_span(name="handler", parent=context) as span:
            carrier = span.inject({"Baggage": "vendor=a%2Fb,braintrust.parent=project_id:other"})
            only_parent = span.inject({"Baggage": "braintrust.parent=project_id:other"})
            child = span.start_span(name="child")
            child.end()
        instance.flush()

        assert carrier == {
            "traceparent": f"00-{TRACE_ID}-{span.span_id}-01",
            "tracestate": "vendor=1",
            "baggage": "vendor=a%2Fb",
        }
        assert set(only_parent) == {"traceparent", "tracestate"}
        rows = {row["span_attributes"]["name"]: row for row in data_plane.rows}
        assert rows["handler"]["span_parents"] == [SPAN_ID]
        assert rows["child"]["span_parents"] == [span.span_id]
        assert {row["root_span_id"] for row in rows.values()} == {TRACE_ID}
        assert all("project_id" not in row and "experiment_id" not in row for row in rows.values())

    def test_exports_keep_the_parent_but_no_destination(self, data_plane):
        credential = data_plane.ingest_key()
        instance = init_logger(project="configured", project_id="configured-id", ingest_key=credential)
        parent = instance.start_span(name="parent")
        exported = parent.export()
        for slug in (exported, instance.export()):
            components = SpanComponentsV4.from_str(slug)
            assert components.object_id is None
            assert components.compute_object_metadata_args == {"project_name": None, "project_id": None}
        with braintrust.start_span(name="child", parent=exported):
            pass
        instance.flush()
        rows = {row["span_attributes"]["name"]: row for row in data_plane.rows}
        assert rows["child"]["span_parents"] == [parent.span_id]
        assert rows["child"]["root_span_id"] == parent.root_span_id

    def test_custom_state_does_not_use_the_global_login(self, data_plane, monkeypatch):
        monkeypatch.setenv("BRAINTRUST_API_KEY", "sk-ambient")
        state = BraintrustState()
        instance = init_logger(ingest_key=data_plane.ingest_key(), state=state, set_current=False)
        slug = SpanComponentsV4(
            SpanObjectTypeV3.EXPERIMENT, object_id="e", row_id="r", span_id=SPAN_ID, root_span_id=TRACE_ID
        ).to_str()
        for parent in (slug, {"traceparent": TRACEPARENT}):
            braintrust.start_span(name="span", parent=parent, state=state).end()
        instance.flush()
        assert [r["path"] for r in data_plane.requests] == ["/ingest"]
        assert [(row["root_span_id"], row["span_parents"]) for row in data_plane.rows] == [(TRACE_ID, [SPAN_ID])] * 2


def _slug_without_project(fields: dict[str, Any]) -> str:
    # Encoded by hand, because `to_str()` only writes the null values.
    payload = {**fields, "row_id": "row", "span_id": SPAN_ID, "root_span_id": TRACE_ID}
    return base64.b64encode(bytes([4, SpanObjectTypeV3.PROJECT_LOGS.value, 0]) + json.dumps(payload).encode()).decode()


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({"compute_object_metadata_args": {"project_name": None, "project_id": None}}, id="null-values"),
        pytest.param({"compute_object_metadata_args": {"project_id": None}}, id="one-null-value"),
        pytest.param({"compute_object_metadata_args": {}}, id="empty"),
        pytest.param({}, id="missing"),
    ],
)
class TestParentWithoutProject:
    @pytest.mark.parametrize("start_from", ["logger", "span", "global"])
    def test_ingest_key_logger_uses_the_project_of_the_key(self, data_plane, fields, start_from):
        instance = init_logger(project="configured", ingest_key=data_plane.ingest_key())
        start_span = {
            "logger": instance.start_span,
            "span": instance.start_span(name="other").start_span,
            "global": braintrust.start_span,
        }[start_from]
        span = start_span(name="child", parent=_slug_without_project(fields))
        span.end()
        braintrust.update_span(_slug_without_project(fields), output="updated")
        instance.flush()

        assert {(r["method"], r["path"]) for r in data_plane.requests} == {("POST", "/ingest")}
        assert all(row["log_id"] == "g" and "project_id" not in row for row in data_plane.rows)
        [child] = [row for row in data_plane.rows if row["id"] == span.id]
        assert (child["root_span_id"], child["span_parents"]) == (TRACE_ID, [SPAN_ID])
        assert [row["output"] for row in data_plane.rows if row["id"] == "row"] == ["updated"]

    @pytest.mark.parametrize("key_source", ["environment", "option"])
    @pytest.mark.parametrize("configured_project", [None, "configured"])
    @pytest.mark.parametrize("start_from", ["logger", "span", "global", "traced"])
    def test_api_key_logger_uses_its_own_project(
        self, data_plane, monkeypatch, fields, start_from, configured_project, key_source
    ):
        options = _use_api_key(data_plane, monkeypatch, key_source)
        instance = init_logger(project=configured_project, **options)
        start_span = {
            "logger": instance.start_span,
            # Created on demand, because its login would hide a parent that can't log in.
            "span": lambda **kwargs: instance.start_span(name="other").start_span(**kwargs),
            "global": braintrust.start_span,
            "traced": lambda **kwargs: braintrust.traced(**kwargs)(braintrust.current_span)(),
        }[start_from]
        child = start_span(name="child", parent=_slug_without_project(fields))
        exported = SpanComponentsV4.from_str(child.export())
        assert exported.compute_object_metadata_args == {
            "project_name": configured_project or "Global",
            "project_id": None,
        }
        assert (exported.row_id, exported.root_span_id) == (child.id, TRACE_ID)
        baggage = child.inject().get("baggage")
        assert baggage == (configured_project and f"braintrust.parent=project_name%3A{configured_project}")
        child.end()
        instance.flush()

        expected_id = f"id-of-{configured_project or 'Global'}"
        assert {row["project_id"] for row in data_plane.rows} == {expected_id}
        [row] = [row for row in data_plane.rows if row["id"] == child.id]
        assert (row["root_span_id"], row["span_parents"]) == (TRACE_ID, [SPAN_ID])
        assert SpanComponentsV4.from_str(child.export()).object_id == expected_id

    @pytest.mark.parametrize("key_source", ["environment", "option"])
    @pytest.mark.parametrize("configured_project", [None, "configured"])
    @pytest.mark.parametrize("operation", ["update", "resume", "permalink"])
    def test_exported_span_uses_the_project_of_the_current_logger(
        self, data_plane, monkeypatch, fields, operation, configured_project, key_source
    ):
        options = _use_api_key(data_plane, monkeypatch, key_source)
        instance = init_logger(project=configured_project, **options)
        exported = _slug_without_project(fields)
        expected_id = f"id-of-{configured_project or 'Global'}"
        if operation == "permalink":
            link = braintrust.permalink(exported)
            assert link == f"{data_plane.url}/app/org/object?object_type=project_logs&object_id={expected_id}&id=row"
            return
        if operation == "update":
            braintrust.update_span(exported, output="updated")
        else:
            resumed = logger._internal_resume_span(exported)
            assert SpanComponentsV4.from_str(resumed.export()).compute_object_metadata_args == {
                "project_name": configured_project or "Global",
                "project_id": None,
            }
            resumed.log(output="updated")
        instance.flush()

        [row] = data_plane.rows
        assert (row["project_id"], row["id"], row["output"]) == (expected_id, "row", "updated")
        assert (row["span_id"], row["root_span_id"]) == (SPAN_ID, TRACE_ID)

    def test_global_functions_without_a_current_logger_use_the_global_project(self, data_plane, monkeypatch, fields):
        _use_api_key(data_plane, monkeypatch)
        init_logger(project="configured", set_current=False)
        braintrust.start_span(name="child", parent=_slug_without_project(fields)).end()
        braintrust.update_span(_slug_without_project(fields), output="updated")
        braintrust.flush()
        assert [row["project_id"] for row in data_plane.rows] == ["id-of-Global"] * 2

    def test_custom_states_only_use_their_own_logger(self, data_plane, monkeypatch, fields):
        _use_api_key(data_plane, monkeypatch)
        state, other_state = BraintrustState(), BraintrustState()
        init_logger(project="configured", state=state)
        for options in ({}, {"state": state}, {"state": other_state}):
            braintrust.start_span(name="child", parent=_slug_without_project(fields), **options).end()
        state.flush()
        assert [row["project_id"] for row in data_plane.rows] == ["id-of-configured"] * 2
        other_state.flush()
        assert [row["project_id"] for row in data_plane.rows[2:]] == ["id-of-Global"]


def _use_api_key(
    data_plane: _DataPlane, monkeypatch: pytest.MonkeyPatch, key_source: str = "environment"
) -> dict[str, str]:
    """Return the `init_logger` options that pass the key."""

    def respond(request: dict[str, Any]) -> _Response:
        body = {}
        if request["path"] == "/api/apikey/login":
            body = {"org_info": [{"id": "org-id", "name": "org", "api_url": data_plane.url}]}
        elif request["path"] == "/v1/project":
            name = request["body"]["name"]
            body = {"id": f"id-of-{name}", "name": name}
        return 200, {"Content-Type": "application/json"}, json.dumps(body).encode()

    data_plane.respond = respond
    if key_source == "option":
        return {"api_key": "sk-regular"}
    monkeypatch.setenv("BRAINTRUST_API_KEY", "sk-regular")
    return {}


def test_parent_that_names_another_project_is_rejected(data_plane, monkeypatch):
    monkeypatch.setenv("BRAINTRUST_NUM_RETRIES", "0")
    monkeypatch.setenv("BRAINTRUST_SYNC_FLUSH", "1")
    _use_api_key(data_plane, monkeypatch)
    instance = init_logger(project="configured")
    parent = _slug_without_project({"compute_object_metadata_args": {"project_name": "other", "project_id": None}})
    instance.start_span(name="child", parent=parent).end()
    with pytest.raises(Exception, match="constructing records") as exc_info:
        instance.flush()
    assert "id-of-configured and provided id id-of-other" in str(exc_info.value.__cause__)
    assert data_plane.rows == []


def test_saved_exports_keep_the_default_project_after_switching_loggers(data_plane, monkeypatch):
    _use_api_key(data_plane, monkeypatch)
    instance = init_logger()
    span = instance.start_span(name="original")
    saved_logger, saved_span = instance.export(), span.export()
    span.end()
    instance.flush()

    other = init_logger(project="other")
    braintrust.update_span(saved_span, output="updated")
    braintrust.start_span(name="another", parent=saved_logger).end()
    other.flush()
    assert [row["project_id"] for row in data_plane.rows] == ["id-of-Global"] * 3
    assert [row["id"] for row in data_plane.rows if row.get("output") == "updated"] == [span.id]


def test_permalink_of_an_unflushed_span_keeps_the_project_of_its_logger(data_plane, monkeypatch):
    _use_api_key(data_plane, monkeypatch)
    span = init_logger().start_span(name="a")
    init_logger(project="configured")
    assert "object_id=id-of-Global&" in span.permalink()


def test_api_key_login_replaces_an_ingest_key(data_plane):
    instance = init_logger(ingest_key=data_plane.ingest_key())
    _log_and_flush(instance, "a")
    replacement = init_logger(project="p", project_id="id", api_key=logger.TEST_API_KEY, force_login=True)
    assert replacement.id == "id"
    exported = SpanComponentsV4.from_str(replacement.export())
    assert exported.compute_object_metadata_args == {"project_name": "p", "project_id": "id"}
