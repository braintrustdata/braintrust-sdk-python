"""Tests for forwarding test-suite spans to Braintrust (``_test_trace_forwarding``).

Each test runs a real inner pytest session with ``pytester`` and a forwarder
whose sender records the rows instead of sending them, so nothing here talks
to Braintrust.
"""

import contextlib
import json
import os
import socket
import textwrap
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from braintrust import _test_trace_forwarding as forwarding
from braintrust import logger
from braintrust.bt_json import bt_safe_deep_copy
from braintrust.logger import Attachment
from braintrust.span_customizer import _StrippedSpanExportData
from braintrust.util import LazyValue


pytest_plugins = ["pytester"]

INNER_PREAMBLE = """\
import subprocess
import sys
import os
import textwrap

import pytest
from braintrust import logger
from braintrust.logger import Attachment
from braintrust.test_helpers import init_test_exp, init_test_logger


@pytest.fixture
def memory_logger():
    with logger._internal_with_memory_background_logger() as bgl:
        yield bgl
    logger._state.current_experiment = None
"""


@pytest.fixture(autouse=True)
def forwarding_env(monkeypatch):
    monkeypatch.setenv(forwarding.RUN_ID_ENV, "run-123")
    for name in (
        forwarding.SPOOL_DIR_ENV,
        forwarding.TEST_TOKEN_ENV,
        forwarding.PARENT_PID_ENV,
        "GITHUB_STEP_SUMMARY",
    ):
        monkeypatch.delenv(name, raising=False)


def _run(pytester, body, sender=None, **outcomes):
    sent = []

    def record(rows):
        sent.append(rows)
        return forwarding.SendResult(url="https://example.test/p/sdk-python-tests/logs")

    forwarder = forwarding.TraceForwarder("unused-api-key", sender=sender or record)
    pytester.makepyfile(test_inner=INNER_PREAMBLE + textwrap.dedent(body))
    result = pytester.runpytest("-p", "no:cacheprovider", plugins=[forwarder])
    result.assert_outcomes(**outcomes)
    return result, sent


def _roots(rows):
    return {row["span_attributes"]["name"].split("::")[-1]: row for row in rows if row["span_parents"] is None}


def _span(rows, name):
    """The start row for the span with this name."""
    return next(row for row in rows if row.get("span_attributes", {}).get("name") == name)


def _span_rows(rows, name):
    """All rows (start and merges) for the span with this name."""
    span_id = _span(rows, name)["span_id"]
    return [row for row in rows if row["span_id"] == span_id]


def _with_input(rows, name):
    return next(row for row in _span_rows(rows, name) if "input" in row)


def test_each_test_becomes_a_trace_under_a_root_span(pytester):
    _, sent = _run(
        pytester,
        """
        def test_nested(memory_logger):
            project_logger = init_test_logger("inner-project")
            with project_logger.start_span(name="outer") as outer:
                with outer.start_span(name="inner") as inner:
                    inner.log(input={"q": 1}, output="a")
            assert len(memory_logger.pop()) == 2

        def test_no_spans():
            pass

        def test_fails_without_spans():
            assert False, "boom"
        """,
        passed=2,
        failed=1,
    )

    assert len(sent) == 1
    rows = sent[0]
    roots = _roots(rows)
    assert set(roots) == {"test_nested", "test_fails_without_spans"}

    root = roots["test_nested"]
    assert root["span_attributes"] == {"name": "test_inner.py::test_nested", "type": "task"}
    assert root["scores"] == {"passed": 1}
    assert root["tags"] == ["passed"]
    assert root["metadata"]["run_id"] == "run-123"
    assert root["metadata"]["test_nodeid"] == "test_inner.py::test_nested"
    assert root["output"] == {"outcome": "passed", "span_count": 2}
    assert root["metrics"]["start"] <= root["metrics"]["end"]

    trace_id = root["root_span_id"]
    spans = [row for row in rows if row["root_span_id"] == trace_id and row is not root]
    assert len(spans) == 5  # Two span starts, one log merge, two end merges.
    outer, inner = _span(spans, "outer"), _span(spans, "inner")
    assert outer["span_parents"] == [root["span_id"]]
    assert inner["span_parents"] == [outer["span_id"]]
    for row in spans:
        # Row ids are remapped to fresh UUIDs, like any SDK-logged row, so fixed ids in tests
        # can't collide across runs; every write to a span keeps one id so updates merge.
        assert str(uuid.UUID(row["id"])) == row["id"]
        # Fake object ids are stripped; the sender adds the real project's.
        assert not set(forwarding._OBJECT_ID_KEYS) & set(row)
        assert forwarding._LOGGED_AT_KEY not in row
    assert str(uuid.UUID(root["id"])) == root["id"]
    assert len({row["id"] for row in _span_rows(spans, "inner")}) == 1

    failed = roots["test_fails_without_spans"]
    assert failed["scores"] == {"passed": 0}
    assert failed["tags"] == ["failed"]
    assert "boom" in failed["error"]
    assert failed["output"] == {"outcome": "failed", "span_count": 0}


def test_experiment_rows_are_rehomed_with_the_test_trace(pytester):
    _, sent = _run(
        pytester,
        """
        def test_experiment(memory_logger):
            experiment = init_test_exp("inner-experiment", "inner-project")
            experiment.log(input="x", output="y", scores={"score": 1})
            assert memory_logger.pop()[0]["experiment_id"] == "inner-experiment"
        """,
        passed=1,
    )

    rows = sent[0]
    root = _roots(rows)["test_experiment"]
    spans = [row for row in rows if row is not root]
    assert spans
    for row in spans:
        assert "experiment_id" not in row
        assert row["span_parents"] == [root["span_id"]]
        assert row["root_span_id"] == root["root_span_id"]
    assert any(row.get("output") == "y" for row in spans)


def test_rows_are_copied_before_memory_logger_mutates_them(pytester):
    _, sent = _run(
        pytester,
        """
        def test_attachment(memory_logger):
            project_logger = init_test_logger("inner-project")
            attachment = Attachment(data=b"hello", filename="hello.txt", content_type="text/plain")
            with project_logger.start_span(name="with-attachment") as span:
                span.log(input={"file": attachment}, output="done")
            # flush() swaps attachments for references and pop() merges rows in place.
            memory_logger.flush()
            (row,) = memory_logger.pop()
            assert row["input"]["file"]["type"] == "braintrust_attachment"
            assert row["output"] == "done"
        """,
        passed=1,
    )

    rows = sent[0]
    # pop() folds later merges into the start row in place; the forwarded copy predates that.
    assert "output" not in _span(rows, "with-attachment")
    attachment = _with_input(rows, "with-attachment")["input"]["file"]
    assert isinstance(attachment, Attachment)
    assert attachment.data == b"hello"


def test_subprocess_spans_are_forwarded_with_the_test(pytester):
    _, sent = _run(
        pytester,
        '''
        CHILD = """
        from braintrust import logger
        from braintrust.logger import Attachment
        from braintrust.test_helpers import init_test_logger

        with logger._internal_with_memory_background_logger() as memory_logger:
            project_logger = init_test_logger("child-project")
            attachment = Attachment(data=b"from child", filename="child.txt", content_type="text/plain")
            with project_logger.start_span(name="child-span") as span:
                span.log(input={"file": attachment})
            assert memory_logger.pop()
        """

        def test_runs_child():
            subprocess.run([sys.executable, "-c", textwrap.dedent(CHILD)], check=True)
        ''',
        passed=1,
    )

    rows = sent[0]
    root = _roots(rows)["test_runs_child"]
    child = _span(rows, "child-span")
    assert child["span_parents"] == [root["span_id"]]
    assert child["root_span_id"] == root["root_span_id"]
    attachment = _with_input(rows, "child-span")["input"]["file"]
    assert isinstance(attachment, Attachment)
    assert attachment.data == b"from child"
    assert attachment.reference["filename"] == "child.txt"


def test_forwarded_spans_are_masked_like_the_logger_would_send_them(pytester):
    _, sent = _run(
        pytester,
        """
        import braintrust

        def redact(value):
            if isinstance(value, str):
                return value.replace("secret", "REDACTED")
            if isinstance(value, dict):
                return {k: redact(v) for k, v in value.items()}
            return value

        def broken(value):
            if value == "safe":
                return value
            raise TypeError("hidden detail")

        def test_pops(memory_logger):
            braintrust.set_masking_function(redact)
            try:
                with init_test_logger("inner-project").start_span(name="parent", input={"q": "a secret query"}) as span:
                    with span.start_span(name="child") as child:
                        child.log(output={"response": "secret data"})
                assert memory_logger.pop()
            finally:
                braintrust.set_masking_function(None)

        def test_never_pops(memory_logger):
            # Masking is cleared before the test ends, so only the logger's setting
            # while the span was logged can mask it.
            braintrust.set_masking_function(redact)
            try:
                with init_test_logger("inner-project").start_span(name="unpopped") as span:
                    span.log(input="secret input")
            finally:
                braintrust.set_masking_function(None)

        def test_masking_fails(memory_logger):
            braintrust.set_masking_function(broken)
            try:
                with init_test_logger("inner-project").start_span(name="broken") as span:
                    span.log(input="hidden input", output="safe")
                assert memory_logger.pop()
            finally:
                braintrust.set_masking_function(None)
        """,
        passed=3,
    )

    rows = sent[0]
    spans = [row for row in rows if row["span_parents"] is not None]
    assert "secret" not in repr(spans) and "hidden" not in repr(spans)
    assert _with_input(rows, "parent")["input"] == {"q": "a REDACTED query"}
    assert next(row["output"] for row in _span_rows(rows, "child") if "output" in row) == {"response": "REDACTED data"}
    assert _with_input(rows, "unpopped")["input"] == "REDACTED input"
    broken = _with_input(rows, "broken")
    assert broken["input"] == "ERROR: Failed to mask field 'input' - TypeError"
    assert broken["output"] == "safe"
    assert not any(forwarding._LOGGED_AT_KEY in row for row in spans)


def test_subprocess_spans_are_masked_before_spooling(pytester):
    _, sent = _run(
        pytester,
        '''
        CHILD = """
        import braintrust
        from braintrust import logger
        from braintrust.test_helpers import init_test_logger

        with logger._internal_with_memory_background_logger() as memory_logger:
            braintrust.set_masking_function(lambda value: "MASKED" if value == "secret" else value)
            with init_test_logger("child-project").start_span(name="child-span") as span:
                span.log(input="secret")
            assert memory_logger.pop()
        """

        def test_runs_child():
            subprocess.run([sys.executable, "-c", textwrap.dedent(CHILD)], check=True)
        ''',
        passed=1,
    )

    assert _with_input(sent[0], "child-span")["input"] == "MASKED"


def test_send_failure_is_reported_without_failing_the_run(pytester):
    def fail(rows):
        raise RuntimeError("braintrust is down")

    result, _ = _run(
        pytester,
        """
        def test_logs(memory_logger):
            with init_test_logger("inner-project").start_span(name="span"):
                pass
        """,
        sender=fail,
        passed=1,
    )

    assert result.ret == 0
    result.stdout.fnmatch_lines(["*braintrust test traces: forwarding failed: braintrust is down*"])


def test_success_is_reported_and_added_to_the_github_step_summary(pytester, monkeypatch, tmp_path):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("NOX_CURRENT_SESSION", "test_openai(latest)")

    result, _ = _run(
        pytester,
        """
        def test_logs(memory_logger):
            with init_test_logger("inner-project").start_span(name="span"):
                pass
        """,
        passed=1,
    )

    result.stdout.fnmatch_lines(["*braintrust test traces: sent 1 tests (3 rows)*metadata.run_id = 'run-123'*"])
    text = summary.read_text()
    assert "test_openai(latest)" in text
    assert "https://example.test/p/sdk-python-tests/logs" in text


def test_nothing_is_sent_when_no_test_logs_spans(pytester):
    _, sent = _run(pytester, "def test_plain():\n    pass\n", passed=1)
    assert sent == []


def test_install_is_a_noop_without_an_api_key(pytestconfig, monkeypatch):
    monkeypatch.delenv(forwarding.API_KEY_ENV, raising=False)
    assert forwarding.install(pytestconfig) is None


def test_install_child_is_a_noop_outside_a_forwarding_session(monkeypatch):
    assert forwarding.install_child() is False
    # The forwarding parent itself must not also act as a child.
    monkeypatch.setenv(forwarding.SPOOL_DIR_ENV, "/tmp/unused")
    monkeypatch.setenv(forwarding.TEST_TOKEN_ENV, "token")
    monkeypatch.setenv(forwarding.PARENT_PID_ENV, str(os.getpid()))
    assert forwarding.install_child() is False


def test_git_sha_prefers_the_pr_head_over_the_github_merge_commit(monkeypatch):
    # On pull_request events GITHUB_SHA is a temporary merge commit, so CI passes the PR head.
    monkeypatch.setenv("GITHUB_SHA", "merge-commit-sha")
    monkeypatch.setenv(forwarding.GIT_SHA_ENV, "pr-head-sha")
    assert forwarding._session_metadata("run")["git_sha"] == "pr-head-sha"

    monkeypatch.delenv(forwarding.GIT_SHA_ENV)
    assert forwarding._session_metadata("run")["git_sha"] == "merge-commit-sha"


def test_spans_with_uncaptured_parents_attach_to_the_test_root(pytester):
    _, sent = _run(
        pytester,
        """
        import braintrust
        from braintrust.span_identifier_v3 import SpanComponentsV3, SpanObjectTypeV3

        def test_remote_parent(memory_logger):
            init_test_logger("inner-project")
            remote = SpanComponentsV3(
                object_type=SpanObjectTypeV3.PROJECT_LOGS,
                object_id="inner-project",
                row_id="remote-row",
                span_id="0123456789abcdef",
                root_span_id="abcdef0123456789abcdef0123456789",
            )
            with braintrust.start_span(name="under-remote", parent=remote.to_str()) as span:
                with span.start_span(name="nested"):
                    pass
        """,
        passed=1,
    )

    rows = sent[0]
    root = _roots(rows)["test_remote_parent"]
    under_remote, nested = _span(rows, "under-remote"), _span(rows, "nested")
    # The remote parent was never logged, so the span hangs off the test root instead.
    for row in _span_rows(rows, "under-remote"):
        assert row["span_parents"] == [root["span_id"]]
    assert nested["span_parents"] == [under_remote["span_id"]]


def test_test_only_attachments_are_forwarded_as_references(pytester):
    _, sent = _run(
        pytester,
        """
        from braintrust.test_helpers import DataclassAttachment

        def test_fake_attachment(memory_logger):
            with init_test_logger("inner-project").start_span(name="fake-attachment") as span:
                span.log(output=DataclassAttachment("fake-key"))
        """,
        passed=1,
    )

    output = next(row for row in _span_rows(sent[0], "fake-attachment") if "output" in row)["output"]
    assert output == {
        "type": "braintrust_attachment",
        "key": "fake-key",
        "filename": "file.txt",
        "content_type": "text/plain",
    }


def test_attachment_upload_failures_are_collected_not_raised():
    from braintrust.logger import ExternalAttachment
    from braintrust.test_helpers import DataclassAttachment

    external = ExternalAttachment(url="s3://bucket/key", filename="file.pdf", content_type="application/pdf")
    # DataclassAttachment.upload() always raises.
    errors = forwarding._upload_attachments([external, DataclassAttachment("fake-key")])
    assert len(errors) == 1
    assert errors[0].startswith("file.txt: ")


def test_attachment_upload_failures_are_reported_with_the_success_line(pytester):
    result, _ = _run(
        pytester,
        """
        def test_logs(memory_logger):
            with init_test_logger("inner-project").start_span(name="span"):
                pass
        """,
        sender=lambda rows: forwarding.SendResult(url="https://example.test/logs", attachment_errors=["a.png: boom"]),
        passed=1,
    )

    result.stdout.fnmatch_lines(
        [
            "*braintrust test traces: sent 1 tests*",
            "*braintrust test traces: 1 attachments failed to upload: a.png: boom*",
        ]
    )


def test_rows_are_sent_in_chunks_below_the_log_queue_limit():
    from braintrust.queue import DEFAULT_QUEUE_SIZE

    # The HTTP logger's queue silently drops its oldest rows past its size.
    assert forwarding.SEND_CHUNK_ROWS < DEFAULT_QUEUE_SIZE
    assert list(forwarding._chunks(list(range(7)), 3)) == [[0, 1, 2], [3, 4, 5], [6]]
    # A smaller configured BRAINTRUST_QUEUE_SIZE caps the chunk too.
    assert forwarding._send_chunk_size(DEFAULT_QUEUE_SIZE) == forwarding.SEND_CHUNK_ROWS
    assert forwarding._send_chunk_size(1_000) == 1_000


def test_span_count_counts_distinct_child_spans_and_all_writes_are_forwarded(pytester):
    _, sent = _run(
        pytester,
        """
        def test_writes(memory_logger):
            project_logger = init_test_logger("inner-project")
            with project_logger.start_span(name="written-often") as span:
                span.log(input="first")
                span.log(output="second")
                span.log(metadata={"third": True})
            with project_logger.start_span(name="written-once"):
                pass
        """,
        passed=1,
    )

    rows = sent[0]
    root = _roots(rows)["test_writes"]
    assert root["output"]["span_count"] == 2
    often, once = _span_rows(rows, "written-often"), _span_rows(rows, "written-once")
    # Start, three logs, and end for one span; start and end for the other. Every write is
    # forwarded under the span's row id so the updates merge into one stored span.
    assert len(often) == 5
    assert len({row["id"] for row in often}) == 1
    assert len(once) == 2
    assert len({row["id"] for row in once}) == 1


def test_updates_by_row_id_are_forwarded_with_their_span(pytester):
    _, sent = _run(
        pytester,
        """
        def test_updates(memory_logger):
            project_logger = init_test_logger("inner-project")
            with project_logger.start_span(name="parent") as parent:
                with parent.start_span(name="updated") as span:
                    pass
            project_logger.update_span(span.id, output="updated later")
            span.log_feedback(scores={"accuracy": 1})

            experiment = init_test_exp("inner-experiment", "inner-project")
            with experiment.start_span(name="experiment-span") as experiment_span:
                pass
            experiment.update_span(experiment_span.id, output="experiment updated")
        """,
        passed=1,
    )

    rows = sent[0]
    parent = _span(rows, "parent")
    updated = _span_rows(rows, "updated")
    assert {"updated later", None} == {row.get("output") for row in updated}
    assert {"accuracy": 1} in [row.get("scores") for row in updated]
    assert len({row["id"] for row in updated}) == 1
    assert all(row["span_parents"] == [parent["span_id"]] for row in updated)
    assert all(row["root_span_id"] == parent["root_span_id"] for row in updated)
    assert "experiment updated" in [row.get("output") for row in _span_rows(rows, "experiment-span")]


def test_records_a_span_customizer_failed_on_are_forwarded_as_the_logger_sends_them(pytester):
    _, sent = _run(
        pytester,
        """
        import braintrust
        from braintrust.span_customizer import SpanCustomizer, set_span_customizers

        class Failing(SpanCustomizer):
            def on_span_export(self, data):
                raise ValueError("hidden detail")

        def test_customizer_fails(memory_logger):
            set_span_customizers([Failing()])
            braintrust.set_masking_function(lambda value: "MASKED")
            try:
                with init_test_logger("inner-project").start_span(name="failed") as span:
                    span.log(output="hidden output")
                assert memory_logger.pop()
            finally:
                braintrust.set_masking_function(None)
                set_span_customizers(None)
        """,
        passed=1,
    )

    spans = [row for row in sent[0] if row["span_parents"] is not None]
    assert spans and "hidden" not in repr(spans)
    # The logger sends these records unmasked and unmerged, keeping their diagnostic and timing.
    assert all(isinstance(row, _StrippedSpanExportData) for row in spans)
    assert all(row["context"] == {"customizer_error": True} for row in spans)
    assert all(isinstance(row["metrics"], dict) for row in spans if "metrics" in row)


def test_row_content_is_forwarded_unchanged(pytester):
    _, sent = _run(
        pytester,
        """
        from braintrust.framework import Eval, EvalCase
        from braintrust.logger import _internal_get_global_state

        def test_unusual_content(memory_logger):
            project_logger = init_test_logger("inner-project")
            deep = "leaf"
            for _ in range(150):
                deep = {"next": deep}
            with project_logger.start_span(name="deep") as span:
                span.log(output=deep)
            Eval(
                "origin-eval",
                data=[EvalCase(input=1, origin={"object_type": "dataset", "object_id": "fake-dataset", "id": "row-1"})],
                task=lambda value: value,
                scores=[lambda input, output: 1],
                parent=project_logger.export(),
                state=_internal_get_global_state(),
            )
        """,
        passed=1,
    )

    rows = sent[0]
    # The forwarder sends rows exactly as the SDK logged them, even ones Braintrust may reject.
    # The SDK caps nesting when it logs (copying from the row down), so compare with that copy.
    deep = "leaf"
    for _ in range(150):
        deep = {"next": deep}
    logged = bt_safe_deep_copy({"output": deep})["output"]
    assert logged != deep  # The cap applies, so this checks the forwarder adds no changes of its own.
    assert next(row for row in _span_rows(rows, "deep") if "output" in row)["output"] == logged
    eval_row = next(row for row in rows if row.get("span_attributes", {}).get("type") == "eval")
    assert eval_row["origin"]["object_id"] == "fake-dataset"


def test_a_rejected_row_only_loses_itself():
    rows = [{"n": n} for n in range(10)]
    sent: list[int] = []

    def send(batch):
        if any(row["n"] in (3, 7) for row in batch):
            raise RuntimeError(f"rejected batch of {len(batch)}")
        sent.extend(row["n"] for row in batch)

    rejected = forwarding._isolate_rejections(
        rows, send, RuntimeError("rejected batch of 10"), forwarding._IsolationBudget(100)
    )
    assert sent == [0, 1, 2, 4, 5, 6, 8, 9]  # Everything else arrives, in order.
    assert [(row["n"], error) for row, error in rejected] == [(3, "rejected batch of 1"), (7, "rejected batch of 1")]


class _CountingConnection(logger.HTTPConnection):
    def __init__(self, base_url):
        super().__init__(base_url)
        self.posts = 0

    def post(self, *args, **kwargs):
        self.posts += 1
        return super().post(*args, **kwargs)


def _http_logger(connection):
    bg_logger = logger._HTTPBackgroundLogger(LazyValue(lambda: connection, use_mutex=False))
    bg_logger.num_tries = 1
    bg_logger._max_request_size_result = {"max_request_size": 6_000_000, "can_use_overflow": False}
    return bg_logger


@contextlib.contextmanager
def _logs_server(status_for_rows):
    """A local /logs3 endpoint: ``status_for_rows(rows)`` picks each request's status; accepted rows are kept."""
    accepted = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            rows = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["rows"]
            status = status_for_rows(rows)
            if status == 200:
                accepted.extend(rows)
            body = b"{}" if status == 200 else b"rejected"
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        connection = _CountingConnection(f"http://127.0.0.1:{server.server_port}")
        try:
            yield _http_logger(connection), connection, accepted
        finally:
            connection.session.close()
            server.shutdown()
            thread.join(timeout=5)


def _log_rows(n):
    return [{"id": f"row-{i}", "project_id": "p", "log_id": "g", "input": i} for i in range(n)]


def test_a_rejected_update_does_not_lose_the_span_start_it_would_merge_into():
    start = {"id": "span", "project_id": "p", "log_id": "g", "input": "fine"}
    update = {"id": "span", "project_id": "p", "log_id": "g", "output": "invalid", "_is_merge": True}
    other = {"id": "other", "project_id": "p", "log_id": "g", "input": "fine"}

    with _logs_server(lambda rows: 400 if "invalid" in json.dumps(rows) else 200) as (bg_logger, _, accepted):
        rejected = forwarding._send_rows(bg_logger, [start, update, other])

    # Sending merges the update into the start row; retries must still send the start as captured.
    assert [row for row, _ in rejected] == [update]
    assert "400: rejected" in rejected[0][1]
    assert sorted((row["id"], row.get("input"), row.get("output")) for row in accepted) == [
        ("other", "fine", None),
        ("span", "fine", None),
    ]
    assert start == {"id": "span", "project_id": "p", "log_id": "g", "input": "fine"}


def test_a_braintrust_outage_stops_sending_instead_of_splitting_requests():
    with _logs_server(lambda rows: 503) as (bg_logger, connection, _):
        with pytest.raises(forwarding._ServiceUnavailable, match="after 0 of 64 were sent.*503: rejected"):
            forwarding._send_rows(bg_logger, _log_rows(64))
    assert connection.posts == 1


def test_unreachable_braintrust_stops_sending_instead_of_splitting_requests():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    connection = _CountingConnection(f"http://127.0.0.1:{port}")
    with pytest.raises(forwarding._ServiceUnavailable, match="after 0 of 64 were sent"):
        forwarding._send_rows(_http_logger(connection), _log_rows(64))
    assert connection.posts == 1


def test_splitting_rejected_requests_stops_when_the_budget_is_spent():
    # A 500 can mean one invalid row, so it's split, but only within the budget.
    with _logs_server(lambda rows: 500) as (bg_logger, connection, _):
        rejected = forwarding._send_rows(bg_logger, _log_rows(64), isolation_budget=4)
    assert connection.posts == 1 + 4
    assert sorted(row["id"] for row, _ in rejected) == sorted(row["id"] for row in _log_rows(64))
    assert all("500: rejected" in error for _, error in rejected)


def test_rejected_rows_are_reported_per_test(pytester):
    result, _ = _run(
        pytester,
        """
        def test_logs(memory_logger):
            with init_test_logger("inner-project").start_span(name="span"):
                pass
        """,
        sender=lambda rows: forwarding.SendResult(
            url="https://example.test/logs",
            rejected=["test_a.py::test_one: origin.object_id isn't a UUID", "test_b.py::test_two: 500"],
        ),
        passed=1,
    )

    result.stdout.fnmatch_lines(
        [
            "*braintrust test traces: sent 1 tests*",
            "*braintrust test traces: Braintrust rejected rows from 2 tests:",
            "*  test_a.py::test_one: origin.object_id isn't a UUID",
            "*  test_b.py::test_two: 500",
        ]
    )
