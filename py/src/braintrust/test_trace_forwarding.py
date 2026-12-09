"""Tests for forwarding test-suite spans to Braintrust (``_test_trace_forwarding``).

Each test runs a real inner pytest session with ``pytester`` and a forwarder
whose sender records the rows instead of sending them, so nothing here talks
to Braintrust.
"""

import os
import textwrap

import pytest
from braintrust import _test_trace_forwarding as forwarding
from braintrust.logger import Attachment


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
        return "https://example.test/p/sdk-python-tests/logs"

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
    assert root["output"] == {"outcome": "passed", "span_count": 5}
    assert root["metrics"]["start"] <= root["metrics"]["end"]

    trace_id = root["root_span_id"]
    spans = [row for row in rows if row["root_span_id"] == trace_id and row is not root]
    assert len(spans) == 5  # Two span starts, one log merge, two end merges.
    outer, inner = _span(spans, "outer"), _span(spans, "inner")
    assert outer["span_parents"] == [root["span_id"]]
    assert inner["span_parents"] == [outer["span_id"]]
    for row in spans:
        assert row["id"].startswith(f"{trace_id}:")
        # Fake object ids are stripped; the sender adds the real project's.
        assert not set(forwarding._OBJECT_ID_KEYS) & set(row)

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
