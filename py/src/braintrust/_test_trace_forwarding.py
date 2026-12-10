"""Forward spans captured by the test suite's memory loggers to a real Braintrust project.

Tests capture spans in ``_MemoryBackgroundLogger`` (the ``memory_logger``
fixtures) and assert on them locally. When ``BRAINTRUST_TEST_TRACES_API_KEY`` is
set, this plugin also keeps a copy of every row a test logs and, once the pytest
session finishes, sends them to ``BRAINTRUST_TEST_TRACES_PROJECT`` (default
``sdk-python-tests``) in that key's org. Each test becomes one trace: a root span
named after the test node id, scored ``passed`` 1/0, with the test's own spans
underneath. Only tests that emitted spans, or failed, are forwarded.

Design constraints:

- Rows are sent after the whole session, never during a test. In CI the VCR
  record mode is ``none`` and vcrpy patches HTTP clients process-wide, so a
  request to Braintrust while a cassette is active would fail as a cassette miss.
- The forwarder logs in with its own ``BraintrustState`` and registers the
  project itself: tests reset the global state after each test, and
  ``init_test_logger`` permanently replaces ``_compute_logger_metadata``.
  ``Attachment.upload()`` always uses the global state, so the global state is
  swapped for the forwarder's while sending.
- It reads a dedicated env var rather than ``BRAINTRUST_API_KEY``, which some
  tests read and change behavior on.
- Rows are copied before the memory logger's ``pop()``/``flush()`` run, because
  those merge rows in place and replace attachments with references.
- Captured rows point at fake project/experiment ids, so they are re-homed to
  the real project's logs. Row ids get the per-test trace id as a prefix, so
  tests that use fixed ids can't merge into rows from other runs.

Subprocesses: auto-instrument tests run scripts in a child Python process with
its own memory logger. :mod:`braintrust.test_helpers` calls
:func:`install_child` at import; in a child of a forwarding session it captures
the child's rows and, at exit, writes them to a spool directory keyed by the
parent's current test, which the parent reads when that test finishes.
"""

import atexit
import base64
import contextlib
import dataclasses
import datetime
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from typing import Any

import pytest


API_KEY_ENV = "BRAINTRUST_TEST_TRACES_API_KEY"
PROJECT_ENV = "BRAINTRUST_TEST_TRACES_PROJECT"
APP_URL_ENV = "BRAINTRUST_TEST_TRACES_APP_URL"
RUN_ID_ENV = "BRAINTRUST_TEST_TRACES_RUN_ID"
# On pull_request events GITHUB_SHA is a temporary merge commit; CI sets this to the PR head.
GIT_SHA_ENV = "BRAINTRUST_TEST_TRACES_GIT_SHA"
# Set by the parent for child processes.
SPOOL_DIR_ENV = "BRAINTRUST_TEST_TRACES_SPOOL_DIR"
TEST_TOKEN_ENV = "BRAINTRUST_TEST_TRACES_TEST_TOKEN"
PARENT_PID_ENV = "BRAINTRUST_TEST_TRACES_PARENT_PID"

DEFAULT_PROJECT = "sdk-python-tests"
DEFAULT_APP_URL = "https://www.braintrust.dev"
PLUGIN_NAME = "braintrust-test-trace-forwarder"

_OBJECT_ID_KEYS = ("project_id", "log_id", "experiment_id", "dataset_id", "prompt_session_id", "org_id")
_ATTACHMENT_MARKER = "__braintrust_test_traces_attachment__"
_LOGGED_AT_KEY = "__braintrust_test_traces_logged_at__"
# Span names from braintrust.integrations.anthropic.batch.
_ANTHROPIC_BATCH_SPAN_NAME = "anthropic.batch"
_ANTHROPIC_BATCH_CHILD_SPAN_NAME = "anthropic.messages.create"
# Metadata key on a replayed batch span holding the provider-reported timing from the recording.
RECORDED_BATCH_TIMING_KEY = "recorded_batch_timing"

# Rows per log-and-flush. The HTTP logger's queue silently drops its oldest rows
# past DEFAULT_QUEUE_SIZE (25,000), so a whole session can't be queued at once.
SEND_CHUNK_ROWS = 5_000


@dataclasses.dataclass
class SendResult:
    url: str
    attachment_errors: list[str] = dataclasses.field(default_factory=list)
    # One "<test nodeid>: <error>" line per test with rows Braintrust rejected.
    rejected: list[str] = dataclasses.field(default_factory=list)


Sender = Callable[[list[dict[str, Any]]], SendResult]


# Capture ---------------------------------------------------------------------


def _copy_row(value: Any) -> Any:
    """Copy a row's containers, keeping real attachment objects so they can still be uploaded."""
    from braintrust.logger import Attachment, BaseAttachment, ExternalAttachment
    from braintrust.span_customizer import _StrippedSpanExportData

    if isinstance(value, dict):
        copied = {k: _copy_row(v) for k, v in value.items()}
        # A record a span customizer failed on keeps its marker, so it isn't masked or merged.
        return _StrippedSpanExportData(copied) if isinstance(value, _StrippedSpanExportData) else copied
    if isinstance(value, (list, tuple)):
        return [_copy_row(v) for v in value]
    if isinstance(value, Attachment):
        try:
            value.data  # Read file-backed data now; temp files may be gone by session end.
        except Exception:  # pylint: disable=broad-except
            pass
    elif isinstance(value, BaseAttachment) and not isinstance(value, ExternalAttachment):
        # Test doubles such as test_helpers.DataclassAttachment can't upload; keep their reference.
        try:
            return value.reference
        except Exception:  # pylint: disable=broad-except
            return None
    return value


def _export_like_logger(rows: list[dict[str, Any]], customizers: tuple[Any, ...]) -> list[dict[str, Any]]:
    """Merge rows and run a logger's export hooks (e.g. masking) on them, as the logger does before sending."""
    from braintrust.merge_row_batch import merge_row_batch
    from braintrust.span_customizer import _customize_span_export

    exported = []
    for row in merge_row_batch([_copy_row(row) for row in rows]):
        logged_at = row.pop(_LOGGED_AT_KEY, None)
        row = _customize_span_export(row, customizers)
        if logged_at is not None:
            row[_LOGGED_AT_KEY] = logged_at
        exported.append(row)
    return exported


class _Capture:
    """Rows logged to memory loggers while this capture is active, copied before the memory logger mutates them.

    Each row also records when it was logged, under ``_LOGGED_AT_KEY``. Rows from a logger
    with export hooks (such as a masking function) come out of ``rows()`` merged and passed
    through those hooks, as that logger would send them.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: list[Any] = []
        self._logged_at: dict[int, float] = {}
        self._loggers: dict[int, Any] = {}
        self._customizers: dict[int, tuple[Any, ...]] = {}
        self._rows: dict[int, dict[str, Any] | None] = {}

    def add(self, records: Iterable[Any], logger: Any = None) -> None:
        now = time.time()
        customizers = tuple(getattr(logger, "_export_customizers", ()))
        with self._lock:
            for record in records:
                self._records.append(record)
                self._logged_at[id(record)] = now
                self._loggers[id(record)] = logger
                self._customizers[id(record)] = customizers

    def snapshot(self) -> None:
        with self._lock:
            for record in self._records:
                if id(record) in self._rows:
                    continue
                try:
                    row = _copy_row(record.get())
                except Exception:  # pylint: disable=broad-except
                    self._rows[id(record)] = None
                    continue
                row[_LOGGED_AT_KEY] = self._logged_at[id(record)]
                self._rows[id(record)] = row
                # The logger applies its hooks when it exports (pop/flush). Tests often clear
                # masking before they end, so fall back to the hooks set when the row was logged.
                current = tuple(getattr(self._loggers[id(record)], "_export_customizers", ()))
                if current:
                    self._customizers[id(record)] = current

    def rows(self) -> list[dict[str, Any]]:
        self.snapshot()
        with self._lock:
            captured = [(self._rows[id(record)], self._customizers[id(record)]) for record in self._records]
        # Keep each hooked group where its first row was, so updates stay in order.
        ordered: list[Any] = []
        groups: dict[tuple[int, ...], list[dict[str, Any]]] = {}
        for row, customizers in captured:
            if row is None:
                continue
            if not customizers:
                ordered.append(row)
                continue
            key = tuple(id(customizer) for customizer in customizers)
            if key not in groups:
                groups[key] = []
                ordered.append((customizers, groups[key]))
            groups[key].append(row)
        rows: list[dict[str, Any]] = []
        for item in ordered:
            if isinstance(item, dict):
                rows.append(item)
            else:
                rows.extend(_export_like_logger(item[1], item[0]))
        return rows


_active_capture: _Capture | None = None


@contextlib.contextmanager
def _capturing(capture: _Capture):
    """Send memory-logger writes to ``capture`` while the block runs."""
    global _active_capture
    _patch_memory_logger()
    previous = _active_capture
    _active_capture = capture
    try:
        yield capture
    finally:
        _active_capture = previous


def _patch_memory_logger() -> None:
    from braintrust.logger import _MemoryBackgroundLogger

    if getattr(_MemoryBackgroundLogger, "_bt_trace_forwarding", False):
        return
    original_log = _MemoryBackgroundLogger.log
    original_flush = _MemoryBackgroundLogger.flush
    original_pop = _MemoryBackgroundLogger.pop

    def log(self, *args):
        capture = _active_capture
        if capture is not None:
            capture.add(args, self)
        return original_log(self, *args)

    def flush(self, *args, **kwargs):
        capture = _active_capture
        if capture is not None:
            capture.snapshot()
        return original_flush(self, *args, **kwargs)

    def pop(self):
        capture = _active_capture
        if capture is not None:
            capture.snapshot()
        return original_pop(self)

    _MemoryBackgroundLogger.log = log
    _MemoryBackgroundLogger.flush = flush
    _MemoryBackgroundLogger.pop = pop
    _MemoryBackgroundLogger._bt_trace_forwarding = True


# Child-process spooling ----------------------------------------------------------


def _encode_attachments(value: Any) -> Any:
    from braintrust.logger import Attachment, BaseAttachment

    if isinstance(value, dict):
        return {k: _encode_attachments(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_encode_attachments(v) for v in value]
    if isinstance(value, Attachment):
        try:
            data = base64.b64encode(value.data).decode("ascii")
        except Exception:  # pylint: disable=broad-except
            return value.reference
        return {_ATTACHMENT_MARKER: {"reference": value.reference, "data": data}}
    if isinstance(value, BaseAttachment):
        return value.reference
    return value


def _decode_attachments(value: Any) -> Any:
    from braintrust.logger import Attachment

    if isinstance(value, dict):
        encoded = value.get(_ATTACHMENT_MARKER)
        if isinstance(encoded, dict) and len(value) == 1:
            reference = encoded["reference"]
            attachment = Attachment(
                data=base64.b64decode(encoded["data"]),
                filename=reference["filename"],
                content_type=reference["content_type"],
            )
            attachment._reference = dict(reference)  # Keep the key the row already points at.
            return attachment
        return {k: _decode_attachments(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_attachments(v) for v in value]
    return value


def _write_spool(capture: _Capture, spool_dir: str, token: str) -> None:
    from braintrust.bt_json import bt_dumps

    rows = capture.rows()
    if not rows:
        return
    path = os.path.join(spool_dir, f"{token}-{os.getpid()}-{uuid.uuid4().hex[:8]}.jsonl")
    try:
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(bt_dumps(_encode_attachments(row)) + "\n")
    except Exception as e:  # pylint: disable=broad-except
        print(f"braintrust test traces: could not write child spans: {e}", file=sys.stderr)


def _read_spool(spool_dir: str, token: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        names = sorted(n for n in os.listdir(spool_dir) if n.startswith(f"{token}-"))
    except OSError:
        return rows
    for name in names:
        path = os.path.join(spool_dir, name)
        try:
            with open(path, encoding="utf-8") as f:
                rows.extend(_decode_attachments(json.loads(line)) for line in f if line.strip())
        except Exception:  # pylint: disable=broad-except
            pass
        finally:
            try:
                os.remove(path)
            except OSError:
                pass
    return rows


def install_child() -> bool:
    """In a child process of a forwarding session, capture memory-logger rows and spool them at exit."""
    global _active_capture
    spool_dir = os.environ.get(SPOOL_DIR_ENV)
    token = os.environ.get(TEST_TOKEN_ENV)
    if not spool_dir or not token or os.environ.get(PARENT_PID_ENV) == str(os.getpid()):
        return False
    if _active_capture is not None:
        return True
    _patch_memory_logger()
    capture = _Capture()
    _active_capture = capture
    atexit.register(_write_spool, capture, spool_dir, token)
    return True


# Parent pytest plugin ---------------------------------------------------------------


class _TestRun:
    def __init__(self, item: pytest.Item):
        self.item = item
        self.token = uuid.uuid4().hex
        self.start = time.time()
        self.end = self.start
        self.capture = _Capture()
        self.reports: list[pytest.TestReport] = []


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _session_metadata(run_id: str) -> dict[str, Any]:
    env = os.environ
    metadata: dict[str, Any] = {
        "run_id": run_id,
        "nox_session": env.get("NOX_CURRENT_SESSION"),
        "package_version": env.get("BRAINTRUST_TEST_PACKAGE_VERSION"),
        "python_version": platform.python_version(),
        "os": sys.platform,
        "ci": bool(env.get("CI") or env.get("GITHUB_ACTIONS")),
        "git_sha": env.get(GIT_SHA_ENV) or env.get("GITHUB_SHA") or _git("rev-parse", "HEAD"),
        "git_branch": env.get("GITHUB_HEAD_REF") or env.get("GITHUB_REF_NAME") or _git("branch", "--show-current"),
    }
    if env.get("GITHUB_RUN_ID"):
        server = env.get("GITHUB_SERVER_URL", "https://github.com")
        metadata["github_run_url"] = f"{server}/{env.get('GITHUB_REPOSITORY')}/actions/runs/{env['GITHUB_RUN_ID']}"
        metadata["github_job"] = env.get("GITHUB_JOB")
    ref = env.get("GITHUB_REF", "")
    if ref.startswith("refs/pull/"):
        metadata["pr_number"] = ref.split("/")[2]
    return {k: v for k, v in metadata.items() if v is not None}


def _outcome(reports: list[pytest.TestReport]) -> str:
    if any(r.failed for r in reports):
        return "failed"
    if any(r.skipped for r in reports):
        return "xfailed" if any(hasattr(r, "wasxfail") for r in reports) else "skipped"
    return "passed"


def _error_text(reports: list[pytest.TestReport]) -> str | None:
    texts = [f"[{r.when}] {r.longreprtext}" for r in reports if r.failed and r.longreprtext]
    if not texts:
        return None
    return "\n\n".join(texts)


def _iso(ts: float) -> str:
    return datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc).isoformat()


def _chunks(items: list[Any], size: int) -> Iterable[list[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _send_chunk_size(queue_maxsize: int) -> int:
    """Rows per log-and-flush: SEND_CHUNK_ROWS, or less if BRAINTRUST_QUEUE_SIZE is set lower."""
    return max(1, min(SEND_CHUNK_ROWS, queue_maxsize))


def _error_message(error: BaseException) -> str:
    sub_errors = getattr(error, "exceptions", None)
    if sub_errors:
        return "; ".join(_error_message(e) for e in sub_errors)
    return str(error)


# Requests per session spent splitting failed requests to find the rows Braintrust rejects.
# One rejected row in a full chunk costs about 2 * log2(SEND_CHUNK_ROWS) ~= 26 requests.
ISOLATION_REQUEST_BUDGET = 250


class _ServiceUnavailable(Exception):
    """Braintrust couldn't take rows at all (unreachable, auth, rate limit, outage), so sending stops."""


def _leaf_errors(error: BaseException) -> list[BaseException]:
    sub_errors = getattr(error, "exceptions", None)
    return [leaf for e in sub_errors for leaf in _leaf_errors(e)] if sub_errors else [error]


def _is_service_failure(error: BaseException) -> bool:
    """Whether a failed send says nothing about its rows, so resending them in parts would fail the same way."""

    def failed_for_service(leaf: BaseException) -> bool:
        message = str(leaf)
        if not message.startswith("log request failed"):
            return False  # For example, a row that couldn't be serialized.
        status = re.search(r" Error: (\d{3}): ", message)
        if status is None:
            return True  # No response: unreachable or timed out.
        code = int(status.group(1))
        # 500 is a rejection: Braintrust answers it for some invalid rows, such as ones nested too deep.
        return code in (401, 403, 404, 408, 429) or code >= 502

    return all(failed_for_service(leaf) for leaf in _leaf_errors(error))


@dataclasses.dataclass
class _IsolationBudget:
    requests: int


def _isolate_rejections(
    rows: list[dict[str, Any]],
    send: Callable[[list[dict[str, Any]]], None],
    error: BaseException,
    budget: _IsolationBudget,
) -> list[tuple[dict[str, Any], str]]:
    """Rows failed together with ``error``: split them until only the rows Braintrust rejects are left.

    Braintrust rejects a whole logs request for one bad row (for example an
    origin.object_id that isn't a UUID, or a value nested ~100 levels deep), which would
    otherwise drop every other row sent with it. Parts are resent in order, so updates
    to a span still apply after its first write. Once the budget is spent, a failed
    request's rows are all reported as rejected. Raises _ServiceUnavailable if Braintrust
    stops taking rows at all.
    """
    if _is_service_failure(error):
        raise _ServiceUnavailable(_error_message(error)) from error
    if len(rows) == 1:
        return [(rows[0], _error_message(error))]
    half = len(rows) // 2
    rejected: list[tuple[dict[str, Any], str]] = []
    for part in (rows[:half], rows[half:]):
        if budget.requests <= 0:
            message = f"{_error_message(error)} (in a request of {len(rows)} rows; not split further)"
            rejected.extend((row, message) for row in part)
            continue
        budget.requests -= 1
        try:
            send(part)
        except Exception as e:  # pylint: disable=broad-except
            rejected.extend(_isolate_rejections(part, send, e, budget))
    return rejected


def _send_rows(
    bg_logger: Any, rows: list[dict[str, Any]], isolation_budget: int = ISOLATION_REQUEST_BUDGET
) -> list[tuple[dict[str, Any], str]]:
    """Send rows through an HTTP background logger, returning the rows Braintrust rejected and why."""
    from braintrust.util import LazyValue

    # Raise on failure instead of printing, and keep the publisher thread idle
    # so the explicit flushes below send everything, in order.
    bg_logger.sync_flush = True
    num_tries = bg_logger.num_tries

    def send(batch: list[dict[str, Any]]) -> None:
        # The logger merges rows in place, so a failed send must not change the rows a retry sends.
        copies = [_copy_row(row) for row in batch]
        bg_logger.log(*(LazyValue(lambda row=row: row, use_mutex=False) for row in copies))
        bg_logger.flush()

    def send_once(batch: list[dict[str, Any]]) -> None:
        # The chunk already had its retries; a split request that still fails is a rejection.
        bg_logger.num_tries = 1
        try:
            send(batch)
        finally:
            bg_logger.num_tries = num_tries

    budget = _IsolationBudget(isolation_budget)
    rejected: list[tuple[dict[str, Any], str]] = []
    sent = 0
    for chunk in _chunks(rows, _send_chunk_size(bg_logger.queue_maxsize)):
        try:
            try:
                send(chunk)
            except Exception as e:  # pylint: disable=broad-except
                rejected.extend(_isolate_rejections(chunk, send_once, e, budget))
        except _ServiceUnavailable as e:
            raise _ServiceUnavailable(
                f"Braintrust stopped taking rows after {sent} of {len(rows)} were sent: {e}"
            ) from e
        sent += len(chunk)
    return rejected


def _upload_attachments(attachments: list[Any]) -> list[str]:
    """Upload attachments, returning one message per failure instead of raising."""
    errors = []
    for attachment in attachments:
        try:
            result = attachment.upload()
            if result["upload_status"] == "error":
                raise RuntimeError(result.get("error_message"))
        except Exception as e:  # pylint: disable=broad-except
            errors.append(f"{attachment.reference.get('filename')}: {e}")
    return errors


def _rebase_replayed_batch_timing(spans: list[dict[str, Any]], window_start: float, window_end: float) -> None:
    """Give replayed Anthropic batch spans the timing they'd have had in this run.

    The batch wrapper times the batch from the provider's created_at/ended_at. On a
    cassette replay those are from when the cassette was recorded, days before the test,
    so the trace would stretch from then to now. Each start/end is set to when the SDK
    actually logged that write during the test, which is what a live app would see for a
    batch that finished promptly. The recorded provider timing is kept on the batch span
    under ``metadata[RECORDED_BATCH_TIMING_KEY]``. Batches whose timing already falls in
    the test's window (recorded live) are left alone.
    """
    names: dict[str, str] = {}
    parents: dict[str, list[str]] = {}
    for row in spans:
        name = (row.get("span_attributes") or {}).get("name")
        if name:
            names[row["span_id"]] = name
        if row.get("span_parents"):
            parents.setdefault(row["span_id"], row["span_parents"])
    tasks = {span_id for span_id, name in names.items() if name == _ANTHROPIC_BATCH_SPAN_NAME}
    if not tasks:
        return
    batch_span_ids = tasks | {
        span_id
        for span_id, name in names.items()
        if name == _ANTHROPIC_BATCH_CHILD_SPAN_NAME and set(parents.get(span_id, ())) & tasks
    }

    rows_by_span: dict[str, list[dict[str, Any]]] = {}
    for row in spans:
        if row["span_id"] in batch_span_ids:
            rows_by_span.setdefault(row["span_id"], []).append(row)

    for span_id, rows in rows_by_span.items():
        timed = [(key, row) for row in rows for key in ("start", "end") if key in (row.get("metrics") or {})]
        recorded = {key: [row["metrics"][key] for k, row in timed if k == key] for key in ("start", "end")}
        if all(window_start <= row["metrics"][key] <= window_end for key, row in timed):
            continue
        for key, row in timed:
            if _LOGGED_AT_KEY in row:
                row["metrics"][key] = row[_LOGGED_AT_KEY]
        if span_id in tasks and recorded["start"] and recorded["end"]:
            start, end = min(recorded["start"]), max(recorded["end"])
            start_row = next(row for key, row in timed if key == "start")
            metadata = start_row.setdefault("metadata", {})
            metadata[RECORDED_BATCH_TIMING_KEY] = {"start": start, "end": end, "duration_s": end - start}


def _rewrite_test_spans(
    rows: list[dict[str, Any]],
    *,
    window_start: float,
    window_end: float,
    trace_id: str | None = None,
    root_span_id: str | None = None,
) -> list[dict[str, Any]]:
    """Turn one test's captured rows into spans of a single trace under the test's root span.

    Below the root, spans should look as if an instrumented app logged them. Content is
    sent as logged; only ids, parents, and replayed batch timing are adjusted to fit the
    test's trace. Rows Braintrust rejects are reported, not altered.
    """
    trace_id = trace_id or uuid.uuid4().hex
    root_span_id = root_span_id or uuid.uuid4().hex[:16]

    def row_key(row: dict[str, Any]) -> tuple[Any, ...]:
        return (*(row.get(key) for key in _OBJECT_ID_KEYS), row.get("id"))

    rows = [row for row in rows if not row.get("_object_delete")]
    span_id_by_row = {row_key(row): row["span_id"] for row in rows if row.get("span_id")}
    spans = []
    for row in rows:
        if not row.get("span_id"):
            # update_span(id, ...) and log_feedback() write updates with only the row id.
            # Updates to captured spans get the span's id; dataset rows aren't spans.
            if row_key(row) not in span_id_by_row:
                continue
            row["span_id"] = span_id_by_row[row_key(row)]
        spans.append(row)
    _rebase_replayed_batch_timing(spans, window_start, window_end)

    captured_span_ids = set(span_id_by_row.values())
    # Keep links between captured spans; spans whose parent was never logged here
    # (top-level spans, or tests that pass a fake remote parent) hang off the test root.
    # Every write to a span gets the parents from the first write that has them.
    parents_by_span: dict[str, list[str]] = {}
    for row in spans:
        if "span_parents" in row and row["span_id"] not in parents_by_span:
            parents = [p for p in row["span_parents"] or [] if p in captured_span_ids]
            parents_by_span[row["span_id"]] = parents or [root_span_id]
    trace_namespace = uuid.UUID(trace_id)
    for row in spans:
        row.pop(_LOGGED_AT_KEY, None)
        for key in _OBJECT_ID_KEYS:
            row.pop(key, None)
        # A fresh UUID per row, the same for every write to it so updates still merge.
        # Tests that log fixed ids would otherwise merge into rows from earlier runs.
        row["id"] = str(uuid.uuid5(trace_namespace, str(row["id"])))
        row["root_span_id"] = trace_id
        row["span_parents"] = parents_by_span.get(row["span_id"], [root_span_id])
    return spans


def _send_to_braintrust(rows: list[dict[str, Any]], *, api_key: str, app_url: str, project_name: str) -> SendResult:
    from braintrust import logger
    from braintrust.util import LazyValue

    state = logger.login_to_state(app_url=app_url, api_key=api_key)
    project = state.api_client().projects.post_project(body={"name": project_name, "org_name": state.org_name})
    attachments: list[Any] = []
    for row in rows:
        row["project_id"] = project["id"]
        row["log_id"] = "g"
        # Swap attachments for references here and upload them after the rows,
        # so an upload failure can't be mistaken for the rows failing to send.
        logger._extract_attachments(row, attachments)

    bg_logger = logger._HTTPBackgroundLogger(LazyValue(state.api_conn, use_mutex=True))
    rejected_rows = _send_rows(bg_logger, rows)

    # Attachment.upload() logs in with the global state. Tests are done, so
    # point it at the forwarder's state while uploading.
    previous_state = logger._state
    logger._state = state
    try:
        attachment_errors = _upload_attachments(attachments)
    finally:
        logger._state = previous_state
    test_names = {
        row["root_span_id"]: row["span_attributes"]["name"] for row in rows if row.get("span_parents") is None
    }
    errors_by_test: dict[str, list[str]] = {}
    for row, error in rejected_rows:
        test = test_names.get(row.get("root_span_id"), "<unknown test>")
        if error not in errors_by_test.setdefault(test, []):
            errors_by_test[test].append(error)
    return SendResult(
        url=f"{state.app_public_url}/app/{state.org_name}/p/{project_name}/logs",
        attachment_errors=attachment_errors,
        rejected=[f"{test}: {'; '.join(errors)}" for test, errors in errors_by_test.items()],
    )


class TraceForwarder:
    def __init__(self, api_key: str, *, sender: Sender | None = None):
        self._project_name = os.environ.get(PROJECT_ENV) or DEFAULT_PROJECT
        app_url = os.environ.get(APP_URL_ENV) or DEFAULT_APP_URL
        self._sender: Sender = sender or (
            lambda rows: _send_to_braintrust(rows, api_key=api_key, app_url=app_url, project_name=self._project_name)
        )
        self.run_id = os.environ.get(RUN_ID_ENV) or uuid.uuid4().hex[:12]
        self._session_metadata = _session_metadata(self.run_id)
        self._lock = threading.Lock()
        self._rows: list[dict[str, Any]] = []
        self._num_tests = 0
        self._spool_dir: str | None = None
        self._saved_env: dict[str, str | None] = {}

    # Session setup/teardown

    def _set_env(self, name: str, value: str | None) -> None:
        self._saved_env.setdefault(name, os.environ.get(name))
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value

    def _restore_env(self) -> None:
        for name, value in self._saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self._saved_env.clear()

    def pytest_sessionstart(self, session: pytest.Session) -> None:
        _patch_memory_logger()
        self._spool_dir = tempfile.mkdtemp(prefix="bt-test-traces-")
        self._set_env(SPOOL_DIR_ENV, self._spool_dir)
        self._set_env(PARENT_PID_ENV, str(os.getpid()))

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        self._restore_env()
        if self._spool_dir:
            shutil.rmtree(self._spool_dir, ignore_errors=True)
        if not self._rows:
            return

        try:
            result = self._sender(self._rows)
        except Exception as e:  # pylint: disable=broad-except
            # Forwarding is best-effort: a Braintrust outage must not fail the test run.
            self._report(session, f"braintrust test traces: forwarding failed: {e}")
            return
        self._report(
            session,
            f"braintrust test traces: sent {self._num_tests} tests ({len(self._rows)} rows) to {result.url}"
            f" (filter: metadata.run_id = '{self.run_id}')",
        )
        if result.attachment_errors:
            self._report(
                session,
                f"braintrust test traces: {len(result.attachment_errors)} attachments failed to upload: "
                + "; ".join(result.attachment_errors),
            )
        if result.rejected:
            self._report(
                session, f"braintrust test traces: Braintrust rejected rows from {len(result.rejected)} tests:"
            )
            for line in result.rejected:
                self._report(session, f"  {line}")
        self._write_github_summary(result.url)

    def _report(self, session: pytest.Session, line: str) -> None:
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_line(line)
        else:
            print(line, file=sys.stderr)

    def _write_github_summary(self, url: str) -> None:
        summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
        if not summary_path:
            return
        meta = self._session_metadata
        label = " ".join(str(meta[k]) for k in ("nox_session", "python_version", "os") if meta.get(k))
        try:
            with open(summary_path, "a", encoding="utf-8") as f:
                f.write(
                    f"- Braintrust test traces ({label or 'pytest'}): {self._num_tests} tests,"
                    f" [project logs]({url.replace(' ', '%20')}), filter `metadata.run_id = '{self.run_id}'`\n"
                )
        except OSError:
            pass

    # Per-test capture

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_protocol(self, item: pytest.Item, nextitem: pytest.Item | None):
        run = _TestRun(item)
        previous_token = os.environ.get(TEST_TOKEN_ENV)
        os.environ[TEST_TOKEN_ENV] = run.token
        try:
            with _capturing(run.capture):
                yield
        finally:
            if previous_token is None:
                os.environ.pop(TEST_TOKEN_ENV, None)
            else:
                os.environ[TEST_TOKEN_ENV] = previous_token
            run.end = time.time()
            self._finish(run)

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item: pytest.Item, call: pytest.CallInfo[None]):
        outcome = yield
        capture_run = getattr(item, "_bt_trace_forwarding_reports", None)
        if capture_run is None:
            capture_run = []
            item._bt_trace_forwarding_reports = capture_run
        capture_run.append(outcome.get_result())

    def _finish(self, run: _TestRun) -> None:
        run.reports = getattr(run.item, "_bt_trace_forwarding_reports", [])
        rows = run.capture.rows()
        if self._spool_dir:
            rows.extend(_read_spool(self._spool_dir, run.token))
        outcome = _outcome(run.reports)
        trace_id = uuid.uuid4().hex
        root_span_id = uuid.uuid4().hex[:16]
        spans = _rewrite_test_spans(
            rows, window_start=run.start, window_end=run.end, trace_id=trace_id, root_span_id=root_span_id
        )
        if not spans and outcome != "failed":
            return
        # Every write to a span is forwarded and merges by row id, so count distinct ids.
        span_count = len({row["id"] for row in spans})

        item = run.item
        root: dict[str, Any] = {
            "id": str(uuid.uuid4()),
            "span_id": root_span_id,
            "root_span_id": trace_id,
            "span_parents": None,
            "created": _iso(run.start),
            "span_attributes": {"name": item.nodeid, "type": "task"},
            "input": {"nodeid": item.nodeid, "file": item.location[0], "test": item.name},
            "output": {"outcome": outcome, "span_count": span_count},
            "scores": {"passed": 1 if outcome in ("passed", "xfailed") else 0},
            "metrics": {"start": run.start, "end": run.end},
            "metadata": {**self._session_metadata, "test_nodeid": item.nodeid, "outcome": outcome},
            "tags": [outcome],
            "_is_merge": False,
        }
        error = _error_text(run.reports)
        if error:
            root["error"] = error

        with self._lock:
            self._rows.append(root)
            self._rows.extend(spans)
            self._num_tests += 1


def install(config: pytest.Config) -> TraceForwarder | None:
    """Register the forwarder if ``BRAINTRUST_TEST_TRACES_API_KEY`` is set."""
    api_key = os.environ.get(API_KEY_ENV)
    if not api_key or config.pluginmanager.has_plugin(PLUGIN_NAME):
        return None
    forwarder = TraceForwarder(api_key)
    config.pluginmanager.register(forwarder, PLUGIN_NAME)
    return forwarder
