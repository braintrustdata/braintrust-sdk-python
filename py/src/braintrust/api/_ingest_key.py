"""Ingest keys: public credentials that can only send logs to one project.

An ingest key is the full URL that receives the logs, such as
``https://bt-ik-<token>@<host>/ingest``. The data plane determines the project
from the token, so ingest keys never log in or look up a project.
"""

import dataclasses
import logging
import re
import threading
import time
from collections.abc import Mapping
from typing import Any, NoReturn
from urllib.parse import unquote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from ..db_fields import ASYNC_SCORING_CONTROL_FIELD, AUDIT_METADATA_FIELD, AUDIT_SOURCE_FIELD, OBJECT_ID_KEYS
from ..env import BraintrustEnv
from ..http_headers import BT_USER_AGENT
from ._transport import HTTPConnection, RetryRequestExceptionsAdapter, _internal_http_transport, _parse_retry_after


_logger = logging.getLogger("braintrust")

_TOKEN_PREFIX = "bt-ik-"
_INGEST_KEY_RE = re.compile(r"(https?://)([^/?#\s@]+)@([^/?#\s@]+\S*)", re.IGNORECASE)
_TOKEN_RE = re.compile(rf"{_TOKEN_PREFIX}[\x21-\x7e]+")

# New ingest keys allow 1,000 rows and 6 MiB per request. The data plane rejects
# the entire batch above either limit.
INGEST_KEY_MAX_BATCH_ROWS = 1000
INGEST_KEY_MAX_REQUEST_SIZE = 5 * 1024 * 1024
_REJECTED_PAUSE_SECONDS = 60.0

# The data plane rejects the entire batch if a row targets another object or
# contains one of these fields, even when its value is null.
_REMOVED_ROW_FIELDS = frozenset(
    (
        *OBJECT_ID_KEYS,
        "comment",
        "comments",
        "_is_standalone_comment",
        "audit_data",
        "_self_audit_data",
        "user_id",
        AUDIT_SOURCE_FIELD,
        AUDIT_METADATA_FIELD,
        "_bt_internal_override_pagination_key",
        "_bt_internal_override_xact_id",
        "_async_scoring_state",
        ASYNC_SCORING_CONTROL_FIELD,
        "_row_ref",
    )
)


class IngestKeyError(RuntimeError):
    """An operation needs more access than an ingest key has."""

    def __init__(self, operation: str):
        super().__init__(f"{operation} is not supported with ingest keys. Ingest keys only support logging.")


class IngestKeyProjectError(IngestKeyError):
    """An operation needs the project of an ingest key, which the SDK doesn't know."""

    def __init__(self) -> None:
        super().__init__("Reading the logger's project")


class IngestKeyPausedError(RuntimeError):
    """A batch was dropped because the data plane asked the SDK to wait."""


@dataclasses.dataclass(frozen=True)
class IngestKey:
    token: str = dataclasses.field(repr=False)
    url: str


def parse_ingest_key(credential: str) -> IngestKey | None:
    """Parse an ingest key URL. Returns None for other credentials, such as API keys."""

    credential = credential.strip()
    match = _INGEST_KEY_RE.fullmatch(credential)
    if match:
        scheme, userinfo, rest = match.groups()
        token = unquote(userinfo.split(":", 1)[0])
        if _TOKEN_RE.fullmatch(token):
            return IngestKey(token=token, url=scheme + rest)
    if credential.startswith(_TOKEN_PREFIX) or ("://" in credential and _TOKEN_PREFIX in credential):
        raise ValueError(
            "Invalid ingest key. Pass the full ingest key URL (https://bt-ik-<token>@<host>/ingest), "
            "not only the bt-ik- token."
        )
    return None


def reject_ingest_key(credential: str, operation: str) -> None:
    if parse_ingest_key(credential) is not None:
        raise IngestKeyError(operation)


def prepare_ingest_key_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {**{k: v for k, v in row.items() if k not in _REMOVED_ROW_FIELDS}, "log_id": "g"}


_warnings: set[str] = set()


def warn_ingest_key_once(message: str) -> None:
    if message not in _warnings:
        _warnings.add(message)
        _logger.warning(message)


# Deadlines on the monotonic clock. They belong to the credential rather than the
# connection, so logging in again with the same key doesn't end its pause.
_pause_deadlines: dict[IngestKey, float] = {}
_pause_lock = threading.Lock()


class IngestKeyConnection(HTTPConnection):
    """A connection that can only send logs to the URL in an ingest key.

    Rejecting every other request locally keeps unsupported SDK operations from
    sending the ingest key anywhere else.
    """

    def __init__(self, ingest_key: IngestKey, adapter: HTTPAdapter | None = None):
        self.ingest_key = ingest_key
        super().__init__(ingest_key.url, adapter=_without_retries(adapter) if adapter is not None else None)
        self.make_long_lived()

    def make_long_lived(self) -> None:
        if not self.adapter:
            self.adapter = RetryRequestExceptionsAdapter(
                base_num_retries=0, default_timeout_secs=BraintrustEnv.HTTP_TIMEOUT.get(60.0)
            )
        self._reset()

    def _set_adapter(self, adapter: HTTPAdapter | None) -> None:
        super()._set_adapter(_without_retries(adapter) if adapter is not None else None)

    def _reset(self, **retry_kwargs: Any) -> None:
        super()._reset(**retry_kwargs)
        # Data planes don't permit this header in CORS preflights for ingest keys.
        self.session.headers.pop(BT_USER_AGENT, None)

    def _authorize(self, request: requests.PreparedRequest) -> requests.PreparedRequest:
        request.headers["Authorization"] = f"Bearer {self.ingest_key.token}"
        return request

    def _unsupported(self, path: str, *_args: Any, **_kwargs: Any) -> NoReturn:
        raise IngestKeyError(f"Requesting {path}")

    get = post = patch = put = delete = _unsupported

    def send_logs(self, data: bytes) -> None:
        """Send one batch at most once. Raises if the batch was dropped."""

        with _pause_lock:
            remaining = _pause_deadlines.get(self.ingest_key, 0.0) - time.monotonic()
            if remaining <= 0:
                _pause_deadlines.pop(self.ingest_key, None)
        if remaining > 0:
            raise IngestKeyPausedError(f"Sending logs with this ingest key is paused for {remaining:.0f} seconds")

        with _internal_http_transport():
            # An explicit auth callable keeps requests from replacing the token
            # with .netrc credentials.
            response = self.session.post(
                self.ingest_key.url,
                data=data,
                headers={"Content-Type": "application/json"},
                auth=self._authorize,
                allow_redirects=False,
            )
        if 200 <= response.status_code < 300:
            return

        errmsg = f"{response.status_code}: {response.text}"
        pause = _parse_retry_after(response.headers.get("Retry-After"), time.time())
        if pause is None and _is_rejected(response):
            pause = _REJECTED_PAUSE_SECONDS
        if pause:
            with _pause_lock:
                _pause_deadlines[self.ingest_key] = max(
                    _pause_deadlines.get(self.ingest_key, 0.0), time.monotonic() + pause
                )
            errmsg += f" Dropping new logs for {pause:.0f} seconds."
        raise RuntimeError(errmsg)


def _is_rejected(response: requests.Response) -> bool:
    if response.status_code != 403:
        return response.status_code == 401
    try:
        body = response.json()
    except ValueError:
        return False
    return isinstance(body, dict) and body.get("reason") == "origin_not_allowed"


def _without_retries(adapter: HTTPAdapter) -> HTTPAdapter:
    """Return a view of a caller's adapter that sends each request once.

    The view shares the adapter's connection pools, proxies, and TLS settings.
    ``copy.copy`` would rebuild the pools and drop subclass attributes, because
    ``HTTPAdapter`` customizes pickling.
    """

    view = object.__new__(type(adapter))
    view.__dict__.update(adapter.__dict__)
    view.max_retries = Retry(0, read=False)
    if isinstance(view, RetryRequestExceptionsAdapter):
        view.base_num_retries = 0
    return view
