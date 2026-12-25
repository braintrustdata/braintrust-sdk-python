import inspect
import json
import os
import re
import sys
import threading
import unicodedata
import urllib.parse
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from html.entities import name2codepoint
from typing import Any, Generic, Literal, TypedDict, TypeVar, get_args

from requests import HTTPError, Response


GLOBAL_PROJECT = "Global"
BT_IS_ASYNC_ATTRIBUTE = "_BT_IS_ASYNC"
ToolLoggingMode = Literal["full", "names", "none"]


def validate_tool_logging(mode: ToolLoggingMode) -> None:
    modes = get_args(ToolLoggingMode)
    if mode not in modes:
        raise ValueError(f"tool_logging must be one of {', '.join(map(repr, modes))}")


def get_signature(fn: Callable) -> inspect.Signature:
    # On Python 3.14+ (PEP 649), inspect.signature evaluates annotations
    # eagerly in VALUE format by default. Annotations referencing
    # TYPE_CHECKING-only imports raise NameError. Use FORWARDREF so
    # unresolvable names become ForwardRef objects; callers here only
    # inspect parameter names/kinds, not annotation values.
    if sys.version_info >= (3, 14):
        import annotationlib

        kwargs = {"annotation_format": annotationlib.Format.FORWARDREF}
        return inspect.signature(fn, **kwargs)  # pylint: disable=unexpected-keyword-arg
    return inspect.signature(fn)


# Taken from
# https://stackoverflow.com/questions/5574702/how-do-i-print-to-stderr-in-python.
def is_numeric(v):
    return isinstance(v, (int, float, complex)) and not isinstance(v, bool)


def clean_nones(obj: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of *obj* with ``None``-valued keys removed."""
    return {k: v for k, v in obj.items() if v is not None}


def eprint(*args, **kwargs) -> None:
    print(*args, file=sys.stderr, **kwargs)


def coalesce(*args):
    """Returns the first non-None value in the list of `args`, or `None` if they
    are all `None`.
    """

    for a in args:
        if a is not None:
            return a
    return None


# Fields that automatically use set-union merge semantics (unless in merge_paths).
_SET_UNION_FIELDS = frozenset(["tags"])


def merge_dicts_with_paths(
    merge_into: dict[str, Any], merge_from: Mapping[str, Any], path: tuple[str, ...], merge_paths: set[tuple[str, ...]]
) -> dict[str, Any]:
    """Merges merge_from into merge_into, destructively updating merge_into. Does not merge any further than
    merge_paths. For fields in _SET_UNION_FIELDS (like "tags"), arrays are merged as sets (union)
    unless the field is explicitly listed in merge_paths (opt-out to replacement)."""

    if not isinstance(merge_into, dict):
        raise ValueError("merge_into must be a dictionary")
    if not isinstance(merge_from, dict):
        raise ValueError("merge_from must be a dictionary")

    for k, merge_from_v in merge_from.items():
        full_path = path + (k,)
        merge_into_v = merge_into.get(k)

        # Check if this field should use set-union merge (e.g., "tags" at top level)
        is_set_union_field = len(path) == 0 and k in _SET_UNION_FIELDS and full_path not in merge_paths

        if is_set_union_field and isinstance(merge_into_v, list) and isinstance(merge_from_v, list):
            # Set-union merge: combine arrays, deduplicate using JSON for objects
            seen: set[str] = set()
            combined = []
            for item in merge_into_v + list(merge_from_v):
                # Use JSON serialization for consistent object comparison
                item_key = json.dumps(item, sort_keys=True) if isinstance(item, (dict, list)) else str(item)
                if item_key not in seen:
                    seen.add(item_key)
                    combined.append(item)
            merge_into[k] = combined
        elif isinstance(merge_into_v, dict) and isinstance(merge_from_v, dict) and full_path not in merge_paths:
            merge_dicts_with_paths(merge_into_v, merge_from_v, full_path, merge_paths)
        else:
            merge_into[k] = merge_from_v

    return merge_into


def merge_dicts(merge_into: dict[str, Any], merge_from: Mapping[str, Any]) -> dict[str, Any]:
    """Merges merge_from into merge_into, destructively updating merge_into."""

    return merge_dicts_with_paths(merge_into, merge_from, (), set())


def encode_uri_component(name: str) -> str:
    """Encode a single component of a URI. Slashes are encoded as well, so this
    should not be used for multiple slash-separated URI components."""

    return urllib.parse.quote(name, safe="")


def mask_api_key(api_key: str) -> str:
    if len(api_key) <= 4:
        return "*" * len(api_key)
    return api_key[:2] + "*" * (len(api_key) - 4) + api_key[-2:]


_SLUG_LETTERS = str.maketrans(
    {
        "Æ": "AE",
        "æ": "ae",
        "Ð": "D",
        "ð": "d",
        "Ø": "O",
        "ø": "o",
        "Þ": "TH",
        "þ": "th",
        "ẞ": "SS",
        "ß": "ss",
        "Đ": "D",
        "đ": "d",
        "Ħ": "H",
        "ħ": "h",
        "ı": "i",
        "Ł": "L",
        "ł": "l",
        "Œ": "OE",
        "œ": "oe",
        "Ŧ": "T",
        "ŧ": "t",
    }
)
_HTML_NAMED_ENTITY = re.compile(r"&(%s);" % "|".join(name2codepoint))
_HTML_DECIMAL_ENTITY = re.compile(r"&#(\d+);")
_HTML_HEX_ENTITY = re.compile(r"&#x([\da-fA-F]+);")


def _decode_html_entities(text: str) -> str:
    text = _HTML_NAMED_ENTITY.sub(lambda m: chr(name2codepoint[m.group(1)]), text)
    try:
        text = _HTML_DECIMAL_ENTITY.sub(lambda m: chr(int(m.group(1))), text)
    except (ValueError, OverflowError):
        pass
    try:
        text = _HTML_HEX_ENTITY.sub(lambda m: chr(int(m.group(1), 16)), text)
    except (ValueError, OverflowError):
        pass
    return text


def slugify(text: str) -> str:
    """Match python-slugify's defaults for Latin text; other scripts become separators."""
    text = unicodedata.normalize("NFKD", text.replace("'", "-")).translate(_SLUG_LETTERS)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = unicodedata.normalize("NFKD", _decode_html_entities(text)).lower().replace("'", "")
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")


def _urljoin(*parts: str) -> str:
    return "/".join(
        p for p in [x.strip("/") if i < len(parts) - 1 else x.lstrip("/") for i, x in enumerate(parts)] if p.strip()
    )


class AugmentedHTTPError(Exception):
    pass


def response_raise_for_status(resp: Response) -> None:
    try:
        resp.raise_for_status()
    except HTTPError as e:
        raise AugmentedHTTPError(f"{resp.text}") from e


class CallerLocation(TypedDict):
    caller_functionname: str
    caller_filename: str
    caller_lineno: int


def get_caller_location() -> CallerLocation | None:
    frame = inspect.currentframe()
    while frame:
        frame = frame.f_back
        if frame is None:
            return None

        mod = frame.f_globals.get("__name__")
        # NOTE[matt] we know this is only called from braintrust code,
        # so we can iterate up the callstack until we a frame that isn't
        # braintrust code and know that's our first user caller.
        if mod and not mod.startswith("braintrust."):
            return CallerLocation(
                caller_functionname=frame.f_code.co_name,
                caller_filename=frame.f_code.co_filename,
                caller_lineno=frame.f_lineno,
            )

    return None


T = TypeVar("T")


@dataclass
class _LazyValueResolvedState(Generic[T]):
    value: T
    has_succeeded: Literal[True] = True


@dataclass
class _LazyValuePendingState:
    has_succeeded: Literal[False] = False


_LazyValueState = _LazyValueResolvedState[T] | _LazyValuePendingState


class LazyValue(Generic[T]):
    """A simple wrapper around a callable object which computes the value
    on-demand and saves it for future retrievals.
    """

    def __init__(self, callable: Callable[[], T], use_mutex: bool):
        self.callable = callable
        self.mutex = threading.Lock() if use_mutex else None
        self._state: _LazyValueState[T] = _LazyValuePendingState()
        if use_mutex:
            _MUTEX_LAZY_VALUES.add(self)

    @property
    def has_succeeded(self) -> bool:
        return self._state.has_succeeded

    @property
    def value(self) -> T | None:
        return self._state.value if self._state.has_succeeded == True else None

    def get(self) -> T:
        # Short-circuit check `has_succeeded`. This should be fine because
        # setting `_state` is atomic and python should have sequentially
        # consistent semantics, so we'll observe the write to
        # `self._state.value` as well.
        # https://docs.python.org/3/faq/library.html#what-kinds-of-global-value-mutation-are-thread-safe
        if self._state.has_succeeded == True:
            return self._state.value
        # Release the mutex we acquired, even if `callable` forks and the child
        # replaces `self.mutex`.
        mutex = self.mutex
        if mutex:
            mutex.acquire()
        try:
            if self._state.has_succeeded == False:
                res = self.callable()
                self._state = _LazyValueResolvedState(value=res)
            return self._state.value
        finally:
            if mutex:
                mutex.release()

    def get_sync(self) -> tuple[bool, T | None]:
        """Returns a tuple of (has_succeeded, value) without triggering evaluation."""
        if self._state.has_succeeded:
            # should be fine without the mutex check
            return (True, self._state.value)
        return (False, None)


_MUTEX_LAZY_VALUES: "weakref.WeakSet[LazyValue[Any]]" = weakref.WeakSet()


def _reset_lazy_value_mutexes_after_fork() -> None:
    # A parent thread that was computing a value does not exist in the child, so
    # it would never release the inherited mutex.
    for lazy_value in list(_MUTEX_LAZY_VALUES):
        lazy_value.mutex = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_lazy_value_mutexes_after_fork)


_MARK_ASYNC_WRAPPER_UNDERLYING_CALLABLE_ATTRIBUTE = "_MarkAsyncWrapper_underlying_callable"


# A wrapper class to enable explicitly marking a callable object as async. This
# can be useful for scenarios where the user wants to provide an awaitable
# function that is not recognized as async with `inspect.iscoroutinefunction`.
#
# Note: Python 3.12 provides a `inspect.markcoroutinefunction` function which
# serves a similar purpose, but we do this ourselves in case this function is
# not available.
class MarkAsyncWrapper:
    def __init__(self, callable):
        setattr(self, _MARK_ASYNC_WRAPPER_UNDERLYING_CALLABLE_ATTRIBUTE, callable)
        setattr(self, BT_IS_ASYNC_ATTRIBUTE, True)

    def __getattribute__(self, name):
        if name in [_MARK_ASYNC_WRAPPER_UNDERLYING_CALLABLE_ATTRIBUTE, BT_IS_ASYNC_ATTRIBUTE]:
            return object.__getattribute__(self, name)
        else:
            return object.__getattribute__(
                object.__getattribute__(self, _MARK_ASYNC_WRAPPER_UNDERLYING_CALLABLE_ATTRIBUTE), name
            )

    def __call__(self, *args, **kwargs):
        return object.__getattribute__(self, _MARK_ASYNC_WRAPPER_UNDERLYING_CALLABLE_ATTRIBUTE)(*args, **kwargs)


def bt_iscoroutinefunction(f):
    return inspect.iscoroutinefunction(f) or inspect.isasyncgenfunction(f) or getattr(f, BT_IS_ASYNC_ATTRIBUTE, False)


def add_azure_blob_headers(headers: dict[str, str], url: str) -> None:
    # According to https://stackoverflow.com/questions/37824136/put-on-sas-blob-url-without-specifying-x-ms-blob-type-header,
    # there is no way to avoid including this.
    if "blob.core.windows.net" in url:
        headers["x-ms-blob-type"] = "BlockBlob"
