import dataclasses
import json
import math
import warnings
from collections.abc import Callable, Mapping
from functools import cache
from typing import Any, NamedTuple, cast, overload


try:
    import jiter

    _HAS_JITER = True
except ImportError:
    _HAS_JITER = False


class _LoggerTypes(NamedTuple):
    Span: type
    Experiment: type
    Dataset: type
    Logger: type
    BaseAttachment: type
    ReadonlyAttachment: type


@cache
def _logger_types() -> _LoggerTypes:
    # Imported lazily to avoid circular imports, and cached because `_to_bt_safe` runs per logged value.
    from braintrust.logger import BaseAttachment, Dataset, Experiment, Logger, ReadonlyAttachment, Span

    return _LoggerTypes(Span, Experiment, Dataset, Logger, BaseAttachment, ReadonlyAttachment)


def _to_bt_safe(v: Any, copy_dataclass_field: Callable[[Any, int], Any] | None = None, depth: int = 0) -> Any:
    """
    Converts the object to a Braintrust-safe representation (i.e. Attachment objects are safe (specially handled by background logger)).

    `copy_dataclass_field(value, depth)` converts dataclass field values. `bt_safe_deep_copy` passes its own
    walker and the fields' depth so they share its cycle and depth tracking; without it, the dataclass
    starts a new `bt_safe_deep_copy`.
    """
    # Fast path: check primitives via type identity before hitting
    # isinstance checks against abstract classes or Pydantic model_dump.
    if v is None or v is True or v is False:
        return v
    tv = type(v)
    if tv is int or tv is str:
        return v
    if tv is float or isinstance(v, float):
        if math.isnan(v):
            return "NaN"
        if math.isinf(v):
            return "Infinity" if v > 0 else "-Infinity"
        return v
    # Catch str/int subclasses (e.g. str-enums like SpanTypeAttribute)
    if isinstance(v, (int, str)):
        return v

    Span, Experiment, Dataset, Logger, BaseAttachment, ReadonlyAttachment = _logger_types()

    if isinstance(v, Span):
        return "<span>"

    if isinstance(v, Experiment):
        return "<experiment>"

    if isinstance(v, Dataset):
        return "<dataset>"

    if isinstance(v, Logger):
        return "<logger>"

    if isinstance(v, BaseAttachment):
        return v

    if isinstance(v, ReadonlyAttachment):
        return v.reference

    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        if copy_dataclass_field is None:
            return bt_safe_deep_copy(v)
        return _dataclass_to_dict(v, copy_dataclass_field, depth)

    # Pydantic model classes (not instances) with model_json_schema
    if isinstance(v, type) and hasattr(v, "model_json_schema") and callable(cast(Any, v).model_json_schema):
        try:
            return cast(Any, v).model_json_schema()
        except Exception:
            pass

    # Attempt to dump a Pydantic v2 `BaseModel`.
    # Suppress Pydantic serializer warnings that arise from generic/discriminated-union
    # models (e.g. OpenAI's ParsedResponse[T]).  See
    # https://github.com/braintrustdata/braintrust-sdk-python/issues/60
    if hasattr(v, "model_dump"):
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Pydantic serializer warnings", category=UserWarning)
                return cast(Any, v).model_dump(exclude_none=True)
        except (AttributeError, TypeError):
            pass

    # Attempt to dump a Pydantic v1 `BaseModel`.
    if hasattr(v, "dict") and not isinstance(v, type):
        try:
            return cast(Any, v).dict(exclude_none=True)
        except (AttributeError, TypeError):
            pass

    # Note: we avoid using copy.deepcopy, because it's difficult to
    # guarantee the independence of such copied types from their origin.
    # E.g. the original type could have a `__del__` method that alters
    # some shared internal state, and we need this deep copy to be
    # fully-independent from the original.

    # We pass `encoder=BraintrustStrEncoder` since we've already tried converting rich objects to json safe objects.
    return bt_loads(bt_dumps(v, encoder=BraintrustStrEncoder))


def _dataclass_to_dict(v: Any, copy_field: Callable[[Any, int], Any], depth: int) -> dict[str, Any]:
    # Use manual field iteration instead of dataclasses.asdict() because
    # asdict() deep-copies values, which breaks objects like Attachment
    # that contain non-copyable items (thread locks, file handles, etc.)
    result = {}
    for f in dataclasses.fields(v):
        try:
            result[f.name] = copy_field(getattr(v, f.name), depth)
        except Exception:
            # Keep the other fields (and any attachments in them) when one can't be read.
            result[f.name] = f"<non-sanitizable: {type(v).__name__}.{f.name}>"
    return result


# Braintrust fails a whole logs request (HTTP 500) when a row has containers more than
# about 98 levels below it, which drops every other row sent with it. Log records are
# copied from the row down, so stop a few levels short of that.
MAX_DEPTH = 96


# Slow-path versions of _deep_copy_object's inline float and key handling, for values
# _to_bt_safe converts into new containers. Module-level so bt_safe_deep_copy stays cheap to call.
def _json_safe_float(v: float) -> Any:
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return "Infinity" if v > 0 else "-Infinity"
    return v


def _json_safe_key(k: Any) -> str:
    if type(k) is str:
        return k
    try:
        return str(k)
    except Exception:
        return f"<non-stringifiable-key: {type(k).__name__}>"


def _cap_converted(v: Any, depth: int, max_depth: int, visited: set[int]) -> Any:
    # Give containers, keys, and floats the same JSON-safe handling as _deep_copy_object
    # (and bound nesting and break cycles), so attachment extraction and bt_dumps can rely
    # on them. Other leaf values (bytes, datetimes, attachments) are left as the conversion
    # returned them, for bt_dumps and the attachment uploader to handle.
    tv = type(v)
    if tv is float or isinstance(v, float):
        return _json_safe_float(v)
    if not (tv is dict or tv is list or tv is tuple or isinstance(v, set)):
        return v
    if depth >= max_depth:
        return "<max depth exceeded>"
    obj_id = id(v)
    if obj_id in visited:
        return "<circular reference>"
    visited.add(obj_id)
    try:
        if tv is dict:
            return {_json_safe_key(k): _cap_converted(x, depth + 1, max_depth, visited) for k, x in v.items()}
        return [_cap_converted(x, depth + 1, max_depth, visited) for x in v]
    finally:
        visited.discard(obj_id)


@overload
def bt_safe_deep_copy(
    obj: Mapping[str, Any],
    max_depth: int = ...,
) -> dict[str, Any]: ...


@overload
def bt_safe_deep_copy(
    obj: list[Any],
    max_depth: int = ...,
) -> list[Any]: ...


@overload
def bt_safe_deep_copy(
    obj: Any,
    max_depth: int = ...,
) -> Any: ...
def bt_safe_deep_copy(obj: Any, max_depth: int = MAX_DEPTH):
    """
    Creates a deep copy of the given object and converts rich objects to Braintrust-safe representations. See `_to_bt_safe` for more details.

    Args:
        obj: Object to deep copy and sanitize.
        max_depth: Maximum depth to copy.

    Returns:
        Deep copy of the object.
    """
    # Track visited objects to detect circular references
    visited: set[int] = set()
    visited_add = visited.add
    visited_discard = visited.discard

    def _deep_copy_object(v: Any, depth: int = 0) -> Any:
        # Fast path: primitives don't need deep copy or circular ref tracking.
        tv = type(v)
        if tv is str or tv is int or tv is bool or v is None:
            return v
        if tv is float:
            return v if math.isfinite(v) else _json_safe_float(v)

        # Built-in containers can skip the checks for scalar subclasses.
        is_dict = tv is dict
        is_sequence = tv is list or tv is tuple
        if not (is_dict or is_sequence):
            if isinstance(v, float):
                return _json_safe_float(v)
            if isinstance(v, (int, str)):
                return v

        if depth >= max_depth:
            return "<max depth exceeded>"

        obj_id = id(v)
        if obj_id in visited:
            return "<circular reference>"
        visited_add(obj_id)
        next_depth = depth + 1
        try:
            # Fast paths for builtin containers (the most common values in log data).
            # Type identity checks avoid the slow isinstance(v, Mapping) for them.
            if is_dict or (not is_sequence and isinstance(v, Mapping)):
                result = {}
                for k in v:
                    if type(k) is str:
                        key_str = k
                    else:
                        try:
                            key_str = str(k)
                        except Exception:
                            key_str = f"<non-stringifiable-key: {type(k).__name__}>"
                    result[key_str] = _deep_copy_object(v[k], next_depth)
                return result
            # list/tuple here also covers subclasses such as namedtuples.
            if is_sequence or isinstance(v, (list, tuple, set)):
                return [_deep_copy_object(x, next_depth) for x in v]

            try:
                # Dataclass fields go back through this walker so nested attachments keep
                # their identity and share its cycle/depth tracking.
                converted = _to_bt_safe(v, _deep_copy_object, next_depth)
            except Exception:
                return f"<non-sanitizable: {type(v).__name__}>"
            # Other conversions (model_dump(), dict(), JSON round-trips) return fresh
            # containers that haven't been walked, so cap them from this object's depth.
            if not dataclasses.is_dataclass(v):
                return _cap_converted(converted, depth, max_depth, visited)
            return converted
        finally:
            visited_discard(obj_id)

    return _deep_copy_object(obj)


def _safe_str(obj: Any) -> str:
    try:
        return str(obj)
    except Exception:
        return f"<non-serializable: {type(obj).__name__}>"


def _to_json_safe(obj: Any) -> Any:
    """
    Handler for non-JSON-serializable objects. Returns a string representation of the object.
    """
    try:
        v = _to_bt_safe(obj)

        # JSON-safe representation of Attachment objects are their reference.
        # If we get this object at this point, we have to assume someone has already uploaded the attachment!
        if isinstance(v, _logger_types().BaseAttachment):
            v = v.reference

        return v
    except Exception:
        pass

    # When everything fails, try to return the string representation of the object
    return _safe_str(obj)


class BraintrustJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder for Braintrust objects."""

    def default(self, o: Any):
        return _to_json_safe(o)


class BraintrustStrEncoder(json.JSONEncoder):
    def default(self, o: Any):
        return _safe_str(o)


def bt_dumps(obj: Any, encoder: type[json.JSONEncoder] | None = BraintrustJSONEncoder, **kwargs: Any) -> str:
    """
    Serialize obj to a JSON-formatted string.

    Args:
        obj: Object to serialize
        encoder: JSONEncoder subclass to use, defaults to `BraintrustJSONEncoder`
        **kwargs: Additional arguments passed to `json.dumps`

    Returns:
        JSON string representation of obj
    """
    return json.dumps(obj, cls=encoder, allow_nan=False, sort_keys=True, **kwargs)


def bt_loads(s: str | bytes | bytearray, **kwargs: Any) -> Any:
    """
    Deserialize s (a str, bytes, or bytearray containing a JSON document) to a Python object.

    Uses jiter when installed and no extra json.loads kwargs are passed,
    falling back to the standard json library otherwise.

    Args:
        s: JSON document to deserialize
        **kwargs: Additional arguments (passed to json.loads)

    Returns:
        Python object representation of JSON document
    """
    if _HAS_JITER and not kwargs:
        try:
            data = s.encode("utf-8") if isinstance(s, str) else bytes(s)
            # pylint: disable=no-member  # jiter is a native extension, pylint can't introspect it
            return jiter.from_json(data)  # type: ignore[possibly-unbound]
        except Exception:
            pass

    return json.loads(s, **kwargs)
