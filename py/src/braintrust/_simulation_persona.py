"""Validation for the hosted cascade simulated-user configuration."""

import json
import math
from copy import deepcopy

from jsonschema import Draft7Validator, validators


def _object(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


def _choices(words):
    return {"enum": words.split()}


def _list(items, upper):
    return {"type": "array", "items": items, "minItems": 1, "maxItems": upper}


_text = {"type": "string", "pattern": r"\S"}
_level = _choices("low normal high")
_frequency = _choices("none some lots low normal high")
_persona = _object(
    {
        "voice": _text,
        "speech_rate": _level,
        "fillers": _frequency,
        "pauses": _frequency,
        "expressiveness": _object(
            {
                "level": _choices("none mild strong low normal high"),
                "emotion": _choices("neutral frustrated excited tired anxious"),
            },
            ["level"],
        ),
    },
    ["voice"],
)
_script = _object(
    {
        "excuse": {**_text, "maxLength": 200},
        "side": _list(
            _object({"speaker": _choices("user stranger"), "text": {**_text, "maxLength": 300}}, ["speaker", "text"]),
            8,
        ),
    },
    ["excuse", "side"],
)
_voice = _object(
    {
        "type": {"const": "cascade"},
        "persona": _persona,
        "line": _choices("webrtc phone bluetooth"),
        "ambience": _object(
            {
                "scene": _choices(
                    "field hallway laundry living-room meeting office park river cafe cafeteria kitchen restaurant square bus car station street subway"
                ),
                "offset_db": {"type": "number", "minimum": -10, "maximum": 10},
            },
            ["scene"],
        ),
        "patience": _level,
        "max_turns": {"type": "integer", "minimum": 1},
        "cross_talk": _object(
            {
                "count": {"type": "integer", "minimum": 1, "maximum": 10},
                "expected_replies": {"type": "integer", "minimum": 1, "maximum": 50},
                "unannounced": {"type": "number", "minimum": 0, "maximum": 1},
                "stranger_voice": _text,
                "scripts": _list(_script, 50),
                "seed": {"type": "integer"},
            }
        ),
    },
    ["type", "persona"],
)
_behavior = {"instructions": _text, "goal": _text, "voice": _voice}


# JSON Schema also accepts numbers such as Decimal and NaN that the wire encoder rejects.
def _json_number(checker, value):
    return (isinstance(value, int) and not isinstance(value, bool)) or (
        isinstance(value, float) and math.isfinite(value)
    )


_PersonaValidator = validators.extend(
    Draft7Validator, type_checker=Draft7Validator.TYPE_CHECKER.redefine("number", _json_number)
)
_config = _PersonaValidator(_object({"name": _text, **_behavior}, ["name", "instructions", "voice"]))
_patch = _PersonaValidator(_object(_behavior))


def validated(value, *, patch=False):
    """Return an independent snapshot. Avoid exposing input values in errors."""
    result = deepcopy(value)
    error = next((_patch if patch else _config).iter_errors(result), None)
    if error is not None:
        where = ".".join(map(str, error.absolute_path)) or "persona"
        raise ValueError(f"Invalid simulated user {where} ({error.validator})")
    try:
        json.dumps(result, allow_nan=False)
    except (ValueError, TypeError):
        raise ValueError("Invalid simulated user: configuration cannot be encoded as JSON") from None
    return result
