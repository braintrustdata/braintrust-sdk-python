import dataclasses
import json
import types
from typing import Any, Union, get_args, get_origin


def _deserialize_value(field_type: Any, value: Any) -> Any:
    if value is None:
        return None

    if isinstance(field_type, type) and issubclass(field_type, SerializableDataClass):
        if isinstance(value, dict):
            return field_type.from_dict_deep(value)
        return value

    origin = get_origin(field_type)
    if origin is list:
        args = get_args(field_type)
        if isinstance(value, list) and len(args) == 1:
            return [_deserialize_value(args[0], item) for item in value]
        return value

    if origin is Union or isinstance(field_type, types.UnionType):
        args = get_args(field_type)
        if isinstance(value, dict):
            for member in args:
                if isinstance(member, type) and issubclass(member, SerializableDataClass):
                    try:
                        return member.from_dict_deep(value)
                    except TypeError:
                        pass
            return value
        if isinstance(value, list):
            for member in args:
                if get_origin(member) is list and len(get_args(member)) == 1:
                    elem_type = get_args(member)[0]
                    return [_deserialize_value(elem_type, item) for item in value]
            return value
        return value

    return value


class SerializableDataClass:
    def as_dict(self):
        """Serialize the object to a dictionary."""
        return dataclasses.asdict(self)

    def as_json(self, **kwargs):
        """Serialize the object to JSON."""
        return json.dumps(self.as_dict(), **kwargs)

    def __getitem__(self, item: str):
        return getattr(self, item)

    @classmethod
    def from_dict(cls, d: dict):
        """Deserialize the object from a dictionary. This method
        is shallow and will not call from_dict() on nested objects."""
        fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in d.items() if k in fields}
        return cls(**filtered)

    @classmethod
    def from_dict_deep(cls, d: dict):
        """Deserialize the object from a dictionary. This method
        is deep and will call from_dict_deep() on nested objects."""
        fields = {f.name: f for f in dataclasses.fields(cls)}
        filtered = {k: _deserialize_value(fields[k].type, v) for k, v in d.items() if k in fields}
        return cls(**filtered)
