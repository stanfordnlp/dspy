import dataclasses
import datetime
import enum
import functools
import json
import math
import uuid
from typing import Any


def _prepare(obj: Any, sort_keys: bool) -> Any:
    if isinstance(obj, dict):
        keys = sorted(obj) if sort_keys else obj
        return {key: _prepare(obj[key], sort_keys) for key in keys}
    if isinstance(obj, (list, tuple)):
        return [_prepare(value, sort_keys) for value in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _default(obj: Any, sort_keys: bool) -> Any:
    if isinstance(obj, (datetime.datetime, datetime.date, datetime.time)):
        return obj.isoformat()
    if isinstance(obj, uuid.UUID):
        return str(obj)
    if isinstance(obj, enum.Enum):
        return _prepare(obj.value, sort_keys)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        # Like orjson: skip private fields and keep declaration order, even when sorting keys.
        return {
            field.name: _prepare(getattr(obj, field.name), sort_keys)
            for field in dataclasses.fields(obj)
            if not field.name.startswith("_")
        }
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = False) -> str:
    """Serialize `obj` to JSON the way DSPy did with orjson.

    Output is compact (or indented with `indent`), keeps non-ASCII characters as-is, and serializes
    datetimes, dates, times, UUIDs, enums, and dataclasses like orjson did. Non-finite floats become
    JSON null. Cache keys hash this output, so changing its format invalidates existing caches.
    """
    return json.dumps(
        _prepare(obj, sort_keys),
        ensure_ascii=False,
        allow_nan=False,
        indent=indent,
        separators=None if indent else (",", ":"),
        default=functools.partial(_default, sort_keys=sort_keys),
    )
