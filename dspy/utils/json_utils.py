import dataclasses
import datetime
import enum
import json
import uuid
from typing import Any


def _default(obj: Any) -> Any:
    if isinstance(obj, (datetime.datetime, datetime.date, datetime.time)):
        return obj.isoformat()
    if isinstance(obj, uuid.UUID):
        return str(obj)
    if isinstance(obj, enum.Enum):
        return obj.value
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {field.name: getattr(obj, field.name) for field in dataclasses.fields(obj)}
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = False) -> str:
    """Serialize `obj` to JSON the way DSPy did with orjson.

    Output is compact (or indented with `indent`), keeps non-ASCII characters as-is, and serializes
    datetimes, dates, times, UUIDs, enums, and dataclasses like orjson did. Cache keys hash this
    output, so changing its format invalidates existing caches.
    """
    return json.dumps(
        obj,
        ensure_ascii=False,
        indent=indent,
        separators=None if indent else (",", ":"),
        sort_keys=sort_keys,
        default=_default,
    )
