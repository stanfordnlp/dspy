import dataclasses
import datetime
import enum
import functools
import json
import math
import re
import uuid
from typing import Any

# Python formats floats with |x| < 1e-4 in scientific notation with a leading zero on
# single-digit negative exponents (e-05..e-09). orjson formats 1e-5 <= |x| < 1e-4 in
# fixed decimal (0.00001) and omits the leading zero for e-6..e-9. Matching JSON string
# tokens first keeps literal "1e-05" text inside strings untouched.
_JSON_STRING_OR_SMALL_FLOAT = re.compile(r'"(?:[^"\\]+|\\.)*"|(-?\d+(?:\.\d+)?)e-0([5-9])(?!\d)')


def _format_small_float(match: re.Match[str]) -> str:
    mantissa = match.group(1)
    if mantissa is None:
        return match.group(0)
    exponent = match.group(2)
    if exponent == "5":
        if mantissa.startswith("-"):
            return f"-0.0000{mantissa[1:].replace('.', '')}"
        return f"0.0000{mantissa.replace('.', '')}"
    return f"{mantissa}e-{exponent}"


def _finite(obj: Any) -> Any:
    """Replace non-finite floats with None, the way orjson wrote them.

    Stdlib json writes bare `NaN` and `Infinity` tokens, which are not valid JSON, so
    an object holding one would produce output that strict parsers reject.
    """
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {key: _finite(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(value) for value in obj]
    return obj


def _sorted(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {key: _sorted(obj[key]) for key in sorted(obj)}
    if isinstance(obj, (list, tuple)):
        return [_sorted(value) for value in obj]
    return obj


def _default(obj: Any, sort_keys: bool) -> Any:
    if isinstance(obj, (datetime.datetime, datetime.date, datetime.time)):
        return obj.isoformat()
    if isinstance(obj, uuid.UUID):
        return str(obj)
    if isinstance(obj, enum.Enum):
        return _finite(_sorted(obj.value) if sort_keys else obj.value)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        # Like orjson: skip private fields and keep declaration order, even when sorting keys.
        data = {field.name: getattr(obj, field.name) for field in dataclasses.fields(obj) if not field.name.startswith("_")}
        ordered = {key: _sorted(value) for key, value in data.items()} if sort_keys else data
        return _finite(ordered)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = False) -> str:
    """Serialize `obj` to JSON the way DSPy did with orjson.

    Output is compact (or indented with `indent`), keeps non-ASCII characters as-is, and serializes
    datetimes, dates, times, UUIDs, enums, dataclasses, and small-exponent floats like orjson did.
    Cache keys hash this output, so changing its format invalidates existing caches.
    """
    result = json.dumps(
        _finite(_sorted(obj) if sort_keys else obj),
        ensure_ascii=False,
        indent=indent,
        separators=None if indent else (",", ":"),
        allow_nan=False,
        default=functools.partial(_default, sort_keys=sort_keys),
    )
    if "e-0" in result:
        return _JSON_STRING_OR_SMALL_FLOAT.sub(_format_small_float, result)
    return result
