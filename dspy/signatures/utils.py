from collections.abc import Mapping
from typing import Literal

from pydantic.fields import FieldInfo


def get_dspy_field_type(field: FieldInfo) -> Literal["input", "output"]:
    extra = field.json_schema_extra
    field_type = extra.get("__dspy_field_type") if isinstance(extra, Mapping) else None
    if isinstance(field_type, str):
        if field_type == "input":
            return "input"
        if field_type == "output":
            return "output"
    raise ValueError(f"Field {field} does not have a __dspy_field_type")
