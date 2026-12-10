"""Static contract for the field-role reader, checked by ty rather than pytest."""

from typing import Literal

from pydantic.fields import FieldInfo
from typing_extensions import assert_type

from dspy.signatures.utils import get_dspy_field_type


def check_field_role() -> None:
    assert_type(get_dspy_field_type(FieldInfo()), Literal["input", "output"])
    get_dspy_field_type("input")  # ty: ignore[invalid-argument-type]
    get_dspy_field_type(None)  # ty: ignore[invalid-argument-type]
