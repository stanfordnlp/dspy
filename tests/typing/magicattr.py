"""Static contracts for magicattr utilities, checked by ty rather than executed by pytest.

Unused-ignore errors make these checks fail if invalid calls become accepted.
"""

from typing import Any

from typing_extensions import assert_type

from dspy.utils import magicattr


def check_magicattr_contracts(obj: object) -> None:
    assert_type(magicattr.get(obj, "value"), Any)
    assert_type(magicattr.get(obj, "value", default=None), Any)
    assert_type(magicattr.set(obj, "value", 1), None)
    assert_type(magicattr.delete(obj, "value"), None)
    assert_type(magicattr.lookup(obj, "value"), tuple[Any, Any, bool])

    magicattr.get(obj, 123)  # ty: ignore[invalid-argument-type]
    magicattr.get(obj, "value", 1)  # ty: ignore[no-matching-overload]
    magicattr.get(obj, "value", fallback=1)  # ty: ignore[no-matching-overload]
    magicattr.set(obj, 123, 1)  # ty: ignore[invalid-argument-type]
    magicattr.delete(obj, 123)  # ty: ignore[invalid-argument-type]
    magicattr.lookup(obj, 123)  # ty: ignore[invalid-argument-type]
