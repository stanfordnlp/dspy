"""Static contracts for caching and constant utilities, checked by ty rather than executed by pytest.

Deliberately invalid calls use ignores to assert expected diagnostics. Unused-ignore
errors make these checks fail if type safety is lost.
"""

from typing import Literal

from typing_extensions import assert_type

from dspy.utils.caching import DSPY_CACHEDIR, create_subdir_in_cachedir, default_cache_dir
from dspy.utils.constants import IS_TYPE_UNDEFINED


def check_caching_and_constants() -> None:
    assert_type(default_cache_dir(), str)
    assert_type(DSPY_CACHEDIR, str)
    assert_type(create_subdir_in_cachedir("embeddings"), str)
    assert_type(IS_TYPE_UNDEFINED, Literal["IS_TYPE_UNDEFINED"])

    default_cache_dir("unexpected")  # ty: ignore[too-many-positional-arguments]
    create_subdir_in_cachedir(123)  # ty: ignore[invalid-argument-type]
    create_subdir_in_cachedir()  # ty: ignore[missing-argument]
