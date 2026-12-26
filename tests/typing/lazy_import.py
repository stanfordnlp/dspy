"""Static contracts for lazy-import utilities, checked by ty rather than executed by pytest.

Deliberately invalid calls use ignores to assert expected diagnostics. Unused-ignore
errors make these checks fail if the functions stop rejecting invalid calls.
"""

import types
from typing import NoReturn

from typing_extensions import assert_type

from dspy.utils.lazy_import import _MissingModule, is_available, require


def expects_int(value: int) -> int:
    return value


def check_lazy_import_contracts() -> None:
    # 1. is_available returns bool (note: @functools.cache preserves return type and Hashable args)
    assert_type(is_available("numpy"), bool)
    is_available(["not-hashable"])  # ty: ignore[invalid-argument-type]

    # 2. require returns types.ModuleType (not erased to Any) and enforces keyword-only options
    mod = require("numpy")
    assert_type(mod, types.ModuleType)
    assert_type(mod.__name__, str)
    assert_type(require("numpy", extra="numpy", feature="dspy.Embeddings"), types.ModuleType)
    assert_type(require("numpy", extra=None, feature=None), types.ModuleType)

    expects_int(mod)  # ty: ignore[invalid-argument-type]
    require(123)  # ty: ignore[invalid-argument-type]
    require("numpy", "numpy")  # ty: ignore[too-many-positional-arguments]
    require("numpy", extra=123)  # ty: ignore[invalid-argument-type]
    require("numpy", feature=123)  # ty: ignore[invalid-argument-type]

    # 3. _MissingModule requires a typed _FrameData mapping
    missing = _MissingModule(
        "nonexistent",
        "nonexistent is required",
        {
            "filename": "example.py",
            "lineno": 1,
            "function": "<module>",
            "code_context": None,
        },
    )
    _MissingModule(
        "nonexistent",
        "msg",
        {"filename": "example.py"},  # ty: ignore[invalid-argument-type, missing-typed-dict-key]
    )

    # 4. Accessing any attribute on _MissingModule never returns (always raises ImportError)
    assert_type(missing.__getattr__("anything"), NoReturn)
