"""Static contracts for syncify utilities, checked by ty rather than executed by pytest.

Deliberately invalid calls use ignores to assert expected diagnostics. Unused-ignore
errors make these checks fail if type safety is lost.
"""

from typing_extensions import assert_type

from dspy.primitives.module import Module
from dspy.utils.syncify import run_async, syncify


class AsyncCounter(Module):
    async def aforward(self, count: int) -> int:
        return count + 1


async def fetch_count() -> int:
    return 42


def check_run_async() -> None:
    assert_type(run_async(fetch_count()), int)

    run_async(42)  # ty: ignore[invalid-argument-type]
    run_async()  # ty: ignore[missing-argument]


def check_syncify(flag: bool) -> None:
    program = AsyncCounter()

    # In-place mode (default and explicit True) preserves the concrete Module subclass.
    assert_type(syncify(program), AsyncCounter)
    assert_type(syncify(program, in_place=True), AsyncCounter)

    # Wrapper mode returns a generic Module wrapper.
    assert_type(syncify(program, in_place=False), Module)
    assert_type(syncify(program, in_place=flag), Module)

    # Invalid calls are rejected.
    syncify("not a module")  # ty: ignore[no-matching-overload]
    syncify(program, in_place="yes")  # ty: ignore[no-matching-overload]
    syncify()  # ty: ignore[no-matching-overload]
