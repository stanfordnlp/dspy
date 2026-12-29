"""Static contracts for source lookup, checked by ty rather than executed by pytest."""

import inspect
from types import FrameType, TracebackType

from typing_extensions import assert_type

from dspy.utils.source import getsource


class Example:
    def method(self) -> None:
        pass


def check_getsource_contracts(frame: FrameType, traceback: TracebackType) -> None:
    assert_type(getsource(inspect), str)
    assert_type(getsource(Example), str)
    assert_type(getsource(check_getsource_contracts), str)
    assert_type(getsource(Example().method), str)
    assert_type(getsource(check_getsource_contracts.__code__), str)
    assert_type(getsource(frame), str)
    assert_type(getsource(traceback), str)

    getsource(123)  # ty: ignore[invalid-argument-type]
