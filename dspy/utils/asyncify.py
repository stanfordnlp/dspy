from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Any, Callable, Coroutine, ParamSpec, TypeVar, cast

from dspy.utils.lazy_import import require

if TYPE_CHECKING:
    import anyio.to_thread
else:
    anyio = require("anyio")

logger = logging.getLogger(__name__)

P = ParamSpec("P")
T = TypeVar("T")

_limiter: anyio.CapacityLimiter | None = None
# asyncify calls started and not finished, to warn once when they exceed the limit and queue.
_pending = 0
_warned_full = False


def get_async_max_workers() -> int:
    from dspy.dsp.utils.settings import settings

    # Settings is an open mapping; narrow this known setting at its consumer.
    return cast(int, settings.async_max_workers)


def get_limiter() -> anyio.CapacityLimiter:
    async_max_workers = get_async_max_workers()

    global _limiter
    if _limiter is None:
        _limiter = anyio.CapacityLimiter(async_max_workers)
    elif _limiter.total_tokens != async_max_workers:
        _limiter.total_tokens = async_max_workers

    return _limiter


def asyncify(program: Callable[P, T]) -> Callable[P, Coroutine[Any, Any, T]]:
    """
    Wraps a DSPy program so that it can be called asynchronously. This is useful for running a
    program in parallel with another task (e.g., another DSPy program).

    This implementation propagates the current thread's configuration context to the worker thread.

    Args:
        program: The DSPy program to be wrapped for asynchronous execution.

    Returns:
        An async function: An async function that, when awaited, runs the program in a worker thread.
            The current thread's configuration context is inherited for each call.
    """

    async def async_program(*args: P.args, **kwargs: P.kwargs) -> T:
        global _pending, _warned_full
        partial_f = functools.partial(program, *args, **kwargs)
        limiter = get_limiter()
        _pending += 1
        try:
            if not _warned_full and _pending > limiter.total_tokens:
                _warned_full = True
                logger.warning(
                    "dspy.asyncify runs at most %d programs at once (async_max_workers), so calls are now waiting "
                    "for a free slot and their latency grows. To run more at once, raise the limit with "
                    "dspy.configure(async_max_workers=...) or call `await program.acall(...)` for modules with a "
                    "native async path, such as dspy.Predict and dspy.ChainOfThought. This warning is shown once.",
                    limiter.total_tokens,
                )
            return await anyio.to_thread.run_sync(partial_f, abandon_on_cancel=True, limiter=limiter)
        finally:
            _pending -= 1

    return async_program
