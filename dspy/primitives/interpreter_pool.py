"""An interpreter factory that starts interpreters ahead of need."""

from __future__ import annotations

import logging
import queue
import threading
import weakref
from typing import Any, Callable

from dspy.primitives.code_interpreter import CodeInterpreter
from dspy.primitives.libraries import Libraries
from dspy.primitives.python_interpreter import PythonInterpreter

logger = logging.getLogger(__name__)


class InterpreterPool:
    """An ``interpreter_factory`` that keeps interpreters started ahead of need.

    Each call returns a fresh interpreter from ``factory`` that has started and has run no code. The pool starts ``size``
    interpreters in the background and replaces each one it hands out. When none is ready, a call starts one itself. If
    that fails, the call returns it unstarted, so that the caller can handle the failure. A pooled ``PythonInterpreter``
    has dspy installed, and usually already imported, which is what ``dspy.Flex`` imports first.

    Pass it wherever an ``interpreter_factory`` goes:

    ```python
    pool = dspy.InterpreterPool(size=2)
    program = dspy.Flex(MySignature, interpreter_factory=pool)
    ```

    An idle interpreter is a running sandbox process: a ``PythonInterpreter`` with dspy loaded holds about 400 MB,
    so size the pool to your memory. One interpreter hides the start-up cost when each call spends longer in LM
    calls than a sandbox takes to start; calls that run back to back, or in parallel threads, need one per call in
    flight. ``factory`` must return interchangeable interpreters, since the pool calls it ahead of time. Idle
    interpreters are shut down by ``close()``, when the pool is garbage-collected, and at exit.

    If your modules use ``libraries``, give them to the pool too: ``dspy.InterpreterPool(libraries=shop)``. Its
    interpreters start with them. A module that needs a library the pool lacks raises an error.
    """

    def __init__(
        self, factory: Callable[[], CodeInterpreter] = PythonInterpreter, size: int = 1, libraries: Libraries | Any = ()
    ) -> None:
        if size < 1:
            raise ValueError("size must be at least 1")
        self._factory = factory
        self._size = size
        self._libraries = Libraries(libraries)
        self._starting = 0
        self._ready: queue.Queue[CodeInterpreter] = queue.Queue()
        self._lock = threading.Lock()
        self._closed = False
        # Shuts the idle interpreters down when the pool is closed, garbage-collected, or the process exits.
        self._finalizer = weakref.finalize(self, _shut_down_idle, self._ready)
        self._refill()

    @property
    def execution_instructions(self) -> str:
        return getattr(self._factory, "execution_instructions", "") or ""

    def __call__(self) -> CodeInterpreter:
        try:
            interpreter = self._ready.get_nowait()
        except queue.Empty:
            interpreter = None
        self._refill()
        return interpreter if interpreter is not None else self._cold()

    def close(self) -> None:
        """Shut down the idle interpreters and stop starting new ones."""
        with self._lock:
            self._closed = True
        self._finalizer()

    def __enter__(self) -> InterpreterPool:
        return self

    def __copy__(self) -> InterpreterPool:
        return self  # copies of a program share its pool, as they share its LM

    def __deepcopy__(self, memo: dict) -> InterpreterPool:
        return self

    def __reduce__(self) -> tuple:
        # Saved with a program: its interpreters are processes, so loading it makes a new pool like this one.
        return type(self), (self._factory, self._size, *([self._libraries] if self._libraries else []))

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _refill(self) -> None:
        """Start interpreters until ``size`` are ready or starting."""
        with self._lock:
            missing = 0 if self._closed else self._size - self._ready.qsize() - self._starting
            self._starting += max(missing, 0)
        for _ in range(missing):
            threading.Thread(target=self._start_one, name="dspy-interpreter-pool", daemon=True).start()

    def _start_one(self) -> None:
        try:
            interpreter = self._started()
        except Exception:
            # A call that finds no interpreter ready starts its own, and surfaces the failure there.
            logger.debug("InterpreterPool could not start an interpreter", exc_info=True)
            with self._lock:
                self._starting -= 1
            return
        with self._lock:
            self._starting -= 1
            if not self._closed:
                self._ready.put(interpreter)
                return
        _shut_down(interpreter)

    def _cold(self) -> CodeInterpreter:
        """A new interpreter for a call that found none ready: started, like the others, unless it cannot be. Then it
        is handed out as the factory makes it, for the caller to start and handle the failure, as an RLM does by
        running without dspy."""
        try:
            return self._started()
        except Exception:
            logger.debug("InterpreterPool could not start an interpreter for a call", exc_info=True)
            return self._new()

    def _started(self) -> CodeInterpreter:
        """A new interpreter, started. The interpreters the pool hands out have started, so one that lacks a module's
        libraries is refused by every module that needs them, not only by those that got a pre-started one."""
        interpreter = self._new()
        try:
            if isinstance(interpreter, PythonInterpreter):
                # Flex and RLM add the dspy bundle to their interpreters, which must happen before one starts.
                interpreter.provide_dspy()
            interpreter.start()
        except BaseException:
            _shut_down(interpreter)
            raise
        return interpreter

    def _new(self) -> CodeInterpreter:
        """An interpreter from the factory, given the pool's libraries."""
        interpreter = self._factory()
        provide = getattr(interpreter, "provide", None)
        if self._libraries and callable(provide):
            provide(self._libraries)
        return interpreter


def _shut_down_idle(ready: queue.Queue[CodeInterpreter]) -> None:
    while True:
        try:
            interpreter = ready.get_nowait()
        except queue.Empty:
            return
        _shut_down(interpreter)


def _shut_down(interpreter: CodeInterpreter) -> None:
    # One that fails (its process already gone, say) does not keep the others running.
    try:
        interpreter.shutdown()
    except Exception:
        logger.debug("InterpreterPool could not shut down an idle interpreter", exc_info=True)
