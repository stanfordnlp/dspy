"""An interpreter factory that starts interpreters ahead of need."""

from __future__ import annotations

import functools
import inspect
import logging
import queue
import threading
import weakref
from typing import Any, Callable

from dspy.primitives.code_interpreter import CodeInterpreter
from dspy.primitives.python_interpreter import PythonInterpreter

logger = logging.getLogger(__name__)

# Run in a reusing pool's sandbox once it has started: records the state that _RESET restores after each use, in a
# module of its own (see the InterpreterPool docstring for what is restored). dspy and the modules Flex and RLM
# sessions load are imported first, so their modules and classes are part of that state.
_BASELINE = r"""
def __dspy_record():
    import importlib, logging, os, sys, types
    import js
    import dspy
    import dspy.primitives.sandbox_guest

    for name in ("dspy.predict.flex", "dspy.predict.rlm", "dspy.adapters.xml_adapter", "dspy.clients.lm", "jsonschema"):
        try:
            importlib.import_module(name)
        except Exception:
            pass  # a session that needs it fails there

    settings = sys.modules["dspy.dsp.utils.settings"]

    reuse = sys.modules["_dspy_reuse"] = types.ModuleType("_dspy_reuse")
    loggers = {"": logging.root, **logging.root.manager.loggerDict}
    reuse.base = {
        "globals": {name: value for name, value in globals().items() if not name.startswith("__dspy_")},
        "modules": dict(sys.modules),
        "dicts": {name: dict(vars(module)) for name, module in sys.modules.items() if hasattr(module, "__dict__")},
        "classes": {
            value: dict(vars(value))
            for name, module in sys.modules.items() if hasattr(module, "__dict__")
            for value in list(vars(module).values()) if isinstance(value, type) and value.__module__ == name
        },
        "argv": list(sys.argv),
        "path": list(sys.path),
        "meta_path": list(sys.meta_path),
        "environ": dict(os.environ),
        "cwd": os.getcwd(),
        "settings": dict(settings.main_thread_config),
        "loggers": {
            name: (log.level, log.disabled, log.propagate, list(log.handlers), list(log.filters))
            for name, log in loggers.items() if isinstance(log, logging.Logger)
        },
        "logging_disable": logging.root.manager.disable,
        "js_globals": set(js.Object.getOwnPropertyNames(js.globalThis)),
        "files": __dspy_files(),
    }


def __dspy_files():
    import os
    found = set()
    for root in ("/tmp", "/sandbox", os.getcwd()):
        for folder, _, names in os.walk(root):
            found.add(folder)
            found.update(os.path.join(folder, name) for name in names)
    return found


__dspy_record()
del __dspy_record, __dspy_files
"""

# Run after each use: restores the state _BASELINE recorded. Modules imported since stay loaded, since dropping and
# importing some again (jsonschema's, for one) crashes Pyodide; only entries that code put in sys.modules itself go.
_RESET = r"""
def __dspy_reset():
    import logging, operator, os, random, shutil, sys
    import js

    settings = sys.modules["dspy.dsp.utils.settings"]
    base = sys.modules["_dspy_reuse"].base
    namespace = globals()
    for name in [name for name in namespace if name not in base["globals"]]:
        del namespace[name]
    namespace.update(base["globals"])

    for name in [name for name in sys.modules if name not in base["modules"]]:
        if getattr(sys.modules[name], "__spec__", None) is None:
            del sys.modules[name]
    sys.modules.update(base["modules"])
    for name, recorded in base["dicts"].items():
        current = vars(base["modules"][name])
        if current is namespace or name == "_dspy_reuse":
            continue
        for key in [key for key in current if key not in recorded]:
            if sys.modules.get(f"{name}.{key}", recorded) is not current[key]:  # a submodule imported since stays
                del current[key]
        for key, value in recorded.items():
            if current.get(key, current) is not value:
                current[key] = value

    for cls, recorded in base["classes"].items():
        current = vars(cls)
        if len(current) == len(recorded) and not any(map(operator.is_not, map(current.get, recorded), recorded.values())):
            continue
        for key in [key for key in current if key not in recorded]:
            delattr(cls, key)
        for key, value in recorded.items():
            if current.get(key, current) is not value:
                setattr(cls, key, value)

    sys.argv[:] = base["argv"]
    sys.path[:] = base["path"]
    sys.meta_path[:] = base["meta_path"]
    os.environ.clear()
    os.environ.update(base["environ"])
    os.chdir(base["cwd"])
    settings.main_thread_config.clear()
    settings.main_thread_config.update(base["settings"])

    for name, log in {"": logging.root, **logging.root.manager.loggerDict}.items():
        if isinstance(log, logging.Logger):
            level, disabled, propagate, handlers, filters = base["loggers"].get(name, (0, False, True, [], []))
            log.level, log.disabled, log.propagate = level, disabled, propagate
            log.handlers[:], log.filters[:] = handlers, filters
    logging.root.manager.disable = base["logging_disable"]
    logging.root.manager._clear_cache()

    for name in js.Object.getOwnPropertyNames(js.globalThis):
        if name not in base["js_globals"]:
            js.Reflect.deleteProperty(js.globalThis, name)

    for root in ("/tmp", "/sandbox", base["cwd"]):
        for folder, folders, names in os.walk(root):
            for name in names:
                if os.path.join(folder, name) not in base["files"]:
                    os.remove(os.path.join(folder, name))
            for name in list(folders):
                if os.path.join(folder, name) not in base["files"]:
                    shutil.rmtree(os.path.join(folder, name), ignore_errors=True)
                    folders.remove(name)
    random.seed()


__dspy_reset()
"""


class InterpreterPool:
    """An ``interpreter_factory`` that keeps interpreters started ahead of need.

    Each call returns a fresh interpreter from ``factory`` that has run no code, as ``factory()`` would, except that
    it is usually already started: the pool starts ``size`` interpreters in the background and starts a replacement
    whenever it hands one out, or after a start failed. When none is ready, a call returns a new, unstarted
    interpreter instead. A pooled ``PythonInterpreter`` has dspy installed, and usually already imported, which is
    what ``dspy.Flex`` imports first.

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

    With ``reuse=True``, ``shutdown()`` on a ``PythonInterpreter`` from the pool resets it and returns it to the pool
    instead of stopping its sandbox, so later calls skip the sandbox start, over a second of CPU-bound work each. The
    reset restores, as they were when the sandbox started: the global names, builtins, ``sys.modules`` entries
    code added itself, the attributes of the modules loaded then and of the classes they define (dspy's among them),
    ``sys.argv``, ``sys.path``, ``sys.meta_path``, ``os.environ``, the working directory, dspy's settings, logger
    levels and handlers, files created under ``/tmp``, ``/sandbox``, and the working directory, global names added to
    JavaScript's ``globalThis``, the interpreter's tools and output fields, and the random seed. It does not undo
    changes inside other objects (the contents of module-level lists and dicts, attributes of instances), changes to
    modules first imported by an earlier call, which stay imported, or other JavaScript state. Code that sets out to
    affect later calls can, so reuse interpreters only across calls that may share a sandbox. Every interpreter a
    reusing pool returns has started; once the sandbox of one has exited, it is stopped instead of reused. It counts
    the interpreters it handed out toward ``size``, since they come back, and keeps each one returned until
    ``close()``, so it holds as many as were ever in use at once.
    """

    def __init__(
        self, factory: Callable[[], CodeInterpreter] = PythonInterpreter, size: int = 1, *, reuse: bool = False
    ) -> None:
        if size < 1:
            raise ValueError("size must be at least 1")
        self._factory = factory
        self._size = size
        self._reuse = reuse
        self._baselines: weakref.WeakKeyDictionary[PythonInterpreter, tuple[dict[str, Any], Any]] = (
            weakref.WeakKeyDictionary()
        )
        self._starting = 0
        self._lent = 0  # interpreters a reusing pool handed out that come back to it
        # A reusing pool hands out the interpreter used last, so ones used rarely stay idle rather than all rotating.
        self._ready: queue.Queue[CodeInterpreter] = queue.LifoQueue() if reuse else queue.Queue()
        self._lock = threading.Lock()
        self._closed = False
        # Shuts the idle interpreters down when the pool is closed, garbage-collected, or the process exits.
        self._finalizer = weakref.finalize(self, _shut_down_idle, self._ready)
        self._refill()

    @property
    def execution_instructions(self) -> str:
        return getattr(self._factory, "execution_instructions", "") or ""

    def __call__(self) -> CodeInterpreter:
        while True:
            try:
                interpreter = self._ready.get_nowait()
            except queue.Empty:
                interpreter = None
            if not self._reuse or interpreter is None or _sandbox_alive(interpreter):
                break
            _shut_down(interpreter)  # its sandbox exited while idle
        if not self._reuse:
            self._refill()
            return interpreter if interpreter is not None else self._factory()
        self._count_lent(1)  # it comes back, so the pool starts no replacement for it
        self._refill()
        try:
            if interpreter is None:
                interpreter = self._factory()
                if isinstance(interpreter, PythonInterpreter):
                    try:
                        interpreter.provide_dspy()
                        interpreter.start()
                        self._record_baseline(interpreter)
                    except BaseException:
                        _shut_down(interpreter)
                        raise
        except BaseException:
            self._count_lent(-1)
            raise
        if not isinstance(interpreter, PythonInterpreter):
            self._count_lent(-1)  # not reused: its shutdown() is its own
            return interpreter
        vars(interpreter)["shutdown"] = functools.partial(self._release, interpreter)
        return interpreter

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
        if self._reuse:
            return functools.partial(type(self), reuse=True), (self._factory, self._size)
        return type(self), (self._factory, self._size)

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _refill(self) -> None:
        """Start interpreters until ``size`` are ready or starting."""
        with self._lock:
            missing = 0 if self._closed else self._size - self._ready.qsize() - self._starting - self._lent
            self._starting += max(missing, 0)
        for _ in range(missing):
            threading.Thread(target=self._start_one, name="dspy-interpreter-pool", daemon=True).start()

    def _start_one(self) -> None:
        interpreter = None
        try:
            interpreter = self._factory()
            if isinstance(interpreter, PythonInterpreter):
                # Flex and RLM add the dspy bundle to their interpreters, which must happen before one starts.
                interpreter.provide_dspy()
            interpreter.start()
            if self._reuse and isinstance(interpreter, PythonInterpreter):
                self._record_baseline(interpreter)
        except Exception:
            # A call that finds no interpreter ready makes its own, and surfaces the failure there.
            logger.debug("InterpreterPool could not start an interpreter", exc_info=True)
            if interpreter is not None:
                _shut_down(interpreter)
            with self._lock:
                self._starting -= 1
            return
        with self._lock:
            self._starting -= 1
            if not self._closed:
                self._ready.put(interpreter)
                return
        _shut_down(interpreter)

    def _count_lent(self, change: int) -> None:
        with self._lock:
            self._lent += change

    def _record_baseline(self, interpreter: PythonInterpreter) -> None:
        """Record the state a reset returns ``interpreter`` to: its sandbox's now, and its tools and output fields."""
        _execute_quietly(interpreter, _BASELINE)
        interpreter._owner_thread = None  # the thread that calls the pool next owns it
        with self._lock:
            self._baselines[interpreter] = (dict(interpreter.tools), interpreter.output_fields)

    def _release(self, interpreter: PythonInterpreter) -> None:
        """``interpreter.shutdown()`` for an interpreter of a reusing pool: reset it and make it ready again."""
        del vars(interpreter)["shutdown"]  # back to the class's own, which stops the sandbox
        baseline = self._baselines.get(interpreter)
        if baseline is not None and not self._closed and not interpreter._session_ended and _sandbox_alive(interpreter):
            try:
                interpreter._owner_thread = None
                _execute_quietly(interpreter, _RESET)
            except Exception:
                logger.warning("InterpreterPool could not reset an interpreter; stopping it instead", exc_info=True)
            else:
                interpreter.tools = dict(baseline[0])
                interpreter.output_fields = baseline[1]
                for name in ("_last_registration", "_last_tools", "_last_outputs"):
                    vars(interpreter).pop(name, None)  # the reset removed the tools and SUBMIT it registered
                interpreter._mounted_files = False  # the reset removed them
                interpreter._pending_large_vars = {}
                interpreter._last_diagnostic = None
                interpreter._owner_thread = None
                with self._lock:
                    if not self._closed:
                        self._lent -= 1
                        self._ready.put(interpreter)
                        return
        with self._lock:
            self._lent -= 1
            self._baselines.pop(interpreter, None)
        interpreter.shutdown()


def _sandbox_alive(interpreter: CodeInterpreter) -> bool:
    if not isinstance(interpreter, PythonInterpreter):
        return True
    return interpreter.deno_process is not None and interpreter.deno_process.poll() is None


def _execute_quietly(interpreter: PythonInterpreter, code: str) -> None:
    # Runs pool upkeep without the interpreter's callbacks, which observe the caller's code.
    inspect.unwrap(PythonInterpreter.execute)(interpreter, code)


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
