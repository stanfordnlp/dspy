"""Lazy-import helpers for optional dependencies.

Optional deps must be importable lazily so that `import dspy` succeeds even
when they are absent. Call sites get a module-level binding that defers the
real import until first attribute access:

    from dspy.utils.lazy_import import require

    np = require("numpy")          # zero cost -- no import happens here
    np.array([1, 2, 3])            # numpy is loaded on first use

If the package is not installed, the first attribute access raises
`ImportError` with an install hint.

Lazy modules are materialized under a per-module lock so concurrent first use
cannot expose a partially initialized module.
"""

import functools
import importlib
import importlib.machinery
import importlib.metadata
import importlib.util
import inspect
import sys
import threading
import types
from typing import Any, NoReturn, TypedDict


def _detect_dspy_dist() -> str:
    for dist in ("dspy", "dspy-ai"):
        try:
            importlib.metadata.version(dist)
            return dist
        except importlib.metadata.PackageNotFoundError:
            continue
    return "dspy"


_INSTALL_HINTS: dict[str, str] = {
    "optuna": "optuna",
    "mcp": "mcp",
    "langchain_core": "langchain",
    "weaviate": "weaviate",
    "anthropic": "anthropic",
    "numpy": "numpy",
    "openai": "openai",
}


_lazy_module_locks: dict[str, threading.RLock] = {}
_lazy_module_locks_lock = threading.Lock()


def _get_lazy_module_lock(module: str) -> threading.RLock:
    with _lazy_module_locks_lock:
        return _lazy_module_locks.setdefault(module, threading.RLock())


class _FrameData(TypedDict):
    filename: str
    lineno: int
    function: str
    code_context: list[str] | None


class _MissingModule(types.ModuleType):
    """Stand-in returned by `require()` when a package is not installed.

    Raises `ImportError` with an install hint on any attribute access.
    Records the original call site so the traceback is actionable.
    """

    def __init__(self, module: str, message: str, frame_data: _FrameData) -> None:
        super().__init__(module)
        self._message = message
        self._frame_data = frame_data

    def __getattr__(self, name: str) -> NoReturn:
        fd = self._frame_data
        raise ImportError(
            f"{self._message}\n\n"
            "This error is lazily reported, having originally occurred in\n"
            f"  File {fd['filename']}, line {fd['lineno']}, in {fd['function']}\n\n"
            f"----> {''.join(fd['code_context'] or '').strip()}"
        )


class _LazyModule(types.ModuleType):
    """Module proxy that imports the real module on first attribute access.

    Attribute assignment also materializes the real module so configuration writes apply to the real dependency.
    """

    def __init__(self, module: str, spec: importlib.machinery.ModuleSpec, lock: threading.RLock) -> None:
        super().__init__(module)
        self.__spec__ = spec
        self.__loader__ = spec.loader
        self.__package__ = spec.parent
        if spec.submodule_search_locations is not None:
            self.__path__ = spec.submodule_search_locations
        self._dspy_lazy_lock = lock

    def _load(self) -> types.ModuleType:
        # Reuse the cached module while sys.modules still holds it, so a later replacement is picked up.
        module = self.__dict__.get("_dspy_lazy_module")
        if module is not None and sys.modules.get(self.__name__) is module:
            return module

        # Keep proxies out of sys.modules so Python owns package initialization and submodule imports.
        with self._dspy_lazy_lock:
            module = importlib.import_module(self.__name__)
            # A module still initializing may replace itself in sys.modules, and other threads must wait for it.
            if not getattr(getattr(module, "__spec__", None), "_initializing", False):
                self._dspy_lazy_module = module
            return module

    def __getattr__(self, name: str) -> Any:
        return getattr(self._load(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name.startswith("_dspy_lazy_") or name in {"__spec__", "__loader__", "__package__", "__path__"}:
            super().__setattr__(name, value)
        else:
            setattr(self._load(), name, value)

    def __dir__(self) -> list[str]:
        return dir(self._load())


@functools.cache
def is_available(module: str) -> bool:
    """Return True if *module* can be imported, without actually importing it."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def require(module: str, *, extra: str | None = None, feature: str | None = None) -> types.ModuleType:
    """Return a lazily-loaded module, or a stub that raises on access.

    Safe to call at module level:

        np = require("numpy")

    **Installed** -- returns a `_LazyModule` proxy. The real import happens on first attribute access, guarded by a
    per-module lock so concurrent first use cannot observe a partially initialized module.

    **Not installed** -- returns a `_MissingModule` stub. The first attribute
    access raises `ImportError` with a `pip install dspy[…]` hint and the
    file/line where `require()` was originally called.

    Args:
        module: Dotted module path (e.g. `"numpy"`).
        extra: Name of the dspy extra that provides this dep.
        feature: Label shown in the error (e.g. `"dspy.Embeddings"`).
    """
    lock = _get_lazy_module_lock(module)
    with lock:
        if module in sys.modules:
            return sys.modules[module]

        spec = importlib.util.find_spec(module)
    if spec is None or spec.loader is None:
        top = module.split(".", 1)[0]
        feat = feature or "this feature"
        ext = extra or _INSTALL_HINTS.get(top, top)
        dist = _detect_dspy_dist()
        message = f"{top} is required to use {feat}. Install with `pip install {dist}[{ext}]` or `pip install {top}`."
        parent = inspect.getframeinfo(sys._getframe(1))
        frame_data: _FrameData = {
            "filename": parent.filename,
            "lineno": parent.lineno,
            "function": parent.function,
            "code_context": parent.code_context,
        }
        del parent
        return _MissingModule(module, message, frame_data)

    with lock:
        if module in sys.modules:
            return sys.modules[module]

        return _LazyModule(module, spec, lock)
