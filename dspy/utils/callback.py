import functools
import inspect
import logging
import threading
import uuid
from types import FunctionType
from typing import Any, Callable, TypeVar, cast

import dspy
import dspy.utils.callback_context as callback_context

F = TypeVar("F", bound=FunctionType)

ACTIVE_CALL_ID = callback_context.ACTIVE_CALL_ID

logger = logging.getLogger(__name__)

_INTERPRETER_OPERATIONS = {
    "execute": "execute",
    "invoke_tool": "tool_call",
    "start": "startup",
    "shutdown": "shutdown",
}

# Process-wide callbacks, kept apart from `settings.callbacks` so `dspy.configure` and
# `dspy.context` cannot replace them. Writers swap the whole tuple under the lock, so
# readers always see a complete snapshot without locking.
_REGISTERED_CALLBACKS: tuple["BaseCallback", ...] = ()
_REGISTERED_CALLBACKS_LOCK = threading.Lock()


def register_callback(callback: "BaseCallback") -> None:
    """Register a process-wide callback for every DSPy call across all threads and tasks.

    Registered callbacks run before global and local callbacks and cannot be replaced by
    `dspy.configure` or `dspy.context`. Registering the same callback object twice has no effect.
    """
    global _REGISTERED_CALLBACKS
    with _REGISTERED_CALLBACKS_LOCK:
        if not any(existing is callback for existing in _REGISTERED_CALLBACKS):
            _REGISTERED_CALLBACKS = (*_REGISTERED_CALLBACKS, callback)


def unregister_callback(callback: "BaseCallback") -> None:
    """Remove a callback added with `register_callback`. Removing an unregistered callback has no effect."""
    global _REGISTERED_CALLBACKS
    with _REGISTERED_CALLBACKS_LOCK:
        _REGISTERED_CALLBACKS = tuple(c for c in _REGISTERED_CALLBACKS if c is not callback)


class BaseCallback:
    """A base class for defining callback handlers for DSPy components.

    To use a callback, subclass this class and implement the desired handlers. Each handler
    will be called at the appropriate time before/after the execution of the corresponding component.  For example, if
    you want to print a message before and after an LM is called, implement `the on_llm_start` and `on_lm_end` handler.
    Callbacks come from three tiers: registered (process-wide via `dspy.utils.register_callback`),
    global (`dspy.configure` or `dspy.context`), and local (passed to a component constructor).
    Start handlers run in that order, and end handlers run in reverse order.


    Example 1: Set a global callback using `dspy.configure`.

    ```
    import dspy
    from dspy.utils.callback import BaseCallback

    class LoggingCallback(BaseCallback):

        def on_lm_start(self, call_id, instance, inputs):
            print(f"LM is called with inputs: {inputs}")

        def on_lm_end(self, call_id, outputs, exception):
            print(f"LM is finished with outputs: {outputs}")

    dspy.configure(
        callbacks=[LoggingCallback()]
    )

    cot = dspy.ChainOfThought("question -> answer")
    cot(question="What is the meaning of life?")

    # > LM is called with inputs: {'question': 'What is the meaning of life?'}
    # > LM is finished with outputs: {'answer': '42'}
    ```

    Example 2: Set a local callback by passing it to the component constructor.

    ```
    lm_1 = dspy.LM("gpt-3.5-turbo", callbacks=[LoggingCallback()])
    lm_1(question="What is the meaning of life?")

    # > LM is called with inputs: {'question': 'What is the meaning of life?'}
    # > LM is finished with outputs: {'answer': '42'}

    lm_2 = dspy.LM("gpt-3.5-turbo")
    lm_2(question="What is the meaning of life?")
    # No logging here because only `lm_1` has the callback set.
    ```
    """

    def on_module_start(
        self,
        call_id: str,
        instance: Any,
        inputs: dict[str, Any],
    ):
        """A handler triggered when forward() method of a module (subclass of dspy.Module) is called.

        Args:
            call_id: A unique identifier for the call. Can be used to connect start/end handlers.
            instance: The Module instance.
            inputs: The inputs to the module's forward() method. Each arguments is stored as
                a key-value pair in a dictionary.
        """
        pass

    def on_module_end(
        self,
        call_id: str,
        outputs: Any | None,
        exception: BaseException | None = None,
    ):
        """A handler triggered after forward() method of a module (subclass of dspy.Module) is executed.

        Args:
            call_id: A unique identifier for the call. Can be used to connect start/end handlers.
            outputs: The outputs of the module's forward() method. If the method is interrupted by
                an exception, this will be None.
            exception: If an exception is raised during the execution, it will be stored here.
        """
        pass

    def on_lm_start(
        self,
        call_id: str,
        instance: Any,
        inputs: dict[str, Any],
    ):
        """A handler triggered when __call__ method of dspy.LM instance is called.

        Args:
            call_id: A unique identifier for the call. Can be used to connect start/end handlers.
            instance: The LM instance.
            inputs: The inputs to the LM's __call__ method. Each arguments is stored as
                a key-value pair in a dictionary.
        """
        pass

    def on_lm_end(
        self,
        call_id: str,
        outputs: dict[str, Any] | None,
        exception: BaseException | None = None,
    ):
        """A handler triggered after __call__ method of dspy.LM instance is executed.

        Args:
            call_id: A unique identifier for the call. Can be used to connect start/end handlers.
            outputs: The outputs of the LM's __call__ method. If the method is interrupted by
                an exception, this will be None.
            exception: If an exception is raised during the execution, it will be stored here.
        """
        pass

    def on_adapter_format_start(
        self,
        call_id: str,
        instance: Any,
        inputs: dict[str, Any],
    ):
        """A handler triggered when format() method of an adapter (subclass of dspy.Adapter) is called.

        Args:
            call_id: A unique identifier for the call. Can be used to connect start/end handlers.
            instance: The Adapter instance.
            inputs: The inputs to the Adapter's format() method. Each arguments is stored as
                a key-value pair in a dictionary.
        """
        pass

    def on_adapter_format_end(
        self,
        call_id: str,
        outputs: dict[str, Any] | None,
        exception: BaseException | None = None,
    ):
        """A handler triggered after format() method of an adapter (subclass of dspy.Adapter) is called..

        Args:
            call_id: A unique identifier for the call. Can be used to connect start/end handlers.
            outputs: The outputs of the Adapter's format() method. If the method is interrupted
                by an exception, this will be None.
            exception: If an exception is raised during the execution, it will be stored here.
        """
        pass

    def on_adapter_parse_start(
        self,
        call_id: str,
        instance: Any,
        inputs: dict[str, Any],
    ):
        """A handler triggered when parse() method of an adapter (subclass of dspy.Adapter) is called.

        Args:
            call_id: A unique identifier for the call. Can be used to connect start/end handlers.
            instance: The Adapter instance.
            inputs: The inputs to the Adapter's parse() method. Each arguments is stored as
                a key-value pair in a dictionary.
        """
        pass

    def on_adapter_parse_end(
        self,
        call_id: str,
        outputs: dict[str, Any] | None,
        exception: BaseException | None = None,
    ):
        """A handler triggered after parse() method of an adapter (subclass of dspy.Adapter) is called.

        Args:
            call_id: A unique identifier for the call. Can be used to connect start/end handlers.
            outputs: The outputs of the Adapter's parse() method. If the method is interrupted
                by an exception, this will be None.
            exception: If an exception is raised during the execution, it will be stored here.
        """
        pass

    def on_tool_start(
        self,
        call_id: str,
        instance: Any,
        inputs: dict[str, Any],
    ):
        """A handler triggered when a tool is called.

        Args:
            call_id: A unique identifier for the call. Can be used to connect start/end handlers.
            instance: The Tool instance.
            inputs: The inputs to the Tool's __call__ method. Each arguments is stored as
                a key-value pair in a dictionary.
        """
        pass

    def on_tool_end(
        self,
        call_id: str,
        outputs: dict[str, Any] | None,
        exception: BaseException | None = None,
    ):
        """A handler triggered after a tool is executed.

        Args:
            call_id: A unique identifier for the call. Can be used to connect start/end handlers.
            outputs: The outputs of the Tool's __call__ method. If the method is interrupted by
                an exception, this will be None.
            exception: If an exception is raised during the execution, it will be stored here.
        """
        pass

    def on_embedding_start(
        self,
        call_id: str,
        instance: Any,
        inputs: dict[str, Any],
    ):
        """A handler triggered when an embedder is called.

        Args:
            call_id: A unique identifier for the call. Can be used to connect start/end handlers.
            instance: The Embedder instance.
            inputs: The inputs to the Embedder's __call__ or acall method. Each argument is stored
                as a key-value pair in a dictionary.
        """
        pass

    def on_embedding_end(
        self,
        call_id: str,
        outputs: Any | None,
        exception: BaseException | None = None,
    ):
        """A handler triggered after an embedder is executed.

        Args:
            call_id: A unique identifier for the call. Can be used to connect start/end handlers.
            outputs: The outputs of the Embedder's __call__ or acall method. If the method is
                interrupted by an exception, this will be None.
            exception: If an exception is raised during the execution, it will be stored here.
        """
        pass

    def on_evaluate_start(
        self,
        call_id: str,
        instance: Any,
        inputs: dict[str, Any],
    ):
        """A handler triggered when evaluation is started.

        Args:
            call_id: A unique identifier for the call. Can be used to connect start/end handlers.
            instance: The Evaluate instance.
            inputs: The inputs to the Evaluate's __call__ method. Each arguments is stored as
                a key-value pair in a dictionary.
        """
        pass

    def on_evaluate_end(
        self,
        call_id: str,
        outputs: Any | None,
        exception: BaseException | None = None,
    ):
        """A handler triggered after evaluation is executed.

        Args:
            call_id: A unique identifier for the call. Can be used to connect start/end handlers.
            outputs: The outputs of the Evaluate's __call__ method. If the method is interrupted by
                an exception, this will be None.
            exception: If an exception is raised during the execution, it will be stored here.
        """
        pass

    def on_interpreter_execute_start(self, call_id: str, instance: Any, inputs: dict[str, Any]):
        pass

    def on_interpreter_execute_end(self, call_id: str, outputs: Any | None, exception: BaseException | None = None):
        pass

    def on_interpreter_tool_call_start(self, call_id: str, instance: Any, inputs: dict[str, Any]):
        pass

    def on_interpreter_tool_call_end(self, call_id: str, outputs: Any | None, exception: BaseException | None = None):
        pass

    def on_interpreter_startup_start(self, call_id: str, instance: Any, inputs: dict[str, Any]):
        pass

    def on_interpreter_startup_end(self, call_id: str, outputs: Any | None, exception: BaseException | None = None):
        pass

    def on_interpreter_shutdown_start(self, call_id: str, instance: Any, inputs: dict[str, Any]):
        pass

    def on_interpreter_shutdown_end(self, call_id: str, outputs: Any | None, exception: BaseException | None = None):
        pass

    def on_compile_start(self, call_id: str, instance: Any, inputs: dict[str, Any]):
        """A handler triggered when an optimizer's compile method is called.

        Args:
            call_id: A unique identifier for the compile call. Can be used to connect start/end handlers.
            instance: The optimizer instance.
            inputs: The inputs to the optimizer's compile method as key-value pairs.
        """
        pass

    def on_compile_end(self, call_id: str, outputs: Any | None, exception: Exception | None = None):
        """A handler triggered after an optimizer's compile method is called.

        Args:
            call_id: A unique identifier for the compile call. Can be used to connect start/end handlers.
            outputs: The compiled program, or None if compilation failed.
            exception: The exception raised during compilation, if any.
        """
        pass


def with_callbacks(fn: F) -> F:
    """Add callbacks to an instance method while preserving its parameters and return type."""
    # Adapter subclasses may inherit an already-decorated method.
    if getattr(fn, "__dspy_with_callbacks__", False):
        return fn

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapper(instance: object, *args: Any, **kwargs: Any) -> object:
            callbacks = _get_active_callbacks(instance)
            if not callbacks:
                return await fn(instance, *args, **kwargs)

            call = _start_callbacks(instance, fn, callbacks, args, kwargs)
            results = None
            exception = None
            try:
                results = await fn(instance, *args, **kwargs)
                return results
            except BaseException as e:
                exception = e
                raise
            finally:
                _end_callbacks(instance, fn, callbacks, call, results, exception)

        # Both wrappers forward arguments and results unchanged. Preserve the full
        # callable type, including generic/overloaded methods and coroutine results.
        async_wrapper.__dict__["__dspy_with_callbacks__"] = True
        return cast(F, async_wrapper)

    else:

        @functools.wraps(fn)
        def sync_wrapper(instance: object, *args: Any, **kwargs: Any) -> object:
            callbacks = _get_active_callbacks(instance)
            if not callbacks:
                return fn(instance, *args, **kwargs)

            call = _start_callbacks(instance, fn, callbacks, args, kwargs)
            results = None
            exception = None
            try:
                results = fn(instance, *args, **kwargs)
                return results
            except BaseException as e:
                exception = e
                raise
            finally:
                _end_callbacks(instance, fn, callbacks, call, results, exception)

        sync_wrapper.__dict__["__dspy_with_callbacks__"] = True
        return cast(F, sync_wrapper)


def _get_active_callbacks(instance: object) -> list[BaseCallback]:
    """Get combined registered, global, and instance-level callbacks."""
    # Module level so cloudpickled wrappers reference it and read the live registry.
    callbacks: list[BaseCallback] = [
        *_REGISTERED_CALLBACKS,
        *dspy.settings.get("callbacks", []),
        *getattr(instance, "callbacks", []),
    ]
    return callbacks


def _start_callbacks(
    instance: object, fn: FunctionType, callbacks: list[BaseCallback], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[str, str | None, str | None]:
    call_id = uuid.uuid4().hex
    inputs = inspect.getcallargs(fn, instance, *args, **kwargs)  # ty: ignore[deprecated]
    if "self" in inputs:
        inputs.pop("self")
    elif "instance" in inputs:
        inputs.pop("instance")

    # Resolve inside the try so unsupported methods still warn per callback and phase.
    kind = None
    for callback in callbacks:
        try:
            if kind is None:
                kind = _get_callback_kind(instance, fn)
            getattr(callback, f"on_{kind}_start")(call_id=call_id, instance=instance, inputs=inputs)
        except Exception as e:
            logger.warning(f"Error when calling callback {callback}: {e}")

    # Only the wrapped method sees the new ID, not the callbacks.
    parent_call_id = callback_context.ACTIVE_CALL_ID.get()
    callback_context.ACTIVE_CALL_ID.set(call_id)
    return call_id, parent_call_id, kind


def _end_callbacks(
    instance: object,
    fn: FunctionType,
    callbacks: list[BaseCallback],
    call: tuple[str, str | None, str | None],
    outputs: object,
    exception: BaseException | None,
) -> None:
    call_id, parent_call_id, kind = call
    callback_context.ACTIVE_CALL_ID.set(parent_call_id)
    # Unwind like a stack so callbacks that set and reset contextvars restore them correctly.
    for callback in reversed(callbacks):
        try:
            if kind is None:
                kind = _get_callback_kind(instance, fn)
            getattr(callback, f"on_{kind}_end")(call_id=call_id, outputs=outputs, exception=exception)
        except Exception as e:
            logger.warning(f"Error when applying callback {callback}'s end handler on function {fn.__name__}: {e}.")


def _get_callback_kind(instance: object, fn: FunctionType) -> str:
    if isinstance(instance, dspy.BaseLM):
        return "lm"
    elif isinstance(instance, dspy.Evaluate):
        return "evaluate"
    elif isinstance(instance, dspy.CodeInterpreter):
        return f"interpreter_{_INTERPRETER_OPERATIONS[fn.__name__]}"

    from dspy.teleprompt.teleprompt import Teleprompter

    if isinstance(instance, Teleprompter):
        return "compile"

    if isinstance(instance, dspy.Adapter):
        if fn.__name__ in ("format", "parse"):
            return f"adapter_{fn.__name__}"
        raise ValueError(f"Unsupported adapter method for using callback: {fn.__name__}.")

    if isinstance(instance, dspy.Tool):
        return "tool"

    if isinstance(instance, dspy.Embedder):
        return "embedding"

    # We treat everything else as a module.
    return "module"


# Older cloudpickled wrappers reference these helpers by name.
def _get_on_start_handler(callback: BaseCallback, instance: object, fn: FunctionType) -> Callable[..., Any]:
    return getattr(callback, f"on_{_get_callback_kind(instance, fn)}_start")


def _get_on_end_handler(callback: BaseCallback, instance: object, fn: FunctionType) -> Callable[..., Any]:
    return getattr(callback, f"on_{_get_callback_kind(instance, fn)}_end")
