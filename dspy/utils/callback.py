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

    # Built on the first call with callbacks; assumes `fn`'s parameters and defaults are not reassigned later.
    arg_spec: inspect.FullArgSpec | None = None

    def _execute_start_callbacks(
        instance: object,
        fn: F,
        call_id: str,
        callbacks: list[BaseCallback],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        """Execute all start callbacks for a function call."""
        nonlocal arg_spec
        if arg_spec is None:
            arg_spec = inspect.getfullargspec(fn)
        inputs = _get_call_args(fn, arg_spec, (instance, *args), kwargs)
        if "self" in inputs:
            inputs.pop("self")
        elif "instance" in inputs:
            inputs.pop("instance")
        for callback in callbacks:
            try:
                _get_on_start_handler(callback, instance, fn)(call_id=call_id, instance=instance, inputs=inputs)
            except Exception as e:
                logger.warning(f"Error when calling callback {callback}: {e}")

    def _execute_end_callbacks(
        instance: object,
        fn: F,
        call_id: str,
        results: object,
        exception: BaseException | None,
        callbacks: list[BaseCallback],
    ) -> None:
        """Execute all end callbacks for a function call, in reverse order of the start callbacks."""
        # Unwind like a stack so callbacks that set and reset contextvars restore them correctly.
        for callback in reversed(callbacks):
            try:
                _get_on_end_handler(callback, instance, fn)(
                    call_id=call_id,
                    outputs=results,
                    exception=exception,
                )
            except Exception as e:
                logger.warning(f"Error when applying callback {callback}'s end handler on function {fn.__name__}: {e}.")

    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def async_wrapper(instance: object, *args: Any, **kwargs: Any) -> object:
            callbacks = _get_active_callbacks(instance)
            if not callbacks:
                return await fn(instance, *args, **kwargs)

            call_id = uuid.uuid4().hex

            _execute_start_callbacks(instance, fn, call_id, callbacks, args, kwargs)

            # Active ID must be set right before the function is called, not before calling the callbacks.
            parent_call_id = callback_context.ACTIVE_CALL_ID.get()
            callback_context.ACTIVE_CALL_ID.set(call_id)

            results = None
            exception = None
            try:
                results = await fn(instance, *args, **kwargs)
                return results
            except BaseException as e:
                exception = e
                raise
            finally:
                callback_context.ACTIVE_CALL_ID.set(parent_call_id)
                _execute_end_callbacks(instance, fn, call_id, results, exception, callbacks)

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

            call_id = uuid.uuid4().hex

            _execute_start_callbacks(instance, fn, call_id, callbacks, args, kwargs)

            # Active ID must be set right before the function is called, not before calling the callbacks.
            parent_call_id = callback_context.ACTIVE_CALL_ID.get()
            callback_context.ACTIVE_CALL_ID.set(call_id)

            results = None
            exception = None
            try:
                results = fn(instance, *args, **kwargs)
                return results
            except BaseException as e:
                exception = e
                raise
            finally:
                callback_context.ACTIVE_CALL_ID.set(parent_call_id)
                _execute_end_callbacks(instance, fn, call_id, results, exception, callbacks)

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


def _get_call_args(
    fn: Callable[..., Any], spec: inspect.FullArgSpec, positional: tuple[Any, ...], named: dict[str, Any]
) -> dict[str, Any]:
    """Returns `inspect.getcallargs(fn, *positional, **named)`, reusing a precomputed `getfullargspec(fn)`.

    `getcallargs` rebuilds the spec on every call, which dominates callback overhead on cheap calls. This follows
    its steps and key order; a call it would reject goes to `getcallargs` itself, so the error is the same.
    """

    def reject() -> dict[str, Any]:
        return inspect.getcallargs(fn, *positional, **named)  # ty: ignore[deprecated]

    args, varargs, varkw, defaults, kwonlyargs, kwonlydefaults, _ = spec
    defaults = defaults or ()
    values = (fn.__self__, *positional) if inspect.ismethod(fn) and fn.__self__ is not None else positional
    num_args = len(args)
    if len(values) > num_args and not varargs:
        return reject()

    arg2value: dict[str, Any] = dict(zip(args, values, strict=False))
    if varargs:
        arg2value[varargs] = values[num_args:]
    if varkw:
        arg2value[varkw] = {}
    for kw, value in named.items():
        if kw in args or kw in kwonlyargs:
            if kw in arg2value:
                return reject()
            arg2value[kw] = value
        elif varkw:
            arg2value[varkw][kw] = value
        else:
            return reject()

    num_required = num_args - len(defaults)
    for i, arg in enumerate(args):
        if arg not in arg2value:
            if i < num_required:
                return reject()
            arg2value[arg] = defaults[i - num_required]
    for kwarg in kwonlyargs:
        if kwarg not in arg2value:
            if not kwonlydefaults or kwarg not in kwonlydefaults:
                return reject()
            arg2value[kwarg] = kwonlydefaults[kwarg]
    return arg2value


def _get_on_start_handler(callback: BaseCallback, instance: object, fn: FunctionType) -> Callable[..., Any]:
    """Selects the appropriate on_start handler of the callback based on the instance and function name."""
    return getattr(callback, _get_handler_names(instance, fn)[0])


def _get_on_end_handler(callback: BaseCallback, instance: object, fn: FunctionType) -> Callable[..., Any]:
    """Selects the appropriate on_end handler of the callback based on the instance and function name."""
    return getattr(callback, _get_handler_names(instance, fn)[1])


# (start, end) handler names by (instance class, decorated function). The isinstance chain in
# `_resolve_handler_kind` includes a slow runtime-checkable Protocol check (dspy.CodeInterpreter), and it would
# otherwise run twice per callback on every call. Keying by class assumes every instance of a class has the same
# kind, which holds unless instances of one class differ in having the CodeInterpreter attributes
# (start, execute, shutdown, tools). Cleared when full so dynamically created classes can't grow it unbounded.
_HANDLER_NAMES: dict[tuple[type, FunctionType], tuple[str, str]] = {}
_HANDLER_NAMES_MAX_SIZE = 1024


def _get_handler_names(instance: object, fn: FunctionType) -> tuple[str, str]:
    key = (type(instance), fn)
    names = _HANDLER_NAMES.get(key)
    if names is None:
        # Unsupported methods raise here on every call, so each callback still logs the error.
        kind = _resolve_handler_kind(instance, fn)
        names = (f"on_{kind}_start", f"on_{kind}_end")
        if len(_HANDLER_NAMES) >= _HANDLER_NAMES_MAX_SIZE:
            _HANDLER_NAMES.clear()
        _HANDLER_NAMES[key] = names
    return names


def _resolve_handler_kind(instance: object, fn: FunctionType) -> str:
    """Returns the `on_<kind>_start` / `on_<kind>_end` handler kind for the instance and function name."""
    from dspy.teleprompt.teleprompt import Teleprompter

    if isinstance(instance, dspy.BaseLM):
        return "lm"
    elif isinstance(instance, dspy.Evaluate):
        return "evaluate"
    elif isinstance(instance, dspy.CodeInterpreter):
        return f"interpreter_{_INTERPRETER_OPERATIONS[fn.__name__]}"
    elif isinstance(instance, Teleprompter):
        return "compile"

    if isinstance(instance, dspy.Adapter):
        if fn.__name__ == "format":
            return "adapter_format"
        elif fn.__name__ == "parse":
            return "adapter_parse"
        else:
            raise ValueError(f"Unsupported adapter method for using callback: {fn.__name__}.")

    if isinstance(instance, dspy.Tool):
        return "tool"

    if isinstance(instance, dspy.Embedder):
        return "embedding"

    # We treat everything else as a module.
    return "module"
