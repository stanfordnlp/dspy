import inspect
import logging
import sys
from collections.abc import Callable, Sequence
from types import FunctionType
from typing import Any, TextIO, TypeVar

from dspy.dsp.utils.settings import settings
from dspy.predict.parallel import Parallel
from dspy.primitives.base_module import BaseModule
from dspy.primitives.example import Example
from dspy.primitives.prediction import Prediction
from dspy.utils import magicattr
from dspy.utils.callback import with_callbacks
from dspy.utils.inspect_history import pretty_print_history
from dspy.utils.usage_tracker import track_usage

logger = logging.getLogger(__name__)

_BatchInput = TypeVar("_BatchInput", bound=Example | dict[str, Any])


class ProgramMeta(type):
    """Metaclass ensuring every ``dspy.Module`` instance is properly initialised."""

    def __call__(cls, *args, **kwargs):
        # Create the instance without invoking ``__init__`` so we can inject
        # the base initialization beforehand.
        obj = cls.__new__(cls, *args, **kwargs)
        if isinstance(obj, cls):
            # ``_base_init`` sets attributes that should exist on all modules
            # even when a subclass forgets to call ``super().__init__``.
            Module._base_init(obj)
            cls.__init__(obj, *args, **kwargs)

            # Guarantee existence of critical attributes if ``__init__`` didn't
            # create them.
            if not hasattr(obj, "callbacks"):
                obj.callbacks = []
            if not hasattr(obj, "history"):
                obj.history = []
        return obj


class Module(BaseModule, metaclass=ProgramMeta):
    """Base class for all DSPy modules (programs).

    A Module is a building block for DSPy programs that can contain predictors,
    sub-modules, and custom logic. Modules can be composed together to create
    complex pipelines and can be optimized using DSPy's teleprompters.

    All DSPy programs should inherit from this class and implement a ``forward``
    method that defines the program's logic.

    Args:
        callbacks: Optional list of callback handlers for instrumentation
            and monitoring.

    Attributes:
        callbacks: List of registered callback handlers.
        history: List of LM call history for this module.

    Examples:
        >>> import dspy
        >>> class MyProgram(dspy.Module):
        ...     def __init__(self):
        ...         super().__init__()
        ...         self.predictor = dspy.Predict("question -> answer")
        ...
        ...     def forward(self, question):
        ...         return self.predictor(question=question)
    """

    def _base_init(self):
        self._compiled = False
        self.callbacks = []
        self.history = []

    def __init__(self, callbacks=None):
        self.callbacks = callbacks or []
        self._compiled = False
        # LM calling history of the module.
        self.history = []

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("history", None)
        state.pop("callbacks", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if not hasattr(self, "history"):
            self.history = []
        if not hasattr(self, "callbacks"):
            self.callbacks = []

    @with_callbacks
    def __call__(self, *args, **kwargs) -> Prediction:
        from dspy.dsp.utils.settings import thread_local_overrides

        caller_modules = settings.caller_modules or []
        caller_modules = list(caller_modules)
        caller_modules.append(self)

        with settings.context(caller_modules=caller_modules):
            if settings.track_usage and thread_local_overrides.get().get("usage_tracker") is None:
                with track_usage() as usage_tracker:
                    output = self.forward(*args, **kwargs)
                tokens = usage_tracker.get_total_tokens()
                self._set_lm_usage(tokens, output)

                return output

            return self.forward(*args, **kwargs)

    @with_callbacks
    async def acall(self, *args, **kwargs) -> Prediction:
        from dspy.dsp.utils.settings import thread_local_overrides

        caller_modules = settings.caller_modules or []
        caller_modules = list(caller_modules)
        caller_modules.append(self)

        with settings.context(caller_modules=caller_modules):
            if settings.track_usage and thread_local_overrides.get().get("usage_tracker") is None:
                with track_usage() as usage_tracker:
                    output = await self.aforward(*args, **kwargs)
                    tokens = usage_tracker.get_total_tokens()
                    self._set_lm_usage(tokens, output)

                    return output

            return await self.aforward(*args, **kwargs)

    def named_predictors(self):
        """Return all named Predict modules in this module.

        Iterates through all parameters and returns those that are instances
        of ``dspy.Predict``, along with their names.

        Returns:
            list[tuple[str, Predict]]: A list of (name, predictor) tuples
                where name is the attribute path and predictor is the
                Predict instance.

        Examples:
            >>> import dspy
            >>> class MyProgram(dspy.Module):
            ...     def __init__(self):
            ...         super().__init__()
            ...         self.qa = dspy.Predict("question -> answer")
            ...         self.summarize = dspy.Predict("text -> summary")
            ...
            >>> program = MyProgram()
            >>> for name, p in program.named_predictors():
            ...     print(name)
            qa
            summarize
        """
        from dspy.predict.predict import Predict

        return [(name, param) for name, param in self.named_parameters() if isinstance(param, Predict)]

    def predictors(self):
        """Return all Predict modules in this module.

        Returns:
            list[Predict]: A list of all Predict instances in this module.

        Examples:
            >>> import dspy
            >>> class MyProgram(dspy.Module):
            ...     def __init__(self):
            ...         super().__init__()
            ...         self.qa = dspy.Predict("question -> answer")
            ...
            >>> program = MyProgram()
            >>> len(program.predictors())
            1
        """
        return [param for _, param in self.named_predictors()]

    def set_lm(self, lm):
        """Set the language model for all predictors in this module.

        This method recursively sets the language model on every leaf module
        in this module.

        Args:
            lm: The language model instance to use for all predictors.

        Examples:
            >>> import dspy
            >>> lm = dspy.LM("openai/gpt-4o-mini")
            >>> program = dspy.Predict("question -> answer")
            >>> program.set_lm(lm)
        """
        for _, param in self.named_parameters():
            if isinstance(param, Module):
                param.lm = lm

    def get_lm(self):
        """Get the language model used by this module's predictors.

        Returns the language model if every module leaf uses the same LM. Raises an error if multiple
        different LMs are in use.

        Returns:
            The language model instance used by this module's predictors.

        Raises:
            ValueError: If multiple different language models are being
                used by the predictors in this module.
        """
        all_used_lms = [param.lm for _, param in self.named_parameters() if isinstance(param, Module)]

        if len(set(all_used_lms)) == 1:
            return all_used_lms[0]

        raise ValueError("Multiple LMs are being used in the module. There's no unique LM to return.")

    def __repr__(self):
        s = []

        for name, param in self.named_predictors():
            s.append(f"{name} = {param}")

        return "\n".join(s)

    def map_named_predictors(self, func):
        """Apply a function to all named predictors in this module.

        This method iterates through all Predict instances in the module
        and applies the given function to each, replacing the original
        predictor with the function's return value.

        Args:
            func: A callable that takes a Predict instance and returns
                a new Predict instance (or compatible object).

        Returns:
            Module: Returns self for method chaining.

        Examples:
            >>> import dspy
            >>> class MyProgram(dspy.Module):
            ...     def __init__(self):
            ...         super().__init__()
            ...         self.qa = dspy.Predict("question -> answer")
            ...
            >>> program = MyProgram()
            >>> program.map_named_predictors(lambda p: p)
        """
        for name, predictor in self.named_predictors():
            set_attribute_by_name(self, name, func(predictor))
        return self

    def inspect_history(self, n: int = 1, file: "TextIO | None" = None) -> None:
        """Display the LM call history for this module.

        Prints a formatted view of the most recent language model calls
        made by this module, useful for debugging and understanding
        the module's behavior.

        Args:
            n: The number of recent history entries to display.
                Defaults to 1.
            file: An optional file-like object to write output to. When
                provided, ANSI color codes are automatically disabled.
                Defaults to `None` (prints to stdout).
        """
        pretty_print_history(self.history, n, file=file)

    def batch(
        self,
        examples: Sequence[_BatchInput],
        num_threads: int | None = None,
        max_errors: int | None = None,
        return_failed_examples: bool = False,
        provide_traceback: bool | None = None,
        disable_progress_bar: bool = False,
        timeout: int = 120,
        straggler_limit: int = 3,
    ) -> list[Example] | tuple[list[Example], list[_BatchInput], list[Exception]]:
        """
        Run the module in parallel and return results in input order.

        Args:
            examples: Each dict supplies keyword arguments. For a `dspy.Example`,
                only fields selected by `with_inputs()` are passed.
            num_threads: Number of threads to use for parallel processing.
            max_errors: Maximum number of errors allowed before stopping execution.
                If ``None``, inherits from ``dspy.settings.max_errors``.
            return_failed_examples: Whether to return failed examples and exceptions.
            provide_traceback: Whether to include traceback information in error logs.
            disable_progress_bar: Whether to display the progress bar.
            timeout: Seconds before a straggler task is resubmitted. Set to 0 to disable.
            straggler_limit: Only check for stragglers when this many or fewer tasks remain.

        Returns:
            List of results, and optionally failed examples and exceptions.
        """
        exec_pairs = [(self, ex if isinstance(ex, dict) else ex.inputs()) for ex in examples]
        parallel = Parallel(
            num_threads=num_threads,
            max_errors=max_errors,
            return_failed_examples=return_failed_examples,
            provide_traceback=provide_traceback,
            disable_progress_bar=disable_progress_bar,
            timeout=timeout,
            straggler_limit=straggler_limit,
        )
        return parallel(exec_pairs)

    def _set_lm_usage(self, tokens: dict[str, Any], output: Any):
        # Some optimizers (e.g., GEPA bootstrap tracing) temporarily patch
        # module.forward to return a tuple: (prediction, trace).
        # When usage tracking is enabled, ensure we attach usage to the
        # prediction object if present.
        prediction_in_output = None
        if isinstance(output, Prediction):
            prediction_in_output = output
        elif isinstance(output, tuple) and len(output) > 0 and isinstance(output[0], Prediction):
            prediction_in_output = output[0]
        if prediction_in_output:
            prediction_in_output.set_lm_usage(tokens)
        else:
            logger.warning("Failed to set LM usage. Please return `dspy.Prediction` object from dspy.Module to enable usage tracking.")


    def __getattribute__(self, name):
        attr = super().__getattribute__(name)

        if name == "forward" and callable(attr):
            # Only the immediate caller matters; avoid walking the full stack on every call.
            forward_called_directly = sys._getframe(1).f_code.co_name != "__call__"

            if forward_called_directly:
                logger.warning(
                    f"Calling module.forward(...) on {self.__class__.__name__} directly is discouraged. "
                    f"Please use module(...) instead."
                )

        return attr


def set_attribute_by_name(obj, name, value):
    magicattr.set(obj, name, value)


class _FunctionModule(Module):
    def __init__(self, fn):
        super().__init__()
        self.__name__ = fn.__name__
        self.__doc__ = fn.__doc__
        signature = inspect.signature(fn)
        self._names = []
        inputs = []
        for name, param in signature.parameters.items():
            if isinstance(param.default, Module):
                if param.kind != param.KEYWORD_ONLY:
                    raise TypeError(f"Declare step '{name}' as a keyword-only parameter after *.")
                self._names.append(name)
                setattr(self, f"_step_{name}", param.default)
            else:
                if name in ("self", "instance") and param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
                    raise TypeError(f"'{name}' is reserved by Module calls. Rename the input.")
                inputs.append(param)
        self.__signature__ = signature.replace(parameters=inputs)

        # Keep the original predictors out of optimized copies and whole-program saves
        # without changing the caller's function or its closure.
        self.__wrapped__ = FunctionType(fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__)
        self.__wrapped__.__kwdefaults__ = {k: v for k, v in (fn.__kwdefaults__ or {}).items() if k not in self._names}

    def forward(self, *args, **kwargs):
        steps = {name: getattr(self, f"_step_{name}") for name in self._names}
        return self.__wrapped__(*args, **kwargs, **steps)


def module(fn: Callable[..., Any]) -> Module:
    """Turn a function into a DSPy module. Declare steps as keyword-only defaults.

    >>> @dspy.module
    ... def answer(question, *, ask=dspy.Predict("question -> answer")):
    ...     return ask(question=question.strip())

    Call `answer(question=...)` directly. DSPy supplies `ask` from the current
    program so optimized copies use their own predictors.
    """

    if not inspect.isfunction(fn) or hasattr(fn, "__wrapped__"):
        raise TypeError("Apply @dspy.module directly to a Python function, before other decorators.")
    if inspect.iscoroutinefunction(fn) or inspect.isasyncgenfunction(fn):
        raise TypeError("For async programs, define aforward on a dspy.Module subclass.")
    return _FunctionModule(fn)


def _module_source(program):
    if not isinstance(program, _FunctionModule):
        return inspect.getsource(type(program))
    try:
        return inspect.getsource(program.__wrapped__)
    except OSError:  # A loaded program may no longer have its source file.
        return f"def {program.__name__}({', '.join(program.__signature__.parameters)}): ..."
