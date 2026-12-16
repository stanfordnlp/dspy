import asyncio
import functools
import inspect
import threading
from typing import Any

import dspy.utils.callback_context as callback_context
from dspy.primitives import Example, Module
from dspy.utils.callback import with_callbacks


def _compile_invocation_key(instance):
    try:
        task = asyncio.current_task()
    except RuntimeError:
        task = None
    return id(instance), threading.get_ident(), id(task) if task is not None else None


def _with_compile_callbacks(fn):
    callback_fn = with_callbacks(fn)
    signature = inspect.signature(fn)

    def check_student(instance, args, kwargs):
        student = signature.bind(instance, *args, **kwargs).arguments.get("student")
        if isinstance(student, Module):
            instance._check_student(student)

    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def async_wrapper(instance, *args, **kwargs):
            check_student(instance, args, kwargs)
            active_compiles = callback_context._ACTIVE_COMPILES.get()
            invocation_key = _compile_invocation_key(instance)
            if invocation_key in active_compiles:
                return await fn(instance, *args, **kwargs)
            token = callback_context._ACTIVE_COMPILES.set((*active_compiles, invocation_key))
            try:
                return await callback_fn(instance, *args, **kwargs)
            finally:
                callback_context._ACTIVE_COMPILES.reset(token)

        return async_wrapper

    @functools.wraps(fn)
    def wrapper(instance, *args, **kwargs):
        check_student(instance, args, kwargs)
        active_compiles = callback_context._ACTIVE_COMPILES.get()
        invocation_key = _compile_invocation_key(instance)
        if invocation_key in active_compiles:
            return fn(instance, *args, **kwargs)
        token = callback_context._ACTIVE_COMPILES.set((*active_compiles, invocation_key))
        try:
            return callback_fn(instance, *args, **kwargs)
        finally:
            callback_context._ACTIVE_COMPILES.reset(token)

    return wrapper


def copy_program_with_lms(program: Module) -> Module:
    pred_lms = [pred.lm for pred in program.predictors()]
    program = program.deepcopy()
    for ind, pred in enumerate(program.predictors()):
        pred.lm = pred_lms[ind]
    return program


def without_demos(student: Module) -> Module:
    """Copy the student with its assigned LMs and clear demos only on trainable predictors."""
    program = copy_program_with_lms(student)
    for predictor in program.trainable_predictors():
        predictor.demos = []
    return program


class Teleprompter:
    _supports_freezing = False
    _optimizes_flex = False

    def _check_student(self, student):
        if student._frozen:
            raise ValueError("Cannot compile a frozen student. Call unfreeze() first.")
        if not self._supports_freezing:
            if any(m._frozen for _, m in student.named_sub_modules(type_=Module)):
                raise ValueError(f"{type(self).__name__} does not support frozen submodules.")
        elif not student.named_trainable_predictors() and student._state_parameters():
            if not self._optimizes_flex:
                raise ValueError("No trainable Predict targets.")
            from dspy.predict.flex import Flex

            if not any(isinstance(p, Flex) for _, p in student._trainable_parameters()):
                raise ValueError("No trainable Predict or Flex targets.")

    def __init__(self):
        pass

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Cover conventional class-body overrides while preserving inherited wrapped methods.
        # Replacing compile after class creation is not a supported instrumentation path.
        if "compile" in cls.__dict__:
            # A new compile body may write any predictor, so freezing support is not inherited.
            if "_supports_freezing" not in cls.__dict__:
                cls._supports_freezing = False
            cls.compile = _with_compile_callbacks(cls.compile)

    def compile(self, student: Module, *, trainset: list[Example], teacher: Module | None = None, valset: list[Example] | None = None, **kwargs) -> Module:
        """
        Optimize the student program.

        Args:
            student: The student program to optimize.
            trainset: The training set to use for optimization.
            teacher: The teacher program to use for optimization.
            valset: The validation set to use for optimization.

        Returns:
            The optimized student program.
        """
        raise NotImplementedError

    def get_params(self) -> dict[str, Any]:
        """
        Get the parameters of the teleprompter.

        Returns:
            The parameters of the teleprompter.
        """
        return self.__dict__
