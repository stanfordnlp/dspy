from typing import TYPE_CHECKING

from dspy._lazy import exports

if TYPE_CHECKING:
    from dspy.primitives.base_module import BaseModule
    from dspy.primitives.code_interpreter import (
        CodeExecutionError,
        CodeInterpreter,
        CodeInterpreterError,
        FinalOutput,
        resolve_interpreter_factory,
    )
    from dspy.primitives.example import Example
    from dspy.primitives.interpreter_pool import InterpreterPool
    from dspy.primitives.libraries import Libraries
    from dspy.primitives.local_interpreter import LocalInterpreter
    from dspy.primitives.module import Module
    from dspy.primitives.prediction import Completions, Prediction
    from dspy.primitives.python_interpreter import PythonInterpreter
    from dspy.primitives.sandbox_serializable import SandboxSerializable

__all__, __getattr__, __dir__ = exports(
    globals(),
    {
        "dspy.primitives.base_module": "BaseModule",
        "dspy.primitives.code_interpreter": (
            "CodeExecutionError CodeInterpreter CodeInterpreterError FinalOutput resolve_interpreter_factory"
        ),
        "dspy.primitives.example": "Example",
        "dspy.primitives.interpreter_pool": "InterpreterPool",
        "dspy.primitives.libraries": "Libraries",
        "dspy.primitives.local_interpreter": "LocalInterpreter",
        "dspy.primitives.module": "Module",
        "dspy.primitives.prediction": "Completions Prediction",
        "dspy.primitives.python_interpreter": "PythonInterpreter",
        "dspy.primitives.sandbox_serializable": "SandboxSerializable",
    },
    submodules="base_module code_interpreter deno_utils example facade interpreter_pool libraries local_interpreter "
    "module prediction python_interpreter repl_types sandbox_bundle sandbox_guest sandbox_serializable",
)
