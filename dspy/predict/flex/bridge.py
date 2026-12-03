"""Host side of the dspy.Flex sandbox bridge.

A ``Flex`` never executes its optimizer-authored ``module_src`` in the host process. Instead,
every ``forward``:

1. creates a fresh interpreter from the Flex's ``interpreter_factory``, or from
   ``dspy.settings.interpreter_factory`` when Flex uses its default (``BridgeRuntime.forward``);
2. imports the real dspy there, wired to the host by a ``SandboxSession`` (``dspy.primitives.facade``) over the
   Flex's tools, custom types and LM-call budget, with the interpreter's libraries importable;
3. imports the program's files (``module_src``) as a package and drives its ``forward`` with the call's inputs.

User tools passed to ``dspy.Flex(tools=...)`` are bound by name so sandbox code can call them
directly; the callables themselves stay on the host. The inputs are read as the Flex signature's
declared types on the way in, and the final ``dspy.Prediction`` on the way out
(``BridgeRuntime._to_prediction``), on the host, which owns the types.
"""

from __future__ import annotations

import ast
import json
import logging
from typing import Any, Callable

from pydantic import TypeAdapter

import dspy
from dspy.adapters.utils import annotation_allows_none
from dspy.predict.flex import program
from dspy.primitives.code_interpreter import CodeInterpreterError, _create_interpreter, resolve_interpreter_factory
from dspy.primitives.facade import SandboxSession, _typed, from_wire
from dspy.primitives.sandbox_guest import CALL_TOOL

logger = logging.getLogger(__name__)

# The per-forward inputs and the program's files in the sandbox (namespaced to avoid clashing with whatever the
# module uses).
_INPUTS_VAR = "__dspy_flex_inputs"
_FILES_VAR = "__dspy_flex_files"


def _refuse(what: str) -> Callable[..., Any]:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise CodeInterpreterError(f"A test may not {what}: test the program's deterministic code.")

    return refuse


class _Budget:
    """The LM calls one forward may make, counted by the host as the sandbox requests them."""

    def __init__(self, limit: int | None) -> None:
        self._limit = limit
        self._count = 0

    def reserve(self, n: int = 1) -> None:
        self._count += n
        if self._limit is not None and self._count > self._limit:
            raise CodeInterpreterError(
                f"Sandboxed forward exceeded its LM-call budget ({self._limit}). "
                "Raise max_predictor_calls if this is expected."
            )


class BridgeRuntime:
    """Host side of the dspy.Flex bridge: runs the bound ``module_src`` for one ``Flex``.

    Each ``forward`` creates a fresh interpreter from the factory, imports dspy there, executes the bound
    source, runs the module instance, and shuts the interpreter down, so nothing outlives the call and
    parallel forwards stay isolated. Every LM call the sandbox makes runs on the host and counts against
    ``_max_predictor_calls``.

    User ``tools`` are callable by name from the sandbox, where they are ``dspy.Tool``s that predictors
    built there can use. Each code-executing module built in the sandbox,
    like an RLM, gets a fresh interpreter from the same factory, shut down with the forward.
    """

    def __init__(self, flex: Any, factory: Callable[[], Any], max_predictor_calls: int | None = 100) -> None:
        self._flex = flex
        self._factory = factory
        self._max_predictor_calls = max_predictor_calls
        self._files: dict[str, str] = {}
        self._class_name: str | None = None

    def bind(self, module_src: str, class_name: str) -> None:
        """Record a new program, whose ``program.py`` defines ``class_name``; it runs at the next ``forward``."""
        files = program.parse(module_src)
        for path, source in files.items():
            ast.parse(source, filename=path)
        self._class_name = program.entry(files, class_name)
        self._files = {path: source for path, source in files.items() if not program.is_test(path)}

    def session(self, tool_calls: list[dict[str, Any]] | None = None) -> SandboxSession:
        """A fresh per-forward session over tools, custom types, and the LM-call budget."""
        ctx = self._flex._flex_ctx
        return SandboxSession(
            ctx.context_names(),
            custom_types=ctx.custom_types(),
            reserve=_Budget(self._max_predictor_calls).reserve,
            interpreter_factory=self._flex._factory(),
            tool_calls=tool_calls,
        )

    def interpreter(self) -> Any:
        """A fresh interpreter for the Flex's code (``Flex._factory``)."""
        return _create_interpreter(self._flex._factory())

    def inspect(self, use: Callable[[Any, Callable[[str, dict[str, Any]], Any]], Any]) -> Any:
        """``use(interpreter, execute)`` with a fresh interpreter for the Flex's code, where ``execute(code,
        variables)`` runs ``code`` once dspy is set up there, as for a forward, and returns what it evaluates to. That
        happens only if it is called. The default interpreter names no libraries, so it is not even made: ``use``
        gets ``None``, and an interpreter is made if it calls ``execute`` all the same."""
        from dspy.primitives.python_interpreter import PythonInterpreter

        factory = self._flex._factory()
        interp = None if resolve_interpreter_factory(factory) is PythonInterpreter else _create_interpreter(factory)
        session = None

        def execute(code: str, variables: dict[str, Any]) -> Any:
            nonlocal interp, session
            if interp is None:
                interp = _create_interpreter(factory)
            if session is None:
                session = self.session()
                session.install(interp, import_dspy=True)
            return interp.execute(code, variables=variables)

        try:
            return use(interp, execute)
        finally:
            if session is not None:
                session.close()
            if interp is not None:
                self._shutdown(interp)

    def test(self, module_src: str) -> dict[str, Any]:
        """Import the program ``module_src`` and run its tests in a fresh interpreter set up as a forward's, where
        an LM or tool call fails the test that makes it: ``{"passed": [names], "failed": {name: error}}``."""
        ctx = self._flex._flex_ctx
        session = SandboxSession(
            ctx.context_names(),
            custom_types=ctx.custom_types(),
            reserve=_refuse("call the LM"),
            interpreter_factory=self._flex._factory(),
        )
        interp = self.interpreter()
        try:
            self._flex._check_libraries(interp)
            session.install(interp, import_dspy=True)
            interp.tools[CALL_TOOL] = _refuse("call a tool")
            code = (
                "from dspy.primitives.sandbox_guest import run_tests as __dspy_run_tests\n"
                f"__dspy_run_tests(globals(), {_FILES_VAR}, {program.ENTRY!r})"
            )
            with session.scope():  # code in the host's memory would otherwise reach the host's LM
                result = interp.execute(code, variables={_FILES_VAR: program.parse(module_src)})
        finally:
            self._close(session, interp)
        return json.loads(result) if isinstance(result, str) else result

    @classmethod
    def _close(cls, session: SandboxSession, interp: Any) -> None:
        session.close()
        cls._shutdown(interp)

    @staticmethod
    def _shutdown(interp: Any) -> None:
        try:
            interp.shutdown()
        except Exception:
            logger.warning("dspy.Flex: interpreter.shutdown() raised after forward", exc_info=True)

    def forward(self, inputs: dict[str, Any]) -> Any:
        fields = self._flex.signature.input_fields
        inputs = {name: _typed(value, fields.get(name)) for name, value in inputs.items()}
        tool_calls: list[dict[str, Any]] = []
        session = self.session(tool_calls)
        interp = self.interpreter()
        try:
            self._flex._check_libraries(interp)
            session.install(interp, import_dspy=True)
            self._flex._check_environment_once(interp)
            code = (
                "from dspy.primitives.sandbox_guest import run_forward as __dspy_run_forward\n"
                f"__dspy_run_forward(globals(), {_FILES_VAR}, {[program.ENTRY, self._class_name]!r}, {_INPUTS_VAR})"
            )
            with session.scope():
                result = interp.execute(code, variables={_INPUTS_VAR: session.encode(inputs), _FILES_VAR: self._files})
        except CodeInterpreterError as e:
            if session.lm_error is not None:
                lm_error, tag = session.lm_error
                if tag in str(e):
                    raise lm_error from e
            raise
        finally:
            self._close(session, interp)
        if isinstance(result, str) and result:
            result = json.loads(result)
        if not isinstance(result, dict) or "fields" not in result:  # an in-process forward's fields are as they are
            raise CodeInterpreterError(
                "Sandboxed forward returned no serializable result; the generated forward must return "
                f"a dspy.Prediction (got {result!r})"
            )
        prediction = self._to_prediction(result["fields"], session.decode)
        if "tool_calls" not in self._flex.signature.output_fields:
            # Not an output: what the forward did with the provided tools, for a metric that scores side effects.
            object.__setattr__(prediction, "tool_calls", tool_calls)
        return prediction

    def _to_prediction(self, fields: dict[str, Any], read: Callable[[Any], Any] = lambda value: value) -> Any:
        """The output ``fields`` as the signature's types, each first ``read`` off the wire. A field the types refuse,
        there or here, raises a ``CodeInterpreterError`` naming it."""
        signature = self._flex.signature
        out = dict(fields)
        filled: set[str] = set()
        missing: list[str] = []
        for name, field in signature.output_fields.items():
            if name in out:
                continue
            if not field.is_required():
                out[name] = field.get_default(call_default_factory=True)
                filled.add(name)
            elif annotation_allows_none(field.annotation):
                out[name] = None
                filled.add(name)
            else:
                missing.append(name)
        if missing:
            raise CodeInterpreterError(
                f"Sandboxed forward returned a dspy.Prediction missing required output field(s) "
                f"{missing}; the signature declares {list(signature.output_fields)}."
            )
        for name, value in out.items():
            if name not in signature.output_fields:
                out[name] = read(value)
        for name, field in signature.output_fields.items():
            if name in filled:
                continue
            try:
                out[name] = read(out[name])
                if out[name] is None:
                    out[name] = TypeAdapter(field.annotation).validate_python(None)
                else:
                    out[name] = from_wire(out[name], field.annotation)
            except Exception as e:
                raise CodeInterpreterError(
                    f"Sandboxed forward returned {out[name]!r} for output field {name!r}, which is "
                    f"not a valid {field.annotation}: {e}"
                ) from e
        return dspy.Prediction(**out)
