from __future__ import annotations

import ast
import copy
import hashlib
import json
import logging
import re
import threading
import weakref
from typing import Any, Callable

from dspy.adapters.types.tool import Tool
from dspy.clients.base_lm import BaseLM
from dspy.dsp.utils.settings import settings
from dspy.predict.flex.bridge import BridgeRuntime
from dspy.predict.flex.ctx import FlexContext
from dspy.predict.parameter import Parameter
from dspy.predict.predict import _sanitize_lm_state
from dspy.predict.rlm import validate_rlm_tool_names
from dspy.primitives.code_interpreter import (
    CodeInterpreter,
    CodeInterpreterError,
    _validate_interpreter_factory,
    resolve_interpreter_factory,
)
from dspy.primitives.libraries import Libraries, differences, snapshot, wheel_changes, wheel_digest, with_types
from dspy.primitives.module import Module
from dspy.primitives.python_interpreter import PythonInterpreter
from dspy.signatures.signature import Signature, ensure_signature

logger = logging.getLogger(__name__)

# Asks the interpreter about its own environment: what it reads there is what the code will run against.
_ASK = "from dspy.primitives import libraries as __dspy_libraries\n__dspy_libraries.{question}(__dspy_argument)"
# The comparisons of a recorded environment with the one the code runs in that this process has made, each by all
# that its outcome depends on (``Flex._comparison``), so that each is made, and reported, once. The interpreter factory
# is held weakly: an ``InterpreterPool`` shuts its interpreters down when its last user is gone.
_checked: weakref.WeakKeyDictionary[Any, set[str]] = weakref.WeakKeyDictionary()
_checked_lock = threading.Lock()


class Flex(Module, Parameter):
    """A module whose implementation is optimizable code, not just a prompt.

    Construct it like any module (``dspy.Flex(MySignature)``). It starts as a baseline that delegates
    to a single ``dspy.Predict`` over the signature — or ``dspy.RLM`` when ``tools`` or ``lms`` are given, so the
    baseline can call them. ``dspy.GEPA`` recognizes ``Flex`` instances by type and rewrites their
    source — a single ``dspy.Module`` subclass, exposed as ``module_src`` — into decomposed predictors
    plus plain Python instead of only tuning instructions.

    The optimizer-authored code runs inside an interpreter. ``Flex`` never
    runs it in the host Python process. ``interpreter_factory`` defaults to
    ``dspy.PythonInterpreter`` (Deno/Pyodide) and must be a zero-argument callable returning a new
    ``CodeInterpreter``. ``dspy.configure(interpreter_factory=...)`` replaces that default.
    The source imports the real dspy in the interpreter; a custom interpreter therefore defines the
    Python and standard-library subset available to it, and must let it import the host's dspy.
    The optimizer-authored code runs isolated; only provided-tool calls and LM calls go back to the
    host, which makes the real LM calls.

    State-only saves record the names of all supplied tools, even if the optimized code doesn't call
    them. When loading, provide at least those names; the implementations can differ. Named LMs are
    saved without their API keys and restored, except for those given to the constructor again.

    The code can also import your own code. Pass it as ``libraries``, like ``tools``. The optimizer reads their API and
    writes code that uses them. A saved program lists its libraries, and loading it into a ``Flex`` with different ones
    raises an error. ``environment`` records the versions the code was validated against. If they change, the first call
    warns, and ``check_environment`` lists the changes.

    Args:
        signature: A ``dspy.Signature`` class or string declaring inputs/outputs.
        tools: ``dspy.Tool`` instances or named callables.
        lms: Extra models by name, each an LM or an ``(LM, when to use it)`` pair. For example,
            ``lms={"critic": (review_lm, "Expensive. Only to check a final answer.")}`` lets the baseline and
            optimized code call ``critic(prompt="...")`` for a text answer. The description is shown to the
            baseline's LM and to GEPA's reflection LM, which decide where to call it.
            The configured LM or ``set_lm`` still drives the baseline and ordinary predictors.
            Calls share ``max_predictor_calls`` and are in the trace, where the predictor's ``lm`` is
            the LM and its signature's name is ``critic``.
        libraries: What the code may import besides dspy and the standard library: a list of modules, classes,
            functions, their names, or ``.whl`` files (see ``dspy.Libraries``). Code that needs your network,
            credentials or state should be a tool instead.
        interpreter_factory: Zero-argument callable returning a fresh ``CodeInterpreter`` for each
            interpreter session. Defaults to ``dspy.PythonInterpreter`` (sandbox, requires Deno).
            ``dspy.configure(interpreter_factory=...)`` replaces the default.
        max_predictor_calls: Maximum number of LM calls the optimizer-authored code can make per
            ``forward``. ``None`` removes the limit.
    """

    def __init__(
        self,
        signature: Any,
        *,
        tools: list[Any] | None = None,
        lms: dict[str, BaseLM | tuple[BaseLM, str]] | None = None,
        libraries: Libraries | list[Any] = (),
        interpreter_factory: Callable[[], CodeInterpreter] = PythonInterpreter,
        max_predictor_calls: int | None = 100,
    ):
        super().__init__()

        self._signature_cls = ensure_signature(signature)
        self._name = getattr(self._signature_cls, "__name__", None) or "Flex"
        self._flex_ctx = FlexContext(signature_cls=self._signature_cls, tools=list(tools or []))
        for name, entry in (lms or {}).items():
            lm, when = entry if isinstance(entry, tuple) and len(entry) == 2 else (entry, "")
            if not isinstance(lm, BaseLM) or not isinstance(when, str):
                raise TypeError(f"Expected a dspy.BaseLM, or a (dspy.BaseLM, description) pair, for {name!r}")
            self._flex_ctx.lms[name] = (lm, " ".join(f"Ask {lm.model} for a text response. {when}".split()))
        self._given_lms = frozenset(self._flex_ctx.lms)  # loading a state keeps these and replaces the others
        self._libraries = Libraries(libraries)
        self._provided = with_types(self._libraries, self._flex_ctx.custom_types().values())  # what interpreters get

        self._module_src: str | None = None
        self._environment: dict[str, Any] | None = None
        self.lm = None

        _validate_interpreter_factory(interpreter_factory)
        self._interpreter_factory = interpreter_factory
        self._max_predictor_calls = max_predictor_calls

        self._rebuild_bridge()
        self._bind_code(self._baseline_src())

    def _rebuild_bridge(self) -> None:
        self._bridge: BridgeRuntime = BridgeRuntime(self, self._interpreter_factory, self._max_predictor_calls)

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        state.pop("_bridge", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        super().__setstate__(state)
        if not hasattr(self._flex_ctx, "lms"):  # Whole programs saved before named LMs.
            self._flex_ctx.lms, self._given_lms = {}, frozenset()
        self.__dict__.setdefault("_libraries", Libraries())  # a module pickled before it declared libraries
        self.__dict__.setdefault("_provided", self._libraries)
        self.__dict__.setdefault("_environment", None)
        self._rebuild_bridge()
        if self._module_src is not None:
            self._bridge.bind(self._module_src)

    @property
    def signature(self) -> type[Signature]:
        return self._signature_cls

    @property
    def libraries(self) -> Libraries:
        """What the code may import besides dspy and the standard library: the ``libraries`` it was declared with."""
        return self._libraries

    @property
    def module_src(self) -> str | None:
        return self._module_src

    @property
    def environment(self) -> dict[str, Any] | None:
        """What this module's code was validated against, or ``None`` if nothing is recorded.

        - ``python``: the interpreter's Python version.
        - ``requires``: the packages the libraries use, with their versions.
        - ``sources`` and ``wheels``: a hash of each of your own source files and wheels.
        - ``tools``: a fingerprint of each tool.

        ``dspy.GEPA`` and ``pin`` record it. It is saved with the module, and cleared when the code changes.
        """
        return copy.deepcopy(self._environment)

    def pin(self) -> dict[str, Any] | None:
        """Record the current environment as the one the code was validated against, and return it.

        Call it if ``check_environment`` lists a change and your evaluation still passes. With libraries, this starts an
        interpreter.
        """
        self._environment = self._resolve_environment() or None
        return self.environment

    def check_environment(self) -> list[str]:
        """List what changed since the environment was recorded, such as ``"shopkit/vat.py changed"`` or
        ``"regex is 2026.7.19, was 2024.11.6"``.

        The list is empty if nothing changed or nothing is recorded. In CI, assert that it is empty. The first call of a
        loaded module runs the same check and warns. With libraries, this starts an interpreter.
        """
        return self._changes()

    def dump_state(self, json_mode: bool = True) -> dict[str, Any]:
        state = {
            "module_src": self._module_src,
            "lm": self.lm.dump_state() if self.lm else None,
            "required_tools": sorted(self._flex_ctx.tools_by_name()),
            "lms": {name: {"lm": lm.dump_state(), "description": desc} for name, (lm, desc) in self._flex_ctx.lms.items()},
        }
        if self._libraries:
            state["libraries"] = self._libraries.declaration()
        if self._environment:
            state["environment"] = copy.deepcopy(self._environment)
        return state

    def load_state(self, state: dict[str, Any], *, allow_unsafe_lm_state: bool = False) -> None:
        # Which libraries the code was written against is part of its task: checked before anything is loaded.
        saved, declared = state.get("libraries") or [], self._libraries.declaration()
        if sorted(saved) != sorted(declared):
            raise ValueError(
                f"dspy.Flex {self._name}: this program was saved with the libraries {saved or 'none'}, and this Flex "
                f"declares {declared or 'none'}. Libraries are part of the task: declare the same, as in "
                "dspy.Flex(..., libraries=[...]), or optimize the module again."
            )
        tools = self._flex_ctx.tools_by_name()
        if missing := sorted(set(state.get("required_tools", [])) - tools.keys()):
            raise ValueError(f"Missing Flex tools: {missing}. Supply them by name when constructing Flex.")

        def load_lm(saved: dict[str, Any]) -> Any:
            sanitized = _sanitize_lm_state(saved, allow_unsafe_lm_state)
            return BaseLM.load_state(sanitized, allow_custom_lm_class=allow_unsafe_lm_state) if sanitized else None

        lms = {name: entry for name, entry in self._flex_ctx.lms.items() if name in self._given_lms}
        for name, saved in state.get("lms", {}).items():
            if name in tools:
                raise ValueError(f"The saved Flex has an LM named {name!r}, which is a tool here. Rename the tool.")
            if name not in lms:
                lms[name] = (load_lm(saved["lm"]), saved["description"])
        lm = load_lm(state.get("lm") or {})

        if module_src := state.get("module_src"):
            self._bind_code(module_src)
        self.lm, self._flex_ctx.lms = lm, lms
        environment = state.get("environment")
        self._environment = copy.deepcopy(environment) if isinstance(environment, dict) and environment else None

    def _ask(self, question: str, argument: Any, interpreter: Any = None) -> str:
        """What ``dspy.primitives.libraries`` answers to ``question`` in the interpreter this module's code runs in:
        in ``interpreter``, one set up for a forward, or else in a new one."""
        code, variables = _ASK.format(question=question), {"__dspy_argument": argument}
        if interpreter is None:
            answer = self._bridge.run(code, variables)
        else:
            answer = interpreter.execute(code, variables=variables)
        if not isinstance(answer, str):
            raise CodeInterpreterError(f"The interpreter did not describe its environment (it returned {answer!r}).")
        return answer

    def _library_reference(self) -> str | None:
        """The libraries' API as the interpreter has them, for the code optimizer."""
        specs = list(self._provided.specs)
        return self._ask("reference", specs) if specs else None

    def _resolve_environment(self) -> dict[str, Any]:
        """What the code runs against now: what the libraries resolve to in the interpreter, each wheel's hash, and
        each tool's fingerprint."""
        record: dict[str, Any] = {}
        if self._libraries:
            record = json.loads(self._ask("describe", list(self._provided.specs)))
        if self._libraries.wheels:
            record["wheels"] = {wheel.name: wheel_digest(wheel) for wheel in self._libraries.wheels}
        if tools := {name: _fingerprint(tool) for name, tool in self._flex_ctx.tools_by_name().items()}:
            record["tools"] = tools
        return record

    def _changes(self, interpreter: Any = None) -> list[str]:
        """How the environment the code runs in now differs from the recorded one: in ``interpreter``, one set up for
        a forward, or else in a new one."""
        record = self._environment
        if not record:
            return []
        changes: list[str] = []
        if "python" in record and all(wheel.is_file() for wheel in self._libraries.wheels):  # else none starts
            found = json.loads(self._ask("verify", record, interpreter))
            changes += differences(record, found["python"], found["versions"], found["hashes"])
        changes += wheel_changes(record.get("wheels") or {}, self._libraries.wheels)
        tools = {name: _fingerprint(tool) for name, tool in self._flex_ctx.tools_by_name().items()}
        for name, was in (record.get("tools") or {}).items():
            if tools.get(name) != was:
                changes.append(f"tool {name} changed")
        return changes

    def _comparison(self) -> tuple[str, Any]:
        """What the outcome of ``_changes`` depends on: the record, the libraries and tools this module has now, what
        the record lists as this machine has it now, and where its interpreters come from. Two modules alike in all of
        these would be told the same."""
        tools = {name: _fingerprint(tool) for name, tool in self._flex_ctx.tools_by_name().items()}
        wheels = {wheel.name: wheel_digest(wheel) for wheel in self._libraries.wheels if wheel.is_file()}
        here = snapshot(self._environment or {})
        described = json.dumps(
            [self._environment, self._libraries.declaration(), here, wheels, tools], sort_keys=True, default=str
        )
        factory = resolve_interpreter_factory(self._interpreter_factory)
        try:
            hash(weakref.ref(factory))
        except TypeError:  # it cannot be a weak key, so its type is
            described, factory = f"{described} {id(factory)}", type(factory)
        return hashlib.sha256(described.encode()).hexdigest(), factory

    def _check_environment_once(self, interpreter: Any) -> None:
        """Compare the recorded environment with the one of ``interpreter``, set up for a forward, and warn about
        what differs: once per process for each such comparison, and never failing the forward."""
        if not self._environment:
            return
        try:
            digest, factory = self._comparison()
            with _checked_lock:
                compared = _checked.setdefault(factory, set())
                if digest in compared:
                    return
                compared.add(digest)
            changes = self._changes(interpreter)
        except Exception:  # a record that cannot be read, or an interpreter that cannot answer
            logger.debug("dspy.Flex %s: could not compare its recorded environment", self._name, exc_info=True)
            return
        if changes:
            logger.warning(
                "dspy.Flex %s: its code was validated against another environment (%s). Run your evaluation again, "
                "then call pin(), or optimize it again.",
                self._name,
                "; ".join(changes),
            )

    def reset(self) -> None:
        """Clear the LM; ``module_src`` is kept, and predictors are rebuilt from it each forward."""
        self.lm = None

    def named_predictors(self):
        """A Flex's update unit is only its ``module_src``."""
        return []

    def set_lm(self, lm) -> None:
        self.lm = lm

    def get_lm(self):
        return self.lm

    def __repr__(self):
        return f"{self.__class__.__name__}({self._name})"

    def _baseline_src(self) -> str:
        """Starting source: one predictor over the whole signature, wrapped in a ``dspy.Module``.

        Uses ``dspy.RLM`` when tools are provided; otherwise a single ``dspy.Predict``.
        """
        cls: type[Signature] = self._signature_cls
        returns = ", ".join(f"{name}=result[{name!r}]" for name in cls.output_fields)
        preamble = ""
        if any(self._flex_ctx.field_kwargs().values()):
            # A class-based signature keeps the field descriptions and constraints that the string form drops.
            sig_arg = self._class_name().removesuffix("Module")
            preamble = self._flex_ctx.render_signature_class(sig_arg) + "\n\n\n"
        else:
            sig_str = self._flex_ctx.render_signature_string()
            instructions = (getattr(cls, "instructions", "") or "").strip()
            if custom := self._flex_ctx.custom_types():
                # Caller-frame discovery does not find types nested inside list/dict annotations.
                bindings = ", ".join(f"{name!r}: {name}" for name in custom)
                sig_arg = f"dspy.Signature({sig_str!r}, {instructions!r}, custom_types={{{bindings}}})"
            else:
                sig_arg = f"dspy.Signature({sig_str!r}, {instructions!r})" if instructions else repr(sig_str)
        tool_names = [*self._flex_ctx.tools_by_name(), *self._flex_ctx.lms]
        if tool_names:
            validate_rlm_tool_names(tool_names, set(cls.input_fields))
            reserved = {"self", "super", self._class_name(), *self._flex_ctx.custom_types()}
            if preamble:  # the signature's class: its name, and the names it uses, like `list`
                names = (node for node in ast.walk(ast.parse(preamble)) if isinstance(node, ast.Name))
                reserved |= {sig_arg, *(node.id for node in names if isinstance(node.ctx, ast.Load))}
            for name in tool_names:
                # Python mangles private names inside the generated class.
                if name in reserved or (name.startswith("__") and not name.endswith("__")):
                    raise ValueError(f"Tool name {name!r} is reserved by the generated Flex module")
            attr, ctor = "rlm", f"dspy.RLM({sig_arg}, tools=[{', '.join(tool_names)}])"
        else:
            attr, ctor = "predict", f"dspy.Predict({sig_arg})"
        return preamble + (
            f"class {self._class_name()}(dspy.Module):\n"
            "    def __init__(self):\n"
            "        super().__init__()\n"
            f"        self.{attr} = {ctor}\n"
            "\n"
            "    def forward(self, **inputs):\n"
            f"        result = self.{attr}(**inputs)\n"
            f"        return dspy.Prediction({returns})"
        )

    def _class_name(self) -> str:
        base = self._name if (self._name and self._name.isidentifier()) else "Flex"
        return f"{base}Module"

    def _bind_code(self, module_src: str) -> None:
        self._bridge.bind(module_src)
        if module_src != self._module_src:
            self._environment = None  # recorded for other code
        self._module_src = module_src

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Run the bound ``forward`` inside the interpreter."""
        if args:
            raise TypeError("dspy.Flex accepts keyword inputs only")
        if self.lm is not None:
            with settings.context(lm=self.lm):
                return self._bridge.forward(kwargs)
        return self._bridge.forward(kwargs)


def _fingerprint(tool: Any) -> str:
    """A hash of what a tool looks like to the code: its name, description and arguments."""
    tool = tool if isinstance(tool, Tool) else Tool(tool)
    args = {
        name: {**schema, "default": sorted(schema["default"], key=str)}
        if isinstance(schema, dict) and schema.get("uniqueItems") and isinstance(schema.get("default"), list)
        else schema
        for name, schema in tool.args.items()
    }  # a set's items have another order in each process
    described = json.dumps([tool.name, tool.desc, args], sort_keys=True, default=str)
    described = re.sub(r" at 0x[0-9a-fA-F]+", "", described)  # an object's address, in a default, is new in each process
    return hashlib.sha256(described.encode()).hexdigest()[:12]
