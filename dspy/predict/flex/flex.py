from __future__ import annotations

import ast
from typing import Any, Callable

from dspy.clients.base_lm import BaseLM
from dspy.dsp.utils.settings import settings
from dspy.predict.flex.bridge import BridgeRuntime
from dspy.predict.flex.ctx import FlexContext
from dspy.predict.parameter import Parameter
from dspy.predict.predict import _sanitize_lm_state
from dspy.predict.rlm import validate_rlm_tool_names
from dspy.primitives.code_interpreter import CodeInterpreter, _validate_interpreter_factory
from dspy.primitives.module import Module
from dspy.primitives.python_interpreter import PythonInterpreter
from dspy.signatures.signature import Signature, ensure_signature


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

        self._module_src: str | None = None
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
        self._rebuild_bridge()
        if self._module_src is not None:
            self._bridge.bind(self._module_src)

    @property
    def signature(self) -> type[Signature]:
        return self._signature_cls

    @property
    def module_src(self) -> str | None:
        return self._module_src

    def dump_state(self, json_mode: bool = True) -> dict[str, Any]:
        return {
            "module_src": self._module_src,
            "lm": self.lm.dump_state() if self.lm else None,
            "required_tools": sorted(self._flex_ctx.tools_by_name()),
            "lms": {name: {"lm": lm.dump_state(), "description": desc} for name, (lm, desc) in self._flex_ctx.lms.items()},
        }

    def load_state(self, state: dict[str, Any], *, allow_unsafe_lm_state: bool = False) -> None:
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
        self._module_src = module_src

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Run the bound ``forward`` inside the interpreter."""
        if args:
            raise TypeError("dspy.Flex accepts keyword inputs only")
        if self.lm is not None:
            with settings.context(lm=self.lm):
                return self._bridge.forward(kwargs)
        return self._bridge.forward(kwargs)
