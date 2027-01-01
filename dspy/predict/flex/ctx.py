from __future__ import annotations

import ast
import copy
import math
import types
import typing
from dataclasses import dataclass, field
from typing import Any, get_args, get_origin

from dspy.adapters.types.decision import Choice, Noul, Score
from dspy.clients.base_lm import BaseLM
from dspy.primitives.libraries import module_of
from dspy.signatures.field import PYDANTIC_CONSTRAINT_MAP


@dataclass
class FlexContext:
    """Signature and tools that the baseline and code-optimization prompts render from."""

    signature_cls: type
    tools: list[Any] = field(default_factory=list)
    lms: dict[str, tuple[BaseLM, str]] = field(default_factory=dict)  # with the description each is shown by

    def __deepcopy__(self, memo: dict[int, Any]) -> FlexContext:
        """A copy calls the same LMs, so metrics can compare a trace's ``predictor.lm`` with one, as GEPA copies programs."""
        return FlexContext(self.signature_cls, copy.deepcopy(self.tools, memo), dict(self.lms))

    def tools_by_name(self) -> dict[str, Any]:
        """User-provided tools, before named LMs are exposed as tools."""
        out: dict[str, Any] = {}
        for tool in self.tools:
            name = getattr(tool, "name", None) or getattr(tool, "__name__", None)
            if name in out or name in self.lms:
                raise ValueError(f"Duplicate tool name '{name}'")
            out[name] = tool
        return out

    def render_signature_spec(self) -> str:
        cls = self.signature_cls
        name = getattr(cls, "__name__", "AnonymousSignature")
        objective = getattr(cls, "instructions", "") or ""

        def _fmt(fields_dict: dict[str, Any]) -> str:
            lines: list[str] = []
            for fname, finfo in fields_dict.items():
                type_str = _type_name(finfo.annotation)
                extra = finfo.json_schema_extra or {}
                desc = extra.get("desc", "")
                line = f"  - {fname}: {type_str}"
                if desc and not desc.startswith("${"):
                    line += f"  -- {desc}"
                lines.append(line)
            return "\n".join(lines) if lines else "  (none)"

        return (
            f"Signature: {name}\n"
            f"Objective (docstring): {objective}\n"
            f"Input fields:\n{_fmt(cls.input_fields)}\n"
            f"Output fields:\n{_fmt(cls.output_fields)}\n"
        )

    def render_signature_string(self) -> str:
        """Render a parseable ``"in: T, in2 -> out: T2"`` string for the baseline."""
        cls = self.signature_cls
        custom = self.custom_types()

        def _render(fields_dict: dict[str, Any]) -> str:
            parts: list[str] = []
            for fname, finfo in fields_dict.items():
                try:
                    parts.append(f"{fname}: {render_annotation(finfo.annotation, custom)}")
                except ValueError:
                    parts.append(fname)
            return ", ".join(parts)

        return f"{_render(cls.input_fields)} -> {_render(cls.output_fields)}"

    def field_kwargs(self) -> dict[str, dict[str, Any]]:
        """Each field's InputField/OutputField kwargs that the string form drops: its desc and constraints."""
        out: dict[str, dict[str, Any]] = {}
        for fname, finfo in self.signature_cls.fields.items():
            desc = (finfo.json_schema_extra or {}).get("desc", "")
            kwargs = {"desc": desc} if desc and not desc.startswith("${") else {}
            for m in finfo.metadata:
                for k in PYDANTIC_CONSTRAINT_MAP:
                    # Only plain numbers can be written into source and sent back as JSON (not Decimal or inf).
                    if isinstance(v := getattr(m, k, None), int | float) and math.isfinite(v):
                        kwargs[k] = v
            out[fname] = kwargs
        return out

    def render_signature_class(self, class_name: str) -> str:
        """Render a class-based ``dspy.Signature`` that keeps each field's desc and constraints."""
        cls = self.signature_cls
        custom = self.custom_types()
        lines = [f"class {class_name}(dspy.Signature):"]
        instructions = (getattr(cls, "instructions", "") or "").strip()
        if instructions:
            lines += [f"    {instructions!r}", ""]
        for fname, kwargs in self.field_kwargs().items():
            ctor = "InputField" if fname in cls.input_fields else "OutputField"
            field = f"dspy.{ctor}({', '.join(f'{k}={v!r}' for k, v in kwargs.items())})"
            try:
                ann = render_annotation(cls.fields[fname].annotation, custom)
            except ValueError:
                lines.append(f"    {fname} = {field}")
                continue
            lines.append(f"    {fname}: {ann} = {field}")
        return "\n".join(lines)

    def custom_types(self) -> dict[str, type]:
        cls = self.signature_cls
        out: dict[str, type] = {}
        for finfo in {**cls.input_fields, **cls.output_fields}.values():
            _collect_custom_types(finfo.annotation, out)
        return out

    def render_context_blurb(
        self, sandboxed: bool = False, libraries: list[str] | tuple[str, ...] = (), library_reference: str | None = None
    ) -> str:
        """The tools, libraries and execution notes the code optimizer is told about. ``libraries`` are the specs of the
        module's libraries, and ``library_reference`` their API as its interpreter has them (``Flex`` reads it there);
        without it they are listed by how they are imported."""
        parts: list[str] = []
        if self.tools:
            tool_lines: list[str] = []
            for tname, tool in self.tools_by_name().items():
                tdesc = getattr(tool, "desc", None) or getattr(tool, "__doc__", "") or ""
                tdesc = tdesc.strip().splitlines()[0] if tdesc else ""
                tool_lines.append(f"  - {tname}: {tdesc}")
            parts.append("Available tools (in scope by name):\n" + "\n".join(tool_lines))
        if self.lms:
            lm_lines = [f"  - {name}(prompt: str) -> str: {desc}" for name, (_, desc) in self.lms.items()]
            parts.append(
                "Other LMs (functions in scope by name):\n" + "\n".join(lm_lines) + "\n"
                "Every predictor runs on the default LM; these functions are the only way to use another one. Call one "
                "where its description or the feedback says it helps, not by default: each call is an LM call. It sees "
                "only the prompt you write, so put the instructions, the data and the answer format in it, and parse "
                "the text it returns. To let a `dspy.RLM` or `dspy.ReAct` decide when to call it, pass it in `tools=[...]`; "
                "it can't be an RLM's `sub_lm`."
            )
        if libraries:
            listed = "\n".join(
                f"  - from {module_of(spec)} import {spec.partition(':')[2].split('.')[0]}" if ":" in spec
                else f"  - import {spec}"
                for spec in libraries
            )
            parts.append(
                "Libraries the module may import, with an import at the top of the module. Use them for what they "
                "do, and DSPy's modules for what needs a language model. Use only what each reference documents. "
                "Import nothing besides these and the standard library:\n\n" + (library_reference or listed)
            )
        if sandboxed:
            parts.append(
                "This module runs in a sandbox: the tools listed above run on the host, and functions you "
                "define inside the module run in the sandbox. Either kind can be called directly in forward "
                "or passed to dspy.ReAct/dspy.RLM."
            )
            modules = [module_of(spec) for spec in libraries]
            if custom := [name for name, t in self.custom_types().items() if _is_user_type(t, modules)]:
                parts.append(
                    f"In the sandbox, values of {', '.join(sorted(custom))} are plain data, the JSON the type writes, "
                    "like a dict of a model's fields: read them that way, and where the signature names the type, return "
                    "such data, which the host reads as the type. The types' methods and properties stay on the host."
                )
        return "\n\n".join(parts) if parts else "(no extra context)"


def _type_name(t: Any) -> str:
    if t is None:
        return "None"
    name = getattr(t, "__name__", None)
    if name:
        return name
    return str(t).replace("typing.", "")


def _is_user_type(t: type, libraries: list[str] | tuple[str, ...] = ()) -> bool:
    """A type of the user's, whose values are plain data in the sandbox (see ``facade.HostValues``). One of the
    ``libraries`` the sandbox imports is not: its values are objects of it there."""
    from dspy.primitives.facade import _import_path

    return _import_path(t, libraries) is None


def _decision_base(annotation: Any) -> type | None:
    """The ``Noul``, ``Score`` or ``Choice`` that a configured decision type, like ``Choice[...]``, subscripts."""
    if isinstance(annotation, type) and not annotation.__name__.isidentifier():
        return next((base for base in (Noul, Score, Choice) if issubclass(annotation, base)), None)
    return None


def _collect_custom_types(annotation: Any, out: dict[str, type]) -> None:
    """Add every non-builtin type named anywhere in ``annotation`` to ``out``, keyed by name."""
    for arg in get_args(annotation):
        _collect_custom_types(arg, out)
    annotation = _decision_base(annotation) or annotation  # Choice[...] is written with the name Choice
    if get_origin(annotation) is not None or annotation is type(None):
        return
    name = getattr(annotation, "__name__", None)
    if isinstance(annotation, type) and name and name.isidentifier() and annotation.__module__ != "builtins":
        out[name] = annotation


_BUILTIN_TYPES = (int, str, float, bool, list, tuple, dict, set, frozenset, complex, bytes, bytearray)


def render_annotation(annotation: Any, custom_types: dict[str, type] | None = None) -> str:
    """Render ``annotation`` as a signature-string type token, the inverse of dspy's
    ``_parse_type_node``."""
    return ast.unparse(_render_type_node(annotation, custom_types or {}))


def _render_type_node(annotation: Any, custom_types: dict[str, type]) -> ast.expr:
    """Build the annotation AST for ``annotation``, emitting only nodes ``_parse_type_node`` handles."""
    if annotation is type(None):
        return ast.Constant(value=None)

    origin = get_origin(annotation)
    base = _decision_base(annotation)
    if base is not None and custom_types.get(base.__name__) is base:
        # dspy names a configured decision type as it is written, e.g. `Choice[('spam', 'Unsolicited'), ...]`.
        return ast.parse(annotation.__name__, mode="eval").body
    if origin is None:
        name = getattr(annotation, "__name__", None)
        if annotation in _BUILTIN_TYPES:
            return ast.Name(id=annotation.__name__)
        if annotation is Any or (name and typing.__dict__.get(name) is annotation):
            return ast.Name(id=name or "Any")
        if isinstance(annotation, type) and name and custom_types.get(name) is annotation:
            return ast.Name(id=name)
        raise ValueError(
            f"Annotation {annotation!r} has no name the signature-string grammar can resolve; "
            "pass it via custom_types to make it renderable."
        )

    args = get_args(annotation)
    if origin in (typing.Union, types.UnionType):
        node = _render_type_node(args[0], custom_types)
        for arg in args[1:]:
            node = ast.BinOp(left=node, op=ast.BitOr(), right=_render_type_node(arg, custom_types))
        return node
    if origin is typing.Literal:
        if not all(v is None or isinstance(v, (str, int, bool, bytes)) for v in args):
            raise ValueError(f"Literal values in {annotation!r} are not signature-string constants.")
        elts: list[ast.expr] = [ast.Constant(value=v) for v in args]
        return ast.Subscript(value=ast.Name(id="Literal"), slice=ast.Tuple(elts=elts) if len(elts) > 1 else elts[0])

    base = _render_type_node(origin, custom_types)
    elts = [ast.Constant(value=...) if a is Ellipsis else _render_type_node(a, custom_types) for a in args]
    return ast.Subscript(value=base, slice=ast.Tuple(elts=elts) if len(elts) > 1 else elts[0])


def _strip_code_fences(s: str) -> str:
    s = (s or "").strip()
    if s.startswith("```"):
        nl = s.find("\n")
        if nl != -1:
            s = s[nl + 1 :]
        if s.endswith("```"):
            s = s[:-3]
    # Normalize tabs so exec doesn't choke on mixed tabs/spaces from the LM's output.
    return s.strip().expandtabs(4)
