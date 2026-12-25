import ast
import enum
import inspect
import json
import threading
import types
from collections import OrderedDict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, Any, Literal, Union, get_args, get_origin

import json_repair
import pydantic
from pydantic import TypeAdapter
from pydantic.fields import FieldInfo

from dspy.adapters.types.base_type import Type as DspyType
from dspy.adapters.types.code import Code
from dspy.adapters.types.reasoning import Reasoning
from dspy.signatures.utils import get_dspy_field_type

if TYPE_CHECKING:
    from dspy.adapters.base import Adapter
    from dspy.signatures.signature import Signature


def _get_adapter() -> "Adapter":
    """Resolve the configured adapter, or DSPy's implicit default."""
    from dspy.adapters.xml_adapter import XMLAdapter
    from dspy.dsp.utils.settings import settings

    return settings.adapter if settings.adapter is not None else XMLAdapter(use_native_function_calling=True)


def annotation_allows_none(annotation: Any) -> bool:
    """Whether the annotation admits None (e.g. `str | None`, `Optional[str]`, `None`)."""
    if annotation is None or annotation is type(None):
        return True

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is Annotated:
        return bool(args) and annotation_allows_none(args[0])

    if origin is Union or origin is types.UnionType:
        return any(annotation_allows_none(arg) for arg in args)

    return False


def apply_output_field_defaults(signature: "type[Signature]", fields: dict[str, Any]) -> dict[str, Any]:
    """
    Fill output fields that are missing from a parsed LM response, in signature order.

    An output field is optional when it declares a default, a default factory, or an annotation
    that allows None; a missing optional field takes that fallback (in that order of precedence).
    """
    return _complete_fields(signature.output_fields, fields)


def _complete_fields(outputs: dict[str, FieldInfo], fields: dict[str, Any]) -> dict[str, Any]:
    completed = {}
    for name, field_info in outputs.items():
        if name in fields:
            completed[name] = fields[name]
        elif not field_info.is_required():
            completed[name] = field_info.get_default(call_default_factory=True)
        elif annotation_allows_none(field_info.annotation):
            completed[name] = None
    return completed


def _annotation_is_subclass(annotation: Any, expected_base: type) -> bool:
    try:
        return inspect.isclass(annotation) and issubclass(annotation, expected_base)
    except TypeError:
        return False


_ADAPTER_CACHE_SIZE = 128
_adapter_cache: OrderedDict[Any, "_CachedAdapter"] = OrderedDict()
_adapter_cache_lock = threading.Lock()


def _annotation_key(annotation):
    # Union and Literal equality ignore argument order (and Literal[1] == Literal[True] inside a
    # tuple), but schemas show both, so the key keeps every argument with its type, in order.
    return annotation, type(annotation), tuple(map(_annotation_key, get_args(annotation)))


def _class_state(cls):
    # JSON schema generation reads these from the class, and a rebuild replaces its core schema.
    config = getattr(cls, "model_config", None)
    return cls.__name__, cls.__doc__, dict(config) if isinstance(config, dict) else config


class _CachedAdapter:
    """A TypeAdapter and its JSON schemas, with the state of the classes they were built from."""

    def __init__(self, annotation):
        self.adapter = TypeAdapter(annotation)
        self.schemas = {}
        self.classes = []

    def track_classes(self):
        nodes = [self.adapter.core_schema]
        classes = set()
        while nodes:
            node = nodes.pop()
            if isinstance(node, dict):
                if isinstance(node.get("cls"), type):
                    classes.add(node["cls"])
                nodes.extend(node.values())
            elif isinstance(node, list):
                nodes.extend(node)
        self.classes = [(cls, cls.__dict__.get("__pydantic_core_schema__"), _class_state(cls)) for cls in classes]

    def is_current(self):
        return all(
            cls.__dict__.get("__pydantic_core_schema__") is core and _class_state(cls) == state
            for cls, core, state in self.classes
        )

    def json_schema(self, by_alias=True):
        """The cached schema itself; callers must not mutate it."""
        if by_alias not in self.schemas:
            self.schemas[by_alias] = self.adapter.json_schema(by_alias=by_alias)
        return self.schemas[by_alias]


def _cached_adapter(annotation) -> _CachedAdapter:
    """Reuse one TypeAdapter per annotation. Unhashable or not fully defined annotations aren't cached,
    and an entry is rebuilt when a model it uses is rebuilt or its docstring, name, or config changes."""
    key = _annotation_key(annotation)
    try:
        hash(key)
    except TypeError:  # e.g. unhashable Annotated metadata
        return _CachedAdapter(annotation)
    with _adapter_cache_lock:
        entry = _adapter_cache.get(key)
        if entry is not None:
            _adapter_cache.move_to_end(key)
    if entry is not None and entry.is_current():
        return entry
    entry = _CachedAdapter(annotation)
    if entry.adapter.pydantic_complete:
        entry.track_classes()
        with _adapter_cache_lock:
            _adapter_cache[key] = entry
            if len(_adapter_cache) > _ADAPTER_CACHE_SIZE:
                _adapter_cache.popitem(last=False)
    return entry


_BUILTIN_ADAPTERS = {cls: TypeAdapter(cls) for cls in (list, dict, int, float, bool)}


def _type_adapter(annotation) -> TypeAdapter:
    # Skip the cache's key and staleness checks on the hot serialize_for_json path.
    if type(annotation) is type and annotation in _BUILTIN_ADAPTERS:
        return _BUILTIN_ADAPTERS[annotation]
    return _cached_adapter(annotation).adapter


def _copy_containers(value):
    # JSON schemas hold JSON values, so copying dicts and lists copies everything mutable (3x faster than deepcopy).
    if isinstance(value, dict):
        return {k: _copy_containers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy_containers(v) for v in value]
    return value


def _json_schema(annotation, by_alias=True) -> dict[str, Any]:
    """A copy of `TypeAdapter(annotation).json_schema(by_alias=by_alias)`, generated once per annotation."""
    return _copy_containers(_cached_adapter(annotation).json_schema(by_alias))


def serialize_for_json(value: Any) -> Any:
    """
    Formats the specified value so that it can be serialized as a JSON string.

    Args:
        value: The value to format as a JSON string.
    Returns:
        The formatted value, which is serializable as a JSON string.
    """
    if value is None or type(value) in (str, int, float, bool):
        return value

    # Format the value as a JSON-compatible object using pydantic. A nested value pydantic can't
    # serialize (e.g. a numpy scalar) becomes its string form without affecting its siblings; the
    # whole value falls back to its string form only if pydantic can't handle it at all.
    try:
        return _type_adapter(type(value)).dump_python(value, mode="json", fallback=str)
    except Exception as exc:
        from dspy.adapters.types.base_type import TypeFormatError

        if isinstance(exc, TypeFormatError):
            raise
        if isinstance(exc.__cause__, TypeFormatError):
            raise exc.__cause__ from None
        return str(value)


def format_tool_calls(field_info: FieldInfo, value: Any) -> Any:
    """Render a tool-call field without protocol metadata; nested application data stays intact."""
    from dspy.adapters.types.tool import ToolCalls

    if field_info.annotation in (ToolCalls, ToolCalls | None) and isinstance(value, dict):
        value = ToolCalls.model_validate(value)
    if not isinstance(value, ToolCalls):
        return value
    formatted = value.format()
    if value.tool_call_results is not None:
        formatted["tool_call_results"] = value.tool_call_results
    return formatted


def format_field_value(field_info: FieldInfo, value: Any, assume_text=True) -> str | dict:
    """
    Formats the value of the specified field according to the field's DSPy type (input or output),
    annotation (e.g. str, int, etc.), and the type of the value itself.

    Args:
      field_info: Information about the field, including its DSPy field type and annotation.
      value: The value of the field.
    Returns:
      The formatted value of the field, represented as a string.
    """
    string_value = None
    if isinstance(value, list) and field_info.annotation is str:
        # If the field has no special type requirements, format it as a nice numbered list for the LM.
        string_value = _format_input_list_field_value(value)
    else:
        jsonable_value = serialize_for_json(format_tool_calls(field_info, value))
        if isinstance(jsonable_value, dict) or isinstance(jsonable_value, list):
            string_value = json.dumps(jsonable_value, ensure_ascii=False)
        else:
            # If the value is not a Python representation of a JSON object or Array
            # (e.g. the value is a JSON string), just use the string representation of the value
            # to avoid double-quoting the JSON string (which would hurt accuracy for certain
            # tasks, e.g. tasks that rely on computing string length)
            string_value = str(jsonable_value)

    if assume_text:
        return string_value
    else:
        return {"type": "text", "text": string_value}


def _get_json_schema(field_type):
    def move_type_to_front(d):
        # Move the 'type' key to the front of the dictionary, recursively, for LLM readability/adherence.
        if isinstance(d, Mapping):
            return {
                k: move_type_to_front(v) for k, v in sorted(d.items(), key=lambda item: (item[0] != "type", item[0]))
            }
        elif isinstance(d, list):
            return [move_type_to_front(item) for item in d]
        return d

    # move_type_to_front builds new containers, so the cached schema is never handed out.
    return move_type_to_front(_cached_adapter(field_type).json_schema())


def translate_field_type(field_name, field_info):
    field_type = field_info.annotation

    if get_dspy_field_type(field_info) == "input" or field_type is str or field_type is Reasoning:
        desc = ""
    elif field_type is bool:
        desc = "must be True or False"
    elif field_type in (int, float):
        desc = f"must be a single {field_type.__name__} value"
    elif _annotation_is_subclass(field_type, enum.Enum):
        enum_vals = "; ".join(str(member.value) for member in field_type)
        desc = f"must be one of: {enum_vals}"
    elif hasattr(field_type, "__origin__") and field_type.__origin__ is Literal:
        desc = (
            # Strongly encourage the LM to avoid choosing values that don't appear in the
            # literal or returning a value of the form 'Literal[<selected_value>]'
            f"must exactly match (no extra characters) one of: {'; '.join([str(x) for x in field_type.__args__])}"
        )
    elif _annotation_is_subclass(field_type, Code) and field_type.description():
        # Code has a rich type description already; avoid duplicating its large schema block.
        desc = ""
    else:
        desc = f"must adhere to the JSON schema: {json.dumps(_get_json_schema(field_type), ensure_ascii=False)}"

    desc = (" " * 8) + f"# note: the value you produce {desc}" if desc else ""
    return f"{{{field_name}}}{desc}"


def find_enum_member(enum, identifier):
    """
    Finds the enum member corresponding to the specified identifier, which may be the
    enum member's name or value.

    Args:
        enum: The enum to search for the member.
        identifier: If the enum is explicitly-valued, this is the value of the enum member to find.
                    If the enum is auto-valued, this is the name of the enum member to find.
    Returns:
        The enum member corresponding to the specified identifier.
    """
    # Check if the identifier is a valid enum member value *before* checking if it's a valid enum
    # member name, since the identifier will be a value for explicitly-valued enums. This handles
    # the (rare) case where an enum member value is the same as another enum member's name in
    # an explicitly-valued enum
    for member in enum:
        if member.value == identifier:
            return member

    # If the identifier is not a valid enum member value, check if it's a valid enum member name,
    # since the identifier will be a member name for auto-valued enums
    if identifier in enum.__members__:
        return enum[identifier]

    raise ValueError(f"{identifier} is not a valid name or value for the enum {enum.__name__}")


def parse_value(value, annotation):
    if annotation is str:
        return str(value)

    if isinstance(annotation, enum.EnumMeta):
        return find_enum_member(annotation, value)

    origin = get_origin(annotation)

    if origin is Literal:
        allowed = get_args(annotation)
        if value in allowed:
            return value

        if isinstance(value, str):
            v = value.strip()
            if v.startswith(("Literal[", "str[")) and v.endswith("]"):
                v = v[v.find("[") + 1 : -1]
            if len(v) > 1 and v[0] == v[-1] and v[0] in "\"'":
                v = v[1:-1]

            if v in allowed:
                return v

            # Coerce string forms of non-string members (e.g. "2" for Literal[1, 2, 3]) below.
            value = v

    if not isinstance(value, str):
        return _type_adapter(annotation).validate_python(value)

    if origin in (Union, types.UnionType) and type(None) in get_args(annotation) and str in get_args(annotation):
        # Handle union annotations, e.g., `str | None`, `Optional[str]`, `Union[str, int, None]`, etc.
        return _type_adapter(annotation).validate_python(value)

    candidate = json_repair.loads(value)  # json_repair.loads returns "" on failure.
    if candidate == "" and value != "":
        try:
            candidate = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            candidate = value

    try:
        return _type_adapter(annotation).validate_python(candidate)
    except pydantic.ValidationError as e:
        if _annotation_is_subclass(annotation, DspyType):
            try:
                # For dspy.Type, try parsing from the original value in case it has a custom parser
                return _type_adapter(annotation).validate_python(value)
            except pydantic.ValidationError:
                raise e
        raise


def get_annotation_name(annotation):
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is types.UnionType:
        # Render PEP 604 unions (e.g. `str | None`) the same way as `typing.Union`/`Optional` on Python < 3.14,
        # matching Python 3.14+ where `get_origin(str | None)` already returns `typing.Union`.
        origin = Union
    if origin is None:
        if annotation is Reasoning:
            # Keep backward compatibility with the old behavior in `dspy.ChainOfThought`, where reasoning
            # field type is treated as a string.
            return "str"
        if hasattr(annotation, "__name__"):
            return annotation.__name__
        else:
            return str(annotation)

    if origin is Literal:
        args_str = ", ".join(
            _quoted_string_for_literal_type_annotation(a) if isinstance(a, str) else get_annotation_name(a)
            for a in args
        )
        return f"{get_annotation_name(origin)}[{args_str}]"
    else:
        args_str = ", ".join(get_annotation_name(a) for a in args)
        return f"{get_annotation_name(origin)}[{args_str}]"


def get_field_description_string(fields: dict) -> str:
    field_descriptions = []
    for idx, (k, v) in enumerate(fields.items()):
        field_message = f"{idx + 1}. `{k}`"
        field_message += f" ({get_annotation_name(v.annotation)})"
        desc = v.json_schema_extra["desc"] if v.json_schema_extra["desc"] != f"${{{k}}}" else ""

        custom_types = DspyType.extract_custom_type_from_annotation(v.rebuild_annotation())
        for custom_type in custom_types:
            if len(custom_type.description()) > 0:
                desc += f"\n    Type description of {get_annotation_name(custom_type)}: {custom_type.description()}"

        field_message += f": {desc}"
        field_message += (
            f"\nConstraints: {v.json_schema_extra['constraints']}" if v.json_schema_extra.get("constraints") else ""
        )
        field_descriptions.append(field_message)
    return "\n".join(field_descriptions).strip()


def _format_input_list_field_value(value: list[Any]) -> str:
    """
    Formats the value of an input field of type list[Any].

    Args:
      value: The value of the list-type input field.
    Returns:
      A string representation of the input field's list value.
    """
    if len(value) == 0:
        return "N/A"
    if len(value) == 1:
        return _format_blob(value[0])

    return "\n".join([f"[{idx + 1}] {_format_blob(txt)}" for idx, txt in enumerate(value)])


def _format_blob(blob: str) -> str:
    """
    Formats the specified text blobs so that an LM can parse it correctly within a list
    of multiple text blobs.

    Args:
        blob: The text blob to format.
    Returns:
        The formatted text blob.
    """
    if "\n" not in blob and "«" not in blob and "»" not in blob:
        return f"«{blob}»"

    modified_blob = blob.replace("\n", "\n    ")
    return f"«««\n    {modified_blob}\n»»»"


def _quoted_string_for_literal_type_annotation(s: str) -> str:
    """
    Return the specified string quoted for inclusion in a literal type annotation.
    """
    has_single = "'" in s
    has_double = '"' in s

    if has_single and not has_double:
        # Only single quotes => enclose in double quotes
        return f'"{s}"'
    elif has_double and not has_single:
        # Only double quotes => enclose in single quotes
        return f"'{s}'"
    elif has_single and has_double:
        # Both => enclose in single quotes; escape each single quote with \'
        escaped = s.replace("'", "\\'")
        return f"'{escaped}'"
    else:
        # Neither => enclose in single quotes
        return f"'{s}'"
