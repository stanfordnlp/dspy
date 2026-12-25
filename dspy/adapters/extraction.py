"""Provider-neutral Extraction adapter for native extraction LMs and generative LMs."""

from __future__ import annotations

import copy
import datetime
import json
import logging
import math
import operator
import types
from dataclasses import dataclass
from typing import Annotated, Any, Union, cast, get_args, get_origin

from pydantic import TypeAdapter, ValidationError

from dspy.adapters.types.base_type import Type, parts_from_text
from dspy.adapters.types.extraction import Extracted, ExtractionField, is_unit_probability
from dspy.clients.backend_selection import CLIENT_KEYS, EXTRACTION_EXTENSIONS, extraction_envelope
from dspy.dsp.utils.settings import settings
from dspy.lm15 import Config, DocumentPart, ImagePart, Message, Request, TextPart
from dspy.utils.exceptions import AdapterParseError

logger = logging.getLogger(__name__)

# Valid duration unit multipliers into seconds for datetime.timedelta conversion.
# Note: "months" and "years" use conventional 30-day and 365-day approximations.
_DURATION_SECONDS: dict[str, float] = {
    "seconds": 1.0,
    "minutes": 60.0,
    "hours": 3600.0,
    "days": 86400.0,
    "weeks": 7 * 86400.0,
    "months": 30 * 86400.0,
    "years": 365 * 86400.0,
}

_SIMPLE_SCALARS: dict[type, str] = {
    str: "text",
    datetime.date: "date",
    datetime.time: "time",
    datetime.datetime: "datetime",
}

_SIMPLE_LIST_ITEMS: dict[type, str] = {
    str: "text",
    datetime.date: "date",
}

# Call-time options forwarded through Request.config (extensions or user_id).
_EXTRACTION_EXTENSION_OPTIONS: frozenset[str] = EXTRACTION_EXTENSIONS - {"fields"}
_EXTRACTION_CALL_OPTIONS: frozenset[str] = _EXTRACTION_EXTENSION_OPTIONS | {"user"}
_DSPY_EXECUTION_KEYS: frozenset[str] = frozenset(CLIENT_KEYS) | {"cache", "rollout_id"}


@dataclass(frozen=True)
class _InspectedField:
    base_type: Any
    nullable: bool
    outer_nullable: bool
    wrapper_cls: type[Extracted[Any]] | None
    meta: ExtractionField | None
    outer_extra_metas: tuple[Any, ...] = ()
    inner_extra_metas: tuple[Any, ...] = ()


@dataclass(frozen=True)
class _FieldSpec:
    name: str
    base_type: Any
    item_type: Any | None
    nullable: bool
    outer_nullable: bool
    wrapper_cls: type[Extracted[Any]] | None
    meta: ExtractionField | None
    wire_spec: dict[str, Any]
    null_threshold: float | None
    duration_unit: str | None = None
    validator: TypeAdapter[Any] | None = None


def _annotate(tp: Any, metas: tuple[Any, ...]) -> Any:
    return operator.getitem(Annotated, (tp, *metas)) if metas else tp


def _is_extracted_type(tp: Any) -> bool:
    try:
        return isinstance(tp, type) and issubclass(tp, Extracted)
    except TypeError:
        return False


def _unwrap_layer(tp: Any, extra_meta: tuple[Any, ...] = ()) -> tuple[Any, bool, tuple[Any, ...]]:
    """Strip Annotated and Optional/Union[T, None] around a single type layer."""
    nullable = False
    metas: list[Any] = list(extra_meta)
    current = tp
    while True:
        origin = get_origin(current)
        if origin is Annotated:
            args = get_args(current)
            current = args[0]
            metas.extend(args[1:])
            continue
        if origin in (Union, types.UnionType):
            args = get_args(current)
            non_none = [a for a in args if a is not type(None)]
            if len(non_none) == 1 and len(non_none) < len(args):
                nullable = True
                current = non_none[0]
                continue
        break
    return current, nullable, tuple(metas)


def _field_annotation_and_meta(field_info: Any) -> tuple[Any, tuple[Any, ...]]:
    if hasattr(field_info, "rebuild_annotation"):
        return field_info.rebuild_annotation(), ()
    return field_info.annotation, tuple(getattr(field_info, "metadata", ()) or ())


def _inspect_field(name: str, field_info: Any) -> _InspectedField:
    """Inspect a signature output field for Extracted[T], Optional, and ExtractionField."""
    ann, initial_meta = _field_annotation_and_meta(field_info)
    current, outer_nullable, outer_metas = _unwrap_layer(ann, initial_meta)

    wrapper_cls: type[Extracted[Any]] | None = None
    inner_nullable = False
    inner_metas: tuple[Any, ...] = ()
    if _is_extracted_type(current):
        wrapper_cls = current
        value_field = current.model_fields["value"]
        inner_ann, inner_initial = _field_annotation_and_meta(value_field)
        current, inner_nullable, inner_metas = _unwrap_layer(inner_ann, inner_initial)

    all_metas = outer_metas + inner_metas
    found = [m for m in all_metas if isinstance(m, ExtractionField)]
    if len(found) > 1:
        raise ValueError(f"Output field {name!r} has multiple ExtractionField annotations.")
    outer_extra = tuple(m for m in outer_metas if not isinstance(m, ExtractionField))
    inner_extra = tuple(m for m in inner_metas if not isinstance(m, ExtractionField))
    return _InspectedField(
        base_type=current,
        nullable=outer_nullable or inner_nullable,
        outer_nullable=outer_nullable,
        wrapper_cls=wrapper_cls,
        meta=found[0] if found else None,
        outer_extra_metas=outer_extra,
        inner_extra_metas=inner_extra,
    )


def has_extraction_annotations(signature: Any) -> bool:
    """Return True when any top-level output field uses ``Extracted[T]`` or ``ExtractionField``."""
    for name, field_info in signature.output_fields.items():
        inspected = _inspect_field(name, field_info)
        if inspected.wrapper_cls is not None or inspected.meta is not None:
            return True
    return False


def _annotation_contains_extracted(tp: Any) -> bool:
    if _is_extracted_type(tp):
        return True
    origin = get_origin(tp)
    return origin is not None and any(_annotation_contains_extracted(arg) for arg in get_args(tp))


def has_nested_extraction_annotations(signature: Any) -> list[str]:
    """Return output field names that embed ``Extracted[T]`` inside another container/model."""
    nested: list[str] = []
    for name, field_info in signature.output_fields.items():
        inspected = _inspect_field(name, field_info)
        if inspected.wrapper_cls is None and _annotation_contains_extracted(inspected.base_type):
            nested.append(name)
    return nested


def validate_extraction_fields(signature: Any, fields: dict[str, Any] | None) -> dict[str, dict[str, float]]:
    """Validate ``Predict.fields`` calibration overrides for extraction signatures.

    Accepts ``{output_name: {"null_threshold": float_in_0_1}}`` for any output field
    declared on ``signature``.
    """
    if not fields:
        return {}
    if not isinstance(fields, dict):
        raise ValueError("Extraction `fields` must be a mapping of output names to configuration.")
    unknown_outputs = sorted(set(fields) - set(signature.output_fields))
    if unknown_outputs:
        raise ValueError(f"Extraction `fields` refers to unknown outputs: {unknown_outputs}.")
    normalized: dict[str, dict[str, float]] = {}
    for name, cfg in fields.items():
        if not isinstance(cfg, dict):
            raise ValueError(f"Extraction configuration for {name!r} must be a mapping.")
        extra = sorted(set(cfg) - {"null_threshold"})
        if extra:
            raise ValueError(
                f"Unsupported extraction calibration keys for {name!r}: {extra}. Only 'null_threshold' is supported."
            )
        if "null_threshold" in cfg:
            thr = cfg["null_threshold"]
            if not is_unit_probability(thr):
                raise ValueError(f"null_threshold for {name!r} must be a finite number in [0, 1].")
            normalized[name] = {"null_threshold": float(thr)}
    return normalized


def _field_description(name: str, field_info: Any) -> str:
    extra = field_info.json_schema_extra
    if isinstance(extra, dict):
        desc = extra.get("desc", "")
        if isinstance(desc, str):
            stripped = str(desc).strip()
            if stripped and stripped != f"${{{name}}}":
                return stripped
    return ""


def _forbid_opts(field_name: str, type_label: str, meta: ExtractionField | None, *, allow_unit: bool) -> None:
    if meta is None:
        return
    if meta.decimals is not None:
        raise ValueError(f"Output field {field_name!r} ({type_label}) does not support decimals.")
    if not allow_unit and meta.unit is not None:
        raise ValueError(f"Output field {field_name!r} ({type_label}) does not support unit={meta.unit!r}.")


def _apply_number_opts(
    field_name: str,
    num_type: type,
    meta: ExtractionField | None,
    wire_spec: dict[str, Any],
) -> None:
    if num_type is int:
        if meta and meta.decimals is not None:
            raise ValueError(f"Output field {field_name!r} (int) cannot set decimals; use float.")
        wire_spec["integer"] = True
    elif meta and meta.decimals is not None:
        wire_spec["decimals"] = meta.decimals
    if meta and meta.unit is not None:
        wire_spec["unit"] = meta.unit


def _resolve_field(
    name: str,
    field_info: Any,
    *,
    inspected: _InspectedField | None = None,
    null_threshold: float | None = None,
) -> _FieldSpec:
    inspected = inspected or _inspect_field(name, field_info)
    base = inspected.base_type
    meta = inspected.meta
    origin = get_origin(base)
    item_type: Any | None = None
    duration_unit: str | None = None
    wire_spec: dict[str, Any] = {}

    if base is bool:
        raise ValueError(
            f"Output field {name!r} is bool. Typed extraction APIs do not support boolean fields; "
            "use a Decisions model (Noul/Choice/Score) or a generative LM."
        )

    item_metas: tuple[Any, ...] = ()
    if base in _SIMPLE_SCALARS:
        wire_spec["type"] = _SIMPLE_SCALARS[base]
        _forbid_opts(name, base.__name__, meta, allow_unit=False)
    elif base in (int, float):
        wire_spec["type"] = "number"
        _apply_number_opts(name, base, meta, wire_spec)
    elif base is datetime.timedelta:
        wire_spec["type"] = "duration"
        _forbid_opts(name, "timedelta", meta, allow_unit=True)
        duration_unit = meta.unit if meta and meta.unit is not None else "seconds"
        if duration_unit not in _DURATION_SECONDS:
            raise ValueError(
                f"Output field {name!r} duration unit {duration_unit!r} is unsupported; "
                f"expected one of {sorted(_DURATION_SECONDS)}."
            )
        wire_spec["unit"] = duration_unit
    elif origin is list or base is list:
        args = get_args(base)
        if len(args) != 1:
            raise ValueError(
                f"Output field {name!r} bare list requires an item type "
                "(list[str], list[int], list[float], list[date])."
            )
        item_type, item_nullable, raw_item_metas = _unwrap_layer(args[0])
        item_metas = tuple(m for m in raw_item_metas if not isinstance(m, ExtractionField))
        if item_nullable:
            raise ValueError(f"Output field {name!r} does not support nullable list items.")
        if item_type is bool:
            raise ValueError(f"Output field {name!r} list[bool] is not supported by extraction APIs.")
        if item_type in _SIMPLE_LIST_ITEMS:
            wire_spec.update({"type": "list", "items": _SIMPLE_LIST_ITEMS[item_type]})
            _forbid_opts(name, f"list[{item_type.__name__}]", meta, allow_unit=False)
        elif item_type in (int, float):
            wire_spec.update({"type": "list", "items": "number"})
            _apply_number_opts(name, item_type, meta, wire_spec)
        else:
            raise ValueError(
                f"Output field {name!r} list[{item_type!r}] is unsupported; "
                "supported list items are str, int, float, and datetime.date."
            )
        base = list
    else:
        raise ValueError(
            f"Unsupported extraction output type for {name!r}: {base!r}. "
            "Supported types: str, int, float, date, time, datetime, timedelta, "
            "list[str | int | float | date], Optional[...], and Extracted[...]."
        )

    instructions = _field_description(name, field_info)
    if instructions:
        wire_spec["instructions"] = instructions

    core_type = types.GenericAlias(list, (_annotate(item_type, item_metas),)) if base is list and item_type else base
    plain_core = types.GenericAlias(list, (item_type,)) if base is list and item_type else base
    all_extra = inspected.inner_extra_metas + inspected.outer_extra_metas
    if inspected.wrapper_cls is None:
        validator = TypeAdapter(_annotate(core_type, all_extra)) if (all_extra or item_metas) else None
    else:
        # wrapper_cls(value=...) already validates inner_extra_metas and list item constraints once;
        # only validate constraints attached outside Extracted[...] here so validators never run twice.
        validator = (
            TypeAdapter(_annotate(plain_core, inspected.outer_extra_metas)) if inspected.outer_extra_metas else None
        )

    return _FieldSpec(
        name=name,
        base_type=base,
        item_type=item_type,
        nullable=inspected.nullable,
        outer_nullable=inspected.outer_nullable,
        wrapper_cls=inspected.wrapper_cls,
        meta=meta,
        wire_spec=wire_spec,
        null_threshold=null_threshold,
        duration_unit=duration_unit,
        validator=validator,
    )


def _format_value(value: Any) -> str:
    from dspy.adapters.utils import serialize_for_json

    if isinstance(value, str):
        return value
    if isinstance(value, Type):
        return str(value.serialize_model())
    return json.dumps(serialize_for_json(value), ensure_ascii=False)


def _unwrap_demo_value(value: Any, spec: _FieldSpec | None) -> Any:
    """Unwrap Extracted instances and save()/load()-serialized {'value': ...} dicts."""
    if isinstance(value, Extracted):
        return value.value
    if spec is not None and spec.wrapper_cls is not None and isinstance(value, dict) and "value" in value:
        return value["value"]
    return value


def _build_user_message(
    signature: Any,
    demos: list[dict[str, Any]],
    inputs: dict[str, Any],
    fields: dict[str, _FieldSpec],
) -> tuple[Message, tuple[int, int] | None]:
    """Encode signature inputs (plus optional instructions/demos) into one user Message.

    Also returns the ``(start, end)`` slice of a single string input inside the assembled
    text message so provider character spans can be remapped to the caller's original string.
    """
    from dspy.adapters.utils import serialize_for_json

    input_keys = list(signature.input_fields.keys())
    default_instructions = (
        f"Given the fields {', '.join(f'`{k}`' for k in input_keys)}, "
        f"produce the fields {', '.join(f'`{k}`' for k in signature.output_fields)}."
    )
    custom_instructions = (signature.instructions or "").strip()
    if custom_instructions == default_instructions:
        custom_instructions = ""

    # Single-input fast path: preserve exact string verbatim (caller span indices stay exact)
    # and send standalone media (Image/File) as a bare asset part (supports file-only PDF mode).
    if len(input_keys) == 1 and input_keys[0] in inputs and not custom_instructions and not demos:
        only_val = inputs[input_keys[0]]
        if isinstance(only_val, str):
            return Message.user(only_val), (0, len(only_val))
        if isinstance(only_val, Type) and not isinstance(only_val, Extracted):
            formatted = only_val.format()
            if (
                isinstance(formatted, list)
                and formatted
                and all(isinstance(p, (TextPart, ImagePart, DocumentPart)) for p in formatted)
            ):
                return Message.user(tuple(formatted)), None
            if isinstance(formatted, str):
                return Message.user(formatted), None

    sections: list[str] = []
    if custom_instructions:
        sections.append(f"Instructions: {custom_instructions}")
    if demos:
        demo_lines = ["Examples:"]
        for demo in demos:
            in_obj = {k: serialize_for_json(_unwrap_demo_value(demo[k], None)) for k in input_keys if k in demo}
            out_obj = {
                k: serialize_for_json(_unwrap_demo_value(demo[k], fields.get(k)))
                for k in signature.output_fields
                if k in demo
            }
            demo_lines.append(
                f"- Input: {json.dumps(in_obj, ensure_ascii=False)} "
                f"-> Output: {json.dumps(out_obj, ensure_ascii=False)}"
            )
        sections.append("\n".join(demo_lines))

    span_window: tuple[int, int] | None = None
    if len(input_keys) == 1 and input_keys[0] in inputs and isinstance(inputs[input_keys[0]], str):
        only_key = input_keys[0]
        only_text = inputs[only_key]
        prefix = ("\n\n".join(sections) + "\n\n" if sections else "") + f"{only_key}: "
        raw_text = prefix + only_text
        parts = tuple(parts_from_text(raw_text))
        if all(isinstance(p, TextPart) for p in parts):
            span_window = (len(prefix), len(prefix) + len(only_text))
        return Message(role="user", parts=parts), span_window

    for key in input_keys:
        if key in inputs:
            sections.append(f"{key}: {_format_value(inputs[key])}")

    raw_text = "\n\n".join(sections)
    parts = tuple(parts_from_text(raw_text))
    return Message(role="user", parts=parts), None


def _normalize_reference_date(ref_date: Any) -> str:
    if isinstance(ref_date, datetime.date) and not isinstance(ref_date, datetime.datetime):
        return ref_date.isoformat()
    if isinstance(ref_date, str):
        try:
            return datetime.date.fromisoformat(ref_date).isoformat()
        except ValueError as exc:
            raise ValueError(f"reference_date must be an ISO YYYY-MM-DD date string, got {ref_date!r}.") from exc
    raise ValueError("reference_date must be a YYYY-MM-DD string or datetime.date.")


def _collect_options(
    lm: Any,
    lm_kwargs: dict[str, Any],
) -> tuple[dict[str, Any], str | None, dict[str, Any]]:
    """Split LM defaults + call overrides into (extension_options, user_id, call_options)."""
    merged: dict[str, Any] = {
        key: val
        for key, val in (getattr(lm, "kwargs", None) or {}).items()
        if key not in _DSPY_EXECUTION_KEYS and val is not None
    }
    call_options: dict[str, Any] = {}
    for key, val in (lm_kwargs or {}).items():
        if key in _DSPY_EXECUTION_KEYS:
            call_options[key] = val
        elif val is None:
            merged.pop(key, None)
        else:
            merged[key] = val

    unsupported = sorted(set(merged) - _EXTRACTION_CALL_OPTIONS)
    if unsupported:
        raise ValueError(
            f"Unsupported extraction settings: {unsupported}. "
            f"Accepted extraction options: {sorted(_EXTRACTION_CALL_OPTIONS)}."
        )

    extensions: dict[str, Any] = {
        key: _normalize_reference_date(merged[key]) if key == "reference_date" else merged[key]
        for key in _EXTRACTION_EXTENSION_OPTIONS
        if key in merged
    }
    user_id: str | None = None
    if "user" in merged:
        if not isinstance(merged["user"], str) or not merged["user"]:
            raise ValueError("user must be a non-empty string.")
        user_id = merged["user"]

    return extensions, user_id, call_options


def _normalize_iso_z(raw: str) -> str:
    return raw[:-1] + "+00:00" if raw.endswith(("Z", "z")) else raw


def _parse_scalar(raw: Any, target_type: Any, duration_unit: str | None = None) -> Any:
    if target_type is str:
        if not isinstance(raw, str):
            raise ValueError(f"Expected str, got {type(raw).__name__}.")
        return raw
    if target_type is int:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"Expected int, got {type(raw).__name__}.")
        if isinstance(raw, float):
            if not math.isfinite(raw) or not raw.is_integer():
                raise ValueError(f"Expected whole integer, got {raw!r}.")
            return int(raw)
        return raw
    if target_type is float:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
            raise ValueError(f"Expected finite float, got {raw!r}.")
        return float(raw)
    if target_type is datetime.date:
        if not isinstance(raw, str):
            raise ValueError(f"Expected ISO date string, got {type(raw).__name__}.")
        return datetime.date.fromisoformat(raw)
    if target_type is datetime.time:
        if not isinstance(raw, str):
            raise ValueError(f"Expected ISO time string, got {type(raw).__name__}.")
        return datetime.time.fromisoformat(_normalize_iso_z(raw))
    if target_type is datetime.datetime:
        if not isinstance(raw, str):
            raise ValueError(f"Expected ISO datetime string, got {type(raw).__name__}.")
        return datetime.datetime.fromisoformat(_normalize_iso_z(raw))
    if target_type is datetime.timedelta:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
            raise ValueError(f"Expected numeric duration, got {raw!r}.")
        return datetime.timedelta(seconds=float(raw) * _DURATION_SECONDS[duration_unit or "seconds"])
    raise ValueError(f"Unsupported scalar type: {target_type!r}.")


def _parse_field_value(raw_value: Any, spec: _FieldSpec) -> Any:
    if spec.base_type is list and spec.item_type is not None:
        if not isinstance(raw_value, list):
            raise ValueError(f"Expected list, got {type(raw_value).__name__}.")
        return [_parse_scalar(item, spec.item_type) for item in raw_value]
    return _parse_scalar(raw_value, spec.base_type, duration_unit=spec.duration_unit)


def _to_span(raw: Any) -> tuple[int, int] | None:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        start, end = raw[0], raw[1]
        if (
            not isinstance(start, bool)
            and not isinstance(end, bool)
            and isinstance(start, int)
            and isinstance(end, int)
            and 0 <= start <= end
        ):
            return (start, end)
    raise ValueError(f"Invalid extraction span: {raw!r}.")


def _remap_span(
    span: tuple[int, int] | None,
    span_window: tuple[int, int] | None,
) -> tuple[int, int] | None:
    if span is None or span_window is None:
        return span
    start, end = span
    win_start, win_end = span_window
    if win_start <= start and end <= win_end:
        return (start - win_start, end - win_start)
    return None


def _build_extracted(
    spec: _FieldSpec,
    value: Any,
    answer: dict[str, Any],
    span_window: tuple[int, int] | None = None,
) -> Any:
    if spec.wrapper_cls is None:
        return value
    raw_spans = answer.get("spans")
    spans = None
    if raw_spans is not None:
        if not isinstance(raw_spans, list):
            raise ValueError(f"Invalid spans list: {raw_spans!r}.")
        spans = [_remap_span(_to_span(s), span_window) for s in raw_spans]

    raw_guess = answer.get("guess")
    parsed_guess = None
    if raw_guess is not None:
        try:
            parsed_guess = _parse_field_value(raw_guess, spec)
            if spec.validator is not None:
                parsed_guess = spec.validator.validate_python(parsed_guess)
        except (ValueError, OverflowError, ValidationError):
            parsed_guess = raw_guess

    return spec.wrapper_cls(
        value=value,
        span=_remap_span(_to_span(answer.get("span")), span_window),
        spans=spans,
        p_null=answer.get("p_null"),
        confidence=answer.get("confidence"),
        confidences=answer.get("confidences"),
        guess=parsed_guess,
        unit=answer.get("unit"),
    )


def _generative_type_for(spec: _FieldSpec) -> Any:
    # Keep rewritten types unannotated so constraints/validators run once in _decode_generative.
    base = types.GenericAlias(list, (spec.item_type,)) if spec.base_type is list and spec.item_type else spec.base_type
    return base | None if spec.nullable else base


def _generative_desc(field_info: Any, spec: _FieldSpec) -> str:
    base_desc = _field_description(spec.name, field_info)
    hints: list[str] = []
    if spec.base_type is datetime.timedelta:
        # Pydantic validates datetime.timedelta as ISO-8601 durations (or numeric seconds);
        # never emit a bare "unit: days" prompt hint that causes LLMs to output bare numbers.
        hints.append("format: ISO-8601 duration (for example P30D or PT2H)")
    elif spec.meta is not None:
        if spec.meta.unit:
            hints.append(f"unit: {spec.meta.unit}")
        if spec.meta.decimals is not None:
            hints.append(f"decimals: {spec.meta.decimals}")
    if not hints:
        return base_desc
    suffix = "Extraction constraints: " + "; ".join(hints) + "."
    return f"{base_desc} {suffix}".strip() if base_desc else suffix


def _type_hint_label(spec: _FieldSpec) -> str:
    if spec.base_type is list and spec.item_type is not None:
        return f"list[{spec.item_type.__name__}]"
    return str(getattr(spec.base_type, "__name__", spec.base_type))


class ExtractionAdapter:
    """Translate typed extraction signatures for native extraction LMs or generative LMs.

    - ``native=True``: builds one ``dspy.lm15.Request`` with ``config.extensions["fields"]``
      and decodes the provider's extraction payload in ``provider_data`` into typed Python
      values (or ``Extracted[T]`` instances), applying ``Predict.fields`` ``null_threshold``
      locally and recording per-field evidence via ``record_evidence()``.
    - ``native=False``: rewrites ``Extracted[T]`` outputs into plain underlying types ``T``
      for the user's configured generative adapter (XMLAdapter / ChatAdapter / JSONAdapter),
      then wraps parsed values back into ``Extracted(value=...)`` with metadata set to ``None``.
    """

    def __init__(
        self,
        adapter: Any,
        signature: Any,
        *,
        native: bool,
        field_overrides: dict[str, Any] | None = None,
    ):
        """Initialize the extraction adapter.

        Args:
            adapter: The fallback generative adapter used when ``native=False``.
            signature: The DSPy signature whose output fields are extracted.
            native: True when routing to a native extraction LM, False for generative LMs.
            field_overrides: Optional ``Predict.fields`` mapping of per-field ``null_threshold`` values.
        """
        self.adapter = adapter
        self.signature = signature
        self.native = native
        self.field_overrides = validate_extraction_fields(signature, field_overrides)
        self.fields = self._resolve_signature(signature, overrides=self.field_overrides)

    def _resolve_signature(
        self,
        signature: Any,
        *,
        overrides: dict[str, dict[str, float]] | None = None,
    ) -> dict[str, _FieldSpec]:
        resolved_overrides = (
            overrides
            if overrides is not None
            else (validate_extraction_fields(signature, self.field_overrides) if self.field_overrides else {})
        )
        resolved: dict[str, _FieldSpec] = {}
        for name, field_info in signature.output_fields.items():
            thr = resolved_overrides.get(name, {}).get("null_threshold")
            inspected = _inspect_field(name, field_info)
            if self.native or inspected.wrapper_cls is not None or inspected.meta is not None:
                resolved[name] = _resolve_field(name, field_info, inspected=inspected, null_threshold=thr)
        if self.native and not resolved:
            raise ValueError("Extraction signature must declare at least one output field.")
        return resolved

    def _prepare_native(
        self,
        lm: Any,
        signature: Any,
        demos: list[dict[str, Any]],
        inputs: dict[str, Any],
        lm_kwargs: dict[str, Any],
        fields: dict[str, _FieldSpec],
    ) -> tuple[Request, tuple[int, int] | None, dict[str, Any]]:
        if settings.send_stream is not None:
            raise NotImplementedError("Streaming native extraction is not supported.")
        extension_options, user_id, call_options = _collect_options(lm, lm_kwargs)
        extensions: dict[str, Any] = {
            "fields": {name: dict(spec.wire_spec) for name, spec in fields.items()},
            **extension_options,
        }
        message, span_window = _build_user_message(signature, demos, inputs, fields)
        request = Request(
            model=lm.model,
            messages=(message,),
            config=Config(extensions=extensions, user_id=user_id),
        )
        return request, span_window, call_options

    def _prepare_generative(
        self,
        signature: Any,
        demos: list[dict[str, Any]],
        inputs: dict[str, Any],
        lm_kwargs: dict[str, Any],
        fields: dict[str, _FieldSpec],
    ) -> dict[str, Any]:
        rewritten = signature
        for name, spec in fields.items():
            orig_field = signature.output_fields[name]
            desc = _generative_desc(orig_field, spec)
            extra = dict(orig_field.json_schema_extra or {})
            if desc:
                extra["desc"] = desc
            rewritten = rewritten.with_updated_fields(name, type_=_generative_type_for(spec), **extra)

        clean_demos = [{k: _unwrap_demo_value(v, fields.get(k)) for k, v in demo.items()} for demo in demos]
        return {"lm_kwargs": lm_kwargs, "signature": rewritten, "demos": clean_demos, "inputs": inputs}

    def _decode_native(
        self,
        response: Any,
        signature: Any,
        fields: dict[str, _FieldSpec],
        span_window: tuple[int, int] | None = None,
    ) -> list[dict[str, Any]]:
        def fail(message: str, raw: Any) -> AdapterParseError:
            return AdapterParseError(
                adapter_name="ExtractionAdapter",
                signature=signature,
                lm_response=json.dumps(raw),
                message=message,
            )

        envelope = extraction_envelope(response)
        payload = envelope[0] if envelope is not None else None
        if not isinstance(payload, dict) or not isinstance(payload.get("answers"), dict):
            raise fail(
                "Extraction provider response is missing extraction answers in provider_data.",
                response.provider_data or {},
            )
        answers = payload["answers"]
        truncated = payload.get("truncated")
        if truncated is True:
            logger.warning(
                "Extraction response from %s was truncated (truncated=true); fields later in the document may be null.",
                getattr(response, "model", "unknown"),
            )

        outputs: dict[str, Any] = {}
        for name, spec in fields.items():
            if name not in answers:
                raise fail(f"Extraction response is missing requested field {name!r}.", payload)
            answer = answers[name]
            if not isinstance(answer, dict):
                raise fail(f"Extraction answer for field {name!r} must be a JSON object.", payload)
            raw_value = answer.get("value")

            if spec.null_threshold is not None:
                p_null = answer.get("p_null")
                if not is_unit_probability(p_null):
                    raise fail(
                        f"Field {name!r} sets null_threshold={spec.null_threshold}, "
                        f"but provider returned invalid or absent p_null={p_null!r}.",
                        payload,
                    )
                if float(p_null) > spec.null_threshold:
                    raw_value = None
                elif raw_value is None and answer.get("guess") is not None:
                    raw_value = answer["guess"]

            try:
                if raw_value is None:
                    if not spec.nullable:
                        label = _type_hint_label(spec)
                        raise fail(
                            f"Extraction model returned null for non-nullable field {name!r}; "
                            f"annotate it as `{label} | None` (or `Extracted[{label} | None]`) "
                            "to allow missing values.",
                            payload,
                        )
                    outputs[name] = (
                        None if spec.outer_nullable else _build_extracted(spec, None, answer, span_window=span_window)
                    )
                    continue

                parsed = _parse_field_value(raw_value, spec)
                if spec.wrapper_cls is None:
                    if spec.validator is not None:
                        parsed = spec.validator.validate_python(parsed)
                    outputs[name] = parsed
                else:
                    extracted = _build_extracted(spec, parsed, answer, span_window=span_window)
                    if spec.validator is not None:
                        validated = spec.validator.validate_python(extracted.value)
                        if validated != extracted.value or type(validated) is not type(extracted.value):
                            extracted = extracted.model_copy(update={"value": validated})
                    outputs[name] = extracted
            except AdapterParseError:
                raise
            except (ValueError, OverflowError, ValidationError) as exc:
                raise fail(f"Failed to parse extraction field {name!r}: {exc}", payload) from exc

        recorder = settings.get("_decision_evidence")
        if recorder is not None:
            log, lock = recorder
            caller = (settings.caller_modules or [None])[-1]
            with lock:
                log.extend((caller, name, copy.deepcopy(answers[name])) for name in fields)
        return [outputs]

    def _decode_generative(
        self,
        completions: list[dict[str, Any]],
        signature: Any,
        fields: dict[str, _FieldSpec],
    ) -> list[dict[str, Any]]:
        decoded: list[dict[str, Any]] = []
        for comp in completions:
            # Populate extraction fields only after validation so parse-failure traces
            # do not award format credit for rejected or unchecked extraction outputs.
            row = {k: v for k, v in comp.items() if k not in fields}
            for name, spec in fields.items():
                if name not in comp:
                    continue
                val = comp[name]
                try:
                    if spec.wrapper_cls is None:
                        if val is not None and spec.validator is not None:
                            val = spec.validator.validate_python(val)
                        row[name] = val
                        continue
                    if val is None and spec.outer_nullable:
                        row[name] = None
                        continue
                    extracted = spec.wrapper_cls(value=val)
                    if extracted.value is not None and spec.validator is not None:
                        validated = spec.validator.validate_python(extracted.value)
                        if validated != extracted.value or type(validated) is not type(extracted.value):
                            extracted = extracted.model_copy(update={"value": validated})
                    row[name] = extracted
                except ValidationError as exc:
                    raise AdapterParseError(
                        adapter_name="ExtractionAdapter",
                        signature=signature,
                        lm_response=json.dumps(comp, default=str),
                        message=f"Failed to validate extraction field {name!r}: {exc}",
                        parsed_result=cast(Any, row),
                    ) from exc
            decoded.append(row)
        return decoded

    def _restore_parse_error(
        self,
        exc: AdapterParseError,
        signature: Any,
        fields: dict[str, _FieldSpec],
    ) -> AdapterParseError:
        parsed: Any = exc.parsed_result
        if isinstance(parsed, dict):
            wrapped = dict(parsed)
            for name, spec in fields.items():
                if name not in wrapped or spec.wrapper_cls is None:
                    continue
                val = wrapped[name]
                if isinstance(val, Extracted):
                    continue
                try:
                    wrapped[name] = None if (val is None and spec.outer_nullable) else spec.wrapper_cls(value=val)
                except (TypeError, ValueError, ValidationError):
                    pass
            parsed = wrapped
        return AdapterParseError(
            adapter_name=exc.adapter_name,
            signature=signature,
            lm_response=exc.lm_response,
            message=exc.message,
            parsed_result=cast(Any, parsed),
        )

    def _can_fallback_to_json(self, *, is_async: bool) -> bool:
        from dspy.adapters.chat_adapter import ChatAdapter
        from dspy.adapters.json_adapter import JSONAdapter

        if not isinstance(self.adapter, ChatAdapter) or isinstance(self.adapter, JSONAdapter):
            return False
        if not self.adapter.use_json_adapter_fallback:
            return False
        method = "acall" if is_async else "__call__"
        return getattr(type(self.adapter), method) is getattr(ChatAdapter, method)

    def __call__(
        self,
        lm: Any,
        lm_kwargs: dict[str, Any],
        signature: Any,
        demos: list[dict[str, Any]],
        inputs: dict[str, Any],
    ) -> list[dict[str, Any]]:
        fields = self._resolve_signature(signature) if signature is not self.signature else self.fields
        if self.native:
            request, span_window, call_options = self._prepare_native(lm, signature, demos, inputs, lm_kwargs, fields)
            response = lm(request, **call_options)
            return self._decode_native(response, signature, fields, span_window=span_window)
        prepared = self._prepare_generative(signature, demos, inputs, lm_kwargs, fields)
        if not self._can_fallback_to_json(is_async=False):
            try:
                completions = self.adapter(lm, **prepared)
            except AdapterParseError as exc:
                raise self._restore_parse_error(exc, signature, fields) from exc
            return self._decode_generative(completions, signature, fields)

        from dspy.adapters.base import Adapter
        from dspy.clients.call_context import adapter_fallback_scope

        fallback_kwargs = dict(prepared["lm_kwargs"])
        with adapter_fallback_scope() as progress:
            try:
                try:
                    completions = Adapter.__call__(self.adapter, lm, **prepared)
                except AdapterParseError as exc:
                    raise self._restore_parse_error(exc, signature, fields) from exc
                return self._decode_generative(completions, signature, fields)
            except AdapterParseError:
                if progress.emitted:
                    raise
                fallback_prepared = {**prepared, "lm_kwargs": fallback_kwargs}
                try:
                    completions = self.adapter._make_json_adapter_fallback()(lm, **fallback_prepared)
                except AdapterParseError as fallback_exc:
                    raise self._restore_parse_error(fallback_exc, signature, fields) from fallback_exc
                return self._decode_generative(completions, signature, fields)

    async def acall(
        self,
        lm: Any,
        lm_kwargs: dict[str, Any],
        signature: Any,
        demos: list[dict[str, Any]],
        inputs: dict[str, Any],
    ) -> list[dict[str, Any]]:
        fields = self._resolve_signature(signature) if signature is not self.signature else self.fields
        if self.native:
            request, span_window, call_options = self._prepare_native(lm, signature, demos, inputs, lm_kwargs, fields)
            response = await lm.acall(request, **call_options)
            return self._decode_native(response, signature, fields, span_window=span_window)
        prepared = self._prepare_generative(signature, demos, inputs, lm_kwargs, fields)
        if not self._can_fallback_to_json(is_async=True):
            try:
                completions = await self.adapter.acall(lm, **prepared)
            except AdapterParseError as exc:
                raise self._restore_parse_error(exc, signature, fields) from exc
            return self._decode_generative(completions, signature, fields)

        from dspy.adapters.base import Adapter
        from dspy.clients.call_context import adapter_fallback_scope

        fallback_kwargs = dict(prepared["lm_kwargs"])
        with adapter_fallback_scope() as progress:
            try:
                try:
                    completions = await Adapter.acall(self.adapter, lm, **prepared)
                except AdapterParseError as exc:
                    raise self._restore_parse_error(exc, signature, fields) from exc
                return self._decode_generative(completions, signature, fields)
            except AdapterParseError:
                if progress.emitted:
                    raise
                fallback_prepared = {**prepared, "lm_kwargs": fallback_kwargs}
                try:
                    completions = await self.adapter._make_json_adapter_fallback().acall(lm, **fallback_prepared)
                except AdapterParseError as fallback_exc:
                    raise self._restore_parse_error(fallback_exc, signature, fields) from fallback_exc
                return self._decode_generative(completions, signature, fields)
