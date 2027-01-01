import json
import logging
from typing import Any, get_origin

import json_repair
import pydantic
import regex
from pydantic.fields import FieldInfo

from dspy.adapters.chat_adapter import ChatAdapter, FieldInfoWithName, _has_output_fields, _StreamBoundary, _type_info
from dspy.adapters.types.reasoning import Reasoning
from dspy.adapters.utils import (
    _complete_fields,
    format_tool_calls,
    is_tool_calls_annotation,
    parse_value,
    serialize_for_json,
    translate_field_type,
)
from dspy.clients.base_lm import BaseLM
from dspy.signatures.signature import Signature, SignatureMeta
from dspy.utils.callback import BaseCallback
from dspy.utils.exceptions import AdapterParseError

logger = logging.getLogger(__name__)


def _has_open_ended_mapping(signature: SignatureMeta) -> bool:
    """
    Check whether any output field in the signature has an open-ended mapping type,
    such as dict[str, Any]. Structured Outputs require explicit properties, so such fields
    are incompatible.
    """
    for field in signature.output_fields.values():
        annotation = field.annotation
        if get_origin(annotation) is dict:
            return True
    return False


def _supports_json_object_response_format(lm: BaseLM, lm_kwargs: dict[str, Any]) -> bool:
    """Whether `lm` accepts `{"type": "json_object"}` when `response_format` is supported.

    Native Anthropic Messages and Typesafe routes advertise `response_format` for
    `json_schema` only and reject `json_object` before sending the request.
    """
    if not isinstance(getattr(lm, "engine", None), str):
        return True
    from dspy._vendor.lm15.registry import lookup
    from dspy.clients.backend_selection import select_backend
    from dspy.lm15 import UnknownModelError, UnsupportedFeatureError, _binding_for

    try:
        selection = select_backend(lm, lm_kwargs)
    except (UnknownModelError, UnsupportedFeatureError):
        return True
    route = selection.resolution
    if route is None or (not selection.native and not route.declared):
        return True
    binding = _binding_for(getattr(lm, "_providers", ()), route.provider) if route.declared else None
    definition = binding.definition if binding is not None else lookup(route.provider)
    return definition is None or definition.dialect not in {"anthropic", "typesafe"}


class JSONAdapter(ChatAdapter):
    def __init__(
        self,
        callbacks: list[BaseCallback] | None = None,
        use_native_function_calling: bool = True,
        parallel_tool_calls: bool | None = None,
    ):
        # JSONAdapter uses native function calling by default.
        super().__init__(
            callbacks=callbacks,
            use_native_function_calling=use_native_function_calling,
            parallel_tool_calls=parallel_tool_calls,
        )

    @staticmethod
    def _stream_boundary(field_name: str) -> _StreamBoundary:
        return _StreamBoundary(f'"{field_name}":', None, ('"', '",', '" ', '"}'), "}")

    def _prepare_response_format(self, lm, lm_kwargs, signature):
        """Choose a format before execution; schema fallback never encloses an LM call."""
        if "response_format" not in lm.supported_params:
            return
        has_tool_calls = any(is_tool_calls_annotation(field.annotation) for field in signature.output_fields.values())
        if _has_open_ended_mapping(signature) or has_tool_calls or not lm.supports_response_schema:
            if _supports_json_object_response_format(lm, lm_kwargs):
                lm_kwargs["response_format"] = {"type": "json_object"}
            return
        try:
            format_ = _get_structured_outputs_response_format(signature, self.use_native_function_calling)
        except (ValueError, pydantic.PydanticInvalidForJsonSchema, pydantic.PydanticSchemaGenerationError):
            logger.warning("Failed to build structured output schema; using JSON mode before execution.")
            if not _supports_json_object_response_format(lm, lm_kwargs):
                return
            format_ = {"type": "json_object"}
        lm_kwargs["response_format"] = format_

    def _call_preprocess(
        self,
        lm: BaseLM,
        lm_kwargs: dict[str, Any],
        signature: type[Signature],
        inputs: dict[str, Any],
    ) -> type[Signature]:
        tool_call_field = self._get_tool_call_output_field_name(signature)
        signature = super()._call_preprocess(lm, lm_kwargs, signature, inputs)
        if tool_call_field and tool_call_field not in signature.output_fields:
            lm_kwargs["response_format"] = None
        else:
            self._prepare_response_format(lm, lm_kwargs, signature)
        return signature

    def format_field_structure(self, signature: type[Signature]) -> str:
        parts = []
        parts.append("All interactions will be structured in the following way, with the appropriate values filled in.")

        def format_signature_fields_for_instructions(fields: dict[str, FieldInfo], role: str):
            return self.format_field_with_value(
                fields_with_values={
                    FieldInfoWithName(name=field_name, info=field_info): translate_field_type(field_name, field_info)
                    for field_name, field_info in fields.items()
                },
                role=role,
            )

        parts.append("Inputs will have the following structure:")
        parts.append(format_signature_fields_for_instructions(signature.input_fields, role="user"))
        parts.append("Outputs will be a JSON object with the following fields.")
        parts.append(format_signature_fields_for_instructions(signature.output_fields, role="assistant"))
        return "\n\n".join(parts).strip()

    def user_message_output_requirements(self, signature: type[Signature]) -> str:
        message = "Respond with a JSON object in the following order of fields: "
        message += ", then ".join(f"`{f}`{_type_info(v)}" for f, v in signature.output_fields.items())
        message += "."
        return message

    def format_assistant_message_content(
        self,
        signature: type[Signature],
        outputs: dict[str, Any],
        missing_field_message=None,
    ) -> str:
        fields = {FieldInfoWithName(k, v): outputs.get(k, missing_field_message) for k, v in signature.output_fields.items()}
        return self.format_field_with_value(fields, role="assistant")

    def parse(self, signature: type[Signature], completion: str) -> dict[str, Any]:
        fields = json_repair.loads(completion)

        if not isinstance(fields, dict):
            pattern = r"\{(?:[^{}]|(?R))*\}"
            match = regex.search(pattern, completion, regex.DOTALL)
            if match:
                completion = match.group(0)
                fields = json_repair.loads(completion)

        if not isinstance(fields, dict):
            raise AdapterParseError(
                adapter_name="JSONAdapter",
                signature=signature,
                lm_response=completion,
                message="LM response cannot be serialized to a JSON object.",
            )

        outputs = signature.output_fields
        fields = {k: v for k, v in fields.items() if k in outputs}
        for k, v in fields.items():
            try:
                fields[k] = parse_value(v, outputs[k].annotation)
            except ValueError as exc:
                raise AdapterParseError(
                    adapter_name=type(self).__name__, signature=signature, lm_response=completion,
                    message=f"Failed to parse field {k}: {exc}", parsed_result=fields,
                ) from exc

        fields = _complete_fields(outputs, fields)
        if fields.keys() != outputs.keys():
            raise AdapterParseError(
                adapter_name="JSONAdapter",
                signature=signature,
                lm_response=completion,
                parsed_result=fields,
            )

        return fields

    def format_field_with_value(self, fields_with_values: dict[FieldInfoWithName, Any], role: str | None = None) -> str:
        """Render user fields as chat sections and assistant fields as a JSON object.

        Args:
            fields_with_values: A dictionary mapping information about a field to its corresponding value.
            role: Defaults to "assistant" if any field is an output, otherwise "user".
        """
        if role is None:
            role = "assistant" if _has_output_fields(fields_with_values) else "user"
        if role == "user":
            return super().format_field_with_value(fields_with_values)
        values = {field.name: format_tool_calls(field.info, value) for field, value in fields_with_values.items()}
        return json.dumps(serialize_for_json(values), indent=2, ensure_ascii=False)

    def format_finetune_data(
        self, signature: type[Signature], demos: list[dict[str, Any]], inputs: dict[str, Any], outputs: dict[str, Any]
    ) -> dict[str, list[Any]]:
        # TODO: implement format_finetune_data method in JSONAdapter
        raise NotImplementedError


def _get_structured_outputs_response_format(
    signature: SignatureMeta,
    use_native_function_calling: bool = True,
) -> type[pydantic.BaseModel]:
    """
    Builds a Pydantic model from a DSPy signature's output_fields and ensures the generated JSON schema
    is compatible with OpenAI Structured Outputs (all objects have a "required" key listing every property,
    and additionalProperties is always false).

    IMPORTANT: If any field's annotation is an open-ended mapping (e.g. dict[str, Any]), then a structured
    schema cannot be generated since all properties must be explicitly declared. In that case, an exception
    is raised so that the caller can fall back to using a plain "json_object" response_format.
    """
    # Although we've already performed an early check, we keep this here as a final guard.
    for name, field in signature.output_fields.items():
        annotation = field.annotation
        if get_origin(annotation) is dict:
            raise ValueError(
                f"Field '{name}' has an open-ended mapping type which is not supported by Structured Outputs."
            )

    fields = {}
    for name, field in signature.output_fields.items():
        # Reasoning is rendered and parsed as text, not a {content: ...} object.
        annotation = str if field.annotation is Reasoning else field.annotation
        if use_native_function_calling and is_tool_calls_annotation(annotation):
            # Skip ToolCalls field if native function calling is enabled.
            continue
        default = field.default if hasattr(field, "default") else ...
        fields[name] = (annotation, default)

    # Build the model with extra fields forbidden.
    pydantic_model = pydantic.create_model(
        "DSPyProgramOutputs",
        __config__=pydantic.ConfigDict(extra="forbid"),
        **fields,
    )

    # Generate the initial schema.
    schema = pydantic_model.model_json_schema()

    # Remove any DSPy-specific metadata.
    for prop in schema.get("properties", {}).values():
        prop.pop("json_schema_extra", None)

    def enforce_required(schema_part: dict):
        """
        Recursively ensure that:
            - for any object schema, a "required" key is added with all property names (or [] if no properties)
            - additionalProperties is set to False regardless of the previous value.
            - the same enforcement is run for nested arrays and definitions.
        """
        if schema_part.get("type") == "object":
            props = schema_part.get("properties")
            if props is not None:
                # For objects with explicitly declared properties:
                schema_part["required"] = list(props.keys())
                schema_part["additionalProperties"] = False
                for sub_schema in props.values():
                    if isinstance(sub_schema, dict):
                        enforce_required(sub_schema)
            else:
                # For objects with no properties (should not happen normally but a fallback).
                schema_part["properties"] = {}
                schema_part["required"] = []
                schema_part["additionalProperties"] = False
        if schema_part.get("type") == "array" and isinstance(schema_part.get("items"), dict):
            enforce_required(schema_part["items"])
        # Also enforce in any nested definitions / $defs.
        for key in ("$defs", "definitions"):
            if key in schema_part:
                for def_schema in schema_part[key].values():
                    enforce_required(def_schema)

    enforce_required(schema)

    # Override the model's JSON schema generation to return our precomputed schema.
    pydantic_model.model_json_schema = lambda *args, **kwargs: schema

    return pydantic_model
