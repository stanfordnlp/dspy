import re
import textwrap
from typing import Any, NamedTuple

from pydantic.fields import FieldInfo

from dspy.adapters.base import Adapter, prompt_to_openai_messages
from dspy.adapters.types.tool import ToolCalls
from dspy.adapters.utils import (
    _complete_fields,
    format_field_value,
    get_annotation_name,
    get_field_description_string,
    parse_value,
    translate_field_type,
)
from dspy.clients.base_lm import BaseLM
from dspy.clients.call_context import adapter_fallback_scope
from dspy.signatures.signature import Signature
from dspy.utils.callback import BaseCallback
from dspy.utils.exceptions import AdapterParseError

field_header_pattern = re.compile(r"\[\[ ## (\w+) ##\s*\]\]")
line_ending_header_pattern = re.compile(field_header_pattern.pattern + r"\s*$")


class FieldInfoWithName(NamedTuple):
    name: str
    info: FieldInfo


def _type_info(field: FieldInfo) -> str:
    if field.annotation == ToolCalls:
        return ' (must be a JSON object like {"tool_calls": [{"name": "...", "args": {...}}]})'
    if field.annotation is str:
        return ""
    return f" (must be formatted as a valid Python {get_annotation_name(field.annotation)})"


def _has_output_fields(fields: dict[FieldInfoWithName, Any]) -> bool:
    return any((field.info.json_schema_extra or {}).get("__dspy_field_type") == "output" for field in fields)


class _StreamBoundary(NamedTuple):
    start_identifier: str
    end_identifier: re.Pattern[str] | None
    end_pattern_prefixes: tuple[str, ...]
    end_pattern_contains: str


class ChatAdapter(Adapter):
    """Formats and parses fields using `[[ ## field_name ## ]]` markers.

    The ChatAdapter formats DSPy signatures into a format compatible with most language models.
    It uses delimiter patterns like `[[ ## field_name ## ]]` to clearly separate input and output fields in
    the message content.

    Key features:
        - Structures inputs and outputs using field header markers for clear field delineation.
        - Provides automatic fallback to JSONAdapter if the chat format fails.
    """

    def __init__(
        self,
        callbacks: list[BaseCallback] | None = None,
        use_native_function_calling: bool = False,
        native_response_types: list[type[type]] | None = None,
        use_json_adapter_fallback: bool = True,
        parallel_tool_calls: bool | None = None,
    ):
        """
        Args:
            callbacks: List of callback functions to execute during adapter methods.
            use_native_function_calling: Whether to enable native function calling capabilities.
            native_response_types: List of output field types handled by native LM features.
            use_json_adapter_fallback: Whether to try JSONAdapter after an AdapterParseError.
                Only invalid model output can trigger this extra call, and never after visible stream output.
                Configuration errors, engine failures and programming bugs propagate. Defaults to True.
            parallel_tool_calls: Whether to request provider-side parallel tool-call generation when native function
                calling is active. If None, the adapter does not set the provider option.
        """
        super().__init__(
            callbacks=callbacks,
            use_native_function_calling=use_native_function_calling,
            parallel_tool_calls=parallel_tool_calls,
            native_response_types=native_response_types,
        )
        self.use_json_adapter_fallback = use_json_adapter_fallback

    @staticmethod
    def _stream_boundary(field_name: str) -> _StreamBoundary:
        # Streaming detection requires exact spacing, unlike field_header_pattern used when flushing.
        return _StreamBoundary(
            f"[[ ## {field_name} ## ]]",
            re.compile(r"\[\[ ## (\w+) ## \]\]"),
            ("[", "[[", "[[ ", "[[ #", "[[ ##"),
            "[[ ##",
        )

    def _make_json_adapter_fallback(self):
        from dspy.adapters.json_adapter import JSONAdapter

        return JSONAdapter(
            use_native_function_calling=self.use_native_function_calling,
            parallel_tool_calls=self.parallel_tool_calls,
        )

    def __call__(
        self,
        lm: BaseLM,
        lm_kwargs: dict[str, Any],
        signature: type[Signature],
        demos: list[dict[str, Any]],
        inputs: dict[str, Any],
    ) -> list[dict[str, Any]]:
        with adapter_fallback_scope() as progress:
            try:
                return super().__call__(lm, lm_kwargs, signature, demos, inputs)
            except AdapterParseError:
                from dspy.adapters.json_adapter import JSONAdapter

                if progress.emitted or isinstance(self, JSONAdapter) or not self.use_json_adapter_fallback:
                    raise
                return self._make_json_adapter_fallback()(lm, lm_kwargs, signature, demos, inputs)

    async def acall(
        self,
        lm: BaseLM,
        lm_kwargs: dict[str, Any],
        signature: type[Signature],
        demos: list[dict[str, Any]],
        inputs: dict[str, Any],
    ) -> list[dict[str, Any]]:
        with adapter_fallback_scope() as progress:
            try:
                return await super().acall(lm, lm_kwargs, signature, demos, inputs)
            except AdapterParseError:
                from dspy.adapters.json_adapter import JSONAdapter

                if progress.emitted or isinstance(self, JSONAdapter) or not self.use_json_adapter_fallback:
                    raise
                return await self._make_json_adapter_fallback().acall(lm, lm_kwargs, signature, demos, inputs)

    def format_field_description(self, signature: type[Signature]) -> str:
        return (
            f"Your input fields are:\n{get_field_description_string(signature.input_fields)}\n"
            f"Your output fields are:\n{get_field_description_string(signature.output_fields)}"
        )

    def format_field_structure(self, signature: type[Signature]) -> str:
        """
        `ChatAdapter` requires input and output fields to be in their own sections, with section header using markers
        `[[ ## field_name ## ]]`. An arbitrary field `completed` ([[ ## completed ## ]]) is added to the end of the
        output fields section to indicate the end of the output fields.
        """
        parts = []
        parts.append("All interactions will be structured in the following way, with the appropriate values filled in.")

        def format_signature_fields_for_instructions(fields: dict[str, FieldInfo]):
            return self.format_field_with_value(
                fields_with_values={
                    FieldInfoWithName(name=field_name, info=field_info): translate_field_type(field_name, field_info)
                    for field_name, field_info in fields.items()
                },
            )

        parts.append(format_signature_fields_for_instructions(signature.input_fields))
        parts.append(format_signature_fields_for_instructions(signature.output_fields))
        parts.append("[[ ## completed ## ]]\n")
        return "\n\n".join(parts).strip()

    def format_task_description(self, signature: type[Signature]) -> str:
        instructions = textwrap.dedent(signature.instructions)
        objective = ("\n" + " " * 8).join([""] + instructions.splitlines())
        return f"In adhering to this structure, your objective is: {objective}"

    def format_user_message_content(
        self,
        signature: type[Signature],
        inputs: dict[str, Any],
        prefix: str = "",
        suffix: str = "",
        main_request: bool = False,
    ) -> str:
        messages = [prefix]
        for k, v in signature.input_fields.items():
            if k in inputs:
                value = inputs.get(k)
                formatted_field_value = format_field_value(field_info=v, value=value)
                messages.append(f"[[ ## {k} ## ]]\n{formatted_field_value}")

        if main_request:
            output_requirements = self.user_message_output_requirements(signature)
            if output_requirements is not None:
                messages.append(output_requirements)

        messages.append(suffix)
        return "\n\n".join(messages).strip()

    def user_message_output_requirements(self, signature: type[Signature]) -> str:
        """Returns a simplified format reminder for the language model.

        In chat-based interactions, language models may lose track of the required output format
        as the conversation context grows longer. This method generates a concise reminder of
        the expected output structure that can be included in user messages.

        Args:
            signature (Type[Signature]): The DSPy signature defining the expected input/output fields.

        Returns:
            str: A simplified description of the required output format.

        Note:
            This is a more lightweight version of `format_field_structure` specifically designed
            for inline reminders within chat messages.
        """

        message = "Respond with the corresponding output fields, starting with the field "
        message += ", then ".join(f"`[[ ## {f} ## ]]`{_type_info(v)}" for f, v in signature.output_fields.items())
        message += ", and then ending with the marker for `[[ ## completed ## ]]`."
        return message

    def format_assistant_message_content(
        self,
        signature: type[Signature],
        outputs: dict[str, Any],
        missing_field_message=None,
    ) -> str:
        assistant_message_content = self.format_field_with_value(
            {
                FieldInfoWithName(name=k, info=v): outputs.get(k, missing_field_message)
                for k, v in signature.output_fields.items()
            },
        )
        assistant_message_content += "\n\n[[ ## completed ## ]]\n"
        return assistant_message_content

    def parse(self, signature: type[Signature], completion: str) -> dict[str, Any]:
        outputs = signature.output_fields
        sections = {}
        current = None

        for line in completion.splitlines():
            match = field_header_pattern.match(line.strip())
            if not match and line.rstrip().endswith("]]"):
                # A header that ends a line after content (`...}[[ ## completed ## ]]`) starts a line of its own, where
                # it names an output field or the completion marker. A header in the middle of a line stays in the value.
                found = line_ending_header_pattern.search(line)
                if found and (found.group(1) in outputs or found.group(1) == "completed"):
                    if current is not None:
                        current.append(line[: found.start()])
                    line = line[found.start() :]
                    match = field_header_pattern.match(line.strip())
            if match:
                # Keep only the first occurrence of each declared output.
                header = match.group(1)
                current = None
                if header in outputs and header not in sections:
                    current = sections[header] = []
                    if remaining := line[match.end() :].strip():
                        current.append(remaining)
            elif current is not None:
                current.append(line)

        # Drop the trailing "[[ ## completed ## ]]" end marker before validating. The
        # adapter appends it as an empty terminator, so counting it would collide with an
        # output field literally named "completed". Require the section to be empty so we
        # never discard a real "completed" field value (e.g. when the end marker is absent).
        if len(sections) > 1 and sections[-1][0] == "completed" and not sections[-1][1]:
            sections = sections[:-1]

        # Fail loudly instead of silently corrupting the output. If an output field's
        # header appears more than once, the response is ambiguous -- almost always
        # because a field's own content contained a "[[ ## ... ## ]]" line (e.g. tasks
        # that echo prompts or traces, as DSPy's own optimizers do). Keeping the first
        # occurrence silently truncates that field and drops the real value, so raise
        # and let DSPy retry or fall back to another adapter. Mirrors XMLAdapter, which
        # raises on unexpected/ambiguous structure rather than guessing.
        output_headers = [k for k, _ in sections if k in signature.output_fields]
        duplicate_headers = sorted({h for h in output_headers if output_headers.count(h) > 1})
        if duplicate_headers:
            raise AdapterParseError(
                adapter_name="ChatAdapter",
                signature=signature,
                lm_response=completion,
                message=(
                    f"Output field header(s) {duplicate_headers} appeared more than once in the response. "
                    "This usually means a field's content contained a '[[ ## ... ## ]]' marker, which makes "
                    "the response ambiguous. Refusing to guess which occurrence is the real field value."
                ),
            )

        fields = {}
        for k, lines in sections.items():
            v = "\n".join(lines).strip()
            try:
                fields[k] = parse_value(v, outputs[k].annotation)
            except ValueError as e:
                raise AdapterParseError(
                    adapter_name="ChatAdapter",
                    signature=signature,
                    lm_response=completion,
                    message=f"Failed to parse field {k} with value {v} from the LM response. Error message: {e}",
                )
        fields = _complete_fields(outputs, fields)
        if fields.keys() != outputs.keys():
            raise AdapterParseError(
                adapter_name="ChatAdapter",
                signature=signature,
                lm_response=completion,
                parsed_result=fields,
            )

        return fields

    def format_field_with_value(self, fields_with_values: dict[FieldInfoWithName, Any]) -> str:
        """
        Formats the values of the specified fields according to the field's DSPy type (input or output),
        annotation (e.g. str, int, etc.), and the type of the value itself. Joins the formatted values
        into a single string, which is a multiline string if there are multiple fields.

        Args:
            fields_with_values: A dictionary mapping information about a field to its corresponding
                value.

        Returns:
            The joined formatted values of the fields, represented as a string
        """
        output = []
        for field, field_value in fields_with_values.items():
            formatted_field_value = format_field_value(field_info=field.info, value=field_value)
            output.append(f"[[ ## {field.name} ## ]]\n{formatted_field_value}")

        return "\n\n".join(output).strip()

    def format_finetune_data(
        self,
        signature: type[Signature],
        demos: list[dict[str, Any]],
        inputs: dict[str, Any],
        outputs: dict[str, Any],
    ) -> dict[str, list[Any]]:
        """
        Format the call data into finetuning data according to the OpenAI API specifications.

        Fine-tuning files are a provider format: the rendered prompt is written as OpenAI chat messages (each a
        dictionary with "role" and "content"), followed by the assistant answer, wrapped in a "messages" key.
        """
        prompt = self.format(signature=signature, demos=demos, inputs=inputs)
        assistant_message_content = self.format_assistant_message_content(  # returns a string, without the role
            signature=signature, outputs=outputs
        )
        messages = prompt_to_openai_messages(prompt) + [{"role": "assistant", "content": assistant_message_content}]
        return {"messages": messages}
