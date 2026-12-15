import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Any, get_origin

from dspy._vendor.lm15.providers.common import MEDIA_KINDS
from dspy._vendor.lm15.serde import continuation_to_dict
from dspy._vendor.lm15.types import Part, ToolResultPart
from dspy.adapters.types import History, Type
from dspy.adapters.types.base_type import CUSTOM_TYPE_START_IDENTIFIER, parts_from_text
from dspy.adapters.types.citation import Citations
from dspy.adapters.types.reasoning import Reasoning
from dspy.adapters.types.tool import Tool, ToolCalls
from dspy.adapters.utils import _serialize_for_prompt, apply_output_field_defaults
from dspy.clients.base_lm import BaseLM
from dspy.clients.call_result import response_text
from dspy.clients.capabilities import tool_result_media, with_capability_planning
from dspy.clients.requests import build_request
from dspy.dsp.utils.settings import settings
from dspy.lm15 import Message, Request, Response, TextPart
from dspy.primitives._native_history import (
    _bind_request_history,
    _candidate_history,
    _claim_history_format,
    _history_format_scope,
    _publish_prompt_history,
    _rebase_associations,
    _take_prompt_history,
)
from dspy.primitives.native_record import (
    _NATIVE_RECORD_KEY,
    _active_attempt,
    _message_key,
    _record_adapter_attempt,
    _stage_native,
)
from dspy.signatures.signature import Signature
from dspy.utils.callback import BaseCallback, with_callbacks
from dspy.utils.exceptions import AdapterParseError

logger = logging.getLogger(__name__)

_DEFAULT_NATIVE_RESPONSE_TYPES = [Citations, Reasoning]

_HISTORY_HOOKS = (
    "format", "_call_preprocess", "format_conversation_history", "_get_history_field_name",
    "_get_tool_call_input_field_name", "_get_tool_call_output_field_name", "_prepare_response_format",
    "format_user_message_content", "format_assistant_message_content", "format_demos",
    "format_system_message", "format_field_description", "format_field_structure",
    "format_task_description", "format_field_with_value", "user_message_output_requirements",
)
_BUILTIN_HISTORY_METHODS = {}
_BUILTIN_HISTORY_TYPES = {
    ("dspy.adapters.chat_adapter", "ChatAdapter"),
    ("dspy.adapters.json_adapter", "JSONAdapter"),
    ("dspy.adapters.xml_adapter", "XMLAdapter"),
}


@dataclass(frozen=True)
class Prompt:
    """What an adapter renders: system instructions plus the conversation turns.

    Both halves use `dspy.lm15` objects. `messages` are `Message`s in user,
    assistant and tool roles; `system` is the instruction text (or content
    parts) that becomes `Request.system`.
    """

    messages: tuple[Message, ...]
    system: str | tuple | None = None

    def __post_init__(self):
        object.__setattr__(self, "messages", tuple(self.messages))


def user_message(text: str) -> Message:
    """A user message whose custom-type markers become lm15 content parts."""
    return Message.user(parts_from_text(text))


def prompt_to_openai_messages(prompt: Prompt) -> list[dict[str, Any]]:
    """Write a prompt as OpenAI chat messages, for fine-tuning files and display.

    Reuses the SDK boundary's lm15 writer and its audio/file compatibility slots.
    """
    from dspy.clients.lm15_boundary import request_kwargs
    from dspy.lm15 import Request

    request = Request(model="conversion-only", messages=prompt.messages, system=prompt.system)
    return request_kwargs(request, "chat")["messages"]


class Adapter:
    """Base Adapter class.

    The Adapter serves as the interface layer between DSPy module/signature and Language Models (LMs). It handles the
    complete transformation pipeline from DSPy inputs to LM calls and back to structured outputs.

    Key responsibilities:
        - Transform user inputs and signatures into properly formatted LM prompts, which also instructs the LM to format
            the response in a specific format.
        - Parse LM outputs into dictionaries matching the signature's output fields.
        - Enable/disable native LM features (function calling, citations, etc.) based on configuration.
        - Handle conversation history, few-shot examples, and custom type processing.

    The adapter pattern allows DSPy to work with different LM interfaces while maintaining a consistent programming
    model for users.
    """

    def __init__(
        self,
        callbacks: list[BaseCallback] | None = None,
        use_native_function_calling: bool = False,
        native_response_types: list[type[Type]] | None = None,
        parallel_tool_calls: bool | None = None,
    ):
        """
        Args:
            callbacks: List of callback functions to execute during `format()` and `parse()` methods. Callbacks can be
                used for logging, monitoring, or custom processing. Defaults to None (empty list).
            use_native_function_calling: Whether to enable native function calling capabilities when the LM supports it.
                If True, the adapter will automatically configure function calling when input fields contain `dspy.Tool`
                or `list[dspy.Tool]` types. Defaults to False.
            native_response_types: List of output field types that should be handled by native LM features rather than
                adapter parsing. For example, `dspy.Citations` can be populated directly by citation APIs
                (e.g., Anthropic's citation feature). Defaults to `[Citations]`.
            parallel_tool_calls: Whether to request provider-side parallel tool-call generation when native function
                calling is active. If None, the adapter does not set the provider option. Defaults to None.
        """
        self.callbacks = callbacks or []
        self.use_native_function_calling = use_native_function_calling
        self.parallel_tool_calls = parallel_tool_calls
        self.native_response_types = native_response_types or _DEFAULT_NATIVE_RESPONSE_TYPES

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)

        # Decorate format() and parse() method with with_callbacks
        cls.format = with_callbacks(cls.format)
        cls.parse = with_callbacks(cls.parse)
        if (cls.__module__, cls.__name__) in _BUILTIN_HISTORY_TYPES:
            _BUILTIN_HISTORY_METHODS[cls] = {
                name: getattr(cls, name) for name in _HISTORY_HOOKS if hasattr(cls, name)
            }

    def _call_preprocess(
        self,
        lm: BaseLM,
        lm_kwargs: dict[str, Any],
        signature: type[Signature],
        inputs: dict[str, Any],
    ) -> type[Signature]:
        """Decide which fields the model handles natively, and adjust the LM options.

        Returns the signature the prompt is rendered from: fields handled by a
        native feature (tool calling, reasoning, ...) are removed from it and
        filled in from the `Response` in `_call_postprocess`.
        """
        original_signature = signature
        if not self.use_native_function_calling:
            for key in ("tools", "tool_choice", "parallel_tool_calls"):
                lm_kwargs.pop(key, None)
        else:
            tool_call_input_field_name = self._get_tool_call_input_field_name(signature)
            tool_call_output_field_name = self._get_tool_call_output_field_name(signature)

            if tool_call_output_field_name and tool_call_input_field_name is None:
                raise ValueError(
                    f"You provided an output field {tool_call_output_field_name} to receive the tool calls information, "
                    "but did not provide any tools as the input. Please provide a list of tools as the input by adding an "
                    "input field with type `list[dspy.Tool]`."
                )

            if tool_call_output_field_name and lm.supports_function_calling:
                tools = inputs[tool_call_input_field_name]
                tools = tools if isinstance(tools, list) else [tools]

                lm_kwargs["tools"] = [tool.as_function_tool() for tool in tools]
                if self.parallel_tool_calls is not None and lm_kwargs.get("parallel_tool_calls") is None:
                    lm_kwargs["parallel_tool_calls"] = self.parallel_tool_calls
                if lm_kwargs.get("parallel_tool_calls") is not None:
                    lm_kwargs.setdefault("tool_choice", "auto")

                signature = signature.delete(tool_call_output_field_name)
                signature = signature.delete(tool_call_input_field_name)
                Adapter._note_native_tool_input(self, tool_call_input_field_name)
            elif tool_call_output_field_name:
                for key in ("tools", "tool_choice", "parallel_tool_calls"):
                    lm_kwargs.pop(key, None)

        # Custom types that use native LM features, e.g., reasoning, citations.
        for name, field in signature.output_fields.items():
            if (
                isinstance(field.annotation, type)
                and field.annotation in self.native_response_types
                and issubclass(field.annotation, Type)
            ):
                signature = field.annotation.adapt_to_native_lm_feature(signature, name, lm, lm_kwargs)

        # Only surviving default reasoning fields need the explicit plan fallback.
        for name in signature.output_fields:
            fallback_name = Reasoning._fallback_field_name(original_signature, name)
            if fallback_name != name:
                signature = signature.with_updated_fields(name, __dspy_reasoning_field=name)
                signature = Signature(
                    {fallback_name if key == name else key: field for key, field in signature.fields.items()},
                    signature.instructions,
                )

        return signature

    def _call_postprocess(
        self,
        processed_signature: type[Signature],
        original_signature: type[Signature],
        responses: list[Response],
    ) -> list[dict[str, Any]]:
        """Parse each `Response` into the output fields of the original signature."""
        values = []
        attempt = _active_attempt(self)
        records = []
        tool_field = attempt.request_tool_field if attempt is not None else None
        if tool_field in processed_signature.input_fields:
            tool_field = None
        verified_history = attempt is not None and _verified_history_classification(
            self, original_signature, processed_signature,
        )

        tool_call_output_field_name = self._get_tool_call_output_field_name(original_signature)

        for response in responses:
            text = response_text(response)
            tool_calls = response.tool_calls if tool_call_output_field_name else []

            if text and not tool_calls:
                try:
                    value = self.parse(processed_signature, text)
                except AdapterParseError as e:
                    # Expose the predictor's signature and field names to callers, while
                    # preserving the parser's diagnostic message and raw LM response.
                    e.signature = original_signature
                    if e.parsed_result is not None:
                        e.parsed_result = e.parsed_result.copy()
                        for name, field in processed_signature.output_fields.items():
                            if original_name := field.json_schema_extra.get("__dspy_reasoning_field"):
                                if name in e.parsed_result:
                                    e.parsed_result[original_name] = e.parsed_result.pop(name)
                    raise
            elif tool_calls:
                try:
                    value = self.parse(processed_signature, text) if text and processed_signature.output_fields else {}
                except AdapterParseError:
                    value = {}
            else:
                raise AdapterParseError(
                    adapter_name=type(self).__name__,
                    signature=original_signature,
                    lm_response=text or "",
                    message="The LM returned an empty or null response.",
                )

            for name, field in processed_signature.output_fields.items():
                if original_name := field.json_schema_extra.get("__dspy_reasoning_field"):
                    if name in value:
                        value[original_name] = value.pop(name)

            # Fields removed for native features are absent from the processed parse
            value = apply_output_field_defaults(original_signature, value)
            for field_name in original_signature.output_fields:
                value.setdefault(field_name, None)

            if tool_calls:
                value[tool_call_output_field_name] = ToolCalls.from_dict_list(
                    [
                        {
                            "id": call.id, "name": call.name, "args": call.input,
                            "continuation": [continuation_to_dict(state) for state in call.continuation],
                        }
                        for call in tool_calls
                    ]
                )

            # Custom types that read their value from the response itself.
            for name, field in original_signature.output_fields.items():
                if (
                    isinstance(field.annotation, type)
                    and field.annotation in self.native_response_types
                    and issubclass(field.annotation, Type)
                    and not (
                        field.annotation is Reasoning
                        and Reasoning._fallback_field_name(original_signature, name) in processed_signature.output_fields
                    )
                ):
                    parsed_value = field.annotation.parse_lm_response(response)
                    if parsed_value is not None:
                        value[name] = parsed_value

            if response.logprobs is not None:
                value["logprobs"] = response.logprobs

            values.append(value)
            if attempt is not None:
                records.append(
                    attempt.recorder.capture(response, value, request_tool_field=tool_field)
                    if verified_history else None
                )

        _stage_native(attempt, responses, values, records)
        return values

    def _note_native_tool_input(self, name: str) -> None:
        attempt = _active_attempt(self)
        if attempt is None:
            return
        from dspy.adapters.chat_adapter import ChatAdapter
        from dspy.adapters.json_adapter import JSONAdapter
        from dspy.adapters.xml_adapter import XMLAdapter

        # Only these known renderers treat the consumed field as request-only.
        if type(self) in (ChatAdapter, JSONAdapter, XMLAdapter) and not {
            "_call_preprocess", "format", "format_user_message_content",
        }.intersection(vars(self)):
            attempt.request_tool_field = name

    @_record_adapter_attempt
    @with_capability_planning
    def __call__(
        self,
        lm: BaseLM,
        lm_kwargs: dict[str, Any],
        signature: type[Signature],
        demos: list[dict[str, Any]],
        inputs: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """
        Execute the adapter pipeline: format inputs, call LM, and parse outputs.

        Args:
            lm: The Language Model instance to use for generation. Must be an instance of `dspy.BaseLM`.
            lm_kwargs: Additional keyword arguments to pass to the LM call (e.g., temperature, max_tokens). These are
                passed directly to the LM.
            signature: The DSPy signature associated with this LM call.
            demos: List of few-shot examples to include in the prompt. Each dictionary should contain keys matching the
                signature's input and output field names. Examples are formatted as user/assistant message pairs.
            inputs: The current input values for this call. Keys must match the signature's input field names.

        Returns:
            List of dictionaries representing parsed LM responses. Each dictionary contains keys matching the
            signature's output field names. For multiple generations (n > 1), returns multiple dictionaries.
        """
        processed_signature = self._call_preprocess(lm, lm_kwargs, signature, inputs)
        prompt, association = _format_for_request(self, signature, processed_signature, demos, inputs)
        request = build_request(lm, prompt, lm_kwargs)
        request, association = _request_with_history_media(prompt, association, request, lm, lm_kwargs)
        if settings.send_stream and settings.stream_listeners:
            from dspy.streaming.messages import _StreamSignature, sync_send_to_stream

            sync_send_to_stream(settings.send_stream, _StreamSignature(id(settings.caller_predict), processed_signature))
        responses = []
        for candidate, options in _candidate_calls(lm, lm_kwargs, request):
            with _bind_request_history(lm, candidate, _candidate_history(association, candidate)):
                responses.append(lm(candidate, **options))
        return self._call_postprocess(processed_signature, signature, responses)

    @_record_adapter_attempt
    @with_capability_planning
    async def acall(
        self,
        lm: BaseLM,
        lm_kwargs: dict[str, Any],
        signature: type[Signature],
        demos: list[dict[str, Any]],
        inputs: dict[str, Any],
    ) -> list[dict[str, Any]]:
        processed_signature = self._call_preprocess(lm, lm_kwargs, signature, inputs)
        prompt, association = _format_for_request(self, signature, processed_signature, demos, inputs)
        request = build_request(lm, prompt, lm_kwargs)
        request, association = _request_with_history_media(prompt, association, request, lm, lm_kwargs)
        if settings.send_stream and settings.stream_listeners:
            from dspy.streaming.messages import _StreamSignature

            await settings.send_stream.send(_StreamSignature(id(settings.caller_predict), processed_signature))
        responses = []
        for candidate, options in _candidate_calls(lm, lm_kwargs, request):
            with _bind_request_history(lm, candidate, _candidate_history(association, candidate)):
                responses.append(await lm.acall(candidate, **options))
        return self._call_postprocess(processed_signature, signature, responses)

    def format(
        self,
        signature: type[Signature],
        demos: list[dict[str, Any]],
        inputs: dict[str, Any],
    ) -> Prompt:
        """Render the prompt for the LM call.

        This method converts the DSPy structured input along with few-shot examples and conversation history into
        a system instruction plus multiturn lm15 messages. For custom adapters, this method can be overridden to
        customize the rendering.

        The recommended structure is:
        ```
        Prompt(
            system=system_message,  # field descriptions, field structure and task description
            messages=(
                # Begin few-shot examples
                Message.user(few_shot_example_1_input),
                Message.assistant(few_shot_example_1_output),
                ...
                # End few-shot examples
                # Begin conversation history
                Message.user(conversation_history_1_input),
                Message.assistant(conversation_history_1_output),
                ...
                # End conversation history
                Message.user(current_input),
            ),
        )
        ```

        Args:
            signature: The DSPy signature for which to format the prompt.
            demos: A list of few-shot examples.
            inputs: The input arguments to the DSPy module.

        Returns:
            The rendered `Prompt`.
        """
        witness = _claim_history_format(self, signature, demos, inputs)
        inputs_copy = dict(inputs)
        fallback_names = {
            field.json_schema_extra["__dspy_reasoning_field"]: name
            for name, field in signature.output_fields.items()
            if "__dspy_reasoning_field" in field.json_schema_extra
        }
        if fallback_names:
            def remap(values):
                return {fallback_names.get(key, key): value for key, value in values.items()}

            demos = [remap(demo) for demo in demos]
            for name, field in signature.input_fields.items():
                if field.annotation is History and name in inputs_copy:
                    inputs_copy[name] = inputs_copy[name]._remap_fields(fallback_names)

        # If the signature and inputs have conversation history, we need to format the conversation history and
        # remove the history field from the signature.
        history_field_name = self._get_history_field_name(signature)
        alternatives = ()
        if history_field_name:
            # In order to format the conversation history, we need to remove the history field from the signature.
            signature_without_history = signature.delete(history_field_name)
            validation = _history_validation_signature(witness, history_field_name, fallback_names)
            if (
                validation is not None and type(inputs_copy.get(history_field_name)) is History
                and History.format is _STANDARD_HISTORY_ENTRY_FORMAT
            ):
                conversation_history, alternatives = _format_conversation_history_impl(
                    self, signature_without_history, history_field_name, inputs_copy, validation_signature=validation,
                )
            else:
                conversation_history = self.format_conversation_history(
                    signature_without_history, history_field_name, inputs_copy,
                )

        messages = []
        system_message = self.format_system_message(signature)
        messages.extend(self.format_demos(signature, demos))
        content = self.format_user_message_content(
            signature_without_history if history_field_name else signature, inputs_copy, main_request=True
        )
        history_offset = len(messages)
        if history_field_name:
            messages.extend(conversation_history)
        if content:
            messages.append(user_message(content))

        prompt = Prompt(system=system_message or None, messages=tuple(messages))
        if alternatives:
            _publish_offset_history(witness, prompt, conversation_history, alternatives, history_offset)
        return prompt

    def format_system_message(self, signature: type[Signature]) -> str:
        """Format the system message for the LM call.


        Args:
            signature: The DSPy signature for which to format the system message.
        """
        return (
            f"{self.format_field_description(signature)}\n"
            f"{self.format_field_structure(signature)}\n"
            f"{self.format_task_description(signature)}"
        )

    def format_field_description(self, signature: type[Signature]) -> str:
        """Format the field description for the system message.

        This method formats the field description for the system message. It should return a string that contains
        the field description for the input fields and the output fields.

        Args:
            signature: The DSPy signature for which to format the field description.

        Returns:
            A string that contains the field description for the input fields and the output fields.
        """
        raise NotImplementedError

    def format_field_structure(self, signature: type[Signature]) -> str:
        """Format the field structure for the system message.

        This method formats the field structure for the system message. It should return a string that dictates the
        format the input fields should be provided to the LM, and the format the output fields will be in the response.
        Refer to the ChatAdapter and JsonAdapter for an example.

        Args:
            signature: The DSPy signature for which to format the field structure.
        """
        raise NotImplementedError

    def format_task_description(self, signature: type[Signature]) -> str:
        """Format the task description for the system message.

        This method formats the task description for the system message. In most cases this is just a thin wrapper
        over `signature.instructions`.

        Args:
            signature: The DSPy signature of the DSpy module.

        Returns:
            A string that describes the task.
        """
        raise NotImplementedError

    def format_user_message_content(
        self,
        signature: type[Signature],
        inputs: dict[str, Any],
        prefix: str = "",
        suffix: str = "",
        main_request: bool = False,
    ) -> str:
        """Format the user message content.

        This method formats the user message content, which can be used in formatting few-shot examples, conversation
        history, and the current input.

        Args:
            signature: The DSPy signature for which to format the user message content.
            inputs: The input arguments to the DSPy module.
            prefix: A prefix to the user message content.
            suffix: A suffix to the user message content.

        Returns:
            A string that contains the user message content.
        """
        raise NotImplementedError

    def format_assistant_message_content(
        self,
        signature: type[Signature],
        outputs: dict[str, Any],
        missing_field_message: str | None = None,
    ) -> str:
        """Format the assistant message content.

        This method formats the assistant message content, which can be used in formatting few-shot examples,
        conversation history.

        Args:
            signature: The DSPy signature for which to format the assistant message content.
            outputs: The output fields to be formatted.
            missing_field_message: A message to be used when a field is missing.

        Returns:
            A string that contains the assistant message content.
        """
        raise NotImplementedError

    def format_demos(self, signature: type[Signature], demos: list[dict[str, Any]]) -> list[Message]:
        """Format the few-shot examples.

        This method formats the few-shot examples as multiturn messages.

        Args:
            signature: The DSPy signature for which to format the few-shot examples.
            demos: A list of few-shot examples, each element is a dictionary with keys of the input and output fields of
                the signature.

        Returns:
            A list of multiturn lm15 messages.
        """
        complete_demos = []
        incomplete_demos = []

        for demo in demos:
            # Check if all fields are present and not None
            is_complete = all(k in demo and demo[k] is not None for k in signature.fields)

            # Check if demo has at least one input and one output field
            has_input = any(k in demo for k in signature.input_fields)
            has_output = any(k in demo for k in signature.output_fields)

            if is_complete:
                complete_demos.append(demo)
            elif has_input and has_output:
                # We only keep incomplete demos that have at least one input and one output field
                incomplete_demos.append(demo)

        messages = []

        incomplete_demo_prefix = "This is an example of the task, though some input or output fields are not supplied."
        for demo in incomplete_demos:
            messages.append(user_message(self.format_user_message_content(signature, demo, prefix=incomplete_demo_prefix)))
            messages.append(Message.assistant(self.format_assistant_message_content(
                signature, demo, missing_field_message="Not supplied for this particular example. "
            )))

        for demo in complete_demos:
            messages.append(user_message(self.format_user_message_content(signature, demo)))
            messages.append(Message.assistant(self.format_assistant_message_content(
                signature, demo, missing_field_message="Not supplied for this conversation history message. "
            )))

        return messages

    def _get_history_field_name(self, signature: type[Signature]) -> str | None:
        return _history_field_name(signature)

    def _get_tool_call_input_field_name(self, signature: type[Signature]) -> str | None:
        for name, field in signature.input_fields.items():
            # Look for annotation `list[dspy.Tool]` or `dspy.Tool`
            origin = get_origin(field.annotation)
            if origin is list and field.annotation.__args__[0] == Tool:
                return name
            if field.annotation == Tool:
                return name
        return None

    def _get_tool_call_output_field_name(self, signature: type[Signature]) -> str | None:
        for name, field in signature.output_fields.items():
            if field.annotation == ToolCalls:
                return name
        return None

    def format_conversation_history(
        self,
        signature: type[Signature],
        history_field_name: str,
        inputs: dict[str, Any],
    ) -> list[Message]:
        """Format the conversation history.

        This method formats the conversation history and the current input as multiturn messages.

        Args:
            signature: The DSPy signature for which to format the conversation history.
            history_field_name: The name of the history field in the signature.
            inputs: The input arguments to the DSPy module.

        Returns:
            A list of multiturn lm15 messages.
        """
        messages, _ = _format_conversation_history_impl(self, signature, history_field_name, inputs)
        return messages

    def parse(self, signature: type[Signature], completion: str) -> dict[str, Any]:
        """Parse the LM output into a dictionary of the output fields.

        This method parses the LM output into a dictionary of the output fields.

        Args:
            signature: The DSPy signature for which to parse the LM output.
            completion: The LM output to be parsed.

        Returns:
            A dictionary of the output fields.
        """
        raise NotImplementedError


def _candidate_calls(lm: BaseLM, lm_kwargs: dict[str, Any], request: Request) -> Iterator[tuple[Request, dict[str, Any]]]:
    """One callable LM invocation per candidate, with independent cache identity.

    A seeded group uses seed + candidate index, so separate provider calls do
    not reset the sampler to the same seed. The first candidate and unseeded
    calls are unchanged. Multiple candidates namespace the caller rollout and
    index, so adjacent caller rollouts cannot overlap.
    """
    from dspy.clients.requests import CLIENT_KEYS

    n = lm_kwargs.get("n", lm_kwargs.get("num_generations"))
    if n is None:
        n = lm.kwargs.get("n", lm.kwargs.get("num_generations", 1))
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")

    options = {}
    for key in ("cache", "rollout_id", *CLIENT_KEYS):
        if key in lm_kwargs and (key in CLIENT_KEYS or lm_kwargs[key] is not None):
            options[key] = lm_kwargs[key]
    rollout_id = options.get("rollout_id", lm.kwargs.get("rollout_id"))
    for index in range(n):
        if n == 1:
            yield request, options
        else:
            candidate = request
            if index and request.config.seed is not None:
                candidate = replace(request, config=replace(request.config, seed=request.config.seed + index))
            yield candidate, {**options, "rollout_id": ("dspy.adapter.candidate", rollout_id, index)}


def _place_tool_result_media(request: Request, lm: BaseLM, lm_kwargs: dict[str, Any]) -> Request:
    return _place_tool_result_media_with_boundaries(request, lm, lm_kwargs)[0]


def _place_tool_result_media_with_boundaries(
    request: Request, lm: BaseLM, lm_kwargs: dict[str, Any],
) -> tuple[Request, tuple[int, ...]]:
    """Move tool-result media the backend running ``request`` cannot carry into a user message after the results.

    Chat Completions tool rows, for example, take text only. Each moved part leaves a placeholder in its tool
    result, and the user message labels the parts with their tool call.
    """
    tool_results = [part for message in request.messages if message.role == "tool" for part in message.parts]
    if not any(item.type in MEDIA_KINDS for part in tool_results for item in getattr(part, "content", ())):
        return request, tuple(range(len(request.messages) + 1))
    unsupported = MEDIA_KINDS - tool_result_media(lm, lm_kwargs, request)
    messages = []
    boundaries = [0]
    for message in request.messages:
        results, attachments = [], []
        for part in message.parts if message.role == "tool" else ():
            moved = [item for item in part.content if item.type in unsupported] if isinstance(part, ToolResultPart) else []
            if not moved:
                results.append(part)
                continue
            content = tuple(
                TextPart(f"[{item.type} attached in the next message]") if item.type in unsupported else item
                for item in part.content
            )
            results.append(replace(part, content=content))
            label = f"Attachments from tool call {part.id}" + (f" ({part.name})" if part.name else "") + ":"
            attachments.extend([TextPart(label), *moved])
        if attachments:
            messages.extend([replace(message, parts=tuple(results)), Message.user(tuple(attachments))])
        else:
            messages.append(message)
        boundaries.append(len(messages))
    result = replace(request, messages=tuple(messages)) if len(messages) != len(request.messages) else request
    return result, tuple(boundaries)


def _tool_result_content(value: Any) -> str | tuple[Part, ...]:
    if isinstance(value, str):
        content = value
    else:
        serialized = _serialize_for_prompt(value)
        # A bare custom type that formats to text renders as that text, as in `format_field_value`, not as a
        # JSON string; one that serializes to structured data (e.g. `Score`) is JSON-encoded like any value.
        is_text = isinstance(value, Type) and isinstance(serialized, str)
        content = serialized if is_text else json.dumps(serialized, ensure_ascii=False)

    if CUSTOM_TYPE_START_IDENTIFIER not in content:
        return content
    # Custom types such as `dspy.Image` serialize to marker-wrapped content parts; send the parts so the
    # provider receives the image itself rather than its encoding as text.
    return parts_from_text(content)


_STANDARD_HISTORY_SELECTOR = Adapter._get_history_field_name
_STANDARD_FORMAT = Adapter.format
_STANDARD_HISTORY_FORMAT = Adapter.format_conversation_history
_STANDARD_HISTORY_ENTRY_FORMAT = History.format


def _history_field_name(signature):
    return next((name for name, field in signature.input_fields.items() if field.annotation == History), None)


def _verified_history_classification(adapter, original, processed):
    try:
        original_history = _history_field_name(original)
        if _history_field_name(processed) != original_history:
            return False
        if getattr(adapter._get_history_field_name, "__func__", None) is not _STANDARD_HISTORY_SELECTOR:
            return False
        if original_history is None:
            return True

        from dspy.adapters.chat_adapter import ChatAdapter
        from dspy.adapters.json_adapter import JSONAdapter
        from dspy.adapters.xml_adapter import XMLAdapter

        return (
            getattr(adapter.format, "__func__", None) in (_STANDARD_FORMAT, ChatAdapter.format, XMLAdapter.format)
            and getattr(adapter.format_conversation_history, "__func__", None) is _STANDARD_HISTORY_FORMAT
            and getattr(adapter._call_preprocess, "__func__", None) in (Adapter._call_preprocess, JSONAdapter._call_preprocess)
            and getattr(adapter.format_user_message_content, "__func__", None) in (
                Adapter.format_user_message_content, ChatAdapter.format_user_message_content,
                XMLAdapter.format_user_message_content,
            )
        )
    except Exception:
        return False

_STANDARD_BUILD_REQUEST = build_request
_STANDARD_PREPROCESS = Adapter._call_preprocess



def _trusted_history_format(adapter, original, processed):
    from dspy.adapters.chat_adapter import ChatAdapter
    from dspy.adapters.json_adapter import JSONAdapter
    from dspy.adapters.xml_adapter import XMLAdapter

    try:
        kind = type(adapter)
        field = _history_field_name(original)
        if (
            kind not in (ChatAdapter, JSONAdapter, XMLAdapter) or field is None
            or _NATIVE_RECORD_KEY in original.fields or _NATIVE_RECORD_KEY in processed.fields
            or any(annotation not in (Reasoning, Citations, ToolCalls) for annotation in adapter.native_response_types)
            or vars(adapter).keys() & set(_HISTORY_HOOKS)
            or not _verified_history_classification(adapter, original, processed)
        ):
            return False
        formatter = adapter.format.__func__
        if formatter is not _STANDARD_FORMAT and getattr(formatter, "__wrapped__", None) is not _STANDARD_FORMAT:
            return False
        if kind is not JSONAdapter and adapter._call_preprocess.__func__ is not _STANDARD_PREPROCESS:
            return False
        methods = _BUILTIN_HISTORY_METHODS.get(kind)
        return methods is not None and all(
            getattr(getattr(adapter, name), "__func__", None) is method for name, method in methods.items()
        )
    except Exception:
        return False


def _format_for_request(adapter, original, processed, demos, inputs):
    enabled = _trusted_history_format(adapter, original, processed)
    with _history_format_scope(adapter, original, processed, demos, inputs, enabled=enabled) as witness:
        prompt = adapter.format(processed, demos, inputs)
        return prompt, _take_prompt_history(witness, prompt)


def _history_validation_signature(witness, history_field, fallback):
    if witness is None:
        return None
    try:
        original, processed = witness.original_signature, witness.processed_signature
        if _history_field_name(original) != history_field or _history_field_name(processed) != history_field:
            return None
        fields = {}
        for name, field in processed.input_fields.items():
            if name != history_field:
                if name not in original.input_fields or original.input_fields[name].annotation != field.annotation:
                    return None
                fields[name] = field
        actual_outputs = processed.output_fields
        seen = set()
        for name, field in original.output_fields.items():
            current = fallback.get(name, name)
            if current in fields or current in seen or current == _NATIVE_RECORD_KEY:
                return None
            if name in fallback and (
                field.annotation is not Reasoning or current not in actual_outputs
                or Reasoning._fallback_field_name(original, name) != current
            ):
                return None
            if current in actual_outputs:
                if actual_outputs[current].annotation != field.annotation:
                    return None
                seen.add(current)
            elif not (
                (field.annotation is ToolCalls and witness.adapter.use_native_function_calling)
                or (field.annotation in (Reasoning, Citations) and field.annotation in witness.adapter.native_response_types)
            ):
                return None
            fields[current] = field
        if seen != actual_outputs.keys() or not fallback.keys() <= original.output_fields.keys():
            return None
        return Signature(fields, original.instructions)
    except Exception:
        return None


def _format_conversation_history_impl(adapter, signature, name, inputs, *, validation_signature=None):
    if name not in inputs:
        return [], ()
    history = inputs[name]
    if validation_signature is None:
        messages, alternatives = history.format(adapter, signature), ()
    else:
        messages, alternatives = history._format_with_native(adapter, signature, validation_signature=validation_signature)
    del inputs[name]
    return messages, alternatives


def _publish_offset_history(witness, prompt, history, alternatives, offset):
    try:
        if all(prompt.messages[offset + i] is message for i, message in enumerate(history)):
            positioned = tuple(replace(alt, start=alt.start + offset, stop=alt.stop + offset) for alt in alternatives)
            _publish_prompt_history(witness, prompt, positioned)
    except Exception:
        pass


def _request_history_handoff(prompt, association, request, lm):
    try:
        if (
            association is None or build_request is not _STANDARD_BUILD_REQUEST
            or getattr(lm, "_build_adapter_request", None) is not None
            or len(association.messages) != len(prompt.messages)
            or any(a is not b for a, b in zip(association.messages, prompt.messages, strict=True))
        ):
            return None
        prefix = len(request.messages) - len(prompt.messages)
        if prefix != 0 and not (
            prefix == 1 and getattr(lm, "use_developer_role", False)
            and isinstance(prompt.system, str) and request.system is None
            and _message_key(request.messages[0]) == _message_key(Message.developer(prompt.system))
        ):
            return None
        if any(a is not b for a, b in zip(request.messages[prefix:], prompt.messages, strict=True)):
            return None
        return _rebase_associations(association, request.messages, tuple(range(prefix, len(request.messages) + 1)))
    except Exception:
        return None


def _request_with_history_media(prompt, association, request, lm, options):
    association = _request_history_handoff(prompt, association, request, lm)
    if association is None:
        return _place_tool_result_media(request, lm, options), None
    request, boundaries = _place_tool_result_media_with_boundaries(request, lm, options)
    return request, _rebase_associations(association, request.messages, boundaries)
