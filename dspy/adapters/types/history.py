from __future__ import annotations

from collections import Counter, defaultdict, deque
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import pydantic
from pydantic_core import PydanticSerializationError

if TYPE_CHECKING:
    from dspy.adapters.base import Adapter
    from dspy.adapters.types.tool import ToolCallResults, ToolCalls
    from dspy.lm15 import Message
    from dspy.signatures.signature import Signature


CONTINUATION_KEY = "__dspy_continuation__"


def _results_signature():
    from dspy.adapters.types.tool import ToolCallResults
    from dspy.signatures.field import InputField
    from dspy.signatures.signature import Signature

    return Signature({"tool_call_results": (ToolCallResults, InputField())})


_cached_results_signature = lru_cache(maxsize=1)(_results_signature)


def _sort_results(tool_calls: ToolCalls, results: ToolCallResults) -> ToolCallResults:
    """Sort tool results into the order of their calls: each call takes the next result with its ID."""
    waiting = defaultdict(deque)
    for result in results.tool_call_results:
        waiting[result.call_id].append(result)
    ordered = [waiting[call.id].popleft() for call in tool_calls.tool_calls]
    return results.model_copy(update={"tool_call_results": ordered})


class History(pydantic.BaseModel):
    """Class representing the conversation history.

    The conversation history is a list of messages, each message entity should have keys from the associated signature.
    For example, if you have the following signature:

    ```
    class MySignature(dspy.Signature):
        question: str = dspy.InputField()
        history: dspy.History = dspy.InputField()
        answer: str = dspy.OutputField()
    ```

    Then the history should be a list of dictionaries with keys "question" and "answer".

    Examples:
        ```
        import dspy

        dspy.configure(lm=dspy.LM("openai/gpt-4o-mini"))

        class MySignature(dspy.Signature):
            question: str = dspy.InputField()
            history: dspy.History = dspy.InputField()
            answer: str = dspy.OutputField()

        history = dspy.History(
            messages=[
                {"question": "What is the capital of France?", "answer": "Paris"},
                {"question": "What is the capital of Germany?", "answer": "Berlin"},
            ]
        )

        predict = dspy.Predict(MySignature)
        outputs = predict(question="What is the capital of France?", history=history)
        ```

    Example of capturing the conversation history:
        ```
        import dspy

        dspy.configure(lm=dspy.LM("openai/gpt-4o-mini"))

        class MySignature(dspy.Signature):
            question: str = dspy.InputField()
            history: dspy.History = dspy.InputField()
            answer: str = dspy.OutputField()

        predict = dspy.Predict(MySignature)
        outputs = predict(question="What is the capital of France?")
        history = dspy.History(messages=[{"question": "What is the capital of France?", **outputs}])
        outputs_with_history = predict(question="Are you sure?", history=history)
        ```
    """

    messages: list[dict[str, Any]]

    model_config = pydantic.ConfigDict(
        frozen=True,
        str_strip_whitespace=True,
        validate_assignment=True,
        extra="forbid",
    )

    @pydantic.field_serializer("messages", mode="wrap", when_used="always")
    def _serialize_messages(
        self,
        messages: list[dict[str, Any]],
        handler: pydantic.SerializerFunctionWrapHandler,
        info: pydantic.SerializationInfo,
    ):
        """Keep normal serialization; unsupported values use the adapter's text fallback, without mutating History."""
        from dspy.adapters.types.reasoning import Reasoning
        from dspy.adapters.utils import serialize_for_json

        if any(isinstance(value, Reasoning) for message in messages for value in message.values()):
            messages = [
                {
                    key: value.to_history_value() if isinstance(value, Reasoning) else value
                    for key, value in message.items()
                }
                for message in messages
            ]
        try:
            return handler(messages)
        except PydanticSerializationError:
            if info.mode != "json":
                raise
            return handler(serialize_for_json(messages))

    def _remap_fields(self, names: dict[str, str]) -> History:
        """Copy recorded field names to match the adapter's adapted signature, without mutating the caller."""
        return self.model_copy(update={
            "messages": [{names.get(key, key): value for key, value in message.items()} for message in self.messages],
        })

    def format(self, adapter: Adapter, signature: type[Signature]) -> list[Message]:
        """Render recorded events using the adapter's field syntax and native-tool policy.

        History owns event dispatch and conversation ordering. REPL events own their action/observation
        representation; the adapter only renders fields and does not inspect their serialized layout.
        """
        from dspy._vendor.lm15.serde import continuation_from_dict
        from dspy._vendor.lm15.types import tool_result
        from dspy.adapters.base import _template_key, _tool_result_content, user_message
        from dspy.adapters.types.tool import ToolCallResults, ToolCalls
        from dspy.adapters.utils import serialize_for_json
        from dspy.lm15 import Message, ToolCallPart
        from dspy.primitives.repl_types import format_repl_event, is_repl_event

        results_signature = None
        messages = []
        for message in self.messages:
            # Recognize structured REPL events before tool-shaped application data inside their inputs.
            if is_repl_event(message):
                messages.extend(format_repl_event(adapter, signature, message))
                continue

            tool_call_field_name, tool_calls = _tool_calls_from_message(message)
            tool_call_results = (
                ToolCallResults.model_validate(tool_calls.tool_call_results)
                if tool_calls is not None and tool_calls.tool_call_results is not None
                else None
            )
            if tool_call_results is not None:
                tool_call_ids = [tool_call.id for tool_call in tool_calls.tool_calls]
                result_ids = [result.call_id for result in tool_call_results.tool_call_results]
                if tool_call_ids != result_ids and Counter(tool_call_ids) == Counter(result_ids):
                    # Tools that ran in parallel can finish in any order. If an ID is missing, keep the recorded order.
                    tool_call_results = _sort_results(tool_calls, tool_call_results)
                    tool_calls = tool_calls.model_copy(update={"tool_call_results": tool_call_results})
                    message = {**message, tool_call_field_name: tool_calls}

            (
                thinking_parts,
                text_parts_meta,
                formatted_text_meta,
                message_continuation,
            ) = _continuation_from_message(message, signature)
            assistant_values = _normalize_assistant_values(message)

            # Retain the original reminder for cache-prefix reuse, but not on output-only events.
            user_content = adapter.format_user_message_content(
                signature, message, main_request=any(name in message for name in signature.input_fields)
            )
            if user_content:
                messages.append(user_message(user_content))

            if adapter.use_native_function_calling and tool_calls is not None:
                content_signature = signature
                for name, field in signature.output_fields.items():
                    if field.annotation == ToolCalls or assistant_values.get(name) is None:
                        content_signature = content_signature.delete(name)

                content = (
                    adapter.format_assistant_message_content(content_signature, assistant_values)
                    if content_signature.output_fields
                    else ""
                )

                if tool_call_results is not None:
                    result_ids = [result.call_id for result in tool_call_results.tool_call_results]
                    if tool_call_ids != result_ids or not all(tool_call_ids):
                        tool_call_results = None

                text_parts = _text_parts_for_replay(content, text_parts_meta, formatted_text_meta)
                if thinking_parts or text_parts or tool_call_results is not None:
                    parts: list[Any] = [*thinking_parts, *text_parts]
                    if tool_call_results is not None:
                        parts.extend(
                            ToolCallPart(
                                id=tool_call.id, name=tool_call.name, input=serialize_for_json(tool_call.args),
                                continuation=tuple(continuation_from_dict(state) for state in tool_call.continuation),
                            )
                            for tool_call in tool_calls.tool_calls
                        )
                    messages.append(Message(role="assistant", parts=tuple(parts), continuation=message_continuation))

                if tool_call_results is not None:
                    messages.append(Message.tool([
                        tool_result(
                            result.call_id, _tool_result_content(result.value), name=result.name, is_error=result.is_error
                        )
                        for result in tool_call_results.tool_call_results
                    ]))
                continue

            if tool_call_field_name is not None and tool_call_results is not None:
                assistant_values = dict(assistant_values)
                assistant_values[tool_call_field_name] = tool_calls.model_copy(update={"tool_call_results": None})

            assistant_content = (
                adapter.format_assistant_message_content(signature, assistant_values)
                if signature.output_fields
                else ""
            )
            text_parts = _text_parts_for_replay(assistant_content, text_parts_meta, formatted_text_meta)
            if thinking_parts or text_parts:
                parts = [*thinking_parts, *text_parts]
                messages.append(Message(role="assistant", parts=tuple(parts), continuation=message_continuation))
            if tool_call_results is not None:
                if results_signature is None:
                    # Only built-in renderers can share a private signature across histories.
                    results_signature = (
                        _cached_results_signature() if _template_key(adapter, signature) is not None else _results_signature()
                    )
                content = adapter.format_user_message_content(
                    results_signature, {"tool_call_results": tool_call_results}
                )
                messages.append(user_message(content))
        return messages


def _thinking_parts_from_value(value: Any):
    from dspy.adapters.types.reasoning import REASONING_TYPE_KEY, Reasoning
    from dspy.lm15 import ThinkingPart

    if isinstance(value, Reasoning):
        return value.to_thinking_parts()
    if isinstance(value, dict) and value.get(REASONING_TYPE_KEY) is True:
        return Reasoning.model_validate(value).to_thinking_parts()
    if isinstance(value, str) and value:
        return (ThinkingPart(text=value),)
    return ()


def _normalize_assistant_values(message: dict[str, Any]) -> dict[str, Any]:
    from dspy.adapters.types.reasoning import REASONING_TYPE_KEY, Reasoning

    if not any(isinstance(value, dict) and value.get(REASONING_TYPE_KEY) is True for value in message.values()):
        return message
    return {
        key: Reasoning.model_validate(value)
        if isinstance(value, dict) and value.get(REASONING_TYPE_KEY) is True
        else value
        for key, value in message.items()
    }


def _text_parts_for_replay(
    formatted_content: str,
    text_parts_meta: tuple[tuple[str, tuple[Any, ...]], ...],
    formatted_text_meta: str | None,
):
    from dspy.lm15 import TextPart

    if not text_parts_meta or not any(cont for _, cont in text_parts_meta):
        return (TextPart(formatted_content),) if formatted_content else ()
    if len(text_parts_meta) == 1:
        raw_text, cont = text_parts_meta[0]
        # Native tool-only turns have no output field for the signed preamble.
        if not formatted_content and formatted_text_meta == "":
            return (TextPart(raw_text, continuation=cont),)
        return (TextPart(formatted_content, continuation=cont),)
    if formatted_text_meta is None or formatted_content == formatted_text_meta:
        return tuple(TextPart(raw_text, continuation=cont) for raw_text, cont in text_parts_meta if raw_text or cont)
    first_cont = next((cont for _, cont in text_parts_meta if cont), ())
    return (TextPart(formatted_content, continuation=first_cont),) if formatted_content else ()


def _continuation_from_message(message: dict[str, Any], signature: type[Signature]):
    from dspy._vendor.lm15.serde import continuation_from_dict
    from dspy.adapters.types.reasoning import Reasoning
    from dspy.lm15 import ThinkingPart

    thinking_parts = []
    for field_name in getattr(signature, "_native_reasoning_fields", ()):
        thinking_parts.extend(_thinking_parts_from_value(message.get(field_name)))

    raw = message.get(CONTINUATION_KEY)
    text_parts_meta: tuple[tuple[str, tuple[Any, ...]], ...] = ()
    formatted_text_meta: str | None = None
    message_continuation = ()
    if isinstance(raw, dict):
        if not thinking_parts and not any(field.annotation is Reasoning for field in signature.output_fields.values()):
            for item in raw.get("thinking_parts", ()):
                if isinstance(item, dict):
                    thinking_parts.append(
                        ThinkingPart(
                            text=item.get("text", ""),
                            continuation=tuple(continuation_from_dict(state) for state in item.get("continuation", ())),
                        )
                    )
        if "text_parts" in raw:
            text_parts_meta = tuple(
                (
                    str(item.get("text", "")),
                    tuple(continuation_from_dict(state) for state in item.get("continuation", ())),
                )
                for item in raw.get("text_parts", ())
                if isinstance(item, dict)
            )
            raw_formatted = raw.get("formatted_text")
            if isinstance(raw_formatted, str):
                formatted_text_meta = raw_formatted
        elif raw.get("text_continuation"):
            text_parts_meta = (
                ("", tuple(continuation_from_dict(state) for state in raw.get("text_continuation", ()))),
            )
        message_continuation = tuple(continuation_from_dict(state) for state in raw.get("message_continuation", ()))
    return tuple(thinking_parts), text_parts_meta, formatted_text_meta, message_continuation


def _tool_calls_from_message(message: dict[str, Any]) -> tuple[str | None, ToolCalls | None]:
    from dspy.adapters.types.tool import ToolCalls

    for name, value in message.items():
        if isinstance(value, ToolCalls) or (isinstance(value, dict) and "tool_calls" in value):
            return name, ToolCalls.model_validate(value)
    return None, None
