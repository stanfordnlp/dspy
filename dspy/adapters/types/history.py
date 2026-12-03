from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from math import isfinite
from typing import TYPE_CHECKING, Any

import pydantic
from pydantic_core import PydanticSerializationError

from dspy.primitives._native_history import _HistoryAlternative
from dspy.primitives._native_record_codec import (
    _canonical,
    _decode_record,
    _encode_record,
    _is_native_envelope,
    _json_tree,
)
from dspy.primitives.native_record import (
    _NATIVE_RECORD_KEY,
    NativeRecord,
    _clone_fields,
    _history_field_mapping,
    _tool_output_matches,
    _typed_key,
    _validate_history_record,
)

logger = logging.getLogger(__name__)
_ordinary_history_dump = ContextVar("ordinary_history_dump", default=False)
_public_adapter = pydantic.TypeAdapter(Any)
_metadata_filter_adapter = pydantic.TypeAdapter(list[dict[str, Any]])


@contextmanager
def _ordinary_history_serialization():
    token = _ordinary_history_dump.set(True)
    try:
        yield
    finally:
        _ordinary_history_dump.reset(token)

if TYPE_CHECKING:
    from dspy.adapters.base import Adapter
    from dspy.adapters.types.tool import ToolCalls
    from dspy.lm15 import Message
    from dspy.signatures.signature import Signature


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

    To keep eligible evidence from a selected Prediction, use explicit transfer.
    The example assumes `predict` takes `question` and a conversation named
    `prior`, and returns an `answer`.

    >>> question = "What is 6 * 7?"
    >>> prediction = predict(question=question, prior=dspy.History(messages=[]))
    >>> selected = prediction.completions[0]
    >>> entry = selected.to_history_entry(inputs={"question": question})
    >>> history = dspy.History(messages=[entry])
    >>> restored = dspy.History.model_validate_json(history.model_dump_json())
    >>> follow_up = predict(question="How did you get that?", prior=restored)

    Ordinary unpacking into a History entry keeps parsed fields. For explicit
    transfer, include original typed inputs and applied defaults and omit the
    conversation and request-only tool declarations. Native evidence uses a
    reserved key and a versioned format for supported types. Its integrity
    check detects accidental changes and provides no authentication. Edited,
    malformed, or unsupported evidence falls back to ordinary History.
    Reuse also depends on the destination model, route, prefix and settings.
    Production native replay is currently gated.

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
    _native_field_remap: dict[str, str] = pydantic.PrivateAttr(default_factory=dict)

    model_config = pydantic.ConfigDict(
        frozen=True,
        str_strip_whitespace=True,
        validate_assignment=True,
        extra="forbid",
    )

    def __repr_args__(self):
        for name, value in super().__repr_args__():
            if name == "messages" and type(value) is list:
                value = [
                    _ordinary_history_turn(entry)
                    if type(entry) is dict and _has_native_metadata(entry) else entry
                    for entry in value
                ]
            yield name, value

    @pydantic.field_validator("messages", mode="after")
    @classmethod
    def _restore_native_messages(cls, messages):
        return [_restore_native_entry(entry) for entry in messages]

    @pydantic.field_serializer("messages", mode="wrap")
    def _serialize_messages(
        self, messages: list[dict[str, Any]], handler: pydantic.SerializerFunctionWrapHandler,
        info: pydantic.SerializationInfo,
    ):
        from dspy.adapters.utils import serialize_for_json

        if _ordinary_history_dump.get():
            ordinary = [
                _ordinary_history_turn(entry) if _has_native_metadata(entry) else entry for entry in messages
            ]
            pending = {}
        else:
            ordinary, pending = _serialize_native_entries(messages)
        with _ordinary_history_serialization():
            if info.mode == "python":
                result = handler(ordinary)
            else:
                try:
                    result = handler(ordinary)
                except PydanticSerializationError:
                    result = handler(serialize_for_json(ordinary))
        filtered = _filter_native_pending(pending, len(ordinary), info)
        return _splice_native_entries(result, ordinary, filtered, info.mode)

    def _remap_fields(self, names: dict[str, str]) -> History:
        """Preserve the actual remap for in-memory validation of renamed fields."""
        messages = []
        previous = self._native_field_remap
        composed = {source: names.get(current, current) for source, current in previous.items()}
        composed.update({key: target for key, target in names.items() if key not in previous})
        for stored in self.messages:
            if not _has_native_metadata(stored):
                messages.append({names.get(key, key): value for key, value in stored.items()})
                continue
            restored = _restore_native_entry(stored)
            ordinary = _ordinary_history_turn(restored)
            remapped = {names.get(key, key): value for key, value in ordinary.items()}
            record = restored.get(_NATIVE_RECORD_KEY)
            if (
                len(remapped) == len(ordinary) and _NATIVE_RECORD_KEY not in remapped
                and type(record) is NativeRecord
            ):
                candidate = {**remapped, _NATIVE_RECORD_KEY: record}
                if _validate_history_record(record, candidate, source_to_current=composed) is not None:
                    remapped = candidate
            # Keep raw unaccepted application/collision data available to a declaring signature.
            if type(record) is not NativeRecord:
                remapped.setdefault(_NATIVE_RECORD_KEY, record)
            messages.append(remapped)
        copy = self.model_copy(update={"messages": messages})
        copy._native_field_remap = composed
        return copy

    def format(self, adapter: Adapter, signature: type[Signature]) -> list[Message]:
        """Render recorded events using the adapter's field syntax and native-tool policy.

        History owns event dispatch and conversation ordering. REPL events own their action/observation
        representation; the adapter only renders fields and does not inspect their serialized layout.
        """
        messages, _ = self._format_entries(adapter, signature, validation_signature=signature, collect_native=False)
        return messages

    def _format_with_native(self, adapter, signature, *, validation_signature):
        return self._format_entries(adapter, signature, validation_signature=validation_signature, collect_native=True)

    def _format_entries(self, adapter, signature, *, validation_signature, collect_native):
        from dspy._vendor.lm15.serde import continuation_from_dict
        from dspy._vendor.lm15.types import tool_result
        from dspy.adapters.base import _tool_result_content, user_message
        from dspy.adapters.types.tool import ToolCallResults, ToolCalls
        from dspy.adapters.utils import _serialize_for_prompt
        from dspy.lm15 import Message, TextPart, ToolCallPart
        from dspy.primitives.repl_types import format_repl_event, is_repl_event
        from dspy.signatures.field import InputField
        from dspy.signatures.signature import Signature

        results_signature = Signature({"tool_call_results": (ToolCallResults, InputField())})
        messages, alternatives = [], []
        reserved_is_field = _NATIVE_RECORD_KEY in signature.fields
        for index, message in enumerate(self.messages):
            record = None
            if (
                not reserved_is_field and _NATIVE_RECORD_KEY not in validation_signature.fields
                and _has_native_metadata(message)
            ):
                record = _history_record_for_entry(
                    message, signature=validation_signature, source_to_current=self._native_field_remap,
                )
                if record is None:
                    logger.debug("native_history_entry_unverified turn=%d", index)
            if _NATIVE_RECORD_KEY in message and (
                not reserved_is_field or type(message[_NATIVE_RECORD_KEY]) is NativeRecord
            ):
                message = _ordinary_history_turn(message)
            # Recognize structured REPL events before tool-shaped application data inside their inputs.
            if is_repl_event(message):
                messages.extend(format_repl_event(adapter, signature, message))
                continue

            tool_fields = message
            if reserved_is_field and _is_native_envelope(message.get(_NATIVE_RECORD_KEY)):
                tool_fields = _ordinary_history_turn(message)
            tool_call_field_name, tool_calls = _tool_calls_from_message(tool_fields)
            tool_call_results = (
                ToolCallResults.model_validate(tool_calls.tool_call_results)
                if tool_calls is not None and tool_calls.tool_call_results is not None
                else None
            )

            # Retain the original reminder for cache-prefix reuse, but not on output-only events.
            user_content = adapter.format_user_message_content(
                signature, message, main_request=any(name in message for name in signature.input_fields)
            )
            if user_content:
                messages.append(user_message(user_content))

            start = len(messages)
            if adapter.use_native_function_calling and tool_calls is not None:
                content_signature = signature
                for name, field in signature.output_fields.items():
                    if field.annotation == ToolCalls or message.get(name) is None:
                        content_signature = content_signature.delete(name)

                content = (
                    adapter.format_assistant_message_content(content_signature, message)
                    if content_signature.output_fields
                    else ""
                )

                if tool_call_results is not None:
                    tool_call_ids = [tool_call.id for tool_call in tool_calls.tool_calls]
                    result_ids = [result.call_id for result in tool_call_results.tool_call_results]
                    if tool_call_ids != result_ids or not all(tool_call_ids):
                        tool_call_results = None

                if content or tool_call_results is not None:
                    parts = [TextPart(content)] if content else []
                    if tool_call_results is not None:
                        parts.extend(
                            ToolCallPart(
                                id=tool_call.id, name=tool_call.name, input=_serialize_for_prompt(tool_call.args),
                                continuation=tuple(continuation_from_dict(state) for state in tool_call.continuation),
                            )
                            for tool_call in tool_calls.tool_calls
                        )
                    messages.append(Message.assistant(parts))

                stop = len(messages)
                if tool_call_results is not None:
                    messages.append(Message.tool([
                        tool_result(
                            result.call_id, _tool_result_content(result.value), name=result.name, is_error=result.is_error
                        )
                        for result in tool_call_results.tool_call_results
                    ]))
            else:
                assistant_values = message
                if tool_call_field_name is not None and tool_call_results is not None:
                    assistant_values = dict(message)
                    assistant_values[tool_call_field_name] = tool_calls.model_copy(update={"tool_call_results": None})

                assistant_content = adapter.format_assistant_message_content(signature, assistant_values)
                if assistant_content:
                    messages.append(Message.assistant(assistant_content))
                stop = len(messages)
                if tool_call_results is not None:
                    content = adapter.format_user_message_content(
                        results_signature, {"tool_call_results": tool_call_results}
                    )
                    messages.append(user_message(content))
            if collect_native and record is not None:
                if _entry_native_candidate_ok(
                    record, tool_call_field_name, tool_calls, tool_call_results,
                    adapter.use_native_function_calling and tool_calls is not None,
                    messages[start:stop], messages[stop:], self._native_field_remap,
                ):
                    alternatives.append(_HistoryAlternative(start, stop, record))
                else:
                    logger.debug("native_history_tool_group_unverified turn=%d", index)
        return messages, tuple(alternatives)


def _entry_native_candidate_ok(record, tool_field, calls, results, native_tool, assistant, trailing, mapping):
    from dspy._vendor.lm15.serde import continuation_to_dict
    from dspy._vendor.lm15.types import ToolCallPart, ToolResultPart
    from dspy.adapters.types.tool import ToolCalls

    def native_key(part):
        return _typed_key((part.id, part.name, part.input, [continuation_to_dict(s) for s in part.continuation]))

    try:
        if any(message.role != "assistant" for message in assistant):
            return False
        saved = [part for part in record.message.parts if type(part) is ToolCallPart]
        if not saved:
            return not trailing and (calls is None or (not calls.tool_calls and results is None))
        if not native_tool or type(calls) is not ToolCalls or results is None:
            return False
        names = _history_field_mapping(record, mapping)
        fields = [names[name] for name, value in record.parsed_snapshot.items() if type(value) is ToolCalls]
        if fields != [tool_field] or any(type(p.id) is not str or not p.id or type(p.name) is not str or not p.name
                                         for p in saved):
            return False
        ids = [part.id for part in saved]
        if len(set(ids)) != len(ids) or len(assistant) != 1 or len(trailing) != 1 or trailing[0].role != "tool":
            return False
        expected = [native_key(part) for part in saved]
        public = [_typed_key((call.id, call.name, call.args, call.continuation)) for call in calls.tool_calls]
        emitted = [native_key(part) for part in assistant[0].parts if type(part) is ToolCallPart]
        if expected != public or expected != emitted:
            return False
        expected_results = [(part.id, part.name) for part in saved]
        if [(r.call_id, r.name) for r in results.tool_call_results] != expected_results:
            return False
        parts = trailing[0].parts
        return (
            len(parts) == len(saved) and all(type(p) is ToolResultPart for p in parts)
            and [(p.id, p.name, p.is_error) for p in parts]
            == [(r.call_id, r.name, r.is_error) for r in results.tool_call_results]
        )
    except Exception:
        return False


def _has_native_metadata(entry):
    value = entry.get(_NATIVE_RECORD_KEY)
    return type(value) is NativeRecord or _is_native_envelope(value)


def _ordinary_history_turn(message):
    return {key: value for key, value in message.items() if key != _NATIVE_RECORD_KEY}


def _tool_calls_from_message(message: dict[str, Any]) -> tuple[str | None, ToolCalls | None]:
    from dspy.adapters.types.tool import ToolCalls

    for name, value in message.items():
        if isinstance(value, ToolCalls) or (isinstance(value, dict) and "tool_calls" in value):
            return name, ToolCalls.model_validate(value)
    return None, None

def _history_record_for_entry(entry, *, signature=None, source_to_current=None):
    try:
        if type(entry) is not dict or (signature is not None and _NATIVE_RECORD_KEY in signature.fields):
            return None
        record = entry.get(_NATIVE_RECORD_KEY)
        if _is_native_envelope(record):
            restored = _restore_native_entry(entry)
            record = restored.get(_NATIVE_RECORD_KEY)
            entry = restored
        detached = _validate_history_record(record, entry, source_to_current=source_to_current)
        if detached is not None and signature is not None:
            names = _history_field_mapping(detached, source_to_current)
            if (
                not all(names[name] in signature.input_fields for name in detached.input_snapshot)
                or not all(names[name] in signature.output_fields for name in detached.parsed_snapshot)
            ):
                return None
        return detached
    except Exception:
        return None


def _public_projection_source(value):
    """Identify typed children hidden behind the fixed model serializers."""
    from dataclasses import fields

    from dspy._vendor.lm15.types import TokenLogprob, TopLogprob
    from dspy.adapters.types.reasoning import Reasoning
    from dspy.adapters.types.tool import ToolCallResults, ToolCalls

    kind = type(value)
    if kind is Reasoning:
        return value.content
    if kind is ToolCalls.ToolCall:
        return {"name": value.name, "args": value.args}
    if kind is ToolCalls:
        calls = []
        for call in value.tool_calls:
            item = {"id": call.id, "name": call.name, "args": call.args}
            if call.continuation:
                item["continuation"] = call.continuation
            calls.append(item)
        public = {"tool_calls": calls}
        if value.tool_call_results is not None:
            public["tool_call_results"] = value.tool_call_results
        return public
    if kind in (ToolCallResults, ToolCallResults.ToolCallResult, History):
        return {name: getattr(value, name) for name in kind.model_fields}
    if kind in (TokenLogprob, TopLogprob):
        return {item.name: getattr(value, item.name) for item in fields(kind)}
    return value


def _projected_set_matches(actual, saved, mode):
    if type(actual) is not list or len(actual) != len(saved):
        return False
    unmatched = set(range(len(actual)))
    for item in saved:
        matches = [index for index, value in enumerate(actual) if _projected_value_matches(value, item, mode)]
        if len(matches) != 1 or matches[0] not in unmatched:
            return False
        unmatched.remove(matches[0])
    return not unmatched


def _projected_value_matches(actual, saved, mode):
    """Verify handler output against a registered value's public projection."""
    if mode == "python" and _typed_key(actual) == _typed_key(saved):
        return True
    if mode == "json":
        if type(saved) is float and not isfinite(saved):
            return False
        if type(saved) is dict:
            if type(actual) is not dict or any(type(key) is not str for key in actual):
                return False
            keys = [next(iter(_public_adapter.dump_python({key: None}, mode="json"))) for key in saved]
            return len(set(keys)) == len(keys) and keys == list(actual) and all(
                _projected_value_matches(actual[key], value, mode)
                for key, value in zip(keys, saved.values(), strict=True)
            )
        if type(saved) in (list, tuple):
            return type(actual) is list and len(actual) == len(saved) and all(
                _projected_value_matches(left, right, mode) for left, right in zip(actual, saved, strict=True)
            )
        if type(saved) in (set, frozenset):
            return _projected_set_matches(actual, saved, mode)
    with _ordinary_history_serialization():
        projected = _public_adapter.dump_python(saved, mode=mode, warnings="error")
    if mode == "json":
        _canonical(projected)
        source = _public_projection_source(saved)
        if source is not saved:
            return _projected_value_matches(projected, source, mode) and _projected_value_matches(actual, source, mode)
    return _typed_key(actual) == _typed_key(projected)


def _restore_tool_results(value):
    from dspy.adapters.types.tool import ToolCallResults

    detached = _clone_fields(value)
    if type(detached) is not dict or detached.keys() != {"tool_call_results"}:
        return detached
    rows = detached["tool_call_results"]
    if type(rows) is not list or not all(
        type(row) is dict and row.keys() == {"call_id", "name", "value", "is_error"}
        and (row["call_id"] is None or type(row["call_id"]) is str)
        and type(row["name"]) is str and type(row["is_error"]) is bool
        for row in rows
    ):
        return detached
    typed = ToolCallResults.model_validate(detached)
    projection = _public_adapter.dump_python(typed, mode="json")
    return typed if _typed_key(projection) == _typed_key(detached) else detached


def _restored_public_row(entry, record, mode):
    """Return fresh public values only after proving the entire public projection."""
    from dspy.adapters.types.tool import ToolCalls

    saved = {**record.input_snapshot, **record.parsed_snapshot}
    if type(entry) is not dict or entry.keys() != saved.keys():
        return None
    restored = {}
    for name, actual in entry.items():
        expected = saved[name]
        if (
            name in record.parsed_snapshot and type(expected) is ToolCalls
            and expected.tool_call_results is None and type(actual) is ToolCalls
            and _tool_output_matches(actual, expected)
        ):
            restored[name] = _clone_fields(actual)
            continue
        if (
            name in record.parsed_snapshot and type(expected) is ToolCalls
            and expected.tool_call_results is None and type(actual) is dict
            and actual.get("tool_call_results") is not None
        ):
            original_calls = {key: value for key, value in actual.items() if key != "tool_call_results"}
            if not _projected_value_matches(original_calls, expected, mode):
                return None
            results = _restore_tool_results(actual["tool_call_results"])
            candidate = _clone_fields(expected.model_copy(update={"tool_call_results": results}))
            # This compares the ordinary result representation as well as the calls.
            if not _projected_value_matches(actual, candidate, mode):
                return None
            restored[name] = candidate
            continue
        if not _projected_value_matches(actual, expected, mode):
            return None
        restored[name] = _clone_fields(expected)
    return restored


def _restore_native_entry(entry):
    try:
        envelope = entry.get(_NATIVE_RECORD_KEY)
        if not _is_native_envelope(envelope):
            return entry
        record = _decode_record(envelope)
        if record is None:
            return entry
        ordinary = _ordinary_history_turn(entry)
        for mode in ("python", "json"):
            try:
                restored = _restored_public_row(ordinary, record, mode)
                if restored is not None:
                    candidate = {**restored, _NATIVE_RECORD_KEY: record}
                    if _validate_history_record(record, candidate) is not None:
                        return candidate
            except Exception:
                continue
    except Exception:
        pass
    return entry


def _serialize_native_entries(messages):
    """Keep native-looking values out of the ordinary handler and its fallback."""
    ordinary = []
    pending = {}
    for index, entry in enumerate(messages):
        value = entry.get(_NATIVE_RECORD_KEY)
        if type(value) is not NativeRecord and not _is_native_envelope(value):
            ordinary.append(entry)
            continue
        ordinary.append(_ordinary_history_turn(entry))
        try:
            detached = _history_record_for_entry(entry)
            envelope = _encode_record(detached) if detached is not None else None
            if envelope is not None:
                pending[index] = (detached, envelope)
                continue
            if _is_native_envelope(value) and _decode_record(value) is None and _json_tree(value):
                _canonical(value)
                pending[index] = (None, _clone_fields(value))
                continue
        except Exception:
            pass
        logger.debug("native_history_serialization_unverified turn=%d", index)
    return ordinary, pending


def _filter_native_pending(pending, source_length, info):
    """Emit complete envelopes only when Pydantic's filters retain them."""
    if not pending or (info.include is None and info.exclude is None):
        return pending
    try:
        probe = [{} for _ in range(source_length)]
        for index, (_, envelope) in pending.items():
            probe[index][_NATIVE_RECORD_KEY] = envelope
        selected = _metadata_filter_adapter.dump_python(
            probe, mode="python", include=info.include, exclude=info.exclude, warnings="error",
        )
        if type(selected) is not list or len(selected) != source_length:
            return {}
        return {
            index: (record, envelope)
            for index, (record, envelope) in pending.items()
            if type(selected[index]) is dict
            and _NATIVE_RECORD_KEY in selected[index]
            and _typed_key(selected[index][_NATIVE_RECORD_KEY]) == _typed_key(envelope)
        }
    except Exception:
        return {}


def _splice_native_entries(result, ordinary, pending, mode):
    if type(result) is not list or len(result) != len(ordinary):
        return result
    for index, (record, envelope) in pending.items():
        entry = result[index]
        if type(entry) is not dict or entry.keys() != ordinary[index].keys():
            continue
        try:
            if record is None or _restored_public_row(entry, record, mode) is not None:
                result[index] = {**entry, _NATIVE_RECORD_KEY: envelope}
                continue
        except Exception:
            pass
        logger.debug("native_history_projection_unverified turn=%d", index)
    return result
