from dataclasses import replace

import pytest

import dspy
from dspy.adapters.types.tool import ToolCallResults, ToolCalls
from dspy.lm15 import ContinuationState, DataPart, Message, Request, TextPart, ThinkingPart, ToolCallPart
from dspy.primitives._native_history import (
    _assemble_history_request,
    _HistoryAlternative,
    _PreparedHistory,
    _rebase_associations,
    _seal_associations,
)
from dspy.primitives.native_record import _NATIVE_RECORD_KEY, _message_key
from tests.adapters.test_native_history_codec import entry_for


def test_equivalent_ordinary_and_exact_positioned_assistants():
    first = entry_for()
    state = ContinuationState("gemini", "thought_signature", {"value": "hidden-native-marker"})
    saved = Message.assistant([ThinkingPart("", continuation=(state,)), TextPart("saved"), DataPart({"n": 1})])
    second = {**first, _NATIVE_RECORD_KEY: replace(first[_NATIVE_RECORD_KEY], message=saved)}
    history = dspy.History.model_validate_json(dspy.History(messages=[first, second]).model_dump_json())
    plain = dspy.History(messages=[{k: v for k, v in first.items() if k != _NATIVE_RECORD_KEY}] * 2)
    signature = dspy.Signature("question -> answer: dict")
    adapter = dspy.ChatAdapter()
    ordinary, alternatives = history._format_with_native(adapter, signature, validation_signature=signature)
    assert ordinary == history.format(adapter, signature) == plain.format(adapter, signature)
    assert [(a.start, a.stop) for a in alternatives] == [(1, 2), (3, 4)]
    assert _message_key(alternatives[1].record.message) == _message_key(saved)
    assert alternatives[0].record.message != alternatives[1].record.message
    base = Request("test/model", ordinary)
    handoff = _PreparedHistory(base, _seal_associations(base.messages, alternatives))
    mixed = _assemble_history_request(handoff, {1})
    assert mixed.messages[:3] == base.messages[:3]
    assert _message_key(mixed.messages[3]) == _message_key(saved)
    assert mixed.messages[3] is not alternatives[1].record.message
    assert _assemble_history_request(handoff, set()) is base
    assert _assemble_history_request(handoff, {True}) is None
    assert _assemble_history_request(handoff, {2}) is None
    assert "hidden-native-marker" not in str(ordinary)
    assert history.messages[1][_NATIVE_RECORD_KEY].is_intact()


def test_empty_assistant_ranges_keep_order_and_map_exactly():
    entry = entry_for()
    history = dspy.History(messages=[entry])
    adapter = dspy.ChatAdapter(use_native_function_calling=True)
    # A genuine empty renderer is reached in the native branch when only an empty/default tool field survives.
    record = replace(entry[_NATIVE_RECORD_KEY], parsed_snapshot={"answer": ToolCalls(tool_calls=[])})
    history = dspy.History(messages=[{**entry, "answer": ToolCalls(tool_calls=[]), _NATIVE_RECORD_KEY: record}])
    signature = dspy.Signature({"question": (str, dspy.InputField()), "answer": (ToolCalls, dspy.OutputField())})
    ordinary, ranges = history._format_with_native(adapter, signature, validation_signature=signature)
    assert len(ordinary) == 1
    alt, = ranges
    assert (alt.start, alt.stop) == (1, 1)
    later = replace(record, message=Message.assistant("later"))
    baseline = (*ordinary, Message.user("next"))
    associations = _seal_associations(baseline, [alt, _HistoryAlternative(1, 1, later)])
    prefix = Message.developer("separate prefix")
    mapped = _rebase_associations(associations, (prefix, *baseline), (1, 2, 3))
    req = Request("test/model", mapped.messages)
    prepared = _PreparedHistory(req, mapped)
    assert _assemble_history_request(prepared, {0, 1}).messages == (
        prefix, ordinary[0], record.message, later.message, baseline[-1],
    )
    assert _assemble_history_request(prepared, {1}).messages == (prefix, ordinary[0], later.message, baseline[-1])


@pytest.mark.parametrize("change", ["valid", "missing", "duplicate", "order", "name", "id", "args", "continuation", "surplus", "text-only"])
def test_native_tool_group_proof_preserves_ordinary_results(change):
    prim = entry_for()
    state = ContinuationState("gemini", "thought_signature", {"value": "synthetic-tool"})
    parts = [
        ToolCallPart("a", "lookup", {"x": 1}, continuation=(state,)),
        ToolCallPart("b", "lookup", {"x": 2}),
    ]
    calls = ToolCalls.from_dict_list([
        {"id": "a", "name": "lookup", "args": {"x": 1}, "continuation": [
            {"provider": "gemini", "kind": "thought_signature", "data": {"value": "synthetic-tool"}},
        ]},
        {"id": "b", "name": "lookup", "args": {"x": 2}},
    ])
    record = replace(prim[_NATIVE_RECORD_KEY], message=Message.assistant([ThinkingPart(""), *parts]),
                     parsed_snapshot={"answer": calls})
    results = ToolCallResults.from_tool_calls_and_values(calls, [{"nested": [1]}, "failed"], [False, True])
    if change == "missing":
        results.tool_call_results.pop()
    elif change == "duplicate":
        results.tool_call_results[1] = results.tool_call_results[0].model_copy()
    elif change == "surplus":
        results.tool_call_results.append(results.tool_call_results[0].model_copy(update={"call_id": "foreign"}))
    elif change == "order":
        results.tool_call_results.reverse()
    elif change == "name":
        results.tool_call_results[0].name = "other"
    elif change == "id":
        results.tool_call_results[0].call_id = "foreign"
    public = calls.model_copy(deep=True, update={"tool_call_results": results})
    if change == "args":
        public.tool_calls[0].args["x"] = True
    if change == "continuation":
        public.tool_calls[0].continuation[0]["data"]["value"] = "changed"
    row = {"question": "First", "answer": public}
    history = dspy.History(messages=[{**row, _NATIVE_RECORD_KEY: record}])
    adapter = dspy.ChatAdapter(use_native_function_calling=change != "text-only")
    signature = dspy.Signature({"question": (str, dspy.InputField()), "answer": (ToolCalls, dspy.OutputField())})
    ordinary, ranges = history._format_with_native(adapter, signature, validation_signature=signature)
    assert ordinary == dspy.History(messages=[row]).format(adapter, signature)
    if change == "valid":
        alt, = ranges
        assert (alt.start, alt.stop) == (1, 2)
        assert [p.id for p in ordinary[2].parts] == ["a", "b"]
        assert [p.is_error for p in ordinary[2].parts] == [False, True]
        assert _message_key(alt.record.message) == _message_key(record.message)
    else:
        assert not ranges



def test_range_integrity_and_optional_rebase_failure():
    record = entry_for()[_NATIVE_RECORD_KEY]
    second = replace(record, message=Message.assistant("second"))
    request = Request("test/model", [Message.assistant("earlier"), Message.assistant([DataPart({"value": 1})])])
    invalid = record.clone_if_intact()
    invalid.parsed_snapshot["answer"]["nested"].append(2)
    good = _HistoryAlternative(1, 2, second)
    for bad in (_HistoryAlternative(True, 1, record), _HistoryAlternative(0, 3, record),
                _HistoryAlternative(0, 2, record)):
        assert _seal_associations(request.messages, (bad, good)) is None
    proof = _seal_associations(request.messages, (_HistoryAlternative(0, 1, invalid), good))
    assert [(a.start, a.stop) for a in proof.alternatives] == [(1, 2)]
    assert _rebase_associations(proof, request.messages, (0, 2, 1)) is None
    prepared = _PreparedHistory(request, proof)
    assert _assemble_history_request(prepared, {-1}) is None
    clone = _assemble_history_request(prepared, {0})
    assert clone.messages[1] == second.message and clone.messages[1] is not proof.alternatives[0].record.message
    assert second.is_intact() and record.is_intact()
    request.messages[1].parts[0].value["value"] = 2
    assert _assemble_history_request(prepared, {0}) is None
    assert _assemble_history_request(prepared, set()) is None
    fresh = Request("test/model", [Message.assistant("ordinary")])
    proof = _seal_associations(fresh.messages, (_HistoryAlternative(0, 1, record),))
    proof.alternatives[0].record.parsed_snapshot["answer"]["nested"].append(3)
    assert _assemble_history_request(_PreparedHistory(fresh, proof), {0}) is None
    assert record.is_intact()



def test_tool_shaped_application_field_cannot_donate_group_eligibility():
    prim = entry_for()
    saved_calls = ToolCalls.from_dict_list([{"id": "id", "name": "lookup", "args": {}}])
    unrelated = {"tool_calls": [{"id": "id", "name": "lookup", "args": {}}],
                 "tool_call_results": {"tool_call_results": [{"call_id": "id", "name": "lookup", "value": "foreign"}]}}
    record = replace(prim[_NATIVE_RECORD_KEY],
                     message=Message.assistant([ToolCallPart("id", "lookup", {})]),
                     input_snapshot={"question": "First", "application": unrelated},
                     parsed_snapshot={"answer": saved_calls})
    row = {**record.input_snapshot, **record.parsed_snapshot}
    signature = dspy.Signature({"question": (str, dspy.InputField()), "application": (dict, dspy.InputField()),
                                "answer": (ToolCalls, dspy.OutputField())})
    adapter = dspy.ChatAdapter(use_native_function_calling=True)
    candidate = dspy.History(messages=[{**row, _NATIVE_RECORD_KEY: record}])
    ordinary, alternatives = candidate._format_with_native(adapter, signature, validation_signature=signature)
    assert ordinary == dspy.History(messages=[row]).format(adapter, signature)
    assert any(message.role == "tool" for message in ordinary)
    assert alternatives == ()
