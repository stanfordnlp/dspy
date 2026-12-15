import json
from copy import deepcopy
from dataclasses import replace
from importlib import import_module

import pytest
from pydantic import BaseModel
from pydantic_core import PydanticSerializationError

import dspy
from dspy.adapters.types.history import _history_record_for_entry
from dspy.adapters.types.tool import ToolCallResults, ToolCalls
from dspy.adapters.utils import _serialize_for_prompt
from dspy.lm15 import Message
from dspy.primitives.native_record import _NATIVE_RECORD_KEY as KEY
from dspy.primitives.native_record import NativeRecord, _typed_key, _validate_history_record
from dspy.primitives.repl_types import REPLVariable
from tests.predict.test_native_prediction import run_prediction

history_module = import_module("dspy.adapters.types.history")


def entry_for(question="First"):
    return run_prediction(question).to_history_entry(inputs={"question": question})


def loads(history, mode):
    if mode == "python":
        return dspy.History.model_validate(history.model_dump())
    if mode == "json-object":
        return dspy.History.model_validate(json.loads(json.dumps(history.model_dump(mode="json"))))
    return dspy.History.model_validate_json(history.model_dump_json())


@pytest.mark.parametrize("mode", ["python", "json-object", "json-text"])
def test_real_prediction_restores_typed_values_and_ownership(mode):
    value = {
        "tuple": (b"abc", True), "set": {"a", "b"}, "frozen": frozenset({"x", "y"}),
        7: {"z": -0.0},
        "model": dspy.Reasoning(content="typed"),
        "history": dspy.History(messages=[{"original": "ordinary"}]),
    }
    entry = entry_for(value)
    history = dspy.History(messages=[entry])
    restored = loads(history, mode)
    actual = restored.messages[0]
    assert actual[KEY] is not entry[KEY] and actual[KEY]._integrity == entry[KEY]._integrity
    assert _typed_key(actual["question"]) == _typed_key(value)
    assert actual["question"] is not actual[KEY].input_snapshot["question"]
    assert actual["question"] is not value
    assert _history_record_for_entry(actual)._integrity == entry[KEY]._integrity
    actual["question"]["tuple"] = ["abc", True]
    assert _history_record_for_entry(actual) is None
    assert _history_record_for_entry(history.messages[0]) is not None


@pytest.mark.parametrize("edit", ["missing", "surplus", "nested", "type", "order"])
def test_edit_rejects_loading_or_serializing_without_overwriting(edit):
    history = dspy.History(messages=[entry_for({"a": [1, 2], "b": True})])
    raw = history.model_dump(mode="json")["messages"][0]
    ordinary = {key: value for key, value in raw.items() if key != KEY}
    if edit == "missing":
        del ordinary["answer"]
    elif edit == "surplus":
        ordinary["extra"] = "as supplied"
    elif edit == "nested":
        ordinary["question"]["a"] = [2, 1]
    elif edit == "type":
        ordinary["question"]["b"] = 1
    else:
        ordinary["question"] = dict(reversed(list(ordinary["question"].items())))
    incoming = {**ordinary, KEY: raw[KEY]}
    candidate = dspy.History(messages=[incoming])
    assert candidate.messages[0] == incoming
    assert _history_record_for_entry(candidate.messages[0]) is None
    assert candidate.model_dump(mode="json")["messages"] == [ordinary]

    mutated = history.model_copy(update={"messages": [incoming]})
    assert _history_record_for_entry(mutated.messages[0]) is None
    assert mutated.model_dump(mode="json")["messages"] == [ordinary]


def test_mixed_history_invalid_metadata_and_optional_error(caplog, monkeypatch):
    one = entry_for()
    two = entry_for("Second")
    bad = {"type": "dspy-native-record", "version": 300, "opaque": "synthetic-hidden"}
    ordinary = {"question": "old", "answer": {"nested": [2]}, KEY: {"legacy": True}}
    history = dspy.History(messages=[one, {**ordinary, KEY: bad}, two, ordinary])
    original = history_module._encode_record

    def fail_first(record):
        if record.input_snapshot["question"] == "First":
            raise RuntimeError("synthetic-hidden")
        return original(record)

    monkeypatch.setattr(history_module, "_encode_record", fail_first)
    with caplog.at_level("DEBUG", logger=history_module.__name__):
        dumped = history.model_dump(mode="json")["messages"]
    assert KEY not in dumped[0] and dumped[1][KEY] == bad and dumped[3] == ordinary
    assert isinstance(dspy.History(messages=dumped).messages[2][KEY], NativeRecord)
    assert "synthetic-hidden" not in caplog.text
    assert "native_history_serialization_unverified turn=0" in caplog.text
    adapter = dspy.ChatAdapter()
    signature = dspy.Signature("question -> answer: dict")
    assert "synthetic-hidden" not in str(history.format(adapter, signature))


@pytest.mark.parametrize("question", [b"\xff", {"first": {"x": float("inf")}}, {1: "a", "1": "b"}])
def test_unverified_json_projection_preserves_in_memory_record(question):
    # Acquire a real protected message, then isolate the public JSON projection edge.
    prim = entry_for()
    record = replace(prim[KEY], input_snapshot={"question": question})
    entry = {**prim, "question": question, KEY: record}
    history = dspy.History(messages=[entry])
    assert _validate_history_record(record, entry) is not None
    if type(question) is bytes:
        ordinary = dspy.History(messages=[{k: v for k, v in entry.items() if k != KEY}])
        for value in (ordinary, history):
            with pytest.raises(PydanticSerializationError, match="invalid utf-8"):
                value.model_dump(mode="json")
    else:
        assert KEY not in history.model_dump(mode="json")["messages"][0]
    assert history.messages[0][KEY] is record and record.is_intact()


def test_unregistered_model_keeps_in_memory_record():
    class Ordinary(BaseModel):
        count: int

    entry = entry_for(Ordinary(count=2))
    history = dspy.History(messages=[entry])
    assert _history_record_for_entry(history.messages[0]) is not None
    assert history.model_dump(mode="json")["messages"][0] == {"question": {"count": 2}, "answer": {"nested": [1]}}


@pytest.mark.parametrize("mode", ["python", "json-object", "json-text"])
def test_enriched_tool_calls_round_trip(mode):
    prim = entry_for()
    call = ToolCalls.ToolCall(name="lookup", args={"q": "x", "nested": {"items": [1]}}, id="call-1", continuation=[{
        "provider": "gemini", "kind": "thought_signature", "data": {"value": "opaque-synthetic"},
    }])
    original = ToolCalls(tool_calls=[call])
    record = replace(prim[KEY], parsed_snapshot={"answer": original})
    results = ToolCallResults.from_tool_calls_and_values(original, [{"ok": True}], [True])
    public = deepcopy(original).model_copy(update={"tool_call_results": results})
    entry = {**prim, "answer": public, KEY: record}
    history = dspy.History(messages=[entry])
    restored = loads(history, mode).messages[0]
    assert restored[KEY]._integrity == record._integrity
    assert restored[KEY].parsed_snapshot["answer"].tool_call_results is None
    restored_results = ToolCallResults.model_validate(restored["answer"].tool_call_results)
    assert restored_results == results
    assert _typed_key(restored["answer"].tool_calls) == _typed_key(original.tool_calls)
    saved = restored[KEY]
    protected = saved.parsed_snapshot["answer"]
    assert restored["answer"].tool_calls[0].args["nested"]["items"] is not protected.tool_calls[0].args["nested"]["items"]
    assert protected.tool_call_results is None
    assert restored["answer"].tool_calls[0].continuation[0] is not protected.tool_calls[0].continuation[0]
    assert _history_record_for_entry(restored) is not None
    protected_before = _typed_key(protected)
    restored["answer"].tool_calls[0].args["q"] = "edited"
    assert saved.is_intact() and _typed_key(protected) == protected_before
    assert _history_record_for_entry(restored) is None


def test_remap_composition_collision_and_persistence_boundary():
    entry = entry_for()
    original = dspy.History(messages=[entry])
    remapped = original._remap_fields({"question": "query"})._remap_fields({"query": "prompt", "answer": "final"})
    source_map = remapped._native_field_remap
    assert (source_map["question"], source_map["answer"]) == ("prompt", "final")
    assert original._native_field_remap == {}
    mapped_entry = remapped.messages[0]
    assert _history_record_for_entry(mapped_entry, source_to_current=source_map) is not None
    assert _history_record_for_entry(mapped_entry, source_to_current={"question": "final", "answer": "final"}) is None
    assert KEY not in remapped.model_dump()["messages"][0]
    assert "_native_field_remap" not in remapped.model_dump()
    assert KEY not in original._remap_fields({"question": "answer"}).messages[0]
    assert original._remap_fields({"question": KEY}).messages[0][KEY] == "First"


def test_nested_history_ordinary_rendering_and_program_state():
    value = dspy.History(messages=[entry_for()])
    assert KEY in value.model_dump()["messages"][0]
    assert KEY not in REPLVariable.from_value("nested", value).format()
    signature = dspy.Signature("question -> answer")
    for adapter in (dspy.ChatAdapter(), dspy.JSONAdapter(), dspy.XMLAdapter()):
        messages = adapter.format(
            signature, demos=[{"question": {"nested": value}, "answer": "done"}],
            inputs={"question": {"nested": value}},
        ).messages
        assert KEY not in str(messages)
    predictor = dspy.Predict(signature)
    predictor.demos = [dspy.Example(question=value, answer="done")]
    saved = predictor.dump_state()
    assert KEY not in json.dumps(saved)
    assert dspy.Predict(signature).load_state(saved).demos[0]["question"] == {"messages": [
        {"question": "First", "answer": {"nested": [1]}},
    ]}


@pytest.mark.parametrize("hook", ["_decode_record", "_restored_public_row"])
def test_optional_restoration_error_keeps_ordinary_values(monkeypatch, hook):
    history = dspy.History(messages=[entry_for()])
    raw = history.model_dump(mode="json")

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic")

    monkeypatch.setattr(history_module, hook, fail)
    loaded = dspy.History.model_validate(raw)
    assert loaded.messages == raw["messages"]
    assert _history_record_for_entry(loaded.messages[0]) is None


def test_interrupt_in_optional_encoding_propagates(monkeypatch):
    history = dspy.History(messages=[entry_for()])

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(history_module, "_encode_record", interrupt)
    with pytest.raises(KeyboardInterrupt):
        history._serialize_messages(history.messages, lambda messages: messages, None)


def test_invalid_message_record_kept_out_of_dump():
    entry = entry_for()
    record = replace(entry[KEY], message=Message.user("invalid role"))
    history = dspy.History(messages=[{**entry, KEY: record}])
    assert KEY not in history.model_dump()["messages"][0]

# Task 4.1 minimal reproductions (must fail on the submitted Task 4 implementation).
def _task_4_1_enriched_tool_entry():
    prim = entry_for()
    call = ToolCalls.ToolCall(
        name="lookup", args={"nested": [1]}, id="call-task-4-1",
        continuation=[{"provider": "gemini", "kind": "thought_signature", "data": {"value": "opaque-task-4-1"}}],
    )
    original = ToolCalls(tool_calls=[call])
    record = replace(prim[KEY], parsed_snapshot={"answer": original})
    results = ToolCallResults.from_tool_calls_and_values(original, [{"ok": True}], [False])
    public = deepcopy(original).model_copy(update={"tool_call_results": results})
    return dspy.History(messages=[{**prim, "answer": public, KEY: record}]), record


@pytest.mark.parametrize("mode", ["json-object", "json-text"])
def test_task_4_1_public_enriched_tool_output_is_independently_owned(mode):
    source, original_record = _task_4_1_enriched_tool_entry()
    restored = loads(source, mode).messages[0]
    saved = restored[KEY]
    public = restored["answer"]
    protected = saved.parsed_snapshot["answer"]
    assert saved._integrity == original_record._integrity and saved.is_intact()
    assert _history_record_for_entry(restored) is not None
    assert public is not protected
    assert public.tool_calls is not protected.tool_calls
    assert public.tool_calls[0] is not protected.tool_calls[0]
    assert public.tool_calls[0].args is not protected.tool_calls[0].args
    assert public.tool_calls[0].continuation is not protected.tool_calls[0].continuation
    protected_before = _typed_key(protected)
    public.tool_calls[0].args["nested"].append(99)
    assert _typed_key(protected) == protected_before
    assert saved.is_intact()
    assert _history_record_for_entry(restored) is None


@pytest.mark.parametrize("dump", ["python", "json", "json-text"])
@pytest.mark.parametrize("filtering", [
    {"exclude": {"messages": {0: {KEY}}}},
    {"include": {"messages": {"__all__": {"question", "answer"}}}},
])
def test_task_4_1_native_envelope_respects_explicit_history_filters(dump, filtering):
    history, _ = _task_4_1_enriched_tool_entry()
    if dump == "python":
        result = history.model_dump(**filtering)
    elif dump == "json":
        result = history.model_dump(mode="json", **filtering)
    else:
        result = json.loads(history.model_dump_json(**filtering))
    assert KEY not in result["messages"][0]


def test_task_4_1_invalid_native_envelope_does_not_leak_from_repr_fallback():
    bad = {"type": "dspy-native-record", "version": 99, "opaque": "SYNTHETIC_TASK_4_1_SECRET"}
    history = dspy.History(messages=[{"question": "q", "answer": "a", KEY: bad}])
    rendered = _serialize_for_prompt({"history": history, "other": b"\xff"})
    assert isinstance(rendered, str)
    assert "SYNTHETIC_TASK_4_1_SECRET" not in rendered
    assert KEY not in rendered


@pytest.mark.parametrize("mutation", ["arguments", "continuation", "protected", "results"])
def test_task_4_1_mutation_boundaries(mutation):
    history, _ = _task_4_1_enriched_tool_entry()
    raw = history.model_dump(mode="json")
    left, right = [dspy.History.model_validate(raw).messages[0] for _ in range(2)]
    saved = left[KEY]
    protected = saved.parsed_snapshot["answer"]
    public = left["answer"]
    seal = saved._integrity
    assert _history_record_for_entry(left) is not None
    assert right[KEY]._integrity == seal
    if mutation == "protected":
        before = _typed_key(public)
        protected.tool_calls[0].args["nested"].append(2)
        assert _typed_key(public) == before and not saved.is_intact()
    else:
        before = _typed_key(protected)
        if mutation == "arguments":
            public.tool_calls[0].args["new"] = {"added": True}
        elif mutation == "continuation":
            public.tool_calls[0].continuation[0]["data"]["value"] = "changed"
        else:
            public.tool_call_results.tool_call_results[0].value["ok"] = False
        assert _typed_key(protected) == before and saved.is_intact()
    assert (_history_record_for_entry(left) is not None) == (mutation == "results")
    assert right[KEY].is_intact() and _history_record_for_entry(right) is not None
    assert _typed_key(right["answer"]) == _typed_key(dspy.History.model_validate(raw).messages[0]["answer"])


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_task_4_1_checked_clone_failure(monkeypatch, error):
    history, _ = _task_4_1_enriched_tool_entry()
    raw = history.model_dump(mode="json")
    original = history_module._clone_fields

    def fail(value):
        if type(value) is ToolCalls and value.tool_call_results is not None:
            raise error("synthetic")
        return original(value)

    monkeypatch.setattr(history_module, "_clone_fields", fail)
    if error is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            dspy.History.model_validate(raw)
    else:
        restored = dspy.History.model_validate(raw).messages[0]
        assert restored == raw["messages"][0]
        assert _history_record_for_entry(restored) is None


@pytest.mark.parametrize("mode", ["python", "json", "json-text"])
@pytest.mark.parametrize(("filters", "retained"), [
    ({}, {0, 1, 2}),
    ({"exclude": {-2: {KEY}}}, {0, 1}),
    ({"include": {"__all__": {"question": True, "answer": True, KEY: True}}}, {0, 1, 2}),
    ({"exclude": {0: {KEY: {"integrity"}}, 2: {KEY: {"opaque"}}}}, {1}),
    ({"include": {"__all__": {"question": True, "answer": True, KEY: {"type"}}}}, set()),
    ({"exclude": {0: {"question"}}}, {1, 2}),
    ({"include": {1, 2, 3}}, set()),
    ({"exclude": {"__all__": {KEY: {"opaque"}}, 0: {KEY: True}}}, {1}),
    ({"include": {"__all__": True}, "exclude": {-3: {KEY: True}}}, {0, 2}),
])
def test_task_4_1_atomic_filter_and_row_association(mode, filters, retained):
    first = entry_for()
    second = {**first, KEY: replace(first[KEY], message=Message.assistant("distinct assistant part"))}
    bad = {"type": "dspy-native-record", "version": 99, "opaque": "marker"}
    legacy = {"tag": "ordinary", "other": 1}
    plain = {k: v for k, v in first.items() if k != KEY}
    history = dspy.History(messages=[first, second, {**plain, KEY: bad}, {**plain, KEY: legacy}])
    values = history.model_dump()["messages"]
    baseline = dspy.History(messages=[plain, plain, plain, {**plain, KEY: legacy}])
    kwargs = {key: {"messages": spec} for key, spec in filters.items()}

    def dump(value):
        if mode == "json-text":
            return json.loads(value.model_dump_json(**kwargs))
        return value.model_dump(mode=mode, **kwargs)

    actual = dump(history)["messages"]
    expected = dump(baseline)["messages"]
    for index in retained:
        expected[index][KEY] = values[index][KEY]
    assert actual == expected
    restored = dspy.History(messages=actual)
    for index in retained & {0, 1}:
        assert restored.messages[index][KEY]._integrity == history.messages[index][KEY]._integrity
    assert history.model_dump()["messages"] == values


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_task_4_1_optional_probe_and_scope(monkeypatch, error):
    history = dspy.History(messages=[entry_for()])
    plain = dspy.History(messages=[{"question": "First", "answer": {"nested": [1]}}])

    class Probe:
        def dump_python(self, *args, **kwargs):
            raise error("synthetic")

    monkeypatch.setattr(history_module, "_metadata_filter_adapter", Probe())
    if error is KeyboardInterrupt:
        with pytest.raises(PydanticSerializationError) as caught:
            history.model_dump(include={"messages": {"__all__": {"question", "answer", KEY}}})
        assert isinstance(caught.value.__cause__, KeyboardInterrupt)
    else:
        assert history.model_dump(include={"messages": {"__all__": {"question", "answer", KEY}}}) == plain.model_dump()
    with history_module._ordinary_history_serialization():
        with pytest.raises(KeyboardInterrupt), history_module._ordinary_history_serialization():
            raise KeyboardInterrupt
        assert history_module._ordinary_history_dump.get()
        assert history.model_dump() == plain.model_dump()
    assert not history_module._ordinary_history_dump.get()
    assert KEY in history.model_dump()["messages"][0]


@pytest.mark.parametrize("kind", ["malformed", "edited", "typed"])
def test_task_4_1_framework_representations(kind):
    from dspy.adapters.base import _tool_result_content
    from dspy.adapters.utils import serialize_for_json

    entry = entry_for()
    valid = dspy.History(messages=[entry])
    raw = valid.model_dump()["messages"][0][KEY]
    marker = "opaque-fallback-marker"
    if kind == "malformed":
        entry[KEY] = {"type": "dspy-native-record", "version": 99, "opaque": marker}
    elif kind == "edited":
        entry = {**entry, "question": "edited", KEY: raw}
    plain = {key: value for key, value in entry.items() if key != KEY}
    history, ordinary = dspy.History(messages=[entry]), dspy.History(messages=[plain])

    class Wrapper(BaseModel):
        history: dspy.History

    saved = history.model_dump()
    stored = history.messages[0][KEY]
    for build in (lambda v: v, lambda v: [v], lambda v: {"history": v}, lambda v: Wrapper(history=v)):
        assert repr(build(history)) == repr(build(ordinary))
        assert str(build(history)) == str(build(ordinary))
    for build in (lambda v: v, lambda v: [v], lambda v: (v,), lambda v: Wrapper(history=v)):
        payload = {"history": build(history), "other": b"\xff"}
        comparison = {"history": build(ordinary), "other": b"\xff"}
        assert isinstance(serialize_for_json(payload), str)
        assert _serialize_for_prompt(payload) == _serialize_for_prompt(comparison)
        assert _serialize_for_prompt(build(history)) == _serialize_for_prompt(build(ordinary))
    sig = dspy.Signature("question -> answer")
    for adapter in (dspy.ChatAdapter(), dspy.JSONAdapter(), dspy.XMLAdapter()):
        assert adapter.format(sig, [], {"question": [history]}).messages == adapter.format(
            sig, [], {"question": [ordinary]},
        ).messages
    assert _tool_result_content({"history": history}) == _tool_result_content({"history": ordinary})
    assert REPLVariable.from_value("value", history).format() == REPLVariable.from_value("value", ordinary).format()
    assert history.messages[0][KEY] is stored
    assert history.model_dump() == saved
    assert marker not in repr(history) and KEY not in repr(history)


def test_task_4_1_typed_enrichment_and_nested_history_filtering():
    history, _ = _task_4_1_enriched_tool_entry()
    row = history.messages[0]
    raw = history.model_dump()["messages"][0][KEY]
    restored = dspy.History(messages=[{**row, KEY: raw}]).messages[0]
    assert _typed_key(restored["answer"]) == _typed_key(row["answer"])
    assert restored["answer"].tool_calls[0].args is not row["answer"].tool_calls[0].args
    assert restored["answer"].tool_calls[0].args is not restored[KEY].parsed_snapshot["answer"].tool_calls[0].args
    assert _history_record_for_entry(restored) is not None
    legacy = {"present": 1, "remove": 2}
    outer = dspy.History(messages=[{"question": history, KEY: legacy}])
    filters = {"exclude": {"messages": {0: {KEY: {"remove"}}}}}
    ordinary_inner = {key: value for key, value in history.model_dump()["messages"][0].items() if key != KEY}
    expected = {"messages": [{"question": {"messages": [ordinary_inner]}, KEY: {"present": 1}}]}
    assert outer.model_dump(**filters) == expected
    assert repr(outer).count(KEY) == 1
    assert history.model_dump()["messages"][0][KEY] == raw
