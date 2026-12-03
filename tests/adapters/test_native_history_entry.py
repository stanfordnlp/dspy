import json
from types import SimpleNamespace

import pytest
from pydantic import PydanticUserError

import dspy
from dspy.primitives.native_record import _NATIVE_RECORD_KEY as KEY
from dspy.primitives.repl_types import REPLEntry, build_repl_event
from tests.predict.test_native_prediction import run_prediction


def test_ordinary_history_projection_and_remap():
    pred = run_prediction()
    entry = pred.to_history_entry(inputs={"question": "First"})
    history = dspy.History(messages=[entry])
    ordinary = dspy.History(messages=[{"question": "First", "answer": pred.answer}])
    record = entry[KEY]
    adapter = dspy.ChatAdapter()
    signature = dspy.Signature("question -> answer: dict")
    assert history.messages[0][KEY] is record
    assert history.format(adapter, signature) == ordinary.format(adapter, signature)
    for mode in ("python", "json"):
        dumped = history.model_dump(mode=mode)
        assert {key: val for key, val in dumped["messages"][0].items() if key != KEY} == ordinary.model_dump(
            mode=mode,
        )["messages"][0]
        restored = dspy.History.model_validate(dumped).messages[0][KEY]
        assert restored is not record and restored._integrity == record._integrity
    assert dspy.History.model_validate_json(history.model_dump_json()).messages[0][KEY]._integrity == record._integrity
    remapped = history._remap_fields({"question": "query", KEY: "ignored"})
    assert remapped.messages[0][KEY] is record and remapped.messages[0]["query"] == "First"
    assert record.input_snapshot == {"question": "First"}
    assert history._remap_fields({"question": KEY}).messages[0][KEY] == "First"
    assert history.messages[0] == entry and record.is_intact()


def test_reserved_tool_shaped_value_is_only_ordinary_serialized_data():
    ordinary = {"question": "First", "answer": "done"}
    tool_shaped = {"tool_calls": "invalid if interpreted"}
    legacy = dspy.History(messages=[{**ordinary, KEY: tool_shaped}])
    sig = dspy.Signature("question -> answer")
    adapter = dspy.ChatAdapter(use_native_function_calling=True)
    assert legacy.format(adapter, sig) == dspy.History(messages=[ordinary]).format(adapter, sig)
    assert legacy.model_dump()["messages"][0][KEY] == tool_shaped
    assert json.loads(legacy.model_dump_json())["messages"][0][KEY] == tool_shaped
    assert legacy._remap_fields({KEY: "application"}).messages[0]["application"] == tool_shaped

def test_declared_reserved_application_field_renders_ordinary_value():
    with pytest.raises(PydanticUserError, match="leading underscores"):
        dspy.Signature({"question": (str, dspy.InputField()), KEY: (str, dspy.OutputField())})
    base = dspy.Signature("question -> answer")
    output_fields = {KEY: base.output_fields["answer"]}
    # Exercise the defensive History branch without relaxing Signature/Pydantic field rules.
    signature = SimpleNamespace(
        fields={**base.input_fields, **output_fields}, input_fields=base.input_fields, output_fields=output_fields,
    )
    adapter = dspy.ChatAdapter()
    legacy = dspy.History(messages=[{"question": "First", KEY: "legacy marker"}])
    assert any("legacy marker" in part.text for msg in legacy.format(adapter, signature) for part in msg.parts)
    pred = run_prediction()
    entry = pred.to_history_entry(inputs={"question": "First"})
    record = entry[KEY]
    record.message.parts[0].continuation[0].data["synthetic"] = bytes([255, 254])
    history = dspy.History(messages=[{"question": "First", KEY: record}])
    plain = dspy.History(messages=[{"question": "First"}])
    assert history.format(adapter, signature) == plain.format(adapter, signature)
    assert history.model_dump() == plain.model_dump()
    assert history.model_dump_json() == plain.model_dump_json()
    assert history.messages[0][KEY] is record


def test_repl_marker_order_survives_projection():
    signature = dspy.Signature("question -> answer: dict")
    pred = run_prediction()
    record = pred.to_history_entry(inputs={"question": "First"})[KEY]
    event = build_repl_event({"question": "First"}, REPLEntry(code="print(1)", output="1"), {"answer": pred.answer})
    entries = list(event.items())
    metadata_event = dict([entries[0], (KEY, record), *entries[1:]])
    adapter = dspy.ChatAdapter()
    plain = dspy.History(messages=[event])
    history = dspy.History(messages=[metadata_event])
    assert history.format(adapter, signature) == plain.format(adapter, signature)
    assert list(history.messages[0]) == list(metadata_event)
    assert list(history._remap_fields({"question": "query"}).messages[0])[:3] == [
        "query", entries[1][0], "answer",
    ]


def test_demo_and_finetune_consumers_see_only_public_fields():
    pred = run_prediction()
    adapter = dspy.ChatAdapter()
    signature = pred.completions.signature
    inputs = {"question": "First"}
    plain = dspy.Prediction(**pred)
    assert adapter.format_demos(signature, [{**inputs, **pred}]) == adapter.format_demos(
        signature, [{**inputs, **plain}],
    )
    assert adapter.format_finetune_data(signature, [], inputs, pred) == adapter.format_finetune_data(
        signature, [], inputs, plain,
    )
