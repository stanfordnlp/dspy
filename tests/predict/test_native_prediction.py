import asyncio
from dataclasses import replace
from typing import Any

import pytest

import dspy
from dspy.lm15 import ContinuationState, Message, ThinkingPart
from dspy.predict.aggregation import majority
from dspy.primitives.native_record import _NATIVE_RECORD_KEY as KEY
from dspy.primitives.native_record import NativeRecord
from dspy.primitives.prediction import Completions, _attach_native_records
from tests.predict.test_native_record import answer
from tests.test_utils.engines import make_response, recording_lm


def signed(value, marker):
    reply = make_response(answer(value))
    state = ContinuationState("openai", "reasoning_item", {"synthetic": marker})
    return replace(reply, message=Message.assistant([ThinkingPart("", continuation=(state,)), *reply.message.parts]))


def run_prediction(question="First"):
    lm = recording_lm([signed('{"nested": [1]}', "a"), signed('{"nested": [1]}', "b")])
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
        return dspy.Predict("question -> answer: dict", n=2).forward(question=question)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_standard_attachment_and_explicit_selection(asynchronous):
    replies = [signed("same", marker) for marker in ("a", "b")]
    trace = [object()]
    predict = dspy.Predict("question -> answer", n=2)
    with dspy.context(lm=recording_lm(replies), adapter=dspy.ChatAdapter(), trace=trace, max_trace_size=1):
        pred = await predict.aforward(question="First") if asynchronous else predict.forward(question="First")
    assert trace == [(predict, {"question": "First"}, pred)] and trace[0][2] is pred
    slots = pred.completions._native_records
    assert pred._native_record is slots[0]
    for i, reply in enumerate(replies):
        selected = pred.completions[i]
        record = slots[i]
        assert selected is not pred.completions[i] and selected.completions is None
        assert selected._native_record is record and record.message == reply.message
        entry = selected.to_history_entry(inputs={"question": "First"})
        assert entry["answer"] == "same"
        assert entry[KEY] is not record and entry[KEY].message == reply.message and entry[KEY].origin == record.origin
    voted = majority(pred)
    assert voted.answer == "same" and len(voted.completions) == 1
    assert voted._native_record is None and voted.completions._native_records is None
    assert pred.completions[True]._native_record is slots[1]
    assert pred.completions.answer is pred.completions["answer"]
    for index in (-1, 2):
        with pytest.raises(IndexError, match="Index out of range"):
            pred.completions[index]


@pytest.mark.parametrize("change", ["replace", "reverse", "reuse", "count", "column", "nested", "primary", "signature", "unrelated", "namespace"])
def test_attachment_rejects_unverified_construction(change):
    captured = run_prediction()
    slots = captured.completions._native_records
    rows = [{"answer": {"nested": [1]}} for _ in slots]
    refs = tuple(rows)
    signature = captured.completions.signature
    pred = dspy.Prediction.from_completions(rows, signature=signature)
    columns = pred.completions._completions
    if change == "replace":
        rows[0] = dict(rows[0])
    elif change == "reverse":
        rows.reverse()
    elif change == "reuse":
        rows[1] = rows[0]
    elif change == "count":
        columns["answer"].append(None)
    elif change == "column":
        columns["answer"] = tuple(columns["answer"])
    elif change == "nested":
        rows[1]["answer"]["nested"].append(2)
    elif change == "primary":
        pred._store = {"answer": {"nested": [1]}}
    elif change == "signature":
        signature = None
    elif change == "unrelated":
        pred = dspy.Prediction.from_completions([{"answer": {"nested": [1]}} for _ in slots], signature=signature)
    else:
        rows[1]["extra"] = None
    _attach_native_records(pred, rows, refs, slots, signature=signature)
    assert pred._native_record is None and pred.completions._native_records is None


@pytest.mark.parametrize("change", ["nested", "namespace", "length", "tuple", "integrity", "missing"])
def test_index_revalidates_slot(change):
    collection = run_prediction().completions
    if change == "nested":
        collection.answer[1]["nested"].append(2)
    elif change == "namespace":
        collection._completions["extra"] = [None, None]
    elif change == "length":
        collection.answer.append(None)
    elif change == "tuple":
        collection._native_records = list(collection._native_records)
    elif change == "integrity":
        collection._native_records[1].parsed_snapshot["answer"]["nested"].append(2)
    else:
        del collection._native_records
    assert collection[1]._native_record is None


@pytest.mark.parametrize("inputs", [{}, {"question": 1}, {"question": {"value": [True]}}, {"question": {"value": (1,)}},
                                     {"question": {"value": [1]}, "extra": None}, {"wrong": [1]}])
def test_transfer_requires_original_typed_namespace(inputs):
    pred = run_prediction({"value": [1]})
    assert pred.to_history_entry(inputs=inputs) == {**inputs, **pred}


def test_detached_record_survives_mutation():
    question = {"first": [1], "second": True}
    pred = run_prediction(question)
    assert KEY not in pred.to_history_entry(inputs={"question": {"second": True, "first": [1]}})
    record = pred.to_history_entry(inputs={"question": question})[KEY]
    question["first"].append(2)
    pred.answer["nested"].append(2)
    pred._native_record.message.parts[0].continuation[0].data["synthetic"] = "changed"
    assert record.is_intact() and record.input_snapshot == {"question": {"first": [1], "second": True}}
    assert record.parsed_snapshot == {"answer": {"nested": [1]}}
    assert KEY not in pred.to_history_entry(inputs={"question": question})


def test_plain_mapping_collisions_and_derived_paths():
    pred = run_prediction()
    assert dict(pred) == pred.toDict() == dict(pred.items()) == {**pred}
    assert pred == dspy.Prediction(**pred)
    assert "synthetic" not in repr(pred)
    for other in (
        pred.copy(), pred.copy(answer="edited"), pred.without("answer"),
        pred.with_inputs("answer").inputs(), pred.with_inputs("answer").labels(),
        dspy.Prediction.from_completions([dict(pred)]),
    ):
        assert other._native_record is None
    app = dspy.Prediction(_native_record="public")
    assert app["_native_record"] == "public" and app._native_record is None
    with pytest.raises(ValueError, match="Reserved native History key collision"):
        app.to_history_entry(inputs={KEY: "secret"})
    with pytest.raises(ValueError, match="Reserved native History key collision"):
        dspy.Prediction(**{KEY: "secret"}).to_history_entry(inputs={})
    with pytest.raises(ValueError, match="History input/output field collision"):
        pred.to_history_entry(inputs={"answer": "secret"})
    for value in ([], {42: None}):
        with pytest.raises(TypeError):
            pred.to_history_entry(inputs=value)


class HistoryInputs(dspy.Signature):
    conversation: dspy.History = dspy.InputField()
    payload: Any = dspy.InputField()
    mode: str = dspy.InputField(default="default")
    answer: str = dspy.OutputField()


class TwoHistories(dspy.Signature):
    conversation: dspy.History = dspy.InputField()
    archive: dspy.History = dspy.InputField()
    answer: str = dspy.OutputField()


@pytest.mark.parametrize("signature, field", [(HistoryInputs, "payload"), (TwoHistories, "archive")])
def test_capture_excludes_only_renderers_conversation_field(signature, field):
    history = dspy.History(messages=[{"answer": "ordinary history marker"}])
    empty = dspy.History(messages=[])
    lm = recording_lm([signed("done", "a")])
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
        pred = dspy.Predict(signature).forward(conversation=empty, **{field: history}, _trace=False, unknown=17)
    snapshot = pred._native_record.input_snapshot
    expected = {field: history}
    if field == "payload":
        expected["mode"] = "default"
    assert snapshot == expected and type(snapshot[field]) is dspy.History
    prompt = lm.engine.requests[0].messages[-1].parts[0].text
    assert "ordinary history marker" in prompt and "[[ ## conversation ## ]]" not in prompt
    assert KEY in pred.to_history_entry(inputs=dict(reversed(list(expected.items()))))
    assert KEY not in pred.to_history_entry(inputs={**expected, "conversation": empty})


class ChangedSelector(dspy.ChatAdapter):
    def _get_history_field_name(self, signature):
        return None


def test_custom_selector_remains_ordinary():
    lm = recording_lm([signed("done", "a")])
    history = dspy.History(messages=[{"answer": "custom selector marker"}])
    with dspy.context(lm=lm, adapter=ChangedSelector()):
        pred = dspy.Predict(HistoryInputs).forward(conversation=history, payload=0)
    assert pred.answer == "done" and pred._native_record is None
    assert "custom selector marker" in lm.engine.requests[0].messages[-1].parts[0].text


@pytest.mark.parametrize("factory", [True, False])
def test_equal_custom_postprocessing_remains_ordinary(monkeypatch, factory):
    class Custom(dspy.Predict):
        def _forward_postprocess(self, completions, signature, **kwargs):
            return super()._forward_postprocess(completions, signature, **kwargs)

    if factory:
        original = dspy.Prediction.from_completions

        def substitute(cls, rows, signature=None):
            return original(list(reversed(rows)), signature=signature)

        monkeypatch.setattr(dspy.Prediction, "from_completions", classmethod(substitute))
    lm = recording_lm([signed("same", "a"), signed("same", "b")])
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
        pred = (dspy.Predict if factory else Custom)("question -> answer", n=2).forward(question="First")
    assert pred.completions.answer == ["same", "same"]
    assert pred._native_record is None and pred.completions._native_records is None


@pytest.mark.asyncio
async def test_concurrent_transfer_and_disabled_trace():
    async def run(marker):
        trace = []
        lm = recording_lm([signed("same", marker)])
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter(), trace=trace):
            pred = await dspy.Predict("question -> answer").aforward(question=marker, _trace=False)
        assert not trace
        return pred.to_history_entry(inputs={"question": marker})[KEY].message.parts[0].continuation[0].data["synthetic"]

    assert await asyncio.gather(run("a"), run("b")) == ["a", "b"]

@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_optional_clone_failure(monkeypatch, error):
    pred = run_prediction()

    def fail(_):
        raise error()

    monkeypatch.setattr(NativeRecord, "clone_if_intact", fail)
    if error is RuntimeError:
        assert pred.to_history_entry(inputs={"question": "First"}) == {"question": "First", **pred}
    else:
        with pytest.raises(KeyboardInterrupt):
            pred.to_history_entry(inputs={"question": "First"})


@pytest.mark.parametrize("field", ["input_snapshot", "parsed_snapshot", "origin", "message"])
def test_mutated_record_never_transfers(field):
    pred = run_prediction()
    if field == "input_snapshot":
        pred._native_record.input_snapshot["question"] = "edited"
    elif field == "parsed_snapshot":
        pred._native_record.parsed_snapshot["answer"]["nested"].append(0)
    elif field == "origin":
        object.__setattr__(pred._native_record.origin, "provider", "edited")
    else:
        pred._native_record.message.parts[0].continuation[0].data["synthetic"] = "edited"
    assert KEY not in pred.to_history_entry(inputs={"question": "First"})

def test_completion_constructor_substitution_remains_ordinary(monkeypatch):
    init = Completions.__init__

    def substitute(self, rows, signature=None):
        init(self, list(reversed(rows)), signature=signature)

    monkeypatch.setattr(Completions, "__init__", substitute)
    pred = run_prediction()
    assert pred.completions.answer == [{"nested": [1]}, {"nested": [1]}]
    assert pred._native_record is None and pred.completions._native_records is None


def test_reasoning_fallback_keeps_original_output_names():
    signature = dspy.Signature("question, plan -> answer")
    program = dspy.ChainOfThought(signature)
    text = "[[ ## plan_2 ## ]]\nworking\n[[ ## answer ## ]]\ndone\n[[ ## completed ## ]]"
    lm = recording_lm([make_response(text.replace("\\n", "\n"))])
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
        pred = program(question="First", plan="app field", config={"reasoning_effort": "none"})
    entry = pred.to_history_entry(inputs={"question": "First", "plan": "app field"})
    assert type(entry["reasoning"]) is dspy.Reasoning and entry["reasoning"].content == "working"
    assert entry["plan"] == "app field" and "plan_2" not in entry
    assert set(entry[KEY].parsed_snapshot) == {"answer", "reasoning"}


def test_optional_attachment_failure_keeps_traced_result(monkeypatch):
    from importlib import import_module

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic native failure")

    monkeypatch.setattr(import_module("dspy.primitives.prediction"), "_snapshot_fields_match", fail)
    trace = []
    with dspy.context(trace=trace):
        pred = run_prediction()
    assert pred.answer == {"nested": [1]} and trace[-1][2] is pred
    assert pred._native_record is None and pred.completions._native_records is None
