"""Private native capture at the Predict-to-Adapter boundary."""

import asyncio
import json
from contextlib import contextmanager
from dataclasses import replace
from importlib import import_module
from uuid import uuid4

import pytest
from pydantic import BaseModel, ConfigDict

import dspy
from dspy.adapters.types.tool import ToolCallResults
from dspy.clients.call_result import CallResult, combine
from dspy.lm15 import ContinuationState, DataPart, Message, TextPart, ThinkingPart, ToolCallPart
from dspy.primitives.native_record import (
    _NATIVE_RECORD_KEY,
    OriginMetadata,
    _active_attempt,
    _record_adapter_attempt,
    _record_fallback,
    _record_native,
    _recorder,
    _stage_native,
    _State,
    _typed_key,
)
from dspy.utils.exceptions import AdapterParseError
from tests.clients.test_lm_engine_execution import DualResponse, native_transport
from tests.test_utils.engines import make_response, recording_lm


@pytest.fixture(autouse=True)
def chat_adapter():
    with dspy.context(adapter=dspy.ChatAdapter()):
        yield


@pytest.fixture
def recorders(monkeypatch):
    seen = []

    @contextmanager
    def observe(adapter, inputs):
        with _record_native(adapter, inputs) as recorder:
            seen.append(recorder)
            yield recorder

    monkeypatch.setattr(import_module("dspy.predict.predict"), "_record_native", observe)
    return seen


def answer(value):
    return f"[[ ## answer ## ]]\n{value}\n\n[[ ## completed ## ]]"


def test_sync_capture_snapshots_original_and_parsed_values(recorders):
    reply = make_response(answer('{"items": [1]}'))
    state = ContinuationState("openai", "reasoning_item", {"item": {"encrypted_content": "opaque"}})
    original = Message.assistant([ThinkingPart("", continuation=(state,)), *reply.message.parts])
    lm = recording_lm([replace(reply, message=original)])
    with dspy.context(lm=lm):
        prediction = dspy.Predict("question -> answer: dict").forward(question="First")

    recorder, = recorders
    record, = recorder.records
    assert recorder.state is _State.SEALED
    assert set(dict(prediction)) == {"answer"}
    assert prediction._native_record is record
    assert record.message == original and record.message is not original
    assert record.origin.provider is None and record.origin.reported_model is None and record.origin.route is None
    assert _recorder.get() is None
    state.data["item"]["encrypted_content"] = "changed"
    prediction.answer["items"].append(2)
    assert record.message.parts[0].text == ""
    assert record.message.parts[0].continuation[0].data == {"item": {"encrypted_content": "opaque"}}
    assert record.parsed_snapshot == {"answer": {"items": [1]}}


@pytest.mark.asyncio
async def test_awaited_and_concurrent_predict_capture_separately(recorders):
    async def run(value):
        lm = recording_lm([make_response(answer(value))])
        with dspy.context(lm=lm):
            return await dspy.Predict("question -> answer").aforward(question=value)

    outputs = await asyncio.gather(run("first"), run("second"))
    assert [dict(output) for output in outputs] == [{"answer": "first"}, {"answer": "second"}]
    assert {r.records[0].parsed_snapshot["answer"] for r in recorders} == {"first", "second"}
    assert recorders[0].records[0] is not recorders[1].records[0]
    assert all(r.state is _State.SEALED for r in recorders)
    assert _recorder.get() is None


@pytest.mark.parametrize("signatures", [("a", "b"), (None, "b"), ("a", None)])
def test_identical_candidates_keep_position_and_live_origin(monkeypatch, recorders, signatures):
    def response(index, signature):
        part = {"text": answer("same")}
        if signature:
            part["thoughtSignature"] = signature
        body = {
            "modelVersion": f"reported-{index}",
            "candidates": [{"content": {"role": "model", "parts": [part]}, "finishReason": "STOP"}],
        }
        return DualResponse(status=200, body=json.dumps(body).encode())

    native_transport(monkeypatch, [response(i, sig) for i, sig in enumerate(signatures)])
    lm = dspy.LM("gemini/gemini-2.5-pro", engine="lm15", api_key="fake", cache=False, num_retries=0)
    with dspy.context(lm=lm):
        prediction = dspy.Predict("question -> answer", n=2).forward(question="First")

    records = recorders[0].records
    assert [c.answer for c in prediction.completions] == ["same", "same"]
    assert len(records) == 2 and records[0] is not records[1]
    assert prediction._native_record is records[0]
    assert all(prediction.completions[i]._native_record is record for i, record in enumerate(records))
    assert not any(hasattr(r, field) for r in records for field in ("completion_id", "index"))
    assert [r.origin.provider for r in records] == ["gemini", "gemini"]
    assert [r.origin.reported_model for r in records] == ["reported-0", "reported-1"]
    assert [r.origin.route for r in records] == ["gemini-api/v1beta"] * 2
    assert [r.origin.resolved_model for r in records] == ["gemini-2.5-pro"] * 2
    assert [
        r.message.parts[0].continuation[0].data["value"] if r.message.parts[0].continuation else None
        for r in records
    ] == list(signatures)


@pytest.mark.parametrize("legacy", [False, True, "unversioned", "v1"])
def test_cached_response_does_not_borrow_source_identity(monkeypatch, recorders, legacy):
    body = {
        "modelVersion": "reported-revision",
        "candidates": [{"content": {"role": "model", "parts": [{"text": answer("cached")}]}, "finishReason": "STOP"}],
    }
    transport = native_transport(monkeypatch, [DualResponse(status=200, body=json.dumps(body).encode())])
    lm = dspy.LM("gemini/gemini-2.5-pro", engine="lm15", api_key="fake", cache=True, num_retries=0)
    predict = dspy.Predict("question -> answer")
    if legacy:
        original_dump = CallResult.dump

        def dump_without_origin(result):
            cache_data = original_dump(result)
            if legacy == "unversioned":
                for item in cache_data["origins"]:
                    del item["origin_version"]
                    del item["resolved_model"]
            elif legacy == "v1":
                cache_data["origins"][0]["origin_version"] = 1
            else:
                del cache_data["origins"]
            return cache_data

        monkeypatch.setattr(CallResult, "dump", dump_without_origin)
    with dspy.context(lm=lm, disable_history=legacy == "v1"):
        config = {"rollout_id": uuid4().hex}
        assert predict(question="Cache origin", config=config).answer == "cached"
        monkeypatch.setattr(
            import_module("dspy.clients.execution"), "_engine",
            lambda *_: pytest.fail("cache hit unexpectedly selected an engine"),
        )
        assert predict(question="Cache origin", config=config).answer == "cached"
    assert len(transport.requests) == 1
    live, cached = [r.records[0] for r in recorders]
    assert live.origin.provider == "gemini" and live.origin.reported_model == "reported-revision"
    assert cached.origin == (OriginMetadata() if legacy else live.origin)
    assert cached.message == live.message and cached is not live


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_real_json_fallback_captures_only_successful_attempt(recorders, asynchronous):
    first = make_response(answer("discarded"))
    failed = make_response("invalid chat output")
    fallback = [make_response('{"answer": "fallback"}'), make_response('{"answer": "second"}')]
    lm = recording_lm([first, failed, *fallback])
    predict = dspy.Predict("question -> answer", n=2)
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
        output = await predict.aforward(question="First") if asynchronous else predict.forward(question="First")
    assert [c.answer for c in output.completions] == ["fallback", "second"]
    assert [r.message for r in recorders[0].records] == [reply.message for reply in fallback]
    assert output.completions._native_records is recorders[0].records
    assert output.completions[1]._native_record.message == fallback[1].message
    assert len(lm.engine.requests) == 4


def test_nested_predict_and_unrelated_direct_adapter(recorders):
    signature = dspy.Signature("question -> answer")
    inner_lm = recording_lm([make_response(answer("direct")), make_response(answer("nested"))])
    inner = dspy.Predict(signature)
    direct = dspy.ChatAdapter()

    class Outer(dspy.ChatAdapter):
        def parse(self, signature, completion):
            if completion == answer("outer"):
                assert _active_attempt(self) is not None
                assert self(inner_lm, {}, signature, [], {"question": "Direct"}) == [{"answer": "direct"}]
                with dspy.context(lm=inner_lm, adapter=direct):
                    assert inner.forward(question="Nested").answer == "nested"
            else:
                assert _active_attempt(self) is None
            return super().parse(signature, completion)

    lm = recording_lm([make_response(answer("outer"))])
    with dspy.context(lm=lm, adapter=Outer()):
        assert dspy.Predict(signature).forward(question="Outer").answer == "outer"
    assert [[r.parsed_snapshot for r in item.records] for item in recorders] == [
        [{"answer": "outer"}], [{"answer": "nested"}],
    ]
    assert direct(recording_lm([make_response(answer("independent"))]), {}, signature, [], {"question": "First"})
    assert len(recorders) == 2 and _recorder.get() is None


def test_custom_reorder_and_postprocess_transform_are_parsed_only(recorders):
    class Reordered(dspy.ChatAdapter):
        def __call__(self, *args, **kwargs):
            batch = super().__call__(*args, **kwargs)
            batch.reverse()
            return batch

    class Rewritten(dspy.ChatAdapter):
        def _call_postprocess(self, *args, **kwargs):
            batch = super()._call_postprocess(*args, **kwargs)
            batch[0]["answer"] = "rewritten"
            return batch

    for adapter, expected in [(Reordered(), ["second", "first"]), (Rewritten(), ["rewritten", "second"])]:
        lm = recording_lm([make_response(answer("first")), make_response(answer("second"))])
        with dspy.context(lm=lm, adapter=adapter):
            output = dspy.Predict("question -> answer", n=2).forward(question="First")
        assert [c.answer for c in output.completions] == expected
    assert all(r.state is _State.DISCARDED and not r.records for r in recorders)


def test_snapshot_failure_falls_back_to_ordinary_output(recorders, monkeypatch):
    def fail(_):
        raise ValueError("snapshot failed")

    monkeypatch.setattr(import_module("dspy.primitives.native_record"), "deepcopy", fail)
    lm = recording_lm([make_response(answer("same"))])
    with dspy.context(lm=lm):
        assert dspy.Predict("question -> answer").forward(question="First").answer == "same"
    assert recorders[0].state is _State.SEALED and recorders[0].records == (None,)


def stage(adapter, replies, batch):
    @_record_adapter_attempt
    def attempt(self):
        capture = _active_attempt(self)
        if capture is not None:
            records = [capture.recorder.capture(reply, row) for reply, row in zip(replies, batch, strict=True)]
            _stage_native(capture, replies, batch, records)
        return batch

    return attempt(adapter)


def test_typed_snapshot_owns_all_parts_and_message_state():
    adapter = dspy.ChatAdapter()
    whole = ContinuationState("test", "whole", {"values": [1]})
    tool = ToolCallPart(id="call", name="lookup", input={"items": ["first"]})
    data = DataPart({"nested": [2]})
    message = Message(role="assistant", parts=(TextPart("first"), tool, ThinkingPart("thought"), data),
                      continuation=(whole,))
    reply = replace(make_response(), message=message)
    batch = [{"answer": "first"}]

    with _record_native(adapter) as recorder:
        stage(adapter, [reply], batch)
        recorder.seal(batch)
    record, = recorder.records
    assert record.message == message
    whole.data["values"].append(3)
    tool.input["items"].append("changed")
    data.value["nested"].append(4)
    assert record.message.continuation[0].data == {"values": [1]}
    assert record.message.parts[1].input == {"items": ["first"]}
    assert record.message.parts[3].value == {"nested": [2]}


@pytest.mark.parametrize("change", ["unchanged", "new-list", "reordered", "duplicate", "count", "scalar", "nested"])
def test_equal_rows_need_original_batch_and_row_identity(change):
    replies = [make_response(answer("same")), make_response(answer("same"))]
    batch = [{"answer": "same", "nested": [1]}, {"answer": "same", "nested": [1]}]
    adapter = dspy.ChatAdapter()
    with _record_native(adapter) as recorder:
        if change == "duplicate":
            batch[1] = batch[0]
        stage(adapter, replies, batch)
        if change == "reordered":
            batch.reverse()
        elif change == "count":
            batch.pop()
        elif change == "scalar":
            batch[0]["answer"] = "modified"
        elif change == "nested":
            batch[0]["nested"][0] = True  # Equality alone would accept True == 1.
        recorder.seal(list(batch) if change == "new-list" else batch)
    if change == "unchanged":
        assert recorder.state is _State.SEALED and len(recorder.records) == 2
    else:
        assert recorder.state is _State.DISCARDED and not recorder.records


def test_parse_and_predict_postprocess_exceptions_close_recorders(recorders):
    with dspy.context(lm=recording_lm([make_response("invalid")]), adapter=dspy.ChatAdapter(
        use_json_adapter_fallback=False,
    )):
        with pytest.raises(AdapterParseError):
            dspy.Predict("question -> answer").forward(question="First")

    error = RuntimeError("predict postprocess failed")

    class Broken(dspy.Predict):
        def _forward_postprocess(self, completions, signature, **kwargs):
            raise error

    with dspy.context(lm=recording_lm([make_response(answer("same"))])):
        with pytest.raises(RuntimeError) as raised:
            Broken("question -> answer").forward(question="First")
    assert raised.value is error
    assert all(r.state is _State.DISCARDED and not r.records for r in recorders)
    assert _recorder.get() is None


@pytest.mark.asyncio
async def test_cancellation_closes_owner_and_late_writes_are_ignored(recorders):
    entered = asyncio.Event()
    lm = recording_lm([])

    async def blocked(_):
        entered.set()
        await asyncio.Event().wait()

    lm.async_engine.complete = blocked
    with dspy.context(lm=lm):
        task = asyncio.create_task(dspy.Predict("question -> answer").aforward(question="First"))
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    recorder, = recorders
    reply = make_response(answer("late"))
    batch = [{"answer": "late"}]
    stage(dspy.ChatAdapter(), [reply], batch)
    recorder.seal(batch)
    assert recorder.state is _State.DISCARDED and not recorder.records


@pytest.mark.asyncio
async def test_inherited_child_task_and_thread_cannot_stage():
    adapter = dspy.ChatAdapter()
    reply = make_response(answer("same"))
    batch = [{"answer": "same"}]

    async def child():
        assert _recorder.get() is recorder
        stage(adapter, [reply], batch)

    with _record_native(adapter) as recorder:
        await asyncio.create_task(child())
        await asyncio.to_thread(stage, adapter, [reply], batch)
        recorder.seal(batch)
    assert recorder.state is _State.DISCARDED and not recorder.records

    with _record_native(adapter) as recorder:
        stage(adapter, [reply], batch)
        recorder.seal(batch)
        captured = recorder.records
        stage(adapter, [reply], [{"answer": "late"}])
    assert recorder.state is _State.SEALED and recorder.records is captured


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_input_snapshot_keeps_defaults_and_excludes_history_and_controls(recorders, asynchronous):
    class Turn(dspy.Signature):
        question: dict = dspy.InputField()
        prior: dspy.History = dspy.InputField()
        mode: str = dspy.InputField(default="default")
        answer: str = dspy.OutputField()

    question = {"items": [1]}
    lm = recording_lm([make_response(answer("first")), make_response(answer("second"))])
    predict = dspy.Predict(Turn, n=2)
    args = {"question": question, "prior": dspy.History(messages=[]), "ignored": "extra", "_trace": False}
    with dspy.context(lm=lm):
        prediction = await predict.aforward(**args) if asynchronous else predict.forward(**args)
    left, right = recorders[0].records
    question["items"].append(2)
    assert left.input_snapshot == right.input_snapshot == {"question": {"items": [1]}, "mode": "default"}
    assert set(dict(prediction)) == {"answer"}
    left.input_snapshot["question"]["items"].append(3)
    assert left.clone_if_intact() is None and right.is_intact()
    assert right.input_snapshot["question"]["items"] == [1]


def test_unsupported_middle_row_preserves_index_and_normal_outputs(recorders):
    unsupported = object()

    class Adapter(dspy.ChatAdapter):
        def parse(self, signature, completion):
            data = super().parse(signature, completion)
            if data["answer"] == "middle":
                data["answer"] = unsupported
            return data

    lm = recording_lm([make_response(answer(value)) for value in ("first", "middle", "last")])
    with dspy.context(lm=lm, adapter=Adapter()):
        prediction = dspy.Predict("question -> answer", n=3)(question="First")
    first, missing, last = recorders[0].records
    assert prediction.completions[1].answer is unsupported
    assert prediction.completions._native_records == (first, None, last)
    assert prediction._native_record is first and prediction.completions[2]._native_record is last
    assert prediction.completions[1]._native_record is None
    assert missing is None and last.parsed_snapshot == {"answer": "last"}
    assert first.parsed_snapshot == {"answer": "first"}


@pytest.mark.parametrize("unsupported", ["cycle", "copy-hook"])
def test_unsupported_common_input_keeps_verified_empty_slots(recorders, unsupported):
    class NoCopy:
        def __deepcopy__(self, _memo):
            pytest.fail("unsupported copy hook called")

    # A simple adapter formatter keeps this an ordinary representable input
    # independently of what native capture supports.
    class Adapter(dspy.ChatAdapter):
        def format(self, signature, demos, inputs):
            return super().format(signature, demos, {**inputs, "question": "formatted"})

    value = [] if unsupported == "cycle" else NoCopy()
    if unsupported == "cycle":
        value.append(value)
    lm = recording_lm([make_response(answer("ok"))])
    with dspy.context(lm=lm, adapter=Adapter()):
        prediction = dspy.Predict("question -> answer")(question=value, _trace=False)
        assert prediction.answer == "ok"
        assert prediction._native_record is None and prediction.completions._native_records == (None,)
    assert recorders[0].state is _State.SEALED and recorders[0].records == (None,)


@pytest.mark.parametrize("changed", ["message", "parsed"])
def test_exposed_mutation_invalidates_record_and_clone_stays_intact(recorders, changed):
    state = ContinuationState("gemini", "thought_signature", {"value": "AAEC/w=="})
    reply = make_response(answer('{"items": [1]}'))
    reply = replace(reply, message=Message.assistant([ThinkingPart("", continuation=(state,)), *reply.message.parts]))
    with dspy.context(lm=recording_lm([reply])):
        dspy.Predict("question -> answer: dict")(question="First")
    record, = recorders[0].records
    clone = record.clone_if_intact()
    assert clone is not None and clone.is_intact()
    if changed == "message":
        record.message.parts[0].continuation[0].data["value"] = "edited"
    else:
        record.parsed_snapshot["answer"]["items"][0] = True
    assert not record.is_intact() and record.clone_if_intact() is None
    assert clone.message.parts[0].continuation[0].data["value"] == "AAEC/w=="
    assert clone.parsed_snapshot == {"answer": {"items": [1]}}
    assert clone.is_intact()


def test_failed_fallback_leaves_no_accepted_attempt(recorders):
    lm = recording_lm([make_response("bad Chat"), make_response("bad JSON")])
    with dspy.context(lm=lm), pytest.raises(AdapterParseError):
        dspy.Predict("question -> answer")(question="First")
    assert len(lm.engine.requests) == 2
    assert recorders[0].state is _State.DISCARDED and recorders[0].records == ()


def test_unverified_predict_postprocess_retains_public_result_only(recorders):
    class Rewritten(dspy.Predict):
        def _forward_postprocess(self, completions, signature, **kwargs):
            completions.reverse()
            return super()._forward_postprocess(completions, signature, **kwargs)

    lm = recording_lm([make_response(answer("first")), make_response(answer("second"))])
    with dspy.context(lm=lm):
        result = Rewritten("question -> answer", n=2)(question="First")
    assert [item.answer for item in result.completions] == ["second", "first"]
    assert recorders[0].state is _State.DISCARDED and not recorders[0].records


def test_typed_reasoning_snapshot_and_standard_trace(recorders):
    class Turn(dspy.Signature):
        question: str = dspy.InputField()
        reasoning: dspy.Reasoning = dspy.OutputField()
        answer: str = dspy.OutputField()

    lm = recording_lm([make_response(answer("ok"), thinking="native thought")])
    trace = []
    with dspy.context(lm=lm, trace=trace):
        prediction = dspy.Predict(Turn)(question="First")
    record, = recorders[0].records
    assert type(record.parsed_snapshot["reasoning"]) is dspy.Reasoning
    assert record.parsed_snapshot["reasoning"] is not prediction.reasoning
    assert record.parsed_snapshot["reasoning"].content == prediction.reasoning.content == "native thought"
    assert trace[-1][2] is prediction and set(dict(prediction)) == {"reasoning", "answer"}


def test_aggregate_and_legacy_cache_origin_alignment():
    responses = [
        replace(make_response("same"), provider_data={"modelVersion": model})
        for model in ("reported-first", "unknown-slot", "reported-last")
    ]
    first = OriginMetadata("gemini", "reported-first", "gemini-api/v1beta", "gemini-2.5-pro")
    last = OriginMetadata("gemini", "reported-last", None)
    aggregate = combine(
        [CallResult.native(reply, origin=origin) for reply, origin in zip(responses, (first, None, last), strict=True)],
        model_type="chat",
    )
    cache_data = json.loads(json.dumps(aggregate.dump()))
    assert [slot["origin_version"] if slot else None for slot in cache_data["origins"]] == [2, None, 2]
    assert CallResult.load(cache_data).response_origins() == (first, None, last)
    assert CallResult.load({**cache_data, "origins": cache_data["origins"][:1]}).response_origins() == (None,) * 3
    del cache_data["origins"]
    assert CallResult.load(cache_data).response_origins() == (None,) * 3


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("reported", [None, "stream-reported"])
async def test_stream_and_cache_capture_historical_gemini_origin(monkeypatch, recorders, asynchronous, reported):
    body = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": answer("stream")}]}, "finishReason": "STOP"}],
    }
    if reported is not None:
        body["modelVersion"] = reported
    event = f"data: {json.dumps(body)}\n\n".encode()
    transport = native_transport(monkeypatch, [DualResponse(status=200, body=b"", chunks=[event])])
    lm = dspy.LM("gemini/gemini-2.5-pro", engine="lm15", api_key="fake", cache=True, num_retries=0)
    predictor = dspy.Predict("question -> answer")
    config = {"rollout_id": uuid4().hex}
    streamer = dspy.streamify(
        predictor, stream_listeners=[dspy.streaming.StreamListener("answer")], is_async_program=asynchronous,
    )
    with dspy.context(lm=lm):
        live = [value async for value in streamer(question="First", config=config)]
        monkeypatch.setattr(
            import_module("dspy.clients.execution"), "_engine",
            lambda *_: pytest.fail("stream cache hit unexpectedly selected an engine"),
        )
        cached = [value async for value in streamer(question="First", config=config)]
    assert live[-1].answer == cached[-1].answer == "stream"
    assert len(transport.requests) == 1 and ":streamGenerateContent" in transport.requests[0].url
    assert [r.records[0].origin for r in recorders] == [
        OriginMetadata("gemini", reported, "gemini-api/v1beta", "gemini-2.5-pro"),
    ] * 2
    first, second = (r.records[0] for r in recorders)
    assert first.message == second.message and first.message is not second.message
    assert second.origin.source_model == "gemini-2.5-pro" and second.origin.model_evidence == "route-resolved"


class _SafeQuestionAdapter(dspy.ChatAdapter):
    def format(self, signature, demos, inputs):
        return super().format(signature, demos, {**inputs, "question": "formatted"})


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_fragile_model_hash_input_does_not_break_predict(recorders, asynchronous):
    allowed = set()
    rejected_hashes = []

    class FragileHash(BaseModel):
        model_config = ConfigDict(frozen=True)
        value: int

        def __hash__(self):
            if id(self) not in allowed:
                rejected_hashes.append(self)
                raise RuntimeError("synthetic clone hash failure")
            return self.value

    model = FragileHash(value=1)
    allowed.add(id(model))
    lm = recording_lm([make_response(answer("ok"))])
    predict = dspy.Predict("question -> answer")
    with dspy.context(lm=lm, adapter=_SafeQuestionAdapter()):
        result = await predict.aforward(question={model}) if asynchronous else predict.forward(question={model})
    assert result.answer == "ok" and len(lm.engine.requests) == 1
    assert not rejected_hashes
    assert recorders[0].state is _State.SEALED and recorders[0].records == (None,)
    assert _recorder.get() is None


def test_unexpected_snapshot_exception_leaves_middle_slot(monkeypatch, recorders):
    module = import_module("dspy.primitives.native_record")
    original = module._clone_fields

    def clone(value):
        if type(value) is dict and value.get("answer") == "middle":
            raise RuntimeError("synthetic optional snapshot failure")
        return original(value)

    monkeypatch.setattr(module, "_clone_fields", clone)
    lm = recording_lm([make_response(answer(item)) for item in ("first", "middle", "last")])
    with dspy.context(lm=lm):
        result = dspy.Predict("question -> answer", n=3)(question="First")
    assert [item.answer for item in result.completions] == ["first", "middle", "last"]
    first, missing, last = recorders[0].records
    assert missing is None and first.parsed_snapshot["answer"] == "first" and last.parsed_snapshot["answer"] == "last"


def test_uninspectable_model_and_clone_failure_fail_closed(monkeypatch, recorders):
    class Model(BaseModel):
        value: int

    module = import_module("dspy.primitives.native_record")
    lm = recording_lm([make_response(answer("ok"))])
    with dspy.context(lm=lm, adapter=_SafeQuestionAdapter()):
        dspy.Predict("question -> answer")(question=Model(value=1))
    record, = recorders[0].records
    detached = record.clone_if_intact()
    assert detached is not None

    class Uninspectable(dict):
        def items(self):
            pytest.fail("untrusted mapping hook was called")

    object.__setattr__(record.input_snapshot["question"], "__dict__", Uninspectable())
    assert not record.is_intact() and record.clone_if_intact() is None
    assert detached.is_intact()

    def fail(_):
        raise RuntimeError("synthetic optional clone failure")

    monkeypatch.setattr(module, "_clone_message", fail)
    assert detached.clone_if_intact() is None
    monkeypatch.setattr(module, "_message_key", fail)
    assert not detached.is_intact() and detached.clone_if_intact() is None


@pytest.mark.parametrize("helper", ["_source_origin", "_note_native_origin"])
def test_optional_origin_failure_leaves_successful_response(monkeypatch, recorders, helper):
    def fail(*_):
        raise RuntimeError("synthetic optional origin failure")

    monkeypatch.setattr(import_module("dspy.clients.execution"), helper, fail)
    transport = native_transport(monkeypatch, [_gemini_reply(answer("ok"))])
    with dspy.context(lm=_gemini_lm()):
        assert dspy.Predict("question -> answer")(question="First").answer == "ok"
    assert len(transport.requests) == 1 and recorders[0].records[0].origin == OriginMetadata()


def test_native_lm_error_still_propagates(monkeypatch, recorders):
    native_transport(monkeypatch, [DualResponse(status=401, body=b'{"error":{"message":"test auth failure"}}')])
    with dspy.context(lm=_gemini_lm()), pytest.raises(dspy.LMAuthError):
        dspy.Predict("question -> answer")(question="First")
    assert recorders[0].state is _State.DISCARDED and _recorder.get() is None


def test_unexpected_seal_comparison_failure_discards_batch(monkeypatch):
    module = import_module("dspy.primitives.native_record")
    original_key = module._typed_key
    adapter = dspy.ChatAdapter()
    batch = [{"answer": "ok"}]

    def key(value, **kwargs):
        if value is batch[0]:
            raise RuntimeError("synthetic seal comparison failure")
        return original_key(value, **kwargs)

    with _record_native(adapter) as recorder:
        stage(adapter, [make_response(answer("ok"))], batch)
        monkeypatch.setattr(module, "_typed_key", key)
        recorder.seal(batch)
    assert recorder.state is _State.DISCARDED and batch == [{"answer": "ok"}]


def test_unauthorized_nested_predict_skips_snapshot_and_masks_parent(monkeypatch, recorders):
    module = import_module("dspy.primitives.native_record")
    original_clone = module._clone_fields
    nested_lm = recording_lm([make_response(answer("adapter")), make_response(answer("predict"))])
    attempted = []

    def clone(value):
        if value == "skip capture":
            attempted.append(value)
        return original_clone(value)

    class CustomAdapter(dspy.ChatAdapter):
        def __call__(self, *args, **kwargs):
            return super().__call__(*args, **kwargs)

    class CustomPredict(dspy.Predict):
        def _forward_postprocess(self, *args, **kwargs):
            return super()._forward_postprocess(*args, **kwargs)

    class Outer(dspy.ChatAdapter):
        def parse(self, signature, completion):
            parent = _recorder.get()
            with dspy.context(lm=nested_lm, adapter=CustomAdapter()):
                assert dspy.Predict(signature)(question="skip capture").answer == "adapter"
            with dspy.context(lm=nested_lm, adapter=dspy.ChatAdapter()):
                assert CustomPredict(signature)(question="skip capture").answer == "predict"
            assert _recorder.get() is parent
            return super().parse(signature, completion)

    monkeypatch.setattr(module, "_clone_fields", clone)
    with dspy.context(lm=recording_lm([make_response(answer("outer"))]), adapter=Outer()):
        assert dspy.Predict("question -> answer")(question="First").answer == "outer"
    assert len(nested_lm.engine.requests) == 2
    assert not attempted
    assert recorders[0].records[0].parsed_snapshot == {"answer": "outer"}
    assert all(item.state is _State.DISCARDED and not item.records for item in recorders[1:])


@pytest.mark.parametrize("container", [set, frozenset, dict])
def test_ambiguous_nan_members_leave_input_ineligible(recorders, container):
    a, b = float("nan"), float("nan")
    values = {a: 1, b: 2} if container is dict else container((a, b))
    assert len(values) == 2
    with pytest.raises(ValueError, match="Ambiguous native snapshot"):
        _typed_key(values)
    lm = recording_lm([make_response(answer("ok"))])
    with dspy.context(lm=lm, adapter=_SafeQuestionAdapter()):
        assert dspy.Predict("question -> answer")(question=values).answer == "ok"
    assert len(lm.engine.requests) == 1
    assert recorders[0].state is _State.SEALED and recorders[0].records == (None,)


@pytest.mark.parametrize("snapshot_field", ["input_snapshot", "parsed_snapshot"])
@pytest.mark.parametrize("container", [set, frozenset])
def test_set_integrity_and_detached_clone(snapshot_field, container):
    adapter = dspy.ChatAdapter()
    value = container([1, 23, 45])
    assert _typed_key(value) == _typed_key(container([45, 23, 1]))
    with _record_native(adapter, {"value": value}) as recorder:
        batch = [{"value": value}]
        stage(adapter, [make_response(answer("ok"))], batch)
        recorder.seal(batch)
    record, = recorder.records
    detached = record.clone_if_intact()
    assert detached is not None
    snapshot = getattr(record, snapshot_field)
    original_key = _typed_key(snapshot["value"])
    snapshot["value"] = container([1, 23])
    assert not record.is_intact()
    snapshot["value"] = container([45, 23, 1])
    assert record.is_intact() and _typed_key(snapshot["value"]) == original_key
    if container is set:
        snapshot["value"].update((float("nan"), float("nan")))
    else:
        snapshot["value"] = frozenset((float("nan"), float("nan")))
    assert not record.is_intact() and record.clone_if_intact() is None
    assert detached.is_intact() and getattr(detached, snapshot_field)["value"] == value


class _ToolTurn(dspy.Signature):
    question: dict = dspy.InputField()
    prior: dspy.History = dspy.InputField()
    functions: list[dspy.Tool] = dspy.InputField()
    mode: str = dspy.InputField(default="default")
    note: str = dspy.OutputField()
    tool_calls: dspy.ToolCalls = dspy.OutputField()


def _lookup(query: str) -> str:
    pytest.fail("capture executed a tool")


def _gemini_lm():
    return dspy.LM("gemini/gemini-2.5-pro", engine="lm15", api_key="fake", cache=False, num_retries=0)


def _gemini_reply(note, *, tool=False, call_id="call_1"):
    parts = [{"text": note}]
    if tool:
        call = {"name": "_lookup", "args": {"query": "dspy"}}
        if call_id is not None:
            call["id"] = call_id
        parts.append({"functionCall": call, "thoughtSignature": "synthetic-test-state"})
    return DualResponse(status=200, body=json.dumps({
        "modelVersion": "gemini-2.5-pro",
        "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
    }).encode())


@pytest.mark.asyncio
@pytest.mark.parametrize(("asynchronous", "fallback", "call_id"), [
    (False, False, "call_1"), (True, False, None), (False, True, "fallback_id"),
])
async def test_native_tool_declaration_is_request_only(monkeypatch, recorders, asynchronous, fallback, call_id):
    note = '{"note":"checking"}' if fallback else "[[ ## note ## ]]\nchecking\n\n[[ ## completed ## ]]"
    replies = [_gemini_reply(note, tool=True, call_id=call_id)]
    if fallback:
        replies.insert(0, _gemini_reply("not Chat fields"))
    transport = native_transport(monkeypatch, replies)
    lm = _gemini_lm()
    predict = dspy.Predict(_ToolTurn)
    question = {"items": [1]}
    args = {"question": question, "prior": dspy.History(messages=[]), "functions": [dspy.Tool(_lookup)], "_trace": False}
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter(use_native_function_calling=True)):
        result = await predict.aforward(**args) if asynchronous else predict.forward(**args)
    assert len(transport.requests) == (2 if fallback else 1)
    for request in transport.requests:
        body = json.loads(request.body)
        declaration, = body["tools"][0]["functionDeclarations"]
        assert declaration["name"] == "_lookup" and "query" in declaration["parameters"]["properties"]
        assert "functions" not in json.dumps(body["contents"])
    recorder, = recorders
    record, = recorder.records
    assert recorder.state is _State.SEALED
    question["items"].append(2)
    assert record.input_snapshot == {"question": {"items": [1]}, "mode": "default"}
    assert record.is_intact() and record.message == lm.history[-1]["response"].message
    text, call = record.message.parts
    assert text.text == note and call.name == "_lookup" and call.input == {"query": "dspy"}
    if call_id is not None:
        assert call.id == call_id
    assert call.continuation == (ContinuationState("gemini", "thought_signature", {"value": "synthetic-test-state"}),)
    assert result.note == "checking" and result.tool_calls == record.parsed_snapshot["tool_calls"]
    assert set(dict(result)) == {"note", "tool_calls"} and result._native_record is record
    inputs = {"question": {"items": [1]}, "mode": "default"}
    entry = result.to_history_entry(inputs=inputs)
    detached = entry[_NATIVE_RECORD_KEY]
    assert detached.message == record.message and detached is not record
    assert entry["tool_calls"] is result.tool_calls
    original = entry["tool_calls"]
    external = ToolCallResults.from_tool_calls_and_values(original, ["external result"])
    entry["tool_calls"] = original.model_copy(update={"tool_call_results": external})
    assert entry["tool_calls"].tool_call_results == external
    assert detached.parsed_snapshot["tool_calls"].tool_call_results is None and detached.is_intact()
    history = dspy.History(messages=[entry])
    restored = dspy.History.model_validate_json(history.model_dump_json())
    restored_entry = restored.messages[0]
    assert restored_entry[_NATIVE_RECORD_KEY]._integrity == detached._integrity
    assert restored_entry["tool_calls"].tool_call_results == external
    original.tool_calls[0].args["query"] = "edited"
    assert _NATIVE_RECORD_KEY not in result.to_history_entry(inputs=inputs)


class _ReintroducingToolFormatter(dspy.ChatAdapter):
    def format_user_message_content(self, signature, inputs, **kwargs):
        return super().format_user_message_content(signature, inputs, **kwargs) + "\nDECLARE_AS_USER_CONTENT"


class _ReintroducingToolPreprocess(dspy.ChatAdapter):
    def _call_preprocess(self, lm, lm_kwargs, signature, inputs):
        super()._call_preprocess(lm, lm_kwargs, signature, inputs)
        return signature


@pytest.mark.parametrize("adapter", [
    dspy.ChatAdapter(use_native_function_calling=False),
    _ReintroducingToolFormatter(use_native_function_calling=True),
    _ReintroducingToolPreprocess(use_native_function_calling=True),
])
def test_ordinary_or_custom_tool_inputs_are_not_excluded(monkeypatch, recorders, adapter):
    note = "[[ ## note ## ]]\nchecking\n\n[[ ## completed ## ]]"
    transport = native_transport(monkeypatch, [_gemini_reply(note, tool=True)])
    with dspy.context(lm=_gemini_lm(), adapter=adapter):
        result = dspy.Predict(_ToolTurn)(
            question={"items": [1]}, prior=dspy.History(messages=[]), functions=[dspy.Tool(_lookup)],
        )
    assert result.tool_calls.tool_calls[0].name == "_lookup"
    body = json.loads(transport.requests[0].body)
    user_content = json.dumps(body["contents"])
    if isinstance(adapter, _ReintroducingToolFormatter):
        assert "DECLARE_AS_USER_CONTENT" in user_content and body["tools"]
    else:
        assert "functions" in user_content
    assert recorders[0].state is _State.SEALED and recorders[0].records == (None,)


def test_application_field_named_tools_remains_historical(recorders):
    tools = {"values": [1]}
    with dspy.context(lm=recording_lm([make_response(answer("ok"))])):
        assert dspy.Predict("tools: dict -> answer")(tools=tools).answer == "ok"
    record, = recorders[0].records
    assert record.input_snapshot == {"tools": {"values": [1]}}
    tools["values"].append(2)
    assert record.input_snapshot == {"tools": {"values": [1]}}
    record.input_snapshot["tools"]["values"].append(3)
    assert record.clone_if_intact() is None


def test_failed_attempt_tool_exclusion_cannot_authorize_different_retry():
    chat = dspy.ChatAdapter(use_native_function_calling=True)
    fallback = dspy.JSONAdapter()
    reply = make_response(answer("ok"))
    batch = [{"answer": "ok"}]

    @_record_adapter_attempt
    def failed_attempt(adapter):
        attempt = _active_attempt(adapter)
        attempt.request_tool_field = "functions"
        assert attempt.recorder.capture(reply, batch[0], request_tool_field=attempt.request_tool_field)
        raise RuntimeError("synthetic failed attempt")

    with _record_native(chat, {"question": "First", "functions": [dspy.Tool(_lookup)]}) as recorder:
        with pytest.raises(RuntimeError, match="synthetic failed attempt"):
            failed_attempt(chat)
        with _record_fallback(chat, fallback):
            stage(fallback, [reply], batch)
        recorder.seal(batch)
    assert recorder.state is _State.SEALED and recorder.records == (None,)


def _signed_answer_reply(reported, marker="synthetic"):
    body = {"candidates": [{
        "content": {"role": "model", "parts": [{"text": answer("ok"), "thoughtSignature": marker}]},
        "finishReason": "STOP",
    }]}
    if reported is not None:
        body["modelVersion"] = reported
    return DualResponse(status=200, body=json.dumps(body).encode())


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("reported", [None, "wire-revision"])
async def test_complete_origin_and_cache_use_dispatched_model(monkeypatch, recorders, asynchronous, reported):
    from dspy.clients.engines.lm15_engine import AsyncLM15Engine, LM15Engine

    transport = native_transport(monkeypatch, [_signed_answer_reply(reported)])
    engine_type = AsyncLM15Engine if asynchronous else LM15Engine
    original_target = engine_type._target
    dispatched = []

    def target(engine, request, **kwargs):
        provider, routed = original_target(engine, request, **kwargs)
        dispatched.append(routed.model)
        return provider, replace(routed, model="gemini-2.5-pro-preview")

    monkeypatch.setattr(engine_type, "_target", target)
    lm = dspy.LM("gemini/gemini-2.5-pro", engine="lm15", api_key="fake", cache=True, num_retries=0)
    predict = dspy.Predict("question -> answer")
    config = {"rollout_id": uuid4().hex}

    async def run():
        if asynchronous:
            return await predict.acall(question="First", config=config)
        return predict(question="First", config=config)

    with dspy.context(lm=lm, disable_history=True):
        first = await run()
        monkeypatch.setattr(
            import_module("dspy.clients.execution"), "_engine",
            lambda *_: pytest.fail("cache hit unexpectedly selected an engine"),
        )
        second = await run()
    assert dict(first) == dict(second) == {"answer": "ok"}
    assert dispatched == ["gemini-2.5-pro"] and len(transport.requests) == 1
    assert "/models/gemini-2.5-pro-preview:generateContent" in transport.requests[0].url
    live, cached = [recorder.records[0] for recorder in recorders]
    assert first._native_record is live and second._native_record is cached
    live_entry = first.to_history_entry(inputs={"question": "First"})
    cached_entry = second.to_history_entry(inputs={"question": "First"})
    history = dspy.History(messages=[live_entry, cached_entry])
    restored = dspy.History.model_validate_json(history.model_dump_json())
    assert [entry[_NATIVE_RECORD_KEY]._integrity for entry in restored.messages] == [
        live._integrity, cached._integrity,
    ]
    assert live.message == cached.message and live.message is not cached.message
    assert live.message.parts[0].continuation[0].data == {"value": "synthetic"}
    assert live.origin == cached.origin == OriginMetadata(
        "gemini", reported, "gemini-api/v1beta", "gemini-2.5-pro-preview",
    )
    assert cached.origin.source_model == "gemini-2.5-pro-preview" and cached.origin.model_evidence == "route-resolved"
    clone = live.clone_if_intact()
    assert clone is not None and clone.origin is not live.origin
    object.__setattr__(live.origin, "resolved_model", "changed")
    assert not live.is_intact() and live.clone_if_intact() is None
    assert clone.is_intact() and clone.origin.resolved_model == "gemini-2.5-pro-preview"


@pytest.mark.parametrize("case", ["custom-url", "provider-mismatch", "override", "subclass", "custom"])
def test_unverified_source_paths_preserve_message(monkeypatch, recorders, case):
    from copy import copy

    from dspy._vendor.lm15.registry import PROVIDERS
    from dspy.clients.engines.lm15_engine import LM15Engine

    transport = native_transport(monkeypatch, [_signed_answer_reply("wire-revision")])
    execution = import_module("dspy.clients.execution")
    original_engine = execution._engine

    if case == "custom":
        lm = recording_lm([replace(make_response(answer("ok")), provider_data={"modelVersion": "wire-revision"})])
    else:
        options = {"api_base": "https://example.invalid/v1beta"} if case == "custom-url" else {}
        lm = dspy.LM("gemini/gemini-2.5-pro", engine="lm15", api_key="fake", cache=False, num_retries=0, **options)
    if case in ("provider-mismatch", "override", "subclass"):
        class Subclass(LM15Engine):
            pass

        def engine(*args):
            backend, provider = original_engine(*args)
            if case == "provider-mismatch":
                return backend, "anthropic"
            if case == "override":
                # RouterConfig normally rejects this at construction. Fault
                # injection leaves the real router/transport in use.
                config = copy(backend.config)
                object.__setattr__(config, "providers", (PROVIDERS["gemini"],))
                backend.config = config
            else:
                backend.__class__ = Subclass
            return backend, provider

        monkeypatch.setattr(execution, "_engine", engine)

    with dspy.context(lm=lm):
        assert dspy.Predict("question -> answer")(question="First").answer == "ok"
    origin = recorders[0].records[0].origin
    if case == "custom-url":
        assert transport.requests[0].url.startswith("https://example.invalid/v1beta/")
        assert origin == OriginMetadata("gemini", "wire-revision", None, "gemini-2.5-pro")
    else:
        assert origin == OriginMetadata()


@pytest.mark.parametrize(("module", "helper"), [
    ("dspy.clients.engines.lm15_engine", "_target_facts"),
    ("dspy.clients.engines.lm15_engine", "_publish_source"),
    ("dspy.clients.execution", "_take_source"),
    ("dspy.clients.call_result", "_validated_origin"),
])
def test_optional_source_witness_failures_preserve_predict(monkeypatch, recorders, module, helper):
    def fail(*_):
        raise RuntimeError("synthetic optional source failure")

    monkeypatch.setattr(import_module(module), helper, fail)
    transport = native_transport(monkeypatch, [_signed_answer_reply("wire-revision")])
    with dspy.context(lm=_gemini_lm()):
        assert dspy.Predict("question -> answer")(question="First").answer == "ok"
    assert len(transport.requests) == 1 and recorders[0].records[0].origin == OriginMetadata()


@pytest.mark.parametrize("change", [
    {"provider": "unrecognized"}, {"provider": "google"}, {"provider": None},
    {"resolved_model": ""}, {"resolved_model": " spaced"}, {"resolved_model": "line\nbreak"},
    {"resolved_model": "https://example.invalid"}, {"resolved_model": "model?value"},
    {"resolved_model": 7}, {"resolved_model": None}, {"resolved_model": "a" * 513},
    {"origin_version": True}, {"origin_version": 1}, {"origin_version": 3}, {"extra": None},
    {"route": "alternate"}, {"provider": "anthropic", "reported_model": None},
    {"reported_model": "different"}, {"reported_model": "model#segment"},
])
def test_invalid_cache_origin_is_local_to_its_slot(change):
    response = replace(make_response("same"), provider_data={"modelVersion": "wire"})
    origin = OriginMetadata("gemini", "wire", "gemini-api/v1beta", "routed")
    native = CallResult.native(response, origin=origin)
    data = combine([native, native, native], model_type="chat").dump()
    expected_keys = {"origin_version", "provider", "reported_model", "route", "resolved_model"}
    assert data["origins"][0].keys() == expected_keys
    assert data["origins"][0]["origin_version"] == 2
    data["origins"][1].update(change)
    restored = CallResult.load(data)
    assert restored.response_origins() == (origin, None, origin)
    assert restored.outputs == ["same"] * 3 and restored.responses == (response,) * 3


def test_cache_origin_validation_requires_corroboration_and_keeps_ordinary_errors(monkeypatch):
    response = replace(make_response("same"), provider_data={"modelVersion": "wire"})
    origin = OriginMetadata("gemini", "wire", "gemini-api/v1beta", "routed")
    native = CallResult.native(response, origin=origin)
    data = native.dump()
    module = import_module("dspy.clients.call_result")

    def fail(*_, **__):
        raise RuntimeError("synthetic optional failure")

    for key in ("provider", "resolved_model", "origin_version"):
        incomplete = {**data, "origins": [{k: v for k, v in data["origins"][0].items() if k != key}]}
        assert CallResult.load(incomplete).response_origins() == (None,)
    no_payload = CallResult.native(replace(response, provider_data={})).dump()
    assert CallResult.load({**no_payload, "origins": data["origins"]}).response_origins() == (None,)
    assert CallResult.load({**data, "origins": tuple(data["origins"])}).response_origins() == (None,)
    nullable = OriginMetadata("gemini")
    assert CallResult.load(CallResult.native(response, origin=nullable).dump()).response_origins() == (nullable,)
    assert OriginMetadata("gemini", "wire").model_evidence == "provider-reported"
    monkeypatch.setattr(module, "asdict", fail)
    assert "origins" not in native.dump() and native.dump()["outputs"] == ["same"]
    monkeypatch.setattr(module, "_load_origin", fail)
    restored = CallResult.load(data)
    assert restored.outputs == ["same"] and restored.response_origins() == (None,)
    monkeypatch.setattr(module, "response_from_dict", fail)
    with pytest.raises(RuntimeError, match="synthetic optional failure"):
        CallResult.load(data)
    monkeypatch.setattr(module, "response_to_dict", fail)
    with pytest.raises(RuntimeError, match="synthetic optional failure"):
        native.dump()


def test_declared_provider_and_compatibility_have_no_builtin_origin(monkeypatch, recorders):
    from dspy.clients.engines.litellm_engine import LiteLLMEngine
    from dspy.lm15 import register_provider, unregister_provider
    from tests.clients.test_lm_engine_execution import wire
    from tests.clients.test_registered_providers import _definition

    transport = native_transport(monkeypatch, [wire(answer("declared"))])
    declared = "source-evidence-test"
    register_provider(_definition("https://example.invalid/v1", provider=declared, aliases=()))
    try:
        lm = dspy.LM(f"{declared}/generic-model", engine="lm15", api_key="fake", cache=False)
        with dspy.context(lm=lm):
            assert dspy.Predict("question -> answer")(question="First").answer == "declared"
    finally:
        unregister_provider(declared)
    assert len(transport.requests) == 1

    response = replace(make_response(answer("compatible")), provider_data={"model": "wire"})
    monkeypatch.setattr(LiteLLMEngine, "complete", lambda *_: response)
    lm = dspy.LM("openai/gpt-4o-mini", engine="litellm", cache=False)
    with dspy.context(lm=lm):
        assert dspy.Predict("question -> answer")(question="First").answer == "compatible"
    assert [r.records[0].origin for r in recorders] == [OriginMetadata(), OriginMetadata()]


def test_standalone_engine_returns_typed_response_without_witness():
    from dspy._vendor.lm15.testing import FakeTransport
    from dspy.clients.engines._source_evidence import _source_witness
    from dspy.clients.engines.lm15_engine import LM15Engine
    from dspy.lm15 import Request, RouterConfig

    transport = FakeTransport([_signed_answer_reply("wire")])
    engine = LM15Engine(RouterConfig(api_keys={"gemini": "fake"}, transport=transport))
    try:
        result = engine.complete(Request(model="gemini/gemini-2.5-pro", messages=[Message.user("test")]))
        assert result.message.parts[0].continuation[0].data == {"value": "synthetic"}
        assert _source_witness.get() is None and len(transport.requests) == 1
    finally:
        engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_native_retry_rebinds_source_after_real_provider_failure(monkeypatch, recorders, asynchronous):
    from dspy.clients.engines.lm15_engine import AsyncLM15Engine, LM15Engine

    transport = native_transport(monkeypatch, [
        DualResponse(status=429, body=b'{"error":{"status":"RESOURCE_EXHAUSTED","message":"test retry"}}'),
        _signed_answer_reply("successful-wire"),
    ])
    cls = AsyncLM15Engine if asynchronous else LM15Engine
    original = cls._target
    attempts = []

    def target(self, request, **kwargs):
        provider, routed = original(self, request, **kwargs)
        label = "gemini-2.5-pro-preview" if not attempts else "gemini-2.5-pro"
        attempts.append(label)
        return provider, replace(routed, model=label)

    monkeypatch.setattr(cls, "_target", target)
    monkeypatch.setattr(import_module("dspy.clients.execution"), "_delay", lambda *_: 0)
    lm = dspy.LM("gemini/gemini-2.5-pro", engine="lm15", api_key="fake", cache=False, num_retries=1)
    predict = dspy.Predict("question -> answer")
    with dspy.context(lm=lm):
        result = await predict.acall(question="First") if asynchronous else predict(question="First")
    assert result.answer == "ok"
    assert len(transport.requests) == len(attempts) == 2
    assert all(f"/models/{label}:generateContent" in item.url for label, item in zip(
        attempts, transport.requests, strict=True,
    ))
    assert recorders[0].records[0].origin == OriginMetadata(
        "gemini", "successful-wire", "gemini-api/v1beta", "gemini-2.5-pro",
    )


@pytest.mark.asyncio
async def test_shared_async_engine_keeps_concurrent_sources_separate(monkeypatch, recorders):
    from dspy._vendor.lm15.providers.async_base import AsyncGeminiLM
    from dspy.clients.engines.lm15_engine import AsyncLM15Engine

    transport = native_transport(monkeypatch, [_signed_answer_reply(name, name) for name in ("first", "second")])
    started = asyncio.Event()
    both_entered = asyncio.Event()
    first_done = asyncio.Event()
    original = AsyncGeminiLM.complete
    original_target = AsyncLM15Engine._target
    engines = []

    def target(self, request, **kwargs):
        engines.append(self)
        return original_target(self, request, **kwargs)

    async def complete(self, request):
        if "first" in request.messages[-1].parts[0].text:
            started.set()
            await both_entered.wait()
            result = await original(self, request)
            first_done.set()
            return result
        both_entered.set()
        await first_done.wait()
        return await original(self, request)

    monkeypatch.setattr(AsyncLM15Engine, "_target", target)
    monkeypatch.setattr(AsyncGeminiLM, "complete", complete)
    predict = dspy.Predict("question -> answer")
    with dspy.context(lm=_gemini_lm()):
        first = asyncio.create_task(predict.acall(question="first"))
        await asyncio.wait_for(started.wait(), 5)
        second = asyncio.create_task(predict.acall(question="second"))
        outputs = await asyncio.wait_for(asyncio.gather(first, second), 5)
    assert [output.answer for output in outputs] == ["ok", "ok"]
    assert len(transport.requests) == len(engines) == 2 and engines[0] is engines[1]
    for recorder in recorders:
        record, = recorder.records
        name = record.input_snapshot["question"]
        assert record.origin.reported_model == name and record.origin.resolved_model == "gemini-2.5-pro"
        assert record.message.parts[0].continuation[0].data["value"] == name


@pytest.mark.asyncio
async def test_native_cancellation_drops_attempt_before_publication(monkeypatch, recorders):
    from dspy._vendor.lm15.providers.async_base import AsyncGeminiLM
    from dspy.clients.engines._source_evidence import _source_witness

    native_transport(monkeypatch, [])
    started = asyncio.Event()
    witnesses = []

    async def complete(*_):
        witnesses.append(_source_witness.get())
        started.set()
        await asyncio.Future()

    monkeypatch.setattr(AsyncGeminiLM, "complete", complete)
    with dspy.context(lm=_gemini_lm()):
        task = asyncio.create_task(dspy.Predict("question -> answer").acall(question="First"))
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    witness, = witnesses
    assert witness.started and not witness.active and witness.observed is None
    assert not recorders[0].records and recorders[0].state is _State.DISCARDED


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_stream_preserves_ordered_reasoning_text_and_signed_tool(monkeypatch, recorders, asynchronous):
    body = {
        "modelVersion": "stream-wire",
        "candidates": [{
            "content": {"role": "model", "parts": [
                {"text": "Thinking", "thought": True, "thoughtSignature": "synthetic-thought"},
                {"text": "[[ ## note ## ]]\nstreamed\n\n[[ ## completed ## ]]"},
                {"functionCall": {"id": "known-id", "name": "_lookup", "args": {"query": "x"}},
                 "thoughtSignature": "synthetic-tool"},
            ]},
            "finishReason": "STOP",
        }],
    }
    transport = native_transport(monkeypatch, [DualResponse(
        status=200, body=b"", chunks=[f"data: {json.dumps(body)}\n\n".encode()],
    )])
    predict = dspy.Predict(_ToolTurn)
    stream = dspy.streamify(
        predict, is_async_program=asynchronous, stream_listeners=[dspy.streaming.StreamListener("note")],
    )
    with dspy.context(lm=_gemini_lm(), adapter=dspy.ChatAdapter(use_native_function_calling=True)):
        out = [chunk async for chunk in stream(
            question={"value": 1}, prior=dspy.History(messages=[]), functions=[dspy.Tool(_lookup)],
        )]
    assert len(transport.requests) == 1 and ":streamGenerateContent" in transport.requests[0].url
    assert out[-1].note == "streamed" and out[-1].tool_calls.tool_calls[0].id == "known-id"
    record, = recorders[0].records
    assert out[-1]._native_record is record
    entry = out[-1].to_history_entry(inputs={"question": {"value": 1}, "mode": "default"})
    history = dspy.History(messages=[entry])
    restored = dspy.History.model_validate_json(history.model_dump_json())
    assert restored.messages[0][_NATIVE_RECORD_KEY]._integrity == record._integrity
    assert record.origin == OriginMetadata("gemini", "stream-wire", "gemini-api/v1beta", "gemini-2.5-pro")
    thinking, text, call = record.message.parts
    assert isinstance(thinking, ThinkingPart) and thinking.continuation[0].data["value"] == "synthetic-thought"
    assert isinstance(text, TextPart) and "streamed" in text.text
    assert isinstance(call, ToolCallPart) and call.continuation[0].data["value"] == "synthetic-tool"


@pytest.mark.asyncio
@pytest.mark.parametrize("cleanup", [False, True])
async def test_stream_failure_after_end_does_not_publish_or_cache(monkeypatch, recorders, cleanup):
    from dspy._vendor.lm15.providers.gemini import GeminiLM
    from dspy.utils.exceptions import LMStreamAssemblyError, LMUnexpectedError

    def body(label):
        return {
            "modelVersion": label,
            "candidates": [{"content": {"role": "model", "parts": [{"text": answer("ok")}]}, "finishReason": "STOP"}],
        }
    transport = native_transport(monkeypatch, [
        DualResponse(status=200, body=b"", chunks=[f"data: {json.dumps(body(label))}\n\n".encode()])
        for label in ("discarded", "accepted")
    ])
    original = GeminiLM.stream

    def malformed(self, request):
        for event in original(self, request):
            yield event
            if event.type == "end":
                yield event

    class FailingClose:
        def __init__(self, source):
            self.source = source

        def __iter__(self):
            return self

        def __next__(self):
            return next(self.source)

        def close(self):
            self.source.close()
            raise RuntimeError("synthetic cleanup failure")

    def bad_cleanup(self, request):
        return FailingClose(original(self, request))

    lm = dspy.LM("gemini/gemini-2.5-pro", engine="lm15", api_key="fake", cache=True, num_retries=0)
    stream = dspy.streamify(
        dspy.Predict("question -> answer"), stream_listeners=[dspy.streaming.StreamListener("answer")],
    )
    config = {"rollout_id": uuid4().hex}
    with dspy.context(lm=lm):
        with monkeypatch.context() as fault:
            fault.setattr(GeminiLM, "stream", bad_cleanup if cleanup else malformed)
            with pytest.raises(LMUnexpectedError if cleanup else LMStreamAssemblyError) as failure:
                async for _ in stream(question="First", config=config):
                    pass
            if cleanup:
                assert "synthetic cleanup failure" in str(failure.value)
        outputs = [item async for item in stream(question="First", config=config)]
    assert outputs[-1].answer == "ok" and len(transport.requests) == 2
    assert not recorders[0].records and recorders[1].records[0].origin.reported_model == "accepted"


def test_optional_surface_selector_failure_preserves_complete(monkeypatch, recorders):
    from dspy._vendor.lm15.providers.gemini import GeminiLM

    transport = native_transport(monkeypatch, [_signed_answer_reply("wire")])
    original = GeminiLM._should_use_live_completion
    inspected = []

    def selector(self, request):
        inspected.append(request.model)
        if len(inspected) == 1:
            raise RuntimeError("synthetic inspection failure")
        return original(self, request)

    monkeypatch.setattr(GeminiLM, "_should_use_live_completion", selector)
    with dspy.context(lm=_gemini_lm()):
        assert dspy.Predict("question -> answer")(question="First").answer == "ok"
    assert inspected[0] == "gemini-2.5-pro" and len(transport.requests) == 1
    assert ":generateContent" in transport.requests[0].url
    assert recorders[0].records[0].origin == OriginMetadata("gemini", "wire", None, "gemini-2.5-pro")


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit_transport", [False, True])
async def test_native_live_stream_and_cache_have_unknown_route(monkeypatch, recorders, explicit_transport):
    from dspy._vendor.lm15.providers.gemini import GeminiLM
    from dspy.clients.engines.lm15_engine import LM15Engine
    from dspy.lm15 import StreamDeltaEvent, StreamEndEvent, StreamStartEvent, TextDelta

    model = "gemini-2.5-pro" if explicit_transport else "gemini-2.5-flash-live-preview"
    transport = native_transport(monkeypatch, [])
    branches = []

    def offline_live(self, request):
        branches.append((request.model, (request.config.extensions or {}).get("transport")))
        yield StreamStartEvent(model=request.model)
        yield StreamDeltaEvent(delta=TextDelta(text=answer("alternate"), part_index=0))
        yield StreamEndEvent(finish_reason="stop")

    monkeypatch.setattr(GeminiLM, "_stream_via_live_completion", offline_live)
    if explicit_transport:
        original = LM15Engine._target

        def target(self, request, **kwargs):
            provider, routed = original(self, request, **kwargs)
            config = replace(routed.config, extensions={**(routed.config.extensions or {}), "transport": "websocket"})
            return provider, replace(routed, config=config)

        monkeypatch.setattr(LM15Engine, "_target", target)

    lm = dspy.LM(f"gemini/{model}", engine="lm15", api_key="fake", cache=True, num_retries=0)
    stream = dspy.streamify(dspy.Predict("question -> answer"), stream_listeners=[dspy.streaming.StreamListener("answer")])
    config = {"rollout_id": uuid4().hex}
    with dspy.context(lm=lm):
        live = [value async for value in stream(question="First", config=config)]
        monkeypatch.setattr(
            import_module("dspy.clients.execution"), "_engine",
            lambda *_: pytest.fail("cache hit unexpectedly selected an engine"),
        )
        cached = [value async for value in stream(question="First", config=config)]
    assert live[-1].answer == cached[-1].answer == "alternate"
    assert branches == [(model, "websocket" if explicit_transport else None)] and not transport.requests
    assert all(recorder.state is _State.SEALED for recorder in recorders)
    first, second = [recorder.records[0] for recorder in recorders]
    assert first.message == second.message == Message.assistant(answer("alternate"))
    assert first.origin == second.origin == OriginMetadata("gemini", None, None, model)
