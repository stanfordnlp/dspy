import asyncio
from dataclasses import replace

import pytest

import dspy
from dspy.adapters.base import _format_for_request
from dspy.clients import execution
from dspy.lm15 import Message, Request
from dspy.primitives._native_history import (
    _assemble_history_request,
    _bind_request_history,
    _HistoryAlternative,
    _seal_associations,
    _take_request_history,
)
from dspy.primitives.native_record import _NATIVE_RECORD_KEY, _message_key
from tests.adapters.test_native_history_codec import entry_for
from tests.predict.test_native_record import answer
from tests.test_utils.engines import make_response, recording_lm


class Turn(dspy.Signature):
    question: str = dspy.InputField()
    conversation: dspy.History = dspy.InputField()
    answer: dict = dspy.OutputField()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("seed", [None, 100])
async def test_actual_adapter_candidate_prepare_and_ordinary_cache_key(monkeypatch, asynchronous, seed):
    entry = entry_for()
    ordinary = {k: v for k, v in entry.items() if k != _NATIVE_RECORD_KEY}
    before, after = [], []
    original = execution.prepare

    def spy(lm, prompt, options, **kwargs):
        result = original(lm, prompt, options, **kwargs)
        (after if result._native_history is not None else before).append((prompt, result, result.key(lm)))
        return result

    monkeypatch.setattr(execution, "prepare", spy)
    lm = recording_lm([make_response(answer('{"nested": [1]}'))] * 4)
    adapter = dspy.ChatAdapter()
    options = {"n": 2, "rollout_id": 12}
    if seed is not None:
        options["seed"] = seed
    for stored in (ordinary, entry):
        inputs = {"question": "next", "conversation": dspy.History(messages=[stored])}
        kwargs = {"lm_kwargs": dict(options), "signature": Turn, "demos": [{**ordinary}], "inputs": inputs}
        if asynchronous:
            await adapter.acall(lm, **kwargs)
        else:
            adapter(lm, **kwargs)
    assert len(before) == len(after) == 2
    for (old, _, key), (actual, prepared, native_key) in zip(before, after, strict=True):
        assert old == actual and native_key == key
        assert prepared._native_history.request is prepared.request
        alt, = prepared._native_history.associations.alternatives
        assert (alt.start, alt.stop) == (3, 4)
        mixed = _assemble_history_request(prepared._native_history, {0})
        assert mixed.messages[:3] == prepared.request.messages[:3]
        assert _message_key(mixed.messages[3]) == _message_key(entry[_NATIVE_RECORD_KEY].message)
        assert mixed.messages[4:] == prepared.request.messages[4:]
        assert _take_request_history(lm, actual) is None
    assert [row[1].request.config.seed for row in after] == ([None, None] if seed is None else [100, 101])
    assert after[0][1]._native_history.associations.alternatives[0].record is not (
        after[1][1]._native_history.associations.alternatives[0].record
    )
    assert lm.engine.requests[:2] == lm.engine.requests[2:]


@pytest.mark.asyncio
async def test_request_scope_exact_once_nested_and_child():
    record = entry_for()[_NATIVE_RECORD_KEY]
    req = Request("test/model", [Message.assistant("ordinary")])
    association = _seal_associations(req.messages, [_HistoryAlternative(0, 1, record)])
    lm = recording_lm()
    with _bind_request_history(lm, req, association):
        assert _take_request_history(lm, replace(req)) is None
        assert _take_request_history(object(), req) is None

        async def child():
            return _take_request_history(lm, req)

        assert await asyncio.create_task(child()) is None
        assert await asyncio.to_thread(_take_request_history, lm, req) is None
        with _bind_request_history(lm, req, None):
            assert _take_request_history(lm, req) is None
        prepared = execution.prepare(lm, None, {"request": req})
        assert prepared._native_history.request is prepared.request
        assert _take_request_history(lm, req) is None
    assert _take_request_history(lm, req) is None


@pytest.mark.parametrize("custom", [True, False])
def test_public_prompt_and_custom_history_paths(custom):
    class CustomHistory(dspy.History):
        pass

    history = (CustomHistory if custom else dspy.History)(messages=[entry_for()])
    inputs = {"question": "next", "conversation": history}
    adapter = dspy.ChatAdapter()
    ordinary = adapter.format(Turn, [], inputs)
    prompt, sidecar = _format_for_request(adapter, Turn, Turn, [], inputs)
    assert prompt == ordinary
    assert (sidecar is None) == custom
    assert "_native" not in repr(prompt)


@pytest.mark.parametrize("stream_source", [False, True])
@pytest.mark.parametrize("second_async", [False, True])
@pytest.mark.asyncio
async def test_gemini_normalized_ids_and_ordinary_second_wire(monkeypatch, stream_source, second_async):
    import json

    from dspy.adapters.types.tool import ToolCallResults
    from dspy.lm15 import ToolCallPart
    from tests.clients.test_lm_engine_execution import DualResponse, native_transport
    from tests.predict.test_native_record import _gemini_lm, _gemini_reply, _lookup, _ToolTurn

    note = "[[ ## note ## ]]\nchecking\n\n[[ ## completed ## ]]"
    body = {
        "modelVersion": "gemini-2.5-pro",
        "candidates": [{"content": {"role": "model", "parts": [
            {"text": "Private", "thought": True, "thoughtSignature": "hidden-history-thought"},
            {"text": note},
            {"functionCall": {"name": "_lookup", "args": {"query": "a"}}, "thoughtSignature": "call-state-a"},
            {"functionCall": {"name": "_lookup", "args": {"query": "b"}}, "thoughtSignature": "call-state-b"},
        ]}, "finishReason": "STOP"}],
    }
    fixture = DualResponse(
        status=200, body=json.dumps(body).encode() if not stream_source else b"",
        chunks=[f"data: {json.dumps(body)}\n\n".encode()] if stream_source else None,
    )
    def next_reply():
        if not stream_source:
            return _gemini_reply(note)
        final_body = {"modelVersion": "gemini-2.5-pro", "candidates": [
            {"content": {"role": "model", "parts": [{"text": note}]}, "finishReason": "STOP"},
        ]}
        return DualResponse(status=200, body=b"", chunks=[f"data: {json.dumps(final_body)}\n\n".encode()])

    transport = native_transport(monkeypatch, [fixture, next_reply(), next_reply()])
    lm = _gemini_lm()
    adapter = dspy.ChatAdapter(use_native_function_calling=True)
    program = dspy.Predict(_ToolTurn)
    functions = [dspy.Tool(_lookup)]
    options = {"question": {"value": 1}, "prior": dspy.History(messages=[]), "functions": functions}
    with dspy.context(lm=lm, adapter=adapter):
        if stream_source:
            stream = dspy.streamify(program, stream_listeners=[dspy.streaming.StreamListener("note")])
            pred = [item async for item in stream(**options)][-1]
        else:
            pred = program(**options)
    entry = pred.to_history_entry(inputs={"question": options["question"], "mode": "default"})
    record = entry[_NATIVE_RECORD_KEY]
    calls = pred.tool_calls
    saved_calls = [part for part in record.message.parts if type(part) is ToolCallPart]
    assert len(saved_calls) == 2
    assert [p.id for p in saved_calls] == [c.id for c in calls.tool_calls]
    assert len({p.id for p in saved_calls}) == 2 and all(p.id for p in saved_calls)
    assert [p.continuation[0].data["value"] for p in saved_calls] == ["call-state-a", "call-state-b"]
    results = ToolCallResults.from_tool_calls_and_values(calls, [{"ok": 1}, "failed"], [False, True])
    entry["tool_calls"] = calls.model_copy(update={"tool_call_results": results})
    plain = {key: value for key, value in entry.items() if key != _NATIVE_RECORD_KEY}
    history = dspy.History.model_validate_json(dspy.History(messages=[entry]).model_dump_json())

    calls_seen = []
    prepare = execution.prepare

    def spy(lm, prompt, options, **kwargs):
        prepared = prepare(lm, prompt, options, **kwargs)
        calls_seen.append((prepared, prepared.key(lm)))
        return prepared

    monkeypatch.setattr(execution, "prepare", spy)
    with dspy.context(lm=lm, adapter=adapter):
        for prior in (dspy.History(messages=[plain]), history):
            inputs = {**options, "prior": prior}
            if stream_source:
                stream = dspy.streamify(
                    program, is_async_program=second_async, stream_listeners=[dspy.streaming.StreamListener("note")],
                )
                out = [item async for item in stream(**inputs)]
                assert out[-1].note == "checking"
            elif second_async:
                await program.acall(**inputs)
            else:
                program(**inputs)
    assert len(transport.requests) == 3
    assert (":streamGenerateContent" in transport.requests[2].url) == stream_source
    assert transport.requests[1].body == transport.requests[2].body
    assert b"hidden-history-thought" not in transport.requests[2].body
    (without, first_key), (with_history, second_key) = calls_seen
    assert first_key == second_key and without.request == with_history.request
    assert without._native_history is None
    alt, = with_history._native_history.associations.alternatives
    mixed = _assemble_history_request(with_history._native_history, {0})
    assert _message_key(mixed.messages[alt.start]) == _message_key(record.message)
    assert mixed.messages[alt.start + 1] is with_history.request.messages[alt.stop]
    assert [p.id for p in mixed.messages[alt.start + 1].parts] == [c.id for c in calls.tool_calls]



@pytest.mark.parametrize("supported", [False, True])
def test_actual_tool_media_mapping_keeps_empty_and_nonempty_ranges(monkeypatch, supported):
    from dspy.adapters import base
    from dspy.lm15 import ImagePart, ToolResultPart

    lm = recording_lm()
    record = entry_for()[_NATIVE_RECORD_KEY]
    image = ImagePart(media_type="image/png", url="https://example.test/image.png")
    result = Message.tool([ToolResultPart("call", [image, image], name="lookup", is_error=True)])
    ordinary = Request("test/model", [
        Message.user("first"), Message.assistant("first reply"), result,
        Message.user("second"), Message.assistant("second reply"),
    ])
    ranges = [_HistoryAlternative(1, 2, record), _HistoryAlternative(4, 4, record),
              _HistoryAlternative(4, 5, record)]
    association = _seal_associations(ordinary.messages, ranges)
    monkeypatch.setattr(base, "tool_result_media", lambda *_: {"image"} if supported else set())
    mapped, boundaries = base._place_tool_result_media_with_boundaries(ordinary, lm, {})
    assert mapped == base._place_tool_result_media(ordinary, lm, {})
    from dspy.primitives._native_history import _rebase_associations

    rebound = _rebase_associations(association, mapped.messages, boundaries)
    offset = int(not supported)
    assert [(alt.start, alt.stop) for alt in rebound.alternatives] == [(1, 2), (4+offset, 4+offset), (4+offset, 5+offset)]
    assert mapped.messages[2].parts[0].is_error
    if supported:
        assert mapped is ordinary
    else:
        assert [part for part in mapped.messages[3].parts if type(part) is ImagePart] == [image, image]
    assert mapped.messages[4+offset] is ordinary.messages[4]


def test_standard_developer_prefix_and_proxy_rejection():
    from dspy.adapters.base import _request_history_handoff
    from dspy.clients.requests import build_request

    lm = recording_lm(model_type="responses", use_developer_role=True)
    adapter = dspy.ChatAdapter()
    inputs = {"question": "next", "conversation": dspy.History(messages=[entry_for()])}
    prompt, association = _format_for_request(adapter, Turn, Turn, [], inputs)
    req = build_request(lm, prompt, {})
    assert req.system is None and req.messages[0] == Message.developer(prompt.system)
    mapped = _request_history_handoff(prompt, association, req, lm)
    assert [(alt.start, alt.stop) for alt in mapped.alternatives] == [(2, 3)]
    lm._build_adapter_request = lambda *_: req
    assert _request_history_handoff(prompt, association, build_request(lm, prompt, {}), lm) is None


def test_snapshot_message_change_withdraws_only_optional_association(monkeypatch):
    lm = recording_lm()
    record = entry_for()[_NATIVE_RECORD_KEY]
    req = Request("test/model", [Message.assistant("ordinary")])
    association = _seal_associations(req.messages, [_HistoryAlternative(0, 1, record)])
    replacement = replace(req, messages=(Message.assistant("snapshot edit"),))
    monkeypatch.setattr(execution, "snapshot_request", lambda _: replacement)
    with _bind_request_history(lm, req, association):
        call = execution.prepare(lm, req, {})
        assert call.request is replacement and call._native_history is None


@pytest.mark.asyncio
async def test_binding_cancellation_closes_inherited_witness():
    lm = recording_lm()
    req = Request("test/model", [Message.assistant("historic")])
    association = _seal_associations(req.messages, [_HistoryAlternative(0, 1, entry_for()[_NATIVE_RECORD_KEY])])
    waiting = asyncio.Event()

    async def run():
        with _bind_request_history(lm, req, association):
            waiting.set()
            try:
                await asyncio.Event().wait()
            finally:
                assert _take_request_history(object(), req) is None
        pytest.fail("cancellation was swallowed")

    task = asyncio.create_task(run())
    await waiting.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert _take_request_history(lm, req) is None



def test_real_json_fallback_and_cache_hit_stay_ordinary(monkeypatch):
    from tests.clients.test_lm_engine_execution import native_transport
    from tests.predict.test_native_record import _gemini_lm, _gemini_reply

    entry = entry_for()
    inputs = {"question": "next", "conversation": dspy.History(messages=[entry])}
    seen = []
    prepare = execution.prepare

    def spy(lm, request, options, **kwargs):
        call = prepare(lm, request, options, **kwargs)
        seen.append((request, call, call.key(lm)))
        return call

    monkeypatch.setattr(execution, "prepare", spy)
    transport = native_transport(monkeypatch, [
        _gemini_reply("invalid Chat fields"),
        _gemini_reply('{"answer":{"nested":[1]}}'),
    ])
    lm = _gemini_lm()
    lm.cache = True
    adapter = dspy.ChatAdapter()
    for _ in range(2):
        result = adapter(lm, lm_kwargs={}, signature=Turn, demos=[], inputs=inputs)
        assert result == [{"answer": {"nested": [1]}}]
    assert len(transport.requests) == 2 and len(seen) == 4
    assert seen[0][2] == seen[2][2] and seen[1][2] == seen[3][2]
    assert seen[0][2] != seen[1][2]
    for request, call, _ in seen:
        assert call.request == request and call._native_history.request is call.request
        alt, = call._native_history.associations.alternatives
        assert (alt.start, alt.stop) == (1, 2)
    assert seen[0][1]._native_history is not seen[1][1]._native_history


def test_builtin_class_override_withdraws_format_witness(monkeypatch):
    adapter = dspy.ChatAdapter()
    inputs = {"question": "next", "conversation": dspy.History(messages=[entry_for()])}
    original = dspy.ChatAdapter.format_user_message_content

    def override(self, *args, **kwargs):
        return original(self, *args, **kwargs)

    monkeypatch.setattr(dspy.ChatAdapter, "format_user_message_content", override)
    prompt, association = _format_for_request(adapter, Turn, Turn, [], inputs)
    assert prompt == adapter.format(Turn, [], inputs)
    assert association is None

@pytest.mark.asyncio
@pytest.mark.parametrize("keyword", [False, True])
async def test_async_witness_is_consumed_before_prepare_worker(monkeypatch, keyword):
    from threading import current_thread

    from dspy.primitives import _native_history as history

    owner, owner_task = current_thread(), asyncio.current_task()
    lm = recording_lm([make_response("ordinary result")])
    req = Request("test/model", [Message.assistant("ordinary")])
    association = _seal_associations(req.messages, [_HistoryAlternative(0, 1, entry_for()[_NATIVE_RECORD_KEY])])
    consume, prepare = history._take_request_history, execution.prepare
    seen = []

    def owning_consume(actual_lm, actual_request):
        assert current_thread() is owner and asyncio.current_task() is owner_task
        assert actual_lm is lm and actual_request is req
        seen.append("owner")
        return consume(actual_lm, actual_request)

    def worker(actual_lm, prompt, options, **kwargs):
        assert current_thread() is not owner and consume(lm, req) is None
        handoff = kwargs["_history_handoff"]
        assert handoff.lm is lm and handoff.request is req
        assert handoff.associations.alternatives[0].record is not association.alternatives[0].record
        prepared = prepare(actual_lm, prompt, options, **kwargs)
        assert prepared._native_history.request is prepared.request
        assert prepared._native_history.associations.keys == association.keys
        seen.append("worker")
        return prepared

    def unexpected(*args):
        pytest.fail("async prepare consulted the inherited witness")

    monkeypatch.setattr(history, "_take_request_history", owning_consume)
    monkeypatch.setattr(execution, "_take_request_history", unexpected)
    monkeypatch.setattr(execution, "prepare", worker)
    with _bind_request_history(lm, req, association):
        response = await (lm.acall(request=req) if keyword else lm.acall(req))
        assert response.message == Message.assistant("ordinary result")
        assert consume(lm, req) is None
    assert seen == ["owner", "worker"]


@pytest.mark.parametrize("change", ["lm", "request", "order", "nested", "missing"])
def test_async_prepare_rejects_invalid_handoff(change):
    from dspy.lm15 import DataPart
    from dspy.primitives._native_history import _take_async_request_history

    lm = recording_lm()
    req = Request("test/model", [Message.assistant([DataPart({"value": 1})]), Message.user("next")])
    association = _seal_associations(req.messages, [_HistoryAlternative(0, 1, entry_for()[_NATIVE_RECORD_KEY])])
    with _bind_request_history(lm, req, association):
        handoff = _take_async_request_history(lm, req, {})
        assert handoff is not None and _take_request_history(lm, req) is None
        if change == "lm":
            lm = recording_lm()
        elif change == "request":
            req = replace(req)
        elif change == "order":
            object.__setattr__(req, "messages", req.messages[::-1])
        elif change == "nested":
            req.messages[0].parts[0].value["value"] = 2
        else:
            handoff = None
        call = execution.prepare(lm, req, {}, asynchronous=True, _history_handoff=handoff)
    assert call._native_history is None and call.request == req


@pytest.mark.asyncio
async def test_concurrent_async_adapters_preserve_separate_records(monkeypatch):
    first = entry_for()
    second = {**first, _NATIVE_RECORD_KEY: replace(first[_NATIVE_RECORD_KEY], message=Message.assistant("second"))}
    prepare = execution.prepare
    seen = {}

    def spy(lm, prompt, options, **kwargs):
        call = prepare(lm, prompt, options, **kwargs)
        alt, = call._native_history.associations.alternatives
        seen[lm] = _message_key(alt.record.message)
        return call

    monkeypatch.setattr(execution, "prepare", spy)
    adapter = dspy.ChatAdapter()
    lms = [recording_lm([make_response(answer('{"nested":[1]}'))]) for _ in range(2)]

    async def invoke(lm, row):
        inputs = {"question": "next", "conversation": dspy.History(messages=[row])}
        return await adapter.acall(lm, lm_kwargs={}, signature=Turn, demos=[], inputs=inputs)

    await asyncio.gather(invoke(lms[0], first), invoke(lms[1], second))
    assert seen == {lm: _message_key(row[_NATIVE_RECORD_KEY].message)
                    for lm, row in zip(lms, (first, second), strict=True)}



def test_reasoning_fallback_plan_collision_in_prepared_sidecar(monkeypatch):
    sig = dspy.Signature("question, plan, conversation: History -> answer", custom_types={"History": dspy.History})
    program = dspy.ChainOfThought(sig)
    text = "[[ ## plan_2 ## ]]\nworking\n[[ ## answer ## ]]\ndone\n[[ ## completed ## ]]"
    lm = recording_lm([make_response(text), make_response(text)])
    adapter = dspy.ChatAdapter()
    config = {"reasoning_effort": "none"}
    with dspy.context(lm=lm, adapter=adapter):
        first = program(question="First", plan="application", conversation=dspy.History(messages=[]), config=config)
        entry = first.to_history_entry(inputs={"question": "First", "plan": "application"})
        prepare = execution.prepare
        seen = []

        def spy(*args, **kwargs):
            prepared = prepare(*args, **kwargs)
            seen.append(prepared)
            return prepared

        monkeypatch.setattr(execution, "prepare", spy)
        program(question="Next", plan="new", conversation=dspy.History(messages=[entry]), config=config)
    call, = seen
    alt, = call._native_history.associations.alternatives
    assert "[[ ## plan_2 ## ]]" in call.request.messages[alt.start].parts[0].text
    assert "[[ ## plan ## ]]" in call.request.messages[alt.start - 1].parts[0].text
    assert set(alt.record.parsed_snapshot) == {"reasoning", "answer"}
    assert _message_key(alt.record.message) == _message_key(entry[_NATIVE_RECORD_KEY].message)


def test_format_callback_mutation_withdraws_prompt_association():
    from dspy.utils.callback import BaseCallback

    class Update(BaseCallback):
        def on_adapter_format_end(self, call_id, outputs, exception=None):
            if outputs is not None:
                object.__setattr__(outputs, "messages", (*outputs.messages[:-1], Message.user("callback edit")))

    adapter = dspy.ChatAdapter(callbacks=[Update()])
    inputs = {"question": "next", "conversation": dspy.History(messages=[entry_for()])}
    prompt, association = _format_for_request(adapter, Turn, Turn, [], inputs)
    assert association is None
    assert prompt.messages[-1] == Message.user("callback edit")


@pytest.mark.asyncio
async def test_async_worker_error_and_cancellation_close_witness(monkeypatch):
    from threading import Event

    from dspy.primitives import _native_history as history

    lm = recording_lm()
    req = Request("test/model", [Message.assistant("ordinary")])
    association = _seal_associations(req.messages, [_HistoryAlternative(0, 1, entry_for()[_NATIVE_RECORD_KEY])])
    witnesses = []
    started, release = asyncio.Event(), Event()
    loop = asyncio.get_running_loop()

    def worker(*args, **kwargs):
        assert kwargs["_history_handoff"] is not None
        loop.call_soon_threadsafe(started.set)
        release.wait(timeout=5)
        raise RuntimeError("worker failure")

    async def invoke():
        with _bind_request_history(lm, req, association):
            witnesses.append(history._request_history.get())
            await lm.acall(req)

    monkeypatch.setattr(execution, "prepare", worker)
    task = asyncio.create_task(invoke())
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        assert witnesses[-1].consumed
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    assert not witnesses[-1].active and witnesses[-1].request is None
    with pytest.raises(RuntimeError, match="worker failure"):
        await invoke()
    assert not witnesses[-1].active and _take_request_history(lm, req) is None



@pytest.mark.parametrize("adapter_type", [dspy.ChatAdapter, dspy.JSONAdapter, dspy.XMLAdapter])
@pytest.mark.parametrize("nested", [False, True])
def test_recursive_format_callbacks_keep_exact_witnesses(adapter_type, nested):
    from dspy.primitives import _native_history as history
    from dspy.utils.callback import BaseCallback

    first = entry_for()
    second = {**first, _NATIVE_RECORD_KEY: replace(first[_NATIVE_RECORD_KEY], message=Message.assistant("inner saved"))}
    inputs = {"question": "next", "conversation": dspy.History(messages=[first])}
    inner_inputs = {**inputs, "conversation": dspy.History(messages=[second])}
    demos = []
    seen = []

    class Reenter(BaseCallback):
        entered = False

        def on_adapter_format_start(self, call_id, instance, inputs):
            witness = history._format_history.get()
            seen.append(witness)
            if self.entered:
                return
            self.entered = True
            assert inputs["demos"] is demos
            assert inputs["inputs"] is outer_inputs
            if nested:
                with history._history_format_scope(instance, Turn, Turn, demos, inner_inputs, enabled=False):
                    assert history._format_history.get() is None
                    assert history._claim_history_format(instance, Turn, demos, outer_inputs) is None
                self.inner, self.inner_association = _format_for_request(instance, Turn, Turn, demos, inner_inputs)
            else:
                self.inner = instance.format(inputs["signature"], inputs["demos"], inputs["inputs"])
            assert history._format_history.get() is witness

    outer_inputs = inputs
    callback = Reenter()
    adapter = adapter_type(callbacks=[callback])
    outer, association = _format_for_request(adapter, Turn, Turn, demos, inputs)
    ordinary = adapter_type().format(Turn, demos, inputs)
    assert outer == callback.inner == ordinary and outer is not callback.inner
    assert history._format_history.get() is None
    assert len(seen) == 2 and (seen[0] is not seen[1]) == nested
    assert all(not w.active and w.prompt is None and w.associations is None for w in seen)
    if nested:
        assert association.messages[0] is outer.messages[0]
        assert callback.inner_association.messages[0] is callback.inner.messages[0]
        assert _message_key(association.alternatives[0].record.message) == _message_key(first[_NATIVE_RECORD_KEY].message)
        assert callback.inner_association.alternatives[0].record.message == second[_NATIVE_RECORD_KEY].message
    else:
        assert association is None
    fresh, proof = _format_for_request(adapter_type(), Turn, Turn, demos, inputs)
    assert proof.messages[0] is fresh.messages[0]


@pytest.mark.asyncio
async def test_format_scope_rejects_inherited_context_and_late_writes():
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context

    from dspy.primitives import _native_history as history

    adapter = dspy.ChatAdapter()
    inputs = {"question": "next", "conversation": dspy.History(messages=[entry_for()])}
    demos = []
    with history._history_format_scope(adapter, Turn, Turn, demos, inputs, enabled=True) as witness:
        prompt = adapter.format(Turn, demos, inputs)
        assert witness.prompt is prompt
        alternative = witness.associations.alternatives

        def foreign():
            assert history._claim_history_format(adapter, Turn, demos, inputs) is None
            history._publish_prompt_history(witness, prompt, alternative)
            assert history._take_prompt_history(witness, prompt) is None

        async def child():
            foreign()

        await asyncio.create_task(child())
        with ThreadPoolExecutor(1) as pool:
            pool.submit(copy_context().run, foreign).result()
        inherited = copy_context()
        assert history._take_prompt_history(witness, prompt).messages[0] is prompt.messages[0]
    inherited.run(foreign)
    assert witness.prompt is None and witness.associations is None and not witness.active


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("supported", [False, True])
async def test_combined_demo_developer_media_pipeline(monkeypatch, asynchronous, supported):
    from dspy.adapters import base
    from dspy.adapters.types.tool import ToolCallResults, ToolCalls
    from dspy.lm15 import ImagePart, ToolCallPart
    from tests.predict.test_native_record import _lookup, _ToolTurn

    class FunctionLM(dspy.LM):
        @property
        def supports_function_calling(self):
            return True

    fixture = recording_lm([make_response("[[ ## note ## ]]\nnext\n[[ ## completed ## ]]")] * 4)
    lm = FunctionLM("test/model", engine=fixture.engine, async_engine=fixture.async_engine,
                    cache=False, model_type="responses", use_developer_role=True)
    adapter = dspy.ChatAdapter(use_native_function_calling=True)
    calls = ToolCalls.from_dict_list([{"id": "image-call", "name": "_lookup", "args": {"query": "img"}}])
    image = dspy.Image("https://example.test/image.png")
    results = ToolCallResults.from_tool_calls_and_values(calls, [[image, image]], [True])
    media_row = {"question": {"media": True}, "mode": "default", "note": "image result",
                 "tool_calls": calls.model_copy(update={"tool_call_results": results})}
    protected = entry_for()
    empty_calls = ToolCalls(tool_calls=[])
    record = replace(protected[_NATIVE_RECORD_KEY], input_snapshot={"question": {"later": True}, "mode": "default"},
                     parsed_snapshot={"note": "later", "tool_calls": empty_calls})
    later = {**record.input_snapshot, **record.parsed_snapshot, _NATIVE_RECORD_KEY: record}
    bare = {k: v for k, v in later.items() if k != _NATIVE_RECORD_KEY}
    empty = replace(record, input_snapshot={"question": {"empty": True}, "mode": "default"},
                    parsed_snapshot={"note": None, "tool_calls": empty_calls})
    empty_row = {**empty.input_snapshot, **empty.parsed_snapshot, _NATIVE_RECORD_KEY: empty}
    plain_empty = {k: v for k, v in empty_row.items() if k != _NATIVE_RECORD_KEY}
    demos = [{"question": {"demo": i}, "mode": "default", "note": f"demo{i}"} for i in (1, 2)]
    demos.insert(1, {"question": {"ignored_input_only_demo": True}})
    monkeypatch.setattr(base, "tool_result_media", lambda *_: {"image"} if supported else set())
    prepare, seen = execution.prepare, []

    def spy(actual_lm, prompt, options, **kwargs):
        call = prepare(actual_lm, prompt, options, **kwargs)
        seen.append((prompt, call, call.key(actual_lm)))
        return call

    monkeypatch.setattr(execution, "prepare", spy)
    for row, last in ((bare, plain_empty), (later, empty_row)):
        kwargs = {"lm_kwargs": {"seed": 12, "n": 2, "rollout_id": 42}, "signature": _ToolTurn, "demos": demos,
                      "inputs": {"question": {"current": True}, "mode": "default", "functions": [dspy.Tool(_lookup)],
                              "prior": dspy.History(messages=[media_row, row, last])}}
        if asynchronous:
            await adapter.acall(lm, **kwargs)
        else:
            adapter(lm, **kwargs)
    assert len(seen) == 4 and lm.engine.requests[:2] == lm.engine.requests[2:]
    for (plain, before, key), (actual, prepared, after_key) in zip(seen[:2], seen[2:], strict=True):
        assert plain == actual and before._native_history is None and key == after_key
        request = prepared.request
        proof = prepared._native_history
        assert proof.request is request and request.system is None
        assert request.messages[0].role == "developer"
        assert request.messages[0].parts[0].text == adapter.format_system_message(
            adapter._call_preprocess(lm, {}, _ToolTurn, {"functions": [dspy.Tool(_lookup)]}),
        )
        cursor = 1 + 4  # developer and two complete demo pairs
        assert [m.role for m in request.messages[1:cursor]] == ["user", "assistant"] * 2
        user, assistant, tool = request.messages[cursor:cursor+3]
        assert (user.role, assistant.role, tool.role) == ("user", "assistant", "tool")
        assert [p.id for p in assistant.parts if type(p) is ToolCallPart] == ["image-call"]
        result, = tool.parts
        assert result.is_error
        if supported:
            assert [p.type for p in result.content].count("image") == 2
        else:
            attachment = request.messages[cursor+3]
            assert attachment.role == "user"
            assert [p.type for p in attachment.parts] == ["text", "image", "image"]
            assert all(type(p) is ImagePart for p in attachment.parts[1:])
            assert "image-call" in attachment.parts[0].text
            assert sum("attached in the next message" in p.text for p in result.content) == 2
        start = cursor + 4 + int(not supported)
        assert [(alt.start, alt.stop) for alt in proof.associations.alternatives] == [
            (start, start + 1), (start + 2, start + 2),
        ]
        assert "ignored_input_only_demo" not in str(request.messages)
        assert proof.associations.keys == tuple(map(_message_key, request.messages))
        assert all(a is b for a, b in zip(proof.associations.messages, request.messages, strict=True))
        assert _assemble_history_request(proof, set()) is request
        mixed = _assemble_history_request(proof, {0})
        assert (mixed.config, mixed.tools, mixed.system) == (request.config, request.tools, request.system)
        assert _message_key(mixed.messages[start]) == _message_key(record.message)
        assert all(a is b for i, (a, b) in enumerate(zip(mixed.messages, request.messages, strict=True)) if i != start)

    inserted = _assemble_history_request(proof, {1})
    position = start + 2
    assert _message_key(inserted.messages[position]) == _message_key(empty.message)
    assert len(inserted.messages) == len(request.messages) + 1
    assert inserted.messages[position + 1] is request.messages[position]


@pytest.mark.asyncio
@pytest.mark.parametrize(("streamed", "explicit_ids", "corrupt"), [
    (False, True, False), (False, False, True), (True, False, False),
])
async def test_gemini_sequential_groups_then_final_answer(monkeypatch, streamed, explicit_ids, corrupt):
    import json

    from dspy.adapters.types.tool import ToolCallResults
    from dspy.lm15 import ToolCallPart
    from tests.clients.test_lm_engine_execution import DualResponse, native_transport
    from tests.predict.test_native_record import _gemini_lm, _lookup, _ToolTurn

    def reply(turn, tool_count, *, use_stream=False):
        parts = [
            {"text": "private", "thought": True, "thoughtSignature": f"history-private-{turn}"},
            {"text": f"[[ ## note ## ]]\nanswer-{turn}\n[[ ## completed ## ]]"},
        ]
        for index in range(tool_count):
            fn = {"name": "_lookup", "args": {"query": f"{turn}-{index}"}}
            if explicit_ids:
                fn["id"] = f"explicit-{turn}-{index}"
            parts.append({"functionCall": fn, "thoughtSignature": f"tool-{turn}-{index}"})
        wire = json.dumps({"modelVersion": "gemini-2.5-pro", "candidates": [
            {"content": {"role": "model", "parts": parts}, "finishReason": "STOP"},
        ]})
        if use_stream:
            return DualResponse(status=200, body=b"", chunks=[f"data: {wire}\n\n".encode()])
        return DualResponse(status=200, body=wire.encode())

    transport = native_transport(monkeypatch, [
        *(reply(i, 2 if i < 2 else 0, use_stream=streamed) for i in range(3)),
        reply(3, 0), reply(3, 0),
    ])
    lm = _gemini_lm()
    adapter = dspy.ChatAdapter(use_native_function_calling=True)
    program = dspy.Predict(_ToolTurn)
    functions = [dspy.Tool(_lookup)]
    entries = []
    with dspy.context(lm=lm, adapter=adapter):
        for i in range(3):
            kwargs = {"question": {"turn": i}, "prior": dspy.History(messages=entries), "functions": functions}
            if streamed:
                stream = dspy.streamify(
                    program, is_async_program=True, stream_listeners=[dspy.streaming.StreamListener("note")],
                )
                pred = [item async for item in stream(**kwargs)][-1]
            else:
                pred = program(**kwargs)
            entry = pred.to_history_entry(inputs={"question": kwargs["question"], "mode": "default"})
            if i < 2:
                assert [call.name for call in pred.tool_calls.tool_calls] == ["_lookup", "_lookup"]
                ids = [call.id for call in pred.tool_calls.tool_calls]
                assert len(set(ids)) == 2 and all(ids)
                if explicit_ids:
                    assert ids == [f"explicit-{i}-{index}" for index in range(2)]
                results = ToolCallResults.from_tool_calls_and_values(
                    pred.tool_calls, [{"turn": i, "nested": [1]}, f"failure-{i}"], [False, True],
                )
                entry["tool_calls"] = pred.tool_calls.model_copy(update={"tool_call_results": results})
            entries.append(entry)

        history = dspy.History.model_validate_json(dspy.History(messages=entries).model_dump_json())
        if corrupt:
            history.messages[1]["tool_calls"].tool_call_results.tool_call_results.reverse()
        metadata_free = dspy.History(messages=[
            {key: value for key, value in entry.items() if key != _NATIVE_RECORD_KEY} for entry in history.messages
        ])
        seen, prepare = [], execution.prepare

        def spy(actual_lm, prompt, options, **kwargs):
            prepared = prepare(actual_lm, prompt, options, **kwargs)
            seen.append((prepared, prepared.key(actual_lm)))
            return prepared

        monkeypatch.setattr(execution, "prepare", spy)
        for prior in (metadata_free, history):
            kwargs = {"question": {"turn": 3}, "prior": prior, "functions": functions}
            result = await program.acall(**kwargs) if streamed else program(**kwargs)
            assert result.note == "answer-3"
    assert len(transport.requests) == 5 and transport.requests[3].body == transport.requests[4].body
    assert b"history-private-" not in transport.requests[4].body
    (ordinary, key), (prepared, after_key) = seen
    assert ordinary._native_history is None and ordinary.request == prepared.request and key == after_key
    proof = prepared._native_history
    expected = [(1, 2), (6, 7)] if corrupt else [(1, 2), (4, 5), (7, 8)]
    assert [(a.start, a.stop) for a in proof.associations.alternatives] == expected
    source_turns = [0, 2] if corrupt else [0, 1, 2]
    for a, turn in zip(proof.associations.alternatives, source_turns, strict=True):
        assert _message_key(a.record.message) == _message_key(entries[turn][_NATIVE_RECORD_KEY].message)
        if turn < 2:
            saved_calls = [p for p in a.record.message.parts if type(p) is ToolCallPart]
            result = prepared.request.messages[a.stop]
            assert result.role == "tool"
            assert [(p.id, p.name) for p in result.parts] == [(p.id, p.name) for p in saved_calls]
            assert [p.is_error for p in result.parts] == [False, True]
    assert _assemble_history_request(proof, set()) is prepared.request
    for selection in ({0}, set(range(len(source_turns)))):
        mixed = _assemble_history_request(proof, selection)
        assert [m.role for m in mixed.messages] == [m.role for m in prepared.request.messages]
        assert sum("answer-2" in p.text for m in mixed.messages for p in m.parts if p.type == "text") == 1
        replacements = {proof.associations.alternatives[i].start for i in selection}
        for index, (a, b) in enumerate(zip(mixed.messages, prepared.request.messages, strict=True)):
            if index not in replacements:
                assert a is b



@pytest.mark.parametrize("adapter_type", [dspy.ChatAdapter, dspy.JSONAdapter, dspy.XMLAdapter])
def test_mixed_legacy_repl_and_verified_entries_at_prepare(monkeypatch, adapter_type):
    from dspy.primitives.repl_types import REPLEntry, build_repl_event

    good = entry_for()
    plain = {k: v for k, v in good.items() if k != _NATIVE_RECORD_KEY}
    rows = [
        good,
        {**good, "question": "edited"},
        {**plain, _NATIVE_RECORD_KEY: {"type": "dspy-native-record", "version": 99}},
        plain,
        {**build_repl_event({"question": "REPL"}, REPLEntry(code="print(1)", output="1"), plain),
         _NATIVE_RECORD_KEY: good[_NATIVE_RECORD_KEY]},
    ]
    clean = [{k: v for k, v in row.items() if k != _NATIVE_RECORD_KEY} for row in rows]
    adapter = adapter_type()
    # Responses must match each actual adapter's field syntax.
    completion = adapter.format_assistant_message_content(Turn, {"answer": {"nested": [1]}})
    lm = recording_lm([make_response(completion)] * 2)
    calls, prepare = [], execution.prepare

    def spy(*args, **kwargs):
        call = prepare(*args, **kwargs)
        calls.append(call)
        return call

    monkeypatch.setattr(execution, "prepare", spy)
    for turns in (clean, rows):
        hist = dspy.History(messages=turns)
        baseline = hist.format(adapter, Turn.delete("conversation"))
        output = adapter(lm, lm_kwargs={}, signature=Turn, demos=[],
                         inputs={"conversation": hist, "question": "new"})
        assert output == [{"answer": {"nested": [1]}}]
        assert calls[-1].request.messages[:-1] == tuple(baseline)
    assert calls[0].request == calls[1].request
    assert calls[0]._native_history is None
    alt, = calls[1]._native_history.associations.alternatives
    assert (alt.start, alt.stop) == (1, 2)
    assert _message_key(alt.record.message) == _message_key(good[_NATIVE_RECORD_KEY].message)


@pytest.mark.parametrize("copy_only", [True, False])
def test_prepared_snapshot_accepts_ordered_copy_and_rejects_reorder(monkeypatch, copy_only):
    from dspy.primitives._native_history import _associations_match

    lm = recording_lm()
    request = Request("test/model", [Message.assistant("equal"), Message.assistant("equal")])
    record = entry_for()[_NATIVE_RECORD_KEY]
    other = replace(record, message=Message.assistant("other"))
    association = _seal_associations(request.messages, [_HistoryAlternative(0, 1, record),
                                                       _HistoryAlternative(1, 2, other)])
    # Equal rows cannot be reassociated before snapshot.
    assert not _associations_match(association, request.messages[::-1])
    copies = tuple(replace(row) for row in request.messages)
    assert not _associations_match(association, copies)
    snapshot = replace(request, messages=copies if copy_only else (Message.assistant("different"), copies[0]))
    snapshot_calls = []

    def freeze(actual):
        snapshot_calls.append(actual)
        return snapshot

    monkeypatch.setattr(execution, "snapshot_request", freeze)
    with _bind_request_history(lm, request, association):
        call = execution.prepare(lm, request, {})
    assert snapshot_calls == [request] and snapshot_calls[0] is request
    assert call.request is snapshot
    if copy_only:
        assert call._native_history.request is snapshot
        assert [a.record.message for a in call._native_history.associations.alternatives] == [
            record.message, other.message,
        ]
    else:
        assert call._native_history is None


def test_optional_seal_failure_preserves_actual_adapter_inference(monkeypatch):
    from dspy.primitives import _native_history as history

    entry = entry_for()
    lm = recording_lm([make_response(answer('{"nested":[1]}'))])
    seen, prepare = [], execution.prepare

    def spy(*args, **kwargs):
        call = prepare(*args, **kwargs)
        seen.append(call)
        return call

    def fail(_message):
        raise RuntimeError("optional seal")

    monkeypatch.setattr(execution, "prepare", spy)
    monkeypatch.setattr(history, "_message_key", fail)
    adapter = dspy.ChatAdapter()
    result = adapter(lm, lm_kwargs={}, signature=Turn, demos=[],
                     inputs={"conversation": dspy.History(messages=[entry]), "question": "new"})
    assert result == [{"answer": {"nested": [1]}}]
    assert len(lm.engine.requests) == len(seen) == 1 and seen[0]._native_history is None
    assert history._format_history.get() is history._request_history.get() is None


@pytest.mark.asyncio
async def test_async_unrelated_requests_and_duplicate_argument(monkeypatch):
    lm = recording_lm([make_response("ok")] * 3)
    req = Request("test/model", [Message.assistant("authorized")])
    other = replace(req)
    association = _seal_associations(req.messages, [_HistoryAlternative(0, 1, entry_for()[_NATIVE_RECORD_KEY])])
    prepare, seen = execution.prepare, []

    def spy(*args, **kwargs):
        call = prepare(*args, **kwargs)
        seen.append(call)
        return call

    monkeypatch.setattr(execution, "prepare", spy)
    with _bind_request_history(lm, req, association):
        await lm.acall("unrelated string")
        await lm.acall(other)
        with pytest.raises(TypeError, match="Pass a Request once"):
            await lm.acall(req, request=req)
        await lm.acall(request=req)
    assert [call._native_history is not None for call in seen] == [False, False, True]
    assert _take_request_history(lm, req) is None


@pytest.mark.asyncio
async def test_actual_async_chat_to_json_fallback_has_fresh_association(monkeypatch):
    record = entry_for()
    lm = recording_lm([make_response("invalid Chat fields"), make_response('{"answer":{"nested":[1]}}')])
    prepare, calls = execution.prepare, []

    def spy(*args, **kwargs):
        call = prepare(*args, **kwargs)
        calls.append(call)
        return call

    monkeypatch.setattr(execution, "prepare", spy)
    adapter = dspy.ChatAdapter()
    outputs = await adapter.acall(lm, lm_kwargs={}, signature=Turn, demos=[],
                                  inputs={"conversation": dspy.History(messages=[record]), "question": "new"})
    assert outputs == [{"answer": {"nested": [1]}}] and len(calls) == 2
    assert calls[0].request != calls[1].request
    a, b = [call._native_history for call in calls]
    assert a.request is calls[0].request and b.request is calls[1].request
    assert a.associations.alternatives[0].record is not b.associations.alternatives[0].record



def test_callback_nested_tool_argument_mutation_withdraws_seal():
    from dspy.adapters.types.tool import ToolCallResults, ToolCalls
    from dspy.lm15 import ToolCallPart
    from dspy.utils.callback import BaseCallback

    class Mutate(BaseCallback):
        def on_adapter_format_end(self, call_id, outputs, exception=None):
            self.messages = outputs.messages
            part = next(p for message in outputs.messages for p in message.parts if type(p) is ToolCallPart)
            part.input["nested"]["value"] = 2

    record = entry_for()[_NATIVE_RECORD_KEY]
    calls = ToolCalls.from_dict_list([{"id": "id", "name": "lookup", "args": {"nested": {"value": 1}}}])
    record = replace(record, message=Message.assistant([ToolCallPart("id", "lookup", {"nested": {"value": 1}})]),
                     parsed_snapshot={"answer": calls})
    results = ToolCallResults.from_tool_calls_and_values(calls, ["external"])
    row = {**record.input_snapshot, "answer": calls.model_copy(update={"tool_call_results": results}),
           _NATIVE_RECORD_KEY: record}
    signature = dspy.Signature({**Turn.input_fields, "answer": (ToolCalls, dspy.OutputField())})
    inputs = {"question": "next", "conversation": dspy.History(messages=[row])}
    _, verified = _format_for_request(
        dspy.ChatAdapter(use_native_function_calling=True), signature, signature, [], inputs,
    )
    assert verified is not None
    cb = Mutate()
    adapter = dspy.ChatAdapter(use_native_function_calling=True, callbacks=[cb])
    prompt, proof = _format_for_request(adapter, signature, signature, [], inputs)
    assert prompt.messages is cb.messages and proof is None
    assert prompt.messages[1].parts[0].input["nested"]["value"] == 2
    assert record.is_intact() and record.message.parts[0].input["nested"]["value"] == 1


@pytest.mark.asyncio
async def test_async_nested_real_adapter_scopes(monkeypatch):
    entry = entry_for()
    other = {**entry, _NATIVE_RECORD_KEY: replace(entry[_NATIVE_RECORD_KEY], message=Message.assistant("inner"))}
    adapter = dspy.ChatAdapter()
    reply = make_response(answer('{"nested":[1]}'))
    inner_lm = recording_lm([reply])
    fixture = recording_lm([reply])
    seen, prepare = [], execution.prepare

    def kwargs(row):
        return {"lm_kwargs": {}, "signature": Turn, "demos": [],
                    "inputs": {"conversation": dspy.History(messages=[row]), "question": "next"}}

    class NestedLM(dspy.LM):
        async def acall(self, prompt=None, **options):
            await adapter.acall(inner_lm, **kwargs(other))
            return await super().acall(prompt, **options)

    outer_lm = NestedLM("test/model", engine=fixture.engine, async_engine=fixture.async_engine, cache=False)

    def spy(lm, prompt, options, **kw):
        call = prepare(lm, prompt, options, **kw)
        seen.append((lm, call._native_history.associations.alternatives[0].record.message))
        return call

    monkeypatch.setattr(execution, "prepare", spy)
    await adapter.acall(outer_lm, **kwargs(entry))
    assert seen == [(inner_lm, other[_NATIVE_RECORD_KEY].message), (outer_lm, entry[_NATIVE_RECORD_KEY].message)]



def test_nested_history_value_is_rendered_as_ordinary_application_input():
    nested = dspy.History(messages=[entry_for()])
    lm = recording_lm([make_response(answer("done"))])
    signature = dspy.Signature({
        "question": (str, dspy.InputField()),
        "conversation": (dspy.History, dspy.InputField()),
        "application": (object, dspy.InputField()),
        "answer": (str, dspy.OutputField()),
    })
    adapter = dspy.ChatAdapter()
    result = adapter(lm, lm_kwargs={}, signature=signature, demos=[], inputs={
        "question": "new", "conversation": dspy.History(messages=[]), "application": nested,
    })
    text = lm.engine.requests[0].messages[-1].parts[0].text
    assert result == [{"answer": "done"}]
    assert "[[ ## application ## ]]" in text and "First" in text
    assert _NATIVE_RECORD_KEY not in text


@pytest.mark.asyncio
async def test_bound_async_request_still_rejects_invalid_unicode():
    lm = recording_lm()
    req = Request("test/model", [Message.assistant("invalid \ud800")])
    association = _seal_associations(req.messages, [_HistoryAlternative(0, 1, entry_for()[_NATIVE_RECORD_KEY])])
    assert association is not None
    with _bind_request_history(lm, req, association):
        with pytest.raises(ValueError, match="not valid Unicode"):
            await lm.acall(req)
        assert _take_request_history(lm, req) is None
    assert not lm.engine.requests
