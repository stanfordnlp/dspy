"""Offline integration with the real writer and explicitly synthetic eligibility."""

import asyncio
import json
from dataclasses import FrozenInstanceError, replace

import pytest

import dspy
from dspy.adapters.types.tool import ToolCallResults
from dspy.clients import _native_reuse as reuse
from dspy.clients import execution
from dspy.clients.engines._source_evidence import _source_evidence_attempt, _source_witness
from dspy.clients.engines.lm15_engine import LM15Engine
from dspy.lm15 import Message
from dspy.primitives.native_record import _NATIVE_RECORD_KEY
from tests.clients.test_lm_engine_execution import DualResponse, native_transport
from tests.clients.test_native_gemini_writer_preview import MODEL, signature
from tests.clients.test_native_reuse import COVERED, MODEL_ID, prepared_fixture
from tests.predict.test_native_record import _lookup, _ToolTurn

NOTE = "[[ ## note ## ]]\nchecking\n\n[[ ## completed ## ]]"
PARTS = [
    {"text": "", "thought": True, "thoughtSignature": "signed-empty"},
    {"text": NOTE, "thoughtSignature": "signed-text"},
    {"text": "thought", "thought": True, "thoughtSignature": "signed-thought"},
    {"functionCall": {"id": "a", "name": "_lookup", "args": {"query": "a"}}, "thoughtSignature": "signed-tool"},
    {"functionCall": {"id": "b", "name": "_lookup", "args": {"query": "b"}}},
]


def _authorize(monkeypatch, revision=MODEL_ID, *, streaming=False, asynchronous=False):
    monkeypatch.setitem(
        reuse._MODEL_RULES,
        MODEL_ID,
        reuse._ModelRule(
            "https://example.test/synthetic-only",
            frozenset({revision}),
            frozenset({"thinking", "text", "tool_call"}),
            True,
            False,
            False,
        ),
    )
    monkeypatch.setitem(
        reuse._REPORTING_BRANCHES, (reuse._WRITER, reuse._GEMINI_ROUTE, streaming, asynchronous), COVERED
    )


def _reply(parts, *, streaming=False, revision=MODEL_ID):
    body = json.dumps(
        {
            "modelVersion": revision,
            "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2, "totalTokenCount": 6},
        }
    ).encode()
    return DualResponse(
        status=200, body=b"" if streaming else body, chunks=[b"data: " + body + b"\n\n"] if streaming else None
    )


def _observe_prepare(monkeypatch):
    seen = []
    original = execution.prepare

    def observe(*args, **kwargs):
        call = original(*args, **kwargs)
        seen.append(call)
        return call

    monkeypatch.setattr(execution, "prepare", observe)
    return seen


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("authorized", [False, True])
@pytest.mark.asyncio
async def test_real_prediction_history_wire_and_cache(monkeypatch, asynchronous, streaming, authorized):
    transport = native_transport(
        monkeypatch, [_reply(PARTS), _reply([{"text": NOTE, "thoughtSignature": "new-state"}], streaming=streaming)]
    )
    lm = dspy.LM(MODEL, engine="auto" if asynchronous else "lm15", api_key="fake", num_retries=0)
    program = dspy.Predict(_ToolTurn)
    adapter = dspy.ChatAdapter(use_native_function_calling=True)
    options = {"question": {"value": 1}, "prior": dspy.History(messages=[]), "functions": [dspy.Tool(_lookup)]}
    calls = _observe_prepare(monkeypatch)
    with dspy.context(lm=lm, adapter=adapter):
        source = program(**options, config={"rollout_id": "task7-source-" + str((asynchronous, streaming, authorized))})
    entry = source.to_history_entry(inputs={"question": options["question"], "mode": "default"})
    call_results = ToolCallResults.from_tool_calls_and_values(source.tool_calls, ["success", "failed"], [False, True])
    entry["tool_calls"] = source.tool_calls.model_copy(update={"tool_call_results": call_results})
    original = dspy.History(messages=[entry])
    persisted = dspy.History.model_validate_json(original.model_dump_json())
    if authorized:
        _authorize(monkeypatch, streaming=streaming, asynchronous=asynchronous)
    else:

        def forbidden(*args, **kwargs):
            pytest.fail("production-disabled preparation entered native preview")

        monkeypatch.setattr(execution, "_choose_native_history", forbidden)

    cache_args = []
    get, put = dspy.cache.get, dspy.cache.put

    def lookup(key, ignored):
        cache_args.append(("get", dspy.cache.cache_key(key, ignored), key))
        return get(key, ignored)

    def store(key, response, ignored):
        cache_args.append(("put", dspy.cache.cache_key(key, ignored), key))
        return put(key, response, ignored)

    monkeypatch.setattr(dspy.cache, "get", lookup)
    monkeypatch.setattr(dspy.cache, "put", store)

    async def invoke(prior):
        inputs = {
            **options,
            "prior": prior,
            "config": {
                "rollout_id": "task7-dest-" + str((asynchronous, streaming, authorized)),
            },
        }
        with dspy.context(lm=lm, adapter=adapter):
            if streaming:
                stream = dspy.streamify(
                    program, is_async_program=asynchronous, stream_listeners=[dspy.streaming.StreamListener("note")]
                )
                return [item async for item in stream(**inputs)][-1]
            return await program.acall(**inputs) if asynchronous else program(**inputs)

    result = await invoke(original)
    assert result.note == "checking"
    prepared = calls[-1]
    assert prepared.asynchronous is asynchronous
    assert (prepared._replay_binding is not None) is authorized
    if authorized:
        binding = prepared._replay_binding
        assert binding.request is prepared.request and binding.destination.streaming is streaming
        assert prepared._native_history is None and binding.selected == {0}
        with pytest.raises(FrozenInstanceError):
            binding.request = replace(prepared.request)
    assert len(transport.requests) == 2
    request = transport.requests[-1]
    assert request.url.endswith(":streamGenerateContent?alt=sse" if streaming else ":generateContent")
    messages = json.loads(request.body)["contents"]
    functions = [p for m in messages for p in m["parts"] if "functionCall" in p]
    assert [p["functionCall"] for p in functions] == [p["functionCall"] for p in PARTS[-2:]]
    ordered = [p["functionResponse"] for m in messages for p in m["parts"] if "functionResponse" in p]
    assert [(p["id"], p["name"], p["response"]) for p in ordered] == [
        ("a", "_lookup", {"result": "success"}),
        ("b", "_lookup", {"error": "failed"}),
    ]
    if authorized:
        assert [m["parts"] for m in messages if m["role"] == "model"] == [PARTS]
    else:
        # Existing ToolCalls formatting can carry its own continuation. The
        # complete original assistant's text and thinking must stay absent.
        assert b"signed-empty" not in request.body and b"signed-text" not in request.body
        assert b"signed-thought" not in request.body
        assert all("thoughtSignature" not in p for m in messages for p in m["parts"] if "functionCall" not in p)

    def no_engine(*args, **kwargs):
        pytest.fail("cache hit constructed or selected a dispatch engine")

    monkeypatch.setattr(execution, "_engine", no_engine)
    actual_cached = execution._cached

    def no_dispatch_construction(*args):
        with monkeypatch.context() as guard:
            guard.setattr(LM15Engine, "__init__", no_engine)
            guard.setattr(execution.AsyncLM15Engine, "__init__", no_engine)
            return actual_cached(*args)

    monkeypatch.setattr(execution, "_cached", no_dispatch_construction)
    again = await invoke(persisted)
    assert again.note == result.note
    assert (
        again.to_history_entry(inputs={"question": options["question"], "mode": "default"})[_NATIVE_RECORD_KEY].origin
        == result.to_history_entry(inputs={"question": options["question"], "mode": "default"})[
            _NATIVE_RECORD_KEY
        ].origin
    )
    assert [action for action, *_ in cache_args] == ["get", "put", "get"]
    assert len({k for _, k, _ in cache_args}) == 1
    assert cache_args[0][2] == cache_args[1][2] == cache_args[2][2]
    assert len(transport.requests) == 2 and _source_witness.get() is None
    await lm.aclose()


@pytest.mark.parametrize("table", ["neither", "reports", "rules"])
def test_gate_short_circuits_before_selection(monkeypatch, table):
    lm, ordinary = prepared_fixture()
    if table == "reports":
        monkeypatch.setitem(reuse._REPORTING_BRANCHES, (reuse._WRITER, reuse._GEMINI_ROUTE, False, False), COVERED)
    if table == "rules":
        _authorize(monkeypatch, "test-revision")
        monkeypatch.delitem(reuse._REPORTING_BRANCHES, (reuse._WRITER, reuse._GEMINI_ROUTE, False, False))
    assert not reuse._native_replay_available()
    monkeypatch.setattr(execution, "_choose_native_history", lambda *args, **kw: pytest.fail("unexpected preview"))
    assert execution._finalize_native_history(lm, ordinary) is ordinary
    _authorize(monkeypatch, "test-revision")
    no_sidecar = replace(ordinary, _native_history=None)
    assert execution._finalize_native_history(lm, no_sidecar) is no_sidecar


@pytest.mark.parametrize("failure", [ValueError, TypeError, "replacement", "changed_route", "shifted_positions"])
def test_candidate_failure_withdraws_exact_baseline(monkeypatch, failure):
    lm, ordinary = prepared_fixture()
    _authorize(monkeypatch, "test-revision")
    if failure == "replacement":
        monkeypatch.setattr(execution, "snapshot_request", lambda request: replace(request))
    elif failure == "changed_route":
        preview = reuse._preview_gemini

        def change(*args):
            records = preview(*args)
            lm.kwargs["timeout"] = 42
            return records

        monkeypatch.setattr(reuse, "_preview_gemini", change)
    elif failure == "shifted_positions":
        choose = execution._choose_native_history

        def shift(*args, **kwargs):
            choice = choose(*args, **kwargs)
            return replace(choice, request=replace(choice.request, messages=choice.request.messages[::-1]))

        monkeypatch.setattr(execution, "_choose_native_history", shift)
    else:

        def fail(*args):
            raise failure("optional")

        monkeypatch.setattr(reuse, "_preview_gemini", fail)
    assert execution._finalize_native_history(lm, ordinary) is ordinary


def test_canonical_keys_distinguish_state_positions_and_replay_route(monkeypatch):
    lm, ordinary = prepared_fixture(unknown_middle=True)
    _authorize(monkeypatch, "test-revision")

    def key(call, model=lm):
        return dspy.cache.cache_key(call.key(model), execution.IGNORED_CACHE_KEYS)

    final = execution._finalize_native_history(lm, ordinary)
    assert final._replay_binding.selected == {0, 2}
    assert final.request.messages[0] is ordinary.request.messages[0]
    assert final.request.messages[2] is ordinary.request.messages[1]
    assert final.request.messages[-1] is ordinary.request.messages[-1]
    direct = replace(final, _replay_binding=None)
    compatibility = dspy.LM(MODEL, engine="litellm", api_base="https://example.invalid")
    assert key(direct) == key(direct, compatibility)
    assert len({key(ordinary), key(final), key(direct)}) == 3
    assert key(final) == key(execution._finalize_native_history(lm, ordinary))
    assert "_native_replay_route" not in ordinary.key(lm)
    assert "synthetic" not in str(final.key(lm)["_native_replay_route"])
    assert (
        len(
            {
                key(direct),
                key(replace(direct, rollout_id=("candidate", 1))),
                key(replace(direct, request=replace(direct.request, config=replace(direct.request.config, seed=9)))),
            }
        )
        == 3
    )

    assistant = final.request.messages[1]
    for parts in (
        assistant.parts[::-1],
        (replace(assistant.parts[0], continuation=(signature("different"),)), assistant.parts[1]),
    ):
        altered = replace(
            direct.request,
            messages=(
                direct.request.messages[0],
                replace(assistant, parts=parts),
                *direct.request.messages[2:],
            ),
        )
        assert key(replace(direct, request=altered)) != key(direct)


@pytest.mark.parametrize("change", ["engine", "base_env", "model", "mode", "options", "request", "fan_out"])
def test_after_binding_mismatch_stops_before_cache_or_transport(monkeypatch, change):
    lm, ordinary = prepared_fixture()
    _authorize(monkeypatch, "test-revision")
    final = execution._finalize_native_history(lm, ordinary)
    assert final._replay_binding is not None
    monkeypatch.setattr(execution, "_engine", lambda *args: pytest.fail("dispatch on mismatch"))
    monkeypatch.setattr(dspy.cache, "get", lambda *args: pytest.fail("lookup on mismatch"))
    # Reprepare as cache-enabled before applying the mutation.
    final = execution._finalize_native_history(lm, replace(ordinary, cache=True))
    if change == "engine":
        lm._engine_spec = "litellm"
    elif change == "base_env":
        monkeypatch.setenv("GEMINI_API_BASE", "https://example.invalid")
    elif change == "model":
        lm.model = "gemini/different"
    elif change == "options":
        final.options["timeout"] = 5
    elif change == "request":
        final.request = replace(final.request)
    elif change == "fan_out":
        final.n = 2
        with pytest.raises(execution._ReplayConsistencyError, match="fan_out"):
            list(final.candidates())
    with dspy.context(send_stream=object() if change == "mode" else None):
        with pytest.raises(execution._ReplayConsistencyError):
            execution.execute(lm, final)


@pytest.mark.parametrize("change", ["url", "policy", "writer", "routed_model", "routed_request"])
def test_actual_target_is_guarded_before_send(monkeypatch, caplog, change):
    lm, ordinary = prepared_fixture()
    lm.kwargs["api_key"] = "fake"
    _authorize(monkeypatch, "test-revision")
    final = execution._finalize_native_history(lm, ordinary)
    transport = native_transport(monkeypatch, [])
    target = LM15Engine._target

    def altered(self, request, **kwargs):
        provider, routed = target(self, request, **kwargs)
        if change == "url":
            provider = replace(provider, base_url="https://example.invalid")
        elif change == "policy":
            provider = replace(provider, adaptations="refuse")
        elif change == "writer":
            provider = object()
        elif change == "routed_model":
            routed = replace(routed, model="different")
        else:
            routed = replace(routed, messages=(*routed.messages, Message.user("changed")))
        return provider, routed

    monkeypatch.setattr(LM15Engine, "_target", altered)
    assert final._replay_binding is not None
    with pytest.raises(execution._ReplayConsistencyError, match="target"):
        execution.execute(lm, final)
    assert transport.requests == [] and _source_witness.get() is None
    assert "synthetic-0" not in caplog.text and "example.invalid" not in caplog.text


@pytest.mark.asyncio
async def test_attempt_scope_is_not_inheritable_and_released(monkeypatch):
    lm, ordinary = prepared_fixture()
    _authorize(monkeypatch, "test-revision")
    call = execution._finalize_native_history(lm, ordinary)
    binding = call._replay_binding
    assert binding is not None
    backend = LM15Engine()
    with pytest.raises(execution._ReplayConsistencyError, match="attempt_scope"):
        backend._complete(call.request, binding)
    with _source_evidence_attempt(backend, call.request, replay=binding, verify=lambda: None) as witness:

        def inherited():
            with pytest.raises(execution._ReplayConsistencyError, match="attempt_scope"):
                backend._complete(call.request, binding)

        async def child():
            inherited()

        await asyncio.create_task(child())
        await asyncio.to_thread(inherited)
        assert not witness.dispatch_started
        with pytest.raises(execution._ReplayConsistencyError, match="missing_binding"):
            backend.complete(call.request)
    assert not witness.active and witness.replay is None and witness.request is None


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("route_changes", [False, True])
@pytest.mark.asyncio
async def test_native_retry_reuses_exact_wire_or_fails_without_store(monkeypatch, asynchronous, route_changes):
    lm, ordinary = prepared_fixture(asynchronous=asynchronous)
    lm.kwargs["api_key"] = "fake"
    lm.num_retries = 1
    _authorize(monkeypatch, "test-revision", asynchronous=asynchronous)
    final = execution._finalize_native_history(lm, replace(ordinary, cache=True, rollout_id="retry"))
    assert final._replay_binding is not None
    response = DualResponse(status=429, body=b'{"error":{"message":"try again","status":"RESOURCE_EXHAUSTED"}}')
    transport = native_transport(monkeypatch, [response, _reply([{"text": "ok"}])])
    stores = []
    monkeypatch.setattr(dspy.cache, "get", lambda *args: None)
    monkeypatch.setattr(dspy.cache, "put", lambda key, *args: stores.append(key))
    scopes = []

    def delay(*args):
        assert _source_witness.get() is None
        if route_changes:
            lm.kwargs["base_url"] = "https://example.invalid"
        return 0

    monkeypatch.setattr(execution, "_delay", delay)
    backend_class = execution.AsyncLM15Engine if asynchronous else LM15Engine
    perform = backend_class._complete

    async def async_attempt(self, request, binding):
        scopes.append(_source_witness.get())
        assert request is final.request and binding is final._replay_binding
        return await perform(self, request, binding)

    def sync_attempt(self, request, binding):
        scopes.append(_source_witness.get())
        assert request is final.request and binding is final._replay_binding
        return perform(self, request, binding)

    monkeypatch.setattr(backend_class, "_complete", async_attempt if asynchronous else sync_attempt)

    async def invoke():
        return await execution.aexecute(lm, final) if asynchronous else execution.execute(lm, final)

    if route_changes:
        with pytest.raises(execution._ReplayConsistencyError, match="selection"):
            await invoke()
        assert len(transport.requests) == 1 and not stores
    else:
        assert (await invoke()).responses[0].text == "ok"
        assert len(transport.requests) == 2 and len(stores) == 1
        assert transport.requests[0].url == transport.requests[1].url
        assert transport.requests[0].body == transport.requests[1].body
        assert scopes[0] is not scopes[1]
    assert scopes and all(scope.replay is None and not scope.active for scope in scopes)
    assert _source_witness.get() is None
    await lm.aclose()


@pytest.mark.asyncio
async def test_cancellation_releases_bound_async_scope_without_storage(monkeypatch):
    lm, ordinary = prepared_fixture(asynchronous=True)
    lm.kwargs["api_key"] = "fake"
    _authorize(monkeypatch, "test-revision", asynchronous=True)
    call = execution._finalize_native_history(lm, replace(ordinary, cache=True))
    assert call._replay_binding is not None
    native_transport(monkeypatch, [])
    monkeypatch.setattr(dspy.cache, "get", lambda *args: None)
    monkeypatch.setattr(dspy.cache, "put", lambda *args: pytest.fail("stored cancelled response"))
    ready = asyncio.Event()
    captured = []

    async def suspend(*args):
        captured.append(_source_witness.get())
        ready.set()
        await asyncio.Future()

    monkeypatch.setattr(reuse.AsyncGeminiLM, "complete", suspend)
    task = asyncio.create_task(execution.aexecute(lm, call))
    await asyncio.wait_for(ready.wait(), timeout=5)
    assert captured[0].dispatch_started
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not captured[0].active and captured[0].replay is None and _source_witness.get() is None
    await lm.aclose()


class _HistoryTurn(dspy.Signature):
    question: str = dspy.InputField()
    prior: dspy.History = dspy.InputField()
    note: str = dspy.OutputField()


def test_real_predict_candidates_make_independent_route_decisions(monkeypatch):
    from dspy.adapters import base

    captured = [{"text": NOTE, "thoughtSignature": "original-candidate"}]
    transport = native_transport(monkeypatch, [_reply(captured), _reply([{"text": NOTE}]), _reply([{"text": NOTE}])])
    lm = dspy.LM(MODEL, engine="auto", api_key="fake", cache=False, num_retries=0)
    program = dspy.Predict(_HistoryTurn)
    calls = _observe_prepare(monkeypatch)
    original_candidates = base._candidate_calls

    def per_candidate(*args):
        for index, (request, options) in enumerate(original_candidates(*args)):
            # Same real backend, but candidate 1 elects a distinct API endpoint.
            if index == 1:
                options = {**options, "api_base": "https://example.invalid/v1beta"}
            yield request, options

    with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
        source = program(question="original", prior=dspy.History(messages=[]))
        entry = source.to_history_entry(inputs={"question": "original"})
        _authorize(monkeypatch)
        monkeypatch.setattr(base, "_candidate_calls", per_candidate)
        result = program(
            question="next", prior=dspy.History(messages=[entry]), config={"n": 2, "seed": 42, "rollout_id": "group"}
        )
    assert result.completions.note == ["checking", "checking"]
    first, second = calls[-2:]
    assert first._replay_binding is not None and second._replay_binding is None
    assert first.request.config.seed == 42 and second.request.config.seed == 43
    assert [call.rollout_id for call in (first, second)] == [
        ("dspy.adapter.candidate", "group", 0),
        ("dspy.adapter.candidate", "group", 1),
    ]
    assert dspy.cache.cache_key(first.key(lm), execution.IGNORED_CACHE_KEYS) != dspy.cache.cache_key(
        second.key(lm),
        execution.IGNORED_CACHE_KEYS,
    )
    assert b"original-candidate" in transport.requests[1].body
    assert b"original-candidate" not in transport.requests[2].body
    assert transport.requests[2].url.startswith("https://example.invalid/v1beta/")


@pytest.mark.asyncio
async def test_real_chat_json_parse_fallback_finalizes_fresh_request(monkeypatch):
    transport = native_transport(
        monkeypatch,
        [
            _reply([{"text": NOTE, "thoughtSignature": "original-fallback"}]),
            _reply([{"text": "unparseable as Chat"}]),
            _reply([{"text": '{"note":"from JSON"}'}]),
        ],
    )
    lm = dspy.LM(MODEL, engine="lm15", api_key="fake", cache=False, num_retries=0)
    program = dspy.Predict(_HistoryTurn)
    calls = _observe_prepare(monkeypatch)
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
        source = await program.acall(question="original", prior=dspy.History(messages=[]))
        entry = source.to_history_entry(inputs={"question": "original"})
        _authorize(monkeypatch, asynchronous=True)
        result = await program.acall(question="next", prior=dspy.History(messages=[entry]))
    assert result.note == "from JSON"
    chat, fallback = calls[-2:]
    assert chat._replay_binding is not None and fallback._replay_binding is not None
    assert chat._replay_binding.request is chat.request and fallback._replay_binding.request is fallback.request
    assert chat.request.system != fallback.request.system
    assert all(b"original-fallback" in request.body for request in transport.requests[1:])
    assert len(transport.requests) == 3
    await lm.aclose()


@pytest.mark.parametrize("strict", [False, True])
def test_positioned_test_only_loss_repreviews_final_positions(monkeypatch, strict):
    from dspy._vendor.lm15.adaptation import Adaptation
    from dspy.lm15 import UnsupportedFeatureError

    lm, ordinary = prepared_fixture(unknown_middle=True)
    _authorize(monkeypatch, "test-revision")
    preview = reuse._preview_gemini
    positions = []

    def with_loss(context, request):
        records = preview(context, request)
        signed_at = [i for i, msg in enumerate(request.messages) if any(p.continuation for p in msg.parts)]
        positions.append(signed_at)
        if len(positions) == 1:
            path = "messages[1].parts[0].continuation[0]"
            if strict:
                raise UnsupportedFeatureError("synthetic strict proof", provider="gemini", feature=path)
            return (*records, Adaptation(path, "dropped", "synthetic reporting proof"))
        return records

    monkeypatch.setattr(reuse, "_preview_gemini", with_loss)
    final = execution._finalize_native_history(lm, ordinary)
    assert final._replay_binding.selected == {2}
    assert positions == [[1, 2, 4], [1, 3], [2]]


def test_unproved_mode_and_prefix_withdraw_without_touching_baseline(monkeypatch):
    lm, ordinary = prepared_fixture()
    _authorize(monkeypatch, "test-revision", streaming=True)
    assert execution._finalize_native_history(lm, ordinary) is ordinary
    rule = reuse._MODEL_RULES[MODEL_ID]
    monkeypatch.setitem(reuse._MODEL_RULES, MODEL_ID, replace(rule, requires_prefix_evidence=True))
    with dspy.context(send_stream=object()):
        assert execution._finalize_native_history(lm, ordinary) is ordinary


def test_real_mixed_history_withdraws_unknown_revision_and_keeps_order(monkeypatch):
    first_text = NOTE.replace("checking", "older result")
    transport = native_transport(
        monkeypatch,
        [
            _reply([{"text": first_text, "thoughtSignature": "unknown-history-state"}], revision="unproved-revision"),
            _reply(PARTS),
            _reply([{"text": NOTE}]),
        ],
    )
    lm = dspy.LM(MODEL, engine="lm15", api_key="fake", cache=False)
    program = dspy.Predict(_ToolTurn)
    adapter = dspy.ChatAdapter(use_native_function_calling=True)
    calls = _observe_prepare(monkeypatch)
    with dspy.context(lm=lm, adapter=adapter):
        options = {"functions": [dspy.Tool(_lookup)], "prior": dspy.History(messages=[])}
        older = program(question={"turn": 1}, **options)
        newer = program(question={"turn": 2}, **options)
        first = older.to_history_entry(inputs={"question": {"turn": 1}, "mode": "default"})
        second = newer.to_history_entry(inputs={"question": {"turn": 2}, "mode": "default"})
        results = ToolCallResults.from_tool_calls_and_values(newer.tool_calls, ["ready", "failed"], [False, True])
        second["tool_calls"] = newer.tool_calls.model_copy(update={"tool_call_results": results})
        _authorize(monkeypatch)
        final = program(
            question={"turn": 3}, functions=options["functions"], prior=dspy.History(messages=[first, second])
        )
    assert final.note == "checking"
    assert calls[-1]._replay_binding.selected == {1}
    body = json.loads(transport.requests[-1].body)["contents"]
    assert [item["role"] for item in body] == ["user", "model", "user", "model", "user", "user"]
    assert "older result" in json.dumps(body[1])
    assert "unknown-history-state" not in json.dumps(body)
    assert body[3]["parts"] == PARTS
    assert [(p["functionResponse"]["id"], p["functionResponse"]["response"]) for p in body[4]["parts"]] == [
        ("a", {"result": "ready"}),
        ("b", {"error": "failed"}),
    ]


@pytest.mark.parametrize("boundary", ["after_lookup", "before_store"])
def test_cache_mutation_rejected_at_actual_boundary(monkeypatch, boundary):
    lm, ordinary = prepared_fixture()
    lm.kwargs["api_key"] = "fake"
    _authorize(monkeypatch, "test-revision")
    final = execution._finalize_native_history(lm, replace(ordinary, cache=True, rollout_id="boundary"))
    assert final._replay_binding is not None
    transport = native_transport(monkeypatch, [_reply([{"text": "complete"}]), _reply([{"text": "complete"}])])
    first = execution.execute(lm, final)
    get = dspy.cache.get
    price = execution._price_result
    if boundary == "after_lookup":

        def mutate(*args):
            record = get(*args)
            assert record is not None
            final.rollout_id = "changed"
            return record

        monkeypatch.setattr(dspy.cache, "get", mutate)
    else:
        monkeypatch.setattr(dspy.cache, "get", lambda *args: None)

        def mutate(*args):
            price(*args)
            final.rollout_id = "changed"

        monkeypatch.setattr(execution, "_price_result", mutate)

    monkeypatch.setattr(dspy.cache, "put", lambda *args: pytest.fail("stored under changed key"))
    with pytest.raises(execution._ReplayConsistencyError, match="cache_identity"):
        execution.execute(lm, final)
    assert first.responses[0].text == "complete"
    assert len(transport.requests) == (1 if boundary == "after_lookup" else 2)


def test_native_withdrawal_preserves_baseline_client_validation(monkeypatch):
    lm, ordinary = prepared_fixture()
    _authorize(monkeypatch, "test-revision")
    lm.kwargs["timeout"] = "malformed"
    assert execution._finalize_native_history(lm, ordinary) is ordinary
    with pytest.raises(TypeError, match="timeout"):
        execution.execute(lm, ordinary)


@pytest.mark.asyncio
async def test_async_actual_inner_writer_checked_in_owning_task(monkeypatch):
    lm, ordinary = prepared_fixture(asynchronous=True)
    lm.kwargs["api_key"] = "fake"
    _authorize(monkeypatch, "test-revision", asynchronous=True)
    final = execution._finalize_native_history(lm, ordinary)
    assert final._replay_binding is not None
    transport = native_transport(monkeypatch, [])
    target = execution.AsyncLM15Engine._target
    owner = asyncio.current_task()
    checked = []

    def altered(self, request, **kwargs):
        provider, routed = target(self, request, **kwargs)
        provider._inner = object()
        return provider, routed

    actual = reuse._actual_target_matches

    def observed(*args):
        checked.append(asyncio.current_task())
        return actual(*args)

    monkeypatch.setattr(execution.AsyncLM15Engine, "_target", altered)
    monkeypatch.setattr(reuse, "_actual_target_matches", observed)
    with pytest.raises(execution._ReplayConsistencyError, match="target"):
        await execution.aexecute(lm, final)
    assert checked == [owner] and transport.requests == [] and _source_witness.get() is None
    await lm.aclose()
