from dataclasses import replace

import pytest

from dspy._vendor.lm15.adaptation import Adaptation
from dspy.clients import _native_reuse as reuse
from dspy.clients.execution import prepare
from dspy.lm15 import Config, Message, Reasoning, Request, TextPart, ThinkingPart, UnsupportedFeatureError
from dspy.primitives._native_history import (
    _assemble_history_request,
    _bind_request_history,
    _HistoryAlternative,
    _seal_associations,
)
from dspy.primitives.native_record import _NATIVE_RECORD_KEY, OriginMetadata, _message_key
from tests.adapters.test_native_history_codec import entry_for
from tests.clients.test_native_gemini_writer_preview import MODEL, offline_lm, signature, wire_fixture

MODEL_ID = "gemini-2.5-pro"
ROUTE = "gemini-api/v1beta"


def prepared_fixture(*, unknown_middle=False, asynchronous=False):
    lm = offline_lm()
    source = entry_for()[_NATIVE_RECORD_KEY]
    origin = OriginMetadata(provider="gemini", route=ROUTE, resolved_model=MODEL_ID, reported_model="test-revision")
    records = [
        replace(source, message=Message.assistant([
            ThinkingPart("", continuation=(signature(f"synthetic-{i}"),)), TextPart("same"),
        ]), origin=OriginMetadata() if i == 1 and unknown_middle else origin)
        for i in range(3)
    ]
    # Two tied insertions and a real replacement. Withdrawing the first two
    # makes the final ordinal move from assembled index 4 to index 2.
    request = Request(MODEL, [Message.user("start"), Message.user("next"),
                              Message.assistant("ordinary"), Message.user("tail")])
    association = _seal_associations(request.messages, [
        _HistoryAlternative(1, 1, records[0]), _HistoryAlternative(1, 1, records[1]),
        _HistoryAlternative(2, 3, records[2]),
    ])
    with _bind_request_history(lm, request, association):
        if asynchronous:
            from dspy.primitives._native_history import _take_async_request_history

            transfer = _take_async_request_history(lm, request, {})
            call = prepare(lm, request, {}, asynchronous=True, _history_handoff=transfer)
        else:
            call = prepare(lm, request, {})
    assert call._native_history.request is call.request
    return lm, call


def test_positions_use_original_ties_and_reject_baseline_replacements():
    lm, call = prepared_fixture()
    proof = call._native_history
    assembled = _assemble_history_request(proof, {0, 1, 2})
    positioned = reuse._positioned_candidates(proof, {0, 1, 2}, assembled)
    assert [(p.ordinal, p.message_index) for p in positioned] == [(0, 1), (1, 2), (2, 4)]
    assert _message_key(assembled.messages[1]) != _message_key(assembled.messages[2])
    only_last = _assemble_history_request(proof, {2})
    pos, = reuse._positioned_candidates(proof, {2}, only_last)
    assert (pos.ordinal, pos.message_index) == (2, 2)
    assert reuse._positioned_candidates(proof, {2}, replace(
        only_last, messages=(replace(only_last.messages[0]), *only_last.messages[1:]),
    )) is None
    copied = replace(call.request)
    assert reuse._choose_native_history(lm, replace(call, request=copied), streaming=False).request is copied


COVERED = reuse._ReportingCoverage(
    frozenset({"thinking", "text", "tool_call"}),
    frozenset((kind, "thought_signature") for kind in ("thinking", "text", "tool_call")),
    True,
)


@pytest.mark.parametrize(("path", "expected"), [
    ("messages[2].parts[0]", {1}),
    ("messages[4].parts[0].continuation[0]", {2}),
    ("config.reasoning.summary", set()),
    ("messages[3].parts[0]", set()),
    ("messages[02].parts[0]", {0, 1, 2}),
    ("messages[-1].parts[0]", {0, 1, 2}),
    ("messages[2].parts[0].continuation[1]", {0, 1, 2}),
    ("messages[2].parts[99]", {0, 1, 2}),
    ("messages[99].parts[0]", {0, 1, 2}),
    ("messages[2].parts[0] trailing", {0, 1, 2}),
    ("continuation[0]", {0, 1, 2}),
])
def test_consumer_maps_structured_positioned_losses(path, expected):
    _, call = prepared_fixture()
    selected = {0, 1, 2}
    assembled = _assemble_history_request(call._native_history, selected)
    positions = reuse._positioned_candidates(call._native_history, selected, assembled)
    loss = Adaptation(path, "dropped", "synthetic consumer proof only")
    assert reuse._loss_ordinals((loss, loss), assembled, positions, coverage=COVERED) == expected
    assert reuse._loss_ordinals([loss], assembled, positions, coverage=COVERED) == selected
    assert reuse._loss_ordinals((object(),), assembled, positions, coverage=COVERED) == selected


@pytest.mark.parametrize(("provider", "feature", "expected"), [
    ("gemini", "messages[4].parts[0]", 2), ("other", "messages[4].parts[0]", None),
    ("gemini", "config.user_id", None), ("gemini", "messages[4].parts[0].continuation[1]", None),
])
def test_strict_consumer_uses_only_structured_covered_fields(provider, feature, expected):
    _, call = prepared_fixture()
    selected = {0, 1, 2}
    request = _assemble_history_request(call._native_history, selected)
    positions = reuse._positioned_candidates(call._native_history, selected, request)
    exc = UnsupportedFeatureError("look-alike messages[1].parts[0]", provider=provider, feature=feature)
    assert reuse._strict_loss_ordinal(exc, request, positions, coverage=COVERED) == expected
    assert reuse._strict_loss_ordinal(exc, request, positions, coverage=reuse._ReportingCoverage()) is None


@pytest.fixture
def synthetic_rule(monkeypatch):
    # Only consumer control flow, never actual external evidence.
    rule = reuse._ModelRule("https://example.test/synthetic-policy", frozenset({"test-revision"}),
                            frozenset({"thinking", "text", "tool_call"}), True, False, False)
    monkeypatch.setitem(reuse._MODEL_RULES, MODEL_ID, rule)
    return rule


@pytest.mark.parametrize(("change", "expected"), [
    ({}, "supported"), ({"resolved_model": "other"}, "unsupported"), ({"provider": "openai"}, "unsupported"),
    ({"route": "vertex"}, "unsupported"), ({"route": None}, "unknown"),
    ({"resolved_model": None}, "unknown"), ({"reported_model": MODEL_ID}, "unknown"),
    ({"reported_model": None}, "unknown"),
])
def test_level_two_exact_source_and_destination(change, expected, synthetic_rule):
    lm, call = prepared_fixture()
    proof = call._native_history
    req = _assemble_history_request(proof, {0})
    ctx = reuse._inspect_destination(lm, {}, req, streaming=False, asynchronous=False)
    record = proof.associations.alternatives[0].record
    record = replace(record, origin=replace(record.origin, **change))
    assert reuse.check_model_reuse(record, ctx.facts, req, 1).value == expected
    assert reuse.check_model_reuse(
        record, ctx.facts, replace(req, config=Config(temperature=0.4)), 1,
    ).value == expected


def test_level_two_rejects_moving_alias_writer_missing_settings_and_group(monkeypatch, synthetic_rule):
    lm, call = prepared_fixture()
    proof = call._native_history
    request = _assemble_history_request(proof, {0})
    ctx = reuse._inspect_destination(lm, {}, request, streaming=False, asynchronous=False)
    record = proof.associations.alternatives[0].record
    assert reuse.check_model_reuse(record, replace(ctx.facts, writer="other"), request, 1).value == "unsupported"
    moving = replace(record, origin=replace(record.origin, resolved_model="gemini-latest"))
    monkeypatch.setitem(reuse._MODEL_RULES, "gemini-latest", synthetic_rule)
    assert reuse.check_model_reuse(
        moving, replace(ctx.facts, resolved_model="gemini-latest"), request, 1,
    ).value == "unknown"
    tool_request = wire_fixture()
    tool_record = replace(record, message=tool_request.messages[1])
    assert reuse.check_model_reuse(tool_record, ctx.facts, tool_request, 1).value == "supported"
    changed_group = replace(tool_request, messages=(*tool_request.messages[:2], tool_request.messages[-1]))
    assert reuse.check_model_reuse(tool_record, ctx.facts, changed_group, 1).value == "unsupported"
    monkeypatch.setitem(reuse._MODEL_RULES, MODEL_ID, replace(synthetic_rule, requires_thinking=True))
    assert reuse.check_model_reuse(record, ctx.facts, request, 1).value == "unknown"
    assert reuse.check_model_reuse(
        record, ctx.facts, replace(request, config=Config(reasoning=Reasoning("low"))), 1,
    ).value == "supported"
    monkeypatch.setitem(reuse._MODEL_RULES, MODEL_ID, replace(synthetic_rule, requires_prefix_evidence=True))
    assert reuse.check_model_reuse(record, ctx.facts, request, 1).value == "unknown"


@pytest.mark.parametrize("strict", [False, True])
def test_monotone_repreview_shifts_positions_and_never_dispatches(monkeypatch, strict, synthetic_rule):
    lm, call = prepared_fixture(unknown_middle=True, asynchronous=True)
    monkeypatch.setattr(reuse, "_writer_coverage", lambda facts: COVERED)
    seen = []

    def synthetic_preview(context, request):
        assert context.facts.streaming and context.facts.asynchronous
        assert context.request is request
        seen.append(request)
        if len(seen) == 1:
            if strict:
                raise UnsupportedFeatureError("synthetic strict loss", provider="gemini", feature="messages[1].parts[0]")
            return (Adaptation("messages[1].parts[0]", "substituted", "synthetic loss"),)
        return ()

    monkeypatch.setattr(reuse, "_preview_gemini", synthetic_preview)
    choice = reuse._choose_native_history(lm, call, streaming=True)
    assert choice.baseline is call.request and choice.request is seen[-1]
    assert choice.selected == {2}
    assert [d.reason for d in choice.decisions] == [
        "writer_refusal" if strict else "writer_loss_or_unverified_evidence", "missing_origin", "verified_reuse",
    ]
    assert [len(r.messages) for r in seen] == [6, 5, 4]
    assert [p.message_index for p in reuse._positioned_candidates(call._native_history, {2}, choice.request)] == [2]
    assert choice.request.messages[-1] is call.request.messages[-1]


def test_real_unproved_reporting_uses_exact_baseline_and_no_sidecar_does_no_work(monkeypatch):
    lm, call = prepared_fixture()
    choice = reuse._choose_native_history(lm, call, streaming=False)
    assert choice.request is call.request and not choice.selected
    assert [d.reason for d in choice.decisions] == ["writer_reporting_unproved"] * 3

    def unexpected(*args, **kwargs):
        pytest.fail("preview invoked without a sidecar")

    monkeypatch.setattr(reuse, "_inspect_destination", unexpected)
    no_history = replace(call, _native_history=None)
    assert reuse._choose_native_history(lm, no_history, streaming=False).request is call.request


def test_unattributed_strict_refusal_rechecks_ordinary_and_propagates_failure(monkeypatch):
    lm, call = prepared_fixture()
    seen = []

    def refuse(context, request):
        seen.append(request)
        raise UnsupportedFeatureError("unrelated refusal", provider="gemini", feature="config.user_id")

    monkeypatch.setattr(reuse, "_preview_gemini", refuse)
    with pytest.raises(UnsupportedFeatureError, match="unrelated refusal"):
        reuse._choose_native_history(lm, call, streaming=False)
    assert len(seen) == 2 and seen[1] is call.request and seen[0] is not call.request



@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.asyncio
async def test_fixed_destination_live_cache_restored_origin_parity(monkeypatch, synthetic_rule, streamed):
    import json
    from uuid import uuid4

    import dspy
    from dspy.clients import execution
    from tests.clients.test_lm_engine_execution import DualResponse, native_transport
    from tests.predict.test_native_record import _signed_answer_reply

    response = _signed_answer_reply("test-revision", "historical-synthetic")
    if streamed:
        response = DualResponse(status=200, body=b"", chunks=[b"data: " + response.read() + b"\n\n"])
    subsequent = _signed_answer_reply("test-revision", None)
    transport = native_transport(monkeypatch, [response, subsequent])
    lm = dspy.LM(MODEL, engine="lm15", api_key="fake", cache=True, num_retries=0)
    adapter = dspy.ChatAdapter()
    source = dspy.Predict("question -> answer")
    config = {"rollout_id": uuid4().hex}

    with dspy.context(lm=lm, adapter=adapter):
        if streamed:
            stream = dspy.streamify(
                source, is_async_program=True, stream_listeners=[dspy.streaming.StreamListener("answer")],
            )

            async def invoke_source():
                return [item async for item in stream(question="earlier", config=config)][-1]
        else:
            async def invoke_source():
                return await source.acall(question="earlier", config=config)

        live = await invoke_source()
        cached = await invoke_source()
        assert len(transport.requests) == 1
        entries = [result.to_history_entry(inputs={"question": "earlier"}) for result in (live, cached)]
        restored = dspy.History.model_validate_json(dspy.History(messages=[entries[1]]).model_dump_json())
        entries.append(restored.messages[0])

        class Turn(dspy.Signature):
            question: str = dspy.InputField()
            prior: dspy.History = dspy.InputField()
            answer: str = dspy.OutputField()

        calls, original = [], execution.prepare

        def spy(*args, **kwargs):
            call = original(*args, **kwargs)
            calls.append(call)
            return call

        monkeypatch.setattr(execution, "prepare", spy)
        result = await dspy.Predict(Turn).acall(question="next", prior=dspy.History(messages=entries))
    assert result.answer == "ok" and len(transport.requests) == 2
    assert "historical-synthetic" not in json.dumps(json.loads(transport.requests[1].body))
    call, = calls
    assert call._native_history.request is call.request
    proof = call._native_history
    assert len(proof.associations.alternatives) == 3
    assert all(a.record.origin == entries[0][_NATIVE_RECORD_KEY].origin for a in proof.associations.alternatives)
    hypothetical = _assemble_history_request(proof, {0, 1, 2})
    destination = reuse._inspect_destination(lm, call.options, hypothetical, streaming=False, asynchronous=True)
    positions = reuse._positioned_candidates(proof, {0, 1, 2}, hypothetical)
    assert [
        reuse.check_model_reuse(proof.associations.alternatives[p.ordinal].record,
                                destination.facts, hypothetical, p.message_index).value
        for p in positions
    ] == ["supported"] * 3  # synthetic precision rule only
    assert reuse._choose_native_history(lm, call, streaming=False).request is call.request
    assert len(transport.requests) == 2

def test_unknown_positioned_action_and_missing_coverage():
    _, call = prepared_fixture()
    selected = {0, 1, 2}
    assembled = _assemble_history_request(call._native_history, selected)
    positions = reuse._positioned_candidates(call._native_history, selected, assembled)
    record = Adaptation("messages[2].parts[0]", "clamped", "not a replay proof")
    assert reuse._loss_ordinals((record,), assembled, positions, coverage=COVERED) == {1}
    assert reuse._coverage_missing(assembled, positions, reuse._ReportingCoverage()) == selected
    assert reuse._coverage_missing(assembled, positions, COVERED) == set()
