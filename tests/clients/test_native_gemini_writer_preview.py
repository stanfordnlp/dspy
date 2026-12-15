import json
from dataclasses import replace

import pytest

import dspy
from dspy._vendor.lm15.providers.async_base import AsyncGeminiLM
from dspy._vendor.lm15.providers.gemini import GeminiLM
from dspy._vendor.lm15.router import ADAPTERS, _build_planning_lm
from dspy._vendor.lm15.types import ContinuationState, ToolResultPart
from dspy.clients import _native_reuse as reuse
from dspy.lm15 import (
    CacheConfig,
    Config,
    DataPart,
    FunctionTool,
    Message,
    Request,
    RouterConfig,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    UnsupportedFeatureError,
)

MODEL = "gemini/gemini-2.5-pro"


def signature(value):
    return ContinuationState("gemini", "thought_signature", {"value": value})


def offline_lm(**kwargs):
    def credential():
        pytest.fail("offline planning invoked a credential")

    return dspy.LM(MODEL, api_key=credential, engine="lm15", cache=False, **kwargs)


def wire_fixture():
    parts = [
        ThinkingPart("", continuation=(signature("opaque-empty"),)),
        TextPart("answer", continuation=(signature("opaque-text"),)),
        ThinkingPart("reason", continuation=(signature("opaque-thought"),)),
        ToolCallPart("a", "lookup", {"n": 1}, continuation=(signature("opaque-call"),)),
        ToolCallPart("b", "lookup", {"n": 2}),
    ]
    results = [ToolResultPart("a", [TextPart("success")], name="lookup"),
               ToolResultPart("b", [TextPart("failed")], name="lookup", is_error=True)]
    return Request(MODEL, [Message.user("question"), Message.assistant(parts), Message.tool(results),
                           Message.user("current")], system="system", tools=[FunctionTool("lookup")])


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_real_gemini_writer_preserves_observed_signed_wire(monkeypatch, streaming, asynchronous):
    def no_transport(*args, **kwargs):
        pytest.fail("offline planning attempted transport")

    monkeypatch.setattr(reuse._OfflineTransport, "stream", no_transport)
    request = wire_fixture()
    ctx = reuse._inspect_destination(offline_lm(), {}, request, streaming=streaming, asynchronous=asynchronous)
    assert ctx.facts.streaming is streaming and ctx.facts.asynchronous is asynchronous
    assert type(ctx.provider) is (AsyncGeminiLM if asynchronous else GeminiLM)
    assert type(ctx.writer) is GeminiLM
    wire, adaptations = ctx.writer._build(ctx.routed, stream=streaming, planning=True, policy=ctx.facts.policy)
    assert reuse._preview_gemini(ctx, request) == adaptations
    assert wire.url.endswith(":streamGenerateContent?alt=sse" if streaming else ":generateContent")
    doc = json.loads(wire.body)
    assert doc["systemInstruction"] == {"parts": [{"text": "system"}]}
    declaration, = doc["tools"][0]["functionDeclarations"]
    assert declaration["name"] == "lookup"
    assert [msg["role"] for msg in doc["contents"]] == ["user", "model", "user", "user"]
    assert doc["contents"][1]["parts"] == [
        {"text": "", "thought": True, "thoughtSignature": "opaque-empty"},
        {"text": "answer", "thoughtSignature": "opaque-text"},
        {"text": "reason", "thought": True, "thoughtSignature": "opaque-thought"},
        {"functionCall": {"id": "a", "name": "lookup", "args": {"n": 1}}, "thoughtSignature": "opaque-call"},
        {"functionCall": {"id": "b", "name": "lookup", "args": {"n": 2}}},
    ]
    results = [p["functionResponse"] for p in doc["contents"][2]["parts"]]
    assert [(p["id"], p["name"], p["response"]) for p in results] == [
        ("a", "lookup", {"result": "success"}), ("b", "lookup", {"error": "failed"}),
    ]
    assert not reuse._writer_coverage(ctx.facts).parts  # positive bytes are not reporting evidence


@pytest.mark.parametrize("policy", ["note", "silent", "refuse"])
@pytest.mark.parametrize("streaming", [False, True])
def test_actual_loss_is_silent_and_unrelated_refusal_is_structured(policy, streaming):
    from dspy.clients.backend_selection import select_backend

    request = wire_fixture()
    resolution = select_backend(offline_lm(), {}, request=request).resolution
    writer = _build_planning_lm(resolution, RouterConfig(env={}, adaptations=policy), ADAPTERS, reuse._OfflineTransport())
    foreign = ContinuationState("openai", "reasoning_item", {"opaque": "ignore"})
    malformed = ContinuationState("gemini", "thought_signature", {"value": ""})
    assistant = Message(
        "assistant", [
            ThinkingPart("demoted", continuation=(foreign,)),
            ThinkingPart("empty signature", continuation=(malformed,)),
            TextPart("one entry", continuation=(signature("keep"), foreign, signature("ignored-second"))),
            DataPart({"typed": True}),
        ],
        continuation=(signature("message-state"),),
    )
    modified = replace(request, model=resolution.model, messages=(request.messages[0], assistant, request.messages[-1]))
    wire, adaptations = writer._build(modified, stream=streaming, planning=True)
    assert adaptations == ()
    assert json.loads(wire.body)["contents"][1]["parts"] == [
        {"text": "demoted"}, {"text": "empty signature"}, {"text": "one entry", "thoughtSignature": "keep"},
        {"text": '{"typed":true}'},
    ]
    assert reuse._required_native_items(assistant) is None
    unrelated = replace(modified, config=Config(user_id="synthetic"))
    if policy == "refuse":
        with pytest.raises(UnsupportedFeatureError) as caught:
            writer._build(unrelated, stream=streaming, planning=True)
        assert caught.value.provider == "gemini" and caught.value.feature == "config.user_id"
    else:
        _, emitted = writer._build(unrelated, stream=streaming, planning=True)
        assert [(a.field, a.action) for a in emitted] == [("config.user_id", "dropped")]


def test_real_cached_prefix_omission_blocks_destination():
    lm = offline_lm()
    request = wire_fixture()
    ctx = reuse._inspect_destination(lm, {}, request, streaming=False, asynchronous=False)
    cache = CacheConfig(mode="auto", resource="cachedContents/synthetic", prefix_until_index=2)
    cached = replace(ctx.routed, config=Config(cache=cache))
    wire, records = ctx.writer._build(cached, stream=False, planning=True)
    body = json.loads(wire.body)
    assert body["contents"] == [{"role": "user", "parts": [{"text": "current"}]}]
    assert "systemInstruction" not in body and "tools" not in body
    assert body["cachedContent"] == "cachedContents/synthetic"
    assert not records
    assert reuse._inspect_destination(
        lm, {}, replace(cached, model=MODEL), streaming=False, asynchronous=False,
    ) is None


def test_destination_selection_uses_effective_endpoint(monkeypatch):
    request = wire_fixture()
    lm = offline_lm()
    def inspect(lm, options, req):
        return reuse._inspect_destination(lm, options, req, streaming=False, asynchronous=False)
    assert inspect(lm, {}, request) is not None
    monkeypatch.setenv("GEMINI_BASE_URL", "https://alternate.example.test/v1beta")
    assert inspect(lm, {}, request) is None
    assert inspect(lm, {"api_base": reuse._GEMINI_URL}, request) is not None
    assert inspect(lm, {"base_url": "https://alternate.example.test/v1beta"}, request) is None
    compatible = dspy.LM(MODEL, engine="litellm", cache=False)
    assert inspect(compatible, {}, request) is None
    auto = dspy.LM(MODEL, engine="auto", cache=False)
    assert inspect(auto, {"api_base": reuse._GEMINI_URL}, request) is not None
    assert inspect(auto, {"api_base": reuse._GEMINI_URL, "headers": {"X-Test": "header"}}, request) is None
    live = dspy.LM("gemini/gemini-2.5-flash-live-preview", engine="lm15", cache=False)
    assert inspect(live, {"api_base": reuse._GEMINI_URL}, replace(request, model=live.model)) is None

@pytest.mark.parametrize("bad_value", [None, "", True, 7])
def test_inventory_refuses_missing_or_non_string_thought_signature(bad_value):
    thought = ThinkingPart("text", continuation=(
        ContinuationState("gemini", "thought_signature", {"value": bad_value}),
    ))
    message = Message.assistant([thought])
    assert reuse._required_native_items(message) is None


def test_destination_rejects_websocket_and_unsupported_options_without_building(monkeypatch):
    from tests.test_utils.engines import recording_lm

    def unexpected(*args, **kwargs):
        pytest.fail("unsupported destination constructed a writer")

    monkeypatch.setattr(reuse, "_build_planning_lm", unexpected)
    req = wire_fixture()
    for extensions in ({"transport": "websocket"}, {"custom": True}):
        modified = replace(req, config=Config(extensions=extensions))
        lm = dspy.LM(MODEL, engine="auto", cache=False)
        assert reuse._inspect_destination(lm, {}, modified, streaming=True, asynchronous=True) is None
    custom = recording_lm(model=MODEL)
    assert reuse._inspect_destination(custom, {}, req, streaming=False, asynchronous=False) is None
