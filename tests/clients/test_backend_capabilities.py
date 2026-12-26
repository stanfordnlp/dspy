"""Capability planning follows the native route, including per-call overrides."""

import asyncio

import pytest

import dspy
from dspy.clients import capabilities as hints
from dspy.clients.engines import AsyncLM15Engine, LM15Engine
from dspy.lm15 import Message, Response, Usage


@pytest.fixture
def metadata(monkeypatch):
    monkeypatch.setattr(hints, "model_info", lambda *args, **kwargs: {
        "supports_function_calling": True, "supports_reasoning": True, "supports_response_schema": True,
    })


@pytest.mark.parametrize("engine", ["auto", "lm15"])
def test_native_capabilities_follow_snapshot(engine, metadata):
    lm = dspy.LM("openai/gpt-4o", engine=engine, api_key="fake", api_base="https://example.invalid")
    assert lm.supports_function_calling
    assert lm.supports_reasoning
    assert lm.supports_response_schema
    assert "response_format" in lm.supported_params
    lm.close()


def test_copy_recomputes_capabilities_without_mutating_source(monkeypatch):
    monkeypatch.setattr(hints, "model_info", lambda provider, model, **kwargs: {
        "supports_response_schema": model == "gpt-4o",
    })
    lm = dspy.LM("openai/gpt-4o")
    assert lm.supports_response_schema
    assert not lm.copy(model="openai/unlisted").supports_response_schema
    assert lm.supported_tool_result_media == {"image", "document"}
    assert not lm.copy(model_type="chat").supported_tool_result_media
    assert lm.supports_response_schema


def test_decision_requests_follow_provider_on_equal_model_strings():
    class CatalogModel(str):
        provider = "typesafe"

    lm = dspy.LM("gpt-4o")
    assert not lm.supports_decision_requests
    assert lm.copy(model=CatalogModel("gpt-4o")).supports_decision_requests


def test_warm_capabilities_recheck_client_defaults(metadata):
    lm = dspy.LM("openai/gpt-4o", engine="lm15")
    assert lm.supports_reasoning
    lm.kwargs["headers"] = {"x-test": "yes"}
    with pytest.raises(dspy.LMUnsupportedFeatureError):
        _ = lm.supports_reasoning


def test_configuration_refusal_matches_execution(metadata):
    lm = dspy.LM("openai/gpt-4o", engine="lm15", headers={"x-test": "yes"})
    with pytest.raises(dspy.LMUnsupportedFeatureError):
        lm("hello")
    with pytest.raises(dspy.LMUnsupportedFeatureError):
        _ = lm.supports_response_schema


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_adapter_rejects_unsupported_call_time_client_without_leaking_override(asynchronous, metadata):
    lm = dspy.LM("openai/gpt-4o", engine="lm15", cache=False)
    assert lm.supports_response_schema
    adapter = dspy.JSONAdapter()
    args = (lm, {"custom_llm_provider": "alternate"}, dspy.Signature("question -> answer"), [], {"question": "hi"})
    with pytest.raises(dspy.LMUnsupportedFeatureError):
        await adapter.acall(*args) if asynchronous else adapter(*args)
    assert "custom_llm_provider" not in lm.kwargs
    assert lm.supports_response_schema


def test_chat_adapter_does_not_enable_unsupported_tools(monkeypatch):
    monkeypatch.setattr(hints, "model_info", lambda *args, **kwargs: {"supports_function_calling": False})
    requests = []

    def complete(self, request):
        requests.append(request)
        return Response(None, request.model, Message.assistant('[[ ## calls ## ]]\n{"tool_calls": []}'), "stop", Usage())

    monkeypatch.setattr(LM15Engine, "complete", complete)
    signature = dspy.Signature({
        "tools": (list[dspy.Tool], dspy.InputField()), "calls": (dspy.ToolCalls, dspy.OutputField()),
    })
    result = dspy.ChatAdapter(use_native_function_calling=True, use_json_adapter_fallback=False)(
        dspy.LM("openai/gpt-4o", cache=False), {}, signature, [], {"tools": [dspy.Tool(lambda query: query)]},
    )
    assert result[0]["calls"].tool_calls == []
    assert requests[0].tools == ()
    assert requests[0].config.tool_choice is None


@pytest.mark.asyncio
async def test_concurrent_planning_scopes_are_isolated(metadata, monkeypatch):
    async def complete(self, request):
        await asyncio.sleep(0)
        assert request.config.response_format is not None
        return Response(None, request.model, Message.assistant('{"answer":"native"}'), "stop", Usage())

    monkeypatch.setattr(AsyncLM15Engine, "complete", complete)
    lm = dspy.LM("openai/gpt-4o", engine="lm15", cache=False)
    adapter = dspy.JSONAdapter()
    signature = dspy.Signature("question -> answer")
    try:
        results = await asyncio.gather(
            adapter.acall(lm, {}, signature, [], {"question": "a"}),
            adapter.acall(lm, {"headers": {"x-test": "no"}}, signature, [], {"question": "b"}),
            return_exceptions=True,
        )
        assert results[0] == [{"answer": "native"}]
        assert isinstance(results[1], dspy.LMUnsupportedFeatureError)
        assert lm.supports_response_schema
    finally:
        await lm.aclose()


@pytest.mark.parametrize("engine", ["auto", "litellm"])
def test_deepseek_uses_json_object_instead_of_json_schema(engine):
    if engine == "litellm":
        pytest.importorskip("litellm")

    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    seen_formats = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length))
            rf = body.get("response_format")
            seen_formats.append(rf)
            if isinstance(rf, dict) and rf.get("type") == "json_schema":
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps({"error": {"message": "invalid response_format type json_schema"}}).encode()
                )
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {
                        "id": "chatcmpl-1",
                        "object": "chat.completion",
                        "model": "deepseek-flash",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": '{"answer": "42"}'},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
                    }
                ).encode()
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        lm = dspy.LM(
            "deepseek/deepseek-flash",
            engine=engine,
            api_key="k",
            api_base=f"http://127.0.0.1:{server.server_port}",
            cache=False,
            num_retries=0,
        )
        assert not lm.supports_response_schema
        with dspy.context(lm=lm, adapter=dspy.JSONAdapter()):
            out = dspy.Predict("question -> answer")(question="What is 6*7?")
        assert out.answer == "42"
        assert seen_formats == [{"type": "json_object"}]
    finally:
        server.shutdown()
        server.server_close()


def test_openrouter_deepseek_disables_response_schema(metadata, monkeypatch):
    from types import SimpleNamespace

    native_lm = dspy.LM("openrouter/deepseek/deepseek-chat", engine="auto", api_key="k", api_base="https://example.invalid")
    assert not native_lm.supports_response_schema
    native_lm.close()

    fake_litellm = SimpleNamespace(
        get_supported_openai_params=lambda **kwargs: ["response_format"],
        supports_function_calling=lambda **kwargs: True,
        supports_reasoning=lambda *args, **kwargs: False,
        supports_response_schema=lambda **kwargs: True,
    )
    monkeypatch.setattr("dspy.clients._litellm.get_litellm", lambda feature=None: fake_litellm)

    deepseek_lm = dspy.LM("openrouter/deepseek/deepseek-chat", engine="litellm")
    assert not deepseek_lm.supports_response_schema

    openai_lm = dspy.LM("openrouter/openai/gpt-4o", engine="litellm")
    assert openai_lm.supports_response_schema
