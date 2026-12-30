"""Metadata loading, native capability decisions, and provider token accounting."""

import json
from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import patch

import pytest

import dspy
import dspy.clients.model_metadata as metadata
from dspy.clients.costs import estimate_cost
from dspy.lm15 import Config, Message, Request, Response, Usage


@pytest.fixture(autouse=True)
def local_metadata(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(metadata, "_data", None)
    monkeypatch.setattr(metadata, "_source", {})


@pytest.fixture
def token_rates(monkeypatch):
    # Fixed inputs for DSPy's arithmetic, not assertions about current provider prices.
    monkeypatch.setattr(metadata, "_data", {
        "openai/gpt-4o": {"input_cost_per_token": 2.5e-6, "output_cost_per_token": 1e-5,
                          "cache_read_input_token_cost": 1.25e-6},
        "anthropic/claude-sonnet-4-5": {"input_cost_per_token": 3e-6, "output_cost_per_token": 1.5e-5,
                                       "cache_read_input_token_cost": 3e-7,
                                       "cache_creation_input_token_cost": 3.75e-6},
        "gemini/gemini-2.5-flash": {"input_cost_per_token": 3e-7, "output_cost_per_token": 2.5e-6},
    })


def test_tool_result_media_follows_route_policy():
    lm = dspy.LM("openai/gpt-4o", engine="lm15", model_type="chat")
    claude = dspy.LM("anthropic/claude-sonnet-4-5", engine="lm15")
    # Media inside tool results follows each route's lm15 policy, not the Chat/Responses split.
    assert lm.supported_tool_result_media == set()
    assert claude.supported_tool_result_media == {"image", "document"}
    assert dspy.LM("openai/gpt-4o", engine="lm15", model_type="responses").supported_tool_result_media == {
        "image", "document",
    }
    assert dspy.LM("xai/grok-4", engine="lm15").supported_tool_result_media == {"image"}
    # Gemini nests media in functionResponse parts only on the Gemini 3 class; 2.5 answers HTTP 400.
    assert dspy.LM("gemini/gemini-3-flash-preview", engine="lm15").supported_tool_result_media == {"image", "document"}
    assert dspy.LM("gemini/gemini-2.5-flash", engine="lm15").supported_tool_result_media == set()


def test_tool_result_media_follows_the_backend_that_runs_the_request():
    from dspy.clients.capabilities import tool_result_media
    from dspy.clients.requests import build_request

    claude = dspy.LM("anthropic/claude-sonnet-4-5", api_key="k")
    assert tool_result_media(claude, {}, build_request(claude, "hi", {})) == {"image", "document"}
    # Provider options lm15 cannot map send this request to LiteLLM, whose Chat writer carries no tool-result media.
    options = {"extra_body": {"metadata": {"run": "1"}}}
    assert tool_result_media(claude, options, build_request(claude, "hi", options)) == set()
    # So does a part native planning refuses: Anthropic's Messages writer takes no audio.
    audio = dspy.lm15.AudioPart(media_type="audio/wav", data="UklGRg==")
    request = build_request(claude, dspy.adapters.Prompt(messages=(dspy.lm15.Message.user((audio,)),)), {})
    assert tool_result_media(claude, {}, request) == set()


def test_snapshot_loads():
    data = metadata._snapshot()
    assert isinstance(data, dict) and data
    metadata.model_info("openai-chat", "unlisted")
    assert metadata.source_info()["source"] == "local"
    assert metadata.source_info()["is_env_forced"]


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("tools,schema,reasoning", [(True, False, True), (False, True, False), (None, None, None)])
def test_catalog_capabilities(monkeypatch, provider, tools, schema, reasoning):
    info = {key: value for key, value in {
        "supports_function_calling": tools, "supports_response_schema": schema, "supports_reasoning": reasoning,
    }.items() if value is not None}
    monkeypatch.setattr(metadata, "_data", {f"{provider}/test": info})
    lm = dspy.LM(f"{provider}/test", engine="lm15")
    assert lm.supports_function_calling is (tools is True)
    assert lm.supports_response_schema is (schema is True)
    assert lm.supports_reasoning is (reasoning is True)
    if schema:
        assert "response_format" in lm.supported_params


def test_unknown_and_custom_capabilities(monkeypatch):
    monkeypatch.setattr(metadata, "_data", {})
    assert not dspy.LM("openai/unlisted").supports_function_calling

    class Engine:
        supports_function_calling = True
        supported_params = frozenset({"tools"})
        supported_tool_result_media = frozenset({"image"})

        def complete(self, request):
            raise AssertionError("No generation during capability lookup")

    lm = dspy.LM("custom", engine=Engine())
    assert lm.supports_function_calling
    assert lm.supported_params == {"tools"}
    assert lm.supported_tool_result_media == {"image"}
    assert dspy.LM("custom", engine=type("E", (), {"complete": lambda self, r: None})()).supported_tool_result_media == set()


def test_lm15_restriction_beats_catalog(monkeypatch):
    monkeypatch.setattr(metadata, "_data", {"zai/glm-test": {
        "litellm_provider": "zai", "supports_response_schema": True,
        "supports_function_calling": True,
    }})
    lm = dspy.LM("zai:glm-test", engine="lm15")
    assert not lm.supports_response_schema
    assert "response_format" in lm.supported_params  # JSON mode, not schema enforcement


def test_missing_flags_inherit_but_false_and_prices_do_not(monkeypatch):
    monkeypatch.setattr(metadata, "_data", {
        "openai/test": {"supports_reasoning": False},
        "test": {"litellm_provider": "openai", "supports_reasoning": True,
                 "supports_function_calling": True, "input_cost_per_token": 9},
    })
    info = metadata.model_info("openai-chat", "test")
    assert info["supports_reasoning"] is False
    assert info["supports_function_calling"] is True
    assert "input_cost_per_token" not in info
    info["supports_reasoning"] = True
    assert metadata.model_info("openai-chat", "test")["supports_reasoning"] is False


@pytest.mark.parametrize("prefix,target", [("", "gpt-7-test"), ("openai/", "gpt-7-test"),
                                          ("openai/", "openai/gpt-7-test")])
def test_pointer_aliases_supply_capabilities_and_prices(monkeypatch, prefix, target):
    catalog = {
        prefix + "test-latest": {"alias_of": target},
        target: {"litellm_provider": "openai", "supports_function_calling": True,
                 "supports_response_schema": False, "input_cost_per_token": 2e-6,
                 "output_cost_per_token": 7e-6},
        "fallback_generalizations": {"rules": [{
            "pattern": "^gpt-7-test$", "model_info": {"supports_reasoning": True,
                                                       "supports_response_schema": True},
        }]},
    }
    monkeypatch.setattr(metadata, "_data", catalog)
    lm = dspy.LM("openai:test-latest", engine="lm15")
    assert lm.supports_function_calling
    assert not lm.supports_response_schema
    assert lm.supports_reasoning  # Rules match the target, not the alias spelling.
    assert metadata.model_info("openai-chat", "gpt-7-test")["supports_reasoning"]
    cost, _ = estimate_cost(answer("test-latest", input_tokens=3, output_tokens=5),
                            provider="openai-chat", requested_model="test-latest")
    assert cost == pytest.approx(41e-6)
    assert metadata.model_info("gateway", "test-latest", namespaces=("openai",))["supports_function_calling"]
    assert metadata.model_info("gateway", "test-latest", namespaces=()) == {}
    assert metadata.model_info("azure", "test-latest") == {}
    info = metadata.model_info("openai-chat", "test-latest")
    info["supports_function_calling"] = False
    assert metadata.model_info("openai-chat", "test-latest")["supports_function_calling"]
    assert catalog[prefix + "test-latest"] == {"alias_of": target}


@pytest.mark.parametrize("pointer", [
    {"alias_of": "missing"}, {"alias_of": "openai/test-latest"},
    {"alias_of": "another-alias"}, {"alias_of": []},
    {"alias_of": "fallback_generalizations"},
    {"alias_of": "target", "supports_function_calling": True},
])
def test_invalid_pointer_aliases_do_not_supply_metadata(monkeypatch, pointer):
    monkeypatch.setattr(metadata, "_data", {
        "openai/test-latest": pointer, "another-alias": {"alias_of": "target"},
        "target": {"litellm_provider": "openai", "supports_function_calling": True},
        "fallback_generalizations": {"rules": []},
    })
    assert metadata.model_info("openai-chat", "test-latest") == {}


def test_remote_first_once_and_fallback(monkeypatch):
    monkeypatch.delenv("LITELLM_LOCAL_MODEL_COST_MAP")
    with patch.object(metadata.urllib.request, "urlopen", side_effect=OSError("secret")) as fetch:
        metadata.model_info("openai-chat", "gpt-4o")
        metadata.model_info("openai-chat", "gpt-4o")
    assert fetch.call_count == 1
    assert metadata.source_info()["source"] == "local"
    assert metadata.source_info()["fallback_reason"] == "OSError"


@pytest.mark.parametrize("encoding", ["", "gzip"])
def test_valid_remote_map_is_adopted(monkeypatch, encoding):
    import gzip
    import io

    monkeypatch.delenv("LITELLM_LOCAL_MODEL_COST_MAP")
    data = metadata._snapshot()
    data["openai/test-remote"] = {"supports_reasoning": True}
    body = json.dumps(data).encode()
    response = io.BytesIO(gzip.compress(body) if encoding else body)
    response.headers = {"Content-Encoding": encoding}
    with patch.object(metadata.urllib.request, "urlopen", return_value=response):
        assert metadata.model_info("openai-chat", "test-remote")["supports_reasoning"]
    assert metadata.source_info()["source"] == "remote"


def test_slow_remote_map_falls_back_for_the_whole_process(monkeypatch):
    import io
    import threading

    monkeypatch.delenv("LITELLM_LOCAL_MODEL_COST_MAP")
    monkeypatch.setattr(metadata, "_FETCH_WAIT", 0.05)
    data = metadata._snapshot()
    data["openai/test-remote"] = {"supports_reasoning": True}
    release, finished = threading.Event(), threading.Event()

    def download(*args, **kwargs):
        release.wait(5)
        finished.set()
        return io.BytesIO(json.dumps(data).encode())

    with patch.object(metadata.urllib.request, "urlopen", side_effect=download):
        assert metadata.model_info("openai-chat", "test-remote") == {}
        release.set()
        assert finished.wait(5)
    # A download that finishes late never replaces the map chosen at first use.
    assert metadata.model_info("openai-chat", "test-remote") == {}
    assert metadata.source_info()["source"] == "local"
    assert metadata.source_info()["fallback_reason"] == "TimeoutError"


def answer(model, **usage):
    return Response(id=None, model=model, message=Message.assistant("ok"),
                    finish_reason="stop", usage=Usage(**usage))


def test_openai_cached_input_and_reasoning_are_not_double_counted(token_rates):
    response = answer("gpt-4o", input_tokens=100, output_tokens=30, cache_read_tokens=40, reasoning_tokens=10)
    cost, details = estimate_cost(response, provider="openai-chat", requested_model=response.model)
    assert cost == pytest.approx(60 * 2.5e-6 + 40 * 1.25e-6 + 30 * 1e-5)
    assert details["kind"] == "estimate"


def test_anthropic_cache_is_part_of_canonical_input(token_rates):
    response = answer("claude-sonnet-4-5", input_tokens=160, output_tokens=30,
                      cache_read_tokens=40, cache_write_tokens=20)
    cost, _ = estimate_cost(response, provider="anthropic", requested_model=response.model)
    assert cost == pytest.approx(100 * 3e-6 + 40 * 3e-7 + 20 * 3.75e-6 + 30 * 1.5e-5)


@pytest.mark.parametrize("served_tier", [None, "unspecified"])
def test_gemini_reasoning_is_part_of_canonical_output(token_rates, served_tier):
    response = answer("gemini-2.5-flash", input_tokens=100, output_tokens=40, reasoning_tokens=10)
    if served_tier is not None:
        response = replace(response, provider_data={"usageMetadata": {"serviceTier": served_tier}})
    cost, details = estimate_cost(response, provider="gemini", requested_model=response.model)
    assert cost == pytest.approx(100 * 3e-7 + 40 * 2.5e-6)
    assert details["kind"] == "estimate"


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("inputs", [200000, 200001])
def test_long_context_and_priority_rates(monkeypatch, provider, inputs):
    monkeypatch.setattr(metadata, "_data", {f"{provider}/test": {
        "input_cost_per_token_priority": 1e-6,
        "output_cost_per_token_priority": 4e-6,
        "input_cost_per_token_above_200k_tokens_priority": 2e-6,
        "output_cost_per_token_above_200k_tokens_priority": 8e-6,
    }})
    response = answer("test", input_tokens=inputs, output_tokens=30, reasoning_tokens=10, cache_read_tokens=100000)
    request = Request(model="test", messages=(Message.user("hi"),), config=Config(service_tier="priority"))
    cost, _ = estimate_cost(response, provider=provider, requested_model="test", request=request)
    assert cost == pytest.approx((inputs * 1e-6 + 30 * 4e-6) * (2 if inputs > 200000 else 1))


@pytest.mark.parametrize("inputs", [200000, 200001])
@pytest.mark.parametrize("tier", [None, "priority"])
def test_price_thresholds_belong_to_each_dimension_and_tier(monkeypatch, inputs, tier):
    monkeypatch.setattr(metadata, "_data", {"vertex_ai/test": {
        "input_cost_per_token": 1e-6,
        "input_cost_per_token_above_100k_tokens": 2e-6,
        "output_cost_per_token": 3e-6,
        "input_cost_per_audio_token": 7e-6,
        "input_cost_per_audio_token_above_200k_tokens": 9e-6,
        "input_cost_per_token_priority": 4e-6,
        "output_cost_per_token_priority": 6e-6,
        "input_cost_per_audio_token_priority": 11e-6,
        "input_cost_per_audio_token_above_300k_tokens_priority": 13e-6,
    }})
    response = answer("test", input_tokens=inputs, input_audio_tokens=50, cache_read_tokens=10,
                      output_tokens=5, reasoning_tokens=2)
    request = Request(model="test", messages=(Message.user("hi"),), config=Config(service_tier=tier))
    cost, _ = estimate_cost(response, provider="vertex", requested_model="test", request=request)
    # Cache/reasoning fall back to their ordinary dimension's independently selected rate.
    expected = ((inputs - 50) * 4e-6 + 50 * 11e-6 + 5 * 6e-6 if tier else
                (inputs - 50) * 2e-6 + 50 * (9e-6 if inputs > 200000 else 7e-6) + 5 * 3e-6)
    assert cost == pytest.approx(expected)


@pytest.mark.parametrize("namespaces", [None, ("databricks",)])
def test_scheduled_prices_follow_current_time_without_changing_catalog(monkeypatch, namespaces):
    monkeypatch.setattr(metadata, "_data", {
        "databricks/test": {
            "input_cost_per_token": 1e-6,
            "input_cost_per_token_above_200k_tokens": 2e-6,
            "output_cost_per_token": 4e-6,
            "scheduled_pricing": [
                None,
                {"effective_at": "2027-01-01", "input_cost_per_token": 999},
                {"effective_at": "invalid", "input_cost_per_token": 999},
                {"effective_at": None, "input_cost_per_token": 999},
                {"effective_at": "2027-02-02T08:00:00", "input_cost_per_token": 5e-6},
                {"effective_at": "2027-02-01T09:00:00+01:00", "input_cost_per_token": 3e-6,
                 "output_cost_per_token": 6e-6, "input_cost_per_token_above_200k_tokens": None,
                 "source": "https://example.com/prices"},
            ],
        },
        "databricks/alias": {"alias_of": "databricks/test"},
    })
    provider = "declared" if namespaces else "databricks"
    # Deliberately revisit the promo period after both switches to detect catalog mutation.
    for moment, input_rate, output_rate in (
        ("2027-02-01T07:59:59", 2e-6, 4e-6),
        ("2027-02-01T08:00:00", 3e-6, 6e-6),
        ("2027-02-02T08:00:00", 5e-6, 6e-6),
        ("2027-02-01T07:59:59", 2e-6, 4e-6),
    ):
        with patch("dspy.clients.costs.datetime", wraps=datetime) as clock:
            clock.now.return_value = datetime.fromisoformat(moment).replace(tzinfo=timezone.utc)
            for model in ("test", "alias"):
                cost, details = estimate_cost(answer(model, input_tokens=200001, output_tokens=10, cache_write_tokens=20),
                                              provider=provider, requested_model=model, namespaces=namespaces)
                assert cost == pytest.approx(200001 * input_rate + 10 * output_rate)
                assert details["kind"] == "estimate"


def test_unknown_price_and_malformed_metadata_do_not_fail_generation(monkeypatch):
    monkeypatch.setattr(metadata, "_data", {})
    response = answer("unknown", input_tokens=1, output_tokens=1)
    assert estimate_cost(response, provider="openai-chat", requested_model="unknown")[0] is None
    monkeypatch.setattr("dspy.clients.costs.model_info", lambda *args: {"broken": object()})
    assert estimate_cost(response, provider="openai-chat", requested_model="unknown")[0] is None


@pytest.mark.parametrize("router_name", ["model-router", "azure/model-router"])
@pytest.mark.parametrize("fallback", [False, True])
def test_azure_router_fee_is_not_an_inference_estimate(monkeypatch, router_name, fallback):
    data = {
        "azure/model-router": {"litellm_provider": "azure", "input_cost_per_token": 1e-7,
                               "output_cost_per_token": 8e-8},
        "openai/model-router": {"litellm_provider": "openai", "input_cost_per_token": 2e-6,
                                "output_cost_per_token": 7e-6},
    }
    monkeypatch.setattr(metadata, "_data", data)
    response = answer("unlisted-selected-model" if fallback else router_name, input_tokens=1000, output_tokens=500)
    for provider, namespaces in (("azure-chat", None), ("declared-azure", ("azure",))):
        cost, details = estimate_cost(response, provider=provider, requested_model=router_name, namespaces=namespaces)
        assert cost is None
        assert details["kind"] == "unknown"
    # The refusal belongs to the Azure catalog entry, not an arbitrary model name.
    cost, _ = estimate_cost(answer("model-router", input_tokens=1000, output_tokens=500),
                            provider="openai-chat", requested_model="model-router")
    assert cost == pytest.approx(0.0055)


@pytest.mark.parametrize("reported", [None, 0, 0.123])
def test_cost_provenance_survives_cache_record(reported, token_rates):
    from dataclasses import replace

    from dspy.clients.call_result import CallResult, combine

    response = answer("gpt-4o", input_tokens=1, output_tokens=1)
    if reported is not None:
        response = replace(response, provider_data={"_hidden_params": {"response_cost": reported}})
    result = CallResult.native(response)
    result.cost, result.cost_details = estimate_cost(response, provider="openai-chat", requested_model=response.model)
    assert result.cost == (reported if reported is not None else pytest.approx(12.5e-6))
    assert result.cost_details["kind"] == ("reported" if reported is not None else "estimate")
    cached = CallResult.load(result.dump())
    assert cached.cost == result.cost
    assert cached.cost_details == result.cost_details
    assert cached.usage == {}
    assert combine([result, result], model_type="chat").cost == result.cost * 2


def test_family_rule_provider_limits_only_known_entries(monkeypatch):
    monkeypatch.setattr(metadata, "_data", {
        "openai/gpt-test": {"litellm_provider": "openai", "supports_vision": False},
        "proxy/gpt-test": {"litellm_provider": "proxy"},
        "fallback_generalizations": {"rules": [{
            "pattern": "^gpt-",
            "fill_missing_for_providers": ["openai"],
            "model_info": {"supports_reasoning": True, "supports_vision": True,
                           "input_cost_per_token": 99},
        }]},
    })
    assert dspy.LM("openai/gpt-test", engine="lm15").supports_reasoning
    assert metadata.model_info("openai-chat", "gpt-test")["supports_vision"] is False
    assert "supports_reasoning" not in metadata.model_info("proxy", "gpt-test")
    unknown = metadata.model_info("proxy", "gpt-unlisted")
    assert unknown["supports_reasoning"] is True
    assert "input_cost_per_token" not in unknown


@pytest.mark.parametrize("provider,namespace", [("fireworks", "fireworks_ai"), ("together", "together_ai")])
def test_native_inference_hosts_use_their_metadata_namespace(monkeypatch, provider, namespace):
    monkeypatch.setattr(metadata, "_data", {
        f"{namespace}/vendor/model": {
            "litellm_provider": namespace, "supports_function_calling": True,
            "input_cost_per_token": 2e-6, "output_cost_per_token": 7e-6,
        },
        "vendor/model": {"litellm_provider": "openai", "input_cost_per_token": 99},
    })
    lm = dspy.LM(f"{namespace}/vendor/model", engine="lm15", api_key="test")
    assert lm.supports_function_calling
    cost, details = estimate_cost(answer("vendor/model", input_tokens=3, output_tokens=5),
                                  provider=provider, requested_model="vendor/model")
    assert cost == pytest.approx(41e-6)
    assert details["provider"] == provider


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("engine", ["auto", "lm15"])
@pytest.mark.parametrize("model_type", ["chat", "responses"])
async def test_native_estimated_cost_through_public_calls_and_cache(monkeypatch, token_rates, engine, model_type, asynchronous):
    from tests.clients.test_lm_engine_execution import DualResponse, native_transport

    body = {"id": "r", "model": "gpt-4o", "status": "completed",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "input_tokens": 10, "output_tokens": 2, "total_tokens": 12}}
    transport = native_transport(monkeypatch, [DualResponse(status=200, body=json.dumps(body).encode())])
    lm = dspy.LM("openai/gpt-4o", engine=engine, model_type=model_type, api_key="fake", cache=True)
    first = await lm.acall("cost regression") if asynchronous else lm("cost regression")
    cold = lm.history[-1]
    assert first == ([{"text": "ok"}] if model_type == "responses" else ["ok"])
    assert cold["usage"]["total_tokens"] == 12
    assert cold["cost"] == pytest.approx(45e-6)
    details = cold["cost_details"]
    assert details["kind"] == "estimate"
    second = await lm.acall("cost regression") if asynchronous else lm("cost regression")
    assert second == first
    assert len(transport.requests) == 1
    assert lm.history[-1]["cost"] == cold["cost"]
    assert lm.history[-1]["cost_details"] == details
    assert lm.history[-1]["usage"] == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("provider", ["anthropic", "gemini", "xai", "openai"])
async def test_canonical_usage_and_cost_through_provider_wire(monkeypatch, provider, asynchronous):
    from dspy.utils.usage_tracker import track_usage
    from tests.clients.test_lm_engine_execution import DualResponse, native_transport

    monkeypatch.setattr(metadata, "_data", {f"{provider}/test": {
        "input_cost_per_token": 2e-6, "output_cost_per_token": 7e-6,
        "cache_read_input_token_cost": 1e-6, "cache_creation_input_token_cost": 3e-6,
        "output_cost_per_reasoning_token": 11e-6,
    }})
    if provider == "anthropic":
        body = {"model": "test", "role": "assistant", "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn", "usage": {"input_tokens": 100, "output_tokens": 30,
                    "cache_read_input_tokens": 40, "cache_creation_input_tokens": 20}}
        inputs, outputs, cost = 160, 30, 510e-6
    elif provider == "gemini":
        body = {"modelVersion": "test", "candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]},
                "finishReason": "STOP"}], "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 30,
                "thoughtsTokenCount": 10, "toolUsePromptTokenCount": 5, "totalTokenCount": 145}}
        inputs, outputs, cost = 105, 40, 530e-6
    else:
        body = {"model": "test", "choices": [{"message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop"}], "usage": {"prompt_tokens": 100, "completion_tokens": 30,
                "total_tokens": 140 if provider == "xai" else 130,
                "completion_tokens_details": {"reasoning_tokens": 10}}}
        inputs, outputs, cost = 100, 40 if provider == "xai" else 30, 520e-6 if provider == "xai" else 450e-6
    transport = native_transport(monkeypatch, [DualResponse(status=200, body=json.dumps(body).encode())])
    lm = dspy.LM(f"{provider}/test", engine="lm15", model_type="chat", api_key="fake", cache=True)
    with track_usage() as tracker:
        assert (await lm.acall("canonical usage") if asynchronous else lm("canonical usage")) == ["ok"]
        cold = lm.history[-1]
        assert cold["usage"]["prompt_tokens"] == inputs
        assert cold["usage"]["completion_tokens"] == outputs
        assert cold["usage"]["total_tokens"] == inputs + outputs
        assert cold["cost"] == pytest.approx(cost)
        assert (await lm.acall("canonical usage") if asynchronous else lm("canonical usage")) == ["ok"]
        assert tracker.get_total_tokens()[lm.model]["total_tokens"] == inputs + outputs
    assert len(transport.requests) == 1
    assert lm.history[-1]["usage"] == {}
    assert lm.history[-1]["cost"] == cold["cost"]


def test_pre_canonical_usage_cache_record_is_a_miss(monkeypatch):
    from tests.clients.test_lm_engine_execution import native_transport, wire

    transport = native_transport(monkeypatch, [wire("fresh")])
    lm = dspy.LM("openai/gpt-4o-mini", engine="lm15", model_type="chat", api_key="fake", cache=True)
    old = {"_dspy_format": "dspy-lm15-result-v1", "outputs": ["stale"], "usage": {}, "cost": 123,
           "response_model": "test", "responses": [{"model": "test", "message": {"role": "assistant", "parts": []},
           "usage": {"input_tokens": 10, "cache_read_tokens": 40, "output_tokens": 2}}]}
    with monkeypatch.context() as m:
        m.setattr(dspy.cache, "get", lambda *args: old)
        assert lm("old accounting cache") == ["fresh"]
    assert lm("old accounting cache") == ["fresh"]
    assert len(transport.requests) == 1
    assert lm.history[-1]["usage"] == {}
    assert lm.history[-1]["cost"] != 123


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("namespaces", [("gateway_prices",), ()])
async def test_registered_provider_ignores_generic_sdk_cost(monkeypatch, asynchronous, namespaces):
    from dspy.lm15 import AccessPolicy, OpenAIChatCompat, ProviderDefinition, register_provider, unregister_provider
    from tests.clients.test_lm_engine_execution import DualResponse, native_transport

    monkeypatch.setattr(metadata, "_data", {
        "gateway_prices/gpt-4o": {"input_cost_per_token": 0.01, "output_cost_per_token": 0.02},
        "openai/gpt-4o": {"input_cost_per_token": 2.5e-6, "output_cost_per_token": 1e-5},
    })
    body = {"model": "gpt-4o", "_hidden_params": {"response_cost": 45e-6},
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}
    transport = native_transport(monkeypatch, [DualResponse(status=200, body=json.dumps(body).encode())])
    register_provider(ProviderDefinition.chat(AccessPolicy(
        provider="cost-gateway", base_url="https://cost-gateway.test/v1",
        auth_modes=("bearer",), auth_scheme=("bearer",),
    ), compat=OpenAIChatCompat()), metadata_namespaces=namespaces)
    try:
        lm = dspy.LM("cost-gateway/gpt-4o", api_key="test", cache=True)
        assert (await lm.acall("gateway cost") if asynchronous else lm("gateway cost")) == ["ok"]
        cold = lm.history[-1]
        assert json.loads(transport.requests[0].body)["model"] == "gpt-4o"
        assert cold["response"].provider_data["_hidden_params"]["response_cost"] == 45e-6
        if namespaces:
            assert cold["cost"] == pytest.approx(0.14)
            assert cold["cost_details"]["kind"] == "estimate"
            assert cold["cost_details"]["provider"] == "cost-gateway"
            assert cold["cost_details"]["metadata"]["namespaces"] == list(namespaces)
        else:
            assert cold["cost"] is None
            assert cold["cost_details"] == {
                "kind": "unknown", "reason": "declared provider names no metadata namespace for pricing",
            }
        assert (await lm.acall("gateway cost") if asynchronous else lm("gateway cost")) == ["ok"]
        assert len(transport.requests) == 1
        assert lm.history[-1]["cost"] == cold["cost"]
        assert lm.history[-1]["cost_details"] == cold["cost_details"]
        assert lm.history[-1]["usage"] == {}
    finally:
        unregister_provider("cost-gateway")
