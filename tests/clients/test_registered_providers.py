"""dspy.lm15.register_provider: an HTTP provider lm15's registry does not
list becomes a native route for every dspy.LM constructed afterwards, with
the LM's client settings honored — the alternative to writing a custom
engine for it (cmpnd-ai/breaka-your-lm gauntlet/fireworks.py, 2026-09-16).

The rules pinned here came out of review of the first design (dspy#10441):
one binding per LM, a native route that keeps the declared destination and
credential, and aliases that grant nothing but a spelling.
"""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import dspy
from dspy.clients.backend_selection import select_backend
from dspy.clients.execution import _select_engine, prepare
from dspy.lm15 import (
    AccessPolicy,
    AnthropicCompat,
    EndpointSupport,
    ModelSupport,
    OpenAIChatCompat,
    OpenAIResponsesCompat,
    ProviderDefinition,
    RegisteredProvider,
    register_provider,
    registered_providers,
    unregister_provider,
)

MODEL = "accounts/fireworks/models/deepseek-v4-flash"  # in the bundled metadata snapshot (tools, reasoning, schema, prices)


@pytest.fixture
def server():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append({"auth": self.headers.get("Authorization"), "path": self.path, "body": body,
                         "headers": dict(self.headers)})
            out = {"id": "x", "object": "chat.completion", "model": body["model"],
                   "choices": [{"index": 0, "message": {"role": "assistant", "content": "Paris"}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
            if self.path == "/v1/responses":
                out = {"id": "x", "object": "response", "model": body["model"], "status": "completed",
                       "created_at": 0, "error": None, "incomplete_details": None, "instructions": None, "metadata": {},
                       "parallel_tool_calls": True, "temperature": 0.3, "tool_choice": "auto", "tools": [], "top_p": 1,
                       "max_output_tokens": 37, "previous_response_id": None, "reasoning": None,
                       "text": {"format": {"type": "text"}}, "truncation": "disabled", "user": None,
                       "output": [{"id": "msg", "status": "completed", "type": "message", "role": "assistant", "content": [
                           {"type": "output_text", "text": "Paris", "annotations": []}]}],
                       "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}}
            elif self.path == "/v1/messages":
                out = {"id": "x", "type": "message", "model": body["model"], "role": "assistant",
                       "content": [{"type": "text", "text": "Paris"}], "stop_reason": "end_turn",
                       "usage": {"input_tokens": 10, "output_tokens": 5}}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = threading.Thread(target=http.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{http.server_port}/v1", seen
    finally:
        http.shutdown()
        http.server_close()
        worker.join()


def _definition(base_url, provider="private-fireworks", aliases=("private-fireworks-ai",), headers=(), auth_scheme=("bearer",), **compat):
    compat.setdefault("max_tokens_field", "max_tokens")
    return ProviderDefinition.chat(
        AccessPolicy(provider=provider, supports=EndpointSupport(complete=True, stream=True, models=True),
                     auth_modes=("bearer",), auth_scheme=auth_scheme, env_keys=("PRIVATE_FIREWORKS_API_KEY",),
                     base_url=base_url, headers=tuple(headers)),
        compat=OpenAIChatCompat(**compat),
        aliases=aliases, note="Fireworks (test)",
    )


@pytest.fixture(autouse=True)
def clean_registry(monkeypatch):
    import dspy.clients.model_metadata as metadata

    for name in ("PRIVATE_FIREWORKS_API_KEY", "PRIVATE_FIREWORKS_API_BASE", "PRIVATE_FIREWORKS_BASE_URL", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    # Capabilities and prices come from the bundled metadata snapshot, not
    # from the remote metadata map (or whichever a sibling test loaded first).
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(metadata, "_data", None)
    monkeypatch.setattr(metadata, "_source", {})
    before = {b.id for b in registered_providers()}
    yield
    for binding in registered_providers():
        if binding.id not in before:
            unregister_provider(binding.id)


# ─── the registry ─────────────────────────────────────────────────────


def test_register_is_idempotent_and_replace_is_explicit():
    definition = _definition("https://api.fireworks.test/v1")
    binding = register_provider(definition)
    assert isinstance(binding, RegisteredProvider) and binding.definition is definition
    assert register_provider(definition) is binding  # same registration: no-op
    with pytest.raises(ValueError, match="already registered with a different registration"):
        register_provider(_definition("https://other.test/v1"))
    with pytest.raises(ValueError, match="already registered with a different registration"):
        register_provider(definition, metadata_namespaces=("fireworks_ai",))  # statements are part of it
    replaced = register_provider(_definition("https://other.test/v1"), replace=True)
    assert registered_providers() == (replaced,)
    unregister_provider("private-fireworks")
    assert registered_providers() == ()
    unregister_provider("private-fireworks")  # unknown: ignored


def test_arguments_are_type_checked():
    definition = _definition("https://x.test/v1")
    with pytest.raises(TypeError, match="ProviderDefinition"):
        register_provider("private-fireworks")
    with pytest.raises(TypeError, match="ModelSupport"):
        register_provider(definition, supports={"function_calling": True})
    with pytest.raises(TypeError, match="models= maps"):
        register_provider(definition, models={MODEL: True})
    with pytest.raises(TypeError, match="metadata_namespaces"):
        register_provider(definition, metadata_namespaces="fireworks_ai")
    with pytest.raises(TypeError, match="True, False or None"):
        ModelSupport(function_calling="yes")


def test_spellings_lm15_already_uses_are_refused():
    for taken in ("groq", "ollama-chat", "fireworks"):
        with pytest.raises(Exception, match="already names"):
            register_provider(_definition("https://x.test/v1", provider="new-door", aliases=(taken,)))
    register_provider(_definition("https://x.test/v1"))
    with pytest.raises(ValueError, match=r"spells \['private-fireworks-ai'\] like the registered provider 'private-fireworks'"):
        register_provider(_definition("https://x.test/v1", provider="other", aliases=("private-fireworks-ai",)))


# ─── one binding per LM ───────────────────────────────────────────────


def test_an_lm_binds_the_registrations_present_at_construction(server):
    base, _ = server
    before = dspy.LM(f"private-fireworks/{MODEL}", engine="lm15", api_key="k", cache=False)
    register_provider(_definition(base))
    after = dspy.LM(f"private-fireworks/{MODEL}", engine="lm15", api_key="k", cache=False, num_retries=0)
    with pytest.raises(dspy.LMConfigurationError):
        before("hi")  # bound nothing; stays as it was
    assert select_backend(after).resolution.declared
    assert after("hi") == ["Paris"]
    assert after.copy(temperature=0.5)._providers is after._providers  # copies share the binding
    after.close()


def test_replacing_a_registration_never_splits_an_lm(server):
    base, _ = server
    register_provider(_definition(base, max_tokens_field="max_tokens"))
    lm = dspy.LM(f"private-fireworks/{MODEL}", api_key="k", cache=False, num_retries=0)
    call = prepare(lm, "hi", {"max_tokens": 7})
    sync_engine, _ = _select_engine(lm, call, False)
    register_provider(_definition("http://127.0.0.1:9/v1", max_tokens_field="max_completion_tokens"), replace=True)
    # Selection, the cached sync engine and a fresh async engine all read the
    # LM's own binding, not the registry as it is now.
    assert select_backend(lm).resolution.compat.max_tokens_field == "max_tokens"
    same, _ = _select_engine(lm, call, False)
    assert same is sync_engine and same.config.providers[0].access.base_url == base

    async def async_engine():
        engine, _ = _select_engine(lm, call, True)
        return engine.config.providers[0].access.base_url

    assert asyncio.run(async_engine()) == base
    assert lm("hi") == ["Paris"]  # still the address it was built with
    fresh = dspy.LM(f"private-fireworks/{MODEL}", api_key="k", cache=False, num_retries=0)
    assert select_backend(fresh).resolution.compat.max_tokens_field == "max_completion_tokens"
    lm.close()


# ─── routing through dspy.LM ──────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("preset", [False, True])
@pytest.mark.parametrize("dialect,engine", [
    ("chat", "lm15"), ("responses", "lm15"), ("anthropic", "lm15"), ("responses", "litellm"),
])
async def test_built_requests_reach_each_registered_dialect(server, dialect, preset, asynchronous, engine):
    from dspy.clients.requests import build_request

    if engine == "litellm":
        pytest.importorskip("litellm")
    base, seen = server
    compat = {"chat": OpenAIChatCompat(max_tokens_field="max_tokens"),
              "responses": OpenAIResponsesCompat(), "anthropic": AnthropicCompat()}[dialect]
    declared_base = base
    if preset:
        compat, declared_base = {
            "chat": ("groq", "https://api.groq.com/openai/v1"),
            "responses": ("openai", "https://api.openai.com/v1"),
            "anthropic": ("anthropic", "https://api.anthropic.com/v1"),
        }[dialect]
    auth = "x-api-key" if dialect == "anthropic" else "bearer"
    access = AccessPolicy(provider="private-dialect", base_url=declared_base,
                          auth_modes=(auth,), auth_scheme=(auth,))
    register_provider(getattr(ProviderDefinition, dialect)(access, compat=compat))
    lm = dspy.LM("private-dialect/private-model", engine=engine, api_key="lm-key", api_base=base,
                 cache=False, num_retries=0)
    try:
        request = build_request(lm, "capital of France?", {"max_tokens": 37, "temperature": 0.3})
        response = await lm.acall(request) if asynchronous else lm(request)
        assert response.text == "Paris"
        sent = seen[-1]
        assert sent["path"] == {"chat": "/v1/chat/completions", "responses": "/v1/responses",
                                "anthropic": "/v1/messages"}[dialect]
        assert sent["headers"]["x-api-key"] == "lm-key" if dialect == "anthropic" else sent["auth"] == "Bearer lm-key"
        assert sent["body"]["model"] == "private-model"
        assert sent["body"]["temperature"] == 0.3
        token_key = "max_output_tokens" if dialect == "responses" else "max_tokens"
        assert sent["body"][token_key] == 37
    finally:
        await lm.aclose() if asynchronous else lm.close()


def test_auto_cache_separates_registered_api_families(server):
    base, seen = server
    chat = _definition(base)
    register_provider(chat)
    original = dspy.LM("private-fireworks/model", api_key="fake")
    assert original("same prompt") == ["Paris"]
    register_provider(ProviderDefinition.responses(chat.access, compat=OpenAIResponsesCompat()), replace=True)
    fresh = dspy.LM("private-fireworks/model", api_key="fake")
    try:
        assert fresh("same prompt") == ["Paris"]
        assert original("same prompt") == ["Paris"]
        assert [request["path"] for request in seen] == ["/v1/chat/completions", "/v1/responses"]
    finally:
        original.close()
        fresh.close()


@pytest.mark.parametrize("prefix", ["private-fireworks", "private_fireworks_ai", "private-fireworks-ai"])
def test_registered_provider_routes_natively_with_the_lm_key(server, prefix):
    base, seen = server
    register_provider(_definition(base))
    lm = dspy.LM(f"{prefix}/{MODEL}", api_key="lm-key", cache=False, num_retries=0)
    selection = select_backend(lm)
    assert selection.resolution.provider == "private-fireworks" and selection.resolution.declared
    assert lm("capital of France?") == ["Paris"]
    assert seen[-1]["auth"] == "Bearer lm-key"
    assert seen[-1]["path"] == "/v1/chat/completions"
    assert seen[-1]["body"]["model"] == MODEL
    lm.close()


def test_env_key_and_client_settings_are_honored(server, monkeypatch):
    base, seen = server
    register_provider(_definition(base))
    monkeypatch.setenv("PRIVATE_FIREWORKS_API_KEY", "env-key")
    lm = dspy.LM(f"private-fireworks/{MODEL}", cache=False, num_retries=0, max_tokens=9, timeout=5)
    assert select_backend(lm).resolution.declared
    assert lm("hi") == ["Paris"]
    assert seen[-1]["auth"] == "Bearer env-key"
    assert seen[-1]["body"]["max_tokens"] == 9  # the declared compat's spelling
    lm.close()
    moved = dspy.LM(f"private-fireworks/{MODEL}", api_base="http://127.0.0.1:9/v1", cache=False, num_retries=0)
    with pytest.raises(dspy.LMError):
        moved("hi")  # api_base moves the call; a closed port fails, never a silent success elsewhere
    monkeypatch.delenv("PRIVATE_FIREWORKS_API_KEY")
    with pytest.raises(dspy.LMError, match="PRIVATE_FIREWORKS_API_KEY"):
        dspy.LM(f"private-fireworks/{MODEL}", cache=False, num_retries=0)("hi")


def test_a_declaration_beats_the_ambient_gateway_variable(server, monkeypatch):
    # A declaration states its address itself; ambient gateways cannot replace it.
    base, seen = server
    register_provider(_definition(base))
    monkeypatch.setenv("PRIVATE_FIREWORKS_API_BASE", "http://127.0.0.1:9/v1")
    lm = dspy.LM(f"private-fireworks/{MODEL}", api_key="k", cache=False, num_retries=0)
    assert select_backend(lm).resolution.declared
    assert lm("hi") == ["Paris"] and seen[-1]["path"] == "/v1/chat/completions"
    lm.close()


@pytest.mark.asyncio
async def test_async_path(server):
    base, seen = server
    register_provider(_definition(base))
    lm = dspy.LM(f"private-fireworks/{MODEL}", api_key="lm-key", cache=False, num_retries=0)
    assert await lm.acall("hi") == ["Paris"]
    assert seen[-1]["auth"] == "Bearer lm-key"
    await lm.aclose()


def test_unregistered_prefix_is_not_native():
    lm = dspy.LM(f"private-fireworks/{MODEL}", engine="lm15", api_key="k", cache=False)
    with pytest.raises(dspy.LMConfigurationError):
        lm("hi")


# ─── native routing keeps the declared connection ─────────────────────


@pytest.mark.parametrize("engine", ["auto", "lm15", "litellm"])
@pytest.mark.parametrize("prefix", ["private-fireworks", "private_fireworks_ai"])
def test_declared_headers_and_credentials_reach_declared_endpoint(server, prefix, engine):
    if engine != "lm15":
        pytest.importorskip("litellm")
    base, seen = server
    register_provider(_definition(base, headers=(("X-Gateway", "tenant-1"),)))
    options = {"extra_headers": {"X-Call": "compatibility"}} if engine == "auto" else {}
    lm = dspy.LM(f"{prefix}/{MODEL}", engine=engine, api_key="private-key", cache=False, num_retries=0, **options)
    selection = select_backend(lm)
    assert selection.resolution.declared
    assert lm("hi") == ["Paris"]
    sent = seen[-1]
    assert sent["body"]["model"] == MODEL
    assert sent["auth"] == "Bearer private-key"
    assert sent["headers"]["X-Gateway"] == "tenant-1"
    assert lm.history[-1]["model"] == f"{prefix}/{MODEL}"  # the LM's string, not the wire one
    lm.close()


def test_declared_key_never_uses_an_ambient_openai_key(server, monkeypatch):
    base, seen = server
    register_provider(_definition(base))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-must-not-leak")
    lm = dspy.LM(f"private-fireworks/{MODEL}", cache=False, num_retries=0)
    with pytest.raises(dspy.LMError, match="PRIVATE_FIREWORKS_API_KEY") as info:
        lm("hi")
    assert not seen and "sk-openai" not in str(info.value)
    monkeypatch.setenv("PRIVATE_FIREWORKS_API_KEY", "env-key")
    assert "Paris" in lm("hi")[0]
    assert seen[-1]["auth"] == "Bearer env-key"
    lm.close()


def test_native_resolves_a_callable_credential_per_call(server):
    base, seen = server
    register_provider(_definition(base))
    tokens = iter(["token-1", "token-2"])
    lm = dspy.LM(f"private-fireworks/{MODEL}", api_key=lambda: next(tokens), cache=False, num_retries=0)
    lm("hi")
    lm("hi again")
    assert [call["auth"] for call in seen[-2:]] == ["Bearer token-1", "Bearer token-2"]
    lm.close()


@pytest.mark.asyncio
async def test_native_uses_the_declared_provider_for_pricing(server):
    base, _ = server
    register_provider(_definition(base), metadata_namespaces=("fireworks_ai",))
    lm = dspy.LM(f"private-fireworks/{MODEL}", api_key="k", cache=False, num_retries=0)
    lm("hi")  # legacy body path
    lm(dspy.lm15.Request(model=lm.model, messages=(dspy.lm15.Message.user("hi"),)))  # canonical path
    await lm.acall("hi")  # async legacy path
    costs = [entry["cost"] for entry in lm.history[-3:]]
    assert all(cost is not None and cost > 0 for cost in costs) and len(set(costs)) == 1
    for entry in lm.history[-3:]:
        assert entry["cost_details"]["provider"] == "private-fireworks"
        assert entry["cost_details"]["metadata"]["namespaces"] == ["fireworks_ai"]
    # A colliding name on a gateway with no namespace is unknown, not OpenAI's price.
    register_provider(_definition(base, provider="gw", aliases=()))
    plain = dspy.LM("gw/gpt-4o", api_key="k", cache=False, num_retries=0)
    plain("hi")
    assert plain.history[-1]["cost"] is None
    assert "names no metadata namespace" in plain.history[-1]["cost_details"]["reason"]
    await lm.aclose()
    plain.close()


def test_reasoning_overrides_match_the_routed_model_not_the_provider_prefix():
    from dspy.clients.requests import build_request

    definition = _definition(
        "https://api.fireworks.test/v1",
        thinking_format="none",
        model_overrides=(("reasoner", {"thinking_format": "reasoning_effort"}),),
        aliases=("reasoner-gateway",),
    )
    register_provider(definition, supports=ModelSupport(reasoning=True))
    lm = dspy.LM("private-fireworks/reasoner")
    assert lm.supports_reasoning
    request = build_request(lm, "hi", {"reasoning_effort": "low"})
    assert request.model == lm.model
    assert request.config.reasoning.effort == "low"

    plain = dspy.LM("reasoner-gateway/plain")
    assert not plain.supports_reasoning
    with pytest.raises(dspy.LMUnsupportedFeatureError):
        build_request(plain, "hi", {"reasoning_effort": "low"})


@pytest.mark.parametrize("reasoning", [
    {"reasoning_effort": "low"}, {"reasoning": {"effort": "low"}}, {"reasoning": {"enabled": False}},
])
def test_a_declared_refusal_is_final_under_auto(server, reasoning):
    from dspy.clients.requests import build_request

    # thinking_format="none" says the wire has no reasoning field. A
    # reasoning dial on it is a refusal (lm15 MAP-7), including under auto.
    # A setting lm15 adapts and records, e.g. json_schema="reject", is not
    # a refusal and stays on the declared native route.
    base, seen = server
    register_provider(_definition(base, thinking_format="none", json_schema="reject"))
    lm = dspy.LM(f"private-fireworks/{MODEL}", api_key="k", cache=False, num_retries=0)
    with pytest.raises(dspy.LMUnsupportedFeatureError):
        build_request(lm, "hi", reasoning)
    with pytest.raises(dspy.LMUnsupportedFeatureError):
        lm("hi", **reasoning)
    assert not seen
    assert lm("hi", response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}}) == ["Paris"]
    assert "response_format" not in seen[-1]["body"]  # adapted and recorded, natively
    lm.close()


def test_engine_lm15_refuses_client_settings_it_cannot_carry(server):
    base, _ = server
    register_provider(_definition(base))
    with pytest.raises(dspy.lm15.UnsupportedFeatureError, match="cannot carry these client settings"):
        select_backend(dspy.LM(f"private-fireworks/{MODEL}", engine="lm15", api_key="k", extra_headers={"X": "1"}))


# ─── aliases grant a spelling, nothing else ───────────────────────────


def test_an_alias_grants_no_metadata(server):
    base, _ = server
    register_provider(_definition(base))  # alias private-fireworks-ai, no namespaces
    lm = dspy.LM(f"private-fireworks/{MODEL}", api_key="k", cache=False, num_retries=0)
    assert not (lm.supports_function_calling or lm.supports_reasoning or lm.supports_response_schema)
    lm("hi")
    assert lm.history[-1]["cost"] is None
    assert "names no metadata namespace" in lm.history[-1]["cost_details"]["reason"]
    lm.close()


def test_metadata_namespaces_are_an_explicit_opt_in(server):
    base, _ = server
    register_provider(_definition(base), metadata_namespaces=("fireworks_ai",))
    lm = dspy.LM(f"private-fireworks/{MODEL}", api_key="k", cache=False, num_retries=0)
    assert lm.supports_function_calling and lm.supports_reasoning and lm.supports_response_schema
    assert {"reasoning_effort", "max_tokens", "response_format", "tools"} <= lm.supported_params
    lm("hi")
    entry = lm.history[-1]
    assert entry["cost"] is not None and entry["cost_details"]["kind"] == "estimate"
    assert entry["cost_details"]["provider"] == "private-fireworks"
    assert entry["cost_details"]["metadata"]["namespaces"] == ["fireworks_ai"]
    lm.close()


def test_stated_support_fills_what_no_snapshot_says(server):
    base, _ = server
    register_provider(
        _definition(base), supports=ModelSupport(function_calling=True),
        models={"private-v1": ModelSupport(response_schema=True, function_calling=False)},
    )
    default = dspy.LM("private-fireworks/private-v2", api_key="k")
    assert default.supports_function_calling and not default.supports_response_schema and not default.supports_reasoning
    assert "tools" in default.supported_params
    specific = dspy.LM("private-fireworks/private-v1", api_key="k")
    assert not specific.supports_function_calling and specific.supports_response_schema
    assert "response_format" in specific.supported_params and "tools" not in specific.supported_params
    # A statement never prices anything.
    specific = dspy.LM("private-fireworks/private-v1", api_key="k", cache=False, num_retries=0)
    specific("hi")
    assert specific.history[-1]["cost"] is None
    specific.close()


def test_a_snapshot_entry_is_more_specific_than_a_statement(server):
    base, _ = server
    # The snapshot says this Fireworks model supports tools; the statement
    # says the provider does not. The per-model fact wins.
    register_provider(_definition(base), metadata_namespaces=("fireworks_ai",),
                      supports=ModelSupport(function_calling=False))
    assert dspy.LM(f"private-fireworks/{MODEL}", api_key="k").supports_function_calling
    assert not dspy.LM("private-fireworks/private-v9", api_key="k").supports_function_calling


@pytest.mark.parametrize("json_schema", ["reject", "none"])
def test_compat_object_shapes_capabilities(server, json_schema):
    base, seen = server
    register_provider(_definition(base, json_schema=json_schema, thinking_format="none"),
                      supports=ModelSupport(function_calling=True, reasoning=True, response_schema=True))
    lm = dspy.LM("private-fireworks/private-v9", engine="lm15", api_key="k", cache=False)
    assert lm.supports_function_calling
    assert not lm.supports_response_schema and not lm.supports_reasoning  # the wire cannot carry them
    assert "reasoning_effort" not in lm.supported_params
    assert ("response_format" in lm.supported_params) == (json_schema == "reject")
    try:
        assert lm("hi", response_format={"type": "json_object"}) == ["Paris"]
        assert ("response_format" in seen[-1]["body"]) == (json_schema == "reject")
        if json_schema == "none":
            assert any(a.field == "config.response_format" and a.action == "dropped"
                       for a in lm.history[-1]["response"].adaptations)
    finally:
        lm.close()


# ─── state ────────────────────────────────────────────────────────────


def test_state_is_the_model_string(server):
    base, _ = server
    register_provider(_definition(base))
    state = dspy.LM(f"private-fireworks/{MODEL}", api_key="k").dump_state()
    json.dumps(state)
    assert "engine" not in state and "api_key" not in state and "_providers" not in state
    loaded = dspy.LM.load_state(state)
    assert loaded.model == f"private-fireworks/{MODEL}" and select_backend(loaded).resolution.declared


def test_pickled_lm_keeps_its_binding(server):
    import pickle

    base, _ = server
    register_provider(_definition(base))
    lm = dspy.LM(f"private-fireworks/{MODEL}", api_key="k", cache=False)
    unregister_provider("private-fireworks")
    restored = pickle.loads(pickle.dumps(lm))
    assert select_backend(restored).resolution.declared and restored._providers == lm._providers
