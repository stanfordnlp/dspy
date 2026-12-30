"""Offline configuration-based backend selection, shared by planning and execution.

This decides which backend owns a model/client configuration. Native request
conversion still checks the actual message and generation-option representation
before execution. No provider client is constructed and no credential is invoked.
"""

import os
from dataclasses import dataclass, field

from dspy._vendor.lm15.registry import lookup
from dspy.clients.engines.lm15_engine import LM15Engine, timeouts_for
from dspy.lm15 import RouterConfig, UnknownModelError, UnsupportedFeatureError, _binding_for, _definitions


@dataclass(frozen=True)
class NativeDialectSpec:
    """Routing contract for a native-only lm15 dialect with no LiteLLM fallback."""

    family: str
    allowed_extensions: frozenset[str] = frozenset()
    provider_data_keys: tuple[str, ...] = ()


# Native-only dialects whose LM15 route uses typed-field extensions and has no
# LiteLLM or chat fallback. Adding another native extraction dialect is one row here.
NATIVE_ONLY_DIALECTS: dict[str, NativeDialectSpec] = {
    "openrouter-extractions": NativeDialectSpec(
        family="extractions",
        allowed_extensions=frozenset({"fields", "reference_date", "provider", "session_id", "trace"}),
        provider_data_keys=("openrouter-extractions", "extractions"),
    ),
}
EXTRACTION_EXTENSIONS: frozenset[str] = frozenset().union(
    *(spec.allowed_extensions for spec in NATIVE_ONLY_DIALECTS.values() if spec.family == "extractions")
)
_EXTRACTION_DATA_KEYS: tuple[str, ...] = tuple(
    dict.fromkeys(
        key
        for spec in NATIVE_ONLY_DIALECTS.values()
        if spec.family == "extractions"
        for key in spec.provider_data_keys
    )
)


def provider_definition(provider_id: str, bindings=()):
    """Look up a provider definition from declared bindings first, then built-in lm15."""
    binding = _binding_for(bindings, provider_id) if bindings else None
    return binding.definition if binding is not None else lookup(provider_id)


def dialect_spec_for(provider_id: str, bindings=()) -> NativeDialectSpec | None:
    """Return the native-only dialect descriptor for ``provider_id``, or ``None``."""
    definition = provider_definition(provider_id, bindings)
    if definition is not None:
        return NATIVE_ONLY_DIALECTS.get(definition.dialect)
    return NATIVE_ONLY_DIALECTS.get(provider_id.replace("_", "-"))


def is_extraction_provider(provider_id: str, bindings=()) -> bool:
    """Whether ``provider_id`` resolves to a native extraction dialect."""
    spec = dialect_spec_for(provider_id, bindings)
    return spec is not None and spec.family == "extractions"


def extraction_envelope(response) -> tuple[dict, str] | None:
    """Return ``(payload, key)`` for a native extraction response's ``provider_data``."""
    provider_data = getattr(response, "provider_data", None)
    if not isinstance(provider_data, dict):
        return None
    for key in _EXTRACTION_DATA_KEYS:
        payload = provider_data.get(key)
        if isinstance(payload, dict):
            return payload, key
    return None


CLIENT_KEYS = {"api_key", "api_base", "base_url", "headers", "extra_headers", "timeout", "api_version",
               "azure_ad_token_provider", "organization", "project", "extra_query", "custom_llm_provider"}
# timeout: since lm15 1.0.0rc2 the native engine takes it as RouterConfig
# timeouts (a number of seconds, or an httpx.Timeout); before, its presence
# sent the call to LiteLLM.
NATIVE_CLIENT_KEYS = {"api_key", "api_base", "base_url", "timeout"}


@dataclass(frozen=True)
class BackendSelection:
    native: bool
    resolution: object = None
    clients: dict = field(default_factory=dict, repr=False)
    model_type: str = "chat"


def resolve(lm):
    """Reuse only the offline route. Client settings and request options can change on every call."""
    model, model_type, bindings = lm.model, lm.model_type, getattr(lm, "_providers", ())
    # A copy may change the model or protocol. Catalog str subclasses can even
    # name different providers for the same string, so resolve those each time.
    key = model, model_type, bindings
    cached = getattr(lm, "_offline_route", None)
    if type(model) is str and cached is not None and cached[0] == key:
        return cached[1]
    config = RouterConfig(env={}, providers=_definitions(bindings))
    route = LM15Engine(config, model_type=model_type).resolve(model)
    if type(model) is str:
        lm._offline_route = key, route
    return route


def compatibility_model(lm, selection):
    """Keep known compatibility spellings; normalize native OpenAI/Azure ids."""
    route = selection.resolution
    if lm.model_type == "auto" and route is not None and not route.declared:
        if route.provider in {"openai", "openai-chat", "azure", "azure-chat"}:
            return f"{route.provider.removesuffix('-chat')}/{route.model}"
        if selection.model_type == "responses":
            raise UnsupportedFeatureError(
                f"{lm.model!r} has no LiteLLM mapping for its native Responses route. "
                "Use native client settings or register the endpoint with its dialect and credentials."
            )
    return lm.model


def select_backend(lm, options=None, request=None):
    """Select using LM defaults plus call overrides, without inference I/O.

    A built Request may carry provider options lm15 has no verdict for in
    `Config.extensions`; only the LiteLLM compatibility engine can send them.
    """
    spec = lm.engine
    if not isinstance(spec, str):
        raise TypeError("Custom engines supply their own capability contract")
    model_prefix = lm.model.split("/", 1)[0].split(":", 1)[0].replace("_", "-")
    prefix_spec = NATIVE_ONLY_DIALECTS.get(model_prefix)
    if prefix_spec is not None and (spec == "litellm" or lm.model_type not in {"auto", "chat"}):
        raise UnsupportedFeatureError(
            f"Native provider {model_prefix!r} has no LiteLLM or {lm.model_type!r} fallback; "
            "use engine='auto' or 'lm15' and model_type='auto'."
        )
    clients = {key: val for key, val in lm.kwargs.items() if key in CLIENT_KEYS}
    clients.update({key: val for key, val in (options or {}).items() if key in CLIENT_KEYS})
    native = spec != "litellm" and lm.model_type != "text"
    resolution = None
    bindings = getattr(lm, "_providers", ())
    # A declared provider is resolved even under engine="litellm": its
    # LiteLLM route is built from the declaration (address, credential), not
    # from a model-string prefix LiteLLM may read as another service.
    if native or lm.model_type == "auto" or (bindings and lm.model_type != "text"):
        try:
            resolution = resolve(lm)
        except (UnknownModelError, UnsupportedFeatureError):
            if spec == "lm15":
                raise
            native = False
    model_type = lm.model_type
    if model_type == "auto":
        # Family selection is independent of backend selection: compatibility
        # must not send a Responses route to Chat Completions on fallback.
        definition = provider_definition(resolution.provider, bindings) if resolution is not None else None
        model_type = "responses" if definition is not None and definition.dialect == "openai-responses" else "chat"
    if native and request is not None:
        from dspy.clients.requests import passthrough_keys

        extra = passthrough_keys(request)
        if resolution.provider == "typesafe":
            # System One natively accepts structured instructions and criteria.
            extra -= {"questions"}
        resolved_spec = dialect_spec_for(resolution.provider, bindings) if resolution is not None else None
        if resolved_spec is not None:
            extra -= resolved_spec.allowed_extensions
        if resolution.provider == "openrouter":
            # Preserve the native cross-model fallback policy.
            extra -= {"models", "route"}
        if resolution.adapter == "AnthropicLM":
            # Messages owns the provider-shaped thinking object, including
            # budget and disable controls carried unchanged by the builder.
            extra -= {"thinking"}
        if extra:
            if spec == "lm15":
                raise UnsupportedFeatureError(
                    f"The native lm15 engine has no mapping for these provider options: {sorted(extra)}. "
                    "Use engine='auto' or 'litellm' to send them through LiteLLM."
                )
            native = False
    if native and resolution is not None:
        try:
            # Gateways supported natively must not require the optional SDK.
            # Explicit configuration wins over environment defaults.
            if not resolution.declared and not (clients.get("api_base") or clients.get("base_url")):
                prefix = (lm.model.split("/", 1)[0].split(":", 1)[0]
                          if "/" in lm.model or ":" in lm.model else resolution.provider.removesuffix("-chat")).upper()
                url = os.getenv(f"{prefix}_API_BASE") or os.getenv(f"{prefix}_BASE_URL")
                if url:
                    clients["base_url"] = url
            if resolution.provider == "xai" and "api_key" not in clients and os.getenv("XAI_API_KEY"):
                clients["api_key"] = os.environ["XAI_API_KEY"]
            if any(key not in NATIVE_CLIENT_KEYS and value is not None for key, value in clients.items()):
                native = False
            else:
                clients = {key: value for key, value in clients.items() if key in NATIVE_CLIENT_KEYS}
            # A timeout the native engine cannot honor as written (a disabled
            # httpx component) is a client setting LiteLLM carries; a malformed
            # one stays a local TypeError/ValueError on every engine.
            if native and "timeout" in clients:
                timeouts_for(clients["timeout"])
        except (UnknownModelError, UnsupportedFeatureError):
            if spec == "lm15":
                raise
            native = False
    if spec == "litellm" and lm.model_type != "auto" and resolution is not None and not resolution.declared:
        resolution = None  # as before: the compatibility engine reads the model string itself
    native_only = prefix_spec is not None or (
        resolution is not None and dialect_spec_for(resolution.provider, bindings) is not None
    )
    if native_only and not native:
        raise UnsupportedFeatureError(
            "This provider requires the native lm15 engine and native client settings; "
            "it has no LiteLLM or chat fallback."
        )
    if spec == "lm15" and not native:
        unsupported = sorted(key for key, value in clients.items() if key not in NATIVE_CLIENT_KEYS and value is not None)
        raise UnsupportedFeatureError(
            f"The native LM cannot carry these client settings: {unsupported}, or model_type={lm.model_type!r}. "
            "Use engine='auto' with dspy[litellm], or configure a custom engine."
        )
    return BackendSelection(native, resolution, clients, model_type)
