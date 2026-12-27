"""Adapter-facing capability hints for native and custom execution engines.

The catalog describes models; lm15's policies describe the selected API.
A serializer's ability to send a field alone is not evidence a model honours it.
Public booleans preserve BaseLM's existing unknown-as-false convention.
"""

import asyncio
import inspect
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps

from dspy.clients.backend_selection import compatibility_model, select_backend
from dspy.clients.engines.litellm_errors import litellm_errors
from dspy.clients.errors import error_boundary
from dspy.clients.model_metadata import model_info
from dspy.lm15 import UnsupportedFeatureError


@dataclass(frozen=True)
class Capabilities:
    function_calling: bool = False
    reasoning: bool = False
    response_schema: bool = False
    params: frozenset[str] = field(default_factory=frozenset)
    # lm15 part types (e.g. "image") the selected API carries inside a tool result.
    tool_result_media: frozenset[str] = field(default_factory=frozenset)


@dataclass(repr=False)
class _PlanningScope:
    lm: object
    options: dict
    value: Capabilities | None = None


_planning = ContextVar("dspy_lm_capability_planning", default=None)


@contextmanager
def planning_scope(lm, options):
    current = _planning.get()
    if current is not None and current.lm is lm and current.options is options:
        yield
        return
    token = _planning.set(_PlanningScope(lm, options))
    try:
        yield
    finally:
        _planning.reset(token)


def with_capability_planning(fn):
    """Scope adapter capability reads to this call's client settings.

    Do not copy or mutate the LM: callbacks and custom hooks retain its identity.
    Nested JSON/base-adapter calls reuse the same task-local planning scope.
    """
    if inspect.iscoroutinefunction(fn):
        @wraps(fn)
        async def async_wrapper(self, lm, lm_kwargs, *args, **kwargs):
            with planning_scope(lm, lm_kwargs):
                await prepare_async(lm)
                return await fn(self, lm, lm_kwargs, *args, **kwargs)
        return async_wrapper

    @wraps(fn)
    def wrapper(self, lm, lm_kwargs, *args, **kwargs):
        with planning_scope(lm, lm_kwargs):
            return fn(self, lm, lm_kwargs, *args, **kwargs)
    return wrapper


async def prepare_async(lm):
    """Resolve built-in capability hints off-loop, including LiteLLM lookup.

    Native calls still never import LiteLLM. Custom engines declare their own
    capabilities and are not moved to worker threads.
    """
    scope = _planning.get()
    if scope is not None and scope.lm is lm and scope.value is not None:
        return
    if isinstance(getattr(lm, "_engine_spec", None), str):
        await asyncio.to_thread(capabilities, lm)


def capabilities(lm):
    with error_boundary(lm.model, unexpected=True):
        scope = _planning.get()
        if scope is not None and scope.lm is lm:
            if scope.value is None:
                scope.value = _capabilities(lm, scope.options)
            return scope.value
        return _capabilities(lm)


def tool_result_media(lm, options, request) -> set[str]:
    """The media types the backend that runs ``request`` carries inside a tool result.

    ``lm.supported_tool_result_media`` describes the selected route. With ``engine="auto"``, a built request
    can still move to the LiteLLM compatibility engine, whose Chat writer carries none: for provider options
    lm15 cannot map, or when native planning refuses it (mirroring ``execution._select_engine``).
    """
    carried = set(getattr(lm, "supported_tool_result_media", ()) or ())
    spec = getattr(lm, "_engine_spec", None)
    if not carried or not isinstance(spec, str):
        return carried
    if not select_backend(lm, options, request).native:
        return set()
    if spec == "auto" and request.config.cache is None:
        from dspy.clients.engines.lm15_engine import LM15Engine
        from dspy.lm15 import RouterConfig, _definitions

        engine = LM15Engine(RouterConfig(env={}, providers=_definitions(getattr(lm, "_providers", ()))),
                            model_type=lm.model_type)
        try:
            engine.plan(request)
        except UnsupportedFeatureError:
            return set()
        finally:
            engine.close()
    return carried


@dataclass(frozen=True)
class AssistantReplayPolicy:
    provider: str | None = None
    thinking: str = "all"
    allow_encrypted_openai: bool = True


def assistant_replay_policy(lm, options, request) -> AssistantReplayPolicy:
    """How the backend running ``request`` accepts assistant thinking and continuation state."""
    ext_thinking = (request.config.extensions or {}).get("thinking")
    reasoning_disabled = (
        (request.config.reasoning is not None and request.config.reasoning.is_off)
        or (isinstance(ext_thinking, dict) and ext_thinking.get("type") == "disabled")
    )
    reasoning_active = bool(getattr(lm, "supports_reasoning", False)) and not reasoning_disabled
    spec = getattr(lm, "_engine_spec", None)
    if not isinstance(spec, str):
        return AssistantReplayPolicy(provider=None, thinking="all" if reasoning_active else "omit")

    from dspy.lm15 import UnknownModelError

    try:
        selection = select_backend(lm, options, request)
    except (UnknownModelError, UnsupportedFeatureError):
        return AssistantReplayPolicy(provider="", thinking="omit")

    native = selection.native and selection.resolution is not None
    if native and spec == "auto" and request.config.cache is None:
        from dspy.clients.engines.lm15_engine import LM15Engine
        from dspy.lm15 import RouterConfig, _definitions

        engine = LM15Engine(RouterConfig(env={}, providers=_definitions(getattr(lm, "_providers", ()))),
                            model_type=lm.model_type)
        try:
            engine.plan(request)
        except UnsupportedFeatureError:
            native = False
        finally:
            engine.close()

    if not native:
        if selection.model_type == "responses":
            return AssistantReplayPolicy(
                provider="openai",
                thinking="openai_reasoning_item" if reasoning_active else "omit",
            )
        return AssistantReplayPolicy(provider="", thinking="omit")

    from dspy._vendor.lm15.compat import (
        AnthropicCompat,
        OpenAIChatCompat,
        OpenAIResponsesCompat,
        resolve_anthropic_compat,
        resolve_openai_chat_compat,
        resolve_openai_responses_compat,
    )
    from dspy._vendor.lm15.registry import lookup
    from dspy.lm15 import _binding_for

    route = selection.resolution
    binding = _binding_for(getattr(lm, "_providers", ()), route.provider) if route.declared else None
    definition = binding.definition if binding is not None else lookup(route.provider)
    if definition is None:
        return AssistantReplayPolicy(provider="", thinking="omit")

    if definition.dialect == "openai-responses":
        compat = (
            resolve_openai_responses_compat(definition.compat)
            if isinstance(definition.compat, OpenAIResponsesCompat)
            else resolve_openai_responses_compat(OpenAIResponsesCompat.preset(definition.compat or "openai"))
        )
        if compat.reasoning_format != "responses_reasoning":
            return AssistantReplayPolicy(provider="", thinking="omit")
        return AssistantReplayPolicy(
            provider="openai",
            thinking="openai_reasoning_item" if reasoning_active else "omit",
            allow_encrypted_openai=route.provider in {"openai", "openai-codex", "azure"},
        )

    if definition.dialect == "anthropic":
        if not reasoning_active:
            return AssistantReplayPolicy(provider="", thinking="omit")
        compat = (
            resolve_anthropic_compat(definition.compat)
            if isinstance(definition.compat, AnthropicCompat)
            else resolve_anthropic_compat(AnthropicCompat.preset(definition.compat or "anthropic"))
        )
        if compat.thinking_replay == "unsigned":
            return AssistantReplayPolicy(provider="", thinking="unsigned_anthropic")
        return AssistantReplayPolicy(
            provider="anthropic" if compat.thinking_format == "anthropic" else "",
            thinking="signed_anthropic",
        )

    if definition.dialect == "gemini":
        return AssistantReplayPolicy(
            provider="gemini",
            thinking="gemini_thought" if getattr(lm, "supports_reasoning", False) else "omit",
        )

    if definition.dialect == "openai-chat":
        partial = (
            definition.compat
            if isinstance(definition.compat, OpenAIChatCompat)
            else OpenAIChatCompat.preset(definition.compat or ("xai" if route.provider == "xai" else "openai"))
        )
        compat = resolve_openai_chat_compat(partial.for_model(route.model))
        if not reasoning_active or compat.thinking_replay != "native":
            return AssistantReplayPolicy(provider="", thinking="omit")
        thinking = "include_empty_chat" if compat.assistant_reasoning_content == "include_empty" else "native_chat"
        return AssistantReplayPolicy(provider="", thinking=thinking)

    return AssistantReplayPolicy(provider="", thinking="omit")


def _litellm_capabilities(lm, selection):
    from dspy.clients._litellm import get_litellm

    litellm = get_litellm(feature="dspy.LM")
    model = compatibility_model(lm, selection)
    provider = selection.clients.get("custom_llm_provider")
    kwargs = {"custom_llm_provider": provider} if provider is not None else {}
    provider = provider or (model.split("/", 1)[0] if model != lm.model else lm._provider_name)
    with litellm_errors(model=lm.model, provider=provider):
        params = litellm.get_supported_openai_params(model=model, custom_llm_provider=provider)
        return Capabilities(
            bool(litellm.supports_function_calling(model=model, **kwargs)),
            bool(litellm.supports_reasoning(model, **kwargs)),
            bool(litellm.supports_response_schema(model=model, custom_llm_provider=provider)),
            frozenset(params or ()),
        )


def _capabilities(lm, options=None):
    spec = lm._capability_engine
    if not isinstance(spec, str):
        # A custom engine can declare the same hints as BaseLM. Missing
        # declarations remain false; do not consult an unrelated model catalog.
        return Capabilities(
            bool(getattr(spec, "supports_function_calling", False)),
            bool(getattr(spec, "supports_reasoning", False)),
            bool(getattr(spec, "supports_response_schema", False)),
            frozenset(getattr(spec, "supported_params", ()) or ()),
            frozenset(getattr(spec, "supported_tool_result_media", ()) or ()),
        )
    selection = select_backend(lm, options)
    route = selection.resolution
    if not selection.native and not (route is not None and route.declared):
        return _litellm_capabilities(lm, selection)
    # Only the offline route and the process-wide metadata snapshot determine
    # these hints. Always check client overrides and fallback above first.
    cached = getattr(lm, "_native_hints", None)
    if cached is not None and cached[0] is route:
        return cached[1]

    # A declared provider is described by its declaration on either route:
    # the LiteLLM fallback reaches the same server through the generic door.
    from dspy._vendor.lm15.compat import (
        AnthropicCompat,
        OpenAIChatCompat,
        OpenAIResponsesCompat,
        resolve_anthropic_compat,
        resolve_openai_chat_compat,
        resolve_openai_responses_compat,
    )
    from dspy._vendor.lm15.providers.common import _TOOL_RESULT_MEDIA_ADMITS
    from dspy._vendor.lm15.providers.gemini import gemini_level_class
    from dspy._vendor.lm15.registry import lookup
    from dspy.lm15 import _binding_for

    binding = _binding_for(getattr(lm, "_providers", ()), route.provider) if route.declared else None
    if binding is not None:
        definition = binding.definition
        # Only the namespaces the registration named may describe this model.
        info = model_info(route.provider, route.model, namespaces=binding.metadata_namespaces)
        stated = binding.support_for(route.model)
    else:
        definition = lookup(route.provider)
        if definition is None:
            raise UnsupportedFeatureError(f"{route.provider!r} is not a provider DSPy knows the capabilities of")
        info = model_info(route.provider, route.model)
        stated = None

    def supported(key, statement):
        # A snapshot entry is the more specific fact; the registration's own
        # statement fills what the snapshot does not say; unknown is False.
        value = info.get(key)
        if value is None and statement is not None:
            value = statement
        return value is True

    tools = supported("supports_function_calling", stated.function_calling if stated else None)
    reasoning = supported("supports_reasoning", stated.reasoning if stated else None)
    schema = supported("supports_response_schema", stated.response_schema if stated else None)
    params = {"temperature", "max_tokens", "top_p", "stream"}
    # These describe lm15's canonical mappings. Engine-specific refusal still
    # validates the complete request, including combinations and model limits.
    if definition.dialect == "openai-chat":
        if isinstance(definition.compat, OpenAIChatCompat):
            partial = definition.compat  # a declared provider carries its compat object
        else:
            partial = OpenAIChatCompat.preset(definition.compat or ("xai" if route.provider == "xai" else "openai"))
        compat = resolve_openai_chat_compat(partial.for_model(route.model))
        media_policy = compat.tool_result_media
        params.update({"stop", "max_completion_tokens", "logprobs", "top_logprobs", "seed",
                       "presence_penalty", "frequency_penalty", "logit_bias", "user"})
        if schema or tools:
            params.add("response_format")
        if compat.json_schema == "reject":
            schema = False
        if compat.thinking_format == "none":
            reasoning = False
        if route.provider == "xai":
            params.difference_update({"logprobs", "top_logprobs"})
    elif definition.dialect == "anthropic":
        if isinstance(definition.compat, AnthropicCompat):
            compat = resolve_anthropic_compat(definition.compat)
        else:
            compat = resolve_anthropic_compat(AnthropicCompat.preset(definition.compat or "anthropic"))
        media_policy = compat.tool_result_media
        params.update({"stop", "top_k"})
        if schema and compat.structured_output != "reject":
            params.add("response_format")
        else:
            schema = False
        if compat.sampling_params == "reject":
            params.difference_update({"temperature", "top_p", "top_k"})
    elif definition.dialect == "gemini":
        params.update({"stop", "top_k", "logprobs", "top_logprobs", "response_format"})
        # functionResponse parts carry images and documents on the Gemini 3 class; Gemini 2.5 rejects them.
        media_policy = "native" if gemini_level_class(route.model) else "reject"
    else:
        if isinstance(definition.compat, OpenAIResponsesCompat):
            compat = resolve_openai_responses_compat(definition.compat)
        else:
            compat = resolve_openai_responses_compat(OpenAIResponsesCompat.preset(definition.compat or "openai"))
        media_policy = compat.tool_result_media
        params.update({"response_format", "max_completion_tokens", "logprobs", "top_logprobs", "store"})
        if compat.reasoning_format == "none":
            reasoning = False
        if route.provider == "openai-codex":
            params.difference_update({"max_tokens", "max_completion_tokens", "store"})
    if tools:
        params.update({"tools", "tool_choice", "parallel_tool_calls"})
        if definition.dialect == "gemini" or (
            definition.dialect == "anthropic" and compat.parallel_tool_calls == "reject"
        ):
            params.discard("parallel_tool_calls")
    if reasoning:
        params.add("reasoning_effort")
    hints = Capabilities(tools, reasoning, schema, frozenset(params), _TOOL_RESULT_MEDIA_ADMITS[media_policy])
    lm._native_hints = route, hints
    return hints
