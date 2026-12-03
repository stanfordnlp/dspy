"""One execution path for native, compatibility and custom DSPy LMs.

Every call becomes one lm15 Request before anything here runs. This module
owns what engines do not: cache reads and writes, retries, candidate fan-out,
usage accounting, history and the public return shapes.
"""

import asyncio
import os
import time
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Any

from dspy._vendor.lm15.result import StreamAccumulator
from dspy._vendor.lm15.serde import request_to_dict
from dspy.clients._http import finite_seconds
from dspy.clients._native_reuse import (
    _choose_native_history,
    _DestinationFacts,
    _native_replay_available,
    _request_keys,
    _selected_positions_match,
    _selection_key,
    _SelectionKey,
)
from dspy.clients.backend_selection import compatibility_model, select_backend
from dspy.clients.call_context import stream_emitted
from dspy.clients.call_result import CACHE_FORMAT, CallResult, _reported_model, combine, usage_dict
from dspy.clients.engines._source_evidence import (
    _invalidate_source,
    _ReplayConsistencyError,
    _source_evidence_attempt,
    _take_source,
)
from dspy.clients.engines.base import AsyncEngine, AsyncStreamingEngine, Engine, StreamingEngine, validate_request
from dspy.clients.engines.lifecycle import aclosing_stream, closing_stream
from dspy.clients.engines.litellm_engine import AsyncLiteLLMEngine, LiteLLMEngine
from dspy.clients.engines.lm15_engine import AsyncLM15Engine, LM15Engine, timeouts_for
from dspy.clients.engines.stream_guard import achecked_stream, checked_stream
from dspy.clients.engines.streaming import ListenerBridge
from dspy.clients.errors import error_boundary
from dspy.clients.lm15_boundary import snapshot_request
from dspy.clients.requests import CLIENT_KEYS, build_request
from dspy.dsp.utils.settings import settings
from dspy.lm15 import ProviderError, Request, Response, RouterConfig, StreamAssemblyError, UnsupportedFeatureError
from dspy.primitives._native_history import (
    _prepare_history,
    _PreparedHistory,
    _receive_async_request_history,
    _take_request_history,
)
from dspy.primitives.native_record import OriginMetadata, _note_native_origin
from dspy.utils.exceptions import LMConfigurationError, LMUnsupportedFeatureError, is_retryable_lm_error

IGNORED_CACHE_KEYS = ["api_key", "api_base", "base_url"]
_MESSAGES_REMOVED = (
    "lm(messages=[...]) was removed in DSPy 3.5. Build a dspy.lm15.Request with Message objects "
    "(system text goes in Request.system) and call lm(request); it returns an lm15 Response. "
    "See https://dspy.ai/community/normalized-lm-api-migration/#migrating-openai-style-messages."
)


@dataclass(frozen=True, repr=False)
class _ValidatedReplayBinding:
    request: Request
    request_keys: tuple
    destination: _DestinationFacts
    selection_key: _SelectionKey
    selected: frozenset[int]
    cache_identity: tuple


@dataclass
class PreparedCall:
    request: Request
    prompt: str | None
    options: dict
    cache: bool
    rollout_id: Any
    n: int
    asynchronous: bool
    _native_history: _PreparedHistory | None = field(default=None, repr=False, compare=False)

    _replay_binding: _ValidatedReplayBinding | None = field(default=None, repr=False, compare=False)

    def key(self, lm):
        key = {"_fn_identifier": "dspy.clients.lm15.complete.async" if self.asynchronous else "dspy.clients.lm15.complete",
               "request": request_to_dict(self.request),
               "model_type": lm.model_type, "rollout_id": self.rollout_id,
               **{key: value for key, value in {**lm.kwargs, **self.options}.items() if key in CLIENT_KEYS}}
        binding = self._replay_binding
        if binding is not None:
            destination = binding.destination
            key["_native_replay_route"] = (
                "v1", destination.provider, destination.resolved_model, destination.route,
                destination.writer, destination.policy, destination.streaming,
            )
            if lm.model_type == "auto":
                key["route"] = (destination.provider, destination.resolved_model, binding.selection_key.adapter)
        elif lm.model_type == "auto" and isinstance(lm.engine, str):
            with error_boundary(lm.model):
                route = select_backend(lm, self.options, request=self.request).resolution
            if route is not None:
                key["route"] = (route.provider, route.model, route.adapter)
        if self.n != 1:
            key["n"] = self.n
        return key

    def candidates(self):
        if self._replay_binding is not None and self.n != 1:
            raise _ReplayConsistencyError("fan_out")
        for index in range(self.n):
            if index and self.request.config.seed is not None:
                config = replace(self.request.config, seed=self.request.config.seed + index)
                yield replace(self, request=replace(self.request, config=config))
            else:
                yield self


def _check_encodable(value, where):
    """Refuse text no provider can receive before any engine is chosen."""
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            bad = " ".join(f"U+{ord(ch):04X}" for ch in value[exc.start:exc.end])
            raise ValueError(
                f"{where} contains text that is not valid Unicode (lone surrogate {bad}), which no "
                "provider can receive; repair the text first, e.g. text.encode('utf-8', 'replace').decode('utf-8')"
            ) from None
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_encodable(key, where)
            _check_encodable(item, where)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            _check_encodable(item, where)


def _replay_cache_key(lm, call):
    return {k: v for k, v in call.key(lm).items() if k not in IGNORED_CACHE_KEYS}


def _cache_identity(call, key):
    import dspy

    # Use the same canonicalization as the real response cache.
    return (call.cache, dspy.cache.cache_key(key, IGNORED_CACHE_KEYS))


def _finalize_native_history(lm, ordinary):
    sidecar = ordinary._native_history
    if sidecar is None or not _native_replay_available() or ordinary.n != 1:
        return ordinary
    if sidecar.request is not ordinary.request:
        return ordinary
    try:
        mode = settings.send_stream is not None
        baseline_keys = _request_keys(ordinary.request)
        choices = _choose_native_history(lm, ordinary, streaming=mode)
        destination = choices.destination
        if (
            not choices.selected or choices.baseline is not ordinary.request or destination is None
            or destination.streaming is not mode or destination.asynchronous is not ordinary.asynchronous
            or _request_keys(ordinary.request) != baseline_keys or not _selected_positions_match(sidecar, choices)
        ):
            return ordinary
        proposed = choices.request
        keys = choices.preview_keys
        if _request_keys(proposed) != keys:
            return ordinary
        validate_request(proposed)
        _check_encodable(request_to_dict(proposed), "request")
        # Preparation already materialized all ordinary media. Replacing the
        # previewed object would require fresh positional and writer proof.
        if snapshot_request(proposed) is not proposed or _request_keys(proposed) != keys:
            return ordinary
        selected = replace(ordinary, request=proposed, _native_history=None)
        selection = select_backend(lm, selected.options, request=proposed)
        selection_key = _selection_key(lm, proposed, selection, destination)
        if selection_key is None or selection_key != choices.selection_key or (settings.send_stream is not None) is not mode:
            return ordinary
        binding = _ValidatedReplayBinding(proposed, keys, destination, selection_key, choices.selected, ())
        selected = replace(selected, _replay_binding=binding)
        selected = replace(selected, _replay_binding=replace(
            binding, cache_identity=_cache_identity(selected, _replay_cache_key(lm, selected)),
        ))
        _verify_replay_binding(lm, selected, asynchronous=ordinary.asynchronous, streaming=mode)
        return selected
    except Exception:
        # Optional preparation only. The untouched ordinary call still goes
        # through its own validation, routing and error boundary.
        return ordinary


def _verify_replay_binding(lm, call, *, asynchronous, streaming):
    binding = call._replay_binding
    if binding is None:
        return None, None
    if (
        call.request is not binding.request or call.n != 1 or call._native_history is not None
        or asynchronous is not binding.destination.asynchronous or call.asynchronous is not asynchronous
        or streaming is not binding.destination.streaming
    ):
        raise _ReplayConsistencyError("request_or_mode")
    try:
        if _request_keys(call.request) != binding.request_keys:
            raise _ReplayConsistencyError("request_content")
        selection = select_backend(lm, call.options, request=call.request)
        if _selection_key(lm, call.request, selection, binding.destination) != binding.selection_key:
            raise _ReplayConsistencyError("selection")
        key = _replay_cache_key(lm, call)
        if _cache_identity(call, key) != binding.cache_identity:
            raise _ReplayConsistencyError("cache_identity")
        return selection, key
    except _ReplayConsistencyError:
        raise
    except Exception:
        raise _ReplayConsistencyError("verification") from None


def _checked_replay(lm, call, asynchronous):
    return _verify_replay_binding(lm, call, asynchronous=asynchronous, streaming=settings.send_stream is not None)


def prepare(lm, prompt, options, *, cache=None, rollout_id=None, asynchronous=False, _history_handoff=None):
    """Consume the private options dict created by BaseLM's public call."""
    if not isinstance(lm.engine, str):
        from dspy.clients.lm import _refuse_client_settings

        _refuse_client_settings(lm.engine, options, where="LM call")
    if "messages" in options:
        raise TypeError(_MESSAGES_REMOVED)
    if "request" in options:
        if prompt is not None:
            raise TypeError("Pass a Request once, positionally or by keyword")
        prompt = options.pop("request")
    use_cache = (lm.cache if cache is None else cache) and getattr(lm, "_cache_responses", True)
    if rollout_id is None:
        rollout_id = lm.kwargs.get("rollout_id")
    if isinstance(prompt, Request):
        if set(options) & {"n", "num_generations"}:
            raise TypeError("lm(Request) returns one Response; use Predict(n=...) for multiple candidates")
        extra = set(options) - CLIENT_KEYS
        if extra:
            raise TypeError(f"Generation options belong in Request.config: {sorted(extra)}")
        if prompt.model != lm.model:
            raise ValueError("Request.model must match LM.model")
        validate_request(prompt)
        _check_encodable(request_to_dict(prompt), "request")
        association = (
            _receive_async_request_history(_history_handoff, lm, prompt)
            if asynchronous else _take_request_history(lm, prompt)
        )
        snapshot = snapshot_request(prompt)
        ordinary = PreparedCall(
            snapshot, None, options, bool(use_cache), rollout_id, 1, asynchronous,
            _native_history=_prepare_history(snapshot, association),
        )
        return _finalize_native_history(lm, ordinary)
    if not isinstance(prompt, str):
        raise TypeError("An LM call takes a dspy.lm15.Request or a prompt string")
    count = options.pop("n", options.pop("num_generations", None))
    if count is None:
        count = lm.kwargs.get("n") or lm.kwargs.get("num_generations") or 1
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("n must be a positive integer")
    if hasattr(lm, "_warn_zero_temp_rollout"):
        lm._warn_zero_temp_rollout({**lm.kwargs, **options}.get("temperature"), rollout_id)
    _check_encodable(prompt, "prompt")
    request = snapshot_request(build_request(lm, prompt, options))
    return PreparedCall(request, prompt, options, bool(use_cache), rollout_id, count, asynchronous)


_LITELLM_GENERIC_DOOR = {
    "openai-chat": ("openai", "bearer"),
    "openai-responses": ("openai", "bearer"),
    "anthropic": ("anthropic", "x-api-key"),
}


def _declared_fallback(lm, binding, resolution, clients):
    """Keep a declared provider's destination and credential across fallback."""
    from dspy._vendor.lm15.access import select_scheme
    from dspy._vendor.lm15.credentials import AwsCredentials
    from dspy._vendor.lm15.providers.base import resolve_credential_value

    definition = binding.definition
    door, sends = _LITELLM_GENERIC_DOOR.get(definition.dialect, (None, None))
    if door is None or definition.hosted:
        raise LMUnsupportedFeatureError(
            f"{lm.model!r}: the declared provider {definition.id!r} has no LiteLLM route for these client "
            f"settings; use settings the native engine carries (api_key, api_base, timeout)",
            model=lm.model, provider=definition.id,
        )
    options = dict(clients)
    if not (options.get("api_base") or options.get("base_url")):
        options["api_base"] = definition.access.base_url
    key = options.get("api_key")
    if not key:
        key = next((os.environ[name] for name in definition.access.env_keys if os.environ.get(name)), None)
        key = key or definition.placeholder_key
        if not key:
            variables = " or ".join(definition.access.env_keys) or "api_key="
            raise LMConfigurationError(
                f"no credential for the declared provider {definition.id!r}: set {variables} or pass api_key=",
                model=lm.model, provider=definition.id,
            )
    credential = resolve_credential_value(key)
    scheme = select_scheme(definition.access, credential)
    if scheme != sends or isinstance(credential, AwsCredentials):
        raise LMUnsupportedFeatureError(
            f"{lm.model!r}: the declared provider {definition.id!r} authenticates with {scheme!r}, which the "
            f"LiteLLM {door}/ door cannot send (it sends {sends!r}); use settings the native engine carries "
            "(api_key, api_base, timeout)",
            model=lm.model, provider=definition.id, features=[scheme],
        )
    options["api_key"] = credential.value
    static = dict(definition.access.headers)
    if static:
        options["extra_headers"] = {**static, **(options.get("extra_headers") or {})}
    return f"{door}/{resolution.model}", options


def _engine(lm, call, asynchronous):
    # Setup is outside the retry loop. Routing refusals need the same public
    # error projection as engine-call failures.
    with error_boundary(lm.model):
        return _select_engine(lm, call, asynchronous)


def _select_engine(lm, call, asynchronous):
    verified, _ = _checked_replay(lm, call, asynchronous)
    spec = lm.engine
    if verified is None and not isinstance(spec, str):
        backend = lm.async_engine if asynchronous else spec
        if backend is None:
            what = "async engine; pass async_engine= with `async complete(Request)`" if asynchronous else (
                "engine; pass engine= with `complete(Request) -> Response`")
            raise LMUnsupportedFeatureError(
                f"{type(lm).__name__} has no {what}. Custom LMs are engines in DSPy 3.5; "
                "see https://dspy.ai/community/normalized-lm-api-migration/.", model=lm.model,
            )
        return backend, None
    selection = verified if verified is not None else select_backend(lm, call.options, request=call.request)
    resolution, clients = selection.resolution, selection.clients
    from dspy.lm15 import _binding_for, _definitions

    binding = _binding_for(lm._providers, resolution.provider) if resolution is not None and resolution.declared else None

    def compatibility_engine():
        if call.request.config.cache is not None:
            raise LMUnsupportedFeatureError(
                "Provider prompt caching requires the native lm15 engine or a custom engine; "
                "the LiteLLM compatibility engine has no prompt-cache bridge.", model=lm.model,
            )
        cls = AsyncLiteLLMEngine if asynchronous else LiteLLMEngine
        if binding is not None:
            wire_model, options = _declared_fallback(lm, binding, resolution, clients)
            return cls(model_type=selection.model_type, wire_model=wire_model, **options), resolution.provider
        return cls(model_type=selection.model_type, wire_model=compatibility_model(lm, selection), **clients), None

    if not selection.native:
        return compatibility_engine()
    # Long-lived sync pools and a separate async pool per event loop. Copies
    # share the store; a copy with changed client settings gets a distinct key.
    loop = asyncio.get_running_loop() if asynchronous else None
    timeouts = timeouts_for(clients.get("timeout"))
    key = (loop, lm.model, lm.model_type, timeouts,
           tuple(sorted((k, v if isinstance(v, (str, int, float, type(None))) else id(v))
                        for k, v in clients.items() if k != "timeout")))
    with lm._engine_lock:
        backend = lm._engine_store.get(key)
        if backend is None:
            if loop is not None:
                lm._reap_closed_loops()
            provider = resolution.provider
            api_keys = {provider: clients["api_key"]} if "api_key" in clients else None
            url = clients.get("api_base") or clients.get("base_url")
            config = RouterConfig(api_keys=api_keys, base_urls={provider: url} if url else None, timeouts=timeouts,
                                  providers=_definitions(lm._providers))
            cls = AsyncLM15Engine if asynchronous else LM15Engine
            backend = cls(config, model_type=lm.model_type)
            lm._engine_store[key] = backend
    if verified is not None and type(backend) is not (AsyncLM15Engine if asynchronous else LM15Engine):
        raise _ReplayConsistencyError("backend")
    if verified is None and spec == "auto" and call.request.config.cache is None:
        # Representational fallback happens before inference, never after a
        # failed provider call. A declared provider's refusal remains final.
        try:
            backend.plan(call.request)
        except UnsupportedFeatureError:
            if binding is not None:
                raise
            return compatibility_engine()
    return backend, resolution.provider


def _cached(lm, call):
    _, key = _checked_replay(lm, call, call.asynchronous)
    if not call.cache:
        return None
    import dspy

    record = dspy.cache.get(call.key(lm) if key is None else key, IGNORED_CACHE_KEYS)
    if isinstance(record, dict) and record.get("_dspy_format") == CACHE_FORMAT:
        result = CallResult.load(record)
        if key is not None:
            _checked_replay(lm, call, call.asynchronous)
        return result
    return None


def _store(lm, call, result):
    record = result.dump() if call.cache and call._replay_binding is not None else None
    _, key = _checked_replay(lm, call, call.asynchronous)
    if call.cache:
        import dspy

        if key is None:
            dspy.cache.put(call.key(lm), result.dump(), IGNORED_CACHE_KEYS)
        else:
            dspy.cache.put(key, record, IGNORED_CACHE_KEYS)


def _delay(exc, attempt):
    hint = finite_seconds(getattr(exc, "retry_after", None))
    return hint if hint is not None else min(2 ** min(attempt, 6), 60)


def _result(lm, response, call, provider, origin=None):
    if not isinstance(response, Response):
        actual = f"{type(response).__module__}.{type(response).__qualname__}"
        raise TypeError(f"Engine.complete must return dspy.lm15.Response, got {actual}")
    result = CallResult.native(response, model_type=lm.model_type,
                               logprobs=call.request.config.logprobs is not None, provider=provider, origin=origin)
    if response.finish_reason == "length":
        import logging

        logging.getLogger("dspy.clients.lm").warning(
            "LM response was truncated; increase max_tokens or inspect the response with `dspy.inspect_history()`."
        )
    return result


def _price_result(lm, result, provider, request):
    """Advisory pricing only: safe to finish in a worker after cancellation.

    Never update usage, history, or the response cache from this worker.
    """
    from dspy.clients.costs import estimate_cost

    try:
        wire_model = request.model
        namespaces = None
        if provider is not None:
            from dspy.clients.capabilities import resolve
            from dspy.lm15 import _binding_for

            route = resolve(lm)
            wire_model = route.model
            binding = _binding_for(getattr(lm, "_providers", ()), provider) if route.declared else None
            if binding is not None:
                namespaces = binding.metadata_namespaces
        result.cost, result.cost_details = estimate_cost(
            result.responses[0], provider=provider, requested_model=wire_model, request=request, namespaces=namespaces,
        )
    except Warning:
        raise
    except Exception:
        result.cost = None
        result.cost_details = {"kind": "unknown", "reason": "pricing metadata could not be interpreted"}


@dataclass
class _Attempt:
    retry_blocked: bool = False
    result: CallResult | None = None


def _retain_response_usage(state, results, response, provider):
    if isinstance(response, Response) and state.result is None:
        # Record billing before output conversion, final delivery or cleanup.
        # If conversion fails this placeholder is accounted, never returned.
        state.result = CallResult(usage=usage_dict(response, provider))
        results.append(state.result)


def _source_origin(backend, response, provider, facts):
    if (
        facts is None or type(backend) not in (LM15Engine, AsyncLM15Engine)
        or not isinstance(response, Response) or facts.provider != provider
    ):
        return None
    return OriginMetadata(facts.provider, _reported_model(response, facts.provider), facts.route, facts.resolved_model)


def _consume_source(witness, backend, request, observed):
    try:
        return _take_source(witness, backend, request, observed)
    except Exception:
        _invalidate_source(backend, request)
        return None


def _accept_response(lm, call, state, results, response, provider, backend, facts=None):
    state.retry_blocked = True
    _retain_response_usage(state, results, response, provider)
    try:
        origin = _source_origin(backend, response, provider, facts)
    except Exception:
        # Optional evidence must not affect an accepted response.
        origin = None
    state.result = _result(lm, response, call, provider, origin)
    results[-1] = state.result


def _accept_end(lm, call, state, results, accumulator, provider, backend, facts=None):
    from dspy.clients.lm15_boundary import repair_tool_arguments

    state.retry_blocked = True
    try:
        response = accumulator.response()
    except StreamAssemblyError as exc:
        _retain_response_usage(state, results, exc.partial, provider)
        raise
    response = repair_tool_arguments(response, (
        (str(meta.get("id") or f"tool_call_{index}"), str(meta["name"]), raw)
        for index, raw in accumulator.tool_call_raw.items()
        if (meta := accumulator.tool_call_meta.get(index)) and meta.get("name")
    ))
    _accept_response(lm, call, state, results, response, provider, backend, facts)


def _partial(accumulator):
    try:
        present = any((accumulator.started_model, accumulator.started_id, accumulator.text_parts,
                       accumulator.thinking_parts, accumulator.tool_call_meta, accumulator.image_parts,
                       accumulator.audio_chunks, accumulator.citation_parts, accumulator.message_continuation))
        return accumulator.response() if present else None
    except StreamAssemblyError as exc:
        return exc.partial
    except Exception:
        # Salvaging diagnostics must never replace the primary error.
        return None


def _hint_responses_api(lm, exc):
    """Name DSPy's endpoint switch when the provider requires Responses."""
    from dspy.utils.exceptions import LMInvalidRequestError

    if not isinstance(exc, LMInvalidRequestError) or getattr(lm, "model_type", None) != "chat":
        return
    message = getattr(exc, "message", "") or ""
    if "/v1/responses" not in message or "DSPy:" in message:
        return
    hint = " DSPy: construct the LM with model_type='responses' to use the Responses API for this model."
    exc.message = message + hint
    if exc.args and isinstance(exc.args[0], str):
        exc.args = (exc.args[0] + hint, *exc.args[1:])


def _account_failed_call(lm, results, primary):
    _hint_responses_api(lm, primary)
    if settings.usage_tracker:
        for result in results:
            try:
                settings.usage_tracker.add_usage(lm.model, result.usage)
            except Exception as secondary:
                # A custom tracker must not replace an engine error or cancel.
                try:
                    primary.usage_errors = (*getattr(primary, "usage_errors", ()), secondary)
                    if hasattr(primary, "add_note"):
                        primary.add_note(f"Usage accounting also failed ({type(secondary).__name__}); see usage_errors.")
                except Exception:
                    pass


def _retryable(state, exc, attempt, retries):
    return not state.retry_blocked and attempt < retries and is_retryable_lm_error(exc)


def _attempt_scope(lm, call, backend, asynchronous):
    binding = call._replay_binding
    verify = partial(_checked_replay, lm, call, asynchronous) if binding is not None else None
    return _source_evidence_attempt(backend, call.request, replay=binding, verify=verify)


def _bridge(lm):
    return ListenerBridge(lm.model, id(settings.caller_predict) if settings.caller_predict else None)


def _attempt(lm, call, backend: Engine, provider, state, results, witness):
    stream = settings.send_stream
    binding = call._replay_binding
    if binding is not None:
        _verify_replay_binding(lm, call, asynchronous=False, streaming=stream is not None)
        if type(backend) is not LM15Engine:
            raise _ReplayConsistencyError("backend")
    request = call.request
    # Program-level streaming must allow non-streaming helper predictions.
    # These compatibility endpoints complete without token chunks.
    if stream is None or (isinstance(backend, LiteLLMEngine) and backend.model_type != "chat"):
        try:
            response = backend.complete(request) if binding is None else backend._complete(request, binding)
        except (ProviderError, StreamAssemblyError) as exc:
            _retain_response_usage(state, results, getattr(exc, "partial", None), provider)
            raise
        facts = _consume_source(witness, backend, request, response)
        _accept_response(lm, call, state, results, response, provider, backend, facts)
        return
    if not isinstance(backend, StreamingEngine) or not callable(backend.stream):
        raise LMUnsupportedFeatureError(
            "The sync engine does not support streaming; implement stream(Request) -> Iterator[StreamEvent].",
            model=lm.model,
        )
    accumulator = StreamAccumulator(request)
    bridge = _bridge(lm)
    try:
        events = backend.stream(request) if binding is None else backend._stream(request, binding)
        events = checked_stream(events, provider=provider)
        with closing_stream(events):
            for event in events:
                accumulator.push(event)
                if event.type == "end":
                    facts = _consume_source(witness, backend, request, event)
                    _accept_end(lm, call, state, results, accumulator, provider, backend, facts)
                if chunk := bridge.chunk(event):
                    state.retry_blocked = True
                    stream_emitted()
                    from dspy.utils.lazy_import import require

                    require("anyio").from_thread.run(stream.send, chunk)
    except (ProviderError, StreamAssemblyError) as exc:
        if isinstance(exc, StreamAssemblyError) and exc.partial is None:
            exc.partial = _partial(accumulator)
        _retain_response_usage(state, results, getattr(exc, "partial", None), provider)
        raise


async def _aattempt(lm, call, backend: AsyncEngine, provider, state, results, witness):
    stream = settings.send_stream
    binding = call._replay_binding
    if binding is not None:
        _verify_replay_binding(lm, call, asynchronous=True, streaming=stream is not None)
        if type(backend) is not AsyncLM15Engine:
            raise _ReplayConsistencyError("backend")
    request = call.request
    if stream is None or (isinstance(backend, AsyncLiteLLMEngine) and backend.model_type != "chat"):
        try:
            response = await (backend.complete(request) if binding is None else backend._complete(request, binding))
        except (ProviderError, StreamAssemblyError) as exc:
            _retain_response_usage(state, results, getattr(exc, "partial", None), provider)
            raise
        facts = _consume_source(witness, backend, request, response)
        _accept_response(lm, call, state, results, response, provider, backend, facts)
        return
    if not isinstance(backend, AsyncStreamingEngine) or not callable(backend.stream):
        raise LMUnsupportedFeatureError(
            "The async engine does not support streaming; implement stream(Request) -> AsyncIterator[StreamEvent].",
            model=lm.model,
        )
    accumulator = StreamAccumulator(request)
    bridge = _bridge(lm)
    try:
        events = backend.stream(request) if binding is None else backend._stream(request, binding)
        events = achecked_stream(events, provider=provider)
        async with aclosing_stream(events):
            async for event in events:
                accumulator.push(event)
                if event.type == "end":
                    facts = _consume_source(witness, backend, request, event)
                    _accept_end(lm, call, state, results, accumulator, provider, backend, facts)
                if chunk := bridge.chunk(event):
                    state.retry_blocked = True
                    stream_emitted()
                    await stream.send(chunk)
    except (ProviderError, StreamAssemblyError) as exc:
        if isinstance(exc, StreamAssemblyError) and exc.partial is None:
            exc.partial = _partial(accumulator)
        _retain_response_usage(state, results, getattr(exc, "partial", None), provider)
        raise


def execute(lm, call):
    if call._replay_binding is not None and call.asynchronous:
        raise _ReplayConsistencyError("request_or_mode")
    if result := _cached(lm, call):
        return result
    backend, provider = _engine(lm, call, False)
    results = []
    # Candidates are separate sequential requests. Bounded parallelism is a
    # follow-up: it must keep output order, per-candidate retry accounting and
    # whole-call caching, and it does not remove per-request input-token charges.
    try:
        for candidate in call.candidates():
            for attempt in range(lm.num_retries + 1):
                state = _Attempt()
                try:
                    with error_boundary(lm.model, provider=provider, unexpected=True):
                        with _attempt_scope(lm, candidate, backend, call.asynchronous) as witness:
                            _attempt(lm, candidate, backend, provider, state, results, witness)
                    break
                except Exception as exc:
                    if not _retryable(state, exc, attempt, lm.num_retries):
                        raise
                    time.sleep(_delay(exc, attempt))
            # Completion is irreversible. Advisory pricing and storage never
            # run inside the retry region, even if custom code raises here.
            _price_result(lm, state.result, provider, candidate.request)
        result = results[0] if len(results) == 1 else combine(results, model_type=lm.model_type)
        _store(lm, call, result)
        return result
    except BaseException as exc:
        _account_failed_call(lm, results, exc)
        raise


async def aexecute(lm, call):
    if call._replay_binding is not None and not call.asynchronous:
        raise _ReplayConsistencyError("request_or_mode")
    if call.cache:
        if result := await asyncio.to_thread(_cached, lm, call):
            return result
    backend, provider = _engine(lm, call, True)
    results = []
    try:
        for candidate in call.candidates():
            for attempt in range(lm.num_retries + 1):
                state = _Attempt()
                try:
                    with error_boundary(lm.model, provider=provider, unexpected=True):
                        with _attempt_scope(lm, candidate, backend, call.asynchronous) as witness:
                            await _aattempt(lm, candidate, backend, provider, state, results, witness)
                    break
                except Exception as exc:
                    if not _retryable(state, exc, attempt, lm.num_retries):
                        raise
                    await asyncio.sleep(_delay(exc, attempt))
            await asyncio.to_thread(_price_result, lm, state.result, provider, candidate.request)
        result = results[0] if len(results) == 1 else combine(results, model_type=lm.model_type)
        if call.cache or call._replay_binding is not None:
            # Cancellation may leave this worker writing a complete result,
            # never a partial one. Usage still belongs to this public call.
            await asyncio.to_thread(_store, lm, call, result)
        return result
    except BaseException as exc:
        _account_failed_call(lm, results, exc)
        raise


def finalize(lm, call, result):
    if not result.cache_hit and settings.usage_tracker:
        settings.usage_tracker.add_usage(lm.model, result.usage)
    if not settings.disable_history:
        import datetime
        import uuid

        from dspy.clients.lm15_boundary import history_messages

        entry = {"prompt": call.prompt, "messages": history_messages(call.request),
                 "kwargs": {key: val for key, val in call.options.items() if not key.startswith("api_")},
                 "request": call.request,
                 "response": result.responses[0] if len(result.responses) == 1 else result.responses,
                 "outputs": result.outputs, "usage": result.usage, "cost": result.cost,
                 "timestamp": datetime.datetime.now().isoformat(), "uuid": str(uuid.uuid4()),
                 "model": lm.model, "response_model": result.response_model, "model_type": lm.model_type}
        if result.cost_details:
            entry["cost_details"] = result.cost_details
        adaptations = tuple(a for response in result.responses for a in getattr(response, "adaptations", ()))
        if adaptations:
            entry["adaptations"] = adaptations
        lm.update_history(entry)
    if call.prompt is not None:
        return result.outputs
    response = result.responses[0]
    try:
        _note_native_origin(response, result.response_origins()[0])
    except Exception:
        pass
    return response
