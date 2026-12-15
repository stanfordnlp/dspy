"""Private, retry-local evidence from the actual native dispatch."""

import asyncio
import re
import unicodedata
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import current_thread
from typing import Callable

from dspy.utils.exceptions import LMConfigurationError

_GEMINI_ROUTE = "gemini-api/v1beta"
_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"


class _ReplayConsistencyError(LMConfigurationError):
    def __init__(self, reason):
        super().__init__(f"Native replay consistency failure ({reason})")


@dataclass(frozen=True, repr=False)
class _TargetFacts:
    provider: str
    resolved_model: str | None
    route: str | None


@dataclass(repr=False)
class _SourceWitness:
    backend: object
    request: object
    owner_thread: object
    owner_task: object
    replay: object | None = None
    verify: Callable | None = None
    dispatch_started: bool = False
    active: bool = True
    invalid: bool = False
    started: bool = False
    published: bool = False
    observed: object | None = None
    facts: _TargetFacts | None = None

    def clear(self):
        self.observed = self.facts = None


_source_witness = ContextVar("_dspy_source_witness", default=None)


def _task():
    try:
        return asyncio.current_task()
    except RuntimeError:
        return None


@contextmanager
def _source_evidence_attempt(backend, request, *, replay=None, verify=None):
    witness = _SourceWitness(backend, request, current_thread(), _task(), replay, verify if replay is not None else None)
    token = _source_witness.set(witness)
    try:
        yield witness
    finally:
        witness.active = False
        witness.clear()
        witness.replay = witness.verify = None
        witness.backend = witness.request = None
        _source_witness.reset(token)


def _matches(witness, backend, request):
    return (
        witness is not None and witness.active and not witness.invalid
        and _source_witness.get() is witness and witness.owner_thread is current_thread()
        and witness.owner_task is _task() and witness.backend is backend and witness.request is request
    )


def _dispatch_witness(backend, request, replay):
    witness = _source_witness.get()
    if (
        witness is None or not witness.active or witness.replay is not replay
        or witness.backend is not backend or witness.request is not request
        or witness.owner_thread is not current_thread() or witness.owner_task is not _task()
        or witness.verify is None or replay.request is not request
    ):
        raise _ReplayConsistencyError("attempt_scope")
    return witness


def _begin_replay_dispatch(backend, request, replay, *, streaming, asynchronous):
    if replay is None:
        witness = _source_witness.get()
        if witness is not None and witness.replay is not None and witness.request is request:
            raise _ReplayConsistencyError("missing_binding")
        return
    witness = _dispatch_witness(backend, request, replay)
    if (
        witness.dispatch_started or replay.destination.streaming is not streaming
        or replay.destination.asynchronous is not asynchronous
    ):
        raise _ReplayConsistencyError("attempt_mode")
    witness.dispatch_started = True


def _check_replay_target(backend, request, replay, provider, routed):
    if replay is None:
        return
    from dspy.clients._native_reuse import _actual_target_matches

    witness = _dispatch_witness(backend, request, replay)
    selection, _ = witness.verify()
    if selection is None:
        raise _ReplayConsistencyError("attempt_scope")
    try:
        matches = witness.dispatch_started and _actual_target_matches(backend, provider, routed, replay)
    except Exception:
        matches = False
    if not matches:
        raise _ReplayConsistencyError("target")


def _invalidate_source(backend, request):
    witness = _source_witness.get()
    if _matches(witness, backend, request):
        witness.invalid = True
        witness.clear()


def _model_identifier(value):
    if (
        type(value) is str and 0 < len(value) <= 512 and value == value.strip()
        and not re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", value)
        and "://" not in value and "?" not in value and "#" not in value
        and not any(unicodedata.category(char) in {"Cc", "Cf", "Cs", "Zl", "Zp"} for char in value)
    ):
        return value
    return None


def _target_facts(backend, request, provider, routed):
    from dspy.clients.engines.lm15_engine import AsyncLM15Engine, LM15Engine

    witness = _source_witness.get()
    if not _matches(witness, backend, request) or type(backend) not in (LM15Engine, AsyncLM15Engine):
        return None
    if witness.started:
        _invalidate_source(backend, request)
        return None
    witness.started = True
    try:
        return _inspect_target(backend, provider, routed, asynchronous=type(backend) is AsyncLM15Engine)
    except Exception:
        _invalidate_source(backend, request)
        return None


def _inspect_target(backend, provider, routed, *, asynchronous):
    from dspy._vendor.lm15.providers.async_base import AsyncGeminiLM
    from dspy._vendor.lm15.providers.gemini import GeminiLM
    from dspy._vendor.lm15.registry import PROVIDERS

    provider_id = provider.provider
    definition = PROVIDERS.get(provider_id) if type(provider_id) is str else None
    if definition is None or any(item.id == provider_id for item in backend.config.providers):
        return None
    expected = definition.async_adapter if asynchronous else definition.adapter
    if type(provider) is not expected:
        return None
    writer = provider
    if type(provider) is AsyncGeminiLM:
        writer = provider._inner
        if (
            type(writer) is not GeminiLM or writer.provider != provider_id
            or writer.base_url != provider.base_url
        ):
            return None
    resolved = _model_identifier(routed.model)
    route = None
    if (
        provider_id == "gemini" and resolved is not None and type(writer) is GeminiLM
        and writer.base_url.rstrip("/") == _GEMINI_URL
        and _is_regular_gemini_surface(writer, routed)
    ):
        route = _GEMINI_ROUTE
    return _TargetFacts(provider_id, resolved, route)


def _is_regular_gemini_surface(writer, routed):
    """Prove the request is not a candidate for Gemini Live."""
    try:
        wire = writer._wire_request(routed)
        return writer._should_use_live_completion(wire) is False
    except Exception:
        return False


def _publish_source(backend, request, observed, facts):
    witness = _source_witness.get()
    if not _matches(witness, backend, request) or not witness.started:
        return
    if witness.published:
        _invalidate_source(backend, request)
        return
    witness.published = True
    if facts is not None:
        witness.observed = observed
        witness.facts = facts


def _take_source(witness, backend, request, observed):
    # Never clear a parent's unconsumed proof from an inherited child context.
    if witness.owner_thread is not current_thread() or witness.owner_task is not _task():
        return None
    facts = witness.facts if _matches(witness, backend, request) and witness.observed is observed else None
    if _source_witness.get() is witness:
        witness.clear()
    return facts
