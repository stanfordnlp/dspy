"""Retry-local source evidence never crosses an execution boundary."""

import asyncio
from dataclasses import replace

import pytest

from dspy._vendor.lm15.providers.async_base import AsyncGeminiLM
from dspy._vendor.lm15.providers.gemini import GeminiLM
from dspy._vendor.lm15.testing import FakeTransport
from dspy.clients.engines._source_evidence import (
    _is_regular_gemini_surface,
    _publish_source,
    _source_evidence_attempt,
    _source_witness,
    _take_source,
    _target_facts,
)
from dspy.clients.engines.lm15_engine import AsyncLM15Engine, LM15Engine
from dspy.lm15 import Message, Request, StreamEndEvent
from tests.test_utils.engines import make_response


@pytest.fixture
def dispatch():
    engine = LM15Engine()
    request = Request(model="gemini/gemini-2.5-pro", messages=[Message.user("test")])
    provider = GeminiLM(api_key="fake", transport=FakeTransport([]))
    return engine, request, provider, replace(request, model="gemini-2.5-pro")


@pytest.mark.parametrize("kind", ["response", "end"])
@pytest.mark.parametrize("mismatch", [None, "copy", "backend", "request"])
def test_exact_source_identity_consumed_once(dispatch, kind, mismatch):
    engine, request, *_ = dispatch
    observed = make_response("answer") if kind == "response" else StreamEndEvent(finish_reason="stop")
    with _source_evidence_attempt(engine, request) as witness:
        facts = _target_facts(*dispatch)
        assert facts is not None
        _publish_source(engine, request, observed, facts)
        taken = _take_source(
            witness,
            object() if mismatch == "backend" else engine,
            replace(request) if mismatch == "request" else request,
            replace(observed) if mismatch == "copy" else observed,
        )
        assert taken is (facts if mismatch is None else None)
        assert _take_source(witness, engine, request, observed) is None
    assert not witness.active and witness.facts is None and witness.observed is None
    _publish_source(engine, request, observed, facts)
    assert _source_witness.get() is None and witness.observed is None


@pytest.mark.parametrize("reentrant", [False, True])
def test_duplicate_publication_or_target_invalidates_witness(dispatch, reentrant):
    engine, request, *_ = dispatch
    response = make_response("answer")
    with _source_evidence_attempt(engine, request) as witness:
        facts = _target_facts(*dispatch)
        assert facts is not None
        _publish_source(engine, request, response, facts)
        if reentrant:
            assert _target_facts(*dispatch) is None
        else:
            _publish_source(engine, request, response, facts)
        assert witness.invalid and _take_source(witness, engine, request, response) is None


def test_nested_custom_scope_and_exception_restore_parent(dispatch):
    engine, request, *_ = dispatch
    response = make_response("answer")
    with _source_evidence_attempt(engine, request) as outer:
        facts = _target_facts(*dispatch)
        assert facts is not None
        _publish_source(engine, request, response, facts)
        with pytest.raises(RuntimeError, match="synthetic"):
            with _source_evidence_attempt(object(), request) as inner:
                assert _target_facts(*dispatch) is None
                assert _take_source(outer, engine, request, response) is None
                raise RuntimeError("synthetic")
        assert not inner.active and _source_witness.get() is outer
        assert _take_source(outer, engine, request, response) is facts


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(("model", "extensions", "live"), [
    ("gemini-2.5-pro", {}, False),
    ("gemini-2.5-pro", {"transport": "http"}, False),
    ("gemini-2.5-flash-live-preview", {}, True),
    ("geminilive", {}, True),
    ("gemini-2.5-pro", {"transport": "live"}, True),
    ("gemini-2.5-pro", {"transport": "websocket"}, True),
    ("gemini-2.5-pro", {"transport": "ws"}, True),
    ("gemini-2.5-pro", {"transport": "WebSocket"}, True),
])
def test_canonical_gemini_source_surface(asynchronous, model, extensions, live):
    transport = FakeTransport([])
    provider_type = AsyncGeminiLM if asynchronous else GeminiLM
    engine = AsyncLM15Engine() if asynchronous else LM15Engine()
    provider = provider_type(
        api_key="fake", transport=transport, base_url="https://generativelanguage.googleapis.com/v1beta/",
    )
    writer = provider._inner if asynchronous else provider
    request = Request(model="gemini/gemini-2.5-pro", messages=[Message.user("test")])
    routed = replace(request, model=model, config=replace(request.config, extensions=extensions))
    assert writer._should_use_live_completion(writer._wire_request(routed)) is live
    with _source_evidence_attempt(engine, request) as witness:
        facts = _target_facts(engine, request, provider, routed)
        assert (facts.provider, facts.resolved_model, facts.route) == (
            "gemini", model, None if live else "gemini-api/v1beta",
        )
        event = StreamEndEvent(finish_reason="stop")
        _publish_source(engine, request, event, facts)
        assert _take_source(witness, engine, request, event) is facts
        assert _take_source(witness, engine, request, event) is None
    assert not transport.requests


@pytest.mark.parametrize("method", ["_wire_request", "_should_use_live_completion"])
@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt, asyncio.CancelledError])
def test_surface_inspection_failure_is_local(monkeypatch, dispatch, method, error):
    engine, request, provider, routed = dispatch

    def fail(*_):
        raise error()

    monkeypatch.setattr(GeminiLM, method, fail)
    with _source_evidence_attempt(engine, request):
        if error is RuntimeError:
            facts = _target_facts(*dispatch)
            assert (facts.provider, facts.resolved_model, facts.route) == ("gemini", routed.model, None)
        else:
            with pytest.raises(error):
                _is_regular_gemini_surface(provider, routed)
    assert not provider.transport.requests


@pytest.mark.parametrize("value", [None, 0])
def test_selector_must_return_concrete_false(monkeypatch, dispatch, value):
    engine, request, *_ = dispatch
    monkeypatch.setattr(GeminiLM, "_should_use_live_completion", lambda *_: value)
    with _source_evidence_attempt(engine, request):
        facts = _target_facts(*dispatch)
        assert (facts.provider, facts.resolved_model, facts.route) == ("gemini", "gemini-2.5-pro", None)


def test_optional_target_inspection_claims_and_invalidates_attempt(dispatch):
    engine, request, _, routed = dispatch

    class BadTarget:
        @property
        def provider(self):
            raise RuntimeError("synthetic inspection failure")

    with _source_evidence_attempt(engine, request) as witness:
        assert _target_facts(engine, request, BadTarget(), routed) is None
        assert witness.started and witness.invalid
        assert _target_facts(*dispatch) is None


@pytest.mark.asyncio
async def test_inherited_task_thread_and_cancellation_cannot_donate_evidence(dispatch):
    engine, request, *_ = dispatch
    response = make_response("answer")
    started = asyncio.Event()
    child_witnesses = []

    def try_inherited(witness, facts):
        assert _source_witness.get() is witness
        assert _target_facts(*dispatch) is None
        _publish_source(engine, request, response, facts)
        assert _take_source(witness, engine, request, response) is None

    async def child(outer, facts):
        try_inherited(outer, facts)
        with _source_evidence_attempt(engine, request) as witness:
            child_witnesses.append(witness)
            assert _target_facts(*dispatch) is not None
            started.set()
            await asyncio.Future()

    with _source_evidence_attempt(engine, request) as outer:
        facts = _target_facts(*dispatch)
        assert facts is not None
        _publish_source(engine, request, response, facts)
        await asyncio.to_thread(try_inherited, outer, facts)
        task = asyncio.create_task(child(outer, facts))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not child_witnesses[0].active and _source_witness.get() is outer
        assert _take_source(outer, engine, request, response) is facts
