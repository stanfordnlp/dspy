"""Tests for provider-neutral ExtractionAdapter, Extracted[T], ExtractionField, and dialect routing."""

from __future__ import annotations

import base64
import datetime
import json
import logging
from types import SimpleNamespace
from typing import Annotated

import pytest
from pydantic import AfterValidator, Field

import dspy
from dspy.adapters.chat_adapter import ChatAdapter
from dspy.adapters.decision import record_evidence
from dspy.adapters.extraction import ExtractionAdapter
from dspy.adapters.json_adapter import JSONAdapter
from dspy.adapters.xml_adapter import XMLAdapter
from dspy.clients.backend_selection import select_backend
from dspy.clients.capabilities import capabilities
from dspy.clients.costs import estimate_cost
from dspy.clients.engines.lm15_engine import _model_string
from dspy.experimental import Extracted, ExtractionField, Noul
from dspy.lm15 import (
    CacheConfig,
    DataPart,
    DocumentPart,
    ImagePart,
    Message,
    Request,
    Response,
    TextPart,
    UnsupportedFeatureError,
    Usage,
)
from dspy.utils.dummies import DummyLM
from dspy.utils.exceptions import AdapterParseError


class _StubExtractionCore:
    """Shared in-memory fake extraction backend (no network, no vendored-lm15 edits required)."""

    supports_extraction_requests = True

    def __init__(self, reply_fn, *, data_key: str = "openrouter-extractions"):
        self.reply_fn = reply_fn
        self.data_key = data_key
        self.requests: list[Request] = []

    def handle(self, request: Request) -> Response:
        self.requests.append(request)
        answers, meta = self.reply_fn(request)
        values = {name: ans.get("value") for name, ans in answers.items()}
        usage_raw = meta.get("usage", {"input_tokens": 100, "output_tokens": 12, "cost": 0.00021})
        envelope = {
            "answers": answers,
            "usage": usage_raw,
            "provider": meta.get("provider", "StubProvider"),
            "truncated": meta.get("truncated", False),
        }
        return Response(
            id="ext-1",
            model=meta.get("model", request.model),
            message=Message(role="assistant", parts=(DataPart(value=values),)),
            finish_reason="length" if envelope["truncated"] else "stop",
            usage=Usage(
                input_tokens=usage_raw.get("input_tokens"),
                output_tokens=usage_raw.get("output_tokens"),
            ),
            provider_data={self.data_key: envelope},
        )


class StubExtractionEngine:
    supports_extraction_requests = True

    def __init__(self, reply_fn, *, data_key: str = "openrouter-extractions"):
        self._core = _StubExtractionCore(reply_fn, data_key=data_key)

    @property
    def requests(self) -> list[Request]:
        return self._core.requests

    def complete(self, request: Request) -> Response:
        return self._core.handle(request)


class AsyncStubExtractionEngine:
    supports_extraction_requests = True

    def __init__(self, reply_fn, *, data_key: str = "openrouter-extractions"):
        self._core = _StubExtractionCore(reply_fn, data_key=data_key)

    @property
    def requests(self) -> list[Request]:
        return self._core.requests

    async def complete(self, request: Request) -> Response:
        return self._core.handle(request)


class RichInvoice(dspy.Signature):
    """Extract typed invoice fields."""

    document: str = dspy.InputField()
    invoice_number: Extracted[str] = dspy.OutputField()
    total: Annotated[Extracted[float], ExtractionField(decimals=2, unit="USD")] = dspy.OutputField()
    count: int = dspy.OutputField()
    issue_date: datetime.date = dspy.OutputField()
    issued_at: datetime.datetime = dspy.OutputField()
    cutoff_time: datetime.time = dspy.OutputField()
    payment_term: Annotated[datetime.timedelta, ExtractionField(unit="days")] = dspy.OutputField()
    contacts: Extracted[list[str]] = dspy.OutputField()
    po_number: Extracted[str | None] = dspy.OutputField(desc="Purchase order number if stated")


def _rich_reply(request: Request):
    assert request.config.extensions is not None
    fields = request.config.extensions["fields"]
    assert fields["total"] == {"type": "number", "decimals": 2, "unit": "USD"}
    assert fields["count"] == {"type": "number", "integer": True}
    assert fields["payment_term"] == {"type": "duration", "unit": "days"}
    assert "null_threshold" not in fields["po_number"]
    assert fields["po_number"]["instructions"] == "Purchase order number if stated"
    sent_text = "".join(p.text for p in request.messages[0].parts if isinstance(p, TextPart))
    inv_start = sent_text.index("INV-2291")
    dana_start = sent_text.index("Dana Ruiz")
    priya_start = sent_text.index("Priya Shah")
    return (
        {
            "invoice_number": {
                "type": "text",
                "value": "INV-2291",
                "span": [inv_start, inv_start + len("INV-2291")],
                "p_null": 0.01,
                "confidence": 0.99,
            },
            "total": {"type": "number", "value": 1080.5, "p_null": 0.01, "unit": "USD"},
            "count": {"type": "number", "value": 3, "p_null": 0.01},
            "issue_date": {"type": "date", "value": "2026-09-02", "p_null": 0.01},
            "issued_at": {"type": "datetime", "value": "2026-09-02T14:30:00Z", "p_null": 0.01},
            "cutoff_time": {"type": "time", "value": "17:00:00", "p_null": 0.01},
            "payment_term": {"type": "duration", "value": 30, "p_null": 0.01},
            "contacts": {
                "type": "list",
                "value": ["Dana Ruiz", "Priya Shah"],
                "spans": [[dana_start, dana_start + len("Dana Ruiz")], [priya_start, priya_start + len("Priya Shah")]],
                "confidences": [0.95, 0.92],
                "p_null": 0.01,
            },
            "po_number": {"type": "text", "value": None, "p_null": 0.92, "guess": "PO-99"},
        },
        {"usage": {"input_tokens": 120, "output_tokens": 18, "cost": 0.000217}},
    )


def test_native_extraction_all_types_evidence_and_reported_cost():
    engine = StubExtractionEngine(_rich_reply)
    lm = dspy.LM(
        "openrouter-extractions/cloudflare/clairic",
        engine=engine,
        reference_date=datetime.date(2026, 10, 28),
        user="alice",
        cache=False,
    )
    assert lm.kwargs["reference_date"] == "2026-10-28"
    serializable_lm = dspy.LM("openrouter-extractions/cloudflare/clairic", reference_date=datetime.date(2026, 10, 28))
    assert json.loads(json.dumps(serializable_lm.dump_state()))["reference_date"] == "2026-10-28"
    copied = serializable_lm.copy(reference_date=datetime.date(2026, 11, 1))
    assert json.loads(json.dumps(copied.dump_state()))["reference_date"] == "2026-11-01"
    predict = dspy.Predict(RichInvoice)
    predict.fields["po_number"] = {"null_threshold": 0.5}
    doc = "Invoice INV-2291 total $1080.50; Dana Ruiz, Priya Shah"
    with dspy.context(lm=lm), record_evidence() as evidence:
        pred = predict(document=doc)

    assert isinstance(pred.invoice_number, Extracted)
    assert pred.invoice_number.value == "INV-2291"
    assert pred.invoice_number.span == (8, 16)
    assert doc[pred.invoice_number.span[0] : pred.invoice_number.span[1]] == "INV-2291"
    assert pred.invoice_number.confidence == pytest.approx(0.99)
    assert pred.total.value == pytest.approx(1080.5)
    assert pred.total.unit == "USD"
    assert pred.count == 3
    assert pred.issue_date == datetime.date(2026, 9, 2)
    assert pred.issued_at == datetime.datetime(2026, 9, 2, 14, 30, tzinfo=datetime.timezone.utc)
    assert pred.cutoff_time == datetime.time(17, 0)
    assert pred.payment_term == datetime.timedelta(days=30)
    assert pred.contacts.value == ["Dana Ruiz", "Priya Shah"]
    assert [doc[s:e] for s, e in pred.contacts.spans] == ["Dana Ruiz", "Priya Shah"]
    assert pred.po_number.value is None
    assert pred.po_number.p_null == pytest.approx(0.92)
    assert pred.po_number.guess == "PO-99"
    assert engine.requests[0].config.extensions["reference_date"] == "2026-10-28"
    assert engine.requests[0].config.user_id == "alice"
    assert len(evidence) == len(RichInvoice.output_fields)
    evidence_by_name = {name: (caller, ans) for caller, name, ans in evidence}
    assert evidence_by_name["invoice_number"][0] is predict
    assert evidence_by_name["invoice_number"][1]["value"] == "INV-2291"
    assert evidence_by_name["po_number"][1]["p_null"] == pytest.approx(0.92)
    assert lm.history[-1]["cost"] == pytest.approx(0.000217)
    assert lm.history[-1]["cost_details"]["field"] == "openrouter-extractions.usage.cost"


def test_inner_annotated_extraction_field_is_preserved():
    class InnerAnnotatedSig(dspy.Signature):
        document: str = dspy.InputField()
        total: Extracted[Annotated[float, ExtractionField(decimals=2, unit="USD")]] = dspy.OutputField()

    def reply(req: Request):
        assert req.config.extensions["fields"]["total"] == {"type": "number", "decimals": 2, "unit": "USD"}
        return ({"total": {"type": "number", "value": 42.5, "p_null": 0.01}}, {})

    lm = dspy.LM("openrouter-extractions/cloudflare/clairic", engine=StubExtractionEngine(reply), cache=False)
    with dspy.context(lm=lm):
        pred = dspy.Predict(InnerAnnotatedSig)(document="Total $42.50")
    assert isinstance(pred.total, Extracted)
    assert pred.total.value == pytest.approx(42.5)


def test_extracted_format_allows_chaining_as_input():
    val = Extracted[str](value="INV-2291", span=(8, 16), confidence=0.98)
    formatted = val.format()
    assert json.loads(formatted) == {"value": "INV-2291", "span": [8, 16], "confidence": 0.98}

    class VerifySig(dspy.Signature):
        extracted_invoice: Extracted[str] = dspy.InputField()
        verified: str = dspy.OutputField()

    lm = DummyLM([{"verified": "ok"}])
    with dspy.context(lm=lm):
        out = dspy.Predict(VerifySig)(extracted_invoice=val)
    assert out.verified == "ok"


def test_predict_fields_null_threshold_and_save_load_roundtrip(tmp_path):
    class PoSig(dspy.Signature):
        document: str = dspy.InputField()
        po: Extracted[str | None] = dspy.OutputField()

    def reply(_req: Request):
        return ({"po": {"type": "text", "value": None, "p_null": 0.7, "guess": "PO-42"}}, {})

    engine = StubExtractionEngine(reply)
    lm = dspy.LM("openrouter-extractions/cloudflare/clairic", engine=engine, cache=True)

    predict = dspy.Predict(PoSig)
    predict.fields["po"] = {"null_threshold": 0.8}
    predict.demos = [{"document": "PO-1", "po": Extracted[str | None](value="PO-1", span=(0, 4), p_null=0.01)}]
    with dspy.context(lm=lm):
        pred_recover = predict(document="No clear PO")
    assert pred_recover.po.value == "PO-42"

    # Save and reload preserves predict.fields["po"]["null_threshold"] and unwraps serialized demos cleanly.
    save_path = tmp_path / "po_predict.json"
    predict.save(save_path)
    reloaded = dspy.Predict(PoSig)
    reloaded.load(save_path)
    assert reloaded.fields == {"po": {"null_threshold": 0.8}}

    # Change threshold locally -> hits cache, suppresses guess.
    reloaded.fields["po"] = {"null_threshold": 0.5}
    with dspy.context(lm=lm):
        pred_null = reloaded(document="No clear PO")
    assert pred_null.po.value is None
    assert pred_null.po.guess == "PO-42"
    assert len(engine.requests) == 1  # DSPy cache reused across threshold change!

    # Clearing a threshold to {} still saves, reloads, and runs on both native and generative LMs.
    reloaded.fields["po"] = {}
    cleared_path = tmp_path / "po_cleared.json"
    reloaded.save(cleared_path)
    cleared = dspy.Predict(PoSig)
    cleared.load(cleared_path)
    assert cleared.fields == {"po": {}}
    with dspy.context(lm=DummyLM([{"po": None}]), adapter=JSONAdapter()):
        cleared_gen = cleared(document="No clear PO")
    assert cleared_gen.po.value is None

    # Plain signature with cleared threshold entry {} also saves and runs cleanly.
    class PlainPoSigSave(dspy.Signature):
        document: str = dspy.InputField()
        po: str | None = dspy.OutputField()

    plain_cleared = dspy.Predict(PlainPoSigSave)
    plain_cleared.fields["po"] = {}
    plain_path = tmp_path / "plain_cleared.json"
    plain_cleared.save(plain_path)
    plain_reloaded = dspy.Predict(PlainPoSigSave)
    plain_reloaded.load(plain_path)
    with dspy.context(lm=DummyLM([{"po": None}]), adapter=JSONAdapter()):
        assert plain_reloaded(document="doc").po is None

    # Native demos should unwrap Extracted (no stale span/p_null leaked into prompt).
    sent_text = "".join(p.text for p in engine.requests[0].messages[0].parts if isinstance(p, TextPart))
    assert "span" not in sent_text
    assert "p_null" not in sent_text


def test_call_options_cache_rollout_forwarded_and_prompt_cache_refused():
    class SimpleSig(dspy.Signature):
        document: str = dspy.InputField()
        code: str = dspy.OutputField()

    engine = StubExtractionEngine(lambda _r: ({"code": {"type": "text", "value": "A1"}}, {}))
    lm = dspy.LM("openrouter-extractions/cloudflare/clairic", engine=engine, cache=True)
    predict = dspy.Predict(SimpleSig)

    with dspy.context(lm=lm):
        predict(document="A1", config={"cache": False})
        predict(document="A1", config={"cache": False})
    assert len(engine.requests) == 2

    with dspy.context(lm=lm):
        predict(document="A1", config={"rollout_id": 1})
        predict(document="A1", config={"rollout_id": 2})
    assert len(engine.requests) == 4

    # prompt_cache must be refused, never silently dropped.
    lm_pc = dspy.LM(
        "openrouter-extractions/cloudflare/clairic",
        engine=engine,
        prompt_cache=CacheConfig(mode="auto"),
        cache=False,
    )
    with dspy.context(lm=lm_pc), pytest.raises(ValueError, match="prompt_cache"):
        predict(document="A1")


def test_builtin_routing_capabilities_and_no_litellm_fallback(monkeypatch):
    assert (
        _model_string("openrouter-extractions/cloudflare/clairic", "auto")
        == "openrouter-extractions:cloudflare/clairic"
    )
    assert (
        _model_string("openrouter_extractions/scaledown/extract", "auto") == "openrouter-extractions:scaledown/extract"
    )

    # Never silently fall back to LiteLLM for litellm/text/responses/extra_headers.
    for kwargs in (
        {"engine": "litellm"},
        {"model_type": "text"},
        {"model_type": "responses"},
        {"extra_headers": {"x-test": "1"}},
    ):
        lm = dspy.LM("openrouter-extractions/cloudflare/clairic", **kwargs)
        with pytest.raises(UnsupportedFeatureError):
            select_backend(lm)

    # Capabilities report empty params and False flags for extraction dialects (never OpenAI Responses preset).
    from dspy.clients import backend_selection

    fake_res = SimpleNamespace(provider="openrouter-extractions", model="cloudflare/clairic", declared=False)
    monkeypatch.setattr(
        "dspy.clients.capabilities.select_backend",
        lambda lm, options=None: backend_selection.BackendSelection(True, fake_res, {}, "chat"),
    )
    caps = capabilities(dspy.LM("openrouter-extractions/cloudflare/clairic"))
    assert caps.params == frozenset()
    assert caps.function_calling is False
    assert caps.reasoning is False
    assert caps.response_schema is False
    assert caps.tool_result_media == frozenset()

    # execution._select_engine refuses LiteLLM fallback when extraction plan() fails.
    from dspy.clients import execution

    class _RefusingBackend:
        def plan(self, _req):
            raise UnsupportedFeatureError("unsupported extraction feature")

    lm_auto = dspy.LM("openrouter-extractions/cloudflare/clairic", engine="auto")
    monkeypatch.setattr(
        execution,
        "select_backend",
        lambda lm, options=None, request=None: backend_selection.BackendSelection(True, fake_res, {}, "chat"),
    )
    monkeypatch.setattr(execution, "LM15Engine", lambda *a, **kw: _RefusingBackend())
    fake_call = SimpleNamespace(
        request=Request(model="cloudflare/clairic", messages=(Message.user("hi"),)),
        options={},
    )
    with pytest.raises(UnsupportedFeatureError, match="unsupported extraction feature"):
        execution._select_engine(lm_auto, fake_call, asynchronous=False)


def test_generative_lm_parity_adapters_timedelta_and_demos_save_load(tmp_path):
    predict = dspy.Predict(RichInvoice)
    predict.demos = [
        {
            "document": "Sample",
            "invoice_number": Extracted[str](value="INV-1", span=(0, 5)),
            "total": Extracted[float](value=10.0),
            "count": 1,
            "issue_date": "2026-01-01",
            "issued_at": "2026-01-01T00:00:00Z",
            "cutoff_time": "09:00:00",
            "payment_term": "P7D",
            "contacts": Extracted[list[str]](value=["Ada"]),
            "po_number": Extracted[str | None](value=None),
        }
    ]
    save_path = tmp_path / "gen_predict.json"
    predict.save(save_path)
    reloaded = dspy.Predict(RichInvoice)
    reloaded.load(save_path)

    for adapter, po_in, po_expected in (
        (XMLAdapter(), "PO-7", "PO-7"),
        (ChatAdapter(), "PO-7", "PO-7"),
        (JSONAdapter(), None, None),
    ):
        lm_case = DummyLM(
            [
                {
                    "invoice_number": "INV-2291",
                    "total": 1080.50 if isinstance(adapter, JSONAdapter) else "1080.50",
                    "count": 3 if isinstance(adapter, JSONAdapter) else "3",
                    "issue_date": "2026-09-02",
                    "issued_at": "2026-09-02T14:30:00Z",
                    "cutoff_time": "17:00:00",
                    "payment_term": "P30D",
                    "contacts": ["Dana Ruiz", "Priya Shah"]
                    if isinstance(adapter, JSONAdapter)
                    else '["Dana Ruiz", "Priya Shah"]',
                    "po_number": po_in,
                }
            ]
        )
        with dspy.context(lm=lm_case, adapter=adapter):
            pred = reloaded(document="Invoice INV-2291")
        assert isinstance(pred.invoice_number, Extracted)
        assert pred.invoice_number.value == "INV-2291"
        assert pred.invoice_number.span is None
        assert pred.payment_term == datetime.timedelta(days=30)
        assert isinstance(pred.po_number, Extracted)
        assert pred.po_number.value == po_expected

    # Verify generative prompt instructs ISO-8601 duration, never bare "unit: days".
    adapter = ExtractionAdapter(ChatAdapter(), RichInvoice, native=False)
    prep = adapter._prepare_generative(RichInvoice, [], {"document": "x"}, {}, adapter.fields)
    pt_desc = prep["signature"].output_fields["payment_term"].json_schema_extra["desc"]
    assert "ISO-8601 duration" in pt_desc
    assert "unit: days" not in pt_desc


def test_null_errors_defensive_parsing_and_truncated_warning(caplog):
    class StrictSig(dspy.Signature):
        document: str = dspy.InputField()
        tags: list[str] = dspy.OutputField()
        issue_date: datetime.date = dspy.OutputField()

    # Non-nullable list[str] returning null gives actionable `list[str] | None` hint.
    lm_null = dspy.LM(
        "openrouter-extractions/cloudflare/clairic",
        engine=StubExtractionEngine(
            lambda _r: (
                {"tags": {"type": "list", "value": None}, "issue_date": {"type": "date", "value": "2026-09-02"}},
                {},
            )
        ),
        cache=False,
    )
    with dspy.context(lm=lm_null), pytest.raises(AdapterParseError, match=r"list\[str\] \| None"):
        dspy.Predict(StrictSig)(document="doc")

    # Numeric string "2026" is rejected as invalid ISO date (not parsed as 1970-01-01).
    lm_bad_date = dspy.LM(
        "openrouter-extractions/cloudflare/clairic",
        engine=StubExtractionEngine(
            lambda _r: (
                {"tags": {"type": "list", "value": ["a"]}, "issue_date": {"type": "date", "value": "2026"}},
                {},
            )
        ),
        cache=False,
    )
    with dspy.context(lm=lm_bad_date), pytest.raises(AdapterParseError, match="Failed to parse extraction field"):
        dspy.Predict(StrictSig)(document="doc")

    # Out-of-range / non-numeric / NaN p_null with null_threshold raises AdapterParseError.
    class ThrSig(dspy.Signature):
        document: str = dspy.InputField()
        po: Extracted[str | None] = dspy.OutputField()

    lm_bad_pnull = dspy.LM(
        "openrouter-extractions/cloudflare/clairic",
        engine=StubExtractionEngine(lambda _r: ({"po": {"type": "text", "value": "X", "p_null": 1.5}}, {})),
        cache=False,
    )
    thr_predict = dspy.Predict(ThrSig)
    thr_predict.fields["po"] = {"null_threshold": 0.5}
    with dspy.context(lm=lm_bad_pnull), pytest.raises(AdapterParseError, match="p_null"):
        thr_predict(document="doc")

    adapter_thr = ExtractionAdapter(ChatAdapter(), ThrSig, native=True, field_overrides={"po": {"null_threshold": 0.5}})
    nan_resp = SimpleNamespace(
        model="cloudflare/clairic",
        provider_data={"extractions": {"answers": {"po": {"type": "text", "value": "X", "p_null": float("nan")}}}},
    )
    with pytest.raises(AdapterParseError, match="p_null"):
        adapter_thr._decode_native(nan_resp, ThrSig, adapter_thr.fields)

    # Invalid span raises AdapterParseError.
    class SpanSig(dspy.Signature):
        document: str = dspy.InputField()
        title: Extracted[str] = dspy.OutputField()

    lm_bad_span = dspy.LM(
        "openrouter-extractions/cloudflare/clairic",
        engine=StubExtractionEngine(lambda _r: ({"title": {"type": "text", "value": "Hi", "span": [10, 5]}}, {})),
        cache=False,
    )
    with dspy.context(lm=lm_bad_span), pytest.raises(AdapterParseError, match="Invalid extraction span"):
        dspy.Predict(SpanSig)(document="doc")

    # Truncated response emits a warning.
    lm_trunc = dspy.LM(
        "openrouter-extractions/cloudflare/clairic",
        engine=StubExtractionEngine(lambda _r: ({"title": {"type": "text", "value": "Hi"}}, {"truncated": True})),
        cache=False,
    )
    with dspy.context(lm=lm_trunc), caplog.at_level(logging.WARNING):
        dspy.Predict(SpanSig)(document="doc")
    assert "truncated" in caplog.text.lower()


def test_mixed_decision_extraction_rejected_nested_warns_and_invalid_field_combos():
    class MixedSig(dspy.Signature):
        document: str = dspy.InputField()
        urgent: Noul = dspy.OutputField(desc="Is this urgent?")
        invoice: Extracted[str] = dspy.OutputField()

    with dspy.context(lm=DummyLM([{}])), pytest.raises(ValueError, match="Mixing decision outputs"):
        dspy.Predict(MixedSig)(document="doc")

    # Plain signature + Predict.fields null_threshold warns on generative LMs rather than silently ignoring it.
    class PlainPoSig(dspy.Signature):
        document: str = dspy.InputField()
        po: str | None = dspy.OutputField()

    plain_predict = dspy.Predict(PlainPoSig)
    plain_predict.fields["po"] = {"null_threshold": 0.5}
    with (
        dspy.context(lm=DummyLM([{"po": None}]), adapter=JSONAdapter()),
        pytest.warns(UserWarning, match="null_threshold"),
    ):
        plain_out = plain_predict(document="doc")
    assert plain_out.po is None

    # Mixing a Decision signature with null_threshold calibration is rejected cleanly.
    class DecisionOnlySig(dspy.Signature):
        document: str = dspy.InputField()
        urgent: Noul = dspy.OutputField(desc="Is this urgent?")

    mixed_fields_predict = dspy.Predict(DecisionOnlySig)
    mixed_fields_predict.fields["urgent"] = {"null_threshold": 0.5}
    with dspy.context(lm=DummyLM([{}])), pytest.raises(ValueError, match="Mixing decision outputs"):
        mixed_fields_predict(document="doc")

    class NestedSig(dspy.Signature):
        document: str = dspy.InputField()
        items: list[Extracted[str]] = dspy.OutputField()

    with dspy.context(lm=DummyLM([{"items": '[{"value": "a"}]'}])), pytest.warns(UserWarning, match="nested output"):
        dspy.Predict(NestedSig)(document="doc")

    class IntDecimalsSig(dspy.Signature):
        document: str = dspy.InputField()
        count: Annotated[int, ExtractionField(decimals=2)] = dspy.OutputField()

    with pytest.raises(ValueError, match="cannot set decimals"):
        ExtractionAdapter(ChatAdapter(), IntDecimalsSig, native=True)

    class BadUnitSig(dspy.Signature):
        document: str = dspy.InputField()
        d: Annotated[datetime.date, ExtractionField(unit="USD")] = dspy.OutputField()

    with pytest.raises(ValueError, match="does not support unit"):
        ExtractionAdapter(ChatAdapter(), BadUnitSig, native=True)


def test_media_inputs_and_async_extraction_and_cost_guards():
    pdf_bytes = b"%PDF-1.4\n1 0 obj<<>>endobj\n%%EOF"
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16

    class PdfSig(dspy.Signature):
        document: dspy.File = dspy.InputField()
        invoice_number: str = dspy.OutputField()

    engine_pdf = StubExtractionEngine(
        lambda _r: ({"invoice_number": {"type": "text", "value": "INV-PDF"}}, {}),
        data_key="extractions",
    )
    lm_pdf = dspy.LM("openrouter-extractions/scaledown/extract", engine=engine_pdf, cache=False)
    with dspy.context(lm=lm_pdf):
        pred = dspy.Predict(PdfSig)(document=dspy.File.from_bytes(pdf_bytes, mime_type="application/pdf"))
    assert pred.invoice_number == "INV-PDF"
    assert isinstance(engine_pdf.requests[0].messages[0].parts[0], DocumentPart)

    class ImageSig(dspy.Signature):
        photo: dspy.Image = dspy.InputField()
        label: str = dspy.OutputField()

    engine_img = AsyncStubExtractionEngine(lambda _r: ({"label": {"type": "text", "value": "receipt"}}, {}))
    lm_img = dspy.LM("openrouter-extractions/cloudflare/clairic", engine=None, async_engine=engine_img, cache=False)
    import asyncio

    async def _run():
        with dspy.context(lm=lm_img):
            return await dspy.Predict(ImageSig).acall(
                photo=dspy.Image(f"data:image/png;base64,{base64.b64encode(png_bytes).decode()}")
            )

    out = asyncio.run(_run())
    assert out.label == "receipt"
    assert isinstance(engine_img.requests[0].messages[0].parts[0], ImagePart)

    # costs.py rejects NaN, inf, and negative extraction costs.
    for bad_cost in (float("nan"), float("inf"), -0.5):
        resp = SimpleNamespace(
            model="cloudflare/clairic",
            message=Message(role="assistant", parts=(DataPart(value={"a": "x"}),)),
            provider_data={"extractions": {"usage": {"cost": bad_cost}, "answers": {}}},
        )
        cost, _ = estimate_cost(resp, provider=None, requested_model="cloudflare/clairic")
        assert cost is None


def test_span_remapping_pydantic_constraints_and_reflection_parse_errors():
    # 1. Span remapping with instructions + demos: in-document span maps back to caller string,
    # while a span pointing into prepended instructions/demos becomes None.
    class SpanWithInstructionsSig(dspy.Signature):
        """Extract invoice code carefully."""

        document: str = dspy.InputField()
        code: Extracted[str] = dspy.OutputField()
        note: Extracted[str] = dspy.OutputField()

    def span_reply(req: Request):
        sent = "".join(p.text for p in req.messages[0].parts if isinstance(p, TextPart))
        doc_idx = sent.rindex("INV-99")
        return (
            {
                "code": {"type": "text", "value": "INV-99", "span": [doc_idx, doc_idx + 6]},
                "note": {"type": "text", "value": "carefully", "span": [0, 12]},  # inside Instructions:
            },
            {},
        )

    lm_span = dspy.LM("openrouter-extractions/cloudflare/clairic", engine=StubExtractionEngine(span_reply), cache=False)
    pred_span = dspy.Predict(SpanWithInstructionsSig)
    pred_span.demos = [{"document": "Ref INV-00", "code": "INV-00", "note": "demo"}]
    doc = "Ref INV-99 due"
    with dspy.context(lm=lm_span):
        out = pred_span(document=doc)
    assert out.code.span == (4, 10)
    assert doc[out.code.span[0] : out.code.span[1]] == "INV-99"
    assert out.note.span is None

    # 2. Pydantic Annotated constraints enforced on native extraction (scalar + list items).
    class ConstrainedSig(dspy.Signature):
        document: str = dspy.InputField()
        count: Annotated[int, Field(gt=0), ExtractionField(unit="items")] = dspy.OutputField()
        tags: list[Annotated[str, Field(min_length=2)]] = dspy.OutputField()

    lm_bad_count = dspy.LM(
        "openrouter-extractions/cloudflare/clairic",
        engine=StubExtractionEngine(
            lambda _r: ({"count": {"type": "number", "value": -1}, "tags": {"type": "list", "value": ["ab"]}}, {})
        ),
        cache=False,
    )
    with dspy.context(lm=lm_bad_count), pytest.raises(AdapterParseError, match="Failed to parse extraction field"):
        dspy.Predict(ConstrainedSig)(document="doc")

    lm_bad_tag = dspy.LM(
        "openrouter-extractions/cloudflare/clairic",
        engine=StubExtractionEngine(
            lambda _r: ({"count": {"type": "number", "value": 2}, "tags": {"type": "list", "value": ["x"]}}, {})
        ),
        cache=False,
    )
    with dspy.context(lm=lm_bad_tag), pytest.raises(AdapterParseError, match="Failed to parse extraction field"):
        dspy.Predict(ConstrainedSig)(document="doc")

    lm_ok = dspy.LM(
        "openrouter-extractions/cloudflare/clairic",
        engine=StubExtractionEngine(
            lambda _r: ({"count": {"type": "number", "value": 2}, "tags": {"type": "list", "value": ["ok"]}}, {})
        ),
        cache=False,
    )
    with dspy.context(lm=lm_ok):
        good = dspy.Predict(ConstrainedSig)(document="doc")
    assert good.count == 2
    assert good.tags == ["ok"]

    # Inner AfterValidator runs exactly once (not twice) for Extracted[Annotated[T, ...]] on native and generative LMs,
    # while outer constraints on Annotated[Extracted[T], Field(gt=0)] are still enforced.
    class OnceValidatorSig(dspy.Signature):
        document: str = dspy.InputField()
        bumped: Extracted[Annotated[int, AfterValidator(lambda v: v + 1)]] = dspy.OutputField()
        positive: Annotated[Extracted[int], Field(gt=0)] = dspy.OutputField()

    lm_once_native = dspy.LM(
        "openrouter-extractions/cloudflare/clairic",
        engine=StubExtractionEngine(
            lambda _r: ({"bumped": {"type": "number", "value": 10}, "positive": {"type": "number", "value": 5}}, {})
        ),
        cache=False,
    )
    with dspy.context(lm=lm_once_native):
        once_native = dspy.Predict(OnceValidatorSig)(document="doc")
    assert once_native.bumped.value == 11
    assert once_native.positive.value == 5

    lm_bad_outer = dspy.LM(
        "openrouter-extractions/cloudflare/clairic",
        engine=StubExtractionEngine(
            lambda _r: ({"bumped": {"type": "number", "value": 10}, "positive": {"type": "number", "value": -1}}, {})
        ),
        cache=False,
    )
    with dspy.context(lm=lm_bad_outer), pytest.raises(AdapterParseError, match="Failed to parse extraction field"):
        dspy.Predict(OnceValidatorSig)(document="doc")

    with dspy.context(lm=DummyLM([{"bumped": 10, "positive": 5}]), adapter=JSONAdapter()):
        once_gen = dspy.Predict(OnceValidatorSig)(document="doc")
    assert once_gen.bumped.value == 11
    assert once_gen.positive.value == 5

    # Generative extraction also enforces outer Field(gt=0) constraints (both Extracted and plain),
    # runs nullable AfterValidator once (not twice), and excludes rejected fields from parsed_result.
    with (
        dspy.context(lm=DummyLM([{"bumped": 10, "positive": -1}]), adapter=JSONAdapter()),
        pytest.raises(AdapterParseError, match="Failed to validate extraction field") as gen_err,
    ):
        dspy.Predict(OnceValidatorSig)(document="doc")
    assert set(gen_err.value.parsed_result) == {"bumped"}

    with (
        dspy.context(lm=DummyLM([{"count": -1, "tags": ["ok"]}]), adapter=JSONAdapter()),
        pytest.raises(AdapterParseError, match="Failed to validate extraction field") as plain_err,
    ):
        dspy.Predict(ConstrainedSig)(document="doc")
    assert plain_err.value.parsed_result == {"tags": ["ok"]}

    class NullableValidatorSig(dspy.Signature):
        document: str = dspy.InputField()
        count: Annotated[int | None, AfterValidator(lambda v: v + 1), ExtractionField()] = dspy.OutputField()

    with dspy.context(lm=DummyLM([{"count": 10}]), adapter=JSONAdapter()):
        assert dspy.Predict(NullableValidatorSig)(document="doc").count == 11

    # 3. Generative AdapterParseError restores original signature and wraps parsed_result for reflection.
    class ReflectionSig(dspy.Signature):
        document: str = dspy.InputField()
        invoice: Extracted[str] = dspy.OutputField()
        count: Extracted[int] = dspy.OutputField()

    class _FailingAdapter:
        def __call__(self, lm, lm_kwargs, signature, demos, inputs):
            raise AdapterParseError(
                adapter_name="ChatAdapter",
                signature=signature,
                lm_response="bad output",
                message="missing count",
                parsed_result={"invoice": "INV-1"},
            )

        async def acall(self, lm, lm_kwargs, signature, demos, inputs):
            raise AdapterParseError(
                adapter_name="ChatAdapter",
                signature=signature,
                lm_response="bad output",
                message="missing count",
                parsed_result={"invoice": "INV-1"},
            )

    ext_adapter = ExtractionAdapter(_FailingAdapter(), ReflectionSig, native=False)
    with pytest.raises(AdapterParseError) as exc_info:
        ext_adapter(DummyLM([]), {}, ReflectionSig, [], {"document": "doc"})
    assert exc_info.value.signature is ReflectionSig
    assert isinstance(exc_info.value.parsed_result["invoice"], Extracted)
    assert exc_info.value.parsed_result["invoice"].value == "INV-1"

    import asyncio

    with pytest.raises(AdapterParseError) as async_exc:
        asyncio.run(ext_adapter.acall(DummyLM([]), {}, ReflectionSig, [], {"document": "doc"}))
    assert async_exc.value.signature is ReflectionSig
    assert isinstance(async_exc.value.parsed_result["invoice"], Extracted)

    from dspy.teleprompt.bootstrap_trace import FailedPrediction, bootstrap_trace_data

    prog = dspy.Predict(ReflectionSig)
    with dspy.context(lm=DummyLM([]), adapter=_FailingAdapter()):
        traces = bootstrap_trace_data(
            program=prog,
            dataset=[dspy.Example(document="doc").with_inputs("document")],
            capture_failed_parses=True,
        )
    assert len(traces) == 1
    assert isinstance(traces[0]["prediction"], FailedPrediction)


def test_generative_chat_validation_failure_triggers_json_retry():
    """ChatAdapter JSON fallback still runs when extraction validation rejects a parsed chat output."""
    import asyncio

    class TagSig(dspy.Signature):
        document: str = dspy.InputField()
        tags: Annotated[list[Annotated[str, Field(min_length=2)]], ExtractionField()] = dspy.OutputField()

    class _ScriptedTextEngine:
        def __init__(self, texts: list[str]):
            self.texts = list(texts)
            self.calls = 0

        def complete(self, request: Request) -> Response:
            text = self.texts[self.calls]
            self.calls += 1
            return Response(
                id=f"chat-{self.calls}",
                model=request.model,
                message=Message(role="assistant", parts=(TextPart(text=text),)),
                finish_reason="stop",
                usage=Usage(input_tokens=10, output_tokens=5),
            )

    class _AsyncScriptedTextEngine(_ScriptedTextEngine):
        async def complete(self, request: Request) -> Response:
            return super().complete(request)

    invalid_chat = '[[ ## tags ## ]]\n["x"]\n\n[[ ## completed ## ]]'
    valid_json = '{"tags": ["ok"]}'
    invalid_json = '{"tags": ["x"]}'

    # Sync: chat returns ["x"] (fails min_length=2), JSON fallback returns ["ok"] and succeeds.
    sync_engine = _ScriptedTextEngine([invalid_chat, valid_json])
    sync_lm = dspy.LM("openai/gpt-4o-mini", engine=sync_engine, cache=False)
    with dspy.context(lm=sync_lm, adapter=ChatAdapter()):
        pred = dspy.Predict(TagSig)(document="doc")
    assert pred.tags == ["ok"]
    assert sync_engine.calls == 2

    # Async: same JSON fallback path succeeds in acall.
    async_engine = _AsyncScriptedTextEngine([invalid_chat, valid_json])
    async_lm = dspy.LM("openai/gpt-4o-mini", engine=_ScriptedTextEngine([]), async_engine=async_engine, cache=False)
    with dspy.context(lm=async_lm, adapter=ChatAdapter()):
        pred_async = asyncio.run(dspy.Predict(TagSig).acall(document="doc"))
    assert pred_async.tags == ["ok"]
    assert async_engine.calls == 2

    # Outer Field constraint on Extracted[int] also triggers JSON fallback.
    class PositiveSig(dspy.Signature):
        document: str = dspy.InputField()
        count: Annotated[Extracted[int], Field(gt=0)] = dspy.OutputField()

    xml_engine = _ScriptedTextEngine(["<count>-1</count>", '{"count": 5}'])
    xml_lm = dspy.LM("openai/gpt-4o-mini", engine=xml_engine, cache=False)
    with dspy.context(lm=xml_lm, adapter=XMLAdapter()):
        pred_xml = dspy.Predict(PositiveSig)(document="doc")
    assert isinstance(pred_xml.count, Extracted)
    assert pred_xml.count.value == 5
    assert xml_engine.calls == 2

    # Opting out of JSON fallback raises after the first call.
    no_fallback_engine = _ScriptedTextEngine([invalid_chat, valid_json])
    no_fallback_lm = dspy.LM("openai/gpt-4o-mini", engine=no_fallback_engine, cache=False)
    with (
        dspy.context(lm=no_fallback_lm, adapter=ChatAdapter(use_json_adapter_fallback=False)),
        pytest.raises(AdapterParseError, match="Failed to validate extraction field"),
    ):
        dspy.Predict(TagSig)(document="doc")
    assert no_fallback_engine.calls == 1

    # Structural chat failure followed by invalid JSON validation never retries JSON a second time.
    once_engine = _ScriptedTextEngine(["not markers", invalid_json, valid_json])
    once_lm = dspy.LM("openai/gpt-4o-mini", engine=once_engine, cache=False)
    with (
        dspy.context(lm=once_lm, adapter=ChatAdapter()),
        pytest.raises(AdapterParseError, match="Failed to validate extraction field"),
    ):
        dspy.Predict(TagSig)(document="doc")
    assert once_engine.calls == 2
