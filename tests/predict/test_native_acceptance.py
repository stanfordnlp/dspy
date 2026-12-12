import asyncio
import json
from io import StringIO

import pytest

import dspy
from dspy.clients import _native_reuse as reuse
from dspy.clients.engines._source_evidence import _ReplayConsistencyError
from dspy.predict.aggregation import majority
from dspy.primitives.native_record import _NATIVE_RECORD_KEY as KEY
from dspy.teleprompt.bootstrap_finetune import build_call_data_from_trace
from tests.clients.test_lm_engine_execution import native_transport
from tests.clients.test_native_gemini_writer_preview import MODEL
from tests.clients.test_native_replay_execution import NOTE, _authorize, _HistoryTurn, _observe_prepare, _reply
from tests.predict.test_native_prediction import run_prediction, signed
from tests.test_utils.engines import recording_lm

QUESTION = "What is 6 * 7?"
OPAQUE = "task8-opaque-selected"
CREDENTIAL = "task8-fake-credential"


def test_derived_values_do_not_transfer_native_provenance():
    pred = run_prediction()
    source = pred.completions[1]
    inputs = {"question": "First"}
    record = source.to_history_entry(inputs=inputs)[KEY]
    assert record.message.parts[0].continuation[0].data["synthetic"] == "b"
    assert pred.to_history_entry(inputs=inputs)[KEY].message.parts[0].continuation[0].data["synthetic"] == "a"
    assert dict(source) == {**source} == {"answer": {"nested": [1]}}
    voted = majority(pred, normalize=lambda answer: tuple(answer["nested"]), field="answer")
    assert type(voted) is dspy.Prediction and len(voted.completions) == 1
    derived = (
        source.copy(),
        source.copy(answer=source.answer),
        source.copy(answer={"nested": [1]}),
        source.copy(answer={"nested": [2]}),
        source.without("answer"),
        source.with_inputs("answer"),
        source.with_inputs("answer").labels(),
        dspy.Prediction(**source),
        dspy.Prediction.from_completions([dict(source)]),
        voted,
    )
    for item in derived:
        if isinstance(item, dspy.Prediction):
            assert KEY not in item.to_history_entry(inputs=inputs)
        else:
            assert KEY not in dict(item) and type(item) is dspy.Example
    assert dict(derived[1]) == dict(derived[2]) == dict(source) == dict(voted)
    derived[0].answer["nested"].append(2)
    assert source.answer == {"nested": [1, 2]}  # existing public shallow copy
    assert KEY not in source.to_history_entry(inputs=inputs)
    assert record.is_intact() and record.parsed_snapshot == {"answer": {"nested": [1]}}
    with dspy.context(lm=recording_lm([signed('{"nested": [3]}', "new")]), adapter=dspy.ChatAdapter()):
        output = dspy.Predict("question -> answer: dict")(question="new")
    assert output.answer == {"nested": [3]}


@pytest.mark.asyncio
async def test_trace_bootstrap_and_training_use_public_fields():
    async def invoke(marker):
        trace = []
        lm = recording_lm([signed("same", marker)])
        predictor = dspy.Predict("question -> answer")
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter(), trace=trace):
            result = await predictor.acall(question=QUESTION)
        return result, trace

    results = await asyncio.gather(invoke("PRIVATE-TRACE-FIRST"), invoke("PRIVATE-TRACE-SECOND"))
    for (pred, trace), marker in zip(results, ("PRIVATE-TRACE-FIRST", "PRIVATE-TRACE-SECOND"), strict=True):
        assert trace[0][2] is pred
        record = pred.to_history_entry(inputs={"question": QUESTION})[KEY]
        assert record.message.parts[0].continuation[0].data["synthetic"] == marker
        assert marker not in repr(trace) and KEY not in dict(pred)
        data = build_call_data_from_trace(trace, 0, dspy.ChatAdapter())
        assert data["messages"][-1]["role"] == "assistant" and "same" in data["messages"][-1]["content"]
        assert marker not in json.dumps(data) and KEY not in json.dumps(data)
        with pytest.raises(NotImplementedError):
            build_call_data_from_trace(trace, 0, dspy.JSONAdapter())

    base = dspy.Predict("question -> answer")
    bootstrap = dspy.BootstrapFewShot()
    bootstrap.teacher = base
    bootstrap.predictor2name = {id(base): "predict"}
    bootstrap.name2traces = {"predict": []}
    demo_marker = "PRIVATE-BOOTSTRAP"
    with dspy.context(
        lm=recording_lm([signed("same", demo_marker), signed("next", "OTHER")]), adapter=dspy.ChatAdapter()
    ):
        assert bootstrap._bootstrap_one_example(dspy.Example(question=QUESTION, answer="same").with_inputs("question"))
        base.demos = bootstrap.name2traces["predict"]
        assert dict(base.demos[0]) == {"augmented": True, "question": QUESTION, "answer": "same"}
        assert base(question="new question").answer == "next"
    for adapter in (dspy.ChatAdapter(), dspy.JSONAdapter()):
        formatted = adapter.format(base.signature, base.demos, {"question": "new question"})
        assert "same" in repr(formatted) and demo_marker not in repr(formatted) and KEY not in repr(formatted)
    assert demo_marker not in json.dumps(base.dump_state(), default=str)


def test_plan_collision_keeps_selected_demos_and_training_public():
    text = "[[ ## plan_2 ## ]]\nworking\n[[ ## answer ## ]]\ndone\n[[ ## completed ## ]]"
    from dataclasses import replace

    from tests.test_utils.engines import make_response

    source = signed("unused", "PRIVATE-PLAN-COLLISION")
    reply = replace(
        source,
        message=replace(
            source.message,
            parts=(
                source.message.parts[0],
                *make_response(text).message.parts,
            ),
        ),
    )
    lm = recording_lm([reply])
    program = dspy.ChainOfThought(dspy.Signature("question, plan -> answer"))
    adapter = dspy.ChatAdapter()
    trace = []
    inputs = {"question": "First", "plan": "application plan"}
    with dspy.context(lm=lm, adapter=adapter, trace=trace):
        result = program(**inputs, config={"reasoning_effort": "none"})
    selected = result.completions[0]
    assert selected.reasoning.content == "working"
    assert selected.to_history_entry(inputs=inputs)[KEY].is_intact()
    # Request repr can omit fields. Inspect the existing typed serializer.
    from dspy._vendor.lm15.serde import request_to_dict

    inferred = json.dumps(request_to_dict(lm.engine.requests[0]))
    assert "plan_2" in inferred and "application plan" in inferred
    predictor, _, _ = trace[-1]
    demo = {**inputs, **selected}
    formatted = adapter.format_demos(predictor.signature, [demo])
    data = build_call_data_from_trace(trace, len(trace) - 1, adapter)
    plain = dspy.Prediction(**selected)
    assert formatted == adapter.format_demos(predictor.signature, [{**inputs, **plain}])
    assert data == adapter.format_finetune_data(predictor.signature, [], inputs, plain)
    for body in (json.dumps(data), repr(formatted), inferred):
        assert "application plan" in body and "PRIVATE-PLAN-COLLISION" not in body and KEY not in body


@pytest.mark.parametrize("index", [0, 1])
def test_selected_completion_wire_and_history_diagnostics(monkeypatch, caplog, capsys, index):
    states = [
        [
            {"text": "", "thought": True, "thoughtSignature": f"{OPAQUE}-thinking-{i}"},
            {"text": NOTE, "thoughtSignature": f"{OPAQUE}-text-{i}"},
        ]
        for i in range(2)
    ]
    transport = native_transport(
        monkeypatch, [_reply(parts) for parts in states] + [_reply([{"text": NOTE}]) for _ in range(6)]
    )
    lm = dspy.LM(MODEL, engine="lm15", api_key=CREDENTIAL, cache=False, num_retries=0)
    program = dspy.Predict(_HistoryTurn)
    calls = _observe_prepare(monkeypatch)
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
        prediction = program(question=QUESTION, prior=dspy.History(messages=[]), config={"n": 2})
        selected = prediction.completions[index]
        ordinary_entry = {"question": QUESTION, **selected}
        native_entry = selected.to_history_entry(inputs={"question": QUESTION})
        assert KEY not in ordinary_entry and native_entry[KEY].is_intact()
        encoded = dspy.History(messages=[native_entry]).model_dump_json()
        restored = dspy.History.model_validate_json(encoded)
        with monkeypatch.context() as policy:
            _authorize(policy)
            kwargs = {"question": f"Follow-up mentioning {OPAQUE} as public text", "config": {"temperature": 0.4}}
            ordinary = program(prior=dspy.History(messages=[ordinary_entry]), **kwargs)
            replayed = program(prior=restored, **kwargs)
            malformed = json.loads(encoded)["messages"][0]
            malformed[KEY].update(version=999, opaque="PRIVATE-MALFORMED")
            assert program(prior=dspy.History(messages=[malformed]), **kwargs).note == ordinary.note == replayed.note
            assert calls[-3]._replay_binding is calls[-1]._replay_binding is None
            assert calls[-2]._replay_binding.selected == {0}
            baseline, actual, fallback = [json.loads(r.body) for r in transport.requests[2:]]
            assert baseline == fallback
            rows = baseline["contents"]
            (ordinal,) = [i for i, row in enumerate(rows) if row["role"] == "model"]
            assert actual == {
                **baseline,
                "contents": [*rows[:ordinal], {"role": "model", "parts": states[index]}, *rows[ordinal + 1 :]],
            }
            assert actual["generationConfig"]["temperature"] == 0.4
            out = StringIO()
            lm.inspect_history(n=2, file=out)
            assert "Assistant message" in out.getvalue() and "checking" in out.getvalue()
            assert kwargs["question"] in out.getvalue()
            assert states[index][0]["thoughtSignature"] not in out.getvalue()
            assert states[index][1]["thoughtSignature"] not in out.getvalue()
            assert states[index][0]["thoughtSignature"] in repr(lm.history[-2]["messages"])
            edited_output = dspy.History.model_validate_json(encoded)
            edited_output.messages[0]["note"] = "edited output"
            edits = [
                (selected.to_history_entry(inputs={"question": "edited input"}), "edited input"),
                (edited_output.messages[0], "edited output"),
                ({**native_entry, "question": "edited History"}, "edited History"),
            ]
            for entry, edited in edits:
                assert program(prior=dspy.History(messages=[entry]), **kwargs).note == "checking"
                assert calls[-1]._replay_binding is None
                content = json.loads(transport.requests[-1].body)["contents"]
                assert edited in json.dumps(content)
                assert all(part["thoughtSignature"] not in json.dumps(content) for part in states[index])

        assert not reuse._REPORTING_BRANCHES and not reuse._MODEL_RULES

    diagnostics = caplog.text + "".join(capsys.readouterr()) + out.getvalue()
    for secret in (
        states[index][0]["thoughtSignature"],
        states[index][1]["thoughtSignature"],
        CREDENTIAL,
        "PRIVATE-MALFORMED",
        KEY,
    ):
        assert secret not in diagnostics
    assert OPAQUE not in str(_ReplayConsistencyError("target"))


@pytest.mark.parametrize("document", [dspy.History, dspy.Prediction.to_history_entry])
def test_public_doc_examples_execute(document):
    import doctest

    class ExampleTurn(dspy.Signature):
        question: str = dspy.InputField()
        prior: dspy.History = dspy.InputField()
        answer: str = dspy.OutputField()

    parser = doctest.DocTestParser()
    case = parser.get_doctest(
        document.__doc__,
        {"dspy": dspy, "predict": dspy.Predict(ExampleTurn)},
        document.__name__,
        None,
        0,
    )
    lm = recording_lm([signed("42", "docs-source"), signed("42", "docs-follow-up")])
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
        result = doctest.DocTestRunner().run(case, clear_globs=False)
    assert result.failed == 0 and result.attempted >= 5
    assert case.globs["entry"][KEY].is_intact()
    if document is dspy.History:
        assert case.globs["restored"].messages[0][KEY].is_intact()


def test_selected_replay_parse_failure_keeps_opaque_state_out_of_diagnostics(monkeypatch, caplog, capsys):
    from dspy.utils.exceptions import AdapterParseError

    sentinel = "TASK8-PARSE-OPAQUE"
    transport = native_transport(
        monkeypatch,
        [
            _reply([{"text": NOTE, "thoughtSignature": sentinel}]),
            _reply([{"text": "unparseable follow-up", "thoughtSignature": sentinel + "-response"}]),
            _reply([{"text": "also unparseable", "thoughtSignature": sentinel + "-fallback"}]),
        ],
    )
    lm = dspy.LM(MODEL, engine="lm15", api_key=CREDENTIAL, cache=False, num_retries=0)
    predict = dspy.Predict(_HistoryTurn)
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
        first = predict(question=QUESTION, prior=dspy.History(messages=[]))
        previous = dspy.History(messages=[first.to_history_entry(inputs={"question": QUESTION})])
        with monkeypatch.context() as policy:
            _authorize(policy)
            with pytest.raises(AdapterParseError) as exc:
                predict(question="follow-up", prior=previous)
    assert len(transport.requests) == 3
    assert all(sentinel.encode() in req.body for req in transport.requests[1:])
    assert sentinel not in (str(exc.value) + caplog.text + "".join(capsys.readouterr()))
    assert CREDENTIAL not in str(exc.value)
    assert not reuse._REPORTING_BRANCHES and not reuse._MODEL_RULES
