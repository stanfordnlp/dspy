import pytest

import dspy
from dspy.predict.predict import Predict
from dspy.predict.refine import Refine
from dspy.primitives.prediction import Prediction
from dspy.utils.dummies import DummyLM


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("reasoning_type", [dspy.Reasoning, str])
def test_refine_feedback_preserves_reasoning(native, reasoning_type):
    from dspy.lm15 import Message, Response, TextPart, ThinkingPart, Usage

    feedback = []
    answers = iter(["wrong", "correct"])

    class Engine:
        supports_reasoning = native

        def complete(self, request):
            if "program_trajectory" in request.system:
                feedback.append("\n".join(message.text for message in request.messages))
                text = '[[ ## discussion ## ]]\nFix division\n[[ ## advice ## ]]\n{"predict": "Divide by three"}'
                parts = []
            else:
                reasoning = "used-seven-instead-of-three"
                name = "plan" if "[[ ## plan ## ]]" in request.system else "reasoning"
                text = f"[[ ## {name} ## ]]\n{reasoning}\n" if f"[[ ## {name} ## ]]" in request.system else ""
                text += f"[[ ## answer ## ]]\n{next(answers)}"
                parts = [ThinkingPart(reasoning)] if native else []
            return Response(None, request.model, Message.assistant(parts + [TextPart(text)]), "stop", Usage())

    cot = dspy.ChainOfThought("question -> answer", rationale_field_type=reasoning_type)
    lm = dspy.LM("custom/refine", engine=Engine(), cache=False)
    trace = []
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter(use_json_adapter_fallback=False), trace=trace):
        result = dspy.Refine(cot, N=2, reward_fn=lambda _, p: float(p.answer == "correct"), threshold=1)(
            question="Divide 21 by 3"
        )
    assert result.answer == "correct"
    assert len(feedback) == 1
    assert len(trace) == 1
    assert trace[0][2] is result
    # Both the trace and final program output must retain the failed reasoning.
    assert feedback[0].count("used-seven-instead-of-three") == 2


class DummyModule(dspy.Module):
    def __init__(self, signature, forward_fn):
        super().__init__()
        self.predictor = Predict(signature)
        self.forward_fn = forward_fn

    def forward(self, **kwargs) -> Prediction:
        return self.forward_fn(self, **kwargs)


def test_refine_forward_success_first_attempt():
    lm = DummyLM([{"answer": "Brussels"}, {"answer": "City of Brussels"}, {"answer": "Brussels"}])
    dspy.configure(lm=lm)
    module_call_count = [0]

    def count_calls(self, **kwargs):
        module_call_count[0] += 1
        return self.predictor(**kwargs)

    reward_call_count = [0]

    def reward_fn(kwargs, pred: Prediction) -> float:
        reward_call_count[0] += 1
        # The answer should always be one word.
        return 1.0 if len(pred.answer) == 1 else 0.0

    predict = DummyModule("question -> answer", count_calls)

    refine = Refine(module=predict, N=3, reward_fn=reward_fn, threshold=1.0)
    result = refine(question="What is the capital of Belgium?")

    assert result.answer == "Brussels", "Result should be `Brussels`"
    assert reward_call_count[0] > 0, "Reward function should have been called"
    assert module_call_count[0] == 3, (
        "Module should have been called exactly 3 times, but was called %d times" % module_call_count[0]
    )


@pytest.mark.parametrize("wrapper", [Refine, dspy.BestOfN])
def test_winning_trace_names_the_module_predictors(wrapper):
    class Program(dspy.Module):
        def __init__(self):
            self.first = Predict("question -> answer")
            self.second = self.first.deepcopy()

        def forward(self, question):
            attempt = self.get_lm().kwargs["rollout_id"]
            answer = self.first(question=f"{question} attempt {attempt}").answer
            return self.second(question=answer)

    program = Program()
    answers = {
        "attempt 0": {"answer": "wrong"},
        "attempt 1": {"answer": "right"},
        "wrong": {"answer": "no"},
        "right": {"answer": "yes"},
    }
    program.set_lm(DummyLM(answers))
    run = wrapper(module=program, N=2, reward_fn=lambda _, p: float(p.answer == "yes"), threshold=1.0)
    with dspy.context(trace=[], lm=DummyLM([{"discussion": "retry", "advice": {}}])):
        assert run(question="Ready?").answer == "yes"
        calls = [(p, out.answer) for p, _, out in dspy.settings.trace if "answer" in out]
        assert calls == [(program.first, "right"), (program.second, "yes")]


def test_refine_module_default_fail_count():
    lm = DummyLM([{"answer": "Brussels"}, {"answer": "City of Brussels"}, {"answer": "Brussels"}])
    dspy.configure(lm=lm)

    def always_raise(self, **kwargs):
        raise ValueError("Deliberately failing")

    predict = DummyModule("question -> answer", always_raise)

    refine = Refine(module=predict, N=3, reward_fn=lambda _, __: 1.0, threshold=0.0)
    with pytest.raises(ValueError):
        refine(question="What is the capital of Belgium?")


def test_refine_module_custom_fail_count():
    lm = DummyLM([{"answer": "Brussels"}, {"answer": "City of Brussels"}, {"answer": "Brussels"}])
    dspy.configure(lm=lm)
    module_call_count = [0]

    def raise_on_second_call(self, **kwargs):
        if module_call_count[0] < 2:
            module_call_count[0] += 1
            raise ValueError("Deliberately failing")
        return self.predictor(**kwargs)

    predict = DummyModule("question -> answer", raise_on_second_call)

    refine = Refine(module=predict, N=3, reward_fn=lambda _, __: 1.0, threshold=0.0, fail_count=1)
    with pytest.raises(ValueError):
        refine(question="What is the capital of Belgium?")
    assert module_call_count[0] == 2, (
        "Module should have been called exactly 2 times, but was called %d times" % module_call_count[0]
    )


def test_refine_reads_source_of_notebook_defined_module():
    # Notebook cells are compiled from cached source, and their module has no file.
    import linecache

    source = "import dspy\n\nclass CellModule(dspy.Module):\n    def forward(self, question):\n        return question\n"
    filename = "<ipython-input-1-cell>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = {"__name__": "__notebook_cell__"}
    exec(compile(source, filename, "exec"), namespace)

    refine = dspy.Refine(namespace["CellModule"](), N=1, reward_fn=lambda args, pred: 1.0, threshold=1.0)
    assert refine.module_code.startswith("class CellModule(dspy.Module):")
