"""Tools, callbacks, and the Evaluate loop."""

import pydantic
import pytest

import dspy
from dspy.evaluate.metrics import F1, answer_exact_match
from dspy.utils.callback import BaseCallback
from tests.benchmarks.utils import cycling_lm


class Address(pydantic.BaseModel):
    street: str
    city: str
    zip_code: str | None = None


def book_trip(destination: Address, nights: int, travelers: list[str], refundable: bool = False) -> str:
    """Book a hotel stay for a group of travelers."""
    return f"Booked {nights} nights in {destination.city}."


def test_build_tool(benchmark):
    tool = benchmark(dspy.Tool, book_trip)
    assert set(tool.args) == {"destination", "nights", "travelers", "refundable"}


def test_call_scalar_tool(benchmark):
    def convert(amount: float, rate: float, digits: int) -> float:
        return round(amount * rate, digits)

    assert benchmark(dspy.Tool(convert), amount=15.0, rate=1.25, digits=2) == 18.75


def test_tool_as_function_schema(benchmark):
    tool = dspy.Tool(book_trip)
    assert benchmark(tool.as_function_tool) is not None


class Recorder(BaseCallback):
    def on_module_start(self, call_id, instance, inputs):
        pass

    def on_module_end(self, call_id, outputs, exception=None):
        pass

    def on_lm_start(self, call_id, instance, inputs):
        pass

    def on_lm_end(self, call_id, outputs, exception=None):
        pass

    def on_adapter_format_start(self, call_id, instance, inputs):
        pass

    def on_adapter_format_end(self, call_id, outputs, exception=None):
        pass


def test_call_with_five_callbacks(benchmark):
    program = dspy.Predict("question -> answer")
    lm = cycling_lm([{"answer": "Paris"}])

    def call():
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter(), callbacks=[Recorder() for _ in range(5)]):
            return program(question="What is the capital of France?")

    assert benchmark(call).answer == "Paris"


def token_f1(example, prediction):
    return F1(prediction.answer, example.answer)


@pytest.mark.parametrize("metric", [answer_exact_match, token_f1], ids=["exact-match", "token-f1"])
def test_builtin_metric_100_examples(benchmark, metric):
    # Both normalize Unicode, case, punctuation, and articles before comparing against every reference.
    examples = [dspy.Example(question="Q?", answer=[f"The Eiffel Tower in Paris, {i}", "Paris"]) for i in range(100)]
    predictions = [dspy.Prediction(answer=f"the Eiffel tower in Paris {i}.") for i in range(100)]
    scores = benchmark(lambda: [metric(e, p) for e, p in zip(examples, predictions, strict=True)])
    assert all(scores)


def test_evaluate_100_examples(benchmark):
    devset = [dspy.Example(question=f"Question {i}?", answer="Paris").with_inputs("question") for i in range(100)]
    program = dspy.Predict("question -> answer")
    lm = cycling_lm([{"answer": "Paris"}])
    evaluate = dspy.Evaluate(
        devset=devset,
        metric=lambda example, prediction, trace=None: example.answer == prediction.answer,
        num_threads=1,
        display_progress=False,
    )

    def run():
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            return evaluate(program)

    assert benchmark(run).score == 100.0


def test_evaluate_threads_inside_track_usage(benchmark):
    # Each worker gets its own copy of the enclosing tracker, which already holds earlier usage.
    devset = [dspy.Example(question=f"Question {i}?", answer="Paris").with_inputs("question") for i in range(100)]
    program = dspy.Predict("question -> answer")
    lm = cycling_lm([{"answer": "Paris"}])
    evaluate = dspy.Evaluate(
        devset=devset,
        metric=lambda example, prediction, trace=None: example.answer == prediction.answer,
        num_threads=2,
        display_progress=False,
    )

    def run():
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()), dspy.track_usage() as tracker:
            for _ in range(1000):
                tracker.add_usage("openai/gpt-4o-mini", {"prompt_tokens": 10, "completion_tokens": 5})
            return evaluate(program)

    assert benchmark(run).score == 100.0


def test_evaluate_local_batch(benchmark):
    # Keep each prediction cheap so the cost of tracking progress is visible.
    class Parity(dspy.Module):
        def forward(self, number):
            return dspy.Prediction(even=number % 2 == 0)

    evaluate = dspy.Evaluate(
        devset=[dspy.Example(number=i).with_inputs("number") for i in range(1000)],
        metric=lambda example, prediction: prediction.even,
        num_threads=1,
        display_progress=False,
    )
    result = benchmark(evaluate, Parity())
    assert result.score == 50.0
    assert len(result.results) == 1000
