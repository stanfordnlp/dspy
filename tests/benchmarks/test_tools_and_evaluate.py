"""Tools, callbacks, and the Evaluate loop."""

import pydantic

import dspy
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
