"""Formatting prompts and parsing LM responses."""

import pytest

import dspy
from tests.benchmarks.utils import make_demos


class QA(dspy.Signature):
    """Answer the question."""

    question: str = dspy.InputField()
    history: dspy.History = dspy.InputField()
    answer: str = dspy.OutputField()


ADAPTERS = [dspy.ChatAdapter, dspy.JSONAdapter, dspy.XMLAdapter]


def history(turns):
    return dspy.History(messages=[{"question": f"Question {i}?", "answer": f"Answer {i}."} for i in range(turns)])


@pytest.mark.parametrize(("n_demos", "turns"), [(0, 0), (16, 0), (0, 50)], ids=["plain", "16-demos", "50-turn-history"])
@pytest.mark.parametrize("adapter_cls", ADAPTERS, ids=lambda cls: cls.__name__)
def test_format(benchmark, adapter_cls, n_demos, turns):
    adapter = adapter_cls()
    demos = make_demos(n_demos)
    inputs = {"question": "What is the capital of France?", "history": history(turns)}
    prompt = benchmark(adapter.format, QA, demos, inputs)
    assert len(prompt.messages) >= 1 + 2 * (n_demos + turns)


COMPLETIONS = {
    dspy.ChatAdapter: "[[ ## answer ## ]]\nParis is the capital of France.\n\n[[ ## completed ## ]]",
    dspy.JSONAdapter: '{"answer": "Paris is the capital of France."}',
    dspy.XMLAdapter: "<answer>Paris is the capital of France.</answer>",
}


@pytest.mark.parametrize("adapter_cls", ADAPTERS, ids=lambda cls: cls.__name__)
def test_parse(benchmark, adapter_cls):
    adapter = adapter_cls()
    parsed = benchmark(adapter.parse, QA, COMPLETIONS[adapter_cls])
    assert parsed["answer"] == "Paris is the capital of France."
