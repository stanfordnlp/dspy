"""Building signatures and modules, and calling them with a fake LM."""

from unittest.mock import patch

import pytest

import dspy
from dspy._vendor.lm15.providers.base import HttpResponse
from tests.benchmarks.utils import cycling_lm, make_demos


def test_parse_string_signature(benchmark):
    signature = benchmark(dspy.Signature, "question: str, context: list[str] -> answer: str, confidence: float")
    assert list(signature.output_fields) == ["answer", "confidence"]


def test_build_class_signature(benchmark):
    def build():
        class Answer(dspy.Signature):
            """Answer the question using the context."""

            question: str = dspy.InputField()
            context: list[str] = dspy.InputField(desc="Relevant passages")
            answer: str = dspy.OutputField()
            confidence: float = dspy.OutputField(ge=0, le=1)

        return Answer

    assert "confidence" in benchmark(build).output_fields


def lookup(city: str) -> str:
    """Look up facts about a city."""
    return f"{city} is a city."


def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def search(query: str, k: int = 3) -> list[str]:
    """Search the web."""
    return [query] * k


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: dspy.Predict("question -> answer"), id="Predict"),
        pytest.param(lambda: dspy.ChainOfThought("question -> answer"), id="ChainOfThought"),
        pytest.param(lambda: dspy.ReAct("question -> answer", tools=[lookup, add, search]), id="ReAct-3-tools"),
    ],
)
def test_construct_module(benchmark, build):
    assert benchmark(build).parameters()


@pytest.mark.parametrize("n_demos", [0, 16])
@pytest.mark.parametrize("module", [dspy.Predict, dspy.ChainOfThought])
def test_call_with_fake_lm(benchmark, module, n_demos):
    program = module("question -> answer")
    program.demos = make_demos(n_demos)
    lm = cycling_lm([{"plan": "Recall the capital.", "answer": "Paris"}])

    def call():
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            return program(question="What is the capital of France?")

    assert benchmark(call).answer == "Paris"


def test_react_three_steps(benchmark):
    program = dspy.ReAct("question -> answer", tools=[lookup, add, search], max_iters=5)
    def step(thought, name, args):
        return {"next_thought": thought, "tool_calls": dspy.ToolCalls.from_dict_list([{"name": name, "args": args}])}

    responses = [
        step("Look it up.", "lookup", {"city": "Paris"}),
        step("Add.", "add", {"a": 1, "b": 2}),
        step("Done.", "submit", {"answer": "Paris"}),
    ]
    lm = cycling_lm(responses)

    def call():
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            return program(question="What is the capital of France?")

    assert benchmark(call).answer == "Paris"


RESPONSE_BODY = b"""{"id": "r", "model": "gpt-4o-mini", "status": "completed", "output": [{"type": "message",
"role": "assistant", "content": [{"type": "output_text", "text": "[[ ## answer ## ]]\\nParis\\n\\n[[ ## completed ## ]]"}]}]}"""


@pytest.mark.parametrize("cached", [True, False], ids=["cache-hit", "cache-miss"])
def test_call_through_lm_client(benchmark, cached):
    # Runs the real LM client against a mocked HTTP response: request building, cache lookup,
    # response parsing, and history, without the network.
    program = dspy.Predict("question -> answer")
    lm = dspy.LM("openai/gpt-4o-mini", api_key="sk-test", cache=cached)
    reply = HttpResponse(200, "OK", [], RESPONSE_BODY)

    def call():
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            return program(question="What is the capital of France?")

    with patch("dspy._vendor.lm15.providers.base.BaseProviderLM._send", return_value=reply):
        call()  # primes the cache for the cache-hit case
        assert benchmark(call).answer == "Paris"
