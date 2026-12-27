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
    for predictor in program.predictors():  # ChainOfThought keeps its demos on the inner Predict
        predictor.demos = make_demos(n_demos)
    lm = cycling_lm([{"plan": "Recall the capital.", "answer": "Paris"}])

    def call():
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            return program(question="What is the capital of France?")

    assert benchmark(call).answer == "Paris"
    assert len(lm.history[-1]["messages"]) == 2 + 2 * n_demos  # system, demos as turns, question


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


def test_call_uncatalogued_model_through_lm_client(benchmark):
    # Pricing a model the metadata map doesn't list must not rescan the whole map on every call.
    program = dspy.Predict("question -> answer")
    lm = dspy.LM("openai/my-finetune", api_key="sk-test", cache=False)
    reply = HttpResponse(200, "OK", [], RESPONSE_BODY.replace(b"gpt-4o-mini", b"my-finetune"))

    def call():
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            return program(question="What is the capital of France?")

    with patch("dspy._vendor.lm15.providers.base.BaseProviderLM._send", return_value=reply):
        assert benchmark(call).answer == "Paris"


TOOL_CALL_BODY = b"""{"id": "r", "model": "gpt-4o-mini", "status": "completed", "output": [{"type": "function_call",
"call_id": "c1", "name": "lookup", "arguments": "{\\"city\\": \\"Paris\\"}"}]}"""


def test_native_tool_call_through_lm_client(benchmark):
    # Tools go to the provider as function schemas and come back as structured calls, not prompt text.
    program = dspy.Predict("question, tools: list[dspy.Tool] -> answer, tool_calls: dspy.ToolCalls")
    lm = dspy.LM("openai/gpt-4o-mini", api_key="[REDACTED:api-key]", cache=False)
    adapter = dspy.ChatAdapter(use_native_function_calling=True)
    tools = [dspy.Tool(fn) for fn in (lookup, add, search)]
    reply = HttpResponse(200, "OK", [], TOOL_CALL_BODY)

    def call():
        with dspy.context(lm=lm, adapter=adapter):
            return program(question="What is the capital of France?", tools=tools)

    with patch("dspy._vendor.lm15.providers.base.BaseProviderLM._send", return_value=reply):
        assert benchmark(call).tool_calls.tool_calls[0].args == {"city": "Paris"}
