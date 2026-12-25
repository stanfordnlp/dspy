"""The RLM loop's own overhead, with a fake LM and an interpreter that runs no code."""

import pytest

import dspy
from dspy.primitives.code_interpreter import FinalOutput
from dspy.primitives.repl_types import REPLHistory, REPLVariable
from tests.benchmarks.utils import cycling_lm
from tests.mock_interpreter import MockInterpreterFactory

DOCUMENT = "The quick brown fox jumps over the lazy dog. " * 23_000  # about 1 MB


def fake_execute(code, variables):
    return FinalOutput({"answer": "done"}) if "SUBMIT" in code else "x" * 2_000


@pytest.mark.parametrize(
    ("document", "iterations"),
    [("short", 3), ("1MB", 3), ("short", 10)],  # 10 iterations shows how the growing history adds cost
    ids=["short-3", "1MB-3", "short-10"],
)
def test_rlm_forward(benchmark, document, iterations):
    steps = [{"plan": f"Step {i}.", "code": f"x{i} = len(context)\nprint(x{i})"} for i in range(iterations - 1)]
    lm = cycling_lm([*steps, {"plan": "Submit.", "code": "SUBMIT('done')"}])
    rlm = dspy.RLM(
        "context, query -> answer",
        max_iters=iterations,
        interpreter_factory=MockInterpreterFactory(execute_fn=fake_execute),
    )
    context = DOCUMENT if document == "1MB" else "A short context."

    def call():
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            return rlm(context=context, query="Summarize the context.")

    result = benchmark(call)
    assert result.answer == "done"
    assert len(result.trajectory) == iterations


def test_variable_preview_of_large_input(benchmark):
    variable = benchmark(REPLVariable.from_value, "context", DOCUMENT)
    assert "context" in variable.format()


def test_format_long_repl_history(benchmark):
    history = REPLHistory()
    for i in range(50):
        history = history.append(reasoning=f"Step {i}.", code=f"x{i} = len(context)\nprint(x{i})", output="y" * 20_000)
    assert "x49" in benchmark(history.format)
