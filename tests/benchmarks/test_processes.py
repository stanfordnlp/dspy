"""Work that runs in another process: importing DSPy, and the code interpreters.

Instruction counting only sees the benchmark's own process, so these are measured in wall-clock
time instead (see README.md).
"""

import subprocess
import sys

import pytest

import dspy
from dspy.primitives.local_interpreter import LocalInterpreter
from dspy.primitives.python_interpreter import PythonInterpreter
from tests.benchmarks.utils import cycling_lm

pytestmark = pytest.mark.walltime

INTERPRETERS = [
    pytest.param(LocalInterpreter, id="LocalInterpreter"),
    pytest.param(PythonInterpreter, id="PythonInterpreter", marks=pytest.mark.deno),
]


@pytest.mark.parametrize(
    "code",
    [
        pytest.param("import dspy", id="import-dspy"),
        pytest.param("import dspy; dspy.Predict('question -> answer')", id="import-and-first-Predict"),
    ],
)
def test_import(benchmark, code):
    benchmark(subprocess.run, [sys.executable, "-c", code], check=True)


@pytest.fixture
def interpreter(request):
    instance = request.param(tools={"echo": lambda text: text})
    instance.start()
    instance.execute("1")
    yield instance
    instance.shutdown()


@pytest.mark.parametrize("interpreter_cls", INTERPRETERS)
def test_boot_and_first_execute(benchmark, interpreter_cls):
    def boot():
        instance = interpreter_cls()
        try:
            instance.start()
            return instance.execute("1 + 1")
        finally:
            instance.shutdown()

    assert str(benchmark(boot)) == "2"


@pytest.mark.parametrize("interpreter", INTERPRETERS, indirect=True)
def test_execute(benchmark, interpreter):
    assert str(benchmark(interpreter.execute, "x = 41\nx + 1")) == "42"


@pytest.mark.parametrize("interpreter", INTERPRETERS, indirect=True)
def test_inject_1mb_variable(benchmark, interpreter):
    text = "a" * 1_000_000
    assert str(benchmark(interpreter.execute, "len(text)", variables={"text": text})) == "1000000"


@pytest.mark.parametrize("interpreter", INTERPRETERS, indirect=True)
def test_20_tool_calls(benchmark, interpreter):
    code = "for _ in range(20):\n    echo(text='hi')\n'ok'"
    assert benchmark(interpreter.execute, code) == "ok"


@pytest.mark.parametrize("interpreter_cls", INTERPRETERS)
def test_rlm_forward(benchmark, interpreter_cls):
    lm = cycling_lm(
        [
            {"plan": "Measure.", "code": "n = len(context)\nprint(n)"},
            {"plan": "Double.", "code": "m = n * 2\nprint(m)"},
            {"plan": "Submit.", "code": "SUBMIT(str(m))"},
        ]
    )
    rlm = dspy.RLM("context -> answer", max_iters=3, interpreter_factory=interpreter_cls)

    def call():
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            return rlm(context="hello world " * 100)

    assert benchmark(call).answer == "2400"
