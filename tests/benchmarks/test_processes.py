"""Work that runs in another process: importing DSPy, and the code interpreters.

Instruction counting only sees the benchmark's own process, so these are measured in wall-clock
time instead (see README.md).
"""

import subprocess
import sys
import time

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


def flex_call(flex, lm):
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
        return flex(value=2)


@pytest.mark.parametrize("interpreter_cls", INTERPRETERS)
def test_flex_forward(benchmark, interpreter_cls):
    # Flex's default program runs one Predict inside a fresh interpreter on every call.
    flex = dspy.Flex("value: int -> result: int", interpreter_factory=interpreter_cls)
    assert benchmark(flex_call, flex, cycling_lm([{"result": "4"}])).result == 4


@pytest.mark.deno
def test_flex_forward_from_interpreter_pool(benchmark):
    # The pool starts interpreters ahead of need. Each round first waits, untimed, for one to be ready,
    # so this measures a pool hit; back-to-back calls would outrun the refills and measure boots.
    with dspy.InterpreterPool(PythonInterpreter, size=1) as pool:
        flex = dspy.Flex("value: int -> result: int", interpreter_factory=pool)
        lm = cycling_lm([{"result": "4"}])

        def wait_for_ready_interpreter(*_):  # receives the target's args
            deadline = time.monotonic() + 60
            while pool._ready.empty():
                assert time.monotonic() < deadline, "the pool never started an interpreter"
                time.sleep(0.01)

        result = benchmark.pedantic(flex_call, args=(flex, lm), setup=wait_for_ready_interpreter, rounds=5)
        assert result.result == 4


RLM_SCRIPT = [
    {"plan": "Measure.", "code": "n = len(context)\nprint(n)"},
    {"plan": "Double.", "code": "m = n * 2\nprint(m)"},
    {"plan": "Submit.", "code": "SUBMIT(str(m))"},
]


def rlm_call(rlm, lm):
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
        return rlm(context="hello world " * 100)


@pytest.mark.parametrize("interpreter_cls", INTERPRETERS)
def test_rlm_forward(benchmark, interpreter_cls):
    rlm = dspy.RLM("context -> answer", max_iters=3, interpreter_factory=interpreter_cls)
    assert benchmark(rlm_call, rlm, cycling_lm(RLM_SCRIPT)).answer == "2400"


@pytest.mark.deno
def test_rlm_forward_from_reusing_interpreter_pool(benchmark):
    # The pool resets the interpreter each call used and hands it to the next, so no call waits for a sandbox to boot.
    with dspy.InterpreterPool(PythonInterpreter, reuse=True) as pool:
        rlm = dspy.RLM("context -> answer", max_iters=3, interpreter_factory=pool)
        lm = cycling_lm(RLM_SCRIPT)
        rlm_call(rlm, lm)  # starts the interpreter the rounds reuse
        assert benchmark(rlm_call, rlm, lm).answer == "2400"
