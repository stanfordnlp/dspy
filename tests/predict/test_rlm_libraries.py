"""dspy.RLM with ``libraries``: REPL code imports them, the action prompt says how, and a REPL that cannot have them
fails rather than running without them."""

import cloudpickle
import pytest

import dspy
from dspy.predict.rlm import RLM
from dspy.primitives.code_interpreter import CodeInterpreterError, FinalOutput
from dspy.primitives.local_interpreter import LocalInterpreter
from dspy.primitives.prediction import Prediction
from dspy.primitives.sandbox_bundle import SandboxBundleError
from tests.mock_interpreter import MockInterpreterFactory


def _recording(code: str):
    """A scripted action predictor that records the signature RLM hands each call."""
    seen = []

    class Recording:
        def __call__(self, signature=None, **kwargs):
            seen.append(signature)
            return Prediction(reasoning="Done", code=code)

        async def acall(self, signature=None, **kwargs):
            return self(signature=signature, **kwargs)

    return Recording(), seen


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(LocalInterpreter, id="local"),
        pytest.param(dspy.PythonInterpreter, marks=pytest.mark.deno, id="deno"),  # run by CI's Deno job
    ],
)
def test_repl_code_imports_the_libraries_and_the_prompt_says_how(shop, factory):
    # flexshop is on this process's path only: neither the isolated local worker nor the sandbox has it otherwise.
    rlm = RLM("country -> rate: float", max_iters=1, interpreter_factory=factory, libraries=[shop, shop.vat_rate])
    rlm.generate_action, seen = _recording("from flexshop import vat_rate\nSUBMIT(vat_rate(country))")

    assert rlm(country="FR").rate == 0.2
    assert "Libraries the code may import:\nimport flexshop\nfrom flexshop.vat import vat_rate\n" in seen[0].instructions


def test_a_sandbox_that_cannot_have_the_libraries_fails_the_call():
    class Unprepared(MockInterpreterFactory):
        """Interpreters whose sandbox cannot be prepared with the libraries."""

        def __call__(self):
            interpreter = super().__call__()

            def provide_dspy():
                raise SandboxBundleError("flexshop_x cannot be imported in this environment, so the sandbox cannot have it.")

            interpreter.provide_dspy = provide_dspy
            return interpreter

    rlm = RLM("query -> answer", max_iters=1, interpreter_factory=Unprepared(), libraries=["json"])
    rlm.generate_action, _ = _recording('SUBMIT("42")')
    with pytest.raises(SandboxBundleError, match="the sandbox cannot have it"):
        rlm(query="q")

    factory = Unprepared(execute_fn=lambda code, variables: FinalOutput({"answer": "42"}))
    plain = RLM("query -> answer", max_iters=1, interpreter_factory=factory)  # as before: no sub-agents, but it runs
    plain.generate_action, seen = _recording('SUBMIT("42")')
    assert plain(query="q").answer == "42"
    assert "Libraries the code may import" not in seen[0].instructions


def test_a_runtime_that_cannot_host_dspy_still_runs_code_that_imports_the_libraries():
    from dspy.primitives import facade

    def execute(code, variables):
        if code == facade.BOOTSTRAP:  # a restricted compiler, which has the libraries in its own environment
            raise SyntaxError('"__dspy_bootstrap" is an invalid variable name')
        return FinalOutput({"answer": "42"})

    rlm = RLM("query -> answer", max_iters=1, interpreter_factory=MockInterpreterFactory(execute_fn=execute), libraries=["json"])
    rlm.generate_action, seen = _recording('import json\nSUBMIT("42")')
    assert rlm(query="q").answer == "42"
    assert "Libraries the code may import:\nimport json\n" in seen[0].instructions


def test_an_interpreter_that_refuses_the_libraries_fails_the_call():
    class Started(MockInterpreterFactory):
        def __call__(self):
            interpreter = super().__call__()

            def provide(libraries):
                raise CodeInterpreterError("This interpreter started without json.")

            interpreter.provide = provide
            return interpreter

    rlm = RLM("query -> answer", max_iters=1, interpreter_factory=Started(), libraries=["json"])
    rlm.generate_action, _ = _recording('SUBMIT("42")')
    with pytest.raises(CodeInterpreterError, match="started without json"):
        rlm(query="q")


def test_libraries_are_not_a_predictor_of_the_rlm(shop):
    rlm = RLM("query -> answer", libraries=[shop])
    assert rlm.libraries == dspy.Libraries(["flexshop"])
    assert [name for name, _ in rlm.named_predictors()] == ["generate_action", "extract"]


def test_an_rlm_pickled_before_it_had_libraries_still_runs():
    rlm = RLM("q -> a", max_iters=1, interpreter_factory=MockInterpreterFactory([FinalOutput({"a": "done"})]))
    del rlm.__dict__["libraries"]  # as an older DSPy pickled it
    restored = cloudpickle.loads(cloudpickle.dumps(rlm))
    restored.generate_action, _ = _recording("SUBMIT('done')")
    assert restored(q="?").a == "done"


def test_an_input_or_tool_named_like_a_library_is_refused(shop):
    def flexshop(order: str) -> str:
        """Look up an order."""

    for signature, tools in (("flexshop -> rate", None), ("order -> rate", [flexshop])):
        with pytest.raises(ValueError, match="flexshop: an input field or tool has the name of a library"):
            dspy.RLM(signature, tools=tools, libraries=[shop])
    dspy.RLM("vat_rate -> rate", libraries=[shop])
    with pytest.raises(ValueError, match="vat_rate: an input field or tool"):
        dspy.RLM("vat_rate -> rate", libraries=[shop.vat_rate])
