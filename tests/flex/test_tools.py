"""dspy.Flex accepts tools, hands them to the underlying RLM baseline, exposes them to the
GEPA code proposer, and round-trips them through save/load.

State saves the names of tools, which loading checks against those supplied at construction before
binding the saved source, and the named LMs, which loading restores.

Flex runs its code through an interpreter (no in-process mode), so tests that only inspect
``module_src`` / context use a MockInterpreter (Deno-free), while tests that bind-and-run
generated code are marked ``deno_required``.
"""

from __future__ import annotations

import re
import shutil
import textwrap
from unittest.mock import Mock

import pytest

import dspy
from dspy.predict.flex import Flex
from dspy.predict.flex.primitives_doc import PRIMITIVES_CATALOG
from dspy.primitives.code_interpreter import CodeInterpreterError
from dspy.teleprompt.gepa.gepa_flex_utils import CodeProposalSignature
from dspy.teleprompt.gepa.gepa_utils import DspyAdapter
from dspy.utils.dummies import DummyLM
from dspy.utils.exceptions import ContextWindowExceededError, LMAuthError
from tests.flex.test_flex_interpreter import _ExecInterpreter
from tests.mock_interpreter import MockInterpreter
from tests.test_utils.engines import failing_lm

deno_required = pytest.mark.skipif(shutil.which("deno") is None, reason="Deno is not installed")


def shout(text: str) -> str:
    """Return the text in uppercase."""
    return text.upper()


class Echo(dspy.Signature):
    """Echo the question as the answer."""

    q: str = dspy.InputField()
    a: str = dspy.OutputField()


# A tool-using module with NO predictors: forward calls the in-scope `shout` tool directly,
# so it runs LM-free (stands in for code GEPA might produce that wires a tool in).
TOOL_MODULE = textwrap.dedent("""
    class EchoModule(dspy.Module):
        def __init__(self):
            super().__init__()

        def forward(self, q):
            return dspy.Prediction(a=shout(q))
""").strip()


def test_baseline_is_rlm_with_tools() -> None:
    # With tools, the baseline delegates to dspy.RLM (which can call them via its REPL), not Predict,
    # and the tools are wired into its constructor by name.
    src = Flex(Echo, tools=[shout], interpreter_factory=lambda: MockInterpreter()).module_src
    assert "dspy.RLM(" in src
    assert "tools=[shout]" in src
    assert "dspy.Predict(" not in src


@pytest.mark.parametrize(
    "name",
    [
        "bad-name",
        "class",
        "__dspy_lm__",
        "_dspy_host",
        "dspy",
        "llm_query",
        "q",
        "__critic",
        "EchoModule",
        "self",
        "super",
    ],
)
def test_tools_and_lms_require_available_baseline_names(name) -> None:
    with pytest.raises(ValueError, match=re.escape(name)):
        Flex(Echo, tools=[dspy.Tool(shout, name=name)])
    with pytest.raises(ValueError, match=re.escape(name)):
        Flex(Echo, lms={name: DummyLM([])})


@pytest.mark.parametrize("name", ["Review", "list", "str"])
def test_tools_and_lms_cannot_shadow_generated_signature(name) -> None:
    class Review(dspy.Signature):
        q: list[str] = dspy.InputField(desc="Questions to review")
        a: str = dspy.OutputField()

    with pytest.raises(ValueError, match=name):
        Flex(Review, tools=[dspy.Tool(shout, name=name)])
    with pytest.raises(ValueError, match=name):
        Flex(Review, lms={name: DummyLM([])})


def test_baseline_is_predict_without_tools() -> None:
    # Without tools, the baseline is a single dspy.Predict (no RLM, no tools arg).
    src = Flex(Echo, interpreter_factory=lambda: MockInterpreter()).module_src
    assert "dspy.Predict(" in src
    assert "dspy.RLM(" not in src
    assert "tools=[" not in src


def test_baseline_can_consult_multiple_named_lms() -> None:
    draft = DummyLM([{"answer": "first draft"}])
    critic = DummyLM([{"answer": "approved"}])
    code = "```python\nSUBMIT(a=critic(prompt=draft(prompt=q)))\n```"
    default = DummyLM([{"plan": "draft and review", "code": code}])
    lms = {"draft": draft, "critic": (critic, "Only to check a final draft.")}
    program = Flex(Echo, lms=lms, interpreter_factory=dspy.LocalInterpreter)
    program.set_lm(default)

    assert re.search(r"critic\(prompt: str\).*Only to check a final draft\.", program._flex_ctx.render_context_blurb())
    assert "approved" in program(q="hello").a
    assert "Only to check a final draft." in str(default.history[0]["messages"])
    assert len(default.history) == 1
    assert "hello" in str(draft.history[0]["messages"])
    assert "first draft" in str(critic.history[0]["messages"])


FACTORIES = [
    _ExecInterpreter,
    dspy.LocalInterpreter,
    pytest.param(dspy.PythonInterpreter, marks=[deno_required, pytest.mark.deno]),
]


@pytest.mark.parametrize("factory", FACTORIES)
def test_trace_tells_which_lm_ran_each_call(factory) -> None:
    default, critic = DummyLM([{"a": "draft"}]), DummyLM([{"answer": "approved"}])
    program = Flex(Echo, lms={"critic": critic}, interpreter_factory=factory)
    program._bind_code(textwrap.dedent("""
        class Review(dspy.Module):
            def __init__(self):
                self.draft = dspy.Predict("q -> a")
            def forward(self, q):
                return dspy.Prediction(a=critic(prompt=self.draft(q=q).a))
    """))
    program = program.deepcopy()  # as GEPA does for each candidate
    with dspy.context(lm=default, trace=[]):
        answer = program(q="hello").a
        (draft, _, _), (review, inputs, outputs) = dspy.settings.trace
    assert draft.lm is None  # the default LM
    assert review.lm is critic
    assert review.signature.__name__ == "critic"
    assert inputs == {"prompt": "draft"}
    assert outputs.response == answer


@deno_required
@pytest.mark.deno
def test_trace_has_the_lm_set_on_the_flex() -> None:
    program = Flex(Echo)
    program.set_lm(DummyLM([{"a": "hi"}]))
    with dspy.context(trace=[]):
        program(q="hello")
        [(predictor, _, _)] = dspy.settings.trace
    assert predictor.lm is program.lm


@pytest.mark.parametrize("factory", FACTORIES[1:])
def test_baseline_may_call_a_named_lm_positionally(factory) -> None:
    default = DummyLM([{"plan": "ask", "code": "```python\nSUBMIT(a=critic(q))\n```"}])
    critic = DummyLM([{"answer": "approved"}])
    program = Flex(Echo, lms={"critic": critic}, interpreter_factory=factory)
    with dspy.context(lm=default, trace=[]):
        assert "approved" in program(q="hello").a
        assert [predictor.lm for predictor, _, _ in dspy.settings.trace] == [None, critic]


@pytest.mark.parametrize("factory", FACTORIES)
def test_named_lm_error_details_stay_on_host(factory, caplog) -> None:
    error = LMAuthError("provider detail CANARY", model="dummy")
    program = Flex(Echo, lms={"critic": failing_lm(error)}, interpreter_factory=factory)
    program._bind_code(TOOL_MODULE.replace("shout(q)", "critic(prompt=q)"))

    with caplog.at_level("WARNING", logger="dspy"), pytest.raises(LMAuthError) as exc:
        program(q="hello")
    assert exc.value is error
    assert "Named LM call failed" in str(exc.value.__cause__)
    assert "CANARY" not in str(exc.value.__cause__)
    assert "Named LM 'critic' failed: LMAuthError: [dummy] provider detail CANARY" in caplog.text


@pytest.mark.parametrize("factory", FACTORIES)
def test_generated_code_can_catch_a_named_lm_error_by_type(factory) -> None:
    error = ContextWindowExceededError(model="dummy", message="CANARY")
    program = Flex(Echo, lms={"critic": failing_lm(error)}, interpreter_factory=factory)
    program._bind_code(textwrap.dedent("""
        class Review(dspy.Module):
            def forward(self, q):
                try:
                    return dspy.Prediction(a=critic(prompt=q))
                except dspy.ContextWindowExceededError as e:
                    return dspy.Prediction(a=f"too long: {e}")
    """))
    answer = program(q="hello").a
    assert answer.startswith("too long: ")
    assert "CANARY" not in answer


@pytest.mark.parametrize("factory", FACTORIES[1:])
def test_nested_rlm_gets_generic_named_lm_failure(factory) -> None:
    code = "```python\ntry:\n    critic(prompt=q)\nexcept Exception as e:\n    SUBMIT(a=str(e))\n```"
    critic = failing_lm(RuntimeError("unexpected provider detail CANARY"))
    program = Flex(Echo, lms={"critic": critic}, interpreter_factory=factory)
    with dspy.context(lm=DummyLM([{"plan": "consult critic", "code": code}])):
        answer = program(q="hello").a
    assert "Named LM call failed" in answer
    assert "CANARY" not in answer


def test_named_lm_shares_predictor_budget() -> None:
    critic = DummyLM([{"answer": "unused"}])
    program = Flex(Echo, lms={"critic": critic}, interpreter_factory=dspy.LocalInterpreter, max_predictor_calls=1)
    program._bind_code(textwrap.dedent("""
        class Review(dspy.Module):
            def forward(self, q):
                draft = dspy.Predict("q -> a")(q=q).a
                return dspy.Prediction(a=critic(prompt=draft))
    """))
    with dspy.context(lm=DummyLM([{"a": "draft"}])):
        with pytest.raises(CodeInterpreterError, match="budget"):
            program(q="hello")
    assert not critic.history


def test_named_lm_cannot_replace_an_existing_tool() -> None:
    with pytest.raises(ValueError, match="shout"):
        Flex(Echo, tools=[shout], lms={"shout": DummyLM([])})


@deno_required
def test_tool_is_in_scope_for_bound_code() -> None:
    program = Flex(Echo, tools=[shout], interpreter_factory=lambda: dspy.PythonInterpreter())
    program._bind_code(TOOL_MODULE)
    # LM-free: forward only calls the tool (bridged from the sandbox to the host).
    assert program(q="hello").a == "HELLO"


@deno_required
def test_save_load_roundtrips_tool_using_code(tmp_path) -> None:
    path = tmp_path / "program.json"
    program = Flex(Echo, tools=[shout], interpreter_factory=lambda: dspy.PythonInterpreter())
    program._bind_code(TOOL_MODULE)
    program.save(path)

    # Reconstruct with the SAME tools (the architecture is re-provided in code, like the
    # signature), then load the saved code — the tool reference resolves and runs.
    reloaded = Flex(Echo, tools=[shout], interpreter_factory=lambda: dspy.PythonInterpreter())
    reloaded.load(path)
    assert "shout(q)" in reloaded.module_src
    assert reloaded(q="hi").a == "HI"


def test_load_reports_missing_tools_before_binding(tmp_path) -> None:
    path = tmp_path / "program.json"
    program = Flex(Echo, tools=[shout], lms={"critic": dspy.LM("openai/critic")})
    program._bind_code(TOOL_MODULE)
    program.save(path)

    # A tool and an LM can't stand in for each other.
    named_critic = dspy.Tool(shout, name="critic")
    for tools, error in (([named_critic], r"Missing Flex tools: \['shout'\]"), ([shout, named_critic], "LM named 'critic'")):
        reloaded = Flex(Echo, tools=tools)
        original_src = reloaded.module_src
        with pytest.raises(ValueError, match=error):
            reloaded.load(path)
        assert reloaded.module_src == original_src


def test_load_restores_named_lms_except_those_given(tmp_path) -> None:
    path = tmp_path / "program.json"
    critic = dspy.LM("openai/critic", api_key="CANARY", temperature=0.5)
    program = Flex(Echo, lms={"critic": (critic, "Only to check."), "draft": dspy.LM("openai/draft")})
    program.save(path)
    assert "CANARY" not in path.read_text()

    given = DummyLM([])
    reloaded = Flex(Echo, lms={"draft": given})
    reloaded.load(path)
    lm, description = reloaded._flex_ctx.lms["critic"]
    assert (lm.model, lm.kwargs["temperature"]) == ("openai/critic", 0.5)
    assert description.endswith("Only to check.")
    assert reloaded._flex_ctx.lms["draft"][0] is given

    # Loading another state replaces the restored LMs only.
    Flex(Echo, lms={"critic": dspy.LM("openai/other"), "draft": dspy.LM("openai/draft")}).save(path)
    reloaded.load(path)
    assert reloaded._flex_ctx.lms["critic"][0].model == "openai/other"
    assert reloaded._flex_ctx.lms["draft"][0] is given


def test_manifest_allows_replacements_and_extra_dependencies(tmp_path) -> None:
    path = tmp_path / "program.json"
    program = Flex(Echo, tools=[dspy.Tool(shout, name="format_answer")], lms={"critic": dspy.LM("openai/critic")})
    program._bind_code(TOOL_MODULE.replace("shout(q)", "format_answer(text=critic(prompt=q))"))
    state = program.dump_state()
    assert state["required_tools"] == ["format_answer"]
    assert list(state["lms"]) == ["critic"]
    program.save(path)

    reloaded = Flex(
        Echo,
        tools=[shout, dspy.Tool(shout, name="format_answer")],
        lms={"critic": DummyLM([{"answer": "new model"}]), "extra": DummyLM([])},
        interpreter_factory=dspy.LocalInterpreter,
    )
    reloaded.load(path)
    assert "NEW MODEL" in reloaded(q="hi").a


# The primitives catalog offers the proposer `dspy.Tool(func)`; wrapping a provided tool again must
# keep it the host tool.
WRAPPED_TOOL_MODULE = textwrap.dedent("""
    class EchoModule(dspy.Module):
        def __init__(self):
            super().__init__()
            self.react = dspy.ReAct("q -> a", tools=[dspy.Tool(shout)])

        def forward(self, **inputs):
            return dspy.Prediction(a=shout(inputs["q"]))
""").strip()


@deno_required
def test_dspy_tool_wrapper_is_available_in_the_sandbox() -> None:
    program = Flex(Echo, tools=[shout], interpreter_factory=lambda: dspy.PythonInterpreter())
    program._bind_code(WRAPPED_TOOL_MODULE)
    assert program(q="hi").a == "HI"


def test_proposer_prompts_only_advertise_names_dspy_defines() -> None:
    """Every `dspy.X(...)` the proposer is told to write must exist: the sandbox runs the real dspy, and a
    name advertised but not defined becomes an AttributeError at bind time, scored as a failed candidate."""
    prompts = PRIMITIVES_CATALOG + (CodeProposalSignature.__doc__ or "")
    advertised = set(re.findall(r"dspy\.([A-Z]\w+)\(", prompts))
    assert advertised, "expected the prompts to name some primitives"
    missing = sorted(name for name in advertised if not hasattr(dspy, name))
    assert not missing, f"advertised to the proposer but missing from dspy: {missing}"


def test_gepa_proposer_is_told_about_tools() -> None:
    """GEPA can optimize tool usage because the proposer is shown the available tools."""

    def _metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        return 1.0

    student = Flex(Echo, tools=[shout], interpreter_factory=lambda: MockInterpreter())
    adapter = DspyAdapter(student_module=student, metric_fn=_metric, feedback_map={})
    assert "shout" in adapter._flex_context_blurbs["self"]


# A module that AUTHORS its own helper (defined inside forward) and calls it directly. The helper
# lives in the source, so it persists with the code itself.
SELF_AUTHORED_TOOL_MODULE = textwrap.dedent("""
    class EchoModule(dspy.Module):
        def __init__(self):
            super().__init__()

        def forward(self, **inputs):
            def upcase(text: str) -> str:
                "Uppercase the text."
                return text.upper()
            return dspy.Prediction(a=upcase(inputs["q"]))
""").strip()


@deno_required
def test_self_authored_tool_persists_with_the_code(tmp_path) -> None:
    # Helpers GEPA writes itself live in module_src, so they persist exactly like the code (and like
    # instructions): reconstructing with ONLY the signature — no tools re-provided — rebuilds the
    # helper from the saved source and runs it.
    path = tmp_path / "program.json"
    flex = Flex(Echo, interpreter_factory=lambda: dspy.PythonInterpreter())  # no user-provided tools
    flex._bind_code(SELF_AUTHORED_TOOL_MODULE)
    assert "def upcase" in flex.module_src
    flex.save(path)

    reloaded = Flex(Echo, interpreter_factory=lambda: dspy.PythonInterpreter())  # still no tools
    reloaded.load(path)
    assert reloaded.module_src == SELF_AUTHORED_TOOL_MODULE
    assert reloaded(q="hi").a == "HI"


# Instructions baked into the generated code, on an inner predictor.
INSTR_MODULE = textwrap.dedent("""
    class EchoModule(dspy.Module):
        def __init__(self):
            super().__init__()
            self.p = dspy.Predict(dspy.Signature("q -> a", "Always answer in uppercase."))

        def forward(self, q):
            return dspy.Prediction(a=self.p(q=q).a)
""").strip()


@deno_required
def test_inner_predictor_instructions_persist(tmp_path) -> None:
    # The instructions GEPA writes into the code persist through save/load via module_src alone:
    # each forward rebuilds the predictor from the source, instructions included — observable in
    # the prompt the LM actually receives.
    path = tmp_path / "program.json"
    lm = DummyLM([{"a": "HI"}] * 4)
    dspy.configure(lm=lm)
    flex = Flex(Echo, interpreter_factory=lambda: dspy.PythonInterpreter())
    flex._bind_code(INSTR_MODULE)
    flex(q="hi")
    assert "Always answer in uppercase." in str(lm.history[-1]["messages"])
    flex.save(path)

    reloaded = Flex(Echo, interpreter_factory=lambda: dspy.PythonInterpreter())
    reloaded.load(path)
    reloaded(q="hi")
    assert "Always answer in uppercase." in str(lm.history[-1]["messages"])


def double(n: int) -> str:
    """Double the number."""
    return str(n * 2)


@deno_required
def test_direct_tool_calls_go_through_the_tool_wrapper() -> None:
    # Tools keep their dspy.Tool wrapper when the sandbox calls them directly, so DSPy's argument
    # validation applies: n=3 works, n="3" is rejected loudly — the raw underlying function would
    # have silently returned "33".
    def src(arg: str) -> str:
        return textwrap.dedent(
            f"""
            class EchoModule(dspy.Module):
                def __init__(self):
                    super().__init__()

                def forward(self, q):
                    return dspy.Prediction(a=double(n={arg}))
            """
        ).strip()

    program = Flex(Echo, tools=[dspy.Tool(double)], interpreter_factory=lambda: dspy.PythonInterpreter())
    program._bind_code(src("3"))
    assert program(q="x").a == "6"
    program._bind_code(src('"3"'))
    with pytest.raises(CodeInterpreterError, match="not of type 'integer'"):
        program(q="x")


def test_async_tool_called_directly_and_from_nested_rlm() -> None:
    async def twice(n: int) -> str:
        return str(2 * n)

    tool = dspy.Tool(twice)
    callback = Mock()
    tool._validate_and_parse_args = Mock(wraps=tool._validate_and_parse_args)
    program = Flex(Echo, tools=[tool], interpreter_factory=dspy.LocalInterpreter)
    program._bind_code(
        textwrap.dedent("""
        class EchoModule(dspy.Module):
            def forward(self, q):
                direct = twice(3)
                agent = dspy.RLM("q -> a", tools=[twice], max_iters=1)
                return dspy.Prediction(a=direct + agent(q=q).a)
    """)
    )
    lm = DummyLM([{"plan": "double", "code": "```python\nSUBMIT(a=twice(4))\n```"}])
    with dspy.context(lm=lm, callbacks=[callback]):
        assert program(q="x").a == "68"
    assert tool._validate_and_parse_args.call_count == 2
    assert callback.on_tool_start.call_count == callback.on_tool_end.call_count == 2


@deno_required
def test_direct_tool_calls_receive_restored_custom_type_inputs() -> None:
    """A custom-type input (dspy.Image) crosses into the sandbox as its fields and is an Image there; a
    direct tool call must hand the host tool the original object."""
    seen: dict = {}

    def describe(img) -> str:
        """Describe an image."""
        seen["img"] = img
        return "a cat"

    class Caption(dspy.Signature):
        image: dspy.Image = dspy.InputField()
        a: str = dspy.OutputField()

    src = textwrap.dedent(
        """
        class CaptionModule(dspy.Module):
            def __init__(self):
                super().__init__()

            def forward(self, **inputs):
                return dspy.Prediction(a=describe(img=inputs["image"]))
        """
    ).strip()

    program = Flex(Caption, tools=[describe], interpreter_factory=lambda: dspy.PythonInterpreter())
    program._bind_code(src)
    image = dspy.Image(url="https://example.com/x.png")
    assert program(image=image).a == "a cat"
    assert seen["img"] is image  # the original object, not the serialized tag string
