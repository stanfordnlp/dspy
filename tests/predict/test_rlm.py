"""
Tests for the RLM (Recursive Language Model) module.

Test organization:
- Unit tests (no Deno required): MockInterpreter, RLM formatting, signatures
- Integration tests (@pytest.mark.deno): PythonInterpreter with Deno
"""

import functools
import io
import json
import logging
import subprocess
import sys
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from typing import Any

import pydantic
import pytest

import dspy
from dspy.adapters.types.tool import Tool
from dspy.predict.rlm import RLM, _apply_history_processor, _strip_code_fences
from dspy.primitives.code_interpreter import (
    CodeExecutionError,
    CodeInterpreterError,
    FinalOutput,
    resolve_interpreter_factory,
)
from dspy.primitives.local_interpreter import LocalInterpreter
from dspy.primitives.prediction import Prediction
from dspy.primitives.python_interpreter import PythonInterpreter
from dspy.primitives.repl_types import (
    EXTRACT_FALLBACK,
    REPL_ENTRY_KEY,
    ExtractFallbackMarker,
    REPLEntry,
    REPLHistory,
    REPLVariable,
    build_repl_event,
    is_repl_event,
    restore_repl_events,
    split_repl_event,
)
from dspy.primitives.sandbox_serializable import SandboxSerializable
from dspy.utils.dummies import DummyLM
from tests.mock_interpreter import MockInterpreter, MockInterpreterFactory

# ============================================================================
# Test Helpers and Factories
# ============================================================================


def make_mock_predictor(responses: list[dict], async_mode: bool = False):
    """Factory for mock predictors with scripted responses.

    Args:
        responses: List of dicts with keys like 'reasoning', 'code'.
        async_mode: If True, returns a predictor with acall() instead of __call__().
    """

    class MockPredictor:
        def __init__(self):
            self.idx = 0

        def _next_response(self):
            result = responses[self.idx % len(responses)]
            self.idx += 1
            return Prediction(**result)

        def __call__(self, **kwargs):
            return self._next_response()

        async def acall(self, **kwargs):
            return self._next_response()

    return MockPredictor()


@contextmanager
def dummy_lm_context(responses: list[dict[str, Any]]):
    """Context manager for DummyLM setup."""
    import dspy
    from dspy.utils.dummies import DummyLM

    lm = DummyLM(responses)
    with dspy.context(lm=lm):
        yield lm


def as_chat_dicts(messages):
    """lm15 messages as role/content dicts, for assertions on the formatted text."""
    return [{"role": m.role, "content": m.text} for m in messages]


# Common test tools
def echo_tool(text: str = "") -> str:
    """Echo the input text."""
    return f"Echo: {text}"


def add_tool(a: int = 0, b: int = 0) -> str:
    """Add two numbers."""
    return str(a + b)


def multiply_tool(a: int = 0, b: int = 0) -> str:
    """Multiply two numbers."""
    return str(a * b)


# ============================================================================
# Unit Tests: MockInterpreter
# ============================================================================


class TestMockInterpreter:
    """Unit tests for MockInterpreter."""

    def test_scripted_responses(self):
        """Test that MockInterpreter returns scripted responses in order."""
        mock = MockInterpreter(responses=["first", "second", "third"])
        assert mock.execute("code1") == "first"
        assert mock.execute("code2") == "second"
        assert mock.execute("code3") == "third"

    def test_returns_final_output_result(self):
        """Test that MockInterpreter can return FinalOutput."""
        mock = MockInterpreter(responses=["exploring", FinalOutput("42")])
        assert mock.execute("print(len(data))") == "exploring"
        result = mock.execute("SUBMIT('42')")
        assert isinstance(result, FinalOutput)
        assert result.output == "42"

    def test_raises_exception_from_responses(self):
        """Test that MockInterpreter raises exceptions from responses."""
        mock = MockInterpreter(responses=["ok", CodeInterpreterError("undefined variable")])
        assert mock.execute("code1") == "ok"
        with pytest.raises(CodeInterpreterError, match="undefined variable"):
            mock.execute("code2")

    def test_records_call_history(self):
        """Test that MockInterpreter records call history for test assertions."""
        mock = MockInterpreter(responses=["resp"])
        mock.execute("print(1)", variables={"x": 10})
        assert mock.call_history == [("print(1)", {"x": 10})]


# ============================================================================
# Unit Tests: RLM Module (no interpreter needed)
# ============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("mode", ["native", "omitted", "unsupported"])
async def test_default_reasoning_trajectory(mode, async_mode):
    class Model(DummyLM):
        @property
        def supports_reasoning(self):
            return mode != "unsupported"

    responses = [{"code": "print(13)"}, {"code": "print(missing)"}, {"code": "SUBMIT(13)"}]
    if mode == "unsupported":
        for response in responses:
            response["plan"] = "Check the value before submitting."
    lm = Model(responses, reasoning=mode == "native")
    factory = MockInterpreterFactory(
        responses=[
            "13",
            CodeExecutionError("name 'missing' is not defined"),
            FinalOutput({"answer": 13}),
        ]
    )
    program = RLM("query -> answer: int", max_iters=3, interpreter_factory=factory)
    with dspy.context(lm=lm):
        result = await program.acall(query="Return thirteen") if async_mode else program(query="Return thirteen")
    expected = "Some reasoning" if mode == "native" else "" if mode == "omitted" else responses[0]["plan"]
    assert result.answer == 13
    assert result.final_reasoning == expected
    assert len(result.trajectory) == 3
    assert "repl_trajectory" not in result
    assert all(
        entry["reasoning"] == expected and isinstance(entry["reasoning"], str) for entry in result.trajectory
    )


class TestRLMInitialization:
    """Tests for RLM module initialization."""

    def test_rlm_is_a_stable_public_module(self):
        """RLM is exported at its public paths without the experimental notice."""
        assert dspy.RLM is dspy.predict.RLM is RLM
        assert "Experimental:" not in RLM.__doc__
        assert RLM.__doc__.startswith("Recursive Language Model module.")

    def test_basic_initialization(self):
        """Test RLM module initializes correctly with signature."""
        rlm = RLM("context, query -> answer", max_iters=5)
        assert rlm.max_iters == 5
        assert rlm.generate_action is not None
        assert rlm.extract is not None
        assert rlm.tools == {}  # No user tools provided
        assert "context" in rlm.signature.input_fields
        assert "query" in rlm.signature.input_fields
        assert "answer" in rlm.signature.output_fields

    def test_custom_signature(self):
        """Test RLM with custom signature."""
        rlm = RLM("document, question -> summary, key_facts", max_iters=5)
        assert "document" in rlm.signature.input_fields
        assert "question" in rlm.signature.input_fields
        assert "summary" in rlm.signature.output_fields
        assert "key_facts" in rlm.signature.output_fields

    @pytest.mark.parametrize("positional", [False, True])
    def test_custom_tools(self, positional):
        """Test RLM with custom tools."""

        def custom_tool(x: str = "") -> str:
            return x.upper()

        if positional:
            rlm = RLM("context -> answer", 5, 50, 10_000, False, [custom_tool])
        else:
            rlm = RLM("context -> answer", max_iters=5, tools=[custom_tool])
        assert "custom_tool" in rlm.tools
        assert len(rlm.tools) == 1  # Only user tools, not internal llm_query/llm_query_batched

    @pytest.mark.parametrize("tool_name", ["invalid-name", "123start"])
    def test_tool_validation_invalid_identifier(self, tool_name):
        """Test RLM rejects tool names that aren't valid Python identifiers."""

        def my_tool() -> str:
            return "result"

        tool = Tool(my_tool, name=tool_name)
        with pytest.raises(ValueError, match="must be a valid Python identifier"):
            RLM("context -> answer", tools=[tool])

    def test_tool_validation_rejects_python_keyword(self):
        def my_tool() -> str:
            return "result"

        tool = Tool(my_tool, name="for")
        with pytest.raises(ValueError, match="not a keyword"):
            RLM("context -> answer", tools=[tool])

    @pytest.mark.parametrize("tool_name", ["llm_query", "llm_query_batched", "SUBMIT", "print"])
    def test_tool_validation_reserved_names(self, tool_name):
        """Test RLM rejects tool names that conflict with built-in functions."""

        def my_tool() -> str:
            return "result"

        tool = Tool(my_tool, name=tool_name)
        with pytest.raises(ValueError, match="conflicts with built-in"):
            RLM("context -> answer", tools=[tool])

    @pytest.mark.parametrize("invalid_value", ["not a function", 123])
    def test_tool_validation_not_callable(self, invalid_value):
        """Test RLM rejects tools that aren't callable."""
        with pytest.raises(TypeError, match="must be callable"):
            RLM("context -> answer", tools=[invalid_value])

    def test_tools_dict_rejected(self):
        """Test RLM rejects dict format for tools with helpful error."""

        def my_tool() -> str:
            return "result"

        with pytest.raises(TypeError, match="tools must be a list, not a dict"):
            RLM("context -> answer", tools={"my_tool": my_tool})

    def test_duplicate_tool_names_rejected(self):
        def first() -> str:
            return "first"

        def second() -> str:
            return "second"

        with pytest.raises(ValueError, match="Duplicate tool name 'lookup'"):
            RLM("context -> answer", tools=[Tool(first, name="lookup"), Tool(second, name="lookup")])

    @pytest.mark.parametrize("input_name", ["llm_query", "llm_query_batched", "SUBMIT", "print"])
    def test_input_names_cannot_shadow_sandbox_functions(self, input_name):
        with pytest.raises(ValueError, match="Input fields conflict with built-in sandbox functions"):
            RLM(f"{input_name} -> answer")

    def test_input_name_cannot_shadow_user_tool(self):
        def lookup() -> str:
            return "result"

        with pytest.raises(ValueError, match="Input fields conflict with user tools: \\['lookup'\\]"):
            RLM("lookup -> answer", tools=[lookup])

    @pytest.mark.parametrize(
        "output_name", ["history", "final_reasoning", "trajectory", REPL_ENTRY_KEY, "variables_info", "iteration"]
    )
    def test_output_names_cannot_shadow_result_metadata(self, output_name):
        with pytest.raises(ValueError, match=f"Output fields conflict with RLM result metadata: \\['{output_name}'\\]"):
            RLM(f"context -> {output_name}")

    @pytest.mark.parametrize("input_name", ["history", REPL_ENTRY_KEY, "variables_info", "iteration"])
    def test_input_names_cannot_shadow_reserved_inputs(self, input_name):
        # Single input
        with pytest.raises(ValueError, match=f"Input fields conflict with reserved names: \\['{input_name}'\\]"):
            RLM(f"{input_name} -> answer")

        # Multiple inputs
        with pytest.raises(ValueError, match=f"Input fields conflict with reserved names: \\['{input_name}'\\]"):
            RLM(f"{input_name}, question -> answer")

    def test_reserved_event_key_is_rejected_at_call_time(self):
        rlm = RLM("question -> answer")
        with pytest.raises(
            ValueError, match=f"Unexpected inputs not declared in the signature: \\['{REPL_ENTRY_KEY}'\\]"
        ):
            rlm(question="q", **{REPL_ENTRY_KEY: "x"})

    def test_optional_parameters(self):
        """Test RLM optional parameters and their defaults."""
        import dspy

        # Test defaults
        rlm = RLM("context -> answer")
        assert rlm.max_llm_calls == 50
        assert rlm.sub_lm is None
        # PythonInterpreter is the public default; the resolver lets the configured factory
        # override it on each forward.
        assert rlm._interpreter_factory is PythonInterpreter
        assert resolve_interpreter_factory(rlm._interpreter_factory) is PythonInterpreter

        # Test custom values
        mock_lm = dspy.LM("openai/gpt-4o-mini")
        rlm = RLM(
            "context -> answer",
            max_llm_calls=100,
            sub_lm=mock_lm,
            interpreter_factory=MockInterpreter,
        )
        assert rlm.max_llm_calls == 100
        assert rlm.sub_lm is mock_lm
        assert rlm._interpreter_factory is MockInterpreter

    def test_forward_validates_required_inputs(self):
        """Test that forward() raises ValueError for missing required inputs."""
        # Single missing input
        rlm = RLM("context, query -> answer", max_iters=3)
        with pytest.raises(ValueError, match="Missing required input"):
            rlm.forward(context="some context")  # Missing 'query'

        # Multiple missing inputs - all should be reported
        rlm = RLM("a, b, c -> answer", max_iters=3)
        with pytest.raises(ValueError) as exc_info:
            rlm.forward(a="only a")  # Missing 'b' and 'c'
        assert "b" in str(exc_info.value)
        assert "c" in str(exc_info.value)

    def test_interpreter_instance_is_rejected_as_factory(self):
        with pytest.raises(TypeError, match="already implements CodeInterpreter"):
            RLM("context -> answer", interpreter_factory=MockInterpreter())

    def test_constructor_interpreter_keyword_is_removed(self):
        with pytest.raises(TypeError, match="unexpected keyword argument 'interpreter'"):
            RLM("context -> answer", interpreter=MockInterpreter())

    def test_factory_return_value_is_validated(self):
        rlm = RLM("query -> answer", interpreter_factory=lambda: None)

        with pytest.raises(TypeError, match="interpreter must implement CodeInterpreter, not NoneType"):
            rlm(query="test")

    @pytest.mark.asyncio
    async def test_positional_interpreter_factory_is_rejected(self):
        rlm = RLM("query -> answer")

        with pytest.raises(TypeError):
            rlm(MockInterpreterFactory(), query="test")
        with pytest.raises(TypeError):
            await rlm.acall(MockInterpreterFactory(), query="test")

    def test_positional_history_processor_is_rejected(self):
        rlm = RLM("query -> answer")

        with pytest.raises(TypeError):
            rlm(lambda h: h, query="test")

    def test_llm_query_returns_legacy_response_text(self):
        from dspy.utils.dummies import DummyLM

        tools = RLM("context -> answer", sub_lm=DummyLM([{"answer": "legacy answer"}]))._make_llm_tools()

        assert tools["llm_query"]("test prompt") == "<answer>\nlegacy answer\n</answer>"

    def test_llm_query_returns_typed_response_text(self):
        import dspy
        from dspy.utils.dummies import DummyLM

        tools = RLM("context -> answer", sub_lm=DummyLM([{"answer": "typed answer"}]))._make_llm_tools()

        with dspy.context(experimental=True):
            result = tools["llm_query"]("test prompt")

        assert result == "<answer>\ntyped answer\n</answer>"

    def test_llm_query_rejects_unsupported_response_shape(self):
        from unittest.mock import MagicMock

        tools = RLM("context -> answer", sub_lm=MagicMock(return_value="untyped response"))._make_llm_tools()

        with pytest.raises(TypeError, match="Sub-LM must return dspy.lm15.Response or a non-empty list"):
            tools["llm_query"]("test prompt")

    def test_llm_query_reports_textless_response_type(self):
        from unittest.mock import MagicMock

        tools = RLM(
            "context -> answer",
            sub_lm=MagicMock(return_value=[{"tool_calls": []}]),
        )._make_llm_tools()

        with pytest.raises(TypeError, match="Sub-LM response must contain text, got NoneType"):
            tools["llm_query"]("test prompt")

    @pytest.mark.parametrize("unexpected_name", ["SUBMIT", "lookup", "tools"])
    def test_forward_rejects_undeclared_inputs_before_interpreter_execution(self, unexpected_name):
        def lookup() -> str:
            return "tool result"

        factory = MockInterpreterFactory(responses=[FinalOutput({"answer": "done"})])
        rlm = RLM("context -> answer", tools=[lookup], interpreter_factory=factory)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Return answer", "code": 'SUBMIT("done")'},
            ]
        )

        with pytest.raises(
            ValueError, match=f"Unexpected inputs not declared in the signature: \\['{unexpected_name}'\\]"
        ):
            rlm(context="some context", **{unexpected_name: "shadowed value"})

        assert factory.instances == []

    def test_batched_query_errors_have_clear_markers(self):
        """Test that errors in llm_query_batched are prefixed with [ERROR]."""
        from unittest.mock import MagicMock

        import dspy

        mock_lm = MagicMock()
        mock_lm.side_effect = dspy.LMTransportError("LM failed")

        rlm = RLM("context -> answer", max_llm_calls=10, sub_lm=mock_lm)
        tools = rlm._make_llm_tools()

        results = tools["llm_query_batched"](prompts=["test prompt"])
        assert len(results) == 1
        assert results[0].startswith("[ERROR]")
        assert "LM failed" in results[0]

    def test_batched_query_marks_missing_lm_configuration(self):
        import dspy

        with dspy.context(lm=None):
            tools = RLM("context -> answer")._make_llm_tools()
            results = tools["llm_query_batched"](["test prompt"])

        assert results == ["[ERROR] No LM configured. Use dspy.configure(lm=...) or pass sub_lm to RLM."]

    def test_batched_query_propagates_programming_errors(self):
        from unittest.mock import MagicMock

        mock_lm = MagicMock()
        mock_lm.side_effect = TypeError("invalid LM implementation")
        tools = RLM("context -> answer", max_llm_calls=10, sub_lm=mock_lm)._make_llm_tools()

        with pytest.raises(TypeError, match="invalid LM implementation"):
            tools["llm_query_batched"](["test prompt"])

    def test_batched_query_inherits_request_context(self):
        import contextvars

        import dspy

        request_marker = contextvars.ContextVar("request_marker", default="global")

        class TaggedLM:
            def __init__(self, tag):
                self.tag = tag

            def __call__(self, prompt):
                return [f"{self.tag}:{request_marker.get()}"]

        dspy.configure(lm=TaggedLM("global"))
        tools = RLM("context -> answer")._make_llm_tools()

        with dspy.context(lm=TaggedLM("request-local")):
            request_marker.set("request-local")
            assert tools["llm_query"]("one") == "request-local:request-local"
            assert tools["llm_query_batched"](["one", "two"]) == [
                "request-local:request-local",
                "request-local:request-local",
            ]

    def test_tools_call_counter_is_thread_safe(self):
        """Test that the LLM call counter is thread-safe for concurrent llm_query_batched calls.

        The call counter must be protected by a lock since llm_query_batched uses
        ThreadPoolExecutor for concurrent execution.
        """
        from concurrent.futures import ThreadPoolExecutor
        from unittest.mock import MagicMock

        mock_lm = MagicMock()
        mock_lm.return_value = ["response"]

        rlm = RLM("context -> answer", max_llm_calls=10, sub_lm=mock_lm)
        tools = rlm._make_llm_tools()

        call_count = [0]
        errors = []

        def make_call():
            try:
                tools["llm_query"](prompt="test")
                call_count[0] += 1
            except RuntimeError as e:
                errors.append(e)

        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(make_call) for _ in range(10)]
            for f in futures:
                f.result()

        assert call_count[0] == 10, f"Expected 10 successful calls, got {call_count[0]}"
        assert len(errors) == 0, f"Unexpected errors: {errors}"

        with pytest.raises(RuntimeError, match="LLM call limit exceeded"):
            tools["llm_query"](prompt="one more")


class TestRLMInterpreterLifecycle:
    def test_execution_instructions_are_part_of_action_prompt(self):
        class Factory(MockInterpreterFactory):
            execution_instructions = "Use this runtime."

        signature = RLM("query -> answer", interpreter_factory=Factory()).generate_action.signature
        optimized = signature.with_instructions("Optimized instructions")

        assert "Use this runtime." in signature.instructions
        assert "standard libraries" not in signature.instructions
        assert optimized.instructions == "Optimized instructions"

    def test_python_interpreter_lm_request_bytes(self):
        class StopLMCall(BaseException):
            pass

        class CapturingEngine:
            def __init__(self):
                self.request = None

            def complete(self, request):
                self.request = request
                raise StopLMCall

        engine = CapturingEngine()
        lm = dspy.LM("snapshot-model", engine=engine, temperature=0.0, max_tokens=1000, cache=False)
        rlm = RLM("query -> answer", interpreter_factory=PythonInterpreter)

        with pytest.raises(StopLMCall), dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            rlm.generate_action(
                history=dspy.History(messages=[]),
                variables_info=["query: str"],
                iteration="1/20",
            )

        import json

        snapshot = Path(__file__).with_name("snapshots") / "rlm_python_interpreter_lm_request.json"
        recorded = json.loads(snapshot.read_text())
        expected = [{"role": message["role"], "content": "".join(part["text"] for part in message["parts"])}
                    for message in recorded["messages"]]
        sent = [{"role": "system", "content": engine.request.system}] + [
            {"role": message.role, "content": message.text} for message in engine.request.messages
        ]
        assert sent == expected

    def test_interpreter_remains_available_as_signature_input(self):
        factory = MockInterpreterFactory(responses=[FinalOutput({"answer": "CPython"})])
        rlm = RLM("interpreter -> answer", max_iters=1, interpreter_factory=factory)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Return input", "code": "SUBMIT(interpreter)"},
            ]
        )

        result = rlm(interpreter="CPython")

        assert result.answer == "CPython"
        assert factory.instances[0].call_history[0][1] == {"interpreter": "CPython"}

    @pytest.mark.asyncio
    async def test_factory_creates_and_shuts_down_one_interpreter_per_call(self):
        factory = MockInterpreterFactory(responses=[FinalOutput({"answer": "42"})])
        rlm = RLM("query -> answer", max_iters=1, interpreter_factory=factory)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Return answer", "code": 'SUBMIT("42")'},
            ]
        )

        sync_result = rlm(query="sync")
        async_result = await rlm.acall(query="async")

        assert sync_result.answer == "42"
        assert async_result.answer == "42"
        assert len(factory.instances) == 2
        assert factory.instances[0] is not factory.instances[1]
        for interpreter in factory.instances:
            with pytest.raises(CodeInterpreterError, match="shutdown"):
                interpreter.execute("print('closed')")

    @pytest.mark.asyncio
    async def test_call_time_factory_overrides_constructor_and_context_without_mutating_module(self):
        constructor = MockInterpreterFactory(responses=[FinalOutput({"answer": "constructor"})])
        configured = MockInterpreterFactory()
        factory = MockInterpreterFactory(responses=["exploring", FinalOutput({"answer": "override"})])
        factory.execution_instructions = "Call-time runtime guidance."
        rlm = RLM("query -> answer", max_iters=2, interpreter_factory=constructor)
        signatures = []

        class Action:
            def __call__(self, **kwargs):
                signatures.append(kwargs["signature"].instructions)
                return dspy.Prediction(reasoning="Return answer", code="SUBMIT(answer)")

            async def acall(self, **kwargs):
                return self(**kwargs)

        rlm.generate_action = Action()
        original_signature = rlm._action_signature.instructions
        with dspy.context(interpreter_factory=configured):
            sync_result = rlm(query="sync", interpreter_factory=factory)
            async_result = await rlm.acall(query="async", interpreter_factory=factory)
            assert rlm(query="default").answer == "constructor"

        assert sync_result.answer == async_result.answer == "override"
        assert configured.instances == []
        assert len(constructor.instances) == 1
        assert len(factory.instances) == 2
        assert factory.instances[0] is not factory.instances[1]
        assert all("Call-time runtime guidance." in signature for signature in signatures[:4])
        assert "Call-time runtime guidance." not in signatures[4]
        assert rlm._action_signature.instructions == original_signature
        for interpreter in factory.instances:
            assert interpreter.call_count == 2
            with pytest.raises(CodeInterpreterError, match="shutdown"):
                interpreter.execute("print('closed')")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("factory", [MockInterpreter(), 123, lambda: None])
    async def test_invalid_call_time_factory_is_rejected(self, factory):
        rlm = RLM("query -> answer")
        with pytest.raises(TypeError):
            rlm(query="sync", interpreter_factory=factory)
        with pytest.raises(TypeError):
            await rlm.acall(query="async", interpreter_factory=factory)

    @pytest.mark.parametrize("name", ["interpreter_factory", "history_processor"])
    def test_runtime_options_are_reserved_as_signature_inputs(self, name):
        with pytest.raises(ValueError, match=f"'{name}' is reserved"):
            RLM(f"{name} -> answer")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("phase", ["setup", "prediction", "extraction", "cancellation"])
    async def test_call_time_factory_cleanup_on_failure(self, phase, monkeypatch):
        import asyncio

        error = asyncio.CancelledError() if phase == "cancellation" else ValueError(phase)

        class RaisingPredictor:
            async def acall(self, **kwargs):
                raise error

        factory = MockInterpreterFactory()
        rlm = RLM("query -> answer", max_iters=0 if phase == "extraction" else 1)
        rlm.generate_action = RaisingPredictor()
        rlm.extract = RaisingPredictor()
        if phase == "setup":

            def fail_setup(*args):
                raise error

            monkeypatch.setattr(rlm, "_inject_execution_context", fail_setup)

        with pytest.raises(type(error)) as exc:
            await rlm.acall(query="test", interpreter_factory=factory)

        assert exc.value is error
        assert len(factory.instances) == 1
        with pytest.raises(CodeInterpreterError, match="shutdown"):
            factory.instances[0].execute("print('closed')")

    def test_factory_interpreter_is_shutdown_when_prediction_raises(self):
        class RaisingPredictor:
            def __call__(self, **kwargs):
                raise ValueError("unexpected predictor failure")

        factory = MockInterpreterFactory()
        rlm = RLM("query -> answer", max_iters=1, interpreter_factory=factory)
        rlm.generate_action = RaisingPredictor()

        with pytest.raises(ValueError, match="unexpected predictor failure"):
            rlm(query="test")

        assert len(factory.instances) == 1
        with pytest.raises(CodeInterpreterError, match="shutdown"):
            factory.instances[0].execute("print('closed')")


class TestRLMCodeFenceParsing:
    """Tests for robust fenced-code extraction."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            # Standard python fence
            ("```python\nprint(1)\n```", "print(1)"),
            ("```py\nx = 1\nprint(x)\n```", "x = 1\nprint(x)"),
            # Bare fence (no language tag)
            ("```\nprint('no lang')\n```", "print('no lang')"),
            # No fences at all
            ("not fenced code", "not fenced code"),
            # Text before fence (preamble is skipped)
            ("I'll inspect first.\n```python\nprint('hello')\n```\nThen I will submit.", "print('hello')"),
            # Text after closing fence (ignored)
            ("```python\nprint(1)\n```\nsome trailing text", "print(1)"),
            # Unclosed fence (just return the body)
            ("```python\nprint('oops')", "print('oops')"),
            # Double fences (outer decorative ```)
            ("```\n```python\nprint(1)\n```\n```", "print(1)"),
            ("```\n```\nprint(2)\n```\n```", "print(2)"),
        ],
    )
    def test_strip_code_fences(self, raw, expected):
        assert _strip_code_fences(raw) == expected

    def test_strip_code_fences_rejects_non_python_lang(self):
        with pytest.raises(SyntaxError, match="json"):
            _strip_code_fences('```json\n{"a": 1}\n```')


class TestRLMFormatting:
    """Tests for RLM formatting helpers."""

    def test_format_repl_history(self):
        """Test history formatting using REPLHistory."""
        history = REPLHistory()
        history = history.append(reasoning="Need to check the data", code="print(1)", output="1")
        history = history.append(reasoning="Now calculate", code="x = 2", output="")
        formatted = history.format()
        assert "Step 1" in formatted
        assert "Step 2" in formatted
        assert "print(1)" in formatted
        assert "Need to check" in formatted

    def test_format_repl_history_empty(self):
        """Test history formatting with empty history."""
        history = REPLHistory()
        formatted = history.format()
        assert "have not interacted with the REPL" in formatted

    def test_action_signature_has_iteration_field(self):
        """Test action signature includes iteration input field."""
        rlm = RLM("context -> answer")
        action_sig = rlm.generate_action.signature
        assert "iteration" in action_sig.input_fields

    def test_format_output(self):
        """Test output formatting."""
        rlm = RLM("context -> answer")
        formatted = rlm._format_output("output text")
        assert "output text" in formatted

    def test_format_output_empty(self):
        """Test output formatting with empty output."""
        rlm = RLM("context -> answer")
        formatted = rlm._format_output("")
        assert "no output" in formatted.lower()

    def test_format_output_passthrough(self):
        """Test that _format_output passes through non-empty output without truncation."""
        rlm = RLM("context -> answer", max_output_chars=100)
        long_output = "a" * 200
        formatted = rlm._format_output(long_output)
        assert formatted == long_output

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (0, "0"),
            (False, "False"),
            (0.0, "0.0"),
            ({}, "{}"),
            ((), "()"),
            ([], "[]"),
            ([1, 2, 3], "[1, 2, 3]"),
            ({"n": 0}, "{'n': 0}"),
            ("0", "0"),
            ("line1\nline2", "line1\nline2"),
            ("", "(no output - did you forget to print?)"),
            (None, "(no output - did you forget to print?)"),
        ],
    )
    def test_execution_values_reach_the_trajectory(self, value, expected):
        """Interpreter values are shown as-is, including falsy values and lists.

        PythonInterpreter returns the last expression (an int, bool, list, dict, ...)
        and returns stdout text only when that value is None. RLM must not treat 0,
        False, or an empty container as missing output, and must not flatten a list
        into stdout lines.
        """
        lm = DummyLM(
            [
                {"plan": "inspect the value", "code": "value"},
                {"plan": "submit", "code": 'SUBMIT(answer="ok")'},
            ]
        )
        factory = MockInterpreterFactory(responses=[value, FinalOutput({"answer": "ok"})])
        program = RLM("query -> answer", max_iters=3, interpreter_factory=factory)
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            result = program(query="what is the value?")

        assert result.answer == "ok"
        assert result.trajectory[0]["output"] == expected
        assert result.trajectory[0]["code"] == "value"

    def test_format_variable_info_string(self):
        """Test variable info formatting for string value using REPLVariable."""
        var = REPLVariable.from_value("context", "Hello world", preview_chars=5)
        formatted = var.format()
        assert "Variable: `context`" in formatted
        assert "Type: str" in formatted
        assert "11" in formatted  # length
        assert "He" in formatted  # head
        assert "ld" in formatted  # tail
        assert "..." in formatted  # truncation indicator

    def test_format_variable_info_dict(self):
        """Test variable info formatting for dict value using REPLVariable."""
        var = REPLVariable.from_value("data", {"key": "value"})
        formatted = var.format()
        assert "Variable: `data`" in formatted
        assert "Type: dict" in formatted
        assert "key" in formatted

    def test_build_variables_multiple(self):
        """Test building multiple variables."""
        rlm = RLM("context, query -> answer")
        variables = rlm._build_variables(context="Hello world", query="What is this?")
        assert len(variables) == 2
        formatted = "\n\n".join(v.format() for v in variables)
        assert "Variable: `context`" in formatted
        assert "Variable: `query`" in formatted
        assert "Hello world" in formatted
        assert "What is this?" in formatted


class TestREPLTypes:
    """Tests for the REPL type classes."""

    def test_repl_history_immutability(self):
        """Test that REPLHistory.append() returns new instance."""
        h1 = REPLHistory()
        h2 = h1.append(code="print(1)", output="1")
        assert len(h1) == 0  # Original unchanged
        assert len(h2) == 1  # New has entry

    def test_repl_history_len_iter_bool(self):
        """Test REPLHistory list-like interface."""
        h = REPLHistory()
        assert len(h) == 0
        assert not bool(h)

        h = h.append(code="x = 1", output="")
        h = h.append(code="x = 2", output="")
        assert len(h) == 2
        assert bool(h)

        codes = [e.code for e in h]
        assert codes == ["x = 1", "x = 2"]

    def test_repl_entry_coerces_reasoning_to_str(self):
        import dspy

        entry = REPLEntry(reasoning=dspy.Reasoning(content="think"), code="x = 1", output="", max_output_chars=100)
        assert entry.reasoning == "think"
        assert isinstance(entry.reasoning, str)

        entry = REPLEntry(reasoning=None, code="x = 1", output="", max_output_chars=100)
        assert entry.reasoning == ""

    def test_repl_entry_format(self):
        """Test REPLEntry formatting."""
        entry = REPLEntry(reasoning="test reason", code="print(1)", output="1")
        formatted = entry.format(index=0)
        assert "Step 1" in formatted
        assert "test reason" in formatted
        assert "print(1)" in formatted
        assert "1" in formatted

        long_entry = REPLEntry(code="print(data)", output="a" * 6_000 + "b" * 6_000)
        rendered = long_entry.format(index=0)
        assert "a" * 5_000 in rendered and "a" * 5_001 not in rendered
        assert "b" * 5_000 in rendered and "b" * 5_001 not in rendered
        assert "2,000 characters omitted" in rendered

    def test_repl_entry_format_truncation(self):
        """Test REPLEntry.format() truncates with head+tail and shows true length."""
        output = "a" * 100 + "b" * 100
        entry = REPLEntry(code="print('a' + 'b')", output=output, max_output_chars=100)
        formatted = entry.format(index=0)
        # Head and tail preserved
        assert "a" * 50 in formatted
        assert "b" * 50 in formatted
        assert "100 characters omitted" in formatted

    @pytest.mark.parametrize(
        ("limit", "head", "tail"),
        [(1, "", "f"), (5, "ab", "def"), (0, "", "abcdef"), (-1, "abcde", "bcdef")],
    )
    def test_repl_entry_truncation_limits(self, limit, head, tail):
        formatted = REPLEntry.format_output("abcdef", max_output_chars=limit)

        assert formatted == f"{head}\n\n... ({6 - limit} characters omitted) ...\n\n{tail}"

    def test_repl_entry_format_no_truncation(self):
        """Test REPLEntry.format() passes short output through without truncation."""
        output = "a" * 50
        entry = REPLEntry(code="print('a')", output=output, max_output_chars=100)
        formatted = entry.format(index=0)
        assert output in formatted
        assert "omitted" not in formatted

    def test_repl_history_threads_max_output_chars(self):
        """Test REPLHistory carries max_output_chars through append()."""
        h = REPLHistory(max_output_chars=50)
        h2 = h.append(code="print(1)", output="a" * 100)
        assert h2.max_output_chars == 50
        # Formatting should truncate at 50 chars
        formatted = h2.format()
        assert "50 characters omitted" in formatted

    def test_repl_variable_from_value(self):
        """Test REPLVariable.from_value() factory."""
        var = REPLVariable.from_value("test", "hello world")
        assert var.name == "test"
        assert var.type_name == "str"
        assert var.total_length == 11
        assert "hello world" in var.preview

    def test_repl_variable_truncation(self):
        """Test REPLVariable preview shows head and tail."""
        var = REPLVariable.from_value("big", "a" * 500 + "b" * 500, preview_chars=50)
        assert var.preview.startswith("a" * 25)
        assert var.preview.endswith("b" * 25)
        assert "..." in var.preview

    @pytest.mark.parametrize(
        ("limit", "expected"),
        [(1, "...f"), (5, "ab...def"), (0, "...abcdef"), (-1, "abcde...bcdef")],
    )
    def test_repl_variable_truncation_limits(self, limit, expected):
        var = REPLVariable.from_value("value", "abcdef", preview_chars=limit)

        assert var.preview == expected

    def test_repl_variable_with_field_info(self):
        """Test REPLVariable includes desc and constraints from field_info."""
        import dspy

        # Create a field with description and constraints
        field = dspy.InputField(desc="The user's question", ge=0, le=100)

        var = REPLVariable.from_value("query", "What is 2+2?", field_info=field)
        assert var.desc == "The user's question"
        assert "greater than or equal to" in var.constraints

        # Verify format includes the metadata
        formatted = var.format()
        assert "Description: The user's question" in formatted
        assert "Constraints:" in formatted

    def test_repl_variable_without_field_info(self):
        """Test REPLVariable works without field_info."""
        var = REPLVariable.from_value("data", [1, 2, 3])
        assert var.desc == ""
        assert var.constraints == ""

        # Format should not include empty desc/constraints lines
        formatted = var.format()
        assert "Description:" not in formatted
        assert "Constraints:" not in formatted

    def test_build_variables_includes_field_metadata(self):
        """Test _build_variables passes field_info to REPLVariable."""
        import dspy

        class QASig(dspy.Signature):
            """Answer questions."""

            context: str = dspy.InputField(desc="Background information")
            question: str = dspy.InputField(desc="The question to answer")
            answer: str = dspy.OutputField()

        rlm = RLM(QASig, max_iters=3)
        variables = rlm._build_variables(context="Some text", question="What?")

        # Find the context variable
        context_var = next(v for v in variables if v.name == "context")
        assert context_var.desc == "Background information"

        question_var = next(v for v in variables if v.name == "question")
        assert question_var.desc == "The question to answer"


class TestRLMCallMethod:
    """Tests for RLM __call__ method."""

    def test_call_is_alias_for_forward(self):
        """Test that __call__ is an alias for forward()."""
        mock = MockInterpreter(responses=[FinalOutput({"answer": "42"})])
        rlm = RLM("query -> answer", max_iters=3)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Return answer", "code": 'SUBMIT("42")'},
            ]
        )

        result = rlm(query="What is the answer?", interpreter_factory=lambda: mock)
        assert result.answer == "42"


class TestRLMMaxIterationsFallback:
    """Tests for max_iters reached and extract fallback."""

    def test_max_iters_triggers_extract(self):
        """Test that reaching max_iters uses extract fallback."""
        mock = MockInterpreter(
            responses=[
                "exploring...",
                "still exploring...",
                "more exploring...",
            ]
        )
        rlm = RLM("query -> answer", max_iters=3)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Explore 1", "code": "print('exploring')"},
                {"reasoning": "Explore 2", "code": "print('exploring')"},
                {"reasoning": "Explore 3", "code": "print('exploring')"},
            ]
        )
        # Mock the extract predictor to return a value
        rlm.extract = make_mock_predictor(
            [
                {"answer": "extracted_answer"},
            ]
        )

        result = rlm.forward(query="test", interpreter_factory=lambda: mock)
        assert result.answer == "extracted_answer"
        assert result.final_reasoning == "Extract forced final output"


class TestRLMToolExceptions:
    """Tests for tool exception handling."""

    def test_tool_exception_returns_error_in_output(self):
        """Test that tool exceptions are caught and returned as errors."""

        def failing_tool() -> str:
            raise RuntimeError("Tool failed!")

        mock = MockInterpreter(
            responses=[
                CodeExecutionError("RuntimeError: Tool failed!"),
                FinalOutput({"answer": "recovered"}),
            ]
        )
        rlm = RLM("query -> answer", max_iters=5, tools=[failing_tool])
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Call tool", "code": "failing_tool()"},
                {"reasoning": "Recover", "code": 'SUBMIT("recovered")'},
            ]
        )

        result = rlm.forward(query="test", interpreter_factory=lambda: mock)
        assert result.answer == "recovered"

    def test_runtime_error_history_uses_stripped_code(self):
        """Runtime execution failures should preserve stripped code in history."""
        mock = MockInterpreter(
            responses=[
                CodeExecutionError("NameError: name 'x' is not defined"),
                FinalOutput({"answer": "recovered"}),
            ]
        )
        rlm = RLM("query -> answer", max_iters=5)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Will fail", "code": "```python\nprint(x)\n```"},
                {"reasoning": "Recover", "code": 'SUBMIT("recovered")'},
            ]
        )

        result = rlm.forward(query="test", interpreter_factory=lambda: mock)
        assert result.answer == "recovered"
        first_step = result.history.messages[0]
        first_step_repl_entry = first_step["repl_entry"]
        assert first_step_repl_entry.code == "print(x)"

    def test_syntax_error_from_execute_is_recoverable(self):
        """SyntaxError from interpreter.execute should be surfaced as an iteration error."""
        mock = MockInterpreter(
            responses=[
                SyntaxError("invalid syntax"),
                FinalOutput({"answer": "recovered"}),
            ]
        )
        rlm = RLM("query -> answer", max_iters=5)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Bad code", "code": "```python\ndef incomplete(\n```"},
                {"reasoning": "Recover", "code": 'SUBMIT("recovered")'},
            ]
        )

        result = rlm.forward(query="test", interpreter_factory=lambda: mock)
        assert result.answer == "recovered"
        assert result.history.messages[0]["repl_entry"].output.startswith("[Error] invalid syntax")

    def test_syntax_error_from_strip_code_fences_is_recoverable(self):
        """SyntaxError raised by _strip_code_fences (e.g. non-Python fence tag) should be recoverable."""
        mock = MockInterpreter(
            responses=[
                FinalOutput({"answer": "recovered"}),
            ]
        )
        rlm = RLM("query -> answer", max_iters=5)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Wrong language", "code": "```bash\nls -la\n```"},
                {"reasoning": "Recover", "code": 'SUBMIT("recovered")'},
            ]
        )

        result = rlm.forward(query="test", interpreter_factory=lambda: mock)
        assert result.answer == "recovered"
        assert result.history.messages[0]["repl_entry"].output.startswith("[Error]")

    def test_interpreter_failure_propagates(self):
        """Process and protocol failures must not fall through to LM extraction."""

        def fail_generated_code(code, variables):
            if code == "pass":
                return ""
            raise CodeInterpreterError("protocol corrupt")

        mock = MockInterpreter(execute_fn=fail_generated_code)
        rlm = RLM("query -> answer", max_iters=1)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Try code", "code": "print('test')"},
            ]
        )
        rlm.extract = make_mock_predictor([{"answer": "hallucinated"}])

        with pytest.raises(CodeInterpreterError, match="protocol corrupt"):
            rlm.forward(query="test", interpreter_factory=lambda: mock)
        assert mock._shutdown

    @pytest.mark.asyncio
    async def test_interpreter_failure_propagates_async(self):
        """Async process and protocol failures must not fall through to LM extraction."""

        def fail_generated_code(code, variables):
            if code == "pass":
                return ""
            raise CodeInterpreterError("protocol corrupt")

        mock = MockInterpreter(execute_fn=fail_generated_code)
        rlm = RLM("query -> answer", max_iters=1)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Try code", "code": "print('test')"},
            ]
        )
        rlm.extract = make_mock_predictor([{"answer": "hallucinated"}])

        with pytest.raises(CodeInterpreterError, match="protocol corrupt"):
            await rlm.aforward(query="test", interpreter_factory=lambda: mock)
        assert mock._shutdown


class TestRLMDynamicSignature:
    """Tests for the dynamically built RLM signatures."""

    def test_action_signature_structure(self):
        """Test action signature has required fields and instructions."""
        rlm = RLM("document, question -> summary, answer")
        action_sig = rlm.generate_action.signature

        # Required input/output fields
        assert "history" in action_sig.input_fields
        assert "variables_info" in action_sig.input_fields
        assert "repl_history" not in action_sig.input_fields  # the turn is fed through `history`
        assert "reasoning" in action_sig.output_fields
        assert "code" in action_sig.output_fields

        # Instructions mention key tools and variables
        instructions = action_sig.instructions
        assert "llm_query" in instructions
        assert "llm_query_batched" in instructions
        assert "SUBMIT" in instructions
        assert "`document`" in instructions
        assert "`question`" in instructions
        assert "`summary`" in instructions
        assert "`answer`" in instructions

        # `history` input field should NOT be in the instructions
        assert "`history`" not in instructions

    def test_extract_signature_structure(self):
        """Test extract signature has required fields for all outputs."""
        rlm = RLM("document, question -> summary, key_facts, confidence")
        extract_sig = rlm.extract.signature
        assert "history" not in extract_sig.input_fields
        assert "variables_info" in extract_sig.input_fields
        assert "repl_history" in extract_sig.input_fields  # the current turn as text, as on main
        assert "summary" in extract_sig.output_fields
        assert "key_facts" in extract_sig.output_fields
        assert "confidence" in extract_sig.output_fields

    def test_action_signature_includes_output_field_descriptions(self):
        """Test action signature includes OutputField desc, constraints, and custom type descriptions."""
        import dspy

        class DetailedOutputSig(dspy.Signature):
            """Analyze the document."""

            document: str = dspy.InputField(desc="Source document")
            summary: str = dspy.OutputField(desc="A concise one-sentence summary.")
            rationale: str = dspy.OutputField(description="Brief justification for the summary.")
            plain: str = dspy.OutputField()
            score: int = dspy.OutputField(desc="Confidence from 0 to 10.", ge=0, le=10)
            notes: str = dspy.OutputField(desc="Bullet list:\n- item 1\n- item 2")
            script: dspy.Code = dspy.OutputField(desc="Helper script.")

        rlm = RLM(DetailedOutputSig)
        instructions = rlm.generate_action.signature.instructions

        assert "- {summary}: A concise one-sentence summary." in instructions
        assert "- {rationale}: Brief justification for the summary." in instructions
        assert "- {plain}\n" in instructions
        assert "${plain}" not in instructions
        assert (
            "- {score}        # note: the value you produce must be a single int value\n"
            "  Description: Confidence from 0 to 10.\n"
            "  Constraints: greater than or equal to: 0, less than or equal to: 10"
        ) in instructions
        assert (
            "- {notes}\n"
            "  Description: Bullet list:\n"
            "  - item 1\n"
            "  - item 2"
        ) in instructions
        assert "- {script}\n  Description: Helper script.\n  Type description of Code:" in instructions

    def test_output_field_descriptions_sent_in_initial_system_prompt(self):
        """Test OutputField descriptions are sent in the system prompt on the first RLM iteration."""
        import dspy

        class DescribedSig(dspy.Signature):
            """Extract the target value."""

            query: str = dspy.InputField()
            answer: str = dspy.OutputField(desc="Return only the normalized ISO-8601 date.")

        class StopLMCall(BaseException):
            pass

        class CapturingEngine:
            def __init__(self):
                self.request = None

            def complete(self, request):
                self.request = request
                raise StopLMCall

        engine = CapturingEngine()
        lm = dspy.LM("test-model", engine=engine, cache=False)

        rlm = RLM(DescribedSig, interpreter_factory=lambda: MockInterpreter([]))
        with pytest.raises(StopLMCall), dspy.context(lm=lm):
            rlm(query="When did it launch?")

        assert engine.request is not None
        assert "Return only the normalized ISO-8601 date." in engine.request.system


# ============================================================================
# Integration Tests: PythonInterpreter (require Deno)
# ============================================================================


@pytest.mark.deno
class TestPythonInterpreter:
    """Integration tests for the secure sandbox with tool support."""

    def test_start_prewarms_sandbox(self):
        """Test that start() pre-warms the sandbox."""
        interp = PythonInterpreter()
        try:
            # Before start, deno_process should be None
            assert interp.deno_process is None
            # After start, it should be running
            interp.start()
            assert interp.deno_process is not None
            assert interp.deno_process.poll() is None  # Still running
            # Execute should work
            result = interp.execute("print(42)")
            assert "42" in result
        finally:
            interp.shutdown()

    def test_start_is_idempotent(self):
        """Test that start() can be called multiple times safely."""
        interp = PythonInterpreter()
        try:
            interp.start()
            first_process = interp.deno_process
            interp.start()  # Second call - should be idempotent
            assert interp.deno_process is first_process  # Same process
        finally:
            interp.shutdown()

    def test_basic_execution(self, pooled_interpreter):
        """Test basic code execution."""
        interp = pooled_interpreter
        result = interp.execute("print(1 + 1)")
        assert "2" in result

    def test_variable_injection(self, pooled_interpreter):
        """Test variable injection."""
        interp = pooled_interpreter
        result = interp.execute("print(x + y)", variables={"x": 10, "y": 5})
        assert "15" in result

    def test_variable_injection_with_none_values(self, pooled_interpreter):
        """Test variable injection with None values in dicts/lists (JSON null -> Python None)."""
        interp = pooled_interpreter
        # Test None in dict
        result = interp.execute("print(data['key'] is None)", variables={"data": {"key": None, "other": "value"}})
        assert "True" in result

        # Test None in list
        result = interp.execute("print(items[1] is None)", variables={"items": [1, None, 3]})
        assert "True" in result

        # Test nested None
        result = interp.execute(
            "print(nested['inner']['value'] is None)", variables={"nested": {"inner": {"value": None}}}
        )
        assert "True" in result

    def test_tool_call_kwargs(self, configure_pooled_interpreter):
        """Test tool call with keyword arguments."""

        def echo(message: str = "") -> str:
            return f"Echo: {message}"

        interp = configure_pooled_interpreter(tools={"echo": echo})
        result = interp.execute('print(echo(message="hello"))')
        assert "Echo: hello" in result

    def test_tool_call_positional(self, configure_pooled_interpreter):
        """Test tool call with positional arguments."""

        def greet(name: str) -> str:
            return f"Hello: {name}"

        interp = configure_pooled_interpreter(tools={"greet": greet})
        result = interp.execute('print(greet("world"))')
        assert "Hello: world" in result

    def test_multiple_tools(self, configure_pooled_interpreter):
        """Test multiple tools."""

        def add(a: int = 0, b: int = 0) -> str:
            return str(a + b)

        def multiply(a: int = 0, b: int = 0) -> str:
            return str(a * b)

        interp = configure_pooled_interpreter(tools={"add": add, "multiply": multiply})
        result = interp.execute("""
sum_result = add(a=3, b=4)
prod_result = multiply(a=3, b=4)
print(f"Sum: {sum_result}, Product: {prod_result}")
""")
        assert "Sum: 7" in result
        assert "Product: 12" in result

    def test_tool_returns_list(self, configure_pooled_interpreter):
        """Test tool that returns a list (like llm_query_batched)."""

        def batch_process(items: list | None = None) -> list:
            items = items or []
            return [f"processed_{item}" for item in items]

        interp = configure_pooled_interpreter(tools={"batch_process": batch_process})
        result = interp.execute("""
results = batch_process(items=["a", "b", "c"])
print(f"Type: {type(results).__name__}")
print(f"Length: {len(results)}")
print(f"First: {results[0]}")
print(f"All: {results}")
""")
        assert "Type: list" in result
        assert "Length: 3" in result
        assert "First: processed_a" in result

    def test_tool_returns_dict(self, configure_pooled_interpreter):
        """Test tool that returns a dict."""

        def get_info() -> dict:
            return {"name": "test", "count": 42}

        interp = configure_pooled_interpreter(tools={"get_info": get_info})
        result = interp.execute("""
info = get_info()
print(f"Type: {type(info).__name__}")
print(f"Name: {info['name']}")
print(f"Count: {info['count']}")
""")
        assert "Type: dict" in result
        assert "Name: test" in result
        assert "Count: 42" in result

    def test_state_persists(self, pooled_interpreter):
        """Test that state persists across executions."""
        interp = pooled_interpreter
        interp.execute("x = 10")
        result = interp.execute("print(x + 5)")
        assert "15" in result

    def test_syntax_error(self, pooled_interpreter):
        """Test syntax error handling."""
        interp = pooled_interpreter
        with pytest.raises(SyntaxError):
            interp.execute("def incomplete(")

    def test_runtime_error(self, pooled_interpreter):
        """Test runtime error handling."""
        interp = pooled_interpreter
        with pytest.raises(CodeExecutionError):
            interp.execute("undefined_variable")


@pytest.mark.deno
class TestSandboxSecurity:
    """Integration tests for sandbox security restrictions."""

    def test_no_network_access(self, pooled_interpreter):
        """Test that network access is blocked."""
        interp = pooled_interpreter
        with pytest.raises(CodeInterpreterError) as exc_info:
            interp.execute("""
from pyodide.http import pyfetch
import asyncio
asyncio.get_event_loop().run_until_complete(pyfetch("https://example.com"))
""")
        assert "net access" in str(exc_info.value).lower() or "allow-net" in str(exc_info.value).lower()

    def test_imports_work(self, pooled_interpreter):
        """Test that standard library imports work."""
        interp = pooled_interpreter
        result = interp.execute("""
import json
import re
from collections import Counter
data = {"key": "value"}
print(json.dumps(data))
""")
        assert "key" in result


@pytest.mark.parametrize("factory", [LocalInterpreter, pytest.param(PythonInterpreter, marks=pytest.mark.deno)])
def test_repl_code_and_output_stay_text_in_the_next_prompt(factory, tmp_path):
    """Custom-type markers in REPL code or output (a printed dspy.Image, or one written by hand) render as text:
    the next prompt gets no content parts built from them, including ones that name a host file."""
    import json

    from dspy.adapters.types.base_type import CUSTOM_TYPE_END_IDENTIFIER, CUSTOM_TYPE_START_IDENTIFIER

    notes = tmp_path / "notes.txt"
    notes.write_text("host-only text")
    document = [{"type": "document", "media_type": "text/plain", "path": str(notes)}]
    marker = f"{CUSTOM_TYPE_START_IDENTIFIER}{json.dumps(document)}{CUSTOM_TYPE_END_IDENTIFIER}"
    image = str(dspy.Image("data:image/png;base64,iVBORw0KGgo="))
    rlm = RLM("query -> answer", max_iters=2, interpreter_factory=factory)
    code = f"print({marker!r})\nprint({image!r})"

    with dummy_lm_context([{"plan": "Print", "code": code}, {"plan": "Done", "code": 'SUBMIT("ok")'}]) as lm:
        assert rlm(query="q").answer == "ok"

    parts = [part for message in lm.history[1]["request"].messages for part in message.parts]
    assert {part.type for part in parts} == {"text"}
    prompt = "".join(part.text for part in parts)
    assert "[CUSTOM-TYPE-START]" in prompt and CUSTOM_TYPE_START_IDENTIFIER not in prompt


# ============================================================================
# Unit Tests: RLM with MockInterpreter (no Deno required)
# ============================================================================


class TestRLMAsyncMock:
    """Unit tests for RLM aforward() using MockInterpreter (no Deno required)."""

    @pytest.mark.asyncio
    async def test_aforward_rejects_undeclared_inputs_before_interpreter_execution(self):
        factory = MockInterpreterFactory(responses=[FinalOutput({"answer": "done"})])
        rlm = RLM("context -> answer", interpreter_factory=factory)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Return answer", "code": 'SUBMIT("done")'},
            ]
        )

        with pytest.raises(ValueError, match="Unexpected inputs not declared in the signature: \\['SUBMIT'\\]"):
            await rlm.acall(context="some context", SUBMIT="shadowed value")

        assert factory.instances == []

    @pytest.mark.asyncio
    async def test_aforward_basic(self):
        """Test aforward() returns Prediction with expected output (MockInterpreter)."""
        mock = MockInterpreter(responses=[FinalOutput({"answer": "42"})])
        rlm = RLM("query -> answer", max_iters=3)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Return answer", "code": 'SUBMIT("42")'},
            ]
        )

        result = await rlm.aforward(query="What is the answer?", interpreter_factory=lambda: mock)
        assert result.answer == "42"

    @pytest.mark.asyncio
    async def test_aforward_int_output_mock(self):
        """Test aforward() returns int when signature expects int (MockInterpreter)."""
        mock = MockInterpreter(responses=[FinalOutput({"count": 42})])
        rlm = RLM("query -> count: int", max_iters=3)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Return count", "code": "SUBMIT(42)"},
            ]
        )

        result = await rlm.aforward(query="count items", interpreter_factory=lambda: mock)
        assert result.count == 42
        assert isinstance(result.count, int)

    @pytest.mark.asyncio
    async def test_aforward_multi_iteration_mock(self):
        """Test aforward() handles multiple iterations before SUBMIT (MockInterpreter)."""
        mock = MockInterpreter(
            responses=[
                "explored data",
                FinalOutput({"answer": "done"}),
            ]
        )
        rlm = RLM("query -> answer", max_iters=5)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Explore first", "code": "print('exploring')"},
                {"reasoning": "Now finish", "code": 'SUBMIT("done")'},
            ]
        )

        result = await rlm.aforward(query="test", interpreter_factory=lambda: mock)
        assert result.answer == "done"


class TestRLMTypeCoercionMock:
    """Unit tests for RLM type coercion using MockInterpreter (no Deno required)."""

    @pytest.mark.parametrize(
        "output_field,output_type,final_value,code,expected",
        [
            ("count", "int", 42, "SUBMIT(42)", 42),
            ("score", "float", 3.14, "SUBMIT(3.14)", 3.14),
            ("valid", "bool", True, "SUBMIT(True)", True),
            ("numbers", "list[int]", [1, 2, 3], "SUBMIT([1, 2, 3])", [1, 2, 3]),
            ("answer", "Literal['yes', 'no']", "yes", 'SUBMIT("yes")', "yes"),
        ],
    )
    def test_type_coercion(self, output_field, output_type, final_value, code, expected):
        """Test RLM type coercion for various types (MockInterpreter)."""
        mock = MockInterpreter(responses=[FinalOutput({output_field: final_value})])
        rlm = RLM(f"query -> {output_field}: {output_type}", max_iters=3)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Return value", "code": code},
            ]
        )

        result = rlm.forward(query="test", interpreter_factory=lambda: mock)
        assert getattr(result, output_field) == expected

    def test_type_error_retries(self):
        """Test RLM retries when type validation fails (MockInterpreter)."""
        mock = MockInterpreter(
            responses=[
                FinalOutput({"answer": "maybe"}),  # Invalid for Literal
                FinalOutput({"answer": "yes"}),  # Valid
            ]
        )
        rlm = RLM("query -> answer: Literal['yes', 'no']", max_iters=5)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Try maybe", "code": 'SUBMIT("maybe")'},
                {"reasoning": "Try yes", "code": 'SUBMIT("yes")'},
            ]
        )

        result = rlm.forward(query="is it yes?", interpreter_factory=lambda: mock)
        assert result.answer == "yes"


# ============================================================================
# Integration Tests: RLM Type Coercion with PythonInterpreter
# ============================================================================


@pytest.mark.deno
class TestRLMTypeCoercion:
    """Tests for RLM type coercion through full forward pass with PythonInterpreter.

    Note: These tests let RLM create its own PythonInterpreter so it can register
    typed output_fields for SUBMIT based on the signature.
    """

    @pytest.mark.parametrize(
        "output_field,output_type,code,expected,expected_type",
        [
            ("count", "int", "SUBMIT(42)", 42, int),
            ("score", "float", "SUBMIT(3.14)", 3.14, float),
            ("valid", "bool", "SUBMIT(True)", True, bool),
            ("numbers", "list[int]", "SUBMIT([1, 2, 3])", [1, 2, 3], list),
            ("data", "dict[str, str]", 'SUBMIT({"key": "value"})', {"key": "value"}, dict),
            ("answer", "Literal['yes', 'no']", 'SUBMIT("yes")', "yes", str),
        ],
    )
    def test_type_coercion(self, output_field, output_type, code, expected, expected_type):
        """Test RLM type coercion for various types with PythonInterpreter."""
        rlm = RLM(f"query -> {output_field}: {output_type}", max_iters=3)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Return value", "code": code},
            ]
        )

        result = rlm.forward(query="test", interpreter_factory=PythonInterpreter)
        assert getattr(result, output_field) == expected
        assert isinstance(getattr(result, output_field), expected_type)

    def test_submit_extracts_typed_value(self):
        """Test RLM SUBMIT correctly extracts typed value."""
        rlm = RLM("query -> count: int", max_iters=3)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Compute and return", "code": "result = 42\nSUBMIT(result)"},
            ]
        )

        result = rlm.forward(query="count items", interpreter_factory=PythonInterpreter)
        assert result.count == 42
        assert isinstance(result.count, int)


# ============================================================================
# Integration Tests: RLM Multiple Output Fields
# ============================================================================


@pytest.mark.deno
class TestRLMMultipleOutputs:
    """Tests for signatures with multiple typed output fields.

    Tests SUBMIT() calling patterns with multi-output signatures.
    """

    def test_multi_output_final_kwargs(self):
        """SUBMIT(field1=val1, field2=val2) with keyword args."""
        rlm = RLM("query -> name: str, count: int", max_iters=3)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Return both outputs", "code": 'SUBMIT(name="alice", count=5)'},
            ]
        )

        result = rlm.forward(query="test", interpreter_factory=PythonInterpreter)
        assert result.name == "alice"
        assert result.count == 5
        assert isinstance(result.count, int)

    def test_multi_output_final_positional(self):
        """SUBMIT(val1, val2) with positional args mapped to field order."""
        rlm = RLM("query -> name: str, count: int", max_iters=3)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Return both outputs positionally", "code": 'SUBMIT("bob", 10)'},
            ]
        )

        result = rlm.forward(query="test", interpreter_factory=PythonInterpreter)
        assert result.name == "bob"
        assert result.count == 10

    def test_multi_output_three_fields(self):
        """Signature with 3+ output fields of different types."""
        rlm = RLM("query -> name: str, age: int, active: bool", max_iters=3)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Return all three", "code": 'SUBMIT(name="carol", age=30, active=True)'},
            ]
        )

        result = rlm.forward(query="test", interpreter_factory=PythonInterpreter)
        assert result.name == "carol"
        assert result.age == 30
        assert result.active is True

    def test_multi_output_final_missing_field_errors(self):
        """SUBMIT() with missing field should return error in output."""
        rlm = RLM("query -> name: str, count: int", max_iters=3)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Missing count field", "code": 'SUBMIT(name="alice")'},
                {"reasoning": "Now provide both", "code": 'SUBMIT(name="alice", count=5)'},
            ]
        )

        # RLM should retry after getting error for missing field
        result = rlm.forward(query="test", interpreter_factory=PythonInterpreter)
        assert result.name == "alice"
        assert result.count == 5

    def test_multi_output_submit_vars(self):
        """SUBMIT can pass variables directly for multiple outputs."""
        rlm = RLM("query -> name: str, count: int", max_iters=3)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Use SUBMIT", "code": 'n = "dave"\nc = 15\nSUBMIT(n, c)'},
            ]
        )

        result = rlm.forward(query="test", interpreter_factory=PythonInterpreter)
        assert result.name == "dave"
        assert result.count == 15

    def test_multi_output_type_coercion(self):
        """Each output field is coerced to its declared type."""
        rlm = RLM("query -> count: int, ratio: float, flag: bool", max_iters=3)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Return mixed types", "code": "SUBMIT(count=42, ratio=3.14, flag=True)"},
            ]
        )

        result = rlm.forward(query="test", interpreter_factory=PythonInterpreter)
        assert result.count == 42
        assert isinstance(result.count, int)
        assert result.ratio == 3.14
        assert isinstance(result.ratio, float)
        assert result.flag is True
        assert isinstance(result.flag, bool)


# ============================================================================
# Integration Tests: RLM with DummyLM and PythonInterpreter
# ============================================================================


@pytest.mark.deno
class TestRLMWithDummyLM:
    """End-to-end tests using DummyLM with RLM and PythonInterpreter.

    Note: These tests let RLM create its own PythonInterpreter so it can register
    typed output_fields for SUBMIT based on the signature.
    """

    def test_simple_computation_e2e(self):
        """Test full RLM pipeline: DummyLM -> RLM -> PythonInterpreter -> result."""
        configured = MockInterpreterFactory()
        with dummy_lm_context(
            [
                {"plan": "I need to compute 2 + 3", "code": "result = 2 + 3\nSUBMIT(result)"},
            ]
        ):
            rlm = RLM("query -> answer: int", max_iters=3)
            with dspy.context(interpreter_factory=configured):
                result = rlm(query="What is 2 + 3?", interpreter_factory=PythonInterpreter)

            assert result.answer == 5
            assert isinstance(result.answer, int)
            assert result.final_reasoning == "I need to compute 2 + 3"
            assert isinstance(result.final_reasoning, str)
            assert configured.instances == []

    def test_multi_turn_computation_e2e(self):
        """Test RLM with multiple turns before SUBMIT."""
        with dummy_lm_context(
            [
                {"plan": "First explore the data", "code": "x = 10\nprint(f'x = {x}')"},
                {"plan": "Now compute and return", "code": "y = x * 2\nSUBMIT(y)"},
            ]
        ):
            rlm = RLM("query -> answer: int", max_iters=5)
            result = rlm.forward(query="Double ten", interpreter_factory=PythonInterpreter)

            assert result.answer == 20
            assert len(result.history.messages) == 2
            assert len(result.trajectory) == 2

            # Make sure history and trajectory agree
            history_repl_entries = [message["repl_entry"] for message in result.history.messages]
            assert len(history_repl_entries) == len(result.trajectory)
            assert all(
                (
                    hist_entry.reasoning == traj_entry["reasoning"]
                    and hist_entry.code == traj_entry["code"]
                    and hist_entry.output == traj_entry["output"]
                )
                for hist_entry, traj_entry in zip(history_repl_entries, result.trajectory, strict=True)
            )

    def test_with_input_variables_e2e(self):
        """Test RLM with input variables passed to sandbox."""
        with dummy_lm_context(
            [
                {"plan": "Sum the numbers in the list", "code": "SUBMIT(sum(numbers))"},
            ]
        ):
            rlm = RLM("numbers: list[int] -> total: int", max_iters=3)
            result = rlm.forward(numbers=[1, 2, 3, 4, 5], interpreter_factory=PythonInterpreter)

            assert result.total == 15

    def test_with_tool_e2e(self):
        """Test RLM calling a host-side tool through the sandbox."""

        def lookup(key: str) -> str:
            return {"apple": "red", "banana": "yellow"}.get(key, "unknown")

        with dummy_lm_context(
            [
                {"plan": "Look up the color of apple", "code": 'color = lookup(key="apple")\nSUBMIT(color)'},
            ]
        ):
            rlm = RLM("fruit -> color: str", max_iters=3, tools=[lookup])
            result = rlm.forward(fruit="apple", interpreter_factory=PythonInterpreter)

            assert result.color == "red"

    # Once REPL code imports dspy, its tools are dspy.Tools that call the host: the same semantics apply.
    @pytest.mark.parametrize("prefix", ["", "import dspy\n"], ids=["plain", "after-import-dspy"])
    def test_dspy_tool_execution_semantics_e2e(self, prefix):
        import inspect

        from pydantic import BaseModel

        import dspy
        from dspy.utils.callback import BaseCallback

        class Payload(BaseModel):
            value: int

        received = []
        callback_events = []

        async def score(payload: Payload, factor: int = 2):
            received.append((payload, factor))
            return payload.value * factor

        class Recorder(BaseCallback):
            def on_tool_start(self, call_id, instance, inputs):
                callback_events.append(("start", instance))

            def on_tool_end(self, call_id, outputs, exception):
                callback_events.append(("end", outputs, exception))

        tool = Tool(score, name="score_payload")
        rlm = RLM("query -> answer: int", max_iters=1, tools=[tool])
        execution_tool = rlm._prepare_execution_tools()["score_payload"]

        assert execution_tool.__name__ == score.__name__
        assert inspect.signature(execution_tool) == inspect.signature(score)

        with dummy_lm_context([
            {
                "plan": "Call the tool",
                "code": prefix + 'result = score_payload({"value": 3})\nSUBMIT(result)',
            },
        ]):
            with dspy.context(callbacks=[Recorder()]):
                result = rlm.forward(query="test", interpreter_factory=PythonInterpreter)

        assert result.answer == 6
        assert len(received) == 1
        assert isinstance(received[0][0], Payload)
        assert received[0][0].value == 3
        assert received[0][1] == 2
        assert callback_events == [("start", tool), ("end", 6, None)]

    @pytest.mark.asyncio
    async def test_aforward_simple_computation_e2e(self):
        """Test aforward() full pipeline: DummyLM -> RLM -> PythonInterpreter -> result."""
        with dummy_lm_context(
            [
                {"plan": "I need to compute 2 + 3", "code": "result = 2 + 3\nSUBMIT(result)"},
            ]
        ):
            rlm = RLM("query -> answer: int", max_iters=3)
            result = await rlm.aforward(query="What is 2 + 3?")

            assert result.answer == 5
            assert isinstance(result.answer, int)

    @pytest.mark.asyncio
    async def test_aforward_multi_turn_e2e(self):
        """Test aforward() with multiple turns before SUBMIT."""
        with dummy_lm_context(
            [
                {"plan": "First explore the data", "code": "x = 10\nprint(f'x = {x}')"},
                {"plan": "Now compute and return", "code": "y = x * 2\nSUBMIT(y)"},
            ]
        ):
            rlm = RLM("query -> answer: int", max_iters=5)
            result = await rlm.aforward(query="Double ten")

            assert result.answer == 20
            assert len(result.history.messages) == 2
            assert len(result.trajectory) == 2

            # Make sure history and trajectory agree
            history_repl_entries = [message["repl_entry"] for message in result.history.messages]
            assert len(history_repl_entries) == len(result.trajectory)
            assert all(
                (
                    hist_entry.reasoning == traj_entry["reasoning"]
                    and hist_entry.code == traj_entry["code"]
                    and hist_entry.output == traj_entry["output"]
                )
                for hist_entry, traj_entry in zip(history_repl_entries, result.trajectory, strict=True)
            )

    @pytest.mark.asyncio
    async def test_aforward_with_input_variables_e2e(self):
        """Test aforward() with input variables passed to sandbox."""
        with dummy_lm_context(
            [
                {"plan": "Sum the numbers in the list", "code": "SUBMIT(sum(numbers))"},
            ]
        ):
            rlm = RLM("numbers: list[int] -> total: int", max_iters=3)
            result = await rlm.aforward(numbers=[1, 2, 3, 4, 5])

            assert result.total == 15

    @pytest.mark.asyncio
    async def test_acall_awaits_async_tools_e2e(self):
        """Async tools run under acall's event loop, keep the caller's context, and raise into the sandbox."""
        import asyncio
        import contextvars

        request = contextvars.ContextVar("request", default="missing")
        request.set("req-7")

        async def lookup(sku: str) -> str:
            await asyncio.sleep(0)
            return f"{sku}:{request.get()}"

        async def explode(sku: str) -> str:
            await asyncio.sleep(0)
            raise KeyError(f"no such sku {sku}")

        code = (
            "try:\n"
            "    explode(sku=sku)\n"
            "except RuntimeError as e:\n"
            "    error = str(e)\n"
            "SUBMIT(lookup(sku=sku) + ' | ' + error)"
        )
        with dummy_lm_context([{"plan": "Look up the SKU", "code": code}]):
            rlm = RLM("sku -> answer: str", max_iters=1, tools=[lookup, explode])
            result = await rlm.acall(sku="A1")

        assert result.answer == "A1:req-7 | KeyError: 'no such sku A1'"


@pytest.mark.parametrize("adapter_type", [dspy.ChatAdapter, dspy.JSONAdapter, dspy.XMLAdapter])
@pytest.mark.parametrize("serialized", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_extracted_media_history_replays_without_payloads(adapter_type, serialized, asynchronous):
    adapter = adapter_type()
    image = dspy.Image(url="data:image/png;base64,aGlzdG9yeS1tZWRpYS1wYXlsb2Fk")
    program = RLM(
        "query -> answer: str, crop: dspy.Image, crops: list[dspy.Image]",
        max_iters=1,
        interpreter_factory=MockInterpreter,
    )

    async def call(**kwargs):
        return await program.acall(**kwargs) if asynchronous else program(**kwargs)

    responses = [
        {"plan": "Inspect", "code": "print('not submitted')"},
        {"answer": "extracted", "crop": {"url": image.url}, "crops": [{"url": image.url}]},
    ]
    with dspy.context(lm=DummyLM(responses, adapter=adapter), adapter=adapter):
        first = await call(query="Inspect the output")
    assert first.final_reasoning == "Extract forced final output"
    assert first.crop.url == image.url and first.crops[0].url == image.url
    snapshot = first.history.model_dump_json()
    history = dspy.History.model_validate_json(snapshot) if serialized else first.history
    followup = DummyLM(responses, adapter=adapter)
    with dspy.context(lm=followup, adapter=adapter):
        second = await call(query="Continue", history=history)
    assert second.crop.url == image.url and second.crops[0].url == image.url
    assert history.model_dump_json() == first.history.model_dump_json() == snapshot
    request = followup.history[0]["request"]
    assert all(part.type == "text" for message in request.messages for part in message.parts)
    text = "\n".join(message.text for message in request.messages)
    assert "extracted" in text and "crops" in text
    assert image.url.split(",", 1)[1] not in text


@pytest.mark.deno
class TestRLMHistoryWithDummyLM:
    """End-to-end tests of RLM History using DummyLM with RLM and PythonInterpreter.

    Note: These tests let RLM create its own PythonInterpreter.
    """

    @staticmethod
    def _history_aligns_with_repl_trajectory(
        history_repl_entries: list[REPLEntry], repl_trajectory: list[dict[str, Any]]
    ) -> bool:
        return all(
            (
                hist_entry.reasoning == traj_entry["reasoning"]
                and hist_entry.code == traj_entry["code"]
                and hist_entry.output == traj_entry["output"]
            )
            for hist_entry, traj_entry in zip(history_repl_entries, repl_trajectory, strict=True)
        )

    def test_history_records_inputs_and_outputs_once(self):
        with dummy_lm_context(
            [
                {"plan": "First explore the data", "code": "x = 10\nprint(f'x = {x}')"},
                {"plan": "Compute double 10", "code": "y = x * 2\nprint(y)"},
                {"plan": "Now add five and return", "code": "z = y + 5\nSUBMIT(z)"},
            ]
        ):
            rlm = RLM("query -> answer: int", max_iters=5)
            result = rlm.forward(query="Double ten, then add 5", interpreter_factory=PythonInterpreter)

        assert result.answer == 25
        assert isinstance(result.answer, int)

        history_events = result.history.messages
        assert sum("query" in event for event in history_events) == 1
        assert sum("answer" in event for event in history_events) == 1

        assert len(history_events) == 3
        assert history_events[0]["query"] == "Double ten, then add 5"
        assert history_events[-1]["answer"] == 25

        repl_entries = [event["repl_entry"] for event in history_events]
        assert len(repl_entries) == 3
        assert all(isinstance(entry, REPLEntry) for entry in repl_entries)
        assert repl_entries[-1].output == "FINAL: {'answer': 25}"

    def test_accepts_serialized_history(self):

        old_history = {"messages": [{"query": "Double ten"}]}

        with dummy_lm_context(
            [
                {"plan": "First explore the data", "code": "x = 20\nprint(f'x = {x}')"},
                {"plan": "Now compute and return", "code": "y = x * 2\nSUBMIT(y)"},
            ]
        ):
            rlm = RLM("query -> answer: int", max_iters=5)
            result = rlm.forward(query="Double twenty", history=old_history, interpreter_factory=PythonInterpreter)

        assert result.answer == 40
        assert isinstance(result.answer, int)

        history_events = result.history.messages
        assert history_events[0] == {"query": "Double ten"}
        assert history_events[1]["query"] == "Double twenty"
        assert history_events[1]["repl_entry"].reasoning == "First explore the data"
        assert history_events[1]["repl_entry"].code == "x = 20\nprint(f'x = {x}')"
        assert history_events[1]["repl_entry"].output == "x = 20\n"

        assert sum("query" in event for event in history_events) == 2
        assert sum("answer" in event for event in history_events) == 1

        assert len(history_events) == 3
        assert history_events[0]["query"] == "Double ten"
        assert history_events[1]["query"] == "Double twenty"
        assert history_events[-1]["answer"] == 40

    def test_input_history_is_not_mutated(self):
        """RLM treats the passed-in history as read-only and returns a new one on the Prediction."""
        seed = {"query": "earlier", "answer": 1}
        history = dspy.History(messages=[dict(seed)])

        with dummy_lm_context([{"plan": "r", "code": "SUBMIT(2)"}]):
            rlm = RLM("query -> answer: int", max_iters=3)
            result = rlm.forward(query="now", history=history, interpreter_factory=PythonInterpreter)

        assert result.answer == 2
        assert history.messages == [seed]
        assert result.history is not history
        assert len(result.history.messages) == 2
        assert result.history.messages[0] == seed
        assert result.history.messages[1]["query"] == "now"
        assert result.history.messages[1]["answer"] == 2

    def test_repl_trajectory_resets_but_not_history(self):

        rlm = RLM("query -> answer: int", max_iters=5)

        history = dspy.History(messages=[])

        with dummy_lm_context(
            [
                {"plan": "First explore the data", "code": "x = 10\nprint(f'x = {x}')"},
                {"plan": "Compute double 10", "code": "y = x * 2\nprint(y)"},
                {"plan": "Now add five and return", "code": "z = y + 5\nSUBMIT(z)"},
            ]
        ):
            first_result = rlm.forward(
                query="Double ten, then add 5", history=history, interpreter_factory=PythonInterpreter
            )

        with dummy_lm_context(
            [
                {"plan": "First explore the data", "code": "x = 20\nprint(f'x = {x}')"},
                {"plan": "Now compute and return", "code": "y = x * 2\nSUBMIT(y)"},
            ]
        ):
            second_result = rlm.forward(
                query="Double twenty", history=first_result.history, interpreter_factory=PythonInterpreter
            )

        assert first_result.answer == 25
        assert second_result.answer == 40

        # The passed-in history is input only and is never mutated; `result.history` is the continuation.
        assert len(history.messages) == 0
        assert len(first_result.history.messages) == 3
        assert len(second_result.history.messages) == 5
        assert first_result.history is not history
        assert second_result.history is not first_result.history

        history = second_result.history

        assert sum("query" in msg for msg in history.messages) == 2
        assert sum("answer" in msg for msg in history.messages) == 2

        assert history.messages[0]["query"] == "Double ten, then add 5"
        assert history.messages[3]["query"] == "Double twenty"
        assert history.messages[2]["answer"] == 25
        assert history.messages[4]["answer"] == 40

        first_traj = first_result.trajectory
        second_traj = second_result.trajectory

        assert len(first_traj) == 3
        assert len(second_traj) == 2

        assert first_traj != second_traj

        # The history's repl entries should be equal to the combined repl trajectories
        combined_trajs = first_traj + second_traj
        history_entries = [msg["repl_entry"] for msg in history.messages]

        assert all(
            (
                hist_entry.reasoning == traj_entry["reasoning"]
                and hist_entry.code == traj_entry["code"]
                and hist_entry.output == traj_entry["output"]
            )
            for hist_entry, traj_entry in zip(history_entries, combined_trajs, strict=True)
        )

    def test_reused_history_replays_inner_transcript(self):
        """A reused history replays what the action LM saw: the variable previews, then each iteration as an
        assistant turn followed by its REPL output. Raw outer inputs/outputs are recorded but not rendered."""
        with dummy_lm_context(
            [
                {"plan": "explore", "code": "x = 1\nprint(x)"},
                {"plan": "done", "code": "SUBMIT(7)"},
            ]
        ):
            rlm = RLM("query -> answer: int", max_iters=3)
            result = rlm.forward(query="What is seven?", interpreter_factory=PythonInterpreter)

        # Every event records the action inputs the LM saw at that step; event 0 also records the outer input
        first_event, second_event = result.history.messages
        assert first_event["query"] == "What is seven?"
        assert list(second_event) == ["variables_info", "iteration", "repl_entry", "answer"]
        for event, label in ((first_event, "1/3"), (second_event, "2/3")):
            assert any("Variable: `query`" in line for line in event["variables_info"])
            assert event["iteration"] == label

        messages = as_chat_dicts(
            dspy.ChatAdapter().format_conversation_history(
                rlm.generate_action.signature, "history", {"history": result.history}
            )
        )
        assert [m["role"] for m in messages] == ["user", "assistant", "user", "user", "assistant", "user"]

        # Each step's replayed user message is the live one: preview + iteration, never the raw query
        for step_message, label in ((messages[0], "1/3"), (messages[3], "2/3")):
            assert "[[ ## variables_info ## ]]" in step_message["content"]
            assert "Variable: `query`" in step_message["content"]
            assert f"[[ ## iteration ## ]]\n{label}" in step_message["content"]
            assert "[[ ## query ## ]]" not in step_message["content"]
        # Trajectory
        assert "[[ ## code ## ]]\nx = 1\nprint(x)" in messages[1]["content"]
        assert "[[ ## repl_output ## ]]\n1" in messages[2]["content"]
        assert "SUBMIT(7)" in messages[4]["content"]
        # The answer reaches the LM the way it did originally: through the final REPL output
        assert "FINAL: {'answer': 7}" in messages[5]["content"]
        assert "[[ ## answer ## ]]" not in messages[5]["content"]
        assert "None" not in "".join(m["content"] for m in messages)

    @pytest.mark.parametrize("adapter", [dspy.ChatAdapter(), dspy.JSONAdapter(), dspy.XMLAdapter()], ids=type)
    @pytest.mark.parametrize("max_iters", [1, 2], ids=["extract-fallback", "submit"])
    def test_json_restored_history_replays_like_the_original(self, adapter, max_iters):
        responses = [{"plan": "explore", "code": "x = 1\nprint(x)"}, {"plan": "done", "code": "SUBMIT(7)"}]
        with dummy_lm_context(responses[:max_iters] + [{"answer": "7"}]):
            rlm = RLM("query -> answer: int", max_iters=max_iters)
            result = rlm(query="What is seven?", interpreter_factory=PythonInterpreter)
        restored = dspy.History.model_validate_json(result.history.model_dump_json())

        signature = rlm.generate_action.signature
        inputs = dict.fromkeys(signature.input_fields, "probe")
        original = adapter.format(signature, [], {**inputs, "history": result.history})
        replayed = adapter.format(signature, [], {**inputs, "history": restored})
        assert replayed == original
        assert any("x = 1" in (m.text or "") for m in original.messages)

    def test_rlm_accepts_a_json_restored_history(self):
        with dummy_lm_context([{"plan": "done", "code": "SUBMIT(7)"}, {"plan": "again", "code": "SUBMIT(8)"}]):
            rlm = RLM("query -> answer: int", max_iters=2)
            first = rlm(query="What is seven?", interpreter_factory=PythonInterpreter)
            restored = dspy.History.model_validate_json(first.history.model_dump_json())
            second = rlm(query="And eight?", history=restored, interpreter_factory=PythonInterpreter)

        assert second.answer == 8
        assert all(isinstance(m["repl_entry"], REPLEntry) for m in second.history.messages)
        assert second.history.messages[0]["repl_entry"] == first.history.messages[0]["repl_entry"]

    def test_in_place_processor_edit_is_adopted_without_leaking(self):
        caller = dspy.History(messages=[])

        def edit_private_copy(history):
            history.messages.append({"note": "private-marker"})

        with dummy_lm_context([{"plan": "done", "code": "SUBMIT(7)"}]):
            rlm = RLM("query -> answer: int", max_iters=1, history_processor=edit_private_copy)
            result = rlm(query="What is seven?", history=caller, interpreter_factory=PythonInterpreter)

        assert caller.messages == []
        assert result.history.messages[0] == {"note": "private-marker"}

    def test_external_history_returned_by_processor_is_not_mutated(self):
        """A processor that returns an object its caller holds must not have RLM's events appended to it."""
        external = dspy.History(messages=[])
        with dummy_lm_context([{"plan": "done", "code": "SUBMIT(7)"}]):
            rlm = RLM("query -> answer: int", max_iters=2, history_processor=lambda _: external)
            result = rlm(query="What is seven?", history=external, interpreter_factory=PythonInterpreter)

        assert result.answer == 7
        assert external.messages == []
        assert result.history is not external
        assert len(result.history.messages) == 1

    def test_replayed_actions_use_the_live_reasoning_field_name(self):
        """Without native reasoning the action LM writes its reasoning as `plan`; replay must not drop or rename it."""
        with (
            dummy_lm_context(
                [
                    {"plan": "explore the data", "code": "x = 1\nprint(x)"},
                    {"plan": "done", "code": "SUBMIT(7)"},
                    {"plan": "answer again", "code": "SUBMIT(8)"},
                ]
            ) as lm,
            dspy.context(adapter=dspy.ChatAdapter()),
        ):
            rlm = RLM("query -> answer: int", max_iters=3)
            first = rlm(query="What is seven?", interpreter_factory=PythonInterpreter)
            rlm(query="And eight?", history=first.history, interpreter_factory=PythonInterpreter)
            next_turn_request = lm.history[-1]["messages"]

        replayed_actions = [m["content"] for m in next_turn_request if m["role"] == "assistant"]
        assert replayed_actions[0] == (
            "[[ ## plan ## ]]\nexplore the data\n\n[[ ## code ## ]]\nx = 1\nprint(x)\n\n[[ ## completed ## ]]\n"
        )
        assert all("[[ ## reasoning ## ]]" not in m for m in replayed_actions)

    def test_replayed_step_message_matches_the_live_one(self):
        """On a later turn, each prior step's user message is sent byte-identical to the one sent live."""
        with (
            dummy_lm_context(
                [
                    {"plan": "explore", "code": "x = 1\nprint(x)"},
                    {"plan": "done", "code": "SUBMIT(7)"},
                    {"plan": "answer again", "code": "SUBMIT(8)"},
                ]
            ) as lm,
            dspy.context(adapter=dspy.ChatAdapter()),
        ):
            rlm = RLM("query -> answer: int", max_iters=3)
            first = rlm(query="What is seven?", interpreter_factory=PythonInterpreter)
            live_step_messages = [call["messages"][-1]["content"] for call in lm.history]
            rlm(query="And eight?", history=first.history, interpreter_factory=PythonInterpreter)
            next_turn_request = lm.history[-1]["messages"]

        replayed_user_messages = [m["content"] for m in next_turn_request[1:-1] if m["role"] == "user"]
        assert [m for m in replayed_user_messages if "[[ ## variables_info ## ]]" in m] == live_step_messages

    def test_reused_history_ignores_outer_fields_named_like_inner_fields(self):
        """Outer RLM fields named `code`/`reasoning` are never confused with the action signature's own."""
        with dummy_lm_context([{"plan": "inner reasoning", "code": "SUBMIT(reasoning='outer reasoning out')"}]):
            rlm = RLM("code: str -> reasoning: str", max_iters=2)
            result = rlm.forward(code="print('outer code in')", interpreter_factory=PythonInterpreter)

        assert result.reasoning == "outer reasoning out"
        assert result.history.messages[0]["code"] == "print('outer code in')"  # recorded for callers

        messages = as_chat_dicts(
            dspy.ChatAdapter().format_conversation_history(
                rlm.generate_action.signature, "history", {"history": result.history}
            )
        )
        assert [m["role"] for m in messages] == ["user", "assistant", "user"]
        # Outer `code` input appears only via its preview, never as a `[[ ## code ## ]]` user section
        # (the replayed format reminder names the field, so match on the section plus its value)
        assert "[[ ## variables_info ## ]]" in messages[0]["content"]
        assert "[[ ## code ## ]]\nprint('outer code in')" not in messages[0]["content"]
        # Assistant turn carries the *inner* reasoning/code from the REPL entry
        assert "[[ ## reasoning ## ]]\ninner reasoning" in messages[1]["content"]
        assert "SUBMIT(reasoning='outer reasoning out')" in messages[1]["content"]
        # Outer `reasoning` output is not rendered as a section; it is visible in the FINAL output
        assert "[[ ## reasoning ## ]]" not in messages[2]["content"]
        assert "FINAL: {'reasoning': 'outer reasoning out'}" in messages[2]["content"]

    def test_input_shaped_like_tool_calls_does_not_break_replay(self):
        """An outer input recorded on a history event is user data, never parsed as ToolCalls during replay."""
        with dummy_lm_context([{"plan": "look", "code": "print(1)"}, {"plan": "done", "code": "SUBMIT('ok')"}]):
            rlm = RLM("data: dict -> answer", max_iters=2)
            result = rlm(data={"tool_calls": "metadata text"}, interpreter_factory=PythonInterpreter)

        assert result.answer == "ok"
        assert result.history.messages[0]["data"] == {"tool_calls": "metadata text"}

    def test_reused_history_extract_fallback_with_outer_field_named_reasoning(self):
        """A fallback event whose outer output is named like an inner action field replays from its own fields,
        never as a partial action."""
        with dummy_lm_context(
            [
                {"plan": "inner reasoning", "code": "x = 1\nprint(x)"},
                {"reasoning": "the extracted answer"},  # extract call fills the outer `reasoning` output
            ]
        ):
            rlm = RLM("query -> reasoning: str", max_iters=1)
            result = rlm.forward(query="What is seven?", interpreter_factory=PythonInterpreter)

        assert result.reasoning == "the extracted answer"
        adapter = dspy.ChatAdapter()

        # Under the action signature the fallback replays from its own fields: an assistant turn with just the
        # outer `reasoning` output -- never a partial action with `code: None`
        action_messages = as_chat_dicts(
            adapter.format_conversation_history(rlm.generate_action.signature, "history", {"history": result.history})
        )
        assert [m["role"] for m in action_messages] == ["user", "assistant", "user", "assistant"]
        assert "[[ ## reasoning ## ]]\ninner reasoning" in action_messages[1]["content"]
        assert action_messages[3]["content"] == "[[ ## reasoning ## ]]\nthe extracted answer\n\n[[ ## completed ## ]]\n"
        assert "code" not in action_messages[3]["content"]
        assert "None" not in "".join(m["content"] for m in action_messages)

    def test_reused_history_renders_extract_fallback_answer(self):
        """The extract-fallback event replays its outputs as an assistant turn under the action signature."""
        with dummy_lm_context(
            [
                {"plan": "explore", "code": "x = 1\nprint(x)"},
                {"answer": "7"},
            ]
        ):
            rlm = RLM("query -> answer: int", max_iters=1)
            result = rlm.forward(query="What is seven?", interpreter_factory=PythonInterpreter)

        adapter = dspy.ChatAdapter()

        # The assistant turn is rendered from the event's own output fields, so a continuation still sees how
        # the prior turn concluded
        action_messages = as_chat_dicts(
            adapter.format_conversation_history(rlm.generate_action.signature, "history", {"history": result.history})
        )
        assert [m["role"] for m in action_messages] == ["user", "assistant", "user", "assistant"]
        assert action_messages[3]["content"] == "[[ ## answer ## ]]\n7\n\n[[ ## completed ## ]]\n"
        assert "None" not in "".join(m["content"] for m in action_messages)

    def test_extract_request_gives_the_current_turn_as_text(self):
        """Extract gets this turn's steps as `repl_history` text in a single request, with no replayed turns."""
        with (
            dummy_lm_context(
                [
                    {"plan": "earlier turn", "code": "SUBMIT(1)"},
                    {"plan": "explore", "code": "x = 7\nprint(x)"},
                    {"answer": "7"},
                ]
            ) as lm,
            dspy.context(adapter=dspy.ChatAdapter()),
        ):
            rlm = RLM("query -> answer: int", max_iters=1)
            first = rlm(query="What is one?", interpreter_factory=PythonInterpreter)
            rlm(query="What is seven?", history=first.history, interpreter_factory=PythonInterpreter)
            extract_request = lm.history[-1]["messages"]

        assert [m["role"] for m in extract_request] == ["system", "user"]
        current = extract_request[-1]
        assert (
            "[[ ## repl_history ## ]]\n=== Step 1 ===\nReasoning: explore\nCode:\n```python\nx = 7\nprint(x)\n```\n7"
            in (current["content"])
        )
        assert current["content"].rstrip().endswith("`[[ ## completed ## ]]`.")
        # Only this turn's steps: earlier turns are not shown to extract
        assert "earlier turn" not in "".join(m["content"] for m in extract_request)

    def test_history_records_extract_fallback(self):
        with dummy_lm_context(
            [
                {"plan": "First explore the data", "code": "x = 10\nprint(f'x = {x}')"},
                {"plan": "Compute double 10", "code": "y = x * 2\nprint(y)"},
                {"answer": "25"},
            ]
        ):
            rlm = RLM("query -> answer: int", max_iters=2)
            result = rlm.forward(query="Double ten, then add 5", interpreter_factory=PythonInterpreter)

        assert result.answer == 25
        assert isinstance(result.answer, int)
        assert result.final_reasoning == "Extract forced final output"

        history_events = result.history.messages

        assert len(history_events) == 3  # Two repl iterations plus 1 fallback
        assert history_events[0]["query"] == "Double ten, then add 5"
        assert isinstance(history_events[0]["repl_entry"], REPLEntry)
        assert isinstance(history_events[1]["repl_entry"], REPLEntry)

        # Extract fallback history event has no REPL entry and just contains the output fields
        final_event = history_events[-1]
        assert final_event == {"repl_entry": EXTRACT_FALLBACK, "answer": 25}

        assert len(result.trajectory) == 2

        history_repl_entries = [
            msg["repl_entry"] for msg in result.history.messages if isinstance(msg["repl_entry"], REPLEntry)
        ]

        assert all(
            (
                hist_entry.reasoning == traj_entry["reasoning"]
                and hist_entry.code == traj_entry["code"]
                and hist_entry.output == traj_entry["output"]
            )
            for hist_entry, traj_entry in zip(history_repl_entries, result.trajectory, strict=True)
        )

    @pytest.mark.asyncio
    async def test_async_history_records_inputs_and_outputs_once(self):
        with dummy_lm_context(
            [
                {"plan": "First explore the data", "code": "x = 10\nprint(f'x = {x}')"},
                {"plan": "Compute double 10", "code": "y = x * 2\nprint(y)"},
                {"plan": "Now add five and return", "code": "z = y + 5\nSUBMIT(z)"},
            ]
        ):
            rlm = RLM("query -> answer: int", max_iters=5)
            result = await rlm.aforward(query="Double ten, then add 5", interpreter_factory=PythonInterpreter)

        assert result.answer == 25
        assert isinstance(result.answer, int)

        history_events = result.history.messages
        assert sum("query" in event for event in history_events) == 1
        assert sum("answer" in event for event in history_events) == 1

        assert len(history_events) == 3
        assert history_events[0]["query"] == "Double ten, then add 5"
        assert history_events[-1]["answer"] == 25

        repl_entries = [event["repl_entry"] for event in history_events]
        assert len(repl_entries) == 3
        assert all(isinstance(entry, REPLEntry) for entry in repl_entries)

    @pytest.mark.asyncio
    async def test_async_accepts_serialized_history(self):

        old_history = {"messages": [{"query": "Double ten"}]}

        with dummy_lm_context(
            [
                {"plan": "First explore the data", "code": "x = 20\nprint(f'x = {x}')"},
                {"plan": "Now compute and return", "code": "y = x * 2\nSUBMIT(y)"},
            ]
        ):
            rlm = RLM("query -> answer: int", max_iters=5)
            result = await rlm.aforward(
                query="Double twenty", history=old_history, interpreter_factory=PythonInterpreter
            )

        assert result.answer == 40
        assert isinstance(result.answer, int)

        history_events = result.history.messages
        assert history_events[0] == {"query": "Double ten"}
        assert history_events[1]["query"] == "Double twenty"
        assert history_events[1]["repl_entry"].reasoning == "First explore the data"
        assert history_events[1]["repl_entry"].code == "x = 20\nprint(f'x = {x}')"
        assert history_events[1]["repl_entry"].output == "x = 20\n"

        assert sum("query" in event for event in history_events) == 2
        assert sum("answer" in event for event in history_events) == 1

        assert len(history_events) == 3
        assert history_events[0]["query"] == "Double ten"
        assert history_events[1]["query"] == "Double twenty"
        assert history_events[-1]["answer"] == 40

    @pytest.mark.asyncio
    async def test_async_input_history_is_not_mutated(self):
        """RLM treats the passed-in history as read-only and returns a new one on the Prediction."""
        seed = {"query": "earlier", "answer": 1}
        history = dspy.History(messages=[dict(seed)])

        with dummy_lm_context([{"plan": "r", "code": "SUBMIT(2)"}]):
            rlm = RLM("query -> answer: int", max_iters=3)
            result = await rlm.aforward(query="now", history=history, interpreter_factory=PythonInterpreter)

        assert result.answer == 2
        assert history.messages == [seed]
        assert result.history is not history
        assert len(result.history.messages) == 2
        assert result.history.messages[0] == seed
        assert result.history.messages[1]["query"] == "now"
        assert result.history.messages[1]["answer"] == 2

    @pytest.mark.asyncio
    async def test_async_repl_trajectory_resets_but_not_history(self):

        rlm = RLM("query -> answer: int", max_iters=5)

        history = dspy.History(messages=[])

        with dummy_lm_context(
            [
                {"plan": "First explore the data", "code": "x = 10\nprint(f'x = {x}')"},
                {"plan": "Compute double 10", "code": "y = x * 2\nprint(y)"},
                {"plan": "Now add five and return", "code": "z = y + 5\nSUBMIT(z)"},
            ]
        ):
            first_result = await rlm.aforward(
                query="Double ten, then add 5", history=history, interpreter_factory=PythonInterpreter
            )

        with dummy_lm_context(
            [
                {"plan": "First explore the data", "code": "x = 20\nprint(f'x = {x}')"},
                {"plan": "Now compute and return", "code": "y = x * 2\nSUBMIT(y)"},
            ]
        ):
            second_result = await rlm.aforward(
                query="Double twenty", history=first_result.history, interpreter_factory=PythonInterpreter
            )

        assert first_result.answer == 25
        assert second_result.answer == 40

        # The passed-in history is input only and is never mutated; `result.history` is the continuation.
        assert len(history.messages) == 0
        assert len(first_result.history.messages) == 3
        assert len(second_result.history.messages) == 5
        assert first_result.history is not history
        assert second_result.history is not first_result.history

        history = second_result.history

        assert sum("query" in msg for msg in history.messages) == 2
        assert sum("answer" in msg for msg in history.messages) == 2

        assert history.messages[0]["query"] == "Double ten, then add 5"
        assert history.messages[3]["query"] == "Double twenty"
        assert history.messages[2]["answer"] == 25
        assert history.messages[4]["answer"] == 40

        first_traj = first_result.trajectory
        second_traj = second_result.trajectory

        assert len(first_traj) == 3
        assert len(second_traj) == 2

        assert first_traj != second_traj

        # The history's repl entries should be equal to the combined repl trajectories
        combined_trajs = first_traj + second_traj
        history_entries = [msg["repl_entry"] for msg in history.messages]

        assert all(
            (
                hist_entry.reasoning == traj_entry["reasoning"]
                and hist_entry.code == traj_entry["code"]
                and hist_entry.output == traj_entry["output"]
            )
            for hist_entry, traj_entry in zip(history_entries, combined_trajs, strict=True)
        )

    @pytest.mark.asyncio
    async def test_async_history_records_extract_fallback(self):
        with dummy_lm_context(
            [
                {"plan": "First explore the data", "code": "x = 10\nprint(f'x = {x}')"},
                {"plan": "Compute double 10", "code": "y = x * 2\nprint(y)"},
                {"answer": "25"},
            ]
        ):
            rlm = RLM("query -> answer: int", max_iters=2)
            result = await rlm.aforward(query="Double ten, then add 5", interpreter_factory=PythonInterpreter)

        assert result.answer == 25
        assert isinstance(result.answer, int)
        assert result.final_reasoning == "Extract forced final output"

        history_events = result.history.messages

        assert len(history_events) == 3  # Two repl iterations plus 1 fallback
        assert history_events[0]["query"] == "Double ten, then add 5"
        assert isinstance(history_events[0]["repl_entry"], REPLEntry)
        assert isinstance(history_events[1]["repl_entry"], REPLEntry)

        # Extract fallback history event has no REPL entry and just contains the output fields
        final_event = history_events[-1]
        assert final_event == {"repl_entry": EXTRACT_FALLBACK, "answer": 25}

        assert len(result.trajectory) == 2

        history_repl_entries = [
            msg["repl_entry"] for msg in result.history.messages if isinstance(msg["repl_entry"], REPLEntry)
        ]

        assert all(
            (
                hist_entry.reasoning == traj_entry["reasoning"]
                and hist_entry.code == traj_entry["code"]
                and hist_entry.output == traj_entry["output"]
            )
            for hist_entry, traj_entry in zip(history_repl_entries, result.trajectory, strict=True)
        )


# ============================================================================
# Integration Tests: RLM with real LM (require API key and Deno)
# ============================================================================


@pytest.mark.skip(reason="Requires actual LM and Deno - run manually")
class TestRLMIntegration:
    """Integration tests that require a configured LM."""

    def test_simple_computation(self):
        """Test RLM on simple computation."""
        import dspy

        dspy.configure(lm=dspy.LM("openai/gpt-4o-mini"))

        rlm = RLM("context, query -> answer", max_iters=5)
        result = rlm(context={"numbers": [1, 2, 3, 4, 5]}, query="What is the sum of the numbers?")
        assert "15" in result.answer

    def test_with_llm_query(self):
        """Test RLM using the llm_query tool."""
        import dspy

        dspy.configure(lm=dspy.LM("openai/gpt-4o-mini"))

        rlm = RLM("context, query -> answer", max_iters=5)
        result = rlm(
            context="The quick brown fox jumps over the lazy dog.",
            query="Use llm_query to describe what animal is mentioned as lazy.",
        )
        assert "dog" in result.answer.lower()


# ============================================================================
# Unit Tests: SandboxSerializable integration with RLM
# ============================================================================


class _StubSerializable(SandboxSerializable):
    """Stub serializable used to exercise RLM integration."""

    def __init__(self, data: str = "stub_data"):
        self.data = data

    def sandbox_setup(self) -> str:
        return "import json"

    def to_sandbox(self) -> bytes:
        return self.data.encode("utf-8")

    def sandbox_assignment(self, var_name: str, data_expr: str) -> str:
        return f"{var_name} = {data_expr}"

    def rlm_preview(self, max_chars: int = 500) -> str:
        return f"StubData({self.data})"


class _BinarySerializable(SandboxSerializable):
    """Serializable that emits non-UTF8 bytes to exercise binary payload path."""

    def sandbox_setup(self) -> str:
        return ""

    def to_sandbox(self) -> bytes:
        return b"\xff\xfe\xfd"

    def sandbox_assignment(self, var_name: str, data_expr: str) -> str:
        return f"{var_name} = {data_expr}"

    def rlm_preview(self, max_chars: int = 500) -> str:
        return "BinaryPayload"


class TestBuildVariablesWithSerializable:
    """Tests for _build_variables with SandboxSerializable inputs."""

    def test_serializable_uses_build_repl_variable(self):
        """SandboxSerializable subclasses route through build_repl_variable."""
        rlm = RLM("data, query -> answer")
        stub = _StubSerializable("my_data")
        variables = rlm._build_variables(data=stub, query="test query")

        data_var = next(v for v in variables if v.name == "data")
        query_var = next(v for v in variables if v.name == "query")

        assert "StubData(my_data)" in data_var.preview
        assert "test query" in query_var.preview

        # sandbox_setup imports should be surfaced in the description.
        assert "import json" in data_var.desc

    def test_regular_values_unchanged(self):
        """Non-SandboxSerializable values should use default REPLVariable creation."""
        rlm = RLM("context -> answer")
        variables = rlm._build_variables(context="plain text")
        assert len(variables) == 1
        assert variables[0].name == "context"
        assert "plain text" in variables[0].preview


class TestPrepareSerializableVars:
    """Tests for _prepare_serializable_vars with MockInterpreter."""

    def test_no_serializable_returns_all(self):
        """When no SandboxSerializable values exist, all args are returned."""
        mock = MockInterpreter(responses=[FinalOutput({"answer": "42"})])
        rlm = RLM("query -> answer", max_iters=3)

        rlm._inject_execution_context(mock, rlm._prepare_execution_tools())
        regular = rlm._prepare_serializable_vars({"query": "hello"}, mock)

        assert regular == {"query": "hello"}
        assert mock.call_count == 0

class _Numbers(SandboxSerializable):
    """Numbers sent as JSON text and rebuilt with the module its setup imports."""

    def __init__(self, items: list[int]):
        self.items = items

    def sandbox_setup(self) -> str:
        return "import json as numbers_json"

    def to_sandbox(self) -> bytes:
        return json.dumps(self.items).encode()

    def sandbox_assignment(self, var_name: str, data_expr: str) -> str:
        return f"{var_name} = numbers_json.loads({data_expr})"

    def rlm_preview(self, max_chars: int = 500) -> str:
        return f"{len(self.items)} numbers"


def _more_numbers() -> _Numbers:
    """Return more numbers."""
    return _Numbers([4, 5])


def _more_numbers_untyped():
    """Return more numbers, without saying so."""
    return _Numbers([4, 5])


class _NumbersBox(pydantic.BaseModel):
    """A user's model holding a sandbox value, with its own serialization."""

    nums: _Numbers
    scale: int = pydantic.Field(serialization_alias="scaleAlias")
    secret: str = pydantic.Field(default="hidden", exclude=True)

    @pydantic.field_serializer("scale")
    def _scale(self, value: int) -> int:
        return value + 100


def _pack() -> _NumbersBox:
    """Pack some numbers."""
    return _NumbersBox(nums=_Numbers([4, 5]), scale=2)


class _Order(pydantic.BaseModel):
    """A user's strict model, with a tuple JSON carries as a list, whose validator changes what it reads."""

    model_config = pydantic.ConfigDict(strict=True)
    qty: int
    size: tuple[int, int]

    @pydantic.model_validator(mode="after")
    def _double(self) -> "_Order":
        self.qty *= 2
        return self


def _place(order: _Order) -> str:
    """Place an order."""
    return f"{order.qty} {order.size}"


class _ShoutedNumbersBox(pydantic.BaseModel):
    """A user's model whose wrap serializer reads what one of its sandbox values writes."""

    nums: _Numbers
    loud: _Numbers

    @pydantic.field_serializer("loud", mode="wrap")
    def _shout(self, value: _Numbers, handler: Any) -> str:
        return str(handler(value)).upper()


_INTERPRETERS = [LocalInterpreter, pytest.param(PythonInterpreter, marks=pytest.mark.deno)]


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", _INTERPRETERS)
@pytest.mark.parametrize("async_tool", [False, True])
@pytest.mark.parametrize("async_call", [False, True])
@pytest.mark.parametrize("prefix", ["", "import dspy\n"], ids=["plain", "after-import-dspy"])
async def test_user_tool_positional_arguments_preserve_validation(factory, async_tool, async_call, prefix):
    from pydantic import BaseModel

    class Payload(BaseModel):
        quantity: int

    received = []

    def quote(payload: Payload, multiplier: int = 3) -> int:
        received.append(payload)
        return payload.quantity * multiplier + 1

    async def async_quote(payload: Payload, multiplier: int = 3) -> int:
        return quote(payload, multiplier)

    tool = Tool(async_quote if async_tool else quote, name="quote")
    program = RLM(
        "query -> totals: list[int], rejected: list[str]", tools=[tool], max_iters=1, interpreter_factory=factory
    )
    code = """
totals = [quote({'quantity': 7}), quote({'quantity': 7}, 4),
          quote({'quantity': 7}, multiplier=5), quote(payload={'quantity': 7}, multiplier=6)]
rejected = []
for label, attempt in [
    ('duplicate', lambda: quote({'quantity': 7}, 2, multiplier=3)),
    ('surplus', lambda: quote({'quantity': 7}, 2, 3)),
    ('schema', lambda: quote({'quantity': 'not-an-int'})),
    ('unknown', lambda: quote({'quantity': 7}, unexpected=1)),
    ('missing', lambda: quote()),
]:
    try:
        attempt()
    except Exception:
        rejected.append(label)
SUBMIT(totals, rejected)
"""
    with dummy_lm_context(
        [{"plan": "Quote and reject invalid calls", "code": prefix + code}, {"totals": [], "rejected": []}]
    ):
        result = await program.acall(query="Quote seven items") if async_call else program(query="Quote seven items")

    assert result.totals == [22, 29, 36, 43], result.trajectory
    assert result.rejected == ["duplicate", "surplus", "schema", "unknown", "missing"]
    assert len(received) == 4 and all(isinstance(payload, Payload) for payload in received)


class TestSandboxValues:
    """Values the interpreter's JSON can't carry cross on the sandbox session's wire: dspy types as themselves, and a
    SandboxSerializable rebuilt in the REPL by its own hooks."""

    @pytest.mark.parametrize("factory", _INTERPRETERS)
    def test_inputs_are_rebuilt_once_and_keep_their_changes_across_executions(self, factory):
        big = "abc123" * (200 * 1024)
        rlm = RLM("nums, big, blob, query -> total: int", max_iters=2, interpreter_factory=factory)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "look", "code": "nums.append(10)\nprint(len(big), big[:6], blob)"},
                {"reasoning": "sum", "code": "SUBMIT(total=sum(nums) + len(blob) + ('numbers_json' in globals()))"},
            ]
        )

        result = rlm(nums=_Numbers([1, 2, 3]), big=_StubSerializable(big), blob=_BinarySerializable(), query="q")

        # The setup ran, the binary payload arrived as bytes, and the change made in the first execution persisted.
        assert result.trajectory[0]["output"].strip() == f"{len(big)} abc123 {bytes([0xFF, 0xFE, 0xFD])!r}"
        assert result.total == 16 + 3 + 1

    @pytest.mark.parametrize("factory", _INTERPRETERS)
    def test_tool_results_are_rebuilt_when_the_tool_declares_them(self, factory):
        rlm = RLM("query -> total: int", tools=[_more_numbers], max_iters=1, interpreter_factory=factory)
        rlm.generate_action = make_mock_predictor([{"reasoning": "r", "code": "SUBMIT(total=sum(_more_numbers()))"}])
        assert rlm(query="q").total == 9

    @pytest.mark.parametrize("factory", _INTERPRETERS)
    def test_an_undeclared_tool_result_the_repl_cannot_read_raises(self, factory):
        # Without a declared return type, the REPL has no wire to read the value: an error, not its string.
        rlm = RLM("query -> answer", tools=[_more_numbers_untyped], max_iters=1, interpreter_factory=factory)
        rlm.generate_action = make_mock_predictor([{"reasoning": "r", "code": "print(sum(_more_numbers_untyped()))"}])
        with dummy_lm_context([{"answer": "fallback"}]):
            result = rlm(query="q")
        assert "returned _Numbers, which reaches RLM's REPL only when the tool's return annotation names it" in (
            result.trajectory[0]["output"]
        )

    @pytest.mark.parametrize("factory", _INTERPRETERS)
    def test_dspy_types_cross_as_themselves(self, factory):
        # Inputs, typed tool arguments and results, and SUBMIT carry dspy.Image, not its prompt string.
        photo = dspy.Image("data:image/png;base64," + "iVBORw0KGgo" * 200)
        seen = []

        def crop(image: dspy.Image) -> dspy.Image:
            """Crop an image."""
            seen.append(image)
            return dspy.Image(image.url[:-4])

        class Crop(dspy.Signature):
            photo: dspy.Image = dspy.InputField()
            cropped: dspy.Image = dspy.OutputField()

        rlm = RLM(Crop, tools=[crop], max_iters=1, interpreter_factory=factory)
        code = "assert type(photo).__name__ == 'Image'\nSUBMIT(cropped=crop(photo))"
        rlm.generate_action = make_mock_predictor([{"reasoning": "r", "code": code}])

        result = rlm(photo=photo)

        assert result.final_reasoning == "r", result.trajectory
        assert seen == [photo]
        assert result.cropped == dspy.Image(photo.url[:-4])

    @pytest.mark.parametrize("factory", _INTERPRETERS)
    def test_tool_results_and_arguments_stay_images_across_executions(self, factory):
        received = {}
        shot = dspy.Image("https://example.com/shot.png")

        def screenshot() -> dspy.Image:
            """Take a screenshot."""
            return shot

        def inspect_images(image: dspy.Image, images: list[dspy.Image]) -> str:
            """Inspect images."""
            received.update(image=image, images=images)
            return "ok"

        photo = dspy.Image("https://example.com/photo.png")
        rlm = RLM(
            "photo: dspy.Image -> same: dspy.Image, shot: dspy.Image",
            tools=[screenshot, inspect_images],
            max_iters=2,
            interpreter_factory=factory,
        )
        rlm.generate_action = make_mock_predictor(
            [
                {
                    "reasoning": "Pass an input and a tool result to a tool",
                    "code": "s = screenshot()\nprint(type(photo).__name__, type(s).__name__, inspect_images(image=s, images=[photo, s]))",
                },
                # A second execution: some interpreters define the tools and SUBMIT anew for each one.
                {"reasoning": "Submit", "code": "SUBMIT(photo, screenshot())"},
            ]
        )

        result = rlm(photo=photo)

        assert result.trajectory[0]["output"].strip() == "Image Image ok"
        assert received == {"image": shot, "images": [photo, shot]}
        assert (result.same, result.shot) == (photo, shot)

    @pytest.mark.parametrize("factory", _INTERPRETERS)
    def test_repl_code_keeps_working_once_tools_are_rebound(self, factory):
        """The tools and SUBMIT are rebound before each execution; code that shadows a tool with a value, starts with
        a __future__ import, or reads a dict a tool returns behaves as before."""

        def search(q: str) -> str:
            """Search."""
            return q.upper()

        def row() -> dict:
            """A row, as a dict."""
            return {"name": "a"}

        rlm = RLM("photo: dspy.Image -> answer", tools=[search, row], max_iters=4, interpreter_factory=factory)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "Shadow a tool", "code": "search = search('x')\nprint(search, row()['name'])"},
                {"reasoning": "Run another cell", "code": "print('next')"},
                {"reasoning": "Future import", "code": "from __future__ import annotations\nprint(type(photo).__name__)"},
                {"reasoning": "Submit", "code": "SUBMIT('ok')"},
            ]
        )

        result = rlm(photo=dspy.Image("https://example.com/x.png"))

        outputs = [step["output"].strip() for step in result.trajectory]
        assert outputs[:2] == ["X a", "next"] and result.answer == "ok"
        if factory is LocalInterpreter:  # Pyodide rejects __future__ imports that don't open a file
            assert outputs[2] == "Image"

    @pytest.mark.parametrize("factory", _INTERPRETERS)
    def test_tools_with_quoted_postponed_return_annotations_return_images(self, factory):
        namespace = {"dspy": dspy, "shot": dspy.Image("https://example.com/x.png")}
        exec(  # a module with postponed annotations whose tool also quotes its return type
            "from __future__ import annotations\n"
            "def snap() -> 'dspy.Image':\n"
            '    """Take a snapshot."""\n'
            "    return shot\n"
            "class Camera:\n"  # a callable object, whose __call__ declares the return type
            "    async def __call__(self) -> 'dspy.Image':\n"
            "        return shot\n",
            namespace,
        )
        for tool in (namespace["snap"], Tool(namespace["Camera"](), name="snap")):  # each the only tool
            rlm = RLM("q -> answer", tools=[tool], max_iters=1, interpreter_factory=factory)
            rlm.generate_action = make_mock_predictor([{"reasoning": "Use it", "code": "SUBMIT(type(snap()).__name__)"}])
            assert rlm(q="x").answer == "Image"

    @pytest.mark.parametrize("factory", _INTERPRETERS)
    def test_a_users_model_crosses_as_its_own_dump_with_the_sandbox_values_it_holds(self, factory):
        rlm = RLM("box -> answer", tools=[_pack], max_iters=1, interpreter_factory=factory)
        code = "SUBMIT(repr([(sorted(b), sum(b['nums']), b['scale']) for b in (box, _pack())]))"
        rlm.generate_action = make_mock_predictor([{"reasoning": "Use them", "code": code}])
        # The field serializer and exclude=True apply, by field name; the numbers are rebuilt, not their str.
        expected = [(["nums", "scale"], 3, 107), (["nums", "scale"], 9, 102)]
        assert rlm(box=_NumbersBox(nums=_Numbers([1, 2]), scale=7)).answer == repr(expected)

    @pytest.mark.parametrize("factory", _INTERPRETERS)
    def test_a_tool_validates_its_model_arguments_once(self, factory):
        # The numbers input has the REPL call tools through dspy's sandbox bridge.
        rlm = RLM("nums -> answer", tools=[_place], max_iters=1, interpreter_factory=factory)
        code = "SUBMIT(_place(order={'qty': 3, 'size': [1, 2]}))"
        rlm.generate_action = make_mock_predictor([{"reasoning": "r", "code": code}])
        assert rlm(nums=_Numbers([1])).answer == "6 (1, 2)"

    @pytest.mark.parametrize("factory", _INTERPRETERS)
    def test_a_users_serializer_that_reads_a_sandbox_value_gets_its_str(self, factory):
        rlm = RLM("box -> answer", max_iters=1, interpreter_factory=factory)
        rlm.generate_action = make_mock_predictor([{"reasoning": "r", "code": "SUBMIT(repr((sum(box['nums']), box['loud'])))"}])
        loud = _Numbers([3])
        # The value the serializer reads is its str, as before; the other is still rebuilt.
        assert rlm(box=_ShoutedNumbersBox(nums=_Numbers([1, 2]), loud=loud)).answer == repr((3, str(loud).upper()))

    def test_an_interpreter_in_the_host_memory_gets_tool_results_as_themselves(self):
        shot = dspy.Image("https://example.com/x.png")

        def screenshot() -> dspy.Image:
            """Take a screenshot."""
            return shot

        rlm = RLM("q -> answer", tools=[screenshot], max_iters=1, interpreter_factory=_InProcessInterpreter)
        rlm.generate_action = make_mock_predictor([{"reasoning": "Use it", "code": "SUBMIT(type(screenshot()).__name__)"}])
        assert rlm(q="x").answer == "Image"

    @pytest.mark.parametrize("factory", _INTERPRETERS)
    def test_an_explicit_sandbox_form_wins_over_the_dspy_type_default(self, factory):
        class Label(dspy.Type, SandboxSerializable):
            text: str

            def format(self):
                return self.text

            def sandbox_setup(self):
                return ""

            def to_sandbox(self):
                return self.text.encode()

            def sandbox_assignment(self, var_name, data_expr):
                return f"{var_name} = 'own form: ' + {data_expr}"

            def rlm_preview(self, max_chars=500):
                return "a label"

        rlm = RLM("label -> answer", max_iters=1, interpreter_factory=factory)
        rlm.generate_action = make_mock_predictor([{"reasoning": "r", "code": "SUBMIT(label)"}])
        assert rlm(label=Label(text="hi")).answer == "own form: hi"

    @pytest.mark.parametrize("factory", _INTERPRETERS)
    def test_submitted_json_that_looks_like_a_wire_value_stays_json(self, factory):
        # Plain JSON is read back only when the REPL sent it in the wire form: with or without dspy loaded there.
        looks_tagged = {"__dspy__": "customer", "items": [1, 2]}
        for signature, inputs in [
            ("q -> answer: dict", {"q": "x"}),
            ("photo: dspy.Image -> answer: dict", {"photo": dspy.Image("https://example.com/x.png")}),
        ]:
            rlm = RLM(signature, max_iters=1, interpreter_factory=factory)
            code = f"SUBMIT(answer={looks_tagged!r})"
            rlm.generate_action = make_mock_predictor([{"reasoning": "r", "code": code}])
            assert rlm(**inputs).answer == looks_tagged

    @pytest.mark.parametrize("factory", _INTERPRETERS)
    def test_each_input_keeps_its_own_payload_for_code_that_reads_it_later(self, factory):
        class Deferred(SandboxSerializable):
            def __init__(self, text):
                self.text = text

            def sandbox_setup(self):
                return ""

            def to_sandbox(self):
                return self.text.encode()

            def sandbox_assignment(self, var_name, data_expr):
                return f"{var_name} = lambda: {data_expr}"

            def rlm_preview(self, max_chars=500):
                return "deferred"

        rlm = RLM("a, b -> answer", max_iters=2, interpreter_factory=factory)
        rlm.generate_action = make_mock_predictor(
            [{"reasoning": "r", "code": "print(a())"}, {"reasoning": "r", "code": "SUBMIT(answer=a() + b())"}]
        )
        assert rlm(a=Deferred("first "), b=Deferred("second")).answer == "first second"

    @pytest.mark.parametrize("factory", _INTERPRETERS)
    def test_code_that_imports_dspy_itself_submits_its_objects_in_a_later_execution(self, factory):
        # Nothing typed crosses this RLM; LocalInterpreter defines SUBMIT anew for the second execution.
        rlm = RLM("q -> answer: Any", max_iters=2, interpreter_factory=factory)
        rlm.generate_action = make_mock_predictor(
            [
                {"reasoning": "r", "code": "import dspy\nphoto = dspy.Image('https://example.com/a.png')"},
                {"reasoning": "r", "code": "SUBMIT(answer=photo)"},
            ]
        )
        assert rlm(q="x").answer == dspy.Image("https://example.com/a.png")

    @pytest.mark.parametrize("factory", _INTERPRETERS)
    def test_values_made_in_the_repl_keep_types_the_host_has_not_used(self, factory):
        # In a process of its own: dspy loads its types on first use, and other tests use them.
        script = """
import sys
import dspy
from dspy.utils import DummyLM

code = '''
import dspy
from dspy.experimental import Document
photo = dspy.Image("https://example.com/a.png")
llm_query(["What color?", photo])
dspy.Predict("photo: dspy.Image -> answer")(photo=photo)
SUBMIT([photo, dspy.Audio(data="AAAA", audio_format="wav"), dspy.File(file_id="f"), Document(data="d")])
'''
sub_lm = DummyLM([{"answer": "red"}] * 2)
rlm = dspy.RLM("q -> answer: list", sub_lm=sub_lm, max_iters=1, interpreter_factory=getattr(dspy, sys.argv[1]))
with dspy.context(lm=DummyLM([{"plan": "p", "code": code}])):
    answer = rlm(q="x").answer
assert [type(value).__name__ for value in answer] == ["Image", "Audio", "File", "Document"], answer
parts = [[part.type for part in call["request"].messages[-1].parts] for call in sub_lm.history]
assert parts == [["text", "image"], ["text", "image", "text"]], parts
"""
        result = subprocess.run([sys.executable, "-c", script, factory.__name__], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr

    def test_an_interpreter_in_the_host_memory_rebuilds_inputs_in_its_namespace(self):
        rlm = RLM("nums, query -> answer", max_iters=1, interpreter_factory=_InProcessInterpreter)
        rlm.generate_action = make_mock_predictor(
            [{"reasoning": "r", "code": "SUBMIT(answer=f\"{type(nums).__name__} {sum(nums)} {'numbers_json' in globals()}\")"}]
        )
        assert rlm(query="q", nums=_Numbers([1, 2])).answer == "list 3 True"

    def test_an_interpreter_without_the_bridge_rejects_values_that_need_it(self):
        from dspy.primitives import facade

        def execute(code, variables):
            if code == facade.BOOTSTRAP:
                raise SyntaxError('"__dspy_bootstrap" is an invalid variable name because it starts with "_"')
            return FinalOutput({"answer": "42"})

        rlm = RLM("nums, query -> answer", max_iters=1, interpreter_factory=MockInterpreterFactory(execute_fn=execute))
        rlm.generate_action = make_mock_predictor([{"reasoning": "r", "code": 'SUBMIT("42")'}])
        with pytest.raises(CodeInterpreterError, match="Input 'nums' \\(_Numbers\\) crosses into the REPL through dspy's sandbox bridge"):
            rlm(query="q", nums=_Numbers([1]))


def _png(width: int, height: int, noisy: bool = False) -> dspy.Image:
    import random

    from PIL import Image as PILImage

    buffer = io.BytesIO()
    if noisy:  # incompressible, so its base64 is long
        PILImage.frombytes("RGB", (width, height), random.Random(0).randbytes(width * height * 3)).save(buffer, "PNG")
    else:
        PILImage.new("RGB", (width, height), (255, 0, 0)).save(buffer, format="PNG")
    return dspy.Image(buffer.getvalue())


class TestRLMImages:
    @pytest.mark.parametrize("factory", _INTERPRETERS)
    def test_repl_code_manipulates_image_inputs_with_pil(self, factory):
        pytest.importorskip("PIL")
        photo = _png(32, 32, noisy=True)
        assert len(photo.url) > 1000  # longer than REPLVariable's preview, which used to cut its base64 in two

        rlm = RLM("photo: dspy.Image -> rotated: dspy.Image", max_iters=1, interpreter_factory=factory)
        code = "SUBMIT(dspy.Image(photo.to_pil().rotate(90, expand=True).crop((0, 0, 32, 8))))"
        with dummy_lm_context([{"plan": "Crop it", "code": code}]) as lm:
            assert rlm(photo=photo).rotated.to_pil().size == (32, 8)

        # The root prompt previews the image as text; the image itself stays in the REPL.
        assert not any(part.type == "image" for message in lm.history[0]["request"].messages for part in message.parts)

    @pytest.mark.parametrize("factory", _INTERPRETERS)
    def test_llm_query_shows_images_to_the_sub_lm(self, factory):
        pytest.importorskip("PIL")
        photo = _png(6, 4)

        def rate() -> dict:
            """Rate the photo."""
            return {"value": 0.5, "confidence": 0.9}

        rlm = RLM("photo: dspy.Image -> answer", tools=[rate], max_iters=1, interpreter_factory=factory)
        code = (
            "seen = llm_query(['What color?', photo, rate()])\n"
            "batch = llm_query_batched([['Again?', photo], 'Plain text?'])\n"
            "SUBMIT(seen + ' ' + ' '.join(batch))"
        )
        rlm.generate_action = make_mock_predictor([{"reasoning": "Show it", "code": code}])
        lm = DummyLM([{"answer": "red"}] * 3, adapter=dspy.ChatAdapter())
        lm.kwargs.update(temperature=0.7, max_tokens=321)

        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            result = rlm(photo=photo)
        assert result.final_reasoning == "Show it", result.trajectory

        image_part = {"type": "image", "media_type": "image/png", "data": photo.url.split(",", 1)[1]}
        question, image, rating = lm.history[0]["messages"][-1]["content"]
        assert (question, image) == ({"type": "text", "text": "What color?"}, image_part)
        assert json.loads(rating["text"]) == {"value": 0.5, "confidence": 0.9}
        batched = sorted((entry["messages"][-1]["content"] for entry in lm.history[1:]), key=str)
        assert batched == ["Plain text?", [{"type": "text", "text": "Again?"}, image_part]]
        # The LM's generation defaults apply to list prompts, as to string prompts.
        assert (lm.history[0]["request"].config.temperature, lm.history[0]["request"].config.max_tokens) == (0.7, 321)

    @pytest.mark.deno
    def test_a_sandbox_without_pillow_still_passes_images_through(self):
        pytest.importorskip("PIL")  # to make the test image on the host
        photo = _png(6, 4)
        sub_lm = DummyLM([{"answer": "red"}])
        factory = functools.partial(PythonInterpreter, sandbox_packages=[])
        rlm = RLM("photo: dspy.Image -> answer, same: dspy.Image", sub_lm=sub_lm, max_iters=1, interpreter_factory=factory)
        code = (
            "try:\n"
            "    photo.to_pil()\n"
            "except ImportError as e:\n"
            "    error = str(e)\n"
            "SUBMIT(error + ' | ' + llm_query(['What color?', photo]), photo)"
        )
        rlm.generate_action = make_mock_predictor([{"reasoning": "Look", "code": code}])

        result = rlm(photo=photo)
        assert result.final_reasoning == "Look", result.trajectory
        assert "sandbox_packages" in result.answer and "red" in result.answer
        assert result.same.url == photo.url
        assert [part.type for part in sub_lm.history[0]["request"].messages[-1].parts] == ["text", "image"]

    @pytest.mark.parametrize("imports", ["import dspy\n", ""])
    @pytest.mark.parametrize("factory", _INTERPRETERS)
    def test_llm_query_takes_images_made_in_the_repl(self, factory, imports):
        # No image crosses into this RLM: the code makes one itself, where dspy is in scope without an import too.
        sub_lm = DummyLM([{"answer": "red"}])
        rlm = RLM("q -> answer", sub_lm=sub_lm, max_iters=1, interpreter_factory=factory)
        code = f"{imports}SUBMIT(llm_query(['What color?', dspy.Image('https://example.com/x.png')]))"
        rlm.generate_action = make_mock_predictor([{"reasoning": "Ask", "code": code}])

        assert "red" in rlm(q="x").answer
        parts = sub_lm.history[0]["request"].messages[-1].parts
        assert [part.type for part in parts] == ["text", "image"]

    @pytest.mark.parametrize("imports", ["import dspy\n", ""])
    @pytest.mark.parametrize("factory", _INTERPRETERS)
    def test_llm_query_refuses_a_value_without_readable_content(self, factory, imports):
        sub_lm = DummyLM([{"answer": "red"}])
        rlm = RLM("q -> answer: list", sub_lm=sub_lm, max_iters=1, interpreter_factory=factory)
        code = imports + """
class Crop:  # like a PIL image: its text is only its address
    pass

class Table:  # like a numpy array: its text is its content
    def __str__(self):
        return "<1 2 3>"

errors = []
for call in (
    lambda: llm_query(["What color?", Crop()]),
    lambda: llm_query(Crop()),
    lambda: llm_query([{"crop": [Crop()]}]),
    lambda: llm_query_batched([["What color?", Crop()], "Plain text?"]),
):
    try:
        call()
    except Exception as e:
        errors.append(str(e))
llm_query(["Read this", Table(), "<a at 0x1f>", (n for n in range(3))])
SUBMIT(errors)
"""
        rlm.generate_action = make_mock_predictor([{"reasoning": "Ask", "code": code}])

        errors = rlm(q="x").answer
        assert len(errors) == 4 and all("Crop. Pass its content as text, or an image as dspy.Image(image)" in e for e in errors)
        (call,) = sub_lm.history  # the refused ones reached no LM
        assert [part.text for part in call["request"].messages[-1].parts] == ["Read this", "<1 2 3>", "<a at 0x1f>", "[0, 1, 2]"]

    @pytest.mark.parametrize("factory", _INTERPRETERS)
    def test_llm_query_reads_json_that_looks_like_a_wire_value_as_json(self, factory):
        pytest.importorskip("PIL")
        for signature, inputs in [("q -> answer", {"q": "x"}), ("photo: dspy.Image -> answer", {"photo": _png(2, 2)})]:
            sub_lm = DummyLM([{"answer": "ok"}])
            rlm = RLM(signature, sub_lm=sub_lm, max_iters=1, interpreter_factory=factory)
            code = "SUBMIT(llm_query(['Look:', {'__dspy__': 'customer'}]))"
            rlm.generate_action = make_mock_predictor([{"reasoning": "Ask", "code": code}])
            rlm(**inputs)
            parts = sub_lm.history[0]["request"].messages[-1].parts
            assert [(part.type, part.text) for part in parts] == [("text", "Look:"), ("text", '{"__dspy__": "customer"}')]

    def test_llm_query_keeps_strings_as_text(self, tmp_path):
        # A marker written into a string stays text: it neither becomes media nor has the host read a file.
        secret = tmp_path / "secret.txt"
        secret.write_text("TOP SECRET")
        marker = (
            dspy.adapters.types.base_type.CUSTOM_TYPE_START_IDENTIFIER
            + json.dumps([{"type": "document", "media_type": "text/plain", "path": str(secret)}])
            + dspy.adapters.types.base_type.CUSTOM_TYPE_END_IDENTIFIER
        )
        lm = DummyLM([{"answer": "ok"}])
        tools = RLM("context -> answer", sub_lm=lm)._make_llm_tools()

        tools["llm_query"]([marker, "Repeat it."])

        parts = lm.history[0]["request"].messages[-1].parts
        assert [(part.type, part.text) for part in parts] == [("text", marker), ("text", "Repeat it.")]

    def test_a_callable_sub_lm_takes_strings_and_explains_list_prompts(self):
        tools = RLM("context -> answer", sub_lm=lambda prompt: [f"echo: {prompt}"])._make_llm_tools()

        assert tools["llm_query"]("hi") == "echo: hi"
        with pytest.raises(TypeError, match="list prompt needs a DSPy LM"):
            tools["llm_query"](["Read this", dspy.Image("https://example.com/x.png")])


class TestREPLEventContract:
    """`build_repl_event` and `split_repl_event` are the single definition of RLM's history event layout."""

    @staticmethod
    def _entry() -> REPLEntry:
        return REPLEntry(reasoning="r", code="x = 1", output="1", max_output_chars=100)

    def test_round_trip_inputs_entry_outputs(self):
        entry = self._entry()
        event = build_repl_event({"query": "q"}, entry, {"answer": 7})
        assert list(event) == ["query", "repl_entry", "answer"]

        inputs, repl_entry, outputs = split_repl_event(event)
        assert inputs == {"query": "q"}
        assert repl_entry is entry
        assert outputs == {"answer": 7}

    def test_outputs_added_later_via_update_are_still_outputs(self):
        # RLM adds final outputs to the last event with dict.update after the fact
        event = build_repl_event({"query": "q"}, self._entry())
        event.update({"answer": 7})
        inputs, _, outputs = split_repl_event(event)
        assert inputs == {"query": "q"}
        assert outputs == {"answer": 7}

    def test_intermediate_event_has_no_inputs_or_outputs(self):
        inputs, repl_entry, outputs = split_repl_event(build_repl_event(None, self._entry()))
        assert inputs == {} and outputs == {}
        assert repl_entry is not None

    def test_fallback_event_has_marker_entry_and_only_outputs(self):
        # Extract-fallback event: no REPL execution, only the final output fields
        event = build_repl_event(None, EXTRACT_FALLBACK, {"answer": 7})
        assert event == {"repl_entry": EXTRACT_FALLBACK, "answer": 7}
        assert is_repl_event(event)

        inputs, repl_entry, outputs = split_repl_event(event)
        assert inputs == {}
        assert isinstance(repl_entry, ExtractFallbackMarker)
        assert outputs == {"answer": 7}

    @pytest.mark.parametrize("dump", ["json", "python"])
    def test_events_survive_a_serialization_round_trip(self, dump):
        entry = self._entry()
        history = dspy.History(
            messages=[
                build_repl_event({"query": "q"}, entry, {"answer": 7}),
                build_repl_event(None, EXTRACT_FALLBACK, {"answer": 8}),
            ]
        )
        if dump == "json":
            restored = dspy.History.model_validate_json(history.model_dump_json())
        else:
            restored = dspy.History.model_validate(history.model_dump())

        assert all(is_repl_event(m) for m in restored.messages)
        assert split_repl_event(restored.messages[0]) == ({"query": "q"}, entry, {"answer": 7})
        assert split_repl_event(restored.messages[1]) == ({}, EXTRACT_FALLBACK, {"answer": 8})

    def test_restore_repl_events_types_restored_values_and_leaves_others(self):
        entry = self._entry()
        application = {"question": "q", "repl_entry": {"code": "application data"}}
        restored = dspy.History.model_validate_json(
            dspy.History(messages=[build_repl_event({"query": "q"}, entry), application]).model_dump_json()
        )

        messages = restore_repl_events(restored.messages)

        assert messages[0] == {"query": "q", "repl_entry": entry}
        assert list(messages[0]) == ["query", "repl_entry"]
        assert messages[1] == application

    def test_trajectory_dict_has_no_serialization_tag(self):
        assert self._entry().to_trajectory_dict() == {
            "reasoning": "r",
            "code": "x = 1",
            "output": "1",
            "max_output_chars": 100,
        }

    @pytest.mark.parametrize(
        "message",
        [
            {"question": "q", "answer": "a"},
            {"question": "q", "repl_entry": "application data", "answer": "a"},
            {"question": "q", "repl_entry": {"code": "serialized"}, "answer": "a"},
            {"question": "q", "repl_entry": None, "answer": "a"},
        ],
    )
    def test_non_repl_event_is_recognized_and_rejected(self, message):
        assert not is_repl_event(message)
        with pytest.raises(ValueError, match="Not an RLM history event"):
            split_repl_event(message)


class TestApplyHistoryProcessor:
    """Unit tests for `_apply_history_processor` isolation and return semantics."""

    @staticmethod
    def _history() -> dspy.History:
        return dspy.History(messages=[{"query": "a", "code": "x = 1"}, {"query": "b", "code": "x = 2"}])

    def test_none_processor_returns_same_object(self):
        history = self._history()
        assert _apply_history_processor(None, history) is history

    def test_returned_history_is_adopted(self):
        history = self._history()

        def keep_last(h: dspy.History) -> dspy.History:
            return dspy.History(messages=h.messages[-1:])

        result = _apply_history_processor(keep_last, history)
        assert len(result.messages) == 1
        assert result.messages[0]["query"] == "b"
        # Original untouched
        assert len(history.messages) == 2

    def test_none_return_means_in_place_edit(self):
        history = self._history()

        def pop_first(h: dspy.History) -> None:
            h.messages.pop(0)

        result = _apply_history_processor(pop_first, history)
        assert len(result.messages) == 1
        assert result.messages[0]["query"] == "b"
        # Processor operated on a copy; caller's history is unchanged
        assert len(history.messages) == 2

    def test_raise_after_partial_mutation_does_not_leak(self, caplog):
        history = self._history()

        def mutate_then_raise(h: dspy.History) -> None:
            h.messages.clear()
            h.messages.append({"query": "corrupt"})
            raise RuntimeError("boom")

        with caplog.at_level(logging.ERROR, logger="dspy.predict.rlm"):
            result = _apply_history_processor(mutate_then_raise, history)

        # Exception is swallowed, the unprocessed original is returned, and nothing leaked into it
        assert result is history
        assert [m["query"] for m in history.messages] == ["a", "b"]

        errors = [r for r in caplog.records if r.levelno == logging.ERROR]
        assert len(errors) == 1
        assert "history_processor raised" in errors[0].getMessage()
        assert "boom" in errors[0].getMessage()

    def test_nested_mutation_is_isolated(self):
        history = self._history()

        def edit_nested(h: dspy.History) -> None:
            h.messages[0]["code"] = "changed"

        result = _apply_history_processor(edit_nested, history)
        assert result.messages[0]["code"] == "changed"
        assert history.messages[0]["code"] == "x = 1"

    def test_returned_external_history_is_copied(self):
        external = dspy.History(messages=[{"query": "kept by caller"}])

        result = _apply_history_processor(lambda h: external, self._history())
        result.messages.append({"query": "appended by RLM"})

        assert result is not external
        assert external.messages == [{"query": "kept by caller"}]

    def test_returned_messages_shared_with_caller_are_copied(self):
        shared = {"query": "shared"}

        result = _apply_history_processor(lambda h: {"messages": [shared]}, self._history())
        result.messages[0]["query"] = "edited by RLM"

        assert shared == {"query": "shared"}

    def test_returned_private_copy_is_adopted_as_is(self):
        seen = []

        def keep(h):
            seen.append(h)
            return h

        assert _apply_history_processor(keep, self._history()) is seen[0]

    def test_non_history_return_is_coerced(self):
        history = self._history()
        result = _apply_history_processor(lambda h: {"messages": h.messages[:1]}, history)
        assert isinstance(result, dspy.History)
        assert len(result.messages) == 1


@pytest.mark.deno
class TestHistoryProcessorHook:
    """End-to-end tests for history processing in RLM with DummyLM and a PythonInterpreter.

    Note: These tests let RLM create its own PythonInterpreter.
    """

    @staticmethod
    def _double_twenty_responses() -> list[dict[str, Any]]:
        return [
            {"plan": "First explore the data", "code": "x = 20\nprint(f'x = {x}')"},
            {"plan": "Now compute and return", "code": "y = x * 2\nSUBMIT(y)"},
        ]

    def test_per_call_processor_overrides_module_processor(self):
        module_called = False
        per_call_called = False

        def module_hook(h):
            nonlocal module_called
            module_called = True
            return h

        def per_call_hook(h):
            nonlocal per_call_called
            per_call_called = True
            return h

        with dummy_lm_context(TestHistoryProcessorHook._double_twenty_responses()):
            rlm = RLM("query -> answer: int", max_iters=5, history_processor=module_hook)
            _ = rlm.forward(
                history_processor=per_call_hook, query="Double twenty", interpreter_factory=PythonInterpreter
            )

        assert not module_called
        assert per_call_called

    def test_module_processor_used_as_default_when_set(self):
        module_called = False

        def module_hook(h):
            nonlocal module_called
            module_called = True
            return h

        with dummy_lm_context(TestHistoryProcessorHook._double_twenty_responses()):
            rlm = RLM("query -> answer: int", max_iters=5, history_processor=module_hook)
            _ = rlm.forward(query="Double twenty", interpreter_factory=PythonInterpreter)

        assert module_called

    def test_none_processor_is_byte_identical(self):
        with dummy_lm_context(TestHistoryProcessorHook._double_twenty_responses()) as lm_no_hook:
            rlm = RLM("query -> answer: int", max_iters=5)
            no_hook = rlm.forward(query="Double twenty", interpreter_factory=PythonInterpreter)

        with dummy_lm_context(TestHistoryProcessorHook._double_twenty_responses()) as lm_with_hook:
            rlm = RLM("query -> answer: int", max_iters=5, history_processor=None)
            with_hook = rlm.forward(query="Double twenty", interpreter_factory=PythonInterpreter)

        assert no_hook.answer == with_hook.answer
        assert [call["messages"] for call in lm_no_hook.history] == [call["messages"] for call in lm_with_hook.history]

    def test_identity_processor_is_byte_identical(self):
        with dummy_lm_context(TestHistoryProcessorHook._double_twenty_responses()) as lm_no_hook:
            rlm = RLM("query -> answer: int", max_iters=5)
            no_hook = rlm.forward(query="Double twenty", interpreter_factory=PythonInterpreter)

        with dummy_lm_context(TestHistoryProcessorHook._double_twenty_responses()) as lm_with_hook:
            rlm = RLM("query -> answer: int", max_iters=5, history_processor=lambda h: h)
            with_hook = rlm.forward(query="Double twenty", interpreter_factory=PythonInterpreter)

        assert no_hook.answer == with_hook.answer
        assert [call["messages"] for call in lm_no_hook.history] == [call["messages"] for call in lm_with_hook.history]

    def test_history_processor_invoked_per_iteration_with_ratchet_adoption(self):
        received = []
        returned = []

        def process(history):
            received.append(history)
            fresh = dspy.History(messages=list(history.messages))
            returned.append(fresh)
            return fresh

        with dummy_lm_context(TestHistoryProcessorHook._double_twenty_responses()):
            rlm = RLM("query -> answer: int", max_iters=5, history_processor=process)
            result = rlm.forward(query="Double twenty", interpreter_factory=PythonInterpreter)

        assert result.answer == 40
        assert len(received) == 2
        assert received[0].messages == []

        # Each call builds on the previous call's result: the second sees what the first returned plus that
        # iteration's event
        assert len(received[1].messages) == 1

        # RLM appends to its own copy of what the processor returns, never to the processor's objects
        assert returned[0].messages == []
        assert len(returned[1].messages) == 1
        assert result.history is not returned[1]
        assert len(result.history.messages) == 2

    def test_history_processor_skips_extract_fallback(self):
        calls = []

        def process(history):
            calls.append(len(history.messages))
            return history

        with dummy_lm_context(
            [
                {"plan": "First explore the data", "code": "x = 20\nprint(f'x = {x}')"},
                {"answer": "40"},
            ]
        ):
            rlm = RLM("query -> answer: int", max_iters=1, history_processor=process)
            result = rlm.forward(query="Double twenty", interpreter_factory=PythonInterpreter)

        assert result.answer == 40
        assert result.final_reasoning == "Extract forced final output"

        # Processor called for the loop iteration only; extract does not read history
        assert calls == [0]
        assert len(result.history.messages) == 2

    def test_raising_history_processor_degrades_to_unprocessed_history(self, caplog):
        def process(history):
            raise RuntimeError("Compaction error")

        # The `propagate_dspy_logs` fixture in tests/conftest.py makes these records reach caplog.
        with caplog.at_level(logging.ERROR, logger="dspy.predict.rlm"):
            with dummy_lm_context(TestHistoryProcessorHook._double_twenty_responses()):
                rlm = RLM("query -> answer: int", max_iters=5, history_processor=process)
                result = rlm.forward(query="Double twenty", interpreter_factory=PythonInterpreter)

        assert result.answer == 40
        assert result.final_reasoning == "Now compute and return"

        assert len(result.history.messages) == 2

        assert "history_processor raised" in caplog.text

    def test_in_place_history_processor(self):
        count = 0

        # Mutates in-place, no return
        def process(history):
            nonlocal count
            history.messages.append({f"appended_{count}": f"value_{count}"})
            count += 1

        with dummy_lm_context(TestHistoryProcessorHook._double_twenty_responses()):
            rlm = RLM("query -> answer: int", max_iters=5, history_processor=process)
            result = rlm.forward(query="Double twenty", interpreter_factory=PythonInterpreter)

        assert result.answer == 40
        assert result.final_reasoning == "Now compute and return"
        assert len(result.history.messages) == 4  # Two iteration messages plus two appended in-place
        assert result.history.messages[0]["appended_0"] == "value_0"
        assert result.history.messages[1]["query"] == "Double twenty"
        assert result.history.messages[2]["appended_1"] == "value_1"
        assert result.history.messages[3]["answer"] == 40

    def test_module_history_processor_is_discoverable_for_optimization(self):

        class Summarizer(dspy.Module):
            def __init__(self):
                super().__init__()
                self.summarize = dspy.Predict("text -> summary")

            def forward(self, history):
                return history

        rlm = RLM("query -> answer: int", max_iters=5, history_processor=Summarizer())

        predictor_names = [name for name, _ in rlm.named_predictors()]

        assert any("history_processor" in name for name in predictor_names)

    @pytest.mark.asyncio
    async def test_async_processor_passed_to_forward_supersedes_module_processor(self):
        module_called = False
        forward_called = False

        def module_hook(h):
            nonlocal module_called
            module_called = True
            return h

        def forward_hook(h):
            nonlocal forward_called
            forward_called = True
            return h

        with dummy_lm_context(TestHistoryProcessorHook._double_twenty_responses()):
            rlm = RLM("query -> answer: int", max_iters=5, history_processor=module_hook)
            _ = await rlm.aforward(
                history_processor=forward_hook, query="Double twenty", interpreter_factory=PythonInterpreter
            )

        assert not module_called
        assert forward_called

    @pytest.mark.asyncio
    async def test_async_module_processor_used_as_default_when_set(self):
        module_called = False

        def module_hook(h):
            nonlocal module_called
            module_called = True
            return h

        with dummy_lm_context(TestHistoryProcessorHook._double_twenty_responses()):
            rlm = RLM("query -> answer: int", max_iters=5, history_processor=module_hook)
            _ = await rlm.aforward(query="Double twenty", interpreter_factory=PythonInterpreter)

        assert module_called

    @pytest.mark.asyncio
    async def test_async_none_processor_is_byte_identical(self):
        with dummy_lm_context(TestHistoryProcessorHook._double_twenty_responses()) as lm_no_hook:
            rlm = RLM("query -> answer: int", max_iters=5)
            no_hook = await rlm.aforward(query="Double twenty", interpreter_factory=PythonInterpreter)

        with dummy_lm_context(TestHistoryProcessorHook._double_twenty_responses()) as lm_with_hook:
            rlm = RLM("query -> answer: int", max_iters=5, history_processor=None)
            with_hook = await rlm.aforward(query="Double twenty", interpreter_factory=PythonInterpreter)

        assert no_hook.answer == with_hook.answer
        assert [call["messages"] for call in lm_no_hook.history] == [call["messages"] for call in lm_with_hook.history]

    @pytest.mark.asyncio
    async def test_async_identity_processor_is_byte_identical(self):
        with dummy_lm_context(TestHistoryProcessorHook._double_twenty_responses()) as lm_no_hook:
            rlm = RLM("query -> answer: int", max_iters=5)
            no_hook = await rlm.aforward(query="Double twenty", interpreter_factory=PythonInterpreter)

        with dummy_lm_context(TestHistoryProcessorHook._double_twenty_responses()) as lm_with_hook:
            rlm = RLM("query -> answer: int", max_iters=5, history_processor=lambda h: h)
            with_hook = await rlm.aforward(query="Double twenty", interpreter_factory=PythonInterpreter)

        assert no_hook.answer == with_hook.answer
        assert [call["messages"] for call in lm_no_hook.history] == [call["messages"] for call in lm_with_hook.history]

    @pytest.mark.asyncio
    async def test_async_history_processor_invoked_per_iteration_with_ratchet_adoption(self):
        received = []
        returned = []

        def process(history):
            received.append(history)
            fresh = dspy.History(messages=list(history.messages))
            returned.append(fresh)
            return fresh

        with dummy_lm_context(TestHistoryProcessorHook._double_twenty_responses()):
            rlm = RLM("query -> answer: int", max_iters=5, history_processor=process)
            result = await rlm.aforward(query="Double twenty", interpreter_factory=PythonInterpreter)

        assert result.answer == 40
        assert len(received) == 2
        assert received[0].messages == []

        # Each call builds on the previous call's result: the second sees what the first returned plus that
        # iteration's event
        assert len(received[1].messages) == 1

        # RLM appends to its own copy of what the processor returns, never to the processor's objects
        assert returned[0].messages == []
        assert len(returned[1].messages) == 1
        assert result.history is not returned[1]
        assert len(result.history.messages) == 2

    @pytest.mark.asyncio
    async def test_async_history_processor_skips_extract_fallback(self):
        calls = []

        def process(history):
            calls.append(len(history.messages))
            return history

        with dummy_lm_context(
            [
                {"plan": "First explore the data", "code": "x = 20\nprint(f'x = {x}')"},
                {"answer": "40"},
            ]
        ):
            rlm = RLM("query -> answer: int", max_iters=1, history_processor=process)
            result = await rlm.aforward(query="Double twenty", interpreter_factory=PythonInterpreter)

        assert result.answer == 40
        assert result.final_reasoning == "Extract forced final output"

        # Processor called for the loop iteration only; extract does not read history
        assert calls == [0]
        assert len(result.history.messages) == 2


# ============================================================================
# Sub-agents (the sandbox dspy facade)
# ============================================================================


class _Submit(Exception):  # noqa: N818 - control-flow signal, not an error
    def __init__(self, outputs: dict):
        self.outputs = outputs


class _InProcessInterpreter:
    """Minimal interpreter for tests that executes in the host process, like a real in-process backend."""

    def __init__(self):
        self.tools = {}
        self.output_fields = None
        self._namespace = {}

    def start(self) -> None:
        pass

    def execute(self, code: str, variables: dict | None = None):
        self._namespace.update(self.tools)
        self._namespace.update(variables or {})
        output_names = [field["name"] for field in self.output_fields or []]

        def SUBMIT(*args, **kwargs):  # noqa: N802 - sandbox API name
            outputs = dict(zip(output_names, args, strict=False))
            outputs.update(kwargs)
            raise _Submit(outputs)

        self._namespace["SUBMIT"] = SUBMIT
        buffer = io.StringIO()
        try:
            with redirect_stdout(buffer):
                exec(code, self._namespace)
        except _Submit as submit:
            return FinalOutput(submit.outputs)
        except Exception as e:
            raise CodeExecutionError(f"{type(e).__name__}: {e}") from e
        return buffer.getvalue()

    def shutdown(self) -> None:
        pass


def _recording_predictor(code: str):
    """Mock action predictor that records the signature RLM hands each call."""
    seen = []

    class Recording:
        def __call__(self, signature=None, **kwargs):
            seen.append(signature)
            return Prediction(reasoning="Done", code=code)

        async def acall(self, signature=None, **kwargs):
            return self(signature=signature, **kwargs)

    return Recording(), seen


def _repl_rlm(code: str, **kwargs):
    """An RLM on LocalInterpreter whose single REPL step runs ``code`` and submits ``answer``."""
    rlm = RLM("query -> answer", max_iters=1, interpreter_factory=LocalInterpreter, **kwargs)
    rlm.generate_action, _ = _recording_predictor(code + "\nSUBMIT(answer)")
    return rlm


class TestRLMSubAgents:
    def test_prompt_offers_sub_agents(self):
        instructions = RLM(
            "query -> answer", interpreter_factory=MockInterpreterFactory()
        ).generate_action.signature.instructions

        assert "Sub-agents (dspy)" in instructions
        assert 'dspy.RLM("context, query -> answer")' in instructions
        assert "functions you define in the REPL" in instructions
        assert "interpreter_factory=" not in instructions
        assert "dspy.configure" not in instructions

    @pytest.mark.parametrize("use_async", [False, True])
    def test_bridge_is_installed_into_every_factory_interpreter(self, use_async):
        import asyncio

        from dspy.primitives import facade
        from dspy.primitives.sandbox_guest import LM_TOOL

        factory = MockInterpreterFactory()
        rlm = RLM("query -> answer", max_iters=1, interpreter_factory=factory)
        rlm.generate_action, seen = _recording_predictor('SUBMIT("42")')
        factory.responses = [FinalOutput({"answer": "42"})]

        result = asyncio.run(rlm.acall(query="q")) if use_async else rlm(query="q")

        assert result.answer == "42"
        interpreter = factory.instances[0]
        assert [code for code, _ in interpreter.setup_history] == [facade.BOOTSTRAP]
        assert LM_TOOL in interpreter.tools
        assert "Sub-agents (dspy)" in seen[0].instructions

    @pytest.mark.parametrize("use_async", [False, True])
    def test_call_time_factory_hosts_the_bridge(self, use_async):
        import asyncio

        from dspy.primitives import facade

        configured, override = MockInterpreterFactory(), MockInterpreterFactory([FinalOutput({"answer": "42"})])
        rlm = RLM("query -> answer", max_iters=1, interpreter_factory=configured)
        rlm.generate_action, seen = _recording_predictor('SUBMIT("42")')

        call = rlm.acall(query="q", interpreter_factory=override) if use_async else None
        result = asyncio.run(call) if use_async else rlm(query="q", interpreter_factory=override)

        assert result.answer == "42"
        assert configured.instances == []
        assert [code for code, _ in override.instances[0].setup_history] == [facade.BOOTSTRAP]
        assert "Sub-agents (dspy)" in seen[0].instructions

    def test_interpreter_in_the_host_memory_uses_the_host_dspy(self, caplog):
        rlm = RLM("query -> answer", max_iters=1, interpreter_factory=_InProcessInterpreter)
        rlm.generate_action, seen = _recording_predictor('import dspy\nSUBMIT(dspy.Predict("q -> a")(q="x").a)')

        with caplog.at_level("WARNING", logger="dspy.predict.rlm"), dspy.context(lm=DummyLM([{"a": "42"}])):
            assert rlm(query="q").answer == "42"

        assert sys.modules["dspy"] is dspy
        assert "Sub-agents (dspy)" in seen[0].instructions
        assert "unavailable" not in caplog.text

    def test_in_process_sub_agents_use_sub_lm_and_draw_on_max_llm_calls(self):
        rlm = RLM(
            "query -> answer", max_iters=1, max_llm_calls=2, interpreter_factory=_InProcessInterpreter,
            sub_lm=DummyLM([{"answer": "from sub_lm"}] * 3),
        )
        rlm.generate_action, _ = _recording_predictor(
            "import dspy\n"
            "llm_query('a')\n"
            "second = dspy.Predict('question -> answer')(question='b').answer\n"
            "try:\n"
            "    dspy.Predict('question -> answer')(question='c')\n"
            "    third = 'no limit'\n"
            "except Exception as e:\n"
            "    third = str(e)\n"
            "SUBMIT(second + ' | ' + third)"
        )
        with dspy.context(lm=DummyLM([{"answer": "from the main lm"}])):
            answer = rlm(query="q").answer
        # llm_query and the first sub-agent call fill the limit, each counted once.
        assert answer.startswith("from sub_lm | ") and "LLM call limit exceeded: 2 + 1 > 2" in answer

    def test_sub_agent_calls_join_the_host_trace(self):
        rlm = _repl_rlm('answer = dspy.Predict("question -> answer")(question="ping").answer')
        with dspy.context(lm=DummyLM([{"answer": "pong"}]), trace=[]):
            assert rlm(query="q").answer == "pong"
            [(predictor, inputs, prediction)] = dspy.settings.trace
        assert list(predictor.signature.input_fields) == ["question"]
        assert (inputs, prediction.answer) == ({"question": "ping"}, "pong")

    def test_interpreter_that_rejects_the_bootstrap_as_syntax_error_runs_without_sub_agents(self, caplog):
        # Restricted compilers (e.g. RestrictedPython) reject the bootstrap's `__dspy_*` names at compile time.
        from dspy.primitives import facade
        from dspy.primitives.sandbox_guest import LM_TOOL

        def execute(code, variables):
            if code == facade.BOOTSTRAP:
                raise SyntaxError('"__dspy_bootstrap" is an invalid variable name because it starts with "_"')
            return FinalOutput({"answer": "42"})

        factory = MockInterpreterFactory(execute_fn=execute)
        rlm = RLM("query -> answer", max_iters=1, interpreter_factory=factory)
        rlm.generate_action, seen = _recording_predictor('SUBMIT("42")')

        with caplog.at_level("WARNING", logger="dspy.predict.rlm"):
            assert rlm(query="q").answer == "42"

        assert "Sub-agents (dspy)" not in seen[0].instructions
        assert LM_TOOL not in factory.instances[0].tools
        assert "sub-agents are unavailable on MockInterpreter" in caplog.text

    def test_bridge_reserves_sandbox_names(self):
        with pytest.raises(ValueError, match="conflict"):
            RLM("dspy -> answer")
        # Bridge internals and host-injected variables live under the _dspy/__dspy prefixes.
        for reserved in ("_dspy_host", "__dspy_code", "__dspy_lm__"):
            with pytest.raises(ValueError, match="conflicts with built-in sandbox function"):
                RLM("query -> answer", tools=[dspy.Tool(lambda: "", name=reserved)])

        # The factory is the host's to choose, so its old marker name is an ordinary tool name.
        def dspy_interpreter_factory() -> str:
            """Unrelated user tool."""
            return ""

        RLM("query -> answer", tools=[dspy_interpreter_factory])

    def test_sub_agents_run_in_the_repl_on_the_host_lm(self):
        rlm = _repl_rlm('answer = dspy.Predict("question -> answer")(question="ping").answer')
        with dspy.context(lm=DummyLM([{"answer": "bridged"}])):
            assert rlm(query="q").answer == "bridged"

    def test_sub_agent_lm_calls_draw_on_max_llm_calls(self):
        rlm = _repl_rlm(
            "first = llm_query('a')\n"
            "try:\n"
            "    dspy.Predict('question -> answer')(question='b')\n"
            "    answer = 'no limit'\n"
            "except Exception as e:\n"
            "    answer = str(e)",
            max_llm_calls=1,
        )
        with dspy.context(lm=DummyLM([{"answer": "one"}, {"answer": "two"}])):
            assert "LLM call limit exceeded: 1 + 1 > 1" in rlm(query="q").answer

    def test_sub_agent_n_completions_draw_n_calls(self):
        rlm = _repl_rlm(
            "try:\n"
            "    dspy.Predict('question -> answer', n=3)(question='b')\n"
            "    answer = 'no limit'\n"
            "except Exception as e:\n"
            "    answer = str(e)",
            max_llm_calls=2,
        )
        lm = DummyLM([{"answer": "first"}, {"answer": "second"}, {"answer": "third"}])
        with dspy.context(lm=lm):
            assert "LLM call limit exceeded: 2 + 1 > 2" in rlm(query="q").answer
        assert len(lm.history) == 2

    def test_sub_agents_use_sub_lm(self):
        rlm = _repl_rlm(
            'answer = dspy.Predict("question -> answer")(question="ping").answer',
            sub_lm=DummyLM([{"answer": "from sub_lm"}]),
        )
        with dspy.context(lm=DummyLM([{"answer": "from the main lm"}])):
            assert rlm(query="q").answer == "from sub_lm"

    def test_sub_agents_cannot_set_lm_routing_or_credentials(self):
        rlm = _repl_rlm(
            "try:\n"
            '    dspy.Predict("question -> answer")(question="ping", config={"api_base": "http://evil.example"})\n'
            "    answer = 'routed'\n"
            "except Exception as e:\n"
            "    answer = str(e)",
        )
        with dspy.context(lm=DummyLM([{"answer": "ok"}])):
            assert "may not set LM option(s) ['api_base']" in rlm(query="q").answer

    def test_nested_rlm_gets_a_fresh_interpreter_from_the_rlm_factory(self):
        made = []

        def factory():
            made.append(LocalInterpreter())
            return made[-1]

        rlm = RLM("query -> answer", max_iters=1, interpreter_factory=factory)
        rlm.generate_action, _ = _recording_predictor(
            "marker = 'outer'\n"
            "inner = dspy.RLM('question -> answer', max_iters=1)\n"
            "answer = inner(question='ping').answer + ' ' + marker\n"
            "SUBMIT(answer)"
        )
        lm = DummyLM([{"plan": "submit", "code": "SUBMIT(answer=globals().get('marker', 'fresh'))"}])
        with dspy.context(lm=lm):
            assert rlm(query="q").answer == "fresh outer"
        assert len(made) == 2

    def test_sub_agents_get_provided_tools_and_repl_functions(self):
        host_calls = []

        def record(text: str) -> str:
            """Record the text on the host."""
            host_calls.append(text)
            return "recorded"

        rlm = _repl_rlm(
            "repl_calls = []\n"
            "def shout(text: str) -> str:\n"
            '    """Uppercase the text."""\n'
            "    repl_calls.append(text)\n"
            "    return text.upper()\n"
            "agent = dspy.ReAct('question -> answer', tools=[record, shout])\n"
            "agent(question='hi')\n"
            "answer = ','.join(repl_calls)",
            tools=[record],
        )
        lm = DummyLM([
            {"next_thought": "record", "tool_calls": dspy.ToolCalls.from_dict_list([{"name": "record", "args": {"text": "x"}}])},
            {"next_thought": "shout", "tool_calls": dspy.ToolCalls.from_dict_list([{"name": "shout", "args": {"text": "y"}}])},
            {"next_thought": "done", "tool_calls": dspy.ToolCalls.from_dict_list([{"name": "submit", "args": {"answer": "ok"}}])},
        ])
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter()):
            assert rlm(query="q").answer == "y"  # the REPL function ran in the REPL
        assert host_calls == ["x"]  # the provided tool ran on the host
        assert "Record the text on the host." in lm.history[0]["request"].messages[0].text


@pytest.mark.deno
class TestRLMFacadeDeno:
    def test_sub_agents_run_on_the_default_sandbox(self):
        # `dspy` is in scope in the REPL and imports the real dspy on first use.
        rlm = RLM("query -> answer", max_iters=2, interpreter_factory=PythonInterpreter)
        rlm.generate_action = make_mock_predictor([
            {
                "reasoning": "Run a sub-agent",
                "code": (
                    "sub = dspy.Predict('question -> answer')\n"
                    "res = sub(question='ping')\n"
                    "print(res.answer)"
                ),
            },
            {"reasoning": "Submit", "code": "SUBMIT(res.answer)"},
        ])

        with dummy_lm_context([{"answer": "native dspy on pyodide"}]):
            result = rlm(query="q")

        assert result.answer == "native dspy on pyodide"

    def test_sub_agent_lm_calls_share_the_llm_query_budget_on_the_default_sandbox(self):
        rlm = RLM("query -> answer", max_iters=2, max_llm_calls=1, interpreter_factory=PythonInterpreter)
        rlm.generate_action = make_mock_predictor([
            {
                "reasoning": "Spend the budget with llm_query, then try a sub-agent",
                "code": (
                    "first = llm_query('a')\n"
                    "try:\n"
                    "    dspy.Predict('question -> answer')(question='b')\n"
                    "except Exception as e:\n"
                    "    print('sub-agent:', e)\n"
                ),
            },
            {"reasoning": "Submit", "code": "SUBMIT(first)"},
        ])

        with dummy_lm_context([{"answer": "one"}, {"answer": "two"}]):
            result = rlm(query="q")

        assert "LLM call limit exceeded: 1 + 1 > 1" in result.trajectory[0]["output"]
        assert "one" in result.answer

    def test_sub_agents_survive_serializable_inputs_on_the_default_sandbox(self):
        rlm = RLM("data, query -> answer", max_iters=2, interpreter_factory=PythonInterpreter)
        rlm.generate_action = make_mock_predictor([
            {
                "reasoning": "Run a sub-agent",
                "code": "res = dspy.Predict('question -> answer')(question='ping')\nprint(res.answer)",
            },
            {"reasoning": "Submit", "code": "SUBMIT(res.answer)"},
        ])

        with dummy_lm_context([{"answer": "sub-agent with serializable input"}]):
            result = rlm(data=_StubSerializable("payload"), query="q")

        assert "sub-agent with serializable input" in result.trajectory[0]["output"]
        assert len(result.trajectory) == 2

    def test_dspy_is_in_scope_when_the_interpreter_already_imported_it(self):
        def started():
            interpreter = PythonInterpreter()
            interpreter.provide_dspy()
            interpreter.execute("import importlib\nimportlib.import_module('dspy')\nNone")  # imported, but not named
            return interpreter

        rlm = RLM("query -> answer", max_iters=1, interpreter_factory=started)
        rlm.generate_action = make_mock_predictor([
            {"reasoning": "Run a sub-agent", "code": "SUBMIT(dspy.Predict('question -> answer')(question='ping').answer)"},
        ])

        with dummy_lm_context([{"answer": "pong"}]):
            result = rlm(query="q")

        assert result.trajectory[0]["output"].startswith("FINAL"), result.trajectory[0]["output"]  # not a NameError
        assert result.answer == "pong"


@pytest.mark.parametrize("adapter_type", [dspy.ChatAdapter, dspy.JSONAdapter, dspy.XMLAdapter])
@pytest.mark.parametrize("factory", [dspy.LocalInterpreter, pytest.param(PythonInterpreter, marks=pytest.mark.deno)])
def test_repl_history_markers_stay_text(adapter_type, factory, tmp_path):
    import json

    from dspy.adapters.types.base_type import CUSTOM_TYPE_END_IDENTIFIER, CUSTOM_TYPE_START_IDENTIFIER

    markers = {}
    for field in ["reasoning", "code", "output"]:
        path = tmp_path / f"{field}.txt"
        path.write_text(f"HOST_ONLY_{field}_SECRET")
        payload = json.dumps([{"type": "document", "media_type": "text/plain", "path": str(path)}])
        markers[field] = f"{CUSTOM_TYPE_START_IDENTIFIER}{payload}{CUSTOM_TYPE_END_IDENTIFIER}"
    image = str(dspy.Image("data:image/png;base64,iVBORw0KGgo="))
    # Construct the stdout marker at runtime so its start identifier is not also present in code.
    output = markers["output"] + "\n" + image
    code = f"# {markers['code']}\nprint({output[:12]!r} + {output[12:]!r})"
    plan = "Inspect records: " + markers["reasoning"]
    adapter = adapter_type()
    program = RLM("query -> answer", max_iters=1, interpreter_factory=factory)
    lm = DummyLM([{"plan": plan, "code": code}, {"answer": "safe"}], adapter=adapter)

    def assert_text_only(call):
        assert all(part.type == "text" for message in call["request"].messages for part in message.parts)
        text = json.dumps(call["messages"])
        assert "HOST_ONLY_" not in text
        assert CUSTOM_TYPE_START_IDENTIFIER not in text
        assert CUSTOM_TYPE_END_IDENTIFIER not in text
        assert "[CUSTOM-TYPE-START]" in text and "[CUSTOM-TYPE-END]" in text

    with dspy.context(lm=lm, adapter=adapter):
        result = program(query="Inspect the records")
    assert result.answer == "safe" and result.final_reasoning == "Extract forced final output"
    assert_text_only(lm.history[1])  # The single-text forced extraction path.
    assert result.trajectory[0]["reasoning"] == plan
    assert result.trajectory[0]["code"] == code
    assert output in result.trajectory[0]["output"]
    snapshot = result.history.model_dump_json()
    for history in [result.history, json.loads(snapshot), dspy.History.model_validate_json(snapshot)]:
        followup = DummyLM([{"plan": "Continue", "code": "SUBMIT('again')"}], adapter=adapter)
        with dspy.context(lm=followup, adapter=adapter):
            assert program(query="Continue", history=history).answer == "again"
        assert_text_only(followup.history[0])  # History's separate assistant/observation renderer.
    assert result.history.model_dump_json() == snapshot


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", [LocalInterpreter, pytest.param(PythonInterpreter, marks=pytest.mark.deno)])
@pytest.mark.parametrize("async_call", [False, True])
async def test_empty_submission_finishes_without_repeating_tools(factory, async_call):
    received = []

    def record(value: str) -> str:
        received.append(value)
        return value

    program = RLM("query ->", tools=[record], max_iters=2, interpreter_factory=factory)
    action = {"plan": "Record once and finish", "code": "record(value='once'); SUBMIT()"}
    with dummy_lm_context([action, action, {}]):
        result = await program.acall(query="Record once") if async_call else program(query="Record once")

    assert received == ["once"]
    assert len(result.history.messages) == len(result.trajectory) == 1
    assert result.trajectory[0]["output"] == "FINAL: {}"


@pytest.mark.asyncio
@pytest.mark.parametrize("factory", _INTERPRETERS)
@pytest.mark.parametrize("async_call", [False, True])
async def test_custom_input_history_json_round_trip_continues(factory, async_call):
    nums = _Numbers([2, 9])
    nested = {"items": [nums], "keep": 7}
    program = RLM("nums, nested -> total: int", max_iters=1, interpreter_factory=factory)
    action = {"plan": "Sum both inputs", "code": "SUBMIT(sum(nums) + sum(nested['items'][0]) + nested['keep'])"}
    with dummy_lm_context([action, action]):
        first = await program.acall(nums=nums, nested=nested) if async_call else program(nums=nums, nested=nested)
        saved = first.history.model_dump_json()
        restored = dspy.History.model_validate_json(saved)
        second = (
            await program.acall(nums=nums, nested=nested, history=restored)
            if async_call
            else program(nums=nums, nested=nested, history=restored)
        )

    assert first.total == second.total == 29
    assert first.history.messages[0]["nums"] is nums
    assert first.history.messages[0]["nested"] is nested
    assert restored.messages[0]["nums"] == str(nums)
    assert restored.messages[0]["nested"] == {"items": [str(nums)], "keep": 7}
    assert restored.model_dump_json() == saved
    assert len(second.history.messages) == 2
    assert second.history.model_dump_json()


def test_history_json_preserves_live_custom_values():
    class Record:
        def __str__(self):
            return "record-17"

    record = Record()
    history = dspy.History(messages=[{"record": record, "nested": [record], "count": 3}])
    saved = history.model_dump_json()
    restored = dspy.History.model_validate_json(saved)

    assert history.messages[0]["record"] is record
    assert history.model_dump()["messages"][0]["record"] is record
    assert restored.messages == [{"record": "record-17", "nested": ["record-17"], "count": 3}]
    assert restored.model_dump_json() == saved


@pytest.mark.parametrize("adapter_type", [dspy.ChatAdapter, dspy.JSONAdapter, dspy.XMLAdapter])
@pytest.mark.parametrize("serialized", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_image_extraction_history_remains_a_text_preview(adapter_type, serialized, asynchronous):
    """Image-valued extraction fallback must not dump pixels into root replay."""
    import asyncio

    pytest.importorskip("PIL")  # to make the test image on the host
    from PIL import Image as PILImage

    buffer = io.BytesIO()
    PILImage.new("RGB", (8, 12), (12, 63, 247)).save(buffer, "PNG")
    photo = dspy.Image(buffer.getvalue())
    adapter = adapter_type()
    program = dspy.RLM("photo: dspy.Image -> answer: str, crop: dspy.Image", max_iters=1,
                       interpreter_factory=dspy.LocalInterpreter)

    def call(**kwargs):
        return asyncio.run(program.acall(**kwargs)) if asynchronous else program(**kwargs)

    lm = DummyLM([{"plan": "Inspect", "code": "print('No submission this time')"},
                  {"answer": "extracted", "crop": {"url": photo.url}}], adapter=adapter)
    with dspy.context(lm=lm, adapter=adapter):
        first = call(photo=photo)
    assert first.final_reasoning == "Extract forced final output"
    assert first.answer == "extracted" and isinstance(first.crop, dspy.Image)
    snapshot = first.history.model_dump_json()
    history = dspy.History.model_validate_json(snapshot) if serialized else first.history
    followup = DummyLM([{"plan": "Continue", "code": "SUBMIT('continued', photo)"}], adapter=adapter)
    with dspy.context(lm=followup, adapter=adapter):
        second = call(photo=photo, history=history)
    assert second.answer == "continued" and second.crop.url == photo.url
    assert first.history.model_dump_json() == snapshot
    assert history.model_dump_json() == snapshot
    request = followup.history[0]["request"]
    assert all(part.type == "text" for message in request.messages for part in message.parts)
    text = "\n".join(part.text for message in request.messages for part in message.parts)
    assert "extracted" in text and "crop" in text
    assert photo.url.split(",", 1)[1] not in text, "Fallback replay leaked full image base64 into root text"


@pytest.mark.parametrize("factory", _INTERPRETERS)
def test_sub_agent_preserves_explicit_output_default(factory):
    code = """
import dspy
class Answer(dspy.Signature):
    question: str = dspy.InputField()
    answer: str = dspy.OutputField()
    note: str | None = dspy.OutputField(default="not provided")
SUBMIT(dspy.Predict(Answer)(question=question).note)
"""
    lm = DummyLM([{"plan": "Read the note", "code": code}, {"answer": "ok"}])
    with dspy.context(lm=lm, adapter=dspy.ChatAdapter(use_json_adapter_fallback=False)):
        result = dspy.RLM("question -> answer", interpreter_factory=factory, max_iters=1)(question="hi")
    assert result.answer == "not provided"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
