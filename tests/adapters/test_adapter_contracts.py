from unittest import mock

import pytest

import dspy
from dspy.primitives.repl_types import REPLEntry
from tests.adapters.conftest import capability_lm, format_messages_and_lm_kwargs
from tests.test_utils.engines import make_response


@pytest.mark.parametrize(
    "adapter, reply",
    [
        pytest.param(
            dspy.ChatAdapter(use_native_function_calling=True, use_json_adapter_fallback=False),
            "[[ ## answer ## ]]\nParis\n\n[[ ## completed ## ]]",
            id="chat",
        ),
        pytest.param(dspy.JSONAdapter(use_native_function_calling=True), "{'answer': 'Paris'}", id="json"),
    ],
)
def test_native_function_calling(adapter, reply):
    class MySignature(dspy.Signature):
        question: str = dspy.InputField()
        tools: list[dspy.Tool] = dspy.InputField()
        answer: str = dspy.OutputField()
        tool_calls: dspy.ToolCalls = dspy.OutputField()

    def get_weather(city: str) -> str:
        return f"The weather in {city} is sunny"

    inputs = {"question": "What is the weather in Paris?", "tools": [dspy.Tool(get_weather)]}
    lm = dspy.LM(model="openai/gpt-4o-mini", cache=False)
    with mock.patch("dspy.clients.engines.LM15Engine.complete") as mock_completion:
        mock_completion.return_value = make_response(
            tool_calls=[("call_pQm8ajtSMxgA0nrzK2ivFmxG", "get_weather", {"city": "Paris"})],
            model="openai/gpt-4o-mini",
        )
        result = adapter(lm, {}, MySignature, [], inputs)
        assert result[0]["tool_calls"] == dspy.ToolCalls(
            tool_calls=[
                dspy.ToolCalls.ToolCall(
                    id="call_pQm8ajtSMxgA0nrzK2ivFmxG",
                    name="get_weather",
                    args={"city": "Paris"},
                )
            ]
        )
        assert result[0]["answer"] is None

        mock_completion.return_value = make_response(reply, model="openai/gpt-4o-mini")
        result = adapter(lm, {}, MySignature, [], inputs)
        assert result[0]["answer"] == "Paris"
        assert result[0]["tool_calls"] is None


@pytest.mark.parametrize(
    "adapter, reply",
    [
        pytest.param(dspy.ChatAdapter(), "[[ ## answer ## ]]\nParis\n[[ ## completion ## ]]", id="chat"),
        pytest.param(dspy.JSONAdapter(), "{'answer': 'Paris'}", id="json"),
    ],
)
@mock.patch.object(dspy.LM, "supports_reasoning", new_callable=mock.PropertyMock, return_value=True)
def test_native_reasoning(_supports_reasoning, adapter, reply):
    class MySignature(dspy.Signature):
        question: str = dspy.InputField()
        reasoning: dspy.Reasoning = dspy.OutputField()
        answer: str = dspy.OutputField()

    model = "anthropic/claude-3-7-sonnet-20250219"
    lm = dspy.LM(model=model, reasoning_effort="low", cache=False)
    inputs = {"question": "What is the capital of France?"}
    modified_signature = adapter._call_preprocess(lm, {}, MySignature, inputs)
    assert "reasoning" not in modified_signature.output_fields

    with mock.patch("dspy.clients.engines.LM15Engine.complete") as mock_completion:
        mock_completion.return_value = make_response(
            reply, thinking="Step-by-step thinking about the capital of France", model=model
        )
        result = adapter(lm, {}, MySignature, [], inputs)
        assert result[0]["reasoning"] == dspy.Reasoning(content="Step-by-step thinking about the capital of France")


@pytest.mark.parametrize("adapter_cls", [dspy.ChatAdapter, dspy.JSONAdapter, dspy.XMLAdapter])
def test_empty_native_response_types_disables_native_reasoning(adapter_cls):
    class MySignature(dspy.Signature):
        question: str = dspy.InputField()
        reasoning: dspy.Reasoning = dspy.OutputField()
        answer: str = dspy.OutputField()

    adapter = adapter_cls(native_response_types=[])
    assert adapter.native_response_types == []

    lm_kwargs = {}
    modified_signature = adapter._call_preprocess(
        capability_lm(reasoning=True), lm_kwargs, MySignature, {"question": "2 + 2?"}
    )
    assert "reasoning" in modified_signature.output_fields
    assert "reasoning_effort" not in lm_kwargs


def test_default_native_response_types_isolated_across_instances():
    from dspy.adapters.types.citation import Citations

    first = dspy.ChatAdapter()
    second = dspy.ChatAdapter()
    assert first.native_response_types is not second.native_response_types

    first.native_response_types.clear()
    assert second.native_response_types == [Citations, dspy.Reasoning]
    assert dspy.JSONAdapter().native_response_types == [Citations, dspy.Reasoning]


@pytest.mark.parametrize(
    "adapter, reply",
    [
        pytest.param(dspy.ChatAdapter(), '[[ ## code ## ]]\nprint("Hello, world!")', id="chat"),
        pytest.param(dspy.JSONAdapter(), "{'code': 'print(\"Hello, world!\")'}", id="json"),
        pytest.param(dspy.XMLAdapter(), '<code>print("Hello, world!")</code>', id="xml"),
    ],
)
def test_code_input_and_output(adapter, reply):
    class CodeAnalysis(dspy.Signature):
        """Analyze the time complexity of the code"""

        code: dspy.Code = dspy.InputField()
        result: str = dspy.OutputField()

    prompt = adapter.format(CodeAnalysis, [], {"code": "print('Hello, world!')"})
    assert len(prompt.messages) == 1
    assert dspy.Code.description() in prompt.system
    assert "print('Hello, world!')" in prompt.messages[0].text

    class CodeGeneration(dspy.Signature):
        """Generate code to answer the question"""

        question: str = dspy.InputField()
        code: dspy.Code = dspy.OutputField()

    with mock.patch("dspy.clients.engines.LM15Engine.complete") as mock_completion:
        mock_completion.return_value = make_response(reply, model="openai/gpt-4o-mini")
        result = adapter(
            dspy.LM(model="openai/gpt-4o-mini", cache=False),
            {},
            CodeGeneration,
            [],
            {"question": "Write a python program to print 'Hello, world!'"},
        )
        assert result[0]["code"].code == 'print("Hello, world!")'


@pytest.mark.parametrize(
    "adapter, reasoning, output, max_output_chars, expected_assistant, expected_output",
    [
        pytest.param(
            dspy.ChatAdapter(),
            False,
            "x = 10",
            100,
            "[[ ## reasoning ## ]]\nFirst explore the data\n\n[[ ## code ## ]]\nx = 10\nprint(f'x = {x}')\n\n[[ ## completed ## ]]\n",
            "[[ ## repl_output ## ]]\nx = 10",
            id="chat-non-reasoning",
        ),
        pytest.param(
            dspy.ChatAdapter(),
            True,
            "x = 10\n",
            100,
            "[[ ## code ## ]]\nx = 10\nprint(f'x = {x}')\n\n[[ ## completed ## ]]\n",
            "[[ ## repl_output ## ]]\nx = 10",
            id="chat-reasoning",
        ),
        pytest.param(
            dspy.ChatAdapter(),
            True,
            "x = 10\n",
            4,
            "[[ ## code ## ]]\nx = 10\nprint(f'x = {x}')\n\n[[ ## completed ## ]]\n",
            "[[ ## repl_output ## ]]\nx \n\n... (3 characters omitted) ...\n\n0",
            id="chat-truncated",
        ),
        pytest.param(
            dspy.JSONAdapter(),
            False,
            "x = 20",
            100,
            '{\n  "reasoning": "First explore the data",\n  "code": "x = 10\\nprint(f\'x = {x}\')"\n}',
            "[[ ## repl_output ## ]]\nx = 20",
            id="json-non-reasoning",
        ),
        pytest.param(
            dspy.JSONAdapter(),
            True,
            "x = 20",
            100,
            '{\n  "code": "x = 10\\nprint(f\'x = {x}\')"\n}',
            "[[ ## repl_output ## ]]\nx = 20",
            id="json-reasoning",
        ),
        pytest.param(
            dspy.JSONAdapter(),
            True,
            "x = 20",
            4,
            '{\n  "code": "x = 10\\nprint(f\'x = {x}\')"\n}',
            "[[ ## repl_output ## ]]\nx \n\n... (2 characters omitted) ...\n\n20",
            id="json-truncated",
        ),
        pytest.param(
            dspy.XMLAdapter(),
            False,
            "x = 20",
            100,
            "<reasoning>\nFirst explore the data\n</reasoning>\n\n<code>\nx = 10\nprint(f'x = {x}')\n</code>",
            "<repl_output>\nx = 20\n</repl_output>",
            id="xml-non-reasoning",
        ),
        pytest.param(
            dspy.XMLAdapter(),
            True,
            "x = 20",
            100,
            "<code>\nx = 10\nprint(f'x = {x}')\n</code>",
            "<repl_output>\nx = 20\n</repl_output>",
            id="xml-reasoning",
        ),
        pytest.param(
            dspy.XMLAdapter(),
            True,
            "x = 20",
            4,
            "<code>\nx = 10\nprint(f'x = {x}')\n</code>",
            "<repl_output>\nx \n\n... (2 characters omitted) ...\n\n20\n</repl_output>",
            id="xml-truncated",
        ),
    ],
)
def test_repl_history(adapter, reasoning, output, max_output_chars, expected_assistant, expected_output):
    class REPLHistorySignature(dspy.Signature):
        history: dspy.History = dspy.InputField()
        variables_info: str = dspy.InputField()
        reasoning: dspy.Reasoning = dspy.OutputField()
        code: str = dspy.OutputField()

    entry = REPLEntry(
        reasoning="First explore the data",
        code="x = 10\nprint(f'x = {x}')",
        output=output,
        max_output_chars=max_output_chars,
    )
    history = dspy.History(messages=[{"variables_info": "INFO_1", "repl_entry": entry}])
    messages, lm_kwargs = format_messages_and_lm_kwargs(
        adapter,
        REPLHistorySignature,
        [],
        {"variables_info": "INFO_2", "history": history},
        lm=capability_lm(reasoning=reasoning),
    )

    assert messages[1]["role"] == "user"
    assert "INFO_1" in messages[1]["content"]
    assert messages[2] == {"role": "assistant", "content": expected_assistant}
    assert messages[3] == {"role": "user", "content": expected_output}
    assert messages[4]["role"] == "user"
    assert "INFO_2" in messages[4]["content"]
    assert "history" not in messages[4]["content"]
    assert ("reasoning_effort" in lm_kwargs) == reasoning
