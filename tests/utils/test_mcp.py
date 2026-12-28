import asyncio
import importlib
import sys
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import pytest

import dspy
from dspy import Tool
from dspy.utils.mcp import _convert_mcp_tool_result, convert_mcp_tool

if importlib.util.find_spec("mcp") is None:
    pytest.skip(reason="mcp is not installed", allow_module_level=True)

_UNSET = object()


def _without_titles(schema):
    """``schema`` without the titles, which some versions of the MCP SDK add and others don't."""
    if not isinstance(schema, dict):
        return schema
    return {key: _without_titles(value) for key, value in schema.items() if key != "title"}


def make_call_tool_result(field_style, texts=(), structured=_UNSET, is_error=False):
    from mcp.types import TextContent

    fields = {
        "content": [TextContent(type="text", text=text) for text in texts],
        "is_error" if field_style == "snake" else "isError": is_error,
    }
    if structured is not _UNSET:
        fields["structured_content" if field_style == "snake" else "structuredContent"] = structured
    return SimpleNamespace(**fields)


@pytest.mark.extra
def test_text_result_mode_preserves_non_text_block_positions():
    from mcp.types import CallToolResult, ImageContent, TextContent

    img = ImageContent(type="image", data="aW1nMQ==", mimeType="image/png")
    before = TextContent(type="text", text="before")
    after = TextContent(type="text", text="after")
    mid = TextContent(type="text", text="mid")

    mixed = _convert_mcp_tool_result(CallToolResult(content=[before, img, after]))
    assert mixed[0] == "before"
    assert mixed[1] is img
    assert mixed[2] == "after"
    # The mixed result must not collide with the pure-text result.
    assert mixed != _convert_mcp_tool_result(CallToolResult(content=[before, after]))

    sandwiched = _convert_mcp_tool_result(CallToolResult(content=[img, mid, img]))
    assert sandwiched[0] is img
    assert sandwiched[1] == "mid"
    assert sandwiched[2] is img
    assert sandwiched != _convert_mcp_tool_result(CallToolResult(content=[mid]))


@pytest.mark.extra
def test_single_empty_text_block_returns_empty_list():
    from mcp.types import CallToolResult, TextContent

    assert _convert_mcp_tool_result(CallToolResult(content=[TextContent(type="text", text="")])) == []


@pytest.mark.extra
def test_convert_mcp_tool_result_supports_both_field_styles_without_changing_results():
    camel_result = make_call_tool_result("camel", texts=["hi"], structured={"result": "ignored"})
    snake_result = make_call_tool_result("snake", texts=["a", "b"], structured={"result": "ignored"})

    assert _convert_mcp_tool_result(camel_result) == "hi"
    assert _convert_mcp_tool_result(snake_result) == ["a", "b"]


@pytest.mark.extra
@pytest.mark.parametrize("field_style", ["camel", "snake"])
@pytest.mark.parametrize(
    "structured",
    [
        pytest.param({"answer": 42}, id="object"),
        pytest.param([1, 2], id="array"),
        pytest.param("answer", id="string"),
        pytest.param(3.5, id="number"),
        pytest.param(False, id="boolean"),
        pytest.param(None, id="null"),
        pytest.param({}, id="empty-object"),
        pytest.param([], id="empty-array"),
        pytest.param("", id="empty-string"),
        pytest.param(0, id="zero"),
    ],
)
def test_structured_result_mode_returns_every_json_value_exactly(field_style, structured):
    result = make_call_tool_result(field_style, texts=["fallback"], structured=structured)

    converted = _convert_mcp_tool_result(result, result_mode="structured")
    assert converted == structured
    assert type(converted) is type(structured)


@pytest.mark.extra
@pytest.mark.parametrize("field_style", ["camel", "snake"])
def test_structured_result_mode_falls_back_when_field_is_absent(field_style):
    result = make_call_tool_result(field_style, texts=["fallback"])

    assert _convert_mcp_tool_result(result, result_mode="structured") == "fallback"


@pytest.mark.extra
def test_structured_result_mode_distinguishes_explicit_null_from_omission():
    from mcp.types import CallToolResult

    model_fields = getattr(CallToolResult, "model_fields", None)
    if model_fields is None:
        model_fields = getattr(CallToolResult, "__fields__", {})
    field_name = next(
        (name for name in ("structured_content", "structuredContent") if name in model_fields),
        None,
    )
    if field_name is None:
        pytest.skip("This MCP version predates structured content")

    omitted = CallToolResult(content=[])
    explicit_null = CallToolResult(content=[], **{field_name: None})

    assert _convert_mcp_tool_result(omitted, result_mode="structured") == []
    assert _convert_mcp_tool_result(explicit_null, result_mode="structured") is None


@pytest.mark.extra
@pytest.mark.parametrize("field_style", ["camel", "snake"])
@pytest.mark.parametrize("result_mode", ["text", "structured"])
def test_error_result_raises_before_conversion(field_style, result_mode):
    result = make_call_tool_result(field_style, texts=["boom"], structured={"result": "ignored"}, is_error=True)
    with pytest.raises(RuntimeError, match="Failed to call a MCP tool: boom"):
        _convert_mcp_tool_result(result, result_mode=result_mode)


@pytest.mark.extra
def test_convert_mcp_tool_rejects_unknown_result_mode():
    tool = SimpleNamespace(name="test", description="test", input_schema={})

    with pytest.raises(ValueError, match="Unsupported MCP result mode: 'invalid'"):
        convert_mcp_tool(SimpleNamespace(), tool, result_mode="invalid")


@pytest.mark.asyncio
@pytest.mark.extra
async def test_convert_mcp_tool_with_v2_client():
    if int(version("mcp").split(".")[0]) < 2:
        pytest.skip("The high-level MCP client is available in SDK v2")

    from mcp.client import Client
    from mcp.server import MCPServer

    server = MCPServer("test")

    @server.tool()
    def increment(value: int) -> int:
        return value + 1

    async with Client(server) as client:
        response = await client.list_tools()
        increment_tool = Tool.from_mcp_tool(client, response.tools[0])
        structured_increment_tool = Tool.from_mcp_tool(client, response.tools[0], result_mode="structured")

        assert await increment_tool.acall(value=1) == "2"
        assert await structured_increment_tool.acall(value=1) == {"result": 2}


@pytest.mark.asyncio
@pytest.mark.extra
async def test_convert_mcp_tool():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["tests/utils/resources/mcp_server.py"],
        env=None,
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await asyncio.wait_for(session.initialize(), timeout=5)
            response = await session.list_tools()

            # Check add
            add_tool = convert_mcp_tool(session, response.tools[0])
            assert add_tool.name == "add"
            assert add_tool.desc == "Add two numbers"
            assert _without_titles(add_tool.args) == {"a": {"type": "integer"}, "b": {"type": "integer"}}
            assert add_tool.arg_types == {"a": int, "b": int}
            assert add_tool.arg_desc == {
                "a": "No description provided. (Required)",
                "b": "No description provided. (Required)",
            }
            assert await add_tool.acall(a=1, b=2) == "3"

            # Check hello
            hello_tool = convert_mcp_tool(session, response.tools[1])
            assert hello_tool.name == "hello"
            assert hello_tool.desc == "Greet people"
            assert _without_titles(hello_tool.args) == {"names": {"type": "array", "items": {"type": "string"}}}
            assert hello_tool.arg_types == {"names": list}
            assert hello_tool.arg_desc == {"names": "No description provided. (Required)"}
            assert await hello_tool.acall(names=["Bob", "Tom"]) == ["Hello, Bob!", "Hello, Tom!"]

            # Check error handling
            error_tool = convert_mcp_tool(session, response.tools[2])
            assert error_tool.name == "wrong_tool"
            assert error_tool.desc == "This tool raises an error"
            with pytest.raises(RuntimeError, match="error!"):
                await error_tool.acall()

            # Check nested Pydantic arg
            nested_pydantic_tool = convert_mcp_tool(session, response.tools[3])

            assert nested_pydantic_tool.name == "get_account_name"
            assert nested_pydantic_tool.desc == "This extracts the name from account"
            assert _without_titles(nested_pydantic_tool.args) == {
                "account": {
                    "type": "object",
                    "required": ["profile", "account_id"],
                    "properties": {
                        "profile": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "age": {"type": "integer"},
                            },
                            "required": ["name", "age"],
                        },
                        "account_id": {"type": "string"},
                    },
                }
            }
            account_in_json = {
                "profile": {
                    "name": "Bob",
                    "age": 20,
                },
                "account_id": "123",
            }
            result = await nested_pydantic_tool.acall(account=account_in_json)
            assert result == "Bob"

            # Check no input parameter current_datetime tool
            current_datetime_tool = convert_mcp_tool(session, response.tools[4])
            assert current_datetime_tool.name == "current_datetime"
            assert current_datetime_tool.desc == "Get the current datetime"
            assert current_datetime_tool.args == {}
            assert current_datetime_tool.arg_types == {}
            assert current_datetime_tool.arg_desc == {}
            assert await current_datetime_tool.acall() == "2025-07-23T09:10:10.0+00:00"


@pytest.mark.asyncio
@pytest.mark.extra
async def test_react_native_mcp_end_to_end():
    """Exercise native messages and a real stdio MCP server without an API key."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    from dspy.lm15 import ToolResultPart
    from tests.test_utils.engines import make_response

    class SyncRefused:
        supports_function_calling = True

        def complete(self, request):
            pytest.fail("ReAct must use the async LM path")

    class NativeMCPEngine:
        def __init__(self):
            self.requests = []

        async def complete(self, request):
            self.requests.append(request)
            if len(self.requests) == 1:
                calls = [
                    ("mcp_error", "wrong_tool", {}),
                    ("mcp_add", "add", {"a": 25, "b": 17}),
                ]
            else:
                observations = {
                    part.id: "".join(p.text for p in part.content)
                    for message in request.messages if message.role == "tool"
                    for part in message.parts_of(ToolResultPart)
                }
                assert "error!" in observations["mcp_error"]
                assert observations["mcp_add"] == "42"
                calls = [("final", "submit", {"answer": int(observations["mcp_add"])})]
            return make_response(tool_calls=calls, model=request.model)

    def native_mcp_lm():
        return dspy.LM("native-mcp-test", engine=SyncRefused(), async_engine=NativeMCPEngine(), cache=False)

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).parent / "resources" / "mcp_server.py")],
    )
    lm = native_mcp_lm()
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await asyncio.wait_for(session.initialize(), timeout=5)
            response = await session.list_tools()
            tools = [Tool.from_mcp_tool(session, tool) for tool in response.tools]
            with dspy.context(lm=lm, adapter=dspy.ChatAdapter(use_native_function_calling=True)):
                pred = await asyncio.wait_for(
                    dspy.ReAct("question -> answer: int", tools=tools).acall(question="What is 25 + 17?"),
                    timeout=15,
                )

    assert pred.answer == 42
    assert pred.termination_reason == "submit"
    requests = lm.async_engine.requests
    assert len(requests) == 2
    assert {t.name for t in requests[0].tools} == {tool.name for tool in tools} | {"submit"}
    results = pred.history.messages[0]["tool_calls"].tool_call_results.tool_call_results
    assert [(r.call_id, r.is_error) for r in results] == [("mcp_error", True), ("mcp_add", False)]
    assert results[1].value == "42"
