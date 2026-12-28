from typing import TYPE_CHECKING, Any

from dspy.adapters.types.tool import Tool, convert_input_schema_to_tool_args

if TYPE_CHECKING:
    from langchain.tools import BaseTool



def convert_langchain_tool(tool: "BaseTool") -> Tool:
    """Build a DSPy tool from a LangChain tool.
    
    This function converts a LangChain tool (either created with @tool decorator
    or by subclassing BaseTool) into a DSPy Tool.

    Args:
        tool: The LangChain tool to convert.

    Returns:
        A DSPy Tool object.
    """
    # Use tool_call_schema (excludes InjectedToolArg params) when available,
    # falling back to args_schema for older LangChain versions.
    tool_call_schema = getattr(tool, "tool_call_schema", None)
    schema_model = tool_call_schema if tool_call_schema is not None else tool.args_schema
    model_facing_keys = set(schema_model.model_fields.keys())

    async def func(**kwargs):
        try:
            kwargs = {k: v for k, v in kwargs.items() if k in model_facing_keys}
            result = await tool.ainvoke(kwargs)
            return result
        except Exception as e:
            raise RuntimeError(f"Failed to call LangChain tool {tool.name}: {e!s}")

    args, _, arg_desc = convert_input_schema_to_tool_args(schema_model.model_json_schema())

    arg_types = {
        key: field.annotation if field.annotation is not None else Any
        for key, field in schema_model.model_fields.items()
    }

    return Tool(
        func=func,
        name=tool.name,
        desc=tool.description,
        args=args,
        arg_types=arg_types,
        arg_desc=arg_desc
    )
