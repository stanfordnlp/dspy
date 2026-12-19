from pydantic import BaseModel

try:
    from mcp.server.fastmcp import FastMCP as MCPServer
    from mcp.server.fastmcp.exceptions import ToolError
except ImportError:
    from mcp.server import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError

mcp = MCPServer("test")


class Profile(BaseModel):
    name: str
    age: int


class Account(BaseModel):
    profile: Profile
    account_id: str


@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two numbers"""
    return a + b


@mcp.tool()
def hello(names: list[str]) -> list[str]:
    """Greet people"""
    return [f"Hello, {name}!" for name in names]


@mcp.tool()
def wrong_tool():
    """This tool raises an error"""
    # Deliberate tool errors expose their message; MCP 2 masks unexpected exceptions.
    raise ToolError("error!")


@mcp.tool()
def get_account_name(account: Account):
    """This extracts the name from account"""
    return account.profile.name


@mcp.tool()
def current_datetime() -> str:
    """Get the current datetime"""
    return "2025-07-23T09:10:10.0+00:00"


@mcp.tool()
def greet(name: str, greeting: str = "Hello") -> str:
    """Greet someone with an optional greeting"""
    return f"{greeting}, {name}!"


if __name__ == "__main__":
    mcp.run()
