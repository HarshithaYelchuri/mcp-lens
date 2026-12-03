import pytest
from mcp import Client, MCPError
from mcp.server.mcpserver import MCPServer

from mcp_warden.gateway import build_server

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def upstreams() -> dict[str, MCPServer]:
    math = MCPServer("math")

    @math.tool()
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    notes = MCPServer("notes")

    @notes.tool()
    def read_note(title: str) -> str:
        """Read a note by title."""
        return f"contents of {title}"

    @notes.tool()
    def delete_note(title: str) -> str:
        """Delete a note by title."""
        return f"deleted {title}"

    return {"math": math, "notes": notes}


@pytest.fixture
async def agent(upstreams):
    async with Client(build_server(upstreams)) as client:
        yield client


async def test_tools_from_every_upstream_are_listed_under_a_prefix(agent):
    listed = await agent.list_tools()

    assert sorted(tool.name for tool in listed.tools) == [
        "math__add",
        "notes__delete_note",
        "notes__read_note",
    ]


async def test_listed_tool_keeps_its_description_and_schema(agent):
    listed = await agent.list_tools()
    add = next(tool for tool in listed.tools if tool.name == "math__add")

    assert add.description == "Add two numbers."
    assert set(add.input_schema["properties"]) == {"a", "b"}


async def test_call_is_routed_to_the_owning_upstream(agent):
    result = await agent.call_tool("notes__read_note", {"title": "todo"})

    assert not result.is_error
    assert result.content[0].text == "contents of todo"


@pytest.mark.parametrize("name", ["nope__add", "add", "math__"])
async def test_name_that_maps_to_no_upstream_is_rejected(agent, name):
    with pytest.raises(MCPError, match="Unknown tool"):
        await agent.call_tool(name, {})


async def test_upstream_error_is_passed_through(agent):
    result = await agent.call_tool("math__nope", {})

    assert result.is_error
    assert "Unknown tool: nope" in result.content[0].text
