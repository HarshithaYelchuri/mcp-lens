"""A small MCP server to put behind the gateway while trying it out.

uv run mcp-warden --config examples/warden.yaml
"""

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

server = MCPServer("notes")

NOTES = {
    "todo": "Ship the gateway. Write the README.",
    "standup": "Yesterday: routing. Today: policy. Blockers: none.",
}


@server.tool()
def list_notes() -> list[str]:
    """List the titles of all notes."""
    return sorted(NOTES)


@server.tool()
def read_note(title: str) -> str:
    """Read a note by title."""
    if title not in NOTES:
        raise ToolError(f"No note titled {title!r}.")
    return NOTES[title]


@server.tool()
def delete_note(title: str) -> str:
    """Permanently delete a note."""
    if title not in NOTES:
        raise ToolError(f"No note titled {title!r}.")
    del NOTES[title]
    return f"Deleted {title!r}."


if __name__ == "__main__":
    server.run()
