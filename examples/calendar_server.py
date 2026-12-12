"""A calendar over fixed, fictional data, for the agent outage experiment.

uv run python benchmarks/agent_outage.py run
"""

from mcp.server.mcpserver import MCPServer

server = MCPServer("calendar")

EVENTS = {
    "2026-12-11": [{"time": "10:00", "title": "Team standup"}],
    "2026-12-12": [
        {"time": "10:00", "title": "Team standup"},
        {"time": "15:00", "title": "1:1 with Sam"},
    ],
    "2026-12-17": [{"time": "14:00", "title": "Design review with Priya"}],
}


@server.tool(structured_output=False)
def list_events(day: str) -> list[dict]:
    """List the events on a day, given as YYYY-MM-DD."""
    return EVENTS.get(day, [])


if __name__ == "__main__":
    server.run()
