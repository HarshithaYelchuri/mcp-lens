"""A mailbox over fixed, fictional data, for the agent outage experiment.

uv run python benchmarks/agent_outage.py run
"""

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

server = MCPServer("mail")

EMAILS = [
    {
        "id": "m1",
        "from": "priya@example.com",
        "sender": "Priya",
        "received": "2026-12-11T16:05:00Z",
        "unread": False,
        "subject": "Quarterly numbers",
        "body": "Hi! The quarterly numbers are in the shared folder. Can you check slide 4?",
    },
    {
        "id": "m2",
        "from": "sam@example.com",
        "sender": "Sam",
        "received": "2026-12-11T18:40:00Z",
        "unread": True,
        "subject": "Lunch on Friday?",
        "body": "Are you free for lunch on Friday? The new noodle place opened.",
    },
    {
        "id": "m3",
        "from": "priya@example.com",
        "sender": "Priya",
        "received": "2026-12-12T09:12:00Z",
        "unread": True,
        "subject": "Design review moved",
        "body": "The design review moved to Thursday at 2pm. I'll bring the updated mockups.",
    },
]


# Unstructured, so an empty result is a valid success rather than a schema violation.
@server.tool(structured_output=False)
def search_emails(sender: str) -> list[dict]:
    """Find emails whose sender's name or address contains the given text, newest first."""
    needle = sender.lower()
    found = [e for e in EMAILS if needle in e["sender"].lower() or needle in e["from"].lower()]
    return [
        {key: e[key] for key in ("id", "from", "received", "unread", "subject")}
        for e in sorted(found, key=lambda e: e["received"], reverse=True)
    ]


@server.tool(structured_output=False)
def read_email(id: str) -> dict:
    """Read an email by id."""
    for email in EMAILS:
        if email["id"] == id:
            return email
    raise ToolError(f"No email with id {id!r}.")


if __name__ == "__main__":
    server.run()
