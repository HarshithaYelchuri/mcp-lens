# mcp-warden

A security gateway for the [Model Context Protocol](https://modelcontextprotocol.io).
Agents connect to one endpoint; the gateway connects to your real MCP servers and
decides what gets through.

```
agent ──HTTP──▶ mcp-warden ──stdio/HTTP──▶ MCP servers
```

## Status

Early. What works today:

- One Streamable HTTP endpoint in front of any number of upstream servers (stdio or HTTP)
- Tools re-exposed as `<upstream>__<tool>`, so names never clash
- Every agent authenticates with its own bearer token
- Per-agent allow/deny rules: an agent cannot list or call a tool its policy does not allow
- An audit trail of every tool call, allowed or not

## Try it

```sh
uv sync
export ASSISTANT_TOKEN=$(openssl rand -hex 32) ADMIN_TOKEN=$(openssl rand -hex 32)
uv run mcp-warden --config examples/warden.yaml
```

The gateway is now serving the example notes server at `http://127.0.0.1:8080/mcp`.
Connect as the `assistant` agent, which may read notes but not delete them:

```python
import os

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

headers = {"Authorization": f"Bearer {os.environ['ASSISTANT_TOKEN']}"}

async with (
    httpx2.AsyncClient(headers=headers) as http,
    Client(streamable_http_client("http://127.0.0.1:8080/mcp", http_client=http)) as client,
):
    await client.list_tools()  # no notes__delete_note
    await client.call_tool("notes__read_note", {"title": "todo"})
    await client.call_tool("notes__delete_note", {"title": "todo"})  # MCPError: Unknown tool
```

## Configuration

```yaml
upstreams:
  notes:                      # becomes the tool-name prefix
    command: python           # stdio: a command to spawn
    args: [examples/notes_server.py]
  search:
    url: http://localhost:9000/mcp   # or a Streamable HTTP server

agents:
  assistant:
    token_env: ASSISTANT_TOKEN       # env var holding this agent's bearer token
    allow: ["notes/*", "search/*"]   # globs over <upstream>/<tool>
    deny: ["notes/delete_note"]      # deny always wins
```

Nothing is allowed by default. A call to a forbidden tool is answered exactly like a
call to a tool that does not exist, so an agent cannot discover what it is being denied.

## Audit trail

Every tool call produces one JSON line on stdout, whether it went through or not.
Server logs go to stderr, so stdout can be piped straight into a file or a log shipper.

```sh
uv run mcp-warden --config examples/warden.yaml > audit.jsonl
```

```json
{"time": "2026-12-03T16:54:58.004+00:00", "agent": "assistant", "tool": "notes__delete_note", "arguments": {"title": "standup"}, "outcome": "denied"}
{"time": "2026-12-03T16:54:58.043+00:00", "agent": "admin", "tool": "notes__delete_note", "arguments": {"title": "standup"}, "outcome": "ok", "ms": 12.31}
```

| outcome  | meaning                                                        |
| -------- | -------------------------------------------------------------- |
| `ok`     | the upstream ran the tool                                      |
| `error`  | the upstream ran the tool and it reported an error             |
| `denied` | refused by the gateway; the upstream was never contacted       |
| `failed` | the upstream could not be reached, or the call was cancelled   |

Arguments are recorded as sent, so treat the audit trail as sensitive data.

## Development

```sh
uv run pytest
uv run ruff check .
```
