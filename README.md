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

## Try it

```sh
uv sync
uv run mcp-warden --config examples/warden.yaml
```

The gateway is now serving the example notes server at `http://127.0.0.1:8080/mcp`.
Point any MCP client at it:

```python
from mcp import Client

async with Client("http://127.0.0.1:8080/mcp") as client:
    await client.call_tool("notes__read_note", {"title": "todo"})
```

## Configuration

```yaml
upstreams:
  notes:                      # becomes the tool-name prefix
    command: python           # stdio: a command to spawn
    args: [examples/notes_server.py]
  search:
    url: http://localhost:9000/mcp   # or a Streamable HTTP server
```

## Development

```sh
uv run pytest
uv run ruff check .
```
