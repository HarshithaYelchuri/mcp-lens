from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import anyio
import httpx2
import pytest
import uvicorn
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.mcpserver import MCPServer

from mcp_warden.config import Agent
from mcp_warden.gateway import build_app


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
def agents(monkeypatch) -> dict[str, Agent]:
    monkeypatch.setenv("ADMIN_TOKEN", "admin-secret")
    monkeypatch.setenv("READER_TOKEN", "reader-secret")
    return {
        "admin": Agent(token_env="ADMIN_TOKEN", allow=["*"]),
        "reader": Agent(token_env="READER_TOKEN", allow=["notes/*"], deny=["notes/delete_*"]),
    }


@pytest.fixture
def audit_events() -> list[dict]:
    return []


@pytest.fixture
async def gateway_url(upstreams, agents, audit_events) -> AsyncIterator[str]:
    """The gateway on a real socket, so requests go through the same auth stack as production."""
    app = build_app(upstreams, agents, audit=audit_events.append)
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="warning"))
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(server.serve)
        while not server.started:
            await anyio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}/mcp"
        server.should_exit = True


@pytest.fixture
def connect(gateway_url):
    """Open an MCP client session against the gateway as the agent holding `token`."""

    @asynccontextmanager
    async def _connect(token: str) -> AsyncIterator[Client]:
        headers = {"Authorization": f"Bearer {token}"}
        async with (
            httpx2.AsyncClient(headers=headers) as http,
            Client(streamable_http_client(gateway_url, http_client=http)) as client,
        ):
            yield client

    return _connect
