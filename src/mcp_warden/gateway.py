"""The MCP server agents connect to.

The gateway owns no tools of its own. It holds one client connection per upstream
server and re-exposes their tools under a ``<upstream>__<tool>`` name, so a single
endpoint can front many servers without name clashes. Each agent only ever sees,
and can only call, the tools its policy allows.
"""

import hashlib
from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from mcp import Client, MCPError, StdioServerParameters, types
from mcp.server import Server
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.context import ServerRequestContext
from mcp.server.mcpserver import MCPServer
from mcp_types import INVALID_PARAMS, INVALID_REQUEST
from pydantic import AnyHttpUrl
from starlette.applications import Starlette

from mcp_warden.config import Agent

# Double underscore rather than "." or "/": LLM APIs restrict tool names to [A-Za-z0-9_-].
SEPARATOR = "__"

# Anything `Client` can connect to. In-process servers are accepted so tests need no subprocess.
Target = StdioServerParameters | str | Server[Any] | MCPServer

Upstreams = dict[str, Client]
Context = ServerRequestContext[Upstreams]


def build_app(
    targets: Mapping[str, Target], agents: Mapping[str, Agent], *, host: str = "127.0.0.1"
) -> Starlette:
    """The gateway as an ASGI app, serving Streamable HTTP at /mcp behind bearer auth."""
    return _build_server(targets, agents).streamable_http_app(
        host=host,
        token_verifier=_AgentTokens(agents),
        # The SDK only enables bearer auth alongside OAuth settings. Tokens here are static,
        # so there is no authorization server to advertise and the issuer is never served.
        auth=AuthSettings(issuer_url=AnyHttpUrl("http://localhost"), resource_server_url=None),
    )


class _AgentTokens:
    """Resolves a bearer token to the agent it belongs to."""

    def __init__(self, agents: Mapping[str, Agent]) -> None:
        # Keyed by digest so a lookup's timing says nothing about how close a guess was.
        self._agents = {_digest(agent.token()): name for name, agent in agents.items()}
        if len(self._agents) != len(agents):
            raise ValueError("two agents share the same token")

    async def verify_token(self, token: str) -> AccessToken | None:
        name = self._agents.get(_digest(token))
        return AccessToken(token=token, client_id=name, scopes=[]) if name else None


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


def _build_server(targets: Mapping[str, Target], agents: Mapping[str, Agent]) -> Server[Upstreams]:
    @asynccontextmanager
    async def lifespan(_: Server[Upstreams]) -> AsyncIterator[Upstreams]:
        async with AsyncExitStack() as stack:
            yield {
                name: await stack.enter_async_context(Client(target))
                for name, target in targets.items()
            }

    def caller() -> Agent:
        token = get_access_token()
        if token is None:
            # Unreachable behind build_app's auth middleware; fail closed if mounted without it.
            raise MCPError(INVALID_REQUEST, "Unauthenticated")
        return agents[token.client_id]

    async def list_tools(
        ctx: Context, params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        agent = caller()
        tools: list[types.Tool] = []
        for upstream, client in ctx.lifespan_context.items():
            for tool in await _all_tools(client):
                if agent.permits(upstream, tool.name):
                    exposed = f"{upstream}{SEPARATOR}{tool.name}"
                    tools.append(tool.model_copy(update={"name": exposed}))
        return types.ListToolsResult(tools=tools)

    async def call_tool(ctx: Context, params: types.CallToolRequestParams) -> types.CallToolResult:
        agent = caller()
        upstream, _, tool = params.name.partition(SEPARATOR)
        client = ctx.lifespan_context.get(upstream)
        # Policy is checked before the upstream is asked, and a refusal reads the same as
        # an unknown name, so an agent cannot probe for tools it is not allowed to see.
        if client is None or not tool or not agent.permits(upstream, tool):
            raise MCPError(INVALID_PARAMS, f"Unknown tool: {params.name}")
        return await client.call_tool(tool, params.arguments)

    return Server(
        "mcp-warden",
        lifespan=lifespan,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


async def _all_tools(client: Client) -> list[types.Tool]:
    tools: list[types.Tool] = []
    cursor: str | None = None
    while True:
        page = await client.list_tools(cursor=cursor)
        tools.extend(page.tools)
        cursor = page.next_cursor
        if cursor is None:
            return tools
