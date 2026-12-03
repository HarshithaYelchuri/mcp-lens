"""The MCP server agents connect to.

The gateway owns no tools of its own. It holds one client connection per upstream
server and re-exposes their tools under a ``<upstream>__<tool>`` name, so a single
endpoint can front many servers without name clashes.
"""

from collections.abc import AsyncIterator, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from mcp import Client, MCPError, StdioServerParameters, types
from mcp.server import Server
from mcp.server.context import ServerRequestContext
from mcp.server.mcpserver import MCPServer
from mcp_types import INVALID_PARAMS

# Double underscore rather than "." or "/": LLM APIs restrict tool names to [A-Za-z0-9_-].
SEPARATOR = "__"

# Anything `Client` can connect to. In-process servers are accepted so tests need no sockets.
Target = StdioServerParameters | str | Server[Any] | MCPServer

Upstreams = dict[str, Client]
Context = ServerRequestContext[Upstreams]


def build_server(targets: Mapping[str, Target]) -> Server[Upstreams]:
    @asynccontextmanager
    async def lifespan(_: Server[Upstreams]) -> AsyncIterator[Upstreams]:
        async with AsyncExitStack() as stack:
            yield {
                name: await stack.enter_async_context(Client(target))
                for name, target in targets.items()
            }

    async def list_tools(
        ctx: Context, params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        tools: list[types.Tool] = []
        for upstream, client in ctx.lifespan_context.items():
            for tool in await _all_tools(client):
                exposed = f"{upstream}{SEPARATOR}{tool.name}"
                tools.append(tool.model_copy(update={"name": exposed}))
        return types.ListToolsResult(tools=tools)

    async def call_tool(ctx: Context, params: types.CallToolRequestParams) -> types.CallToolResult:
        upstream, _, tool = params.name.partition(SEPARATOR)
        client = ctx.lifespan_context.get(upstream)
        if client is None or not tool:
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
