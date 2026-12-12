"""One connection per upstream server, isolated so a dead upstream cannot affect the rest.

Each connection is owned by a single long-lived task, because the SDK client runs task
groups that must be entered and exited in the same task. Request handlers never open or
close a client; they read the current one, or ask the owner to reconnect.

A small circuit breaker sits in front of every connection. While an upstream is down,
calls fail at once for a cooldown instead of each waiting on a dead server. After that,
the next caller alone triggers a reconnect, and concurrent callers fail rather than queue.
"""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import anyio
import httpx2
from anyio.abc import TaskStatus
from mcp import Client, MCPError, StdioServerParameters, types
from mcp.server import Server
from mcp.server.mcpserver import MCPServer
from mcp_types import CONNECTION_CLOSED, REQUEST_TIMEOUT

# Anything `Client` can connect to. In-process servers are accepted so tests need no subprocess.
Target = StdioServerParameters | str | Server[Any] | MCPServer

DEFAULT_TIMEOUT = 30.0
COOLDOWN = 5.0

# What a lost connection raises, as opposed to an upstream that answered badly.
_TRANSPORT_ERRORS = (
    OSError,
    anyio.ClosedResourceError,
    anyio.BrokenResourceError,
    anyio.EndOfStream,
    httpx2.TransportError,
)


class Unavailable(Exception):
    """The upstream could not be reached, as opposed to reached and reporting an error."""

    def __init__(self, reason: str, *, timed_out: bool = False) -> None:
        super().__init__(reason)
        self.reason = reason
        self.timed_out = timed_out


class Connection:
    """A single upstream: its client, its up/down state and its circuit breaker.

    The public attributes are for reading; only the connection itself changes them.
    """

    def __init__(
        self,
        name: str,
        target: Target,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        cooldown: float = COOLDOWN,
        on_change: Callable[[str, str, str | None], None],
    ) -> None:
        self.name = name
        self.target = target
        self.timeout = timeout
        self.cooldown = cooldown
        self._on_change = on_change

        self.state: Literal["up", "down"] = "down"
        self.last_error: str | None = None
        # When the upstream last answered anything, which proves it is alive.
        self.last_success: datetime | None = None
        # When the state last changed or a reconnect last failed: the cooldown runs from here.
        self.last_change: datetime | None = None
        # The last listing that succeeded, served while the upstream cannot be asked.
        self.tools: list[types.Tool] = []

        self._client: Client | None = None
        self._broken = anyio.Event()
        self._broken_reason = ""
        self._reconnect = anyio.Event()
        self._settled = anyio.Event()
        self._probe = anyio.Lock()

    async def run(self, *, task_status: TaskStatus[None] = anyio.TASK_STATUS_IGNORED) -> None:
        """Own the client for the connection's whole life: connect, serve until broken, repeat.

        Never raises. Reports started once the first attempt to connect has finished either way,
        so a gateway can start with some upstreams down.
        """
        while True:
            self._broken = anyio.Event()
            try:
                async with Client(self.target, read_timeout_seconds=self.timeout) as client:
                    self._client = client
                    self._settle("up")
                    task_status.started()
                    task_status = anyio.TASK_STATUS_IGNORED
                    await self._broken.wait()
            except Exception as error:
                # Closing a broken client can fail too; the failure that broke it is the reason.
                if not self._broken.is_set():
                    self._broken_reason = _describe(error)
            finally:
                self._client = None
            self._settle("down", self._broken_reason)
            task_status.started()
            task_status = anyio.TASK_STATUS_IGNORED
            # Replaced only now, so a request made while the attempt ran does not start another.
            self._reconnect = anyio.Event()
            await self._reconnect.wait()

    async def list_tools(self) -> list[types.Tool]:
        """The upstream's tools, or the last-known ones when it cannot be asked. Never raises."""
        try:
            client = await self._ready()
        except Unavailable:
            return self.tools
        try:
            self.tools = await self._all_tools(client)
        except Exception as error:
            if _is_transport_failure(error):
                self._break(client, error)
            return self.tools
        self.last_success = datetime.now(UTC)
        return self.tools

    async def call_tool(self, name: str, arguments: dict | None) -> types.CallToolResult:
        """Forward a call. Raises Unavailable if the upstream cannot be reached."""
        client = await self._ready()
        try:
            result = await client.call_tool(name, arguments)
        except Exception as error:
            if _is_transport_failure(error):
                raise self._break(client, error) from error
            # The upstream answered, with an error or a malformed result: it is alive, so the
            # agent sees a tool error rather than an outage.
            result = types.CallToolResult(
                is_error=True, content=[types.TextContent(type="text", text=_describe(error))]
            )
        self.last_success = datetime.now(UTC)
        return result

    async def _ready(self) -> Client:
        """The live client, after a reconnect if the breaker is half-open; else Unavailable."""
        if self.state == "up" and self._client is not None:
            return self._client
        if self._cooling_down():
            raise Unavailable(self._why_down())
        try:
            self._probe.acquire_nowait()
        except anyio.WouldBlock:
            # Another caller is already reconnecting; waiting on it is what the breaker prevents.
            raise Unavailable(self._why_down()) from None
        try:
            self._settled = anyio.Event()
            self._reconnect.set()
            with anyio.move_on_after(self.timeout):
                await self._settled.wait()
        finally:
            self._probe.release()
        if self.state == "up" and self._client is not None:
            return self._client
        raise Unavailable(self._why_down())

    def _cooling_down(self) -> bool:
        return self.last_change is not None and (
            datetime.now(UTC) - self.last_change < timedelta(seconds=self.cooldown)
        )

    def _why_down(self) -> str:
        return self.last_error or "not connected"

    def _break(self, client: Client, error: Exception) -> Unavailable:
        """Ask the owner task to drop the client, unless a newer one has replaced it."""
        reason = _describe(error)
        if client is self._client and not self._broken.is_set():
            self._broken_reason = reason
            self._broken.set()
        return Unavailable(reason)

    def _settle(self, state: Literal["up", "down"], reason: str | None = None) -> None:
        # Before the first attempt there was no outage, so a first connect is not a change.
        previous = self.state if self.last_change is not None else "up"
        now = datetime.now(UTC)
        self.state = state
        self.last_change = now
        if state == "up":
            self.last_success = now
        else:
            self.last_error = reason
        self._settled.set()
        if state != previous:
            self._on_change(self.name, state, reason)

    @staticmethod
    async def _all_tools(client: Client) -> list[types.Tool]:
        tools: list[types.Tool] = []
        cursor: str | None = None
        while True:
            page = await client.list_tools(cursor=cursor)
            tools.extend(page.tools)
            cursor = page.next_cursor
            if cursor is None:
                return tools


def _is_transport_failure(error: BaseException) -> bool:
    if isinstance(error, BaseExceptionGroup):
        return all(_is_transport_failure(inner) for inner in error.exceptions)
    if isinstance(error, MCPError):
        # Any other code is the upstream answering, so it is alive.
        return error.code in (CONNECTION_CLOSED, REQUEST_TIMEOUT)
    return isinstance(error, _TRANSPORT_ERRORS)


def _describe(error: BaseException) -> str:
    # Task groups wrap the real failure; the first leaf is the one worth reporting.
    while isinstance(error, BaseExceptionGroup) and error.exceptions:
        error = error.exceptions[0]
    return str(error) or type(error).__name__
