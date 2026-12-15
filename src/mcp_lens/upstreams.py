"""One connection per upstream server, isolated so a dead upstream cannot affect the rest.

Each connection is owned by a single long-lived task, because the SDK client runs task
groups that must be entered and exited in the same task. Request handlers never open or
close a client; they read the current one, or ask the owner to reconnect.

A small circuit breaker sits in front of every connection. While an upstream is down,
calls fail at once for a cooldown instead of each waiting on a dead server. After that,
the next caller alone triggers a reconnect, and concurrent callers fail rather than queue.

Every request to an upstream has a deadline (a half-open caller may wait up to the probe's
deadline plus the call's), and after a few timeouts in a row the breaker opens, just as it does
for a lost connection.
"""

import logging
import math
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal

import anyio
import httpx2
from anyio.abc import TaskStatus
from mcp import Client, MCPError, StdioServerParameters, types
from mcp.server import Server
from mcp.server.mcpserver import MCPServer
from mcp_types import CONNECTION_CLOSED, REQUEST_TIMEOUT

logger = logging.getLogger(__name__)

# Anything `Client` can connect to. In-process servers are accepted so tests need no subprocess.
Target = StdioServerParameters | str | Server[Any] | MCPServer

DEFAULT_TIMEOUT = 30.0
COOLDOWN = 5.0
# One slow answer is not an outage; this many in a row means the upstream is hung.
TIMEOUTS_TO_OPEN = 3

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
        # When the state was first settled or last changed between up and down.
        self.last_change: datetime | None = None
        # The last listing that succeeded, served while the upstream cannot be asked.
        self.tools: list[types.Tool] = []
        self.consecutive_timeouts = 0

        # When the breaker last opened or a probe last failed: the cooldown runs from here.
        self._opened_at: float | None = None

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
            # Connecting gets the same deadline as a call, so a hung handshake cannot stall the
            # owner forever; once connected, the client lives until it is broken.
            with anyio.CancelScope(deadline=anyio.current_time() + self.timeout) as connecting:
                try:
                    async with Client(self.target, read_timeout_seconds=self.timeout) as client:
                        connecting.deadline = math.inf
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
            if connecting.cancelled_caught:
                self._broken_reason = self._timeout_reason()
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
            with anyio.move_on_after(self.timeout):
                self.tools = await self._all_tools(client)
                self._answered()
                return self.tools
            # Reached only when the deadline cut the listing short.
            self._timed_out(client)
        except Exception as error:
            self._failed(client, error)
        return self.tools

    async def call_tool(self, name: str, arguments: dict | None) -> types.CallToolResult:
        """Forward a call. Raises Unavailable if the upstream cannot be reached in time."""
        client = await self._ready()
        try:
            result = await client.call_tool(name, arguments, read_timeout_seconds=self.timeout)
        except Exception as error:
            if unavailable := self._failed(client, error):
                raise unavailable from error
            # The upstream answered, with an error or a malformed result: it is alive, so the
            # agent sees a tool error rather than an outage.
            return types.CallToolResult(
                is_error=True, content=[types.TextContent(type="text", text=_describe(error))]
            )
        self._answered()
        return result

    async def _ready(self) -> Client:
        """The live client, after a reconnect if the breaker is half-open; else Unavailable."""
        if client := self._live():
            return client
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
            with anyio.move_on_after(self.timeout) as waiting:
                await self._settled.wait()
        finally:
            self._probe.release()
        if waiting.cancelled_caught:
            reason = self._timeout_reason()
            self._open(reason)
            raise Unavailable(reason, timed_out=True)
        if client := self._live():
            return client
        raise Unavailable(self._why_down())

    def _live(self) -> Client | None:
        # A client marked broken is being closed; callers fail now rather than on it.
        return None if self._broken.is_set() else self._client

    def _cooling_down(self) -> bool:
        return self._opened_at is not None and time.monotonic() - self._opened_at < self.cooldown

    def _why_down(self) -> str:
        return self.last_error or "not connected"

    def _timeout_reason(self) -> str:
        return f"timed out after {self.timeout:g} s"

    def _open(self, reason: str) -> None:
        """Fail calls at once, without contacting the upstream, until the cooldown passes."""
        self.last_error = reason
        self._opened_at = time.monotonic()

    def _answered(self) -> None:
        # Any answer, even an error, proves the upstream is alive.
        self.last_success = datetime.now(UTC)
        self.consecutive_timeouts = 0

    def _failed(self, client: Client, error: Exception) -> Unavailable | None:
        """Account for a failed request: Unavailable if the upstream was unreachable, else None."""
        if isinstance(error, MCPError) and error.code == REQUEST_TIMEOUT:
            return self._timed_out(client)
        if _is_transport_failure(error):
            reason = _describe(error)
            self._break(client, reason)
            return Unavailable(reason)
        self._answered()
        return None

    def _timed_out(self, client: Client) -> Unavailable:
        reason = self._timeout_reason()
        self.consecutive_timeouts += 1
        if self.consecutive_timeouts >= TIMEOUTS_TO_OPEN:
            self._break(client, reason)
        return Unavailable(reason, timed_out=True)

    def _break(self, client: Client, reason: str) -> None:
        """Open the breaker and have the owner drop the client, unless a newer one replaced it."""
        if client is self._client and not self._broken.is_set():
            self._broken_reason = reason
            self._open(reason)
            self._broken.set()

    def _settle(self, state: Literal["up", "down"], reason: str | None = None) -> None:
        # Before the first attempt there was no outage, so a first connect is not a change.
        previous = self.state if self.last_change is not None else "up"
        now = datetime.now(UTC)
        if state != previous or self.last_change is None:
            self.last_change = now
        self.state = state
        if state == "up":
            self.last_success = now
            self.consecutive_timeouts = 0
        else:
            self._open(reason or "not connected")
        self._settled.set()
        if state != previous:
            try:
                self._on_change(self.name, state, reason)
            except Exception:
                # The callback only reports the change; a failing audit sink must not take
                # down the owner task, and with it every other upstream in the task group.
                logger.exception("on_change callback failed for upstream %s", self.name)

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
