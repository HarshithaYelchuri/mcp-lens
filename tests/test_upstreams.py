import math
import sys
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

import anyio
import pytest
from mcp import Client, MCPError, StdioServerParameters, types
from mcp.server import Server
from mcp.server.mcpserver import MCPServer
from mcp_types import INVALID_PARAMS

from mcp_lens.upstreams import Connection, Unavailable

pytestmark = pytest.mark.anyio

# An upstream whose only tool kills its own process, as a crashing server would.
CRASHING = StdioServerParameters(
    command=sys.executable,
    args=[
        "-c",
        "import os\n"
        "from mcp.server.mcpserver import MCPServer\n"
        "server = MCPServer('x')\n"
        "@server.tool()\n"
        "def crash() -> str:\n"
        "    os._exit(1)\n"
        "server.run()\n",
    ],
)


@pytest.fixture
def upstreams(upstreams, extra):
    """The shared upstreams plus the ones a test adds by parametrizing `extra`."""
    return upstreams | extra


def state_events(audit_events: list[dict], upstream: str) -> list[dict]:
    return [event for event in audit_events if event.get("upstream") == upstream]


async def until(condition: Callable[[], bool]) -> None:
    with anyio.fail_after(10):
        while not condition():
            await anyio.sleep(0.01)


@asynccontextmanager
async def running(connection: Connection, seconds: float = 10) -> AsyncIterator[None]:
    """Run the connection's owner for the block, then stop it.

    Bounded, owner shutdown included, so a hang fails the test instead of stalling the suite.
    """
    with anyio.fail_after(seconds, reason=f"the test hung for {seconds:g} s"):
        async with anyio.create_task_group() as tasks:
            await tasks.start(connection.run)
            yield
            tasks.cancel_scope.cancel()


def math_server() -> MCPServer:
    math = MCPServer("math")

    @math.tool()
    def add(a: int, b: int) -> int:
        return a + b

    return math


class Flaky:
    """Stands in for `mcp.Client`, refusing to connect until `reachable` and counting attempts."""

    def __init__(self) -> None:
        self.reachable = False
        self.delay = 0.0
        self.attempts = 0

    @asynccontextmanager
    async def __call__(self, target, **options) -> AsyncIterator[Client]:
        self.attempts += 1
        await anyio.sleep(self.delay)
        if not self.reachable:
            raise OSError("connection refused")
        async with Client(target, **options) as client:
            yield client


@pytest.fixture
def flaky(monkeypatch) -> Flaky:
    flaky = Flaky()
    monkeypatch.setattr("mcp_lens.upstreams.Client", flaky)
    return flaky


async def assert_gateway_serves_the_others_without_dead(connect, audit_events) -> None:
    async with connect("admin-secret") as admin:
        result = await admin.call_tool("math__add", {"a": 1, "b": 2})
        listed = [tool.name for tool in (await admin.list_tools()).tools]

    assert result.content[0].text == "3"
    assert not any(name.startswith("dead__") for name in listed)
    assert state_events(audit_events, "dead")[0]["state"] == "down"


@pytest.mark.parametrize(
    "extra", [{"dead": StdioServerParameters(command="this-command-does-not-exist")}]
)
async def test_gateway_starts_when_a_stdio_upstream_cannot_launch(connect, audit_events):
    await assert_gateway_serves_the_others_without_dead(connect, audit_events)


@pytest.mark.parametrize("extra", [{"dead": "http://127.0.0.1:1/mcp"}])
async def test_gateway_starts_when_an_http_upstream_refuses_connections(connect, audit_events):
    await assert_gateway_serves_the_others_without_dead(connect, audit_events)


@pytest.mark.parametrize(
    "extra", [{"dead": StdioServerParameters(command="this-command-does-not-exist")}]
)
async def test_startup_failure_is_an_audit_line_with_reason(connect, audit_events):
    async with connect("admin-secret"):
        pass

    (event,) = state_events(audit_events, "dead")
    assert event["state"] == "down"
    assert event["reason"]
    assert event["time"]


@pytest.mark.parametrize("extra", [{"x": CRASHING}])
async def test_upstream_that_dies_mid_call_returns_unavailable_and_others_keep_working(
    connect, audit_events
):
    async with connect("admin-secret") as admin:
        crashed = await admin.call_tool("x__crash", {})
        added = await admin.call_tool("math__add", {"a": 1, "b": 2})
        await until(lambda: state_events(audit_events, "x"))

    assert crashed.is_error
    assert crashed.content[0].text.startswith("The x server is unavailable right now")
    assert added.content[0].text == "3"
    assert any(event.get("outcome") == "unavailable" for event in audit_events)
    assert state_events(audit_events, "x")[0]["state"] == "down"


@pytest.mark.parametrize("extra", [{"x": CRASHING}])
async def test_tools_of_an_upstream_that_went_down_stay_listed(connect, audit_events):
    async with connect("admin-secret") as admin:
        before = [tool.name for tool in (await admin.list_tools()).tools]
        await admin.call_tool("x__crash", {})
        await until(lambda: state_events(audit_events, "x"))
        after = [tool.name for tool in (await admin.list_tools(cache_mode="bypass")).tools]

    assert "x__crash" in before
    assert after == before


def failing_server() -> Server:
    async def list_tools(ctx, params) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[types.Tool(name="fail", input_schema={"type": "object"})]
        )

    async def call_tool(ctx, params) -> types.CallToolResult:
        raise MCPError(INVALID_PARAMS, "bad")

    return Server("failing", on_list_tools=list_tools, on_call_tool=call_tool)


@pytest.mark.parametrize("extra", [{"failing": failing_server()}])
async def test_upstream_returning_jsonrpc_error_is_audited_as_error_and_stays_up(
    connect, audit_events
):
    async with connect("admin-secret") as admin:
        first = await admin.call_tool("failing__fail", {})
        second = await admin.call_tool("failing__fail", {})

    for result in (first, second):
        assert result.is_error
        assert "bad" in result.content[0].text
    assert [event["outcome"] for event in audit_events if "agent" in event] == ["error", "error"]
    assert not state_events(audit_events, "failing")


def malformed_server() -> Server:
    async def list_tools(ctx, params) -> types.ListToolsResult:
        schema = {"type": "object", "properties": {"count": {"type": "integer"}}}
        tool = types.Tool(name="count", input_schema={"type": "object"}, output_schema=schema)
        return types.ListToolsResult(tools=[tool])

    async def call_tool(ctx, params) -> types.CallToolResult:
        return types.CallToolResult(content=[], structured_content={"count": "many"})

    return Server("malformed", on_list_tools=list_tools, on_call_tool=call_tool)


@pytest.mark.parametrize("extra", [{"malformed": malformed_server()}])
async def test_upstream_answering_with_malformed_content_is_an_error_not_an_outage(
    connect, audit_events
):
    async with connect("admin-secret") as admin:
        first = await admin.call_tool("malformed__count", {})
        second = await admin.call_tool("malformed__count", {})

    for result in (first, second):
        assert result.is_error
        assert "Invalid structured content" in result.content[0].text
    assert [event["outcome"] for event in audit_events if "agent" in event] == ["error", "error"]
    assert not state_events(audit_events, "malformed")


async def test_open_breaker_fails_fast_without_contacting_the_upstream():
    connection = Connection("x", CRASHING, on_change=lambda *_: None)
    # A real process, which can be slow to start on a loaded machine.
    async with running(connection, seconds=60):
        with pytest.raises(Unavailable):
            await connection.call_tool("crash", {})
        await until(lambda: connection.state == "down")

        started = time.perf_counter()
        with pytest.raises(Unavailable):
            await connection.call_tool("crash", {})
        assert time.perf_counter() - started < 0.1


async def test_half_open_lets_exactly_one_probe_through(flaky):
    connection = Connection("math", math_server(), cooldown=0.05, on_change=lambda *_: None)
    outcomes: list[tuple[str, float]] = []

    async def call() -> None:
        started = time.perf_counter()
        try:
            await connection.call_tool("add", {"a": 1, "b": 2})
            outcome = "ok"
        except Unavailable:
            outcome = "unavailable"
        outcomes.append((outcome, time.perf_counter() - started))

    async with running(connection):
        assert connection.state == "down"
        flaky.reachable, flaky.delay = True, 0.5
        await anyio.sleep(0.06)
        async with anyio.create_task_group() as calls:
            for _ in range(5):
                calls.start_soon(call)

    refused = [elapsed for outcome, elapsed in outcomes if outcome == "unavailable"]
    assert len(refused) == 4
    assert all(elapsed < 0.1 for elapsed in refused)
    assert [outcome for outcome, _ in outcomes].count("ok") == 1
    assert flaky.attempts == 2  # the failed first connect, then the single probe


async def test_listing_after_cooldown_reconnects_a_recovered_upstream(flaky):
    changes: list[tuple[str, str, str | None]] = []
    connection = Connection(
        "math", math_server(), cooldown=0.05, on_change=lambda *change: changes.append(change)
    )
    async with running(connection):
        assert await connection.list_tools() == []
        flaky.reachable = True
        await anyio.sleep(0.06)
        tools = await connection.list_tools()

    assert [tool.name for tool in tools] == ["add"]
    assert connection.state == "up"
    assert changes == [("math", "down", "connection refused"), ("math", "up", None)]


@pytest.mark.parametrize(
    ("delay", "reason"),
    [(0.0, "connection refused"), (0.5, "timed out after 0.1 s")],
    ids=["refused", "hung"],
)
async def test_failed_half_open_probe_restarts_the_cooldown(flaky, delay, reason):
    connection = Connection(
        "math", math_server(), timeout=0.1, cooldown=0.3, on_change=lambda *_: None
    )
    async with running(connection):
        flaky.delay = delay
        await anyio.sleep(0.35)
        with pytest.raises(Unavailable) as probe:
            await connection.call_tool("add", {"a": 1, "b": 2})

        started = time.perf_counter()
        with pytest.raises(Unavailable) as refused:
            await connection.call_tool("add", {"a": 1, "b": 2})
        elapsed = time.perf_counter() - started

    assert elapsed < 0.05
    assert flaky.attempts == 2  # the failed first connect, then the probe; no third
    assert probe.value.reason == refused.value.reason == reason


async def test_a_reconnect_that_never_finishes_is_abandoned_at_the_deadline(flaky):
    connection = Connection(
        "math", math_server(), timeout=0.1, cooldown=0.3, on_change=lambda *_: None
    )
    async with running(connection):
        flaky.reachable, flaky.delay = True, math.inf
        await anyio.sleep(0.35)
        with pytest.raises(Unavailable):
            await connection.call_tool("add", {"a": 1, "b": 2})

        flaky.delay = 0.0
        await anyio.sleep(0.35)
        result = await connection.call_tool("add", {"a": 1, "b": 2})

    assert result.content[0].text == "3"


async def test_a_failing_on_change_callback_does_not_stop_the_connection(flaky, caplog):
    def broken_sink(*_) -> None:
        raise RuntimeError("audit sink is full")

    connection = Connection("math", math_server(), cooldown=0.05, on_change=broken_sink)
    async with running(connection):  # down at startup: the callback raises
        flaky.reachable = True
        await anyio.sleep(0.06)
        result = await connection.call_tool("add", {"a": 1, "b": 2})  # up: it raises again

    assert result.content[0].text == "3"
    assert connection.state == "up"
    assert [record.exc_info[1].args[0] for record in caplog.records] == [
        "audit sink is full",
        "audit sink is full",
    ]
