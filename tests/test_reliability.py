"""The design's reliability table, one test per row, with no LLM involved.

Three in-process upstreams sit behind the gateway. Mail can be made to hang, as a stuck server
would, while the test checks that the agent still gets prompt, explicit answers.
"""

import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timedelta

import anyio
import httpx2
import pytest
import uvicorn
from mcp import Client, types
from mcp.client.streamable_http import streamable_http_client
from mcp.server import Server

from mcp_lens.gateway import build_app

pytestmark = pytest.mark.anyio

TIMEOUT = 0.2
COOLDOWN = 0.3


class Hang:
    """While `on`, mail answers nothing: not the handshake, not a listing, not a call."""

    def __init__(self) -> None:
        self.on = False
        self.waiting = 0

    async def wait(self) -> None:
        if self.on:
            self.waiting += 1
            await anyio.sleep_forever()


def upstream(name: str, hang: Hang | None = None) -> Server:
    async def wait() -> None:
        if hang is not None:
            await hang.wait()

    @asynccontextmanager
    async def lifespan(_: Server) -> AsyncIterator[dict]:
        await wait()
        yield {}

    async def list_tools(ctx, params) -> types.ListToolsResult:
        await wait()
        return types.ListToolsResult(
            tools=[types.Tool(name="search", input_schema={"type": "object"})]
        )

    async def call_tool(ctx, params) -> types.CallToolResult:
        await wait()
        return types.CallToolResult(content=[types.TextContent(type="text", text=f"{name} found")])

    return Server(name, lifespan=lifespan, on_list_tools=list_tools, on_call_tool=call_tool)


@pytest.fixture
def hang() -> Hang:
    return Hang()


@pytest.fixture
def upstreams(hang):
    return {
        "mail": upstream("mail", hang),
        "calendar": upstream("calendar"),
        "crm": upstream("crm"),
    }


@pytest.fixture
def gateway_options():
    return {"timeout": TIMEOUT, "cooldown": COOLDOWN}


def bounded() -> anyio.CancelScope:
    """Each test is bounded, so a hang fails it fast instead of stalling the suite."""
    return anyio.fail_after(10, reason="the test hung for 10 s")


async def until(condition: Callable[[], object]) -> None:
    with anyio.fail_after(10):
        while not condition():
            await anyio.sleep(0.01)


def mail_trail(audit_events: list[dict]) -> list[str]:
    """Mail's call outcomes and state changes, in the order they were audited."""
    trail = []
    for event in audit_events:
        if event.get("upstream") == "mail":
            trail.append(event["state"])
        elif "outcome" in event and event.get("tool", "").startswith("mail__"):
            trail.append(event["outcome"])
    return trail


def call_events(audit_events: list[dict], tool: str) -> list[dict]:
    return [event for event in audit_events if event.get("tool") == tool and "outcome" in event]


async def time_out_mail(admin: Client, times: int) -> None:
    for _ in range(times):
        await admin.call_tool("mail__search", {})


async def test_hung_mail_call_returns_unavailable_within_the_deadline(connect, hang, audit_events):
    with bounded():
        async with connect("admin-secret") as admin:
            hang.on = True
            started = time.perf_counter()
            result = await admin.call_tool("mail__search", {})
            elapsed = time.perf_counter() - started

    assert elapsed < 0.5
    assert result.is_error
    assert "The mail server is unavailable right now (timed out after 0.2 s)" in (
        result.content[0].text
    )
    assert [event["outcome"] for event in call_events(audit_events, "mail__search")] == ["timeout"]


async def test_breaker_opens_after_three_consecutive_timeouts(connect, hang, audit_events):
    with bounded():
        async with connect("admin-secret") as admin:
            hang.on = True
            await time_out_mail(admin, 3)
            started = time.perf_counter()
            fourth = await admin.call_tool("mail__search", {})
            elapsed = time.perf_counter() - started
            await until(lambda: "down" in mail_trail(audit_events))

    assert elapsed < 0.05
    assert fourth.is_error
    last = call_events(audit_events, "mail__search")[-1]
    assert last["outcome"] == "unavailable"
    assert last["reason"] == "timed out after 0.2 s"
    assert mail_trail(audit_events)[:3] == ["timeout", "timeout", "timeout"]
    assert "down" in mail_trail(audit_events)


async def test_calendar_and_crm_succeed_while_mail_hangs(connect, hang, audit_events):
    with bounded():
        async with connect("admin-secret") as admin:
            # The client lists once to validate results; not under test here.
            await admin.list_tools()
            hang.on = True
            async with anyio.create_task_group() as calls:
                calls.start_soon(admin.call_tool, "mail__search", {})
                await until(lambda: hang.waiting)
                # Mail's call is still in flight, so these only pass if calls run side by side.
                started = time.perf_counter()
                calendar = await admin.call_tool("calendar__search", {})
                crm = await admin.call_tool("crm__search", {})
                elapsed = time.perf_counter() - started

    assert elapsed < TIMEOUT
    assert calendar.content[0].text == "calendar found"
    assert crm.content[0].text == "crm found"
    assert call_events(audit_events, "calendar__search")[0]["outcome"] == "ok"
    assert call_events(audit_events, "crm__search")[0]["outcome"] == "ok"
    mail = call_events(audit_events, "mail__search")[0]
    assert mail["outcome"] == "timeout"
    assert mail["reason"] == "timed out after 0.2 s"


async def test_listing_returns_within_the_deadline_with_last_known_mail_tools(connect, hang):
    with bounded():
        async with connect("admin-secret") as admin:
            before = [tool.name for tool in (await admin.list_tools()).tools]
            hang.on = True
            started = time.perf_counter()
            after = [tool.name for tool in (await admin.list_tools(cache_mode="bypass")).tools]
            elapsed = time.perf_counter() - started

    assert elapsed < 0.5
    assert hang.waiting == 1  # mail was really asked, and did not answer
    assert after == before == ["mail__search", "calendar__search", "crm__search"]


async def test_concurrent_calls_during_half_open_do_not_wait_for_the_probe(
    connect, hang, audit_events
):
    with bounded():
        async with connect("admin-secret") as admin:
            hang.on = True
            await time_out_mail(admin, 3)
            await until(lambda: "down" in mail_trail(audit_events))
            await anyio.sleep(COOLDOWN)
            # Mail is still hung, so the one probe waits out the full deadline on the handshake.
            async with anyio.create_task_group() as calls:
                for _ in range(5):
                    calls.start_soon(admin.call_tool, "mail__search", {})

    half_open = call_events(audit_events, "mail__search")[3:]
    probes = [event for event in half_open if event["outcome"] == "timeout"]
    refused = [event for event in half_open if event["outcome"] == "unavailable"]
    assert len(probes) == 1
    assert len(refused) == 4
    assert all(event["ms"] < 50 for event in refused)
    # Refused while the probe was still waiting, not after it had given up.
    probe_started = datetime.fromisoformat(probes[0]["time"])
    probe_ended = probe_started + timedelta(milliseconds=probes[0]["ms"])
    assert all(
        probe_started <= datetime.fromisoformat(event["time"]) < probe_ended for event in refused
    )


async def test_mail_recovers_after_cooldown_and_breaker_closes(connect, hang, audit_events):
    with bounded():
        async with connect("admin-secret") as admin:
            hang.on = True
            await time_out_mail(admin, 3)
            await until(lambda: "down" in mail_trail(audit_events))
            hang.on = False
            await anyio.sleep(COOLDOWN)
            result = await admin.call_tool("mail__search", {})

    assert result.content[0].text == "mail found"
    assert call_events(audit_events, "mail__search")[-1]["outcome"] == "ok"
    assert mail_trail(audit_events)[-2:] == ["up", "ok"]


async def test_audit_records_failure_and_recovery(connect, hang, audit_events):
    with bounded():
        async with connect("admin-secret") as admin:
            hang.on = True
            await time_out_mail(admin, 3)
            await until(lambda: "down" in mail_trail(audit_events))
            hang.on = False
            await anyio.sleep(COOLDOWN)
            await admin.call_tool("mail__search", {})

    assert mail_trail(audit_events) == ["timeout", "timeout", "timeout", "down", "up", "ok"]


async def test_timeout_counter_resets_after_an_answer(connect, hang, audit_events):
    with bounded():
        async with connect("admin-secret") as admin:
            for _ in range(2):
                hang.on = True
                await time_out_mail(admin, 1)
                hang.on = False
                await admin.call_tool("mail__search", {})
            hang.on = True
            await time_out_mail(admin, 1)
            hang.on = False
            last = await admin.call_tool("mail__search", {})

    assert last.content[0].text == "mail found"  # still closed: the call reached mail
    assert mail_trail(audit_events) == ["timeout", "ok", "timeout", "ok", "timeout", "ok"]


async def test_gateway_shuts_down_promptly_while_an_upstream_hangs(upstreams, agents, hang):
    # A deadline long enough that mail is still hanging on the call when the gateway stops.
    app = build_app(upstreams, agents, audit=lambda _: None, timeout=60)
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="warning"))

    async def call_mail(url: str) -> None:
        headers = {"Authorization": "Bearer admin-secret"}
        async with (
            httpx2.AsyncClient(headers=headers) as http,
            Client(streamable_http_client(url, http_client=http)) as admin,
        ):
            hang.on = True
            await admin.call_tool("mail__search", {})

    with bounded():
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(server.serve)
            await until(lambda: server.started)
            port = server.servers[0].sockets[0].getsockname()[1]
            async with anyio.create_task_group() as agent:
                agent.start_soon(call_mail, f"http://127.0.0.1:{port}/mcp")
                await until(lambda: hang.waiting)
                # The agent gives up; the gateway's call to mail is still in flight.
                agent.cancel_scope.cancel()
            started = time.perf_counter()
            server.should_exit = True
    elapsed = time.perf_counter() - started

    assert elapsed < 3
