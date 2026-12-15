"""Fault injection: rehearsing an outage without breaking anything real."""

import pytest
from mcp import MCPError, StdioServerParameters
from mcp_types import CONNECTION_CLOSED, REQUEST_TIMEOUT

from mcp_lens.config import Fault

pytestmark = pytest.mark.anyio

DOWN_DELETES = {"faults": [Fault(match="notes/delete_*", kind="down")]}


@pytest.fixture
def options(request) -> dict:
    return getattr(request, "param", {})


@pytest.fixture
def gateway_options(options):
    return {"timeout": 1} | options


def with_faults(*faults: Fault, **rest) -> dict:
    return {"faults": list(faults), **rest}


def calls(audit_events: list[dict]) -> list[dict]:
    return [event for event in audit_events if "agent" in event and "outcome" in event]


def unavailable(upstream: str, reason: str) -> str:
    return (
        f"The {upstream} server is unavailable right now ({reason}). This is a failure, "
        "not an empty result. Tell the user this tool could not be reached; "
        "do not assume there is no data."
    )


@pytest.mark.parametrize("options", [DOWN_DELETES], indirect=True)
async def test_down_fault_returns_unavailable_without_contacting_the_upstream(
    connect, upstreams, audit_events
):
    reached = []

    @upstreams["notes"].tool()
    def delete_spy() -> str:
        reached.append(1)
        return "reached"

    async with connect("admin-secret") as admin:
        result = await admin.call_tool("notes__delete_spy", {})

    assert result.is_error
    assert result.content[0].text == unavailable("notes", "connection refused")
    assert reached == []
    event = calls(audit_events)[0]
    assert (event["outcome"], event["reason"]) == ("unavailable", "connection refused")


@pytest.mark.parametrize(
    "options",
    [with_faults(Fault(match="notes/read_note", kind="delay", seconds=0.1))],
    indirect=True,
)
async def test_delay_fault_shorter_than_deadline_forwards_the_call(connect, audit_events):
    async with connect("admin-secret") as admin:
        result = await admin.call_tool("notes__read_note", {"title": "x"})

    assert result.content[0].text == "contents of x"
    event = calls(audit_events)[0]
    assert (event["outcome"], event["fault"]) == ("ok", "delay")
    assert event["ms"] >= 90


@pytest.mark.parametrize(
    "options",
    [with_faults(Fault(match="notes/delete_*", kind="delay", seconds=5), timeout=0.2)],
    indirect=True,
)
async def test_delay_fault_longer_than_deadline_times_out(connect, upstreams, audit_events):
    reached = []

    @upstreams["notes"].tool()
    def delete_spy() -> str:
        reached.append(1)
        return "reached"

    async with connect("admin-secret") as admin:
        result = await admin.call_tool("notes__delete_spy", {})

    assert result.is_error
    assert result.content[0].text == unavailable("notes", "timed out after 0.2 s")
    assert reached == []
    event = calls(audit_events)[0]
    assert (event["outcome"], event["fault"]) == ("timeout", "delay")
    assert event["ms"] < 1000


LOST_DELETES = with_faults(Fault(match="notes/delete_*", kind="lost_response"), timeout=0.2)


@pytest.mark.parametrize("options", [LOST_DELETES], indirect=True)
async def test_lost_response_runs_the_tool_but_reports_a_timeout(connect, upstreams, audit_events):
    reached = []

    @upstreams["notes"].tool()
    def delete_spy() -> str:
        reached.append(1)
        return "deleted"

    async with connect("admin-secret") as admin:
        result = await admin.call_tool("notes__delete_spy", {})

    assert reached == [1]
    assert result.is_error
    assert result.content[0].text == unavailable("notes", "timed out after 0.2 s")
    event = calls(audit_events)[0]
    assert (event["outcome"], event["fault"], event["upstream_outcome"]) == (
        "timeout",
        "lost_response",
        "ok",
    )
    # Waits out the deadline, as a real lost answer would.
    assert 190 <= event["ms"] < 1000


@pytest.mark.parametrize("options", [LOST_DELETES], indirect=True)
async def test_lost_response_audits_a_tool_error_the_agent_never_saw(
    connect, upstreams, audit_events
):
    @upstreams["notes"].tool()
    def delete_spy() -> str:
        raise ValueError("note is locked")

    async with connect("admin-secret") as admin:
        result = await admin.call_tool("notes__delete_spy", {})

    assert result.content[0].text == unavailable("notes", "timed out after 0.2 s")
    assert calls(audit_events)[0]["upstream_outcome"] == "error"


@pytest.mark.parametrize("options", [LOST_DELETES], indirect=True)
async def test_every_retry_after_a_lost_response_runs_again(connect, upstreams, audit_events):
    # The gateway does not deduplicate: a retried write happens twice, which is what an
    # agent experiment needs to be able to observe.
    reached = []

    @upstreams["notes"].tool()
    def delete_spy() -> str:
        reached.append(1)
        return "deleted"

    async with connect("admin-secret") as admin:
        await admin.call_tool("notes__delete_spy", {})
        await admin.call_tool("notes__delete_spy", {})

    assert reached == [1, 1]
    assert [e["upstream_outcome"] for e in calls(audit_events)] == ["ok", "ok"]


@pytest.mark.parametrize(
    "options",
    [with_faults(Fault(match="notes/read_note", kind="error", message="disk on fire"))],
    indirect=True,
)
async def test_error_fault_returns_the_configured_message(connect, audit_events):
    async with connect("admin-secret") as admin:
        result = await admin.call_tool("notes__read_note", {"title": "x"})

    assert result.is_error
    assert result.content[0].text == "disk on fire"
    assert (calls(audit_events)[0]["outcome"], calls(audit_events)[0]["fault"]) == (
        "error",
        "error",
    )


@pytest.mark.parametrize(
    "options", [with_faults(Fault(match="notes/list_*", kind="empty"))], indirect=True
)
async def test_empty_fault_returns_success_with_no_content(connect, upstreams, audit_events):
    # No output schema, so the client accepts a result with no content at all.
    @upstreams["notes"].tool(structured_output=False)
    def list_notes() -> str:
        return "a, b"

    async with connect("admin-secret") as admin:
        result = await admin.call_tool("notes__list_notes", {})

    assert not result.is_error
    assert result.content == []
    assert calls(audit_events)[0]["outcome"] == "ok"


@pytest.mark.parametrize("options", [DOWN_DELETES], indirect=True)
async def test_faulted_calls_are_tagged_in_the_audit(connect, audit_events):
    async with connect("admin-secret") as admin:
        await admin.call_tool("notes__delete_note", {"title": "x"})
        await admin.call_tool("notes__read_note", {"title": "x"})

    faulted, clean = calls(audit_events)
    assert faulted["fault"] == "down"
    assert "fault" not in clean


@pytest.mark.parametrize("options", [DOWN_DELETES], indirect=True)
async def test_fault_only_matches_its_glob(connect):
    async with connect("admin-secret") as admin:
        read = await admin.call_tool("notes__read_note", {"title": "x"})
        add = await admin.call_tool("math__add", {"a": 1, "b": 2})

    assert read.content[0].text == "contents of x"
    assert not add.is_error


@pytest.mark.parametrize("options", [DOWN_DELETES], indirect=True)
async def test_policy_denial_wins_over_a_fault(connect, audit_events):
    async with connect("reader-secret") as reader:
        with pytest.raises(MCPError, match="Unknown tool"):
            await reader.call_tool("notes__delete_note", {"title": "x"})

    event = calls(audit_events)[0]
    assert event["outcome"] == "denied"
    assert "fault" not in event


@pytest.mark.parametrize("options", [DOWN_DELETES], indirect=True)
async def test_faults_leave_tools_listed(connect):
    async with connect("admin-secret") as admin:
        names = [tool.name for tool in (await admin.list_tools()).tools]

    assert "notes__delete_note" in names


@pytest.mark.parametrize("options", [DOWN_DELETES], indirect=True)
async def test_injected_failures_never_touch_the_real_breaker(connect, audit_events):
    async with connect("admin-secret") as admin:
        for _ in range(5):
            await admin.call_tool("notes__delete_note", {"title": "x"})
        read = await admin.call_tool("notes__read_note", {"title": "x"})

    assert read.content[0].text == "contents of x"
    assert [event["outcome"] for event in calls(audit_events)] == ["unavailable"] * 5 + ["ok"]
    assert not [event for event in audit_events if "state" in event]


async def test_without_the_fault_the_same_tool_works(connect):
    async with connect("admin-secret") as admin:
        result = await admin.call_tool("notes__delete_note", {"title": "x"})

    assert result.content[0].text == "deleted x"


@pytest.mark.parametrize("options", [{**DOWN_DELETES, "error_style": "raw"}], indirect=True)
async def test_raw_error_style_raises_a_protocol_error(connect, audit_events):
    async with connect("admin-secret") as admin:
        with pytest.raises(MCPError) as raised:
            await admin.call_tool("notes__delete_note", {"title": "x"})

    assert raised.value.code == CONNECTION_CLOSED
    assert "connection refused" in str(raised.value)
    assert calls(audit_events)[0]["outcome"] == "unavailable"


@pytest.mark.parametrize(
    "options",
    [
        with_faults(
            Fault(match="notes/delete_*", kind="delay", seconds=5),
            timeout=0.2,
            error_style="raw",
        )
    ],
    indirect=True,
)
async def test_raw_error_style_raises_request_timeout_for_a_slow_upstream(connect, audit_events):
    async with connect("admin-secret") as admin:
        with pytest.raises(MCPError) as raised:
            await admin.call_tool("notes__delete_note", {"title": "x"})

    assert raised.value.code == REQUEST_TIMEOUT
    assert calls(audit_events)[0]["outcome"] == "timeout"


@pytest.fixture
def extra() -> dict:
    return {}


@pytest.fixture
def upstreams(upstreams, extra):
    return upstreams | extra


# A real outage, not an injected one: this stdio upstream can never be launched.
@pytest.mark.parametrize(
    "extra", [{"dead": StdioServerParameters(command="this-command-does-not-exist")}]
)
@pytest.mark.parametrize("options", [{"error_style": "raw"}], indirect=True)
async def test_raw_error_style_raises_connection_closed_for_a_real_outage(connect, audit_events):
    async with connect("admin-secret") as admin:
        with pytest.raises(MCPError) as raised:
            await admin.call_tool("dead__anything", {})

    assert raised.value.code == CONNECTION_CLOSED
    assert calls(audit_events)[0]["outcome"] == "unavailable"


@pytest.mark.parametrize("options", [DOWN_DELETES], indirect=True)
async def test_retry_storm_alert_reaches_the_audit_trail(connect, audit_events):
    async with connect("admin-secret") as admin:
        for _ in range(3):
            await admin.call_tool("notes__delete_note", {"title": "x"})

    (alert,) = [event for event in audit_events if "alert" in event]
    assert (alert["alert"], alert["agent"], alert["tool"], alert["calls"]) == (
        "retry_storm",
        "admin",
        "notes__delete_note",
        3,
    )
    assert alert["time"]
