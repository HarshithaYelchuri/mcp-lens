from datetime import datetime

import httpx2
import pytest
from mcp import MCPError

from mcp_warden.config import Agent
from mcp_warden.gateway import build_app

pytestmark = pytest.mark.anyio


async def names(client) -> list[str]:
    return sorted(tool.name for tool in (await client.list_tools()).tools)


async def test_tools_from_every_upstream_are_listed_under_a_prefix(connect):
    async with connect("admin-secret") as admin:
        assert await names(admin) == ["math__add", "notes__delete_note", "notes__read_note"]


async def test_listed_tool_keeps_its_description_and_schema(connect):
    async with connect("admin-secret") as admin:
        listed = await admin.list_tools()

    add = next(tool for tool in listed.tools if tool.name == "math__add")
    assert add.description == "Add two numbers."
    assert set(add.input_schema["properties"]) == {"a", "b"}


async def test_call_is_routed_to_the_owning_upstream(connect):
    async with connect("admin-secret") as admin:
        result = await admin.call_tool("notes__read_note", {"title": "todo"})

    assert not result.is_error
    assert result.content[0].text == "contents of todo"


@pytest.mark.parametrize("name", ["nope__add", "add", "math__"])
async def test_name_that_maps_to_no_upstream_is_rejected(connect, name):
    async with connect("admin-secret") as admin:
        with pytest.raises(MCPError, match="Unknown tool"):
            await admin.call_tool(name, {})


async def test_upstream_error_is_passed_through(connect):
    async with connect("admin-secret") as admin:
        result = await admin.call_tool("math__nope", {})

    assert result.is_error
    assert "Unknown tool: nope" in result.content[0].text


async def test_agent_only_sees_tools_its_policy_allows(connect):
    async with connect("reader-secret") as reader:
        assert await names(reader) == ["notes__read_note"]


async def test_agent_can_call_an_allowed_tool(connect):
    async with connect("reader-secret") as reader:
        result = await reader.call_tool("notes__read_note", {"title": "todo"})

    assert result.content[0].text == "contents of todo"


@pytest.mark.parametrize(
    ("real", "invented"),
    [("notes__delete_note", "notes__delete_nothing"), ("math__add", "math__nothing")],
)
async def test_forbidden_call_does_not_reveal_whether_the_tool_exists(connect, real, invented):
    async with connect("reader-secret") as reader:
        with pytest.raises(MCPError) as for_real:
            await reader.call_tool(real, {})
        with pytest.raises(MCPError) as for_invented:
            await reader.call_tool(invented, {})

    assert for_real.value.code == for_invented.value.code
    assert for_real.value.message == f"Unknown tool: {real}"
    assert for_invented.value.message == f"Unknown tool: {invented}"


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic admin-secret"}],
    ids=["no token", "wrong token", "wrong scheme"],
)
async def test_request_without_a_valid_token_is_refused(gateway_url, headers):
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}

    async with httpx2.AsyncClient(headers=headers) as http:
        response = await http.post(gateway_url, json=request)

    assert response.status_code == 401


async def test_successful_call_is_audited(connect, audit_events):
    async with connect("reader-secret") as reader:
        await reader.call_tool("notes__read_note", {"title": "todo"})

    [event] = audit_events
    assert datetime.fromisoformat(event.pop("time")).tzinfo is not None
    assert event.pop("ms") >= 0
    assert event == {
        "agent": "reader",
        "tool": "notes__read_note",
        "arguments": {"title": "todo"},
        "outcome": "ok",
    }


async def test_denied_call_is_audited(connect, audit_events):
    async with connect("reader-secret") as reader:
        with pytest.raises(MCPError):
            await reader.call_tool("notes__delete_note", {"title": "todo"})

    [event] = audit_events
    assert event["agent"] == "reader"
    assert event["tool"] == "notes__delete_note"
    assert event["outcome"] == "denied"


async def test_tool_error_is_audited(connect, audit_events):
    async with connect("admin-secret") as admin:
        await admin.call_tool("math__nope", {})

    [event] = audit_events
    assert event["outcome"] == "error"


async def test_listing_tools_is_not_audited(connect, audit_events):
    async with connect("admin-secret") as admin:
        await admin.list_tools()

    assert audit_events == []


def test_agents_cannot_share_a_token(upstreams, monkeypatch):
    monkeypatch.setenv("SHARED_TOKEN", "same")
    agents = {
        "one": Agent(token_env="SHARED_TOKEN"),
        "two": Agent(token_env="SHARED_TOKEN"),
    }

    with pytest.raises(ValueError, match="share the same token"):
        build_app(upstreams, agents)
