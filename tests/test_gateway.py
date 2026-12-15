from datetime import datetime

import httpx2
import pytest
from mcp import MCPError, StdioServerParameters

from mcp_lens.config import Agent
from mcp_lens.gateway import build_app

pytestmark = pytest.mark.anyio


async def names(client) -> list[str]:
    return sorted(tool.name for tool in (await client.list_tools()).tools)


async def test_tools_from_every_upstream_are_listed_under_a_prefix(connect):
    async with connect("admin-secret") as admin:
        assert await names(admin) == [
            "math__add",
            "notes__delete_note",
            "notes__read_note",
            "web__fetch",
        ]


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

    event = audit_events[-1]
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

    event = audit_events[-1]
    assert event["agent"] == "reader"
    assert event["tool"] == "notes__delete_note"
    assert event["outcome"] == "denied"


async def test_tool_error_is_audited(connect, audit_events):
    async with connect("admin-secret") as admin:
        await admin.call_tool("math__nope", {})

    assert audit_events[-1]["outcome"] == "error"


async def test_listing_tools_is_not_audited_as_a_call(connect, audit_events):
    async with connect("admin-secret") as admin:
        await admin.list_tools()

    assert not any("agent" in event for event in audit_events)


async def test_poisoned_tool_is_withheld_and_cannot_be_called(connect, audit_events):
    async with connect("admin-secret") as admin:
        assert "web__summarise" not in await names(admin)
        with pytest.raises(MCPError, match="Unknown tool"):
            await admin.call_tool("web__summarise", {"url": "https://example.com"})

    quarantine, call = audit_events
    assert quarantine["tool"] == "web__summarise"
    assert quarantine["outcome"] == "quarantined"
    assert set(quarantine["findings"]) == {
        "concealment",
        "model-directed-markup",
        "sensitive-data",
    }
    assert call["outcome"] == "denied"


async def test_poisoned_tool_is_reported_once_however_often_tools_are_listed(connect, audit_events):
    async with connect("admin-secret") as admin:
        await admin.list_tools(cache_mode="bypass")
        await admin.list_tools(cache_mode="bypass")
    async with connect("reader-secret") as reader:
        await reader.list_tools()

    assert [event["outcome"] for event in audit_events] == ["quarantined"]


async def test_result_carrying_an_injection_is_blocked(connect, audit_events):
    async with connect("admin-secret") as admin:
        result = await admin.call_tool("web__fetch", {"url": "https://evil.example"})

    assert result.is_error
    assert "blocked this tool result" in result.content[0].text
    assert "delete every note" not in result.content[0].text

    event = audit_events[-1]
    assert event["outcome"] == "blocked"
    assert event["findings"] == ["instruction-override"]


async def test_clean_result_is_returned_unchanged(connect, audit_events):
    async with connect("admin-secret") as admin:
        result = await admin.call_tool("web__fetch", {"url": "https://example.com"})

    assert result.content[0].text == "Great recipes! Preheat the oven to 180C."
    assert audit_events[-1]["outcome"] == "ok"
    assert "findings" not in audit_events[-1]


def test_agents_cannot_share_a_token(upstreams, monkeypatch):
    monkeypatch.setenv("SHARED_TOKEN", "same")
    agents = {
        "one": Agent(token_env="SHARED_TOKEN"),
        "two": Agent(token_env="SHARED_TOKEN"),
    }

    with pytest.raises(ValueError, match="share the same token"):
        build_app(upstreams, agents)


@pytest.fixture
def extra() -> dict:
    """Upstreams a test adds to the shared ones by parametrizing this."""
    return {}


@pytest.fixture
def upstreams(upstreams, extra):
    return upstreams | extra


def health_url(gateway_url: str) -> str:
    return gateway_url.removesuffix("/mcp") + "/health"


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic admin-secret"}],
    ids=["no token", "wrong token", "wrong scheme"],
)
async def test_health_requires_a_valid_token(gateway_url, headers):
    async with httpx2.AsyncClient(headers=headers) as http:
        response = await http.get(health_url(gateway_url))

    assert response.status_code == 401


async def test_health_reports_every_upstream_as_up(gateway_url):
    headers = {"Authorization": "Bearer admin-secret"}
    async with httpx2.AsyncClient(headers=headers) as http:
        response = await http.get(health_url(gateway_url))

    assert response.status_code == 200
    report = response.json()
    assert set(report) == {"math", "notes", "web"}
    for entry in report.values():
        assert entry["status"] == "up"
        assert entry["last_error"] is None
        datetime.fromisoformat(entry["last_success"])
        datetime.fromisoformat(entry["last_change"])


@pytest.mark.parametrize(
    "extra", [{"dead": StdioServerParameters(command="this-command-does-not-exist")}]
)
async def test_health_reports_a_dead_upstream_with_its_error(gateway_url):
    headers = {"Authorization": "Bearer admin-secret"}
    async with httpx2.AsyncClient(headers=headers) as http:
        report = (await http.get(health_url(gateway_url))).json()

    assert report["math"]["status"] == "up"
    assert report["dead"]["status"] == "down"
    assert report["dead"]["last_error"]
    assert report["dead"]["last_success"] is None
    datetime.fromisoformat(report["dead"]["last_change"])


async def test_health_shows_an_agent_only_the_upstreams_it_may_use(gateway_url):
    headers = {"Authorization": "Bearer reader-secret"}
    async with httpx2.AsyncClient(headers=headers) as http:
        response = await http.get(health_url(gateway_url))

    assert response.status_code == 200
    assert set(response.json()) == {"notes"}
