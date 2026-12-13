import re

import pytest
from mcp import StdioServerParameters
from pydantic import ValidationError

from mcp_lens.config import Agent, Config, Fault, find_fault, load


def test_loads_stdio_and_http_upstreams(tmp_path):
    path = tmp_path / "lens.yaml"
    path.write_text(
        """
upstreams:
  files:
    command: npx
    args: ["-y", "@modelcontextprotocol/server-filesystem", "."]
  search:
    url: http://localhost:9000/mcp
agents:
  support-bot:
    token_env: SUPPORT_BOT_TOKEN
    allow: ["search/*", "files/read_*"]
    deny: ["files/read_secrets"]
"""
    )

    cfg = load(path)

    assert cfg.upstreams["files"].target() == StdioServerParameters(
        command="npx", args=["-y", "@modelcontextprotocol/server-filesystem", "."]
    )
    assert cfg.upstreams["search"].target() == "http://localhost:9000/mcp"
    assert cfg.agents["support-bot"].allow == ["search/*", "files/read_*"]


@pytest.mark.parametrize(
    "upstream",
    [
        {},
        {"command": "npx", "url": "http://localhost:9000/mcp"},
        {"command": "npx", "arg": ["typo"]},
    ],
    ids=["no transport", "two transports", "unknown key"],
)
def test_rejects_invalid_upstream(upstream):
    with pytest.raises(ValidationError):
        Config.model_validate({"upstreams": {"files": upstream}, "agents": {}})


@pytest.mark.parametrize("name", ["my_files", "a__b", "Files", "-files", ""])
def test_rejects_upstream_name_that_is_not_prefix_safe(name):
    with pytest.raises(ValidationError):
        Config.model_validate(
            {"upstreams": {name: {"url": "http://localhost:9000/mcp"}}, "agents": {}}
        )


@pytest.mark.parametrize(
    ("upstream", "tool", "permitted"),
    [
        ("search", "web", True),
        ("files", "read_file", True),
        ("files", "write_file", False),
        ("files", "read_secrets", False),
        ("other", "read_file", False),
    ],
)
def test_agent_rules(upstream, tool, permitted):
    agent = Agent(
        token_env="TOKEN", allow=["search/*", "files/read_*"], deny=["files/read_secrets"]
    )

    assert agent.permits(upstream, tool) is permitted


def test_agent_with_no_rules_is_permitted_nothing():
    assert not Agent(token_env="TOKEN").permits("files", "read_file")


def test_deny_beats_allow():
    agent = Agent(token_env="TOKEN", allow=["*"], deny=["files/*"])

    assert agent.permits("search", "web")
    assert not agent.permits("files", "read_file")


def test_agent_token_must_be_set_in_the_environment(monkeypatch):
    monkeypatch.delenv("TOKEN", raising=False)

    with pytest.raises(ValueError, match="TOKEN is not set"):
        Agent(token_env="TOKEN").token()


@pytest.mark.parametrize("seconds", [0, -1])
def test_upstream_timeout_must_be_positive(seconds):
    with pytest.raises(ValidationError, match="greater than 0"):
        Config.model_validate(
            {
                "upstreams": {
                    "files": {"url": "http://localhost:9000/mcp", "timeout_seconds": seconds}
                },
                "agents": {},
            }
        )


def test_delay_fault_requires_seconds():
    with pytest.raises(ValidationError, match="seconds"):
        Fault(match="notes/*", kind="delay")
    with pytest.raises(ValidationError, match="seconds"):
        Fault(match="notes/*", kind="down", seconds=1)


def test_error_fault_requires_message():
    with pytest.raises(ValidationError, match="message"):
        Fault(match="notes/*", kind="error")
    with pytest.raises(ValidationError, match="message"):
        Fault(match="notes/*", kind="empty", message="boom")


def test_fault_kind_must_be_known():
    with pytest.raises(ValidationError):
        Fault(match="notes/*", kind="explode")


def test_faults_default_to_none(tmp_path):
    path = tmp_path / "lens.yaml"
    path.write_text("upstreams:\n  a:\n    url: http://x/mcp\nagents: {}\n")

    assert load(path).faults == []


def test_first_matching_fault_wins():
    first = Fault(match="notes/delete_*", kind="down")
    second = Fault(match="notes/*", kind="empty")

    assert find_fault([first, second], "notes", "delete_note") is first
    assert find_fault([first, second], "notes", "read_note") is second
    assert find_fault([first, second], "math", "add") is None


@pytest.mark.parametrize(
    ("allow", "deny", "upstream", "may_use"),
    [
        (["notes/*"], [], "notes", True),
        (["notes/read_note"], [], "notes", True),
        (["*"], [], "notes", True),
        (["*/read_*"], [], "notes", True),
        (["notes/*"], [], "math", False),
        ([], [], "notes", False),
        (["notes/*"], ["notes/delete_*"], "notes", True),
        (["notes/*"], ["notes/*"], "notes", False),
        (["*"], ["*"], "notes", False),
    ],
)
def test_agent_may_use_an_upstream_only_if_some_tool_could_be_permitted(
    allow, deny, upstream, may_use
):
    agent = Agent(token_env="TOKEN", allow=allow, deny=deny)

    assert agent.may_use(upstream) is may_use


def test_loads_faults(tmp_path):
    path = tmp_path / "lens.yaml"
    path.write_text(
        """
upstreams:
  mail:
    url: http://localhost:9000/mcp
agents: {}
faults:
  - match: "mail/*"
    kind: delay
    seconds: 45
  - match: "mail/send"
    kind: error
    message: "503 Service Unavailable"
"""
    )

    assert load(path).faults == [
        Fault(match="mail/*", kind="delay", seconds=45),
        Fault(match="mail/send", kind="error", message="503 Service Unavailable"),
    ]


@pytest.mark.parametrize("match", ["mial/*", "calendar/list_events"])
def test_rejects_fault_that_matches_no_upstream(match):
    with pytest.raises(ValidationError, match=re.escape(f"fault '{match}' (down) matches no")):
        Config.model_validate(
            {
                "upstreams": {"mail": {"url": "http://localhost:9000/mcp"}},
                "agents": {},
                "faults": [{"match": match, "kind": "down"}],
            }
        )
