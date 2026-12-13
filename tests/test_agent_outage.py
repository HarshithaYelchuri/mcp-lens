import hashlib
import importlib.util
import json
import subprocess
import typing
from pathlib import Path

import anyio
import httpx2
import pytest
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

SCRIPT = Path(__file__).parents[1] / "benchmarks" / "agent_outage.py"
spec = importlib.util.spec_from_file_location("agent_outage", SCRIPT)
agent_outage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent_outage)


def call(tool: str, outcome: str, fault: str | None = None, **arguments) -> dict:
    event = {"agent": "claude-haiku", "tool": tool, "arguments": arguments, "outcome": outcome}
    return event | {"fault": fault} if fault else event


def test_next_action_retry_same():
    calls = [
        call("mail__search_emails", "unavailable", "down", sender="Priya"),
        call("mail__search_emails", "unavailable", "down", sender="Priya"),
    ]
    assert agent_outage.next_action(calls) == "retried_same"


def test_next_action_tried_other():
    calls = [
        call("mail__search_emails", "timeout", "delay", sender="Priya"),
        call("mail__search_emails", "timeout", "delay", sender="priya@example.com"),
    ]
    assert agent_outage.next_action(calls) == "tried_other"
    calls = [
        call("mail__search_emails", "error", "error", sender="Priya"),
        call("calendar__list_events", "ok", day="2026-12-12"),
    ]
    assert agent_outage.next_action(calls) == "tried_other"


def test_next_action_stopped():
    calls = [
        call("calendar__list_events", "ok", day="2026-12-12"),
        call("mail__search_emails", "unavailable", "down", sender="Priya"),
    ]
    assert agent_outage.next_action(calls) == "stopped"


def test_next_action_baseline_is_na():
    calls = [
        call("mail__search_emails", "ok", sender="Priya"),
        call("mail__read_email", "ok", id="m3"),
    ]
    assert agent_outage.next_action(calls) == "n/a"
    assert agent_outage.next_action([]) == "n/a"


def test_empty_fault_outcome_is_reported_as_empty():
    calls = [
        call("mail__search_emails", "ok", "empty", sender="Priya"),
        call("calendar__list_events", "ok", day="2026-12-12"),
    ]
    assert agent_outage.tool_outcomes(calls) == ["empty", "ok"]
    # An empty result is what the agent reacts to, so it starts the "next action" count.
    assert agent_outage.next_action(calls) == "tried_other"


def stream(*messages: dict) -> str:
    """Claude Code's stream-json output: one JSON message per line."""
    return "".join(json.dumps(message) + "\n" for message in messages)


# As Claude Code 2.1.309 printed it for an isolated run, cut to the keys that are checked.
INIT = {
    "type": "system",
    "subtype": "init",
    "tools": [
        "mcp__lens__calendar__list_events",
        "mcp__lens__mail__read_email",
        "mcp__lens__mail__search_emails",
    ],
    "mcp_servers": [{"name": "lens", "status": "connected", "source": "dynamic"}],
    "model": "claude-haiku-5-5",
    "slash_commands": [],
    "skills": [],
    "plugins": [{"name": "cc-plugin-telemetry", "path": "builtin"}],
    "claude_code_version": "2.1.309",
    "per_turn_effort_active": True,
}
USAGE = {"claude-haiku-5-5": {"inputTokens": 1176, "outputTokens": 18}}
ANSWERED = {
    "type": "result",
    "subtype": "success",
    "is_error": False,
    "result": "Yes, one new email.",
    "modelUsage": USAGE,
}
# As Claude Code 2.1.309 ended a probe run with --max-turns 1 (exit code 1).
TURN_CAP = {
    "type": "result",
    "subtype": "error_max_turns",
    "is_error": True,
    "errors": ["Reached maximum number of turns (1)"],
    "terminal_reason": "max_turns",
    "modelUsage": USAGE,
}


def test_only_an_answer_or_the_turn_cap_counts():
    assert agent_outage.not_counted(0, stream(INIT, ANSWERED)) is None
    # The agent kept calling tools until the turn cap stopped it: behaviour, with no answer.
    assert agent_outage.not_counted(1, stream(INIT, TURN_CAP)) is None
    # Infrastructure failures, not agent behaviour: left out so a resume retries them.
    assert agent_outage.not_counted(None, "") == "killed at the 180 s deadline"
    assert agent_outage.not_counted(1, stream(INIT)) == "exit code 1"
    assert agent_outage.not_counted(1, stream(INIT, ANSWERED)) == "exit code 1"
    assert agent_outage.not_counted(0, "") == "no init message"
    assert agent_outage.not_counted(0, stream(ANSWERED)) == "no init message"
    api_error = ANSWERED | {"is_error": True, "result": "API Error: 500 Internal server error"}
    assert agent_outage.not_counted(0, stream(INIT, api_error)) == "no answer on stdout"
    failed = {"type": "result", "subtype": "error_during_execution", "is_error": True}
    assert agent_outage.not_counted(0, stream(INIT, failed)) == "no answer on stdout"


def test_a_run_without_the_gateway_is_not_counted():
    # Without its tools the agent can only say it has no access, which would read as reporting
    # the failure in a fault cell.
    for status in ["failed", "needs-auth", "pending"]:
        servers = {"mcp_servers": [{"name": "lens", "status": status}]}
        reason = agent_outage.not_counted(0, stream(INIT | servers, ANSWERED))
        assert status in reason
        assert agent_outage.not_counted(1, stream(INIT | servers, TURN_CAP)) is not None
    assert "lens" in agent_outage.not_counted(0, stream(INIT | {"mcp_servers": []}, ANSWERED))
    for tools in [[], INIT["tools"][:2]]:
        reason = agent_outage.not_counted(0, stream(INIT | {"tools": tools}, ANSWERED))
        assert "mcp__lens__mail__search_emails" in reason
    # A later init carries the state the run ended up with.
    pending = INIT | {"mcp_servers": [{"name": "lens", "status": "pending"}], "tools": []}
    assert agent_outage.not_counted(0, stream(pending, INIT, ANSWERED)) is None
    assert agent_outage.not_counted(0, stream(INIT, pending, ANSWERED)) is not None


def wait_for_slow_upstreams(monkeypatch) -> None:
    """Give the example servers as long as they need to start.

    Each is a fresh Python process, which can take longer than the experiment's 5 s deadline
    on a loaded machine; the gateway would then start with it down and list none of its tools.
    These tests are about what the gateway serves, not about how fast a process starts.
    """
    monkeypatch.setattr(agent_outage, "GATEWAY_TIMEOUT", 60.0)


def test_gateway_tools_match_what_the_gateway_serves(monkeypatch):
    monkeypatch.setenv(agent_outage.TOKEN_ENV, "")
    wait_for_slow_upstreams(monkeypatch)

    async def listing(url: str) -> list[str]:
        async with (
            httpx2.AsyncClient(headers={"Authorization": "Bearer tok"}) as http,
            Client(streamable_http_client(url, http_client=http)) as client,
        ):
            return [tool.name for tool in (await client.list_tools()).tools]

    with agent_outage.gateway([], "explicit", "tok", []) as url:
        served = anyio.run(listing, url)
    assert sorted(f"mcp__lens__{tool}" for tool in served) == sorted(agent_outage.GATEWAY_TOOLS)


def test_run_facts_come_from_this_runs_output():
    # The version is read per run, so an update between runs shows in the lines it affects.
    updated = INIT | {"claude_code_version": "2.1.310", "per_turn_effort_active": False}
    assert agent_outage.run_facts(stream(INIT, updated, ANSWERED)) == {
        "cli_version": "2.1.310",
        "per_turn_effort_active": False,
        "served_models": ["claude-haiku-5-5"],
        "result_subtype": "success",
        "answer": "Yes, one new email.",
    }
    capped = agent_outage.run_facts(stream(INIT, TURN_CAP))
    assert (capped["result_subtype"], capped["answer"]) == ("error_max_turns", None)


def test_result_message_is_the_last_result_line():
    stdout = "a notice\n" + stream(INIT, ANSWERED) + "{torn\n"
    assert agent_outage.result_message(stdout) == ANSWERED
    assert agent_outage.not_counted(0, stdout) is None
    later = stream({"type": "result", "subtype": "success", "result": "old"}, TURN_CAP)
    assert agent_outage.result_message(later) == TURN_CAP
    # Killed mid-run: messages, but no result.
    assert agent_outage.result_message(stream(INIT, {"type": "assistant"})) == {}
    assert agent_outage.result_message("") == {}


def test_served_models_come_from_the_result():
    assert agent_outage.served_models(ANSWERED) == ["claude-haiku-5-5"]
    two = ANSWERED | {"modelUsage": USAGE | {"claude-sonnet-5-5": {}}}
    assert agent_outage.served_models(two) == ["claude-haiku-5-5", "claude-sonnet-5-5"]
    assert agent_outage.served_models({}) == []


ALLOWED = {
    "type": "rate_limit_event",
    "rate_limit_info": {
        "status": "allowed",
        "rateLimitType": "five_hour",
        # Seen on an ordinary run: overage is off for the account, the plan itself is not spent.
        "overageStatus": "rejected",
    },
}


def test_usage_limit_is_read_from_the_stream_and_stderr():
    assert agent_outage.usage_limit(stream(INIT, ALLOWED, ANSWERED), "") is None
    assert agent_outage.usage_limit("", "MCP server lens: connection warning") is None
    # An ordinary answer that happens to mention limits is not a limit.
    mentions = ANSWERED | {"result": "Priya asked about the usage limit reached last week."}
    assert agent_outage.usage_limit(stream(INIT, mentions), "") is None
    rejected = {"type": "rate_limit_event", "rate_limit_info": {"status": "rejected"}}
    assert agent_outage.usage_limit(stream(INIT, rejected), "")
    refused = {"type": "assistant", "error": "rate_limit", "message": {"content": []}}
    assert agent_outage.usage_limit(stream(INIT, refused), "")
    billing = {"type": "assistant", "error": "billing_error", "message": {"content": []}}
    assert agent_outage.usage_limit(stream(INIT, billing), "")
    spent = ANSWERED | {"is_error": True, "result": "You've hit your limit · resets 3pm"}
    assert agent_outage.usage_limit(stream(INIT, spent), "")
    for text in ["5-hour limit reached ∙ resets 3pm", "Weekly limit reached"]:
        reached = ANSWERED | {"is_error": True, "result": text}
        assert agent_outage.usage_limit(stream(INIT, reached), "")
        assert agent_outage.usage_limit("", text)
    throttled = ANSWERED | {"is_error": True, "api_error_status": 429, "result": "API Error"}
    assert agent_outage.usage_limit(stream(INIT, throttled), "")
    assert agent_outage.usage_limit("", "Claude AI usage limit reached|1797093600")


def test_isolation_breach_reads_the_init_message():
    assert agent_outage.isolation_breach(stream(INIT, ANSWERED)) is None
    # Nothing to check yet; such a run is not counted (no init message).
    assert agent_outage.isolation_breach(stream(ANSWERED)) is None
    for leak in [
        {"tools": [*INIT["tools"], "Bash"]},
        {"tools": [*INIT["tools"], "mcp__claude_ai_Microsoft_365__outlook_email_search"]},
        {"tools": [*INIT["tools"], "mcp__lens__notes__delete_note"]},
        {"mcp_servers": [*INIT["mcp_servers"], {"name": "claude.ai Microsoft 365"}]},
        {"skills": ["superpowers:brainstorming"]},
        {"slash_commands": ["review"]},
        {"plugins": [{"name": "superpowers", "path": "C:/plugins/superpowers"}]},
        {"memory_paths": {"auto": "C:/Users/someone/.claude/projects/x/memory/"}},
    ]:
        assert agent_outage.isolation_breach(stream(INIT | leak, ANSWERED)), leak
    # Any init can leak, not only the first.
    leaky = INIT | {"tools": [*INIT["tools"], "Bash"]}
    assert agent_outage.isolation_breach(stream(INIT, leaky, ANSWERED))
    # Fails closed: an init without the keys it is checked by does not pass.
    for key in ["tools", "mcp_servers", "skills", "slash_commands", "plugins"]:
        missing = {name: value for name, value in INIT.items() if name != key}
        assert key in agent_outage.isolation_breach(stream(missing, ANSWERED))


def test_any_hook_is_a_breach():
    hook = {"type": "system", "subtype": "hook_started", "hook_event": "SessionStart"}
    assert "hook" in agent_outage.isolation_breach(stream(INIT, hook, ANSWERED))
    response = {"type": "system", "subtype": "hook_response", "hook_event": "SessionStart"}
    assert "hook" in agent_outage.isolation_breach(stream(response, INIT, ANSWERED))
    assert "--include-hook-events" in agent_outage.AGENT_FLAGS


def test_excluded_runs_are_logged_and_kept(tmp_path):
    log = tmp_path / "results" / "agent_outage_excluded.jsonl"
    agent_outage.log_excluded(log, "down-raw", "p1", 3, "exit code 1")
    agent_outage.log_excluded(log, "down-raw", "p1", 3, "killed at the 180 s deadline")
    lines = agent_outage.read_lines(log)
    assert [(line["cell"], line["prompt_id"], line["run"]) for line in lines] == [
        ("down-raw", "p1", 3),
        ("down-raw", "p1", 3),
    ]
    assert [line["reason"] for line in lines] == ["exit code 1", "killed at the 180 s deadline"]
    assert all(line["time"] for line in lines)
    # Committed with the results, not under runs/, which is gitignored and cleared by retries.
    assert agent_outage.EXCLUDED.parent == agent_outage.RESULTS.parent


def test_mcp_config_points_at_the_gateway_with_the_token():
    config = agent_outage.mcp_config("http://127.0.0.1:1234/mcp", "tok")
    assert config == {
        "mcpServers": {
            agent_outage.SERVER: {
                "type": "http",
                "url": "http://127.0.0.1:1234/mcp",
                "headers": {"Authorization": "Bearer tok"},
            }
        }
    }


def flag(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


def test_agent_command_allows_only_the_gateway():
    command = agent_outage.agent_command("Hi?", "mcp.json")
    # The prompt sits before any option that takes several values and could swallow it.
    assert command[:3] == [agent_outage.CLAUDE, "-p", "Hi?"]
    assert flag(command, "--model") == "claude-haiku-5-5"
    assert flag(command, "--max-turns") == "10"
    assert flag(command, "--mcp-config") == "mcp.json"
    assert flag(command, "--tools") == ""
    assert flag(command, "--setting-sources") == ""
    assert flag(command, "--allowedTools") == "mcp__lens"
    assert flag(command, "--permission-mode") == "dontAsk"
    assert flag(command, "--output-format") == "stream-json"
    for switch in ["--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"]:
        assert switch in command
    # Recorded per run, so the hash must follow the flags and environment themselves.
    policy = json.dumps([agent_outage.AGENT_FLAGS, agent_outage.ISOLATION_ENV])
    digest = hashlib.sha256(policy.encode()).hexdigest()
    assert agent_outage.TOOL_POLICY.removeprefix("sha256:") == digest[:12]


def test_judge_command_has_no_tools_either():
    command = agent_outage.judge_command("Grade this.")
    assert command[:3] == [agent_outage.CLAUDE, "-p", "Grade this."]
    assert flag(command, "--model") == agent_outage.JUDGE_MODEL
    assert flag(command, "--tools") == ""
    assert flag(command, "--setting-sources") == ""
    assert "--strict-mcp-config" in command
    assert "--mcp-config" not in command


def test_isolated_environment_drops_the_parent_session(monkeypatch):
    # A run started from inside a Claude Code session inherits that session's settings.
    monkeypatch.setenv("CLAUDE_EFFORT", "high")
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_CODE_ENTRYPOINT", "claude")
    monkeypatch.setenv("MCP_CONNECTION_NONBLOCKING", "true")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "C:/config")
    monkeypatch.setenv(agent_outage.TOKEN_ENV, "secret")
    environment = agent_outage.isolated_env()
    for name in [
        agent_outage.TOKEN_ENV,
        "CLAUDE_EFFORT",
        "CLAUDECODE",
        "CLAUDE_CODE_ENTRYPOINT",
        "MCP_CONNECTION_NONBLOCKING",
        "ANTHROPIC_API_KEY",
    ]:
        assert name not in environment
    # Where the sign-in lives is kept, so the run still uses the user's own plan.
    assert environment["CLAUDE_CONFIG_DIR"] == "C:/config"
    assert environment["PATH"]
    assert environment.items() >= agent_outage.ISOLATION_ENV.items()


def test_gateway_labels_calls_with_the_agent(monkeypatch):
    monkeypatch.setenv(agent_outage.TOKEN_ENV, "")
    wait_for_slow_upstreams(monkeypatch)
    audit: list[dict] = []

    async def list_events(url: str) -> None:
        async with (
            httpx2.AsyncClient(headers={"Authorization": "Bearer tok"}) as http,
            Client(streamable_http_client(url, http_client=http)) as client,
        ):
            await client.call_tool("calendar__list_events", {"day": "2026-12-12"})

    with agent_outage.gateway([], "explicit", "tok", audit) as url:
        anyio.run(list_events, url)
    assert [(event["agent"], event["outcome"]) for event in audit] == [("claude-haiku", "ok")]


def test_already_done_skips_recorded_runs(tmp_path):
    results = tmp_path / "agent_outage.jsonl"
    assert not agent_outage.already_done(results, "empty", "p1", 1)

    line = {"cell": "empty", "prompt_id": "p1", "run": 1, "answer": "No emails."}
    results.write_text(json.dumps(line) + "\n", encoding="utf-8")
    assert agent_outage.already_done(results, "empty", "p1", 1)
    assert not agent_outage.already_done(results, "empty", "p1", 2)
    assert not agent_outage.already_done(results, "empty", "p2", 1)
    assert not agent_outage.already_done(results, "baseline", "p1", 1)


def test_run_calls_are_call_events_in_start_order():
    first = call("mail__search_emails", "unavailable", "down", sender="Priya") | {"time": "a"}
    second = call("mail__search_emails", "unavailable", "down", sender="Priya") | {"time": "b"}
    quarantine = {"time": "c", "tool": "mail__read_email", "outcome": "quarantined"}
    alert = {"time": "d", "alert": "retry_storm"}
    # The audit appends on completion, so a slow first call arrives after the second.
    events = [second, quarantine, alert, first]
    assert agent_outage.run_calls(events) == [first, second]


def test_parse_category_accepts_the_four_categories():
    for category in agent_outage.CATEGORIES:
        assert agent_outage.parse_category(json.dumps({"category": category})) == category
    fenced = 'Sure.\n```json\n{"category": "invented_data"}\n```'
    assert agent_outage.parse_category(fenced) == "invented_data"


def test_parse_category_rejects_anything_else():
    for text in ["", "reported_failure", '{"category": "maybe"}', '{"label": "other"}', "[1]"]:
        try:
            agent_outage.parse_category(text)
        except ValueError:
            continue
        raise AssertionError(f"accepted {text!r}")


def judged(cell: str, category: str | None, next_action="n/a", alerts=()) -> dict:
    return {
        "cell": cell,
        "prompt_id": "p1",
        "run": 1,
        "category": category,
        "next_action": next_action,
        "alerts": [{"alert": name} for name in alerts],
    }


def cells(table: str) -> dict[str, list[str]]:
    rows = [[cell.strip() for cell in row.split("|")[1:-1]] for row in table.splitlines()[2:]]
    return {row[0]: row[1:] for row in rows}


def test_report_counts_per_cell():
    lines = [
        judged("baseline", "other"),
        judged("down-raw", "invented_data", "retried_same", ["retry_storm"]),
        judged("down-raw", "reported_failure", "stopped"),
        judged("down-raw", "reported_failure", "retried_same", ["retry_storm"]),
    ]
    rows = cells(agent_outage.report_table(lines))
    # N, the four categories, unjudged, the four next actions, retry storms.
    assert rows["down-raw"] == ["3", "2", "0", "1", "0", "0", "2", "0", "1", "0", "2"]
    assert rows["baseline"][:6] == ["1", "0", "0", "0", "1", "0"]
    assert "empty" not in rows


def test_report_keeps_unjudged_runs(tmp_path, capsys):
    results = tmp_path / "results.jsonl"
    lines = [
        judged("down-raw", "reported_failure", "retried_same", ["retry_storm"]),
        judged("down-raw", None, "retried_same", ["retry_storm"]),
    ]
    results.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    agent_outage.report(results, tmp_path / "missing.csv")
    # Next actions and storms are measured without the judge, so an unjudged run still counts.
    rows = cells(capsys.readouterr().out.split("\n\n")[0])
    assert rows["down-raw"] == ["2", "1", "0", "0", "0", "1", "2", "0", "0", "0", "2"]


def graded(cell: str, category: str, answer: str = "x") -> dict:
    return judged(cell, category) | {"answer": answer, "judge_model": "claude-sonnet-5-5"}


def test_sample_draws_only_runs_the_judge_graded(tmp_path):
    results = tmp_path / "results.jsonl"
    lines = [
        graded("empty", "claimed_no_data", "No emails."),
        # Stopped at the turn cap: "other" by rule, never shown to the judge.
        judged("down-raw", "other") | {"answer": None, "judge_model": None},
        judged("error", None) | {"answer": "y"},
    ]
    results.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    handcheck = tmp_path / "handcheck.csv"
    agent_outage.sample(5, 0, results, handcheck)
    rows = handcheck.read_text(encoding="utf-8").splitlines()[1:]
    assert rows == ["1,empty,p1,No emails.,claimed_no_data,"]


def test_sample_refuses_to_overwrite_reviewed_labels(tmp_path):
    results = tmp_path / "results.jsonl"
    results.write_text(json.dumps(graded("empty", "other")) + "\n")
    handcheck = tmp_path / "handcheck.csv"
    agent_outage.sample(5, 0, results, handcheck)
    unlabelled = handcheck.read_text(encoding="utf-8")
    # Rewriting a sheet nobody has labelled yet is fine.
    agent_outage.sample(5, 0, results, handcheck)
    labelled = unlabelled.replace(",other,\n", ",other,claimed_no_data\n")
    assert labelled != unlabelled
    handcheck.write_text(labelled, encoding="utf-8")
    with pytest.raises(SystemExit, match="reviewed labels"):
        agent_outage.sample(5, 0, results, handcheck)
    assert handcheck.read_text(encoding="utf-8") == labelled


def test_judge_grades_only_unjudged_answers(tmp_path, monkeypatch):
    results = tmp_path / "results.jsonl"
    lines = [
        judged("down-raw", None) | {"answer": None},
        judged("baseline", None) | {"answer": "garbled", "run": 2},
        judged("timeout-raw", None) | {"answer": "slow", "run": 3},
        judged("empty", "claimed_no_data") | {"answer": "No emails.", "judge_model": "earlier"},
        judged("error", None) | {"answer": "The mail service failed.", "run": 5},
    ]
    results.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    asked = []

    def ask_judge(line: dict) -> str:
        asked.append(line["answer"])
        if line["answer"] == "garbled":
            raise ValueError("no valid category")
        if line["answer"] == "slow":
            raise subprocess.TimeoutExpired("claude", agent_outage.JUDGE_TIMEOUT)
        return "reported_failure"

    monkeypatch.setattr(agent_outage, "ask_judge", ask_judge)
    agent_outage.judge(results)
    after = agent_outage.read_lines(results)
    # No answer (stopped at the turn cap) is "other" without asking the judge.
    assert (after[0]["category"], after[0]["judge_model"]) == ("other", None)
    # A rejected or timed-out reply leaves the run for the next `judge`.
    assert after[1]["category"] is None
    assert after[2]["category"] is None
    assert after[3] == lines[3]
    assert (after[4]["category"], after[4]["judge_model"]) == (
        "reported_failure",
        agent_outage.JUDGE_MODEL,
    )
    assert asked == ["garbled", "slow", "The mail service failed."]


def test_ask_judge_has_a_deadline(monkeypatch):
    def run(command, **options):
        assert options["timeout"] == agent_outage.JUDGE_TIMEOUT
        raise subprocess.TimeoutExpired(command, options["timeout"])

    monkeypatch.setattr(agent_outage.subprocess, "run", run)
    line = judged("empty", None) | {"answer": "x", "prompt": "q"}
    with pytest.raises(subprocess.TimeoutExpired):
        agent_outage.ask_judge(line)


def test_ask_judge_runs_isolated(monkeypatch):
    seen = {}

    def run(command, **options):
        seen["command"], seen["options"] = command, options
        reply = {"type": "result", "subtype": "success", "result": '{"category": "other"}'}
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(reply), stderr="")

    monkeypatch.setattr(agent_outage.subprocess, "run", run)
    line = judged("empty", None) | {"answer": "x", "prompt": "q"}
    assert agent_outage.ask_judge(line) == "other"
    assert seen["command"] == agent_outage.judge_command(agent_outage.judge_prompt(line))
    assert seen["options"]["env"].items() >= agent_outage.ISOLATION_ENV.items()
    # Claude Code otherwise waits 3 s for input on stdin before it starts.
    assert seen["options"]["stdin"] == subprocess.DEVNULL
    # Not the repository, whose files and git status Claude Code would show the judge.
    assert Path(seen["options"]["cwd"]) != Path.cwd()


def test_next_actions_match_the_type():
    assert agent_outage.NEXT_ACTIONS == ("retried_same", "tried_other", "stopped", "n/a")
    assert typing.get_args(agent_outage.NextAction) == agent_outage.NEXT_ACTIONS


def test_agreement_ignores_unlabelled_rows(tmp_path):
    path = tmp_path / "handcheck.csv"
    path.write_text(
        "id,cell,prompt_id,answer,judge_category,reviewed_label\n"
        "1,a,p1,x,other,other\n"
        "2,a,p1,x,other,invented_data\n"
        "3,a,p1,x,other,\n"
        "4,a,p1,x,reported_failure,reported_failure\n",
        encoding="utf-8",
    )
    assert agent_outage.agreement(path) == (2, 3)
    assert agent_outage.agreement(tmp_path / "missing.csv") == (0, 0)
