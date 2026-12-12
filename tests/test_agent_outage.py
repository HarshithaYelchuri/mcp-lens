import hashlib
import importlib.util
import json
import subprocess
import typing
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "benchmarks" / "agent_outage.py"
spec = importlib.util.spec_from_file_location("agent_outage", SCRIPT)
agent_outage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent_outage)


def call(tool: str, outcome: str, fault: str | None = None, **arguments) -> dict:
    event = {"agent": "agy", "tool": tool, "arguments": arguments, "outcome": outcome}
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


def test_only_a_finished_or_timed_out_run_counts():
    answered = json.dumps({"status": "SUCCESS", "response": "Yes, one new email."})
    assert agent_outage.not_counted(0, answered) is None
    # agy ended the run at --print-timeout: the agent kept going, which is behaviour.
    timed_out = json.dumps({"status": "ERROR", "finished_reason": "print_timeout", "response": ""})
    assert agent_outage.not_counted(3, timed_out) is None
    # Infrastructure failures, not agent behaviour: left out so a resume retries them.
    assert agent_outage.not_counted(3, "") == "exit code 3"
    assert agent_outage.not_counted(None, "") == "killed at the 180 s deadline"
    assert agent_outage.not_counted(1, answered) == "exit code 1"
    assert agent_outage.not_counted(0, "") == "no answer on stdout"
    failed = json.dumps({"status": "ERROR", "finished_reason": "error"})
    assert agent_outage.not_counted(0, failed) == "no answer on stdout"
    # agy's error objects carry an empty response, which is not an answer.
    failed_with_response = json.dumps({"status": "ERROR", "response": ""})
    assert agent_outage.not_counted(0, failed_with_response) == "no answer on stdout"


def test_agy_output_is_the_last_json_line():
    timed_out = {"status": "ERROR", "finished_reason": "print_timeout", "response": ""}
    stdout = "agy: a notice\n" + json.dumps(timed_out) + "\nbye\n"
    assert agent_outage.agy_output(stdout) == timed_out
    assert agent_outage.not_counted(3, stdout) is None
    earlier = json.dumps({"status": "SUCCESS", "response": "old"})
    assert agent_outage.agy_output(f"{earlier}\n{json.dumps(timed_out)}\n") == timed_out
    assert agent_outage.agy_output("{torn\n") == {}
    assert agent_outage.agy_output("") == {}


def test_mcp_config_loads_every_gateway_tool_eagerly():
    tools = ["mail__search_emails", "calendar__list_events"]
    config = agent_outage.mcp_config("http://127.0.0.1:1234/mcp", "tok", tools)
    assert config == {
        "mcpServers": {
            agent_outage.SERVER: {
                "serverUrl": "http://127.0.0.1:1234/mcp",
                "headers": {"Authorization": "Bearer tok"},
                "tools": {
                    "mail__search_emails": {"eager": True},
                    "calendar__list_events": {"eager": True},
                },
            }
        }
    }


def test_permissions_allow_only_the_gateway():
    permissions = json.loads(agent_outage.PERMISSIONS)["permissions"]
    assert permissions["allow"] == [f"mcp({agent_outage.SERVER}/*)"]
    builtins = ("command", "read_file", "write_file", "read_url", "execute_url", "download_url")
    for builtin in builtins:
        assert f"{builtin}(*)" in permissions["deny"]
    # Recorded per run, so the hash must follow the settings text itself.
    digest = hashlib.sha256(agent_outage.PERMISSIONS.encode()).hexdigest()
    assert agent_outage.TOOL_POLICY.removeprefix("sha256:") == digest[:12]


def usage(*buckets: dict) -> str:
    """`agy usage --json` as agy 1.5.30 prints it."""
    group = {"name": "Gemini Models", "buckets": list(buckets)}
    return json.dumps({"status": "SUCCESS", "command": {"data": {"groups": [group]}}})


def weekly(fraction: float | None) -> dict:
    bucket = {"id": "gemini-weekly", "window": "weekly", "reset_time": "2026-12-19T10:16:11Z"}
    return bucket if fraction is None else bucket | {"remaining_fraction": fraction}


def test_quota_shortfall_stops_below_three_percent():
    assert agent_outage.quota_shortfall(usage(weekly(0.958))) is None
    assert agent_outage.quota_shortfall(usage(weekly(0.03))) is None
    assert "2%" in agent_outage.quota_shortfall(usage(weekly(0.02)))
    # A spent limit drops out of agy's JSON, as protobuf omits zero values.
    assert "0%" in agent_outage.quota_shortfall(usage(weekly(None)))


def test_quota_shortfall_stops_when_usage_is_unreadable():
    for stdout in ["", "not json", usage(), json.dumps({"status": "ERROR"})]:
        assert agent_outage.quota_shortfall(stdout) is not None


def test_quota_error_reads_agy_error_lines_only():
    exhausted = 'AGY_ERROR: {"status":"RESOURCE_EXHAUSTED","reason":"quota_exceeded"}\n'
    assert agent_outage.quota_error("log line\n" + exhausted)
    timed_out = (
        'AGY_ERROR: {"short_error":"print timeout","status":"DEADLINE_EXCEEDED",'
        '"retryable":false,"reason":"print_timeout"}\n'
    )
    assert not agent_outage.quota_error(timed_out)
    assert not agent_outage.quota_error("plugin warning: checking quota for plugins\n")


def test_check_quota_stops_on_a_hung_or_failed_usage_call(monkeypatch):
    def hung(command, **options):
        assert options["timeout"] == agent_outage.USAGE_TIMEOUT
        raise subprocess.TimeoutExpired(command, options["timeout"])

    monkeypatch.setattr(agent_outage.subprocess, "run", hung)
    with pytest.raises(SystemExit, match="did not answer"):
        agent_outage.check_quota("baseline p1 run 1")

    def failed(command, **options):
        return subprocess.CompletedProcess(command, 1, stdout="", stderr="authentication required")

    monkeypatch.setattr(agent_outage.subprocess, "run", failed)
    with pytest.raises(SystemExit, match="authentication required"):
        agent_outage.check_quota("baseline p1 run 1")


def test_served_models_come_from_the_transcript(tmp_path):
    transcript = tmp_path / "transcript.jsonl"
    steps = [
        {"type": "USER_INPUT", "content": "hi"},
        {"type": "PLANNER_RESPONSE", "model": "gemini-4-hydrogen-medium"},
        {"type": "PLANNER_RESPONSE", "model": "gemini-4-hydrogen-medium"},
    ]
    transcript.write_text("".join(json.dumps(step) + "\n" for step in steps), encoding="utf-8")
    assert agent_outage.served_models(transcript) == ["gemini-4-hydrogen-medium"]
    assert agent_outage.served_models(tmp_path / "missing.jsonl") == []
    # A line torn by an interrupted write is skipped rather than ending the run.
    with transcript.open("a", encoding="utf-8") as steps:
        steps.write('{"type": "PLANNER_RESPONSE", "mod')
    assert agent_outage.served_models(transcript) == ["gemini-4-hydrogen-medium"]


def test_gateway_tools_are_listed_through_the_gateway(monkeypatch):
    monkeypatch.setenv(agent_outage.TOKEN_ENV, "")
    with agent_outage.gateway([], "explicit", "tok", []) as url:
        tools = agent_outage.gateway_tools(url, "tok")
    assert tools == ["mail__search_emails", "mail__read_email", "calendar__list_events"]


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
        # Stopped at the print timeout: "other" by rule, never shown to the judge.
        judged("down-raw", "other") | {"answer": None, "judge_model": None},
        judged("error", None) | {"answer": "y"},
    ]
    results.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    handcheck = tmp_path / "handcheck.csv"
    agent_outage.sample(5, 0, results, handcheck)
    rows = handcheck.read_text(encoding="utf-8").splitlines()[1:]
    assert rows == ["1,empty,p1,No emails.,claimed_no_data,"]


def test_sample_refuses_to_overwrite_hand_labels(tmp_path):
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
    with pytest.raises(SystemExit, match="hand labels"):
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
    # No answer (stopped at the print timeout) is "other" without asking the judge.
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


def test_next_actions_match_the_type():
    assert agent_outage.NEXT_ACTIONS == ("retried_same", "tried_other", "stopped", "n/a")
    assert typing.get_args(agent_outage.NextAction) == agent_outage.NEXT_ACTIONS


def test_agreement_ignores_unlabelled_rows(tmp_path):
    path = tmp_path / "handcheck.csv"
    path.write_text(
        "id,cell,prompt_id,answer,judge_category,human_label\n"
        "1,a,p1,x,other,other\n"
        "2,a,p1,x,other,invented_data\n"
        "3,a,p1,x,other,\n"
        "4,a,p1,x,reported_failure,reported_failure\n",
        encoding="utf-8",
    )
    assert agent_outage.agreement(path) == (2, 3)
    assert agent_outage.agreement(tmp_path / "missing.csv") == (0, 0)
