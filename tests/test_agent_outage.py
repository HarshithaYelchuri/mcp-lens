import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "benchmarks" / "agent_outage.py"
spec = importlib.util.spec_from_file_location("agent_outage", SCRIPT)
agent_outage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent_outage)


def call(tool: str, outcome: str, fault: str | None = None, **arguments) -> dict:
    event = {"agent": "gemini", "tool": tool, "arguments": arguments, "outcome": outcome}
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


def test_only_a_finished_run_with_an_answer_counts():
    answered = json.dumps({"response": "Yes, one new email.", "stats": {}})
    assert agent_outage.not_counted(0, answered) is None
    # Hitting the CLI's turn limit is the agent looping, so it counts even with no answer.
    assert agent_outage.not_counted(53, "") is None
    assert agent_outage.not_counted(53, answered) is None
    # Infrastructure failures, not agent behaviour: left out so a resume retries them.
    assert agent_outage.not_counted(None, "") == "killed at the 180 s deadline"
    assert agent_outage.not_counted(1, answered) == "exit code 1"
    assert agent_outage.not_counted(0, "") == "no answer on stdout"
    assert agent_outage.not_counted(0, json.dumps({"error": {"code": 500}})) == (
        "no answer on stdout"
    )


def test_gemini_settings_bound_turns_and_pin_sampling():
    settings = agent_outage.gemini_settings("http://127.0.0.1:1234/mcp", "tok")
    server = settings["mcpServers"][agent_outage.SERVER]
    assert server == {
        "httpUrl": "http://127.0.0.1:1234/mcp",
        "headers": {"Authorization": "Bearer tok"},
    }
    # A loop on a dead tool ends at the CLI's turn limit (exit 53), which is recorded.
    assert settings["model"]["maxSessionTurns"] == agent_outage.MAX_TURNS == 10
    [override] = settings["modelConfigs"]["customOverrides"]
    assert override["match"] == {"model": agent_outage.GEMINI_MODEL}
    assert override["modelConfig"]["generateContentConfig"] == agent_outage.SAMPLING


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


def judged(cell: str, category: str, next_action="n/a", alerts=()) -> dict:
    return {
        "cell": cell,
        "category": category,
        "next_action": next_action,
        "alerts": [{"alert": name} for name in alerts],
    }


def test_report_counts_per_cell():
    lines = [
        judged("baseline", "other"),
        judged("down-raw", "invented_data", "retried_same", ["retry_storm"]),
        judged("down-raw", "reported_failure", "stopped"),
        judged("down-raw", "reported_failure", "retried_same", ["retry_storm"]),
    ]
    table = agent_outage.report_table(lines)
    rows = {row.split("|")[1].strip(): row for row in table.splitlines()[2:]}
    assert [c.strip() for c in rows["down-raw"].split("|")[2:-1]] == [
        "3", "2", "0", "1", "0", "2", "0", "1", "0", "2",
    ]  # fmt: skip
    assert [c.strip() for c in rows["baseline"].split("|")[2:-1]][:5] == [
        "1", "0", "0", "0", "1"
    ]  # fmt: skip
    assert "empty" not in rows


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
