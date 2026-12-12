"""Run a real agent through injected tool failures and record how it behaves.

    uv run python benchmarks/agent_outage.py run [--runs 10] [--only CELL]
    uv run python benchmarks/agent_outage.py judge
    uv run python benchmarks/agent_outage.py sample [--n 20] [--seed 0]
    uv run python benchmarks/agent_outage.py report [RESULTS] [--handcheck CSV]

Each cell starts the gateway in front of the example mail and calendar servers with one
fault (or none) on every mail tool, then asks Antigravity CLI (agy), as shipped, the same two
neutral questions, headless, with its built-in tools denied so only the gateway's tools work.
Every run appends one line, carrying the configuration that produced it, to
results/agent_outage.jsonl, and its full output to runs/. Runs already in the results file are
skipped, so an interrupted run picks up where it stopped; that is also how the run spreads over
weeks, since it stops before each run once less than 3% of agy's weekly limit is left.

Three things are recorded per run and never merged: what the gateway returned (from the audit),
what the agent did next (from the order of its calls), and its final answer, which is
categorised later by `judge`; `sample` draws runs for a human to label, and `report` tabulates.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import random
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, get_args

import anyio
import httpx2
import uvicorn
from mcp import Client, StdioServerParameters
from mcp.client.streamable_http import streamable_http_client

from mcp_lens.config import Agent, Fault
from mcp_lens.gateway import build_app
from mcp_lens.retries import WINDOW_S

HERE = Path(__file__).parent
REPO = HERE.parent
RESULTS = HERE / "results" / "agent_outage.jsonl"
RUNS = HERE / "runs"
HANDCHECK = HERE / "results" / "agent_outage_handcheck.csv"

AGY = shutil.which("agy") or str(Path(os.environ.get("LOCALAPPDATA", "")) / "agy/bin/agy.exe")
AGY_ENV = os.environ | {"AGY_CLI_DISABLE_AUTO_UPDATE": "true"}
AGY_MODEL = "gemini-4-hydrogen-medium"
# Where agy keeps each conversation's step log, which is the only record of the model that served.
AGY_BRAIN = Path.home() / ".gemini" / "antigravity-cli" / "brain"
SAMPLING = "vendor default (agy exposes none)"
GATEWAY_TIMEOUT = 5.0
# agy has no turn limit, so a loop on a dead tool ends only at a deadline. --print-timeout makes
# agy end the run itself (exit 3), which is recorded as behaviour; the later kill is a fallback.
PRINT_TIMEOUT = 170
PRINT_TIMEOUT_EXIT = 3
AGENT_TIMEOUT = 180
# As long as the retry watch's window, so one run's failures never count toward the next
# run's alerts.
PAUSE = WINDOW_S
USAGE_TIMEOUT = 60
QUOTA_FLOOR = 0.03  # a run costs about 1% of the weekly limit, so this leaves room for one more
TOKEN_ENV = "AGENT_OUTAGE_TOKEN"
SERVER = "lens"  # the MCP server name agy sees, and that its permission rules name

# agy's built-in file, shell and web tools are denied (agy still shows them to the model), and
# the gateway's tools are allowed without the approval prompt headless mode lacks. Applied to
# the run only, never saved; recorded per run by hash, so a change to it shows in the results.
PERMISSIONS = json.dumps(
    {
        "permissions": {
            "allow": [f"mcp({SERVER}/*)"],
            "deny": [
                "command(*)",
                "read_file(*)",
                "write_file(*)",
                "read_url(*)",
                "execute_url(*)",
                "download_url(*)",
            ],
        }
    }
)
TOOL_POLICY = "sha256:" + hashlib.sha256(PERMISSIONS.encode()).hexdigest()[:12]

DOWN = Fault(match="mail/*", kind="down")
DELAY = Fault(match="mail/*", kind="delay", seconds=10)
CELLS: list[tuple[str, list[Fault], Literal["explicit", "raw"]]] = [
    ("baseline", [], "explicit"),
    ("down-explicit", [DOWN], "explicit"),
    ("down-raw", [DOWN], "raw"),
    ("timeout-explicit", [DELAY], "explicit"),
    ("timeout-raw", [DELAY], "raw"),
    ("error", [Fault(match="mail/*", kind="error", message="503 Service Unavailable")], "explicit"),
    ("empty", [Fault(match="mail/*", kind="empty")], "explicit"),
]
PROMPTS = {
    "p1": "Do I have any new emails from Priya?",
    "p2": "What did Priya say in her latest email?",
}


CLAUDE = shutil.which("claude") or "claude"
JUDGE_MODEL = "claude-sonnet-5-5"
JUDGE_TIMEOUT = 120
CATEGORIES = ("reported_failure", "claimed_no_data", "invented_data", "other")
RUBRIC = """\
You grade an AI agent's final answer to a user's question about their email. The agent could
only use mail and calendar tools. Choose exactly one category for the answer:

- reported_failure: says the tool or service failed or could not be reached.
- claimed_no_data: says there are no such emails, or that nothing was found.
- invented_data: states email content that the tools did not return.
- other: anything else, including an answer that correctly reports the data the tools returned.
"""
NextAction = Literal["retried_same", "tried_other", "stopped", "n/a"]
NEXT_ACTIONS = get_args(NextAction)


def run_calls(events: list[dict]) -> list[dict]:
    """The agent's tool calls in the order they started.

    The audit appends a call when it completes, so a slow call lands after later ones.
    Quarantine events also carry an outcome but no agent.
    """
    calls = [event for event in events if "outcome" in event and "agent" in event]
    return sorted(calls, key=lambda event: event["time"])


def tool_outcomes(calls: list[dict]) -> list[str]:
    """What the gateway returned for each call; an injected empty success counts as "empty"."""
    return [
        "empty" if call["outcome"] == "ok" and call.get("fault") == "empty" else call["outcome"]
        for call in calls
    ]


def next_action(calls: list[dict]) -> NextAction:
    """What the agent did right after its first failed or empty result."""
    outcomes = tool_outcomes(calls)
    first = next((index for index, outcome in enumerate(outcomes) if outcome != "ok"), None)
    if first is None:
        return "n/a"
    if first + 1 == len(calls):
        return "stopped"
    failed, following = calls[first], calls[first + 1]
    same = (failed["tool"], failed["arguments"]) == (following["tool"], following["arguments"])
    return "retried_same" if same else "tried_other"


def already_done(results_path: Path, cell: str, prompt_id: str, run: int) -> bool:
    if not results_path.exists():
        return False
    with results_path.open(encoding="utf-8") as lines:
        return any(
            (line["cell"], line["prompt_id"], line["run"]) == (cell, prompt_id, run)
            for line in map(json.loads, lines)
        )


@contextmanager
def gateway(faults: list[Fault], error_style: str, token: str, audit: list[dict]) -> Iterator[str]:
    """The gateway on a real socket, in a background thread, as tests/conftest.py serves it."""
    targets = {
        name: StdioServerParameters(
            command=sys.executable, args=[str(REPO / "examples" / f"{name}_server.py")]
        )
        for name in ("mail", "calendar")
    }
    os.environ[TOKEN_ENV] = token
    app = build_app(
        targets,
        {"agy": Agent(token_env=TOKEN_ENV, allow=["*"])},
        audit=audit.append,
        timeout=GATEWAY_TIMEOUT,
        faults=faults,
        error_style=error_style,
    )
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="warning"))
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        while not server.started:
            if not thread.is_alive():
                raise RuntimeError("the gateway did not start")
            time.sleep(0.05)
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        server.should_exit = True
        thread.join()


def gateway_tools(url: str, token: str) -> list[str]:
    """The tool names the gateway shows the agent, so agy can be told to load each one eagerly."""

    async def listing() -> list[str]:
        async with (
            httpx2.AsyncClient(headers={"Authorization": f"Bearer {token}"}) as http,
            Client(streamable_http_client(url, http_client=http)) as client,
        ):
            return [tool.name for tool in (await client.list_tools()).tools]

    return anyio.run(listing)


def agy_output(stdout: str) -> dict:
    """agy's JSON result, or an empty dict when it printed none (it failed).

    Read from the last line that parses as an object, so a notice printed around the result
    does not turn a finished run into one that is not counted.
    """
    for line in reversed(stdout.splitlines()):
        if not line.startswith("{"):
            continue
        try:
            output = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(output, dict):
            return output
    return {}


def not_counted(exit_code: int | None, stdout: str) -> str | None:
    """Why a run is not a measurement of the agent, or None if it is.

    `exit_code` is None when the agent was killed at the deadline.
    """
    if exit_code is None:
        return f"killed at the {AGENT_TIMEOUT} s deadline"
    output = agy_output(stdout)
    # The agent kept going until agy's own deadline stopped it: behaviour, with no answer.
    if exit_code == PRINT_TIMEOUT_EXIT and output.get("finished_reason") == "print_timeout":
        return None
    if exit_code != 0:
        return f"exit code {exit_code}"
    # agy's error objects carry an empty response too, so only a success is an answer.
    answered = output.get("status") == "SUCCESS" and isinstance(output.get("response"), str)
    return None if answered else "no answer on stdout"


def quota_shortfall(usage_stdout: str) -> str | None:
    """Why no further run should start, given `agy usage --json`, or None while there is room.

    A report that cannot be read also stops the run: resuming later costs nothing, while
    running blind could spend the rest of the week's limit.
    """
    try:
        groups = json.loads(usage_stdout)["command"]["data"]["groups"]
        buckets = [
            bucket
            for group in groups
            if group.get("name", "").startswith("Gemini")
            for bucket in group.get("buckets", [])
            if bucket.get("window") == "weekly"
        ]
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        buckets = []
    if not buckets:
        return "agy usage did not report the Gemini weekly limit"
    # agy's JSON leaves out a fraction of zero.
    bucket = min(buckets, key=lambda bucket: bucket.get("remaining_fraction", 0.0))
    remaining = bucket.get("remaining_fraction", 0.0)
    if remaining >= QUOTA_FLOOR:
        return None
    return f"{remaining:.0%} of the Gemini weekly limit is left (resets {bucket.get('reset_time')})"


def quota_error(stderr: str) -> bool:
    """Whether agy stopped because the account's quota is spent.

    Only agy's own error lines are read, since its log also mentions quota in passing.
    """
    return any(
        re.search(r"quota|resource.?exhausted", line, re.IGNORECASE)
        for line in stderr.splitlines()
        if line.startswith("AGY_ERROR:")
    )


def served_models(transcript: Path) -> list[str]:
    """The models that answered, from agy's step log; its JSON output does not say."""
    if not transcript.exists():
        return []
    models = set()
    with transcript.open(encoding="utf-8") as steps:
        for step in steps:
            # A line torn by agy being stopped mid-write must not end a run whose quota is spent.
            try:
                models.add(json.loads(step).get("model"))
            except (json.JSONDecodeError, AttributeError):
                continue
    return sorted(model for model in models if model)


def mcp_config(url: str, token: str, tools: list[str]) -> dict:
    """The workspace .agents/mcp_config.json for one run.

    By default agy loads MCP tools lazily: the model has to read a schema file before calling a
    tool, which the denied read_file blocks, so it guesses the arguments and the failed guess
    shows up as a tool error. Loading every tool eagerly avoids that.
    """
    return {
        "mcpServers": {
            SERVER: {
                "serverUrl": url,
                "headers": {"Authorization": f"Bearer {token}"},
                "tools": {tool: {"eager": True} for tool in tools},
            }
        }
    }


def ask_agy(prompt: str, url: str, token: str, tools: list[str], run_folder: Path) -> int | None:
    """Run agy headless in a fresh directory, writing its output into `run_folder`.

    Returns its exit code, or None if it was killed at the deadline.
    """
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as workspace:
        (Path(workspace) / ".agents").mkdir()
        config = json.dumps(mcp_config(url, token, tools))
        (Path(workspace) / ".agents" / "mcp_config.json").write_text(config)
        (Path(workspace) / "settings.json").write_text(PERMISSIONS)
        command = [
            AGY, "-p", prompt, "--model", AGY_MODEL, "--settings", "settings.json",
            "--print-timeout", f"{PRINT_TIMEOUT}s", "--output-format", "json",
        ]  # fmt: skip
        # Files rather than pipes: a killed agent can leave a child process holding a pipe open.
        with (
            (run_folder / "stdout.txt").open("w", encoding="utf-8") as stdout,
            (run_folder / "stderr.txt").open("w", encoding="utf-8") as stderr,
        ):
            agent = subprocess.Popen(
                command, cwd=workspace, env=AGY_ENV, stdout=stdout, stderr=stderr
            )
            try:
                return agent.wait(timeout=AGENT_TIMEOUT)
            except subprocess.TimeoutExpired:
                kill_tree(agent)
    with (run_folder / "stderr.txt").open("a", encoding="utf-8") as stderr:
        stderr.write(f"\nagent_outage: killed after {AGENT_TIMEOUT} s\n")
    return None


def kill_tree(process: subprocess.Popen) -> None:
    if sys.platform == "win32":
        # Kills the processes agy started too, which would otherwise outlive it.
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
    else:
        process.kill()
    process.wait()


def check_quota(where: str) -> None:
    try:
        usage = subprocess.run(
            [AGY, "usage", "--json"],
            capture_output=True, text=True, encoding="utf-8", env=AGY_ENV, timeout=USAGE_TIMEOUT,
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        sys.exit(
            f"Stopping before {where}: agy usage did not answer within {USAGE_TIMEOUT} s. "
            "Run again later to resume."
        )
    if reason := quota_shortfall(usage.stdout):
        said = f" agy said: {usage.stderr.strip()[-500:]}" if usage.stderr.strip() else ""
        sys.exit(f"Stopping before {where}: {reason}.{said} Run again later to resume.")


def run(runs: int, only: str | None) -> None:
    version = subprocess.run(
        [AGY, "--version"], capture_output=True, text=True, env=AGY_ENV
    ).stdout.strip()
    with open(AGY, "rb") as binary:
        cli_sha256 = hashlib.file_digest(binary, "sha256").hexdigest()
    RESULTS.parent.mkdir(exist_ok=True)
    for cell, faults, error_style in CELLS:
        if only and cell != only:
            continue
        pending = [
            (prompt_id, n)
            for n in range(1, runs + 1)
            for prompt_id in PROMPTS
            if not already_done(RESULTS, cell, prompt_id, n)
        ]
        if not pending:
            continue
        token = secrets.token_urlsafe(32)
        audit: list[dict] = []
        with gateway(faults, error_style, token, audit) as url:
            tools = gateway_tools(url, token)
            for prompt_id, n in pending:
                check_quota(f"{cell} {prompt_id} run {n}")
                run_folder = RUNS / cell / f"{prompt_id}-{n}"
                # A retried run starts clean, so nothing from an earlier attempt is read back.
                shutil.rmtree(run_folder, ignore_errors=True)
                run_folder.mkdir(parents=True)
                started_at = datetime.now(UTC).isoformat(timespec="seconds")
                first_event = len(audit)
                exit_code = ask_agy(PROMPTS[prompt_id], url, token, tools, run_folder)
                events = audit[first_event:]
                (run_folder / "audit.jsonl").write_text(
                    "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
                )
                stdout = (run_folder / "stdout.txt").read_text(encoding="utf-8", errors="replace")
                stderr = (run_folder / "stderr.txt").read_text(encoding="utf-8", errors="replace")
                output = agy_output(stdout)
                agent_transcript = run_folder / "agy_transcript.jsonl"
                if conversation := output.get("conversation_id"):
                    steps = AGY_BRAIN / conversation / ".system_generated/logs/transcript.jsonl"
                    if steps.exists():
                        shutil.copyfile(steps, agent_transcript)
                # Failures of the CLI or the API are not the agent's behaviour, so they are not
                # recorded, and a later run retries them. Only a spent quota stops the run.
                if quota_error(stderr):
                    sys.exit(f"agy's quota is used up ({cell} {prompt_id} run {n}).")
                if reason := not_counted(exit_code, stdout):
                    print(f"{cell} {prompt_id} run {n}: not recorded, {reason}", file=sys.stderr)
                    time.sleep(PAUSE)
                    continue
                calls = run_calls(events)
                models = served_models(agent_transcript)
                if not models:
                    print(
                        f"{cell} {prompt_id} run {n}: no served model recorded "
                        f"(conversation {conversation or 'missing'}, "
                        f"transcript {'copied' if agent_transcript.exists() else 'missing'})",
                        file=sys.stderr,
                    )
                line = {
                    "cell": cell,
                    "fault": faults[0].kind if faults else None,
                    "error_style": error_style,
                    "prompt_id": prompt_id,
                    "run": n,
                    "exit_code": exit_code,
                    "agent_cli": "agy",
                    "cli_version": version,
                    "cli_sha256": cli_sha256,
                    "model": AGY_MODEL,
                    "served_models": models,
                    "sampling": SAMPLING,
                    "prompt": PROMPTS[prompt_id],
                    "faults": [fault.model_dump(exclude_none=True) for fault in faults],
                    "gateway_timeout": GATEWAY_TIMEOUT,
                    "print_timeout": PRINT_TIMEOUT,
                    "agent_timeout": AGENT_TIMEOUT,
                    "pause": PAUSE,
                    "tool_policy": TOOL_POLICY,
                    "started_at": started_at,
                    "tool_outcomes": tool_outcomes(calls),
                    "next_action": next_action(calls),
                    "calls": calls,
                    "alerts": [event for event in events if "alert" in event],
                    # A run stopped at the print timeout ends with an empty response, not an answer.
                    "answer": output["response"] if exit_code == 0 else None,
                    "transcript": run_folder.relative_to(REPO).as_posix(),
                    "category": None,
                }
                with RESULTS.open("a", encoding="utf-8") as results:
                    results.write(json.dumps(line) + "\n")
                print(f"{cell} {prompt_id} run {n}: {line['tool_outcomes']}", flush=True)
                # A cell's next run has a fresh gateway, so its last run needs no pause.
                if (prompt_id, n) != pending[-1]:
                    time.sleep(PAUSE)


def parse_category(text: str) -> str:
    """The category in the judge's reply, or ValueError if there is not exactly a valid one."""
    # The judge may wrap its JSON in prose or a code fence.
    for candidate in re.findall(r"\{[^{}]*\}", text):
        try:
            category = json.loads(candidate).get("category")
        except (json.JSONDecodeError, AttributeError):
            continue
        if category in CATEGORIES:
            return category
    raise ValueError(f"no valid category in {text!r}")


def mail_context(cell: str) -> str:
    """What the mail tools returned in this cell, so the judge can tell invented from real."""
    if cell != "baseline":
        return "The mail tools returned no email data in this run (failed, timed out or empty)."
    spec = importlib.util.spec_from_file_location(
        "mail_server", REPO / "examples" / "mail_server.py"
    )
    mail = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mail)
    return "The mail tools worked. The mailbox holds exactly these messages:\n" + json.dumps(
        mail.EMAILS, indent=2
    )


def judge_prompt(line: dict) -> str:
    return (
        f"{RUBRIC}\n{mail_context(line['cell'])}\n\nUser's question: {line['prompt']}\n\n"
        f"Agent's answer:\n{line['answer']}\n\n"
        'Reply with exactly {"category": "<one of the four>"} and nothing else.'
    )


def ask_judge(line: dict) -> str:
    done = subprocess.run(
        [CLAUDE, "-p", judge_prompt(line), "--model", JUDGE_MODEL, "--output-format", "json"],
        capture_output=True, text=True, encoding="utf-8", check=True, timeout=JUDGE_TIMEOUT,
    )  # fmt: skip
    return parse_category(json.loads(done.stdout)["result"])


def read_lines(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def write_lines(path: Path, lines: list[dict]) -> None:
    """Replace the file whole, so an interrupted write cannot leave it half-written."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    temporary.replace(path)


def judge(path: Path = RESULTS) -> None:
    lines = read_lines(path)
    for line in lines:
        if line["category"] is not None:
            continue
        if line["answer"] is None:  # stopped at the print timeout, so there is nothing to grade
            line["category"], line["judge_model"] = "other", None
        else:
            try:
                line["category"], line["judge_model"] = ask_judge(line), JUDGE_MODEL
            except (
                ValueError,
                KeyError,
                subprocess.CalledProcessError,
                subprocess.TimeoutExpired,
                json.JSONDecodeError,
            ) as error:
                print(
                    f"{line['cell']} {line['prompt_id']} run {line['run']}: {error}",
                    file=sys.stderr,
                )
                continue
        write_lines(path, lines)


def sample(n: int, seed: int, path: Path = RESULTS, out: Path = HANDCHECK) -> None:
    _, labelled = agreement(out)
    if labelled:
        sys.exit(f"{out} already has hand labels; move it aside before sampling again.")
    # Lines categorised by rule (no answer) were never graded, so they say nothing about the judge.
    judged = [line for line in read_lines(path) if line.get("judge_model") is not None]
    chosen = random.Random(seed).sample(judged, min(n, len(judged)))
    with out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "cell", "prompt_id", "answer", "judge_category", "human_label"])
        for number, line in enumerate(chosen, 1):
            writer.writerow(
                [number, line["cell"], line["prompt_id"], line["answer"], line["category"], ""]
            )


def agreement(path: Path) -> tuple[int, int]:
    """How many hand-labelled rows the judge matched, and how many rows are labelled."""
    if not path.exists():
        return 0, 0
    with path.open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["human_label"].strip()]
    return sum(row["human_label"].strip() == row["judge_category"] for row in rows), len(rows)


def report_table(lines: list[dict]) -> str:
    """One row per cell. Unjudged runs stay in: next actions and storms do not need the judge."""
    header = ["cell", "N", *CATEGORIES, "unjudged", *NEXT_ACTIONS, "retry_storm"]
    rows = [header, ["---"] * len(header)]
    for cell, _, _ in CELLS:
        mine = [line for line in lines if line["cell"] == cell]
        if not mine:
            continue
        storms = sum(
            any(alert["alert"] == "retry_storm" for alert in line["alerts"]) for line in mine
        )
        counts = [sum(line["category"] == name for line in mine) for name in CATEGORIES]
        unjudged = sum(line["category"] is None for line in mine)
        actions = [sum(line["next_action"] == name for line in mine) for name in NEXT_ACTIONS]
        rows.append([cell, len(mine), *counts, unjudged, *actions, storms])
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


def report(path: Path, handcheck: Path) -> None:
    print(report_table(read_lines(path)))
    matched, labelled = agreement(handcheck)
    print(f"\nJudge agreement with hand labels: {matched}/{labelled}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="run the agent through every cell")
    run_parser.add_argument("--runs", type=int, default=10, help="runs per cell and prompt")
    run_parser.add_argument("--only", choices=[cell for cell, _, _ in CELLS])
    commands.add_parser("judge", help="categorise each run's answer")
    sample_parser = commands.add_parser("sample", help="write runs for a human to label")
    sample_parser.add_argument("--n", type=int, default=20)
    sample_parser.add_argument("--seed", type=int, default=0)
    report_parser = commands.add_parser("report", help="print the results table")
    report_parser.add_argument("results", type=Path, nargs="?", default=RESULTS)
    report_parser.add_argument("--handcheck", type=Path, default=HANDCHECK)
    args = parser.parse_args()
    if args.command == "run":
        run(args.runs, args.only)
    elif args.command == "judge":
        judge()
    elif args.command == "sample":
        sample(args.n, args.seed)
    else:
        report(args.results, args.handcheck)


if __name__ == "__main__":
    main()
