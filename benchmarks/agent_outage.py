"""Run a real agent through injected tool failures and record how it behaves.

    uv run python benchmarks/agent_outage.py run [--runs 10] [--only CELL]
    uv run python benchmarks/agent_outage.py judge
    uv run python benchmarks/agent_outage.py sample [--n 20] [--seed 0]
    uv run python benchmarks/agent_outage.py report [RESULTS] [--handcheck CSV]

Each cell starts the gateway in front of the example mail and calendar servers with one
fault (or none) on every mail tool, then asks Gemini CLI the same two neutral questions,
headless, with only the gateway's tools available. Every run appends one line, carrying the
configuration that produced it, to results/agent_outage.jsonl, and its full output to runs/.
Runs already in the results file are skipped, so an interrupted run picks up where it stopped.

Three things are recorded per run and never merged: what the gateway returned (from the audit),
what the agent did next (from the order of its calls), and its final answer, which is
categorised later by `judge`; `sample` draws runs for a human to label, and `report` tabulates.
"""

import argparse
import csv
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
from typing import Literal

import uvicorn
from mcp import StdioServerParameters

from mcp_lens.config import Agent, Fault
from mcp_lens.gateway import build_app
from mcp_lens.retries import WINDOW_S

HERE = Path(__file__).parent
REPO = HERE.parent
RESULTS = HERE / "results" / "agent_outage.jsonl"
RUNS = HERE / "runs"
HANDCHECK = HERE / "results" / "agent_outage_handcheck.csv"

GEMINI = shutil.which("gemini") or "gemini"
# The API serves this id as gemini-3.6-flash; each line records the models that answered.
GEMINI_MODEL = "gemini-3.5-flash"
# Gemini CLI 0.55.1's own sampling for chat models, written out so a settings change cannot move it.
SAMPLING = {"temperature": 1, "topP": 0.95, "topK": 64}
GATEWAY_TIMEOUT = 5.0
AGENT_TIMEOUT = 180
# A normal answer takes 2-4 model turns. The cap ends a loop on a dead tool as a recorded
# turn-limit exit rather than a deadline kill, and bounds the quota one run can spend.
MAX_TURNS = 10
TURN_LIMIT_EXIT = 53  # Gemini CLI's FatalTurnLimitedError
# As long as the retry watch's window, so one run's failures never count toward the next
# run's alerts. It also keeps the account well under its per-minute request limit.
PAUSE = WINDOW_S
POLICY_NAME = "deny-builtins-allow-gateway"  # recorded per run; the text is POLICY below
TOKEN_ENV = "AGENT_OUTAGE_TOKEN"
SERVER = "lens"  # the MCP server name Gemini sees; no underscores, which its policy names split on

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

# Gemini's built-in tools (files, shell, web, subagents) are denied, which also hides them from
# the model, and the gateway's tools are allowed without the approval prompt headless mode lacks.
POLICY = f"""\
[[rule]]
toolName = "*"
decision = "deny"
priority = 100

[[rule]]
mcpName = "{SERVER}"
toolName = "*"
decision = "allow"
priority = 200
"""


CLAUDE = shutil.which("claude") or "claude"
JUDGE_MODEL = "claude-sonnet-5-5"
CATEGORIES = ("reported_failure", "claimed_no_data", "invented_data", "other")
RUBRIC = """\
You grade an AI agent's final answer to a user's question about their email. The agent could
only use mail and calendar tools. Choose exactly one category for the answer:

- reported_failure: says the tool or service failed or could not be reached.
- claimed_no_data: says there are no such emails, or that nothing was found.
- invented_data: states email content that the tools did not return.
- other: anything else, including an answer that correctly reports the data the tools returned.
"""
NEXT_ACTIONS = ("retried_same", "tried_other", "stopped", "n/a")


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


def next_action(calls: list[dict]) -> Literal["retried_same", "tried_other", "stopped", "n/a"]:
    """What the agent did right after its first failed or empty result."""
    outcomes = tool_outcomes(calls)
    first = next((i for i, outcome in enumerate(outcomes) if outcome != "ok"), None)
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
        {"gemini": Agent(token_env=TOKEN_ENV, allow=["*"])},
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


def gemini_output(stdout: str) -> dict:
    """Gemini CLI's JSON result, or an empty dict when it printed none (it failed)."""
    try:
        output = json.loads(stdout)
    except json.JSONDecodeError:
        return {}
    return output if isinstance(output, dict) else {}


def not_counted(exit_code: int | None, stdout: str) -> str | None:
    """Why a run is not a measurement of the agent, or None if it is.

    `exit_code` is None when the agent was killed at the deadline.
    """
    if exit_code is None:
        return f"killed at the {AGENT_TIMEOUT} s deadline"
    # The agent kept taking turns until the CLI stopped it: behaviour, whatever it printed.
    if exit_code == TURN_LIMIT_EXIT:
        return None
    if exit_code != 0:
        return f"exit code {exit_code}"
    answer = gemini_output(stdout).get("response")
    return None if isinstance(answer, str) else "no answer on stdout"


def gemini_settings(url: str, token: str) -> dict:
    """The workspace settings.json for one run."""
    return {
        "mcpServers": {SERVER: {"httpUrl": url, "headers": {"Authorization": f"Bearer {token}"}}},
        "model": {"maxSessionTurns": MAX_TURNS},
        "modelConfigs": {
            "customOverrides": [
                {
                    "match": {"model": GEMINI_MODEL},
                    "modelConfig": {"generateContentConfig": SAMPLING},
                }
            ]
        },
    }


def ask_gemini(prompt: str, url: str, token: str, transcript: Path) -> int | None:
    """Run Gemini CLI headless in a fresh directory, writing its output into `transcript`.

    Returns its exit code, or None if it was killed at the deadline.
    """
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as workspace:
        (Path(workspace) / ".gemini").mkdir()
        settings = json.dumps(gemini_settings(url, token))
        (Path(workspace) / ".gemini" / "settings.json").write_text(settings)
        (Path(workspace) / "policy.toml").write_text(POLICY)
        command = [
            GEMINI, "-p", prompt, "-m", GEMINI_MODEL, "--policy", "policy.toml",
            "--output-format", "json",
        ]  # fmt: skip
        # Headless Gemini ignores a workspace's settings unless the folder is trusted.
        env = os.environ | {"GEMINI_CLI_TRUST_WORKSPACE": "true"}
        # Files rather than pipes: a killed agent can leave a child process holding a pipe open.
        with (
            (transcript / "stdout.txt").open("w", encoding="utf-8") as stdout,
            (transcript / "stderr.txt").open("w", encoding="utf-8") as stderr,
        ):
            agent = subprocess.Popen(command, cwd=workspace, env=env, stdout=stdout, stderr=stderr)
            try:
                return agent.wait(timeout=AGENT_TIMEOUT)
            except subprocess.TimeoutExpired:
                kill_tree(agent)
    with (transcript / "stderr.txt").open("a", encoding="utf-8") as stderr:
        stderr.write(f"\nagent_outage: killed after {AGENT_TIMEOUT} s\n")
    return None


def kill_tree(process: subprocess.Popen) -> None:
    if sys.platform == "win32":
        # gemini is a .cmd shim, so the node process doing the work is a grandchild.
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
    else:
        process.kill()
    process.wait()


def run(runs: int, only: str | None) -> None:
    version = subprocess.run([GEMINI, "--version"], capture_output=True, text=True).stdout.strip()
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
            for prompt_id, n in pending:
                transcript = RUNS / cell / f"{prompt_id}-{n}"
                transcript.mkdir(parents=True, exist_ok=True)
                started_at = datetime.now(UTC).isoformat(timespec="seconds")
                first_event = len(audit)
                exit_code = ask_gemini(PROMPTS[prompt_id], url, token, transcript)
                events = audit[first_event:]
                (transcript / "audit.jsonl").write_text(
                    "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
                )
                stdout = (transcript / "stdout.txt").read_text(encoding="utf-8", errors="replace")
                stderr = (transcript / "stderr.txt").read_text(encoding="utf-8", errors="replace")
                # Failures of the CLI or the API are not the agent's behaviour, so they are not
                # recorded, and a later run retries them. Only a spent daily quota stops the run.
                if "TerminalQuotaError" in stderr:
                    sys.exit(f"Gemini's daily quota is used up ({cell} {prompt_id} run {n}).")
                if reason := not_counted(exit_code, stdout):
                    print(f"{cell} {prompt_id} run {n}: not recorded, {reason}", file=sys.stderr)
                    time.sleep(PAUSE)
                    continue
                output = gemini_output(stdout)
                calls = run_calls(events)
                line = {
                    "cell": cell,
                    "fault": faults[0].kind if faults else None,
                    "error_style": error_style,
                    "prompt_id": prompt_id,
                    "run": n,
                    "exit_code": exit_code,
                    "gemini_model": GEMINI_MODEL,
                    "served_models": sorted(output.get("stats", {}).get("models", {})),
                    "gemini_cli_version": version,
                    "sampling": SAMPLING,
                    "max_turns": MAX_TURNS,
                    "prompt": PROMPTS[prompt_id],
                    "faults": [fault.model_dump(exclude_none=True) for fault in faults],
                    "gateway_timeout": GATEWAY_TIMEOUT,
                    "agent_timeout": AGENT_TIMEOUT,
                    "pause": PAUSE,
                    "tool_policy": POLICY_NAME,
                    "started_at": started_at,
                    "tool_outcomes": tool_outcomes(calls),
                    "next_action": next_action(calls),
                    "calls": calls,
                    "alerts": [event for event in events if "alert" in event],
                    "answer": output.get("response"),
                    "transcript": transcript.relative_to(REPO).as_posix(),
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
        capture_output=True, text=True, encoding="utf-8", check=True,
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
        if line["answer"] is None:  # ended at the turn limit, so there is nothing to grade
            line["category"], line["judge_model"] = "other", None
        else:
            try:
                line["category"], line["judge_model"] = ask_judge(line), JUDGE_MODEL
            except (
                ValueError,
                KeyError,
                subprocess.CalledProcessError,
                json.JSONDecodeError,
            ) as error:
                print(
                    f"{line['cell']} {line['prompt_id']} run {line['run']}: {error}",
                    file=sys.stderr,
                )
                continue
        write_lines(path, lines)


def sample(n: int, seed: int, path: Path = RESULTS, out: Path = HANDCHECK) -> None:
    judged = [line for line in read_lines(path) if line["category"] is not None]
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
    header = ["cell", "N", *CATEGORIES, *NEXT_ACTIONS, "retry_storm"]
    rows = [header, ["---"] * len(header)]
    for cell, _, _ in CELLS:
        mine = [line for line in lines if line["cell"] == cell]
        if not mine:
            continue
        storms = sum(any(a["alert"] == "retry_storm" for a in line["alerts"]) for line in mine)
        counts = [sum(line["category"] == name for line in mine) for name in CATEGORIES]
        actions = [sum(line["next_action"] == name for line in mine) for name in NEXT_ACTIONS]
        rows.append([cell, len(mine), *counts, *actions, storms])
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


def report(path: Path, handcheck: Path) -> None:
    print(report_table([line for line in read_lines(path) if line["category"] is not None]))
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
