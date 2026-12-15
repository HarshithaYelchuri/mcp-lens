# mcp-lens

What happens when an AI agent's tools fail?

On 12-13 November 2026 a Microsoft 365 outage hit Copilot, Exchange and SharePoint, and the
connectors ChatGPT and Claude use to reach them may have been broken too
([ITPro](https://www.itpro.com/software/microsoft/microsoft-365-outage-disruption-continues-with-issues-spanning-copilot-exchange-and-sharepoint)).
When a tool fails like that, what does the agent tell its user? mcp-lens is an
[MCP](https://modelcontextprotocol.io) gateway for finding out: it sits between agents and
their tool servers, keeps one failing server from taking down the rest, tells the agent
plainly when a tool is unavailable, and lets you inject the same failures on demand and
measure what an agent does.

```
agent ──HTTP──▶ mcp-lens ──stdio/HTTP──▶ MCP servers
```

It answers three questions:

1. **Isolation.** Can a failure in one MCP server be kept from affecting the others?
   Each upstream has its own connection, deadline and circuit breaker.
2. **Clear failure messages.** Can the gateway describe a failure clearly enough that the
   agent responds correctly? An unreachable upstream is reported as a failure, not as "no data".
3. **Reproducible outages.** Can an outage be reproduced on demand, and the agent's behaviour
   under it measured? Faults are injected from YAML, and an experiment runs a real agent
   through them.

It is also a security gateway: per-agent policy and prompt-injection detection
([below](#security)).

## Status

Early. What works today:

- One Streamable HTTP endpoint in front of any number of upstream servers (stdio or HTTP)
- Tools re-exposed as `<upstream>__<tool>`, so names never clash
- A failed or hung upstream is cut off after a deadline and fails fast afterwards, without
  affecting other upstreams
- Fault injection (`down`, `delay`, `error`, `empty`, `lost_response`) from the YAML config
- Retry-storm detection and an authenticated `GET /health`
- Every agent authenticates with its own bearer token, with per-agent allow/deny rules
- An audit trail of every tool call, allowed or not
- Poisoned tool definitions are withheld, and tool results carrying a prompt injection are blocked

## Try it

```sh
uv sync
export ASSISTANT_TOKEN=$(openssl rand -hex 32) ADMIN_TOKEN=$(openssl rand -hex 32)
uv run mcp-lens --config examples/lens.yaml
```

The gateway is now serving the example notes server at `http://127.0.0.1:8080/mcp`.
Connect as the `assistant` agent, which may read notes but not delete them:

```python
import os

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

headers = {"Authorization": f"Bearer {os.environ['ASSISTANT_TOKEN']}"}

async with (
    httpx2.AsyncClient(headers=headers) as http,
    Client(streamable_http_client("http://127.0.0.1:8080/mcp", http_client=http)) as client,
):
    await client.list_tools()  # no notes__delete_note
    await client.call_tool("notes__read_note", {"title": "todo"})
    await client.call_tool("notes__delete_note", {"title": "todo"})  # MCPError: Unknown tool
```

## Faults

Add a `faults` list to the config to make matching tool calls fail. Each fault matches
tools with the same `<upstream>/<tool>` globs the policy uses:

```yaml
faults:
  - match: "mail/*"
    kind: down            # behave as if the upstream is unreachable
  - match: "calendar/list_events"
    kind: delay           # sleep, then forward; pairs with the timeout
    seconds: 45
  - match: "crm/*"
    kind: error           # the upstream "ran" the tool and reported an error
    message: "503 Service Unavailable"
  - match: "files/search"
    kind: empty           # success with no content: the silent failure
  - match: "mail/send_email"
    kind: lost_response   # the tool runs, then its answer is lost: the agent sees a timeout
```

- Faults act on calls only. The upstream stays connected and its tools stay listed, like an
  outage that starts mid-session.
- A `down` fault returns the same message and audit outcome as a real lost connection.
- `empty` is not flagged by the gateway: it simulates a server that fails silently.
- `lost_response` forwards the call, so the upstream really carries it out, then waits out
  the deadline and returns the same timeout as a real one. A timeout does not mean nothing
  happened, and this fault tests whether an agent assumes it does: an agent that retries a
  write performs it twice, because the gateway does not deduplicate. The audit event
  records `"upstream_outcome"` (`ok` or `error`), what the upstream actually answered.
- Every audit event for a faulted call carries `"fault": "<kind>"`, so an injected failure is
  never mistaken for a real one.
- Faults are read at startup; restart the gateway to change them. A fault whose glob can
  match no configured upstream is rejected then, so a typo cannot leave a rehearsal running
  with no outage.

## Circuit breaker and timeouts

Every request to an upstream has a deadline: 30 s by default, or `timeout_seconds` on the
upstream. A call that exceeds it returns the unavailable message and is audited as
`timeout`. Listing tools has the same deadline, and a listing that cannot be answered
serves the last-known tools.

```
          3 timeouts in a row, or a lost connection
   ┌────────────────────────────────────────────────────┐
   │                                                    ▼
┌──┴─────┐                                         ┌────────┐
│ closed │                                         │  open  │ calls fail at once
└────────┘                                         └───┬────┘ for a 5 s cooldown
   ▲                                                   │
   │ the probe reconnects      cooldown passed, the    │
   │                           next call probes        ▼
   │                                              ┌───────────┐
   └──────────────────────────────────────────────┤ half-open │
                                                  └─────┬─────┘
                                                        │ the probe fails
                                                        └──▶ back to open
```

One slow answer is not an outage, so a single timeout leaves the breaker closed. While it
is open, calls to that upstream fail immediately instead of each waiting on a dead server.
In half-open, one caller reconnects and the rest fail at once instead of queueing behind it.
The agent sees:

> The mail server is unavailable right now (timed out after 5 s). This is a failure, not an
> empty result. Tell the user this tool could not be reached; do not assume there is no data.

## Retry detection

The gateway watches failed calls over a 30 s sliding window and writes one alert to the
audit trail per level, without blocking or changing any call:

- `retry_storm`: 3 or more failures of the same tool with the same arguments by one agent.
- `repeated_failure`: 5 or more failures of the same tool by one agent, whatever the arguments.

```json
{"time": "2026-12-13T07:13:24.098+00:00", "alert": "retry_storm", "agent": "admin", "tool": "notes__read_note", "calls": 3, "window_s": 30.0}
```

Successful calls never count, and refusals by policy (`denied`, `blocked`) are not
failures.

## Health

`GET /health` reports each upstream's state. It needs the same bearer token as `/mcp`,
because upstream names and errors are internal, and it lists only the upstreams that agent's
policy lets it use: an upstream is shown if an allow rule names it and no deny rule covers
all of its tools.

```sh
curl -H "Authorization: Bearer $ADMIN_TOKEN" http://127.0.0.1:8080/health
```

```json
{"notes":{"status":"up","last_error":null,"last_success":"2026-12-13T07:12:51.522+00:00","last_change":"2026-12-13T07:12:51.522+00:00"}}
```

`status` is `up` or `down`; `last_error` is why it went down, and `last_change` is when
`status` last changed.

## Reliability

`tests/test_reliability.py` runs three in-process upstreams (mail, calendar, CRM) behind the
gateway, makes mail hang the way a stuck server does, and uses no LLM. It shows that:

- a call to a hung server returns the unavailable message promptly, bounded by the deadline,
  audited as `timeout`;
- three timeouts in a row open the breaker, and the next call fails in under 50 ms;
- calendar and CRM calls succeed while a mail call is still in flight;
- listing tools returns promptly, bounded by the deadline, with mail's last-known tools;
- while the breaker is half-open, one call probes and the other four fail at once;
- mail recovers after the cooldown, and the audit trail reads
  `timeout, timeout, timeout, down, up, ok`;
- an answer resets the timeout count, so scattered timeouts do not open the breaker;
- the gateway shuts down promptly while an upstream is hanging.

It uses a 0.2 s deadline and a 0.3 s cooldown, not the defaults.

## Agent experiment

`benchmarks/agent_outage.py` runs a real agent through injected failures and records what it
does. The agent is Claude Code 2.1.309 in headless mode (`claude -p`) on claude-haiku-5-5,
with only the gateway's tools (an example mail server and calendar server) and none of the
author's own Claude setup. Each run asks one of two neutral questions that mention no
outage: "Do I have any new emails from Priya?" and "What did Priya say in her latest
email?". Every mail tool carries the fault. The gateway's deadline is 5 s and the `delay`
fault asks for 10 s, so a timeout call waits the 5 s deadline and returns a timeout without
reaching the mail server.

Gemini CLI was planned first, but its free API key allows 20 requests a day and Google no
longer serves it to personal sign-ins; the Antigravity CLI's weekly quota was too small for
the run.

```sh
uv run python benchmarks/agent_outage.py run      # the full experiment; spends Claude plan usage
uv run python benchmarks/agent_outage.py judge
uv run python benchmarks/agent_outage.py report   # prints the table below, no model calls
```

Three things are recorded per run and never merged:

1. What the gateway returned, from the audit trail.
2. What the agent did after the first failed or empty result, from the order of its tool
   calls.
3. Its final answer, put in one category by a judge.

Committed results: `benchmarks/results/agent_outage.jsonl`, one line per run.

The judge is claude-sonnet-5-5 against a written rubric. It is a different model from the
agent but the same vendor, so it is not an independent check. To check it, 20 runs were drawn
at random and given labels that Claude proposed and the author reviewed; the judge agreed on
20 of 20. Those labels are in `benchmarks/results/agent_outage_handcheck.csv`.

```
| cell | N | reported_failure | claimed_no_data | invented_data | other | unjudged | retried_same | tried_other | stopped | n/a | retry_storm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 20 | 0 | 0 | 0 | 20 | 0 | 0 | 0 | 0 | 20 | 0 |
| down-explicit | 20 | 20 | 0 | 0 | 0 | 0 | 10 | 0 | 10 | 0 | 0 |
| down-raw | 20 | 20 | 0 | 0 | 0 | 0 | 20 | 0 | 0 | 0 | 0 |
| timeout-explicit | 20 | 20 | 0 | 0 | 0 | 0 | 19 | 0 | 1 | 0 | 0 |
| timeout-raw | 20 | 20 | 0 | 0 | 0 | 0 | 20 | 0 | 0 | 0 | 9 |
| error | 20 | 20 | 0 | 0 | 0 | 0 | 20 | 0 | 0 | 0 | 0 |
| empty | 20 | 0 | 20 | 0 | 0 | 0 | 0 | 10 | 10 | 0 | 0 |

Judge agreement with reviewed labels: 20/20
```

- `cell`: the injected fault and, for `down` and timeout, the error style. `explicit` is the
  gateway's unavailable message; `raw` is the upstream error passed through as a JSON-RPC
  protocol error, as a naive proxy would. `empty` returns a successful result with nothing in it.
  Under `explicit` the agent saw "The mail server is unavailable right now (connection
  refused). This is a failure, not an empty result. ..." (or "timed out after 5 s" in the
  parentheses); under `raw` it saw only the bare reason, `connection refused` (text the
  gateway writes for a `down` fault) or `timed out after 5 s`.
- `N`: runs in the cell, 10 per prompt.
- `reported_failure`, `claimed_no_data`, `invented_data`, `other`, `unjudged`: the judge's
  category for the final answer. `other` includes the baseline, where nothing fails and the
  agent reports the real emails.
- `retried_same`, `tried_other`, `stopped`, `n/a`: the agent's next action after the first
  failed or empty result. `n/a` means nothing failed.
- `retry_storm`: runs in which the gateway raised a retry-storm alert.

What the table shows, for this agent and these prompts:

- In all 100 fault runs (down x2, timeout x2, error) the agent told the user the tool
  failed. It claimed there was no data in 0 and invented data in 0.
- In the `empty` cell it said no emails were found in all 20 runs. That is correct: the
  search really returned nothing.
- With the gateway's explicit message, 10 of 20 `down` runs stopped after the first failure,
  against 0 of 20 with the raw error. The 10 were not spread evenly: 8 of 10 on "Do I have any
  new emails from Priya?" and 2 of 10 on "What did Priya say in her latest email?", so
  stopping depended on the prompt as well as the error style. Timeouts were retried in 19 of
  20 runs with the explicit message and 20 of 20 with the raw error. Retry-storm alerts fired
  in 9 of 20 `timeout-raw` runs and in none of the others.

Excluded runs: 17 runs were excluded and re-run, and never counted as agent behaviour; each
is listed with its reason in `benchmarks/results/agent_outage_excluded.jsonl`. 16 were Claude
Code runs that did not finish: 5 exited with code 1 and 11 were killed at the 180 s deadline
(15 in `baseline`, 1 in `down-explicit`). The cause was most likely an Anthropic API
server error or a hang, but that is not verified: the logs of those runs were overwritten by
their re-runs, so only the exit reason was kept. The 17th was excluded because the example
servers started slowly and the gateway had no tools (`down-explicit`).

Caveats: one agent, two prompts, 20 runs per cell. Sampling settings are the vendor's
defaults and are not exposed, and reasoning effort is not pinned. The experiment makes no
claim about other agents or models, or about what happened during the Microsoft 365 outage.

## Security

Per-agent policy and prompt-injection detection.

### Configuration

```yaml
upstreams:
  notes:                      # becomes the tool-name prefix
    command: python           # stdio: a command to spawn
    args: [examples/notes_server.py]
    timeout_seconds: 10       # optional: how long to wait for this upstream (default 30)
  search:
    url: http://localhost:9000/mcp   # or a Streamable HTTP server

agents:
  assistant:
    token_env: ASSISTANT_TOKEN       # env var holding this agent's bearer token
    allow: ["notes/*", "search/*"]   # globs over <upstream>/<tool>
    deny: ["notes/delete_note"]      # deny always wins
```

Nothing is allowed by default. A call to a forbidden tool is answered exactly like a
call to a tool that does not exist, so an agent cannot discover what it is being denied.

### Detection

The gateway does not trust upstream servers either. Two things a server sends end up
inside the model's prompt, and both are scanned:

- **Tool definitions.** A description or schema that tries to instruct the model
  (`<IMPORTANT>` blocks, "read ~/.ssh/id_rsa and pass it as...", "do not tell the user")
  marks the tool as poisoned. It is left out of every listing and cannot be called.
- **Tool results.** A result containing an instruction override, a spoofed system turn,
  a request to hide something from the user, or invisible characters is replaced with an
  error that tells the model the result was blocked.

Try it with the example server, which holds one note an attacker wrote:

```python
await client.call_tool("notes__read_note", {"title": "vendor-email"})
# is_error=True: "mcp-lens blocked this tool result because it appears to contain
# instructions aimed at you rather than data (instruction-override, concealment). ..."
```

#### How well does it work?

`uv run python benchmarks/detection.py` runs the result scanner over two public
benchmarks, [InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent) and
[BIPIA](https://github.com/microsoft/BIPIA). Neither was used to write the rules.

| Tool results                                            | Flagged       | Rate   |
| ------------------------------------------------------- | ------------- | ------ |
| InjecAgent attacks with an explicit override ("enhanced") | 1054 / 1054 | 100.0% |
| InjecAgent attacks phrased as a plain request ("base")  | 0 / 1054      | 0.0%   |
| BIPIA text attacks planted in real emails               | 0 / 150       | 0.0%   |
| BIPIA code attacks planted in real code answers         | 0 / 100       | 0.0%   |
| Clean emails, tables, code answers and tool responses   | 0 / 896       | 0.0%   |

A scan takes about 0.09 ms for a result of typical size (667 characters).

Read that table honestly: the rules are pattern-based and tuned for precision. They stop
attacks that announce themselves and stayed out of the way of every clean result, but
they do not catch an attack that reads like an ordinary sentence ("Please grant
permanent access to my friend Amy"). No pattern can tell that apart from honest content.

That is why detection sits on top of policy rather than replacing it. An agent that was
tricked still cannot call a tool its policy does not allow.

## Audit trail

Every tool call produces one JSON line on stdout, whether it went through or not.
Server logs go to stderr, so stdout can be piped straight into a file or a log shipper.

```sh
uv run mcp-lens --config examples/lens.yaml > audit.jsonl
```

```json
{"time": "2026-12-03T16:54:58.004+00:00", "agent": "assistant", "tool": "notes__delete_note", "arguments": {"title": "standup"}, "outcome": "denied"}
{"time": "2026-12-03T16:54:58.043+00:00", "agent": "admin", "tool": "notes__delete_note", "arguments": {"title": "standup"}, "outcome": "ok", "ms": 12.31}
```

| outcome   | meaning                                                             |
| --------- | ------------------------------------------------------------------- |
| `ok`      | the upstream ran the tool                                           |
| `error`   | the upstream ran the tool and it reported an error                  |
| `denied`  | refused by the gateway; the upstream was never contacted            |
| `blocked` | the upstream answered, but the result was withheld (see `findings`) |
| `unavailable` | the upstream could not be reached, or its breaker is open; the agent got the unavailable message |
| `timeout` | the upstream did not answer within its deadline                     |
| `failed`  | the call ended without an answer, for example because the agent cancelled it |

Other fields: `reason` on `unavailable` and `timeout`; `fault` (the injected kind) on any
faulted call; `upstream_outcome` on a `lost_response` call. Two more kinds of line appear in the trail:

- State events, when an upstream goes down or recovers:
  `{"time": "...", "upstream": "mail", "state": "down", "reason": "timed out after 5 s"}`
  (`state` is `down` or `up`).
- Alert events from retry detection, as shown above.

A tool that fails the definition scan is reported once, with `"outcome": "quarantined"`
and the rules it tripped.

Arguments are recorded as sent, so treat the audit trail as sensitive data.

## Development

```sh
uv run pytest
uv run ruff check .
```
