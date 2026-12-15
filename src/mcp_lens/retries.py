"""Spotting an agent that keeps hammering a tool that is failing."""

import hashlib
import json
from collections import deque
from collections.abc import Hashable, Mapping
from typing import Any

WINDOW_S = 30.0
RETRY_STORM_CALLS = 3  # the same call, with the same arguments
REPEATED_FAILURE_CALLS = 5  # the same tool, whatever the arguments

# Refusals by policy are not the agent retrying a broken tool.
NOT_FAILURES = {"ok", "denied", "blocked"}


class RetryWatch:
    """Counts failures per agent and tool within a sliding window.

    Pure: it reads no clock and does no I/O, so the caller supplies `now` and audits the alerts.
    A success does not clear a window, so polling a flaky tool still adds up.
    """

    def __init__(self) -> None:
        self._failures: dict[Hashable, deque[float]] = {}
        self._alerted: set[Hashable] = set()

    def observe(self, event: Mapping[str, Any], now: float) -> list[dict[str, Any]]:
        if not {"agent", "tool", "outcome"} <= event.keys() or event["outcome"] in NOT_FAILURES:
            return []
        self._forget_stale(now)
        agent, tool = event["agent"], event["tool"]
        arguments = json.dumps(event.get("arguments") or {}, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(arguments.encode()).hexdigest()
        checks = (
            ((agent, tool, digest), "retry_storm", RETRY_STORM_CALLS),
            ((agent, tool), "repeated_failure", REPEATED_FAILURE_CALLS),
        )
        alerts = []
        for key, alert, threshold in checks:
            if (calls := self._record(key, now)) >= threshold and key not in self._alerted:
                self._alerted.add(key)
                alerts.append(
                    {
                        "alert": alert,
                        "agent": agent,
                        "tool": tool,
                        "calls": calls,
                        "window_s": WINDOW_S,
                    }
                )
        return alerts

    def _forget_stale(self, now: float) -> None:
        # Otherwise a key seen once, such as an exact call with unique arguments, is kept forever.
        stale = [key for key, times in self._failures.items() if times[-1] <= now - WINDOW_S]
        for key in stale:
            del self._failures[key]
            self._alerted.discard(key)

    def _record(self, key: Hashable, now: float) -> int:
        times = self._failures.setdefault(key, deque())
        while times and times[0] <= now - WINDOW_S:
            times.popleft()
        if not times:
            self._alerted.discard(key)
        times.append(now)
        return len(times)
