"""Gateway configuration, loaded from a YAML file."""

import os
import re
from collections.abc import Sequence
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Literal, Self

import yaml
from mcp import StdioServerParameters
from pydantic import BaseModel, ConfigDict, PositiveFloat, field_validator, model_validator

# Upstream names become tool-name prefixes, so they must be safe on both sides of the
# separator: no underscores means "a__b" can only ever split one way.
_UPSTREAM_NAME = re.compile(r"^[a-z0-9][a-z0-9-]*$")


class _Strict(BaseModel):
    # A typo in a security config should fail at startup, not be silently ignored.
    model_config = ConfigDict(extra="forbid")


class Upstream(_Strict):
    """An MCP server behind the gateway: a local command (stdio) or a URL (Streamable HTTP)."""

    command: str | None = None
    args: list[str] = []
    env: dict[str, str] | None = None
    url: str | None = None
    # How long to wait for any answer from this upstream; the gateway default when unset.
    timeout_seconds: PositiveFloat | None = None

    @model_validator(mode="after")
    def _exactly_one_transport(self) -> Self:
        if (self.command is None) == (self.url is None):
            raise ValueError("set exactly one of 'command' or 'url'")
        return self

    def target(self) -> StdioServerParameters | str:
        if self.url is not None:
            return self.url
        assert self.command is not None
        return StdioServerParameters(command=self.command, args=self.args, env=self.env)


class Agent(_Strict):
    """A caller of the gateway and the tools it may use.

    Rules are glob patterns over "<upstream>/<tool>". Nothing is allowed by default,
    and a deny match always beats an allow match.
    """

    token_env: str
    allow: list[str] = []
    deny: list[str] = []

    def permits(self, upstream: str, tool: str) -> bool:
        subject = f"{upstream}/{tool}"
        if any(fnmatchcase(subject, pattern) for pattern in self.deny):
            return False
        return any(fnmatchcase(subject, pattern) for pattern in self.allow)

    def may_use(self, upstream: str) -> bool:
        """Whether some tool of the upstream could be permitted, without knowing its tools.

        Decides which upstreams /health reveals, so an upstream is shown only if an allow rule
        names it and no deny rule covers every tool on it ("<upstream>/*" or wider).
        """
        every_tool = f"{upstream}/*"
        if any(fnmatchcase(every_tool, pattern) for pattern in self.deny):
            return False
        return any(_could_match(upstream, pattern) for pattern in self.allow)

    def token(self) -> str:
        """The bearer token this agent authenticates with, read from the environment."""
        token = os.environ.get(self.token_env)
        if not token:
            raise ValueError(f"environment variable {self.token_env} is not set")
        return token


def _could_match(upstream: str, pattern: str) -> bool:
    """Whether a glob over "<upstream>/<tool>" could match some tool of the upstream."""
    upstream_part, slash, _ = pattern.partition("/")
    if slash:
        return fnmatchcase(upstream, upstream_part)
    # A pattern with no "/" (such as "*") can still match whole subjects.
    return fnmatchcase(f"{upstream}/*", pattern)


class Fault(_Strict):
    """A failure to inject into calls to matching tools, to rehearse an outage."""

    match: str  # a glob over "<upstream>/<tool>", as in an agent's rules
    kind: Literal["down", "delay", "error", "empty", "lost_response"]
    seconds: PositiveFloat | None = None
    message: str | None = None

    @model_validator(mode="after")
    def _has_what_its_kind_needs(self) -> Self:
        if (self.kind == "delay") != (self.seconds is not None):
            raise ValueError("'seconds' is required for, and only for, a delay fault")
        if (self.kind == "error") != (self.message is not None):
            raise ValueError("'message' is required for, and only for, an error fault")
        return self


def find_fault(faults: Sequence[Fault], upstream: str, tool: str) -> Fault | None:
    """The first fault whose glob matches the tool."""
    subject = f"{upstream}/{tool}"
    return next((fault for fault in faults if fnmatchcase(subject, fault.match)), None)


class Config(_Strict):
    upstreams: dict[str, Upstream]
    agents: dict[str, Agent]
    faults: list[Fault] = []

    @field_validator("upstreams")
    @classmethod
    def _names_are_prefix_safe(cls, upstreams: dict[str, Upstream]) -> dict[str, Upstream]:
        for name in upstreams:
            if not _UPSTREAM_NAME.match(name):
                raise ValueError(
                    f"upstream name {name!r} must be lowercase letters, digits and dashes"
                )
        return upstreams

    @model_validator(mode="after")
    def _faults_match_an_upstream(self) -> Self:
        # A misspelled upstream would otherwise leave the rehearsal running with no outage.
        for fault in self.faults:
            if not any(_could_match(upstream, fault.match) for upstream in self.upstreams):
                raise ValueError(
                    f"fault {fault.match!r} ({fault.kind}) matches no configured upstream"
                )
        return self


def load(path: Path) -> Config:
    return Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
