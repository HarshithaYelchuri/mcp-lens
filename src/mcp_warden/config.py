"""Gateway configuration, loaded from a YAML file."""

import re
from pathlib import Path
from typing import Self

import yaml
from mcp import StdioServerParameters
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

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


class Config(_Strict):
    upstreams: dict[str, Upstream]

    @field_validator("upstreams")
    @classmethod
    def _names_are_prefix_safe(cls, upstreams: dict[str, Upstream]) -> dict[str, Upstream]:
        for name in upstreams:
            if not _UPSTREAM_NAME.match(name):
                raise ValueError(
                    f"upstream name {name!r} must be lowercase letters, digits and dashes"
                )
        return upstreams


def load(path: Path) -> Config:
    return Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
