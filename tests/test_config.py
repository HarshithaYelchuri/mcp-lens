import pytest
from mcp import StdioServerParameters
from pydantic import ValidationError

from mcp_warden.config import Config, load


def test_loads_stdio_and_http_upstreams(tmp_path):
    path = tmp_path / "warden.yaml"
    path.write_text(
        """
upstreams:
  files:
    command: npx
    args: ["-y", "@modelcontextprotocol/server-filesystem", "."]
  search:
    url: http://localhost:9000/mcp
"""
    )

    cfg = load(path)

    assert cfg.upstreams["files"].target() == StdioServerParameters(
        command="npx", args=["-y", "@modelcontextprotocol/server-filesystem", "."]
    )
    assert cfg.upstreams["search"].target() == "http://localhost:9000/mcp"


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
        Config.model_validate({"upstreams": {"files": upstream}})


@pytest.mark.parametrize("name", ["my_files", "a__b", "Files", "-files", ""])
def test_rejects_upstream_name_that_is_not_prefix_safe(name):
    with pytest.raises(ValidationError):
        Config.model_validate({"upstreams": {name: {"url": "http://localhost:9000/mcp"}}})
