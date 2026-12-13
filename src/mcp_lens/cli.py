import argparse
from pathlib import Path

import uvicorn

from mcp_lens import config
from mcp_lens.gateway import build_app


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="mcp-lens",
        description="Run an MCP gateway that isolates failing tool servers and rehearses outages.",
    )
    parser.add_argument("-c", "--config", type=Path, default=Path("lens.yaml"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    try:
        cfg = config.load(args.config)
        targets = {name: upstream.target() for name, upstream in cfg.upstreams.items()}
        timeouts = {
            name: upstream.timeout_seconds
            for name, upstream in cfg.upstreams.items()
            if upstream.timeout_seconds is not None
        }
        app = build_app(targets, cfg.agents, host=args.host, timeouts=timeouts, faults=cfg.faults)
    except (OSError, ValueError) as error:
        parser.error(f"{args.config}: {error}")

    # stdout carries the audit trail and nothing else; uvicorn logs stay on stderr.
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)
