import argparse
from pathlib import Path

import uvicorn

from mcp_warden import config
from mcp_warden.gateway import build_app


def main() -> None:
    parser = argparse.ArgumentParser(prog="mcp-warden", description="Run the MCP security gateway.")
    parser.add_argument("-c", "--config", type=Path, default=Path("warden.yaml"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    try:
        cfg = config.load(args.config)
        targets = {name: upstream.target() for name, upstream in cfg.upstreams.items()}
        app = build_app(targets, cfg.agents, host=args.host)
    except (OSError, ValueError) as error:
        parser.error(f"{args.config}: {error}")

    # stdout carries the audit trail and nothing else; uvicorn logs stay on stderr.
    uvicorn.run(app, host=args.host, port=args.port, access_log=False)
