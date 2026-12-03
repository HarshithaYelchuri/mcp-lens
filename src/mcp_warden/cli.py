import argparse
from pathlib import Path

import uvicorn

from mcp_warden import config
from mcp_warden.gateway import build_server


def main() -> None:
    parser = argparse.ArgumentParser(prog="mcp-warden", description="Run the MCP security gateway.")
    parser.add_argument("-c", "--config", type=Path, default=Path("warden.yaml"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    cfg = config.load(args.config)
    server = build_server({name: upstream.target() for name, upstream in cfg.upstreams.items()})
    uvicorn.run(server.streamable_http_app(host=args.host), host=args.host, port=args.port)
