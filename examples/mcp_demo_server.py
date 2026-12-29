"""Synthetic local MCP server: no external services or credentials."""

from __future__ import annotations

import argparse
import asyncio
import os

from mcp.server.fastmcp import FastMCP

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int)
args = parser.parse_args()
server = FastMCP("synthetic", host="127.0.0.1", port=args.port or 8000, json_response=True)


@server.tool()
async def echo(value: str) -> dict[str, str]:
    """Echo a synthetic string."""
    return {"echo": value}


@server.tool()
async def hidden() -> str:
    return "hidden"


@server.tool()
async def fail() -> str:
    raise ValueError("synthetic failure")


@server.tool()
async def slow(seconds: float = 5) -> str:
    await asyncio.sleep(seconds)
    return "completed"


@server.tool()
async def probe() -> dict[str, str | int | bool]:
    return {
        "pid": os.getpid(),
        "configured": os.environ.get("MCP_TEST_SECRET", ""),
        "unrelated": "MCP_UNRELATED_SECRET" in os.environ,
    }


server.run(transport="streamable-http" if args.port else "stdio")
