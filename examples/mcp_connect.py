"""Run after installing qianzhi-harness[mcp]; no external model required."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from qianzhi_harness.engine.middleware import ToolScope
from qianzhi_harness.mcp import MCPConnector, MCPServerConfig


async def main() -> None:
    server = MCPServerConfig(
        namespace="demo",
        command=sys.executable,
        args=(str(Path(__file__).with_name("mcp_demo_server.py").resolve()),),
        allowed_tools=frozenset({"echo"}),
    )
    async with MCPConnector([server]) as connector:
        # connector.tools can also be passed directly to run_react(tools=...).
        result = await connector.tools[0].ainvoke({"value": "hello"}, scope=ToolScope(tool_call_id="demo-1"))
        print(result.content)


if __name__ == "__main__":
    asyncio.run(main())
