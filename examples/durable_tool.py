"""Run a local durable Python tool with a verified synthetic SQLite receipt."""
from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel

from qianzhi_harness import (
    OperationKey,
    OperationReceipt,
    SqliteExecutionLedger,
    ToolScope,
    durable_tool,
)


class Args(BaseModel):
    amount: int


async def main() -> None:
    with TemporaryDirectory(prefix="qianzhi-ledger-example-") as temp:
        directory = Path(temp)
        ledger = SqliteExecutionLedger(directory / "ledger.db")
        await ledger.setup()
        # The authenticated host assigned this business ID, independent of the
        # model/tool-call ID. The example grants only this one synthetic action.
        operation = OperationKey("example-principal", "invoice-draft-01")

        async def execute(args, scope, binding):
            with sqlite3.connect(directory / "downstream.db") as db:
                db.execute("CREATE TABLE IF NOT EXISTS drafts(id INTEGER PRIMARY KEY, amount INTEGER)")
                cur = db.execute("INSERT INTO drafts(amount) VALUES(?)", (args["amount"],))
                receipt_id = str(cur.lastrowid)
                db.commit()
            return OperationReceipt(binding, receipt_id, "draft stored")

        tool = durable_tool(
            name="store_draft", description="Create a synthetic draft",
            revision="1", args_schema=Args, ledger=ledger,
            identify=lambda args, scope: operation,
            authorize=lambda binding, args, scope: binding.key == operation and args["amount"] == 42,
            execute=execute,
        )
        assert await tool.ainvoke({"amount": 42}, scope=ToolScope("call1")) == "draft stored"
        assert await tool.ainvoke({"amount": 42}, scope=ToolScope("call2")) == "draft stored"
        with sqlite3.connect(directory / "downstream.db") as db:
            count = db.execute("SELECT count(*) FROM drafts").fetchone()[0]
        assert count == 1
        print(f"Verified durable receipt; actual writes: {count}")


if __name__ == "__main__":
    asyncio.run(main())
