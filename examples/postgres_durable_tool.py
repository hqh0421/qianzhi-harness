"""Demonstrate the PostgreSQL durable-tool adapter in a disposable local DB.

Requires the postgres extra and QIANZHI_TEST_PG_DSN pointing at the dedicated
harness_approval_qa loopback database. This example creates and removes only
its randomly named demonstration schema; never run it against production.
"""
from __future__ import annotations

import asyncio
import os
import uuid
from contextlib import asynccontextmanager

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row

from qianzhi_harness import OperationKey, OperationReceipt, PostgresExecutionLedger, ToolScope, durable_tool


async def main() -> None:
    dsn = os.environ.get("QIANZHI_TEST_PG_DSN")
    if not dsn or os.environ.get("QIANZHI_TEST_PG_CONFIRM") != "DISPOSABLE-HARNESS-PG-ONLY":
        raise RuntimeError("Provide an explicitly confirmed disposable harness_approval_qa database")
    parts = conninfo_to_dict(dsn)
    if parts.get("host") != "127.0.0.1" or parts.get("dbname") != "harness_approval_qa":
        raise RuntimeError("Only the dedicated loopback harness_approval_qa database is allowed")
    schema = "harness_demo_" + uuid.uuid4().hex
    async with await psycopg.AsyncConnection.connect(dsn, autocommit=True, row_factory=dict_row) as admin:
        await admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            @asynccontextmanager
            async def connection():
                async with await psycopg.AsyncConnection.connect(dsn, autocommit=True, row_factory=dict_row) as conn:
                    await conn.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
                    yield conn

            ledger = PostgresExecutionLedger(connection)
            await ledger.setup()
            async with connection() as conn:
                await conn.execute("CREATE TABLE drafts (id bigserial PRIMARY KEY)")
            key = OperationKey("demo-principal", "local-draft-01")

            async def execute(args, scope, binding):
                # A distinct committed downstream transaction, not the ledger transaction.
                async with connection() as conn:
                    row = await (await conn.execute("INSERT INTO drafts DEFAULT VALUES RETURNING id")).fetchone()
                return OperationReceipt(binding, str(row["id"]), "draft stored")

            tool = durable_tool(
                name="store_draft", revision="1", description="Synthetic local draft",
                args_schema=None, ledger=ledger, identify=lambda *_: key,
                authorize=lambda binding, *_: binding.key == key, execute=execute,
            )
            assert await tool.ainvoke({}, scope=ToolScope("call1")) == "draft stored"
            assert await tool.ainvoke({}, scope=ToolScope("call2")) == "draft stored"
            async with connection() as conn:
                total = (await (await conn.execute("SELECT count(*) AS total FROM drafts")).fetchone())["total"]
            assert total == 1
            print(f"Verified PostgreSQL durable receipt; actual writes: {total}")
        finally:
            await admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


if __name__ == "__main__":
    asyncio.run(main())
