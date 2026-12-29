"""Optional PostgreSQL operation ledger using host-provided psycopg leases."""
from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Any

from qianzhi_harness.ledger import (
    OperationBinding,
    OperationConflict,
    OperationReceipt,
    OperationRecoveryRequired,
)

__all__ = ["PostgresExecutionLedger"]

_DDL = """
CREATE TABLE IF NOT EXISTS qz_operation_ledger (
    scope text NOT NULL,
    operation_id text NOT NULL,
    tool text NOT NULL,
    revision text NOT NULL,
    request_sha256 text NOT NULL,
    status text NOT NULL CHECK(status IN ('in_flight','completed')),
    receipt_id text,
    result text,
    created_at timestamptz NOT NULL DEFAULT now(),
    completed_at timestamptz,
    PRIMARY KEY(scope,operation_id),
    CHECK ((status='in_flight' AND receipt_id IS NULL AND result IS NULL)
        OR (status='completed' AND receipt_id IS NOT NULL AND result IS NOT NULL))
)
"""


class PostgresExecutionLedger:
    """A durable PostgreSQL implementation of the operation ledger contract.

    Supply a trusted async connection context-manager factory, e.g. a
    configured psycopg pool's connection method. Every lease must exclusively
    own an idle autocommit connection with dict_row and the same host-selected
    schema. An outer transaction would defer the claim commit and is refused.
    No retry lease, automatic failover fencing, external transaction, or
    exactly-once guarantee is provided. The host owns identity and receipt
    reconciliation, database permissions, retention, and primary fencing.
    """

    def __init__(self, connection_factory: Callable[[], AbstractAsyncContextManager[Any]]) -> None:
        if not callable(connection_factory):
            raise TypeError("PostgreSQL ledger requires a trusted connection factory")
        self._factory = connection_factory

    @asynccontextmanager
    async def _connection(self) -> AsyncIterator[Any]:
        from psycopg.rows import dict_row

        async with self._factory() as conn:
            status = getattr(getattr(conn, "info", None), "transaction_status", None)
            if getattr(conn, "autocommit", None) is not True or status is None or int(status) != 0:
                raise OperationRecoveryRequired("PostgreSQL ledger requires an exclusive idle autocommit connection")
            if getattr(conn, "row_factory", None) is not dict_row:
                raise OperationRecoveryRequired("PostgreSQL ledger requires psycopg dict_row")
            yield conn

    async def setup(self) -> None:
        async with self._connection() as conn, conn.transaction():
            await conn.execute("SET LOCAL lock_timeout = '5s'")
            # Serialize idempotent schema setup in the current database/schema;
            # not a distributed lease or business-operation lock.
            await conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended('qianzhi-operation-ledger-v1:' || current_schema(),0))",
            )
            await conn.execute(_DDL)

    @staticmethod
    async def _lookup(conn, binding: OperationBinding, *, lock: bool = False) -> Any:
        if type(binding) is not OperationBinding:
            raise TypeError("Expected OperationBinding")
        query = (
            "SELECT tool,revision,request_sha256,status,receipt_id,result "
            "FROM qz_operation_ledger WHERE scope=%s AND operation_id=%s"
        )
        if lock:
            query += " FOR UPDATE"
        row = await (await conn.execute(query, (binding.key.scope, binding.key.operation_id))).fetchone()
        if row is not None and (row["tool"], row["revision"], row["request_sha256"]) != (
            binding.tool, binding.revision, binding.request_sha256,
        ):
            raise OperationConflict("Operation ID already binds a different request")
        return row

    async def claim(self, binding: OperationBinding) -> OperationReceipt | None:
        if type(binding) is not OperationBinding:
            raise TypeError("Expected OperationBinding")
        async with self._connection() as conn, conn.transaction():
            await conn.execute("SET LOCAL synchronous_commit = on")
            inserted = await (await conn.execute(
                "INSERT INTO qz_operation_ledger(scope,operation_id,tool,revision,request_sha256,status) "
                "VALUES(%s,%s,%s,%s,%s,'in_flight') "
                "ON CONFLICT(scope,operation_id) DO NOTHING RETURNING operation_id",
                (binding.key.scope,binding.key.operation_id,binding.tool,binding.revision,binding.request_sha256),
            )).fetchone()
            if inserted is not None:
                # The transaction context commits before the caller can dispatch.
                return None
            row = await self._lookup(conn,binding,lock=True)
            if row is None:
                raise OperationConflict("Conflicting operation disappeared; no dispatch")
            if row["status"] != "completed":
                raise OperationRecoveryRequired("Operation unknown or still running; no automatic replay")
            return OperationReceipt(binding,row["receipt_id"],row["result"])

    async def record_receipt(self, binding: OperationBinding, receipt: OperationReceipt) -> None:
        if type(receipt) is not OperationReceipt or receipt.binding != binding:
            raise OperationConflict("Receipt is not bound to the claimed operation")
        async with self._connection() as conn, conn.transaction():
            await conn.execute("SET LOCAL synchronous_commit = on")
            row = await self._lookup(conn,binding,lock=True)
            if row is None:
                raise OperationConflict("No claimed operation exists")
            if row["status"] == "completed":
                if (row["receipt_id"],row["result"]) != (receipt.receipt_id,receipt.result):
                    raise OperationConflict("Operation already has a different receipt")
                return
            updated = await (await conn.execute(
                "UPDATE qz_operation_ledger SET status='completed',receipt_id=%s,result=%s,completed_at=now() "
                "WHERE scope=%s AND operation_id=%s AND status='in_flight' RETURNING status",
                (receipt.receipt_id,receipt.result,binding.key.scope,binding.key.operation_id),
            )).fetchone()
            if updated is None or updated["status"] != "completed":
                raise OperationRecoveryRequired("Receipt was not persisted")

    async def reconcile(
        self,binding: OperationBinding,*,
        lookup_receipt: Callable[[OperationBinding],Awaitable[OperationReceipt | None]],
    ) -> bool:
        """Resolve only against an authoritative, host-authorized external receipt."""
        async with self._connection() as conn:
            row = await self._lookup(conn,binding)
            if row is None:
                raise OperationConflict("No claimed operation exists")
            if row["status"] == "completed":
                return True
        receipt = await lookup_receipt(binding)
        if receipt is None:
            return False
        await self.record_receipt(binding,receipt)
        return True
