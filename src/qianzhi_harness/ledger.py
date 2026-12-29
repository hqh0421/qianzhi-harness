"""Opt-in durable host-authorized tool execution.

Pluggable operation ledgers are not distributed transactions or authorization servers.
The host binds business operation identity, scope, revision and authorization.
Unknown external effects never automatically replay. Trusted host code may
reconcile an in-flight operation against an authoritative external receipt.
"""
from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import aiosqlite
from pydantic import BaseModel

from qianzhi_harness.engine.middleware import ToolScope
from qianzhi_harness.engine.sqlite_connection import sqlite_connection
from qianzhi_harness.engine.sqlite_setup import setup_sqlite_schema
from qianzhi_harness.engine.tools import HostTool, _json_value

__all__ = [
    "ExecutionLedger",
    "OperationBinding",
    "OperationConflict",
    "OperationDenied",
    "OperationError",
    "OperationKey",
    "OperationReceipt",
    "OperationRecoveryRequired",
    "SqliteExecutionLedger",
    "bind_operation",
    "durable_tool",
]

_MAX_ARGS_BYTES = 1024 * 1024
_MAX_RESULT_BYTES = 256 * 1024


class OperationError(RuntimeError):
    pass


class OperationDenied(OperationError):
    """The host denied execution or receipt disclosure."""


class OperationConflict(OperationError):
    """An operation already binds a different request or receipt."""


class OperationRecoveryRequired(OperationError):
    """The operation lacks a committed receipt; do not replay."""


def _identifier(value: str) -> None:
    if (
        type(value) is not str or not value.strip() or len(value) > 256
        or any(ord(char) < 32 for char in value)
    ):
        raise ValueError("Invalid operation identifier")


@dataclass(frozen=True)
class OperationKey:
    """Host-authoritative tenant/principal scope and stable business operation ID."""

    scope: str
    operation_id: str

    def __post_init__(self) -> None:
        _identifier(self.scope)
        _identifier(self.operation_id)


@dataclass(frozen=True)
class OperationBinding:
    key: OperationKey
    tool: str
    revision: str
    request_sha256: str

    def __post_init__(self) -> None:
        if type(self.key) is not OperationKey:
            raise TypeError("Expected OperationKey")
        _identifier(self.tool)
        _identifier(self.revision)
        if (
            type(self.request_sha256) is not str or len(self.request_sha256) != 64
            or any(char not in "0123456789abcdef" for char in self.request_sha256)
        ):
            raise ValueError("Invalid operation request digest")


@dataclass(frozen=True)
class OperationReceipt:
    """Host-verified receipt with bounded safe-to-persist model result."""

    binding: OperationBinding
    receipt_id: str
    result: str

    def __post_init__(self) -> None:
        if type(self.binding) is not OperationBinding:
            raise TypeError("Expected OperationBinding")
        _identifier(self.receipt_id)
        if type(self.result) is not str or len(self.result.encode("utf-8")) > _MAX_RESULT_BYTES:
            raise ValueError("Receipt result must be bounded text")


@runtime_checkable
class ExecutionLedger(Protocol):
    """Trusted host-side persistence contract for atomic claims and receipts.

    Claim returns None only after durably acquiring a new operation. A
    completed bound receipt may be returned; an uncertain operation must
    raise OperationRecoveryRequired. Implementations must never auto-replay.
    Custom ledgers are trusted host integrations, not model-provided objects.
    """

    async def setup(self) -> None: ...

    async def claim(self, binding: OperationBinding) -> OperationReceipt | None: ...

    async def record_receipt(self, binding: OperationBinding, receipt: OperationReceipt) -> None: ...

    async def reconcile(
        self, binding: OperationBinding, *,
        lookup_receipt: Callable[[OperationBinding], Awaitable[OperationReceipt | None]],
    ) -> bool: ...


def bind_operation(
    key: OperationKey, *, tool: str, revision: str, arguments: dict[str, Any],
) -> OperationBinding:
    """Digest normalized host-validated arguments, without storing raw arguments."""
    try:
        valid = type(arguments) is dict and _json_value(arguments)
    except RecursionError:
        valid = False
    if not valid:
        raise ValueError("Expected normalized finite JSON object arguments")
    wire = json.dumps(arguments, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    encoded = wire.encode("utf-8")
    if len(encoded) > _MAX_ARGS_BYTES:
        raise ValueError("Operation arguments exceed byte limit")
    return OperationBinding(key, tool, revision, hashlib.sha256(encoded).hexdigest())


_DDL = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS qz_operation_ledger (
    scope TEXT NOT NULL,
    operation_id TEXT NOT NULL,
    tool TEXT NOT NULL,
    revision TEXT NOT NULL,
    request_sha256 TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('in_flight','completed')),
    receipt_id TEXT,
    result TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    completed_at TEXT,
    PRIMARY KEY(scope,operation_id),
    CHECK ((status='in_flight' AND receipt_id IS NULL AND result IS NULL)
        OR (status='completed' AND receipt_id IS NOT NULL AND result IS NOT NULL))
);
"""


class SqliteExecutionLedger:
    """Atomic claim and receipt storage, with no expiry/retry lease.

    All processes must use the same trusted database and scope mapping.
    Process death leaves an in-flight entry indefinitely. File permissions,
    privacy/retention and sensitive result handling are host responsibilities.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) == ":memory:":
            raise ValueError("Execution ledger requires persistent SQLite")

    async def setup(self) -> None:
        await setup_sqlite_schema(self.db_path, _DDL)

    @staticmethod
    async def _lookup(db: aiosqlite.Connection, binding: OperationBinding) -> Any:
        if type(binding) is not OperationBinding:
            raise TypeError("Expected OperationBinding")
        async with db.execute(
            "SELECT tool,revision,request_sha256,status,receipt_id,result "
            "FROM qz_operation_ledger WHERE scope=? AND operation_id=?",
            (binding.key.scope, binding.key.operation_id),
        ) as cur:
            row = await cur.fetchone()
        if row is not None and tuple(row[:3]) != (binding.tool, binding.revision, binding.request_sha256):
            raise OperationConflict("Operation ID already binds a different request")
        return row

    async def claim(self, binding: OperationBinding) -> OperationReceipt | None:
        """Atomic host-only claim. None permits dispatch, a receipt prevents dispatch."""
        async with sqlite_connection(self.db_path) as db:
            await db.execute("PRAGMA synchronous=FULL")
            await db.execute("BEGIN IMMEDIATE")
            row = await self._lookup(db, binding)
            if row is not None:
                if row[3] != "completed":
                    raise OperationRecoveryRequired("Operation unknown or still running; no automatic replay")
                return OperationReceipt(binding, row[4], row[5])
            cursor = await db.execute(
                "INSERT INTO qz_operation_ledger(scope,operation_id,tool,revision,request_sha256,status) "
                "VALUES(?,?,?,?,?,'in_flight')",
                (binding.key.scope, binding.key.operation_id, binding.tool,
                 binding.revision, binding.request_sha256),
            )
            if cursor.rowcount != 1:
                raise OperationConflict("Operation claim was not persisted")
            await db.commit()
            return None

    async def record_receipt(self, binding: OperationBinding, receipt: OperationReceipt) -> None:
        if type(receipt) is not OperationReceipt or receipt.binding != binding:
            raise OperationConflict("Receipt is not bound to the claimed operation")
        async with sqlite_connection(self.db_path) as db:
            await db.execute("PRAGMA synchronous=FULL")
            await db.execute("BEGIN IMMEDIATE")
            row = await self._lookup(db, binding)
            if row is None:
                raise OperationConflict("No claimed operation exists")
            if row[3] == "completed":
                if (row[4], row[5]) != (receipt.receipt_id, receipt.result):
                    raise OperationConflict("Operation already has a different receipt")
                return
            cursor = await db.execute(
                "UPDATE qz_operation_ledger SET status='completed',receipt_id=?,result=?,"
                "completed_at=datetime('now') WHERE scope=? AND operation_id=? AND status='in_flight'",
                (receipt.receipt_id, receipt.result, binding.key.scope, binding.key.operation_id),
            )
            if cursor.rowcount != 1:
                raise OperationRecoveryRequired("Receipt was not persisted")
            await db.commit()

    async def reconcile(
        self,
        binding: OperationBinding,
        *,
        lookup_receipt: Callable[[OperationBinding], Awaitable[OperationReceipt | None]],
    ) -> bool:
        """Host-only authoritative lookup: never execute or reset an operation.

        Resolver must verify identity, request, committed state and authorization
        against the actual downstream service. No receipt leaves it in flight.
        Host must coordinate any live worker before reconciliation. Do not
        expose this API or arbitrary endpoint selection to the model.
        """
        async with sqlite_connection(self.db_path) as db:
            row = await self._lookup(db, binding)
            if row is None:
                raise OperationConflict("No claimed operation exists")
            if row[3] == "completed":
                return True
        receipt = await lookup_receipt(binding)
        if receipt is None:
            return False
        await self.record_receipt(binding, receipt)
        return True


async def _resolve(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


def durable_tool(
    *,
    name: str,
    revision: str,
    description: str,
    args_schema: type[BaseModel] | None,
    ledger: ExecutionLedger,
    identify: Callable[[dict[str, Any], ToolScope], OperationKey | Awaitable[OperationKey]],
    authorize: Callable[[OperationBinding, dict[str, Any], ToolScope], bool | Awaitable[bool]],
    execute: Callable[[dict[str, Any], ToolScope, OperationBinding], Awaitable[OperationReceipt]],
    timeout_s: float | None = None,
) -> HostTool:
    """Attach the operation ledger to the ordinary validated tool dispatch.

    Identity must come from host context and authoritative business records,
    not model correlation IDs. Authorization checks cover execution and
    receipt disclosure, including cached receipts. Approval may suspend before
    claiming. The handler must return a verified committed receipt; exceptions,
    timeouts, cancellation or death leave the claim unknown. No automatic
    retry, external exactly-once or rollback guarantee.
    """
    _identifier(name)
    _identifier(revision)
    if not isinstance(ledger, ExecutionLedger):
        raise TypeError("Expected a trusted ExecutionLedger adapter")
    if not all(callable(fn) for fn in (identify, authorize, execute)):
        raise TypeError("Durable tool requires trusted identify, authorize and execute callbacks")

    async def invoke(arguments: dict[str, Any], scope: ToolScope) -> str:
        arguments = deepcopy(arguments)
        key = await _resolve(identify(deepcopy(arguments), scope))
        binding = bind_operation(key, tool=name, revision=revision, arguments=arguments)

        async def check() -> None:
            if await _resolve(authorize(binding, deepcopy(arguments), scope)) is not True:
                raise OperationDenied("Host did not authorize this operation")

        await check()
        existing = await ledger.claim(binding)
        await check()
        if existing is not None:
            if type(existing) is not OperationReceipt or existing.binding != binding:
                raise OperationConflict("Ledger returned a receipt bound to another operation")
            return existing.result
        receipt = await execute(deepcopy(arguments), scope, binding)
        if type(receipt) is not OperationReceipt or receipt.binding != binding:
            raise OperationConflict("Receipt is not bound to the claimed operation")
        await ledger.record_receipt(binding, receipt)
        await check()
        return receipt.result

    return HostTool(
        name=name, description=description, args_schema=args_schema,
        coroutine=invoke, timeout_s=timeout_s,
    )
