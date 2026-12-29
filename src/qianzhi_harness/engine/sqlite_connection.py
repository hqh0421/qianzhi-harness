"""Cancellation-safe ownership of an aiosqlite connection.

Cancelling an await of a queued SQLite operation does not stop the driver
thread or undo a commit. Complete acquisition/close before returning
cancellation, so a lost connection or a closing event loop cannot strand
queued work. No business operation is shielded, retried or replayed.
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, TypeVar

import aiosqlite

_T = TypeVar("_T")


async def _settle(awaitable: Awaitable[_T]) -> tuple[_T, asyncio.CancelledError | None]:
    # The task must remain owned and awaited even if the caller is cancelled
    # repeatedly. shield() alone would abandon the result on cancellation.
    task = asyncio.ensure_future(awaitable)
    cancellation = None
    while True:
        try:
            value = await asyncio.shield(task)
            return value, cancellation
        except asyncio.CancelledError as exc:
            if task.cancelled():
                # A child cancelled independently cannot be waited on further.
                raise
            if cancellation is None:
                cancellation = exc
        except Exception as exc:
            if cancellation is not None:
                raise cancellation from exc
            raise


@asynccontextmanager
async def sqlite_connection(path: Path, **kwargs: Any) -> AsyncIterator[aiosqlite.Connection]:
    """Keep ownership across cancellation during connection open and close.

    Closing waits for previously queued SQLite operations and rolls back
    uncommitted transactions, but cannot undo a commit already executed.
    This cleanup is cooperative: it waits for the driver's queued operation,
    not a promise to forcibly interrupt a blocked SQLite/OS operation.
    """
    db, cancelled = await _settle(aiosqlite.connect(path, **kwargs))
    try:
        if cancelled is not None:
            # No user operation should begin after a cancelled acquisition.
            raise cancelled
        yield db
    finally:
        _, close_cancelled = await _settle(db.close())
        if close_cancelled is not None:
            raise close_cancelled