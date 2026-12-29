"""Bounded retry for idempotent SQLite schema initialization only.

SQLite can return BUSY/LOCKED while two processes switch a new database to
WAL or create schema objects, even with a busy timeout. Reopening and
retrying the idempotent schema script is safe. Never use this helper to
replay model/tool calls, decisions, business operations, or non-idempotent
migrations.
"""
from __future__ import annotations

import asyncio
import math
import sqlite3
from pathlib import Path

from qianzhi_harness.engine.sqlite_connection import sqlite_connection


async def setup_sqlite_schema(
    path: Path,
    ddl: str,
    *,
    attempts: int = 6,
    busy_timeout_s: float = 0.5,
) -> None:
    if type(attempts) is not int or attempts < 1 or not math.isfinite(busy_timeout_s) or busy_timeout_s <= 0:
        raise ValueError("SQLite setup retry limits must be positive")
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(attempts):
        try:
            async with sqlite_connection(path, timeout=busy_timeout_s) as db:
                await db.executescript(ddl)
                await db.commit()
            return
        except sqlite3.OperationalError as exc:
            code = getattr(exc, "sqlite_errorcode", None)
            # Extended SQLite error codes preserve the primary low byte.
            if (
                type(code) is not int
                or code & 0xff not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
                or attempt + 1 == attempts
            ):
                raise
            await asyncio.sleep(min(0.05 * 2**attempt, 0.4))
