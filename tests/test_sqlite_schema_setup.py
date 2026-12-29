"""Real SQLite startup contention regression for two concurrent processes."""
from __future__ import annotations

import asyncio
import sqlite3
import sys
from pathlib import Path

import pytest

from qianzhi_harness import SqliteAgentStore, SqliteExecutionLedger
from qianzhi_harness.engine.sqlite_setup import setup_sqlite_schema


@pytest.mark.parametrize("index", range(5))
async def test_concurrent_cold_store_setup(tmp_path, index):
    directory = tmp_path / str(index)
    directory.mkdir()
    cmd = [sys.executable, str(Path(__file__).resolve()), str(directory)]
    workers = [await asyncio.create_subprocess_exec(*cmd) for _ in range(2)]
    try:
        exits = await asyncio.wait_for(asyncio.gather(*(worker.wait() for worker in workers)), 20)
        assert exits == [0, 0]
        assert (directory / "snapshot.sqlite").exists()
        assert (directory / "ledger.sqlite").exists()
        for path, table in [
            (directory / "snapshot.sqlite", "qz_agent_snapshots"),
            (directory / "ledger.sqlite", "qz_operation_ledger"),
        ]:
            with sqlite3.connect(path) as db:
                assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
                assert db.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0
    finally:
        for worker in workers:
            if worker.returncode is None:
                worker.kill()
                await asyncio.wait_for(worker.wait(), 5)


async def test_actual_lock_released_during_retry_and_bounded_exhaustion(tmp_path):
    path=tmp_path/"locked.sqlite"
    db=sqlite3.connect(path, timeout=0.01)
    db.execute("CREATE TABLE original(x)")
    db.execute("BEGIN EXCLUSIVE")
    try:
        with pytest.raises(sqlite3.OperationalError) as raised:
            await setup_sqlite_schema(path,"CREATE TABLE IF NOT EXISTS example(x);",attempts=2,busy_timeout_s=0.01)
        assert raised.value.sqlite_errorcode & 0xff in (sqlite3.SQLITE_BUSY,sqlite3.SQLITE_LOCKED)
        assert db.execute("SELECT count(*) FROM sqlite_master WHERE name='example'").fetchone()[0] == 0
        async def release():
            await asyncio.sleep(0.13)
            db.rollback()
        task=asyncio.create_task(release())
        await setup_sqlite_schema(path,"PRAGMA journal_mode=WAL; CREATE TABLE IF NOT EXISTS example(x);",
                                  attempts=6,busy_timeout_s=0.01)
        await task
        assert db.execute("SELECT count(*) FROM sqlite_master WHERE name='example'").fetchone()[0] == 1
    finally:
        db.close()


async def test_non_lock_schema_error_not_retried(tmp_path):
    with pytest.raises(sqlite3.OperationalError) as raised:
        await setup_sqlite_schema(tmp_path/"invalid.sqlite","NOT VALID SQL;",attempts=2,busy_timeout_s=0.01)
    assert raised.value.sqlite_errorcode & 0xff not in (sqlite3.SQLITE_BUSY,sqlite3.SQLITE_LOCKED)


async def worker(directory):
    await SqliteAgentStore(directory/"snapshot.sqlite").setup()
    await SqliteExecutionLedger(directory/"ledger.sqlite").setup()


if __name__=="__main__":
    asyncio.run(worker(Path(sys.argv[1])))
