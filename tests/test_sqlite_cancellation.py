"""Cancellation regression through the real checkpoint and execution ledger APIs.

Each controlled SQLite fault runs in its own bounded process: an orphaned
non-daemon connection worker must fail this test, not hang pytest itself.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time

import pytest

from qianzhi_harness import (
    OperationKey, OperationRecoveryRequired, SqliteAgentStore,
    SqliteExecutionLedger, bind_operation,
)


@pytest.mark.parametrize("phase", [
    "open-store", "open-idle", "open-schema", "open-ledger", "connect-error",
    "query", "insert", "commit", "close",
])
def test_sqlite_cancel_workers_exit(tmp_path, phase):
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), phase, str(tmp_path)],
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "worker_cleanup=0 thread_errors=0" in result.stdout


async def exercise(phase: str, directory: Path):
    store = SqliteAgentStore(directory / "snapshot.sqlite")
    ledger = SqliteExecutionLedger(directory / "ledger.sqlite")
    sibling = SqliteAgentStore(directory / "other.sqlite")
    await store.setup()
    await ledger.setup()
    await sibling.setup()
    binding = bind_operation(
        OperationKey("synthetic", "one"), tool="example", revision="1",
        arguments={"value": 1},
    )

    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    opened = asyncio.Event()
    blocked = threading.Event()
    release = threading.Event()
    connect = sqlite3.connect

    def gate():
        if blocked.is_set():
            return False
        blocked.set()
        loop.call_soon_threadsafe(entered.set)
        if not release.wait(8):
            raise RuntimeError("test worker was not released")
        return True

    class ControlledConnection(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            cursor = super().execute(sql, *args, **kwargs)
            if phase == "query" and "SELECT checkpoint_id FROM qz_agent_thread_latest" in sql:
                gate()
            if phase == "insert" and "INSERT INTO qz_operation_ledger" in sql:
                gate()
            return cursor

        def commit(self):
            super().commit()
            if phase == "commit":
                gate()

        def close(self):
            if phase == "close":
                gate()
            super().close()

    def controlled_connect(*args, **kwargs):
        gated = False
        if phase.startswith("open-") or phase == "connect-error":
            gated = gate()
        db = connect(*args, factory=ControlledConnection, **kwargs)
        if phase == "open-idle" and gated:
            loop.call_soon_threadsafe(opened.set)
        return db

    sqlite3.connect = controlled_connect
    task = None
    try:
        if phase == "open-schema":
            action = SqliteAgentStore(directory / "new.sqlite").setup()
        elif phase in {"open-ledger", "insert", "commit"}:
            action = ledger.claim(binding)
        elif phase == "connect-error":
            action = SqliteAgentStore(directory / "missing-parent" / "db").load_latest("s")
        else:
            action = store.load_latest("s")
        task = asyncio.create_task(action)
        try:
            await asyncio.wait_for(entered.wait(), 5)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            early_done = task.done()
            # A separate connection should still complete while cleanup waits.
            assert await asyncio.wait_for(sibling.load_latest("other"), 4) is None
        finally:
            release.set()
        if phase == "open-idle":
            # Let the driver deliver the cancelled connection future while the
            # event loop still runs: the old path leaves an idle worker.
            await asyncio.wait_for(opened.wait(), 5)
            await asyncio.sleep(0.1)
        try:
            await asyncio.wait_for(task, 5)
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError("cancelled store operation unexpectedly returned")
        assert not early_done, f"{phase}: cancellation returned before worker cleanup"
    finally:
        release.set()
        sqlite3.connect = connect
        if task is not None and not task.done():
            task.cancel()
            try:
                await asyncio.wait_for(task, 5)
            except asyncio.CancelledError:
                pass

    # A task cancelled before commit must roll back; a commit already performed
    # remains an in-flight claim, with no permission for automatic replay.
    db = connect(ledger.db_path, timeout=0.5)
    try:
        rows = db.execute("SELECT status FROM qz_operation_ledger").fetchall()
    finally:
        db.close()
    if phase == "commit":
        assert rows == [("in_flight",)]
        with pytest.raises(OperationRecoveryRequired):
            await ledger.claim(binding)
    else:
        assert rows == []
    assert await store.load_latest("s") is None


def child(phase, directory):
    original_threads = set(threading.enumerate())
    thread_errors = []
    original_hook = threading.excepthook

    def thread_hook(args):
        thread_errors.append(args.exc_type.__name__)
        original_hook(args)

    threading.excepthook = thread_hook
    code = 0
    try:
        asyncio.run(exercise(phase, directory))
    except BaseException:
        import traceback
        traceback.print_exc()
        code = 1
    # 'close' enqueues the worker stop sentinel. Allow its normal thread
    # exit, but never leave a failed regression waiting forever.
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        workers = [t for t in threading.enumerate() if t not in original_threads]
        if not workers:
            break
        for thread in workers:
            thread.join(0.02)
    workers = [t for t in threading.enumerate() if t not in original_threads]
    print(f"phase={phase} worker_cleanup={len(workers)} thread_errors={len(thread_errors)}", flush=True)
    if workers or thread_errors:
        os._exit(2)
    return code


if __name__ == "__main__":
    raise SystemExit(child(sys.argv[1], Path(sys.argv[2])))