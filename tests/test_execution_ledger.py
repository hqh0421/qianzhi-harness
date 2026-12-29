"""Durable tool boundary: real SQLite, direct tool and AgentLoop fault paths."""
from __future__ import annotations

import asyncio
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest
from pydantic import BaseModel

from qianzhi_harness import (
    AIMessage,
    ChatModelBase,
    HumanMessage,
    OperationBinding,
    OperationConflict,
    OperationDenied,
    OperationKey,
    OperationReceipt,
    OperationRecoveryRequired,
    SqliteAgentStore,
    SqliteExecutionLedger,
    ToolScope,
    bind_operation,
    create_harness_loop,
    durable_tool,
    request_approval,
)

KEY = OperationKey("synthetic-principal", "business-1")
NAME = "external_write"
SCOPE = ToolScope("untrusted-model-id", {})


class Args(BaseModel):
    amount: int


def make_tool(ledger, execute, *, authorize=lambda *_: True, key=KEY, revision="1", timeout_s=None):
    return durable_tool(
        name=NAME, revision=revision, description="Synthetic write",
        args_schema=Args, ledger=ledger, identify=lambda *_: key, authorize=authorize,
        execute=execute, timeout_s=timeout_s,
    )


@pytest.fixture
async def ledger(tmp_path):
    result = SqliteExecutionLedger(tmp_path / "ledger.sqlite")
    await result.setup()
    return result


async def test_custom_ledger_mismatched_cached_receipt_is_not_disclosed():
    calls = []
    wrong = bind_operation(OperationKey("other-principal","operation-01"),tool=NAME,revision="1",arguments={"amount":4})

    class IncorrectLedger:
        async def setup(self): pass
        async def claim(self,binding):
            return OperationReceipt(wrong,"unexpected","secret")
        async def record_receipt(self,binding,receipt):
            raise AssertionError("must not persist incorrect receipt")
        async def reconcile(self,binding,*,lookup_receipt):
            raise AssertionError("must not reconcile")

    async def execute(args,scope,binding):
        calls.append(args)
        raise AssertionError("must not dispatch on receipt mismatch")
    tool=make_tool(IncorrectLedger(),execute)
    with pytest.raises(OperationConflict):
        await tool.ainvoke({"amount":4},scope=SCOPE)
    assert not calls


def test_bind_operation_rejects_non_json_normalized_keys():
    with pytest.raises(ValueError,match="finite JSON"):
        bind_operation(KEY,tool=NAME,revision="1",arguments={"nested":{1:"non-string"}})


async def test_suppressed_claim_or_receipt_never_grants_unsafe_replay(ledger):
    count=0

    async def execute(args,scope,binding):
        nonlocal count
        count+=1
        return OperationReceipt(binding,"r1","verified")

    tool=make_tool(ledger,execute)
    with sqlite3.connect(ledger.db_path) as db:
        db.execute("CREATE TRIGGER ignore_claim BEFORE INSERT ON qz_operation_ledger BEGIN SELECT RAISE(IGNORE); END")
    with pytest.raises(OperationConflict,match="not persisted"):
        await tool.ainvoke({"amount":4},scope=SCOPE)
    assert count==0
    with sqlite3.connect(ledger.db_path) as db:
        db.execute("DROP TRIGGER ignore_claim")
        db.execute("CREATE TRIGGER ignore_receipt BEFORE UPDATE ON qz_operation_ledger BEGIN SELECT RAISE(IGNORE); END")
    with pytest.raises(OperationRecoveryRequired,match="not persisted"):
        await tool.ainvoke({"amount":4},scope=SCOPE)
    with pytest.raises(OperationRecoveryRequired):
        await tool.ainvoke({"amount":4},scope=SCOPE)
    assert count==1


async def test_normalized_identity_cache_conflict_revoke_and_cross_scope(ledger):
    calls = []
    grant = True

    async def execute(args, scope, binding):
        calls.append((args, binding))
        return OperationReceipt(binding, "r1", "verified")

    tool = make_tool(ledger, execute, authorize=lambda *_: grant)
    assert await tool.ainvoke({"amount": "4"}, scope=SCOPE) == "verified"
    assert await tool.ainvoke({"amount": 4}, scope=ToolScope("changed-provider-id", {})) == "verified"
    assert len(calls) == 1 and calls[0][0] == {"amount": 4}
    with pytest.raises(OperationConflict):
        await tool.ainvoke({"amount": 5}, scope=SCOPE)
    with pytest.raises(OperationConflict):
        await make_tool(ledger, execute, revision="2").ainvoke({"amount": 4}, scope=SCOPE)
    grant = False
    with pytest.raises(OperationDenied):
        await tool.ainvoke({"amount": 4}, scope=SCOPE)
    assert len(calls) == 1
    other = make_tool(ledger, execute, key=OperationKey("other-principal", KEY.operation_id))
    assert await other.ainvoke({"amount": 4}, scope=SCOPE) == "verified"
    assert len(calls) == 2


async def test_invalid_args_before_claim_and_mutating_authorizer(ledger):
    calls = []

    def auth(binding, args, scope):
        args["amount"] = 999
        return True

    async def execute(args, scope, binding):
        calls.append(args["amount"])
        return OperationReceipt(binding, "r1", "done")

    tool = make_tool(ledger, execute, authorize=auth)
    invalid = await tool.ainvoke({"amount": 4, "operation_id": "forged"}, scope=SCOPE)
    assert invalid.status == "error"
    assert not calls
    assert await tool.ainvoke({"amount": 4}, scope=SCOPE) == "done"
    assert calls == [4]


async def test_concurrent_claim_cancel_and_no_receipt_reconcile(ledger):
    started = asyncio.Event()
    hold = asyncio.Event()
    count = 0

    async def execute(args, scope, binding):
        nonlocal count
        count += 1
        started.set()
        await hold.wait()
        return OperationReceipt(binding, "r", "done")

    tool = make_tool(ledger, execute)
    running = asyncio.create_task(tool.ainvoke({"amount": 4}, scope=SCOPE))
    await asyncio.wait_for(started.wait(), timeout=2)
    with pytest.raises(OperationRecoveryRequired):
        await tool.ainvoke({"amount": 4}, scope=SCOPE)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    with pytest.raises(OperationRecoveryRequired):
        await tool.ainvoke({"amount": 4}, scope=SCOPE)

    async def missing(_):
        return None

    binding = bind_operation(KEY, tool=NAME, revision="1", arguments={"amount": 4})
    assert not await ledger.reconcile(binding, lookup_receipt=missing)
    wrong = OperationBinding(OperationKey("other", "business-1"), NAME, "1", binding.request_sha256)
    async def mismatched(_):
        return OperationReceipt(wrong, "wrong", "wrong")
    with pytest.raises(OperationConflict):
        await ledger.reconcile(binding, lookup_receipt=mismatched)
    with pytest.raises(OperationRecoveryRequired):
        await tool.ainvoke({"amount": 4}, scope=SCOPE)
    assert count == 1


async def test_revoke_after_effect_caches_receipt_without_disclosure(ledger):
    allowed = True
    count = 0

    async def execute(args, scope, binding):
        nonlocal allowed, count
        count += 1
        allowed = False
        return OperationReceipt(binding, "r1", "private receipt")

    tool = make_tool(ledger, execute, authorize=lambda *_: allowed)
    with pytest.raises(OperationDenied):
        await tool.ainvoke({"amount": 2}, scope=SCOPE)
    with pytest.raises(OperationDenied):
        await tool.ainvoke({"amount": 2}, scope=SCOPE)
    allowed = True
    assert await tool.ainvoke({"amount": 2}, scope=SCOPE) == "private receipt"
    assert count == 1


async def test_initial_denial_and_timeout_never_replay(ledger):
    count = 0

    async def execute(args, scope, binding):
        nonlocal count
        count += 1
        await asyncio.sleep(10)
        return OperationReceipt(binding, "r", "done")

    denied = make_tool(ledger, execute, authorize=lambda *_: False)
    with pytest.raises(OperationDenied):
        await denied.ainvoke({"amount": 1}, scope=SCOPE)
    with sqlite3.connect(ledger.db_path) as db:
        assert db.execute("SELECT count(*) FROM qz_operation_ledger").fetchone()[0] == 0
    assert count == 0
    timed = make_tool(ledger, execute, timeout_s=0.25)
    result = await timed.ainvoke({"amount": 1}, scope=SCOPE)
    assert result.status == "error"
    with pytest.raises(OperationRecoveryRequired):
        await timed.ainvoke({"amount": 1}, scope=ToolScope("new-provider-id"))
    assert count == 1


async def test_wrong_handler_receipt_remains_unknown(ledger):
    count = 0

    async def execute(args, scope, binding):
        nonlocal count
        count += 1
        wrong = bind_operation(KEY, tool=NAME, revision="1", arguments={"amount": 999})
        return OperationReceipt(wrong, "asserted", "not verified")

    tool = make_tool(ledger, execute)
    with pytest.raises(OperationConflict):
        await tool.ainvoke({"amount": 1}, scope=SCOPE)
    with pytest.raises(OperationRecoveryRequired):
        await tool.ainvoke({"amount": 1}, scope=SCOPE)
    assert count == 1


class ScriptedModel(ChatModelBase):
    def __init__(self, first):
        self.first = first

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        if self.first:
            self.first = False
            return AIMessage(content="", tool_calls=[{"id": "call-1", "name": NAME, "args": {"amount": 4}}])
        return AIMessage(content="done")


async def test_actual_approval_before_claim(ledger, tmp_path):
    store = SqliteAgentStore(tmp_path / "checkpoint.sqlite")
    await store.setup()
    count = 0

    def authorize(binding, args, scope):
        return request_approval({"call_id": scope.tool_call_id, "operation_id": binding.key.operation_id, "digest": binding.request_sha256}).get("approved") is True

    async def execute(args, scope, binding):
        nonlocal count
        count += 1
        return OperationReceipt(binding, "r1", "done")

    tool = make_tool(ledger, execute, authorize=authorize)
    loop = create_harness_loop(model=ScriptedModel(True), tools=[tool], checkpointer=store, max_steps=6)
    cfg = {"configurable": {"thread_id": "approval"}}
    state = await loop.ainvoke({"messages": [HumanMessage(content="synthetic approval")]}, cfg)
    assert state.get("__interrupt__") and count == 0
    with sqlite3.connect(ledger.db_path) as db:
        assert db.execute("SELECT count(*) FROM qz_operation_ledger").fetchone()[0] == 0
    result = await loop.ainvoke({"qianzhi_resume_decisions": {"call-1": {"approved": True, "approval_token": state["__interrupt__"][0].value["approval_token"]}}}, cfg)
    assert result["messages"][-1].content == "done"
    assert count == 1


async def _fault_worker(directory: Path, mode: str):
    store = SqliteAgentStore(directory / "checkpoint.sqlite")
    await store.setup()
    ledger = SqliteExecutionLedger(directory / "ledger.sqlite")
    await ledger.setup()

    async def execute(args, scope, binding):
        if mode == "race":
            await asyncio.sleep(0.3)
        # A separate authoritative database, intentionally no unique business
        # key so an accidental re-dispatch is observable as a second write.
        with sqlite3.connect(directory / "downstream.sqlite") as db:
            db.execute("CREATE TABLE IF NOT EXISTS effects (id INTEGER PRIMARY KEY, "
                       "scope TEXT, op TEXT, digest TEXT, amount INTEGER)")
            cur = db.execute("INSERT INTO effects(scope,op,digest,amount) VALUES(?,?,?,?)",
                             (binding.key.scope, binding.key.operation_id, binding.request_sha256, args["amount"]))
            receipt_id = str(cur.lastrowid)
            db.commit()
        if mode == "start":
            os._exit(86)  # committed external effect, no receipt delivered
        return OperationReceipt(binding, receipt_id, "verified")

    async def lookup(binding):
        with sqlite3.connect(directory / "downstream.sqlite") as db:
            rows = db.execute("SELECT id, amount FROM effects WHERE scope=? AND op=? AND digest=?",
                              (binding.key.scope, binding.key.operation_id, binding.request_sha256)).fetchall()
        if len(rows) != 1 or rows[0][1] != 4:
            return None
        return OperationReceipt(binding, str(rows[0][0]), "verified")

    if mode == "reconcile":
        binding = bind_operation(KEY, tool=NAME, revision="1", arguments={"amount": 4})
        assert await ledger.reconcile(binding, lookup_receipt=lookup)
    tool = make_tool(ledger, execute)
    if mode == "race":
        (directory / f"ready-{os.getpid()}").touch()
        for _ in range(400):
            if (directory / "go").exists():
                break
            await asyncio.sleep(0.025)
        else:
            raise TimeoutError("race barrier not reached")
        try:
            await tool.ainvoke({"amount": 4}, scope=SCOPE)
        except OperationRecoveryRequired:
            return 72
        return 0
    loop = create_harness_loop(model=ScriptedModel(mode == "start"), tools=[tool],
                               checkpointer=store, max_steps=4)
    cfg = {"configurable": {"thread_id": "crash"}}
    try:
        result = await loop.ainvoke({"messages": [HumanMessage(content="synthetic effect")]} if mode == "start" else None,
                                   cfg)
    except OperationRecoveryRequired:
        if mode != "blocked":
            raise
        return 72
    assert mode == "reconcile" and result["messages"][-1].content == "done"
    return 0


def test_cross_process_commit_then_crash_then_reconcile(tmp_path):
    def worker(mode):
        return subprocess.run([sys.executable, str(Path(__file__).resolve()), str(tmp_path), mode],
                              timeout=15, check=False).returncode
    def count():
        with sqlite3.connect(tmp_path / "downstream.sqlite") as db:
            return db.execute("SELECT count(*) FROM effects").fetchone()[0]
    assert worker("start") == 86
    assert count() == 1
    assert worker("blocked") == 72
    assert count() == 1
    assert worker("reconcile") == 0
    assert count() == 1


def test_cross_process_atomic_claim(tmp_path):
    cmd = [sys.executable, str(Path(__file__).resolve()), str(tmp_path), "race"]
    workers = [subprocess.Popen(cmd), subprocess.Popen(cmd)]
    try:
        deadline = time.monotonic() + 10
        while len(list(tmp_path.glob("ready-*"))) != 2 and time.monotonic() < deadline:
            time.sleep(0.025)
        assert len(list(tmp_path.glob("ready-*"))) == 2
        (tmp_path / "go").touch()
        exits = sorted(worker.wait(timeout=10) for worker in workers)
        # The second worker may observe the committed receipt if scheduled
        # late, or the in-flight claim. In either case there is only one write.
        assert exits in ([0, 72], [0, 0])
        with sqlite3.connect(tmp_path / "downstream.sqlite") as db:
            assert db.execute("SELECT count(*) FROM effects").fetchone()[0] == 1
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.wait(timeout=5)


if __name__ == "__main__":
    sys.exit(asyncio.run(_fault_worker(Path(sys.argv[1]), sys.argv[2])))
