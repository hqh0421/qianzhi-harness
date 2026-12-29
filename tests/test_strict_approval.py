"""Reusable strict approval tests through AgentLoop and persistent SQLite."""
from __future__ import annotations

import asyncio
import sqlite3
import sys
from pathlib import Path

import pytest
from pydantic import BaseModel

from qianzhi_harness import (
    AIMessage,
    ApprovalError,
    ApprovalRecoveryRequired,
    ChatModelBase,
    HostTool,
    HumanMessage,
    InMemoryAgentStore,
    SqliteAgentStore,
    create_harness_loop,
    request_approval,
)

CFG = {"configurable": {"thread_id": "approval-thread"}}


class Args(BaseModel):
    amount: int


class Model(ChatModelBase):
    def __init__(self, responses):
        self.responses = list(responses)

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        return self.responses.pop(0) if self.responses else AIMessage(content="done")


def calls(*ids):
    return AIMessage(content="", tool_calls=[
        {"id": call_id, "name": "write", "args": {"amount": 4}} for call_id in ids
    ])


def tool(executed, *, revision=lambda: "v1", fail=False, delay=0):
    async def execute(args, scope):
        decision = request_approval({
            "call_id": scope.tool_call_id, "approval_key": "principal:write",
            "revision": revision(), "amount": args["amount"],
        })
        if decision["approved"] is not True:
            return "denied"
        if delay:
            await asyncio.sleep(delay)
        executed.append(scope.tool_call_id)
        if fail:
            raise OSError("synthetic crash after operation")
        return "approved"
    return HostTool(name="write", args_schema=Args, coroutine=execute)


def loop(store, executed, *, ids=("a",), model=None, **kw):
    return create_harness_loop(model=model or Model([calls(*ids)]), tools=[tool(executed, **kw)],
                               checkpointer=store, max_steps=10)


def token_map(state):
    return {item.id: item.value["approval_token"] for item in state["__interrupt__"]}


def decide(token, *, approved=True, **extra):
    return {"approval_token": token, "approved": approved, **extra}


def resume(decisions):
    return {"qianzhi_resume_decisions": decisions}


@pytest.fixture(params=["memory", "sqlite"])
async def store(request, tmp_path):
    value = InMemoryAgentStore() if request.param == "memory" else SqliteAgentStore(tmp_path / "approval.db")
    await value.setup()
    return value


async def test_unknown_and_wrong_token_rejected_without_snapshot_writes(store):
    executed = []
    run = loop(store, executed)
    paused = await run.ainvoke({"messages": [HumanMessage(content="synthetic")]}, CFG)
    token = token_map(paused)["a"]
    snapshots = len(await store.list_snapshots("approval-thread"))
    for invalid in [
        {"unknown": decide(token)},
        {"a": {"approved": True}},
        {"a": decide("not-the-token")},
        {"a": decide(token, approved=1)},
        {"a": decide(token, approval_key="another-action")},
        {"a": decide(token, amount=999)},
        {"a": decide(token), "unknown": decide(token)},
    ]:
        with pytest.raises(ApprovalError):
            await run.ainvoke(resume(invalid), CFG)
        assert len(await store.list_snapshots("approval-thread")) == snapshots
        assert (await store.load_pending_approvals("approval-thread"))["a"]["approval_token"] == token
        assert executed == []
    result = await run.ainvoke(resume({"a": decide(token)}), CFG)
    assert result["messages"][-1].content == "done" and executed == ["a"]
    with pytest.raises(ApprovalError):
        await run.ainvoke(resume({"a": decide(token)}), CFG)
    assert executed == ["a"]


async def test_partial_decisions_stage_without_any_tool_dispatch(store):
    executed = []
    run = loop(store, executed, ids=("a", "b"))
    paused = await run.ainvoke({"messages": [HumanMessage(content="synthetic")]}, CFG)
    tokens = token_map(paused)
    snapshots = len(await store.list_snapshots("approval-thread"))
    partial = await run.ainvoke(resume({"a": decide(tokens["a"])}), CFG)
    assert token_map(partial) == {"b": tokens["b"]}
    assert executed == [] and len(await store.list_snapshots("approval-thread")) == snapshots
    with pytest.raises(ApprovalError):
        await run.ainvoke(resume({"a": decide(tokens["a"])}), CFG)
    with pytest.raises(ApprovalRecoveryRequired):
        await run.ainvoke(None, CFG)
    assert executed == []
    finished = await run.ainvoke(resume({"b": decide(tokens["b"], approved=False)}), CFG)
    assert finished["messages"][-1].content == "done"
    assert executed == ["a"]


async def test_reused_call_id_requires_new_token_and_does_not_inherit_old_decision(store):
    executed = []
    run = loop(store, executed, model=Model([calls("a"), calls("a"), AIMessage(content="done")]))
    paused = await run.ainvoke({"messages": [HumanMessage(content="synthetic")]}, CFG)
    token1 = token_map(paused)["a"]
    second = await run.ainvoke(resume({"a": decide(token1)}), CFG)
    token2 = token_map(second)["a"]
    assert token1 != token2 and executed == ["a"]
    with pytest.raises(ApprovalError):
        await run.ainvoke(resume({"a": decide(token1)}), CFG)
    assert executed == ["a"]
    final = await run.ainvoke(resume({"a": decide(token2)}), CFG)
    assert final["messages"][-1].content == "done" and executed == ["a", "a"]


async def test_different_host_revision_no_dispatch_and_claimed_round_blocks_retry(store):
    executed = []
    revision = "v1"
    run = loop(store, executed, revision=lambda: revision)
    paused = await run.ainvoke({"messages": [HumanMessage(content="synthetic")]}, CFG)
    revision = "v2"
    with pytest.raises(ApprovalError, match="differs"):
        await run.ainvoke(resume({"a": decide(token_map(paused)["a"])}), CFG)
    assert executed == []
    with pytest.raises(ApprovalRecoveryRequired):
        await run.ainvoke(None, CFG)
    with pytest.raises(ApprovalRecoveryRequired):
        await run.ainvoke({"messages": [HumanMessage(content="new")]}, CFG)
    assert executed == []


async def test_wrong_thread_and_unapproved_non_pending_tool_are_rejected(store):
    executed = []
    run = loop(store, executed)
    paused = await run.ainvoke({"messages": [HumanMessage(content="synthetic")]}, CFG)
    token = token_map(paused)["a"]
    other_cfg = {"configurable": {"thread_id": "other"}}
    with pytest.raises(ApprovalError):
        await run.ainvoke(resume({"a": decide(token)}), other_cfg)
    assert not executed
    with pytest.raises(ApprovalRecoveryRequired):
        await run.ainvoke({"qianzhi_replay_from": (await store.load_latest("approval-thread")).checkpoint_id}, CFG)
    assert not executed


async def test_duplicate_call_ids_rejected_before_any_tool_dispatch(store):
    executed = []
    run = loop(store, executed, ids=("a", "a"))
    with pytest.raises(ApprovalError, match="unique"):
        await run.ainvoke({"messages": [HumanMessage(content="synthetic")]}, CFG)
    assert not executed and not await store.load_pending_approvals("approval-thread")


async def test_claimed_round_effect_failure_no_automatic_resume(store):
    executed = []
    run = loop(store, executed, fail=True)
    paused = await run.ainvoke({"messages": [HumanMessage(content="synthetic")]}, CFG)
    with pytest.raises(OSError):
        await run.ainvoke(resume({"a": decide(token_map(paused)["a"])}), CFG)
    assert executed == ["a"]
    with pytest.raises(ApprovalRecoveryRequired):
        await run.ainvoke(None, CFG)
    assert executed == ["a"]


async def test_stale_approval_checkpoint_cannot_replace_current_state(store):
    await store.save_snapshot("approval-thread", {"messages": []}, next_step="tools", step=1)
    stale = (await store.load_latest("approval-thread")).checkpoint_id
    await store.save_snapshot("approval-thread", {"messages": []}, next_step="tools", step=2)
    before = len(await store.list_snapshots("approval-thread"))
    with pytest.raises(ApprovalError, match="stale"):
        await store.save_approval_checkpoint("approval-thread", {"messages": []},
            payloads=[{"call_id":"a"}], step=3, expected_checkpoint_id=stale)
    assert len(await store.list_snapshots("approval-thread")) == before
    assert await store.approval_state("approval-thread") is None


async def test_sqlite_concurrent_actual_loop_only_one_accepts(tmp_path):
    store = SqliteAgentStore(tmp_path / "approval.db")
    await store.setup()
    executed = []
    first = loop(store, executed, delay=0.2)
    paused = await first.ainvoke({"messages": [HumanMessage(content="synthetic")]}, CFG)
    token = token_map(paused)["a"]
    second = loop(SqliteAgentStore(store.db_path), executed, delay=0.2)
    out = await asyncio.gather(first.ainvoke(resume({"a": decide(token)}), CFG),
                               second.ainvoke(resume({"a": decide(token)}), CFG),
                               return_exceptions=True)
    assert sum(isinstance(item, ApprovalError) for item in out) == 1
    assert sum(isinstance(item, dict) for item in out) == 1
    assert executed == ["a"]


async def test_atomic_sqlite_approval_checkpoint_rolls_back_on_error(tmp_path):
    store = SqliteAgentStore(tmp_path / "approval.db")
    await store.setup()
    # A database trigger rejects the pending row after the snapshot insert.
    with sqlite3.connect(store.db_path) as db:
        db.execute("CREATE TRIGGER reject_pending BEFORE INSERT ON qz_agent_pending_approvals "
                   "BEGIN SELECT RAISE(ABORT,'synthetic abort'); END")
    executed = []
    run = loop(store, executed)
    with pytest.raises(sqlite3.IntegrityError):
        await run.ainvoke({"messages": [HumanMessage(content="synthetic")]}, CFG)
    # The model's tools snapshot remains; the failed approval checkpoint,
    # pending rows and round are absent (one atomic transaction).
    assert len(await store.list_snapshots("approval-thread")) == 1
    assert await store.approval_state("approval-thread") is None
    assert not executed


async def test_sqlite_legacy_pending_row_fails_closed(tmp_path):
    store = SqliteAgentStore(tmp_path / "approval.db")
    await store.setup()
    await store.save_pending_approval("approval-thread", {"call_id": "old"})
    run = loop(store, [])
    with pytest.raises(ApprovalRecoveryRequired):
        await run.ainvoke(None, CFG)


async def test_custom_legacy_store_does_not_silently_use_unsafe_approval():
    class Legacy(InMemoryAgentStore):
        save_approval_checkpoint = None
        consume_approval_decisions = None

    store = Legacy()
    executed = []
    run = loop(store, executed)
    with pytest.raises(ApprovalRecoveryRequired, match="atomic approval suspension"):
        await run.ainvoke({"messages": [HumanMessage(content="synthetic")]}, CFG)
    assert not executed and not await store.load_pending_approvals("approval-thread")


async def _race_worker(db_path, checkpoint_id, token):
    store = SqliteAgentStore(db_path)
    try:
        result = await store.consume_approval_decisions("approval-thread", checkpoint_id, {"a": decide(token)})
    except ApprovalError:
        return 72
    assert not result.remaining
    return 0


async def test_sqlite_cross_process_atomic_final_claim(tmp_path):
    store = SqliteAgentStore(tmp_path / "approval.db")
    await store.setup()
    paused = await loop(store, []).ainvoke({"messages": [HumanMessage(content="synthetic")]}, CFG)
    token = token_map(paused)["a"]
    checkpoint_id = (await store.load_latest("approval-thread")).checkpoint_id
    cmd = [sys.executable, str(Path(__file__).resolve()), str(store.db_path), checkpoint_id, token]
    workers = [await asyncio.create_subprocess_exec(*cmd) for _ in range(2)]
    try:
        exits = await asyncio.wait_for(asyncio.gather(*(worker.wait() for worker in workers)), 15)
        assert sorted(exits) == [0, 72]
        assert await store.approval_state("approval-thread") == "claimed"
    finally:
        for process in workers:
            if process.returncode is None:
                process.kill()
                await asyncio.wait_for(process.wait(), 5)


if __name__ == "__main__":
    sys.exit(asyncio.run(_race_worker(Path(sys.argv[1]), sys.argv[2], sys.argv[3])))
