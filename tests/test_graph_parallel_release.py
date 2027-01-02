"""Acceptance of durable bounded fork/join and fail-closed state transitions."""

import asyncio
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from qianzhi_harness.graph import (
    END,
    ConditionalRoute,
    GraphError,
    GraphJoinError,
    GraphRecoveryRequired,
    InMemoryGraphStore,
    ParallelStage,
    SqliteGraphStore,
    StateGraph,
)


def graph(store, stage, *, next_node=None):
    nodes = {"fork": stage}
    edges = {"fork": END}
    if next_node is not None:
        nodes["after"] = next_node
        edges = {
            "fork": ConditionalRoute(lambda s: "ok" if s["joined"] else "stop",
                                     {"ok": "after", "stop": END}),
            "after": END,
        }
    return StateGraph(definition_id="fork-v1", nodes=nodes, edges=edges, entry="fork", store=store)


@pytest.mark.asyncio
async def test_parallel_declared_order_and_snapshot_isolation(tmp_path):
    release, later_done = asyncio.Event(), asyncio.Event()
    completion = []

    async def first(state):
        state["items"].append("secret mutation")
        await asyncio.wait_for(release.wait(), timeout=2)
        completion.append("first")
        return {"items": ["first"], "new": [1]}

    async def second(state):
        assert state["items"] == ["base"]
        completion.append("second")
        later_done.set()
        release.set()
        return {"items": ["second"], "new": [2], "joined": True}

    stage = ParallelStage(
        {"first": first, "second": second},
        reducers={"items": lambda a, b: a + b, "new": lambda a, b: a + b},
        max_concurrency=2,
    )
    data = {"items": ["base"], "untouched": "value"}
    store = SqliteGraphStore(tmp_path / "graph.db")
    g = graph(store, stage, next_node=lambda s: {"finished": s["items"]})
    paused = await g.run("r", data, pause_after=1)
    assert later_done.is_set() and completion == ["second", "first"]
    assert paused.status == "ready" and paused.next_node == "after"
    assert paused.revision == 2 and paused.completed_steps == 1
    assert paused.state == {
        "items": ["base", "first", "second"], "new": [1, 2],
        "joined": True, "untouched": "value",
    }
    assert data == {"items": ["base"], "untouched": "value"}
    paused.state["items"].clear()  # not the persisted snapshot
    reopened = graph(SqliteGraphStore(store.path), stage, next_node=lambda s: {"finished": s["items"]})
    result = await reopened.resume("r")
    assert result.status == "completed" and result.state["finished"] == ["base", "first", "second"]
    assert result.revision == 4 and result.completed_steps == 2
    assert completion == ["second", "first"]
    assert await reopened.resume("r") == result


@pytest.mark.asyncio
async def test_bounded_concurrency_and_duplicate_resume(tmp_path):
    path = tmp_path / "graph.db"
    entered, release = asyncio.Event(), asyncio.Event()
    active = peak = 0
    calls = []

    def make_branch(index):
        async def branch(state):
            nonlocal active, peak
            calls.append(index)
            active += 1
            peak = max(active, peak)
            try:
                if len(calls) == 2:
                    entered.set()
                await release.wait()
                return {str(index): True}
            finally:
                active -= 1
        return branch

    stage = ParallelStage({f"b{i}": make_branch(i) for i in range(5)}, max_concurrency=2)
    g = graph(SqliteGraphStore(path), stage)
    await g.run("r", {}, pause_after=0)
    task = asyncio.create_task(g.resume("r"))
    await asyncio.wait_for(entered.wait(), timeout=2)
    try:
        assert calls == [0, 1] and peak == 2
        competitor = graph(SqliteGraphStore(path), stage)
        with pytest.raises(GraphRecoveryRequired):
            await competitor.resume("r")
        assert calls == [0, 1]
    finally:
        release.set()
        result = await asyncio.wait_for(task, timeout=2)
    assert peak == 2 and active == 0 and calls == list(range(5))
    assert result.state == {str(i): True for i in range(5)}


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["error", "self_cancel", "parent_cancel"])
async def test_fail_closed_and_drain_no_queued_dispatch(tmp_path, failure):
    path = tmp_path / "graph.db"
    entered = asyncio.Event()
    trigger = asyncio.Event()
    drained = asyncio.Event()
    calls = []

    async def slow(state):
        calls.append("slow")
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            drained.set()

    async def fails(state):
        calls.append("fails")
        await entered.wait()
        await trigger.wait()
        if failure == "self_cancel":
            raise asyncio.CancelledError()
        raise ValueError("sensitive branch internals")

    def queued(state):
        calls.append("queued")
        return {}

    g = graph(SqliteGraphStore(path), ParallelStage(
        {"slow": slow, "fails": fails, "queued": queued}, max_concurrency=2,
    ))
    await g.run("r", {"prior": True}, pause_after=0)
    task = asyncio.create_task(g.resume("r"))
    await asyncio.wait_for(entered.wait(), timeout=2)
    if failure == "parent_cancel":
        task.cancel()
    else:
        trigger.set()
    if failure == "error":
        with pytest.raises(GraphJoinError, match="join withheld") as exc:
            await asyncio.wait_for(task, timeout=2)
        assert "sensitive" not in str(exc.value)
    else:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=2)
    assert drained.is_set() and "queued" not in calls
    store = SqliteGraphStore(path)
    persisted = store.load("r")
    assert persisted.status == "in_flight" and persisted.revision == 1
    assert persisted.state == {"prior": True}
    with pytest.raises(GraphRecoveryRequired):
        await g.resume("r")
    assert "queued" not in calls


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["collision", "bad_json", "bad_reducer", "awaitable_reducer", "oversize_join"])
async def test_invalid_merge_never_commits(case):
    reducers = {}
    branches = {"first": lambda s: {"value": [1]}, "second": lambda s: {"value": [2]}}
    if case == "bad_json":
        branches["second"] = lambda s: {"value": float("nan")}
    elif case == "bad_reducer":
        def bad(a, b):
            raise RuntimeError("hidden")
        reducers["value"] = bad
    elif case == "awaitable_reducer":
        async def asynchronous(a, b):
            return a + b
        reducers["value"] = lambda a, b: asynchronous(a, b)
    elif case == "oversize_join":
        branches = {"first": lambda s: {"a": "a" * 1100000},
                    "second": lambda s: {"b": "b" * 1100000}}

    store = InMemoryGraphStore()
    g = graph(store, ParallelStage(branches, reducers))
    with pytest.raises(GraphJoinError, match="join withheld"):
        await g.run("r", {"original": True})
    assert store.load("r").state == {"original": True}
    assert store.load("r").status == "in_flight"
    with pytest.raises(GraphRecoveryRequired):
        await g.resume("r")


@pytest.mark.asyncio
async def test_definition_digest_rejects_order_and_settings_drift():
    store = InMemoryGraphStore()
    branches = {"a": lambda s: {}, "b": lambda s: {}}
    stage = ParallelStage(branches, max_concurrency=2)
    g = graph(store, stage)
    await g.run("r", {}, pause_after=0)
    for changed in [
        ParallelStage(dict(reversed(list(branches.items()))), max_concurrency=2),
        ParallelStage(branches, max_concurrency=1),
        ParallelStage(branches, {"x": lambda a, b: b}, max_concurrency=2),
    ]:
        with pytest.raises(GraphError, match="definition mismatch"):
            await graph(store, changed).resume("r")
    assert (await g.resume("r")).status == "completed"


@pytest.mark.asyncio
async def test_sequential_digest_unchanged():
    store = InMemoryGraphStore()
    g = StateGraph(definition_id="old", nodes={"a": lambda s: {}}, edges={"a": END}, entry="a", store=store)
    initial = await g.run("r", {}, pause_after=0)
    payload = json.dumps(["old", "a", 64, {"a": ["direct", END]}], sort_keys=True)
    assert initial.definition == hashlib.sha256(payload.encode()).hexdigest()


def test_stage_constructor_fails_closed():
    with pytest.raises(ValueError):
        ParallelStage({})
    with pytest.raises(ValueError):
        ParallelStage({"a": lambda s: {}}, max_concurrency=True)
    with pytest.raises(ValueError):
        ParallelStage({"a": lambda s: {}}, max_concurrency=0)
    with pytest.raises(ValueError):
        ParallelStage({f"b{i}": lambda s: {} for i in range(65)})
    with pytest.raises(ValueError):
        ParallelStage({END: lambda s: {}})
    with pytest.raises(TypeError):
        ParallelStage({"a": ParallelStage({"b": lambda s: {}})})
    async def reducer(a, b):
        return b
    with pytest.raises(ValueError):
        ParallelStage({"a": lambda s: {}}, {"x": reducer})


_RESTART = r"""
import asyncio, os, sys
from pathlib import Path
from qianzhi_harness.graph import END, GraphRecoveryRequired, ParallelStage, SqliteGraphStore, StateGraph
db, marker, action = sys.argv[1:]
def mark(name):
    with Path(marker).open("a") as f:
        f.write(name + "\n")
def first(state):
    mark("first")
    return {"items": ["first"]}
def second(state):
    mark("second")
    if action == "crash":
        os._exit(33)
    return {"items": ["second"]}
def after(state):
    mark("after")
    return {"joined": state["items"]}
stage = ParallelStage({"first": first, "second": second},
                      {"items": lambda a, b: a + b}, max_concurrency=1)
g = StateGraph(definition_id="restart", nodes={"fork": stage, "after": after},
               edges={"fork": "after", "after": END}, entry="fork", store=SqliteGraphStore(db))
if action in ("pause", "crash"):
    r = asyncio.run(g.run("r", {"items": ["base"]}, pause_after=1))
    assert r.status == "ready" and r.state["items"] == ["base", "first", "second"]
else:
    try:
        r = asyncio.run(g.resume("r"))
        assert r.status == "completed" and r.state["joined"] == ["base", "first", "second"]
    except GraphRecoveryRequired:
        sys.exit(44)
"""


@pytest.mark.parametrize("crash", [False, True])
def test_real_process_restart_never_replays_branches(tmp_path, crash):
    db, marker = tmp_path / "graph.db", tmp_path / "markers.txt"
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    def child(mode):
        return subprocess.run([sys.executable, "-c", _RESTART, str(db), str(marker), mode],
                              env=env, capture_output=True, timeout=15, check=False)
    first = child("crash" if crash else "pause")
    assert first.returncode == (33 if crash else 0), first.stderr.decode()
    assert marker.read_text().splitlines() == ["first", "second"]
    second = child("resume")
    assert second.returncode == (44 if crash else 0), second.stderr.decode()
    assert marker.read_text().splitlines() == (["first", "second"] if crash else ["first", "second", "after"])
    record = SqliteGraphStore(db).load("r")
    assert record.status == ("in_flight" if crash else "completed")
    if crash:
        assert record.state == {"items": ["base"]}


@pytest.mark.asyncio
async def test_real_agent_core_branch_join():
    from qianzhi_harness.agent import Agent, AgentConfig
    from qianzhi_harness.engine import AIMessage, ChatModelBase

    class Model(ChatModelBase):
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            return AIMessage(content="answer:" + messages[-1].content)

    def agent_node(name):
        async def branch(state):
            agent = Agent(AgentConfig(name, Model))
            result = await agent.run(state["task"] + ":" + name)
            return {"answers": [result.output]}
        return branch

    stage = ParallelStage({"a": agent_node("a"), "b": agent_node("b")}, {"answers": lambda a, b: a + b})
    result = await graph(InMemoryGraphStore(), stage).run("r", {"task": "synthetic"})
    assert result.state["answers"] == ["answer:synthetic:a", "answer:synthetic:b"]
