"""Graph control, atomic checkpoint and actual process restart acceptance."""

import asyncio
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
from typing import TypedDict

import pytest

from qianzhi_harness.agent import Agent, AgentConfig
from qianzhi_harness.engine import AIMessage, ChatModelBase
from qianzhi_harness.graph import (
    END, ConditionalRoute, GraphBudgetExceeded, GraphConflictError, GraphError,
    GraphRecoveryRequired, InMemoryGraphStore, SqliteGraphStore, StateGraph,
)


class State(TypedDict):
    count: int


def make_graph(store, steps, *, version="graph-v1"):
    def fetch(state):
        steps.append("fetch")
        state["count"] = 100  # private snapshot; no implicit mutation
        return {"count": 1}

    async def check(state):
        steps.append("check")
        return {"count": state["count"] + 1}

    return StateGraph[State](
        definition_id=version, nodes={"fetch": fetch, "check": check},
        edges={"fetch": ConditionalRoute(lambda state: "ok" if state["count"] == 1 else "stop",
                                          {"ok": "check", "stop": END}), "check": END},
        entry="fetch", store=store, max_steps=3,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
async def test_pause_resume_complete_and_state_isolation(tmp_path, backend):
    path = tmp_path / "graph.sqlite"
    store = InMemoryGraphStore() if backend == "memory" else SqliteGraphStore(path)
    steps = []
    graph = make_graph(store, steps)
    initial = {"count": 0}
    pause = await graph.run("r", initial, pause_after=1)
    assert pause.status == "ready" and pause.next_node == "check"
    assert pause.completed_steps == 1 and pause.revision == 2
    assert steps == ["fetch"] and initial == {"count": 0}
    pause.state["count"] = -1
    reopened = make_graph(SqliteGraphStore(path) if backend == "sqlite" else store, steps)
    complete = await reopened.resume("r")
    assert complete.state == {"count": 2}
    assert complete.completed_steps == 2 and complete.revision == 4
    assert complete.status == "completed" and complete.next_node == END
    assert steps == ["fetch", "check"]
    assert await reopened.resume("r") == complete and steps == ["fetch", "check"]
    with pytest.raises(GraphConflictError):
        await graph.run("r", initial)
    with pytest.raises(GraphError, match="definition mismatch"):
        await make_graph(store, steps, version="changed").resume("r")


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
async def test_inflight_and_stale_cas_reject_concurrency(tmp_path, backend):
    store = InMemoryGraphStore() if backend == "memory" else SqliteGraphStore(tmp_path / "graph.sqlite")
    entered, release = asyncio.Event(), asyncio.Event()
    invocations = []

    async def node(state):
        invocations.append(1)
        entered.set()
        await release.wait()
        return {"done": True}

    graph = StateGraph(definition_id="v", nodes={"a": node}, edges={"a": END}, entry="a", store=store)
    original = await graph.run("r", {}, pause_after=0)
    task = asyncio.create_task(graph.resume("r"))
    await entered.wait()
    try:
        with pytest.raises(GraphRecoveryRequired):
            await graph.resume("r")
        with pytest.raises(GraphConflictError):
            store.compare_and_swap(replace(original, revision=1, status="in_flight"), expected_revision=0)
        assert invocations == [1]
    finally:
        release.set()
        assert (await task).status == "completed"


@pytest.mark.asyncio
async def test_cycle_budget_and_unknown_route():
    store = InMemoryGraphStore()
    graph = StateGraph(
        definition_id="cycle", nodes={"a": lambda s: {"n": s["n"] + 1}}, edges={"a": "a"},
        entry="a", store=store, max_steps=2,
    )
    with pytest.raises(GraphBudgetExceeded):
        await graph.run("r", {"n": 0})
    assert store.load("r").state == {"n": 2}
    with pytest.raises(GraphBudgetExceeded):
        await graph.resume("r")

    graph = StateGraph(
        definition_id="unknown", nodes={"a": lambda s: {}},
        edges={"a": ConditionalRoute(lambda s: "unknown", {"ok": END})}, entry="a", store=store,
    )
    with pytest.raises(GraphError, match="undeclared route"):
        await graph.run("route", {})
    assert store.load("route").status == "in_flight"
    with pytest.raises(GraphRecoveryRequired):
        await graph.resume("route")


@pytest.mark.asyncio
async def test_failure_and_non_json_state():
    store = InMemoryGraphStore()
    calls = []

    def bad_node(state):
        calls.append(1)
        return {"bad": float("nan")}

    graph = StateGraph(definition_id="v", nodes={"a": bad_node}, edges={"a": END}, entry="a", store=store)
    with pytest.raises(ValueError, match="finite JSON"):
        await graph.run("bad_initial", {"bad": {1: 2}})
    assert store.load("bad_initial") is None
    with pytest.raises(ValueError, match="finite JSON"):
        await graph.run("r", {})
    with pytest.raises(GraphRecoveryRequired):
        await graph.resume("r")
    assert calls == [1]
    assert store.load("r").state == {}


def test_reject_bad_graph_definition():
    store = InMemoryGraphStore()
    with pytest.raises(ValueError, match="unknown node"):
        StateGraph(definition_id="v", nodes={"a": lambda s: {}}, edges={"a": "missing"}, entry="a", store=store)
    with pytest.raises(ValueError, match="exactly one"):
        StateGraph(definition_id="v", nodes={"a": lambda s: {}}, edges={}, entry="a", store=store)


@pytest.mark.asyncio
async def test_agent_node_reuses_agent_core():
    class Model(ChatModelBase):
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            return AIMessage(content="result:" + messages[-1].content)

    async def node(state):
        agent = Agent(AgentConfig("specialist", Model))
        return {"answer": (await agent.run(state["task"])).output}

    graph = StateGraph(definition_id="agent", nodes={"a": node}, edges={"a": END}, entry="a", store=InMemoryGraphStore())
    result = await graph.run("r", {"task": "synthetic"})
    assert result.state["answer"] == "result:synthetic"


_CHILD = r"""
import asyncio, os, sys
from pathlib import Path
from qianzhi_harness.graph import END, GraphRecoveryRequired, SqliteGraphStore, StateGraph
db, marker, action = sys.argv[1:]
def first(state):
    with Path(marker).open("a") as f:
        f.write("first\n")
    if action == "crash":
        os._exit(33)
    return {"n": state["n"] + 1}
def second(state):
    with Path(marker).open("a") as f:
        f.write("second\n")
    return {"n": state["n"] + 1}
graph = StateGraph(definition_id="v1", nodes={"first": first, "second": second},
                   edges={"first": "second", "second": END}, entry="first", store=SqliteGraphStore(db))
if action in ("pause", "crash"):
    asyncio.run(graph.run("r", {"n": 0}, pause_after=1))
else:
    try:
        x = asyncio.run(graph.resume("r"))
        assert x.state["n"] == 2 and x.status == "completed"
    except GraphRecoveryRequired:
        sys.exit(44)
"""


@pytest.mark.parametrize("crash", [False, True])
def test_real_process_restart_no_replay(tmp_path, crash):
    db, marker = tmp_path / "graph.db", tmp_path / "marker.txt"
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    def child(mode):
        return subprocess.run([sys.executable, "-c", _CHILD, str(db), str(marker), mode],
                              env=env, capture_output=True, timeout=10)
    first = child("crash" if crash else "pause")
    assert first.returncode == (33 if crash else 0), first.stderr.decode()
    assert marker.read_text().splitlines() == ["first"]
    second = child("resume")
    assert second.returncode == (44 if crash else 0), second.stderr.decode()
    assert marker.read_text().splitlines() == (["first"] if crash else ["first", "second"])
    record = SqliteGraphStore(db).load("r")
    assert record.status == ("in_flight" if crash else "completed")
