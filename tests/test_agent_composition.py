"""Synthetic model and host tool acceptance through the canonical AgentLoop."""

import pytest

from qianzhi_harness.agent import Agent, AgentBoundaryError, AgentConfig, AgentDelegation, AgentLimits
from qianzhi_harness.engine import AIMessage, ChatModelBase, HostTool, StateUpdate, request_approval
from qianzhi_harness.engine.streaming import set_stream_sink, reset_stream_sink


class Scripted(ChatModelBase):
    def __init__(self, answers, log, tools=()):
        self.answers = answers
        self.log = log
        self.tools = tuple(tools)

    def bind_tools(self, tools):
        return Scripted(self.answers, self.log, tools)

    async def ainvoke(self, messages):
        self.log.append(([m.content for m in messages], [t.name for t in self.tools]))
        return self.answers.pop(0)


def call(name, cid="1", **args):
    return AIMessage(tool_calls=[{"name": name, "id": cid, "args": args}])


def agent(name, answers, *, log=None, tools=(), delegates=(), system=""):
    return Agent(AgentConfig(
        name, lambda: Scripted(list(answers), log if log is not None else []),
        system_prompt=system, tools=tools, delegates=delegates,
    ))


@pytest.mark.asyncio
async def test_isolation_and_shared_counts():
    parent_log, child_log, scopes = [], [], []

    async def impl(args, scope):
        scopes.append(scope)
        scope.state["messages"].clear()
        return {"answer": "evidence"}

    lookup = HostTool("lookup", coroutine=impl)
    child = agent("child", [call("lookup"), AIMessage(content="child conclusion")],
                  log=child_log, tools=(lookup,), system="CHILD ONLY")
    parent = agent(
        "parent", [call("specialist", task="EXPLICIT TASK"), AIMessage(content="parent answer")],
        log=parent_log, delegates=(AgentDelegation("specialist", child, (lookup,)),), system="PARENT SECRET",
    )
    result = await parent.run("PRIVATE ROOT")
    assert result.output == "parent answer"
    assert (result.model_calls, result.tool_calls) == (4, 2)
    assert all("PARENT SECRET" not in str(log) and "PRIVATE ROOT" not in str(log) for log in child_log)
    assert child_log[0][1] == ["lookup"]
    assert parent_log[0][1] == ["specialist"]
    assert "child conclusion" in str(parent_log[-1][0])
    assert "evidence" not in str(parent_log[-1][0])
    assert scopes[0].tool_call_id != "1"
    assert await parent.run("SECOND") != result


@pytest.mark.asyncio
async def test_no_grant_and_no_forged_same_name_grant():
    log = []
    real = HostTool("private", coroutine=lambda a, s: None)
    fake = HostTool("private", coroutine=lambda a, s: None)
    child = agent("child", [AIMessage(content="never")], log=log, tools=(real,))
    for grant in ((), (fake,)):
        parent = agent("parent", [call("child", task="task")], delegates=(AgentDelegation("child", child, grant),))
        with pytest.raises(AgentBoundaryError, match="capability"):
            await parent.run("root")
    assert not log


@pytest.mark.asyncio
async def test_shared_budget_and_depth():
    child_log = []
    child = agent("child", [AIMessage(content="done")], log=child_log)
    parent = agent("parent", [call("child", task="task"), AIMessage(content="done")],
                   delegates=(AgentDelegation("child", child),))
    with pytest.raises(AgentBoundaryError, match="depth"):
        await parent.run("root", limits=AgentLimits(max_depth=0))
    assert not child_log
    with pytest.raises(AgentBoundaryError):
        await parent.run("root", limits=AgentLimits(max_model_calls=2))
    assert len(child_log) <= 1


@pytest.mark.asyncio
async def test_parallel_calls_rejected_before_side_effect():
    events = []

    async def impl(args, scope):
        events.append("write")
        return "ok"

    tool = HostTool("tool", coroutine=impl)
    answer = AIMessage(tool_calls=call("tool", "a").tool_calls + call("tool", "b").tool_calls)
    a = agent("a", [answer], tools=(tool,))
    with pytest.raises(AgentBoundaryError, match="one tool call"):
        await a.run("root")
    assert not events


@pytest.mark.asyncio
async def test_tool_state_updates_and_approval_stop_without_replay():
    async def mutate(args, scope):
        return StateUpdate(state={"messages": []})

    async def approval(args, scope):
        request_approval({"call_id": scope.tool_call_id, "approval_key": "test"})

    for impl, expected in ((mutate, "write run state"), (approval, "Approval required")):
        a = agent("a", [call("tool"), AIMessage(content="never")], tools=(HostTool("tool", coroutine=impl),))
        run = a.new_run()
        with pytest.raises(AgentBoundaryError, match=expected):
            await run.run("root")
        with pytest.raises(AgentBoundaryError, match="single-use"):
            await run.run("retry")


@pytest.mark.asyncio
async def test_unknown_tool_and_no_tools_budget():
    with pytest.raises(AgentBoundaryError, match="not authorized"):
        await agent("a", [call("unknown")]).run("root")
    a = agent("a", [call("tool")], tools=(HostTool("tool"),))
    with pytest.raises(AgentBoundaryError, match="tool-call budget"):
        await a.run("root", limits=AgentLimits(max_tool_calls=0))


@pytest.mark.asyncio
async def test_delegation_rejects_hidden_fields_and_transitive_escalation():
    tool = HostTool("private")
    leaf = agent("leaf", [AIMessage(content="no")], tools=(tool,))
    child = agent("child", [AIMessage(content="no")], delegates=(AgentDelegation("leaf", leaf, (tool,)),))
    parent = agent("parent", [call("child", task="task")], delegates=(AgentDelegation("child", child),))
    with pytest.raises(AgentBoundaryError, match="Transitive"):
        await parent.run("root")


@pytest.mark.asyncio
async def test_ambient_stream_isolation():
    from qianzhi_harness.engine.streaming import emit_delta

    class Streaming(Scripted):
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            await emit_delta("private fragment")
            return AIMessage(content="answer")

    fragments = []
    token = set_stream_sink(fragments.append)
    try:
        a = Agent(AgentConfig("a", lambda: Streaming([], [])))
        assert (await a.run("root")).output == "answer"
        assert fragments == []
        await emit_delta("restored")
        assert fragments == ["restored"]
    finally:
        reset_stream_sink(token)
