"""Actual canonical Agent high-level metadata observation and abort acceptance."""

import asyncio
import json
from dataclasses import asdict

import httpx
import pytest

from qianzhi_harness import (
    AIMessage, Agent, AgentBoundaryError, AgentConfig, AgentDelegation, AgentRun, AgentRunEvent,
    ChatModelBase, EventType, HostTool, OpenAICompatibleChatModel,
)
from qianzhi_harness.engine.streaming import emit_delta, emit_reasoning_delta, reset_reasoning_sink, reset_stream_sink
from qianzhi_harness.engine.streaming import set_reasoning_sink, set_stream_sink


class Abort:
    aborted = False

    def check(self):
        if self.aborted:
            raise asyncio.CancelledError()


class Model(ChatModelBase):
    def __init__(self, callback):
        self.callback = callback

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        return await self.callback(messages)


def call(name, args=None):
    return AIMessage(tool_calls=[{"name": name, "id": "private_call_id", "args": args or {}}])


def scripted(name, answers, *, tools=(), delegates=(), log=None):
    async def invoke(messages):
        if log is not None:
            log.append(messages)
        answer = answers.pop(0)
        await emit_delta("private_delta")
        await emit_reasoning_delta("private_reason")
        return answer

    return Agent(AgentConfig(name, lambda: Model(invoke), system_prompt="private_system", tools=tools, delegates=delegates))


@pytest.mark.asyncio
async def test_root_child_sequence_no_contents_and_ambient_isolation():
    raw, reasoning, events, effects = [], [], [], []
    async def tool(args, scope):
        effects.append(args)
        return "private_tool_result"

    import pydantic
    class Args(pydantic.BaseModel):
        value: str
    lookup = HostTool("private_lookup", args_schema=Args, coroutine=tool)
    child = scripted("private_child", [call("private_lookup", {"value": "private_argument"}),
                                      AIMessage(content="private_child_output")], tools=(lookup,))
    root = scripted("private_root", [call("private_delegate", {"task": "private_child_prompt"}),
                                    AIMessage(content="private_root_output")],
                    delegates=(AgentDelegation("private_delegate", child, (lookup,)),))
    stream, reason = set_stream_sink(raw.append), set_reasoning_sink(reasoning.append)
    try:
        result = await root.run("private_prompt", event_sink=events.append)
        assert raw == reasoning == []
        await emit_delta("restored")
        await emit_reasoning_delta("restored_reason")
        assert raw == ["restored"] and reasoning == ["restored_reason"]
    finally:
        reset_reasoning_sink(reason)
        reset_stream_sink(stream)

    assert result.output == "private_root_output" and len(effects) == 1
    assert all(isinstance(e, AgentRunEvent) for e in events)
    assert [e.sequence for e in events] == list(range(1, len(events) + 1))
    assert {e.run_id for e in events} == {result.run_id}
    root_ids = {e.invocation_id for e in events if e.depth == 0}
    child_ids = {e.invocation_id for e in events if e.depth == 1}
    assert root_ids == {result.run_id} and len(child_ids) == 1 and not root_ids & child_ids
    assert {e.parent_invocation_id for e in events if e.depth == 0} == {None}
    assert {e.parent_invocation_id for e in events if e.depth == 1} == {result.run_id}
    assert events[0].type == EventType.RUN_START and events[-1].type == EventType.RUN_END
    child_start = next(i for i,e in enumerate(events) if e.depth == 1 and e.type == EventType.RUN_START)
    child_end = next(i for i,e in enumerate(events) if e.depth == 1 and e.type == EventType.RUN_END)
    parent_tool_start = next(i for i,e in enumerate(events) if e.depth == 0 and e.type == EventType.TOOL_START)
    parent_tool_end = next(i for i,e in enumerate(events) if e.depth == 0 and e.type == EventType.TOOL_END)
    assert parent_tool_start < child_start < child_end < parent_tool_end
    for e in events:
        assert set(asdict(e)) == {"type","run_id","sequence","monotonic_ns","node_id","character_count",
                                  "invocation_id","parent_invocation_id","depth"}
        assert "private" not in json.dumps(asdict(e))
    assert any(e.type == EventType.MODEL_DELTA and e.character_count == len("private_delta") for e in events)
    assert any(e.type == EventType.MODEL_REASONING_DELTA for e in events)


@pytest.mark.asyncio
async def test_concurrent_runs_and_observer_failure_isolate_entire_composition():
    events1, events2, failures = [], [], []
    def failing_observer(e):
        failures.append(e)
        if e.type == EventType.RUN_START:
            raise RuntimeError("observer fault; no payload")
    def make():
        child = scripted("child", [AIMessage(content="child")])
        return scripted("root", [call("child_tool", {"task": "task"}), AIMessage(content="ok")],
                        delegates=(AgentDelegation("child_tool", child),))
    a,b,c = await asyncio.gather(make().run("a", event_sink=events1.append),
                                 make().new_run(event_sink=events2.append).run("b"),
                                 AgentRun(make()).run("c", event_sink=failing_observer))
    assert a.output == b.output == c.output == "ok"
    assert len(failures) == 1
    assert {e.run_id for e in events1} == {a.run_id}
    assert {e.run_id for e in events2} == {b.run_id}
    assert a.run_id != b.run_id != c.run_id


@pytest.mark.asyncio
async def test_observer_cancel_exception_isolated_not_task_cancel():
    async def observer(e):
        raise asyncio.CancelledError()
    assert (await scripted("agent", [AIMessage(content="ok")]).run("q", event_sink=observer)).output == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize("when", [EventType.RUN_START, EventType.MODEL_START, EventType.MODEL_END, EventType.TOOL_START])
async def test_abort_before_dispatch_or_after_model(when):
    abort, events, calls, effects, factories = Abort(), [], [], [], []
    async def invoke(messages):
        calls.append(1)
        return call("read")
    async def tool(args, scope):
        effects.append(1)
        return "never"
    def factory():
        factories.append(1)
        return Model(invoke)
    def observer(event):
        events.append(event)
        if event.type == when:
            abort.aborted = True
    agent = Agent(AgentConfig("agent", factory, tools=(HostTool("read", coroutine=tool),)))
    with pytest.raises(asyncio.CancelledError):
        await agent.run("q", event_sink=observer, abort_signal=abort)
    assert not effects
    assert calls == ([] if when in (EventType.RUN_START, EventType.MODEL_START) else [1])
    assert factories == ([] if when == EventType.RUN_START else [1])
    assert events[-1].type == EventType.RUN_CANCELLED
    assert all(e.type != EventType.RUN_END for e in events)
    if when == EventType.TOOL_START:
        assert any(e.type == EventType.TOOL_CANCELLED for e in events)


@pytest.mark.asyncio
async def test_child_abort_before_child_model_factory():
    abort, events, child_factories = Abort(), [], []
    async def reply(_):
        return AIMessage(content="never")
    def child_factory():
        child_factories.append(1)
        return Model(reply)
    child = Agent(AgentConfig("child", child_factory))
    root = scripted("root", [call("delegate", {"task": "test"})],
                    delegates=(AgentDelegation("delegate", child),))
    def observer(e):
        events.append(e)
        if e.depth == 1 and e.type == EventType.RUN_START:
            abort.aborted = True
    with pytest.raises(asyncio.CancelledError):
        await root.new_run(event_sink=observer, abort_signal=abort).run("q")
    assert not child_factories
    assert [(e.depth, e.type) for e in events if e.type == EventType.RUN_CANCELLED] == [
        (1, EventType.RUN_CANCELLED), (0, EventType.RUN_CANCELLED)]


@pytest.mark.asyncio
async def test_abort_in_validator_stops_real_tool_handler():
    abort, effects = Abort(), []
    def validate(args):
        abort.aborted = True
        return args
    async def tool(args, scope):
        effects.append(1)
        return "never"
    spec = HostTool("read", coroutine=tool, argument_validator=validate, timeout_s=1.0)
    root = scripted("root", [call("read")], tools=(spec,))
    with pytest.raises(asyncio.CancelledError):
        await root.run("q", abort_signal=abort)
    assert not effects


@pytest.mark.asyncio
async def test_abort_during_tool_does_not_replay_or_continue():
    abort, events, effects, log = Abort(), [], [], []
    async def tool(args, scope):
        effects.append("committed synthetic effect")
        abort.aborted = True  # a non-cooperative handler returns its actual result
        return "complete"
    root = scripted("root", [call("read"), AIMessage(content="never")], tools=(HostTool("read", coroutine=tool),), log=log)
    run = root.new_run(abort_signal=abort, event_sink=events.append)
    with pytest.raises(asyncio.CancelledError):
        await run.run("q")
    assert effects == ["committed synthetic effect"] and len(log) == 1
    assert EventType.TOOL_END in [e.type for e in events]  # truthful returned handler result
    assert events[-1].type == EventType.RUN_CANCELLED
    with pytest.raises(AgentBoundaryError, match="single-use"):
        await run.run("q")
    assert len(effects) == 1


@pytest.mark.asyncio
async def test_task_cancel_in_tool_propagates_no_model_replay():
    entered, events, effects, log = asyncio.Event(), [], [], []
    async def tool(args, scope):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            effects.append("handler cleanup")
    a = scripted("agent", [call("read"), AIMessage(content="never")],
                 tools=(HostTool("read", coroutine=tool),), log=log)
    task = asyncio.create_task(a.run("q", event_sink=events.append))
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert effects == ["handler cleanup"] and len(log)==1
    assert any(e.type == EventType.TOOL_CANCELLED for e in events)
    assert events[-1].type == EventType.RUN_CANCELLED


@pytest.mark.asyncio
async def test_cancel_after_model_returns_final_does_not_claim_success():
    abort, events = Abort(), []
    def observer(event):
        events.append(event)
        if event.type == EventType.MODEL_END:
            abort.aborted = True
    with pytest.raises(asyncio.CancelledError):
        await scripted("agent", [AIMessage(content="done")]).run("q", event_sink=observer, abort_signal=abort)
    assert events[-1].type == EventType.RUN_CANCELLED and EventType.RUN_END not in [e.type for e in events]


@pytest.mark.asyncio
async def test_abort_on_native_retry_blocks_second_http_request():
    abort, calls = Abort(), []
    def request(req):
        calls.append(req.method)
        abort.aborted = True
        return httpx.Response(429, headers={"Retry-After": "0"})
    async with httpx.AsyncClient(transport=httpx.MockTransport(request)) as client:
        a = Agent(AgentConfig("agent", lambda: OpenAICompatibleChatModel(client=client, max_retries=3)))
        with pytest.raises(asyncio.CancelledError):
            await a.run("q", abort_signal=abort)
    assert calls == ["POST"]


@pytest.mark.asyncio
async def test_high_level_failure_never_emits_run_end():
    events=[]
    with pytest.raises(AgentBoundaryError):
        await scripted("agent", [call("absent")]).run("q", event_sink=events.append)
    assert events[-1].type == EventType.RUN_ERROR
    assert EventType.RUN_END not in [e.type for e in events]


@pytest.mark.asyncio
async def test_ambient_core_observer_does_not_receive_unobserved_agent():
    from qianzhi_harness import HumanMessage, InMemoryAgentStore, create_harness_loop
    from qianzhi_harness.events import emit_event
    outer_events = []
    async def tool(args, scope):
        async def child(messages):
            await emit_event(EventType.MODEL_DELTA, count=999)
            return AIMessage(content="inner")
        def factory():
            return Model(child)
        assert (await Agent(AgentConfig("inner", factory)).run("q")).output == "inner"
        return "outer"
    answers = [call("child"), AIMessage(content="done")]
    async def model(messages):
        return answers.pop(0)
    loop = create_harness_loop(model=Model(model), tools=[HostTool("child", coroutine=tool)],
                               checkpointer=InMemoryAgentStore())
    await loop.ainvoke({"messages":[HumanMessage(content="q")]},{"configurable":{"thread_id":"outer"}},
                       event_sink=outer_events.append)
    assert sum(e.type == EventType.RUN_START for e in outer_events) == 1
    assert sum(e.type == EventType.MODEL_START for e in outer_events) == 2
    assert not any(e.character_count == 999 for e in outer_events)


@pytest.mark.asyncio
async def test_explicit_task_cancellation_in_observer_no_dispatch():
    calls, events = [], []
    async def invoke(messages):
        calls.append(1)
        return AIMessage(content="never")
    async def observer(e):
        events.append(e)
        if e.type == EventType.MODEL_START:
            asyncio.current_task().cancel()
            await asyncio.sleep(0)
    task = asyncio.create_task(Agent(AgentConfig("agent", lambda: Model(invoke))).run("q",event_sink=observer))
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not calls and events[-1].type == EventType.RUN_CANCELLED


@pytest.mark.asyncio
async def test_preaborted_signal_and_repeated_root_isolation():
    abort=Abort();abort.aborted=True;events=[]
    root=scripted("agent",[AIMessage(content="never")])
    with pytest.raises(asyncio.CancelledError):
        await root.run("q",abort_signal=abort,event_sink=events.append)
    assert [e.type for e in events]==[EventType.RUN_START,EventType.RUN_CANCELLED]
    previous=set()
    for i in range(24):
        events=[]
        result=await scripted("agent",[AIMessage(content="answer")]).run("q",event_sink=events.append)
        assert result.run_id not in previous
        previous.add(result.run_id)
        assert {e.run_id for e in events}=={result.run_id}
        assert [e.sequence for e in events]==list(range(1,len(events)+1))


@pytest.mark.asyncio
async def test_direct_core_observer_abort_before_tool_dispatch():
    from qianzhi_harness import HumanMessage, InMemoryAgentStore, create_harness_loop
    abort, effects, events = Abort(), [], []
    async def invoke(messages):
        return call("tool")
    async def tool(args, scope):
        effects.append(1)
        return "never"
    def observer(e):
        events.append(e)
        if e.type == EventType.TOOL_START:
            abort.aborted = True
    loop=create_harness_loop(model=Model(invoke),tools=[HostTool("tool",coroutine=tool)],checkpointer=InMemoryAgentStore())
    with pytest.raises(asyncio.CancelledError):
        await loop.ainvoke({"messages":[HumanMessage(content="q")]},{"configurable":{"thread_id":"core"}},
                           abort_signal=abort,event_sink=observer)
    assert not effects and events[-1].type==EventType.RUN_CANCELLED
    assert EventType.TOOL_CANCELLED in [e.type for e in events]
    assert all(set(asdict(e))=={"type","run_id","sequence","monotonic_ns","node_id","character_count"} for e in events)


@pytest.mark.asyncio
async def test_invalid_awaitable_abort_adapter_fails_before_dispatch():
    calls=[]
    async def invalid():
        return None
    class WrongAbort:
        def check(self):
            return invalid()
    async def invoke(messages):
        calls.append(1)
        return AIMessage(content="never")
    with pytest.raises(TypeError,match="synchronous"):
        await Agent(AgentConfig("agent",lambda:Model(invoke))).run("q",abort_signal=WrongAbort())
    assert not calls


@pytest.mark.asyncio
async def test_terminal_observer_task_cancel_has_one_terminal_event():
    events=[]
    async def observer(event):
        events.append(event.type)
        if event.type==EventType.RUN_END:
            asyncio.current_task().cancel()
            await asyncio.sleep(0)
    task=asyncio.create_task(scripted("agent",[AIMessage(content="done")]).run("q",event_sink=observer))
    with pytest.raises(asyncio.CancelledError):
        await task
    assert events.count(EventType.RUN_END)==1 and EventType.RUN_CANCELLED not in events


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", [EventType.MODEL_END, EventType.TOOL_END, EventType.TOOL_ERROR])
async def test_completed_node_terminal_delivery_cannot_emit_second_terminal(terminal):
    from qianzhi_harness import ToolMessage
    events, effects = [], []
    async def observer(e):
        events.append(e)
        if e.type == terminal:
            asyncio.current_task().cancel()
            await asyncio.sleep(0)
    async def tool(args, scope):
        effects.append(1)
        if terminal == EventType.TOOL_ERROR:
            return ToolMessage(content="synthetic error", tool_call_id=scope.tool_call_id, status="error")
        return "completed"
    agent = scripted("agent", [AIMessage(content="complete")] if terminal == EventType.MODEL_END else
                     [call("tool"), AIMessage(content="never")], tools=(HostTool("tool", coroutine=tool),))
    task = asyncio.create_task(agent.run("q", event_sink=observer))
    with pytest.raises(asyncio.CancelledError):
        await task
    actual = next(e for e in events if e.type == terminal)
    attempted_terminals = {EventType.MODEL_END, EventType.MODEL_ERROR, EventType.MODEL_CANCELLED,
                           EventType.TOOL_END, EventType.TOOL_ERROR, EventType.TOOL_CANCELLED, EventType.TOOL_SUSPENDED}
    assert [e.type for e in events if e.node_id == actual.node_id and e.type in attempted_terminals] == [terminal]
    assert effects == ([] if terminal == EventType.MODEL_END else [1])
    assert events[-1].type == EventType.RUN_CANCELLED


@pytest.mark.asyncio
async def test_suspended_tool_terminal_delivery_has_no_duplicate():
    from qianzhi_harness import HumanMessage, InMemoryAgentStore, create_harness_loop, request_approval
    events=[]
    async def invoke(messages):
        return call("approve")
    async def approve(args, scope):
        request_approval({"call_id":scope.tool_call_id,"approval_key":"test"})
    async def observer(e):
        events.append(e)
        if e.type==EventType.TOOL_SUSPENDED:
            asyncio.current_task().cancel()
            await asyncio.sleep(0)
    loop=create_harness_loop(model=Model(invoke),tools=[HostTool("approve",coroutine=approve)],checkpointer=InMemoryAgentStore())
    task=asyncio.create_task(loop.ainvoke({"messages":[HumanMessage(content="q")]},
                                          {"configurable":{"thread_id":"core"}},event_sink=observer))
    with pytest.raises(asyncio.CancelledError):
        await task
    actual=next(e for e in events if e.type==EventType.TOOL_SUSPENDED)
    assert [e.type for e in events if e.node_id==actual.node_id]==[EventType.TOOL_START,EventType.TOOL_SUSPENDED]
    assert events[-1].type==EventType.RUN_CANCELLED


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["authorize", "approve"])
@pytest.mark.parametrize("synchronous", [False, True])
async def test_function_tool_policy_abort_prevents_handler_dispatch(phase, synchronous):
    from pydantic import BaseModel
    from qianzhi_harness import HostContext, function_tool
    abort, effects, policies = Abort(), [], []
    class Args(BaseModel):
        pass
    async def policy(_args, _scope, _context):
        policies.append(phase)
        await asyncio.sleep(0)
        abort.aborted = True
        return True
    def sync_handler():
        effects.append(1)
        return "never"
    async def async_handler():
        effects.append(1)
        return "never"
    tool = function_tool(sync_handler if synchronous else async_handler, name="tool", args_schema=Args,
                         host_context=HostContext("synthetic"), **{phase:policy})
    a = scripted("agent",[call("tool")],tools=(tool,))
    with pytest.raises(asyncio.CancelledError):
        await a.run("q",abort_signal=abort)
    assert policies == [phase] and effects == []


@pytest.mark.asyncio
async def test_function_tool_checks_actual_sync_worker_entry(monkeypatch):
    from pydantic import BaseModel
    from qianzhi_harness import function_tool
    abort, effects, worker_entered = Abort(), [], []
    class Args(BaseModel):
        pass
    def function():
        effects.append(1)
        return "never"
    orig = asyncio.to_thread
    async def to_thread(fn,*args,**kwargs):
        def delayed():
            worker_entered.append(1)
            abort.aborted = True
            return fn(*args,**kwargs)
        return await orig(delayed)
    monkeypatch.setattr(asyncio,"to_thread",to_thread)
    tool=function_tool(function,name="tool",args_schema=Args)
    with pytest.raises(asyncio.CancelledError):
        await scripted("agent",[call("tool")],tools=(tool,)).run("q",abort_signal=abort)
    assert worker_entered == [1] and effects == []


@pytest.mark.asyncio
async def test_mcp_cancel_while_waiting_lock_does_not_dispatch_or_mark_seen():
    pytest.importorskip("mcp")
    jsonschema=pytest.importorskip("jsonschema")
    import sys
    from types import SimpleNamespace
    from qianzhi_harness.mcp import MCPConnector,MCPServerConfig,_Connection
    from qianzhi_harness.engine import ToolScope
    from qianzhi_harness.engine.streaming import set_stream_abort_check,reset_stream_abort_check
    cfg=MCPServerConfig(namespace="local",command=sys.executable,allowed_tools=frozenset({"read"}))
    connector=MCPConnector([cfg])
    connector._active=True
    dispatch=[]
    async def call_tool(name,arguments):
        dispatch.append((name,arguments))
        return SimpleNamespace(content=[],structuredContent={"ok":True},isError=False)
    conn=_Connection(cfg,SimpleNamespace(call_tool=call_tool))
    tool=connector._make_tool(conn,SimpleNamespace(name="read",description="read"),"mcp_local__read",
                              jsonschema.Draft202012Validator({"type":"object","properties":{},"additionalProperties":False}))
    abort=Abort();tok=set_stream_abort_check(abort.check)
    await conn.lock.acquire()
    task=asyncio.create_task(tool.ainvoke({},scope=ToolScope("call-1")))
    try:
        await asyncio.sleep(0)
        assert not task.done()
        abort.aborted=True
        conn.lock.release()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert dispatch==[] and conn.seen==set() and not conn.quarantined
    finally:
        if conn.lock.locked():
            conn.lock.release()
        reset_stream_abort_check(tok)
    # Fresh host test invocation explicitly authorized; canceled-before-dispatch
    # did not consume its ID or quarantine a connection.
    result=await tool.ainvoke({},scope=ToolScope("call-1"))
    assert result.status=="success" and dispatch==[("read",{})]
