"""Bounded parallel host tasks exercise actual AgentLoop; no provider/network."""
import asyncio

import pytest

from qianzhi_harness import (
    Agent, AgentBoundaryError, AgentConfig, AgentDelegation, AgentLimits, AgentTask,
    AIMessage, ChatModelBase, EventType, HostTool, ModelDispatchHooks,
    ParallelAgentError, ParallelAgentRun,
)
from qianzhi_harness.engine.streaming import emit_delta, reset_stream_sink, set_stream_sink


class Model(ChatModelBase):
    def __init__(self, fn, tools=()):
        self.fn, self.tools = fn, tuple(tools)

    def bind_tools(self, tools):
        return Model(self.fn, tools)

    async def ainvoke(self, messages):
        return await self.fn(messages, self.tools)


def agent(name, fn, *, tools=(), delegates=(), system=""):
    return Agent(AgentConfig(name, lambda: Model(fn), system, tools, delegates))


async def reply(messages, tools):
    return AIMessage(content="ok")


def call(name, **kwargs):
    return AIMessage(tool_calls=[{"id": "same-provider-id", "name": name, "args": kwargs}])


@pytest.mark.asyncio
async def test_bounded_fan_out_and_ordered_join_real_loop():
    second_started = asyncio.Event()
    third_started = asyncio.Event()
    active = 0
    peak = 0
    completion = []
    received = {}

    def task(name, wait=None, signal=None):
        async def answer(messages, tools):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            received[name] = [message.content for message in messages]
            try:
                if signal:
                    signal.set()
                if wait:
                    await wait.wait()
                completion.append(name)
                return AIMessage(content=name)
            finally:
                active -= 1
        return AgentTask(name, agent(name, answer, system=name + " only"), "task " + name)

    # A waits for C; B starts with A and finishes first, allowing C to run.
    run = ParallelAgentRun((task("a", third_started), task("b", signal=second_started),
                            task("c", signal=third_started)), max_concurrency=2)
    result = await asyncio.wait_for(run.run(), 2)
    assert second_started.is_set() and peak == 2
    assert completion[0] == "b"
    assert [(item.task_id, item.output) for item in result.tasks] == [("a", "a"), ("b", "b"), ("c", "c")]
    assert len({item.invocation_id for item in result.tasks}) == 3
    assert (result.model_calls, result.tool_calls) == (3, 0)
    assert received == {key: [key + " only", "task " + key] for key in ("a", "b", "c")}
    with pytest.raises(AgentBoundaryError, match="single-use"):
        await run.run()


@pytest.mark.asyncio
async def test_bad_grant_preflight_prevents_every_model_factory():
    started = []
    async def answer(messages, tools):
        started.append(True)
        return AIMessage(content="unexpected")
    real, same_name = HostTool("private"), HostTool("private")
    valid = AgentTask("valid", agent("valid", answer), "task")
    bad = AgentTask("bad", agent("bad", answer, tools=(real,)), "task", (same_name,))
    with pytest.raises(AgentBoundaryError, match="capability"):
        await ParallelAgentRun((valid, bad), 2).run()
    assert not started


@pytest.mark.asyncio
async def test_failure_cancels_and_drains_siblings_and_withholds_join():
    blocker_started = asyncio.Event()
    cleaned = asyncio.Event()
    queued = []
    events = []

    async def fail(messages, tools):
        await blocker_started.wait()
        raise RuntimeError("private exception")

    async def block(messages, tools):
        blocker_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    async def later(messages, tools):
        queued.append(True)
        return AIMessage(content="never")

    run = ParallelAgentRun(tuple(AgentTask(n, agent(n, fn), "private")
                                 for n, fn in (("fail", fail), ("block", block), ("later", later))),
                           2, event_sink=events.append)
    with pytest.raises(ParallelAgentError) as exc:
        await asyncio.wait_for(run.run(), 2)
    assert exc.value.task_id == "fail"
    assert exc.value.model_calls == 2
    assert "private exception" not in str(exc.value)
    assert cleaned.is_set() and not queued
    assert events[-1].type == EventType.RUN_ERROR and events[-1].depth == 0


@pytest.mark.asyncio
async def test_parent_cancellation_drains_active_tasks_without_launching_queued():
    started_twice = asyncio.Event()
    active, cleaned = [], []

    async def block(messages, tools):
        active.append(True)
        if len(active) == 2:
            started_twice.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.append(True)

    events = []
    run = ParallelAgentRun(tuple(AgentTask(f"t{i}", agent(f"a{i}", block), "task") for i in range(3)),
                           2, event_sink=events.append)
    running = asyncio.create_task(run.run())
    await asyncio.wait_for(started_twice.wait(), 2)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert len(active) == len(cleaned) == 2
    assert events[-1].type == EventType.RUN_CANCELLED and events[-1].depth == 0


@pytest.mark.asyncio
async def test_child_cancellation_stops_batch_no_queued_dispatch():
    active = asyncio.Event()
    cleaned = asyncio.Event()
    queued = []

    async def cancel(messages, tools):
        await active.wait()
        raise asyncio.CancelledError()

    async def sibling(messages, tools):
        active.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    async def later(messages, tools):
        queued.append(True)
        return AIMessage(content="never")

    run = ParallelAgentRun(tuple(AgentTask(name, agent(name, fn), "task")
                                 for name, fn in (("cancel", cancel), ("sibling", sibling), ("later", later))), 2)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(run.run(), 2)
    assert cleaned.is_set() and not queued


@pytest.mark.asyncio
async def test_cooperative_abort_after_model_prevents_tool_dispatch():
    called = []
    class Abort:
        stopped = False
        def check(self):
            if self.stopped:
                raise asyncio.CancelledError()
    signal = Abort()
    async def tool(args, scope):
        called.append(True)
        return "not allowed"
    read = HostTool("read", coroutine=tool)
    async def answer(messages, tools):
        signal.stopped = True
        return call("read")
    task = AgentTask("a", agent("a", answer, tools=(read,)), "task", (read,))
    with pytest.raises(asyncio.CancelledError):
        await ParallelAgentRun((task,), 1, abort_signal=signal).run()
    assert not called


@pytest.mark.asyncio
async def test_shared_tool_budget_is_enforced_at_dispatch_and_no_replay():
    entered = asyncio.Event()
    writes = []
    cancelled = []
    async def read(args, scope):
        writes.append(scope.tool_call_id)
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(True)
    tool = HostTool("read", coroutine=read)
    async def first(messages, tools):
        return call("read")
    async def second(messages, tools):
        await entered.wait()
        return call("read")

    tasks = tuple(AgentTask(n, agent(n, fn, tools=(tool,)), "task", (tool,))
                  for n, fn in (("first", first), ("second", second)))
    with pytest.raises(ParallelAgentError) as exc:
        await asyncio.wait_for(ParallelAgentRun(tasks, 2, limits=AgentLimits(max_tool_calls=1)).run(), 2)
    assert exc.value.model_calls == 2 and exc.value.tool_calls == 1
    assert len(writes) == len(cancelled) == 1


@pytest.mark.asyncio
async def test_parallel_nested_delegation_shares_total_model_and_tool_counts():
    child = agent("child", reply)
    async def parent_answer(messages, tools):
        return call("child", task="delegated") if len(messages) == 1 else AIMessage(content="done")
    parent = agent("parent", parent_answer, delegates=(AgentDelegation("child", child),))
    tasks = (AgentTask("one", parent, "one"), AgentTask("two", parent, "two"))
    result = await ParallelAgentRun(tasks, 2, AgentLimits(max_model_calls=6, max_tool_calls=2)).run()
    assert (result.model_calls, result.tool_calls) == (6, 2)
    assert [item.output for item in result.tasks] == ["done", "done"]
    with pytest.raises(ParallelAgentError) as exc:
        await ParallelAgentRun(tasks, 2, AgentLimits(max_model_calls=5, max_tool_calls=2)).run()
    assert exc.value.model_calls == 5


@pytest.mark.asyncio
async def test_shared_observer_and_hooks_use_distinct_invocations_no_ambient_text():
    observed, admitted, finished, fragments = [], [], [], []
    async def answer(messages, tools):
        await emit_delta("private text")
        await asyncio.sleep(0)
        return AIMessage(content="final")

    async def sink(event):
        await asyncio.sleep(0)
        observed.append(event)

    def authorize(context):
        admitted.append(context)
        return True

    def terminal(outcome):
        finished.append(outcome)

    tasks = tuple(AgentTask(n, agent(n, answer), "task") for n in ("a", "b"))
    token = set_stream_sink(fragments.append)
    try:
        result = await ParallelAgentRun(tasks, 2, event_sink=sink,
                                        dispatch_hooks=ModelDispatchHooks(authorize=authorize, terminal=terminal)).run()
    finally:
        reset_stream_sink(token)
    assert not fragments
    assert len(admitted) == len(finished) == 2
    assert {ctx.run_id for ctx in admitted} == {result.run_id}
    assert {ctx.parent_invocation_id for ctx in admitted} == {result.run_id}
    assert len({ctx.dispatch_id for ctx in admitted}) == 2
    assert {ctx.invocation_id for ctx in admitted} == {t.invocation_id for t in result.tasks}
    assert [e.sequence for e in observed] == list(range(1, len(observed) + 1))
    assert all(e.run_id == result.run_id for e in observed)
    assert observed[0].type == EventType.RUN_START and observed[-1].type == EventType.RUN_END
    assert observed[0].depth == observed[-1].depth == 0


def test_invalid_batch_parameters():
    t = AgentTask("one", agent("one", reply), "task")
    for tasks, limit, limits in (
        ((), 1, AgentLimits()), ((t, t), 2, AgentLimits()), ((t,), True, AgentLimits()),
        ((t,), 0, AgentLimits()), ((t,), 2, AgentLimits()), ((t,), 1, AgentLimits(max_depth=0)),
        ((t, AgentTask("two", t.agent, "task")), 1, AgentLimits(max_model_calls=1)),
    ):
        with pytest.raises(ValueError):
            ParallelAgentRun(tasks, limit, limits)


@pytest.mark.asyncio
async def test_same_provider_tool_id_is_namespaced_and_scope_isolated():
    scopes = []
    async def read(args, scope):
        scopes.append((scope.tool_call_id, [m.content for m in scope.state["messages"]]))
        scope.state["messages"].clear()
        return "evidence"
    tool = HostTool("read", coroutine=read)
    async def answer(messages, tools):
        return call("read") if len(messages) == 1 else AIMessage(content="final")
    tasks = tuple(AgentTask(n, agent(n, answer, tools=(tool,)), "prompt " + n, (tool,))
                  for n in ("a", "b"))
    result = await ParallelAgentRun(tasks, 2).run()
    assert (result.model_calls, result.tool_calls) == (4, 2)
    assert {x[0] for x in scopes} == {t.invocation_id + ":same-provider-id" for t in result.tasks}
    assert all(not ("prompt a" in x[1] and "prompt b" in x[1]) for x in scopes)


@pytest.mark.asyncio
async def test_observer_error_isolated_across_parallel_batch():
    calls = []
    def sink(event):
        calls.append(event)
        raise RuntimeError("observer failed")
    tasks = tuple(AgentTask(n, agent(n, reply), "task") for n in ("a", "b"))
    result = await ParallelAgentRun(tasks, 2, event_sink=sink).run()
    assert len(calls) == 1
    assert tuple(t.output for t in result.tasks) == ("ok", "ok")


@pytest.mark.asyncio
async def test_model_generated_parallel_tool_calls_still_rejected():
    side_effects = []
    async def write(args, scope):
        side_effects.append(True)
        return "wrong"
    tool = HostTool("write", coroutine=write)
    async def answer(messages, tools):
        return AIMessage(tool_calls=[{"id": n, "name": "write", "args": {}} for n in ("a", "b")])
    task = AgentTask("task", agent("worker", answer, tools=(tool,)), "task", (tool,))
    with pytest.raises(ParallelAgentError):
        await ParallelAgentRun((task,), 1).run()
    assert side_effects == []


@pytest.mark.asyncio
@pytest.mark.parametrize("wrong_identity", [False, True])
async def test_native_gateway_loopback_concurrent_independent_requests(wrong_identity):
    """Actual HTTP adapter on a port allocated by the test, no model server."""
    import json
    from uuid import uuid4
    from qianzhi_harness import OpenAICompatibleChatModel

    both = asyncio.Event()
    closed = asyncio.Event()
    calls = []
    finished = 0

    async def handle(reader, writer):
        nonlocal finished
        try:
            raw = await reader.readuntil(b"\r\n\r\n")
            headers = dict((key.lower(), value.strip()) for key, value in
                           (line.split(b":", 1) for line in raw.split(b"\r\n")[1:] if b":" in line))
            body = json.loads(await reader.readexactly(int(headers[b"content-length"])))
            prompt = body["messages"][-1]["content"]
            key = headers[b"idempotency-key"].decode()
            calls.append((prompt, key, headers.get(b"authorization"), raw.split(b"\r\n")[0]))
            if len(calls) == 2:
                both.set()
            await asyncio.wait_for(both.wait(), 2)
            response_key = "wrong" if wrong_identity and prompt == "query b" else key
            data = json.dumps({
                "id": "chatcmpl-" + response_key, "object": "chat.completion", "model": "fixture",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": prompt},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            }).encode()
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n"
                         + f"Content-Length: {len(data)}\r\nX-Request-Id: {response_key}\r\n\r\n".encode()
                         + data)
            await writer.drain()
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass
            finished += 1
            if finished == 2:
                closed.set()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    def factory():
        return OpenAICompatibleChatModel(
            base_url=f"http://127.0.0.1:{port}/v1", model="fixture", api_key="synthetic",
            trust_env=False, retry_policy="pre_dispatch_only", max_retries=0, timeout=3,
            idempotency_key_factory=lambda: uuid4().hex, require_request_linked_identity=True,
            require_finish_reason=True,
        )

    tasks = tuple(AgentTask(n, Agent(AgentConfig(n, factory)), "query " + n) for n in ("a", "b"))
    run = ParallelAgentRun(tasks, 2)
    try:
        if wrong_identity:
            with pytest.raises(ParallelAgentError) as failure:
                await asyncio.wait_for(run.run(), 5)
            assert failure.value.run_id == run.run_id and failure.value.task_id == "b"
            assert failure.value.model_calls == 2
        else:
            result = await asyncio.wait_for(run.run(), 5)
            assert [task.output for task in result.tasks] == ["query a", "query b"]
            assert result.run_id == run.run_id
        await asyncio.wait_for(closed.wait(), 2)
        assert len(calls) == 2
        assert {x[0] for x in calls} == {"query a", "query b"}
        assert len({x[1] for x in calls}) == 2
        assert all(x[2:] == (b"Bearer synthetic", b"POST /v1/chat/completions HTTP/1.1") for x in calls)
    finally:
        server.close()
        await server.wait_closed()
