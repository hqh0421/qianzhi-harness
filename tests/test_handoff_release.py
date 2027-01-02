"""Dynamic handoffs through the canonical AgentLoop, entirely offline."""

import asyncio
import json

import pytest

from qianzhi_harness import (
    Agent, AgentBoundaryError, AgentConfig, AgentDelegation, AgentLimits, AIMessage,
    ChatModelBase, EventType, HostTool, ModelDispatchHooks,
)
from qianzhi_harness.engine.streaming import (
    emit_delta, emit_reasoning_delta, reset_reasoning_sink, reset_stream_sink, set_reasoning_sink, set_stream_sink,
)
from qianzhi_harness.handoff import (
    HandoffDecision, HandoffError, HandoffRun, HandoffTarget,
)


class Model(ChatModelBase):
    def __init__(self, answer, tools=()):
        self.answer, self.tools = answer, tuple(tools)

    def bind_tools(self, tools):
        return Model(self.answer, tools)

    async def ainvoke(self, messages):
        return await self.answer(messages, self.tools)


def target(name, answer, *, tools=(), grants=(), delegates=(), system=""):
    return HandoffTarget(name, Agent(AgentConfig(
        name, lambda: Model(answer), system, tools, delegates,
    )), grants)


def decide(next_target, message):
    return AIMessage(content=json.dumps({"next_target": next_target, "message": message}))


def answer(next_target, message):
    async def invoke(messages, tools):
        return decide(next_target, message)
    return invoke


def call(name, **args):
    return AIMessage(tool_calls=[{"id": "provider-id", "name": name, "args": args}])


@pytest.mark.asyncio
async def test_dynamic_model_routing_isolated_context_tool_scope_and_metadata():
    received, scopes, observed, admitted, finished, fragments = [], [], [], [], [], []

    async def tool(args, scope):
        scopes.append((scope.tool_call_id, [m.content for m in scope.state["messages"]]))
        return "evidence"

    reader = HostTool("read", coroutine=tool)

    async def router(messages, tools):
        received.append(("router", [m.content for m in messages], [t.name for t in tools]))
        await emit_delta("not inherited text")
        await emit_reasoning_delta("synthetic reasoning fixture")
        return decide("finance" if "invoice" in messages[-1].content else "support", "explicit handoff")

    async def finance(messages, tools):
        received.append(("finance", [m.content for m in messages], [t.name for t in tools]))
        return call("read") if len(messages) == 2 else decide(None, "completed")

    async def never(messages, tools):
        raise AssertionError("Unselected participant dispatched")

    targets = (
        target("router", router, system="router secret"),
        target("finance", finance, tools=(reader,), grants=(reader,), system="finance only"),
        target("support", never),
    )
    def authorize(context):
        admitted.append(context)
        return True

    run = HandoffRun(
        targets, {"router": ("finance", "support"), "finance": (None,), "support": (None,)},
        "router", event_sink=observed.append,
        dispatch_hooks=ModelDispatchHooks(authorize=authorize, terminal=finished.append),
    )
    stream = set_stream_sink(fragments.append)
    reasoning = set_reasoning_sink(fragments.append)
    try:
        result = await run.run("invoice with private initial prompt")
    finally:
        reset_reasoning_sink(reasoning)
        reset_stream_sink(stream)
    assert result.run_id == run.run_id
    assert result.output == "completed"
    assert (result.model_calls, result.tool_calls) == (3, 1)
    assert [step.target_id for step in result.steps] == ["router", "finance"]
    assert len({step.invocation_id for step in result.steps}) == 2
    assert received[0] == ("router", ["router secret", "invoice with private initial prompt"], [])
    assert received[1] == ("finance", ["finance only", "explicit handoff"], ["read"])
    assert len(scopes) == 1 and scopes[0][0] == result.steps[1].invocation_id + ":provider-id"
    assert "router secret" not in scopes[0][1] and "invoice with private initial prompt" not in scopes[0][1]
    assert not fragments
    assert len(admitted) == len(finished) == 3
    assert {ctx.run_id for ctx in admitted} == {result.run_id}
    assert {ctx.parent_invocation_id for ctx in admitted} == {result.run_id}
    assert {ctx.invocation_id for ctx in admitted} == {step.invocation_id for step in result.steps}
    assert len({ctx.dispatch_id for ctx in admitted}) == 3
    assert [e.sequence for e in observed] == list(range(1, len(observed) + 1))
    assert all(e.run_id == result.run_id for e in observed)
    assert observed[0].type == EventType.RUN_START and observed[-1].type == EventType.RUN_END
    assert observed[0].depth == observed[-1].depth == 0
    assert "explicit handoff" not in repr(observed) and "router secret" not in repr(observed)
    assert "synthetic reasoning fixture" not in repr(observed)


@pytest.mark.asyncio
async def test_host_selector_plain_outputs_and_frozen_allowlist():
    presented = []

    async def plain(messages, tools):
        presented.append(messages[-1].content)
        return AIMessage(content="plain answer")

    route_values = ["worker"]
    routes = {"router": route_values, "worker": (None,)}
    def select(name, output):
        assert output == "plain answer"
        return HandoffDecision("worker", "approved subset") if name == "router" else HandoffDecision(None, output)

    run = HandoffRun((target("router", plain), target("worker", plain)), routes, "router", selector=select)
    route_values.clear()
    routes["router"] = (None,)
    result = await run.run("initial")
    assert result.output == "plain answer" and presented == ["initial", "approved subset"]
    assert result.model_calls == 2
    with pytest.raises(AgentBoundaryError, match="single-use"):
        await run.run("second")


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", [
    "not json",
    '{"next_target":null,"message":"x","tools":[]}',
    '{"next_target":"worker","next_target":null,"message":"x"}',
    '{"next_target":null,"message":""}',
    '{"next_target":true,"message":"x"}',
    '{"next_target":null,"message":42}',
    '{"message":"x"}',
    '["worker","x"]',
    '{"next_target":"../../bad","message":"x"}',
])
async def test_malformed_untrusted_decision_stops_without_extra_dispatch(raw):
    calls = []
    async def malformed(messages, tools):
        calls.append("router")
        return AIMessage(content=raw)

    async def never(messages, tools):
        calls.append("worker")
        return decide(None, "unexpected")

    run = HandoffRun((target("router", malformed), target("worker", never)),
                     {"router": ("worker", None), "worker": (None,)}, "router")
    with pytest.raises(HandoffError) as exc:
        await run.run("private task")
    assert exc.value.reason == "invalid-decision"
    assert exc.value.target_id == "router" and exc.value.run_id == run.run_id
    assert exc.value.model_calls == 1 and calls == ["router"]
    assert exc.value.__context__ is None
    assert raw not in str(exc.value) and not hasattr(exc.value, "output")


@pytest.mark.asyncio
@pytest.mark.parametrize("proposed", ["worker", "unknown", None])
async def test_route_denial_exact_edge_allowlist(proposed):
    called = []
    async def other(messages, tools):
        called.append(True)
        return decide(None, "must not run")

    run = HandoffRun((target("router", answer(proposed, "secret")), target("worker", other),
                      target("approved", other)),
                     {"router": ("approved",), "worker": (None,), "approved": (None,)}, "router")
    with pytest.raises(HandoffError) as exc:
        await run.run("private task")
    assert exc.value.reason == "route-not-authorized"
    assert exc.value.model_calls == 1 and not called
    assert "secret" not in str(exc.value)


@pytest.mark.asyncio
async def test_invalid_grants_preflight_blocks_every_factory():
    started = []
    def factory():
        started.append(True)
        return Model(answer(None, "never"))
    private = HostTool("secret")
    same_name = HostTool("secret")
    router = HandoffTarget("router", Agent(AgentConfig("router", factory)))
    worker = HandoffTarget("worker", Agent(AgentConfig("worker", factory, tools=(private,))), (same_name,))
    run = HandoffRun((router, worker), {"router": ("worker",), "worker": (None,)}, "router")
    with pytest.raises(AgentBoundaryError, match="capability"):
        await run.run("task")
    assert not started


@pytest.mark.asyncio
async def test_delegation_grant_cannot_exceed_handoff_grant():
    started = []
    real = HostTool("private")
    child = Agent(AgentConfig("child", lambda: Model(answer(None, "never")), tools=(real,)))
    def factory():
        started.append(True)
        return Model(answer(None, "never"))
    root = HandoffTarget("root", Agent(AgentConfig(
        "root", factory, delegates=(AgentDelegation("child", child, (real,)),),
    )))
    with pytest.raises(AgentBoundaryError, match="capability"):
        await HandoffRun((root,), {"root": (None,)}, "root").run("task")
    assert not started


@pytest.mark.asyncio
@pytest.mark.parametrize("max_handoffs,model_budget,reason,count", [
    (0, 4, "handoff-budget-exhausted", 1),
    (2, 12, "handoff-budget-exhausted", 3),
    (8, 2, "model-budget-exhausted", 2),
])
async def test_cycles_are_bounded_no_factory_or_call_after_budget(max_handoffs, model_budget, reason, count):
    started = []
    def factory():
        started.append(True)
        return Model(answer("again", "recurse"))
    again = HandoffTarget("again", Agent(AgentConfig("again", factory)))
    run = HandoffRun((again,), {"again": ("again",)}, "again",
                     max_handoffs=max_handoffs, limits=AgentLimits(max_model_calls=model_budget))
    with pytest.raises(HandoffError) as exc:
        await run.run("start")
    assert exc.value.reason == reason and exc.value.model_calls == count
    assert len(started) == count


@pytest.mark.asyncio
async def test_shared_tool_budget_including_nested_delegation_and_no_replay():
    calls = []
    child = Agent(AgentConfig("child", lambda: Model(answer(None, "child output"))))
    async def route(messages, tools):
        return call("delegate", task="small task") if len(messages) == 1 else decide("worker", "handoff")
    async def tool(args, scope):
        calls.append(scope.tool_call_id)
        return "read"
    read = HostTool("read", coroutine=tool)
    async def worker(messages, tools):
        return call("read") if len(messages) == 1 else decide(None, "done")
    targets = (target("router", route, delegates=(AgentDelegation("delegate", child),)),
               target("worker", worker, tools=(read,), grants=(read,)))
    routes = {"router": ("worker",), "worker": (None,)}
    result = await HandoffRun(targets, routes, "router",
                              limits=AgentLimits(max_model_calls=5, max_tool_calls=2)).run("task")
    assert (result.model_calls, result.tool_calls) == (5, 2)
    assert len(calls) == 1 and calls[0] == result.steps[1].invocation_id + ":provider-id"
    run = HandoffRun(targets, routes, "router", limits=AgentLimits(max_tool_calls=1))
    with pytest.raises(HandoffError) as exc:
        await run.run("task")
    assert exc.value.reason == "invocation-failed"
    assert exc.value.target_id == "worker"
    assert (exc.value.model_calls, exc.value.tool_calls) == (4, 1)
    assert len(calls) == 1
    with pytest.raises(AgentBoundaryError, match="single-use"):
        await run.run("task")


@pytest.mark.asyncio
async def test_provider_failure_never_returns_partial_text_or_replays():
    events, calls = [], []
    async def fail(messages, tools):
        calls.append("failed")
        raise RuntimeError("sensitive provider error")
    run = HandoffRun((target("router", answer("worker", "sensitive message")), target("worker", fail)),
                     {"router": ("worker",), "worker": (None,)}, "router", event_sink=events.append)
    with pytest.raises(HandoffError) as exc:
        await run.run("initial")
    assert exc.value.reason == "invocation-failed"
    assert exc.value.model_calls == 2 and calls == ["failed"]
    assert exc.value.__context__ is None
    assert "sensitive" not in str(exc.value)
    assert not hasattr(exc.value, "steps")
    assert events[-1].type == EventType.RUN_ERROR and events[-1].depth == 0


@pytest.mark.asyncio
async def test_cancelled_handoff_stops_next_admission():
    event, calls = asyncio.Event(), []
    async def block(messages, tools):
        event.set()
        try:
            await asyncio.Event().wait()
        finally:
            calls.append("cleaned")
    async def never(messages, tools):
        calls.append("bad")
        return decide(None, "never")
    observed = []
    run = HandoffRun((target("router", block), target("worker", never)),
                     {"router": ("worker",), "worker": (None,)}, "router", event_sink=observed.append)
    task = asyncio.create_task(run.run("task"))
    await asyncio.wait_for(event.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls == ["cleaned"]
    assert observed[-1].type == EventType.RUN_CANCELLED and observed[-1].depth == 0


@pytest.mark.asyncio
async def test_abort_after_selector_blocks_next_model():
    class Signal:
        stopped = False
        def check(self):
            if self.stopped:
                raise asyncio.CancelledError()
    signal = Signal()
    calls = []
    async def never(messages, tools):
        calls.append("bad")
        return decide(None, "never")
    def select(target_id, output):
        signal.stopped = True
        return HandoffDecision("worker", "stop")
    run = HandoffRun((target("router", answer("worker", "initial")), target("worker", never)),
                     {"router": ("worker",), "worker": (None,)}, "router", selector=select, abort_signal=signal)
    with pytest.raises(asyncio.CancelledError):
        await run.run("task")
    assert not calls


@pytest.mark.asyncio
async def test_selector_exception_and_async_return_fail_closed():
    a = target("router", answer(None, "message"))
    def fail(target_id, output):
        raise RuntimeError("selector private")
    async def asynchronous():
        return HandoffDecision(None, "unexpected")
    for select in (fail, lambda target_id, output: asynchronous(), lambda target_id, output: {"next_target": None}):
        run = HandoffRun((a,), {"router": (None,)}, "router", selector=select)
        with pytest.raises(HandoffError) as exc:
            await run.run("task")
        assert exc.value.reason == "invalid-decision"
        assert exc.value.__context__ is None and exc.value.model_calls == 1


def test_invalid_configuration_rejected_before_run():
    router = target("router", answer(None, "answer"))
    for targets, routes, entry, kwargs in (
        ((), {}, "router", {}),
        ((router, router), {"router": (None,)}, "router", {}),
        ((router,), {}, "router", {}),
        ((router,), {"router": ()}, "router", {}),
        ((router,), {"router": ("unknown",)}, "router", {}),
        ((router,), {"router": (None, None)}, "router", {}),
        ((router,), {"router": "router"}, "router", {}),
        ((router,), {"router": (None,)}, "invalid", {}),
        ((router,), {"router": (None,)}, "router", {"max_handoffs": True}),
        ((router,), {"router": (None,)}, "router", {"max_handoffs": 256}),
        ((router,), {"router": (None,)}, "router", {"limits": AgentLimits(max_depth=0)}),
    ):
        with pytest.raises(ValueError):
            HandoffRun(targets, routes, entry, **kwargs)


@pytest.mark.asyncio
async def test_native_gateway_route_uses_separate_requests_and_exact_handoff():
    """Real HTTP adapter talking solely to a synthetic ephemeral localhost server."""
    from qianzhi_harness import OpenAICompatibleChatModel
    received = []
    closed = asyncio.Event()
    async def handle(reader, writer):
        try:
            raw = await reader.readuntil(b"\r\n\r\n")
            headers = dict((k.lower(), v.strip()) for k, v in (
                line.split(b":", 1) for line in raw.split(b"\r\n")[1:] if b":" in line
            ))
            body = json.loads(await reader.readexactly(int(headers[b"content-length"])))
            request_id = headers[b"idempotency-key"].decode()
            messages = [m["content"] for m in body["messages"]]
            received.append((messages, request_id))
            content = (decide("worker", "approved subset") if messages[-1] == "initial private"
                       else decide(None, "answer")).content
            payload = json.dumps({
                "id": "chatcmpl-" + request_id, "object": "chat.completion", "model": "fixture",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            }).encode()
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n"
                         + f"Content-Length: {len(payload)}\r\nX-Request-Id: {request_id}\r\n\r\n".encode()
                         + payload)
            await writer.drain()
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass
            if len(received) == 2:
                closed.set()
    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    def factory():
        from uuid import uuid4
        return OpenAICompatibleChatModel(
            base_url=f"http://127.0.0.1:{port}/v1", model="fixture", api_key="synthetic",
            trust_env=False, retry_policy="pre_dispatch_only", max_retries=0, timeout=3,
            idempotency_key_factory=lambda: uuid4().hex, require_request_linked_identity=True,
            require_finish_reason=True,
        )
    targets = (HandoffTarget("route", Agent(AgentConfig("route", factory, "route only"))),
               HandoffTarget("worker", Agent(AgentConfig("worker", factory, "worker only"))))
    run = HandoffRun(targets, {"route": ("worker",), "worker": (None,)}, "route")
    try:
        result = await asyncio.wait_for(run.run("initial private"), 5)
        await asyncio.wait_for(closed.wait(), 2)
        assert result.output == "answer" and result.model_calls == 2
        assert [x[0] for x in received] == [["route only", "initial private"], ["worker only", "approved subset"]]
        assert received[0][1] != received[1][1]
    finally:
        server.close()
        await server.wait_closed()
