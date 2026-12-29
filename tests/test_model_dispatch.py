"""Public model dispatch context, trusted host policy and explicit receipts."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import httpx
import pytest

from qianzhi_harness import (
    Agent,
    AgentConfig,
    AgentDelegation,
    AIMessage,
    ChatModelBase,
    EventType,
    HostTool,
    HumanMessage,
    InMemoryAgentStore,
    ModelDispatchDenied,
    ModelDispatchHookError,
    ModelDispatchHooks,
    ModelReceipt,
    OpenAICompatibleChatModel,
    create_harness_loop,
    current_model_dispatch,
    report_model_receipt,
)
from qianzhi_harness.engine.streaming import emit_delta, reset_stream_sink, set_stream_sink


class Model(ChatModelBase):
    def __init__(self, callback):
        self.callback = callback

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        return await self.callback(messages)


def make_agent(callback, *, tools=(), delegates=()):
    return Agent(AgentConfig("synthetic", lambda: Model(callback), tools=tools, delegates=delegates))


def tool_call(name, args=None):
    return AIMessage(tool_calls=[{"name": name, "id": "synthetic_call", "args": args or {}}])


def loop_for(model, tools=()):
    return create_harness_loop(model=model, tools=tools, checkpointer=InMemoryAgentStore(),
                               strict_tool_batches=True)


async def invoke_loop(loop, **kwargs):
    return await loop.ainvoke({"messages": [HumanMessage(content="private_prompt")]},
                              {"configurable": {"thread_id": "untrusted-thread-label"}}, **kwargs)


async def test_concurrent_root_and_child_ids_and_observer_isolation():
    async def run_one(label):
        admissions, completions, events, contexts, effects = [], [], [], [], []

        async def admit(context):
            assert current_model_dispatch() is None
            admissions.append(context)
            await asyncio.sleep(0)
            return True

        async def terminal(outcome):
            assert current_model_dispatch() is None
            completions.append(outcome)

        async def observer(event):
            assert current_model_dispatch() is None
            events.append(event)

        async def lookup(args, scope):
            assert current_model_dispatch() is None
            effects.append(scope.tool_call_id)
            return "synthetic evidence"

        reader = HostTool("lookup", coroutine=lookup)
        root_turns, child_turns = 0, 0

        async def model_reply(child, messages):
            nonlocal root_turns, child_turns
            context = current_model_dispatch()
            assert context is not None
            contexts.append(context)
            await emit_delta("private_delta")
            await asyncio.sleep(0)
            assert current_model_dispatch() is context
            report_model_receipt(context, ModelReceipt("attempt_1", label + "_receipt", {"input_tokens": 7}))
            # No implicit model-provided usage is accepted as a receipt.
            if child:
                child_turns += 1
                return tool_call("lookup") if child_turns == 1 else AIMessage(content="child output")
            root_turns += 1
            return tool_call("delegate", {"task": "child prompt"}) if root_turns == 1 else AIMessage(content="root output")

        async def child_reply(messages):
            return await model_reply(True, messages)

        async def root_reply(messages):
            return await model_reply(False, messages)

        child = make_agent(child_reply, tools=(reader,))
        root = make_agent(root_reply, delegates=(AgentDelegation("delegate", child, (reader,)),))
        result = await root.new_run(dispatch_hooks=ModelDispatchHooks(admit, terminal),
                                    event_sink=observer).run("root private")
        assert result.output == "root output" and result.model_calls == 4 and result.tool_calls == 2
        assert len(effects) == 1
        assert len(admissions) == len(completions) == len(contexts) == 4
        assert {id(c) for c in admissions} == {id(c) for c in contexts}
        assert all(c.context is context for c, context in zip(completions, contexts))
        assert all(c.status == "returned" and c.receipts[0].usage == {"input_tokens": 7} for c in completions)
        assert {c.run_id for c in contexts} == {result.run_id}
        assert {c.invocation_id for c in contexts if c.depth == 0} == {result.run_id}
        children = {c.invocation_id for c in contexts if c.depth == 1}
        assert len(children) == 1 and result.run_id not in children
        assert {c.parent_invocation_id for c in contexts if c.depth == 1} == {result.run_id}
        assert {c.parent_invocation_id for c in contexts if c.depth == 0} == {None}
        assert {e.node_id for e in events if e.type == EventType.MODEL_START} == {c.dispatch_id for c in contexts}
        assert {e.run_id for e in events} == {result.run_id}
        assert all("private" not in repr(e) and label + "_receipt" not in repr(e) for e in events)
        return {c.dispatch_id for c in contexts}, result.run_id

    a, b = await asyncio.gather(run_one("a"), run_one("b"))
    assert not a[0] & b[0] and a[1] != b[1]
    assert current_model_dispatch() is None


@pytest.mark.parametrize("allowed", [False, None, 1, "true"])
@pytest.mark.parametrize("high_level", [False, True])
async def test_deny_before_adapter_dispatch(allowed, high_level):
    calls, admissions, outcomes = [], [], []

    async def provider(_):
        calls.append(1)
        return AIMessage(content="never")

    def authorize(context):
        admissions.append(context)
        return allowed

    hooks = ModelDispatchHooks(authorize, outcomes.append)
    with pytest.raises(ModelDispatchDenied):
        if high_level:
            await make_agent(provider).run("q", dispatch_hooks=hooks)
        else:
            await invoke_loop(loop_for(Model(provider)), dispatch_hooks=hooks)
    assert not calls and len(admissions) == len(outcomes) == 1
    assert outcomes[0].context is admissions[0]
    assert outcomes[0].status == "not_dispatched"
    assert outcomes[0].not_dispatched_reason == "denied"
    assert outcomes[0].receipts is None


async def test_authorize_exception_is_sanitized_fail_closed():
    calls, terminals = [], []

    async def provider(_):
        calls.append(1)
        return AIMessage(content="never")

    async def authorize(_):
        raise RuntimeError("private unsafe error")

    with pytest.raises(ModelDispatchHookError, match="admission hook failed") as err:
        await make_agent(provider).run("q", dispatch_hooks=ModelDispatchHooks(authorize, terminals.append))
    assert "private" not in str(err.value)
    assert not calls and len(terminals) == 1
    assert terminals[0].status == "not_dispatched" and terminals[0].not_dispatched_reason == "admission_error"


async def test_abort_after_async_admission_zero_adapter_calls():
    calls, outcomes = [], []

    class Abort:
        cancelled = False

        def check(self):
            if self.cancelled:
                raise asyncio.CancelledError()

    abort = Abort()

    async def authorize(_):
        await asyncio.sleep(0)
        abort.cancelled = True
        return True

    async def provider(_):
        calls.append(1)
        return AIMessage(content="never")

    with pytest.raises(asyncio.CancelledError):
        await make_agent(provider).run("q", abort_signal=abort,
                                      dispatch_hooks=ModelDispatchHooks(authorize, outcomes.append))
    assert not calls and len(outcomes) == 1
    assert outcomes[0].status == "not_dispatched" and outcomes[0].not_dispatched_reason == "cancelled"


@pytest.mark.parametrize("terminal_mode", ["raise", "false", "cancel"])
async def test_terminal_fault_never_continues_tool_or_replays(terminal_mode):
    effects, calls, outcomes = [], [], []

    async def provider(_):
        calls.append(1)
        context = current_model_dispatch()
        report_model_receipt(context, ModelReceipt("physical_1", "observed_receipt", {"output_tokens": 2}))
        return tool_call("lookup")

    async def lookup(args, scope):
        effects.append(1)
        return "never"

    async def terminal(outcome):
        outcomes.append(outcome)
        if terminal_mode == "raise":
            raise RuntimeError("private host database error")
        if terminal_mode == "false":
            return False
        asyncio.current_task().cancel()
        await asyncio.sleep(0)

    a = make_agent(provider, tools=(HostTool("lookup", coroutine=lookup),))
    task = asyncio.create_task(a.run("q", dispatch_hooks=ModelDispatchHooks(terminal=terminal)))
    with pytest.raises(asyncio.CancelledError if terminal_mode == "cancel" else ModelDispatchHookError):
        await task
    assert calls == [1] and not effects and len(outcomes) == 1
    assert outcomes[0].status == "returned" and outcomes[0].receipts[0].usage == {"output_tokens": 2}


@pytest.mark.parametrize("cancel", [False, True])
async def test_provider_failure_or_actual_cancel_reports_unknown_once(cancel):
    entered = asyncio.Event()
    outcomes, events, calls = [], [], []

    async def provider(_):
        calls.append(1)
        context = current_model_dispatch()
        report_model_receipt(context, ModelReceipt("attempt_1"))
        entered.set()
        if cancel:
            await asyncio.Event().wait()
        raise httpx.ReadTimeout("synthetic ambiguous request")

    a = make_agent(provider)
    task = asyncio.create_task(a.run("q", event_sink=events.append,
                                    dispatch_hooks=ModelDispatchHooks(terminal=outcomes.append)))
    await asyncio.wait_for(entered.wait(), 2)
    if cancel:
        task.cancel()
    with pytest.raises(asyncio.CancelledError if cancel else httpx.ReadTimeout):
        await task
    assert calls == [1] and len(outcomes) == 1
    assert outcomes[0].status == ("cancelled_unknown" if cancel else "failed_unknown")
    assert outcomes[0].receipts[0].usage is None
    assert outcomes[0].receipts[0].provider_receipt_id is None
    assert events[-1].type == (EventType.RUN_CANCELLED if cancel else EventType.RUN_ERROR)
    assert current_model_dispatch() is None


async def test_actual_httpx_physical_attempts_correlate_single_low_level_dispatch():
    admissions, outcomes, events, attempts = [], [], [], []

    def transport(request):
        context = current_model_dispatch()
        assert context is not None
        attempts.append(context)
        if len(attempts) == 1:
            report_model_receipt(context, ModelReceipt("preconnect_1"))
            raise httpx.ConnectError("synthetic connection establishment failure", request=request)
        # Trusted test transport is the adapter reporting a synthetic observed receipt.
        report_model_receipt(context, ModelReceipt("physical_2", "provider_observed_2",
                                                   {"prompt_tokens": 3, "completion_tokens": 4}))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}],
                                         "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        model = OpenAICompatibleChatModel(client=client, retry_policy="pre_dispatch_only", max_retries=1)
        result = await invoke_loop(loop_for(model),
                                   event_sink=events.append,
                                   dispatch_hooks=ModelDispatchHooks(lambda c: admissions.append(c) or True,
                                                                    outcomes.append))
    assert result["messages"][-1].content == "ok"
    assert len(attempts) == 2 and attempts[0] is attempts[1] is admissions[0]
    assert len(admissions) == len(outcomes) == 1 and outcomes[0].context is admissions[0]
    ctx = admissions[0]
    assert ctx.run_id == ctx.invocation_id == events[0].run_id
    assert ctx.run_id != "untrusted-thread-label" and ctx.parent_invocation_id is None
    assert {e.node_id for e in events if e.type == EventType.MODEL_START} == {ctx.dispatch_id}
    assert outcomes[0].receipts[0].usage is None
    assert outcomes[0].receipts[1].usage == {"prompt_tokens": 3, "completion_tokens": 4}


async def test_native_usage_metadata_is_not_explicit_trusted_receipt():
    outcomes = []

    def transport(request):
        assert current_model_dispatch() is not None
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}],
                                         "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        result = await invoke_loop(loop_for(OpenAICompatibleChatModel(client=client)),
                                   dispatch_hooks=ModelDispatchHooks(terminal=outcomes.append))
    assert result["messages"][-1].content == "ok"
    assert outcomes[0].status == "returned" and outcomes[0].receipts is None


async def test_receipt_binding_idempotency_and_foreign_or_expired_scope_rejected():
    contexts, stale_tasks, outcomes = [], [], []
    release = asyncio.Event()

    async def stale(context):
        await release.wait()
        assert current_model_dispatch() is None
        with pytest.raises(ValueError):
            report_model_receipt(context, ModelReceipt("late_attempt"))

    async def provider(_):
        context = current_model_dispatch()
        contexts.append(context)
        receipt = ModelReceipt("attempt_1", "provider_receipt", {"tokens": 0})
        report_model_receipt(context, receipt)
        report_model_receipt(context, ModelReceipt("attempt_1", "provider_receipt", {"tokens": 0}))
        with pytest.raises(ValueError):
            report_model_receipt(replace(context), receipt)
        stale_tasks.append(asyncio.create_task(stale(context)))
        return AIMessage(content="ok")

    result = await make_agent(provider).run("q", dispatch_hooks=ModelDispatchHooks(terminal=outcomes.append))
    assert result.output == "ok" and len(outcomes[0].receipts) == 1
    assert outcomes[0].receipts[0].usage == {"tokens": 0}  # explicitly reported zero, not inference
    assert current_model_dispatch() is None
    with pytest.raises(ValueError):
        report_model_receipt(contexts[0], ModelReceipt("outside"))
    release.set()
    await asyncio.gather(*stale_tasks)


async def test_cross_run_and_nested_context_binding():
    contexts, outcomes = [], []

    async def nested(_):
        context = current_model_dispatch()
        assert context.run_id != contexts[0].run_id
        with pytest.raises(ValueError):
            report_model_receipt(contexts[0], ModelReceipt("foreign"))
        return AIMessage(content="nested")

    async def outer(_):
        context = current_model_dispatch()
        contexts.append(context)
        def factory():
            assert current_model_dispatch() is None  # no inherited ambient adapter scope
            return Model(nested)
        assert (await Agent(AgentConfig("nested", factory)).run("nested")).output == "nested"
        assert current_model_dispatch() is context
        report_model_receipt(context, ModelReceipt("outer_physical"))
        return AIMessage(content="outer")

    assert (await make_agent(outer).run("outer", dispatch_hooks=ModelDispatchHooks(terminal=outcomes.append))).output == "outer"
    assert len(outcomes) == 1 and outcomes[0].receipts[0].attempt_id == "outer_physical"


async def test_caught_conflicting_receipt_still_stops_run():
    outcomes = []

    async def provider(_):
        context = current_model_dispatch()
        report_model_receipt(context, ModelReceipt("attempt", usage={"tokens": 1}))
        with pytest.raises(ValueError, match="Conflicting"):
            report_model_receipt(context, ModelReceipt("attempt", usage={"tokens": 2}))
        return AIMessage(content="never release conflicted result")

    with pytest.raises(ModelDispatchHookError, match="Conflicting"):
        await make_agent(provider).run("q", dispatch_hooks=ModelDispatchHooks(terminal=outcomes.append))
    assert len(outcomes) == 1 and outcomes[0].status == "failed_unknown"
    assert outcomes[0].receipts[0].usage == {"tokens": 1}


@pytest.mark.parametrize("usage", [{"t": -1}, {"t": True}, {"t": 1.5}, {"t": 2**63}, {}, {"bad key": 1}])
def test_receipt_usage_validation(usage):
    with pytest.raises((TypeError, ValueError)):
        ModelReceipt("attempt", usage=usage)


@pytest.mark.parametrize("attempt,receipt", [(None, None), ("", None), ("A", "private\nsecret"), ("x"*257, None)])
def test_receipt_id_validation(attempt, receipt):
    with pytest.raises(ValueError):
        ModelReceipt(attempt, receipt)


async def test_observer_failure_is_not_dispatch_hook_failure_and_cannot_report():
    admissions, outcomes, calls = [], [], []

    async def provider(_):
        calls.append(1)
        await emit_delta("private stream")
        return AIMessage(content="ok")

    async def observer(event):
        assert current_model_dispatch() is None
        raise RuntimeError("observer failed")

    root = make_agent(provider)
    result = await root.run("q", event_sink=observer,
                            dispatch_hooks=ModelDispatchHooks(lambda c: admissions.append(c) or True, outcomes.append))
    assert result.output == "ok" and calls == [1] and len(admissions) == len(outcomes) == 1


async def test_raw_stream_sink_cannot_report_and_low_level_event_iterator_uses_hooks():
    admissions, outcomes, seen = [], [], []

    async def provider(_):
        assert current_model_dispatch() is not None
        await emit_delta("synthetic token")
        return AIMessage(content="ok")

    def sink(text):
        assert current_model_dispatch() is None
        seen.append(text)

    token = set_stream_sink(sink)
    try:
        loop = loop_for(Model(provider))
        events = [e async for e in loop.astream_events(
            {"messages": [HumanMessage(content="q")]}, {"configurable": {"thread_id": "stream"}},
            dispatch_hooks=ModelDispatchHooks(lambda c: admissions.append(c) or True, outcomes.append))]
    finally:
        reset_stream_sink(token)
    assert seen == ["synthetic token"] and len(admissions) == len(outcomes) == 1
    assert events[0].run_id == admissions[0].run_id
    assert events[-1].type == EventType.RUN_END


async def test_receipt_report_limit_and_immutable_usage():
    outcomes = []

    async def provider(_):
        context = current_model_dispatch()
        usage = {"tokens": 3}
        receipt = ModelReceipt("attempt_0", usage=usage)
        usage["tokens"] = 9
        assert receipt.usage["tokens"] == 3
        with pytest.raises(TypeError):
            receipt.usage["tokens"] = 5
        report_model_receipt(context, receipt)
        for i in range(1, 128):
            report_model_receipt(context, ModelReceipt(f"attempt_{i}"))
        with pytest.raises(ValueError, match="limit"):
            report_model_receipt(context, ModelReceipt("attempt_128"))
        return AIMessage(content="never release excessive reports")

    with pytest.raises(ModelDispatchHookError, match="excessive"):
        await make_agent(provider).run("q", dispatch_hooks=ModelDispatchHooks(terminal=outcomes.append))
    assert len(outcomes) == 1 and outcomes[0].status == "failed_unknown"
    assert len(outcomes[0].receipts) == 128
    assert outcomes[0].receipts[0].usage == {"tokens": 3}


async def test_child_hook_denied_after_root_delegation_does_not_dispatch_child():
    calls, outcomes = [], []

    async def child_model(_):
        calls.append("child")
        return AIMessage(content="never")

    async def root_model(_):
        calls.append("root")
        return tool_call("delegate", {"task": "child"})

    root = make_agent(root_model, delegates=(AgentDelegation("delegate", make_agent(child_model)),))
    hooks = ModelDispatchHooks(lambda ctx: ctx.depth == 0, outcomes.append)
    with pytest.raises(ModelDispatchDenied):
        await root.run("q", dispatch_hooks=hooks)
    assert calls == ["root"]
    assert [o.status for o in outcomes] == ["returned", "not_dispatched"]
    assert outcomes[1].context.parent_invocation_id == outcomes[0].context.invocation_id
    assert outcomes[1].context.run_id == outcomes[0].context.run_id


async def test_admitted_run_cannot_swap_host_hooks_after_creation():
    async def never(_):
        pytest.fail("No provider call expected")

    run = make_agent(never).new_run(dispatch_hooks=ModelDispatchHooks(authorize=lambda _: False))
    with pytest.raises(ValueError, match="already configured"):
        await run.run("q", dispatch_hooks=ModelDispatchHooks(authorize=lambda _: True))


async def test_terminal_not_called_twice_when_provider_and_hook_both_fail():
    completions = []

    async def provider(_):
        raise httpx.ReadTimeout("synthetic upstream")

    async def terminal(outcome):
        completions.append(outcome)
        raise RuntimeError("private ledger unavailable")

    with pytest.raises(ModelDispatchHookError, match="terminal hook failed"):
        await make_agent(provider).run("q", dispatch_hooks=ModelDispatchHooks(terminal=terminal))
    assert len(completions) == 1 and completions[0].status == "failed_unknown"


async def test_strict_batch_refusal_after_adapter_terminal_does_not_release_tools():
    effects, outcomes, calls = [], [], []

    async def lookup(args, scope):
        effects.append(1)
        return "never"

    async def provider(_):
        calls.append(1)
        return AIMessage(tool_calls=[
            {"name": "lookup", "id": "a", "args": {}},
            {"name": "unexposed", "id": "b", "args": {}},
        ])

    loop = loop_for(Model(provider), (HostTool("lookup", coroutine=lookup),))
    with pytest.raises(ValueError):
        await invoke_loop(loop, dispatch_hooks=ModelDispatchHooks(terminal=outcomes.append))
    assert calls == [1] and not effects and len(outcomes) == 1
    # The adapter actually returned; tool/response business validation is separate.
    assert outcomes[0].status == "returned" and outcomes[0].receipts is None


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("cancel_after_attempt", [False, True])
async def test_native_abort_and_schema_callbacks_cannot_report_adapter_receipts(stream, cancel_after_attempt):
    """Real HTTPX retry call: only the trusted transport may report receipts."""
    import json

    from pydantic import BaseModel

    admitted, outcomes, attempts = [], [], []
    abort_during_adapter = []
    schema_during_adapter = []

    def assert_callback_masked(name):
        assert current_model_dispatch() is None
        if admitted:
            with pytest.raises(ValueError, match="No active model dispatch"):
                report_model_receipt(admitted[0], ModelReceipt(f"forged_{name}"))

    class Args(BaseModel):
        text: str

        @classmethod
        def __get_pydantic_json_schema__(cls, core_schema, handler):
            assert_callback_masked("schema")
            if admitted:
                schema_during_adapter.append(1)
            return super().__get_pydantic_json_schema__(core_schema, handler)

    class Abort:
        def check(self):
            assert_callback_masked("abort")
            if attempts:
                abort_during_adapter.append(1)
                if cancel_after_attempt:
                    raise asyncio.CancelledError()

    async def lookup(args, scope):
        pytest.fail("No synthetic tool should be dispatched by this response")

    def authorize(context):
        admitted.append(context)
        return True

    def transport(request):
        context = current_model_dispatch()
        assert context is admitted[0]
        attempts.append(context)
        if len(attempts) == 1:
            report_model_receipt(context, ModelReceipt("transport_preconnect"))
            raise httpx.ConnectError("synthetic connection failure", request=request)
        report_model_receipt(context, ModelReceipt("transport_actual", "provider_receipt_2", {"tokens": 3}))
        if stream:
            frames = [
                {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            ]
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  text="".join(f"data: {json.dumps(f)}\n\n" for f in frames) + "data: [DONE]\n\n")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        model = OpenAICompatibleChatModel(client=client, retry_policy="pre_dispatch_only",
                                          max_retries=1, stream=stream)
        loop = loop_for(model, (HostTool("lookup", args_schema=Args, coroutine=lookup),))
        hooks = ModelDispatchHooks(authorize=authorize, terminal=outcomes.append)
        if cancel_after_attempt:
            with pytest.raises(asyncio.CancelledError):
                await invoke_loop(loop, dispatch_hooks=hooks, abort_signal=Abort())
        else:
            result = await invoke_loop(loop, dispatch_hooks=hooks, abort_signal=Abort())
            assert result["messages"][-1].content == "ok"

    assert abort_during_adapter and schema_during_adapter
    assert len(admitted) == len(outcomes) == 1
    assert len(attempts) == (1 if cancel_after_attempt else 2)
    assert outcomes[0].status == ("cancelled_unknown" if cancel_after_attempt else "returned")
    assert [r.attempt_id for r in outcomes[0].receipts] == (
        ["transport_preconnect"] if cancel_after_attempt else ["transport_preconnect", "transport_actual"])
    if not cancel_after_attempt:
        assert outcomes[0].receipts[1].provider_receipt_id == "provider_receipt_2"
        assert outcomes[0].receipts[1].usage == {"tokens": 3}


async def test_direct_host_tool_callbacks_are_not_model_adapter_scope():
    from qianzhi_harness import ToolScope

    outer_contexts, outcomes, checks = [], [], []

    def validator(args):
        assert current_model_dispatch() is None
        with pytest.raises(ValueError, match="No active model dispatch"):
            report_model_receipt(outer_contexts[0], ModelReceipt("forged_validator"))
        checks.append("validator")
        return args

    async def handler(args, scope):
        assert current_model_dispatch() is None
        with pytest.raises(ValueError, match="No active model dispatch"):
            report_model_receipt(outer_contexts[0], ModelReceipt("forged_tool_handler"))
        checks.append("handler")
        return "lookup result"

    tool = HostTool("lookup", coroutine=handler, auto_validate=False, argument_validator=validator)

    async def provider(_):
        context = current_model_dispatch()
        outer_contexts.append(context)
        # Explicit host-owned adapter invokes a local SDK helper; its tool
        # callbacks still must not inherit model receipt capabilities.
        assert await tool.ainvoke({}, scope=ToolScope(tool_call_id="direct_host_tool")) == "lookup result"
        assert current_model_dispatch() is context
        report_model_receipt(context, ModelReceipt("actual_model_attempt"))
        return AIMessage(content="ok")

    result = await make_agent(provider).run("q", dispatch_hooks=ModelDispatchHooks(terminal=outcomes.append))
    assert result.output == "ok" and checks == ["validator", "handler"]
    assert [r.attempt_id for r in outcomes[0].receipts] == ["actual_model_attempt"]


@pytest.mark.parametrize("synthetic_tool", [False, True])
async def test_dispatch_hook_does_not_authorize_runs_or_synthetic_middleware_output(synthetic_tool):
    from qianzhi_harness import Middleware, build_agent_loop

    calls, admissions, outcomes, tool_effects = [], [], [], []

    async def provider(_):
        calls.append(1)
        return AIMessage(content="never")

    async def lookup(args, scope):
        tool_effects.append(1)
        return "never"

    class Synthetic(Middleware):
        async def awrap_model_call(self, request, handler):
            assert current_model_dispatch() is None
            return tool_call("lookup") if synthetic_tool else AIMessage(content="synthetic final")

    loop = build_agent_loop(model=Model(provider), checkpointer=InMemoryAgentStore(),
                            tools=(HostTool("lookup", coroutine=lookup),), system_prompt=None,
                            strict_tool_batches=True, middleware=(Synthetic(),))
    # A denial rule for real provider dispatches is not a run-level gate.
    hooks = ModelDispatchHooks(lambda c: admissions.append(c) or False, outcomes.append)
    if synthetic_tool:
        with pytest.raises(ValueError, match="original model binding"):
            await invoke_loop(loop, dispatch_hooks=hooks)
    else:
        result = await invoke_loop(loop, dispatch_hooks=hooks)
        assert result["messages"][-1].content == "synthetic final"
    assert not calls and not admissions and not outcomes and not tool_effects
