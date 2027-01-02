"""Composed semantic model dispatch uses one shared logical budget per root run."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from qianzhi_harness import (
    Agent,
    AgentBoundaryError,
    AgentConfig,
    AgentDelegation,
    AgentLimits,
    AgentTask,
    AIMessage,
    ChatModelBase,
    ContextWindowPolicy,
    HandoffError,
    HandoffRun,
    HandoffTarget,
    HostTool,
    HumanMessage,
    InMemoryAgentStore,
    ModelDispatchHookError,
    ModelDispatchHooks,
    ModelReceipt,
    ModelSemanticSummarizer,
    OpenAICompatibleChatModel,
    ParallelAgentError,
    ParallelAgentRun,
    SemanticCompaction,
    SemanticEvidence,
    SemanticSummary,
    SystemMessage,
    ToolMessage,
    create_harness_loop,
    current_model_dispatch,
    report_model_receipt,
)
from qianzhi_harness.engine import to_openai_messages


class Scripted(ChatModelBase):
    def __init__(self, responses=()):
        self.responses = list(responses)
        self.calls = []

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.calls.append(to_openai_messages(messages))
        return self.responses.pop(0) if self.responses else AIMessage(content="done")


def estimate(messages, tools):
    return sum(len(m.get("content") or "") for m in messages) + sum(
        len(json.dumps(t, ensure_ascii=False)) for t in tools
    )


def context_policy(summarizer, *, fallback=False):
    return ContextWindowPolicy(
        1500, 100, estimator=estimate, allow_history_compaction=fallback,
        semantic_compaction=SemanticCompaction(summarizer, fallback_to_trim=fallback),
    )


def history(label):
    return [
        HumanMessage(content="first " + label), AIMessage(content="first answer"),
        HumanMessage(content="old " + label), AIMessage(content=(label + " evidence ") * 300),
    ]


def summary(label):
    return SemanticSummary("historical " + label, evidence=(SemanticEvidence("s1", "old user task"),))


def decision(target):
    return AIMessage(content=json.dumps({"next_target": target, "message": "forwarded answer"}))


def hook_log(admitted, terminal, authorizer=None):
    def authorize(ctx):
        admitted.append(ctx)
        return True if authorizer is None else authorizer(ctx)
    return ModelDispatchHooks(authorize, terminal.append)


async def test_agent_actual_auxiliary_and_main_exact_count_with_distinct_receipt():
    compressed, admitted, terminal = [], [], []

    async def compress(request):
        context = current_model_dispatch()
        assert context is not None and context.dispatch_id.startswith("semantic:")
        report_model_receipt(context, ModelReceipt("summary-fixture", usage={"output_tokens": 3}))
        compressed.append(request.source_json())
        return summary("A")

    model = Scripted()
    agent = Agent(AgentConfig("worker", lambda: model, context_policy=context_policy(compress)))
    result = await agent.run("current task", history=history("A"), limits=AgentLimits(max_model_calls=2),
                             dispatch_hooks=hook_log(admitted, terminal))
    assert result.model_calls == 2 and result.tool_calls == 0 and result.output == "done"
    assert len(compressed) == len(model.calls) == 1
    assert "current task" not in compressed[0] and "old A" in compressed[0]
    assert len(admitted) == len(terminal) == 2
    assert admitted[0].dispatch_id.startswith("semantic:") and not admitted[1].dispatch_id.startswith("semantic:")
    assert admitted[0].invocation_id == admitted[1].invocation_id == result.run_id
    assert terminal[0].receipts[0].attempt_id == "summary-fixture"
    assert all(outcome.status == "returned" for outcome in terminal)


@pytest.mark.parametrize("fallback", [False, True])
async def test_single_remaining_slot_never_wasted_on_auxiliary(fallback):
    compressed, admitted, terminal = [], [], []

    async def compress(request):
        compressed.append(request)
        return summary("unused")

    model = Scripted()
    agent = Agent(AgentConfig("worker", lambda: model, context_policy=context_policy(compress, fallback=fallback)))
    kwargs = {"history": history("A"), "limits": AgentLimits(max_model_calls=1),
              "dispatch_hooks": hook_log(admitted, terminal)}
    if fallback:
        result = await agent.run("task", **kwargs)
        assert result.model_calls == 1
        assert len(model.calls) == len(admitted) == len(terminal) == 1
        assert not admitted[0].dispatch_id.startswith("semantic:")
        assert any("older complete turns omitted" in m["content"] for m in model.calls[0])
    else:
        with pytest.raises(AgentBoundaryError, match="Shared model-call budget exhausted"):
            await agent.run("task", **kwargs)
        assert model.calls == admitted == terminal == []
    assert not compressed


async def test_invocation_cache_and_delegation_share_budget_without_parent_history():
    compressed, admitted, terminal = [], [], []

    async def compress(request):
        compressed.append(request.source_json())
        return summary("parent")

    parent_model = Scripted([
        AIMessage(tool_calls=[{"id": "delegate", "name": "child", "args": {"task": "child task"}}]),
        AIMessage(content="parent done"),
    ])
    child_model = Scripted()
    child = Agent(AgentConfig("child", lambda: child_model, context_policy=context_policy(compress)))
    parent = Agent(AgentConfig("parent", lambda: parent_model, delegates=(AgentDelegation("child", child),),
                               context_policy=context_policy(compress)))
    result = await parent.run("parent task", history=history("parent"), limits=AgentLimits(max_model_calls=4),
                              dispatch_hooks=hook_log(admitted, terminal))
    assert (result.model_calls, result.tool_calls) == (4, 1)
    assert len(compressed) == 1 and len(parent_model.calls) == 2 and len(child_model.calls) == 1
    assert child_model.calls[0] == [{"role": "user", "content": "child task"}]
    assert len(admitted) == len(terminal) == 4
    assert sum(c.dispatch_id.startswith("semantic:") for c in admitted) == 1
    child_dispatch = next(c for c in admitted if c.depth == 1)
    assert child_dispatch.parent_invocation_id == result.run_id


async def test_actual_mock_http_adapters_count_exactly_two_physical_post_no_hidden_tool():
    bodies, admitted, terminal = [], [], []

    async def fixture(request):
        body = json.loads(request.content)
        bodies.append(body)
        answer = summary("mock").to_json() if body["model"] == "small" else "main result"
        return httpx.Response(200, json={"choices": [{"message": {"content": answer}, "finish_reason": "stop"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(fixture)) as client:
        def adapter(name, max_tokens):
            return OpenAICompatibleChatModel(
                model=name, base_url="http://127.0.0.1:1/v1", client=client,
                retry_policy="pre_dispatch_only", max_retries=0, max_output_tokens=max_tokens,
                require_finish_reason=True, tools=(HostTool("hidden"),),
            )

        semantic = ModelSemanticSummarizer(adapter("small", 200), context_window=16000, reserved_output_tokens=200)
        agent = Agent(AgentConfig("worker", lambda: adapter("main", 100), context_policy=context_policy(semantic)))
        result = await agent.run("current task", history=history("mock"), limits=AgentLimits(max_model_calls=2),
                                 dispatch_hooks=hook_log(admitted, terminal))
    assert result.output == "main result" and result.model_calls == 2
    assert [body["model"] for body in bodies] == ["small", "main"]
    assert [body["max_tokens"] for body in bodies] == [200, 100]
    assert all("tools" not in body for body in bodies)
    assert len(admitted) == len(terminal) == 2


async def test_parallel_two_histories_isolated_and_auxiliary_counts_shared():
    sources, admitted, terminal = [], [], []
    barrier = asyncio.Event()

    async def compress(request):
        text = request.source_json()
        sources.append(text)
        if len(sources) == 2:
            barrier.set()
        await barrier.wait()
        return summary("A" if "old A" in text else "B")

    models = [Scripted(), Scripted()]
    tasks = [
        AgentTask(label, Agent(AgentConfig(label, lambda model=model: model,
                                         context_policy=context_policy(compress))), "task " + label,
                  history=history(label))
        for label, model in zip(("A", "B"), models)
    ]
    # The host-owned immutable per-task snapshot is independent of later
    # mutations of its public message copies or source list.
    tasks[0].history[-1].content = "changed public copy"
    result = await ParallelAgentRun(tuple(tasks), 2, limits=AgentLimits(max_model_calls=4),
                                    dispatch_hooks=hook_log(admitted, terminal)).run()
    assert result.model_calls == 4 and result.tool_calls == 0
    assert len(sources) == 2 and len(admitted) == len(terminal) == 4
    assert any("old A" in text and "old B" not in text for text in sources)
    assert any("old B" in text and "old A" not in text for text in sources)
    assert all("changed public copy" not in text for text in sources)
    assert "historical A" in str(models[0].calls) and "historical B" not in str(models[0].calls)
    assert "historical B" in str(models[1].calls) and "historical A" not in str(models[1].calls)
    assert {c.invocation_id for c in admitted} == {t.invocation_id for t in result.tasks}
    for invocation_id in {c.invocation_id for c in admitted}:
        assert sum(c.invocation_id == invocation_id for c in admitted) == 2
        assert sum(c.invocation_id == invocation_id and c.dispatch_id.startswith("semantic:") for c in admitted) == 1


async def test_parallel_concurrent_auxiliary_reservations_do_not_overadmit_async_host_hook():
    admitted, terminal, sources = [], [], []
    model = Scripted()

    async def authorize(context):
        admitted.append(context)
        # Hold the first auxiliary reservation while the second task checks it.
        # The second cannot use the final potential main slot.
        await asyncio.Event().wait()
        return True

    async def compress(request):
        sources.append(request)
        return summary("never")

    agent = Agent(AgentConfig("worker", lambda: model, context_policy=context_policy(compress)))
    tasks = tuple(AgentTask(n, agent, "task", history=history(n)) for n in ("A", "B"))
    with pytest.raises(ParallelAgentError) as error:
        await asyncio.wait_for(ParallelAgentRun(
            tasks, 2, AgentLimits(max_model_calls=2), dispatch_hooks=ModelDispatchHooks(authorize, terminal.append),
        ).run(), 3)
    assert error.value.model_calls == 0
    assert len(admitted) == len(terminal) == 1 and admitted[0].dispatch_id.startswith("semantic:")
    assert terminal[0].status == "not_dispatched" and terminal[0].not_dispatched_reason == "cancelled"
    assert sources == model.calls == []


async def test_parallel_hard_cap_after_two_concurrent_auxiliaries_no_extra_host_hook():
    sources, admitted, terminal = [], [], []
    barrier = asyncio.Event()

    async def compress(request):
        sources.append(request.source_json())
        if len(sources) == 2:
            barrier.set()
        await barrier.wait()
        return summary("branch")

    models = [Scripted(), Scripted()]
    tasks = tuple(AgentTask(
        n, Agent(AgentConfig(n, lambda model=model: model, context_policy=context_policy(compress))),
        "task", history=history(n),
    ) for n, model in zip(("A", "B"), models))
    with pytest.raises(ParallelAgentError) as error:
        await asyncio.wait_for(ParallelAgentRun(
            tasks, 2, AgentLimits(max_model_calls=3), dispatch_hooks=hook_log(admitted, terminal),
        ).run(), 3)
    assert error.value.model_calls == 3
    assert len(admitted) == len(terminal) == 3
    assert sum(c.dispatch_id.startswith("semantic:") for c in admitted) == 2
    assert len(sources) == 2 and sum(len(model.calls) for model in models) == 1


async def test_parallel_host_denial_releases_reservation_without_charging_or_retry():
    admitted, terminal, compressed = [], [], []
    model = Scripted()

    async def compress(request):
        compressed.append(request)
        return summary("never")

    agent = Agent(AgentConfig("worker", lambda: model, context_policy=context_policy(compress, fallback=True)))
    tasks = tuple(AgentTask(n, agent, "task", history=history(n)) for n in ("A", "B"))
    with pytest.raises(ParallelAgentError) as error:
        await ParallelAgentRun(tasks, 1, AgentLimits(max_model_calls=4),
                               dispatch_hooks=hook_log(admitted, terminal, lambda _: False)).run()
    assert error.value.model_calls == 0
    assert len(admitted) == len(terminal) == 1 and terminal[0].not_dispatched_reason == "denied"
    assert compressed == model.calls == []


async def test_handoff_uses_only_explicit_target_history_and_shared_auxiliary_budget():
    sources, admitted, terminal = [], [], []

    async def compress(request):
        text = request.source_json()
        sources.append(text)
        return summary("first" if "old first" in text else "second")

    first, second = Scripted([decision("second")]), Scripted([decision(None)])
    agents = (
        HandoffTarget("first", Agent(AgentConfig("first", lambda: first, context_policy=context_policy(compress)))),
        HandoffTarget("second", Agent(AgentConfig("second", lambda: second, context_policy=context_policy(compress)))),
    )
    provided = {"first": history("first"), "second": history("second")}
    run = HandoffRun(
        agents, {"first": ("second",), "second": (None,)}, "first",
        limits=AgentLimits(max_model_calls=4), history_by_target=provided,
        dispatch_hooks=hook_log(admitted, terminal),
    )
    provided["second"][-1].content = "mutated original"
    run.history_by_target["second"][-1].content = "mutated exposed copy"
    result = await run.run("start task")
    assert result.model_calls == 4 and result.output == "forwarded answer"
    assert len(admitted) == len(terminal) == 4 and len(sources) == 2
    assert "old first" in sources[0] and "old second" not in sources[0]
    assert "old second" in sources[1] and "old first" not in sources[1]
    assert all("mutated" not in s for s in sources)
    assert "historical second" in str(second.calls) and "historical first" not in str(second.calls)
    assert any(m["content"] == "forwarded answer" for m in second.calls[0])


async def test_handoff_hard_cap_no_phantom_second_auxiliary_hook_or_retry():
    sources, admitted, terminal = [], [], []

    async def compress(request):
        sources.append(request.source_json())
        return summary("first")

    first, second = Scripted([decision("second")]), Scripted([decision(None)])
    targets = (
        HandoffTarget("first", Agent(AgentConfig("first", lambda: first, context_policy=context_policy(compress)))),
        HandoffTarget("second", Agent(AgentConfig("second", lambda: second, context_policy=context_policy(compress)))),
    )
    with pytest.raises(HandoffError) as error:
        await HandoffRun(
            targets, {"first": ("second",), "second": (None,)}, "first",
            limits=AgentLimits(max_model_calls=3),
            history_by_target={"first": history("first"), "second": history("second")},
            dispatch_hooks=hook_log(admitted, terminal),
        ).run("start")
    assert error.value.model_calls == 2
    assert len(admitted) == len(terminal) == 2 and len(sources) == 1
    assert second.calls == []


async def test_unknown_auxiliary_outcome_charged_once_and_not_fallback_or_handoff():
    admitted, terminal, attempts = [], [], []

    async def compress(request):
        ctx = current_model_dispatch()
        report_model_receipt(ctx, ModelReceipt("observed"))
        attempts.append(request)
        raise RuntimeError("private unknown provider response")

    model = Scripted([decision(None)])
    target = HandoffTarget("worker", Agent(AgentConfig("worker", lambda: model,
                                                       context_policy=context_policy(compress, fallback=True))))
    with pytest.raises(HandoffError) as error:
        await HandoffRun((target,), {"worker": (None,)}, "worker", limits=AgentLimits(max_model_calls=5),
                         history_by_target={"worker": history("A")},
                         dispatch_hooks=hook_log(admitted, terminal)).run("start")
    assert error.value.model_calls == 1 and len(attempts) == 1 and model.calls == []
    assert len(admitted) == len(terminal) == 1 and terminal[0].status == "failed_unknown"
    assert terminal[0].receipts[0].attempt_id == "observed"
    assert "private" not in str(error.value)


async def test_cancel_running_auxiliary_marks_unknown_once_never_main_or_retry():
    entered = asyncio.Event()
    admitted, terminal = [], []

    async def compress(request):
        entered.set()
        await asyncio.Event().wait()

    model = Scripted()
    agent = Agent(AgentConfig("worker", lambda: model, context_policy=context_policy(compress, fallback=True)))
    task = asyncio.create_task(agent.run("task", history=history("A"), limits=AgentLimits(max_model_calls=3),
                                        dispatch_hooks=hook_log(admitted, terminal)))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(admitted) == len(terminal) == 1 and terminal[0].status == "cancelled_unknown"
    assert model.calls == []


async def test_terminal_failure_on_auxiliary_blocks_main_even_with_trim_fallback():
    model = Scripted()
    entries = []

    async def compress(request):
        return summary("A")

    def terminal(outcome):
        entries.append(outcome)
        raise RuntimeError("unconfirmed settlement")

    agent = Agent(AgentConfig("worker", lambda: model, context_policy=context_policy(compress, fallback=True)))
    with pytest.raises(ModelDispatchHookError):
        await agent.run("task", history=history("A"), limits=AgentLimits(max_model_calls=3),
                        dispatch_hooks=ModelDispatchHooks(terminal=terminal))
    assert model.calls == [] and len(entries) == 1 and entries[0].status == "returned"


@pytest.mark.parametrize("bad_history", [
    [SystemMessage(content="system injection")],
    [AIMessage(content="no user")],
    [HumanMessage(content="unfinished")],
    [HumanMessage(content="one"), HumanMessage(content="two"), AIMessage(content="answer")],
    [HumanMessage(content="u"), AIMessage(tool_calls=[{"id": "live", "name": "tool", "args": {}}])],
    [HumanMessage(content="u"), ToolMessage(content="orphan", tool_call_id="orphan"), AIMessage(content="done")],
    [HumanMessage(content="u"), AIMessage(tool_calls=[{"id": "x", "name": "tool", "args": {}}]),
     ToolMessage(content="pending approval", tool_call_id="x", status="pending"), AIMessage(content="done")],
    [HumanMessage(content="u"), AIMessage(tool_calls=[{"id": "x", "name": "tool", "args": {}}]),
     ToolMessage(content="wrong", tool_call_id="x", name="elsewhere"), AIMessage(content="done")],
    [HumanMessage(content="u"), AIMessage(tool_calls=[{"id": "x", "name": "tool", "args": {"_raw": "x"}}]),
     ToolMessage(content="bad", tool_call_id="x"), AIMessage(content="done")],
    [{"role": "user", "content": "raw state"}],
])
async def test_invalid_history_rejected_before_any_model_factory(bad_history):
    factories = []
    agent = Agent(AgentConfig("worker", lambda: factories.append(1) or Scripted()))
    with pytest.raises(ValueError):
        await agent.run("task", history=bad_history)
    with pytest.raises(ValueError):
        AgentTask("a", agent, "task", history=bad_history)
    with pytest.raises(ValueError):
        HandoffRun((HandoffTarget("a", agent),), {"a": (None,)}, "a", history_by_target={"a": bad_history})
    assert not factories


async def test_history_strips_old_state_metadata_and_rejects_prior_call_id_reuse():
    effects = []

    async def tool(args, scope):
        effects.append(1)
        return "should not execute"

    history_messages = [
        HumanMessage(content="previous", id="old-human"),
        AIMessage(id="old-ai", tool_calls=[{"id": "old-call", "name": "lookup", "args": {}}],
                  usage_metadata={"input_tokens": 999}, response_metadata={"approval_token": "private"}),
        ToolMessage(content="historical result", tool_call_id="old-call", name="lookup"),
        AIMessage(content="previous final"),
    ]
    model = Scripted([AIMessage(tool_calls=[{"id": "old-call", "name": "lookup", "args": {}}])])
    agent = Agent(AgentConfig("worker", lambda: model, tools=(HostTool("lookup", coroutine=tool),)))
    with pytest.raises(AgentBoundaryError, match="repeated tool call ID"):
        await agent.run("task", history=history_messages)
    assert effects == [] and len(model.calls) == 1
    assert "private" not in str(model.calls) and "historical result" in str(model.calls)


async def test_no_nested_sdk_roots_inside_auxiliary_dispatch():
    touched = []
    child = Agent(AgentConfig("child", lambda: touched.append("factory") or Scripted()))
    core_model = Scripted()
    core = create_harness_loop(model=core_model, checkpointer=InMemoryAgentStore())

    async def compress(request):
        with pytest.raises(RuntimeError, match="Nested SDK"):
            await child.run("nested")
        with pytest.raises(RuntimeError, match="Nested SDK"):
            await ParallelAgentRun((AgentTask("c", child, "nested"),), 1).run()
        with pytest.raises(RuntimeError, match="Nested SDK"):
            await HandoffRun((HandoffTarget("c", child),), {"c": (None,)}, "c").run("nested")
        with pytest.raises(RuntimeError, match="Nested SDK"):
            await core.ainvoke({"messages": [HumanMessage(content="nested")]},
                               {"configurable": {"thread_id": "nested"}})
        return summary("outer")

    main = Scripted()
    root = Agent(AgentConfig("root", lambda: main, context_policy=context_policy(compress)))
    result = await root.run("task", history=history("outer"), limits=AgentLimits(max_model_calls=2))
    assert result.model_calls == 2 and touched == core_model.calls == []



async def test_detached_auxiliary_callback_cannot_start_new_root_after_original_run():
    gates = asyncio.Event()
    spawned = []
    touched = []
    child = Agent(AgentConfig("child", lambda: touched.append("factory") or Scripted()))

    async def compress(request):
        async def later():
            await gates.wait()
            with pytest.raises(RuntimeError, match="Nested SDK"):
                await child.run("detached bypass")

        spawned.append(asyncio.create_task(later()))
        return summary("outer")

    root = Agent(AgentConfig("root", Scripted, context_policy=context_policy(compress)))
    result = await root.run("task", history=history("outer"), limits=AgentLimits(max_model_calls=2))
    gates.set()
    await spawned[0]
    assert result.model_calls == 2 and not touched
