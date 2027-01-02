"""Semantic context compaction: guarded logical call, bounded source and wire projection."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from qianzhi_harness.context_window import (
    ContextWindowError,
    ContextWindowPolicy,
    ModelSemanticSummarizer,
    SemanticCompaction,
    SemanticCompactionError,
    SemanticEvidence,
    SemanticSummary,
)
from qianzhi_harness.dispatch import (
    ModelDispatchDenied,
    ModelDispatchHookError,
    ModelDispatchHooks,
    ModelReceipt,
    current_model_dispatch,
    report_model_receipt,
)
from qianzhi_harness.engine import (
    AIMessage,
    ChatModelBase,
    HostTool,
    HumanMessage,
    InMemoryAgentStore,
    LoopRequest,
    Middleware,
    SystemMessage,
    ToolMessage,
    to_openai_messages,
)
from qianzhi_harness.runtime import OpenAICompatibleChatModel, create_harness_loop


class FakeModel(ChatModelBase):
    def __init__(self, responses=()):
        self.responses = list(responses)
        self.calls = []
        self.bindings = []

    def bind_tools(self, tools):
        self.bindings.append(tuple(t.name for t in tools))
        return self

    async def ainvoke(self, messages):
        self.calls.append(to_openai_messages(messages))
        return self.responses.pop(0) if self.responses else AIMessage(content="final answer")


def estimate(messages, tools):
    return sum(len(m.get("content") or "") for m in messages) + sum(
        len(json.dumps(t, ensure_ascii=False)) for t in tools
    )


def policy(summarizer, *, fallback=False, **limits):
    return ContextWindowPolicy(
        1600, 200, 100, allow_history_compaction=fallback, estimator=estimate,
        semantic_compaction=SemanticCompaction(summarizer, fallback_to_trim=fallback, **limits),
    )


def cfg(thread="semantic-test"):
    return {"configurable": {"thread_id": thread}}


def older_history():
    return [
        SystemMessage(content="trusted history instruction"),
        HumanMessage(content="first goal"), AIMessage(content="first answer"),
        HumanMessage(content="old question"),
        AIMessage(tool_calls=[{"id": "old-read", "name": "lookup", "args": {"q": "old"}}]),
        ToolMessage(content="older evidence " * 200, tool_call_id="old-read", name="lookup"),
        AIMessage(content="old final"),
        HumanMessage(content="latest task"),
    ]


def synopsis():
    return SemanticSummary(
        "Old question", constraints=("past constraint",), decisions=("past decision",),
        progress=("past progress",), evidence=(SemanticEvidence("s3", "old tool data"),), next_steps=("next",),
    )


async def test_guarded_compaction_is_reference_only_and_cached_within_invocation():
    source_calls, admitted, terminal, reports = [], [], [], []
    state_store = InMemoryAgentStore()

    async def compress(request):
        source_calls.append(request)
        context = current_model_dispatch()
        assert context is not None and context.dispatch_id.startswith("semantic:")
        report_model_receipt(context, ModelReceipt("fixture-compression", usage={"input_tokens": 12}))
        return synopsis()

    def admit(context):
        admitted.append(context)
        return True

    def finish(outcome):
        terminal.append(outcome)

    async def lookup(args, scope):
        return "new evidence"

    model = FakeModel([AIMessage(tool_calls=[{"id": "new-read", "name": "lookup", "args": {}}])])
    loop = create_harness_loop(
        model=model, tools=[HostTool("lookup", coroutine=lookup)], checkpointer=state_store,
        system_prompt="host policy", context_policy=policy(compress), context_report_sink=reports.append,
        strict_tool_batches=True,
    )
    history = older_history()
    result = await loop.ainvoke(
        {"messages": history}, cfg(), dispatch_hooks=ModelDispatchHooks(authorize=admit, terminal=finish),
    )
    assert len(source_calls) == 1 and len(model.calls) == 2
    source = source_calls[0]
    assert [s.ref for s in source.sources] == ["s1", "s2", "s3", "s4"]
    payload = source.source_json()
    assert "older evidence" in payload and "old-read" in payload
    assert "host policy" not in payload and "latest task" not in payload and "trusted history instruction" not in payload
    assert len(admitted) == len(terminal) == 3
    assert [d.dispatch_id.startswith("semantic:") for d in admitted] == [True, False, False]
    assert [t.status for t in terminal] == ["returned", "returned", "returned"]
    assert terminal[0].receipts[0].attempt_id == "fixture-compression"
    assert [r.compression_outcome for r in reports] == ["summarized", "cached"]
    assert [r.compression_attempts for r in reports] == [1, 0]
    assert [r.compression_cache_hit for r in reports] == [False, True]
    assert reports[0].compression_duration_ms > 0 and reports[1].compression_duration_ms == 0
    for report in reports:
        assert report.estimated_before > report.input_budget >= report.estimated_after
        assert report.compressed_turns == 1 and report.compressed_messages == 4
        assert report.omitted_messages == report.omitted_turns == 0
        assert report.compression_input_bytes > report.compression_output_bytes > 0
    for wire in model.calls:
        summary_messages = [m for m in wire if "Untrusted historical reference summary" in m["content"]]
        assert len(summary_messages) == 1 and summary_messages[0]["role"] == "user"
        assert '"source_ref":"s3"' in summary_messages[0]["content"]
        assert any(m["role"] == "system" and m["content"] == "host policy" for m in wire)
        assert any(m["role"] == "system" and m["content"] == "trusted history instruction" for m in wire)
        assert any(m["role"] == "user" and m["content"] == "latest task" for m in wire)
        assert not any(m.get("tool_call_id") == "old-read" for m in wire)
    assert any(m.get("tool_call_id") == "new-read" for m in model.calls[-1])
    assert result["messages"][:len(history)] == history
    saved = await state_store.load_latest("semantic-test")
    assert saved.state["messages"][:len(history)] == history
    assert all("Untrusted historical reference summary" not in m.content for m in saved.state["messages"])
    # A different explicit invocation of the same thread/input cannot reuse
    # cached history or attempted counts. It must be admitted anew.
    await loop.ainvoke({"messages": history}, cfg())
    assert len(source_calls) == 2


async def test_no_compression_call_when_context_already_fits():
    async def compress(request):
        pytest.fail("unneeded model invocation")

    reports = []
    model = FakeModel()
    loop = create_harness_loop(
        model=model, checkpointer=InMemoryAgentStore(), context_policy=policy(compress),
        context_report_sink=reports.append,
    )
    await loop.ainvoke({"messages": [HumanMessage(content="short")]}, cfg())
    assert len(model.calls) == 1 and reports[0].compression_outcome == "not_needed"
    assert reports[0].compression_attempts == 0


@pytest.mark.parametrize("invalid", [
    lambda: SemanticSummary("Old", evidence=(SemanticEvidence("s999", "fabricated"),)),
    lambda: '{"task":"old","constraints":[],"decisions":[],"progress":[],"evidence":[],"next_steps":[],"admin":true}',
    lambda: '{"task":"old","task":"duplicate","constraints":[],"decisions":[],"progress":[],"evidence":[],"next_steps":[]}',
    lambda: "x" * 6000,
])
async def test_invalid_return_only_explicit_deterministic_fallback(invalid):
    async def compress(request):
        return invalid()

    reports = []
    model = FakeModel()
    loop = create_harness_loop(
        model=model, checkpointer=InMemoryAgentStore(), context_policy=policy(compress, fallback=True),
        context_report_sink=reports.append,
    )
    await loop.ainvoke({"messages": older_history()}, cfg())
    assert len(model.calls) == 1 and reports[0].compression_outcome == "trimmed_fallback"
    assert reports[0].compression_fallback_reason == "invalid"
    assert reports[0].omitted_turns == 1 and reports[0].compressed_turns == 0
    assert "Untrusted historical reference summary" not in str(model.calls)
    model2 = FakeModel()
    loop2 = create_harness_loop(model=model2, checkpointer=InMemoryAgentStore(), context_policy=policy(compress))
    with pytest.raises(SemanticCompactionError, match="invalid"):
        await loop2.ainvoke({"messages": older_history()}, cfg())
    assert model2.calls == []


async def test_denied_admission_never_falls_back_or_calls_callback():
    calls, terminal, reports = [], [], []

    async def compress(request):
        calls.append(request)
        return synopsis()

    model = FakeModel()
    loop = create_harness_loop(model=model, checkpointer=InMemoryAgentStore(),
                               context_policy=policy(compress, fallback=True), context_report_sink=reports.append)
    with pytest.raises(ModelDispatchDenied):
        await loop.ainvoke({"messages": older_history()}, cfg(), dispatch_hooks=ModelDispatchHooks(
            authorize=lambda context: False, terminal=terminal.append,
        ))
    assert calls == model.calls == []
    assert terminal[0].status == "not_dispatched" and terminal[0].not_dispatched_reason == "denied"
    assert reports[0].compression_outcome == "blocked"


async def test_terminal_hook_failure_is_not_hidden_by_fallback():
    async def compress(request):
        return synopsis()

    def terminal(outcome):
        raise RuntimeError("private settlement error")

    model = FakeModel()
    reports = []
    loop = create_harness_loop(model=model, checkpointer=InMemoryAgentStore(),
                               context_policy=policy(compress, fallback=True), context_report_sink=reports.append)
    with pytest.raises(ModelDispatchHookError):
        await loop.ainvoke({"messages": older_history()}, cfg(), dispatch_hooks=ModelDispatchHooks(terminal=terminal))
    assert model.calls == [] and reports[0].compression_outcome == "failed_unknown"


async def test_timeout_unknown_blocks_main_call_and_does_not_retry():
    attempts, terminal, reports = [], [], []

    async def slow(request):
        attempts.append(request)
        await asyncio.sleep(100)
        return synopsis()

    model = FakeModel()
    loop = create_harness_loop(model=model, checkpointer=InMemoryAgentStore(),
                               context_policy=policy(slow, fallback=True, timeout_seconds=0.01),
                               context_report_sink=reports.append)
    with pytest.raises(SemanticCompactionError, match="failed_unknown"):
        await loop.ainvoke({"messages": older_history()}, cfg(),
                           dispatch_hooks=ModelDispatchHooks(terminal=terminal.append))
    assert len(attempts) == 1 and model.calls == []
    assert terminal[0].status == "failed_unknown" and reports[0].compression_outcome == "failed_unknown"


async def test_task_cancellation_propagates_and_terminal_unknown_no_main():
    entered = asyncio.Event()
    reports, terminal = [], []

    async def slow(request):
        entered.set()
        await asyncio.sleep(100)

    model = FakeModel()
    loop = create_harness_loop(model=model, checkpointer=InMemoryAgentStore(),
                               context_policy=policy(slow, fallback=True), context_report_sink=reports.append)
    task = asyncio.create_task(loop.ainvoke({"messages": older_history()}, cfg(),
                                           dispatch_hooks=ModelDispatchHooks(terminal=terminal.append)))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not model.calls
    assert terminal[0].status == "cancelled_unknown"
    assert reports[0].compression_outcome == "cancelled"


async def test_changed_source_cannot_exceed_auxiliary_attempt_limit():
    class AddOldTurn(Middleware):
        name = "add_old"
        harness_layer = "memory"

        async def awrap_model_call(self, request, handler):
            messages = list(request.messages)
            if request.state.get("qianzhi_model_calls"):
                index = next(i for i, m in enumerate(messages)
                             if isinstance(m, HumanMessage) and m.content == "latest task")
                messages[index:index] = [HumanMessage(content="new projected history"), AIMessage(content="reply")]
            return await handler(request.override(messages=messages))

    attempts, reports = [], []

    async def compress(request):
        attempts.append(request.source_json())
        return synopsis()

    async def lookup(args, scope):
        return "fresh data"

    model = FakeModel([AIMessage(tool_calls=[{"id": "new", "name": "lookup", "args": {}}])])
    loop = create_harness_loop(
        model=model, tools=[HostTool("lookup", coroutine=lookup)], checkpointer=InMemoryAgentStore(),
        context_policy=policy(compress), context_report_sink=reports.append,
        extra_middleware=[AddOldTurn()],
    )
    with pytest.raises(SemanticCompactionError, match="unavailable"):
        await loop.ainvoke({"messages": older_history()}, cfg())
    assert len(attempts) == 1 and len(model.calls) == 1
    assert reports[-1].compression_outcome == "unavailable" and reports[-1].compression_attempts == 0


async def test_source_bounds_and_preserved_offload_pointer_in_actual_projection():
    archived = '{"kind":"archived_tool_result","reference":"ar_' + ("a" * 48) + '","characters":1}'
    history = [
        HumanMessage(content="first goal"), AIMessage(content="first answer"),
        HumanMessage(content="archive query"), AIMessage(tool_calls=[{"id": "ar", "name": "lookup", "args": {}}]),
        ToolMessage(content=archived, tool_call_id="ar"), AIMessage(content="archive answer"),
        HumanMessage(content="old complete"), AIMessage(content="text " * 600),
        HumanMessage(content="unanswered"),
        HumanMessage(content="latest task"),
    ]
    grabbed = []

    async def compress(request):
        grabbed.append(request.source_json())
        return SemanticSummary("Old complete", evidence=(SemanticEvidence("s2", "source text"),))

    model = FakeModel()
    loop = create_harness_loop(model=model, checkpointer=InMemoryAgentStore(), context_policy=policy(compress))
    await loop.ainvoke({"messages": history}, cfg())
    assert len(grabbed) == 1 and "archive query" not in grabbed[0] and "unanswered" not in grabbed[0]
    assert any(m.get("tool_call_id") == "ar" and m["content"] == archived for m in model.calls[0])
    assert any(m["content"] == "unanswered" for m in model.calls[0])

    model2 = FakeModel()
    loop2 = create_harness_loop(model=model2, checkpointer=InMemoryAgentStore(),
                                context_policy=policy(compress, max_input_bytes=10, fallback=True))
    # Still explicitly trims the old complete non-archive turn without a model call.
    await loop2.ainvoke({"messages": history}, cfg())
    assert len(grabbed) == 1 and len(model2.calls) == 1
    assert any(m.get("tool_call_id") == "ar" and m["content"] == archived for m in model2.calls[0])


async def test_actual_model_adapter_uses_separate_nonstream_no_tool_wire_and_output_cap():
    bodies = []

    async def transport(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={
            "choices": [{"message": {"content": synopsis().to_json()}, "finish_reason": "stop"}],
        })

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        adapter = OpenAICompatibleChatModel(
            base_url="http://127.0.0.1:1/v1", model="fixture-small", client=client,
            retry_policy="pre_dispatch_only", max_retries=0, max_output_tokens=500,
            require_finish_reason=True, tools=(HostTool("must_not_use"),),
        )
        summarizer = ModelSemanticSummarizer(adapter, context_window=10000, reserved_output_tokens=500)
        model = FakeModel()
        loop = create_harness_loop(model=model, checkpointer=InMemoryAgentStore(),
                                   context_policy=policy(summarizer))
        await loop.ainvoke({"messages": older_history()}, cfg())
    assert len(bodies) == 1 and len(model.calls) == 1
    body = bodies[0]
    assert body["max_tokens"] == 500 and "tools" not in body and body.get("stream") is not True
    assert "latest task" not in json.dumps(body) and "older evidence" in json.dumps(body)


async def test_direct_preparation_cannot_bypass_invocation_admission():
    async def compress(request):
        pytest.fail("missing host dispatch scope")

    context = policy(compress)
    request = LoopRequest(messages=tuple(older_history()))
    with pytest.raises(ContextWindowError, match="asynchronous"):
        context.prepare(request)
    with pytest.raises(SemanticCompactionError, match="blocked"):
        await context.aprepare(request)


def test_bad_config_and_retrying_or_streaming_adapter_are_rejected():
    async def compress(request):
        return synopsis()

    with pytest.raises(ValueError, match="explicit allow_history_compaction"):
        ContextWindowPolicy(2000, 100, semantic_compaction=SemanticCompaction(compress, fallback_to_trim=True))
    with pytest.raises(ValueError, match="max_output_tokens"):
        ModelSemanticSummarizer(OpenAICompatibleChatModel(max_retries=0, retry_policy="pre_dispatch_only"),
                                2000, 100)
    with pytest.raises(ValueError, match="implicit retries"):
        ModelSemanticSummarizer(OpenAICompatibleChatModel(max_output_tokens=100), 2000, 100)
    with pytest.raises(ValueError, match="non-streaming"):
        ModelSemanticSummarizer(OpenAICompatibleChatModel(max_output_tokens=100, stream=True,
                                                          retry_policy="pre_dispatch_only", max_retries=0),
                                2000, 100)



async def test_callback_streams_are_not_ambient_user_output_or_reasoning():
    from qianzhi_harness.engine.streaming import (
        emit_delta,
        emit_reasoning_delta,
        reset_reasoning_sink,
        reset_stream_sink,
        set_reasoning_sink,
        set_stream_sink,
    )

    actual = []
    reasoning = []
    events = []

    async def compress(request):
        await emit_delta("internal historical summary")
        await emit_reasoning_delta("private fixture reasoning")
        return synopsis()

    model = FakeModel()
    loop = create_harness_loop(model=model, checkpointer=InMemoryAgentStore(), context_policy=policy(compress))
    stream_token = set_stream_sink(actual.append)
    reasoning_token = set_reasoning_sink(reasoning.append)
    try:
        await loop.ainvoke({"messages": older_history()}, cfg(), event_sink=events.append)
    finally:
        reset_reasoning_sink(reasoning_token)
        reset_stream_sink(stream_token)
    assert actual == reasoning == []
    assert all(event.character_count is None for event in events)


async def test_valid_but_oversize_final_summary_only_explicit_trim_and_no_extra_call():
    attempted = []

    async def compress(request):
        attempted.append(request)
        return SemanticSummary("historic " * 180)

    reports = []
    model = FakeModel()
    loop = create_harness_loop(
        model=model, checkpointer=InMemoryAgentStore(), context_policy=policy(compress, fallback=True),
        context_report_sink=reports.append,
    )
    await loop.ainvoke({"messages": older_history()}, cfg())
    assert len(attempted) == len(model.calls) == 1
    assert reports[0].compression_outcome == "trimmed_fallback"
    assert reports[0].compression_fallback_reason == "unavailable"
    assert reports[0].compression_output_bytes > 1000
    assert reports[0].compression_duration_ms > 0 and reports[0].estimated_after <= reports[0].input_budget


async def test_nested_and_detached_callbacks_cannot_borrow_active_semantic_scope():
    captured = []
    release_child = asyncio.Event()
    entered_child = asyncio.Event()
    context = None

    async def compress(request):
        # The active adapter receipt capability cannot be masqueraded as a
        # second semantic or main dispatch.
        with pytest.raises(SemanticCompactionError, match="blocked"):
            await context.aprepare(LoopRequest(messages=tuple(older_history())))

        async def detached():
            entered_child.set()
            await release_child.wait()
            with pytest.raises(SemanticCompactionError, match="blocked"):
                await context.aprepare(LoopRequest(messages=tuple(older_history())))

        captured.append(asyncio.create_task(detached()))
        await entered_child.wait()
        return synopsis()

    context = policy(compress, max_attempts_per_invocation=2)
    model = FakeModel()
    admitted = []
    loop = create_harness_loop(model=model, checkpointer=InMemoryAgentStore(), context_policy=context)

    def admit(dispatch):
        admitted.append(dispatch)
        return True

    await loop.ainvoke({"messages": older_history()}, cfg(), dispatch_hooks=ModelDispatchHooks(authorize=admit))
    release_child.set()
    await captured[0]
    assert len(admitted) == 2 and len(model.calls) == 1
