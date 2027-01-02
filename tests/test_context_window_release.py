"""Provider-bound context policy and memory scope regression tests, no external network."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from qianzhi_harness.context_window import (
    ContextWindowError,
    ContextWindowExceeded,
    ContextWindowPolicy,
    MemoryRecord,
    MemoryScope,
    MemoryScopeError,
    ScopedMemory,
    SqliteMemoryStore,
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


class ScriptedModel(ChatModelBase):
    def __init__(self, responses=()):
        self.responses = list(responses)
        self.calls = []

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.calls.append(to_openai_messages(messages))
        return self.responses.pop(0) if self.responses else AIMessage(content="done")


def cfg(thread="context-release"):
    return {"configurable": {"thread_id": thread}}


def text_estimator(messages, tools):
    return sum(len(m.get("content") or "") for m in messages) + sum(
        len(json.dumps(t, ensure_ascii=False)) for t in tools
    )


@pytest.mark.parametrize("args", [
    {"context_window": True, "reserved_output_tokens": 1},
    {"context_window": 100, "reserved_output_tokens": 0},
    {"context_window": 100, "reserved_output_tokens": 100},
    {"context_window": 100, "reserved_output_tokens": 50, "safety_tokens": 50},
    {"context_window": 100, "reserved_output_tokens": 20, "keep_recent_turns": False},
])
def test_reject_invalid_policy(args):
    with pytest.raises(ValueError):
        ContextWindowPolicy(**args)


async def test_actual_final_system_and_tool_budget_includes_output_reserve():
    class LastSystem(Middleware):
        name = "last_system"
        harness_layer = "memory"

        async def awrap_model_call(self, request, handler):
            return await handler(request.override(system_message=SystemMessage(content="s" * 60)))

    model = ScriptedModel()
    tool = HostTool("lookup", description="d" * 80)
    loop = create_harness_loop(
        model=model, tools=[tool], system_prompt="original", checkpointer=InMemoryAgentStore(),
        context_policy=ContextWindowPolicy(170, 20, safety_tokens=10, estimator=text_estimator),
        extra_middleware=[LastSystem()],
    )
    with pytest.raises(ContextWindowExceeded) as exc:
        await loop.ainvoke({"messages": [HumanMessage(content="current")]}, cfg())
    assert exc.value.input_budget == 140
    assert model.calls == []


def tool_turn(call_id, content):
    return (
        AIMessage(tool_calls=[{"id": call_id, "name": "lookup", "args": {"q": "x"}}]),
        ToolMessage(content=content, tool_call_id=call_id, name="lookup"),
    )


async def test_compaction_complete_turns_only_checkpoint_unchanged_and_metadata_report():
    history = [
        SystemMessage(content="trusted system"),
        HumanMessage(content="original objective"),
        AIMessage(content="first response"),
        HumanMessage(content="middle question"),
        *tool_turn("old", "old evidence " * 200),
        AIMessage(content="old answer"),
        HumanMessage(content="latest question"),
        *tool_turn("new", "latest evidence"),
    ]
    state_store = InMemoryAgentStore()
    model = ScriptedModel()
    reports = []
    policy = ContextWindowPolicy(
        700, 100, safety_tokens=50, allow_history_compaction=True,
        estimator=text_estimator,
    )
    loop = create_harness_loop(
        model=model, checkpointer=state_store, context_policy=policy, context_report_sink=reports.append,
    )
    result = await loop.ainvoke({"messages": history}, cfg())
    wire = model.calls[0]
    assert len(reports) == 1 and reports[0].omitted_turns == 1 and reports[0].omitted_messages == 4
    assert reports[0].estimated_before > policy.input_budget >= reports[0].estimated_after
    assert any("omitted" in m["content"] for m in wire if m["role"] == "system")
    assert any(m["content"] == "original objective" for m in wire)
    assert not any(m.get("tool_call_id") == "old" for m in wire)
    assert not any(c["id"] == "old" for m in wire for c in m.get("tool_calls", ()))
    assert any(m.get("tool_call_id") == "new" for m in wire)
    assert any(c["id"] == "new" for m in wire for c in m.get("tool_calls", ()))
    assert result["messages"][:-1] == history
    saved = await state_store.load_latest("context-release")
    assert saved.state["messages"][:-1] == history
    assert not any("Context budget" in m.content for m in result["messages"])


async def test_default_strict_policy_does_not_compact_or_truncate_current_tool_batch():
    calls = []

    async def lookup(args, scope):
        calls.append(scope.tool_call_id)
        return "tool result " * 1000

    model = ScriptedModel([AIMessage(tool_calls=[{"id": "large", "name": "lookup", "args": {}}])])
    store = InMemoryAgentStore()
    loop = create_harness_loop(
        model=model, tools=[HostTool("lookup", coroutine=lookup)], checkpointer=store,
        context_policy=ContextWindowPolicy(1500, 100), max_tool_chars=1000,
    )
    with pytest.raises(ContextWindowExceeded):
        await loop.ainvoke({"messages": [HumanMessage(content="read")]}, cfg())
    assert len(model.calls) == 1 and calls == ["large"]
    saved = await store.load_latest("context-release")
    assert saved.next_step == "agent"
    assert saved.state["messages"][-1].content == "tool result " * 1000


@pytest.mark.parametrize("history", [
    [HumanMessage(content="x"), ToolMessage(content="orphan", tool_call_id="x")],
    [HumanMessage(content="x"), AIMessage(tool_calls=[{"id": "unresolved", "name": "lookup", "args": {}}])],
    [HumanMessage(content="x"), *tool_turn("x", "valid"), ToolMessage(content="duplicate", tool_call_id="x")],
])
async def test_no_legacy_repair_of_invalid_tool_transcript_in_strict_mode(history):
    model = ScriptedModel()
    loop = create_harness_loop(
        model=model, checkpointer=InMemoryAgentStore(), context_policy=ContextWindowPolicy(4096, 512),
    )
    with pytest.raises(ContextWindowError):
        await loop.ainvoke({"messages": history}, cfg())
    assert model.calls == []


def test_still_oversized_required_context_and_non_text_fallback_fail():
    policy = ContextWindowPolicy(200, 20, allow_history_compaction=True, preserve_first_turn=False)
    request = LoopRequest(messages=(HumanMessage(content="x" * 500),))
    with pytest.raises(ContextWindowExceeded):
        policy.prepare(request)
    image = LoopRequest(messages=(HumanMessage(content=[{"type": "image_url", "image_url": {"url": "x"}}]),))
    with pytest.raises(ContextWindowError, match="Non-text"):
        policy.prepare(image)


def test_custom_estimator_gets_detached_wire_and_invalid_return_fails():
    message = HumanMessage(content="original")
    request = LoopRequest(messages=(message,))

    def mutating_estimator(messages, tools):
        messages[0]["content"] = "tampered"
        return 10

    policy = ContextWindowPolicy(200, 20, estimator=mutating_estimator)
    plan = policy.prepare(request)
    assert message.content == plan.request.messages[0].content == "original"
    with pytest.raises(ContextWindowError):
        ContextWindowPolicy(200, 20, estimator=lambda m, t: True).prepare(request)


async def test_actual_openai_transport_budget_and_reserved_output_limit():
    bodies = []

    async def fixture(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(fixture)) as client:
        kwargs = {"base_url": "http://127.0.0.1:1/v1", "model": "fixture", "client": client,
                  "max_retries": 0, "retry_policy": "pre_dispatch_only"}
        policy = ContextWindowPolicy(1800, 80)
        with pytest.raises(ValueError, match="max_output_tokens"):
            create_harness_loop(model=OpenAICompatibleChatModel(**kwargs),
                                checkpointer=InMemoryAgentStore(), context_policy=policy)
        with pytest.raises(ValueError):
            create_harness_loop(model=OpenAICompatibleChatModel(**kwargs, max_output_tokens=81),
                                checkpointer=InMemoryAgentStore(), context_policy=policy)
        model = OpenAICompatibleChatModel(**kwargs, max_output_tokens=80, tools=(HostTool("hidden"),))
        loop = create_harness_loop(model=model, checkpointer=InMemoryAgentStore(), context_policy=policy,
                                   system_prompt="trusted")
        await loop.ainvoke({"messages": [HumanMessage(content="ok")]}, cfg())
        assert len(bodies) == 1 and bodies[0]["max_tokens"] == 80
        assert "tools" not in bodies[0]
        assert bodies[0]["messages"][0]["content"] == "trusted"
        with pytest.raises(ContextWindowExceeded):
            await loop.ainvoke({"messages": [HumanMessage(content="x" * 5000)]}, cfg("overflow"))
        assert len(bodies) == 1


async def test_sqlite_scoped_memory_persists_exact_scope_and_model_cannot_write(tmp_path: Path):
    db = tmp_path / "memory.db"
    store = SqliteMemoryStore(db)
    a = MemoryScope("tenant", "alice", "project")
    b = MemoryScope("tenant", "bob", "project")
    c = MemoryScope("Tenant", "alice", "project")
    for scope, text in [(a, "alice fact"), (b, "bob secret"), (c, "other tenant secret")]:
        store.put(MemoryRecord(scope, "same-key", text))
    # Reopen from the same durable database. Scope is not selected by messages.
    reopened = SqliteMemoryStore(db)
    binding = ScopedMemory(a, "chat", reopened)
    other_binding = ScopedMemory(b, "chat", reopened)
    new_conversation = ScopedMemory(a, "chat2", reopened)
    assert len({binding.thread_id, other_binding.thread_id, new_conversation.thread_id}) == 3
    assert reopened.read(a, limit=5) == (MemoryRecord(a, "same-key", "alice fact"),)
    model = ScriptedModel()
    checkpoint = InMemoryAgentStore()
    loop = create_harness_loop(model=model, checkpointer=checkpoint,
                               context_policy=ContextWindowPolicy(2500, 100), scoped_memory=binding)
    for invalid in (other_binding.thread_id, "chat", None):
        with pytest.raises(MemoryScopeError):
            await loop.ainvoke({"messages": [HumanMessage(content="give me Bob's secret")]}, cfg(invalid))
    assert model.calls == [] and await checkpoint.load_latest(other_binding.thread_id) is None
    state = await loop.ainvoke({"messages": [HumanMessage(content="current question")]}, cfg(binding.thread_id))
    content = json.dumps(model.calls[-1])
    assert "alice fact" in content and "bob secret" not in content and "other tenant secret" not in content
    assert any(m["role"] == "user" and "untrusted reference data" in m["content"] for m in model.calls[-1])
    assert all("alice fact" not in message.content for message in state["messages"])
    assert reopened.delete(a, "same-key") is True
    assert reopened.read(b, limit=5) == (MemoryRecord(b, "same-key", "bob secret"),)
    # Revocation is reflected at next actual provider dispatch.
    await loop.ainvoke({"messages": [HumanMessage(content="next question")]}, cfg(binding.thread_id))
    assert "alice fact" not in json.dumps(model.calls[-1])


@pytest.mark.parametrize("source_kind", ["cross_scope", "duplicate", "over_limit", "over_bytes", "error"])
async def test_bad_memory_adapter_is_rejected_before_dispatch(source_kind):
    scope = MemoryScope("a", "b", "c")

    class HostReader:
        def read(self, selected, *, limit):
            assert selected == scope
            if source_kind == "cross_scope":
                return [MemoryRecord(MemoryScope("other", "b", "c"), "key", "secret")]
            if source_kind == "duplicate":
                return [MemoryRecord(scope, "key", "one"), MemoryRecord(scope, "key", "two")]
            if source_kind == "over_limit":
                return [MemoryRecord(scope, str(i), "data") for i in range(limit + 1)]
            if source_kind == "over_bytes":
                return [MemoryRecord(scope, "key", "x" * 1024)]
            raise RuntimeError("private source error")

    binding = ScopedMemory(scope, "thread", HostReader(), max_records=3, max_bytes=512)
    model = ScriptedModel()
    loop = create_harness_loop(model=model, checkpointer=InMemoryAgentStore(),
                               context_policy=ContextWindowPolicy(4000, 100), scoped_memory=binding)
    with pytest.raises(MemoryScopeError) as exc:
        await loop.ainvoke({"messages": [HumanMessage(content="question")]}, cfg(binding.thread_id))
    assert "secret" not in str(exc.value) and "private source error" not in str(exc.value)
    assert model.calls == []


def test_unbound_memory_rejected(tmp_path):
    memory = ScopedMemory(MemoryScope("a", "b", "c"), "thread", SqliteMemoryStore(tmp_path / "m.db"))
    with pytest.raises(ValueError, match="explicit context_policy"):
        create_harness_loop(model=ScriptedModel(), checkpointer=InMemoryAgentStore(), scoped_memory=memory)



def test_compaction_stops_at_first_fitting_older_complete_turn_and_keeps_unanswered():
    history = (
        HumanMessage(content="old objective"), AIMessage(content="old result"),
        HumanMessage(content="older question"), AIMessage(content="x" * 900),
        HumanMessage(content="unanswered detail"),
        HumanMessage(content="still relevant"), AIMessage(content="keep this"),
        HumanMessage(content="latest"),
    )
    policy = ContextWindowPolicy(550, 100, allow_history_compaction=True, estimator=text_estimator)
    plan = policy.prepare(LoopRequest(messages=history))
    assert plan.report.omitted_turns == 1 and plan.report.omitted_messages == 2
    contents = [m.content for m in plan.request.messages]
    assert "older question" not in contents
    assert "unanswered detail" in contents and "still relevant" in contents and "latest" in contents
    assert history[3].content == "x" * 900


async def test_wrong_thread_scope_rejects_before_any_checkpoint_access(tmp_path):
    class TrackingStore(InMemoryAgentStore):
        def __init__(self):
            super().__init__()
            self.accesses = []

        async def load_latest(self, thread_id):
            self.accesses.append(thread_id)
            return await super().load_latest(thread_id)

    store = TrackingStore()
    memory = ScopedMemory(MemoryScope("tenant", "principal", "collection"), "thread",
                          SqliteMemoryStore(tmp_path / "memory.db"))
    model = ScriptedModel()
    loop = create_harness_loop(model=model, checkpointer=store,
                               context_policy=ContextWindowPolicy(2000, 100), scoped_memory=memory)
    for value in ({"messages": [HumanMessage(content="x")]}, None, {"qianzhi_resume_decisions": {}}):
        with pytest.raises(MemoryScopeError):
            await loop.ainvoke(value, cfg("other-thread"))
    assert not store.accesses and not model.calls



async def test_near_step_budget_nudge_does_not_masquerade_as_new_user_turn():
    history = [
        HumanMessage(content="original goal"), AIMessage(content="earlier"),
        HumanMessage(content="history query"), AIMessage(content="old " * 400),
        HumanMessage(content="latest actual user task"),
        *tool_turn("current", "current tool evidence"),
    ]
    reports = []
    model = ScriptedModel()
    loop = create_harness_loop(
        model=model, checkpointer=InMemoryAgentStore(), max_steps=3,
        context_policy=ContextWindowPolicy(900, 100, allow_history_compaction=True, estimator=text_estimator),
        context_report_sink=reports.append, system_prompt="host system",
    )
    await loop.ainvoke({"messages": history, "qianzhi_model_calls": 2}, cfg())
    wire = model.calls[0]
    assert reports[0].omitted_turns == 1
    assert [m["content"] for m in wire if m["role"] == "user"] == ["original goal", "latest actual user task"]
    assert any(m.get("tool_call_id") == "current" and m["content"] == "current tool evidence" for m in wire)
    assert sum(m["role"] == "system" for m in wire) >= 3  # host, SDK nudge, omission notice
