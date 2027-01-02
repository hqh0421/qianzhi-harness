"""Real AgentLoop projection/archives with synthetic models and temporary SQLite."""
from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from dataclasses import asdict

import pytest

from qianzhi_harness.context_offload import (
    OffloadAccessError,
    OffloadBinding,
    OffloadError,
    OffloadReport,
    SqliteOffloadStore,
    ToolResultOffloadMiddleware,
)
from qianzhi_harness.context_window import (
    ContextWindowPolicy,
    MemoryScope,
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
    ToolMessage,
    ToolScope,
    to_openai_messages,
)
from qianzhi_harness.runtime import create_harness_loop

READ = "read_archived_tool_result"
LARGE = "报价甲乙丙丁" * 350
POLICY = ContextWindowPolicy(6500, 400, safety_tokens=100)


def binding(tenant="tenant", principal="principal", collection="collection", conversation="s1"):
    return OffloadBinding(MemoryScope(tenant, principal, collection), conversation)


def cfg(bound):
    return {"configurable": {"thread_id": bound.thread_id}}


def invocation(name, call_id, args=None):
    return AIMessage(tool_calls=[{"id": call_id, "name": name, "args": args or {}}])


def marker(messages):
    return next(json.loads(m["content"]) for m in messages
                if m["role"] == "tool" and m["content"].startswith('{"kind":"archived_tool_result"'))


class Model(ChatModelBase):
    def __init__(self, respond):
        self.respond = respond
        self.calls = []
        self.tool_names = ()

    def bind_tools(self, tools):
        self.tool_names = tuple(t.name for t in tools)
        return self

    async def ainvoke(self, messages):
        wire = to_openai_messages(messages)
        self.calls.append(wire)
        return self.respond(len(self.calls), wire)


async def lookup(args, scope):
    return LARGE


def build(model, middleware, *, store=None, tools=()):
    return create_harness_loop(
        model=model,
        tools=tools,
        checkpointer=store if store is not None else InMemoryAgentStore(),
        context_policy=POLICY,
        extra_middleware=[middleware],
    )


async def test_actual_loop_archive_read_scope_checkpoint_and_dedup(tmp_path):
    bound = binding()
    archive = SqliteOffloadStore(tmp_path / "archive.db")
    reports, auth_calls = [], []

    def auth(b, artifact, scope):
        auth_calls.append((b, artifact, scope.tool_call_id))
        return True

    middleware = ToolResultOffloadMiddleware(
        bound, archive, tool_names=["lookup"], inline_limit_bytes=512,
        authorize_read=auth, max_read_chars=12, report_sink=reports.append,
    )

    def respond(n, messages):
        if n == 1:
            return invocation("lookup", "call-result")
        if n == 2:
            ref = marker(messages)["reference"]
            return invocation(READ, "call-read", {"reference": ref, "offset": 3, "limit": 9})
        assert any(json.loads(m["content"])["text"] == LARGE[3:12] for m in messages
                   if m.get("tool_call_id") == "call-read")
        return AIMessage(content="done")

    model = Model(respond)
    checkpoint = InMemoryAgentStore()
    loop = build(model, middleware, store=checkpoint, tools=[HostTool("lookup", coroutine=lookup)])
    state = await loop.ainvoke({"messages": [HumanMessage(content="查报价")]}, cfg(bound))

    assert len(model.calls) == 3 and READ in model.tool_names
    assert marker(model.calls[1]) == marker(model.calls[2])
    assert marker(model.calls[1])["utf8_bytes"] == len(LARGE.encode())
    assert LARGE not in json.dumps(model.calls, ensure_ascii=False)
    assert any(m.get("tool_call_id") == "call-result" for m in model.calls[1])
    assert any(c["id"] == "call-result" for m in model.calls[1] for c in m.get("tool_calls", ()))
    assert [r.new_artifacts for r in reports] == [0, 1, 0]
    assert reports[1].original_utf8_bytes > reports[1].projected_utf8_bytes
    assert set(asdict(reports[1])) == {
        "offloaded_results", "original_utf8_bytes", "projected_utf8_bytes", "new_artifacts",
    }
    assert len(auth_calls) == 1 and auth_calls[0][0] == bound and auth_calls[0][2] == "call-read"
    assert auth_calls[0][1].sha256 == hashlib.sha256(LARGE.encode()).hexdigest()
    saved = await checkpoint.load_latest(bound.thread_id)
    assert any(type(m) is ToolMessage and m.content == LARGE for m in state["messages"])
    assert any(type(m) is ToolMessage and m.content == LARGE for m in saved.state["messages"])
    assert not any('"kind":"archived_tool_result"' in m.content for m in saved.state["messages"])
    assert not any(READ in name for name in middleware.tool_names)
    with sqlite3.connect(archive.path) as db:
        assert db.execute("SELECT count(*) FROM harness_tool_result_archive").fetchone()[0] == 1


async def test_reopen_archive_and_cross_thread_or_denied_ref(tmp_path):
    first = binding()
    database = tmp_path / "archive.db"
    mid = ToolResultOffloadMiddleware(
        first, SqliteOffloadStore(database), tool_names=["lookup"], inline_limit_bytes=512,
    )
    model = Model(lambda n, wire: AIMessage(content="done"))
    history = [
        HumanMessage(content="task"), invocation("lookup", "cid"),
        ToolMessage(content=LARGE, tool_call_id="cid", name="lookup"),
    ]
    await build(model, mid).ainvoke({"messages": history}, cfg(first))
    ref = marker(model.calls[0])["reference"]
    assert READ not in model.tool_names

    # A different store instance has the same durable artifact. Changing even
    # one component of the host binding must hide it before authorizer invocation.
    seen = []
    for current, permitted, expected in [
        (binding(conversation="s2"), True, False),
        (binding(tenant="other"), True, False),
        (binding(principal="other"), True, False),
        (binding(collection="other"), True, False),
        (first, False, False),
        (first, True, True),
    ]:
        seen.clear()

        def authorizer(b, a, scope, permitted=permitted):
            seen.append(b)
            return permitted

        current_mid = ToolResultOffloadMiddleware(
            current, SqliteOffloadStore(database), tool_names=["lookup"],
            authorize_read=authorizer, max_read_chars=8,
        )
        reading = Model(lambda n, wire: invocation(READ, "reader", {"reference": ref, "offset": 0, "limit": 8})
                        if n == 1 else AIMessage(content="done"))
        state = await build(reading, current_mid).ainvoke(
            {"messages": [HumanMessage(content="recover")]}, cfg(current),
        )
        tool_result = next(m for m in state["messages"] if type(m) is ToolMessage)
        if expected:
            assert json.loads(tool_result.content)["text"] == LARGE[:8]
            assert tool_result.status == "success"
        else:
            assert tool_result.status == "error"
            assert tool_result.content == "Archived tool result unavailable or not authorized"
        assert seen == ([first] if current == first else [])


async def test_bound_thread_validated_before_checkpoint_read(tmp_path):
    class NeverLoad(InMemoryAgentStore):
        async def load_latest(self, thread_id):
            pytest.fail("mismatched binding must be rejected before checkpoint access")

    bound = binding()
    mid = ToolResultOffloadMiddleware(bound, SqliteOffloadStore(tmp_path / "a.db"), tool_names=["lookup"])
    model = Model(lambda n, wire: pytest.fail("must not call provider"))
    with pytest.raises(OffloadAccessError):
        await build(model, mid, store=NeverLoad()).ainvoke(
            {"messages": [HumanMessage(content="x")]}, cfg(binding(conversation="wrong")),
        )
    assert not model.calls
    memory = ScopedMemory(bound.scope, bound.conversation_id, SqliteMemoryStore(tmp_path / "mem.db"))
    assert memory.thread_id == bound.thread_id


async def test_atomic_quota_failure_and_no_provider(tmp_path):
    bound = binding()
    archive = SqliteOffloadStore(tmp_path / "quota.db", max_artifact_bytes=1024,
                                 max_thread_bytes=1024, max_thread_artifacts=2)
    mid = ToolResultOffloadMiddleware(bound, archive, tool_names=["lookup"], inline_limit_bytes=256)
    model = Model(lambda n, wire: pytest.fail("archive failure must precede provider"))
    calls = AIMessage(tool_calls=[
        {"id": "a", "name": "lookup", "args": {}}, {"id": "b", "name": "lookup", "args": {}},
    ])
    history = [
        HumanMessage(content="x"), calls,
        ToolMessage(content="a" * 700, name="lookup", tool_call_id="a"),
        ToolMessage(content="b" * 700, name="lookup", tool_call_id="b"),
    ]
    with pytest.raises(OffloadError):
        await build(model, mid).ainvoke({"messages": history}, cfg(bound))
    with sqlite3.connect(archive.path) as db:
        assert db.execute("SELECT count(*) FROM harness_tool_result_archive").fetchone()[0] == 0


async def test_allowlisted_success_only_and_no_mutation(tmp_path):
    bound = binding()
    archive = SqliteOffloadStore(tmp_path / "a.db")
    reports = []
    mid = ToolResultOffloadMiddleware(bound, archive, tool_names=["lookup"],
                                      inline_limit_bytes=256, report_sink=reports.append)
    error = ToolMessage(content="error" * 300, name="lookup", tool_call_id="err", status="error")
    other = ToolMessage(content="other" * 300, name="other", tool_call_id="oth")
    small = ToolMessage(content="small", name="lookup", tool_call_id="small")
    history = (
        HumanMessage(content="x"), invocation("lookup", "err"), error,
        invocation("other", "oth"), other, invocation("lookup", "small"), small,
    )
    async def terminal(req):
        assert req.messages == history
        return AIMessage(content="ok")
    await mid.awrap_model_call(LoopRequest(messages=history), terminal)
    assert reports == [OffloadReport(0, 0, 0, 0)]
    assert error.content == "error" * 300 and other.content == "other" * 300


@pytest.mark.parametrize("read_args", [
    {"reference": "../etc/passwd", "limit": 1},
    {"reference": "ar_" + "0" * 48, "limit": 1, "thread": "other"},
    {"reference": "ar_" + "0" * 48, "limit": True},
    {"reference": "ar_" + "0" * 48, "limit": 513},
    {"reference": "ar_" + "0" * 48, "offset": -1},
])
async def test_invalid_retrieval_args_never_dispatch_authorizer(tmp_path, read_args):
    mid = ToolResultOffloadMiddleware(
        binding(), SqliteOffloadStore(tmp_path / "a.db"), tool_names=["lookup"],
        authorize_read=lambda *args: pytest.fail("unavailable or invalid reference was authorized"),
    )
    result = await mid.tools[0].ainvoke(read_args, scope=ToolScope("reader"))
    assert result.status == "error"


async def test_corruption_does_not_return_payload_and_host_cleanup_is_exact(tmp_path):
    db = tmp_path / "a.db"
    archive = SqliteOffloadStore(db)
    a, b = binding(conversation="a"), binding(conversation="b")
    payload = ToolMessage(content=LARGE, name="lookup", tool_call_id="same")
    meta_a, _ = archive._archive(a, [payload])
    meta_b, _ = archive._archive(b, [payload])
    assert meta_a[0].reference != meta_b[0].reference
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE harness_tool_result_archive SET payload=? WHERE reference=?",
                     (b"corrupted", meta_a[0].reference))
    mid = ToolResultOffloadMiddleware(a, archive, tool_names=["lookup"], authorize_read=lambda *args: True)
    result = await mid.tools[0].ainvoke({"reference": meta_a[0].reference, "limit": 8},
                                        scope=ToolScope("reader"))
    assert result.status == "error" and "corrupted" not in result.content
    assert archive.delete_thread(a) == 1
    assert archive._read(b, meta_b[0].reference, 0, 5, lambda *args: True, ToolScope("read"))["text"] == LARGE[:5]


async def test_cancellation_before_provider_never_dispatches(tmp_path):
    bound = binding()
    archive = SqliteOffloadStore(tmp_path / "a.db")

    def cancel(report):
        assert report.offloaded_results == 1
        asyncio.current_task().cancel()

    mid = ToolResultOffloadMiddleware(bound, archive, tool_names=["lookup"],
                                      inline_limit_bytes=256, report_sink=cancel)
    model = Model(lambda n, wire: pytest.fail("cancelled archive cannot dispatch provider"))
    history = [HumanMessage(content="x"), invocation("lookup", "a"),
               ToolMessage(content=LARGE, name="lookup", tool_call_id="a")]
    task = asyncio.create_task(build(model, mid).ainvoke({"messages": history}, cfg(bound)))
    with pytest.raises(asyncio.CancelledError):
        await task
    # Archive was already atomically committed, and retry deduplicates it.
    with sqlite3.connect(archive.path) as db:
        assert db.execute("SELECT count(*) FROM harness_tool_result_archive").fetchone()[0] == 1


@pytest.mark.parametrize("opts", [
    {"tool_names": []},
    {"tool_names": "lookup"},
    {"tool_names": [READ]},
    {"tool_names": ["lookup", "lookup"]},
    {"tool_names": ["lookup"], "inline_limit_bytes": 5},
    {"tool_names": ["lookup"], "max_read_chars": 2049},
])
def test_invalid_offload_configuration(tmp_path, opts):
    with pytest.raises(ValueError):
        ToolResultOffloadMiddleware(binding(), SqliteOffloadStore(tmp_path / "a.db"), **opts)
