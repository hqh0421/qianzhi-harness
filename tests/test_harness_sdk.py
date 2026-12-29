"""Tests for Qianzhi-Harness SDK v0.1.0."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from qianzhi_harness import (
    LAYER_ORDER,
    AIMessage,
    BaseMessage,
    ChatModelBase,
    ContextMiddleware,
    HostTool,
    HumanMessage,
    Middleware,
    ModelCall,
    OpenAICompatibleChatModel,
    PatchToolCallsMiddleware,
    SqliteAgentStore,
    SummarizationMiddleware,
    ToolMessage,
    build_harness_stack,
    create_harness_loop,
    request_approval,
)
from qianzhi_harness.engine import to_openai_tool


class _ScriptedModel(ChatModelBase):
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[list[BaseMessage]] = []

    def bind_tools(self, tools: Any) -> _ScriptedModel:
        return self

    async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.calls.append(list(messages))
        return self._responses.pop(0) if self._responses else AIMessage(content="done")


class _EchoArgs(BaseModel):
    query: str


def test_tool_schema_keeps_title_arguments_but_strips_schema_titles() -> None:
    class Book(BaseModel):
        title: str

    class Shelf(BaseModel):
        title: str
        book: Book

    tool = HostTool(name="add_shelf", args_schema=Shelf)
    params = to_openai_tool(tool)["function"]["parameters"]
    assert params["required"] == ["title", "book"]
    assert "title" not in params
    assert params["properties"]["title"] == {"type": "string"}
    # v0.3 closes named object schemas while preserving the contributor's
    # regression: title remains an argument name, not schema metadata.
    assert params["additionalProperties"] is False
    assert params["properties"]["book"] == {
        "type": "object",
        "properties": {"title": {"type": "string"}},
        "required": ["title"],
        "additionalProperties": False,
    }


def test_harness_stack_order_and_patch_tool_calls() -> None:
    assert LAYER_ORDER == ("repair", "structure", "context", "summarization", "memory")
    stack = build_harness_stack(
        hooks=[
            SummarizationMiddleware(max_input_tokens=500),
            ContextMiddleware(max_tool_chars=1200),
            PatchToolCallsMiddleware(),
        ]
    )
    assert [h.name for h in stack.hooks] == ["patch_tool_calls", "context", "summarization"]

    dangling = (
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
            "content": "",
        },
    )
    patch = PatchToolCallsMiddleware().before_model(ModelCall(messages=dangling))
    assert patch is not None and len(patch.inserts) == 1
    assert patch.inserts[0][1]["tool_call_id"] == "c1"


def test_context_truncation_is_deterministic() -> None:
    ctx = ContextMiddleware(max_tool_chars=1000)
    big = "A" * 1500 + "B" * 1500
    call = ModelCall(messages=({"role": "tool", "tool_call_id": "t1", "content": big},))
    p1 = ctx.before_model(call)
    p2 = ctx.before_model(call)
    assert p1 is not None and p2 is not None
    assert p1.contents[0] == p2.contents[0]
    assert len(p1.contents[0]) <= 1000
    assert p1.contents[0].startswith("AAAA") and p1.contents[0].endswith("BBBB")


async def test_budget_guard_stops_repeated_tool_calls(tmp_path: Path) -> None:
    store = SqliteAgentStore(tmp_path / "h.db")
    await store.setup()

    async def ping(args: dict, scope: Any) -> str:
        return f"pong:{args['query']}"

    tool = HostTool(name="ping", description="ping", args_schema=_EchoArgs, coroutine=ping)
    same_call = AIMessage(content="", tool_calls=[{"id": "c", "name": "ping", "args": {"query": "x"}}])
    model = _ScriptedModel([
        AIMessage(content="", tool_calls=[{"id": "c1", "name": "ping", "args": {"query": "x"}}]),
        AIMessage(content="", tool_calls=[{"id": "c2", "name": "ping", "args": {"query": "x"}}]),
        AIMessage(content="", tool_calls=[{"id": "c3", "name": "ping", "args": {"query": "x"}}]),
        same_call,
    ])
    loop = create_harness_loop(model=model, tools=[tool], checkpointer=store, max_steps=10)
    final = await loop.ainvoke({"messages": [HumanMessage(content="go")]}, {"configurable": {"thread_id": "t-loop"}})
    assert final.get("qianzhi_stopped_reason") == "stagnation"


async def test_suspend_approval_and_sqlite_resume(tmp_path: Path) -> None:
    store = SqliteAgentStore(tmp_path / "approve.db")
    await store.setup()

    async def dangerous(args: dict, scope: Any) -> str:
        decision = request_approval({"call_id": scope.tool_call_id, "approval_key": "apply_patch"})
        if not decision.get("approved"):
            return "denied"
        return f"applied:{args['query']}"

    tool = HostTool(name="apply", description="apply", args_schema=_EchoArgs, coroutine=dangerous)
    model = _ScriptedModel([
        AIMessage(content="", tool_calls=[{"id": "call-9", "name": "apply", "args": {"query": "p1"}}]),
        AIMessage(content="all done"),
    ])
    loop = create_harness_loop(model=model, tools=[tool], checkpointer=store, max_steps=6)
    cfg = {"configurable": {"thread_id": "t-approve"}}

    paused = await loop.ainvoke({"messages": [HumanMessage(content="apply")]}, cfg)
    assert "__interrupt__" in paused
    pending = await store.load_pending_approvals("t-approve")
    assert "call-9" in pending

    resumed = await loop.ainvoke({"qianzhi_resume_decisions": {"call-9": {"approved": True, "approval_token": paused["__interrupt__"][0].value["approval_token"]}}}, cfg)
    assert resumed["messages"][-1].content == "all done"
    assert any(isinstance(m, ToolMessage) and "applied:p1" in m.content for m in resumed["messages"])


async def test_finish_gate_injects_nudge_once(tmp_path: Path) -> None:
    class _OnceGate(Middleware):
        name = "once_gate"
        harness_layer = "memory"

        def finish_gate(self, state: Any) -> dict[str, Any] | None:
            if state.get("gated"):
                return None
            return {"gated": True, "messages": [HumanMessage(content="finish checklist first")]}

    store = SqliteAgentStore(tmp_path / "gate.db")
    await store.setup()
    model = _ScriptedModel([AIMessage(content="early"), AIMessage(content="complete")])
    loop = create_harness_loop(
        model=model,
        checkpointer=store,
        extra_middleware=[_OnceGate()],
    )
    out = await loop.ainvoke({"messages": [HumanMessage(content="start")]}, {"configurable": {"thread_id": "t-gate"}})
    assert out["messages"][-1].content == "complete"
    assert len(model.calls) == 2


async def test_openai_compatible_model_retries_429_and_fails_401() -> None:
    attempts = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if req.url.path.endswith("/chat/completions") and attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        m = OpenAICompatibleChatModel(base_url="http://127.0.0.1:11434/v1", client=client, max_retries=2)
        res = await m.ainvoke([HumanMessage(content="hi")])
        assert res.content == "ok"
        assert attempts == 2

    def bad_auth(req: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="unauthorized")

    async with httpx.AsyncClient(transport=httpx.MockTransport(bad_auth)) as client:
        m2 = OpenAICompatibleChatModel(base_url="http://127.0.0.1:11434/v1", client=client, max_retries=2)
        with pytest.raises(httpx.HTTPStatusError):
            await m2.ainvoke([HumanMessage(content="hi")])
