"""Tool SDK security compatibility and public entry-point tests."""

from __future__ import annotations

import asyncio
import sys
import threading
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict, Field

if sys.version_info < (3, 12):
    from typing_extensions import TypedDict
else:
    from typing import TypedDict

from qianzhi_harness import (
    AIMessage,
    ChatModelBase,
    HostTool,
    HumanMessage,
    SqliteAgentStore,
    ToolMessage,
    create_harness_loop,
)
from qianzhi_harness.engine import tools as engine_tools
from qianzhi_harness.engine.middleware import ToolScope
from qianzhi_harness.toolkit import HostContext, ToolRegistry, function_tool


class Child(BaseModel):
    number: int


class Todo(TypedDict):
    text: str


class Args(BaseModel):
    model_config = ConfigDict(extra="allow")
    count: int = Field(alias="n")
    child: Child
    tasks: list[Todo]
    values: dict[str, int]
    enabled: bool = False


class Empty(BaseModel):
    pass


class Counter(BaseModel):
    count: int


SCOPE = ToolScope(tool_call_id="provider-correlation", state={"tenant": "not-authority"})


@pytest.mark.parametrize("legacy", [False, True])
async def test_validation_delivers_canonical_values_rejects_extras_even_old_pydantic(monkeypatch, legacy):
    if legacy:
        monkeypatch.setattr(engine_tools, "_HAS_EXTRA_OVERRIDE", False)
    called = []

    async def handler(args, scope):
        called.append((args, scope))
        return "ok"

    tool = HostTool("validate", args_schema=Args, coroutine=handler)
    good = {"n": "42", "child": {"number": "5"}, "tasks": [{"text": "run"}], "values": {"custom-key": "2"}}
    assert await tool.ainvoke(good, scope=SCOPE) == "ok"
    assert called == [({"count": 42, "child": {"number": 5}, "tasks": [{"text": "run"}],
                        "values": {"custom-key": 2}, "enabled": False}, SCOPE)]
    assert tool.tool_call_schema["additionalProperties"] is False
    assert tool.tool_call_schema["$defs"]["Child"]["additionalProperties"] is False
    for bad in (
        {**good, "host_secret": "LEAK-TEST"},
        {**good, "n": "not-an-integer"},
        {**good, "child": {"number": 1, "role": "admin"}},
        {**good, "tasks": [{"text": "run", "permission": True}]},
        {**good, "_raw": "LEAK-TEST"},
        {**good, "values": {"bad": object()}},
        [],
        {"_raw": "LEAK-TEST"},
        {"x": float("nan")},
    ):
        result = await tool.ainvoke(bad, scope=SCOPE)
        assert isinstance(result, ToolMessage) and result.status == "error"
        assert result.tool_call_id == SCOPE.tool_call_id
        assert "LEAK-TEST" not in result.content
    assert len(called) == 1


async def test_no_schema_and_custom_validator_contract():
    called = []

    async def handler(args, _scope):
        called.append(args)
        return args

    empty = HostTool("empty", coroutine=handler)
    assert empty.tool_call_schema["additionalProperties"] is False
    assert await empty.ainvoke({}, scope=SCOPE) == {}
    assert (await empty.ainvoke({"secret": "bad"}, scope=SCOPE)).status == "error"
    assert (await empty.ainvoke(None, scope=SCOPE)).status == "error"
    assert called == [{}]

    def validate(args):
        if set(args) != {"number"} or not isinstance(args["number"], int):
            raise ValueError("private validation error")
        return {"number": args["number"] + 1}

    custom = HostTool(
        "custom", coroutine=handler, auto_validate=False,
        model_schema_override={"type": "object", "properties": {"number": {"type": "integer"}}},
        argument_validator=validate,
    )
    assert await custom.ainvoke({"number": 2}, scope=SCOPE) == {"number": 3}
    assert (await custom.ainvoke({"number": "2"}, scope=SCOPE)).status == "error"
    assert (await custom.ainvoke({"number": 2, "extra": 1}, scope=SCOPE)).status == "error"
    assert called == [{}, {"number": 3}]

    legacy = HostTool("legacy", coroutine=handler, auto_validate=False)
    assert await legacy.ainvoke({"legacy": "trusted-self-validation"}, scope=SCOPE) == {"legacy": "trusted-self-validation"}
    assert (await legacy.ainvoke({"_raw": "invalid"}, scope=SCOPE)).status == "error"


async def test_registry_sync_async_scope_auth_and_approval():
    blocked_calls = []
    async_calls = []
    context = HostContext("verified-user", {"tenant": "trusted-tenant"})

    def blocked(count):
        blocked_calls.append(count)

    async def legitimate(count, *, _tool_scope, _host_context):
        async_calls.append((count, _tool_scope.tool_call_id, _host_context.principal, _host_context.values["tenant"]))
        return count + 1

    denied = function_tool(
        blocked, name="blocked", args_schema=Counter, host_context=context,
        authorize=lambda args, scope, host: host.values["tenant"] == "other",
    )
    approval_denied = function_tool(
        blocked, name="unapproved", args_schema=Counter, host_context=context,
        authorize=lambda args, scope, host: True,
        approve=lambda args, scope, host: "yes",  # not actual True
    )
    seen = []
    async def authorize(args, scope, host):
        seen.append(("auth", args["count"], host.principal))
        return True

    def approve(args, scope, host):
        seen.append(("approve", args["count"], host.principal))
        return True

    registered = function_tool(
        legitimate, args_schema=Counter, host_context=context, pass_scope=True, pass_context=True,
        authorize=authorize, approve=approve,
    )
    sync = function_tool(lambda count: count * 3, args_schema=Counter, name="multiply")
    registry = ToolRegistry([denied, approval_denied, registered, sync])
    assert tuple(registry) == registry.snapshot()
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register(sync)
    with pytest.raises(KeyError, match="Unknown"):
        registry.resolve("not-registered")
    assert (await registry.ainvoke("not-registered", {}, scope=SCOPE)).status == "error"
    assert (await registry.ainvoke("blocked", {"count": 1}, scope=SCOPE)).status == "error"
    assert (await registry.ainvoke("unapproved", {"count": 1}, scope=SCOPE)).status == "error"
    assert blocked_calls == []
    assert await registry.ainvoke("legitimate", {"count": "3"}, scope=SCOPE) == 4
    for forged in ("_tool_scope", "_host_context", "principal", "tenant"):
        assert (await registry.ainvoke("legitimate", {"count": 3, forged: "forged"}, scope=SCOPE)).status == "error"
    assert await registry.ainvoke("multiply", {"count": "2"}, scope=SCOPE) == 6
    assert seen == [("auth", 3, "verified-user"), ("approve", 3, "verified-user")]
    assert async_calls == [(3, "provider-correlation", "verified-user", "trusted-tenant")]
    with pytest.raises(TypeError):
        context.values["tenant"] = "changed"


async def test_timeout_reports_unknown_outcome_and_external_cancel_propagates():
    cancelled = asyncio.Event()

    async def delayed(count):
        try:
            await asyncio.sleep(5)
        finally:
            cancelled.set()

    timer = function_tool(delayed, args_schema=Counter, timeout_s=0.01)
    result = await timer.ainvoke({"count": 1}, scope=SCOPE)
    assert result.status == "error"
    assert "timed out" in result.content and "unknown" in result.content
    assert cancelled.is_set()
    cancelled.clear()

    no_timeout = function_tool(delayed, args_schema=Counter, timeout_s=None)
    task = asyncio.create_task(no_timeout.ainvoke({"count": 1}, scope=SCOPE))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled.is_set()

    started = threading.Event()
    release = threading.Event()
    completed = threading.Event()

    def sync_wait(count):
        started.set()
        release.wait(1)
        completed.set()

    sync = function_tool(sync_wait, args_schema=Counter, timeout_s=0.03)
    try:
        result = await sync.ainvoke({"count": 1}, scope=SCOPE)
        assert started.is_set() and not completed.is_set()
        assert result.status == "error" and "unknown" in result.content
    finally:
        release.set()
        assert await asyncio.to_thread(completed.wait, 1)


class ScriptedModel(ChatModelBase):
    def __init__(self, responses):
        self.responses = list(responses)

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        return self.responses.pop(0)


async def test_public_loop_registry_rejects_model_injection(tmp_path: Path):
    calls = []

    def add(count, *, _host_context):
        calls.append((count, _host_context.principal))
        return str(count + 4)

    registry = ToolRegistry([function_tool(
        add, args_schema=Counter, host_context=HostContext("authorized"), pass_context=True
    )])
    model = ScriptedModel([
        AIMessage(content="", tool_calls=[{"id": "a", "name": "add", "args": {"count": "5", "tenant": "evil"}}]),
        AIMessage(content="", tool_calls=[{"id": "b", "name": "missing", "args": {"count": 0}}]),
        AIMessage(content="", tool_calls=[{"id": "c", "name": "add", "args": {"count": "5"}}]),
        AIMessage(content="done"),
    ])
    store = SqliteAgentStore(tmp_path / "toolkit.db")
    await store.setup()
    loop = create_harness_loop(model=model, tools=registry, checkpointer=store, profile="guarded", max_steps=6)
    result = await loop.ainvoke({"messages": [HumanMessage(content="add")]}, {"configurable": {"thread_id": "toolkit"}})
    messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert messages[0].status == "error" and messages[1].status == "error"
    assert messages[2].content == "9"
    assert calls == [(5, "authorized")]


def test_adapter_invalid_configuration():
    with pytest.raises(ValueError):
        HostTool("bad", timeout_s=0)
    with pytest.raises(ValueError):
        HostTool("bad", timeout_s=float("inf"))
    with pytest.raises(TypeError):
        function_tool(lambda wrong: None, args_schema=Counter)
    with pytest.raises(ValueError):
        function_tool(lambda count: None, args_schema=Counter, authorize=lambda *args: True)
    with pytest.raises(TypeError):
        function_tool(lambda count, _tool_scope: None, args_schema=Counter, pass_scope=True)


async def test_function_approval_suspend_and_resume_through_public_loop(tmp_path: Path):
    from qianzhi_harness import request_approval

    executed = []
    trusted_context = HostContext("trusted-user")

    def approval(args, scope, host):
        # Application binds its approval policy to the exact requested action.
        binding = f"{host.principal}:add:{args['count']}"
        decision = request_approval({"call_id": scope.tool_call_id, "approval_key": binding})
        return decision.get("approved") is True and decision.get("approval_key") == binding

    async def add(count):
        executed.append(count)
        return count + 1

    registered = function_tool(add, args_schema=Counter, host_context=trusted_context, approve=approval)
    model = ScriptedModel([
        AIMessage(content="", tool_calls=[{"id": "approval-1", "name": "add", "args": {"count": 4}}]),
        AIMessage(content="done"),
    ])
    store = SqliteAgentStore(tmp_path / "approval.db")
    await store.setup()
    loop = create_harness_loop(model=model, tools=ToolRegistry([registered]), checkpointer=store, max_steps=6)
    cfg = {"configurable": {"thread_id": "approval"}}
    paused = await loop.ainvoke({"messages": [HumanMessage(content="add")]}, cfg)
    assert "__interrupt__" in paused and not executed
    resumed = await loop.ainvoke({"qianzhi_resume_decisions": {
        "approval-1": {"approved": True, "approval_key": "trusted-user:add:4",
                       "approval_token": paused["__interrupt__"][0].value["approval_token"]}
    }}, cfg)
    assert executed == [4] and resumed["messages"][-1].content == "done"
