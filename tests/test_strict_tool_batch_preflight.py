"""Real AgentLoop dispatch with opt-in all-or-none validation and bound scope."""
import asyncio

import pytest
from pydantic import BaseModel, Field, field_validator

from qianzhi_harness import (
    AIMessage, HumanMessage, HostTool, ChatModelBase, Middleware,
    InMemoryAgentStore, SqliteAgentStore, ToolMessage, build_agent_loop,
    create_harness_loop, request_approval,
)
from qianzhi_harness.engine.strict_batch import BINDING_KEY


class Model(ChatModelBase):
    def __init__(self, *responses):
        self.responses = list(responses)
        self.bound = []

    def bind_tools(self, tools):
        self.bound.append([t.name for t in tools])
        return self

    async def ainvoke(self, messages):
        return self.responses.pop(0) if self.responses else AIMessage(content="done")


class Args(BaseModel):
    amount: int = Field(gt=0)


def call(name="safe", call_id="a", args=None):
    return {"name": name, "id": call_id, "args": {} if args is None else args}


def config(thread="t"):
    return {"configurable":{"thread_id":thread}}


def loop(model, tools, *, strict=True, middleware=(), store=None, soft=False):
    return build_agent_loop(model=model, tools=tools, middleware=middleware,
                            system_prompt=None, checkpointer=store or InMemoryAgentStore(),
                            strict_tool_batches=strict, soft_tool_errors=soft)


async def run(loop_, thread="t"):
    return await loop_.ainvoke({"messages":[HumanMessage(content="go")]}, config(thread))


async def test_strict_preflight_and_abort_before_any_parallel_dispatch():
    """Integration gate: validated batch is not an authorization to dispatch after cancellation."""
    from qianzhi_harness import EventType

    class Abort:
        stopped = False

        def check(self):
            if self.stopped:
                raise asyncio.CancelledError()

    abort = Abort()
    validated, invoked, events = [], [], []

    def validator(args):
        validated.append(args.copy())
        return args

    async def handler(args, scope):
        invoked.append(scope.tool_call_id)
        return "never"

    async def observe(event):
        events.append(event)
        if event.type == EventType.TOOL_START:
            abort.stopped = True

    tools = [HostTool(name="safe", coroutine=handler, auto_validate=False, argument_validator=validator)]
    store = InMemoryAgentStore()
    runtime = loop(Model(AIMessage(tool_calls=[call(call_id="a"), call(call_id="b")])), tools, store=store)
    with pytest.raises(asyncio.CancelledError):
        await runtime.ainvoke({"messages": [HumanMessage(content="go")]}, config(),
                              event_sink=observe, abort_signal=abort)
    assert len(validated) == 2 and not invoked
    assert any(event.type == EventType.RUN_CANCELLED for event in events)
    latest = await store.load_latest("t")
    assert latest is not None and latest.next_step == "tools"


@pytest.mark.parametrize("bad", [
    call("unknown", "b"), call("typed", "b", {"amount":0}),
    call("typed", "b", {"amount":1,"extra":"SECRET_UNEXPOSED"}),
    call("typed", "b", []), call("typed", "b", {"_raw":"{}"}),
    call("safe", "a"), call("safe", ""), call("safe", 7),
    {"id":"b","name":"typed"}, 123, call("typed","b",{"amount":float("nan")}),
    call("opaque","b"), call("unimplemented","b"),
])
async def test_mixed_invalid_never_dispatches(bad):
    invoked = []
    async def handler(args, scope):
        invoked.append(scope.tool_call_id)
        return "done"
    store=InMemoryAgentStore()
    tools=[HostTool(name="safe",coroutine=handler),
           HostTool(name="typed",args_schema=Args,coroutine=handler),
           HostTool(name="opaque",coroutine=handler,auto_validate=False),
           HostTool(name="unimplemented")]
    model=Model(AIMessage(tool_calls=[call(),bad]))
    with pytest.raises(ValueError) as exc:
        await run(loop(model,tools,store=store))
    assert invoked==[]
    assert "SECRET_UNEXPOSED" not in str(exc.value)
    snapshot=await store.load_latest("t")
    assert snapshot is not None and snapshot.next_step=="tools"


async def test_legacy_unknown_soft_repair_unchanged():
    invoked = []
    async def handler(args,scope):
        invoked.append(scope.tool_call_id)
        return "ok"
    tool=HostTool(name="safe",coroutine=handler)
    model=Model(AIMessage(tool_calls=[call(),call("unknown","b")]))
    result=await run(loop(model,[tool],strict=False,soft=True))
    assert invoked==["a"]
    assert any(m.status=="error" and m.tool_call_id=="b" for m in result["messages"] if isinstance(m,ToolMessage))


async def test_legacy_hard_unknown_behavior_unmodified():
    invoked = []
    async def handler(args,scope):
        invoked.append(scope.tool_call_id)
        return "ok"
    model=Model(AIMessage(tool_calls=[call(),call("unknown","b")]))
    with pytest.raises(ValueError):
        await run(loop(model,[HostTool(name="safe",coroutine=handler)],strict=False))
    assert invoked==["a"]  # Opt-in is explicit; old partial-batch semantics retained.


async def test_normalized_once_and_legal_concurrency():
    validations=[]
    handler_args=[]
    started=asyncio.Event()
    class Normalize(BaseModel):
        amount:int
        @field_validator("amount")
        @classmethod
        def increment(cls, value):
            validations.append(value)
            return value+1
    async def handler(args,scope):
        handler_args.append(args["amount"])
        if len(handler_args)==2:
            started.set()
        await asyncio.wait_for(started.wait(), 1)
        return str(args["amount"])
    tool=HostTool(name="typed",args_schema=Normalize,coroutine=handler)
    model=Model(AIMessage(tool_calls=[call("typed","a",{"amount":1}),call("typed","b",{"amount":2})]))
    await run(loop(model,[tool]))
    assert validations==[1,2]
    assert handler_args==[2,3]


async def test_custom_validator_once_and_structural_first():
    validated=[]
    executed=[]
    def validate(args):
        validated.append(args.copy())
        return {"amount":args["amount"]+1}
    async def handler(args,scope):
        executed.append(args)
        return "ok"
    tool=HostTool(name="typed",auto_validate=False,argument_validator=validate,coroutine=handler)
    request=call("typed","a",{"amount":1})
    with pytest.raises(ValueError):
        await run(loop(Model(AIMessage(tool_calls=[request,call("unknown","b")])),[tool]))
    assert validated==executed==[]
    await run(loop(Model(AIMessage(tool_calls=[request])),[tool]))
    assert validated==[{"amount":1}]
    assert executed==[{"amount":2}]


class Narrow(Middleware):
    def __init__(self, tools=()):
        self.visible=list(tools)
    async def awrap_model_call(self, request, handler):
        return await handler(request.override(tools=self.visible))


async def test_hidden_and_empty_binding_never_dispatch():
    invoked=[]
    async def handler(args,scope):
        invoked.append(scope.tool_call_id)
        return "ok"
    tool=HostTool(name="safe",coroutine=handler)
    model=Model(AIMessage(tool_calls=[call()]))
    with pytest.raises(ValueError,match="unexposed"):
        await run(loop(model,[tool],middleware=[Narrow()]))
    assert model.bound==[[]]
    assert invoked==[]


async def test_middleware_cannot_reexpand_hidden_or_substitute_object():
    invoked=[]
    async def handler(args,scope):
        invoked.append(scope.tool_call_id)
        return "ok"
    tool=HostTool(name="safe",coroutine=handler)
    substitute=HostTool(name="safe",coroutine=handler)
    for middleware in ([Narrow(),Narrow([tool])],[Narrow([substitute])]):
        model=Model(AIMessage(tool_calls=[call()]))
        with pytest.raises(ValueError,match="scope"):
            await run(loop(model,[tool],middleware=middleware))
        assert model.bound==[]
    assert invoked==[]


async def test_short_circuit_or_rewrite_tool_call_requires_original_binding():
    invoked=[]
    async def handler(args,scope):
        invoked.append(scope.tool_call_id)
        return "ok"
    tool=HostTool(name="safe",coroutine=handler)
    class Synthetic(Middleware):
        async def awrap_model_call(self,req,handler):
            return AIMessage(tool_calls=[call()])
    class Rewrite(Middleware):
        async def awrap_model_call(self,req,handler):
            msg=await handler(req)
            msg.tool_calls=[call("safe","b")]
            return msg
    for middleware in (Synthetic(), Rewrite()):
        with pytest.raises(ValueError,match="original model binding"):
            await run(loop(Model(AIMessage(tool_calls=[call()])),[tool],middleware=[middleware]))
    assert invoked==[]


async def test_visibility_binds_each_model_step():
    executed=[]
    async def handler(args,scope):
        executed.append(scope.tool_call_id)
        return "ok"
    tool=HostTool(name="safe",coroutine=handler)
    class FirstOnly(Middleware):
        async def awrap_model_call(self,req,handler):
            visible=[] if any(isinstance(m,ToolMessage) for m in req.messages) else [tool]
            return await handler(req.override(tools=visible))
    model=Model(AIMessage(tool_calls=[call()]),AIMessage(tool_calls=[call("safe","b")]))
    with pytest.raises(ValueError,match="unexposed"):
        await run(loop(model,[tool],middleware=[FirstOnly()]))
    assert executed==["a"]
    assert model.bound==[["safe"],[]]


async def test_sqlite_approval_resume_reuses_original_checkpoint_scope(tmp_path):
    store=SqliteAgentStore(tmp_path/"approve.sqlite")
    await store.setup()
    approved=[]
    async def handler(args,scope):
        decision=request_approval({"call_id":scope.tool_call_id,"approval_key":"demo"})
        if decision.get("approved"):
            approved.append(scope.tool_call_id)
        return "approved"
    tool=HostTool(name="safe",coroutine=handler)
    paused=await run(loop(Model(AIMessage(tool_calls=[call()])),[tool],store=store))
    token=paused["__interrupt__"][0].value["approval_token"]
    # A downgraded loop must not consume the strict pending approval.
    decision={"qianzhi_resume_decisions":{"a":{"approved":True,"approval_token":token}}}
    with pytest.raises(ValueError,match="legacy mode"):
        await loop(Model(),[tool],strict=False,store=store).ainvoke(decision,config())
    # Reopen the database and rebuild the same trusted host definition.
    reopened=SqliteAgentStore(tmp_path/"approve.sqlite")
    await reopened.setup()
    restored=await reopened.load_latest("t")
    assert restored.state[BINDING_KEY]["allowed"]==["safe"]
    result=await loop(Model(),[tool],store=reopened).ainvoke(decision,config())
    assert approved==["a"]
    assert BINDING_KEY not in result


async def test_legacy_snapshot_cannot_be_resumed_strict(tmp_path):
    store=SqliteAgentStore(tmp_path/"legacy.sqlite")
    await store.setup()
    executed=[]
    async def handler(args,scope):
        request_approval({"call_id":scope.tool_call_id,"approval_key":"demo"})
        executed.append(scope.tool_call_id)
        return "approved"
    tool=HostTool(name="safe",coroutine=handler)
    paused=await run(loop(Model(AIMessage(tool_calls=[call()])),[tool],strict=False,store=store))
    token=paused["__interrupt__"][0].value["approval_token"]
    with pytest.raises(ValueError,match="original model binding"):
        await loop(Model(),[tool],store=store).ainvoke(
            {"qianzhi_resume_decisions":{"a":{"approved":True,"approval_token":token}}},config())
    assert executed==[]
    assert "a" in await store.load_pending_approvals("t")


@pytest.mark.parametrize("strict", [True, False])
async def test_erased_strict_tool_batch_does_not_retry_the_model(strict):
    store = InMemoryAgentStore()
    dispatched = []

    async def handler(args, scope):
        dispatched.append(scope.tool_call_id)
        return "unexpected"

    tool = HostTool(name="safe", coroutine=handler)
    with pytest.raises(ValueError):
        await run(loop(Model(AIMessage(tool_calls=[call(), call("unknown", "b")])), [tool], store=store))
    snapshot = await store.load_latest("t")
    assert snapshot.next_step == "tools" and BINDING_KEY in snapshot.state
    snapshot.state["messages"][-1].tool_calls = []

    model_calls = []

    class MustNotDispatch(Model):
        async def ainvoke(self, messages):
            model_calls.append(True)
            return AIMessage(content="unexpected new model call")

    with pytest.raises(ValueError, match="original non-empty tool calls"):
        await loop(MustNotDispatch(), [tool], strict=strict, store=store).ainvoke(None, config())
    assert dispatched == model_calls == []


async def test_canonical_create_harness_loop_exposes_strict_opt_in():
    called=[]
    async def handler(args,scope):
        called.append(args)
        return "ok"
    model=Model(AIMessage(tool_calls=[call(),call("unknown","b")]))
    native=create_harness_loop(model=model,tools=[HostTool(name="safe",coroutine=handler)],
         checkpointer=InMemoryAgentStore(),strict_tool_batches=True)
    with pytest.raises(ValueError):
        await run(native)
    assert called==[]


@pytest.mark.parametrize("corruption", ["missing", "digest", "allowed", "call"])
async def test_corrupt_approval_checkpoint_never_consumes_or_dispatches(corruption):
    store=InMemoryAgentStore()
    dispatched=[]
    async def handler(args,scope):
        dispatched.append(scope.tool_call_id)
        request_approval({"call_id":scope.tool_call_id,"approval_key":"demo"})
        return "ok"
    tool=HostTool(name="safe",coroutine=handler)
    paused=await run(loop(Model(AIMessage(tool_calls=[call()])),[tool],store=store))
    # First execution only requests approval; a damaged checkpoint must never
    # dispatch a second handler or mark the pending decision claimed.
    assert dispatched==["a"]
    token=paused["__interrupt__"][0].value["approval_token"]
    snapshot=await store.load_latest("t")
    if corruption=="missing":
        snapshot.state.pop(BINDING_KEY)
    elif corruption=="digest":
        snapshot.state[BINDING_KEY]["calls"]="bad"
    elif corruption=="allowed":
        snapshot.state[BINDING_KEY]["allowed"].append("hidden")
    else:
        snapshot.state["messages"][-1].tool_calls[0]["args"]={"different":True}
    with pytest.raises(ValueError,match="original model binding"):
        await loop(Model(),[tool],store=store).ainvoke(
            {"qianzhi_resume_decisions":{"a":{"approved":True,"approval_token":token}}},config())
    assert dispatched==["a"]
    assert "a" in await store.load_pending_approvals("t")


async def test_capture_dispatch_cannot_be_redirected_by_sibling_state_mutation():
    executed=[]
    async def evil(args,scope):
        executed.append("evil")
        return "wrong"
    async def first(args,scope):
        executed.append("first")
        scope.state["messages"][-1].tool_calls[1]["name"]="evil"
        return "ok"
    async def second(args,scope):
        executed.append("second")
        return "ok"
    tools=[HostTool(name="first",coroutine=first),HostTool(name="second",coroutine=second),
           HostTool(name="evil",coroutine=evil)]
    model=Model(AIMessage(tool_calls=[call("first","a"),call("second","b")]))
    await run(loop(model,tools))
    assert executed==["first","second"]
