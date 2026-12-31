"""Durable PostgreSQL ledger tests using dedicated disposable loopback DB."""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from pydantic import BaseModel
from test_postgres_approval import connect, event_loop_policy as event_loop_policy
from test_postgres_approval import schema as _schema_fixture

from qianzhi_harness import (
    AIMessage,
    ChatModelBase,
    HumanMessage,
    OperationConflict,
    OperationDenied,
    OperationKey,
    OperationReceipt,
    OperationRecoveryRequired,
    PostgresExecutionLedger,
    QianzhiAgentStore,
    ToolScope,
    bind_operation,
    create_harness_loop,
    durable_tool,
)

schema = _schema_fixture

KEY=OperationKey("host-tenant/principal", "operation-01")
NAME="write"
CFG={"configurable":{"thread_id":"ledger-crash"}}
SCOPE=ToolScope("provider-id")


class Args(BaseModel):
    amount: int


def ledger_for(schema_name, *, autocommit=True):
    @asynccontextmanager
    async def factory():
        async with await connect(schema_name,autocommit=autocommit) as conn:
            yield conn
    return PostgresExecutionLedger(factory)


def make_tool(ledger, execute, *, key=KEY, authorize=lambda *_: True):
    return durable_tool(name=NAME,revision="1",description="synthetic effect",args_schema=Args,
                        ledger=ledger,identify=lambda *_: key,authorize=authorize,execute=execute)


async def init_effects(schema_name):
    async with await connect(schema_name) as conn:
        await conn.execute(
            "CREATE TABLE effects(id bigserial PRIMARY KEY, scope text, op text, digest text, amount integer)"
        )


async def effect_count(schema_name):
    async with await connect(schema_name) as conn:
        row=await (await conn.execute("SELECT count(*) AS count FROM effects")).fetchone()
        return row["count"]


async def effect(schema_name, args, binding):
    async with await connect(schema_name) as conn:
        row=await (await conn.execute(
            "INSERT INTO effects(scope,op,digest,amount) VALUES(%s,%s,%s,%s) RETURNING id",
            (binding.key.scope,binding.key.operation_id,binding.request_sha256,args["amount"]),
        )).fetchone()
    return OperationReceipt(binding,str(row["id"]),"verified")


async def lookup(schema_name,binding):
    async with await connect(schema_name) as conn:
        rows=await (await conn.execute(
            "SELECT id,amount FROM effects WHERE scope=%s AND op=%s AND digest=%s",
            (binding.key.scope,binding.key.operation_id,binding.request_sha256),
        )).fetchall()
    return OperationReceipt(binding,str(rows[0]["id"]),"verified") if len(rows)==1 and rows[0]["amount"]==4 else None


async def test_pg_concurrent_setup_atomic_claim_conflict_and_revoke(schema):
    ledger1,ledger2=ledger_for(schema),ledger_for(schema)
    await asyncio.gather(ledger1.setup(),ledger2.setup(),ledger_for(schema).setup())
    await init_effects(schema)
    allowed=True

    async def execute(args,scope,binding):
        await asyncio.sleep(0.2)
        return await effect(schema,args,binding)

    t1=make_tool(ledger1,execute,authorize=lambda *_:allowed)
    t2=make_tool(ledger2,execute,authorize=lambda *_:allowed)
    results=await asyncio.gather(
        t1.ainvoke({"amount":4},scope=SCOPE),
        t2.ainvoke({"amount":4},scope=ToolScope("different-provider-id")),
        return_exceptions=True,
    )
    assert "verified" in results
    assert all(x=="verified" or isinstance(x,OperationRecoveryRequired) for x in results)
    assert await effect_count(schema)==1
    assert await t2.ainvoke({"amount":4},scope=SCOPE)=="verified"
    with pytest.raises(OperationConflict):
        await t2.ainvoke({"amount":5},scope=SCOPE)
    allowed=False
    with pytest.raises(OperationDenied):
        await t1.ainvoke({"amount":4},scope=SCOPE)
    assert await effect_count(schema)==1
    # The ledger scopes independent host identities; the host still owns
    # authorization to choose these scopes.
    other=make_tool(ledger2,execute,key=OperationKey("other-principal",KEY.operation_id))
    assert await other.ainvoke({"amount":4},scope=SCOPE)=="verified"
    assert await effect_count(schema)==2


async def test_pg_nonautocommit_and_conflicting_receipts_fail_closed(schema):
    ledger=ledger_for(schema)
    await ledger.setup()
    binding=bind_operation(KEY,tool=NAME,revision="1",arguments={"amount":4})
    with pytest.raises(OperationRecoveryRequired,match="autocommit"):
        await ledger_for(schema,autocommit=False).claim(binding)
    assert await ledger.claim(binding) is None
    wrong=bind_operation(KEY,tool=NAME,revision="1",arguments={"amount":9})
    with pytest.raises(OperationConflict):
        await ledger.record_receipt(binding,OperationReceipt(wrong,"bad","bad"))
    async def missing(_):
        return None
    assert not await ledger.reconcile(binding,lookup_receipt=missing)
    with pytest.raises(OperationRecoveryRequired):
        await ledger.claim(binding)
    receipt=OperationReceipt(binding,"r1","verified")
    await ledger.record_receipt(binding,receipt)
    assert await ledger.claim(binding)==receipt
    with pytest.raises(OperationConflict):
        await ledger.record_receipt(binding,OperationReceipt(binding,"other","different"))


async def test_pg_tuple_connection_rejected_before_any_claim(schema):
    import psycopg
    from psycopg import sql
    from test_postgres_approval import DSN

    good=ledger_for(schema)
    await good.setup()
    @asynccontextmanager
    async def bad_factory():
        async with await psycopg.AsyncConnection.connect(DSN,autocommit=True) as conn:
            await conn.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
            yield conn
    binding=bind_operation(KEY,tool=NAME,revision="1",arguments={"amount":4})
    with pytest.raises(OperationRecoveryRequired,match="dict_row"):
        await PostgresExecutionLedger(bad_factory).claim(binding)
    assert await good.claim(binding) is None


async def test_pg_cancellation_leaves_unknown_no_replay(schema):
    ledger=ledger_for(schema)
    await ledger.setup()
    await init_effects(schema)
    completed=asyncio.Event()

    async def execute(args, scope, binding):
        await effect(schema,args,binding)
        completed.set()
        await asyncio.sleep(30)
        raise AssertionError

    tool=make_tool(ledger,execute)
    task=asyncio.create_task(tool.ainvoke({"amount":4},scope=SCOPE))
    await asyncio.wait_for(completed.wait(),4)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(OperationRecoveryRequired):
        await tool.ainvoke({"amount":4},scope=SCOPE)
    assert await effect_count(schema)==1
    binding=bind_operation(KEY,tool=NAME,revision="1",arguments={"amount":4})
    assert await ledger.reconcile(binding,lookup_receipt=lambda b:lookup(schema,b))
    assert await tool.ainvoke({"amount":4},scope=SCOPE)=="verified"
    assert await effect_count(schema)==1


class Model(ChatModelBase):
    def __init__(self,first):
        self.first=first

    def bind_tools(self,tools):
        return self

    async def ainvoke(self,messages):
        if self.first:
            self.first=False
            return AIMessage(content="",tool_calls=[{"id":"synthetic-1","name":NAME,"args":{"amount":4}}])
        return AIMessage(content="done")


async def test_pg_ignored_receipt_update_keeps_unknown(schema):
    ledger=ledger_for(schema)
    await ledger.setup()
    await init_effects(schema)
    async with await connect(schema) as conn:
        await conn.execute("CREATE FUNCTION ignore_receipt() RETURNS trigger LANGUAGE plpgsql "
                           "AS $$ BEGIN RETURN NULL; END $$")
        await conn.execute("CREATE TRIGGER ignore_receipt BEFORE UPDATE ON qz_operation_ledger "
                           "FOR EACH ROW EXECUTE FUNCTION ignore_receipt()")

    async def execute(args,scope,binding):
        return await effect(schema,args,binding)

    tool=make_tool(ledger,execute)
    with pytest.raises(OperationRecoveryRequired,match="not persisted"):
        await tool.ainvoke({"amount":4},scope=SCOPE)
    with pytest.raises(OperationRecoveryRequired):
        await tool.ainvoke({"amount":4},scope=SCOPE)
    assert await effect_count(schema)==1


async def _crash_worker(schema_name,mode):
    ledger=ledger_for(schema_name)

    async def execute(args,scope,binding):
        receipt=await effect(schema_name,args,binding)
        if mode=="start":
            os._exit(86)  # external database committed but SDK saw no response
        return receipt

    if mode=="reconcile":
        binding=bind_operation(KEY,tool=NAME,revision="1",arguments={"amount":4})
        assert await ledger.reconcile(binding,lookup_receipt=lambda b:lookup(schema_name,b))

    async with await connect(schema_name) as conn:
        store=QianzhiAgentStore(conn)
        tool=make_tool(ledger,execute)
        run=create_harness_loop(model=Model(mode=="start"),tools=[tool],checkpointer=store,max_steps=4)
        try:
            result=await run.ainvoke({"messages":[HumanMessage(content="synthetic")]} if mode=="start" else None,CFG)
        except OperationRecoveryRequired:
            if mode!="blocked":
                raise
            return 72
        assert mode=="reconcile" and result["messages"][-1].content=="done"
        return 0


async def test_pg_real_cross_process_commit_then_crash_reconciliation(schema):
    ledger=ledger_for(schema)
    await ledger.setup()
    await init_effects(schema)
    async with await connect(schema) as conn:
        await QianzhiAgentStore(conn).setup()

    async def worker(mode):
        # Windows psycopg needs a SelectorEventLoop, which cannot create async
        # subprocesses. Use a real child process and thread-backed nonblocking wait.
        if os.name == "nt":
            p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), schema, mode])
            try:
                return await asyncio.to_thread(p.wait, 20)
            finally:
                if p.poll() is None:
                    p.kill()
                    await asyncio.to_thread(p.wait, 5)
        p=await asyncio.create_subprocess_exec(sys.executable,str(Path(__file__).resolve()),schema,mode)
        try:
            return await asyncio.wait_for(p.wait(),20)
        finally:
            if p.returncode is None:
                p.kill()
                await asyncio.wait_for(p.wait(),5)

    assert await worker("start")==86
    assert await effect_count(schema)==1
    assert await worker("blocked")==72
    assert await effect_count(schema)==1
    assert await worker("reconcile")==0
    assert await effect_count(schema)==1


if __name__=="__main__":
    if os.name == "nt":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    sys.exit(asyncio.run(_crash_worker(sys.argv[1],sys.argv[2])))
