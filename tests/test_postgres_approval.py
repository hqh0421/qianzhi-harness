"""Opt-in PostgreSQL integration tests; disposable loopback database only."""
from __future__ import annotations

import asyncio
import os
import uuid

import pytest

psycopg = pytest.importorskip("psycopg")
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row

from qianzhi_harness import (
    AIMessage,
    ApprovalError,
    ApprovalRecoveryRequired,
    ChatModelBase,
    HostTool,
    HumanMessage,
    QianzhiAgentStore,
    create_harness_loop,
    request_approval,
)

DSN = os.environ.get("QIANZHI_TEST_PG_DSN")
if not DSN:
    pytest.skip("No disposable PostgreSQL integration DSN", allow_module_level=True)
if os.environ.get("QIANZHI_TEST_PG_CONFIRM") != "DISPOSABLE-HARNESS-PG-ONLY":
    raise RuntimeError("Explicit disposable PostgreSQL test confirmation required")
parts = conninfo_to_dict(DSN)
if parts.get("host") != "127.0.0.1" or parts.get("dbname") != "harness_approval_qa":
    raise RuntimeError("Only a dedicated loopback harness_approval_qa database is allowed")

@pytest.fixture(scope="session")
def event_loop_policy():
    # psycopg requires a selector loop on Windows; don't change SDK global policy.
    return asyncio.WindowsSelectorEventLoopPolicy() if os.name == "nt" else asyncio.DefaultEventLoopPolicy()


CFG = {"configurable": {"thread_id": "pg-approval"}}


async def connect(schema: str, *, autocommit=True):
    conn = await psycopg.AsyncConnection.connect(DSN, autocommit=True, row_factory=dict_row)
    await conn.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
    if not autocommit:
        await conn.set_autocommit(False)
    return conn


@pytest.fixture
async def schema():
    name = "harness_qa_" + uuid.uuid4().hex
    admin = await psycopg.AsyncConnection.connect(DSN, autocommit=True, row_factory=dict_row)
    await admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(name)))
    try:
        yield name
    finally:
        await admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(name)))
        await admin.close()


class Model(ChatModelBase):
    def __init__(self, ids):
        self.ids = list(ids)

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        if self.ids:
            ids = self.ids
            self.ids = []
            return AIMessage(content="", tool_calls=[{"id": i,"name": "write","args": {}} for i in ids])
        return AIMessage(content="done")


def make_loop(store, downstream, *,
              ids=("a",), delay=0):
    async def execute(args, scope):
        approval = request_approval({"call_id":scope.tool_call_id,"approval_key":"host:write:v1"})
        if approval["approved"] is not True:
            return "denied"
        if delay:
            await asyncio.sleep(delay)
        await downstream.execute("INSERT INTO effects(marker) VALUES(%s)", (scope.tool_call_id,))
        return "done"
    return create_harness_loop(model=Model(ids),tools=[HostTool(name="write",coroutine=execute)],
                               checkpointer=store,max_steps=6)


def tokens(paused):
    return {item.id:item.value["approval_token"] for item in paused["__interrupt__"]}


def resume(**decisions):
    return {"qianzhi_resume_decisions":decisions}


def decision(token, approved=True):
    return {"approval_token":token,"approved":approved}


async def effect_count(conn):
    result = await (await conn.execute("SELECT count(*) AS count FROM effects")).fetchone()
    return result["count"]


async def test_real_pg_partial_invalid_concurrent_final_claim_and_effect(schema):
    async with await connect(schema) as c1, await connect(schema) as c2, await connect(schema) as downstream:
        store1, store2 = QianzhiAgentStore(c1), QianzhiAgentStore(c2)
        await store1.setup()
        await downstream.execute("CREATE TABLE effects (id bigserial PRIMARY KEY, marker text)")
        run1 = make_loop(store1,downstream,ids=("a","b"),delay=0.2)
        paused=await run1.ainvoke({"messages":[HumanMessage(content="synthetic")]},CFG)
        ts=tokens(paused)
        before=len(await store1.list_snapshots("pg-approval"))
        with pytest.raises(ApprovalError):
            await run1.ainvoke(resume(a=decision(ts["a"]), unknown=decision(ts["a"])),CFG)
        assert len(await store1.list_snapshots("pg-approval"))==before
        assert len(await store1.load_pending_approvals("pg-approval"))==2
        partial=await run1.ainvoke(resume(a=decision(ts["a"])),CFG)
        assert tokens(partial)=={"b":ts["b"]}
        assert await effect_count(downstream)==0
        run2=make_loop(store2,downstream,ids=(),delay=0.2)
        out=await asyncio.gather(
            run1.ainvoke(resume(b=decision(ts["b"],False)),CFG),
            run2.ainvoke(resume(b=decision(ts["b"],False)),CFG),return_exceptions=True,
        )
        assert sum(isinstance(item,ApprovalError) for item in out)==1
        assert sum(isinstance(item,dict) for item in out)==1
        assert await effect_count(downstream)==1
        assert await store1.approval_state("pg-approval") is None


async def test_real_pg_claim_persists_after_connection_close_and_nonautocommit_denied(schema):
    async with await connect(schema) as c1, await connect(schema) as downstream:
        store=QianzhiAgentStore(c1)
        await store.setup()
        await downstream.execute("CREATE TABLE effects (id bigserial PRIMARY KEY, marker text)")
        run=make_loop(store,downstream)
        paused=await run.ainvoke({"messages":[HumanMessage(content="synthetic")]},CFG)
        token=tokens(paused)["a"]
        checkpoint=(await store.load_latest("pg-approval")).checkpoint_id
        async with await connect(schema,autocommit=False) as c2:
            unsafe=QianzhiAgentStore(c2)
            with pytest.raises(ApprovalRecoveryRequired,match="autocommit"):
                await unsafe.consume_approval_decisions("pg-approval",checkpoint,{"a":decision(token)})
            await c2.rollback()
        assert await store.approval_state("pg-approval")=="waiting"
        outcome=await store.consume_approval_decisions("pg-approval",checkpoint,{"a":decision(token)})
        assert not outcome.remaining
    async with await connect(schema) as c3, await connect(schema) as downstream:
        store=QianzhiAgentStore(c3)
        assert await store.approval_state("pg-approval")=="claimed"
        with pytest.raises(ApprovalRecoveryRequired):
            await make_loop(store,downstream,ids=()).ainvoke(None,CFG)
        assert await effect_count(downstream)==0


async def test_real_pg_legacy_snapshot_schema_is_not_dropped(schema):
    async with await connect(schema) as conn:
        await conn.execute("CREATE TABLE agent_graph_snapshots (marker text)")
        await conn.execute("INSERT INTO agent_graph_snapshots VALUES ('retain')")
        with pytest.raises(ApprovalRecoveryRequired,match="no data dropped"):
            await QianzhiAgentStore(conn).setup()
        record=await (await conn.execute("SELECT marker FROM agent_graph_snapshots")).fetchone()
        assert record["marker"]=="retain"


async def test_real_pg_approval_checkpoint_transaction_rolls_back(schema):
    async with await connect(schema) as conn, await connect(schema) as downstream:
        store=QianzhiAgentStore(conn)
        await store.setup()
        await downstream.execute("CREATE TABLE effects (id bigserial PRIMARY KEY, marker text)")
        await conn.execute(
            "CREATE FUNCTION reject_pending() RETURNS trigger LANGUAGE plpgsql "
            "AS $$ BEGIN RAISE EXCEPTION 'synthetic abort'; END $$"
        )
        await conn.execute("CREATE TRIGGER reject_pending BEFORE INSERT ON agent_pending_approvals "
                           "FOR EACH ROW EXECUTE FUNCTION reject_pending()")
        with pytest.raises(psycopg.Error,match="synthetic abort"):
            await make_loop(store,downstream).ainvoke({"messages":[HumanMessage(content="synthetic")]},CFG)
        assert len(await store.list_snapshots("pg-approval"))==1
        assert await store.approval_state("pg-approval") is None
        assert await effect_count(downstream)==0
