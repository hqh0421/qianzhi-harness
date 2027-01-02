"""Real loopback A2A 1.0 SDK integration; runs only with the optional extra."""

from __future__ import annotations

import asyncio
import socket
import sqlite3
import uuid
from contextlib import asynccontextmanager

import httpx
import pytest

pytest.importorskip("a2a")
uvicorn = pytest.importorskip("uvicorn")

from a2a.client import ClientConfig, ClientFactory
from a2a.client.card_resolver import A2ACardResolver
from a2a.helpers import new_text_message, new_url_message
from a2a.types import a2a_pb2 as proto
from a2a.utils.errors import InvalidParamsError, TaskNotFoundError
from starlette.applications import Starlette
from starlette.responses import JSONResponse, RedirectResponse
from starlette.routing import Route

from qianzhi_harness import AIMessage, ChatModelBase, run_react
from qianzhi_harness.a2a import (
    A2AClient,
    A2ADurableTaskStore,
    A2AError,
    A2AOutcomeUnknown,
    A2APeer,
    create_local_a2a_app,
)

TOKEN_A = "local-test-a-000000000"
TOKEN_B = "local-test-b-000000000"


class SyntheticModel(ChatModelBase):
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        return AIMessage(content=f"synthetic:{messages[-1].content}")


@asynccontextmanager
async def server(factory):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    endpoint = f"http://127.0.0.1:{port}/a2a"
    app = factory(endpoint)
    instance = uvicorn.Server(uvicorn.Config(
        app, host="127.0.0.1", port=port, proxy_headers=False, log_level="critical",
        access_log=False, lifespan="off",
    ))
    task = asyncio.create_task(instance.serve(sockets=[sock]))
    try:
        async with asyncio.timeout(5):
            while not instance.started:
                if task.done():
                    await task
                    raise RuntimeError("local server exited")
                await asyncio.sleep(0.01)
        yield endpoint
    finally:
        instance.should_exit = True
        await asyncio.wait_for(task, timeout=8)
        sock.close()


def peer(endpoint, token=TOKEN_A, **kwargs):
    return A2APeer(
        endpoint, "local-agent", "test-1", "text", token,
        allow_loopback_http=True, **kwargs,
    )


async def test_actual_sdk_loopback_harness_task_and_artifact_and_cross_principal():
    calls = []
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def runner(principal, text):
        calls.append((principal, text))
        if text == "long":
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        result = await run_react(
            model=SyntheticModel(), prompt=text, thread_id=str(uuid.uuid4()), max_steps=3
        )
        return result["messages"][-1].content

    def factory(endpoint):
        return create_local_a2a_app(
            endpoint=endpoint, name="local-agent", version="test-1", skill_id="text", runner=runner,
            bearer_principals={TOKEN_A: "alice", TOKEN_B: "bob"},
        )

    async with server(factory) as endpoint:
        async with A2AClient(peer(endpoint)) as client:
            reply = await client.send_text("hello")
            assert isinstance(reply, proto.Task)
            assert reply.status.state == proto.TaskState.TASK_STATE_COMPLETED
            assert reply.artifacts[0].parts[0].text == "synthetic:hello"
            query = await client.get_task(reply.id)
            assert query.id == reply.id and query.artifacts[0].parts[0].text == "synthetic:hello"
            with pytest.raises(A2AError, match="not owned"):
                await client.get_task("made-up-task")

            long = await client.send_text("long", return_immediately=True)
            assert isinstance(long, proto.Task)
            await asyncio.wait_for(started.wait(), 2)
            assert (await client.get_task(long.id)).status.state == proto.TaskState.TASK_STATE_WORKING

            # Independent official SDK client authenticated as another principal.
            # It bypasses our client's session-ID checks to exercise the SERVER.
            async with httpx.AsyncClient(headers={"Authorization": f"Bearer {TOKEN_B}"}, trust_env=False) as raw:
                card = await A2ACardResolver(raw, endpoint.rsplit("/", 1)[0]).get_agent_card()
                sdk = ClientFactory(ClientConfig(httpx_client=raw, streaming=False)).create(card)
                async with sdk:
                    with pytest.raises(TaskNotFoundError):
                        await sdk.get_task(proto.GetTaskRequest(id=reply.id))
                    with pytest.raises(TaskNotFoundError):
                        await sdk.cancel_task(proto.CancelTaskRequest(id=long.id))
                    with pytest.raises(InvalidParamsError):
                        await sdk.get_task(proto.GetTaskRequest(id=reply.id, tenant="alice"))
                    cross = proto.SendMessageRequest(message=new_text_message(
                        "replay", task_id=long.id, role=proto.Role.ROLE_USER
                    ))
                    with pytest.raises(TaskNotFoundError):
                        async for _ in sdk.send_message(cross):
                            pass
                    # URL attachment is not dereferenced and cannot reach runner.
                    bad = proto.SendMessageRequest(message=new_url_message(
                        "https://example.invalid/no-deref", role=proto.Role.ROLE_USER
                    ))
                    async for response in sdk.send_message(bad):
                        assert response.task.status.state == proto.TaskState.TASK_STATE_REJECTED
                        break
            assert (await client.get_task(long.id)).status.state == proto.TaskState.TASK_STATE_WORKING
            terminal = await client.cancel_task(long.id)
            assert terminal.status.state == proto.TaskState.TASK_STATE_CANCELED
            await asyncio.wait_for(cancelled.wait(), 2)
            assert (await client.get_task(long.id)).status.state == proto.TaskState.TASK_STATE_CANCELED

        async with A2AClient(peer(endpoint, TOKEN_B)) as other:
            reply_b = await other.send_text("bob")
            assert reply_b.artifacts[0].parts[0].text == "synthetic:bob"
        async with httpx.AsyncClient(trust_env=False) as raw:
            response = await raw.post(endpoint, json={})
            assert response.status_code == 401
            response = await raw.post(endpoint, json={}, headers={"Authorization": "Bearer unmatched-test-token-123"})
            assert response.status_code == 401
            response = await raw.post(endpoint, json={}, headers={"Authorization": f"Bearer {TOKEN_A}", "Host": "other.invalid"})
            assert response.status_code == 403
    assert calls == [("alice", "hello"), ("alice", "long"), ("bob", "bob")]


async def test_no_leak_of_credential_on_bad_card_and_redirect(monkeypatch):
    # Even deliberately poisoned environment proxy cannot be used.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")
    seen = []

    def factory(endpoint):
        async def card(request):
            seen.append(("card", request.headers.get("authorization")))
            return JSONResponse({
                "name": "local-agent", "version": "test-1", "description": "test",
                "supportedInterfaces": [{"url": endpoint + "-other", "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}],
                "capabilities": {},
                "skills": [{"id": "text", "name": "text", "description": "test", "tags": ["text"]}],
                "defaultInputModes": ["text/plain"], "defaultOutputModes": ["text/plain"],
            })

        async def rpc(request):
            seen.append(("rpc", request.headers.get("authorization")))
            return JSONResponse({})

        return Starlette(routes=[
            Route("/.well-known/agent-card.json", card),
            Route("/a2a", rpc, methods=["POST"]),
            Route("/a2a-other", rpc, methods=["POST"]),
        ])

    async with server(factory) as endpoint:
        with pytest.raises(A2AError, match="discovery"):
            async with A2AClient(peer(endpoint)):
                pytest.fail("bad card accepted")
    assert seen == [("card", None)]

    def redirect_factory(endpoint):
        async def card(request):
            seen.append(("redirect", request.headers.get("authorization")))
            return RedirectResponse(endpoint.replace("/a2a", "/elsewhere"))

        async def elsewhere(request):
            seen.append(("elsewhere", request.headers.get("authorization")))
            return JSONResponse({})

        return Starlette(routes=[Route("/.well-known/agent-card.json", card), Route("/elsewhere", elsewhere)])

    async with server(redirect_factory) as endpoint:
        with pytest.raises(A2AError, match="discovery"):
            async with A2AClient(peer(endpoint)):
                pytest.fail("redirect followed")
    assert seen == [("card", None), ("redirect", None)]


async def test_timeout_never_replays_send():
    submitted = 0
    started = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()

    async def runner(principal, text):
        nonlocal submitted
        submitted += 1
        started.set()
        await release.wait()
        finished.set()
        return "late"

    def factory(endpoint):
        return create_local_a2a_app(
            endpoint=endpoint, name="local-agent", version="test-1", skill_id="text", runner=runner,
            bearer_principals={TOKEN_A: "alice"},
        )

    # Discovery and send use the same configured timeout. Allow discovery time
    # on a loaded CI/desktop instead of requiring a 50 ms Windows round-trip;
    # hold the runner until the send really times out, so no timing guess can
    # turn this into a completed request or a discovery-only failure.
    async with server(factory) as endpoint, A2AClient(peer(endpoint, timeout_s=1.0)) as client:
        pending = asyncio.create_task(client.send_text("delayed"))
        try:
            await asyncio.wait_for(started.wait(), 5)
            with pytest.raises(A2AOutcomeUnknown, match="reconcile"):
                await pending
        finally:
            release.set()
            if not pending.done():
                pending.cancel()
                await asyncio.gather(pending, return_exceptions=True)
        await asyncio.wait_for(finished.wait(), 5)
    assert submitted == 1


@pytest.mark.parametrize("bad", [
    "http://example.org/a2a",
    "https://user:secret@example.org/a2a",
    "https://example.org/a2a?key=secret",
    "https://example.org/a2a#fragment",
    "file:///tmp/test",
])
def test_reject_unsafe_host_endpoint(bad):
    with pytest.raises(ValueError):
        peer(bad)

async def test_rpc_redirect_never_forwards_bearer_or_replays():
    seen = []

    def factory(endpoint):
        async def card(request):
            seen.append(("card", request.headers.get("authorization")))
            return JSONResponse({
                "name": "local-agent", "version": "test-1", "description": "test",
                "supportedInterfaces": [{"url": endpoint, "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}],
                "capabilities": {},
                "skills": [{"id": "text", "name": "text", "description": "test", "tags": ["text"]}],
                "defaultInputModes": ["text/plain"], "defaultOutputModes": ["text/plain"],
            })

        async def rpc(request):
            seen.append(("rpc", request.headers.get("authorization")))
            return RedirectResponse(endpoint + "-other", status_code=307)

        async def other(request):
            seen.append(("other", request.headers.get("authorization")))
            return JSONResponse({})

        return Starlette(routes=[
            Route("/.well-known/agent-card.json", card),
            Route("/a2a", rpc, methods=["POST"]),
            Route("/a2a-other", other, methods=["POST"]),
        ])

    async with server(factory) as endpoint, A2AClient(peer(endpoint)) as client:
        with pytest.raises(A2AOutcomeUnknown, match="reconcile"):
            await client.send_text("single submission")
    assert seen == [("card", None), ("rpc", f"Bearer {TOKEN_A}")]


async def test_a2a_task_can_execute_allowed_mcp_tool_in_same_sdk():
    pytest.importorskip("mcp")
    pytest.importorskip("jsonschema")
    import sys
    from pathlib import Path

    from qianzhi_harness import Agent, AgentConfig, MCPConnector, MCPServerConfig

    executed = []

    class EchoModel(ChatModelBase):
        def __init__(self, tool_name, text, count=None):
            self.tool_name, self.text = tool_name, text
            self.count = count if count is not None else [0]

        def bind_tools(self, tools):
            if tools:
                assert [t.name for t in tools] == [self.tool_name]
            return EchoModel(self.tool_name, self.text, self.count)

        async def ainvoke(self, messages):
            self.count[0] += 1
            if self.count[0] == 1:
                return AIMessage(content="", tool_calls=[{
                    "id": "a2a-mcp-echo", "name": self.tool_name, "args": {"value": self.text},
                }])
            assert self.text in messages[-1].content
            return AIMessage(content=f"verified:{self.text}")

    async def runner(principal, text):
        assert principal == "alice"
        mcp = MCPServerConfig(
            namespace="workspace",
            command=sys.executable,
            args=(str(Path(__file__).resolve().parents[1] / "examples" / "mcp_demo_server.py"),),
            allowed_tools=frozenset({"echo"}),
        )
        async with MCPConnector([mcp]) as connector:
            tool = connector.tools[0]
            agent = Agent(AgentConfig("a2a_mcp", lambda: EchoModel(tool.name, text), tools=(tool,)))
            result = await agent.run("Resolve the synthetic task through the tool")
            assert (result.model_calls, result.tool_calls) == (2, 1)
            executed.append(principal)
            return result.output

    async with server(lambda endpoint: create_local_a2a_app(
        endpoint=endpoint, name="local-agent", version="test-1", skill_id="text",
        runner=runner, bearer_principals={TOKEN_A: "alice"},
    )) as endpoint, A2AClient(peer(endpoint)) as client:
        task = await client.send_text("synthetic-echo")
        assert task.status.state == proto.TaskState.TASK_STATE_COMPLETED
        assert task.artifacts[0].parts[0].text == "verified:synthetic-echo"
    assert executed == ["alice"]


async def test_durable_receipt_reopen_and_isolated_scope(tmp_path):
    db = tmp_path / "receipts.db"
    secret = b"synthetic-fixture-key-32bytes-long!"
    rpc = []
    executions = []
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def runner(principal, text):
        executions.append((principal, text))
        if text == "long":
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()
        return "fixture-result"

    def factory(endpoint):
        app = create_local_a2a_app(
            endpoint=endpoint, name="local-agent", version="test-1", skill_id="text", runner=runner,
            bearer_principals={TOKEN_A: "alice", TOKEN_B: "bob"},
        )

        async def counted(scope, receive, send):
            if scope.get("method") == "POST":
                rpc.append(True)
            await app(scope, receive, send)

        return counted

    async with server(factory) as endpoint:
        store = A2ADurableTaskStore(db, "alice-scope", secret)
        async with A2AClient(peer(endpoint), task_store=store) as client:
            completed = await client.send_text("done")
            long = await client.send_text("long", return_immediately=True)
            await asyncio.wait_for(started.wait(), 2)
        assert len(executions) == 2
        assert len(rpc) == 2

        # All new client/store objects. No task ID, grant or credential loaded from disk.
        false_profiles = [
            (peer(endpoint), A2ADurableTaskStore(db, "bob-scope", secret)),
            (peer(endpoint, TOKEN_B), A2ADurableTaskStore(db, "alice-scope", secret)),
            (peer(endpoint), A2ADurableTaskStore(db, "alice-scope", b"rotated-fixture-key-32bytes-long!")),
        ]
        for other_peer, other_store in false_profiles:
            async with A2AClient(other_peer, task_store=other_store) as other:
                with pytest.raises(A2AError, match="not owned"):
                    await other.get_task(completed.id)
                with pytest.raises(A2AError, match="not owned"):
                    await other.cancel_task(long.id)
        assert len(rpc) == 2

        async with A2AClient(peer(endpoint)) as ephemeral:
            with pytest.raises(A2AError, match="not owned"):
                await ephemeral.get_task(completed.id)
        assert len(rpc) == 2

        async with A2AClient(peer(endpoint), task_store=A2ADurableTaskStore(db, "alice-scope", secret)) as restored:
            with pytest.raises(A2AError, match="not owned"):
                await restored.get_task("invented-task")
            query = await restored.get_task(completed.id)
            assert query.artifacts[0].parts[0].text == "fixture-result"
            assert query.context_id == completed.context_id
            query = await restored.get_task(long.id)
            assert query.status.state == proto.TaskState.TASK_STATE_WORKING
            terminal = await restored.cancel_task(long.id)
            assert terminal.status.state == proto.TaskState.TASK_STATE_CANCELED
            await asyncio.wait_for(stopped.wait(), 2)
        assert len(executions) == 2
        # Two sends, completed query, working query, cancellation preflight, cancel.
        assert len(rpc) == 6

    with sqlite3.connect(db) as connection:
        rows = connection.execute(
            "SELECT binding, task_id, context_id FROM qianzhi_a2a_task_ownership_v1"
        ).fetchall()
    assert len(rows) == 2
    assert {(row[1], row[2]) for row in rows} == {
        (completed.id, completed.context_id), (long.id, long.context_id)
    }
    assert len({row[0] for row in rows}) == 1
    contents = db.read_bytes()
    for private in (TOKEN_A.encode(), TOKEN_B.encode(), secret, b"alice-scope", b"bob-scope", b"fixture-result"):
        assert private not in contents


async def test_durable_receipt_conflict_and_storage_failure_stop_without_replay(tmp_path, monkeypatch):
    db = tmp_path / "receipts.db"
    secret = b"synthetic-fixture-key-32bytes-long!"
    executions = []
    rpc = []

    async def runner(principal, text):
        executions.append((principal, text))
        return "fixture-result"

    def factory(endpoint):
        app = create_local_a2a_app(
            endpoint=endpoint, name="local-agent", version="test-1", skill_id="text", runner=runner,
            bearer_principals={TOKEN_A: "alice"},
        )

        async def counted(scope, receive, send):
            if scope.get("method") == "POST":
                rpc.append(True)
            await app(scope, receive, send)

        return counted

    async with server(factory) as endpoint:
        store = A2ADurableTaskStore(db, "alice-scope", secret)
        async with A2AClient(peer(endpoint), task_store=store) as client:
            task = await client.send_text("done")
            with pytest.raises(A2AError, match="Conflicting"):
                await store._record(store._binding(peer(endpoint)), task.id, "other-context")
            assert (await client.get_task(task.id)).context_id == task.context_id
            assert len(rpc) == 2
            with sqlite3.connect(db) as connection:
                connection.execute(
                    "UPDATE qianzhi_a2a_task_ownership_v1 SET context_id=? WHERE task_id=?",
                    ("forged-context", task.id),
                )
            with pytest.raises(A2AError, match="ownership lookup failed"):
                await client.get_task(task.id)
            with pytest.raises(A2AError, match="ownership lookup failed"):
                await client.cancel_task(task.id)
            assert len(rpc) == 2  # invalid MAC blocks even a query
            # A trusted host with the secret could emit a valid but wrong receipt.
            # Context mismatch is rejected, including a cancellation preflight.
            binding = store._binding(peer(endpoint))
            with sqlite3.connect(db) as connection:
                connection.execute(
                    "UPDATE qianzhi_a2a_task_ownership_v1 SET receipt_mac=? WHERE task_id=?",
                    (store._receipt_mac(binding, task.id, "forged-context"), task.id),
                )
            with pytest.raises(A2AError, match="query failed"):
                await client.get_task(task.id)
            with pytest.raises(A2AError, match="query failed"):
                await client.cancel_task(task.id)
            assert len(rpc) == 4  # cancel preflight only; no cancellation RPC

            async def unavailable(*args):
                raise OSError("fixture storage unavailable")

            monkeypatch.setattr(A2ADurableTaskStore, "_record", unavailable)
            with pytest.raises(A2AOutcomeUnknown, match="reconcile before retrying"):
                await client.send_text("second")
            assert len(rpc) == 5
            assert len(executions) == 2
            monkeypatch.setattr(A2ADurableTaskStore, "_context", unavailable)
            with pytest.raises(A2AError, match="ownership lookup failed"):
                await client.cancel_task(task.id)
            assert len(rpc) == 5  # unreadable receipt never dispatches
