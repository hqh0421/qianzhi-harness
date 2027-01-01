"""Opt-in strict ledger verification; no provider or network outside MockTransport."""
import json
from collections import Counter

import httpx
import pytest

from qianzhi_harness import GatewaySettlementPolicy, HumanMessage, ModelResponseError, OpenAICompatibleChatModel

KEY = "host-fixture-01"
MODEL = "synthetic-model"
KEY_ID = "a" * 32
USAGE = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
LEDGER = {"id": KEY, "model": MODEL, "key_id": KEY_ID, "state": "settled",
          "input_tokens": 7, "output_tokens": 3, "total_tokens": 10}
MESSAGES = [HumanMessage(content="synthetic task")]


def completion(*, usage=USAGE, tool=False):
    message = {"content": "ready"}
    if tool:
        message = {"content": "", "tool_calls": [{"type": "function", "id": "tool-1",
                   "function": {"name": "lookup", "arguments": "{}"}}]}
    return {"id": "chatcmpl-" + KEY, "model": MODEL, "object": "chat.completion", "usage": usage,
            "choices": [{"index": 0, "finish_reason": "tool_calls" if tool else "stop", "message": message}]}


def model(client, **kwargs):
    opts = dict(client=client, base_url="http://127.0.0.1:18890/v1", model=MODEL, api_key="fixture-only",
                trust_env=False, retry_policy="pre_dispatch_only", max_retries=2, max_output_tokens=16,
                idempotency_key_factory=lambda: KEY, require_finish_reason=True,
                require_request_linked_identity=True, gateway_settlement=GatewaySettlementPolicy(KEY_ID, 40960))
    opts.update(kwargs)
    return OpenAICompatibleChatModel(**opts)


async def test_one_same_key_authenticated_read_after_completion():
    calls = []
    def transport(req):
        calls.append((req.method, str(req.url)))
        assert req.headers["Authorization"] == "Bearer fixture-only"
        if req.method == "POST":
            assert req.headers["Idempotency-Key"] == KEY
            return httpx.Response(200, headers={"X-Request-Id": KEY}, json=completion(tool=True))
        assert not req.content and "Idempotency-Key" not in req.headers
        assert req.url.path == f"/v1/requests/{KEY}"
        return httpx.Response(200, json=LEDGER)
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport), trust_env=False) as client:
        response = await model(client).bind_tools([]).ainvoke(MESSAGES)
    assert len(response.tool_calls) == 1
    assert response.response_metadata["gateway_ledger"] == "settled"
    assert KEY_ID not in repr(response.response_metadata)
    assert calls == [("POST", "http://127.0.0.1:18890/v1/chat/completions"),
                     ("GET", "http://127.0.0.1:18890/v1/requests/" + KEY)]


@pytest.mark.parametrize("change", [
    {"state": "pending"}, {"id": "other"}, {"model": "other"}, {"key_id": "b"*32},
    {"input_tokens": True}, {"output_tokens": 4}, {"total_tokens": 11},
    {"input_tokens": -1}, {"total_tokens": 10.0}, {"total_tokens": 50000}
])
async def test_mismatched_receipt_never_releases_tool_or_replays(change):
    calls = []
    def transport(req):
        calls.append(req.method)
        if req.method == "POST":
            return httpx.Response(200, headers={"X-Request-Id": KEY}, json=completion(tool=True))
        return httpx.Response(200, json={**LEDGER, **change})
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport), trust_env=False) as client:
        with pytest.raises(ModelResponseError, match="gateway_receipt_mismatch") as error:
            await model(client).ainvoke(MESSAGES)
    assert error.value.upstream_result_unknown and error.value.idempotency_key == KEY
    assert calls == ["POST", "GET"]


@pytest.mark.parametrize("kind", ["redirect", "503", "timeout", "duplicate", "too-large", "compressed", "wrong-type"])
async def test_receipt_read_failure_is_post_dispatch_unknown(kind):
    calls = []
    def transport(req):
        calls.append(req.method)
        if req.method == "POST":
            return httpx.Response(200, headers={"X-Request-Id": KEY}, json=completion())
        if kind == "redirect": return httpx.Response(302, headers={"Location": "https://untrusted.invalid/"})
        if kind == "503": return httpx.Response(503)
        if kind == "timeout": raise httpx.ConnectTimeout("sensitive upstream", request=req)
        if kind == "duplicate":
            return httpx.Response(200, headers={"Content-Type":"application/json"}, content=json.dumps(LEDGER)[:-1]+',"id":"other"}')
        if kind == "too-large": return httpx.Response(200, headers={"Content-Type":"application/json"}, content=b"x"*262145)
        if kind == "compressed": return httpx.Response(200, headers={"Content-Type":"application/json","Content-Encoding":"identity, identity"}, content=b"{}")
        return httpx.Response(200, content=b"{}")
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport), follow_redirects=True, trust_env=False) as client:
        with pytest.raises(ModelResponseError) as error: await model(client).ainvoke(MESSAGES)
    assert error.value.upstream_result_unknown and "sensitive" not in str(error.value)
    assert calls == ["POST", "GET"]


@pytest.mark.parametrize("usage", [None, {}, {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": False},
                                             {"prompt_tokens": 1, "completion_tokens": 17, "total_tokens": 18}])
async def test_unconfirmed_usage_stops_before_lookup(usage):
    calls = []
    def transport(req):
        calls.append(req.method)
        return httpx.Response(200, headers={"X-Request-Id": KEY}, json=completion(usage=usage))
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport), trust_env=False) as client:
        with pytest.raises(ModelResponseError): await model(client).ainvoke(MESSAGES)
    assert calls == ["POST"]


async def test_completion_body_bounded_before_parsing():
    calls=[]
    def transport(req):
        calls.append(req.method)
        return httpx.Response(200, headers={"Content-Type":"application/json","X-Request-Id":KEY},
                              content=b"x"*1025)
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport), trust_env=False) as client:
        with pytest.raises(ModelResponseError, match="gateway_body_size_limit"):
            await model(client,gateway_settlement=GatewaySettlementPolicy(KEY_ID,40960,max_response_bytes=1024)).ainvoke(MESSAGES)
    assert calls == ["POST"]


@pytest.mark.parametrize("change", [{"stream":True}, {"require_request_linked_identity":False},
                                    {"trust_env":True}, {"max_output_tokens":None}, {"api_key":""},
                                    {"base_url":"http://example.test/v1"}, {"timeout":float("nan")}])
def test_invalid_policy_never_dispatches(change):
    with pytest.raises(ValueError): model(None, **change)


async def test_default_dev8_path_does_not_lookup_receipt():
    calls=[]
    def transport(req):
        calls.append(req.method)
        return httpx.Response(200, headers={"X-Request-Id":KEY}, json=completion())
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport), trust_env=False) as client:
        response=await model(client,gateway_settlement=None).ainvoke(MESSAGES)
    assert "gateway_ledger" not in response.response_metadata
    assert calls == ["POST"]

async def test_actual_agent_loop_never_runs_tool_on_gateway_unknown(tmp_path):
    from pydantic import BaseModel
    from qianzhi_harness import HostTool, ModelDispatchHooks, SqliteAgentStore, create_harness_loop
    class Empty(BaseModel):
        pass
    calls, effects, outcomes = [], [], []
    async def lookup(args, scope):
        effects.append(args)
        return {"synthetic": True}
    def transport(req):
        calls.append(req.method)
        if req.method == "POST":
            return httpx.Response(200, headers={"X-Request-Id": KEY}, json=completion(tool=True))
        return httpx.Response(200, json={**LEDGER, "state": "reserved"})
    store = SqliteAgentStore(tmp_path / "settlement.sqlite")
    await store.setup()
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport), trust_env=False) as client:
        loop = create_harness_loop(model=model(client), tools=[HostTool("lookup",args_schema=Empty,coroutine=lookup)],
                                   checkpointer=store)
        with pytest.raises(ModelResponseError):
            await loop.ainvoke({"messages": MESSAGES}, {"configurable":{"thread_id":"settlement"}},
                               dispatch_hooks=ModelDispatchHooks(terminal=outcomes.append))
    assert calls == ["POST","GET"] and effects == []
    assert len(outcomes)==1 and outcomes[0].status=="failed_unknown" and outcomes[0].receipts is None


async def test_receipt_deadline_does_not_retry_and_cancellation_propagates():
    import asyncio
    calls = []
    async def transport(req):
        calls.append(req.method)
        if req.method == "POST":
            return httpx.Response(200, headers={"X-Request-Id": KEY}, json=completion())
        await asyncio.sleep(0.15)
        return httpx.Response(200, json=LEDGER)
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport), trust_env=False) as client:
        with pytest.raises(ModelResponseError, match="gateway_receipt_unconfirmed"):
            await model(client, gateway_settlement=GatewaySettlementPolicy(KEY_ID,40960,lookup_timeout=.01)).ainvoke(MESSAGES)
    assert calls == ["POST","GET"]
    calls.clear()
    receipt_started=asyncio.Event()
    async def delayed(req):
        calls.append(req.method)
        if req.method == "POST":
            return httpx.Response(200, headers={"X-Request-Id": KEY}, json=completion())
        receipt_started.set()
        await asyncio.sleep(10)
    async with httpx.AsyncClient(transport=httpx.MockTransport(delayed), trust_env=False) as client:
        task=asyncio.create_task(model(client).ainvoke(MESSAGES))
        await receipt_started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError): await task
    assert calls == ["POST","GET"]

async def test_absolute_gateway_deadline_includes_completion_and_prevents_lookup():
    import asyncio
    calls = []
    async def transport(req):
        calls.append(req.method)
        await asyncio.sleep(0.15)
        return httpx.Response(200, headers={"X-Request-Id": KEY}, json=completion())
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport), trust_env=False) as client:
        with pytest.raises(ModelResponseError, match="gateway_call_deadline") as error:
            await model(client,timeout=.01).ainvoke(MESSAGES)
    assert calls == ["POST"] and error.value.upstream_result_unknown
    assert error.value.idempotency_key == KEY


@pytest.mark.parametrize("fault,expected", [
    ("partial", "gateway_completion_status"),
    ("range-header", "gateway_completion_status"),
    ("created", "gateway_completion_status"),
    ("service-unavailable", "gateway_completion_status"),
    ("redirect", "gateway_completion_status"),
    ("read-error", "gateway_completion_unconfirmed"),
    ("declared-long", "gateway_body_length_mismatch"),
    ("declared-short", "gateway_body_length_mismatch"),
    ("declared-empty", "gateway_body_size_limit"),
    ("receipt-declared-long", "gateway_body_length_mismatch"),
])
async def test_gateway_exact_http_boundary_never_releases_tool(fault, expected, tmp_path):
    from pydantic import BaseModel
    from qianzhi_harness import HostTool, ModelDispatchHooks, SqliteAgentStore, create_harness_loop

    class Empty(BaseModel):
        pass

    calls, effects, outcomes = [], [], []
    async def lookup(args, scope):
        effects.append(args)
        return {"synthetic": True}

    def transport(req):
        calls.append(req.method)
        headers = {"Content-Type": "application/json", "X-Request-Id": KEY}
        if req.method == "GET":
            raw = json.dumps(LEDGER).encode()
            if fault == "receipt-declared-long":
                headers["Content-Length"] = str(len(raw) + 1)
            return httpx.Response(200, headers=headers, content=raw)
        raw = json.dumps(completion(tool=True)).encode()
        if fault == "read-error":
            raise httpx.RemoteProtocolError("private simulated peer message", request=req)
        if fault == "partial":
            return httpx.Response(206, headers=headers, content=raw)
        if fault == "range-header":
            headers["Content-Range"] = f"bytes 0-{len(raw)-1}/{len(raw)+1}"
        if fault == "created":
            return httpx.Response(201, headers=headers, content=raw)
        if fault == "service-unavailable":
            return httpx.Response(503, headers=headers, content=raw)
        if fault == "redirect":
            return httpx.Response(302, headers={**headers, "Location": "https://untrusted.invalid/"})
        if fault == "declared-long":
            headers["Content-Length"] = str(len(raw) + 1)
        if fault == "declared-short":
            headers["Content-Length"] = str(len(raw) - 1)
        if fault == "declared-empty":
            headers["Content-Length"] = ""
        return httpx.Response(200, headers=headers, content=raw)

    store = SqliteAgentStore(tmp_path / "http-boundary.sqlite")
    await store.setup()
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport), follow_redirects=True,
                                 trust_env=False) as client:
        loop = create_harness_loop(model=model(client), tools=[HostTool("lookup", args_schema=Empty, coroutine=lookup)],
                                   checkpointer=store)
        with pytest.raises(ModelResponseError, match=expected) as error:
            await loop.ainvoke({"messages": MESSAGES}, {"configurable": {"thread_id": "boundary"}},
                               dispatch_hooks=ModelDispatchHooks(terminal=outcomes.append))
    assert error.value.idempotency_key == KEY and error.value.upstream_result_unknown
    assert "private simulated" not in str(error.value) and "untrusted.invalid" not in str(error.value)
    assert calls == (["POST", "GET"] if fault.startswith("receipt-") else ["POST"])
    assert effects == []
    assert len(outcomes) == 1 and outcomes[0].status == "failed_unknown" and outcomes[0].receipts is None


async def test_gateway_completion_connection_error_after_response_hook_is_unknown():
    calls = []
    def transport(req):
        calls.append(req.method)
        return httpx.Response(200, headers={"X-Request-Id": KEY}, json=completion(tool=True))

    async def hook(response):
        raise httpx.ConnectError("private hook failure", request=response.request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport),
                                 event_hooks={"response": [hook]}, trust_env=False) as client:
        with pytest.raises(ModelResponseError, match="gateway_completion_unconfirmed") as error:
            await model(client).ainvoke(MESSAGES)
    assert calls == ["POST"] and error.value.idempotency_key == KEY
    assert error.value.upstream_result_unknown and "private" not in str(error.value)


async def test_response_body_disconnect_is_typed_unknown_and_closed():
    calls, closed = [], []

    class Broken(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"id":'
            raise httpx.RemoteProtocolError("private body failure")

        async def aclose(self):
            closed.append(True)

    def transport(req):
        calls.append(req.method)
        return httpx.Response(200, headers={"Content-Type": "application/json", "X-Request-Id": KEY},
                              stream=Broken())

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport), trust_env=False) as client:
        with pytest.raises(ModelResponseError, match="gateway_completion_unconfirmed") as error:
            await model(client).ainvoke(MESSAGES)
    assert calls == ["POST"] and closed
    assert error.value.upstream_result_unknown and error.value.idempotency_key == KEY
    assert "private body" not in str(error.value)
