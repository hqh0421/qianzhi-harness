"""Native transport retry admission, tested through public model entry points."""

import asyncio
import json

import httpx
import pytest

from qianzhi_harness import HumanMessage, ModelStreamError, OpenAICompatibleChatModel
from qianzhi_harness.engine.streaming import reset_stream_abort_check, set_stream_abort_check

MESSAGES = [HumanMessage(content="synthetic input")]
PRE_DISPATCH = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)


def success(stream):
    if stream:
        events = [
            {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              text="".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n")
    return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})


def model(client, stream, **kwargs):
    return OpenAICompatibleChatModel(base_url="https://example.invalid/v1", api_key="synthetic-key",
                                     client=client, stream=stream, **kwargs)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("error", PRE_DISPATCH)
async def test_safe_connection_failure_retries_once(stream, error):
    requests = []

    def transport(request):
        requests.append(request)
        if len(requests) == 1:
            raise error("synthetic connect failure", request=request)
        return success(stream)

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        result = await model(client, stream, retry_policy="pre_dispatch_only", max_retries=1).ainvoke(MESSAGES)

    assert result.content == "ok" and len(requests) == 2
    assert all(req.method == "POST" and req.url.host == "example.invalid" for req in requests)
    assert requests[0].content == requests[1].content


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("error", [httpx.ReadTimeout, httpx.WriteTimeout, httpx.ReadError,
                                  httpx.WriteError, httpx.RemoteProtocolError, httpx.TimeoutException,
                                  httpx.ProxyError, httpx.ConnectError])
async def test_safe_never_replays_unknown_transport(stream, error):
    calls = []

    class ResponseBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            if stream:
                yield b'data: {"choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}\n\n'
            else:
                yield b'{"choices":['
            raise error("after headers; uncertain", request=calls[0])

    def transport(request):
        calls.append(request)
        if error is httpx.ConnectError:
            # A connect-class error after headers is not a safe retry.
            return httpx.Response(200, stream=ResponseBody(), headers={"content-type": "text/event-stream"})
        raise error("synthetic transport failure", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        expected = ModelStreamError if stream else (httpx.RequestError if error is httpx.ConnectError else error)
        with pytest.raises(expected) as caught:
            await model(client, stream, retry_policy="pre_dispatch_only").ainvoke(MESSAGES)
    assert len(calls) == 1
    if stream:
        assert caught.value.upstream_result_unknown
    elif error is httpx.ConnectError:
        assert type(caught.value) is httpx.RequestError
        assert "upstream result may be unknown" in str(caught.value)


@pytest.mark.parametrize("stream", [False, True])
async def test_safe_hooks_can_obscure_connection_phase(stream):
    calls = []

    def transport(request):
        calls.append(request)
        return success(stream)

    async def response_hook(response):
        raise httpx.ConnectError("misleading hook error after response", request=response.request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport),
                                 event_hooks={"response": [response_hook]}) as client:
        with pytest.raises(ModelStreamError if stream else httpx.RequestError) as caught:
            await model(client, stream, retry_policy="pre_dispatch_only").ainvoke(MESSAGES)
    assert len(calls) == 1
    if stream:
        assert caught.value.upstream_result_unknown
    else:
        assert type(caught.value) is httpx.RequestError


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("status", [400, 401, 403, 408, 409, 429, 500, 502, 503, 504])
async def test_safe_no_http_status_retry(stream, status):
    calls = []

    def transport(request):
        calls.append(request)
        return httpx.Response(status, headers={"Retry-After": "0"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        with pytest.raises(ModelStreamError if stream else httpx.HTTPStatusError) as errors:
            await model(client, stream, retry_policy="pre_dispatch_only").ainvoke(MESSAGES)
    assert len(calls) == 1
    assert (errors.value.http_status if stream else errors.value.response.status_code) == status
    # HTTP status is a protocol observation, not proof of no supplier charge.


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("status", [307, 401])
async def test_safe_no_redirect_or_challenge_replay(stream, status):
    calls = []

    class ChallengeAuth(httpx.Auth):
        def auth_flow(self, request):
            response = yield request
            if response.status_code == 401:
                yield request

    def transport(request):
        calls.append(request)
        assert request.headers["Authorization"] == "Bearer synthetic-key"
        return httpx.Response(status, headers={"Location": "https://example.invalid/other"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport), follow_redirects=True,
                                 auth=ChallengeAuth()) as client:
        with pytest.raises(ModelStreamError if stream else httpx.HTTPStatusError):
            await model(client, stream, retry_policy="pre_dispatch_only").ainvoke(MESSAGES)
    assert len(calls) == 1


@pytest.mark.parametrize("stream", [False, True])
async def test_safe_bound_tool_model_retains_policy_and_budget(stream):
    requests = []

    def transport(request):
        requests.append(request)
        raise httpx.ConnectError("connection unavailable", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        bound = model(client, stream, retry_policy="pre_dispatch_only", max_retries=1).bind_tools([])
        assert (bound.retry_policy, bound.max_retries) == ("pre_dispatch_only", 1)
        with pytest.raises(ModelStreamError if stream else httpx.ConnectError):
            await bound.ainvoke(MESSAGES)
    assert len(requests) == 2


@pytest.mark.parametrize("stream", [False, True])
async def test_safe_cooperative_abort_blocks_retry(stream):
    calls = []

    def check():
        if calls:
            raise asyncio.CancelledError()

    def transport(request):
        calls.append(request)
        raise httpx.ConnectError("connect failed", request=request)

    token = set_stream_abort_check(check)
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
            with pytest.raises(asyncio.CancelledError):
                await model(client, stream, retry_policy="pre_dispatch_only").ainvoke(MESSAGES)
    finally:
        reset_stream_abort_check(token)
    assert len(calls) == 1


@pytest.mark.parametrize("stream", [False, True])
async def test_safe_actual_task_cancel_during_retry_backoff(stream):
    calls, first = [], asyncio.Event()

    def transport(request):
        calls.append(request)
        first.set()
        raise httpx.ConnectError("connect failed", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        task = asyncio.create_task(model(client, stream, retry_policy="pre_dispatch_only").ainvoke(MESSAGES))
        await asyncio.wait_for(first.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert len(calls) == 1


@pytest.mark.parametrize("stream", [False, True])
async def test_safe_zero_retry_and_strict_missing_done(stream):
    calls = []

    def connect_failure(request):
        calls.append(request)
        raise httpx.ConnectError("connect failed", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(connect_failure)) as client:
        with pytest.raises(ModelStreamError if stream else httpx.ConnectError):
            await model(client, stream, retry_policy="pre_dispatch_only", max_retries=0).ainvoke(MESSAGES)
    assert len(calls) == 1

    if stream:
        calls.clear()

        def incomplete(request):
            calls.append(request)
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  text='data: {"choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":"stop"}]}\n\n')

        async with httpx.AsyncClient(transport=httpx.MockTransport(incomplete)) as client:
            with pytest.raises(ModelStreamError, match="missing_terminal_event"):
                await model(client, stream, retry_policy="pre_dispatch_only").ainvoke(MESSAGES)
        assert len(calls) == 1


@pytest.mark.parametrize("stream", [False, True])
async def test_default_legacy_status_retries_unchanged(stream):
    calls = []

    def transport(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429 if stream else 503, headers={"Retry-After": "0"})
        return success(stream)

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        adapter = model(client, stream)
        assert adapter.retry_policy == "legacy"
        assert (await adapter.ainvoke(MESSAGES)).content == "ok"
    assert len(calls) == 2


async def test_default_nonstream_readtimeout_legacy_retries_unchanged():
    calls = []

    def transport(request):
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ReadTimeout("ambiguous; legacy behavior", request=request)
        return success(False)

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        assert (await model(client, False).ainvoke(MESSAGES)).content == "ok"
    assert len(calls) == 2


def test_validation():
    with pytest.raises(ValueError, match="Unknown model retry policy"):
        OpenAICompatibleChatModel(retry_policy="unsafe_typo")
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError, match="non-negative integer"):
            OpenAICompatibleChatModel(retry_policy="pre_dispatch_only", max_retries=bad)


async def test_real_composed_agent_stops_after_tool_and_ambiguous_model_response():
    from qianzhi_harness import Agent, AgentConfig, HostTool

    requests, effects = [], []

    def transport(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return httpx.Response(200, json={"choices": [{"message": {"content": "", "tool_calls": [{
                "id": "synthetic_call", "type": "function", "function": {"name": "lookup", "arguments": "{}"},
            }]}, "finish_reason": "tool_calls"}]})
        return httpx.Response(503, headers={"Retry-After": "0"})

    async def run_tool(args, scope):
        effects.append(1)
        return "synthetic result"

    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        agent = Agent(AgentConfig("synthetic", lambda: model(client, False, retry_policy="pre_dispatch_only"),
                                  tools=(HostTool("lookup", coroutine=run_tool),)))
        with pytest.raises(httpx.HTTPStatusError) as caught:
            await agent.run("synthetic task")

    assert caught.value.response.status_code == 503
    assert len(requests) == 2 and effects == [1]
    assert requests[0]["tools"][0]["function"]["name"] == "lookup"
    assert any(msg["role"] == "tool" for msg in requests[1]["messages"])
