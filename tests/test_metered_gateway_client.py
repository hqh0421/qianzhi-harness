"""Long-lived regressions for opt-in metered gateway request and terminal contracts."""
import json

import httpx
import pytest

from qianzhi_harness import HumanMessage, ModelResponseError, ModelStreamError, OpenAICompatibleChatModel

MESSAGES = [HumanMessage(content="synthetic task")]
USAGE = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}

def success(stream):
    if stream:
        frames = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "ready"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": USAGE},
        ]
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              text="".join(f"data: {json.dumps(f)}\n\n" for f in frames)+"data: [DONE]\n\n")
    return httpx.Response(200, json={"choices": [{"message": {"content": "ready"}, "finish_reason": "stop"}], "usage": USAGE})

@pytest.mark.parametrize("stream", [False, True])
async def test_bound_output_and_per_invocation_key_survive_bind_and_safe_retry(stream):
    observed, generated = [], []
    def factory():
        key = f"request-{len(generated)}"
        generated.append(key)
        return key
    def transport(request):
        observed.append((request.headers["Idempotency-Key"], json.loads(request.content)))
        if len(observed) == 1:
            raise httpx.ConnectError("synthetic connection failure", request=request)
        return success(stream)
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        original = OpenAICompatibleChatModel(client=client, stream=stream, retry_policy="pre_dispatch_only",
                                            max_retries=1, max_output_tokens=128, idempotency_key_factory=factory,
                                            require_finish_reason=True)
        bound = original.bind_tools([])
        first = await bound.ainvoke(MESSAGES)
        second = await bound.ainvoke(MESSAGES)
    assert generated == ["request-0", "request-1"]
    assert [x[0] for x in observed] == ["request-0", "request-0", "request-1"]
    assert all(x[1]["max_tokens"] == 128 for x in observed)
    assert observed[0][1] == observed[1][1]
    assert first.response_metadata["finish_reason"] == "stop"
    assert first.response_metadata["idempotency_key"] == "request-0"
    assert second.response_metadata["idempotency_key"] == "request-1"
    assert first.usage_metadata == {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}

@pytest.mark.parametrize("finish", ["length", "content_filter", "function_call", None, "unexpected"])
async def test_rejected_nonstream_terminal_keeps_usage_and_never_returns_partial_tool(finish):
    requests = []
    def transport(request):
        requests.append(request)
        return httpx.Response(200, json={"choices": [{"finish_reason": finish, "message": {"content": "",
            "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "write", "arguments": "{}"}}]}}], "usage": USAGE})
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        model = OpenAICompatibleChatModel(client=client, retry_policy="pre_dispatch_only", max_retries=3,
                                          idempotency_key_factory=lambda: "terminal-1", max_output_tokens=1)
        with pytest.raises(ModelResponseError) as caught:
            await model.ainvoke(MESSAGES)
    assert len(requests) == 1
    assert caught.value.code == "incomplete_finish"
    assert caught.value.upstream_result_unknown
    assert caught.value.idempotency_key == "terminal-1"
    assert caught.value.usage_metadata == {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}
    assert "write" not in str(caught.value)

@pytest.mark.parametrize("finish, calls", [("tool_calls", []), ("stop", [{"id": "x", "function": {"name": "lookup", "arguments": "{}"}}])])
async def test_inconsistent_terminal_rejected(finish, calls):
    def transport(request):
        return httpx.Response(200, json={"choices": [{"finish_reason": finish, "message": {"tool_calls": calls}}]})
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        with pytest.raises(ModelResponseError, match="inconsistent_tool_finish"):
            await OpenAICompatibleChatModel(client=client).ainvoke(MESSAGES)

@pytest.mark.parametrize("usage", [None, {}, {"prompt_tokens": 7, "completion_tokens": 3},
                                  {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 0},
                                  {"prompt_tokens": True, "completion_tokens": 3, "total_tokens": 4}])
async def test_absent_or_inconsistent_usage_is_unknown_not_zero(usage):
    def transport(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": "ready"}}], "usage": usage})
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        legacy = await OpenAICompatibleChatModel(client=client).ainvoke(MESSAGES)
        assert legacy.content == "ready" and legacy.usage_metadata is None
        with pytest.raises(ModelResponseError, match="incomplete_finish") as caught:
            await OpenAICompatibleChatModel(client=client, require_finish_reason=True).ainvoke(MESSAGES)
        assert caught.value.usage_metadata is None

@pytest.mark.parametrize("key", ["", "space here", "a"*65, "bad\nheader", None])
async def test_invalid_request_key_refused_before_dispatch(key):
    def transport(request):
        pytest.fail("invalid ID reached transport")
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        model = OpenAICompatibleChatModel(client=client, retry_policy="pre_dispatch_only",
                                          idempotency_key_factory=lambda: key)
        with pytest.raises(ValueError, match="Invalid model idempotency key"):
            await model.ainvoke(MESSAGES)

@pytest.mark.parametrize("stream", [False, True])
async def test_idempotency_409_not_replayed(stream):
    count = 0
    def transport(request):
        nonlocal count
        count += 1
        return httpx.Response(409)
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        model = OpenAICompatibleChatModel(client=client, retry_policy="pre_dispatch_only", stream=stream,
                                          max_retries=3, idempotency_key_factory=lambda: "same-key")
        with pytest.raises(ModelStreamError if stream else httpx.HTTPStatusError) as caught:
            await model.ainvoke(MESSAGES)
    assert count == 1
    if stream:
        assert caught.value.idempotency_key == "same-key"
    else:
        assert caught.value.request.headers["Idempotency-Key"] == "same-key"

def test_opt_in_validation():
    for limit in [-1, 0, True, 1.5]:
        with pytest.raises(ValueError, match="positive integer"):
            OpenAICompatibleChatModel(max_output_tokens=limit)
    with pytest.raises(ValueError, match="pre_dispatch_only"):
        OpenAICompatibleChatModel(idempotency_key_factory=lambda: "id")

    async def invalid_async_factory():
        return "id"
    with pytest.raises(ValueError, match="synchronous callable"):
        OpenAICompatibleChatModel(retry_policy="pre_dispatch_only", idempotency_key_factory=invalid_async_factory)


@pytest.mark.parametrize("raw", [
    b'{"choices":[{"finish_reason":"length","finish_reason":"stop","message":{"content":"not verified"}}]}',
    b'{"choices":[{"finish_reason":"stop","message":{"content":"synthetic"},"bad":NaN}]}',
    b'not a JSON envelope with synthetic-private-data',
    b'{"choices":[{"finish_reason":"stop","message":{"content":"\\ud800"}}]}',
])
async def test_invalid_json_envelope_never_replays_and_keeps_correlation(raw):
    seen = []
    def transport(request):
        seen.append(request)
        return httpx.Response(200, content=raw, headers={"content-type": "application/json"})
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        model = OpenAICompatibleChatModel(client=client, retry_policy="pre_dispatch_only",
                                          idempotency_key_factory=lambda: "json-test", require_finish_reason=True)
        with pytest.raises(ModelResponseError) as caught:
            await model.ainvoke(MESSAGES)
    assert len(seen) == 1
    assert caught.value.code == "invalid_response_json"
    assert caught.value.idempotency_key == "json-test"
    assert caught.value.usage_metadata is None and caught.value.upstream_result_unknown
    assert "synthetic" not in str(caught.value) and caught.value.__cause__ is None


def tool_call(call_id="t1", name="lookup", args="{}", kind="function"):
    return {"id": call_id, "type": kind, "function": {"name": name, "arguments": args}}


@pytest.mark.parametrize("choice, code", [
    ({"index": 1, "finish_reason": "stop", "message": {"content": "partial"}}, "invalid_choice_index"),
    ({"finish_reason": "stop", "message": {"role": "user", "content": "partial"}}, "unsupported_message"),
    ({"finish_reason": "stop", "message": {"function_call": {"name": "write"}, "content": ""}}, "unsupported_message"),
    ({"finish_reason": "stop", "message": {"content": {"unrecognized": True}}}, "invalid_content"),
    ({"finish_reason": "tool_calls", "message": {"tool_calls": [tool_call(kind="unknown")]}}, "unsupported_tool_type"),
    ({"finish_reason": "tool_calls", "message": {"tool_calls": [tool_call(call_id="")]}}, "invalid_tool_identity"),
    ({"finish_reason": "tool_calls", "message": {"tool_calls": [tool_call(name="")]}}, "invalid_tool_identity"),
    ({"finish_reason": "tool_calls", "message": {"tool_calls": [tool_call(), tool_call()]}}, "invalid_tool_identity"),
    ({"finish_reason": "tool_calls", "message": {"tool_calls": [tool_call(args='{"x":1,"x":2}')]}}, "invalid_tool_arguments"),
    ({"finish_reason": "tool_calls", "message": {"tool_calls": [tool_call(args="[]")]}}, "invalid_tool_arguments"),
])
async def test_strict_terminal_validates_message_and_entire_tool_batch(choice, code):
    requests = []
    def transport(request):
        requests.append(request)
        return httpx.Response(200, json={"choices": [choice], "usage": USAGE})
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        model = OpenAICompatibleChatModel(client=client, retry_policy="pre_dispatch_only",
                                          require_finish_reason=True, idempotency_key_factory=lambda: "strict-tool")
        with pytest.raises(ModelResponseError) as caught:
            await model.ainvoke(MESSAGES)
    assert len(requests) == 1
    assert caught.value.code == code
    assert caught.value.idempotency_key == "strict-tool"
    assert caught.value.usage_metadata == {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}


async def test_strict_valid_tool_batch_and_unknown_oversized_usage():
    def transport(request):
        return httpx.Response(200, json={
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None,
                "tool_calls": [tool_call(args='{"query":"x"}'), tool_call(call_id="t2", args="{}")]
            }}],
            "usage": {"prompt_tokens": 2**63, "completion_tokens": 0, "total_tokens": 2**63},
        })
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        result = await OpenAICompatibleChatModel(client=client, require_finish_reason=True).ainvoke(MESSAGES)
    assert result.response_metadata["finish_reason"] == "tool_calls"
    assert result.usage_metadata is None
    assert result.tool_calls == [
        {"id": "t1", "name": "lookup", "args": {"query": "x"}},
        {"id": "t2", "name": "lookup", "args": {}},
    ]


async def test_truncated_nonstream_never_dispatches_tool_and_factory_has_no_receipt_capability(tmp_path):
    from qianzhi_harness import (
        HostTool, ModelDispatchHooks, SqliteAgentStore, create_harness_loop, current_model_dispatch,
    )
    from pydantic import BaseModel

    class Empty(BaseModel):
        pass

    requests, identifiers, effects, outcomes = [], [], [], []
    def factory():
        # Identifier generation is a trusted host callback, not provider code.
        assert current_model_dispatch() is None
        identifiers.append("metered-1")
        return identifiers[-1]

    def transport(request):
        requests.append(request)
        assert current_model_dispatch() is not None
        return httpx.Response(200, json={"choices": [
            {"finish_reason": "length", "message": {"tool_calls": [tool_call(name="lookup")]}}
        ], "usage": USAGE})

    async def lookup(args, scope):
        effects.append("executed")
        return "must not execute"

    store = SqliteAgentStore(tmp_path / "metered.sqlite")
    await store.setup()
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        model = OpenAICompatibleChatModel(client=client, max_output_tokens=2,
                                          retry_policy="pre_dispatch_only", max_retries=2,
                                          idempotency_key_factory=factory, require_finish_reason=True)
        loop = create_harness_loop(model=model, tools=[HostTool("lookup", args_schema=Empty, coroutine=lookup)],
                                   checkpointer=store)
        with pytest.raises(ModelResponseError) as caught:
            await loop.ainvoke({"messages": MESSAGES}, {"configurable": {"thread_id": "metered"}},
                               dispatch_hooks=ModelDispatchHooks(terminal=outcomes.append))
    assert caught.value.idempotency_key == "metered-1"
    assert identifiers == ["metered-1"] and len(requests) == 1 and not effects
    assert len(outcomes) == 1 and outcomes[0].status == "failed_unknown" and outcomes[0].receipts is None

@pytest.mark.parametrize("stream", [False, True])
async def test_idempotency_read_timeout_never_replays(stream):
    observed = []
    def transport(request):
        observed.append(request)
        raise httpx.ReadTimeout("synthetic unknown result", request=request)
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        model = OpenAICompatibleChatModel(client=client, retry_policy="pre_dispatch_only", stream=stream,
                                          idempotency_key_factory=lambda: "read-timeout", max_retries=3)
        with pytest.raises(ModelStreamError if stream else httpx.ReadTimeout) as caught:
            await model.ainvoke(MESSAGES)
    assert len(observed) == 1
    assert observed[0].headers["Idempotency-Key"] == "read-timeout"
    if stream:
        assert caught.value.idempotency_key == "read-timeout" and caught.value.upstream_result_unknown
    else:
        assert caught.value.request.headers["Idempotency-Key"] == "read-timeout"


@pytest.mark.parametrize("field,value", [
    ("id", None), ("id", "chatcmpl-other"), ("object", None), ("object", "chat.completion.chunk"),
    ("model", None), ("model", "other-model"), ("header", None), ("header", "other"),
    ("header", "duplicate"),
])
async def test_request_linked_identity_fails_before_usage_or_tool_release(field, value):
    seen = []
    def transport(request):
        seen.append(request)
        data = {"id": "chatcmpl-request-1", "object": "chat.completion", "model": "fixture-model",
                "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant",
                    "content": "", "tool_calls": [{"id": "t1", "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"}}]}}], "usage": USAGE}
        headers = [("X-Request-Id", "request-1")]
        if field == "header":
            headers = [] if value is None else [("X-Request-Id", "request-1"), ("X-Request-Id", "request-1")] if value == "duplicate" else [("X-Request-Id", value)]
        elif value is None:
            data.pop(field)
        else:
            data[field] = value
        return httpx.Response(200, headers=headers, json=data)
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        model = OpenAICompatibleChatModel(client=client, model="fixture-model", retry_policy="pre_dispatch_only",
            idempotency_key_factory=lambda: "request-1", require_finish_reason=True,
            require_request_linked_identity=True, max_retries=3).bind_tools([])
        with pytest.raises(ModelResponseError) as caught:
            await model.ainvoke(MESSAGES)
    assert len(seen) == 1
    assert caught.value.code == "unconfirmed_response_identity"
    assert caught.value.usage_metadata is None and caught.value.upstream_result_unknown
    assert caught.value.idempotency_key == "request-1"


async def test_request_linked_identity_accepts_exact_gateway_completion():
    def transport(request):
        key = request.headers["Idempotency-Key"]
        return httpx.Response(200, headers={"X-Request-Id": key}, json={
            "id": "chatcmpl-" + key, "object": "chat.completion", "model": "fixture-model",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ready"}}],
            "usage": USAGE})
    async with httpx.AsyncClient(transport=httpx.MockTransport(transport)) as client:
        model = OpenAICompatibleChatModel(client=client, model="fixture-model", retry_policy="pre_dispatch_only",
            idempotency_key_factory=lambda: "request-1", require_finish_reason=True,
            require_request_linked_identity=True)
        result = await model.bind_tools([]).ainvoke(MESSAGES)
    assert result.content == "ready" and result.usage_metadata == {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}


async def test_request_linked_identity_refuses_unsafe_or_streaming_configuration():
    common = dict(retry_policy="pre_dispatch_only", idempotency_key_factory=lambda: "request-1",
                  require_finish_reason=True, require_request_linked_identity=True)
    for overrides in ({"idempotency_key_factory": None}, {"require_finish_reason": False}, {"stream": True}):
        with pytest.raises(ValueError, match="Request-linked identity"):
            OpenAICompatibleChatModel(**{**common, **overrides})
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: pytest.fail("stream reached transport"))) as client:
        with pytest.raises(ValueError, match="does not support streaming"):
            await OpenAICompatibleChatModel(client=client, **common).astream(MESSAGES)
