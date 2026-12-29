from __future__ import annotations

import asyncio
import json
from contextlib import aclosing, asynccontextmanager
from dataclasses import asdict

import httpx
import pytest
from pydantic import BaseModel

from qianzhi_harness import (
    AIMessage,
    ChatModelBase,
    HostTool,
    HumanMessage,
    OpenAICompatibleChatModel,
    SqliteAgentStore,
    create_harness_loop,
)
from qianzhi_harness.engine.streaming import (
    reset_reasoning_sink,
    reset_stream_sink,
    set_reasoning_sink,
    set_stream_sink,
)
from qianzhi_harness.events import EventType
from qianzhi_harness.runtime import ModelStreamError


def frame(delta=None, finish=None, usage=None):
    data = {"choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}] if delta is not None or finish is not None else []}
    if usage is not None:
        data["usage"] = usage
    return ("data: " + json.dumps(data, ensure_ascii=False) + "\r\n\r\n").encode()


DONE = b"data: [DONE]\r\n\r\n"
USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


class Chunks(httpx.AsyncByteStream):
    def __init__(self, data, *, fail=False):
        self.data = data
        self.fail = fail
        self.closed = False

    async def __aiter__(self):
        for b in self.data:
            yield bytes((b,))  # split UTF-8, CRLF, JSON and arguments across transport reads
        if self.fail:
            raise httpx.ReadError("synthetic network failure")

    async def aclose(self):
        self.closed = True


@asynccontextmanager
async def loopback(responses):
    """Actual HTTP/1.1 server on loopback, no third-party network or credentials."""
    seen = []
    done = asyncio.Event()

    async def handler(reader, writer):
        try:
            header = await reader.readuntil(b"\r\n\r\n")
            headers = dict(line.split(b":", 1) for line in header.split(b"\r\n")[1:] if b":" in line)
            size = int(next(value for key, value in headers.items() if key.lower() == b"content-length"))
            body = await reader.readexactly(size)
            seen.append(json.loads(body))
            response = responses[len(seen) - 1]
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nConnection: close\r\n\r\n")
            for i in range(0, len(response), 7):
                writer.write(response[i:i+7])
                await writer.drain()
                await asyncio.sleep(0)
        finally:
            writer.close()
            await writer.wait_closed()
            done.set()

    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}/v1", seen
    finally:
        server.close()
        await server.wait_closed()
        if seen:
            await asyncio.wait_for(done.wait(), 2)


class Args(BaseModel):
    query: str


async def test_real_http_tool_stream_and_run_events(tmp_path, monkeypatch):
    # Environment proxy deliberately broken; trust_env=False must still use direct loopback.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    first = (b": heartbeat\r\n\r\n" + frame({"role": "assistant", "reasoning_content": "private-thought"})
             + frame({"tool_calls": [{"index": 1, "id": "c2", "type": "function", "function": {"name": "echo", "arguments": '{"query":"'}}]})
             + frame({"tool_calls": [{"index": 0, "id": "c", "type": "function", "function": {"name": "ec", "arguments": '{"query":"one"'}}]})
             + frame({"tool_calls": [{"index": 1, "function": {"arguments": 'two"}'}}, {"index": 0, "id": "1", "function": {"name": "ho", "arguments": '}'}}]})
             + frame({}, "tool_calls") + frame(usage=USAGE) + DONE)
    second = frame({"content": "你好"}) + frame({"content": " world"}, "stop") + frame(usage=USAGE) + DONE
    executed = []

    async def echo(args, scope):
        executed.append(args["query"])
        return "private-result:" + args["query"]

    store = SqliteAgentStore(tmp_path / "stream.db")
    await store.setup()
    text, reasoning, events = [], [], []
    tok = set_stream_sink(text.append)
    rtok = set_reasoning_sink(reasoning.append)
    try:
        async with loopback([first, second]) as (base_url, requests):
            model = OpenAICompatibleChatModel(base_url=base_url, model="private-model", api_key="synthetic-private-key", stream=True, trust_env=False)
            loop = create_harness_loop(model=model, tools=[HostTool("echo", args_schema=Args, coroutine=echo)], checkpointer=store)
            result = await loop.ainvoke({"messages": [HumanMessage(content="private-prompt")]}, {"configurable": {"thread_id": "private-thread"}}, event_sink=events.append)
            assert requests[0]["stream"] is True
            assert requests[0]["stream_options"] == {"include_usage": True}
            assert requests[0]["tools"]
            wire_calls = requests[1]["messages"][-3]["tool_calls"]
            assert [c["id"] for c in wire_calls] == ["c1", "c2"]
            assert sorted(executed) == ["one", "two"]
            assert result["messages"][-1].content == "你好 world"
            assert result["messages"][-1].usage_metadata == {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    finally:
        reset_reasoning_sink(rtok)
        reset_stream_sink(tok)
    assert text == ["你好", " world"] and reasoning == ["private-thought"]
    assert [e.sequence for e in events] == list(range(1, len(events) + 1))
    assert len({e.run_id for e in events}) == 1
    assert events[0].type == EventType.RUN_START and events[-1].type == EventType.RUN_END
    assert sum(e.type == EventType.MODEL_START for e in events) == 2
    assert sum(e.type == EventType.TOOL_START for e in events) == 2
    assert sum(e.type == EventType.TOOL_END for e in events) == 2
    for start in (e for e in events if e.type in (EventType.MODEL_START, EventType.TOOL_START)):
        assert any(e.node_id == start.node_id and e.type in (EventType.MODEL_END, EventType.TOOL_END) for e in events)
    rendered = json.dumps([asdict(e) for e in events])
    for private in ("private", "你好", "world", "echo", "one", "two"):
        assert private not in rendered
    assert all(set(asdict(e)) == {"type", "run_id", "sequence", "monotonic_ns", "node_id", "character_count"} for e in events)


@pytest.mark.parametrize("data,code", [
    (frame({"content": "partial"}), "missing_terminal_event"),
    (frame({"content": "partial"}) + b"data: secret malformed\n\n" + DONE, "invalid_frame_json"),
    (frame({"content": "partial"}) + frame({}, "length") + DONE, "incomplete_finish"),
    (frame({"content": "partial"}) + frame({}, "stop"), "missing_terminal_event"),
    (frame({"content": "partial"}) + DONE, "missing_terminal_event"),
    (frame({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "echo", "arguments": "[]"}}]}, "tool_calls") + DONE, "invalid_tool_arguments"),
    (frame({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "echo", "arguments": '{"a":1,"a":2}'}}]}, "tool_calls") + DONE, "invalid_tool_arguments"),
    (frame({"content": "ok"}, "stop") + frame(usage={"prompt_tokens": -1, "completion_tokens": 1, "total_tokens": 0}) + DONE, "invalid_usage_counts"),
    (b"data: \xff\n\n" + DONE, "invalid_utf8"),
    (b"event: error\n\ndata: private\n\n", "provider_error_event"),
    (frame({"content":"partial"}) + b"data: [DONE]", "truncated_event"),
])
async def test_bad_or_truncated_stream_never_replays(data, code):
    calls = 0
    chunk = Chunks(data)

    def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=chunk)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        model = OpenAICompatibleChatModel(client=client, stream=True, max_retries=4)
        with pytest.raises(ModelStreamError) as error:
            await model.ainvoke([HumanMessage(content="safe")])
    assert error.value.code == code and error.value.upstream_result_unknown
    assert calls == 1 and chunk.closed and "secret" not in str(error.value)


async def test_disconnect_after_first_delta_never_replays():
    calls, deltas = 0, []
    chunk = Chunks(frame({"content": "first"}), fail=True)

    def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=chunk)

    token = set_stream_sink(deltas.append)
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(ModelStreamError, match="stream_transport_failure"):
                await OpenAICompatibleChatModel(client=client, stream=True).ainvoke([HumanMessage(content="hi")])
    finally:
        reset_stream_sink(token)
    assert calls == 1 and deltas == ["first"] and chunk.closed


async def test_reject_429_then_stream_and_optional_usage():
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "0"})
        assert "stream_options" not in json.loads(request.content)
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=frame({"content": "ok"}, "stop") + DONE)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await OpenAICompatibleChatModel(client=client, stream_usage=False).astream([HumanMessage(content="hi")])
    assert calls == 2 and result.content == "ok" and result.usage_metadata is None


@pytest.mark.parametrize("invalid", ["[]", "null", '"secret-raw"', "false", "42", "{bad", "", None, []])
async def test_invalid_nonstream_arguments_never_dispatch(tmp_path, invalid):
    hits = 0
    count = 0

    class Empty(BaseModel):
        pass

    async def tool(args, scope):
        nonlocal hits
        hits += 1
        return "side effect"

    def handler(request):
        nonlocal count
        count += 1
        if count == 1:
            return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [{"id": "bad-call", "function": {"name": "tool", "arguments": invalid}}]}}]})
        messages = json.loads(request.content)["messages"]
        assert messages[-2]["tool_calls"][0]["function"]["arguments"] == "null"
        assert "expected a JSON object" in messages[-1]["content"]
        assert "secret-raw" not in messages[-1]["content"]
        return httpx.Response(200, json={"choices": [{"message": {"content": "done"}}]})

    store = SqliteAgentStore(tmp_path / "args.db")
    await store.setup()
    events = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        loop = create_harness_loop(model=OpenAICompatibleChatModel(client=client), tools=[HostTool("tool", args_schema=Empty, coroutine=tool)], checkpointer=store)
        result = await loop.ainvoke({"messages": [HumanMessage(content="go")]}, {"configurable": {"thread_id": "t"}}, event_sink=events.append)
    assert hits == 0 and count == 2 and result["messages"][-1].content == "done"
    assert any(e.type == EventType.TOOL_ERROR for e in events)


class Legacy(ChatModelBase):
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        return AIMessage(content="legacy")


async def test_legacy_sync_none_stream_fallback_and_iterator(tmp_path):
    store = SqliteAgentStore(tmp_path / "legacy.db")
    await store.setup()
    loop = create_harness_loop(model=Legacy(), checkpointer=store)
    token = set_stream_sink(lambda text: None)
    try:
        events = [e async for e in loop.astream_events({"messages": [HumanMessage(content="hi")]}, {"configurable": {"thread_id": "t"}}, buffer_size=1)]
    finally:
        reset_stream_sink(token)
    assert [e.type for e in events] == [EventType.RUN_START, EventType.MODEL_START, EventType.MODEL_END, EventType.RUN_END]


async def test_iterator_early_close_with_full_queue_does_not_deadlock(tmp_path):
    store = SqliteAgentStore(tmp_path / "close.db")
    await store.setup()
    loop = create_harness_loop(model=Legacy(), checkpointer=store)
    async with aclosing(loop.astream_events({"messages": [HumanMessage(content="hi")]}, {"configurable": {"thread_id": "t"}}, buffer_size=1)) as iterator:
        assert (await anext(iterator)).type == EventType.RUN_START
        await asyncio.sleep(0.03)
        await asyncio.wait_for(iterator.aclose(), 1)


async def test_cancel_inflight_native_stream_closes_without_replay(tmp_path):
    started = asyncio.Event()
    closed = asyncio.Event()
    calls = 0

    class Hanging(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield frame({"content": "start"})
            started.set()
            await asyncio.Future()

        async def aclose(self):
            closed.set()

    def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=Hanging())

    store = SqliteAgentStore(tmp_path / "cancel.db")
    await store.setup()
    events = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        loop = create_harness_loop(model=OpenAICompatibleChatModel(client=client, stream=True), checkpointer=store)
        task = asyncio.create_task(loop.ainvoke({"messages": [HumanMessage(content="hi")]}, {"configurable": {"thread_id": "c"}}, event_sink=events.append))
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert closed.is_set() and calls == 1
    assert events[-2].type == EventType.MODEL_CANCELLED and events[-1].type == EventType.RUN_CANCELLED
    assert await store.load_latest("c") is None


def test_duplicate_tool_names_direct_loop_rejected():
    with pytest.raises(ValueError, match="Duplicate tool names"):
        create_harness_loop(model=Legacy(), checkpointer=object(), tools=[HostTool("same"), HostTool("same")])


async def test_real_http_eof_after_output_is_unknown():
    async with loopback([frame({"content": "partial"})]) as (base_url, seen):
        with pytest.raises(ModelStreamError, match="missing_terminal_event") as exc:
            await OpenAICompatibleChatModel(base_url=base_url, stream=True, trust_env=False).ainvoke([HumanMessage(content="hi")])
    assert exc.value.upstream_result_unknown and len(seen) == 1


@pytest.mark.parametrize("status,unknown", [(401, False), (408, True), (500, True), (503, True)])
async def test_http_status_rejections_do_not_replay(status, unknown):
    hits = 0

    def handler(request):
        nonlocal hits
        hits += 1
        return httpx.Response(status, text="upstream secret")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ModelStreamError) as exc:
            await OpenAICompatibleChatModel(client=client, stream=True).ainvoke([HumanMessage(content="hi")])
    assert hits == 1 and exc.value.http_status == status and exc.value.upstream_result_unknown == unknown
    assert "secret" not in str(exc.value)


async def test_concurrent_run_identity_and_failed_observer_isolation(tmp_path):
    store = SqliteAgentStore(tmp_path / "parallel.db")
    await store.setup()
    loop = create_harness_loop(model=Legacy(), checkpointer=store)
    a, b = [], []

    async def broken(event):
        a.append(event)
        raise RuntimeError("observer failed")

    one, two = await asyncio.gather(
        loop.ainvoke({"messages": [HumanMessage(content="private-a")]}, {"configurable": {"thread_id": "a"}}, event_sink=broken),
        loop.ainvoke({"messages": [HumanMessage(content="private-b")]}, {"configurable": {"thread_id": "b"}}, event_sink=b.append),
    )
    assert one["messages"][-1].content == two["messages"][-1].content == "legacy"
    assert len(a) == 1 and b[-1].type == EventType.RUN_END
    assert {e.run_id for e in a}.isdisjoint({e.run_id for e in b})


async def test_iterator_propagates_run_error_without_exception_data(tmp_path):
    class Fail(Legacy):
        async def ainvoke(self, messages):
            raise RuntimeError("private model failure")

    store = SqliteAgentStore(tmp_path / "fail.db")
    await store.setup()
    loop = create_harness_loop(model=Fail(), checkpointer=store)
    events = []
    with pytest.raises(RuntimeError, match="private model failure"):
        async for event in loop.astream_events({"messages": [HumanMessage(content="hi")]}, {"configurable": {"thread_id": "err"}}):
            events.append(event)
    assert [e.type for e in events] == [EventType.RUN_START, EventType.MODEL_START, EventType.MODEL_ERROR, EventType.RUN_ERROR]
    assert "private" not in json.dumps([asdict(e) for e in events])


async def test_custom_stream_missing_message_is_not_replayed(tmp_path):
    calls = 0

    class Broken(Legacy):
        async def astream(self, messages):
            return None

        async def ainvoke(self, messages):
            nonlocal calls
            calls += 1
            return AIMessage(content="fallback")

    store = SqliteAgentStore(tmp_path / "broken.db")
    await store.setup()
    loop = create_harness_loop(model=Broken(), checkpointer=store)
    token = set_stream_sink(lambda text: None)
    try:
        with pytest.raises(TypeError, match="no message"):
            await loop.ainvoke({"messages": [HumanMessage(content="hi")]}, {"configurable": {"thread_id": "broken"}})
    finally:
        reset_stream_sink(token)
    assert calls == 0


async def test_abort_signal_checked_between_frames(tmp_path):
    class Abort:
        aborted = False

        def check(self):
            if self.aborted:
                raise asyncio.CancelledError()

    abort = Abort()
    calls = 0
    collected = []
    body = frame({"content": "first"}) + frame({"content": "second"}, "stop") + DONE

    def handler(request):
        nonlocal calls
        calls += 1
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=body)

    def sink(text):
        collected.append(text)
        abort.aborted = True

    store = SqliteAgentStore(tmp_path / "abort.db")
    await store.setup()
    tok = set_stream_sink(sink)
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            loop = create_harness_loop(model=OpenAICompatibleChatModel(client=client, stream=True), checkpointer=store)
            with pytest.raises(asyncio.CancelledError):
                await loop.ainvoke({"messages": [HumanMessage(content="hi")]}, {"configurable": {"thread_id": "abort"}}, abort_signal=abort)
    finally:
        reset_stream_sink(tok)
    assert collected == ["first"] and calls == 1 and await store.load_latest("abort") is None
