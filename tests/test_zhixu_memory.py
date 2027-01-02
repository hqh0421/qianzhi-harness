"""Zhixu strict context adapter contract tests; no real network."""
from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
from copy import deepcopy

import httpx
import pytest

from qianzhi_harness.context_window import MemoryScope
from qianzhi_harness.memory_retrieval import MemoryRetrievalError
from qianzhi_harness.zhixu_memory import ZhixuMemoryRetriever

SCOPE = MemoryScope("tenant-a", "user-a", "collection-a")
EPISODE = "7ba2414b-6fdf-4ce8-8e69-a128a79d407e"
QUERY = "synthetic UPS warranty"
FACT = "SYNTHETIC FIXTURE: UPS warranty lasts 24 months."
KEY = secrets.token_urlsafe(18)


class RawStream(httpx.AsyncByteStream):
    def __init__(self, *chunks):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


def envelope(trace_id, query=QUERY):
    anchor = {"filename": "synthetic.txt", "object_key": "do-not-project", "pages": [1], "boxes": []}
    identity = {
        "tenant": SCOPE.tenant_id, "dataset": "engineering", "visibility": "shared",
        "episode_id": EPISODE, "chunk_id": EPISODE + "#0",
        "text_sha256": hashlib.sha256(FACT.encode()).hexdigest(),
    }
    block = {
        **identity, "text": FACT, "score": 0.75, "anchor": anchor, "truncated": False, "source": "vector",
    }
    citation = {**identity, "n": 1, "anchor": anchor, "quote": FACT.rstrip(".")}
    return {
        "trace_id": trace_id, "error": None,
        "data": {
            "query": query, "mode": "key", "tenant": SCOPE.tenant_id,
            "dataset": "engineering", "visibility": "shared",
            "dataset_scope": "pg-registered-v1", "evidence_scope": "pg-current-chunk-v1",
            "blocks": [block], "citations": [citation],
            "usage": {"blocks": 1, "chars": len(FACT), "est_tokens": 25, "budget": 1000, "dropped": 0},
            "sufficient": True, "reason": "ok",
            "evidence_trace": {"trace_id": trace_id, "status": "context_only", "cited_ns": [], "reason": "ok"},
        },
    }


def response(request, value=None, *, status=200, headers=None, raw=None):
    trace_id = request.headers["x-trace-id"]
    if raw is None:
        raw = json.dumps(value if value is not None else envelope(trace_id)).encode()
    meta = {
        "content-type": "application/json", "cache-control": "no-store", "x-trace-id": trace_id,
        **(headers or {}),
    }
    return httpx.Response(status, headers=meta, stream=RawStream(raw))


def retriever(handler, **kwargs):
    return ZhixuMemoryRetriever(
        SCOPE, base_url=kwargs.pop("base_url", "http://127.0.0.1:1"), api_key=KEY,
        dataset="engineering", principal_labels=("owner:alice",),
        transport=httpx.MockTransport(handler), **kwargs,
    )


async def test_exact_host_scope_request_current_evidence_and_no_object_key_projection():
    sent = []

    async def handler(request):
        sent.append(request)
        assert str(request.url) == "http://127.0.0.1:1/v1/context"
        assert request.headers["x-api-key"] == KEY and request.headers["accept-encoding"] == "identity"
        assert json.loads(request.content) == {
            "query": QUERY, "tenant": SCOPE.tenant_id,
            "principal": {"tenant": SCOPE.tenant_id, "labels": ["owner:alice"]},
            "filters": {"dataset": "engineering", "visibility": "shared"},
            "require_dataset_scope": True, "token_budget": 1000, "top_k": 2,
        }
        return response(request)

    adapter = retriever(handler)
    for _ in range(2):
        records = await adapter.search(SCOPE, QUERY, limit=2)
        assert len(records) == 1 and records[0].scope == SCOPE
        assert records[0].key == EPISODE + "#0"
        record = json.loads(records[0].text)
        assert record["text"] == FACT and record["episode_id"] == EPISODE
        assert record["filename"] == "synthetic.txt" and record["pages"] == [1]
        assert record["trace_id"] == sent[-1].headers["x-trace-id"]
        assert "object_key" not in record and "do-not-project" not in records[0].text
        assert KEY not in records[0].text and KEY not in repr(adapter)
    assert sent[0].headers["x-trace-id"] != sent[1].headers["x-trace-id"]
    with pytest.raises(MemoryRetrievalError, match="scope mismatch"):
        await adapter.search(MemoryScope("tenant-b", "user-a", "collection-a"), QUERY, limit=2)
    assert len(sent) == 2


@pytest.mark.parametrize("invalid", [
    "legacy", "tenant", "dataset", "visibility", "query", "envelope_trace", "header_trace",
    "missing_cache", "citation", "digest", "wrong_episode", "duplicate", "score", "usage",
    "inconsistent_sufficiency", "unsupported_source", "error_envelope", "quote",
])
async def test_reject_unproven_scope_or_forged_evidence_without_retry(invalid):
    calls = 0

    async def handler(request):
        nonlocal calls
        calls += 1
        value = envelope(request.headers["x-trace-id"])
        data = value["data"]
        headers = {}
        if invalid == "legacy":
            data.pop("evidence_scope")
        elif invalid in ("tenant", "dataset", "visibility", "query"):
            data[invalid] = "different"
        elif invalid == "envelope_trace":
            value["trace_id"] = "old-trace"
        elif invalid == "header_trace":
            headers["x-trace-id"] = "old-trace"
        elif invalid == "missing_cache":
            headers["cache-control"] = "public"
        elif invalid == "citation":
            data["citations"][0]["n"] = 2
        elif invalid == "digest":
            data["blocks"][0]["text"] = "forged content"
        elif invalid == "wrong_episode":
            data["blocks"][0]["episode_id"] = "wrong"
        elif invalid == "duplicate":
            data["blocks"].append(deepcopy(data["blocks"][0]))
            extra = deepcopy(data["citations"][0])
            extra["n"] = 2
            data["citations"].append(extra)
            data["usage"]["blocks"] = 2
        elif invalid == "score":
            data["blocks"][0]["score"] = True
        elif invalid == "usage":
            data["usage"]["chars"] += 1
        elif invalid == "inconsistent_sufficiency":
            data["sufficient"] = False
        elif invalid == "unsupported_source":
            data["blocks"][0]["source"] = "graph"
        elif invalid == "error_envelope":
            value["error"] = {"code": "failed", "message": KEY}
        elif invalid == "quote":
            data["citations"][0]["quote"] = "unsupported quote"
        return response(request, value, headers=headers)

    with pytest.raises(MemoryRetrievalError) as exc:
        await retriever(handler).search(SCOPE, QUERY, limit=3)
    assert calls == 1 and KEY not in str(exc.value) and FACT not in str(exc.value)


@pytest.mark.parametrize("kind", ["no_evidence", "low_score"])
async def test_honest_insufficient_evidence_does_not_inject_weak_results(kind):
    async def handler(request):
        value = envelope(request.headers["x-trace-id"])
        data = value["data"]
        if kind == "no_evidence":
            data["blocks"] = []
            data["citations"] = []
            data["usage"].update(blocks=0, chars=0, est_tokens=0)
        data["sufficient"] = False
        data["reason"] = kind
        data["evidence_trace"].update(status="insufficient", reason=kind)
        return response(request, value)

    assert await retriever(handler).search(SCOPE, QUERY, limit=2) == ()


@pytest.mark.parametrize("kind", ["http_error", "redirect", "compressed", "bad_media", "oversize", "duplicate_json"])
async def test_transport_and_byte_limits_do_not_follow_redirect_or_expose_errors(kind):
    calls = 0

    async def handler(request):
        nonlocal calls
        calls += 1
        if kind == "http_error":
            return response(request, status=403, raw=KEY.encode())
        if kind == "redirect":
            return response(request, status=302, headers={"location": "https://example.invalid/secret"})
        if kind == "compressed":
            return response(request, headers={"content-encoding": "gzip"})
        if kind == "bad_media":
            return response(request, headers={"content-type": "text/html"})
        if kind == "oversize":
            return response(request, raw=b"x" * 2048)
        return response(request, raw=b'{"data":{},"data":{},"error":null}')

    with pytest.raises(MemoryRetrievalError) as exc:
        await retriever(handler, max_response_bytes=1024).search(SCOPE, QUERY, limit=2)
    assert calls == 1 and KEY not in str(exc.value)


@pytest.mark.parametrize("origin", [
    "http://remote.invalid", "ftp://remote.invalid", "https://u:p@host.invalid",
    "https://host.invalid/path", "https://host.invalid?key=x", "https://host.invalid#f",
    "https://host.invalid:0", "https://host.invalid:invalid", "https://host.invalid\\path",
])
def test_invalid_or_implicit_cleartext_origin_refused(origin):
    with pytest.raises(ValueError, match="trusted HTTPS origin"):
        retriever(lambda request: pytest.fail("No transport"), base_url=origin)


async def test_cancelled_transport_not_retried_or_silently_recovered():
    started = asyncio.Event()
    calls = 0

    async def handler(request):
        nonlocal calls
        calls += 1
        started.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(retriever(handler).search(SCOPE, QUERY, limit=1))
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls == 1


async def test_timeout_is_fail_closed():
    calls = 0

    async def handler(request):
        nonlocal calls
        calls += 1
        await asyncio.Event().wait()

    with pytest.raises(MemoryRetrievalError):
        await retriever(handler, timeout=0.05).search(SCOPE, QUERY, limit=1)
    assert calls == 1
