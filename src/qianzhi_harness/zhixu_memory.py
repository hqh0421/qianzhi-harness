"""Optional read-only Zhixu context adapter for explicitly authorized scopes.

Requires the strict PG-current-chunk context contract. Legacy engines that
ignore require_dataset_scope are refused, never silently accepted or queried
through a fallback. The host owns credential storage, tenant/collection
mapping, principal-label authorization and the trusted service endpoint.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from math import isfinite
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import httpx

from qianzhi_harness.context_window import MemoryRecord, MemoryScope
from qianzhi_harness.memory_retrieval import MemoryRetrievalError

__all__ = ["ZhixuMemoryRetriever"]

_DATASET = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
_LABEL = re.compile(r"[A-Za-z0-9_.@/-]+(?::[A-Za-z0-9_.@/-]+)?\Z")
_TRACE = re.compile(r"[A-Za-z0-9_.:-]{1,64}\Z")
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_REASONS = {"ok", "no_evidence", "low_score", "budget_truncated"}
_SCOPE_MARKER = "pg-registered-v1"
_EVIDENCE_MARKER = "pg-current-chunk-v1"


def _bounded_int(value: Any, lo: int, hi: int) -> bool:
    return type(value) is int and lo <= value <= hi


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("Duplicate response JSON member")
        obj[key] = value
    return obj


def _reject_constant(_value):
    raise ValueError("Non-finite JSON number")


def _trusted_origin(base_url: str, allow_plain_http: bool) -> str:
    try:
        if type(base_url) is not str or not base_url or base_url.strip() != base_url:
            raise ValueError
        url = urlsplit(base_url)
        if (
            url.scheme not in ("https", "http")
            or not url.hostname or url.username is not None or url.password is not None
            or url.path not in ("", "/") or url.query or url.fragment
            or url.port == 0
            or any(ord(c) < 33 or ord(c) == 127 for c in base_url)
            or "\\" in base_url or "%" in url.netloc
        ):
            raise ValueError
        if url.scheme == "http" and url.hostname not in ("127.0.0.1", "::1") and not allow_plain_http:
            raise ValueError
        return f"{url.scheme}://{url.netloc}"
    except (ValueError, UnicodeError):
        raise ValueError("Supply a trusted HTTPS origin (loopback HTTP allowed)") from None


def _uuid(value: Any) -> bool:
    if type(value) is not str:
        return False
    try:
        return str(UUID(value)) == value
    except ValueError:
        return False


class ZhixuMemoryRetriever:
    """Host-bound MemoryRetriever backed by strict authenticated Zhixu REST.

    The adapter never asks the model for a URL, key, tenant, dataset or labels.
    Use MemoryRetrievalMiddleware's per-step host authorizer to enforce current
    identity/permissions, because the API's machine key is not human auth.
    No implicit retries, proxy environment, redirects or response decompression.
    A plain-text network origin requires explicit allow_plain_http=True from the
    trusted host. A transport override is for host-controlled transports/tests.
    """

    def __init__(
        self, scope: MemoryScope, *, base_url: str, api_key: str,
        dataset: str, principal_labels: tuple[str, ...] = (),
        visibility: str = "shared", token_budget: int = 1000,
        max_results: int = 12, max_response_bytes: int = 256 * 1024,
        timeout: float = 5.0, allow_plain_http: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if type(scope) is not MemoryScope or type(allow_plain_http) is not bool:
            raise TypeError("Expected host MemoryScope and explicit HTTP policy")
        if (
            type(api_key) is not str or not 1 <= len(api_key) <= 512
            or any(not 33 <= ord(char) <= 126 for char in api_key)
        ):
            raise ValueError("Invalid Zhixu engine credential")
        if type(dataset) is not str or not _DATASET.fullmatch(dataset):
            raise ValueError("Require an explicit Zhixu dataset")
        if type(principal_labels) is not tuple or len(principal_labels) > 64:
            raise ValueError("Require bounded trusted principal labels")
        if any(type(label) is not str or not 1 <= len(label) <= 128 or not _LABEL.fullmatch(label)
               for label in principal_labels) or len(set(principal_labels)) != len(principal_labels):
            raise ValueError("Invalid principal labels")
        if visibility not in ("shared", "private") or (visibility == "private" and not principal_labels):
            raise ValueError("Require authorized explicit visibility")
        if (
            not _bounded_int(token_budget, 100, 20000)
            or not _bounded_int(max_results, 1, 50)
            or not _bounded_int(max_response_bytes, 1024, 4 * 1024 * 1024)
            or type(timeout) not in (int, float) or not 0 < timeout <= 60
        ):
            raise ValueError("Invalid Zhixu retrieval limits")
        self.scope = scope
        self._origin = _trusted_origin(base_url, allow_plain_http)
        self._api_key = api_key
        self.dataset = dataset
        self.principal_labels = principal_labels
        self.visibility = visibility
        self.token_budget = token_budget
        self.max_results = max_results
        self.max_response_bytes = max_response_bytes
        self.timeout = timeout
        self._transport = transport

    async def _request(self, query: str, top_k: int) -> dict:
        request_trace_id = uuid4().hex
        body = {
            "query": query,
            "tenant": self.scope.tenant_id,
            "principal": {"tenant": self.scope.tenant_id, "labels": list(self.principal_labels)},
            "filters": {"dataset": self.dataset, "visibility": self.visibility},
            "require_dataset_scope": True,
            "token_budget": self.token_budget,
            "top_k": top_k,
        }
        async with asyncio.timeout(self.timeout):
            async with httpx.AsyncClient(
                transport=self._transport,
                timeout=self.timeout, trust_env=False, follow_redirects=False,
            ) as client, client.stream(
                "POST", f"{self._origin}/v1/context",
                headers={
                    "X-API-Key": self._api_key, "Accept": "application/json",
                    "Accept-Encoding": "identity", "X-Trace-Id": request_trace_id,
                },
                json=body,
            ) as response:
                if response.headers.get("x-trace-id") != request_trace_id:
                    raise MemoryRetrievalError("Zhixu response correlation mismatch")
                if response.status_code != 200:
                    raise MemoryRetrievalError("Zhixu context request refused")
                cache = response.headers.get("cache-control", "").lower()
                if "no-store" not in {part.strip() for part in cache.split(",")}:
                    raise MemoryRetrievalError("Zhixu strict context cache policy missing")
                if response.headers.get("content-encoding", "identity").lower() != "identity":
                    raise MemoryRetrievalError("Zhixu compressed response refused")
                media = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if media != "application/json":
                    raise MemoryRetrievalError("Zhixu context response must be JSON")
                length = response.headers.get("content-length")
                if length is not None and (
                    not length.isascii() or not length.isdigit()
                    or len(length) > 10 or int(length) > self.max_response_bytes
                ):
                    raise MemoryRetrievalError("Zhixu response exceeds byte limit")
                raw = bytearray()
                async for part in response.aiter_raw():
                    if len(raw) + len(part) > self.max_response_bytes:
                        raise MemoryRetrievalError("Zhixu response exceeds byte limit")
                    raw.extend(part)
        if length is not None and int(length) != len(raw):
            raise MemoryRetrievalError("Zhixu response length mismatch")
        result = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                            parse_constant=_reject_constant)
        if type(result) is not dict or result.get("trace_id") != request_trace_id:
            raise MemoryRetrievalError("Invalid Zhixu context envelope")
        return result

    def _identity_matches(self, row: dict, text_digest: str, episode: str, chunk: str) -> bool:
        return (
            row.get("tenant") == self.scope.tenant_id
            and row.get("dataset") == self.dataset
            and row.get("visibility") == self.visibility
            and row.get("episode_id") == episode
            and row.get("chunk_id") == chunk
            and row.get("text_sha256") == text_digest
        )

    def _validate(self, envelope: dict, query: str, top_k: int) -> tuple[MemoryRecord, ...]:
        data = envelope.get("data")
        trace_id = envelope.get("trace_id")
        if (
            envelope.get("error", False) is not None or type(data) is not dict
            or type(trace_id) is not str or not _TRACE.fullmatch(trace_id)
            or data.get("query") != query or data.get("mode") != "key"
            or data.get("tenant") != self.scope.tenant_id or data.get("dataset") != self.dataset
            or data.get("visibility") != self.visibility
            or data.get("dataset_scope") != _SCOPE_MARKER or data.get("evidence_scope") != _EVIDENCE_MARKER
        ):
            raise MemoryRetrievalError("Zhixu strict current scope not verified")
        blocks = data.get("blocks")
        citations = data.get("citations")
        sufficient = data.get("sufficient")
        reason = data.get("reason")
        trace = data.get("evidence_trace")
        usage = data.get("usage")
        if (
            type(blocks) is not list or type(citations) is not list
            or len(blocks) != len(citations) or len(blocks) > top_k
            or type(sufficient) is not bool or type(reason) is not str or reason not in _REASONS
            or type(trace) is not dict or trace.get("trace_id") != trace_id
            or trace.get("reason") != reason or trace.get("cited_ns") != []
            or trace.get("status") != ("context_only" if sufficient else "insufficient")
            or type(usage) is not dict or type(usage.get("blocks")) is not int
            or usage["blocks"] != len(blocks) or usage.get("budget") != self.token_budget
            or not _bounded_int(usage.get("est_tokens"), 0, self.token_budget)
            or not _bounded_int(usage.get("dropped"), 0, 100000)
            or not _bounded_int(usage.get("chars"), 0, self.max_response_bytes)
            or (sufficient and (not blocks or reason not in ("ok", "budget_truncated")))
            or (not sufficient and reason not in ("no_evidence", "low_score"))
            or (reason == "no_evidence" and blocks)
        ):
            raise MemoryRetrievalError("Zhixu context evidence metadata invalid")
        records: list[MemoryRecord] = []
        seen: set[str] = set()
        used_chars = 0
        for index, (block, citation) in enumerate(zip(blocks, citations, strict=True), 1):
            if type(block) is not dict or type(citation) is not dict:
                raise MemoryRetrievalError("Invalid Zhixu evidence record")
            chunk = block.get("chunk_id")
            episode = block.get("episode_id")
            text = block.get("text")
            anchor = block.get("anchor")
            quote = citation.get("quote")
            score = block.get("score")
            digest = block.get("text_sha256")
            if (
                not _uuid(episode)
                or type(chunk) is not str or not re.fullmatch(re.escape(episode) + r"#[0-9]+", chunk)
                or not 1 <= len(chunk) <= 128
                or chunk in seen or type(text) is not str or not text.strip()
                or type(digest) is not str or not _SHA.fullmatch(digest)
                or hashlib.sha256(text.encode("utf-8")).hexdigest() != digest
                or not self._identity_matches(block, digest, episode, chunk)
                or not self._identity_matches(citation, digest, episode, chunk)
                or type(citation.get("n")) is not int or citation["n"] != index
                or type(anchor) is not dict or anchor != citation.get("anchor")
                or type(quote) is not str or not quote or len(quote) > 80 or quote not in text
                or type(score) not in (float, int) or not isfinite(score)
                or block.get("source") != "vector" or type(block.get("truncated")) is not bool
            ):
                raise MemoryRetrievalError("Zhixu citation identity or digest mismatch")
            filename = anchor.get("filename")
            pages = anchor.get("pages")
            if (
                type(filename) is not str or len(filename) > 512
                or type(pages) is not list or len(pages) > 512
                or any(not _bounded_int(page, 0, 1000000) for page in pages)
            ):
                raise MemoryRetrievalError("Invalid Zhixu source locator")
            used_chars += len(text)
            seen.add(chunk)
            # Do not project storage object keys, pre-signed URLs, raw vectors,
            # ACL labels or undisclosed transport metadata into the main model.
            reference = json.dumps(
                {
                    "source": "zhixu_context",
                    "citation": index,
                    "trace_id": trace_id,
                    "episode_id": episode,
                    "chunk_id": chunk,
                    "text_sha256": digest,
                    "filename": filename,
                    "pages": pages,
                    "quote": quote,
                    "text": text,
                    "truncated": block["truncated"],
                },
                ensure_ascii=False, separators=(",", ":"), allow_nan=False,
            )
            records.append(MemoryRecord(self.scope, chunk, reference))
        if used_chars != usage["chars"]:
            raise MemoryRetrievalError("Zhixu context usage mismatch")
        # Insufficient retrieval is not permission to expose weak evidence.
        return tuple(records) if sufficient else ()

    async def search(self, scope: MemoryScope, query: str, *, limit: int) -> tuple[MemoryRecord, ...]:
        if type(scope) is not MemoryScope or scope != self.scope:
            raise MemoryRetrievalError("Zhixu retrieval scope mismatch")
        if not _bounded_int(limit, 1, 256):
            raise MemoryRetrievalError("Invalid Zhixu result limit")
        try:
            if type(query) is not str or not query.strip() or len(query.encode("utf-8")) > 65536:
                raise MemoryRetrievalError("Invalid Zhixu query")
            top_k = min(limit, self.max_results)
            try:
                envelope = await self._request(query, top_k)
            except Exception:  # noqa: BLE001 - transport errors may carry secrets
                raise MemoryRetrievalError("Zhixu context request failed") from None
            return self._validate(envelope, query, top_k)
        except asyncio.CancelledError:
            raise
        except MemoryRetrievalError:
            raise
        except Exception:  # noqa: BLE001 - Do not leak credentials, URLs, body or transport diagnostics.
            raise MemoryRetrievalError("Zhixu retrieval failed") from None
