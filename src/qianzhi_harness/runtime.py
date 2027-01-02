"""SDK high-level runtime helpers: OpenAI-compatible model adapter, budget guard, and loop factory."""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import Awaitable, Callable, Sequence
from inspect import iscoroutine, iscoroutinefunction
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx

from qianzhi_harness.dispatch import _mask_dispatch
from qianzhi_harness.context_window import (
    ContextWindowMiddleware, ContextWindowPolicy, ContextWindowReport, ScopedMemory,
)
from qianzhi_harness.context_offload import ToolResultOffloadMiddleware
from qianzhi_harness.memory_retrieval import MemoryRetrievalMiddleware
from qianzhi_harness.gateway import GatewaySettlementPolicy
from qianzhi_harness.engine import (
    AgentLoop,
    AIMessage,
    BaseMessage,
    ChatModelBase,
    HarnessHook,
    HumanMessage,
    LoopRequest,
    Middleware,
    ModelOutcome,
    SystemMessage,
    build_agent_loop,
    to_openai_messages,
    to_openai_tool,
)
from qianzhi_harness.engine.streaming import check_stream_abort, emit_delta, emit_reasoning_delta
from qianzhi_harness.harness import (
    ContextMiddleware,
    PatchToolCallsMiddleware,
    SummarizationMiddleware,
    action_fingerprint,
    budget_exhausted_notice,
    classify_task,
    detect_stagnation,
    plan_step_budget,
    wrap_up_nudge,
)
from qianzhi_harness.harness.stack import build_harness_stack
from qianzhi_harness.profiles import ConstraintProfile, ToolBudgetCapMiddleware, resolve_profile

__all__ = [
    "BudgetGuardMiddleware",
    "ModelStreamError",
    "ModelResponseError",
    "OpenAICompatibleChatModel",
    "create_harness_loop",
]

_RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
_PRE_DISPATCH_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
RetryPolicy = Literal["legacy", "pre_dispatch_only"]


def _safe_retry_delay(attempt: int) -> float:
    return min(0.25 * (2 ** min(attempt, 5)), 5.0)


def _pre_dispatch_confirmed(client: httpx.AsyncClient, response_started: bool) -> bool:
    # HTTPX invokes response hooks before returning the Response to this
    # adapter. A hook can raise a connect-class error even after dispatch.
    # Custom request hooks are also opaque. Fail closed rather than replay.
    return not response_started and not any(client.event_hooks.values())


class ModelResponseError(RuntimeError):
    """Explicit non-stream completion failure; never replay automatically.

    Reported usage is retained only when it is a complete, consistent observation.
    No provider body, arguments, URL or secret is exposed in the exception text.
    """

    def __init__(self, code: str, *, finish_reason: str | None = None,
                 usage_metadata: dict[str, int] | None = None, idempotency_key: str | None = None):
        super().__init__(f"Model response failed: {code}; upstream request may have executed")
        self.code = code
        self.finish_reason = finish_reason
        self.usage_metadata = usage_metadata
        self.idempotency_key = idempotency_key
        self.upstream_result_unknown = True


class ModelStreamError(RuntimeError):
    """Incomplete/invalid upstream stream. The request may have executed upstream.

    Error codes are fixed and intentionally contain no upstream payload or URL.
    Do not automatically replay this class: output or usage may have been billed.
    """

    def __init__(self, code: str, *, upstream_result_unknown: bool = True, http_status: int | None = None):
        suffix = "; upstream result may be unknown" if upstream_result_unknown else ""
        super().__init__(f"Model stream failed: {code}{suffix}")
        self.code = code
        self.upstream_result_unknown = upstream_result_unknown
        self.http_status = http_status
        self.idempotency_key: str | None = None


_MAX_STREAM_BYTES = 16 * 1024 * 1024
_MAX_EVENT_BYTES = 1024 * 1024
_MAX_TOOL_CALLS = 256


def _strict_json(text: str | bytes) -> Any:
    def object_pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError("duplicate JSON key")
            out[key] = value
        return out

    def constant(_value):
        raise ValueError("non-JSON numeric constant")

    result = json.loads(text, object_pairs_hook=object_pairs, parse_constant=constant)
    # Reject numbers that Python converts to non-finite floats, and escaped
    # lone surrogates that cannot be represented in UTF-8 wire messages.
    json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8", errors="strict")
    return result


def _identity_json(response: httpx.Response) -> bool:
    return (response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() == "application/json"
            and response.headers.get("Content-Encoding", "identity").strip().lower() in ("", "identity"))


async def _bounded_body(response: httpx.Response, limit: int, key: str | None) -> bytes:
    declared = response.headers.get("Content-Length")
    if declared is not None and (not declared.isascii() or not declared.isdecimal() or len(declared) > 20 or int(declared) > limit):
        raise ModelResponseError("gateway_body_size_limit", idempotency_key=key)
    contents = bytearray()
    async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
        check_stream_abort()
        if len(contents) + len(chunk) > limit:
            raise ModelResponseError("gateway_body_size_limit", idempotency_key=key)
        contents.extend(chunk)
    if declared is not None and len(contents) != int(declared):
        raise ModelResponseError("gateway_body_length_mismatch", idempotency_key=key)
    return bytes(contents)

async def _sse_data(response: httpx.Response):
    """Yield complete SSE data events, with strict UTF-8 and bounded buffering."""
    pending = bytearray()
    data: list[str] = []
    event_bytes = 0
    total_bytes = 0
    skip_lf = False
    first_line = True
    async for chunk in response.aiter_bytes():
        check_stream_abort()
        total_bytes += len(chunk)
        if total_bytes > _MAX_STREAM_BYTES:
            raise ModelStreamError("stream_size_limit")
        if skip_lf and chunk:
            if chunk.startswith(b"\n"):
                chunk = chunk[1:]
            skip_lf = False
        pending.extend(chunk)
        while True:
            match = re.search(rb"[\r\n]", pending)
            if match is None:
                if len(pending) + event_bytes > _MAX_EVENT_BYTES:
                    raise ModelStreamError("event_size_limit")
                break
            index = match.start()
            raw = bytes(pending[:index])
            separator = pending[index]
            del pending[:index + 1]
            if separator == 13:
                if pending.startswith(b"\n"):
                    del pending[:1]
                elif not pending:
                    skip_lf = True
            event_bytes += len(raw) + 1
            if event_bytes > _MAX_EVENT_BYTES:
                raise ModelStreamError("event_size_limit")
            try:
                line = raw.decode("utf-8-sig" if first_line else "utf-8", errors="strict")
            except UnicodeDecodeError:
                raise ModelStreamError("invalid_utf8") from None
            first_line = False
            if not line:
                if data:
                    yield "\n".join(data)
                data = []
                event_bytes = 0
                continue
            if line.startswith(":"):
                continue
            field, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if field == "event" and value == "error":
                raise ModelStreamError("provider_error_event")
            if field == "data":
                data.append(value)
    if pending or data:
        raise ModelStreamError("truncated_event")


class _StreamAccumulator:
    def __init__(self) -> None:
        self.content: list[str] = []
        self.calls: dict[int, dict[str, str]] = {}
        self.finish: str | None = None
        self.usage: dict[str, int] | None = None
        self.done = False

    async def accept(self, raw: str) -> None:
        if self.done:
            raise ModelStreamError("event_after_done")
        if raw.strip() == "[DONE]":
            self.done = True
            return
        try:
            frame = _strict_json(raw)
        except (ValueError, RecursionError):
            raise ModelStreamError("invalid_frame_json") from None
        if not isinstance(frame, dict) or frame.get("error") is not None:
            raise ModelStreamError("provider_error_frame")
        choices = frame.get("choices")
        if not isinstance(choices, list) or len(choices) > 1:
            raise ModelStreamError("invalid_choices")
        if choices:
            choice = choices[0]
            if not isinstance(choice, dict) or type(choice.get("index")) is not int or choice["index"] != 0:
                raise ModelStreamError("invalid_choice_index")
            if self.finish is not None:
                raise ModelStreamError("choice_after_finish")
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                raise ModelStreamError("invalid_delta")
            if delta.get("role") not in (None, "assistant") or delta.get("function_call") is not None:
                raise ModelStreamError("unsupported_delta")
            text = delta.get("content")
            reasoning = delta.get("reasoning_content")
            if text is not None and not isinstance(text, str):
                raise ModelStreamError("invalid_content_delta")
            if reasoning is not None and not isinstance(reasoning, str):
                raise ModelStreamError("invalid_reasoning_delta")
            tools = delta.get("tool_calls")
            if tools is not None:
                if not isinstance(tools, list):
                    raise ModelStreamError("invalid_tool_delta")
                for call in tools:
                    self._tool_delta(call)
            finish = choice.get("finish_reason")
            if finish is not None:
                if finish not in ("stop", "tool_calls"):
                    raise ModelStreamError("incomplete_finish")
                self.finish = finish
            if text:
                self.content.append(text)
                await emit_delta(text)
            if reasoning:
                await emit_reasoning_delta(reasoning)
        if frame.get("usage") is not None:
            usage = frame["usage"]
            if self.finish is None or self.usage is not None or not isinstance(usage, dict):
                raise ModelStreamError("invalid_usage_frame")
            names = ("prompt_tokens", "completion_tokens", "total_tokens")
            if any(type(usage.get(name)) is not int or usage[name] < 0 for name in names):
                raise ModelStreamError("invalid_usage_counts")
            if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
                raise ModelStreamError("inconsistent_usage_counts")
            self.usage = dict(zip(("input_tokens", "output_tokens", "total_tokens"), (usage[n] for n in names)))
        elif not choices:
            raise ModelStreamError("empty_frame")

    def _tool_delta(self, call: Any) -> None:
        if not isinstance(call, dict) or type(call.get("index")) is not int:
            raise ModelStreamError("invalid_tool_index")
        index = call["index"]
        if not 0 <= index < _MAX_TOOL_CALLS:
            raise ModelStreamError("tool_index_limit")
        if call.get("type") not in (None, "function"):
            raise ModelStreamError("unsupported_tool_type")
        function = call.get("function")
        if function is None:
            function = {}
        if not isinstance(function, dict):
            raise ModelStreamError("invalid_function_delta")
        partial = self.calls.setdefault(index, {"id": "", "name": "", "arguments": ""})
        for field, fragment in (("id", call.get("id")), ("name", function.get("name")), ("arguments", function.get("arguments"))):
            if fragment is not None:
                if not isinstance(fragment, str):
                    raise ModelStreamError("invalid_tool_fragment")
                limit = _MAX_EVENT_BYTES if field == "arguments" else 4096
                if len(partial[field]) + len(fragment) > limit:
                    raise ModelStreamError("tool_fragment_size_limit")
                partial[field] += fragment

    def complete(self) -> AIMessage:
        if not self.done or self.finish is None:
            raise ModelStreamError("missing_terminal_event")
        if bool(self.calls) != (self.finish == "tool_calls"):
            raise ModelStreamError("inconsistent_tool_finish")
        if set(self.calls) != set(range(len(self.calls))):
            raise ModelStreamError("missing_tool_index")
        tool_calls = []
        ids = set()
        for i in range(len(self.calls)):
            call = self.calls[i]
            if not call["id"] or not call["name"] or call["id"] in ids:
                raise ModelStreamError("invalid_tool_identity")
            ids.add(call["id"])
            try:
                args = _strict_json(call["arguments"])
            except (ValueError, RecursionError):
                raise ModelStreamError("invalid_tool_arguments") from None
            if not isinstance(args, dict):
                raise ModelStreamError("invalid_tool_arguments")
            tool_calls.append({"id": call["id"], "name": call["name"], "args": args})
        return AIMessage(content="".join(self.content), tool_calls=tool_calls, usage_metadata=self.usage,
                         response_metadata={"finish_reason": self.finish})



class OpenAICompatibleChatModel(ChatModelBase):
    """Async OpenAI-compatible chat model adapter (Ollama / ZhiShu LiteLLM / cloud APIs).

    Default legacy retries preserve historical behavior. For consequential or
    metered calls, select retry_policy="pre_dispatch_only": retries only when
    the HTTPX transport reports a connection/pool establishment failure before
    a response starts. This is not proof of upstream billing or exactly-once.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434/v1",
        model: str = "qwen2.5-coder:14b",
        api_key: str = "ollama",
        timeout: float = 60.0,
        max_retries: int = 2,
        temperature: float = 0.0,
        tools: Sequence[Any] = (),
        client: httpx.AsyncClient | None = None,
        stream: bool = False,
        stream_usage: bool = True,
        trust_env: bool = True,
        retry_policy: RetryPolicy = "legacy",
        max_output_tokens: int | None = None,
        idempotency_key_factory: Callable[[], str] | None = None,
        require_finish_reason: bool = False,
        require_request_linked_identity: bool = False,
        gateway_settlement: GatewaySettlementPolicy | None = None,
    ) -> None:
        if retry_policy not in ("legacy", "pre_dispatch_only"):
            raise ValueError("Unknown model retry policy")
        if retry_policy == "pre_dispatch_only" and (type(max_retries) is not int or max_retries < 0):
            raise ValueError("pre_dispatch_only requires a non-negative integer max_retries")
        if max_output_tokens is not None and (type(max_output_tokens) is not int or max_output_tokens < 1):
            raise ValueError("max_output_tokens must be a positive integer")
        if idempotency_key_factory is not None and (
            not callable(idempotency_key_factory) or iscoroutinefunction(idempotency_key_factory)
            or retry_policy != "pre_dispatch_only"
        ):
            raise ValueError("idempotency_key_factory requires pre_dispatch_only and a synchronous callable")
        if type(require_finish_reason) is not bool:
            raise ValueError("require_finish_reason must be bool")
        if type(require_request_linked_identity) is not bool:
            raise ValueError("require_request_linked_identity must be bool")
        if require_request_linked_identity and (
            retry_policy != "pre_dispatch_only" or idempotency_key_factory is None
            or not require_finish_reason or stream
        ):
            raise ValueError("Request-linked identity requires non-streaming, strict finish, and a safe idempotency key")
        if gateway_settlement is not None:
            if type(gateway_settlement) is not GatewaySettlementPolicy:
                raise ValueError("Expected explicit GatewaySettlementPolicy")
            if (not require_request_linked_identity or type(max_output_tokens) is not int
                    or not 1 <= max_output_tokens <= gateway_settlement.max_context_tokens
                    or type(api_key) is not str or not api_key
                    or not api_key.isascii() or any(c.isspace() for c in api_key)
                    or trust_env is not False
                    or type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0):
                raise ValueError("Gateway settlement requires request-linked identity, bearer and bounded budgets")
            endpoint = urlsplit(base_url)
            if (any(ord(c) < 33 or ord(c) == 127 for c in base_url)
                    or endpoint.scheme not in ("http", "https") or not endpoint.hostname
                    or endpoint.username is not None or endpoint.password is not None
                    or endpoint.query or endpoint.fragment
                    or (endpoint.scheme == "http" and endpoint.hostname not in ("127.0.0.1", "::1"))):
                raise ValueError("Gateway settlement requires HTTPS or loopback HTTP, without URI credentials/query")
        self.gateway_settlement = gateway_settlement
        self.require_request_linked_identity = require_request_linked_identity
        self.max_output_tokens = max_output_tokens
        self.idempotency_key_factory = idempotency_key_factory
        self.require_finish_reason = require_finish_reason
        self.retry_policy = retry_policy
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.temperature = temperature
        self._tools = tuple(tools)
        self._client = client
        self.stream_enabled = stream
        self.stream_usage = stream_usage
        self.trust_env = trust_env

    def bind_tools(self, tools: Sequence[Any]) -> OpenAICompatibleChatModel:
        return OpenAICompatibleChatModel(
            base_url=self.base_url,
            model=self.model,
            api_key=self.api_key,
            timeout=self.timeout,
            max_retries=self.max_retries,
            temperature=self.temperature,
            tools=tuple(tools),
            client=self._client,
            stream=self.stream_enabled,
            stream_usage=self.stream_usage,
            trust_env=self.trust_env,
            retry_policy=self.retry_policy,
            max_output_tokens=self.max_output_tokens,
            idempotency_key_factory=self.idempotency_key_factory,
            require_finish_reason=self.require_finish_reason,
            require_request_linked_identity=self.require_request_linked_identity,
            gateway_settlement=self.gateway_settlement,
        )

    def _request_headers(self) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        if self.idempotency_key_factory is not None:
            # A host-supplied identifier callback is not a provider receipt observer.
            with _mask_dispatch():
                key = self.idempotency_key_factory()
            if iscoroutine(key):
                key.close()
            if type(key) is not str or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", key):
                raise ValueError("Invalid model idempotency key")
            headers["Idempotency-Key"] = key
        return headers

    def _body(self, messages: list[BaseMessage]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": to_openai_messages(messages),
            "temperature": self.temperature,
        }
        if self.max_output_tokens is not None:
            body["max_tokens"] = self.max_output_tokens
        if self._tools:
            body["tools"] = [to_openai_tool(t) for t in self._tools]
        return body

    async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
        if self.stream_enabled:
            return await self.astream(messages)
        body = self._body(messages)
        headers = self._request_headers()
        url = f"{self.base_url}/chat/completions"
        if self.gateway_settlement is not None:
            headers["Accept-Encoding"] = "identity"

        owns_client = self._client is None
        client = self._client or httpx.AsyncClient(timeout=self.timeout, trust_env=self.trust_env)
        try:
            if self.retry_policy == "pre_dispatch_only":
                if self.gateway_settlement is None:
                    return await self._invoke_pre_dispatch_only(client, url, body, headers)
                started = asyncio.get_running_loop().time()
                # Bound the complete opt-in logical call, including safe connection
                # retries and receipt lookup. Cancellation from the caller remains
                # cancellation; only this deadline produces an unknown outcome.
                try:
                    async with asyncio.timeout(self.timeout):
                        message = await self._invoke_pre_dispatch_only(client, url, body, headers)
                        await self._verify_gateway_settlement(
                            client, url.removesuffix("/chat/completions"), body["model"],
                            headers, message, self.timeout - (asyncio.get_running_loop().time() - started))
                        return message
                except TimeoutError:
                    raise ModelResponseError("gateway_call_deadline", idempotency_key=headers.get("Idempotency-Key")) from None
            for attempt in range(self.max_retries + 1):
                check_stream_abort()
                try:
                    resp = await client.post(url, json=body, headers=headers)
                except (httpx.TimeoutException, httpx.ConnectError):
                    if attempt >= self.max_retries:
                        raise
                    await asyncio.sleep(0.25 * (2**attempt))
                    continue
                if resp.status_code in _RETRYABLE_STATUS and attempt < self.max_retries:
                    retry_after = resp.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else 0.25 * (2**attempt)
                    await asyncio.sleep(min(delay, 5.0))
                    continue
                resp.raise_for_status()
                return self._parse_http_response(resp, headers)
            raise RuntimeError("Exhausted model retries")
        finally:
            if owns_client:
                await client.aclose()

    async def _invoke_pre_dispatch_only(
        self, client: httpx.AsyncClient, url: str, body: dict[str, Any], headers: dict[str, str],
    ) -> AIMessage:
        for attempt in range(self.max_retries + 1):
            check_stream_abort()
            response_started = False
            request = client.build_request("POST", url, json=body, headers=headers)
            try:
                # Do not allow a client redirect/auth challenge to issue a
                # second request behind the SDK retry policy. Explicit headers
                # (including the configured API key) remain in use.
                response = await client.send(request, stream=True, follow_redirects=False, auth=None)
                response_started = True
                try:
                    if self.gateway_settlement is not None:
                        # Settlement requires a complete, ordinary HTTP 200 body.
                        # HTTPX considers other 2xx responses successful, including 206.
                        if response.status_code != 200 or "Content-Range" in response.headers:
                            raise ModelResponseError("gateway_completion_status", idempotency_key=headers.get("Idempotency-Key"))
                        if not _identity_json(response):
                            raise ModelResponseError("invalid_gateway_completion_encoding", idempotency_key=headers.get("Idempotency-Key"))
                        raw = await _bounded_body(response, self.gateway_settlement.max_response_bytes, headers.get("Idempotency-Key"))
                        return self._parse_http_response(response, headers, raw=raw)
                    response.raise_for_status()
                    await response.aread()
                    return self._parse_http_response(response, headers)
                finally:
                    await response.aclose()
            except _PRE_DISPATCH_ERRORS:
                # Do not expose a misleading connection-establishment error
                # if a response was observed or event hooks obscure the phase.
                if not _pre_dispatch_confirmed(client, response_started):
                    if self.gateway_settlement is not None:
                        raise ModelResponseError("gateway_completion_unconfirmed", idempotency_key=headers.get("Idempotency-Key")) from None
                    raise httpx.RequestError(
                        "Request phase uncertain; upstream result may be unknown",
                        request=request,
                    ) from None
                if attempt >= self.max_retries:
                    if self.gateway_settlement is not None:
                        raise ModelResponseError("gateway_completion_unconfirmed", idempotency_key=headers.get("Idempotency-Key")) from None
                    raise
                check_stream_abort()
                await asyncio.sleep(_safe_retry_delay(attempt))
            except httpx.HTTPError:
                # No provider payload or URL is returned and no ambiguous POST is retried.
                if self.gateway_settlement is not None:
                    raise ModelResponseError("gateway_completion_unconfirmed", idempotency_key=headers.get("Idempotency-Key")) from None
                raise
        raise RuntimeError("Exhausted model retries")

    async def _verify_gateway_settlement(self, client: httpx.AsyncClient, base: str,
                                         model: str, headers: dict[str, str],
                                         message: AIMessage, remaining: float) -> None:
        policy = self.gateway_settlement
        key = headers.get("Idempotency-Key")
        usage = message.usage_metadata

        def fail(code: str) -> None:
            raise ModelResponseError(code, usage_metadata=usage, idempotency_key=key)

        if not policy or not key or not usage or remaining <= 0:
            fail("gateway_receipt_unconfirmed")
        names = ("input_tokens", "output_tokens", "total_tokens")
        if (not all(type(usage.get(n)) is int and 0 <= usage[n] <= policy.max_context_tokens for n in names)
                or usage["input_tokens"] + usage["output_tokens"] != usage["total_tokens"]
                or usage["output_tokens"] > self.max_output_tokens):
            fail("gateway_receipt_usage_unconfirmed")
        check_stream_abort()
        budget = min(policy.lookup_timeout, remaining)
        try:
            async with asyncio.timeout(budget):
                request = client.build_request(
                    "GET", f"{base}/requests/{key}",
                    headers={"Authorization": headers["Authorization"], "Accept": "application/json",
                             "Accept-Encoding": "identity"}, timeout=budget)
                # A receipt lookup is read-only, never a second business dispatch.
                request.headers.pop("Idempotency-Key", None)
                receipt = await client.send(request, stream=True, follow_redirects=False, auth=None)
                try:
                    if receipt.status_code != 200 or "Content-Range" in receipt.headers or not _identity_json(receipt):
                        fail("gateway_receipt_unavailable")
                    raw = await _bounded_body(receipt, 256 * 1024, key)
                    try:
                        data = _strict_json(raw)
                    except (ValueError, RecursionError):
                        fail("gateway_receipt_invalid")
                    if not policy.match(data, request_id=key, model=model, usage=usage,
                                        max_output_tokens=self.max_output_tokens):
                        fail("gateway_receipt_mismatch")
                finally:
                    await receipt.aclose()
        except ModelResponseError:
            raise
        except Exception:
            # Opaque transport/hooks cannot prove settlement; never leak their payload.
            fail("gateway_receipt_unconfirmed")
        check_stream_abort()
        # Sanitized internal ledger observation, never a provider invoice or
        # monetary settlement claim; raw receipt/key identity is not returned.
        message.response_metadata["gateway_ledger"] = "settled"

    async def astream(self, messages: list[BaseMessage]) -> AIMessage:
        """Explicit SSE invocation; separate text/reasoning sinks and strict tool assembly.

        Legacy mode retries connection failures and explicit 429 responses.
        The opt-in pre_dispatch_only policy retries connection/pool establishment
        failures before response headers, never HTTP statuses. Any other
        transport exception may leave the upstream result unknown.
        A provider must send finish_reason and [DONE]; terminal usage is optional.
        Injected clients retain their own proxy/TLS policy (trust_env only applies
        to internally constructed clients).
        """
        if self.require_request_linked_identity:
            raise ValueError("Request-linked completion identity does not support streaming")
        body = {**self._body(messages), "stream": True}
        if self.stream_usage:
            body["stream_options"] = {"include_usage": True}
        headers = {**self._request_headers(), "Accept": "text/event-stream", "Accept-Encoding": "identity"}
        owns_client = self._client is None
        client = self._client or httpx.AsyncClient(timeout=self.timeout, trust_env=self.trust_env)
        safe = self.retry_policy == "pre_dispatch_only"
        # Prevent client-level redirect or challenge/response replays in safe
        # mode. Custom transports/hooks must honor the same phase contract.
        request_options = {"follow_redirects": False, "auth": None} if safe else {}
        connection_errors = _PRE_DISPATCH_ERRORS if safe else (httpx.ConnectError, httpx.ConnectTimeout)
        try:
            for attempt in range(self.max_retries + 1):
                check_stream_abort()
                response_started = False
                retry_delay = None
                try:
                    async with client.stream("POST", f"{self.base_url}/chat/completions", json=body,
                                             headers=headers, **request_options) as response:
                        response_started = True
                        if not safe and response.status_code == 429 and attempt < self.max_retries:
                            retry = response.headers.get("Retry-After")
                            retry_delay = min(float(retry) if retry and retry.isdigit() else 0.25 * (2**attempt), 5.0)
                        else:
                            if response.status_code not in range(200, 300):
                                known_rejection = response.status_code in (400, 401, 403, 404, 413, 415, 422, 429)
                                raise ModelStreamError("upstream_http_failure", upstream_result_unknown=not known_rejection,
                                                       http_status=response.status_code)
                            if response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "text/event-stream":
                                raise ModelStreamError("unexpected_content_type")
                            if response.headers.get("Content-Encoding", "identity").strip().lower() != "identity":
                                raise ModelStreamError("unsupported_content_encoding")
                            result = _StreamAccumulator()
                            async for raw in _sse_data(response):
                                check_stream_abort()
                                await result.accept(raw)
                                if result.done:
                                    # DONE is an explicit protocol terminal; do not wait for the server to close.
                                    check_stream_abort()
                                    message = result.complete()
                                    if "Idempotency-Key" in headers:
                                        message.response_metadata["idempotency_key"] = headers["Idempotency-Key"]
                                    return message
                            raise ModelStreamError("missing_terminal_event")
                except connection_errors:
                    if response_started or (safe and not _pre_dispatch_confirmed(client, response_started)):
                        raise ModelStreamError("stream_transport_failure") from None
                    if attempt >= self.max_retries:
                        raise ModelStreamError("connection_failure", upstream_result_unknown=False) from None
                    retry_delay = _safe_retry_delay(attempt) if safe else 0.25 * (2**attempt)
                except httpx.RequestError:
                    raise ModelStreamError("stream_transport_failure") from None
                if retry_delay is not None:
                    if safe:
                        check_stream_abort()
                    await asyncio.sleep(min(retry_delay, 5.0))
                    continue
            raise ModelStreamError("retries_exhausted")
        except ModelStreamError as exc:
            exc.idempotency_key = headers.get("Idempotency-Key")
            raise
        finally:
            if owns_client:
                await client.aclose()

    def _parse_http_response(self, response: httpx.Response, headers: dict[str, str], *, raw: bytes | None = None) -> AIMessage:
        key = headers.get("Idempotency-Key")
        try:
            data = _strict_json(response.content if raw is None else raw)
        except (ValueError, RecursionError):
            raise ModelResponseError("invalid_response_json", idempotency_key=key) from None
        if self.require_request_linked_identity:
            # This is an opt-in gateway wire contract, not a billing receipt.
            # Validate linkage *before* parsing or attributing any usage or tool.
            if (not key or response.headers.get_list("X-Request-Id") != [key]
                    or not isinstance(data, dict) or data.get("id") != "chatcmpl-" + key
                    or data.get("object") != "chat.completion" or data.get("model") != self.model):
                raise ModelResponseError("unconfirmed_response_identity", idempotency_key=key)
        return self._parse_response(data, require_finish_reason=self.require_finish_reason, idempotency_key=key)

    @staticmethod
    def _parse_response(data: Any, *, require_finish_reason: bool = False,
                        idempotency_key: str | None = None) -> AIMessage:
        usage_raw = data.get("usage") if isinstance(data, dict) else None
        usage = None
        names = ("prompt_tokens", "completion_tokens", "total_tokens")
        if isinstance(usage_raw, dict) and all(
            type(usage_raw.get(n)) is int and 0 <= usage_raw[n] <= 2**63 - 1 for n in names
        ):
            if usage_raw["prompt_tokens"] + usage_raw["completion_tokens"] == usage_raw["total_tokens"]:
                usage = dict(zip(("input_tokens", "output_tokens", "total_tokens"), (usage_raw[n] for n in names)))
        def fail(code: str, finish: str | None = None) -> None:
            raise ModelResponseError(code, finish_reason=finish, usage_metadata=usage, idempotency_key=idempotency_key)
        if not isinstance(data, dict) or data.get("error") is not None:
            fail("provider_error_response")
        choices = data.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            fail("invalid_choices")
        choice = choices[0]
        if require_finish_reason and "index" in choice and (type(choice["index"]) is not int or choice["index"] != 0):
            fail("invalid_choice_index")
        finish = choice.get("finish_reason")
        if "finish_reason" in choice or require_finish_reason:
            if finish not in ("stop", "tool_calls"):
                fail("incomplete_finish", finish if finish in ("length", "content_filter", "function_call") else None)
        msg = choice.get("message")
        if not isinstance(msg, dict):
            fail("invalid_message")
        if require_finish_reason:
            if msg.get("role") not in (None, "assistant") or msg.get("function_call") is not None:
                fail("unsupported_message", finish)
            if msg.get("content") is not None and not isinstance(msg["content"], str):
                fail("invalid_content", finish)
        raw_calls = msg.get("tool_calls")
        if raw_calls is not None and not isinstance(raw_calls, list):
            fail("invalid_tool_calls", finish)
        if (finish == "stop" and raw_calls) or (finish == "tool_calls" and not raw_calls):
            fail("inconsistent_tool_finish", finish)
        if require_finish_reason and raw_calls is not None and len(raw_calls) > _MAX_TOOL_CALLS:
            fail("tool_call_limit", finish)
        tool_calls: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for tc in raw_calls or []:
            if not isinstance(tc, dict) or not isinstance(tc.get("function"), dict):
                fail("invalid_tool_call", finish)
            fn = tc["function"]
            if require_finish_reason:
                call_id, name = tc.get("id"), fn.get("name")
                if tc.get("type") not in (None, "function"):
                    fail("unsupported_tool_type", finish)
                if (type(call_id) is not str or not call_id or call_id in seen_ids
                        or type(name) is not str or not name):
                    fail("invalid_tool_identity", finish)
                seen_ids.add(call_id)
            raw_args = fn.get("arguments")
            try:
                parsed = _strict_json(raw_args) if isinstance(raw_args, str) else raw_args
            except (ValueError, RecursionError):
                parsed = None
            if require_finish_reason and not isinstance(parsed, dict):
                fail("invalid_tool_arguments", finish)
            # Never map malformed/non-object arguments to an executable empty object.
            # A fixed JSON-null sentinel also avoids leaking raw upstream arguments.
            args = parsed if isinstance(parsed, dict) else "null"
            tool_calls.append({"id": tc.get("id") or "", "name": fn.get("name") or "", "args": args})
        metadata: dict[str, Any] = {}
        if finish is not None:
            metadata["finish_reason"] = finish
        if idempotency_key is not None:
            metadata["idempotency_key"] = idempotency_key
        return AIMessage(content=str(msg.get("content") or ""), tool_calls=tool_calls, usage_metadata=usage, response_metadata=metadata)


class BudgetGuardMiddleware(Middleware):
    """Deterministic step budget + repeat/oscillation stagnation guard."""

    name = "budget_guard"
    harness_layer = "structure"

    def __init__(self, *, max_steps: int = 12, task_class: str | None = None,
                 trusted_context_nudges: bool = False) -> None:
        if type(trusted_context_nudges) is not bool:
            raise TypeError("trusted_context_nudges must be bool")
        self.max_steps = max(1, int(max_steps))
        self.task_class = task_class
        self.trusted_context_nudges = trusted_context_nudges

    async def awrap_model_call(
        self,
        request: LoopRequest,
        handler: Callable[[LoopRequest], Awaitable[Any]],
    ) -> Any:
        state = request.state
        used = int(state.get("qianzhi_model_calls") or 0)
        tclass = self.task_class or classify_task([getattr(t, "name", "") for t in request.tools])
        budget = plan_step_budget(task_class=tclass, max_steps=self.max_steps)
        progress = budget.at(used)

        # Collect fingerprints of recent assistant tool calls to detect loops
        fps: list[str] = []
        for m in request.messages:
            for tc in getattr(m, "tool_calls", None) or ():
                fps.append(action_fingerprint(str(tc.get("name") or ""), tc.get("args") or {}))
        stagnation = detect_stagnation(fps)

        if stagnation.action == "stop":
            return ModelOutcome(
                message=AIMessage(content=f"已触发停滞熔断：{stagnation.detail}。停止重复调用并交付当前已知结果。"),
                state={"qianzhi_model_calls": used + 1, "qianzhi_stopped_reason": "stagnation"},
            )
        if progress.exhausted:
            return ModelOutcome(
                message=AIMessage(content=budget_exhausted_notice(progress)),
                state={"qianzhi_model_calls": used + 1, "qianzhi_stopped_reason": "budget_exhausted"},
            )

        messages = list(request.messages)
        nudge = None
        if stagnation.action == "nudge":
            nudge = f"检测到可能空转（{stagnation.detail}）。请更换参数、换工具或直接收尾。"
        elif progress.should_wrap_up:
            nudge = wrap_up_nudge(progress)

        if nudge is not None:
            if self.trusted_context_nudges:
                # This is trusted SDK guidance, not a user turn. The strict
                # context plan must preserve the most recent actual task.
                messages.insert(0, SystemMessage(content=nudge))
            else:
                messages.append(HumanMessage(content=nudge))

        result = await handler(request.override(messages=messages))
        msg = result.message if isinstance(result, ModelOutcome) else result
        extra = dict(result.state) if isinstance(result, ModelOutcome) else {}
        extra["qianzhi_model_calls"] = used + 1
        return ModelOutcome(message=msg, state=extra)


def create_harness_loop(
    *,
    model: ChatModelBase,
    tools: Sequence[Any] = (),
    system_prompt: str | None = None,
    checkpointer: Any,
    max_steps: int = 12,
    max_tool_chars: int = 8000,
    max_input_tokens: int = 24000,
    memory: str = "",
    skills: dict[str, str] | None = None,
    profile: ConstraintProfile = "balanced",
    soft_tool_errors: bool | None = None,
    strict_tool_batches: bool = False,
    extra_hooks: Sequence[HarnessHook] = (),
    extra_middleware: Sequence[Middleware] = (),
    context_policy: ContextWindowPolicy | None = None,
    scoped_memory: ScopedMemory | None = None,
    context_report_sink: Callable[[ContextWindowReport], None] | None = None,
    tool_offload: ToolResultOffloadMiddleware | None = None,
    memory_retrieval: MemoryRetrievalMiddleware | None = None,
) -> AgentLoop:
    """Assemble the canonical 5-layer Qianzhi Harness stack and return an executable AgentLoop.

    Context components are opt-in and bound to a host-selected thread. The
    canonical factory always offloads before retrieval and runs the final
    strict context guard after both. These components also accept legacy
    explicit extra_middleware installation, with the same safety checks.
    """
    if tool_offload is not None and type(tool_offload) is not ToolResultOffloadMiddleware:
        raise TypeError("Expected ToolResultOffloadMiddleware")
    if memory_retrieval is not None and type(memory_retrieval) is not MemoryRetrievalMiddleware:
        raise TypeError("Expected MemoryRetrievalMiddleware")
    offload_layers = tuple(m for m in extra_middleware if isinstance(m, ToolResultOffloadMiddleware))
    retrieval_layers = tuple(m for m in extra_middleware if isinstance(m, MemoryRetrievalMiddleware))
    if len(offload_layers) + int(tool_offload is not None) > 1 or len(retrieval_layers) + int(memory_retrieval is not None) > 1:
        raise ValueError("Duplicate context offload or memory retrieval middleware")
    tool_offload = tool_offload or (offload_layers[0] if offload_layers else None)
    memory_retrieval = memory_retrieval or (retrieval_layers[0] if retrieval_layers else None)
    extra_middleware = tuple(m for m in extra_middleware
                             if not isinstance(m, (ToolResultOffloadMiddleware, MemoryRetrievalMiddleware)))
    if (tool_offload is not None or memory_retrieval is not None) and context_policy is None:
        raise ValueError("Offload and memory retrieval require explicit strict context_policy")
    if memory_retrieval is not None and scoped_memory is not None:
        raise ValueError("Choose scoped bulk memory or query retrieval, not both")
    if tool_offload is not None:
        memory_binding = memory_retrieval.binding if memory_retrieval is not None else scoped_memory
        if memory_binding is not None and tool_offload.binding.thread_id != memory_binding.thread_id:
            raise ValueError("Context components must share the same host thread binding")
    p = resolve_profile(profile)
    strict_context = None
    if context_policy is not None:
        strict_context = ContextWindowMiddleware(
            context_policy, scoped_memory=scoped_memory, report_sink=context_report_sink,
        )
        context_policy.validate_model_output_limit(model)
        # The final budget includes exactly the tools exposed by AgentLoop.
        # Clear any stale provider binding even on a tool-free run.
        model = model.bind_tools(())
        context_policy.validate_model_output_limit(model)
        hooks: list[Any] = [
            ContextMiddleware(memory=memory, skills=skills, max_tool_chars=0),
            *extra_hooks,
        ]
    else:
        if scoped_memory is not None or context_report_sink is not None:
            raise ValueError("Scoped memory and report sink require explicit context_policy")
        hooks = [
            PatchToolCallsMiddleware(),
            ContextMiddleware(memory=memory, skills=skills, max_tool_chars=max_tool_chars),
            SummarizationMiddleware(max_input_tokens=max_input_tokens),
            *extra_hooks,
        ]
    middleware: list[Any] = [BudgetGuardMiddleware(max_steps=max_steps, trusted_context_nudges=strict_context is not None)]
    if p.max_visible_tools is not None:
        middleware.append(ToolBudgetCapMiddleware(max_visible_tools=p.max_visible_tools))
    middleware.extend(extra_middleware)
    if tool_offload is not None:
        middleware.append(tool_offload)
    if memory_retrieval is not None:
        middleware.append(memory_retrieval)
    stack = build_harness_stack(hooks=hooks, middleware=middleware)
    return build_agent_loop(
        model=model,
        tools=tools,
        system_prompt=system_prompt,
        # Run the policy after middleware/tool narrowing on the provider view.
        middleware=(*stack.middleware, strict_context) if strict_context is not None else stack.middleware,
        hooks=stack.hooks,
        checkpointer=checkpointer,
        soft_tool_errors=p.soft_tool_errors if soft_tool_errors is None else soft_tool_errors,
        strict_tool_batches=strict_tool_batches,
    )
