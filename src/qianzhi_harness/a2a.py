"""Optional, host-configured Agent2Agent 1.0 integration.

Uses the official a2a-sdk; no protocol implementation is embedded here.
Client support: unary JSON-RPC text messages, tasks, get, cancel and returned
artifacts. Optional scoped durable client receipts. Streaming, push notifications, attachment dereferencing and remote
server deployment are intentionally not supported by this P0 adapter.
"""

from __future__ import annotations

import asyncio
import hmac
import inspect
import ipaddress
import json
import math
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlsplit

import httpx

from qianzhi_harness.engine.sqlite_connection import sqlite_connection
from qianzhi_harness.engine.sqlite_setup import setup_sqlite_schema

try:
    from a2a.auth.user import User
    from a2a.client import ClientConfig, ClientFactory
    from a2a.client.card_resolver import parse_agent_card
    from a2a.helpers import new_text_message, new_text_part
    from a2a.server.agent_execution import AgentExecutor
    from a2a.server.context import ServerCallContext
    from a2a.server.request_handlers import DefaultRequestHandler
    from a2a.server.routes import ServerCallContextBuilder, create_agent_card_routes, create_jsonrpc_routes
    from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
    from a2a.types import a2a_pb2 as proto
    from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH
    from starlette.applications import Starlette
    from starlette.responses import PlainTextResponse
except ImportError as exc:
    raise ImportError("A2A integration requires qianzhi-harness[a2a]") from exc

__all__ = ["A2AClient", "A2ADurableTaskStore", "A2AError", "A2AOutcomeUnknown", "A2APeer", "create_local_a2a_app"]

_MAX_TEXT_BYTES = 32 * 1024
_MAX_RPC_BYTES = 512 * 1024


class A2AError(RuntimeError):
    """Local policy or peer protocol error; does not expose credentials."""


class A2AOutcomeUnknown(A2AError):
    """A submitted send/cancel might have had an effect; never auto-retry."""


def _bounds(value: float) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("timeout must be finite and positive")


def _loopback(ip: str | None) -> bool:
    try:
        return ipaddress.ip_address(ip or "").is_loopback
    except ValueError:
        return False


def _url(value: str, allow_loopback_http: bool) -> httpx.URL:
    try:
        parsed = urlsplit(value)
        url = httpx.URL(value)
    except (ValueError, httpx.InvalidURL) as exc:
        raise ValueError("Invalid fixed A2A endpoint") from exc
    if (
        not parsed.hostname or parsed.username is not None or parsed.password is not None
        or parsed.query or parsed.fragment or "?" in value or "#" in value
        or not parsed.path or not parsed.path.startswith("/")
        or "%2f" in parsed.path.lower() or "\\" in value
    ):
        raise ValueError("A2A endpoint must be an absolute URL without credentials, query or fragment")
    if parsed.scheme == "https":
        return url
    if parsed.scheme == "http" and allow_loopback_http and _loopback(parsed.hostname):
        return url
    raise ValueError("A2A requires HTTPS, except explicitly allowed literal loopback HTTP")


def _token(value: str) -> None:
    if not isinstance(value, str) or len(value) < 16 or len(value) > 512 or any(
        not 33 <= ord(char) <= 126 for char in value
    ):
        raise ValueError("A2A requires an explicit host-owned bearer token")


@dataclass(frozen=True)
class A2APeer:
    """Trusted host configuration. Never construct this from model output."""

    endpoint: str
    expected_name: str
    expected_version: str
    expected_skill: str
    bearer_token: str = field(repr=False)
    allow_loopback_http: bool = False
    timeout_s: float = 30.0
    signature_verifier: Callable[[Any], None] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        _url(self.endpoint, self.allow_loopback_http)
        _token(self.bearer_token)
        _bounds(self.timeout_s)
        if not all(isinstance(i, str) and i.strip() for i in (
            self.expected_name, self.expected_version, self.expected_skill
        )):
            raise ValueError("Expected agent name, version and skill are required")
        if self.signature_verifier is not None and not callable(self.signature_verifier):
            raise TypeError("signature_verifier must be callable")


_TASK_SCHEMA = """
CREATE TABLE IF NOT EXISTS qianzhi_a2a_task_ownership_v1 (
    binding TEXT NOT NULL,
    task_id TEXT NOT NULL,
    context_id TEXT NOT NULL,
    receipt_mac TEXT NOT NULL,
    PRIMARY KEY (binding, task_id)
);
"""


def _task_identity(value: str) -> str:
    if (type(value) is not str or not value or len(value.encode("utf-8")) > 1024
            or any(ord(c) < 32 or ord(c) == 127 for c in value)):
        raise ValueError("Invalid A2A task or context identity")
    return value


@dataclass(frozen=True)
class A2ADurableTaskStore:
    """Opt-in SQLite client receipts, not a remote task execution store.

    The trusted host supplies an authenticated scope and a stable private
    secret (at least 32 random bytes). The binding includes the exact peer
    endpoint, identity, skill and credential using HMAC; neither the bearer
    nor the secret nor the raw host scope is written to the database. Only
    validated task/context IDs learned from a send are persisted with a receipt MAC. The host
    must protect the database file and secret, and choose scopes itself.
    Rotating the credential or secret deliberately prevents old receipt use.
    This does not resume a lost send, authenticate the server or persist its
    execution; the peer still decides whether a task exists and is authorized.
    """

    path: Path
    scope: str = field(repr=False)
    scope_secret: bytes = field(repr=False)

    def __post_init__(self) -> None:
        path = Path(self.path)
        if str(path) == ":memory:":
            raise ValueError("Durable A2A ownership requires a persistent database path")
        object.__setattr__(self, "path", path.resolve())
        if (type(self.scope) is not str or not self.scope.strip() or len(self.scope.encode("utf-8")) > 256
                or any(ord(c) < 32 or ord(c) == 127 for c in self.scope)):
            raise ValueError("Explicit bounded host scope required")
        if type(self.scope_secret) is not bytes or not 32 <= len(self.scope_secret) <= 128:
            raise ValueError("Host scope secret must be 32-128 bytes")

    def _binding(self, peer: A2APeer) -> str:
        identity = json.dumps([
            "qianzhi-a2a-ownership-v1", self.scope,
            str(_url(peer.endpoint, peer.allow_loopback_http)),
            peer.expected_name, peer.expected_version, peer.expected_skill,
            peer.bearer_token,
        ], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return hmac.digest(self.scope_secret, identity, "sha256").hex()

    def _receipt_mac(self, binding: str, task_id: str, context_id: str) -> str:
        receipt = json.dumps(["qianzhi-a2a-receipt-v1", binding, task_id, context_id],
                             ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return hmac.digest(self.scope_secret, receipt, "sha256").hex()

    async def _initialize(self) -> None:
        await setup_sqlite_schema(self.path, _TASK_SCHEMA)

    async def _record(self, binding: str, task_id: str, context_id: str) -> None:
        task_id, context_id = _task_identity(task_id), _task_identity(context_id)
        async with sqlite_connection(self.path, timeout=0.5) as db:
            await db.execute(
                "INSERT OR IGNORE INTO qianzhi_a2a_task_ownership_v1 VALUES (?, ?, ?, ?)",
                (binding, task_id, context_id, self._receipt_mac(binding, task_id, context_id)),
            )
            async with db.execute(
                "SELECT context_id, receipt_mac FROM qianzhi_a2a_task_ownership_v1 WHERE binding = ? AND task_id = ?",
                (binding, task_id),
            ) as cursor:
                row = await cursor.fetchone()
            if (row is None or row[0] != context_id or not isinstance(row[1], str)
                    or not hmac.compare_digest(row[1], self._receipt_mac(binding, task_id, context_id))):
                raise A2AError("Conflicting A2A task identity")
            await db.commit()

    async def _context(self, binding: str, task_id: str) -> str | None:
        _task_identity(task_id)
        async with sqlite_connection(self.path, timeout=0.5) as db, db.execute(
            "SELECT context_id, receipt_mac FROM qianzhi_a2a_task_ownership_v1 WHERE binding = ? AND task_id = ?",
            (binding, task_id),
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            return None
        context_id = _task_identity(row[0])
        if not isinstance(row[1], str) or not hmac.compare_digest(
            row[1], self._receipt_mac(binding, task_id, context_id)
        ):
            raise A2AError("A2A task receipt integrity failed")
        return context_id


class _BoundedStream(httpx.AsyncByteStream):
    def __init__(self, stream: httpx.AsyncByteStream):
        self.stream = stream

    async def __aiter__(self):
        size = 0
        async for item in self.stream:
            size += len(item)
            if size > _MAX_RPC_BYTES:
                raise A2AError("A2A response exceeds the configured size bound")
            yield item

    async def aclose(self) -> None:
        await self.stream.aclose()


class _PinnedTransport(httpx.AsyncBaseTransport):
    """Pin every outgoing method/URL, not merely the initial card fetch."""

    def __init__(self, endpoint: httpx.URL, card_url: httpx.URL, token: str):
        self.endpoint = endpoint
        self.card_url = card_url
        self.token = token
        self.inner = httpx.AsyncHTTPTransport(retries=0, trust_env=False)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        card_request = request.method == "GET" and request.url == self.card_url
        rpc_request = request.method == "POST" and request.url == self.endpoint
        if not (card_request or rpc_request):
            raise A2AError("A2A request does not match the host-configured endpoint")
        # No ambient/proxy credentials, never send bearer on card discovery.
        for key in ("authorization", "proxy-authorization", "cookie"):
            request.headers.pop(key, None)
        request.headers["accept-encoding"] = "identity"
        if rpc_request:
            request.headers["authorization"] = f"Bearer {self.token}"
        response = await self.inner.handle_async_request(request)
        if (
            300 <= response.status_code < 400
            or response.headers.get("content-encoding", "identity").lower() != "identity"
        ):
            await response.aclose()
            raise A2AError("A2A redirects or compressed responses are not allowed")
        response.stream = _BoundedStream(response.stream)
        return response

    async def aclose(self) -> None:
        await self.inner.aclose()


class A2AClient:
    """Context-managed, unary A2A SDK client pinned to one trusted peer.

    Task IDs are tracked within this client session by default. An optional
    host-scoped SQLite receipt store restores ownership of known task IDs when
    reopening the same verified peer. Card signature PKI and production egress
    controls remain host responsibilities. TLS validates HTTPS peers; card identity fields alone
    are not cryptographic authentication. No automatic send or cancel retry.
    Cancellation acknowledges task state, never rollback of prior side effects.
    Nonterminal tasks require explicit host polling, not resubmission.
    """

    def __init__(self, peer: A2APeer, *, task_store: A2ADurableTaskStore | None = None):
        if task_store is not None and not isinstance(task_store, A2ADurableTaskStore):
            raise TypeError("Expected A2ADurableTaskStore")
        self._peer = peer
        self._task_store = task_store
        self._binding = None if task_store is None else task_store._binding(peer)
        self._endpoint = _url(peer.endpoint, peer.allow_loopback_http)
        self._card_url = self._endpoint.copy_with(path=AGENT_CARD_WELL_KNOWN_PATH)
        self._http = httpx.AsyncClient(
            transport=_PinnedTransport(self._endpoint, self._card_url, peer.bearer_token),
            timeout=peer.timeout_s,
            trust_env=False,
            follow_redirects=False,
        )
        self._sdk: Any = None
        self._task_ids: set[str] = set()

    async def __aenter__(self) -> Self:
        try:
            async with asyncio.timeout(self._peer.timeout_s):
                response = await self._http.get(self._card_url)
                response.raise_for_status()
                data = response.json()
                if (
                    not isinstance(data, dict) or not isinstance(data.get("supportedInterfaces"), list)
                    or any(key in data for key in ("url", "additionalInterfaces", "preferredTransport", "protocolVersion"))
                ):
                    raise A2AError("A2A 1.0 agent card required")
                card = parse_agent_card(data)
                if self._peer.signature_verifier is not None:
                    self._peer.signature_verifier(card)  # must raise on failed signature validation
                self._validate_card(card)
                if self._task_store is not None:
                    await self._task_store._initialize()
                self._sdk = ClientFactory(ClientConfig(
                    httpx_client=self._http, streaming=False, polling=False,
                    supported_protocol_bindings=["JSONRPC"], accepted_output_modes=["text/plain"],
                )).create(card)
        except asyncio.CancelledError:
            await self._http.aclose()
            raise
        except Exception:  # noqa: BLE001 - sanitize untrusted peer and verifier errors
            await self._http.aclose()
            raise A2AError("A2A card discovery or trust validation failed") from None
        return self

    def _validate_card(self, card: proto.AgentCard) -> None:
        if card.name != self._peer.expected_name or card.version != self._peer.expected_version:
            raise A2AError("A2A card identity mismatch")
        if sum(skill.id == self._peer.expected_skill for skill in card.skills) != 1:
            raise A2AError("A2A card skill mismatch")
        if len(card.supported_interfaces) != 1:
            raise A2AError("Only one fixed A2A interface is supported")
        interface = card.supported_interfaces[0]
        if (
            interface.protocol_binding != "JSONRPC" or interface.protocol_version != "1.0"
            or interface.tenant
            or _url(interface.url, self._peer.allow_loopback_http) != self._endpoint
        ):
            raise A2AError("A2A card interface differs from the host endpoint")
        # No interpreting card-provided auth URLs, push targets or external
        # artifact URLs. The sole credential is the host-configured bearer.

    async def __aexit__(self, *_args: object) -> None:
        try:
            if self._sdk is not None:
                await self._sdk.close()
        finally:
            await self._http.aclose()
            self._sdk = None
            self._task_ids.clear()

    def _require_open(self) -> Any:
        if self._sdk is None:
            raise A2AError("A2A client must be opened and card verified")
        return self._sdk

    async def send_text(self, text: str, *, return_immediately: bool = False) -> proto.Task | proto.Message:
        sdk = self._require_open()
        if not isinstance(text, str) or not text or len(text.encode("utf-8")) > _MAX_TEXT_BYTES:
            raise ValueError("A2A text is empty or exceeds the size bound")
        if type(return_immediately) is not bool:
            raise ValueError("return_immediately must be a bool")
        request = proto.SendMessageRequest(
            message=new_text_message(text, media_type="text/plain", role=proto.Role.ROLE_USER),
            configuration=proto.SendMessageConfiguration(return_immediately=return_immediately),
        )
        try:
            async with asyncio.timeout(self._peer.timeout_s):
                async for event in sdk.send_message(request):
                    if event.HasField("task") and event.task.id:
                        if self._task_store is not None:
                            # Persist before returning an ID; never resubmit on failure.
                            assert self._binding is not None
                            await self._task_store._record(self._binding, event.task.id, event.task.context_id)
                        else:
                            self._task_ids.add(event.task.id)
                        return event.task
                    if event.HasField("message"):
                        return event.message
                    raise A2AError("Unexpected A2A response")
            raise A2AError("Empty A2A response")
        except asyncio.CancelledError:
            # Caller cancellation leaves dispatch outcome uncertain too.
            raise
        except Exception:  # noqa: BLE001 - fail closed without leaking private data
            raise A2AOutcomeUnknown("A2A send outcome may be unknown; reconcile before retrying") from None

    async def _require_task(self, task_id: str) -> tuple[Any, str | None]:
        sdk = self._require_open()
        if self._task_store is None:
            if not isinstance(task_id, str) or task_id not in self._task_ids:
                raise A2AError("A2A task is not owned by this client session")
            return sdk, None
        try:
            assert self._binding is not None
            context_id = await self._task_store._context(self._binding, task_id)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - never dispatch on unreadable local receipts
            raise A2AError("A2A durable ownership lookup failed") from None
        if context_id is None:
            raise A2AError("A2A task is not owned by this host scope")
        return sdk, context_id

    async def get_task(self, task_id: str) -> proto.Task:
        sdk, context_id = await self._require_task(task_id)
        try:
            async with asyncio.timeout(self._peer.timeout_s):
                result = await sdk.get_task(proto.GetTaskRequest(id=task_id))
                if result.id != task_id or (context_id is not None and result.context_id != context_id):
                    raise A2AError("A2A task identity mismatch")
                return result
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - fail closed without leaking private data
            raise A2AError("A2A task query failed") from None

    async def cancel_task(self, task_id: str) -> proto.Task:
        sdk, context_id = await self._require_task(task_id)
        if context_id is not None:
            # A separate read-only preflight guards known context mismatch.
            # The authenticated peer must still enforce task authorization.
            await self.get_task(task_id)
        try:
            async with asyncio.timeout(self._peer.timeout_s):
                result = await sdk.cancel_task(proto.CancelTaskRequest(id=task_id))
                if result.id != task_id or (context_id is not None and result.context_id != context_id):
                    raise A2AError("A2A task identity mismatch")
                return result
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - fail closed without leaking private data
            raise A2AOutcomeUnknown("A2A cancellation outcome may be unknown; reconcile before retrying") from None


class _LocalUser(User):
    def __init__(self, principal: str):
        self.principal = principal

    @property
    def is_authenticated(self) -> bool:
        return True

    @property
    def user_name(self) -> str:
        return self.principal


class _LocalContext(ServerCallContextBuilder):
    def __init__(self, principal: str):
        self.principal = principal

    def build(self, _request: Any) -> ServerCallContext:
        # Not based on mutable request metadata, tenant, or message IDs.
        return ServerCallContext(
            user=_LocalUser(self.principal), tenant=self.principal,
            state={"headers": {"a2a-version": _request.headers.get("a2a-version", "")}},
        )


AgentRunner = Callable[[str, str], Awaitable[str]]


class _LocalExecutor(AgentExecutor):
    def __init__(self, runner: AgentRunner, principal: str, timeout_s: float):
        self.runner = runner
        self.principal = principal
        self.timeout_s = timeout_s

    async def execute(self, context: Any, event_queue: Any) -> None:
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        message = context.message
        if context.current_task is None:
            await event_queue.enqueue_event(proto.Task(
                id=context.task_id, context_id=context.context_id,
                status=proto.TaskStatus(state=proto.TaskState.TASK_STATE_SUBMITTED),
            ))
        if (
            context.call_context.user.user_name != self.principal
            or not message or message.role != proto.Role.ROLE_USER
            or not message.parts or any(part.WhichOneof("content") != "text" for part in message.parts)
        ):
            await updater.reject(new_text_message("Only authenticated, text-only inputs are supported."))
            return
        text = context.get_user_input()
        if not text or len(text.encode("utf-8")) > _MAX_TEXT_BYTES:
            await updater.reject(new_text_message("Input exceeds the allowed text bound."))
            return
        await updater.start_work()
        try:
            async with asyncio.timeout(self.timeout_s):
                result = await self.runner(self.principal, text)
            if not isinstance(result, str) or len(result.encode("utf-8")) > _MAX_TEXT_BYTES:
                raise ValueError("runner output exceeds the bound or is not text")
            await updater.add_artifact([new_text_part(result, media_type="text/plain")], name="result", last_chunk=True)
            await updater.complete()
        except asyncio.CancelledError:
            # SDK invokes cancel() to publish terminal cancellation event.
            raise
        except Exception:  # noqa: BLE001 - fail closed without leaking private data
            await updater.failed(new_text_message("Host execution failed; side-effect outcome may be unknown."))

    async def cancel(self, context: Any, event_queue: Any) -> None:
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


def create_local_a2a_app(
    *,
    endpoint: str,
    name: str,
    version: str,
    skill_id: str,
    runner: AgentRunner,
    bearer_principals: Mapping[str, str],
    timeout_s: float = 30.0,
) -> Any:
    """Single-process loopback demonstration/host gate, NOT a production server.

    Explicit token-to-principal policy; separate SDK handler and in-memory task
    store per verified principal. Public card, bearer-protected RPC. Bind
    Uvicorn to the configured literal loopback address and disable forwarded
    headers. No web proxy, cross-process durability, automatic retries, remote
    attachments, or production credential issuance. Runner must use separate
    authenticated principal-owned agent state and resource permissions.
    """
    url = _url(endpoint, True)
    if url.scheme != "http" or not _loopback(url.host) or not url.port or url.path == AGENT_CARD_WELL_KNOWN_PATH:
        raise ValueError("Local A2A server requires an explicit literal loopback HTTP endpoint and port")
    _bounds(timeout_s)
    if not inspect.iscoroutinefunction(runner):
        raise TypeError("runner must be an async host callback")
    if not bearer_principals:
        raise ValueError("Explicit bearer-to-principal configuration is required")
    for token, principal in bearer_principals.items():
        _token(token)
        if not isinstance(principal, str) or not principal.strip():
            raise ValueError("Principal must be a non-empty authenticated identity")
    credentials = tuple(bearer_principals.items())
    if not all(isinstance(value, str) and value.strip() for value in (name, version, skill_id)):
        raise ValueError("Agent identity and skill are required")
    card = proto.AgentCard(
        name=name,
        description="Host-configured local text agent",
        version=version,
        supported_interfaces=[proto.AgentInterface(url=str(url), protocol_binding="JSONRPC", protocol_version="1.0")],
        capabilities=proto.AgentCapabilities(streaming=False, push_notifications=False, extended_agent_card=False),
        default_input_modes=["text/plain"], default_output_modes=["text/plain"],
        skills=[proto.AgentSkill(
            id=skill_id, name=skill_id, description="Host-configured text task", tags=["text"],
            input_modes=["text/plain"], output_modes=["text/plain"],
        )],
        security_schemes={"bearer": proto.SecurityScheme(
            http_auth_security_scheme=proto.HTTPAuthSecurityScheme(scheme="bearer")
        )},
        security_requirements=[proto.SecurityRequirement(schemes={"bearer": {"list": []}})],
    )
    public_app = Starlette(routes=create_agent_card_routes(card))
    apps = {
        principal: Starlette(routes=create_jsonrpc_routes(
            DefaultRequestHandler(
                agent_executor=_LocalExecutor(runner, principal, timeout_s),
                task_store=InMemoryTaskStore(),
                agent_card=card,
                validate_input_modes=True,
            ),
            rpc_url=url.path, context_builder=_LocalContext(principal), enable_v0_3_compat=False,
        ))
        for principal in set(bearer_principals.values())
    }
    expected_host = url.netloc.lower()

    async def app(scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] == "lifespan":
            while True:
                event = await receive()
                if event["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif event["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope["type"] != "http":
            return
        headers = scope.get("headers", [])
        hosts = [value.lower() for key, value in headers if key.lower() == b"host"]
        if not _loopback((scope.get("client") or ("",))[0]) or hosts != [expected_host]:
            await PlainTextResponse("Local endpoint only", status_code=403)(scope, receive, send)
            return
        if scope.get("path") == AGENT_CARD_WELL_KNOWN_PATH and scope.get("method") == "GET":
            await public_app(scope, receive, send)
            return
        if scope.get("path") != url.path or scope.get("method") != "POST":
            await PlainTextResponse("Not found", status_code=404)(scope, receive, send)
            return
        auth = [value for key, value in headers if key.lower() == b"authorization"]
        principal = None
        if len(auth) == 1 and auth[0].startswith(b"Bearer "):
            for token, candidate in credentials:
                if hmac.compare_digest(auth[0][7:], token.encode("ascii")):
                    principal = candidate
        if principal is None:
            await PlainTextResponse("Unauthorized", status_code=401)(scope, receive, send)
            return
        # Bound inbound JSON before the official SDK parses it.
        chunks = bytearray()
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            chunks.extend(event.get("body", b""))
            if len(chunks) > _MAX_RPC_BYTES:
                await PlainTextResponse("Request too large", status_code=413)(scope, receive, send)
                return
            if not event.get("more_body", False):
                break
        consumed = False

        async def replay() -> dict:
            nonlocal consumed
            if not consumed:
                consumed = True
                return {"type": "http.request", "body": bytes(chunks), "more_body": False}
            return await receive()

        await apps[principal](scope, replay, send)

    return app
