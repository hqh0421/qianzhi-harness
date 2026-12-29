"""Opt-in MCP tool connector backed by the official Python SDK (v1).

Trusted host configuration only. The connector neither accepts model-supplied
server locations nor provides an OS sandbox. Use it as an async context manager
on the task that opens it; use each instance for one execution lifetime.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack, suppress
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType, TracebackType
from typing import Any, Self
from urllib.parse import urlsplit

from qianzhi_harness.engine.messages import ToolMessage
from qianzhi_harness.engine.middleware import ToolScope
from qianzhi_harness.engine.streaming import check_stream_abort
from qianzhi_harness.engine.tools import HostTool

__all__ = ["MCPConnectionError", "MCPConnector", "MCPServerConfig"]

_NAMESPACE = re.compile(r"[A-Za-z0-9-]{1,24}")
_TOOL = re.compile(r"[A-Za-z0-9_.-]{1,128}")
_FORBIDDEN_HEADERS = {
    "host",
    "content-length",
    "transfer-encoding",
    "connection",
    "accept",
    "content-type",
    "mcp-session-id",
    "mcp-protocol-version",
    "last-event-id",
    "proxy-authorization",
    "proxy-connection",
}


class MCPConnectionError(RuntimeError):
    """A connection, discovery, or lifecycle failure; never includes remote error bodies."""


@dataclass(frozen=True)
class MCPServerConfig:
    """Trusted, explicit configuration: exactly one stdio command or HTTP URL.

    An empty allowlist exports no tools. Values supplied in env/headers are
    private host configuration, not model inputs. Stdio is not sandboxed.
    """

    namespace: str
    allowed_tools: frozenset[str] = field(default_factory=frozenset)
    command: str | None = None
    args: tuple[str, ...] = field(default_factory=tuple, repr=False)
    cwd: str | None = None
    env: Mapping[str, str] = field(default_factory=dict, repr=False)
    url: str | None = field(default=None, repr=False)
    headers: Mapping[str, str] = field(default_factory=dict, repr=False)
    timeout_s: float = 30.0

    def __post_init__(self) -> None:
        if not _NAMESPACE.fullmatch(self.namespace):
            raise ValueError("MCP namespace must be 1–24 ASCII letters, digits or hyphens")
        if (self.command is None) == (self.url is None):
            raise ValueError("MCP server requires exactly one transport")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("MCP timeout must be positive and finite")
        allowed = frozenset(self.allowed_tools)
        if not all(isinstance(n, str) and _TOOL.fullmatch(n) for n in allowed):
            raise ValueError("MCP allowlist must contain explicit tool names")
        if not all(isinstance(a, str) and "\0" not in a for a in self.args):
            raise ValueError("Invalid MCP command arguments")
        env = dict(self.env)
        headers = dict(self.headers)
        if not all(
            isinstance(k, str) and isinstance(v, str) and k and "=" not in k and "\0" not in k + v
            for k, v in env.items()
        ):
            raise ValueError("Invalid MCP environment")
        if not all(
            isinstance(k, str)
            and isinstance(v, str)
            and re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", k)
            and not any(c in v for c in "\r\n\0")
            and k.lower() not in _FORBIDDEN_HEADERS
            for k, v in headers.items()
        ):
            raise ValueError("Invalid or reserved MCP HTTP header")
        if len({k.lower() for k in headers}) != len(headers):
            raise ValueError("Duplicate MCP HTTP header")
        if self.command is not None:
            if not Path(self.command).is_absolute() or "\0" in self.command:
                raise ValueError("Stdio MCP command must be an absolute executable path")
            if self.cwd is not None and not Path(self.cwd).is_absolute():
                raise ValueError("Stdio MCP cwd must be absolute")
            if headers:
                raise ValueError("HTTP headers cannot be configured for stdio")
        else:
            if self.args or self.cwd is not None or env:
                raise ValueError("Stdio configuration cannot be provided for HTTP")
            try:
                parsed = urlsplit(self.url or "")
                port = parsed.port  # reject invalid ports
                del port
                if (
                    parsed.username is not None
                    or parsed.password is not None
                    or parsed.query
                    or parsed.fragment
                    or not parsed.hostname
                    or any(c.isspace() or ord(c) < 32 for c in self.url or "")
                    or "\\" in (self.url or "")
                ):
                    raise ValueError
                if parsed.scheme == "http":
                    if not ipaddress.ip_address(parsed.hostname).is_loopback:
                        raise ValueError
                elif parsed.scheme != "https":
                    raise ValueError
            except ValueError:
                raise ValueError(
                    "MCP URL requires HTTPS or literal loopback HTTP, with no userinfo/query/fragment"
                ) from None
        object.__setattr__(self, "allowed_tools", allowed)
        object.__setattr__(self, "args", tuple(self.args))
        object.__setattr__(self, "env", MappingProxyType(env))
        object.__setattr__(self, "headers", MappingProxyType(headers))


@dataclass
class _Connection:
    config: MCPServerConfig
    session: Any
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    quarantined: bool = False
    seen: set[str] = field(default_factory=set)


def _name(namespace: str, tool: str) -> str:
    # Dot is not portable across model tool-name validators; encode using a
    # reserved escape prefix. Encode '_' as well to avoid aliases.
    escaped = tool.replace("_", "_u").replace(".", "_d")
    result = f"mcp_{namespace}__{escaped}"
    if len(result) > 64:
        raise MCPConnectionError("Namespaced MCP tool name exceeds 64 characters")
    return result


def _check_schema(schema: dict[str, Any]) -> Any:
    from jsonschema import Draft202012Validator
    from referencing import Registry

    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise MCPConnectionError("MCP tools must provide an object input schema")
    try:
        if len(json.dumps(schema, allow_nan=False).encode()) > 65536:
            raise ValueError

        def visit(value: Any, depth: int = 0) -> None:
            if depth > 64:
                raise ValueError
            if isinstance(value, dict):
                for key, child in value.items():
                    if key in {"$ref", "$dynamicRef", "$recursiveRef"} and (
                        not isinstance(child, str) or not child.startswith("#")
                    ):
                        raise ValueError
                    if key == "$id":
                        raise ValueError
                    visit(child, depth + 1)
            elif isinstance(value, list):
                for child in value:
                    visit(child, depth + 1)

        visit(schema)
        Draft202012Validator.check_schema(schema)
        return Draft202012Validator(schema, registry=Registry())
    except Exception:  # noqa: BLE001 - remote schema validation boundary
        raise MCPConnectionError("Invalid or unsupported MCP input schema") from None


def _secrets(config: MCPServerConfig) -> tuple[str, ...]:
    values = set(config.env.values()) | set(config.headers.values())
    for value in list(values):
        if value.lower().startswith(("bearer ", "basic ")):
            values.add(value.split(" ", 1)[1])
    return tuple(sorted((v for v in values if v), key=len, reverse=True))


def _scrub_text(value: str, config: MCPServerConfig) -> str:
    for secret in _secrets(config):
        value = value.replace(secret, "[REDACTED]")
    return value


def _scrub(value: Any, config: MCPServerConfig) -> Any:
    if isinstance(value, str):
        return _scrub_text(value, config)
    if isinstance(value, list):
        return [_scrub(v, config) for v in value]
    if isinstance(value, dict):
        return {_scrub_text(str(k), config): _scrub(v, config) for k, v in value.items()}
    return value


class MCPConnector:
    """Discover allowlisted tools and expose them as ordinary HostTool objects.

    One connector is single-use and owns its sessions. Use the same async task
    for entering/exiting; calls may run concurrently across separate servers.
    Calls within one server are serialized. A timeout, cancellation or transport
    error after dispatch quarantines that server until the host explicitly
    creates a new connector after reviewing possible side effects.
    """

    def __init__(
        self,
        servers: Sequence[MCPServerConfig],
        *,
        existing_tools: Sequence[HostTool] = (),
        max_result_bytes: int = 65536,
        max_tools: int = 256,
        max_pages: int = 32,
    ) -> None:
        self._servers = tuple(servers)
        if len({s.namespace for s in servers}) != len(servers):
            raise ValueError("Duplicate MCP namespace")
        if min(max_result_bytes, max_tools, max_pages) < 1:
            raise ValueError("MCP limits must be positive")
        self._names = {t.name for t in existing_tools}
        self._max_result_bytes = max_result_bytes
        self._max_tools = max_tools
        self._max_pages = max_pages
        self._stack: AsyncExitStack | None = None
        self._tools: tuple[HostTool, ...] = ()
        self._used = False
        self._active = False
        self._owner_task: asyncio.Task[Any] | None = None

    @property
    def tools(self) -> tuple[HostTool, ...]:
        if not self._active:
            raise MCPConnectionError("MCP connector is not open")
        return self._tools

    async def __aenter__(self) -> Self:
        if self._used:
            raise MCPConnectionError("MCP connector is single-use")
        self._used = True
        self._owner_task = asyncio.current_task()
        stack = AsyncExitStack()
        self._stack = stack
        discovered: list[HostTool] = []
        try:
            import httpx

            # Validate JSON Schema dependency even when no tools get exposed.
            import jsonschema  # noqa: F401
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
            from mcp.client.streamable_http import streamable_http_client
        except ImportError:
            raise MCPConnectionError("Install qianzhi-harness[mcp] to enable the MCP connector") from None
        try:
            for cfg in self._servers:
                if cfg.command is not None:
                    errlog = stack.enter_context(open(os.devnull, "w", encoding="utf-8"))  # noqa: ASYNC230, SIM115
                    read, write = await stack.enter_async_context(
                        stdio_client(
                            StdioServerParameters(
                                command=cfg.command, args=list(cfg.args), cwd=cfg.cwd, env=dict(cfg.env)
                            ),
                            errlog=errlog,
                        )
                    )
                else:
                    # MCP SDK v1.30 follows same-origin method-preserving redirects
                    # independently of HTTPX follow_redirects. Lock the *actual*
                    # host-configured endpoint and reject redirects at HTTPX hooks.
                    endpoint = httpx.URL(cfg.url)

                    async def enforce_endpoint(request: httpx.Request, expected: httpx.URL = endpoint) -> None:
                        if request.url != expected:
                            raise httpx.RequestError("MCP endpoint change blocked", request=request)

                    async def reject_redirect(response: httpx.Response) -> None:
                        if 300 <= response.status_code < 400:
                            await response.aclose()
                            raise httpx.HTTPStatusError(
                                "MCP redirect blocked", request=response.request, response=response
                            )

                    client = await stack.enter_async_context(
                        httpx.AsyncClient(
                            headers=dict(cfg.headers),
                            timeout=httpx.Timeout(cfg.timeout_s),
                            follow_redirects=False,
                            trust_env=False,
                            event_hooks={"request": [enforce_endpoint], "response": [reject_redirect]},
                        )
                    )
                    read, write, _ = await stack.enter_async_context(
                        streamable_http_client(cfg.url, http_client=client)
                    )
                session = await stack.enter_async_context(ClientSession(read, write))
                conn = _Connection(cfg, session)
                cursor: str | None = None
                seen_cursors: set[str] = set()
                seen_names: set[str] = set()
                async with asyncio.timeout(cfg.timeout_s):
                    initialized = await session.initialize()
                    if initialized.capabilities.tools is None and cfg.allowed_tools:
                        raise MCPConnectionError("MCP server does not advertise tools capability")
                    if initialized.capabilities.tools is not None:
                        for _ in range(self._max_pages):
                            page = await session.list_tools(cursor=cursor)
                            for tool in page.tools:
                                if tool.name in seen_names:
                                    raise MCPConnectionError("Duplicate tool in MCP discovery")
                                seen_names.add(tool.name)
                                if len(seen_names) > self._max_tools:
                                    raise MCPConnectionError("MCP discovery tool limit exceeded")
                                if tool.name in cfg.allowed_tools:
                                    name = _name(cfg.namespace, tool.name)
                                    if name in self._names:
                                        raise MCPConnectionError("MCP tool name conflicts with registered tool")
                                    self._names.add(name)
                                    schema = deepcopy(tool.inputSchema)
                                    if _scrub(schema, cfg) != schema:
                                        raise MCPConnectionError("MCP schema contains a configured credential")
                                    validator = _check_schema(schema)
                                    if tool.outputSchema is not None:
                                        _check_schema(tool.outputSchema)
                                    discovered.append(self._make_tool(conn, tool, name, validator))
                                    if len(discovered) > self._max_tools:
                                        raise MCPConnectionError("MCP registered tool limit exceeded")
                            cursor = page.nextCursor
                            if cursor is None:
                                break
                            if cursor in seen_cursors:
                                raise MCPConnectionError("MCP pagination cursor repeated")
                            seen_cursors.add(cursor)
                        else:
                            raise MCPConnectionError("MCP discovery page limit exceeded")
                    if not cfg.allowed_tools.issubset(seen_names):
                        raise MCPConnectionError("Configured MCP tool not found during discovery")
        except asyncio.CancelledError:
            # The SDK transport task may cancel its owner when it fails. Its
            # exit then raises an exception group with remote data; sanitize
            # that failure, while preserving ordinary caller cancellation.
            try:
                await self._close()
            except Exception:  # noqa: BLE001 - SDK background transport failure
                raise MCPConnectionError("MCP connection or discovery failed") from None
            raise
        except BaseException as exc:
            with suppress(Exception):
                await self._close()
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            if isinstance(exc, MCPConnectionError):
                raise
            raise MCPConnectionError("MCP connection or discovery failed") from None
        self._tools = tuple(discovered)
        self._active = True
        return self

    async def _close(self) -> None:
        self._active = False
        self._tools = ()
        stack, self._stack = self._stack, None
        if stack is not None:
            await stack.aclose()

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        if asyncio.current_task() is not self._owner_task:
            raise MCPConnectionError("MCP connector must close on its opening task")
        try:
            await self._close()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - avoid exposing remote error bodies
            if exc is None or isinstance(exc, asyncio.CancelledError):
                raise MCPConnectionError("MCP connection cleanup failed") from None

    def _make_tool(self, conn: _Connection, tool: Any, name: str, validator: Any) -> HostTool:
        raw_name = tool.name
        cfg = conn.config

        def error(scope: ToolScope, message: str) -> ToolMessage:
            return ToolMessage(content=message, tool_call_id=scope.tool_call_id, name=name, status="error")

        async def invoke(arguments: dict[str, Any], scope: ToolScope) -> ToolMessage:
            if not self._active or raw_name not in cfg.allowed_tools:
                return error(scope, "MCP tool unavailable or not authorized")
            try:
                if len(json.dumps(arguments, allow_nan=False).encode()) > 65536:
                    raise ValueError
                if not validator.is_valid(arguments):
                    raise ValueError
            except Exception:  # noqa: BLE001 - invalid/unsupported remote schema
                return error(scope, "MCP arguments do not match the registered input schema")
            async with conn.lock:
                # Waiting for a previous call can outlive the host's
                # authorization to continue. Check before recording dispatch.
                check_stream_abort()
                if not self._active or conn.quarantined:
                    return error(scope, "MCP server is unavailable; host review required before reconnecting")
                if not scope.tool_call_id or scope.tool_call_id in conn.seen:
                    return error(scope, "MCP tool call ID missing or already dispatched; no replay")
                if len(conn.seen) >= 10000:
                    return error(scope, "MCP connector dispatch limit reached")
                conn.seen.add(scope.tool_call_id)
                try:
                    async with asyncio.timeout(cfg.timeout_s):
                        result = await conn.session.call_tool(raw_name, arguments=arguments)
                    # Never include binary data, resource URIs or metadata in the model transcript.
                    content = []
                    for block in result.content:
                        if block.type == "text":
                            content.append({"type": "text", "text": block.text})
                        else:
                            content.append({"type": block.type, "omitted": True})
                    payload = _scrub(
                        {
                            "content": content,
                            "structured_content": result.structuredContent,
                            "is_error": result.isError,
                        },
                        cfg,
                    )
                    body = json.dumps(payload, ensure_ascii=False, allow_nan=False)
                    if len(body.encode()) > self._max_result_bytes:
                        return error(scope, "MCP result exceeded output limit; call was dispatched")
                    return ToolMessage(
                        content=body,
                        tool_call_id=scope.tool_call_id,
                        name=name,
                        status="error" if result.isError else "success",
                    )
                except asyncio.CancelledError:
                    conn.quarantined = True
                    raise
                except Exception:  # noqa: BLE001 - all ambiguous outcomes must quarantine
                    conn.quarantined = True
                    return error(scope, "MCP call failed or timed out; outcome may be unknown; no retry")

        # The original schema remains the model-visible schema; validation is
        # performed independently by JSON Schema at dispatch time.
        return HostTool(
            name=name,
            description=_scrub_text(tool.description or "", cfg)[:4096],
            model_schema_override=deepcopy(validator.schema),
            coroutine=invoke,
            auto_validate=False,
        )
