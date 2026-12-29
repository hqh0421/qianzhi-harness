"""Explicit host-side tool registration and Python function adapters.

The host constructs a registry and its tools. Never register tools, select
credentials, or grant scopes based solely on model output. The registry's
direct invocation path does not add AgentLoop middleware or persistence.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, overload

from pydantic import BaseModel

from qianzhi_harness.engine.messages import ToolMessage
from qianzhi_harness.engine.middleware import ToolScope
from qianzhi_harness.engine.streaming import check_stream_abort
from qianzhi_harness.engine.tools import HostTool

__all__ = ["HostContext", "ToolRegistry", "function_tool"]

# These names are explicit host injection channels, never model fields.
_SCOPE_PARAM = "_tool_scope"
_CONTEXT_PARAM = "_host_context"


@dataclass(frozen=True)
class HostContext:
    """Trusted context configured by the application, not by the model.

    Values may contain resource handles. The mapping itself is read-only; its
    contents are host-owned and must not be exposed in tool results.
    """

    principal: str
    values: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.principal, str) or not self.principal.strip():
            raise ValueError("HostContext requires a trusted principal")
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))


Policy = Callable[[Mapping[str, Any], ToolScope, HostContext], bool | Awaitable[bool]]


def _checked_sync_call(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    # asyncio.to_thread copies contextvars, so the host's cooperative signal
    # can be checked at actual worker entry even if the executor was queued.
    # Once the sync callable starts it still cannot be forcibly stopped.
    check_stream_abort()
    return function(*args, **kwargs)


async def _await_checked(value: Any) -> Any:
    # Callable objects can return a coroutine even when inspect does not
    # identify them as async. Close an unstarted coroutine on cancellation.
    try:
        check_stream_abort()
    except BaseException:
        if inspect.iscoroutine(value):
            value.close()
        raise
    return await value


async def _policy_allows(
    policy: Policy,
    args: dict[str, Any],
    scope: ToolScope,
    context: HostContext,
) -> bool:
    # A policy may intentionally request approval using the existing SDK
    # suspend primitive. Don't erase that control-flow signal; any other
    # exception propagates without running the handler.
    check_stream_abort()
    policy_args = MappingProxyType(deepcopy(args))
    if inspect.iscoroutinefunction(policy):
        result = await policy(policy_args, scope, context)
    else:
        result = await asyncio.to_thread(_checked_sync_call, policy, policy_args, scope, context)
        if inspect.isawaitable(result):
            result = await _await_checked(result)
    check_stream_abort()
    return result is True


def function_tool(
    function: Callable[..., Any],
    *,
    args_schema: type[BaseModel],
    name: str | None = None,
    description: str = "",
    timeout_s: float | None = 30.0,
    host_context: HostContext | None = None,
    pass_scope: bool = False,
    pass_context: bool = False,
    authorize: Policy | None = None,
    approve: Policy | None = None,
) -> HostTool:
    """Adapt a plain sync/async Python function with an explicit input schema.

    The function receives normalized Python keyword args; optional reserved
    keyword-only `_tool_scope` and `_host_context` receive trusted values
    separately. No model field is allowed to use either reserved name.
    A configured authorization/approval policy must return the actual bool
    True; otherwise execution is denied. Policies run after schema validation,
    authorization before approval. The host authenticates the principal and
    owns any approval, idempotency and reconciliation policy.

    Blocking sync functions use asyncio.to_thread. Timeout bounds waiting,
    not cancellation of a running thread. Never infer failure/rollback or
    automatically retry a timed-out side effect. Use a durable host ledger
    and cooperative cancellation for consequential operations.
    """
    if not callable(function):
        raise TypeError("function must be callable")
    if not isinstance(args_schema, type) or not issubclass(args_schema, BaseModel):
        raise TypeError("args_schema must be a Pydantic BaseModel class")
    fields = set(args_schema.model_fields)
    reserved = {_SCOPE_PARAM, _CONTEXT_PARAM}
    schema = args_schema.model_json_schema()
    if fields & reserved or set(schema.get("properties", {})) & reserved:
        raise ValueError("tool schema uses reserved host injection names")
    if (authorize is not None or approve is not None or pass_context) and host_context is None:
        raise ValueError("authorization, approval and context injection require an explicit HostContext")
    if authorize is not None and not callable(authorize):
        raise TypeError("authorize must be callable")
    if approve is not None and not callable(approve):
        raise TypeError("approve must be callable")
    if pass_scope:
        fields.add(_SCOPE_PARAM)
    if pass_context:
        fields.add(_CONTEXT_PARAM)
    try:
        signature = inspect.signature(function)
        signature.bind(**{name: None for name in fields})
    except (TypeError, ValueError) as exc:
        raise TypeError("function signature must accept all schema fields and requested host arguments") from exc
    for param in reserved & fields:
        candidate = signature.parameters.get(param)
        if candidate is None or candidate.kind is not inspect.Parameter.KEYWORD_ONLY:
            raise TypeError(f"{param} must be an explicit keyword-only parameter")

    async def handler(args: dict[str, Any], scope: ToolScope) -> Any:
        if reserved & args.keys():
            return ToolMessage(
                content="Tool argument validation error: reserved host field.",
                tool_call_id=scope.tool_call_id,
                name=name or getattr(function, "__name__", None),
                status="error",
            )
        # Policy exceptions and SuspendApproval propagate fail-closed to the
        # caller; an explicit False or non-bool denies with a safe ToolMessage.
        for policy, message in (
            (authorize, "Tool authorization denied."),
            (approve, "Tool approval denied."),
        ):
            if policy is not None:
                assert host_context is not None
                if not await _policy_allows(policy, args, scope, host_context):
                    return ToolMessage(
                        content=message,
                        tool_call_id=scope.tool_call_id,
                        name=name or getattr(function, "__name__", None),
                        status="error",
                    )
        kwargs = dict(args)
        if pass_scope:
            kwargs[_SCOPE_PARAM] = scope
        if pass_context:
            kwargs[_CONTEXT_PARAM] = host_context
        check_stream_abort()
        if inspect.iscoroutinefunction(function):
            return await function(**kwargs)
        result = await asyncio.to_thread(_checked_sync_call, function, **kwargs)
        if inspect.isawaitable(result):
            return await _await_checked(result)
        return result

    return HostTool(
        name=name or getattr(function, "__name__", ""),
        description=description,
        args_schema=args_schema,
        coroutine=handler,
        timeout_s=timeout_s,
    )


class ToolRegistry(Sequence[HostTool]):
    """Explicit registration; names are unique and unknown tools fail closed.

    Pass a registry (or its tuple snapshot) to the AgentLoop's tools parameter.
    New registration affects only later snapshots, not an existing loop.
    """

    def __init__(self, tools: Sequence[HostTool] = ()) -> None:
        self._tools: dict[str, HostTool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: HostTool) -> HostTool:
        if not isinstance(tool, HostTool):
            raise TypeError("ToolRegistry accepts HostTool objects")
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool name: {tool.name!r}")
        self._tools[tool.name] = tool
        return tool

    def resolve(self, name: str) -> HostTool:
        try:
            return self._tools[name]
        except KeyError:
            raise KeyError(f"Unknown tool: {name!r}") from None

    def snapshot(self) -> tuple[HostTool, ...]:
        return tuple(self._tools.values())

    def __iter__(self) -> Iterator[HostTool]:
        return iter(self.snapshot())

    def __len__(self) -> int:
        return len(self._tools)

    @overload
    def __getitem__(self, index: int) -> HostTool: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[HostTool, ...]: ...

    def __getitem__(self, index: int | slice) -> HostTool | tuple[HostTool, ...]:
        return self.snapshot()[index]

    async def ainvoke(self, name: str, arguments: dict[str, Any], *, scope: ToolScope) -> Any:
        """Direct host dispatch. AgentLoop middleware is not run here."""
        if not isinstance(name, str) or name not in self._tools:
            return ToolMessage(content="Unknown tool.", tool_call_id=scope.tool_call_id, name="unknown", status="error")
        return await self._tools[name].ainvoke(arguments, scope=scope)
