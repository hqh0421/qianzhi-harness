"""Opt-in serial agent composition using the existing model/message/tool protocols.

This composes the canonical AgentLoop; existing pattern entry points are unchanged.
Tool capabilities are trusted Python objects, not a Python/process sandbox. The
budget counts logical SDK model/tool adapter entries (including explicit
semantic summaries and delegation), not provider retries, tokens, money or
actions performed inside host tools.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from copy import deepcopy
from inspect import isawaitable, iscoroutine, iscoroutinefunction
from dataclasses import dataclass, field
import json
import re
from typing import Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from qianzhi_harness.engine import (
    AIMessage, BaseMessage, ChatModelBase, HostTool, HumanMessage, InMemoryAgentStore, ToolMessage, ToolScope, to_openai_tool,
)
from qianzhi_harness.engine.messages import message_from_snapshot
from qianzhi_harness.engine.tools import _json_value
from qianzhi_harness.engine.middleware import StateUpdate
from qianzhi_harness.engine.suspend import SuspendApproval, reset_execution_context, set_execution_context
from qianzhi_harness.engine.streaming import (
    set_stream_sink, reset_stream_sink, set_reasoning_sink, reset_reasoning_sink,
    set_stream_abort_check, reset_stream_abort_check,
)
from qianzhi_harness.dispatch import (
    ModelDispatchHooks, _Invocation, _ModelBudgetExhausted, _mask_dispatch, _reject_semantic_nesting, _validate_dispatch_hooks,
)
from qianzhi_harness.events import EventSink, EventType, RunEvent, _Emitter, start_observing, stop_observing
from qianzhi_harness.runtime import create_harness_loop
from qianzhi_harness.context_window import ContextWindowPolicy

__all__ = ["Agent", "AgentConfig", "AgentLimits", "AgentResult", "AgentRun", "AgentDelegation", "AgentBoundaryError", "AbortSignal"]

_NAME = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{0,47}\Z")
_MAX_TEXT = 64 * 1024


class AgentBoundaryError(RuntimeError):
    """The composed run stopped without treating a boundary failure as success."""


class _SharedModelBudgetExhausted(AgentBoundaryError, _ModelBudgetExhausted):
    """Enforced before a host or provider receives an admission request."""


class AbortSignal(Protocol):
    """Host-owned synchronous cooperative signal; check raises CancelledError."""

    def check(self) -> None: ...


def _check_abort(signal: AbortSignal | None) -> None:
    if signal is not None:
        signal.check()
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        raise asyncio.CancelledError()


def _validate_controls(event_sink: EventSink | None, abort_signal: AbortSignal | None) -> None:
    if event_sink is not None and not callable(event_sink):
        raise TypeError("event_sink must be callable")
    if abort_signal is not None:
        check = getattr(abort_signal, "check", None)
        if not callable(check) or iscoroutinefunction(check):
            raise TypeError("abort_signal requires synchronous check()")


@dataclass(frozen=True)
class _CheckedAbort:
    signal: AbortSignal

    def check(self) -> None:
        result = self.signal.check()
        if isawaitable(result):
            if iscoroutine(result):
                result.close()
            raise TypeError("abort_signal.check() must be synchronous")


class _TaskInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    task: str = Field(min_length=1, max_length=_MAX_TEXT)


def _validate_name(name: str) -> None:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError("Invalid agent name")


def _validate_tools(tools: tuple[HostTool, ...]) -> None:
    if any(not isinstance(t, HostTool) for t in tools):
        raise TypeError("Tools must be explicit HostTool objects")
    if len({t.name for t in tools}) != len(tools):
        raise ValueError("Duplicate tool names")


_MAX_HISTORY_MESSAGES = 1024
_MAX_HISTORY_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True)
class _HistorySnapshot:
    """Immutable transcript-only snapshot; no checkpoint, grants or decisions."""

    payload: str = field(repr=False)
    call_ids: frozenset[str] = field(repr=False)

    def messages(self) -> list[BaseMessage]:
        return [message_from_snapshot(item) for item in json.loads(self.payload)]


_EMPTY_HISTORY = _HistorySnapshot("[]", frozenset())


def _snapshot_history(history: Sequence[BaseMessage]) -> _HistorySnapshot:
    """Host-provided completed conversation turns; never executable history.

    Only exact SDK human/assistant/tool messages are accepted. Historical
    tool calls/results are paired and closed, message IDs and response/usage
    metadata are discarded. No prior approval, state or tool grant is loaded.
    """
    if type(history) not in (tuple, list) or len(history) > _MAX_HISTORY_MESSAGES:
        raise ValueError("Expected bounded list or tuple of completed history messages")
    if not history:
        return _EMPTY_HISTORY

    pending: dict[str, str] = {}
    seen: set[str] = set()
    values: list[str] = []
    total_bytes = 2
    user_turn = False

    def validate_label(value, *, maximum):
        if (type(value) is not str or not value or len(value) > maximum or value.strip() != value
                or any(ord(c) < 32 or ord(c) == 127 for c in value)):
            raise ValueError("Invalid historical tool identity")
        return value

    try:
        for message in history:
            if type(message) not in (HumanMessage, AIMessage, ToolMessage):
                raise ValueError("History may contain only human, assistant and completed tool messages")
            if type(message.content) is not str or len(message.content) > _MAX_TEXT:
                raise ValueError("Historical message text is invalid or oversized")
            message.content.encode("utf-8")
            if type(message) is HumanMessage:
                if user_turn or pending:
                    raise ValueError("History requires complete user-led turns")
                user_turn = True
                canonical = HumanMessage(content=message.content)
            elif type(message) is AIMessage:
                if not user_turn or pending:
                    raise ValueError("History assistant message is not in a complete user-led turn")
                calls = message.tool_calls
                if type(calls) is not list or len(calls) > 256:
                    raise ValueError("Invalid historical tool-call batch")
                copied = []
                for call in calls:
                    if type(call) is not dict or set(call) != {"id", "name", "args"}:
                        raise ValueError("Invalid historical tool-call descriptor")
                    cid = validate_label(call["id"], maximum=256)
                    name = validate_label(call["name"], maximum=128)
                    args = call["args"]
                    if cid in seen or type(args) is not dict or "_raw" in args or not _json_value(args):
                        raise ValueError("Duplicate or malformed historical tool call")
                    arguments = json.dumps(args, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                    if len(arguments.encode("utf-8")) > _MAX_TEXT:
                        raise ValueError("Oversized historical tool arguments")
                    seen.add(cid)
                    pending[cid] = name
                    copied.append({"id": cid, "name": name, "args": json.loads(arguments)})
                if not copied:
                    user_turn = False
                canonical = AIMessage(content=message.content, tool_calls=copied)
            else:
                cid = validate_label(message.tool_call_id, maximum=256)
                if not user_turn or cid not in pending:
                    raise ValueError("Historical tool result lacks its corresponding call")
                name = pending.pop(cid)
                if message.name is not None and (type(message.name) is not str or message.name != name):
                    raise ValueError("Historical tool result name disagrees with call")
                if type(message.status) is not str or message.status not in ("success", "error"):
                    raise ValueError("History must contain only terminal tool results")
                canonical = ToolMessage(content=message.content, tool_call_id=cid, name=name, status=message.status)
            item = json.dumps(canonical.to_snapshot(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            total_bytes += len(item.encode("utf-8")) + 1
            if total_bytes > _MAX_HISTORY_BYTES:
                raise ValueError("History exceeds 2 MiB")
            values.append(item)
        if user_turn or pending:
            raise ValueError("History requires complete user-led turns without pending approval or tools")
    except (UnicodeError, RecursionError, TypeError):
        raise ValueError("Invalid historical transcript serialization") from None
    return _HistorySnapshot("[" + ",".join(values) + "]", frozenset(seen))

@dataclass(frozen=True)
class AgentLimits:
    max_model_calls: int = 12
    max_tool_calls: int = 12
    max_depth: int = 2

    def __post_init__(self) -> None:
        for k, lo, hi in (("max_model_calls", 1, 256), ("max_tool_calls", 0, 256), ("max_depth", 0, 16)):
            n = getattr(self, k)
            if type(n) is not int or not lo <= n <= hi:
                raise ValueError(f"{k} must be an integer in [{lo}, {hi}]")


@dataclass(frozen=True)
class AgentConfig:
    name: str
    model_factory: Callable[[], ChatModelBase]
    system_prompt: str = ""
    tools: tuple[HostTool, ...] = ()
    delegates: tuple[AgentDelegation, ...] = ()
    context_policy: ContextWindowPolicy | None = None

    def __post_init__(self) -> None:
        _validate_name(self.name)
        if self.context_policy is not None and type(self.context_policy) is not ContextWindowPolicy:
            raise TypeError("Expected ContextWindowPolicy")
        # Composed auxiliary calls use the same run-local logical model budget.
        if not callable(self.model_factory) or not isinstance(self.system_prompt, str):
            raise TypeError("Expected model factory and text system prompt")
        object.__setattr__(self, "tools", tuple(self.tools))
        object.__setattr__(self, "delegates", tuple(self.delegates))
        _validate_tools(self.tools)
        if any(not isinstance(d, AgentDelegation) for d in self.delegates):
            raise TypeError("Expected explicit AgentDelegation objects")
        names = [t.name for t in self.tools] + [d.tool_name for d in self.delegates]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate tool or delegation name")


@dataclass(frozen=True)
class AgentDelegation:
    """Explicit agent-as-tool capability. Nothing is inherited from the caller.

    allowed_tools contains the exact HostTool objects the child may use or
    further delegate. The host chooses the grant; the model cannot modify it.
    """

    tool_name: str
    agent: Agent
    allowed_tools: tuple[HostTool, ...] = ()
    description: str = "Delegate a bounded task to a specialist agent."

    def __post_init__(self) -> None:
        _validate_name(self.tool_name)
        if not isinstance(self.agent, Agent):
            raise TypeError("Expected Agent")
        object.__setattr__(self, "allowed_tools", tuple(self.allowed_tools))
        _validate_tools(self.allowed_tools)


@dataclass(frozen=True)
class AgentResult:
    run_id: str
    output: str
    model_calls: int
    tool_calls: int


@dataclass
class _Budget:
    limits: AgentLimits
    model_calls: int = 0
    tool_calls: int = 0
    _reserved_model_calls: int = field(default=0, init=False, repr=False)

    def reserve_model(self, *, auxiliary: bool) -> None:
        # Require a remaining potential main-call slot when admitting an
        # auxiliary summary. This is an instantaneous check, not a transfer
        # lease; other concurrent branches may subsequently consume that slot.
        required = 2 if auxiliary else 1
        if self.model_calls + self._reserved_model_calls + required > self.limits.max_model_calls:
            raise _SharedModelBudgetExhausted("Shared model-call budget exhausted")
        self._reserved_model_calls += 1

    def start_model(self) -> None:
        if self._reserved_model_calls <= 0:
            raise AgentBoundaryError("Model-call budget reservation missing")
        self._reserved_model_calls -= 1
        self.model_calls += 1

    def release_model(self) -> None:
        if self._reserved_model_calls <= 0:
            raise AgentBoundaryError("Model-call budget reservation missing")
        self._reserved_model_calls -= 1

    def tools_fit(self, n: int) -> None:
        if self.tool_calls + n > self.limits.max_tool_calls:
            raise AgentBoundaryError("Shared tool-call budget exhausted")

    def tool(self) -> None:
        self.tools_fit(1)
        self.tool_calls += 1


def _tool_ids(tools: tuple[HostTool, ...]) -> frozenset[int]:
    return frozenset(id(tool) for tool in tools)


@dataclass(frozen=True)
class Agent:
    config: AgentConfig

    def __post_init__(self) -> None:
        if not isinstance(self.config, AgentConfig):
            raise TypeError("Expected AgentConfig")

    def new_run(
        self, *, limits: AgentLimits | None = None, event_sink: EventSink | None = None,
        abort_signal: AbortSignal | None = None, dispatch_hooks: ModelDispatchHooks | None = None,
    ) -> AgentRun:
        _validate_controls(event_sink, abort_signal)
        _validate_dispatch_hooks(dispatch_hooks)
        return AgentRun(self, limits or AgentLimits(), event_sink, abort_signal, dispatch_hooks)

    async def run(
        self, prompt: str, *, limits: AgentLimits | None = None, event_sink: EventSink | None = None,
        abort_signal: AbortSignal | None = None, dispatch_hooks: ModelDispatchHooks | None = None,
        history: Sequence[BaseMessage] = (),
    ) -> AgentResult:
        """Execute fresh, optionally with host-authorized completed transcript."""
        return await self.new_run(limits=limits, event_sink=event_sink, abort_signal=abort_signal,
                                  dispatch_hooks=dispatch_hooks).run(prompt, history=history)


@dataclass
class AgentRun:
    """A single-use root invocation; descendant invocations share only budget.

    No parent history, system prompt, middleware, approval decision, tool
    state or transcript is automatically inherited. Explicit per-run history
    is a host-authorized completed transcript snapshot, never execution state.
    Output is text only.
    A trusted host can explicitly include data in the delegated task. The
    host is responsible for side-effect authorization and idempotency; no
    automatic retry, resume or exactly-once claim is made here.
    """

    agent: Agent
    limits: AgentLimits = field(default_factory=AgentLimits)
    event_sink: EventSink | None = field(default=None, repr=False)
    abort_signal: AbortSignal | None = field(default=None, repr=False)
    dispatch_hooks: ModelDispatchHooks | None = field(default=None, repr=False)
    _used: bool = field(default=False, init=False, repr=False)
    _id: str = field(default_factory=lambda: uuid4().hex, init=False, repr=False)

    async def run(
        self, prompt: str, *, event_sink: EventSink | None = None, abort_signal: AbortSignal | None = None,
        dispatch_hooks: ModelDispatchHooks | None = None, history: Sequence[BaseMessage] = (),
    ) -> AgentResult:
        _reject_semantic_nesting()
        if self._used:
            raise AgentBoundaryError("AgentRun is single-use")
        self._used = True
        if not isinstance(self.agent, Agent) or not isinstance(self.limits, AgentLimits):
            raise TypeError("Invalid agent or limits")
        if event_sink is not None and self.event_sink is not None and event_sink is not self.event_sink:
            raise ValueError("AgentRun event_sink already configured")
        if abort_signal is not None and self.abort_signal is not None and abort_signal is not self.abort_signal:
            raise ValueError("AgentRun abort_signal already configured")
        if dispatch_hooks is not None and self.dispatch_hooks is not None and dispatch_hooks is not self.dispatch_hooks:
            raise ValueError("AgentRun dispatch_hooks already configured")
        selected_hooks = self.dispatch_hooks if dispatch_hooks is None else dispatch_hooks
        _validate_dispatch_hooks(selected_hooks)
        selected_sink = self.event_sink if event_sink is None else event_sink
        selected_abort = self.abort_signal if abort_signal is None else abort_signal
        _validate_controls(selected_sink, selected_abort)
        selected_abort = _CheckedAbort(selected_abort) if selected_abort is not None else None
        _TaskInput.model_validate({"task": prompt})
        history_snapshot = _snapshot_history(history)
        budget = _Budget(self.limits)
        # Composition never forwards ambient text/reasoning sinks. Explicit
        # metadata-only observations share the root event sequence.
        stream, reasoning = set_stream_sink(None), set_reasoning_sink(None)
        execution = set_execution_context(decisions={}, call_id="", step=0)
        observer = _Emitter(selected_sink, run_id=self._id) if selected_sink is not None else None
        try:
            text = await _execute(self.agent, prompt, budget, 0, None, self._id,
                                  parent_id=None, observer=observer, abort_signal=selected_abort,
                                  root_id=self._id, dispatch_hooks=selected_hooks, history=history_snapshot)
            return AgentResult(self._id, text, budget.model_calls, budget.tool_calls)
        finally:
            if observer is not None:
                observer.close()
            reset_execution_context(execution)
            reset_reasoning_sink(reasoning)
            reset_stream_sink(stream)


class _BoundModel(ChatModelBase):
    """Validate a single tool call; shared dispatch counts are enforced centrally."""

    def __init__(self, model, budget, names, seen, *, ceiling=None):
        self.model, self.budget, self.names, self.seen = model, budget, names, seen
        self.ceiling = names if ceiling is None else ceiling

    def bind_tools(self, tools):
        names = frozenset(t.name for t in tools)
        if not names <= self.ceiling:
            raise AgentBoundaryError("Tool visibility exceeds configured scope")
        return _BoundModel(self.model.bind_tools(tools), self.budget, names, self.seen, ceiling=self.ceiling)

    async def ainvoke(self, messages):
        result = await self.model.ainvoke(deepcopy(messages))
        if not isinstance(result, AIMessage) or not isinstance(result.content, str) or len(result.content) > _MAX_TEXT:
            raise AgentBoundaryError("Invalid model reply")
        calls = result.tool_calls
        if not isinstance(calls, list) or len(calls) > 1:
            raise AgentBoundaryError("Composed Agent supports one tool call per model step")
        if calls:
            self.budget.tools_fit(1)
            call = calls[0]
            if not isinstance(call, dict):
                raise AgentBoundaryError("Invalid tool call")
            cid, name, args = call.get("id"), call.get("name"), call.get("args")
            if not isinstance(cid, str) or not cid or len(cid) > 256 or cid in self.seen:
                raise AgentBoundaryError("Missing or repeated tool call ID")
            if not isinstance(name, str) or name not in self.names:
                raise AgentBoundaryError("Tool is not authorized")
            if not isinstance(args, dict):
                raise AgentBoundaryError("Invalid tool arguments")
            try:
                raw = json.dumps(args, allow_nan=False)
            except (ValueError, TypeError) as exc:
                raise AgentBoundaryError("Non-JSON tool arguments") from exc
            if len(raw) > _MAX_TEXT:
                raise AgentBoundaryError("Tool arguments too large")
            self.seen.add(cid)
        return deepcopy(result)


async def _execute(
    agent: Agent, prompt: str, budget: _Budget, depth: int, ceiling: frozenset[int] | None, run_id: str,
    *, parent_id: str | None, observer: _Emitter | None, abort_signal: AbortSignal | None,
    root_id: str, dispatch_hooks: ModelDispatchHooks | None, history: _HistorySnapshot = _EMPTY_HISTORY,
) -> str:
    # Child setup is isolated even before its core loop installs an emitter.
    # Never inherit an unrelated observer or stream abort callback from a
    # surrounding core run. The explicit root signal is checked separately.
    ambient, token, node_token = start_observing(None)
    abort_token = set_stream_abort_check(None)

    async def emit(kind: EventType, *, node_id: str | None = None, count: int | None = None) -> None:
        if observer is not None:
            await observer.emit(kind, node_id=node_id, count=count, invocation_id=run_id,
                                parent_invocation_id=parent_id, depth=depth)

    async def forward(event: RunEvent) -> None:
        # Core model/tool lifecycle is forwarded verbatim (sans its internal
        # run ID); invocation lifecycle includes setup and final validation.
        if not event.type.value.startswith("run."):
            await emit(event.type, node_id=event.node_id, count=event.character_count)

    with _mask_dispatch():
        try:
            await emit(EventType.RUN_START)
            _check_abort(abort_signal)
            result = await _execute_inner(agent, prompt, budget, depth, ceiling, run_id,
                                          observer=observer, event_sink=forward if observer is not None else None,
                                          abort_signal=abort_signal, root_id=root_id, parent_id=parent_id,
                                          dispatch_hooks=dispatch_hooks, history=history)
            _check_abort(abort_signal)
        except asyncio.CancelledError:
            await emit(EventType.RUN_CANCELLED)
            raise
        except Exception:
            await emit(EventType.RUN_ERROR)
            raise
        else:
            # The completed invocation has a single terminal outcome. If the
            # observing task is cancelled while delivering RUN_END, do not
            # synthesize a contradictory second terminal event.
            await emit(EventType.RUN_END)
            return result
        finally:
            reset_stream_abort_check(abort_token)
            stop_observing(ambient, token, node_token)


async def _execute_inner(
    agent: Agent, prompt: str, budget: _Budget, depth: int, ceiling: frozenset[int] | None, run_id: str,
    *, observer: _Emitter | None, event_sink: EventSink | None, abort_signal: AbortSignal | None,
    root_id: str, parent_id: str | None, dispatch_hooks: ModelDispatchHooks | None,
    history: _HistorySnapshot = _EMPTY_HISTORY,
) -> str:
    if depth > budget.limits.max_depth:
        raise AgentBoundaryError("Delegation depth exceeded")
    cfg = agent.config
    if ceiling is not None:
        if not _tool_ids(cfg.tools) <= ceiling:
            raise AgentBoundaryError("Child tool capability not granted")
        if any(not _tool_ids(d.allowed_tools) <= ceiling for d in cfg.delegates):
            raise AgentBoundaryError("Transitive tool capability not granted")

    def wrap_tool(tool):
        async def invoke(arguments, scope):
            _check_abort(abort_signal)
            budget.tool()
            # No approval decisions are inherited, and coordinates are
            # namespaced by invocation so sibling IDs cannot collide.
            cid = f"{run_id}:{scope.tool_call_id}"
            token = set_execution_context(decisions={}, call_id=cid, step=budget.tool_calls)
            try:
                result = await tool.ainvoke(
                    deepcopy(arguments), scope=ToolScope(tool_call_id=cid, state=deepcopy(scope.state))
                )
            except SuspendApproval:
                raise AgentBoundaryError("Approval required; composed run stopped without replay") from None
            finally:
                reset_execution_context(token)
            if isinstance(result, StateUpdate):
                raise AgentBoundaryError("Composed tools cannot write run state")
            if isinstance(result, ToolMessage):
                output, status = result.content, result.status
            else:
                status = "success"
                try:
                    output = result if isinstance(result, str) else json.dumps(result, allow_nan=False)
                except (ValueError, TypeError) as exc:
                    raise AgentBoundaryError("Non-JSON tool result") from exc
            if not isinstance(output, str) or len(output) > _MAX_TEXT:
                raise AgentBoundaryError("Invalid or oversized tool result")
            return ToolMessage(content=output, name=tool.name, tool_call_id=scope.tool_call_id, status=status)

        return HostTool(
            name=tool.name, description=tool.description, args_schema=tool.args_schema,
            # Preserve the exact provider-facing schema of the underlying
            # tool. The underlying HostTool, not this budget wrapper, validates.
            model_schema_override=to_openai_tool(tool)["function"]["parameters"],
            coroutine=invoke, auto_validate=False,
        )

    def wrap_delegate(d):
        async def invoke(arguments, scope):
            _check_abort(abort_signal)
            budget.tool()
            # Strict validation, including no hidden inherited history argument.
            task = _TaskInput.model_validate(arguments).task
            token = set_execution_context(decisions={}, call_id="", step=0)
            try:
                text = await _execute(d.agent, task, budget, depth + 1, _tool_ids(d.allowed_tools), uuid4().hex,
                                      parent_id=run_id, observer=observer, abort_signal=abort_signal,
                                      root_id=root_id, dispatch_hooks=dispatch_hooks)
            finally:
                reset_execution_context(token)
            return ToolMessage(content=text, name=d.tool_name, tool_call_id=scope.tool_call_id)

        return HostTool(
            name=d.tool_name, description=d.description, args_schema=_TaskInput, coroutine=invoke,
            auto_validate=False,
        )

    tools = tuple(wrap_tool(t) for t in cfg.tools) + tuple(wrap_delegate(d) for d in cfg.delegates)
    _check_abort(abort_signal)
    model = cfg.model_factory()
    if not isinstance(model, ChatModelBase):
        raise TypeError("model_factory must return ChatModelBase")
    if cfg.context_policy is not None:
        cfg.context_policy.validate_model_output_limit(model)
    # Force empty binding even when AgentLoop would skip it, so pre-bound
    # adapters cannot retain an undisclosed parent tool set.
    wrapped = _BoundModel(model.bind_tools(()), budget, frozenset(t.name for t in tools), set(history.call_ids))
    loop = create_harness_loop(
        model=wrapped, tools=tools, system_prompt=cfg.system_prompt,
        checkpointer=InMemoryAgentStore(), max_steps=budget.limits.max_model_calls,
        profile="autonomous", soft_tool_errors=False,
        context_policy=cfg.context_policy,
    )
    state = await loop._ainvoke_with_dispatch(
        {"messages": [*history.messages(), HumanMessage(content=prompt)]}, {"configurable": {"thread_id": run_id}},
        abort_signal=abort_signal, event_sink=event_sink,
        invocation=_Invocation(root_id, run_id, parent_id, depth, dispatch_hooks, model_budget=budget),
    )
    if state.get("__interrupt__") or state.get("qianzhi_stopped_reason"):
        raise AgentBoundaryError("Composed run stopped before completion")
    result = state["messages"][-1]
    if not isinstance(result, AIMessage) or result.tool_calls:
        raise AgentBoundaryError("Composed run did not produce a final answer")
    return result.content
