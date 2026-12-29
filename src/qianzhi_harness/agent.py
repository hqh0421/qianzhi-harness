"""Opt-in serial agent composition using the existing model/message/tool protocols.

This composes the canonical AgentLoop; existing pattern entry points are unchanged.
Tool capabilities are trusted Python objects, not a Python/process sandbox. The
budget counts attempted SDK model/tool invocations (including delegation), not
provider retries, tokens, money or actions performed inside host tools.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, field
import json
import re
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from qianzhi_harness.engine import AIMessage, ChatModelBase, HostTool, HumanMessage, InMemoryAgentStore, ToolMessage, ToolScope, to_openai_tool
from qianzhi_harness.engine.middleware import StateUpdate
from qianzhi_harness.engine.suspend import SuspendApproval, reset_execution_context, set_execution_context
from qianzhi_harness.engine.streaming import set_stream_sink, reset_stream_sink, set_reasoning_sink, reset_reasoning_sink
from qianzhi_harness.runtime import create_harness_loop

__all__ = ["Agent", "AgentConfig", "AgentLimits", "AgentResult", "AgentRun", "AgentDelegation", "AgentBoundaryError"]

_NAME = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{0,47}\Z")
_MAX_TEXT = 64 * 1024


class AgentBoundaryError(RuntimeError):
    """The composed run stopped without treating a boundary failure as success."""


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

    def __post_init__(self) -> None:
        _validate_name(self.name)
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

    def model(self) -> None:
        if self.model_calls >= self.limits.max_model_calls:
            raise AgentBoundaryError("Shared model-call budget exhausted")
        self.model_calls += 1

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

    def new_run(self, *, limits: AgentLimits | None = None) -> AgentRun:
        return AgentRun(self, limits or AgentLimits())

    async def run(self, prompt: str, *, limits: AgentLimits | None = None) -> AgentResult:
        return await self.new_run(limits=limits).run(prompt)


@dataclass
class AgentRun:
    """A single-use root invocation; descendant invocations share only budget.

    No parent history, system prompt, middleware, approval decision, tool
    state or transcript is automatically inherited. Output is text only.
    A trusted host can explicitly include data in the delegated task. The
    host is responsible for side-effect authorization and idempotency; no
    automatic retry, resume or exactly-once claim is made here.
    """

    agent: Agent
    limits: AgentLimits = field(default_factory=AgentLimits)
    _used: bool = field(default=False, init=False, repr=False)
    _id: str = field(default_factory=lambda: uuid4().hex, init=False, repr=False)

    async def run(self, prompt: str) -> AgentResult:
        if self._used:
            raise AgentBoundaryError("AgentRun is single-use")
        self._used = True
        if not isinstance(self.agent, Agent) or not isinstance(self.limits, AgentLimits):
            raise TypeError("Invalid agent or limits")
        _TaskInput.model_validate({"task": prompt})
        budget = _Budget(self.limits)
        # Composition does not stream child text/reasoning into the caller's
        # sinks. A future explicit namespaced event interface may expose it.
        stream, reasoning = set_stream_sink(None), set_reasoning_sink(None)
        execution = set_execution_context(decisions={}, call_id="", step=0)
        try:
            text = await _execute(self.agent, prompt, budget, 0, None, self._id)
            return AgentResult(self._id, text, budget.model_calls, budget.tool_calls)
        finally:
            reset_execution_context(execution)
            reset_reasoning_sink(reasoning)
            reset_stream_sink(stream)


class _BoundModel(ChatModelBase):
    """Count SDK model dispatches and validate a single tool call pre-dispatch."""

    def __init__(self, model, budget, names, seen):
        self.model, self.budget, self.names, self.seen = model, budget, names, seen

    def bind_tools(self, tools):
        names = frozenset(t.name for t in tools)
        if not names <= self.names:
            raise AgentBoundaryError("Tool visibility exceeds configured scope")
        return _BoundModel(self.model.bind_tools(tools), self.budget, names, self.seen)

    async def ainvoke(self, messages):
        self.budget.model()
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
    agent: Agent, prompt: str, budget: _Budget, depth: int, ceiling: frozenset[int] | None, run_id: str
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
            budget.tool()
            # Strict validation, including no hidden inherited history argument.
            task = _TaskInput.model_validate(arguments).task
            token = set_execution_context(decisions={}, call_id="", step=0)
            try:
                text = await _execute(d.agent, task, budget, depth + 1, _tool_ids(d.allowed_tools), uuid4().hex)
            finally:
                reset_execution_context(token)
            return ToolMessage(content=text, name=d.tool_name, tool_call_id=scope.tool_call_id)

        return HostTool(
            name=d.tool_name, description=d.description, args_schema=_TaskInput, coroutine=invoke,
            auto_validate=False,
        )

    tools = tuple(wrap_tool(t) for t in cfg.tools) + tuple(wrap_delegate(d) for d in cfg.delegates)
    model = cfg.model_factory()
    if not isinstance(model, ChatModelBase):
        raise TypeError("model_factory must return ChatModelBase")
    # Force empty binding even when AgentLoop would skip it, so pre-bound
    # adapters cannot retain an undisclosed parent tool set.
    wrapped = _BoundModel(model.bind_tools(()), budget, frozenset(t.name for t in tools), set())
    loop = create_harness_loop(
        model=wrapped, tools=tools, system_prompt=cfg.system_prompt,
        checkpointer=InMemoryAgentStore(), max_steps=budget.limits.max_model_calls,
        profile="autonomous", soft_tool_errors=False,
    )
    state = await loop.ainvoke(
        {"messages": [HumanMessage(content=prompt)]}, {"configurable": {"thread_id": run_id}}
    )
    if state.get("__interrupt__") or state.get("qianzhi_stopped_reason"):
        raise AgentBoundaryError("Composed run stopped before completion")
    result = state["messages"][-1]
    if not isinstance(result, AIMessage) or result.tool_calls:
        raise AgentBoundaryError("Composed run did not produce a final answer")
    return result.content
