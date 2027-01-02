"""Bounded dynamic Agent routing with explicit host-authorized handoffs.

A target emits a final structured decision, or a trusted synchronous selector
translates its final answer. Only the decision message crosses into a fresh
invocation. Routes and capability grants are fixed by the host, not the model.
This is in-process orchestration, not durable replay or cross-agent tool-state
sharing. External effects may remain if a later hop fails.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from inspect import isawaitable, iscoroutine, iscoroutinefunction
from types import MappingProxyType
from uuid import uuid4

from qianzhi_harness.agent import (
    AbortSignal, Agent, AgentBoundaryError, AgentLimits, _Budget, _CheckedAbort,
    _EMPTY_HISTORY, _HistorySnapshot, _MAX_TEXT, _TaskInput, _check_abort, _execute, _snapshot_history, _tool_ids, _validate_controls,
    _validate_name, _validate_tools,
)
from qianzhi_harness.dispatch import ModelDispatchHooks, _mask_dispatch, _reject_semantic_nesting, _validate_dispatch_hooks
from qianzhi_harness.engine import BaseMessage, HostTool
from qianzhi_harness.engine.streaming import (
    reset_reasoning_sink, reset_stream_sink, set_reasoning_sink, set_stream_sink,
)
from qianzhi_harness.engine.suspend import reset_execution_context, set_execution_context
from qianzhi_harness.events import EventSink, EventType, _Emitter

__all__ = [
    "HandoffTarget", "HandoffDecision", "HandoffStep", "HandoffResult",
    "HandoffError", "HandoffRun",
]


@dataclass(frozen=True)
class HandoffTarget:
    """An explicit host-approved participant and exact capability ceiling."""

    target_id: str
    agent: Agent
    allowed_tools: tuple[HostTool, ...] = ()

    def __post_init__(self) -> None:
        _validate_name(self.target_id)
        if not isinstance(self.agent, Agent):
            raise TypeError("Expected Agent")
        object.__setattr__(self, "allowed_tools", tuple(self.allowed_tools))
        _validate_tools(self.allowed_tools)


@dataclass(frozen=True)
class HandoffDecision:
    """Only message is forwarded; next_target=None explicitly ends the run."""

    next_target: str | None
    message: str

    def __post_init__(self) -> None:
        if self.next_target is not None:
            _validate_name(self.next_target)
        _TaskInput.model_validate({"task": self.message})

    @classmethod
    def from_json(cls, output: str) -> HandoffDecision:
        """Decode exact JSON; no prose extraction, extra fields or duplicate keys."""

        def unique_pairs(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("Duplicate decision field")
                result[key] = value
            return result

        if not isinstance(output, str) or len(output) > _MAX_TEXT:
            raise ValueError("Expected a JSON decision")
        data = json.loads(output, object_pairs_hook=unique_pairs)
        if not isinstance(data, dict) or data.keys() != {"next_target", "message"}:
            raise ValueError("Expected exactly next_target and message")
        return cls(data["next_target"], data["message"])


@dataclass(frozen=True)
class HandoffStep:
    target_id: str
    invocation_id: str


@dataclass(frozen=True)
class HandoffResult:
    run_id: str
    output: str
    steps: tuple[HandoffStep, ...]
    model_calls: int
    tool_calls: int


class HandoffError(AgentBoundaryError):
    """Failed run; no partial message or raw provider exception is returned."""

    def __init__(self, target_id: str, reason: str, *, run_id: str,
                 invocation_id: str | None, model_calls: int, tool_calls: int) -> None:
        super().__init__(f"Handoff stopped at {target_id}: {reason}")
        self.target_id = target_id
        self.reason = reason
        self.run_id = run_id
        self.invocation_id = invocation_id
        self.model_calls = model_calls
        self.tool_calls = tool_calls


@dataclass(frozen=True)
class HandoffRun:
    """Single-use serial dynamic routing with one shared logical call budget.

    routes specifies every target's allowed successor IDs; None is an explicit
    terminal edge. Each target's configured tools and delegation grants must
    fit its host-provided capability ceiling. max_handoffs counts transitions,
    separately from AgentLimits.max_depth (nested Agent delegation).

    The default decision protocol is an exact JSON object with next_target and
    message; the host must instruct its agents accordingly. Alternatively a
    trusted, synchronous selector(target_id, final_answer) returns a
    HandoffDecision. It cannot change configured routes or tool grants.
    A selector is ordinary trusted Python code, not a sandbox. No hidden
    transcript, approval, system prompt, reasoning or tool state is inherited.
    An optional host history_by_target snapshot is explicit per participant,
    not a transcript carried from a previous hop.
    """

    targets: tuple[HandoffTarget, ...]
    routes: Mapping[str, tuple[str | None, ...]]
    entry: str
    max_handoffs: int = 8
    limits: AgentLimits = field(default_factory=AgentLimits)
    selector: Callable[[str, str], HandoffDecision] | None = field(default=None, repr=False)
    event_sink: EventSink | None = field(default=None, repr=False)
    abort_signal: AbortSignal | None = field(default=None, repr=False)
    dispatch_hooks: ModelDispatchHooks | None = field(default=None, repr=False)
    history_by_target: Mapping[str, Sequence[BaseMessage]] | None = field(default=None, repr=False, compare=False)
    _history_snapshots: Mapping[str, _HistorySnapshot] = field(init=False, repr=False, compare=False)
    _used: bool = field(default=False, init=False, repr=False, compare=False)
    _id: str = field(default_factory=lambda: uuid4().hex, init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "targets", tuple(self.targets))
        if not self.targets or any(not isinstance(t, HandoffTarget) for t in self.targets):
            raise ValueError("Expected explicit HandoffTarget participants")
        names = {t.target_id for t in self.targets}
        if len(names) != len(self.targets) or self.entry not in names:
            raise ValueError("Duplicate target or unknown entry")
        if not isinstance(self.limits, AgentLimits):
            raise TypeError("Expected AgentLimits")
        if self.limits.max_depth < 1:
            raise ValueError("Handoff targets require depth >= 1")
        if type(self.max_handoffs) is not int or not 0 <= self.max_handoffs <= 255:
            raise ValueError("max_handoffs must be an integer in [0, 255]")
        if not isinstance(self.routes, Mapping) or set(self.routes) != names:
            raise ValueError("Every target requires an explicit route policy")
        edges = {}
        for name, destinations in self.routes.items():
            if isinstance(destinations, (str, bytes)):
                raise ValueError("Expected a tuple of successor IDs or None")
            values = tuple(destinations)
            if not values or any(v is not None and (not isinstance(v, str) or v not in names) for v in values):
                raise ValueError("Unknown or missing route destination")
            if len(set(values)) != len(values):
                raise ValueError("Duplicate route destination")
            edges[name] = values
        object.__setattr__(self, "routes", MappingProxyType(edges))
        snapshots: dict[str, _HistorySnapshot] = {}
        if self.history_by_target is not None:
            if (not isinstance(self.history_by_target, Mapping)
                    or any(type(name) is not str or name not in names for name in self.history_by_target)):
                raise ValueError("History requires explicit known handoff target IDs")
            snapshots = {name: _snapshot_history(history) for name, history in self.history_by_target.items()}
        object.__setattr__(self, "_history_snapshots", MappingProxyType(snapshots))
        object.__setattr__(self, "history_by_target", MappingProxyType({
            name: tuple(snapshot.messages()) for name, snapshot in snapshots.items()
        }))
        if self.selector is not None and (not callable(self.selector) or iscoroutinefunction(self.selector)):
            raise TypeError("selector must be synchronous")
        _validate_controls(self.event_sink, self.abort_signal)
        _validate_dispatch_hooks(self.dispatch_hooks)

    @property
    def run_id(self) -> str:
        return self._id

    def _select(self, target_id: str, output: str) -> HandoffDecision:
        with _mask_dispatch():
            result = (HandoffDecision.from_json(output) if self.selector is None
                      else self.selector(target_id, output))
        if isawaitable(result):
            if iscoroutine(result):
                result.close()
            raise TypeError("selector must be synchronous")
        if not isinstance(result, HandoffDecision):
            raise TypeError("Expected HandoffDecision")
        # Revalidate even a constructed subclass/instance returned by a host.
        return HandoffDecision(result.next_target, result.message)

    async def run(self, prompt: str) -> HandoffResult:
        _reject_semantic_nesting()
        if self._used:
            raise AgentBoundaryError("HandoffRun is single-use")
        object.__setattr__(self, "_used", True)
        _TaskInput.model_validate({"task": prompt})
        by_name = {t.target_id: t for t in self.targets}
        # Validate all root grants before any target or model starts. Nested
        # delegation independently enforces every transitive grant in _execute.
        for target in self.targets:
            ceiling = _tool_ids(target.allowed_tools)
            config = target.agent.config
            if not _tool_ids(config.tools) <= ceiling or any(
                not _tool_ids(d.allowed_tools) <= ceiling for d in config.delegates
            ):
                raise AgentBoundaryError("Handoff target capability not granted")

        budget = _Budget(self.limits)
        signal = _CheckedAbort(self.abort_signal) if self.abort_signal is not None else None
        observer = _Emitter(self.event_sink, run_id=self._id) if self.event_sink is not None else None
        stream, reasoning = set_stream_sink(None), set_reasoning_sink(None)
        context = set_execution_context(decisions={}, call_id="", step=0)
        target_id, message = self.entry, prompt
        steps: list[HandoffStep] = []

        async def emit(kind: EventType) -> None:
            if observer is not None:
                await observer.emit(kind, invocation_id=self._id, depth=0)

        def failed(reason: str, invocation_id: str | None = None) -> HandoffError:
            return HandoffError(target_id, reason, run_id=self._id, invocation_id=invocation_id,
                                model_calls=budget.model_calls, tool_calls=budget.tool_calls)

        try:
            await emit(EventType.RUN_START)
            while True:
                _check_abort(signal)
                if budget.model_calls >= budget.limits.max_model_calls:
                    raise failed("model-budget-exhausted")
                target = by_name[target_id]
                invocation_id = uuid4().hex
                token = set_execution_context(decisions={}, call_id="", step=0)
                output = None
                try:
                    output = await _execute(
                        target.agent, message, budget, 1, _tool_ids(target.allowed_tools), invocation_id,
                        parent_id=self._id, observer=observer, abort_signal=signal,
                        root_id=self._id, dispatch_hooks=self.dispatch_hooks,
                        history=self._history_snapshots.get(target_id, _EMPTY_HISTORY),
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    # Raise outside the exception handler, so the error does
                    # not retain a provider/host exception as its context.
                    pass
                finally:
                    reset_execution_context(token)
                if output is None:
                    raise failed("invocation-failed", invocation_id)

                _check_abort(signal)
                decision = None
                try:
                    decision = self._select(target_id, output)
                except Exception:
                    pass
                if decision is None:
                    raise failed("invalid-decision", invocation_id)
                _check_abort(signal)
                if decision.next_target not in self.routes[target_id]:
                    raise failed("route-not-authorized", invocation_id)
                steps.append(HandoffStep(target_id, invocation_id))
                if decision.next_target is None:
                    result = HandoffResult(self._id, decision.message, tuple(steps),
                                           budget.model_calls, budget.tool_calls)
                    break
                if len(steps) > self.max_handoffs:
                    raise failed("handoff-budget-exhausted", invocation_id)
                target_id, message = decision.next_target, decision.message
        except asyncio.CancelledError:
            await emit(EventType.RUN_CANCELLED)
            raise
        except Exception:
            await emit(EventType.RUN_ERROR)
            raise
        else:
            await emit(EventType.RUN_END)
            return result
        finally:
            if observer is not None:
                observer.close()
            reset_execution_context(context)
            reset_reasoning_sink(reasoning)
            reset_stream_sink(stream)
