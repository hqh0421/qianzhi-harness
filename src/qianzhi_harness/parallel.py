"""Host-planned bounded parallel Agent execution; no automatic replay or reducer writes.

Each task uses the existing serial AgentLoop and exact host-granted capabilities.
The batch shares one SDK call-count budget and event root inside one event loop.
A failed batch has no joined output; already-dispatched external effects may remain.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from uuid import uuid4

from qianzhi_harness.agent import (
    AbortSignal, Agent, AgentBoundaryError, AgentLimits, _Budget, _CheckedAbort,
    _HistorySnapshot, _TaskInput, _check_abort, _execute, _snapshot_history, _tool_ids, _validate_controls,
    _validate_name, _validate_tools,
)
from qianzhi_harness.dispatch import ModelDispatchHooks, _reject_semantic_nesting, _validate_dispatch_hooks
from qianzhi_harness.engine import BaseMessage, HostTool
from qianzhi_harness.engine.streaming import (
    reset_reasoning_sink, reset_stream_sink, set_reasoning_sink, set_stream_sink,
)
from qianzhi_harness.engine.suspend import reset_execution_context, set_execution_context
from qianzhi_harness.events import EventSink, EventType, _Emitter

__all__ = ["AgentTask", "ParallelAgentRun", "ParallelAgentResult",
           "ParallelTaskResult", "ParallelAgentError"]


@dataclass(frozen=True)
class AgentTask:
    """Host-defined task and exact grant; optional completed history is snapshotted."""

    task_id: str
    agent: Agent
    prompt: str
    allowed_tools: tuple[HostTool, ...] = ()
    history: tuple[BaseMessage, ...] = field(default=(), repr=False, compare=False)
    _history_snapshot: _HistorySnapshot = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _validate_name(self.task_id)
        if not isinstance(self.agent, Agent):
            raise TypeError("Expected Agent")
        _TaskInput.model_validate({"task": self.prompt})
        object.__setattr__(self, "allowed_tools", tuple(self.allowed_tools))
        _validate_tools(self.allowed_tools)
        snapshot = _snapshot_history(self.history)
        object.__setattr__(self, "_history_snapshot", snapshot)
        object.__setattr__(self, "history", tuple(snapshot.messages()))


@dataclass(frozen=True)
class ParallelTaskResult:
    task_id: str
    invocation_id: str
    output: str


@dataclass(frozen=True)
class ParallelAgentResult:
    run_id: str
    tasks: tuple[ParallelTaskResult, ...]
    model_calls: int
    tool_calls: int


class ParallelAgentError(AgentBoundaryError):
    """A failed join; no branch text, partial result, or raw exception is exposed."""

    def __init__(self, task_id: str, *, run_id: str, invocation_id: str, model_calls: int, tool_calls: int):
        super().__init__(f"Parallel task {task_id} failed; join withheld")
        self.task_id = task_id
        self.run_id = run_id
        self.invocation_id = invocation_id
        self.model_calls = model_calls
        self.tool_calls = tool_calls


@dataclass
class _BatchAbort:
    signal: AbortSignal | None
    failure: tuple[str, str] | None = None

    def check(self) -> None:
        if self.failure is not None:
            raise asyncio.CancelledError()
        _check_abort(self.signal)

    def stop(self, task_id: str, status: str) -> None:
        if self.failure is None:
            self.failure = (task_id, status)


@dataclass(frozen=True)
class ParallelAgentRun:
    """Single-use fork/join; bounded in-process execution, all-success output only.

    Concurrency is selected by the trusted host. Per-batch counts and grants are
    not token or currency budgets or a Python sandbox. Hooks and tool adapters must
    be safe under concurrent invocations. Cancellation drains cooperative children;
    it does not undo side effects or guarantee termination of blocking host code.
    """

    tasks: tuple[AgentTask, ...]
    max_concurrency: int
    limits: AgentLimits = field(default_factory=AgentLimits)
    event_sink: EventSink | None = field(default=None, repr=False)
    abort_signal: AbortSignal | None = field(default=None, repr=False)
    dispatch_hooks: ModelDispatchHooks | None = field(default=None, repr=False)
    _used: bool = field(default=False, init=False, repr=False, compare=False)
    _id: str = field(default_factory=lambda: uuid4().hex, init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "tasks", tuple(self.tasks))
        if not isinstance(self.limits, AgentLimits):
            raise TypeError("Expected AgentLimits")
        if not self.tasks or any(not isinstance(t, AgentTask) for t in self.tasks):
            raise ValueError("Expected nonempty explicit AgentTask tuple")
        if len(self.tasks) > self.limits.max_model_calls:
            raise ValueError("At least one model-call slot is needed per task")
        if type(self.max_concurrency) is not int or not 1 <= self.max_concurrency <= len(self.tasks):
            raise ValueError("Invalid max_concurrency")
        if self.limits.max_depth < 1:
            raise ValueError("Parallel tasks require depth >= 1")
        if len({t.task_id for t in self.tasks}) != len(self.tasks):
            raise ValueError("Duplicate task ID")
        _validate_controls(self.event_sink, self.abort_signal)
        _validate_dispatch_hooks(self.dispatch_hooks)

    @property
    def run_id(self) -> str:
        """Opaque root invocation ID, available before dispatch for host correlation."""
        return self._id

    async def run(self) -> ParallelAgentResult:
        _reject_semantic_nesting()
        if self._used:
            raise AgentBoundaryError("ParallelAgentRun is single-use")
        object.__setattr__(self, "_used", True)
        # Reject an invalid root grant anywhere in the batch before starting a model.
        # Deeper delegation keeps the existing per-invocation grant checks.
        for task in self.tasks:
            ceiling = _tool_ids(task.allowed_tools)
            config = task.agent.config
            if not _tool_ids(config.tools) <= ceiling or any(
                not _tool_ids(d.allowed_tools) <= ceiling for d in config.delegates
            ):
                raise AgentBoundaryError("Parallel task capability not granted")

        budget = _Budget(self.limits)
        signal = _CheckedAbort(self.abort_signal) if self.abort_signal is not None else None
        batch = _BatchAbort(signal)
        observer = _Emitter(self.event_sink, run_id=self._id) if self.event_sink is not None else None
        stream, reasoning = set_stream_sink(None), set_reasoning_sink(None)
        context = set_execution_context(decisions={}, call_id="", step=0)
        invocation_ids = tuple(uuid4().hex for _ in self.tasks)

        async def emit(kind: EventType) -> None:
            if observer is not None:
                await observer.emit(kind, invocation_id=self._id, depth=0)

        async def invoke(index: int) -> ParallelTaskResult | None:
            task = self.tasks[index]
            invocation_id = invocation_ids[index]
            token = set_execution_context(decisions={}, call_id="", step=0)
            try:
                batch.check()
                output = await _execute(
                    task.agent, task.prompt, budget, 1, _tool_ids(task.allowed_tools), invocation_id,
                    parent_id=self._id, observer=observer, abort_signal=batch,
                    root_id=self._id, dispatch_hooks=self.dispatch_hooks, history=task._history_snapshot,
                )
                batch.check()
                return ParallelTaskResult(task.task_id, invocation_id, output)
            except asyncio.CancelledError:
                batch.stop(task.task_id, "cancelled")
                raise
            except Exception:
                batch.stop(task.task_id, "failed")
                return None
            finally:
                reset_execution_context(token)

        try:
            await emit(EventType.RUN_START)
            batch.check()
            results: dict[int, ParallelTaskResult] = {}
            active: dict[asyncio.Task, int] = {}
            next_index = 0
            # TaskGroup owns and drains all started tasks even if the parent is
            # cancelled repeatedly. Only max_concurrency tasks are created.
            async with asyncio.TaskGroup() as group:
                while next_index < len(self.tasks) or active:
                    while (batch.failure is None and next_index < len(self.tasks)
                           and len(active) < self.max_concurrency):
                        batch.check()
                        child = group.create_task(invoke(next_index))
                        active[child] = next_index
                        next_index += 1
                    if not active:
                        break
                    done, _ = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
                    for child in done:
                        index = active.pop(child)
                        if child.cancelled():
                            batch.stop(self.tasks[index].task_id, "cancelled")
                        else:
                            result = child.result()
                            if result is not None:
                                results[index] = result
                    if batch.failure is not None:
                        for child in active:
                            child.cancel()
                        break

            if batch.failure is not None:
                task_id, state = batch.failure
                if state == "cancelled":
                    raise asyncio.CancelledError()
                failed_index = next(i for i, task in enumerate(self.tasks) if task.task_id == task_id)
                raise ParallelAgentError(
                    task_id, run_id=self._id, invocation_id=invocation_ids[failed_index],
                    model_calls=budget.model_calls, tool_calls=budget.tool_calls,
                )
            batch.check()
            if len(results) != len(self.tasks):
                raise AgentBoundaryError("Parallel join incomplete")
            result = ParallelAgentResult(
                self._id, tuple(results[i] for i in range(len(self.tasks))),
                budget.model_calls, budget.tool_calls,
            )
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
