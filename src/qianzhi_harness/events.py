"""Run-scoped, content-free execution events (not an OpenTelemetry exporter).

No automatic collection or external export. Hosts may subscribe explicitly; text
and reasoning remain separate opt-in stream sinks. Events never include model
names, tool names/arguments/results, state, credentials, URLs or exception text.
"""
from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from inspect import isawaitable
from time import monotonic_ns
from uuid import uuid4

from qianzhi_harness.dispatch import _mask_dispatch


class EventType(StrEnum):
    RUN_START = "run.start"
    RUN_END = "run.end"
    RUN_ERROR = "run.error"
    RUN_CANCELLED = "run.cancelled"
    RUN_SUSPENDED = "run.suspended"
    MODEL_START = "model.start"
    MODEL_END = "model.end"
    MODEL_ERROR = "model.error"
    MODEL_CANCELLED = "model.cancelled"
    MODEL_DELTA = "model.delta"
    MODEL_REASONING_DELTA = "model.reasoning_delta"
    TOOL_START = "tool.start"
    TOOL_END = "tool.end"
    TOOL_ERROR = "tool.error"
    TOOL_CANCELLED = "tool.cancelled"
    TOOL_SUSPENDED = "tool.suspended"


@dataclass(frozen=True, slots=True)
class RunEvent:
    type: EventType
    run_id: str
    sequence: int
    monotonic_ns: int
    node_id: str | None = None
    character_count: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentRunEvent(RunEvent):
    """Composed invocation coordinates without changing core RunEvent shape."""

    invocation_id: str
    parent_invocation_id: str | None
    depth: int


EventSink = Callable[[RunEvent], None | Awaitable[None]]


class _Emitter:
    def __init__(self, sink: EventSink, *, run_id: str | None = None) -> None:
        self._sink: EventSink | None = sink
        self._lock = asyncio.Lock()
        self._sequence = 0
        self._run_id = run_id if run_id is not None else uuid4().hex

    async def emit(
        self, kind: EventType, *, node_id: str | None = None, count: int | None = None,
        invocation_id: str | None = None, parent_invocation_id: str | None = None, depth: int | None = None,
    ) -> None:
        async with self._lock:
            if self._sink is None:
                return
            self._sequence += 1
            event: RunEvent
            if invocation_id is None:
                event = RunEvent(kind, self._run_id, self._sequence, monotonic_ns(), node_id, count)
            else:
                if depth is None:
                    raise ValueError("Composed events require invocation depth")
                event = AgentRunEvent(kind, self._run_id, self._sequence, monotonic_ns(), node_id, count,
                                      invocation_id=invocation_id, parent_invocation_id=parent_invocation_id, depth=depth)
            try:
                with _mask_dispatch():
                    result = self._sink(event)
                    if isawaitable(result):
                        await result
            except asyncio.CancelledError:
                # An observer can itself await a cancelled future or raise
                # CancelledError. Isolate that failure unless this execution
                # task was actually cancelled.
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise
                self._sink = None
            except Exception:  # noqa: BLE001 - observer is deliberately isolated
                # Telemetry failure must not turn an already-executed tool into
                # a failed/replayable tool. Disable the failed observer.
                self._sink = None

    def close(self) -> None:
        self._sink = None


_emitter: contextvars.ContextVar[_Emitter | None] = contextvars.ContextVar("qz_run_events", default=None)
_model_node: contextvars.ContextVar[str | None] = contextvars.ContextVar("qz_model_node", default=None)


def start_observing(sink: EventSink | None, *, run_id: str | None = None):
    emitter = _Emitter(sink, run_id=run_id) if sink is not None else None
    return emitter, _emitter.set(emitter), _model_node.set(None)


def stop_observing(emitter, token, node_token) -> None:
    if emitter is not None:
        emitter.close()
    _model_node.reset(node_token)
    _emitter.reset(token)


def new_node_id() -> str | None:
    return uuid4().hex if _emitter.get() is not None else None


def set_model_node(node_id: str | None):
    return _model_node.set(node_id)


def reset_model_node(token) -> None:
    _model_node.reset(token)


async def emit_event(kind: EventType, *, node_id: str | None = None, count: int | None = None) -> None:
    emitter = _emitter.get()
    if emitter is not None:
        await emitter.emit(kind, node_id=node_id, count=count)


async def emit_model_delta(kind: EventType, text: str) -> None:
    node_id = _model_node.get()
    if node_id is not None and text:
        await emit_event(kind, node_id=node_id, count=len(text))
