"""Explicit, metadata-only OpenTelemetry observation of one Harness run.

Importing this module does not import OpenTelemetry. Only the host may configure
a tracer/meter/provider/exporter. No automatic collection, network or content
capture. SDK lifecycle events are not provider billing, security audit receipts
or per-token usage. Context counts are estimates.
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from math import isfinite
from threading import RLock
from time import monotonic_ns, time_ns
from typing import TYPE_CHECKING, Any, Self

from qianzhi_harness.context_window import ContextWindowReport
from qianzhi_harness.events import AgentRunEvent, EventType, RunEvent

if TYPE_CHECKING:
    from qianzhi_harness.context_offload import OffloadReport
    from qianzhi_harness.memory_retrieval import MemoryRetrievalReport


__all__ = ["OpenTelemetryObserver"]

_PREFIX = "qianzhi.harness."
_MAX_NUMBER = (1 << 63) - 1
# One module-level key; no dynamically allocated ContextVar retained per run.
_REPORT_SCOPE: ContextVar[tuple[object, str] | None] = ContextVar("qz_otel_report_scope", default=None)
_START = {
    EventType.RUN_START: "run",
    EventType.MODEL_START: "model",
    EventType.TOOL_START: "tool",
}
_TERMINAL = {
    EventType.RUN_END: ("run", "success"),
    EventType.RUN_ERROR: ("run", "error"),
    EventType.RUN_CANCELLED: ("run", "cancelled"),
    EventType.RUN_SUSPENDED: ("run", "suspended"),
    EventType.MODEL_END: ("model", "success"),
    EventType.MODEL_ERROR: ("model", "error"),
    EventType.MODEL_CANCELLED: ("model", "cancelled"),
    EventType.TOOL_END: ("tool", "success"),
    EventType.TOOL_ERROR: ("tool", "error"),
    EventType.TOOL_CANCELLED: ("tool", "cancelled"),
    EventType.TOOL_SUSPENDED: ("tool", "suspended"),
}
# All labels, fields and names below are finite SDK-owned allowlists.
_ESTIMATORS = frozenset(("utf8-text-estimate", "host-estimator"))
_COMPRESSION_OUTCOMES = frozenset((
    "not_requested", "not_needed", "summarized", "cached", "trimmed_fallback",
    "unavailable", "invalid", "failed_unknown", "cancelled", "blocked",
))
_MEMORY_OUTCOMES = frozenset(("matched", "no_match", "no_query", "denied", "failed", "timeout", "cancelled"))
_CONTEXT_FIELDS = {
    "input_budget": "{token}",
    "estimated_before": "{token}",
    "estimated_after": "{token}",
    "reserved_output_tokens": "{token}",
    "safety_tokens": "{token}",
    "omitted_messages": "{message}",
    "omitted_turns": "{turn}",
    "memory_records": "{record}",
    "compression_attempts": "{attempt}",
    "compressed_messages": "{message}",
    "compressed_turns": "{turn}",
    "compression_input_bytes": "By",
    "compression_output_bytes": "By",
    "compression_duration_ms": "ms",
}
_OFFLOAD_FIELDS = {
    "offloaded_results": "{result}",
    "original_utf8_bytes": "By",
    "projected_utf8_bytes": "By",
    "new_artifacts": "{artifact}",
}
_MEMORY_FIELDS = {
    "query_bytes": "By",
    "records": "{record}",
    "reference_bytes": "By",
    "duration_ms": "ms",
}


def _valid_id(value: Any) -> bool:
    # IDs are used as internal association keys only; never exported.
    return type(value) is str and 0 < len(value) <= 128


def _uint(value: Any) -> bool:
    return type(value) is int and 0 <= value <= _MAX_NUMBER


def _numeric_fields(report: Any, fields: dict[str, str]) -> dict[str, int | float]:
    result: dict[str, int | float] = {}
    for field, unit in fields.items():
        value = getattr(report, field, None)
        if _uint(value) or (unit == "ms" and type(value) is float and isfinite(value) and 0 <= value <= _MAX_NUMBER):
            result[field] = value
    return result


def _actual_cancellation() -> bool:
    try:
        task = asyncio.current_task()
        return task is not None and task.cancelling() > 0
    except RuntimeError:
        return False


@dataclass
class _ActiveSpan:
    kind: str
    invocation_id: str
    start_ns: int
    span: Any
    span_context: Any


class OpenTelemetryObserver:
    """A single-use observer: pass both callback methods to the SAME root run.

    Use a new observer per invocation (including resume). Use a context manager
    to close any incomplete spans. Never share one instance across root runs.
    Report callbacks attach to the root run as events, not to a purported
    provider span: the host may prepare context *before* a model starts.
    Nested agent parent links reflect observed invocation ancestry, not inferred
    delegation-tool edges. Delta events are ignored entirely.

    Supply an already configured tracer and/or meter obtained from a trusted host
    provider. The optional parent_context carries only its parent Span; no
    baggage is copied. Exporter configuration, resource attributes, sampling,
    auth, flush/shutdown, network and retention remain entirely host-owned.
    Use mingjian_metadata=True to route custom span fields through the existing
    Opik/Mingjian metadata namespace (not input/output).
    """

    def __init__(
        self, *, tracer: Any = None, meter: Any = None, parent_context: Any = None,
        mingjian_metadata: bool = False, max_active_spans: int = 1024,
        max_report_events: int = 128,
    ) -> None:
        if tracer is None and meter is None:
            raise ValueError("Supply an explicit OpenTelemetry tracer or meter")
        if type(mingjian_metadata) is not bool:
            raise TypeError("mingjian_metadata must be a boolean")
        if type(max_active_spans) is not int or not 1 <= max_active_spans <= 8192:
            raise ValueError("max_active_spans must be in [1, 8192]")
        if type(max_report_events) is not int or not 0 <= max_report_events <= 1024:
            raise ValueError("max_report_events must be in [0, 1024]")
        try:
            from opentelemetry import context, trace
        except ImportError:
            raise ImportError("OpenTelemetry observation requires the optional opentelemetry-api package") from None

        self._trace = trace
        self._parent = context.Context()
        if parent_context is not None:
            # Keep only trace parent identity, not ambient baggage.
            self._parent = trace.set_span_in_context(trace.get_current_span(parent_context), self._parent)
        self._tracer = tracer
        self._meter = meter
        self._attribute_prefix = ("opik.metadata." if mingjian_metadata else "") + _PREFIX
        self._max_active = max_active_spans
        self._max_report_events = max_report_events
        self._report_events = 0
        self._instruments: dict[str, Any] = {}
        self._lock = RLock()
        self._active: dict[tuple[str, str, str | None], _ActiveSpan] = {}
        self._run_id: str | None = None
        self._root_invocation_id: str | None = None
        self._last_sequence = 0
        self._report_cookie = object()
        self._previous_report_scope: tuple[object, str] | None = None
        self._closed = False
        self._observer_failures = 0
        self._discarded = 0
        self._wall_anchor_ns = time_ns()
        self._mono_anchor_ns = monotonic_ns()

    @property
    def observer_failures(self) -> int:
        """Local count of isolated observer errors; no exception text is retained."""
        return self._observer_failures

    @property
    def discarded_observations(self) -> int:
        """Local count of malformed, out-of-scope or capacity-limited observations."""
        return self._discarded

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _safe(self, callback: Callable[[], Any]) -> Any:
        try:
            return callback()
        except asyncio.CancelledError:
            if _actual_cancellation():
                raise
            self._observer_failures += 1
        except Exception:  # noqa: BLE001 - optional telemetry must never stop SDK execution
            self._observer_failures += 1
        return None

    def _epoch(self, mono: int) -> int:
        # Event clock is process-monotonic. Translate against a local wall-clock
        # anchor for valid OTLP timestamps, without exporting the raw clock.
        return max(1, self._wall_anchor_ns + mono - self._mono_anchor_ns)

    def _attributes(self, values: dict[str, Any]) -> dict[str, Any]:
        return {self._attribute_prefix + key: value for key, value in values.items()}

    def _metric(self, name: str, value: float, unit: str, labels: dict[str, str],
                span_context: Any, *, counter: bool = False) -> None:
        if self._meter is None:
            return

        def record() -> None:
            instrument = self._instruments.get(name)
            if instrument is None:
                factory = self._meter.create_counter if counter else self._meter.create_histogram
                instrument = factory(_PREFIX + name, unit=unit)
                self._instruments[name] = instrument
            emit = instrument.add if counter else instrument.record
            emit(value, attributes={_PREFIX + k: v for k, v in labels.items()}, context=span_context)
        self._safe(record)

    def _start(self, key, kind: str, invocation_id: str, mono: int, parent: Any, depth: int | None) -> None:
        if key in self._active or len(self._active) >= self._max_active:
            self._discarded += 1
            return
        fields = {"kind": kind}
        if depth is not None:
            fields["invocation.depth"] = depth
        attrs = self._attributes(fields)
        # Fixed operation name, never infer model/provider/token usage.
        attrs["gen_ai.operation.name"] = {"run": "invoke_agent", "agent": "invoke_agent",
                                          "model": "chat", "tool": "execute_tool"}[kind]
        span = None
        span_context = parent
        if self._tracer is not None:
            span = self._safe(lambda: self._tracer.start_span(
                _PREFIX + kind, context=parent, attributes=attrs, start_time=self._epoch(mono),
            ))
            if span is not None:
                span_context = self._safe(lambda: self._trace.set_span_in_context(span, parent)) or parent
        self._active[key] = _ActiveSpan(kind, invocation_id, mono, span, span_context)

    def _finish(self, key, outcome: str, mono: int) -> None:
        active = self._active.pop(key, None)
        if active is None:
            self._discarded += 1
            return
        end = max(active.start_ns, mono)
        duration = (end - active.start_ns) / 1_000_000
        labels = {"kind": active.kind, "outcome": outcome}
        if active.span is not None:
            self._safe(lambda: active.span.set_attribute(self._attribute_prefix + "outcome", outcome))
            if outcome == "error":
                self._safe(lambda: active.span.set_status(self._trace.Status(self._trace.StatusCode.ERROR)))
            self._safe(lambda: active.span.end(end_time=self._epoch(end)))
        self._metric("operations", 1, "{operation}", labels, active.span_context, counter=True)
        self._metric("operation.duration", duration, "ms", labels, active.span_context)

    def _close_incomplete(self, mono: int, *, except_key=None, invocation_id=None) -> None:
        # Reverse insertion order ends nested nodes before their root.
        for key in reversed(tuple(self._active)):
            if key != except_key and (invocation_id is None or key[1] == invocation_id):
                self._finish(key, "incomplete", mono)

    def _root(self) -> _ActiveSpan | None:
        if self._root_invocation_id is None:
            return None
        return self._active.get(("run", self._root_invocation_id, None))

    def event_sink(self, event: RunEvent) -> None:
        """SDK event callback. All raw IDs, delta counts and unknown data are excluded."""
        with self._lock:
            self._safe(lambda: self._event(event))

    def _event(self, event: RunEvent) -> None:
        if self._closed:
            return
        if (type(event) not in (RunEvent, AgentRunEvent) or type(event.type) is not EventType
                or not _valid_id(event.run_id) or not _uint(event.sequence) or event.sequence < 1
                or not _uint(event.monotonic_ns)):
            self._discarded += 1
            return
        composed = type(event) is AgentRunEvent
        invocation = event.invocation_id if composed else event.run_id
        parent_invocation = event.parent_invocation_id if composed else None
        depth = event.depth if composed else None
        if (not _valid_id(invocation) or (parent_invocation is not None and not _valid_id(parent_invocation))
                or (composed and (not _uint(depth) or depth > 64))):
            self._discarded += 1
            return
        if self._run_id is None:
            if (event.type != EventType.RUN_START or parent_invocation is not None
                    or invocation != event.run_id or (composed and depth != 0)):
                self._discarded += 1
                return
            self._run_id, self._root_invocation_id = event.run_id, invocation
            self._previous_report_scope = _REPORT_SCOPE.get()
        if event.run_id != self._run_id or event.sequence <= self._last_sequence:
            if _REPORT_SCOPE.get() == (self._report_cookie, self._run_id):
                _REPORT_SCOPE.set(None)
            self._discarded += 1
            return
        _REPORT_SCOPE.set((self._report_cookie, self._run_id))
        self._last_sequence = event.sequence
        if event.type in (EventType.MODEL_DELTA, EventType.MODEL_REASONING_DELTA):
            return
        kind = _START.get(event.type)
        terminal = _TERMINAL.get(event.type)
        if kind is None and terminal is None:
            self._discarded += 1
            return
        kind = kind or terminal[0]
        if kind != "run" and not _valid_id(event.node_id):
            self._discarded += 1
            return
        key = (kind, invocation, None if kind == "run" else event.node_id)
        run_key = ("run", invocation, None)
        if terminal:
            if key not in self._active:
                self._discarded += 1
                return
            if kind == "run":
                root_terminal = invocation == self._root_invocation_id
                if root_terminal:
                    self._close_incomplete(event.monotonic_ns, except_key=key)
                else:
                    self._close_incomplete(event.monotonic_ns, except_key=key, invocation_id=invocation)
                self._finish(key, terminal[1], event.monotonic_ns)
                if root_terminal:
                    self._closed = True
                    self._release_report_scope()
            else:
                self._finish(key, terminal[1], event.monotonic_ns)
            return
        parent = self._parent
        span_kind = kind
        if kind == "run":
            if invocation != self._root_invocation_id:
                parent_span = self._active.get(("run", parent_invocation, None))
                if parent_span is None:
                    self._discarded += 1
                    return
                parent, span_kind = parent_span.span_context, "agent"
        else:
            parent_span = self._active.get(run_key)
            if parent_span is None:
                self._discarded += 1
                return
            parent = parent_span.span_context
        self._start(key, span_kind, invocation, event.monotonic_ns, parent, depth)

    def _record_report(self, category: str, numeric: dict[str, int | float], units: dict[str, str],
                       labels: dict[str, str], extra: dict[str, bool]) -> None:
        with self._lock:
            if self._closed:
                return
            root = self._root()
            if root is None or _REPORT_SCOPE.get() != (self._report_cookie, self._run_id):
                self._discarded += 1
                return
            if root.span is not None and self._report_events < self._max_report_events:
                self._report_events += 1
                attrs = self._attributes({f"{category}.{k}": v for k, v in {**numeric, **labels, **extra}.items()})
                self._safe(lambda: root.span.add_event(_PREFIX + category + ".report", attributes=attrs))
            self._metric(category + ".reports", 1, "{report}", labels, root.span_context, counter=True)
            for name, value in numeric.items():
                self._metric(category + "." + name, value, units[name], labels, root.span_context)

    def context_report_sink(self, report: ContextWindowReport) -> None:
        """ContextWindowMiddleware report callback; only numeric estimates and fixed labels."""
        if type(report) is not ContextWindowReport:
            return
        self._safe(lambda: self._context_report(report))

    def _context_report(self, report: ContextWindowReport) -> None:
        labels = {}
        if type(report.estimator) is str and report.estimator in _ESTIMATORS:
            labels["estimator"] = report.estimator
        outcome = getattr(report, "compression_outcome", None)
        if type(outcome) is str and outcome in _COMPRESSION_OUTCOMES:
            labels["compression.outcome"] = outcome
        fallback = getattr(report, "compression_fallback_reason", None)
        if type(fallback) is str and fallback in ("unavailable", "invalid"):
            labels["compression.fallback_reason"] = fallback
        cache_hit = getattr(report, "compression_cache_hit", None)
        extra = {"compression.cache_hit": cache_hit} if type(cache_hit) is bool else {}
        self._record_report("context", _numeric_fields(report, _CONTEXT_FIELDS), _CONTEXT_FIELDS, labels, extra)

    def offload_report_sink(self, report: OffloadReport) -> None:
        """Context offload report callback; never records artifact refs or content."""
        def observe() -> None:
            from qianzhi_harness.context_offload import OffloadReport

            if type(report) is OffloadReport:
                self._record_report("offload", _numeric_fields(report, _OFFLOAD_FIELDS), _OFFLOAD_FIELDS, {}, {})
        self._safe(observe)

    def memory_report_sink(self, report: MemoryRetrievalReport) -> None:
        """Memory retrieval report callback; no query, memory IDs or record content."""
        def observe() -> None:
            from qianzhi_harness.memory_retrieval import MemoryRetrievalReport

            if type(report) is not MemoryRetrievalReport:
                return
            outcome = report.outcome
            labels = {"outcome": outcome} if type(outcome) is str and outcome in _MEMORY_OUTCOMES else {}
            self._record_report("memory", _numeric_fields(report, _MEMORY_FIELDS), _MEMORY_FIELDS, labels, {})
        self._safe(observe)

    def _release_report_scope(self) -> None:
        if _REPORT_SCOPE.get() == (self._report_cookie, self._run_id):
            _REPORT_SCOPE.set(self._previous_report_scope)

    def close(self) -> None:
        """End incomplete spans; does not flush or shut down the host's providers."""
        with self._lock:
            if not self._closed:
                self._closed = True
                self._close_incomplete(monotonic_ns())
                self._release_report_scope()
