"""No network, model, prompt, tool payload or identifier telemetry tests."""
from __future__ import annotations

import asyncio
import builtins
from dataclasses import replace
from time import monotonic_ns

import pytest
from pydantic import BaseModel

from qianzhi_harness.agent import Agent, AgentConfig, AgentDelegation
from qianzhi_harness.context_window import ContextWindowPolicy, ContextWindowReport
from qianzhi_harness.engine import (
    AIMessage,
    ChatModelBase,
    HostTool,
    HumanMessage,
    InMemoryAgentStore,
    to_openai_messages,
)
from qianzhi_harness.events import EventType, RunEvent
from qianzhi_harness.observability import OpenTelemetryObserver
from qianzhi_harness.runtime import create_harness_loop

_SECRET = "sentinel_never_export"
_PREFIX = "qianzhi.harness."


class ScriptModel(ChatModelBase):
    def __init__(self, responses=()):
        self.responses = list(responses)
        self.calls = []

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.calls.append(to_openai_messages(messages))
        if not self.responses:
            return AIMessage(content=_SECRET + "_output")
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


def _call(name, **args):
    return AIMessage(tool_calls=[{"id": _SECRET + "_call", "name": name, "args": args}])


def _cfg(thread_id=_SECRET + "_thread"):
    return {"configurable": {"thread_id": thread_id}}


def _event(kind, seq, *, run_id=_SECRET + "_run", node_id=None, count=None):
    return RunEvent(kind, run_id, seq, monotonic_ns(), node_id, count)


def _report(estimator="host-estimator", value=300):
    return ContextWindowReport(200, value, 90, 40, 10, 3, 1, 0, estimator)


@pytest.fixture
def otel():
    pytest.importorskip("opentelemetry.sdk")
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    exporter = InMemorySpanExporter()
    reader = InMemoryMetricReader()
    resource = Resource({"service.name": "harness-test"})
    trace_provider = TracerProvider(resource=resource)
    trace_provider.add_span_processor(SimpleSpanProcessor(exporter))
    meter_provider = MeterProvider(resource=resource, metric_readers=[reader])
    yield trace_provider.get_tracer("qianzhi.harness.test"), meter_provider.get_meter("qianzhi.harness.test"), exporter, reader
    trace_provider.shutdown()
    meter_provider.shutdown()


def test_import_no_default_observation_and_explicit_provider_required(monkeypatch):
    with pytest.raises(ValueError, match="explicit"):
        OpenTelemetryObserver()
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "opentelemetry":
            raise ImportError("optional package absent")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(ImportError, match="optional opentelemetry-api"):
        OpenTelemetryObserver(tracer=object())


async def test_loop_spans_context_events_metrics_and_secret_free(otel):
    tracer, meter, exporter, reader = otel
    side_effects = []

    async def lookup(args, scope):
        side_effects.append((args, scope.tool_call_id))
        return _SECRET + "_result"

    class Query(BaseModel):
        q: str

    tool = HostTool(_SECRET + "_tool", coroutine=lookup, args_schema=Query, description=_SECRET + "_description")
    model = ScriptModel([_call(tool.name, q=_SECRET + "_arg")])
    history = [
        HumanMessage(content="initial"),
        AIMessage(content="first answer"),
        HumanMessage(content=_SECRET * 2000),
        AIMessage(content="old answer"),
        HumanMessage(content=_SECRET + "_current"),
    ]
    with OpenTelemetryObserver(tracer=tracer, meter=meter, mingjian_metadata=True) as observer:
        loop = create_harness_loop(
            model=model, tools=[tool], checkpointer=InMemoryAgentStore(), system_prompt=_SECRET + "_system",
            context_policy=ContextWindowPolicy(3000, 300, allow_history_compaction=True),
            context_report_sink=observer.context_report_sink,
        )
        result = await loop.ainvoke({"messages": history}, _cfg(), event_sink=observer.event_sink)
        assert result["messages"][-1].content == _SECRET + "_output"
        assert len(side_effects) == 1 and len(model.calls) == 2
        assert observer.observer_failures == 0
    spans = exporter.get_finished_spans()
    assert sorted(span.name for span in spans) == sorted([_PREFIX + x for x in ("run", "model", "tool", "model")])
    root = next(s for s in spans if s.name == _PREFIX + "run")
    assert {s.context.trace_id for s in spans} == {root.context.trace_id}
    assert all(s.parent.span_id == root.context.span_id for s in spans if s is not root)
    assert all(s.end_time >= s.start_time for s in spans)
    assert all(s.attributes["opik.metadata." + _PREFIX + "outcome"] == "success" for s in spans)
    reports = [e for e in root.events if e.name == _PREFIX + "context.report"]
    assert len(reports) == 2
    first = reports[0].attributes
    p = "opik.metadata." + _PREFIX + "context."
    assert first[p + "estimated_before"] > first[p + "input_budget"] >= first[p + "estimated_after"]
    assert first[p + "omitted_turns"] >= 1
    assert all(key.startswith(p) for key in first)
    assert _SECRET not in "".join(s.to_json() for s in spans)
    md = reader.get_metrics_data()
    metrics_text = md.to_json()
    assert _SECRET not in metrics_text
    assert "qianzhi.harness.operation.duration" in metrics_text
    assert "qianzhi.harness.context.estimated_before" in metrics_text
    assert "gen_ai.usage" not in metrics_text


async def test_actual_composed_agent_spans_match_invocation_ancestry(otel):
    tracer, meter, exporter, _ = otel
    child = Agent(AgentConfig("secret_child", lambda: ScriptModel([AIMessage(content=_SECRET + "_child")])))
    parent = Agent(AgentConfig(
        "secret_parent",
        lambda: ScriptModel([_call("delegate_secret", task=_SECRET + "_subtask"), AIMessage(content="done")]),
        delegates=(AgentDelegation("delegate_secret", child),),
    ))
    with OpenTelemetryObserver(tracer=tracer, meter=meter) as observer:
        result = await parent.run(_SECRET + "_root", event_sink=observer.event_sink)
    assert result.output == "done"
    spans = exporter.get_finished_spans()
    run = next(s for s in spans if s.name.endswith(".run"))
    agent = next(s for s in spans if s.name.endswith(".agent"))
    assert agent.parent.span_id == run.context.span_id
    assert agent.attributes[_PREFIX + "invocation.depth"] == 1
    assert sum(s.parent is not None and s.parent.span_id == agent.context.span_id for s in spans) == 1
    assert sum(s.name.endswith(".model") for s in spans) == 3
    assert _SECRET not in "".join(s.to_json() for s in spans)


async def test_model_error_status_without_error_payload_and_observer_failures_do_not_replay(otel):
    tracer, meter, exporter, _ = otel
    failing = ScriptModel([RuntimeError(_SECRET + "_exception")])
    loop = create_harness_loop(model=failing, checkpointer=InMemoryAgentStore())
    with OpenTelemetryObserver(tracer=tracer, meter=meter) as observer, pytest.raises(RuntimeError, match=_SECRET):
        await loop.ainvoke({"messages": [HumanMessage(content=_SECRET)]}, _cfg(), event_sink=observer.event_sink)
    spans = exporter.get_finished_spans()
    assert {s.attributes[_PREFIX + "outcome"] for s in spans} == {"error"}
    assert all(s.status.status_code.name == "ERROR" and not s.status.description for s in spans)
    assert _SECRET not in "".join(s.to_json() for s in spans)

    class BadTracer:
        def start_span(self, *_args, **_kw):
            raise RuntimeError(_SECRET)

    class BadMeter:
        def create_counter(self, *_args, **_kw):
            raise RuntimeError(_SECRET)

        def create_histogram(self, *_args, **_kw):
            raise asyncio.CancelledError()

    invoked = []

    async def tool(args, scope):
        invoked.append(True)
        return _SECRET

    model = ScriptModel([_call("tool")])
    with OpenTelemetryObserver(tracer=BadTracer(), meter=BadMeter()) as bad:
        loop2 = create_harness_loop(
            model=model, tools=[HostTool("tool", coroutine=tool)], checkpointer=InMemoryAgentStore(),
            context_policy=ContextWindowPolicy(3000, 300), context_report_sink=bad.context_report_sink,
        )
        result = await loop2.ainvoke({"messages": [HumanMessage(content="test")]}, _cfg(), event_sink=bad.event_sink)
        assert bad.observer_failures > 0
    assert result["messages"][-1].content == _SECRET + "_output"
    assert invoked == [True] and len(model.calls) == 2


def test_single_use_drop_wrong_event_run_labels_deltas_and_close_incomplete(otel):
    tracer, meter, exporter, reader = otel
    obs = OpenTelemetryObserver(tracer=tracer, meter=meter, max_active_spans=2, max_report_events=1)
    obs.event_sink(_event(EventType.RUN_START, 1))
    obs.context_report_sink(_report(estimator=_SECRET))
    obs.context_report_sink(_report())  # second report metrics still allowed but event capped
    obs.event_sink(_event(EventType.MODEL_START, 2, node_id=_SECRET + "_node"))
    obs.event_sink(_event(EventType.MODEL_DELTA, 3, node_id=_SECRET + "_node", count=30000))
    obs.event_sink(_event(EventType.MODEL_REASONING_DELTA, 4, node_id=_SECRET + "_node", count=40000))
    obs.event_sink(_event(EventType.TOOL_START, 5, node_id=_SECRET + "_overflow"))
    obs.event_sink(_event(EventType.RUN_START, 1, run_id=_SECRET + "_another"))
    obs.context_report_sink(_report(value=9999))  # wrong run in this context
    obs.close()
    obs.close()
    obs.event_sink(_event(EventType.RUN_START, 6))
    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    root = next(s for s in spans if s.name.endswith(".run"))
    assert len(root.events) == 1
    assert all(s.attributes[_PREFIX + "outcome"] == "incomplete" for s in spans)
    serialized = "".join(s.to_json() for s in spans) + reader.get_metrics_data().to_json()
    assert _SECRET not in serialized and "reasoning" not in serialized
    assert "9999" not in str(root.events[0].attributes.values())
    assert obs.discarded_observations == 3


def test_explicit_parent_context_propagates_trace_not_baggage(otel):
    from opentelemetry import baggage, context, trace

    tracer, _, exporter, _ = otel
    parent = tracer.start_span("host")
    root_context = trace.set_span_in_context(parent, context.Context())
    root_context = baggage.set_baggage("private", _SECRET, root_context)

    seen_parent_contexts = []

    class CaptureTracer:
        def start_span(self, name, *, context, **kwargs):
            seen_parent_contexts.append(context)
            return tracer.start_span(name, context=context, **kwargs)

    with OpenTelemetryObserver(tracer=CaptureTracer(), parent_context=root_context) as obs:
        obs.event_sink(_event(EventType.RUN_START, 1))
        obs.event_sink(_event(EventType.RUN_END, 2))
    child = exporter.get_finished_spans()[0]
    assert child.context.trace_id == parent.get_span_context().trace_id
    assert child.parent.span_id == parent.get_span_context().span_id
    assert baggage.get_all(seen_parent_contexts[0]) == {}
    assert _SECRET not in child.to_json()
    parent.end()


def test_structured_offload_and_retrieval_report_allowlists(otel):
    from qianzhi_harness.context_offload import OffloadReport
    from qianzhi_harness.memory_retrieval import MemoryRetrievalReport

    tracer, meter, exporter, reader = otel
    with OpenTelemetryObserver(tracer=tracer, meter=meter) as obs:
        obs.event_sink(_event(EventType.RUN_START, 1))
        obs.offload_report_sink(OffloadReport(
            offloaded_results=2, original_utf8_bytes=4096, projected_utf8_bytes=256, new_artifacts=1,
        ))
        obs.memory_report_sink(MemoryRetrievalReport(
            outcome="matched", query_bytes=30, records=2, reference_bytes=90, duration_ms=1.25,
        ))
        # Exact frozen report accepted; unrecognized strings and invalid counts never exported.
        obs.memory_report_sink(MemoryRetrievalReport(
            outcome=_SECRET, query_bytes=-1, records=0, reference_bytes=0, duration_ms=float("nan"),
        ))
        obs.context_report_sink(replace(_report(), compression_outcome="summarized",
                                        compression_attempts=1, compressed_turns=2))
        obs.event_sink(_event(EventType.RUN_END, 2))
    events = exporter.get_finished_spans()[0].events
    assert [e.name for e in events] == [_PREFIX + n + ".report" for n in ("offload", "memory", "memory", "context")]
    assert events[0].attributes[_PREFIX + "offload.original_utf8_bytes"] == 4096
    assert events[1].attributes[_PREFIX + "memory.outcome"] == "matched"
    assert _PREFIX + "memory.query_bytes" not in events[2].attributes
    assert _PREFIX + "memory.duration_ms" not in events[2].attributes
    assert events[3].attributes[_PREFIX + "context.compression_attempts"] == 1
    assert _SECRET not in reader.get_metrics_data().to_json()


def test_otlp_serialization_no_external_network_mingjian_compatibility(otel):
    pytest.importorskip("opentelemetry.exporter.otlp.proto.common")
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
        ExportTraceServiceRequest,
    )

    tracer, _, exporter, _ = otel
    with OpenTelemetryObserver(tracer=tracer, mingjian_metadata=True) as obs:
        obs.event_sink(_event(EventType.RUN_START, 1))
        obs.context_report_sink(_report())
        obs.event_sink(_event(EventType.RUN_END, 2))
    wire = encode_spans(exporter.get_finished_spans()).SerializeToString()
    parsed = ExportTraceServiceRequest.FromString(wire)
    spans = parsed.resource_spans[0].scope_spans[0].spans
    assert len(spans) == 1 and len(spans[0].trace_id) == 16 and len(spans[0].span_id) == 8
    assert {attr.key for attr in spans[0].attributes} == {
        "opik.metadata.qianzhi.harness.kind", "opik.metadata.qianzhi.harness.outcome", "gen_ai.operation.name",
    }
    assert spans[0].events[0].name == _PREFIX + "context.report"
    assert _SECRET.encode() not in wire



def test_api_only_meter_and_nested_scope_no_cross_run_reports():
    pytest.importorskip("opentelemetry")
    output = []

    class Instrument:
        def __init__(self, name):
            self.name = name

        def record(self, value, *, attributes, context):
            output.append((self.name, value, attributes))

        add = record

    class Meter:
        def create_counter(self, name, *, unit):
            return Instrument(name)

        create_histogram = create_counter

    with OpenTelemetryObserver(meter=Meter()) as a:
        a.event_sink(_event(EventType.RUN_START, 1, run_id="a"))
        a.context_report_sink(_report(value=305))
        with OpenTelemetryObserver(meter=Meter()) as b:
            b.event_sink(_event(EventType.RUN_START, 1, run_id="b"))
            a.context_report_sink(_report(value=9999))  # b is active in this context
            b.context_report_sink(_report(value=306))
            b.event_sink(_event(EventType.RUN_END, 2, run_id="b"))
        a.context_report_sink(_report(value=307))  # nested scope restored
        a.event_sink(_event(EventType.RUN_END, 2, run_id="a"))
    assert [v for n, v, _ in output if n == _PREFIX + "context.estimated_before"] == [305, 306, 307]
    assert a.discarded_observations == 1


async def test_cancellation_outcomes_are_not_success_and_not_swallowed(otel):
    tracer, meter, exporter, _ = otel
    started = asyncio.Event()

    class WaitingModel(ScriptModel):
        async def ainvoke(self, messages):
            started.set()
            await asyncio.Event().wait()

    loop = create_harness_loop(model=WaitingModel(), checkpointer=InMemoryAgentStore())
    with OpenTelemetryObserver(tracer=tracer, meter=meter) as observer:
        task = asyncio.create_task(loop.ainvoke(
            {"messages": [HumanMessage(content=_SECRET)]}, _cfg(), event_sink=observer.event_sink,
        ))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    spans = exporter.get_finished_spans()
    assert {s.attributes[_PREFIX + "outcome"] for s in spans} == {"cancelled"}
    assert {s.name for s in spans} == {_PREFIX + "run", _PREFIX + "model"}
    assert _SECRET not in "".join(s.to_json() for s in spans)
