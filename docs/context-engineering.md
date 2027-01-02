# Layered context engineering

**English** | [简体中文](context-engineering.zh-CN.md)

Context is not a global message list. The host chooses identity, scope, persistence and authorization; the model receives a temporary projection of that state.

| Layer | Lifetime | SDK responsibility |
| --- | --- | --- |
| Run | One invocation | Token budget, tool-call/result pairing, temporary projection and bounded auxiliary work |
| Session/thread | Multiple turns | Full canonical history via checkpointing; optional whole-turn compaction and durable result references |
| Principal / collection | Multiple sessions | Explicitly authorized bounded retrieval through a replaceable memory interface |
| Organization / workspace | Business policy and knowledge lifecycle | Host-controlled authorization and delegated retrieval; no implicit cross-user or cross-tenant sharing |

Raw messages, approvals, operation receipts and business state are not replaced by a model-generated summary. A summary may omit or distort details. Treat it and retrieved text as untrusted reference material, not a grant or authoritative fact. Re-read the original evidence when the decision requires it. The host is responsible for retention, encryption, physical deletion, identity and authorization policy; the SDK's SQLite partitioning is not an identity provider or operating-system sandbox.

## High-code usage (0.5 development checkout)

```bash
python -m pip install .
python examples/context_engineering.py
```

The offline example invokes the actual SDK with a scripted model, calls a real Python tool, archives its large text result, reads an explicitly authorized range, retrieves a prior memory, creates a structured historical summary and verifies the original SQLite checkpoint. No network or model credentials are required.

- `ContextWindowPolicy(..., semantic_compaction=SemanticCompaction(summarizer=...))` runs one bounded, separately admitted async summary by default when the final provider input exceeds its configured budget. The optional `ModelSemanticSummarizer` accepts a dedicated explicit model adapter with no tools/stream, no hidden retries, a real output cap and strict completion. Core deterministic trimming remains unchanged when not selected; an invalid completed summary may fall back only if explicitly configured. Unknown dispatch outcomes stop. The temporary in-invocation cache is not a long-term summary store. Source refs label selected input messages, not permanent retrieval capabilities. Archive-bearing turns keep their actual pointer intact. The composed `AgentConfig` currently rejects model-assisted compaction: use the explicit `AgentLoop` interface until shared composed budgets account for auxiliary calls.
- `ToolResultOffloadMiddleware(OffloadBinding(scope, conversation_id), SqliteOffloadStore(...), tool_names=(...), authorize_read=...)` archives only explicitly selected successful text tool results. Without an authorizer the agent has no archive-read tool. The host authorizes every bounded range; references are opaque and scoped to the conversation. This preserves original checkpoints and may duplicate data on disk; it is not checkpoint deletion or binary attachment storage.
- `MemoryRetrievalMiddleware(ScopedMemory(...), backend, authorize=...)` searches the current canonical user query under the host-selected binding. `SqliteLexicalMemoryStore` provides bounded local lexical search (including Chinese bigrams); implement `MemoryRetriever.search(scope, query, limit=...)` for an authorized semantic backend. Retrieval does not write memories; no implicit semantic service or lexical fallback on remote errors. Do not pass both this and bulk `scoped_memory` to the factory.
- `create_harness_loop(context_policy=..., tool_offload=..., memory_retrieval=...)` enforces same-thread binding, runs offload then retrieval, then applies the strict final projection budget. Both options are off by default.

## Telemetry hookup

Install `.[otel]` for the optional API. Configure the OpenTelemetry tracer, meter and exporter in the host (no exporter is created by the SDK). In a single root invocation, use:

```python
with OpenTelemetryObserver(tracer=tracer, meter=meter, mingjian_metadata=True) as observer:
    # Pass the callbacks when building each respective middleware / loop.
    # context_report_sink=observer.context_report_sink
    # ToolResultOffloadMiddleware(..., report_sink=observer.offload_report_sink)
    # MemoryRetrievalMiddleware(..., report_sink=observer.memory_report_sink)
    result = await loop.ainvoke(value, config, event_sink=observer.event_sink)
```

The observer maps supported core Agent/model/tool events to linked spans and records context metrics. Graph, MCP and A2A protocol-specific spans require separate instrumentation; no unobserved operation is invented. `mingjian_metadata=True` uses Mingjian's `opik.metadata.*` mapping namespace for span metadata. This is wire-compatible OTLP metadata, not a claim of deployed ingestion or complete governance. The host must configure and authorize the Collector or backend, its credentials, approved resource attributes and retention policy.

## Optional enterprise integration

Keep the SDK usable in local/offline applications without a knowledge server. For an enterprise deployment, define a trusted retrieval adapter backed by an existing knowledge service (for example Zhixu). The host owns credentials, maps authenticated tenant, principal and collection to an authorized dataset, sends only the required query and budget, and verifies response identity, evidence IDs and current availability. Retrieval must fail closed on a scope mismatch, unavailable authorization or invalid result; a model may not choose the scope or endpoints. A generic memory interface does not by itself prove compatibility with any deployed backend.

Tracing and governance are separate from the storage and model path. Hosts may connect an explicit metadata-only OpenTelemetry exporter to a collector or governance platform (for example Mingjian). Do not export raw messages, query strings, artifact data, credentials or model reasoning. Estimates are not verified provider usage or billing receipts. Consent and data lifecycle remain host responsibilities.

## Acceptance criteria

Compare identical tasks with deterministic trimming, structured summarization and appropriate offload/retrieval enabled. Record projected input size, actual provider-reported usage separately, auxiliary model invocations, latency, task/evidence correctness and permission-denial results. Exercise multi-turn history, tool batches, repeat/resume, revoked permissions, independent sessions with the same principal, and different principals/tenants. Measure usefulness on representative business tasks before claiming quality or cost gains.
