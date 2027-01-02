# Qianzhi Harness Roadmap

**English** | [简体中文](ROADMAP.zh-CN.md)

Qianzhi Harness is an embeddable, open agent execution SDK. Our goal is to make agents reliable at real work: execute and recover safely, manage their context intelligently, and collaborate across teams and frameworks.

This roadmap is directional, not a release commitment. Completed capabilities are documented in the [README](../README.md); unchecked milestones are work to be implemented and verified.

## Three enduring research directions

1. **Durable execution and recovery.** Long-running work, checkpoints, cancellation, approvals, durable operation records and verified receipts. Unknown external effects must not be automatically repeated.
2. **Context engineering and model-aware harnesses.** Composable context and memory, source-preserving work logs, adaptive tool and planning policies, model-specific evaluation and efficient token budgets.
3. **Organizational agent collaboration.** Explicit delegation, shared budgets, independently authorized participants, structured deliverables and verifiable acceptance. Build an open A2A collaboration network on standard interoperability, not a proprietary transport.

## Milestones

### 0.3 — High-code interoperability foundation

- [x] Python agent and function-tool API, bounded sequential delegation, state graphs and SQLite checkpoints.
- [x] Optional official MCP SDK (stdio and Streamable HTTP), official A2A SDK (local unary JSON-RPC client/server).
- [x] Model SSE streaming, lifecycle events and executable examples.
- [x] Remote CI matrix, release gates and clean package installation workflow.
- [ ] Reproducible baseline comparisons with selected mature open-source SDKs.

### 0.4 — Reliable execution

- [x] Opt-in durable SQLite/PostgreSQL Python tool claims, bound receipts and fail-closed reconciliation.
- [x] Strict approval tokens and atomic approval rounds for SQLite, in-memory and PostgreSQL checkpoints.

- [ ] Durable execution ledger, stable operation identity, receipt reconciliation, cancellation and recovery boundaries.
- [ ] Durable human approval and authorization revalidation, cross-process failure injection.
- [ ] Composable middleware, shared budgets, optional persistence adapters and redacted observability.
- [x] Host-planned in-process bounded Agent fan-out, shared logical budgets, cancellation and all-success ordered join.
- [x] Bounded parallel StateGraph reducers, SQLite committed-boundary recovery, conflict and unknown-stage rejection.
- [x] Dynamic handoff: host-allowlisted routes, capability ceilings, shared call budget and hop limit.

### 0.5 — Context and model adaptation

- [x] Opt-in context window, reserved output, whole-turn compaction and thread-bound host memory interface; not a complete long-term memory service.
- [x] Optional structured semantic compaction with bounded auxiliary dispatch, permissioned text tool-result archive/recall and host-scoped cross-session lexical search in the development SDK.
- [x] Optional SDK lifecycle and context telemetry through host-supplied OpenTelemetry API, including neutral OTLP span data; no automatic export or content capture.
- [x] Host-authorized Zhixu strict-context adapter and isolated actual PostgreSQL/vector service retrieval with withdrawal/tenant checks; metadata-only OTLP ingress/readback on an isolated governance backend.
- [x] Shared auxiliary summary model-call admission budget across composed Agent, Parallel and Handoff with explicit per-invocation host history.
- [ ] Organization-level retrieval, representative model quality and production knowledge/governance integration gates.
- [ ] Structured work log, artifact and memory interfaces, source-linked retrieval and hierarchical compaction.
- [ ] Model capability profiles, configuration of context windows, tool selection, planning and verification.
- [ ] Optional adapters for open model, memory, workspace and observability ecosystems.
- [ ] Optional OpenTelemetry/OTLP adapter for metadata-only correlated model, tool, graph and Agent execution telemetry; no automatic exporter or prompt capture.
- [ ] Reproducible comparison of task success, repeated success, latency, token cost and safety across models and harness configurations.

### 0.6 — Organization-level collaboration

- [ ] Isolated agent roles, scoped delegation, shared resource budgets, cancellation and cross-agent evidence.
- [ ] Open Work Contract schema for task identity, responsibility, input/output, approval, delivery and acceptance.
- [ ] A synthetic organization workflow spanning multiple agents, with permission revocation and audited recovery.
- [ ] Interoperation with agents built in other frameworks, not just Qianzhi agents.

### 0.7+ — Open A2A collaboration network

- [ ] Standards-aligned A2A task persistence, streaming, secure endpoint discovery and identity validation as optional integrations mature.
- [ ] Independent collaboration service prototype: agent directory, capability discovery, trust policies and task lifecycle.
- [ ] End-to-end cross-framework work exchange, evidence, acceptance and reputation experiments.
- [ ] Evaluate improvements after baseline comparisons; publish reproducible results rather than unsupported performance claims.

## Engineering principles

- Keep the core lightweight and independently embeddable. Use official SDKs and licensed open-source integrations rather than reimplementing established protocols.
- Separate SDK primitives from AgentOS deployment/governance, and from network registry and community services. The network is not part of the required SDK installation.
- Compare equivalent capabilities using pinned releases, runnable examples and consistent tests. A supported feature is not a claim of full framework parity.
- Make security and correctness release gates: no unauthorized actions, data leakage or blind replay of unknown side effects. Hosts retain responsibility for business authorization and external effects.
- Report what is actually verified, including limitations. Do not claim production readiness, universal model support or exactly-once external delivery without evidence.

Contributions are welcome via [CONTRIBUTING.md](../CONTRIBUTING.md). See [SECURITY.md](../SECURITY.md) for security reporting.
