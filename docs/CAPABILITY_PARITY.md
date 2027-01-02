# Core capability parity gates

[简体中文](CAPABILITY_PARITY.zh-CN.md)

This checklist compares SDK-level developer tasks, not the overall size of an ecosystem. Official [LangGraph runtime](https://docs.langchain.com/oss/python/langgraph/overview), [AgentScope](https://github.com/agentscope-ai/agentscope), [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) and [A2A](https://a2a-protocol.org/latest/specification/agent-card/) identify relevant capability families. They have different runtime/service boundaries. This is not a benchmark result or a claim of complete parity; independently pinned comparison runs remain required.

| Developer capability | Current SDK primitive | Remaining acceptance or work |
|---|---|---|
| Single agent, typed tools, structured output | Agent, HostTool, run_react, run_structured_step | Clean installation and actual model/tool tests across representative models |
| Multi-agent roles and orchestration | AgentDelegation, ParallelAgentRun, HandoffRun, StateGraph | Durable per-participant work contracts, isolated state and cross-process orchestration |
| Durable execution and human approval | Graph/checkpoint stores, execution ledger, approvals | Broader crash injection and reconciliation of external side effects |
| Context and memory | ContextWindowPolicy, semantic compaction, ToolResultOffloadMiddleware, scoped lexical and pluggable retrieval | Layered work logs, model-specific profiles and measured retrieval/compaction quality |
| Tools and standards | HostTool, optional official MCP/A2A SDKs | Cross-framework actual interchange, task streaming/persistence, separately authorized workspace and skill integration |
| A2A client continuity | Opt-in scoped SQLite task receipts in development | Remote task recovery and cross-process server ownership, continuous streams, standard artifact lifecycle |
| Streaming, tracing and evaluation | SDK events and optional OpenTelemetry, explicit guardrails | Unified evaluation harness with pinned scenarios and per-model success/latency/usage measures |
| Workspace/service ecosystem | Host-owned permissions and adapter boundaries | Optional sandbox/workspace integration; multi-tenant identity and network service remain independent of the embedded SDK |

## Acceptance discipline

1. Build exact commit wheel and source archive; install the wheel in fresh Python 3.11/3.12 environments. Use stable SDK imports and runnable examples rather than private internals.
2. Exercise deterministic fixtures and a real local small model, including native tool selection, returned tool evidence, completion, limits, and usage. Test single and multiple independent agents, explicit tool grants, deterministic aggregation, and task continuation. Do not turn an incorrect model response into a passing fixture.
3. Test permission failure, duplicate submission, cancellation, unknown effects, restart recovery, and protocol interoperability through actual loopback services. Record feature limits and clean disposable resources.
4. Compare pinned reference versions on the same tasks and report success, repeatability, latency, and token use where available. Until this is measured, describe support and evidence, not superiority.
5. Keep development work on dev and reviewed feature branches; follow [release policy](RELEASE.md) and the [roadmap](ROADMAP.md).
