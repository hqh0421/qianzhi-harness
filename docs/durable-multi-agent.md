# Durable multi-agent workflows

This example uses only the installed SDK and a synthetic model. It requires no account or provider credential.

```bash
python -m pip install qianzhi-harness==0.4.0
python examples/durable_multi_agent.py
```

The example gathers two independent pieces of evidence in a `ParallelStage`, commits the ordered join to a SQLite checkpoint, pauses, reconstructs the graph, resumes the next stage and runs two Agents. One Agent dynamically hands a task to a calculator; the calculator executes an explicitly granted Python tool. Reopening a completed workflow returns the committed result without invoking either agent again.

## Persistent orchestration

- A `StateGraph` node can be a `ParallelStage(branches, reducers, max_concurrency)`. The host declares the branch map and concurrency, and each branch receives an independent JSON snapshot. Branch patches reduce in declared order; repeated writes require a synchronous, trusted reducer for that key.
- `SqliteGraphStore` uses atomic revision CAS. A successful all-branch join is committed together; use `run(..., pause_after=1)` and a fresh graph with the same definition ID, shape and store to `resume(run_id)`.
- If a stage is dispatched but no committed result is present, resume refuses automatic replay. It does not infer that remote effects did not happen. Use the operation-ledger API and authoritative host receipts for consequential effects. A stage counts as one graph step, not a shared model/token budget for arbitrary Python branch code. Cancellation is cooperative; synchronous callables should not block the event loop.

## Dynamic handoff

- `HandoffRun(targets, routes, entry, ...)` declares an explicit allowlist of Agents, capability ceilings and legal successor IDs. The default final-output contract is exactly `{"next_target":"target-or-null","message":"task or final answer"}` (use JSON null to terminate).
- The host may supply a synchronous selector returning `HandoffDecision` instead. Only the decision message is forwarded into a fresh invocation. The original transcript, system prompt, tool set and approval decisions are never inherited.
- One shared `AgentLimits` budget counts attempted SDK model/tool invocations across hops; `max_handoffs` bounds transitions independently. Unknown routes and denied grants stop without partial output or automatic retry. These are logical call counts, not provider tokens, time or currency.

## Context window and memory

Opt in per Agent using `AgentConfig(..., context_policy=ContextWindowPolicy(context_window=8192, reserved_output_tokens=512))`. The policy checks the model request against the available input window and output reserve, including instructions and tools. Configure a trusted model-specific estimator when exact token counting is available. The fallback is an estimate, not a provider-guaranteed count. Whole-turn history compaction is opt-in and must not fragment live tool calls or silently discard text. For memory use the explicit, host-owned, thread-bound low-level interface; the SDK is not a global cross-user memory service.

For a local durable memory source, a host can select an authenticated scope and bind it to one conversation before invoking the loop:

```python
from qianzhi_harness import (
    ContextWindowPolicy, MemoryScope, MemoryRecord, ScopedMemory,
    SqliteMemoryStore, InMemoryAgentStore, create_harness_loop, HumanMessage,
)

store = SqliteMemoryStore("memory.db")
# In a service, derive these IDs from authenticated host identity, never model output.
scope = MemoryScope("tenant-a", "principal-a", "preferences")
store.put(MemoryRecord(scope, "units", "Use metric units."))
binding = ScopedMemory(scope, "conversation-1", store)
# model is a host-configured ChatModelBase with an appropriate output limit.
loop = create_harness_loop(model=model, tools=[], context_policy=ContextWindowPolicy(8192, 512),
                           scoped_memory=binding, checkpointer=InMemoryAgentStore())
result = await loop.ainvoke({"messages": [HumanMessage(content="Prepare a quote")]},
                            {"configurable": {"thread_id": binding.thread_id}})
```

Memory records are injected as untrusted reference data, not system instructions; writes and deletions remain explicit host operations. The binding must match the invocation thread before checkpoint access. SQLite storage partitions records by tenant, principal and collection but does not authenticate them or encrypt the database.

See [parallel tasks](parallel-agent-tasks.md), [approval recovery](approval-recovery.md), and [execution ledger](execution-ledger.md) for their individual contracts.

## Boundaries

The runtime remains a lightweight embedded SDK. The example verifies an engineering workflow, not model quality, distributed scheduling, per-branch restart after ambiguous effects, multi-tenant isolation, exactly-once external effects or production A2A networking. Authentication, authorization, retrieval access, side-effect reconciliation and deployment remain host responsibilities.
