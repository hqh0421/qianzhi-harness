# Bounded parallel Agent tasks

`ParallelAgentRun` is host-planned fork/join for independent specialist tasks.
Each `AgentTask` gives an explicit Agent, task ID, prompt and exact tool objects
granted by the host. The scheduler executes the existing AgentLoop in each
branch, starts at most `max_concurrency` branches at once, and returns joined
results in input order (not completion order). There is one shared
`AgentLimits` model/tool-call counter and delegation-depth limit; the scheduler
is depth zero and each branch begins at depth one.

```python
from qianzhi_harness import AgentLimits, AgentTask, ParallelAgentRun

# researcher and reviewer are configured Agent objects supplied by your app.
# These workers have no tools; explicitly grant exact HostTool objects if needed.
run = ParallelAgentRun(
    tasks=(
        AgentTask("research", researcher, "Research the approved sources"),
        AgentTask("review", reviewer, "Independent review of the provided evidence"),
    ),
    max_concurrency=2,
    limits=AgentLimits(max_model_calls=12, max_tool_calls=8, max_depth=2),
)
result = await run.run()
for item in result.tasks:
    print(item.task_id, item.output)
```

Use keyword or positional `max_concurrency` (required); it is bounded by the
number of tasks. The total task count must fit the shared model-call budget.
Task IDs must be unique. The SDK rejects missing root tool grants before
dispatching any model, and rechecks transitive grants at each delegation.
Branches have separate context, internal checkpoints and invocation IDs.
Host-provided dispatch hooks and tools must be safe for concurrent calls;
shared mutable host tools are not isolated by the SDK. On failure, the
scheduler stops admitting new branches, cancels and drains active children,
and raises `ParallelAgentError` with the failing task ID, opaque root/invocation
IDs and attempted call counts. `run.run_id` is available before dispatch for host
correlation. No partial join is released, no branch is automatically retried.
Cancellation propagates as `CancelledError`. Already-started external actions
may complete; only the host can authorize and reconcile effects. Counts are
SDK logical calls, not tokens, provider attempts or currency. The original
Agent still rejects multi-tool model replies.

An explicit event sink receives one root ID and increasing sequence;
branch invocation IDs link to the scheduler root. Existing host dispatch hooks
are shared and receive per-invocation coordinates. Ambient text/reasoning
sinks are never forwarded. This is an in-process, single-use primitive, not
parallel StateGraph reducers, asynchronous background agents, remote
scheduling, crash-safe batch recovery, shared workspaces, dynamic handoff
or a production A2A coordinator. The newer StateGraph and HandoffRun primitives are documented in [durable multi-agent workflows](durable-multi-agent.md); this individual primitive remains intentionally separate.

[简体中文](parallel-agent-tasks.zh-CN.md)

## Original parallel-task acceptance

CPython 3.11 and 3.12: each 452 tests passed, 3 skipped, including 15 parallel-task cases. Actual synthetic HTTP loopback checked two concurrent request-linked completions and rejection of a wrong identity without releasing a join. No external model calls. The full release has its own acceptance gate; these results refer to the original parallel task implementation.
