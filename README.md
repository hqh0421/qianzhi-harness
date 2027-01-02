# Qianzhi-Harness

**English** | [简体中文](README.zh-CN.md) | [Roadmap](docs/ROADMAP.md)

> **An embeddable Python agent runtime and harness SDK.**

`v0.4.0` · Release · Python 3.11+ · [Apache-2.0](LICENSE)

qianzhi-harness extracts the execution core from the [Qianzhi](https://github.com/hqh0421/qianzhi) AgentOS platform. Designed for lightweight, ordered, in-process execution. Its core depends on pydantic, httpx and aiosqlite, plus the typing-extensions backport on Python 3.11. Build agents with explicit orchestration and recovery primitives against Ollama, OpenAI-compatible endpoints or a custom model adapter without deploying PostgreSQL, Redis or a heavyweight orchestration service.

---

## Why Qianzhi Harness?

- **Own your runtime.** Embed the execution engine directly in an existing Python application; the base package has three core direct runtime dependencies (plus the Python 3.11 typing backport) and no mandatory orchestration service.
- **Control execution, not just prompts.** Explicit tool scopes, step budgets, middleware, approval checkpoints and fail-closed graph recovery keep business boundaries in the host's hands.
- **Choose your integrations.** Optional official MCP and A2A adapters, an OpenAI-compatible model adapter and extension interfaces let developers connect their own tools and models without committing to a hosted platform.
- **Keep it inspectable.** A single embeddable execution core, open Apache-2.0 licensing, runnable local examples, and content-free execution events make the foundation approachable to maintainers.

## Core features

- **Minimal footprint:** a linear execution loop and minimal dependencies (pydantic, httpx, aiosqlite, typing backport on 3.11), easy to understand, adapt and embed in Python applications.
- **Ordered harness stack:** hooks and middleware are assembled in five registered layers: repair → structure → context → summarization → memory. The memory layer is an extension point; the default context hook accepts host-supplied memory and skills. Built-in support includes dangling tool-call repair, deterministic head/tail truncation of long outputs, CJK-aware token estimation and boundary-safe compression.
- **Models with varying capabilities and three profiles (profiles.py):** guarded / balanced / autonomous. The guarded profile limits visible tools to five by default and allows more structured-output repair attempts; balanced retains soft tool errors without that cap.
- **Embedded SQLite checkpoints and time travel:** SqliteAgentStore (asynchronous WAL mode) supports snapshots, suspension for human approval (HITL), replay and restoration.
- **Four execution patterns:** `run_react`, `run_plan_and_execute`, and `run_structured_step` use the loop; `run_verify_refine` separately orchestrates caller-provided generation and verification callbacks.

- **High-code Agent composition:** explicit Agent configuration and bounded, sequential delegation with isolated child context and host-granted tool capabilities. Optional host-planned bounded parallel tasks with shared logical call budgets, cancellation and ordered all-success join ([guide](docs/parallel-agent-tasks.md)).
- **State graph and recovery:** explicit nodes, conditional routing, bounded parallel state reducers and SQLite checkpoints; dispatched stages with an unknown outcome are not automatically replayed.
- **Dynamic Agent handoff and context:** allowlisted routes, shared logical budgets, isolated invocation context, opt-in model window constraints, and thread-bound host memory. See the [durable multi-agent guide](docs/durable-multi-agent.md).
- **Context engineering (0.5 development line):** opt-in bounded structured summaries, authorized tool-result archives, scoped cross-session search and metadata-only OpenTelemetry observation. See [layered context engineering](docs/context-engineering.md). These interfaces are available from the development checkout; v0.4.0 remains the stable published package.
- **Unified toolkit and event stream:** normalized tool arguments, explicit registration and host policies; optional OpenAI-compatible SSE model streaming, tool-fragment aggregation and content-free lifecycle events.
- **Strict approval recovery:** exact pending approval tokens, atomic staged decisions and no blind claimed-round replay ([guide](docs/approval-recovery.md)); SQLite, in-memory and optional PostgreSQL stores.
- **Optional durable tool ledger:** SQLite or PostgreSQL atomic claims, host-owned operation IDs, bound receipts and fail-closed reconciliation ([guide](docs/execution-ledger.md)). Plain tools still require host-managed idempotency.
- **Official protocol integrations:** optional [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) (stdio / Streamable HTTP) and [A2A Python SDK](https://github.com/a2aproject/a2a-python) (A2A 1.0 unary JSON-RPC, cards/tasks/artifacts and local integration server).

The SDK supplies execution and recovery primitives, not an enterprise service, tenant isolation, a tool sandbox, guaranteed exactly-once side effects or a production A2A server. The host owns authentication, authorization, budgets, credentials, resource access, idempotency and end-to-end validation. Tool support depends on the selected model; model outputs are not guaranteed deterministic. A2A local server is single-process and loopback-only; remote server task persistence, protocol streaming/push and remote attachments are not implemented. An optional host-scoped SQLite client receipt store supports reopening known task IDs without resending; it does not persist remote execution. See [A2A client receipts](docs/a2a-client-receipts.md). Explicitly configure the official SDK's telemetry policy before import when a host installs an OpenTelemetry exporter (for example, set `OTEL_INSTRUMENTATION_A2A_SDK_ENABLED=false` to disable its legacy tracing). The Harness does not start an external exporter.

---

## Architecture

![Qianzhi-Harness architecture diagram](assets/architecture.en.svg)

---

## Modules

| Module | Responsibilities and core exports |
| :--- | :--- |
| engine/ | Lightweight linear execution core: AgentLoop, build_agent_loop, wire.py (cache-friendly messages), messages.py, ChatModelBase, HostTool, HarnessHook / HookPatch, Middleware, SuspendApproval / request_approval, InMemoryAgentStore |
| harness/ | Five-layer deterministic assembly: HarnessStack, LAYER_ORDER, build_harness_stack, describe_stack, PatchToolCallsMiddleware, ContextMiddleware, SummarizationMiddleware, tiered step budgets and stall detection |
| runtime.py | Ready-to-use runtime: OpenAICompatibleChatModel (httpx.AsyncClient, legacy retries or opt-in pre-dispatch-only retry policy), BudgetGuardMiddleware (soft-limit finishing hint, repetition/oscillation breaker), create_harness_loop |
| sqlite_store.py | SqliteAgentStore: asynchronous SQLite (WAL) snapshots, approval suspension and time-travel storage |
| profiles.py | Three model profiles: ConstraintProfile, ProfileConfig, ToolBudgetCapMiddleware, infer_profile_from_model, resolve_profile |
| guardrails.py | GuardrailMiddleware, GuardrailVerdict, TripwireTriggered (raise and abort_message short-circuit modes) |
| `agent.py`, `graph.py` | Agent composition, bounded explicit state graphs, local checkpointing |
| `parallel.py` | Host-planned bounded fork/join with shared logical budgets and cancellation |
| `handoff.py`, `context_window.py` | Dynamic handoff, opt-in context-window guard and scoped host memory |
| `toolkit.py`, `events.py` | Function adapters, validation, registry and opt-in lifecycle events |
| `mcp.py`, `a2a.py` | Optional official MCP and A2A protocol adapters |
| patterns.py | Four standard patterns: run_react, run_plan_and_execute (RequiredPlanMiddleware / DeferredToolMiddleware), run_structured_step (OutputSchemaMiddleware / extract_structured_output), run_verify_refine (VerifyVerdict / VerifyRefineResult) |

---

## Installation

Requires **Python 3.11+**.

```powershell
# Install from PyPI
python -m pip install qianzhi-harness==0.4.0

# Install from GitHub
python -m pip install git+https://github.com/hqh0421/qianzhi-harness.git

# Or clone and install in editable mode
git clone https://github.com/hqh0421/qianzhi-harness.git
cd qianzhi-harness
python -m pip install -e ".[dev]"

# Optional official protocol integrations
python -m pip install ".[mcp]"
python -m pip install ".[a2a]"
python -m pip install ".[postgres]"
python -m pip install ".[all]"
```

---

## Run standalone examples

From the repository checkout, after installation:

```bash
python examples/quickstart.py        # synthetic model + Python tool + SQLite
python examples/mcp_connect.py       # requires [mcp]; real local stdio
python examples/a2a_loopback.py      # requires [a2a]; real local A2A 1.0
python examples/parallel_tasks.py     # bounded Agent parallel tasks
python examples/durable_multi_agent.py # persistent graph + dynamic handoff + tool + context
```

These examples require no external provider or credential. They verify runtime/protocol behavior using synthetic inputs. They do not evaluate real-model reasoning or production-scale reliability.

## Quick start

### 1. Minimal ReAct Agent (Ollama / OpenAI-compatible endpoints)

Start Ollama and ensure the selected model is available before running, or supply your own compatible endpoint, model ID and credentials. Use environment variables or a secret store for remote API keys.

```python
import asyncio
from qianzhi_harness import (
    OpenAICompatibleChatModel,
    SqliteAgentStore,
    run_react,
)


async def main() -> None:
    store = SqliteAgentStore(".qianzhi_agent.db")
    await store.setup()

    model = OpenAICompatibleChatModel(
        base_url="http://127.0.0.1:11434/v1",
        model="qwen2.5-coder:14b",
        api_key="ollama",
        trust_env=False,
    )

    state = await run_react(
        model=model,
        prompt="Summarize how to ensure idempotent agent tool calls in three sentences.",
        checkpointer=store,
        thread_id="demo-001",
        profile="balanced",
        max_steps=6,
    )
    print(state["messages"][-1].content)


asyncio.run(main())
```

### 2. Tool calls, guardrails and the guarded profile

```python
from typing import Any
from pydantic import BaseModel
from qianzhi_harness import (
    GuardrailMiddleware,
    GuardrailVerdict,
    HostTool,
    run_react,
)


class ProbeArgs(BaseModel):
    count: int


async def run_probe(args: dict[str, Any], scope: Any) -> str:
    return f"probed={args['count']}"


def block_oversized_probe(tool_name: str, args: dict[str, Any]) -> GuardrailVerdict:
    if tool_name == "probe" and args.get("count", 0) > 5:
        return GuardrailVerdict(allow=False, reason="count exceeds application limit")
    return GuardrailVerdict(allow=True)


tool = HostTool(name="probe", description="Run bounded probe", args_schema=ProbeArgs, coroutine=run_probe)
guardrails = GuardrailMiddleware(tool_guardrails=[block_oversized_probe], fail_mode="abort_message")

# state = await run_react(model=model, prompt="...", tools=[tool], profile="guarded", guardrails=guardrails)
```

### 3. Structured output and automatic repair (run_structured_step)

```python
from pydantic import BaseModel
from qianzhi_harness import run_structured_step


class ReviewVerdict(BaseModel):
    location: str
    reason: str
    safe: bool


# verdict: ReviewVerdict = await run_structured_step(
#     model=model,
#     prompt="Verify middleware.ts",
#     output_schema=ReviewVerdict,
#     profile="guarded",
# )
```

### 4. Plan-and-Execute and Verify-Refine

```python
import asyncio
from qianzhi_harness import VerifyVerdict, run_plan_and_execute, run_verify_refine

# Plan-driven execution (balanced/guarded profiles insert RequiredPlanMiddleware)
# state = await run_plan_and_execute(model=model, prompt="audit target", tools=[tool], profile="balanced")

# Generate -> deterministic verification -> feedback and repair
async def generator(round_idx: int, feedback: str | None) -> str:
    return "bad-patch" if round_idx == 1 else "good-patch"

def verifier(candidate: str) -> VerifyVerdict:
    if candidate == "good-patch":
        return VerifyVerdict(ok=True, feedback="apply check passed")
    return VerifyVerdict(ok=False, feedback="missing hunk header")

result = asyncio.run(run_verify_refine(generator=generator, verifier=verifier, max_rounds=3))
print(result.ok, result.output)
```

A verifier can return `VerifyVerdict(ok=False, stop_reason="budget_denied")` to terminate unsuccessfully without another generation. Check `result.termination` (`verified`, `stopped`, or `max_rounds`); only `result.ok` means verification succeeded.

---

## Observing and cancelling composed Agents

The SDK includes explicit metadata-only observation to the existing `Agent.run` and `Agent.new_run` entry points:

```python
import asyncio

class Abort:
    cancelled = False

    def check(self):
        if self.cancelled:
            raise asyncio.CancelledError()

abort = Abort()
events = []
result = await agent.run("Research with approved tools", event_sink=events.append, abort_signal=abort)
# Alternatively: run = agent.new_run(event_sink=events.append, abort_signal=abort)
# result = await run.run("Research with approved tools")
```

`AgentRunEvent` extends the core `RunEvent` with opaque `invocation_id`, `parent_invocation_id` and `depth`. Events share the root `AgentResult.run_id` and one increasing sequence, even for child invocations. The original core `RunEvent` envelope and `AgentResult` remain unchanged. Lifecycle and optional delta character counts expose no names, prompts, arguments, text, results or credentials. Ambient text/reasoning sinks are not forwarded. Only explicitly supplied observers receive events; observer errors disable that observer across the composition.

Set a host-owned cooperative signal (synchronous `check()` raises `asyncio.CancelledError`) or cancel the awaiting asyncio task. The engine checks before dispatch, including after observer callbacks and argument validation, at model retry boundaries and before completion. Already-started blocking host callbacks may finish; cancellation does not undo external effects or guarantee transport interruption. No automatic replay or legacy fallback is introduced. The high-level Agent still uses local in-memory checkpoints; composed durable restart/resume and raw text SSE are separate future work. A host that has caught an earlier task cancellation must explicitly clear that cancellation (`Task.uncancel()` when appropriate) or start a new task before starting another Agent run; an outstanding cancellation count is treated conservatively.

For hosts that require all-or-none pre-dispatch validation of a model's tool batch, see [strict tool batches](docs/strict-tool-batches.md). This opt-in does not provide a distributed transaction or replace host authorization.

## Native model retry policy

For metered or consequential model requests, explicitly select the conservative policy:

```python
from qianzhi_harness import OpenAICompatibleChatModel

model = OpenAICompatibleChatModel(
    retry_policy="pre_dispatch_only",
    max_retries=1,  # at most one retry after a confirmed connection/pool failure
)
```

Both regular JSON and native SSE calls honor the policy, including after `bind_tools()`. Only a transport-reported `ConnectError`, `ConnectTimeout` or `PoolTimeout` before response headers can trigger bounded retry. Read/write failures, protocol failures, and all HTTP responses (including 429 and 5xx) do not trigger automatic replay. Response-reading/parsing errors also do not trigger a retry. A connection-class error when response headers have arrived or client event hooks obscure the phase is treated as uncertain; event hooks therefore conservatively disable connection retries. Cancellation is checked before retry backoff and each safe-policy attempt. SSE still requires a valid finish reason and `[DONE]`.

The default `retry_policy="legacy"` is retained for compatibility: non-streaming calls may retry read/write timeouts and HTTP 408/409/429/500/502/503/504; native SSE may retry connection failures and explicit 429 responses. **Legacy retries may repeat already-dispatched work and incur additional charges.**

Safe mode disables HTTPX redirect following and client authentication challenge flows for these requests, preserving explicit API-key/header authentication. Use a trusted client/transport that reports failure phases faithfully; custom transports, hooks, proxies and gateways may otherwise hide dispatch or perform their own replays. See [HTTPX exception classes](https://www.python-httpx.org/exceptions/) and [timeouts](https://www.python-httpx.org/advanced/timeouts/). This is an SDK retry policy, not a supplier receipt, settlement guarantee or exactly-once contract. HTTP status and stream error metadata describe protocol observations, not proof that no charge occurred. Hosts own admission, usage reconciliation and any contract-authorized retry outside the SDK.

### Metered OpenAI-compatible gateways

For gateways that explicitly implement a request-linked completion contract, opt in to `require_request_linked_identity=True` together with `pre_dispatch_only`, `idempotency_key_factory`, `require_finish_reason=True`, and non-streaming mode. The exact `X-Request-Id`, `id=chatcmpl-{key}`, `object=chat.completion`, and requested model alias must match before any answer, tool call or usage is released. Mismatch is an unknown outcome, never a replay or trusted receipt. Do not enable this for ordinary providers whose completion IDs are independent of request keys; The option is non-streaming only; the existing SSE adapter remains available without it. Persistent settlement remains the host’s responsibility.

Configure a provider-approved output budget and supply a host-owned request identifier if the gateway supports a correlated receipt:

```python
from uuid import uuid4
from qianzhi_harness import OpenAICompatibleChatModel

model = OpenAICompatibleChatModel(
    retry_policy="pre_dispatch_only",
    max_retries=0,
    max_output_tokens=512,  # choose from the actual model/provider limits
    idempotency_key_factory=lambda: uuid4().hex,
    require_finish_reason=True,
)
```

The synchronous host factory is evaluated once per logical model invocation, outside the provider receipt-reporting capability and the same identifier is retained for any permitted pre-dispatch retry; a subsequent invocation asks the factory for a new identifier. Hosts requiring durable reconciliation should allocate and record their own identifier before dispatch. This sends `Idempotency-Key`, not a universal provider-side exactly-once guarantee. `max_output_tokens` is optional and translates to OpenAI-compatible `max_tokens`; the SDK does not invent a new default limit. Explicit invalid/truncated non-stream terminals raise `ModelResponseError` without releasing partial tool calls; requiring a finish reason also rejects omitted terminals. Complete, internally consistent reported usage is retained, otherwise usage is unknown rather than fabricated zero. Where present, the non-secret key is available in response or error metadata (HTTPX failures retain it in the request headers) for host reconciliation. A receipt/settlement must still be verified by the host.

## Trusted host model dispatch

A run may explicitly install required host admission and terminal hooks on the existing logical model-call boundary; there is no second execution loop or implied billing engine.

```python
from qianzhi_harness import ModelDispatchHooks

# host_admit and host_terminal are your trusted application's callbacks.
# host_admit(context) must return exactly True to admit this logical call.
# host_terminal(outcome) records/reconciles the observed outcome and returns None.
hooks = ModelDispatchHooks(authorize=host_admit, terminal=host_terminal)
result = await agent.run("Use approved tools", dispatch_hooks=hooks)
# Also supported on new_run(...), AgentRun.run(...), AgentLoop.ainvoke(...)
# and AgentLoop.astream_events(...).
```

`ModelDispatchContext` contains opaque `run_id`, `invocation_id`, `parent_invocation_id`, `depth` and `dispatch_id`; the latter matches the model event's node ID. A composed Agent shares its root run ID and explicit host hooks with its delegated invocations, but each logical dispatch has a different ID. Independent runs and child scopes are isolated. A low-level loop invocation receives its own root ID, independent of its thread label or checkpoint. These IDs correlate an execution; they are not authenticated tenant or business-operation identity and do not survive/recover a process as idempotency keys.

A trusted provider adapter can call `current_model_dispatch()` during its own model invocation and correlate each physical transport attempt in its host-defined storage. It may explicitly call:

```python
from qianzhi_harness import ModelReceipt, current_model_dispatch, report_model_receipt

context = current_model_dispatch()
# Inside the adapter's actual physical-attempt handling, using real observations:
if context is not None:
    report_model_receipt(context, ModelReceipt(
        attempt_id=host_attempt_id,
        provider_receipt_id=observed_provider_receipt_id,  # None if not observed
        usage=observed_usage,  # bounded integer mapping, or None for unknown
    ))
```

The adapter must assign one host attempt ID per physical attempt it actually knows about, not per logical call. A host-generated ID is **not** a supplier receipt. The SDK does not count hidden transport retries, infer receipts from `AIMessage`, tool output or generated text, or assume token/cost zero. The native model's usage metadata is not automatically promoted to a receipt. Report only opaque, non-sensitive IDs and actual provider quantities in agreed units; the host owns their verification, not the SDK. Passing the exact active context is required; copied, foreign or closed scopes are rejected. Identical repeat reports for one attempt are idempotent; conflicting or excessive reports stop result release. The snapshot is limited to 128 reports and up to 32 non-negative integer fields per report. SDK observation/stream sinks, cooperative abort callbacks and tool/schema serialization or execution callbacks cannot report via the adapter's dynamic receipt scope. Only trusted provider-adapter instrumentation may explicitly report its observed physical-attempt metadata; this is a Python execution-scope boundary, not an OS or hostile in-process code sandbox.

After admission starts, the terminal hook receives one best-effort delivery attempt per logical dispatch, with its immutable context, explicit receipt reports (or `None` when absent), and status:

- `not_dispatched`: host denied admission, admission failed, or cancellation occurred before entering adapter code.
- `returned`: the adapter returned, not evidence of billing success or business validation.
- `failed_unknown` / `cancelled_unknown`: adapter entered, upstream effect or cost may be unknown.

These hooks guard actual model dispatches, not admission to the overall run or evidence of business completion. Trusted low-level middleware can short-circuit to a synthetic final message without dispatching a provider; model hooks are then not called. Under strict tool-batch mode, synthetic tool calls without an original model binding remain refused. The host must independently authorize overall runs. Only literal `True` admits when an authorization callback is configured; a configured terminal callback must return `None`. Policy callback exceptions and cancellation stop the run, unlike isolated telemetry observer failures. A failed terminal hook after adapter entry does not replay the model or execute its subsequent tools. Delivery may itself be interrupted by a second cancellation or process loss; this API is not a durable ledger or exactly-once contract. Hosts must persist admission before consequential dispatch, reconcile unknown results, and prevent manual resume or external retry from bypassing unresolved admissions. Raw prompts, tool payloads and exception text are not passed to these hooks. Model factories/bind_tools should not perform provider I/O, and any trusted custom middleware/adapter that issues or retries requests outside this boundary remains a host responsibility.

## Repository layout

```text
qianzhi-harness/
├── assets/
│   ├── architecture.svg    # Chinese architecture overview
│   └── architecture.en.svg # English architecture overview
├── src/qianzhi_harness/
│   ├── engine/          # Linear core, messages, wire protocol, hooks, approval suspension, memory store
│   ├── harness/         # Five-layer middleware stack, context trimming and budgets
│   ├── guardrails.py    # Input/tool guardrail circuit breakers
│   ├── patterns.py      # ReAct / Plan-and-Execute / Structured / Verify-Refine
│   ├── profiles.py      # guarded / balanced / autonomous model profiles
│   ├── runtime.py       # OpenAICompatibleChatModel, BudgetGuardMiddleware and factories
│   └── sqlite_store.py  # Asynchronous SQLite (WAL) checkpoint storage
├── tests/               # Unit tests and v0.2.0 pattern/profile regression tests
├── pyproject.toml
├── LICENSE              # Apache License 2.0
├── README.md            # English
└── README.zh-CN.md      # Chinese
```

---

## Development and testing

```powershell
# Run unit tests
python -m pytest -v

# Check code style (if ruff is available)
ruff check src tests
```

---

## Support and contribution

For bug reports or proposals, open a [GitHub issue](https://github.com/hqh0421/qianzhi-harness/issues) with a minimal reproduction, Python version and SDK version. Remove credentials and private inputs before sharing logs.

## Related projects

- [Qianzhi AgentOS platform](https://github.com/hqh0421/qianzhi): self-hosted AgentOS platform with workspace isolation, RBAC, RAG/OCR, code sandboxes, RPA and visual workflows. The platform has a separate license and is not required to use this SDK.

## License

This independent SDK is distributed under the [Apache License 2.0](LICENSE) (SPDX: `Apache-2.0`). You may use, modify, distribute and integrate it in commercial applications subject to its license terms. The separate Qianzhi AgentOS platform is licensed under AGPL-3.0-only; alternative commercial licensing requires a separate written agreement with the applicable rights holders; this SDK license does not relicense the platform or grant rights outside this repository. See the respective repository licenses.

## Community resources

- [Contributing guide](CONTRIBUTING.md)
- [Branch and release policy](docs/RELEASE.md)
- [Code of conduct](CODE_OF_CONDUCT.md)
- [Security policy](SECURITY.md): report suspected vulnerabilities privately; do not disclose details in public issues.
