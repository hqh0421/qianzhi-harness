# Qianzhi-Harness

[English](README.md) | **简体中文** | [演进路线](docs/ROADMAP.zh-CN.md)

> **轻量、可嵌入的 Python Agent 运行时与 Harness SDK。**

`v0.4.0` · 正式版本 · Python 3.11+ · [Apache-2.0](LICENSE)


`qianzhi-harness` 抽离自千智（[Qianzhi](https://github.com/hqh0421/qianzhi)）AgentOS 平台的执行内核，专注于**轻量、有序执行与进程内集成**：无需部署 PostgreSQL、Redis 或重型服务编排，核心依赖 `pydantic`、`httpx` 与 `aiosqlite`（Python 3.11 另需 `typing-extensions` 类型兼容包），即可直连 Ollama、OpenAI 兼容端点或自定义模型适配器，构建具备明确执行与恢复原语的 Agent 应用。

---

## 为什么选择千智 Harness？

- **掌握自己的运行时。** 直接嵌入现有 Python 应用，基础包仅三个核心直接依赖（3.11 另需类型兼容包），无需部署独立编排服务。
- **控制执行，而不仅是提示词。** 明确工具范围和步数预算，通过中间件、审批检查点和未知结果不盲重放的图恢复，让业务边界由宿主掌控。
- **生态自主选择。** 可选官方 MCP 与 A2A 适配、OpenAI 兼容模型和扩展接口，开发者可接入自己的工具与模型，无需绑定托管平台。
- **内核可检查、可维护。** 统一可嵌入执行内核、Apache-2.0 开源授权、独立可运行示例与无正文运行事件，便于开发者理解和二次集成。

## 核心特性

- **极简轻薄**：线性执行主循环 + 最小依赖（`pydantic`、`httpx`、`aiosqlite`，3.11 另需类型兼容包），容易读懂、裁剪与嵌入任意 Python 项目。
- **五层确定性 Harness 管道**：按固定顺序 `repair → structure → context → summarization → memory` 装配钩子与中间件；memory 是扩展层，默认上下文钩子可接收宿主传入的记忆和技能配置。内置悬空 `tool_calls` 自动修补、长输出头尾确定性截断、CJK 感知 token 估算与边界安全压缩。
- **弱模型友好与三档策略（`profiles.py`）**：提供 `guarded` / `balanced` / `autonomous` 三档模型能力配置；guarded 默认限制模型可见工具为 5 个，并提供更多结构化输出修复次数；balanced 保留工具参数软报错，不设该可见工具上限。
- **嵌入式 SQLite 检查点与时间旅行**：内置 `SqliteAgentStore`（异步 WAL 模式），支持状态快照、人工审批挂起（HITL）与回放恢复。
- **四大标准执行范式**：`run_react`、`run_plan_and_execute`、`run_structured_step` 使用统一循环内核；`run_verify_refine` 独立编排宿主传入的生成与校验回调。

- **高代码 Agent 组合**：显式 Agent 配置、有界顺序委托、子 Agent 上下文隔离和宿主授予的工具权限。 可选的宿主计划有界并行任务，共享逻辑调用预算，取消与全成功按序汇聚 ([指南](docs/parallel-agent-tasks.zh-CN.md))。
- **状态图及安全恢复：** 显式节点、条件路由、有界并行状态归约及 SQLite 检查点，已派发未提交结果的阶段禁止自动重放。
- **动态 Agent 交接与上下文：** 宿主许可的路由和共享逻辑预算，独立调用上下文、可选模型窗口约束与按线程绑定的宿主记忆。参见[多智能体工作流](docs/durable-multi-agent.zh-CN.md)。
- **上下文工程（0.5 开发线）：** 可选有界结构化摘要、授权工具结果归档、跨会话隔离检索和仅元数据的 OpenTelemetry 观测，参见[分层上下文工程](docs/context-engineering.zh-CN.md)。接口在开发源码中提供；已发布稳定包仍为 v0.4.0。
- **统一工具与运行事件**：参数规范化、显式注册、宿主策略，可选 OpenAI 兼容 SSE 模型流、工具参数分片聚合及无正文生命周期事件。
- **严格审批恢复：** 精确待决令牌、原子分批决定，已领取的审批不盲重放（[指南](docs/approval-recovery.zh-CN.md)）；支持 SQLite、内存和可选 PostgreSQL 存储。
- **可选持久执行账本：** SQLite 或 PostgreSQL 原子领取、宿主可信业务操作 ID、回执绑定与未知结果拒绝盲重放（[指南](docs/execution-ledger.zh-CN.md)）。普通工具仍由宿主负责幂等。
- **官方协议适配**：可选 [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk)（stdio / Streamable HTTP）及 [A2A Python SDK](https://github.com/a2aproject/a2a-python)（A2A 1.0 一元 JSON-RPC、Agent Card、任务、产物和本地接入服务）。

Harness 是执行与恢复 SDK，不是企业服务端、租户隔离或工具沙箱，也不保证外部副作用恰好执行一次。宿主负责鉴权、授权、预算、资源权限、密钥、幂等与验收。工具能力取决于模型，模型输出不保证确定性。A2A 接入服务仅限单进程本地回环演示，尚不支持持久任务、协议流式/推送和远程附件。 开发线新增可选宿主作用域 SQLite 客户端任务回执，可重新打开已确认的任务而不重发；它不是远程服务端任务持久化。详见 [A2A 客户端回执](docs/a2a-client-receipts.zh-CN.md)。宿主若安装 OpenTelemetry 导出器，在导入官方 SDK 前明确配置其观测策略（例如设置 `OTEL_INSTRUMENTATION_A2A_SDK_ENABLED=false` 关闭旧版 tracing）；Harness 不会启动外部导出器。

---

## 架构总览

![Qianzhi-Harness 架构图](assets/architecture.svg)

---

## 模块概览

| 模块 | 职责与核心导出 |
| :--- | :--- |
| `engine/` | 轻薄线性执行内核：`AgentLoop`、`build_agent_loop`、`wire.py`（缓存友好报文）、`messages.py`、`ChatModelBase`、`HostTool`、`HarnessHook` / `HookPatch`、`Middleware`、`SuspendApproval` / `request_approval`、`InMemoryAgentStore` |
| `harness/` | 五层确定性装配：`HarnessStack`、`LAYER_ORDER`、`build_harness_stack`、`describe_stack`、`PatchToolCallsMiddleware`、`ContextMiddleware`、`SummarizationMiddleware`、任务分档步数预算与停滞检测 |
| `runtime.py` | 开箱即用运行时：`OpenAICompatibleChatModel`（基于 `httpx.AsyncClient`，兼容旧重试策略或显式选择仅派发前重试）、`BudgetGuardMiddleware`（软限收尾提示与重复/振荡熔断）、`create_harness_loop` |
| `sqlite_store.py` | `SqliteAgentStore`：异步 SQLite（WAL）快照、审批挂起与时间旅行存储 |
| `profiles.py` | 三档模型配置：`ConstraintProfile`、`ProfileConfig`、`ToolBudgetCapMiddleware`、`infer_profile_from_model`、`resolve_profile` |
| `guardrails.py` | `GuardrailMiddleware`、`GuardrailVerdict`、`TripwireTriggered`（支持 `raise` 与 `abort_message` 短路熔断） |
| `agent.py` / `graph.py` | Agent 组合、有界显式状态图、本地检查点 |
| `parallel.py` | 宿主计划有界并发执行、共享逻辑调用预算和取消 |
| `handoff.py`, `context_window.py` | 动态交接、可选上下文窗口约束及绑定宿主记忆 |
| `toolkit.py` / `events.py` | 函数适配、校验、注册与生命周期事件 |
| `mcp.py` / `a2a.py` | 可选官方 MCP 与 A2A 协议适配 |
| `patterns.py` | 四大标准范式：`run_react`、`run_plan_and_execute`（`RequiredPlanMiddleware`）；`DeferredToolMiddleware` 为可选组件、`run_structured_step`（`OutputSchemaMiddleware` / `extract_structured_output`）、`run_verify_refine`（`VerifyVerdict` / `VerifyRefineResult`） |

---

## 安装

需要 **Python 3.11+**。

```powershell
# 从 PyPI 安装
python -m pip install qianzhi-harness==0.4.0

# 从 GitHub 安装
python -m pip install git+https://github.com/hqh0421/qianzhi-harness.git

# 或本地克隆开发安装
git clone https://github.com/hqh0421/qianzhi-harness.git
cd qianzhi-harness
python -m pip install -e ".[dev]"

# 可选官方协议适配
python -m pip install ".[mcp]"
python -m pip install ".[a2a]"
python -m pip install ".[postgres]"
python -m pip install ".[all]"
```

---

## 独立可运行示例

从仓库检出并安装后运行：

```bash
python examples/quickstart.py        # 合成模型 + Python 工具 + SQLite
python examples/mcp_connect.py       # 需 [mcp]，真实本地 stdio
python examples/a2a_loopback.py      # 需 [a2a]，真实本地 A2A 1.0
python examples/parallel_tasks.py     # bounded Agent parallel tasks
python examples/durable_multi_agent.py # persistent graph + dynamic handoff + tool + context
```

示例无需外部模型或真实凭证，使用合成输入验证本 SDK 的运行与协议行为，不代表真实模型推理质量或生产规模可靠性。

## 快速上手

### 1. 最小 ReAct Agent（直连 Ollama / OpenAI 兼容端点）

运行前请启动 Ollama 并确保相应模型可用，也可配置自己的兼容端点、模型 ID 和凭据。远程 API 密钥应使用环境变量或密钥管理服务。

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
        prompt="用三句话总结如何保障 Agent 工具调用的幂等性。",
        checkpointer=store,
        thread_id="demo-001",
        profile="balanced",
        max_steps=6,
    )
    print(state["messages"][-1].content)


asyncio.run(main())
```

### 2. 工具调用 + 护栏熔断 + 弱模型档位（`guarded`）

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

### 3. 结构化输出与自动自修（`run_structured_step`）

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

### 4. Plan-and-Execute 与 Verify-Refine

```python
import asyncio
from qianzhi_harness import VerifyVerdict, run_plan_and_execute, run_verify_refine

# 计划驱动执行（balanced/guarded 下自动注入 RequiredPlanMiddleware 强制写计划）
# state = await run_plan_and_execute(model=model, prompt="audit target", tools=[tool], profile="balanced")

# 生成 -> 确定性校验 -> 反馈自修闭环
async def generator(round_idx: int, feedback: str | None) -> str:
    return "bad-patch" if round_idx == 1 else "good-patch"

def verifier(candidate: str) -> VerifyVerdict:
    if candidate == "good-patch":
        return VerifyVerdict(ok=True, feedback="apply check passed")
    return VerifyVerdict(ok=False, feedback="missing hunk header")

result = asyncio.run(run_verify_refine(generator=generator, verifier=verifier, max_rounds=3))
print(result.ok, result.output)
```

校验器可返回 `VerifyVerdict(ok=False, stop_reason="budget_denied")`，明确终止且不再生成。通过 `result.termination` 区分 `verified`、`stopped` 和 `max_rounds`；只有 `result.ok` 为真才代表校验成功。

---

## Agent 组合的观测与取消

SDK 为既有 `Agent.run` 与 `Agent.new_run` 增加显式、仅元数据观测：

```python
import asyncio

class Abort:
    cancelled = False

    def check(self):
        if self.cancelled:
            raise asyncio.CancelledError()

abort = Abort()
events = []
result = await agent.run("使用已授权工具开展研究", event_sink=events.append, abort_signal=abort)
# 或：run = agent.new_run(event_sink=events.append, abort_signal=abort)
# result = await run.run("使用已授权工具开展研究")
```

`AgentRunEvent` 在原内核 `RunEvent` 基础上增加不透明的 `invocation_id`、`parent_invocation_id` 与 `depth`。父子调用共享根 `AgentResult.run_id` 和全局递增序号；原内核 RunEvent 和 AgentResult 的结构不变。生命周期及可选增量字符数不包含名称、提示词、参数、正文、结果或凭证，不转发环境中已有的正文/思考流。事件仅发往显式传入的观察器；观察器故障后，整次组合运行停用该观察器。

宿主可设置协作式取消信号（同步 `check()` 抛出 `asyncio.CancelledError`），或取消等待该运行的 asyncio 任务。内核在实际派发前（包括观察器回调及参数校验后）、模型重试及完成前检查取消。已开始的阻塞宿主回调仍可能完成；取消不撤回外部副作用，不保证强制中断传输。不增加自动重放或旧运行时回退。高层 Agent 仍使用本地内存快照；组合持久化重启续跑和正文 SSE 属于后续独立工作。 宿主若此前捕获了任务取消，应在适当情况下显式清除取消状态（`Task.uncancel()`）或创建新任务后再启动 Agent；未清除的取消计数会被保守视为仍需停止。

如宿主需要在整批模型工具调用中预先拒绝可确认的非法请求，可显式启用[严格工具批次预检](docs/strict-tool-batches.md)。它不提供跨工具事务，也不替代宿主权限判断。

## 原生模型重试策略

涉及计费或关键业务的模型调用，建议显式选择保守策略：

```python
from qianzhi_harness import OpenAICompatibleChatModel

model = OpenAICompatibleChatModel(
    retry_policy="pre_dispatch_only",
    max_retries=1,  # 仅确认连接或连接池失败时，最多额外重试一次
)
```

普通 JSON 和原生 SSE 调用均遵循此策略，`bind_tools()` 后也保留。仅在接收响应头前、传输层报告 `ConnectError`、`ConnectTimeout` 或 `PoolTimeout` 时允许有界重试。读取/写入异常、协议异常、任何 HTTP 响应（包括 429 和 5xx）均不自动重放；响应读取/解析失败也不重试。响应头已经到达，或客户端事件钩子使异常阶段不可确认时，连接类错误同样按不确定结果处理，因此配置事件钩子时保守关闭连接重试。退避前及每次安全模式尝试前检查取消。SSE 仍需合法 finish reason 与 `[DONE]`。

默认 `retry_policy="legacy"` 保持兼容：非流式调用可能重试读写超时以及 HTTP 408/409/429/500/502/503/504；原生 SSE 可能重试连接失败和明确的 429 响应。**旧重试策略可能重复已派发请求并增加费用。**

安全模式为当前请求禁用 HTTPX 自动重定向与客户端认证挑战重放，显式 API Key/请求头认证仍有效。宿主需使用能够如实报告故障阶段的可信客户端及传输层；自定义传输、钩子、代理和网关可能隐藏派发阶段或自行重放。参见 [HTTPX 异常定义](https://www.python-httpx.org/exceptions/) 和 [超时定义](https://www.python-httpx.org/advanced/timeouts/)。这是 SDK 重试策略，不是供应商回执、结算保证或 exactly-once 合同。HTTP 状态与流式异常元数据描述协议观测，不能据此认定未收费。宿主负责请求准入、实际用量对账和 SDK 外基于真实合同授权的重试。

### 接入具备计量凭证的 OpenAI 兼容网关

对于明确支持请求绑定完成响应的网关，可组合 `require_request_linked_identity=True`、`pre_dispatch_only`、`idempotency_key_factory`、`require_finish_reason=True` 和非流式模式。仅当 `X-Request-Id`、`id=chatcmpl-{key}`、`object=chat.completion` 及请求模型名完全匹配，才释放正文、工具和用量。未匹配时结果未知、不重放；这不是计费回执。普通供应商和流式模式不应开启此选项，持久对账仍由宿主负责。

依据供应商实际模型限制设置输出预算，在网关支持关联回执时由宿主生成和保存请求标识：

```python
from uuid import uuid4
from qianzhi_harness import OpenAICompatibleChatModel

model = OpenAICompatibleChatModel(
    retry_policy="pre_dispatch_only",
    max_retries=0,
    max_output_tokens=512,  # 按实际模型和供应商限额配置
    idempotency_key_factory=lambda: uuid4().hex,
    require_finish_reason=True,
)
```

每次逻辑模型调用只在供应商回执报告权限之外调用一次同步宿主标识工厂；允许的派发前重试沿用原标识，后续新调用向工厂申请新标识。需要持久对账时宿主应在派发前分配并记录自己的标识。这只发送 `Idempotency-Key`，不保证供应商普遍支持 exactly-once。`max_output_tokens` 可选，映射 OpenAI 兼容的 `max_tokens`，SDK 不擅自设置统一上限。显式非法或截断的非流式终态抛出 `ModelResponseError`，不会释放部分工具调用；开启严格终态后，缺少 finish_reason 也会拒绝。仅保留完整且自洽的供应商报告用量，否则保持未知而非补零。非密钥请求标识可从对应响应或异常元数据获取（HTTPX 异常可查询原请求头）；真实回执和结算仍须宿主核验。

## 宿主可信模型派发

在既有逻辑模型调用边界，可按单次运行显式安装必须成功的宿主准入与终态回调；没有新增第二执行循环，也不是内置计费引擎。

```python
from qianzhi_harness import ModelDispatchHooks

# host_admit 与 host_terminal 为应用宿主的可信回调。
# host_admit(context) 只有返回真正的 True 才允许该逻辑调用。
# host_terminal(outcome) 负责记录/回查本次观测结果，并返回 None。
hooks = ModelDispatchHooks(authorize=host_admit, terminal=host_terminal)
result = await agent.run("使用已授权工具", dispatch_hooks=hooks)
# new_run(...)、AgentRun.run(...)、AgentLoop.ainvoke(...)
# 和 AgentLoop.astream_events(...) 也支持。
```

`ModelDispatchContext` 包含不透明的 `run_id`、`invocation_id`、`parent_invocation_id`、`depth` 和 `dispatch_id`；最后一项与模型事件 node ID 对应。组合 Agent 与子 Agent 共享根 run ID 和宿主显式配置的回调，但每次逻辑派发都有不同 ID，独立运行及子域相互隔离。低层 loop 每次执行也会获得独立根 ID，不取自 thread label 或快照。它们仅是执行关联坐标，不是已鉴权租户、业务操作身份或可跨进程恢复的幂等键。

可信供应商适配器可在实际模型调用过程中读取 `current_model_dispatch()`，由宿主自己的存储记录每个物理 HTTP 尝试，显式报告真实观测：

```python
from qianzhi_harness import ModelReceipt, current_model_dispatch, report_model_receipt

context = current_model_dispatch()
# 在适配器实际处理物理尝试时，使用确实观测到的信息：
if context is not None:
    report_model_receipt(context, ModelReceipt(
        attempt_id=host_attempt_id,
        provider_receipt_id=observed_provider_receipt_id,  # 未观测到就传 None
        usage=observed_usage,  # 有界整数映射；未知就传 None
    ))
```

每个实际、已知的物理尝试由宿主生成独立 attempt ID，不能用一次逻辑调用数冒充物理次数。宿主 ID **不是**供应商回执。SDK 不观察隐藏的传输重试次数、不从 `AIMessage`、工具输出或模型生成正文推断可信回执，也不将未知 token/费用默认为零。原生模型 usage 元数据不会自动升级成可信回执。适配器仅报告无敏感内容的不透明 ID 和确实观测到、与宿主约定单位的供应商数量，由宿主验证。必须传入当前实际 scope 的原始 context 对象，复制、跨域或已结束的 context 会被拒绝。同一 attempt 完全相同的报告幂等，冲突或过量报告停止结果释放。每次逻辑派发至多128条报告、每条至多32个非负整数字段。SDK 事件观察器/正文流回调、协作取消回调、工具／schema 序列化和执行回调均不能使用适配器动态回执作用域。只有受信供应商适配器的真实物理尝试观测可以显式报告；这是 Python 执行作用域边界，不是操作系统级隔离或针对恶意进程内代码的沙箱。

准入开始后，每次逻辑派发最多尝试投递一次终态回调，包含不可变 context、适配器显式回执报告（缺失为 `None`）与状态：

- `not_dispatched`：宿主拒绝／准入失败，或实际进入适配器前取消。
- `returned`：适配器已返回，不代表已确认收费或通过业务验收。
- `failed_unknown` / `cancelled_unknown`：已进入适配器，供应商处理或费用可能未知。

此接口只守实际模型派发，不是整次运行准入，也不证明业务完成。可信低层中间件可以短路并返回合成最终文本、完全不派发供应商，此时不会调用模型派发回调。严格工具批次模式仍拒绝没有原始模型绑定的合成工具调用。整次运行的业务准入应由宿主独立负责。配置准入回调时只有严格的 `True` 放行；配置终态回调时必须返回 `None`。与可隔离失败的遥测观察器不同，准入/终态异常和取消应停止运行。适配器执行后的终态回调失败不会重发模型或继续执行模型提出的工具。重复取消、进程退出仍可能中断终态回调投递，因此不是持久账本或 exactly-once 合同。关键业务应由宿主在实际派发前持久记录准入、回查不确定结果，并确保手工续跑或外部重试不会绕开未解决的准入记录。不向这些回调传递原始提示词、工具载荷或异常文本。模型 factory / bind_tools 不应执行供应商 I/O；宿主自定义 middleware/adapter 若在该边界之外派发或重试，仍由宿主负责。

## 目录结构

```text
qianzhi-harness/
├── assets/
│   ├── architecture.svg    # 中文架构总览图
│   └── architecture.en.svg # 英文架构总览图
├── src/qianzhi_harness/
│   ├── engine/          # 线性执行内核、消息、报文、钩子、审批挂起与内存存储
│   ├── harness/         # 五层确定性 Harness 中间件栈、上下文修剪与预算控制
│   ├── guardrails.py    # 输入/工具护栏短路熔断器
│   ├── patterns.py      # ReAct / Plan-and-Execute / Structured / Verify-Refine
│   ├── profiles.py      # guarded / balanced / autonomous 模型能力档位
│   ├── runtime.py       # OpenAICompatibleChatModel、BudgetGuardMiddleware 与工厂函数
│   └── sqlite_store.py  # 异步 SQLite（WAL）持久化检查点存储
├── tests/               # 单元测试与 v0.2.0 范式/档位回归测试
├── pyproject.toml
├── LICENSE              # Apache License 2.0
├── README.md            # 英文
└── README.zh-CN.md      # 中文
```

---

## 开发与测试

```powershell
# 运行单元测试
python -m pytest -v

# 代码风格检查（如已安装 ruff）
ruff check src tests
```

---

## 反馈与贡献

如需报告问题或提出建议，请通过 [GitHub Issues](https://github.com/hqh0421/qianzhi-harness/issues) 提交最小复现、Python 版本及 SDK 版本。共享日志前请移除凭据和私密输入。

## 关联项目

- [千智（Qianzhi）AgentOS 平台](https://github.com/hqh0421/qianzhi)：提供工作区隔离、RBAC、RAG/OCR、代码沙箱、RPA 与可视化工作流的自托管 AgentOS 平台（平台授权与 SDK 独立，使用 SDK 无需部署平台）。

## 开源许可（License）

本独立 SDK 基于 [Apache License 2.0](LICENSE) 开源发布（SPDX：`Apache-2.0`）。在遵守许可条款的前提下，你可以使用、修改、分发及在商业项目中集成此 SDK。千智 AgentOS 平台采用独立的 AGPL-3.0-only 开源许可，其他商业授权须与相应权利人另行签订书面协议；本 SDK 的许可不会改变千智平台或本仓库范围之外代码的许可。请参阅各仓库的 LICENSE。

## 社区协作

- [贡献指南](CONTRIBUTING.md)
- [分支与版本发布规范](docs/RELEASE.md)
- [社区行为准则](CODE_OF_CONDUCT.md)
- [安全政策](SECURITY.md)：疑似漏洞应私密报告，不要在公开 Issue 中披露细节。
