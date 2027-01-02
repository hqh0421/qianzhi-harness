# 有界并行智能体任务

`ParallelAgentRun` 是由可信宿主显式安排的并行执行与汇聚机制。每个 `AgentTask` 独立配置自己的 Agent、任务标识、提示词和宿主授予的精确 HostTool 对象。各分支复用现有 AgentLoop，在同一进程、同一 asyncio 事件循环中最多同时执行 `max_concurrency` 个任务，按输入顺序返回结果，而不是按完成顺序。

```python
from qianzhi_harness import AgentLimits, AgentTask, ParallelAgentRun

# researcher / reviewer 是应用已配置的 Agent；如需工具，需显式授予。
run = ParallelAgentRun(
    tasks=(
        AgentTask("research", researcher, "检索已授权资料"),
        AgentTask("review", reviewer, "独立审查给定证据"),
    ),
    max_concurrency=2,
    limits=AgentLimits(max_model_calls=12, max_tool_calls=8, max_depth=2),
)
result = await run.run()
for item in result.tasks:
    print(item.task_id, item.output)
```

- 并发度由宿主显式指定（不得超过任务数），任务数必须小于等于共享模型调用预算；任务标识不可重复。所有分支在派发前校验直接能力授予，后续委派继续沿用现有逐级权限校验。
- 所有分支共享 SDK 模型调用、工具调用及委派深度预算；调度根为深度 0，分支从深度 1 开始。各分支上下文、检查点、调用标识独立。SDK 计数并不等于供应商实际调用、Token 或金额。
- 任一分支失败时，停止接纳新任务，取消并等待在途任务退出，抛出 `ParallelAgentError`（失败任务标识、根/分支调用 ID 与尝试次数；可在派发前读取 `run.run_id` 关联回执），不发布部分汇聚结果，不自动重试。取消传播为 `CancelledError`。已开始的外部操作可能完成，宿主负责授权与回执核对；共享的可变 HostTool 及 dispatch hooks 需要宿主保证并发安全。
- 统一执行事件拥有同一根 ID、全局递增序列、独立分支调用 ID；不透传环境中的私有文本或推理流。原 Agent 仍然拒绝单个模型回复中的多工具批量调用。

这是进程内、单次使用的高代码编排能力，不是 StateGraph 并行状态归约、后台异步任务、跨进程恢复、动态交接、共享工作空间或生产级 A2A 协作调度。新增状态图并行归约及动态交接见[持久化多智能体工作流](durable-multi-agent.zh-CN.md)，不改变本独立原语的边界。

[English](parallel-agent-tasks.md)

## 开发验收

Python 3.11 / 3.12 各 452 项通过，3 项跳过，含 15 个并行任务用例。实际合成 HTTP loopback 验证两个并发请求的独立回执绑定，错身份回执拒绝汇聚。无外部模型请求；PostgreSQL / 生产验收和发布仍需单独完成。
