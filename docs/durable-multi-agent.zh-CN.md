# 持久化多智能体工作流

示例仅依赖已安装 SDK 和合成模型，不需要外部模型账号或密钥。

```bash
python -m pip install qianzhi-harness==0.4.0
python examples/durable_multi_agent.py
```

示例先通过 `ParallelStage` 并行采集两份独立证据，将按序汇聚结果提交至 SQLite 检查点，暂停后重新构造图并恢复下一阶段。路由 Agent 动态交接给计算 Agent，后者执行得到明确授权的真实 Python 工具。再次打开已完成工作流时，直接返回已提交结果，不重新派发。

## 持久化编排

- `StateGraph` 节点可使用 `ParallelStage(branches, reducers, max_concurrency)`。宿主声明分支和并发数，每个分支接收独立 JSON 快照。按声明顺序归约；重复写同一字段需要显式的同步可信归约函数。
- `SqliteGraphStore` 以原子版本 CAS 提交。只有全分支成功才提交汇聚。使用 `run(..., pause_after=1)` 暂停，用相同定义版本、结构、存储重新构造后调用 `resume(run_id)` 安全恢复。
- 已派发未提交的阶段禁止自动重放，不推断外部操作未发生。重要副作用使用执行账本和权威回执对账。一个阶段计为一个图步骤，不代表任意 Python 分支共享模型或 Token 预算。取消为协作式，同步函数不能阻塞事件循环。

## 动态交接

- `HandoffRun(targets, routes, entry, ...)` 由宿主预先声明 Agent、工具授权范围和合法后继节点。默认最终输出须符合 `{"next_target":"目标ID","message":"任务或最终答案"}`，结束时 next_target 为 JSON null。
- 宿主也可配置返回 `HandoffDecision` 的同步选择器。只有决策中的消息交给新调用；历史对话、系统提示词、工具、审批决定不自动继承。
- 所有交接共享 `AgentLimits` 逻辑模型/工具调用预算；`max_handoffs` 单独限制跳转次数。非法路线和未授权能力直接停止，不返回部分结果，不自动重试。逻辑调用次数不是供应商 Token、耗时或费用。

## 上下文和记忆

通过 `AgentConfig(..., context_policy=ContextWindowPolicy(context_window=8192, reserved_output_tokens=512))` 显式启用。策略按可用输入窗口和保留输出空间检查模型请求，包括系统指令和工具描述。可配置可信模型专用估算器；默认估算不代表供应商准确计数。历史整轮压缩需显式授权，不能切断仍需使用的工具消息或静默丢失内容。记忆由低层显式、宿主管理、按线程绑定的接口接入，不是全局跨用户记忆服务。

本地持久记忆示例：宿主根据已认证身份选择范围，然后绑定一个明确的对话线程：

```python
from qianzhi_harness import (
    ContextWindowPolicy, MemoryScope, MemoryRecord, ScopedMemory,
    SqliteMemoryStore, InMemoryAgentStore, create_harness_loop, HumanMessage,
)

store = SqliteMemoryStore("memory.db")
# 实际服务应根据已认证的宿主身份确定 ID，不接收模型提供的授权范围。
scope = MemoryScope("tenant-a", "principal-a", "preferences")
store.put(MemoryRecord(scope, "units", "使用公制单位。"))
binding = ScopedMemory(scope, "conversation-1", store)
# model 是宿主配置的 ChatModelBase，输出上限与预留匹配。
loop = create_harness_loop(model=model, tools=[], context_policy=ContextWindowPolicy(8192, 512),
                           scoped_memory=binding, checkpointer=InMemoryAgentStore())
result = await loop.ainvoke({"messages": [HumanMessage(content="准备报价")]},
                            {"configurable": {"thread_id": binding.thread_id}})
```

记忆作为不可信参考数据注入，不是系统指令；写入、删除始终由宿主显式操作。线程绑定在访问检查点前校验。SQLite 按租户、用户及集合分区存储，不负责身份认证或文件加密。

单项能力参见[并行任务](parallel-agent-tasks.zh-CN.md)、[审批恢复](approval-recovery.zh-CN.md)、[执行账本](execution-ledger.zh-CN.md)。

## 能力边界

Harness 保持轻量嵌入式 SDK 定位。本例验证工程闭环，不代表真实模型效果、分布式调度、未知副作用后的分支级恢复、多租户隔离、外部操作恰好执行一次或生产级 A2A 网络能力。身份、业务授权、记忆检索权限、对账和部署由宿主负责。
