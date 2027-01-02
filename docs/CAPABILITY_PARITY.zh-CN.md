# 主流框架基础能力对标验收

[English](CAPABILITY_PARITY.md)

按开发者可实际完成的 SDK 任务对标，不按生态数量或厂商服务宣传判定。参考 [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview)、[AgentScope](https://github.com/agentscope-ai/agentscope)、[OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) 与 [A2A 标准](https://a2a-protocol.org/latest/specification/agent-card/)。各框架的 SDK 与服务层边界不同；这里是能力验收表，不是性能跑分，也不代表已全部追平。

| 开发者能力 | 当前 SDK 原语 | 仍需补齐或实证 |
|---|---|---|
| 单 Agent、类型化工具、结构化输出 | Agent、HostTool、run_react、run_structured_step | 干净安装及代表性真实模型工具闭环 |
| 多 Agent 角色与编排 | AgentDelegation、ParallelAgentRun、HandoffRun、StateGraph | 持久工作契约、角色状态隔离与跨进程编排 |
| 持久执行、人工审批 | 图检查点、执行账本、审批 | 全面故障注入、外部副作用对账 |
| 上下文与记忆 | 窗口、结构化摘要、工具结果卸载、隔离检索 | 分层工作日志、模型能力 Profile 与质量评测 |
| 工具及标准 | HostTool、可选官方 MCP/A2A SDK | 跨框架实测、持久任务、流式、独立授权工作区与技能 |
| A2A 客户端连续性 | 开发线可选作用域 SQLite 任务回执 | 服务端跨进程持久恢复、持续流和标准产物生命周期 |
| 流式、可观测、评测 | 事件、可选 OTel、显式 guardrails | 以固定场景衡量成功率、耗时和 Token 的统一评测 |
| 工作区及服务生态 | 宿主负责授权与适配器边界 | 可选工作区/沙箱，独立多租户服务与网络 |

### 验收纪律

1. 从精确提交构建 wheel/sdist，Python 3.11/3.12 干净安装，从公开 SDK 接口及可运行示例验收。
2. 固定场景加本地真实小模型，验证原生工具调用、工具结果证据、完成理由、用量和上限。单 Agent、多 Agent 独立权限、确定性汇聚及续跑都需实际过关；模型答错不改成成功。
3. 真实回环验证拒绝、重复、取消、未知副作用、重启和标准互操作。保持测试资源隔离并清理。
4. 同场景在锁定版本的参考框架上实测，按成功率、重复性、耗时和 Token 汇报边界；未实测不宣传全面领先。
5. 开发走 dev/feature PR，遵循 [正式发版规则](RELEASE.md) 和 [演进路线](ROADMAP.zh-CN.md)。
