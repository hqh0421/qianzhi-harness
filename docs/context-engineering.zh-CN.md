# 分层上下文工程

[English](context-engineering.md) | **简体中文**

上下文不是全局消息列表。宿主决定身份、作用域、持久化和授权；模型只接收本次调用临时投影出的上下文。

| 层级 | 生命周期 | SDK 职责 |
| --- | --- | --- |
| 运行 Run | 一次调用 | Token 预算、工具调用与结果配对、临时投影、辅助调用预算 |
| 会话 Session/Thread | 多轮对话 | 检查点保留原始历史；按需整轮压缩与工具结果持久化引用 |
| 用户/主体及集合 | 跨会话 | 经明确授权的有界检索，可插拔记忆接口 |
| 组织/工作空间 | 企业制度与知识生命周期 | 宿主管控权限与委托检索，不默认跨用户或租户互通 |

原始消息、审批、执行回执和业务状态不能由模型摘要替代。摘要可能遗漏或歪曲事实；摘要和检索文本都是不可信参考，而非授权或权威事实。涉及决策时应回读原始证据。宿主负责数据保留、加密、物理删除、身份与权限策略；SDK 的 SQLite 分区不是身份服务或操作系统沙箱。

## 高码接入（0.5 开发源码）

```bash
python -m pip install .
python examples/context_engineering.py
```

离线示例使用脚本模型，但实际运行 SDK、真实 Python 工具、长结果归档、逐次授权回读、已有记忆检索、结构化摘要与 SQLite 检查点核对，无需网络或模型凭证。

- `ContextWindowPolicy(..., semantic_compaction=SemanticCompaction(summarizer=...))` 在最终输入超过预算时按默认每次调用一次，执行独立准入、有界的异步摘要。`ModelSemanticSummarizer` 支持显式小模型适配器，无工具、无流式、无隐藏重试、明确输出上限和严格完成判断。未启用时保持确定性裁剪；摘要已返回但格式无效时仅在显式许可下回退，不确定调用结果会终止。摘要缓存仅在本次运行存在；来源标识是输入局部标识，非永久读取授权。含归档引用的历史轮次保留实际引用。组合 `AgentConfig` 暂不允许模型辅助压缩，需使用显式 `AgentLoop`，直到组合共享预算覆盖辅助调用。
- `ToolResultOffloadMiddleware(OffloadBinding(scope, conversation_id), SqliteOffloadStore(...), tool_names=(...), authorize_read=...)` 仅归档明确允许的成功文本工具结果。未配置授权回调时不会暴露回读工具；每次分页回读均由宿主授权，引用不透明并绑定会话。原始检查点保留，因此不代表节省本地磁盘或支持二进制附件存储。
- `MemoryRetrievalMiddleware(ScopedMemory(...), backend, authorize=...)` 对当前真实用户请求按显式绑定检索。`SqliteLexicalMemoryStore` 支持有界中英文词法检索；企业语义后端实现 `MemoryRetriever.search(scope, query, limit=...)` 接口。检索不自动写记忆；不会隐式连接语义服务或在远端失败后静默切换词法检索。同一次工厂配置不要叠加旧版 `scoped_memory` 全量读取。
- `create_harness_loop(context_policy=..., tool_offload=..., memory_retrieval=...)` 校验同一会话绑定，按卸载、检索、严格最终投影预算的顺序执行，默认均关闭。

## 可观测接入

安装 `.[otel]` 以获取可选 API。宿主自行配置 OpenTelemetry tracer、meter 与 exporter（SDK 不创建导出器）。根调用内使用：

```python
with OpenTelemetryObserver(tracer=tracer, meter=meter, mingjian_metadata=True) as observer:
    # 创建各组件时配置对应回调：
    # context_report_sink=observer.context_report_sink
    # ToolResultOffloadMiddleware(..., report_sink=observer.offload_report_sink)
    # MemoryRetrievalMiddleware(..., report_sink=observer.memory_report_sink)
    result = await loop.ainvoke(value, config, event_sink=observer.event_sink)
```

观察器将 SDK 实际产生的 Agent、模型和工具生命周期事件关联为 span，记录上下文指标。Graph、MCP、A2A 协议专属 span 需要进一步插桩，不会虚构未观察到的操作。`mingjian_metadata=True` 使用明鉴现有 `opik.metadata.*` 命名空间映射。这表示 OTLP 元数据线格式适配，并非现网接收或完整治理已经通过。宿主仍负责配置并授权 Collector/后端、凭证、资源属性与留存策略。

## 可选企业集成

保持 SDK 本地、离线可运行，不强制依赖知识服务。企业部署可以通过可信检索适配器连接现有知识引擎（例如知序）。宿主管理凭证，将已认证的租户、主体、集合绑定到已授权数据集，仅发送必要查询与预算，并校验响应身份、证据 ID 和当前有效性。作用域不匹配、授权不可用、结果无效时必须拒绝；模型不能选择检索范围或服务地址。通用记忆接口并不等于已经通过任意现网后端的联调。

可观测与治理独立于存储和模型执行。宿主可显式配置仅元数据的 OpenTelemetry 导出到 Collector 或治理平台（例如明鉴）。不要导出原始对话、查询、产物、凭证或模型推理内容。估算 Token 不等于供应商真实用量与结算回执。用户授权与数据生命周期仍由宿主负责。

## 验收标准

统一任务对照确定性裁剪、结构化摘要、适当启用卸载/检索。记录投影输入估算、单独记录真实模型用量、辅助调用次数、耗时、任务与证据正确性及权限拒绝结果。覆盖多轮历史、工具批次、重试与恢复、撤销权限、同主体不同会话及不同主体/租户。必须在有代表性的业务任务中评估效果，才能宣称质量或成本改善。
