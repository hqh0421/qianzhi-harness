# Strict tool-batch preflight / 严格工具批次预检

Opt in with `build_agent_loop(..., strict_tool_batches=True)` or
`create_harness_loop(..., strict_tool_batches=True)`. The default remains
`False`, including existing soft-tool-error and repair behavior. In strict
mode a structurally invalid batch raises before any of its tool handlers run,
even if `soft_tool_errors=True`.

- Check the complete batch's finite JSON argument objects, unique nonblank call
  IDs, registered tool instances, and the exact tool names exposed to the
  terminal provider on that model step. Each middleware may narrow, not expand,
  the preceding tool set; an empty set is explicitly bound to the provider.
  Synthetic or rewritten tool calls without the original binding are rejected.
- Validate each requested concrete `HostTool` with its existing authoritative
  argument schema and reuse the normalized values. A custom validator must be
  trusted, pure and side-effect-free. It runs once per dispatch attempt, not
  once in preflight and again in execution. Opaque tools that defer validation
  to the handler (including existing MCP/composed Agent wrappers without
  a separate validator) are rejected in strict mode. Provider presentation
  schemas alone are not runtime validation.
- A valid batch still executes concurrently. Dynamic authorization, approvals,
  rate/budget reservations, deadline, business idempotency, rollback and
  reconciliation belong to the host. A sibling may succeed before another
  handler fails or is denied. There is no multi-tool transaction or exactly-once
  promise. Do not perform external authorization or I/O in a preflight validator.
- The model checkpoint holds the exposed tool names and a digest binding both
  those names and the original tool calls. A strict pending approval must
  resume using the original checkpoint and strict mode; an old legacy pending
  round cannot be converted to strict mode by silently resuming. A missing or
  mismatched binding fails closed before approval consumption. The digest
  detects accidental mismatch in trusted storage, not malicious database
  forgery. Hosts must preserve tool implementation/configuration versions and
  recheck dynamic authorization on every execution, including recovery.
- This mode deliberately supports one terminal provider invocation per model
  step; middleware that retries or synthesizes a tool-call response must not
  bypass the binding. A structurally invalid paid-model response remains
  checkpointed when possible, not erased to encourage implicit model replay.
  The SDK never automatically retries failed preflight; operator-requested
  retry/replay must respect host uncertainty and approval state.

## 中文

通过 `build_agent_loop(..., strict_tool_batches=True)` 或
`create_harness_loop(..., strict_tool_batches=True)` 显式启用。默认关闭，
保留原来的软工具错误与修复行为。严格模式下，已知非法批次在任一工具 handler
执行前整批拒绝（即使 `soft_tool_errors=True`）。

- 整批校验有限 JSON 对象、唯一非空调用 ID、注册工具实例及本轮最终模型
  实际可见的工具名单；中间件只能收窄，空名单也显式绑定。无原始绑定或
  被改写的工具调用拒绝执行。
- 复用 `HostTool` 原有参数校验和归一化结果，每次派发尝试只校验一次。
  宿主自定义校验器必须可信、纯函数、无副作用；不能把外部授权/IO 放在预检中。
  仅由 handler 内部校验的工具（现有未提供独立校验器的 MCP/组合 Agent 包装器等）
  在严格模式拒绝，不能以模型展示 schema 代替运行时校验。
- 合法批次保持并发。动态权限、审批、预算、外部业务幂等与对账归宿主管理；
  后续某个 handler 被拒绝/出错时，其他 handler 可能已成功。本能力不是跨工具
  事务、回滚或 exactly-once 保证。
- 快照保存本轮可见工具名单与原始调用绑定摘要；审批恢复必须保持严格模式，
  缺失/不一致在消费审批前拒绝，不可静默迁移历史 legacy 挂起轮次。摘要仅用于
  可信存储的一致性检查；宿主仍须固定工具实现/配置版本，并在每次（包括恢复）
  执行时重新动态授权。
- 严格模式每轮只允许一次实际 provider 调用；不能通过中间件重试或合成工具
  请求绕过绑定。非法付费模型返回尽可能先保留快照，不隐式重放；人工恢复由宿主
  处理业务不确定性和审批状态。
