# 严格人工审批恢复

[English](approval-recovery.md)

审批授权的是某个确定的已持久化请求，而不是模型生成的工具调用 ID。宿主在副作用之前调用 request_approval，SDK 的 SQLite 或内存存储原子保存中断检查点、待决请求及唯一审批令牌。真实审批人身份由宿主确认；宿主必须将主体、业务操作 ID、工具版本、归一化请求和相关政策纳入语义绑定，并在执行前重新检查当前权限。SDK 不代替宿主身份认证。

恢复决定须携带原待决申请的 approval_token 与布尔 approved 字段：

    paused = await loop.ainvoke({"messages": [...]}, config)
    pending = paused["__interrupt__"][0]
    result = await loop.ainvoke({
        "qianzhi_resume_decisions": {
            pending.id: {
                "approval_token": pending.value["approval_token"],
                "approved": True,
            },
        },
    }, config)

令牌仅供可信宿主和经过认证的审批接口使用，不得暴露给模型、无关租户或普通日志。未知、已接受、过期、绑定冲突与非布尔决定，在写入审批批次前即拒绝。多项审批可分批提交，所有待决请求均有决定后才原子领取最终重放；之前不会重跑工具。即便模型重复使用同一 call ID，新审批轮次仍生成全新令牌。宿主重算的请求若改变，不得消费旧决定。

已领取审批因超时、进程退出或其他异常中断时，不自动重放；宿主须核对外部实际效果及权威回执。普通工具仍需宿主幂等，涉及副作用的工具建议使用[可选持久执行账本](execution-ledger.zh-CN.md)。这不保证跨系统、副作用恰好一次或分布式高可用，宿主仍需串行化同会话普通运行、隔离租户并明确恢复授权。

原审批调用方必须携带新令牌。旧版残留的待决记录需显式审核，无法安全自动升级。严格审批要求适配器实现原子中断和最终领取，SDK 实现 SQLite、InMemoryAgentStore 及可选 PostgreSQL 适配。PostgreSQL 每个活跃执行须提供独占、空闲、autocommit 的 psycopg dict_row 连接，以便在工具派发前提交独立审批事务；拒绝外层事务与旧版残留记录，不擅自提交业务事务或删除历史数据。未实现新协议的自定义存储须明确拒绝审批。内存存储不具备进程间持久性。

运行[审批示例](../examples/approval_resume.py)或 tests/test_strict_approval.py 中的长期回归测试。
