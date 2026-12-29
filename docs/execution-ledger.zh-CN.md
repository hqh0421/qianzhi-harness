# 持久执行账本

[English](execution-ledger.md)

可选持久 Python 工具边界通过可信 ExecutionLedger 适配协议支持 SQLite 与 PostgreSQL 账本，补充图和任务检查点：检查点本身不能证明外部写操作是否真实完成。

需要承受进程退出而不盲目重放的动作，应显式使用 **durable_tool**，而非普通 HostTool。宿主必须提供可信业务操作键（主体范围及操作 ID）、工具版本、实时授权和返回已核验 OperationReceipt 的实现。LLM 生成的调用 ID 不是可信业务身份。同一个预期业务操作在模型调用、重试、检查点和进程之间必须映射到同一个权威操作键。

1. HostTool 校验、归一化入参。
2. 宿主绑定业务身份并检查授权，人工审批可在领取前暂停。
3. SQLite 原子领取，绑定工具名称、版本、规范化入参摘要；冲突则失败关闭。
4. 本次领取授权下调用宿主实现，返回可信已提交回执；持久账本保存回执及最小脱敏结果。
5. 重试时重新授权，已确认回执直接复用。在途或未知结果抛出 OperationRecoveryRequired，不再调用工具。
6. 宿主专用核对接口使用原操作绑定向实际下游权威记录查询。缺失或不匹配的回执不能解除未知状态或授权重复派发。禁止将任意模型提供的地址、回执或核对接口暴露给模型。

每次执行和结果披露均由宿主实时授权。下游提交后的撤权不能回滚真实副作用，但必须阻止回执披露。账本不存原始入参，但存最小文本结果；由宿主配置数据库私有权限、保留期及内容脱敏。优先结合真实业务操作ID与下游幂等能力。普通 HostTool 和现有协议适配仍由宿主负责幂等，本功能显式启用。超时/取消不等于撤销外部操作；本地 SQLite 不是分布式 fencing 或高可用，不保证外部恰好一次。删除账本、换库或重新分配业务 ID 会失去该去重边界。

SDK SQLite 操作被取消时，仍会等待连接建立或关闭的协作式清理完成，再返回取消。关闭会回滚未提交工作，但已经执行的提交仍然持久化。因此取消不等于可以重新派发；等待本地 SQLite 工作线程结束可能超过请求的超时。SDK 不强行终止阻塞的 SQLite 或操作系统操作。

运行独立的合成示例：

    python examples/durable_tool.py

运行跨进程故障与恢复专项：

    python -m pytest tests/test_execution_ledger.py -q

## PostgreSQL 与宿主自有账本适配

安装可选 postgres 扩展。宿主提供可信异步连接工厂（例如配置好的 psycopg 连接池 connection 方法），每次租借返回独占、空闲、autocommit 且使用 dict_row 的连接，固定宿主选择的 schema。PostgreSQL 账本通过唯一业务操作键、事务原子领取和派发前同步提交防止同键盲重放；拒绝外层事务，不负责部署数据库或主从切换时封禁旧主。

    ledger = PostgresExecutionLedger(pool.connection)
    await ledger.setup()

与 SQLite 示例一样将账本交给 durable_tool。宿主也可实现 ExecutionLedger 适配既有权威业务账本，但必须完成等价的领取、回执及核对语义实证，不能用内存缓存或未核验回执替代。长期 PostgreSQL 用例实际验证隔离建表、独立进程、并发领取、取消及权威下游回执核对。

通过 examples/postgres_durable_tool.py 可运行完整合成数据库示例，需按照示例说明配置独立临时测试库。
