# Durable execution ledger

[简体中文](execution-ledger.zh-CN.md)

The optional durable Python tool boundary supports SQLite and PostgreSQL ledgers via the trusted ExecutionLedger adapter protocol. It complements graph checkpoints: a task checkpoint alone does not prove whether an external write happened.

Use **durable_tool** rather than a plain HostTool for an operation whose result must survive process death. The host provides the trusted business operation key (scope plus operation ID), revision, authorization and a handler returning a verified OperationReceipt. Never use an LLM-generated tool call ID as the business identity. The same intended business operation must map to the same authoritative key across model calls, retries, checkpoints and processes.

1. HostTool validates and normalizes arguments.
2. The host binds the business identity and checks authorization; human approval may suspend before the claim.
3. The SQLite ledger atomically claims the request, binding its tool name, revision and canonical argument digest. A conflicting binding fails closed.
4. The handler executes once for this claim and returns a trusted committed receipt. The ledger stores the receipt and minimal redacted result.
5. On retry, a verified receipt is reused after reauthorization. An in-flight or unknown outcome raises OperationRecoveryRequired rather than dispatching again.
6. Host-only reconciliation must query the authoritative external store using the original operation binding. A missing or mismatched receipt cannot clear the uncertainty or authorize another dispatch. Never expose this operation to model-defined endpoints or arbitrary model-provided receipt data.

The host must authorize both execution and disclosure each time. Revocation after a downstream commit cannot undo the effect but must prevent disclosure. The ledger stores minimal result text, not raw arguments: configure private storage access and retention. Use a business domain key and verify downstream idempotency where supported. Ordinary HostTool and protocol adapters still require their own host-managed idempotency; this feature is opt-in. A timeout/cancellation cannot undo an external action. SQLite is not distributed fencing or high availability, and this does not guarantee exactly-once external delivery. A destructive change to the ledger or a different business key defeats its deduplication boundary.

When an SDK SQLite operation is cancelled, the connection is still acquired or closed cooperatively before cancellation returns. Uncommitted work is rolled back by close; a commit already performed remains durable. Cancellation therefore does not authorize another dispatch and may take longer than the requested timeout while the local SQLite worker finishes. There is no forced termination of blocked SQLite or OS operations.

Run the self-contained synthetic example:

    python examples/durable_tool.py

For the cross-process fault injection and recovery tests:

    python -m pytest tests/test_execution_ledger.py -q

## PostgreSQL and host-owned adapters

Install the optional postgres extra. Supply a trusted async connection factory (for example, a configured psycopg pool's connection method) yielding exclusive idle autocommit connections with dict_row and one host-selected schema. The PostgreSQL adapter uses unique operation keys, transactional claims and synchronous commit before dispatch; it refuses outer transactions. It does not provision a server or fence old primaries on failover.

    ledger = PostgresExecutionLedger(pool.connection)
    await ledger.setup()

Pass that ledger to durable_tool exactly as with SQLite. A host can implement ExecutionLedger to bridge an existing authoritative business-operation ledger, provided its claim, receipt and reconciliation semantics are equivalent and actually tested. Do not substitute an in-memory cache or an unverified receipt. The reusable PostgreSQL tests exercise real isolated cold setup, independent processes, concurrent claims, cancellation and authoritative downstream reconciliation.

For a self-contained synthetic database example, run examples/postgres_durable_tool.py with the disposable test database settings documented in that example.
