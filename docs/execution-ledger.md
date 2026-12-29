# Durable execution ledger

[简体中文](execution-ledger.zh-CN.md)

The optional durable Python tool boundary uses a local SQLite ledger. It complements graph checkpoints: a task checkpoint alone does not prove whether an external write happened.

Use **durable_tool** rather than a plain HostTool for an operation whose result must survive process death. The host provides the trusted business operation key (scope plus operation ID), revision, authorization and a handler returning a verified OperationReceipt. Never use an LLM-generated tool call ID as the business identity. The same intended business operation must map to the same authoritative key across model calls, retries, checkpoints and processes.

1. HostTool validates and normalizes arguments.
2. The host binds the business identity and checks authorization; human approval may suspend before the claim.
3. The SQLite ledger atomically claims the request, binding its tool name, revision and canonical argument digest. A conflicting binding fails closed.
4. The handler executes once for this claim and returns a trusted committed receipt. The ledger stores the receipt and minimal redacted result.
5. On retry, a verified receipt is reused after reauthorization. An in-flight or unknown outcome raises OperationRecoveryRequired rather than dispatching again.
6. Host-only reconciliation must query the authoritative external store using the original operation binding. A missing or mismatched receipt cannot clear the uncertainty or authorize another dispatch. Never expose this operation to model-defined endpoints or arbitrary model-provided receipt data.

The host must authorize both execution and disclosure each time. Revocation after a downstream commit cannot undo the effect but must prevent disclosure. The ledger stores minimal result text, not raw arguments: configure private storage access and retention. Use a business domain key and verify downstream idempotency where supported. Ordinary HostTool and protocol adapters still require their own host-managed idempotency; this feature is opt-in. A timeout/cancellation cannot undo an external action. SQLite is not distributed fencing or high availability, and this does not guarantee exactly-once external delivery. A destructive change to the ledger or a different business key defeats its deduplication boundary.

Run the self-contained synthetic example:

    python examples/durable_tool.py

For the cross-process fault injection and recovery tests:

    python -m pytest tests/test_execution_ledger.py -q
