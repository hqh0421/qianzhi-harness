# Strict human approval recovery

[简体中文](approval-recovery.zh-CN.md)

An approval authorizes a specific stored request, not a model-generated tool call ID. When a host calls request_approval before a side effect, the SDK's SQLite or in-memory store atomically saves the suspension checkpoint, pending payloads and unique approval tokens. Use host-authenticated approval UI/API. The host must include the semantic binding (principal, operation ID, tool revision, normalized request, relevant policy) in the request and recheck current permissions before dispatch. The SDK does not authenticate human reviewers.

A new approval response must include the exact pending token and a boolean approved field:

    paused = await loop.ainvoke({"messages": [...]}, config)
    pending = paused["__interrupt__"][0]
    response = {
        "qianzhi_resume_decisions": {
            pending.id: {
                "approval_token": pending.value["approval_token"],
                "approved": True,
            },
        },
    }
    result = await loop.ainvoke(response, config)

The token is host-facing. Do not expose it to a model, unrelated tenant or ordinary logs. The SDK refuses unknown, already accepted, stale, mismatched and non-boolean decisions before mutating the approval batch. Multiple approvals can be staged in separate response batches; no tool replay happens until all pending requests have a decision. The final batch atomically claims replay. The next approval round generates a new token, even when a model reuses a call ID. A changed host request cannot consume an old decision.

A claimed round is not automatically restarted on timeout or process death. Host recovery must inspect actual side effects and authoritative receipts. Ordinary tools still require host-managed idempotency; use the optional [durable tool ledger](execution-ledger.md) for verified operation receipts. This does not guarantee distributed or external exactly-once effects. Hosts must serialize ordinary same-thread runs, enforce tenant boundaries, and authorize recovery.

Existing approval callers must send the new token. Legacy pending rows cannot be upgraded automatically; review them explicitly. Strict approval suspension and final claim require atomic store methods; the SDK implements them for SQLite, InMemoryAgentStore and the optional PostgreSQL adapter. PostgreSQL requires one dedicated idle autocommit psycopg connection with dict_row per active execution, so the store can commit its own transaction before dispatch. It refuses outer transactions and legacy records rather than committing unrelated business work or dropping old data. Custom checkpointers without the protocol fail closed for approval. In-memory state is not durable across processes.

Run the [approval example](../examples/approval_resume.py) or the reusable tests in tests/test_strict_approval.py.
