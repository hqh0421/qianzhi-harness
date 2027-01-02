# A2A client task receipts

[简体中文](a2a-client-receipts.zh-CN.md)

An optional local receipt store allows an SDK client to reopen a known A2A task without resubmitting the original work. The host supplies the path, authenticated scope and a stable private secret. The official A2A SDK remains responsible for the standard wire protocol.

```python
from pathlib import Path
from qianzhi_harness.a2a import A2AClient, A2ADurableTaskStore

# peer is a trusted, pinned A2APeer configured by the host.
# scope_id comes from authenticated host state; secret is stable random bytes
# held in a private host secret store, never supplied by a model.
store = A2ADurableTaskStore(Path("private/a2a-receipts.db"), scope_id, secret)
async with A2AClient(peer, task_store=store) as client:
    task = await client.send_text("Process the authorized task")

# Persist the returned task ID in the host's own task record.
# Reopen the same verified peer without replaying the message.
async with A2AClient(peer, task_store=store) as restored:
    result = await restored.get_task(task.id)
```

This example assumes the peer returned a Task, not a direct Message. The receipt records only a scoped binding plus task and context identifiers with an integrity MAC; message/artifact contents and plaintext credentials are not stored. Use a private local directory and a host-managed secret of 32–128 random bytes. Changing the scope, peer identity, bearer or secret intentionally disables prior receipt access. Altered receipts fail before dispatch; this is not anti-deletion or anti-rollback protection. Protect the receipt database and the secret from untrusted users. It is not an authentication system, encrypted store or untrusted-host sandbox.

A send that failed to return or persist a receipt has unknown outcome. Reconcile through authoritative host/peer evidence, never auto-resubmit. Cancellation performs a read-only context identity check before dispatch. The peer must enforce authorization and task identity; cancellation cannot undo earlier side effects. Remote task execution persistence, restart recovery, streaming, push and cross-framework operational acceptance remain separate gaps. The local example keeps the loopback server running while reopening the client.

Run `python examples/a2a_loopback.py` after installing the optional `a2a` extra. The demonstration uses a synthetic model, random test-only secrets and a temporary SQLite directory that is cleaned up. It does not require external model accounts or network.
