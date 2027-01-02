# dev9 strict HTTP candidate — real local gateway acceptance

Date: 2027-01-02 (Asia/Shanghai). Candidate, not a released version.

Exact SDK source: `61f30c391ab806b2d873d91cb5f30ae365605808` (HTTP boundary).
Offline universal wheel built with `uv build --offline --wheel` and the
source commit timestamp, SHA-256:
`776eff5dccf1692dca1d946341378f826c2e28b88c363667857ab721593294e6`.
The wheel was installed into an isolated target and its installed package
source files were verified against the wheel. No published artifact overwritten.

## Direct SDK high-code loop

A dedicated offline Zhishu QA gateway with a freshly provisioned trusted key
identity and independent PostgreSQL/Redis ledger used the pinned local
Qwen3 1.7B Q8_0 model, context 40960 and Ollama runner (manifest SHA-256
`0d42580b168cd1ca2a6c371ca84b660dd30c42bbb2e0ebe11df5b98e75b34ca9`).
The runner and gateway had no external network route; two physical POSTs were
permitted. No vendor credentials or external paid model.

The public SDK `OpenAICompatibleChatModel` (strict request-linked identity,
`GatewaySettlementPolicy`, pre-dispatch-only retry, 512 output-token cap)
was used with `run_react`, a no-argument read-only HostTool and a SQLite
checkpointer, not a product-specific model adapter. The actual event order was
POST -> GET receipt -> tool -> POST -> GET receipt -> final answer. Each
settled matching receipt was confirmed before the SDK released the result.
The one tool listed only the two allowed synthetic names; both names appeared
in the final answer and a checkpoint was persisted.

| Real call | Input | Output | Total | Ledger |
| --- | ---: | ---: | ---: | --- |
| Tool call | 184 | 18 | 202 | settled |
| Final answer | 240 | 24 | 264 | settled |
| Total | 424 | 42 | 466 | held=0 |

Actual SDK usage exactly matched the independently queried PG ledger; Redis
contained only its control key and no active occupancy. The first isolated
startup was stopped before any dispatch because the Windows venv wrapper
PID did not match the loopback listener; the exact base interpreter was then
used with a fresh zero-request gateway, without replaying a model call.

## Independent product adapter

Separate fresh gateway and product database; the opt-in Qianzhi Workspace
candidate was pinned to this wheel and verified on Python 3.12 through the
existing product model/host adapter, not the generic SDK HTTP path. Two actual
POSTs and two authenticated receipt reads: 236 + 416 = 652 tokens (573 input,
79 output), both settled, held=0, no Redis active occupancy. Actual tenant
and private-KB filtering, one tool ledger entry, one delivered outbox and one
SDK PG checkpoint; replay and membership revocation failed with zero
additional POSTs. Product bridge and gateway contract tests: 131 passed.

## Installed wheel regression and cleanup

- Python 3.11.14: 438 passed, 2 optional skipped, 1 A2A deprecation warning.
- Python 3.12.12: 438 passed, 2 optional skipped, 1 A2A deprecation warning.
- Total real free local model usage across the two independent scopes:
  four POSTs, four matching GET receipts, 1,118 tokens (997 input + 121 output),
  all settled; no held tokens. Both scopes independently removed their five
  disposable containers, four private socket/secret volumes and test DB
  fixtures, original Docker inventories unchanged.
- The opt-in HTTP path was independently reviewed previously; this validates
  actual local inference and ledger behavior in the exercised scope. It does
  not assert production gateway readiness, monetary settlement, quality across
  all task types or the behavior of an external paid model.

No mainline, production deployment, GitHub release or PyPI publication was
made as part of this acceptance.

## Release packaging

The release package refreshes the README version label in wheel metadata. All 39 SDK source files and the license were checked byte-for-byte against the actual accepted wheel; only METADATA (the README version label) and RECORD differ. The sdist carries the identical SDK files. Release SHA-256: wheel `32b918a63337062b90acd5d2b10119fa57319c0185316fc02ad753f6e18bfdbc`, sdist `77abb6059e3fb9d3e6b1cae1e8eab2c38090d7f26e3be86f2a9d9d1642765a77`.
