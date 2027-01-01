# Opt-in gateway settlement (development candidate)

The v0.4.0.dev8 request-linked completion identity validates a completion against its request; that does not prove ledger settlement. Hosts that require the Zhishu-style settled ledger can opt into GatewaySettlementPolicy. Default model and tool behavior is unchanged.

Use OpenAICompatibleChatModel with:
- retry_policy="pre_dispatch_only", require_finish_reason=True, require_request_linked_identity=True, stream=False
- explicit stable per-operation idempotency_key_factory, configured bearer, trust_env=False
- max_output_tokens and GatewaySettlementPolicy(expected_key_id=<trusted configured 32-hex ID>, max_context_tokens=<approved context budget>)
- an HTTPS or literal-loopback HTTP gateway base URL. No endpoint discovery or cross-origin redirect is performed.

After an otherwise valid complete POST response, the adapter reads at most one GET /requests/{operation_key} at the same configured base and bearer within the remaining absolute call deadline (the same budget covers the completion, safe connection retries and lookup). It requires HTTP 200 both times (not other 2xx or Content-Range), exact declared Content-Length when present, strict JSON, bounded identity-encoded body, exact request/model/expected key/state and all three consistent usage counts against the completion and host budget. HTTP/transport failures after possible dispatch produce a sanitized ModelResponseError with the operation key (unknown upstream result); only confirmed pre-dispatch connection failures may follow the configured safe retry policy. A failed or incomplete completion never reissues POST, and never returns the completion/tool calls. Cancellation propagates. Only a sanitized gateway_ledger="settled" metadata flag is returned; no raw ledger, bearer or key ID is exposed. It is an internal gateway observation, not a vendor invoice, externally verified billing settlement, exactly-once external effect, or approval.

Hosts must issue and persist operation identities, reconcile unknown outcomes after crash, supply the trusted expected key identity rather than guessing from a receipt, and enforce business/user/tool authorization. Injected HTTPX clients, transport/hooks, proxies and TLS policies remain trusted host responsibilities. Streaming is not supported for this opt-in contract. No real service/account/model has been used for this development candidate.
