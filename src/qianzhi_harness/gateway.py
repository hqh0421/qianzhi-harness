"""Opt-in verification of a request-linked gateway's internal settled ledger.

A gateway ledger observation is not a vendor invoice, payment, or proof of
exactly-once execution. This policy shares the narrow Zhishu-style receipt
contract across host adapters without embedding a provider or credential.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class GatewaySettlementPolicy:
    """Explicit expected identity and budget; never infer identity from a response."""

    expected_key_id: str = field(repr=False)
    max_context_tokens: int
    lookup_timeout: float = 5.0
    max_response_bytes: int = 1024 * 1024

    def __post_init__(self) -> None:
        if type(self.expected_key_id) is not str or not re.fullmatch(r"[a-f0-9]{32}", self.expected_key_id):
            raise ValueError("Expected gateway key identity must be a 32-character lowercase hex ID")
        if type(self.max_context_tokens) is not int or not 1 <= self.max_context_tokens <= 2**31 - 1:
            raise ValueError("Gateway context budget must be a positive bounded integer")
        if (type(self.lookup_timeout) not in (int, float) or not math.isfinite(self.lookup_timeout)
                or not 0 < self.lookup_timeout <= 30):
            raise ValueError("Gateway lookup timeout must be between 0 and 30 seconds")
        if type(self.max_response_bytes) is not int or not 1024 <= self.max_response_bytes <= 16 * 1024 * 1024:
            raise ValueError("Gateway response byte budget is out of range")

    def match(self, data: object, *, request_id: str, model: str,
              usage: dict[str, int], max_output_tokens: int) -> bool:
        """Pure contract check; does not issue HTTP, attribute vendor bills or authorize tools."""
        if type(data) is not dict or (data.get("id") != request_id or data.get("model") != model
                or data.get("state") != "settled" or data.get("key_id") != self.expected_key_id):
            return False
        names = ("input_tokens", "output_tokens", "total_tokens")
        if type(usage) is not dict or not all(
            type(data.get(n)) is int and 0 <= data[n] <= self.max_context_tokens
            and type(usage.get(n)) is int and usage[n] == data[n] for n in names
        ):
            return False
        return (data["input_tokens"] + data["output_tokens"] == data["total_tokens"]
                and type(max_output_tokens) is int and 1 <= max_output_tokens <= self.max_context_tokens
                and data["output_tokens"] <= max_output_tokens)
