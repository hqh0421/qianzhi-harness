"""Approval request identity and fail-closed decision validation.

The host still authenticates human approvers and owns the semantic payload
(subject, tool revision, arguments, policy). The SDK binds a decision to an
exact stored request and a unique approval token, never just a model call ID.
"""
from __future__ import annotations

import json
import math
import uuid
from dataclasses import dataclass
from typing import Any

__all__ = ["ApprovalDecision", "ApprovalError", "ApprovalRecoveryRequired", "ApprovalResume"]


class ApprovalError(ValueError):
    """Invalid, stale, duplicate, or mismatched approval decision."""


class ApprovalRecoveryRequired(ApprovalError):
    """A claimed/legacy approval round requires explicit host reconciliation."""


@dataclass(frozen=True)
class ApprovalDecision:
    payload: dict[str, Any]
    decision: dict[str, Any]


@dataclass(frozen=True)
class ApprovalResume:
    remaining: tuple[dict[str, Any], ...]
    decisions: dict[str, ApprovalDecision]


def _validate_json(value: Any, depth: int = 0) -> None:
    if depth > 32:
        raise ApprovalError("Approval data exceeds nesting limit")
    if value is None or type(value) in (bool, int, str):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is list:
        for item in value:
            _validate_json(item,depth+1)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            _validate_json(item,depth+1)
        return
    raise ApprovalError("Approval data must contain finite JSON values")


def _canonical(value: Any) -> str:
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def _json_object(value: Any) -> dict[str, Any]:
    if type(value) is not dict or any(type(key) is not str for key in value):
        raise ApprovalError("Approval data must be a JSON object")
    try:
        _validate_json(value)
        wire = _canonical(value)
        if len(wire.encode("utf-8")) > 65536:
            raise ApprovalError("Approval data exceeds size limit")
        parsed = json.loads(wire)
    except (TypeError, ValueError, RecursionError) as exc:
        raise ApprovalError("Approval data must be finite JSON") from exc
    return parsed


def prepare_pending(payloads: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if not payloads:
        raise ApprovalError("An approval checkpoint requires pending requests")
    pending = {}
    for value in payloads:
        payload = _json_object(value)
        call_id = payload.get("call_id")
        if type(call_id) is not str or not call_id or len(call_id) > 256 or call_id in pending:
            raise ApprovalError("Approval requires a unique current tool call ID")
        if "approval_token" in payload or "approved" in payload:
            raise ApprovalError("Approval request contains a reserved decision field")
        payload["approval_token"] = uuid.uuid4().hex
        pending[call_id] = payload
    return pending


def validate_decisions(
    payloads: dict[str, dict[str, Any]],
    accepted: dict[str, dict[str, Any]],
    submitted: Any,
) -> dict[str, dict[str, Any]]:
    if type(submitted) is not dict or not submitted or any(type(key) is not str for key in submitted):
        raise ApprovalError("Resume requires a non-empty approval decision map")
    validated = {}
    for call_id, candidate in submitted.items():
        if call_id not in payloads or call_id in accepted:
            raise ApprovalError("Unknown or already-consumed approval ID")
        payload = payloads[call_id]
        decision = _json_object(candidate)
        if type(decision.get("approved")) is not bool:
            raise ApprovalError("Approval decision must contain a boolean approved field")
        token = payload.get("approval_token")
        if type(token) is not str or decision.get("approval_token") != token:
            raise ApprovalError("Approval token does not match the pending request")
        for key, value in decision.items():
            if key in payload and _canonical(value) != _canonical(payload[key]):
                raise ApprovalError("Approval decision cannot override request binding")
        validated[call_id] = decision
    return validated


def build_resume(
    payloads: dict[str, dict[str, Any]], accepted: dict[str, dict[str, Any]],
) -> ApprovalResume:
    if accepted:
        validate_decisions(payloads, {}, accepted)
    remaining = tuple(_json_object(payload) for key, payload in payloads.items() if key not in accepted)
    if remaining:
        return ApprovalResume(remaining, {})
    return ApprovalResume((), {
        key: ApprovalDecision(_json_object(payload), _json_object(accepted[key]))
        for key, payload in payloads.items()
    })


def check_current_request(payload: dict[str, Any], bound: ApprovalDecision) -> dict[str, Any]:
    current = _json_object(payload)
    original = _json_object(bound.payload)
    token = original.pop("approval_token", None)
    if _canonical(current) != _canonical(original) or not token or bound.decision.get("approval_token") != token:
        raise ApprovalError("Current approval payload differs from the approved request")
    if type(bound.decision.get("approved")) is not bool:
        raise ApprovalError("Invalid stored approval decision")
    # Preserve the authoritative payload; submitted fields may add metadata but
    # cannot replace it. Validate again if a custom host store returned a bad map.
    for key, value in bound.decision.items():
        if key in original and _canonical(value) != _canonical(original[key]):
            raise ApprovalError("Stored approval decision conflicts with the request")
    return {**original, **_json_object(bound.decision)}
