"""Optional all-or-none *pre-dispatch* tool validation for trusted host loops.

This is not a transaction or dynamic authorization system. Host validators must
be pure; permission, approval, timeouts, external effects and reconciliation
remain the handler/host's responsibility. Only HostTool's exact validation
contract is supported; a self-validating opaque handler is not preflightable.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from qianzhi_harness.engine.messages import ToolMessage
from qianzhi_harness.engine.middleware import ToolScope
from qianzhi_harness.engine.tools import HostTool, _json_value, _RESERVED

BINDING_KEY = "__qianzhi_strict_tool_batch__"


def _fingerprint(calls: list[dict[str, Any]], allowed: list[str]) -> str:
    try:
        if type(calls) is not list or not _json_value(calls):
            raise ValueError()
        return hashlib.sha256(json.dumps({"calls": calls, "allowed": allowed}, sort_keys=True, separators=(",", ":"),
                                         ensure_ascii=True, allow_nan=False).encode()).hexdigest()
    except (ValueError, TypeError, RecursionError):
        raise ValueError("Strict tool batch requires finite JSON calls") from None


def capture_binding(tools: tuple[Any, ...], calls: list[dict[str, Any]]) -> dict[str, Any]:
    allowed = [t.name for t in tools]
    return {"version": 1, "allowed": allowed, "calls": _fingerprint(calls, allowed)}


def inspect_batch(calls: list[dict[str, Any]], binding: Any,
                  registry: dict[str, Any]) -> list[tuple[HostTool, dict[str, Any]]]:
    """Reject all known structural/scope/config defects before any validation or dispatch."""
    if (type(binding) is not dict or set(binding) != {"version", "allowed", "calls"}
            or type(binding["version"]) is not int or binding["version"] != 1
            or type(binding["allowed"]) is not list
            or any(type(name) is not str or not name for name in binding["allowed"])
            or len(set(binding["allowed"])) != len(binding["allowed"])
            or binding["calls"] != _fingerprint(calls, binding["allowed"])):
        raise ValueError("Strict tool batch requires its original model binding")
    allowed = set(binding["allowed"])
    result = []
    ids = set()
    for call in calls:
        if type(call) is not dict:
            raise ValueError("Strict tool batch requires call objects")
        call_id, name, args = call.get("id"), call.get("name"), call.get("args")
        if type(call_id) is not str or not call_id.strip() or call_id in ids:
            raise ValueError("Strict tool batch requires unique non-empty call IDs")
        ids.add(call_id)
        if type(name) is not str or name not in allowed or name not in registry:
            raise ValueError("Strict tool batch requested an unexposed or unregistered tool")
        if type(args) is not dict or _RESERVED in args:
            raise ValueError("Strict tool batch requires valid JSON object arguments")
        tool = registry[name]
        if (type(tool) is not HostTool or not callable(tool.coroutine)
                or (not tool.auto_validate and tool.argument_validator is None)):
            raise ValueError("Strict tool batch requires a preflightable HostTool")
        result.append((tool, call))
    return result


@dataclass(frozen=True)
class PreparedToolCall:
    tool: HostTool
    call_id: str
    arguments: dict[str, Any]


def prepare_batch(calls: list[dict[str, Any]], binding: Any, registry: dict[str, Any],
                  state: dict[str, Any]) -> list[PreparedToolCall]:
    # One structural pass across the whole batch precedes validation. Reuse the
    # normalized arguments: never rerun validators or authorize in this phase.
    prepared = []
    for tool, call in inspect_batch(calls, binding, registry):
        value = tool._prepare_arguments(call["args"], scope=ToolScope(tool_call_id=call["id"], state=state))
        if isinstance(value, ToolMessage) or not isinstance(value, dict):
            raise ValueError("Strict tool batch failed argument validation")
        prepared.append(PreparedToolCall(tool, call["id"], value))
    return prepared
