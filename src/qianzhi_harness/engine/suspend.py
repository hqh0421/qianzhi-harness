"""Host approval suspension and exact-request resume.

The SDK binds each accepted decision to the stored approval token and
semantic request. Hosts authenticate approvers and revalidate authorization.
Ordinary tools remain responsible for side-effect idempotency; durable_tool
adds a separate persistent receipt boundary. Approval must precede effects.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

from qianzhi_harness.engine.approvals import ApprovalDecision, ApprovalError, check_current_request

__all__ = ["SuspendApproval", "execution_identity", "request_approval", "reset_execution_context"]


class SuspendApproval(Exception):  # noqa: N818 —— 语义是「控制流信号」而非程序错误
    """Control-flow signal before side effects.

    The host supplies a semantic request bound to identity, revision, and
    normalized action. The SDK supplies the per-request approval token when
    storing the suspension. A model call ID is only a correlation ID.
    """


    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__(payload.get("call_id") or "")
        self.payload = dict(payload)

    @property
    def id(self) -> str:
        return str(self.payload.get("call_id") or "")

    @property
    def value(self) -> dict[str, Any]:
        return self.payload


class _ExecutionContext:
    """单次运行的工具执行上下文：重放决策表 + 当前坐标。"""

    __slots__ = ("call_id", "decisions", "step")

    def __init__(self, *, decisions: dict[str, ApprovalDecision], call_id: str = "", step: int = 0):
        self.decisions = decisions
        self.call_id = call_id
        self.step = step


_execution_context: ContextVar[_ExecutionContext | None] = ContextVar("agent_execution_context", default=None)


def set_execution_context(*, decisions: dict[str, ApprovalDecision], call_id: str, step: int) -> Any:
    """进入一个工具调用前由循环调用；返回 token 供退出时复位。"""
    return _execution_context.set(
        _ExecutionContext(decisions=decisions, call_id=call_id, step=step)
    )


def reset_execution_context(token) -> None:
    _execution_context.reset(token)


def request_approval(payload: dict[str, Any]) -> dict[str, Any]:
    """Suspend before effects; replay only the exact bound request."""
    context = _execution_context.get()
    if context is None or not context.call_id:
        raise ApprovalError("Approval requires an active tool call context")
    if type(payload) is not dict:
        raise ApprovalError("Approval request must be a dictionary")
    call_id = payload.get("call_id", context.call_id)
    if call_id != context.call_id:
        raise ApprovalError("Approval request cannot select another tool call")
    current = {**payload, "call_id": context.call_id}
    if call_id in context.decisions:
        bound = context.decisions[call_id]
        if type(bound) is not ApprovalDecision:
            raise ApprovalError("Unbound approval decision")
        return check_current_request(current, bound)
    raise SuspendApproval(current)


def execution_identity() -> tuple[str, str] | None:
    """Return loop correlation coordinates; not an authenticated operation ID."""
    context = _execution_context.get()
    if context is None or not context.call_id:
        return None
    return str(context.step), context.call_id
