"""Trusted-host logical model dispatch correlation, admission and completion.

No billing engine or physical attempt inference. A trusted provider adapter may
explicitly report observed receipts while its logical dispatch scope is active.
IDs are invocation-local correlation coordinates, not authenticated identity,
business idempotency keys, or proof that a supplier billed (or did not bill).
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from inspect import isawaitable
from threading import Lock
from types import MappingProxyType
from typing import Any, Literal, Protocol
from uuid import uuid4

__all__ = [
    "ModelDispatchContext", "ModelDispatchDenied", "ModelDispatchHookError",
    "ModelDispatchHooks", "ModelDispatchOutcome", "ModelReceipt",
    "current_model_dispatch", "report_model_receipt",
]

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,255}\Z")
_USAGE_KEY = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}\Z")
_MAX_RECEIPTS = 128
_MAX_USAGE_FIELDS = 32
_MAX_COUNT = 2**63 - 1


class ModelDispatchDenied(RuntimeError):
    """The trusted host did not explicitly admit this logical dispatch."""


class ModelDispatchHookError(RuntimeError):
    """A required host hook failed; do not replay an uncertain dispatch."""


@dataclass(frozen=True, slots=True)
class ModelDispatchContext:
    run_id: str
    invocation_id: str
    parent_invocation_id: str | None
    depth: int
    dispatch_id: str


@dataclass(frozen=True, slots=True)
class ModelReceipt:
    """Adapter-reported physical attempt observation, not verified settlement.

    attempt_id is a host-generated correlation ID. A provider receipt ID and
    used quantities are optional; absent information is None (unknown).
    usage keys/counts must be finite, non-negative integers in the units the
    adapter/host agree on, never inferred from generated text.
    """

    attempt_id: str
    provider_receipt_id: str | None = None
    usage: Mapping[str, int] | None = None

    def __post_init__(self) -> None:
        for value in (self.attempt_id, self.provider_receipt_id):
            if value is not None and (type(value) is not str or not _ID.fullmatch(value)):
                raise ValueError("Invalid model attempt or receipt ID")
        if self.attempt_id is None:
            raise ValueError("Model receipt requires a host attempt ID")
        if self.usage is not None:
            if not isinstance(self.usage, Mapping):
                raise TypeError("Model receipt usage must be a mapping or None")
            if not 1 <= len(self.usage) <= _MAX_USAGE_FIELDS:
                raise ValueError("Model receipt usage must be bounded and nonempty; use None for unknown")
            usage = dict(self.usage)
            if not 1 <= len(usage) <= _MAX_USAGE_FIELDS:
                raise ValueError("Model receipt usage must be bounded and nonempty; use None for unknown")
            for key, value in usage.items():
                if (type(key) is not str or not _USAGE_KEY.fullmatch(key)
                        or type(value) is not int or not 0 <= value <= _MAX_COUNT):
                    raise ValueError("Invalid model receipt usage field or count")
            object.__setattr__(self, "usage", MappingProxyType(usage))


@dataclass(frozen=True, slots=True)
class ModelDispatchOutcome:
    context: ModelDispatchContext
    status: Literal["not_dispatched", "returned", "failed_unknown", "cancelled_unknown"]
    receipts: tuple[ModelReceipt, ...] | None
    not_dispatched_reason: Literal["denied", "admission_error", "cancelled"] | None = None


@dataclass(frozen=True, slots=True)
class ModelDispatchHooks:
    """Run-local trusted host policy. Unlike telemetry, failures stop the run."""

    authorize: Callable[[ModelDispatchContext], bool | Awaitable[bool]] | None = None
    terminal: Callable[[ModelDispatchOutcome], None | Awaitable[None]] | None = None

    def __post_init__(self) -> None:
        for hook in (self.authorize, self.terminal):
            if hook is not None and not callable(hook):
                raise TypeError("Model dispatch hooks must be callable")


class _ModelBudgetExhausted(RuntimeError):
    """Local shared logical budget rejected admission before any host hook."""


class _ModelCallBudget(Protocol):
    """Synchronous, invocation-local logical reservation, not billing."""

    def reserve_model(self, *, auxiliary: bool) -> None: ...
    def start_model(self) -> None: ...
    def release_model(self) -> None: ...


@dataclass(frozen=True, slots=True)
class _Invocation:
    run_id: str
    invocation_id: str
    parent_invocation_id: str | None
    depth: int
    hooks: ModelDispatchHooks | None
    model_budget: _ModelCallBudget | None = None

    @classmethod
    def root(cls, hooks: ModelDispatchHooks | None) -> _Invocation:
        key = uuid4().hex
        return cls(key, key, None, 0, hooks)


class _ReceiptScope:
    def __init__(self, context: ModelDispatchContext) -> None:
        self.context = context
        self._receipts: dict[str, ModelReceipt] = {}
        self._lock = Lock()
        self._active = True
        self._conflicted = False

    def current(self) -> ModelDispatchContext | None:
        with self._lock:
            return self.context if self._active else None

    def report(self, context: ModelDispatchContext, receipt: ModelReceipt) -> None:
        with self._lock:
            if not self._active or context is not self.context:
                raise ValueError("Model receipt does not match the active dispatch")
            if type(receipt) is not ModelReceipt:
                raise TypeError("Expected explicit ModelReceipt")
            previous = self._receipts.get(receipt.attempt_id)
            if previous is not None:
                if previous != receipt:
                    self._conflicted = True
                    raise ValueError("Conflicting reports for one model attempt")
                return
            if len(self._receipts) >= _MAX_RECEIPTS:
                self._conflicted = True
                raise ValueError("Model receipt report limit reached")
            self._receipts[receipt.attempt_id] = receipt

    def close(self) -> tuple[tuple[ModelReceipt, ...] | None, bool]:
        with self._lock:
            self._active = False
            return tuple(self._receipts.values()) or None, self._conflicted


_invocation: ContextVar[_Invocation | None] = ContextVar("qz_model_invocation", default=None)
_scope: ContextVar[_ReceiptScope | None] = ContextVar("qz_model_dispatch", default=None)
_semantic_callback: ContextVar[bool] = ContextVar("qz_semantic_callback", default=False)


def current_model_dispatch() -> ModelDispatchContext | None:
    """Return coordinates only inside the current trusted model adapter call."""
    scope = _scope.get()
    return scope.current() if scope is not None else None


def _reject_semantic_nesting() -> None:
    """An auxiliary callback must not launch another SDK invocation/budget."""
    active = current_model_dispatch()
    if _semantic_callback.get() or (active is not None and active.dispatch_id.startswith("semantic:")):
        raise RuntimeError("Nested SDK invocation inside semantic model dispatch is not allowed")


def report_model_receipt(context: ModelDispatchContext, receipt: ModelReceipt) -> None:
    """Record an explicit adapter observation; same identical attempt is idempotent.

    Must use the exact context returned by current_model_dispatch in the active
    scope. A copied, foreign, closed or otherwise stale context is rejected.
    """
    scope = _scope.get()
    if scope is None:
        raise ValueError("No active model dispatch")
    scope.report(context, receipt)


@contextmanager
def _mask_dispatch():
    """Do not expose receipt capability through observers, host hooks or tools."""
    token = _scope.set(None)
    try:
        yield
    finally:
        _scope.reset(token)


@contextmanager
def _bind_invocation(invocation: _Invocation):
    token = _invocation.set(invocation)
    try:
        with _mask_dispatch():
            yield
    finally:
        _invocation.reset(token)


def _validate_dispatch_hooks(hooks: ModelDispatchHooks | None) -> None:
    if hooks is not None and type(hooks) is not ModelDispatchHooks:
        raise TypeError("Expected ModelDispatchHooks")


async def _finish(hooks: ModelDispatchHooks | None, outcome: ModelDispatchOutcome) -> None:
    if hooks is None or hooks.terminal is None:
        return
    try:
        result = hooks.terminal(outcome)
        if isawaitable(result):
            result = await result
        if result is not None:
            raise TypeError("Model dispatch terminal hook must return None")
    except Exception:  # noqa: BLE001 - trusted terminal hook is deliberately fail-closed
        # Termination failure cannot turn a completed call into a retryable one.
        raise ModelDispatchHookError("Model dispatch terminal hook failed; reconcile before retry") from None


async def _invoke_model(
    dispatch_id: str, invoke: Callable[[], Awaitable[Any]], check_abort: Callable[[], None],
) -> Any:
    _reject_semantic_nesting()
    invocation = _invocation.get() or _Invocation.root(None)
    hooks = invocation.hooks
    context = ModelDispatchContext(invocation.run_id, invocation.invocation_id,
                                   invocation.parent_invocation_id, invocation.depth, dispatch_id)
    with _mask_dispatch():
        entered = False
        reason = None
        receipts = None
        budget = invocation.model_budget
        reserved = False

        def release_reservation() -> None:
            nonlocal reserved
            if reserved:
                budget.release_model()
                reserved = False

        # Reserve before invoking any external admission hook. Concurrent
        # branches cannot both lease the final SDK slot. A local rejection
        # has no host authorization/terminal receipt to reconcile.
        if budget is not None:
            check_abort()
            budget.reserve_model(auxiliary=dispatch_id.startswith("semantic:"))
            reserved = True
        try:
            if budget is None:
                check_abort()
            if hooks is not None and hooks.authorize is not None:
                try:
                    allowed = hooks.authorize(context)
                    if isawaitable(allowed):
                        allowed = await allowed
                except Exception:  # noqa: BLE001 - trusted admission hook is deliberately fail-closed
                    reason = "admission_error"
                    raise ModelDispatchHookError("Model dispatch admission hook failed") from None
                if allowed is not True:
                    reason = "denied"
                    raise ModelDispatchDenied("Model dispatch not authorized")
            check_abort()
            scope = _ReceiptScope(context)
            token = _scope.set(scope)
            try:
                # Consume exactly one shared slot immediately before adapter
                # entry, whether main or auxiliary. Denied/cancelled-before-entry
                # reservations do not count as invoked logical calls.
                if reserved:
                    budget.start_model()
                    reserved = False
                # From this point, arbitrary adapter code may issue a physical
                # request or multiple requests. Failure is conservatively unknown.
                entered = True
                semantic_token = _semantic_callback.set(True) if dispatch_id.startswith("semantic:") else None
                try:
                    result = await invoke()
                finally:
                    # Detached asyncio tasks inherit the marker, so they
                    # cannot launch fresh SDK roots after this receipt closes.
                    if semantic_token is not None:
                        _semantic_callback.reset(semantic_token)
            finally:
                receipts, conflicted = scope.close()
                _scope.reset(token)
            if conflicted:
                raise ModelDispatchHookError("Conflicting or excessive model receipt reports; reconcile before retry")
        except asyncio.CancelledError:
            release_reservation()
            await _finish(hooks, ModelDispatchOutcome(context,
                          "cancelled_unknown" if entered else "not_dispatched",
                          receipts, None if entered else "cancelled"))
            raise
        except Exception:
            release_reservation()
            await _finish(hooks, ModelDispatchOutcome(context,
                          "failed_unknown" if entered else "not_dispatched",
                          receipts, None if entered else (reason or "admission_error")))
            raise
        else:
            # A terminal callback is never retried, including if it fails or
            # is cancelled after receiving the completed adapter observation.
            await _finish(hooks, ModelDispatchOutcome(context, "returned", receipts))
            check_abort()
            return result
        finally:
            release_reservation()
