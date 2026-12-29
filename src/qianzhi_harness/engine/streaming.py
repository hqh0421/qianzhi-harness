"""token 级流式通道（19/FR-6）：内核 → UI 的文本增量透传。

设计约束（对齐主流 harness 的 token streaming，协议面最小）：
* sink 是 contextvar——模型层拿不到 context/事件存储，由运行入口（GraphRuntime）
  在进入循环前设置、finally 清理；
* 正文（content）与模型思考（reasoning_content）是**两个并行通道**：正文 sink
  进回复正文，reasoning sink 进思考区——合并会让思考原话流进答案（历史缺陷）；
* sink 回调允许同步或协程；模型侧逐片段调用，异常不吞（与 ainvoke 同语义）。
"""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Awaitable, Callable

from qianzhi_harness.dispatch import _mask_dispatch
from qianzhi_harness.events import EventType, emit_model_delta

DeltaSink = Callable[[str], None | Awaitable[None]]

_sink_var: contextvars.ContextVar[DeltaSink | None] = contextvars.ContextVar("qianzhi_stream_sink", default=None)
_reasoning_sink_var: contextvars.ContextVar[DeltaSink | None] = contextvars.ContextVar(
    "qianzhi_reasoning_sink", default=None
)


def set_stream_sink(sink: DeltaSink | None) -> object | None:
    """设置当前上下文的流式 sink，返回 token 供 reset。"""
    return _sink_var.set(sink)


def reset_stream_sink(token: object) -> None:
    _sink_var.reset(token)  # type: ignore[arg-type]


def current_stream_sink() -> DeltaSink | None:
    return _sink_var.get()


def set_reasoning_sink(sink: DeltaSink | None) -> object | None:
    """设置当前上下文的思考流 sink（reasoning_content 通道），返回 token 供 reset。"""
    return _reasoning_sink_var.set(sink)


def reset_reasoning_sink(token: object) -> None:
    _reasoning_sink_var.reset(token)  # type: ignore[arg-type]


def current_reasoning_sink() -> DeltaSink | None:
    return _reasoning_sink_var.get()


async def emit_delta(text: str) -> None:
    """向当前正文 sink 推一个文本片段；无 sink 时零开销直返。"""
    await emit_model_delta(EventType.MODEL_DELTA, text)
    sink = current_stream_sink()
    if sink is None or not text:
        return
    with _mask_dispatch():
        result = sink(text)
        if hasattr(result, "__await__"):
            await result


async def emit_reasoning_delta(text: str) -> None:
    """向当前思考 sink 推一个推理片段；无 sink 时零开销直返。"""
    await emit_model_delta(EventType.MODEL_REASONING_DELTA, text)
    sink = current_reasoning_sink()
    if sink is None or not text:
        return
    with _mask_dispatch():
        result = sink(text)
        if hasattr(result, "__await__"):
            await result


_abort_check_var: contextvars.ContextVar[Callable[[], None] | None] = contextvars.ContextVar(
    "qianzhi_stream_abort_check", default=None
)


def set_stream_abort_check(check: Callable[[], None] | None):
    return _abort_check_var.set(check)


def reset_stream_abort_check(token) -> None:
    _abort_check_var.reset(token)


def check_stream_abort() -> None:
    """Check the active execution's cooperative signal and task cancellation."""
    check = _abort_check_var.get()
    if check is not None:
        # A cooperative host callback is not the provider adapter. Never
        # inherit its active receipt-reporting scope, even during a retry.
        with _mask_dispatch():
            check()
    try:
        task = asyncio.current_task()
    except RuntimeError:  # May be used by a host outside an event loop.
        task = None
    if task is not None and task.cancelling():
        raise asyncio.CancelledError()
