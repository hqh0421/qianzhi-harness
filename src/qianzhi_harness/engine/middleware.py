"""执行循环内的中间件协议（自有）。

与 ``hooks.py`` 的分工
----------------------
``HarnessHook`` 看的是**即将发出的报文**，只能提交「丢弃 / 换 content / 插入」三种
补丁，纯函数、无状态——它回答「这一段字节要不要改」。

中间件看的是**循环本身**：可以窄化这一轮可见的工具、往 system 消息追加契约、
在模型返回后校验、并且**可以返回新的状态**。它回答「这一轮怎么跑」。

两者都保留，因为它们的失败模式不同：钩子出错只会让某几轮报文变长变短；中间件出错
会让循环做出错误决策（计划契约漏检、工具越权可见）。混成一个协议会逼着每层都拿到
不该有的权限。

为什么 ``messages`` 与 ``system_message`` 分开
---------------------------------------------
上游 ``ModelRequest`` 就是这么分的：``messages`` **不含** system，system 单独放在
``system_message`` 里，发送时才拼在最前。这个划分不是风格问题——钩子的补丁按
``messages`` 的下标寻址，如果这里把 system 混进列表，历史里多一条 system 就会让
所有下标右移一位，压缩层会把工具结果配到别人的 ``tool_call_id`` 上。所以这里
照抄同一份划分，并在 ``loop`` 里用断言钉住。

与上游的关系
------------
本模块零上游依赖。上游的 ``ModelRequest`` / ``Command`` / ``ToolRuntime`` /
``TodoListMiddleware`` 到这一层为止：``LoopRequest`` 提供 ``override`` 同名方法，
``after_model`` 的返回值是普通 dict，工具通过 ``ToolScope`` 拿调用 ID 与状态。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

__all__ = [
    "LoopRequest",
    "Middleware",
    "ModelOutcome",
    "StateUpdate",
    "ToolScope",
    "build_model_chain",
    "collect_after_model",
    "collect_tools",
]


@dataclass(frozen=True)
class LoopRequest:
    """一次模型调用的循环视图。

    ``messages`` 不含 system 消息；``system_message`` 单独携带。见模块文档。
    """

    messages: tuple[Any, ...] = ()
    tools: tuple[Any, ...] = ()
    system_message: Any | None = None
    state: Mapping[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.messages)

    @property
    def system_prompt(self) -> str | None:
        if self.system_message is None:
            return None
        content = getattr(self.system_message, "content", None)
        return content if isinstance(content, str) else None

    def override(
        self,
        *,
        messages: Sequence[Any] | None = None,
        tools: Sequence[Any] | None = None,
        system_message: Any = ...,
        state: Mapping[str, Any] | None = None,
    ) -> LoopRequest:
        """返回替换后的新请求，原请求不变。``system_message=None`` 表示「置空」。"""
        return replace(
            self,
            messages=tuple(self.messages if messages is None else messages),
            tools=tuple(self.tools if tools is None else tools),
            system_message=self.system_message if system_message is ... else system_message,
            state=self.state if state is None else state,
        )


@dataclass(frozen=True)
class ModelOutcome:
    """模型这一步的产出：一条消息，外加要写回状态的通道。

    ``state`` 存在的唯一理由是预算计数（``qianzhi_model_calls``）必须在模型调用
    **成功返回后**立刻回写。若等到整步结束再写，中途崩溃就会丢掉一次计费记录。
    """

    message: Any
    state: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StateUpdate:
    """工具可以返回它来改写循环状态，而不只是一个字符串结果。

    计划契约用它：``write_todos`` 既要写 ``todos`` 通道，又要把「计划已更新」
    作为工具结果回给模型。两者必须同时生效，否则模型看到的计划与状态里的计划
    会不一致。
    """

    messages: tuple[Any, ...] = ()
    state: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolScope:
    """工具执行时的循环坐标：调用 ID 与当轮状态。

    ``tool_call_id`` 来自模型返回的 ``tool_calls``，不是工具入参。
    它仅作消息相关性标识，不是可信身份或业务幂等键。
    """

    tool_call_id: str
    state: Mapping[str, Any] = field(default_factory=dict)


class Middleware:

    def finish_gate(self, state: Mapping[str, Any]) -> dict[str, Any] | None:
        """收尾否决门（19/FR-1）：模型收尾时给中间件一次「否决并修正」的机会。

        返回状态更新即否决本次收尾（通常是修正提示），循环合并后回到 agent 步
        继续；返回 None 正常收尾。内核不知道业务语义——次数裁决与 fail-closed
        由实现方经 state 计数自管（步保险丝仍是最后兜底）。
        """
        return None

    """中间件基类：默认全部透传，子类只覆写需要的方法。

    用基类而非 Protocol，是为了让「只实现一个钩子」的中间件不必写四个空方法。
    """

    #: 人读名字，用于日志与装配去重。默认取类名。
    name: str = ""
    #: Harness 装配层，见 ``harness.stack.LAYER_ORDER``。
    harness_layer: str = ""
    #: 本中间件带来的工具（例如计划契约的 ``write_todos``）。
    tools: Sequence[Any] = ()

    async def awrap_model_call(
        self,
        request: LoopRequest,
        handler: Callable[[LoopRequest], Awaitable[Any]],
    ) -> Any:
        return await handler(request)

    def after_model(self, state: Mapping[str, Any], runtime: Any = None) -> Mapping[str, Any] | None:
        return None

    async def aafter_model(self, state: Mapping[str, Any], runtime: Any = None) -> Mapping[str, Any] | None:
        return self.after_model(state, runtime)

    def __repr__(self) -> str:
        return f"{type(self).__name__}"


def build_model_chain(
    middleware: Sequence[Middleware],
    terminal: Callable[[LoopRequest], Awaitable[Any]],
    *,
    restrict_tools: bool = False,
) -> Callable[[LoopRequest], Awaitable[Any]]:
    """把中间件按「列表首 = 最外层」组合成一个模型调用链。

    这个顺序与装配栈一致：``middleware[0]`` 先看到请求、最后看到响应。预算边界
    之类必须紧贴模型的能力放在列表末尾，才不会被前面的层「绕过」。
    """
    handler = terminal
    for item in reversed(tuple(middleware)):
        handler = _bind(item, handler, restrict_tools=restrict_tools)
    return handler


def _bind(
    item: Middleware,
    inner: Callable[[LoopRequest], Awaitable[Any]],
    *,
    restrict_tools: bool = False,
) -> Callable[[LoopRequest], Awaitable[Any]]:
    async def call(request: LoopRequest) -> Any:
        if not restrict_tools:
            return await item.awrap_model_call(request, inner)

        async def narrowed(next_request: LoopRequest) -> Any:
            allowed = {id(tool) for tool in request.tools}
            supplied = [id(tool) for tool in next_request.tools]
            if len(supplied) != len(set(supplied)) or not set(supplied) <= allowed:
                raise ValueError("Strict tool scope cannot expand or duplicate within middleware")
            return await inner(next_request)

        return await item.awrap_model_call(request, narrowed)

    return call


def collect_finish_gates(
    middleware: Sequence[Middleware],
    state: Mapping[str, Any],
) -> dict[str, Any] | None:
    """依次询问收尾否决门，返回第一个非空更新（无人否决返回 None）。"""
    for item in tuple(middleware):
        gate = getattr(item, "finish_gate", None)
        if gate is None:
            continue
        update = gate(state)
        if update:
            return update
    return None


async def collect_after_model(
    middleware: Sequence[Middleware],
    state: Mapping[str, Any],
    runtime: Any = None,
) -> dict[str, Any]:
    """依次执行 ``after_model``，合并成一份状态更新。

    按**逆序**执行：与模型调用链一致，最后装配的层最先收到「模型已返回」的事件。
    ``messages`` 这类列表通道按出现顺序拼接，其余通道后写覆盖。
    """
    merged: dict[str, Any] = {}
    for item in reversed(tuple(middleware)):
        update = await item.aafter_model(state, runtime)
        if not update:
            continue
        for key, value in update.items():
            if key == "messages" and key in merged:
                merged[key] = [*merged[key], *value]
            else:
                merged[key] = value
    return merged


def collect_tools(middleware: Sequence[Middleware]) -> tuple[Any, ...]:
    """装配层用：收集中间件自带工具，重名直接报错而不是后者覆盖前者。"""
    collected: list[Any] = []
    seen: set[str] = set()
    for item in middleware:
        for tool in getattr(item, "tools", ()) or ():
            name = getattr(tool, "name", "")
            if not name:
                raise ValueError(f"{type(item).__name__} exposes a tool without a name")
            if name in seen:
                raise ValueError(f"Duplicate middleware tool: {name}")
            seen.add(name)
            collected.append(tool)
    return tuple(collected)
