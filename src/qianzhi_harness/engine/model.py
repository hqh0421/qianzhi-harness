"""模型层协议（Phase 1b 自研）。

内核接受的最小模型接口：``bind_tools(tools)`` 返回一个绑定了工具的克隆，
``ainvoke(messages)`` 吃自有消息列表、返回一条自有 ``AIMessage``。不再经过任何
上游 ``BaseChatModel``——报文字节由 ``engine/wire.py`` 决定，provider 调用由
``framework/model_adapter.py`` 直接落到千智 provider 层。

``bind_tools`` 之所以在协议里而不在模型实现里：工具绑定会改变后续请求的字节
（工具 schema 进请求体），绑定行为属于模型契约的一部分，循环只负责「把当轮
工具集告诉模型」。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

from qianzhi_harness.engine.messages import AIMessage, BaseMessage

__all__ = ["ChatModelBase"]


class ChatModelBase(ABC):
    """内核的最小模型契约：绑工具 + 异步调用。"""

    @abstractmethod
    def bind_tools(self, tools: Sequence[Any]) -> "ChatModelBase":
        """返回绑定了当轮工具集的模型实例。实现应保持不可变语义（克隆）。"""

    @abstractmethod
    async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
        """调用模型，返回一条完整的自有 ``AIMessage``（含 usage 元数据）。"""

    def astream(self, messages: list[BaseMessage]):
        """可选流式协议：逐片段经 stream sink 透传，返回聚合 ``AIMessage``。

        默认同步返回 ``None`` 表示不支持原生流式。支持流式的适配器须聚合
        完整的 ``AIMessage``（包括完整工具参数），在明确的协议终止后才返回。
        不应在流中途执行工具或自动重放未知结果。
        """
        return None
