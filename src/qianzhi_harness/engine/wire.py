"""Provider 线上报文格式：自己实现，不走上游转换器。

为什么必须自己拥有这份代码
--------------------------
这段逻辑决定请求体的**字节**。前缀缓存按 (tools, system, messages) 的连续字节
匹配，所以任何一个字段的增删、键序的调整、分隔符的变化，都会让存量会话的缓存
整体失效——成本是每个会话首轮全量计费。把这件事交给上游意味着一次 patch 升级
就可能静默换掉格式。

规则来自实测（不是照抄文档），逐条都有金标准测试钉住
（``tests/test_agent_wire_golden.py``）：

消息
  * 角色映射：``human → user``、``ai → assistant``、``system → system``、
    ``tool → tool``、``function → function``；
  * 键序固定为 ``role → name → tool_calls → tool_call_id → content``；
  * ``name`` 只在有值时出现；
  * 纯文本块列表会被拼成一个字符串，块间用 ``\\n`` 连接；只要有一个非文本块，
    就整体保留为块列表；
  * ``usage_metadata``、``ToolMessage.status``、``message.id`` 属于内核记账
    信息，**不得**进入报文。

工具
  * ``parameters`` 用 Pydantic schema，但 ``$defs`` 要内联展开（provider 不认
    ``$ref``）、``title`` 要剥掉；
  * 顶层 ``description`` 属于工具描述，不进 ``parameters``；
  * 键序 ``type → function{name, description, parameters}``。

两处与上游的关系要说清，免得后来人误判：

* **刻意不同**：上游剥 ``title`` 不彻底——属性直接 ``$ref`` 到嵌套模型时会剥，
  但 ``Optional[Nested]`` 展开成 ``anyOf`` 之后再内联的分支会把 ``title`` 留下来。
  这是上游实现路径的副产品，不是设计。这里统一剥干净，因为它才是稳定的：照抄
  不一致，将来有人"顺手修一下"就会静默换掉字节。代价是若真有可选嵌套模型的
  工具，首次发版会多一次全量重算；实测当前 7 个使用 schema 覆盖的工具与全部
  内置工具入参都**没有**这个形状，所以今天是零成本。
* **尚未修**：上游 ``ToolMessage`` 在**构造时**就把 dict 形式的 content 转成了
  Python repr 字符串（``"{'ok': True}"``，既不是 JSON 也不合法），所以那种值
  到不了这一层。这属于消息类型的毛病，等 Phase 3 自研消息类时一并解决；在
  ``wire`` 里做兼容转换既看不到、也没意义。``_content`` 的兜底分支只防意外类型。
"""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

from qianzhi_harness.dispatch import _mask_dispatch

__all__ = ["message_to_openai", "messages_to_openai", "tool_to_openai"]

#: langchain 消息类型 → provider 角色。``AIMessageChunk`` 不会进城，但补上映射
#: 是为了误用时给出正确的角色而不是一个 KeyError。
_ROLE_BY_TYPE = {
    "human": "user",
    "ai": "assistant",
    "system": "system",
    "tool": "tool",
    "function": "function",
    "AIMessageChunk": "assistant",
}

_STRIP_KEYS = ("title",)


@_mask_dispatch()
def messages_to_openai(messages) -> list[dict]:
    """把一次请求的会话消息序列化成 provider 的 ``messages`` 数组。"""
    return [message_to_openai(message) for message in messages]


@_mask_dispatch()
def message_to_openai(message) -> dict:
    """单条消息 → provider 报文。接受 OpenAI 形状的 dict 与内核消息对象两种输入。"""
    if isinstance(message, dict):
        role = str(message.get("role") or "")
        name = message.get("name")
        tool_calls = message.get("tool_calls")
        tool_call_id = message.get("tool_call_id")
        content = message.get("content", "")
    else:
        message_type = getattr(message, "type", "")
        role = _ROLE_BY_TYPE.get(message_type) or getattr(message, "role", "") or ""
        name = getattr(message, "name", None)
        tool_calls = getattr(message, "tool_calls", None)
        tool_call_id = getattr(message, "tool_call_id", None)
        content = getattr(message, "content", "")
    if not role:
        raise ValueError(f"Message has no resolvable role: {type(message).__name__}")
    # 键序即报文顺序，别改成 dict comprehension 或后续 reorder。
    wire = {"role": role}
    if name:
        wire["name"] = name
    if tool_calls:
        wire["tool_calls"] = [_tool_call(call) for call in tool_calls]
    if tool_call_id:
        wire["tool_call_id"] = tool_call_id
    wire["content"] = _content(content)
    return wire


def _tool_call(call) -> dict:
    # arguments 必须是字符串：对象形态会随 SDK 的紧凑/带空格序列化产生不同字节，
    # 同一段历史在两次运行间就匹配不上缓存前缀。ensure_ascii=False 保住中文原样。
    arguments = call.get("args")
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments if arguments is not None else {}, ensure_ascii=False)
    return {
        "type": "function",
        "id": call.get("id"),
        "function": {"name": call.get("name"), "arguments": arguments},
    }


def _content(value) -> Any:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        blocks = [deepcopy(block) if isinstance(block, dict) else block for block in value]
        if blocks and all(isinstance(block, dict) and block.get("type") == "text" for block in blocks):
            return "\n".join(str(block.get("text") or "") for block in blocks)
        return blocks
    return json.dumps(value, ensure_ascii=False)


@_mask_dispatch()
def tool_to_openai(tool) -> dict:
    """工具 → provider 的 ``tools[]`` 定义。

    两种输入：宿主工具对象（走 Pydantic schema，需展开 ``$ref``、剥 ``title``），
    以及已经是 OpenAI 形状的 dict（**原样透传 parameters**，不做任何规范化——
    上游对 dict 就是这么处理的，擅自规整会换掉字节）。
    """
    if isinstance(tool, dict):
        return _dict_to_openai(tool)
    function = {"name": tool.name}
    description = getattr(tool, "description", "") or ""
    if description:
        function["description"] = description
    function["parameters"] = _parameters(tool)
    return {"type": "function", "function": function}


def _dict_to_openai(tool: dict) -> dict:
    source = tool.get("function") if _is_wrapped(tool) else tool
    function = {"name": source.get("name")}
    if source.get("description"):
        function["description"] = source["description"]
    if "parameters" in source:
        function["parameters"] = deepcopy(source["parameters"])
    if "strict" in source:
        function["strict"] = source["strict"]
    return {"type": "function", "function": function}


def _is_wrapped(tool: dict) -> bool:
    return tool.get("type") == "function" and isinstance(tool.get("function"), dict)


def _parameters(tool) -> dict:
    override = getattr(tool, "model_schema_override", None)
    if override is not None:
        # 工具显式声明的 schema 优先：它可能刻意收窄或改造 Pydantic 的输出。
        return deepcopy(override)
    # HostTool owns the runtime contract: its generated provider schema closes
    # named object fields to match validation, including zero-argument tools.
    # Retain compatibility for older duck-typed host adapters.
    schema = getattr(tool, "tool_call_schema", None)
    if not isinstance(schema, dict):
        args_schema = getattr(tool, "args_schema", None)
        schema = args_schema.model_json_schema() if args_schema is not None else {
            "type": "object", "properties": {}, "additionalProperties": False,
        }
    inlined = _inline(schema, schema.get("$defs") or {}, seen=frozenset())
    for key in ("$defs", "title", "description"):
        inlined.pop(key, None)
    return inlined


def _inline(node, defs: dict, *, seen: frozenset):
    """展平 ``$ref`` 并剥掉 ``title``；保留其余键的原始顺序。"""
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str):
            name = ref.rsplit("/", 1)[-1]
            if name in defs and name not in seen:
                target = _inline(defs[name], defs, seen=seen | {name})
                rest = {key: value for key, value in node.items() if key != "$ref"}
                # 兄弟键（description 等）排在展开后的目标之后，与上游一致。
                return {**target, **_inline(rest, defs, seen=seen)}
        result = {}
        for key, value in node.items():
            if key in _STRIP_KEYS:
                continue
            if key == "properties" and isinstance(value, dict):
                # properties 的键是参数名，只有参数的 schema 才需要剥掉 title。
                result[key] = {name: _inline(prop, defs, seen=seen) for name, prop in value.items()}
            else:
                result[key] = _inline(value, defs, seen=seen)
        return result
    if isinstance(node, list):
        return [_inline(item, defs, seen=seen) for item in node]
    return node
