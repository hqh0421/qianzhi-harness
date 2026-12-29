"""Cross-module contracts from the integrated public SDK surface."""

from pathlib import Path
import sys

import pytest
from pydantic import BaseModel

from qianzhi_harness import (
    AIMessage, Agent, AgentConfig, ChatModelBase, HostTool, MCPConnector,
    MCPServerConfig, ToolRegistry, function_tool,
)
from qianzhi_harness.engine import to_openai_tool


class Nested(BaseModel):
    count: int


class Args(BaseModel):
    nested: Nested


def test_provider_schema_matches_default_host_tool_contract():
    tool = HostTool("nested", args_schema=Args)
    schema = to_openai_tool(tool)["function"]["parameters"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["nested"]["additionalProperties"] is False
    assert to_openai_tool(HostTool("noop"))["function"]["parameters"] == {
        "type": "object", "properties": {}, "additionalProperties": False,
    }
    override = {"type": "object", "properties": {"value": {"type": "string"}}}
    assert to_openai_tool(HostTool("external", model_schema_override=override, auto_validate=False))["function"]["parameters"] == override


class OneArg(BaseModel):
    value: int


@pytest.mark.asyncio
async def test_registry_function_under_agent_composition_normalizes_arguments():
    seen = []
    def calculator(value):
        seen.append(type(value).__name__)
        return value + 1
    tool = function_tool(calculator, name="calc", args_schema=OneArg)
    registry = ToolRegistry([tool])
    a = Agent(AgentConfig(
        "external", lambda: Scripted("calc", {"value": "2"}, expected="3"), tools=tuple(registry),
    ))
    result = await a.run("local calculation")
    assert result.output == "complete"
    assert seen == ["int"]


class Scripted(ChatModelBase):
    def __init__(self, name, arguments, expected, state=None):
        self.name, self.arguments, self.expected = name, arguments, expected
        self.state = state if state is not None else {"calls": 0}
    def bind_tools(self, tools):
        if tools:
            assert [tool.name for tool in tools] == [self.name]
        return Scripted(self.name, self.arguments, self.expected, self.state)
    async def ainvoke(self, messages):
        self.state["calls"] += 1
        if self.state["calls"] == 1:
            return AIMessage(content="", tool_calls=[{"id":"integration-call","name":self.name,"args":self.arguments}])
        assert self.expected in messages[-1].content
        return AIMessage(content="complete")


@pytest.mark.asyncio
async def test_mcp_stdio_tools_inside_composed_agent():
    pytest.importorskip("mcp")
    pytest.importorskip("jsonschema")
    server = MCPServerConfig(
        namespace="local",
        allowed_tools=frozenset({"echo"}),
        command=sys.executable,
        args=(str(Path(__file__).resolve().parents[1] / "examples" / "mcp_demo_server.py"),),
    )
    async with MCPConnector([server]) as connector:
        tool = connector.tools[0]
        agent = Agent(AgentConfig(
            "mcp_agent", lambda: Scripted(tool.name, {"value": "proof"}, expected="proof"), tools=(tool,),
        ))
        result = await agent.run("echo a synthetic value")
        assert result.output == "complete"
        assert (result.model_calls, result.tool_calls) == (2, 1)
