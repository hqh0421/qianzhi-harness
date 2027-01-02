"""Public installed SDK gate for strict context inside high-code Agent composition."""
from __future__ import annotations

import pytest
from pydantic import BaseModel

from qianzhi_harness import (
    AIMessage, Agent, AgentConfig, AgentBoundaryError, AgentLimits,
    ChatModelBase, ContextWindowExceeded, ContextWindowPolicy, HostTool,
    OpenAICompatibleChatModel, ToolMessage,
)


class Args(BaseModel):
    value: int


class FixtureModel(ChatModelBase):
    def __init__(self, calls):
        self.calls = calls
        self.tools = set()

    def bind_tools(self, tools):
        self.tools = {tool.name for tool in tools}
        return self

    async def ainvoke(self, messages):
        self.calls.append(self.tools.copy())
        if len(self.calls) == 1:
            return AIMessage(content="", tool_calls=[{"id": "call-1", "name": "double", "args": {"value": 3}}])
        assert [m.content for m in messages if isinstance(m, ToolMessage)] == ["6"]
        return AIMessage(content="six")


async def test_context_policy_agent_tool_binding_and_actual_execution():
    calls = []
    executed = []

    async def double(arguments, scope):
        executed.append(arguments["value"])
        return str(arguments["value"] * 2)

    tool = HostTool(name="double", description="Return twice the input.",
                    args_schema=Args, coroutine=double)
    agent = Agent(AgentConfig("agent", lambda: FixtureModel(calls),
                              tools=(tool,), context_policy=ContextWindowPolicy(4096, 256)))
    result = await agent.run("Double 3", limits=AgentLimits(max_model_calls=2, max_tool_calls=1))
    assert result.output == "six"
    assert calls == [{"double"}, {"double"}] and executed == [3]
    assert (result.model_calls, result.tool_calls) == (2, 1)


async def test_agent_context_overflow_does_not_call_provider():
    calls = []
    agent = Agent(AgentConfig("agent", lambda: FixtureModel(calls),
                              context_policy=ContextWindowPolicy(200, 50)))
    with pytest.raises((ContextWindowExceeded, AgentBoundaryError)):
        await agent.run("x" * 1000)
    assert calls == []


async def test_composed_openai_output_limit_required_before_dispatch():
    model = OpenAICompatibleChatModel(base_url="http://127.0.0.1:1/v1", model="unused")
    agent = Agent(AgentConfig("agent", lambda: model, context_policy=ContextWindowPolicy(4096, 256)))
    with pytest.raises(ValueError, match="max_output_tokens"):
        await agent.run("Never make a request")
