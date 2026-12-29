"""Run a complete high-code SDK example with synthetic inputs; no API credentials needed.

Install from the repository root with `python -m pip install .`.
Then run `python examples/quickstart.py`. The provider is scripted for an offline
demo of orchestration and Python tool execution, not real LLM inference.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pydantic import BaseModel, Field

from qianzhi_harness import (
    AIMessage,
    BaseMessage,
    ChatModelBase,
    HostTool,
    SqliteAgentStore,
    run_react,
)


class CalculateArgs(BaseModel):
    quantity: int = Field(ge=1, le=10)
    price: int = Field(ge=0, le=100)


async def calculate(arguments: dict[str, Any], _scope: Any) -> str:
    values = CalculateArgs.model_validate(arguments, strict=True)
    return str(values.quantity * values.price)


class ScriptedModel(ChatModelBase):
    """A deterministic, local provider for the example."""

    def __init__(self) -> None:
        self.calls = 0

    def bind_tools(self, tools: Any) -> ScriptedModel:
        assert any(tool.name == "calculate_total" for tool in tools)
        return self

    async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.calls += 1
        if self.calls == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "example-calculate-1",
                        "name": "calculate_total",
                        "args": {"quantity": 3, "price": 12},
                    }
                ],
            )
        assert messages[-1].content == "36"
        return AIMessage(content="Example total: 36")


async def main() -> None:
    tool = HostTool(
        name="calculate_total",
        description="Calculate a total for synthetic items.",
        args_schema=CalculateArgs,
        coroutine=calculate,
        timeout_s=5,
    )
    with TemporaryDirectory(prefix="qianzhi-harness-example-") as directory:
        store = SqliteAgentStore(Path(directory) / "checkpoints.db")
        await store.setup()
        output = await run_react(
            model=ScriptedModel(),
            prompt="Calculate three items at twelve each.",
            tools=[tool],
            checkpointer=store,
            thread_id="quickstart",
            max_steps=4,
        )
        assert await store.load_latest("quickstart") is not None
        final = output["messages"][-1].content
        assert final == "Example total: 36"
        print(final)


if __name__ == "__main__":
    asyncio.run(main())
