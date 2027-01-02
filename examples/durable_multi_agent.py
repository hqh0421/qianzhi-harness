"""Offline install-and-run example: parallel evidence, persistent graph, dynamic Agent handoff.

All records and the model are fixtures. The Python tool really executes; no
network, account, API key or production data is needed.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pydantic import BaseModel, Field

from qianzhi_harness import (
    AIMessage, Agent, AgentConfig, AgentLimits, ChatModelBase, ContextWindowPolicy,
    END, HandoffRun, HandoffTarget, HostTool, ParallelStage, SqliteGraphStore,
    StateGraph,
)


class QuoteArgs(BaseModel):
    amount: int = Field(ge=1, le=100)
    unit_price: int = Field(ge=1, le=100)


async def quote(arguments: dict[str, Any], _scope: Any) -> str:
    args = QuoteArgs.model_validate(arguments, strict=True)
    return str(args.amount * args.unit_price)


class RouterModel(ChatModelBase):
    def bind_tools(self, tools):
        assert not tools
        return self

    async def ainvoke(self, messages):
        evidence = json.loads(messages[-1].content)
        assert evidence == [{"amount": 3}, {"unit_price": 12}]
        return AIMessage(content=json.dumps({
            "next_target": "calculator",
            "message": json.dumps({"amount": 3, "unit_price": 12}),
        }))


class CalculatorModel(ChatModelBase):
    def __init__(self):
        self.calls = 0

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.calls += 1
        if self.calls == 1:
            return AIMessage(content="", tool_calls=[{
                "id": "quote-1", "name": "quote", "args": json.loads(messages[-1].content),
            }])
        assert messages[-1].content == "36"
        return AIMessage(content=json.dumps({"next_target": None, "message": "Quote: 36"}))


def make_graph(path: Path, counters: dict[str, int], events: list) -> StateGraph:
    policy = ContextWindowPolicy(context_window=8192, reserved_output_tokens=512)
    tool = HostTool(name="quote", description="Calculate an offline synthetic quote.",
                    args_schema=QuoteArgs, coroutine=quote, timeout_s=5)
    router = Agent(AgentConfig("router", RouterModel, context_policy=policy))
    calculator = Agent(AgentConfig("calculator", CalculatorModel, tools=(tool,), context_policy=policy))

    async def quantity(state):
        counters["quantity"] += 1
        await asyncio.sleep(0.01)
        return {"evidence": [{"amount": 3}]}

    async def price(state):
        counters["price"] += 1
        return {"evidence": [{"unit_price": 12}]}

    async def dispatch(state):
        run = HandoffRun(
            (HandoffTarget("router", router), HandoffTarget("calculator", calculator, (tool,))),
            routes={"router": ("calculator",), "calculator": (None,)},
            entry="router", limits=AgentLimits(max_model_calls=3, max_tool_calls=1),
            max_handoffs=1, event_sink=events.append,
        )
        result = await run.run(json.dumps(state["evidence"]))
        assert tuple(step.target_id for step in result.steps) == ("router", "calculator")
        return {"result": result.output, "model_calls": result.model_calls, "tool_calls": result.tool_calls}

    stage = ParallelStage({"quantity": quantity, "price": price},
                          reducers={"evidence": lambda old, patch: old + patch}, max_concurrency=2)
    return StateGraph(definition_id="offline-quote-v1", nodes={"gather": stage, "route": dispatch},
                      edges={"gather": "route", "route": END}, entry="gather",
                      store=SqliteGraphStore(path), max_steps=2)


async def main() -> None:
    counters = {"quantity": 0, "price": 0}
    events = []
    with TemporaryDirectory(prefix="harness-quote-") as root:
        path = Path(root) / "graph.db"
        before = await make_graph(path, counters, events).run("quote", {"evidence": []}, pause_after=1)
        assert before.status == "ready" and before.next_node == "route"
        # Reopen the durable store and reconstruct the same versioned definition.
        final = await make_graph(path, counters, events).resume("quote")
        assert final.status == "completed" and final.state["result"] == "Quote: 36"
        assert counters == {"quantity": 1, "price": 1}
        assert final.state["model_calls"] == 3 and final.state["tool_calls"] == 1
        assert events and len({event.run_id for event in events}) == 1
        assert (await make_graph(path, counters, events).resume("quote")).state == final.state
        print("Quote: 36 | 2 committed stages | 3 model calls | 1 actual tool call")


if __name__ == "__main__":
    asyncio.run(main())
