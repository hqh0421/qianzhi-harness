"""Run a synthetic host-authorized approval with the exact pending token."""
from __future__ import annotations

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from qianzhi_harness import (
    AIMessage,
    ChatModelBase,
    HostTool,
    HumanMessage,
    SqliteAgentStore,
    create_harness_loop,
    request_approval,
)


class Scripted(ChatModelBase):
    def bind_tools(self, tools):
        return self

    def __init__(self):
        self.first = True

    async def ainvoke(self, messages):
        if self.first:
            self.first = False
            return AIMessage(content="", tool_calls=[{"id":"example-1","name":"draft","args":{}}])
        return AIMessage(content="draft complete")


async def main():
    with TemporaryDirectory(prefix="qianzhi-approval-example-") as directory:
        store = SqliteAgentStore(Path(directory) / "checkpoint.db")
        await store.setup()
        executed = []

        async def draft(args, scope):
            decision = request_approval({
                "call_id": scope.tool_call_id,
                "approval_key": "synthetic-user:draft:v1:operation-01",
            })
            # Synthetic demo only: a real host must authenticate the reviewer
            # and revalidate current authorization before any external action.
            if decision["approved"] is True:
                executed.append("draft")
            return "approved" if executed else "denied"

        tool = HostTool(name="draft", coroutine=draft)
        agent = create_harness_loop(model=Scripted(), tools=[tool], checkpointer=store, max_steps=4)
        config = {"configurable": {"thread_id": "demo"}}
        paused = await agent.ainvoke({"messages": [HumanMessage(content="synthetic draft")]}, config)
        pending = paused["__interrupt__"][0]
        assert not executed
        resumed = await agent.ainvoke({"qianzhi_resume_decisions": {
            pending.id: {"approval_token": pending.value["approval_token"], "approved": True},
        }}, config)
        assert executed == ["draft"]
        print(resumed["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
