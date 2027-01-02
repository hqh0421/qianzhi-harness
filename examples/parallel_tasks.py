"""A standalone, offline example of host-planned parallel specialists."""
import asyncio

from qianzhi_harness import Agent, AgentConfig, AgentTask, AIMessage, ChatModelBase, ParallelAgentRun


class FixtureModel(ChatModelBase):
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        await asyncio.sleep(0)
        return AIMessage(content=f"Routed: {messages[-1].content}")


async def main() -> None:
    researcher = Agent(AgentConfig("researcher", FixtureModel))
    reviewer = Agent(AgentConfig("reviewer", FixtureModel))
    run = ParallelAgentRun(
        (
            AgentTask("research", researcher, "Collect approved evidence"),
            AgentTask("review", reviewer, "Check evidence criteria"),
        ),
        max_concurrency=2,
    )
    result = await run.run()
    assert result.model_calls == 2
    for task in result.tasks:
        print(f"{task.task_id}: {task.output}")


if __name__ == "__main__":
    asyncio.run(main())
