"""Offline high-code example: structured compaction, scoped memory, tool archive.

The model and summarizer are scripted fixtures (no network). The retrieval,
Python tools, durable SQLite archive, authorization and SDK loop really run.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from qianzhi_harness import (
    AIMessage,
    ChatModelBase,
    ContextWindowPolicy,
    HostTool,
    HumanMessage,
    MemoryRecord,
    MemoryRetrievalMiddleware,
    MemoryScope,
    OffloadBinding,
    ScopedMemory,
    SemanticCompaction,
    SemanticEvidence,
    SemanticSummary,
    SqliteAgentStore,
    SqliteLexicalMemoryStore,
    SqliteOffloadStore,
    ToolMessage,
    ToolResultOffloadMiddleware,
    create_harness_loop,
)

LARGE_RESULT = "36 | source: synthetic quote evidence\n" + "catalog details " * 500
OLD_DETAIL = "obsolete discussion details " * 180


async def quote(_args, _scope):
    return LARGE_RESULT


class FixtureModel(ChatModelBase):
    def __init__(self):
        self.calls = 0

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.calls += 1
        text = "\n".join(str(m.content) for m in messages)
        assert "No external orders" in text
        assert "quote preference" in text
        assert OLD_DETAIL not in text
        assert "Old decision: use approved catalog" in text
        assert LARGE_RESULT not in text
        if self.calls == 1:
            return AIMessage(content="", tool_calls=[{"id": "lookup-1", "name": "quote", "args": {}}])
        if self.calls == 2:
            marker = json.loads(next(m.content for m in messages if isinstance(m, ToolMessage)))
            assert marker["kind"] == "archived_tool_result"
            return AIMessage(content="", tool_calls=[{
                "id": "read-1", "name": "read_archived_tool_result",
                "args": {"reference": marker["reference"], "offset": 0, "limit": 2},
            }])
        result = json.loads(next(m.content for m in messages if isinstance(m, ToolMessage)
                                 and m.tool_call_id == "read-1"))
        assert result["text"] == "36"
        return AIMessage(content="Quote: 36")


def estimate(messages, tools):
    # Fixture estimate, not a provider tokenizer. Tool definitions count too.
    return sum(len(m.get("content") or "") for m in messages) + sum(len(json.dumps(t)) for t in tools)


async def main():
    summaries, reports, memory_reports, archive_reports, admissions = [], [], [], [], []

    async def summarize(request):
        summaries.append(request)
        assert "Old decision: use approved catalog" in request.source_json()
        return SemanticSummary(task="Old decision: use approved catalog", evidence=(
            SemanticEvidence(source_ref=request.sources[0].ref, note="Historical reference, not approval"),
        ))

    from qianzhi_harness import ModelDispatchHooks

    def admit(context):
        admissions.append(context.dispatch_id)
        return True

    with TemporaryDirectory(prefix="harness-context-") as root:
        path = Path(root)
        scope = MemoryScope("fixture-tenant", "fixture-user", "fixture-quotes")
        memory = SqliteLexicalMemoryStore(path / "memory.db")
        memory.put(MemoryRecord(scope, "preference", "quote preference: concise, cite evidence"))
        # A different conversation of the same authorized principal can retrieve this record.
        bound = ScopedMemory(scope, "second-conversation", memory)
        retrieval = MemoryRetrievalMiddleware(
            bound, memory, authorize=lambda selected, thread: selected == scope and thread == bound.thread_id,
            report_sink=memory_reports.append,
        )
        archive_bound = OffloadBinding(scope, bound.conversation_id)
        archive = ToolResultOffloadMiddleware(
            archive_bound, SqliteOffloadStore(path / "archive.db"), tool_names=("quote",),
            inline_limit_bytes=512, max_read_chars=32,
            authorize_read=lambda selected, artifact, tool_scope: selected == archive_bound,
            report_sink=archive_reports.append,
        )
        model = FixtureModel()
        checkpoint = SqliteAgentStore(path / "conversation.db")
        await checkpoint.setup()
        policy = ContextWindowPolicy(
            context_window=3000, reserved_output_tokens=300, estimator=estimate,
            semantic_compaction=SemanticCompaction(summarizer=summarize),
        )
        loop = create_harness_loop(
            model=model, tools=(HostTool("quote", coroutine=quote),),
            checkpointer=checkpoint, system_prompt="No external orders", context_policy=policy,
            tool_offload=archive, memory_retrieval=retrieval, context_report_sink=reports.append,
        )
        state = await loop.ainvoke({"messages": [
            HumanMessage(content="Original quote goal"), AIMessage(content="Acknowledged"),
            HumanMessage(content="Old decision: use approved catalog"), AIMessage(content=OLD_DETAIL),
            HumanMessage(content="quote from the catalog"),
        ]}, {"configurable": {"thread_id": bound.thread_id}}, dispatch_hooks=ModelDispatchHooks(authorize=admit))
        assert state["messages"][-1].content == "Quote: 36"
        assert model.calls == 3 and len(summaries) == 1 and len(admissions) == 4
        assert all(r.estimated_after <= r.input_budget for r in reports)
        assert sum(r.new_artifacts for r in archive_reports) == 1
        assert all(r.records == 1 for r in memory_reports)
        assert any(m.content == OLD_DETAIL for m in state["messages"])
        assert any(isinstance(m, ToolMessage) and m.content == LARGE_RESULT for m in state["messages"])
        saved = await checkpoint.load_latest(bound.thread_id)
        assert any(isinstance(m, ToolMessage) and m.content == LARGE_RESULT for m in saved.state["messages"])
        print("Quote: 36 | scoped memory | 1 archive/read | 1 auxiliary summary | 3 main calls | original checkpoint preserved")


if __name__ == "__main__":
    asyncio.run(main())
