"""Factory-level security and integration contracts across context components."""
from __future__ import annotations

import pytest

from qianzhi_harness import (
    AgentConfig,
    ChatModelBase,
    ContextWindowMiddleware,
    ContextWindowPolicy,
    InMemoryAgentStore,
    MemoryRetrievalMiddleware,
    MemoryScope,
    OffloadBinding,
    ScopedMemory,
    SemanticCompaction,
    SqliteLexicalMemoryStore,
    SqliteOffloadStore,
    ToolResultOffloadMiddleware,
    create_harness_loop,
)


class FixtureModel(ChatModelBase):
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        raise AssertionError("No dispatch during factory integration validation")


@pytest.fixture
def components(tmp_path):
    scope = MemoryScope("tenant", "principal", "collection")
    memory = SqliteLexicalMemoryStore(tmp_path / "memory.db")
    binding = ScopedMemory(scope, "session", memory)
    retrieve = MemoryRetrievalMiddleware(binding, memory, authorize=lambda *_: True)
    archive = SqliteOffloadStore(tmp_path / "archive.db")
    offload = ToolResultOffloadMiddleware(OffloadBinding(scope, "session"), archive, tool_names=("example",))
    foreign = ToolResultOffloadMiddleware(OffloadBinding(scope, "other"), archive, tool_names=("example",))
    return binding, retrieve, offload, foreign


def test_context_factory_enforces_exact_order_and_one_binding(components):
    binding, retrieve, offload, foreign = components
    policy = ContextWindowPolicy(4096, 256)
    args = {"model": FixtureModel(), "checkpointer": InMemoryAgentStore(), "context_policy": policy}
    loop = create_harness_loop(**args, extra_middleware=(retrieve, offload))
    assert loop.middleware[-3] is offload and loop.middleware[-2] is retrieve
    assert isinstance(loop.middleware[-1], ContextWindowMiddleware)
    for bad in (
        {"tool_offload": foreign, "memory_retrieval": retrieve},
        {"tool_offload": foreign, "scoped_memory": binding},
        {"memory_retrieval": retrieve, "scoped_memory": binding},
        {"tool_offload": offload, "extra_middleware": (offload,)},
        {"memory_retrieval": retrieve, "extra_middleware": (retrieve,)},
    ):
        with pytest.raises(ValueError):
            create_harness_loop(**args, **bad)


def test_requires_strict_projection_and_composed_auxiliary_budget(components):
    _, retrieve, offload, _ = components
    args = {"model": FixtureModel(), "checkpointer": InMemoryAgentStore()}
    for bad in ({"tool_offload": offload}, {"extra_middleware": (retrieve,)}, {"memory_retrieval": retrieve}):
        with pytest.raises(ValueError):
            create_harness_loop(**args, **bad)

    async def summarize(_request):
        raise AssertionError("No model dispatch during config validation")

    policy = ContextWindowPolicy(4096, 256, semantic_compaction=SemanticCompaction(summarize))
    with pytest.raises(ValueError, match="auxiliary model budget"):
        AgentConfig("agent", FixtureModel, context_policy=policy)
