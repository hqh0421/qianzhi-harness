"""Qianzhi-Harness SDK public surface."""

from qianzhi_harness.engine.approvals import ApprovalError, ApprovalRecoveryRequired
from qianzhi_harness.agent import AbortSignal, Agent, AgentBoundaryError, AgentConfig, AgentDelegation, AgentLimits, AgentResult, AgentRun
from qianzhi_harness.dispatch import (
    ModelDispatchContext, ModelDispatchDenied, ModelDispatchHookError, ModelDispatchHooks,
    ModelDispatchOutcome, ModelReceipt, current_model_dispatch, report_model_receipt,
)
from qianzhi_harness.events import AgentRunEvent, EventSink, EventType, RunEvent
from qianzhi_harness.context_window import (
    ContextWindowError, ContextWindowExceeded, ContextWindowMiddleware, ContextWindowPlan,
    ContextWindowPolicy, ContextWindowReport, MemoryRecord, MemoryScope, MemoryScopeError,
    MemoryStore, ModelSemanticSummarizer, ScopedMemory, SemanticCompaction, SemanticCompactionError,
    SemanticCompressionRequest, SemanticEvidence, SemanticSource, SemanticSummarizer, SemanticSummary,
    SqliteMemoryStore, TokenEstimator,
)
from qianzhi_harness.context_offload import (
    ArchivedToolResult, OffloadAccessError, OffloadBinding, OffloadError, OffloadReport,
    SqliteOffloadStore, ToolResultOffloadMiddleware,
)
from qianzhi_harness.memory_retrieval import (
    MemoryRetrievalError, MemoryRetrievalMiddleware, MemoryRetrievalReport, MemoryRetriever, SqliteLexicalMemoryStore,
)
from qianzhi_harness.observability import OpenTelemetryObserver
from qianzhi_harness.zhixu_memory import ZhixuMemoryRetriever
from qianzhi_harness.gateway import GatewaySettlementPolicy
from qianzhi_harness.graph import (
    END,
    ConditionalRoute,
    GraphBudgetExceeded,
    GraphCheckpoint,
    GraphConflictError,
    GraphError,
    GraphRecoveryRequired,
    GraphJoinError,
    ParallelStage,
    GraphStore,
    InMemoryGraphStore,
    SqliteGraphStore,
    StateGraph,
)
from qianzhi_harness.parallel import AgentTask, ParallelAgentError, ParallelAgentResult, ParallelAgentRun, ParallelTaskResult
from qianzhi_harness.handoff import HandoffDecision, HandoffError, HandoffResult, HandoffRun, HandoffStep, HandoffTarget
from qianzhi_harness.ledger import (
    ExecutionLedger, OperationBinding, OperationConflict, OperationDenied, OperationError, OperationKey,
    OperationReceipt, OperationRecoveryRequired, SqliteExecutionLedger, bind_operation, durable_tool,
)
from qianzhi_harness.pg_ledger import PostgresExecutionLedger
from qianzhi_harness.mcp import MCPConnectionError, MCPConnector, MCPServerConfig
from qianzhi_harness.toolkit import HostContext, ToolRegistry, function_tool
from qianzhi_harness.engine import (
    AIMessage,
    AgentLoop,
    BaseMessage,
    ChatModelBase,
    HarnessHook,
    HookPatch,
    HostTool,
    HumanMessage,
    InMemoryAgentStore,
    QianzhiAgentStore,
    LoopRequest,
    Middleware,
    ModelCall,
    ModelOutcome,
    StateUpdate,
    SuspendApproval,
    SystemMessage,
    ToolMessage,
    ToolScope,
    build_agent_loop,
    request_approval,
)
from qianzhi_harness.guardrails import GuardrailMiddleware, GuardrailVerdict, TripwireTriggered
from qianzhi_harness.harness import (
    ContextMiddleware,
    HarnessStack,
    LAYER_ORDER,
    PatchToolCallsMiddleware,
    SummarizationMiddleware,
    build_harness_stack,
    describe_stack,
)
from qianzhi_harness.patterns import (
    DeferredToolMiddleware,
    OutputSchemaMiddleware,
    RequiredPlanMiddleware,
    VerifyRefineResult,
    VerifyVerdict,
    extract_structured_output,
    run_plan_and_execute,
    run_react,
    run_structured_step,
    run_verify_refine,
)
from qianzhi_harness.profiles import (
    ConstraintProfile,
    ProfileConfig,
    ToolBudgetCapMiddleware,
    infer_profile_from_model,
    resolve_profile,
)
from qianzhi_harness.runtime import BudgetGuardMiddleware, ModelStreamError, ModelResponseError, OpenAICompatibleChatModel, create_harness_loop
from qianzhi_harness.sqlite_store import SqliteAgentStore

__version__ = "0.5.0.dev1"

__all__ = [
    "__version__",
    "ApprovalError", "ApprovalRecoveryRequired",
    "AbortSignal", "Agent", "AgentBoundaryError", "AgentConfig", "AgentDelegation", "AgentLimits", "AgentResult", "AgentRun",
    "AgentTask", "ParallelAgentError", "ParallelAgentResult", "ParallelAgentRun", "ParallelTaskResult",
    "ConditionalRoute", "END", "GraphBudgetExceeded", "GraphCheckpoint", "GraphConflictError", "GraphError",
    "GraphRecoveryRequired", "GraphStore", "InMemoryGraphStore", "SqliteGraphStore", "StateGraph",
    "GraphJoinError", "ParallelStage",
    "HandoffDecision", "HandoffError", "HandoffResult", "HandoffRun", "HandoffStep", "HandoffTarget",
    "ContextWindowError", "ContextWindowExceeded", "ContextWindowMiddleware", "ContextWindowPlan",
    "ContextWindowPolicy", "ContextWindowReport", "MemoryRecord", "MemoryScope", "MemoryScopeError",
    "MemoryStore", "ScopedMemory", "SqliteMemoryStore", "TokenEstimator",
    "ModelSemanticSummarizer", "SemanticCompaction", "SemanticCompactionError", "SemanticCompressionRequest",
    "SemanticEvidence", "SemanticSource", "SemanticSummarizer", "SemanticSummary",
    "ArchivedToolResult", "OffloadAccessError", "OffloadBinding", "OffloadError", "OffloadReport",
    "SqliteOffloadStore", "ToolResultOffloadMiddleware",
    "MemoryRetrievalError", "MemoryRetrievalMiddleware", "MemoryRetrievalReport", "MemoryRetriever",
    "SqliteLexicalMemoryStore", "OpenTelemetryObserver", "ZhixuMemoryRetriever",
    "ExecutionLedger", "PostgresExecutionLedger",
    "OperationBinding", "OperationConflict", "OperationDenied", "OperationError", "OperationKey",
    "OperationReceipt", "OperationRecoveryRequired", "SqliteExecutionLedger", "bind_operation", "durable_tool",
    "MCPConnectionError", "MCPConnector", "MCPServerConfig",
    "HostContext", "ToolRegistry", "function_tool", "EventSink", "EventType", "RunEvent", "AgentRunEvent", "ModelStreamError", "ModelResponseError",
    "ModelDispatchContext", "ModelDispatchDenied", "ModelDispatchHookError", "ModelDispatchHooks",
    "ModelDispatchOutcome", "ModelReceipt", "current_model_dispatch", "report_model_receipt",
    "AIMessage",
    "AgentLoop",
    "BaseMessage",
    "BudgetGuardMiddleware",
    "ChatModelBase",
    "ConstraintProfile",
    "ContextMiddleware",
    "DeferredToolMiddleware",
    "GuardrailMiddleware",
    "GuardrailVerdict",
    "HarnessHook",
    "HarnessStack",
    "HookPatch",
    "HostTool",
    "HumanMessage",
    "InMemoryAgentStore",
    "QianzhiAgentStore",
    "LAYER_ORDER",
    "LoopRequest",
    "Middleware",
    "ModelCall",
    "ModelOutcome",
    "OpenAICompatibleChatModel",
    "GatewaySettlementPolicy",
    "OutputSchemaMiddleware",
    "PatchToolCallsMiddleware",
    "ProfileConfig",
    "RequiredPlanMiddleware",
    "SqliteAgentStore",
    "StateUpdate",
    "SummarizationMiddleware",
    "SuspendApproval",
    "SystemMessage",
    "ToolBudgetCapMiddleware",
    "ToolMessage",
    "ToolScope",
    "TripwireTriggered",
    "VerifyRefineResult",
    "VerifyVerdict",
    "build_agent_loop",
    "build_harness_stack",
    "create_harness_loop",
    "describe_stack",
    "extract_structured_output",
    "infer_profile_from_model",
    "request_approval",
    "resolve_profile",
    "run_plan_and_execute",
    "run_react",
    "run_structured_step",
    "run_verify_refine",
]
