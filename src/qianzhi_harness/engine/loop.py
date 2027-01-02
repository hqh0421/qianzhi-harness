"""执行循环（Phase 5 自研，零上游依赖）。

这个文件替换的是上游的 ``create_agent`` 与 ``StateGraph`` 调度：一步 = 调模型 →
有工具调用就并发执行 → 结果作为 ``ToolMessage`` 追加 → 再调模型；没有工具调用
即收尾。调度是**线性 while 循环**——千智的 Agent 只有一条线性循环，任意拓扑、
边条件、子图、map-reduce 都是过度供给。

状态持久化（Phase 2/4/5 收口后的自有口径）
------------------------------------------
每个执行步完成后把状态落进自有快照表（``store.save_snapshot``）：

* ``agent`` 步完成 → ``next_step = "tools"``（消息末尾带 ``tool_calls``）或
  ``None``（模型收尾，循环结束）；
* ``tools`` 步完成 → ``next_step = "agent"``；
* 工具挂起（``SuspendApproval``）→ 状态停在 ``agent`` 步的快照上，待审批
  payload 落进 ``agent_pending_approvals``，运行以 ``waiting_approval`` 返回。

``resume decisions``（``{call_id: decision}``）写入挂起表后重放：工具节点重跑，
``request_approval`` 命中同 ``call_id`` 的决定直接继续（普通工具由宿主负责幂等；
显式 durable_tool 可阻止未知副作用自动重放）；决定消费完毕后清空挂起表。

挂起/恢复的两条顺序铁律见 ``engine/suspend.py`` 文档。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from copy import deepcopy
from inspect import isawaitable
from typing import Any
from uuid import uuid4

from qianzhi_harness.dispatch import (
    ModelDispatchHooks, _Invocation, _bind_invocation, _invoke_model, _validate_dispatch_hooks,
)

from qianzhi_harness.engine.approvals import ApprovalDecision, ApprovalError, ApprovalRecoveryRequired
from qianzhi_harness.engine.hooks import HarnessHook, apply_hooks
from qianzhi_harness.engine.messages import SystemMessage, ToolMessage, coerce_message
from qianzhi_harness.engine.middleware import (
    LoopRequest,
    Middleware,
    ModelOutcome,
    StateUpdate,
    ToolScope,
    build_model_chain,
    collect_after_model,
    collect_finish_gates,
    collect_tools,
)
from qianzhi_harness.engine.snapshot_failures import save_snapshot_resilient
from qianzhi_harness.engine.strict_batch import (
    BINDING_KEY, PreparedToolCall, capture_binding, inspect_batch, prepare_batch,
)
from qianzhi_harness.engine.streaming import (
    check_stream_abort,
    current_reasoning_sink,
    current_stream_sink,
    reset_stream_abort_check,
    set_stream_abort_check,
)
from qianzhi_harness.engine.suspend import SuspendApproval, reset_execution_context, set_execution_context
from qianzhi_harness.events import (
    EventSink,
    EventType,
    RunEvent,
    emit_event,
    new_node_id,
    reset_model_node,
    set_model_node,
    start_observing,
    stop_observing,
)

__all__ = ["AgentLoop", "LoopState", "build_agent_loop"]


class LoopState:
    """循环状态通道说明（文档性质）。

    自研调度不再需要 TypedDict 声明通道——状态就是自由 dict：``messages`` 是
    消息列表，其余键（``todos`` / ``qianzhi_binding`` / ``qianzhi_model_calls`` /
    ``qianzhi_plan_*``）为覆盖写计数与计划通道。保留此类仅为文档引用。
    """


class AgentLoop:
    """把模型、工具、中间件与钩子装配成一次可执行的线性循环。"""

    #: 单次运行的安全步数上限。真正的限速器是预算中间件（HostModelBoundary），
    #: 这里只是防失控的保险丝，口径与原 recursion_limit 一致。
    DEFAULT_STEP_FUSE = 250

    def __init__(
        self,
        *,
        model: Any,
        tools: Sequence[Any],
        system_prompt: str | None,
        middleware: Sequence[Middleware],
        hooks: Sequence[HarnessHook] = (),
        state_schema: type | None = None,  # 兼容旧签名；自有调度无通道声明，忽略
        checkpointer: Any,
        execution_mode: str | None = None,
        soft_tool_errors: bool = False,
        strict_tool_batches: bool = False,
    ) -> None:
        if checkpointer is None:
            raise ValueError("AgentLoop requires a checkpointer (own snapshot store)")
        self.model = model
        # 中间件自带的工具（例如计划契约的 ``write_todos``）也要能被调度：
        # ``tools`` 是「谁可以被执行」，不是「模型这一轮看得见谁」——后者由
        # ``awrap_model_call`` 在每轮收窄，这两件事混在一起会让计划模式永远
        # 调不到自己的工具。
        self.tools = (*tools, *collect_tools(middleware))
        self.tools_by_name = {tool.name: tool for tool in self.tools}
        if len(self.tools_by_name) != len(self.tools):
            raise ValueError("Duplicate tool names in AgentLoop")
        self.system_message = SystemMessage(content=system_prompt) if system_prompt else None
        self.middleware = tuple(middleware)
        self.hooks = tuple(hooks)
        self.checkpointer = checkpointer
        # 挂起时随快照落库：审批恢复方以此重建同款 definition（binding 含
        # execution_mode；恢复消息的 prompt 路由可能与挂起时不同）。
        self.execution_mode = execution_mode
        self.soft_tool_errors = soft_tool_errors
        if type(strict_tool_batches) is not bool:
            raise TypeError("strict_tool_batches must be a boolean")
        self.strict_tool_batches = strict_tool_batches
        self._handler = build_model_chain(self.middleware, self._call_provider)

    # -------------------------------------------------------------- 模型一步

    def _request_for(self, state: dict[str, Any]) -> LoopRequest:
        """构造这一轮的循环视图。

        ``messages`` 不含**循环自己持有的** system 提示词——那份单独走
        ``system_message``，发送时才拼在最前，因此钩子永远改不到它，前缀第一段
        字节也就永远稳定。

        历史里若本来就有 system 消息（调用方自己塞的），照原样留在列表里：
        它们属于对话的一部分，而不是循环的提示词。``ContextMiddleware`` 正是按
        「首条是否 system」决定注入位置的，所以这里绝不能悄悄搬走它们。
        """
        return LoopRequest(
            messages=tuple(state.get("messages") or ()),
            tools=self.tools,
            system_message=self.system_message,
            state=state,
        )

    async def _call_provider(self, request: LoopRequest) -> Any:
        """Invoke the bound provider; streams aggregate to the same message protocol.

        The legacy provider protocol can return None from astream to opt out.
        Explicitly disabled adapters retain the normal non-stream path.
        """
        payload: list[Any] = []
        if request.system_message is not None:
            payload.append(request.system_message)
        payload.extend(request.messages)
        check_stream_abort()
        model = self.model.bind_tools(list(request.tools)) if request.tools or self.strict_tool_batches else self.model
        node_id = new_node_id() or uuid4().hex
        token = set_model_node(node_id)

        async def invoke():
            stream_requested = current_stream_sink() is not None or current_reasoning_sink() is not None
            result = None
            if stream_requested and getattr(model, "stream_enabled", True):
                astream = getattr(model, "astream", None)
                if callable(astream):
                    result = astream(payload)
                    if isawaitable(result):
                        result = await result
                        if result is None:
                            raise TypeError("astream returned no message after invocation")
                    elif result is not None:
                        raise TypeError("astream must return an awaitable AIMessage or None")
                    # Only the declared synchronous None opt-out may fall back.
            if result is None:
                result = await model.ainvoke(payload)
            return result

        try:
            await emit_event(EventType.MODEL_START, node_id=node_id)
            check_stream_abort()
            result = await _invoke_model(node_id, invoke, check_stream_abort)
        except asyncio.CancelledError:
            await emit_event(EventType.MODEL_CANCELLED, node_id=node_id)
            raise
        except Exception:
            await emit_event(EventType.MODEL_ERROR, node_id=node_id)
            raise
        else:
            # The provider already returned. Cancellation during delivery of
            # MODEL_END cancels the enclosing run, not the completed node.
            await emit_event(EventType.MODEL_END, node_id=node_id)
            return result
        finally:
            reset_model_node(token)

    async def _agent_step(self, state: dict[str, Any]) -> dict[str, Any]:
        request = apply_hooks(self._request_for(state), self.hooks)
        binding = None
        if self.strict_tool_batches:
            # Run-local closure; concurrent threads using this loop cannot share
            # or accidentally reuse another model turn's allowed-tool binding.
            invoked = False

            async def capture(final_request: LoopRequest) -> Any:
                nonlocal invoked, binding
                if invoked:
                    raise ValueError("Strict tool batch permits one provider invocation per model step")
                invoked = True
                exposed = tuple(final_request.tools)
                if (len({id(tool) for tool in exposed}) != len(exposed)
                        or any(self.tools_by_name.get(tool.name) is not tool for tool in exposed)):
                    raise ValueError("Strict tool scope must use registered tool objects")
                response = await self._call_provider(final_request)
                calls = getattr(response, "tool_calls", None)
                if calls:
                    try:
                        binding = capture_binding(exposed, calls)
                    except ValueError:
                        # Save the model outcome before refusing dispatch: a
                        # malformed paid response must not erase its checkpoint.
                        binding = None
                return response

            handler = build_model_chain(self.middleware, capture, restrict_tools=True)
            result = await handler(request)
        else:
            result = await self._handler(request)
        if not isinstance(result, ModelOutcome):
            result = ModelOutcome(message=result)

        update: dict[str, Any] = {**dict(result.state), "messages": [result.message]}
        intermediate = {**state, **update, "messages": [*(state.get("messages") or ()), result.message]}
        after = await collect_after_model(self.middleware, intermediate)
        if after:
            update = _merge_updates(update, after)
        merged = self._merge_state(state, update)
        if self.strict_tool_batches:
            # Only the actual terminal provider response can authorize a tool
            # batch; middleware cannot add calls or restore a stale marker.
            merged.pop(BINDING_KEY, None)
            if self._route(merged) == "tools":
                merged[BINDING_KEY] = binding
        return merged

    @staticmethod
    def _route(state: dict[str, Any]) -> str | None:
        """``None`` = 收尾；``"tools"`` = 末条消息带工具调用，进入工具步。"""
        messages = state.get("messages") or ()
        last = messages[-1] if messages else None
        if getattr(last, "tool_calls", None):
            return "tools"
        return None

    # -------------------------------------------------------------- 工具一步

    async def _tools_step(self, state: dict[str, Any], decisions: dict[str, ApprovalDecision] | None) -> dict[str, Any]:
        messages = state.get("messages") or ()
        last = messages[-1] if messages else None
        raw_calls = getattr(last, "tool_calls", None)
        calls = list(raw_calls or ())
        if not calls:
            if self.strict_tool_batches or BINDING_KEY in state:
                raise ValueError("Strict tool batch requires its original non-empty tool calls")
            return state
        prepared = None
        binding = None
        if self.strict_tool_batches:
            binding = deepcopy(state.get(BINDING_KEY))
            prepared = prepare_batch(raw_calls, binding, self.tools_by_name, state)
            # Dispatch only captured tool instances and correlation coordinates.
            # A sibling handler can see state but cannot redirect this batch by
            # mutating another call or the registry between task starts.
            calls = [{"id": item.call_id, "name": item.tool.name, "args": {}} for item in prepared]
        elif BINDING_KEY in state:
            raise ValueError("Strict tool batch cannot resume in legacy mode")
        ids = [call.get("id") for call in calls]
        if any(type(key) is not str or not key for key in ids) or len(set(ids)) != len(ids):
            raise ApprovalError("Tool step requires unique non-empty tool call IDs")
        step = int(state.get("qianzhi_model_calls") or 0)
        results = await asyncio.gather(
            *(self._invoke_tool(call, state, decisions, step,
                                prepared=None if prepared is None else prepared[index])
              for index, call in enumerate(calls)),
            return_exceptions=True,
        )
        suspensions: list[SuspendApproval] = []
        out: dict[str, Any] = {}
        emitted: list[Any] = []
        for item in results:
            if isinstance(item, SuspendApproval):
                suspensions.append(item)
                continue
            if isinstance(item, BaseException):
                raise item
            if isinstance(item, StateUpdate):
                emitted.extend(item.messages)
                _merge_into(out, dict(item.state))
            else:
                emitted.append(item)
        if suspensions:
            # 挂起语义与上游节点级重放一致：本步全部工具调用的结果丢弃，状态停在
            # ``agent`` 步快照（普通工具由宿主负责幂等；durable_tool 拒绝未知重放）；挂起 payload 逐个落库。
            out["__suspend_payloads__"] = [item.payload for item in suspensions]
            merged = self._merge_state(state, out)
            if self.strict_tool_batches:
                merged[BINDING_KEY] = binding
            return merged
        out["messages"] = emitted
        merged = self._merge_state(state, out)
        if self.strict_tool_batches:
            merged.pop(BINDING_KEY, None)
        return merged

    async def _invoke_tool(
        self,
        call: dict[str, Any],
        state: dict[str, Any],
        decisions: dict[str, ApprovalDecision] | None,
        step: int,
        prepared: PreparedToolCall | None = None,
    ) -> Any:
        node_id = new_node_id()
        try:
            await emit_event(EventType.TOOL_START, node_id=node_id)
            check_stream_abort()
            outcome = await self._invoke_tool_inner(call, state, decisions, step, prepared=prepared)
            messages = outcome.messages if isinstance(outcome, StateUpdate) else (outcome,)
            failed = any(isinstance(m, ToolMessage) and m.status == "error" for m in messages)
        except SuspendApproval as exc:
            if exc.payload.get("call_id") != call.get("id"):
                raise ApprovalError("Approval payload does not match the current tool call") from None
            await emit_event(EventType.TOOL_SUSPENDED, node_id=node_id)
            raise
        except asyncio.CancelledError:
            await emit_event(EventType.TOOL_CANCELLED, node_id=node_id)
            raise
        except Exception:
            await emit_event(EventType.TOOL_ERROR, node_id=node_id)
            raise
        else:
            # A returned tool result can be successful or an explicit error.
            # Either is final for this attempt; observer delivery cancellation
            # must not overwrite it with a second terminal node event.
            await emit_event(EventType.TOOL_ERROR if failed else EventType.TOOL_END, node_id=node_id)
            return outcome

    async def _invoke_tool_inner(
        self,
        call: dict[str, Any],
        state: dict[str, Any],
        decisions: dict[str, ApprovalDecision] | None,
        step: int,
        prepared: PreparedToolCall | None = None,
    ) -> Any:
        name = str(call.get("name") or "")
        call_id = str(call.get("id") or "")
        arguments = call.get("args")
        if not isinstance(arguments, dict):
            return StateUpdate(messages=(ToolMessage(
                content="Invalid tool arguments: expected a JSON object. Retry with valid arguments.",
                tool_call_id=call_id,
                name=name or "unknown",
                status="error",
            ),))
        tool = prepared.tool if prepared is not None else self.tools_by_name.get(name)
        if tool is None:
            if self.soft_tool_errors:
                return StateUpdate(
                    messages=(
                        ToolMessage(
                            content=(
                                f"Unknown tool {name!r}. Available tools: {sorted(self.tools_by_name)}. "
                                "Choose a listed tool."
                            ),
                            tool_call_id=call_id,
                            name=name or "unknown",
                            status="error",
                        ),
                    )
                )
            raise ValueError(f"Model requested an unknown tool: {name!r}")
        token = set_execution_context(
            decisions=decisions or {}, call_id=call_id, step=step
        )
        try:
            check_stream_abort()
            scope = ToolScope(tool_call_id=call_id, state=state)
            if prepared is None:
                outcome = await tool.ainvoke(arguments, scope=scope)
            else:
                outcome = await tool._invoke_prepared(prepared.arguments, scope=scope)
        finally:
            reset_execution_context(token)
        if isinstance(outcome, StateUpdate):
            return outcome
        if isinstance(outcome, ToolMessage):
            return StateUpdate(messages=(outcome,))
        return ToolMessage(content=_content_text(outcome), tool_call_id=call_id, name=name)

    # -------------------------------------------------------------- 对外接口

    async def ainvoke(
        self,
        value,
        config,
        *,
        abort_signal: Any = None,
        event_sink: EventSink | None = None,
        dispatch_hooks: ModelDispatchHooks | None = None,
    ) -> dict[str, Any]:
        """Run the loop with optional run-local observer and required host dispatch hooks."""
        _validate_dispatch_hooks(dispatch_hooks)
        return await self._ainvoke_with_dispatch(
            value, config, abort_signal=abort_signal, event_sink=event_sink,
            invocation=_Invocation.root(dispatch_hooks),
        )

    async def _ainvoke_with_dispatch(
        self, value, config, *, abort_signal: Any, event_sink: EventSink | None,
        invocation: _Invocation,
    ) -> dict[str, Any]:
        # Isolate transient summary caches and auxiliary-call attempts per
        # invocation, including errors and cancellation. Local import avoids
        # a context_window -> engine import cycle.
        from qianzhi_harness.context_window import _semantic_run_scope
        from qianzhi_harness.dispatch import _reject_semantic_nesting

        _reject_semantic_nesting()
        with _bind_invocation(invocation), _semantic_run_scope():
            emitter, token, node_token = start_observing(event_sink, run_id=invocation.invocation_id)
            abort_token = set_stream_abort_check(abort_signal.check if abort_signal is not None else None)
            try:
                await emit_event(EventType.RUN_START)
                check_stream_abort()
                result = await self._ainvoke_impl(value, config, abort_signal=abort_signal)
                check_stream_abort()
            except asyncio.CancelledError:
                await emit_event(EventType.RUN_CANCELLED)
                raise
            except Exception:
                await emit_event(EventType.RUN_ERROR)
                raise
            else:
                # A terminal event is the completed invocation's outcome. A
                # cancellation during delivery must not emit a second terminal.
                await emit_event(EventType.RUN_SUSPENDED if result.get("__interrupt__") else EventType.RUN_END)
                return result
            finally:
                reset_stream_abort_check(abort_token)
                stop_observing(emitter, token, node_token)

    async def astream_events(self, value, config, *, abort_signal: Any = None,
                             buffer_size: int = 128, dispatch_hooks: ModelDispatchHooks | None = None,
                             ) -> AsyncIterator[RunEvent]:
        """Execute and yield metadata events with bounded backpressure.

        Exhaust the iterator to propagate run exceptions; close it explicitly
        (e.g. contextlib.aclosing) to cancel early. Final state is available in
        the checkpointer; use ainvoke with an event_sink for a direct result.
        """
        if type(buffer_size) is not int or buffer_size < 1:
            raise ValueError("buffer_size must be a positive integer")
        queue: asyncio.Queue[RunEvent | None] = asyncio.Queue(maxsize=buffer_size)
        closing = False

        async def observe(event: RunEvent) -> None:
            if not closing:
                await queue.put(event)

        async def run() -> None:
            try:
                await self.ainvoke(value, config, abort_signal=abort_signal, event_sink=observe,
                                   dispatch_hooks=dispatch_hooks)
            finally:
                if not closing:
                    await queue.put(None)

        task = asyncio.create_task(run())
        try:
            while True:
                event = await queue.get()
                if event is None:
                    await task
                    return
                yield event
        finally:
            closing = True
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _ainvoke_impl(
        self,
        value,
        config,
        *,
        abort_signal: Any = None,
    ) -> dict[str, Any]:
        """执行循环。

        ``value`` 三种形态：
        * ``{"messages": [...]}`` —— 全新运行，从 ``agent`` 步开始；
        * ``{"qianzhi_resume_decisions": {call_id: decision}}`` —— 审批恢复：
          决定入挂起表，从最近快照的 ``next_step`` 重放（工具步重跑时
          ``request_approval`` 命中决定直接继续）；
        * ``None`` —— 失败重试：按最近快照的 ``next_step`` 重放，不注入决定。
        """
        thread_id = (config or {}).get("configurable", {}).get("thread_id")
        # Scoped memory binds the host thread before checkpoint access,
        # including retries and approval resume.
        for item in self.middleware:
            validate_thread_id = getattr(item, "_validate_run_thread_id", None)
            if validate_thread_id is not None:
                validate_thread_id(thread_id)
        store = self.checkpointer
        step_fuse = int((config or {}).get("recursion_limit") or self.DEFAULT_STEP_FUSE)

        resume_decisions = None
        stored = await store.load_latest(thread_id)
        current_checkpoint_id = stored.checkpoint_id if stored else None

        resume_requested = isinstance(value, dict) and "qianzhi_resume_decisions" in value
        if not resume_requested:
            status = getattr(store, "approval_state", None)
            load_pending = getattr(store, "load_pending_approvals", None)
            approval_state = await status(thread_id) if callable(status) else (
                "legacy" if callable(load_pending) and await load_pending(thread_id) else None
            )
            if approval_state is not None:
                raise ApprovalRecoveryRequired("Pending or claimed approval round; use exact-token resume or host recovery")

        if resume_requested:
            submitted = value["qianzhi_resume_decisions"]
            if stored is None or stored.next_step != "tools":
                raise ApprovalError("Cannot resume without a current approval checkpoint")
            if self.strict_tool_batches:
                messages = stored.state.get("messages") or ()
                calls = getattr(messages[-1], "tool_calls", None) if messages else None
                inspect_batch(calls, stored.state.get(BINDING_KEY), self.tools_by_name)
            elif BINDING_KEY in stored.state:
                raise ValueError("Strict tool batch cannot resume in legacy mode")
            consume = getattr(store, "consume_approval_decisions", None)
            if not callable(consume):
                raise ApprovalRecoveryRequired("Checkpointer does not implement atomic approval resume")
            outcome = await consume(thread_id, stored.checkpoint_id, submitted)
            state = dict(stored.state)
            if outcome.remaining:
                state["__interrupt__"] = tuple(SuspendApproval(item) for item in outcome.remaining)
                return state
            resume_decisions = outcome.decisions
            # 审批恢复重放标记（瞬态）：middleware 以此识别「恢复后的第一个模型
            # 步」，注入计划完成引导（19/FR-1）——恢复消息的用户措辞不再决定
            # 模型是否继续完成既有计划。写快照无害（下次全新运行不含此键）。
            state["qianzhi_resume_replay"] = True
            next_step = stored.next_step or "agent"
        elif isinstance(value, dict) and "qianzhi_replay_from" in value:
            # 时间旅行回放（19/FR-5，LangGraph time-travel 对齐）：从指定快照
            # 重放，不注入审批决定——普通工具由宿主负责幂等；
            # durable_tool 只返回已确认回执，未知结果不自动重放。
            replay_id = str(value["qianzhi_replay_from"] or "")
            stored = await store.load_snapshot(thread_id, replay_id)
            if stored is None:
                raise ValueError(
                    f"Replay snapshot not found: checkpoint_id={replay_id}. "
                    "Operator action: pick a checkpoint_id from GraphRuntime.history()."
                )
            current_checkpoint_id = stored.checkpoint_id
            state = stored.state
            next_step = stored.next_step or "agent"
        elif value is None:
            if stored is None:
                raise ValueError("Retry requires an existing snapshot")
            state = stored.state
            next_step = stored.next_step or "agent"
        else:
            state = self._fresh_state(value)
            next_step = "agent"

        step = int((state or {}).get("qianzhi_step") or 0)
        model_steps = 0
        while True:
            check_stream_abort()
            if model_steps > step_fuse:
                raise RuntimeError(f"Agent loop exceeded the step fuse ({step_fuse} model steps)")

            if next_step == "agent":
                state = await self._agent_step(state)
                model_steps += 1
                step += 1
                state["qianzhi_step"] = step
                route = self._route(state)
                if route is None:
                    # 收尾否决门（19/FR-1）：中间件可否决收尾并注入修正。
                    gate_update = collect_finish_gates(self.middleware, state)
                    if gate_update:
                        state = self._merge_state(state, gate_update)
                        next_step = "agent"
                        current_checkpoint_id = await save_snapshot_resilient(store, thread_id, state, next_step=next_step, step=step)
                        continue
                next_step = route or ""
                current_checkpoint_id = await save_snapshot_resilient(store, thread_id, state, next_step=next_step, step=step)
                if route is None:
                    return state
                continue

            if next_step == "tools":
                state = await self._tools_step(state, resume_decisions)
                resume_decisions = None  # A decision may never leak into a later model/tool step.
                step += 1
                state["qianzhi_step"] = step
                suspended = state.pop("__suspend_payloads__", None)
                if suspended:
                    if self.execution_mode:
                        state["qianzhi_execution_mode"] = self.execution_mode
                    save_approval = getattr(store, "save_approval_checkpoint", None)
                    if not callable(save_approval):
                        raise ApprovalRecoveryRequired("Checkpointer does not implement atomic approval suspension")
                    suspended = await save_approval(
                        thread_id, state, payloads=suspended, step=step,
                        expected_checkpoint_id=current_checkpoint_id,
                    )
                    # ``__interrupt__`` 的全仓消费契约是 ``SuspendApproval`` 对象面
                    # （``.id`` / ``.value``，见 suspend.py 与 native_response 投影）；
                    # 这里曾误写成裸 payload dict，投影读不到挂起就丢审批请求。
                    state["__interrupt__"] = tuple(SuspendApproval(payload) for payload in suspended)
                    return state
                next_step = "agent"
                current_checkpoint_id = await save_snapshot_resilient(store, thread_id, state, next_step=next_step, step=step)
                await store.clear_pending_approvals(thread_id)
                continue

            return state

    def _fresh_state(self, value: dict[str, Any]) -> dict[str, Any]:
        state = dict(value or {})
        state.pop(BINDING_KEY, None)
        incoming = state.get("messages")
        if incoming is not None:
            # 入口消息是 schema dump 的 dict（role/content 形态）：收敛成消息对象。
            state["messages"] = [coerce_message(item) for item in incoming]
        return state

    @staticmethod
    def _merge_state(state: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
        """自有归并：``messages`` 追加（同 id 去重替换），其余覆盖写。

        ``__suspend_payloads__`` 是工具步 → ``ainvoke`` 的控制流键（审批挂起
        payload），必须原样带到返回值——``ainvoke`` 在落快照**之前**就 pop 掉它，
        所以它永远不会进持久化状态；曾在这里把它 skip 掉，导致挂起信号丢失、
        循环空转到步数上限（2026-11-17 deferred_tools 守卫实测暴露）。
        """
        merged = dict(state)
        for key, value in update.items():
            if key == "messages":
                previous = merged.get("messages") or []
                merged[key] = _append_messages(previous, value)
            else:
                merged[key] = value
        return merged


def _append_messages(previous: list, incoming) -> list:
    """追加消息；同 id 的消息按「最新覆盖旧值」归并（对齐原 add_messages 语义）。"""
    result = list(previous)
    for message in incoming:
        message = coerce_message(message)
        message_id = getattr(message, "id", None)
        if message_id:
            for index, existing in enumerate(result):
                if getattr(existing, "id", None) == message_id:
                    result[index] = message
                    break
            else:
                result.append(message)
        else:
            result.append(message)
    return result


async def _unused() -> None:  # pragma: no cover
    return None


def build_agent_loop(
    *,
    model,
    tools,
    system_prompt: str | None,
    middleware,
    hooks=(),
    state_schema: type | None = None,
    checkpointer,
    execution_mode: str | None = None,
    soft_tool_errors: bool = False,
    strict_tool_batches: bool = False,
) -> AgentLoop:
    """装配一次可执行的 Agent 循环。

    返回对象需支持 ``ainvoke(value, config, decisions=..., abort_signal=...)``——
    这就是 ``GraphRuntime`` 真正用到的执行入口；状态读取走
    ``checkpointer.load_latest`` / ``load_pending_approvals``。
    """
    return AgentLoop(
        model=model,
        tools=tools,
        system_prompt=system_prompt,
        middleware=middleware,
        hooks=hooks,
        state_schema=state_schema,
        checkpointer=checkpointer,
        execution_mode=execution_mode,
        soft_tool_errors=soft_tool_errors,
        strict_tool_batches=strict_tool_batches,
    )


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    import json

    return json.dumps(value, ensure_ascii=False)


def _merge_into(target: dict[str, Any], update: dict[str, Any]) -> None:
    for key, value in update.items():
        if key == "messages" and key in target:
            target[key] = [*target[key], *value]
        else:
            target[key] = value


def _merge_updates(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    _merge_into(merged, extra)
    return merged
