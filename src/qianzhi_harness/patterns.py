"""Four standard orchestration paradigms built on top of the single AgentLoop kernel.

1. ``run_react`` — free tool loop (strong/balanced models, exploratory tasks)
2. ``run_plan_and_execute`` — RequiredPlanMiddleware + finish_gate (auto-downgrades on autonomous)
3. ``run_structured_step`` — bounded step + OutputSchemaMiddleware Pydantic auto-repair
4. ``run_verify_refine`` — deterministic evaluator-optimizer loop (generator -> verifier -> feedback)
"""

from __future__ import annotations

import inspect
import json
import re
import sys
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ValidationError

# Pydantic requires the runtime-compatible TypedDict backport on Python 3.11.
if sys.version_info < (3, 12):
    from typing_extensions import TypedDict
else:
    from typing import TypedDict

from qianzhi_harness.engine import (
    AIMessage,
    ChatModelBase,
    HostTool,
    HumanMessage,
    InMemoryAgentStore,
    LoopRequest,
    Middleware,
    StateUpdate,
    SystemMessage,
    ToolMessage,
    ToolScope,
)
from qianzhi_harness.guardrails import GuardrailMiddleware
from qianzhi_harness.profiles import ConstraintProfile, resolve_profile
from qianzhi_harness.runtime import create_harness_loop

__all__ = [
    "DeferredToolMiddleware",
    "OutputSchemaMiddleware",
    "RequiredPlanInput",
    "RequiredPlanMiddleware",
    "RequiredPlanTodo",
    "VerifyRefineResult",
    "VerifyVerdict",
    "extract_structured_output",
    "run_plan_and_execute",
    "run_react",
    "run_structured_step",
    "run_verify_refine",
]

T = TypeVar("T", bound=BaseModel)
AnyT = TypeVar("AnyT")


class DeferredToolMiddleware(Middleware):
    """Expose only upfront tools until ``load_tool_detail`` records exact names."""

    name = "deferred_tools"
    harness_layer = "structure"

    def __init__(self, *, upfront_names: Iterable[str], deferred_names: Iterable[str]) -> None:
        self._upfront_names = frozenset(upfront_names)
        self._deferred_names = frozenset(deferred_names)
        overlap = self._upfront_names & self._deferred_names
        if overlap:
            raise ValueError(f"Deferred tools overlap upfront scope: {sorted(overlap)}")

    def _loaded_names(self, messages: Sequence[Any]) -> set[str]:
        loaded: set[str] = set()
        for message in messages:
            if getattr(message, "type", "") != "tool" or getattr(message, "name", "") != "load_tool_detail":
                continue
            content = getattr(message, "content", "")
            if not isinstance(content, str):
                continue
            try:
                payload = json.loads(content)
            except (TypeError, ValueError):
                continue
            data = payload.get("data") if isinstance(payload, dict) else None
            names = data.get("loadedNames") if isinstance(data, dict) else None
            if isinstance(names, list):
                loaded.update(str(name) for name in names if str(name) in self._deferred_names)
        return loaded

    async def awrap_model_call(self, request: LoopRequest, handler: Callable[[LoopRequest], Awaitable[Any]]) -> Any:
        visible_names = self._upfront_names | self._loaded_names(request.messages)
        visible_tools = [tool for tool in request.tools if getattr(tool, "name", None) in visible_names]
        return await handler(request.override(tools=visible_tools))


class RequiredPlanTodo(TypedDict):
    content: str
    status: Literal["pending", "in_progress", "completed"]


class RequiredPlanInput(BaseModel):
    todos: list[RequiredPlanTodo]


_PLAN_SYSTEM_PROMPT = """## Required Plan-and-Execute contract

This run is in Plan-and-Execute mode. Before using any execution tool, call
`write_todos` once with 1-8 concrete steps: exactly one step must be
`in_progress`, the rest `pending`, and none may already be `completed`.

After execution evidence satisfies a step, update the plan immediately. Do not
mark work completed without a successful non-planning tool result since the last
plan update. Completed steps are immutable. You may structurally revise only
unfinished steps, and at most once per run. Never call `write_todos` in parallel
with another tool. A final answer is allowed only after every todo is completed.
"""

_RESUME_GUIDANCE = (
    "Resume note: an approval was granted and the suspended tool is being replayed. "
    "Continue executing the current plan from its unfinished steps. After each completed "
    "step, call `write_todos` to update statuses, and only give the final answer once "
    "every todo is completed."
)

_PLAN_GATE_NOTE = (
    "PLAN-GATE: the task is NOT finished — the plan still has unfinished steps. "
    "Continue executing the remaining steps now; call `write_todos` to update statuses "
    "after each completed step, and give the final answer only when every todo is completed."
)

_TODO_TOOL_DESCRIPTION = (
    "Create or update the required plan. Call exactly once before executing, then update it as steps complete."
)


def _plan_error(tool_call_id: str, message: str) -> StateUpdate:
    return StateUpdate(
        messages=(
            ToolMessage(
                content=f"Plan contract error: {message}",
                tool_call_id=tool_call_id,
                name="write_todos",
                status="error",
            ),
        )
    )


def _run_messages(state: dict[str, Any]) -> list[Any]:
    messages = list(state.get("messages") or [])
    start = max(0, int(state.get("qianzhi_plan_start_message_index") or 0))
    return messages[start:]


def _has_current_plan(state: dict[str, Any]) -> bool:
    return any(
        isinstance(message, ToolMessage)
        and message.name == "write_todos"
        and getattr(message, "status", "success") != "error"
        for message in _run_messages(state)
    )


def _current_todos(state: dict[str, Any]) -> list[RequiredPlanTodo]:
    return list(state.get("todos") or []) if _has_current_plan(state) else []


def _messages_since_last_plan(messages: list[Any]) -> list[Any]:
    last_plan_update = -1
    for index, message in enumerate(messages):
        if (
            isinstance(message, ToolMessage)
            and message.name == "write_todos"
            and getattr(message, "status", "success") != "error"
        ):
            last_plan_update = index
    return messages[last_plan_update + 1 :]


def _is_successful_execution_message(message: Any) -> bool:
    if (
        not isinstance(message, ToolMessage)
        or message.name == "write_todos"
        or getattr(message, "status", "success") == "error"
    ):
        return False
    content = message.content
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except (TypeError, ValueError):
            return True
    return not (isinstance(content, dict) and content.get("ok") is False)


def _validate_todo_shape(todos: list[RequiredPlanTodo], *, initial: bool) -> str | None:
    if not 1 <= len(todos) <= 8:
        return "the plan must contain between 1 and 8 todos"
    if any(not str(todo.get("content") or "").strip() for todo in todos):
        return "every todo must have non-empty content"
    in_progress = sum(todo["status"] == "in_progress" for todo in todos)
    all_completed = all(todo["status"] == "completed" for todo in todos)
    if initial and any(todo["status"] == "completed" for todo in todos):
        return "the initial plan cannot contain completed todos"
    if not all_completed and in_progress != 1:
        return "an unfinished plan must have exactly one in_progress todo"
    if all_completed and in_progress:
        return "a completed plan cannot contain an in_progress todo"
    return None


def _write_required_todos(scope: ToolScope, todos: list[RequiredPlanTodo]) -> StateUpdate:
    state = scope.state
    old_todos = _current_todos(state)
    shape_error = _validate_todo_shape(todos, initial=not old_todos)
    if shape_error:
        return _plan_error(scope.tool_call_id, shape_error)

    old_by_content = {todo["content"]: todo for todo in old_todos}
    if len({todo["content"] for todo in todos}) != len(todos):
        return _plan_error(scope.tool_call_id, "todo content must be unique")
    if any(
        old_todo.get("status") == "completed"
        and (
            index >= len(todos)
            or todos[index]["content"] != old_todo["content"]
            or todos[index]["status"] != "completed"
        )
        for index, old_todo in enumerate(old_todos)
    ):
        return _plan_error(scope.tool_call_id, "completed todos cannot be moved, removed, renamed, or reopened")

    replans = int(state.get("qianzhi_plan_replans") or 0)
    if old_todos and [t["content"] for t in old_todos] != [t["content"] for t in todos]:
        replans += 1
        if replans > 1:
            return _plan_error(scope.tool_call_id, "the structural replan limit of one is exhausted")

    newly_completed = sum(
        todo["status"] == "completed" and old_by_content.get(todo["content"], {}).get("status") != "completed"
        for todo in todos
    )
    evidence_count = sum(
        _is_successful_execution_message(message) for message in _messages_since_last_plan(_run_messages(state))
    )
    if newly_completed > evidence_count:
        return _plan_error(
            scope.tool_call_id,
            "each completed todo requires successful execution evidence since the last plan update",
        )

    return StateUpdate(
        messages=(
            ToolMessage(
                content=f"Updated required plan to {todos}",
                tool_call_id=scope.tool_call_id,
                name="write_todos",
            ),
        ),
        state={"todos": todos, "qianzhi_plan_replans": replans},
    )


async def _awrite_required_todos(arguments: dict[str, Any], scope: ToolScope) -> StateUpdate:
    parsed = RequiredPlanInput.model_validate(arguments)
    return _write_required_todos(scope, parsed.todos)


def _append_system(system_message: Any, addition: str) -> SystemMessage:
    existing = getattr(system_message, "content", None)
    if isinstance(existing, str) and existing:
        return SystemMessage(content=f"{existing}\n\n{addition}")
    if existing is not None and not isinstance(existing, str):
        return SystemMessage(content=[*existing, {"type": "text", "text": f"\n\n{addition}"}])
    return SystemMessage(content=addition)


class RequiredPlanMiddleware(Middleware):
    """Fail-closed Plan-and-Execute contract with ``write_todos`` and ``finish_gate``."""

    name = "required_plan"
    qianzhi_required_plan = True
    harness_layer = "structure"

    def __init__(self, *, max_replans: int = 1) -> None:
        if max_replans != 1:
            raise ValueError("RequiredPlanMiddleware currently fixes max_replans at one")
        self.max_replans = max_replans
        self.tools = (
            HostTool(
                name="write_todos",
                description=_TODO_TOOL_DESCRIPTION,
                args_schema=RequiredPlanInput,
                coroutine=_awrite_required_todos,
            ),
        )

    async def awrap_model_call(self, request: LoopRequest, handler: Callable[[LoopRequest], Awaitable[Any]]) -> Any:
        if not _has_current_plan(request.state):
            visible = [tool for tool in request.tools if getattr(tool, "name", "") == "write_todos"]
            request = request.override(tools=visible)
        sys_msg = _append_system(request.system_message, _PLAN_SYSTEM_PROMPT)
        if request.state.get("qianzhi_resume_replay"):
            sys_msg = _append_system(sys_msg, _RESUME_GUIDANCE)
        return await handler(request.override(system_message=sys_msg))

    def after_model(self, state: dict[str, Any], runtime: Any = None) -> dict[str, Any] | None:
        messages = _run_messages(state)
        last_ai = next((item for item in reversed(messages) if isinstance(item, AIMessage)), None)
        if last_ai is None:
            return None
        calls = list(last_ai.tool_calls or [])
        planning_calls = [call for call in calls if call["name"] == "write_todos"]
        if len(planning_calls) > 1 or (planning_calls and len(calls) > 1):
            return {
                "messages": [
                    ToolMessage(
                        content="Plan contract error: write_todos must be the only tool call in its model turn",
                        tool_call_id=call["id"],
                        name=call["name"],
                        status="error",
                    )
                    for call in calls
                ]
            }
        todos = _current_todos(state)
        if calls and not todos and not planning_calls:
            raise RuntimeError("Plan-and-Execute attempted execution before creating a plan")
        if not calls and not todos:
            raise RuntimeError("Plan-and-Execute cannot finish before creating a plan")
        return None

    def finish_gate(self, state: dict[str, Any]) -> dict[str, Any] | None:
        messages = _run_messages(state)
        todos = _current_todos(state)
        if not todos:
            return None
        if all(todo["status"] == "completed" for todo in todos):
            if not any(_is_successful_execution_message(message) for message in messages):
                raise RuntimeError("Plan-and-Execute cannot finish without execution evidence")
            return None
        if state.get("qianzhi_plan_finish_refusals"):
            raise RuntimeError("Plan-and-Execute cannot finish with incomplete todos")
        return {
            "messages": (HumanMessage(content=_PLAN_GATE_NOTE),),
            "qianzhi_plan_finish_refusals": int(state.get("qianzhi_plan_finish_refusals") or 0) + 1,
        }


_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def extract_structured_output(text: str, schema: type[T]) -> T:
    """Parse JSON (tolerating Markdown fences or surrounding prose) and validate against Pydantic schema."""
    raw = str(text or "").strip()
    candidates: list[str] = [raw]
    for match in _JSON_FENCE_RE.finditer(raw):
        candidates.append(match.group(1).strip())
    for opener, closer in (("{", "}"), ("[", "]")):
        start = raw.find(opener)
        end = raw.rfind(closer)
        if start != -1 and end > start:
            candidates.append(raw[start : end + 1])

    last_error: Exception | None = None
    for candidate in candidates:
        if not candidate:
            continue
        try:
            payload = json.loads(candidate)
            return schema.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
    raise ValueError(f"Failed to parse {schema.__name__}: {last_error}")


class OutputSchemaMiddleware(Middleware):
    """Validate final AIMessage content against a Pydantic schema with bounded auto-repair retries."""

    name = "output_schema_gate"
    harness_layer = "memory"

    def __init__(self, output_schema: type[BaseModel], *, max_repairs: int = 2) -> None:
        self.output_schema = output_schema
        self.max_repairs = max(0, int(max_repairs))

    def finish_gate(self, state: dict[str, Any]) -> dict[str, Any] | None:
        messages = list(state.get("messages") or [])
        last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
        content = str(last_ai.content or "") if last_ai is not None else ""
        try:
            extract_structured_output(content, self.output_schema)
            return None
        except ValueError as err:
            repairs_used = int(state.get("qianzhi_schema_repairs") or 0)
            if repairs_used >= self.max_repairs:
                raise ValueError(
                    f"Structured output failed {self.output_schema.__name__} validation "
                    f"after {self.max_repairs} repairs: {err}"
                ) from err
            schema_json = json.dumps(self.output_schema.model_json_schema(), ensure_ascii=False)
            return {
                "qianzhi_schema_repairs": repairs_used + 1,
                "messages": (
                    HumanMessage(
                        content=(
                            f"SCHEMA-REPAIR ({repairs_used + 1}/{self.max_repairs}): "
                            f"Your response failed {self.output_schema.__name__} validation: {err}. "
                            f"Reply ONLY with valid JSON matching schema: {schema_json}"
                        )
                    ),
                ),
            }


@dataclass(frozen=True)
class VerifyVerdict:
    """Deterministic verifier outcome for ``run_verify_refine``.

    ``ok=True`` accepts the candidate. ``ok=False`` normally requests another
    round; supply a non-empty ``stop_reason`` to terminate unsuccessfully
    without invoking the generator again (for example, a host budget denial).
    """

    ok: bool
    feedback: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    stop_reason: str | None = None

    def __post_init__(self) -> None:
        if self.stop_reason is not None:
            if not isinstance(self.stop_reason, str) or not self.stop_reason.strip():
                raise ValueError("stop_reason must be a non-empty string")
            if self.ok:
                raise ValueError("stop_reason is only valid for an unsuccessful verdict")


@dataclass(frozen=True)
class VerifyRefineResult(Generic[AnyT]):
    """Final result returned by ``run_verify_refine``."""

    ok: bool
    output: AnyT
    rounds: int
    last_feedback: str
    metadata: dict[str, Any] = field(default_factory=dict)
    stop_reason: str | None = None

    @property
    def termination(self) -> Literal["verified", "stopped", "max_rounds"]:
        """Distinguish a verified result from an early stop or exhausted rounds."""
        if self.ok:
            return "verified"
        return "stopped" if self.stop_reason is not None else "max_rounds"


async def run_react(
    *,
    model: ChatModelBase,
    prompt: str,
    tools: Sequence[Any] = (),
    system_prompt: str | None = None,
    checkpointer: Any = None,
    thread_id: str = "react-run",
    profile: ConstraintProfile = "balanced",
    max_steps: int = 12,
    guardrails: GuardrailMiddleware | None = None,
) -> dict[str, Any]:
    """Run Paradigm 1: free ReAct tool loop."""
    store = checkpointer or InMemoryAgentStore()
    extra_mw: list[Middleware] = [guardrails] if guardrails is not None else []
    loop = create_harness_loop(
        model=model,
        tools=tools,
        system_prompt=system_prompt,
        checkpointer=store,
        max_steps=max_steps,
        profile=profile,
        extra_middleware=extra_mw,
    )
    return await loop.ainvoke(
        {"messages": [HumanMessage(content=prompt)]},
        {"configurable": {"thread_id": thread_id}},
    )


async def run_plan_and_execute(
    *,
    model: ChatModelBase,
    prompt: str,
    tools: Sequence[Any],
    system_prompt: str | None = None,
    checkpointer: Any = None,
    thread_id: str = "plan-run",
    profile: ConstraintProfile = "balanced",
    max_steps: int = 16,
) -> dict[str, Any]:
    """Run Paradigm 2: Plan-and-Execute (auto-downgrades to ReAct on ``autonomous`` profile)."""
    cfg = resolve_profile(profile)
    store = checkpointer or InMemoryAgentStore()
    extra_mw: list[Middleware] = [RequiredPlanMiddleware()] if cfg.allow_plan_scaffold else []
    loop = create_harness_loop(
        model=model,
        tools=tools,
        system_prompt=system_prompt,
        checkpointer=store,
        max_steps=max_steps,
        profile=cfg.profile,
        extra_middleware=extra_mw,
    )
    return await loop.ainvoke(
        {"messages": [HumanMessage(content=prompt)]},
        {"configurable": {"thread_id": thread_id}},
    )


async def run_structured_step(
    *,
    model: ChatModelBase,
    prompt: str,
    output_schema: type[T],
    tools: Sequence[Any] = (),
    system_prompt: str | None = None,
    checkpointer: Any = None,
    thread_id: str = "step-run",
    profile: ConstraintProfile = "guarded",
    max_steps: int = 6,
    max_repairs: int | None = None,
) -> T:
    """Run Paradigm 3: bounded structured step with Pydantic validation & auto-repair retries."""
    cfg = resolve_profile(profile)
    repairs = cfg.default_max_repairs if max_repairs is None else max_repairs
    store = checkpointer or InMemoryAgentStore()
    schema_json = json.dumps(output_schema.model_json_schema(), ensure_ascii=False)
    contract = (
        f"## Structured Output Contract\n"
        f"Respond ONLY with valid JSON matching `{output_schema.__name__}`:\n{schema_json}"
    )
    full_system = f"{system_prompt}\n\n{contract}" if system_prompt else contract
    loop = create_harness_loop(
        model=model,
        tools=tools,
        system_prompt=full_system,
        checkpointer=store,
        max_steps=max_steps,
        profile=cfg.profile,
        extra_middleware=[OutputSchemaMiddleware(output_schema, max_repairs=repairs)],
    )
    final = await loop.ainvoke(
        {"messages": [HumanMessage(content=prompt)]},
        {"configurable": {"thread_id": thread_id}},
    )
    last_ai = next((m for m in reversed(final.get("messages") or []) if isinstance(m, AIMessage)), None)
    return extract_structured_output(str(last_ai.content or "") if last_ai else "", output_schema)


async def run_verify_refine(
    *,
    generator: Callable[[int, str | None], Awaitable[AnyT]],
    verifier: Callable[[AnyT], VerifyVerdict | Awaitable[VerifyVerdict]],
    max_rounds: int = 3,
) -> VerifyRefineResult[AnyT]:
    """Generate, verify and refine, with explicit unsuccessful early termination.

    An unsuccessful verdict with a stop reason returns that round's candidate,
    feedback and metadata immediately. It is not a successful verification and
    no additional generation or verification is attempted.
    """
    if max_rounds < 1:
        raise ValueError("max_rounds must be >= 1")
    feedback: str | None = None
    last_verdict = VerifyVerdict(ok=False)
    candidate: Any = None
    for round_idx in range(1, max_rounds + 1):
        candidate = await generator(round_idx, feedback)
        verdict = verifier(candidate)
        if inspect.isawaitable(verdict):
            verdict = await verdict
        last_verdict = verdict
        stop_reason = getattr(verdict, "stop_reason", None)
        if stop_reason is not None and (
            verdict.ok or not isinstance(stop_reason, str) or not stop_reason.strip()
        ):
            raise ValueError("stop_reason requires an unsuccessful verdict and a non-empty string")
        if verdict.ok or stop_reason is not None:
            return VerifyRefineResult(
                ok=bool(verdict.ok),
                output=candidate,
                rounds=round_idx,
                last_feedback=verdict.feedback,
                metadata=dict(verdict.metadata),
                stop_reason=stop_reason,
            )
        feedback = verdict.feedback
    return VerifyRefineResult(
        ok=False,
        output=candidate,
        rounds=max_rounds,
        last_feedback=last_verdict.feedback,
        metadata=dict(last_verdict.metadata),
    )
