"""快照与挂起存储（Phase 5 自研，零上游依赖）。

自研线性循环（``engine/loop.py``）的状态持久化与审批挂起都落在这里。表有两张，
都属运行时 schema，由 ``setup()`` 幂等自建（Alembic 只管 public schema，与
``agent_tool_executions`` 等兄弟表同一口径）：

* ``agent_graph_snapshots``——每个执行步一条：``state_json``（消息 + 计数通道）、
  ``next_step``（中断时指向待执行的节点）、``step``、``schema_version``。
  ``schema_version`` 进行内 payload，格式破坏性变更时 +1，读取端按版本迁移。
* ``agent_pending_approvals``——审批挂起：``payload_json``（含 ``call_id`` /
  ``approval_key``）与 ``decision_json``（人工决定，未决定为 NULL）。

双写期的结局（2026-11-17）：上游 saver 与双写包装整体移除。原计划的「观察一个
发版周期」提前结束，依据是 v2.7.1 从未部署生产、零存量生产会话，旧表里只有
本地灰度栈的测试线程——不存在迁移风险。旧表（``checkpoints`` 等）留在库里但
不再读写，可择期清理。
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from qianzhi_harness.engine.approvals import (
    ApprovalError, ApprovalRecoveryRequired, ApprovalResume, build_resume, prepare_pending, validate_decisions,
)
from qianzhi_harness.engine.messages import message_from_snapshot

__all__ = [
    "InMemoryAgentStore",
    "QianzhiAgentStore",
    "SNAPSHOT_SCHEMA_VERSION",
    "StoredSnapshot",
]

SNAPSHOT_SCHEMA_VERSION = 2


@dataclass
class StoredSnapshot:
    """一次 ``load`` 的结果：完整状态 + 待执行的节点。"""

    thread_id: str
    checkpoint_id: str
    state: dict[str, Any]
    next_step: str | None
    step: int
    created_at: str | None = None


def _state_payload(state: dict[str, Any]) -> dict[str, Any]:
    """状态 = 消息（结构化序列化）+ 其余 JSON 通道（计数/todos/binding 等）。"""
    state = dict(state)
    messages = state.pop("messages", [])
    return {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "messages": [item.to_snapshot() for item in messages],
        "state": state,
    }


# ---------------------------------------------------------------------------
# 快照 payload 版本迁移链（18/FR-8，借鉴 LangGraph serializer 的版本头做法，
# 只取模式不取码）：payload 携带 schema_version，读端维护 {vN→vN+1} converter
# 链逐级升级后使用（懒升级——内存形态即新版本，写路径自然落新版本）；
# 高于当前版本的快照 fail-closed 拒读并给出运维动作。
# 约定：converter 必须是纯函数（payload in → payload out），禁止带 IO；
# 首个真实 converter 在 v3 形态出现时登记，v1→v2 的历史迁移作为机制演练样本。
# ---------------------------------------------------------------------------

SnapshotConverter = Callable[[dict[str, Any]], dict[str, Any]]

#: {源版本: 升级到 源版本+1 的 converter}；断号即拒绝（不允许跨代跳迁）。
SNAPSHOT_VERSION_CONVERTERS: dict[int, SnapshotConverter] = {
    # 演练样本（v1→v2）：v1 的消息平铺在 state 内、无独立 messages 通道。
    # 该形态从未在生产落库（v1 表结构未部署过），仅用于验证迁移链机制本身。
    1: lambda payload: {
        "schema_version": 2,
        "messages": (payload.get("state") or {}).get("messages") or [],
        "state": {key: value for key, value in (payload.get("state") or {}).items()},
    },
}


def _upgrade_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """把 payload 逐级迁移到当前版本；断号/越版 fail-closed 并给出运维动作。"""
    version = int(payload.get("schema_version") or 0)
    if version > SNAPSHOT_SCHEMA_VERSION:
        raise ValueError(
            f"Snapshot schema_version {version} is newer than this build ({SNAPSHOT_SCHEMA_VERSION}); "
            "refusing to read a snapshot written by a newer kernel. "
            "Operator action: roll back to the image that wrote it, or run the offline migrator."
        )
    while version < SNAPSHOT_SCHEMA_VERSION:
        converter = SNAPSHOT_VERSION_CONVERTERS.get(version)
        if converter is None:
            raise ValueError(
                f"No snapshot converter registered for schema_version {version} -> {version + 1}; "
                f"snapshot cannot cross a missing generation (current={SNAPSHOT_SCHEMA_VERSION}). "
                "Operator action: restore the converter chain documented in AGENT_KERNEL_STABILITY_ROADMAP.md (FR-8)."
            )
        payload = converter(payload)
        upgraded = int(payload.get("schema_version") or 0)
        if upgraded != version + 1:
            raise ValueError(
                f"Snapshot converter for version {version} must emit version {version + 1}, got {upgraded}"
            )
        version = upgraded
    return payload


def _state_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    payload = _upgrade_payload(payload)
    messages = [message_from_snapshot(item) for item in payload.get("messages") or []]
    state = dict(payload.get("state") or {})
    state["messages"] = messages
    return state


def _json_safe(value: Any) -> bool:
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return False
    return True


def _as_obj(value: Any) -> Any:
    """psycopg dict_row 会把 jsonb 列解析成 dict；兼容文本与已解析两种形态。"""
    return json.loads(value) if isinstance(value, (str, bytes, bytearray)) else value


class QianzhiAgentStore:
    """PostgreSQL 实现（psycopg 异步连接，search_path 决定 schema）。"""

    def __init__(self, connection) -> None:
        self._connection = connection

    async def setup(self) -> None:
        # Phase 5 收口后表结构改为 additive：快照历史承载会话回退（02/FR-1）与
        # 时间旅行（19/FR-5），不能随部署 DROP。形状不符（Phase 2 旧表）才重建。
        await self._connection.execute(
            "CREATE TABLE IF NOT EXISTS agent_graph_snapshots ("
            "thread_id text NOT NULL, checkpoint_id text NOT NULL, "
            "step bigint NOT NULL, next_step text, schema_version integer NOT NULL, "
            "state_json jsonb NOT NULL, created_at timestamptz NOT NULL DEFAULT now(), "
            "PRIMARY KEY (thread_id, checkpoint_id))"
        )
        column = await (
            await self._connection.execute(
                "SELECT 1 FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND table_name = 'agent_graph_snapshots' AND column_name = 'state_json'"
            )
        ).fetchone()
        if column is None:
            raise ApprovalRecoveryRequired("Legacy PostgreSQL snapshot schema requires explicit migration; no data dropped")
        await self._connection.execute(
            "CREATE INDEX IF NOT EXISTS ix_agent_graph_snapshots_thread_step "
            "ON agent_graph_snapshots (thread_id, step DESC, checkpoint_id DESC)"
        )
        # 线程最新态指针（02/FR-1 回退）：latest 不再由 (step, checkpoint_id) 序决定，
        # 回拨/正常推进都显式写指针；历史行全保留，回退可再撤销。
        await self._connection.execute(
            "CREATE TABLE IF NOT EXISTS agent_thread_latest ("
            "thread_id text PRIMARY KEY, checkpoint_id text NOT NULL, "
            "updated_at timestamptz NOT NULL DEFAULT now())"
        )
        await self._connection.execute(
            "CREATE TABLE IF NOT EXISTS agent_pending_approvals ("
            "thread_id text NOT NULL, call_id text NOT NULL, payload_json jsonb NOT NULL, "
            "decision_json jsonb, created_at timestamptz NOT NULL DEFAULT now(), "
            "decided_at timestamptz, PRIMARY KEY (thread_id, call_id))"
        )
        await self._connection.execute(
            "CREATE TABLE IF NOT EXISTS agent_approval_rounds ("
            "thread_id text PRIMARY KEY, checkpoint_id text NOT NULL, "
            "phase text NOT NULL CHECK(phase IN ('waiting','claimed')))"
        )

    async def save_snapshot(
        self,
        thread_id: str,
        state: dict[str, Any],
        *,
        next_step: str | None,
        step: int,
    ) -> str:
        checkpoint_id = uuid.uuid4().hex
        await self._connection.execute(
            "INSERT INTO agent_graph_snapshots "
            "(thread_id, checkpoint_id, step, next_step, schema_version, state_json) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (
                thread_id,
                checkpoint_id,
                step,
                next_step,
                SNAPSHOT_SCHEMA_VERSION,
                json.dumps(_state_payload(state), ensure_ascii=False),
            ),
        )
        await self._set_latest_pointer(thread_id, checkpoint_id)
        return checkpoint_id

    async def _set_latest_pointer(self, thread_id: str, checkpoint_id: str) -> None:
        await self._connection.execute(
            "INSERT INTO agent_thread_latest (thread_id, checkpoint_id, updated_at) "
            "VALUES (%s, %s, now()) ON CONFLICT (thread_id) DO UPDATE SET "
            "checkpoint_id = EXCLUDED.checkpoint_id, updated_at = now()",
            (thread_id, checkpoint_id),
        )

    async def load_latest(self, thread_id: str) -> StoredSnapshot | None:
        pointer = await (
            await self._connection.execute(
                "SELECT checkpoint_id FROM agent_thread_latest WHERE thread_id = %s",
                (thread_id,),
            )
        ).fetchone()
        if pointer is not None:
            snapshot = await self._load_by_checkpoint(thread_id, pointer["checkpoint_id"])
            if snapshot is not None:
                return snapshot
            # 指针悬空（行被外部清理）：自愈回退到 step 序，不让线程永久失联
        return await self._load_by_checkpoint(thread_id, None)

    async def rewind_latest_to(self, thread_id: str, checkpoint_id: str) -> StoredSnapshot:
        """会话回退（02/FR-1）：把线程最新态指针回拨到指定历史快照。

        历史行全保留（回退可再撤销）；后续 save_snapshot 会把指针推回新快照。
        目标快照不存在抛 ValueError（fail-closed，不静默落到别的时点）。
        """
        snapshot = await self._load_by_checkpoint(thread_id, checkpoint_id)
        if snapshot is None:
            raise ValueError(f"Rewind target snapshot not found: thread={thread_id} checkpoint={checkpoint_id}")
        await self._set_latest_pointer(thread_id, checkpoint_id)
        return snapshot

    async def latest_snapshot_before(self, thread_id: str, cutoff) -> StoredSnapshot | None:
        """cutoff 时刻之前的最后一个快照（会话回退的时点对齐：消息与快照同库同钟）。"""
        row = await (
            await self._connection.execute(
                "SELECT thread_id, checkpoint_id, step, next_step, state_json, created_at "
                "FROM agent_graph_snapshots WHERE thread_id = %s AND created_at < %s "
                "ORDER BY created_at DESC, step DESC, checkpoint_id DESC LIMIT 1",
                (thread_id, cutoff),
            )
        ).fetchone()
        if row is None:
            return None
        return StoredSnapshot(
            thread_id=row["thread_id"],
            checkpoint_id=row["checkpoint_id"],
            state=_state_from_payload(row["state_json"]),
            next_step=row["next_step"],
            step=int(row["step"]),
            created_at=str(row["created_at"]) if row["created_at"] else None,
        )

    async def load_snapshot(self, thread_id: str, checkpoint_id: str) -> StoredSnapshot | None:
        """按可寻址 id 加载单个快照（19/FR-5 时间旅行回放的读取入口）。"""
        return await self._load_by_checkpoint(thread_id, checkpoint_id)

    async def _load_by_checkpoint(self, thread_id: str, checkpoint_id: str | None) -> StoredSnapshot | None:
        if checkpoint_id is None:
            query = (
                "SELECT thread_id, checkpoint_id, step, next_step, state_json, created_at "
                "FROM agent_graph_snapshots WHERE thread_id = %s "
                "ORDER BY step DESC, checkpoint_id DESC LIMIT 1"
            )
            params: tuple = (thread_id,)
        else:
            query = (
                "SELECT thread_id, checkpoint_id, step, next_step, state_json, created_at "
                "FROM agent_graph_snapshots WHERE thread_id = %s AND checkpoint_id = %s"
            )
            params = (thread_id, checkpoint_id)
        row = await (await self._connection.execute(query, params)).fetchone()
        if row is None:
            return None
        return StoredSnapshot(
            thread_id=row["thread_id"],
            checkpoint_id=row["checkpoint_id"],
            state=_state_from_payload(row["state_json"]),
            next_step=row["next_step"],
            step=int(row["step"]),
            created_at=str(row["created_at"]) if row["created_at"] else None,
        )

    async def list_snapshots(self, thread_id: str, *, limit: int = 200) -> list[StoredSnapshot]:
        rows = await (
            await self._connection.execute(
                "SELECT thread_id, checkpoint_id, step, next_step, state_json, created_at "
                "FROM agent_graph_snapshots WHERE thread_id = %s "
                "ORDER BY step DESC, checkpoint_id DESC LIMIT %s",
                (thread_id, limit),
            )
        ).fetchall()
        return [
            StoredSnapshot(
                thread_id=row["thread_id"],
                checkpoint_id=row["checkpoint_id"],
                state=_state_from_payload(row["state_json"]),
                next_step=row["next_step"],
                step=int(row["step"]),
                created_at=str(row["created_at"]) if row["created_at"] else None,
            )
            for row in rows
        ]

    async def delete_thread(self, thread_id: str) -> None:
        await self._connection.execute(
            "DELETE FROM agent_graph_snapshots WHERE thread_id = %s", (thread_id,)
        )
        await self._connection.execute(
            "DELETE FROM agent_thread_latest WHERE thread_id = %s", (thread_id,)
        )
        await self._connection.execute(
            "DELETE FROM agent_pending_approvals WHERE thread_id = %s", (thread_id,)
        )
        await self._connection.execute(
            "DELETE FROM agent_approval_rounds WHERE thread_id = %s", (thread_id,)
        )

    # ── 审批挂起 ────────────────────────────────────────────────────────

    def _require_strict_connection(self) -> None:
        # The host must lend one dedicated idle autocommit psycopg connection
        # per active run. Otherwise transaction() can be only a savepoint of
        # unrelated work, allowing dispatch before a durable approval claim.
        if getattr(self._connection, "autocommit", None) is not True or int(
            getattr(getattr(self._connection, "info", None), "transaction_status", -1)
        ) != 0:
            raise ApprovalRecoveryRequired("Strict PostgreSQL approval requires a dedicated idle autocommit connection")

    async def approval_state(self, thread_id: str) -> str | None:
        row = await (await self._connection.execute(
            "SELECT phase FROM agent_approval_rounds WHERE thread_id=%s", (thread_id,),
        )).fetchone()
        if row is not None:
            return str(row["phase"])
        row = await (await self._connection.execute(
            "SELECT 1 FROM agent_pending_approvals WHERE thread_id=%s LIMIT 1", (thread_id,),
        )).fetchone()
        return "legacy" if row is not None else None

    async def _approval_latest(self, thread_id: str) -> Any:
        return await (await self._connection.execute(
            "SELECT checkpoint_id FROM agent_thread_latest WHERE thread_id=%s FOR UPDATE", (thread_id,),
        )).fetchone()

    async def _approval_round(self, thread_id: str) -> Any:
        return await (await self._connection.execute(
            "SELECT checkpoint_id,phase FROM agent_approval_rounds WHERE thread_id=%s FOR UPDATE", (thread_id,),
        )).fetchone()

    async def save_approval_checkpoint(
        self, thread_id: str, state: dict[str, Any], *,
        payloads: list[dict[str, Any]], step: int, expected_checkpoint_id: str | None,
    ) -> tuple[dict[str, Any], ...]:
        pending = prepare_pending(payloads)
        self._require_strict_connection()
        checkpoint_id = uuid.uuid4().hex
        payload = json.dumps(_state_payload(state), ensure_ascii=False, allow_nan=False)
        async with self._connection.transaction():
            latest = await self._approval_latest(thread_id)
            if latest is None or latest["checkpoint_id"] != expected_checkpoint_id:
                raise ApprovalError("Approval suspension checkpoint is stale")
            active = await self._approval_round(thread_id)
            if active is not None and (active["checkpoint_id"] != expected_checkpoint_id or active["phase"] != "claimed"):
                raise ApprovalRecoveryRequired("Do not replace an active approval round")
            if active is None:
                old = await (await self._connection.execute(
                    "SELECT 1 FROM agent_pending_approvals WHERE thread_id=%s LIMIT 1", (thread_id,),
                )).fetchone()
                if old is not None:
                    raise ApprovalRecoveryRequired("Legacy approval rows need explicit host reconciliation")
            await self._connection.execute(
                "INSERT INTO agent_graph_snapshots(thread_id,checkpoint_id,step,next_step,schema_version,state_json) "
                "VALUES(%s,%s,%s,'tools',%s,%s)", (thread_id,checkpoint_id,step,SNAPSHOT_SCHEMA_VERSION,payload),
            )
            await self._set_latest_pointer(thread_id,checkpoint_id)
            await self._connection.execute("DELETE FROM agent_pending_approvals WHERE thread_id=%s", (thread_id,))
            for key,item in pending.items():
                await self._connection.execute(
                    "INSERT INTO agent_pending_approvals(thread_id,call_id,payload_json) VALUES(%s,%s,%s)",
                    (thread_id,key,json.dumps(item,ensure_ascii=False)),
                )
            await self._connection.execute(
                "INSERT INTO agent_approval_rounds(thread_id,checkpoint_id,phase) VALUES(%s,%s,'waiting') "
                "ON CONFLICT(thread_id) DO UPDATE SET checkpoint_id=EXCLUDED.checkpoint_id,phase='waiting'",
                (thread_id,checkpoint_id),
            )
        return tuple(pending.values())

    async def consume_approval_decisions(
        self,thread_id: str,checkpoint_id: str,decisions: dict[str, dict[str, Any]],
    ) -> ApprovalResume:
        self._require_strict_connection()
        async with self._connection.transaction():
            latest = await self._approval_latest(thread_id)
            active = await self._approval_round(thread_id)
            if latest is None or active is None or latest["checkpoint_id"] != checkpoint_id or active["checkpoint_id"] != checkpoint_id:
                raise ApprovalError("No matching current approval checkpoint")
            if active["phase"] != "waiting":
                raise ApprovalRecoveryRequired("Approval round already claimed; no automatic replay")
            rows = await (await self._connection.execute(
                "SELECT call_id,payload_json,decision_json FROM agent_pending_approvals WHERE thread_id=%s",
                (thread_id,),
            )).fetchall()
            payloads = {row["call_id"]: _as_obj(row["payload_json"]) for row in rows}
            accepted = {row["call_id"]: _as_obj(row["decision_json"]) for row in rows if row["decision_json"] is not None}
            validated = validate_decisions(payloads,accepted,decisions)
            for call_id,decision in validated.items():
                await self._connection.execute(
                    "UPDATE agent_pending_approvals SET decision_json=%s,decided_at=now() "
                    "WHERE thread_id=%s AND call_id=%s AND decision_json IS NULL",
                    (json.dumps(decision,ensure_ascii=False),thread_id,call_id),
                )
            outcome = build_resume(payloads,{**accepted,**validated})
            if not outcome.remaining:
                await self._connection.execute(
                    "UPDATE agent_approval_rounds SET phase='claimed' WHERE thread_id=%s AND phase='waiting'",
                    (thread_id,),
                )
        return outcome

    async def save_pending_approval(self, thread_id: str, payload: dict[str, Any]) -> None:
        call_id = str(payload.get("call_id") or "")
        if not call_id:
            raise ValueError("Pending approval payload requires call_id")
        # 挂起表是队列，不是审计：同 call_id 的新挂起（崩溃重放重走审批闸门）必须
        # 使上一轮的旧决定失效——曾只覆盖 payload_json、保留 decision_json，导致
        # load_pending_approvals（只认 decision IS NULL）看不到新挂起，恢复方拿到
        # 空 pending 直接 ValueError（2026-11-17 真实 PG 门禁实测暴露）。
        await self._connection.execute(
            "INSERT INTO agent_pending_approvals (thread_id, call_id, payload_json) "
            "VALUES (%s, %s, %s) ON CONFLICT (thread_id, call_id) DO UPDATE SET "
            "payload_json = EXCLUDED.payload_json, decision_json = NULL, decided_at = NULL",
            (thread_id, call_id, json.dumps(payload, ensure_ascii=False)),
        )

    async def load_pending_approvals(self, thread_id: str) -> dict[str, dict[str, Any]]:
        rows = await (
            await self._connection.execute(
                "SELECT call_id, payload_json, decision_json FROM agent_pending_approvals "
                "WHERE thread_id = %s AND decision_json IS NULL",
                (thread_id,),
            )
        ).fetchall()
        return {
            row["call_id"]: _as_obj(row["payload_json"]) or {} for row in rows
        }

    async def record_decisions(self, thread_id: str, decisions: dict[str, dict[str, Any]]) -> None:
        raise ApprovalError("Use AgentLoop resume with approval tokens; raw decision recording is disabled")

    async def clear_pending_approvals(self, thread_id: str) -> None:
        async with self._connection.transaction():
            await self._approval_latest(thread_id)
            await self._connection.execute(
                "DELETE FROM agent_pending_approvals WHERE thread_id=%s", (thread_id,),
            )
            await self._connection.execute(
                "DELETE FROM agent_approval_rounds WHERE thread_id=%s", (thread_id,),
            )

    async def delete_undecided_approvals(self, thread_id: str) -> None:
        """Legacy cleanup is not a valid way to discard an active strict round."""
        state = await self.approval_state(thread_id)
        if state in ("waiting", "claimed"):
            raise ApprovalRecoveryRequired("Cannot discard pending requests in a strict approval round")
        await self._connection.execute(
            "DELETE FROM agent_pending_approvals WHERE thread_id = %s AND decision_json IS NULL",
            (thread_id,),
        )


class InMemoryAgentStore:
    """进程内实现：一次性运行与测试用，不提供跨进程恢复。"""

    def __init__(self) -> None:
        self.snapshots: dict[str, list[StoredSnapshot]] = {}
        self.pending: dict[str, dict[str, dict[str, Any]]] = {}
        self.latest_pointer: dict[str, str] = {}
        self.approval_rounds: dict[str, tuple[str, str]] = {}
        self.approval_decisions: dict[str, dict[str, dict[str, Any]]] = {}

    async def setup(self) -> None:
        return None

    async def save_snapshot(
        self,
        thread_id: str,
        state: dict[str, Any],
        *,
        next_step: str | None,
        step: int,
    ) -> str:
        checkpoint_id = uuid.uuid4().hex
        self.snapshots.setdefault(thread_id, []).append(
            StoredSnapshot(
                thread_id=thread_id,
                checkpoint_id=checkpoint_id,
                state=dict(state),
                next_step=next_step,
                step=step,
            )
        )
        self.latest_pointer[thread_id] = checkpoint_id
        return checkpoint_id

    async def load_latest(self, thread_id: str) -> StoredSnapshot | None:
        rows = self.snapshots.get(thread_id)
        pointer = self.latest_pointer.get(thread_id)
        if pointer is not None:
            for row in reversed(rows or []):
                if row.checkpoint_id == pointer:
                    return row
        return rows[-1] if rows else None

    async def rewind_latest_to(self, thread_id: str, checkpoint_id: str) -> StoredSnapshot:
        """会话回退（02/FR-1）：指针回拨到指定历史快照，语义与 PG 实现一致。"""
        for row in reversed(self.snapshots.get(thread_id, [])):
            if row.checkpoint_id == checkpoint_id:
                self.latest_pointer[thread_id] = checkpoint_id
                return row
        raise ValueError(f"Rewind target snapshot not found: thread={thread_id} checkpoint={checkpoint_id}")

    async def load_snapshot(self, thread_id: str, checkpoint_id: str) -> StoredSnapshot | None:
        """按可寻址 id 加载快照（19/FR-5 时间旅行回放读取入口）。"""
        for row in reversed(self.snapshots.get(thread_id, [])):
            if row.checkpoint_id == checkpoint_id:
                return row
        return None

    async def latest_snapshot_before(self, thread_id: str, cutoff) -> StoredSnapshot | None:
        """cutoff（ISO 字符串）之前的最后一个快照；无 created_at 的行视为最旧。"""
        rows = [
            row
            for row in self.snapshots.get(thread_id, [])
            if row.created_at is None or str(row.created_at) < str(cutoff)
        ]
        if not rows:
            return None
        return rows[-1]

    async def list_snapshots(self, thread_id: str, *, limit: int = 200) -> list[StoredSnapshot]:
        return list(reversed(self.snapshots.get(thread_id, [])[-limit:]))

    async def delete_thread(self, thread_id: str) -> None:
        self.snapshots.pop(thread_id, None)
        self.pending.pop(thread_id, None)
        self.latest_pointer.pop(thread_id, None)
        self.approval_rounds.pop(thread_id, None)
        self.approval_decisions.pop(thread_id, None)

    async def approval_state(self, thread_id: str) -> str | None:
        row = self.approval_rounds.get(thread_id)
        if row is not None:
            return row[1]
        return "legacy" if self.pending.get(thread_id) else None

    async def save_approval_checkpoint(
        self, thread_id: str, state: dict[str, Any], *,
        payloads: list[dict[str, Any]], step: int, expected_checkpoint_id: str | None,
    ) -> tuple[dict[str, Any], ...]:
        pending = prepare_pending(payloads)
        if expected_checkpoint_id is None or self.latest_pointer.get(thread_id) != expected_checkpoint_id:
            raise ApprovalError("Approval suspension checkpoint is stale")
        active = self.approval_rounds.get(thread_id)
        if active is not None and active != (expected_checkpoint_id,"claimed"):
            raise ApprovalRecoveryRequired("Do not replace an active approval round")
        if active is None and self.pending.get(thread_id):
            raise ApprovalRecoveryRequired("Legacy approval rows need explicit host reconciliation")
        checkpoint_id = await self.save_snapshot(thread_id,state,next_step="tools",step=step)
        self.pending[thread_id] = pending
        self.approval_decisions[thread_id] = {}
        self.approval_rounds[thread_id] = (checkpoint_id,"waiting")
        return tuple(json.loads(json.dumps(item)) for item in pending.values())

    async def consume_approval_decisions(
        self, thread_id: str, checkpoint_id: str, decisions: dict[str, dict[str, Any]],
    ) -> ApprovalResume:
        row = self.approval_rounds.get(thread_id)
        if row is None or row[0] != checkpoint_id or self.latest_pointer.get(thread_id) != checkpoint_id:
            raise ApprovalError("No matching current approval checkpoint")
        if row[1] != "waiting":
            raise ApprovalRecoveryRequired("Approval round already claimed; no automatic replay")
        payloads = self.pending.get(thread_id,{})
        accepted = self.approval_decisions.get(thread_id,{})
        validated=validate_decisions(payloads,accepted,decisions)
        complete={**accepted,**validated}
        outcome=build_resume(payloads,complete)
        self.approval_decisions[thread_id]=complete
        if not outcome.remaining:
            self.approval_rounds[thread_id]=(checkpoint_id,"claimed")
        return outcome

    async def save_pending_approval(self, thread_id: str, payload: dict[str, Any]) -> None:
        call_id = str(payload.get("call_id") or "")
        if not call_id:
            raise ValueError("Pending approval payload requires call_id")
        self.pending.setdefault(thread_id, {})[call_id] = dict(payload)

    async def load_pending_approvals(self, thread_id: str) -> dict[str, dict[str, Any]]:
        accepted = self.approval_decisions.get(thread_id, {})
        return {call_id: json.loads(json.dumps(payload))
                for call_id,payload in self.pending.get(thread_id,{}).items() if call_id not in accepted}

    async def record_decisions(self, thread_id: str, decisions: dict[str, dict[str, Any]]) -> None:
        raise ApprovalError("Use AgentLoop resume with approval tokens; raw decision recording is disabled")

    async def clear_pending_approvals(self, thread_id: str) -> None:
        self.pending.pop(thread_id, None)
        self.approval_rounds.pop(thread_id, None)
        self.approval_decisions.pop(thread_id, None)

    async def delete_undecided_approvals(self, thread_id: str) -> None:
        """只清未决挂起（02/FR-1 回退联动），已决行保留——与 PG 实现口径一致。"""
        if thread_id in self.approval_rounds:
            raise ApprovalRecoveryRequired("Cannot discard pending requests in a strict approval round")
        pending = self.pending.get(thread_id)
        if pending:
            self.pending[thread_id] = {
                call_id: payload
                for call_id, payload in pending.items()
                if isinstance(payload, dict) and "decision" in payload
            }


# 历史别名：兼容 Phase 2 双写期的调用写法（现在指向自研内存实现）。
InMemoryCheckpointStore = InMemoryAgentStore
