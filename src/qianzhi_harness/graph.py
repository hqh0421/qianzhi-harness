"""State graph with bounded fork/join and explicit, fail-closed checkpoint boundaries.

Nodes run in order and may call the existing Agent API; this module does not
implement an LLM loop. Only successful node transitions commit their state.
An in-flight checkpoint means an operation may have occurred: the graph never
automatically replays it, even after a restart. Operators must reconcile it
outside this SDK. A host must version the definition whenever node semantics
change, and supply an authorization boundary for access to the store.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import sqlite3
import threading
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Generic, Literal, Protocol, TypeVar

__all__ = [
    "END", "ConditionalRoute", "GraphBudgetExceeded", "GraphCheckpoint",
    "GraphConflictError", "GraphError", "GraphJoinError", "GraphRecoveryRequired",
    "GraphStore", "InMemoryGraphStore", "ParallelStage", "SqliteGraphStore", "StateGraph",
]

END = "__end__"
StateT = TypeVar("StateT", bound=Mapping[str, Any])
Status = Literal["ready", "in_flight", "completed"]
_MAX_STATE_BYTES = 2 * 1024 * 1024


class GraphError(RuntimeError):
    pass


class GraphConflictError(GraphError):
    """Duplicate run ID or stale revision; no dispatch is authorized."""


class GraphRecoveryRequired(GraphError):
    """The last dispatched node lacks a committed outcome; do not replay."""


class GraphBudgetExceeded(GraphError):
    """The persistent maximum step count prevents further dispatch."""


class GraphJoinError(GraphError):
    """A parallel stage failed; no partial state was committed or returned."""


def _name(value: str, *, allow_end: bool = False) -> str:
    if not isinstance(value, str) or not value or len(value) > 128 or (not allow_end and value == END):
        raise ValueError("Invalid graph identifier")
    return value


def _json_value(value: Any, depth: int = 0) -> None:
    if depth > 64:
        raise ValueError("Graph state nesting exceeds 64")
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is list:
        for item in value:
            _json_value(item, depth + 1)
        return
    if type(value) is dict and all(type(k) is str for k in value):
        for item in value.values():
            _json_value(item, depth + 1)
        return
    raise ValueError("Graph state must contain only finite JSON values and string object keys")


def _copy_state(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("Graph state and node updates must be mappings")
    result = dict(value)
    _json_value(result)
    encoded = json.dumps(result, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) > _MAX_STATE_BYTES:
        raise ValueError("Graph state exceeds 2 MiB")
    return json.loads(encoded)


@dataclass(frozen=True)
class GraphCheckpoint:
    run_id: str
    definition: str
    revision: int
    status: Status
    next_node: str
    completed_steps: int
    max_steps: int
    state: dict[str, Any]

    def clone(self) -> GraphCheckpoint:
        return replace(self, state=_copy_state(self.state))


class GraphStore(Protocol):
    """Atomic create/CAS contract. Stores must not return shared mutable state."""

    def create(self, checkpoint: GraphCheckpoint) -> None: ...
    def load(self, run_id: str) -> GraphCheckpoint | None: ...
    def compare_and_swap(self, checkpoint: GraphCheckpoint, *, expected_revision: int) -> None: ...


def _validate_cas(checkpoint: GraphCheckpoint, expected_revision: int) -> None:
    if type(expected_revision) is not int or expected_revision < 0 or checkpoint.revision != expected_revision + 1:
        raise ValueError("CAS requires next revision")


class InMemoryGraphStore:
    """Thread-safe, process-local checkpoint store; not durable across restart."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: dict[str, GraphCheckpoint] = {}

    def create(self, checkpoint: GraphCheckpoint) -> None:
        if checkpoint.revision != 0:
            raise ValueError("Initial checkpoint revision must be zero")
        candidate = checkpoint.clone()
        with self._lock:
            if checkpoint.run_id in self._records:
                raise GraphConflictError("Run already exists")
            self._records[checkpoint.run_id] = candidate

    def load(self, run_id: str) -> GraphCheckpoint | None:
        with self._lock:
            value = self._records.get(run_id)
            return value.clone() if value is not None else None

    def compare_and_swap(self, checkpoint: GraphCheckpoint, *, expected_revision: int) -> None:
        _validate_cas(checkpoint, expected_revision)
        candidate = checkpoint.clone()
        with self._lock:
            previous = self._records.get(checkpoint.run_id)
            if previous is None or previous.revision != expected_revision:
                raise GraphConflictError("Stale checkpoint revision")
            self._records[checkpoint.run_id] = candidate


class SqliteGraphStore:
    """Durable local SQLite store using atomic insert and revision-CAS updates.

    Small synchronous transactions are intentionally bounded by a finite
    SQLite lock timeout. The caller owns filesystem access and backups.
    This is not a distributed scheduler, and external effects are not
    transactionally coupled to its database.
    """

    def __init__(self, path: str | Path, *, timeout: float = 2.0) -> None:
        if str(path) == ":memory:" or not isinstance(timeout, (int, float)) or not 0 < timeout <= 30:
            raise ValueError("Provide a SQLite file and timeout in (0, 30]")
        self.path = Path(path).resolve()
        self.timeout = timeout
        with self._connect() as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS harness_state_graph_runs (
                    run_id TEXT PRIMARY KEY,
                    revision INTEGER NOT NULL,
                    payload TEXT NOT NULL
                )
            """)

    def _connect(self):
        # Ensure connections are closed after each operation, including errors.
        from contextlib import contextmanager

        @contextmanager
        def connection():
            db = sqlite3.connect(self.path, timeout=self.timeout)
            try:
                with db:
                    yield db
            finally:
                db.close()

        return connection()

    @staticmethod
    def _encode(checkpoint: GraphCheckpoint) -> str:
        return json.dumps({
            "run_id": checkpoint.run_id, "definition": checkpoint.definition,
            "revision": checkpoint.revision, "status": checkpoint.status,
            "next_node": checkpoint.next_node, "completed_steps": checkpoint.completed_steps,
            "max_steps": checkpoint.max_steps, "state": _copy_state(checkpoint.state),
        }, allow_nan=False, ensure_ascii=False, separators=(",", ":"))

    def create(self, checkpoint: GraphCheckpoint) -> None:
        if checkpoint.revision != 0:
            raise ValueError("Initial checkpoint revision must be zero")
        try:
            with self._connect() as db:
                db.execute("INSERT INTO harness_state_graph_runs VALUES (?, ?, ?)",
                           (checkpoint.run_id, checkpoint.revision, self._encode(checkpoint)))
        except sqlite3.IntegrityError as exc:
            raise GraphConflictError("Run already exists") from exc

    def load(self, run_id: str) -> GraphCheckpoint | None:
        with self._connect() as db:
            row = db.execute("SELECT revision, payload FROM harness_state_graph_runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        checkpoint = GraphCheckpoint(**json.loads(row[1]))
        if checkpoint.run_id != run_id or checkpoint.revision != row[0]:
            raise GraphError("Inconsistent checkpoint identity")
        return checkpoint.clone()

    def compare_and_swap(self, checkpoint: GraphCheckpoint, *, expected_revision: int) -> None:
        _validate_cas(checkpoint, expected_revision)
        with self._connect() as db:
            cursor = db.execute(
                "UPDATE harness_state_graph_runs SET revision = ?, payload = ? WHERE run_id = ? AND revision = ?",
                (checkpoint.revision, self._encode(checkpoint), checkpoint.run_id, expected_revision),
            )
            if cursor.rowcount != 1:
                raise GraphConflictError("Stale checkpoint revision")


@dataclass(frozen=True)
class ConditionalRoute(Generic[StateT]):
    """A trusted synchronous selector returns one explicitly declared label."""

    select: Callable[[StateT], str]
    targets: Mapping[str, str]

    def __post_init__(self) -> None:
        targets = dict(self.targets)
        if not callable(self.select) or not targets:
            raise ValueError("Conditional route requires a selector and targets")
        for label, destination in targets.items():
            _name(label)
            _name(destination, allow_end=True)
        object.__setattr__(self, "targets", MappingProxyType(targets))


@dataclass(frozen=True)
class ParallelStage(Generic[StateT]):
    """A host-declared bounded fork/join node with an isolated JSON snapshot per branch.

    Branch declaration order, not completion order, determines the merge. Repeated
    writes require a reducer for that key. A reducer folds the pre-stage value (if
    present) and the branch patches in declaration order; otherwise the first patch
    seeds the fold. Reducers must be synchronous pure functions over JSON values.
    The branch and reducer callables are trusted, host-owned code, not sandboxed.

    StateGraph claims the entire stage before dispatch and commits only an
    all-success join. A failed/cancelled/incomplete stage is in-flight and is never
    automatically replayed. The host must reconcile external side effects; use a
    durable operation ledger for effectful branch operations. A stage counts as
    one graph step, not a budget for external calls. Cancellation is cooperative;
    synchronous code runs on the event loop and can block all branches. Offload
    expensive work deliberately and ensure external effects are reconcilable.
    """

    branches: Mapping[str, Callable[[StateT], Mapping[str, Any] | Awaitable[Mapping[str, Any]]]]
    reducers: Mapping[str, Callable[[Any, Any], Any]] = field(default_factory=dict)
    max_concurrency: int = 4

    def __post_init__(self) -> None:
        if not isinstance(self.branches, Mapping) or not isinstance(self.reducers, Mapping):
            raise TypeError("Branches and reducers must be mappings")
        branches = dict(self.branches)
        reducers = dict(self.reducers)
        if not 1 <= len(branches) <= 64:
            raise ValueError("Parallel stage requires 1 to 64 branches")
        if type(self.max_concurrency) is not int or not 1 <= self.max_concurrency <= 64:
            raise ValueError("Parallel concurrency must be an integer in [1, 64]")
        for name, branch in branches.items():
            _name(name)
            if not callable(branch) or isinstance(branch, ParallelStage):
                raise TypeError("Branch must be a callable, not a nested ParallelStage")
        for key, reducer in reducers.items():
            if not isinstance(key, str) or not callable(reducer) or inspect.iscoroutinefunction(reducer):
                raise ValueError("Reducer requires a string key and synchronous callable")
        object.__setattr__(self, "branches", MappingProxyType(branches))
        object.__setattr__(self, "reducers", MappingProxyType(reducers))

    def _shape(self) -> list[Any]:
        # Retain branch order in the definition digest, since reduction order
        # is observable. Reducer order is independent per key.
        return ["parallel", list(self.branches), sorted(self.reducers), self.max_concurrency]

    async def __call__(self, state: StateT) -> Mapping[str, Any]:
        snapshot = _copy_state(state)
        branches = tuple(self.branches.items())
        failures: list[tuple[str, bool]] = []
        patches: dict[int, dict[str, Any]] = {}

        def fail(name: str, cancelled: bool = False) -> None:
            if not failures:
                failures.append((name, cancelled))

        async def invoke(index: int) -> dict[str, Any] | None:
            name, branch = branches[index]
            if failures:
                return None
            try:
                value = branch(_copy_state(snapshot))
                if inspect.isawaitable(value):
                    value = await value
                task = asyncio.current_task()
                if task is not None and task.cancelling():
                    raise asyncio.CancelledError()
                return _copy_state(value)
            except asyncio.CancelledError:
                fail(name, True)
                raise
            # Host branch exceptions all make this stage uncertain.
            except Exception:  # noqa: BLE001
                fail(name)
                return None

        active: dict[asyncio.Task, int] = {}
        next_index = 0
        # TaskGroup drains already-started tasks on external cancellation.
        # Do not pre-schedule waiting branches: a child latches its failure
        # before returning, so no new branch is admitted after it is known.
        async with asyncio.TaskGroup() as group:
            while active or next_index < len(branches):
                while not failures and next_index < len(branches) and len(active) < self.max_concurrency:
                    task = group.create_task(invoke(next_index))
                    active[task] = next_index
                    next_index += 1
                if not active:
                    break
                done, _ = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    index = active.pop(task)
                    if task.cancelled():
                        fail(branches[index][0], True)
                    else:
                        patch = task.result()
                        if patch is not None:
                            patches[index] = patch
                if failures:
                    for task in active:
                        task.cancel()
                    break

        if failures:
            name, cancelled = failures[0]
            if cancelled:
                raise asyncio.CancelledError()
            raise GraphJoinError(f"Parallel branch {name!r} failed; join withheld")
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            raise asyncio.CancelledError()
        if len(patches) != len(branches):
            raise GraphJoinError("Parallel stage incomplete; join withheld")

        merged: dict[str, Any] = {}
        field_sizes: dict[str, int] = {}
        encoded_size = 2  # JSON object braces
        for index in range(len(branches)):
            for key, value in patches[index].items():
                reducer = self.reducers.get(key)
                if reducer is None and key in merged:
                    raise GraphJoinError("Parallel writes conflict; declare a reducer; join withheld")
                try:
                    if reducer is not None and (key in merged or key in snapshot):
                        # The arguments are isolated from snapshots, other
                        # reducers and other branch results.
                        old = merged[key] if key in merged else snapshot[key]
                        value = reducer(
                            _copy_state({"value": old})["value"],
                            _copy_state({"value": value})["value"],
                        )
                        if inspect.isawaitable(value):
                            if inspect.iscoroutine(value):
                                value.close()
                            raise TypeError("Reducer must be synchronous")
                    candidate = _copy_state({key: value})
                    field_size = len(json.dumps(
                        candidate, ensure_ascii=False, allow_nan=False, separators=(",", ":"),
                    ).encode("utf-8")) - 2
                    if key in field_sizes:
                        encoded_size += field_size - field_sizes[key]
                    else:
                        encoded_size += field_size + bool(field_sizes)
                    if encoded_size > _MAX_STATE_BYTES:
                        raise ValueError("Parallel merge exceeds state limit")
                    field_sizes[key] = field_size
                    merged[key] = candidate[key]
                except Exception:  # noqa: BLE001 -- any reducer exception withholds the join
                    raise GraphJoinError("Parallel reducer or patch invalid; join withheld") from None
        return merged


class StateGraph(Generic[StateT]):
    """Sequential transitions and explicit parallel fork/join nodes.

    A node receives an isolated copy (typed with e.g. TypedDict), and a
    synchronous selector receives an isolated copy of the merged state.
    Patches shallow-merge by key; ParallelStage optionally reduces keys
    within an atomic checkpoint boundary. END has no node. Cycles are
    allowed but bounded by a persistent max_steps.
    """

    def __init__(
        self, *, definition_id: str, nodes: Mapping[str, Callable[[StateT], Mapping[str, Any] | Awaitable[Mapping[str, Any]]]],
        edges: Mapping[str, str | ConditionalRoute[StateT]], entry: str, store: GraphStore,
        max_steps: int = 64, validate_state: Callable[[StateT], None] | None = None,
    ) -> None:
        self._nodes = MappingProxyType(dict(nodes))
        self._edges = MappingProxyType(dict(edges))
        self._entry = _name(entry)
        self._store = store
        self._validate_state = validate_state
        if type(max_steps) is not int or not 1 <= max_steps <= 10000:
            raise ValueError("max_steps must be an integer in [1, 10000]")
        self._max_steps = max_steps
        if set(nodes) != set(edges) or entry not in nodes:
            raise ValueError("Each node requires exactly one explicit edge and a valid entry")
        shape = {}
        for name, node in self._nodes.items():
            _name(name)
            if not callable(node):
                raise TypeError("Node must be callable")
            edge = self._edges[name]
            if isinstance(edge, ConditionalRoute):
                targets = dict(edge.targets)
                shape[name] = ["conditional", targets]
                dests = targets.values()
            else:
                shape[name] = ["direct", edge]
                dests = (edge,)
            if isinstance(node, ParallelStage):
                shape[name].append(node._shape())
            for destination in dests:
                if not isinstance(destination, str) or (destination != END and destination not in nodes):
                    raise ValueError("Edge points to unknown node")
        # The structural digest protects graph shape; the explicit definition
        # version must change when callable implementation or validation changes.
        payload = json.dumps([_name(definition_id), entry, max_steps, shape], sort_keys=True)
        self._definition = hashlib.sha256(payload.encode()).hexdigest()

    def _state(self, value: Mapping[str, Any]) -> dict[str, Any]:
        out = _copy_state(value)
        if self._validate_state is not None:
            self._validate_state(_copy_state(out))
        return out

    @staticmethod
    def _validate_pause(pause_after: int | None) -> None:
        if pause_after is not None and (type(pause_after) is not int or pause_after < 0):
            raise ValueError("pause_after must be a nonnegative integer or None")

    async def run(self, run_id: str, state: StateT, *, pause_after: int | None = None) -> GraphCheckpoint:
        self._validate_pause(pause_after)
        checkpoint = GraphCheckpoint(
            _name(run_id), self._definition, 0, "ready", self._entry, 0, self._max_steps, self._state(state),
        )
        self._store.create(checkpoint)
        return await self._advance(checkpoint, pause_after)

    async def resume(self, run_id: str, *, pause_after: int | None = None) -> GraphCheckpoint:
        self._validate_pause(pause_after)
        checkpoint = self._store.load(_name(run_id))
        if checkpoint is None:
            raise GraphError("Run does not exist")
        return await self._advance(checkpoint, pause_after)

    def _check(self, c: GraphCheckpoint) -> None:
        if c.definition != self._definition or c.max_steps != self._max_steps:
            raise GraphError("Checkpoint definition mismatch")
        if type(c.revision) is not int or type(c.completed_steps) is not int or not 0 <= c.completed_steps <= c.max_steps:
            raise GraphError("Invalid checkpoint counters")
        if c.revision != c.completed_steps * 2 + (1 if c.status == "in_flight" else 0):
            raise GraphError("Invalid checkpoint revision")
        if c.status not in ("ready", "in_flight", "completed"):
            raise GraphError("Invalid checkpoint status")
        if (c.status == "completed" and c.next_node != END) or (c.status != "completed" and c.next_node not in self._nodes):
            raise GraphError("Invalid checkpoint node")
        self._state(c.state)

    async def _advance(self, checkpoint: GraphCheckpoint, pause_after: int | None) -> GraphCheckpoint:
        steps = 0
        while True:
            self._check(checkpoint)
            if checkpoint.status == "in_flight":
                raise GraphRecoveryRequired("Node outcome uncertain or still running; no automatic replay")
            if checkpoint.status == "completed" or (pause_after is not None and steps >= pause_after):
                return checkpoint.clone()
            if checkpoint.completed_steps >= checkpoint.max_steps:
                raise GraphBudgetExceeded("Persistent graph step budget exhausted")
            # CAS claims the next dispatch before invoking it. Concurrent
            # callers see either a stale revision or an in-flight checkpoint.
            running = replace(checkpoint, revision=checkpoint.revision + 1, status="in_flight")
            self._store.compare_and_swap(running, expected_revision=checkpoint.revision)
            update = self._nodes[running.next_node](_copy_state(running.state))
            if inspect.isawaitable(update):
                update = await update
            new_state = self._state({**running.state, **_copy_state(update)})
            edge = self._edges[running.next_node]
            if isinstance(edge, ConditionalRoute):
                label = edge.select(_copy_state(new_state))
                if not isinstance(label, str) or label not in edge.targets:
                    raise GraphError("Conditional selector returned undeclared route")
                destination = edge.targets[label]
            else:
                destination = edge
            # No exceptions before the commit are interpreted as safe-to-retry.
            checkpoint = replace(
                running, revision=running.revision + 1,
                status="completed" if destination == END else "ready", next_node=destination,
                completed_steps=running.completed_steps + 1, state=new_state,
            )
            self._store.compare_and_swap(checkpoint, expected_revision=running.revision)
            steps += 1
