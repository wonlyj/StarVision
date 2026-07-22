"""SQLite persistence for tasks and their ordered events."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from threading import RLock
from typing import Any, Dict, List, Optional, Tuple

from backend.domain.errors import IdempotencyConflict, TaskNotFound
from backend.domain.models import (
    TERMINAL_TASK_STATES,
    TaskEvent,
    TaskSnapshot,
    TaskState,
)


class SQLiteStore:
    """Persist task snapshots and events with short transactions."""

    def __init__(self, database_path: Path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._connection = sqlite3.connect(
            self.database_path,
            timeout=5.0,
            check_same_thread=False,
        )
        self._connection.row_factory = sqlite3.Row

    def initialize(self) -> None:
        """Create the initial schema and configure local concurrency."""
        with self._lock, self._connection:
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA foreign_keys=ON")
            self._connection.execute("PRAGMA busy_timeout=5000")
            self._connection.executescript("""
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    asset_roles_json TEXT NOT NULL,
                    client_request_id TEXT NOT NULL,
                    request_hash TEXT NOT NULL,
                    state TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    result_json TEXT,
                    UNIQUE(session_id, client_request_id)
                );

                CREATE INDEX IF NOT EXISTS idx_tasks_state_created
                    ON tasks(state, created_at);
                CREATE INDEX IF NOT EXISTS idx_tasks_conversation_created
                    ON tasks(conversation_id, created_at);

                CREATE TABLE IF NOT EXISTS task_events (
                    task_id TEXT NOT NULL,
                    event_id INTEGER NOT NULL,
                    session_id TEXT NOT NULL,
                    type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    data_json TEXT NOT NULL,
                    PRIMARY KEY(task_id, event_id),
                    FOREIGN KEY(task_id) REFERENCES tasks(task_id)
                        ON DELETE CASCADE
                );
            """)

    def close(self) -> None:
        """Close the process-local database connection."""
        with self._lock:
            self._connection.close()

    def is_ready(self) -> bool:
        """Return whether the process-local connection can execute a query."""
        with self._lock:
            row = self._connection.execute("SELECT 1 AS value").fetchone()
        return row is not None and int(row["value"]) == 1

    def find_by_idempotency_key(
        self,
        session_id: str,
        client_request_id: str,
    ) -> Optional[Tuple[TaskSnapshot, str]]:
        """Return the existing task and request hash for a client key."""
        with self._lock:
            row = self._connection.execute(
                """
                SELECT * FROM tasks
                WHERE session_id = ? AND client_request_id = ?
                """,
                (session_id, client_request_id),
            ).fetchone()
        if row is None:
            return None
        return self._snapshot(row), str(row["request_hash"])

    def create_task(
        self,
        snapshot: TaskSnapshot,
        request_hash: str,
        received_event: TaskEvent,
    ) -> TaskSnapshot:
        """Atomically create a task and its first event."""
        with self._lock, self._connection:
            existing = self._connection.execute(
                """
                SELECT * FROM tasks
                WHERE session_id = ? AND client_request_id = ?
                """,
                (snapshot.session_id, snapshot.client_request_id),
            ).fetchone()
            if existing is not None:
                if str(existing["request_hash"]) != request_hash:
                    raise IdempotencyConflict(snapshot.client_request_id)
                return self._snapshot(existing)
            self._connection.execute(
                """
                INSERT INTO tasks (
                    task_id, session_id, conversation_id, content,
                    asset_roles_json, client_request_id, request_hash,
                    state, stage, cancel_requested, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snapshot.task_id,
                    snapshot.session_id,
                    snapshot.conversation_id,
                    snapshot.content,
                    json.dumps(snapshot.asset_roles, ensure_ascii=False),
                    snapshot.client_request_id,
                    request_hash,
                    snapshot.state.value,
                    snapshot.stage,
                    int(snapshot.cancel_requested),
                    snapshot.created_at,
                    snapshot.updated_at,
                ),
            )
            self._insert_event(snapshot.session_id, received_event)
        return snapshot

    def get_task(self, session_id: str, task_id: str) -> TaskSnapshot:
        """Get one task while enforcing its session ownership."""
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM tasks WHERE task_id = ? AND session_id = ?",
                (task_id, session_id),
            ).fetchone()
        if row is None:
            raise TaskNotFound(task_id)
        return self._snapshot(row)

    def list_events(
        self,
        session_id: str,
        task_id: str,
        after_event_id: int = 0,
    ) -> List[TaskEvent]:
        """List committed task events after one cursor."""
        self.get_task(session_id, task_id)
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT event_id, task_id, type, timestamp, data_json
                FROM task_events
                WHERE task_id = ? AND event_id > ?
                ORDER BY event_id
                """,
                (task_id, after_event_id),
            ).fetchall()
        return [self._event(row) for row in rows]

    def request_cancellation(
        self,
        session_id: str,
        task_id: str,
        timestamp: str,
    ) -> TaskSnapshot:
        """Atomically apply cancellation semantics to the current task state."""
        while True:
            with self._lock, self._connection:
                current = self._connection.execute(
                    "SELECT * FROM tasks WHERE task_id = ? AND session_id = ?",
                    (task_id, session_id),
                ).fetchone()
                if current is None:
                    raise TaskNotFound(task_id)

                current_state = TaskState(current["state"])
                if (
                    current_state in TERMINAL_TASK_STATES
                    or current_state is TaskState.CANCEL_REQUESTED
                ):
                    return self._snapshot(current)
                if current_state in {
                    TaskState.ACCEPTED,
                    TaskState.VALIDATING,
                    TaskState.QUEUED,
                }:
                    next_state = TaskState.CANCELLED
                    next_stage = "cancelled"
                    event_type = "task_cancelled"
                elif current_state is TaskState.RUNNING:
                    next_state = TaskState.CANCEL_REQUESTED
                    next_stage = str(current["stage"])
                    event_type = "cancellation_requested"
                else:
                    return self._snapshot(current)

                updated = self._connection.execute(
                    """
                    UPDATE tasks
                    SET state = ?, stage = ?, cancel_requested = 1,
                        updated_at = ?
                    WHERE task_id = ? AND session_id = ? AND state = ?
                    """,
                    (
                        next_state.value,
                        next_stage,
                        timestamp,
                        task_id,
                        session_id,
                        current_state.value,
                    ),
                )
                if updated.rowcount != 1:
                    continue
                self._insert_event(session_id, TaskEvent(
                    event_id=self._next_event_id(task_id),
                    task_id=task_id,
                    type=event_type,
                    timestamp=timestamp,
                    data={
                        "state": next_state.value,
                        "stage": next_stage,
                    },
                ))
                row = self._connection.execute(
                    "SELECT * FROM tasks WHERE task_id = ?",
                    (task_id,),
                ).fetchone()
                return self._snapshot(row)

    def queue_task(
        self,
        session_id: str,
        task_id: str,
        timestamp: str,
    ) -> TaskSnapshot:
        """Move one accepted task into the durable queue."""
        return self._transition_with_event(
            session_id=session_id,
            task_id=task_id,
            expected_states=(TaskState.ACCEPTED,),
            state=TaskState.QUEUED,
            stage="queued",
            timestamp=timestamp,
            event_type="task_queued",
        )

    def claim_next_task(
        self,
        worker_id: str,
        timestamp: str,
    ) -> Optional[TaskSnapshot]:
        """Atomically claim the oldest queued task for one worker."""
        with self._lock, self._connection:
            row = self._connection.execute(
                """
                SELECT * FROM tasks
                WHERE state = ?
                ORDER BY created_at, task_id
                LIMIT 1
                """,
                (TaskState.QUEUED.value,),
            ).fetchone()
            if row is None:
                return None
            task_id = str(row["task_id"])
            updated = self._connection.execute(
                """
                UPDATE tasks
                SET state = ?, stage = ?, updated_at = ?
                WHERE task_id = ? AND state = ?
                """,
                (
                    TaskState.RUNNING.value,
                    "step_running",
                    timestamp,
                    task_id,
                    TaskState.QUEUED.value,
                ),
            )
            if updated.rowcount != 1:
                return None
            self._insert_event(str(row["session_id"]), TaskEvent(
                event_id=self._next_event_id(task_id),
                task_id=task_id,
                type="task_started",
                timestamp=timestamp,
                data={
                    "state": TaskState.RUNNING.value,
                    "stage": "step_running",
                    "worker_id": worker_id,
                },
            ))
            claimed = self._connection.execute(
                "SELECT * FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        return self._snapshot(claimed)

    def complete_task(
        self,
        session_id: str,
        task_id: str,
        result: Dict[str, Any],
        timestamp: str,
    ) -> TaskSnapshot:
        """Commit the result and completion event in one transaction."""
        with self._lock, self._connection:
            updated = self._connection.execute(
                """
                UPDATE tasks
                SET state = ?, stage = ?, updated_at = ?, result_json = ?
                WHERE task_id = ? AND session_id = ?
                  AND state IN (?, ?)
                """,
                (
                    TaskState.COMPLETED.value,
                    "completed",
                    timestamp,
                    json.dumps(result, ensure_ascii=False, sort_keys=True),
                    task_id,
                    session_id,
                    TaskState.RUNNING.value,
                    TaskState.CANCEL_REQUESTED.value,
                ),
            )
            if updated.rowcount != 1:
                raise TaskNotFound(task_id)
            self._insert_event(session_id, TaskEvent(
                event_id=self._next_event_id(task_id),
                task_id=task_id,
                type="task_completed",
                timestamp=timestamp,
                data={
                    "state": TaskState.COMPLETED.value,
                    "stage": "completed",
                },
            ))
            row = self._connection.execute(
                "SELECT * FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        return self._snapshot(row)

    def fail_task(
        self,
        session_id: str,
        task_id: str,
        error_code: str,
        message: str,
        timestamp: str,
    ) -> TaskSnapshot:
        """Commit one sanitized execution failure and its terminal event."""
        result = {"error_code": error_code, "message": message}
        with self._lock, self._connection:
            updated = self._connection.execute(
                """
                UPDATE tasks
                SET state = ?, stage = ?, updated_at = ?, result_json = ?
                WHERE task_id = ? AND session_id = ?
                  AND state IN (?, ?)
                """,
                (
                    TaskState.FAILED.value,
                    "failed",
                    timestamp,
                    json.dumps(result, ensure_ascii=False, sort_keys=True),
                    task_id,
                    session_id,
                    TaskState.RUNNING.value,
                    TaskState.CANCEL_REQUESTED.value,
                ),
            )
            if updated.rowcount != 1:
                raise TaskNotFound(task_id)
            self._insert_event(session_id, TaskEvent(
                event_id=self._next_event_id(task_id),
                task_id=task_id,
                type="task_failed",
                timestamp=timestamp,
                data={
                    "state": TaskState.FAILED.value,
                    "stage": "failed",
                    "error_code": error_code,
                    "recoverable": True,
                },
            ))
            row = self._connection.execute(
                "SELECT * FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        return self._snapshot(row)

    def _transition_with_event(
        self,
        session_id: str,
        task_id: str,
        expected_states: Tuple[TaskState, ...],
        state: TaskState,
        stage: str,
        timestamp: str,
        event_type: str,
    ) -> TaskSnapshot:
        placeholders = ",".join("?" for _ in expected_states)
        with self._lock, self._connection:
            current = self._connection.execute(
                "SELECT * FROM tasks WHERE task_id = ? AND session_id = ?",
                (task_id, session_id),
            ).fetchone()
            if current is None:
                raise TaskNotFound(task_id)
            if TaskState(current["state"]) is state:
                return self._snapshot(current)
            updated = self._connection.execute(
                f"""
                UPDATE tasks
                SET state = ?, stage = ?, updated_at = ?
                WHERE task_id = ? AND session_id = ?
                  AND state IN ({placeholders})
                """,
                (
                    state.value,
                    stage,
                    timestamp,
                    task_id,
                    session_id,
                    *(item.value for item in expected_states),
                ),
            )
            if updated.rowcount != 1:
                return self._snapshot(current)
            self._insert_event(session_id, TaskEvent(
                event_id=self._next_event_id(task_id),
                task_id=task_id,
                type=event_type,
                timestamp=timestamp,
                data={"state": state.value, "stage": stage},
            ))
            row = self._connection.execute(
                "SELECT * FROM tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        return self._snapshot(row)

    def _next_event_id(self, task_id: str) -> int:
        row = self._connection.execute(
            "SELECT COALESCE(MAX(event_id), 0) + 1 AS value "
            "FROM task_events WHERE task_id = ?",
            (task_id,),
        ).fetchone()
        return int(row["value"])

    def _insert_event(self, session_id: str, event: TaskEvent) -> None:
        self._connection.execute(
            """
            INSERT INTO task_events (
                task_id, event_id, session_id, type, timestamp, data_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                event.task_id,
                event.event_id,
                session_id,
                event.type,
                event.timestamp,
                json.dumps(event.data, ensure_ascii=False, sort_keys=True),
            ),
        )

    @staticmethod
    def _snapshot(row: sqlite3.Row) -> TaskSnapshot:
        return TaskSnapshot(
            task_id=str(row["task_id"]),
            session_id=str(row["session_id"]),
            conversation_id=str(row["conversation_id"]),
            content=str(row["content"]),
            asset_roles=tuple(tuple(item) for item in json.loads(
                row["asset_roles_json"]
            )),
            client_request_id=str(row["client_request_id"]),
            state=TaskState(row["state"]),
            stage=str(row["stage"]),
            cancel_requested=bool(row["cancel_requested"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            result=(
                json.loads(row["result_json"])
                if row["result_json"] is not None
                else None
            ),
        )

    @staticmethod
    def _event(row: sqlite3.Row) -> TaskEvent:
        return TaskEvent(
            event_id=int(row["event_id"]),
            task_id=str(row["task_id"]),
            type=str(row["type"]),
            timestamp=str(row["timestamp"]),
            data=json.loads(row["data_json"]),
        )
