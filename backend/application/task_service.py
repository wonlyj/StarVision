"""Task submission and cancellation use cases."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Tuple
from uuid import uuid4

from backend.domain.errors import IdempotencyConflict
from backend.domain.models import (
    TaskEvent,
    TaskSnapshot,
    TaskState,
)
from backend.infrastructure.sqlite_store import SQLiteStore


@dataclass(frozen=True)
class CreateTaskCommand:
    """Validated logical input for one task submission."""

    session_id: str
    conversation_id: str
    content: str
    asset_roles: Tuple[Tuple[str, str], ...]
    client_request_id: str


class TaskService:
    """Expose task behavior independently from HTTP and GPU execution."""

    def __init__(self, store: SQLiteStore):
        self.store = store

    def create_task(self, command: CreateTaskCommand) -> TaskSnapshot:
        """Create one accepted task or return its idempotent predecessor."""
        request_hash = self._request_hash(command)
        existing = self.store.find_by_idempotency_key(
            command.session_id,
            command.client_request_id,
        )
        if existing is not None:
            snapshot, existing_hash = existing
            if existing_hash != request_hash:
                raise IdempotencyConflict(command.client_request_id)
            return snapshot

        timestamp = self._now()
        task_id = f"tsk_{uuid4().hex}"
        snapshot = TaskSnapshot(
            task_id=task_id,
            session_id=command.session_id,
            conversation_id=command.conversation_id,
            content=command.content,
            asset_roles=command.asset_roles,
            client_request_id=command.client_request_id,
            state=TaskState.ACCEPTED,
            stage="received",
            cancel_requested=False,
            created_at=timestamp,
            updated_at=timestamp,
        )
        event = TaskEvent(
            event_id=1,
            task_id=task_id,
            type="task_received",
            timestamp=timestamp,
            data={"state": TaskState.ACCEPTED.value, "stage": "received"},
        )
        return self.store.create_task(snapshot, request_hash, event)

    def get_task(self, session_id: str, task_id: str) -> TaskSnapshot:
        """Get the authoritative snapshot for a session-owned task."""
        return self.store.get_task(session_id, task_id)

    def list_events(
        self,
        session_id: str,
        task_id: str,
        after_event_id: int = 0,
    ) -> List[TaskEvent]:
        """Get ordered committed events after a cursor."""
        return self.store.list_events(session_id, task_id, after_event_id)

    def cancel_task(self, session_id: str, task_id: str) -> TaskSnapshot:
        """Request cancellation with semantics appropriate to current state."""
        return self.store.request_cancellation(
            session_id,
            task_id,
            self._now(),
        )

    def queue_task(self, session_id: str, task_id: str) -> TaskSnapshot:
        """Validate the ownership boundary and place a task in the queue."""
        return self.store.queue_task(session_id, task_id, self._now())

    @staticmethod
    def _request_hash(command: CreateTaskCommand) -> str:
        payload = json.dumps(
            {
                "conversation_id": command.conversation_id,
                "content": command.content,
                "asset_roles": command.asset_roles,
            },
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()
