"""Task and event models shared by backend adapters."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional, Tuple


class TaskState(str, Enum):
    """Persisted lifecycle states for one Web task."""

    ACCEPTED = "accepted"
    VALIDATING = "validating"
    QUEUED = "queued"
    RUNNING = "running"
    CANCEL_REQUESTED = "cancel_requested"
    COMPLETED = "completed"
    PARTIAL = "partial"
    FAILED = "failed"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    INTERRUPTED = "interrupted"


TERMINAL_TASK_STATES = frozenset({
    TaskState.COMPLETED,
    TaskState.PARTIAL,
    TaskState.FAILED,
    TaskState.CANCELLED,
    TaskState.REJECTED,
    TaskState.INTERRUPTED,
})


@dataclass(frozen=True)
class TaskSnapshot:
    """Current authoritative state of a submitted task."""

    task_id: str
    session_id: str
    conversation_id: str
    content: str
    asset_roles: Tuple[Tuple[str, str], ...]
    client_request_id: str
    state: TaskState
    stage: str
    cancel_requested: bool
    created_at: str
    updated_at: str
    result: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class TaskEvent:
    """One immutable event in a task's ordered stream."""

    event_id: int
    task_id: str
    type: str
    timestamp: str
    data: Dict[str, Any]
