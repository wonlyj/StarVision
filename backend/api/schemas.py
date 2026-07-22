"""Pydantic request and response contracts for API v1."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class AssetReference(BaseModel):
    """Reference one previously uploaded asset by its logical role."""

    asset_id: str = Field(min_length=1, max_length=128)
    role: Literal["image", "image_t1", "image_t2"]


class CreateMessageRequest(BaseModel):
    """Create a natural-language task in one conversation."""

    content: str = Field(min_length=1, max_length=8000)
    assets: List[AssetReference] = Field(default_factory=list, max_length=2)
    client_request_id: str = Field(min_length=1, max_length=128)


class TaskAcceptedResponse(BaseModel):
    """Links returned immediately after durable task submission."""

    task_id: str
    state: str
    snapshot_url: str
    events_url: str


class TaskSnapshotResponse(BaseModel):
    """Authoritative browser-safe task snapshot."""

    task_id: str
    conversation_id: str
    content: str
    assets: List[AssetReference]
    state: str
    stage: str
    cancel_requested: bool
    created_at: str
    updated_at: str
    result: Optional[Dict[str, Any]] = None
