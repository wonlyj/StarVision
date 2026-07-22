"""FastAPI application factory for the StarVision control plane."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Dict

from fastapi import FastAPI, Header, Request, status
from fastapi.responses import JSONResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent

from backend.api.schemas import (
    AssetReference,
    CreateMessageRequest,
    TaskAcceptedResponse,
    TaskSnapshotResponse,
)
from backend.application.task_service import CreateTaskCommand, TaskService
from backend.domain.errors import IdempotencyConflict, TaskNotFound
from backend.domain.models import TERMINAL_TASK_STATES, TaskEvent, TaskSnapshot
from backend.infrastructure.sqlite_store import SQLiteStore


def create_app(database_path: Path) -> FastAPI:
    """Create an API process that owns no CUDA or model objects."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Open and close process-local backend infrastructure."""
        store = SQLiteStore(database_path)
        store.initialize()
        app.state.store = store
        app.state.task_service = TaskService(store)
        try:
            yield
        finally:
            store.close()

    app = FastAPI(
        title="StarVision Backend API",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.exception_handler(TaskNotFound)
    async def task_not_found_handler(
        _request: Request,
        _error: TaskNotFound,
    ) -> JSONResponse:
        """Hide missing and cross-session task identities behind one error."""
        return _error_response(
            status.HTTP_404_NOT_FOUND,
            "TASK_NOT_FOUND",
            "任务不存在或不属于当前会话。",
            False,
        )

    @app.exception_handler(IdempotencyConflict)
    async def idempotency_conflict_handler(
        _request: Request,
        _error: IdempotencyConflict,
    ) -> JSONResponse:
        """Map reused request keys to a stable conflict response."""
        return _error_response(
            status.HTTP_409_CONFLICT,
            "IDEMPOTENCY_CONFLICT",
            "同一 client_request_id 不能用于不同请求。",
            False,
        )

    @app.get("/api/v1/health/live")
    def liveness() -> Dict[str, str]:
        """Report API process liveness without touching model runtime."""
        return {"status": "ok"}

    @app.get("/api/v1/health/ready")
    def readiness(request: Request) -> JSONResponse:
        """Report control-plane readiness without triggering model work."""
        store: SQLiteStore = request.app.state.store
        database_ready = store.is_ready()
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "not_ready",
                "database": "ready" if database_ready else "not_ready",
                "worker": "not_checked",
            },
        )

    @app.post(
        "/api/v1/conversations/{conversation_id}/messages",
        response_model=TaskAcceptedResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    def create_message(
        conversation_id: str,
        body: CreateMessageRequest,
        request: Request,
        session_id: str = Header(alias="X-Session-ID"),
    ) -> TaskAcceptedResponse:
        """Persist and enqueue one idempotent natural-language task."""
        service = _task_service(request)
        task = service.create_task(CreateTaskCommand(
            session_id=session_id,
            conversation_id=conversation_id,
            content=body.content,
            asset_roles=tuple(
                (asset.asset_id, asset.role) for asset in body.assets
            ),
            client_request_id=body.client_request_id,
        ))
        queued = service.queue_task(session_id, task.task_id)
        base = f"/api/v1/tasks/{queued.task_id}"
        return TaskAcceptedResponse(
            task_id=queued.task_id,
            state=queued.state.value,
            snapshot_url=base,
            events_url=f"{base}/events",
        )

    @app.get(
        "/api/v1/tasks/{task_id}",
        response_model=TaskSnapshotResponse,
    )
    def get_task(
        task_id: str,
        request: Request,
        session_id: str = Header(alias="X-Session-ID"),
    ) -> TaskSnapshotResponse:
        """Return the authoritative snapshot for a session-owned task."""
        task = _task_service(request).get_task(session_id, task_id)
        return _snapshot_response(task)

    @app.post(
        "/api/v1/tasks/{task_id}/cancel",
        response_model=TaskSnapshotResponse,
    )
    def cancel_task(
        task_id: str,
        request: Request,
        session_id: str = Header(alias="X-Session-ID"),
    ) -> TaskSnapshotResponse:
        """Idempotently cancel or request cancellation of one task."""
        task = _task_service(request).cancel_task(session_id, task_id)
        return _snapshot_response(task)

    @app.get(
        "/api/v1/tasks/{task_id}/events",
        response_class=EventSourceResponse,
    )
    async def task_events(
        task_id: str,
        request: Request,
        session_id: str = Header(alias="X-Session-ID"),
        last_event_id: int | None = Header(
            default=None,
            alias="Last-Event-ID",
        ),
    ) -> AsyncIterator[ServerSentEvent]:
        """Stream committed task events after the supplied event cursor."""
        service = _task_service(request)
        cursor = last_event_id or 0
        while True:
            events = service.list_events(session_id, task_id, cursor)
            for event in events:
                cursor = event.event_id
                yield _server_sent_event(event)
            snapshot = service.get_task(session_id, task_id)
            if snapshot.state in TERMINAL_TASK_STATES:
                return
            if await request.is_disconnected():
                return
            await asyncio.sleep(0.25)

    return app


def _task_service(request: Request) -> TaskService:
    return request.app.state.task_service


def _snapshot_response(snapshot: TaskSnapshot) -> TaskSnapshotResponse:
    return TaskSnapshotResponse(
        task_id=snapshot.task_id,
        conversation_id=snapshot.conversation_id,
        content=snapshot.content,
        assets=[
            AssetReference(asset_id=asset_id, role=role)
            for asset_id, role in snapshot.asset_roles
        ],
        state=snapshot.state.value,
        stage=snapshot.stage,
        cancel_requested=snapshot.cancel_requested,
        created_at=snapshot.created_at,
        updated_at=snapshot.updated_at,
        result=snapshot.result,
    )


def _server_sent_event(event: TaskEvent) -> ServerSentEvent:
    data = {
        "schema_version": 1,
        "event_id": event.event_id,
        "task_id": event.task_id,
        "type": event.type,
        "timestamp": event.timestamp,
        **event.data,
    }
    return ServerSentEvent(
        data=data,
        event=event.type,
        id=str(event.event_id),
        retry=3000,
    )


def _error_response(
    status_code: int,
    code: str,
    message: str,
    recoverable: bool,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "recoverable": recoverable,
            }
        },
    )
