"""End-to-end Worker tests through the TaskExecutor seam."""

from __future__ import annotations

import base64
from io import BytesIO

import pytest

from backend.application.resource_services import (
    AssetService,
    ArtifactService,
    ConversationService,
    SessionService,
)
from backend.application.task_service import CreateTaskCommand, TaskService
from backend.domain.models import TaskState
from backend.domain.module_catalog import MODULE_CATALOG
from backend.infrastructure.sqlite_store import SQLiteStore
from backend.worker.fake_executor import FakeTaskExecutor
from backend.worker.result_adapter import ResultAdapter
from backend.worker.task_worker import TaskWorker


PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUB"
    "AScY42YAAAAASUVORK5CYII="
)


@pytest.mark.parametrize("module_name", tuple(MODULE_CATALOG))
def test_fake_worker_executes_every_module_through_one_contract(
    tmp_path,
    module_name,
):
    """All eight tools share queue, step, result, and artifact behavior."""
    store = SQLiteStore(tmp_path / "starvision.sqlite3")
    store.initialize()
    session = SessionService(store).create().snapshot
    conversation = ConversationService(store).create(session.session_id, "test")
    asset_service = AssetService(store, tmp_path / "storage")
    first = asset_service.create(
        session.session_id,
        "first.png",
        "image/png",
        BytesIO(PNG_1X1),
    )
    second = asset_service.create(
        session.session_id,
        "second.png",
        "image/png",
        BytesIO(PNG_1X1),
    )
    capability = MODULE_CATALOG[module_name]
    role_assets = []
    for index, role in enumerate(capability.required_asset_roles):
        role_assets.append(((first, second)[min(index, 1)].asset_id, role))
    parameters = {
        "question": "图中是什么场景？",
        "referring_expression": "左侧船只",
        "object_type": "ship",
    }
    selected_parameters = {
        key: value
        for key, value in parameters.items()
        if key in capability.required_parameters
    }
    service = TaskService(store)
    task = service.create_task(CreateTaskCommand(
        session_id=session.session_id,
        conversation_id=conversation.conversation_id,
        content=f"module:{module_name}",
        asset_roles=tuple(role_assets),
        client_request_id=f"request-{module_name}",
        source="module_execution",
        requested_module=module_name,
        parameters=selected_parameters,
    ))
    service.queue_task(session.session_id, task.task_id)
    artifact_service = ArtifactService(store, tmp_path / "storage")
    worker = TaskWorker(
        store,
        asset_service,
        FakeTaskExecutor(ResultAdapter(artifact_service)),
        heartbeat_seconds=0.01,
    )

    assert worker.run_once() is True
    completed = service.get_task(session.session_id, task.task_id)

    assert completed.state is TaskState.COMPLETED
    assert completed.result["mock"] is True
    assert completed.result["results"][0]["module_name"] == module_name
    assert "base64" not in str(completed.result).lower()
    assert [step.state for step in store.list_task_steps(
        session.session_id,
        task.task_id,
    )] == ["completed"]
    event_types = [event.type for event in service.list_events(
        session.session_id,
        task.task_id,
    )]
    assert "plan_created" in event_types
    assert "step_completed" in event_types
    expected_artifact_kinds = {
        "change_detection": ["change_mask"],
        "semantic_segmentation": [
            "segmentation_mask",
            "segmentation_preview",
            "segmentation_overlay",
        ],
        "object_counting": ["counting_overlay"],
        "visual_grounding": ["grounding_overlay"],
    }
    if module_name in expected_artifact_kinds:
        artifacts = store.list_artifacts(session.session_id, task.task_id)
        assert [artifact.kind for artifact in artifacts] == (
            expected_artifact_kinds[module_name]
        )
        assert all(
            artifact_service.resolve_path(
                session.session_id,
                artifact.artifact_id,
            ).is_file()
            for artifact in artifacts
        )
    store.close()
