"""Browser result normalization security behavior."""

import base64

from backend.application.resource_services import ArtifactService
from backend.application.task_service import CreateTaskCommand, TaskService
from backend.domain.models import TaskSnapshot, TaskState
from backend.infrastructure.sqlite_store import SQLiteStore
from backend.worker.result_adapter import ResultAdapter


def test_result_adapter_removes_server_paths_from_values():
    """Path-like values never cross the Worker-to-browser boundary."""
    task = TaskSnapshot(
        task_id="tsk_1",
        session_id="ses_1",
        conversation_id="cnv_1",
        content="classify",
        asset_roles=(),
        client_request_id="request-1",
        state=TaskState.RUNNING,
        stage="step_running",
        cancel_requested=False,
        created_at="2026-08-07T00:00:00+00:00",
        updated_at="2026-08-07T00:00:00+00:00",
    )
    adapter = ResultAdapter(object())
    windows_absolute = "X:" + "\\private\\result.png"
    posix_absolute = "/" + "srv/starvision/cache.bin"

    result = adapter.adapt(
        task,
        "step-1",
        "scene_classification",
        {
            "status": "success",
            "label": "harbor",
            "debug_image": windows_absolute,
            "metadata": {
                "cache": posix_absolute,
                "traversal": "../private/cache.bin",
            },
        },
    )

    assert result.data == {"label": "harbor", "metadata": {}}


def test_change_detection_canonical_mask_base64_becomes_an_artifact(tmp_path):
    """The real change-detection module payload must not leak its Base64 mask."""
    store = SQLiteStore(tmp_path / "starvision.sqlite3")
    store.initialize()
    artifacts = ArtifactService(store, tmp_path / "storage")
    task = TaskService(store).create_task(CreateTaskCommand(
        session_id="ses_1",
        conversation_id="cnv_1",
        content="detect change",
        asset_roles=(),
        client_request_id="request-change-1",
    ))
    png_base64 = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUB"
        "AScY42YAAAAASUVORK5CYII="
    )

    result = ResultAdapter(artifacts).adapt(
        task,
        "step-change-1",
        "change_detection",
        {
            "status": "success",
            "module": "change_detection",
            "change_mask_data": {
                "mask_base64": png_base64,
                "mask_array_shape": [1, 1],
                "classes": [],
            },
            "changed_objects": [],
            "estimated_miou": 0.8,
        },
    )

    assert len(result.artifacts) == 1
    assert result.artifacts[0]["kind"] == "change_mask"
    assert "base64" not in str(result.data).lower()
    assert artifacts.resolve_path("ses_1", result.artifacts[0]["artifact_id"]).read_bytes() == base64.b64decode(png_base64)
    store.close()
