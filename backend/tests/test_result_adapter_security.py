"""Browser result normalization security behavior."""

from backend.domain.models import TaskSnapshot, TaskState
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
