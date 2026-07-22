"""HTTP contract tests for the StarVision backend."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.api.app import create_app


def test_task_http_lifecycle_and_sse_resume(tmp_path):
    """A client can submit, inspect, cancel, and resume task events."""
    app = create_app(tmp_path / "starvision.sqlite3")
    with TestClient(app) as client:
        assert client.get("/api/v1/health/live").json() == {
            "status": "ok",
        }
        readiness = client.get("/api/v1/health/ready")
        assert readiness.status_code == 503
        assert readiness.json() == {
            "status": "not_ready",
            "database": "ready",
            "worker": "not_checked",
        }
        response = client.post(
            "/api/v1/conversations/conversation-1/messages",
            headers={"X-Session-ID": "session-1"},
            json={
                "content": "描述这张遥感影像",
                "assets": [{"asset_id": "asset-1", "role": "image"}],
                "client_request_id": "client-request-1",
            },
        )

        assert response.status_code == 202
        created = response.json()
        assert created["state"] == "queued"
        assert created["snapshot_url"].endswith(created["task_id"])

        snapshot = client.get(
            created["snapshot_url"],
            headers={"X-Session-ID": "session-1"},
        )
        assert snapshot.status_code == 200
        assert snapshot.json()["stage"] == "queued"

        cancelled = client.post(
            f"/api/v1/tasks/{created['task_id']}/cancel",
            headers={"X-Session-ID": "session-1"},
        )
        assert cancelled.status_code == 200
        assert cancelled.json()["state"] == "cancelled"

        events = client.get(
            f"/api/v1/tasks/{created['task_id']}/events",
            headers={
                "X-Session-ID": "session-1",
                "Last-Event-ID": "1",
            },
        )
        assert events.status_code == 200
        assert events.headers["content-type"].startswith("text/event-stream")
        assert "id: 2" in events.text
        assert "event: task_queued" in events.text
        assert "id: 3" in events.text
        assert "event: task_cancelled" in events.text


def test_task_resources_are_hidden_from_other_sessions(tmp_path):
    """A task ID does not bypass the session ownership boundary."""
    app = create_app(tmp_path / "starvision.sqlite3")
    with TestClient(app) as client:
        created = client.post(
            "/api/v1/conversations/conversation-1/messages",
            headers={"X-Session-ID": "session-1"},
            json={
                "content": "描述这张遥感影像",
                "assets": [{"asset_id": "asset-1", "role": "image"}],
                "client_request_id": "client-request-1",
            },
        ).json()

        response = client.get(
            created["snapshot_url"],
            headers={"X-Session-ID": "session-2"},
        )

        assert response.status_code == 404
        assert response.json()["error"]["code"] == "TASK_NOT_FOUND"


def test_http_idempotency_conflict_has_stable_error_code(tmp_path):
    """Conflicting retries produce a machine-readable 409 response."""
    app = create_app(tmp_path / "starvision.sqlite3")
    first = {
        "content": "描述这张遥感影像",
        "assets": [{"asset_id": "asset-1", "role": "image"}],
        "client_request_id": "client-request-1",
    }
    conflict = {**first, "content": "统计飞机数量"}
    with TestClient(app) as client:
        client.post(
            "/api/v1/conversations/conversation-1/messages",
            headers={"X-Session-ID": "session-1"},
            json=first,
        )
        response = client.post(
            "/api/v1/conversations/conversation-1/messages",
            headers={"X-Session-ID": "session-1"},
            json=conflict,
        )

        assert response.status_code == 409
        assert response.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"
