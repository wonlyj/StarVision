"""HTTP contract tests for the StarVision backend."""

from __future__ import annotations

import base64

from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.config import BackendSettings


PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUB"
    "AScY42YAAAAASUVORK5CYII="
)


def _prepare_task_resources(client, session_id):
    headers = {"X-Session-ID": session_id}
    conversation_id = client.post(
        "/api/v1/conversations",
        headers=headers,
        json={"title": "test"},
    ).json()["conversation_id"]
    asset_id = client.post(
        "/api/v1/assets",
        headers=headers,
        files={"file": ("area.png", PNG_1X1, "image/png")},
    ).json()["asset_id"]
    return conversation_id, asset_id


def _development_app(tmp_path):
    """Create an app with the local-only session header enabled."""
    return create_app(
        tmp_path / "starvision.sqlite3",
        settings=BackendSettings(
            data_root=tmp_path,
            allow_development_session_header=True,
        ),
    )


def test_task_http_lifecycle_and_sse_resume(tmp_path):
    """A client can submit, inspect, cancel, and resume task events."""
    app = _development_app(tmp_path)
    with TestClient(app) as client:
        assert client.get("/api/v1/health/live").json() == {
            "status": "ok",
        }
        readiness = client.get("/api/v1/health/ready")
        assert readiness.status_code == 503
        assert readiness.json() == {
            "status": "not_ready",
            "checks": {
                "database": "ready",
                "storage": "ready",
                "storage_capacity": "ready",
                "worker": "not_ready",
                "module_registry": "not_ready",
                "deployment_artifacts": "not_ready",
            },
        }
        conversation_id, asset_id = _prepare_task_resources(
            client,
            "session-1",
        )
        response = client.post(
            f"/api/v1/conversations/{conversation_id}/messages",
            headers={"X-Session-ID": "session-1"},
            json={
                "content": "描述这张遥感影像",
                "assets": [{"asset_id": asset_id, "role": "image"}],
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


def test_message_persists_explicit_response_language(tmp_path):
    """An auto-routed task retains the frontend's output-language choice."""
    app = _development_app(tmp_path)
    with TestClient(app) as client:
        conversation_id, asset_id = _prepare_task_resources(
            client,
            "session-language",
        )
        created = client.post(
            f"/api/v1/conversations/{conversation_id}/messages",
            headers={"X-Session-ID": "session-language"},
            json={
                "content": "Describe this remote-sensing image",
                "assets": [{"asset_id": asset_id, "role": "image"}],
                "client_request_id": "language-zh-1",
                "response_language": "zh",
            },
        ).json()
        snapshot = client.get(
            created["snapshot_url"],
            headers={"X-Session-ID": "session-language"},
        ).json()

    assert snapshot["parameters"] == {"response_language": "zh"}


def test_task_resources_are_hidden_from_other_sessions(tmp_path):
    """A task ID does not bypass the session ownership boundary."""
    app = _development_app(tmp_path)
    with TestClient(app) as client:
        conversation_id, asset_id = _prepare_task_resources(
            client,
            "session-1",
        )
        created = client.post(
            f"/api/v1/conversations/{conversation_id}/messages",
            headers={"X-Session-ID": "session-1"},
            json={
                "content": "描述这张遥感影像",
                "assets": [{"asset_id": asset_id, "role": "image"}],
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
    app = _development_app(tmp_path)
    with TestClient(app) as client:
        conversation_id, asset_id = _prepare_task_resources(
            client,
            "session-1",
        )
        first = {
            "content": "描述这张遥感影像",
            "assets": [{"asset_id": asset_id, "role": "image"}],
            "client_request_id": "client-request-1",
        }
        conflict = {**first, "content": "统计飞机数量"}
        client.post(
            f"/api/v1/conversations/{conversation_id}/messages",
            headers={"X-Session-ID": "session-1"},
            json=first,
        )
        response = client.post(
            f"/api/v1/conversations/{conversation_id}/messages",
            headers={"X-Session-ID": "session-1"},
            json=conflict,
        )

        assert response.status_code == 409
        assert response.json()["error"]["code"] == "IDEMPOTENCY_KEY_REUSED"


def test_cross_origin_mutation_is_rejected_with_traceable_error(tmp_path):
    """Cookie-authenticated writes require an explicitly allowed origin."""
    app = _development_app(tmp_path)

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/sessions",
            headers={
                "Origin": "https://attacker.example",
                "X-Request-ID": "blocked-origin-1",
            },
            json={},
        )

    assert response.status_code == 403
    assert response.headers["X-Request-ID"] == "blocked-origin-1"
    assert response.json()["error"] == {
        "code": "ORIGIN_FORBIDDEN",
        "message": "请求来源不在允许列表中。",
        "recoverable": False,
        "retryable": False,
        "request_id": "blocked-origin-1",
    }


def test_versioned_openapi_and_request_id_contract(tmp_path):
    """The frontend contract has a stable URL and trace identifier."""
    app = _development_app(tmp_path)

    with TestClient(app) as client:
        response = client.get(
            "/api/v1/openapi.json",
            headers={"X-Request-ID": "frontend-request-1"},
        )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "frontend-request-1"
    assert response.json()["info"]["version"] == "1.0.0"
    assert client.get("/openapi.json").status_code == 404


def test_development_session_header_is_disabled_by_default(tmp_path):
    """Knowing a Session ID cannot bypass the production cookie boundary."""
    app = create_app(tmp_path / "starvision.sqlite3")

    with TestClient(app) as client:
        response = client.get(
            "/api/v1/sessions/current",
            headers={"X-Session-ID": "ses_guessed"},
        )

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "SESSION_REQUIRED"


def test_cors_preflight_and_host_allowlist(tmp_path):
    """Configured browser Origin works while an unknown Host is rejected."""
    app = create_app(
        tmp_path / "starvision.sqlite3",
        settings=BackendSettings(
            data_root=tmp_path,
            allowed_origins=("https://frontend.example",),
            allowed_hosts=("testserver",),
        ),
    )

    with TestClient(app) as client:
        preflight = client.options(
            "/api/v1/conversations",
            headers={
                "Origin": "https://frontend.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        bad_host = client.get(
            "/api/v1/health/live",
            headers={"Host": "attacker.example"},
        )

    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == (
        "https://frontend.example"
    )
    assert bad_host.status_code == 400
