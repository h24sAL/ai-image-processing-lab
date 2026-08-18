"""Tests for optional AILAB_ACCESS_PASSWORD gate."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def client_with_password(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("AILAB_ACCESS_PASSWORD", "lab-secret-test")
    return TestClient(app)


@pytest.fixture
def client_no_password(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.delenv("AILAB_ACCESS_PASSWORD", raising=False)
    return TestClient(app)


def test_health_open_when_password_set(client_with_password: TestClient) -> None:
    response = client_with_password.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["auth_required"] is True


def test_api_without_password_returns_401(client_with_password: TestClient) -> None:
    response = client_with_password.get("/api/algorithms")
    assert response.status_code == 401


def test_api_with_header_password_ok(client_with_password: TestClient) -> None:
    response = client_with_password.get(
        "/api/algorithms",
        headers={"X-AILab-Password": "lab-secret-test"},
    )
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_api_with_bearer_password_ok(client_with_password: TestClient) -> None:
    response = client_with_password.get(
        "/api/goals",
        headers={"Authorization": "Bearer lab-secret-test"},
    )
    assert response.status_code == 200


def test_api_with_wrong_password_401(client_with_password: TestClient) -> None:
    response = client_with_password.get(
        "/api/algorithms",
        headers={"X-AILab-Password": "wrong"},
    )
    assert response.status_code == 401


def test_api_open_when_password_unset(client_no_password: TestClient) -> None:
    response = client_no_password.get("/api/algorithms")
    assert response.status_code == 200
    health = client_no_password.get("/api/health")
    assert health.json()["auth_required"] is False


def test_static_and_docs_not_gated(client_with_password: TestClient) -> None:
    # OpenAPI UI itself is not under /api — password gate does not apply.
    response = client_with_password.get("/openapi.json")
    assert response.status_code == 200
