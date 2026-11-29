"""Unit tests for Milestone 1 health probe and storage path validation."""

import pytest
from fastapi.testclient import TestClient

from app import main as main_mod
from app.storage import _clean_path


def test_clean_path_rejects_traversal():
    assert _clean_path("/doc-1.pdf") == "doc-1.pdf"
    with pytest.raises(ValueError):
        _clean_path("../.env")
    with pytest.raises(ValueError):
        _clean_path("folder/../../secret.pdf")


def test_health_ok(monkeypatch):
    monkeypatch.setattr(
        main_mod,
        "check_db_health",
        lambda: {"status": "connected", "pgvector": True, "tables": 6},
    )

    async def fake_bucket():
        return {"status": "connected", "bucket": "kb-pdfs", "public": False}

    monkeypatch.setattr(main_mod, "check_bucket_health", fake_bucket)
    monkeypatch.setattr(main_mod, "init_db_pool", lambda: None)
    monkeypatch.setattr(main_mod, "close_db_pool", lambda: None)

    with TestClient(main_mod.app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["postgres"]["status"] == "connected"
    assert body["storage"]["status"] == "connected"


def test_health_degraded_when_unconfigured(monkeypatch):
    monkeypatch.setattr(
        main_mod,
        "check_db_health",
        lambda: {"status": "unconfigured", "detail": "DATABASE_URL missing"},
    )

    async def fake_bucket():
        return {"status": "unconfigured", "bucket": "kb-pdfs"}

    monkeypatch.setattr(main_mod, "check_bucket_health", fake_bucket)
    monkeypatch.setattr(main_mod, "init_db_pool", lambda: None)
    monkeypatch.setattr(main_mod, "close_db_pool", lambda: None)

    with TestClient(main_mod.app) as client:
        resp = client.get("/health")
    assert resp.status_code == 503
    assert resp.json()["status"] == "degraded"
