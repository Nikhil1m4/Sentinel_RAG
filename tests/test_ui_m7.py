"""Unit tests for Milestone 7 unified Web UI serving."""

from fastapi.testclient import TestClient

from app import main as main_mod


def test_serves_unified_web_ui(monkeypatch):
    monkeypatch.setattr(main_mod, "init_db_pool", lambda: None)
    monkeypatch.setattr(main_mod, "close_db_pool", lambda: None)

    with TestClient(main_mod.app) as client:
        resp = client.get("/")

    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "SentinelRAG" in resp.text
    assert "/api/chat" in resp.text
    assert "/api/admin/metrics" in resp.text
