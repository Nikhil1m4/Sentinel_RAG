"""Unit tests for Milestone 4 RBAC PDF library and anti-IDOR file streaming."""

from contextlib import contextmanager
from datetime import UTC, datetime

import pymupdf
from fastapi.testclient import TestClient

from app import docs_router as docs_mod
from app import main as main_mod
from app.config import Settings


def _make_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Confidential Engineering Runbook")
    data = doc.tobytes()
    doc.close()
    return data


class _FakeCursor:
    def __init__(self, one=None, many=None):
        self._one = one
        self._many = many or []
        self.last_params = None

    def execute(self, _sql: str, params=None):
        self.last_params = params

    def fetchone(self):
        return self._one

    def fetchall(self):
        return self._many

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeConn:
    def __init__(self, cur: _FakeCursor):
        self.cur = cur

    def cursor(self):
        return self.cur

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_list_approved_docs_passes_role(monkeypatch):
    row = {
        "doc_id": "handbook-1",
        "title": "Company Handbook",
        "filename": "handbook.pdf",
        "status": "approved",
        "uploaded_by_role": "hr",
        "allowed_roles": ["intern", "engineering", "hr", "admin"],
        "page_count": 2,
        "chunk_count": 3,
        "rejection_reason": None,
        "created_at": datetime.now(UTC),
    }
    cur = _FakeCursor(many=[row])

    @contextmanager
    def fake_conn():
        yield _FakeConn(cur)

    monkeypatch.setattr(docs_mod, "get_conn", fake_conn)
    monkeypatch.setattr(main_mod, "init_db_pool", lambda: None)
    monkeypatch.setattr(main_mod, "close_db_pool", lambda: None)

    with TestClient(main_mod.app) as client:
        resp = client.get("/api/docs?user_role=intern")

    assert resp.status_code == 200
    assert cur.last_params == ("intern",)
    assert resp.json()["total"] == 1


def test_blocks_idor_for_unauthorized_role(monkeypatch):
    cur = _FakeCursor(
        one={
            "doc_id": "hr-pay-1",
            "filename": "hr_compensation.pdf",
            "storage_path": "hr-pay-1.pdf",
            "status": "approved",
            "allowed_roles": ["hr", "admin"],
        }
    )

    @contextmanager
    def fake_conn():
        yield _FakeConn(cur)

    monkeypatch.setattr(docs_mod, "get_conn", fake_conn)
    monkeypatch.setattr(docs_mod, "get_settings", lambda: Settings(admin_api_key="real-key"))
    monkeypatch.setattr(main_mod, "init_db_pool", lambda: None)
    monkeypatch.setattr(main_mod, "close_db_pool", lambda: None)

    with TestClient(main_mod.app) as client:
        resp = client.get("/api/docs/hr-pay-1/file?user_role=intern")

    assert resp.status_code == 403


def test_blocks_pending_pdf_for_member(monkeypatch):
    cur = _FakeCursor(
        one={
            "doc_id": "pend-1",
            "filename": "draft.pdf",
            "storage_path": "pend-1.pdf",
            "status": "pending",
            "allowed_roles": ["intern", "admin"],
        }
    )

    @contextmanager
    def fake_conn():
        yield _FakeConn(cur)

    monkeypatch.setattr(docs_mod, "get_conn", fake_conn)
    monkeypatch.setattr(docs_mod, "get_settings", lambda: Settings(admin_api_key="real-key"))
    monkeypatch.setattr(main_mod, "init_db_pool", lambda: None)
    monkeypatch.setattr(main_mod, "close_db_pool", lambda: None)

    with TestClient(main_mod.app) as client:
        resp = client.get("/api/docs/pend-1/file?user_role=intern")

    assert resp.status_code == 403


def test_allows_authorized_member_and_admin_override(monkeypatch):
    pdf_bytes = _make_pdf()
    cur = _FakeCursor(
        one={
            "doc_id": "eng-1",
            "filename": "runbook.pdf",
            "storage_path": "eng-1.pdf",
            "status": "approved",
            "allowed_roles": ["engineering", "admin"],
        }
    )

    @contextmanager
    def fake_conn():
        yield _FakeConn(cur)

    async def fake_download(_: str) -> bytes:
        return pdf_bytes

    monkeypatch.setattr(docs_mod, "get_conn", fake_conn)
    monkeypatch.setattr(docs_mod, "download_pdf", fake_download)
    monkeypatch.setattr(docs_mod, "get_settings", lambda: Settings(admin_api_key="real-key"))
    monkeypatch.setattr(main_mod, "init_db_pool", lambda: None)
    monkeypatch.setattr(main_mod, "close_db_pool", lambda: None)

    with TestClient(main_mod.app) as client:
        ok_eng = client.get("/api/docs/eng-1/file?user_role=engineering")
        ok_adm = client.get(
            "/api/docs/eng-1/file?user_role=intern",
            headers={"X-Admin-Key": "real-key"},
        )

    assert ok_eng.status_code == 200
    assert ok_eng.headers["content-type"] == "application/pdf"
    assert ok_eng.content.startswith(b"%PDF-")
    assert ok_adm.status_code == 200
