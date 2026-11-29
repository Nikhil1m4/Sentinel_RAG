"""Unit tests for Milestone 3 admin auth, PDF review, and PyMuPDF chunking."""

from contextlib import contextmanager
from datetime import UTC, datetime

import pymupdf
from fastapi.testclient import TestClient

from app import admin as admin_mod
from app import auth as auth_mod
from app import ingest as ingest_mod
from app import main as main_mod
from app.config import Settings


def _make_two_page_pdf() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "API Gateway Runbook: ERR_504_GATEWAY recovery steps.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Verify upstream health checks and restart ingress pods.")
    data = doc.tobytes()
    doc.close()
    return data


class _FakeCursor:
    def __init__(self, fetchone_seq=None, fetchall_rows=None):
        self._fetchone_seq = list(fetchone_seq or [])
        self._fetchall_rows = fetchall_rows or []
        self.executed: list[tuple[str, object]] = []
        self.many_rows: list[tuple] = []

    def execute(self, sql: str, params=None):
        self.executed.append((sql, params))

    def executemany(self, sql: str, seq):
        self.executed.append((sql, f"BATCH({len(seq)})"))
        self.many_rows.extend(seq)

    def fetchone(self):
        return self._fetchone_seq.pop(0) if self._fetchone_seq else None

    def fetchall(self):
        return self._fetchall_rows

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeConn:
    def __init__(self, cursor: _FakeCursor):
        self.cur = cursor
        self.committed = False

    def cursor(self):
        return self.cur

    def commit(self):
        self.committed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _set_admin_key(monkeypatch, key: str = "test-secret-admin-key"):
    monkeypatch.setattr(auth_mod, "get_settings", lambda: Settings(admin_api_key=key))


def test_admin_requires_valid_key(monkeypatch):
    _set_admin_key(monkeypatch)
    monkeypatch.setattr(main_mod, "init_db_pool", lambda: None)
    monkeypatch.setattr(main_mod, "close_db_pool", lambda: None)

    with TestClient(main_mod.app) as client:
        assert client.get("/api/admin/submissions").status_code == 401
        assert (
            client.get("/api/admin/submissions", headers={"X-Admin-Key": "wrong"}).status_code
            == 401
        )


def test_admin_view_pdf_inline(monkeypatch):
    _set_admin_key(monkeypatch)
    pdf_bytes = _make_two_page_pdf()
    cur = _FakeCursor(fetchone_seq=[{"filename": "runbook.pdf", "storage_path": "doc-1.pdf"}])
    conn = _FakeConn(cur)

    @contextmanager
    def fake_conn():
        yield conn

    async def fake_download(path: str) -> bytes:
        assert path == "doc-1.pdf"
        return pdf_bytes

    monkeypatch.setattr(admin_mod, "get_conn", fake_conn)
    monkeypatch.setattr(admin_mod, "download_pdf", fake_download)
    monkeypatch.setattr(main_mod, "init_db_pool", lambda: None)
    monkeypatch.setattr(main_mod, "close_db_pool", lambda: None)

    with TestClient(main_mod.app) as client:
        resp = client.get(
            "/api/admin/docs/doc-1/file",
            headers={"X-Admin-Key": "test-secret-admin-key"},
        )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/pdf"
    assert "inline;" in resp.headers["content-disposition"]
    assert resp.content.startswith(b"%PDF-")


def test_admin_approve_chunks_pages_and_commits(monkeypatch):
    _set_admin_key(monkeypatch)
    pdf_bytes = _make_two_page_pdf()
    cur = _FakeCursor(
        fetchone_seq=[
            {
                "doc_id": "runbook-1",
                "title": "Gateway Runbook",
                "storage_path": "runbook-1.pdf",
                "allowed_roles": ["intern", "admin"],
                "page_count": 2,
                "status": "pending",
            }
        ]
    )
    conn = _FakeConn(cur)

    @contextmanager
    def fake_conn():
        yield conn

    async def fake_download(_: str) -> bytes:
        return pdf_bytes

    monkeypatch.setattr(ingest_mod, "get_conn", fake_conn)
    monkeypatch.setattr(ingest_mod, "download_pdf", fake_download)
    monkeypatch.setattr(ingest_mod, "embed_texts", lambda texts: [[0.1] * 384 for _ in texts])
    monkeypatch.setattr(main_mod, "init_db_pool", lambda: None)
    monkeypatch.setattr(main_mod, "close_db_pool", lambda: None)

    with TestClient(main_mod.app) as client:
        resp = client.post(
            "/api/admin/submissions/runbook-1/approve",
            headers={"X-Admin-Key": "test-secret-admin-key"},
            json={"allowed_roles": ["engineering"], "enrich_questions": False},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "approved"
    assert body["chunk_count"] == 2
    assert body["allowed_roles"] == ["engineering", "admin"]
    assert conn.committed is True
    assert [row[2] for row in cur.many_rows] == [1, 2]


def test_admin_reject_submission(monkeypatch):
    _set_admin_key(monkeypatch)
    fake_row = {
        "doc_id": "bad-doc-1",
        "title": "Bad Doc",
        "filename": "bad.pdf",
        "status": "rejected",
        "uploaded_by_role": "intern",
        "allowed_roles": ["intern", "admin"],
        "page_count": 1,
        "chunk_count": 0,
        "rejection_reason": "Outdated policy",
        "created_at": datetime.now(UTC),
    }
    cur = _FakeCursor(fetchone_seq=[fake_row])
    conn = _FakeConn(cur)

    @contextmanager
    def fake_conn():
        yield conn

    monkeypatch.setattr(admin_mod, "get_conn", fake_conn)
    monkeypatch.setattr(main_mod, "init_db_pool", lambda: None)
    monkeypatch.setattr(main_mod, "close_db_pool", lambda: None)

    with TestClient(main_mod.app) as client:
        resp = client.post(
            "/api/admin/submissions/bad-doc-1/reject",
            headers={"X-Admin-Key": "test-secret-admin-key"},
            json={"reason": "Outdated policy"},
        )

    assert resp.status_code == 200
    assert resp.json()["status"] == "rejected"
    assert resp.json()["chunk_count"] == 0
    assert conn.committed is True
