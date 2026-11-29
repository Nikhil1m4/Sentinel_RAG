"""Unit tests for Milestone 2 member PDF upload and quarantine flow."""

from contextlib import contextmanager
from datetime import UTC, datetime

import pymupdf
from fastapi.testclient import TestClient

from app import main as main_mod
from app import submissions as sub_mod


def _make_sample_pdf(pages: int = 2) -> bytes:
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"SentinelRAG sample text page {i + 1}")
    data = doc.tobytes()
    doc.close()
    return data


class _FakeCursor:
    def __init__(self, rows_out: list[dict] | None = None):
        self.queries: list[tuple[str, tuple | None]] = []
        self._rows_out = rows_out or []

    def execute(self, sql: str, params=None):
        self.queries.append((sql, params))

    def fetchone(self):
        return self._rows_out[0] if self._rows_out else None

    def fetchall(self):
        return self._rows_out

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeConn:
    def __init__(self, rows_out: list[dict] | None = None):
        self.cur = _FakeCursor(rows_out)
        self.committed = False

    def cursor(self):
        return self.cur

    def commit(self):
        self.committed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_submit_valid_pdf_quarantined(monkeypatch):
    uploaded_objects: list[tuple[str, int]] = []
    fake_row = {
        "doc_id": "test-policy-12345678",
        "title": "Test Policy",
        "filename": "evil.pdf",
        "status": "pending",
        "uploaded_by_role": "intern",
        "allowed_roles": ["engineering", "admin"],
        "page_count": 2,
        "chunk_count": 0,
        "rejection_reason": None,
        "created_at": datetime.now(UTC),
    }
    fake_conn = _FakeConn([fake_row])

    @contextmanager
    def fake_get_conn():
        yield fake_conn

    async def fake_upload(object_path: str, pdf_bytes: bytes):
        uploaded_objects.append((object_path, len(pdf_bytes)))

    monkeypatch.setattr(sub_mod, "get_conn", fake_get_conn)
    monkeypatch.setattr(sub_mod, "upload_pdf", fake_upload)
    monkeypatch.setattr(main_mod, "init_db_pool", lambda: None)
    monkeypatch.setattr(main_mod, "close_db_pool", lambda: None)

    pdf_bytes = _make_sample_pdf(2)
    with TestClient(main_mod.app) as client:
        resp = client.post(
            "/api/submissions",
            files={"file": ("../../evil.pdf", pdf_bytes, "application/pdf")},
            data={
                "title": "Test Policy",
                "suggested_roles": "engineering",
                "uploaded_by_role": "intern",
            },
        )

    assert resp.status_code == 201
    body = resp.json()
    assert body["status"] == "pending"
    assert body["chunk_count"] == 0
    assert body["page_count"] == 2
    assert body["filename"] == "evil.pdf"
    assert len(uploaded_objects) == 1
    assert fake_conn.committed is True


def test_rejects_spoofed_pdf_magic_bytes(monkeypatch):
    monkeypatch.setattr(main_mod, "init_db_pool", lambda: None)
    monkeypatch.setattr(main_mod, "close_db_pool", lambda: None)

    with TestClient(main_mod.app) as client:
        resp = client.post(
            "/api/submissions",
            files={"file": ("fake.pdf", b"not a real pdf payload", "application/pdf")},
            data={"title": "Fake PDF", "suggested_roles": "intern"},
        )
    assert resp.status_code == 400
    assert "%PDF-" in resp.json()["detail"]


def test_rejects_oversized_pdf(monkeypatch):
    monkeypatch.setattr(main_mod, "init_db_pool", lambda: None)
    monkeypatch.setattr(main_mod, "close_db_pool", lambda: None)

    big_payload = b"%PDF-1.4\n" + (b"0" * (11 * 1024 * 1024))
    with TestClient(main_mod.app) as client:
        resp = client.post(
            "/api/submissions",
            files={"file": ("huge.pdf", big_payload, "application/pdf")},
            data={"title": "Huge PDF", "suggested_roles": "intern"},
        )
    assert resp.status_code == 413


def test_list_my_submissions(monkeypatch):
    fake_row = {
        "doc_id": "handbook-1234",
        "title": "Handbook",
        "filename": "handbook.pdf",
        "status": "pending",
        "uploaded_by_role": "intern",
        "allowed_roles": ["intern", "admin"],
        "page_count": 3,
        "chunk_count": 0,
        "rejection_reason": None,
        "created_at": datetime.now(UTC),
    }
    fake_conn = _FakeConn([fake_row])

    @contextmanager
    def fake_get_conn():
        yield fake_conn

    monkeypatch.setattr(sub_mod, "get_conn", fake_get_conn)
    monkeypatch.setattr(main_mod, "init_db_pool", lambda: None)
    monkeypatch.setattr(main_mod, "close_db_pool", lambda: None)

    with TestClient(main_mod.app) as client:
        resp = client.get("/api/submissions/mine?uploaded_by_role=intern")

    assert resp.status_code == 200
    assert resp.json()["total"] == 1
    assert resp.json()["items"][0]["status"] == "pending"
