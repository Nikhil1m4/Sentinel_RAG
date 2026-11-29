"""Unit tests for Milestone 6 Admin Chunk CRUD, Role Updates, Cascade Delete & Metrics."""

from contextlib import contextmanager
from datetime import UTC, datetime

from fastapi.testclient import TestClient

from app import admin as admin_mod
from app import auth as auth_mod
from app import main as main_mod
from app.config import Settings


class _FakeCursor:
    def __init__(self, fetchone_seq=None, fetchall_seq=None):
        self._one = list(fetchone_seq or [])
        self._all = list(fetchall_seq or [])
        self.executed: list[tuple[str, object]] = []

    def execute(self, sql: str, params=None):
        self.executed.append((sql, params))

    def fetchone(self):
        return self._one.pop(0) if self._one else None

    def fetchall(self):
        return self._all.pop(0) if self._all else []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class _FakeConn:
    def __init__(self, cur: _FakeCursor):
        self.cur = cur
        self.committed = False

    def cursor(self):
        return self.cur

    def commit(self):
        self.committed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _set_admin(monkeypatch):
    monkeypatch.setattr(auth_mod, "get_settings", lambda: Settings(admin_api_key="adm-secret"))
    monkeypatch.setattr(main_mod, "init_db_pool", lambda: None)
    monkeypatch.setattr(main_mod, "close_db_pool", lambda: None)


def test_list_doc_chunks(monkeypatch):
    _set_admin(monkeypatch)
    cur = _FakeCursor(
        fetchone_seq=[{"doc_id": "doc-1"}],
        fetchall_seq=[
            [
                {
                    "chunk_id": "11111111-1111-1111-1111-111111111111",
                    "doc_id": "doc-1",
                    "chunk_index": 0,
                    "page_number": 1,
                    "section": "Page 1",
                    "content": "Chunk text",
                    "allowed_roles": ["engineering", "admin"],
                }
            ]
        ],
    )

    @contextmanager
    def fake_conn():
        yield _FakeConn(cur)

    monkeypatch.setattr(admin_mod, "get_conn", fake_conn)
    with TestClient(main_mod.app) as client:
        resp = client.get(
            "/api/admin/docs/doc-1/chunks",
            headers={"X-Admin-Key": "adm-secret"},
        )
    assert resp.status_code == 200
    assert resp.json()["total"] == 1
    assert resp.json()["items"][0]["page_number"] == 1


def test_update_single_chunk_reembeds(monkeypatch):
    _set_admin(monkeypatch)
    cid = "11111111-1111-1111-1111-111111111111"
    cur = _FakeCursor(
        fetchone_seq=[
            {
                "chunk_id": cid,
                "doc_id": "doc-1",
                "chunk_index": 0,
                "page_number": 1,
                "section": "Page 1",
                "content": "Updated engineering procedure text.",
                "allowed_roles": ["engineering", "admin"],
            }
        ]
    )
    conn = _FakeConn(cur)

    @contextmanager
    def fake_conn():
        yield conn

    monkeypatch.setattr(admin_mod, "get_conn", fake_conn)
    monkeypatch.setattr(admin_mod, "embed_texts", lambda texts: [[0.25] * 384 for _ in texts])

    with TestClient(main_mod.app) as client:
        resp = client.patch(
            f"/api/admin/chunks/{cid}",
            headers={"X-Admin-Key": "adm-secret"},
            json={"content": "Updated engineering procedure text."},
        )
    assert resp.status_code == 200
    assert resp.json()["content"] == "Updated engineering procedure text."
    assert conn.committed is True


def test_update_doc_roles_without_reembedding(monkeypatch):
    _set_admin(monkeypatch)
    cur = _FakeCursor(
        fetchone_seq=[
            {
                "doc_id": "doc-1",
                "title": "Policy",
                "filename": "policy.pdf",
                "status": "approved",
                "uploaded_by_role": "hr",
                "allowed_roles": ["intern", "admin"],
                "page_count": 2,
                "chunk_count": 3,
                "rejection_reason": None,
                "created_at": datetime.now(UTC),
            }
        ]
    )
    conn = _FakeConn(cur)

    @contextmanager
    def fake_conn():
        yield conn

    monkeypatch.setattr(admin_mod, "get_conn", fake_conn)
    with TestClient(main_mod.app) as client:
        resp = client.patch(
            "/api/admin/docs/doc-1/roles",
            headers={"X-Admin-Key": "adm-secret"},
            json={"allowed_roles": ["intern"]},
        )
    assert resp.status_code == 200
    assert resp.json()["allowed_roles"] == ["intern", "admin"]
    assert conn.committed is True


def test_delete_single_chunk_and_delete_whole_doc(monkeypatch):
    _set_admin(monkeypatch)
    cid = "22222222-2222-2222-2222-222222222222"
    cur_chunk = _FakeCursor(fetchone_seq=[{"doc_id": "doc-1"}, {"chunk_count": 2}])
    conn_chunk = _FakeConn(cur_chunk)

    @contextmanager
    def fake_conn_chunk():
        yield conn_chunk

    monkeypatch.setattr(admin_mod, "get_conn", fake_conn_chunk)
    with TestClient(main_mod.app) as client:
        r_del_c = client.delete(
            f"/api/admin/chunks/{cid}",
            headers={"X-Admin-Key": "adm-secret"},
        )
    assert r_del_c.status_code == 200
    assert r_del_c.json()["remaining_chunks"] == 2

    deleted_storage: list[str] = []
    cur_doc = _FakeCursor(fetchone_seq=[{"storage_path": "doc-1.pdf", "title": "Policy"}])
    conn_doc = _FakeConn(cur_doc)

    @contextmanager
    def fake_conn_doc():
        yield conn_doc

    async def fake_del_pdf(path: str):
        deleted_storage.append(path)

    monkeypatch.setattr(admin_mod, "get_conn", fake_conn_doc)
    monkeypatch.setattr(admin_mod, "delete_pdf", fake_del_pdf)

    with TestClient(main_mod.app) as client:
        r_del_d = client.delete(
            "/api/admin/docs/doc-1",
            headers={"X-Admin-Key": "adm-secret"},
        )
    assert r_del_d.status_code == 200
    assert deleted_storage == ["doc-1.pdf"]


def test_admin_metrics_endpoint(monkeypatch):
    _set_admin(monkeypatch)
    cur = _FakeCursor(
        fetchone_seq=[
            {"pending_docs": 1, "approved_docs": 3, "rejected_docs": 0, "total_chunks": 12, "total_pages": 6},
            {
                "total_queries": 10,
                "cache_hits": 3,
                "refusals": 2,
                "retries": 1,
                "total_cost_usd": 0.0042,
                "thumbs_up": 4,
                "thumbs_down": 1,
                "embed_p50": 11.2,
                "db_p50": 45.0,
                "rerank_p50": 62.5,
                "ttft_p50": 180.0,
                "total_p50": 310.0,
                "total_p95": 540.0,
            },
        ],
        fetchall_seq=[[], []],
    )

    @contextmanager
    def fake_conn():
        yield _FakeConn(cur)

    monkeypatch.setattr(admin_mod, "get_conn", fake_conn)
    with TestClient(main_mod.app) as client:
        resp = client.get("/api/admin/metrics", headers={"X-Admin-Key": "adm-secret"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["knowledge_base"]["approved_docs"] == 3
    assert body["efficiency"]["cache_hit_rate"] == 0.3
    assert body["latencies_ms"]["rerank_p50"] == 62.5
