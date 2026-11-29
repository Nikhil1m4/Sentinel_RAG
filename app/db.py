"""PostgreSQL connection pool and health verification helpers."""

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import get_settings

REQUIRED_TABLES = (
    "documents",
    "chunks",
    "chat_sessions",
    "chat_messages",
    "query_logs",
    "admin_audit_logs",
)

_pool: ConnectionPool | None = None


def init_db_pool() -> None:
    """Initialize the psycopg connection pool if DATABASE_URL is configured."""
    global _pool
    settings = get_settings()
    if not settings.database_url or "<project_ref>" in settings.database_url:
        _pool = None
        return

    # prepare_threshold=None disables server-side prepared statements for Supabase PgBouncer (:6543).
    _pool = ConnectionPool(
        conninfo=settings.database_url,
        min_size=1,
        max_size=8,
        open=True,
        kwargs={"row_factory": dict_row, "prepare_threshold": None},
    )


def close_db_pool() -> None:
    """Close the active PostgreSQL connection pool."""
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


@contextmanager
def get_conn() -> Iterator[Connection]:
    """Yield a pooled PostgreSQL connection."""
    if _pool is None:
        raise RuntimeError("Database pool is not initialized. Check DATABASE_URL in .env.")
    with _pool.connection() as conn:
        yield conn


def check_db_health() -> dict:
    """Verify database connectivity, pgvector extension, and required tables."""
    if _pool is None:
        return {"status": "unconfigured", "detail": "DATABASE_URL missing or placeholder in .env"}

    try:
        with get_conn() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1 AS ok;")
            cur.execute("SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname = 'vector') AS has_vec;")
            has_vector = bool(cur.fetchone()["has_vec"])

            cur.execute(
                """
                SELECT tablename
                FROM pg_tables
                WHERE schemaname = 'public' AND tablename = ANY(%s);
                """,
                (list(REQUIRED_TABLES),),
            )
            present = {row["tablename"] for row in cur.fetchall()}
            missing = [t for t in REQUIRED_TABLES if t not in present]

        if not has_vector or missing:
            return {
                "status": "incomplete_schema",
                "pgvector": has_vector,
                "missing_tables": missing,
            }
        return {"status": "connected", "pgvector": True, "tables": len(present)}
    except (psycopg.Error, RuntimeError) as exc:
        return {"status": "error", "detail": str(exc)}
