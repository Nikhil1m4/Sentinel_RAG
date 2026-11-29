"""Approved-only hybrid retrieval via Supabase PostgreSQL match_chunks_hybrid RPC."""

import time

from app.db import get_conn
from app.embeddings import embed_texts, format_pgvector
from app.schemas import RoleName


def hybrid_search(
    query_text: str,
    user_role: RoleName,
    match_count: int = 20,
) -> tuple[list[dict], float, float]:
    """Embed query and run pre-filtered RBAC + approved-only hybrid RRF search."""
    t0 = time.perf_counter()
    vec = embed_texts([query_text])[0]
    embed_ms = (time.perf_counter() - t0) * 1000.0
    vec_literal = format_pgvector(vec)

    t1 = time.perf_counter()
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT * FROM match_chunks_hybrid(%s, %s::vector, %s, %s);",
            (query_text, vec_literal, user_role, match_count),
        )
        rows = cur.fetchall()
    db_ms = (time.perf_counter() - t1) * 1000.0

    candidates = [
        {
            "chunk_id": str(r["chunk_id"]),
            "doc_id": r["doc_id"],
            "title": r["title"],
            "page_number": int(r["page_number"]),
            "section": r["section"],
            "content": r["content"],
            "rrf_score": float(r["rrf_score"]),
        }
        for r in rows
    ]
    return candidates, round(embed_ms, 2), round(db_ms, 2)
