"""Admin review, PDF preview, full Chunk CRUD, RBAC edits, and Performance Metrics."""

import json
import uuid
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from app.auth import require_admin
from app.cache import invalidate_cache
from app.db import get_conn
from app.embeddings import embed_texts, format_pgvector
from app.ingest import approve_and_index_document
from app.schemas import (
    ApproveOut,
    ApproveRequest,
    ChunkItemOut,
    ChunkListOut,
    ChunkUpdateRequest,
    RechunkRequest,
    RejectRequest,
    RolesUpdateRequest,
    SubmissionListOut,
    SubmissionOut,
)
from app.storage import delete_pdf, download_pdf

router = APIRouter(
    prefix="/api/admin",
    tags=["admin"],
    dependencies=[Depends(require_admin)],
)


def _validate_uuid(raw_id: str, label: str = "chunk_id") -> None:
    try:
        uuid.UUID(raw_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {label} UUID.",
        ) from exc


@router.get("/submissions", response_model=SubmissionListOut)
def list_submissions(
    status_filter: Annotated[
        Literal["pending", "approved", "rejected", "all"],
        Query(),
    ] = "pending",
) -> SubmissionListOut:
    """List submitted PDFs filtered by review status."""
    with get_conn() as conn, conn.cursor() as cur:
        if status_filter == "all":
            cur.execute(
                """
                SELECT doc_id, title, filename, status, uploaded_by_role,
                       allowed_roles, page_count, chunk_count, rejection_reason, created_at
                FROM documents
                ORDER BY updated_at DESC
                LIMIT 100;
                """
            )
        else:
            cur.execute(
                """
                SELECT doc_id, title, filename, status, uploaded_by_role,
                       allowed_roles, page_count, chunk_count, rejection_reason, created_at
                FROM documents
                WHERE status = %s
                ORDER BY updated_at DESC
                LIMIT 100;
                """,
                (status_filter,),
            )
        rows = cur.fetchall()
    items = [SubmissionOut(**r) for r in rows]
    return SubmissionListOut(items=items, total=len(items))


@router.get("/docs", response_model=SubmissionListOut)
def list_all_docs() -> SubmissionListOut:
    """List all documents across all statuses for the Admin console."""
    return list_submissions(status_filter="all")


@router.get("/docs/{doc_id}/file")
async def admin_view_pdf(doc_id: str) -> Response:
    """Stream any PDF (pending, approved, or rejected) inline for Admin review."""
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT filename, storage_path FROM documents WHERE doc_id = %s;",
            (doc_id,),
        )
        row = cur.fetchone()
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    pdf_bytes = await download_pdf(row["storage_path"])
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{row["filename"]}"'},
    )


@router.post("/submissions/{doc_id}/approve", response_model=ApproveOut)
async def approve_submission(
    doc_id: str,
    body: ApproveRequest | None = None,
) -> ApproveOut:
    """Approve a pending PDF, extract page-aware chunks, embed, and index atomically."""
    req = body or ApproveRequest()
    result = await approve_and_index_document(
        doc_id=doc_id,
        override_roles=req.allowed_roles,
        enrich_questions=req.enrich_questions,
        audit_action="APPROVE_DOC",
    )
    return ApproveOut(**result)


@router.post("/submissions/{doc_id}/reject", response_model=SubmissionOut)
def reject_submission(doc_id: str, body: RejectRequest) -> SubmissionOut:
    """Reject a pending PDF without indexing any chunks."""
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM chunks WHERE doc_id = %s;", (doc_id,))
        cur.execute(
            """
            UPDATE documents
            SET status = 'rejected',
                chunk_count = 0,
                rejection_reason = %s,
                updated_at = NOW()
            WHERE doc_id = %s
            RETURNING doc_id, title, filename, status, uploaded_by_role,
                      allowed_roles, page_count, chunk_count, rejection_reason, created_at;
            """,
            (body.reason.strip(), doc_id),
        )
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        cur.execute(
            """
            INSERT INTO admin_audit_logs (action, target_id, details)
            VALUES ('REJECT_DOC', %s, %s::jsonb);
            """,
            (doc_id, json.dumps({"reason": body.reason.strip()})),
        )
        conn.commit()
    invalidate_cache()
    return SubmissionOut(**row)


@router.get("/docs/{doc_id}/chunks", response_model=ChunkListOut)
def list_doc_chunks(doc_id: str) -> ChunkListOut:
    """Inspect all indexed chunks belonging to a document."""
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("SELECT doc_id FROM documents WHERE doc_id = %s;", (doc_id,))
        if not cur.fetchone():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        cur.execute(
            """
            SELECT chunk_id::text, doc_id, chunk_index, page_number,
                   section, content, allowed_roles
            FROM chunks
            WHERE doc_id = %s
            ORDER BY page_number ASC, chunk_index ASC;
            """,
            (doc_id,),
        )
        rows = cur.fetchall()
    items = [ChunkItemOut(**r) for r in rows]
    return ChunkListOut(doc_id=doc_id, items=items, total=len(items))


@router.patch("/chunks/{chunk_id}", response_model=ChunkItemOut)
def update_single_chunk(chunk_id: str, body: ChunkUpdateRequest) -> ChunkItemOut:
    """Edit one chunk's text and re-embed only that chunk atomically."""
    _validate_uuid(chunk_id, "chunk_id")
    new_text = body.content.strip()
    new_vec = format_pgvector(embed_texts([new_text])[0])

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            UPDATE chunks
            SET content = %s,
                embedding = %s::vector
            WHERE chunk_id = %s::uuid
            RETURNING chunk_id::text, doc_id, chunk_index, page_number,
                      section, content, allowed_roles;
            """,
            (new_text, new_vec, chunk_id),
        )
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chunk not found.")
        cur.execute(
            "UPDATE documents SET updated_at = NOW() WHERE doc_id = %s;",
            (row["doc_id"],),
        )
        cur.execute(
            """
            INSERT INTO admin_audit_logs (action, target_id, details)
            VALUES ('UPDATE_CHUNK', %s, %s::jsonb);
            """,
            (chunk_id, json.dumps({"doc_id": row["doc_id"]})),
        )
        conn.commit()
    invalidate_cache()
    return ChunkItemOut(**row)


@router.post("/docs/{doc_id}/rechunk", response_model=ApproveOut)
async def rechunk_document(doc_id: str, body: RechunkRequest) -> ApproveOut:
    """Re-extract and re-chunk a document from its stored PDF with custom settings."""
    result = await approve_and_index_document(
        doc_id=doc_id,
        override_roles=None,
        enrich_questions=body.enrich_questions,
        target_words=body.target_words,
        overlap_words=body.overlap_words,
        audit_action="RECHUNK_DOC",
    )
    return ApproveOut(**result)


@router.patch("/docs/{doc_id}/roles", response_model=SubmissionOut)
def update_doc_roles(doc_id: str, body: RolesUpdateRequest) -> SubmissionOut:
    """Update allowed_roles on a document and all its chunks without re-embedding."""
    roles: list[str] = []
    for r in [*body.allowed_roles, "admin"]:
        if r not in roles:
            roles.append(r)

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            UPDATE documents
            SET allowed_roles = %s,
                updated_at = NOW()
            WHERE doc_id = %s
            RETURNING doc_id, title, filename, status, uploaded_by_role,
                      allowed_roles, page_count, chunk_count, rejection_reason, created_at;
            """,
            (roles, doc_id),
        )
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        cur.execute(
            "UPDATE chunks SET allowed_roles = %s WHERE doc_id = %s;",
            (roles, doc_id),
        )
        cur.execute(
            """
            INSERT INTO admin_audit_logs (action, target_id, details)
            VALUES ('UPDATE_ROLES', %s, %s::jsonb);
            """,
            (doc_id, json.dumps({"allowed_roles": roles})),
        )
        conn.commit()
    invalidate_cache()
    return SubmissionOut(**row)


@router.delete("/chunks/{chunk_id}")
def delete_single_chunk(chunk_id: str) -> dict:
    """Delete one specific chunk and decrement its parent document's chunk_count."""
    _validate_uuid(chunk_id, "chunk_id")
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            "DELETE FROM chunks WHERE chunk_id = %s::uuid RETURNING doc_id;",
            (chunk_id,),
        )
        deleted = cur.fetchone()
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Chunk not found.")
        doc_id = deleted["doc_id"]
        cur.execute(
            """
            UPDATE documents
            SET chunk_count = GREATEST(chunk_count - 1, 0),
                updated_at = NOW()
            WHERE doc_id = %s
            RETURNING chunk_count;
            """,
            (doc_id,),
        )
        remaining = cur.fetchone()["chunk_count"]
        cur.execute(
            """
            INSERT INTO admin_audit_logs (action, target_id, details)
            VALUES ('DELETE_CHUNK', %s, %s::jsonb);
            """,
            (chunk_id, json.dumps({"doc_id": doc_id, "remaining_chunks": remaining})),
        )
        conn.commit()
    invalidate_cache()
    return {"deleted_chunk_id": chunk_id, "doc_id": doc_id, "remaining_chunks": remaining}


@router.delete("/docs/{doc_id}")
async def delete_document(doc_id: str) -> dict:
    """Delete a document, cascade-delete all chunks, and remove its PDF from Storage."""
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            "DELETE FROM documents WHERE doc_id = %s RETURNING storage_path, title;",
            (doc_id,),
        )
        deleted = cur.fetchone()
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        cur.execute(
            """
            INSERT INTO admin_audit_logs (action, target_id, details)
            VALUES ('DELETE_DOC', %s, %s::jsonb);
            """,
            (doc_id, json.dumps({"title": deleted["title"]})),
        )
        conn.commit()

    await delete_pdf(deleted["storage_path"])
    invalidate_cache()
    return {"deleted_doc_id": doc_id, "storage_deleted": deleted["storage_path"]}


@router.get("/metrics")
def get_admin_metrics() -> dict:
    """Return knowledge base counts, P50/P95 latencies, cost, quality signals, and audit logs."""
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT
              COUNT(*) FILTER (WHERE status = 'pending')::int AS pending_docs,
              COUNT(*) FILTER (WHERE status = 'approved')::int AS approved_docs,
              COUNT(*) FILTER (WHERE status = 'rejected')::int AS rejected_docs,
              COALESCE(SUM(chunk_count), 0)::int AS total_chunks,
              COALESCE(SUM(page_count), 0)::int AS total_pages
            FROM documents;
            """
        )
        kb = cur.fetchone()

        cur.execute(
            """
            SELECT
              COUNT(*)::int AS total_queries,
              COUNT(*) FILTER (WHERE cache_hit)::int AS cache_hits,
              COUNT(*) FILTER (WHERE refused)::int AS refusals,
              COUNT(*) FILTER (WHERE retried)::int AS retries,
              COALESCE(SUM(cost_usd), 0)::float AS total_cost_usd,
              COUNT(*) FILTER (WHERE feedback = 1)::int AS thumbs_up,
              COUNT(*) FILTER (WHERE feedback = -1)::int AS thumbs_down,
              COALESCE(percentile_cont(0.5) WITHIN GROUP (ORDER BY embed_ms), 0)::float AS embed_p50,
              COALESCE(percentile_cont(0.5) WITHIN GROUP (ORDER BY db_ms), 0)::float AS db_p50,
              COALESCE(percentile_cont(0.5) WITHIN GROUP (ORDER BY rerank_ms), 0)::float AS rerank_p50,
              COALESCE(percentile_cont(0.5) WITHIN GROUP (ORDER BY ttft_ms), 0)::float AS ttft_p50,
              COALESCE(percentile_cont(0.5) WITHIN GROUP (ORDER BY total_ms), 0)::float AS total_p50,
              COALESCE(percentile_cont(0.95) WITHIN GROUP (ORDER BY total_ms), 0)::float AS total_p95
            FROM query_logs;
            """
        )
        q = cur.fetchone()

        cur.execute(
            """
            SELECT trace_id::text, user_role, raw_query, top_score,
                   refused, feedback, total_ms, created_at
            FROM query_logs
            WHERE refused = TRUE OR feedback = -1 OR (top_score IS NOT NULL AND top_score < 0.25)
            ORDER BY created_at DESC
            LIMIT 10;
            """
        )
        low_score = cur.fetchall()

        cur.execute(
            """
            SELECT id, action, target_id, details, created_at
            FROM admin_audit_logs
            ORDER BY id DESC
            LIMIT 15;
            """
        )
        audit_logs = cur.fetchall()

    total_q = max(q["total_queries"], 1)
    return {
        "knowledge_base": kb,
        "latencies_ms": {
            "embed_p50": round(q["embed_p50"], 2),
            "db_p50": round(q["db_p50"], 2),
            "rerank_p50": round(q["rerank_p50"], 2),
            "ttft_p50": round(q["ttft_p50"], 2),
            "total_p50": round(q["total_p50"], 2),
            "total_p95": round(q["total_p95"], 2),
        },
        "efficiency": {
            "total_queries": q["total_queries"],
            "cache_hits": q["cache_hits"],
            "cache_hit_rate": round(q["cache_hits"] / total_q, 4),
            "refusals": q["refusals"],
            "refusal_rate": round(q["refusals"] / total_q, 4),
            "retries": q["retries"],
            "total_cost_usd": round(q["total_cost_usd"], 6),
            "avg_cost_usd": round(q["total_cost_usd"] / total_q, 6),
            "thumbs_up": q["thumbs_up"],
            "thumbs_down": q["thumbs_down"],
        },
        "low_score_queries": low_score,
        "recent_audit_logs": audit_logs,
    }
