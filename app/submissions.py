"""Member PDF upload and quarantine submission routes (Milestone 2)."""

import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Annotated

import httpx
import psycopg
import pymupdf
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile, status

from app.config import get_settings
from app.db import get_conn
from app.schemas import VALID_ROLES, RoleName, SubmissionListOut, SubmissionOut
from app.storage import delete_pdf, upload_pdf

router = APIRouter(prefix="/api/submissions", tags=["submissions"])


def parse_roles(raw_roles: str) -> list[RoleName]:
    """Parse and validate comma-separated roles, always granting admin access."""
    parts = [p.strip().lower() for p in raw_roles.split(",") if p.strip()]
    if not parts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one valid role is required.",
        )
    invalid = [p for p in parts if p not in VALID_ROLES]
    if invalid:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid role(s): {invalid}. Allowed: {list(VALID_ROLES)}",
        )
    deduped: list[RoleName] = []
    for r in [*parts, "admin"]:
        if r not in deduped:
            deduped.append(r)  # type: ignore[arg-type]
    return deduped


def validate_pdf_bytes(filename: str | None, raw_bytes: bytes, max_mb: int) -> tuple[str, int, str]:
    """Validate PDF magic header, size limit, filename safety, and readability."""
    safe_name = Path(filename or "document.pdf").name
    if not safe_name.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only .pdf files are accepted.",
        )
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded PDF is empty.",
        )
    max_bytes = max_mb * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"PDF exceeds maximum allowed size of {max_mb} MB.",
        )
    if not raw_bytes.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid PDF file header (missing %PDF- signature).",
        )

    try:
        with pymupdf.open(stream=raw_bytes, filetype="pdf") as pdf_doc:
            if pdf_doc.needs_pass:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Password-protected PDFs are not supported.",
                )
            page_count = pdf_doc.page_count
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Corrupt or unreadable PDF: {exc}",
        ) from exc

    if page_count < 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="PDF contains zero pages.",
        )

    content_hash = hashlib.sha256(raw_bytes).hexdigest()
    return safe_name, page_count, content_hash


def _make_doc_id(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:36] or "doc"
    return f"{slug}-{uuid.uuid4().hex[:8]}"


@router.post("", response_model=SubmissionOut, status_code=status.HTTP_201_CREATED)
async def submit_pdf(
    file: Annotated[UploadFile, File(...)],
    title: Annotated[str, Form(..., min_length=2, max_length=140)],
    suggested_roles: Annotated[str, Form()] = "intern,engineering,hr,admin",
    uploaded_by_role: Annotated[RoleName, Form()] = "intern",
) -> SubmissionOut:
    """Upload a member PDF into quarantine (status='pending', 0 chunks)."""
    settings = get_settings()
    raw_bytes = await file.read()
    safe_name, page_count, file_hash = validate_pdf_bytes(
        file.filename, raw_bytes, settings.max_pdf_mb
    )
    allowed_roles = parse_roles(suggested_roles)

    combined_hash = hashlib.sha256(
        f"{file_hash}:{','.join(sorted(allowed_roles))}".encode()
    ).hexdigest()
    doc_id = _make_doc_id(title)
    storage_path = f"{doc_id}.pdf"

    try:
        await upload_pdf(storage_path, raw_bytes)
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to store PDF in object storage: {exc}",
        ) from exc

    try:
        with get_conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents (
                  doc_id, title, filename, storage_path, content_hash,
                  status, uploaded_by_role, allowed_roles, page_count, chunk_count
                )
                VALUES (%s, %s, %s, %s, %s, 'pending', %s, %s, %s, 0)
                RETURNING doc_id, title, filename, status, uploaded_by_role,
                          allowed_roles, page_count, chunk_count, rejection_reason, created_at;
                """,
                (
                    doc_id,
                    title.strip(),
                    safe_name,
                    storage_path,
                    combined_hash,
                    uploaded_by_role,
                    allowed_roles,
                    page_count,
                ),
            )
            row = cur.fetchone()
            cur.execute(
                """
                INSERT INTO admin_audit_logs (action, target_id, details)
                VALUES ('SUBMIT', %s, %s::jsonb);
                """,
                (
                    doc_id,
                    json.dumps(
                        {
                            "filename": safe_name,
                            "uploaded_by_role": uploaded_by_role,
                            "page_count": page_count,
                        }
                    ),
                ),
            )
            conn.commit()
    except (psycopg.Error, RuntimeError) as exc:
        await delete_pdf(storage_path)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Database error saving submission: {exc}",
        ) from exc

    return SubmissionOut(**row)


@router.get("/mine", response_model=SubmissionListOut)
def list_my_submissions(
    uploaded_by_role: Annotated[RoleName, Query()] = "intern",
) -> SubmissionListOut:
    """List PDFs submitted by a given member role along with review status."""
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT doc_id, title, filename, status, uploaded_by_role,
                   allowed_roles, page_count, chunk_count, rejection_reason, created_at
            FROM documents
            WHERE uploaded_by_role = %s
            ORDER BY created_at DESC
            LIMIT 50;
            """,
            (uploaded_by_role,),
        )
        rows = cur.fetchall()
    items = [SubmissionOut(**r) for r in rows]
    return SubmissionListOut(items=items, total=len(items))
