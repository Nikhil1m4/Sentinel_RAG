"""RBAC-protected member PDF library and anti-IDOR file streaming (Milestone 4)."""

import hmac
from typing import Annotated

from fastapi import APIRouter, Header, HTTPException, Query, Response, status

from app.config import get_settings
from app.db import get_conn
from app.schemas import RoleName, SubmissionListOut, SubmissionOut
from app.storage import download_pdf

router = APIRouter(prefix="/api/docs", tags=["docs"])


def _is_valid_admin(x_admin_key: str | None) -> bool:
    settings = get_settings()
    configured = settings.admin_api_key
    if not configured or configured == "change-this-strong-admin-secret":
        return False
    return bool(x_admin_key and hmac.compare_digest(x_admin_key, configured))


@router.get("", response_model=SubmissionListOut)
def list_approved_docs(
    user_role: Annotated[RoleName, Query()] = "intern",
) -> SubmissionListOut:
    """List approved PDFs accessible to the given member role."""
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT doc_id, title, filename, status, uploaded_by_role,
                   allowed_roles, page_count, chunk_count, rejection_reason, created_at
            FROM documents
            WHERE status = 'approved'
              AND %s = ANY(allowed_roles)
            ORDER BY updated_at DESC
            LIMIT 100;
            """,
            (user_role,),
        )
        rows = cur.fetchall()
    items = [SubmissionOut(**r) for r in rows]
    return SubmissionListOut(items=items, total=len(items))


@router.get("/{doc_id}/file")
async def view_approved_pdf(
    doc_id: str,
    user_role: Annotated[RoleName, Query()] = "intern",
    x_admin_key: Annotated[str | None, Header(alias="X-Admin-Key")] = None,
) -> Response:
    """Stream a PDF inline only if approved & authorized for user_role (or valid Admin)."""
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT doc_id, filename, storage_path, status, allowed_roles
            FROM documents
            WHERE doc_id = %s;
            """,
            (doc_id,),
        )
        row = cur.fetchone()

    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    if not _is_valid_admin(x_admin_key):
        if row["status"] != "approved":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Document is not approved for member viewing.",
            )
        if user_role not in row["allowed_roles"]:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user_role}' does not have access to this PDF.",
            )

    pdf_bytes = await download_pdf(row["storage_path"])
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{row["filename"]}"'},
    )
