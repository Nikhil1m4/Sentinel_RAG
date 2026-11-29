"""Admin PDF approval, optional question enrichment, and ACID Postgres indexing."""

import json

from fastapi import HTTPException, status
from groq import Groq, GroqError

from app.cache import invalidate_cache
from app.config import get_settings
from app.db import get_conn
from app.embeddings import embed_texts, format_pgvector
from app.pdf_parser import extract_and_chunk_pdf
from app.schemas import RoleName
from app.storage import download_pdf


def _generate_hypothetical_questions(chunk_text: str) -> str:
    """Optionally append 2 short hypothetical questions to improve semantic recall."""
    settings = get_settings()
    if not settings.groq_api_key or "<your_groq_api_key>" in settings.groq_api_key:
        return chunk_text
    try:
        client = Groq(api_key=settings.groq_api_key)
        resp = client.chat.completions.create(
            model=settings.rewrite_model,
            messages=[
                {
                    "role": "system",
                    "content": "Generate 2 concise questions this excerpt answers. Output only the 2 questions, one per line.",
                },
                {"role": "user", "content": chunk_text[:1200]},
            ],
            temperature=0.2,
            max_tokens=80,
        )
        questions = (resp.choices[0].message.content or "").strip()
        if questions:
            return f"{chunk_text}\nQuestions:\n{questions}"
    except GroqError:
        pass
    return chunk_text


def _ensure_admin_role(roles: list[RoleName]) -> list[RoleName]:
    deduped: list[RoleName] = []
    for r in [*roles, "admin"]:
        if r not in deduped:
            deduped.append(r)  # type: ignore[arg-type]
    return deduped


async def approve_and_index_document(
    doc_id: str,
    override_roles: list[RoleName] | None = None,
    enrich_questions: bool = False,
    target_words: int = 240,
    overlap_words: int = 40,
    audit_action: str = "APPROVE_DOC",
) -> dict:
    """Download PDF from Storage, chunk page-by-page, embed, and commit atomically."""
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT doc_id, title, storage_path, allowed_roles, page_count, status
            FROM documents
            WHERE doc_id = %s;
            """,
            (doc_id,),
        )
        doc_row = cur.fetchone()

    if not doc_row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    final_roles = _ensure_admin_role(override_roles or doc_row["allowed_roles"])
    pdf_bytes = await download_pdf(doc_row["storage_path"])

    try:
        chunks = extract_and_chunk_pdf(
            pdf_bytes,
            doc_row["title"],
            target_words=target_words,
            overlap_words=overlap_words,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc

    contents = [
        _generate_hypothetical_questions(c.content) if enrich_questions else c.content
        for c in chunks
    ]
    vectors = embed_texts(contents)

    chunk_rows = [
        (
            doc_id,
            c.chunk_index,
            c.page_number,
            c.section,
            text,
            final_roles,
            format_pgvector(vec),
        )
        for c, text, vec in zip(chunks, contents, vectors, strict=True)
    ]

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM chunks WHERE doc_id = %s;", (doc_id,))
        cur.executemany(
            """
            INSERT INTO chunks (
              doc_id, chunk_index, page_number, section, content, allowed_roles, embedding
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s::vector);
            """,
            chunk_rows,
        )
        cur.execute(
            """
            UPDATE documents
            SET status = 'approved',
                allowed_roles = %s,
                chunk_count = %s,
                rejection_reason = NULL,
                updated_at = NOW()
            WHERE doc_id = %s;
            """,
            (final_roles, len(chunk_rows), doc_id),
        )
        cur.execute(
            """
            INSERT INTO admin_audit_logs (action, target_id, details)
            VALUES (%s, %s, %s::jsonb);
            """,
            (
                audit_action,
                doc_id,
                json.dumps(
                    {
                        "allowed_roles": final_roles,
                        "chunk_count": len(chunk_rows),
                        "enriched": enrich_questions,
                        "target_words": target_words,
                    }
                ),
            ),
        )
        conn.commit()

    invalidate_cache()
    return {
        "doc_id": doc_id,
        "status": "approved",
        "allowed_roles": final_roles,
        "page_count": doc_row["page_count"],
        "chunk_count": len(chunk_rows),
        "enriched": enrich_questions,
    }
