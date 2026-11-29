"""Online RAG chat SSE endpoint, session history retrieval, and user feedback."""

import json
import time
import uuid
from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from groq import GroqError

from app.cache import CachedAnswer, get_cached_answer, set_cached_answer
from app.config import get_settings
from app.db import get_conn
from app.generate import REFUSAL_TEXT, log_query_trace, stream_grounded_answer
from app.guardrails import check_input_guardrail, verify_citations
from app.history import (
    get_or_create_session,
    rewrite_query,
    route_and_rewrite,
    save_turn,
)
from app.rerank import rerank_chunks
from app.retrieve import hybrid_search
from app.schemas import ChatRequest, FeedbackRequest, RoleName

router = APIRouter(prefix="/api", tags=["rag"])

# FlashRank TinyBERT outputs small positive probabilities (0.002-0.05) on short/tabular PDFs.
_MIN_RERANK_SCORE = 0.001


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _serialize_chunks(chunks: list[dict]) -> list[dict]:
    return [
        {
            "citation_id": c["citation_id"],
            "chunk_id": c["chunk_id"],
            "doc_id": c["doc_id"],
            "title": c["title"],
            "page_number": c["page_number"],
            "section": c["section"],
            "content": c["content"],
            "rrf_score": round(float(c["rrf_score"]), 5),
            "rerank_score": float(c["rerank_score"]),
        }
        for c in chunks
    ]


@router.post("/chat")
def chat_rag(body: ChatRequest) -> StreamingResponse:
    """Execute the 10-step RBAC Hybrid RAG pipeline and stream SSE events."""
    session_id, history = get_or_create_session(body.session_id, body.user_role)
    trace_id = str(uuid.uuid4())
    t_req = time.perf_counter()

    def event_stream() -> Iterator[str]:
        # Step 1: Input security guardrail & instant greeting fast-path
        blocked_msg = check_input_guardrail(body.query)
        if blocked_msg:
            total_ms = round((time.perf_counter() - t_req) * 1000.0, 2)
            yield _sse("token", {"delta": blocked_msg})
            log_query_trace(
                trace_id=trace_id,
                user_role=body.user_role,
                raw_query=body.query,
                rewritten_q=body.query,
                embed_ms=0.0,
                db_ms=0.0,
                rerank_ms=0.0,
                ttft_ms=total_ms,
                total_ms=total_ms,
                top_score=None,
                retried=False,
                cache_hit=False,
                refused=True,
                cost_usd=0.0,
            )
            yield _sse(
                "trace",
                {
                    "trace_id": trace_id,
                    "session_id": session_id,
                    "rewritten_query": body.query,
                    "retried": False,
                    "cache_hit": False,
                    "refused": True,
                    "embed_ms": 0.0,
                    "db_ms": 0.0,
                    "rerank_ms": 0.0,
                    "ttft_ms": total_ms,
                    "total_ms": total_ms,
                    "cost_usd": 0.0,
                    "chunks": [],
                },
            )
            yield _sse("done", {})
            return

        # Step 2-3: Dual-Model Frontline 20B Router (CHITCHAT vs DOC_QUERY + rewrite)
        intent, routed_output, rewrite_tokens = route_and_rewrite(
            body.query, history, body.user_role
        )
        router_cost = round(rewrite_tokens * 0.08 / 1_000_000, 6)
        settings = get_settings()

        if intent == "CHITCHAT":
            total_ms = round((time.perf_counter() - t_req) * 1000.0, 2)
            yield _sse("token", {"delta": routed_output})
            save_turn(session_id, body.query, routed_output, [], trace_id)
            log_query_trace(
                trace_id=trace_id,
                user_role=body.user_role,
                raw_query=body.query,
                rewritten_q=body.query,
                embed_ms=0.0,
                db_ms=0.0,
                rerank_ms=0.0,
                ttft_ms=total_ms,
                total_ms=total_ms,
                top_score=None,
                retried=False,
                cache_hit=False,
                refused=False,
                cost_usd=router_cost,
            )
            yield _sse(
                "trace",
                {
                    "trace_id": trace_id,
                    "session_id": session_id,
                    "route": f"{settings.rewrite_model} (CHITCHAT)",
                    "rewritten_query": body.query,
                    "retried": False,
                    "cache_hit": False,
                    "refused": False,
                    "embed_ms": 0.0,
                    "db_ms": 0.0,
                    "rerank_ms": 0.0,
                    "ttft_ms": total_ms,
                    "total_ms": total_ms,
                    "cost_usd": router_cost,
                    "chunks": [],
                },
            )
            yield _sse("done", {})
            return

        rewritten_q = routed_output

        # Step 4: Role-scoped cache check
        cached = get_cached_answer(body.user_role, rewritten_q)
        if cached is not None:
            total_ms = round((time.perf_counter() - t_req) * 1000.0, 2)
            yield _sse("token", {"delta": cached.answer})
            save_turn(session_id, body.query, cached.answer, cached.chunks, trace_id)
            log_query_trace(
                trace_id=trace_id,
                user_role=body.user_role,
                raw_query=body.query,
                rewritten_q=cached.rewritten_query,
                embed_ms=0.0,
                db_ms=0.0,
                rerank_ms=0.0,
                ttft_ms=total_ms,
                total_ms=total_ms,
                top_score=cached.chunks[0]["rerank_score"] if cached.chunks else None,
                retried=False,
                cache_hit=True,
                refused=False,
                cost_usd=0.0,
            )
            yield _sse(
                "trace",
                {
                    "trace_id": trace_id,
                    "session_id": session_id,
                    "rewritten_query": cached.rewritten_query,
                    "retried": False,
                    "cache_hit": True,
                    "refused": False,
                    "embed_ms": 0.0,
                    "db_ms": 0.0,
                    "rerank_ms": 0.0,
                    "ttft_ms": total_ms,
                    "total_ms": total_ms,
                    "cost_usd": 0.0,
                    "chunks": cached.chunks,
                },
            )
            yield _sse("done", {})
            return

        # Step 5-7: Hybrid Search + FlashRank Rerank (+ 1x Self-Healing Retry)
        candidates, embed_ms, db_ms = hybrid_search(rewritten_q, body.user_role, match_count=20)
        top_chunks, rerank_ms = rerank_chunks(rewritten_q, candidates, top_k=5)
        retried = False

        top_score = top_chunks[0]["rerank_score"] if top_chunks else 0.0
        if not top_chunks or top_score < _MIN_RERANK_SCORE:
            retried = True
            broad_q, retry_tokens = rewrite_query(rewritten_q, history, broaden=True)
            rewrite_tokens += retry_tokens
            rewritten_q = broad_q
            c2, e2, d2 = hybrid_search(rewritten_q, body.user_role, match_count=20)
            r2, rr2 = rerank_chunks(rewritten_q, c2, top_k=5)
            embed_ms = round(embed_ms + e2, 2)
            db_ms = round(db_ms + d2, 2)
            rerank_ms = round(rerank_ms + rr2, 2)
            if r2 and r2[0]["rerank_score"] >= top_score:
                top_chunks = r2
                top_score = r2[0]["rerank_score"]

        # Confidence gate: refuse cleanly when no relevant authorized chunks exist
        if not top_chunks or top_score < _MIN_RERANK_SCORE:
            total_ms = round((time.perf_counter() - t_req) * 1000.0, 2)
            yield _sse("token", {"delta": REFUSAL_TEXT})
            save_turn(session_id, body.query, REFUSAL_TEXT, [], trace_id)
            log_query_trace(
                trace_id=trace_id,
                user_role=body.user_role,
                raw_query=body.query,
                rewritten_q=rewritten_q,
                embed_ms=embed_ms,
                db_ms=db_ms,
                rerank_ms=rerank_ms,
                ttft_ms=total_ms,
                total_ms=total_ms,
                top_score=top_score if top_chunks else None,
                retried=retried,
                cache_hit=False,
                refused=True,
                cost_usd=round(rewrite_tokens * 0.08 / 1_000_000, 6),
            )
            yield _sse(
                "trace",
                {
                    "trace_id": trace_id,
                    "session_id": session_id,
                    "rewritten_query": rewritten_q,
                    "retried": retried,
                    "cache_hit": False,
                    "refused": True,
                    "embed_ms": embed_ms,
                    "db_ms": db_ms,
                    "rerank_ms": rerank_ms,
                    "ttft_ms": total_ms,
                    "total_ms": total_ms,
                    "cost_usd": round(rewrite_tokens * 0.08 / 1_000_000, 6),
                    "chunks": [],
                },
            )
            yield _sse("done", {})
            return

        # Step 8-9: Stream Grounded Answer + Verify Citations
        parts: list[str] = []
        usage_meta = {"ttft_ms": 0.0, "cost_usd": 0.0}
        try:
            for token, meta in stream_grounded_answer(body.query, top_chunks, history):
                if token:
                    parts.append(token)
                    yield _sse("token", {"delta": token})
                if meta is not None:
                    usage_meta = meta
        except GroqError as exc:
            err_msg = f"LLM provider error: {exc}"
            yield _sse("token", {"delta": err_msg})
            yield _sse("done", {"error": True})
            return

        raw_answer = "".join(parts)
        verified_answer = verify_citations(raw_answer, len(top_chunks))
        refused = REFUSAL_TEXT.lower() in verified_answer.lower()
        serialized_chunks = _serialize_chunks(top_chunks)

        if not refused:
            set_cached_answer(
                body.user_role,
                rewritten_q,
                CachedAnswer(
                    answer=verified_answer,
                    chunks=serialized_chunks,
                    rewritten_query=rewritten_q,
                ),
            )

        total_ms = round((time.perf_counter() - t_req) * 1000.0, 2)
        total_cost = round(usage_meta["cost_usd"] + rewrite_tokens * 0.08 / 1_000_000, 6)
        save_turn(session_id, body.query, verified_answer, serialized_chunks, trace_id)
        log_query_trace(
            trace_id=trace_id,
            user_role=body.user_role,
            raw_query=body.query,
            rewritten_q=rewritten_q,
            embed_ms=embed_ms,
            db_ms=db_ms,
            rerank_ms=rerank_ms,
            ttft_ms=usage_meta["ttft_ms"],
            total_ms=total_ms,
            top_score=top_score,
            retried=retried,
            cache_hit=False,
            refused=refused,
            cost_usd=total_cost,
        )
        yield _sse(
            "trace",
            {
                "trace_id": trace_id,
                "session_id": session_id,
                "route": f"{settings.rewrite_model} -> {settings.llm_model}",
                "rewritten_query": rewritten_q,
                "retried": retried,
                "cache_hit": False,
                "refused": refused,
                "embed_ms": embed_ms,
                "db_ms": db_ms,
                "rerank_ms": rerank_ms,
                "ttft_ms": usage_meta["ttft_ms"],
                "total_ms": total_ms,
                "cost_usd": total_cost,
                "chunks": serialized_chunks,
            },
        )
        yield _sse("done", {})

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@router.get("/sessions/{session_id}")
def get_session_history(
    session_id: str,
    user_role: Annotated[RoleName, Query()] = "intern",
) -> dict:
    """Return sliding-window conversation history for an owned session."""
    sid, messages = get_or_create_session(session_id, user_role)
    return {"session_id": sid, "user_role": user_role, "messages": messages}


@router.post("/feedback")
def submit_feedback(body: FeedbackRequest) -> dict:
    """Record thumbs-up (1) or thumbs-down (-1) feedback on a query trace."""
    try:
        uuid.UUID(body.trace_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid trace_id UUID.",
        ) from exc

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            "UPDATE query_logs SET feedback = %s WHERE trace_id = %s::uuid RETURNING trace_id;",
            (body.feedback, body.trace_id),
        )
        updated = cur.fetchone()
        conn.commit()
    if not updated:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Trace not found.")
    return {"trace_id": body.trace_id, "feedback": body.feedback}
