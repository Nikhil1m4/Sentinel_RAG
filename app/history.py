"""Conversation session management, sliding-window history, and query rewriting."""

import json
import uuid

from fastapi import HTTPException, status
from groq import Groq, GroqError

from app.config import get_settings
from app.db import get_conn
from app.schemas import RoleName

_HISTORY_WINDOW = 6


def get_or_create_session(session_id: str | None, user_role: RoleName) -> tuple[str, list[dict]]:
    """Verify session role ownership or create a new session; return sliding window."""
    if not session_id:
        with get_conn() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO chat_sessions (user_role) VALUES (%s) RETURNING session_id::text;",
                (user_role,),
            )
            new_id = cur.fetchone()["session_id"]
            conn.commit()
        return new_id, []

    try:
        uuid.UUID(session_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid session_id UUID.",
        ) from exc

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT user_role FROM chat_sessions WHERE session_id = %s::uuid;",
            (session_id,),
        )
        sess = cur.fetchone()
        if not sess:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")
        if sess["user_role"] != user_role:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Session belongs to a different role.",
            )

        cur.execute(
            """
            SELECT sender, content, citations, trace_id::text, created_at
            FROM chat_messages
            WHERE session_id = %s::uuid
            ORDER BY id DESC
            LIMIT %s;
            """,
            (session_id, _HISTORY_WINDOW),
        )
        rows = list(reversed(cur.fetchall()))
    return session_id, rows


def save_turn(
    session_id: str,
    user_query: str,
    assistant_text: str,
    citations: list[dict],
    trace_id: str,
) -> None:
    """Persist user and assistant messages for a conversation turn."""
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO chat_messages (session_id, sender, content)
            VALUES (%s::uuid, 'user', %s);
            """,
            (session_id, user_query),
        )
        cur.execute(
            """
            INSERT INTO chat_messages (session_id, sender, content, citations, trace_id)
            VALUES (%s::uuid, 'assistant', %s, %s::jsonb, %s::uuid);
            """,
            (session_id, assistant_text, json.dumps(citations), trace_id),
        )
        conn.commit()


def route_and_rewrite(
    query: str,
    history: list[dict],
    user_role: str,
) -> tuple[str, str, int]:
    """Use the fast 20B model to classify CHITCHAT vs DOC_QUERY and rewrite follow-ups."""
    settings = get_settings()
    if not settings.groq_api_key or "<your_groq_api_key>" in settings.groq_api_key:
        return "DOC_QUERY", query, 0

    history_text = "\n".join(
        f"{m['sender']}: {m['content'][:250]}" for m in history[-4:]
    )
    system_prompt = (
        "You are a fast router for SentinelRAG, an enterprise PDF Q&A assistant. "
        f"The user's active role is '{user_role}'.\n"
        "Classify the latest message into:\n"
        '- "CHITCHAT": greetings, small talk (e.g. "hi", "how are you", "thanks", "who are you", "what can you do").\n'
        '- "DOC_QUERY": any question asking for facts, people, numbers, policies, errors, or follow-ups about documents.\n\n'
        "Return strict JSON only:\n"
        '{"intent": "CHITCHAT" | "DOC_QUERY", "output": "<friendly short reply if CHITCHAT, OR standalone search query if DOC_QUERY>"}'
    )
    user_msg = f"History:\n{history_text}\n\nLatest message: {query}" if history_text else f"Latest message: {query}"

    try:
        client = Groq(api_key=settings.groq_api_key)
        resp = client.chat.completions.create(
            model=settings.rewrite_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=300,
        )
        raw = (resp.choices[0].message.content or "").strip()
        tokens = int(getattr(resp.usage, "total_tokens", 0) or 0)
        parsed = json.loads(raw)
        intent = str(parsed.get("intent", "DOC_QUERY")).upper()
        output = str(parsed.get("output", "")).strip()
        if intent == "CHITCHAT" and output:
            return "CHITCHAT", output, tokens
        return "DOC_QUERY", (output or query), tokens
    except (GroqError, json.JSONDecodeError, TypeError, ValueError):
        return "DOC_QUERY", query, 0


def rewrite_query(
    query: str,
    history: list[dict],
    broaden: bool = False,
) -> tuple[str, int]:
    """Skip LLM rewrite on Turn 1; rewrite follow-ups or broaden on self-healing retry."""
    if not history and not broaden:
        return query, 0

    settings = get_settings()
    if not settings.groq_api_key or "<your_groq_api_key>" in settings.groq_api_key:
        return query, 0

    history_text = "\n".join(
        f"{m['sender']}: {m['content'][:300]}" for m in history[-4:]
    )
    instruction = (
        "Expand the search query with concise synonyms or alternative technical terms to improve document recall. Output ONLY the rewritten query."
        if broaden
        else "Rewrite the user's latest follow-up into a self-contained search query using the chat history. Output ONLY the rewritten query."
    )
    user_msg = f"History:\n{history_text}\n\nQuery: {query}" if history_text else f"Query: {query}"

    try:
        client = Groq(api_key=settings.groq_api_key)
        resp = client.chat.completions.create(
            model=settings.rewrite_model,
            messages=[
                {"role": "system", "content": instruction},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=250,
        )
        rewritten = (resp.choices[0].message.content or "").strip()
        tokens = getattr(resp.usage, "total_tokens", 0) or 0
        return (rewritten or query), int(tokens)
    except GroqError:
        return query, 0
