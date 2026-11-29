# SentinelRAG — Role-Aware Hybrid RAG & PDF Knowledge Base Management System

**SentinelRAG** is an end-to-end **Hybrid RAG + PDF Knowledge Base Management System (KBMS)** built with **FastAPI**, **PostgreSQL (`pgvector` + `tsvector`)**, **Supabase Storage**, **PyMuPDF**, **FlashRank**, and **Groq Dual-Model Routing (`openai/gpt-oss-20b` → `openai/gpt-oss-120b`)**.

Instead of a basic "upload PDF and chat" wrapper, SentinelRAG implements production engineering controls: **human-in-the-loop PDF approval**, **pre-retrieval RBAC & anti-IDOR PDF streaming**, **atomic Admin chunk CRUD**, **self-healing retrieval**, **input/output security guardrails**, and **per-stage latency & cost observability**.

---

## Architecture Overview

```text
Member / Admin Browser UI (static/index.html)
   │
   ├─► Member PDF Upload (/api/submissions) ──► %PDF Check ──► Supabase Storage (kb-pdfs)
   │                                                           └─► Postgres: status='pending' (0 chunks)
   │
   ├─► Admin Review (/api/admin/*) ───────────► Inline PDF Preview ──► Approve & PyMuPDF Page Chunking
   │                                                                   └─► 1 ACID TX: chunks + status='approved'
   │
   └─► Member RAG Chat (/api/chat — SSE)
         └─► Input Guardrail
               └─► 20B Router (openai/gpt-oss-20b)
                     ├─► CHITCHAT ──► Instant conversational reply (0 DB / 0 120B tokens)
                     └─► DOC_QUERY ─► Role-Scoped Cache
                                        └─► Hybrid Search RPC (status='approved' + RBAC + pgvector + FTS RRF)
                                              └─► FlashRank Reranker (+ 1x Self-Healing Retry)
                                                    └─► 120B Synthesizer (<context> XML + [N, p.X] citations)
                                                          └─► Click citation ──► RBAC PDF Viewer (#page=N)
```

---

## Key Features

- **Dual-Model Tiered Routing:** `openai/gpt-oss-20b` classifies `CHITCHAT` vs `DOC_QUERY` and rewrites conversational follow-ups, reserving `openai/gpt-oss-120b` strictly for grounded synthesis.
- **Anti-Poisoning Approval Queue:** Member-uploaded PDFs are validated (`%PDF-` magic bytes, `<=10MB`, path sanitization) and quarantined as `pending` in private Supabase Storage until an Admin reviews the PDF and clicks **Approve & Chunk**.
- **Pre-Retrieval RBAC & Anti-IDOR File Proxy:**
  - `match_chunks_hybrid()` filters `d.status = 'approved' AND user_role = ANY(c.allowed_roles)` in SQL *before* vector/FTS ranking.
  - `GET /api/docs/{doc_id}/file` enforces approval status and `allowed_roles` before streaming PDF bytes (returning `403` to unauthorized roles).
- **Hybrid Search + Cross-Encoder Reranking + Self-Healing:** Combines `pgvector` cosine similarity and Postgres `websearch_to_tsquery` via Reciprocal Rank Fusion (RRF), narrows Top-20 to Top-5 with `FlashRank`, and retries once with a broadened query on low-confidence matches.
- **Full Admin Control Plane (`X-Admin-Key`):**
  - Inspect all chunks per PDF (`GET /api/admin/docs/{id}/chunks`)
  - Edit & re-embed a single chunk (`PATCH /api/admin/chunks/{cid}`)
  - Re-chunk an entire PDF (`POST /api/admin/docs/{id}/rechunk`)
  - Update `allowed_roles` without re-embedding (`PATCH /api/admin/docs/{id}/roles`)
  - Delete 1 chunk or cascade-delete a whole document + Storage PDF (`DELETE /api/admin/...`)
  - View `P50/P95` stage latencies, token cost, refusal rate, low-score queries, and `admin_audit_logs` (`GET /api/admin/metrics`).

---

## Project Structure

```text
sentinel-rag/
├── schema.sql                  # Postgres + pgvector + tsvector schema & match_chunks_hybrid RPC
├── requirements.txt            # FastAPI, psycopg[pool], PyMuPDF, fastembed, flashrank, groq
├── .env.example                # Environment variable template
├── seed_docs/                  # Sample enterprise PDFs (public, engineering, hr)
├── static/index.html           # Unified Member Workspace + Admin Console + PDF Viewer Modal
├── app/
│   ├── config.py               # Pydantic settings
│   ├── db.py                   # psycopg connection pool (PgBouncer-safe) & health check
│   ├── storage.py              # Async Supabase Storage client for private kb-pdfs bucket
│   ├── auth.py                 # Constant-time X-Admin-Key verification
│   ├── schemas.py              # Pydantic request/response contracts
│   ├── pdf_parser.py           # PyMuPDF page-by-page extraction & overlapping chunker
│   ├── embeddings.py           # Local BAAI/bge-small-en-v1.5 (384d) via fastembed
│   ├── submissions.py          # Member PDF upload & quarantine endpoints
│   ├── docs_router.py          # RBAC approved library & anti-IDOR PDF streaming
│   ├── guardrails.py           # Prompt-injection screener & citation verifier
│   ├── cache.py                # Role-scoped query cache with admin invalidation
│   ├── history.py              # Postgres chat sessions + 20B router/rewriter
│   ├── retrieve.py             # Hybrid search RPC caller
│   ├── rerank.py               # FlashRank ONNX cross-encoder reranker
│   ├── generate.py             # XML-isolated grounded streaming & query_logs telemetry
│   ├── chat_router.py          # POST /api/chat SSE, /api/sessions, /api/feedback
│   ├── ingest.py               # ACID approval, chunking, and indexing workflow
│   ├── admin.py                # Admin review, chunk CRUD, role updates, and metrics
│   └── main.py                 # FastAPI entrypoint, model pre-warming, and /health
└── tests/                      # 27 unit & integration tests across M1–M7
```

---

## Local Setup

1. **Supabase Setup:**
   - Create a Supabase project and run [`schema.sql`](schema.sql) in the SQL Editor.
   - Create a **private** Storage bucket named `kb-pdfs`.
2. **Environment & Install:**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate  |  Linux/Mac: source .venv/bin/activate
   pip install -r requirements.txt
   cp .env.example .env
   # Fill DATABASE_URL, SUPABASE_URL, SUPABASE_SERVICE_KEY, GROQ_API_KEY, ADMIN_API_KEY
   ```
3. **Run Server & Tests:**
   ```bash
   uvicorn app.main:app --reload
   # Open http://127.0.0.1:8000

   pytest -v
   ruff check app tests
   ```
