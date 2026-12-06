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

   # End-to-End Custom-Trained Multimodal RAG Pipeline

A modular, production-oriented Retrieval-Augmented Generation (RAG) system where **every neural component—document parser, dense retriever, cross-encoder reranker, and preference-aligned generator—is custom-trained** and hosted on Hugging Face (`zer4547a`). Built and benchmarked within a strict **15 GB NVIDIA Tesla T4 VRAM** envelope using 4-bit QLoRA, contrastive learning, and on-policy Direct Preference Optimization (DPO).

---

## System Architecture

```mermaid
flowchart LR
    A[Raw PDFs & Scanned Forms] --> B[Module 4: Qwen2.5-VL-3B DocParser]
    B -->|Schema-Valid JSON| C[Chunk Store]
    Q[User Query] --> D[Module 2: BGE-Base Retriever]
    C --> D
    D -->|Top-K Candidates| E[Module 3: BGE-Reranker Cross-Encoder]
    E -->|Top-Ranked Context| F[Module 1: Qwen2.5-7B SFT + DPO Generator]
    F -->|Grounded Answer or Strict Refusal| G[Final Response]
```

### Pipeline Stages

1. **Multimodal Ingestion (`Qwen2.5-VL-3B-Instruct` QLoRA):** Parses scanned forms, invoices, and tables directly into structured JSON (`{"answer": "..."}`) without brittle OCR post-processing.
2. **Dense Bi-Encoder Retrieval (`BAAI/bge-base-en-v1.5`):** Encodes queries and document chunks into normalized dense vectors trained with **Multiple Negatives Ranking Loss (MNRL)** against same-topic hard negatives.
3. **Cross-Encoder Reranking (`BAAI/bge-reranker-base`):** Scores `(query, passage)` pairs jointly via full cross-attention to filter distractor chunks before generation.
4. **Aligned Generation (`Qwen2.5-7B-Instruct` SFT → DPO):** Combines Supervised Fine-Tuning (SFT) for concise extractive answers with on-policy **DPO** trained on mined hallucinations to refuse unanswerable queries reliably.

---

## Model Registry (Hugging Face Hub)

| Stage | Component | Base Model | Training Objective | Repository |
| :--- | :--- | :--- | :--- | :--- |
| **1A** | SFT Generator | `Qwen/Qwen2.5-7B-Instruct` | 4-Bit QLoRA (`r=16`, `alpha=16`) | [`zer4547a/qwen2.5-7b-org-rag-lora`](https://huggingface.co/zer4547a/qwen2.5-7b-org-rag-lora) |
| **1B** | DPO Generator | `qwen2.5-7b-org-rag-lora` | On-Policy DPO (`beta=0.1`) | [`zer4547a/qwen2.5-7b-org-rag-dpo`](https://huggingface.co/zer4547a/qwen2.5-7b-org-rag-dpo) |
| **2** | Dense Retriever | `BAAI/bge-base-en-v1.5` | Contrastive MNRL + Hard Negatives | [`zer4547a/bge-base-org-retriever`](https://huggingface.co/zer4547a/bge-base-org-retriever) |
| **3** | Cross-Encoder | `BAAI/bge-reranker-base` | Pairwise Binary Cross-Entropy | [`zer4547a/bge-reranker-org`](https://huggingface.co/zer4547a/bge-reranker-org) |
| **4** | Vision DocParser | `unsloth/Qwen2.5-VL-3B-Instruct` | 4-Bit Multimodal QLoRA (`r=16`) | [`zer4547a/qwen2.5-vl-3b-docparser`](https://huggingface.co/zer4547a/qwen2.5-vl-3b-docparser) |

---

## Training & Evaluation Summary

| Module | Dataset & Split | Key Hyperparameters | Benchmark Metric |
| :--- | :--- | :--- | :--- |
| **Reranker** | SQuAD v2.0 (4,500 pairs / 200 eval groups) | `batch_size=8`, `grad_accum=2`, `lr=2e-5`, `max_len=384` | **MRR@5: 89.0% → 99.2%** |
| **Retriever** | SQuAD v2.0 (4,000 hard-negative triples) | `batch_size=8`, `grad_accum=4`, `lr=2e-5`, `max_len=384` | Held-out Top-1 Corpus Retrieval |
| **Generator** | SQuAD v2.0 (Stratified QA + On-Policy DPO) | 4-bit NF4, `r=16`, `lr=5e-5` (DPO), `adamw_8bit` | **78.0% SFT Refusal → DPO Aligned** |
| **DocParser** | DocVQA (600 train / 50 test scans @ 768px) | Vision + Language LoRA (`r=16`), `lr=2e-4` | Schema-Valid JSON & Exact Match |

---

## Hardware & Memory Engineering

All four models were trained on a single **NVIDIA Tesla T4 (15 GB VRAM)** using:
* **4-Bit NormalFloat (`nf4`) Quantization** and `adamw_8bit` paged optimizers via Unsloth.
* **Gradient Accumulation & Sequence Capping** (`max_seq_length=384` for dense/cross encoders; `768px` longest-edge thumbnailing for VLM visual patch tokens) to eliminate CUDA Out-Of-Memory spikes while preserving effective batch sizes.
