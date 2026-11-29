-- SentinelRAG KBMS Schema (Run once in Supabase SQL Editor)
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
  doc_id           TEXT PRIMARY KEY,
  title            TEXT NOT NULL,
  filename         TEXT NOT NULL,
  storage_path     TEXT NOT NULL,              -- Supabase Storage path: <doc_id>.pdf
  content_hash     TEXT NOT NULL,              -- SHA-256(file_bytes + allowed_roles)
  status           TEXT NOT NULL DEFAULT 'pending'
                   CHECK (status IN ('pending', 'approved', 'rejected')),
  uploaded_by_role TEXT NOT NULL DEFAULT 'member',
  allowed_roles    TEXT[] NOT NULL,            -- e.g. ARRAY['engineering','admin']
  page_count       INTEGER NOT NULL DEFAULT 0,
  chunk_count      INTEGER NOT NULL DEFAULT 0,
  rejection_reason TEXT,
  created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_documents_status ON documents (status);

CREATE TABLE IF NOT EXISTS chunks (
  chunk_id      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  doc_id        TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
  chunk_index   INTEGER NOT NULL,
  page_number   INTEGER NOT NULL DEFAULT 1,
  section       TEXT NOT NULL,
  content       TEXT NOT NULL,
  allowed_roles TEXT[] NOT NULL,
  embedding     VECTOR(384) NOT NULL,       -- Matches BAAI/bge-small-en-v1.5 (384d)
  fts           TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks (doc_id);
CREATE INDEX IF NOT EXISTS idx_chunks_vec    ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_chunks_fts    ON chunks USING gin (fts);
CREATE INDEX IF NOT EXISTS idx_chunks_roles  ON chunks USING gin (allowed_roles);

CREATE TABLE IF NOT EXISTS chat_sessions (
  session_id    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  user_role     TEXT NOT NULL,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chat_messages (
  id            BIGSERIAL PRIMARY KEY,
  session_id    UUID NOT NULL REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
  sender        TEXT NOT NULL CHECK (sender IN ('user', 'assistant')),
  content       TEXT NOT NULL,
  citations     JSONB NOT NULL DEFAULT '[]'::jsonb,
  trace_id      UUID,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages (session_id, id);

CREATE TABLE IF NOT EXISTS query_logs (
  trace_id      UUID PRIMARY KEY,
  user_role     TEXT NOT NULL,
  raw_query     TEXT NOT NULL,
  rewritten_q   TEXT NOT NULL,
  embed_ms      REAL NOT NULL,
  db_ms         REAL NOT NULL,
  rerank_ms     REAL NOT NULL,
  ttft_ms       REAL NOT NULL,
  total_ms      REAL NOT NULL,
  top_score     REAL,
  retried       BOOLEAN NOT NULL DEFAULT FALSE,
  cache_hit     BOOLEAN NOT NULL DEFAULT FALSE,
  refused       BOOLEAN NOT NULL DEFAULT FALSE,
  cost_usd      REAL NOT NULL DEFAULT 0,
  feedback      SMALLINT CHECK (feedback IN (-1, 1)),
  created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS admin_audit_logs (
  id            BIGSERIAL PRIMARY KEY,
  action        TEXT NOT NULL,
  target_id     TEXT NOT NULL,
  details       JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Pre-filtered Hybrid Search over APPROVED documents only (pgvector Cosine + Safe FTS fused via RRF)
CREATE OR REPLACE FUNCTION match_chunks_hybrid(
  query_text      TEXT,
  query_embedding VECTOR(384),
  user_role       TEXT,
  match_count     INT DEFAULT 20
)
RETURNS TABLE (
  chunk_id    UUID,
  doc_id      TEXT,
  title       TEXT,
  page_number INT,
  section     TEXT,
  content     TEXT,
  rrf_score   FLOAT
)
LANGUAGE sql STABLE AS $$
  WITH vec AS (
    SELECT c.chunk_id, ROW_NUMBER() OVER (ORDER BY c.embedding <=> query_embedding) AS r
    FROM chunks c
    JOIN documents d ON d.doc_id = c.doc_id
    WHERE d.status = 'approved'
      AND user_role = ANY(c.allowed_roles)
    ORDER BY c.embedding <=> query_embedding
    LIMIT match_count
  ),
  fts AS (
    SELECT c.chunk_id,
      ROW_NUMBER() OVER (ORDER BY ts_rank_cd(c.fts, websearch_to_tsquery('english', query_text)) DESC) AS r
    FROM chunks c
    JOIN documents d ON d.doc_id = c.doc_id
    WHERE d.status = 'approved'
      AND user_role = ANY(c.allowed_roles)
      AND c.fts @@ websearch_to_tsquery('english', query_text)
    LIMIT match_count
  )
  SELECT c.chunk_id, c.doc_id, d.title, c.page_number, c.section, c.content,
         (COALESCE(1.0 / (60 + v.r), 0.0) + COALESCE(1.0 / (60 + f.r), 0.0))::FLOAT AS rrf_score
  FROM chunks c
  JOIN documents d ON d.doc_id = c.doc_id
  LEFT JOIN vec v ON c.chunk_id = v.chunk_id
  LEFT JOIN fts f ON c.chunk_id = f.chunk_id
  WHERE v.chunk_id IS NOT NULL OR f.chunk_id IS NOT NULL
  ORDER BY rrf_score DESC
  LIMIT match_count;
$$;
