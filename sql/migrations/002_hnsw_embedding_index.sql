-- Migration 002: replace the degenerate IVFFlat embedding index with HNSW
--
-- The original index was:
--   CREATE INDEX idx_chunks_embedding ON chunks
--       USING ivfflat (embedding vector_cosine_ops) WITH (lists = 1);
--
-- With lists = 1 every vector lands in a single IVFFlat list, so a query scans
-- all vectors (no partition pruning). The "index" therefore gave no ANN speedup
-- and the vector-search latency reported by the benchmark did not reflect a real
-- ANN index (code-review defect Z7).
--
-- HNSW needs no lists tuning or training pass, gives strong recall out of the box,
-- and uses cosine distance via vector_cosine_ops (the <=> operator). m and
-- ef_construction are pgvector's documented defaults, stated explicitly for
-- reproducibility.
--
-- Requires pgvector >= 0.5.0 (HNSW support). Check with:
--   SELECT extversion FROM pg_extension WHERE extname = 'vector';
--
-- Apply to a running database with:
--   psql "$DATABASE_URL" -f sql/migrations/002_hnsw_embedding_index.sql
-- or re-run: python init_database.py   (schema.sql already contains this change)

DROP INDEX IF EXISTS idx_chunks_embedding;

CREATE INDEX idx_chunks_embedding ON chunks
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
