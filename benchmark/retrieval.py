"""
Retrieval benchmarking: run the retrieval modes and measure latency.

Modes:
  * vector        — dense similarity against the vector store.
  * graph         — the unchanged Neo4j knowledge-graph path.
  * hybrid        — FUSED: always runs BOTH vector and graph and merges them with
                    Reciprocal Rank Fusion (the "always run both" baseline).
  * dense_hybrid  — the vector store's native dense+keyword blend (store.hybrid_search);
                    preserved for the vector-DB comparison. Vector-only, no graph.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List

from agent.vector_store import BaseVectorStore

logger = logging.getLogger(__name__)

# Max characters of a single chunk's content included in the shared LLM context.
MAX_CHUNK_CHARS = 1200
# Max characters of the TOTAL assembled context, shared across every retrieval mode and
# backend. Without a total cap, modes that return more/larger chunks (e.g. fused hybrid)
# feed the generator a bigger prompt than vector-only, so generation latency and token
# usage are not comparable across modes (code-review defect Z6). Capping the total budget
# identically for all modes makes the generation comparison apples-to-apples. At roughly
# 4 chars/token this is ~1.5k tokens of context, comfortably inside small local models.
MAX_CONTEXT_CHARS = 6000


@dataclass
class RetrievalOutcome:
    mode: str
    records: List[Dict[str, Any]] = field(default_factory=list)
    latency_ms: float = 0.0
    error: str = ""

    @property
    def num_results(self) -> int:
        return len(self.records)


async def embed_query(query: str) -> List[float]:
    """Embed the query once; reused across modes and backends for one question."""
    from agent.tools import generate_embedding

    return await generate_embedding(query)


async def run_vector(
    store: BaseVectorStore, embedding: List[float], limit: int
) -> RetrievalOutcome:
    start = time.perf_counter()
    try:
        records = await store.vector_search(embedding=embedding, limit=limit)
        elapsed = (time.perf_counter() - start) * 1000.0
        return RetrievalOutcome("vector", list(records), elapsed)
    except Exception as exc:  # noqa: BLE001
        elapsed = (time.perf_counter() - start) * 1000.0
        logger.warning("Vector retrieval failed: %s", exc)
        return RetrievalOutcome("vector", [], elapsed, str(exc))


async def run_dense_hybrid(
    store: BaseVectorStore,
    embedding: List[float],
    query_text: str,
    limit: int,
    text_weight: float,
) -> RetrievalOutcome:
    """Vector store's native dense+keyword blend (no graph). Preserved for DB comparison."""
    start = time.perf_counter()
    try:
        records = await store.hybrid_search(
            embedding=embedding,
            query_text=query_text,
            limit=limit,
            text_weight=text_weight,
        )
        elapsed = (time.perf_counter() - start) * 1000.0
        return RetrievalOutcome("dense_hybrid", list(records), elapsed)
    except Exception as exc:  # noqa: BLE001
        elapsed = (time.perf_counter() - start) * 1000.0
        logger.warning("Dense-hybrid retrieval failed: %s", exc)
        return RetrievalOutcome("dense_hybrid", [], elapsed, str(exc))


def _rrf_merge(
    vector_records: List[Dict[str, Any]],
    graph_records: List[Dict[str, Any]],
    limit: int,
    k: int = 60,
) -> List[Dict[str, Any]]:
    """Reciprocal Rank Fusion of two ranked result lists.

    RRF score for an item at 1-based rank r in a list is 1/(k + r); scores from the two
    lists are summed. Items are de-duplicated by (chunk_id or content). Returns the top
    ``limit`` merged records, tagging each with its fused rank.
    """
    scores: Dict[str, float] = {}
    best: Dict[str, Dict[str, Any]] = {}

    def key_of(rec: Dict[str, Any]) -> str:
        return str(rec.get("chunk_id") or rec.get("id") or (rec.get("content") or "")[:120])

    for lst in (vector_records, graph_records):
        for rank, rec in enumerate(lst, start=1):
            key = key_of(rec)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            # Keep the first-seen record for each key (prefer vector's metadata shape).
            if key not in best:
                best[key] = rec

    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    merged: List[Dict[str, Any]] = []
    for key, score in ordered[:limit]:
        rec = dict(best[key])
        rec["fused_score"] = score
        merged.append(rec)
    return merged


async def run_hybrid(
    store: BaseVectorStore,
    embedding: List[float],
    query_text: str,
    limit: int,
    text_weight: float = 0.3,
) -> RetrievalOutcome:
    """FUSED hybrid: always run BOTH vector and graph, merge with RRF.

    This is the "always run both" baseline. Latency covers both retrievals (run
    concurrently). If one side errors it is treated as empty and the other still
    contributes, so hybrid degrades gracefully (e.g. to vector-only when the graph is
    empty). text_weight is accepted for signature compatibility but unused by the fusion.
    """
    import asyncio

    start = time.perf_counter()
    # Candidate pools a bit larger than the final limit so fusion has material to work with.
    pool = max(limit * 2, limit)
    vec_task = run_vector(store, embedding, pool)
    graph_task = run_graph(query_text, pool)
    vec_out, graph_out = await asyncio.gather(vec_task, graph_task)
    merged = _rrf_merge(vec_out.records, graph_out.records, limit=limit)
    elapsed = (time.perf_counter() - start) * 1000.0
    errs = [e for e in (vec_out.error, graph_out.error) if e]
    return RetrievalOutcome("hybrid", merged, elapsed, "; ".join(errs))


# BM25 lexical index over the current vector backend's chunk corpus. The runner builds it
# once per backend via set_bm25_index; run_bm25 queries it. None => BM25 mode errors cleanly.
_bm25_index = None


def set_bm25_index(index) -> None:
    """Install the BM25 index (a bm25.BM25Index) that run_bm25 will query."""
    global _bm25_index
    _bm25_index = index


def get_bm25_index():
    return _bm25_index


async def run_bm25(query_text: str, limit: int) -> RetrievalOutcome:
    """Pure lexical BM25 retrieval (design-doc baseline V1). Needs a prebuilt index."""
    start = time.perf_counter()
    index = _bm25_index
    if index is None:
        out = RetrievalOutcome("bm25", [], 0.0)
        out.error = "bm25_index_unavailable"
        return out
    try:
        records = index.search(query_text, limit=limit)
        elapsed = (time.perf_counter() - start) * 1000.0
        return RetrievalOutcome("bm25", list(records), elapsed)
    except Exception as exc:  # noqa: BLE001
        elapsed = (time.perf_counter() - start) * 1000.0
        logger.warning("BM25 retrieval failed: %s", exc)
        return RetrievalOutcome("bm25", [], elapsed, str(exc))


def run_closed_book() -> RetrievalOutcome:
    """Closed-book baseline: NO retrieval. The model answers from its own parameters only.

    This is a standard RAG baseline (a lower bound): comparing retrieval modes against
    closed-book shows how much the retrieved context actually helps. Returns an empty
    outcome with zero latency, so build_context produces no context and the generator
    is prompted with the question alone (code-review defect Z4 — missing baselines).
    """
    return RetrievalOutcome("closed_book", [], 0.0)


# The graph store used by run_graph. Defaults to None, in which case run_graph falls back
# to the legacy Neo4j singleton (so nothing changes unless a backend is explicitly set).
# The runner calls set_graph_store(...) once per run based on --graph-backend.
_graph_store = None


def set_graph_store(store) -> None:
    """Select the graph backend (BaseGraphStore) that run_graph will query."""
    global _graph_store
    _graph_store = store


def get_graph_store():
    """Return the currently selected graph store (or None if using the legacy singleton)."""
    return _graph_store


async def run_graph(query_text: str, limit: int) -> RetrievalOutcome:
    """Graph-only retrieval via the selected graph backend (Neo4j or NetworkX).

    Uses the store set by ``set_graph_store`` when present; otherwise falls back to the
    legacy Neo4j ``graph_client`` singleton so existing callers are unaffected.
    """
    start = time.perf_counter()
    try:
        store = _graph_store
        if store is not None:
            records = await store.search(query_text, limit=limit)
        else:
            from agent.graph_utils import graph_client

            records = await graph_client.search(query_text, limit=limit)
        elapsed = (time.perf_counter() - start) * 1000.0
        return RetrievalOutcome("graph", list(records), elapsed)
    except Exception as exc:  # noqa: BLE001
        elapsed = (time.perf_counter() - start) * 1000.0
        logger.warning("Graph retrieval failed: %s", exc)
        return RetrievalOutcome("graph", [], elapsed, str(exc))


def _source_matches(record_source: str, relevant_source: str) -> bool:
    """True if a retrieved record's source refers to the question's relevant file.

    ``document_source`` from the store is the ingested source path (relative to the
    ``--documents`` folder), e.g. ``05_Market_Structure/reg_nms.md``. The question's
    ``relevant_source`` is the same relative path. Match on suffix/basename so it works
    regardless of how deep the ingest path prefix was.
    """
    if not record_source or not relevant_source:
        return False
    rs = record_source.replace("\\", "/").strip().lower()
    want = relevant_source.replace("\\", "/").strip().lower()
    if rs == want or rs.endswith("/" + want) or want.endswith("/" + rs):
        return True
    # Fall back to basename comparison (filenames are unique in this corpus).
    return rs.rsplit("/", 1)[-1] == want.rsplit("/", 1)[-1]


def recall_at_k(outcome: "RetrievalOutcome", relevant_sources):
    """Compute recall@k signals for one retrieval against one or more gold sources.

    ``relevant_sources`` may be a single path (str) or a list of gold paths (multi-hop).

    Returns ``(hit, rank, multi_recall)`` where:
      * ``hit``         — 1 if ANY gold source is in the retrieved records, else 0.
      * ``rank``        — 1-based position of the first retrieved gold source (None if none).
      * ``multi_recall``— fraction of gold sources retrieved (e.g. 2 golds, 1 found -> 0.5).
                          For single-gold questions this equals ``hit``.
    Returns ``(None, None, None)`` when there are no labelled gold sources.
    """
    if not relevant_sources:
        return None, None, None
    if isinstance(relevant_sources, str):
        relevant_sources = [relevant_sources]
    golds = [g for g in relevant_sources if g]
    if not golds:
        return None, None, None

    found_rank = {}  # gold -> first rank it was retrieved at
    for i, rec in enumerate(outcome.records, start=1):
        src = str(rec.get("document_source") or rec.get("source") or "")
        for g in golds:
            if g not in found_rank and _source_matches(src, g):
                found_rank[g] = i

    if not found_rank:
        return 0, None, 0.0
    hit = 1
    rank = min(found_rank.values())
    multi_recall = len(found_rank) / len(golds)
    return hit, rank, multi_recall


def build_context(
    outcome: RetrievalOutcome, max_context_chars: int = MAX_CONTEXT_CHARS
) -> str:
    """
    Build a single context string from retrieved records. The same string is passed to
    every LLM so generation comparisons are fair.

    Two budgets keep the comparison fair across retrieval modes (Z6):
      * each chunk is truncated to ``MAX_CHUNK_CHARS``;
      * the TOTAL assembled context is capped at ``max_context_chars`` (shared by every
        mode/backend), so a mode that returns more or larger chunks does not get a bigger
        generation prompt than another. Chunks are added in ranked order until the budget
        is reached; the final chunk is trimmed to fit rather than dropped.
    """
    parts: List[str] = []
    used = 0
    for i, rec in enumerate(outcome.records, start=1):
        # Vector/hybrid records use 'content'; graph records also use 'content'.
        content = (rec.get("content") or "").strip()
        if not content:
            continue
        if len(content) > MAX_CHUNK_CHARS:
            content = content[:MAX_CHUNK_CHARS] + " ..."
        title = rec.get("document_title") or rec.get("source") or ""
        header = f"[{i}] {title}".strip()
        block = f"{header}\n{content}"

        remaining = max_context_chars - used
        if remaining <= 0:
            break
        if len(block) > remaining:
            # Trim the last block to exactly fill the shared budget, then stop.
            block = block[:remaining].rstrip() + " ..."
            parts.append(block)
            break
        parts.append(block)
        used += len(block) + 2  # +2 for the "\n\n" separator between blocks
    return "\n\n".join(parts)
