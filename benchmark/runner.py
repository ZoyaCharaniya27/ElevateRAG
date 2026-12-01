"""
Benchmark orchestrator.

For each configured vector backend, each question, each retrieval mode, and each LLM:
  - run retrieval (vector/graph/hybrid) and record latency,
  - pass the SAME retrieved context to every LLM,
  - record generation latency, token usage, and the answer,
  - write one row to results/comparison_summary.csv.

A failure in a single cell is captured in the row's ``error`` column; the run continues.
"""

import csv
import logging
import os
from typing import Any, Dict, List, Optional

from agent.vector_store import create_vector_store
from benchmark import llm_runner, retrieval, router, scoring
from benchmark.config import BenchmarkConfig
from benchmark.questions import EvalQuestion, load_questions
from benchmark.report import write_golden_report

logger = logging.getLogger(__name__)

# Reranker applied between retrieval and generation (design-doc V4). Built once per run in
# run_benchmark from config.reranker; None means no reranking (identity).
_reranker = None

CSV_FIELDS = [
    "backend",
    "graph_backend",
    "mode",
    "routed_mode",
    "question_id",
    "question",
    "query_type",
    "llm_model",
    "retrieval_latency_ms",
    "generation_latency_ms",
    "num_context_chunks",
    "relevant_source",
    "num_gold",
    "recall_at_k",
    "relevant_rank",
    "multi_hop_recall",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "score_f1",
    "score_keyword_coverage",
    "score_embedding_similarity",
    "score_overall",
    "score_llm_judge",
    "missing_keywords",
    "answer",
    "expected",
    "error",
]


async def _load_from_pg_into(store, dimension: int) -> int:
    """Copy embedded chunks out of pgvector and into ``store`` (for fair comparison)."""
    from agent.vector_store.pgvector_store import PgVectorStore

    source = PgVectorStore(dimension=dimension)
    await source.initialize()
    chunks = await source.iter_all_chunks()
    if not chunks:
        logger.warning("No chunks found in pgvector to load from.")
        return 0

    # Group by document so each document's title/source are attached once.
    by_doc: Dict[str, Dict[str, Any]] = {}
    for c in chunks:
        doc = by_doc.setdefault(
            c["document_id"],
            {
                "title": c.get("document_title") or "",
                "source": c.get("document_source") or "",
                "chunks": [],
            },
        )
        doc["chunks"].append(c)

    total = 0
    for doc_id, doc in by_doc.items():
        total += await store.add_chunks(
            document_id=doc_id,
            title=doc["title"],
            source=doc["source"],
            chunks=doc["chunks"],
        )
    logger.info("Loaded %d chunks into %s from pgvector.", total, store.name)
    return total


# Modes whose results depend on the graph backend. Only these are re-run per graph
# backend in the cross-product; the others produce identical rows regardless of graph DB,
# so running them once per vector backend avoids meaningless duplicate rows.
GRAPH_DEPENDENT_MODES = ("graph", "hybrid")


async def _build_bm25_index(store, config: BenchmarkConfig) -> None:
    """Build and install a BM25 index over the current backend's chunk corpus.

    Pulls chunks from the store's iter_all_chunks when available, otherwise from pgvector
    (the canonical chunk source). Installs it via retrieval.set_bm25_index.
    """
    from benchmark.bm25 import BM25Index

    chunks = []
    try:
        if hasattr(store, "iter_all_chunks"):
            chunks = await store.iter_all_chunks()
        if not chunks:
            from agent.vector_store.pgvector_store import PgVectorStore

            src = PgVectorStore(dimension=config.dimension)
            await src.initialize()
            chunks = await src.iter_all_chunks()
            await src.close()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not load chunks for BM25 index: %s", exc)
        chunks = []

    retrieval.set_bm25_index(BM25Index(chunks) if chunks else None)
    logger.info("BM25 index built over %d chunks.", len(chunks))


async def _run_backend(
    backend: str,
    config: BenchmarkConfig,
    questions: List[EvalQuestion],
    rows: List[Dict[str, Any]],
    graph_stores: Optional[Dict[str, Any]] = None,
) -> None:
    """Run one vector backend across all modes, questions and LLMs.

    ``graph_stores`` maps graph-backend name -> an initialized BaseGraphStore. Graph-using
    modes (graph, hybrid) are run once per graph backend (recording ``graph_backend`` on
    each row); other modes run once with an empty ``graph_backend``.
    """
    graph_stores = graph_stores or {}
    logger.info("=== Vector backend: %s ===", backend)
    store = create_vector_store(backend, dimension=config.dimension)
    await store.initialize()

    try:
        if config.load_from_pg and backend != "pgvector":
            await _load_from_pg_into(store, config.dimension)

        try:
            chunk_count = await store.count()
            logger.info("Backend %s has %d chunks.", backend, chunk_count)
        except Exception:  # noqa: BLE001
            pass

        # Build the BM25 lexical index once for this backend (design-doc V1 baseline).
        if "bm25" in config.modes:
            await _build_bm25_index(store, config)

        for q in questions:
            logger.info("[%s] Question %s: %s", backend, q.id, q.question[:80])
            try:
                embedding = await retrieval.embed_query(q.question)
            except Exception as exc:  # noqa: BLE001
                logger.error("Embedding failed for %s: %s", q.id, exc)
                embedding = None

            # With a live router (rules/llm) the router picks ONE mode for this question.
            # We still run EVERY routable mode so the report can compute a real oracle
            # (best achievable mode) and the router's regret against it; without running
            # the non-chosen modes, oracle == router and regret is trivially 0 (Z2).
            # The router's choice is recorded only on the row for the mode it picked.
            chosen_mode = ""
            if config.router in ("rules", "llm"):
                chosen_mode = await router.choose_mode(
                    config.router, q.question, config.router_model
                )
                logger.info(
                    "ROUTE | %s | router=%s chose mode=%s for: %s",
                    q.id,
                    config.router,
                    chosen_mode.upper(),
                    q.question[:70],
                )

            for mode in config.modes:
                routed_mode = chosen_mode if mode == chosen_mode else ""
                # Graph-dependent modes run once per graph backend; others once (no graph).
                if mode in GRAPH_DEPENDENT_MODES and graph_stores:
                    graph_names = list(graph_stores.keys())
                else:
                    graph_names = [""]

                for gname in graph_names:
                    # Point run_graph at the selected graph store for this iteration.
                    if gname:
                        retrieval.set_graph_store(graph_stores.get(gname))
                    outcome = await _retrieve(mode, store, embedding, q.question, config)
                    # Optional reranker (design-doc V4): re-order candidates, keep top-n.
                    # Skip for closed_book (no retrieved records to rerank).
                    if _reranker is not None and mode != "closed_book" and outcome.records:
                        outcome.records = _reranker.rerank(
                            q.question, outcome.records, config.rerank_top_n
                        )
                    context = retrieval.build_context(outcome)
                    gold = q.relevant_sources or q.relevant_source
                    recall_hit, recall_rank, multi_recall = retrieval.recall_at_k(
                        outcome, gold
                    )
                    for model_name in config.llms:
                        gen = await llm_runner.generate(q.question, context, model_name)
                        score = await _score(q, gen, config)
                        rows.append(
                            _build_row(
                                backend, mode, q, model_name, outcome, gen, context,
                                score, recall_hit, recall_rank, routed_mode, multi_recall,
                                graph_backend=gname,
                            )
                        )
    finally:
        await store.close()


async def _retrieve(mode, store, embedding, question, config):
    # vector, hybrid (fused), and dense_hybrid all need the query embedding.
    if embedding is None and mode in ("vector", "hybrid", "dense_hybrid"):
        out = retrieval.RetrievalOutcome(mode=mode)
        out.error = "embedding_unavailable"
        return out
    if mode == "vector":
        return await retrieval.run_vector(store, embedding, config.limit)
    if mode == "hybrid":
        # FUSED: always runs both vector and graph, merged with RRF.
        return await retrieval.run_hybrid(
            store, embedding, question, config.limit, config.text_weight
        )
    if mode == "dense_hybrid":
        # Vector store's native dense+keyword blend (no graph).
        return await retrieval.run_dense_hybrid(
            store, embedding, question, config.limit, config.text_weight
        )
    if mode == "bm25":
        # Pure lexical baseline (design-doc V1). Index built once per backend in _run_backend.
        return await retrieval.run_bm25(question, config.limit)
    if mode == "graph":
        return await retrieval.run_graph(question, config.limit)
    if mode == "closed_book":
        # Baseline: no retrieval at all; the generator answers from its own knowledge.
        return retrieval.run_closed_book()
    out = retrieval.RetrievalOutcome(mode=mode)
    out.error = f"unknown_mode:{mode}"
    return out


async def _score(q: EvalQuestion, gen, config: BenchmarkConfig):
    """Score a generated answer against the golden reference. Never raises."""
    if gen.error or not gen.answer:
        return scoring.ScoreResult()
    try:
        result = await scoring.score_answer(
            answer=gen.answer,
            reference=q.expected,
            must_include=q.must_include,
            use_embedding=config.use_embedding_score,
        )
        if config.judge_model and q.expected:
            result.llm_judge_score = await scoring.llm_judge(
                q.question, gen.answer, q.expected, config.judge_model
            )
        return result
    except Exception as exc:  # noqa: BLE001
        logger.warning("Scoring failed for %s: %s", q.id, exc)
        return scoring.ScoreResult()


def _build_row(
    backend, mode, q, model_name, outcome, gen, context, score,
    recall_hit=None, recall_rank=None, routed_mode="", multi_recall=None,
    graph_backend="",
) -> Dict[str, Any]:
    errors = [e for e in (outcome.error, gen.error) if e]
    # num_gold = number of distinct gold passages for this question.
    num_gold = len(q.relevant_sources) if q.relevant_sources else (
        1 if q.relevant_source else 0
    )
    row = {
        "backend": backend,
        "graph_backend": graph_backend,
        "mode": mode,
        "routed_mode": routed_mode,
        "question_id": q.id,
        "question": q.question,
        "query_type": q.query_type or "",
        "llm_model": model_name,
        "retrieval_latency_ms": round(outcome.latency_ms, 2),
        "generation_latency_ms": round(gen.generation_latency_ms, 2),
        "num_context_chunks": outcome.num_results,
        "relevant_source": q.relevant_source or "",
        "num_gold": num_gold,
        "recall_at_k": "" if recall_hit is None else recall_hit,
        "relevant_rank": "" if recall_rank is None else recall_rank,
        "multi_hop_recall": "" if multi_recall is None else round(multi_recall, 4),
        "prompt_tokens": gen.prompt_tokens if gen.prompt_tokens is not None else "",
        "completion_tokens": (
            gen.completion_tokens if gen.completion_tokens is not None else ""
        ),
        "total_tokens": gen.total_tokens if gen.total_tokens is not None else "",
        "answer": (gen.answer or "").replace("\r", " ").replace("\n", " "),
        "expected": (q.expected or "").replace("\r", " ").replace("\n", " "),
        "error": "; ".join(errors),
    }
    row.update(score.as_row())
    return row


def _write_csv(rows: List[Dict[str, Any]], output_path: str) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        # restval="" fills any columns a partial row omits; extrasaction="ignore"
        # protects against stray keys.
        writer = csv.DictWriter(
            f, fieldnames=CSV_FIELDS, restval="", extrasaction="ignore"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


async def run_benchmark(config: BenchmarkConfig) -> str:
    """Run the full benchmark and write the CSV. Returns the output path."""
    questions = load_questions(config.questions_path)
    if config.max_questions:
        questions = questions[: config.max_questions]

    logger.info(
        "Benchmark: vector_backends=%s graph_backends=%s llms=%s modes=%s questions=%d",
        config.backends,
        config.graph_backends,
        config.llms,
        config.modes,
        len(questions),
    )

    # Z6: the LLM-as-judge should be a model held out from the set being graded. If the
    # judge is also one of the generators under test, it grades its own output, which
    # biases the judge score. Warn loudly rather than silently producing a biased metric.
    if config.judge_model and config.judge_model in config.llms:
        logger.warning(
            "LLM judge '%s' is ALSO a generator under test; it will grade its own "
            "answers, which biases score_llm_judge. Use a held-out judge model for a "
            "fair comparison (e.g. --judge <model-not-in---llms>).",
            config.judge_model,
        )

    # Build the reranker once (design-doc V4). "none" => identity (no reranking).
    global _reranker
    if config.reranker and config.reranker != "none":
        from benchmark.rerank import make_reranker

        _reranker = make_reranker(config.reranker)
        logger.info("Reranker: %s (top_n=%d)", config.reranker, config.rerank_top_n)
    else:
        _reranker = None

    # Initialize every requested graph backend up front (one store each), but only when a
    # graph-using mode is actually in play. Graph-dependent modes are then run once per
    # graph backend inside _run_backend, giving the vector x graph cross-product. A pure
    # vector/closed_book run never touches Neo4j or loads networkx.
    graph_modes = {"graph", "hybrid"}
    graph_stores: Dict[str, Any] = {}
    if graph_modes.intersection(config.modes):
        from agent.graph_store import create_graph_store

        logger.info("Graph backends: %s", ", ".join(config.graph_backends))
        for gname in config.graph_backends:
            gstore = create_graph_store(gname)
            try:
                await gstore.initialize()
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Graph backend '%s' failed to initialize (%s); graph/hybrid rows for "
                    "it will be empty.", gname, exc,
                )
            graph_stores[gname] = gstore

    rows: List[Dict[str, Any]] = []
    graph_quality_md = ""
    try:
        await _run_all_backends(config, questions, rows, graph_stores)
        # Graph-quality checks (design doc): compute while the stores are still open.
        if graph_stores:
            graph_quality_md = await _graph_quality_section(graph_stores, questions)
    finally:
        for gname, gstore in graph_stores.items():
            try:
                await gstore.close()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to close graph store '%s': %s", gname, exc)
        retrieval.set_graph_store(None)

    _write_csv(rows, config.output_path)
    logger.info("Wrote %d rows to %s", len(rows), config.output_path)

    # Golden-standard summary report alongside the CSV.
    try:
        report_path = write_golden_report(rows, config, extra_sections=graph_quality_md)
        logger.info("Wrote golden report to %s", report_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to write golden report: %s", exc)

    return config.output_path


async def _graph_quality_section(graph_stores: Dict[str, Any], questions) -> str:
    """Build a markdown graph-quality section (coverage + shape) per graph backend."""
    from benchmark.graph_quality import graph_quality_report

    gold = [q.expected for q in questions if q.expected]
    out = ["\n## Graph quality checks\n"]
    out.append(
        "Answer-entity coverage = share of gold answers whose entity appears as a graph "
        "node; the design plan treats < 0.60 as a graph that needs rebuilding before graph "
        "QA results count (Han et al.). avg degree = 2*edges/nodes.\n\n"
    )
    out.append(
        "| graph backend | nodes | edges | episodes | entities | avg degree | "
        "answer-entity coverage |\n|---|---|---|---|---|---|---|\n"
    )
    for gname, gstore in graph_stores.items():
        try:
            gq = await graph_quality_report(gstore, gold)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Graph-quality check failed for '%s': %s", gname, exc)
            continue
        cov = gq.get("answer_entity_coverage")
        cov_str = "n/a" if cov is None else f"{cov:.3f}"
        out.append(
            f"| {gname} | {gq.get('total_nodes')} | {gq.get('total_relationships')} "
            f"| {gq.get('episodes')} | {gq.get('entities')} | {gq.get('avg_degree')} "
            f"| {cov_str} |\n"
        )
    return "".join(out)


async def _run_all_backends(
    config: BenchmarkConfig,
    questions: List[EvalQuestion],
    rows: List[Dict[str, Any]],
    graph_stores: Optional[Dict[str, Any]] = None,
) -> None:
    for backend in config.backends:
        try:
            await _run_backend(backend, config, questions, rows, graph_stores)
        except Exception as exc:  # noqa: BLE001
            logger.error("Backend '%s' failed to run: %s", backend, exc)
            rows.append(
                {
                    "backend": backend,
                    "graph_backend": "",
                    "mode": "",
                    "question_id": "",
                    "question": "",
                    "llm_model": "",
                    "retrieval_latency_ms": "",
                    "generation_latency_ms": "",
                    "num_context_chunks": "",
                    "prompt_tokens": "",
                    "completion_tokens": "",
                    "total_tokens": "",
                    "answer": "",
                    "error": f"backend_init_failed: {exc}",
                }
            )
