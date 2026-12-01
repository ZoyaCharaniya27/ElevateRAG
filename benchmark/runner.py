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

CSV_FIELDS = [
    "backend",
    "graph_backend",
    "mode",
    "routed_mode",
    "question_id",
    "question",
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
    try:
        await _run_all_backends(config, questions, rows, graph_stores)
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
        report_path = write_golden_report(rows, config)
        logger.info("Wrote golden report to %s", report_path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to write golden report: %s", exc)

    return config.output_path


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
