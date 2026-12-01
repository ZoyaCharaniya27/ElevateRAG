"""
Command-line entry point for the benchmark.

Examples:
    # Compare vector DBs (loads the same pgvector chunks into each), all modes:
    python -m benchmark --backends pgvector qdrant chroma --load-from-pg \
        --llms mistral --output results/comparison_summary.csv

    # Compare multiple LLMs on the default backend:
    python -m benchmark --llms mistral llama3

Run `python -m benchmark --help` for all options.
"""

import argparse
import asyncio
import logging
import sys

from benchmark.config import resolve_config
from benchmark.questions import DEFAULT_QUESTIONS_PATH
from benchmark.runner import run_benchmark


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m benchmark",
        description="Benchmark vector DB backends and LLMs over an evaluation question set.",
    )
    p.add_argument(
        "--backends",
        nargs="+",
        choices=["pgvector", "qdrant", "chroma"],
        help="Vector DB backends to test, one at a time (default: $VECTOR_BACKEND or pgvector).",
    )
    p.add_argument(
        "--llms",
        nargs="+",
        help="LLM model names to compare (default: $BENCHMARK_LLMS, then $LLM_CHOICE, then mistral).",
    )
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["vector", "bm25", "graph", "hybrid", "dense_hybrid", "closed_book"],
        help="Retrieval modes to run when --router is 'none' (default: vector graph hybrid). "
        "bm25 = pure lexical baseline (design-doc V1); hybrid = fused vector+graph (always "
        "both); dense_hybrid = vector-store dense+keyword blend (no graph); closed_book = no "
        "retrieval baseline (model answers alone). Ignored when a router is active.",
    )
    p.add_argument(
        "--questions",
        default=DEFAULT_QUESTIONS_PATH,
        help=f"Path to evaluation questions JSON (default: {DEFAULT_QUESTIONS_PATH}).",
    )
    p.add_argument(
        "--output",
        default="results/comparison_summary.csv",
        help="Output CSV path (default: results/comparison_summary.csv).",
    )
    p.add_argument(
        "--limit", type=int, default=None, help="Max results per retrieval (default: 5)."
    )
    p.add_argument(
        "--text-weight",
        type=float,
        default=0.3,
        help="Hybrid search text weight 0-1 (default: 0.3).",
    )
    p.add_argument(
        "--load-from-pg",
        action="store_true",
        help="Copy embedded chunks from pgvector into the selected backend before querying "
        "(ensures the same chunks run against each DB). No-op for pgvector.",
    )
    p.add_argument(
        "--max-questions",
        type=int,
        default=None,
        help="Only use the first N questions (useful for quick runs).",
    )
    p.add_argument(
        "--no-embedding-score",
        action="store_true",
        help="Skip embedding-similarity scoring (faster; uses only F1 + keyword coverage).",
    )
    p.add_argument(
        "--judge",
        default=None,
        metavar="MODEL",
        help="Optional LLM model name to grade each answer 1-5 against the golden "
        "reference (adds a score_llm_judge column). Off by default.",
    )
    p.add_argument(
        "--router",
        default="none",
        choices=["none", "rules", "llm", "oracle"],
        help="Query router: none (run --modes); rules (keyword rules pick a mode per "
        "question); llm (one LLM call classifies and picks a mode); oracle (post-hoc "
        "upper bound reported from per-mode scores). Default: none.",
    )
    p.add_argument(
        "--router-model",
        default=None,
        metavar="MODEL",
        help="LLM model for --router llm (default: mistral).",
    )
    p.add_argument(
        "--graph-backends",
        nargs="+",
        choices=["neo4j", "networkx"],
        help="One or more graph stores to benchmark for the 'graph' and fused 'hybrid' "
        "modes. Listing several runs the cross-product: each vector --backend is tested "
        "against each graph backend, and every row records both in the 'backend' and "
        "'graph_backend' columns. Each graph backend must already be ingested (run "
        "ingestion once per GRAPH_BACKEND). Default: neo4j.",
    )
    p.add_argument(
        "--graph-backend",
        default=None,
        choices=["neo4j", "networkx"],
        help="Legacy single-backend form of --graph-backends (one graph store). Defaults "
        "to the GRAPH_BACKEND env var, then neo4j. Prefer --graph-backends.",
    )
    p.add_argument(
        "--reranker",
        default=None,
        choices=["none", "lexical", "cross_encoder"],
        help="Rerank retrieved candidates before generation (design-doc V4): none; lexical "
        "(offline overlap reranker); cross_encoder (bge-reranker-v2-m3, needs the model at "
        "runtime). Default: none.",
    )
    p.add_argument(
        "--rerank-top-n",
        type=int,
        default=None,
        help="Keep this many candidates after reranking (default: 5).",
    )
    p.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (default: INFO).",
    )
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = resolve_config(args)
    output = asyncio.run(run_benchmark(config))
    print(f"\nBenchmark complete. Results written to: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
