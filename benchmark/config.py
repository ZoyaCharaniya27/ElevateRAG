"""Benchmark configuration resolved from CLI args and environment variables."""

import os
from dataclasses import dataclass, field
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()

ALL_MODES = ("vector", "bm25", "graph", "hybrid", "dense_hybrid", "closed_book")
ROUTER_LEVELS = ("none", "rules", "llm", "oracle")
# Modes the router is allowed to choose among (one per question).
ROUTABLE_MODES = ("vector", "graph", "hybrid")
# Swappable graph backends used by the 'graph' (and fused 'hybrid') retrieval path.
GRAPH_BACKENDS = ("neo4j", "networkx")


@dataclass
class BenchmarkConfig:
    backends: List[str]
    llms: List[str]
    modes: List[str]
    questions_path: str
    output_path: str
    limit: int
    text_weight: float
    load_from_pg: bool
    max_questions: Optional[int] = None
    dimension: int = field(default=384)
    use_embedding_score: bool = True
    judge_model: Optional[str] = None
    router: str = "none"
    router_model: Optional[str] = None
    # Graph backends to benchmark. Graph-using modes (graph, hybrid) run once per graph
    # backend, so you can compare each vector DB against each graph DB (cross-product).
    graph_backends: List[str] = field(default_factory=lambda: ["neo4j"])
    # Reranker applied to retrieved candidates before generation (design-doc V4).
    reranker: str = "none"
    rerank_top_n: int = 5

    @property
    def graph_backend(self) -> str:
        """First graph backend (back-compat for callers expecting a single value)."""
        return self.graph_backends[0] if self.graph_backends else "neo4j"


def _split_csv(value: Optional[str]) -> List[str]:
    if not value:
        return []
    return [v.strip() for v in value.split(",") if v.strip()]


def resolve_config(args) -> BenchmarkConfig:
    """Merge CLI args with env defaults into a single config object."""
    backends = args.backends or _split_csv(os.getenv("VECTOR_BACKEND")) or ["pgvector"]
    llms = args.llms or _split_csv(os.getenv("BENCHMARK_LLMS")) or _split_csv(
        os.getenv("LLM_CHOICE")
    ) or ["mistral"]
    router = getattr(args, "router", None) or "none"
    if router not in ROUTER_LEVELS:
        raise ValueError(f"Unknown router '{router}'. Valid: {', '.join(ROUTER_LEVELS)}")

    # When a router is active it chooses the mode per question, so the explicit --modes
    # list is the routable set; otherwise default to the three main modes.
    if router != "none":
        modes = list(ROUTABLE_MODES)
    else:
        modes = args.modes or ["vector", "graph", "hybrid"]

    for m in modes:
        if m not in ALL_MODES:
            raise ValueError(f"Unknown mode '{m}'. Valid: {', '.join(ALL_MODES)}")

    limit = args.limit if args.limit is not None else int(os.getenv("BENCHMARK_LIMIT", "5"))
    dimension = int(os.getenv("EMBEDDING_DIMENSION", "384"))

    # --graph-backends (plural) is the cross-product list; fall back to the legacy single
    # --graph-backend arg, then GRAPH_BACKEND env, then the default "neo4j".
    graph_backends = (
        getattr(args, "graph_backends", None)
        or ([getattr(args, "graph_backend", None)] if getattr(args, "graph_backend", None) else None)
        or _split_csv(os.getenv("GRAPH_BACKEND"))
        or ["neo4j"]
    )
    graph_backends = [g.strip().lower() for g in graph_backends if g and g.strip()]
    # De-duplicate while preserving order.
    graph_backends = list(dict.fromkeys(graph_backends))
    for g in graph_backends:
        if g not in GRAPH_BACKENDS:
            raise ValueError(
                f"Unknown graph backend '{g}'. Valid: {', '.join(GRAPH_BACKENDS)}"
            )

    return BenchmarkConfig(
        backends=backends,
        llms=llms,
        modes=modes,
        questions_path=args.questions,
        output_path=args.output,
        limit=limit,
        text_weight=args.text_weight,
        load_from_pg=args.load_from_pg,
        max_questions=args.max_questions,
        dimension=dimension,
        use_embedding_score=not args.no_embedding_score,
        judge_model=args.judge,
        router=router,
        router_model=getattr(args, "router_model", None),
        graph_backends=graph_backends,
        reranker=(getattr(args, "reranker", None) or os.getenv("RERANKER", "none")).strip().lower(),
        rerank_top_n=getattr(args, "rerank_top_n", None) or 5,
    )
