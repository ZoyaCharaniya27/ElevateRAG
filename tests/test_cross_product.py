"""Tests for the vector x graph cross-product benchmark.

Covers config resolution of --graph-backends (plural), the legacy --graph-backend
fallback, validation, and the report's per-combination table.
"""

import pytest

from benchmark.config import resolve_config
from benchmark.report import _combo_table


class _Args:
    backends = ["pgvector", "qdrant"]
    llms = ["mistral"]
    modes = ["vector", "graph", "hybrid"]
    questions = "q.json"
    output = "o.csv"
    limit = 5
    text_weight = 0.3
    load_from_pg = True
    max_questions = None
    no_embedding_score = False
    judge = None
    router = "none"
    router_model = None
    graph_backends = None
    graph_backend = None


def _args(**overrides):
    a = _Args()
    for k, v in overrides.items():
        setattr(a, k, v)
    return a


def test_graph_backends_plural_cross_product():
    c = resolve_config(_args(graph_backends=["neo4j", "networkx"]))
    assert c.graph_backends == ["neo4j", "networkx"]
    # back-compat property returns the first one
    assert c.graph_backend == "neo4j"


def test_graph_backends_dedupes_preserving_order():
    c = resolve_config(_args(graph_backends=["networkx", "neo4j", "networkx"]))
    assert c.graph_backends == ["networkx", "neo4j"]


def test_legacy_single_graph_backend_still_works():
    c = resolve_config(_args(graph_backend="networkx"))
    assert c.graph_backends == ["networkx"]


def test_default_graph_backend_is_neo4j(monkeypatch):
    monkeypatch.delenv("GRAPH_BACKEND", raising=False)
    c = resolve_config(_args())
    assert c.graph_backends == ["neo4j"]


def test_invalid_graph_backend_rejected():
    with pytest.raises(ValueError):
        resolve_config(_args(graph_backends=["mongodb"]))


def _row(vb, gb, mode, score):
    return {
        "backend": vb,
        "graph_backend": gb,
        "mode": mode,
        "question_id": "q1",
        "llm_model": "mistral",
        "score_overall": score,
        "retrieval_latency_ms": 10,
        "generation_latency_ms": 100,
        "error": "",
    }


def test_combo_table_lists_every_pairing_ordered_by_score():
    rows = [
        _row("pgvector", "neo4j", "graph", 0.6),
        _row("pgvector", "networkx", "graph", 0.4),
        _row("qdrant", "neo4j", "hybrid", 0.7),
        _row("qdrant", "networkx", "hybrid", 0.5),
    ]
    tbl = _combo_table(rows)
    # Every combination appears.
    assert "pgvector | neo4j" in tbl
    assert "pgvector | networkx" in tbl
    assert "qdrant | neo4j" in tbl
    assert "qdrant | networkx" in tbl
    # Highest score (qdrant+neo4j, 0.700) is ranked before the lowest (pgvector+networkx).
    assert tbl.index("qdrant | neo4j") < tbl.index("pgvector | networkx")
