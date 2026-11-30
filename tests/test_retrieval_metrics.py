"""Unit tests for retrieval metrics and fusion (the Z1/Z5 fixes).

Covers:
  * recall_at_k with a single gold source (str) and multiple gold sources (list,
    multi-hop) — the Z5 fix so recall counts ALL gold passages, not just the first.
  * _source_matches path normalisation.
  * _rrf_merge reciprocal-rank fusion ordering and de-duplication.
"""

from benchmark.retrieval import (
    RetrievalOutcome,
    _rrf_merge,
    _source_matches,
    recall_at_k,
    run_closed_book,
)


def _rec(source, content="x", chunk_id=None):
    r = {"document_source": source, "content": content}
    if chunk_id is not None:
        r["chunk_id"] = chunk_id
    return r


def test_recall_single_gold_hit_at_rank_two():
    out = RetrievalOutcome("vector", [_rec("a/x.md"), _rec("hotpotqa/g1.md")])
    hit, rank, multi = recall_at_k(out, "hotpotqa/g1.md")
    assert hit == 1
    assert rank == 2
    assert multi == 1.0


def test_recall_single_gold_miss():
    out = RetrievalOutcome("vector", [_rec("a/x.md")])
    assert recall_at_k(out, "hotpotqa/none.md") == (0, None, 0.0)


def test_recall_multi_hop_both_found():
    out = RetrievalOutcome("vector", [_rec("hotpotqa/g2.md"), _rec("hotpotqa/g1.md")])
    hit, rank, multi = recall_at_k(out, ["hotpotqa/g1.md", "hotpotqa/g2.md"])
    assert hit == 1
    assert rank == 1  # first gold found is at rank 1
    assert multi == 1.0


def test_recall_multi_hop_partial():
    out = RetrievalOutcome("vector", [_rec("hotpotqa/g1.md"), _rec("z/other.md")])
    hit, rank, multi = recall_at_k(out, ["hotpotqa/g1.md", "hotpotqa/g2.md"])
    assert hit == 1
    assert rank == 1
    assert multi == 0.5  # 1 of 2 gold passages retrieved


def test_recall_no_gold_returns_none_triple():
    out = RetrievalOutcome("vector", [_rec("a/x.md")])
    assert recall_at_k(out, []) == (None, None, None)
    assert recall_at_k(out, None) == (None, None, None)


def test_recall_accepts_graph_style_source_key():
    # Graph records use 'source' rather than 'document_source'.
    out = RetrievalOutcome("graph", [{"source": "hotpotqa/g1.md", "content": "y"}])
    assert recall_at_k(out, "hotpotqa/g1.md") == (1, 1, 1.0)


def test_source_matches_suffix_and_basename():
    assert _source_matches("deep/prefix/hotpotqa/g1.md", "hotpotqa/g1.md")
    assert _source_matches("hotpotqa/g1.md", "hotpotqa/g1.md")
    assert _source_matches("x/g1.md", "y/g1.md")  # basename fallback
    assert not _source_matches("x/g1.md", "x/g2.md")
    assert not _source_matches("", "g1.md")


def test_rrf_merge_orders_by_fused_score_and_dedups():
    # 'shared' appears high in both lists -> should win after fusion.
    vector = [_rec("shared", chunk_id="A"), _rec("vonly", chunk_id="B")]
    graph = [_rec("shared", chunk_id="A"), _rec("gonly", chunk_id="C")]
    merged = _rrf_merge(vector, graph, limit=3)
    keys = [m["chunk_id"] for m in merged]
    assert keys[0] == "A"               # appears in both -> highest fused score
    assert set(keys) == {"A", "B", "C"}  # de-duplicated union
    assert merged[0]["fused_score"] > merged[1]["fused_score"]


def test_rrf_merge_respects_limit():
    vector = [_rec(f"v{i}", chunk_id=f"v{i}") for i in range(10)]
    graph = [_rec(f"g{i}", chunk_id=f"g{i}") for i in range(10)]
    merged = _rrf_merge(vector, graph, limit=5)
    assert len(merged) == 5


def test_closed_book_baseline_has_no_context():
    # Z4 baseline: no retrieval, zero latency, no records.
    out = run_closed_book()
    assert out.mode == "closed_book"
    assert out.num_results == 0
    assert out.latency_ms == 0.0
    assert out.error == ""
    # A labelled question therefore scores recall 0 (the model got no gold passage).
    assert recall_at_k(out, "hotpotqa/g1.md") == (0, None, 0.0)
