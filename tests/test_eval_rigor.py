"""Tests for the evaluation-rigor additions: BM25, query-type classifier, stats, graph quality."""

import math

import pytest

from benchmark.bm25 import BM25Index
from benchmark.graph_quality import answer_entity_coverage
from benchmark.query_types import classify_query_type
from benchmark.stats import accuracy_with_ci, bootstrap_ci, mcnemar


# ---- BM25 -------------------------------------------------------------------------------

def _chunks():
    return [
        {"content": "FINRA Rule 2111 governs suitability for broker dealers.", "document_source": "a.md"},
        {"content": "The SEC oversees Regulation NMS for market structure.", "document_source": "b.md"},
        {"content": "Suitability obligations require a reasonable basis.", "document_source": "c.md"},
    ]


def test_bm25_ranks_relevant_chunk_first():
    idx = BM25Index(_chunks())
    hits = idx.search("What is FINRA Rule 2111 about suitability?", limit=3)
    assert hits
    assert hits[0]["document_source"] == "a.md"
    assert hits[0]["score"] > 0


def test_bm25_returns_empty_for_no_term_overlap():
    idx = BM25Index(_chunks())
    assert idx.search("zzqq nonexistent", limit=3) == []


def test_bm25_empty_corpus():
    assert BM25Index([]).search("anything", limit=5) == []


def test_bm25_respects_limit():
    idx = BM25Index(_chunks())
    hits = idx.search("suitability", limit=1)
    assert len(hits) <= 1


# ---- query-type classifier --------------------------------------------------------------

def test_classify_comparison():
    assert classify_query_type("Compare the GDP of France and Germany") == "comparison"
    assert classify_query_type("Which is older, X or Y?") == "comparison"


def test_classify_global():
    assert classify_query_type("What are the main themes across the corpus?") == "global"


def test_classify_multi_hop_by_gold_count():
    assert classify_query_type("Some single question", num_gold=2) == "multi_hop"


def test_classify_multi_hop_by_entities():
    # Two capitalised entities -> bridge/multi-hop.
    assert classify_query_type("Who directed Inception and Interstellar?") == "multi_hop"


def test_classify_explicit_overrides():
    assert classify_query_type("anything", explicit="temporal") == "temporal"
    assert classify_query_type("anything", explicit="bridge") == "multi_hop"


def test_classify_single_hop_default():
    assert classify_query_type("what is photosynthesis") == "single_hop"


# ---- stats ------------------------------------------------------------------------------

def test_bootstrap_ci_mean_and_bounds():
    mean, lo, hi = bootstrap_ci([1.0, 1.0, 0.0, 1.0], num_resamples=500)
    assert abs(mean - 0.75) < 1e-9
    assert 0.0 <= lo <= mean <= hi <= 1.0


def test_bootstrap_ci_empty_is_nan():
    mean, lo, hi = bootstrap_ci([])
    assert math.isnan(mean) and math.isnan(lo) and math.isnan(hi)


def test_bootstrap_ci_single_value():
    assert bootstrap_ci([0.5]) == (0.5, 0.5, 0.5)


def test_accuracy_with_ci():
    mean, lo, hi = accuracy_with_ci([True, True, False, True], num_resamples=500)
    assert abs(mean - 0.75) < 1e-9


def test_mcnemar_discordant_counts():
    a = [True, True, False, False]
    b = [False, True, True, False]
    b_count, c_count, p = mcnemar(a, b)
    assert b_count == 1   # A correct, B wrong (item 0)
    assert c_count == 1   # A wrong, B correct (item 2)
    assert p is not None and 0.0 <= p <= 1.0


def test_mcnemar_no_discordant_pairs():
    a = [True, False, True]
    b = [True, False, True]
    bb, cc, p = mcnemar(a, b)
    assert bb == 0 and cc == 0 and p is None


def test_mcnemar_length_mismatch_raises():
    with pytest.raises(ValueError):
        mcnemar([True], [True, False])


# ---- graph quality ----------------------------------------------------------------------

def test_answer_entity_coverage_full():
    cov = answer_entity_coverage(["FINRA", "Regulation NMS"], ["finra", "regulation nms", "sec"])
    assert cov["coverage"] == 1.0
    assert cov["covered"] == 2 and cov["total"] == 2


def test_answer_entity_coverage_partial():
    cov = answer_entity_coverage(["FINRA", "Unknown Thing"], ["finra", "sec"])
    assert cov["coverage"] == 0.5


def test_answer_entity_coverage_no_answers():
    cov = answer_entity_coverage([], ["finra"])
    assert cov["coverage"] is None


# ---- reranker ---------------------------------------------------------------------------

from benchmark.rerank import BaseReranker, LexicalReranker, make_reranker


def _recs():
    return [
        {"content": "Completely unrelated text about weather.", "document_source": "w.md"},
        {"content": "FINRA Rule 2111 suitability for broker dealers in detail.", "document_source": "a.md"},
        {"content": "A short note on suitability.", "document_source": "b.md"},
    ]


def test_lexical_reranker_promotes_relevant():
    rr = LexicalReranker()
    out = rr.rerank("FINRA suitability rule 2111", _recs(), top_n=2)
    assert len(out) == 2
    assert out[0]["document_source"] == "a.md"
    assert "rerank_score" in out[0]


def test_none_reranker_is_identity_truncated():
    rr = make_reranker("none")
    assert isinstance(rr, BaseReranker)
    out = rr.rerank("q", _recs(), top_n=2)
    assert len(out) == 2
    assert out[0]["document_source"] == "w.md"  # original order preserved


def test_make_reranker_rejects_unknown():
    with pytest.raises(ValueError):
        make_reranker("magic")


def test_lexical_reranker_empty_records():
    assert LexicalReranker().rerank("q", [], top_n=5) == []
