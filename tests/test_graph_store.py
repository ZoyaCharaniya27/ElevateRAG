"""Tests for the swappable graph-store adapters (Neo4j + NetworkX).

The NetworkX adapter is fully testable offline (pure Python, regex entity extraction,
file persistence). Tests that need networkx are skipped automatically if it is not
installed, so the suite stays green in environments without it. The backend-agnostic
helpers (query_terms, factory validation) are tested unconditionally.
"""

import asyncio
import os

import pytest

from agent.graph_store import VALID_GRAPH_BACKENDS, create_graph_store
from agent.graph_store.base import query_terms


# ---- backend-agnostic: shared query tokenizer -------------------------------------------

def test_query_terms_drops_stopwords_and_short_tokens():
    terms = query_terms("What is the role of FINRA in market regulation?")
    assert "finra" in terms
    assert "market" in terms
    assert "regulation" in terms
    # stop words and <=2-char tokens are dropped
    assert "the" not in terms
    assert "is" not in terms


def test_query_terms_dedupes_and_lowercases():
    terms = query_terms("FINRA finra FINRA rules")
    assert terms.count("finra") == 1
    assert terms == [t.lower() for t in terms]


def test_query_terms_falls_back_to_whole_query_when_all_filtered():
    # All tokens are stop words / too short -> fall back to the stripped query.
    assert query_terms("is of to") == ["is of to"]
    assert query_terms("") == []


# ---- factory ----------------------------------------------------------------------------

def test_factory_rejects_unknown_backend():
    with pytest.raises(ValueError):
        create_graph_store("mongodb")


def test_factory_valid_backends_constant():
    assert VALID_GRAPH_BACKENDS == ("neo4j", "networkx")


def test_factory_builds_networkx(tmp_path):
    pytest.importorskip("networkx")
    store = create_graph_store("networkx", path=str(tmp_path / "g.pkl"))
    assert store.name == "networkx"


# ---- NetworkX adapter behaviour (needs networkx) ----------------------------------------

def _make_store(tmp_path):
    from agent.graph_store.networkx_store import NetworkXGraphStore

    # Force regex extraction (no Ollama) for deterministic, offline tests.
    return NetworkXGraphStore(path=str(tmp_path / "graph.pkl"), use_llm_extraction=False)


def test_networkx_build_search_and_stats(tmp_path):
    pytest.importorskip("networkx")

    async def run():
        store = _make_store(tmp_path)
        await store.initialize()
        # Content that the regex extractor recognizes (FINRA, Rule 2111, SEC).
        await store.add_episode(
            "e1",
            "FINRA Rule 2111 governs suitability obligations for broker-dealers.",
            "finra/rule_2111.md",
        )
        await store.add_episode(
            "e2",
            "The SEC oversees Regulation NMS for national market system compliance.",
            "sec/reg_nms.md",
        )
        stats = await store.get_graph_statistics()
        assert stats["backend"] == "networkx"
        assert stats["episodes"] == 2
        assert stats["entities"] >= 1

        # Query mentioning FINRA should rank the FINRA episode first.
        results = await store.search("What does FINRA Rule 2111 require?", limit=5)
        assert results, "expected at least one result"
        assert results[0]["source"] == "finra/rule_2111.md"
        # Records carry the keys retrieval.build_context / recall_at_k consume.
        assert "content" in results[0] and "source" in results[0]
        assert results[0]["graph_score"] >= 1
        await store.close()

    asyncio.run(run())


def test_networkx_persistence_round_trip(tmp_path):
    pytest.importorskip("networkx")
    path = str(tmp_path / "persist.pkl")

    async def build():
        from agent.graph_store.networkx_store import NetworkXGraphStore

        store = NetworkXGraphStore(path=path, use_llm_extraction=False)
        await store.initialize()
        await store.add_episode("e1", "FINRA regulates broker-dealers.", "finra/a.md")
        await store.close()  # persists to disk

    async def reload_and_search():
        from agent.graph_store.networkx_store import NetworkXGraphStore

        store = NetworkXGraphStore(path=path, use_llm_extraction=False)
        await store.initialize()  # loads from disk
        stats = await store.get_graph_statistics()
        assert stats["episodes"] == 1
        results = await store.search("FINRA", limit=5)
        assert results and results[0]["source"] == "finra/a.md"
        await store.close()

    asyncio.run(build())
    assert os.path.exists(path)
    asyncio.run(reload_and_search())


def test_networkx_search_returns_empty_for_unmatched_query(tmp_path):
    pytest.importorskip("networkx")

    async def run():
        store = _make_store(tmp_path)
        await store.initialize()
        await store.add_episode("e1", "FINRA regulates broker-dealers.", "finra/a.md")
        results = await store.search("zzzznonexistentterm", limit=5)
        assert results == []
        await store.close()

    asyncio.run(run())


def test_networkx_clear_graph(tmp_path):
    pytest.importorskip("networkx")

    async def run():
        store = _make_store(tmp_path)
        await store.initialize()
        await store.add_episode("e1", "FINRA regulates broker-dealers.", "finra/a.md")
        await store.clear_graph()
        stats = await store.get_graph_statistics()
        assert stats["total_nodes"] == 0
        await store.close()

    asyncio.run(run())
